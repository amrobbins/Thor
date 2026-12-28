#pragma once

#include "DeepLearning/Implementation/Layers/Layer.h"
#include "DeepLearning/Implementation/Layers/LayerSubmitDiagnostics.h"
#include "DeepLearning/Implementation/Layers/Loss/LossDType.h"
#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Expression/PlanFusion.h"
#include "Utilities/TensorOperations/Masking/BatchValidity.h"

#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ThorImplementation {

class StampedExecutionPlan;
class StampedReducer;

/**
 * A Loss layer may have 1 input and 1 output, the output of a loss layer is the loss tensor.
 *
 * Loss layers do not connect an errorInput from the next layer, so they are a point at which
 * back propagation will terminate if connected at the output to a back-propagable layer.
 *
 * Loss layers compute loss elementwise:
 *   For categorical losses, this is one loss per batch item per class.
 *   For numerical losses, this is one loss per batch item per output.
 *
 * When a reduced form is needed for reporting, LossShaper reduces the original row-major loss tensor
 * [B, D1, ..., Dn] directly with CUB and reports:
 *   1. BATCH: one scalar [1, 1], equal to the sum of all losses divided by B.
 *   2. PER_OUTPUT: [1, D1, ..., Dn], with each output position averaged over B.
 *   3. PER_EXAMPLE: [B, 1], with all non-batch losses summed independently per example.
 *   4. RAW: the unchanged loss tensor [B, D1, ..., Dn].
 *
 * Consequently, BATCH is the mean across the batch of each example's summed loss; it is not the
 * mean across every scalar element unless each example has one loss value.
 *
 * featureInput: The predictions
 *   For categorical losses, the predictions should represent a probability distribution (i.e. they sum to 1.0), this is achieved
 *   by processing the predictions through a SoftMax layer, the output of which is sent as the input to the categorical loss.
 * labelsInput: ground truth labels
 * featureOutput: The elementwise loss
 * errorOutput: The loss gradient
 * probabilitiesOutput (losses on logits whose providesProbabilities() is true): softmax of the logits, a second output
 *   connected by connectToNextLayer(consumer, PROBABILITIES_OUTPUT_CONNECTION_TYPE). It exists only when something is
 *   connected to it, and is then written by the loss's own launch, in every pass; nothing flows back through it.
 */
class Loss : public Layer {
   public:
    // Every loss writes its loss values in FP32: they are read (reported, inspected), and nothing trains on them, so a
    // narrower type would only lose range and precision.
    static constexpr DataType LOSS_DATA_TYPE = DataType::FP32;

    Loss() = default;

    // Note: featureInput is guaranteed to be connected before createFeatureOutputTensor() is called.
    std::optional<Tensor> createFeatureOutputTensor() override {
        THOR_THROW_IF_FALSE(featureInput.has_value());
        return featureInput.value().clone(LOSS_DATA_TYPE);
    }

    // connectToNextLayer's driver connection type for the probabilities output (any other: the raw loss).
    static constexpr int PROBABILITIES_OUTPUT_CONNECTION_TYPE = 9344;

    // Whether this loss computes softmax(predictions) and can store it as a second output.
    virtual bool providesProbabilities() const { return false; }
    std::optional<Tensor> getProbabilitiesOutput() const { return probabilitiesOutput; }
    std::optional<Layer *> getProbabilitiesNextLayer() const { return probabilitiesNextLayer; }

    void connectToNextLayer(Layer *nextLayer, int driverConnectionType = 0, int loaderConnectionType = 0) override {
        THOR_THROW_IF_FALSE(!compiled);
        if (driverConnectionType == PROBABILITIES_OUTPUT_CONNECTION_TYPE) {
            connectToProbabilitiesConsumer(nextLayer, loaderConnectionType);
            return;
        }

        THOR_THROW_IF_FALSE(!this->nextLayer.has_value());
        this->nextLayer = nextLayer;
        if (nextLayer->hasFeatureInput())
            featureOutput = createFeatureOutputTensor();
        else
            featureOutput = std::nullopt;

        // Losses are the origin of the back prop path and will fill the errorOutput directly.
        errorInput = std::nullopt;
        nextLayer->connectToPreviousLayer(
            this, featureOutput, stream, shouldConnectToBackPropErrorIn() && !isBackPropStub(), loaderConnectionType);

        ensureNoDeviceCrossing();
    }

    // The feature input to this layer is the likelihood predictions per batch item per classification class
    std::optional<Tensor> connectToPreviousLayer(
        Layer *previousLayer, std::optional<Tensor> featureInput, Stream stream, bool backPropagateError, int connectionType) override {
        if (connectionType == (int)ConnectionType::FORWARD_BACKWARD) {
            return connectToPredictionsInputLayer(previousLayer, featureInput, stream, backPropagateError);
        } else if (connectionType == (int)ConnectionType::LABELS) {
            return connectToLabelsInputLayer(previousLayer, featureInput, stream);
        } else {
            THOR_UNREACHABLE();
        }
    }

    virtual std::optional<Tensor> connectToPredictionsInputLayer(Layer *predictionsInputLayer,
                                                                 std::optional<Tensor> featureInput,
                                                                 Stream stream,
                                                                 bool backPropagateError) {
        THOR_THROW_IF_FALSE(featureInput.has_value());
        THOR_THROW_IF_FALSE(featureInput.value().getDescriptor().getDimensions().size() >= 1);
        THOR_THROW_IF_FALSE(!this->featureInput.has_value());

        if (labelsInput.has_value()) {
            THOR_THROW_IF_FALSE(featureInput.value().getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU);
            THOR_THROW_IF_FALSE(featureInput.value().getPlacement() == labelsInput.value().getPlacement());
        }

        // Losses are gradient origins during training.  The upstream layer may currently appear to be a
        // back-prop stub when another non-training consumer, such as a NetworkOutput used for stats/debug
        // reporting, was connected first.  Still allocate the loss error output for training so later
        // prediction-side connections can receive the gradient that the loss computes internally.
        const bool createTrainingErrorOutput = backPropagateError || !isInferenceOnly();

        // Allocates this->featureInput and this->errorOutput.
        Layer::connectToPreviousLayer(predictionsInputLayer, featureInput, stream, createTrainingErrorOutput);

        return errorOutput;
    }

    virtual std::optional<Tensor> connectToLabelsInputLayer(Layer *labelsLayer, std::optional<Tensor> labels, Stream labelsStream) {
        THOR_THROW_IF_FALSE(!this->labelsInput.has_value());

        THOR_THROW_IF_FALSE(labels.has_value());

        if (this->featureInput.has_value()) {
            THOR_THROW_IF_FALSE(this->featureInput.value().getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU);
            THOR_THROW_IF_FALSE(this->featureInput.value().getPlacement() == labels.value().getPlacement());
        }

        this->labelsInput = labels;
        this->labelsStream = labelsStream;

        // Labels do not cause back propagation
        return std::nullopt;
    }

    ~Loss() override {}

    std::vector<Stream> getProcessingStreams() override {
        std::vector<Stream> processingStreams;
        if (stream.isInitialized())
            processingStreams.push_back(stream);
        if (labelsStream.isInitialized())
            processingStreams.push_back(labelsStream);
        return processingStreams;
    }

    std::vector<Event> getSynchronizeEvents() override {
        std::vector<Event> events;
        std::set<uint64_t> synchronizedStreamIds;
        appendSynchronizeEvent(events, synchronizedStreamIds, stream);
        appendSynchronizeEvent(events, synchronizedStreamIds, labelsStream);
        return events;
    }

    uint64_t logicalByteCountForward(uint64_t validExampleCount) override {
        uint64_t bytes = Layer::logicalByteCountForward(validExampleCount);
        if (probabilitiesOutput.has_value() && featureInput.has_value()) {
            bytes = checkedLogicalByteAdd(
                bytes,
                logicalTensorBytesForBatch(probabilitiesOutput.value(), validExampleCount, logicalBatchCapacityFromTensor(featureInput.value())),
                "Loss forward probabilities");
        }
        if (!labelsInput.has_value() || !featureInput.has_value()) return bytes;
        bytes = checkedLogicalByteAdd(
            bytes,
            logicalTensorBytesForBatch(labelsInput.value(),
                                       validExampleCount,
                                       logicalBatchCapacityFromTensor(featureInput.value())),
            "Loss forward");
        return bytes;
    }

    uint64_t logicalByteCountBackward(uint64_t validExampleCount) override {
        if (!featureInput.has_value()) return 0;
        const uint64_t physicalBatchCapacity = logicalBatchCapacityFromTensor(featureInput.value());
        uint64_t bytes = 0;
        if (labelsInput.has_value()) {
            bytes = checkedLogicalByteAdd(
                bytes, logicalTensorBytesForBatch(labelsInput.value(), validExampleCount, physicalBatchCapacity),
                "Loss backward");
        }
        bytes = checkedLogicalByteAdd(
            bytes, logicalTensorBytesForBatch(featureInput.value(), validExampleCount, physicalBatchCapacity),
            "Loss backward");
        if (errorOutput.has_value()) {
            bytes = checkedLogicalByteAdd(
                bytes, logicalTensorBytesForBatch(errorOutput.value(), validExampleCount, physicalBatchCapacity),
                "Loss backward");
        }
        return bytes;
    }

    void initialize() override {
        Layer::initialize();
        featureInputReceived = false;
        labelsReceived = false;
        currentValidExampleCount = 0;
        batchCardinalitySet = false;
    }

    void cleanup() override {
        labelsReadyEvent = Event();
        labelsReusableEvent = Event();
        if (const std::shared_ptr<SumWithLoss> sum = sumWithLoss.lock(); sum != nullptr) sum->made = false;
        sumWithLoss.reset();
        Layer::cleanup();
    }

    void forward(std::optional<Tensor> inputTensor, bool validationPass, uint32_t validExampleCount = 0) override {
        const bool emitDiagnostics = layerSubmitDiagnosticsActive();
        const auto totalStart = emitDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
        uint64_t arrivalMicros = 0;
        uint64_t inferMicros = 0;
        uint64_t labelsWaitMicros = 0;
        THOR_THROW_IF_FALSE(running);
        if (!isInferenceOnly()) {
            THOR_THROW_IF_FALSE(labelsStream.isInitialized());
            THOR_THROW_IF_FALSE(labelsInput.has_value());
            THOR_THROW_IF_FALSE(errorOutput.has_value());
            THOR_THROW_IF_FALSE(errorOutput.value().isInitialized());
        }
        if (labelsStream.isInitialized()) {
            THOR_THROW_IF_FALSE(labelsInput.has_value());
            THOR_THROW_IF_FALSE(labelsInput.value().isInitialized());
        }
        THOR_THROW_IF_FALSE(featureOutput.has_value());
        THOR_THROW_IF_FALSE(featureInput.has_value());

        // After all inputs have been received an empty input tensor is sent to indicate
        // that the layer is ready to perform the forward pass.
        if (inputTensor.has_value()) {
            const auto arrivalStart = emitDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
            recordBatchCardinality(validExampleCount);
            if (inputTensor.value() == featureInput.value())
                forwardFeatures(inputTensor.value(), validationPass);
            else if (inputTensor.value() == labelsInput.value())
                forwardLabels(inputTensor.value(), validationPass);
            else
                THOR_UNREACHABLE();
            if (emitDiagnostics) {
                arrivalMicros = layerSubmitDiagnosticElapsedMicros(arrivalStart, layerSubmitDiagnosticNow());
            }
        } else {
            THOR_THROW_IF_FALSE(!inputTensor.has_value());
            THOR_THROW_IF_FALSE(featureInputReceived);
            THOR_THROW_IF_FALSE(labelsReceived);
            featureInputReceived = false;
            labelsReceived = false;
            finishBatchCardinality();

            const auto inferStart = emitDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
            gradientWantedThisPass = gradientWantedFor(validationPass);
            infer(featureInput, featureOutput, stream);
            maskInvalidLossTail();
            maskInvalidProbabilitiesTail();
            if (emitDiagnostics) {
                inferMicros = layerSubmitDiagnosticElapsedMicros(inferStart, layerSubmitDiagnosticNow());
            }

            // A training pass may still consume labels during backProp(), so
            // publish labels as reusable here only when no backward pass will
            // follow. Training publishes the same owner-scoped event after
            // backProp() reaches the local last use.
            if (isInferenceOnly() || validationPass || !trainingActive) {
                const auto labelsWaitStart = emitDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
                markLabelsReusableAfterCompute();
                if (emitDiagnostics) {
                    labelsWaitMicros = layerSubmitDiagnosticElapsedMicros(labelsWaitStart, layerSubmitDiagnosticNow());
                }
            }
        }
        if (emitDiagnostics) {
            emitLayerSubmitDiagnostic("loss_forward",
                                      layerSubmitDiagnosticLabel("Loss", getId(), getName()),
                                      getId(),
                                      layerSubmitDiagnosticElapsedMicros(totalStart, layerSubmitDiagnosticNow()),
                                      {{"arrival_us", arrivalMicros},
                                       {"infer_us", inferMicros},
                                       {"labels_wait_us", labelsWaitMicros},
                                       {"input_present", inputTensor.has_value() ? 1UL : 0UL}});
        }
    }

    virtual void forwardFeatures(Tensor featureInput, bool validationPass) {
        THOR_THROW_IF_FALSE(this->featureInput.value() == featureInput);

        THOR_THROW_IF_FALSE(featureInputReceived == false);
        featureInputReceived = true;

        advanceDataIfReady(validationPass);
    }

    virtual void forwardLabels(Tensor labelsInput, bool validationPass) {
        THOR_THROW_IF_FALSE(this->labelsInput.value() == labelsInput);

        THOR_THROW_IF_FALSE(labelsReceived == false);
        labelsReceived = true;

        advanceDataIfReady(validationPass);
    }

    void backward(std::optional<Tensor> errorInput, uint32_t validExampleCount = 0) override {
        const bool emitDiagnostics = layerSubmitDiagnosticsActive();
        const auto totalStart = emitDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
        uint64_t backPropMicros = 0;
        uint64_t labelsWaitMicros = 0;
        uint64_t upstreamMicros = 0;
        THOR_THROW_IF_FALSE(running);
        THOR_THROW_IF_FALSE(labelsInput.has_value());
        THOR_THROW_IF_FALSE(labelsInput.value().isInitialized());
        THOR_THROW_IF_FALSE(errorOutput.has_value());
        THOR_THROW_IF_FALSE(errorOutput.value().isInitialized());
        THOR_THROW_IF_FALSE(labelsStream.isInitialized());
        THOR_THROW_IF_FALSE(!errorInput.has_value());
        const uint32_t effectiveValidExampleCount =
            validExampleCount == 0 ? getValidExampleCount() : validExampleCount;
        THOR_THROW_IF_FALSE(effectiveValidExampleCount == getValidExampleCount());

        if (errorOutput.has_value()) {
            const auto backPropStart = emitDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
            backProp(labelsInput, featureInput, errorOutput, stream);
            maskInvalidPredictionGradientTail();
            if (emitDiagnostics) {
                backPropMicros = layerSubmitDiagnosticElapsedMicros(backPropStart, layerSubmitDiagnosticNow());
            }
            // Labels become reusable only after the training pass has reached
            // its local last use. Re-record the owner-scoped event rather than
            // creating/destroying a CUDA event for every batch.
            const auto labelsWaitStart = emitDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
            markLabelsReusableAfterCompute();
            if (emitDiagnostics) {
                labelsWaitMicros = layerSubmitDiagnosticElapsedMicros(labelsWaitStart, layerSubmitDiagnosticNow());
            }
        }

        if (previousLayer.has_value()) {
            const auto upstreamStart = emitDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
            // Expecting to get tail-recursion optimization of -O3 so that stack space does not build up here.
            previousLayer.value()->backward(errorOutput, effectiveValidExampleCount);
            if (emitDiagnostics) {
                upstreamMicros = layerSubmitDiagnosticElapsedMicros(upstreamStart, layerSubmitDiagnosticNow());
            }
        }

        if (emitDiagnostics) {
            emitLayerSubmitDiagnostic(
                "loss_backward",
                layerSubmitDiagnosticLabel("Loss", getId(), getName()),
                getId(),
                layerSubmitDiagnosticElapsedMicros(totalStart, layerSubmitDiagnosticNow()),
                {{"backprop_us", backPropMicros}, {"labels_wait_us", labelsWaitMicros}, {"upstream_us", upstreamMicros}});
        }
    }

    void ensureNoDeviceCrossing() override {
        if (featureInput.has_value()) {
            if (probabilitiesOutput.has_value())
                THOR_THROW_IF_FALSE(probabilitiesOutput.value().getPlacement() == featureInput.value().getPlacement());
            if (labelsInput.has_value())
                THOR_THROW_IF_FALSE(labelsInput.value().getPlacement() == featureInput.value().getPlacement());
            if (featureOutput.has_value())
                THOR_THROW_IF_FALSE(featureOutput.value().getPlacement() == featureInput.value().getPlacement());
            if (errorOutput.has_value())
                THOR_THROW_IF_FALSE(errorOutput.value().getPlacement() == featureInput.value().getPlacement());
        }
    }

    void replaceErrorInput(std::optional<Tensor> oldErrorInput, std::optional<Tensor> newErrorInput) override {}

    virtual std::optional<Tensor> getLabelsInput() { return labelsInput; }
    virtual std::optional<Tensor> getPredictionsInput() { return getFeatureInput(); }
    // When a loss shaper is present, that will provide batch loss etc. Loss::getLossOutput() provides raw loss
    virtual std::optional<Tensor> getLossOutput() { return featureOutput; }

    // The raw loss's sum, made as the loss is: `sum`, the reduction of the only layer that reads the raw loss (its
    // LossShaper), writes `sums` at `scale` in the loss's own launch, and the raw loss is not written. That is for full
    // batches: a partial one's raw loss is zeroed past its examples before it is summed, so it runs as it did, both kernels.
    // Asked once the network has compiled, where it fuses kernels (Loss.cpp). Null where no plan of the loss can. The loss
    // makes the sum for as long as the caller holds what this returns, and compiling the loss again ends it.
    struct SumWithLoss {
        std::map<const StampedExecutionPlan*, std::shared_ptr<const PlanFusion>> plans;  // as each runs, for those that can
        bool made = false;  // in the last pass: the sum is in `sums`, and the raw loss is not in featureOutput
    };
    [[nodiscard]] std::shared_ptr<const SumWithLoss> fuseSum(const StampedReducer& sum, const Tensor& sums, float scale);

    // Whether a layer reads the raw loss: not where a Stub is what follows (LossShape::NONE). An element-wise loss then makes
    // none: a training pass runs its gradient alone, any other pass nothing. (With no next layer, its caller may read it.)
    [[nodiscard]] bool rawLossIsRead() const;
    // Gives the raw loss's memory back where nothing reads it (rawLossIsRead): its tensor stays the edge's handle, with no
    // values (Tensor::releaseValues). A loss's compileImpl calls it last.
    void releaseRawLossIfUnread();

    void setTrainingActive(bool active) {
        if (active && trainingBackpropPathPruned) {
            throw std::logic_error(
                "Cannot reactivate a loss after its inactive training backprop path was pruned for this placed network.");
        }
        trainingActive = active;
    }
    bool isTrainingActive() const { return trainingActive; }

    // A CustomLoss can optimistically fuse its prediction-gradient expression into
    // the layer that produced the predictions while the graph is still being
    // connected.  Non-API utility layers such as TensorFanout may later discover
    // during compile that the fused path is not valid for the final downstream
    // backprop topology.  This hook lets that utility layer invalidate the loss-side
    // fused state before the loss compiles, so the loss materializes its ordinary
    // gradient tensor instead of leaving an unpopulated errorOutput in the graph.
    virtual void notifyFusedGradientUnregisteredFromDrivingLayer(const Tensor &predictions) { (void)predictions; }

    // A fused CustomLoss gradient is evaluated by the CustomLayer that produced
    // the predictions rather than by the loss itself.  The driving layer calls
    // this hook after every stream that can read the fused gradient inputs has
    // reached `consumersDone`.  CustomLoss uses the event to extend the local
    // reuse lifetime of labels and its batch-validity mask through the deferred
    // backward read instead of relying on the network-wide end-of-batch barrier.
    virtual void notifyFusedGradientConsumptionComplete(const Event &consumersDone) { (void)consumersDone; }

    virtual void pruneTrainingBackpropPathIfInactive() {
        if (trainingActive || trainingBackpropPathPruned || isInferenceOnly() || !errorOutput.has_value()) {
            return;
        }
        if (previousLayer.has_value()) {
            previousLayer.value()->replaceErrorInput(errorOutput, std::nullopt);
        }
        trainingBackpropPathPruned = true;
    }

    enum class ConnectionType { FORWARD_BACKWARD = 4289, LABELS };

    enum class LossType { BATCH, PER_EXAMPLE, PER_OUTPUT, RAW };

   protected:
    // The plans that write the raw loss, one of which a pass runs (runLossPlan).
    [[nodiscard]] virtual std::vector<std::shared_ptr<StampedExecutionPlan>> lossPlans() const { return {}; }
    // What the layers before write just before the loss runs, which a timed choice of its fused sum finds in the cache as
    // far as it fits (StampedExecutionPlan::fusionWithSumOf): its predictions. Its labels and other operands are cold.
    [[nodiscard]] virtual std::vector<Tensor> justWrittenInputs() const {
        return featureInput.has_value() ? std::vector<Tensor>{featureInput.value()} : std::vector<Tensor>{};
    }
    void runLossPlan(StampedExecutionPlan& plan, bool fullBatch);
    std::weak_ptr<SumWithLoss> sumWithLoss;

    std::optional<Tensor> labelsInput;
    // [the predictions' dimensions] of LossDType::probabilitiesDTypeOf their type (FP16 for FP8); only when connected
    std::optional<Tensor> probabilitiesOutput;
    std::optional<Layer *> probabilitiesNextLayer;

    // The probabilities output's consumer: the output is allocated here, as a clone of the predictions (their
    // dimensions; their type, FP16 for FP8: LossDType::probabilitiesDTypeOf). Nothing is differentiated through it.
    void connectToProbabilitiesConsumer(Layer *consumer, int loaderConnectionType) {
        if (!providesProbabilities())
            throw std::logic_error(getType() + " has no probabilities output.");
        THOR_THROW_IF_FALSE(featureInput.has_value());
        if (probabilitiesNextLayer.has_value())
            throw std::logic_error(getType() + ": the probabilities output is already connected.");
        probabilitiesNextLayer = consumer;
        probabilitiesOutput = featureInput.value().clone(LossDType::probabilitiesDTypeOf(featureInput.value().getDataType()));
        consumer->connectToPreviousLayer(this, probabilitiesOutput, stream, false, loaderConnectionType);
        ensureNoDeviceCrossing();
    }

    // Hands the probabilities on, after the raw loss.
    void forwardProbabilitiesOutput(bool validationPass) {
        if (probabilitiesNextLayer.has_value())
            probabilitiesNextLayer.value()->forward(probabilitiesOutput, validationPass, currentValidExampleCount);
    }

    Stream labelsStream;
    Event labelsReadyEvent;
    Event labelsReusableEvent;

    // Canonical two-way labels handshake for ordinary Loss subclasses. The
    // events are owned by this placed loss and re-recorded every batch.
    void waitForLabelsReady() { stream.waitFor(labelsStream, labelsReadyEvent); }
    void markLabelsReusableAfterCompute() { labelsStream.waitFor(stream, labelsReusableEvent); }

    // Whether a backward pass follows this forward pass and reads the prediction gradient: a training pass of an
    // active loss. Validation passes and inactive losses compute the loss alone.
    [[nodiscard]] bool gradientWantedFor(bool validationPass) const {
        return !isInferenceOnly() && !validationPass && trainingActive;
    }
    // Set by forward() before infer() (and by subclasses that run infer() from their own forward). A loss that writes
    // its gradient in infer() writes it only when this is true. True outside a forward pass, so a direct infer() call
    // computes everything as before.
    bool gradientWantedThisPass = true;

    bool featureInputReceived;
    bool labelsReceived;
    bool trainingActive = true;
    bool trainingBackpropPathPruned = false;
    uint32_t currentValidExampleCount = 0;
    bool batchCardinalitySet = false;

    uint32_t getPhysicalBatchCapacity() const {
        THOR_THROW_IF_FALSE(featureInput.has_value());
        const std::vector<uint64_t> dimensions = featureInput.value().getDimensions();
        THOR_THROW_IF_FALSE(!dimensions.empty());
        THOR_THROW_IF_FALSE(dimensions.front() >= 1);
        THOR_THROW_IF_FALSE(dimensions.front() <= std::numeric_limits<uint32_t>::max());
        return static_cast<uint32_t>(dimensions.front());
    }

    uint32_t getValidExampleCount() const {
        THOR_THROW_IF_FALSE(currentValidExampleCount != 0);
        const uint32_t physicalBatchCapacity = getPhysicalBatchCapacity();
        const uint32_t validExampleCount = currentValidExampleCount;
        THOR_THROW_IF_FALSE(validExampleCount >= 1);
        THOR_THROW_IF_FALSE(validExampleCount <= physicalBatchCapacity);
        return validExampleCount;
    }

    void recordBatchCardinality(uint32_t validExampleCount) {
        const uint32_t physicalBatchCapacity = getPhysicalBatchCapacity();
        const uint32_t resolvedValidExampleCount =
            validExampleCount == 0 ? physicalBatchCapacity : validExampleCount;
        THOR_THROW_IF_FALSE(resolvedValidExampleCount >= 1);
        THOR_THROW_IF_FALSE(resolvedValidExampleCount <= physicalBatchCapacity);
        if (batchCardinalitySet) {
            THOR_THROW_IF_FALSE(currentValidExampleCount == resolvedValidExampleCount);
            return;
        }
        currentValidExampleCount = resolvedValidExampleCount;
        batchCardinalitySet = true;
    }

    void finishBatchCardinality() {
        THOR_THROW_IF_FALSE(batchCardinalitySet);
        batchCardinalitySet = false;
    }

    void maskInvalidBatchTail(Tensor& tensor, const char* tensorRole) {
        const uint32_t physicalBatchCapacity = getPhysicalBatchCapacity();
        const uint32_t validExampleCount = getValidExampleCount();
        if (validExampleCount == physicalBatchCapacity)
            return;

        const std::vector<uint64_t> dimensions = tensor.getDimensions();
        if (dimensions.empty() || dimensions.front() != physicalBatchCapacity) {
            throw std::logic_error(std::string("Partial batches require ") + tensorRole +
                                   " to preserve the physical leading batch axis.");
        }
        zeroInvalidBatchTail(tensor, validExampleCount, stream);
    }

    // A loss whose infer() already leaves a partial batch's raw loss rows past its valid examples at zero, or whose
    // prediction-gradient tensor needs no zeroed tail (because infer() zeroes it, or nothing reads it), overrides these
    // so the separate zeroing launch is skipped.
    virtual bool lossTailNeedsZeroing() const { return true; }
    virtual bool predictionGradientTailNeedsZeroing() const { return true; }

    void maskInvalidLossTail() {
        THOR_THROW_IF_FALSE(featureOutput.has_value());
        if (lossTailNeedsZeroing())
            maskInvalidBatchTail(featureOutput.value(), "the raw loss tensor");
    }

    void maskInvalidPredictionGradientTail() {
        if (errorOutput.has_value() && predictionGradientTailNeedsZeroing())
            maskInvalidBatchTail(errorOutput.value(), "the prediction-gradient tensor");
    }

    // A partial batch's probabilities past its valid examples are zero, as its raw loss is.
    void maskInvalidProbabilitiesTail() {
        if (probabilitiesOutput.has_value())
            maskInvalidBatchTail(probabilitiesOutput.value(), "the probabilities tensor");
    }

    virtual void advanceDataIfReady(bool validationPass) {
        if (featureInputReceived && labelsReceived) {
            // DataStream waits for labels to arrive using the recurring
            // dependency event owned by this placed Loss.
            waitForLabelsReady();
            forward(std::nullopt, validationPass);
        } else {
            return;
        }

        if (nextLayer.has_value())
            nextLayer.value()->forward(featureOutput, validationPass, currentValidExampleCount);
        forwardProbabilitiesOutput(validationPass);

        if (isInferenceOnly() || validationPass || !trainingActive)
            return;

        // Initiate back propagation
        THOR_THROW_IF_FALSE(previousLayer.has_value());
        backward(std::nullopt, currentValidExampleCount);
    }
};

}  // namespace ThorImplementation

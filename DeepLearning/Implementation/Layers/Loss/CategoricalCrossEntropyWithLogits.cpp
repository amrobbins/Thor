#include "DeepLearning/Implementation/Layers/Loss/CategoricalCrossEntropyWithLogits.h"
#include "DeepLearning/Implementation/Layers/DistinctProducerStreamJoin.h"
#include "DeepLearning/Implementation/Layers/DistinctTargetStreamFanout.h"

#include <limits>
#include <set>
#include <stdexcept>
#include <string>

#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/ScopedGpu.h"

using namespace ThorImplementation;
using namespace std;

CategoricalCrossEntropyWithLogits::CategoricalCrossEntropyWithLogits(DataType lossDataType,
                                                                     optional<float> lossWeight,
                                                                     optional<uint32_t> raggedBatchSize)
    : Loss(lossDataType), lossWeight(normalizeLossWeight(lossWeight)), raggedBatchSize(raggedBatchSize) {
    if (raggedBatchSize.has_value())
        THOR_THROW_IF_FALSE(raggedBatchSize.value() > 0);
}

vector<uint64_t> CategoricalCrossEntropyWithLogits::rawLossDimensionsForFeatureInput(const vector<uint64_t> &featureInputDimensions) {
    THOR_THROW_IF_FALSE(featureInputDimensions.size() >= 1);
    THOR_THROW_IF_FALSE(featureInputDimensions.back() > 1);
    if (featureInputDimensions.size() == 1)
        return {1};
    return vector<uint64_t>(featureInputDimensions.begin(), featureInputDimensions.end() - 1);
}

optional<Tensor> CategoricalCrossEntropyWithLogits::createFeatureOutputTensor() {
    THOR_THROW_IF_FALSE(featureInput.has_value());
    return Tensor(featureInput.value().getPlacement(),
                  TensorDescriptor(lossDataType, rawLossDimensionsForFeatureInput(featureInput.value().getDescriptor().getDimensions())));
}

optional<Tensor> CategoricalCrossEntropyWithLogits::createErrorOutputTensor(bool backPropagateError) {
    if (backPropagateError && !isInferenceOnly()) {
        THOR_THROW_IF_FALSE(featureInput.has_value());
        return featureInput.value().clone();
    }
    return nullopt;
}

optional<Tensor> CategoricalCrossEntropyWithLogits::connectToPreviousLayer(Layer *previousLayer,
                                                                           optional<Tensor> featureInput,
                                                                           Stream stream,
                                                                           bool backPropagateError,
                                                                           int connectionType) {
    if (connectionType == ACTIVE_COUNT_CONNECTION_TYPE)
        return connectToActiveCountInputLayer(previousLayer, featureInput, stream);
    return Loss::connectToPreviousLayer(previousLayer, featureInput, stream, backPropagateError, connectionType);
}

optional<Tensor> CategoricalCrossEntropyWithLogits::connectToActiveCountInputLayer(Layer *activeCountLayer,
                                                                                   optional<Tensor> activeCount,
                                                                                   Stream activeCountStream) {
    (void)activeCountLayer;
    THOR_THROW_IF_FALSE(usesRaggedActiveCount());
    THOR_THROW_IF_FALSE(!activeCountInput.has_value());
    THOR_THROW_IF_FALSE(activeCount.has_value());
    THOR_THROW_IF_FALSE(activeCount.value().getDimensions() == vector<uint64_t>{1});
    THOR_THROW_IF_FALSE(activeCount.value().getDataType() == DataType::UINT32 || activeCount.value().getDataType() == DataType::UINT64);
    if (featureInput.has_value()) {
        THOR_THROW_IF_FALSE(featureInput.value().getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU);
        THOR_THROW_IF_FALSE(featureInput.value().getPlacement() == activeCount.value().getPlacement());
    }
    if (labelsInput.has_value())
        THOR_THROW_IF_FALSE(labelsInput.value().getPlacement() == activeCount.value().getPlacement());
    activeCountInput = activeCount;
    this->activeCountStream = activeCountStream;
    return nullopt;
}

void CategoricalCrossEntropyWithLogits::initialize() {
    Loss::initialize();
    activeCountReceived = false;
}

void CategoricalCrossEntropyWithLogits::cleanup() {
    activeCountReadyEvent = Event();
    auxiliaryInputsReusableEvent = Event();
    Loss::cleanup();
}

void CategoricalCrossEntropyWithLogits::compileImpl() {
    Layer::compileImpl();
    THOR_THROW_IF_FALSE(featureInput.has_value());
    THOR_THROW_IF_FALSE(featureOutput.has_value());
    THOR_THROW_IF_FALSE(labelsInput.has_value());
    THOR_THROW_IF_FALSE(featureInput.value().getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU);
    const DataType logitsDataType = featureInput.value().getDescriptor().getDataType();
    if (logitsDataType != DataType::FP16 && logitsDataType != DataType::BF16 && logitsDataType != DataType::FP32)
        throw invalid_argument("CategoricalCrossEntropyWithLogits: logits are FP16, BF16 or FP32.");
    THOR_THROW_IF_FALSE(featureOutput.value().getDescriptor().getDataType() == DataType::FP16 ||
                        featureOutput.value().getDescriptor().getDataType() == DataType::FP32);

    const vector<uint64_t> featureInputDimensions = featureInput.value().getDescriptor().getDimensions();
    THOR_THROW_IF_FALSE(featureInputDimensions.size() >= 1);
    THOR_THROW_IF_FALSE(featureInputDimensions.back() > 1);
    if (labelsInput.value().getDescriptor().getDimensions() != featureInputDimensions)
        throw invalid_argument("CategoricalCrossEntropyWithLogits: labels must have the logits' dimensions (one label a class).");
    const DataType labelsDataType = labelsInput.value().getDescriptor().getDataType();
    if (labelsDataType != logitsDataType && labelsDataType != DataType::FP32)
        throw invalid_argument("CategoricalCrossEntropyWithLogits: labels are in the logits' type or FP32.");
    THOR_THROW_IF_FALSE(labelsInput.value().isInitialized());
    THOR_THROW_IF_FALSE(labelsInput.value().getPlacement() == featureInput.value().getPlacement());
    THOR_THROW_IF_FALSE(featureOutput.value().getDescriptor().getDimensions() == rawLossDimensionsForFeatureInput(featureInputDimensions));

    uint64_t rows = 1;
    for (size_t i = 0; i + 1 < featureInputDimensions.size(); ++i) {
        THOR_THROW_IF_FALSE(featureInputDimensions[i] > 0);
        rows *= featureInputDimensions[i];
    }
    numRows = rows;
    if (usesRaggedActiveCount()) {
        // Tokenwise over packed [capacity, classes] values: the active count, not the examples, selects the rows.
        THOR_THROW_IF_FALSE(featureInputDimensions.size() == 2);
        THOR_THROW_IF_FALSE(activeCountInput.has_value());
        THOR_THROW_IF_FALSE(activeCountInput.value().isInitialized());
        THOR_THROW_IF_FALSE(activeCountInput.value().getPlacement() == featureInput.value().getPlacement());
    } else {
        THOR_THROW_IF_FALSE(!activeCountInput.has_value());
    }
    THOR_THROW_IF_FALSE(featureInputDimensions.back() <= 0x7FFFFFFFull);
    numClasses = static_cast<uint32_t>(featureInputDimensions.back());

    THOR_THROW_IF_FALSE(errorOutput.has_value() || isInferenceOnly());
    if (errorOutput.has_value()) {
        THOR_THROW_IF_FALSE(errorOutput.value().isInitialized());
        THOR_THROW_IF_FALSE(errorOutput.value().getDescriptor() == featureInput.value().getDescriptor());
        THOR_THROW_IF_FALSE(errorOutput.value().getPlacement() == featureInput.value().getPlacement());
    }
    if (probabilitiesOutput.has_value()) {
        THOR_THROW_IF_FALSE(probabilitiesOutput.value().isInitialized());
        THOR_THROW_IF_FALSE(probabilitiesOutput.value().getDescriptor() == featureInput.value().getDescriptor());
        THOR_THROW_IF_FALSE(probabilitiesOutput.value().getPlacement() == featureInput.value().getPlacement());
    }
}

void CategoricalCrossEntropyWithLogits::advanceDataIfReady(bool validationPass) {
    // The gradient is written with the loss, by the same launch, only when a backward pass will read it.
    gradientWantedThisPass = !validationPass && trainingActive && !isInferenceOnly();
    if (!usesRaggedActiveCount()) {
        Loss::advanceDataIfReady(validationPass);
        return;
    }
    if (!featureInputReceived || !labelsReceived || !activeCountReceived)
        return;
    detail::waitForDistinctProducerStreams(
        stream,
        2,
        [](std::size_t) { return true; },
        [&](std::size_t i) -> const Stream & { return i == 0 ? labelsStream : activeCountStream; },
        [&](std::size_t i) -> Event & { return i == 0 ? labelsReadyEvent : activeCountReadyEvent; });
    forward(nullopt, validationPass);

    if (nextLayer.has_value())
        nextLayer.value()->forward(featureOutput, validationPass, currentValidExampleCount);
    forwardProbabilitiesOutput(validationPass);
    if (isInferenceOnly() || validationPass || !trainingActive)
        return;
    THOR_THROW_IF_FALSE(previousLayer.has_value());
    backward(nullopt, currentValidExampleCount);
}

uint32_t CategoricalCrossEntropyWithLogits::resolveRaggedValidExampleCount(uint32_t validExampleCount) const {
    THOR_THROW_IF_FALSE(raggedBatchSize.has_value());
    const uint32_t resolved = validExampleCount == 0 ? raggedBatchSize.value() : validExampleCount;
    THOR_THROW_IF_FALSE(resolved > 0);
    THOR_THROW_IF_FALSE(resolved <= raggedBatchSize.value());
    return resolved;
}

void CategoricalCrossEntropyWithLogits::forward(optional<Tensor> inputTensor, bool validationPass, uint32_t validExampleCount) {
    if (!usesRaggedActiveCount()) {
        Loss::forward(inputTensor, validationPass, validExampleCount);
        return;
    }
    THOR_THROW_IF_FALSE(running);
    THOR_THROW_IF_FALSE(labelsStream.isInitialized());
    THOR_THROW_IF_FALSE(labelsInput.has_value());
    THOR_THROW_IF_FALSE(featureOutput.has_value());
    THOR_THROW_IF_FALSE(featureInput.has_value());
    THOR_THROW_IF_FALSE(activeCountInput.has_value());
    if (!isInferenceOnly()) {
        THOR_THROW_IF_FALSE(errorOutput.has_value());
        THOR_THROW_IF_FALSE(errorOutput.value().isInitialized());
    }

    if (inputTensor.has_value()) {
        // The examples of the batch (ragged: at most B); the tokens are the active count's.
        const uint32_t resolved = resolveRaggedValidExampleCount(validExampleCount);
        if (batchCardinalitySet) {
            THOR_THROW_IF_FALSE(currentValidExampleCount == resolved);
        } else {
            currentValidExampleCount = resolved;
            batchCardinalitySet = true;
        }
        if (inputTensor.value() == featureInput.value()) {
            forwardFeatures(inputTensor.value(), validationPass);
        } else if (inputTensor.value() == labelsInput.value()) {
            forwardLabels(inputTensor.value(), validationPass);
        } else if (inputTensor.value() == activeCountInput.value()) {
            THOR_THROW_IF_FALSE(!activeCountReceived);
            activeCountReceived = true;
            advanceDataIfReady(validationPass);
        } else {
            THOR_UNREACHABLE();
        }
        return;
    }

    THOR_THROW_IF_FALSE(featureInputReceived && labelsReceived && activeCountReceived);
    featureInputReceived = false;
    labelsReceived = false;
    activeCountReceived = false;
    THOR_THROW_IF_FALSE(batchCardinalitySet);
    batchCardinalitySet = false;

    infer(featureInput, featureOutput, stream);  // the active tokens only: no example tail to mask

    // The active count is read by this launch alone; the labels too unless a backward pass follows (it publishes them).
    const bool releaseLabels = isInferenceOnly() || validationPass || !trainingActive;
    detail::recordCompletionAndWaitOnDistinctTargetStreams(
        stream,
        auxiliaryInputsReusableEvent,
        2,
        [&](std::size_t i) { return i == 0 ? true : releaseLabels; },
        [&](std::size_t i) -> const Stream & { return i == 0 ? activeCountStream : labelsStream; });
}

void CategoricalCrossEntropyWithLogits::backward(optional<Tensor> errorInput, uint32_t validExampleCount) {
    if (!usesRaggedActiveCount()) {
        Loss::backward(errorInput, validExampleCount);
        return;
    }
    THOR_THROW_IF_FALSE(running);
    THOR_THROW_IF_FALSE(!errorInput.has_value());
    THOR_THROW_IF_FALSE(labelsInput.has_value() && labelsInput.value().isInitialized());
    THOR_THROW_IF_FALSE(errorOutput.has_value() && errorOutput.value().isInitialized());
    THOR_THROW_IF_FALSE(labelsStream.isInitialized());
    const uint32_t resolved = validExampleCount == 0 ? currentValidExampleCount : resolveRaggedValidExampleCount(validExampleCount);
    THOR_THROW_IF_FALSE(resolved == currentValidExampleCount);
    // dL/dlogits was written by the forward launch over the active tokens; no example tail masking (the packed extent
    // is the active count's).
    backProp(labelsInput, featureInput, errorOutput, stream);
    markLabelsReusableAfterCompute();
    if (previousLayer.has_value())
        previousLayer.value()->backward(errorOutput, resolved);
}

optional<uint64_t> CategoricalCrossEntropyWithLogits::publishedActiveRows(uint64_t validExamples) const {
    THOR_THROW_IF_FALSE(activeCountInput.has_value());
    const uint64_t examples = validExamples == 0 ? raggedBatchSize.value() : validExamples;
    if (examples > raggedBatchSize.value()) return nullopt;
    const optional<uint64_t> active = examples == raggedBatchSize.value()
                                          ? RowPartitionRuntime::getPublishedHostActiveValueCountIfAvailable(activeCountInput.value())
                                          : RowPartitionRuntime::getPublishedHostOffsetIfAvailable(activeCountInput.value(), examples);
    if (!active.has_value() || active.value() > numRows) return nullopt;
    return active;
}

uint64_t CategoricalCrossEntropyWithLogits::logicalByteCountForward(uint64_t validExampleCount) {
    if (!usesRaggedActiveCount()) return Loss::logicalByteCountForward(validExampleCount);
    if (!activeCountInput.has_value() || !featureInput.has_value() || !labelsInput.has_value() || !featureOutput.has_value() ||
        numRows == 0)
        return 0;
    const optional<uint64_t> activeRows = publishedActiveRows(validExampleCount);
    if (!activeRows.has_value()) return 0;
    // Every tensor here is [capacity, ...]: its bytes a row times the active rows (as the sparse-label loss counts).
    uint64_t bytes = 0;
    for (const Tensor &tensor : {featureInput.value(), labelsInput.value(), featureOutput.value()})
        bytes = checkedLogicalByteAdd(bytes, tensor.getArraySizeInBytes() / numRows * activeRows.value(), "Ragged CE forward");
    if (probabilitiesOutput.has_value())
        bytes = checkedLogicalByteAdd(bytes, probabilitiesOutput.value().getArraySizeInBytes() / numRows * activeRows.value(),
                                      "Ragged CE forward probabilities");
    return bytes;
}

uint64_t CategoricalCrossEntropyWithLogits::logicalByteCountBackward(uint64_t validExampleCount) {
    if (!usesRaggedActiveCount()) return Loss::logicalByteCountBackward(validExampleCount);
    if (!trainingActive || isInferenceOnly()) return 0;
    if (!activeCountInput.has_value() || !featureInput.has_value() || !labelsInput.has_value() || !errorOutput.has_value() ||
        numRows == 0)
        return 0;
    const optional<uint64_t> activeRows = publishedActiveRows(validExampleCount);
    if (!activeRows.has_value()) return 0;
    // The gradient (written by the forward launch, from the logits and labels), counted here as the sparse-label loss does.
    uint64_t bytes = 0;
    for (const Tensor &tensor : {featureInput.value(), labelsInput.value(), errorOutput.value()})
        bytes = checkedLogicalByteAdd(bytes, tensor.getArraySizeInBytes() / numRows * activeRows.value(), "Ragged CE backward");
    return bytes;
}

void CategoricalCrossEntropyWithLogits::ensureNoDeviceCrossing() {
    Loss::ensureNoDeviceCrossing();
    if (activeCountInput.has_value()) {
        if (featureInput.has_value())
            THOR_THROW_IF_FALSE(activeCountInput.value().getPlacement() == featureInput.value().getPlacement());
        if (labelsInput.has_value())
            THOR_THROW_IF_FALSE(activeCountInput.value().getPlacement() == labelsInput.value().getPlacement());
    }
}

vector<Stream> CategoricalCrossEntropyWithLogits::getProcessingStreams() {
    vector<Stream> processingStreams = Loss::getProcessingStreams();
    if (activeCountStream.isInitialized())
        processingStreams.push_back(activeCountStream);
    return processingStreams;
}

vector<Event> CategoricalCrossEntropyWithLogits::getSynchronizeEvents() {
    vector<Event> events;
    set<uint64_t> synchronizedStreamIds;
    appendSynchronizeEvent(events, synchronizedStreamIds, stream);
    appendSynchronizeEvent(events, synchronizedStreamIds, labelsStream);
    appendSynchronizeEvent(events, synchronizedStreamIds, activeCountStream);
    return events;
}

uint64_t CategoricalCrossEntropyWithLogits::validRowsThisBatch() const {
    const vector<uint64_t> dimensions = featureInput.value().getDescriptor().getDimensions();
    if (dimensions.size() < 2)
        return numRows;  // a single row [classes]: no batch axis
    const uint64_t capacity = getPhysicalBatchCapacity();
    THOR_THROW_IF_FALSE(numRows % capacity == 0);
    return numRows / capacity * getValidExampleCount();
}

void CategoricalCrossEntropyWithLogits::infer(optional<Tensor> logits, optional<Tensor> loss, Stream stream) {
    THOR_THROW_IF_FALSE(logits.has_value());
    THOR_THROW_IF_FALSE(loss.has_value());
    THOR_THROW_IF_FALSE(labelsInput.has_value());
    THOR_THROW_IF_FALSE(compiled);
    ScopedGpu scopedGpu(logits.value().getPlacement().getDeviceNum());

    CategoricalCrossEntropyWithLogitsArgs args;
    args.logits = logits.value().getMemPtr();
    args.logitsDataType = logits.value().getDescriptor().getDataType();
    args.labels = labelsInput.value().getMemPtr();
    args.labelsDataType = labelsInput.value().getDescriptor().getDataType();
    args.gradient = gradientWantedThisPass && errorOutput.has_value() ? errorOutput.value().getMemPtr() : nullptr;
    args.probabilities = probabilitiesOutput.has_value() ? probabilitiesOutput.value().getMemPtr() : nullptr;
    args.loss = loss.value().getMemPtr();
    args.lossDataType = loss.value().getDescriptor().getDataType();
    if (!usesRaggedActiveCount()) {
        // The rows of the batch's valid examples only: the tails of the loss, gradient and probabilities are zeroed by Loss.
        args.rows = validRowsThisBatch();
    } else {
        // The active tokens, from the host partition the carrier's input published for this batch before notifying its
        // consumers; without one (a fixture with no network, a partition made on the device) the kernel reads the
        // device count, over a launch sized for the capacity.
        const optional<uint64_t> published = RowPartitionRuntime::getPublishedHostActiveValueCountIfAvailable(activeCountInput.value());
        if (published.has_value()) {
            if (published.value() > numRows)
                throw runtime_error("CategoricalCrossEntropyWithLogits: " + to_string(published.value()) +
                                    " active rows published against a capacity of " + to_string(numRows) + ".");
            args.rows = published.value();
        } else {
            args.rows = numRows;
            args.activeRowCount = activeCountInput.value().getMemPtr();
            args.activeRowCountDataType = activeCountInput.value().getDataType();
        }
    }
    args.classes = numClasses;
    const float weight = materializeLossWeight(lossWeight);
    args.gradientScale = static_cast<float>(lossScalingFactor) * weight;
    args.lossScale = weight;
    launchCategoricalCrossEntropyWithLogits(args, stream);
}

void CategoricalCrossEntropyWithLogits::backProp(optional<Tensor> labels, optional<Tensor> logits, optional<Tensor> lossGradient, Stream stream) {
    // dL/dlogits was written by the forward launch.
    (void)labels;
    (void)logits;
    (void)stream;
    THOR_THROW_IF_FALSE(lossGradient.has_value());
}

string CategoricalCrossEntropyWithLogits::getType() { return "CategoricalCrossEntropyWithLogits"; }

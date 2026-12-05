#include "DeepLearning/Implementation/Layers/Loss/SparseCategoricalCrossEntropyWithLogits.h"
#include "DeepLearning/Implementation/Layers/DistinctProducerStreamJoin.h"
#include "DeepLearning/Implementation/Layers/DistinctTargetStreamFanout.h"

#include <limits>
#include <stdexcept>
#include <string>

#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "Utilities/Common/ScopedGpu.h"

using namespace ThorImplementation;
using namespace std;

namespace {

uint64_t productDimensions(const vector<uint64_t> &dims, size_t begin, size_t end) {
    uint64_t result = 1;
    THOR_THROW_IF_FALSE(begin <= end && end <= dims.size());
    for (size_t i = begin; i < end; ++i) {
        THOR_THROW_IF_FALSE(dims[i] > 0);
        result *= dims[i];
    }
    return result;
}

bool isSupportedMaskType(DataType dataType) {
    return dataType == DataType::BOOLEAN || dataType == DataType::UINT8 || dataType == DataType::FP16 || dataType == DataType::FP32;
}

}  // namespace

SparseCategoricalCrossEntropyWithLogits::SparseCategoricalCrossEntropyWithLogits(DataType lossDataType,
                                                                                 optional<float> lossWeight,
                                                                                 optional<uint32_t> ignoreIndex,
                                                                                 optional<uint32_t> raggedBatchSize,
                                                                                 float labelSmoothing)
    : Loss(lossDataType),
      ignoreIndex(ignoreIndex),
      lossWeight(normalizeLossWeight(lossWeight)),
      raggedBatchSize(raggedBatchSize),
      labelSmoothing(labelSmoothing) {
    if (raggedBatchSize.has_value())
        THOR_THROW_IF_FALSE(raggedBatchSize.value() > 0);
    if (!(labelSmoothing >= 0.0f && labelSmoothing <= 1.0f))
        throw std::invalid_argument("SparseCategoricalCrossEntropyWithLogits: label smoothing is 0 .. 1, got " +
                                    std::to_string(labelSmoothing) + ".");
}

vector<uint64_t> SparseCategoricalCrossEntropyWithLogits::rawLossDimensionsForFeatureInput(const vector<uint64_t> &featureInputDimensions) {
    THOR_THROW_IF_FALSE(featureInputDimensions.size() >= 1);
    THOR_THROW_IF_FALSE(featureInputDimensions.back() > 1);
    if (featureInputDimensions.size() == 1)
        return {1};
    return vector<uint64_t>(featureInputDimensions.begin(), featureInputDimensions.end() - 1);
}

bool SparseCategoricalCrossEntropyWithLogits::sparseLabelOrMaskDimensionsMatchFeaturePrefix(
    const vector<uint64_t> &candidateDimensions, const vector<uint64_t> &featureInputDimensions) {
    THOR_THROW_IF_FALSE(featureInputDimensions.size() >= 1);
    const size_t prefixRank = featureInputDimensions.size() - 1;
    if (prefixRank == 0) {
        return candidateDimensions.size() == 1 && candidateDimensions[0] == 1;
    }
    if (candidateDimensions.size() == prefixRank) {
        for (size_t i = 0; i < prefixRank; ++i) {
            if (candidateDimensions[i] != featureInputDimensions[i])
                return false;
        }
        return true;
    }
    if (candidateDimensions.size() == prefixRank + 1 && candidateDimensions.back() == 1) {
        for (size_t i = 0; i < prefixRank; ++i) {
            if (candidateDimensions[i] != featureInputDimensions[i])
                return false;
        }
        return true;
    }
    return false;
}

optional<Tensor> SparseCategoricalCrossEntropyWithLogits::createFeatureOutputTensor() {
    THOR_THROW_IF_FALSE(featureInput.has_value());
    return Tensor(featureInput.value().getPlacement(),
                  TensorDescriptor(lossDataType, rawLossDimensionsForFeatureInput(featureInput.value().getDescriptor().getDimensions())));
}

optional<Tensor> SparseCategoricalCrossEntropyWithLogits::createErrorOutputTensor(bool backPropagateError) {
    if (backPropagateError && !isInferenceOnly()) {
        THOR_THROW_IF_FALSE(featureInput.has_value());
        return featureInput.value().clone();
    }
    return nullopt;
}

optional<Tensor> SparseCategoricalCrossEntropyWithLogits::connectToPreviousLayer(Layer *previousLayer,
                                                                                 optional<Tensor> featureInput,
                                                                                 Stream stream,
                                                                                 bool backPropagateError,
                                                                                 int connectionType) {
    if (connectionType == static_cast<int>(ConnectionType::FORWARD_BACKWARD)) {
        return connectToPredictionsInputLayer(previousLayer, featureInput, stream, backPropagateError);
    } else if (connectionType == static_cast<int>(ConnectionType::LABELS)) {
        return connectToLabelsInputLayer(previousLayer, featureInput, stream);
    } else if (connectionType == MASK_CONNECTION_TYPE) {
        return connectToMaskInputLayer(previousLayer, featureInput, stream);
    } else if (connectionType == ACTIVE_COUNT_CONNECTION_TYPE) {
        return connectToActiveCountInputLayer(previousLayer, featureInput, stream);
    }
    THOR_UNREACHABLE();
}

optional<Tensor> SparseCategoricalCrossEntropyWithLogits::connectToMaskInputLayer(Layer *maskLayer, optional<Tensor> mask, Stream maskStream) {
    (void)maskLayer;
    THOR_THROW_IF_FALSE(!maskInput.has_value());
    THOR_THROW_IF_FALSE(mask.has_value());

    if (featureInput.has_value()) {
        THOR_THROW_IF_FALSE(featureInput.value().getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU);
        THOR_THROW_IF_FALSE(featureInput.value().getPlacement() == mask.value().getPlacement());
    }
    if (labelsInput.has_value()) {
        THOR_THROW_IF_FALSE(labelsInput.value().getPlacement() == mask.value().getPlacement());
    }

    maskInput = mask;
    this->maskStream = maskStream;
    return nullopt;
}

optional<Tensor> SparseCategoricalCrossEntropyWithLogits::connectToActiveCountInputLayer(
    Layer *activeCountLayer, optional<Tensor> activeCount, Stream activeCountStream) {
    (void)activeCountLayer;
    THOR_THROW_IF_FALSE(usesRaggedActiveCount());
    THOR_THROW_IF_FALSE(!activeCountInput.has_value());
    THOR_THROW_IF_FALSE(activeCount.has_value());
    THOR_THROW_IF_FALSE(activeCount.value().getDimensions() == vector<uint64_t>{1});
    THOR_THROW_IF_FALSE(activeCount.value().getDataType() == DataType::UINT32 ||
                        activeCount.value().getDataType() == DataType::UINT64);

    if (featureInput.has_value()) {
        THOR_THROW_IF_FALSE(featureInput.value().getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU);
        THOR_THROW_IF_FALSE(featureInput.value().getPlacement() == activeCount.value().getPlacement());
    }
    if (labelsInput.has_value())
        THOR_THROW_IF_FALSE(labelsInput.value().getPlacement() == activeCount.value().getPlacement());
    if (maskInput.has_value())
        THOR_THROW_IF_FALSE(maskInput.value().getPlacement() == activeCount.value().getPlacement());

    activeCountInput = activeCount;
    this->activeCountStream = activeCountStream;
    return nullopt;
}

void SparseCategoricalCrossEntropyWithLogits::initialize() {
    Loss::initialize();
    maskReceived = false;
    activeCountReceived = false;
}

void SparseCategoricalCrossEntropyWithLogits::cleanup() {
    maskReadyEvent = Event();
    activeCountReadyEvent = Event();
    auxiliaryInputsReusableEvent = Event();
    Loss::cleanup();
}

void SparseCategoricalCrossEntropyWithLogits::compileImpl() {
    Layer::compileImpl();
    THOR_THROW_IF_FALSE(featureInput.has_value());
    THOR_THROW_IF_FALSE(featureOutput.has_value());
    THOR_THROW_IF_FALSE(labelsInput.has_value());
    THOR_THROW_IF_FALSE(featureInput.value().getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU);
    THOR_THROW_IF_FALSE(featureInput.value().getDescriptor().getDataType() == DataType::FP16 ||
                        featureInput.value().getDescriptor().getDataType() == DataType::BF16 ||
                        featureInput.value().getDescriptor().getDataType() == DataType::FP32);
    THOR_THROW_IF_FALSE(featureOutput.value().getDescriptor().getDataType() == DataType::FP16 ||
                        featureOutput.value().getDescriptor().getDataType() == DataType::FP32);

    const DataType labelsDataType = labelsInput.value().getDescriptor().getDataType();
    THOR_THROW_IF_FALSE(labelsDataType == DataType::UINT8 || labelsDataType == DataType::UINT16 || labelsDataType == DataType::UINT32);

    const vector<uint64_t> featureInputDimensions = featureInput.value().getDescriptor().getDimensions();
    THOR_THROW_IF_FALSE(featureInputDimensions.size() >= 1);
    THOR_THROW_IF_FALSE(featureInputDimensions.back() > 1);
    THOR_THROW_IF_FALSE(sparseLabelOrMaskDimensionsMatchFeaturePrefix(labelsInput.value().getDescriptor().getDimensions(), featureInputDimensions));
    THOR_THROW_IF_FALSE(featureOutput.value().getDescriptor().getDimensions() == rawLossDimensionsForFeatureInput(featureInputDimensions));

    if (usesRaggedActiveCount()) {
        THOR_THROW_IF_FALSE(activeCountInput.has_value());
        THOR_THROW_IF_FALSE(activeCountInput.value().isInitialized());
        THOR_THROW_IF_FALSE(activeCountInput.value().getPlacement() == featureInput.value().getPlacement());
        THOR_THROW_IF_FALSE(activeCountInput.value().getDimensions() == vector<uint64_t>{1});
        THOR_THROW_IF_FALSE(activeCountInput.value().getDataType() == DataType::UINT32 ||
                            activeCountInput.value().getDataType() == DataType::UINT64);
        // Ragged sparse CE is tokenwise over packed [capacity, C] values. The
        // runtime active-count scalar, not a product of logical dimensions,
        // selects the valid prefix within this capacity.
        THOR_THROW_IF_FALSE(featureInputDimensions.size() == 2);
    } else {
        THOR_THROW_IF_FALSE(!activeCountInput.has_value());
    }

    const uint64_t effectiveRows = usesRaggedActiveCount()
                                       ? featureInputDimensions.front()
                                       : (featureInputDimensions.size() == 1
                                              ? 1
                                              : productDimensions(featureInputDimensions, 0, featureInputDimensions.size() - 1));
    THOR_THROW_IF_FALSE(effectiveRows <= numeric_limits<uint32_t>::max());
    numRows = static_cast<uint32_t>(effectiveRows);
    THOR_THROW_IF_FALSE(featureInputDimensions.back() <= numeric_limits<uint32_t>::max());
    numClasses = static_cast<uint32_t>(featureInputDimensions.back());

    THOR_THROW_IF_FALSE(errorOutput.has_value() || isInferenceOnly());
    if (errorOutput.has_value()) {
        THOR_THROW_IF_FALSE(errorOutput.value().isInitialized());
        THOR_THROW_IF_FALSE(errorOutput.value().getDescriptor() == featureInput.value().getDescriptor());
        THOR_THROW_IF_FALSE(errorOutput.value().getPlacement() == featureInput.value().getPlacement());
    }

    THOR_THROW_IF_FALSE(labelsInput.value().isInitialized());
    THOR_THROW_IF_FALSE(labelsInput.value().getPlacement() == featureInput.value().getPlacement());

    if (maskInput.has_value()) {
        THOR_THROW_IF_FALSE(maskInput.value().isInitialized());
        THOR_THROW_IF_FALSE(maskInput.value().getPlacement() == featureInput.value().getPlacement());
        THOR_THROW_IF_FALSE(sparseLabelOrMaskDimensionsMatchFeaturePrefix(maskInput.value().getDescriptor().getDimensions(), featureInputDimensions));
        THOR_THROW_IF_FALSE(isSupportedMaskType(maskInput.value().getDescriptor().getDataType()));
    }

    if (probabilitiesOutput.has_value()) {
        THOR_THROW_IF_FALSE(probabilitiesOutput.value().isInitialized());
        THOR_THROW_IF_FALSE(probabilitiesOutput.value().getDescriptor() == featureInput.value().getDescriptor());
        THOR_THROW_IF_FALSE(probabilitiesOutput.value().getPlacement() == featureInput.value().getPlacement());
    }
}

uint32_t SparseCategoricalCrossEntropyWithLogits::resolveRaggedValidExampleCount(uint32_t validExampleCount) const {
    THOR_THROW_IF_FALSE(raggedBatchSize.has_value());
    const uint32_t resolved = validExampleCount == 0 ? raggedBatchSize.value() : validExampleCount;
    THOR_THROW_IF_FALSE(resolved > 0);
    THOR_THROW_IF_FALSE(resolved <= raggedBatchSize.value());
    return resolved;
}

void SparseCategoricalCrossEntropyWithLogits::recordCurrentBatchCardinality(uint32_t validExampleCount) {
    if (!usesRaggedActiveCount()) {
        recordBatchCardinality(validExampleCount);
        return;
    }

    const uint32_t resolved = resolveRaggedValidExampleCount(validExampleCount);
    if (batchCardinalitySet) {
        THOR_THROW_IF_FALSE(currentValidExampleCount == resolved);
        return;
    }
    currentValidExampleCount = resolved;
    batchCardinalitySet = true;
}

void SparseCategoricalCrossEntropyWithLogits::finishCurrentBatchCardinality() {
    if (!usesRaggedActiveCount()) {
        finishBatchCardinality();
        return;
    }
    THOR_THROW_IF_FALSE(batchCardinalitySet);
    batchCardinalitySet = false;
}

void SparseCategoricalCrossEntropyWithLogits::infer(optional<Tensor> logits, optional<Tensor> loss, Stream stream) {
    THOR_THROW_IF_FALSE(logits.has_value());
    THOR_THROW_IF_FALSE(loss.has_value());
    THOR_THROW_IF_FALSE(labelsInput.has_value());
    THOR_THROW_IF_FALSE(compiled);

    ScopedGpu scopedGpu(logits.value().getPlacement().getDeviceNum());
    launchForCurrentTypes();
}

void SparseCategoricalCrossEntropyWithLogits::backProp(optional<Tensor> labels, optional<Tensor> logits, optional<Tensor> lossGradient, Stream stream) {
    (void)labels;
    (void)logits;
    (void)stream;
    THOR_THROW_IF_FALSE(lossGradient.has_value());
    THOR_THROW_IF_FALSE(lossGradient.value().getDataType() == DataType::FP32 || lossGradient.value().getDataType() == DataType::FP16 ||
                        lossGradient.value().getDataType() == DataType::BF16);
}

void SparseCategoricalCrossEntropyWithLogits::forward(optional<Tensor> inputTensor, bool validationPass, uint32_t validExampleCount) {
    THOR_THROW_IF_FALSE(running);
    THOR_THROW_IF_FALSE(labelsStream.isInitialized());
    THOR_THROW_IF_FALSE(labelsInput.has_value());
    THOR_THROW_IF_FALSE(featureOutput.has_value());
    THOR_THROW_IF_FALSE(featureInput.has_value());
    if (!isInferenceOnly()) {
        THOR_THROW_IF_FALSE(errorOutput.has_value());
        THOR_THROW_IF_FALSE(errorOutput.value().isInitialized());
    }

    if (inputTensor.has_value()) {
        recordCurrentBatchCardinality(validExampleCount);
        if (inputTensor.value() == featureInput.value()) {
            forwardFeatures(inputTensor.value(), validationPass);
            return;
        }
        if (inputTensor.value() == labelsInput.value()) {
            forwardLabels(inputTensor.value(), validationPass);
            return;
        }
        if (maskInput.has_value() && inputTensor.value() == maskInput.value()) {
            THOR_THROW_IF_FALSE(maskReceived == false);
            maskReceived = true;
            advanceDataIfReady(validationPass);
            return;
        }
        if (activeCountInput.has_value() && inputTensor.value() == activeCountInput.value()) {
            THOR_THROW_IF_FALSE(activeCountReceived == false);
            activeCountReceived = true;
            advanceDataIfReady(validationPass);
            return;
        }
        THOR_UNREACHABLE();
    }

    THOR_THROW_IF_FALSE(!inputTensor.has_value());
    THOR_THROW_IF_FALSE(featureInputReceived);
    THOR_THROW_IF_FALSE(labelsReceived);
    THOR_THROW_IF_FALSE(!maskInput.has_value() || maskReceived);
    THOR_THROW_IF_FALSE(!usesRaggedActiveCount() || activeCountReceived);
    featureInputReceived = false;
    labelsReceived = false;
    maskReceived = false;
    activeCountReceived = false;
    finishCurrentBatchCardinality();

    // The gradient is written with the loss, by the same launch. A validation pass, or an inactive loss, has no
    // backward pass to read it, so that launch computes the loss alone.
    gradientWantedThisPass = gradientWantedFor(validationPass);
    infer(featureInput, featureOutput, stream);
    if (!usesRaggedActiveCount()) {
        maskInvalidLossTail();
        maskInvalidProbabilitiesTail();
    }

    const bool releaseLabelsAfterForward = !gradientWantedThisPass;
    detail::recordCompletionAndWaitOnDistinctTargetStreams(
        stream,
        auxiliaryInputsReusableEvent,
        /*logicalTargetCount=*/3,
        [&](std::size_t i) {
            if (i == 0) return maskInput.has_value();
            if (i == 1) return activeCountInput.has_value();
            return releaseLabelsAfterForward;
        },
        [&](std::size_t i) -> const Stream& {
            if (i == 0) return maskStream;
            if (i == 1) return activeCountStream;
            return labelsStream;
        });

    if (nextLayer.has_value())
        nextLayer.value()->forward(featureOutput, validationPass, currentValidExampleCount);
    forwardProbabilitiesOutput(validationPass);

    // No backward pass in validation, inference, or for an inactive loss (as in Loss::advanceDataIfReady).
    if (!gradientWantedThisPass)
        return;

    THOR_THROW_IF_FALSE(previousLayer.has_value());
    backward(nullopt, currentValidExampleCount);
}

void SparseCategoricalCrossEntropyWithLogits::backward(optional<Tensor> errorInput, uint32_t validExampleCount) {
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

    // The logits-native kernel materializes dL/dlogits during infer(). backProp
    // preserves the ordinary Loss contract but must not apply dense
    // valid-example tail masking: packed token extent is controlled solely by
    // DEVICE_ACTIVE_COUNT.
    backProp(labelsInput, featureInput, errorOutput, stream);
    markLabelsReusableAfterCompute();

    if (previousLayer.has_value())
        previousLayer.value()->backward(errorOutput, resolved);
}


uint64_t SparseCategoricalCrossEntropyWithLogits::logicalByteCountForward(uint64_t validExampleCount) {
    if (!usesRaggedActiveCount()) return Loss::logicalByteCountForward(validExampleCount);
    if (!activeCountInput.has_value() || !featureInput.has_value() || !labelsInput.has_value() ||
        !featureOutput.has_value() || numRows == 0) {
        return 0;
    }
    const uint64_t validRows = validExampleCount == 0 ? raggedBatchSize.value() : validExampleCount;
    if (validRows > raggedBatchSize.value()) return 0;
    const std::optional<uint64_t> activeRows =
        validRows == raggedBatchSize.value()
            ? RowPartitionRuntime::getPublishedHostActiveValueCountIfAvailable(activeCountInput.value())
            : RowPartitionRuntime::getPublishedHostOffsetIfAvailable(activeCountInput.value(), validRows);
    if (!activeRows.has_value() || activeRows.value() > numRows) return 0;

    auto activeBytes = [&](const Tensor& tensor) -> std::optional<uint64_t> {
        if (tensor.getArraySizeInBytes() % numRows != 0) return std::nullopt;
        const uint64_t bytesPerRow = tensor.getArraySizeInBytes() / numRows;
        if (bytesPerRow != 0 && activeRows.value() > std::numeric_limits<uint64_t>::max() / bytesPerRow)
            return std::nullopt;
        return activeRows.value() * bytesPerRow;
    };

    const auto logitsBytes = activeBytes(featureInput.value());
    const auto labelsBytes = activeBytes(labelsInput.value());
    const auto lossBytes = activeBytes(featureOutput.value());
    if (!logitsBytes.has_value() || !labelsBytes.has_value() || !lossBytes.has_value()) return 0;
    uint64_t bytes = checkedLogicalByteAdd(logitsBytes.value(), labelsBytes.value(), "Ragged sparse CE forward inputs");
    if (maskInput.has_value()) {
        const auto maskBytes = activeBytes(maskInput.value());
        if (!maskBytes.has_value()) return 0;
        bytes = checkedLogicalByteAdd(bytes, maskBytes.value(), "Ragged sparse CE forward mask");
    }
    if (probabilitiesOutput.has_value()) {
        const auto probabilitiesBytes = activeBytes(probabilitiesOutput.value());
        if (!probabilitiesBytes.has_value()) return 0;
        bytes = checkedLogicalByteAdd(bytes, probabilitiesBytes.value(), "Ragged sparse CE forward probabilities");
    }
    return checkedLogicalByteAdd(bytes, lossBytes.value(), "Ragged sparse CE forward output");
}

uint64_t SparseCategoricalCrossEntropyWithLogits::logicalByteCountBackward(uint64_t validExampleCount) {
    if (!usesRaggedActiveCount()) return Loss::logicalByteCountBackward(validExampleCount);
    if (!trainingActive || isInferenceOnly()) return 0;
    if (!activeCountInput.has_value() || !featureInput.has_value() || !labelsInput.has_value() ||
        !errorOutput.has_value() || numRows == 0) {
        return 0;
    }
    const uint64_t validRows = validExampleCount == 0 ? raggedBatchSize.value() : validExampleCount;
    if (validRows > raggedBatchSize.value()) return 0;
    const std::optional<uint64_t> activeRows =
        validRows == raggedBatchSize.value()
            ? RowPartitionRuntime::getPublishedHostActiveValueCountIfAvailable(activeCountInput.value())
            : RowPartitionRuntime::getPublishedHostOffsetIfAvailable(activeCountInput.value(), validRows);
    if (!activeRows.has_value() || activeRows.value() > numRows) return 0;

    auto activeBytes = [&](const Tensor& tensor) -> std::optional<uint64_t> {
        if (tensor.getArraySizeInBytes() % numRows != 0) return std::nullopt;
        const uint64_t bytesPerRow = tensor.getArraySizeInBytes() / numRows;
        if (bytesPerRow != 0 && activeRows.value() > std::numeric_limits<uint64_t>::max() / bytesPerRow)
            return std::nullopt;
        return activeRows.value() * bytesPerRow;
    };

    const auto logitsBytes = activeBytes(featureInput.value());
    const auto labelsBytes = activeBytes(labelsInput.value());
    const auto gradientBytes = activeBytes(errorOutput.value());
    if (!logitsBytes.has_value() || !labelsBytes.has_value() || !gradientBytes.has_value()) return 0;
    uint64_t bytes = checkedLogicalByteAdd(logitsBytes.value(), labelsBytes.value(), "Ragged sparse CE backward inputs");
    if (maskInput.has_value()) {
        const auto maskBytes = activeBytes(maskInput.value());
        if (!maskBytes.has_value()) return 0;
        bytes = checkedLogicalByteAdd(bytes, maskBytes.value(), "Ragged sparse CE backward mask");
    }
    return checkedLogicalByteAdd(bytes, gradientBytes.value(), "Ragged sparse CE backward output");
}

void SparseCategoricalCrossEntropyWithLogits::advanceDataIfReady(bool validationPass) {
    if (featureInputReceived && labelsReceived && (!maskInput.has_value() || maskReceived) &&
        (!usesRaggedActiveCount() || activeCountReceived)) {
        detail::waitForDistinctProducerStreams(
            stream,
            3,
            [&](std::size_t i) {
                if (i == 0) return true;
                if (i == 1) return maskInput.has_value();
                return activeCountInput.has_value();
            },
            [&](std::size_t i) -> const Stream& {
                if (i == 0) return labelsStream;
                if (i == 1) return maskStream;
                return activeCountStream;
            },
            [&](std::size_t i) -> Event& {
                if (i == 0) return labelsReadyEvent;
                if (i == 1) return maskReadyEvent;
                return activeCountReadyEvent;
            });
        forward(nullopt, validationPass);
    }
}

void SparseCategoricalCrossEntropyWithLogits::ensureNoDeviceCrossing() {
    Loss::ensureNoDeviceCrossing();
    if (maskInput.has_value()) {
        if (featureInput.has_value())
            THOR_THROW_IF_FALSE(maskInput.value().getPlacement() == featureInput.value().getPlacement());
        if (labelsInput.has_value())
            THOR_THROW_IF_FALSE(maskInput.value().getPlacement() == labelsInput.value().getPlacement());
    }
    if (activeCountInput.has_value()) {
        if (featureInput.has_value())
            THOR_THROW_IF_FALSE(activeCountInput.value().getPlacement() == featureInput.value().getPlacement());
        if (labelsInput.has_value())
            THOR_THROW_IF_FALSE(activeCountInput.value().getPlacement() == labelsInput.value().getPlacement());
        if (maskInput.has_value())
            THOR_THROW_IF_FALSE(activeCountInput.value().getPlacement() == maskInput.value().getPlacement());
    }
}

void SparseCategoricalCrossEntropyWithLogits::launchForCurrentTypes() {
    THOR_THROW_IF_FALSE(featureInput.has_value());
    THOR_THROW_IF_FALSE(featureOutput.has_value());
    THOR_THROW_IF_FALSE(labelsInput.has_value());
    THOR_THROW_IF_FALSE(!usesRaggedActiveCount() || activeCountInput.has_value());

    // The kernel writes dL/dlogits with the loss (one read of the logits for both).
    SparseCategoricalCrossEntropyWithLogitsArgs args;
    args.logits = featureInput.value().getMemPtr();
    args.logitsDataType = featureInput.value().getDescriptor().getDataType();
    args.gradient = isInferenceOnly() || !gradientWantedThisPass ? nullptr : errorOutput.value().getMemPtr();
    // The probabilities when something consumes them (every row of the launch, whatever its label).
    args.probabilities = probabilitiesOutput.has_value() ? probabilitiesOutput.value().getMemPtr() : nullptr;
    args.labels = labelsInput.value().getMemPtr();
    args.labelsDataType = labelsInput.value().getDescriptor().getDataType();
    args.loss = featureOutput.value().getMemPtr();
    args.lossDataType = featureOutput.value().getDescriptor().getDataType();
    if (maskInput.has_value()) {
        args.mask = maskInput.value().getMemPtr();
        args.maskDataType = maskInput.value().getDescriptor().getDataType();
    }
    // Dense: the rows of the batch's valid examples only (the loss and gradient tails are zeroed by Loss, the logits
    // and labels past them are not this batch's). Ragged: the active rows, from the host partition published on the
    // active-count carrier. This runs once every input has arrived, and the carrier's input publishes this batch's
    // partition before it notifies its consumers, so the count is this batch's; the launch then covers exactly those
    // rows (no block for inactive capacity, no device read of the count). Rows from the count on are neither read nor
    // written either way. Without a publication (an implementation fixture with no network) the kernel reads the
    // device count instead, over a launch sized for the whole capacity.
    if (!usesRaggedActiveCount()) {
        args.rows = validRowsThisBatch();
    } else {
        const optional<uint64_t> published =
            RowPartitionRuntime::getPublishedHostActiveValueCountIfAvailable(activeCountInput.value());
        if (published.has_value()) {
            if (published.value() > numRows) {
                throw runtime_error("SparseCategoricalCrossEntropyWithLogits: " + to_string(published.value()) +
                                    " active rows published against a capacity of " + to_string(numRows) + ".");
            }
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
    args.ignoreIndex = ignoreIndex;
    args.labelSmoothing = labelSmoothing;
    launchSparseCategoricalCrossEntropyWithLogits(args, stream);
}

uint64_t SparseCategoricalCrossEntropyWithLogits::validRowsThisBatch() const {
    const vector<uint64_t> dimensions = featureInput.value().getDescriptor().getDimensions();
    if (dimensions.size() < 2)
        return numRows;  // a single row [classes]: no batch axis
    const uint64_t capacity = getPhysicalBatchCapacity();
    THOR_THROW_IF_FALSE(numRows % capacity == 0);
    return static_cast<uint64_t>(numRows) / capacity * getValidExampleCount();
}

string SparseCategoricalCrossEntropyWithLogits::getType() { return "SparseCategoricalCrossEntropyWithLogits"; }

vector<Stream> SparseCategoricalCrossEntropyWithLogits::getProcessingStreams() {
    vector<Stream> processingStreams = Loss::getProcessingStreams();
    if (maskStream.isInitialized())
        processingStreams.push_back(maskStream);
    if (activeCountStream.isInitialized())
        processingStreams.push_back(activeCountStream);
    return processingStreams;
}

vector<Event> SparseCategoricalCrossEntropyWithLogits::getSynchronizeEvents() {
    vector<Event> events;
    set<uint64_t> synchronizedStreamIds;
    appendSynchronizeEvent(events, synchronizedStreamIds, stream);
    appendSynchronizeEvent(events, synchronizedStreamIds, labelsStream);
    appendSynchronizeEvent(events, synchronizedStreamIds, maskStream);
    appendSynchronizeEvent(events, synchronizedStreamIds, activeCountStream);
    return events;
}

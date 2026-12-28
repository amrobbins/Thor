#include "DeepLearning/Implementation/Layers/Loss/MultiInputCustomLoss.h"
#include "DeepLearning/Implementation/Layers/DistinctProducerStreamJoin.h"
#include "DeepLearning/Implementation/Layers/DistinctTargetStreamFanout.h"
#include "DeepLearning/Implementation/Layers/Loss/LossGradientExpression.h"
#include "DeepLearning/Implementation/Layers/Loss/WeightedLossExpression.h"
#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/ThorError.h"

#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/TensorOperations/Masking/BatchValidity.h"

#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

using namespace std;

namespace ThorImplementation {

namespace {

vector<optional<string>> gradientNamesOf(const vector<string>& inputNames, const vector<bool>& differentiable) {
    THOR_THROW_IF_FALSE(inputNames.size() == differentiable.size());
    vector<optional<string>> names;
    names.reserve(inputNames.size());
    for (size_t i = 0; i < inputNames.size(); ++i)
        names.push_back(differentiable[i] ? optional<string>(lossGradientName(inputNames[i])) : nullopt);
    return names;
}

}  // namespace

MultiInputCustomLoss::MultiInputCustomLoss(DynamicExpression lossExpression,
                                           optional<DynamicExpression> gradientExpression,
                                           vector<string> inputNames,
                                           vector<bool> differentiable,
                                           string lossName,
                                           std::optional<float> lossWeight,
                                           bool usesBatchValidity,
                                           bool requiresFullBatch)
    : lossExpression(std::move(lossExpression)),
      gradientExpression(std::move(gradientExpression)),
      inputNames(std::move(inputNames)),
      gradientNames(gradientNamesOf(this->inputNames, differentiable)),
      lossName(std::move(lossName)),
      lossWeight(normalizeLossWeight(lossWeight)),
      batchValidityMaskEnabled(usesBatchValidity),
      fullBatchRequired(requiresFullBatch) {
    if (batchValidityMaskEnabled && fullBatchRequired)
        throw invalid_argument("MultiInputCustomLoss cannot both use batch validity and require a full batch.");
    THOR_THROW_IF_FALSE(!this->inputNames.empty());
    THOR_THROW_IF_FALSE(this->inputNames.size() == this->gradientNames.size());
    THOR_THROW_IF_FALSE(!presentNames(this->gradientNames).empty());
    THOR_THROW_IF_FALSE(!this->lossName.empty());
    featureInputs.resize(this->inputNames.size(), std::nullopt);
    errorOutputs.resize(this->inputNames.size(), std::nullopt);
    inputStreams.resize(this->inputNames.size());
    inputReadyEvents.resize(this->inputNames.size());
    previousLayers.resize(this->inputNames.size(), std::nullopt);
}

set<string> MultiInputCustomLoss::presentNames(const vector<optional<string>>& names) {
    set<string> result;
    for (const optional<string>& name : names) {
        if (name.has_value())
            result.insert(name.value());
    }
    return result;
}

string MultiInputCustomLoss::joinNames(const set<string>& names) {
    if (names.empty())
        return "<none>";
    ostringstream oss;
    bool first = true;
    for (const string& name : names) {
        if (!first)
            oss << ", ";
        oss << name;
        first = false;
    }
    return oss.str();
}

uint32_t MultiInputCustomLoss::requireInputIndexFromConnectionType(int connectionType) const {
    if (connectionType < 0 || static_cast<size_t>(connectionType) >= inputNames.size()) {
        throw runtime_error("MultiInputCustomLoss input connection type is out of range.");
    }
    return static_cast<uint32_t>(connectionType);
}

Stream& MultiInputCustomLoss::computeStream() {
    THOR_THROW_IF_FALSE(!inputStreams.empty());
    THOR_THROW_IF_FALSE(inputStreams.front().isInitialized());
    return inputStreams.front();
}

const Stream& MultiInputCustomLoss::computeStream() const {
    THOR_THROW_IF_FALSE(!inputStreams.empty());
    THOR_THROW_IF_FALSE(inputStreams.front().isInitialized());
    return inputStreams.front();
}

Stream MultiInputCustomLoss::getStream() { return computeStream(); }

vector<Stream> MultiInputCustomLoss::getProcessingStreams() { return inputStreams; }

vector<Event> MultiInputCustomLoss::getSynchronizeEvents() {
    vector<Event> events;
    set<uint64_t> synchronizedStreamIds;
    for (const Stream& inputStream : inputStreams)
        appendSynchronizeEvent(events, synchronizedStreamIds, inputStream);
    return events;
}

MultiInputCustomLoss::TensorMap MultiInputCustomLoss::buildLossInputs() const {
    TensorMap inputs;
    for (size_t i = 0; i < inputNames.size(); ++i) {
        THOR_THROW_IF_FALSE(featureInputs[i].has_value());
        inputs.emplace(inputNames[i], featureInputs[i].value());
    }
    if (batchValidityMaskEnabled) {
        THOR_THROW_IF_FALSE(batchValidityMask.isInitialized());
        inputs.emplace(Thor::BATCH_VALIDITY_MASK_NAME, batchValidityMask);
    }
    return inputs;
}

MultiInputCustomLoss::TensorMap MultiInputCustomLoss::buildLossOutputs() const {
    THOR_THROW_IF_FALSE(featureOutput.has_value());
    return TensorMap{{lossName, featureOutput.value()}};
}

MultiInputCustomLoss::TensorMap MultiInputCustomLoss::buildGradientOutputs() const {
    TensorMap outputs;
    for (size_t i = 0; i < gradientNames.size(); ++i) {
        if (!gradientNames[i].has_value())
            continue;
        THOR_THROW_IF_FALSE(errorOutputs[i].has_value());
        outputs.emplace(gradientNames[i].value(), errorOutputs[i].value());
    }
    return outputs;
}

void MultiInputCustomLoss::validateExpressionOutputNames(const DynamicExpression& expression,
                                                         const set<string>& expectedOutputNames,
                                                         const string& what) const {
    const vector<string>& expectedOutputs = expression.getExpectedOutputNames();
    if (!expectedOutputs.empty()) {
        const set<string> actual(expectedOutputs.begin(), expectedOutputs.end());
        if (actual != expectedOutputNames) {
            throw runtime_error("MultiInputCustomLoss " + what + " expression output name mismatch. Expected {" +
                                joinNames(expectedOutputNames) + "}, got {" + joinNames(actual) + "}.");
        }
    }
}

pair<vector<uint64_t>, DataType> MultiInputCustomLoss::inferExpressionOutputDescriptor(const DynamicExpression& expression,
                                                                                       const string& outputName,
                                                                                       const string& what) const {
    THOR_THROW_IF_FALSE(computeStream().isInitialized());

    DynamicExpressionBuild build = expression.build(buildLossInputs(), {}, const_cast<Stream&>(computeStream()));

    const vector<string> outputNames = build.equation->getOutputNames();
    const set<string> actualOutputNames(outputNames.begin(), outputNames.end());
    const set<string> expectedOutputNames{outputName};
    if (actualOutputNames != expectedOutputNames) {
        throw runtime_error("MultiInputCustomLoss " + what + " expression output name mismatch. Expected {" +
                            joinNames(expectedOutputNames) + "}, got {" + joinNames(actualOutputNames) + "}.");
    }

    unordered_map<string, vector<uint64_t>> outputShapes = build.equation->getOutputShapes(build.stamp_inputs, build.tensor_scalar_inputs);
    auto shapeIt = outputShapes.find(outputName);
    if (shapeIt == outputShapes.end()) {
        throw runtime_error("MultiInputCustomLoss " + what + " expression did not infer output shape for '" + outputName + "'.");
    }

    const unordered_map<string, DataType> outputDTypes =
        build.equation->getOutputDataTypes(build.stamp_inputs, build.tensor_scalar_inputs);
    auto dtypeIt = outputDTypes.find(outputName);
    if (dtypeIt == outputDTypes.end()) {
        throw runtime_error("MultiInputCustomLoss " + what + " expression did not infer output dtype for '" + outputName + "'.");
    }
    return {shapeIt->second, dtypeIt->second};
}

DynamicExpression MultiInputCustomLoss::weightedLossExpression() const {
    return weightedFp32LossExpression(lossExpression, lossName, lossWeight, "MultiInputCustomLoss loss");
}

std::unordered_map<std::string, DataType> MultiInputCustomLoss::gradientDataTypes() const {
    std::unordered_map<std::string, DataType> outputDTypes;
    for (size_t i = 0; i < gradientNames.size(); ++i) {
        if (!gradientNames[i].has_value())
            continue;
        THOR_THROW_IF_FALSE(i < featureInputs.size());
        THOR_THROW_IF_FALSE(featureInputs[i].has_value());
        outputDTypes.emplace(gradientNames[i].value(), gradientDataTypeOf(featureInputs[i].value().getDescriptor().getDataType()));
    }
    return outputDTypes;
}

DynamicExpression MultiInputCustomLoss::weightedGradientExpression() const {
    std::unordered_map<std::string, DataType> outputDTypes = gradientDataTypes();
    if (!gradientExpression.has_value()) {
        vector<string> differentiableInputs;
        for (size_t i = 0; i < inputNames.size(); ++i) {
            if (gradientNames[i].has_value())
                differentiableInputs.push_back(inputNames[i]);
        }
        return autodiffLossGradientExpression(
            weightedLossExpression(), std::move(differentiableInputs), std::move(outputDTypes), "MultiInputCustomLoss");
    }
    DynamicExpression scaled =
        suppliedLossGradientExpression(gradientExpression.value(), outputDTypes, "MultiInputCustomLoss gradient");
    return applyLossWeightToDynamicExpression(scaled, std::move(outputDTypes), lossWeight, "MultiInputCustomLoss gradient");
}

optional<DynamicExpressionBuild> MultiInputCustomLoss::buildWeightedLossAndGradient(const TensorMap& inputs,
                                                                                  const TensorMap& outputs) {
    if (!gradientExpression.has_value()) {
        vector<string> differentiableInputs;
        for (size_t i = 0; i < inputNames.size(); ++i) {
            if (gradientNames[i].has_value())
                differentiableInputs.push_back(inputNames[i]);
        }
        return autodiffLossAndGradientExpression(
                   weightedLossExpression(), std::move(differentiableInputs), gradientDataTypes(), "MultiInputCustomLoss")
            .build(inputs, outputs, computeStream());
    }
    return combineLossAndGradientBuilds(weightedLossExpression().build(inputs, {}, computeStream()),
                                        weightedGradientExpression().build(inputs, {}, computeStream()),
                                        outputs,
                                        computeStream().getGpuNum());
}

optional<Tensor> MultiInputCustomLoss::createFeatureOutputTensor() {
    const auto [outputShape, outputDType] = inferExpressionOutputDescriptor(weightedLossExpression(), lossName, "loss");
    THOR_THROW_IF_FALSE(outputDType == LOSS_DATA_TYPE);
    THOR_THROW_IF_FALSE(!featureInputs.empty() && featureInputs.front().has_value());
    return Tensor(featureInputs.front().value().getPlacement(), TensorDescriptor(outputDType, outputShape));
}

optional<Tensor> MultiInputCustomLoss::createErrorOutputTensor(bool backPropagateError) {
    (void)backPropagateError;
    THOR_UNREACHABLE();
    return nullopt;
}

optional<Tensor> MultiInputCustomLoss::connectToPreviousLayer(
    Layer* previousLayer, optional<Tensor> featureInput, Stream stream, bool backPropagateError, int connectionType) {
    THOR_THROW_IF_FALSE(!compiled);
    THOR_THROW_IF_FALSE(featureInput.has_value());
    const uint32_t inputIndex = requireInputIndexFromConnectionType(connectionType);
    THOR_THROW_IF_FALSE(!featureInputs[inputIndex].has_value());
    THOR_THROW_IF_FALSE(!previousLayers[inputIndex].has_value());

    for (size_t i = 0; i < featureInputs.size(); ++i) {
        if (!featureInputs[i].has_value())
            continue;
        THOR_THROW_IF_FALSE(featureInputs[i].value().getPlacement() == featureInput.value().getPlacement());
    }
    if (featureOutput.has_value())
        THOR_THROW_IF_FALSE(featureOutput.value().getPlacement() == featureInput.value().getPlacement());

    previousLayers[inputIndex] = previousLayer;
    featureInputs[inputIndex] = featureInput.value();
    inputStreams[inputIndex] = stream;
    // Losses are gradient origins during training. A differentiable input must
    // therefore have gradient storage even when the upstream layer currently
    // reports that it does not need a back-prop error. That can happen when a
    // non-training consumer (for example a NetworkOutput used for reporting)
    // was connected first. This mirrors Loss::connectToPredictionsInputLayer().
    const bool createTrainingErrorOutput = backPropagateError || !isInferenceOnly();
    if (gradientNames[inputIndex].has_value() && createTrainingErrorOutput && !isInferenceOnly())
        errorOutputs[inputIndex] = gradientTensorLike(featureInput.value());
    else
        errorOutputs[inputIndex] = nullopt;

    return errorOutputs[inputIndex];
}

void MultiInputCustomLoss::connectToNextLayer(Layer* nextLayer, int driverConnectionType, int loaderConnectionType) {
    (void)driverConnectionType;
    THOR_THROW_IF_FALSE(!compiled);
    THOR_THROW_IF_FALSE(!this->nextLayer.has_value());
    this->nextLayer = nextLayer;

    if (batchValidityMaskEnabled) {
        THOR_THROW_IF_FALSE(!featureInputs.empty());
        THOR_THROW_IF_FALSE(featureInputs.front().has_value());
        const Tensor& reference = featureInputs.front().value();
        std::vector<uint64_t> maskDimensions(reference.getDimensions().size(), 1);
        maskDimensions.front() = reference.getDimensions().front();
        batchValidityMask = Tensor(reference.getPlacement(), TensorDescriptor(DataType::FP32, maskDimensions));
    }

    if (nextLayer->hasFeatureInput())
        featureOutput = createFeatureOutputTensor();
    else
        featureOutput = nullopt;

    errorInput = nullopt;
    nextLayer->connectToPreviousLayer(this, featureOutput, computeStream(), shouldConnectToBackPropErrorIn() && !isBackPropStub(), loaderConnectionType);

    ensureNoDeviceCrossing();
}

void MultiInputCustomLoss::replaceErrorInput(optional<Tensor> oldErrorInput, optional<Tensor> newErrorInput) {
    THOR_THROW_IF_FALSE(oldErrorInput.has_value());
    bool replaced = false;
    for (size_t i = 0; i < errorOutputs.size(); ++i) {
        if (!errorOutputs[i].has_value() || errorOutputs[i].value() != oldErrorInput.value())
            continue;
        if (previousLayers[i].has_value())
            previousLayers[i].value()->replaceErrorInput(errorOutputs[i], newErrorInput);
        errorOutputs[i] = newErrorInput;
        replaced = true;
    }
    THOR_THROW_IF_FALSE(replaced);
}

void MultiInputCustomLoss::compileImpl() {
    Layer::compileImpl();

    THOR_THROW_IF_FALSE(featureOutput.has_value());
    THOR_THROW_IF_FALSE(featureOutput.value().isInitialized());
    THOR_THROW_IF_FALSE(featureOutput.value().getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU);
    THOR_THROW_IF_FALSE(featureOutput.value().getDescriptor().getDataType() == LOSS_DATA_TYPE);

    set<string> inputNameSet(inputNames.begin(), inputNames.end());
    THOR_THROW_IF_FALSE(inputNameSet.size() == inputNames.size());
    if (batchValidityMaskEnabled)
        inputNameSet.insert(Thor::BATCH_VALIDITY_MASK_NAME);
    set<string> gradientNameSet = presentNames(gradientNames);
    THOR_THROW_IF_FALSE(!gradientNameSet.empty());

    const vector<string>& lossExpectedInputs = lossExpression.getExpectedInputNames();
    if (!lossExpectedInputs.empty()) {
        set<string> actual(lossExpectedInputs.begin(), lossExpectedInputs.end());
        if (actual != inputNameSet) {
            throw runtime_error("MultiInputCustomLoss loss expression input name mismatch. Expected {" + joinNames(inputNameSet) +
                                "}, got {" + joinNames(actual) + "}.");
        }
    }
    if (gradientExpression.has_value()) {
        const vector<string>& gradientExpectedInputs = gradientExpression.value().getExpectedInputNames();
        if (!gradientExpectedInputs.empty()) {
            set<string> actual(gradientExpectedInputs.begin(), gradientExpectedInputs.end());
            if (actual != inputNameSet) {
                throw runtime_error("MultiInputCustomLoss gradient expression input name mismatch. Expected {" +
                                    joinNames(inputNameSet) + "}, got {" + joinNames(actual) + "}.");
            }
        }
    }

    validateExpressionOutputNames(lossExpression, {lossName}, "loss");
    if (gradientExpression.has_value())
        validateExpressionOutputNames(gradientExpression.value(), gradientNameSet, "gradient");

    for (size_t i = 0; i < featureInputs.size(); ++i) {
        THOR_THROW_IF_FALSE(featureInputs[i].has_value());
        THOR_THROW_IF_FALSE(featureInputs[i].value().isInitialized());
        THOR_THROW_IF_FALSE(featureInputs[i].value().getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU);
        THOR_THROW_IF_FALSE(featureInputs[i].value().getPlacement() == featureOutput.value().getPlacement());
        if (!isInferenceOnly() && gradientNames[i].has_value()) {
            THOR_THROW_IF_FALSE(errorOutputs[i].has_value());
            THOR_THROW_IF_FALSE(errorOutputs[i].value().isInitialized());
            THOR_THROW_IF_FALSE(errorOutputs[i].value().getPlacement() == featureInputs[i].value().getPlacement());
            THOR_THROW_IF_FALSE(errorOutputs[i].value().getDescriptor() == gradientDescriptorOf(featureInputs[i].value().getDescriptor()));
        } else if (!gradientNames[i].has_value()) {
            THOR_THROW_IF_FALSE(!errorOutputs[i].has_value());
        }
    }

    if (batchValidityMaskEnabled) {
        THOR_THROW_IF_FALSE(batchValidityMask.isInitialized());
        const Tensor& reference = featureInputs.front().value();
        THOR_THROW_IF_FALSE(batchValidityMask.getPlacement() == reference.getPlacement());
        THOR_THROW_IF_FALSE(batchValidityMask.getDataType() == DataType::FP32);
        const std::vector<uint64_t> maskDimensions = batchValidityMask.getDimensions();
        const std::vector<uint64_t> referenceDimensions = reference.getDimensions();
        THOR_THROW_IF_FALSE(maskDimensions.size() == referenceDimensions.size());
        THOR_THROW_IF_FALSE(maskDimensions.front() == referenceDimensions.front());
        for (size_t axis = 1; axis < maskDimensions.size(); ++axis)
            THOR_THROW_IF_FALSE(maskDimensions[axis] == 1);
    } else {
        batchValidityMask.dropReference();
    }

    TensorMap inputs = buildLossInputs();
    TensorMap lossOutputs = buildLossOutputs();
    const bool makesLoss = rawLossIsRead();
    lossPrepared.reset();
    lossStamped.reset();
    lossPreRunHook = nullptr;
    if (makesLoss) {
        lossPrepared = make_shared<PreparedDynamicExpression>(weightedLossExpression().prepare(inputs, lossOutputs, computeStream()));
        lossPreRunHook = lossPrepared->preForwardHook();
        lossStamped = make_shared<StampedExecutionPlan>(lossPrepared->stamp(lossOutputs));
    }

    lossAndGradientPrepared.reset();
    lossAndGradientStamped.reset();
    lossAndGradientPreRunHook = nullptr;
    gradientPrepared.reset();
    gradientStamped.reset();
    gradientPreRunHook = nullptr;
    if (!isInferenceOnly()) {
        TensorMap gradientOutputs = buildGradientOutputs();
        TensorMap trainingOutputs = lossOutputs;
        trainingOutputs.insert(gradientOutputs.begin(), gradientOutputs.end());
        optional<DynamicExpressionBuild> combined;
        if (makesLoss) combined = buildWeightedLossAndGradient(inputs, trainingOutputs);
        if (combined.has_value()) {
            lossAndGradientPrepared = make_shared<PreparedDynamicExpression>(std::move(combined.value()), computeStream());
            lossAndGradientPreRunHook = lossAndGradientPrepared->preForwardHook();
            lossAndGradientStamped = make_shared<StampedExecutionPlan>(lossAndGradientPrepared->stamp(trainingOutputs));
        } else {
            gradientPrepared = make_shared<PreparedDynamicExpression>(
                weightedGradientExpression().prepare(inputs, gradientOutputs, computeStream()));
            gradientPreRunHook = gradientPrepared->preForwardHook();
            gradientStamped = make_shared<StampedExecutionPlan>(gradientPrepared->stamp(gradientOutputs));
        }
    }
    releaseRawLossIfUnread();
}

void MultiInputCustomLoss::cleanup() {
    lossStamped.reset();
    lossPrepared.reset();
    lossPreRunHook = nullptr;
    lossAndGradientStamped.reset();
    lossAndGradientPrepared.reset();
    lossAndGradientPreRunHook = nullptr;
    gradientStamped.reset();
    gradientPrepared.reset();
    gradientPreRunHook = nullptr;
    batchValidityMask.dropReference();
    for (Event& event : inputReadyEvents)
        event = Event();
    inputsReusableEvent = Event();
    Loss::cleanup();
}

void MultiInputCustomLoss::resetForwardBookkeeping() {
    allForwardInputTensorIds.clear();
    for (const optional<Tensor>& input : featureInputs) {
        THOR_THROW_IF_FALSE(input.has_value());
        allForwardInputTensorIds.insert(input.value().getTensorId());
    }
    stillWaitingForForwardInputTensorIds = allForwardInputTensorIds;
    batchCardinalitySet = false;
}

void MultiInputCustomLoss::initialize() {
    Layer::initialize();
    resetForwardBookkeeping();
    currentValidExampleCount = 0;
}

void MultiInputCustomLoss::pruneTrainingBackpropPathIfInactive() {
    if (trainingActive || trainingBackpropPathPruned || isInferenceOnly()) {
        return;
    }

    for (size_t i = 0; i < errorOutputs.size(); ++i) {
        if (!errorOutputs[i].has_value()) {
            continue;
        }
        if (previousLayers[i].has_value()) {
            previousLayers[i].value()->replaceErrorInput(errorOutputs[i], std::nullopt);
        }
        errorOutputs[i] = std::nullopt;
    }
    trainingBackpropPathPruned = true;
}

uint32_t MultiInputCustomLoss::getPhysicalBatchCapacity() const {
    THOR_THROW_IF_FALSE(!featureInputs.empty());
    THOR_THROW_IF_FALSE(featureInputs.front().has_value());
    const vector<uint64_t> dimensions = featureInputs.front().value().getDimensions();
    THOR_THROW_IF_FALSE(!dimensions.empty());
    THOR_THROW_IF_FALSE(dimensions.front() >= 1);
    THOR_THROW_IF_FALSE(dimensions.front() <= numeric_limits<uint32_t>::max());
    return static_cast<uint32_t>(dimensions.front());
}

uint32_t MultiInputCustomLoss::getValidExampleCount() const {
    THOR_THROW_IF_FALSE(currentValidExampleCount != 0);
    const uint32_t physicalBatchCapacity = getPhysicalBatchCapacity();
    THOR_THROW_IF_FALSE(currentValidExampleCount >= 1);
    THOR_THROW_IF_FALSE(currentValidExampleCount <= physicalBatchCapacity);
    return currentValidExampleCount;
}

void MultiInputCustomLoss::recordBatchCardinality(uint32_t validExampleCount) {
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

void MultiInputCustomLoss::maskInvalidBatchTail(Tensor& tensor, const char* tensorRole) {
    const uint32_t physicalBatchCapacity = getPhysicalBatchCapacity();
    const uint32_t validExampleCount = getValidExampleCount();
    if (validExampleCount == physicalBatchCapacity)
        return;
    const vector<uint64_t> dimensions = tensor.getDimensions();
    if (dimensions.empty() || dimensions.front() != physicalBatchCapacity) {
        throw logic_error(string("Partial batches require ") + tensorRole +
                          " to preserve the physical leading batch axis.");
    }
    zeroInvalidBatchTail(tensor, validExampleCount, computeStream());
}

void MultiInputCustomLoss::synchronizeComputeStreamForInputs() {
    Stream& runStream = computeStream();
    detail::waitForDistinctProducerStreams(runStream, inputStreams, inputReadyEvents, 1);
}

void MultiInputCustomLoss::forward(optional<Tensor> featureInput, bool validationPass, uint32_t validExampleCount) {
    THOR_THROW_IF_FALSE(running);
    THOR_THROW_IF_FALSE(featureInput.has_value());
    recordBatchCardinality(validExampleCount);

    bool matched = false;
    for (const optional<Tensor>& input : featureInputs) {
        if (input.has_value() && input.value() == featureInput.value()) {
            matched = true;
            break;
        }
    }
    THOR_THROW_IF_FALSE(matched);

    const unsigned long tensorId = featureInput.value().getTensorId();
    THOR_THROW_IF_FALSE(stillWaitingForForwardInputTensorIds.count(tensorId) == 1);
    stillWaitingForForwardInputTensorIds.erase(tensorId);
    if (!stillWaitingForForwardInputTensorIds.empty())
        return;

    synchronizeComputeStreamForInputs();
    if (batchValidityMaskEnabled)
        writeBatchValidityMaskIfChanged(batchValidityMask, getValidExampleCount(), computeStream(), batchValidityMaskWritten);
    const bool makesLoss = rawLossIsRead();
    THOR_THROW_IF_FALSE(lossStamped != nullptr || !makesLoss);
    const bool trainingPass = !isInferenceOnly() && !validationPass && trainingActive;
    const bool fullBatch = getValidExampleCount() == getPhysicalBatchCapacity();
    if (trainingPass && lossAndGradientStamped != nullptr) {
        if (lossAndGradientPreRunHook)
            lossAndGradientPreRunHook(computeStream());
        runLossPlan(*lossAndGradientStamped, fullBatch);
    } else {
        if (lossStamped != nullptr) {
            if (lossPreRunHook)
                lossPreRunHook(computeStream());
            runLossPlan(*lossStamped, fullBatch);
        }
        if (trainingPass && gradientStamped != nullptr) {
            if (gradientPreRunHook)
                gradientPreRunHook(computeStream());
            gradientStamped->run();
        }
    }

    THOR_THROW_IF_FALSE(featureOutput.has_value());
    if (makesLoss)
        maskInvalidBatchTail(featureOutput.value(), "the raw loss tensor");
    if (trainingPass) {
        for (optional<Tensor>& gradient : errorOutputs) {
            if (gradient.has_value())
                maskInvalidBatchTail(gradient.value(), "a prediction-gradient tensor");
        }
    }

    ThorImplementation::detail::recordCompletionAndWaitOnDistinctTargetStreams(
        computeStream(), inputsReusableEvent, inputStreams);

    resetForwardBookkeeping();

    if (nextLayer.has_value())
        nextLayer.value()->forward(featureOutput, validationPass, currentValidExampleCount);

    if (!trainingPass)
        return;

    backward(nullopt, currentValidExampleCount);
}

void MultiInputCustomLoss::backward(optional<Tensor> errorInput, uint32_t validExampleCount) {
    THOR_THROW_IF_FALSE(running);
    THOR_THROW_IF_FALSE(!errorInput.has_value());
    const uint32_t effectiveValidExampleCount =
        validExampleCount == 0 ? getValidExampleCount() : validExampleCount;
    THOR_THROW_IF_FALSE(effectiveValidExampleCount == getValidExampleCount());

    THOR_THROW_IF_FALSE(hasGradientPlan());
    for (size_t i = 0; i < previousLayers.size(); ++i) {
        if (!previousLayers[i].has_value() || !errorOutputs[i].has_value())
            continue;
        previousLayers[i].value()->backward(errorOutputs[i], effectiveValidExampleCount);
    }
}

optional<Tensor> MultiInputCustomLoss::getErrorOutput(uint32_t inputIndex) const {
    THOR_THROW_IF_FALSE(inputIndex < errorOutputs.size());
    return errorOutputs[inputIndex];
}

void MultiInputCustomLoss::infer(optional<Tensor> inputTensor, optional<Tensor> outputTensor, Stream stream) {
    (void)inputTensor;
    (void)outputTensor;
    (void)stream;
    THOR_UNREACHABLE();
}

void MultiInputCustomLoss::backProp(optional<Tensor> dataIn, optional<Tensor> errorIn, optional<Tensor> errorOut, Stream stream) {
    (void)dataIn;
    (void)errorIn;
    (void)errorOut;
    (void)stream;
    THOR_UNREACHABLE();
}

}  // namespace ThorImplementation

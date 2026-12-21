#pragma once

#include "DeepLearning/Implementation/Layers/MultiConnectionLayer.h"
#include "DeepLearning/Implementation/Layers/DistinctProducerStreamJoin.h"
#include "DeepLearning/Implementation/Layers/DistinctTargetStreamFanout.h"
#include "Utilities/TensorOperations/Einsum/Einsum.h"
#include "Utilities/TensorOperations/Einsum/EinsumBackwardPlanner.h"
#include "Utilities/TensorOperations/Einsum/EinsumOperandBackward.h"
#include "Utilities/TensorOperations/Einsum/EinsumParser.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ThorImplementation {

/**
 * Physical implementation layer for a user-visible per-example einsum.
 *
 * The equation describes feature axes only.  Thor's leading physical batch
 * axis is prepended as a synthetic resolved label and is therefore always
 * preserved; examples can never be contracted with one another.  Forward
 * execution is delegated entirely to the existing stamped Einsum/Expression
 * backend.
 *
 * Forward and backward contractions are both lowered through the production
 * Einsum/Expression backend. Each operand's backward is a
 * StampedEinsumOperandBackward (EinsumOperandBackward.h): the gradient
 * contraction EinsumBackwardPlanner plans, then the shape restoration
 * (Expression reductions / broadcasting, STRIDED_VIEW_BACKWARD for
 * repeated-label diagonal scatter), with this layer's batch axis leading.
 */
class EinsumLayer : public MultiConnectionLayer {
   public:
    explicit EinsumLayer(std::string equation) : equation(std::move(equation)) {
        if (this->equation.empty()) {
            throw std::invalid_argument("EinsumLayer equation must not be empty.");
        }

        const EinsumEquation parsed = EinsumParser::parse(this->equation);
        if (parsed.inputs.empty()) {
            throw std::invalid_argument("EinsumLayer requires at least one input operand.");
        }
        if (parsed.inputs.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            throw std::invalid_argument("EinsumLayer operand count exceeds the supported uint32_t range.");
        }
        expectedNumInputs = static_cast<uint32_t>(parsed.inputs.size());

        previousLayers.resize(expectedNumInputs);
        featureInputs.resize(expectedNumInputs);
        streams.resize(expectedNumInputs);
        errorOutputs.resize(expectedNumInputs);
        forwardInputReadyEvents.resize(expectedNumInputs);
    }

    ~EinsumLayer() override = default;

    [[nodiscard]] const std::string& getEquation() const { return equation; }
    [[nodiscard]] uint32_t getExpectedNumInputs() const { return expectedNumInputs; }
    [[nodiscard]] const EinsumLayerBackwardPlan& getBackwardPlan() const {
        if (!backwardPlan.has_value()) {
            throw std::logic_error("EinsumLayer backward metadata is not available until all inputs are connected.");
        }
        return backwardPlan.value();
    }
    [[nodiscard]] std::shared_ptr<StampedEinsum> getStampedForwardExecution() const { return stampedForward; }
    [[nodiscard]] std::shared_ptr<StampedEinsum> getStampedBackwardContraction(uint32_t operand_index) const {
        if (operand_index >= stampedBackward.size() || stampedBackward[operand_index] == nullptr) {
            return nullptr;
        }
        return stampedBackward[operand_index]->getContraction();
    }
    [[nodiscard]] bool backwardOperandHasPostprocess(uint32_t operand_index) const {
        return operand_index < stampedBackward.size() && stampedBackward[operand_index] != nullptr &&
               stampedBackward[operand_index]->hasPostprocess();
    }

    Stream getStream() override {
        THOR_THROW_IF_FALSE(!streams.empty());
        THOR_THROW_IF_FALSE(streams[0].isInitialized());
        return streams[0];
    }

    std::optional<Tensor> createFeatureOutputTensor() override {
        resolveForwardMetadata();
        THOR_THROW_IF_FALSE(backwardPlan.has_value());
        THOR_THROW_IF_FALSE(featureInputs[0].has_value());

        const Tensor& reference = featureInputs[0].value();
        std::vector<uint64_t> outputDimensions;
        outputDimensions.reserve(backwardPlan->feature_equation.output_dimensions.size() + 1);
        outputDimensions.push_back(batchCapacity());
        outputDimensions.insert(outputDimensions.end(),
                                backwardPlan->feature_equation.output_dimensions.begin(),
                                backwardPlan->feature_equation.output_dimensions.end());
        return Tensor(reference.getPlacement(), TensorDescriptor(reference.getDataType(), outputDimensions));
    }

    void compileImpl() override {
        MultiConnectionLayer::compileImpl();
        requireAllInputsConnected();
        THOR_THROW_IF_FALSE(featureOutputs.size() == 1);
        THOR_THROW_IF_FALSE(featureOutputs[0].has_value());
        THOR_THROW_IF_FALSE(nextLayers.size() == 1);
        THOR_THROW_IF_FALSE(!streams.empty());
        THOR_THROW_IF_FALSE(streams[0].isInitialized());

        resolveForwardMetadata();
        const ResolvedEinsumEquation physicalEquation = makePhysicalForwardEquation();
        std::vector<Tensor> inputs = concreteFeatureInputs();
        stampedForward = Einsum::stampResolvedEquation(physicalEquation, inputs, featureOutputs[0].value(), streams[0]);
        THOR_THROW_IF_FALSE(stampedForward != nullptr);
        THOR_THROW_IF_FALSE(stampedForward->getOutputTensor() == featureOutputs[0].value());
        stampBackwardExecutions();
    }

    void cleanup() override {
        stampedForward.reset();
        stampedBackward.clear();
        stillWaitingForFeatureInputTensorIds.clear();
        allFeatureInputTensorIds.clear();
        currentValidExampleCount = 0;
        batchCardinalitySet = false;
        for (Event& event : forwardInputReadyEvents)
            event = Event();
        backwardErrorReadyEvent = Event();
        Layer::cleanup();
    }

    void initialize() override {
        MultiConnectionLayer::initialize();
        allFeatureInputTensorIds.clear();
        for (const std::optional<Tensor>& input : featureInputs) {
            THOR_THROW_IF_FALSE(input.has_value());
            allFeatureInputTensorIds.insert(input->getTensorId());
        }
        stillWaitingForFeatureInputTensorIds = allFeatureInputTensorIds;
        currentValidExampleCount = 0;
        batchCardinalitySet = false;
    }

    void forward(std::optional<Tensor> featureInput, bool validationPass, uint32_t validExampleCount = 0) override {
        THOR_THROW_IF_FALSE(running);
        THOR_THROW_IF_FALSE(featureInput.has_value());
        THOR_THROW_IF_FALSE(stampedForward != nullptr);
        THOR_THROW_IF_FALSE(featureOutputs.size() == 1 && featureOutputs[0].has_value());

        const uint32_t capacity = checkedBatchCapacity(featureInput.value());
        THOR_THROW_IF_FALSE(capacity == batchCapacity());
        const uint32_t resolvedValidExampleCount = validExampleCount == 0 ? capacity : validExampleCount;
        THOR_THROW_IF_FALSE(resolvedValidExampleCount >= 1);
        THOR_THROW_IF_FALSE(resolvedValidExampleCount <= capacity);

        if (batchCardinalitySet) {
            THOR_THROW_IF_FALSE(currentValidExampleCount == resolvedValidExampleCount);
        } else {
            currentValidExampleCount = resolvedValidExampleCount;
            batchCardinalitySet = true;
        }

        const uint64_t tensorId = featureInput->getTensorId();
        auto waiting = stillWaitingForFeatureInputTensorIds.find(tensorId);
        THOR_THROW_IF_FALSE(waiting != stillWaitingForFeatureInputTensorIds.end());
        stillWaitingForFeatureInputTensorIds.erase(waiting);

        if (!stillWaitingForFeatureInputTensorIds.empty()) {
            return;
        }
        stillWaitingForFeatureInputTensorIds = allFeatureInputTensorIds;

        // Each producer reaches this method only after its own stream has
        // enqueued the tensor-producing work. Join every distinct producer
        // stream onto the canonical einsum stream before launching the stamped
        // Expression DAG. Physical stream aliases share one dependency edge.
        ThorImplementation::detail::waitForDistinctProducerStreams(
            streams[0],
            streams.size(),
            [this](std::size_t i) { return streams[i].isInitialized(); },
            [this](std::size_t i) -> const Stream& { return streams[i]; },
            [this](std::size_t i) -> Event& { return forwardInputReadyEvents[i]; });

        Stream runStream = streams[0];
        stampedForward->runOn(runStream);

        if (nextLayers[0].has_value()) {
            nextLayers[0].value()->forward(featureOutputs[0], validationPass, currentValidExampleCount);
        }

        currentValidExampleCount = 0;
        batchCardinalitySet = false;
    }

    void backward(std::optional<Tensor> errorInput, uint32_t batchSize = 0) override {
        THOR_THROW_IF_FALSE(running);
        if (!errorInput.has_value()) {
            return;
        }
        THOR_THROW_IF_FALSE(errorInputs.size() == 1);
        THOR_THROW_IF_FALSE(errorInputs[0].has_value());
        THOR_THROW_IF_FALSE(errorInput.value() == errorInputs[0].value());
        THOR_THROW_IF_FALSE(stampedBackward.size() == expectedNumInputs);

        const uint32_t capacity = checkedBatchCapacity(errorInput.value());
        THOR_THROW_IF_FALSE(capacity == batchCapacity());
        const uint32_t resolvedBatchSize = batchSize == 0 ? capacity : batchSize;
        THOR_THROW_IF_FALSE(resolvedBatchSize >= 1);
        THOR_THROW_IF_FALSE(resolvedBatchSize <= capacity);

        ThorImplementation::detail::recordCompletionAndWaitOnDistinctTargetStreams(
            streams[0],
            backwardErrorReadyEvent,
            expectedNumInputs,
            [this](std::size_t i) { return errorOutputs[i].has_value(); },
            [this](std::size_t i) -> const Stream& { return streams[i]; });

        for (uint32_t operandIndex = 0; operandIndex < expectedNumInputs; ++operandIndex) {
            if (!errorOutputs[operandIndex].has_value()) {
                continue;
            }
            THOR_THROW_IF_FALSE(stampedBackward[operandIndex] != nullptr);
            stampedBackward[operandIndex]->runOn(streams[operandIndex]);

            if (previousLayers[operandIndex].has_value()) {
                previousLayers[operandIndex].value()->backward(errorOutputs[operandIndex], resolvedBatchSize);
            }
        }
    }

    void connectToNextLayer(Layer* nextLayer, int driverConnectionType = 0, int loaderConnectionType = 0) override {
        (void)driverConnectionType;
        THOR_THROW_IF_FALSE(!compiled);
        THOR_THROW_IF_FALSE(nextLayer != nullptr);
        THOR_THROW_IF_FALSE(nextLayers.empty());
        requireAllInputsConnected();

        nextLayers.push_back(nextLayer);
        if (nextLayer->hasFeatureInput()) {
            featureOutputs.emplace_back(createFeatureOutputTensor());
        } else {
            featureOutputs.emplace_back(std::nullopt);
        }

        // isBackPropStub() is true whenever none of the input connections asked
        // for gradients. Unused operand-gradient paths are pruned exactly like
        // the other multi-input implementation layers.
        errorInputs.emplace_back(nextLayer->connectToPreviousLayer(
            this,
            featureOutputs.back(),
            streams[0],
            shouldConnectToBackPropErrorIn() && !isBackPropStub(),
            loaderConnectionType));

        if (!errorInputs.back().has_value()) {
            for (size_t i = 0; i < errorOutputs.size(); ++i) {
                if (!errorOutputs[i].has_value() || !previousLayers[i].has_value()) {
                    continue;
                }
                previousLayers[i].value()->replaceErrorInput(errorOutputs[i], std::nullopt);
                errorOutputs[i].reset();
            }
        }

        ensureNoDeviceCrossing();
    }

    std::optional<Tensor> connectToPreviousLayer(Layer* previousLayer,
                                                  std::optional<Tensor> featureInput,
                                                  Stream stream,
                                                  bool backPropagateError,
                                                  int connectionType = 0) override {
        THOR_THROW_IF_FALSE(!compiled);
        THOR_THROW_IF_FALSE(previousLayer != nullptr);
        THOR_THROW_IF_FALSE(featureInput.has_value());
        if (connectionType < 0 || static_cast<uint32_t>(connectionType) >= expectedNumInputs) {
            throw std::logic_error("EinsumLayer input connection type " + std::to_string(connectionType) +
                                   " is outside the declared operand range [0," +
                                   std::to_string(expectedNumInputs - 1) + "].");
        }

        const uint32_t inputIndex = static_cast<uint32_t>(connectionType);
        if (featureInputs[inputIndex].has_value() || previousLayers[inputIndex].has_value()) {
            throw std::logic_error("EinsumLayer operand[" + std::to_string(inputIndex) +
                                   "] was connected more than once.");
        }

        const Tensor& incoming = featureInput.value();
        validateIncomingInput(incoming, inputIndex);
        streams[inputIndex] = stream;
        previousLayers[inputIndex] = previousLayer;
        featureInputs[inputIndex] = incoming;
        if (backPropagateError && !isInferenceOnly()) {
            errorOutputs[inputIndex] = incoming.clone();
        } else {
            errorOutputs[inputIndex] = std::nullopt;
        }

        ensureNoDeviceCrossing(incoming.getPlacement());
        return errorOutputs[inputIndex];
    }

   protected:
    void infer(std::optional<Tensor> inputTensor,
               std::optional<Tensor> outputTensor,
               Stream stream,
               unsigned int connectionNumber) override {
        (void)inputTensor;
        (void)outputTensor;
        (void)stream;
        (void)connectionNumber;
        THOR_UNREACHABLE();
    }

    void backProp(std::optional<Tensor> dataIn,
                  std::optional<Tensor> errorIn,
                  std::optional<Tensor> errorOut,
                  Stream stream,
                  unsigned int connectionNumber) override {
        (void)dataIn;
        (void)errorIn;
        (void)errorOut;
        (void)stream;
        (void)connectionNumber;
        THOR_UNREACHABLE();
    }

   private:

    void stampBackwardExecutions() {
        stampedBackward.clear();
        stampedBackward.resize(expectedNumInputs);
        if (errorInputs.empty() || !errorInputs[0].has_value()) {
            return;
        }
        THOR_THROW_IF_FALSE(backwardPlan.has_value());
        THOR_THROW_IF_FALSE(backwardPlan->operand_gradients.size() == expectedNumInputs);

        const std::vector<Tensor> operands = concreteFeatureInputs();
        for (uint32_t operandIndex = 0; operandIndex < expectedNumInputs; ++operandIndex) {
            if (!errorOutputs[operandIndex].has_value()) {
                continue;
            }
            stampedBackward[operandIndex] = StampedEinsumOperandBackward::stamp(backwardPlan.value(),
                                                                                operandIndex,
                                                                                batchCapacity(),
                                                                                errorInputs[0].value(),
                                                                                operands,
                                                                                errorOutputs[operandIndex].value(),
                                                                                streams[operandIndex]);
            THOR_THROW_IF_FALSE(stampedBackward[operandIndex] != nullptr);
        }
    }

    static uint32_t checkedBatchCapacity(const Tensor& tensor) {
        const std::vector<uint64_t>& dimensions = tensor.getDescriptor().getDimensions();
        if (dimensions.empty()) {
            throw std::logic_error("EinsumLayer physical tensors must include Thor's leading batch dimension.");
        }
        if (dimensions.front() == 0 || dimensions.front() > std::numeric_limits<uint32_t>::max()) {
            throw std::logic_error("EinsumLayer batch capacity is outside the supported uint32_t range.");
        }
        return static_cast<uint32_t>(dimensions.front());
    }

    uint32_t batchCapacity() const {
        THOR_THROW_IF_FALSE(featureInputs.size() == expectedNumInputs);
        THOR_THROW_IF_FALSE(featureInputs[0].has_value());
        return checkedBatchCapacity(featureInputs[0].value());
    }

    void requireAllInputsConnected() const {
        if (featureInputs.size() != expectedNumInputs) {
            throw std::logic_error("EinsumLayer internal operand table has an unexpected size.");
        }
        for (uint32_t i = 0; i < expectedNumInputs; ++i) {
            if (!featureInputs[i].has_value() || !previousLayers[i].has_value()) {
                throw std::logic_error("EinsumLayer operand[" + std::to_string(i) + "] is not connected.");
            }
        }
    }

    void validateIncomingInput(const Tensor& incoming, uint32_t inputIndex) const {
        if (!incoming.isInitialized()) {
            throw std::logic_error("EinsumLayer operand[" + std::to_string(inputIndex) + "] is uninitialized.");
        }
        if (incoming.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
            throw std::logic_error("EinsumLayer currently requires GPU feature tensors.");
        }
        if (!incoming.isDenseContiguous()) {
            throw std::logic_error("EinsumLayer currently requires dense contiguous feature tensors.");
        }
        (void)checkedBatchCapacity(incoming);

        for (uint32_t i = 0; i < expectedNumInputs; ++i) {
            if (!featureInputs[i].has_value()) {
                continue;
            }
            const Tensor& prior = featureInputs[i].value();
            if (incoming.getPlacement() != prior.getPlacement()) {
                throw std::logic_error("EinsumLayer operands must use the same GPU placement.");
            }
            if (incoming.getDataType() != prior.getDataType()) {
                throw std::logic_error("EinsumLayer operands must use the same storage data type.");
            }
            if (checkedBatchCapacity(incoming) != checkedBatchCapacity(prior)) {
                throw std::logic_error("EinsumLayer operands must have the same physical batch capacity.");
            }
        }
    }

    std::vector<std::vector<uint64_t>> inputFeatureDimensions() const {
        requireAllInputsConnected();
        std::vector<std::vector<uint64_t>> result;
        result.reserve(featureInputs.size());
        for (const std::optional<Tensor>& input : featureInputs) {
            const std::vector<uint64_t>& physicalDimensions = input->getDescriptor().getDimensions();
            result.emplace_back(physicalDimensions.begin() + 1, physicalDimensions.end());
        }
        return result;
    }

    void resolveForwardMetadata() {
        requireAllInputsConnected();
        const std::vector<std::vector<uint64_t>> featureDimensions = inputFeatureDimensions();
        backwardPlan = EinsumBackwardPlanner::parseAndPlan(equation, featureDimensions);
    }

    ResolvedEinsumEquation makePhysicalForwardEquation() const {
        THOR_THROW_IF_FALSE(backwardPlan.has_value());
        ResolvedEinsumEquation physical = backwardPlan->feature_equation;

        if (physical.label_dimensions.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            throw std::logic_error("EinsumLayer cannot allocate an internal batch label id.");
        }
        const int32_t batchLabel = static_cast<int32_t>(physical.label_dimensions.size());
        physical.label_dimensions.push_back(batchCapacity());

        for (ResolvedEinsumOperand& operand : physical.inputs) {
            operand.axis_labels.insert(operand.axis_labels.begin(), batchLabel);
        }
        physical.output_labels.insert(physical.output_labels.begin(), batchLabel);
        physical.output_dimensions.insert(physical.output_dimensions.begin(), batchCapacity());
        // The batch label is intentionally absent from reduction_labels.
        return physical;
    }

    std::vector<Tensor> concreteFeatureInputs() const {
        requireAllInputsConnected();
        std::vector<Tensor> result;
        result.reserve(featureInputs.size());
        for (const std::optional<Tensor>& input : featureInputs) {
            result.push_back(input.value());
        }
        return result;
    }

    std::string equation;
    uint32_t expectedNumInputs = 0;
    std::optional<EinsumLayerBackwardPlan> backwardPlan;
    std::shared_ptr<StampedEinsum> stampedForward;
    std::vector<std::shared_ptr<StampedEinsumOperandBackward>> stampedBackward;

    std::set<uint64_t> allFeatureInputTensorIds;
    std::set<uint64_t> stillWaitingForFeatureInputTensorIds;
    uint32_t currentValidExampleCount = 0;
    bool batchCardinalitySet = false;

    std::vector<Event> forwardInputReadyEvents;
    Event backwardErrorReadyEvent;
};

}  // namespace ThorImplementation

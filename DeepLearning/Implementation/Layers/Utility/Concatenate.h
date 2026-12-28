#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/Layer.h"
#include "DeepLearning/Implementation/Layers/MultiConnectionLayer.h"
#include "DeepLearning/Implementation/Layers/DistinctProducerStreamJoin.h"
#include "DeepLearning/Implementation/Layers/DistinctTargetStreamFanout.h"
#include "DeepLearning/Implementation/Layers/OwnKernels.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/Expression/DirectConvSourceText.h"
#include "Utilities/Expression/FusableKernels.h"
#include "Utilities/Expression/PlanFusion.h"
#include "Utilities/TensorOperations/Misc/Concatenate.h"
#include "Utilities/TensorOperations/Misc/Split.h"

namespace ThorImplementation {

/**
 * All tensors that are being concatenated need to have the same number of dimensions.
 * All dimensions other than the concatenation axis need to be of equal size among all tensors.
 *
 * Example 1:
 * axis = 0
 * Tensor0 has dimensions [32][16]
 * Tensor1 has dimensions [20][16]
 * The concatenated tensor has dimensions [52][16]
 * Tensor0's entries are in [0..31] [0..15]
 * Tensor1's entries are in [32..51][0..15]
 *
 * Example 2:
 * axis = 1
 * Tensor0 has dimensions [32][16]
 * Tensor1 has dimensions [32][10]
 * The concatenated tensor has dimensions [32][26]
 * Tensor0's entries are in [0..31] [0..15]
 * Tensor1's entries are in [0..31][16..25]
 *
 * Example 3:
 * axis = 1
 * Tensor0 has dimensions [64] [8][128]
 * Tensor1 has dimensions [64][16][128]
 * Tensor2 has dimensions [64] [8][128]
 * The concatenated tensor has dimensions [64][32][128]
 * Tensor0's entries are in [0..63]  [0..7][0..127]
 * Tensor1's entries are in [0..63] [8..23][0..127]
 * Tensor2's entries are in [0..63][24..31][0..127]
 *
 * Each input may have its own data type; the output has outputDataType, and an input of another type is converted as
 * it moves (one kernel launch reads every input and writes the output, converting as TypeConverter does). The backward
 * split converts the output's gradient back to each input's type. An input of an integral type (BOOLEAN included), or
 * every input when the output's type is integral, takes no gradient: its split destination is null.
 *
 * A partial batch is moved whole, as every dense layer computes it (Thor's partial-batch contract, NetworkInput.h). The
 * gradient is zero past the valid examples, and what reads an input's gradient reads all of it: rows left out would keep an
 * earlier batch's.
 *
 * Fusing (OwnKernels.h): the copy of each input is offered by itself, to be one kernel with the one that makes the input,
 * which then writes it in its place in the output; and in the backward with the one that reads the input's gradient, which
 * then reads it in its place there. What no kernel takes is moved in one launch, as when nothing is fused.
 */
class Concatenate : public MultiConnectionLayer, public OwnKernels {
   public:
    ~Concatenate() override {}

    Concatenate(unsigned int axis, uint32_t expectedNumInputs, DataType outputDataType) {
        this->axis = (int)axis;
        this->expectedNumInputs = expectedNumInputs;
        this->outputDataType = outputDataType;
        if (expectedNumInputs < 2)
            throw std::invalid_argument("Concatenate requires at least two declared inputs.");
        previousLayers.resize(expectedNumInputs);
        featureInputs.resize(expectedNumInputs);
        streams.resize(expectedNumInputs);
        errorOutputs.resize(expectedNumInputs);
        forwardInputReadyEvents.resize(expectedNumInputs);
    }

    std::optional<Tensor> createFeatureOutputTensor() override {
        if (featureInputs.size() <= 1) {
            THOR_THROW_LOGIC_ERROR("Concatenate requires at least two feature inputs, but received " +
                                   std::to_string(featureInputs.size()) + layerContext() + ".");
        }
        if (!featureInputs.front().has_value()) {
            THOR_THROW_LOGIC_ERROR("Concatenate input[0] is missing" + layerContext() +
                                   ". Every Concatenate input connection must provide a tensor.");
        }

        const TensorDescriptor &referenceDescriptor = featureInputs.front().value().getDescriptor();
        const std::vector<uint64_t> &referenceDimensions = referenceDescriptor.getDimensions();
        if (axis >= referenceDimensions.size()) {
            THOR_THROW_LOGIC_ERROR(
                "Concatenate physical axis " + std::to_string(axis) + " is out of range for input rank " +
                std::to_string(referenceDimensions.size()) + layerContext() + ". input_shapes=" + inputShapesToString() +
                ". Implementation-layer axes include the batch dimension; an API concatenation axis is stamped as axis + 1.");
        }

        const unsigned int numDimensions = referenceDimensions.size();
        uint64_t newAxisSize = referenceDimensions[axis];
        for (unsigned int i = 1; i < featureInputs.size(); ++i) {
            if (!featureInputs[i].has_value()) {
                THOR_THROW_LOGIC_ERROR("Concatenate input[" + std::to_string(i) + "] is missing" + layerContext() +
                                       ". Every Concatenate input connection must provide a tensor. input_shapes=" + inputShapesToString() +
                                       ".");
            }

            const TensorDescriptor &descriptor = featureInputs[i].value().getDescriptor();
            const std::vector<uint64_t> &dimensions = descriptor.getDimensions();
            if (dimensions.size() != numDimensions) {
                THOR_THROW_LOGIC_ERROR("Concatenate rank mismatch at input[" + std::to_string(i) + "]" + layerContext() +
                                       ". physical_concatenation_axis=" + std::to_string(axis) +
                                       ", expected_rank_from_input_0=" + std::to_string(numDimensions) +
                                       ", actual_rank=" + std::to_string(dimensions.size()) + ", input_shapes=" + inputShapesToString() +
                                       ". All Concatenate inputs must have the same rank. "
                                       "After rank validation, every non-concatenation dimension must match.");
            }

            for (unsigned int j = 0; j < numDimensions; ++j) {
                if (j == axis)
                    continue;
                if (dimensions[j] != referenceDimensions[j]) {
                    THOR_THROW_LOGIC_ERROR(
                        "Concatenate input shape mismatch at input[" + std::to_string(i) + "], mismatched physical dimension " +
                        std::to_string(j) + layerContext() + ". physical_concatenation_axis=" + std::to_string(axis) +
                        ", expected_dimension=" + std::to_string(referenceDimensions[j]) +
                        ", actual_dimension=" + std::to_string(dimensions[j]) + ", input_shapes=" + inputShapesToString() +
                        ". All inputs must have identical dimensions except on physical axis " + std::to_string(axis) +
                        ". Check sequence/window lengths, preserved prefix dimensions, and the selected API concatenation axis "
                        "(the implementation axis includes the batch dimension).");
                }
            }
            newAxisSize += dimensions[axis];
        }

        std::vector<uint64_t> outputDimensions = referenceDimensions;
        outputDimensions[axis] = newAxisSize;
        TensorDescriptor outputDescriptor = TensorDescriptor(outputDataType, outputDimensions);

        return Tensor(featureInputs[0].value().getPlacement(), outputDescriptor);
    }

    void compileImpl() override {
        MultiConnectionLayer::compileImpl();
        THOR_THROW_IF_FALSE(featureOutputs.size() == 1);
        THOR_THROW_IF_FALSE(featureOutputs[0].has_value());
        THOR_THROW_IF_FALSE(nextLayers.size() == 1);
        THOR_THROW_IF_FALSE(featureInputs[0].has_value());
        THOR_THROW_IF_FALSE(featureInputs[0].value().getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU);
        THOR_THROW_IF_FALSE(!streams.empty());
        ScopedGpu scopedGpu(featureInputs[0].value().getPlacement().getDeviceNum());
        const uint32_t numSplitTensors = static_cast<uint32_t>(featureInputs.size());

        // Feature-input connections cannot change after compilation, and Tensor handles retain their backing
        // allocation for their lifetime, so the pointers are fixed for the runnable layer and go to every launch as
        // its parameters.
        splitTensorFeatureInputMemories.assign(numSplitTensors, nullptr);
        for (uint32_t i = 0; i < numSplitTensors; ++i) {
            THOR_THROW_IF_FALSE(featureInputs[i].has_value());
            splitTensorFeatureInputMemories[i] = featureInputs[i].value().getMemPtr();
        }

        if (errorInputs[0].has_value()) {
            // Backpropagation through Concatenate may be sparse: an input that takes no gradient has a null
            // destination, and the split neither reads nor writes its span.
            splitTensorErrorOutputMemories.assign(numSplitTensors, nullptr);
            for (uint32_t i = 0; i < numSplitTensors; ++i) {
                if (errorOutputs[i].has_value()) splitTensorErrorOutputMemories[i] = errorOutputs[i].value().getMemPtr();
            }
        }

        const TensorDescriptor &outputDescriptor = featureOutputs[0].value().getDescriptor();
        const std::vector<uint64_t> &outputDimensions = outputDescriptor.getDimensions();
        THOR_THROW_IF_FALSE(axis < outputDimensions.size());

        uint64_t innerElements = 1;
        for (uint32_t d = axis + 1; d < outputDimensions.size(); ++d)
            innerElements = checkedMultiply(innerElements, outputDimensions[d],
                                            "Concatenate inner geometry overflow.");

        // A span is one input's elements of one outer slice: its extent on the axis times the elements after it.
        splitTensorDataTypes.assign(numSplitTensors, outputDataType);
        spanElementsPerSplitTensor.assign(numSplitTensors, 0);
        uint64_t packedSliceElements = 0;
        for (uint32_t i = 0; i < numSplitTensors; ++i) {
            const TensorDescriptor &descriptor = featureInputs[i].value().getDescriptor();
            splitTensorDataTypes[i] = descriptor.getDataType();
            spanElementsPerSplitTensor[i] = checkedMultiply(descriptor.getDimensions()[axis], innerElements,
                                                            "Concatenate span geometry overflow.");
            if (spanElementsPerSplitTensor[i] > std::numeric_limits<uint64_t>::max() - packedSliceElements)
                throw std::invalid_argument("Concatenate span geometry overflow.");
            packedSliceElements += spanElementsPerSplitTensor[i];
        }
        THOR_THROW_IF_FALSE(packedSliceElements > 0);

        outerSlices = 1;
        for (uint32_t d = 0; d < axis; ++d)
            outerSlices = checkedMultiply(outerSlices, outputDimensions[d], "Concatenate outer geometry overflow.");

        for (unsigned int i = 0; i < featureInputs.size(); ++i)
            allFeatureInputTensorIds.insert(featureInputs[i].value().getTensorId());

        // The gradients' dtypes: BF16 of an FP8 tensor (gradientDataTypeOf), as the layers that read the output and wrote
        // the inputs make them.
        errorSplitTensorDataTypes.assign(numSplitTensors, outputDataType);
        for (uint32_t i = 0; i < numSplitTensors; ++i)
            errorSplitTensorDataTypes[i] = i < errorOutputs.size() && errorOutputs[i].has_value() ? errorOutputs[i]->getDataType() : gradientDataTypeOf(splitTensorDataTypes[i]);

        // Nothing is fused until NetworkKernelFusion says so again.
        fusions.clear();
        ++changes;
    }

    void replaceErrorInput(std::optional<Tensor> oldErrorInput, std::optional<Tensor> newErrorInput) override {
        MultiConnectionLayer::replaceErrorInput(oldErrorInput, newErrorInput);
        ++changes;
    }

    // Fusing kernels across layers (OwnKernels.h): a launch an input.
    [[nodiscard]] std::vector<Launch> ownLaunchesIn(LayerPass pass) override {
        const bool forward = pass != LayerPass::Backward;
        if (spanElementsPerSplitTensor.empty() || !featureOutputs.at(0).has_value() || (!forward && !errorInputs.at(0).has_value())) return {};
        const Tensor whole = forward ? featureOutputs[0].value() : errorInputs[0].value();
        const bool offered = hasWordPackets(pass) && whole.isDenseContiguous();
        const uint64_t bytes = TensorDescriptor::getArraySizeInBytes(1, whole.getDataType());
        ConcatenatedSpan span;
        span.slice = packedSliceElements();
        span.slices = whole.getTotalNumElements() / span.slice;
        uintptr_t part = reinterpret_cast<uintptr_t>(whole.getMemPtr<void>());
        std::vector<Launch> launches(featureInputs.size());
        for (size_t i = 0; i < launches.size(); ++i) {
            span.span = spanElementsPerSplitTensor[i];
            const std::optional<Tensor> &own = forward ? featureInputs[i] : errorOutputs[i];
            const uint64_t partBytes = span.slices * span.span * bytes;
            if (span.span != 0 && own.has_value()) {
                // (The part's memory is counted as if the parts were one after another.)
                (forward ? launches[i].written_parts : launches[i].read_parts).push_back({part, partBytes});
                (forward ? launches[i].reads : launches[i].writes).push_back(own.value());
                (forward ? launches[i].writes : launches[i].reads).push_back(whole);
                if (offered && (forward ? isWrittenInSectors(span) : span.span * bytes >= kSectorBytes) && own->isDenseContiguous() && isFused(own->getDataType()) && isFused(whole.getDataType())) {
                    auto offer = std::make_shared<StageFusionOffer>();
                    offer->inputs = launches[i].reads;
                    offer->outputs = launches[i].writes;
                    offer->own_kernel = [span, forward](const std::vector<StageFusionTensor> &reads, const std::vector<StageFusionTensor> &writes) {
                        const StageFusionTensor &from = reads.at(0), &to = writes.at(0);
                        return StageFusion{{fusableSpanCopy(from.tensor, from.dtype, to.tensor, to.dtype, span, /*apart=*/!forward)}, {}};
                    };
                    launches[i].offer = std::move(offer);
                }
            }
            part += partBytes;
            span.offset += span.span;
        }
        return launches;
    }
    [[nodiscard]] Stream ownKernelsStream() const override { return streams.at(0); }
    [[nodiscard]] std::string ownKernelsLabel() const override { return "Concatenate#" + std::to_string(getId()); }
    [[nodiscard]] std::vector<Layer *> layersReadingOwnOutput(LayerPass pass, const Tensor &output) const override {
        if (pass != LayerPass::Backward) return nextLayers.at(0).has_value() ? CustomLayer::layersReadingFeature(nextLayers[0].value()) : std::vector<Layer *>{};
        for (size_t i = 0; i < errorOutputs.size(); ++i)
            if (errorOutputs[i].has_value() && errorOutputs[i].value() == output && previousLayers[i].has_value())
                return CustomLayer::layersReadingGradient(previousLayers[i].value(), output);
        return {};
    }
    [[nodiscard]] bool ownBackwardMayRead(const Tensor &) const override { return false; }
    void setOwnKernelFusion(LayerPass pass, std::shared_ptr<const PlanFusion> fusion) override {
        fusions.erase(pass);
        if (fusion == nullptr) return;
        // Null for the inputs whose copy a fused kernel does.
        std::vector<void *> moved = pass == LayerPass::Backward ? splitTensorErrorOutputMemories : splitTensorFeatureInputMemories;
        for (size_t i = 0; i < moved.size(); ++i)
            if (fusion->stages.at(i) != PlanFusion::Launches::AsStamped) moved[i] = nullptr;
        fusions[pass] = {std::move(fusion), std::move(moved)};
    }
    [[nodiscard]] uint64_t ownKernelsGeneration() const override { return changes; }

    void initialize() override {
        MultiConnectionLayer::initialize();
        stillWaitingForFeatureInputTensors = allFeatureInputTensorIds;
    }

    void infer(std::optional<Tensor> inputTensor,
               std::optional<Tensor> outputTensor,
               Stream stream,
               unsigned int connectionNumber) override {}

    void backProp(std::optional<Tensor> dataIn,
                  std::optional<Tensor> errorIn,
                  std::optional<Tensor> errorOut,
                  Stream stream,
                  unsigned int connectionNumber) override {}

    void backward(std::optional<Tensor> errorInput, uint32_t batchSize = 0) override {
        if (errorInput.has_value()) {
            launchSplit(memoriesMovedIn(LayerPass::Backward),
                        errorSplitTensorDataTypes,
                        errorInput.value().getMemPtr(),
                        errorInput.value().getDataType(),
                        outerSlices,
                        spanElementsPerSplitTensor,
                        streams[0]);
            launchFused(LayerPass::Backward);
        }

        ThorImplementation::detail::recordCompletionAndWaitOnDistinctTargetStreams(
            streams[0],
            backwardOutputsReadyEvent,
            streams,
            /*firstLogicalTarget=*/0);
        for (unsigned int i = 0; i < errorOutputs.size(); ++i)
            previousLayers[i].value()->backward(errorOutputs[i], batchSize);
    }

    void forward(std::optional<Tensor> featureInput, bool validationPass, uint32_t batchSize = 0) override {
        THOR_THROW_IF_FALSE(featureInput.has_value());
        const std::vector<uint64_t> inputDimensions = featureInput.value().getDescriptor().getDimensions();
        THOR_THROW_IF_FALSE(!inputDimensions.empty());
        THOR_THROW_IF_FALSE(inputDimensions.front() >= 1);
        THOR_THROW_IF_FALSE(inputDimensions.front() <= std::numeric_limits<uint32_t>::max());
        const uint32_t physicalBatchCapacity = static_cast<uint32_t>(inputDimensions.front());
        const uint32_t resolvedValidExampleCount = batchSize == 0 ? physicalBatchCapacity : batchSize;
        THOR_THROW_IF_FALSE(resolvedValidExampleCount >= 1);
        THOR_THROW_IF_FALSE(resolvedValidExampleCount <= physicalBatchCapacity);

        if (axis == 0) {
            // Concatenating along the physical batch axis appends complete batches. A partial
            // input would place padding before valid examples from a later input, violating
            // Thor's valid-prefix batch contract. Until Concatenate compacts valid rows, only
            // full-capacity inputs are supported on axis zero.
            THOR_THROW_IF_FALSE(resolvedValidExampleCount == physicalBatchCapacity);
        } else if (batchCardinalitySet) {
            THOR_THROW_IF_FALSE(currentValidExampleCount == resolvedValidExampleCount);
        } else {
            currentValidExampleCount = resolvedValidExampleCount;
            batchCardinalitySet = true;
        }

        auto it = stillWaitingForFeatureInputTensors.find(featureInput.value().getTensorId());
        THOR_THROW_IF_FALSE(it != stillWaitingForFeatureInputTensors.end());
        stillWaitingForFeatureInputTensors.erase(it);

        if (!stillWaitingForFeatureInputTensors.empty())
            return;

        stillWaitingForFeatureInputTensors = allFeatureInputTensorIds;

        detail::waitForDistinctProducerStreams(streams[0], streams, forwardInputReadyEvents, 1);

        const LayerPass pass = isInferenceOnly() || validationPass ? LayerPass::Evaluation : LayerPass::Training;
        launchConcatenate(
            featureOutputs[0].value().getMemPtr(),
            outputDataType,
            memoriesMovedIn(pass),
            splitTensorDataTypes,
            outerSlices,
            spanElementsPerSplitTensor,
            streams[0],
            NullSources::AreWrittenElsewhere);
        launchFused(pass);

        uint32_t outputValidExampleCount = currentValidExampleCount;
        if (axis == 0) {
            const std::vector<uint64_t> outputDimensions = featureOutputs[0].value().getDescriptor().getDimensions();
            THOR_THROW_IF_FALSE(!outputDimensions.empty());
            THOR_THROW_IF_FALSE(outputDimensions.front() >= 1);
            THOR_THROW_IF_FALSE(outputDimensions.front() <= std::numeric_limits<uint32_t>::max());
            outputValidExampleCount = static_cast<uint32_t>(outputDimensions.front());
        }

        // Expecting to get tail-recursion optimization of -O3 so that stack space does not build up here.
        nextLayers[0].value()->forward(featureOutputs[0], validationPass, outputValidExampleCount);
        currentValidExampleCount = 0;
        batchCardinalitySet = false;
    }

    void cleanup() override {
        THOR_THROW_IF_FALSE(featureInputs[0].has_value());
        TensorPlacement placement = featureInputs[0].value().getPlacement();
        THOR_THROW_IF_FALSE(placement.getMemDevice() == TensorPlacement::MemDevices::GPU);
        splitTensorFeatureInputMemories.clear();
        splitTensorErrorOutputMemories.clear();
        splitTensorDataTypes.clear();
        spanElementsPerSplitTensor.clear();
        outerSlices = 1;
        for (Event& event : forwardInputReadyEvents)
            event = Event();
        backwardOutputsReadyEvent = Event();
    }

    void connectToNextLayer(Layer *nextLayer, int driverConnectionType = 0, int loaderConnectionType = 0) override {
        THOR_THROW_IF_FALSE(!running);
        nextLayers.push_back(nextLayer);
        featureOutputs.emplace_back(createFeatureOutputTensor());
        errorInputs.emplace_back(nextLayer->connectToPreviousLayer(
            this, featureOutputs.back(), streams[0], shouldConnectToBackPropErrorIn() && !isBackPropStub(), loaderConnectionType));

        THOR_THROW_IF_FALSE(featureOutputs.back().has_value());
        if (errorInputs.back().has_value()) {
            THOR_THROW_IF_FALSE(errorInputs.back().value().getDescriptor() == errorInputs.front().value().getDescriptor());
            THOR_THROW_IF_FALSE(errorInputs.back().value().getDescriptor() == featureOutputs.back().value().getDescriptor());
            THOR_THROW_IF_FALSE(errorInputs.back().value().getPlacement() == errorInputs.front().value().getPlacement());
            THOR_THROW_IF_FALSE(errorInputs.back().value().getPlacement() == featureOutputs.back().value().getPlacement());
        }

        if (!errorInputs.back().has_value()) {
            for (uint32_t i = 0; i < errorOutputs.size(); ++i) {
                THOR_THROW_IF_FALSE(previousLayers[i].has_value());
                if (errorOutputs[i].has_value())
                    previousLayers[i].value()->replaceErrorInput(errorOutputs[i], std::nullopt);
            }
        }

        ensureNoDeviceCrossing();
    }

    std::optional<Tensor> connectToPreviousLayer(
        Layer *previousLayer, std::optional<Tensor> featureInput, Stream stream, bool backPropagateError, int connectionType) override {
        THOR_THROW_IF_FALSE(!running);
        THOR_THROW_IF_FALSE(featureInput.has_value());
        THOR_THROW_IF_FALSE(previousLayer != nullptr);

        if (connectionType < 0 || static_cast<uint32_t>(connectionType) >= expectedNumInputs) {
            throw std::logic_error("Concatenate input connection type " + std::to_string(connectionType) +
                                   " is outside the declared input range [0," +
                                   std::to_string(expectedNumInputs - 1) + "].");
        }
        const uint32_t inputIndex = static_cast<uint32_t>(connectionType);
        if (featureInputs[inputIndex].has_value() || previousLayers[inputIndex].has_value()) {
            throw std::logic_error("Concatenate input[" + std::to_string(inputIndex) +
                                   "] was connected more than once. Every Concatenate connection must carry its declared input port.");
        }

        for (uint32_t i = 0; i < featureInputs.size(); ++i) {
            if (!featureInputs[i].has_value())
                continue;
            THOR_THROW_IF_FALSE(featureInput.value().getPlacement() == featureInputs[i].value().getPlacement());
        }

        streams[inputIndex] = stream;
        previousLayers[inputIndex] = previousLayer;
        featureInputs[inputIndex] = featureInput;
        if (backPropagateError && !isInferenceOnly() && takesGradient(featureInput.value().getDescriptor().getDataType()))
            errorOutputs[inputIndex] = gradientTensorLike(featureInput.value());
        else
            errorOutputs[inputIndex] = std::nullopt;

        THOR_THROW_IF_FALSE(featureInputs[inputIndex].has_value());
        if (errorOutputs[inputIndex].has_value()) {
            THOR_THROW_IF_FALSE(featureInputs[inputIndex].value().getDescriptor() == errorOutputs[inputIndex].value().getDescriptor());
            THOR_THROW_IF_FALSE(featureInputs[inputIndex].value().getPlacement() == errorOutputs[inputIndex].value().getPlacement());
        }
        ensureNoDeviceCrossing();

        return errorOutputs[inputIndex];
    }

   private:
    uint32_t expectedNumInputs;
    DataType outputDataType;

    // A gradient passes through the conversion only between floating-point types.
    bool takesGradient(DataType inputDataType) const {
        return !TensorDescriptor::isIntegralType(inputDataType) && !TensorDescriptor::isIntegralType(outputDataType);
    }

    static bool isFused(DataType dataType) { return DirectConvText::isValueDType(dataType) || DirectConvText::isFp8DType(dataType); }

    uint64_t packedSliceElements() const {
        uint64_t elements = 0;
        for (const uint64_t span : spanElementsPerSplitTensor) elements += span;
        return elements;
    }

    // Memory is moved in sectors. One launch writes a slice's inputs into the sectors they share while these are in the L2.
    // Launches of their own each read and write the shared ones again: with 40 of a slice's 160 bytes, and 12 of 48, networks
    // took 1.4 and 1.7 times as long fused as apart (RTX 5090, zip 2553). So an input is written in place only where it shares
    // no sector. Read in place, it costs at most the two sectors its ends share, against a write and a read of the copy: that
    // pays from a sector on.
    static constexpr uint64_t kSectorBytes = 32;
    bool isWrittenInSectors(const ConcatenatedSpan &span) const {
        return (span.slice | span.offset | span.span) * TensorDescriptor::getArraySizeInBytes(1, outputDataType) % kSectorBytes == 0;
    }

    // Whether every input's part of a slice is 4-byte words of both types from a word on. Narrower ones are moved in shifted
    // packets, all of them together (launchConcatenate), which no fused kernel does.
    // Of the backward, of their gradients.
    bool hasWordPackets(LayerPass pass) const {
        constexpr uint64_t kWordBytes = 4;
        const bool backward = pass == LayerPass::Backward;
        if (backward && (errorInputs.empty() || !errorInputs[0].has_value())) return false;
        const DataType whole = backward ? errorInputs[0]->getDataType() : outputDataType;
        uint64_t bytes = 0;
        for (size_t i = 0; i < spanElementsPerSplitTensor.size(); ++i)
            for (const DataType dataType : {backward ? errorSplitTensorDataTypes.at(i) : splitTensorDataTypes[i], whole})
                bytes |= spanElementsPerSplitTensor[i] * TensorDescriptor::getArraySizeInBytes(1, dataType);
        return bytes % kWordBytes == 0;
    }

    // The inputs, or in the backward their gradients, that the one launch moves; the others are null.
    const std::vector<void *> &memoriesMovedIn(LayerPass pass) const {
        const auto fused = fusions.find(pass);
        if (fused != fusions.end()) return fused->second.moved;
        return pass == LayerPass::Backward ? splitTensorErrorOutputMemories : splitTensorFeatureInputMemories;
    }
    // The fused kernels that are launched here: a forward's, which end in an input's copy, and a backward's, which begin with it.
    void launchFused(LayerPass pass) {
        const auto fused = fusions.find(pass);
        if (fused == fusions.end()) return;
        for (const auto &[input, kernels] : fused->second.fusion->launched_at) kernels->run(streams[0]);
    }

    static std::string dimensionsToString(const std::vector<uint64_t> &dimensions) {
        std::ostringstream out;
        out << '[';
        for (std::size_t i = 0; i < dimensions.size(); ++i) {
            if (i != 0)
                out << ',';
            out << dimensions[i];
        }
        out << ']';
        return out.str();
    }

    std::string inputShapesToString() const {
        std::ostringstream out;
        out << '{';
        for (std::size_t i = 0; i < featureInputs.size(); ++i) {
            if (i != 0)
                out << ", ";
            out << "input[" << i << "]=";
            if (featureInputs[i].has_value())
                out << dimensionsToString(featureInputs[i].value().getDescriptor().getDimensions());
            else
                out << "<missing>";
        }
        out << '}';
        return out.str();
    }

    std::string layerContext() const {
        std::ostringstream out;
        out << " for Concatenate layer id=" << getId();
        if (!getName().empty())
            out << " name='" << getName() << '\'';
        return out.str();
    }

    static uint64_t checkedMultiply(uint64_t lhs, uint64_t rhs, const char *what) {
        if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs)
            throw std::invalid_argument(what);
        return lhs * rhs;
    }

    unsigned int axis;

    std::vector<void *> splitTensorFeatureInputMemories;
    std::vector<void *> splitTensorErrorOutputMemories;
    std::vector<DataType> splitTensorDataTypes;
    std::vector<DataType> errorSplitTensorDataTypes;  // of the inputs' gradients
    std::vector<uint64_t> spanElementsPerSplitTensor;
    uint64_t outerSlices = 1;

    std::set<unsigned long> allFeatureInputTensorIds;
    std::set<unsigned long> stillWaitingForFeatureInputTensors;
    uint32_t currentValidExampleCount = 0;
    bool batchCardinalitySet = false;

    struct Fused {
        std::shared_ptr<const PlanFusion> fusion;
        std::vector<void *> moved;  // memoriesMovedIn
    };
    std::map<LayerPass, Fused> fusions;
    uint64_t changes = 0;  // of its launches, for NetworkKernelFusion

    std::vector<Event> forwardInputReadyEvents;
    Event backwardOutputsReadyEvent;
};

}  // namespace ThorImplementation

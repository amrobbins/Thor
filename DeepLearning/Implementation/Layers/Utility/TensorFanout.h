#pragma once

#include <optional>
#include <utility>
#include <vector>
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Implementation/Layers/Layer.h"
#include "DeepLearning/Implementation/Layers/DistinctProducerStreamJoin.h"
#include "DeepLearning/Implementation/Layers/DistinctTargetStreamFanout.h"
#include "DeepLearning/Implementation/Layers/OwnKernels.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/Expression/PlanFusion.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionDescriptor.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <array>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace ThorImplementation {

// TensorFanout has a single input tensor that is connected to multiple output tensors.
// New streams are created for outputs 1+
class TensorFanout : public MultiConnectionLayer, public OwnKernels {
   public:
    TensorFanout() {}

    ~TensorFanout() override {}

    void connectToNextLayer(Layer *nextLayer, int driverConnectionType = 0, int loaderConnectionType = 0) override {
        // If this is not the first connection
        if (errorInputs.size() == streams.size()) {
            streams.emplace_back(streams[0].getGpuNum());
        }
        // The set of errorInputs is checked during compile to make optimizations when possible
        errorInputs.push_back(nextLayer->connectToPreviousLayer(
            this, featureInputs[0], streams.back(), shouldConnectToBackPropErrorIn() && !isBackPropStub(), loaderConnectionType));
        nextLayers.push_back(nextLayer);
    }

    std::optional<Tensor> connectToPreviousLayer(
        Layer *previousLayer, std::optional<Tensor> featureInput, Stream stream, bool backPropagateError, int connectionType = 0) override {
        // This special case layer can only be connected to on a single input feature tensor
        THOR_THROW_IF_FALSE(featureInputs.empty());
        THOR_THROW_IF_FALSE(featureInput.has_value());
        THOR_THROW_IF_FALSE(errorOutputs.empty());
        THOR_THROW_IF_FALSE(streams.empty());
        THOR_THROW_IF_FALSE(previousLayers.empty());
        featureInputs.push_back(featureInput);
        featureOutputs.push_back(featureInput);
        if (backPropagateError && !isInferenceOnly())
            errorOutputs.push_back(gradientTensorLike(featureInput.value()));
        else
            errorOutputs.push_back(std::nullopt);
        streams.push_back(stream);
        previousLayers.push_back(previousLayer);

        return errorOutputs[0];
    }

    std::optional<Tensor> createFeatureOutputTensor() override { return std::nullopt; }

    // Thor-managed row-partition fanouts carry their already-resolved placement
    // descriptor as stamp-time metadata. Ordinary TensorFanout instances leave
    // this unset. The metadata is runtime-only and is never serialized.
    void setRowPartitionDescriptorForStamp(RowPartitionDescriptor descriptor) {
        rowPartitionDescriptorForStamp = std::move(descriptor);
    }

    [[nodiscard]] std::optional<RowPartitionDescriptor> getRowPartitionDescriptorForStamp() const {
        return rowPartitionDescriptorForStamp;
    }

    bool registerFusedCustomLossGradientWithDrivingLayer(const Tensor& predictions,
                                                         const Tensor& labels,
                                                         DynamicExpression gradientExpression,
                                                         std::string predictionsName,
                                                         std::string labelsName,
                                                         std::string gradientName,
                                                         const Tensor& batchValidityMask,
                                                         std::string batchValidityMaskName,
                                                         Loss* ownerLoss = nullptr) {
        if (isInferenceOnly())
            return false;
        if (featureInputs.size() != 1 || !featureInputs[0].has_value() || featureInputs[0].value() != predictions)
            return false;
        if (previousLayers.size() != 1 || !previousLayers[0].has_value())
            return false;

        auto* customLayer = dynamic_cast<CustomLayer*>(previousLayers[0].value());
        if (customLayer == nullptr)
            return false;

        fusedCustomLossGradientRegisteredWithDrivingLayer = customLayer->registerFusedCustomLossGradient(predictions,
                                                                                                           labels,
                                                                                                           std::move(gradientExpression),
                                                                                                           std::move(predictionsName),
                                                                                                           std::move(labelsName),
                                                                                                           std::move(gradientName),
                                                                                                           batchValidityMask,
                                                                                                           std::move(batchValidityMaskName),
                                                                                                           ownerLoss);
        if (fusedCustomLossGradientRegisteredWithDrivingLayer) {
            fusedCustomLossGradientPredictions = predictions;
            fusedCustomLossGradientOwner = ownerLoss;
        } else {
            fusedCustomLossGradientOwner = nullptr;
        }
        return fusedCustomLossGradientRegisteredWithDrivingLayer;
    }

    // allocate anything needed for execution, choose optimal kernels, etc.
    void compileImpl() override {
        MultiConnectionLayer::compileImpl();
        THOR_THROW_IF_FALSE(featureInputs.size() == 1);
        THOR_THROW_IF_FALSE(featureInputs[0].has_value());
        TensorPlacement placement = featureInputs[0].value().getPlacement();
        THOR_THROW_IF_FALSE(placement.getMemDevice() == TensorPlacement::MemDevices::GPU);
        ScopedGpu scopedGpu(featureInputs[0].value().getPlacement().getDeviceNum());
        backwardInputReadyEvents.clear();
        backwardInputReadyEvents.resize(streams.size());
        inputReadyEvent = Event();
        for (unsigned int i = 0; i < errorInputs.size(); ++i) {
            if (errorInputs[i].has_value())
                allErrorInputTensorIds.insert(errorInputs[i].value().getTensorId());
        }
        requireSummableGradients();
        resolvePackedRows();

        if (fusedCustomLossGradientRegisteredWithDrivingLayer &&
            !(numPresentTensors(errorInputs) == 1 && numPresentTensors(errorOutputs) == 1)) {
            THOR_THROW_IF_FALSE(previousLayers.size() == 1 && previousLayers[0].has_value());
            auto* customLayer = dynamic_cast<CustomLayer*>(previousLayers[0].value());
            THOR_THROW_IF_FALSE(customLayer != nullptr);
            THOR_THROW_IF_FALSE(customLayer->unregisterFusedCustomLossGradient(fusedCustomLossGradientPredictions));
            if (fusedCustomLossGradientOwner != nullptr) {
                fusedCustomLossGradientOwner->notifyFusedGradientUnregisteredFromDrivingLayer(fusedCustomLossGradientPredictions);
            }
            fusedCustomLossGradientRegisteredWithDrivingLayer = false;
            fusedCustomLossGradientOwner = nullptr;
        }

        // When there is only one layer that back propagates (for example if the fanout is just to connect the tensor to a network output),
        // then the errorInput replaces the errorOutput so that back prop is a nop.
        // When there is no layer that back propagates, then prune the existing back prop path
        // The third option is that there are multiple present errorInputs, in that case they will be summed together and passed as errorOut
        if (numPresentTensors(errorInputs) == 1 && numPresentTensors(errorOutputs) == 1) {
            // Fuse
            THOR_THROW_IF_FALSE(previousLayers[0].has_value());
            previousLayers[0].value()->replaceErrorInput(errorOutputs[0], getFirstPresentTensor(errorInputs));
            errorOutputs[0] = getFirstPresentTensor(errorInputs);
        } else if (numPresentTensors(errorInputs) == 0 && numPresentTensors(errorOutputs) == 1) {
            // Prune
            std::optional<Tensor> newErrorOutput = std::nullopt;
            THOR_THROW_IF_FALSE(previousLayers[0].has_value());
            previousLayers[0].value()->replaceErrorInput(errorOutputs[0], newErrorOutput);
            errorOutputs[0] = newErrorOutput;
        }
    }

    void replaceErrorInput(std::optional<Tensor> oldErrorInput, std::optional<Tensor> newErrorInput) override {
        THOR_THROW_IF_FALSE(oldErrorInput.has_value());
        bool replacementHappend = false;
        for (unsigned int i = 0; i < errorInputs.size(); ++i) {
            if (!errorInputs[i].has_value() || errorInputs[i].value() != oldErrorInput.value())
                continue;
            replacementHappend = true;

            // TensorFanout::compileImpl() may fuse the only live downstream error input directly into the
            // upstream layer by replacing errorOutputs[0] with that downstream tensor.  A later layer
            // compile can still legally replace its own error input; the loss-owned Softmax does this when
            // its backward is computed externally by CategoricalCrossEntropy.  Keep the fused upstream
            // edge in sync, otherwise the upstream trainable layer keeps listening to the stale pre-replace
            // tensor and receives no loss gradient when the fanout also feeds a NetworkOutput.
            if (errorOutputs[0].has_value() && errorOutputs[0].value() == oldErrorInput.value()) {
                if (previousLayers[0].has_value())
                    previousLayers[0].value()->replaceErrorInput(errorOutputs[0], newErrorInput);
                errorOutputs[0] = newErrorInput;
            }

            allErrorInputTensorIds.erase(oldErrorInput.value().getTensorId());
            stillWaitingForErrorInputTensors.erase(oldErrorInput.value().getTensorId());
            errorInputs[i] = newErrorInput;
            ++gradientsChanged;
            if (newErrorInput.has_value()) {
                allErrorInputTensorIds.insert(newErrorInput.value().getTensorId());
                if (running)
                    stillWaitingForErrorInputTensors.insert(newErrorInput.value().getTensorId());
            }
        }
        THOR_THROW_IF_FALSE(replacementHappend);

        // Dynamic active-loss-root pruning can reduce the number of live downstream
        // gradients after compile.  Do not fuse a post-compile single-input fanout
        // by replacing errorOutputs[0] with the remaining downstream tensor: upstream
        // layers have already stamped their backward equations against the original
        // errorOutputs[0] tensor.  In that case TensorFanout::backward() must keep
        // materializing the one remaining input into the original reducer output.
        const uint32_t presentErrorInputCount = numPresentTensors(errorInputs);
        if (errorOutputs[0].has_value() && previousLayers[0].has_value() && presentErrorInputCount == 0) {
            previousLayers[0].value()->replaceErrorInput(errorOutputs[0], std::nullopt);
            errorOutputs[0] = std::nullopt;
        } else if (!compiled && errorOutputs[0].has_value() && previousLayers[0].has_value() && presentErrorInputCount == 1) {
            std::optional<Tensor> onlyErrorInput = getFirstPresentTensor(errorInputs);
            THOR_THROW_IF_FALSE(onlyErrorInput.has_value());
            if (errorOutputs[0].value() != onlyErrorInput.value()) {
                previousLayers[0].value()->replaceErrorInput(errorOutputs[0], onlyErrorInput);
                errorOutputs[0] = onlyErrorInput;
            }
        }

        if (compiled) {
            requireSummableGradients();
            resolvePackedRows();
        }
    }

    // release any resources that are used for execution and need to be released
    void cleanup() override {
        THOR_THROW_IF_FALSE(featureInputs.size() == 1);
        THOR_THROW_IF_FALSE(featureInputs[0].has_value());
        TensorPlacement placement = featureInputs[0].value().getPlacement();
        THOR_THROW_IF_FALSE(placement.getMemDevice() == TensorPlacement::MemDevices::GPU);
        ScopedGpu scopedGpu(featureInputs[0].value().getPlacement().getDeviceNum());
        inputReadyEvent = Event();
        backwardInputReadyEvents.clear();
        packedRowsCarriers.clear();
    }

    void infer(std::optional<Tensor> inputTensor, std::optional<Tensor> outputTensor, Stream stream, unsigned int connectionNumber) override {}
    void backProp(
        std::optional<Tensor> dataIn, std::optional<Tensor> errorIn, std::optional<Tensor> errorOut, Stream stream, unsigned int connectionNumber) override {}

    void forward(std::optional<Tensor> featureInput, bool validationPass, uint32_t batchSize = 0) override {
        THOR_THROW_IF_FALSE(featureInput.has_value());
        THOR_THROW_IF_FALSE(featureInput.value() == featureInputs[0]);

        // Synchronize each distinct physical target stream at the point at which
        // inputTensor is populated. Logical fanout aliases on one stream share one wait.
        ThorImplementation::detail::recordCompletionAndWaitOnDistinctTargetStreams(
            streams[0], inputReadyEvent, streams);

        std::unordered_set<Layer *> forwardedLayers;
        for (unsigned int i = 0; i < nextLayers.size(); ++i) {
            Layer *nextLayer = nextLayers[i].value();
            if (!forwardedLayers.insert(nextLayer).second) {
                continue;
            }
            nextLayer->forward(featureInput, validationPass, batchSize);
        }
    }

    void backward(std::optional<Tensor> errorInput, uint32_t batchSize = 0) override {
        if (!errorOutputs[0].has_value())
            return;

        // Experimental - back propagation stops at empty error input
        if (!errorInput.has_value())
            return;

        if (numPresentTensors(errorInputs) == 1) {
            std::optional<Tensor> onlyErrorInput = getFirstPresentTensor(errorInputs);
            THOR_THROW_IF_FALSE(onlyErrorInput.has_value());
            if (errorOutputs[0].value() == onlyErrorInput.value()) {
                // Compile-time single-input fanouts are fused so the downstream
                // error tensor is also the upstream error tensor.  In that case
                // backprop is a stream sync plus a direct upstream call.
                detail::waitForDistinctProducerStreams(streams[0], streams, backwardInputReadyEvents, 1);
                previousLayers[0].value()->backward(errorOutputs[0], batchSize);
                return;
            }
            // A fanout that was compiled with multiple live gradient inputs may be
            // dynamically pruned to one active loss root.  The upstream layer's
            // stamped backward equation still reads errorOutputs[0], so fall
            // through to sumErrorInputsByDType(); with one input this materializes
            // a copy into the original reducer output tensor.
        }

        THOR_THROW_IF_FALSE(stillWaitingForErrorInputTensors.count(errorInput.value().getTensorId()) == 1);
        stillWaitingForErrorInputTensors.erase(errorInput.value().getTensorId());
        if (!stillWaitingForErrorInputTensors.empty())
            return;

        stillWaitingForErrorInputTensors = allErrorInputTensorIds;

        detail::waitForDistinctProducerStreams(streams[0], streams, backwardInputReadyEvents, 1);

        if (sumFusion != nullptr) {
            // The sum is in a fused kernel, launched here or before.
            if (const auto group = sumFusion->launched_at.find(0); group != sumFusion->launched_at.end())
                group->second->run(streams[0]);
        } else {
            sumErrorInputsByDType();
        }

        // Expecting to get tail-recursion optimization of -O3 so that stack space does not build up here.
        previousLayers[0].value()->backward(errorOutputs[0], batchSize);
    }

    uint32_t getDownStreamFanoutMultiplier() override {
        uint32_t multiplier = 0;
        for (uint32_t i = 0; i < nextLayers.size(); ++i) {
            if (nextLayers[i].has_value()) {
                multiplier += nextLayers[i].value()->getDownStreamFanoutMultiplier();
            }
        }
        if (multiplier == 0) {
            // return a 1 to avoid possible divide by 0
            multiplier = 1;
        }
        return multiplier;
    }

    // Fusing kernels across layers (OwnKernels.h). The backward's sum, as a stage of an expression; nothing where it launches
    // none, sums a batch's active rows only, or cannot be fused (sumFusionOffer).
    [[nodiscard]] std::vector<Launch> ownLaunchesIn(LayerPass pass) override {
        if (pass != LayerPass::Backward || errorOutputs.empty() || !errorOutputs[0].has_value() || sumsActivePackedRowsOnly()) return {};
        std::vector<Tensor> gradients;
        for (const std::optional<Tensor> &errorInput : errorInputs)
            if (errorInput.has_value()) gradients.push_back(errorInput.value());
        std::shared_ptr<const StageFusionOffer> offer = sumFusionOffer(gradients, errorOutputs[0].value());
        if (offer == nullptr) return {};
        return {Launch{std::move(gradients), {errorOutputs[0].value()}, std::move(offer)}};
    }
    [[nodiscard]] Stream ownKernelsStream() const override { return streams.at(0); }
    [[nodiscard]] std::string ownKernelsLabel() const override { return "TensorFanout#" + std::to_string(getId()); }
    [[nodiscard]] std::vector<Layer *> layersReadingOwnOutput(LayerPass, const Tensor &output) const override {
        const std::optional<Layer *> &previous = previousLayers.at(0);
        return previous.has_value() && previous.value() != nullptr ? CustomLayer::layersReadingGradient(previous.value(), output) : std::vector<Layer *>{};
    }
    [[nodiscard]] bool ownBackwardMayRead(const Tensor &) const override { return true; }
    void setOwnKernelFusion(LayerPass pass, std::shared_ptr<const PlanFusion> fusion) override {
        if (pass == LayerPass::Backward) sumFusion = std::move(fusion);
    }
    [[nodiscard]] uint64_t ownKernelsGeneration() const override { return gradientsChanged; }  // the gradients it sums

    // Packed ragged rows of this fanout's tensor as its gradient-sending consumers read it: when every one of them
    // answers getPackedRowsLayoutsOfInput, backward sums only the active rows. Empty carriers: the whole tensor.
    [[nodiscard]] bool sumsActivePackedRowsOnly() const { return !packedRowsCarriers.empty(); }
    [[nodiscard]] uint64_t getPackedRowsElementsPerRow() const { return packedRowsElementsPerRow; }

   private:
    std::shared_ptr<const PlanFusion> sumFusion;
    uint64_t gradientsChanged = 0;
    std::optional<RowPartitionDescriptor> rowPartitionDescriptorForStamp;
    std::vector<Tensor> packedRowsCarriers;  // one per distinct structural carrier the consumers read
    uint64_t packedRowsCapacity = 0;
    uint64_t packedRowsElementsPerRow = 0;
    bool fusedCustomLossGradientRegisteredWithDrivingLayer = false;
    Tensor fusedCustomLossGradientPredictions;
    Loss* fusedCustomLossGradientOwner = nullptr;

   protected:
    // When a gradient flows through this fanout (an upstream error tensor and at least one downstream one), every
    // error tensor has the upstream one's dtype and element count, and that dtype is one launchSum adds: FP16, BF16,
    // FP8 E4M3, FP8 E5M2 or FP32. FP64 and integer tensors carry no gradient in Thor, so a gradient of one is a
    // compile-time error rather than a failure in the first backward pass.
    void requireSummableGradients() const {
        if (errorOutputs.empty() || !errorOutputs[0].has_value()) return;
        const uint32_t present = numPresentTensors(errorInputs);
        if (present == 0) return;
        const TensorDescriptor &upstream = errorOutputs[0].value().getDescriptor();
        if (!isSumDataType(upstream.getDataType())) {
            throw std::runtime_error("TensorFanout: a gradient of dtype " + upstream.getElementTypeName() +
                                     " flows through this fanout; gradients must be fp16, bf16, fp8_e4m3, fp8_e5m2 or fp32 "
                                     "(fp64 and integer tensors carry no gradient).");
        }
        if (present > kMaxSumSources) {
            throw std::runtime_error("TensorFanout: " + std::to_string(present) + " gradients to sum; at most " +
                                     std::to_string(kMaxSumSources) + " are supported.");
        }
        for (const std::optional<Tensor> &errorInput : errorInputs) {
            if (!errorInput.has_value()) continue;
            const TensorDescriptor &downstream = errorInput.value().getDescriptor();
            if (downstream.getDataType() != upstream.getDataType() ||
                downstream.getTotalNumElements() != upstream.getTotalNumElements()) {
                throw std::runtime_error("TensorFanout: a downstream gradient (" + downstream.getElementTypeName() + ", " +
                                         std::to_string(downstream.getTotalNumElements()) +
                                         " elements) does not match the gradient it is summed into (" +
                                         upstream.getElementTypeName() + ", " + std::to_string(upstream.getTotalNumElements()) +
                                         " elements).");
            }
        }
    }

    // The consumers' gradients define only the active rows of a packed ragged tensor (the inactive capacity is
    // undefined by contract, and operations that read past the active rows sanitize what they read), so the sum covers
    // the active rows and leaves the rest of the output as it is. The row geometry and the carriers come from the
    // consumers, never from metadata on this fanout's own tensor; one consumer that does not answer, or reads the
    // tensor densely, keeps the whole-tensor sum. Consumers answering with different geometry is a compile error.
    void resolvePackedRows() {
        packedRowsCarriers.clear();
        packedRowsCapacity = 0;
        packedRowsElementsPerRow = 0;
        if (errorOutputs.empty() || !errorOutputs[0].has_value() || numPresentTensors(errorInputs) == 0) return;
        THOR_THROW_IF_FALSE(featureInputs.size() == 1 && featureInputs[0].has_value());
        const Tensor &values = featureInputs[0].value();
        const uint64_t totalElements = values.getTotalNumElements();

        std::vector<Tensor> carriers;
        std::unordered_set<uint64_t> carrierIds;
        std::unordered_set<Layer *> asked;
        uint64_t capacity = 0;
        uint64_t elementsPerRow = 0;
        for (uint32_t i = 0; i < errorInputs.size(); ++i) {
            if (!errorInputs[i].has_value()) continue;
            THOR_THROW_IF_FALSE(i < nextLayers.size() && nextLayers[i].has_value());
            Layer *consumer = nextLayers[i].value();
            if (!asked.insert(consumer).second) continue;
            const std::vector<PackedRowsLayout> layouts = consumer->getPackedRowsLayoutsOfInput(values);
            if (layouts.empty()) return;
            for (const PackedRowsLayout &layout : layouts) {
                THOR_THROW_IF_FALSE(layout.rowPartitionCarrier.isInitialized());
                if (layout.capacityRows == 0 || layout.elementsPerRow == 0 ||
                    layout.capacityRows > totalElements / layout.elementsPerRow ||
                    layout.capacityRows * layout.elementsPerRow != totalElements ||
                    (capacity != 0 && (layout.capacityRows != capacity || layout.elementsPerRow != elementsPerRow))) {
                    throw std::runtime_error("TensorFanout: the consumers of a " + std::to_string(totalElements) +
                                             "-element tensor read it as packed ragged values of different shapes (" +
                                             std::to_string(layout.capacityRows) + " rows of " +
                                             std::to_string(layout.elementsPerRow) + " elements against " +
                                             std::to_string(capacity) + " of " + std::to_string(elementsPerRow) + ").");
                }
                capacity = layout.capacityRows;
                elementsPerRow = layout.elementsPerRow;
                if (carrierIds.insert(layout.rowPartitionCarrier.getTensorId()).second)
                    carriers.push_back(layout.rowPartitionCarrier);
            }
        }
        packedRowsCarriers = std::move(carriers);
        packedRowsCapacity = capacity;
        packedRowsElementsPerRow = elementsPerRow;
    }

    // Elements this backward sums: the active rows published for this batch on the consumers' carriers. Read at
    // backward, when every consumer that sent a gradient has run forward, so its carrier holds this batch's extent
    // (a managed partition carrier is forwarded after the network's ordinary inputs, possibly after this fanout's own
    // forward). A carrier with no publication (an implementation fixture without a network) keeps the whole sum.
    [[nodiscard]] uint64_t elementsToSum() const {
        const uint64_t totalElements = errorOutputs[0].value().getDescriptor().getTotalNumElements();
        if (packedRowsCarriers.empty()) return totalElements;
        std::optional<uint64_t> activeRows;
        for (const Tensor &carrier : packedRowsCarriers) {
            const std::optional<uint64_t> published = RowPartitionRuntime::getPublishedHostActiveValueCountIfAvailable(carrier);
            if (!published.has_value()) return totalElements;
            if (published.value() > packedRowsCapacity) {
                throw std::runtime_error("TensorFanout: " + std::to_string(published.value()) +
                                         " active packed rows published against a capacity of " +
                                         std::to_string(packedRowsCapacity) + ".");
            }
            if (activeRows.has_value() && activeRows.value() != published.value()) {
                throw std::runtime_error("TensorFanout: consumers of one packed ragged tensor read " +
                                         std::to_string(activeRows.value()) + " and " +
                                         std::to_string(published.value()) + " active rows in the same batch.");
            }
            activeRows = published;
        }
        return activeRows.value() * packedRowsElementsPerRow;
    }

    void sumErrorInputsByDType() {
        THOR_THROW_IF_FALSE(errorOutputs.size() == 1);
        THOR_THROW_IF_FALSE(errorOutputs[0].has_value());

        Tensor &errorOutput = errorOutputs[0].value();
        std::array<const void *, kMaxSumSources> sources{};
        uint32_t count = 0;
        for (const std::optional<Tensor> &errorInput : errorInputs) {
            if (!errorInput.has_value()) continue;
            THOR_THROW_IF_FALSE(count < kMaxSumSources);
            sources[count++] = errorInput.value().getMemPtr();
        }
        THOR_THROW_IF_FALSE(count > 0);
        launchSum(errorOutput.getDescriptor().getDataType(), errorOutput.getMemPtr(), sources.data(), count, elementsToSum(),
                  streams[0]);
    }

    Event inputReadyEvent;
    std::vector<Event> backwardInputReadyEvents;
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

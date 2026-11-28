#pragma once

#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Implementation/Layers/Layer.h"
#include "DeepLearning/Implementation/Layers/TrainingDropoutControllable.h"
#include "DeepLearning/Implementation/Layers/NeuralNetwork/DropOutKernel.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "Utilities/TensorOperations/Ragged/RaggedPartitionRequirement.h"

namespace ThorImplementation {

inline constexpr RaggedPartitionRequirement kRaggedDropOutPartitionRequirement =
    RaggedPartitionRequirement::HOST_EXTENT;

/**
 * Performs DropOut, and corresponding scaling, during training.
 * Inference aliases the input tensor as the output tensor for both dense and ragged
 * execution. A zero-rate training layer is likewise a true identity. Row-partition
 * state lives on the offsets-owned RowPartitionRuntime, so aliasing packed values does
 * not require DropOut to copy or mutate ragged metadata. Native ragged kernels execute
 * only the logical active prefix. Storage beyond offsets[B] is undefined and is never
 * canonicalized merely because DropOut produced it.
 *
 * When instantiating a trained network for inference only, this layer should be skipped
 * (not instantiated as part of the network), to save memory and memory bandwidth.
 *
 * However, when it will be used in a network that is being trained, it will need to
 * support both training and inference modes
 */

class DropOut : public Layer, public TrainingDropoutControllable {
   public:
    struct RaggedConfiguration {
        uint64_t fullCapacityRows;
        uint64_t elementsPerValue;
    };

    ~DropOut() override {}

    void setTrainingMode(bool training) { this->training = training; }

    void setTrainingDropoutEnabled(bool enabled) override { trainingDropoutEnabled = enabled; }
    [[nodiscard]] bool isTrainingDropoutEnabled() const override { return trainingDropoutEnabled; }

    void forward(std::optional<Tensor> arrivingInput, bool validationPass, uint32_t batchSize = 0) override {
        if (!raggedConfiguration.has_value()) {
            forwardValues(arrivingInput, validationPass, batchSize);
            return;
        }

        THOR_THROW_IF_FALSE(arrivingInput.has_value());
        THOR_THROW_IF_FALSE(featureInput.has_value());
        THOR_THROW_IF_FALSE(rowPartitionInput.has_value());
        const bool valuesArrival = arrivingInput.value() == featureInput.value();
        const bool partitionArrival = arrivingInput.value() == rowPartitionInput.value();
        THOR_THROW_IF_FALSE(valuesArrival || partitionArrival);

        // Inference-only and zero-rate DropOut are physical identities. Preserve the
        // zero-copy path for ragged values too: the structural offsets edge remains
        // connected in the graph, but identity execution neither waits for it nor
        // queries RowPartitionRuntime because no packed rows are read or written.
        if (!training || probabilityOfDroppingOut == 0.0f) {
            // HOST_EXTENT routing may intentionally bind the structural port to
            // the same physical values carrier.  In that case one arrival is
            // simultaneously the values and partition arrival and must execute
            // the identity path rather than being mistaken for partition-only.
            if (partitionArrival && !valuesArrival) return;
            forwardValues(featureInput, validationPass, batchSize);
            return;
        }

        if (!pendingRaggedValidationPass.has_value()) {
            pendingRaggedValidationPass = validationPass;
            pendingRaggedBatchSize = batchSize;
        } else {
            THOR_THROW_IF_FALSE(pendingRaggedValidationPass.value() == validationPass);
            THOR_THROW_IF_FALSE(pendingRaggedBatchSize.value() == batchSize);
        }

        if (valuesArrival) raggedValuesArrived = true;
        if (partitionArrival) raggedPartitionArrived = true;
        if (!raggedValuesArrived || !raggedPartitionArrived) return;

        const bool resolvedValidationPass = pendingRaggedValidationPass.value();
        const uint32_t resolvedBatchSize = pendingRaggedBatchSize.value();
        raggedValuesArrived = false;
        raggedPartitionArrived = false;
        pendingRaggedValidationPass.reset();
        pendingRaggedBatchSize.reset();
        forwardValues(featureInput, resolvedValidationPass, resolvedBatchSize);
    }

    DropOut(float probabilityOfDroppingOut,
            bool training,
            bool trainingDropoutEnabled = true,
            std::optional<RaggedConfiguration> raggedConfiguration = std::nullopt)
        : raggedConfiguration(raggedConfiguration) {
        THOR_THROW_IF_FALSE(probabilityOfDroppingOut >= 0.0f);
        THOR_THROW_IF_FALSE(probabilityOfDroppingOut <= 1.0f);
        if (this->raggedConfiguration.has_value()) {
            THOR_THROW_IF_FALSE(this->raggedConfiguration->fullCapacityRows > 0);
            THOR_THROW_IF_FALSE(this->raggedConfiguration->elementsPerValue > 0);
        }
        this->probabilityOfDroppingOut = probabilityOfDroppingOut;
        this->training = training;
        this->trainingDropoutEnabled = trainingDropoutEnabled;
        std::random_device rd;
        randomSeed = Tensor::Tensor::getThreadIdHash64(rd());
    }

    std::optional<Tensor> connectToPreviousLayer(
        Layer *previousLayer, std::optional<Tensor> connectedInput, Stream connectedStream, bool backPropagateError, int connectionType = 0) override {
        if (!raggedConfiguration.has_value()) {
            THOR_THROW_IF_FALSE(connectionType == 0);
            return Layer::connectToPreviousLayer(previousLayer, connectedInput, connectedStream, backPropagateError, connectionType);
        }

        if (connectionType == 0) {
            std::optional<Tensor> result =
                Layer::connectToPreviousLayer(previousLayer, connectedInput, connectedStream, backPropagateError, connectionType);
            if (rowPartitionInput.has_value()) {
                THOR_THROW_IF_FALSE(featureInput.has_value());
                THOR_THROW_IF_FALSE(featureInput->getPlacement() == rowPartitionInput->getPlacement());
            }
            return result;
        }
        if (connectionType != 1) {
            throw std::runtime_error("Ragged DropOut received an unknown physical input port.");
        }
        THOR_THROW_IF_FALSE(!compiled);
        THOR_THROW_IF_FALSE(connectedInput.has_value());
        THOR_THROW_IF_FALSE(!rowPartitionInput.has_value());
        rowPartitionInput = connectedInput.value();
        if (featureInput.has_value()) {
            THOR_THROW_IF_FALSE(featureInput->getPlacement() == rowPartitionInput->getPlacement());
        }
        // The partition is a forward-only structural dependency. Gradients flow
        // exclusively through packed values, never through offsets.
        return std::nullopt;
    }

    std::optional<Tensor> createFeatureOutputTensor() override {
        THOR_THROW_IF_FALSE(featureInput.has_value());
        if (!training || probabilityOfDroppingOut == 0.0f) {
            // Preserve a distinct logical API tensor while aliasing the physical
            // feature storage.  Downstream layers therefore receive the input
            // directly and no dense output allocation or copy is required.
            return featureInput.value();
        }
        return Layer::createFeatureOutputTensor();
    }

    void connectToNextLayer(Layer *nextLayer, int driverConnectionType = 0, int loaderConnectionType = 0) override {
        Layer::connectToNextLayer(nextLayer, driverConnectionType, loaderConnectionType);
        if (!training || probabilityOfDroppingOut == 0.0f)
            fuseBackwardIdentityAlias();
    }

    void seed(uint64_t seed) {
        THOR_THROW_IF_FALSE(!compiled);
        this->randomSeed = seed;
    }
    [[nodiscard]] uint64_t getSeed() const { return randomSeed; }

    static bool nativeKernelSupportsDataType(DataType dataType) {
        return dataType == DataType::FP16 || dataType == DataType::FP32 || dataType == DataType::FP64 ||
               dataType == DataType::BF16;
    }
    // Thor's native Philox dropout is the canonical implementation for every
    // supported storage dtype.  Keeping one backend avoids dtype-dependent RNG,
    // reserve-space, and performance semantics.
    static bool usesNativeKernel(DataType dataType) { return nativeKernelSupportsDataType(dataType); }
    [[nodiscard]] bool isRagged() const { return raggedConfiguration.has_value(); }

    std::vector<PackedRowsLayout> getPackedRowsLayoutsOfInput(const Tensor &input) const override {
        if (!raggedConfiguration.has_value() || !featureInput.has_value() || featureInput.value() != input ||
            !rowPartitionInput.has_value())
            return {};
        return {PackedRowsLayout{rowPartitionInput.value(), raggedConfiguration->fullCapacityRows,
                                 raggedConfiguration->elementsPerValue}};
    }

    // Counter-based Philox allows backward to regenerate the forward mask from
    // (seed, sequence), so native dropout requires no per-element reserve space.
    static size_t getNativeReserveSpaceSizeInBytes(const std::vector<unsigned long> &) { return 0; }

    // Retained as a compatibility helper for callers that used the old cuDNN-backed
    // reserve-space query. Every supported dtype now uses the same stateless native path.
    static size_t getReservedSpaceSizeInBytes(std::vector<unsigned long> featureInputDimensions, DataType dataType) {
        THOR_THROW_IF_FALSE(nativeKernelSupportsDataType(dataType));
        return getNativeReserveSpaceSizeInBytes(featureInputDimensions);
    }

    void compileImpl() override {
        Layer::compileImpl();

        // A DropOut instance supports one active training forward/backward pair
        // at a time because backward regenerates the exact forward mask from the
        // saved Philox sequence number.
        THOR_THROW_IF_FALSE(featureInput.has_value());

        const DataType dataType = featureInput.value().getDescriptor().getDataType();
        THOR_THROW_IF_FALSE(nativeKernelSupportsDataType(dataType));
        if (raggedConfiguration.has_value()) {
            THOR_THROW_IF_FALSE(rowPartitionInput.has_value());
            validateRaggedTensorShape(featureInput.value());
        }
        // No random-state or keep-mask allocation: Philox is counter based and
        // backward regenerates the exact forward mask from the saved sequence.
    }

    void cleanup() override {
        nativeForwardSequenceForBackward.reset();
        raggedActiveValueCountForBackward.reset();
        lastForwardAppliedDropoutForLogicalWorkAccounting = false;
        lastBackwardAppliedDropoutForLogicalWorkAccounting = false;
        Layer::cleanup();
    }

    void infer(std::optional<Tensor> inputTensor, std::optional<Tensor> outputTensor, Stream stream) override {
        THOR_THROW_IF_FALSE(inputTensor.has_value());
        THOR_THROW_IF_FALSE(outputTensor.has_value());

        if (raggedConfiguration.has_value()) {
            validateRaggedTensorShape(inputTensor.value());
            if (outputTensor.value() == inputTensor.value()) {
                THOR_THROW_IF_FALSE(!applyDropoutThisForward);
                return;
            }
            const uint64_t activeRows = requireRaggedActiveValueCount();
            const uint64_t activeElements = activeRows * raggedConfiguration->elementsPerValue;
            raggedActiveValueCountForBackward = activeRows;

            if (outputTensor.value() != inputTensor.value()) {
                if (applyDropoutThisForward) {
                    const uint64_t forwardSequence = nativeForwardSequence++;
                    nativeForwardSequenceForBackward = forwardSequence;
                    if (activeElements > 0) {
                        THOR_THROW_IF_FALSE(inputTensor.value().getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU);
                        ScopedGpu scopedGpu(inputTensor.value().getPlacement().getDeviceNum());
                        launchDropOutForward(inputTensor.value().getMemPtr(),
                                             outputTensor.value().getMemPtr(),
                                             inputTensor.value().getDescriptor().getDataType(),
                                             activeElements,
                                             probabilityOfDroppingOut,
                                             randomSeed,
                                             forwardSequence,
                                             stream);
                    }
                } else {
                    copyActivePrefix(inputTensor.value(), outputTensor.value(), activeElements, stream);
                }
            }
            return;
        }

        if (applyDropoutThisForward) {
            THOR_THROW_IF_FALSE(inputTensor.value().getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU);
            ScopedGpu scopedGpu(inputTensor.value().getPlacement().getDeviceNum());

            const DataType dataType = inputTensor.value().getDescriptor().getDataType();
            THOR_THROW_IF_FALSE(nativeKernelSupportsDataType(dataType));
            const uint64_t forwardSequence = nativeForwardSequence++;
            nativeForwardSequenceForBackward = forwardSequence;
            launchDropOutForward(inputTensor.value().getMemPtr(),
                                 outputTensor.value().getMemPtr(),
                                 dataType,
                                 inputTensor.value().getTotalNumElements(),
                                 probabilityOfDroppingOut,
                                 randomSeed,
                                 forwardSequence,
                                 stream);
        } else if (outputTensor.value() != inputTensor.value()) {
            outputTensor.value().copyFromAsync(inputTensor.value(), stream);
        }
    }

    void backProp(std::optional<Tensor> dataIn, std::optional<Tensor> errorIn, std::optional<Tensor> errorOut, Stream stream) override {
        if (!errorOut.has_value()) {
            applyDropoutForBackward = false;
            lastBackwardAppliedDropoutForLogicalWorkAccounting = false;
            nativeForwardSequenceForBackward.reset();
            raggedActiveValueCountForBackward.reset();
            return;
        }
        THOR_THROW_IF_FALSE(errorIn.has_value());
        THOR_THROW_IF_FALSE(training);

        const bool applyDropout = applyDropoutForBackward;
        applyDropoutForBackward = false;
        lastBackwardAppliedDropoutForLogicalWorkAccounting = applyDropout;

        if (raggedConfiguration.has_value()) {
            if (probabilityOfDroppingOut == 0.0f) {
                THOR_THROW_IF_FALSE(errorOut.value() == errorIn.value());
                raggedActiveValueCountForBackward.reset();
                nativeForwardSequenceForBackward.reset();
                return;
            }
            if (!raggedActiveValueCountForBackward.has_value())
                throw std::runtime_error("Ragged DropOut backward requires a preceding training forward pass.");
            const uint64_t activeRows = raggedActiveValueCountForBackward.value();
            raggedActiveValueCountForBackward.reset();
            THOR_THROW_IF_FALSE(activeRows <= raggedConfiguration->fullCapacityRows);
            const uint64_t activeElements = activeRows * raggedConfiguration->elementsPerValue;

            if (applyDropout) {
                if (activeElements > 0) {
                    THOR_THROW_IF_FALSE(errorIn.value().getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU);
                    ScopedGpu scopedGpu(errorIn.value().getPlacement().getDeviceNum());
                    if (!nativeForwardSequenceForBackward.has_value())
                        throw std::runtime_error("Ragged DropOut backward is missing its forward Philox sequence.");
                    launchDropOutBackward(errorIn.value().getMemPtr(),
                                          errorOut.value().getMemPtr(),
                                          errorIn.value().getDescriptor().getDataType(),
                                          activeElements,
                                          probabilityOfDroppingOut,
                                          randomSeed,
                                          nativeForwardSequenceForBackward.value(),
                                          stream);
                }
                nativeForwardSequenceForBackward.reset();
            } else {
                nativeForwardSequenceForBackward.reset();
                if (errorOut.value() != errorIn.value())
                    copyActivePrefix(errorIn.value(), errorOut.value(), activeElements, stream);
            }
            return;
        }

        if (probabilityOfDroppingOut == 0.0f) {
            THOR_THROW_IF_FALSE(errorOut.value() == errorIn.value());
            nativeForwardSequenceForBackward.reset();
            return;
        }

        if (!applyDropout) {
            nativeForwardSequenceForBackward.reset();
            if (errorOut.value() != errorIn.value()) {
                errorOut.value().copyFromAsync(errorIn.value(), stream);
            }
            return;
        }

        THOR_THROW_IF_FALSE(errorIn.value().getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU);
        ScopedGpu scopedGpu(errorIn.value().getPlacement().getDeviceNum());

        const DataType dataType = errorIn.value().getDescriptor().getDataType();
        THOR_THROW_IF_FALSE(nativeKernelSupportsDataType(dataType));
        if (!nativeForwardSequenceForBackward.has_value())
            throw std::runtime_error("DropOut backward is missing its forward Philox sequence.");
        launchDropOutBackward(errorIn.value().getMemPtr(),
                              errorOut.value().getMemPtr(),
                              dataType,
                              errorIn.value().getTotalNumElements(),
                              probabilityOfDroppingOut,
                              randomSeed,
                              nativeForwardSequenceForBackward.value(),
                              stream);
        nativeForwardSequenceForBackward.reset();
    }

    bool isTrainingMode() { return training; }

    uint64_t logicalByteCountForward(uint64_t validExampleCount) override {
        if (!lastForwardAppliedDropoutForLogicalWorkAccounting) return 0;
        if (raggedConfiguration.has_value()) {
            return raggedLogicalByteCount(featureInput, featureOutput, validExampleCount);
        }
        return Layer::logicalByteCountForward(validExampleCount);
    }

    uint64_t logicalByteCountBackward(uint64_t validExampleCount) override {
        if (!lastBackwardAppliedDropoutForLogicalWorkAccounting) return 0;
        if (raggedConfiguration.has_value()) {
            return raggedLogicalByteCount(errorInput, errorOutput, validExampleCount);
        }
        return Layer::logicalByteCountBackward(validExampleCount);
    }

    float getDropOutRate() const { return probabilityOfDroppingOut; }

   private:
    [[nodiscard]] uint64_t raggedLogicalByteCount(const std::optional<Tensor>& input,
                                                   const std::optional<Tensor>& output,
                                                   uint64_t validExampleCount) const noexcept {
        try {
            if (!raggedConfiguration.has_value() || !rowPartitionInput.has_value() ||
                !input.has_value() || !output.has_value()) return 0;

            std::optional<uint64_t> activeValues;
            if (validExampleCount == 0) {
                activeValues = RowPartitionRuntime::getPublishedHostActiveValueCountIfAvailable(rowPartitionInput.value());
            } else {
                activeValues = RowPartitionRuntime::getPublishedHostOffsetIfAvailable(rowPartitionInput.value(), validExampleCount);
            }
            if (!activeValues.has_value() || *activeValues > raggedConfiguration->fullCapacityRows) return 0;

            const auto tensorBytesForActiveValues = [&](const Tensor& tensor) -> std::optional<uint64_t> {
                const uint64_t totalElements = tensor.getTotalNumElements();
                if (raggedConfiguration->fullCapacityRows == 0 || raggedConfiguration->elementsPerValue == 0) return std::nullopt;
                if (raggedConfiguration->fullCapacityRows > std::numeric_limits<uint64_t>::max() /
                        raggedConfiguration->elementsPerValue) return std::nullopt;
                const uint64_t capacityElements =
                    raggedConfiguration->fullCapacityRows * raggedConfiguration->elementsPerValue;
                if (totalElements != capacityElements) return std::nullopt;
                const uint64_t totalBytes = tensor.getArraySizeInBytes();
                if (totalBytes % capacityElements != 0) return std::nullopt;
                const uint64_t bytesPerElement = totalBytes / capacityElements;
                if (*activeValues > std::numeric_limits<uint64_t>::max() / raggedConfiguration->elementsPerValue) return std::nullopt;
                const uint64_t activeElements = *activeValues * raggedConfiguration->elementsPerValue;
                if (bytesPerElement != 0 && activeElements > std::numeric_limits<uint64_t>::max() / bytesPerElement) return std::nullopt;
                return activeElements * bytesPerElement;
            };

            const std::optional<uint64_t> inputBytes = tensorBytesForActiveValues(input.value());
            const std::optional<uint64_t> outputBytes = tensorBytesForActiveValues(output.value());
            if (!inputBytes.has_value() || !outputBytes.has_value() ||
                *outputBytes > std::numeric_limits<uint64_t>::max() - *inputBytes) return 0;
            // In-place dropout still logically reads and writes the active value.
            return *inputBytes + *outputBytes;
        } catch (...) {
            return 0;
        }
    }

    void validateRaggedTensorShape(const Tensor& tensor) const {
        THOR_THROW_IF_FALSE(raggedConfiguration.has_value());
        const uint64_t totalElements = tensor.getTotalNumElements();
        THOR_THROW_IF_FALSE(totalElements % raggedConfiguration->fullCapacityRows == 0);
        THOR_THROW_IF_FALSE(totalElements / raggedConfiguration->fullCapacityRows == raggedConfiguration->elementsPerValue);
    }

    [[nodiscard]] uint64_t requireRaggedActiveValueCount() const {
        THOR_THROW_IF_FALSE(raggedConfiguration.has_value());
        if (!rowPartitionInput.has_value())
            throw std::runtime_error("Ragged DropOut row-partition host carrier is not connected.");
        RowPartitionRuntime rowPartition = RowPartitionRuntime::fromHostStateCarrier(
            rowPartitionInput.value(), raggedConfiguration->fullCapacityRows);
        const uint64_t activeRows = rowPartition.requireHostActiveValueCount();
        if (activeRows > raggedConfiguration->fullCapacityRows)
            throw std::runtime_error("Ragged DropOut active row count exceeds packed capacity.");
        return activeRows;
    }

    void prepareFeatureOutputForDownstream() override {
        if (!raggedConfiguration.has_value() || !featureOutput.has_value() || !rowPartitionInput.has_value())
            return;
        if (featureOutput.value() == rowPartitionInput.value())
            return;
        RowPartitionRuntime::propagateHostState(rowPartitionInput.value(), featureOutput.value());
    }

    void forwardValues(std::optional<Tensor> valuesInput, bool validationPass, uint32_t batchSize) {
        // Dropout is active only for gradient-training passes. Validation and
        // inference must observe the deterministic, unmasked network. Capture
        // the exact decision for the matching backward pass so a later control
        // change cannot pair an identity forward with a masked backward.
        const bool previousApplyDropout = applyDropoutThisForward;
        const bool applyDropout =
            training && trainingDropoutEnabled && !validationPass && probabilityOfDroppingOut > 0.0f;
        applyDropoutThisForward = applyDropout;
        try {
            Layer::forward(valuesInput, validationPass, batchSize);
        } catch (...) {
            applyDropoutThisForward = previousApplyDropout;
            throw;
        }
        lastForwardAppliedDropoutForLogicalWorkAccounting = applyDropout;
        if (training && !validationPass) {
            applyDropoutForBackward = applyDropout;
        }
        applyDropoutThisForward = previousApplyDropout;
    }

    static void copyActivePrefix(const Tensor& source, Tensor destination, uint64_t activeElements, Stream stream) {
        if (activeElements == 0 || source == destination) return;
        destination.copyElementsFromAsync(source, activeElements, stream);
    }

    void fuseBackwardIdentityAlias() {
        if (!errorInput.has_value() || !errorOutput.has_value())
            return;
        if (previousLayer.has_value())
            previousLayer.value()->replaceErrorInput(errorOutput, errorInput);
        errorOutput = errorInput;
    }

    float probabilityOfDroppingOut;
    bool training;
    bool trainingDropoutEnabled = true;
    bool applyDropoutThisForward = false;
    bool applyDropoutForBackward = false;
    bool lastForwardAppliedDropoutForLogicalWorkAccounting = false;
    bool lastBackwardAppliedDropoutForLogicalWorkAccounting = false;

    uint64_t randomSeed = 0;
    uint64_t nativeForwardSequence = 0;
    std::optional<uint64_t> nativeForwardSequenceForBackward;
    std::optional<RaggedConfiguration> raggedConfiguration;
    std::optional<uint64_t> raggedActiveValueCountForBackward;
    std::optional<Tensor> rowPartitionInput;
    bool raggedValuesArrived = false;
    bool raggedPartitionArrived = false;
    std::optional<bool> pendingRaggedValidationPass;
    std::optional<uint32_t> pendingRaggedBatchSize;

};

}  // namespace ThorImplementation

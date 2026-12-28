#pragma once

#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/Layer.h"
#include "DeepLearning/Implementation/Layers/OwnKernels.h"
#include "DeepLearning/Implementation/Layers/TrainingDropoutControllable.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusableKernels.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/PlanFusion.h"
#include "Utilities/TensorOperations/Scalar/SetScalar.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "Utilities/TensorOperations/Ragged/RaggedPartitionRequirement.h"

namespace ThorImplementation {

inline constexpr RaggedPartitionRequirement kRaggedDropOutPartitionRequirement =
    RaggedPartitionRequirement::HOST_EXTENT;

/**
 * Performs DropOut, and corresponding scaling, during training: Expression::dropout (DropOutMask.h), the mask every
 * Thor dropout user shares, run as a stamped JIT stage. Backward is the same stage on the error, with the forward's
 * sequence, so it regenerates the forward's mask.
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
 *
 * Fusing (OwnKernels.h): dense dropout is offered in each pass, to be one kernel with what makes its input and what reads its
 * output. The mask is a function of the element's index, so it is the same there. In validation, and where training dropout is
 * off, the kernel offered is the copy that the layer then is.
 */

class DropOut : public Layer, public TrainingDropoutControllable, public OwnKernels {
   public:
    struct RaggedConfiguration {
        uint64_t fullCapacityRows;
        uint64_t elementsPerValue;
    };

    ~DropOut() override {}

    void setTrainingMode(bool training) { this->training = training; }

    void setTrainingDropoutEnabled(bool enabled) override {
        if (trainingDropoutEnabled != enabled) ++changes;  // another kernel is fused
        trainingDropoutEnabled = enabled;
    }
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
        if (isIdentity()) {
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
        if (isIdentity()) {
            // Preserve a distinct logical API tensor while aliasing the physical
            // feature storage.  Downstream layers therefore receive the input
            // directly and no dense output allocation or copy is required.
            return featureInput.value();
        }
        return Layer::createFeatureOutputTensor();
    }

    void connectToNextLayer(Layer *nextLayer, int driverConnectionType = 0, int loaderConnectionType = 0) override {
        Layer::connectToNextLayer(nextLayer, driverConnectionType, loaderConnectionType);
        if (isIdentity())
            fuseBackwardIdentityAlias();
    }

    // An identity's output is its input's tensor.
    [[nodiscard]] bool handsFeatureInputOn() const override { return isIdentity(); }

    void replaceErrorInput(std::optional<Tensor> oldErrorInput, std::optional<Tensor> newErrorInput) override {
        Layer::replaceErrorInput(oldErrorInput, newErrorInput);
        ++changes;
    }

    void seed(uint64_t seed) {
        THOR_THROW_IF_FALSE(!compiled);
        this->randomSeed = seed;
    }
    [[nodiscard]] uint64_t getSeed() const { return randomSeed; }

    // The storage dtypes Expression::dropout takes (fused pointwise stages have no FP64).
    static bool supportsDataType(DataType dataType) {
        return dataType == DataType::FP16 || dataType == DataType::FP32 || dataType == DataType::BF16;
    }
    [[nodiscard]] bool isRagged() const { return raggedConfiguration.has_value(); }

    std::vector<PackedRowsLayout> getPackedRowsLayoutsOfInput(const Tensor &input) const override {
        if (!raggedConfiguration.has_value() || !featureInput.has_value() || featureInput.value() != input ||
            !rowPartitionInput.has_value())
            return {};
        return {PackedRowsLayout{rowPartitionInput.value(), raggedConfiguration->fullCapacityRows,
                                 raggedConfiguration->elementsPerValue}};
    }

    void compileImpl() override {
        Layer::compileImpl();

        // A DropOut instance supports one active training forward/backward pair
        // at a time because backward regenerates the exact forward mask from the
        // saved Philox sequence number.
        THOR_THROW_IF_FALSE(featureInput.has_value());

        const DataType dataType = featureInput.value().getDescriptor().getDataType();
        THOR_THROW_IF_FALSE(supportsDataType(dataType));
        if (raggedConfiguration.has_value()) {
            THOR_THROW_IF_FALSE(rowPartitionInput.has_value());
            validateRaggedTensorShape(featureInput.value());
        }
        // No random-state or keep-mask allocation: Philox is counter based and
        // backward regenerates the exact forward mask from the saved sequence.
        if (!isIdentity()) {
            stampDropOutPlans(dataType);
        }
        // Nothing is fused until NetworkKernelFusion says so.
        fusions.clear();
        ++changes;
    }

    void cleanup() override {
        fusions.clear();
        forwardPlan.reset();
        backwardPlan.reset();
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
                        THOR_THROW_IF_FALSE(inputTensor.value() == featureInput.value() && outputTensor.value() == featureOutput.value());
                        runRaggedDropOutPlan(forwardPlan, forwardActiveCount, forwardSequence, activeRows, stream);
                    }
                } else {
                    copyActivePrefix(inputTensor.value(), outputTensor.value(), activeElements, stream);
                }
            }
            return;
        }

        if (launchFused(validationForward ? LayerPass::Evaluation : LayerPass::Training, applyDropoutThisForward, stream)) return;

        if (applyDropoutThisForward) {
            THOR_THROW_IF_FALSE(inputTensor.value() == featureInput.value() && outputTensor.value() == featureOutput.value());
            advanceSequence(stream);
            if (forwardPlan == nullptr) throw std::runtime_error("DropOut has no stamped dropout plan for its forward.");
            forwardPlan->runOn(stream);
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
                    if (!nativeForwardSequenceForBackward.has_value())
                        throw std::runtime_error("Ragged DropOut backward is missing its forward Philox sequence.");
                    THOR_THROW_IF_FALSE(errorIn.value() == errorInput.value() && errorOut.value() == errorOutput.value());
                    runRaggedDropOutPlan(backwardPlan, backwardActiveCount, nativeForwardSequenceForBackward.value(),
                                   activeRows, stream);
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

        if (launchFused(LayerPass::Backward, applyDropout, stream)) {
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

        if (!nativeForwardSequenceForBackward.has_value())
            throw std::runtime_error("DropOut backward is missing its forward Philox sequence.");
        THOR_THROW_IF_FALSE(errorIn.value() == errorInput.value() && errorOut.value() == errorOutput.value());
        // (The forward wrote the sequence.)
        if (backwardPlan == nullptr) throw std::runtime_error("DropOut has no stamped dropout plan for its backward.");
        backwardPlan->runOn(stream);
        nativeForwardSequenceForBackward.reset();
    }

    // Fusing kernels across layers (OwnKernels.h): the one launch of a pass.
    [[nodiscard]] std::vector<Launch> ownLaunchesIn(LayerPass pass) override {
        if (isIdentity() || raggedConfiguration.has_value() || !isCompiled()) return {};
        const std::optional<Tensor>& from = pass == LayerPass::Backward ? errorInput : featureInput;
        const std::optional<Tensor>& to = pass == LayerPass::Backward ? errorOutput : featureOutput;
        if (!from.has_value() || !to.has_value()) return {};
        std::vector<Launch> launches(1);
        launches[0].reads = {from.value()};
        launches[0].writes = {to.value()};
        if (!from->isDenseContiguous() || !to->isDenseContiguous()) return launches;
        const bool drops = pass != LayerPass::Evaluation && trainingDropoutEnabled;
        auto offer = std::make_shared<StageFusionOffer>();
        offer->inputs = launches[0].reads;
        offer->outputs = launches[0].writes;
        if (drops) {
            offer->numbers = {{1, scalars.buffer, 0}};
            if (pass == LayerPass::Training) offer->before = [this](Stream& on) { advanceSequence(on); };
        }
        offer->own_kernel = [drops, elements = from->getTotalNumElements(), probability = probabilityOfDroppingOut](
                                const std::vector<StageFusionTensor>& reads, const std::vector<StageFusionTensor>& writes) {
            const StageFusionTensor &x = reads.at(0), &y = writes.at(0);
            return StageFusion{{drops ? fusableDropOut(x.tensor, y.tensor, x.dtype, elements, reads.at(1).tensor, probability)
                                      : fusableCopy(x.tensor, y.tensor, x.dtype, elements)},
                               {}};
        };
        launches[0].offer = std::move(offer);
        return launches;
    }
    [[nodiscard]] Stream ownKernelsStream() const override { return stream; }
    [[nodiscard]] std::string ownKernelsLabel() const override { return "DropOut#" + std::to_string(getId()); }
    [[nodiscard]] std::vector<Layer*> layersReadingOwnOutput(LayerPass pass, const Tensor& output) const override {
        const std::optional<Layer*>& next = pass == LayerPass::Backward ? previousLayer : nextLayer;
        if (!next.has_value() || next.value() == nullptr) return {};
        return pass == LayerPass::Backward ? CustomLayer::layersReadingGradient(next.value(), output) : CustomLayer::layersReadingFeature(next.value());
    }
    [[nodiscard]] bool ownBackwardMayRead(const Tensor&) const override { return false; }
    void setOwnKernelFusion(LayerPass pass, std::shared_ptr<const PlanFusion> fusion) override {
        fusions.erase(pass);
        if (fusion != nullptr) fusions.emplace(pass, Fused{std::move(fusion), pass != LayerPass::Evaluation && trainingDropoutEnabled});
    }
    [[nodiscard]] uint64_t ownKernelsGeneration() const override { return changes; }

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
    // The layer's output is its input's tensor.
    [[nodiscard]] bool isIdentity() const { return !training || probabilityOfDroppingOut == 0.0f; }

    // Where the pass's kernel is in a fused one: launches that, where it is to run here, and returns true. drops: whether the
    // pass drops, which it was fused for (setTrainingDropoutEnabled has the network fused again before its next forward).
    bool launchFused(LayerPass pass, bool drops, Stream& on) {
        const auto fused = fusions.find(pass);
        if (fused == fusions.end() || fused->second.fusion->stages.at(0) == PlanFusion::Launches::AsStamped) return false;
        THOR_THROW_IF_FALSE(fused->second.drops == drops);
        if (const auto group = fused->second.fusion->launched_at.find(0); group != fused->second.fusion->launched_at.end()) group->second->run(on);
        return true;
    }

    // The INT64 device buffer [seed, sequence]. A forward that drops writes the sequence before its run; its backward reads
    // the same one.
    struct DropOutScalars {
        Tensor buffer;
        [[nodiscard]] int64_t* seed() { return buffer.getMemPtr<int64_t>(); }
        [[nodiscard]] int64_t* sequence() { return buffer.getMemPtr<int64_t>() + 1; }
        [[nodiscard]] std::unordered_map<std::string, TensorScalarBinding> bindings() const {
            return {{"seed", TensorScalarBinding{buffer, 0, DataType::INT64}},
                    {"sequence", TensorScalarBinding{buffer, sizeof(int64_t), DataType::INT64}}};
        }
    };

    // y = x.dropout(seed, sequence, p), over the active values when ragged (a device active-count extent the layer fills
    // from the host row partition), stamped once for forward (featureInput -> featureOutput) and once for backward
    // (errorInput -> errorOutput): dropout's gradient is dropout with the forward's mask, by the numbers it left.
    void stampDropOutPlans(DataType dataType) {
        const TensorPlacement placement = featureInput.value().getPlacement();
        THOR_THROW_IF_FALSE(placement.getMemDevice() == TensorPlacement::MemDevices::GPU);
        Expression y = Expression::input("x", dataType, dataType)
                           .dropout(Expression::tensorRuntimeScalar("seed", DataType::INT64, DataType::INT64),
                                    Expression::tensorRuntimeScalar("sequence", DataType::INT64, DataType::INT64),
                                    probabilityOfDroppingOut)
                           .withOutputDType(dataType);
        if (raggedConfiguration.has_value()) {
            y = y.withRaggedRuntimeExtent(Expression::input("active_count", DataType::UINT64, DataType::UINT64),
                                          /*batch_size=*/1,
                                          raggedConfiguration->fullCapacityRows,
                                          raggedConfiguration->elementsPerValue,
                                          RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT);
        }
        const FusedEquation equation =
            FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), placement.getDeviceNum());

        // The seed is fixed once compiled; each forward writes its sequence.
        scalars.buffer = Tensor(placement, TensorDescriptor(DataType::INT64, {2}));
        launchSetInt64Pair(scalars.seed(), static_cast<int64_t>(randomSeed), scalars.sequence(), 0, stream);
        auto stampPlan = [&](const Tensor& in, const Tensor& out, Tensor& activeCount) {
            std::unordered_map<std::string, Tensor> inputs{{"x", in}};
            if (raggedConfiguration.has_value()) {
                activeCount = Tensor(placement, TensorDescriptor(DataType::UINT64, {1}));
                inputs.emplace("active_count", activeCount);
            }
            return std::make_unique<StampedExecutionPlan>(equation.stamp(inputs, stream, scalars.bindings(), {{"y", out}}));
        };
        THOR_THROW_IF_FALSE(featureOutput.has_value() && featureOutput.value() != featureInput.value());
        forwardPlan = stampPlan(featureInput.value(), featureOutput.value(), forwardActiveCount);
        if (errorInput.has_value() && errorOutput.has_value()) {
            backwardPlan = stampPlan(errorInput.value(), errorOutput.value(), backwardActiveCount);
        }
    }

    // The next forward's sequence, for its kernel and its backward's.
    void advanceSequence(Stream& on) {
        const uint64_t sequence = nativeForwardSequence++;
        nativeForwardSequenceForBackward = sequence;
        ScopedGpu scopedGpu(on.getGpuNum());
        launchSetInt64Pair(scalars.sequence(), static_cast<int64_t>(sequence), scalars.sequence(), static_cast<int64_t>(sequence), on);
    }

    void runRaggedDropOutPlan(const std::unique_ptr<StampedExecutionPlan>& plan, Tensor& activeCount, uint64_t sequence, uint64_t activeRows, Stream& runStream) {
        if (plan == nullptr) throw std::runtime_error("DropOut has no stamped dropout plan for this direction.");
        ScopedGpu scopedGpu(runStream.getGpuNum());
        launchSetInt64Pair(scalars.sequence(), static_cast<int64_t>(sequence), static_cast<int64_t*>(activeCount.getMemPtr()), static_cast<int64_t>(activeRows), runStream);
        plan->runOn(runStream);
    }

    // In-place dropout still logically reads and writes the active values.
    [[nodiscard]] uint64_t raggedLogicalByteCount(const std::optional<Tensor>& input,
                                                   const std::optional<Tensor>& output,
                                                   uint64_t validExampleCount) const {
        if (!raggedConfiguration.has_value() || !rowPartitionInput.has_value() || !input.has_value() || !output.has_value())
            return 0;
        const uint64_t capacityRows = raggedConfiguration->fullCapacityRows;
        const std::optional<uint64_t> activeValues =
            logicalPublishedActiveValues(rowPartitionInput.value(), capacityRows, validExampleCount);
        if (!activeValues.has_value()) return 0;
        return logicalSum({logicalActiveBytes(input.value(), capacityRows, *activeValues),
                           logicalActiveBytes(output.value(), capacityRows, *activeValues)})
            .value_or(0);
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
        validationForward = validationPass;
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
    bool validationForward = false;
    bool applyDropoutForBackward = false;
    bool lastForwardAppliedDropoutForLogicalWorkAccounting = false;
    bool lastBackwardAppliedDropoutForLogicalWorkAccounting = false;

    uint64_t randomSeed = 0;
    std::unique_ptr<StampedExecutionPlan> forwardPlan;
    std::unique_ptr<StampedExecutionPlan> backwardPlan;
    DropOutScalars scalars;
    Tensor forwardActiveCount;
    Tensor backwardActiveCount;
    uint64_t nativeForwardSequence = 0;
    std::optional<uint64_t> nativeForwardSequenceForBackward;
    std::optional<RaggedConfiguration> raggedConfiguration;
    std::optional<uint64_t> raggedActiveValueCountForBackward;
    std::optional<Tensor> rowPartitionInput;
    bool raggedValuesArrived = false;
    bool raggedPartitionArrived = false;
    std::optional<bool> pendingRaggedValidationPass;
    std::optional<uint32_t> pendingRaggedBatchSize;

    struct Fused {
        std::shared_ptr<const PlanFusion> fusion;
        bool drops = false;
    };
    std::map<LayerPass, Fused> fusions;
    uint64_t changes = 0;  // of its launches, for NetworkKernelFusion
};

}  // namespace ThorImplementation

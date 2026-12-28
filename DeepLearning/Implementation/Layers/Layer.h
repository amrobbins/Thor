#pragma once

#include <optional>
#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Implementation/Layers/LayerSubmitDiagnostics.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "DeepLearning/Implementation/Tensor/TensorDescriptor.h"
#include "Utilities/Common/CudnnHelper.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/TensorOperations/Arithmetic/Sum.h"

#include <cuda_fp16.h>
#include <cudnn.h>

#include <functional>
#include <initializer_list>
#include <map>
#include <queue>
#include <random>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ThorImplementation {
class Initializer;

class Tensor;
class TensorDescriptor;

// How a layer reads one of its input tensors as packed ragged values: capacityRows rows of elementsPerRow elements,
// of which only the leading active rows are defined in a batch. The active row count is the host extent published on
// rowPartitionCarrier, the structural input the layer reads its own extent from.
struct PackedRowsLayout {
    Tensor rowPartitionCarrier;
    uint64_t capacityRows = 0;
    uint64_t elementsPerRow = 0;
};

// One packed-values input port of a layer and the input port of the structural carrier its row partition is read from.
// capacityRows 0: the values tensor's leading dimension.
struct PackedRowsInputPort {
    uint32_t valuesPort = 0;
    uint32_t rowPartitionPort = 0;
    uint64_t capacityRows = 0;
};

// getPackedRowsLayoutsOfInput for a layer whose connected inputs are `inputs`, in groups of portsPerGroup (one group a
// CustomLayer application; one group for other layers). Empty when `input` also enters a port that is neither a
// declared values port nor a declared carrier, or when a carrier is unconnected or the shape does not fit.
inline std::vector<PackedRowsLayout> packedRowsLayoutsOfPorts(const std::vector<std::optional<Tensor>> &inputs,
                                                              uint32_t portsPerGroup,
                                                              const std::vector<PackedRowsInputPort> &ports,
                                                              const Tensor &input) {
    if (ports.empty() || portsPerGroup == 0 || !input.isInitialized()) return {};
    std::vector<PackedRowsLayout> layouts;
    for (uint32_t flat = 0; flat < inputs.size(); ++flat) {
        if (!inputs[flat].has_value() || inputs[flat].value() != input) continue;
        const uint32_t port = flat % portsPerGroup;
        const PackedRowsInputPort *declared = nullptr;
        bool carrier = false;
        for (const PackedRowsInputPort &candidate : ports) {
            if (candidate.valuesPort == port && declared == nullptr) declared = &candidate;
            carrier |= candidate.rowPartitionPort == port;
        }
        if (declared == nullptr) {
            if (carrier) continue;  // read as the structural carrier itself: no gradient, no rows
            return {};              // also read as an ordinary tensor
        }
        const uint32_t carrierFlat = flat - port + declared->rowPartitionPort;
        if (declared->rowPartitionPort >= portsPerGroup || carrierFlat >= inputs.size() || !inputs[carrierFlat].has_value())
            return {};
        const std::vector<uint64_t> dimensions = input.getDimensions();
        if (dimensions.empty() || dimensions[0] == 0) return {};
        const uint64_t rows = declared->capacityRows == 0 ? dimensions[0] : declared->capacityRows;
        const uint64_t elements = input.getTotalNumElements();
        if (rows != dimensions[0] || elements % rows != 0) return {};
        layouts.push_back(PackedRowsLayout{inputs[carrierFlat].value(), rows, elements / rows});
    }
    return layouts;
}

/**
 * To implement a new layer, you must at the minimum implement:
 *    infer(...)
 *    backProp(...)
 *
 * and if your output tensor is not the same shape as the input tensor, you will also need to implement:
 *    createFeatureOutputTensor(...)
 *
 * If you don't need to do anything extra, the rest is all standard implementation that is provided by Layer.
 *
 *
 * Before infer or backprop may be called on a layer, the following sequence will occur:
 * 1. connectToNextLayer()
 * 2. compile()
 * 3. initialize()
 *
 * Before a layer will be deleted, the following will occur:
 * 1. cleanup()
 *
 * Difference between compile() and initialize():
 * compile() allocates and measures anything necessary to set up the network,
 * initialize() sets the initial state, for example the value of the weights.
 * So it is legal to call compile() once, then initialize() and run the network,
 * then initiailze() again to reset the state of the network and run it again.
 * cleanup() is the inverse of compile().
 */
// A tensor's gradient between layers is of its dims, in gradientDataTypeOf its dtype (DataType.h): an FP8 activation's in
// BF16. A gradient tensor for a feature tensor, made where the layer that reads the feature makes its error output.
[[nodiscard]] inline Tensor gradientTensorLike(const Tensor &feature) { return feature.clone(gradientDataTypeOf(feature.getDataType())); }
[[nodiscard]] inline TensorDescriptor gradientDescriptorOf(const TensorDescriptor &feature) {
    return TensorDescriptor(gradientDataTypeOf(feature.getDataType()), feature.getDimensions());
}
// Whether `gradient` is one for `feature`: its dims, in the gradient's dtype or, from a layer whose kernels write only that
// (the native cross-entropy losses), in the feature's own.
[[nodiscard]] inline bool isGradientDescriptorOf(const TensorDescriptor &gradient, const TensorDescriptor &feature) {
    return gradient.getDimensions() == feature.getDimensions() &&
           (gradient.getDataType() == gradientDataTypeOf(feature.getDataType()) || gradient.getDataType() == feature.getDataType());
}

class Layer {
   public:
    Layer() : id(nextId.fetch_add(1)) {
        compiled = false;
        running = false;
        inferenceOnly = false;
        connectToBackPropErrorIn = true;
    }

    // Use pointers for layers
    Layer(const Layer &) = delete;

    // allocate anything needed for execution, choose optimal kernels, etc.
    virtual void compile() final {
        preCompile();
        compileImpl();
        postCompile();
    }

    virtual ~Layer() {}

    /**
     * Returns whether this layer has exact semantics when only a valid prefix of
     * the fixed physical batch capacity belongs to the submitted batch.
     *
     * Layers are supported by default because ordinary pointwise and
     * per-example operations cannot allow padded tail rows to influence valid
     * rows. Batch-coupled or user-defined operations must override this when
     * they have not defined partial-batch semantics.
     */
    virtual bool supportsPartialBatches() const { return true; }

    virtual void setName(std::string name) {
        THOR_THROW_IF_FALSE(this->name.empty());
        this->name = name;
    }

    virtual std::string getName() const { return name; }

    // initialize weights using the configured initializer. In general set any initial values.
    virtual void initialize() {
        THOR_THROW_IF_FALSE(compiled);
        THOR_THROW_IF_FALSE(!running);
        running = true;
    }

    // release any resources that are used for execution and need to be released
    virtual void cleanup() {
        compiled = false;
        running = false;
    }

    // Note: featureInput is guaranteed to be connected before createFeatureOutputTensor() is called.
    virtual std::optional<Tensor> createFeatureOutputTensor() {
        // The default implementation just creates a clone of the corresponding feature input tensor,
        // this is the behavior of math layers etc that apply a function to the input tensor but do not reshape it.
        THOR_THROW_IF_FALSE(featureInput.has_value());
        return featureInput.value().clone();
    }

    virtual void forward(std::optional<Tensor> featureInput, bool validationPass, uint32_t batchSize = 0) {
        const bool emitDiagnostics = layerSubmitDiagnosticsActive();
        const auto totalStart = emitDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
        THOR_THROW_IF_FALSE(running);

        const auto inferStart = emitDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
        infer(featureInput, featureOutput, stream);
        prepareFeatureOutputForDownstream();
        const uint64_t inferMicros = emitDiagnostics ? layerSubmitDiagnosticElapsedMicros(inferStart, layerSubmitDiagnosticNow()) : 0;

        uint64_t downstreamMicros = 0;
        if (nextLayer.has_value()) {
            const auto downstreamStart = emitDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
            // Expecting to get tail-recursion optimization of -O3 so that stack space does not build up here.
            nextLayer.value()->forward(featureOutput, validationPass, batchSize);
            downstreamMicros = emitDiagnostics ? layerSubmitDiagnosticElapsedMicros(downstreamStart, layerSubmitDiagnosticNow()) : 0;
        }

        if (emitDiagnostics) {
            emitLayerSubmitDiagnostic("layer_forward",
                                      layerSubmitDiagnosticLabel("Layer", getId(), getName()),
                                      getId(),
                                      layerSubmitDiagnosticElapsedMicros(totalStart, layerSubmitDiagnosticNow()),
                                      {{"infer_us", inferMicros}, {"downstream_us", downstreamMicros}});
        }
    }

    virtual void backward(std::optional<Tensor> errorInput, uint32_t batchSize = 0) {
        const bool emitDiagnostics = layerSubmitDiagnosticsActive();
        const auto totalStart = emitDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
        THOR_THROW_IF_FALSE(running);

        // Experimental - back propagation stops at empty error input
        // i.e. the errorInput data is the thing necessitates processing.
        // if all errorInputs are empty for any layer that back propagation path will stop at that layer.
        if (!errorInput.has_value()) {
            if (emitDiagnostics) {
                emitLayerSubmitDiagnostic("layer_backward_skip",
                                          layerSubmitDiagnosticLabel("Layer", getId(), getName()),
                                          getId(),
                                          layerSubmitDiagnosticElapsedMicros(totalStart, layerSubmitDiagnosticNow()),
                                          {{"reason_no_error_input", 1}});
            }
            return;
        }

        const auto backPropStart = emitDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
        backProp(featureInput, errorInput, errorOutput, stream);
        const uint64_t backPropMicros = emitDiagnostics ? layerSubmitDiagnosticElapsedMicros(backPropStart, layerSubmitDiagnosticNow()) : 0;

        uint64_t upstreamMicros = 0;
        if (previousLayer.has_value()) {
            const auto upstreamStart = emitDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
            // Expecting to get tail-recursion optimization of -O3 so that stack space does not build up here.
            previousLayer.value()->backward(errorOutput, batchSize);
            upstreamMicros = emitDiagnostics ? layerSubmitDiagnosticElapsedMicros(upstreamStart, layerSubmitDiagnosticNow()) : 0;
        }

        if (emitDiagnostics) {
            emitLayerSubmitDiagnostic("layer_backward",
                                      layerSubmitDiagnosticLabel("Layer", getId(), getName()),
                                      getId(),
                                      layerSubmitDiagnosticElapsedMicros(totalStart, layerSubmitDiagnosticNow()),
                                      {{"backprop_us", backPropMicros}, {"upstream_us", upstreamMicros}});
        }
    }

    virtual void connectToNextLayer(Layer *nextLayer, int driverConnectionType = 0, int loaderConnectionType = 0) {
        THOR_THROW_IF_FALSE(!compiled);

        THOR_THROW_IF_FALSE(!this->nextLayer.has_value());
        this->nextLayer = nextLayer;
        if (nextLayer->hasFeatureInput())
            featureOutput = createFeatureOutputTensor();
        else
            featureOutput = std::nullopt;

        errorInput = nextLayer->connectToPreviousLayer(
            this, featureOutput, stream, shouldConnectToBackPropErrorIn() && !isBackPropStub(), loaderConnectionType);

        // When the next layer says that there is no error back propagation path here, then this layer removes that path
        // from itself and informs the adjacent layer in the back propagation path to do the same.
        if (!errorInput.has_value() && errorOutput.has_value() && previousLayer.has_value()) {
            previousLayer.value()->replaceErrorInput(errorOutput, errorInput);
            errorOutput.reset();
        }

        if (errorInput.has_value() && featureOutput.has_value()) {
            THOR_THROW_IF_FALSE(isGradientDescriptorOf(errorInput.value().getDescriptor(), featureOutput.value().getDescriptor()));
            THOR_THROW_IF_FALSE(errorInput.value().getPlacement() == featureOutput.value().getPlacement());
        }

        ensureNoDeviceCrossing();
    }

    virtual bool hasFeatureInput() { return true; }

    virtual std::optional<Tensor> createErrorOutputTensor(bool backPropagateError) {
        // backPropagateError allows the previous layer to specify that it does not support back propagation,
        // inferenceOnly means that even though back propagation may be supported, we are not using it since we are not training.
        if (backPropagateError && !isInferenceOnly())
            return gradientTensorLike(featureInput.value());
        else
            return std::nullopt;
    }

    virtual std::optional<Tensor> connectToPreviousLayer(
        Layer *previousLayer, std::optional<Tensor> featureInput, Stream stream, bool backPropagateError, int loaderConnectionType = 0) {
        THOR_THROW_IF_FALSE(!compiled);
        THOR_THROW_IF_FALSE(!this->previousLayer.has_value());
        THOR_THROW_IF_FALSE(!this->featureInput.has_value());
        THOR_THROW_IF_FALSE(!this->errorOutput.has_value());
        if (backPropagateError)
            THOR_THROW_IF_FALSE(featureInput.has_value());

        this->previousLayer = previousLayer;
        this->stream = stream;
        this->featureInput = featureInput;
        this->errorOutput = createErrorOutputTensor(backPropagateError);

        return this->errorOutput;
    }

    // For situations where the error input should just pass through to the error output,
    // this method is used to avoid duplicating the tensor and unnecessary data movement.
    // This is also used when there is a path that hits in a non-back prop layer,
    // in that case the errorInput is set to std::nullopt.
    virtual void replaceErrorInput(std::optional<Tensor> oldErrorInput, std::optional<Tensor> newErrorInput) {
        THOR_THROW_IF_FALSE(oldErrorInput.has_value());
        if (errorInput.has_value()) {
            THOR_THROW_IF_FALSE(oldErrorInput.value() == errorInput.value());
        }

        if (errorOutput.has_value()) {
            // 1. When it was populated but now should not be, then deallocate it
            // 2. When they are fused already they need to remain fused, and pass the message to check for this condition backward.
            if (!newErrorInput.has_value() || (errorOutput.value() == errorInput.value())) {
                if (previousLayer.has_value())
                    previousLayer.value()->replaceErrorInput(errorOutput, newErrorInput);
                errorOutput = newErrorInput;
            }
        }
        errorInput = newErrorInput;
    }

    // Swap this layer's error output `oldErrorOutput` for `newErrorOutput` (the backward tensor pool), in this layer
    // and in the upstream layer that reads it. Only before this layer and its upstream neighbour are compiled. Layers
    // that do not support it return false and keep their error output.
    virtual bool replaceErrorOutput(const Tensor &oldErrorOutput, const Tensor &newErrorOutput) {
        (void)oldErrorOutput;
        (void)newErrorOutput;
        return false;
    }
    // Whether replaceErrorOutput can move this layer's error outputs (the pool asks before it plans).
    virtual bool canReplaceErrorOutput() const { return false; }
    // `errorTensor` is both an error input and an error output of this layer: the gradient it receives is the one it
    // sends upstream, in the same tensor (CustomLayer's identity gradients). The pool then treats this layer as it
    // treats Reshape and Flatten for that tensor: a reader that passes it on, not a second writer.
    virtual bool passesErrorTensorThrough(const Tensor &errorTensor) const {
        (void)errorTensor;
        return false;
    }

    // Whether the layer's forward only hands its input's tensor on as its output: it reads and writes nothing, so the
    // tensor's readers are the layers after it (a batch normalization folded into the convolution in front of it).
    virtual bool handsFeatureInputOn() const { return false; }

    // The backward tensor pool may let an upstream layer's backward write a buffer this layer reads as `errorInput`
    // only if this layer's backward reads `errorInput` for the last time before the point its upstream layers'
    // backward is ordered after. Layers that guarantee it return true.
    virtual bool readsErrorInputOnlyBeforeUpstreamBackward(const Tensor &errorInput) const {
        (void)errorInput;
        return false;
    }
    // The pool shares `errorInput` with other edges: a layer whose guarantee needs extra ordering for shared inputs
    // (TrainableLayer's parameter-gradient work on its gradient-update stream) adds it.
    virtual void errorInputIsPooled(const Tensor &errorInput) { (void)errorInput; }
    // Another layer reads `errorInput` too (an identity gradient handed upstream in the tensor it arrived in): this
    // layer must leave it as it is after reading it (no debug poisoning).
    virtual void errorInputIsReadByOtherLayers(const Tensor &errorInput) { (void)errorInput; }
    // The pool orders backward work by unit: the part of this layer's backward that runs when its own error inputs
    // have arrived. A layer applied more than once (a CustomLayer application, a TrainableLayer connection) runs one
    // backward per application, each ordered only after its own downstream layers. Layers with one backward return 0.
    virtual uint32_t backwardUnitOfErrorInput(const Tensor &errorInput) const {
        (void)errorInput;
        return 0;
    }
    virtual uint32_t backwardUnitOfErrorOutput(const Tensor &errorOutput) const {
        (void)errorOutput;
        return 0;
    }

    virtual void ensureNoDeviceCrossing() {
        if (featureInput.has_value() && featureOutput.has_value())
            THOR_THROW_IF_FALSE(featureInput.value().getPlacement() == featureOutput.value().getPlacement());
        if (featureInput.has_value() && errorInput.has_value())
            THOR_THROW_IF_FALSE(featureInput.value().getPlacement() == errorInput.value().getPlacement());
        if (featureInput.has_value() && errorOutput.has_value())
            THOR_THROW_IF_FALSE(featureInput.value().getPlacement() == errorOutput.value().getPlacement());

        if (featureOutput.has_value() && errorInput.has_value())
            THOR_THROW_IF_FALSE(featureOutput.value().getPlacement() == errorInput.value().getPlacement());
        if (featureOutput.has_value() && errorOutput.has_value())
            THOR_THROW_IF_FALSE(featureOutput.value().getPlacement() == errorOutput.value().getPlacement());

        if (errorInput.has_value() && errorOutput.has_value())
            THOR_THROW_IF_FALSE(errorInput.value().getPlacement() == errorOutput.value().getPlacement());
    }

    virtual TensorPlacement getPlacement() {
        if (errorInput.has_value()) {
            return errorInput.value().getPlacement();
        } else if (errorOutput.has_value()) {
            return errorOutput.value().getPlacement();
        } else if (featureInput.has_value()) {
            return featureInput.value().getPlacement();
        } else if (featureOutput.has_value()) {
            return featureOutput.value().getPlacement();
        } else {
            return TensorPlacement(TensorPlacement::MemDevices::CPU);
        }
    }

    virtual bool isInferenceOnly() const { return inferenceOnly; }
    virtual void setConstructForInferenceOnly(bool inferenceOnly) {
        THOR_THROW_IF_FALSE(!compiled);
        this->inferenceOnly = inferenceOnly;
    }
    // When connecting to the next layer, choose if this layer will connect to the back prop error tensor.
    virtual void setConnectToBackPropErrorIn(bool connectToBackPropErrorIn) {
        THOR_THROW_IF_FALSE(!compiled);
        this->connectToBackPropErrorIn = connectToBackPropErrorIn;
    }
    virtual bool shouldConnectToBackPropErrorIn() { return connectToBackPropErrorIn; }

    virtual bool isBackPropStub() { return !errorOutput.has_value(); }

    virtual std::optional<Tensor> getFeatureInput() { return featureInput; }
    virtual std::optional<Tensor> getFeatureOutput() { return featureOutput; }
    virtual std::optional<Tensor> getErrorInput() { return errorInput; }
    virtual std::optional<Tensor> getErrorOutput() { return errorOutput; }
    virtual std::optional<Layer *> getNextLayer() { return nextLayer; }
    virtual Stream getStream() { return stream; }

    /**
     * Returns the CUDA streams whose previously submitted work may still access
     * this stamp's statically connected graph tensors. StampedNetwork joins these
     * streams before publishing a batch's processingFinished event, so a later
     * batch may safely reuse those tensor addresses.
     *
     * This deliberately excludes auxiliary streams that operate only on slot-local
     * staging/output buffers after graph-tensor consumption has completed (for
     * example NetworkInput upload streams and NetworkOutput download streams).
     * Layers with additional graph-processing streams must override this method.
     */
    virtual std::vector<Stream> getProcessingStreams() {
        if (!stream.isInitialized())
            return {};
        return {stream};
    }

    /**
     * Records one host-waitable event on every distinct stream on which this layer may
     * have enqueued work. Synchronizing every returned event guarantees that all work
     * enqueued by this layer before this call has completed.
     *
     * The guarantee is a snapshot: work enqueued after this method returns is not
     * covered by the returned events.
     */
    virtual std::vector<Event> getSynchronizeEvents() {
        std::vector<Event> events;
        std::set<uint64_t> synchronizedStreamIds;
        appendSynchronizeEvent(events, synchronizedStreamIds, stream);
        return events;
    }

    uint64_t getId() const { return id; }

    // compute the fan in for one element of a batch
    virtual uint64_t getFanIn() {
        THOR_THROW_IF_FALSE(featureInput.has_value());
        std::vector<uint64_t> inputDimensions = featureInput.value().getDescriptor().getDimensions();
        uint64_t fanIn = 1;
        for (uint32_t i = 1; i < inputDimensions.size(); ++i) {
            fanIn *= inputDimensions[i];
        }
        return fanIn;
    }

    // compute the fan out for one element of a batch
    virtual uint64_t getFanOut() {
        THOR_THROW_IF_FALSE(featureOutput.has_value());
        std::vector<uint64_t> outputDimensions = featureOutput.value().getDescriptor().getDimensions();
        uint64_t fanOut = 1;
        for (uint32_t i = 1; i < outputDimensions.size(); ++i) {
            fanOut *= outputDimensions[i];
        }
        if (nextLayer.has_value()) {
            fanOut *= nextLayer.value()->getDownStreamFanoutMultiplier();
        }
        return fanOut;
    }

    virtual uint32_t getDownStreamFanoutMultiplier() { return 1; }

    // One entry for each place this layer reads `input` (a tensor a previous layer connected to it) as packed ragged
    // values, valid once connected. Empty when the layer reads it as an ordinary dense tensor anywhere, or does not say;
    // that is always safe. A layer that answers must leave the inactive rows of the gradient it returns for `input`
    // undefined or unused: a TensorFanout over `input` sums the active rows only.
    virtual std::vector<PackedRowsLayout> getPackedRowsLayoutsOfInput(const Tensor &input) const {
        (void)input;
        return {};
    }

    virtual uint64_t floatingPointOperationsPerExampleForward() { return 0; }

    virtual uint64_t floatingPointOperationsPerExampleBackward() { return 0; }

    // Batch-local logical tensor movement for this layer's semantic operation.
    // The default implementation counts feature/error tensor operands and
    // results, scaled to validExampleCount when they use the layer's stamped
    // leading batch extent. Structural/view layers and operations with extra
    // semantic operands override this surface. Physical workspace, staging,
    // synchronization, and device-transfer traffic are not logical bytes.
    // 0 when the count is unknown, e.g. a ragged extent whose host row partition is not published yet.
    virtual uint64_t logicalByteCountForward(uint64_t validExampleCount);
    virtual uint64_t logicalByteCountBackward(uint64_t validExampleCount);

    virtual std::string getType() { return "Layer"; }

    static cudnnTensorDescriptor_t createCudnnTensorDescriptor(std::vector<unsigned long> featureInputDimensions,
                                                               DataType dataType);

    virtual bool isKerasCompatible(std::string &explanation) {
        explanation.clear();
        return true;
    }

    virtual bool isCompiled() { return compiled; }

    virtual void setInitializer(Tensor target, std::shared_ptr<ThorImplementation::Initializer> initializer) {
        // Should not be called on a layer that does not override it.
        THOR_UNREACHABLE();
    }

    virtual bool hasInitializer(Tensor target) {
        // Should not be called on a layer that does not override it.
        THOR_UNREACHABLE();
        return false;
    }

    virtual Event initializeTensor(Tensor target) {
        // Should not be called on a layer that does not override it.
        THOR_UNREACHABLE();
        return Event();
    }

   protected:
    static uint64_t checkedLogicalByteAdd(uint64_t lhs, uint64_t rhs, const char* where);
    static uint64_t logicalTensorBytesForBatch(const Tensor& tensor,
                                               uint64_t validExampleCount,
                                               uint64_t physicalBatchCapacity);
    static uint64_t logicalBatchCapacityFromTensor(const Tensor& tensor);

    // Logical counts that may be unknown. These never throw for a count that cannot be formed: an extent not yet
    // published, a tensor that is not a whole number of units, or a uint64_t overflow is std::nullopt
    // (Utilities/LogicalWork.h). An override reports std::nullopt as 0.

    // The packed values of a ragged tensor's first validExampleCount rows (all of its rows when 0), from the host
    // row partition published on carrier. nullopt until it is published, when it has fewer rows, or when the count
    // exceeds valueCapacity.
    [[nodiscard]] static std::optional<uint64_t> logicalPublishedActiveValues(const Tensor& carrier,
                                                                             uint64_t valueCapacity,
                                                                             uint64_t validExampleCount);
    // The active bytes of each connected tensor, every one holding valueCapacity units, for the active values
    // logicalPublishedActiveValues finds on carrier.
    [[nodiscard]] static std::optional<uint64_t> logicalPublishedActiveBytes(const Tensor& carrier,
                                                                            uint64_t valueCapacity,
                                                                            uint64_t validExampleCount,
                                                                            std::initializer_list<std::optional<Tensor>> tensors);
    // The bytes of the first `active` of the `capacity` equal units (rows or packed values) a tensor holds. nullopt
    // when it is not a whole number of units or active exceeds capacity.
    [[nodiscard]] static std::optional<uint64_t> logicalActiveBytes(const TensorDescriptor& descriptor,
                                                                   uint64_t capacity,
                                                                   uint64_t active);
    [[nodiscard]] static std::optional<uint64_t> logicalActiveBytes(const Tensor& tensor, uint64_t capacity, uint64_t active);
    // logicalActiveBytes with the tensor's leading dimension as its units.
    [[nodiscard]] static std::optional<uint64_t> logicalActiveRowBytes(const TensorDescriptor& descriptor, uint64_t activeRows);
    [[nodiscard]] static std::optional<uint64_t> logicalActiveRowBytes(const Tensor& tensor, uint64_t activeRows);
    // nullopt when any term is unknown or the result overflows.
    [[nodiscard]] static std::optional<uint64_t> logicalSum(std::initializer_list<std::optional<uint64_t>> terms) noexcept;
    [[nodiscard]] static std::optional<uint64_t> logicalProduct(std::initializer_list<std::optional<uint64_t>> factors) noexcept;

    static void appendSynchronizeEvent(std::vector<Event> &events,
                                       std::set<uint64_t> &synchronizedStreamIds,
                                       const Stream &stream) {
        if (!stream.isInitialized())
            return;
        if (!synchronizedStreamIds.insert(stream.getId()).second)
            return;
        events.emplace_back(stream.putEvent(false, true));
    }

    std::optional<Tensor> featureInput;
    std::optional<Tensor> featureOutput;
    std::optional<Tensor> errorInput;
    std::optional<Tensor> errorOutput;
    Stream stream;
    std::optional<Layer *> nextLayer;
    std::optional<Layer *> previousLayer;

    // Hook for physical layers that must publish metadata on featureOutput after
    // submitting compute but before downstream layers observe the tensor.
    virtual void prepareFeatureOutputForDownstream() {}

    virtual void infer(std::optional<Tensor> inputTensor, std::optional<Tensor> outputTensor, Stream stream) = 0;

    virtual void backProp(std::optional<Tensor> dataIn, std::optional<Tensor> errorIn, std::optional<Tensor> errorOut, Stream stream) = 0;

    // Layers can override preCompile() and must first call <Super>::preCompile()
    // Layers can override compileImpl() and must call <Super>::compileImpl() at any point during the function, usually first.
    // Layers can override postCompile() and must call <Super>::postCompile() last
    virtual void preCompile() { THOR_THROW_IF_FALSE(!compiled); }
    virtual void compileImpl() {};
    virtual void postCompile() { compiled = true; }

    bool running;
    bool compiled;

    std::string name;

   private:
    bool inferenceOnly;
    bool connectToBackPropErrorIn;

    uint64_t id;
    static std::atomic<uint64_t> nextId;
};

}  // namespace ThorImplementation

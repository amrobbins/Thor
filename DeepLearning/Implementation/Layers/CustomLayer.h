#pragma once

#include <optional>
#include "DeepLearning/Api/BatchValidity.h"
#include "DeepLearning/Implementation/Layers/OwnKernels.h"
#include "DeepLearning/Implementation/Layers/TrainableLayer.h"
#include "DeepLearning/Implementation/Parameter/PhysicalParameter.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Expression/AutoDiff.h"
#include "Utilities/Expression/Fp8BlockCopies.h"
#include "Utilities/TensorOperations/Masking/BatchValidity.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/StampedEquation.h"

#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ThorImplementation {

class ScopedPlanTemporaries;

// The embedding backward for one trainable table (Layers/NeuralNetwork/EmbeddingTableBackward.h).
class EmbeddingTableBackward;
class Loss;

class CustomLayer : public TrainableLayer {
   public:
    // Opt-in physical geometry for a packed, ragged output.
    // Ports are indices into the ordinary *physical* CustomLayer input interface.
    // The offsets are real DEVICE_OFFSETS [B+1] tensors, not HOST_EXTENT
    // carriers; each values port has physical [B*M, ...] capacity.
    struct PackedRaggedInputGeometry {
        uint32_t valuesPort;
        uint32_t offsetsPort;
        uint64_t maxValuesPerRow;
    };

    struct PackedRaggedOutputGeometry {
        uint32_t offsetsPort;
        uint64_t maxValuesPerRow;
        std::vector<PackedRaggedInputGeometry> raggedInputs;
    };

    struct DeclaredOutputDescriptor {
        DataType dataType;
        std::vector<uint64_t> featureDimensions;
        bool dimensionsIncludeBatch = false;
        // Unlike dimensionsIncludeBatch, featureDimensions[0] is the
        // *semantic* M. Physical [B*M, ...] is resolved at connection time.
        std::optional<PackedRaggedOutputGeometry> packedRaggedByPartition = std::nullopt;
    };

    ~CustomLayer() override = default;

    // Backward-compatible single-input single-output form.
    CustomLayer(DynamicExpression expr,
                const TensorPlacement& placement,
                const std::vector<std::shared_ptr<PhysicalParameter>>& parameters,
                bool inferenceOnly,
                int64_t stampedId = -1);

    // Named-port form. Connection types are encoded as:
    //   input connection:  applicationIndex * inputNames.size() + inputPortIndex
    //   output connection: applicationIndex * outputNames.size() + outputPortIndex
    //
    // Input and output names could be taken from the expression, but then a name collision
    // between a parameter with either an input or output could not be detected.
    // The thinking is that needing to know the input and output names before layer compile time
    // is necessary anyway, so that the proper connections can be made at the graph level
    // before compiling it, so requiring input names and output names to be specified
    // helps with readablity, explicitness and safety, without taking anything away
    // from dynamic compile time logic.
    CustomLayer(DynamicExpression expr,
                std::vector<std::string> inputNames,
                std::vector<std::string> outputNames,
                const TensorPlacement& placement,
                const std::vector<std::shared_ptr<PhysicalParameter>>& parameters,
                bool inferenceOnly,
                int64_t stampedId = -1);

    CustomLayer(DynamicExpression expr,
                std::vector<std::string> inputNames,
                std::vector<std::string> outputNames,
                const TensorPlacement& placement,
                const std::vector<std::shared_ptr<PhysicalParameter>>& parameters,
                bool inferenceOnly,
                int64_t stampedId,
                std::vector<DeclaredOutputDescriptor> declaredOutputDescriptors,
                bool usesBatchValidity = false,
                bool requiresFullBatch = false,
                std::vector<bool> inputDimensionsIncludeBatch = {},
                std::optional<uint32_t> fixedBatchCapacity = std::nullopt);

    // TrainableLayer
    void forward(std::optional<Tensor> featureInput, bool validationPass, uint32_t batchSize = 0) override;
    bool supportsPartialBatches() const override { return !fullBatchRequired; }
    void backward(std::optional<Tensor> errorInput, uint32_t batchSize = 0) override;

    // Compute feature output on the data stream
    void computeFeatureOut(uint32_t connectionNumber) override;

    // Error-output backward work runs on the data stream.
    std::optional<detail::ProducerCompletionEvent> computeErrorOut(uint32_t connectionNumber) override;

    std::optional<Tensor> createFeatureOutputTensor() override;
    std::optional<Tensor> createErrorOutputTensor(bool backPropagateError, uint32_t connectionNumber) override;

    void connectToNextLayer(Layer* nextLayer, int driverConnectionType = 0, int loaderConnectionType = 0) override;
    std::optional<Tensor> connectToPreviousLayer(
        Layer* previousLayer, std::optional<Tensor> featureInput, Stream stream, bool backPropagateError, int connectionType = 0) override;
    void replaceErrorInput(std::optional<Tensor> oldErrorInput, std::optional<Tensor> newErrorInput) override;
    bool replaceErrorOutput(const Tensor& oldErrorOutput, const Tensor& newErrorOutput) override;
    // Backward reads its error inputs only in its backward plan (dX and dW together), before the backward completion
    // event its upstream layers wait on.
    bool readsErrorInputOnlyBeforeUpstreamBackward(const Tensor& errorInput) const override {
        (void)errorInput;
        return true;
    }
    // Each application runs its own backward (see the flat connection layout above).
    uint32_t backwardUnitOfErrorInput(const Tensor& errorInput) const override {
        for (uint32_t flat = 0; flat < errorInputs.size(); ++flat)
            if (errorInputs[flat].has_value() && errorInputs[flat].value() == errorInput)
                return flat / outputNames.size();
        THOR_THROW_IF_FALSE(false);
        return 0;
    }
    uint32_t backwardUnitOfErrorOutput(const Tensor& errorOutput) const override {
        for (uint32_t flat = 0; flat < errorOutputs.size(); ++flat)
            if (errorOutputs[flat].has_value() && errorOutputs[flat].value() == errorOutput)
                return flat / inputNames.size();
        THOR_THROW_IF_FALSE(false);
        return 0;
    }
    // Identity gradients (2280). Before compile and before the backward tensor pool, for a layer with one application:
    // an input whose gradient is an output's incoming gradient unchanged (identityGradientInputOutputPairs in every
    // execution variant; the two gradient tensors of one descriptor) is handed that incoming gradient tensor as its error
    // output, and the upstream layer reads it in place of a tensor of its own. The backward then has nothing to copy
    // for that input (its output is the input it reads). Returns how many inputs now share. The layer's forward prepare
    // is kept for compile.
    uint32_t shareIdentityGradientsBeforeCompile();
    // Equal gradients (2293). After shareIdentityGradientsBeforeCompile, before the backward tensor pool, for a layer with
    // one application: two inputs whose gradients are one value (equalGradientInputPairs in every execution variant; two
    // error tensors of one descriptor, each the layer's own, from two different upstream layers) take one tensor: the
    // second input's upstream layer reads the first's. The backward then writes the value once instead of copying it.
    // A fused loss gradient (identity sharing's refusal) does not stop it. Returns how many inputs now share.
    uint32_t shareEqualGradientsBeforeCompile();
    // FP8 block copies (2349, 2353). After every edge is connected, before compile and before identity-gradient
    // sharing, over the network's expression layers:
    //   1. Request. A layer whose block-scaled FP8 matmuls read an input (quantizeFp8Blocks of the input itself, or of
    //      it flattened to its matrix: fp8BlockMatrixDimensions, as a FullyConnected flattens [batch, tokens, features])
    //      asks for the copies it reads on the input's tensor (Tensor::requestFp8BlockCopies; Fp8BlockCopies.h: along the
    //      rows for a forward GEMM, down the columns for a weight gradient its recipe runs FP8). The tensor joins the
    //      requests of all its readers.
    //   2. Grant. The layer computing a tensor stores what was asked of it beside the tensor, on the tensor
    //      (Tensor::setFp8BlockCopy; each copy carries its scales), as outputs of its forward: one store kernel, which
    //      computes the output too where its producer is pointwise. A layer that cannot leaves its readers quantizing
    //      for themselves: one not an expression layer, compiled, with more than one application, with a conditional
    //      expression, or whose output is not a dense float tensor of rank 2 or more (its copies are of its matrix).
    //   3. Read. Each reader reads the copies it asked for off its input's tensor (StoredFp8Blocks) and quantizes
    //      nothing it was given.
    //   4. Prune. The layers reading a tensor's values are counted: every layer the tensor reaches (through fanouts)
    //      but an expression layer that reads it only through the copies (forward, and in training the gradient GEMM
    //      that reads it, both FP8 on stored copies: fp8BlockInputReadOnlyThroughCopies). With none, the computing
    //      layer's forward does not write the tensor (PhysicalOutputs::forward_unwritten_outputs): its gradient still
    //      flows back through it, and a backward that needs its value retains it as any retained value.
    // Tensor-scaled FP16 copies (Expression::fp16ScaledMatmul, Fp16TensorScale.h) are shared by the same four steps, and
    // the same of gradients and of weights below. Such a copy is one, under the key {along rows, FP16}, with its scale: a
    // layer's forward and its gradient GEMM read the same copy, so a middle layer's step stores three tensors (its input,
    // by the layer computing it; its weights, once; the gradient arriving), where five are stored without. The copy
    // carries the exponent it was stored with, so a reader needs nothing of the store's state. Two differences: a tensor
    // stored as FP16 has no copy (a GEMM reads it as it is), and nothing is pruned (the FP16 store reads the tensor's
    // values, so the tensor is written).
    // Returns how many inputs now read stored copies. THOR_EXPRESSION_PLAN_AUDIT reports each request and its outcome.
    static uint32_t shareFp8BlockCopiesBeforeCompile(const std::vector<CustomLayer*>& layers);
    // FP8 block copies of gradients (2481). In a training placement, after the backward tensor pool (its tensors are the
    // ones the layers keep), before compile: the same four steps for the gradients a backward reads.
    //   1. Request. A layer whose backward's block-scaled FP8 GEMMs read an incoming gradient (a FullyConnected's dX and
    //      dW GEMMs read dY, of [batch, tokens, features] flattened to its matrix) asks for the copies they read on the
    //      gradient's tensor. What its backward reads is taken from the backward built from the layer's prepared forward,
    //      as compile builds it.
    //   2. Grant. The layer whose backward computes that gradient (the layer after, in the forward: a GLU) stores the
    //      copies beside it from its backward, as outputs of the backward plan: one store kernel, which computes the
    //      gradient too where it is pointwise or the sum of a GLU's halves' scatters (Fp8BlockStoreStage.h,
    //      fp8BlockStoreWindowsOf). Refused as for the forward, and also where either layer's backward is the native
    //      shared plan, or a fused loss's, or trains an embedding table.
    //   3. Read. The reader's backward reads the copies (StoredFp8Blocks) and quantizes nothing it was given.
    //   4. Prune. Where every layer reading the gradient (CustomLayer::layersReadingErrorOutput) reads it only through
    //      its copies, the backward does not write the gradient itself.
    // Returns how many incoming gradients now read stored copies. THOR_FP8_INPUT_COPIES=0 turns it off with the forward's;
    // THOR_EXPRESSION_PLAN_AUDIT reports each request and its outcome.
    static uint32_t shareFp8BlockGradientCopiesBeforeCompile(const std::vector<CustomLayer*>& layers);
    // Before the layers compile, inference and training alike: a parameter that the layer's block-scaled FP8 GEMMs read
    // only quantized (FullyConnected's weights) is quantized once, not every batch. Its copies go on the parameter's own
    // tensor and the forward reads them, as it reads copies a producing layer stores; in training the backward's FP8
    // gradient GEMMs read the copies along the other axis, written by the same store. A plan of its own writes them before
    // the first forward, and again only when the parameter's values have changed since: from outside
    // (PhysicalParameter::getValuesGeneration: initialization, and PlacedNetwork's copies and loads of training state),
    // or, for a parameter that trains, by this layer's optimizer (once a step). A frozen parameter is quantized once.
    // Returns how many parameters are quantized once. THOR_FP8_WEIGHT_COPIES=0 turns it off; THOR_EXPRESSION_PLAN_AUDIT
    // reports each.
    static uint32_t quantizeFp8WeightsOnceBeforeCompile(const std::vector<CustomLayer*>& layers);
    // How many times this layer has quantized its weights (quantizeFp8WeightsOnceBeforeCompile), for tests and diagnostics.
    [[nodiscard]] uint64_t fp8WeightQuantizationsForDiagnostics() const { return fp8WeightQuantizations; }
    // Inputs of the layer's expression bound to tensors derived from parameters, this layer's and other layers': in
    // place of a parameter's storage (the parameter's name) or beside the parameters (a name of their own). The
    // parameters stay what the layer holds, initializes, loads, saves and returns; its forward reads what is derived
    // from them, written again before a forward whenever a value it derives from has changed. For inference-only
    // layers of one application: a convolution's filter and bias with the batch normalization after it folded in
    // (BatchNormFold.h).
    class DerivedInputs {
       public:
        virtual ~DerivedInputs() = default;
        // The tensors, by the expression's input name: the same ones at every call. First called while the layer
        // connects (its outputs are inferred from its inputs), after its own parameters' storage is compiled.
        virtual PreparedDynamicExpression::TensorMap tensors() = 0;
        // At the end of each compile of the layer: the stream its forward runs on, which is to write them too.
        virtual void compile(Stream stream) = 0;
        // Before a forward: writes them if a value they derive from has changed since they were last written (the first
        // call always writes). Returns whether it wrote.
        virtual bool refresh() = 0;
    };
    // Before the layer connects. Throws for a layer that trains.
    void setDerivedInputs(std::shared_ptr<DerivedInputs> derived);
    [[nodiscard]] const std::shared_ptr<DerivedInputs>& getDerivedInputs() const { return derivedInputs; }
    // How many times a forward has written them, for tests and diagnostics.
    [[nodiscard]] uint64_t derivedInputRefreshesForDiagnostics() const { return derivedInputRefreshes; }
    bool passesErrorTensorThrough(const Tensor& errorTensor) const override;
    void errorInputIsReadByOtherLayers(const Tensor& errorInput) override;
    // Before compile: the backward may write over the error input of this id once it has read it, for no other layer reads it.
    void errorInputMayBeWrittenOver(uint64_t tensor_id) { errorInputIdsToWriteOver.insert(tensor_id); }

    void initialize() override;
    void cleanup() override;

    uint64_t flopCountForward() override;
    uint64_t flopCountBackward() override;
    uint64_t flopCountForward(uint64_t validExampleCount) override;
    uint64_t flopCountBackward(uint64_t validExampleCount) override;
    uint64_t logicalByteCountForward() override;
    uint64_t logicalByteCountBackward() override;
    uint64_t logicalByteCountForward(uint64_t validExampleCount) override;
    uint64_t logicalByteCountBackward(uint64_t validExampleCount) override;
    uint64_t floatingPointOperationsPerExampleForward() override;
    uint64_t floatingPointOperationsPerExampleBackward() override;

    void setLayerName(const std::string& name) { customLayerName = name; }
    std::string getType() override { return "CustomLayer"; }
    std::string getLayerType() override { return "CustomLayer<" + customLayerName + ">"; }

    bool isBackPropStub() override;

    bool registerFusedCustomLossGradient(const Tensor& predictions,
                                         const Tensor& labels,
                                         DynamicExpression gradientExpression,
                                         std::string predictionsName,
                                         std::string labelsName,
                                         std::string gradientName,
                                         const Tensor& batchValidityMask,
                                         std::string batchValidityMaskName,
                                         Loss* ownerLoss = nullptr);
    bool unregisterFusedCustomLossGradient(const Tensor& predictions);
    uint32_t getNumFusedCustomLossGradients() const;

#ifdef THOR_DEBUG
    struct GenericSharedBackwardDebugDiagnostic {
        std::vector<std::string> clearStageKindNames;
        std::vector<std::vector<uint32_t>> clearStageDependencyIndices;
        uint64_t clearExecutionCount = 0;
        uint64_t accumulateExecutionCount = 0;
    };

    // Debug-only observability for architecture tests inspecting the exact
    // generic shared-backward plan selected by the most recent forward pass. The
    // diagnostic exposes physical structure and submission counts separately
    // so tests can distinguish a bloated plan from duplicate runtime execution.
    [[nodiscard]] std::optional<GenericSharedBackwardDebugDiagnostic>
    genericSharedBackwardDebugDiagnostic(uint32_t applicationIndex = 0) const;
#endif

    // Answers for the declared packed-values ports (declarePackedRowsInputs, and the values ports of any
    // packedRaggedByPartition output declaration); empty when none are declared or `input` also enters another port.
    std::vector<PackedRowsLayout> getPackedRowsLayoutsOfInput(const Tensor& input) const override;

    // Declares input ports that carry packed ragged values, each with the structural input its row partition's host
    // extent is read from and, when fixed at stamp, the capacity in rows (else the values tensor's leading dimension).
    // For ragged specializations and stamp code, before compile; the gradients of these ports leave the inactive rows
    // undefined. Adds to earlier declarations.
    void declarePackedRowsInputs(const std::vector<PackedRowsInputPort>& ports);
    void declarePackedRowsInputs(const std::vector<uint32_t>& valuesInputPorts,
                                 uint32_t rowPartitionInputPort,
                                 std::optional<uint64_t> capacityRows = std::nullopt);

    // The plans application 0 runs, for benchmarks that time the kernels production stamps
    // (benchmarks/ConvolutionProductionBenchmark.cpp): the forward of the active training variant (evaluation: the
    // variant validation and inference run), and the backward training executes (the generic shared backward that
    // clears its gradients, else the native shared one, else the error backward) with the runtime scalars its fused
    // optimizer update took on the last pass. Falls back to the only variant when the wanted one is not stamped; null
    // plans where none is (before the layer compiles). Running a plan directly skips the layer's per-pass work (events,
    // the pre-forward hook, row-partition host state, the optimizer's scalars for this step), so run the layer once on
    // the same inputs first, and run each plan on its stamping stream.
    // The fusions: what the network fused of each plan, with which the layer runs it (StampedExecutionPlan::runFused);
    // null where it runs as stamped.
    struct StampedPlansForDiagnostics {
        std::shared_ptr<StampedExecutionPlan> forward;
        std::shared_ptr<StampedExecutionPlan> backward;
        std::unordered_map<std::string, float> backward_runtime_scalars;
        std::shared_ptr<const PlanFusion> forward_fusion, backward_fusion;
        // The plan that writes the weights' FP8 copies before a forward, where the layer quantizes them once (once a step
        // in training): part of a step's work, run only when the weights changed.
        std::shared_ptr<StampedExecutionPlan> fp8_weights;
    };
    [[nodiscard]] StampedPlansForDiagnostics stampedPlansForDiagnostics(bool evaluation = false) const;

    // Whether the layer's backward gives the gradient of this input port, of any of its applications: it has an error
    // output there. Known once the port is connected; an inference stamp's has none.
    [[nodiscard]] bool givesInputGradient(uint32_t inputPort) const;

    // Fusing kernels across layers (NetworkKernelFusion, which calls all of these).
    using Pass = LayerPass;
    // The plan application 0 runs in that pass. Null for a layer that has not one application, or no such plan, and for
    // the backward of one that runs kernels of its own beside it (an embedding table's).
    [[nodiscard]] std::shared_ptr<StampedExecutionPlan> planIn(Pass pass) const;
    // The layers that one of the layer's feature outputs goes to (past fanouts).
    [[nodiscard]] std::vector<Layer*> layersReadingFeatureOutput(const Tensor& tensor) const;
    // Those that read a feature tensor which is handed to `next`: itself, or the layers a fanout passes it on to.
    [[nodiscard]] static std::vector<Layer*> layersReadingFeature(Layer* next);
    // Whether any backward of the layer reads the tensor, or may.
    [[nodiscard]] bool backwardMayRead(const Tensor& tensor) const;
    // The layers that one of the backward's gradients of an input goes to: the layer before, and those that one hands it on
    // to unchanged (passesErrorTensorThrough). A fanout that only hands it on is none of them.
    [[nodiscard]] std::vector<Layer*> layersReadingErrorOutput(const Tensor& tensor) const;
    // The same of a gradient that goes to the layer `previous`.
    [[nodiscard]] static std::vector<Layer*> layersReadingGradient(Layer* previous, const Tensor& gradient);
    // Whether each backward ends by filling the gradients it read with NaN (THOR_BACKWARD_POOL_POISON).
    [[nodiscard]] static bool poisonsErrorInputs();
    // From now on the layer runs `plan`, which must be planIn(pass), as `fusion` says (null: as stamped). The layer
    // forgets it when it compiles again.
    void setFusion(Pass pass, const std::shared_ptr<StampedExecutionPlan>& plan, std::shared_ptr<const PlanFusion> fusion);
    // Compiles again now where the next forward() would have to.
    void compileAgainIfPending();
    // Counts what may change planIn(): compiles, and changes of the training variant.
    [[nodiscard]] uint64_t plansGeneration() const { return plansChanged; }
    // Before compile, for the backward tensor pool: whether the forward is one of Thor's direct convolutions, whose
    // gradient of x can be one kernel with the backward of the layer before it; whether it changes how many elements there
    // are (an upsampling, a pooling), whose gradient can be one kernel with the backwards of the layers on both of
    // its sides; whether it is pointwise, as those layers' must be; and whether its gradients come from kernels of
    // cuBLASLt's or cuDNN's, or stages of their own, which are one kernel with nothing after them. Keeps the forward's
    // prepare for compile.
    [[nodiscard]] bool isDirectConvolutionBeforeCompile();
    [[nodiscard]] bool isResamplingBeforeCompile();
    [[nodiscard]] bool isPointwiseBeforeCompile();
    [[nodiscard]] bool makesGradientsInLibraryKernelsBeforeCompile();
    [[nodiscard]] std::string diagnosticLabel();

   protected:

    // Internal specializations may add structural expression inputs whose reserved
    // __thor_* names must never become part of the public CustomLayer port namespace.
    // The ordinary public constructors pass an empty allowlist, so user-declared
    // CustomLayer ports continue to reject every name beginning with "__".
    CustomLayer(DynamicExpression expr,
                std::vector<std::string> inputNames,
                std::vector<std::string> outputNames,
                const TensorPlacement& placement,
                const std::vector<std::shared_ptr<PhysicalParameter>>& parameters,
                bool inferenceOnly,
                int64_t stampedId,
                std::vector<DeclaredOutputDescriptor> declaredOutputDescriptors,
                bool usesBatchValidity,
                bool requiresFullBatch,
                std::vector<bool> inputDimensionsIncludeBatch,
                std::optional<uint32_t> fixedBatchCapacity,
                std::set<std::string> trustedReservedInputNames);

    void compileImpl() override;
    PhysicalParameter::StorageContext buildParameterStorageContext() const override;

    virtual std::vector<uint64_t> batchValidityMaskDimensionsForPrimaryInput(const Tensor& primaryInput) const;

    // Called after this application's expression work has been submitted and
    // before any downstream layer is notified. Ragged-preserving subclasses use
    // this to publish authoritative host row-partition state on new value
    // outputs without synchronizing the device.
    virtual void prepareApplicationOutputsForDownstream(uint32_t applicationIndex) {
        (void)applicationIndex;
    }

    // Specializations that are migrating away from the generic CustomLayer executor
    // can observe the one real forward plan after it has been stamped, without
    // restamping or exposing internal expression values as public layer outputs.
    // The default CustomLayer has no additional forward-plan ownership requirements.
    virtual void onForwardExecutionVariantStamped(uint32_t applicationIndex,
                                                   DynamicExpressionVariantId variantId,
                                                   const std::shared_ptr<StampedExecutionPlan>& forwardPlan,
                                                   bool supportsBackward) {
        (void)applicationIndex;
        (void)variantId;
        (void)forwardPlan;
        (void)supportsBackward;
    }

    // Native specializations can ask CustomLayer's temporary compatibility
    // executor to stamp one combined backward graph. A specialization may also
    // opt into executing that graph as its physical backward implementation.
    // Retained primal tensors are supplied through the same generic
    // ForwardValueRequirement contract as every other flat CustomLayer VJP.
    // The executing form currently requires one physical application so its
    // parameter gradients can overwrite the optimizer-owned buffers directly;
    // this is exactly the public Attention application contract.
    virtual bool wantsNativeSharedBackwardPlan() const { return false; }
    virtual bool executesNativeSharedBackwardPlan() const { return false; }
    virtual void onNativeSharedBackwardExecutionVariantStamped(
        uint32_t applicationIndex,
        DynamicExpressionVariantId variantId,
        const std::shared_ptr<StampedExecutionPlan>& backwardPlan) {
        (void)applicationIndex;
        (void)variantId;
        (void)backwardPlan;
    }

    // generic CustomLayer constructs one combined input+parameter
    // VJP for each backward-capable execution variant, including graph-level
    // conditional variants.
    // The retained build is the source for the executable shared plan and also
    // lets focused structural tests inspect the exact combined derivative DAG
    // without exposing it as a public layer API. The same ownership model applies to flat and conditional variants.
    virtual void onGenericSharedBackwardBuildCreated(
        uint32_t applicationIndex,
        DynamicExpressionVariantId variantId,
        const BackwardBuildResult& backwardBuild,
        const GradientAccumulationTargets& accumulateWrtNames) {
        (void)applicationIndex;
        (void)variantId;
        (void)backwardBuild;
        (void)accumulateWrtNames;
    }

    // Generic shared-backward stamping hook. The hook remains useful for structural
    // tests and specialization diagnostics.
    virtual void onGenericSharedBackwardExecutionVariantStamped(
        uint32_t applicationIndex,
        DynamicExpressionVariantId variantId,
        const std::shared_ptr<StampedExecutionPlan>& backwardPlan,
        const GradientAccumulationTargets& accumulateWrtNames) {
        (void)applicationIndex;
        (void)variantId;
        (void)backwardPlan;
        (void)accumulateWrtNames;
    }

    void propagateApplicationRowPartitionHostState(uint32_t applicationIndex, uint32_t sourceInputPort);
    void pruneUpstreamErrorOutputsForApplication(uint32_t applicationIndex);
    void setActiveTrainingExecutionVariant(DynamicExpressionVariantId variantId);
    [[nodiscard]] DynamicExpressionVariantId getActiveTrainingExecutionVariant() const {
        return activeTrainingVariantId;
    }

   private:
    struct FusedCustomLossGradient {
        Tensor predictionsTensor;
        Tensor labelsTensor;
        DynamicExpression gradientExpression;
        std::string predictionsName;
        std::string labelsName;
        std::string gradientName;
        Tensor batchValidityMask;
        std::string batchValidityMaskName;
        std::string fusedLabelsInputName;
        std::string fusedBatchValidityMaskInputName;
        Loss* ownerLoss = nullptr;
    };

    struct FusedOptimizerRuntimeScalarBinding {
        std::string parameterName;
        std::shared_ptr<Optimizer> optimizer;
        std::string namePrefix;
    };

    // A trainable parameter that is the table of an EMBEDDING_LOOKUP in the layer's expression. It trains as an
    // Embedding layer's weights do: AutoDiff routes the lookup's gradient (AutoDiff.h, EmbeddingTableGradientRoute) to
    // Thor's embedding backward, which reduces the gradient rows by index and applies the optimizer's update to the
    // rows hit. No dense [vocabulary_size, embedding_dim] gradient is built, and the optimizer has no dense buffer.
    struct EmbeddingTableTraining {
        std::string parameterName;
        std::shared_ptr<EmbeddingTableBackward> backward;
        // The lookup's gradient is one of the application's error inputs itself (the lookup is a layer output), not
        // an output of the backward plan. Where the backward tensor pool shares that error input, the application's
        // compute stream waits for the embedding backward's read before its completion event (see backward()).
        bool readsErrorInput = false;
        uint64_t errorInputTensorId = 0;
        // The lookup gradient when the backward plan writes it; kept with the route so the plan's output stays alive.
        std::optional<Tensor> lookupGradient;
        bool launchedThisPass = false;
        Event lookupGradientReadyEvent;  // readsErrorInput: the error input is ready on the compute stream
        Event doneEvent;                 // readsErrorInput, pooled: the embedding backward has read it
        // The embedding backward's logical bytes for a whole batch (embeddingTableBackwardLogicalBytes), and the
        // indices' leading extent, the batch they scale with.
        uint64_t logicalByteCount = 0;
        uint64_t logicalBatchExtent = 0;
    };

    struct StampedExecutionVariant {
        std::shared_ptr<StampedExecutionPlan> forward;
        std::shared_ptr<StampedExecutionPlan> backwardError;
        std::shared_ptr<StampedExecutionPlan> nativeSharedBackward;

        // executable generic shared-backward plans are the sole
        // runtime owner for generic trainable variants, including conditionals.
        // The clear plan writes dInput plus every materialized trainable parameter
        // gradient; the accumulate plan overwrites dInput while accumulating only
        // active parameter gradients. Conditional AutoDiff preserves these
        // terminal contracts independently in each selected branch.
        std::shared_ptr<StampedExecutionPlan> genericSharedBackwardClear;
        std::shared_ptr<StampedExecutionPlan> genericSharedBackwardAccumulate;

        // Keep the production builds alongside the stamped plans so structural
        // tests can inspect the exact derivative ownership/accumulation contract.
        std::optional<BackwardBuildResult> genericSharedBackwardClearBuild;
        std::optional<BackwardBuildResult> genericSharedBackwardAccumulateBuild;
        GradientAccumulationTargets genericSharedBackwardAccumulateWrtNames;

        // The embedding tables this variant's backward trains (one per routed table parameter).
        std::vector<EmbeddingTableTraining> embeddingTableTrainings;

        std::unordered_set<std::string> optimizerUpdateFusedParameterNames;
        // Logical model-work accounting excludes optimizer updates and parameter
        // constraints even when they are physically grafted into the shared
        // backward execution plan. These are the fixed-shape logical work
        // counts of those grafted optimizer/constraint expressions, captured
        // once at compile time and subtracted from the fused plan's logical
        // model-work counts.
        uint64_t fusedOptimizerLogicalFlopCount = 0;
        uint64_t fusedOptimizerLogicalByteCount = 0;
        std::unordered_set<std::string> activeParameterTargetNames;
        std::vector<FusedOptimizerRuntimeScalarBinding> fusedOptimizerRuntimeScalarBindings;
        std::unordered_map<std::string, float> fusedOptimizerRuntimeScalars;

#ifdef THOR_DEBUG
        uint64_t genericSharedBackwardClearExecutionCount = 0;
        uint64_t genericSharedBackwardAccumulateExecutionCount = 0;
#endif

        std::function<void(Stream&)> preForwardHook;
        bool supportsBackward = false;
    };

    struct ApplicationState {
        std::set<unsigned long> allForwardInputTensorIds;
        std::set<unsigned long> stillWaitingForForwardInputTensorIds;
        std::set<unsigned long> allBackwardErrorInputTensorIds;
        std::set<unsigned long> stillWaitingForBackwardErrorInputTensorIds;

        bool forwardRanThisPass = false;
        bool backwardRanThisPass = false;
        bool backwardGradientPatternCompiled = false;

        std::set<unsigned long> expectedBackwardErrorInputTensorIds;
        std::unordered_map<std::string, std::string> upstreamInputNamesByOutput;
        std::unordered_map<std::string, FusedCustomLossGradient> fusedCustomLossGradientsByOutput;
        std::unordered_set<std::string> upstreamOutputNames;

        std::shared_ptr<PreparedDynamicExpression> forwardPrepared;
        std::unordered_map<DynamicExpressionVariantId, StampedExecutionVariant> stampedVariants;
        std::optional<DynamicExpressionVariantId> evaluationVariantId;
        std::optional<DynamicExpressionVariantId> forwardVariantThisPass;
        // Validation/inference and forward-only applications clear
        // forwardVariantThisPass immediately after emitting their outputs because
        // no backward pass will drain that state.  Keep only the variant id that
        // actually ran so post-submit logical-work telemetry can still account the
        // submitted forward rather than falling back to the primary variant.
        // Training applications do not write this field on the hot path; their
        // forwardVariantThisPass remains authoritative through backward.
        std::optional<DynamicExpressionVariantId> lastForwardOnlyVariantForLogicalWorkAccounting;

        std::unordered_map<std::string, Tensor> forwardInputsByName;
        std::unordered_map<std::string, Tensor> forwardOutputsByName;
        Tensor batchValidityMask;
        BatchValidityMaskWritten batchValidityMaskWritten;
        uint32_t currentValidExampleCount = 0;
        bool batchCardinalitySet = false;
        // Resolved at graph connection, never recomputed from packed values
        // or allocated during a forward/backward call.
        std::optional<uint32_t> packedRaggedPhysicalBatchCapacity;
        std::unordered_map<std::string, Tensor> backwardAdditionalInputsByName;
        std::unordered_map<std::string, Tensor> backwardInputGradOutputsByName;

        // Recurring synchronization edges owned by this application. These are
        // re-recorded every pass rather than allocating a fresh CUDA event.
        std::vector<Event> forwardInputReadyEvents;
        Event backwardErrorReadyEvent;

    };

    struct DecodedConnection {
        uint32_t applicationIndex;
        uint32_t portIndex;
    };

    static void validatePortNames(const std::vector<std::string>& names,
                                  const std::string& what,
                                  const std::set<std::string>& trustedReservedNames = {});

    uint32_t inputFlatIndex(uint32_t applicationIndex, uint32_t inputPortIndex) const;
    uint32_t outputFlatIndex(uint32_t applicationIndex, uint32_t outputPortIndex) const;
    DecodedConnection decodeInputConnectionType(int connectionType) const;
    DecodedConnection decodeOutputConnectionType(int connectionType) const;

    uint32_t primaryInputFlatIndex(uint32_t applicationIndex) const;
    Stream& computeStream(uint32_t applicationIndex);
    const Stream& computeStream(uint32_t applicationIndex) const;
    Stream& computeStream();
    const Stream& computeStream() const;

    void ensureApplicationStorageAllocated(uint32_t applicationIndex);
    void ensurePortStorageAllocated();
    bool applicationHasAllInputPortsConnected(uint32_t applicationIndex) const;
    void requireApplicationInputInterfaceConnected(uint32_t applicationIndex) const;
    void clearForwardArrivalBookkeeping(uint32_t applicationIndex);
    void clearForwardArrivalBookkeeping();
    void clearBackwardArrivalBookkeeping(uint32_t applicationIndex);
    void clearBackwardArrivalBookkeeping();
    bool applicationHasAnyDownstreamBackprop(uint32_t applicationIndex) const;
    bool hasTrainableParameterRequiringDownstreamError();
    bool hasConnectedUpstreamErrorOutput() const;
    void recordEffectiveParameterBatchSizeForApplication(uint32_t applicationIndex, uint32_t batchSize);
    bool canFuseOptimizerUpdatesForApplication(uint32_t applicationIndex) const;
    // Finds the trainable parameters that are an EMBEDDING_LOOKUP's table in the application's expression
    // (embeddingTableParameterNames).
    void findEmbeddingTableParameters(uint32_t applicationIndex);
    // What the embedding-table route covers so far; anything else is refused by name.
    void requireEmbeddingTableRouteSupport(uint32_t applicationIndex);
    bool applicationHasConditionalBackwardVariant(uint32_t applicationIndex) const;
    bool applicationHasFusedCustomLossGradient(uint32_t applicationIndex) const;
    StampedExecutionVariant& stampedVariant(uint32_t applicationIndex, DynamicExpressionVariantId variantId);
    const StampedExecutionVariant& stampedVariant(uint32_t applicationIndex, DynamicExpressionVariantId variantId) const;
    StampedExecutionVariant& backwardVariantForApplication(uint32_t applicationIndex);
    const StampedExecutionVariant& backwardVariantForApplication(uint32_t applicationIndex) const;
    BackwardBuildResult buildBackwardOutputsForApplication(
        uint32_t applicationIndex,
        DynamicExpressionVariantId variantId,
        const std::vector<std::string>& wrtNames,
        bool accumulateGradOutputs);
    BackwardBuildResult buildBackwardOutputsForApplication(
        uint32_t applicationIndex,
        DynamicExpressionVariantId variantId,
        const std::vector<std::string>& wrtNames,
        const GradientAccumulationTargets& accumulateWrtNames);
    BackwardBuildResult buildBackwardOutputsForApplicationImpl(
        uint32_t applicationIndex,
        DynamicExpressionVariantId variantId,
        const std::vector<std::string>& wrtNames,
        const GradientAccumulationTargets& accumulateWrtNames);
    // Input gradients of one value that one tensor holds (identity or equal-gradient sharing) are one output in that
    // tensor, not outputs that need storage of their own: their distinct-storage contract is cleared, so the stamp
    // writes the value once. Gradients of one value in different tensors keep it: the planner then has their launch
    // store the value into each (ExecutionPlanner, addStoreToPendingTerminalGroup).
    void releaseDistinctStorageOfSharedInputGradients(PhysicalOutputs& outputs, uint32_t applicationIndex) const;
    std::shared_ptr<StampedExecutionPlan> stampBackwardForApplication(
        uint32_t applicationIndex,
        DynamicExpressionVariantId variantId,
        const BackwardBuildResult& backwardBuild,
        bool accumulateGradOutputs,
        const PreparedDynamicExpression::TensorMap& preallocatedGradOutputs,
        Stream& runStream);
    std::shared_ptr<StampedExecutionPlan> buildGenericSharedBackwardWithFusedOptimizerPlan(
        uint32_t applicationIndex,
        DynamicExpressionVariantId variantId,
        const BackwardBuildResult& sharedBackwardBuild,
        const std::vector<std::string>& fusedParameterTargets,
        const PreparedDynamicExpression::TensorMap& ordinaryPreallocatedOutputs,
        const std::unordered_map<std::string, Tensor>& optimizerUpdateInputs,
        Stream& runStream);
    const std::unordered_map<std::string, float>& updateFusedOptimizerRuntimeScalars(
        uint32_t applicationIndex, DynamicExpressionVariantId variantId, uint32_t batchSize);
    uint64_t batchSizeForFlopEstimate() const;

    PreparedDynamicExpression::TensorMap buildForwardInputs(uint32_t applicationIndex);
    PreparedDynamicExpression::TensorMap buildForwardOutputs(uint32_t applicationIndex) const;
    PreparedDynamicExpression::TensorMap buildBackwardAdditionalInputs(uint32_t applicationIndex) const;
    PreparedDynamicExpression::TensorMap buildBackwardInputGradOutputs(uint32_t applicationIndex) const;

    std::optional<Tensor> inferFeatureOutputTensor(uint32_t applicationIndex, uint32_t outputPortIndex);
    // forwardInputs: the declared inputs' tensors by name, which prepared was built from.
    void validatePreparedExpressionInputs(const PreparedDynamicExpression& prepared,
                                          const PreparedDynamicExpression::TensorMap& forwardInputs);
    void validateStampedOutputNames(const StampedExecutionPlan& stamped, const std::vector<std::string>& expectedNames, const char* phase);
    void synchronizeComputeStreamForForwardInputs(uint32_t applicationIndex);
    // inNetwork: called by forward(), where the layers' fused kernels run (setFusion).
    void computeFeatureOutForPass(uint32_t connectionNumber, bool validationPass, bool inNetwork);

    std::string errorInputNameForOutput(uint32_t outputPortIndex) const;
    std::string errorOutputNameForInput(uint32_t inputPortIndex) const;

   private:
    DynamicExpression layerDefinitionExpression;
    bool batchValidityMaskEnabled = false;
    bool fullBatchRequired = false;
    std::vector<std::string> inputNames;
    std::vector<std::string> outputNames;
    std::vector<DeclaredOutputDescriptor> declaredOutputDescriptors;
    std::vector<bool> inputDimensionsIncludeBatch;
    std::optional<uint32_t> fixedBatchCapacity;

    std::string customLayerName = "UnnamedType";
    DynamicExpressionVariantId activeTrainingVariantId = kPrimaryDynamicExpressionVariant;

    std::vector<PackedRowsInputPort> packedRowsInputPorts;

    // The trainable parameters that are an EMBEDDING_LOOKUP's table (EmbeddingTableTraining). Their optimizers are not
    // compiled the dense way.
    std::unordered_set<std::string> embeddingTableParameterNames;

    // The compiled plans no longer match the layer (an error input was replaced or a loss gradient registered after
    // compile): the next forward compiles again first. compileImpl() clears it.
    bool recompileBeforeNextForward = false;

    struct Fusion {
        std::shared_ptr<StampedExecutionPlan> plan;
        std::shared_ptr<const PlanFusion> fusion;
    };
    std::map<Pass, Fusion> fusions;
    uint64_t plansChanged = 0;
    // Runs a plan as the pass's fusion says where that is the plan's, else as stamped.
    void runInPass(Pass pass, const std::shared_ptr<StampedExecutionPlan>& plan, const std::unordered_map<std::string, float>& runtimeScalars = {});
    // The expression of each variant of the forward, prepared as compile will. Empty where one is conditional, or the
    // layer cannot be looked at before compile.
    std::vector<std::shared_ptr<const PhysicalExpression>> forwardExpressionsBeforeCompile();
    // Whether a node of those passes `test`.
    bool hasForwardNodeBeforeCompile(const std::function<bool(const ExprNode&)>& test);

    bool clearGradientFirstThisBackwardPass = false;

    // Application whose parameter-gradient contribution was most recently
    // enqueued in the current backward pass. The referenced application's
    // backwardErrorReadyEvent is also the cross-stream ordering edge for the
    // next contribution. Reset at the start/end of every backward pass.
    std::optional<uint32_t> lastParameterGradientContributionApplicationThisPass;

    uint32_t numBackwardApplications = 0;
    uint32_t numBackwardApplicationsCompletedThisPass = 0;
    std::unordered_map<std::string, uint64_t> effectiveBatchSizeByParameterName;
    Event fusedLossConsumersDoneEvent;

    std::unordered_map<std::string, uint32_t> inputNameToPort;
    std::unordered_map<std::string, uint32_t> outputNameToPort;

    std::vector<ApplicationState> applications;

    std::unordered_map<uint32_t, FusedCustomLossGradient> fusedCustomLossGradientByOutputFlatIndex;

    std::vector<std::optional<Tensor>> featureInputsConnectedForPorts;
    std::vector<std::optional<Tensor>> featureOutputsConnectedForPorts;
    std::vector<std::optional<Tensor>> errorInputsConnectedForPorts;
    std::vector<std::optional<Tensor>> errorOutputsConnectedForPorts;

    // Identity gradients shared by shareIdentityGradientsBeforeCompile: input flat index -> output flat index whose
    // error input is that input's error output too.
    std::map<uint32_t, uint32_t> identityGradientOutputFlatByInputFlat;
    // The forward prepare shareIdentityGradientsBeforeCompile made (application 0), with the tensors it was made from;
    // compileImpl takes it when they are still the layer's.
    std::shared_ptr<PreparedDynamicExpression> preparedBeforeCompile;
    PreparedDynamicExpression::TensorMap preparedBeforeCompileInputs;
    PreparedDynamicExpression::TensorMap preparedBeforeCompileOutputs;
    // backwardsBeforeCompile's, kept for the steps of one share.
    std::optional<std::vector<PhysicalOutputs>> backwardsBeforeCompileKept;
    void stopSharingIdentityGradientOfInput(uint32_t inputFlat);
    // Error inputs (output flat indices) another layer reads too (errorInputIsReadByOtherLayers): never poisoned.
    std::set<uint32_t> errorInputFlatsReadByOtherLayers;
    std::set<uint64_t> errorInputIdsToWriteOver;  // errorInputMayBeWrittenOver
    // Tells the plan that is stamped next which of its inputs these are.
    void letBackwardWriteOverErrorInputs(uint32_t applicationIndex, const PhysicalOutputs& backwardOutputs, ScopedPlanTemporaries& planTemporaries) const;

    // FP8 block copies (shareFp8BlockCopiesBeforeCompile): which copies this layer stores of its outputs, by output
    // name, and reads of its inputs as stored, by input name; the copies themselves are on the edge's tensor. The
    // layer's expression carries a build transform (installed with the state) that adds them to every build: the stored
    // as outputs (written into the tensor's copies), the read as inputs.
    struct Fp8BlockCopyState {
        struct Edge {
            Tensor tensor;
            std::set<Fp8BlockCopyKey> copies;
        };
        std::map<std::string, Edge> stored;
        std::map<std::string, Edge> read;
        // Outputs the forward does not write (no layer reads their values).
        std::set<std::string> unwritten;
        // The backward's (shareFp8BlockGradientCopiesBeforeCompile): the copies it stores of its input gradients, by the
        // backward's output name (errorOutputNameForInput), and reads of its incoming gradients, by the backward's input
        // name (errorInputNameForOutput); the input gradients it does not write; and the incoming gradients whose layer
        // does not write them, which this backward must read only through their copies.
        std::map<std::string, Edge> gradient_stored;
        std::map<std::string, Edge> gradient_read;
        std::set<std::string> gradient_unwritten;
        std::set<std::string> gradient_read_only_through_copies;
    };
    std::shared_ptr<Fp8BlockCopyState> fp8BlockCopies;
    Fp8BlockCopyState& fp8BlockCopyState();
    using Fp8BlockCopyNote = std::function<void(CustomLayer*, const std::string&)>;
    // The parameters this layer quantizes once (quantizeFp8WeightsOnceBeforeCompile), in inference and in training: each
    // one's copies (in training, the backward's too), the plan that writes them all, the values generation each was last
    // quantized at, and the count of this layer's weight updates (fp8WeightUpdates) they were last quantized at.
    struct Fp8WeightCopies {
        struct Parameter {
            std::shared_ptr<PhysicalParameter> parameter;
            std::set<Fp8BlockCopyKey> copies;
            std::optional<uint64_t> quantizedGeneration;
        };
        std::map<std::string, Parameter> parameters;
        std::shared_ptr<StampedExecutionPlan> plan;
        std::optional<uint64_t> quantizedAtUpdate;
    };
    std::shared_ptr<Fp8WeightCopies> fp8WeightCopies;
    uint64_t fp8WeightQuantizations = 0;
    // The passes in which this layer's optimizer updated its weights (fused into the backward or applied after it).
    uint64_t fp8WeightUpdates = 0;
    // This layer's part of quantizeFp8WeightsOnceBeforeCompile: how many of its parameters it quantizes once.
    uint32_t quantizeFp8WeightsOnceBeforeCompile(const Fp8BlockCopyNote& note);
    // Stamps the plan that writes the weights' copies (end of compileImpl).
    void stampFp8WeightQuantization();
    // An inference-only layer's FP8 convolutions (Fp8ConvolutionStage.h) that read a parameter as their filter: each one
    // quantizes it once, and again after the parameter's values change, as the weights' copies above are. End of
    // compileImpl; THOR_FP8_WEIGHT_COPIES=0 turns both off. A filter that is a derived input (derivedInputs) is kept the
    // same way, and quantized again after it is written: `parameter` is then nullptr and the generation is
    // derivedInputRefreshes.
    struct KeptFp8Filter {
        std::shared_ptr<PhysicalParameter> parameter;
        std::shared_ptr<StampedExecutionPlan> plan;  // holds the stage
        const StampedFp8Convolution* convolution = nullptr;
        std::optional<uint64_t> quantizedGeneration;
    };
    std::vector<KeptFp8Filter> keptFp8Filters;
    void keepFp8ConvolutionFilters();
    // Runs that plan, on the forward's stream, when a quantized parameter's values changed since it last ran.
    void quantizeFp8WeightsIfChanged();
    // setDerivedInputs, and how many times a forward has written them.
    std::shared_ptr<DerivedInputs> derivedInputs;
    uint64_t derivedInputRefreshes = 0;
    // The copies this layer's expression reads of each input port, by port (application 0, one application only). Keeps
    // its forward prepare for compile (preparedBeforeCompile). `refusal` says why there are none, where it matters.
    std::map<uint32_t, std::set<Fp8BlockCopyKey>> fp8BlockCopyRequestsBeforeCompile(std::string& refusal);
    // Stores the copies asked of this layer's output tensors on them.
    void grantRequestedFp8BlockCopiesBeforeCompile(const Fp8BlockCopyNote& note);
    // Stores `copies` of output port outputPort (application 0) on its tensor; returns why not, or nothing.
    std::string grantFp8BlockCopiesBeforeCompile(uint32_t outputPort, const std::set<Fp8BlockCopyKey>& copies);
    void readFp8BlockCopiesBeforeCompile(uint32_t inputPort, const std::set<Fp8BlockCopyKey>& copies);
    // Whether this layer reads input port inputPort only through the copies it reads off its tensor, in every variant.
    bool readsFp8BlockInputOnlyThroughCopiesBeforeCompile(uint32_t inputPort);
    // Whether this layer reads `tensor` (an input of one or more of its ports) only through its copies.
    bool readsTensorOnlyThroughFp8BlockCopiesBeforeCompile(const Tensor& tensor);
    // Leaves unwritten each output it stores copies of whose values no layer reads.
    void leaveOutputsOnlyReadAsFp8CopiesUnwrittenBeforeCompile(const Fp8BlockCopyNote& note);
    // The forward's output tensors that its plan writes (forwardOutputsByName less the unwritten).
    PreparedDynamicExpression::TensorMap writtenForwardOutputs(const PreparedDynamicExpression::TensorMap& outputs) const;
    // The forward plan's outputs: the layer's, and the copies it stores.
    std::vector<std::string> forwardPlanOutputNames() const;
    // The gradients' copies (shareFp8BlockGradientCopiesBeforeCompile). Why this layer takes part in none, or nothing.
    std::string whyNoFp8BlockGradientCopiesBeforeCompile();
    // The backward built from the prepared forward, as compile builds it (buildBackwardOutputsForApplication's
    // differentiation, without its storage contracts), for each execution variant.
    std::vector<PhysicalOutputs> backwardsBeforeCompile();
    // The copies this layer's backward reads of each incoming gradient, by output port.
    std::map<uint32_t, std::set<Fp8BlockCopyKey>> fp8BlockGradientCopyRequestsBeforeCompile(std::string& refusal);
    // Stores the copies asked of this layer's input gradients on their tensors.
    void grantRequestedFp8BlockGradientCopiesBeforeCompile(const Fp8BlockCopyNote& note);
    void readFp8BlockGradientCopiesBeforeCompile(uint32_t outputPort, const std::set<Fp8BlockCopyKey>& copies);
    // Whether this layer's backward reads `gradient` (an incoming gradient of one or more of its ports) only through its
    // copies.
    bool readsGradientOnlyThroughFp8BlockCopiesBeforeCompile(const Tensor& gradient);
    // Leaves unwritten each input gradient it stores copies of whose values no layer reads, and tells its readers.
    void leaveGradientsOnlyReadAsFp8CopiesUnwrittenBeforeCompile(const Fp8BlockCopyNote& note);
    // The gradients' copies in a backward built for compile: read, stored, and the gradients not written.
    void applyFp8BlockGradientCopies(PhysicalOutputs& backward) const;
    // The copies of incoming gradients its backward reads, as inputs of the backward plans.
    void addFp8BlockGradientCopyInputs(PreparedDynamicExpression::TensorMap& inputs) const;
};

}  // namespace ThorImplementation

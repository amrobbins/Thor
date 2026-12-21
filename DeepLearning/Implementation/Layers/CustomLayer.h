#pragma once

#include <optional>
#include "DeepLearning/Api/BatchValidity.h"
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
    // Returns how many inputs now share.
    uint32_t shareEqualGradientsBeforeCompile();
    // FP8 block copies (2349, 2353). After every edge is connected, before compile and before identity-gradient
    // sharing, over the network's expression layers:
    //   1. Request. A layer whose block-scaled FP8 matmuls read an input (quantizeFp8Blocks of the input itself) asks
    //      for the copies it reads on the input's tensor (Tensor::requestFp8BlockCopies; Fp8BlockCopies.h: along the
    //      rows for a forward GEMM, down the columns for a weight gradient its recipe runs FP8). The tensor joins the
    //      requests of all its readers.
    //   2. Grant. The layer computing a tensor stores what was asked of it beside the tensor, on the tensor
    //      (Tensor::setFp8BlockCopy; each copy carries its scales), as outputs of its forward: one store kernel, which
    //      computes the output too where its producer is pointwise. A layer that cannot leaves its readers quantizing
    //      for themselves: one not an expression layer, compiled, with more than one application, with a conditional
    //      expression, or whose output is not a dense float matrix [rows, columns].
    //   3. Read. Each reader reads the copies it asked for off its input's tensor (StoredFp8Blocks) and quantizes
    //      nothing it was given.
    //   4. Prune. The layers reading a tensor's values are counted: every layer the tensor reaches (through fanouts)
    //      but an expression layer that reads it only through the copies (forward, and in training the gradient GEMM
    //      that reads it, both FP8 on stored copies: fp8BlockInputReadOnlyThroughCopies). With none, the computing
    //      layer's forward does not write the tensor (PhysicalOutputs::forward_unwritten_outputs): its gradient still
    //      flows back through it, and a backward that needs its value retains it as any retained value.
    // Returns how many inputs now read stored copies. THOR_EXPRESSION_PLAN_AUDIT reports each request and its outcome.
    static uint32_t shareFp8BlockCopiesBeforeCompile(const std::vector<CustomLayer*>& layers);
    // In inference-only layers, before they compile: a parameter that the layer's block-scaled FP8 GEMMs read only
    // quantized (FullyConnected's weights) is quantized once, not every batch. Its copies go on the parameter's own tensor
    // and the forward reads them, as it reads copies a producing layer stores. A plan of its own writes them before the
    // first forward, and again only when the parameter's values have changed since (PhysicalParameter::
    // getValuesGeneration: initialization, and PlacedNetwork's copies and loads of training state). Returns how many
    // parameters are quantized once. THOR_EXPRESSION_PLAN_AUDIT reports each.
    static uint32_t quantizeFp8WeightsOnceBeforeCompile(const std::vector<CustomLayer*>& layers);
    // How many times this layer has quantized its weights (quantizeFp8WeightsOnceBeforeCompile), for tests and diagnostics.
    [[nodiscard]] uint64_t fp8WeightQuantizationsForDiagnostics() const { return fp8WeightQuantizations; }
    bool passesErrorTensorThrough(const Tensor& errorTensor) const override;
    void errorInputIsReadByOtherLayers(const Tensor& errorInput) override;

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
    struct StampedPlansForDiagnostics {
        std::shared_ptr<StampedExecutionPlan> forward;
        std::shared_ptr<StampedExecutionPlan> backward;
        std::unordered_map<std::string, float> backward_runtime_scalars;
    };
    [[nodiscard]] StampedPlansForDiagnostics stampedPlansForDiagnostics(bool evaluation = false) const;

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
    void computeFeatureOutForPass(uint32_t connectionNumber, bool validationPass);
    std::string diagnosticLabel();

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
    void stopSharingIdentityGradientOfInput(uint32_t inputFlat);
    // Error inputs (output flat indices) another layer reads too (errorInputIsReadByOtherLayers): never poisoned.
    std::set<uint32_t> errorInputFlatsReadByOtherLayers;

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
    };
    std::shared_ptr<Fp8BlockCopyState> fp8BlockCopies;
    Fp8BlockCopyState& fp8BlockCopyState();
    using Fp8BlockCopyNote = std::function<void(CustomLayer*, const std::string&)>;
    // The parameters this inference-only layer quantizes once (quantizeFp8WeightsOnceBeforeCompile): each one's copies,
    // the plan that writes them all, and the values generation each was last quantized at.
    struct Fp8WeightCopies {
        struct Parameter {
            std::shared_ptr<PhysicalParameter> parameter;
            std::set<Fp8BlockCopyKey> copies;
            std::optional<uint64_t> quantizedGeneration;
        };
        std::map<std::string, Parameter> parameters;
        std::shared_ptr<StampedExecutionPlan> plan;
    };
    std::shared_ptr<Fp8WeightCopies> fp8WeightCopies;
    uint64_t fp8WeightQuantizations = 0;
    // This layer's part of quantizeFp8WeightsOnceBeforeCompile: how many of its parameters it quantizes once.
    uint32_t quantizeFp8WeightsOnceBeforeCompile(const Fp8BlockCopyNote& note);
    // Stamps the plan that writes the weights' copies (end of compileImpl).
    void stampFp8WeightQuantization();
    // Runs that plan, on the forward's stream, when a quantized parameter's values changed since it last ran.
    void quantizeFp8WeightsIfChanged();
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
};

}  // namespace ThorImplementation

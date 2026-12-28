#pragma once

#include "DeepLearning/Api/Layers/Layer.h"
#include "DeepLearning/Api/Layers/Metrics/MetricAggregation.h"
#include "DeepLearning/Api/Layers/Learning/TrainableLayer.h"
#include "DeepLearning/Api/Layers/Loss/Loss.h"
#include "DeepLearning/Api/Layers/Metrics/Metric.h"
#include "DeepLearning/Api/Layers/MultiConnectionLayer.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/Stub.h"
#include "DeepLearning/Api/Optimizers/Optimizer.h"
#include "DeepLearning/Api/Parameter/ParameterReference.h"
#include "DeepLearning/Api/Parameter/BoundParameter.h"
#include "DeepLearning/Api/Tensor/Tensor.h"
#include "DeepLearning/Api/Tensor/RaggedTensor.h"
#include "Utilities/Expression/CudaKernelSecurity.h"
#include "Utilities/TensorOperations/Reduction/ReductionTuningDepth.h"

#include "DeepLearning/Implementation/Layers/Layer.h"
#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Layers/Metric.h"
#include "DeepLearning/Implementation/Layers/MultiConnectionLayer.h"
#include "DeepLearning/Implementation/Layers/TrainableLayer.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Implementation/Layers/Utility/TensorFanout.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"

#include "Utilities/TarFile/TarReader.h"
#include "Utilities/TarFile/TarWriter.h"

#include <deque>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "omp.h"

// Design note: a layer fed by several inputs is one layer with one set of weights, and a cycle through a layer is
// allowed unless that layer needs all of its inputs before it drives its output (a deadlock cycle; see Network.cpp). A
// TensorFlow-like API, where each input connection returns its own output tensor, has been considered.

#include "DeepLearning/Api/Network/StampedNetwork.h"
#include <optional>

namespace Thor {

struct NetworkLossReference {
    std::string lossName{};
    std::string predictionOutputName{};
    std::string targetInputName{};
    std::optional<std::string> weightInputName{};
    // Canonically sorted logical external input boundary of the exposed loss
    // report in the training graph. This includes labels, weights, thresholds,
    // masks, and any other auxiliary inputs required by custom loss wiring.
    std::vector<std::string> requiredInputNames{};
    std::string lossLayerType{};
    double lossWeight = 1.0;
    std::optional<double> quantile{};
    // The prediction output is the loss's own probabilities output (a fused cross-entropy loss whose probabilities are
    // exposed): a composed evaluator averages the members' probabilities and gives the cloned loss log(max(p, floor))
    // as its logits, which is the cross-entropy of the averaged probabilities. Otherwise the prediction output is
    // upstream of the loss (its logits, for those losses) and the cloned loss reads the averaged output itself.
    bool predictionsAreLossProbabilities = false;
};

struct NetworkMetricReference {
    std::string metricName{};
    // Prediction NetworkOutputs that form the metric's semantic model boundary.
    // A simple metric normally has one; composed metrics may depend on several
    // independently averaged ensemble outputs.
    std::vector<std::string> predictionOutputNames{};
    // Backward-compatible convenience alias populated only for the single-output
    // case. New composed-evaluation code should use predictionOutputNames.
    std::string predictionOutputName{};
    // Label input used by label-aware metrics such as Accuracy/LossMetric.
    std::optional<std::string> targetInputName{};
    // Input source used by simple source-only metrics such as Mean(labels).
    // More complex input-derived sources may have no single semantic remap point;
    // requiredInputNames still records their external dependency boundary.
    std::optional<std::string> inputSourceName{};
    // Canonically sorted logical external input boundary of the exposed metric
    // report in the training graph. This is the authoritative dependency contract
    // used by composed evaluators; the fields above identify semantic remap points.
    std::vector<std::string> requiredInputNames{};
    std::string metricLayerType{};
    MetricAggregation aggregation = MetricAggregation::MEAN_BY_EXAMPLE;
};

struct NetworkTrainingValidationSnapshot {
    std::vector<NetworkLossReference> reportableLosses{};
    std::vector<NetworkMetricReference> reportableMetrics{};
};

class ApiTensorRemap {
   public:
    void map(const Tensor& sourceTensor, const Tensor& destinationTensor);
    [[nodiscard]] bool contains(const Tensor& sourceTensor) const;
    [[nodiscard]] Tensor get(const Tensor& sourceTensor) const;
    [[nodiscard]] const std::map<uint64_t, Tensor>& entriesBySourceOriginalId() const { return destinationTensorBySourceOriginalId; }

   private:
    std::map<uint64_t, Tensor> destinationTensorBySourceOriginalId;
};

struct ApiSubgraphCloneOptions {
    std::string namePrefix;
    bool inferenceOnly = true;
    bool cloneTrainableParameters = true;
};

struct ApiSubgraphCloneResult {
    std::map<std::string, Tensor> outputTensorsByName;
    std::map<uint64_t, Tensor> clonedTensorBySourceOriginalId;
};

class PlacedNetwork;
class NetworkInput;

struct RaggedNetworkInputReference {
    std::string name;
    std::string valuesInputName;
    // Null for a partition-owning boundary. Shared-partition inputs name the
    // logical RaggedNetworkInput that owns the row partition.
    std::optional<std::string> partitionInputName;
    RaggedTensor raggedTensor;

    bool operator==(const RaggedNetworkInputReference&) const = default;
};

struct RaggedNetworkOutputReference {
    std::string name;
    std::string valuesOutputName;
    RaggedTensor raggedTensor;

    bool operator==(const RaggedNetworkOutputReference&) const = default;
};

class Network {
   public:
    enum class StatusCode {
        SUCCESS = 0,
        FLOATING_INPUT,
        DANGLING_OUTPUT,
        GPU_OUT_OF_MEMORY,
        DUPLICATE_NAMED_NETWORK_INPUT,
        DUPLICATE_NAMED_NETWORK_OUTPUT,
        DEADLOCK_CYCLE
    };

    struct GraphValidationIssue {
        StatusCode status = StatusCode::SUCCESS;
        std::string summary{};
        std::string detail{};
    };

    Network(std::string networkName) : networkName(networkName), frozen(false) {}
    virtual ~Network() = default;

    virtual std::string statusCodeToString(StatusCode statusCode);
    // evaluateGraph() records one structured issue containing all problems found
    // by the failing validation pass. A successful validation clears it.
    [[nodiscard]] std::optional<GraphValidationIssue> getLastGraphValidationIssue() const { return lastGraphValidationIssue; }
    [[nodiscard]] std::string getLastGraphValidationError() const;

    // Returns once every stamp's parameters and optimizer state are initialized, so a batch can be submitted at once.
    virtual std::shared_ptr<PlacedNetwork> place(uint32_t batchSize,
                                                 bool inferenceOnly = false,
                                                 std::vector<int32_t> forcedDevices = std::vector<int32_t>(),
                                                 uint32_t forcedNumStampsPerGpu = 0,
                                                 bool networkOutputsOnGpu = false);

    virtual std::string getNetworkName() { return networkName; }

    // The seed of everything random a placement draws (today the weight initializers): set, every placement of the
    // network starts from the same weights, bitwise, run to run and on any machine; unset (the default), each
    // placement draws a seed from the process's entropy. Either way every stamp of one placement gets the same values,
    // and the seed a placement used is getLastPlacementSeed() (set it to reproduce that run). Saved with the network.
    virtual void setSeed(std::optional<uint64_t> seed) { this->seed = seed; }
    [[nodiscard]] virtual std::optional<uint64_t> getSeed() const { return seed; }
    [[nodiscard]] virtual std::optional<uint64_t> getLastPlacementSeed() const { return lastPlacementSeed; }
    // A seed for the placements of one training run in place of the network's own: set by the trainer around its
    // placement (the run's seed, from which it also derives the data order, or a restart attempt's), unset after. Not
    // saved; nullopt leaves the network's seed (or a drawn one) in charge.
    virtual void setPlacementSeedOverride(std::optional<uint64_t> seed) { placementSeedOverride = seed; }
    [[nodiscard]] virtual std::optional<uint64_t> getPlacementSeedOverride() const { return placementSeedOverride; }

    virtual void save(const std::string &directory, const bool overwrite);
    virtual void save(std::vector<ThorImplementation::StampedNetwork> &stampedNetworks,
                      const std::string &directory,
                      const bool overwrite,
                      const bool saveOptimizerState) const;

    virtual void load(const std::string &directory);
    virtual void load(const std::string &directory, bool allowUnsafeLoadedCudaKernelSource);
    virtual void load(const std::string &directory,
                      bool allowUnsafeLoadedCudaKernelSource,
                      const std::string &trustedCudaKernelPublicKey);
    virtual void load(const std::string &directory,
                      bool allowUnsafeLoadedCudaKernelSource,
                      const std::string &trustedCudaKernelPublicKey,
                      const std::string &trustedCudaKernelSourceDecryptionKey);
    bool allowUnsafeLoadedCudaKernelSourceCompilation() const { return allowUnsafeLoadedCudaKernelSourceCompilation_; }
    const std::string& trustedLoadedCudaKernelPublicKey() const { return trustedLoadedCudaKernelPublicKey_; }
    const std::string& trustedLoadedCudaKernelSourceDecryptionKey() const { return trustedLoadedCudaKernelSourceDecryptionKey_; }
    std::vector<std::string> cudaKernelSigningPublicKeys() const;
    std::vector<ThorImplementation::CudaKernelOutOfBandKeys> cudaKernelOutOfBandKeys() const;
    std::vector<ThorImplementation::CudaKernelSourceInspection> cudaKernelSourceInfo() const;
    std::vector<std::string> cudaKernelSources() const;
    std::string cudaKernelSourceInfoJsonString() const;
    [[nodiscard]] bool hasCudaKernelExpressions() const;

    [[nodiscard]] std::optional<std::string> getCloneSourceKeyForLayerId(uint64_t layerId) const;
    [[nodiscard]] const std::map<uint64_t, std::string>& getCloneSourceKeysByLayerId() const { return cloneSourceKeyByLayerId; }
    void captureCudaKernelSaveKeysToFile(const std::string &path, bool overwrite = false);
    void clearCudaKernelSaveKeyCapture();
    [[nodiscard]] bool cudaKernelSaveKeyCaptureConfigured() const { return cudaKernelSaveKeyCaptureFile_.has_value(); }
    [[nodiscard]] std::optional<std::string> cudaKernelSaveKeyCaptureFile() const { return cudaKernelSaveKeyCaptureFile_; }
    virtual nlohmann::json architectureJson() const;
    virtual std::string architectureJsonString() const;

    std::shared_ptr<Optimizer> getDefaultOptimizer();
    void setDefaultOptimizer(std::shared_ptr<Optimizer> optimizer);
    bool allTrainingEnabledParametersHaveOptimizers() const;
    // Returns the direct raw output of every physical loss layer. Reporting
    // tensors are observational and are not training roots.
    std::vector<Tensor> getLossRootTensors() const;
    std::vector<Tensor> getRawLossTensorsForTrainingRoots(const std::vector<Tensor>& lossRoots) const;
    void freezeTraining();
    void unfreezeTraining();
    // Preserve learned parameters, but make the next successfully completed
    // training phase initialize optimizer state exactly like a first placement.
    // Failed attempts and retries leave this one-shot request pending.
    void resetOptimizers();
    [[nodiscard]] bool isOptimizerResetPending() const { return optimizerResetPending; }
    [[nodiscard]] bool shouldInitializeOptimizerAsNew(uint64_t parameterizableId) const {
        return optimizerResetPending || optimizerResetLayerIds.contains(parameterizableId);
    }
    // How much stamp-time autotuning this network's reductions may spend (Quick / Regular / Ultra; see
    // Reduction/ReductionTuningDepth.h). Unset, the usual case, means Regular. place() stamps every layer under this
    // depth on whichever thread calls it, so placements by training runners and executors follow it too. A network
    // composed from others (training phases, evaluators, ensembles: cloneSubgraphInto) takes the deepest depth set on
    // any of them. A placement-time policy like the dropout policy below: used by future placements, not serialized.
    void setReductionTuningDepth(std::optional<ThorImplementation::ReductionTuningDepth> depth) {
        reductionTuningDepth = depth;
    }
    [[nodiscard]] std::optional<ThorImplementation::ReductionTuningDepth> getReductionTuningDepthSetting() const {
        return reductionTuningDepth;
    }
    [[nodiscard]] ThorImplementation::ReductionTuningDepth getReductionTuningDepth() const {
        return reductionTuningDepth.value_or(ThorImplementation::ReductionTuningDepth::Regular);
    }

    // Whether placing this network fuses kernels across its layers (on unless set off): neighbouring kernels that fit run
    // as one, and what only they read is not written to memory. So do a metric's sum and what makes the values it adds up,
    // and a loss, its gradient and the batch or per-example sum it reports. Where a fused kernel would hold a convolution,
    // place() times it against the kernels apart and keeps the fastest.
    // Between fused kernels a value keeps its FP32 precision instead of the tensor's dtype, so results differ in their last
    // bits from the same network placed without (for an FP8 tensor, see setFp8PromotedBetweenFusedKernels). A network
    // composed from others (cloneSubgraphInto) is placed without where any of them is. Used by future placements, not
    // serialized. THOR_KERNEL_FUSION=0 turns it off for every network of the process.
    void setKernelFusionEnabled(bool enabled) { kernelFusionEnabled = enabled; }
    [[nodiscard]] bool isKernelFusionEnabled() const { return kernelFusionEnabled; }

    // Whether a value of an FP8 tensor keeps FP32 between fused kernels, as other dtypes' values do (on unless set off).
    // On is more accurate, but changes an FP8 network's results by up to a step of FP8 (6 % in E4M3, 12 % in E5M2) from
    // the same network placed without fusing; and what fuses can depend on a placement's timings, so two placements may
    // differ by as much. Off, such a value is rounded to FP8 where an unfused network would store it: fused and unfused
    // compute the same. A network composed from others is placed with it off where any of them has it off. Used by future
    // placements, not serialized.
    void setFp8PromotedBetweenFusedKernels(bool promoted) { fp8PromotedBetweenFusedKernels = promoted; }
    [[nodiscard]] bool isFp8PromotedBetweenFusedKernels() const { return fp8PromotedBetweenFusedKernels; }

    // Whether a training placement gives gradient work streams of its own (on unless set off). On, a layer updates its
    // parameters on one of three gradient-update streams the model shares, beside the backward of the layers before
    // it, and a layer's backward runs its independent stages (the weights' gradients beside the input's) on helper
    // streams. Off, both run on the layer's data stream: the updates right after its backward, and the backward's stages
    // one after another. Each kernel computes the same either way; the order of work on the GPU, and so what is in the
    // L2, is not. A network composed from others is placed with them off where any of them has them off. Used by future
    // placements, not serialized. THOR_GRADIENT_STREAMS=0 turns them off for every network of the process.
    void setGradientStreamsEnabled(bool enabled) { gradientStreamsEnabled = enabled; }
    [[nodiscard]] bool isGradientStreamsEnabled() const { return gradientStreamsEnabled; }

    // Set transient training-time dropout policy on the logical API graph.
    // The policy is used by future placements and is not serialized.
    void setTrainingDropoutEnabled(bool enabled);
    [[nodiscard]] bool isTrainingDropoutEnabled() const;
    [[nodiscard]] uint32_t getNumTrainingDropoutControllableLayers() const;
    [[nodiscard]] std::vector<std::string> getInferenceNetworkInputNames();
    [[nodiscard]] std::vector<std::string> getRequiredNetworkInputNamesForOutputs(
        const std::vector<std::string>& outputNames,
        bool inferenceOnly);
    [[nodiscard]] std::vector<std::string> getTrainingOnlyNetworkInputNames();
    // Physical public graph inputs. Only the packed-values component
    // of a logical RaggedNetworkInput is public; row-partition device representations are
    // hidden requirement-driven inputs owned by the stamp.
    [[nodiscard]] std::vector<std::shared_ptr<NetworkInput>> getExternalNetworkInputs() const;
    // Logical external boundary names. A RaggedNetworkInput contributes exactly one name.
    [[nodiscard]] std::vector<std::string> getExternalNetworkInputNames() const;
    // Validate the training graph exactly once and collect all report metadata
    // from the graph indexes produced by that validation pass. TrainingRuns uses
    // this to build an immutable startup snapshot instead of re-evaluating the
    // same network independently for losses and metrics.
    [[nodiscard]] NetworkTrainingValidationSnapshot validateTrainingGraphAndCollectReports();
    [[nodiscard]] std::vector<NetworkLossReference> getReportableLosses();
    [[nodiscard]] std::vector<NetworkMetricReference> getReportableMetrics();

    // Trainable layers are indexed by position; indexing them by name is not supported yet.
    uint32_t getNumTrainableLayers() { return allTrainableLayersInNetwork.size(); }
    std::shared_ptr<TrainableLayer> getTrainableLayer(uint32_t i) { return allTrainableLayersInNetwork[i]; }
    std::vector<ParameterReference> getTrainableParameterReferences(bool trainingEnabledOnly = true) const;
    // Every parameter of the network, those no optimizer trains included (a BatchNormalization's running mean and
    // variance): what a placement's state is, where getTrainableParameterReferences is what its training updates.
    std::vector<ParameterReference> getStateParameterReferences() const;
    BoundParameter resolveParameterReference(PlacedNetwork* placedNetwork, const ParameterReference& parameterReference) const;
    std::vector<BoundParameter> resolveParameterReferences(PlacedNetwork* placedNetwork, const std::vector<ParameterReference>& parameterReferences) const;

    uint32_t getNumLayers() { return allLayersInNetwork.size(); }
    std::shared_ptr<Layer> getLayer(uint32_t i) { return allLayersInNetworkList[i]; }

    [[nodiscard]] bool hasApiTensorByOriginalId(uint64_t originalId) const;
    Tensor resolveApiTensorByOriginalId(uint64_t originalId) const;
    Tensor getApiTensorByOriginalId(uint64_t originalId);

    ApiSubgraphCloneResult cloneSubgraphInto(const Network& sourceNetwork,
                                              const std::vector<std::string>& outputNames,
                                              const ApiTensorRemap& initialRemap,
                                              const ApiSubgraphCloneOptions& options = ApiSubgraphCloneOptions{});

    void registerRaggedNetworkInput(const std::string& name,
                                    const RaggedTensor& raggedTensor,
                                    const std::string& valuesInputName,
                                    std::optional<std::string> partitionInputName = std::nullopt);
    [[nodiscard]] bool hasRaggedNetworkInput(const std::string& name) const;
    [[nodiscard]] std::vector<RaggedNetworkInputReference> getExternalRaggedNetworkInputs() const;
    void registerRaggedNetworkOutput(const std::string& name,
                                     const RaggedTensor& raggedTensor,
                                     const std::string& valuesOutputName);
    [[nodiscard]] bool hasRaggedNetworkOutput(const std::string& name) const;
    [[nodiscard]] std::vector<RaggedNetworkOutputReference> getExternalRaggedNetworkOutputs() const;
    // Reads the "ragged_network_inputs" / "ragged_network_outputs" records appendRaggedNetworkBoundaryJson writes,
    // once the network's layers are loaded.
    void restoreRaggedNetworkBoundaries(const nlohmann::json& modelJson);
    [[nodiscard]] std::vector<std::string> getExternalNetworkOutputNames() const;

   protected:
    virtual StatusCode connect(bool inferenceOnly);
    void attachOptimizerToLayers(bool replaceIfExisting);
    void markOptimizersToInitializeAsNew();
    void clearOptimizersInitializeAsNew();
    void consumeOptimizerReset();

   private:
    static const bool DEBUG_STAMP = false;

    std::optional<ThorImplementation::ReductionTuningDepth> reductionTuningDepth;
    bool kernelFusionEnabled = true;
    bool fp8PromotedBetweenFusedKernels = true;
    bool gradientStreamsEnabled = true;

    friend class Trainer;
    friend class PlacedNetwork;

    struct LayerComparator {
        bool operator()(const std::shared_ptr<Layer> &lhs, const std::shared_ptr<Layer> &rhs) const { return *lhs < *rhs; }
    };

   protected:
    std::set<std::shared_ptr<Layer>, Network::LayerComparator> allLayersInNetwork;
    std::vector<std::shared_ptr<Layer>> allLayersInNetworkList;
    std::vector<std::shared_ptr<TrainableLayer>> allTrainableLayersInNetwork;
    std::vector<std::shared_ptr<Layer>> network;
    std::vector<std::pair<std::optional<Tensor>, std::shared_ptr<Layer>>> orderedNetwork;
    // Inference placements of loaded artifacts: the Softmax layers that produce the probabilities outputs of the pruned
    // losses (in the graph indexes only, rebuilt with them).
    std::vector<std::shared_ptr<Layer>> lossProbabilitiesSoftmaxLayers;

    std::set<Tensor> allTensors;
    std::map<uint64_t, Tensor> apiTensorByOriginalId;
    std::map<Tensor, std::vector<std::shared_ptr<Layer>>> apiTensorToApiLoadingLayers;
    std::map<Tensor, std::shared_ptr<Layer>> apiTensorToApiDrivingLayer;

    // When a Network is built by cloning phase subgraphs, each cloned API layer can
    // carry a stable source identity.  Fresh composition creates fresh layer ids,
    // so Trainer.fit(...) uses this key to preserve matching parameter and optimizer
    // state across active-phase changes.
    std::map<uint64_t, std::string> cloneSourceKeyByLayerId;
    std::map<std::shared_ptr<Layer>, std::vector<Tensor>, Network::LayerComparator> apiLayerToApiOutputTensors;
    std::map<std::shared_ptr<Layer>, std::vector<Tensor>, Network::LayerComparator> apiLayerToApiInputTensors;

    struct RaggedNetworkInputRecord {
        std::string name;
        std::string valuesInputName;
        // API-only graph token source. A boundary uses a non-external
        // NetworkInput with this name; loaded legacy models may point at their old
        // external .offsets NetworkInput. Placement never stamps either form.
        std::string partitionTokenInputName;
        std::optional<std::string> partitionInputName;
        RaggedTensor raggedTensor;
    };
    std::map<std::string, RaggedNetworkInputRecord> raggedNetworkInputs;

    struct RaggedNetworkOutputRecord {
        std::string name;
        std::string valuesOutputName;
        RaggedTensor raggedTensor;
    };
    std::map<std::string, RaggedNetworkOutputRecord> raggedNetworkOutputs;

    std::shared_ptr<Optimizer> defaultOptimizer;
    bool optimizerResetPending = false;
    std::set<uint64_t> optimizerResetLayerIds;

    uint64_t computeFirstInstanceMemRequirements(uint32_t batchSize, ThorImplementation::TensorPlacement tensorPlacement);
    uint64_t computeNonFirstInstanceMemRequirements(uint32_t batchSize, ThorImplementation::TensorPlacement tensorPlacement);

    uint64_t firstInstanceBytes;
    uint64_t nonFirstInstanceBytes;

    virtual StatusCode createDagAndFreeze(bool inferenceOnly);
    [[noreturn]] void throwTrainingPlacementOfPrunedGraph() const;
    virtual void preOptimize(uint32_t gpuNum, uint32_t batchSize);
    virtual StatusCode stampNetwork(uint32_t gpuNum,
                                    std::vector<Event> &initDoneEvents,
                                    uint32_t batchSize,
                                    std::vector<ThorImplementation::StampedNetwork> &stampedNetworks,
                                    const std::shared_ptr<GradientUpdateStreamPool>& gradientUpdateStreamPool,
                                    const bool inferenceOnly,
                                    bool networkOutputsOnGpu = false);

    virtual void rebuildApiGraphIndexes(bool inferenceOnly);
    virtual StatusCode evaluateGraph(bool inferenceOnly);
    virtual void pruneLoadedTrainingArtifactsForInference();
    virtual StatusCode checkForDuplicateInOutPortNames();
    virtual StatusCode checkForFloatingInputs();
    virtual StatusCode checkForDanglingOutputs();
    virtual StatusCode checkForDeadlockCycles();
    virtual void topologicalSort();

    virtual void stampNetworkInput(const std::shared_ptr<Thor::NetworkInput> networkInput,
                                   uint32_t gpuNum,
                                   uint32_t batchSize,
                                   ThorImplementation::StampedNetwork &stampedNetwork,
                                   std::optional<std::vector<uint64_t>> physicalDimensionsOverride = std::nullopt);
    virtual void stampNetworkOutput(Tensor inputTensor,
                                    const std::shared_ptr<Thor::NetworkOutput> networkOutput,
                                    uint32_t gpuNum,
                                    uint32_t batchSize,
                                    ThorImplementation::StampedNetwork &stampedNetwork,
                                    const bool inferenceOnly,
                                    bool networkOutputsOnGpu = false);
    virtual void stampLayer(Tensor inputTensor,
                            const std::shared_ptr<Thor::Layer> layer,
                            uint32_t gpuNum,
                            uint32_t batchSize,
                            ThorImplementation::StampedNetwork &stampedNetwork,
                            const bool inferenceOnly);
    // Folding at inference (Layer::foldsNextLayerAtInference): the layer an inference-only stamp folds into `layer`, or
    // nullptr. It is the only reader of `layer`'s one output (another reader, a network output among them, needs the
    // value the fold no longer computes), and `layer` takes it: a batch normalization behind a Convolution2d.
    // THOR_BATCHNORM_FOLD=0 gives nullptr for every layer (a reference for tests and benchmarks).
    [[nodiscard]] std::shared_ptr<Layer> layerFoldedInto(const std::shared_ptr<Layer> &layer) const;

    void createBatchDimensions(std::vector<uint64_t> &batchDimensions, std::vector<uint64_t> tensorDimensions, uint32_t batchSize);

    void addLayerToNetwork(const Layer *layer);

    // Take a snapshot of layer and add the snapshot to the network
    void addToNetwork(Layer *layer);
    void addToNetwork(Initializer *initializer);
    void addToNetwork(Optimizer *optimizer);

    // Scratch state shared by report-discovery queries after evaluateGraph() has
    // populated the API graph indexes.  Transformer graphs are highly
    // reconvergent DAGs; without memoizing completed tensor queries, recursively
    // walking upstream can revisit the same subgraph once per distinct path.
    // This cache is deliberately scoped to one report-discovery operation and is
    // never retained across graph mutation or a later validation pass.
    struct ReportDiscoveryTraversalCache {
        std::map<Tensor, bool> modelSpecificParameterDependencyByTensor;
        std::map<Tensor, std::optional<std::string>> sourceNetworkInputNameByTensor;
        std::map<Tensor, std::vector<std::string>> predictionOutputNamesByTensor;
        std::map<Tensor, std::set<std::string>> requiredInputNamesByTensor;
    };

    [[nodiscard]] std::string logicalExternalInputName(const std::string& physicalInputName) const;
    [[nodiscard]] bool isRaggedPartitionTokenInputName(const std::string& inputName) const;
    [[nodiscard]] std::vector<std::string> collectRequiredNetworkInputNamesForOutputsFromCurrentGraph(
        const std::vector<std::string>& outputNames,
        ReportDiscoveryTraversalCache* traversalCache = nullptr);
    [[nodiscard]] std::vector<NetworkLossReference> collectReportableLossesFromCurrentGraph(
        ReportDiscoveryTraversalCache* traversalCache = nullptr);
    [[nodiscard]] std::vector<NetworkMetricReference> collectReportableMetricsFromCurrentGraph(
        ReportDiscoveryTraversalCache* traversalCache = nullptr);
    void appendRaggedNetworkBoundaryJson(nlohmann::json& modelJson) const;

    void setGraphValidationIssue(StatusCode status, std::string summary, std::string detail);
    [[nodiscard]] std::string graphValidationFailureMessage(StatusCode status) const;
    [[nodiscard]] std::string describeGraphTensor(const Tensor& tensor) const;
    [[nodiscard]] std::string describeGraphLayer(const std::shared_ptr<Layer>& layer) const;
    [[nodiscard]] std::string describeGraphInputPort(const std::shared_ptr<Layer>& layer, const Tensor& tensor) const;
    [[nodiscard]] std::string describeGraphOutputPort(const std::shared_ptr<Layer>& layer, const Tensor& tensor) const;

    std::string networkName;

    std::optional<uint64_t> seed;
    std::optional<uint64_t> lastPlacementSeed;
    std::optional<uint64_t> placementSeedOverride;
    // While a stamp is built: its index in the placement, and each layer's position in the network (for the seeds).
    uint64_t currentStampIndex = 0;
    std::unordered_map<uint64_t, uint64_t> layerOrdinalById;

    bool frozen;
    bool loadedFromArchive = false;
    // The last graph-index rebuild pruned a loaded artifact's training subgraph (losses, label inputs) for inference;
    // and whether the frozen graph is such a one (a later training placement of this network would have no losses).
    bool prunedTrainingGraphForInference = false;
    bool frozenWithPrunedTrainingGraph = false;
    bool graphValidationInferenceOnly = false;
    std::optional<GraphValidationIssue> lastGraphValidationIssue;

    bool allowUnsafeLoadedCudaKernelSourceCompilation_ = false;
    std::string trustedLoadedCudaKernelPublicKey_;
    std::string trustedLoadedCudaKernelSourceDecryptionKey_;

    std::optional<std::string> cudaKernelSaveKeyCaptureFile_;
    void enforceCudaKernelSaveKeyCaptureForTraining() const;
    void requireCudaKernelSaveKeyCaptureForKeys(const std::vector<ThorImplementation::CudaKernelOutOfBandKeys> &cudaKernelKeys) const;
    void writeCudaKernelSaveKeysToCaptureFile(const std::vector<ThorImplementation::CudaKernelOutOfBandKeys> &cudaKernelKeys) const;

    std::shared_ptr<thor_file::TarReader> archiveReader = nullptr;
    std::vector<std::shared_ptr<thor_file::TarReader>> cloneInitializationArchiveReaders;

    class GpuOutOfMemoryError {};

    friend void Layer::addToNetwork(Network *network);
    friend void Optimizer::addToNetwork(Network *network);
};

}  // namespace Thor

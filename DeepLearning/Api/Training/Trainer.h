#pragma once

#include "DeepLearning/Api/Data/ExampleType.h"
#include "DeepLearning/Api/Training/Executors/DebugSynchronousTrainingExecutor.h"
#include "DeepLearning/Api/Training/Executors/LocalTrainingExecutor.h"
#include "DeepLearning/Api/Training/EarlyCompletionPolicy.h"
#include "DeepLearning/Api/Training/DatasetInputBindings.h"
#include "DeepLearning/Api/Training/ModelSelectionScore.h"
#include "DeepLearning/Api/Training/Observers/LineStatsReporter.h"
#include "DeepLearning/Api/Training/Cancellation/TrainingCancellation.h"
#include "DeepLearning/Api/Training/Results/TrainingRunResult.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace Thor {

class Network;
class Optimizer;
class TrainingRuns;
class TrainingData;

struct TrainingRestartPolicy {
    std::optional<std::string> runName{};
    std::optional<std::string> ensembleGroup{};
    uint32_t progressCheckEpochs = 3;
    double progressImprovementMinPercentage = 5.0;
    uint32_t maxRestarts = 5;

    TrainingRestartPolicy() = default;
    TrainingRestartPolicy(uint32_t progressCheckEpochs, double progressImprovementMinPercentage = 5.0, uint32_t maxRestarts = 5)
        : progressCheckEpochs(progressCheckEpochs), progressImprovementMinPercentage(progressImprovementMinPercentage), maxRestarts(maxRestarts) {}

    static TrainingRestartPolicy forRun(std::string runName,
                                        uint32_t progressCheckEpochs = 3,
                                        double progressImprovementMinPercentage = 5.0,
                                        uint32_t maxRestarts = 5) {
        TrainingRestartPolicy policy;
        policy.runName = std::move(runName);
        policy.progressCheckEpochs = progressCheckEpochs;
        policy.progressImprovementMinPercentage = progressImprovementMinPercentage;
        policy.maxRestarts = maxRestarts;
        return policy;
    }
    static TrainingRestartPolicy forEnsembleGroup(std::string ensembleGroup,
                                                  uint32_t progressCheckEpochs = 3,
                                                  double progressImprovementMinPercentage = 5.0,
                                                  uint32_t maxRestarts = 5) {
        TrainingRestartPolicy policy;
        policy.ensembleGroup = std::move(ensembleGroup);
        policy.progressCheckEpochs = progressCheckEpochs;
        policy.progressImprovementMinPercentage = progressImprovementMinPercentage;
        policy.maxRestarts = maxRestarts;
        return policy;
    }

    [[nodiscard]] TrainingRestartPolicy withoutTarget() const {
        return TrainingRestartPolicy{progressCheckEpochs, progressImprovementMinPercentage, maxRestarts};
    }

    [[nodiscard]] TrainingRestartPolicy toRestartCondition() const { return withoutTarget(); }
};

using TrainingRestartCondition = TrainingRestartPolicy;
using TrainingRunsRestartPolicy = TrainingRestartPolicy;
using TrainingRunsRestartConditionSpec = TrainingRestartPolicy;


struct TrainerFitOptions {
    // With save_model_dir, the durable training repository is idempotent by
    // default. An incomplete stage resumes automatically; an already-completed
    // stage returns its selected artifact without scheduling training. Recovery
    // finishes the repository's original phase epoch ceiling rather than adding
    // `epochs` more work after CURRENT.
    uint32_t epochs = 1;
    uint32_t checkBestModelEveryEpochs = 0;
    // 0 means score/save the phase-entry model before its first optimizer update.
    // Values > 0 retain the phase-local post-update epoch semantics.
    uint64_t firstModelSelectionEpoch = 0;
    std::optional<uint64_t> maxTrainingBatchesPerEpoch{};
    std::vector<TrainingRestartCondition> restartConditions{};
    std::vector<TrainingEarlyCompletionPolicy> earlyCompletionPolicies{};

    // Independently of best-model selection, persist CURRENT after every N
    // completed phase-local epochs when save_model_dir is configured. A value
    // of 0 disables periodic CURRENT checkpoints. New best candidates are still
    // checkpointed immediately whenever best-model selection is enabled.
    uint32_t checkpointEveryEpochs = 0;

    // By default, once CURRENT/BEST safely point away from an older generation,
    // that unreferenced generation is removed. Set this to retain immutable
    // historical generations for debugging/auditing. Generations still named by
    // CURRENT or BEST are never removed regardless of this setting.
    bool retainPreviousCheckpoints = false;
};

class PlacedNetwork;

class Trainer {
   public:
    class Builder;

    Trainer() = default;

    TrainingRunResult fit(uint32_t epochs);
    TrainingRunResult fit(const TrainerFitOptions& options);
    // Replace the immutable TrainingData recipe between fit calls while preserving
    // model-selection/artifact handoff state. Phase-backed Trainers resolve their
    // active graph bindings against the replacement data at the start of each fit.
    // This is intended for phase-specific batching over the same dataset/splits.
    void setTrainingData(std::shared_ptr<const TrainingData> data);
    void saveModel(const std::string& directory, bool overwrite = false, bool saveOptimizerState = true) const;
    void releasePlacedNetworkAfterLastFit();

    [[nodiscard]] const TrainingRuntimeConfig& getRuntimeConfig() const { return runtimeConfig; }
    [[nodiscard]] std::shared_ptr<const TrainingData> getTrainingData() const { return trainingData; }
    [[nodiscard]] const std::vector<TrainingInputBinding>& getDatasetInputBindings() const { return datasetInputBindings; }
    [[nodiscard]] std::set<DatasetFieldId> getRequiredDatasetFieldIds() const {
        return datasetFieldIds(requiredDatasetFieldRequirements);
    }
    [[nodiscard]] const DatasetFieldMaterializationRequirements& getRequiredDatasetFieldRequirements() const {
        return requiredDatasetFieldRequirements;
    }
    // Returns the standalone model network. Phase-backed Trainers return null
    // because their model is the enabled composition of TrainingPhase networks.
    [[nodiscard]] std::shared_ptr<Network> getNetwork() const { return network; }
    [[nodiscard]] const std::optional<std::string>& getSaveModelDirectory() const { return saveModelDirectory; }
    [[nodiscard]] bool getSaveModelOverwrite() const { return saveModelOverwrite; }
    [[nodiscard]] uint64_t getCompletedTrainingEpochs() const { return completedTrainingEpochs; }
    [[nodiscard]] double getCompletedTrainingElapsedSeconds() const { return completedTrainingElapsedSeconds; }
    [[nodiscard]] const TrainingModelSelectionScore& getModelSelectionScore() const { return modelSelectionScore; }
    void clearModelSelectionScoreCallbackLifetimeAnchorForPythonGc() { modelSelectionScore.clearCallbackLifetimeAnchor(); }

   private:
    void validateFitOptions(const TrainerFitOptions& options) const;
    void validateRestartConditions(const std::vector<TrainingRestartCondition>& conditions) const;
    void validateEarlyCompletionPolicies(const std::vector<TrainingEarlyCompletionPolicy>& policies) const;
    TrainingObserver& effectiveObserver();
    [[nodiscard]] CompiledDatasetInputBindings resolveDatasetInputsForData(
        const TrainingData& data, bool inferenceOnly) const;
    // runSeed: the run's seed (fitWithRestartConditions): the placement's, and the source of the training data's
    // order when its BatchPolicy gives no seed.
    void fitInternal(const TrainerFitOptions& options,
                     const std::shared_ptr<const TrainingData>& configuredFitTrainingData,
                     uint64_t runSeed,
                     TrainingObserver& observer,
                     const TrainingCancellationToken& cancellationToken,
                     const std::vector<TrainingEarlyCompletionPolicy>& additionalEarlyCompletionPolicies = {},
                     const std::set<std::string>& additionalScalarTensorsToReport = {},
                     const InitialDeviceStartupSequencer& initialDeviceStartupSequencer = {},
                     const TrainingRunStatusCallback& statusCallback = {});
    void fitWithRestartConditions(const TrainerFitOptions& options,
                                  TrainingObserver& observer,
                                  const TrainingCancellationToken& cancellationToken,
                                  const std::vector<TrainingRestartCondition>& additionalRestartConditions,
                                  const std::vector<TrainingEarlyCompletionPolicy>& additionalEarlyCompletionPolicies,
                                  const std::string& runNameForMessages,
                                  const std::set<std::string>& additionalScalarTensorsToReport = {},
                                  const InitialDeviceStartupSequencer& initialDeviceStartupSequencer = {},
                                  const TrainingRunStatusCallback& statusCallback = {});
    // The seed of one fit call: the network's (or, with a TrainingProgram, the first phase network's), else drawn.
    [[nodiscard]] uint64_t resolveFitSeed() const;
    void executeRequest(const TrainingRunRequest& request, TrainingObserver& observer);
    TrainingRunResult fitTrainingRun(std::string runName,
                                     const TrainerFitOptions& options,
                                     TrainingObserver& observer,
                                     const TrainingCancellationToken& cancellationToken,
                                     const std::vector<TrainingRestartCondition>& additionalRestartConditions = {},
                                     const std::vector<TrainingEarlyCompletionPolicy>& additionalEarlyCompletionPolicies = {},
                                     const std::set<std::string>& additionalScalarTensorsToReport = {},
                                     const InitialDeviceStartupSequencer& initialDeviceStartupSequencer = {},
                                     const TrainingRunStatusCallback& statusCallback = {});
    TrainingRunResult evaluateTrainingRun(std::string runName,
                                          std::shared_ptr<const TrainingData> evaluationData,
                                          ExampleType exampleType,
                                          TrainingEventPhase phase,
                                          TrainingObserver& observer,
                                          const TrainingCancellationToken& cancellationToken);
    TrainingRunResult evaluateSavedTrainingRun(std::string runName,
                                               const std::string& modelArtifactDirectory,
                                               std::shared_ptr<const TrainingData> evaluationData,
                                               ExampleType exampleType,
                                               TrainingEventPhase phase,
                                               TrainingObserver& observer,
                                               const TrainingCancellationToken& cancellationToken);

    struct TrainingPhaseRunHistoryEntry {
        std::string phaseName{};
        TrainingRunResult result{};
        std::vector<std::string> reportOrder{};
    };

    [[nodiscard]] std::optional<std::string> currentTrainingPhaseHistoryLabel() const;
    void recordTrainingRunsPhaseResult(std::string phaseName,
                                       TrainingRunResult result,
                                       std::vector<std::string> reportOrder);

    friend class TrainingRuns;

    std::shared_ptr<Network> network = nullptr;
    std::shared_ptr<const TrainingData> trainingData = nullptr;
    std::vector<TrainingInputBinding> datasetInputBindings{};
    DatasetFieldMaterializationRequirements requiredDatasetFieldRequirements{};
    std::shared_ptr<Optimizer> optimizer = nullptr;
    std::shared_ptr<TrainingProgram> trainingProgram = nullptr;
    TrainingRuntimeConfig runtimeConfig{};
    std::shared_ptr<TrainingExecutor> executor = nullptr;
    std::shared_ptr<TrainingObserver> observer = nullptr;
    std::optional<std::string> saveModelDirectory{};
    bool saveModelOverwrite = false;
    bool saveModelDirectoryManagedByTrainingRuns = false;
    TrainingModelSelectionScore modelSelectionScore{};
    std::shared_ptr<PlacedNetwork> placedNetworkAfterLastFit = nullptr;
    std::optional<std::string> lastCompletedArtifactDirectory{};
    std::optional<std::string> lastCompletedArtifactNetworkName{};
    uint64_t completedTrainingEpochs = 0;
    double completedTrainingElapsedSeconds = 0.0;
    std::vector<TrainingPhaseRunHistoryEntry> trainingPhaseRunHistory{};
};

class Trainer::Builder {
   public:
    Builder& network(std::shared_ptr<Network> network) {
        this->network_ = std::move(network);
        return *this;
    }

    Builder& data(std::shared_ptr<const TrainingData> data) {
        this->trainingData_ = std::move(data);
        return *this;
    }

    Builder& inputBindings(DatasetInputBindings inputBindings) {
        this->datasetInputBindings_ = std::move(inputBindings);
        return *this;
    }

    Builder& optimizer(std::shared_ptr<Optimizer> optimizer) {
        this->optimizer_ = std::move(optimizer);
        return *this;
    }

    Builder& trainingProgram(std::shared_ptr<TrainingProgram> trainingProgram) {
        this->trainingProgram_ = std::move(trainingProgram);
        return *this;
    }

    Builder& executor(std::shared_ptr<TrainingExecutor> executor) {
        this->executor_ = std::move(executor);
        return *this;
    }

    Builder& debugSynchronousExecutor() {
        this->executor_ = std::make_shared<DebugSynchronousTrainingExecutor>();
        return *this;
    }

    Builder& observer(std::shared_ptr<TrainingObserver> observer) {
        this->observer_ = std::move(observer);
        return *this;
    }

    Builder& statsIntervalSeconds(double statsIntervalSeconds) {
        runtimeConfig_.statsIntervalSeconds = statsIntervalSeconds;
        return *this;
    }

    Builder& statsStderrAlso(bool statsStderrAlso) {
        runtimeConfig_.statsStderrAlso = statsStderrAlso;
        return *this;
    }

    Builder& statsColorMode(LineStatsColorMode colorMode) {
        runtimeConfig_.statsColorMode = colorMode;
        return *this;
    }

    Builder& maxInFlightBatches(uint64_t maxInFlightBatches) {
        runtimeConfig_.maxInFlightBatches = maxInFlightBatches;
        return *this;
    }

    Builder& scalarTensorsToReport(std::set<std::string> scalarTensorsToReport) {
        runtimeConfig_.scalarTensorsToReport = std::move(scalarTensorsToReport);
        return *this;
    }

    Builder& nsightSystemsProfile(NsightSystemsProfileConfig profile) {
        runtimeConfig_.nsightSystemsProfile = std::move(profile);
        return *this;
    }

    Builder& saveModelDirectory(std::optional<std::string> saveModelDirectory) {
        this->saveModelDirectory_ = std::move(saveModelDirectory);
        return *this;
    }

    Builder& saveModelOverwrite(bool saveModelOverwrite) {
        this->saveModelOverwrite_ = saveModelOverwrite;
        return *this;
    }

    Builder& modelSelectionScore(TrainingModelSelectionScore modelSelectionScore) {
        this->modelSelectionScore_ = std::move(modelSelectionScore);
        return *this;
    }



    [[nodiscard]] Trainer build() const;

   private:
    std::shared_ptr<Network> network_ = nullptr;
    std::shared_ptr<const TrainingData> trainingData_ = nullptr;
    std::optional<DatasetInputBindings> datasetInputBindings_{};
    std::shared_ptr<Optimizer> optimizer_ = nullptr;
    std::shared_ptr<TrainingProgram> trainingProgram_ = nullptr;
    TrainingRuntimeConfig runtimeConfig_{};
    std::shared_ptr<TrainingExecutor> executor_ = nullptr;
    std::shared_ptr<TrainingObserver> observer_ = nullptr;
    std::optional<std::string> saveModelDirectory_{};
    bool saveModelOverwrite_ = false;
    TrainingModelSelectionScore modelSelectionScore_{};
};

}  // namespace Thor

#include "DeepLearning/Api/Training/Trainer.h"

#include "DeepLearning/Api/Data/BatchSession.h"
#include "DeepLearning/Api/Data/TrainingData.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Training/PhaseGraphConnector.h"
#include "DeepLearning/Api/Training/MetricEpochAccumulator.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Training/TrainingCheckpointRepository.h"
#include "Utilities/Random/SeedDerivation.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <filesystem>
#include <system_error>
#include <utility>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Thor {

namespace {

std::optional<std::string> trainedArtifactNetworkName(const std::shared_ptr<PlacedNetwork>& placedNetwork,
                                                       const std::shared_ptr<Network>& fallbackNetwork) {
    if (placedNetwork != nullptr) {
        const std::string name = placedNetwork->getNetworkName();
        if (!name.empty()) {
            return name;
        }
    }
    if (fallbackNetwork != nullptr) {
        const std::string name = fallbackNetwork->getNetworkName();
        if (!name.empty()) {
            return name;
        }
    }
    return std::nullopt;
}

bool trainingProgramUsesPhases(const std::shared_ptr<TrainingProgram>& program) {
    if (program == nullptr || !program->isInitialized()) {
        return false;
    }
    for (const std::shared_ptr<TrainingStep>& step : program->getSteps()) {
        if (step != nullptr && step->isInitialized() && !step->getPhases().empty()) {
            return true;
        }
    }
    return false;
}

uint64_t effectiveTrainingBatchSize(const TrainingData& data) {
    const uint64_t configuredBatchSize = data.getBatching().getBatchSize();
    const uint64_t trainingSetSize = data.getSplits().getTrain().size();
    if (trainingSetSize == 0) {
        return configuredBatchSize;
    }
    return std::min(configuredBatchSize, trainingSetSize);
}

std::shared_ptr<const TrainingData> trainingDataForFit(
    const std::shared_ptr<const TrainingData>& configuredTrainingData) {
    if (configuredTrainingData == nullptr) {
        throw std::runtime_error("Trainer::fit requires TrainingData.");
    }
    if (!configuredTrainingData->hasSplits()) {
        throw std::runtime_error(
            "Trainer::fit requires a dataset split manifest. A split may be omitted only when TrainingRuns "
            "repository_dir restores a previously persisted split before fit.");
    }

    const BatchPolicy& configuredBatching = configuredTrainingData->getBatching();
    const uint64_t requestedBatchSize = configuredBatching.getBatchSize();
    const uint64_t effectiveBatchSize = effectiveTrainingBatchSize(*configuredTrainingData);
    if (effectiveBatchSize == requestedBatchSize) {
        return configuredTrainingData;
    }

    const uint64_t trainingSetSize = configuredTrainingData->getSplits().getTrain().size();
    std::cerr << "Thor warning: Trainer requested batch size " << requestedBatchSize
              << " for dataset '" << configuredTrainingData->getDatasetName()
              << "', but the training split contains only " << trainingSetSize
              << (trainingSetSize == 1 ? " example. " : " examples. ")
              << "Using batch size " << effectiveBatchSize
              << " for this training run.\n";

    return std::make_shared<TrainingData>(
        configuredTrainingData->getDataset(),
        configuredTrainingData->getSplits(),
        BatchPolicy(effectiveBatchSize,
                    configuredBatching.getRandomizeTrain(),
                    configuredBatching.getRandomSeed()),
        configuredTrainingData->getAccessPolicy(),
        configuredTrainingData->getDatasetName());
}

// The training data a fit opens its sessions on: as configured, but when the training split is shuffled with no seed
// of its own, with one derived from the run's seed and the epochs already trained (so a second fit, or a resumed run,
// does not repeat the first one's order). A seed the BatchPolicy gives is kept.
std::shared_ptr<const TrainingData> trainingDataWithDataOrderSeed(const std::shared_ptr<const TrainingData>& data,
                                                                  uint64_t runSeed,
                                                                  uint64_t completedEpochs) {
    const BatchPolicy& batching = data->getBatching();
    if (!batching.getRandomizeTrain() || batching.getRandomSeed().has_value()) {
        return data;
    }
    const uint64_t dataOrderSeed = ThorImplementation::deriveSeed(
        ThorImplementation::deriveSeed(runSeed, ThorImplementation::stableNameHash("training data order")), completedEpochs);
    return std::make_shared<TrainingData>(data->getDataset(),
                                          data->getSplits(),
                                          BatchPolicy(batching.getBatchSize(), /*randomizeTrain=*/true, dataOrderSeed),
                                          data->getAccessPolicy(),
                                          data->getDatasetName());
}

std::vector<std::shared_ptr<Network>> pendingOptimizerResetNetworks(
    const std::shared_ptr<Network>& network,
    const std::shared_ptr<TrainingProgram>& trainingProgram) {
    std::vector<std::shared_ptr<Network>> pending;
    std::unordered_set<Network*> seen;
    auto addIfPending = [&](const std::shared_ptr<Network>& candidate) {
        if (candidate != nullptr && candidate->isOptimizerResetPending() &&
            seen.insert(candidate.get()).second) {
            pending.push_back(candidate);
        }
    };

    addIfPending(network);
    if (trainingProgram != nullptr && trainingProgram->isInitialized()) {
        for (const std::shared_ptr<TrainingStep>& step : trainingProgram->getSteps()) {
            if (step == nullptr || !step->isInitialized() || !step->isEnabled()) {
                continue;
            }
            for (const std::shared_ptr<TrainingPhase>& phase : step->getPhases()) {
                if (phase != nullptr && phase->isInitialized() && phase->isEnabled()) {
                    addIfPending(phase->getNetwork());
                }
            }
        }
    }
    return pending;
}

std::string composedPhaseNetworkName(const TrainingStep& step) {
    const std::vector<std::shared_ptr<TrainingPhase>>& phases = step.getPhases();
    if (phases.empty() || phases.front() == nullptr || phases.front()->getNetwork() == nullptr) {
        throw std::runtime_error("TrainingPhase composition requires at least one phase Network.");
    }
    return phases.front()->getNetwork()->getNetworkName() + "_joined_" + step.getName();
}

std::vector<TrainingInputBinding> activeInputBindingsForStep(const TrainingStep& step, const Network& activeNetwork) {
    const std::vector<std::string> logicalInputNames = activeNetwork.getExternalNetworkInputNames();
    const std::set<std::string> activeInputNames(logicalInputNames.begin(), logicalInputNames.end());

    std::vector<TrainingInputBinding> activeBindings;
    for (const TrainingInputBinding& binding : step.getInputBindings()) {
        if (activeInputNames.contains(binding.getNetworkInputName())) {
            activeBindings.push_back(binding);
        }
    }
    return activeBindings;
}

ComposedPhaseGraph composeCurrentPhaseGraph(const TrainingProgram& program, bool inferenceOnly) {
    if (!program.isInitialized()) {
        throw std::runtime_error("Trainer received an uninitialized TrainingProgram.");
    }
    if (program.getNumSteps() != 1) {
        throw std::runtime_error("TrainingPhase execution currently supports exactly one TrainingStep.");
    }
    const TrainingStep& step = program.getStep(0);
    const std::vector<PhaseGraphNetworkSpec> phaseSpecs = step.getActivePhaseNetworkSpecs();
    if (phaseSpecs.empty()) {
        throw std::runtime_error("TrainingPhase execution requires at least one enabled phase.");
    }
    PhaseGraphComposeOptions options;
    options.networkName = composedPhaseNetworkName(step);
    options.inferenceOnly = inferenceOnly;
    options.exposePhaseOutputsAsNetworkOutputs = true;
    return buildComposedPhaseGraphByName(phaseSpecs, options);
}

std::optional<std::string> selectedTrainingArtifactModelDirectory(const std::optional<std::string>& artifactRoot) {
    if (!artifactRoot.has_value() || artifactRoot->empty()) {
        return std::nullopt;
    }
    const std::filesystem::path root(*artifactRoot);
    const std::filesystem::path bestDirectory = root / "best";
    if (std::filesystem::exists(bestDirectory)) {
        return bestDirectory.string();
    }
    const std::filesystem::path latestDirectory = root / "latest";
    if (std::filesystem::exists(latestDirectory)) {
        return latestDirectory.string();
    }
    return std::nullopt;
}

}  // namespace

Trainer Trainer::Builder::build() const {
    if (trainingProgram_ != nullptr && !trainingProgram_->isInitialized()) {
        throw std::runtime_error("Trainer received an uninitialized TrainingProgram.");
    }
    const bool phaseBacked = trainingProgramUsesPhases(trainingProgram_);
    if (phaseBacked && network_ != nullptr) {
        throw std::runtime_error(
            "Trainer phase-backed execution takes its model from TrainingPhase networks; do not provide network.");
    }
    if (!phaseBacked && network_ == nullptr) {
        throw std::runtime_error("Trainer requires network for single-network execution or a phase-backed TrainingProgram.");
    }
    if (trainingData_ == nullptr) {
        throw std::runtime_error("Trainer requires TrainingData.");
    }
    if (phaseBacked && datasetInputBindings_.has_value()) {
        throw std::runtime_error(
            "Trainer phase-backed execution resolves dataset fields from the active phase graph. "
            "Use TrainingStep input bindings for explicit name remapping.");
    }
    if (runtimeConfig_.maxInFlightBatches == 0) {
        throw std::runtime_error("Trainer maxInFlightBatches must be >= 1.");
    }
    if (!std::isfinite(runtimeConfig_.statsIntervalSeconds) || runtimeConfig_.statsIntervalSeconds < 0.0) {
        throw std::runtime_error("Trainer statsIntervalSeconds must be finite and >= 0.");
    }
    if (runtimeConfig_.nsightSystemsProfile.has_value()) {
        const NsightSystemsProfileConfig& profile = runtimeConfig_.nsightSystemsProfile.value();
        if (profile.captures.empty()) {
            throw std::runtime_error("Trainer Nsight profile must contain at least one capture.");
        }
        std::set<std::string> outputPaths;
        for (const NsightSystemsProfileCaptureConfig& capture : profile.captures) {
            if (capture.phaseName.empty()) {
                throw std::runtime_error("Trainer Nsight profile capture phaseName must not be empty.");
            }
            if (capture.startEpoch == 0) {
                throw std::runtime_error("Trainer Nsight profile capture startEpoch must be >= 1.");
            }
            if (capture.epochCount == 0) {
                throw std::runtime_error("Trainer Nsight profile capture epochCount must be >= 1.");
            }
            if (capture.outputPath.empty()) {
                throw std::runtime_error("Trainer Nsight profile capture outputPath must not be empty.");
            }
            if (std::filesystem::path(capture.outputPath).extension() != ".nsys-rep") {
                throw std::runtime_error("Trainer Nsight profile capture outputPath must end in '.nsys-rep'.");
            }
            if (!outputPaths.insert(capture.outputPath).second) {
                throw std::runtime_error("Trainer Nsight profile capture outputPath values must be unique.");
            }
        }
    }

    Trainer trainer;
    trainer.network = network_;
    trainer.trainingData = trainingData_;
    if (trainingData_ != nullptr && network_ != nullptr) {
        DatasetInputBindings bindings = datasetInputBindings_.has_value()
                                            ? datasetInputBindings_.value()
                                            : DatasetInputBindings::byExactName(*network_, *trainingData_->getDataset());
        const uint64_t bindingBatchSize = trainingData_->hasSplits()
            ? effectiveTrainingBatchSize(*trainingData_)
            : trainingData_->getBatching().getBatchSize();
        CompiledDatasetInputBindings compiled = bindings.compile(
            *network_, *trainingData_->getDataset(), bindingBatchSize);
        trainer.datasetInputBindings = std::move(compiled.trainingInputBindings);
        trainer.requiredDatasetFieldRequirements = std::move(compiled.fieldRequirements);
    }
    trainer.optimizer = optimizer_;
    trainer.trainingProgram = trainingProgram_;
    trainer.runtimeConfig = runtimeConfig_;
    trainer.executor = executor_ ? executor_ : std::make_shared<LocalTrainingExecutor>();
    trainer.observer = observer_;
    trainer.saveModelDirectory = saveModelDirectory_;
    trainer.saveModelOverwrite = saveModelOverwrite_;
    trainer.modelSelectionScore = modelSelectionScore_;
    if (trainer.observer == nullptr) {
        const LineStatsOutputMode outputMode =
            trainer.runtimeConfig.statsStderrAlso ? LineStatsOutputMode::STDOUT_AND_STDERR : LineStatsOutputMode::STDOUT;
        trainer.observer = std::make_shared<LineStatsReporter>(
            trainer.runtimeConfig.statsIntervalSeconds, true, trainer.runtimeConfig.statsColorMode, outputMode);
    }

    return trainer;
}

namespace {

struct RunningExampleMean {
    double weightedSum = 0.0;
    uint64_t totalWeight = 0;

    void add(double value, uint64_t weight) {
        THOR_THROW_IF_FALSE(weight > 0);
        weightedSum += value * static_cast<double>(weight);
        totalWeight += weight;
    }

    [[nodiscard]] std::optional<double> mean() const {
        if (totalWeight == 0) {
            return std::nullopt;
        }
        return weightedSum / static_cast<double>(totalWeight);
    }
};

class FinalEpochStatsAccumulator {
   public:
    TrainingStatsSnapshot update(const TrainingStatsSnapshot& stats) {
        TrainingStatsSnapshot finalStats = stats;
        THOR_THROW_IF_FALSE(stats.validExamplesInBatch > 0);
        const uint64_t weight = stats.validExamplesInBatch;
        if (currentEpoch != stats.epoch) {
            currentEpoch = stats.epoch;
            lossMean = RunningExampleMean{};
            lossMeans.clear();
            metricAccumulators.clear();
        }

        if (stats.loss.has_value() && std::isfinite(stats.loss.value())) {
            lossMean.add(stats.loss.value(), weight);
            finalStats.loss = lossMean.mean();
        }

        for (const auto& [name, value] : stats.losses) {
            if (!std::isfinite(value)) {
                continue;
            }
            RunningExampleMean& lossMeanByName = lossMeans[name];
            lossMeanByName.add(value, weight);
            const std::optional<double> mean = lossMeanByName.mean();
            if (mean.has_value()) {
                finalStats.losses[name] = mean.value();
            }
        }

        for (const auto& [name, value] : stats.metrics) {
            if (!std::isfinite(value)) {
                continue;
            }
            const MetricBatchStat statistic = resolveMetricBatchStat(stats, name, value);
            metricAccumulators.add(name, statistic);
            if (!statistic.hasContribution && !metricAccumulators.value(name).has_value()) {
                // A population with no statistical contributions has no result.
                // Do not let a concrete per-batch graph scalar leak into final stats.
                finalStats.metrics.erase(name);
            }
        }
        for (const auto& [name, value] : metricAccumulators.values()) {
            finalStats.metrics[name] = value;
        }
        finalStats.metricBatchStats = metricAccumulators.statistics();

        return finalStats;
    }

   private:
    uint64_t currentEpoch = 0;
    RunningExampleMean lossMean{};
    std::unordered_map<std::string, RunningExampleMean> lossMeans{};
    MetricEpochAccumulatorMap metricAccumulators{};
};

class ResultCapturingTrainingObserver : public TrainingObserver {
   public:
    explicit ResultCapturingTrainingObserver(TrainingObserver& inner) : inner(inner) {}

    void onTrainingEvent(const TrainingEvent& event) override {
        if (event.type == TrainingEventType::STATS) {
            if (event.stats.phase == TrainingEventPhase::TRAIN) {
                finalTrainingStats = trainingLoss.update(event.stats);
            } else if (event.stats.phase == TrainingEventPhase::VALIDATE) {
                const std::string population = event.stats.validationPopulation.empty()
                                                   ? std::string("validate")
                                                   : event.stats.validationPopulation;
                TrainingStatsSnapshot populationStats =
                    validationLossByPopulation[population].update(event.stats);
                finalValidationStatsByPopulation[population] = populationStats;
                if (event.stats.validationPopulation.empty() ||
                    event.stats.isDefaultValidationPopulation) {
                    finalValidationStats = std::move(populationStats);
                }
            } else if (event.stats.phase == TrainingEventPhase::TEST) {
                finalTestStats = testLoss.update(event.stats);
            }
        } else if (event.type == TrainingEventType::RUN_FINISHED) {
            // Repository-backed resume can complete without scheduling any train
            // batches. In that path the native runner restores the durable device
            // dataset residency report onto the terminal event, but there are no
            // TRAIN STATS events from which to populate finalTrainingStats. Preserve
            // that restored report so TrainingRunResult keeps the same residency
            // contract for resumed-completed runs as for normally executed runs.
            if (event.stats.deviceDatasetStorage.requested != DeviceDatasetStorage::OFF) {
                if (!finalTrainingStats.has_value()) {
                    TrainingStatsSnapshot restoredTrainingStats = event.stats;
                    restoredTrainingStats.phase = TrainingEventPhase::TRAIN;
                    finalTrainingStats = std::move(restoredTrainingStats);
                } else {
                    finalTrainingStats->deviceDatasetStorage = event.stats.deviceDatasetStorage;
                }
            }
            completionReason = event.message == "early_completed" ? TrainingRunCompletionReason::EARLY_COMPLETED
                                                                  : TrainingRunCompletionReason::COMPLETED;
            completedEpoch = uintMetric(event.stats, "completed_epoch");
            if (!completedEpoch.has_value() && event.stats.epoch > 0) {
                completedEpoch = event.stats.epoch;
            }
            bestEpoch = uintMetric(event.stats, "best_epoch");
            bestScore = doubleMetric(event.stats, "best_score");
            selectedEpoch = uintMetric(event.stats, "selected_epoch");
            latestScore = doubleMetric(event.stats, "latest_score");
            bestModelSelectionContext = event.bestModelSelectionContext;
        }
        inner.onTrainingEvent(event);
    }

    void flush() override { inner.flush(); }
    void close() override { inner.close(); }

    std::optional<TrainingStatsSnapshot> finalTrainingStats{};
    std::optional<TrainingStatsSnapshot> finalValidationStats{};
    std::map<std::string, TrainingStatsSnapshot> finalValidationStatsByPopulation{};
    std::optional<TrainingStatsSnapshot> finalTestStats{};
    TrainingRunCompletionReason completionReason = TrainingRunCompletionReason::COMPLETED;
    std::optional<uint64_t> completedEpoch{};
    std::optional<uint64_t> selectedEpoch{};
    std::optional<uint64_t> bestEpoch{};
    std::optional<double> bestScore{};
    std::optional<double> latestScore{};
    std::optional<TrainingModelSelectionContext> bestModelSelectionContext{};

   private:
    static std::optional<double> doubleMetric(const TrainingStatsSnapshot& stats, const std::string& name) {
        const auto it = stats.metrics.find(name);
        if (it == stats.metrics.end() || !std::isfinite(it->second)) {
            return std::nullopt;
        }
        return it->second;
    }

    static std::optional<uint64_t> uintMetric(const TrainingStatsSnapshot& stats, const std::string& name) {
        const std::optional<double> value = doubleMetric(stats, name);
        if (!value.has_value() || value.value() < 0.0) {
            return std::nullopt;
        }
        return static_cast<uint64_t>(value.value());
    }

    TrainingObserver& inner;
    FinalEpochStatsAccumulator trainingLoss{};
    std::map<std::string, FinalEpochStatsAccumulator> validationLossByPopulation{};
    FinalEpochStatsAccumulator testLoss{};
};


struct RestartAttemptProgress {
    uint64_t attempt = 1;
    double firstStepLoss = 0.0;
    double checkLoss = 0.0;
    double requiredLoss = 0.0;
    double observedProgressPercentage = 0.0;
    uint64_t checkedEpoch = 0;
};

std::string formatDoubleForRestartMessage(double value) {
    std::ostringstream out;
    out << std::setprecision(8) << value;
    return out.str();
}

std::string restartConditionName(const TrainingRestartCondition& condition) {
    std::ostringstream out;
    out << "progress_check_epochs=" << condition.progressCheckEpochs
        << " progress_improvement_min_percentage=" << formatDoubleForRestartMessage(condition.progressImprovementMinPercentage)
        << " max_restarts=" << condition.maxRestarts;
    return out.str();
}

std::string restartAttemptProgressToString(const RestartAttemptProgress& progress) {
    std::ostringstream out;
    out << "attempt " << progress.attempt << ": first_step_loss=" << formatDoubleForRestartMessage(progress.firstStepLoss)
        << " check_epoch=" << progress.checkedEpoch << " check_loss=" << formatDoubleForRestartMessage(progress.checkLoss)
        << " required_loss<=" << formatDoubleForRestartMessage(progress.requiredLoss)
        << " observed_progress=" << formatDoubleForRestartMessage(progress.observedProgressPercentage) << "%";
    return out.str();
}

std::string restartAttemptsProgressMessage(const std::string& runName,
                                           const TrainingRestartCondition& condition,
                                           const std::vector<RestartAttemptProgress>& attempts) {
    std::ostringstream out;
    out << "run '" << runName << "' failed restart_condition (" << restartConditionName(condition)
        << "): training loss did not improve by at least "
        << formatDoubleForRestartMessage(condition.progressImprovementMinPercentage) << "% by epoch "
        << condition.progressCheckEpochs << " across " << attempts.size()
        << " attempt" << (attempts.size() == 1 ? "" : "s") << " (max_restarts=" << condition.maxRestarts << ").";
    if (!attempts.empty()) {
        out << " Progress by failed attempt: ";
        for (size_t i = 0; i < attempts.size(); ++i) {
            if (i != 0) {
                out << "; ";
            }
            out << restartAttemptProgressToString(attempts[i]);
        }
    }
    return out.str();
}

class TrainingRestartRequested final : public std::exception {
   public:
    TrainingRestartRequested(const TrainingRestartCondition* condition, RestartAttemptProgress progress, std::string message)
        : condition_(condition), progress_(std::move(progress)), message_(std::move(message)) {}

    const char* what() const noexcept override { return message_.c_str(); }
    [[nodiscard]] const TrainingRestartCondition* condition() const { return condition_; }
    [[nodiscard]] const RestartAttemptProgress& progress() const { return progress_; }

   private:
    const TrainingRestartCondition* condition_ = nullptr;
    RestartAttemptProgress progress_{};
    std::string message_{};
};

class TrainingRestartConditionExceeded final : public std::exception {
   public:
    explicit TrainingRestartConditionExceeded(std::string message) : message_(std::move(message)) {}
    const char* what() const noexcept override { return message_.c_str(); }

   private:
    std::string message_{};
};

class TrainingNonFiniteLossDetected final : public std::exception {
   public:
    explicit TrainingNonFiniteLossDetected(std::string message) : message_(std::move(message)) {}
    const char* what() const noexcept override { return message_.c_str(); }

   private:
    std::string message_{};
};

const char* phaseNameForNonFiniteLoss(TrainingEventPhase phase) {
    switch (phase) {
        case TrainingEventPhase::TRAIN:
            return "training";
        case TrainingEventPhase::VALIDATE:
            return "validation";
        case TrainingEventPhase::TEST:
            return "test";
        case TrainingEventPhase::UNKNOWN:
        default:
            return "unknown";
    }
}

std::string formatDoubleForNonFiniteLoss(double value) {
    if (std::isnan(value)) {
        return "nan";
    }
    if (std::isinf(value)) {
        return value > 0.0 ? "inf" : "-inf";
    }
    return formatDoubleForRestartMessage(value);
}

std::string nonFiniteLossMessage(const TrainingStatsSnapshot& stats, const std::string& lossName, double value) {
    std::ostringstream out;
    out << "non-finite " << phaseNameForNonFiniteLoss(stats.phase) << " loss";
    if (!lossName.empty() && lossName != "loss") {
        out << " '" << lossName << "'";
    }
    if (stats.phase == TrainingEventPhase::VALIDATE &&
        !stats.validationPopulation.empty()) {
        out << " for population '" << stats.validationPopulation << "'";
    }
    out << " detected at epoch " << stats.epoch;
    if (stats.stepInEpoch > 0) {
        out << " step " << stats.stepInEpoch;
    }
    out << ": " << formatDoubleForNonFiniteLoss(value);
    return out.str();
}

class NonFiniteLossFailingObserver : public TrainingObserver {
   public:
    explicit NonFiniteLossFailingObserver(TrainingObserver& inner) : inner(inner) {}

    void onTrainingEvent(const TrainingEvent& event) override {
        if (event.type == TrainingEventType::STATS &&
            (event.stats.phase == TrainingEventPhase::TRAIN || event.stats.phase == TrainingEventPhase::VALIDATE)) {
            throwIfNonFiniteLoss(event.stats);
        }
        inner.onTrainingEvent(event);
    }

    void flush() override { inner.flush(); }
    void close() override { inner.close(); }

   private:
    static void throwIfNonFiniteLoss(const TrainingStatsSnapshot& stats) {
        if (stats.loss.has_value() && !std::isfinite(stats.loss.value())) {
            throw TrainingNonFiniteLossDetected(nonFiniteLossMessage(stats, "loss", stats.loss.value()));
        }
    }

    TrainingObserver& inner;
};

class RestartAttemptObserver : public TrainingObserver {
   public:
    RestartAttemptObserver(TrainingObserver& inner,
                           std::vector<const TrainingRestartCondition*> restartConditions,
                           uint64_t attemptNumber,
                           uint64_t phaseInitialCompletedEpochs)
        : inner(inner), attemptNumber(attemptNumber), phaseInitialCompletedEpochs(phaseInitialCompletedEpochs) {
        restartConditionStates.reserve(restartConditions.size());
        for (const TrainingRestartCondition* condition : restartConditions) {
            if (condition != nullptr) {
                restartConditionStates.push_back(RestartConditionAttemptState{condition});
            }
        }
    }

    void onTrainingEvent(const TrainingEvent& event) override {
        if (event.type == TrainingEventType::STATS) {
            if (event.stats.phase == TrainingEventPhase::TRAIN) {
                finalTrainingStats = trainingLoss.update(event.stats);
            } else if (event.stats.phase == TrainingEventPhase::VALIDATE &&
                       (event.stats.validationPopulation.empty() ||
                        event.stats.isDefaultValidationPopulation)) {
                finalValidationStats = validationLoss.update(event.stats);
            } else if (event.stats.phase == TrainingEventPhase::TEST) {
                finalTestStats = testLoss.update(event.stats);
            }
        }

        inner.onTrainingEvent(event);

        if (event.type == TrainingEventType::STATS && event.stats.phase == TrainingEventPhase::TRAIN) {
            maybeThrowForRestartConditions(event.stats);
        }
    }

    void flush() override { inner.flush(); }
    void close() override { inner.close(); }

    std::optional<TrainingStatsSnapshot> finalTrainingStats{};
    std::optional<TrainingStatsSnapshot> finalValidationStats{};
    std::optional<TrainingStatsSnapshot> finalTestStats{};

   private:
    struct RestartConditionAttemptState {
        const TrainingRestartCondition* condition = nullptr;
        bool checked = false;
        std::optional<double> firstStepLoss{};
    };

    void maybeThrowForRestartConditions(const TrainingStatsSnapshot& stats) {
        if (restartConditionStates.empty() || !stats.loss.has_value()) {
            return;
        }

        for (RestartConditionAttemptState& state : restartConditionStates) {
            if (!state.firstStepLoss.has_value()) {
                state.firstStepLoss = stats.loss.value();
            }
        }

        for (RestartConditionAttemptState& state : restartConditionStates) {
            maybeThrowForRestartCondition(state, stats);
        }
    }

    void maybeThrowForRestartCondition(RestartConditionAttemptState& state, const TrainingStatsSnapshot& stats) {
        const TrainingRestartCondition* restartCondition = state.condition;
        const std::optional<uint64_t> maybePhaseEpoch = phaseEpoch(stats.epoch);
        if (restartCondition == nullptr || state.checked || !maybePhaseEpoch.has_value() ||
            maybePhaseEpoch.value() < restartCondition->progressCheckEpochs) {
            return;
        }

        const bool epochComplete = stats.stepsPerEpoch == 0 || stats.stepInEpoch >= stats.stepsPerEpoch;
        if (!epochComplete) {
            return;
        }

        state.checked = true;
        if (!finalTrainingStats.has_value() || !finalTrainingStats->loss.has_value() || !state.firstStepLoss.has_value()) {
            return;
        }

        const double firstStepLoss = state.firstStepLoss.value();
        const double checkLoss = finalTrainingStats->loss.value();
        const double requiredLoss = firstStepLoss * (1.0 - restartCondition->progressImprovementMinPercentage / 100.0);
        const double observedProgressPercentage =
            firstStepLoss == 0.0 ? (checkLoss <= 0.0 ? 100.0 : -std::numeric_limits<double>::infinity())
                                 : ((firstStepLoss - checkLoss) / firstStepLoss) * 100.0;

        if (std::isfinite(firstStepLoss) && std::isfinite(checkLoss) && checkLoss <= requiredLoss) {
            return;
        }

        RestartAttemptProgress progress;
        progress.attempt = attemptNumber;
        progress.firstStepLoss = firstStepLoss;
        progress.checkLoss = checkLoss;
        progress.requiredLoss = requiredLoss;
        progress.observedProgressPercentage = observedProgressPercentage;
        progress.checkedEpoch = maybePhaseEpoch.value();

        throw TrainingRestartRequested(
            restartCondition,
            progress,
            "training loss did not improve enough by restart progress checkpoint: " + restartAttemptProgressToString(progress));
    }

    [[nodiscard]] std::optional<uint64_t> phaseEpoch(uint64_t globalEpoch) const {
        if (globalEpoch <= phaseInitialCompletedEpochs) {
            return std::nullopt;
        }
        return globalEpoch - phaseInitialCompletedEpochs;
    }

    TrainingObserver& inner;
    uint64_t attemptNumber = 1;
    uint64_t phaseInitialCompletedEpochs = 0;
    FinalEpochStatsAccumulator trainingLoss{};
    FinalEpochStatsAccumulator validationLoss{};
    FinalEpochStatsAccumulator testLoss{};
    std::vector<RestartConditionAttemptState> restartConditionStates{};
};


}  // namespace

TrainingRunResult Trainer::fit(uint32_t epochs) { return fit(TrainerFitOptions{epochs}); }

TrainingRunResult Trainer::fit(const TrainerFitOptions& options) {
    TrainingObserver& observer = effectiveObserver();
    ResultCapturingTrainingObserver capturingObserver(observer);
    try {
        fitWithRestartConditions(
            options,
            capturingObserver,
            TrainingCancellationToken{},
            {},
            {},
            "trainer",
            {},
            {});
        capturingObserver.flush();
        return TrainingRunResult::completedResult("trainer",
                                                  capturingObserver.finalTrainingStats,
                                                  capturingObserver.finalValidationStats,
                                                  capturingObserver.finalTestStats,
                                                  capturingObserver.completionReason,
                                                  capturingObserver.completedEpoch,
                                                  capturingObserver.bestEpoch,
                                                  capturingObserver.bestScore,
                                                  saveModelDirectory,
                                                  lastCompletedArtifactNetworkName.has_value()
                                                      ? lastCompletedArtifactNetworkName
                                                      : trainedArtifactNetworkName(placedNetworkAfterLastFit, network),
                                                  capturingObserver.finalValidationStatsByPopulation,
                                                  capturingObserver.selectedEpoch,
                                                  capturingObserver.latestScore,
                                                  capturingObserver.bestModelSelectionContext);
    } catch (const TrainingNonFiniteLossDetected& e) {
        capturingObserver.flush();
        TrainingRunResult result;
        result.runName = "trainer";
        result.status = TrainingRunStatus::FAILED;
        result.finalTrainingStats = capturingObserver.finalTrainingStats;
        result.finalValidationStats = capturingObserver.finalValidationStats;
        result.finalValidationStatsByPopulation =
            capturingObserver.finalValidationStatsByPopulation;
        result.finalTestStats = capturingObserver.finalTestStats;
        result.savedModelDirectory = saveModelDirectory;
        result.savedModelNetworkName = trainedArtifactNetworkName(placedNetworkAfterLastFit, network);
        result.exception = TrainingRunExceptionSummary{"TrainingNonFiniteLossDetected", e.what()};
        return result;
    }
}


std::optional<std::string> Trainer::currentTrainingPhaseHistoryLabel() const {
    if (!trainingProgramUsesPhases(trainingProgram)) {
        return std::nullopt;
    }

    auto collectPhaseNames = [&](bool trainingEnabledOnly) {
        std::vector<std::string> names;
        std::unordered_set<std::string> seen;
        for (const std::shared_ptr<TrainingStep>& step : trainingProgram->getSteps()) {
            if (step == nullptr || !step->isInitialized() || !step->isEnabled()) {
                continue;
            }
            for (const std::shared_ptr<TrainingPhase>& phase : step->getPhases()) {
                if (phase == nullptr || !phase->isInitialized() || !phase->isEnabled() ||
                    phase->getNetwork() == nullptr) {
                    continue;
                }
                if (trainingEnabledOnly && phase->getNetwork()->getTrainableParameterReferences().empty()) {
                    continue;
                }
                if (seen.insert(phase->getName()).second) {
                    names.push_back(phase->getName());
                }
            }
        }
        return names;
    };

    // A later staged fit commonly leaves prior phases enabled for forward
    // dependencies but freezes their parameters. Name the phase(s) that can
    // actually update during this fit, not every graph fragment that happens
    // to remain active. Fall back to active phase names for parameter-free
    // phases so their fit still has a useful history label.
    std::vector<std::string> phaseNames = collectPhaseNames(/*trainingEnabledOnly=*/true);
    if (phaseNames.empty()) {
        phaseNames = collectPhaseNames(/*trainingEnabledOnly=*/false);
    }
    if (phaseNames.empty()) {
        return std::nullopt;
    }

    std::ostringstream label;
    for (size_t i = 0; i < phaseNames.size(); ++i) {
        if (i != 0) {
            label << "+";
        }
        label << phaseNames[i];
    }
    return label.str();
}

void Trainer::recordTrainingRunsPhaseResult(std::string phaseName,
                                            TrainingRunResult result,
                                            std::vector<std::string> reportOrder) {
    if (phaseName.empty()) {
        return;
    }
    trainingPhaseRunHistory.push_back(TrainingPhaseRunHistoryEntry{
        std::move(phaseName), std::move(result), std::move(reportOrder)});
}


void Trainer::setTrainingData(std::shared_ptr<const TrainingData> data) {
    if (data == nullptr) {
        throw std::invalid_argument("Trainer::setTrainingData requires non-null TrainingData.");
    }
    if (!trainingProgramUsesPhases(trainingProgram)) {
        throw std::runtime_error(
            "Trainer::setTrainingData currently supports phase-backed Trainers only. "
            "Standalone Trainers may retain explicit compiled input bindings that cannot be safely rebound.");
    }
    trainingData = std::move(data);
}

void Trainer::saveModel(const std::string& directory, bool overwrite, bool saveOptimizerState) const {
    if (directory.empty()) {
        throw std::runtime_error("Trainer::saveModel directory must not be empty.");
    }
    if (placedNetworkAfterLastFit == nullptr) {
        throw std::runtime_error("Trainer::saveModel requires a completed fit before saving trained model state.");
    }
    placedNetworkAfterLastFit->save(directory, overwrite, saveOptimizerState);
}

void Trainer::releasePlacedNetworkAfterLastFit() {
    // Drop the Trainer's owning reference before physical cleanup.  If draining
    // or cleanup itself throws, stack unwinding still destroys this local owner
    // and the PlacedNetwork destructor gets a final no-throw cleanup attempt.
    // More importantly, a failed release can never leave the Trainer retaining
    // stale placement residency indefinitely.
    std::shared_ptr<PlacedNetwork> placedNetwork = std::exchange(placedNetworkAfterLastFit, nullptr);
    if (placedNetwork != nullptr) {
        // Releasing only a shared_ptr is not a residency boundary: executor,
        // observer, or diagnostic aliases may still own the PlacedNetwork. Tear
        // down the physical graph explicitly so the next phase observes the
        // memory release immediately and the coordinator wakes its FIFO waiter.
        placedNetwork->releaseGpuResources();
    }
}

CompiledDatasetInputBindings Trainer::resolveDatasetInputsForData(
    const TrainingData& data, bool inferenceOnly) const {
    if (network != nullptr) {
        return DatasetInputBindings::compileByName(
            *network,
            *data.getDataset(),
            data.getBatching().getBatchSize(),
            datasetInputBindings);
    }
    if (!trainingProgramUsesPhases(trainingProgram)) {
        throw std::runtime_error("Trainer TrainingData execution has no model graph to bind.");
    }

    ComposedPhaseGraph graph = composeCurrentPhaseGraph(*trainingProgram, inferenceOnly);
    if (graph.network == nullptr) {
        throw std::runtime_error("TrainingPhase composition produced a null Network while resolving dataset inputs.");
    }
    const TrainingStep& step = trainingProgram->getStep(0);
    return DatasetInputBindings::compileByName(
        *graph.network,
        *data.getDataset(),
        data.getBatching().getBatchSize(),
        activeInputBindingsForStep(step, *graph.network));
}

uint64_t Trainer::resolveFitSeed() const {
    std::optional<uint64_t> configured;
    if (network != nullptr) {
        configured = network->getSeed();
    } else if (trainingProgram != nullptr && trainingProgram->isInitialized()) {
        for (const std::shared_ptr<TrainingStep>& step : trainingProgram->getSteps()) {
            if (step == nullptr || !step->isInitialized() || !step->isEnabled()) {
                continue;
            }
            for (const std::shared_ptr<TrainingPhase>& phase : step->getPhases()) {
                if (phase != nullptr && phase->isInitialized() && phase->getNetwork() != nullptr) {
                    configured = phase->getNetwork()->getSeed();
                    break;
                }
            }
            break;
        }
    }
    return configured.has_value() ? configured.value() : ThorImplementation::entropySeed();
}

void Trainer::fitInternal(const TrainerFitOptions& options,
                          const std::shared_ptr<const TrainingData>& configuredFitTrainingData,
                          uint64_t runSeed,
                          TrainingObserver& observer,
                          const TrainingCancellationToken& cancellationToken,
                          const std::vector<TrainingEarlyCompletionPolicy>& additionalEarlyCompletionPolicies,
                          const std::set<std::string>& additionalScalarTensorsToReport,
                          const InitialDeviceStartupSequencer& initialDeviceStartupSequencer,
                          const TrainingRunStatusCallback& statusCallback) {
    validateFitOptions(options);
    // One seed for the run: the placement's weights and dropout, and (unless the BatchPolicy has its own) the order of
    // the training examples.
    const std::shared_ptr<const TrainingData> fitTrainingData =
        trainingDataWithDataOrderSeed(configuredFitTrainingData, runSeed, completedTrainingEpochs);
    std::vector<TrainingEarlyCompletionPolicy> combinedEarlyCompletionPolicies = options.earlyCompletionPolicies;
    combinedEarlyCompletionPolicies.insert(combinedEarlyCompletionPolicies.end(),
                                           additionalEarlyCompletionPolicies.begin(),
                                           additionalEarlyCompletionPolicies.end());
    validateEarlyCompletionPolicies(combinedEarlyCompletionPolicies);
    if (options.checkBestModelEveryEpochs == 0 && !combinedEarlyCompletionPolicies.empty()) {
        throw std::runtime_error("Trainer::fit early_completion_policies require check_best_model_every_epochs > 0.");
    }
    cancellationToken.throwIfCancellationRequested();

    const CompiledDatasetInputBindings resolvedDatasetInputs =
        resolveDatasetInputsForData(*fitTrainingData, /*inferenceOnly=*/false);
    const std::vector<std::shared_ptr<Network>> optimizerResetNetworks =
        pendingOptimizerResetNetworks(network, trainingProgram);

    TrainingRunRequest request;
    request.network = network;
    fitTrainingData->requireNonEmptyPartition(ExampleType::TRAIN, "Trainer::fit");
    const uint64_t sessionMaxInFlightBatches = runtimeConfig.maxInFlightBatches;
    const DatasetFieldMaterializationRequirements requiredDatasetFieldRequirements =
        resolvedDatasetInputs.fieldRequirements;
    request.batchSessionFactory =
        [fitTrainingData,
         sessionMaxInFlightBatches,
         requiredDatasetFieldRequirements]() {
            return fitTrainingData->openSession(
                sessionMaxInFlightBatches, requiredDatasetFieldRequirements);
        };
    request.batchSession = request.batchSessionFactory();
    request.defaultValidationPopulation = fitTrainingData->getSplits().getDefaultValidationName();
    for (const std::string& validationName : fitTrainingData->getSplits().getValidationNames()) {
        if (validationName == request.defaultValidationPopulation) {
            continue;
        }
        NamedValidationSession namedValidation;
        namedValidation.name = validationName;
        namedValidation.batchSessionFactory =
            [fitTrainingData,
             validationName,
             sessionMaxInFlightBatches,
             requiredDatasetFieldRequirements]() {
                return fitTrainingData->openValidationSession(
                    validationName,
                    sessionMaxInFlightBatches,
                    requiredDatasetFieldRequirements);
            };
        namedValidation.batchSession = namedValidation.batchSessionFactory();
        request.additionalValidationSessions.push_back(std::move(namedValidation));
    }
    request.optimizer = optimizer;
    request.trainingProgram = trainingProgram;
    request.datasetInputBindings = resolvedDatasetInputs.trainingInputBindings;
    request.runtime = runtimeConfig;
    if (request.runtime.nsightSystemsProfile.has_value()) {
        const std::string phaseName = currentTrainingPhaseHistoryLabel().value_or("default");
        NsightSystemsProfileConfig phaseProfile;
        for (const NsightSystemsProfileCaptureConfig& capture : request.runtime.nsightSystemsProfile->captures) {
            if (capture.phaseName == phaseName) {
                phaseProfile.captures.push_back(capture);
            }
        }
        if (phaseProfile.captures.empty()) {
            request.runtime.nsightSystemsProfile.reset();
        } else {
            request.runtime.nsightSystemsProfile = std::move(phaseProfile);
        }
    }
    request.runtime.scalarTensorsToReport.insert(additionalScalarTensorsToReport.begin(), additionalScalarTensorsToReport.end());
    request.epochs = options.epochs;
    request.saveModelDirectory = saveModelDirectory;
    request.saveModelOverwrite = saveModelOverwrite;
    request.checkBestModelEveryEpochs = options.checkBestModelEveryEpochs;
    request.firstModelSelectionEpoch = options.firstModelSelectionEpoch;
    request.checkpointEveryEpochs = options.checkpointEveryEpochs;
    request.retainPreviousCheckpoints = options.retainPreviousCheckpoints;
    request.maxTrainingBatchesPerEpoch = options.maxTrainingBatchesPerEpoch;
    request.trainingData = fitTrainingData;
    request.deviceDatasetStorageReport.requested = fitTrainingData->getAccessPolicy().deviceStorage;
    request.initialCompletedEpochs = completedTrainingEpochs;
    request.initialElapsedSeconds = completedTrainingElapsedSeconds;
    request.modelSelectionScore = modelSelectionScore;
    request.earlyCompletionPolicies = std::move(combinedEarlyCompletionPolicies);
    request.cancellationToken = cancellationToken;
    request.initialDeviceStartupSequencer = initialDeviceStartupSequencer;
    request.statusCallback = statusCallback;
    request.executionMode = TrainingRunExecutionMode::FIT;
    request.placementSeed = runSeed;

    if (lastCompletedArtifactDirectory.has_value() && lastCompletedArtifactNetworkName.has_value()) {
        // Artifact handoff is the low-memory phase-transition path: a previous
        // fit has already finalized a selected model artifact, so the stale
        // GPU-resident placement can be released before the next active graph is
        // built/placed. The runner will reload the saved source only long enough
        // to copy matching state into the fresh placement.
        request.previousModelArtifactDirectory = lastCompletedArtifactDirectory;
        request.previousModelNetworkName = lastCompletedArtifactNetworkName;
        releasePlacedNetworkAfterLastFit();
    } else {
        request.previousPlacedNetwork = placedNetworkAfterLastFit;
    }
    request.completedPlacedNetwork = &placedNetworkAfterLastFit;
    std::optional<std::string> completedArtifactNetworkNameOutput{};
    request.completedArtifactNetworkName = &completedArtifactNetworkNameOutput;
    request.completedTrainingEpochs = &completedTrainingEpochs;
    request.completedTrainingElapsedSeconds = &completedTrainingElapsedSeconds;

    executeRequest(request, observer);

    // Consume the request only after the complete training attempt succeeds.
    // Exceptions and restart requests leave it pending so the retry also starts
    // with fresh optimizer state.
    for (const std::shared_ptr<Network>& resetNetwork : optimizerResetNetworks) {
        resetNetwork->consumeOptimizerReset();
    }

    if (saveModelDirectory.has_value()) {
        lastCompletedArtifactDirectory = selectedTrainingArtifactModelDirectory(saveModelDirectory);
        lastCompletedArtifactNetworkName = completedArtifactNetworkNameOutput.has_value()
            ? completedArtifactNetworkNameOutput
            : trainedArtifactNetworkName(placedNetworkAfterLastFit, network);
        if (!lastCompletedArtifactDirectory.has_value()) {
            lastCompletedArtifactNetworkName.reset();
        }
    } else {
        lastCompletedArtifactDirectory.reset();
        lastCompletedArtifactNetworkName.reset();
    }
}


void Trainer::fitWithRestartConditions(const TrainerFitOptions& options,
                                       TrainingObserver& observer,
                                       const TrainingCancellationToken& cancellationToken,
                                       const std::vector<TrainingRestartCondition>& additionalRestartConditions,
                                       const std::vector<TrainingEarlyCompletionPolicy>& additionalEarlyCompletionPolicies,
                                       const std::string& runNameForMessages,
                                       const std::set<std::string>& additionalScalarTensorsToReport,
                                       const InitialDeviceStartupSequencer& initialDeviceStartupSequencer,
                                       const TrainingRunStatusCallback& statusCallback) {
    validateFitOptions(options);
    const std::shared_ptr<const TrainingData> fitTrainingData =
        trainingDataForFit(trainingData);
    // The fit's seed. A restart attempt after the first gets its own seed from it, so it does not replay the weights,
    // dropout and data order of the attempt it replaces (and the seed a successful attempt used reproduces it).
    const uint64_t fitSeed = resolveFitSeed();

    std::vector<TrainingRestartCondition> combinedConditions = options.restartConditions;
    combinedConditions.insert(combinedConditions.end(), additionalRestartConditions.begin(), additionalRestartConditions.end());
    validateRestartConditions(combinedConditions);

    struct RestartConditionRunState {
        const TrainingRestartCondition* condition = nullptr;
        std::vector<RestartAttemptProgress> failedAttempts{};
    };

    std::vector<RestartConditionRunState> conditionStates;
    conditionStates.reserve(combinedConditions.size());
    for (const TrainingRestartCondition& condition : combinedConditions) {
        conditionStates.push_back(RestartConditionRunState{&condition});
    }

    auto conditionIsReachableInPhaseAttempt = [&](const TrainingRestartCondition& condition) {
        return condition.progressCheckEpochs > 0 && condition.progressCheckEpochs <= options.epochs;
    };

    if (combinedConditions.empty()) {
        fitInternal(options,
                    fitTrainingData,
                    fitSeed,
                    observer,
                    cancellationToken,
                    additionalEarlyCompletionPolicies,
                    additionalScalarTensorsToReport,
                    initialDeviceStartupSequencer,
                    statusCallback);
        return;
    }

    auto findConditionState = [&](const TrainingRestartCondition* condition) -> RestartConditionRunState* {
        for (RestartConditionRunState& state : conditionStates) {
            if (state.condition == condition) {
                return &state;
            }
        }
        return nullptr;
    };

    auto activeConditions = [&]() {
        std::vector<const TrainingRestartCondition*> active;
        active.reserve(conditionStates.size());
        for (const RestartConditionRunState& state : conditionStates) {
            if (state.condition != nullptr && conditionIsReachableInPhaseAttempt(*state.condition)) {
                active.push_back(state.condition);
            }
        }
        return active;
    };

    struct PhaseInitialArtifactRef {
        std::optional<std::string> directory{};
        std::optional<std::string> networkName{};

        [[nodiscard]] bool hasValue() const { return directory.has_value() && networkName.has_value(); }
    };

    const PhaseInitialArtifactRef phaseInitialArtifact{lastCompletedArtifactDirectory, lastCompletedArtifactNetworkName};
    const uint64_t phaseInitialCompletedEpochs = completedTrainingEpochs;
    const double phaseInitialElapsedSeconds = completedTrainingElapsedSeconds;

    // When a previous fit completed to disk, that selected artifact is the immutable
    // phase-initial model for this fit call. Release the stale GPU-resident handoff
    // placement before any retry attempts; each attempt reloads from the same
    // phase-initial artifact.  When there is no artifact, preserve the current
    // in-memory phase-initial placement if one exists.  In the first phase there is
    // no phase-initial state, so every retry places a freshly initialized model.
    if (phaseInitialArtifact.hasValue()) {
        releasePlacedNetworkAfterLastFit();
    }

    auto discardCheckpointRepositoryForControlledRestart = [&]() {
        if (!saveModelDirectory.has_value()) {
            return;
        }
        ThorImplementation::TrainingCheckpointRepository repository(
            ThorImplementation::TrainingCheckpointRepository::repositoryDirectoryForModelArtifact(
                saveModelDirectory.value()));
        repository.removeRepositoryDurably();
    };

    const uint32_t nonFiniteLossMaxRestarts = std::max_element(
        combinedConditions.begin(),
        combinedConditions.end(),
        [](const TrainingRestartCondition& lhs, const TrainingRestartCondition& rhs) { return lhs.maxRestarts < rhs.maxRestarts; })
                                                  ->maxRestarts;
    std::vector<std::string> nonFiniteLossFailedAttempts;

    for (uint64_t attempt = 1;; ++attempt) {
        cancellationToken.throwIfCancellationRequested();
        Trainer attemptTrainer = *this;
        attemptTrainer.runtimeConfig.scalarTensorsToReport.insert("loss");
        attemptTrainer.completedTrainingEpochs = phaseInitialCompletedEpochs;
        attemptTrainer.completedTrainingElapsedSeconds = phaseInitialElapsedSeconds;
        if (phaseInitialArtifact.hasValue()) {
            attemptTrainer.lastCompletedArtifactDirectory = phaseInitialArtifact.directory;
            attemptTrainer.lastCompletedArtifactNetworkName = phaseInitialArtifact.networkName;
            attemptTrainer.placedNetworkAfterLastFit.reset();
        } else if (phaseInitialCompletedEpochs == 0 && placedNetworkAfterLastFit == nullptr) {
            attemptTrainer.lastCompletedArtifactDirectory.reset();
            attemptTrainer.lastCompletedArtifactNetworkName.reset();
            attemptTrainer.placedNetworkAfterLastFit.reset();
        }
        RestartAttemptObserver attemptObserver(observer, activeConditions(), attempt, phaseInitialCompletedEpochs);
        const InitialDeviceStartupSequencer startupSequencerForAttempt =
            attempt == 1 ? initialDeviceStartupSequencer
                         : InitialDeviceStartupSequencer{};
        try {
            const uint64_t attemptSeed =
                attempt == 1 ? fitSeed
                             : ThorImplementation::deriveSeed(
                                   fitSeed, ThorImplementation::stableNameHash("restart attempt") ^ attempt);
            attemptTrainer.fitInternal(options,
                                       fitTrainingData,
                                       attemptSeed,
                                       attemptObserver,
                                       cancellationToken,
                                       additionalEarlyCompletionPolicies,
                                       additionalScalarTensorsToReport,
                                       startupSequencerForAttempt,
                                       statusCallback);
            placedNetworkAfterLastFit = attemptTrainer.placedNetworkAfterLastFit;
            lastCompletedArtifactDirectory = attemptTrainer.lastCompletedArtifactDirectory;
            lastCompletedArtifactNetworkName = attemptTrainer.lastCompletedArtifactNetworkName;
            completedTrainingEpochs = attemptTrainer.completedTrainingEpochs;
            completedTrainingElapsedSeconds = attemptTrainer.completedTrainingElapsedSeconds;
            attemptObserver.flush();
            return;
        } catch (const TrainingRestartRequested& e) {
            attemptObserver.flush();
            RestartConditionRunState* state = findConditionState(e.condition());
            if (state == nullptr || state->condition == nullptr) {
                throw;
            }

            state->failedAttempts.push_back(e.progress());
            if (state->failedAttempts.size() <= state->condition->maxRestarts) {
                // A configured restart intentionally discards this attempt. Do
                // not let crash-recovery semantics turn the retry into a resume
                // of the state that the restart policy just rejected.
                discardCheckpointRepositoryForControlledRestart();
                // The native runner drains the failed attempt's own streams and
                // callbacks while unwinding. Do not stall unrelated models with a
                // process-wide/device-wide synchronization at this boundary.
                // A restart means the current model attempt is discarded. The next
                // attempt starts again from the phase-initial state captured before
                // this fit call: a freshly initialized model for phase 1, the selected
                // completed artifact from the previous phase when one exists, or the
                // preserved in-memory handoff placement for non-artifact repeated fits.
                // Restart progress checks are phase-local; cumulative completed epochs
                // remain anchored at the phase boundary until an attempt succeeds.
                continue;
            }

            throw TrainingRestartConditionExceeded(
                restartAttemptsProgressMessage(runNameForMessages, *state->condition, state->failedAttempts));
        } catch (const TrainingNonFiniteLossDetected& e) {
            attemptObserver.flush();
            nonFiniteLossFailedAttempts.push_back(e.what());
            if (nonFiniteLossFailedAttempts.size() <= nonFiniteLossMaxRestarts) {
                // Non-finite-loss retry has the same discard-attempt semantics
                // as an explicit restart condition.
                discardCheckpointRepositoryForControlledRestart();
                // The native runner drains the failed attempt's own streams and
                // callbacks while unwinding. Do not stall unrelated models with a
                // process-wide/device-wide synchronization at this boundary.
                // A restart means the current model attempt is discarded. The next
                // attempt starts again from the phase-initial state captured before
                // this fit call: a freshly initialized model for phase 1, the selected
                // completed artifact from the previous phase when one exists, or the
                // preserved in-memory handoff placement for non-artifact repeated fits.
                // Restart progress checks are phase-local; cumulative completed epochs
                // remain anchored at the phase boundary until an attempt succeeds.
                continue;
            }

            std::ostringstream message;
            message << e.what() << " Restart policy exhausted after " << nonFiniteLossFailedAttempts.size()
                    << " failed attempt" << (nonFiniteLossFailedAttempts.size() == 1 ? "" : "s")
                    << " (max_restarts=" << nonFiniteLossMaxRestarts << ").";
            throw TrainingNonFiniteLossDetected(message.str());
        } catch (...) {
            attemptObserver.flush();
            throw;
        }
    }
}

void Trainer::executeRequest(const TrainingRunRequest& request, TrainingObserver& observer) {
    NonFiniteLossFailingObserver nonFiniteLossObserver(observer);
    try {
        executor->fit(request, nonFiniteLossObserver);
    } catch (...) {
        observer.flush();
        throw;
    }
    observer.flush();
}

TrainingRunResult Trainer::fitTrainingRun(std::string runName,
                                          const TrainerFitOptions& options,
                                          TrainingObserver& observer,
                                          const TrainingCancellationToken& cancellationToken,
                                          const std::vector<TrainingRestartCondition>& additionalRestartConditions,
                                          const std::vector<TrainingEarlyCompletionPolicy>& additionalEarlyCompletionPolicies,
                                          const std::set<std::string>& additionalScalarTensorsToReport,
                                          const InitialDeviceStartupSequencer& initialDeviceStartupSequencer,
                                          const TrainingRunStatusCallback& statusCallback) {
    ResultCapturingTrainingObserver capturingObserver(observer);
    try {
        fitWithRestartConditions(options,
                                 capturingObserver,
                                 cancellationToken,
                                 additionalRestartConditions,
                                 additionalEarlyCompletionPolicies,
                                 runName,
                                 additionalScalarTensorsToReport,
                                 initialDeviceStartupSequencer,
                                 statusCallback);
        capturingObserver.flush();
        return TrainingRunResult::completedResult(std::move(runName),
                                                  capturingObserver.finalTrainingStats,
                                                  capturingObserver.finalValidationStats,
                                                  capturingObserver.finalTestStats,
                                                  capturingObserver.completionReason,
                                                  capturingObserver.completedEpoch,
                                                  capturingObserver.bestEpoch,
                                                  capturingObserver.bestScore,
                                                  saveModelDirectory,
                                                  lastCompletedArtifactNetworkName.has_value()
                                                      ? lastCompletedArtifactNetworkName
                                                      : trainedArtifactNetworkName(placedNetworkAfterLastFit, network),
                                                  capturingObserver.finalValidationStatsByPopulation,
                                                  capturingObserver.selectedEpoch,
                                                  capturingObserver.latestScore,
                                                  capturingObserver.bestModelSelectionContext);
    } catch (const TrainingRestartConditionExceeded& e) {
        capturingObserver.flush();
        TrainingRunResult result;
        result.runName = std::move(runName);
        result.status = TrainingRunStatus::FAILED;
        result.finalTrainingStats = capturingObserver.finalTrainingStats;
        result.finalValidationStats = capturingObserver.finalValidationStats;
        result.finalValidationStatsByPopulation =
            capturingObserver.finalValidationStatsByPopulation;
        result.finalTestStats = capturingObserver.finalTestStats;
        result.savedModelDirectory = saveModelDirectory;
        result.savedModelNetworkName = trainedArtifactNetworkName(placedNetworkAfterLastFit, network);
        result.exception = TrainingRunExceptionSummary{"TrainingRestartConditionExceeded", e.what()};
        return result;
    } catch (const TrainingNonFiniteLossDetected& e) {
        capturingObserver.flush();
        TrainingRunResult result;
        result.runName = std::move(runName);
        result.status = TrainingRunStatus::FAILED;
        result.finalTrainingStats = capturingObserver.finalTrainingStats;
        result.finalValidationStats = capturingObserver.finalValidationStats;
        result.finalValidationStatsByPopulation =
            capturingObserver.finalValidationStatsByPopulation;
        result.finalTestStats = capturingObserver.finalTestStats;
        result.savedModelDirectory = saveModelDirectory;
        result.savedModelNetworkName = trainedArtifactNetworkName(placedNetworkAfterLastFit, network);
        result.exception = TrainingRunExceptionSummary{"TrainingNonFiniteLossDetected", e.what()};
        return result;
    } catch (...) {
        capturingObserver.flush();
        return TrainingRunResult::fromException(
            std::move(runName),
            std::current_exception(),
            capturingObserver.finalTrainingStats,
            capturingObserver.finalValidationStats,
            capturingObserver.finalTestStats,
            saveModelDirectory,
            trainedArtifactNetworkName(placedNetworkAfterLastFit, network),
            capturingObserver.finalValidationStatsByPopulation);
    }
}

TrainingRunResult Trainer::evaluateTrainingRun(std::string runName,
                                               std::shared_ptr<const TrainingData> evaluationData,
                                               ExampleType exampleType,
                                               TrainingEventPhase phase,
                                               TrainingObserver& observer,
                                               const TrainingCancellationToken& cancellationToken) {
    if (network == nullptr && !trainingProgramUsesPhases(trainingProgram)) {
        throw std::runtime_error("Trainer::evaluate requires a single Network or a phase-backed TrainingProgram.");
    }
    if (evaluationData == nullptr) {
        throw std::runtime_error("Trainer::evaluate requires TrainingData.");
    }
    if (executor == nullptr) {
        throw std::runtime_error("Trainer::evaluate requires a TrainingExecutor.");
    }
    if (phase == TrainingEventPhase::UNKNOWN) {
        throw std::runtime_error("Trainer::evaluate requires a concrete phase.");
    }

    evaluationData->requireNonEmptyPartition(exampleType, "Trainer::evaluate");
    const CompiledDatasetInputBindings resolvedDatasetInputs =
        resolveDatasetInputsForData(*evaluationData, /*inferenceOnly=*/true);

    ResultCapturingTrainingObserver capturingObserver(observer);
    TrainingRunRequest request;
    request.network = network;
    const uint64_t sessionMaxInFlightBatches = runtimeConfig.maxInFlightBatches;
    const DatasetFieldMaterializationRequirements requiredDatasetFieldRequirements =
        resolvedDatasetInputs.fieldRequirements;
    request.batchSessionFactory =
        [evaluationData = std::move(evaluationData),
         sessionMaxInFlightBatches,
         requiredDatasetFieldRequirements]() {
            return evaluationData->openSession(
                sessionMaxInFlightBatches, requiredDatasetFieldRequirements);
        };
    request.batchSession = request.batchSessionFactory();
    request.optimizer = optimizer;
    request.trainingProgram = trainingProgram;
    request.datasetInputBindings = resolvedDatasetInputs.trainingInputBindings;
    request.runtime = runtimeConfig;
    request.runtime.scalarTensorsToReport.insert("loss");
    request.checkBestModelEveryEpochs = 1;
    request.epochs = 1;
    request.cancellationToken = cancellationToken;
    request.deviceDatasetStorageReport.requested = DeviceDatasetStorage::OFF;
    request.executionMode = TrainingRunExecutionMode::EVALUATE;
    request.evaluationExampleType = exampleType;
    request.evaluationPhase = phase;

    try {
        executeRequest(request, capturingObserver);
        capturingObserver.flush();
        return TrainingRunResult::completedResult(
            std::move(runName),
            capturingObserver.finalTrainingStats,
            capturingObserver.finalValidationStats,
            capturingObserver.finalTestStats,
            TrainingRunCompletionReason::COMPLETED,
            {},
            {},
            {},
            {},
            {},
            capturingObserver.finalValidationStatsByPopulation);
    } catch (...) {
        capturingObserver.flush();
        return TrainingRunResult::fromException(
            std::move(runName),
            std::current_exception(),
            capturingObserver.finalTrainingStats,
            capturingObserver.finalValidationStats,
            capturingObserver.finalTestStats,
            {},
            {},
            capturingObserver.finalValidationStatsByPopulation);
    }
}


TrainingRunResult Trainer::evaluateSavedTrainingRun(std::string runName,
                                                    const std::string& modelArtifactDirectory,
                                                    std::shared_ptr<const TrainingData> evaluationData,
                                                    ExampleType exampleType,
                                                    TrainingEventPhase phase,
                                                    TrainingObserver& observer,
                                                    const TrainingCancellationToken& cancellationToken) {
    const std::optional<std::string> artifactNetworkName =
        lastCompletedArtifactNetworkName.has_value()
            ? lastCompletedArtifactNetworkName
            : trainedArtifactNetworkName(placedNetworkAfterLastFit, network);
    if (!artifactNetworkName.has_value()) {
        throw std::runtime_error("Trainer::evaluateSavedTrainingRun requires a saved model network name.");
    }
    auto loadedNetwork = std::make_shared<Network>(*artifactNetworkName);
    loadedNetwork->load(modelArtifactDirectory);

    Trainer evaluator = *this;
    evaluator.network = std::move(loadedNetwork);
    evaluator.trainingProgram.reset();
    return evaluator.evaluateTrainingRun(std::move(runName),
                                         std::move(evaluationData),
                                         exampleType,
                                         phase,
                                         observer,
                                         cancellationToken);
}

void Trainer::validateFitOptions(const TrainerFitOptions& options) const {
    if (network == nullptr && !trainingProgramUsesPhases(trainingProgram)) {
        throw std::runtime_error("Trainer::fit requires a single Network or a phase-backed TrainingProgram.");
    }
    if (trainingData == nullptr) {
        throw std::runtime_error("Trainer::fit requires TrainingData.");
    }
    trainingData->requireNonEmptyPartition(ExampleType::TRAIN, "Trainer::fit");
    if (executor == nullptr) {
        throw std::runtime_error("Trainer::fit requires a TrainingExecutor.");
    }
    if (options.epochs == 0) {
        throw std::runtime_error("Trainer::fit epochs must be >= 1.");
    }
    if (options.checkBestModelEveryEpochs == 0 && (!options.earlyCompletionPolicies.empty())) {
        throw std::runtime_error("Trainer::fit early_completion_policies require check_best_model_every_epochs > 0.");
    }
    if (options.maxTrainingBatchesPerEpoch.has_value() && options.maxTrainingBatchesPerEpoch.value() == 0) {
        throw std::runtime_error("Trainer::fit max_training_batches_per_epoch must be >= 1 or None.");
    }
    if (options.checkpointEveryEpochs > 0 && !saveModelDirectory.has_value()) {
        throw std::runtime_error("Trainer::fit checkpoint_every_epochs requires save_model_dir.");
    }
    validateRestartConditions(options.restartConditions);
    validateEarlyCompletionPolicies(options.earlyCompletionPolicies);
    if (saveModelDirectory.has_value()) {
        if (saveModelDirectory->empty()) {
            throw std::runtime_error("Trainer::fit save_model_dir must not be empty.");
        }
        if (!saveModelOverwrite) {
            std::error_code error;
            const std::filesystem::path outputDirectory(*saveModelDirectory);
            const bool exists = std::filesystem::exists(outputDirectory, error);
            if (error) {
                throw std::runtime_error("Trainer::fit could not check save_model_dir '" + outputDirectory.string() +
                                         "': " + error.message());
            }
            if (exists) {
                throw std::runtime_error("Trainer::fit save_model_dir '" + outputDirectory.string() +
                                         "' already exists; set save_model_overwrite=true to replace it.");
            }
        }
    }
}


void Trainer::validateRestartConditions(const std::vector<TrainingRestartCondition>& conditions) const {
    for (size_t i = 0; i < conditions.size(); ++i) {
        const TrainingRestartCondition& condition = conditions[i];
        if (condition.progressCheckEpochs == 0) {
            throw std::runtime_error("Trainer restart_condition at index " + std::to_string(i) + " must have progress_check_epochs >= 1.");
        }
        if (!std::isfinite(condition.progressImprovementMinPercentage) || condition.progressImprovementMinPercentage < 0.0 || condition.progressImprovementMinPercentage > 100.0) {
            throw std::runtime_error("Trainer restart_condition at index " + std::to_string(i) + " must have progress_improvement_min_percentage in [0, 100].");
        }
    }
}

void Trainer::validateEarlyCompletionPolicies(const std::vector<TrainingEarlyCompletionPolicy>& policies) const {
    for (size_t i = 0; i < policies.size(); ++i) {
        if (!policies[i].completionCondition) {
            throw std::runtime_error("Trainer early_completion_policy at index " + std::to_string(i) +
                                     " must have a completion_condition.");
        }
    }
}

TrainingObserver& Trainer::effectiveObserver() {
    if (observer == nullptr) {
        static NullTrainingObserver nullObserver;
        return nullObserver;
    }
    return *observer;
}

}  // namespace Thor

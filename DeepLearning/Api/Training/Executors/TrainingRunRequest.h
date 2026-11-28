#pragma once

#include "DeepLearning/Api/Data/ExampleType.h"
#include "DeepLearning/Api/Training/TrainingProgram.h"
#include "DeepLearning/Api/Training/DeviceDatasetStorage.h"
#include "DeepLearning/Api/Training/EarlyCompletionPolicy.h"
#include "DeepLearning/Api/Training/ModelSelectionScore.h"
#include "DeepLearning/Api/Training/Observers/LineStatsReporter.h"
#include "DeepLearning/Api/Training/Cancellation/TrainingCancellation.h"
#include "DeepLearning/Api/Training/Results/TrainingRunResult.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace Thor {

class Network;
class Optimizer;
class PlacedNetwork;
class TrainingData;
class BatchSession;

enum class TrainingRunExecutionMode { FIT, EVALUATE };

// One Nsight Systems capture requested for a named TRAIN phase. startEpoch is
// 1-based and relative to that fit/training phase: startEpoch=1 means the first
// epoch of the matching phase regardless of the Trainer's cumulative epoch
// history. `thor-nsys-profile` establishes the Nsight session and raw-report
// control directory; the native runner relocates the finalized report to
// outputPath synchronously after cudaProfilerStop() returns.
struct NsightSystemsProfileCaptureConfig {
    std::string phaseName{};
    uint64_t startEpoch = 1;
    uint64_t epochCount = 1;
    std::string outputPath{};
};

// One Trainer parameter can describe independent capture windows for several
// staged training phases. Trainer resolves this list against the phase that is
// actually trainable for each fit call before submitting the run request.
struct NsightSystemsProfileConfig {
    std::vector<NsightSystemsProfileCaptureConfig> captures{};
};

struct TrainingRuntimeConfig {
    uint64_t maxInFlightBatches = 4;
    double statsIntervalSeconds = 10.0;
    bool statsStderrAlso = false;
    LineStatsColorMode statsColorMode = LineStatsColorMode::AUTO;
    // Aggregate loss is the only implicit scalar. Metrics such as accuracy are
    // first-class named graph metrics (or explicit scalar requests), not magic
    // output names that every training graph is required to expose.
    std::set<std::string> scalarTensorsToReport = {"loss"};
    std::optional<NsightSystemsProfileConfig> nsightSystemsProfile{};
};

// The callback reserves a FIFO device-startup ticket and must not wait for the
// ticket to become active. The native runner performs that blocking acquisition
// only after the run-order sequencer has released its own mutex.
using InitialDeviceStartupSequencer =
    std::function<void(const std::function<void()>& reserveStartupTurn)>;

using TrainingRunStatusCallback = std::function<void(TrainingRunStatus)>;

struct NamedValidationSession {
    std::string name{};
    std::shared_ptr<BatchSession> batchSession = nullptr;
    // Startup retry may have already consumed/cancelled this mutable session
    // once named validation participates in the same queued scheduling stream.
    // Trainer supplies a factory so a retry starts from a fresh cursor/backend.
    std::function<std::shared_ptr<BatchSession>()> batchSessionFactory{};
};

struct TrainingRunRequest {
    // Present only for standalone-network execution. Explicit TrainingProgram
    // execution owns its model through TrainingPhase networks and leaves this null.
    std::shared_ptr<Network> network = nullptr;
    std::shared_ptr<BatchSession> batchSession = nullptr;

    // Opens a fresh mutable session when a startup attempt has already begun
    // consuming/cancelling the current session and must be retried after GPU
    // memory is released. Trainer supplies this for normal fit/evaluate paths;
    // direct executor callers that omit it can still retry failures that occur
    // before the first batch is acquired.
    std::function<std::shared_ptr<BatchSession>()> batchSessionFactory{};

    // Additional named validation populations are forward-only segments ordered
    // after the default validation segment for each logical epoch. They share the
    // same queued scheduling stream so every population observes the same model
    // checkpoint without requiring a host-side drain between populations.
    std::string defaultValidationPopulation{"validate"};
    std::vector<NamedValidationSession> additionalValidationSessions{};

    std::shared_ptr<Optimizer> optimizer = nullptr;
    std::shared_ptr<TrainingProgram> trainingProgram = nullptr;
    // Strict, dataset-validated bindings compiled by Trainer before any
    // BatchSession is opened or the Network is placed.
    std::vector<TrainingInputBinding> datasetInputBindings{};
    TrainingRuntimeConfig runtime{};
    uint32_t epochs = 1;
    std::optional<std::string> saveModelDirectory{};
    bool saveModelOverwrite = false;

    // Trainer-owned best-candidate checkpoint cadence. A value of 0 disables
    // best-candidate tracking/snapshotting; the final latest/end-of-fit artifact
    // is still saved when saveModelDirectory is configured. When this is > 0,
    // the native runner evaluates modelSelectionScore every N epochs and also
    // always evaluates the final completed epoch, even if it does not land on
    // the cadence. Lower scores are better.
    uint32_t checkBestModelEveryEpochs = 0;

    // First epoch within this fit request at which model-selection scoring begins.
    // This gate is phase-local: after a previous fit completed N selected epochs,
    // firstModelSelectionEpoch=3 means the next fit first scores at cumulative
    // epoch N + 3. A value of 0 evaluates the phase-entry model before any
    // optimizer update and makes that state the initial best-candidate incumbent.
    // Post-update candidates then retain the normal checkBestModelEveryEpochs
    // cadence (N + cadence, N + 2*cadence, ...). Model-selection callbacks,
    // early-completion policies, snapshots, and metadata still receive/report
    // cumulative epoch numbers. The phase-entry candidate does not itself invoke
    // early-completion policies because no training has occurred in the phase yet.
    uint64_t firstModelSelectionEpoch = 0;

    // Independently of model-selection cadence, persist the current model and
    // optimizer state after every N completed phase-local epochs. A value of 0
    // disables periodic CURRENT checkpointing. Requires saveModelDirectory.
    uint32_t checkpointEveryEpochs = 0;

    // When false (the default), an older checkpoint generation is garbage-
    // collected only after CURRENT/BEST have been durably advanced and no
    // pointer still references it. When true, unreferenced generations are kept.
    bool retainPreviousCheckpoints = false;

    // Optional cap for the TRAIN phase only. When unset, a training epoch drains
    // the session's full training split as before. When set, each public training
    // epoch consumes at most this many batches and the session continues from its
    // current position across later public epochs, so large datasets can span
    // several public epochs. Validation/evaluation epochs are intentionally not
    // capped by this option.
    std::optional<uint64_t> maxTrainingBatchesPerEpoch{};

    // Present for training execution so the data recipe can own device-access
    // policy and optionally replace the source session with a resident session.
    std::shared_ptr<const TrainingData> trainingData = nullptr;
    DeviceDatasetStorageReport deviceDatasetStorageReport{};

    TrainingModelSelectionScore modelSelectionScore{};

    // Checked at the same epoch cadence as best-candidate selection. The
    // candidate manager updates best_score/best_epoch first, then each policy
    // may request early completion from the current_score, best_score,
    // current_epoch, and best_epoch. Lower scores are better.
    std::vector<TrainingEarlyCompletionPolicy> earlyCompletionPolicies{};

    TrainingCancellationToken cancellationToken{};

    // TrainingRuns uses this one-shot sequencing hook to assign initial GPU
    // startup turns in run declaration order without serializing dataset/model
    // preparation. The native executor invokes acquireStartupTurn exactly once
    // immediately before obtaining the device startup guard. Standalone fits and
    // non-native executors leave this empty.
    InitialDeviceStartupSequencer initialDeviceStartupSequencer{};

    // TrainingRuns supplies this callback so native startup can expose the
    // distinction between actively starting, waiting for the serialized startup
    // turn, and waiting for resident GPU memory to be released. Standalone fits
    // leave it empty.
    TrainingRunStatusCallback statusCallback{};

    // FIT preserves the normal train+validate epoch sequence.  EVALUATE reuses the
    // same placed-network/native-queued machinery for one or more forward-only
    // epochs over evaluationExampleType and emits stats as evaluationPhase.
    TrainingRunExecutionMode executionMode = TrainingRunExecutionMode::FIT;

    // The run's seed (Trainer: the network's seed, or one drawn for the fit; a restart attempt's own): the placement
    // of the network that runs uses it (Network::setPlacementSeedOverride), so its weights and dropout and the data
    // order the trainer derived from it come from one seed. Unset: the network's own seed or a drawn one.
    std::optional<uint64_t> placementSeed{};
    ExampleType evaluationExampleType = ExampleType::VALIDATE;
    TrainingEventPhase evaluationPhase = TrainingEventPhase::VALIDATE;

    // Trainer.fit(...) creates a fresh PlacedNetwork for each run so phase
    // activation changes can recompile against a clean physical graph. When the same
    // Trainer is fit again, preserve the trained parameter/optimizer state by
    // copying it from the previous placed network into the fresh placement.
    std::shared_ptr<PlacedNetwork> previousPlacedNetwork = nullptr;

    // Artifact handoff source used when a previous fit has already finalized a
    // model artifact and the old GPU-resident placement has been released. The
    // runner places this saved source just long enough to copy matching
    // parameter/optimizer state into the fresh execution placement, then drops it
    // before training begins.
    std::optional<std::string> previousModelArtifactDirectory{};
    std::optional<std::string> previousModelNetworkName{};

    std::shared_ptr<PlacedNetwork>* completedPlacedNetwork = nullptr;

    // Network name serialized into a successful saved artifact. Native resume
    // can finalize a checkpoint whose phase target was already reached without
    // creating a new placed network, so this output cannot always be derived
    // from completedPlacedNetwork.
    std::optional<std::string>* completedArtifactNetworkName = nullptr;

    // Cumulative continuation epoch before/after this request. Normally FIT
    // trains `epochs` additional epochs starting after initialCompletedEpochs.
    // When saveModelDirectory contains a durable incomplete CURRENT checkpoint,
    // the native runner instead resumes CURRENT and finishes the original phase
    // target recorded by that repository. Public stats,
    // model-selection callbacks, early-completion policies, snapshots, and
    // metadata use cumulative epoch numbers. Phase-local options such as
    // firstModelSelectionEpoch are evaluated relative to initialCompletedEpochs.
    // When a run saves and selects a best candidate, completedTrainingEpochs is
    // set to the selected artifact epoch used for the next handoff; run-finished
    // stats still report the actual epoch where the training attempt stopped.
    // Trainer restart handling resets this value to the phase-initial selected
    // epoch before launching a retry because a restarted attempt discards the
    // failed attempt's trained state.
    uint64_t initialCompletedEpochs = 0;
    uint64_t* completedTrainingEpochs = nullptr;

    // Cumulative wall-clock seconds before/after this request. FIT stats add
    // initialElapsedSeconds to this request's wall time so sequential training
    // phases on the same Trainer report one continuous elapsed timer. EVALUATE
    // requests keep their own request-local timer.
    double initialElapsedSeconds = 0.0;
    double* completedTrainingElapsedSeconds = nullptr;
};

}  // namespace Thor

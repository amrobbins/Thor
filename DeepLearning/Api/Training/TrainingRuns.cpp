#include "DeepLearning/Api/Training/TrainingRuns.h"
#include "DeepLearning/Implementation/Data/Sessions/BatchSessionRuntimeAccess.h"

#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/Stub.h"
#include "DeepLearning/Api/Layers/Learning/CustomLayer.h"
#include "DeepLearning/Api/Layers/Loss/Loss.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "DeepLearning/Api/Data/BatchSession.h"
#include "DeepLearning/Api/Data/TrainingData.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Training/Observers/TrainingRunsStatsReporter.h"
#include "DeepLearning/Api/Training/Observers/TrainingStatsSink.h"
#include "DeepLearning/Api/Training/MetricEpochAccumulator.h"
#include "DeepLearning/Api/Training/PhaseGraphConnector.h"
#include "DeepLearning/Api/Training/TrainingProgram.h"
#include "DeepLearning/Implementation/Training/DeviceStartupCoordinator.h"
#include "DeepLearning/Implementation/Training/TrainingCheckpointRepository.h"
#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/FilesystemDurability.h"
#include "Utilities/Common/NotifiedWait.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <vector>
#include <sstream>
#include <stdexcept>
#include <iomanip>
#include <iostream>
#include <deque>
#include <limits>
#include <thread>
#include <cctype>
#include <utility>
#include <optional>
#include <unistd.h>

namespace Thor {

namespace {

constexpr int ENSEMBLE_MANIFEST_FIRST_ARTIFACT_VERSION = 1;
constexpr int ENSEMBLE_MANIFEST_CURRENT_ARTIFACT_VERSION = ENSEMBLE_MANIFEST_FIRST_ARTIFACT_VERSION;

class InitialDeviceStartupOrder {
   public:
    explicit InitialDeviceStartupOrder(size_t numRuns)
        : slots(numRuns, SlotState::WAITING) {}

    void reserveInRunOrder(
        size_t runIndex,
        const TrainingCancellationToken& cancellationToken,
        const std::function<void()>& reserveStartupTurn) {
        THOR_THROW_IF_FALSE(runIndex < slots.size());
        THOR_THROW_IF_FALSE(static_cast<bool>(reserveStartupTurn));

        std::unique_lock<std::mutex> lock(mutex);
        if (slots[runIndex] != SlotState::WAITING) {
            // Restart attempts from a run whose initial startup was already
            // ordered participate in the coordinator's ordinary FIFO order.
            lock.unlock();
            reserveStartupTurn();
            return;
        }

        // Ends at this run's turn (each advance notifies) or at a cancellation (the token wakes the wait).
        ThorImplementation::waitForNotification(
            changed, lock, cancellationToken.stopToken(), ThorImplementation::kNotificationSafetyRecheckInterval, [&]() { return nextRunIndex == runIndex; });
        cancellationToken.throwIfCancellationRequested();

        try {
            // Reserve the coordinator ticket while declaration order is
            // serialized, but do not wait for that ticket here. Waiting while
            // holding this mutex can deadlock completed runs that need abandon()
            // to return before releasing their resident placements.
            reserveStartupTurn();
            slots[runIndex] = SlotState::ACQUIRED;
        } catch (...) {
            slots[runIndex] = SlotState::ABANDONED;
            advanceUnlocked();
            lock.unlock();
            changed.notify_all();
            throw;
        }

        advanceUnlocked();
        lock.unlock();
        changed.notify_all();
    }

    void abandon(size_t runIndex) noexcept {
        std::lock_guard<std::mutex> lock(mutex);
        if (runIndex >= slots.size() ||
            slots[runIndex] != SlotState::WAITING) {
            return;
        }
        slots[runIndex] = SlotState::ABANDONED;
        advanceUnlocked();
        changed.notify_all();
    }

   private:
    enum class SlotState { WAITING, ACQUIRED, ABANDONED };

    void advanceUnlocked() {
        while (nextRunIndex < slots.size() &&
               slots[nextRunIndex] != SlotState::WAITING) {
            ++nextRunIndex;
        }
    }

    std::mutex mutex;
    std::condition_variable_any changed;
    std::vector<SlotState> slots;
    size_t nextRunIndex = 0;
};

std::shared_ptr<PlacedNetwork> placeInferenceNetworkWithSerializedStartup(
    Network& network,
    uint32_t batchSize,
    bool networkOutputsOnGpu = false,
    uint32_t inFlightSlots = 1) {
    constexpr int startupDeviceNum = 0;
    ThorImplementation::DeviceStartupGuard startupGuard =
        ThorImplementation::acquireDeviceStartupGuard(startupDeviceNum);
    bool emptyDeviceRetryAlreadyUsed = false;

    for (;;) {
        ThorImplementation::clearDeviceStartupCudaErrorState(startupDeviceNum);
        std::shared_ptr<PlacedNetwork> placed;
        std::exception_ptr startupFailure;
        try {
            placed = network.place(
                batchSize,
                /*inferenceOnly=*/true,
                /*forcedDevices=*/{},
                /*forcedNumStampsPerGpu=*/0,
                networkOutputsOnGpu);
            THOR_THROW_IF_FALSE(placed->getNumStamps() == 1);
            THOR_THROW_IF_FALSE(
                placed->getStampedNetwork(0).getGpuNum() == startupDeviceNum);

            // Inference otherwise allocates NetworkInput / NetworkOutput slots
            // lazily on first use. Make that allocation part of the serialized
            // and memory-admitted startup transaction: one slot per batch the
            // caller keeps in flight.
            THOR_THROW_IF_FALSE(inFlightSlots >= 1);
            placed->preallocateOutputSlots(inFlightSlots);
            placed->preallocateInputSlots(inFlightSlots);
            placed->synchronize();
            ThorImplementation::requireCleanDeviceStartupCudaErrorState(
                startupDeviceNum);
            startupGuard.complete(*placed);
            return placed;
        } catch (...) {
            startupFailure = std::current_exception();
        }

        if (placed != nullptr) {
            try {
                placed->synchronize();
            } catch (...) {
            }
            placed.reset();
        }

        if (!ThorImplementation::isDeviceStartupMemoryFailure(
                startupFailure)) {
            std::rethrow_exception(startupFailure);
        }

        const uint64_t loadedModels = startupGuard.getLoadedModelCount();
        const uint64_t retryableLoadedModels =
            startupGuard.getRetryableLoadedModelCount();
        const auto disposition =
            ThorImplementation::decideDeviceStartupMemoryFailureDisposition(
                loadedModels,
                retryableLoadedModels,
                emptyDeviceRetryAlreadyUsed);
        if (disposition == ThorImplementation::
                               DeviceStartupMemoryFailureDisposition::
                                   WAIT_FOR_MODEL_RELEASE) {
            startupGuard.waitForModelRelease();
            continue;
        }
        if (disposition == ThorImplementation::
                               DeviceStartupMemoryFailureDisposition::
                                   RETRY_EMPTY_DEVICE_ONCE) {
            emptyDeviceRetryAlreadyUsed = true;
            ThorImplementation::prepareDeviceForEmptyStartupRetry(
                startupDeviceNum);
            continue;
        }
        std::rethrow_exception(startupFailure);
    }
}

std::string normalizedOutputPathForCollisionCheck(const std::string& path) {
    std::filesystem::path outputPath(path);
    if (outputPath.empty()) {
        outputPath = std::filesystem::path(".");
    }
    if (!outputPath.is_absolute()) {
        outputPath = std::filesystem::current_path() / outputPath;
    }
    return outputPath.lexically_normal().string();
}

std::string trainingRepositoryPathComponent(std::string_view value) {
    if (value.empty()) {
        throw std::runtime_error("TrainingRuns repository path component must not be empty.");
    }

    std::ostringstream encoded;
    encoded << std::uppercase << std::hex << std::setfill('0');
    for (unsigned char ch : value) {
        const bool safe = std::isalnum(ch) != 0 || ch == '-' || ch == '_' || ch == '.';
        if (safe && ch != '%') {
            encoded << static_cast<char>(ch);
        } else {
            encoded << '%' << std::setw(2) << static_cast<unsigned int>(ch);
        }
    }
    const std::string result = encoded.str();
    if (result == "." || result == "..") {
        std::ostringstream escaped;
        for (unsigned char ch : value) {
            escaped << '%' << std::uppercase << std::hex << std::setw(2) << std::setfill('0')
                    << static_cast<unsigned int>(ch);
        }
        return escaped.str();
    }
    return result;
}

std::filesystem::path selectedTrainingArtifactModelDirectory(const std::filesystem::path& artifactRoot) {
    const std::filesystem::path bestDirectory = artifactRoot / "best";
    if (std::filesystem::exists(bestDirectory)) {
        return bestDirectory;
    }
    const std::filesystem::path latestDirectory = artifactRoot / "latest";
    if (std::filesystem::exists(latestDirectory)) {
        return latestDirectory;
    }
    return artifactRoot;
}

LineStatsColorMode combinedTrainingRunsColorMode(const std::vector<TrainingRunsSpec>& runs) {
    bool sawAuto = false;
    for (const TrainingRunsSpec& spec : runs) {
        if (spec.trainer == nullptr) {
            continue;
        }
        const LineStatsColorMode mode = spec.trainer->getRuntimeConfig().statsColorMode;
        if (mode == LineStatsColorMode::ALWAYS) {
            return LineStatsColorMode::ALWAYS;
        }
        if (mode == LineStatsColorMode::AUTO) {
            sawAuto = true;
        }
    }
    return sawAuto ? LineStatsColorMode::AUTO : LineStatsColorMode::NEVER;
}

std::vector<TrainingRunInputSignature> collectNetworkInputSignature(const std::shared_ptr<Network>& network) {
    if (network == nullptr) {
        return {};
    }

    std::vector<TrainingRunInputSignature> signature;
    const uint32_t numLayers = network->getNumLayers();
    signature.reserve(numLayers);
    for (uint32_t i = 0; i < numLayers; ++i) {
        std::shared_ptr<NetworkInput> input = std::dynamic_pointer_cast<NetworkInput>(network->getLayer(i));
        if (input == nullptr) {
            continue;
        }

        TrainingRunInputSignature item;
        item.inputName = input->getName();
        item.dimensions = input->getDimensions();
        item.dataType = ThorImplementation::TensorDescriptor::getElementTypeName(input->getDataType());
        item.dimensionsIncludeBatch = input->dimensionsIncludeBatch();
        signature.push_back(std::move(item));
    }

    return signature;
}

std::vector<TrainingRunOutputSignature> collectNetworkOutputSignature(const std::shared_ptr<Network>& network) {
    if (network == nullptr) {
        return {};
    }

    std::vector<TrainingRunOutputSignature> signature;
    const uint32_t numLayers = network->getNumLayers();
    signature.reserve(numLayers);
    for (uint32_t i = 0; i < numLayers; ++i) {
        std::shared_ptr<NetworkOutput> output = std::dynamic_pointer_cast<NetworkOutput>(network->getLayer(i));
        if (output == nullptr || !output->isExternal()) {
            continue;
        }

        std::optional<Tensor> tensor = output->getFeatureOutput();
        if (!tensor.has_value()) {
            tensor = output->getFeatureInput();
        }
        if (!tensor.has_value()) {
            continue;
        }

        TrainingRunOutputSignature item;
        item.outputName = output->getName();
        item.dimensions = tensor->getDimensions();
        item.dataType = ThorImplementation::TensorDescriptor::getElementTypeName(tensor->getDataType());
        signature.push_back(std::move(item));
    }

    return signature;
}

std::vector<TrainingRunInputSignature> collectMergedNetworkInputSignature(
    const std::vector<std::shared_ptr<Network>>& networks,
    const std::string& context) {
    std::vector<TrainingRunInputSignature> merged;
    std::map<std::string, size_t> indexByName;
    for (const std::shared_ptr<Network>& network : networks) {
        for (const TrainingRunInputSignature& item : collectNetworkInputSignature(network)) {
            auto [it, inserted] = indexByName.emplace(item.inputName, merged.size());
            if (inserted) {
                merged.push_back(item);
                continue;
            }
            if (!merged[it->second].compatibleWith(item)) {
                throw std::runtime_error(context + " has incompatible NetworkInput signatures for '" + item.inputName + "'.");
            }
        }
    }
    return merged;
}

std::vector<TrainingRunOutputSignature> collectMergedNetworkOutputSignature(
    const std::vector<std::shared_ptr<Network>>& networks,
    const std::string& context) {
    std::vector<TrainingRunOutputSignature> merged;
    std::map<std::string, size_t> indexByName;
    for (const std::shared_ptr<Network>& network : networks) {
        for (const TrainingRunOutputSignature& item : collectNetworkOutputSignature(network)) {
            auto [it, inserted] = indexByName.emplace(item.outputName, merged.size());
            if (inserted) {
                merged.push_back(item);
                continue;
            }
            if (!merged[it->second].compatibleWith(item)) {
                throw std::runtime_error(context + " has incompatible NetworkOutput signatures for '" + item.outputName + "'.");
            }
        }
    }
    return merged;
}


std::vector<std::string> filterRequestedLossNamesToAvailable(const std::vector<NetworkLossReference>& availableLosses,
                                                            const std::vector<std::string>& requestedLossNames) {
    if (requestedLossNames.empty()) {
        return {};
    }
    std::set<std::string> availableNames;
    for (const NetworkLossReference& loss : availableLosses) {
        availableNames.insert(loss.lossName);
    }
    std::vector<std::string> filtered;
    filtered.reserve(requestedLossNames.size());
    for (const std::string& requestedName : requestedLossNames) {
        if (availableNames.count(requestedName) != 0) {
            filtered.push_back(requestedName);
        }
    }
    return filtered;
}

std::vector<std::string> filterRequestedMetricNamesToAvailable(const std::vector<NetworkMetricReference>& availableMetrics,
                                                              const std::vector<std::string>& requestedMetricNames) {
    if (requestedMetricNames.empty()) {
        return {};
    }
    std::set<std::string> availableNames;
    for (const NetworkMetricReference& metric : availableMetrics) {
        availableNames.insert(metric.metricName);
    }
    std::vector<std::string> filtered;
    filtered.reserve(requestedMetricNames.size());
    for (const std::string& requestedName : requestedMetricNames) {
        if (availableNames.count(requestedName) != 0) {
            filtered.push_back(requestedName);
        }
    }
    return filtered;
}

std::string dimensionsToString(const std::vector<uint64_t>& dimensions) {
    std::ostringstream out;
    out << "[";
    for (size_t i = 0; i < dimensions.size(); ++i) {
        if (i != 0) {
            out << ",";
        }
        out << dimensions[i];
    }
    out << "]";
    return out.str();
}

std::string inputSignatureToString(const std::vector<TrainingRunInputSignature>& signature) {
    std::ostringstream out;
    out << "{";
    for (size_t i = 0; i < signature.size(); ++i) {
        if (i != 0) {
            out << ", ";
        }
        out << signature[i].inputName << ":" << dimensionsToString(signature[i].dimensions) << ":" << signature[i].dataType
            << (signature[i].dimensionsIncludeBatch ? ":batch_included" : ":batch_excluded");
    }
    out << "}";
    return out.str();
}

std::string outputSignatureToString(const std::vector<TrainingRunOutputSignature>& signature) {
    std::ostringstream out;
    out << "{";
    for (size_t i = 0; i < signature.size(); ++i) {
        if (i != 0) {
            out << ", ";
        }
        out << signature[i].outputName << ":" << dimensionsToString(signature[i].dimensions) << ":" << signature[i].dataType;
    }
    out << "}";
    return out.str();
}

bool inputSignaturesCompatible(const std::vector<TrainingRunInputSignature>& lhs,
                               const std::vector<TrainingRunInputSignature>& rhs) {
    if (lhs.size() != rhs.size()) {
        return false;
    }

    std::map<std::string, const TrainingRunInputSignature*> lhsByName;
    for (const TrainingRunInputSignature& item : lhs) {
        if (!lhsByName.emplace(item.inputName, &item).second) {
            return false;
        }
    }

    std::set<std::string> seenRhsNames;
    for (const TrainingRunInputSignature& rhsItem : rhs) {
        if (!seenRhsNames.insert(rhsItem.inputName).second) {
            return false;
        }
        auto lhsIt = lhsByName.find(rhsItem.inputName);
        if (lhsIt == lhsByName.end() || !lhsIt->second->compatibleWith(rhsItem)) {
            return false;
        }
    }
    return true;
}

bool outputSignaturesCompatible(const std::vector<TrainingRunOutputSignature>& lhs,
                                const std::vector<TrainingRunOutputSignature>& rhs) {
    if (lhs.size() != rhs.size()) {
        return false;
    }

    std::map<std::string, const TrainingRunOutputSignature*> lhsByName;
    for (const TrainingRunOutputSignature& item : lhs) {
        if (!lhsByName.emplace(item.outputName, &item).second) {
            return false;
        }
    }

    std::set<std::string> seenRhsNames;
    for (const TrainingRunOutputSignature& rhsItem : rhs) {
        if (!seenRhsNames.insert(rhsItem.outputName).second) {
            return false;
        }
        auto lhsIt = lhsByName.find(rhsItem.outputName);
        if (lhsIt == lhsByName.end() || !lhsIt->second->compatibleWith(rhsItem)) {
            return false;
        }
    }
    return true;
}

bool outputSignatureHasPredictionTensor(const std::vector<TrainingRunOutputSignature>& signature) {
    return std::any_of(signature.begin(), signature.end(), [](const TrainingRunOutputSignature& item) {
        return item.outputName != "loss";
    });
}

bool trainingProgramHasActivePhaseForValidation(const TrainingProgram& program) {
    for (const std::shared_ptr<TrainingStep>& step : program.getSteps()) {
        if (step == nullptr || !step->isInitialized()) {
            continue;
        }
        if (!step->getActivePhaseNetworkSpecs().empty()) {
            return true;
        }
    }
    return false;
}

std::string jsonEscape(const std::string& value) {
    std::ostringstream out;
    for (unsigned char ch : value) {
        switch (ch) {
            case '\\':
                out << "\\\\";
                break;
            case '"':
                out << "\\\"";
                break;
            case '\b':
                out << "\\b";
                break;
            case '\f':
                out << "\\f";
                break;
            case '\n':
                out << "\\n";
                break;
            case '\r':
                out << "\\r";
                break;
            case '\t':
                out << "\\t";
                break;
            default:
                if (ch < 0x20) {
                    out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<unsigned int>(ch)
                        << std::dec << std::setfill(' ');
                } else {
                    out << static_cast<char>(ch);
                }
                break;
        }
    }
    return out.str();
}

void writeJsonString(std::ostream& out, const std::string& value) {
    out << '"' << jsonEscape(value) << '"';
}

void writeJsonStringArray(std::ostream& out, const std::vector<std::string>& values, const std::string& indent) {
    out << "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) {
            out << ",";
        }
        out << "\n" << indent;
        writeJsonString(out, values[i]);
    }
    if (!values.empty()) {
        out << "\n" << indent.substr(0, indent.size() >= 2 ? indent.size() - 2 : 0);
    }
    out << "]";
}

void writeOptionalUint64Json(std::ostream& out, const std::optional<uint64_t>& value) {
    if (value.has_value()) {
        out << value.value();
    } else {
        out << "null";
    }
}

void writeOptionalDoubleJson(std::ostream& out, const std::optional<double>& value) {
    if (value.has_value() && std::isfinite(value.value())) {
        out << std::setprecision(17) << value.value();
    } else {
        out << "null";
    }
}

void eraseNames(std::vector<std::string>& names, const std::vector<std::string>& namesToErase) {
    if (names.empty() || namesToErase.empty()) {
        return;
    }
    const std::set<std::string> erased(namesToErase.begin(), namesToErase.end());
    names.erase(std::remove_if(names.begin(), names.end(), [&](const std::string& name) { return erased.count(name) != 0; }),
                names.end());
}

void appendNameIfMissing(std::vector<std::string>& names, const std::string& name) {
    if (name.empty()) {
        return;
    }
    if (std::find(names.begin(), names.end(), name) == names.end()) {
        names.push_back(name);
    }
}

std::string inputNameBoundaryDescription(const std::vector<std::string>& names) {
    std::ostringstream out;
    out << "[";
    for (size_t i = 0; i < names.size(); ++i) {
        if (i != 0) {
            out << ",";
        }
        out << "'" << names[i] << "'";
    }
    out << "]";
    return out.str();
}

struct SavedNetworkArtifactRef {
    std::filesystem::path directory;
    std::string networkName;
};

std::vector<std::string> deployableOutputNamesForSavedEnsemble(Network& referenceMember,
                                                               const std::vector<TrainingRunOutputSignature>& signature) {
    std::set<std::string> reportOnlyOutputNames;
    reportOnlyOutputNames.insert("loss");
    for (const NetworkLossReference& loss : referenceMember.getReportableLosses()) {
        reportOnlyOutputNames.insert(loss.lossName);
    }
    for (const NetworkMetricReference& metric : referenceMember.getReportableMetrics()) {
        reportOnlyOutputNames.insert(metric.metricName);
    }

    std::vector<std::string> names;
    names.reserve(signature.size());
    for (const TrainingRunOutputSignature& item : signature) {
        if (reportOnlyOutputNames.count(item.outputName) == 0) {
            names.push_back(item.outputName);
        }
    }
    return names;
}

std::string safeNetworkNameForSavedEnsemble(std::string_view ensembleGroup) {
    std::string name = "ensemble";
    if (!ensembleGroup.empty()) {
        name += "_";
    }
    bool wroteAnyNameChar = false;
    for (unsigned char ch : ensembleGroup) {
        if (std::isalnum(ch) || ch == '-' || ch == '_' || ch == '.') {
            name.push_back(static_cast<char>(ch));
            wroteAnyNameChar = true;
        } else {
            name.push_back('_');
            wroteAnyNameChar = true;
        }
    }
    if (!wroteAnyNameChar && ensembleGroup.empty()) {
        name += "model";
    }
    return name;
}

void removePathIfExistsForEnsembleSave(const std::filesystem::path& path) {
    std::error_code errorCode;
    if (!std::filesystem::exists(path, errorCode) && !errorCode) {
        return;
    }
    errorCode.clear();
    std::filesystem::remove_all(path, errorCode);
    if (errorCode) {
        throw std::runtime_error("Failed to remove ensemble artifact path '" + path.string() + "': " + errorCode.message());
    }
}

std::string resolvedEnsembleAggregation(const TrainingEnsembleResult& ensemble, std::string aggregation) {
    if (aggregation.empty() || aggregation == "auto") {
        const bool allCompletedWeightsUnit = std::all_of(ensemble.members.begin(), ensemble.members.end(), [](const TrainingEnsembleMemberResult& member) {
            return member.status != TrainingRunStatus::COMPLETED || member.weight == 1.0;
        });
        return allCompletedWeightsUnit ? "mean" : "weighted_mean";
    }
    if (aggregation != "mean" && aggregation != "weighted_mean") {
        throw std::runtime_error("TrainingRunsResult.save_ensemble aggregation must be 'auto', 'mean', or 'weighted_mean'.");
    }
    if (aggregation == "mean") {
        const bool allCompletedWeightsUnit = std::all_of(ensemble.members.begin(), ensemble.members.end(), [](const TrainingEnsembleMemberResult& member) {
            return member.status != TrainingRunStatus::COMPLETED || member.weight == 1.0;
        });
        if (!allCompletedWeightsUnit) {
            throw std::runtime_error("TrainingRunsResult.save_ensemble aggregation='mean' cannot be used with non-unit completed ensemble weights; "
                                     "use aggregation='weighted_mean' or aggregation='auto'.");
        }
    }
    return aggregation;
}

}  // namespace

const char* trainingRunsFailurePolicyName(TrainingRunsFailurePolicy policy) {
    switch (policy) {
        case TrainingRunsFailurePolicy::CONTINUE:
            return "continue";
        case TrainingRunsFailurePolicy::CANCEL_SIBLINGS:
            return "cancel_siblings";
        default:
            return "unknown";
    }
}

namespace {

const TrainingRunInputSignature* findInputSignatureItem(const std::vector<TrainingRunInputSignature>& signature,
                                                       const std::string& inputName) {
    auto it = std::find_if(signature.begin(), signature.end(), [&](const TrainingRunInputSignature& item) {
        return item.inputName == inputName;
    });
    return it == signature.end() ? nullptr : &*it;
}

const TrainingRunOutputSignature* findOutputSignatureItem(const std::vector<TrainingRunOutputSignature>& signature,
                                                         const std::string& outputName) {
    auto it = std::find_if(signature.begin(), signature.end(), [&](const TrainingRunOutputSignature& item) {
        return item.outputName == outputName;
    });
    return it == signature.end() ? nullptr : &*it;
}

std::string inputSignatureItemToString(const TrainingRunInputSignature& item) {
    std::ostringstream out;
    out << item.inputName << ":" << dimensionsToString(item.dimensions) << ":" << item.dataType
        << (item.dimensionsIncludeBatch ? ":batch_included" : ":batch_excluded");
    return out.str();
}

std::string outputSignatureItemToString(const TrainingRunOutputSignature& item) {
    std::ostringstream out;
    out << item.outputName << ":" << dimensionsToString(item.dimensions) << ":" << item.dataType;
    return out.str();
}

struct ResolvedEnsembleLoss {
    std::string lossName{};
    std::string predictionOutputName{};
    std::string targetInputName{};
    std::optional<std::string> weightInputName{};
    std::vector<std::string> requiredInputNames{};
    std::string lossType{};
    double lossWeight = 1.0;
    std::optional<double> quantile{};
    bool predictionsAreLossProbabilities = false;  // NetworkLossReference::predictionsAreLossProbabilities
};

struct ResolvedEnsembleMetric {
    std::string metricName{};
    std::vector<std::string> predictionOutputNames{};
    std::string predictionOutputName{};
    std::optional<std::string> targetInputName{};
    std::optional<std::string> inputSourceName{};
    std::vector<std::string> requiredInputNames{};
    std::string metricType{};
    MetricAggregation aggregation = MetricAggregation::MEAN_BY_EXAMPLE;
};

bool quantilesCompatible(std::optional<double> lhs, std::optional<double> rhs) {
    if (!lhs.has_value() && !rhs.has_value()) {
        return true;
    }
    if (!lhs.has_value() || !rhs.has_value()) {
        return false;
    }
    return std::fabs(lhs.value() - rhs.value()) <= 1.0e-6;
}

bool trainingRunsReportableLossesCompatible(const NetworkLossReference& lhs, const NetworkLossReference& rhs) {
    if (lhs.lossName != rhs.lossName) {
        return false;
    }
    if (std::fabs(lhs.lossWeight - rhs.lossWeight) > 1.0e-6) {
        return false;
    }
    if (lhs.predictionOutputName != rhs.predictionOutputName || lhs.targetInputName != rhs.targetInputName) {
        return false;
    }
    if (lhs.weightInputName != rhs.weightInputName) {
        return false;
    }
    if (lhs.requiredInputNames != rhs.requiredInputNames) {
        return false;
    }
    if (lhs.lossLayerType != rhs.lossLayerType) {
        return false;
    }
    if (!quantilesCompatible(lhs.quantile, rhs.quantile)) {
        return false;
    }
    if (lhs.predictionsAreLossProbabilities != rhs.predictionsAreLossProbabilities) {
        return false;
    }
    return true;
}

std::string trainingRunsReportableLossDescription(const NetworkLossReference& reference) {
    std::ostringstream out;
    out << "loss_name='" << reference.lossName << "'";
    if (!reference.predictionOutputName.empty()) {
        out << ", prediction_output_name='" << reference.predictionOutputName << "'";
        if (reference.predictionsAreLossProbabilities) {
            out << " (the loss's probabilities)";
        }
    }
    out << ", target_input_name='" << reference.targetInputName << "'";
    if (reference.weightInputName.has_value()) {
        out << ", weight_input_name='" << *reference.weightInputName << "'";
    }
    if (reference.quantile.has_value()) {
        out << ", quantile=" << *reference.quantile;
    }
    out << ", required_input_names=" << inputNameBoundaryDescription(reference.requiredInputNames);
    out << ", loss_layer_type='" << reference.lossLayerType << "'";
    out << ", loss_weight=" << reference.lossWeight;
    return out.str();
}


std::map<std::string, NetworkLossReference> trainingRunsReportableLossesByName(
    const std::vector<NetworkLossReference>& reportableLosses,
    const std::string& context) {
    std::map<std::string, NetworkLossReference> byName;
    for (const NetworkLossReference& reference : reportableLosses) {
        auto [it, inserted] = byName.emplace(reference.lossName, reference);
        if (!inserted && !trainingRunsReportableLossesCompatible(it->second, reference)) {
            throw std::runtime_error(context + " found ambiguous graph loss name '" + reference.lossName +
                                     "'. Multiple source losses with that report name have different wiring/configuration: " +
                                     trainingRunsReportableLossDescription(it->second) + "; " +
                                     trainingRunsReportableLossDescription(reference) +
                                     ". Give graph losses unique NetworkOutput names before ensemble evaluation.");
        }
    }
    return byName;
}

std::vector<ResolvedEnsembleLoss> resolveTrainingRunsReportedLosses(
    const std::vector<NetworkLossReference>& reportableLosses,
    const std::vector<std::string>& requestedLossNames,
    const std::string& context) {
    const std::map<std::string, NetworkLossReference> byName = trainingRunsReportableLossesByName(reportableLosses, context);
    if (byName.empty()) {
        if (requestedLossNames.empty()) {
            return {};
        }
        throw std::runtime_error(context + " did not find any reportable graph losses.");
    }

    std::vector<std::string> selectedNames;
    if (requestedLossNames.empty()) {
        selectedNames.reserve(byName.size());
        for (const auto& [lossName, _] : byName) {
            (void)_;
            selectedNames.push_back(lossName);
        }
    } else {
        std::set<std::string> seen;
        for (const std::string& lossName : requestedLossNames) {
            if (lossName.empty()) {
                throw std::runtime_error(context + " contains an empty loss report name.");
            }
            if (!seen.insert(lossName).second) {
                throw std::runtime_error(context + " contains duplicate loss report name '" + lossName + "'.");
            }
            if (byName.find(lossName) == byName.end()) {
                std::ostringstream oss;
                oss << context << " requested loss report '" << lossName << "', but no graph loss with that name exists. Available losses:";
                for (const auto& [availableName, reference] : byName) {
                    oss << " " << availableName << "(" << trainingRunsReportableLossDescription(reference) << ")";
                }
                throw std::runtime_error(oss.str());
            }
            selectedNames.push_back(lossName);
        }
    }

    std::vector<ResolvedEnsembleLoss> resolved;
    resolved.reserve(selectedNames.size());
    for (const std::string& lossName : selectedNames) {
        const NetworkLossReference& reference = byName.at(lossName);
        ResolvedEnsembleLoss loss;
        loss.lossName = reference.lossName;
        loss.predictionOutputName = reference.predictionOutputName;
        loss.targetInputName = reference.targetInputName;
        loss.weightInputName = reference.weightInputName;
        loss.requiredInputNames = reference.requiredInputNames;
        loss.lossType = reference.lossLayerType;
        loss.lossWeight = reference.lossWeight;
        loss.quantile = reference.quantile;
        loss.predictionsAreLossProbabilities = reference.predictionsAreLossProbabilities;
        resolved.push_back(std::move(loss));
    }
    return resolved;
}

bool trainingRunsReportableMetricsCompatible(const NetworkMetricReference& lhs, const NetworkMetricReference& rhs) {
    return lhs.metricName == rhs.metricName && lhs.predictionOutputNames == rhs.predictionOutputNames &&
           lhs.predictionOutputName == rhs.predictionOutputName && lhs.targetInputName == rhs.targetInputName &&
           lhs.inputSourceName == rhs.inputSourceName &&
           lhs.requiredInputNames == rhs.requiredInputNames && lhs.metricLayerType == rhs.metricLayerType &&
           lhs.aggregation == rhs.aggregation;
}

std::string trainingRunsReportableMetricDescription(const NetworkMetricReference& reference) {
    std::ostringstream out;
    out << "metric_name='" << reference.metricName << "'";
    if (!reference.predictionOutputNames.empty()) {
        if (reference.predictionOutputNames.size() == 1) {
            out << ", prediction_output_name='" << reference.predictionOutputNames.front() << "'";
        } else {
            out << ", prediction_output_names=[";
            for (size_t i = 0; i < reference.predictionOutputNames.size(); ++i) {
                if (i != 0) {
                    out << ",";
                }
                out << "'" << reference.predictionOutputNames[i] << "'";
            }
            out << "]";
        }
    }
    if (reference.targetInputName.has_value()) {
        out << ", target_input_name='" << *reference.targetInputName << "'";
    }
    if (reference.inputSourceName.has_value()) {
        out << ", input_source_name='" << *reference.inputSourceName << "'";
    }
    out << ", required_input_names=" << inputNameBoundaryDescription(reference.requiredInputNames);
    out << ", metric_layer_type='" << reference.metricLayerType << "'";
    out << ", aggregation='" << metricAggregationName(reference.aggregation) << "'";
    return out.str();
}

std::map<std::string, NetworkMetricReference> trainingRunsReportableMetricsByName(
    const std::vector<NetworkMetricReference>& reportableMetrics,
    const std::string& context) {
    std::map<std::string, NetworkMetricReference> byName;
    for (const NetworkMetricReference& reference : reportableMetrics) {
        auto [it, inserted] = byName.emplace(reference.metricName, reference);
        if (!inserted && !trainingRunsReportableMetricsCompatible(it->second, reference)) {
            throw std::runtime_error(context + " found ambiguous graph metric name '" + reference.metricName +
                                     "'. Multiple source metrics with that report name have different wiring/configuration: " +
                                     trainingRunsReportableMetricDescription(it->second) + "; " +
                                     trainingRunsReportableMetricDescription(reference) +
                                     ". Give graph metrics unique NetworkOutput names before ensemble evaluation.");
        }
    }
    return byName;
}

std::vector<ResolvedEnsembleMetric> resolveTrainingRunsReportedMetrics(
    const std::vector<NetworkMetricReference>& reportableMetrics,
    const std::vector<std::string>& requestedMetricNames,
    const std::string& context) {
    const std::map<std::string, NetworkMetricReference> byName = trainingRunsReportableMetricsByName(reportableMetrics, context);
    if (byName.empty()) {
        if (requestedMetricNames.empty()) {
            return {};
        }
        throw std::runtime_error(context + " did not find any reportable graph metrics.");
    }

    std::vector<std::string> selectedNames;
    if (requestedMetricNames.empty()) {
        selectedNames.reserve(byName.size());
        for (const auto& [metricName, _] : byName) {
            (void)_;
            selectedNames.push_back(metricName);
        }
    } else {
        std::set<std::string> seen;
        for (const std::string& metricName : requestedMetricNames) {
            if (metricName.empty()) {
                throw std::runtime_error(context + " contains an empty metric report name.");
            }
            if (!seen.insert(metricName).second) {
                throw std::runtime_error(context + " contains duplicate metric report name '" + metricName + "'.");
            }
            if (byName.find(metricName) == byName.end()) {
                std::ostringstream oss;
                oss << context << " requested metric report '" << metricName << "', but no graph metric with that name exists. Available metrics:";
                for (const auto& [availableName, reference] : byName) {
                    oss << " " << availableName << "(" << trainingRunsReportableMetricDescription(reference) << ")";
                }
                throw std::runtime_error(oss.str());
            }
            selectedNames.push_back(metricName);
        }
    }

    std::vector<ResolvedEnsembleMetric> resolved;
    resolved.reserve(selectedNames.size());
    for (const std::string& metricName : selectedNames) {
        const NetworkMetricReference& reference = byName.at(metricName);
        ResolvedEnsembleMetric metric;
        metric.metricName = reference.metricName;
        metric.predictionOutputNames = reference.predictionOutputNames;
        metric.predictionOutputName = reference.predictionOutputName;
        metric.targetInputName = reference.targetInputName;
        metric.inputSourceName = reference.inputSourceName;
        metric.requiredInputNames = reference.requiredInputNames;
        metric.metricType = reference.metricLayerType;
        metric.aggregation = reference.aggregation;
        resolved.push_back(std::move(metric));
    }
    return resolved;
}

bool trainingRunsLossCanParticipateInComposedEvaluation(const ResolvedEnsembleLoss& loss) {
    // A composed loss needs an explicit prediction cut point so member predictions
    // can be averaged before the loss is reconstructed. A loss whose prediction is
    // hidden remains reportable on its source network, but it cannot be represented
    // by an ensemble evaluator without cloning one member's private prediction path.
    return !loss.predictionOutputName.empty();
}

bool trainingRunsMetricCanParticipateInComposedEvaluation(const ResolvedEnsembleMetric& metric) {
    // A composed metric must have an explicit semantic cut point: either one
    // or more ensemble-averaged predictions or a direct source input. The required input
    // boundary supplies auxiliary values but must not by itself authorize cloning
    // an arbitrary hidden member subgraph from the reference model.
    return !metric.predictionOutputNames.empty() || metric.inputSourceName.has_value();
}


struct TrainingRunsReportNameSelections {
    std::optional<std::vector<std::string>> lossNames{};
    std::optional<std::vector<std::string>> metricNames{};
};

std::string trainingRunsAvailableReportsDescription(const std::map<std::string, NetworkLossReference>& lossByName,
                                                    const std::map<std::string, NetworkMetricReference>& metricByName) {
    std::ostringstream oss;
    oss << " Available reports:";
    for (const auto& [name, reference] : lossByName) {
        oss << " " << name << "(loss: " << trainingRunsReportableLossDescription(reference) << ")";
    }
    for (const auto& [name, reference] : metricByName) {
        oss << " " << name << "(metric: " << trainingRunsReportableMetricDescription(reference) << ")";
    }
    return oss.str();
}

TrainingRunsReportNameSelections splitTrainingRunsRequestedReportsByKind(
    const std::vector<NetworkLossReference>& reportableLosses,
    const std::vector<NetworkMetricReference>& reportableMetrics,
    const std::vector<std::string>& requestedReportNames,
    const std::string& context) {
    TrainingRunsReportNameSelections selections;
    if (requestedReportNames.empty()) {
        return selections;
    }

    selections.lossNames = std::vector<std::string>{};
    selections.metricNames = std::vector<std::string>{};
    const std::map<std::string, NetworkLossReference> lossByName = trainingRunsReportableLossesByName(reportableLosses, context);
    const std::map<std::string, NetworkMetricReference> metricByName = trainingRunsReportableMetricsByName(reportableMetrics, context);

    std::set<std::string> seen;
    for (const std::string& reportName : requestedReportNames) {
        if (reportName.empty()) {
            throw std::runtime_error(context + " contains an empty report name.");
        }
        if (!seen.insert(reportName).second) {
            throw std::runtime_error(context + " contains duplicate report name '" + reportName + "'.");
        }
        const bool isLoss = lossByName.find(reportName) != lossByName.end();
        const bool isMetric = metricByName.find(reportName) != metricByName.end();
        if (isLoss && isMetric) {
            throw std::runtime_error(context + " requested report '" + reportName +
                                     "', but that name is ambiguous because both a graph loss and a graph metric use it. "
                                     "Give the NetworkOutput reports unique names.");
        }
        if (!isLoss && !isMetric) {
            throw std::runtime_error(context + " requested report '" + reportName +
                                     "', but no reportable graph loss or metric with that name exists." +
                                     trainingRunsAvailableReportsDescription(lossByName, metricByName));
        }
        if (isLoss) {
            selections.lossNames->push_back(reportName);
        } else {
            selections.metricNames->push_back(reportName);
        }
    }
    return selections;
}

std::vector<ResolvedEnsembleLoss> resolveTrainingRunsSelectedLossReports(
    const std::vector<NetworkLossReference>& reportableLosses,
    const std::optional<std::vector<std::string>>& requestedLossNames,
    const std::string& context) {
    if (requestedLossNames.has_value() && requestedLossNames->empty()) {
        return {};
    }
    static const std::vector<std::string> all;
    return resolveTrainingRunsReportedLosses(reportableLosses, requestedLossNames.has_value() ? *requestedLossNames : all, context);
}

std::vector<ResolvedEnsembleMetric> resolveTrainingRunsSelectedMetricReports(
    const std::vector<NetworkMetricReference>& reportableMetrics,
    const std::optional<std::vector<std::string>>& requestedMetricNames,
    const std::string& context) {
    if (requestedMetricNames.has_value() && requestedMetricNames->empty()) {
        return {};
    }
    static const std::vector<std::string> all;
    return resolveTrainingRunsReportedMetrics(reportableMetrics, requestedMetricNames.has_value() ? *requestedMetricNames : all, context);
}

bool trainingRunsReportNameExists(const std::vector<NetworkLossReference>& reportableLosses,
                                  const std::vector<NetworkMetricReference>& reportableMetrics,
                                  const std::string& reportName) {
    for (const NetworkLossReference& loss : reportableLosses) {
        if (loss.lossName == reportName) {
            return true;
        }
    }
    for (const NetworkMetricReference& metric : reportableMetrics) {
        if (metric.metricName == reportName) {
            return true;
        }
    }
    return false;
}

std::vector<std::string> filterRequestedReportNamesToAvailable(const std::vector<NetworkLossReference>& reportableLosses,
                                                               const std::vector<NetworkMetricReference>& reportableMetrics,
                                                               const std::vector<std::string>& requestedReportNames) {
    if (requestedReportNames.empty()) {
        return {};
    }
    std::vector<std::string> filtered;
    filtered.reserve(requestedReportNames.size());
    for (const std::string& reportName : requestedReportNames) {
        if (trainingRunsReportNameExists(reportableLosses, reportableMetrics, reportName)) {
            filtered.push_back(reportName);
        }
    }
    return filtered;
}

}  // namespace

bool TrainingEnsembleResult::allCompleted() const {
    return !members.empty() && std::all_of(members.begin(), members.end(), [](const TrainingEnsembleMemberResult& member) {
        return member.status == TrainingRunStatus::COMPLETED;
    });
}

bool TrainingEnsembleResult::anyFailed() const {
    return std::any_of(members.begin(), members.end(), [](const TrainingEnsembleMemberResult& member) {
        return member.status == TrainingRunStatus::FAILED || member.status == TrainingRunStatus::OUT_OF_MEMORY ||
               member.status == TrainingRunStatus::INTERRUPTED;
    });
}

size_t TrainingEnsembleResult::successfulModels() const {
    return static_cast<size_t>(std::count_if(members.begin(), members.end(), [](const TrainingEnsembleMemberResult& member) {
        return member.status == TrainingRunStatus::COMPLETED;
    }));
}

bool TrainingEnsembleResult::hasEnoughSuccessfulModels() const {
    return successfulModels() >= requiredSuccessfulModels();
}

double TrainingEnsembleResult::totalWeight() const {
    double total = 0.0;
    for (const TrainingEnsembleMemberResult& member : members) {
        total += member.weight;
    }
    return total;
}

std::map<std::string, size_t> TrainingEnsembleResult::statusCounts() const {
    std::map<std::string, size_t> counts;
    for (const TrainingEnsembleMemberResult& member : members) {
        counts[trainingRunStatusName(member.status)] += 1;
    }
    return counts;
}

bool TrainingRunsResult::allCompleted() const {
    return std::all_of(results.begin(), results.end(), [](const TrainingRunResult& result) { return result.completed(); });
}

bool TrainingRunsResult::anyFailed() const {
    return std::any_of(results.begin(), results.end(), [](const TrainingRunResult& result) { return result.failed(); });
}

bool TrainingRunsResult::anyCancelled() const {
    return std::any_of(results.begin(), results.end(), [](const TrainingRunResult& result) { return result.cancelled(); });
}

namespace {

void saveEnsembleNetworkArtifact(const TrainingEnsembleResult& ensembleResult,
                                 const std::vector<SavedNetworkArtifactRef>& memberArtifacts,
                                 const std::string& aggregation,
                                 const std::filesystem::path& artifactDirectory,
                                 bool overwriteNetworkArchive);

}  // namespace

std::map<std::string, size_t> TrainingRunsResult::statusCounts() const {
    std::map<std::string, size_t> counts;
    for (const TrainingRunResult& result : results) {
        counts[trainingRunStatusName(result.status)] += 1;
    }
    return counts;
}

const TrainingRunResult& TrainingRunsResult::at(size_t index) const {
    if (index >= results.size()) {
        throw std::out_of_range("TrainingRunsResult index is out of range.");
    }
    return results[index];
}

const TrainingRunResult& TrainingRunsResult::at(std::string_view runName) const {
    const auto it = std::find_if(results.begin(), results.end(), [runName](const TrainingRunResult& result) {
        return result.runName == runName;
    });
    if (it == results.end()) {
        throw std::out_of_range("TrainingRunsResult does not contain run name '" + std::string(runName) + "'.");
    }
    return *it;
}

const TrainingEnsembleResult& TrainingRunsResult::ensemble(std::string_view ensembleGroup) const {
    const auto it = std::find_if(ensembles_.begin(), ensembles_.end(), [ensembleGroup](const TrainingEnsembleResult& result) {
        return result.ensembleGroup == ensembleGroup;
    });
    if (it == ensembles_.end()) {
        throw std::out_of_range("TrainingRunsResult does not contain ensemble group '" + std::string(ensembleGroup) + "'.");
    }
    return *it;
}

std::string TrainingRunsResult::saveEnsemble(std::string_view ensembleGroup,
                                             const std::string& directory,
                                             std::string aggregation,
                                             bool overwrite) const {
    if (directory.empty()) {
        throw std::runtime_error("TrainingRunsResult.save_ensemble directory must not be empty.");
    }

    const TrainingEnsembleResult& ensembleResult = ensemble(ensembleGroup);
    if (ensembleResult.empty()) {
        throw std::runtime_error("TrainingRunsResult.save_ensemble cannot save empty ensemble group '" +
                                 std::string(ensembleGroup) + "'.");
    }
    if (!ensembleResult.hasEnoughSuccessfulModels()) {
        throw std::runtime_error("TrainingRunsResult.save_ensemble requires ensemble group '" + std::string(ensembleGroup) +
                                 "' to have at least " + std::to_string(ensembleResult.requiredSuccessfulModels()) +
                                 " completed member(s); only " + std::to_string(ensembleResult.successfulModels()) +
                                 " completed.");
    }

    std::map<std::string, const TrainingRunResult*> resultByRunName;
    for (const TrainingRunResult& result : results) {
        resultByRunName.emplace(result.runName, &result);
    }

    const std::string resolvedAggregation = resolvedEnsembleAggregation(ensembleResult, std::move(aggregation));
    const std::filesystem::path artifactDirectory(directory);
    std::error_code errorCode;
    if (std::filesystem::exists(artifactDirectory, errorCode) && !overwrite) {
        throw std::runtime_error("TrainingRunsResult.save_ensemble output directory already exists: " + artifactDirectory.string());
    }
    if (errorCode) {
        throw std::runtime_error("Failed to inspect ensemble output directory '" + artifactDirectory.string() + "': " + errorCode.message());
    }
    if (overwrite) {
        removePathIfExistsForEnsembleSave(artifactDirectory);
    }

    std::vector<SavedNetworkArtifactRef> completedMemberArtifacts;
    completedMemberArtifacts.reserve(ensembleResult.members.size());
    for (const TrainingEnsembleMemberResult& member : ensembleResult.members) {
        if (member.status != TrainingRunStatus::COMPLETED) {
            continue;
        }
        const auto resultIt = resultByRunName.find(member.runName);
        if (resultIt == resultByRunName.end()) {
            throw std::runtime_error("TrainingRunsResult.save_ensemble could not find run result for member '" + member.runName + "'.");
        }
        const TrainingRunResult& result = *resultIt->second;
        if (!result.savedModelDirectory.has_value() || result.savedModelDirectory->empty()) {
            throw std::runtime_error("TrainingRunsResult.save_ensemble requires member '" + member.runName +
                                     "' to have a trainer save_model_dir / saved_model_dir artifact.");
        }
        if (!result.savedModelNetworkName.has_value() || result.savedModelNetworkName->empty()) {
            throw std::runtime_error("TrainingRunsResult.save_ensemble requires member '" + member.runName +
                                     "' to record the saved model network name.");
        }
        completedMemberArtifacts.push_back(
            SavedNetworkArtifactRef{selectedTrainingArtifactModelDirectory(*result.savedModelDirectory), *result.savedModelNetworkName});
    }

    // save_ensemble produces a regular Thor Network artifact.  Member artifacts
    // and manifests are not copied into the deployable artifact.
    saveEnsembleNetworkArtifact(ensembleResult,
                                completedMemberArtifacts,
                                resolvedAggregation,
                                artifactDirectory,
                                /*overwriteNetworkArchive=*/true);

    return artifactDirectory.string();
}

TrainingRuns::TrainingRuns(std::vector<TrainingRunsSpec> runs,
                           TrainingRunsFailurePolicy failurePolicy,
                           double maxSummaryLogsPerSecond,
                           std::optional<size_t> maxParallelRuns,
                           std::map<std::string, size_t> minSuccessfulModels,
                           std::optional<std::string> repositoryDirectory)
    : runs(std::move(runs)),
      failurePolicy(failurePolicy),
      maxSummaryLogsPerSecond(maxSummaryLogsPerSecond),
      maxParallelRuns(maxParallelRuns),
      minSuccessfulModels(std::move(minSuccessfulModels)),
      repositoryDirectory(std::move(repositoryDirectory)) {
    const auto constructionStart = std::chrono::steady_clock::now();
    std::fprintf(stderr, "INFO TrainingRuns startup validation starting: runs=%zu\n", this->runs.size());
    std::fflush(stderr);

    if (!std::isfinite(maxSummaryLogsPerSecond) || maxSummaryLogsPerSecond < 0.0) {
        throw std::runtime_error("TrainingRuns maxSummaryLogsPerSecond must be finite and >= 0.");
    }
    if (maxParallelRuns.has_value() && maxParallelRuns.value() == 0) {
        throw std::runtime_error("TrainingRuns maxParallelRuns must be >= 1 when specified.");
    }
    if (this->repositoryDirectory.has_value()) {
        if (this->repositoryDirectory->empty()) {
            throw std::runtime_error("TrainingRuns repositoryDirectory must not be empty when specified.");
        }
        std::error_code errorCode;
        const std::filesystem::path root(*this->repositoryDirectory);
        const bool exists = std::filesystem::exists(root, errorCode);
        if (errorCode) {
            throw std::runtime_error("TrainingRuns could not inspect repositoryDirectory '" + root.string() +
                                     "': " + errorCode.message());
        }
        if (exists && !std::filesystem::is_directory(root, errorCode)) {
            if (errorCode) {
                throw std::runtime_error("TrainingRuns could not inspect repositoryDirectory '" + root.string() +
                                         "': " + errorCode.message());
            }
            throw std::runtime_error("TrainingRuns repositoryDirectory '" + root.string() +
                                     "' exists but is not a directory.");
        }
    }
    validateRunSpecs();
    validateMinSuccessfulModels();

    const double constructionElapsedMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - constructionStart).count();
    std::fprintf(stderr,
                 "INFO TrainingRuns startup validation completed: runs=%zu elapsed_ms=%.1f\n",
                 this->runs.size(),
                 constructionElapsedMs);
    std::fflush(stderr);
}

size_t TrainingRuns::getEffectiveMaxParallelRuns() const {
    if (!maxParallelRuns.has_value()) {
        return runs.size();
    }
    return std::min(maxParallelRuns.value(), runs.size());
}

std::filesystem::path TrainingRuns::repositoryModelDirectoryForRun(
    const TrainingRunsSpec& spec, const std::optional<std::string>& phaseHistoryLabel) const {
    if (!repositoryDirectory.has_value()) {
        throw std::logic_error("TrainingRuns repository model directory requested without repositoryDirectory.");
    }
    const std::string stageName = phaseHistoryLabel.has_value() && !phaseHistoryLabel->empty()
        ? phaseHistoryLabel.value()
        : "standalone";
    return std::filesystem::path(repositoryDirectory.value()) /
           "runs" / trainingRepositoryPathComponent(spec.runName) /
           "stages" / trainingRepositoryPathComponent(stageName) / "model";
}

std::filesystem::path TrainingRuns::repositorySplitManifestPathForRun(
    const TrainingRunsSpec& spec) const {
    if (!repositoryDirectory.has_value()) {
        throw std::logic_error("TrainingRuns repository split manifest requested without repositoryDirectory.");
    }
    return std::filesystem::path(repositoryDirectory.value()) /
           "runs" / trainingRepositoryPathComponent(spec.runName) / "split_manifest.json";
}

void TrainingRuns::configureRepositorySplitsForFit() {
    if (!repositoryDirectory.has_value()) {
        for (const TrainingRunsSpec& spec : runs) {
            THOR_THROW_IF_FALSE(spec.trainer != nullptr);
            const std::shared_ptr<const TrainingData> data = spec.trainer->getTrainingData();
            if (data == nullptr || !data->hasSplits()) {
                throw std::runtime_error(
                    "TrainingRuns run '" + spec.runName +
                    "' has no dataset split manifest. A split may be omitted only when repository_dir "
                    "resumes a run with a previously persisted split.");
            }
        }
        return;
    }

    static std::atomic<uint64_t> splitTemporarySequence{0};
    for (TrainingRunsSpec& spec : runs) {
        THOR_THROW_IF_FALSE(spec.trainer != nullptr);
        const std::shared_ptr<const TrainingData> configuredData = spec.trainer->getTrainingData();
        if (configuredData == nullptr || configuredData->getDataset() == nullptr) {
            throw std::runtime_error(
                "TrainingRuns run '" + spec.runName + "' requires TrainingData with a dataset.");
        }

        const std::filesystem::path splitPath = repositorySplitManifestPathForRun(spec);
        std::error_code errorCode;
        const bool splitExists = std::filesystem::exists(splitPath, errorCode);
        if (errorCode) {
            throw std::runtime_error(
                "TrainingRuns could not inspect persisted split manifest '" + splitPath.string() +
                "': " + errorCode.message());
        }

        if (splitExists) {
            std::optional<DatasetSplitManifest> persistedSplit;
            try {
                persistedSplit.emplace(DatasetSplitManifest::load(splitPath));
                persistedSplit->validateAgainst(*configuredData->getDataset());
            } catch (const std::exception& error) {
                throw std::runtime_error(
                    "TrainingRuns run '" + spec.runName +
                    "' cannot resume because its persisted dataset split is incompatible with the supplied dataset: " +
                    error.what());
            }

            THOR_THROW_IF_FALSE(persistedSplit.has_value());
            if (configuredData->hasSplits()) {
                std::fprintf(
                    stderr,
                    "Thor warning: TrainingRuns run '%s' is resuming from repository '%s'. "
                    "A dataset split was supplied for the resumed run, but the persisted original split "
                    "is authoritative and will be used instead. Pass splits=None when constructing "
                    "TrainingData for resume if you do not need to provide a throwaway split.\n",
                    spec.runName.c_str(),
                    repositoryDirectory->c_str());
                std::fflush(stderr);
            }

            spec.trainer->trainingData = std::make_shared<TrainingData>(
                configuredData->getDataset(),
                std::move(persistedSplit.value()),
                configuredData->getBatching(),
                configuredData->getAccessPolicy(),
                configuredData->getDatasetName());
            continue;
        }

        const std::filesystem::path runDirectory = splitPath.parent_path();
        const std::filesystem::path stagesDirectory = runDirectory / "stages";
        errorCode.clear();
        const bool stagesExist = std::filesystem::exists(stagesDirectory, errorCode);
        if (errorCode) {
            throw std::runtime_error(
                "TrainingRuns could not inspect repository stages for run '" + spec.runName +
                "': " + errorCode.message());
        }
        if (stagesExist) {
            throw std::runtime_error(
                "TrainingRuns run '" + spec.runName +
                "' has checkpoint stage state but no persisted dataset split manifest. Refusing to resume because "
                "the original train/validation split cannot be established.");
        }
        if (!configuredData->hasSplits()) {
            throw std::runtime_error(
                "TrainingRuns run '" + spec.runName +
                "' is starting a new repository-backed run and requires a dataset split manifest.");
        }

        configuredData->getSplits().validateAgainst(*configuredData->getDataset());
        Thor::FilesystemDurability::createDirectoriesDurably(runDirectory);
        const uint64_t sequence = splitTemporarySequence.fetch_add(1, std::memory_order_relaxed);
        const std::filesystem::path temporarySplitPath =
            runDirectory /
            (".split_manifest.json.tmp." + std::to_string(static_cast<uint64_t>(::getpid())) + "." +
             std::to_string(sequence));
        try {
            configuredData->getSplits().save(temporarySplitPath);
            Thor::FilesystemDurability::syncFile(temporarySplitPath);
            Thor::FilesystemDurability::durableRename(temporarySplitPath, splitPath);
        } catch (...) {
            std::error_code cleanupError;
            std::filesystem::remove(temporarySplitPath, cleanupError);
            throw;
        }
    }
}

void TrainingRuns::configureRepositoryArtifactsForFit(
    const std::vector<std::optional<std::string>>& phaseHistoryLabels) {
    if (!repositoryDirectory.has_value()) {
        return;
    }
    if (phaseHistoryLabels.size() != runs.size()) {
        throw std::logic_error("TrainingRuns repository phase-label count does not match run count.");
    }

    std::set<std::string> normalizedDirectories;
    for (size_t i = 0; i < runs.size(); ++i) {
        TrainingRunsSpec& spec = runs[i];
        THOR_THROW_IF_FALSE(spec.trainer != nullptr);
        if (spec.trainer->saveModelDirectory.has_value() &&
            !spec.trainer->saveModelDirectoryManagedByTrainingRuns) {
            throw std::runtime_error(
                "TrainingRuns run '" + spec.runName +
                "' configures trainer save_model_dir while TrainingRuns repository_dir is also configured. "
                "Let TrainingRuns own member artifact paths when repository_dir is used.");
        }

        const std::filesystem::path modelDirectory =
            repositoryModelDirectoryForRun(spec, phaseHistoryLabels[i]);
        const std::string normalized = normalizedOutputPathForCollisionCheck(modelDirectory.string());
        if (!normalizedDirectories.insert(normalized).second) {
            throw std::runtime_error(
                "TrainingRuns repository path collision for run '" + spec.runName +
                "' at '" + normalized + "'.");
        }

        std::error_code errorCode;
        const bool artifactExists = std::filesystem::exists(modelDirectory, errorCode);
        if (errorCode) {
            throw std::runtime_error("TrainingRuns could not inspect repository-managed model artifact '" +
                                     modelDirectory.string() + "': " + errorCode.message());
        }
        const std::filesystem::path checkpointRepository =
            ThorImplementation::TrainingCheckpointRepository::repositoryDirectoryForModelArtifact(modelDirectory);
        errorCode.clear();
        const bool checkpointRepositoryExists = std::filesystem::exists(checkpointRepository, errorCode);
        if (errorCode) {
            throw std::runtime_error("TrainingRuns could not inspect checkpoint repository '" +
                                     checkpointRepository.string() + "': " + errorCode.message());
        }
        if (artifactExists && !checkpointRepositoryExists) {
            throw std::runtime_error(
                "TrainingRuns repository-managed model artifact '" + modelDirectory.string() +
                "' already exists without its checkpoint repository. Refusing to overwrite an unrelated artifact.");
        }

        // A TrainingRuns repository is intentionally reopenable. Trainer's
        // legacy save_model_overwrite gate predates the durable CURRENT/BEST/
        // COMPLETED protocol, so repository-owned artifacts always permit the
        // native finalizer to recognize or replace the artifact root that is
        // transactionally paired with this stage repository.
        spec.trainer->saveModelDirectory = modelDirectory.string();
        spec.trainer->saveModelOverwrite = true;
        spec.trainer->saveModelDirectoryManagedByTrainingRuns = true;
    }
}

bool TrainingRuns::hasEnsembleGroups() const {
    return std::any_of(runs.begin(), runs.end(), [](const TrainingRunsSpec& spec) { return spec.ensembleGroup.has_value(); });
}

void TrainingRuns::validateEnsembleArtifactsForFit(const TrainingRunsEvaluationOptions& evaluationOptions) const {
    if (!hasEnsembleGroups()) {
        return;
    }
    if (!evaluationOptions.evaluateTrainingPopulation && evaluationOptions.testData == nullptr) {
        return;
    }

    for (const TrainingRunsSpec& spec : runs) {
        if (!spec.ensembleGroup.has_value()) {
            continue;
        }
        const std::optional<std::string>& saveModelDirectory = spec.trainer->getSaveModelDirectory();
        if (!saveModelDirectory.has_value()) {
            throw std::runtime_error(
                "TrainingRuns ensemble evaluation requires run '" + spec.runName +
                "' to configure trainer save_model_dir so its trained model artifact can be reloaded for post-fit ensemble inference.");
        }
    }
}


TrainingRunsResult TrainingRuns::fit(uint32_t epochs) { return fit(TrainerFitOptions{epochs}); }

TrainingRunsResult TrainingRuns::fit(uint32_t epochs, std::shared_ptr<const TrainingData> testData) {
    TrainingRunsEvaluationOptions evaluationOptions;
    evaluationOptions.testData = std::move(testData);
    return fit(TrainerFitOptions{epochs}, evaluationOptions);
}

TrainingRunsResult TrainingRuns::fit(const TrainerFitOptions& options) {
    return fit(options, TrainingRunsSessionOptions{});
}

TrainingRunsResult TrainingRuns::fit(const TrainerFitOptions& options, const TrainingRunsEvaluationOptions& evaluationOptions) {
    TrainingRunsSessionOptions sessionOptions;
    sessionOptions.evaluation = evaluationOptions;
    return fit(options, sessionOptions);
}

TrainingRunsResult TrainingRuns::fit(const TrainerFitOptions& options, const TrainingRunsSessionOptions& sessionOptions) {
    restartConditions = sessionOptions.restartConditions;
    earlyCompletionRules = sessionOptions.earlyCompletionRules;
    reports = sessionOptions.reports;

    const TrainingRunsEvaluationOptions& evaluationOptions = sessionOptions.evaluation;

    // The repository's split is a member-level training invariant shared by
    // every stage. Establish or restore it before deriving stage artifact
    // paths or constructing any training sessions. On resume the persisted
    // split is authoritative over a newly supplied split.
    configureRepositorySplitsForFit();

    std::vector<std::optional<std::string>> phaseHistoryLabels;
    phaseHistoryLabels.reserve(runs.size());
    for (const TrainingRunsSpec& spec : runs) {
        phaseHistoryLabels.push_back(spec.trainer->currentTrainingPhaseHistoryLabel());
    }
    configureRepositoryArtifactsForFit(phaseHistoryLabels);

    const auto fitPreflightStart = std::chrono::steady_clock::now();
    std::fprintf(stderr, "INFO TrainingRuns fit preflight validation starting: runs=%zu\n", runs.size());
    std::fflush(stderr);
    validateFitOptions(options);
    validateRestartConditions();
    validateEarlyCompletionRules();

    const auto lossValidationStart = std::chrono::steady_clock::now();
    std::fprintf(stderr, "INFO TrainingRuns validating reported losses\n");
    std::fflush(stderr);
    validateReportedLosses();
    std::fprintf(stderr,
                 "INFO TrainingRuns validated reported losses: elapsed_ms=%.1f\n",
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - lossValidationStart).count());
    std::fflush(stderr);

    const auto metricValidationStart = std::chrono::steady_clock::now();
    std::fprintf(stderr, "INFO TrainingRuns validating reported metrics\n");
    std::fflush(stderr);
    validateReportedMetrics();
    std::fprintf(stderr,
                 "INFO TrainingRuns validated reported metrics: elapsed_ms=%.1f\n",
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - metricValidationStart).count());
    std::fflush(stderr);

    if (evaluationOptions.testData != nullptr) {
        validateTestData(*evaluationOptions.testData);
    }
    validateEnsembleArtifactsForFit(evaluationOptions);
    std::fprintf(stderr,
                 "INFO TrainingRuns fit preflight validation completed: runs=%zu elapsed_ms=%.1f\n",
                 runs.size(),
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - fitPreflightStart).count());
    std::fflush(stderr);

    TrainingCancellationSource cancellationSource;
    std::vector<TrainingRunResult> results;
    results.reserve(runs.size());
    for (const TrainingRunsSpec& spec : runs) {
        TrainingRunResult result;
        result.runName = spec.runName;
        result.ensembleGroup = spec.ensembleGroup;
        result.ensembleWeight = spec.ensembleWeight;
        result.status = TrainingRunStatus::NOT_STARTED;
        results.push_back(std::move(result));
    }

    auto statsReporter =
        std::make_shared<TrainingRunsStatsReporter>(stdout, combinedTrainingRunsColorMode(runs), maxSummaryLogsPerSecond);
    std::vector<std::vector<std::string>> phaseReportOrders;
    phaseReportOrders.reserve(runs.size());
    for (const TrainingRunsSpec& spec : runs) {
        const TrainingRuntimeConfig& runtime = spec.trainer->getRuntimeConfig();
        phaseReportOrders.push_back(reportedScalarTensorNamesForSpec(spec));
        statsReporter->configureRun(spec.runName,
                                    TrainingRunsStatsReporter::RunConfig{runtime.statsIntervalSeconds,
                                                                         spec.ensembleGroup,
                                                                         spec.ensembleWeight,
                                                                         phaseReportOrders.back()});
    }

    const size_t maxActiveRuns = getEffectiveMaxParallelRuns();
    std::mutex resultMutex;
    std::mutex schedulingMutex;
    std::condition_variable schedulingChanged;
    std::vector<std::thread> workers(runs.size());
    std::vector<bool> workerStarted(runs.size(), false);
    std::vector<bool> workerFinished(runs.size(), false);
    std::vector<bool> workerJoined(runs.size(), false);
    std::atomic_bool cancellationRequestedByFailure{false};
    auto initialDeviceStartupOrder =
        std::make_shared<InitialDeviceStartupOrder>(runs.size());

    auto launchWorker = [&](size_t i) {
        workerStarted[i] = true;
        workers[i] = std::thread([this,
                                  &options,
                                  &cancellationSource,
                                  &results,
                                  &resultMutex,
                                  &schedulingMutex,
                                  &schedulingChanged,
                                  &workerFinished,
                                  &cancellationRequestedByFailure,
                                  &phaseHistoryLabels,
                                  &phaseReportOrders,
                                  initialDeviceStartupOrder,
                                  statsReporter,
                                  i]() {
            TrainingRunResult result;
            result.runName = runs[i].runName;
            result.ensembleGroup = runs[i].ensembleGroup;
            result.ensembleWeight = runs[i].ensembleWeight;
            result.status = TrainingRunStatus::STARTING;

            {
                std::lock_guard<std::mutex> lock(resultMutex);
                results[i] = result;
            }
            statsReporter->markRunStarting(runs[i].runName);

            const TrainingRunStatusCallback statusCallback =
                [&results, &resultMutex, statsReporter, i, this](TrainingRunStatus status) {
                    {
                        std::lock_guard<std::mutex> lock(resultMutex);
                        results[i].status = status;
                    }
                    statsReporter->markRunStatus(runs[i].runName, status);
                };

            try {
                // The reporter is shared by every active run. A per-run Trainer
                // flush must not wait for that global queue to become empty while
                // sibling runs are still producing stats; doing so delays fit()
                // return, terminal status publication, and GPU residency release.
                // TrainingRuns flushes the shared reporter after all workers join.
                TrainingStatsSinkObserver observer(
                    statsReporter, runs[i].runName, /*flushSinkOnFlush=*/false);
                const std::vector<std::string>& reportedScalarTensorNames = phaseReportOrders[i];
                const std::set<std::string> additionalScalarTensorsToReport(reportedScalarTensorNames.begin(), reportedScalarTensorNames.end());
                const TrainingCancellationToken cancellationToken =
                    cancellationSource.token();
                const InitialDeviceStartupSequencer startupSequencer =
                    [initialDeviceStartupOrder, i, cancellationToken](
                        const std::function<void()>& reserveStartupTurn) {
                        initialDeviceStartupOrder->reserveInRunOrder(
                            i, cancellationToken, reserveStartupTurn);
                    };
                result = runs[i].trainer->fitTrainingRun(runs[i].runName,
                                                          options,
                                                          observer,
                                                          cancellationToken,
                                                          restartConditionsForRun(runs[i]),
                                                          earlyCompletionPoliciesForRun(runs[i]),
                                                          additionalScalarTensorsToReport,
                                                          startupSequencer,
                                                          statusCallback);
            } catch (...) {
                result = TrainingRunResult::fromException(runs[i].runName, std::current_exception());
            }
            // A non-native executor may never consume the sequencing hook, and
            // validation may fail before the native runner reaches startup. Do
            // not let either case block all later run indices.
            initialDeviceStartupOrder->abandon(i);
            result.ensembleGroup = runs[i].ensembleGroup;
            result.ensembleWeight = runs[i].ensembleWeight;
            if (!result.savedModelDirectory.has_value()) {
                result.savedModelDirectory = runs[i].trainer->getSaveModelDirectory();
            }
            if (!result.savedModelNetworkName.has_value() && runs[i].trainer->getNetwork() != nullptr) {
                result.savedModelNetworkName = runs[i].trainer->getNetwork()->getNetworkName();
            }
            const bool failedOrCancelled = result.failed() || result.cancelled();
            const bool completedWithArtifact = result.completed() && result.savedModelDirectory.has_value();
            if (failedOrCancelled || completedWithArtifact) {
                // TrainingRuns never consumes a failed/cancelled member's live
                // placement.  Release it before publishing the terminal worker
                // state so a later sibling cannot race placement against stale
                // GPU residency from this run. Completed members are likewise
                // releasable once their persisted artifact is finalized; members
                // without an artifact retain the historical in-memory behavior.
                try {
                    runs[i].trainer->releasePlacedNetworkAfterLastFit();
                } catch (const std::exception& cleanupError) {
                    const std::string cleanupMessage =
                        std::string("placed-network cleanup failed: ") + cleanupError.what();
                    if (result.exception.message.empty()) {
                        result.exception = TrainingRunExceptionSummary{"PlacedNetworkReleaseFailure", cleanupMessage};
                    } else {
                        result.exception.message += "; " + cleanupMessage;
                    }
                    if (result.completed()) {
                        result.status = TrainingRunStatus::FAILED;
                    }
                } catch (...) {
                    const std::string cleanupMessage = "placed-network cleanup failed with an unknown exception";
                    if (result.exception.message.empty()) {
                        result.exception = TrainingRunExceptionSummary{"PlacedNetworkReleaseFailure", cleanupMessage};
                    } else {
                        result.exception.message += "; " + cleanupMessage;
                    }
                    if (result.completed()) {
                        result.status = TrainingRunStatus::FAILED;
                    }
                }
            }

            bool shouldCancelSiblings = false;
            {
                std::lock_guard<std::mutex> lock(resultMutex);
                results[i] = result;
                shouldCancelSiblings = failurePolicy == TrainingRunsFailurePolicy::CANCEL_SIBLINGS &&
                                       result.failed() && failedRunShouldTriggerCancellation(i, results);
            }
            if (shouldCancelSiblings) {
                bool expected = false;
                if (cancellationRequestedByFailure.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
                    cancellationSource.requestCancellation();
                }
            }

            statsReporter->markRunFinished(result);
            {
                std::lock_guard<std::mutex> lock(schedulingMutex);
                workerFinished[i] = true;
            }
            schedulingChanged.notify_one();
        });
    };

    try {
        size_t nextRunIndex = 0;
        size_t activeRuns = 0;
        size_t completedOrSkippedRuns = 0;

        while (completedOrSkippedRuns < runs.size()) {
            while (nextRunIndex < runs.size() && activeRuns < maxActiveRuns && !cancellationSource.token().isCancellationRequested()) {
                launchWorker(nextRunIndex);
                ++nextRunIndex;
                ++activeRuns;
            }

            if (cancellationSource.token().isCancellationRequested() && failurePolicy == TrainingRunsFailurePolicy::CANCEL_SIBLINGS) {
                std::lock_guard<std::mutex> lock(schedulingMutex);
                for (size_t i = 0; i < runs.size(); ++i) {
                    if (workerStarted[i]) {
                        continue;
                    }
                    TrainingRunResult result;
                    result.runName = runs[i].runName;
                    result.ensembleGroup = runs[i].ensembleGroup;
                    result.ensembleWeight = runs[i].ensembleWeight;
                    result.savedModelDirectory = runs[i].trainer->getSaveModelDirectory();
                    if (runs[i].trainer->getNetwork() != nullptr) {
                        result.savedModelNetworkName = runs[i].trainer->getNetwork()->getNetworkName();
                    }
                    result.status = TrainingRunStatus::CANCELLED;
                    result.exception = TrainingRunExceptionSummary{"TrainingCancelled", "cancelled before launch by sibling failure"};
                    {
                        std::lock_guard<std::mutex> resultLock(resultMutex);
                        if (results[i].status == TrainingRunStatus::NOT_STARTED) {
                            results[i] = result;
                        }
                    }
                    statsReporter->markRunFinished(result);
                    workerStarted[i] = true;
                    workerFinished[i] = true;
                    workerJoined[i] = true;
                    ++completedOrSkippedRuns;
                }
                nextRunIndex = runs.size();
            }

            bool joinedAny = false;
            for (size_t i = 0; i < workers.size(); ++i) {
                bool shouldJoin = false;
                {
                    std::lock_guard<std::mutex> lock(schedulingMutex);
                    shouldJoin = workerStarted[i] && workerFinished[i] && !workerJoined[i];
                    if (shouldJoin) {
                        workerJoined[i] = true;
                    }
                }
                if (shouldJoin) {
                    if (workers[i].joinable()) {
                        workers[i].join();
                    }
                    --activeRuns;
                    ++completedOrSkippedRuns;
                    joinedAny = true;
                }
            }

            if (!joinedAny) {
                // A sibling failure that cancels the rest is requested by a worker that then finishes and notifies. Once
                // the unstarted runs are marked cancelled (nextRunIndex == runs.size()), the cancellation alone is no
                // reason to wake: only a finished worker is.
                std::unique_lock<std::mutex> lock(schedulingMutex);
                ThorImplementation::waitForNotification(schedulingChanged, lock, ThorImplementation::kNotificationSafetyRecheckInterval, [&]() {
                    if (cancellationSource.token().isCancellationRequested() && failurePolicy == TrainingRunsFailurePolicy::CANCEL_SIBLINGS &&
                        nextRunIndex < runs.size()) {
                        return true;
                    }
                    for (size_t i = 0; i < workerFinished.size(); ++i) {
                        if (workerStarted[i] && workerFinished[i] && !workerJoined[i]) {
                            return true;
                        }
                    }
                    return false;
                });
            }
        }
    } catch (...) {
        cancellationSource.requestCancellation();
        for (std::thread& worker : workers) {
            if (worker.joinable()) {
                worker.join();
            }
        }
        statsReporter->close();
        throw;
    }

    statsReporter->flush();

    std::map<std::string, TrainingEnsembleResult> ensembleResultsByGroup = buildEnsembleResultsByGroup(results);
    if (evaluationOptions.evaluateTrainingPopulation) {
        evaluateEnsembles(results, ensembleResultsByGroup);
    }
    if (evaluationOptions.testData != nullptr) {
        evaluateEnsemblesOnTestData(results, ensembleResultsByGroup, evaluationOptions.testData);
    }

    // Persist one immutable summary snapshot only after post-fit evaluation has
    // finished so a later phase replays the same terminal result that this fit
    // would have printed on its own, including any test metrics added above.
    for (size_t i = 0; i < runs.size(); ++i) {
        if (phaseHistoryLabels[i].has_value()) {
            runs[i].trainer->recordTrainingRunsPhaseResult(
                phaseHistoryLabels[i].value(), results[i], phaseReportOrders[i]);
        }
    }

    statsReporter->flush();

    size_t historyLength = 0;
    for (const TrainingRunsSpec& spec : runs) {
        historyLength = std::max(historyLength, spec.trainer->trainingPhaseRunHistory.size());
    }

    // Preserve the existing per-fit terminal summary. Once the same Trainers
    // have completed more than one staged phase, prepare a cumulative history
    // block that will be emitted after the current ensemble report so the last
    // TrainingRuns output is the complete staged-training recap.
    statsReporter->emitFinalReport(results);

    std::vector<TrainingRunsStatsReporter::TrainingPhaseReport> phaseReports;
    if (historyLength > 1) {
        std::map<std::pair<std::string, size_t>, size_t> phaseReportIndexByKey;
        for (const TrainingRunsSpec& spec : runs) {
            std::map<std::string, size_t> occurrenceByPhaseName;
            for (const Trainer::TrainingPhaseRunHistoryEntry& historyEntry :
                 spec.trainer->trainingPhaseRunHistory) {
                const size_t occurrence = occurrenceByPhaseName[historyEntry.phaseName]++;
                const std::pair<std::string, size_t> key{historyEntry.phaseName, occurrence};
                auto reportIt = phaseReportIndexByKey.find(key);
                if (reportIt == phaseReportIndexByKey.end()) {
                    TrainingRunsStatsReporter::TrainingPhaseReport phaseReport;
                    phaseReport.phaseName = historyEntry.phaseName;
                    if (occurrence > 0) {
                        phaseReport.phaseName += "#" + std::to_string(occurrence + 1);
                    }
                    const size_t reportIndex = phaseReports.size();
                    phaseReports.push_back(std::move(phaseReport));
                    reportIt = phaseReportIndexByKey.emplace(key, reportIndex).first;
                }
                phaseReports[reportIt->second].runs.push_back(
                    TrainingRunsStatsReporter::HistoricalRunResult{
                        historyEntry.result, historyEntry.reportOrder});
            }
        }
    }

    std::vector<TrainingEnsembleResult> ensembleResults;
    ensembleResults.reserve(ensembleResultsByGroup.size());
    for (auto& entry : ensembleResultsByGroup) {
        ensembleResults.push_back(std::move(entry.second));
    }

    statsReporter->flush();
    statsReporter->emitEnsembleReport(ensembleResults);
    if (!phaseReports.empty()) {
        statsReporter->emitTrainingHistoryReport(phaseReports);
    }
    statsReporter->close();

    return TrainingRunsResult(std::move(results), std::move(ensembleResults));
}

std::shared_ptr<Network> TrainingRuns::validationNetworkForSpec(const TrainingRunsSpec& spec) const {
    if (spec.trainer == nullptr) {
        return nullptr;
    }

    std::shared_ptr<Network> trainerNetwork = spec.trainer->getNetwork();
    std::shared_ptr<TrainingProgram> program = spec.trainer->trainingProgram;
    if (program == nullptr || !program->isInitialized() || !trainingProgramHasActivePhaseForValidation(*program)) {
        return trainerNetwork;
    }

    if (program->getNumSteps() != 1) {
        throw std::runtime_error("TrainingRuns run '" + spec.runName +
                                 "' uses TrainingPhase objects, but ensemble/report validation currently supports exactly one TrainingStep.");
    }

    const TrainingStep& step = program->getStep(0);
    const std::string context = "TrainingRuns run '" + spec.runName + "' TrainingPhase validation";
    std::vector<PhaseGraphNetworkSpec> phaseSpecs = step.getActivePhaseNetworkSpecs();
    if (phaseSpecs.empty()) {
        return trainerNetwork;
    }

    // With one active phase, the phase network already is the exact validation
    // graph. Composing it would clone the entire network solely to recover the
    // same public boundary and report surface. Returning the source network also
    // lets the constructor-level validation snapshot deduplicate this active view
    // against the same network in the complete all-phase validation set.
    if (phaseSpecs.size() == 1) {
        if (phaseSpecs.front().network == nullptr) {
            throw std::runtime_error(context + " has a null active phase Network.");
        }
        return phaseSpecs.front().network;
    }

    PhaseGraphComposeOptions composeOptions;
    const std::string baseName = trainerNetwork == nullptr ? spec.runName : trainerNetwork->getNetworkName();
    composeOptions.networkName = baseName + "_training_runs_validation_phases";
    composeOptions.inferenceOnly = false;
    composeOptions.exposePhaseOutputsAsNetworkOutputs = true;

    ComposedPhaseGraph graph = buildComposedPhaseGraphByName(phaseSpecs, composeOptions);
    if (graph.network == nullptr) {
        throw std::runtime_error(context + " produced a null validation Network.");
    }
    return graph.network;
}

std::vector<std::shared_ptr<Network>> TrainingRuns::reportingValidationNetworksForSpec(const TrainingRunsSpec& spec) const {
    if (spec.trainer == nullptr) {
        return {};
    }

    std::shared_ptr<TrainingProgram> program = spec.trainer->trainingProgram;
    if (program == nullptr || !program->isInitialized()) {
        std::shared_ptr<Network> network = validationNetworkForSpec(spec);
        return network == nullptr ? std::vector<std::shared_ptr<Network>>{} : std::vector<std::shared_ptr<Network>>{network};
    }

    std::vector<std::shared_ptr<Network>> phaseNetworks;
    bool sawPhaseBackedStep = false;
    for (const std::shared_ptr<TrainingStep>& step : program->getSteps()) {
        if (step == nullptr || !step->isInitialized()) {
            continue;
        }
        const std::vector<std::shared_ptr<TrainingPhase>>& phases = step->getPhases();
        if (phases.empty()) {
            continue;
        }
        sawPhaseBackedStep = true;
        for (const std::shared_ptr<TrainingPhase>& phase : phases) {
            if (phase == nullptr || !phase->isInitialized() || phase->getNetwork() == nullptr) {
                throw std::runtime_error("TrainingRuns run '" + spec.runName + "' has an invalid TrainingPhase in its reporting validation view.");
            }
            phaseNetworks.push_back(phase->getNetwork());
        }
    }

    if (sawPhaseBackedStep) {
        return phaseNetworks;
    }

    std::shared_ptr<Network> network = validationNetworkForSpec(spec);
    return network == nullptr ? std::vector<std::shared_ptr<Network>>{} : std::vector<std::shared_ptr<Network>>{network};
}

std::vector<NetworkLossReference> TrainingRuns::reportableLossesForSpec(const TrainingRunsSpec& spec) const {
    return validatedMetadataForSpec(spec).reportableLosses;
}

std::vector<NetworkMetricReference> TrainingRuns::reportableMetricsForSpec(const TrainingRunsSpec& spec) const {
    return validatedMetadataForSpec(spec).reportableMetrics;
}

std::vector<std::string> TrainingRuns::reportOrderForGroup(std::string_view ensembleGroup) const {
    const auto it = reports.find(std::string(ensembleGroup));
    return it == reports.end() ? std::vector<std::string>{} : it->second;
}

std::vector<std::string> TrainingRuns::reportedScalarTensorNamesForSpec(const TrainingRunsSpec& spec) const {
    const ValidatedRunMetadata& validated = validatedMetadataForSpec(spec);
    if (spec.trainer == nullptr || !validated.hasActiveNetwork) {
        return {};
    }

    std::vector<std::string> requestedReportNames;
    if (spec.ensembleGroup.has_value()) {
        const auto groupIt = reports.find(*spec.ensembleGroup);
        if (groupIt != reports.end()) {
            requestedReportNames = groupIt->second;
        }
    }
    if (!spec.ensembleGroup.has_value()) {
        const auto runIt = reports.find(spec.runName);
        if (runIt != reports.end()) {
            requestedReportNames = runIt->second;
        }
    }

    const std::vector<NetworkLossReference>& activeLosses = validated.activeReportableLosses;
    const std::vector<NetworkMetricReference>& activeMetrics = validated.activeReportableMetrics;
    const std::vector<std::string> activeRequestedReportNames =
        filterRequestedReportNamesToAvailable(activeLosses, activeMetrics, requestedReportNames);
    if (!requestedReportNames.empty() && activeRequestedReportNames.empty()) {
        return {};
    }

    const TrainingRunsReportNameSelections selections = splitTrainingRunsRequestedReportsByKind(
        activeLosses,
        activeMetrics,
        requestedReportNames.empty() ? requestedReportNames : activeRequestedReportNames,
        "TrainingRuns reports for run '" + spec.runName + "'");

    std::vector<std::string> names;
    if (!selections.lossNames.has_value() && !selections.metricNames.has_value()) {
        const std::vector<ResolvedEnsembleLoss> resolvedLosses = resolveTrainingRunsReportedLosses(
            activeLosses, {}, "TrainingRuns reports for run '" + spec.runName + "'");
        const std::vector<ResolvedEnsembleMetric> resolvedMetrics = resolveTrainingRunsReportedMetrics(
            activeMetrics, {}, "TrainingRuns reports for run '" + spec.runName + "'");
        names.reserve(resolvedLosses.size() + resolvedMetrics.size());
        for (const ResolvedEnsembleLoss& loss : resolvedLosses) {
            names.push_back(loss.lossName);
        }
        for (const ResolvedEnsembleMetric& metric : resolvedMetrics) {
            names.push_back(metric.metricName);
        }
        return names;
    }

    names.reserve(activeRequestedReportNames.size());
    for (const std::string& reportName : activeRequestedReportNames) {
        if (trainingRunsReportNameExists(activeLosses, activeMetrics, reportName)) {
            names.push_back(reportName);
        }
    }
    return names;
}


void TrainingRuns::validateRunSpecs() {
    if (runs.empty()) {
        throw std::runtime_error("TrainingRuns requires at least one run.");
    }

    // Validate cheap run-level invariants first so configuration errors keep
    // their existing precedence over graph validation failures.
    std::set<std::string> runNames;
    std::set<const Trainer*> trainers;
    std::map<std::string, std::string> saveModelDirectories;
    for (size_t i = 0; i < runs.size(); ++i) {
        const TrainingRunsSpec& spec = runs[i];
        if (spec.runName.empty()) {
            throw std::runtime_error("TrainingRuns run at index " + std::to_string(i) + " has an empty name.");
        }
        if (spec.trainer == nullptr) {
            throw std::runtime_error("TrainingRuns run '" + spec.runName + "' has a null trainer.");
        }
        if (!std::isfinite(spec.ensembleWeight) || spec.ensembleWeight <= 0.0) {
            throw std::runtime_error("TrainingRuns run '" + spec.runName + "' has invalid ensemble_weight; it must be finite and > 0.");
        }
        if (spec.ensembleGroup.has_value() && spec.ensembleGroup->empty()) {
            throw std::runtime_error("TrainingRuns run '" + spec.runName + "' has an empty ensemble_group.");
        }
        if (!runNames.insert(spec.runName).second) {
            throw std::runtime_error("TrainingRuns contains duplicate run name '" + spec.runName + "'.");
        }
        if (!trainers.insert(spec.trainer.get()).second) {
            throw std::runtime_error("TrainingRuns run '" + spec.runName + "' reuses a Trainer that is already present.");
        }

        const std::optional<std::string>& saveModelDirectory = spec.trainer->getSaveModelDirectory();
        if (repositoryDirectory.has_value() && saveModelDirectory.has_value() &&
            !spec.trainer->saveModelDirectoryManagedByTrainingRuns) {
            throw std::runtime_error(
                "TrainingRuns run '" + spec.runName +
                "' configures trainer save_model_dir while TrainingRuns repository_dir is also configured. "
                "Let TrainingRuns own member artifact paths when repository_dir is used.");
        }
        if (saveModelDirectory.has_value() && !repositoryDirectory.has_value()) {
            if (saveModelDirectory->empty()) {
                throw std::runtime_error("TrainingRuns run '" + spec.runName + "' has an empty trainer save_model_dir.");
            }
            const std::string normalizedDirectory = normalizedOutputPathForCollisionCheck(*saveModelDirectory);
            auto [it, inserted] = saveModelDirectories.emplace(normalizedDirectory, spec.runName);
            if (!inserted) {
                throw std::runtime_error("TrainingRuns save_model_dir collision: runs '" + it->second + "' and '" + spec.runName +
                                         "' both save model output to '" + normalizedDirectory +
                                         "'. Give each trainer a distinct save_model_dir or disable saving for one of them.");
            }
        }
    }

    validatedRunMetadata.clear();

    // A Network can appear in both the active composed view and the complete
    // all-phase reporting view. Validate each concrete Network object at most
    // once during this TrainingRuns construction and reuse the resulting report
    // metadata everywhere else in the session.
    std::map<const Network*, NetworkTrainingValidationSnapshot> validatedNetworks;
    auto validateNetworkOnce = [&](const std::shared_ptr<Network>& network,
                                   const std::string& runName,
                                   const std::string& role) -> const NetworkTrainingValidationSnapshot& {
        if (network == nullptr) {
            throw std::runtime_error("TrainingRuns run '" + runName + "' has a null Network in its " + role + " validation view.");
        }
        auto existing = validatedNetworks.find(network.get());
        if (existing != validatedNetworks.end()) {
            return existing->second;
        }

        const auto validationStart = std::chrono::steady_clock::now();
        std::fprintf(stderr,
                     "INFO TrainingRuns validating network graph: run=%s role=%s network=%s\n",
                     runName.c_str(),
                     role.c_str(),
                     network->getNetworkName().c_str());
        std::fflush(stderr);
        NetworkTrainingValidationSnapshot snapshot = network->validateTrainingGraphAndCollectReports();
        const double elapsedMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - validationStart).count();
        std::fprintf(stderr,
                     "INFO TrainingRuns validated network graph: run=%s role=%s network=%s losses=%zu metrics=%zu elapsed_ms=%.1f\n",
                     runName.c_str(),
                     role.c_str(),
                     network->getNetworkName().c_str(),
                     snapshot.reportableLosses.size(),
                     snapshot.reportableMetrics.size(),
                     elapsedMs);
        std::fflush(stderr);
        return validatedNetworks.emplace(network.get(), std::move(snapshot)).first->second;
    };

    struct EnsembleValidationState {
        std::string firstRunName{};
        std::vector<TrainingRunInputSignature> inputSignature{};
        std::vector<TrainingRunOutputSignature> outputSignature{};
        bool reportsGraphLosses = false;
    };
    std::map<std::string, EnsembleValidationState> ensembleSignatures;

    for (const TrainingRunsSpec& spec : runs) {
        ValidatedRunMetadata metadata;
        const auto validationViewStart = std::chrono::steady_clock::now();
        std::fprintf(stderr,
                     "INFO TrainingRuns building validation views: run=%s\n",
                     spec.runName.c_str());
        std::fflush(stderr);
        std::shared_ptr<Network> activeNetwork = validationNetworkForSpec(spec);
        std::vector<std::shared_ptr<Network>> reportingNetworks = reportingValidationNetworksForSpec(spec);
        metadata.hasActiveNetwork = activeNetwork != nullptr;
        std::fprintf(stderr,
                     "INFO TrainingRuns built validation views: run=%s active_network=%s training_program_networks=%zu elapsed_ms=%.1f\n",
                     spec.runName.c_str(),
                     activeNetwork == nullptr ? "<none>" : activeNetwork->getNetworkName().c_str(),
                     reportingNetworks.size(),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - validationViewStart).count());
        std::fflush(stderr);

        if (activeNetwork != nullptr) {
            std::fprintf(stderr,
                         "INFO TrainingRuns validating active graph boundary: run=%s\n",
                         spec.runName.c_str());
            std::fflush(stderr);
            const auto activeBoundaryValidationStart = std::chrono::steady_clock::now();
            const NetworkTrainingValidationSnapshot& activeSnapshot =
                validateNetworkOnce(activeNetwork, spec.runName, "active");
            metadata.activeInputSignature = collectNetworkInputSignature(activeNetwork);
            metadata.activeOutputSignature = collectNetworkOutputSignature(activeNetwork);
            metadata.activeReportableLosses = activeSnapshot.reportableLosses;
            metadata.activeReportableMetrics = activeSnapshot.reportableMetrics;
            const double activeBoundaryValidationElapsedMs =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - activeBoundaryValidationStart).count();
            std::fprintf(stderr,
                         "INFO TrainingRuns validated active graph boundary: run=%s inputs=%zu outputs=%zu elapsed_ms=%.1f\n",
                         spec.runName.c_str(),
                         metadata.activeInputSignature.size(),
                         metadata.activeOutputSignature.size(),
                         activeBoundaryValidationElapsedMs);
            std::fflush(stderr);
        }

        std::fprintf(stderr,
                     "INFO TrainingRuns validating full training program: run=%s networks=%zu\n",
                     spec.runName.c_str(),
                     reportingNetworks.size());
        std::fflush(stderr);
        const auto fullProgramValidationStart = std::chrono::steady_clock::now();
        for (const std::shared_ptr<Network>& network : reportingNetworks) {
            const NetworkTrainingValidationSnapshot& snapshot =
                validateNetworkOnce(network, spec.runName, "training_program");
            metadata.reportableLosses.insert(metadata.reportableLosses.end(),
                                              snapshot.reportableLosses.begin(),
                                              snapshot.reportableLosses.end());
            metadata.reportableMetrics.insert(metadata.reportableMetrics.end(),
                                               snapshot.reportableMetrics.begin(),
                                               snapshot.reportableMetrics.end());
        }
        if (!reportingNetworks.empty()) {
            const std::string context = "TrainingRuns full training program for run '" + spec.runName + "'";
            metadata.reportingInputSignature = collectMergedNetworkInputSignature(reportingNetworks, context);
            metadata.reportingOutputSignature = collectMergedNetworkOutputSignature(reportingNetworks, context);
        }
        const double fullProgramValidationElapsedMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - fullProgramValidationStart).count();
        std::fprintf(stderr,
                     "INFO TrainingRuns validated full training program: run=%s networks=%zu losses=%zu metrics=%zu elapsed_ms=%.1f\n",
                     spec.runName.c_str(),
                     reportingNetworks.size(),
                     metadata.reportableLosses.size(),
                     metadata.reportableMetrics.size(),
                     fullProgramValidationElapsedMs);
        std::fflush(stderr);

        auto [metadataIt, metadataInserted] = validatedRunMetadata.emplace(spec.runName, std::move(metadata));
        if (!metadataInserted) {
            throw std::logic_error("TrainingRuns internal error: duplicate validated metadata for run '" + spec.runName + "'.");
        }
        const ValidatedRunMetadata& validated = metadataIt->second;

        if (!spec.ensembleGroup.has_value()) {
            continue;
        }
        if (validated.activeInputSignature.empty()) {
            throw std::runtime_error("TrainingRuns run '" + spec.runName + "' is in ensemble_group '" + *spec.ensembleGroup +
                                     "' but its network has no NetworkInput layers to validate for ensemble evaluation.");
        }
        if (validated.activeOutputSignature.empty()) {
            throw std::runtime_error("TrainingRuns run '" + spec.runName + "' is in ensemble_group '" + *spec.ensembleGroup +
                                     "' but its network has no NetworkOutput layers to ensemble.");
        }
        if (!outputSignatureHasPredictionTensor(validated.activeOutputSignature)) {
            throw std::runtime_error("TrainingRuns run '" + spec.runName + "' is in ensemble_group '" + *spec.ensembleGroup +
                                     "' but its network has no non-loss NetworkOutput prediction tensor to ensemble.");
        }

        const auto reportsIt = reports.find(*spec.ensembleGroup);
        const std::vector<std::string> requestedReportNames = reportsIt == reports.end() ? std::vector<std::string>{} : reportsIt->second;
        const TrainingRunsReportNameSelections reportSelections = splitTrainingRunsRequestedReportsByKind(
            validated.reportableLosses,
            validated.reportableMetrics,
            requestedReportNames,
            "TrainingRuns reports for ensemble_group '" + *spec.ensembleGroup + "' run '" + spec.runName + "'");
        const bool reportsGraphLosses = !resolveTrainingRunsSelectedLossReports(
            validated.reportableLosses,
            reportSelections.lossNames,
            "TrainingRuns reports for ensemble_group '" + *spec.ensembleGroup + "' run '" + spec.runName + "'")
                                             .empty();

        auto [it, inserted] = ensembleSignatures.emplace(
            *spec.ensembleGroup,
            EnsembleValidationState{spec.runName,
                                    validated.activeInputSignature,
                                    validated.activeOutputSignature,
                                    reportsGraphLosses});
        if (!inserted && !inputSignaturesCompatible(it->second.inputSignature, validated.activeInputSignature)) {
            throw std::runtime_error("TrainingRuns ensemble_group '" + *spec.ensembleGroup + "' has incompatible input signatures: run '" +
                                     it->second.firstRunName + "' has " + inputSignatureToString(it->second.inputSignature) +
                                     ", but run '" + spec.runName + "' has " + inputSignatureToString(validated.activeInputSignature) + ".");
        }
        if (!inserted && it->second.reportsGraphLosses != reportsGraphLosses) {
            throw std::runtime_error("TrainingRuns ensemble_group '" + *spec.ensembleGroup +
                                     "' mixes runs with and without reportable graph losses; run '" + it->second.firstRunName +
                                     "' and run '" + spec.runName + "' must use compatible loss reporting configuration.");
        }
        if (!inserted && !it->second.reportsGraphLosses &&
            !outputSignaturesCompatible(it->second.outputSignature, validated.activeOutputSignature)) {
            throw std::runtime_error("TrainingRuns ensemble_group '" + *spec.ensembleGroup + "' has incompatible output signatures: run '" +
                                     it->second.firstRunName + "' has " + outputSignatureToString(it->second.outputSignature) +
                                     ", but run '" + spec.runName + "' has " + outputSignatureToString(validated.activeOutputSignature) + ".");
        }
    }
}

const TrainingRuns::ValidatedRunMetadata& TrainingRuns::validatedMetadataForSpec(const TrainingRunsSpec& spec) const {
    const auto it = validatedRunMetadata.find(spec.runName);
    if (it == validatedRunMetadata.end()) {
        throw std::logic_error("TrainingRuns internal error: validation metadata is unavailable for run '" + spec.runName + "'.");
    }
    return it->second;
}

void TrainingRuns::validateMinSuccessfulModels() const {
    if (minSuccessfulModels.empty()) {
        return;
    }

    std::map<std::string, size_t> ensembleGroupSizes;
    for (const TrainingRunsSpec& spec : runs) {
        if (spec.ensembleGroup.has_value()) {
            ensembleGroupSizes[*spec.ensembleGroup] += 1;
        }
    }

    for (const auto& [groupName, minimum] : minSuccessfulModels) {
        if (groupName.empty()) {
            throw std::runtime_error("TrainingRuns min_successful_models contains an empty ensemble_group name.");
        }
        const auto groupIt = ensembleGroupSizes.find(groupName);
        if (groupIt == ensembleGroupSizes.end()) {
            throw std::runtime_error("TrainingRuns min_successful_models targets unknown ensemble_group '" + groupName + "'.");
        }
        if (minimum == 0) {
            throw std::runtime_error("TrainingRuns min_successful_models for ensemble_group '" + groupName + "' must be >= 1.");
        }
        if (minimum > groupIt->second) {
            throw std::runtime_error("TrainingRuns min_successful_models for ensemble_group '" + groupName + "' is " +
                                     std::to_string(minimum) + ", but the ensemble only has " +
                                     std::to_string(groupIt->second) + " member(s).");
        }
    }
}

size_t TrainingRuns::minSuccessfulModelsForGroup(std::string_view ensembleGroup, size_t defaultValue) const {
    const auto it = minSuccessfulModels.find(std::string(ensembleGroup));
    if (it == minSuccessfulModels.end()) {
        return defaultValue;
    }
    return it->second;
}

bool TrainingRuns::failedRunShouldTriggerCancellation(size_t runIndex, const std::vector<TrainingRunResult>& results) const {
    if (runIndex >= runs.size()) {
        return true;
    }
    const TrainingRunsSpec& failedSpec = runs[runIndex];
    if (!failedSpec.ensembleGroup.has_value()) {
        return true;
    }

    const auto minimumIt = minSuccessfulModels.find(*failedSpec.ensembleGroup);
    if (minimumIt == minSuccessfulModels.end()) {
        return true;
    }

    const size_t requiredSuccesses = minimumIt->second;
    size_t possibleSuccesses = 0;
    for (size_t i = 0; i < runs.size(); ++i) {
        const TrainingRunsSpec& spec = runs[i];
        if (!spec.ensembleGroup.has_value() || *spec.ensembleGroup != *failedSpec.ensembleGroup) {
            continue;
        }
        if (i >= results.size()) {
            possibleSuccesses += 1;
            continue;
        }
        const TrainingRunStatus status = results[i].status;
        if (status == TrainingRunStatus::COMPLETED || status == TrainingRunStatus::RUNNING ||
            status == TrainingRunStatus::STARTING || status == TrainingRunStatus::WAITING_TO_START ||
            status == TrainingRunStatus::WAITING_FOR_MEMORY || status == TrainingRunStatus::NOT_STARTED) {
            possibleSuccesses += 1;
        }
    }

    return possibleSuccesses < requiredSuccesses;
}



void TrainingRuns::validateRestartConditions() const {
    std::set<std::string> runNames;
    std::set<std::string> ensembleGroups;
    for (const TrainingRunsSpec& run : runs) {
        runNames.insert(run.runName);
        if (run.ensembleGroup.has_value()) {
            ensembleGroups.insert(*run.ensembleGroup);
        }
    }

    for (size_t i = 0; i < restartConditions.size(); ++i) {
        const TrainingRunsRestartPolicy& condition = restartConditions[i];
        const bool hasRunName = condition.runName.has_value();
        const bool hasEnsembleGroup = condition.ensembleGroup.has_value();
        if (hasRunName && hasEnsembleGroup) {
            throw std::runtime_error("TrainingRuns restart_condition at index " + std::to_string(i) +
                                     " cannot specify both run_name and ensemble_group.");
        }
        if (condition.progressCheckEpochs == 0) {
            throw std::runtime_error("TrainingRuns restart_condition at index " + std::to_string(i) +
                                     " must have progress_check_epochs >= 1.");
        }
        if (!std::isfinite(condition.progressImprovementMinPercentage) || condition.progressImprovementMinPercentage < 0.0 || condition.progressImprovementMinPercentage > 100.0) {
            throw std::runtime_error("TrainingRuns restart_condition at index " + std::to_string(i) +
                                     " must have progress_improvement_min_percentage in [0, 100].");
        }

        if (!hasRunName && !hasEnsembleGroup) {
            // Untargeted policies are global and apply to every run.
            continue;
        }

        if (hasRunName) {
            if (condition.runName->empty()) {
                throw std::runtime_error("TrainingRuns restart_condition at index " + std::to_string(i) + " has an empty run_name.");
            }
            if (runNames.count(*condition.runName) == 0) {
                throw std::runtime_error("TrainingRuns restart_condition targets unknown run_name '" + *condition.runName + "'.");
            }
            continue;
        }

        if (condition.ensembleGroup->empty()) {
            throw std::runtime_error("TrainingRuns restart_condition at index " + std::to_string(i) + " has an empty ensemble_group.");
        }
        if (ensembleGroups.count(*condition.ensembleGroup) == 0) {
            throw std::runtime_error("TrainingRuns restart_condition targets unknown ensemble_group '" + *condition.ensembleGroup + "'.");
        }
    }
}

std::vector<TrainingRestartCondition> TrainingRuns::restartConditionsForRun(const TrainingRunsSpec& run) const {
    std::vector<TrainingRestartCondition> matches;
    for (const TrainingRunsRestartPolicy& condition : restartConditions) {
        if (!condition.runName.has_value() && !condition.ensembleGroup.has_value()) {
            matches.push_back(condition.withoutTarget());
        } else if (condition.runName.has_value() && *condition.runName == run.runName) {
            matches.push_back(condition.withoutTarget());
        } else if (condition.ensembleGroup.has_value() && run.ensembleGroup.has_value() && *condition.ensembleGroup == *run.ensembleGroup) {
            matches.push_back(condition.withoutTarget());
        }
    }
    return matches;
}

void TrainingRuns::validateEarlyCompletionRules() const {
    std::set<std::string> runNames;
    std::set<std::string> ensembleGroups;
    for (const TrainingRunsSpec& run : runs) {
        runNames.insert(run.runName);
        if (run.ensembleGroup.has_value()) {
            ensembleGroups.insert(*run.ensembleGroup);
        }
    }

    for (size_t i = 0; i < earlyCompletionRules.size(); ++i) {
        const TrainingRunsEarlyCompletionRule& rule = earlyCompletionRules[i];
        const bool hasRunName = rule.runName.has_value();
        const bool hasEnsembleGroup = rule.ensembleGroup.has_value();
        if (hasRunName == hasEnsembleGroup) {
            throw std::runtime_error("TrainingRuns early_completion_rule at index " + std::to_string(i) +
                                     " must specify exactly one of run_name or ensemble_group.");
        }
        if (!rule.completionCondition) {
            throw std::runtime_error("TrainingRuns early_completion_rule at index " + std::to_string(i) +
                                     " must have a completion_condition.");
        }

        if (hasRunName) {
            if (rule.runName->empty()) {
                throw std::runtime_error("TrainingRuns early_completion_rule at index " + std::to_string(i) + " has an empty run_name.");
            }
            if (runNames.count(*rule.runName) == 0) {
                throw std::runtime_error("TrainingRuns early_completion_rule targets unknown run_name '" + *rule.runName + "'.");
            }
            continue;
        }

        if (rule.ensembleGroup->empty()) {
            throw std::runtime_error("TrainingRuns early_completion_rule at index " + std::to_string(i) + " has an empty ensemble_group.");
        }
        if (ensembleGroups.count(*rule.ensembleGroup) == 0) {
            throw std::runtime_error("TrainingRuns early_completion_rule targets unknown ensemble_group '" + *rule.ensembleGroup + "'.");
        }
    }
}

std::vector<TrainingEarlyCompletionPolicy> TrainingRuns::earlyCompletionPoliciesForRun(const TrainingRunsSpec& run) const {
    std::vector<TrainingEarlyCompletionPolicy> matches;
    for (const TrainingRunsEarlyCompletionRule& rule : earlyCompletionRules) {
        if (rule.runName.has_value() && *rule.runName == run.runName) {
            matches.push_back(rule.toEarlyCompletionPolicy());
        } else if (rule.ensembleGroup.has_value() && run.ensembleGroup.has_value() && *rule.ensembleGroup == *run.ensembleGroup) {
            matches.push_back(rule.toEarlyCompletionPolicy());
        }
    }
    return matches;
}

void TrainingRuns::validateReportedLosses() const {
    struct EnsembleMemberSignatureState {
        std::string runName{};
        std::vector<TrainingRunInputSignature> inputSignature{};
        std::vector<TrainingRunOutputSignature> outputSignature{};
        std::vector<NetworkLossReference> reportableLosses{};
        std::vector<NetworkMetricReference> reportableMetrics{};
    };

    std::map<std::string, std::vector<EnsembleMemberSignatureState>> membersByGroup;
    for (const TrainingRunsSpec& spec : runs) {
        if (!spec.ensembleGroup.has_value()) {
            continue;
        }
        EnsembleMemberSignatureState state;
        state.runName = spec.runName;
        const ValidatedRunMetadata& validated = validatedMetadataForSpec(spec);
        state.inputSignature = validated.reportingInputSignature;
        state.outputSignature = validated.reportingOutputSignature;
        state.reportableLosses = validated.reportableLosses;
        state.reportableMetrics = validated.reportableMetrics;
        membersByGroup[*spec.ensembleGroup].push_back(std::move(state));
    }

    auto reportableLossesForMember = [](EnsembleMemberSignatureState& member) -> const std::vector<NetworkLossReference>& {
        return member.reportableLosses;
    };

    auto reportableMetricsForMember = [](EnsembleMemberSignatureState& member) -> const std::vector<NetworkMetricReference>& {
        return member.reportableMetrics;
    };

    for (auto& [groupName, members] : membersByGroup) {
        if (members.empty()) {
            continue;
        }
        EnsembleMemberSignatureState& referenceMember = members.front();
        const auto reportsIt = reports.find(groupName);
        const std::vector<std::string> requestedReportNames = reportsIt == reports.end() ? std::vector<std::string>{} : reportsIt->second;
        const std::string context = "TrainingRuns reports for ensemble_group '" + groupName + "'";
        const std::vector<NetworkLossReference>& referenceAvailableLosses = reportableLossesForMember(referenceMember);
        const std::vector<NetworkMetricReference> referenceAvailableMetrics = reportableMetricsForMember(referenceMember);
        const TrainingRunsReportNameSelections referenceSelections = splitTrainingRunsRequestedReportsByKind(
            referenceAvailableLosses,
            referenceAvailableMetrics,
            requestedReportNames,
            context + " reference run '" + referenceMember.runName + "'");
        const std::vector<ResolvedEnsembleLoss> referenceLosses = resolveTrainingRunsSelectedLossReports(
            referenceAvailableLosses, referenceSelections.lossNames, context + " reference run '" + referenceMember.runName + "'");

        for (const ResolvedEnsembleLoss& resolved : referenceLosses) {
            const TrainingRunOutputSignature* referenceOutput = nullptr;
            if (!resolved.predictionOutputName.empty()) {
                referenceOutput = findOutputSignatureItem(referenceMember.outputSignature, resolved.predictionOutputName);
                if (referenceOutput == nullptr) {
                    throw std::runtime_error(context + " resolved loss '" + resolved.lossName + "' to prediction output '" +
                                             resolved.predictionOutputName + "', but reference run '" + referenceMember.runName +
                                             "' has outputs " + outputSignatureToString(referenceMember.outputSignature) + ".");
                }
            }
            const TrainingRunInputSignature* referenceTarget = findInputSignatureItem(referenceMember.inputSignature, resolved.targetInputName);
            if (referenceTarget == nullptr) {
                throw std::runtime_error(context + " resolved loss '" + resolved.lossName + "' to target input '" +
                                         resolved.targetInputName + "', but reference run '" + referenceMember.runName +
                                         "' has inputs " + inputSignatureToString(referenceMember.inputSignature) + ".");
            }
            const TrainingRunInputSignature* referenceWeight = nullptr;
            if (resolved.weightInputName.has_value()) {
                referenceWeight = findInputSignatureItem(referenceMember.inputSignature, *resolved.weightInputName);
                if (referenceWeight == nullptr) {
                    throw std::runtime_error(context + " resolved loss '" + resolved.lossName + "' to weight input '" +
                                             *resolved.weightInputName + "', but reference run '" + referenceMember.runName +
                                             "' has inputs " + inputSignatureToString(referenceMember.inputSignature) + ".");
                }
            }

            for (size_t memberIndex = 1; memberIndex < members.size(); ++memberIndex) {
                EnsembleMemberSignatureState& member = members[memberIndex];
                const std::string memberContext = context + " run '" + member.runName + "'";
                const std::vector<NetworkLossReference>& memberAvailableLosses = reportableLossesForMember(member);
                const std::vector<NetworkMetricReference> memberAvailableMetrics = reportableMetricsForMember(member);
                const TrainingRunsReportNameSelections memberSelections = splitTrainingRunsRequestedReportsByKind(
                    memberAvailableLosses,
                    memberAvailableMetrics,
                    requestedReportNames,
                    memberContext);
                const std::vector<ResolvedEnsembleLoss> memberLosses =
                    resolveTrainingRunsSelectedLossReports(memberAvailableLosses, memberSelections.lossNames, memberContext);
                auto memberResolvedIt = std::find_if(memberLosses.begin(), memberLosses.end(), [&](const ResolvedEnsembleLoss& candidate) {
                    return candidate.lossName == resolved.lossName;
                });
                if (memberResolvedIt == memberLosses.end()) {
                    throw std::runtime_error(memberContext + " is missing graph loss '" + resolved.lossName + "'.");
                }
                NetworkLossReference reference;
                reference.lossName = resolved.lossName;
                reference.predictionOutputName = resolved.predictionOutputName;
                reference.targetInputName = resolved.targetInputName;
                reference.weightInputName = resolved.weightInputName;
                reference.requiredInputNames = resolved.requiredInputNames;
                reference.lossLayerType = resolved.lossType;
                reference.lossWeight = resolved.lossWeight;
                reference.quantile = resolved.quantile;
                reference.predictionsAreLossProbabilities = resolved.predictionsAreLossProbabilities;
                NetworkLossReference memberReference;
                memberReference.lossName = memberResolvedIt->lossName;
                memberReference.predictionOutputName = memberResolvedIt->predictionOutputName;
                memberReference.targetInputName = memberResolvedIt->targetInputName;
                memberReference.weightInputName = memberResolvedIt->weightInputName;
                memberReference.requiredInputNames = memberResolvedIt->requiredInputNames;
                memberReference.lossLayerType = memberResolvedIt->lossType;
                memberReference.lossWeight = memberResolvedIt->lossWeight;
                memberReference.quantile = memberResolvedIt->quantile;
                memberReference.predictionsAreLossProbabilities = memberResolvedIt->predictionsAreLossProbabilities;
                if (!trainingRunsReportableLossesCompatible(reference, memberReference)) {
                    throw std::runtime_error(memberContext + " resolved graph loss '" + resolved.lossName +
                                             "' differently than reference run '" + referenceMember.runName + "'. Reference: " +
                                             trainingRunsReportableLossDescription(reference) + "; member: " +
                                             trainingRunsReportableLossDescription(memberReference) + ".");
                }

                if (referenceOutput != nullptr) {
                    const TrainingRunOutputSignature* memberOutput = findOutputSignatureItem(member.outputSignature, resolved.predictionOutputName);
                    if (memberOutput == nullptr || !referenceOutput->compatibleWith(*memberOutput)) {
                        throw std::runtime_error(memberContext + " has incompatible prediction output '" + resolved.predictionOutputName + "'.");
                    }
                }
                const TrainingRunInputSignature* memberTarget = findInputSignatureItem(member.inputSignature, resolved.targetInputName);
                if (memberTarget == nullptr || !referenceTarget->compatibleWith(*memberTarget)) {
                    throw std::runtime_error(memberContext + " has incompatible target input '" + resolved.targetInputName + "'.");
                }
                if (referenceWeight != nullptr) {
                    const TrainingRunInputSignature* memberWeight = findInputSignatureItem(member.inputSignature, *resolved.weightInputName);
                    if (memberWeight == nullptr || !referenceWeight->compatibleWith(*memberWeight)) {
                        throw std::runtime_error(memberContext + " has incompatible weight input '" + *resolved.weightInputName + "'.");
                    }
                }
            }
        }
    }
}

void TrainingRuns::validateReportedMetrics() const {
    struct MemberMetricState {
        std::string runName{};
        std::optional<std::string> ensembleGroup{};
        std::vector<TrainingRunInputSignature> inputSignature{};
        std::vector<TrainingRunOutputSignature> outputSignature{};
        std::vector<NetworkLossReference> reportableLosses{};
        std::vector<NetworkMetricReference> reportableMetrics{};
    };

    std::set<std::string> runNames;
    std::set<std::string> ensembleGroups;
    std::map<std::string, std::vector<MemberMetricState*>> membersByGroup;
    std::vector<MemberMetricState> memberStates;
    memberStates.reserve(runs.size());
    for (const TrainingRunsSpec& spec : runs) {
        runNames.insert(spec.runName);
        if (spec.ensembleGroup.has_value()) {
            ensembleGroups.insert(*spec.ensembleGroup);
        }
        MemberMetricState state;
        state.runName = spec.runName;
        state.ensembleGroup = spec.ensembleGroup;
        const ValidatedRunMetadata& validated = validatedMetadataForSpec(spec);
        state.inputSignature = validated.reportingInputSignature;
        state.outputSignature = validated.reportingOutputSignature;
        state.reportableLosses = validated.reportableLosses;
        state.reportableMetrics = validated.reportableMetrics;
        memberStates.push_back(std::move(state));
    }
    for (MemberMetricState& state : memberStates) {
        if (state.ensembleGroup.has_value()) {
            membersByGroup[*state.ensembleGroup].push_back(&state);
        }
    }

    for (const auto& [targetName, requestedReportNames] : reports) {
        if (targetName.empty()) {
            throw std::runtime_error("TrainingRuns reports contains an empty run_name/ensemble_group name.");
        }
        if (runNames.count(targetName) == 0 && ensembleGroups.count(targetName) == 0) {
            throw std::runtime_error("TrainingRuns reports targets unknown run_name or ensemble_group '" + targetName + "'.");
        }
        std::set<std::string> seen;
        for (const std::string& reportName : requestedReportNames) {
            if (reportName.empty()) {
                throw std::runtime_error("TrainingRuns reports for '" + targetName + "' contains an empty report name.");
            }
            if (!seen.insert(reportName).second) {
                throw std::runtime_error("TrainingRuns reports for '" + targetName + "' contains duplicate report name '" + reportName + "'.");
            }
        }
    }

    auto reportableMetricsForMember = [](MemberMetricState& member) -> const std::vector<NetworkMetricReference>& {
        return member.reportableMetrics;
    };

    for (MemberMetricState& state : memberStates) {
        std::vector<std::string> requestedReportNames;
        if (state.ensembleGroup.has_value()) {
            const auto groupIt = reports.find(*state.ensembleGroup);
            if (groupIt != reports.end()) {
                requestedReportNames = groupIt->second;
            }
        }
        const auto runIt = reports.find(state.runName);
        if (!state.ensembleGroup.has_value() && runIt != reports.end()) {
            requestedReportNames = runIt->second;
        }
        const std::string context = "TrainingRuns reports for run '" + state.runName + "'";
        const std::vector<NetworkMetricReference>& availableMetrics = reportableMetricsForMember(state);
        const TrainingRunsReportNameSelections selections = splitTrainingRunsRequestedReportsByKind(
            state.reportableLosses,
            availableMetrics,
            requestedReportNames,
            context);
        const std::vector<ResolvedEnsembleMetric> resolvedMetrics = resolveTrainingRunsSelectedMetricReports(
            availableMetrics, selections.metricNames, context);
        for (const ResolvedEnsembleMetric& resolved : resolvedMetrics) {
            for (const std::string& predictionOutputName : resolved.predictionOutputNames) {
                const TrainingRunOutputSignature* referenceOutput =
                    findOutputSignatureItem(state.outputSignature, predictionOutputName);
                if (referenceOutput == nullptr) {
                    throw std::runtime_error(context + " resolved metric '" + resolved.metricName + "' to prediction output '" +
                                             predictionOutputName + "', but run has outputs " +
                                             outputSignatureToString(state.outputSignature) + ".");
                }
            }
            if (resolved.targetInputName.has_value() && findInputSignatureItem(state.inputSignature, *resolved.targetInputName) == nullptr) {
                throw std::runtime_error(context + " resolved metric '" + resolved.metricName + "' to target input '" +
                                         *resolved.targetInputName + "', but run has inputs " + inputSignatureToString(state.inputSignature) + ".");
            }
            if (resolved.inputSourceName.has_value() && findInputSignatureItem(state.inputSignature, *resolved.inputSourceName) == nullptr) {
                throw std::runtime_error(context + " resolved metric '" + resolved.metricName + "' to input source '" +
                                         *resolved.inputSourceName + "', but run has inputs " + inputSignatureToString(state.inputSignature) + ".");
            }
        }
    }

    for (auto& [groupName, members] : membersByGroup) {
        if (members.empty()) {
            continue;
        }
        MemberMetricState& referenceMember = *members.front();
        const auto reportsIt = reports.find(groupName);
        const std::vector<std::string> requestedReportNames = reportsIt == reports.end() ? std::vector<std::string>{} : reportsIt->second;
        const std::string context = "TrainingRuns reports for ensemble_group '" + groupName + "'";
        const std::vector<NetworkMetricReference>& referenceAvailableMetrics = reportableMetricsForMember(referenceMember);
        const TrainingRunsReportNameSelections referenceSelections = splitTrainingRunsRequestedReportsByKind(
            referenceMember.reportableLosses,
            referenceAvailableMetrics,
            requestedReportNames,
            context + " reference run '" + referenceMember.runName + "'");
        const std::vector<ResolvedEnsembleMetric> referenceMetrics = resolveTrainingRunsSelectedMetricReports(
            referenceAvailableMetrics, referenceSelections.metricNames, context + " reference run '" + referenceMember.runName + "'");

        for (const ResolvedEnsembleMetric& resolved : referenceMetrics) {
            const TrainingRunInputSignature* referenceTarget = resolved.targetInputName.has_value()
                ? findInputSignatureItem(referenceMember.inputSignature, *resolved.targetInputName)
                : nullptr;
            const TrainingRunInputSignature* referenceInputSource = resolved.inputSourceName.has_value()
                ? findInputSignatureItem(referenceMember.inputSignature, *resolved.inputSourceName)
                : nullptr;
            for (size_t memberIndex = 1; memberIndex < members.size(); ++memberIndex) {
                MemberMetricState& member = *members[memberIndex];
                const std::string memberContext = context + " run '" + member.runName + "'";
                const std::vector<NetworkMetricReference>& memberAvailableMetrics = reportableMetricsForMember(member);
                const TrainingRunsReportNameSelections memberSelections = splitTrainingRunsRequestedReportsByKind(
                    member.reportableLosses,
                    memberAvailableMetrics,
                    requestedReportNames,
                    memberContext);
                const std::vector<ResolvedEnsembleMetric> memberMetrics = resolveTrainingRunsSelectedMetricReports(
                    memberAvailableMetrics, memberSelections.metricNames, memberContext);
                auto memberResolvedIt = std::find_if(memberMetrics.begin(), memberMetrics.end(), [&](const ResolvedEnsembleMetric& candidate) {
                    return candidate.metricName == resolved.metricName;
                });
                if (memberResolvedIt == memberMetrics.end()) {
                    throw std::runtime_error(memberContext + " is missing graph metric '" + resolved.metricName + "'.");
                }
                NetworkMetricReference reference;
                reference.metricName = resolved.metricName;
                reference.predictionOutputNames = resolved.predictionOutputNames;
                reference.predictionOutputName = resolved.predictionOutputName;
                reference.targetInputName = resolved.targetInputName;
                reference.inputSourceName = resolved.inputSourceName;
                reference.requiredInputNames = resolved.requiredInputNames;
                reference.metricLayerType = resolved.metricType;
                reference.aggregation = resolved.aggregation;
                NetworkMetricReference memberReference;
                memberReference.metricName = memberResolvedIt->metricName;
                memberReference.predictionOutputNames = memberResolvedIt->predictionOutputNames;
                memberReference.predictionOutputName = memberResolvedIt->predictionOutputName;
                memberReference.targetInputName = memberResolvedIt->targetInputName;
                memberReference.inputSourceName = memberResolvedIt->inputSourceName;
                memberReference.requiredInputNames = memberResolvedIt->requiredInputNames;
                memberReference.metricLayerType = memberResolvedIt->metricType;
                memberReference.aggregation = memberResolvedIt->aggregation;
                if (!trainingRunsReportableMetricsCompatible(reference, memberReference)) {
                    throw std::runtime_error(memberContext + " resolved graph metric '" + resolved.metricName +
                                             "' differently than reference run '" + referenceMember.runName + "'. Reference: " +
                                             trainingRunsReportableMetricDescription(reference) + "; member: " +
                                             trainingRunsReportableMetricDescription(memberReference) + ".");
                }

                for (const std::string& predictionOutputName : resolved.predictionOutputNames) {
                    const TrainingRunOutputSignature* referenceOutput =
                        findOutputSignatureItem(referenceMember.outputSignature, predictionOutputName);
                    const TrainingRunOutputSignature* memberOutput =
                        findOutputSignatureItem(member.outputSignature, predictionOutputName);
                    if (referenceOutput == nullptr || memberOutput == nullptr ||
                        !referenceOutput->compatibleWith(*memberOutput)) {
                        throw std::runtime_error(
                            memberContext + " has incompatible prediction output '" + predictionOutputName + "'.");
                    }
                }
                if (referenceTarget != nullptr) {
                    const TrainingRunInputSignature* memberTarget = findInputSignatureItem(member.inputSignature, *resolved.targetInputName);
                    if (memberTarget == nullptr || !referenceTarget->compatibleWith(*memberTarget)) {
                        throw std::runtime_error(memberContext + " has incompatible target input '" + *resolved.targetInputName + "'.");
                    }
                }
                if (referenceInputSource != nullptr) {
                    const TrainingRunInputSignature* memberInputSource = findInputSignatureItem(member.inputSignature, *resolved.inputSourceName);
                    if (memberInputSource == nullptr || !referenceInputSource->compatibleWith(*memberInputSource)) {
                        throw std::runtime_error(memberContext + " has incompatible input source '" + *resolved.inputSourceName + "'.");
                    }
                }
            }
        }
    }
}

std::vector<TrainingNamedMetricResult> TrainingRuns::namedGraphMetricResultsForGroup(std::string_view ensembleGroup) const {
    const TrainingRunsSpec* representativeSpec = nullptr;
    for (const TrainingRunsSpec& run : runs) {
        if (run.ensembleGroup.has_value() && std::string_view(run.ensembleGroup.value()) == ensembleGroup && run.trainer != nullptr) {
            const ValidatedRunMetadata& validated = validatedMetadataForSpec(run);
            if (validated.hasActiveNetwork) {
                representativeSpec = &run;
                break;
            }
        }
    }
    if (representativeSpec == nullptr) {
        return {};
    }

    const ValidatedRunMetadata& validated = validatedMetadataForSpec(*representativeSpec);
    const std::vector<std::string> requestedReportNames = reportOrderForGroup(ensembleGroup);
    const std::vector<NetworkLossReference>& activeLosses = validated.activeReportableLosses;
    const std::vector<NetworkMetricReference>& activeMetrics = validated.activeReportableMetrics;
    const std::vector<std::string> activeRequestedReportNames =
        filterRequestedReportNamesToAvailable(activeLosses, activeMetrics, requestedReportNames);
    if (!requestedReportNames.empty() && activeRequestedReportNames.empty()) {
        return {};
    }
    const TrainingRunsReportNameSelections selections = splitTrainingRunsRequestedReportsByKind(
        activeLosses,
        activeMetrics,
        requestedReportNames.empty() ? requestedReportNames : activeRequestedReportNames,
        "TrainingRuns reports for ensemble_group '" + std::string(ensembleGroup) + "'");
    const std::vector<ResolvedEnsembleMetric> resolvedMetrics = resolveTrainingRunsSelectedMetricReports(
        activeMetrics,
        selections.metricNames,
        "TrainingRuns reports for ensemble_group '" + std::string(ensembleGroup) + "'");

    std::vector<TrainingNamedMetricResult> results;
    results.reserve(resolvedMetrics.size());
    for (const ResolvedEnsembleMetric& metric : resolvedMetrics) {
        if (!trainingRunsMetricCanParticipateInComposedEvaluation(metric)) {
            continue;
        }
        TrainingNamedMetricResult result;
        result.name = metric.metricName;
        results.push_back(std::move(result));
    }
    return results;
}

std::vector<TrainingNamedMetricResult> TrainingRuns::namedMetricResultsForGroup(std::string_view ensembleGroup) const {
    const TrainingRunsSpec* representativeSpec = nullptr;
    for (const TrainingRunsSpec& run : runs) {
        if (run.ensembleGroup.has_value() && std::string_view(run.ensembleGroup.value()) == ensembleGroup && run.trainer != nullptr) {
            const ValidatedRunMetadata& validated = validatedMetadataForSpec(run);
            if (validated.hasActiveNetwork) {
                representativeSpec = &run;
                break;
            }
        }
    }
    if (representativeSpec == nullptr) {
        return {};
    }

    const ValidatedRunMetadata& validated = validatedMetadataForSpec(*representativeSpec);
    const std::vector<std::string> requestedReportNames = reportOrderForGroup(ensembleGroup);
    const std::vector<NetworkLossReference>& activeLosses = validated.activeReportableLosses;
    const std::vector<NetworkMetricReference>& activeMetrics = validated.activeReportableMetrics;
    const std::vector<std::string> activeRequestedReportNames =
        filterRequestedReportNamesToAvailable(activeLosses, activeMetrics, requestedReportNames);
    if (!requestedReportNames.empty() && activeRequestedReportNames.empty()) {
        return {};
    }
    const TrainingRunsReportNameSelections selections = splitTrainingRunsRequestedReportsByKind(
        activeLosses,
        activeMetrics,
        requestedReportNames.empty() ? requestedReportNames : activeRequestedReportNames,
        "TrainingRuns reports for ensemble_group '" + std::string(ensembleGroup) + "'");
    const std::vector<ResolvedEnsembleLoss> resolvedLosses = resolveTrainingRunsSelectedLossReports(
        activeLosses,
        selections.lossNames,
        "TrainingRuns reports for ensemble_group '" + std::string(ensembleGroup) + "'");

    std::vector<TrainingNamedMetricResult> results;
    results.reserve(resolvedLosses.size());
    for (const ResolvedEnsembleLoss& loss : resolvedLosses) {
        if (!trainingRunsLossCanParticipateInComposedEvaluation(loss)) {
            continue;
        }
        TrainingNamedMetricResult result;
        result.name = loss.lossName;
        results.push_back(std::move(result));
    }
    return results;
}

std::vector<TrainingEnsembleResult> TrainingRuns::buildEnsembleResults(const std::vector<TrainingRunResult>& results) const {
    std::map<std::string, TrainingEnsembleResult> byGroup = buildEnsembleResultsByGroup(results);
    std::vector<TrainingEnsembleResult> ensembles;
    ensembles.reserve(byGroup.size());
    for (auto& entry : byGroup) {
        ensembles.push_back(std::move(entry.second));
    }
    return ensembles;
}

std::map<std::string, TrainingEnsembleResult> TrainingRuns::buildEnsembleResultsByGroup(const std::vector<TrainingRunResult>& results) const {
    std::map<std::string, TrainingEnsembleResult> byGroup;
    std::map<std::string, const TrainingRunResult*> resultByRunName;
    for (const TrainingRunResult& result : results) {
        resultByRunName.emplace(result.runName, &result);
    }

    for (const TrainingRunsSpec& spec : runs) {
        if (!spec.ensembleGroup.has_value()) {
            continue;
        }

        TrainingEnsembleResult& ensemble = byGroup[*spec.ensembleGroup];
        if (ensemble.ensembleGroup.empty()) {
            ensemble.ensembleGroup = *spec.ensembleGroup;
            const ValidatedRunMetadata& validated = validatedMetadataForSpec(spec);
            ensemble.inputSignature = validated.activeInputSignature;
            ensemble.outputSignature = validated.activeOutputSignature;
            ensemble.minSuccessfulModels = minSuccessfulModelsForGroup(*spec.ensembleGroup, 0);
            ensemble.namedMetrics = namedMetricResultsForGroup(*spec.ensembleGroup);
            ensemble.namedGraphMetrics = namedGraphMetricResultsForGroup(*spec.ensembleGroup);
            ensemble.reportOrder = reportOrderForGroup(*spec.ensembleGroup);
        }

        const auto resultIt = resultByRunName.find(spec.runName);
        if (resultIt == resultByRunName.end()) {
            continue;
        }
        const TrainingRunResult& result = *resultIt->second;

        TrainingEnsembleMemberResult member;
        member.runName = spec.runName;
        member.weight = spec.ensembleWeight;
        member.status = result.status;
        member.finalTrainingLoss = result.finalLossForPhase(TrainingEventPhase::TRAIN);
        member.finalValidationLoss = result.finalLossForPhase(TrainingEventPhase::VALIDATE);
        member.finalTestLoss = result.finalLossForPhase(TrainingEventPhase::TEST);
        ensemble.members.push_back(std::move(member));
    }

    return byGroup;
}

namespace {

struct EnsembleMemberSpecRef {
    size_t runIndex = 0;
    const TrainingRunsSpec* spec = nullptr;
    const TrainingRunResult* result = nullptr;
};

std::map<std::string, std::vector<EnsembleMemberSpecRef>> completedEnsembleMembersByGroup(
    const std::vector<TrainingRunsSpec>& runs,
    const std::vector<TrainingRunResult>& results) {
    std::map<std::string, std::vector<EnsembleMemberSpecRef>> byGroup;
    for (size_t i = 0; i < runs.size(); ++i) {
        if (!runs[i].ensembleGroup.has_value()) {
            continue;
        }
        if (i >= results.size() || results[i].status != TrainingRunStatus::COMPLETED) {
            continue;
        }
        byGroup[*runs[i].ensembleGroup].push_back(EnsembleMemberSpecRef{i, &runs[i], &results[i]});
    }
    return byGroup;
}


std::optional<double> weightedAverage(const std::vector<std::optional<double>>& values, const std::vector<double>& weights) {
    if (values.empty() || values.size() != weights.size()) {
        return std::nullopt;
    }
    double weightedSum = 0.0;
    double weightSum = 0.0;
    for (size_t i = 0; i < values.size(); ++i) {
        if (!values[i].has_value() || !std::isfinite(weights[i]) || weights[i] <= 0.0) {
            return std::nullopt;
        }
        weightedSum += weights[i] * values[i].value();
        weightSum += weights[i];
    }
    if (weightSum <= 0.0) {
        return std::nullopt;
    }
    return weightedSum / weightSum;
}

std::optional<double> weightedLossSumFromWeightedLossValues(const std::vector<std::optional<double>>& weightedLossValues) {
    if (weightedLossValues.empty()) {
        return std::nullopt;
    }
    double lossSum = 0.0;
    for (const std::optional<double>& value : weightedLossValues) {
        if (!value.has_value() || !std::isfinite(value.value())) {
            return std::nullopt;
        }
        lossSum += value.value();
    }
    return lossSum;
}

ThorImplementation::DynamicExpression makeWeightedMeanExpression(const std::vector<std::string>& inputNames,
                                                                 const std::vector<double>& weights,
                                                                 const std::string& outputName,
                                                                 DataType dataType) {
    if (inputNames.empty() || inputNames.size() != weights.size()) {
        throw std::runtime_error("TrainingRuns ensemble accumulator requires one input name per member weight.");
    }
    double weightSum = 0.0;
    std::optional<ThorImplementation::Expression> expr;
    for (size_t i = 0; i < inputNames.size(); ++i) {
        if (!std::isfinite(weights[i]) || weights[i] <= 0.0) {
            throw std::runtime_error("TrainingRuns ensemble accumulator weights must be finite and positive.");
        }
        weightSum += weights[i];
        ThorImplementation::Expression term =
            ThorImplementation::Expression::input(inputNames[i], dataType, dataType) * static_cast<float>(weights[i]);
        expr = expr.has_value() ? (expr.value() + term) : term;
    }
    if (weightSum <= 0.0 || !expr.has_value()) {
        throw std::runtime_error("TrainingRuns ensemble accumulator weights must have a positive sum.");
    }
    ThorImplementation::Expression output = expr.value() * static_cast<float>(1.0 / weightSum);
    ThorImplementation::ExpressionDefinition definition =
        ThorImplementation::ExpressionDefinition::fromOutputs(ThorImplementation::Expression::outputs({{outputName, output}}));
    return ThorImplementation::DynamicExpression::fromExpressionDefinition(definition);
}


struct TrainingRunsComposedEnsembleEvaluator {
    std::shared_ptr<Network> network = nullptr;
    std::map<std::string, Tensor> sharedInputTensorsByName{};
    std::map<std::string, RaggedTensor> sharedRaggedInputTensorsByName{};
    std::vector<std::map<std::string, Tensor>> memberOutputTensorsByName{};
    std::map<std::string, Tensor> averagedOutputTensorsByName{};
    std::map<std::string, Tensor> lossOutputTensorsByName{};
    std::map<std::string, Tensor> metricOutputTensorsByName{};
    std::vector<std::string> externalInputNames{};
};

std::string trainingRunsMemberScopedName(size_t memberIndex, const std::string& name) {
    return "member_" + std::to_string(memberIndex) + "/" + name;
}

std::string trainingRunsComposedAccumulatorInputName(const std::string& outputName, size_t memberIndex) {
    return "member_" + std::to_string(memberIndex) + "_" + outputName;
}

std::map<std::string, std::shared_ptr<NetworkInput>> apiNetworkInputsByName(Network& network, bool includePassThroughInputs = true) {
    std::map<std::string, std::shared_ptr<NetworkInput>> inputsByName;
    const uint32_t layerCount = network.getNumLayers();
    for (uint32_t layerIndex = 0; layerIndex < layerCount; ++layerIndex) {
        std::shared_ptr<NetworkInput> input = std::dynamic_pointer_cast<NetworkInput>(network.getLayer(layerIndex));
        if (input == nullptr) {
            continue;
        }
        if (!includePassThroughInputs && input->hasPassThroughSource()) {
            continue;
        }
        if (!inputsByName.emplace(input->getName(), input).second) {
            throw std::runtime_error("TrainingRuns composed ensemble evaluator found duplicate API NetworkInput named '" + input->getName() +
                                     "' in network '" + network.getNetworkName() + "'.");
        }
    }
    return inputsByName;
}

std::map<std::string, RaggedNetworkInputReference> apiRaggedNetworkInputsByName(Network& network) {
    std::map<std::string, RaggedNetworkInputReference> inputsByName;
    for (const RaggedNetworkInputReference& input : network.getExternalRaggedNetworkInputs()) {
        if (!inputsByName.emplace(input.name, input).second) {
            throw std::runtime_error("TrainingRuns composed ensemble evaluator found duplicate ragged NetworkInput named '" +
                                     input.name + "' in network '" + network.getNetworkName() + "'.");
        }
    }
    return inputsByName;
}

RaggedNetworkInputReference requiredApiRaggedNetworkInputByName(
    Network& network,
    const std::map<std::string, RaggedNetworkInputReference>& inputsByName,
    const std::string& inputName,
    const std::string& context) {
    auto inputIt = inputsByName.find(inputName);
    if (inputIt == inputsByName.end()) {
        throw std::runtime_error(context + " is missing ragged API NetworkInput '" + inputName + "' in network '" +
                                 network.getNetworkName() + "'.");
    }
    if (!inputIt->second.raggedTensor.isInitialized()) {
        throw std::runtime_error(context + " ragged API NetworkInput '" + inputName + "' is not initialized.");
    }
    return inputIt->second;
}

// The ensemble shares the member's semantic ragged boundary, not a physical
// descriptor from any batch at which a member was trained.
bool sameRaggedMemberInputGeometry(const RaggedTensor& a, const RaggedTensor& b) {
    if (!a.hasMaxValuesPerRow() || !b.hasMaxValuesPerRow()) return false;
    return a.getValuesDataType() == b.getValuesDataType() &&
           a.getOffsetsDataType() == b.getOffsetsDataType() &&
           a.getTrailingDimensions() == b.getTrailingDimensions() &&
           a.getMaxValuesPerRow() == b.getMaxValuesPerRow();
}

RaggedTensor buildMatchingRaggedNetworkInput(
    Network& destination,
    const RaggedNetworkInputReference& source,
    const std::string& inputName,
    const std::map<std::string, RaggedNetworkInputReference>& sourceInputsByName) {
    for (const RaggedNetworkInputReference& existing : destination.getExternalRaggedNetworkInputs()) {
        if (existing.name == inputName) {
            if (!sameRaggedMemberInputGeometry(existing.raggedTensor, source.raggedTensor) ||
                existing.partitionInputName != source.partitionInputName) {
                throw std::runtime_error("TrainingRuns found incompatible existing ragged input '" + inputName + "'.");
            }
            return existing.raggedTensor;
        }
    }

    const RaggedTensor& sourceTensor = source.raggedTensor;
    if (!sourceTensor.hasMaxValuesPerRow()) {
        throw std::runtime_error("TrainingRuns ensemble ragged input '" + inputName +
                                 "' is missing semantic max_values_per_row.");
    }
    RaggedNetworkInput::Builder builder = RaggedNetworkInput::Builder()
                                              .network(destination)
                                              .name(inputName)
                                              .valuesDataType(sourceTensor.getValuesDataType())
                                              .trailingDimensions(sourceTensor.getTrailingDimensions());

    if (source.partitionInputName.has_value()) {
        RaggedTensor destinationPartition;
        bool foundPartition = false;
        for (const RaggedNetworkInputReference& existing : destination.getExternalRaggedNetworkInputs()) {
            if (existing.name == source.partitionInputName.value()) {
                destinationPartition = existing.raggedTensor;
                foundPartition = true;
                break;
            }
        }
        if (!foundPartition) {
            auto sourcePartitionIt = sourceInputsByName.find(source.partitionInputName.value());
            if (sourcePartitionIt == sourceInputsByName.end()) {
                throw std::runtime_error("TrainingRuns cannot reconstruct shared ragged partition source '" +
                                         source.partitionInputName.value() + "'.");
            }
            destinationPartition = buildMatchingRaggedNetworkInput(
                destination, sourcePartitionIt->second, sourcePartitionIt->first, sourceInputsByName);
        }
        builder.partition(destinationPartition);
    } else {
        builder.offsetsDataType(sourceTensor.getOffsetsDataType());
        builder.maxValuesPerRow(sourceTensor.getMaxValuesPerRow());
    }

    RaggedTensor result = builder.build();
    Stub::Builder().network(destination).inputTensor(result.getValues()).build();
    return result;
}

void validateComposedEvaluatorMemberRaggedInputsCompatible(
    const RaggedNetworkInputReference& referenceInput,
    const RaggedNetworkInputReference& memberInput,
    size_t memberIndex,
    const std::string& inputName) {
    if (!sameRaggedMemberInputGeometry(referenceInput.raggedTensor, memberInput.raggedTensor) ||
        referenceInput.partitionInputName != memberInput.partitionInputName) {
        throw std::runtime_error("TrainingRuns composed ensemble evaluator member " + std::to_string(memberIndex) +
                                 " has incompatible ragged descriptor/partition topology for input '" + inputName + "'.");
    }
}

std::map<std::string, std::shared_ptr<NetworkOutput>> apiNetworkOutputsByName(Network& network) {
    std::map<std::string, std::shared_ptr<NetworkOutput>> outputsByName;
    const uint32_t layerCount = network.getNumLayers();
    for (uint32_t layerIndex = 0; layerIndex < layerCount; ++layerIndex) {
        std::shared_ptr<NetworkOutput> output = std::dynamic_pointer_cast<NetworkOutput>(network.getLayer(layerIndex));
        if (output == nullptr) {
            continue;
        }
        if (!outputsByName.emplace(output->getName(), output).second) {
            throw std::runtime_error("TrainingRuns composed ensemble evaluator found duplicate API NetworkOutput named '" + output->getName() +
                                     "' in network '" + network.getNetworkName() + "'.");
        }
    }
    return outputsByName;
}

std::shared_ptr<NetworkOutput> requiredApiNetworkOutputByName(Network& network,
                                                              const std::map<std::string, std::shared_ptr<NetworkOutput>>& outputsByName,
                                                              const std::string& outputName,
                                                              const std::string& context) {
    auto outputIt = outputsByName.find(outputName);
    if (outputIt == outputsByName.end() || outputIt->second == nullptr) {
        throw std::runtime_error(context + " is missing API NetworkOutput '" + outputName + "' in network '" +
                                 network.getNetworkName() + "'.");
    }
    if (!outputIt->second->getFeatureInput().has_value()) {
        throw std::runtime_error(context + " API NetworkOutput '" + outputName + "' has no feature input.");
    }
    return outputIt->second;
}

std::shared_ptr<NetworkInput> requiredApiNetworkInputByName(Network& network,
                                                            const std::map<std::string, std::shared_ptr<NetworkInput>>& inputsByName,
                                                            const std::string& inputName,
                                                            const std::string& context) {
    auto inputIt = inputsByName.find(inputName);
    if (inputIt == inputsByName.end() || inputIt->second == nullptr) {
        throw std::runtime_error(context + " is missing API NetworkInput '" + inputName + "' in network '" +
                                 network.getNetworkName() + "'.");
    }
    if (!inputIt->second->getFeatureOutput().has_value()) {
        throw std::runtime_error(context + " API NetworkInput '" + inputName + "' has no feature output.");
    }
    return inputIt->second;
}

void validateComposedEvaluatorMemberInputsCompatible(const NetworkInput& referenceInput,
                                                     const NetworkInput& memberInput,
                                                     size_t memberIndex,
                                                     const std::string& inputName) {
    if (referenceInput.getDimensions() != memberInput.getDimensions() || referenceInput.getDataType() != memberInput.getDataType() ||
        referenceInput.dimensionsIncludeBatch() != memberInput.dimensionsIncludeBatch()) {
        throw std::runtime_error("TrainingRuns composed ensemble evaluator member " + std::to_string(memberIndex) +
                                 " has incompatible descriptor for input '" + inputName + "'.");
    }
}

TrainingRunsComposedEnsembleEvaluator buildTrainingRunsComposedEnsembleEvaluatorThroughAccumulator(
    const std::vector<std::shared_ptr<Network>>& memberNetworks,
    const std::vector<double>& weights,
    const std::vector<std::string>& outputNames,
    bool exposeAveragedOutputsAsNetworkOutputs = true,
    const std::string& networkName = "training_runs_composed_ensemble_evaluator",
    std::optional<std::vector<std::string>> sharedInputNamesOverride = std::nullopt) {
    if (memberNetworks.empty()) {
        throw std::runtime_error("TrainingRuns composed ensemble evaluator requires at least one member network.");
    }
    if (weights.size() != memberNetworks.size()) {
        throw std::runtime_error("TrainingRuns composed ensemble evaluator requires one ensemble weight per member network.");
    }
    // Reports that summarize only external inputs, such as Mean(labels), do not
    // require any member output to be averaged.  In that case this helper builds
    // the evaluator input-distribution shell and returns without cloning members.
    const bool hasOutputsToAverage = !outputNames.empty();
    for (double weight : weights) {
        if (!std::isfinite(weight) || weight <= 0.0) {
            throw std::runtime_error("TrainingRuns composed ensemble evaluator weights must be finite and positive.");
        }
    }
    for (size_t memberIndex = 0; memberIndex < memberNetworks.size(); ++memberIndex) {
        if (memberNetworks[memberIndex] == nullptr) {
            throw std::runtime_error("TrainingRuns composed ensemble evaluator received a null member network at index " +
                                     std::to_string(memberIndex) + ".");
        }
    }

    Network& referenceMember = *memberNetworks.front();
    std::vector<std::string> referenceInputNames;
    const bool requireExactSharedInferenceInputSet = !sharedInputNamesOverride.has_value();
    if (sharedInputNamesOverride.has_value()) {
        referenceInputNames = std::move(*sharedInputNamesOverride);
    } else {
        referenceInputNames = referenceMember.getInferenceNetworkInputNames();
        eraseNames(referenceInputNames, referenceMember.getTrainingOnlyNetworkInputNames());
    }
    if (referenceInputNames.empty()) {
        throw std::runtime_error("TrainingRuns composed ensemble evaluator requires at least one shared member inference input.");
    }
    const std::map<std::string, std::shared_ptr<NetworkInput>> referenceInputsByName =
        apiNetworkInputsByName(referenceMember, /*includePassThroughInputs=*/false);
    const std::map<std::string, RaggedNetworkInputReference> referenceRaggedInputsByName =
        apiRaggedNetworkInputsByName(referenceMember);

    TrainingRunsComposedEnsembleEvaluator evaluator;
    evaluator.network = std::make_shared<Network>(networkName);
    evaluator.memberOutputTensorsByName.resize(memberNetworks.size());

    std::set<std::string> seenReferenceInputNames;
    for (const std::string& inputName : referenceInputNames) {
        if (!seenReferenceInputNames.insert(inputName).second) {
            throw std::runtime_error("TrainingRuns composed ensemble evaluator found duplicate shared input name '" + inputName + "'.");
        }
        auto referenceRaggedIt = referenceRaggedInputsByName.find(inputName);
        if (referenceRaggedIt != referenceRaggedInputsByName.end()) {
            RaggedTensor evaluatorInput =
                buildMatchingRaggedNetworkInput(*evaluator.network, referenceRaggedIt->second, inputName, referenceRaggedInputsByName);
            evaluator.sharedRaggedInputTensorsByName[inputName] = evaluatorInput;
        } else {
            std::shared_ptr<NetworkInput> referenceInput =
                requiredApiNetworkInputByName(referenceMember,
                                              referenceInputsByName,
                                              inputName,
                                              "TrainingRuns composed ensemble evaluator reference member");
            NetworkInput evaluatorInput = NetworkInput::Builder()
                                              .network(*evaluator.network)
                                              .name(inputName)
                                              .dimensions(referenceInput->getDimensions())
                                              .dataType(referenceInput->getDataType())
                                              .dimensionsIncludeBatch(referenceInput->dimensionsIncludeBatch())
                                              .build();
            evaluator.sharedInputTensorsByName[inputName] = evaluatorInput.getFeatureOutput().value();
        }
        evaluator.externalInputNames.push_back(inputName);
    }

    std::set<std::string> referenceInputNameSet(referenceInputNames.begin(), referenceInputNames.end());
    if (!hasOutputsToAverage) {
        return evaluator;
    }

    std::vector<std::string> memberCloneInputNames = referenceInputNames;
    if (!requireExactSharedInferenceInputSet) {
        memberCloneInputNames =
            referenceMember.getRequiredNetworkInputNamesForOutputs(outputNames, /*inferenceOnly=*/true);
        for (const std::string& inputName : memberCloneInputNames) {
            if (referenceInputNameSet.count(inputName) == 0) {
                throw std::runtime_error("TrainingRuns composed ensemble evaluator internal error: clone input '" + inputName +
                                         "' is missing from the shared input set.");
            }
        }
    }

    for (size_t memberIndex = 0; memberIndex < memberNetworks.size(); ++memberIndex) {
        Network& memberNetwork = *memberNetworks[memberIndex];
        const std::map<std::string, std::shared_ptr<NetworkInput>> memberInputsByName =
            apiNetworkInputsByName(memberNetwork, /*includePassThroughInputs=*/false);
        const std::map<std::string, RaggedNetworkInputReference> memberRaggedInputsByName =
            apiRaggedNetworkInputsByName(memberNetwork);
        std::vector<std::string> memberInputNames;
        if (requireExactSharedInferenceInputSet) {
            memberInputNames = memberNetwork.getInferenceNetworkInputNames();
            eraseNames(memberInputNames, memberNetwork.getTrainingOnlyNetworkInputNames());
        } else {
            // The shared-input override is expressed in the same logical
            // boundary namespace returned by getRequiredNetworkInputNamesForOutputs().
            // Collapse ragged .values/.offsets physical ports to their logical name.
            memberInputNames = memberNetwork.getExternalNetworkInputNames();
        }
        std::set<std::string> memberInputNameSet(memberInputNames.begin(), memberInputNames.end());
        if (memberInputNames.size() != memberInputNameSet.size()) {
            throw std::runtime_error("TrainingRuns composed ensemble evaluator member " + std::to_string(memberIndex) +
                                     " has duplicate input names.");
        }
        if (requireExactSharedInferenceInputSet) {
            if (memberInputNameSet != referenceInputNameSet) {
                throw std::runtime_error("TrainingRuns composed ensemble evaluator members have incompatible inference input names.");
            }
        } else {
            for (const std::string& inputName : referenceInputNames) {
                if (memberInputNameSet.count(inputName) == 0) {
                    throw std::runtime_error("TrainingRuns composed ensemble evaluator member " + std::to_string(memberIndex) +
                                             " is missing required shared input '" + inputName + "'.");
                }
            }
        }

        ApiTensorRemap remap;
        for (const std::string& inputName : memberCloneInputNames) {
            auto referenceRaggedIt = referenceRaggedInputsByName.find(inputName);
            if (referenceRaggedIt != referenceRaggedInputsByName.end()) {
                const RaggedNetworkInputReference memberRaggedInput =
                    requiredApiRaggedNetworkInputByName(memberNetwork,
                                                        memberRaggedInputsByName,
                                                        inputName,
                                                        "TrainingRuns composed ensemble evaluator member");
                validateComposedEvaluatorMemberRaggedInputsCompatible(
                    referenceRaggedIt->second, memberRaggedInput, memberIndex, inputName);

                auto sharedRaggedIt = evaluator.sharedRaggedInputTensorsByName.find(inputName);
                if (sharedRaggedIt == evaluator.sharedRaggedInputTensorsByName.end()) {
                    throw std::runtime_error("TrainingRuns composed ensemble evaluator internal error: ragged shared input '" +
                                             inputName + "' was not built.");
                }

                NetworkInput memberValuesPassThrough = NetworkInput::Builder()
                                                               .network(*evaluator.network)
                                                               .name(trainingRunsMemberScopedName(
                                                                   memberIndex, memberRaggedInput.valuesInputName))
                                                               .passThroughSource(sharedRaggedIt->second.getValues())
                                                               .build();
                remap.map(memberRaggedInput.raggedTensor.getValues(),
                          memberValuesPassThrough.getFeatureOutput().value());
                // The row partition is logical topology, not another member-scoped
                // physical input. Reuse the evaluator's canonical partition token
                // directly; placement later materializes only the representation
                // each cloned consumer actually requests.
                remap.map(memberRaggedInput.raggedTensor.getRowPartitionToken(),
                          sharedRaggedIt->second.getRowPartitionToken());
                continue;
            }

            std::shared_ptr<NetworkInput> referenceInput =
                requiredApiNetworkInputByName(referenceMember,
                                              referenceInputsByName,
                                              inputName,
                                              "TrainingRuns composed ensemble evaluator reference member");
            std::shared_ptr<NetworkInput> memberInput =
                requiredApiNetworkInputByName(memberNetwork,
                                              memberInputsByName,
                                              inputName,
                                              "TrainingRuns composed ensemble evaluator member");
            validateComposedEvaluatorMemberInputsCompatible(*referenceInput, *memberInput, memberIndex, inputName);

            const Tensor& sharedInputTensor = evaluator.sharedInputTensorsByName.at(inputName);
            NetworkInput memberPassThroughInput = NetworkInput::Builder()
                                                      .network(*evaluator.network)
                                                      .name(trainingRunsMemberScopedName(memberIndex, inputName))
                                                      .passThroughSource(sharedInputTensor)
                                                      .build();
            remap.map(memberInput->getFeatureOutput().value(), memberPassThroughInput.getFeatureOutput().value());
        }

        ApiSubgraphCloneOptions cloneOptions;
        cloneOptions.namePrefix = trainingRunsMemberScopedName(memberIndex, "");
        ApiSubgraphCloneResult cloneResult = evaluator.network->cloneSubgraphInto(memberNetwork, outputNames, remap, cloneOptions);
        evaluator.memberOutputTensorsByName[memberIndex] = std::move(cloneResult.outputTensorsByName);
    }

    for (size_t outputIndex = 0; outputIndex < outputNames.size(); ++outputIndex) {
        (void)outputIndex;
        const std::string& outputName = outputNames[outputIndex];
        const auto referenceOutputIt = evaluator.memberOutputTensorsByName[0].find(outputName);
        if (referenceOutputIt == evaluator.memberOutputTensorsByName[0].end()) {
            throw std::runtime_error("TrainingRuns composed ensemble evaluator member 0 did not produce requested output '" + outputName + "'.");
        }
        Tensor referenceOutput = referenceOutputIt->second;
        const std::vector<uint64_t> dimensions = referenceOutput.getDimensions();
        const DataType dataType = referenceOutput.getDataType();

        CustomLayer::TensorMap inputInterface;
        std::vector<std::string> accumulatorInputNames;
        accumulatorInputNames.reserve(memberNetworks.size());
        for (size_t memberIndex = 0; memberIndex < memberNetworks.size(); ++memberIndex) {
            const auto outputIt = evaluator.memberOutputTensorsByName[memberIndex].find(outputName);
            if (outputIt == evaluator.memberOutputTensorsByName[memberIndex].end()) {
                throw std::runtime_error("TrainingRuns composed ensemble evaluator member " + std::to_string(memberIndex) +
                                         " did not produce requested output '" + outputName + "'.");
            }
            const Tensor& memberOutput = outputIt->second;
            if (memberOutput.getDimensions() != dimensions || memberOutput.getDataType() != dataType) {
                throw std::runtime_error("TrainingRuns composed ensemble evaluator members have incompatible descriptors for output '" +
                                         outputName + "'.");
            }
            const std::string accumulatorInputName = trainingRunsComposedAccumulatorInputName(outputName, memberIndex);
            accumulatorInputNames.push_back(accumulatorInputName);
            inputInterface.emplace(accumulatorInputName, memberOutput);
        }

        CustomLayer accumulator = CustomLayer::Builder()
                                      .network(*evaluator.network)
                                      .expression(makeWeightedMeanExpression(accumulatorInputNames, weights, outputName, dataType))
                                      .inputNames(accumulatorInputNames)
                                      .outputNames({outputName})
                                      .inputInterface(inputInterface)
                                      .build();
        Tensor averagedOutput = accumulator.getOutput(outputName);
        evaluator.averagedOutputTensorsByName[outputName] = averagedOutput;
        if (exposeAveragedOutputsAsNetworkOutputs) {
            NetworkOutput::Builder().network(*evaluator.network).name(outputName).inputTensor(averagedOutput).dataType(dataType).build();
        }
    }

    return evaluator;
}

// Saving learned parameters needs a temporary placement, not a batch-size
// property of the serialized ensemble. Logical boundaries remain independently
// placeable at the batch size chosen for that temporary execution.
uint32_t trainingRunsEnsembleStartupPlacementBatchSize(const Network& network) {
    for (const RaggedNetworkInputReference& input : network.getExternalRaggedNetworkInputs()) {
        if (!input.raggedTensor.hasMaxValuesPerRow()) {
            throw std::runtime_error("TrainingRunsResult.save_ensemble ragged input '" + input.name +
                                     "' is missing semantic max_values_per_row.");
        }
    }
    return 1;
}

std::shared_ptr<Network> buildSingleMemberEnsembleNetworkArtifact(Network& memberNetwork,
                                                               const std::vector<std::string>& outputNames,
                                                               const std::vector<std::string>& deployableInputNames,
                                                               const std::string& networkName) {
    if (outputNames.empty()) {
        throw std::runtime_error("TrainingRunsResult.save_ensemble single-member artifact requires at least one deployable output.");
    }
    if (deployableInputNames.empty()) {
        throw std::runtime_error("TrainingRunsResult.save_ensemble single-member artifact requires at least one deployable input.");
    }

    auto ensembleNetwork = std::make_shared<Network>(networkName);
    const std::map<std::string, std::shared_ptr<NetworkInput>> memberInputsByName =
        apiNetworkInputsByName(memberNetwork, /*includePassThroughInputs=*/false);
    const std::map<std::string, RaggedNetworkInputReference> memberRaggedInputsByName =
        apiRaggedNetworkInputsByName(memberNetwork);

    ApiTensorRemap remap;
    std::set<std::string> seenInputNames;
    for (const std::string& inputName : deployableInputNames) {
        if (!seenInputNames.insert(inputName).second) {
            throw std::runtime_error("TrainingRunsResult.save_ensemble single-member artifact found duplicate deployable input name '" +
                                     inputName + "'.");
        }
        auto memberRaggedIt = memberRaggedInputsByName.find(inputName);
        if (memberRaggedIt != memberRaggedInputsByName.end()) {
            RaggedTensor ensembleInput =
                buildMatchingRaggedNetworkInput(*ensembleNetwork, memberRaggedIt->second, inputName, memberRaggedInputsByName);
            remap.map(memberRaggedIt->second.raggedTensor.getValues(), ensembleInput.getValues());
            remap.map(memberRaggedIt->second.raggedTensor.getRowPartitionToken(), ensembleInput.getRowPartitionToken());
            continue;
        }

        std::shared_ptr<NetworkInput> memberInput =
            requiredApiNetworkInputByName(memberNetwork, memberInputsByName, inputName,
                                          "TrainingRunsResult.save_ensemble single-member artifact member");
        NetworkInput ensembleInput = NetworkInput::Builder()
                                         .network(*ensembleNetwork)
                                         .name(inputName)
                                         .dimensions(memberInput->getDimensions())
                                         .dataType(memberInput->getDataType())
                                         .dimensionsIncludeBatch(memberInput->dimensionsIncludeBatch())
                                         .build();
        remap.map(memberInput->getFeatureOutput().value(), ensembleInput.getFeatureOutput().value());
    }

    ApiSubgraphCloneOptions cloneOptions;
    cloneOptions.inferenceOnly = true;
    ApiSubgraphCloneResult cloneResult = ensembleNetwork->cloneSubgraphInto(memberNetwork, outputNames, remap, cloneOptions);

    std::set<std::string> seenOutputNames;
    for (const std::string& outputName : outputNames) {
        if (!seenOutputNames.insert(outputName).second) {
            throw std::runtime_error("TrainingRunsResult.save_ensemble single-member artifact found duplicate deployable output name '" +
                                     outputName + "'.");
        }
        const auto outputIt = cloneResult.outputTensorsByName.find(outputName);
        if (outputIt == cloneResult.outputTensorsByName.end()) {
            throw std::runtime_error("TrainingRunsResult.save_ensemble single-member artifact did not clone output '" + outputName + "'.");
        }
        const Tensor& outputTensor = outputIt->second;
        NetworkOutput::Builder()
            .network(*ensembleNetwork)
            .name(outputName)
            .inputTensor(outputTensor)
            .dataType(outputTensor.getDataType())
            .build();
    }

    return ensembleNetwork;
}

void saveEnsembleNetworkArtifact(const TrainingEnsembleResult& ensembleResult,
                                 const std::vector<SavedNetworkArtifactRef>& memberArtifacts,
                                 const std::string& aggregation,
                                 const std::filesystem::path& artifactDirectory,
                                 bool overwriteNetworkArchive) {
    if (memberArtifacts.empty()) {
        throw std::runtime_error("TrainingRunsResult.save_ensemble cannot save an ensemble network with no completed member artifacts.");
    }

    std::vector<std::shared_ptr<Network>> memberNetworks;
    memberNetworks.reserve(memberArtifacts.size());
    for (const SavedNetworkArtifactRef& memberArtifact : memberArtifacts) {
        if (memberArtifact.networkName.empty()) {
            throw std::runtime_error("TrainingRunsResult.save_ensemble member artifact is missing its saved model network name.");
        }
        auto memberNetwork = std::make_shared<Network>(memberArtifact.networkName);
        memberNetwork->load(memberArtifact.directory.string());
        memberNetworks.push_back(std::move(memberNetwork));
    }

    std::vector<double> weights;
    weights.reserve(memberArtifacts.size());
    for (const TrainingEnsembleMemberResult& member : ensembleResult.members) {
        if (member.status != TrainingRunStatus::COMPLETED) {
            continue;
        }
        weights.push_back(aggregation == "mean" ? 1.0 : member.weight);
    }
    if (weights.size() != memberArtifacts.size()) {
        throw std::runtime_error("TrainingRunsResult.save_ensemble internal error while collecting completed member weights.");
    }

    const std::vector<std::string> outputNames = deployableOutputNamesForSavedEnsemble(*memberNetworks.front(), ensembleResult.outputSignature);
    if (outputNames.empty()) {
        throw std::runtime_error("TrainingRunsResult.save_ensemble could not determine any deployable prediction output names for ensemble group '" +
                                 ensembleResult.ensembleGroup + "'.");
    }
    const std::vector<std::string> deployableInputNames =
        memberNetworks.front()->getRequiredNetworkInputNamesForOutputs(outputNames, /*inferenceOnly=*/true);
    if (deployableInputNames.empty()) {
        throw std::runtime_error("TrainingRunsResult.save_ensemble could not determine any deployable input names for ensemble group '" +
                                 ensembleResult.ensembleGroup + "'.");
    }

    if (memberNetworks.size() == 1) {
        std::shared_ptr<Network> singleMemberEnsembleNetwork = buildSingleMemberEnsembleNetworkArtifact(
            *memberNetworks.front(),
            outputNames,
            deployableInputNames,
            safeNetworkNameForSavedEnsemble(ensembleResult.ensembleGroup));
        const uint32_t placementBatchSize =
            trainingRunsEnsembleStartupPlacementBatchSize(*singleMemberEnsembleNetwork);
        std::shared_ptr<PlacedNetwork> placed =
            placeInferenceNetworkWithSerializedStartup(
                *singleMemberEnsembleNetwork,
                placementBatchSize);
        placed->save(artifactDirectory.string(), overwriteNetworkArchive, /*saveOptimizerState=*/false);
        return;
    }

    TrainingRunsComposedEnsembleEvaluator evaluator = buildTrainingRunsComposedEnsembleEvaluatorThroughAccumulator(
        memberNetworks,
        weights,
        outputNames,
        /*exposeAveragedOutputsAsNetworkOutputs=*/true,
        safeNetworkNameForSavedEnsemble(ensembleResult.ensembleGroup),
        std::optional<std::vector<std::string>>{deployableInputNames});
    const uint32_t placementBatchSize =
        trainingRunsEnsembleStartupPlacementBatchSize(*evaluator.network);
    std::shared_ptr<PlacedNetwork> placed =
        placeInferenceNetworkWithSerializedStartup(
            *evaluator.network,
            placementBatchSize);
    placed->save(artifactDirectory.string(), overwriteNetworkArchive, /*saveOptimizerState=*/false);
}

std::optional<Tensor> existingTrainingRunsEvaluatorInputTensorForGraphInput(
    const TrainingRunsComposedEnsembleEvaluator& evaluator,
    const std::string& inputName) {
    auto existingIt = evaluator.sharedInputTensorsByName.find(inputName);
    if (existingIt == evaluator.sharedInputTensorsByName.end()) {
        return std::nullopt;
    }
    return existingIt->second;
}

void mapTrainingRunsEvaluatorRequiredGraphInputs(
    const TrainingRunsComposedEnsembleEvaluator& evaluator,
    Network& referenceMember,
    const std::map<std::string, std::shared_ptr<NetworkInput>>& referenceInputsByName,
    const std::vector<std::string>& requiredInputNames,
    ApiTensorRemap& remap,
    const std::string& context) {
    const std::map<std::string, RaggedNetworkInputReference> referenceRaggedInputsByName =
        apiRaggedNetworkInputsByName(referenceMember);
    for (const std::string& inputName : requiredInputNames) {
        auto referenceRaggedIt = referenceRaggedInputsByName.find(inputName);
        if (referenceRaggedIt != referenceRaggedInputsByName.end()) {
            auto evaluatorRaggedIt = evaluator.sharedRaggedInputTensorsByName.find(inputName);
            if (evaluatorRaggedIt == evaluator.sharedRaggedInputTensorsByName.end()) {
                throw std::runtime_error(context + " did not build required ragged graph input '" + inputName + "'.");
            }
            const Tensor sourceValues = referenceRaggedIt->second.raggedTensor.getValues();
            const Tensor sourcePartitionToken = referenceRaggedIt->second.raggedTensor.getRowPartitionToken();
            if (!remap.contains(sourceValues)) {
                remap.map(sourceValues, evaluatorRaggedIt->second.getValues());
            }
            if (!remap.contains(sourcePartitionToken)) {
                remap.map(sourcePartitionToken, evaluatorRaggedIt->second.getRowPartitionToken());
            }
            continue;
        }

        std::shared_ptr<NetworkInput> sourceInput =
            requiredApiNetworkInputByName(referenceMember, referenceInputsByName, inputName, context);
        const Tensor sourceTensor = sourceInput->getFeatureOutput().value();
        if (remap.contains(sourceTensor)) {
            continue;
        }
        std::optional<Tensor> evaluatorInput = existingTrainingRunsEvaluatorInputTensorForGraphInput(evaluator, inputName);
        if (!evaluatorInput.has_value()) {
            throw std::runtime_error(context + " did not build required graph input '" + inputName + "'.");
        }
        remap.map(sourceTensor, *evaluatorInput);
    }
}

// The logits a cloned cross-entropy loss reads where the ensemble averages its probabilities output: log(max(p, floor))
// in the probabilities' type, computed in FP32. The averaged probabilities sum to 1, so the loss's logsumexp(log p) -
// log p_y is -log p_y: the cloned loss (its label smoothing, ignore index, mask, shaper and weight with it) reports the
// cross-entropy of the averaged probabilities. The floor, for an averaged probability that rounded to 0: FP16's smallest
// positive value, 2^-24 (that example's loss then at most 16.6), else FP32's smallest normal value (at most 87.3; BF16's
// subnormals are FP32's, which a flush to zero would take to log(0)).
Tensor trainingRunsLogitsOfAveragedProbabilities(Network& network, const Tensor& averagedProbabilities) {
    using ThorImplementation::Expression;
    const DataType dataType = averagedProbabilities.getDataType();
    const float smallest = dataType == DataType::FP16 ? 5.9604644775390625e-08f : 1.17549435082228751e-38f;
    const Expression probabilities = Expression::input("probabilities", DataType::FP32, dataType);
    const Expression logits = probabilities.max(Expression(smallest)).ln().cast(dataType);
    const ThorImplementation::ExpressionDefinition definition =
        ThorImplementation::ExpressionDefinition::fromOutputs(Expression::outputs({{"logits", logits}}));
    CustomLayer::TensorMap inputInterface;
    inputInterface.emplace("probabilities", averagedProbabilities);
    CustomLayer layer = CustomLayer::Builder()
                            .network(network)
                            .expression(ThorImplementation::DynamicExpression::fromExpressionDefinition(definition))
                            .inputNames({"probabilities"})
                            .outputNames({"logits"})
                            .inputInterface(inputInterface)
                            .build();
    return layer.getOutput("logits");
}

// The logits input of the reference member's loss whose probabilities output is `probabilities`.
Tensor trainingRunsLogitsOfLossProbabilities(Network& referenceMember, const Tensor& probabilities, const std::string& lossName) {
    const uint32_t layerCount = referenceMember.getNumLayers();
    for (uint32_t i = 0; i < layerCount; ++i) {
        std::shared_ptr<Loss> candidate = std::dynamic_pointer_cast<Loss>(referenceMember.getLayer(i));
        if (candidate == nullptr) {
            continue;
        }
        const std::optional<Tensor> candidateProbabilities = candidate->getProbabilitiesOutput();
        if (candidateProbabilities.has_value() && candidateProbabilities.value() == probabilities) {
            return candidate->getFeatureInput().value();
        }
    }
    throw std::runtime_error("TrainingRuns composed ensemble evaluator did not find the loss whose probabilities output is the "
                             "prediction output of reported loss '" + lossName + "'.");
}

Tensor cloneTrainingRunsEvaluatorLossFromReference(TrainingRunsComposedEnsembleEvaluator& evaluator,
                                                  Network& referenceMember,
                                                  const std::map<std::string, std::shared_ptr<NetworkInput>>& referenceInputsByName,
                                                  const std::map<std::string, std::shared_ptr<NetworkOutput>>& referenceOutputsByName,
                                                  const ResolvedEnsembleLoss& loss,
                                                  const Tensor& averagedPredictions,
                                                  const Tensor& labels,
                                                  std::optional<Tensor> exampleWeights) {
    std::shared_ptr<NetworkOutput> predictionOutput = requiredApiNetworkOutputByName(
        referenceMember,
        referenceOutputsByName,
        loss.predictionOutputName,
        "TrainingRuns composed ensemble evaluator reference prediction output for reported loss '" + loss.lossName + "'");
    std::shared_ptr<NetworkOutput> lossOutput = requiredApiNetworkOutputByName(
        referenceMember,
        referenceOutputsByName,
        loss.lossName,
        "TrainingRuns composed ensemble evaluator reference loss output for reported loss '" + loss.lossName + "'");
    std::shared_ptr<NetworkInput> labelInput = requiredApiNetworkInputByName(
        referenceMember,
        referenceInputsByName,
        loss.targetInputName,
        "TrainingRuns composed ensemble evaluator reference label input for reported loss '" + loss.lossName + "'");

    ApiTensorRemap remap;
    if (loss.predictionsAreLossProbabilities) {
        // The prediction output is the loss's own probabilities output (downstream of the loss): the cloned loss reads
        // the log of the averaged probabilities as its logits instead.
        const Tensor logits =
            trainingRunsLogitsOfLossProbabilities(referenceMember, predictionOutput->getFeatureInput().value(), loss.lossName);
        remap.map(logits, trainingRunsLogitsOfAveragedProbabilities(*evaluator.network, averagedPredictions));
    } else {
        remap.map(predictionOutput->getFeatureInput().value(), averagedPredictions);
    }
    remap.map(labelInput->getFeatureOutput().value(), labels);
    if (loss.weightInputName.has_value()) {
        if (!exampleWeights.has_value()) {
            throw std::runtime_error("TrainingRuns composed ensemble evaluator did not build weight input '" + *loss.weightInputName +
                                     "' for reported loss '" + loss.lossName + "'.");
        }
        std::shared_ptr<NetworkInput> weightInput = requiredApiNetworkInputByName(
            referenceMember,
            referenceInputsByName,
            *loss.weightInputName,
            "TrainingRuns composed ensemble evaluator reference weight input for reported loss '" + loss.lossName + "'");
        remap.map(weightInput->getFeatureOutput().value(), *exampleWeights);
    }

    mapTrainingRunsEvaluatorRequiredGraphInputs(
        evaluator,
        referenceMember,
        referenceInputsByName,
        loss.requiredInputNames,
        remap,
        "TrainingRuns composed ensemble evaluator reported loss '" + loss.lossName + "'");

    ApiSubgraphCloneOptions cloneOptions;
    cloneOptions.namePrefix = "reported_loss/" + loss.lossName + "/";
    cloneOptions.inferenceOnly = false;
    ApiSubgraphCloneResult cloneResult = evaluator.network->cloneSubgraphInto(referenceMember, {loss.lossName}, remap, cloneOptions);
    auto lossIt = cloneResult.outputTensorsByName.find(loss.lossName);
    if (lossIt == cloneResult.outputTensorsByName.end()) {
        throw std::runtime_error("TrainingRuns composed ensemble evaluator did not clone loss output '" + loss.lossName + "'.");
    }
    (void)lossOutput;
    return lossIt->second;
}

Tensor cloneTrainingRunsEvaluatorMetricFromReference(TrainingRunsComposedEnsembleEvaluator& evaluator,
                                                    Network& referenceMember,
                                                    const std::map<std::string, std::shared_ptr<NetworkInput>>& referenceInputsByName,
                                                    const std::map<std::string, std::shared_ptr<NetworkOutput>>& referenceOutputsByName,
                                                    const ResolvedEnsembleMetric& metric,
                                                    std::optional<Tensor> labels,
                                                    std::optional<Tensor> inputSource) {
    std::shared_ptr<NetworkOutput> metricOutput = requiredApiNetworkOutputByName(
        referenceMember,
        referenceOutputsByName,
        metric.metricName,
        "TrainingRuns composed ensemble evaluator reference metric output for reported metric '" + metric.metricName + "'");

    ApiTensorRemap remap;
    for (const std::string& predictionOutputName : metric.predictionOutputNames) {
        const auto predictionIt = evaluator.averagedOutputTensorsByName.find(predictionOutputName);
        if (predictionIt == evaluator.averagedOutputTensorsByName.end()) {
            throw std::runtime_error("TrainingRuns composed ensemble evaluator did not build averaged prediction output '" +
                                     predictionOutputName + "' for reported metric '" + metric.metricName + "'.");
        }
        std::shared_ptr<NetworkOutput> predictionOutput = requiredApiNetworkOutputByName(
            referenceMember,
            referenceOutputsByName,
            predictionOutputName,
            "TrainingRuns composed ensemble evaluator reference prediction output for reported metric '" + metric.metricName + "'");
        remap.map(predictionOutput->getFeatureInput().value(), predictionIt->second);
    }
    if (metric.inputSourceName.has_value()) {
        if (!inputSource.has_value()) {
            throw std::runtime_error("TrainingRuns composed ensemble evaluator did not build input source '" + *metric.inputSourceName +
                                     "' for reported metric '" + metric.metricName + "'.");
        }
        std::shared_ptr<NetworkInput> sourceInput = requiredApiNetworkInputByName(
            referenceMember,
            referenceInputsByName,
            *metric.inputSourceName,
            "TrainingRuns composed ensemble evaluator reference input source for reported metric '" + metric.metricName + "'");
        remap.map(sourceInput->getFeatureOutput().value(), *inputSource);
    }
    if (metric.targetInputName.has_value()) {
        if (!labels.has_value()) {
            throw std::runtime_error("TrainingRuns composed ensemble evaluator did not build target input '" + *metric.targetInputName +
                                     "' for reported metric '" + metric.metricName + "'.");
        }
        std::shared_ptr<NetworkInput> labelInput = requiredApiNetworkInputByName(
            referenceMember,
            referenceInputsByName,
            *metric.targetInputName,
            "TrainingRuns composed ensemble evaluator reference target input for reported metric '" + metric.metricName + "'");
        remap.map(labelInput->getFeatureOutput().value(), *labels);
    }

    mapTrainingRunsEvaluatorRequiredGraphInputs(
        evaluator,
        referenceMember,
        referenceInputsByName,
        metric.requiredInputNames,
        remap,
        "TrainingRuns composed ensemble evaluator reported metric '" + metric.metricName + "'");

    ApiSubgraphCloneOptions cloneOptions;
    cloneOptions.namePrefix = "reported_metric/" + metric.metricName + "/";
    cloneOptions.inferenceOnly = false;
    ApiSubgraphCloneResult cloneResult = evaluator.network->cloneSubgraphInto(referenceMember, {metric.metricName}, remap, cloneOptions);
    auto metricIt = cloneResult.outputTensorsByName.find(metric.metricName);
    if (metricIt == cloneResult.outputTensorsByName.end()) {
        throw std::runtime_error("TrainingRuns composed ensemble evaluator did not clone metric output '" + metric.metricName + "'.");
    }
    (void)metricOutput;
    return metricIt->second;
}

TrainingRunsComposedEnsembleEvaluator buildTrainingRunsComposedEnsembleEvaluatorForReports(
    const std::vector<std::shared_ptr<Network>>& memberNetworks,
    const std::vector<double>& weights,
    std::vector<ResolvedEnsembleLoss>& losses,
    std::vector<ResolvedEnsembleMetric>& metrics) {
    if (losses.empty() && metrics.empty()) {
        throw std::runtime_error("TrainingRuns composed ensemble evaluator requires at least one graph loss or metric to report.");
    }

    std::vector<std::string> outputNames;
    std::set<std::string> seenOutputs;
    for (const ResolvedEnsembleLoss& loss : losses) {
        if (!loss.predictionOutputName.empty() && seenOutputs.insert(loss.predictionOutputName).second) {
            outputNames.push_back(loss.predictionOutputName);
        }
    }
    for (const ResolvedEnsembleMetric& metric : metrics) {
        for (const std::string& predictionOutputName : metric.predictionOutputNames) {
            if (seenOutputs.insert(predictionOutputName).second) {
                outputNames.push_back(predictionOutputName);
            }
        }
    }

    Network& referenceMember = *memberNetworks.front();
    // If no member prediction outputs are needed, this evaluator is for source-only
    // reports such as Mean(labels).  Do not seed the shared inputs with the
    // deployable inference inputs in that case: they would be unused in the
    // report-only graph and fail graph validation as dangling NetworkInput
    // outputs.  The loss/metric wiring below appends exactly the external inputs
    // that the requested reports consume.
    std::vector<std::string> sharedInputNames = outputNames.empty()
        ? std::vector<std::string>{}
        : referenceMember.getRequiredNetworkInputNamesForOutputs(
              outputNames,
              /*inferenceOnly=*/true);
    for (const ResolvedEnsembleLoss& loss : losses) {
        for (const std::string& inputName : loss.requiredInputNames) {
            appendNameIfMissing(sharedInputNames, inputName);
        }
    }
    for (const ResolvedEnsembleMetric& metric : metrics) {
        for (const std::string& inputName : metric.requiredInputNames) {
            appendNameIfMissing(sharedInputNames, inputName);
        }
    }

    TrainingRunsComposedEnsembleEvaluator evaluator =
        buildTrainingRunsComposedEnsembleEvaluatorThroughAccumulator(
            memberNetworks,
            weights,
            outputNames,
            /*exposeAveragedOutputsAsNetworkOutputs=*/false,
            "training_runs_composed_ensemble_evaluator",
            std::optional<std::vector<std::string>>{sharedInputNames});

    const std::map<std::string, std::shared_ptr<NetworkInput>> referenceInputsByName =
        apiNetworkInputsByName(referenceMember, /*includePassThroughInputs=*/false);
    const std::map<std::string, std::shared_ptr<NetworkOutput>> referenceOutputsByName = apiNetworkOutputsByName(referenceMember);

    std::set<std::string> exposedReportOutputs;
    std::vector<ResolvedEnsembleLoss> activeLosses;
    activeLosses.reserve(losses.size());
    for (const ResolvedEnsembleLoss& loss : losses) {
        if (loss.predictionOutputName.empty()) {
            // The source network exposes this loss, but its prediction side is
            // not represented by an averaged ensemble output in this composition.
            // In this composed evaluator the loss does not exist, so do not
            // expose or report it.
            continue;
        }
        const auto predictionIt = evaluator.averagedOutputTensorsByName.find(loss.predictionOutputName);
        if (predictionIt == evaluator.averagedOutputTensorsByName.end()) {
            continue;
        }
        if (!exposedReportOutputs.insert(loss.lossName).second) {
            throw std::runtime_error("TrainingRuns composed ensemble evaluator cannot expose duplicate report output '" + loss.lossName + "'.");
        }
        std::optional<Tensor> labels = existingTrainingRunsEvaluatorInputTensorForGraphInput(evaluator, loss.targetInputName);
        if (!labels.has_value()) {
            continue;
        }
        std::optional<Tensor> weightsTensor;
        if (loss.weightInputName.has_value()) {
            weightsTensor = existingTrainingRunsEvaluatorInputTensorForGraphInput(evaluator, *loss.weightInputName);
            if (!weightsTensor.has_value()) {
                continue;
            }
        }
        Tensor lossTensor = cloneTrainingRunsEvaluatorLossFromReference(
            evaluator, referenceMember, referenceInputsByName, referenceOutputsByName, loss, predictionIt->second, *labels, weightsTensor);
        evaluator.lossOutputTensorsByName[loss.lossName] = lossTensor;
        NetworkOutput::Builder().network(*evaluator.network).name(loss.lossName).inputTensor(lossTensor).dataType(DataType::FP32).build();
        activeLosses.push_back(loss);
    }

    std::vector<ResolvedEnsembleMetric> activeMetrics;
    activeMetrics.reserve(metrics.size());
    for (const ResolvedEnsembleMetric& metric : metrics) {
        const bool allPredictionOutputsPresent = std::all_of(
            metric.predictionOutputNames.begin(),
            metric.predictionOutputNames.end(),
            [&](const std::string& predictionOutputName) {
                return evaluator.averagedOutputTensorsByName.find(predictionOutputName) !=
                       evaluator.averagedOutputTensorsByName.end();
            });
        if (!allPredictionOutputsPresent) {
            // At least one semantic prediction source is not present in this
            // composition, so the composed metric does not exist here.
            continue;
        }

        std::optional<Tensor> labels;
        if (metric.targetInputName.has_value()) {
            labels = existingTrainingRunsEvaluatorInputTensorForGraphInput(evaluator, *metric.targetInputName);
            if (!labels.has_value()) {
                // Label-aware metrics are only valid in compositions that already
                // carry that target input.  Do not invent an input just to make a
                // metric reportable.
                continue;
            }
        }

        std::optional<Tensor> inputSource;
        if (metric.inputSourceName.has_value()) {
            inputSource = existingTrainingRunsEvaluatorInputTensorForGraphInput(evaluator, *metric.inputSourceName);
            if (!inputSource.has_value()) {
                continue;
            }
        } else if (metric.predictionOutputNames.empty()) {
            // Without an averaged prediction or direct source input there is no
            // safe semantic cut point. Do not clone an arbitrary hidden member
            // subgraph from the reference model merely because its external input
            // boundary can be discovered.
            continue;
        }

        if (!exposedReportOutputs.insert(metric.metricName).second) {
            throw std::runtime_error("TrainingRuns composed ensemble evaluator cannot expose duplicate report output '" + metric.metricName + "'.");
        }
        Tensor metricTensor = cloneTrainingRunsEvaluatorMetricFromReference(
            evaluator, referenceMember, referenceInputsByName, referenceOutputsByName, metric, labels, inputSource);
        evaluator.metricOutputTensorsByName[metric.metricName] = metricTensor;
        NetworkOutput::Builder().network(*evaluator.network).name(metric.metricName).inputTensor(metricTensor).dataType(DataType::FP32).build();
        activeMetrics.push_back(metric);
    }
    losses = std::move(activeLosses);
    metrics = std::move(activeMetrics);
    return evaluator;
}

struct TrainingRunsComposedEvaluatorArtifacts {
    uint64_t batchSize = 0;
    std::vector<std::shared_ptr<Network>> memberNetworks{};
    std::vector<double> weights{};
    std::vector<ResolvedEnsembleLoss> losses{};
    std::vector<ResolvedEnsembleMetric> metrics{};
    TrainingRunsComposedEnsembleEvaluator evaluator{};
    std::shared_ptr<PlacedNetwork> placedEvaluator = nullptr;
    // Input / output slots preallocated on placedEvaluator: at most this many evaluation batches are in flight.
    uint32_t inFlightSlots = 1;
    mutable bool wrappedTailFallbackWarningEmitted = false;
};

// The members' largest queue depth (maxInFlightBatches): the evaluator's sessions are opened with a member's depth,
// and evaluation keeps at most min(this, that session's depth) batches in flight.
uint32_t composedEvaluatorInFlightSlots(const std::vector<EnsembleMemberSpecRef>& members) {
    uint64_t slots = 1;
    for (const EnsembleMemberSpecRef& member : members) {
        if (member.spec != nullptr && member.spec->trainer != nullptr)
            slots = std::max<uint64_t>(slots, member.spec->trainer->getRuntimeConfig().maxInFlightBatches);
    }
    return static_cast<uint32_t>(std::min<uint64_t>(slots, std::numeric_limits<uint32_t>::max()));
}

TrainingRunsComposedEvaluatorArtifacts loadTrainingRunsComposedEvaluatorArtifacts(
    const std::vector<EnsembleMemberSpecRef>& members,
    uint64_t batchSize,
    const std::vector<std::string>& requestedReportNames,
    const std::string& context) {
    if (batchSize == 0) {
        throw std::runtime_error(context + " cannot place composed ensemble evaluator for batch_size=0.");
    }
    if (members.empty()) {
        throw std::runtime_error(context + " requires at least one completed ensemble member.");
    }

    TrainingRunsComposedEvaluatorArtifacts artifacts;
    artifacts.batchSize = batchSize;
    artifacts.memberNetworks.reserve(members.size());
    artifacts.weights.reserve(members.size());

    for (const EnsembleMemberSpecRef& member : members) {
        if (member.spec == nullptr || member.spec->trainer == nullptr) {
            throw std::runtime_error(context + " requires a trainer for every ensemble member.");
        }
        const std::optional<std::string> artifactDir =
            member.result != nullptr && member.result->savedModelDirectory.has_value()
                ? member.result->savedModelDirectory
                : member.spec->trainer->getSaveModelDirectory();
        if (!artifactDir.has_value()) {
            throw std::runtime_error(context + " ensemble member '" + member.spec->runName +
                                     "' does not have a saved model artifact directory for ensemble evaluation.");
        }
        if (member.result == nullptr || !member.result->savedModelNetworkName.has_value() || member.result->savedModelNetworkName->empty()) {
            throw std::runtime_error(context + " ensemble member '" + member.spec->runName +
                                     "' does not have the exact saved model network name required for strict artifact loading.");
        }
        auto loadedNetwork = std::make_shared<Network>(*member.result->savedModelNetworkName);
        loadedNetwork->load(selectedTrainingArtifactModelDirectory(*artifactDir).string());
        artifacts.memberNetworks.push_back(std::move(loadedNetwork));
        artifacts.weights.push_back(member.spec->ensembleWeight);
    }

    const std::vector<NetworkLossReference> referenceAvailableLosses = artifacts.memberNetworks.front()->getReportableLosses();
    const std::vector<NetworkMetricReference> referenceAvailableMetrics = artifacts.memberNetworks.front()->getReportableMetrics();
    const std::vector<std::string> activeRequestedReportNames =
        filterRequestedReportNamesToAvailable(referenceAvailableLosses, referenceAvailableMetrics, requestedReportNames);
    if (requestedReportNames.empty() || !activeRequestedReportNames.empty()) {
        const TrainingRunsReportNameSelections selections = splitTrainingRunsRequestedReportsByKind(
            referenceAvailableLosses,
            referenceAvailableMetrics,
            requestedReportNames.empty() ? requestedReportNames : activeRequestedReportNames,
            context);
        artifacts.losses = resolveTrainingRunsSelectedLossReports(referenceAvailableLosses, selections.lossNames, context);
        artifacts.losses.erase(
            std::remove_if(artifacts.losses.begin(),
                           artifacts.losses.end(),
                           [](const ResolvedEnsembleLoss& loss) {
                               return !trainingRunsLossCanParticipateInComposedEvaluation(loss);
                           }),
            artifacts.losses.end());
        artifacts.metrics = resolveTrainingRunsSelectedMetricReports(referenceAvailableMetrics, selections.metricNames, context);
        artifacts.metrics.erase(
            std::remove_if(artifacts.metrics.begin(),
                           artifacts.metrics.end(),
                           [](const ResolvedEnsembleMetric& metric) {
                               return !trainingRunsMetricCanParticipateInComposedEvaluation(metric);
                           }),
            artifacts.metrics.end());
    }
    if (artifacts.losses.empty() && artifacts.metrics.empty()) {
        return artifacts;
    }

    for (size_t memberIndex = 1; memberIndex < artifacts.memberNetworks.size(); ++memberIndex) {
        const std::vector<NetworkLossReference> memberAvailableLosses = artifacts.memberNetworks[memberIndex]->getReportableLosses();
        const std::vector<NetworkMetricReference> memberAvailableMetrics = artifacts.memberNetworks[memberIndex]->getReportableMetrics();
        const TrainingRunsReportNameSelections memberSelections = splitTrainingRunsRequestedReportsByKind(
            memberAvailableLosses,
            memberAvailableMetrics,
            requestedReportNames.empty() ? requestedReportNames : activeRequestedReportNames,
            context + " member " + std::to_string(memberIndex));
        const std::vector<ResolvedEnsembleLoss> memberLosses = resolveTrainingRunsSelectedLossReports(
            memberAvailableLosses,
            memberSelections.lossNames,
            context + " member " + std::to_string(memberIndex));
        for (const ResolvedEnsembleLoss& referenceLoss : artifacts.losses) {
            const auto memberLossIt = std::find_if(memberLosses.begin(), memberLosses.end(), [&](const ResolvedEnsembleLoss& candidate) {
                return candidate.lossName == referenceLoss.lossName;
            });
            if (memberLossIt == memberLosses.end()) {
                throw std::runtime_error(context + " member " + std::to_string(memberIndex) +
                                         " is missing graph loss '" + referenceLoss.lossName + "'.");
            }
            NetworkLossReference reference;
            reference.lossName = referenceLoss.lossName;
            reference.predictionOutputName = referenceLoss.predictionOutputName;
            reference.targetInputName = referenceLoss.targetInputName;
            reference.weightInputName = referenceLoss.weightInputName;
            reference.requiredInputNames = referenceLoss.requiredInputNames;
            reference.lossLayerType = referenceLoss.lossType;
            reference.lossWeight = referenceLoss.lossWeight;
            reference.quantile = referenceLoss.quantile;
            reference.predictionsAreLossProbabilities = referenceLoss.predictionsAreLossProbabilities;
            NetworkLossReference memberReference;
            memberReference.lossName = memberLossIt->lossName;
            memberReference.predictionOutputName = memberLossIt->predictionOutputName;
            memberReference.targetInputName = memberLossIt->targetInputName;
            memberReference.weightInputName = memberLossIt->weightInputName;
            memberReference.requiredInputNames = memberLossIt->requiredInputNames;
            memberReference.lossLayerType = memberLossIt->lossType;
            memberReference.lossWeight = memberLossIt->lossWeight;
            memberReference.quantile = memberLossIt->quantile;
            memberReference.predictionsAreLossProbabilities = memberLossIt->predictionsAreLossProbabilities;
            if (!trainingRunsReportableLossesCompatible(reference, memberReference)) {
                throw std::runtime_error(context + " member " + std::to_string(memberIndex) +
                                         " resolved graph loss '" + referenceLoss.lossName +
                                         "' differently than the reference member. Reference: " +
                                         trainingRunsReportableLossDescription(reference) + "; member: " +
                                         trainingRunsReportableLossDescription(memberReference) + ".");
            }
        }

        const std::vector<ResolvedEnsembleMetric> memberMetrics = resolveTrainingRunsSelectedMetricReports(
            memberAvailableMetrics,
            memberSelections.metricNames,
            context + " member " + std::to_string(memberIndex));
        for (const ResolvedEnsembleMetric& referenceMetric : artifacts.metrics) {
            const auto memberMetricIt = std::find_if(memberMetrics.begin(), memberMetrics.end(), [&](const ResolvedEnsembleMetric& candidate) {
                return candidate.metricName == referenceMetric.metricName;
            });
            if (memberMetricIt == memberMetrics.end()) {
                throw std::runtime_error(context + " member " + std::to_string(memberIndex) +
                                         " is missing graph metric '" + referenceMetric.metricName + "'.");
            }
            NetworkMetricReference reference;
            reference.metricName = referenceMetric.metricName;
            reference.predictionOutputNames = referenceMetric.predictionOutputNames;
            reference.predictionOutputName = referenceMetric.predictionOutputName;
            reference.targetInputName = referenceMetric.targetInputName;
            reference.inputSourceName = referenceMetric.inputSourceName;
            reference.requiredInputNames = referenceMetric.requiredInputNames;
            reference.metricLayerType = referenceMetric.metricType;
            reference.aggregation = referenceMetric.aggregation;
            NetworkMetricReference memberReference;
            memberReference.metricName = memberMetricIt->metricName;
            memberReference.predictionOutputNames = memberMetricIt->predictionOutputNames;
            memberReference.predictionOutputName = memberMetricIt->predictionOutputName;
            memberReference.targetInputName = memberMetricIt->targetInputName;
            memberReference.inputSourceName = memberMetricIt->inputSourceName;
            memberReference.requiredInputNames = memberMetricIt->requiredInputNames;
            memberReference.metricLayerType = memberMetricIt->metricType;
            memberReference.aggregation = memberMetricIt->aggregation;
            if (!trainingRunsReportableMetricsCompatible(reference, memberReference)) {
                throw std::runtime_error(context + " member " + std::to_string(memberIndex) +
                                         " resolved graph metric '" + referenceMetric.metricName +
                                         "' differently than the reference member. Reference: " +
                                         trainingRunsReportableMetricDescription(reference) + "; member: " +
                                         trainingRunsReportableMetricDescription(memberReference) + ".");
            }
        }
    }

    artifacts.evaluator = buildTrainingRunsComposedEnsembleEvaluatorForReports(
        artifacts.memberNetworks, artifacts.weights, artifacts.losses, artifacts.metrics);
    if (artifacts.losses.empty() && artifacts.metrics.empty()) {
        return artifacts;
    }
    artifacts.inFlightSlots = composedEvaluatorInFlightSlots(members);
    artifacts.placedEvaluator = placeInferenceNetworkWithSerializedStartup(
        *artifacts.evaluator.network,
        static_cast<uint32_t>(batchSize),
        /*networkOutputsOnGpu=*/false,
        artifacts.inFlightSlots);
    return artifacts;
}

uint64_t batchRowsForEvaluatorInputs(const Batch& batch, const std::vector<std::string>& inputNames, const std::string& context) {
    if (inputNames.empty()) {
        throw std::runtime_error(context + " has no evaluator inputs from which to determine batch size.");
    }
    const std::string& inputName = inputNames.front();
    if (!batch.contains(inputName)) {
        throw std::runtime_error(context + " is missing evaluator input '" + inputName + "'.");
    }
    const BatchValue& value = batch.at(inputName);
    if (std::holds_alternative<ThorImplementation::Tensor>(value)) {
        const ThorImplementation::Tensor& tensor = std::get<ThorImplementation::Tensor>(value);
        const std::vector<uint64_t> dimensions = tensor.getDimensions();
        if (dimensions.empty()) {
            throw std::runtime_error(context + " evaluator input '" + inputName + "' has empty dimensions.");
        }
        return dimensions.front();
    }
    if (std::holds_alternative<ThorImplementation::RaggedTensor>(value)) {
        return std::get<ThorImplementation::RaggedTensor>(value).getBatchSize();
    }
    if (std::holds_alternative<DeviceBatchReference>(value)) {
        return std::get<DeviceBatchReference>(value).getBatchCapacity();
    }
    throw std::runtime_error(context + " evaluator input '" + inputName + "' has an unsupported value type.");
}

uint64_t validBatchRowsForEvaluatorInputs(const Batch& batch,
                                          const std::vector<std::string>& inputNames,
                                          const std::string& context) {
    const uint64_t batchCapacity = batchRowsForEvaluatorInputs(batch, inputNames, context);
    const std::optional<uint32_t> declaredValidRows = batch.getValidExampleCount();
    const uint64_t validRows = declaredValidRows.has_value()
                                   ? static_cast<uint64_t>(declaredValidRows.value())
                                   : batchCapacity;
    if (validRows == 0 || validRows > batchCapacity) {
        throw std::runtime_error(context + " has invalid valid-example count " +
                                 std::to_string(validRows) + " for physical batch capacity " +
                                 std::to_string(batchCapacity) + ".");
    }
    return validRows;
}

ThorImplementation::Tensor tensorOnCpuForLossReadback(ThorImplementation::Tensor tensor) {
    if (tensor.getPlacement().getMemDevice() == ThorImplementation::TensorPlacement::MemDevices::CPU) {
        return tensor;
    }
    ThorImplementation::TensorPlacement cpuPlacement(ThorImplementation::TensorPlacement::MemDevices::CPU);
    ThorImplementation::Tensor cpuTensor(cpuPlacement, tensor.getDescriptor());
    Stream stream = Stream::getNextDownloadStream(tensor.getPlacement().getDeviceNum());
    cpuTensor.copyFromAsync(tensor, stream);
    stream.synchronize();
    return cpuTensor;
}

double tensorElementAsDoubleForLossReadback(const ThorImplementation::Tensor& tensor, uint64_t index, const std::string& context) {
    using ThorImplementation::DataType;
    switch (tensor.getDataType()) {
        case DataType::FP16:
            return static_cast<double>(__half2float(tensor.getMemPtr<half>()[index]));
        case DataType::BF16:
            return static_cast<double>(__bfloat162float(tensor.getMemPtr<__nv_bfloat16>()[index]));
        case DataType::FP32:
            return static_cast<double>(tensor.getMemPtr<float>()[index]);
        case DataType::FP64:
            return tensor.getMemPtr<double>()[index];
        default:
            throw std::runtime_error(context + " produced a non-floating-point loss tensor.");
    }
}

double tensorMeanAsDouble(ThorImplementation::Tensor tensor, const std::string& context) {
    ThorImplementation::Tensor cpuTensor = tensorOnCpuForLossReadback(std::move(tensor));
    if (cpuTensor.getTotalNumElements() == 0) {
        throw std::runtime_error(context + " produced an empty loss tensor.");
    }
    double sum = 0.0;
    for (uint64_t i = 0; i < cpuTensor.getTotalNumElements(); ++i) {
        const double value = tensorElementAsDoubleForLossReadback(cpuTensor, i, context);
        if (!std::isfinite(value)) {
            throw std::runtime_error(context + " produced a non-finite loss value.");
        }
        sum += value;
    }
    return sum / static_cast<double>(cpuTensor.getTotalNumElements());
}

double tensorScalarAsDoubleForMetricStatistic(const ThorImplementation::Tensor& tensor,
                                              const std::string& context) {
    if (tensor.getPlacement().getMemDevice() !=
        ThorImplementation::TensorPlacement::MemDevices::CPU) {
        throw std::runtime_error(context + " is not resident on CPU.");
    }
    if (tensor.getTotalNumElements() != 1) {
        throw std::runtime_error(context + " is not scalar.");
    }
    const double value = tensorElementAsDoubleForLossReadback(tensor, 0, context);
    if (!std::isfinite(value)) {
        throw std::runtime_error(context + " produced a non-finite value.");
    }
    return value;
}

MetricBatchStat composedMetricBatchStat(
    const ResolvedEnsembleMetric& metric,
    double value,
    uint64_t validRows,
    std::map<std::string, ThorImplementation::MetricBatchStatisticTensors>& statisticTensors) {
    MetricBatchStat statistic;
    statistic.aggregation = metric.aggregation;
    statistic.value = value;
    statistic.validExamples = validRows;

    const auto tensorIt = statisticTensors.find(metric.metricName);
    if (tensorIt != statisticTensors.end() &&
        tensorIt->second.aggregation != metric.aggregation) {
        throw std::runtime_error(
            "TrainingRuns composed ensemble evaluator metric '" + metric.metricName +
            "' produced aggregation metadata '" +
            std::string(metricAggregationName(tensorIt->second.aggregation)) +
            "', expected '" + std::string(metricAggregationName(metric.aggregation)) + "'.");
    }

    if (tensorIt == statisticTensors.end()) {
        if (metric.aggregation == MetricAggregation::RATIO) {
            throw std::runtime_error(
                "TrainingRuns composed ensemble evaluator ratio metric '" + metric.metricName +
                "' did not expose internal numerator and denominator statistics.");
        }
        return statistic;
    }

    ThorImplementation::MetricBatchStatisticTensors& tensors = tensorIt->second;
    const bool hasContributionCount = tensors.contributionCount.has_value();
    if (hasContributionCount) {
        if (metric.aggregation != MetricAggregation::MIN && metric.aggregation != MetricAggregation::MAX) {
            throw std::runtime_error(
                "TrainingRuns composed ensemble evaluator metric '" + metric.metricName +
                "' unexpectedly exposed an active-contribution count.");
        }
        if (!tensors.readyEvent.isInitialized()) {
            throw std::runtime_error(
                "TrainingRuns composed ensemble evaluator extrema metric '" + metric.metricName +
                "' exposed an active-contribution count without a ready event.");
        }
        tensors.readyEvent.synchronize();
        const double contributionCount = tensorScalarAsDoubleForMetricStatistic(
            tensors.contributionCount.value(),
            "TrainingRuns composed ensemble evaluator metric '" + metric.metricName +
                "' active-contribution count");
        if (contributionCount < 0.0) {
            throw std::runtime_error(
                "TrainingRuns composed ensemble evaluator metric '" + metric.metricName +
                "' produced a negative active-contribution count.");
        }
        statistic.hasContribution = contributionCount > 0.0;
    }

    if (metric.aggregation != MetricAggregation::RATIO) {
        if (tensors.zeroDenominatorMeansNoContribution || tensors.numerator.has_value() ||
            tensors.denominator.has_value() ||
            (tensors.readyEvent.isInitialized() && !hasContributionCount)) {
            throw std::runtime_error(
                "TrainingRuns composed ensemble evaluator non-ratio metric '" +
                metric.metricName + "' unexpectedly exposed ratio statistics.");
        }
        return statistic;
    }

    if (hasContributionCount || !tensors.numerator.has_value() || !tensors.denominator.has_value() ||
        !tensors.readyEvent.isInitialized()) {
        throw std::runtime_error(
            "TrainingRuns composed ensemble evaluator ratio metric '" + metric.metricName +
            "' exposed incomplete internal sufficient statistics.");
    }
    tensors.readyEvent.synchronize();
    statistic.numerator = tensorScalarAsDoubleForMetricStatistic(
        tensors.numerator.value(),
        "TrainingRuns composed ensemble evaluator metric '" + metric.metricName +
            "' numerator");
    statistic.denominator = tensorScalarAsDoubleForMetricStatistic(
        tensors.denominator.value(),
        "TrainingRuns composed ensemble evaluator metric '" + metric.metricName +
            "' denominator");
    statistic.zeroDenominatorMeansNoContribution =
        tensors.zeroDenominatorMeansNoContribution;
    if (statistic.zeroDenominatorMeansNoContribution)
        statistic.hasContribution = statistic.denominator.value() != 0.0;
    return statistic;
}

struct ComposedEnsembleEvaluationMetrics {
    std::map<std::string, std::optional<double>> lossValues{};
    std::map<std::string, std::optional<double>> metricValues{};
    std::map<std::string, MetricBatchStat> metricStats{};
    std::optional<double> overallLoss{};
    uint64_t batches = 0;
    uint64_t rows = 0;
};

Batch inferenceBatchForInputBindings(const std::vector<std::string>& inputNames,
                                     const std::vector<TrainingInputBinding>& inputBindings,
                                     const Batch& sourceBatch,
                                     const std::string& missingInputContext);

void configureComposedEvaluatorTailMode(
    const TrainingRunsComposedEvaluatorArtifacts& artifacts,
    BatchSession& session) {
    THOR_THROW_IF_FALSE(artifacts.placedEvaluator != nullptr);
    const std::vector<ThorImplementation::PartialBatchIncompatibility> incompatibilities =
        artifacts.placedEvaluator->getPartialBatchIncompatibilities();
    if (incompatibilities.empty()) {
        return;
    }
    try {
        ThorImplementation::BatchSessionRuntimeAccess::setTailMode(
            session, ThorImplementation::BatchTailMode::WRAP);
    } catch (const std::exception& e) {
        throw std::runtime_error(
            "TrainingRuns composed evaluator cannot fall back to legacy "
            "wrapped-tail batching for dataset '" + session.getDatasetName() +
            "': " + e.what());
    }
    if (artifacts.wrappedTailFallbackWarningEmitted) {
        return;
    }
    artifacts.wrappedTailFallbackWarningEmitted = true;
    std::cerr
        << "Thor warning: exact partial tail batches are not compatible with a "
        << "composed TrainingRuns evaluator.\n"
        << "The following layers/metrics require full batches:\n";
    for (const ThorImplementation::PartialBatchIncompatibility& incompatibility :
         incompatibilities) {
        std::cerr << "  - layer " << incompatibility.layerId << " '"
                  << (incompatibility.layerName.empty()
                          ? std::string("<unnamed>")
                          : incompatibility.layerName)
                  << "' (" << incompatibility.layerType << ")\n";
    }
    std::cerr
        << "Thor is reverting this evaluator to legacy wrapped full-batch "
        << "epochs; the next epoch continues after any examples consumed to fill "
        << "the wrapped tail, and wrapped examples participate fully in reported "
        << "losses and metrics.\n";
}

// sessionMaxInFlightBatches: the depth the session was opened with (how many leases it serves at once).
ComposedEnsembleEvaluationMetrics evaluateComposedEnsembleReportsOnSession(
    const TrainingRunsComposedEvaluatorArtifacts& artifacts,
    BatchSession& session,
    uint64_t sessionMaxInFlightBatches,
    ExampleType exampleType,
    const std::vector<TrainingInputBinding>& inputBindings) {
    ComposedEnsembleEvaluationMetrics metrics;
    if (artifacts.losses.empty() && artifacts.metrics.empty()) {
        return metrics;
    }
    if (artifacts.placedEvaluator == nullptr) {
        throw std::runtime_error("TrainingRuns composed ensemble evaluator is not placed.");
    }
    if (session.getBatchSize() != artifacts.batchSize) {
        throw std::runtime_error("TrainingRuns composed ensemble evaluation requires session batch_size=" +
                                 std::to_string(artifacts.batchSize) + ", got " + std::to_string(session.getBatchSize()) + ".");
    }
    configureComposedEvaluatorTailMode(artifacts, session);

    std::map<std::string, double> weightedLossSums;
    std::map<std::string, uint64_t> weightedLossRows;
    for (const ResolvedEnsembleLoss& loss : artifacts.losses) {
        weightedLossSums[loss.lossName] = 0.0;
        weightedLossRows[loss.lossName] = 0;
    }

    MetricEpochAccumulatorMap metricAccumulators;
    for (const ResolvedEnsembleMetric& metric : artifacts.metrics) {
        if (metricAccumulators.contains(metric.metricName)) {
            throw std::runtime_error(
                "TrainingRuns composed ensemble evaluator has duplicate metric report name '" +
                metric.metricName + "'.");
        }
        metricAccumulators.registerMetric(metric.metricName, metric.aggregation);
    }

    // Evaluation batches are pipelined: up to `depth` are submitted ahead, each in its own input / output slot, and
    // their results are read in submission order (so the sums are the same as one batch at a time). A batch's lease
    // and its evaluator Batch live until its results are read, after its processing has finished.
    struct InFlightEvaluationBatch {
        BatchLease lease;
        Batch evaluatorBatch;
        std::map<std::string, ThorImplementation::Tensor> outputs;
        std::map<std::string, Event> outputReadyEvents;
        std::map<std::string, ThorImplementation::MetricBatchStatisticTensors> metricStatisticTensors;
        Event done;
        uint64_t rows = 0;
    };
    const uint32_t depth = static_cast<uint32_t>(
        std::max<uint64_t>(1, std::min<uint64_t>(artifacts.inFlightSlots, sessionMaxInFlightBatches)));
    std::deque<InFlightEvaluationBatch> inFlight;
    uint32_t nextSlot = 0;

    auto consumeOldest = [&]() {
        InFlightEvaluationBatch completed = std::move(inFlight.front());
        inFlight.pop_front();
        // Outputs (and the metric statistics' host copies) are waited on by the processing-finished event.
        completed.done.synchronize();
        std::map<std::string, ThorImplementation::Tensor>& outputs = completed.outputs;
        const uint64_t rows = completed.rows;
        std::map<std::string, ThorImplementation::MetricBatchStatisticTensors>& metricStatisticTensors =
            completed.metricStatisticTensors;
        for (const ResolvedEnsembleLoss& loss : artifacts.losses) {
            auto outputIt = outputs.find(loss.lossName);
            if (outputIt == outputs.end()) {
                throw std::runtime_error("TrainingRuns composed ensemble evaluator did not produce reported loss '" + loss.lossName + "'.");
            }
            const double lossValue = tensorMeanAsDouble(std::move(outputIt->second),
                                                        "TrainingRuns composed ensemble evaluator reported loss '" + loss.lossName + "'");
            weightedLossSums[loss.lossName] += lossValue * static_cast<double>(rows);
            weightedLossRows[loss.lossName] += rows;
        }
        for (const ResolvedEnsembleMetric& metric : artifacts.metrics) {
            auto outputIt = outputs.find(metric.metricName);
            if (outputIt == outputs.end()) {
                throw std::runtime_error("TrainingRuns composed ensemble evaluator did not produce reported metric '" + metric.metricName + "'.");
            }
            const double metricValue = tensorMeanAsDouble(std::move(outputIt->second),
                                                          "TrainingRuns composed ensemble evaluator reported metric '" + metric.metricName + "'");
            MetricBatchStat statistic = composedMetricBatchStat(
                metric, metricValue, rows, metricStatisticTensors);
            metricAccumulators.add(metric.metricName, statistic);
        }
        metrics.batches += 1;
        metrics.rows += rows;
    };

    const uint64_t batchesPerEpoch = session.getNumBatchesPerEpoch(exampleType);
    try {
        // Evaluation reports are full-population reports. Request every batch in the
        // split explicitly from this fresh session.
        for (uint64_t batchNum = 0; batchNum < batchesPerEpoch; ++batchNum) {
            // Free a slot (and that batch's session lease) before leasing the next batch.
            if (inFlight.size() == depth)
                consumeOldest();

            InFlightEvaluationBatch submitted;
            uint64_t requestedBatchNum = batchNum;
            submitted.lease = session.leaseBatch(exampleType, requestedBatchNum);
            if (requestedBatchNum != batchNum) {
                throw std::runtime_error("TrainingRuns composed ensemble evaluation session did not return requested batch " +
                                         std::to_string(batchNum) + " for full-population evaluation.");
            }
            submitted.evaluatorBatch = inferenceBatchForInputBindings(artifacts.evaluator.externalInputNames,
                                                                      inputBindings,
                                                                      submitted.lease.get(),
                                                                      "TrainingRuns composed ensemble evaluation batch");
            submitted.rows = validBatchRowsForEvaluatorInputs(
                submitted.evaluatorBatch,
                artifacts.evaluator.externalInputNames,
                "TrainingRuns composed ensemble evaluation batch");
            const uint32_t slot = nextSlot;
            nextSlot = (nextSlot + 1) % depth;
            submitted.done = artifacts.placedEvaluator->submitBatch(/*stampIndex=*/0,
                                                                    submitted.evaluatorBatch,
                                                                    submitted.outputs,
                                                                    submitted.outputReadyEvents,
                                                                    /*isInferenceOnly=*/true,
                                                                    /*reusableProcessingFinishedEvent=*/nullptr,
                                                                    /*waitForOutputsOnProcessingStream=*/true,
                                                                    /*submitTiming=*/nullptr,
                                                                    slot);
            submitted.metricStatisticTensors =
                artifacts.placedEvaluator->getMetricBatchStatisticTensorsForSlot(/*stampIndex=*/0, slot);
            inFlight.push_back(std::move(submitted));
        }
        while (!inFlight.empty())
            consumeOldest();
    } catch (...) {
        // Don't release a lease (or its evaluator Batch) while the GPU may still read it.
        for (InFlightEvaluationBatch& pending : inFlight) {
            if (pending.done.isInitialized())
                pending.done.synchronize();
        }
        throw;
    }

    std::vector<std::optional<double>> namedValuesForOverall;
    namedValuesForOverall.reserve(artifacts.losses.size());
    for (const ResolvedEnsembleLoss& loss : artifacts.losses) {
        auto rowsIt = weightedLossRows.find(loss.lossName);
        if (rowsIt == weightedLossRows.end() || rowsIt->second == 0) {
            metrics.lossValues[loss.lossName] = std::nullopt;
            namedValuesForOverall.push_back(std::nullopt);
            continue;
        }
        const double value = weightedLossSums.at(loss.lossName) / static_cast<double>(rowsIt->second);
        metrics.lossValues[loss.lossName] = value;
        namedValuesForOverall.push_back(value);
    }
    metrics.overallLoss = weightedLossSumFromWeightedLossValues(namedValuesForOverall);

    for (const ResolvedEnsembleMetric& metric : artifacts.metrics) {
        metrics.metricValues[metric.metricName] =
            metricAccumulators.value(metric.metricName);
        const std::optional<MetricBatchStat> statistic =
            metricAccumulators.statistic(metric.metricName);
        if (statistic.has_value()) {
            metrics.metricStats.emplace(metric.metricName, statistic.value());
        }
    }
    return metrics;
}

void applyComposedEvaluationMetricsToEnsemble(TrainingEnsembleResult& ensemble,
                                              const ComposedEnsembleEvaluationMetrics& metrics,
                                              bool testPhase) {
    std::vector<std::optional<double>> namedValuesForOverall;
    namedValuesForOverall.reserve(ensemble.namedMetrics.size());
    for (TrainingNamedMetricResult& namedMetric : ensemble.namedMetrics) {
        auto valueIt = metrics.lossValues.find(namedMetric.name);
        const std::optional<double> value = valueIt == metrics.lossValues.end() ? std::optional<double>{} : valueIt->second;
        if (testPhase) {
            namedMetric.testValue = value;
        } else {
            namedMetric.trainValue = value;
        }
        namedValuesForOverall.push_back(value);
    }
    const std::optional<double> overall = weightedLossSumFromWeightedLossValues(namedValuesForOverall);
    if (testPhase) {
        ensemble.ensembleTestLoss = overall;
    } else {
        ensemble.ensembleTrainingLoss = overall;
    }

    for (TrainingNamedMetricResult& namedMetric : ensemble.namedGraphMetrics) {
        auto valueIt = metrics.metricValues.find(namedMetric.name);
        const std::optional<double> value = valueIt == metrics.metricValues.end() ? std::optional<double>{} : valueIt->second;
        if (testPhase) {
            namedMetric.testValue = value;
        } else {
            namedMetric.trainValue = value;
        }
    }
}

void retainNamedLossesAvailableInArtifacts(TrainingEnsembleResult& ensemble,
                                            const std::vector<ResolvedEnsembleLoss>& losses) {
    std::set<std::string> activeLossNames;
    for (const ResolvedEnsembleLoss& loss : losses) {
        activeLossNames.insert(loss.lossName);
    }
    ensemble.namedMetrics.erase(
        std::remove_if(ensemble.namedMetrics.begin(),
                       ensemble.namedMetrics.end(),
                       [&](const TrainingNamedMetricResult& metric) {
                           return activeLossNames.count(metric.name) == 0;
                       }),
        ensemble.namedMetrics.end());
}

void retainNamedGraphMetricsAvailableInArtifacts(TrainingEnsembleResult& ensemble,
                                                 const std::vector<ResolvedEnsembleMetric>& metrics) {
    std::set<std::string> activeMetricNames;
    for (const ResolvedEnsembleMetric& metric : metrics) {
        activeMetricNames.insert(metric.metricName);
    }
    ensemble.namedGraphMetrics.erase(
        std::remove_if(ensemble.namedGraphMetrics.begin(),
                       ensemble.namedGraphMetrics.end(),
                       [&](const TrainingNamedMetricResult& metric) {
                           return activeMetricNames.count(metric.name) == 0;
                       }),
        ensemble.namedGraphMetrics.end());
}


Batch inferenceBatchForInputBindings(const std::vector<std::string>& inputNames,
                                     const std::vector<TrainingInputBinding>& inputBindings,
                                     const Batch& sourceBatch,
                                     const std::string& missingInputContext) {
    std::map<std::string, std::string> batchInputByNetworkInput;
    for (const TrainingInputBinding& binding : inputBindings) {
        if (!binding.isInitialized()) {
            throw std::runtime_error(missingInputContext + " received an uninitialized dataset input binding.");
        }
        auto [it, inserted] = batchInputByNetworkInput.emplace(
            binding.getNetworkInputName(), binding.getBatchInputName());
        if (!inserted && it->second != binding.getBatchInputName()) {
            throw std::runtime_error(missingInputContext + " received conflicting dataset input bindings for NetworkInput '" +
                                     binding.getNetworkInputName() + "'.");
        }
    }

    Batch inferenceBatch;
    const std::optional<uint32_t> validExampleCount = sourceBatch.getValidExampleCount();
    if (validExampleCount.has_value()) {
        inferenceBatch.setValidExampleCount(validExampleCount.value());
    }
    for (const std::string& inputName : inputNames) {
        const auto bindingIt = batchInputByNetworkInput.find(inputName);
        if (bindingIt == batchInputByNetworkInput.end()) {
            throw std::runtime_error(missingInputContext + " has no dataset binding for inference input '" + inputName + "'.");
        }
        const std::string& batchInputName = bindingIt->second;
        if (!sourceBatch.contains(batchInputName)) {
            throw std::runtime_error(missingInputContext + " is missing dataset field '" + batchInputName +
                                     "' bound to inference input '" + inputName + "'.");
        }
        const BatchValue& value = sourceBatch.at(batchInputName);
        if (std::holds_alternative<ThorImplementation::Tensor>(value)) {
            inferenceBatch.insert(inputName, std::get<ThorImplementation::Tensor>(value));
        } else if (std::holds_alternative<ThorImplementation::RaggedTensor>(value)) {
            inferenceBatch.insert(inputName, std::get<ThorImplementation::RaggedTensor>(value));
        } else if (std::holds_alternative<DeviceBatchReference>(value)) {
            inferenceBatch.insert(inputName, std::get<DeviceBatchReference>(value));
        } else {
            throw std::runtime_error(missingInputContext + " dataset field '" + batchInputName +
                                     "' bound to input '" + inputName + "' has an unsupported value type.");
        }
        const std::optional<BatchSourceReference> sourceReference =
            sourceBatch.getSourceReference(batchInputName);
        if (sourceReference.has_value()) {
            inferenceBatch.setSourceReference(inputName, sourceReference.value());
        }
    }
    return inferenceBatch;
}

bool compiledDatasetInputBindingsEqual(const CompiledDatasetInputBindings& lhs,
                                       const CompiledDatasetInputBindings& rhs) {
    return lhs.trainingInputBindings == rhs.trainingInputBindings &&
           lhs.fieldRequirements == rhs.fieldRequirements;
}


}  // namespace


void TrainingRuns::validateTestData(const TrainingData& data) const {
    if (data.getBatching().getBatchSize() == 0) {
        throw std::runtime_error("TrainingRuns test_data has batch_size=0.");
    }
    data.requireNonEmptyPartition(ExampleType::TEST, "TrainingRuns test_data");
}

void TrainingRuns::evaluateEnsembles(std::vector<TrainingRunResult>& results,
                                     std::map<std::string, TrainingEnsembleResult>& ensembleResultsByGroup) const {
    if (ensembleResultsByGroup.empty()) {
        return;
    }

    const std::map<std::string, std::vector<EnsembleMemberSpecRef>> byGroup = completedEnsembleMembersByGroup(runs, results);
    for (const auto& [groupName, members] : byGroup) {
        if (members.empty()) {
            continue;
        }
        auto ensembleIt = ensembleResultsByGroup.find(groupName);
        if (ensembleIt == ensembleResultsByGroup.end()) {
            continue;
        }

        bool hasEvaluationData = false;
        for (const EnsembleMemberSpecRef& sourceMember : members) {
            if (sourceMember.spec != nullptr && sourceMember.spec->trainer != nullptr &&
                sourceMember.spec->trainer->trainingData != nullptr) {
                hasEvaluationData = true;
                break;
            }
        }
        if (!hasEvaluationData) {
            ensembleIt->second.ensembleTrainingLoss = std::nullopt;
            continue;
        }

        if (ensembleIt->second.namedMetrics.empty() && ensembleIt->second.namedGraphMetrics.empty()) {
            ensembleIt->second.ensembleTrainingLoss = std::nullopt;
            continue;
        }

        std::optional<TrainingRunsComposedEvaluatorArtifacts> composedArtifactsForCurrentBatchSize;
        uint64_t currentComposedArtifactsBatchSize = 0;
        bool retainedReportableArtifacts = false;
        auto composedArtifactsForBatchSize = [&](uint64_t batchSize) -> TrainingRunsComposedEvaluatorArtifacts& {
            if (!composedArtifactsForCurrentBatchSize.has_value() || currentComposedArtifactsBatchSize != batchSize) {
                // A placed composed evaluator owns GPU allocations for a concrete batch shape.  Keep only
                // the currently needed shape resident so a fold with a different validation population size
                // releases the previous evaluator before placing the next one.
                composedArtifactsForCurrentBatchSize.reset();
                currentComposedArtifactsBatchSize = 0;
                composedArtifactsForCurrentBatchSize.emplace(loadTrainingRunsComposedEvaluatorArtifacts(
                    members,
                    batchSize,
                    reportOrderForGroup(groupName),
                    "TrainingRuns composed ensemble training-population evaluation for ensemble_group '" + groupName +
                        "' batch_size=" + std::to_string(batchSize)));
                currentComposedArtifactsBatchSize = batchSize;
            }
            if (!retainedReportableArtifacts) {
                retainNamedLossesAvailableInArtifacts(ensembleIt->second, composedArtifactsForCurrentBatchSize->losses);
                retainNamedGraphMetricsAvailableInArtifacts(ensembleIt->second, composedArtifactsForCurrentBatchSize->metrics);
                retainedReportableArtifacts = true;
            }
            return *composedArtifactsForCurrentBatchSize;
        };

        std::map<std::string, std::vector<std::optional<double>>> sourcePopulationLossesByName;
        MetricEpochAccumulatorMap sourcePopulationMetricAccumulators;
        std::vector<double> sourcePopulationRowWeights;
        sourcePopulationRowWeights.reserve(members.size());
        for (const TrainingNamedMetricResult& metric : ensembleIt->second.namedMetrics) {
            sourcePopulationLossesByName[metric.name].reserve(members.size());
        }

        for (const EnsembleMemberSpecRef& sourceMember : members) {
            if (sourceMember.spec == nullptr || sourceMember.spec->trainer == nullptr ||
                sourceMember.spec->trainer->trainingData == nullptr) {
                sourcePopulationRowWeights.push_back(0.0);
                for (const TrainingNamedMetricResult& metric : ensembleIt->second.namedMetrics) {
                    sourcePopulationLossesByName[metric.name].push_back(std::nullopt);
                }
                continue;
            }

            const TrainingData& sourceData = *sourceMember.spec->trainer->trainingData;
            const CompiledDatasetInputBindings sourceBindings =
                sourceMember.spec->trainer->resolveDatasetInputsForData(sourceData, /*inferenceOnly=*/true);
            std::shared_ptr<BatchSession> sourceSession = sourceData.openSession(
                sourceMember.spec->trainer->getRuntimeConfig().maxInFlightBatches,
                sourceBindings.fieldRequirements);
            TrainingRunsComposedEvaluatorArtifacts& sourceArtifacts = composedArtifactsForBatchSize(
                sourceSession->getBatchSize());
            ComposedEnsembleEvaluationMetrics sourceMetrics = evaluateComposedEnsembleReportsOnSession(
                sourceArtifacts,
                *sourceSession,
                sourceMember.spec->trainer->getRuntimeConfig().maxInFlightBatches,
                ExampleType::VALIDATE,
                sourceBindings.trainingInputBindings);
            // The composed evaluator has already used ensemble member weights to
            // form predictions. Across source validation splits, losses retain
            // their valid-row mean semantics while graph metrics combine their
            // declared sufficient statistics so ensemble_train_* is the exact
            // validation-union report.
            sourcePopulationRowWeights.push_back(static_cast<double>(sourceMetrics.rows));
            for (const TrainingNamedMetricResult& metric : ensembleIt->second.namedMetrics) {
                auto valueIt = sourceMetrics.lossValues.find(metric.name);
                sourcePopulationLossesByName[metric.name].push_back(
                    valueIt == sourceMetrics.lossValues.end() ? std::optional<double>{} : valueIt->second);
            }
            for (const TrainingNamedMetricResult& metric : ensembleIt->second.namedGraphMetrics) {
                const auto statisticIt = sourceMetrics.metricStats.find(metric.name);
                if (statisticIt == sourceMetrics.metricStats.end()) {
                    continue;
                }
                sourcePopulationMetricAccumulators.add(
                    metric.name, statisticIt->second);
            }
        }

        std::vector<std::optional<double>> namedTrainValuesForOverall;
        namedTrainValuesForOverall.reserve(ensembleIt->second.namedMetrics.size());
        for (TrainingNamedMetricResult& metric : ensembleIt->second.namedMetrics) {
            metric.trainValue = weightedAverage(sourcePopulationLossesByName[metric.name], sourcePopulationRowWeights);
            namedTrainValuesForOverall.push_back(metric.trainValue);
        }
        ensembleIt->second.ensembleTrainingLoss = weightedLossSumFromWeightedLossValues(namedTrainValuesForOverall);
        for (TrainingNamedMetricResult& metric : ensembleIt->second.namedGraphMetrics) {
            metric.trainValue = sourcePopulationMetricAccumulators.value(metric.name);
        }
    }
}

struct MemberGraphEvaluationMetrics {
    std::optional<double> loss{};
    std::map<std::string, std::optional<double>> lossValues{};
    std::map<std::string, std::optional<double>> metricValues{};
    std::map<std::string, MetricBatchStat> metricStats{};
    uint64_t batches = 0;
    uint64_t rows = 0;
};

std::vector<MemberGraphEvaluationMetrics> evaluateMemberGraphReportsOnData(
    const std::vector<EnsembleMemberSpecRef>& members,
    const std::vector<CompiledDatasetInputBindings>& memberBindings,
    uint64_t batchSize,
    const std::vector<std::string>& requestedReportNames,
    const TrainingData& data,
    ExampleType exampleType,
    const std::string& context) {
    if (memberBindings.size() != members.size()) {
        throw std::runtime_error(context + " requires one compiled dataset binding set per member.");
    }
    std::vector<MemberGraphEvaluationMetrics> memberMetrics;
    memberMetrics.reserve(members.size());
    for (size_t memberIndex = 0; memberIndex < members.size(); ++memberIndex) {
        const EnsembleMemberSpecRef& member = members[memberIndex];
        MemberGraphEvaluationMetrics result;
        if (member.spec == nullptr || member.spec->trainer == nullptr) {
            memberMetrics.push_back(result);
            continue;
        }
        TrainingRunsComposedEvaluatorArtifacts artifacts = loadTrainingRunsComposedEvaluatorArtifacts(
            std::vector<EnsembleMemberSpecRef>{member},
            batchSize,
            requestedReportNames,
            context + " member '" + member.spec->runName + "'");
        if (!artifacts.losses.empty() || !artifacts.metrics.empty()) {
            std::shared_ptr<BatchSession> session = data.openSession(
                member.spec->trainer->getRuntimeConfig().maxInFlightBatches,
                memberBindings[memberIndex].fieldRequirements);
            ComposedEnsembleEvaluationMetrics metrics = evaluateComposedEnsembleReportsOnSession(
                artifacts,
                *session,
                member.spec->trainer->getRuntimeConfig().maxInFlightBatches,
                exampleType,
                memberBindings[memberIndex].trainingInputBindings);
            result.loss = metrics.overallLoss;
            result.lossValues = std::move(metrics.lossValues);
            result.metricValues = std::move(metrics.metricValues);
            result.metricStats = std::move(metrics.metricStats);
            result.batches = metrics.batches;
            result.rows = metrics.rows;
        }
        memberMetrics.push_back(std::move(result));
    }
    return memberMetrics;
}

void applyGraphEvaluationMemberTestStats(std::vector<TrainingRunResult>& results,
                                         TrainingEnsembleResult& ensemble,
                                         const std::vector<EnsembleMemberSpecRef>& members,
                                         const TrainingData& testData,
                                         const std::vector<MemberGraphEvaluationMetrics>& memberMetrics) {
    const uint64_t batchSize = testData.getBatching().getBatchSize();
    const uint64_t testExamples = testData.getSplits().getTest().size();
    const uint64_t stepsPerEpoch = (testExamples + batchSize - 1) / batchSize;

    for (size_t i = 0; i < members.size(); ++i) {
        if (members[i].spec == nullptr || members[i].spec->trainer == nullptr) {
            continue;
        }
        const MemberGraphEvaluationMetrics metrics = i < memberMetrics.size() ? memberMetrics[i] : MemberGraphEvaluationMetrics{};
        TrainingRunResult& runResult = results[members[i].runIndex];
        TrainingStatsSnapshot testStats;
        if (runResult.finalTestStats.has_value()) {
            testStats = *runResult.finalTestStats;
        }
        if (members[i].result != nullptr && members[i].result->savedModelNetworkName.has_value()) {
            testStats.networkName = *members[i].result->savedModelNetworkName;
        } else if (members[i].spec->trainer->getNetwork() != nullptr) {
            testStats.networkName = members[i].spec->trainer->getNetwork()->getNetworkName();
        } else {
            testStats.networkName = members[i].spec->runName;
        }
        testStats.datasetName = testData.getDatasetName();
        testStats.phase = TrainingEventPhase::TEST;
        testStats.epoch = 1;
        testStats.epochs = 1;
        testStats.step = metrics.batches;
        testStats.stepInEpoch = metrics.batches;
        testStats.stepsPerEpoch = stepsPerEpoch;
        testStats.batchSize = batchSize;
        testStats.validExamplesInBatch =
            metrics.rows == 0 ? 0 : ((metrics.rows - 1) % batchSize) + 1;
        testStats.samplesProcessedInEpoch = metrics.rows;
        testStats.samplesProcessed = metrics.rows;
        testStats.loss = metrics.loss;
        for (const auto& [name, value] : metrics.lossValues) {
            if (value.has_value()) {
                testStats.metrics[name] = *value;
            }
        }
        for (const auto& [name, value] : metrics.metricValues) {
            if (value.has_value()) {
                testStats.metrics[name] = *value;
            }
        }
        for (const auto& [name, statistic] : metrics.metricStats) {
            testStats.metricBatchStats[name] = statistic;
        }
        runResult.finalTestStats = std::move(testStats);
    }

    for (TrainingEnsembleMemberResult& memberResult : ensemble.members) {
        for (size_t i = 0; i < members.size(); ++i) {
            if (members[i].spec != nullptr && memberResult.runName == members[i].spec->runName) {
                const MemberGraphEvaluationMetrics metrics = i < memberMetrics.size() ? memberMetrics[i] : MemberGraphEvaluationMetrics{};
                memberResult.status = results[members[i].runIndex].status;
                memberResult.finalTestLoss = metrics.loss;
                memberResult.finalTestMetrics.clear();
                for (const auto& [name, value] : metrics.metricValues) {
                    if (value.has_value()) {
                        memberResult.finalTestMetrics[name] = *value;
                    }
                }
            }
        }
    }
}

void TrainingRuns::evaluateEnsemblesOnTestData(
    std::vector<TrainingRunResult>& results,
    std::map<std::string, TrainingEnsembleResult>& ensembleResultsByGroup,
    std::shared_ptr<const TrainingData> testData) const {
    if (testData == nullptr || ensembleResultsByGroup.empty()) {
        return;
    }

    const uint64_t batchSize = testData->getBatching().getBatchSize();
    const std::map<std::string, std::vector<EnsembleMemberSpecRef>> byGroup =
        completedEnsembleMembersByGroup(runs, results);
    for (const auto& [groupName, members] : byGroup) {
        if (members.empty()) {
            continue;
        }
        auto ensembleIt = ensembleResultsByGroup.find(groupName);
        if (ensembleIt == ensembleResultsByGroup.end()) {
            continue;
        }

        if (ensembleIt->second.namedMetrics.empty() && ensembleIt->second.namedGraphMetrics.empty()) {
            ensembleIt->second.ensembleTestLoss = std::nullopt;
            continue;
        }

        TrainingRunsComposedEvaluatorArtifacts composedArtifacts = loadTrainingRunsComposedEvaluatorArtifacts(
            members,
            batchSize,
            reportOrderForGroup(groupName),
            "TrainingRuns composed ensemble test evaluation for ensemble_group '" + groupName + "'");
        retainNamedLossesAvailableInArtifacts(ensembleIt->second, composedArtifacts.losses);
        retainNamedGraphMetricsAvailableInArtifacts(ensembleIt->second, composedArtifacts.metrics);

        std::vector<CompiledDatasetInputBindings> memberBindings;
        memberBindings.reserve(members.size());
        for (const EnsembleMemberSpecRef& member : members) {
            if (member.spec == nullptr || member.spec->trainer == nullptr) {
                throw std::runtime_error(
                    "TrainingRuns composed ensemble test evaluation requires a trainer for every completed member.");
            }
            memberBindings.push_back(
                member.spec->trainer->resolveDatasetInputsForData(*testData, /*inferenceOnly=*/true));
        }
        const CompiledDatasetInputBindings& composedBindings = memberBindings.front();
        for (size_t memberIndex = 1; memberIndex < memberBindings.size(); ++memberIndex) {
            if (!compiledDatasetInputBindingsEqual(composedBindings, memberBindings[memberIndex])) {
                throw std::runtime_error(
                    "TrainingRuns composed ensemble test evaluation requires every member to resolve the same "
                    "NetworkInput-to-dataset-field bindings for the shared test_data recipe.");
            }
        }

        std::shared_ptr<BatchSession> composedSession = testData->openSession(
            members.front().spec->trainer->getRuntimeConfig().maxInFlightBatches,
            composedBindings.fieldRequirements);
        ComposedEnsembleEvaluationMetrics metrics = evaluateComposedEnsembleReportsOnSession(
            composedArtifacts,
            *composedSession,
            members.front().spec->trainer->getRuntimeConfig().maxInFlightBatches,
            ExampleType::TEST,
            composedBindings.trainingInputBindings);
        applyComposedEvaluationMetricsToEnsemble(ensembleIt->second, metrics, /*testPhase=*/true);

        std::vector<MemberGraphEvaluationMetrics> memberMetrics = evaluateMemberGraphReportsOnData(
            members,
            memberBindings,
            batchSize,
            reportOrderForGroup(groupName),
            *testData,
            ExampleType::TEST,
            "TrainingRuns composed ensemble per-member test evaluation for ensemble_group '" + groupName + "'");
        applyGraphEvaluationMemberTestStats(results, ensembleIt->second, members, *testData, memberMetrics);
    }
}


void TrainingRuns::validateFitOptions(const TrainerFitOptions& options) const {
    for (const TrainingRunsSpec& spec : runs) {
        try {
            spec.trainer->validateFitOptions(options);
        } catch (const std::exception& e) {
            throw std::runtime_error("TrainingRuns run '" + spec.runName + "' has invalid fit options: " + e.what());
        }
    }
}

}  // namespace Thor

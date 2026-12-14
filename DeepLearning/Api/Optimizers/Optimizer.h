#pragma once

#include "DeepLearning/Api/DataType.h"
#include "DeepLearning/Implementation/Layers/TrainableLayer.h"
#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/TarFile/TarReader.h"
#include "Utilities/TarFile/TarWriter.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <optional>

// Note: The interface here is what the end user can use, and should include only all of the functionality that the user may want,
//       that is common to all (or the vast majority) of optimizers.

namespace Thor {

class Network;
class PlacedNetwork;

class Optimizer {
   public:
    virtual ~Optimizer() = default;

    virtual std::shared_ptr<ThorImplementation::Optimizer> stamp(std::shared_ptr<ThorImplementation::TrainableLayer> trainableLayer) = 0;
    virtual void compile(std::shared_ptr<ThorImplementation::Optimizer> physicalOptimizer,
                         ThorImplementation::Tensor weights,
                         Stream gradientStream) {
        physicalOptimizer->compile(weights, gradientStream);
    }
    // Sets each state tensor of a placed optimizer (see ThorImplementation::Optimizer::stateOptimizer()), on its gradient
    // update stream: a later stamp copies the first stamp's (its sister's), the first stamp of a loaded optimizer
    // reads the saved state, and otherwise each state takes its initial value (its parameter's initializer). A saved
    // state must match the placed one name for name. Returns the event the state is ready at.
    virtual std::vector<Event> initialize(std::shared_ptr<ThorImplementation::Optimizer> physicalOptimizer,
                                          bool isFirstStamp,
                                          std::shared_ptr<ThorImplementation::Optimizer> physicalSisterOptimizer,
                                          std::optional<Event> sisterOptimizerLoadedEvent);

    // Advances every placed optimizer's hyperparameter schedule (learning rate, step counters) to this batch: once per
    // parameter per GPU, since the stamps on one GPU share their optimizers. The training runner calls it every batch.
    static void updateHyperParameters(PlacedNetwork *placedNetwork, uint64_t epoch, uint64_t batch, uint64_t batchesPerEpoch);

    uint64_t getId() const { return id; }
    bool operator==(const Optimizer &other) const { return id == other.id; }

    // architectureJson(), and with saveOptimizerState each state tensor of the placed optimizer: the file
    // "<filenamePrefix>_<optimizer_type>_<state>.tensor", named in the json as "<state>_tensor", with its dtype
    // ("<state>_dtype") and the next rounding step. An optimizer with runtime counters (a step count) adds them.
    virtual nlohmann::json serialize(thor_file::TarWriter &archiveWriter,
                                     Stream stream,
                                     std::shared_ptr<ThorImplementation::Optimizer> physicalOptimizer,
                                     std::string filenamePrefix,
                                     bool saveOptimizerState) const;

    static std::shared_ptr<Optimizer> deserialize(std::shared_ptr<thor_file::TarReader> &archiveReader,
                                                  const nlohmann::json &j);
    using Deserializer =
        std::function<std::shared_ptr<Optimizer>(std::shared_ptr<thor_file::TarReader> &archiveReader, const nlohmann::json &)>;
    static std::unordered_map<std::string, Deserializer> &getRegistry();
    static void registerLayer(std::string name, Deserializer fn);

    virtual nlohmann::json architectureJson() const = 0;

    virtual std::string getVersion() const;

    virtual std::string getType() const = 0;

    // Every optimizer object, deserialized ones included, gets its own fresh id. The original id is the id it was
    // saved under (its own id when it was built directly), as with Tensor::getOriginalId(); nothing maps one to the
    // other across loads.
    uint64_t getOriginalId() const { return originalId; }

    // Internal placement policy. Network::resetOptimizers() marks every optimizer
    // in the logical graph so a fresh placement ignores serialized optimizer
    // tensors and starts runtime counters from their first-placement values.
    virtual void initializeStateAsNew() { initializeStateAsNew_ = true; }
    virtual void clearInitializeStateAsNew() { initializeStateAsNew_ = false; }
    [[nodiscard]] bool shouldInitializeStateAsNew() const { return initializeStateAsNew_; }

    virtual std::shared_ptr<Optimizer> clone() const = 0;

    // ---- The dtype the optimizer stores its per-weight state in (moments, velocities, accumulators) ----
    //
    // FP32, BF16, or nullopt for "by the weights" (BF16 for weights of 16 bits or fewer: FP16, BF16, FP8; FP32
    // otherwise), set through each optimizer's Builder::stateDataType. isStateDataTypeWeightsDataType(): SGD's
    // choice, the weights' own dtype (getStateDataType() is then nullopt). BF16 state is rounded
    // stochastically (see Utilities/Expression/StochasticRound.h; Thor's stochastic-rounding setting can turn it off,
    // Utilities/Common/RoundingSetting.h); the update is computed in FP32 from the state
    // before it is rounded. Saved in the json ("state_dtype", and the next rounding seed's number, "state_round_step").
    [[nodiscard]] std::optional<DataType> getStateDataType() const { return stateDataType_; }
    [[nodiscard]] bool isStateDataTypeWeightsDataType() const { return stateDataTypeIsWeightsDataType_; }

    // How a json names a state dtype ("fp32", "bf16", "fp16", "fp8_e4m3", "fp8_e5m2"), and back (throws for others).
    [[nodiscard]] static std::string stateDataTypeName(DataType dataType);
    [[nodiscard]] static DataType stateDataTypeFromName(const std::string &name);

   protected:
    // Only subclasses can be instantiated
    Optimizer();
    Optimizer(uint64_t originalId);

    // The state dtype choices that are not a fixed dtype: by the weights, or the weights' own dtype.
    enum class StateDataTypeChoice { ByWeights, WeightsDataType };

    // FP32, BF16 or nullopt (by the weights); anything else throws std::invalid_argument.
    void setStateDataTypeOption(std::optional<DataType> stateDataType);
    void setStateDataTypeOption(StateDataTypeChoice choice);
    // The option and the saved rounding step onto a stamped optimizer (step 0 when the state is initialized as new).
    void applyStateStorageOptions(ThorImplementation::Optimizer &physicalOptimizer) const;
    // "state_dtype" ("fp32", "bf16", "auto" for by the weights, "weights" for the weights' own dtype) and
    // "state_round_step", into an architecture json.
    void writeStateStorageOptionsJson(nlohmann::json &j) const;
    void readStateStorageOptionsJson(const nlohmann::json &j);
    // The saved state files of a deserialized optimizer ("<state>_tensor" entries of j), which initialize() reads at
    // the first stamp of its next placement.
    void readSavedStateFiles(const nlohmann::json &j, std::shared_ptr<thor_file::TarReader> &archiveReader);

    // The number of the next update's rounding seed, as saved; a stamp starts from it.
    uint32_t stateRoundStep_ = 0;

    template <typename Builder>
    friend class OptimizerStateDataTypeOption;

    void addToNetwork(Network *network);

    uint64_t originalId;

    bool initializeStateAsNew_ = false;

    friend class Network;

   private:
    std::optional<DataType> stateDataType_ = std::nullopt;
    bool stateDataTypeIsWeightsDataType_ = false;

    // State name -> archive file, until the first stamp reads them (the archive's files may not last longer).
    std::shared_ptr<thor_file::TarReader> savedStateArchiveReader;
    std::map<std::string, std::string> savedStateFiles;

    uint64_t id;
    static std::atomic<uint64_t> nextId;
};

// The state dtype option of an optimizer's Builder (every API optimizer's Builder derives from it).
template <typename Builder>
class OptimizerStateDataTypeOption {
   public:
    virtual ~OptimizerStateDataTypeOption() = default;

    // The dtype the optimizer's per-weight state (moments, velocities, accumulators) is stored in: FP32, BF16, or
    // nullopt for by each parameter's weights (BF16 for weights of 16 bits or fewer: FP16, BF16, FP8; FP32 otherwise).
    // Not given: by the weights. BF16 state is half the memory and half the memory traffic of an update;
    // it is rounded stochastically, which keeps it unbiased, and the update is computed in FP32 from the state before
    // it is rounded.
    virtual Builder &stateDataType(std::optional<DataType> _stateDataType) {
        THOR_THROW_IF_FALSE(!this->_stateDataType.has_value());
        if (_stateDataType.has_value() && _stateDataType.value() != DataType::FP32 && _stateDataType.value() != DataType::BF16) {
            throw std::invalid_argument("An optimizer's state dtype must be FP32 or BF16 (or unset, to follow the weights).");
        }
        this->_stateDataType = _stateDataType;
        return static_cast<Builder &>(*this);
    }

   protected:
    void applyStateDataTypeOption(Optimizer &optimizer) const {
        if (_stateDataType.has_value()) {
            optimizer.setStateDataTypeOption(_stateDataType.value());
        }
    }

    std::optional<std::optional<DataType>> _stateDataType;
};

}  // namespace Thor

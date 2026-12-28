#pragma once
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Api/Tensor/Tensor.h"
#include <optional>
#include "Utilities/TarFile/TarReader.h"
#include "Utilities/TarFile/TarWriter.h"

#include "DeepLearning/Implementation/Layers/Layer.h"
#include "Utilities/Random/SeedDerivation.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/TensorOperations/Ragged/RaggedPartitionRequirement.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace ThorImplementation {
class StampedNetwork;
}
namespace Thor {

class Network;
class Initializer;

class Layer {
   public:
    Layer() : initialized(false), id(getUnusedId()) {}
    virtual ~Layer() {}

    uint64_t getId() const { return id; }
    virtual std::string getLayerVersion() const { return "1.0.0"; }

    virtual std::optional<Tensor> getFeatureOutput() const { return featureOutput; }
    virtual std::optional<Tensor> getFeatureInput() const { return featureInput; }

    virtual std::vector<Tensor> getOutputsFromInput(Tensor inputTensor) {
        THOR_THROW_IF_FALSE(getFeatureInput().has_value());
        THOR_THROW_IF_FALSE(getFeatureOutput().has_value());
        THOR_THROW_IF_FALSE(inputTensor == getFeatureInput().value());
        return {getFeatureOutput().value()};
    }

    virtual bool mustConnectAllInputsToDriveOutput() const { return false; }
    virtual void informThatInputConnectionMade(Tensor inputTensor) {}

    // Some API layers keep temporary bookkeeping while Network::topologicalSort() waits for
    // every logical input to arrive before emitting an output tensor.  The same Network can be
    // sorted, placed, or re-placed more than once, so that traversal/stamping state must be reset
    // before each graph walk or physical stamping pass.
    virtual void resetGraphTraversalState() {}

    bool isInitialized() { return initialized; }

    virtual void preOptimize(Tensor inputTensor, uint64_t batchSize, Stream stream) {}

    [[nodiscard]] virtual uint64_t getOutputTensorBytes(uint32_t batchSize) const {
        if (!featureOutput.has_value())
            return 0UL;
        const Tensor& output = featureOutput.value();
        const uint64_t outputBytes = output.getTotalSizeInBytes();
        // Most API tensors are per-example shapes and need the runtime batch prepended.
        // Batch-shaped outputs (notably packed ragged [T_max,...] values) already
        // describe their complete physical capacity and must be counted exactly once.
        return outputTensorDimensionsIncludeBatch(output) ? outputBytes : outputBytes * batchSize;
    }
    [[nodiscard]] virtual uint64_t getFirstInstanceMemRequirementInBytes(uint32_t batchSize,
                                                                         ThorImplementation::TensorPlacement tensorPlacement) const {
        return getOutputTensorBytes(batchSize);
    }

    [[nodiscard]] virtual uint64_t getNonFirstInstanceMemRequirementInBytes(uint32_t batchSize,
                                                                            ThorImplementation::TensorPlacement tensorPlacement) const {
        return getFirstInstanceMemRequirementInBytes(batchSize, tensorPlacement);
    }

    bool operator==(const Layer &other) const { return id == other.id; }
    bool operator!=(const Layer &other) const { return id != other.id; }
    bool operator<(const Layer &other) const { return id < other.id; }
    bool operator>(const Layer &other) const { return id > other.id; }

    virtual int getConnectionType(Tensor connectingTensor) const {
        THOR_THROW_IF_FALSE(connectingTensor == getFeatureInput().value() || connectingTensor == getFeatureOutput().value());
        return 0;
    }

    // Optional semantic port names used only for graph diagnostics. Layers with
    // named/multi-port interfaces should override these; generic layers still get
    // an actionable numeric port index from Network's graph indexes.
    [[nodiscard]] virtual std::optional<std::string> getInputPortName(const Tensor& inputTensor) const {
        (void)inputTensor;
        return std::nullopt;
    }

    [[nodiscard]] virtual std::optional<std::string> getOutputPortName(const Tensor& outputTensor) const {
        (void)outputTensor;
        return std::nullopt;
    }

    // Placement-facing contract for a logical row-partition input. Network only
    // calls this for tensors known to be row-partition routing tokens. An ordinary Layer has no structural requirement
    // unless it declares one explicitly, so a new ragged consumer fails closed instead of silently materializing [B+1].
    [[nodiscard]] virtual ThorImplementation::RaggedPartitionRequirement
    getRaggedPartitionRequirementForInput(const Tensor& inputTensor) const {
        (void)inputTensor;
        return ThorImplementation::RaggedPartitionRequirement::NONE;
    }

    // Placement may need a stronger representation in training than inference
    // when a backward-only physical consumer requires additional partition
    // information.  Most layers have identical forward/backward requirements,
    // so the default delegates to getRaggedPartitionRequirementForInput.
    [[nodiscard]] virtual ThorImplementation::RaggedPartitionRequirement
    getRaggedPartitionRequirementForPlacement(const Tensor& inputTensor, bool inferenceOnly) const {
        (void)inferenceOnly;
        return getRaggedPartitionRequirementForInput(inputTensor);
    }

    // Returns true when the API tensor dimensions already describe the complete physical tensor,
    // including any batch dimension. Most layer outputs use the normal Thor convention where API
    // dimensions exclude batch and placement prepends it. Layers whose outputs are already
    // batch-shaped (for example reduction metrics) override this contract.
    [[nodiscard]] virtual bool outputTensorDimensionsIncludeBatch(const Tensor& outputTensor) const {
        (void)outputTensor;
        return false;
    }

    virtual std::vector<Tensor> getAllInputTensors() const {
        std::optional<Tensor> input = getFeatureInput();
        return input.has_value() ? std::vector<Tensor>{input.value()} : std::vector<Tensor>{};
    }

    virtual std::vector<Tensor> getAllOutputTensors() const { return {getFeatureOutput().value()}; }

    // Folding at inference. A layer may take the layer that alone reads its output into its own kernels when the network
    // is placed for inference only: a convolution the batch normalization after it (ConvolutionEnd.h). Whether this
    // layer takes `next`, as the two are built; the network adds that `next` is the only reader of this layer's one output
    // (Network::layerFoldedInto).
    [[nodiscard]] virtual bool foldsNextLayerAtInference(const Layer &next) const {
        (void)next;
        return false;
    }

    virtual std::shared_ptr<Layer> clone() const = 0;

    static uint64_t getUnusedId() { return nextId.fetch_add(1); }

    virtual std::string getLayerType() const = 0;

    // Serialize for the case that there is no state to save
    virtual nlohmann::json serialize(thor_file::TarWriter &archiveWriter, Stream stream) const { return architectureJson(); }
    // Serialize for the case that there is state to save, defaults to no-state version unless overridden.
    virtual nlohmann::json serialize(thor_file::TarWriter &archiveWriter,
                                     Stream stream,
                                     bool saveOptimizerState,
                                     ThorImplementation::StampedNetwork &stampedNetwork) const {
        return serialize(archiveWriter, stream);
    }
    // What a placed layer keeps from batch to batch that is neither a parameter's tensor nor an optimizer's (a
    // BatchNormalization: how many batches its running statistics average). A placement that takes over another's training
    // takes it with the layer's parameters: from that placement's layer, or from the layer's JSON as serialize() wrote it
    // (PlacedNetwork::copyTrainingStateFrom and its three siblings).
    virtual void copyPlacedState(ThorImplementation::Layer &destination, const ThorImplementation::Layer &source) const {
        (void)destination;
        (void)source;
    }
    virtual void loadPlacedState(ThorImplementation::Layer &destination, const nlohmann::json &savedLayer) const {
        (void)destination;
        (void)savedLayer;
    }
    static void deserialize(std::shared_ptr<thor_file::TarReader> &archiveReader, const nlohmann::json &j, Network *network);
    using Deserializer = std::function<void(const nlohmann::json &, Network *)>;
    static std::unordered_map<std::string, Deserializer> &get_registry();
    static void register_layer(std::string name, Deserializer fn);

    virtual nlohmann::json architectureJson() const { return nlohmann::json{}; };

    class Factory {
       public:
        static const Factory Activation;
        static const Factory Layer;
        static const Factory Learning;
        static const Factory Loss;
        static const Factory Metric;

        const std::string &value() const { return v; }

        operator const std::string &() const { return v; }

        bool operator==(const Factory &other) const { return v == other.v; }
        bool operator!=(const Factory &other) const { return !(*this == other); }
        bool operator==(const std::string &other) const { return v == other; }
        bool operator!=(const std::string &other) const { return !(*this == other); }

       private:
        explicit Factory(std::string s) : v(std::move(s)) {}
        std::string v;
    };

   protected:
    std::optional<Tensor> featureInput;
    std::optional<Tensor> featureOutput;

    // stamp (constructor) -> connect (by Network) -> compile (allocate) -> initialize (set state async)
    virtual std::shared_ptr<ThorImplementation::Layer> stamp(ThorImplementation::TensorPlacement placement,
                                                             std::shared_ptr<ThorImplementation::Layer> drivingLayer,
                                                             std::shared_ptr<Thor::Layer> drivingApiLayer,
                                                             Thor::Tensor connectingApiTensor,
                                                             const bool inferenceOnly) const = 0;

    virtual void compile(std::shared_ptr<ThorImplementation::Layer> physicalLayer) { physicalLayer->compile(); }

    // initialize() is called for a layer after it has been stamped, connected and then compiled.
    virtual std::vector<Event> initialize(std::shared_ptr<ThorImplementation::Layer> physicalLayer) {
        if (physicalLayer == nullptr)
            return {};
        physicalLayer->initialize();
        return {};
    }

    virtual void addToNetwork(Network *network);

    // virtual void addTemplateLayerToNetwork(Network* network);

    static void connectTwoLayers(std::shared_ptr<ThorImplementation::Layer> drivingLayer,
                                 std::shared_ptr<ThorImplementation::Layer> loadingLayer,
                                 const std::shared_ptr<Thor::Layer> drivingApiLayer = nullptr,
                                 const std::shared_ptr<Thor::Layer> loadingApiLayer = nullptr,
                                 const Thor::Tensor connectingApiTensor = Thor::Tensor());

    bool initialized;

    uint64_t id;

    // A seed for one of the layer's random streams (a dropout): drawn from the seed Network gives the layer just before
    // stamp() (the network's placement seed, the layer's position in the network and the stamp; see
    // Network::setSeed), or from the process's entropy for a layer stamped without a network. A seed the layer was
    // given explicitly takes precedence over this; the result is non-negative.
    [[nodiscard]] int64_t stampRandomSeed(std::string_view stream) const {
        const uint64_t base = stampRandomSeed_.has_value() ? stampRandomSeed_.value() : ThorImplementation::entropySeed();
        return static_cast<int64_t>(ThorImplementation::deriveSeed(base, ThorImplementation::stableNameHash(stream)) &
                                    static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
    }
    std::optional<uint64_t> stampRandomSeed_;

    // Folding at inference (foldsNextLayerAtInference). Set by Network around stamp(), as stampRandomSeed_ is, in an
    // inference-only stamp of such a pair: on the layer that takes the other, the layer it takes; on the layer taken,
    // the layer that takes it. nullptr otherwise.
    std::shared_ptr<Layer> stampFoldPartner_;

    static std::string to_snake_case(const std::string &input) {
        std::string out;
        out.reserve(input.size() * 2);

        for (size_t i = 0; i < input.size(); ++i) {
            char c = input[i];
            if (std::isupper(c)) {
                if (i > 0)
                    out.push_back('_');
                out.push_back(std::tolower(c));
            } else {
                out.push_back(c);
            }
        }
        return out;
    }

   private:
    static std::atomic<int64_t> nextId;

    friend class Network;
};

inline bool operator==(const std::string &lhs, const Layer::Factory &rhs) { return lhs == rhs.value(); }

inline bool operator!=(const std::string &lhs, const Layer::Factory &rhs) { return !(lhs == rhs); }

}  // namespace Thor

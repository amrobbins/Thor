#pragma once
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Api/Layers/MultiConnectionLayer.h"
#include "DeepLearning/Api/Optimizers/Optimizer.h"
#include "DeepLearning/Api/Parameter/ParameterSpecification.h"
#include "DeepLearning/Api/Parameter/Parameterizable.h"
#include "DeepLearning/Implementation/Layers/TrainableLayer.h"

#include <nlohmann/json.hpp>

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace Thor {

class TrainableLayer : public MultiConnectionLayer, public Parameterizable {
   public:
    using Layer::initialize;  // So that compiler doesn't complain about override below.

    TrainableLayer(std::vector<std::shared_ptr<ParameterSpecification>> parameters = {});

    ~TrainableLayer() override = default;

    // Gives each trainable parameter that has no optimizer of its own this one. A layer can adapt the network default to
    // its parameters (Embedding gives its table a fallback-only copy of a default Muon).
    virtual void attachDefaultOptimizer(std::shared_ptr<Optimizer> optimizer);
    std::shared_ptr<Optimizer> getOptimizer() const;
    void removeOptimizer();

    nlohmann::json architectureJson() const override = 0;
    // Trainable layers cannot use serialize(thor_file::TarWriter &archiveWriter, Stream stream), they use the custom signature below.
    nlohmann::json serialize(thor_file::TarWriter &archiveWriter, Stream stream) const override final { THOR_UNREACHABLE(); }
    nlohmann::json serialize(thor_file::TarWriter &archiveWriter,
                             Stream stream,
                             bool saveOptimizerState,
                             ThorImplementation::StampedNetwork &stampedNetwork) const override;
    static void deserialize(std::shared_ptr<thor_file::TarReader> &archiveReader, const nlohmann::json &j, Network *network);
    using Deserializer = std::function<void(std::shared_ptr<thor_file::TarReader> &archiveReader, const nlohmann::json &, Network *)>;
    static std::unordered_map<std::string, Deserializer> &get_registry();
    static void register_layer(std::string name, Deserializer fn);

    std::vector<Event> initialize(std::shared_ptr<ThorImplementation::TrainableLayer> layer,
                                  bool isFirstStamp,
                                  std::shared_ptr<ThorImplementation::TrainableLayer> sisterLayer,
                                  std::optional<Event> sisterLayerLoadedEvent);

    virtual uint64_t getParameterBytes() const;

    // mem requirements are the weights
    uint64_t getFirstInstanceMemRequirementInBytes(uint32_t batchSize, ThorImplementation::TensorPlacement tensorPlacement) const override {
        // Workspace is not included: it depends on the kernels selected at stamp time, after this estimate.
        return getOutputTensorBytes(batchSize) + getParameterBytes();
    }

    uint64_t getNonFirstInstanceMemRequirementInBytes(uint32_t batchSize,
                                                      ThorImplementation::TensorPlacement tensorPlacement) const override {
        (void)tensorPlacement;
        return getOutputTensorBytes(batchSize);
    }
    bool hasOptimizer() const;
    void freezeTraining();
    void unfreezeTraining();
    bool isTrainingFrozen() const;

    virtual bool inferenceBatchPaddingSupported() { return true; }

   protected:
    void compile(std::shared_ptr<ThorImplementation::Layer> physicalLayer) override;

    void serializeParameters(nlohmann::json &j,
                             thor_file::TarWriter &archiveWriter,
                             Stream stream,
                             bool saveOptimizerState,
                             ThorImplementation::StampedNetwork &stampedNetwork) const;

    void deserializeParameters(const nlohmann::json &j, std::shared_ptr<thor_file::TarReader> &archiveReader);

    std::shared_ptr<thor_file::TarReader> archiveReader;
};

}  // namespace Thor

#pragma once
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Api/Layers/Layer.h"
#include "DeepLearning/Api/Tensor/RaggedTensor.h"
#include "DeepLearning/Api/Layers/Learning/LayerEpilogue.h"
#include "DeepLearning/Api/Network/Network.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/RaggedExpression.h"

#include <atomic>
#include <memory>
#include <utility>
#include <optional>
#include <set>
#include <string>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace Thor {

class Activation : public Layer {
   public:
    class Builder;

    Activation() {}
    ~Activation() override {}

    // Layer::addToNetwork is used during deserialization when an activation is an actual attached layer - or when the activation
    // is used as a standalone layer.
    // Activation::addToNetwork is used when an attached layer is added to the network as templated by that particular activation.
    using Layer::addToNetwork;
    // Activation template version.
    virtual Tensor addToNetwork(Tensor inputTensor, Network* network);
    virtual RaggedTensor addToNetwork(RaggedTensor inputTensor, Network* network);
    virtual Tensor addToNetwork(Tensor inputTensor,
                                Network* network,
                                std::optional<ThorImplementation::Expression> epilogue,
                                std::vector<std::pair<std::string, Tensor>> epilogueInputBindings = {});
    virtual RaggedTensor addToNetwork(RaggedTensor inputTensor,
                                      Network* network,
                                      std::optional<ThorImplementation::Expression> epilogue,
                                      std::vector<std::pair<std::string, Tensor>> epilogueInputBindings = {});

    // Returns an expression equivalent to applying this activation to the input expression.
    // This is used by expression-backed learning layers to fuse the activation into the layer equation.
    virtual ThorImplementation::Expression toExpression(const ThorImplementation::Expression& input) const = 0;
    // Ragged standalone activations keep their row partition structural while the
    // value expression remains available to the normal Expression optimizer. The
    // default implementation is shape-preserving; shape-changing activation
    // families such as GLU override this hook.
    virtual ThorImplementation::RaggedExpression toRaggedExpression(
        const ThorImplementation::RaggedExpression& input) const;
    // Ordinary pointwise activations and GLU variants support standalone ragged
    // values through the Expression hooks above. Reduction-style activations can
    // override this when their ragged semantics differ.
    virtual bool supportsRaggedStandalone() const { return true; }

    // Standalone ragged support is intentionally distinct from eligibility for
    // inlining an activation inside a ragged learning-layer expression. Some
    // activations (notably ordinary Softmax) require their own exact-prefix
    // fixed-function execution boundary and therefore cannot be fused into a
    // Ragged Convolution1d expression even though they are valid standalone
    // RaggedTensor activations.
    virtual bool supportsRaggedLearningLayerFusion() const { return supportsLearningLayerFusion() && supportsRaggedStandalone(); }

    // Whether a learning layer (FullyConnected, Convolution1d/2d/3d) can take this activation as its own, applied in the
    // layer's equation to the layer's output. Those layers size their output before the activation, so an activation
    // that changes its input's shape (the gated linear units halve the last axis) cannot be one: it is added as its own
    // layer after the learning layer.
    virtual bool supportsLearningLayerFusion() const { return true; }

    // Throws std::invalid_argument when `layerType` cannot take `activation` as its own (supportsLearningLayerFusion);
    // a null activation passes. The learning layers call it when they are built and when they are deserialized.
    static void requireLearningLayerFusion(const std::shared_ptr<Activation>& activation, const std::string& layerType) {
        if (activation == nullptr || activation->supportsLearningLayerFusion())
            return;
        throw std::invalid_argument(layerType + " cannot take the " + activation->getLayerType() +
                                    " activation as its own: it changes the shape of the layer's output (a gated linear "
                                    "unit halves the last axis). Build the layer without an activation and add the " +
                                    activation->getLayerType() + " as its own layer after it.");
    }

    std::string getLayerType() const override = 0;

    static const char* epilogueInputName() { return "__activation_epilogue_input"; }
    static const char* epilogueOutputName() { return "__activation_epilogue_output"; }

    [[nodiscard]] static ThorImplementation::Expression epilogueInput(
        std::optional<ThorImplementation::DataType> computeDType = std::nullopt,
        std::optional<ThorImplementation::DataType> outputDType = std::nullopt) {
        return LayerEpilogue::input(epilogueInputName(), computeDType, outputDType);
    }

    [[nodiscard]] static ThorImplementation::Expression epilogueAuxInput(
        const std::string& inputName,
        std::optional<ThorImplementation::DataType> computeDType = std::nullopt,
        std::optional<ThorImplementation::DataType> outputDType = std::nullopt) {
        validateEpilogueAuxInputName(inputName);
        return LayerEpilogue::input(inputName, computeDType, outputDType);
    }

    [[nodiscard]] static ThorImplementation::ExpressionDefinition makeEpilogueDefinition(
        const ThorImplementation::Expression& expression,
        const std::vector<std::string>& auxiliaryInputNames = {}) {
        return LayerEpilogue::makeDefinition(expression, epilogueInputName(), auxiliaryInputNames, epilogueOutputName(), "Activation");
    }

    static void validateEpilogueExpression(const ThorImplementation::Expression& expression,
                                           const std::vector<std::string>& auxiliaryInputNames = {}) {
        LayerEpilogue::validateExpression(expression, epilogueInputName(), auxiliaryInputNames, epilogueOutputName(), "Activation");
    }

    [[nodiscard]] static ThorImplementation::Expression epilogueExpressionFromDefinition(
        const ThorImplementation::ExpressionDefinition& definition,
        const std::vector<std::string>& auxiliaryInputNames = {}) {
        return LayerEpilogue::expressionFromDefinition(definition,
                                                       epilogueInputName(),
                                                       auxiliaryInputNames,
                                                       epilogueOutputName(),
                                                       "Activation");
    }

    [[nodiscard]] static ThorImplementation::Expression applyEpilogue(const ThorImplementation::Expression& input,
                                                                      const ThorImplementation::Expression& epilogue) {
        return LayerEpilogue::apply(input, epilogue, epilogueInputName());
    }

    static void validateEpilogueAuxInputName(const std::string& inputName);

    std::vector<Tensor> getFeatureInputs() const;
    [[nodiscard]] bool getUseRagged() const { return raggedFeatureInput.has_value(); }
    [[nodiscard]] std::optional<RaggedTensor> getRaggedFeatureInput() const { return raggedFeatureInput; }
    [[nodiscard]] std::optional<RaggedTensor> getRaggedFeatureOutput() const { return raggedFeatureOutput; }
    std::vector<Tensor> getFeatureOutputs() const;
    std::vector<Tensor> getAllOutputTensors() const override;
    std::vector<Tensor> getOutputsFromInput(Tensor inputTensor) override;
    bool mustConnectAllInputsToDriveOutput() const override { return raggedFeatureInput.has_value() || !epilogueInputBindings.empty(); }
    void informThatInputConnectionMade(Tensor inputTensor) override;
    void resetGraphTraversalState() override;
    int getConnectionType(Tensor connectingTensor) const override;
    [[nodiscard]] ThorImplementation::RaggedPartitionRequirement
    getRaggedPartitionRequirementForInput(const Tensor& inputTensor) const override {
        if (raggedFeatureInput.has_value() && inputTensor == raggedFeatureInput->getRowPartitionToken())
            return ThorImplementation::RaggedPartitionRequirement::DEVICE_ACTIVE_COUNT;
        return Layer::getRaggedPartitionRequirementForInput(inputTensor);
    }

    nlohmann::json architectureJson() const override;
    nlohmann::json serialize(thor_file::TarWriter& archiveWriter, Stream stream) const override { return architectureJson(); }

    // A standalone activation layer: the concrete activation from deserializeTemplate(), then its graph tensors.
    static void deserialize(const nlohmann::json& j, Network* network);
    // The concrete activation and its parameters, without graph tensors (also the form other layers embed).
    static std::shared_ptr<Activation> deserializeTemplate(const nlohmann::json& j);

   protected:
    std::shared_ptr<ThorImplementation::Layer> stampExpressionBackedActivation(
        ThorImplementation::TensorPlacement placement,
        Thor::Tensor connectingApiTensor,
        bool inferenceOnly,
        std::shared_ptr<ThorImplementation::Layer> drivingLayer = nullptr) const;

    // The input dtype check a concrete activation's builder makes, repeated when a standalone layer is loaded.
    virtual void validateStandaloneInputDataType(DataType dataType) const { (void)dataType; }

    uint64_t getExpressionBackedActivationMemRequirementInBytes(uint32_t batchSize) const;
    virtual Tensor standaloneOutputTensorForInput(const Tensor& inputTensor) const;

    // Adds this activation, applied as a template, to the network as a layer with an id of its own.
    void addTemplateApplicationToNetwork(Network* network);
    void initializeStandaloneActivation(Tensor inputTensor,
                                        std::optional<ThorImplementation::Expression> epilogue = std::nullopt,
                                        std::vector<std::pair<std::string, Tensor>> epilogueInputBindings = {});
    void initializeStandaloneActivation(RaggedTensor inputTensor,
                                        std::optional<ThorImplementation::Expression> epilogue = std::nullopt,
                                        std::vector<std::pair<std::string, Tensor>> epilogueInputBindings = {});
    void deserializeStandaloneFields(const nlohmann::json& j, Network* network);

    std::optional<RaggedTensor> raggedFeatureInput;
    std::optional<RaggedTensor> raggedFeatureOutput;
    std::optional<ThorImplementation::Expression> epilogue;
    std::vector<std::pair<std::string, Tensor>> epilogueInputBindings;
    mutable std::optional<ThorImplementation::ExpressionDefinition> serializableEpilogue;
    std::set<uint32_t> connectedInputPortIndices;
    bool emittedFeatureOutputAfterAllInputsConnected = false;
    mutable std::unordered_map<uint64_t, uint32_t> nextInputConnectionCursorByTensorOriginalId;

   private:
    using Layer::serialize;
};

class Activation::Builder {
   public:
    virtual ~Builder() {}
    virtual Activation::Builder& network(Network& _network) {
        THOR_THROW_IF_FALSE(!this->_network.has_value());
        this->_network = &_network;
        return *this;
    }
    virtual Activation::Builder& featureInput(Tensor _featureInput) {
        THOR_THROW_IF_FALSE(!this->_featureInput.has_value());
        THOR_THROW_IF_FALSE(!this->_raggedFeatureInput.has_value());
        THOR_THROW_IF_FALSE(!_featureInput.getDimensions().empty());
        this->_featureInput = _featureInput;
        return *this;
    }
    virtual Activation::Builder& featureInput(RaggedTensor _featureInput) {
        THOR_THROW_IF_FALSE(!this->_featureInput.has_value());
        THOR_THROW_IF_FALSE(!this->_raggedFeatureInput.has_value());
        THOR_THROW_IF_FALSE(_featureInput.isInitialized());
        this->_raggedFeatureInput = _featureInput;
        this->_featureInput = _featureInput.getValues();
        return *this;
    }

    virtual Activation::Builder& epilogue(const ThorImplementation::Expression& expression) {
        THOR_THROW_IF_FALSE(!this->_epilogue.has_value());
        Activation::validateEpilogueExpression(expression, epilogueAuxInputNames());
        this->_epilogue = expression;
        return *this;
    }

    virtual Activation::Builder& epilogueInput(const std::string& inputName, Tensor tensor) {
        Activation::validateEpilogueAuxInputName(inputName);
        for (const auto& [existingName, existingTensor] : _epilogueInputBindings) {
            (void)existingTensor;
            if (existingName == inputName) {
                throw std::invalid_argument("Activation epilogue input name is duplicated: " + inputName + ".");
            }
        }
        _epilogueInputBindings.emplace_back(inputName, tensor);
        if (_epilogue.has_value()) {
            Activation::validateEpilogueExpression(_epilogue.value(), epilogueAuxInputNames());
        }
        return *this;
    }

    virtual std::shared_ptr<Activation> build() = 0;

   protected:
    std::vector<std::string> epilogueAuxInputNames() const {
        std::vector<std::string> names;
        names.reserve(_epilogueInputBindings.size());
        for (const auto& [name, tensor] : _epilogueInputBindings) {
            (void)tensor;
            names.push_back(name);
        }
        return names;
    }

    void applyStandaloneConfiguration(Activation& activation) const {
        THOR_THROW_IF_FALSE(_featureInput.has_value());
        if (_raggedFeatureInput.has_value()) {
            activation.initializeStandaloneActivation(_raggedFeatureInput.value(), _epilogue, _epilogueInputBindings);
        } else {
            activation.initializeStandaloneActivation(_featureInput.value(), _epilogue, _epilogueInputBindings);
        }
    }

    std::optional<Network*> _network;
    std::optional<Tensor> _featureInput;
    std::optional<RaggedTensor> _raggedFeatureInput;
    std::optional<ThorImplementation::Expression> _epilogue;
    std::vector<std::pair<std::string, Tensor>> _epilogueInputBindings;
};

}  // namespace Thor

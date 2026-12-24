#pragma once
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Api/BatchValidity.h"

#include "DeepLearning/Api/Layers/Learning/RaggedBuildPlan.h"
#include "DeepLearning/Api/Layers/Learning/TrainableLayer.h"
#include "DeepLearning/Api/Parameter/BoundParameter.h"
#include "DeepLearning/Api/Parameter/ParameterSpecification.h"
#include "DeepLearning/Api/Tensor/RaggedTensor.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "Utilities/Expression/DynamicExpression.h"

#include <algorithm>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace Thor {
class CustomLayer : public TrainableLayer {
   public:
    using TensorMap = std::unordered_map<std::string, Tensor>;
    using RaggedTensorMap = std::unordered_map<std::string, RaggedTensor>;
    // A ragged expression's inputs: ragged and dense, by name.
    using MixedTensorMap = std::unordered_map<std::string, std::variant<Tensor, RaggedTensor>>;

    class Builder;

    ~CustomLayer() override = default;

    CustomLayer(ThorImplementation::DynamicExpression expr,
                const std::vector<TensorMap>& inputInterfaces,
                std::vector<std::shared_ptr<ParameterSpecification>> parameters = {},
                bool usesBatchValidity = false,
                bool requiresFullBatch = false);

    CustomLayer(ThorImplementation::DynamicExpression expr,
                std::vector<std::string> inputNames,
                std::vector<std::string> outputNames,
                const std::vector<TensorMap>& inputInterfaces,
                const std::vector<TensorMap>& outputInterfaces,
                std::vector<std::shared_ptr<ParameterSpecification>> parameters = {},
                bool usesBatchValidity = false,
                bool requiresFullBatch = false);

    // Ragged expression. `build` sees each ragged input as a RaggedExpression (inputs on one row partition share it;
    // inputs may sit on different partitions) and each dense input or parameter as an Expression, and returns named
    // outputs: a RaggedExpression output carries the row partition of the inputs it is on, an Expression output is
    // dense [B, ...]. The build is probed at construction (RaggedBuildPlan) and what it built is what is saved; one
    // MixedTensorMap per application.
    CustomLayer(RaggedBuildFn build,
                const std::vector<MixedTensorMap>& inputInterfaces,
                std::vector<std::shared_ptr<ParameterSpecification>> parameters = {});

    const std::vector<std::string>& getInputNames() const { return inputNames; }
    const std::vector<std::string>& getOutputNames() const { return outputNames; }
    TensorMap getInputInterface(uint32_t interfaceIndex = 0) const;
    TensorMap getOutputInterface(const TensorMap& inputInterface) const;
    TensorMap getOutputInterfaceByIndex(uint32_t interfaceIndex = 0) const;
    Tensor getOutput(const std::string& outputName, uint32_t interfaceIndex = 0) const;
    // The ragged-expression form (constructed from a RaggedBuildFn).
    [[nodiscard]] bool getUseRagged() const { return raggedBuildPlan.has_value(); }
    MixedTensorMap getRaggedExpressionInputInterface(uint32_t interfaceIndex = 0) const;
    // The application whose inputs are exactly `inputInterface`, if any.
    [[nodiscard]] std::optional<uint32_t> getRaggedExpressionApplication(const MixedTensorMap& inputInterface) const;
    // An application's ragged outputs (its dense outputs are getOutput's).
    RaggedTensorMap getRaggedOutputInterfaceByIndex(uint32_t interfaceIndex = 0) const;
    RaggedTensor getRaggedOutput(const std::string& outputName, uint32_t interfaceIndex = 0) const;
    const ThorImplementation::DynamicExpression& getExpression() const { return expr; }
    bool usesBatchValidity() const { return batchValidityMaskEnabled; }
    bool requiresFullBatch() const { return fullBatchRequired; }
    uint64_t getParameterizableId() const override { return getId(); }

    nlohmann::json serialize(thor_file::TarWriter& archiveWriter,
                             Stream stream,
                             bool saveOptimizerState,
                             ThorImplementation::StampedNetwork& stampedNetwork) const override;
    nlohmann::json architectureJson() const override;
    static void deserialize(std::shared_ptr<thor_file::TarReader>& archiveReader, const nlohmann::json& j, Network* network);

    // Graph bookkeeping
    std::shared_ptr<Layer> clone() const override { return std::make_shared<CustomLayer>(*this); }
    int getConnectionType(Tensor connectingTensor) const override;
    [[nodiscard]] ThorImplementation::RaggedPartitionRequirement
    getRaggedPartitionRequirementForInput(const Tensor& inputTensor) const override;
    std::vector<Tensor> getOutputsFromInput(Tensor inputTensor) override;
    bool mustConnectAllInputsToDriveOutput() const override { return true; }
    void informThatInputConnectionMade(Tensor inputTensor) override;
    void resetGraphTraversalState() override;
    std::string getLayerType() const override { return "CustomLayer"; }
    [[nodiscard]] std::optional<std::string> getInputPortName(const Tensor& inputTensor) const override;
    [[nodiscard]] std::optional<std::string> getOutputPortName(const Tensor& outputTensor) const override;

    [[nodiscard]] bool outputTensorDimensionsIncludeBatch(const Tensor& outputTensor) const override;

   protected:
    enum class SerializationContract {
        REQUIRE_EXPRESSION_DEFINITION,
        LAYER_PROVIDES_OWN_ARCHITECTURE,
    };

    CustomLayer(ThorImplementation::DynamicExpression expr,
                std::vector<std::string> inputNames,
                std::vector<std::string> outputNames,
                const std::vector<TensorMap>& inputInterfaces,
                const std::vector<TensorMap>& outputInterfaces,
                std::vector<std::shared_ptr<ParameterSpecification>> parameters,
                SerializationContract serializationContract,
                bool usesBatchValidity = false,
                bool requiresFullBatch = false,
                std::set<std::string> inputDimensionsIncludeBatch = {},
                std::set<std::string> outputDimensionsIncludeBatch = {},
                std::optional<uint32_t> fixedBatchCapacity = std::nullopt);

    std::shared_ptr<ThorImplementation::Layer> stamp(ThorImplementation::TensorPlacement placement,
                                                     std::shared_ptr<ThorImplementation::Layer> drivingLayer,
                                                     std::shared_ptr<Thor::Layer> drivingApiLayer,
                                                     Thor::Tensor connectingApiTensor,
                                                     const bool inferenceOnly) const override;

    // The API-level CustomLayer stamping path intentionally returns the generic
    // TrainableLayer base. Most CustomLayers still stamp to an implementation
    // CustomLayer, but specialized API layers (notably Attention) are allowed to
    // replace the generic executor with a native trainable physical layer without
    // changing their public API inheritance.
    virtual std::shared_ptr<ThorImplementation::TrainableLayer> createPhysicalLayer(
        ThorImplementation::DynamicExpression expression,
        std::vector<std::string> physicalInputNames,
        std::vector<std::string> physicalOutputNames,
        ThorImplementation::TensorPlacement placement,
        const std::vector<std::shared_ptr<ThorImplementation::PhysicalParameter>>& physicalParameters,
        bool inferenceOnly,
        int64_t stampedId,
        std::vector<ThorImplementation::CustomLayer::DeclaredOutputDescriptor> declaredOutputDescriptors,
        bool usesBatchValidity,
        bool requiresFullBatch,
        std::vector<bool> inputDimensionsIncludeBatch,
        std::optional<uint32_t> fixedBatchCapacity) const;

    void compile(std::shared_ptr<ThorImplementation::Layer> physicalLayer) override { physicalLayer->compile(); }

    std::vector<Event> initialize(std::shared_ptr<ThorImplementation::TrainableLayer> layer,
                                  bool isFirstStamp,
                                  std::shared_ptr<ThorImplementation::TrainableLayer> sisterLayer,
                                  std::optional<Event> sisterLayerLoadedEvent) {
        (void)isFirstStamp;
        (void)sisterLayer;
        (void)sisterLayerLoadedEvent;
        return TrainableLayer::initialize(layer);
    }

    uint64_t getFirstInstanceMemRequirementInBytes(uint32_t batchSize, ThorImplementation::TensorPlacement tensorPlacement) const override;

   private:
    // The ragged-expression form, from its plan: by the constructor (outputInterfaces empty: fresh output tensors)
    // and by deserialize (the saved ones).
    CustomLayer(RaggedBuildPlan plan,
                const std::vector<MixedTensorMap>& inputInterfaces,
                std::vector<std::shared_ptr<ParameterSpecification>> parameters,
                std::vector<TensorMap> outputInterfaces);
    static RaggedBuildPlan planRaggedExpression(const RaggedBuildFn& build,
                                                const std::vector<MixedTensorMap>& inputInterfaces,
                                                const std::vector<std::shared_ptr<ParameterSpecification>>& parameters);
    static std::vector<TensorMap> raggedExpressionPhysicalInterfaces(const RaggedBuildPlan& plan,
                                                                     const std::vector<MixedTensorMap>& inputInterfaces);
    static std::vector<TensorMap> raggedExpressionOutputInterfaces(const RaggedBuildPlan& plan,
                                                                   size_t applications,
                                                                   std::vector<TensorMap> outputInterfaces);
    static std::set<std::string> raggedExpressionPackedInputNames(const RaggedBuildPlan& plan);
    static std::set<std::string> raggedExpressionPackedOutputNames(const RaggedBuildPlan& plan);
    static std::vector<std::string> parameterNames(const std::vector<std::shared_ptr<ParameterSpecification>>& parameters);
    // What the expression reads of other layers: its inputs but for the layer's own parameters and the batch validity mask.
    static std::vector<std::string> featureInputNames(const ThorImplementation::DynamicExpression& expression,
                                                      const std::vector<std::shared_ptr<ParameterSpecification>>& parameters,
                                                      bool usesBatchValidity);
    // The physical layer's view: ragged outputs packed on their partition's offsets port; every ragged input a
    // packed-rows port.
    void declareRaggedExpressionGeometry(std::vector<ThorImplementation::CustomLayer::DeclaredOutputDescriptor>& declared) const;
    void declareRaggedExpressionPackedInputs(ThorImplementation::CustomLayer& physical) const;
    [[nodiscard]] bool isRaggedExpressionPartitionToken(const Tensor& tensor) const;
    [[nodiscard]] nlohmann::json raggedExpressionArchitectureJson() const;
    static void deserializeRaggedExpression(std::shared_ptr<thor_file::TarReader>& archiveReader,
                                            const nlohmann::json& j,
                                            Network* network);

    struct InputBinding {
        uint32_t interfaceIndex;
        uint32_t inputPortIndex;
        std::string inputName;
    };

    void assignInputInterfaces(const std::vector<TensorMap>& inputInterfaces);
    void assignOutputInterfaces(const std::vector<TensorMap>& outputInterfaces);
    void validateInputInterfacesMatchExpression() const;
    void validateOutputInterfacesMatchExpression() const;
    void validateParameterNames() const;
    void validateExpressionCanBindFeatureAndParameterInputs() const;
    static void validateTensorInterface(const TensorMap& tensorInterface, const std::string& what);
    static void validateInterfaceNames(const TensorMap& tensorInterface,
                                       const std::vector<std::string>& expectedNames,
                                       const std::string& what);
    static std::string joinNames(const std::set<std::string>& names);
    static bool interfaceMatches(const TensorMap& subset, const TensorMap& superset);
    struct SerializationProbe {
        ThorImplementation::DynamicExpressionBuild build;
        ThorImplementation::DynamicExpression::TensorMap sourceInputs;
        ThorImplementation::DynamicExpression::TensorMap sourceOutputs;
    };

    void materializeOutputInterfacesFromInputInterfaces();
    TensorMap inferOutputInterfaceFromInputInterface(const TensorMap& inputInterface);
    SerializationProbe buildExpressionForBatch(const TensorMap& inputInterface,
                                               uint64_t batchSize,
                                               const TensorMap* outputInterface) const;
    void analyzeSerializableExpression(const TensorMap& inputInterface) const;
    void analyzeSerializableExpression(const SerializationProbe& batchOne, const SerializationProbe& batchTwo) const;
    uint32_t encodeInputConnection(uint32_t interfaceIndex, uint32_t inputPortIndex) const;
    uint32_t encodeOutputConnection(uint32_t interfaceIndex, uint32_t outputPortIndex) const;

    ThorImplementation::DynamicExpression expr;
    bool batchValidityMaskEnabled = false;
    bool fullBatchRequired = false;
    mutable std::shared_ptr<const ThorImplementation::ExpressionDefinition> serializableExpressionDefinition;
    mutable std::string serializationRejectionReason;
    mutable bool serializationAnalysisPerformed = false;
    std::vector<std::string> inputNames;
    std::vector<std::string> outputNames;

    std::vector<TensorMap> inputInterfaces;
    std::vector<TensorMap> outputInterfaces;
    std::vector<RaggedTensorMap> raggedOutputInterfaces;  // ragged-expression form: its ragged outputs
    std::optional<RaggedBuildPlan> raggedBuildPlan;
    std::vector<MixedTensorMap> raggedExpressionInputInterfaces;

    // std::vector<std::shared_ptr<ParameterSpecification>> parameters;

    // Per-interface readiness is tracked by logical input port, not by tensor, because the same tensor may satisfy
    // several named inputs and/or participate in several input interfaces.
    std::vector<std::set<uint32_t>> connectedInputPortIndicesByInterface;
    std::vector<bool> emittedOutputInterface;

    std::unordered_map<uint64_t, std::vector<InputBinding>> inputBindingsByTensorOriginalId;

    std::set<std::string> inputDimensionsIncludeBatch;
    std::set<std::string> outputDimensionsIncludeBatch;
    std::optional<uint32_t> fixedBatchCapacity;

    // getConnectionType() is asked once per physical graph connection. If the same tensor drives multiple logical
    // bindings, repeated calls rotate through those bindings so each physical (interface, port) is connected exactly once.
    mutable std::unordered_map<uint64_t, uint32_t> nextInputBindingConnectionCursorByTensorOriginalId;
};

// expr, network, and at least one complete named input interface are required.
class CustomLayer::Builder {
   public:
    virtual ~Builder() = default;

    virtual CustomLayer build() {
        THOR_THROW_IF_FALSE(_network.has_value());
        if (_raggedExpression) {
            THOR_THROW_IF_FALSE(_expr == nullptr);
            THOR_THROW_IF_FALSE(!_raggedExpressionInputs.empty());
            THOR_THROW_IF_FALSE(_inputInterfaces.empty() && _outputInterfaces.empty());
            THOR_THROW_IF_FALSE(_inputNames.empty());
            THOR_THROW_IF_FALSE(!_usesBatchValidity && !_requiresFullBatch);
            CustomLayer customLayer(_raggedExpression, _raggedExpressionInputs, _parameters);
            // Checked before the layer joins the network, so a refused layer leaves no trace there.
            if (!_outputNames.empty() &&
                std::set<std::string>(_outputNames.begin(), _outputNames.end()) !=
                    std::set<std::string>(customLayer.getOutputNames().begin(), customLayer.getOutputNames().end()))
                throw std::invalid_argument("Ragged CustomLayer: outputNames must name the outputs the build returns.");
            if (_raggedExpressionCheck) _raggedExpressionCheck(customLayer);
            if (_layerOptimizer != nullptr)
                customLayer.attachDefaultOptimizer(_layerOptimizer);
            customLayer.addToNetwork(_network.value());
            return customLayer;
        }
        THOR_THROW_IF_FALSE(_raggedExpressionInputs.empty());
        THOR_THROW_IF_FALSE(_expr != nullptr);
        THOR_THROW_IF_FALSE(!_inputInterfaces.empty());
        if (_inputNames.empty())
            _inputNames = featureInputNames(*_expr, _parameters, _usesBatchValidity);
        if (_outputNames.empty())
            _outputNames = _expr->getExpectedOutputNames();
        THOR_THROW_IF_FALSE(!_inputNames.empty());
        THOR_THROW_IF_FALSE(!_outputNames.empty());

        THOR_THROW_IF_FALSE(!(_usesBatchValidity && _requiresFullBatch));
        CustomLayer customLayer(*_expr,
                                _inputNames,
                                _outputNames,
                                _inputInterfaces,
                                _outputInterfaces,
                                _parameters,
                                _usesBatchValidity,
                                _requiresFullBatch);

        if (_layerOptimizer != nullptr)
            customLayer.attachDefaultOptimizer(_layerOptimizer);

        customLayer.addToNetwork(_network.value());
        return customLayer;
    }

    virtual CustomLayer::Builder& network(Network& _network) {
        THOR_THROW_IF_FALSE(!this->_network.has_value());
        this->_network = &_network;
        return *this;
    }

    virtual CustomLayer::Builder& expression(ThorImplementation::DynamicExpression _expr) {
        THOR_THROW_IF_FALSE(this->_expr == nullptr);
        this->_expr = std::make_shared<ThorImplementation::DynamicExpression>(std::move(_expr));
        return *this;
    }

    // The ragged-expression form (CustomLayer(RaggedBuildFn, ...)): its build, and one call of
    // raggedExpressionInputs per application.
    virtual CustomLayer::Builder& raggedExpression(RaggedBuildFn build) {
        THOR_THROW_IF_FALSE(!this->_raggedExpression);
        THOR_THROW_IF_FALSE(build);
        this->_raggedExpression = std::move(build);
        return *this;
    }

    virtual CustomLayer::Builder& raggedExpressionInputs(const MixedTensorMap& inputs) {
        this->_raggedExpressionInputs.push_back(inputs);
        return *this;
    }

    // Runs on the built ragged-expression layer before it joins the network; throw to refuse it.
    virtual CustomLayer::Builder& raggedExpressionCheck(std::function<void(const CustomLayer&)> check) {
        this->_raggedExpressionCheck = std::move(check);
        return *this;
    }

    // The feature inputs, in the order of their ports. By default what the expression reads but for the layer's parameters.
    virtual CustomLayer::Builder& inputNames(std::vector<std::string> inputNames) {
        THOR_THROW_IF_FALSE(this->_inputNames.empty());
        this->_inputNames = std::move(inputNames);
        return *this;
    }

    virtual CustomLayer::Builder& outputNames(std::vector<std::string> outputNames) {
        THOR_THROW_IF_FALSE(this->_outputNames.empty());
        this->_outputNames = std::move(outputNames);
        return *this;
    }

    virtual CustomLayer::Builder& inputInterface(const TensorMap& inputInterface) {
        this->_inputInterfaces.push_back(inputInterface);
        return *this;
    }

    virtual CustomLayer::Builder& outputInterface(const TensorMap& outputInterface) {
        this->_outputInterfaces.push_back(outputInterface);
        return *this;
    }

    // Note: parameters are copied so that later mutations to the parameter that was passed in do not
    //       affect the parameter as it was passed to the builder.
    //       Once a parameter is bound to a layer, the user needs to interact with a BoundParameter instance instead.
    virtual CustomLayer::Builder& parameter(std::shared_ptr<ParameterSpecification> parameter) {
        THOR_THROW_IF_FALSE(parameter != nullptr);
        this->_parameters.push_back(std::make_shared<ParameterSpecification>(*parameter));
        return *this;
    }

    virtual CustomLayer::Builder& parameters(std::vector<std::shared_ptr<ParameterSpecification>> parameters) {
        THOR_THROW_IF_FALSE(this->_parameters.empty());
        this->_parameters.clear();
        this->_parameters.reserve(parameters.size());

        for (const auto& parameter : parameters) {
            if (parameter == nullptr) {
                throw std::runtime_error("CustomLayer::Builder received a null ParameterSpecification.");
            }

            this->_parameters.push_back(std::make_shared<ParameterSpecification>(*parameter));
        }

        return *this;
    }

    virtual CustomLayer::Builder& optimizer(std::shared_ptr<Optimizer> _layerOptimizer) {
        THOR_THROW_IF_FALSE(this->_layerOptimizer == nullptr);
        this->_layerOptimizer = std::move(_layerOptimizer);
        return *this;
    }

    /**
     * Declares that the expression consumes runtime batch-validity information. Thor currently exposes that information
     * through the reserved FP32 input Thor::BATCH_VALIDITY_MASK_NAME. The mask has shape [batch, 1, ...], contains a
     * contiguous prefix of ones followed by zeros, and broadcasts over each example's remaining dimensions.
     */
    virtual CustomLayer::Builder& usesBatchValidity() {
        THOR_THROW_IF_FALSE(!_usesBatchValidity);
        THOR_THROW_IF_FALSE(!_requiresFullBatch);
        _usesBatchValidity = true;
        return *this;
    }

    virtual CustomLayer::Builder& requiresFullBatch() {
        THOR_THROW_IF_FALSE(!_requiresFullBatch);
        THOR_THROW_IF_FALSE(!_usesBatchValidity);
        _requiresFullBatch = true;
        return *this;
    }

   private:
    std::optional<Network*> _network;
    std::shared_ptr<ThorImplementation::DynamicExpression> _expr;
    std::vector<std::string> _inputNames;
    std::vector<std::string> _outputNames;
    std::vector<TensorMap> _inputInterfaces;
    std::vector<TensorMap> _outputInterfaces;
    RaggedBuildFn _raggedExpression;
    std::vector<MixedTensorMap> _raggedExpressionInputs;
    std::function<void(const CustomLayer&)> _raggedExpressionCheck;
    std::vector<std::shared_ptr<ParameterSpecification>> _parameters;
    std::shared_ptr<Optimizer> _layerOptimizer;
    bool _usesBatchValidity = false;
    bool _requiresFullBatch = false;
};

}  // namespace Thor

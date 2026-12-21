#pragma once
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Api/Initializers/Initializer.h"
#include "DeepLearning/Api/Layers/Activations/Activation.h"
#include "DeepLearning/Api/Layers/Learning/LayerEpilogue.h"
#include "DeepLearning/Api/Parameter/ParameterConstraint.h"
#include "DeepLearning/Api/Layers/Learning/TrainableLayer.h"
#include "DeepLearning/Api/Layers/TrainingDropoutControllable.h"
#include "DeepLearning/Api/Tensor/RaggedTensor.h"
#include "DeepLearning/Implementation/Tensor/TensorDescriptor.h"
#include "DeepLearning/Implementation/Tensor/TensorPlacement.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/Expression.h"


#include <cstdint>
#include <algorithm>
#include <memory>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <optional>
#include <set>
#include <unordered_map>
#include <utility>

namespace Thor {

class FullyConnected : public TrainableLayer, public TrainingDropoutControllable {
   public:
    class Builder;

    explicit FullyConnected(const std::optional<ThorImplementation::Expression> epilogue,
                           std::vector<std::pair<std::string, Tensor>> epilogueInputBindings = {},
                           std::vector<std::pair<std::string, RaggedTensor>> raggedEpilogueInputBindings = {},
                           float outputDropoutProbability = 0.0f,
                           std::optional<int64_t> outputDropoutSeed = std::nullopt,
                           std::optional<Tensor> residualInput = std::nullopt,
                           std::optional<RaggedTensor> raggedResidualInput = std::nullopt)
        : epilogue(epilogue),
          epilogueInputBindings(std::move(epilogueInputBindings)),
          raggedEpilogueInputBindings(std::move(raggedEpilogueInputBindings)),
          outputDropoutProbability(outputDropoutProbability),
          outputDropoutSeed(outputDropoutSeed),
          residualInput(std::move(residualInput)),
          raggedResidualInput(std::move(raggedResidualInput)) {}

    ~FullyConnected() override = default;

    std::shared_ptr<Layer> clone() const override { return std::make_shared<FullyConnected>(*this); }

    nlohmann::json serialize(thor_file::TarWriter &archiveWriter,
                             Stream stream,
                             bool saveOptimizerState,
                             ThorImplementation::StampedNetwork &stampedNetwork) const override;

    static void deserialize(std::shared_ptr<thor_file::TarReader> &archiveReader, const nlohmann::json &j, Network *network);

    nlohmann::json architectureJson() const override;

    static const char *epilogueInputName() { return "__fully_connected_epilogue_input"; }
    static const char *epilogueOutputName() { return "__fully_connected_epilogue_output"; }

    [[nodiscard]] static ThorImplementation::Expression epilogueInput(
        std::optional<ThorImplementation::DataType> computeDType =
            std::nullopt,
        std::optional<ThorImplementation::DataType> outputDType =
            std::nullopt) {
        return LayerEpilogue::input(epilogueInputName(), computeDType, outputDType);
    }

    [[nodiscard]] static ThorImplementation::Expression epilogueAuxInput(
        const std::string &inputName,
        std::optional<ThorImplementation::DataType> computeDType = std::nullopt,
        std::optional<ThorImplementation::DataType> outputDType = std::nullopt) {
        validateEpilogueAuxInputName(inputName);
        return LayerEpilogue::input(inputName, computeDType, outputDType);
    }

    [[nodiscard]] static ThorImplementation::ExpressionDefinition makeEpilogueDefinition(
        const ThorImplementation::Expression &expression,
        const std::vector<std::string> &auxiliaryInputNames = {}) {
        return LayerEpilogue::makeDefinition(expression, epilogueInputName(), auxiliaryInputNames, epilogueOutputName(), "FullyConnected");
    }

    static void validateEpilogueExpression(const ThorImplementation::Expression &expression,
                                           const std::vector<std::string> &auxiliaryInputNames = {}) {
        LayerEpilogue::validateExpression(expression, epilogueInputName(), auxiliaryInputNames, epilogueOutputName(), "FullyConnected");
    }

    static void validateEpilogueDefinition(const ThorImplementation::ExpressionDefinition &definition,
                                           const std::vector<std::string> &auxiliaryInputNames = {}) {
        LayerEpilogue::validateDefinition(definition, epilogueInputName(), auxiliaryInputNames, epilogueOutputName(), "FullyConnected");
    }

    [[nodiscard]] static ThorImplementation::Expression epilogueExpressionFromDefinition(
        const ThorImplementation::ExpressionDefinition &definition,
        const std::vector<std::string> &auxiliaryInputNames = {}) {
        return LayerEpilogue::expressionFromDefinition(definition,
                                                       epilogueInputName(),
                                                       auxiliaryInputNames,
                                                       epilogueOutputName(),
                                                       "FullyConnected");
    }

    [[nodiscard]] static ThorImplementation::Expression applyEpilogue(const ThorImplementation::Expression &input,
                                                                      const ThorImplementation::Expression &epilogue) {
        return LayerEpilogue::apply(input, epilogue, epilogueInputName());
    }

    static void validateEpilogueAuxInputName(const std::string &inputName);

    int getConnectionType(Tensor connectingTensor) const override;
    [[nodiscard]] ThorImplementation::RaggedPartitionRequirement
    getRaggedPartitionRequirementForInput(const Tensor& inputTensor) const override {
        for (const RaggedTensor& ragged : raggedFeatureInputs) {
            if (inputTensor == ragged.getRowPartitionToken()) {
                // The packed GEMM always needs host extent for bucket selection.
                // Bias/activation/epilogue valuewise stages and the fused output-dropout
                // post-op consume only the managed [1] active-count source.
                // That scalar carrier also publishes authoritative host state.
                if (hasBias || activation != nullptr || epilogue.has_value() || outputDropoutProbability > 0.0f || getUseResidual())
                    return ThorImplementation::RaggedPartitionRequirement::HOST_EXTENT |
                           ThorImplementation::RaggedPartitionRequirement::DEVICE_ACTIVE_COUNT;
                return ThorImplementation::RaggedPartitionRequirement::HOST_EXTENT;
            }
        }
        return Layer::getRaggedPartitionRequirementForInput(inputTensor);
    }

    [[nodiscard]] ThorImplementation::RaggedPartitionRequirement
    getRaggedPartitionRequirementForPlacement(const Tensor& inputTensor, bool inferenceOnly) const override {
        for (const RaggedTensor& ragged : raggedFeatureInputs) {
            if (inputTensor != ragged.getRowPartitionToken()) continue;

            // Forward inference keeps the scalar/host-only representations.
            // During training, a biased FC's parameter-gradient graph performs a
            // row-segmented reduction for dBias so inactive packed capacity can
            // never contribute.  That backward-only operation genuinely consumes
            // full row boundaries.  Route this one structural port through the
            // managed [B+1] representation; forward valuewise stages can derive
            // activeValueCount as offsets[B] from that same carrier.
            if (!inferenceOnly && hasBias) {
                return ThorImplementation::RaggedPartitionRequirement::HOST_EXTENT |
                       ThorImplementation::RaggedPartitionRequirement::DEVICE_OFFSETS;
            }
            return getRaggedPartitionRequirementForInput(inputTensor);
        }
        return Layer::getRaggedPartitionRequirementForPlacement(inputTensor, inferenceOnly);
    }
    std::vector<Tensor> getFeatureInputs() const override;
    std::vector<Tensor> getOutputsFromInput(Tensor inputTensor) override;
    void informThatInputConnectionMade(Tensor inputTensor) override;
    void resetGraphTraversalState() override;
    bool mustConnectAllInputsToDriveOutput() const override {
        return !raggedFeatureInputs.empty() || !epilogueInputBindings.empty() || residualInput.has_value();
    }

    DataType getWeightsDataType() const { return weightsDataType; }
    DataType getComputeDataType() const { return computeDataType; }
    DataType getOutputDataType() const { return outputDataType; }
    bool getUseRagged() const { return !raggedFeatureInputs.empty(); }
    [[nodiscard]] bool outputTensorDimensionsIncludeBatch(const Tensor& outputTensor) const override {
        bool isFeatureOutput = false;
        for (const Tensor& output : featureOutputs) {
            if (output == outputTensor) {
                isFeatureOutput = true;
                break;
            }
        }
        THOR_THROW_IF_FALSE(isFeatureOutput);
        return !raggedFeatureOutputs.empty();
    }
    [[nodiscard]] uint64_t getOutputTensorBytes(uint32_t batchSize) const override {
        if (raggedFeatureInputs.empty())
            return TrainableLayer::getOutputTensorBytes(batchSize);
        if (batchSize == 0) throw std::overflow_error("FullyConnected placement batch must be positive.");
        uint64_t bytes = 0;
        for (const Tensor& output : featureOutputs) {
            const uint64_t n = output.getTotalSizeInBytes();
            if (n > std::numeric_limits<uint64_t>::max() / batchSize ||
                bytes > std::numeric_limits<uint64_t>::max() - n * batchSize)
                throw std::overflow_error("FullyConnected output memory overflows uint64_t.");
            bytes += n * batchSize;
        }
        return bytes;
    }
    float getOutputDropoutProbability() const { return outputDropoutProbability; }
    // The output dropout's seed if one was given; unset, it comes from the network's seed (Network::setSeed).
    std::optional<int64_t> getOutputDropoutSeed() const { return outputDropoutSeed; }
    std::optional<Tensor> getResidualInput() const { return residualInput; }
    std::optional<RaggedTensor> getRaggedResidualInput(uint32_t index = 0) const {
        if (index == 0) return raggedResidualInput;
        if (index - 1 >= additionalRaggedResidualInputs.size()) return std::nullopt;
        return additionalRaggedResidualInputs[index - 1];
    }
    bool getUseResidual() const { return residualInput.has_value(); }
    // Which of the layer's GEMMs run block-scaled FP8 (Builder::fp8BlockScaling); unset, none do.
    std::optional<ThorImplementation::Expression::Fp8MatmulRecipe> getFp8BlockScaling() const { return fp8BlockScaling; }
    std::optional<RaggedTensor> getRaggedFeatureInput(uint32_t index = 0) const {
        if (index >= raggedFeatureInputs.size()) return std::nullopt;
        return raggedFeatureInputs[index];
    }
    std::optional<RaggedTensor> getRaggedFeatureOutput(uint32_t index = 0) const {
        if (index >= raggedFeatureOutputs.size()) return std::nullopt;
        return raggedFeatureOutputs[index];
    }

   protected:
    std::shared_ptr<ThorImplementation::Layer> stamp(ThorImplementation::TensorPlacement placement,
                                                     std::shared_ptr<ThorImplementation::Layer> drivingLayer,
                                                     std::shared_ptr<Thor::Layer> drivingApiLayer,
                                                     Thor::Tensor connectingApiTensor,
                                                     const bool inferenceOnly) const override;


    std::string getLayerType() const override { return "FullyConnected"; }

   private:
    uint32_t numOutputFeatures;
    bool hasBias;
    bool preserveInputPrefixDimensions = false;
    std::shared_ptr<Activation> activation;
    DataType weightsDataType;
    DataType computeDataType;
    DataType outputDataType;
    std::vector<RaggedTensor> raggedFeatureInputs;
    std::vector<RaggedTensor> raggedFeatureOutputs;

    const std::optional<ThorImplementation::Expression> epilogue;
    std::vector<std::pair<std::string, Tensor>> epilogueInputBindings;
    std::vector<std::pair<std::string, RaggedTensor>> raggedEpilogueInputBindings;
    mutable std::optional<ThorImplementation::ExpressionDefinition> serializableEpilogue;
    float outputDropoutProbability = 0.0f;
    std::optional<int64_t> outputDropoutSeed;
    std::optional<ThorImplementation::Expression::Fp8MatmulRecipe> fp8BlockScaling;
    // The given seed, or the stamp's (Layer::stampRandomSeed).
    int64_t resolvedOutputDropoutSeed() const {
        return outputDropoutSeed.has_value() ? outputDropoutSeed.value() : stampRandomSeed("output_dropout");
    }
    std::optional<Tensor> residualInput;
    std::optional<RaggedTensor> raggedResidualInput;
    // Application 0's residual; each further application owns its own partition and residual values.
    std::vector<RaggedTensor> additionalRaggedResidualInputs;

    std::vector<std::string> epilogueAuxInputNames() const;
    std::vector<uint32_t> inputPortIndicesForTensor(Tensor tensor) const;

    std::set<uint32_t> connectedInputPortIndices;
    std::set<uint32_t> emittedRaggedOutputApplications;
    bool emittedFeatureOutputAfterAllInputsConnected = false;
    mutable std::unordered_map<uint64_t, uint32_t> nextInputConnectionCursorByTensorOriginalId;
    std::unordered_map<uint64_t, uint32_t> nextTraversalInputCursorByTensorOriginalId;

    static bool isFullyConnectedFloatingDataType(DataType dataType);
    static std::string dataTypeName(DataType dataType);
    static uint64_t checkedFeatureCount(const std::vector<uint64_t> &dimensions, const std::string &what);
    static uint64_t checkedInputFeatureCount(const std::vector<uint64_t> &dimensions, bool preservePrefixDimensions, const std::string &what);
    static std::vector<uint64_t> fullyConnectedOutputDimensions(const std::vector<uint64_t>& inputDimensions,
                                                                uint32_t numOutputFeatures,
                                                                bool preservePrefixDimensions);
    static void verifyFullyConnectedDataType(DataType dataType, const std::string &what);
    static DataType defaultFullyConnectedComputeDataType(DataType inputDataType, DataType weightsDataType, DataType outputDataType);
    static void verifyFullyConnectedComputeDataType(DataType dataType);

    friend class Network;
    friend class Builder;
};

// featureInput and numOutputFeatures are required, all other parameters are optional.
class FullyConnected::Builder {
   public:
    virtual ~Builder() = default;

    Builder() { _activationExplicitlyRemoved = false; }

    virtual FullyConnected build();

    virtual FullyConnected::Builder &network(Network &_network) {
        THOR_THROW_IF_FALSE(!this->_network.has_value());
        this->_network = &_network;
        return *this;
    }

    virtual FullyConnected::Builder &featureInput(Tensor _featureInput) {
        THOR_THROW_IF_FALSE(!_featureInput.getDimensions().empty());
        THOR_THROW_IF_FALSE(_raggedFeatureInputs.empty());
        this->_featureInputs.push_back(_featureInput);
        if (_featureInputs.size() > 1) {
            THOR_THROW_IF_FALSE(_featureInputs.back().getDataType() == _featureInputs.front().getDataType());
            THOR_THROW_IF_FALSE(_featureInputs.back().getDimensions() == _featureInputs.front().getDimensions());
        }
        return *this;
    }

    virtual FullyConnected::Builder &featureInput(RaggedTensor _featureInput) {
        THOR_THROW_IF_FALSE(_featureInput.isInitialized());
        THOR_THROW_IF_FALSE(_featureInputs.empty() || !_raggedFeatureInputs.empty());
        Tensor values = _featureInput.getValues();
        THOR_THROW_IF_FALSE(values.getDimensions().size() == 2);
        this->_raggedFeatureInputs.push_back(_featureInput);
        this->_featureInputs.push_back(values);
        if (_featureInputs.size() > 1) {
            THOR_THROW_IF_FALSE(_featureInputs.back().getDataType() == _featureInputs.front().getDataType());
            // Applications share learned [input_features, output_features] weights,
            // not an M or a physical B*M capacity. Each owns its own row partition.
            THOR_THROW_IF_FALSE(_featureInputs.back().getDimensions().back() ==
                                _featureInputs.front().getDimensions().back());
            THOR_THROW_IF_FALSE(_raggedFeatureInputs.back().getOffsetsDataType() ==
                                _raggedFeatureInputs.front().getOffsetsDataType());
        }
        return *this;
    }

    virtual FullyConnected::Builder &numOutputFeatures(uint32_t _numOutputFeatures) {
        THOR_THROW_IF_FALSE(!this->_numOutputFeatures.has_value());
        this->_numOutputFeatures = _numOutputFeatures;
        return *this;
    }

    virtual FullyConnected::Builder &hasBias(bool _hasBias) {
        THOR_THROW_IF_FALSE(!this->_hasBias.has_value());
        this->_hasBias = _hasBias;
        return *this;
    }

    virtual FullyConnected::Builder &preserveInputPrefixDimensions(bool _preserveInputPrefixDimensions) {
        THOR_THROW_IF_FALSE(!this->_preserveInputPrefixDimensions.has_value());
        this->_preserveInputPrefixDimensions = _preserveInputPrefixDimensions;
        return *this;
    }

    virtual FullyConnected::Builder &weightsInitializer(std::shared_ptr<Initializer> &_weightsInitializer) {
        THOR_THROW_IF_FALSE(this->_weightsInitializer == nullptr);
        this->_weightsInitializer = _weightsInitializer->clone();
        return *this;
    }

    virtual FullyConnected::Builder &weightsInitializer(std::shared_ptr<Initializer> &&_weightsInitializer) {
        THOR_THROW_IF_FALSE(this->_weightsInitializer == nullptr);
        this->_weightsInitializer = _weightsInitializer->clone();
        return *this;
    }

    virtual FullyConnected::Builder &biasInitializer(std::shared_ptr<Initializer> &_biasInitializer) {
        THOR_THROW_IF_FALSE(this->_biasInitializer == nullptr);
        this->_biasInitializer = _biasInitializer->clone();
        return *this;
    }

    virtual FullyConnected::Builder &biasInitializer(std::shared_ptr<Initializer> &&_biasInitializer) {
        THOR_THROW_IF_FALSE(this->_biasInitializer == nullptr);
        this->_biasInitializer = _biasInitializer->clone();
        return *this;
    }

    // Adds an activation layer after this FullyConnected layer
    virtual FullyConnected::Builder &activation(std::shared_ptr<Activation> &_activation) {
        THOR_THROW_IF_FALSE(this->_activation == nullptr);
        THOR_THROW_IF_FALSE(!_activationExplicitlyRemoved);
        this->_activation = _activation;
        return *this;
    }

    virtual FullyConnected::Builder &activation(std::shared_ptr<Activation> &&_activation) {
        THOR_THROW_IF_FALSE(this->_activation == nullptr);
        THOR_THROW_IF_FALSE(!_activationExplicitlyRemoved);
        this->_activation = _activation;
        return *this;
    }

    virtual FullyConnected::Builder &weightsDataType(DataType _weightsDataType) {
        THOR_THROW_IF_FALSE(!this->_weightsDataType.has_value());
        this->_weightsDataType = _weightsDataType;
        return *this;
    }

    virtual FullyConnected::Builder &computeDataType(DataType _computeDataType) {
        THOR_THROW_IF_FALSE(!this->_computeDataType.has_value());
        this->_computeDataType = _computeDataType;
        return *this;
    }

    virtual FullyConnected::Builder &outputDataType(DataType _outputDataType) {
        THOR_THROW_IF_FALSE(!this->_outputDataType.has_value());
        this->_outputDataType = _outputDataType;
        return *this;
    }

    virtual FullyConnected::Builder &noActivation() {
        THOR_THROW_IF_FALSE(!this->_activation);

        _activationExplicitlyRemoved = true;
        return *this;
    }

    virtual FullyConnected::Builder &epilogue(const ThorImplementation::Expression &expression) {
        THOR_THROW_IF_FALSE(!this->_epilogue.has_value());
        FullyConnected::validateEpilogueExpression(expression, epilogueAuxInputNames());
        _epilogue = expression;
        return *this;
    }

    virtual FullyConnected::Builder &epilogueInput(const std::string &inputName, Tensor tensor) {
        FullyConnected::validateEpilogueAuxInputName(inputName);
        THOR_THROW_IF_FALSE(tensor.isInitialized());
        for (const auto &[existingName, existingTensor] : _epilogueInputBindings) {
            (void)existingTensor;
            if (existingName == inputName) {
                throw std::invalid_argument("FullyConnected epilogue input name is duplicated: " + inputName + ".");
            }
        }
        _epilogueInputBindings.emplace_back(inputName, tensor);
        if (_epilogue.has_value()) {
            FullyConnected::validateEpilogueExpression(_epilogue.value(), epilogueAuxInputNames());
        }
        return *this;
    }

    // For multiple ragged applications bind each epilogue auxiliary once per
    // application, in application-major order, repeating the same symbolic
    // name sequence (e.g. aux0,aux1,aux0,aux1). The expressions and weights
    // are shared, while logical M and exact partition identities are not.
    virtual FullyConnected::Builder &epilogueInput(const std::string &inputName, RaggedTensor tensor) {
        FullyConnected::validateEpilogueAuxInputName(inputName);
        THOR_THROW_IF_FALSE(tensor.isInitialized());
        // The same symbolic input name may be bound again for a different
        // application. verifyConfig() checks the complete application-major grid.
        // Single-application duplicate names remain invalid.
        if (_raggedFeatureInputs.size() <= 1) {
            for (const auto &[existingName, existingTensor] : _epilogueInputBindings) {
                (void)existingTensor;
                if (existingName == inputName) {
                    throw std::invalid_argument("FullyConnected epilogue input name is duplicated: " + inputName + ".");
                }
            }
        }
        _raggedEpilogueInputBindings.emplace_back(inputName, tensor);
        _epilogueInputBindings.emplace_back(inputName, tensor.getValues());
        if (_epilogue.has_value()) {
            FullyConnected::validateEpilogueExpression(_epilogue.value(), epilogueAuxInputNames());
        }
        return *this;
    }

    // Dropout on the final FullyConnected output branch (after bias and activation).
    // With residualInput(), the exact semantic contract is residual + dropout(fc_output).
    virtual FullyConnected::Builder &outputDropoutProbability(float value) {
        THOR_THROW_IF_FALSE(!this->_outputDropoutProbability.has_value());
        this->_outputDropoutProbability = value;
        return *this;
    }

    // Optional deterministic seed for this layer's output dropout. If omitted, the seed comes from the network's seed
    // (Network::setSeed), the layer's position and the stamp: reproducible when the network is seeded.
    virtual FullyConnected::Builder &outputDropoutSeed(int64_t value) {
        THOR_THROW_IF_FALSE(!this->_outputDropoutSeed.has_value());
        this->_outputDropoutSeed = value;
        return *this;
    }

    // Block-scaled FP8 GEMMs (Blackwell's 32-element UE8M0 blocks; compute capability 10 or later): `recipe.forward`
    // for Y = X W, `recipe.lhs_gradient` for the input gradient dX = dY W^T, `recipe.rhs_gradient` for the weight gradient
    // dW = X^T dY. Each FP8 GEMM reads both operands quantized (E4M3) and computes in FP32; its output is the layer's
    // dtype. Where the layer computing X is an expression layer, it stores X's copies beside X and this layer reads them
    // (CustomLayer::shareFp8BlockCopiesBeforeCompile). In an inference-only placement W is quantized once, and again only
    // after its values change (CustomLayer::quantizeFp8WeightsOnceBeforeCompile). Input and weights FP32, BF16 or FP16;
    // not with ragged inputs.
    virtual FullyConnected::Builder &fp8BlockScaling(const ThorImplementation::Expression::Fp8MatmulRecipe &recipe) {
        THOR_THROW_IF_FALSE(!this->_fp8BlockScaling.has_value());
        this->_fp8BlockScaling = recipe;
        return *this;
    }

    virtual FullyConnected::Builder &residualInput(Tensor input) {
        THOR_THROW_IF_FALSE(!this->_residualInput.has_value());
        THOR_THROW_IF_FALSE(!this->_raggedResidualInput.has_value());
        this->_residualInput = input;
        return *this;
    }

    // For ragged multiple applications, call once per application, in the
    // same order as featureInput(). No placement B or packed capacity is saved.
    virtual FullyConnected::Builder &residualInput(RaggedTensor input) {
        THOR_THROW_IF_FALSE(input.isInitialized());
        if (!this->_residualInput.has_value()) {
            this->_raggedResidualInput = input;
            this->_residualInput = input.getValues();
        } else {
            THOR_THROW_IF_FALSE(this->_raggedResidualInput.has_value());
            this->_additionalRaggedResidualInputs.push_back(input);
        }
        return *this;
    }

    virtual FullyConnected::Builder &weightsOptimizer(std::shared_ptr<Optimizer> _weightsOptimizer) {
        THOR_THROW_IF_FALSE(this->_weightsOptimizer == nullptr);
        this->_weightsOptimizer = _weightsOptimizer;
        return *this;
    }

    virtual FullyConnected::Builder &biasesOptimizer(std::shared_ptr<Optimizer> _biasesOptimizer) {
        THOR_THROW_IF_FALSE(this->_biasesOptimizer == nullptr);
        this->_biasesOptimizer = _biasesOptimizer;
        return *this;
    }

    virtual FullyConnected::Builder &weightsConstraint(std::shared_ptr<ParameterConstraint> constraint) {
        if (constraint == nullptr) {
            throw std::invalid_argument("FullyConnected weightsConstraint cannot be null.");
        }
        _weightsConstraints.push_back(constraint->clone());
        return *this;
    }

    virtual FullyConnected::Builder &biasesConstraint(std::shared_ptr<ParameterConstraint> constraint) {
        if (constraint == nullptr) {
            throw std::invalid_argument("FullyConnected biasesConstraint cannot be null.");
        }
        _biasesConstraints.push_back(constraint->clone());
        return *this;
    }

    virtual FullyConnected::Builder &weightsConstraints(const std::vector<std::shared_ptr<ParameterConstraint>> &constraints) {
        for (const auto &constraint : constraints) {
            weightsConstraint(constraint);
        }
        return *this;
    }

    virtual FullyConnected::Builder &biasesConstraints(const std::vector<std::shared_ptr<ParameterConstraint>> &constraints) {
        for (const auto &constraint : constraints) {
            biasesConstraint(constraint);
        }
        return *this;
    }

   private:
    void verifyConfig() const;

    std::optional<Network *> _network;
    std::vector<Tensor> _featureInputs;
    std::vector<RaggedTensor> _raggedFeatureInputs;
    std::optional<uint32_t> _numOutputFeatures;
    std::optional<bool> _hasBias;
    std::optional<bool> _preserveInputPrefixDimensions;
    std::shared_ptr<Activation> _activation;
    std::optional<DataType> _weightsDataType;
    std::optional<DataType> _computeDataType;
    std::optional<DataType> _outputDataType;
    std::optional<float> _outputDropoutProbability;
    std::optional<int64_t> _outputDropoutSeed;
    std::optional<ThorImplementation::Expression::Fp8MatmulRecipe> _fp8BlockScaling;
    std::optional<Tensor> _residualInput;
    std::optional<RaggedTensor> _raggedResidualInput;
    std::vector<RaggedTensor> _additionalRaggedResidualInputs;

    std::shared_ptr<Initializer> _weightsInitializer;
    std::shared_ptr<Initializer> _biasInitializer;
    std::shared_ptr<Optimizer> _weightsOptimizer;
    std::shared_ptr<Optimizer> _biasesOptimizer;
    std::vector<std::shared_ptr<ParameterConstraint>> _weightsConstraints;
    std::vector<std::shared_ptr<ParameterConstraint>> _biasesConstraints;
    bool _activationExplicitlyRemoved;

    // The epilogue fuses an expression after the layer. Should adjacent layers' expressions ever be fused automatically,
    // it remains a convenience.
    std::optional<ThorImplementation::Expression> _epilogue;
    std::vector<std::pair<std::string, Tensor>> _epilogueInputBindings;
    std::vector<std::pair<std::string, RaggedTensor>> _raggedEpilogueInputBindings;

    std::vector<std::string> epilogueAuxInputNames() const {
        std::vector<std::string> names;
        names.reserve(_epilogueInputBindings.size());
        for (const auto &[name, tensor] : _epilogueInputBindings) {
            (void)tensor;
            if (std::find(names.begin(), names.end(), name) == names.end()) names.push_back(name);
        }
        return names;
    }
};

}  // namespace Thor

#pragma once
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Api/Initializers/Glorot.h"
#include "DeepLearning/Api/Initializers/Initializer.h"
#include "DeepLearning/Api/Initializers/UniformRandom.h"
#include "DeepLearning/Api/Layers/Activations/Activation.h"
#include "DeepLearning/Api/Layers/Activations/Swish.h"
#include "DeepLearning/Api/Layers/Learning/LayerEpilogue.h"
#include "DeepLearning/Api/Layers/Learning/TrainableLayer.h"
#include "DeepLearning/Api/Layers/Utility/TypeConverter.h"
#include "DeepLearning/Implementation/Layers/NeuralNetwork/Convolution3d.h"
#include "Utilities/Exceptions.h"
#include "Utilities/Expression/ConvolutionSpatial.h"
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ThorImplementation {
// What a layer the direct kernels cover runs on (Utilities/Expression/DirectConvNdStage.h).
enum class ConvNdLayerChoice;
}  // namespace ThorImplementation

namespace Thor {

enum class Convolution3dPaddingMode {
    VALID,
    SAME_UPPER,
    EXPLICIT,
};

class Convolution3d : public TrainableLayer {
   public:
    class Builder;

    Convolution3d() {}
    explicit Convolution3d(const std::optional<ThorImplementation::Expression> epilogue,
                           std::vector<std::pair<std::string, Tensor>> epilogueInputBindings = {})
        : epilogue(epilogue), epilogueInputBindings(std::move(epilogueInputBindings)) {}
    ~Convolution3d() override = default;

    std::shared_ptr<Layer> clone() const override { return std::make_shared<Convolution3d>(*this); }

    virtual uint32_t getFilterDepth() { return filterDepth; }
    virtual uint32_t getFilterHeight() { return filterHeight; }
    virtual uint32_t getFilterWidth() { return filterWidth; }
    virtual uint32_t getDepthStride() { return static_cast<uint32_t>(spatial.stride_d); }
    virtual uint32_t getVerticalStride() { return static_cast<uint32_t>(spatial.stride_h); }
    virtual uint32_t getHorizontalStride() { return static_cast<uint32_t>(spatial.stride_w); }
    virtual uint32_t getDepthDilation() { return static_cast<uint32_t>(spatial.dilation_d); }
    virtual uint32_t getVerticalDilation() { return static_cast<uint32_t>(spatial.dilation_h); }
    virtual uint32_t getHorizontalDilation() { return static_cast<uint32_t>(spatial.dilation_w); }
    virtual uint32_t getPaddingFront() { return static_cast<uint32_t>(spatial.pre_padding_d); }
    virtual uint32_t getPaddingBack() { return static_cast<uint32_t>(spatial.post_padding_d); }
    virtual uint32_t getPaddingTop() { return static_cast<uint32_t>(spatial.pre_padding_h); }
    virtual uint32_t getPaddingBottom() { return static_cast<uint32_t>(spatial.post_padding_h); }
    virtual uint32_t getPaddingLeft() { return static_cast<uint32_t>(spatial.pre_padding_w); }
    virtual uint32_t getPaddingRight() { return static_cast<uint32_t>(spatial.post_padding_w); }
    virtual Convolution3dPaddingMode getPaddingMode() const { return paddingMode; }
    virtual uint32_t getGroups() const { return groups; }
    DataType getComputeDataType() const { return computeDataType; }
    // Whether the layer runs on Thor's direct kernels (DIRECT_CONVND: one stage a direction, the bias and the activation
    // in the forward's launch) rather than cuDNN. In FP16, BF16 or FP32, with one feature input, an activation and an
    // epilogue that are pointwise in the convolution's value (no epilogue inputs): depthwise convolutions (groups ==
    // input channels == output channels) whose forward and every gradient the kernels hold
    // (ThorImplementation::directConvNdLayerCovers): filters of up to 1024 taps (8 x 8 x 8), at any stride and
    // dilation, with at most a dilated filter's reach of zeros before a row (not a filter whose taps at one position of
    // its first axis are more than a thread of the gradient kernel holds: about 65).
    bool usesDirectKernel() const;
    // Whether the layer runs each direction on whichever of the direct kernels and cuDNN is the faster when it is
    // placed, timed there (ThorImplementation::convNdLayerContest; which, is not known before): the other convolutions
    // the kernels cover, groups of up to 16 input channels and 16 output channels (fewer under a large filter), a dense
    // convolution of that few among them. A training layer is then the kernels' both ways, cuDNN's both ways, or
    // cuDNN's forward with the kernels' backward. Neither this nor usesDirectKernel: cuDNN, but for a training layer
    // whose input wants no gradient (a network's first), which only the network knows when it places the layer: the kernels
    // then cover any number of output channels, and the layer times them the same way.
    // THOR_DIRECT_CONVND_LAYERS=direct runs every layer the kernels cover on them, =cudnn sends every layer to cuDNN,
    // and =mixed runs every training layer the kernels cover on cuDNN's forward and their backward, for measuring
    // (ThorImplementation::convNdLayerKernels).
    bool contestsDirectKernel() const;

    // Whether a placement for inference only folds `next`, a batch normalization, into this convolution: as
    // Convolution2d::foldsNextLayerAtInference.
    [[nodiscard]] bool foldsNextLayerAtInference(const Layer &next) const override;

    std::string getLayerType() const override { return "Convolution3d"; }

    nlohmann::json serialize(thor_file::TarWriter& archiveWriter,
                             Stream stream,
                             bool saveOptimizerState,
                             ThorImplementation::StampedNetwork& stampedNetwork) const override;
    static void deserialize(std::shared_ptr<thor_file::TarReader>& archiveReader, const nlohmann::json& j, Network* network);
    nlohmann::json architectureJson() const override;

    static const char *epilogueInputName() { return "__convolution_3d_epilogue_input"; }
    static const char *epilogueOutputName() { return "__convolution_3d_epilogue_output"; }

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
        return LayerEpilogue::makeDefinition(expression, epilogueInputName(), auxiliaryInputNames, epilogueOutputName(), "Convolution3d");
    }

    static void validateEpilogueExpression(const ThorImplementation::Expression &expression,
                                           const std::vector<std::string> &auxiliaryInputNames = {}) {
        LayerEpilogue::validateExpression(expression, epilogueInputName(), auxiliaryInputNames, epilogueOutputName(), "Convolution3d");
    }

    static void validateEpilogueDefinition(const ThorImplementation::ExpressionDefinition &definition,
                                           const std::vector<std::string> &auxiliaryInputNames = {}) {
        LayerEpilogue::validateDefinition(definition, epilogueInputName(), auxiliaryInputNames, epilogueOutputName(), "Convolution3d");
    }

    [[nodiscard]] static ThorImplementation::Expression epilogueExpressionFromDefinition(
        const ThorImplementation::ExpressionDefinition &definition,
        const std::vector<std::string> &auxiliaryInputNames = {}) {
        return LayerEpilogue::expressionFromDefinition(definition,
                                                       epilogueInputName(),
                                                       auxiliaryInputNames,
                                                       epilogueOutputName(),
                                                       "Convolution3d");
    }

    [[nodiscard]] static ThorImplementation::Expression applyEpilogue(const ThorImplementation::Expression &input,
                                                                      const ThorImplementation::Expression &epilogue) {
        return LayerEpilogue::apply(input, epilogue, epilogueInputName());
    }

    static void validateEpilogueAuxInputName(const std::string &inputName);

    using MultiConnectionLayer::getFeatureOutput;
    int getConnectionType(Tensor connectingTensor) const override;
    std::vector<Tensor> getFeatureInputs() const override;
    Tensor getFeatureOutput(Tensor inputTensor) const override;
    std::vector<Tensor> getOutputsFromInput(Tensor inputTensor) override;
    void informThatInputConnectionMade(Tensor inputTensor) override;
    void resetGraphTraversalState() override;
    bool mustConnectAllInputsToDriveOutput() const override { return !epilogueInputBindings.empty(); }

   protected:
    virtual bool isMultiLayer() const { return useBatchNormalization || dropProportion > 0.0f; }
    virtual void buildSupportLayersAndAddToNetwork(Network* network);

    std::shared_ptr<ThorImplementation::Layer> stamp(ThorImplementation::TensorPlacement placement,
                                                     std::shared_ptr<ThorImplementation::Layer> drivingLayer,
                                                     std::shared_ptr<Thor::Layer> drivingApiLayer,
                                                     Thor::Tensor connectingApiTensor,
                                                     const bool inferenceOnly) const override;

    std::vector<Event> initialize(std::shared_ptr<ThorImplementation::TrainableLayer> layer,
                                  bool isFirstStamp,
                                  std::shared_ptr<ThorImplementation::TrainableLayer> sisterLayer,
                                  std::optional<Event> sisterLayerLoadedEvent) {
        return TrainableLayer::initialize(layer, isFirstStamp, sisterLayer, sisterLayerLoadedEvent);
    }

    std::vector<Tensor> standaloneLayerFeatureInputs;
    std::vector<Tensor> standaloneLayerFeatureOutputs;

   private:
    uint32_t numOutputChannels;
    uint32_t filterDepth;
    uint32_t filterHeight;
    uint32_t filterWidth;
    uint32_t groups = 1;
    ThorImplementation::ConvolutionSpatial3d spatial;
    Convolution3dPaddingMode paddingMode = Convolution3dPaddingMode::VALID;
    bool hasBias;
    DataType computeDataType = DataType::FP32;
    std::shared_ptr<Initializer> weightsInitializer;
    std::shared_ptr<Initializer> biasInitializer;
    std::shared_ptr<Activation> activation;
    std::shared_ptr<Optimizer> weightsOptimizer;
    std::shared_ptr<Optimizer> biasesOptimizer;

    float dropProportion = 0.0f;
    bool useBatchNormalization = false;
    std::optional<double> batchNormExponentialRunningAverageFactor;
    std::optional<double> batchNormEpsilon;

    const std::optional<ThorImplementation::Expression> epilogue;
    std::vector<std::pair<std::string, Tensor>> epilogueInputBindings;
    mutable std::optional<ThorImplementation::ExpressionDefinition> serializableEpilogue;

    std::vector<std::string> epilogueAuxInputNames() const;
    // The direct kernels' epilogue (the activation, then the epilogue) as an expression of the convolution's value "z"
    // (kDirectConv1dEpilogueInput); z alone when there is neither. std::nullopt when the layer stays on cuDNN. choice:
    // set to what the layer runs on (ThorImplementation::directConvNdLayerChoice): cuDNN, the kernels, the faster of
    // the two a direction when the layer is placed, or cuDNN's forward with the kernels' backward.
    std::optional<ThorImplementation::Expression> directKernelEpilogue(ThorImplementation::ConvNdLayerChoice* choice = nullptr) const;
    // The same for a layer of this configuration with `ofActivation` and, `withBias`, a bias: an inference stamp with a
    // batch normalization folded in (ConvolutionEnd.h).
    // inputGradient: whether the layer's input wants a gradient (ConvolutionDirectKernels).
    std::optional<ThorImplementation::Expression> directKernelEpilogue(ThorImplementation::ConvNdLayerChoice* choice,
                                                                       const std::shared_ptr<Activation>& ofActivation,
                                                                       bool withBias,
                                                                       bool inputGradient) const;
    std::vector<uint32_t> inputPortIndicesForTensor(Tensor tensor) const;

    std::set<uint32_t> connectedInputPortIndices;
    bool emittedFeatureOutputAfterAllInputsConnected = false;
    mutable std::unordered_map<uint64_t, uint32_t> nextInputConnectionCursorByTensorOriginalId;
};

class Convolution3d::Builder {
   public:
    virtual ~Builder() = default;

    Builder() { _activationExplicitlyRemoved = false; }

    virtual Convolution3d build() {
        THOR_THROW_IF_FALSE(_network.has_value());
        THOR_THROW_IF_FALSE(!_featureInputs.empty());
        THOR_THROW_IF_FALSE(_numOutputChannels.has_value());
        THOR_THROW_IF_FALSE(_filterDepth.has_value());
        THOR_THROW_IF_FALSE(_filterHeight.has_value());
        THOR_THROW_IF_FALSE(_filterWidth.has_value());

        if (!_depthStride.has_value())
            _depthStride = 1;
        if (!_verticalStride.has_value())
            _verticalStride = 1;
        if (!_horizontalStride.has_value())
            _horizontalStride = 1;
        if (!_depthDilation.has_value())
            _depthDilation = 1;
        if (!_verticalDilation.has_value())
            _verticalDilation = 1;
        if (!_horizontalDilation.has_value())
            _horizontalDilation = 1;
        // Unspecified padding is VALID/no padding. SAME_UPPER and EXPLICIT
        // must be requested explicitly.
        if (!_paddingMode.has_value())
            _paddingMode = Convolution3dPaddingMode::VALID;
        if (!_groups.has_value())
            _groups = 1;
        if (!_hasBias.has_value())
            _hasBias = false;
        if (!_computeDataType.has_value())
            _computeDataType = DataType::FP32;
        if (_weightsInitializer == nullptr)
            _weightsInitializer = Glorot::Builder().build();
        if (_biasesInitializer == nullptr)
            _biasesInitializer = defaultBiasInitializer();
        // Swish by default (the owner, 18 Dec): smooth, and no unit goes dead, where a ReLU unit that is negative for
        // every input stops learning. Its derivative is not its result's, so a training layer keeps its pre-activation
        // or sums it again, as GELU's does (plans/Thor_Convolution_Performance_Log100). The same default as
        // Convolution1d and Convolution2d.
        if (!_activation && !_activationExplicitlyRemoved)
            _activation = Swish::Builder().build();
        Activation::requireLearningLayerFusion(_activation, "Convolution3d");

        if (_useBatchNormalization.value_or(false)) {
            // The normalization subtracts each channel's mean, so a bias in front of it changes nothing: its shift (beta)
            // is the bias. And it sits between the sums and the activation, where an epilogue would have to run.
            if (_hasBias.value())
                throw std::invalid_argument(
                    "Convolution3d with batchNormalization() has no bias: the normalization removes it, and its shift is the bias.");
            if (_epilogue.has_value() || !_epilogueInputBindings.empty())
                throw std::invalid_argument(
                    "Convolution3d with batchNormalization() takes no epilogue: the normalization runs between the convolution and "
                    "its activation. Apply the epilogue in a layer after it.");
        }
        if (!_epilogueInputBindings.empty() && _featureInputs.size() != 1) {
            throw std::invalid_argument("Convolution3d epilogue auxiliary inputs currently require exactly one feature input.");
        }
        if (_epilogue.has_value()) {
            Convolution3d::validateEpilogueExpression(_epilogue.value(), epilogueAuxInputNames());
        } else if (!_epilogueInputBindings.empty()) {
            throw std::invalid_argument("Convolution3d epilogue_inputs were provided without an epilogue expression.");
        }

        Convolution3d convolution3d(_epilogue, _epilogueInputBindings);
        convolution3d.featureInputs = _featureInputs;
        convolution3d.numOutputChannels = _numOutputChannels.value();
        convolution3d.filterDepth = _filterDepth.value();
        convolution3d.filterHeight = _filterHeight.value();
        convolution3d.filterWidth = _filterWidth.value();
        convolution3d.groups = _groups.value();
        convolution3d.spatial.stride_d = static_cast<int32_t>(_depthStride.value());
        convolution3d.spatial.stride_h = static_cast<int32_t>(_verticalStride.value());
        convolution3d.spatial.stride_w = static_cast<int32_t>(_horizontalStride.value());
        convolution3d.spatial.dilation_d = static_cast<int32_t>(_depthDilation.value());
        convolution3d.spatial.dilation_h = static_cast<int32_t>(_verticalDilation.value());
        convolution3d.spatial.dilation_w = static_cast<int32_t>(_horizontalDilation.value());
        convolution3d.paddingMode = _paddingMode.value();

        switch (convolution3d.paddingMode) {
            case Convolution3dPaddingMode::VALID:
                break;
            case Convolution3dPaddingMode::SAME_UPPER: {
                const auto [front, back] = computeSamePadding(convolution3d.featureInputs[0].getDimensions()[0],
                                                              convolution3d.spatial.stride_d,
                                                              convolution3d.filterDepth,
                                                              convolution3d.spatial.dilation_d);
                const auto [top, bottom] = computeSamePadding(convolution3d.featureInputs[0].getDimensions()[1],
                                                              convolution3d.spatial.stride_h,
                                                              convolution3d.filterHeight,
                                                              convolution3d.spatial.dilation_h);
                const auto [left, right] = computeSamePadding(convolution3d.featureInputs[0].getDimensions()[2],
                                                              convolution3d.spatial.stride_w,
                                                              convolution3d.filterWidth,
                                                              convolution3d.spatial.dilation_w);
                convolution3d.spatial.pre_padding_d = static_cast<int32_t>(front);
                convolution3d.spatial.post_padding_d = static_cast<int32_t>(back);
                convolution3d.spatial.pre_padding_h = static_cast<int32_t>(top);
                convolution3d.spatial.post_padding_h = static_cast<int32_t>(bottom);
                convolution3d.spatial.pre_padding_w = static_cast<int32_t>(left);
                convolution3d.spatial.post_padding_w = static_cast<int32_t>(right);
                break;
            }
            case Convolution3dPaddingMode::EXPLICIT:
                convolution3d.spatial.pre_padding_d = static_cast<int32_t>(_paddingFront.value_or(0));
                convolution3d.spatial.post_padding_d = static_cast<int32_t>(_paddingBack.value_or(0));
                convolution3d.spatial.pre_padding_h = static_cast<int32_t>(_paddingTop.value_or(0));
                convolution3d.spatial.post_padding_h = static_cast<int32_t>(_paddingBottom.value_or(0));
                convolution3d.spatial.pre_padding_w = static_cast<int32_t>(_paddingLeft.value_or(0));
                convolution3d.spatial.post_padding_w = static_cast<int32_t>(_paddingRight.value_or(0));
                break;
        }

        uint32_t outputDepth = computeOutputDimension(convolution3d.featureInputs[0].getDimensions()[0],
                                                      convolution3d.spatial.stride_d,
                                                      convolution3d.filterDepth,
                                                      convolution3d.spatial.pre_padding_d,
                                                      convolution3d.spatial.post_padding_d,
                                                      convolution3d.spatial.dilation_d);
        uint32_t outputHeight = computeOutputDimension(convolution3d.featureInputs[0].getDimensions()[1],
                                                       convolution3d.spatial.stride_h,
                                                       convolution3d.filterHeight,
                                                       convolution3d.spatial.pre_padding_h,
                                                       convolution3d.spatial.post_padding_h,
                                                       convolution3d.spatial.dilation_h);
        uint32_t outputWidth = computeOutputDimension(convolution3d.featureInputs[0].getDimensions()[2],
                                                      convolution3d.spatial.stride_w,
                                                      convolution3d.filterWidth,
                                                      convolution3d.spatial.pre_padding_w,
                                                      convolution3d.spatial.post_padding_w,
                                                      convolution3d.spatial.dilation_w);

        convolution3d.hasBias = _hasBias.value();
        convolution3d.computeDataType = _computeDataType.value();
        convolution3d.weightsInitializer = _weightsInitializer->clone();
        convolution3d.biasInitializer = _biasesInitializer->clone();
        if (_activation != nullptr)
            convolution3d.activation = _activation;
        convolution3d.weightsOptimizer = _weightsOptimizer;
        convolution3d.biasesOptimizer = _biasesOptimizer;
        convolution3d.dropProportion = _dropProportion.value_or(0.0f);
        convolution3d.useBatchNormalization = _useBatchNormalization.value_or(false);
        convolution3d.batchNormExponentialRunningAverageFactor = _batchNormExponentialRunningAverageFactor;
        convolution3d.batchNormEpsilon = _batchNormEpsilon;

        const DataType convolutionDataType = convolution3d.featureInputs.front().getDataType();
        if (convolution3d.computeDataType == DataType::TF32 && convolutionDataType != DataType::FP32)
            throw std::invalid_argument("Convolution3d TF32 compute requires FP32 input/weights/output storage.");
        const DataType weightsDataType = convolutionDataType;
        const uint64_t inputChannels = convolution3d.featureInputs.front().getDimensions()[3];
        if (inputChannels % convolution3d.groups != 0 || convolution3d.numOutputChannels % convolution3d.groups != 0)
            throw std::invalid_argument("Convolution3d requires input and output channels divisible by groups.");

        ParameterSpecification::Builder weightsParameterBuilder;
        weightsParameterBuilder.name("weights")
            .shape({convolution3d.numOutputChannels,
                    convolution3d.filterDepth,
                    convolution3d.filterHeight,
                    convolution3d.filterWidth,
                    inputChannels / convolution3d.groups})
            .dtype(weightsDataType)
            .initializer(convolution3d.weightsInitializer)
            .trainable(true);
        if (convolution3d.weightsOptimizer != nullptr)
            weightsParameterBuilder.optimizer(convolution3d.weightsOptimizer);
        convolution3d.addParameter(std::make_shared<ParameterSpecification>(weightsParameterBuilder.build()));

        if (convolution3d.hasBias) {
            ParameterSpecification::Builder biasesParameterBuilder;
            biasesParameterBuilder.name("biases")
                .shape({convolution3d.numOutputChannels})
                .dtype(weightsDataType)
                .initializer(convolution3d.biasInitializer)
                .trainable(true);
            if (convolution3d.biasesOptimizer != nullptr)
                biasesParameterBuilder.optimizer(convolution3d.biasesOptimizer);
            convolution3d.addParameter(std::make_shared<ParameterSpecification>(biasesParameterBuilder.build()));
        }

        convolution3d.initialized = true;

        if (convolution3d.isMultiLayer()) {
            convolution3d.buildSupportLayersAndAddToNetwork(_network.value());
        } else {
            for (uint32_t i = 0; i < convolution3d.featureInputs.size(); ++i) {
                convolution3d.featureOutputs.push_back(
                    Tensor(convolutionDataType, {outputDepth, outputHeight, outputWidth, _numOutputChannels.value()}));
                convolution3d.outputTensorFromInputTensor[convolution3d.featureInputs[i]] = convolution3d.featureOutputs[i];
                convolution3d.inputTensorFromOutputTensor[convolution3d.featureOutputs[i]] = convolution3d.featureInputs[i];
            }
            for (const auto& [name, tensor] : convolution3d.epilogueInputBindings) {
                (void)name;
                THOR_THROW_IF_FALSE(tensor.getDataType() == convolutionDataType);
                THOR_THROW_IF_FALSE(tensor.getDimensions() == convolution3d.featureOutputs[0].getDimensions());
                convolution3d.outputTensorFromInputTensor[tensor] = convolution3d.featureOutputs[0];
            }

            convolution3d.standaloneLayerFeatureInputs = convolution3d.featureInputs;
            convolution3d.standaloneLayerFeatureOutputs = convolution3d.getFeatureOutputs();
            convolution3d.addToNetwork(_network.value());
        }

        return convolution3d;
    }

    virtual Convolution3d::Builder& network(Network& _network) {
        THOR_THROW_IF_FALSE(!this->_network.has_value());
        this->_network = &_network;
        return *this;
    }

    virtual Convolution3d::Builder& featureInput(Tensor _featureInput) {
        THOR_THROW_IF_FALSE(_featureInput.getDimensions().size() == 4);
        this->_featureInputs.push_back(_featureInput);
        if (_featureInputs.size() > 1) {
            THOR_THROW_IF_FALSE(_featureInputs.back().getDataType() == _featureInputs.front().getDataType());
            THOR_THROW_IF_FALSE(_featureInputs.back().getDimensions() == _featureInputs.front().getDimensions());
        }
        return *this;
    }

    virtual Convolution3d::Builder& numOutputChannels(uint32_t _numOutputChannels) {
        THOR_THROW_IF_FALSE(!this->_numOutputChannels.has_value());
        this->_numOutputChannels = _numOutputChannels;
        return *this;
    }

    virtual Convolution3d::Builder& filterDepth(uint32_t value) {
        THOR_THROW_IF_FALSE(!this->_filterDepth.has_value());
        this->_filterDepth = value;
        return *this;
    }
    virtual Convolution3d::Builder& filterHeight(uint32_t value) {
        THOR_THROW_IF_FALSE(!this->_filterHeight.has_value());
        this->_filterHeight = value;
        return *this;
    }
    virtual Convolution3d::Builder& filterWidth(uint32_t value) {
        THOR_THROW_IF_FALSE(!this->_filterWidth.has_value());
        this->_filterWidth = value;
        return *this;
    }
    virtual Convolution3d::Builder& groups(uint32_t value) {
        THOR_THROW_IF_FALSE(value > 0);
        THOR_THROW_IF_FALSE(!this->_groups.has_value());
        this->_groups = value;
        return *this;
    }
    virtual Convolution3d::Builder& depthStride(uint32_t value) {
        THOR_THROW_IF_FALSE(value != 0);
        THOR_THROW_IF_FALSE(!this->_depthStride.has_value());
        this->_depthStride = value;
        return *this;
    }
    virtual Convolution3d::Builder& verticalStride(uint32_t value) {
        THOR_THROW_IF_FALSE(value != 0);
        THOR_THROW_IF_FALSE(!this->_verticalStride.has_value());
        this->_verticalStride = value;
        return *this;
    }
    virtual Convolution3d::Builder& horizontalStride(uint32_t value) {
        THOR_THROW_IF_FALSE(value != 0);
        THOR_THROW_IF_FALSE(!this->_horizontalStride.has_value());
        this->_horizontalStride = value;
        return *this;
    }
    virtual Convolution3d::Builder& depthDilation(uint32_t value) {
        THOR_THROW_IF_FALSE(value != 0);
        THOR_THROW_IF_FALSE(!this->_depthDilation.has_value());
        this->_depthDilation = value;
        return *this;
    }
    virtual Convolution3d::Builder& verticalDilation(uint32_t value) {
        THOR_THROW_IF_FALSE(value != 0);
        THOR_THROW_IF_FALSE(!this->_verticalDilation.has_value());
        this->_verticalDilation = value;
        return *this;
    }
    virtual Convolution3d::Builder& horizontalDilation(uint32_t value) {
        THOR_THROW_IF_FALSE(value != 0);
        THOR_THROW_IF_FALSE(!this->_horizontalDilation.has_value());
        this->_horizontalDilation = value;
        return *this;
    }
    virtual Convolution3d::Builder& dilation(uint32_t value) {
        THOR_THROW_IF_FALSE(value != 0);
        THOR_THROW_IF_FALSE(!this->_depthDilation.has_value());
        THOR_THROW_IF_FALSE(!this->_verticalDilation.has_value());
        THOR_THROW_IF_FALSE(!this->_horizontalDilation.has_value());
        this->_depthDilation = value;
        this->_verticalDilation = value;
        this->_horizontalDilation = value;
        return *this;
    }
    virtual Convolution3d::Builder& validPadding() {
        THOR_THROW_IF_FALSE(!_paddingMode.has_value());
        _paddingMode = Convolution3dPaddingMode::VALID;
        return *this;
    }
    virtual Convolution3d::Builder& samePadding() {
        THOR_THROW_IF_FALSE(!_paddingMode.has_value());
        _paddingMode = Convolution3dPaddingMode::SAME_UPPER;
        return *this;
    }
    virtual Convolution3d::Builder& padding(
        uint32_t front, uint32_t back, uint32_t top, uint32_t bottom, uint32_t left, uint32_t right) {
        THOR_THROW_IF_FALSE(!_paddingMode.has_value());
        THOR_THROW_IF_FALSE(!_paddingFront.has_value() && !_paddingBack.has_value());
        THOR_THROW_IF_FALSE(!_paddingTop.has_value() && !_paddingBottom.has_value());
        THOR_THROW_IF_FALSE(!_paddingLeft.has_value() && !_paddingRight.has_value());
        _paddingMode = Convolution3dPaddingMode::EXPLICIT;
        _paddingFront = front;
        _paddingBack = back;
        _paddingTop = top;
        _paddingBottom = bottom;
        _paddingLeft = left;
        _paddingRight = right;
        return *this;
    }
    virtual Convolution3d::Builder& hasBias(bool value) {
        THOR_THROW_IF_FALSE(!this->_hasBias.has_value());
        this->_hasBias = value;
        return *this;
    }

    virtual Convolution3d::Builder& computeDataType(DataType value) {
        THOR_THROW_IF_FALSE(!_computeDataType.has_value());
        if (value != DataType::FP32 && value != DataType::TF32)
            throw std::invalid_argument("Convolution3d computeDataType must be fp32 or tf32.");
        _computeDataType = value;
        return *this;
    }
    virtual Convolution3d::Builder& weightsInitializer(std::shared_ptr<Initializer> initializer) {
        THOR_THROW_IF_FALSE(this->_weightsInitializer == nullptr);
        this->_weightsInitializer = initializer->clone();
        return *this;
    }
    virtual Convolution3d::Builder& biasInitializer(std::shared_ptr<Initializer> initializer) {
        THOR_THROW_IF_FALSE(this->_biasesInitializer == nullptr);
        this->_biasesInitializer = initializer->clone();
        return *this;
    }
    virtual Convolution3d::Builder& activation(std::shared_ptr<Activation> value) {
        THOR_THROW_IF_FALSE(this->_activation == nullptr);
        THOR_THROW_IF_FALSE(!_activationExplicitlyRemoved);
        this->_activation = value;
        return *this;
    }
    virtual Convolution3d::Builder& noActivation() {
        THOR_THROW_IF_FALSE(!this->_activation);
        _activationExplicitlyRemoved = true;
        return *this;
    }
    virtual Convolution3d::Builder& epilogue(const ThorImplementation::Expression &expression) {
        THOR_THROW_IF_FALSE(!this->_epilogue.has_value());
        Convolution3d::validateEpilogueExpression(expression, epilogueAuxInputNames());
        _epilogue = expression;
        return *this;
    }

    virtual Convolution3d::Builder& epilogueInput(const std::string &inputName, Tensor tensor) {
        Convolution3d::validateEpilogueAuxInputName(inputName);
        THOR_THROW_IF_FALSE(tensor.isInitialized());
        for (const auto &[existingName, existingTensor] : _epilogueInputBindings) {
            (void)existingTensor;
            if (existingName == inputName) {
                throw std::invalid_argument("Convolution3d epilogue input name is duplicated: " + inputName + ".");
            }
        }
        _epilogueInputBindings.emplace_back(inputName, tensor);
        if (_epilogue.has_value()) {
            Convolution3d::validateEpilogueExpression(_epilogue.value(), epilogueAuxInputNames());
        }
        return *this;
    }

    virtual Convolution3d::Builder& weightsOptimizer(std::shared_ptr<Optimizer> value) {
        THOR_THROW_IF_FALSE(this->_weightsOptimizer == nullptr);
        this->_weightsOptimizer = value;
        return *this;
    }
    virtual Convolution3d::Builder& biasesOptimizer(std::shared_ptr<Optimizer> value) {
        THOR_THROW_IF_FALSE(this->_biasesOptimizer == nullptr);
        this->_biasesOptimizer = value;
        return *this;
    }

    // Convolution, then BatchNormalization, then the layer's activation (conv -> BN -> activation, as Convolution2d's). The
    // convolution has no bias (the normalization's shift is the bias) and no epilogue. exponentialRunningAverageFactor
    // and epsilon take good defaults when not specified.
    // The activation runs in the normalization's kernels (BatchNormalization::activation) where they can run it, which is any
    // pointwise one; another (Softmax) is a layer of its own after the normalization.
    virtual Convolution3d::Builder& batchNormalization(std::optional<double> exponentialRunningAverageFactor = std::nullopt,
                                                       std::optional<double> epsilon = std::nullopt) {
        THOR_THROW_IF_FALSE(!_useBatchNormalization.has_value());
        _useBatchNormalization = true;
        _batchNormExponentialRunningAverageFactor = exponentialRunningAverageFactor;
        _batchNormEpsilon = epsilon;
        return *this;
    }

    // Adds a DropOut layer after this layer's output: after the activation (and the BatchNormalization before it).
    virtual Convolution3d::Builder& dropOut(float dropProportion) {
        THOR_THROW_IF_FALSE(!_dropProportion.has_value());
        _dropProportion = dropProportion;
        return *this;
    }

    static uint32_t computeOutputDimension(uint32_t inputSize,
                                           int32_t stride,
                                           uint32_t filterSize,
                                           int32_t prePadding,
                                           int32_t postPadding,
                                           int32_t dilation = 1) {
        THOR_THROW_IF_FALSE(inputSize > 0);
        THOR_THROW_IF_FALSE(filterSize > 0);
        THOR_THROW_IF_FALSE(stride > 0);
        THOR_THROW_IF_FALSE(dilation > 0);
        THOR_THROW_IF_FALSE(prePadding >= 0);
        THOR_THROW_IF_FALSE(postPadding >= 0);
        const uint64_t effectiveFilter =
            static_cast<uint64_t>(dilation) * (static_cast<uint64_t>(filterSize) - 1ULL) + 1ULL;
        const uint64_t paddedInput =
            static_cast<uint64_t>(inputSize) + static_cast<uint64_t>(prePadding) + static_cast<uint64_t>(postPadding);
        THOR_THROW_IF_FALSE(effectiveFilter <= paddedInput);
        return static_cast<uint32_t>(1ULL + (paddedInput - effectiveFilter) / static_cast<uint64_t>(stride));
    }

    static std::pair<uint32_t, uint32_t> computeSamePadding(
        uint32_t inputSize, int32_t stride, uint32_t filterSize, int32_t dilation = 1) {
        THOR_THROW_IF_FALSE(inputSize > 0);
        THOR_THROW_IF_FALSE(filterSize > 0);
        THOR_THROW_IF_FALSE(stride > 0);
        THOR_THROW_IF_FALSE(dilation > 0);
        const uint64_t outputSize =
            (static_cast<uint64_t>(inputSize) + static_cast<uint64_t>(stride) - 1ULL) / static_cast<uint64_t>(stride);
        const uint64_t effectiveFilter =
            static_cast<uint64_t>(dilation) * (static_cast<uint64_t>(filterSize) - 1ULL) + 1ULL;
        const uint64_t coveredInput =
            (outputSize - 1ULL) * static_cast<uint64_t>(stride) + effectiveFilter;
        const uint64_t totalPadding =
            coveredInput > static_cast<uint64_t>(inputSize) ? coveredInput - static_cast<uint64_t>(inputSize) : 0ULL;
        const uint32_t prePadding = static_cast<uint32_t>(totalPadding / 2ULL);
        const uint32_t postPadding = static_cast<uint32_t>(totalPadding - prePadding);
        return {prePadding, postPadding};
    }

   private:
    std::optional<Network*> _network;
    std::vector<Tensor> _featureInputs;
    std::optional<uint32_t> _numOutputChannels;
    std::optional<uint32_t> _filterDepth;
    std::optional<uint32_t> _filterHeight;
    std::optional<uint32_t> _filterWidth;
    std::optional<uint32_t> _depthStride;
    std::optional<uint32_t> _verticalStride;
    std::optional<uint32_t> _horizontalStride;
    std::optional<uint32_t> _depthDilation;
    std::optional<uint32_t> _verticalDilation;
    std::optional<uint32_t> _horizontalDilation;
    std::optional<Convolution3dPaddingMode> _paddingMode;
    std::optional<uint32_t> _paddingFront;
    std::optional<uint32_t> _paddingBack;
    std::optional<uint32_t> _paddingTop;
    std::optional<uint32_t> _paddingBottom;
    std::optional<uint32_t> _paddingLeft;
    std::optional<uint32_t> _paddingRight;
    std::optional<uint32_t> _groups;
    std::optional<bool> _hasBias;
    std::optional<DataType> _computeDataType;
    std::shared_ptr<Initializer> _weightsInitializer;
    std::shared_ptr<Initializer> _biasesInitializer;
    std::shared_ptr<Activation> _activation;
    bool _activationExplicitlyRemoved;
    std::shared_ptr<Optimizer> _weightsOptimizer;
    std::shared_ptr<Optimizer> _biasesOptimizer;
    std::optional<float> _dropProportion;
    std::optional<bool> _useBatchNormalization;
    std::optional<double> _batchNormExponentialRunningAverageFactor;
    std::optional<double> _batchNormEpsilon;
    std::optional<ThorImplementation::Expression> _epilogue;
    std::vector<std::pair<std::string, Tensor>> _epilogueInputBindings;

    std::vector<std::string> epilogueAuxInputNames() const {
        std::vector<std::string> names;
        names.reserve(_epilogueInputBindings.size());
        for (const auto &[name, tensor] : _epilogueInputBindings) {
            (void)tensor;
            names.push_back(name);
        }
        return names;
    }
};

}  // namespace Thor

#pragma once

#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Api/Initializers/Glorot.h"
#include "DeepLearning/Api/Initializers/Initializer.h"
#include "DeepLearning/Api/Initializers/UniformRandom.h"
#include "DeepLearning/Api/Layers/Activations/Activation.h"
#include "DeepLearning/Api/Layers/Activations/Swish.h"
#include "DeepLearning/Api/Layers/Learning/LayerEpilogue.h"
#include "DeepLearning/Api/Layers/Learning/TrainableLayer.h"
#include "DeepLearning/Api/Tensor/RaggedTensor.h"
#include "Utilities/Exceptions.h"
#include "Utilities/Expression/ConvolutionSpatial.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ThorImplementation {
// The layer's engine for the convolutions the N-d direct kernels cover (DirectConvNdStage.h).
enum class ConvNdLayerChoice;
}  // namespace ThorImplementation

namespace Thor {

enum class Convolution1dPaddingMode {
    VALID,
    SAME_UPPER,
    CAUSAL,
    EXPLICIT,
};

class Convolution1d : public TrainableLayer {
   public:
    class Builder;

    Convolution1d() = default;
    explicit Convolution1d(const std::optional<ThorImplementation::Expression> epilogue,
                           std::vector<std::pair<std::string, Tensor>> epilogueInputBindings = {})
        : epilogue(epilogue), epilogueInputBindings(std::move(epilogueInputBindings)) {}
    ~Convolution1d() override = default;

    std::shared_ptr<Layer> clone() const override { return std::make_shared<Convolution1d>(*this); }

    uint32_t getNumOutputChannels() const { return numOutputChannels; }
    uint32_t getFilterWidth() const { return filterWidth; }
    uint32_t getGroups() const { return groups; }
    uint32_t getStride() const { return static_cast<uint32_t>(spatial.stride); }
    uint32_t getDilation() const { return static_cast<uint32_t>(spatial.dilation); }
    uint32_t getPaddingLeft() const { return static_cast<uint32_t>(spatial.pre_padding); }
    uint32_t getPaddingRight() const { return static_cast<uint32_t>(spatial.post_padding); }
    Convolution1dPaddingMode getPaddingMode() const { return paddingMode; }
    bool getHasBias() const { return hasBias; }
    DataType getComputeDataType() const { return computeDataType; }
    bool getUseRagged() const { return raggedFeatureInput.has_value(); }
    std::optional<RaggedTensor> getRaggedFeatureInput() const { return raggedFeatureInput; }
    std::optional<RaggedTensor> getRaggedFeatureOutput() const { return raggedFeatureOutput; }
    // The layer is channels last: a dense feature input is [W, C] per example and its output [W_out, K]; a ragged one's
    // values are [M, C]. Dense weights are [K, R, C / groups].
    //
    // Whether the layer runs on Thor's direct kernels (one launch per direction, bias and activation in the same launch)
    // rather than the library. Rule T: in FP16, BF16 or FP32, within the kernels' limits, with an activation and
    // epilogue that are pointwise in the convolution's value (no epilogue inputs), depthwise convolutions
    // (groups == input channels == output channels) of up to 4,096 taps (past 64 on kernels that read the filter by tap
    // instead of holding it, DirectConv1d::isWide):
    //   - ragged, causal or same;
    //   - dense at stride 1 with a padding that keeps the width (causal or same): N uniform rows to the same kernels,
    //     or the dense channels-last kernels;
    //   - dense at another stride or padding (valid, explicit, same or causal under a stride): the dense channels-last
    //     kernels, up to 32 taps and where the stride and the dilation share no factor
    //     (DirectConv1d::denseDepthwiseCovers).
    // Every other dense convolution (channel mixing, groups, a stride and a dilation with a common factor, more than 32
    // taps at a stride or a width that changes) is cuDNN's, or contestsDirectKernel()'s.
    bool usesDirectKernel() const { return directKernelEpilogue().has_value(); }
    // Whether the layer, placed, times Thor's N-d direct kernels (DIRECT_CONVND at rank 1: groups of up to 16 input and
    // 16 output channels, a dense convolution of that few among them) against cuDNN on its own operands and runs each
    // direction on the faster (ConvNdLayerContest.h), which may be cuDNN's forward with the kernels' backward: a dense
    // layer that is not usesDirectKernel()'s and that those kernels cover (directConvNdLayerCovers), by the rule. By
    // the layers' setting (THOR_DIRECT_CONVND_LAYERS) such a layer runs one engine untimed instead, and this is false.
    // A training layer whose input wants no gradient (a network's first), which only the network knows when it places the
    // layer, times them at any number of output channels, though this is false past 16 a group.
    bool contestsDirectKernel() const;
    // Whether a placement for inference only folds `next`, a batch normalization, into this convolution: as
    // Convolution2d::foldsNextLayerAtInference. A ragged layer does not.
    [[nodiscard]] bool foldsNextLayerAtInference(const Layer &next) const override;
    // Whether the layer is a ragged channel-mixing convolution that runs as one GEMM on the packed values and a fold
    // (RaggedExpression::mixConv1d): every group count but depthwise on a ragged input in FP16, BF16 or FP32, within
    // the fold's limits, where the direct kernels do not take it (they take one channel in and out). With groups the
    // GEMM is by group: each group's C_in / groups channels into its own C_out / groups outputs, in one launch. Its cost
    // follows the active values, and there is no padded batch and no library plan selection at placement.
    // Its weights are held as the GEMM reads them, [C_in, R * m] with m = C_out / groups (getWeightsShape()):
    //   weights[ci, k * m + c] is tap k's weight from input channel ci to output channel (ci / cg) * m + c of its group
    // (cg = C_in / groups), what a [C_out, cg, R] filter holds at [(ci / cg) * m + c, ci mod cg, k]; with one group,
    // weights[ci, k * C_out + co]. The bias and a pointwise activation run in the fold; another activation runs after
    // it. FP32 storage computes on TF32 tensor cores, as a convolution's FP32 compute may.
    // Ragged same padding needs this or the direct kernels.
    // Its stage, stamped, runs the N-d family's ragged kernels in place of the GEMM and the fold wherever they take the
    // direction (Utilities/Expression/RaggedMixConv1dDirect.h: groups of up to 16 channels either way; a training
    // layer's where its activation's result gives its derivative), on the same weights in the same layout.
    bool usesMixingGemm() const;
    // The weights parameter's shape: [C_out, C_in / groups, R], or [C_in, R * C_out / groups] where usesMixingGemm().
    std::vector<uint64_t> getWeightsShape() const;

    std::string getLayerType() const override { return "Convolution1d"; }

    nlohmann::json serialize(thor_file::TarWriter &archiveWriter,
                             Stream stream,
                             bool saveOptimizerState,
                             ThorImplementation::StampedNetwork &stampedNetwork) const override;
    static void deserialize(std::shared_ptr<thor_file::TarReader> &archiveReader, const nlohmann::json &j, Network *network);
    nlohmann::json architectureJson() const override;

    static const char *epilogueInputName() { return "__convolution_1d_epilogue_input"; }
    static const char *epilogueOutputName() { return "__convolution_1d_epilogue_output"; }

    [[nodiscard]] static ThorImplementation::Expression epilogueInput(
        std::optional<ThorImplementation::DataType> computeDType = std::nullopt,
        std::optional<ThorImplementation::DataType> outputDType = std::nullopt) {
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
        return LayerEpilogue::makeDefinition(expression, epilogueInputName(), auxiliaryInputNames, epilogueOutputName(), "Convolution1d");
    }

    static void validateEpilogueExpression(const ThorImplementation::Expression &expression,
                                           const std::vector<std::string> &auxiliaryInputNames = {}) {
        LayerEpilogue::validateExpression(expression, epilogueInputName(), auxiliaryInputNames, epilogueOutputName(), "Convolution1d");
    }

    static void validateEpilogueDefinition(const ThorImplementation::ExpressionDefinition &definition,
                                           const std::vector<std::string> &auxiliaryInputNames = {}) {
        LayerEpilogue::validateDefinition(definition, epilogueInputName(), auxiliaryInputNames, epilogueOutputName(), "Convolution1d");
    }

    [[nodiscard]] static ThorImplementation::Expression epilogueExpressionFromDefinition(
        const ThorImplementation::ExpressionDefinition &definition,
        const std::vector<std::string> &auxiliaryInputNames = {}) {
        return LayerEpilogue::expressionFromDefinition(definition,
                                                       epilogueInputName(),
                                                       auxiliaryInputNames,
                                                       epilogueOutputName(),
                                                       "Convolution1d");
    }

    [[nodiscard]] static ThorImplementation::Expression applyEpilogue(const ThorImplementation::Expression &input,
                                                                      const ThorImplementation::Expression &epilogue) {
        return LayerEpilogue::apply(input, epilogue, epilogueInputName());
    }

    static void validateEpilogueAuxInputName(const std::string &inputName);

    using MultiConnectionLayer::getFeatureOutput;
    int getConnectionType(Tensor connectingTensor) const override;
    [[nodiscard]] ThorImplementation::RaggedPartitionRequirement
    getRaggedPartitionRequirementForInput(const Tensor& inputTensor) const override {
        if (raggedFeatureInput.has_value() && inputTensor == raggedFeatureInput->getRowPartitionToken())
            return ThorImplementation::RaggedPartitionRequirement::HOST_EXTENT |
                   ThorImplementation::RaggedPartitionRequirement::DEVICE_OFFSETS;
        return Layer::getRaggedPartitionRequirementForInput(inputTensor);
    }
    std::vector<Tensor> getFeatureInputs() const override;
    Tensor getFeatureOutput(Tensor inputTensor) const override;
    std::vector<Tensor> getOutputsFromInput(Tensor inputTensor) override;
    void informThatInputConnectionMade(Tensor inputTensor) override;
    void resetGraphTraversalState() override;
    bool mustConnectAllInputsToDriveOutput() const override { return raggedFeatureInput.has_value() || !epilogueInputBindings.empty(); }

   protected:
    std::shared_ptr<ThorImplementation::Layer> stamp(ThorImplementation::TensorPlacement placement,
                                                     std::shared_ptr<ThorImplementation::Layer> drivingLayer,
                                                     std::shared_ptr<Thor::Layer> drivingApiLayer,
                                                     Thor::Tensor connectingApiTensor,
                                                     const bool inferenceOnly) const override;

   private:
    uint32_t numOutputChannels = 0;
    uint32_t filterWidth = 0;
    uint32_t groups = 1;
    ThorImplementation::ConvolutionSpatial1d spatial;
    Convolution1dPaddingMode paddingMode = Convolution1dPaddingMode::VALID;
    bool hasBias = false;
    DataType computeDataType = DataType::FP32;
    std::shared_ptr<Initializer> weightsInitializer;
    std::shared_ptr<Initializer> biasInitializer;
    std::shared_ptr<Activation> activation;
    std::shared_ptr<Optimizer> weightsOptimizer;
    std::shared_ptr<Optimizer> biasesOptimizer;

    const std::optional<ThorImplementation::Expression> epilogue;
    std::vector<std::pair<std::string, Tensor>> epilogueInputBindings;
    mutable std::optional<ThorImplementation::ExpressionDefinition> serializableEpilogue;
    std::optional<RaggedTensor> raggedFeatureInput;
    std::optional<RaggedTensor> raggedFeatureOutput;

    std::vector<std::string> epilogueAuxInputNames() const;
    // Rule T: the direct kernels' epilogue (the activation, then the epilogue) as an expression of the convolution's
    // value "z" (kDirectConv1dEpilogueInput); z alone when there is neither. std::nullopt when the layer stays on the
    // library.
    std::optional<ThorImplementation::Expression> directKernelEpilogue() const;
    // The same with `ofActivation` in the activation's place: an inference stamp with a batch normalization folded in
    // (ConvolutionEnd.h).
    std::optional<ThorImplementation::Expression> directKernelEpilogue(const std::shared_ptr<Activation>& ofActivation) const;
    // The N-d direct kernels' epilogue for a dense layer that is not directKernelEpilogue()'s, as that one's, and what
    // the layer runs on (directConvNdLayerChoice). std::nullopt, and CUDNN, where the kernels do not cover the layer.
    // inputGradient: whether the layer's input wants a gradient (ConvolutionDirectKernels).
    std::optional<ThorImplementation::Expression> directConvNdEpilogue(ThorImplementation::ConvNdLayerChoice* choice = nullptr) const;
    std::optional<ThorImplementation::Expression> directConvNdEpilogue(ThorImplementation::ConvNdLayerChoice* choice,
                                                                       const std::shared_ptr<Activation>& ofActivation,
                                                                       bool withBias,
                                                                       bool inputGradient) const;
    // The activation as an expression of the convolution's value "z", where it is pointwise in z alone (it then runs in
    // the direct kernel or the fold); z itself without an activation. std::nullopt otherwise.
    std::optional<ThorImplementation::Expression> pointwiseActivationEpilogue() const;
    std::vector<uint32_t> inputPortIndicesForTensor(Tensor tensor) const;
    // Shared by Builder::build() and deserialize(): checks the configuration against the feature input.
    void validate() const;
    // Shared by Builder::build() and deserialize(): records the feature output and wires the input/output maps.
    void connectFeatureOutput(Tensor featureOutput);

    std::set<uint32_t> connectedInputPortIndices;
    bool emittedFeatureOutputAfterAllInputsConnected = false;
    mutable std::unordered_map<uint64_t, uint32_t> nextInputConnectionCursorByTensorOriginalId;
    std::unordered_map<uint64_t, uint32_t> nextTraversalInputCursorByTensorOriginalId;
};

class Convolution1d::Builder {
   public:
    Builder() = default;
    virtual ~Builder() = default;

    Convolution1d build();

    Builder &network(Network &network) {
        THOR_THROW_IF_FALSE(!_network.has_value());
        _network = &network;
        return *this;
    }

    Builder &featureInput(Tensor featureInput) {
        THOR_THROW_IF_FALSE(!_featureInput.has_value());
        _featureInput = featureInput;
        return *this;
    }

    Builder &featureInput(RaggedTensor featureInput) {
        THOR_THROW_IF_FALSE(!_featureInput.has_value());
        _raggedFeatureInput = featureInput;
        _featureInput = featureInput.getValues();
        return *this;
    }

    Builder &numOutputChannels(uint32_t value) {
        if (value == 0)
            throw std::invalid_argument("Convolution1d numOutputChannels must be positive.");
        THOR_THROW_IF_FALSE(!_numOutputChannels.has_value());
        _numOutputChannels = value;
        return *this;
    }

    Builder &filterWidth(uint32_t value) {
        if (value == 0)
            throw std::invalid_argument("Convolution1d filterWidth must be positive.");
        THOR_THROW_IF_FALSE(!_filterWidth.has_value());
        _filterWidth = value;
        return *this;
    }

    Builder &groups(uint32_t value) {
        if (value == 0)
            throw std::invalid_argument("Convolution1d groups must be positive.");
        THOR_THROW_IF_FALSE(!_groups.has_value());
        _groups = value;
        return *this;
    }

    Builder &stride(uint32_t value) {
        if (value == 0)
            throw std::invalid_argument("Convolution1d stride must be positive.");
        THOR_THROW_IF_FALSE(!_stride.has_value());
        _stride = value;
        return *this;
    }

    Builder &dilation(uint32_t value) {
        if (value == 0)
            throw std::invalid_argument("Convolution1d dilation must be positive.");
        THOR_THROW_IF_FALSE(!_dilation.has_value());
        _dilation = value;
        return *this;
    }

    Builder &validPadding() {
        THOR_THROW_IF_FALSE(!_paddingMode.has_value());
        _paddingMode = Convolution1dPaddingMode::VALID;
        return *this;
    }

    Builder &samePadding() {
        THOR_THROW_IF_FALSE(!_paddingMode.has_value());
        _paddingMode = Convolution1dPaddingMode::SAME_UPPER;
        return *this;
    }

    Builder &causalPadding() {
        THOR_THROW_IF_FALSE(!_paddingMode.has_value());
        _paddingMode = Convolution1dPaddingMode::CAUSAL;
        return *this;
    }

    Builder &padding(uint32_t left, uint32_t right) {
        THOR_THROW_IF_FALSE(!_paddingMode.has_value());
        _paddingLeft = left;
        _paddingRight = right;
        _paddingMode = Convolution1dPaddingMode::EXPLICIT;
        return *this;
    }

    Builder &hasBias(bool value) {
        THOR_THROW_IF_FALSE(!_hasBias.has_value());
        _hasBias = value;
        return *this;
    }

    Builder &computeDataType(DataType value) {
        THOR_THROW_IF_FALSE(!_computeDataType.has_value());
        if (value != DataType::FP32 && value != DataType::TF32)
            throw std::invalid_argument("Convolution1d computeDataType must be fp32 or tf32.");
        _computeDataType = value;
        return *this;
    }

    Builder &weightsInitializer(std::shared_ptr<Initializer> initializer) {
        THOR_THROW_IF_FALSE(_weightsInitializer == nullptr);
        _weightsInitializer = initializer->clone();
        return *this;
    }

    Builder &biasInitializer(std::shared_ptr<Initializer> initializer) {
        THOR_THROW_IF_FALSE(_biasesInitializer == nullptr);
        _biasesInitializer = initializer->clone();
        return *this;
    }

    Builder &activation(std::shared_ptr<Activation> value) {
        THOR_THROW_IF_FALSE(_activation == nullptr);
        THOR_THROW_IF_FALSE(!_activationExplicitlyRemoved);
        _activation = std::move(value);
        return *this;
    }

    Builder &noActivation() {
        THOR_THROW_IF_FALSE(_activation == nullptr);
        _activationExplicitlyRemoved = true;
        return *this;
    }

    Builder &epilogue(const ThorImplementation::Expression &expression) {
        THOR_THROW_IF_FALSE(!_epilogue.has_value());
        Convolution1d::validateEpilogueExpression(expression, epilogueAuxInputNames());
        _epilogue = expression;
        return *this;
    }

    Builder &epilogueInput(const std::string &inputName, Tensor tensor) {
        Convolution1d::validateEpilogueAuxInputName(inputName);
        THOR_THROW_IF_FALSE(tensor.isInitialized());
        for (const auto &[existingName, existingTensor] : _epilogueInputBindings) {
            (void)existingTensor;
            if (existingName == inputName)
                throw std::invalid_argument("Convolution1d epilogue input name is duplicated: " + inputName + ".");
        }
        _epilogueInputBindings.emplace_back(inputName, tensor);
        if (_epilogue.has_value())
            Convolution1d::validateEpilogueExpression(_epilogue.value(), epilogueAuxInputNames());
        return *this;
    }

    Builder &weightsOptimizer(std::shared_ptr<Optimizer> value) {
        THOR_THROW_IF_FALSE(_weightsOptimizer == nullptr);
        _weightsOptimizer = std::move(value);
        return *this;
    }

    Builder &biasesOptimizer(std::shared_ptr<Optimizer> value) {
        THOR_THROW_IF_FALSE(_biasesOptimizer == nullptr);
        _biasesOptimizer = std::move(value);
        return *this;
    }

    // Convolution, then BatchNormalization, then the layer's activation (conv -> BN -> activation, as Convolution2d's and
    // Convolution3d's). The convolution has no bias (the normalization's shift is the bias) and no epilogue. A dense
    // input only. exponentialRunningAverageFactor and epsilon take good defaults when not specified.
    // The activation runs in the normalization's kernels (BatchNormalization::activation) where they can run it, which is any
    // pointwise one; another (Softmax) is a layer of its own after the normalization.
    Builder &batchNormalization(std::optional<double> exponentialRunningAverageFactor = std::nullopt,
                                std::optional<double> epsilon = std::nullopt) {
        THOR_THROW_IF_FALSE(!_useBatchNormalization.has_value());
        _useBatchNormalization = true;
        _batchNormExponentialRunningAverageFactor = exponentialRunningAverageFactor;
        _batchNormEpsilon = epsilon;
        return *this;
    }

    // Adds a DropOut layer after this layer's output: after the activation (and the BatchNormalization before it). A
    // dense input only.
    Builder &dropOut(float dropProportion) {
        THOR_THROW_IF_FALSE(!_dropProportion.has_value());
        _dropProportion = dropProportion;
        return *this;
    }

   private:
    std::optional<Network *> _network;
    std::optional<Tensor> _featureInput;
    std::optional<RaggedTensor> _raggedFeatureInput;
    std::optional<uint32_t> _numOutputChannels;
    std::optional<uint32_t> _filterWidth;
    std::optional<uint32_t> _groups;
    std::optional<uint32_t> _stride;
    std::optional<uint32_t> _dilation;
    std::optional<Convolution1dPaddingMode> _paddingMode;
    std::optional<uint32_t> _paddingLeft;
    std::optional<uint32_t> _paddingRight;
    std::optional<bool> _hasBias;
    std::optional<DataType> _computeDataType;
    std::shared_ptr<Initializer> _weightsInitializer;
    std::shared_ptr<Initializer> _biasesInitializer;
    std::shared_ptr<Activation> _activation;
    bool _activationExplicitlyRemoved = false;
    std::shared_ptr<Optimizer> _weightsOptimizer;
    std::shared_ptr<Optimizer> _biasesOptimizer;
    std::optional<ThorImplementation::Expression> _epilogue;
    std::vector<std::pair<std::string, Tensor>> _epilogueInputBindings;
    std::optional<bool> _useBatchNormalization;
    std::optional<double> _batchNormExponentialRunningAverageFactor;
    std::optional<double> _batchNormEpsilon;
    std::optional<float> _dropProportion;

    // The convolution, then batch normalization, the activation and dropout as layers of their own after it.
    Convolution1d buildWithSupportLayers();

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

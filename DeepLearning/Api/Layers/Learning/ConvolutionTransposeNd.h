#pragma once
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Api/Initializers/Glorot.h"
#include "DeepLearning/Api/Initializers/Initializer.h"
#include "DeepLearning/Api/Initializers/UniformRandom.h"
#include "DeepLearning/Api/Layers/Activations/Activation.h"
#include "DeepLearning/Api/Layers/Activations/Swish.h"
#include "DeepLearning/Api/Layers/Layer.h"
#include "DeepLearning/Api/Layers/Learning/Convolution2d.h"
#include "DeepLearning/Api/Layers/Learning/LayerEpilogue.h"
#include "DeepLearning/Api/Layers/Learning/TrainableLayer.h"
#include "DeepLearning/Api/Layers/Utility/BatchNormalization.h"
#include "DeepLearning/Api/Layers/Utility/DropOut.h"
#include "Utilities/Exceptions.h"
#include "Utilities/Expression/ConvolutionSpatial.h"
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Thor {

template <typename LayerT, typename BuilderT>
class ConvolutionTransposeNdBuilder;

// The transposed convolutions' one implementation: ConvolutionTranspose1d, ConvolutionTranspose2d and
// ConvolutionTranspose3d are this at their rank, each with a builder that names its axes.
//
// A transposed convolution is a convolution's input gradient as a layer of its own (Expression::conv2dBackwardData and
// the other ranks'): where a convolution with these weights, strides, dilations and paddings takes [spatial..., C_out] to
// [spatial'..., C_in], this layer takes a [spatial'..., C_in] input back to [spatial..., C_out]. Channels last, as the
// convolutions. Along an axis the output is
//
//     (input - 1) * stride + dilation * (filter - 1) + 1 - prePadding - postPadding + outputPadding
//
// long: padding here is what the convolution it transposes would have added, so it shortens the output, and a stride
// lengthens it. The weights are [C_in, filter extents..., C_out / groups] (that convolution's own filter), the bias one
// value an output channel. Its gradients are AutoDiff's: the input's is that convolution of the output's gradient,
// and the weights' is that convolution's filter gradient.
//
// Output padding: a convolution of stride s maps s output extents of this layer to the same input extent, and the
// formula above without it is the shortest. outputPadding (less than the stride) asks for a longer one, the extra rows
// at the end of the axis: what decoders that double an extent use (3 x 3, stride 2, padding 1, output padding 1 gives
// exactly twice the input).
//
// Padding modes: validPadding() none; samePadding() stride times the input (the transpose of a convolution with
// samePadding(): the same pre and post padding, and where a filter is shorter than its stride the output padding that
// makes up the rest); padding(...) the amounts given.
//
// Engine: cuDNN's backward-data pass (ThorImplementation::ConvolutionBackward), chosen and checked as every cuDNN
// convolution plan of Thor's is. No direct kernels, FP8 GEMMs or inference BatchNormalization fold here yet.
class ConvolutionTransposeNd : public TrainableLayer {
   public:
    // One spatial axis, the layer's outermost first (depth, height, width).
    struct Axis {
        uint32_t filter = 0;
        uint32_t stride = 1;
        uint32_t dilation = 1;
        uint32_t prePadding = 0;
        uint32_t postPadding = 0;
        uint32_t outputPadding = 0;

        bool operator==(const Axis &other) const = default;
    };

    // What a builder collects; a value not given takes the layer's default when it is built.
    struct Settings {
        explicit Settings(uint32_t rank)
            : filter(rank), stride(rank), dilation(rank), outputPadding(rank), explicitPadding(rank, {0u, 0u}) {}

        std::optional<Network *> network;
        std::vector<Tensor> featureInputs;
        std::optional<uint32_t> numOutputChannels;
        std::vector<std::optional<uint32_t>> filter;
        std::vector<std::optional<uint32_t>> stride;
        std::vector<std::optional<uint32_t>> dilation;
        std::vector<std::optional<uint32_t>> outputPadding;
        std::optional<ConvolutionPaddingMode> paddingMode;
        std::vector<std::pair<uint32_t, uint32_t>> explicitPadding;
        std::optional<uint32_t> groups;
        std::optional<bool> hasBias;
        std::optional<DataType> computeDataType;
        std::shared_ptr<Initializer> weightsInitializer;
        std::shared_ptr<Initializer> biasesInitializer;
        std::shared_ptr<Activation> activation;
        bool activationExplicitlyRemoved = false;
        std::shared_ptr<Optimizer> weightsOptimizer;
        std::shared_ptr<Optimizer> biasesOptimizer;
        std::optional<float> dropProportion;
        std::optional<bool> useBatchNormalization;
        std::optional<double> batchNormExponentialRunningAverageFactor;
        std::optional<double> batchNormEpsilon;
        std::optional<ThorImplementation::Expression> epilogue;
        std::vector<std::pair<std::string, Tensor>> epilogueInputBindings;

        [[nodiscard]] uint32_t rank() const { return static_cast<uint32_t>(filter.size()); }
        [[nodiscard]] std::vector<std::string> epilogueAuxInputNames() const {
            std::vector<std::string> names;
            names.reserve(epilogueInputBindings.size());
            for (const auto &[name, tensor] : epilogueInputBindings) {
                (void)tensor;
                names.push_back(name);
            }
            return names;
        }
    };

    ~ConvolutionTransposeNd() override = default;

    [[nodiscard]] uint32_t getRank() const { return static_cast<uint32_t>(axes.size()); }
    [[nodiscard]] const std::vector<Axis> &getAxes() const { return axes; }
    [[nodiscard]] uint32_t getNumOutputChannels() const { return numOutputChannels; }
    [[nodiscard]] uint32_t getGroups() const { return groups; }
    [[nodiscard]] ConvolutionPaddingMode getPaddingMode() const { return paddingMode; }
    [[nodiscard]] bool getHasBias() const { return hasBias; }
    [[nodiscard]] DataType getComputeDataType() const { return computeDataType; }

    // An axis's output extent (the formula above); 0 where the paddings leave nothing.
    [[nodiscard]] static uint64_t computeOutputDimension(uint64_t inputSize, const Axis &axis);
    // samePadding() along an axis of this filter, stride and dilation: the pre and post padding of a convolution's
    // samePadding(), and the output padding where the dilated filter is shorter than the stride.
    static void resolveSamePadding(Axis &axis);

    nlohmann::json serialize(thor_file::TarWriter &archiveWriter,
                             Stream stream,
                             bool saveOptimizerState,
                             ThorImplementation::StampedNetwork &stampedNetwork) const override;
    nlohmann::json architectureJson() const override;

    // The epilogue: an expression of the layer's value (after the bias and the activation), and of auxiliary inputs
    // bound to tensors of the output's shape. The three ranks share its names.
    static const char *epilogueInputName() { return "__convolution_transpose_epilogue_input"; }
    static const char *epilogueOutputName() { return "__convolution_transpose_epilogue_output"; }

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
        const ThorImplementation::Expression &expression, const std::vector<std::string> &auxiliaryInputNames = {}) {
        return LayerEpilogue::makeDefinition(expression, epilogueInputName(), auxiliaryInputNames, epilogueOutputName(), kEpilogueOwner);
    }

    static void validateEpilogueExpression(const ThorImplementation::Expression &expression,
                                           const std::vector<std::string> &auxiliaryInputNames = {}) {
        LayerEpilogue::validateExpression(expression, epilogueInputName(), auxiliaryInputNames, epilogueOutputName(), kEpilogueOwner);
    }

    static void validateEpilogueDefinition(const ThorImplementation::ExpressionDefinition &definition,
                                           const std::vector<std::string> &auxiliaryInputNames = {}) {
        LayerEpilogue::validateDefinition(definition, epilogueInputName(), auxiliaryInputNames, epilogueOutputName(), kEpilogueOwner);
    }

    [[nodiscard]] static ThorImplementation::Expression epilogueExpressionFromDefinition(
        const ThorImplementation::ExpressionDefinition &definition, const std::vector<std::string> &auxiliaryInputNames = {}) {
        return LayerEpilogue::expressionFromDefinition(
            definition, epilogueInputName(), auxiliaryInputNames, epilogueOutputName(), kEpilogueOwner);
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
    ConvolutionTransposeNd() = default;

    // The class of this rank: its name in a saved network, and an empty layer of it.
    [[nodiscard]] virtual const char *serializedLayerType() const = 0;
    [[nodiscard]] virtual std::shared_ptr<ConvolutionTransposeNd> emptyLayerOfThisRank() const = 0;

    // What a builder's build() does: the settings' defaults, the layer's geometry and parameters, and the layer (with
    // batchNormalization() or dropOut(), the layers) added to the network.
    void configure(Settings settings);
    // What a class's deserialize does, on an empty layer of its rank.
    void deserializeFrom(uint32_t rank, std::shared_ptr<thor_file::TarReader> &archiveReader, const nlohmann::json &j, Network *network);

    [[nodiscard]] bool isMultiLayer() const { return useBatchNormalization || dropProportion > 0.0f; }
    void buildSupportLayersAndAddToNetwork(const Settings &settings);

    void preOptimize(Tensor inputTensor, uint64_t batchSize, Stream stream) override {
        (void)inputTensor;
        (void)batchSize;
        (void)stream;
        // The convolution passes are cuDNN Frontend expression graphs: their plans are chosen when the layer is stamped.
    }

    std::shared_ptr<ThorImplementation::Layer> stamp(ThorImplementation::TensorPlacement placement,
                                                     std::shared_ptr<ThorImplementation::Layer> drivingLayer,
                                                     std::shared_ptr<Thor::Layer> drivingApiLayer,
                                                     Thor::Tensor connectingApiTensor,
                                                     const bool inferenceOnly) const override;

    std::vector<Tensor> standaloneLayerFeatureInputs;
    std::vector<Tensor> standaloneLayerFeatureOutputs;

   private:
    template <typename LayerT, typename BuilderT>
    friend class ConvolutionTransposeNdBuilder;

    static constexpr const char *kEpilogueOwner = "ConvolutionTranspose";

    std::vector<Axis> axes;
    uint32_t numOutputChannels = 0;
    uint32_t groups = 1;
    ConvolutionPaddingMode paddingMode = ConvolutionPaddingMode::VALID;
    bool hasBias = false;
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

    std::optional<ThorImplementation::Expression> epilogue;
    std::vector<std::pair<std::string, Tensor>> epilogueInputBindings;
    mutable std::optional<ThorImplementation::ExpressionDefinition> serializableEpilogue;

    [[nodiscard]] std::vector<std::string> epilogueAuxInputNames() const;
    [[nodiscard]] std::vector<uint32_t> inputPortIndicesForTensor(Tensor tensor) const;
    // The output's dimensions without the batch, [spatial..., numOutputChannels], for an input of these.
    [[nodiscard]] std::vector<uint64_t> outputDimensions(const std::vector<uint64_t> &inputDimensions) const;

    std::set<uint32_t> connectedInputPortIndices;
    bool emittedFeatureOutputAfterAllInputsConnected = false;
    mutable std::unordered_map<uint64_t, uint32_t> nextInputConnectionCursorByTensorOriginalId;
};

// The options the three ranks' builders share, as Convolution1d's, Convolution2d's and Convolution3d's name them. A
// rank's builder adds its axes' names (filterHeight, verticalStride, ...). featureInput, numOutputChannels and the
// filter's extents are required; everything else has a default.
template <typename LayerT, typename BuilderT>
class ConvolutionTransposeNdBuilder {
   public:
    LayerT build() {
        LayerT layer;
        layer.configure(settings);
        return layer;
    }

    BuilderT &network(Network &network) {
        THOR_THROW_IF_FALSE(!settings.network.has_value());
        settings.network = &network;
        return self();
    }

    // [spatial..., C]: the batch dimension is the network's.
    BuilderT &featureInput(Tensor featureInput) {
        THOR_THROW_IF_FALSE(featureInput.getDimensions().size() == settings.rank() + 1);
        settings.featureInputs.push_back(featureInput);
        if (settings.featureInputs.size() > 1) {
            THOR_THROW_IF_FALSE(settings.featureInputs.back().getDataType() == settings.featureInputs.front().getDataType());
            THOR_THROW_IF_FALSE(settings.featureInputs.back().getDimensions() == settings.featureInputs.front().getDimensions());
        }
        return self();
    }

    BuilderT &numOutputChannels(uint32_t numOutputChannels) { return once(settings.numOutputChannels, numOutputChannels); }

    BuilderT &groups(uint32_t groups) {
        THOR_THROW_IF_FALSE(groups > 0);
        return once(settings.groups, groups);
    }

    BuilderT &validPadding() { return once(settings.paddingMode, ConvolutionPaddingMode::VALID); }
    BuilderT &samePadding() { return once(settings.paddingMode, ConvolutionPaddingMode::SAME_UPPER); }

    BuilderT &hasBias(bool hasBias) { return once(settings.hasBias, hasBias); }

    BuilderT &computeDataType(DataType value) {
        if (value != DataType::FP32 && value != DataType::TF32)
            throw std::invalid_argument("A transposed convolution's computeDataType must be fp32 or tf32.");
        return once(settings.computeDataType, value);
    }

    BuilderT &weightsInitializer(const std::shared_ptr<Initializer> &weightsInitializer) {
        THOR_THROW_IF_FALSE(settings.weightsInitializer == nullptr);
        settings.weightsInitializer = weightsInitializer->clone();
        return self();
    }

    BuilderT &biasInitializer(const std::shared_ptr<Initializer> &biasInitializer) {
        THOR_THROW_IF_FALSE(settings.biasesInitializer == nullptr);
        settings.biasesInitializer = biasInitializer->clone();
        return self();
    }

    // The layer's activation, after the bias (after the normalization, with batchNormalization()). Swish when neither
    // this nor noActivation() is called, as the convolutions'.
    BuilderT &activation(const std::shared_ptr<Activation> &activation) {
        THOR_THROW_IF_FALSE(settings.activation == nullptr);
        THOR_THROW_IF_FALSE(!settings.activationExplicitlyRemoved);
        settings.activation = activation;
        return self();
    }

    BuilderT &noActivation() {
        THOR_THROW_IF_FALSE(!settings.activation);
        settings.activationExplicitlyRemoved = true;
        return self();
    }

    BuilderT &epilogue(const ThorImplementation::Expression &expression) {
        THOR_THROW_IF_FALSE(!settings.epilogue.has_value());
        ConvolutionTransposeNd::validateEpilogueExpression(expression, settings.epilogueAuxInputNames());
        settings.epilogue = expression;
        return self();
    }

    BuilderT &epilogueInput(const std::string &inputName, Tensor tensor) {
        ConvolutionTransposeNd::validateEpilogueAuxInputName(inputName);
        THOR_THROW_IF_FALSE(tensor.isInitialized());
        for (const auto &[existingName, existingTensor] : settings.epilogueInputBindings) {
            (void)existingTensor;
            if (existingName == inputName)
                throw std::invalid_argument("A transposed convolution's epilogue input name is duplicated: " + inputName + ".");
        }
        settings.epilogueInputBindings.emplace_back(inputName, tensor);
        if (settings.epilogue.has_value())
            ConvolutionTransposeNd::validateEpilogueExpression(settings.epilogue.value(), settings.epilogueAuxInputNames());
        return self();
    }

    BuilderT &weightsOptimizer(std::shared_ptr<Optimizer> weightsOptimizer) {
        THOR_THROW_IF_FALSE(settings.weightsOptimizer == nullptr);
        settings.weightsOptimizer = weightsOptimizer;
        return self();
    }

    BuilderT &biasesOptimizer(std::shared_ptr<Optimizer> biasesOptimizer) {
        THOR_THROW_IF_FALSE(settings.biasesOptimizer == nullptr);
        settings.biasesOptimizer = biasesOptimizer;
        return self();
    }

    // The transposed convolution, then BatchNormalization, then the layer's activation (in the normalization's kernels
    // where they can run it). The convolution then has no bias (the normalization's shift is the bias) and no epilogue.
    BuilderT &batchNormalization(std::optional<double> exponentialRunningAverageFactor = std::nullopt,
                                 std::optional<double> epsilon = std::nullopt) {
        THOR_THROW_IF_FALSE(!settings.useBatchNormalization.has_value());
        settings.useBatchNormalization = true;
        settings.batchNormExponentialRunningAverageFactor = exponentialRunningAverageFactor;
        settings.batchNormEpsilon = epsilon;
        return self();
    }

    // A DropOut layer after the layer's output: after the activation (and the BatchNormalization before it).
    BuilderT &dropOut(float dropProportion) { return once(settings.dropProportion, dropProportion); }

   protected:
    explicit ConvolutionTransposeNdBuilder(uint32_t rank) : settings(rank) {}

    BuilderT &self() { return static_cast<BuilderT &>(*this); }

    template <typename ValueT>
    BuilderT &once(std::optional<ValueT> &slot, ValueT value) {
        THOR_THROW_IF_FALSE(!slot.has_value());
        slot = value;
        return self();
    }

    // The named axes' setters: `axis` counts from the layer's outermost.
    BuilderT &filterAlong(uint32_t axis, uint32_t value) { return once(settings.filter.at(axis), value); }
    BuilderT &strideAlong(uint32_t axis, uint32_t value) {
        THOR_THROW_IF_FALSE(value != 0);
        return once(settings.stride.at(axis), value);
    }
    BuilderT &dilationAlong(uint32_t axis, uint32_t value) {
        THOR_THROW_IF_FALSE(value != 0);
        return once(settings.dilation.at(axis), value);
    }
    BuilderT &outputPaddingAlong(uint32_t axis, uint32_t value) { return once(settings.outputPadding.at(axis), value); }
    // Every axis's (pre, post), the outermost first.
    BuilderT &explicitPadding(std::vector<std::pair<uint32_t, uint32_t>> padding) {
        THOR_THROW_IF_FALSE(padding.size() == settings.rank());
        settings.explicitPadding = std::move(padding);
        return once(settings.paddingMode, ConvolutionPaddingMode::EXPLICIT);
    }

    ConvolutionTransposeNd::Settings settings;
};

}  // namespace Thor

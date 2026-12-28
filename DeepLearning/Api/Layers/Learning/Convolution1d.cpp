#include "DeepLearning/Api/Layers/Learning/Convolution1d.h"
#include "DeepLearning/Api/Layers/Learning/ConvolutionEnd.h"
#include "DeepLearning/Api/Layers/Utility/BatchNormalization.h"
#include "DeepLearning/Api/Layers/Utility/DropOut.h"

#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/RaggedCustomLayer.h"
#include "DeepLearning/Api/Layers/Utility/SegmentedPrimitivePlacement.h"
#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Expression/ConvNdLayerContest.h"
#include "Utilities/Expression/DirectConv1dEpilogue.h"
#include "Utilities/Expression/DirectConv1dSource.h"
#include "Utilities/Expression/DirectConvNdStage.h"
#include "Utilities/Expression/RaggedExpression.h"

#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace std;
using json = nlohmann::json;

namespace Thor {
namespace {

const char *paddingModeName(Convolution1dPaddingMode mode) {
    switch (mode) {
        case Convolution1dPaddingMode::VALID:
            return "valid";
        case Convolution1dPaddingMode::SAME_UPPER:
            return "same_upper";
        case Convolution1dPaddingMode::CAUSAL:
            return "causal";
        case Convolution1dPaddingMode::EXPLICIT:
            return "explicit";
    }
    throw runtime_error("Unknown Convolution1d padding mode.");
}

Convolution1dPaddingMode paddingModeFromName(const string &name) {
    if (name == "valid")
        return Convolution1dPaddingMode::VALID;
    if (name == "same_upper")
        return Convolution1dPaddingMode::SAME_UPPER;
    if (name == "causal")
        return Convolution1dPaddingMode::CAUSAL;
    if (name == "explicit")
        return Convolution1dPaddingMode::EXPLICIT;
    throw runtime_error("Unknown Convolution1d padding_mode: " + name);
}

ThorImplementation::ConvolutionSpatial1d resolveSpatial(Convolution1dPaddingMode mode,
                                                         uint64_t inputWidth,
                                                         uint32_t filterWidth,
                                                         uint32_t stride,
                                                         uint32_t dilation,
                                                         uint32_t explicitLeft,
                                                         uint32_t explicitRight) {
    switch (mode) {
        case Convolution1dPaddingMode::VALID:
            return ThorImplementation::ConvolutionSpatial1d::valid(static_cast<int32_t>(stride), static_cast<int32_t>(dilation));
        case Convolution1dPaddingMode::SAME_UPPER:
            return ThorImplementation::ConvolutionSpatial1d::sameUpper(
                inputWidth, filterWidth, static_cast<int32_t>(stride), static_cast<int32_t>(dilation));
        case Convolution1dPaddingMode::CAUSAL:
            return ThorImplementation::ConvolutionSpatial1d::causal(
                filterWidth, static_cast<int32_t>(stride), static_cast<int32_t>(dilation));
        case Convolution1dPaddingMode::EXPLICIT:
            return ThorImplementation::ConvolutionSpatial1d::explicitPadding(static_cast<int32_t>(explicitLeft),
                                                                               static_cast<int32_t>(explicitRight),
                                                                               static_cast<int32_t>(stride),
                                                                               static_cast<int32_t>(dilation));
    }
    throw runtime_error("Unknown Convolution1d padding mode.");
}

ThorImplementation::DynamicExpression buildConvolution1dExpression(
    bool hasBias,
    uint32_t groups,
    ThorImplementation::ConvolutionSpatial1d spatial,
    ThorImplementation::DataType computeDataType,
    ThorImplementation::TensorPlacement placement,
    shared_ptr<Thor::Activation> activation,
    optional<ThorImplementation::Expression> epilogue,
    vector<string> epilogueAuxInputNames,
    optional<ThorImplementation::Expression> directEpilogue,
    ConvolutionDirectKernels directNdKernels,
    bool inferenceOnly) {
    using ImplDataType = ThorImplementation::DataType;
    using ThorImplementation::DynamicExpression;
    using ThorImplementation::DynamicExpressionBuild;
    using ThorImplementation::Expression;
    using ThorImplementation::FusedEquation;
    using ThorImplementation::Tensor;

    vector<string> expectedInputNames = {"feature_input"};
    expectedInputNames.insert(expectedInputNames.end(), epilogueAuxInputNames.begin(), epilogueAuxInputNames.end());
    expectedInputNames.push_back("weights");
    if (hasBias)
        expectedInputNames.push_back("biases");

    return DynamicExpression(std::move(expectedInputNames),
                             {"feature_output"},
                             [hasBias,
                              groups,
                              spatial,
                              computeDataType,
                              placement,
                              activation = std::move(activation),
                              epilogue,
                              epilogueAuxInputNames = std::move(epilogueAuxInputNames),
                              directEpilogue = std::move(directEpilogue),
                              directNdKernels = std::move(directNdKernels),
                              inferenceOnly](
                                 const DynamicExpression::TensorMap &inputs,
                                 const DynamicExpression::TensorMap &outputs,
                                 Stream &stream) -> DynamicExpressionBuild {
        const Tensor &featureInputTensor = inputs.at("feature_input");
        const Tensor &wTensor = inputs.at("weights");
        // Channels last: feature_input [N, W, C], weights [K, R, C / groups], feature_output [N, W_out, K].
        if (featureInputTensor.getDimensions().size() != 3)
            throw runtime_error("Convolution1d expects feature_input to be 3D [N, W, C] (channels last).");
        if (wTensor.getDimensions().size() != 3)
            throw runtime_error("Convolution1d expects weights to be 3D [K, R, C / groups] (channels last).");
        if (groups == 0 || featureInputTensor.getDimensions()[2] != wTensor.getDimensions()[2] * groups ||
            wTensor.getDimensions()[0] % groups != 0)
            throw runtime_error("Convolution1d grouped channel geometry is invalid.");
        THOR_THROW_IF_FALSE(featureInputTensor.getPlacement() == placement);
        THOR_THROW_IF_FALSE(wTensor.getPlacement() == placement);

        const uint64_t expectedOutputWidth =
            spatial.outputWidth(featureInputTensor.getDimensions()[1], wTensor.getDimensions()[1]);

        optional<ImplDataType> featureOutputDType = nullopt;
        if (outputs.contains("feature_output")) {
            const Tensor &featureOutputTensor = outputs.at("feature_output");
            if (featureOutputTensor.getDimensions().size() != 3)
                throw runtime_error("Convolution1d expects feature_output to be 3D [N, W_out, K] (channels last).");
            if (featureOutputTensor.getDimensions()[0] != featureInputTensor.getDimensions()[0] ||
                featureOutputTensor.getDimensions()[1] != expectedOutputWidth ||
                featureOutputTensor.getDimensions()[2] != wTensor.getDimensions()[0]) {
                throw runtime_error("Convolution1d feature_output shape does not match the implied convolution output shape.");
            }
            THOR_THROW_IF_FALSE(featureOutputTensor.getPlacement() == placement);
            featureOutputDType = featureOutputTensor.getDescriptor().getDataType();
        }

        const ImplDataType weightsDType = wTensor.getDescriptor().getDataType();
        auto fin = Expression::input("feature_input");
        auto w = Expression::input("weights", weightsDType, weightsDType, convolutionParameterGradientDataType(weightsDType));

        optional<Expression> b = nullopt;
        if (hasBias) {
            const Tensor &bTensor = inputs.at("biases");
            if (bTensor.getDimensions().size() != 1)
                throw runtime_error("Convolution1d expects biases to be 1D [K].");
            if (bTensor.getDimensions()[0] != wTensor.getDimensions()[0])
                throw runtime_error("Convolution1d bias size must match number of output channels.");
            const ImplDataType biasDType = bTensor.getDescriptor().getDataType();
            b = Expression::input("biases", biasDType, biasDType, convolutionParameterGradientDataType(biasDType));
        }

        const auto built = [&](const ThorImplementation::PhysicalOutputs &layerOutputs) {
            return DynamicExpressionBuild{
                make_shared<FusedEquation>(FusedEquation::compile(layerOutputs, placement.getDeviceNum())),
                inputs,
                {},
                outputs,
                {},
            };
        };
        if (directEpilogue.has_value()) {
            // Depthwise within the direct kernels' rule: one direct launch per direction, the bias and the epilogue in
            // it (no auxiliary inputs here).
            Expression fout = Expression::directConv1d(
                fin, w, b, wTensor.getDimensions()[1], spatial, groups, directEpilogue.value(), featureOutputDType);
            return built(Expression::outputs({{"feature_output", fout}}).physicalOutputs());
        }

        // The N-d direct kernels' expression, where they are the layer's engine or a candidate for it (groups of several
        // channels; DIRECT_CONVND at rank 1): one stage a direction, the bias and the epilogue in the forward's launch.
        using ThorImplementation::ConvNdLayerChoice;
        using ThorImplementation::ConvNdLayerEngine;
        const auto &[directNdEpilogue, directNdChoice, inputGradient] = directNdKernels.route();
        optional<ThorImplementation::PhysicalOutputs> directNdOutputs;
        if (directNdEpilogue.has_value()) {
            const Expression direct =
                Expression::directConvNd1d(fin, w, b, spatial, groups, directNdEpilogue.value(), featureOutputDType);
            directNdOutputs = Expression::outputs({{"feature_output", direct}}).physicalOutputs();
            if (directNdChoice == ConvNdLayerChoice::DIRECT)
                return built(directNdOutputs.value());
        }

        Expression fout = Expression::conv1d(fin, w, spatial, computeDataType, featureOutputDType, groups);
        if (b.has_value())
            fout = fout + b->unsqueeze({0, 1});

        if (activation != nullptr)
            fout = activation->toExpression(fout);

        for (const string &auxInputName : epilogueAuxInputNames) {
            const Tensor &auxTensor = inputs.at(auxInputName);
            const vector<uint64_t> expectedAuxShape = {
                featureInputTensor.getDimensions()[0], expectedOutputWidth, wTensor.getDimensions()[0]};
            if (auxTensor.getDimensions() != expectedAuxShape) {
                throw runtime_error("Convolution1d epilogue auxiliary input '" + auxInputName +
                                    "' shape must match the convolution feature output shape.");
            }
            if (featureOutputDType.has_value() && auxTensor.getDescriptor().getDataType() != featureOutputDType.value()) {
                throw runtime_error("Convolution1d epilogue auxiliary input '" + auxInputName +
                                    "' dtype must match the convolution feature output dtype.");
            }
            THOR_THROW_IF_FALSE(auxTensor.getPlacement() == placement);
        }
        if (epilogue.has_value())
            fout = Convolution1d::applyEpilogue(fout, epilogue.value());
        if (featureOutputDType.has_value())
            fout = fout.withOutputDType(featureOutputDType.value());

        auto expressionOutputs = Expression::outputs({{"feature_output", fout}});

        if (directNdOutputs.has_value()) {
            // As Convolution2d's layer: each direction on whichever of the two is the faster on these operands, timed
            // once a configuration (an inference layer its forward, a training layer its backward too:
            // ConvNdLayerContest.h), or cuDNN's forward with the kernels' backward by setting.
            ConvNdLayerEngine forwardEngine = ConvNdLayerEngine::CUDNN, backwardEngine = ConvNdLayerEngine::DIRECT;
            if (directNdChoice != ConvNdLayerChoice::MIXED) {
                const string configuration =
                    "compute=" + to_string(static_cast<int>(computeDataType)) + ",output=" +
                    (featureOutputDType.has_value() ? to_string(static_cast<int>(featureOutputDType.value())) : string("-"));
                // The layer's backward is the gradient of its input, then of its parameters in their order.
                std::vector<std::string> parameterOrder = {"weights"};
                if (inputs.contains("biases")) parameterOrder.push_back("biases");
                const ThorImplementation::ConvNdLayerContestResult contest = ThorImplementation::convNdLayerContest(
                    directNdOutputs.value(), expressionOutputs.physicalOutputs(), inputs, "feature_input", parameterOrder, "feature_output",
                    configuration, !inferenceOnly, inputGradient, stream);
                forwardEngine = contest.forward;
                backwardEngine = contest.backward;
            }
            if (forwardEngine == ConvNdLayerEngine::DIRECT)
                return built(directNdOutputs.value());
            // cuDNN's forward with the direct kernels' backward: the direct convolution, its value the library's
            // expression above. An inference layer has no backward: cuDNN's forward is the library's expression.
            if (!inferenceOnly && backwardEngine == ConvNdLayerEngine::DIRECT) {
                const Expression convolution =
                    Expression::directConvNd1d(fin, w, b, spatial, groups, directNdEpilogue.value(), featureOutputDType, fout);
                return built(Expression::outputs({{"feature_output", convolution}}).physicalOutputs());
            }
        }

        return built(expressionOutputs.physicalOutputs());
    });
}

bool supportedRaggedConvolutionStorageType(ThorImplementation::DataType dataType) {
    using ThorImplementation::DataType;
    return dataType == DataType::FP16 || dataType == DataType::BF16 || dataType == DataType::FP32;
}

ThorImplementation::DynamicExpression buildRaggedConvolution1dExpression(
    bool hasBias,
    uint32_t groups,
    uint32_t filterWidth,
    uint32_t dilation,
    DataType computeDataType,
    const RaggedTensor &featureInput,
    const RaggedTensor &featureOutput,
    uint64_t placementBatchSize,
    shared_ptr<Thor::Activation> activation,
    uint32_t prePadding,
    optional<ThorImplementation::Expression> directEpilogue,
    bool mixingGemm,
    optional<ThorImplementation::Expression> mixingEpilogue) {
    using ThorImplementation::DataType;
    using ThorImplementation::DynamicExpression;
    using ThorImplementation::Expression;
    using ThorImplementation::ExpressionDefinition;
    using ThorImplementation::RaggedExpression;

    const DataType storageDType = featureInput.getValuesDataType();
    RaggedExpression input =
        RaggedExpression::input("feature_input", "feature_offsets", featureInput.getDescriptorForPlacement(placementBatchSize));
    Expression filter = Expression::input("weights", storageDType, storageDType, convolutionParameterGradientDataType(storageDType));
    optional<Expression> bias = nullopt;
    if (hasBias)
        bias = Expression::input("biases", storageDType, storageDType, convolutionParameterGradientDataType(storageDType));
    const uint64_t outputChannels = featureOutput.getTrailingDimensions().front();
    RaggedExpression output = input;
    if (directEpilogue.has_value()) {
        // Rule T: the direct kernel along each row (causal or same), the bias and the epilogue in the same launch.
        output = input.directConv1d(
            filter, bias, outputChannels, filterWidth, dilation, prePadding, groups, directEpilogue.value(), storageDType);
    } else if (mixingGemm) {
        // Channel mixing: one GEMM on the packed values into tap planes (the weights are [C_in, R * C_out / groups], as
        // it reads them; with groups it is a GEMM by column group, each group's channels into its own outputs), then
        // the fold along each row with the bias and a pointwise activation in its launch. FP32 storage computes on TF32
        // tensor cores, as a convolution's FP32 compute may; the 16-bit dtypes on their own.
        (void)computeDataType;
        const optional<DataType> gemmCompute = storageDType == DataType::FP32 ? optional<DataType>(DataType::TF32) : nullopt;
        output = input.mixConv1d(
            filter, bias, outputChannels, filterWidth, dilation, prePadding, mixingEpilogue, gemmCompute, storageDType, groups);
        if (!mixingEpilogue.has_value() && activation != nullptr)
            output = activation->toRaggedExpression(output);
    } else {
        // The layer refuses at build what neither engine takes; there is no padded library path behind them.
        throw runtime_error("Ragged Convolution1d runs on the direct kernels or on the GEMM and fold; this layer is neither's.");
    }

    if (output.getDescriptor() != featureOutput.getDescriptorForPlacement(placementBatchSize)) {
        throw runtime_error("Ragged Convolution1d expression output descriptor does not match its API output.");
    }

    ExpressionDefinition definition =
        ExpressionDefinition::fromOutputs(Expression::outputs({{"feature_output", output.getValues()}}));
    return DynamicExpression::fromExpressionDefinition(definition);
}

}  // namespace

Convolution1d Convolution1d::Builder::build() {
    THOR_THROW_IF_FALSE(_network.has_value());
    if (!_featureInput.has_value())
        throw invalid_argument("Convolution1d requires a feature input.");
    if (!_numOutputChannels.has_value())
        throw invalid_argument("Convolution1d requires numOutputChannels.");
    if (!_filterWidth.has_value())
        throw invalid_argument("Convolution1d requires filterWidth.");
    if (!_epilogue.has_value() && !_epilogueInputBindings.empty())
        throw invalid_argument("Convolution1d epilogue_inputs were provided without an epilogue expression.");
    if (_useBatchNormalization.value_or(false) || _dropProportion.value_or(0.0f) > 0.0f)
        return buildWithSupportLayers();

    Convolution1d convolution1d(_epilogue, _epilogueInputBindings);
    convolution1d.featureInputs = {_featureInput.value()};
    convolution1d.raggedFeatureInput = _raggedFeatureInput;
    convolution1d.numOutputChannels = _numOutputChannels.value();
    convolution1d.filterWidth = _filterWidth.value();
    convolution1d.groups = _groups.value_or(1);
    convolution1d.paddingMode = _paddingMode.value_or(Convolution1dPaddingMode::VALID);
    convolution1d.hasBias = _hasBias.value_or(false);
    convolution1d.computeDataType = _computeDataType.value_or(DataType::FP32);
    convolution1d.weightsInitializer = _weightsInitializer != nullptr ? _weightsInitializer->clone() : Glorot::Builder().build();
    convolution1d.biasInitializer = _biasesInitializer != nullptr ? _biasesInitializer->clone() : defaultBiasInitializer();
    if (_activation != nullptr)
        convolution1d.activation = _activation;
    else if (!_activationExplicitlyRemoved)
        // Swish by default (the owner, 18 Dec): smooth, and no unit goes dead, where a ReLU unit that is negative for
        // every input stops learning. Its derivative is not its result's, so a training layer keeps its pre-activation
        // or sums it again, as GELU's does (plans/Thor_Convolution_Performance_Log100). The same default as
        // Convolution2d and Convolution3d.
        convolution1d.activation = Swish::Builder().build();
    convolution1d.weightsOptimizer = _weightsOptimizer;
    convolution1d.biasesOptimizer = _biasesOptimizer;

    // Channels last. The convolved axis: W of a dense [W, C] input, the max values per row (M) of a ragged [M, C] input.
    const Tensor &input = convolution1d.featureInputs.front();
    const vector<uint64_t> inputDimensions = input.getDimensions();
    if (inputDimensions.size() != 2) {
        throw invalid_argument(convolution1d.raggedFeatureInput.has_value()
                                   ? "Convolution1d ragged feature_input values must be [M, channels]."
                                   : "Convolution1d feature_input must be a 2D [W, C] tensor (channels last, no batch dimension).");
    }
    const uint64_t sequenceWidth = inputDimensions[0];
    convolution1d.spatial = resolveSpatial(convolution1d.paddingMode,
                                           sequenceWidth,
                                           convolution1d.filterWidth,
                                           _stride.value_or(1),
                                           _dilation.value_or(1),
                                           _paddingLeft.value_or(0),
                                           _paddingRight.value_or(0));
    convolution1d.validate();

    const DataType dataType = input.getDataType();
    ParameterSpecification::Builder weightsParameterBuilder;
    weightsParameterBuilder.name("weights")
        .shape(convolution1d.getWeightsShape())
        .dtype(dataType)
        .initializer(convolution1d.weightsInitializer)
        .trainable(true);
    if (convolution1d.weightsOptimizer != nullptr)
        weightsParameterBuilder.optimizer(convolution1d.weightsOptimizer);
    convolution1d.addParameter(make_shared<ParameterSpecification>(weightsParameterBuilder.build()));

    if (convolution1d.hasBias) {
        ParameterSpecification::Builder biasesParameterBuilder;
        biasesParameterBuilder.name("biases")
            .shape({convolution1d.numOutputChannels})
            .dtype(dataType)
            .initializer(convolution1d.biasInitializer)
            .trainable(true);
        if (convolution1d.biasesOptimizer != nullptr)
            biasesParameterBuilder.optimizer(convolution1d.biasesOptimizer);
        convolution1d.addParameter(make_shared<ParameterSpecification>(biasesParameterBuilder.build()));
    }

    const vector<uint64_t> outputDimensions = {
        convolution1d.raggedFeatureInput.has_value() ? sequenceWidth
                                                     : convolution1d.spatial.outputWidth(sequenceWidth, convolution1d.filterWidth),
        convolution1d.numOutputChannels};
    convolution1d.connectFeatureOutput(Tensor(dataType, outputDimensions));
    convolution1d.initialized = true;
    convolution1d.addToNetwork(_network.value());
    return convolution1d;
}

Convolution1d Convolution1d::Builder::buildWithSupportLayers() {
    const bool batchNormalization = _useBatchNormalization.value_or(false);
    if (_raggedFeatureInput.has_value())
        throw invalid_argument("Convolution1d batchNormalization() and dropOut() take a dense input.");
    if (batchNormalization) {
        // The normalization subtracts each channel's mean, so a bias in front of it changes nothing: its shift (beta) is
        // the bias. And it sits between the sums and the activation, where an epilogue would have to run.
        if (_hasBias.value_or(false))
            throw invalid_argument("Convolution1d with batchNormalization() has no bias: the normalization removes it, and its shift is the bias.");
        if (_epilogue.has_value() || !_epilogueInputBindings.empty())
            throw invalid_argument(
                "Convolution1d with batchNormalization() takes no epilogue: the normalization runs between the convolution and its "
                "activation. Apply the epilogue in a layer after it.");
    }
    // The layer's activation: the one given, Swish by default, or none.
    const shared_ptr<Activation> activation =
        _activation != nullptr ? _activation : (_activationExplicitlyRemoved ? nullptr : Swish::Builder().build());

    // The convolution itself, from the same settings: with batch normalization its sums alone (no activation).
    Builder inner = *this;
    inner._useBatchNormalization.reset();
    inner._dropProportion.reset();
    if (batchNormalization) {
        inner._activation = nullptr;
        inner._activationExplicitlyRemoved = true;
    }
    Convolution1d convolution1d = inner.build();
    const Tensor input = convolution1d.featureInputs.front();
    Network *network = _network.value();
    Tensor output = convolution1d.getFeatureOutput().value();

    if (batchNormalization) {
        BatchNormalization::Builder batchNormBuilder;
        batchNormBuilder.network(*network).featureInput(output);
        if (_batchNormExponentialRunningAverageFactor.has_value())
            batchNormBuilder.exponentialRunningAverageFactor(_batchNormExponentialRunningAverageFactor.value());
        if (_batchNormEpsilon.has_value())
            batchNormBuilder.epsilon(_batchNormEpsilon.value());
        // The activation in the normalization's kernels where they run it; else a layer of its own after it.
        const bool fused = activation != nullptr && BatchNormalization::takesActivation(activation);
        if (fused)
            batchNormBuilder.activation(dynamic_pointer_cast<Activation>(activation->clone()));
        output = batchNormBuilder.build().getFeatureOutput().value();
        if (activation != nullptr && !fused)
            output = activation->addToNetwork(output, network);
    }
    if (_dropProportion.value_or(0.0f) > 0.0f)
        output = DropOut::Builder().network(*network).dropProportion(_dropProportion.value()).featureInput(output).build().getFeatureOutput().value();

    // The layer the user holds: the convolution's id, the last stage's output (the network holds the single layers).
    convolution1d.featureOutputs = {output};
    convolution1d.outputTensorFromInputTensor.clear();
    convolution1d.inputTensorFromOutputTensor.clear();
    convolution1d.outputTensorFromInputTensor[input] = output;
    convolution1d.inputTensorFromOutputTensor[output] = input;
    return convolution1d;
}

void Convolution1d::validate() const {
    // First: the engine rules below build the activation's expression, which a shape-changing activation cannot give.
    Activation::requireLearningLayerFusion(activation, "Convolution1d");
    if (featureInputs.size() != 1)
        throw invalid_argument("Convolution1d requires exactly one feature input.");
    if (numOutputChannels == 0 || filterWidth == 0 || groups == 0)
        throw invalid_argument("Convolution1d numOutputChannels, filterWidth and groups must be positive.");
    const Tensor &input = featureInputs.front();
    const vector<uint64_t> inputDimensions = input.getDimensions();
    if (inputDimensions.size() != 2) {
        throw invalid_argument(raggedFeatureInput.has_value()
                                   ? "Convolution1d ragged feature_input values must be [M, channels]."
                                   : "Convolution1d feature_input must be a 2D [W, C] tensor (channels last, no batch dimension).");
    }
    const uint64_t inputChannels = inputDimensions[1];
    if (inputChannels % groups != 0 || numOutputChannels % groups != 0)
        throw invalid_argument("Convolution1d requires input and output channels divisible by groups.");
    if (computeDataType != DataType::FP32 && computeDataType != DataType::TF32)
        throw invalid_argument("Convolution1d computeDataType must be fp32 or tf32.");
    if (computeDataType == DataType::TF32 && input.getDataType() != DataType::FP32)
        throw invalid_argument("Convolution1d TF32 compute requires FP32 input/weights/output storage.");

    if (raggedFeatureInput.has_value()) {
        if (raggedFeatureInput->getValues() != input)
            throw invalid_argument("Convolution1d ragged feature_input values do not match its feature input.");
        if (spatial.stride != 1)
            throw invalid_argument("Convolution1d(RaggedTensor) currently supports only stride=1.");
        if (paddingMode != Convolution1dPaddingMode::CAUSAL &&
            (paddingMode != Convolution1dPaddingMode::SAME_UPPER || (!usesDirectKernel() && !usesMixingGemm()))) {
            throw invalid_argument(
                "Convolution1d(RaggedTensor) supports causal padding, and same padding for channel-mixing convolutions "
                "(every group count but depthwise) and for depthwise convolutions (groups equal to the input and output "
                "channels) with a pointwise activation.");
        }
        if (epilogue.has_value() || !epilogueInputBindings.empty())
            throw invalid_argument("Convolution1d(RaggedTensor) does not support the dense Convolution1d custom epilogue surface.");
        if (activation != nullptr && !activation->supportsRaggedLearningLayerFusion())
            throw invalid_argument("Convolution1d(RaggedTensor) requires an activation that supports ragged learning-layer fusion.");
        if (!supportedRaggedConvolutionStorageType(input.getDataType()))
            throw invalid_argument("Convolution1d(RaggedTensor) currently supports FP16, BF16, and FP32 values/weights/output storage only.");
        // A ragged convolution runs on Thor's own kernels, whose cost follows the active values: the direct kernels
        // (depthwise) or the GEMM and fold (every other group count). What neither takes is refused here.
        if (!usesDirectKernel() && !usesMixingGemm()) {
            throw invalid_argument(
                "Convolution1d(RaggedTensor) supports filters of up to 4096 taps and dilations of up to 1048576 (2^20), and "
                "a depthwise convolution (groups equal to the input and output channels) takes a pointwise activation.");
        }
    } else {
        (void)spatial.outputWidth(inputDimensions[0], filterWidth);
    }
    if (epilogue.has_value())
        validateEpilogueExpression(epilogue.value(), epilogueAuxInputNames());
}

bool Convolution1d::foldsNextLayerAtInference(const Layer &next) const {
    const bool nothingBetween =
        !raggedFeatureInput.has_value() && activation == nullptr && !epilogue.has_value() && epilogueInputBindings.empty();
    return convolutionFoldsAtInference(next, featureInputs, featureOutputs, nothingBetween);
}

optional<ThorImplementation::Expression> Convolution1d::directKernelEpilogue() const { return directKernelEpilogue(activation); }

optional<ThorImplementation::Expression> Convolution1d::directKernelEpilogue(const shared_ptr<Activation> &ofActivation) const {
    using ThorImplementation::Expression;
    namespace Direct = ThorImplementation::DirectConv1d;
    if (featureInputs.size() != 1 || !epilogueInputBindings.empty())
        return nullopt;
    if (ofActivation != nullptr && !ofActivation->supportsLearningLayerFusion())
        return nullopt;  // validate() refuses it
    const Tensor &input = featureInputs.front();
    const vector<uint64_t> dimensions = input.getDimensions();
    if (dimensions.size() != 2)
        return nullopt;
    const bool ragged = raggedFeatureInput.has_value();
    const uint64_t channels = dimensions[1];  // input channels
    const DataType dtype = input.getDataType();
    if (dtype != DataType::FP16 && dtype != DataType::BF16 && dtype != DataType::FP32)
        return nullopt;
    if (groups == 0 || channels % groups != 0 || numOutputChannels % groups != 0 || channels > (1ULL << 31))
        return nullopt;
    // The kernels' limits (DirectConv1dSource.cpp): depthwise, with at most a dilated filter's reach of padding on
    // either side. A filter past the taps a strand holds runs on the wide kernels, as wide as a fold goes.
    if (filterWidth == 0 || filterWidth > Direct::kMaxWideKernelWidth || spatial.stride < 1 || spatial.stride > (1 << 16) ||
        spatial.dilation < 1 || spatial.dilation > (1 << 20) || spatial.pre_padding < 0 || spatial.post_padding < 0)
        return nullopt;
    const uint64_t reach = static_cast<uint64_t>(spatial.dilation) * (filterWidth - 1);
    if (static_cast<uint64_t>(spatial.pre_padding) > reach || static_cast<uint64_t>(spatial.post_padding) > reach)
        return nullopt;
    if (groups != channels || numOutputChannels != channels)
        return nullopt;
    if (!ragged) {
        // Dense: at stride 1 with a padding that keeps the width (causal or same), N uniform rows of W values to the
        // same kernels or the dense channels-last ones; at another stride or padding the dense ones, up to the taps
        // their backward holds and where the stride and the dilation share no factor. Every other dense convolution is
        // cuDNN's.
        uint64_t outputWidth = 0;
        try {
            outputWidth = spatial.outputWidth(dimensions[0], filterWidth);
        } catch (const exception &) {
            return nullopt;  // the filter does not fit the padded row: validate() refuses it
        }
        if (!Direct::denseDepthwiseCovers(filterWidth, static_cast<uint64_t>(spatial.stride), static_cast<uint64_t>(spatial.dilation),
                                          outputWidth == dimensions[0]))
            return nullopt;
    }

    const Expression z = Expression::input(ThorImplementation::kDirectConv1dEpilogueInput);
    Expression result = ofActivation != nullptr ? ofActivation->toExpression(z) : z;
    if (epilogue.has_value())
        result = applyEpilogue(result, epilogue.value());
    try {
        (void)ThorImplementation::directConv1dEpilogueJson(result);
    } catch (const exception &) {
        return nullopt;  // not pointwise in z alone (a reduction or shape-changing activation, say)
    }
    return result;
}

bool Convolution1d::contestsDirectKernel() const {
    ThorImplementation::ConvNdLayerChoice choice = ThorImplementation::ConvNdLayerChoice::CUDNN;
    return directConvNdEpilogue(&choice).has_value() && choice == ThorImplementation::ConvNdLayerChoice::CONTEST;
}

optional<ThorImplementation::Expression> Convolution1d::directConvNdEpilogue(ThorImplementation::ConvNdLayerChoice *choice) const {
    return directConvNdEpilogue(choice, activation, hasBias, /*inputGradient=*/true);
}

optional<ThorImplementation::Expression> Convolution1d::directConvNdEpilogue(ThorImplementation::ConvNdLayerChoice *choice,
                                                                             const shared_ptr<Activation> &ofActivation,
                                                                             bool withBias,
                                                                             bool inputGradient) const {
    using ThorImplementation::ConvNdLayerChoice;
    using ThorImplementation::Expression;
    if (choice != nullptr)
        *choice = ConvNdLayerChoice::CUDNN;
    // Dense, and not DirectConv1d's: those kernels come first (depthwise within their rule).
    if (raggedFeatureInput.has_value() || featureInputs.size() != 1 || !epilogueInputBindings.empty() ||
        directKernelEpilogue(ofActivation).has_value())
        return nullopt;
    if (ofActivation != nullptr && !ofActivation->supportsLearningLayerFusion())
        return nullopt;  // validate() refuses it
    const Tensor &input = featureInputs.front();
    if (input.getDimensions().size() != 2 || filterWidth == 0)
        return nullopt;
    const Expression z = Expression::input(ThorImplementation::kDirectConv1dEpilogueInput);
    Expression result = ofActivation != nullptr ? ofActivation->toExpression(z) : z;
    if (epilogue.has_value())
        result = applyEpilogue(result, epilogue.value());
    // Where the N-d kernels cover the layer's forward and every gradient, by the layers' setting: by the rule the
    // faster of the two, a direction, when the layer is placed.
    const ConvNdLayerChoice chosen = ThorImplementation::directConvNdLayerChoice(
        input.getDimensions(), {filterWidth}, spatial.asRank3(), groups, numOutputChannels, input.getDataType(), withBias, result, inputGradient);
    if (choice != nullptr)
        *choice = chosen;
    if (chosen == ConvNdLayerChoice::CUDNN)
        return nullopt;
    return result;
}

optional<ThorImplementation::Expression> Convolution1d::pointwiseActivationEpilogue() const {
    using ThorImplementation::Expression;
    const Expression z = Expression::input(ThorImplementation::kDirectConv1dEpilogueInput);
    if (activation == nullptr)
        return z;
    try {
        const Expression result = activation->toExpression(z);
        (void)ThorImplementation::directConv1dEpilogueJson(result);
        return result;
    } catch (const exception &) {
        return nullopt;  // not pointwise in z alone: it runs after the fold
    }
}

bool Convolution1d::usesMixingGemm() const {
    namespace Direct = ThorImplementation::DirectConv1d;
    if (!raggedFeatureInput.has_value() || featureInputs.size() != 1 || groups == 0 || epilogue.has_value() ||
        !epilogueInputBindings.empty())
        return false;
    const Tensor &input = featureInputs.front();
    const vector<uint64_t> dimensions = input.getDimensions();
    if (dimensions.size() != 2 || dimensions[1] == 0 || numOutputChannels == 0)
        return false;
    // Every group count mixes its groups' channels with a GEMM by group, but depthwise: one channel a group is the
    // direct kernels', at every filter width.
    if (dimensions[1] % groups != 0 || numOutputChannels % groups != 0)
        return false;
    if (groups != 1 && groups == dimensions[1] && numOutputChannels == dimensions[1])
        return false;
    if (!supportedRaggedConvolutionStorageType(input.getDataType()))
        return false;
    // The fold's limits (DirectConv1dSource.cpp: it holds no filter taps, so its filters go past the direct kernels' 64
    // taps), and a filter the GEMM can address.
    if (filterWidth == 0 || filterWidth > Direct::kMaxFoldKernelWidth || spatial.stride != 1 || spatial.dilation < 1 ||
        spatial.dilation > (1 << 20) || spatial.pre_padding < 0 ||
        static_cast<uint64_t>(spatial.pre_padding) > static_cast<uint64_t>(spatial.dilation) * (filterWidth - 1) ||
        numOutputChannels > (1ULL << 31) / filterWidth || dimensions[1] > (1ULL << 31))
        return false;
    // One channel in and out with a pointwise activation is the direct kernels'.
    return !usesDirectKernel();
}

vector<uint64_t> Convolution1d::getWeightsShape() const {
    THOR_THROW_IF_FALSE(featureInputs.size() == 1);
    const vector<uint64_t> dimensions = featureInputs.front().getDimensions();
    THOR_THROW_IF_FALSE(dimensions.size() == 2 && groups != 0);
    const uint64_t inputChannels = dimensions[1];
    if (usesMixingGemm())
        return {inputChannels, static_cast<uint64_t>(filterWidth) * (numOutputChannels / groups)};
    // A ragged depthwise filter is [C, 1, R]; a dense filter is channels last, [K, R, C / groups]. (For a depthwise
    // filter the two are the same bytes.)
    if (raggedFeatureInput.has_value())
        return {numOutputChannels, inputChannels / groups, filterWidth};
    return {numOutputChannels, filterWidth, inputChannels / groups};
}

void Convolution1d::connectFeatureOutput(Tensor featureOutput) {
    const Tensor &input = featureInputs.front();
    const vector<uint64_t> inputDimensions = input.getDimensions();
    const vector<uint64_t> expectedDimensions = {
        raggedFeatureInput.has_value() ? inputDimensions[0] : spatial.outputWidth(inputDimensions[0], filterWidth), numOutputChannels};
    if (featureOutput.getDimensions() != expectedDimensions || featureOutput.getDataType() != input.getDataType())
        throw invalid_argument("Convolution1d feature output shape or dtype does not match its convolution geometry.");

    featureOutputs = {featureOutput};
    if (raggedFeatureInput.has_value())
        raggedFeatureOutput = raggedFeatureInput->withValues(featureOutput);
    outputTensorFromInputTensor[input] = featureOutput;
    inputTensorFromOutputTensor[featureOutput] = input;
    for (const auto &[name, tensor] : epilogueInputBindings) {
        if (tensor.getDataType() != featureOutput.getDataType() || tensor.getDimensions() != featureOutput.getDimensions())
            throw invalid_argument("Convolution1d epilogue input '" + name + "' must match the convolution output shape and dtype.");
        outputTensorFromInputTensor[tensor] = featureOutput;
    }
}

void Convolution1d::validateEpilogueAuxInputName(const string &inputName) {
    if (inputName.empty())
        throw invalid_argument("Convolution1d epilogue auxiliary input name cannot be empty.");
    if (inputName.rfind("__", 0) == 0)
        throw invalid_argument("Convolution1d epilogue auxiliary input names cannot start with __: " + inputName + ".");
    static const set<string> reservedNames = {
        "feature_input", "feature_output", "weights", "biases", epilogueInputName(), epilogueOutputName()};
    if (reservedNames.contains(inputName))
        throw invalid_argument("Convolution1d epilogue auxiliary input name is reserved: " + inputName + ".");
}

vector<string> Convolution1d::epilogueAuxInputNames() const {
    vector<string> names;
    names.reserve(epilogueInputBindings.size());
    for (const auto &[name, tensor] : epilogueInputBindings) {
        (void)tensor;
        names.push_back(name);
    }
    return names;
}

vector<Tensor> Convolution1d::getFeatureInputs() const {
    if (raggedFeatureInput.has_value())
        return {raggedFeatureInput->getValues(), raggedFeatureInput->getRowPartitionToken()};

    vector<Tensor> inputs = featureInputs;
    inputs.reserve(inputs.size() + epilogueInputBindings.size());
    for (const auto &[name, tensor] : epilogueInputBindings) {
        (void)name;
        inputs.push_back(tensor);
    }
    return inputs;
}

vector<uint32_t> Convolution1d::inputPortIndicesForTensor(Tensor tensor) const {
    vector<uint32_t> ports;
    if (raggedFeatureInput.has_value()) {
        if (tensor.getOriginalId() == raggedFeatureInput->getValues().getOriginalId())
            ports.push_back(0);
        if (tensor.getOriginalId() == raggedFeatureInput->getRowPartitionToken().getOriginalId())
            ports.push_back(1);
        return ports;
    }

    if (!featureInputs.empty() && tensor.getOriginalId() == featureInputs[0].getOriginalId())
        ports.push_back(0);
    for (uint32_t i = 0; i < epilogueInputBindings.size(); ++i) {
        if (tensor.getOriginalId() == epilogueInputBindings[i].second.getOriginalId())
            ports.push_back(i + 1);
    }
    return ports;
}

Tensor Convolution1d::getFeatureOutput(Tensor inputTensor) const {
    const auto it = outputTensorFromInputTensor.find(inputTensor);
    if (it == outputTensorFromInputTensor.end())
        throw runtime_error("Tensor is not connected to this Convolution1d layer.");
    return it->second;
}

vector<Tensor> Convolution1d::getOutputsFromInput(Tensor inputTensor) {
    if (raggedFeatureInput.has_value()) {
        if (inputPortIndicesForTensor(inputTensor).empty())
            throw runtime_error("Convolution1d received an unknown ragged input tensor.");
        if (emittedFeatureOutputAfterAllInputsConnected || connectedInputPortIndices.size() != 2)
            return {};
        emittedFeatureOutputAfterAllInputsConnected = true;
        return {featureOutputs[0]};
    }

    if (epilogueInputBindings.empty())
        return {getFeatureOutput(inputTensor)};
    (void)getFeatureOutput(inputTensor);
    if (emittedFeatureOutputAfterAllInputsConnected)
        return {};
    const uint32_t requiredInputPorts = static_cast<uint32_t>(1 + epilogueInputBindings.size());
    if (connectedInputPortIndices.size() != requiredInputPorts)
        return {};
    emittedFeatureOutputAfterAllInputsConnected = true;
    return {featureOutputs[0]};
}

void Convolution1d::informThatInputConnectionMade(Tensor inputTensor) {
    if (raggedFeatureInput.has_value()) {
        const vector<uint32_t> ports = inputPortIndicesForTensor(inputTensor);
        if (ports.empty())
            throw runtime_error("Convolution1d informed of connection for unknown ragged input tensor.");
        uint32_t &cursor = nextTraversalInputCursorByTensorOriginalId[inputTensor.getOriginalId()];
        connectedInputPortIndices.insert(ports[cursor % ports.size()]);
        ++cursor;
        return;
    }

    if (epilogueInputBindings.empty())
        return;
    const vector<uint32_t> ports = inputPortIndicesForTensor(inputTensor);
    if (ports.empty())
        throw runtime_error("Convolution1d informed of connection for unknown input tensor.");
    for (uint32_t port : ports)
        connectedInputPortIndices.insert(port);
}

void Convolution1d::resetGraphTraversalState() {
    connectedInputPortIndices.clear();
    emittedFeatureOutputAfterAllInputsConnected = false;
    nextInputConnectionCursorByTensorOriginalId.clear();
    nextTraversalInputCursorByTensorOriginalId.clear();
}

int Convolution1d::getConnectionType(Tensor connectingTensor) const {
    const vector<uint32_t> inputPorts = inputPortIndicesForTensor(connectingTensor);
    if (!inputPorts.empty()) {
        uint32_t &cursor = nextInputConnectionCursorByTensorOriginalId[connectingTensor.getOriginalId()];
        const uint32_t port = inputPorts[cursor % inputPorts.size()];
        ++cursor;
        return static_cast<int>(port);
    }
    for (uint32_t i = 0; i < featureOutputs.size(); ++i) {
        if (connectingTensor == featureOutputs[i])
            return static_cast<int>(i);
    }
    throw runtime_error("Tensor is not connected to this Convolution1d layer.");
}

shared_ptr<ThorImplementation::Layer> Convolution1d::stamp(ThorImplementation::TensorPlacement placement,
                                                            shared_ptr<ThorImplementation::Layer> drivingLayer,
                                                            shared_ptr<Thor::Layer> drivingApiLayer,
                                                            Thor::Tensor connectingApiTensor,
                                                            const bool inferenceOnly) const {
    (void)drivingLayer;
    (void)drivingApiLayer;
    THOR_THROW_IF_FALSE(initialized);
    if (raggedFeatureInput.has_value())
        THOR_THROW_IF_FALSE(!inputPortIndicesForTensor(connectingApiTensor).empty());
    else
        THOR_THROW_IF_FALSE(outputTensorFromInputTensor.find(connectingApiTensor) != outputTensorFromInputTensor.end());

    vector<shared_ptr<ThorImplementation::PhysicalParameter>> physicalParameters;
    for (const auto &parameter : getParameters()) {
        THOR_THROW_IF_FALSE(parameter != nullptr);
        physicalParameters.push_back(parameter->stamp());
    }

    if (raggedFeatureInput.has_value()) {
        THOR_THROW_IF_FALSE(raggedFeatureOutput.has_value());
        const bool structuralPort = connectingApiTensor == raggedFeatureInput->getRowPartitionToken();
        ThorImplementation::RaggedTensorDescriptor physicalInput;
        if (structuralPort) {
            // Conv1D explicitly requires DEVICE_OFFSETS. On this port, B comes
            // from the actual [B+1] offsets descriptor, not from a packed-values
            // carrier or from serialized model capacity.
            const auto offsets = SegmentedPrimitivePlacementDetail::physicalDescriptorForStamp(
                drivingLayer, "Convolution1d");
            const auto dims = offsets.getDimensions();
            if (offsets.getDataType() != raggedFeatureInput->getOffsetsDataType() ||
                dims.size() != 1 || dims.front() < 2) {
                throw runtime_error("Convolution1d requires a physical [B+1] offsets driver.");
            }
            physicalInput = raggedFeatureInput->getDescriptorForPlacement(dims.front() - 1);
            if (offsets != physicalInput.getOffsetsDescriptor())
                throw runtime_error("Convolution1d physical offsets disagree with runtime placement.");
            if (const auto managed = SegmentedPrimitivePlacementDetail::rowPartitionDescriptorForStamp(drivingLayer);
                managed.has_value() && managed.value() != physicalInput.getRowPartition()) {
                throw runtime_error("Convolution1d managed partition disagrees with runtime placement.");
            }
        } else {
            physicalInput = SegmentedPrimitivePlacementDetail::physicalRaggedDescriptorForStamp(
                raggedFeatureInput.value(), drivingLayer, "Convolution1d");
        }
        const uint64_t placementBatchSize = physicalInput.getBatchSize();
        const uint64_t inputElementsPerValue = raggedFeatureInput->getTrailingDimensions().front();
        const uint64_t outputElementsPerValue = raggedFeatureOutput->getTrailingDimensions().front();
        auto physicalConvolution1d = make_shared<ThorImplementation::RaggedCustomLayer>(
            buildRaggedConvolution1dExpression(hasBias,
                                               groups,
                                               filterWidth,
                                               static_cast<uint32_t>(spatial.dilation),
                                               computeDataType,
                                               raggedFeatureInput.value(),
                                               raggedFeatureOutput.value(),
                                               placementBatchSize,
                                               activation,
                                               static_cast<uint32_t>(spatial.pre_padding),
                                               directKernelEpilogue(),
                                               usesMixingGemm(),
                                               usesMixingGemm() ? pointwiseActivationEpilogue() : nullopt),
            vector<string>{"feature_input", "feature_offsets"},
            vector<string>{"feature_output"},
            placement,
            physicalParameters,
            inferenceOnly,
            physicalInput.getMaxTotalValues(),
            vector<uint64_t>{inputElementsPerValue},
            vector<uint64_t>{outputElementsPerValue},
            vector<uint32_t>{0},
            1,
            getId());
        physicalConvolution1d->setLayerName(getLayerType() + "#" + to_string(getId()));
        return physicalConvolution1d;
    }

    // Its own bias and activation, or those of an inference stamp with the batch normalization after it folded in.
    const ConvolutionEnd end = ConvolutionEnd::of(hasBias, activation, inferenceOnly ? stampFoldPartner_ : nullptr, physicalParameters);
    const ConvolutionDirectKernels directNdKernels(
        [&](ThorImplementation::ConvNdLayerChoice &choice, bool inputGradient) {
            return directConvNdEpilogue(&choice, end.activation, end.hasBias, inputGradient);
        },
        inferenceOnly);
    auto physicalConvolution1d = make_shared<ThorImplementation::CustomLayer>(
        buildConvolution1dExpression(end.hasBias,
                                     groups,
                                     spatial,
                                     computeDataType,
                                     placement,
                                     end.activation,
                                     epilogue,
                                     epilogueAuxInputNames(),
                                     directKernelEpilogue(end.activation),
                                     directNdKernels,
                                     inferenceOnly),
        [&]() {
            vector<string> inputNames = {"feature_input"};
            const vector<string> auxNames = epilogueAuxInputNames();
            inputNames.insert(inputNames.end(), auxNames.begin(), auxNames.end());
            return inputNames;
        }(),
        vector<string>{"feature_output"},
        placement,
        physicalParameters,
        inferenceOnly,
        getId());
    directNdKernels.belongTo(physicalConvolution1d);
    physicalConvolution1d->setLayerName(getLayerType() + "#" + to_string(getId()));
    if (end.fold != nullptr)
        physicalConvolution1d->setDerivedInputs(end.fold);
    return physicalConvolution1d;
}

json Convolution1d::architectureJson() const {
    json j;
    j["factory"] = Layer::Factory::Learning.value();
    j["version"] = getLayerVersion();
    j["layer_type"] = "convolution_1d";
    j["layer_name"] = string("layer") + to_string(getId());
    j["filter_width"] = filterWidth;
    j["stride"] = spatial.stride;
    j["dilation"] = spatial.dilation;
    j["padding_mode"] = paddingModeName(paddingMode);
    j["padding_left"] = spatial.pre_padding;
    j["padding_right"] = spatial.post_padding;
    j["num_output_channels"] = numOutputChannels;
    j["groups"] = groups;
    j["has_bias"] = hasBias;
    j["compute_data_type"] = computeDataType;
    j["activation"] = activation != nullptr ? activation->architectureJson() : json(nullptr);
    j["use_ragged"] = raggedFeatureInput.has_value();
    if (raggedFeatureInput.has_value())
        j["row_partition"] = raggedFeatureInput->getRowPartitionToken().architectureJson();

    if (epilogue.has_value()) {
        if (!serializableEpilogue.has_value())
            serializableEpilogue = makeEpilogueDefinition(epilogue.value(), epilogueAuxInputNames());
        j["epilogue"] = serializableEpilogue.value().architectureJson();
    } else {
        j["epilogue"] = nullptr;
    }
    json epilogueInputs = json::array();
    for (const auto &[name, tensor] : epilogueInputBindings)
        epilogueInputs.push_back(json{{"name", name}, {"tensor", tensor.architectureJson()}});
    j["epilogue_inputs"] = epilogueInputs;

    j["inputs"] = json::array({featureInputs.front().architectureJson()});
    j["outputs"] = json::array({featureOutputs.front().architectureJson()});
    j["parameters"] = getParametersArchitectureJson()["parameters"];
    return j;
}

json Convolution1d::serialize(thor_file::TarWriter &archiveWriter,
                              Stream stream,
                              bool saveOptimizerState,
                              ThorImplementation::StampedNetwork &stampedNetwork) const {
    json j = architectureJson();
    Parameterizable::serializeParameters(
        j["parameters"], archiveWriter, stream, saveOptimizerState, stampedNetwork, "layer" + to_string(getId()));
    return j;
}

void Convolution1d::deserialize(shared_ptr<thor_file::TarReader> &archiveReader, const json &j, Network *network) {
    if (j.at("version").get<string>() != "1.0.0")
        throw runtime_error("Unsupported version in Convolution1d::deserialize: " + j.at("version").get<string>());
    if (j.at("layer_type").get<string>() != "convolution_1d")
        throw runtime_error("Layer type mismatch in Convolution1d::deserialize: " + j.at("layer_type").get<string>());

    vector<pair<string, Tensor>> epilogueInputBindings;
    vector<string> auxInputNames;
    for (const json &epilogueInputJson : j.at("epilogue_inputs")) {
        const string inputName = epilogueInputJson.at("name").get<string>();
        validateEpilogueAuxInputName(inputName);
        epilogueInputBindings.emplace_back(
            inputName, network->getApiTensorByOriginalId(epilogueInputJson.at("tensor").at("id").get<uint64_t>()));
        auxInputNames.push_back(inputName);
    }
    optional<ThorImplementation::Expression> epilogue = nullopt;
    if (!j.at("epilogue").is_null())
        epilogue = epilogueExpressionFromDefinition(ThorImplementation::ExpressionDefinition::deserialize(j.at("epilogue")), auxInputNames);
    else if (!epilogueInputBindings.empty())
        throw runtime_error("Convolution1d serialized epilogue_inputs require an epilogue expression.");

    Convolution1d convolution1d(epilogue, epilogueInputBindings);
    convolution1d.filterWidth = j.at("filter_width").get<uint32_t>();
    convolution1d.numOutputChannels = j.at("num_output_channels").get<uint32_t>();
    convolution1d.groups = j.at("groups").get<uint32_t>();
    convolution1d.hasBias = j.at("has_bias").get<bool>();
    convolution1d.computeDataType = j.at("compute_data_type").get<DataType>();
    convolution1d.paddingMode = paddingModeFromName(j.at("padding_mode").get<string>());
    convolution1d.spatial = ThorImplementation::ConvolutionSpatial1d::explicitPadding(j.at("padding_left").get<int32_t>(),
                                                                                       j.at("padding_right").get<int32_t>(),
                                                                                       j.at("stride").get<int32_t>(),
                                                                                       j.at("dilation").get<int32_t>());
    if (!j.at("activation").is_null())
        convolution1d.activation = Activation::deserializeTemplate(j.at("activation"));

    const Tensor input = network->getApiTensorByOriginalId(j.at("inputs").at(0).at("id").get<uint64_t>());
    convolution1d.featureInputs = {input};
    if (j.at("use_ragged").get<bool>()) {
        const Tensor rowPartition = network->getApiTensorByOriginalId(j.at("row_partition").at("id").get<uint64_t>());
        if (input.getDimensions().empty())
            throw runtime_error("Convolution1d serialized ragged feature input has no values dimensions.");
        convolution1d.raggedFeatureInput = RaggedTensor::logical(input, rowPartition, input.getDimensions().front());
    }
    convolution1d.validate();
    convolution1d.connectFeatureOutput(Tensor::deserialize(j.at("outputs").at(0), archiveReader.get()));

    for (auto it = j.at("parameters").begin(); it != j.at("parameters").end(); ++it)
        convolution1d.addParameter(make_shared<ParameterSpecification>(ParameterSpecification::deserialize(it.value(), archiveReader)));
    if (!convolution1d.hasParameter("weights"))
        throw runtime_error("Convolution1d deserialize did not find required weights parameter.");
    // A ragged channel-mixing convolution holds its weights as its GEMM reads them. An archive written when it held
    // them as [C_out, C_in, R] would place and then fail on the shape; say what it is here.
    const json &weightsJson = j.at("parameters").at("weights");
    if (convolution1d.usesMixingGemm() && weightsJson.contains("shape") &&
        weightsJson.at("shape").get<vector<uint64_t>>() != convolution1d.getWeightsShape()) {
        throw runtime_error(
            "Convolution1d deserialize: a ragged channel-mixing convolution's weights are [input channels, filter width * "
            "output channels / groups]; this archive holds them in another shape.");
    }
    if (convolution1d.hasBias && !convolution1d.hasParameter("biases"))
        throw runtime_error("Convolution1d deserialize did not find required biases parameter.");

    convolution1d.initialized = true;
    convolution1d.addToNetwork(network);
}

}  // namespace Thor

namespace {
static const bool registered = [] {
    Thor::TrainableLayer::register_layer("convolution_1d", &Thor::Convolution1d::deserialize);
    return true;
}();
}  // namespace

#include "DeepLearning/Api/Layers/Learning/Convolution2d.h"
#include "DeepLearning/Api/Layers/Utility/SegmentedPrimitiveCommon.h"
#include "DeepLearning/Implementation/Layers/NeuralNetwork/BatchNormFold.h"
#include <optional>
#include <set>
#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Expression/ConvNdLayerContest.h"
#include "Utilities/Expression/DirectConv1dEpilogue.h"
#include "Utilities/Expression/DirectConvNdStage.h"

using namespace std;
using json = nlohmann::json;

namespace Thor {

namespace {

const char* convolutionPaddingModeName(ConvolutionPaddingMode mode) {
    switch (mode) {
        case ConvolutionPaddingMode::VALID:
            return "valid";
        case ConvolutionPaddingMode::SAME_UPPER:
            return "same_upper";
        case ConvolutionPaddingMode::EXPLICIT:
            return "explicit";
    }
    THOR_THROW_IF_FALSE(false);
    return "invalid";
}

ConvolutionPaddingMode convolutionPaddingModeFromName(const std::string& name) {
    if (name == "valid")
        return ConvolutionPaddingMode::VALID;
    if (name == "same_upper")
        return ConvolutionPaddingMode::SAME_UPPER;
    if (name == "explicit")
        return ConvolutionPaddingMode::EXPLICIT;
    throw runtime_error("Unsupported Convolution2d padding_mode: " + name);
}

ThorImplementation::DynamicExpression buildConvolution2dExpression(bool hasBias,
                                                                   uint32_t groups,
                                                                   ThorImplementation::ConvolutionSpatial2d spatial,
                                                                   ThorImplementation::DataType computeDataType,
                                                                   ThorImplementation::Expression::Fp8MatmulRecipe fp8,
                                                                   ThorImplementation::TensorPlacement placement,
                                                                   std::shared_ptr<Thor::Activation> activation,
                                                                   std::optional<ThorImplementation::Expression> epilogue,
                                                                   std::vector<std::string> epilogueAuxInputNames,
                                                                   std::optional<ThorImplementation::Expression> directEpilogue,
                                                                   ThorImplementation::ConvNdLayerChoice directChoice,
                                                                   bool inferenceOnly) {
    using ImplDataType = ThorImplementation::DataType;
    using ThorImplementation::DynamicExpression;
    using ThorImplementation::DynamicExpressionBuild;
    using ThorImplementation::Expression;
    using ThorImplementation::FusedEquation;
    using ThorImplementation::Tensor;

    std::vector<std::string> expectedInputNames = {"feature_input"};
    expectedInputNames.insert(expectedInputNames.end(), epilogueAuxInputNames.begin(), epilogueAuxInputNames.end());
    expectedInputNames.push_back("weights");
    if (hasBias) {
        expectedInputNames.push_back("biases");
    }

    return DynamicExpression(std::move(expectedInputNames), {"feature_output"},
                             [hasBias,
                              groups,
                              spatial,
                              computeDataType,
                              fp8,
                              placement,
                              activation = std::move(activation),
                              epilogue,
                              epilogueAuxInputNames = std::move(epilogueAuxInputNames),
                              directEpilogue = std::move(directEpilogue),
                              directChoice,
                              inferenceOnly](
                                 const DynamicExpression::TensorMap& inputs,
                                 const DynamicExpression::TensorMap& outputs,
                                 Stream& stream) -> DynamicExpressionBuild {

        const Tensor& featureInputTensor = inputs.at("feature_input");
        const Tensor& wTensor = inputs.at("weights");
        THOR_THROW_IF_FALSE(wTensor.getPlacement() == placement);

        if (featureInputTensor.getDimensions().size() != 4) {
            throw std::runtime_error("Convolution2d expects feature_input to be 4D [N, H, W, C].");
        }
        if (wTensor.getDimensions().size() != 4) {
            throw std::runtime_error("Convolution2d expects weights to be 4D [K, R, S, C/groups].");
        }
        if (groups == 0 || featureInputTensor.getDimensions()[3] != wTensor.getDimensions()[3] * groups ||
            wTensor.getDimensions()[0] % groups != 0) {
            throw std::runtime_error("Convolution2d grouped channel geometry is invalid.");
        }
        THOR_THROW_IF_FALSE(featureInputTensor.getPlacement() == placement);

        const uint64_t effectiveFilterRows =
            static_cast<uint64_t>(spatial.dilation_h) * (wTensor.getDimensions()[1] - 1ULL) + 1ULL;
        const uint64_t effectiveFilterCols =
            static_cast<uint64_t>(spatial.dilation_w) * (wTensor.getDimensions()[2] - 1ULL) + 1ULL;
        const uint64_t expectedOutputRows =
            (featureInputTensor.getDimensions()[1] + spatial.pre_padding_h + spatial.post_padding_h - effectiveFilterRows) /
                spatial.stride_h +
            1;
        const uint64_t expectedOutputCols =
            (featureInputTensor.getDimensions()[2] + spatial.pre_padding_w + spatial.post_padding_w - effectiveFilterCols) /
                spatial.stride_w +
            1;
        std::optional<ImplDataType> featureOutputDType = std::nullopt;

        if (outputs.contains("feature_output")) {
            const Tensor& featureOutputTensor = outputs.at("feature_output");
            if (featureOutputTensor.getDimensions().size() != 4) {
                throw std::runtime_error("Convolution2d expects feature_output to be 4D [N, H, W, K].");
            }
            if (featureOutputTensor.getDimensions()[0] != featureInputTensor.getDimensions()[0] ||
                featureOutputTensor.getDimensions()[1] != expectedOutputRows ||
                featureOutputTensor.getDimensions()[2] != expectedOutputCols ||
                featureOutputTensor.getDimensions()[3] != wTensor.getDimensions()[0]) {
                throw std::runtime_error("Convolution2d feature_output shape does not match the implied convolution output shape.");
            }
            THOR_THROW_IF_FALSE(featureOutputTensor.getPlacement() == placement);
            featureOutputDType = featureOutputTensor.getDescriptor().getDataType();
        }

        const ImplDataType weightsDType = wTensor.getDescriptor().getDataType();

        auto fin = Expression::input("feature_input");
        auto w = Expression::input("weights", weightsDType, weightsDType);

        std::optional<Expression> b = std::nullopt;
        if (hasBias) {
            const Tensor& bTensor = inputs.at("biases");
            if (bTensor.getDimensions().size() != 1) {
                throw std::runtime_error("Convolution2d expects biases to be 1D [K].");
            }
            if (bTensor.getDimensions()[0] != wTensor.getDimensions()[0]) {
                throw std::runtime_error("Convolution2d bias size must match number of output channels.");
            }
            const ImplDataType biasDType = bTensor.getDescriptor().getDataType();
            b = Expression::input("biases", biasDType, biasDType);
        }

        // The direct kernels' expression, where they are the layer's engine or a candidate for it: one stage a
        // direction, the bias and the epilogue in the forward's launch (no auxiliary inputs here).
        using ThorImplementation::ConvNdLayerChoice;
        using ThorImplementation::ConvNdLayerEngine;
        std::optional<ThorImplementation::PhysicalOutputs> directOutputs;
        if (directEpilogue.has_value()) {
            const Expression direct = Expression::directConv2d(fin, w, b, spatial, groups, directEpilogue.value(), featureOutputDType);
            directOutputs = Expression::outputs({{"feature_output", direct}}).physicalOutputs();
        }
        const auto built = [&](const ThorImplementation::PhysicalOutputs& layerOutputs) {
            return DynamicExpressionBuild{
                std::make_shared<FusedEquation>(FusedEquation::compile(layerOutputs, placement.getDeviceNum())),
                inputs,
                {},
                outputs,
                {},
            };
        };
        if (directOutputs.has_value() && directChoice == ConvNdLayerChoice::DIRECT) {
            return built(directOutputs.value());
        }

        Expression fout = Expression::fp8Conv2d(fin, w, spatial, computeDataType, featureOutputDType, groups, fp8);
        if (b.has_value()) {
            fout = fout + b->unsqueeze({0, 1, 2});
        }

        if (activation != nullptr) {
            fout = activation->toExpression(fout);
        }
        for (const std::string& auxInputName : epilogueAuxInputNames) {
            const Tensor& auxTensor = inputs.at(auxInputName);
            const std::vector<uint64_t> expectedAuxShape = {
                featureInputTensor.getDimensions()[0], expectedOutputRows, expectedOutputCols, wTensor.getDimensions()[0]};
            if (auxTensor.getDimensions() != expectedAuxShape) {
                throw std::runtime_error("Convolution2d epilogue auxiliary input '" + auxInputName +
                                         "' shape must match the convolution feature output shape.");
            }
            if (featureOutputDType.has_value() && auxTensor.getDescriptor().getDataType() != featureOutputDType.value()) {
                throw std::runtime_error("Convolution2d epilogue auxiliary input '" + auxInputName +
                                         "' dtype must match the convolution feature output dtype.");
            }
            THOR_THROW_IF_FALSE(auxTensor.getPlacement() == placement);
        }
        if (epilogue.has_value()) {
            fout = Convolution2d::applyEpilogue(fout, epilogue.value());
        }
        if (featureOutputDType.has_value()) {
            fout = fout.withOutputDType(featureOutputDType.value());
        }

        auto expressionOutputs = Expression::outputs({{"feature_output", fout}});

        if (directOutputs.has_value()) {
            // cuDNN's forward with the direct kernels' backward: the direct convolution, its value the library's
            // expression above. The plan's forward is that expression's stages, its backward the kernels' one stage.
            const auto mixed = [&]() {
                const Expression convolution =
                    Expression::directConv2d(fin, w, b, spatial, groups, directEpilogue.value(), featureOutputDType, fout);
                return built(Expression::outputs({{"feature_output", convolution}}).physicalOutputs());
            };
            ConvNdLayerEngine forwardEngine = ConvNdLayerEngine::CUDNN, backwardEngine = ConvNdLayerEngine::DIRECT;
            if (directChoice != ConvNdLayerChoice::MIXED) {
                // Not depthwise: each direction on whichever of the two is the faster on these operands, timed once a
                // configuration (an inference layer its forward, a training layer its backward too: ConvNdLayerContest.h).
                const std::string configuration =
                    "compute=" + std::to_string(static_cast<int>(computeDataType)) + ",output=" +
                    (featureOutputDType.has_value() ? std::to_string(static_cast<int>(featureOutputDType.value())) : std::string("-")) +
                    ",fp8=" + (fp8.forward ? "1" : "0") + (fp8.lhs_gradient ? "1" : "0") + (fp8.rhs_gradient ? "1" : "0");
                // The layer's backward is the gradient of its input, then of its parameters in their order.
                std::vector<std::string> parameterOrder = {"weights"};
                if (inputs.contains("biases")) parameterOrder.push_back("biases");
                const ThorImplementation::ConvNdLayerContestResult contest = ThorImplementation::convNdLayerContest(
                    directOutputs.value(), expressionOutputs.physicalOutputs(), inputs, "feature_input", parameterOrder, "feature_output",
                    configuration, !inferenceOnly, stream);
                forwardEngine = contest.forward;
                backwardEngine = contest.backward;
            }
            if (forwardEngine == ConvNdLayerEngine::DIRECT) {
                return built(directOutputs.value());
            }
            // An inference layer has no backward: cuDNN's forward is the library's expression.
            if (!inferenceOnly && backwardEngine == ConvNdLayerEngine::DIRECT) {
                return mixed();
            }
        }

        return built(expressionOutputs.physicalOutputs());
    });
}

}  // namespace

void Convolution2d::validateEpilogueAuxInputName(const std::string& inputName) {
    if (inputName.empty()) {
        throw std::invalid_argument("Convolution2d epilogue auxiliary input name cannot be empty.");
    }
    if (inputName.rfind("__", 0) == 0) {
        throw std::invalid_argument("Convolution2d epilogue auxiliary input names cannot start with __: " + inputName + ".");
    }
    static const std::set<std::string> reservedNames = {
        "feature_input",
        "feature_output",
        "weights",
        "biases",
        epilogueInputName(),
        epilogueOutputName(),
    };
    if (reservedNames.contains(inputName)) {
        throw std::invalid_argument("Convolution2d epilogue auxiliary input name is reserved: " + inputName + ".");
    }
}

bool Convolution2d::usesDirectKernel() const {
    ThorImplementation::ConvNdLayerChoice choice = ThorImplementation::ConvNdLayerChoice::CUDNN;
    return directKernelEpilogue(&choice).has_value() && choice == ThorImplementation::ConvNdLayerChoice::DIRECT;
}

bool Convolution2d::contestsDirectKernel() const {
    ThorImplementation::ConvNdLayerChoice choice = ThorImplementation::ConvNdLayerChoice::CUDNN;
    return directKernelEpilogue(&choice).has_value() && choice == ThorImplementation::ConvNdLayerChoice::CONTEST;
}

bool Convolution2d::foldsNextLayerAtInference(const Layer& next) const {
    const auto* const normalization = dynamic_cast<const BatchNormalization*>(&next);
    if (normalization == nullptr || featureInputs.size() != 1 || featureOutputs.size() != 1) {
        return false;
    }
    // An activation or an epilogue of this layer's would run between the sums and the normalization.
    if (activation != nullptr || epilogue.has_value() || !epilogueInputBindings.empty()) {
        return false;
    }
    const std::vector<Tensor> normalized = normalization->getFeatureInputs();
    if (normalized.size() != 1 || normalized.front() != featureOutputs.front()) {
        return false;
    }
    // The normalization's activation becomes this layer's.
    const std::shared_ptr<Activation> after = normalization->getActivation();
    return after == nullptr || after->supportsLearningLayerFusion();
}

std::optional<ThorImplementation::Expression> Convolution2d::directKernelEpilogue(ThorImplementation::ConvNdLayerChoice* choice) const {
    return directKernelEpilogue(choice, activation, hasBias);
}

std::optional<ThorImplementation::Expression> Convolution2d::directKernelEpilogue(ThorImplementation::ConvNdLayerChoice* choice,
                                                                                  const std::shared_ptr<Activation>& ofActivation,
                                                                                  bool withBias) const {
    using ThorImplementation::ConvNdLayerChoice;
    using ThorImplementation::Expression;
    if (choice != nullptr) {
        *choice = ConvNdLayerChoice::CUDNN;
    }
    // With batch normalization or dropout before it, the layer stamped is an inner convolution of this one's
    // configuration, so this answers for it.
    if (featureInputs.size() != 1 || !epilogueInputBindings.empty()) {
        return std::nullopt;
    }
    if (ofActivation != nullptr && !ofActivation->supportsLearningLayerFusion()) {
        return std::nullopt;  // the builder refuses it
    }
    const Tensor& input = featureInputs.front();
    const Expression z = Expression::input(ThorImplementation::kDirectConv1dEpilogueInput);
    Expression result = ofActivation != nullptr ? ofActivation->toExpression(z) : z;
    if (epilogue.has_value()) {
        result = applyEpilogue(result, epilogue.value());
    }
    // Where the kernels cover it, by the layers' setting: by the rule a depthwise layer runs on them, and any other
    // on the faster of the two, a direction, when it is placed.
    const ConvNdLayerChoice chosen = ThorImplementation::directConvNdLayerChoice(
        input.getDimensions(), {filterHeight, filterWidth}, spatial.asRank3(), groups, numOutputChannels, input.getDataType(), withBias, result);
    if (choice != nullptr) {
        *choice = chosen;
    }
    if (chosen == ConvNdLayerChoice::CUDNN) {
        return std::nullopt;
    }
    return result;
}

std::vector<std::string> Convolution2d::epilogueAuxInputNames() const {
    std::vector<std::string> names;
    names.reserve(epilogueInputBindings.size());
    for (const auto& [name, tensor] : epilogueInputBindings) {
        (void)tensor;
        names.push_back(name);
    }
    return names;
}

std::vector<Tensor> Convolution2d::getFeatureInputs() const {
    std::vector<Tensor> inputs = featureInputs;
    inputs.reserve(inputs.size() + epilogueInputBindings.size());
    for (const auto& [name, tensor] : epilogueInputBindings) {
        (void)name;
        inputs.push_back(tensor);
    }
    return inputs;
}

std::vector<uint32_t> Convolution2d::inputPortIndicesForTensor(Tensor tensor) const {
    std::vector<uint32_t> ports;
    if (!featureInputs.empty() && tensor.getOriginalId() == featureInputs[0].getOriginalId()) {
        ports.push_back(0);
    }
    for (uint32_t i = 0; i < epilogueInputBindings.size(); ++i) {
        if (tensor.getOriginalId() == epilogueInputBindings[i].second.getOriginalId()) {
            ports.push_back(i + 1);
        }
    }
    return ports;
}

Tensor Convolution2d::getFeatureOutput(Tensor inputTensor) const {
    std::map<Tensor, Tensor>::const_iterator it = outputTensorFromInputTensor.find(inputTensor);
    if (it == outputTensorFromInputTensor.end()) {
        throw std::runtime_error("Tensor is not connected to this Convolution2d layer.");
    }
    return it->second;
}

std::vector<Tensor> Convolution2d::getOutputsFromInput(Tensor inputTensor) {
    if (epilogueInputBindings.empty()) {
        return {getFeatureOutput(inputTensor)};
    }

    (void)getFeatureOutput(inputTensor);
    if (emittedFeatureOutputAfterAllInputsConnected) {
        return {};
    }
    const uint32_t requiredInputPorts = static_cast<uint32_t>(1 + epilogueInputBindings.size());
    if (connectedInputPortIndices.size() != requiredInputPorts) {
        return {};
    }

    emittedFeatureOutputAfterAllInputsConnected = true;
    return {featureOutputs[0]};
}

void Convolution2d::informThatInputConnectionMade(Tensor inputTensor) {
    if (epilogueInputBindings.empty()) {
        return;
    }
    std::vector<uint32_t> ports = inputPortIndicesForTensor(inputTensor);
    if (ports.empty()) {
        throw std::runtime_error("Convolution2d informed of connection for unknown input tensor.");
    }
    for (uint32_t port : ports) {
        connectedInputPortIndices.insert(port);
    }
}

void Convolution2d::resetGraphTraversalState() {
    connectedInputPortIndices.clear();
    emittedFeatureOutputAfterAllInputsConnected = false;
    nextInputConnectionCursorByTensorOriginalId.clear();
}

int Convolution2d::getConnectionType(Tensor connectingTensor) const {
    std::vector<uint32_t> inputPorts = inputPortIndicesForTensor(connectingTensor);
    if (!inputPorts.empty()) {
        uint32_t& cursor = nextInputConnectionCursorByTensorOriginalId[connectingTensor.getOriginalId()];
        const uint32_t port = inputPorts[cursor % inputPorts.size()];
        ++cursor;
        return static_cast<int>(port);
    }
    for (uint32_t i = 0; i < featureOutputs.size(); ++i) {
        if (connectingTensor == featureOutputs[i]) {
            return static_cast<int>(i);
        }
    }
    throw std::runtime_error("Tensor is not connected to this Convolution2d layer.");
}

std::shared_ptr<ThorImplementation::Layer> Convolution2d::stamp(ThorImplementation::TensorPlacement placement,
                                                                std::shared_ptr<ThorImplementation::Layer> drivingLayer,
                                                                std::shared_ptr<Thor::Layer> drivingApiLayer,
                                                                Thor::Tensor connectingApiTensor,
                                                                const bool inferenceOnly) const {
    (void)drivingLayer;
    (void)drivingApiLayer;

    THOR_THROW_IF_FALSE(initialized);
    THOR_THROW_IF_FALSE(outputTensorFromInputTensor.find(connectingApiTensor) != outputTensorFromInputTensor.end());

    std::vector<std::shared_ptr<ThorImplementation::PhysicalParameter>> physicalParameters;
    for (const auto& parameter : getParameters()) {
        THOR_THROW_IF_FALSE(parameter != nullptr);
        physicalParameters.push_back(parameter->stamp());
    }

    // An inference-only stamp with the batch normalization after it folded in (the network says which:
    // foldsNextLayerAtInference): the expression reads the fold's filter and bias, a bias whether or not the layer has
    // one, and the normalization's activation is this layer's.
    const std::shared_ptr<BatchNormalization> foldedNormalization =
        inferenceOnly ? std::dynamic_pointer_cast<BatchNormalization>(stampFoldPartner_) : nullptr;
    THOR_THROW_IF_FALSE(foldedNormalization == nullptr || foldsNextLayerAtInference(*foldedNormalization));
    const bool stampedBias = hasBias || foldedNormalization != nullptr;
    const std::shared_ptr<Activation> stampedActivation = foldedNormalization != nullptr ? foldedNormalization->getActivation() : activation;

    ThorImplementation::ConvNdLayerChoice directChoice = ThorImplementation::ConvNdLayerChoice::CUDNN;
    std::optional<ThorImplementation::Expression> directEpilogue = directKernelEpilogue(&directChoice, stampedActivation, stampedBias);
    std::shared_ptr<ThorImplementation::CustomLayer> physicalConvolution2d = std::make_shared<ThorImplementation::CustomLayer>(
        buildConvolution2dExpression(stampedBias,
                                     groups,
                                     spatial,
                                     computeDataType,
                                     fp8BlockScaling.value_or(ThorImplementation::Expression::Fp8MatmulRecipe{
                                         .forward = false, .lhs_gradient = false, .rhs_gradient = false}),
                                     placement,
                                     stampedActivation,
                                     epilogue,
                                     epilogueAuxInputNames(),
                                     std::move(directEpilogue),
                                     directChoice,
                                     inferenceOnly),
        [&]() {
            std::vector<std::string> inputNames = {"feature_input"};
            std::vector<std::string> auxNames = epilogueAuxInputNames();
            inputNames.insert(inputNames.end(), auxNames.begin(), auxNames.end());
            return inputNames;
        }(),
        std::vector<std::string>{"feature_output"},
        placement,
        physicalParameters,
        inferenceOnly,
        getId());
    physicalConvolution2d->setLayerName(getLayerType());

    if (foldedNormalization != nullptr) {
        std::shared_ptr<ThorImplementation::PhysicalParameter> filter;
        std::shared_ptr<ThorImplementation::PhysicalParameter> bias;
        for (const std::shared_ptr<ThorImplementation::PhysicalParameter>& parameter : physicalParameters) {
            if (parameter->getName() == "weights") {
                filter = parameter;
            } else if (parameter->getName() == "biases") {
                bias = parameter;
            }
        }
        // The normalization's layer hands its parameters to the fold when it is stamped (BatchNormalization::stamp).
        physicalConvolution2d->setDerivedInputs(std::make_shared<ThorImplementation::BatchNormFold>(filter, bias, "biases"));
    }

    return physicalConvolution2d;
}

void Convolution2d::buildSupportLayersAndAddToNetwork(Network* network) {
    Convolution2d::Builder convolution2dBuilder;
    convolution2dBuilder.network(*network)
        .numOutputChannels(numOutputChannels)
        .filterHeight(filterHeight)
        .filterWidth(filterWidth)
        .groups(groups)
        .verticalStride(static_cast<uint32_t>(spatial.stride_h))
        .horizontalStride(static_cast<uint32_t>(spatial.stride_w))
        .verticalDilation(static_cast<uint32_t>(spatial.dilation_h))
        .horizontalDilation(static_cast<uint32_t>(spatial.dilation_w))
        .hasBias(hasBias)
        .computeDataType(computeDataType)
        .weightsInitializer(weightsInitializer)
        .biasInitializer(biasInitializer)
        .weightsOptimizer(weightsOptimizer)
        .biasesOptimizer(biasesOptimizer);
    switch (paddingMode) {
        case ConvolutionPaddingMode::VALID:
            convolution2dBuilder.validPadding();
            break;
        case ConvolutionPaddingMode::SAME_UPPER:
            convolution2dBuilder.samePadding();
            break;
        case ConvolutionPaddingMode::EXPLICIT:
            convolution2dBuilder.padding(static_cast<uint32_t>(spatial.pre_padding_h),
                                         static_cast<uint32_t>(spatial.post_padding_h),
                                         static_cast<uint32_t>(spatial.pre_padding_w),
                                         static_cast<uint32_t>(spatial.post_padding_w));
            break;
    }
    if (fp8BlockScaling.has_value()) {
        convolution2dBuilder.fp8BlockScaling(fp8BlockScaling.value());
    }
    // With batch normalization: the convolution's sums, then the normalization with the activation in its kernels (a
    // layer of its own after it when they cannot run it; the builder refused a bias and an epilogue). Without it the
    // activation and epilogue are the convolution's own.
    if (activation != nullptr && !useBatchNormalization) {
        convolution2dBuilder.activation(std::dynamic_pointer_cast<Activation>(activation->clone()));
    } else {
        convolution2dBuilder.noActivation();
    }
    for (const auto& [name, tensor] : epilogueInputBindings) {
        convolution2dBuilder.epilogueInput(name, tensor);
    }
    if (epilogue.has_value()) {
        convolution2dBuilder.epilogue(epilogue.value());
    }

    for (uint32_t i = 0; i < featureInputs.size(); ++i)
        convolution2dBuilder.featureInput(featureInputs[i]);
    Convolution2d convolution2d = convolution2dBuilder.build();
    this->id = convolution2d.getId();

    standaloneLayerFeatureInputs = convolution2d.featureInputs;
    standaloneLayerFeatureOutputs = convolution2d.getFeatureOutputs();
    vector<Tensor> currentFeatureOutputs = standaloneLayerFeatureOutputs;

    if (useBatchNormalization) {
        BatchNormalization::Builder batchNormBuilder;
        for (const Tensor& tensor : currentFeatureOutputs)
            batchNormBuilder.featureInput(tensor);
        if (batchNormExponentialRunningAverageFactor.has_value())
            batchNormBuilder.exponentialRunningAverageFactor(batchNormExponentialRunningAverageFactor.value());
        if (batchNormEpsilon.has_value())
            batchNormBuilder.epsilon(batchNormEpsilon.value());
        // The activation in the normalization's kernels where they run it; else a layer of its own after it.
        const bool fused = activation != nullptr && BatchNormalization::takesActivation(activation);
        if (fused)
            batchNormBuilder.activation(dynamic_pointer_cast<Activation>(activation->clone()));
        BatchNormalization batchNormalization = batchNormBuilder.network(*network).build();
        currentFeatureOutputs = batchNormalization.getFeatureOutputs();
        if (activation != nullptr && !fused) {
            for (Tensor& tensor : currentFeatureOutputs)
                tensor = activation->addToNetwork(tensor, network);
        }
    }

    if (dropProportion > 0.0f) {
        for (Tensor& tensor : currentFeatureOutputs) {
            DropOut dropOut = DropOut::Builder().network(*network).dropProportion(dropProportion).featureInput(tensor).build();
            tensor = dropOut.getFeatureOutput().value();
        }
    }

    // The compound layer's outputs are the last stage's: the user holds the compound layer, the network its single layers.
    outputTensorFromInputTensor.clear();
    inputTensorFromOutputTensor.clear();
    featureOutputs = currentFeatureOutputs;
    for (uint32_t i = 0; i < featureInputs.size(); ++i) {
        outputTensorFromInputTensor[featureInputs[i]] = featureOutputs[i];
        inputTensorFromOutputTensor[featureOutputs[i]] = featureInputs[i];
    }
}

json Convolution2d::architectureJson() const {
    json j;
    j["factory"] = Layer::Factory::Learning.value();
    j["version"] = getLayerVersion();
    j["layer_type"] = "convolution_2d";
    string layerName = string("layer") + to_string(getId());
    j["layer_name"] = layerName;
    j["filter_width"] = filterWidth;
    j["filter_height"] = filterHeight;
    j["horizontal_stride"] = static_cast<uint32_t>(spatial.stride_w);
    j["vertical_stride"] = static_cast<uint32_t>(spatial.stride_h);
    j["horizontal_dilation"] = static_cast<uint32_t>(spatial.dilation_w);
    j["vertical_dilation"] = static_cast<uint32_t>(spatial.dilation_h);
    j["padding_mode"] = convolutionPaddingModeName(paddingMode);
    j["padding_top"] = static_cast<uint32_t>(spatial.pre_padding_h);
    j["padding_bottom"] = static_cast<uint32_t>(spatial.post_padding_h);
    j["padding_left"] = static_cast<uint32_t>(spatial.pre_padding_w);
    j["padding_right"] = static_cast<uint32_t>(spatial.post_padding_w);
    j["num_output_channels"] = numOutputChannels;
    j["groups"] = groups;
    j["has_bias"] = hasBias;
    j["compute_data_type"] = computeDataType;
    if (fp8BlockScaling.has_value()) {
        j["fp8_block_scaling"] = {{"forward", fp8BlockScaling->forward},
                                  {"input_gradient", fp8BlockScaling->lhs_gradient},
                                  {"weights_gradient", fp8BlockScaling->rhs_gradient}};
    } else {
        j["fp8_block_scaling"] = nullptr;
    }
    if (activation != nullptr) {
        j["activation"] = activation->architectureJson();
    } else {
        j["activation"] = nullptr;
    }
    if (epilogue.has_value()) {
        if (!serializableEpilogue.has_value())
            serializableEpilogue = makeEpilogueDefinition(epilogue.value(), epilogueAuxInputNames());
        j["epilogue"] = serializableEpilogue.value().architectureJson();
    } else {
        j["epilogue"] = nullptr;
    }

    // Input connections
    json inputs = json::array();
    for (uint32_t i = 0; i < standaloneLayerFeatureInputs.size(); ++i) {
        inputs.push_back(standaloneLayerFeatureInputs[i].architectureJson());
    }
    j["inputs"] = inputs;

    json epilogueInputs = json::array();
    for (const auto& [name, tensor] : epilogueInputBindings) {
        epilogueInputs.push_back(json{{"name", name}, {"tensor", tensor.architectureJson()}});
    }
    j["epilogue_inputs"] = epilogueInputs;

    // Output connections
    json outputs = json::array();
    for (uint32_t i = 0; i < standaloneLayerFeatureOutputs.size(); ++i) {
        outputs.push_back(standaloneLayerFeatureOutputs[i].architectureJson());
    }
    j["outputs"] = outputs;

    j["parameters"] = getParametersArchitectureJson()["parameters"];

    return j;
}

json Convolution2d::serialize(thor_file::TarWriter& archiveWriter,
                              Stream stream,
                              bool saveOptimizerState,
                              ThorImplementation::StampedNetwork& stampedNetwork) const {
    json j = architectureJson();
    Parameterizable::serializeParameters(j["parameters"], archiveWriter, stream, saveOptimizerState, stampedNetwork, "layer" + to_string(getId()));
    return j;
}

void Convolution2d::deserialize(shared_ptr<thor_file::TarReader>& archiveReader, const json& j, Network* network) {
    if (j.at("version").get<std::string>() != "1.0.0")
        throw runtime_error("Unsupported version in Convolution2d::deserialize: " + j["version"].get<std::string>());
    if (j.at("layer_type").get<std::string>() != "convolution_2d")
        throw runtime_error("Layer type mismatch in Convolution2d::deserialize: " + j.at("layer_type").get<std::string>());
    if (!j.is_object() || j.size() != 26 || j.at("factory") != Layer::Factory::Learning.value())
        throw runtime_error("Convolution2d record has unexpected or missing fields.");

    std::vector<std::pair<std::string, Tensor>> epilogueInputBindings;
    for (const json& epilogueInputJson : j.at("epilogue_inputs")) {
        if (!epilogueInputJson.is_object() || epilogueInputJson.size() != 2)
            throw runtime_error("Convolution2d epilogue auxiliary binding schema is invalid.");
        std::string inputName = epilogueInputJson.at("name").get<std::string>();
        validateEpilogueAuxInputName(inputName);
        const json& tensorJson = epilogueInputJson.at("tensor");
        Tensor tensor = network->getApiTensorByOriginalId(tensorJson.at("id").get<uint64_t>());
        SegmentedPrimitiveDetail::requireTensorReference(tensorJson, tensor, "Convolution2d");
        epilogueInputBindings.emplace_back(inputName, tensor);
    }
    std::vector<std::string> auxInputNames;
    auxInputNames.reserve(epilogueInputBindings.size());
    for (const auto& [name, tensor] : epilogueInputBindings) {
        (void)tensor;
        auxInputNames.push_back(name);
    }

    std::optional<ThorImplementation::Expression> epilogue = std::nullopt;
    if (!j.at("epilogue").is_null()) {
        ThorImplementation::ExpressionDefinition epilogueDefinition =
            ThorImplementation::ExpressionDefinition::deserialize(j.at("epilogue"));
        epilogue = epilogueExpressionFromDefinition(epilogueDefinition, auxInputNames);
    } else if (!epilogueInputBindings.empty()) {
        throw runtime_error("Convolution2d serialized epilogue_inputs require a non-null epilogue expression.");
    }

    Convolution2d convolution2d(epilogue, epilogueInputBindings);
    convolution2d.filterWidth = j.at("filter_width").get<uint32_t>();
    convolution2d.filterHeight = j.at("filter_height").get<uint32_t>();
    convolution2d.spatial.stride_h = j.at("vertical_stride").get<int32_t>();
    convolution2d.spatial.stride_w = j.at("horizontal_stride").get<int32_t>();
    convolution2d.paddingMode = convolutionPaddingModeFromName(j.at("padding_mode").get<std::string>());
    convolution2d.spatial.pre_padding_h = j.at("padding_top").get<int32_t>();
    convolution2d.spatial.post_padding_h = j.at("padding_bottom").get<int32_t>();
    convolution2d.spatial.pre_padding_w = j.at("padding_left").get<int32_t>();
    convolution2d.spatial.post_padding_w = j.at("padding_right").get<int32_t>();
    convolution2d.spatial.dilation_h = j.at("vertical_dilation").get<int32_t>();
    convolution2d.spatial.dilation_w = j.at("horizontal_dilation").get<int32_t>();
    if (convolution2d.spatial.stride_h <= 0 || convolution2d.spatial.stride_w <= 0) {
        throw runtime_error("Convolution2d serialized stride must be positive.");
    }
    if (convolution2d.spatial.dilation_h <= 0 || convolution2d.spatial.dilation_w <= 0) {
        throw runtime_error("Convolution2d serialized dilation must be positive.");
    }
    if (convolution2d.spatial.pre_padding_h < 0 || convolution2d.spatial.post_padding_h < 0 ||
        convolution2d.spatial.pre_padding_w < 0 || convolution2d.spatial.post_padding_w < 0) {
        throw runtime_error("Convolution2d serialized padding must be non-negative.");
    }
    if (convolution2d.paddingMode == ConvolutionPaddingMode::VALID &&
        (convolution2d.spatial.pre_padding_h != 0 || convolution2d.spatial.post_padding_h != 0 ||
         convolution2d.spatial.pre_padding_w != 0 || convolution2d.spatial.post_padding_w != 0)) {
        throw runtime_error("Convolution2d serialized VALID padding must resolve to zero padding.");
    }
    convolution2d.numOutputChannels = j.at("num_output_channels").get<uint32_t>();
    convolution2d.groups = j.at("groups").get<uint32_t>();
    if (convolution2d.groups == 0)
        throw runtime_error("Convolution2d serialized groups must be positive.");
    convolution2d.hasBias = j.at("has_bias").get<bool>();
    convolution2d.computeDataType = j.at("compute_data_type").get<DataType>();
    if (convolution2d.computeDataType != DataType::FP32 && convolution2d.computeDataType != DataType::TF32)
        throw runtime_error("Convolution2d serialized compute_data_type must be fp32 or tf32.");
    if (const json& recipe = j.at("fp8_block_scaling"); !recipe.is_null()) {
        if (!recipe.is_object() || recipe.size() != 3)
            throw runtime_error("Convolution2d serialized fp8_block_scaling is null or its three passes.");
        convolution2d.fp8BlockScaling =
            ThorImplementation::Expression::Fp8MatmulRecipe{.forward = recipe.at("forward").get<bool>(),
                                                            .lhs_gradient = recipe.at("input_gradient").get<bool>(),
                                                            .rhs_gradient = recipe.at("weights_gradient").get<bool>()};
    }

    if (!j.at("activation").is_null()) {
        convolution2d.activation = Activation::deserializeTemplate(j.at("activation"));
        Activation::requireLearningLayerFusion(convolution2d.activation, "Convolution2d");
    }

    for (const json& inputJson : j.at("inputs")) {
        Tensor input = network->getApiTensorByOriginalId(inputJson.at("id").get<uint64_t>());
        SegmentedPrimitiveDetail::requireTensorReference(inputJson, input, "Convolution2d");
        convolution2d.featureInputs.push_back(input);
        convolution2d.standaloneLayerFeatureInputs.push_back(convolution2d.featureInputs.back());
    }
    if (convolution2d.featureInputs.empty() ||
        convolution2d.featureInputs.front().getDimensions()[2] % convolution2d.groups != 0 ||
        convolution2d.numOutputChannels % convolution2d.groups != 0)
        throw runtime_error("Convolution2d serialized grouped channel geometry is invalid.");
    if (convolution2d.computeDataType == DataType::TF32 && convolution2d.featureInputs.front().getDataType() != DataType::FP32)
        throw runtime_error("Convolution2d serialized TF32 compute requires FP32 input/weights/output storage.");
    if (convolution2d.paddingMode == ConvolutionPaddingMode::SAME_UPPER) {
        if (convolution2d.featureInputs.empty()) {
            throw runtime_error("Convolution2d serialized SAME_UPPER padding requires at least one feature input.");
        }
        const auto [expectedTop, expectedBottom] = Convolution2d::Builder::computeSamePadding(
            static_cast<uint32_t>(convolution2d.featureInputs.front().getDimensions()[0]),
            static_cast<uint32_t>(convolution2d.spatial.stride_h),
            convolution2d.filterHeight,
            static_cast<uint32_t>(convolution2d.spatial.dilation_h));
        const auto [expectedLeft, expectedRight] = Convolution2d::Builder::computeSamePadding(
            static_cast<uint32_t>(convolution2d.featureInputs.front().getDimensions()[1]),
            static_cast<uint32_t>(convolution2d.spatial.stride_w),
            convolution2d.filterWidth,
            static_cast<uint32_t>(convolution2d.spatial.dilation_w));
        if (convolution2d.spatial.pre_padding_h != static_cast<int32_t>(expectedTop) ||
            convolution2d.spatial.post_padding_h != static_cast<int32_t>(expectedBottom) ||
            convolution2d.spatial.pre_padding_w != static_cast<int32_t>(expectedLeft) ||
            convolution2d.spatial.post_padding_w != static_cast<int32_t>(expectedRight)) {
            throw runtime_error("Convolution2d serialized SAME_UPPER padding does not match its input shape, stride, dilation, and filter.");
        }
    }
    for (const json& outputJson : j.at("outputs")) {
        Tensor output = Tensor::deserialize(outputJson, archiveReader.get());
        convolution2d.featureOutputs.push_back(output);
        convolution2d.standaloneLayerFeatureOutputs.push_back(output);
    }
    if (convolution2d.featureInputs.size() != convolution2d.featureOutputs.size()) {
        throw runtime_error("Convolution2d deserialize expected equal numbers of inputs and outputs.");
    }
    for (uint32_t i = 0; i < convolution2d.featureInputs.size(); ++i) {
        convolution2d.outputTensorFromInputTensor[convolution2d.featureInputs[i]] = convolution2d.featureOutputs[i];
        convolution2d.inputTensorFromOutputTensor[convolution2d.featureOutputs[i]] = convolution2d.featureInputs[i];
    }
    if (!convolution2d.epilogueInputBindings.empty()) {
        if (convolution2d.featureOutputs.size() != 1) {
            throw runtime_error("Convolution2d serialized epilogue_inputs require exactly one primary convolution output.");
        }
        for (const auto& [name, tensor] : convolution2d.epilogueInputBindings) {
            (void)name;
            if (tensor.getDataType() != convolution2d.featureOutputs[0].getDataType()) {
                throw runtime_error("Convolution2d serialized epilogue input dtype does not match the convolution output dtype.");
            }
            if (tensor.getDimensions() != convolution2d.featureOutputs[0].getDimensions()) {
                throw runtime_error("Convolution2d serialized epilogue input shape does not match the convolution output shape.");
            }
            convolution2d.outputTensorFromInputTensor[tensor] = convolution2d.featureOutputs[0];
        }
    }

    const json& parametersJson = j.at("parameters");
    if (!parametersJson.is_object()) {
        throw runtime_error("Convolution2d parameters must be an object keyed by parameter name.");
    }
    for (auto it = parametersJson.begin(); it != parametersJson.end(); ++it) {
        ParameterSpecification parameter = ParameterSpecification::deserialize(it.value(), archiveReader);
        convolution2d.addParameter(std::make_shared<ParameterSpecification>(std::move(parameter)));
    }

    if (!convolution2d.hasParameter("weights")) {
        throw runtime_error("Convolution2d deserialize did not find required weights parameter.");
    }
    if (convolution2d.hasBias && !convolution2d.hasParameter("biases")) {
        throw runtime_error("Convolution2d deserialize did not find required biases parameter.");
    }

    convolution2d.initialized = true;
    convolution2d.addToNetwork(network);
}

}  // namespace Thor

namespace {
static const bool registered = [] {
    Thor::TrainableLayer::register_layer("convolution_2d", &Thor::Convolution2d::deserialize);
    return true;
}();
}  // namespace

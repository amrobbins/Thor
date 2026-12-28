#include "DeepLearning/Api/Layers/Learning/ConvolutionTransposeNd.h"
#include "DeepLearning/Api/Layers/Learning/ConvolutionEnd.h"
#include "DeepLearning/Api/Layers/Utility/SegmentedPrimitiveCommon.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Expression/ConvNdLayerContest.h"
#include <algorithm>
#include <memory>
#include <optional>
#include <set>
#include <sstream>

using namespace std;
using json = nlohmann::json;

namespace Thor {

namespace {

const char* paddingModeName(ConvolutionPaddingMode mode) {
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

ConvolutionPaddingMode paddingModeFromName(const std::string& name, const std::string& layerType) {
    if (name == "valid")
        return ConvolutionPaddingMode::VALID;
    if (name == "same_upper")
        return ConvolutionPaddingMode::SAME_UPPER;
    if (name == "explicit")
        return ConvolutionPaddingMode::EXPLICIT;
    throw runtime_error("Unsupported " + layerType + " padding_mode: " + name);
}

// Whether every input position gives a block of the output of its own: one group, and along every axis a filter of the stride's
// extent and nothing cut off or added (ConvNdLayerContest.h, ConvTransposeForm).
bool isBlocksOfAMatrixProduct(const std::vector<ConvolutionTransposeNd::Axis>& axes, uint32_t groups) {
    return groups == 1 && std::all_of(axes.begin(), axes.end(), [](const ConvolutionTransposeNd::Axis& axis) {
               return axis.filter == axis.stride && (axis.dilation == 1 || axis.filter == 1) && axis.prePadding == 0 && axis.postPadding == 0 &&
                      axis.outputPadding == 0;
           });
}

// Such a layer's value before its bias: x [positions, C] times the filter [C, taps * K], and each position's block of taps put in its
// place in the output [N, j0 * s0, j1 * s1, .., K]. The product has the axes (N, j0, j1, .., s0, s1, .., K); the output has them in
// the order (N, j0, s0, j1, s1, .., K).
ThorImplementation::Expression blocksOfAMatrixProduct(const ThorImplementation::Expression& x,
                                                      const ThorImplementation::Expression& filter,
                                                      const std::vector<uint64_t>& inputDims,
                                                      const std::vector<uint64_t>& filterDims,
                                                      const std::vector<uint64_t>& outputDims,
                                                      ThorImplementation::DataType computeDataType,
                                                      ThorImplementation::DataType dataType) {
    const uint64_t rank = filterDims.size() - 2, inputChannels = filterDims.front(), outputChannels = filterDims.back();
    uint64_t positions = inputDims.front(), taps = 1;
    for (uint64_t axis = 0; axis < rank; ++axis) {
        positions *= inputDims[1 + axis];
        taps *= filterDims[1 + axis];
    }
    const ThorImplementation::Expression product =
        ThorImplementation::Expression::matmul(x.reshape({positions, inputChannels}), filter.reshape({inputChannels, taps * outputChannels}),
                                               false, false, computeDataType, dataType);
    // The output's axes as (extent, stride in the product), an axis that goes on where the one before it ends as one with it.
    std::vector<uint64_t> extents, strides;
    const auto addAxis = [&](uint64_t extent, uint64_t stride) {
        if (extent == 1) return;
        if (!extents.empty() && strides.back() == extent * stride) {
            extents.back() *= extent;
            strides.back() = stride;
        } else {
            extents.push_back(extent);
            strides.push_back(stride);
        }
    };
    uint64_t positionStride = positions * taps * outputChannels / inputDims.front(), tapStride = taps * outputChannels;
    addAxis(inputDims.front(), positionStride);
    for (uint64_t axis = 0; axis < rank; ++axis) {
        positionStride /= inputDims[1 + axis];
        tapStride /= filterDims[1 + axis];
        addAxis(inputDims[1 + axis], positionStride);
        addAxis(filterDims[1 + axis], tapStride);
    }
    addAxis(outputChannels, 1);
    const ThorImplementation::Expression blocks = extents.size() > 1 ? product.stridedView(extents, strides) : product;
    return blocks.reshape(outputDims).withOutputDType(dataType);
}

// The layer as an expression: the backward-data pass of the convolution its weights are the filter of, on the layer's
// input, with the output's shape given (it is the geometry's shortest only without output padding); then the bias, the
// activation and the epilogue, as the convolutions'. Where every input position gives a block of its own, that or the matrix product
// it then is, whichever is the faster when the layer is placed (ConvTransposeForm).
// placed: the layer the expression is of, for whether its input wants a gradient, which its network settles after the stamp.
ThorImplementation::DynamicExpression buildConvolutionTransposeExpression(std::string layerType,
                                                                          std::vector<ConvolutionTransposeNd::Axis> axes,
                                                                          bool hasBias,
                                                                          uint32_t groups,
                                                                          ThorImplementation::DataType computeDataType,
                                                                          ThorImplementation::TensorPlacement placement,
                                                                          std::shared_ptr<Thor::Activation> activation,
                                                                          std::optional<ThorImplementation::Expression> epilogue,
                                                                          std::vector<std::string> epilogueAuxInputNames,
                                                                          bool inferenceOnly,
                                                                          std::shared_ptr<const std::weak_ptr<ThorImplementation::CustomLayer>> placed) {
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
                             [layerType = std::move(layerType),
                              axes = std::move(axes),
                              hasBias,
                              groups,
                              computeDataType,
                              placement,
                              activation = std::move(activation),
                              epilogue,
                              epilogueAuxInputNames = std::move(epilogueAuxInputNames),
                              inferenceOnly,
                              placed = std::move(placed)](
                                 const DynamicExpression::TensorMap& inputs,
                                 const DynamicExpression::TensorMap& outputs,
                                 Stream& stream) -> DynamicExpressionBuild {
        const uint64_t rank = axes.size();
        const Tensor& featureInputTensor = inputs.at("feature_input");
        const Tensor& wTensor = inputs.at("weights");
        const std::vector<uint64_t> inputDims = featureInputTensor.getDimensions();
        const std::vector<uint64_t> filterDims = wTensor.getDimensions();
        THOR_THROW_IF_FALSE(wTensor.getPlacement() == placement);
        THOR_THROW_IF_FALSE(featureInputTensor.getPlacement() == placement);

        if (inputDims.size() != rank + 2) {
            throw std::runtime_error(layerType + " expects feature_input to be [N, spatial..., C].");
        }
        if (filterDims.size() != rank + 2) {
            throw std::runtime_error(layerType + " expects weights to be [C, filter extents..., K / groups].");
        }
        if (groups == 0 || inputDims.back() != filterDims.front() || filterDims.front() % groups != 0) {
            throw std::runtime_error(layerType + " grouped channel geometry is invalid.");
        }

        // [N, spatial..., K]: each axis from the input's, the filter's and the layer's geometry.
        std::vector<uint64_t> outputDims = {inputDims.front()};
        for (uint64_t axis = 0; axis < rank; ++axis) {
            if (filterDims[1 + axis] != axes[axis].filter) {
                throw std::runtime_error(layerType + " weights do not have the layer's filter extents.");
            }
            const uint64_t extent = ConvolutionTransposeNd::computeOutputDimension(inputDims[1 + axis], axes[axis]);
            if (extent == 0) {
                throw std::runtime_error(layerType + " padding leaves no output along an axis.");
            }
            outputDims.push_back(extent);
        }
        outputDims.push_back(filterDims.back() * groups);

        std::optional<ImplDataType> featureOutputDType = std::nullopt;
        if (outputs.contains("feature_output")) {
            const Tensor& featureOutputTensor = outputs.at("feature_output");
            if (featureOutputTensor.getDimensions() != outputDims) {
                throw std::runtime_error(layerType + " feature_output shape does not match the implied transposed convolution output shape.");
            }
            THOR_THROW_IF_FALSE(featureOutputTensor.getPlacement() == placement);
            featureOutputDType = featureOutputTensor.getDescriptor().getDataType();
        }

        const ImplDataType weightsDType = wTensor.getDescriptor().getDataType();

        auto fin = Expression::input("feature_input");
        auto w = Expression::input("weights", weightsDType, weightsDType, convolutionParameterGradientDataType(weightsDType));

        std::optional<Expression> b = std::nullopt;
        if (hasBias) {
            const Tensor& bTensor = inputs.at("biases");
            if (bTensor.getDimensions().size() != 1 || bTensor.getDimensions()[0] != outputDims.back()) {
                throw std::runtime_error(layerType + " expects biases to be [K], one an output channel.");
            }
            const ImplDataType biasDType = bTensor.getDescriptor().getDataType();
            b = Expression::input("biases", biasDType, biasDType, convolutionParameterGradientDataType(biasDType));
        }

        const auto stride = [&](uint64_t axis) { return static_cast<int32_t>(axes[axis].stride); };
        const auto dilation = [&](uint64_t axis) { return static_cast<int32_t>(axes[axis].dilation); };
        const auto pre = [&](uint64_t axis) { return static_cast<int32_t>(axes[axis].prePadding); };
        const auto post = [&](uint64_t axis) { return static_cast<int32_t>(axes[axis].postPadding); };
        // The pass, or with a value its gradients alone: the value is then that expression's (Expression::conv2dBackwardData's `forward`).
        const auto backwardDataPass = [&](const std::optional<Expression>& value) {
            if (rank == 1) {
                const ThorImplementation::ConvolutionSpatial1d spatial{
                    .stride = stride(0), .dilation = dilation(0), .pre_padding = pre(0), .post_padding = post(0)};
                return Expression::conv1dBackwardData(w, fin, spatial, computeDataType, featureOutputDType, groups, outputDims, value);
            } else if (rank == 2) {
                const ThorImplementation::ConvolutionSpatial2d spatial{.stride_h = stride(0),
                                                                       .stride_w = stride(1),
                                                                       .dilation_h = dilation(0),
                                                                       .dilation_w = dilation(1),
                                                                       .pre_padding_h = pre(0),
                                                                       .post_padding_h = post(0),
                                                                       .pre_padding_w = pre(1),
                                                                       .post_padding_w = post(1)};
                return Expression::conv2dBackwardData(w, fin, spatial, computeDataType, featureOutputDType, groups, outputDims, value);
            } else if (rank == 3) {
                const ThorImplementation::ConvolutionSpatial3d spatial{.stride_d = stride(0),
                                                                       .stride_h = stride(1),
                                                                       .stride_w = stride(2),
                                                                       .dilation_d = dilation(0),
                                                                       .dilation_h = dilation(1),
                                                                       .dilation_w = dilation(2),
                                                                       .pre_padding_d = pre(0),
                                                                       .post_padding_d = post(0),
                                                                       .pre_padding_h = pre(1),
                                                                       .post_padding_h = post(1),
                                                                       .pre_padding_w = pre(2),
                                                                       .post_padding_w = post(2)};
                return Expression::conv3dBackwardData(w, fin, spatial, computeDataType, featureOutputDType, groups, outputDims, value);
            }
            throw std::runtime_error(layerType + " is a transposed convolution of rank 1, 2 or 3.");
        };

        for (const std::string& auxInputName : epilogueAuxInputNames) {
            const Tensor& auxTensor = inputs.at(auxInputName);
            if (auxTensor.getDimensions() != outputDims) {
                throw std::runtime_error(layerType + " epilogue auxiliary input '" + auxInputName +
                                         "' shape must match the layer's feature output shape.");
            }
            if (featureOutputDType.has_value() && auxTensor.getDescriptor().getDataType() != featureOutputDType.value()) {
                throw std::runtime_error(layerType + " epilogue auxiliary input '" + auxInputName +
                                         "' dtype must match the layer's feature output dtype.");
            }
            THOR_THROW_IF_FALSE(auxTensor.getPlacement() == placement);
        }
        // The layer's outputs from its value before the bias.
        const auto outputsOf = [&](Expression value) {
            if (b.has_value()) {
                // [K] against [N, spatial..., K].
                std::vector<uint64_t> leadingAxes(rank + 1);
                for (uint64_t axis = 0; axis <= rank; ++axis)
                    leadingAxes[axis] = axis;
                value = value + b->unsqueeze(leadingAxes);
            }
            if (activation != nullptr) {
                value = activation->toExpression(value);
            }
            if (epilogue.has_value()) {
                value = ConvolutionTransposeNd::applyEpilogue(value, epilogue.value());
            }
            if (featureOutputDType.has_value()) {
                value = value.withOutputDType(featureOutputDType.value());
            }
            return Expression::outputs({{"feature_output", value}}).physicalOutputs();
        };
        const auto built = [&](const ThorImplementation::PhysicalOutputs& layerOutputs) {
            return DynamicExpressionBuild{
                std::make_shared<FusedEquation>(FusedEquation::compile(layerOutputs, placement.getDeviceNum())),
                inputs,
                {},
                outputs,
                {},
            };
        };
        const ThorImplementation::PhysicalOutputs library = outputsOf(backwardDataPass(std::nullopt));

        using ThorImplementation::ConvTransposeForm;
        const ConvTransposeForm form = ThorImplementation::convTransposeForm();
        const bool inAGemmsDType = weightsDType == featureInputTensor.getDataType() && featureOutputDType.value_or(weightsDType) == weightsDType &&
                                   (weightsDType == ImplDataType::FP32 || weightsDType == ImplDataType::BF16 || weightsDType == ImplDataType::FP16);
        if (form == ConvTransposeForm::LIBRARY || !inAGemmsDType || !isBlocksOfAMatrixProduct(axes, groups)) {
            return built(library);
        }
        const Expression product = blocksOfAMatrixProduct(fin, w, inputDims, filterDims, outputDims, computeDataType, weightsDType);
        const auto mixed = [&]() { return outputsOf(backwardDataPass(product)); };
        // An FP16 filter gradient's operands are scaled in the library's pass and not in a GEMM.
        const bool gemmGradients = !inferenceOnly && weightsDType != ImplDataType::FP16;
        const ThorImplementation::PhysicalOutputs gemms = inferenceOnly || gemmGradients ? outputsOf(product) : mixed();
        if (form != ConvTransposeForm::RULE) {
            return built(form == ConvTransposeForm::MIXED && gemmGradients ? mixed() : gemms);
        }

        // Timed once a configuration, the library's passes first, so a tie is theirs.
        std::ostringstream configuration;
        configuration << "transposed,stride=";
        for (const ConvolutionTransposeNd::Axis& axis : axes) configuration << axis.stride << 'x';
        configuration << ",activation=" << (activation != nullptr ? activation->getLayerType() : std::string("-")) << ",epilogue=" << epilogue.has_value()
                      << ",compute=" << static_cast<int>(computeDataType);
        std::vector<std::string> otherInputs = {"weights"};
        if (inputs.contains("biases")) otherInputs.push_back("biases");
        otherInputs.insert(otherInputs.end(), epilogueAuxInputNames.begin(), epilogueAuxInputNames.end());
        const std::shared_ptr<ThorImplementation::CustomLayer> layer = placed->lock();
        THOR_THROW_IF_FALSE(layer != nullptr);
        const ThorImplementation::ConvNdLayerContestResult contest = ThorImplementation::convNdLayerContest(
            library, gemms, inputs, "feature_input", otherInputs, "feature_output", configuration.str(), /*training=*/!inferenceOnly,
            inferenceOnly || layer->givesInputGradient(0), stream, /*forms_mix=*/gemmGradients);
        using ThorImplementation::ConvNdLayerEngine;
        if (contest.forward == ConvNdLayerEngine::DIRECT) {
            return built(library);  // the contest's first
        }
        return built(contest.backward == ConvNdLayerEngine::DIRECT && gemmGradients ? mixed() : gemms);
    });
}

}  // namespace

uint64_t ConvolutionTransposeNd::computeOutputDimension(uint64_t inputSize, const Axis& axis) {
    THOR_THROW_IF_FALSE(inputSize > 0);
    THOR_THROW_IF_FALSE(axis.filter > 0);
    THOR_THROW_IF_FALSE(axis.stride > 0);
    THOR_THROW_IF_FALSE(axis.dilation > 0);
    const uint64_t effectiveFilter = static_cast<uint64_t>(axis.dilation) * (axis.filter - 1ULL) + 1ULL;
    const uint64_t unpadded = (inputSize - 1ULL) * axis.stride + effectiveFilter + axis.outputPadding;
    const uint64_t padding = static_cast<uint64_t>(axis.prePadding) + axis.postPadding;
    return unpadded > padding ? unpadded - padding : 0ULL;
}

void ConvolutionTransposeNd::resolveSamePadding(Axis& axis) {
    THOR_THROW_IF_FALSE(axis.filter > 0);
    THOR_THROW_IF_FALSE(axis.stride > 0);
    THOR_THROW_IF_FALSE(axis.dilation > 0);
    // A convolution with samePadding() of an input stride times as long as this layer's: its windows cover
    // (n - 1) * stride + effectiveFilter of its n * stride, and what is over is its padding, the odd one after.
    const uint64_t effectiveFilter = static_cast<uint64_t>(axis.dilation) * (axis.filter - 1ULL) + 1ULL;
    const uint64_t totalPadding = effectiveFilter > axis.stride ? effectiveFilter - axis.stride : 0ULL;
    axis.prePadding = static_cast<uint32_t>(totalPadding / 2ULL);
    axis.postPadding = static_cast<uint32_t>(totalPadding - axis.prePadding);
    axis.outputPadding = effectiveFilter < axis.stride ? static_cast<uint32_t>(axis.stride - effectiveFilter) : 0u;
}

void ConvolutionTransposeNd::validateEpilogueAuxInputName(const std::string& inputName) {
    if (inputName.empty()) {
        throw std::invalid_argument("A transposed convolution's epilogue auxiliary input name cannot be empty.");
    }
    if (inputName.rfind("__", 0) == 0) {
        throw std::invalid_argument("A transposed convolution's epilogue auxiliary input names cannot start with __: " + inputName + ".");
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
        throw std::invalid_argument("A transposed convolution's epilogue auxiliary input name is reserved: " + inputName + ".");
    }
}

std::vector<std::string> ConvolutionTransposeNd::epilogueAuxInputNames() const {
    std::vector<std::string> names;
    names.reserve(epilogueInputBindings.size());
    for (const auto& [name, tensor] : epilogueInputBindings) {
        (void)tensor;
        names.push_back(name);
    }
    return names;
}

std::vector<uint64_t> ConvolutionTransposeNd::outputDimensions(const std::vector<uint64_t>& inputDimensions) const {
    THOR_THROW_IF_FALSE(inputDimensions.size() == axes.size() + 1);
    std::vector<uint64_t> dimensions;
    for (uint64_t axis = 0; axis < axes.size(); ++axis)
        dimensions.push_back(computeOutputDimension(inputDimensions[axis], axes[axis]));
    dimensions.push_back(numOutputChannels);
    return dimensions;
}

void ConvolutionTransposeNd::configure(Settings settings) {
    const std::string layerType = getLayerType();
    const uint32_t rank = settings.rank();
    THOR_THROW_IF_FALSE(settings.network.has_value());
    THOR_THROW_IF_FALSE(!settings.featureInputs.empty());
    THOR_THROW_IF_FALSE(settings.numOutputChannels.has_value());
    for (uint32_t axis = 0; axis < rank; ++axis)
        THOR_THROW_IF_FALSE(settings.filter[axis].has_value());

    // Unspecified padding is VALID/no padding, as the convolutions'.
    if (!settings.paddingMode.has_value())
        settings.paddingMode = ConvolutionPaddingMode::VALID;
    if (!settings.groups.has_value())
        settings.groups = 1;
    if (!settings.hasBias.has_value())
        settings.hasBias = false;
    if (!settings.computeDataType.has_value())
        settings.computeDataType = DataType::FP32;
    if (settings.weightsInitializer == nullptr)
        settings.weightsInitializer = Glorot::Builder().build();
    if (settings.biasesInitializer == nullptr)
        settings.biasesInitializer = defaultBiasInitializer();
    // Swish by default, the convolutions' default (Convolution2d::Builder::build has the reasons).
    if (!settings.activation && !settings.activationExplicitlyRemoved)
        settings.activation = Swish::Builder().build();
    Activation::requireLearningLayerFusion(settings.activation, layerType);
    if (!settings.dropProportion.has_value())
        settings.dropProportion = 0.0f;
    if (!settings.useBatchNormalization.has_value())
        settings.useBatchNormalization = false;
    if (settings.useBatchNormalization.value()) {
        // As the convolutions': the normalization subtracts each channel's mean, so a bias in front of it changes
        // nothing, and it sits between the sums and the activation, where an epilogue would have to run.
        if (settings.hasBias.value())
            throw std::invalid_argument(layerType +
                                        " with batchNormalization() has no bias: the normalization removes it, and its shift is the bias.");
        if (settings.epilogue.has_value() || !settings.epilogueInputBindings.empty())
            throw std::invalid_argument(layerType +
                                        " with batchNormalization() takes no epilogue: the normalization runs between the "
                                        "convolution and its activation. Apply the epilogue in a layer after it.");
    }
    if (!settings.epilogueInputBindings.empty() && settings.featureInputs.size() != 1) {
        throw std::invalid_argument(layerType + " epilogue auxiliary inputs currently require exactly one feature input.");
    }
    if (settings.epilogue.has_value()) {
        validateEpilogueExpression(settings.epilogue.value(), settings.epilogueAuxInputNames());
    } else if (!settings.epilogueInputBindings.empty()) {
        throw std::invalid_argument(layerType + " epilogue_inputs were provided without an epilogue expression.");
    }

    featureInputs = settings.featureInputs;
    numOutputChannels = settings.numOutputChannels.value();
    groups = settings.groups.value();
    paddingMode = settings.paddingMode.value();
    axes.assign(rank, Axis{});
    for (uint32_t axis = 0; axis < rank; ++axis) {
        Axis& a = axes[axis];
        a.filter = settings.filter[axis].value();
        a.stride = settings.stride[axis].value_or(1u);
        a.dilation = settings.dilation[axis].value_or(1u);
        if (a.filter == 0)
            throw std::invalid_argument(layerType + " requires a filter of at least one tap along every axis.");
        switch (paddingMode) {
            case ConvolutionPaddingMode::VALID:
                a.outputPadding = settings.outputPadding[axis].value_or(0u);
                break;
            case ConvolutionPaddingMode::SAME_UPPER:
                if (settings.outputPadding[axis].has_value())
                    throw std::invalid_argument(layerType +
                                                " with samePadding() takes no output padding: its output is stride times its input.");
                resolveSamePadding(a);
                break;
            case ConvolutionPaddingMode::EXPLICIT:
                a.prePadding = settings.explicitPadding[axis].first;
                a.postPadding = settings.explicitPadding[axis].second;
                a.outputPadding = settings.outputPadding[axis].value_or(0u);
                break;
        }
        // The convolution this transposes takes the output back to the input only then: a stride's worth of extents
        // share an input extent, and no more.
        if (a.outputPadding >= a.stride)
            throw std::invalid_argument(layerType + " requires an output padding less than the stride along its axis.");
        if (computeOutputDimension(featureInputs[0].getDimensions()[axis], a) == 0)
            throw std::invalid_argument(layerType + " padding leaves no output along an axis.");
    }

    hasBias = settings.hasBias.value();
    computeDataType = settings.computeDataType.value();
    weightsInitializer = settings.weightsInitializer->clone();
    biasInitializer = settings.biasesInitializer->clone();
    activation = settings.activation;
    dropProportion = settings.dropProportion.value();
    useBatchNormalization = settings.useBatchNormalization.value();
    batchNormExponentialRunningAverageFactor = settings.batchNormExponentialRunningAverageFactor;
    batchNormEpsilon = settings.batchNormEpsilon;
    epilogue = settings.epilogue;
    epilogueInputBindings = settings.epilogueInputBindings;
    // When this layer gets a specific optimizer, set it now, otherwise network will attach the network default optimizer to it.
    weightsOptimizer = settings.weightsOptimizer;
    biasesOptimizer = settings.biasesOptimizer;

    const DataType layerDataType = featureInputs.front().getDataType();
    if (computeDataType == DataType::TF32 && layerDataType != DataType::FP32)
        throw std::invalid_argument(layerType + " TF32 compute requires FP32 input/weights/output storage.");
    const uint64_t inputChannels = featureInputs.front().getDimensions()[rank];
    if (numOutputChannels == 0 || inputChannels % groups != 0 || numOutputChannels % groups != 0)
        throw std::invalid_argument(layerType + " requires input and output channels divisible by groups.");

    if (isMultiLayer()) {
        buildSupportLayersAndAddToNetwork(settings);
        return;
    }

    // [C_in, filter extents..., C_out / groups]: the filter of the convolution this layer transposes.
    std::vector<uint64_t> weightsShape = {inputChannels};
    for (const Axis& a : axes)
        weightsShape.push_back(a.filter);
    weightsShape.push_back(numOutputChannels / groups);
    ParameterSpecification::Builder weightsParameterBuilder;
    weightsParameterBuilder.name("weights").shape(weightsShape).dtype(layerDataType).initializer(weightsInitializer).trainable(true);
    if (weightsOptimizer != nullptr)
        weightsParameterBuilder.optimizer(weightsOptimizer);
    addParameter(std::make_shared<ParameterSpecification>(weightsParameterBuilder.build()));

    if (hasBias) {
        ParameterSpecification::Builder biasesParameterBuilder;
        biasesParameterBuilder.name("biases").shape({numOutputChannels}).dtype(layerDataType).initializer(biasInitializer).trainable(true);
        if (biasesOptimizer != nullptr)
            biasesParameterBuilder.optimizer(biasesOptimizer);
        addParameter(std::make_shared<ParameterSpecification>(biasesParameterBuilder.build()));
    }

    initialized = true;

    const std::vector<uint64_t> outputDims = outputDimensions(featureInputs[0].getDimensions());
    for (uint32_t i = 0; i < featureInputs.size(); ++i) {
        featureOutputs.push_back(Tensor(layerDataType, outputDims));
        outputTensorFromInputTensor[featureInputs[i]] = featureOutputs[i];
        inputTensorFromOutputTensor[featureOutputs[i]] = featureInputs[i];
    }
    for (const auto& [name, tensor] : epilogueInputBindings) {
        (void)name;
        THOR_THROW_IF_FALSE(tensor.getDataType() == layerDataType);
        THOR_THROW_IF_FALSE(tensor.getDimensions() == featureOutputs[0].getDimensions());
        outputTensorFromInputTensor[tensor] = featureOutputs[0];
    }

    standaloneLayerFeatureInputs = featureInputs;
    standaloneLayerFeatureOutputs = getFeatureOutputs();

    addToNetwork(settings.network.value());
}

void ConvolutionTransposeNd::buildSupportLayersAndAddToNetwork(const Settings& settings) {
    Network* network = settings.network.value();

    // The transposed convolution alone, a layer of its own in the network: with batch normalization its sums (the
    // activation is the normalization's, or a layer after it; configure refused a bias and an epilogue), without it the
    // activation and the epilogue are its own.
    Settings alone = settings;
    alone.useBatchNormalization = false;
    alone.batchNormExponentialRunningAverageFactor = std::nullopt;
    alone.batchNormEpsilon = std::nullopt;
    alone.dropProportion = 0.0f;
    if (activation != nullptr && !useBatchNormalization) {
        alone.activation = std::dynamic_pointer_cast<Activation>(activation->clone());
        alone.activationExplicitlyRemoved = false;
    } else {
        alone.activation = nullptr;
        alone.activationExplicitlyRemoved = true;
    }
    const std::shared_ptr<ConvolutionTransposeNd> convolution = emptyLayerOfThisRank();
    convolution->configure(alone);
    this->id = convolution->getId();
    // This layer's parameters are that layer's.
    for (const std::shared_ptr<ParameterSpecification>& parameter : convolution->getParameters())
        addParameter(parameter);
    initialized = true;

    standaloneLayerFeatureInputs = convolution->featureInputs;
    standaloneLayerFeatureOutputs = convolution->getFeatureOutputs();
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

std::vector<Tensor> ConvolutionTransposeNd::getFeatureInputs() const {
    std::vector<Tensor> inputs = featureInputs;
    inputs.reserve(inputs.size() + epilogueInputBindings.size());
    for (const auto& [name, tensor] : epilogueInputBindings) {
        (void)name;
        inputs.push_back(tensor);
    }
    return inputs;
}

std::vector<uint32_t> ConvolutionTransposeNd::inputPortIndicesForTensor(Tensor tensor) const {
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

Tensor ConvolutionTransposeNd::getFeatureOutput(Tensor inputTensor) const {
    std::map<Tensor, Tensor>::const_iterator it = outputTensorFromInputTensor.find(inputTensor);
    if (it == outputTensorFromInputTensor.end()) {
        throw std::runtime_error("Tensor is not connected to this " + getLayerType() + " layer.");
    }
    return it->second;
}

std::vector<Tensor> ConvolutionTransposeNd::getOutputsFromInput(Tensor inputTensor) {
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

void ConvolutionTransposeNd::informThatInputConnectionMade(Tensor inputTensor) {
    if (epilogueInputBindings.empty()) {
        return;
    }
    std::vector<uint32_t> ports = inputPortIndicesForTensor(inputTensor);
    if (ports.empty()) {
        throw std::runtime_error(getLayerType() + " informed of connection for unknown input tensor.");
    }
    for (uint32_t port : ports) {
        connectedInputPortIndices.insert(port);
    }
}

void ConvolutionTransposeNd::resetGraphTraversalState() {
    connectedInputPortIndices.clear();
    emittedFeatureOutputAfterAllInputsConnected = false;
    nextInputConnectionCursorByTensorOriginalId.clear();
}

int ConvolutionTransposeNd::getConnectionType(Tensor connectingTensor) const {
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
    throw std::runtime_error("Tensor is not connected to this " + getLayerType() + " layer.");
}

std::shared_ptr<ThorImplementation::Layer> ConvolutionTransposeNd::stamp(ThorImplementation::TensorPlacement placement,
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

    std::vector<std::string> inputNames = {"feature_input"};
    const std::vector<std::string> auxNames = epilogueAuxInputNames();
    inputNames.insert(inputNames.end(), auxNames.begin(), auxNames.end());
    const auto placed = std::make_shared<std::weak_ptr<ThorImplementation::CustomLayer>>();
    std::shared_ptr<ThorImplementation::CustomLayer> physicalLayer = std::make_shared<ThorImplementation::CustomLayer>(
        buildConvolutionTransposeExpression(getLayerType(), axes, hasBias, groups, computeDataType, placement, activation, epilogue, auxNames,
                                            inferenceOnly, placed),
        inputNames,
        std::vector<std::string>{"feature_output"},
        placement,
        physicalParameters,
        inferenceOnly,
        getId());
    *placed = physicalLayer;
    physicalLayer->setLayerName(getLayerType());
    return physicalLayer;
}

json ConvolutionTransposeNd::architectureJson() const {
    json j;
    j["factory"] = Layer::Factory::Learning.value();
    j["version"] = getLayerVersion();
    j["layer_type"] = serializedLayerType();
    j["layer_name"] = string("layer") + to_string(getId());
    // Each an entry an axis, the layer's outermost first; padding a [pre, post] pair an axis.
    json filterSize = json::array(), stride = json::array(), dilation = json::array(), padding = json::array(),
         outputPadding = json::array();
    for (const Axis& a : axes) {
        filterSize.push_back(a.filter);
        stride.push_back(a.stride);
        dilation.push_back(a.dilation);
        json prePost = json::array();
        prePost.push_back(a.prePadding);
        prePost.push_back(a.postPadding);
        padding.push_back(prePost);
        outputPadding.push_back(a.outputPadding);
    }
    j["filter_size"] = filterSize;
    j["stride"] = stride;
    j["dilation"] = dilation;
    j["padding_mode"] = paddingModeName(paddingMode);
    j["padding"] = padding;
    j["output_padding"] = outputPadding;
    j["num_output_channels"] = numOutputChannels;
    j["groups"] = groups;
    j["has_bias"] = hasBias;
    j["compute_data_type"] = computeDataType;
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

    json outputs = json::array();
    for (uint32_t i = 0; i < standaloneLayerFeatureOutputs.size(); ++i) {
        outputs.push_back(standaloneLayerFeatureOutputs[i].architectureJson());
    }
    j["outputs"] = outputs;

    j["parameters"] = getParametersArchitectureJson()["parameters"];

    return j;
}

json ConvolutionTransposeNd::serialize(thor_file::TarWriter& archiveWriter,
                                       Stream stream,
                                       bool saveOptimizerState,
                                       ThorImplementation::StampedNetwork& stampedNetwork) const {
    json j = architectureJson();
    Parameterizable::serializeParameters(j["parameters"], archiveWriter, stream, saveOptimizerState, stampedNetwork, "layer" + to_string(getId()));
    return j;
}

void ConvolutionTransposeNd::deserializeFrom(uint32_t rank,
                                             shared_ptr<thor_file::TarReader>& archiveReader,
                                             const json& j,
                                             Network* network) {
    const std::string layerType = getLayerType();
    if (j.at("version").get<std::string>() != "1.0.0")
        throw runtime_error("Unsupported version in " + layerType + "::deserialize: " + j["version"].get<std::string>());
    if (j.at("layer_type").get<std::string>() != serializedLayerType())
        throw runtime_error("Layer type mismatch in " + layerType + "::deserialize: " + j.at("layer_type").get<std::string>());
    if (!j.is_object() || j.size() != 20 || j.at("factory") != Layer::Factory::Learning.value())
        throw runtime_error(layerType + " record has unexpected or missing fields.");

    for (const json& epilogueInputJson : j.at("epilogue_inputs")) {
        if (!epilogueInputJson.is_object() || epilogueInputJson.size() != 2)
            throw runtime_error(layerType + " epilogue auxiliary binding schema is invalid.");
        std::string inputName = epilogueInputJson.at("name").get<std::string>();
        validateEpilogueAuxInputName(inputName);
        const json& tensorJson = epilogueInputJson.at("tensor");
        Tensor tensor = network->getApiTensorByOriginalId(tensorJson.at("id").get<uint64_t>());
        SegmentedPrimitiveDetail::requireTensorReference(tensorJson, tensor, layerType.c_str());
        epilogueInputBindings.emplace_back(inputName, tensor);
    }
    if (!j.at("epilogue").is_null()) {
        ThorImplementation::ExpressionDefinition epilogueDefinition =
            ThorImplementation::ExpressionDefinition::deserialize(j.at("epilogue"));
        epilogue = epilogueExpressionFromDefinition(epilogueDefinition, epilogueAuxInputNames());
    } else if (!epilogueInputBindings.empty()) {
        throw runtime_error(layerType + " serialized epilogue_inputs require a non-null epilogue expression.");
    }

    const json& filterSize = j.at("filter_size");
    const json& stride = j.at("stride");
    const json& dilation = j.at("dilation");
    const json& padding = j.at("padding");
    const json& outputPadding = j.at("output_padding");
    for (const json* perAxis : {&filterSize, &stride, &dilation, &padding, &outputPadding}) {
        if (!perAxis->is_array() || perAxis->size() != rank)
            throw runtime_error(layerType + " serialized geometry must have one entry an axis.");
    }
    paddingMode = paddingModeFromName(j.at("padding_mode").get<std::string>(), layerType);
    axes.assign(rank, Axis{});
    for (uint32_t axis = 0; axis < rank; ++axis) {
        Axis& a = axes[axis];
        if (!padding[axis].is_array() || padding[axis].size() != 2)
            throw runtime_error(layerType + " serialized padding must be a [pre, post] pair an axis.");
        a.filter = filterSize[axis].get<uint32_t>();
        a.stride = stride[axis].get<uint32_t>();
        a.dilation = dilation[axis].get<uint32_t>();
        a.prePadding = padding[axis].at(size_t{0}).get<uint32_t>();
        a.postPadding = padding[axis].at(size_t{1}).get<uint32_t>();
        a.outputPadding = outputPadding[axis].get<uint32_t>();
        if (a.filter == 0 || a.stride == 0 || a.dilation == 0)
            throw runtime_error(layerType + " serialized filter size, stride and dilation must be positive.");
        if (a.outputPadding >= a.stride)
            throw runtime_error(layerType + " serialized output padding must be less than the stride.");
        if (paddingMode == ConvolutionPaddingMode::VALID && (a.prePadding != 0 || a.postPadding != 0))
            throw runtime_error(layerType + " serialized VALID padding must resolve to zero padding.");
        if (paddingMode == ConvolutionPaddingMode::SAME_UPPER) {
            Axis expected = a;
            resolveSamePadding(expected);
            if (!(expected == a))
                throw runtime_error(layerType + " serialized SAME_UPPER padding does not match its stride, dilation, and filter.");
        }
    }
    numOutputChannels = j.at("num_output_channels").get<uint32_t>();
    groups = j.at("groups").get<uint32_t>();
    if (groups == 0)
        throw runtime_error(layerType + " serialized groups must be positive.");
    hasBias = j.at("has_bias").get<bool>();
    computeDataType = j.at("compute_data_type").get<DataType>();
    if (computeDataType != DataType::FP32 && computeDataType != DataType::TF32)
        throw runtime_error(layerType + " serialized compute_data_type must be fp32 or tf32.");

    if (!j.at("activation").is_null()) {
        activation = Activation::deserializeTemplate(j.at("activation"));
        Activation::requireLearningLayerFusion(activation, layerType);
    }

    for (const json& inputJson : j.at("inputs")) {
        Tensor input = network->getApiTensorByOriginalId(inputJson.at("id").get<uint64_t>());
        SegmentedPrimitiveDetail::requireTensorReference(inputJson, input, layerType.c_str());
        featureInputs.push_back(input);
        standaloneLayerFeatureInputs.push_back(input);
    }
    if (featureInputs.empty() || featureInputs.front().getDimensions().size() != rank + 1 ||
        featureInputs.front().getDimensions()[rank] % groups != 0 || numOutputChannels == 0 || numOutputChannels % groups != 0)
        throw runtime_error(layerType + " serialized grouped channel geometry is invalid.");
    if (computeDataType == DataType::TF32 && featureInputs.front().getDataType() != DataType::FP32)
        throw runtime_error(layerType + " serialized TF32 compute requires FP32 input/weights/output storage.");
    const std::vector<uint64_t> expectedOutputDims = outputDimensions(featureInputs.front().getDimensions());
    for (const json& outputJson : j.at("outputs")) {
        Tensor output = Tensor::deserialize(outputJson, archiveReader.get());
        if (output.getDimensions() != expectedOutputDims)
            throw runtime_error(layerType + " serialized output shape does not match its input shape and geometry.");
        featureOutputs.push_back(output);
        standaloneLayerFeatureOutputs.push_back(output);
    }
    if (featureInputs.size() != featureOutputs.size()) {
        throw runtime_error(layerType + " deserialize expected equal numbers of inputs and outputs.");
    }
    for (uint32_t i = 0; i < featureInputs.size(); ++i) {
        outputTensorFromInputTensor[featureInputs[i]] = featureOutputs[i];
        inputTensorFromOutputTensor[featureOutputs[i]] = featureInputs[i];
    }
    if (!epilogueInputBindings.empty()) {
        if (featureOutputs.size() != 1) {
            throw runtime_error(layerType + " serialized epilogue_inputs require exactly one primary output.");
        }
        for (const auto& [name, tensor] : epilogueInputBindings) {
            (void)name;
            if (tensor.getDataType() != featureOutputs[0].getDataType()) {
                throw runtime_error(layerType + " serialized epilogue input dtype does not match the layer's output dtype.");
            }
            if (tensor.getDimensions() != featureOutputs[0].getDimensions()) {
                throw runtime_error(layerType + " serialized epilogue input shape does not match the layer's output shape.");
            }
            outputTensorFromInputTensor[tensor] = featureOutputs[0];
        }
    }

    const json& parametersJson = j.at("parameters");
    if (!parametersJson.is_object()) {
        throw runtime_error(layerType + " parameters must be an object keyed by parameter name.");
    }
    for (auto it = parametersJson.begin(); it != parametersJson.end(); ++it) {
        ParameterSpecification parameter = ParameterSpecification::deserialize(it.value(), archiveReader);
        addParameter(std::make_shared<ParameterSpecification>(std::move(parameter)));
    }
    if (!hasParameter("weights")) {
        throw runtime_error(layerType + " deserialize did not find required weights parameter.");
    }
    if (hasBias && !hasParameter("biases")) {
        throw runtime_error(layerType + " deserialize did not find required biases parameter.");
    }

    initialized = true;
    addToNetwork(network);
}

}  // namespace Thor

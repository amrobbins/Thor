#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Api/Layers/Learning/Convolution3d.h"
#include "DeepLearning/Api/Layers/Learning/ConvolutionEnd.h"
#include "DeepLearning/Api/Layers/Utility/BatchNormalization.h"
#include "DeepLearning/Api/Layers/Utility/DropOut.h"
#include "DeepLearning/Api/Layers/Utility/SegmentedPrimitiveCommon.h"
#include "Utilities/Expression/ConvNdLayerContest.h"
#include "Utilities/Expression/DirectConv1dEpilogue.h"
#include "Utilities/Expression/DirectConvNdStage.h"
#include "Utilities/Expression/ForwardAsBackwardDataFilter.h"
#include "Utilities/Expression/ForwardAsBackwardDataFilterTensor.h"
#include <algorithm>
#include <functional>
#include <memory>
#include <optional>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace std;
using json = nlohmann::json;

namespace Thor {

namespace {

// The index a forward as a backward-data pass gathers its filter by: an input of the layer's expression that the layer
// makes itself (internal, by its name).
constexpr const char* kFilterTranspositionInput = "__weights_transposition";
// The other convolution's filter itself, where the layer keeps it in a tensor of its own (an inference layer:
// ForwardAsBackwardDataFilterTensor.h): an input the layer makes too, written by its pre-forward hook.
constexpr const char* kOtherWayFilterInput = "__weights_other_way";

ThorImplementation::DynamicExpression buildConvolution3dExpression(bool hasBias,
                                                                    uint32_t groups,
                                                                    ThorImplementation::ConvolutionSpatial3d spatial,
                                                                    ThorImplementation::DataType computeDataType,
                                                                    ThorImplementation::TensorPlacement placement,
                                                                    std::shared_ptr<Thor::Activation> activation,
                                                                    std::optional<ThorImplementation::Expression> epilogue,
                                                                    std::vector<std::string> epilogueAuxInputNames,
                                                                    ConvolutionDirectKernels directKernels,
                                                                    bool inferenceOnly,
                                                                    std::function<uint64_t()> filterGeneration) {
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
                              placement,
                              activation = std::move(activation),
                              epilogue,
                              epilogueAuxInputNames = std::move(epilogueAuxInputNames),
                              directKernels = std::move(directKernels),
                              inferenceOnly,
                              filterGeneration = std::move(filterGeneration)](
                                 const DynamicExpression::TensorMap& inputs,
                                 const DynamicExpression::TensorMap& outputs,
                                 Stream& stream) -> DynamicExpressionBuild {

        const Tensor& featureInputTensor = inputs.at("feature_input");
        const Tensor& wTensor = inputs.at("weights");
        THOR_THROW_IF_FALSE(wTensor.getPlacement() == placement);

        if (featureInputTensor.getDimensions().size() != 5) {
            throw std::runtime_error("Convolution3d expects feature_input to be 5D [N, D, H, W, C].");
        }
        if (wTensor.getDimensions().size() != 5) {
            throw std::runtime_error("Convolution3d expects weights to be 5D [K, T, R, S, C/groups].");
        }
        if (groups == 0 || featureInputTensor.getDimensions()[4] != wTensor.getDimensions()[4] * groups ||
            wTensor.getDimensions()[0] % groups != 0) {
            throw std::runtime_error("Convolution3d grouped channel geometry is invalid.");
        }
        THOR_THROW_IF_FALSE(featureInputTensor.getPlacement() == placement);

        auto outputDimension = [](uint64_t inputSize,
                                  uint64_t filterSize,
                                  int32_t stride,
                                  int32_t dilation,
                                  int32_t prePadding,
                                  int32_t postPadding,
                                  const char *axis) -> uint64_t {
            if (filterSize == 0 || stride <= 0 || dilation <= 0 || prePadding < 0 || postPadding < 0) {
                throw std::runtime_error(std::string("Convolution3d has invalid ") + axis + " spatial geometry.");
            }
            const uint64_t effectiveFilter =
                static_cast<uint64_t>(dilation) * (filterSize - 1ULL) + 1ULL;
            const uint64_t paddedInput =
                inputSize + static_cast<uint64_t>(prePadding) + static_cast<uint64_t>(postPadding);
            if (effectiveFilter > paddedInput) {
                throw std::runtime_error(std::string("Convolution3d effective ") + axis +
                                         " filter is larger than the padded input.");
            }
            return 1ULL + (paddedInput - effectiveFilter) / static_cast<uint64_t>(stride);
        };

        const uint64_t expectedOutputDepth = outputDimension(featureInputTensor.getDimensions()[1],
                                                             wTensor.getDimensions()[1],
                                                             spatial.stride_d,
                                                             spatial.dilation_d,
                                                             spatial.pre_padding_d,
                                                             spatial.post_padding_d,
                                                             "depth");
        const uint64_t expectedOutputRows = outputDimension(featureInputTensor.getDimensions()[2],
                                                            wTensor.getDimensions()[2],
                                                            spatial.stride_h,
                                                            spatial.dilation_h,
                                                            spatial.pre_padding_h,
                                                            spatial.post_padding_h,
                                                            "height");
        const uint64_t expectedOutputCols = outputDimension(featureInputTensor.getDimensions()[3],
                                                            wTensor.getDimensions()[3],
                                                            spatial.stride_w,
                                                            spatial.dilation_w,
                                                            spatial.pre_padding_w,
                                                            spatial.post_padding_w,
                                                            "width");
        std::optional<ImplDataType> featureOutputDType = std::nullopt;

        if (outputs.contains("feature_output")) {
            const Tensor& featureOutputTensor = outputs.at("feature_output");
            if (featureOutputTensor.getDimensions().size() != 5) {
                throw std::runtime_error("Convolution3d expects feature_output to be 5D [N, D, H, W, K].");
            }
            if (featureOutputTensor.getDimensions()[0] != featureInputTensor.getDimensions()[0] ||
                featureOutputTensor.getDimensions()[1] != expectedOutputDepth ||
                featureOutputTensor.getDimensions()[2] != expectedOutputRows ||
                featureOutputTensor.getDimensions()[3] != expectedOutputCols ||
                featureOutputTensor.getDimensions()[4] != wTensor.getDimensions()[0]) {
                throw std::runtime_error("Convolution3d feature_output shape does not match the implied convolution output shape.");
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
            if (bTensor.getDimensions().size() != 1) {
                throw std::runtime_error("Convolution3d expects biases to be 1D [K].");
            }
            if (bTensor.getDimensions()[0] != wTensor.getDimensions()[0]) {
                throw std::runtime_error("Convolution3d bias size must match number of output channels.");
            }
            const ImplDataType biasDType = bTensor.getDescriptor().getDataType();
            b = Expression::input("biases", biasDType, biasDType, convolutionParameterGradientDataType(biasDType));
        }

        // The direct kernels' expression, where they are the layer's engine or a candidate for it: one stage a
        // direction, the bias and the epilogue in the forward's launch (no auxiliary inputs here).
        using ThorImplementation::ConvNdLayerChoice;
        using ThorImplementation::ConvNdLayerEngine;
        const auto& [directEpilogue, directChoice, inputGradient] = directKernels.route();
        std::optional<ThorImplementation::PhysicalOutputs> directOutputs;
        if (directEpilogue.has_value()) {
            const Expression direct = Expression::directConv3d(fin, w, b, spatial, groups, directEpilogue.value(), featureOutputDType);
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

        for (const std::string& auxInputName : epilogueAuxInputNames) {
            const Tensor& auxTensor = inputs.at(auxInputName);
            const std::vector<uint64_t> expectedAuxShape = {
                featureInputTensor.getDimensions()[0], expectedOutputDepth, expectedOutputRows, expectedOutputCols, wTensor.getDimensions()[0]};
            if (auxTensor.getDimensions() != expectedAuxShape) {
                throw std::runtime_error("Convolution3d epilogue auxiliary input '" + auxInputName +
                                         "' shape must match the convolution feature output shape.");
            }
            if (featureOutputDType.has_value() && auxTensor.getDataType() != featureOutputDType.value()) {
                throw std::runtime_error("Convolution3d epilogue auxiliary input '" + auxInputName +
                                         "' dtype must match the convolution feature output dtype.");
            }
            THOR_THROW_IF_FALSE(auxTensor.getPlacement() == placement);
        }
        // What follows the convolution's value, whichever engine computed it: the bias, the activation, the epilogue.
        const auto afterTheConvolution = [&](Expression value) {
            if (b.has_value()) {
                value = value + b->unsqueeze({0, 1, 2, 3});
            }
            if (activation != nullptr) {
                value = activation->toExpression(value);
            }
            if (epilogue.has_value()) {
                value = Convolution3d::applyEpilogue(value, epilogue.value());
            }
            if (featureOutputDType.has_value()) {
                value = value.withOutputDType(featureOutputDType.value());
            }
            return value;
        };
        const Expression fout = afterTheConvolution(Expression::conv3d(fin, w, spatial, computeDataType, featureOutputDType, groups));

        auto expressionOutputs = Expression::outputs({{"feature_output", fout}});

        // A layer of groups that the direct kernels do not run, at stride 1 with as many zeros behind an axis as before
        // it: the forward as the backward-data pass of the convolution the other way round, where that is the faster
        // (ConvNdLayerContest.h, convForwardAsBackwardData). cuDNN's forward engines are not its backward-data engines:
        // a 3x3x3 of 512 channels in 32 groups at 2x7x7 takes 47 us forward and 6 us this way
        // (plans/Thor_Convolution_Performance_Log238). The other convolution's filter is this one's with its taps
        // reversed and each group's input and output channels exchanged, and the layer's parameter stays what it is. A
        // training layer gathers the other filter from it by a constant index, one small kernel in front of the
        // convolution, every step; an inference layer writes it when its weights change, into a tensor of its own. A
        // training layer's gradients stay the convolution's own: the pass is its value (Expression::conv3d's `forward`),
        // no more.
        using ThorImplementation::ConvForwardAsBackwardData;
        const ConvForwardAsBackwardData asBackwardDataSetting = ThorImplementation::convForwardAsBackwardData();
        const std::vector<uint64_t>& filterDims = wTensor.getDimensions();
        const auto sameOnBothSides = [](int32_t stride, int32_t dilation, int32_t prePadding, int32_t postPadding, uint64_t taps) {
            return stride == 1 && prePadding == postPadding && taps % 2 == 1 &&
                   static_cast<int64_t>(prePadding) * 2 == static_cast<int64_t>(dilation) * static_cast<int64_t>(taps - 1);
        };
        const bool asBackwardDataApplies =
            !directOutputs.has_value() && groups > 1 && asBackwardDataSetting != ConvForwardAsBackwardData::NEVER &&
            sameOnBothSides(spatial.stride_d, spatial.dilation_d, spatial.pre_padding_d, spatial.post_padding_d, filterDims[1]) &&
            sameOnBothSides(spatial.stride_h, spatial.dilation_h, spatial.pre_padding_h, spatial.post_padding_h, filterDims[2]) &&
            sameOnBothSides(spatial.stride_w, spatial.dilation_w, spatial.pre_padding_w, spatial.post_padding_w, filterDims[3]);
        if (asBackwardDataApplies) {
            const uint64_t outputChannels = filterDims[0], taps = filterDims[1] * filterDims[2] * filterDims[3], groupInputs = filterDims[4];
            // The other convolution's filter as the pass reads it; what the pass's form is stamped on; what the two forms
            // read between them (the contest's operands); and the input among those that the layer makes itself.
            std::optional<Expression> otherWayFilter;
            DynamicExpression::TensorMap passInputs = inputs;
            DynamicExpression::TensorMap bothFormsInputs = inputs;
            std::string madeInput;
            std::shared_ptr<ThorImplementation::ForwardAsBackwardDataFilterTensor> writtenOnce;
            if (inferenceOnly) {
                // An inference layer's filter changes when it is initialized, copied or loaded: the other filter is a
                // tensor of the layer's, written then by its pre-forward hook, and the forward reads it in the filter's
                // place. No kernel of the forward gathers it (4 to 5 us a forward: Log 244).
                writtenOnce = std::make_shared<ThorImplementation::ForwardAsBackwardDataFilterTensor>(wTensor, groups, filterGeneration);
                otherWayFilter = Expression::input(kOtherWayFilterInput, weightsDType, weightsDType);
                madeInput = kOtherWayFilterInput;
                passInputs.erase("weights");
                passInputs.insert_or_assign(madeInput, writtenOnce->tensor());
                bothFormsInputs.insert_or_assign(madeInput, writtenOnce->tensor());
            } else {
                // A training layer's filter changes every step: gathered in the plan, by a constant index. Element e of
                // the other convolution's filter is element index[e] of this one's.
                const uint64_t elements = outputChannels * taps * groupInputs;
                std::vector<uint32_t> identity(elements);
                for (uint64_t e = 0; e < elements; ++e) identity[e] = static_cast<uint32_t>(e);
                const std::vector<uint32_t> index =
                    ThorImplementation::forwardAsBackwardDataFilter(identity, outputChannels, taps, groupInputs, groups);
                Tensor indexOnHost(ThorImplementation::TensorPlacement(ThorImplementation::TensorPlacement::MemDevices::CPU),
                                   ThorImplementation::TensorDescriptor(ImplDataType::UINT32, {elements}));
                std::copy(index.begin(), index.end(), indexOnHost.getMemPtr<uint32_t>());
                Tensor indexTensor(placement, indexOnHost.getDescriptor());
                indexTensor.copyFromAsync(indexOnHost, stream);
                stream.synchronize();
                otherWayFilter = w.reshape({elements})
                                     .takeAlongAxis(Expression::input(kFilterTranspositionInput), 0)
                                     .reshape({groupInputs * groups, filterDims[1], filterDims[2], filterDims[3], outputChannels / groups});
                madeInput = kFilterTranspositionInput;
                passInputs.insert_or_assign(madeInput, indexTensor);
                bothFormsInputs = passInputs;
            }
            const Expression backwardDataPass =
                Expression::conv3dBackwardData(otherWayFilter.value(), fin, spatial, computeDataType, featureOutputDType, groups);
            // An inference layer's value is the pass; a training layer's is the convolution's, computed by the pass.
            const Expression asBackwardData = afterTheConvolution(
                inferenceOnly ? backwardDataPass
                              : Expression::conv3d(fin, w, spatial, computeDataType, featureOutputDType, groups, backwardDataPass));
            const ThorImplementation::PhysicalOutputs asBackwardDataOutputs =
                Expression::outputs({{"feature_output", asBackwardData}}).physicalOutputs();

            bool takeIt = asBackwardDataSetting == ConvForwardAsBackwardData::ALWAYS;
            if (!takeIt) {
                // The two forms whole (a training layer's with their backward), timed once a configuration: cuDNN's
                // forward first, so a tie is its.
                std::ostringstream configuration;
                configuration << "forward-as-backward-data,groups=" << groups << ",dilation=" << spatial.dilation_d << 'x' << spatial.dilation_h
                              << 'x' << spatial.dilation_w << ",compute=" << static_cast<int>(computeDataType) << ",output="
                              << (featureOutputDType.has_value() ? std::to_string(static_cast<int>(featureOutputDType.value())) : std::string("-"));
                // The contest takes every input other than x by name: the parameters, what the epilogue reads, and the
                // input the layer makes.
                std::vector<std::string> otherInputs = {"weights"};
                if (inputs.contains("biases")) otherInputs.push_back("biases");
                otherInputs.insert(otherInputs.end(), epilogueAuxInputNames.begin(), epilogueAuxInputNames.end());
                otherInputs.push_back(madeInput);
                const ThorImplementation::ConvNdLayerContestResult contest = ThorImplementation::convNdLayerContest(
                    expressionOutputs.physicalOutputs(), asBackwardDataOutputs, bothFormsInputs, "feature_input", otherInputs,
                    "feature_output", configuration.str(), /*training=*/!inferenceOnly, inputGradient, stream);
                takeIt = contest.forward == ConvNdLayerEngine::CUDNN;  // the contest's second engine
            }
            if (takeIt) {
                DynamicExpressionBuild build{
                    std::make_shared<FusedEquation>(FusedEquation::compile(asBackwardDataOutputs, placement.getDeviceNum())),
                    passInputs,
                    {},
                    outputs,
                    {},
                };
                if (writtenOnce != nullptr) {
                    // The layer's filter is read by the hook alone: it is an input of the layer's that the plan does not
                    // take.
                    build.pre_forward_hook = [writtenOnce](Stream& forwardStream) { (void)writtenOnce->refresh(forwardStream); };
                    build.pre_forward_only_inputs.emplace("weights", wTensor);
                }
                return build;
            }
        }

        if (directOutputs.has_value()) {
            // cuDNN's forward with the direct kernels' backward: the direct convolution, its value the library's
            // expression above. The plan's forward is that expression's stages, its backward the kernels' one stage.
            const auto mixed = [&]() {
                const Expression convolution =
                    Expression::directConv3d(fin, w, b, spatial, groups, directEpilogue.value(), featureOutputDType, fout);
                return built(Expression::outputs({{"feature_output", convolution}}).physicalOutputs());
            };
            ConvNdLayerEngine forwardEngine = ConvNdLayerEngine::CUDNN, backwardEngine = ConvNdLayerEngine::DIRECT;
            if (directChoice != ConvNdLayerChoice::MIXED) {
                // Not depthwise: each direction on whichever of the two is the faster on these operands, timed once a
                // configuration (an inference layer its forward, a training layer its backward too: ConvNdLayerContest.h).
                const std::string configuration =
                    "compute=" + std::to_string(static_cast<int>(computeDataType)) + ",output=" +
                    (featureOutputDType.has_value() ? std::to_string(static_cast<int>(featureOutputDType.value())) : std::string("-"));
                // The layer's backward is the gradient of its input, then of its parameters in their order.
                std::vector<std::string> parameterOrder = {"weights"};
                if (inputs.contains("biases")) parameterOrder.push_back("biases");
                const ThorImplementation::ConvNdLayerContestResult contest = ThorImplementation::convNdLayerContest(
                    directOutputs.value(), expressionOutputs.physicalOutputs(), inputs, "feature_input", parameterOrder, "feature_output",
                    configuration, !inferenceOnly, inputGradient, stream);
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

const char *paddingModeName(Convolution3dPaddingMode mode) {
    switch (mode) {
        case Convolution3dPaddingMode::VALID:
            return "valid";
        case Convolution3dPaddingMode::SAME_UPPER:
            return "same_upper";
        case Convolution3dPaddingMode::EXPLICIT:
            return "explicit";
    }
    throw std::runtime_error("Unknown Convolution3d padding mode.");
}

Convolution3dPaddingMode paddingModeFromName(const std::string &name) {
    if (name == "valid")
        return Convolution3dPaddingMode::VALID;
    if (name == "same_upper")
        return Convolution3dPaddingMode::SAME_UPPER;
    if (name == "explicit")
        return Convolution3dPaddingMode::EXPLICIT;
    throw std::runtime_error("Unknown Convolution3d padding_mode: " + name);
}

}  // namespace

void Convolution3d::validateEpilogueAuxInputName(const std::string& inputName) {
    if (inputName.empty()) {
        throw std::invalid_argument("Convolution3d epilogue auxiliary input name cannot be empty.");
    }
    if (inputName.rfind("__", 0) == 0) {
        throw std::invalid_argument("Convolution3d epilogue auxiliary input names cannot start with __: " + inputName + ".");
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
        throw std::invalid_argument("Convolution3d epilogue auxiliary input name is reserved: " + inputName + ".");
    }
}

bool Convolution3d::usesDirectKernel() const {
    ThorImplementation::ConvNdLayerChoice choice = ThorImplementation::ConvNdLayerChoice::CUDNN;
    return directKernelEpilogue(&choice).has_value() && choice == ThorImplementation::ConvNdLayerChoice::DIRECT;
}

bool Convolution3d::contestsDirectKernel() const {
    ThorImplementation::ConvNdLayerChoice choice = ThorImplementation::ConvNdLayerChoice::CUDNN;
    return directKernelEpilogue(&choice).has_value() && choice == ThorImplementation::ConvNdLayerChoice::CONTEST;
}

bool Convolution3d::foldsNextLayerAtInference(const Layer& next) const {
    const bool nothingBetween = activation == nullptr && !epilogue.has_value() && epilogueInputBindings.empty();
    return convolutionFoldsAtInference(next, featureInputs, featureOutputs, nothingBetween);
}

std::optional<ThorImplementation::Expression> Convolution3d::directKernelEpilogue(ThorImplementation::ConvNdLayerChoice* choice) const {
    return directKernelEpilogue(choice, activation, hasBias, /*inputGradient=*/true);
}

std::optional<ThorImplementation::Expression> Convolution3d::directKernelEpilogue(ThorImplementation::ConvNdLayerChoice* choice,
                                                                                  const std::shared_ptr<Activation>& ofActivation,
                                                                                  bool withBias,
                                                                                  bool inputGradient) const {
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
        input.getDimensions(), {filterDepth, filterHeight, filterWidth}, spatial, groups, numOutputChannels, input.getDataType(), withBias, result,
        inputGradient);
    if (choice != nullptr) {
        *choice = chosen;
    }
    if (chosen == ConvNdLayerChoice::CUDNN) {
        return std::nullopt;
    }
    return result;
}

std::vector<std::string> Convolution3d::epilogueAuxInputNames() const {
    std::vector<std::string> names;
    names.reserve(epilogueInputBindings.size());
    for (const auto& [name, tensor] : epilogueInputBindings) {
        (void)tensor;
        names.push_back(name);
    }
    return names;
}

std::vector<Tensor> Convolution3d::getFeatureInputs() const {
    std::vector<Tensor> inputs = featureInputs;
    inputs.reserve(inputs.size() + epilogueInputBindings.size());
    for (const auto& [name, tensor] : epilogueInputBindings) {
        (void)name;
        inputs.push_back(tensor);
    }
    return inputs;
}

std::vector<uint32_t> Convolution3d::inputPortIndicesForTensor(Tensor tensor) const {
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

Tensor Convolution3d::getFeatureOutput(Tensor inputTensor) const {
    std::map<Tensor, Tensor>::const_iterator it = outputTensorFromInputTensor.find(inputTensor);
    if (it == outputTensorFromInputTensor.end()) {
        throw std::runtime_error("Tensor is not connected to this Convolution3d layer.");
    }
    return it->second;
}

std::vector<Tensor> Convolution3d::getOutputsFromInput(Tensor inputTensor) {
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

void Convolution3d::informThatInputConnectionMade(Tensor inputTensor) {
    if (epilogueInputBindings.empty()) {
        return;
    }
    std::vector<uint32_t> ports = inputPortIndicesForTensor(inputTensor);
    if (ports.empty()) {
        throw std::runtime_error("Convolution3d informed of connection for unknown input tensor.");
    }
    for (uint32_t port : ports) {
        connectedInputPortIndices.insert(port);
    }
}

void Convolution3d::resetGraphTraversalState() {
    connectedInputPortIndices.clear();
    emittedFeatureOutputAfterAllInputsConnected = false;
    nextInputConnectionCursorByTensorOriginalId.clear();
}

int Convolution3d::getConnectionType(Tensor connectingTensor) const {
    if (!epilogueInputBindings.empty()) {
        std::vector<uint32_t> inputPorts = inputPortIndicesForTensor(connectingTensor);
        if (!inputPorts.empty()) {
            uint32_t& cursor = nextInputConnectionCursorByTensorOriginalId[connectingTensor.getOriginalId()];
            const uint32_t port = inputPorts[cursor % inputPorts.size()];
            ++cursor;
            return static_cast<int>(port);
        }
    } else {
        for (uint32_t i = 0; i < featureInputs.size(); ++i) {
            if (connectingTensor == featureInputs[i])
                return static_cast<int>(i);
        }
    }

    for (uint32_t i = 0; i < featureOutputs.size(); ++i) {
        if (connectingTensor == featureOutputs[i])
            return static_cast<int>(i);
    }
    throw std::runtime_error("Tensor is not connected to this Convolution3d layer.");
}

std::shared_ptr<ThorImplementation::Layer> Convolution3d::stamp(ThorImplementation::TensorPlacement placement,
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

    // Its own bias and activation, or those of an inference stamp with the batch normalization after it folded in.
    const ConvolutionEnd end = ConvolutionEnd::of(hasBias, activation, inferenceOnly ? stampFoldPartner_ : nullptr, physicalParameters);

    // The count of the writes of the filter's values, by which an inference layer knows when to write again what it
    // keeps derived from them (the filter of its forward as a backward-data pass). A folded filter is written when the
    // layer's forward begins, before the forward's hook asks.
    std::function<uint64_t()> filterGeneration;
    if (end.fold != nullptr) {
        filterGeneration = [fold = std::weak_ptr<ThorImplementation::BatchNormFold>(end.fold)]() {
            const std::shared_ptr<ThorImplementation::BatchNormFold> held = fold.lock();
            THOR_THROW_IF_FALSE(held != nullptr);
            return held->folds();
        };
    }
    for (const std::shared_ptr<ThorImplementation::PhysicalParameter>& parameter : physicalParameters) {
        if (end.fold == nullptr && parameter->getName() == "weights") {
            // The layer owns its parameters and its expression: the expression does not own one back.
            filterGeneration = [weights = std::weak_ptr<ThorImplementation::PhysicalParameter>(parameter)]() {
                const std::shared_ptr<ThorImplementation::PhysicalParameter> held = weights.lock();
                THOR_THROW_IF_FALSE(held != nullptr);
                return held->getValuesGeneration();
            };
        }
    }
    THOR_THROW_IF_FALSE(static_cast<bool>(filterGeneration));

    const ConvolutionDirectKernels directKernels(
        [&](ThorImplementation::ConvNdLayerChoice& choice, bool inputGradient) {
            return directKernelEpilogue(&choice, end.activation, end.hasBias, inputGradient);
        },
        inferenceOnly);
    std::shared_ptr<ThorImplementation::CustomLayer> physicalConvolution3d = std::make_shared<ThorImplementation::CustomLayer>(
        buildConvolution3dExpression(end.hasBias,
                                     groups,
                                     spatial,
                                     computeDataType,
                                     placement,
                                     end.activation,
                                     epilogue,
                                     epilogueAuxInputNames(),
                                     directKernels,
                                     inferenceOnly,
                                     filterGeneration),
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
    directKernels.belongTo(physicalConvolution3d);
    physicalConvolution3d->setLayerName(getLayerType());
    if (end.fold != nullptr) {
        physicalConvolution3d->setDerivedInputs(end.fold);
    }

    return physicalConvolution3d;
}

void Convolution3d::buildSupportLayersAndAddToNetwork(Network* network) {
    vector<Tensor> currentFeatureInputs;
    for (uint32_t i = 0; i < featureInputs.size(); ++i)
        currentFeatureInputs.push_back(featureInputs[i]);

    Convolution3d::Builder convolution3dBuilder;
    convolution3dBuilder.network(*network)
        .numOutputChannels(numOutputChannels)
        .filterDepth(filterDepth)
        .filterHeight(filterHeight)
        .filterWidth(filterWidth)
        .depthStride(static_cast<uint32_t>(spatial.stride_d))
        .verticalStride(static_cast<uint32_t>(spatial.stride_h))
        .horizontalStride(static_cast<uint32_t>(spatial.stride_w))
        .depthDilation(static_cast<uint32_t>(spatial.dilation_d))
        .verticalDilation(static_cast<uint32_t>(spatial.dilation_h))
        .horizontalDilation(static_cast<uint32_t>(spatial.dilation_w))
        .groups(groups)
        .hasBias(hasBias)
        .weightsInitializer(weightsInitializer)
        .biasInitializer(biasInitializer)
        .weightsOptimizer(weightsOptimizer)
        .biasesOptimizer(biasesOptimizer);
    switch (paddingMode) {
        case Convolution3dPaddingMode::VALID:
            convolution3dBuilder.validPadding();
            break;
        case Convolution3dPaddingMode::SAME_UPPER:
            convolution3dBuilder.samePadding();
            break;
        case Convolution3dPaddingMode::EXPLICIT:
            convolution3dBuilder.padding(static_cast<uint32_t>(spatial.pre_padding_d),
                                         static_cast<uint32_t>(spatial.post_padding_d),
                                         static_cast<uint32_t>(spatial.pre_padding_h),
                                         static_cast<uint32_t>(spatial.post_padding_h),
                                         static_cast<uint32_t>(spatial.pre_padding_w),
                                         static_cast<uint32_t>(spatial.post_padding_w));
            break;
    }
    // With batch normalization: the convolution's sums, then the normalization with the activation in its kernels (a
    // layer of its own after it when they cannot run it; the builder refused a bias and an epilogue). Without it the
    // activation and epilogue are the convolution's own.
    if (activation != nullptr && !useBatchNormalization) {
        convolution3dBuilder.activation(dynamic_pointer_cast<Activation>(activation->clone()));
    } else {
        convolution3dBuilder.noActivation();
    }
    for (const auto& [name, tensor] : epilogueInputBindings) {
        convolution3dBuilder.epilogueInput(name, tensor);
    }
    if (epilogue.has_value()) {
        convolution3dBuilder.epilogue(epilogue.value());
    }

    for (uint32_t i = 0; i < featureInputs.size(); ++i)
        convolution3dBuilder.featureInput(currentFeatureInputs[i]);
    Convolution3d convolution3d = convolution3dBuilder.build();
    this->id = convolution3d.getId();

    standaloneLayerFeatureInputs = convolution3d.featureInputs;
    standaloneLayerFeatureOutputs = convolution3d.getFeatureOutputs();
    currentFeatureInputs = standaloneLayerFeatureOutputs;

    if (useBatchNormalization) {
        BatchNormalization::Builder batchNormBuilder;
        for (const Tensor& tensor : currentFeatureInputs)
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
        currentFeatureInputs = batchNormalization.getFeatureOutputs();
        if (activation != nullptr && !fused) {
            for (Tensor& tensor : currentFeatureInputs)
                tensor = activation->addToNetwork(tensor, network);
        }
    }

    if (dropProportion > 0.0f) {
        for (Tensor& tensor : currentFeatureInputs) {
            DropOut dropOut = DropOut::Builder().network(*network).dropProportion(dropProportion).featureInput(tensor).build();
            tensor = dropOut.getFeatureOutput().value();
        }
    }

    // The compound layer's outputs are the last stage's: the user holds the compound layer, the network its single layers.
    outputTensorFromInputTensor.clear();
    inputTensorFromOutputTensor.clear();
    featureOutputs = currentFeatureInputs;
    for (uint32_t i = 0; i < featureInputs.size(); ++i) {
        outputTensorFromInputTensor[featureInputs[i]] = featureOutputs[i];
        inputTensorFromOutputTensor[featureOutputs[i]] = featureInputs[i];
    }
    for (const auto& [name, tensor] : epilogueInputBindings) {
        (void)name;
        outputTensorFromInputTensor[tensor] = featureOutputs[0];
    }
}

json Convolution3d::architectureJson() const {
    json j;
    j["factory"] = Layer::Factory::Learning.value();
    j["version"] = getLayerVersion();
    j["layer_type"] = "convolution_3d";
    string layerName = string("layer") + to_string(getId());
    j["layer_name"] = layerName;
    j["filter_width"] = filterWidth;
    j["filter_height"] = filterHeight;
    j["filter_depth"] = filterDepth;
    j["horizontal_stride"] = spatial.stride_w;
    j["vertical_stride"] = spatial.stride_h;
    j["depth_stride"] = spatial.stride_d;
    j["depth_dilation"] = spatial.dilation_d;
    j["vertical_dilation"] = spatial.dilation_h;
    j["horizontal_dilation"] = spatial.dilation_w;
    j["padding_mode"] = paddingModeName(paddingMode);
    j["padding_front"] = spatial.pre_padding_d;
    j["padding_back"] = spatial.post_padding_d;
    j["padding_top"] = spatial.pre_padding_h;
    j["padding_bottom"] = spatial.post_padding_h;
    j["padding_left"] = spatial.pre_padding_w;
    j["padding_right"] = spatial.post_padding_w;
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

json Convolution3d::serialize(thor_file::TarWriter& archiveWriter,
                              Stream stream,
                              bool saveOptimizerState,
                              ThorImplementation::StampedNetwork& stampedNetwork) const {
    json j = architectureJson();
    Parameterizable::serializeParameters(j["parameters"], archiveWriter, stream, saveOptimizerState, stampedNetwork, "layer" + to_string(getId()));
    return j;
}

void Convolution3d::deserialize(shared_ptr<thor_file::TarReader>& archiveReader, const json& j, Network* network) {
    if (j.at("version").get<std::string>() != "1.0.0")
        throw runtime_error("Unsupported version in Convolution3d::deserialize: " + j["version"].get<std::string>());
    if (j.at("layer_type").get<std::string>() != "convolution_3d")
        throw runtime_error("Layer type mismatch in Convolution3d::deserialize: " + j.at("layer_type").get<std::string>());
    if (!j.is_object() || j.size() != 30 || j.at("factory") != Layer::Factory::Learning.value())
        throw runtime_error("Convolution3d record has unexpected or missing fields.");

    std::vector<std::pair<std::string, Tensor>> epilogueInputBindings;
    for (const json& epilogueInputJson : j.at("epilogue_inputs")) {
        if (!epilogueInputJson.is_object() || epilogueInputJson.size() != 2)
            throw runtime_error("Convolution3d epilogue auxiliary binding schema is invalid.");
        std::string inputName = epilogueInputJson.at("name").get<std::string>();
        validateEpilogueAuxInputName(inputName);
        const json& tensorJson = epilogueInputJson.at("tensor");
        Tensor tensor = network->getApiTensorByOriginalId(tensorJson.at("id").get<uint64_t>());
        SegmentedPrimitiveDetail::requireTensorReference(tensorJson, tensor, "Convolution3d");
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
        throw runtime_error("Convolution3d serialized epilogue_inputs require a non-null epilogue expression.");
    }

    Convolution3d convolution3d(epilogue, epilogueInputBindings);
    convolution3d.filterWidth = j.at("filter_width").get<uint32_t>();
    convolution3d.filterHeight = j.at("filter_height").get<uint32_t>();
    convolution3d.filterDepth = j.at("filter_depth").get<uint32_t>();
    convolution3d.spatial.stride_w = j.at("horizontal_stride").get<int32_t>();
    convolution3d.spatial.stride_h = j.at("vertical_stride").get<int32_t>();
    convolution3d.spatial.stride_d = j.at("depth_stride").get<int32_t>();
    convolution3d.spatial.dilation_d = j.at("depth_dilation").get<int32_t>();
    convolution3d.spatial.dilation_h = j.at("vertical_dilation").get<int32_t>();
    convolution3d.spatial.dilation_w = j.at("horizontal_dilation").get<int32_t>();
    convolution3d.paddingMode = paddingModeFromName(j.at("padding_mode").get<std::string>());
    convolution3d.spatial.pre_padding_d = j.at("padding_front").get<int32_t>();
    convolution3d.spatial.post_padding_d = j.at("padding_back").get<int32_t>();
    convolution3d.spatial.pre_padding_h = j.at("padding_top").get<int32_t>();
    convolution3d.spatial.post_padding_h = j.at("padding_bottom").get<int32_t>();
    convolution3d.spatial.pre_padding_w = j.at("padding_left").get<int32_t>();
    convolution3d.spatial.post_padding_w = j.at("padding_right").get<int32_t>();
    if (convolution3d.spatial.stride_d <= 0 || convolution3d.spatial.stride_h <= 0 || convolution3d.spatial.stride_w <= 0) {
        throw runtime_error("Convolution3d serialized stride must be positive.");
    }
    if (convolution3d.spatial.dilation_d <= 0 || convolution3d.spatial.dilation_h <= 0 || convolution3d.spatial.dilation_w <= 0) {
        throw runtime_error("Convolution3d serialized dilation must be positive.");
    }
    if (convolution3d.spatial.pre_padding_d < 0 || convolution3d.spatial.post_padding_d < 0 ||
        convolution3d.spatial.pre_padding_h < 0 || convolution3d.spatial.post_padding_h < 0 ||
        convolution3d.spatial.pre_padding_w < 0 || convolution3d.spatial.post_padding_w < 0) {
        throw runtime_error("Convolution3d serialized padding must be non-negative.");
    }
    if (convolution3d.paddingMode == Convolution3dPaddingMode::VALID &&
        (convolution3d.spatial.pre_padding_d != 0 || convolution3d.spatial.post_padding_d != 0 ||
         convolution3d.spatial.pre_padding_h != 0 || convolution3d.spatial.post_padding_h != 0 ||
         convolution3d.spatial.pre_padding_w != 0 || convolution3d.spatial.post_padding_w != 0)) {
        throw runtime_error("Convolution3d serialized VALID padding must resolve to zero padding.");
    }
    convolution3d.numOutputChannels = j.at("num_output_channels").get<uint32_t>();
    convolution3d.groups = j.at("groups").get<uint32_t>();
    if (convolution3d.filterDepth == 0 || convolution3d.filterHeight == 0 || convolution3d.filterWidth == 0 ||
        convolution3d.numOutputChannels == 0 || convolution3d.groups == 0) {
        throw runtime_error("Convolution3d serialized filter dimensions, num_output_channels, and groups must be positive.");
    }
    convolution3d.hasBias = j.at("has_bias").get<bool>();
    convolution3d.computeDataType = j.at("compute_data_type").get<DataType>();
    if (convolution3d.computeDataType != DataType::FP32 && convolution3d.computeDataType != DataType::TF32)
        throw runtime_error("Convolution3d serialized compute_data_type must be fp32 or tf32.");

    if (!j.at("activation").is_null()) {
        convolution3d.activation = Activation::deserializeTemplate(j.at("activation"));
        Activation::requireLearningLayerFusion(convolution3d.activation, "Convolution3d");
    }

    for (const json& inputJson : j.at("inputs")) {
        Tensor input = network->getApiTensorByOriginalId(inputJson.at("id").get<uint64_t>());
        SegmentedPrimitiveDetail::requireTensorReference(inputJson, input, "Convolution3d");
        convolution3d.featureInputs.push_back(input);
        convolution3d.standaloneLayerFeatureInputs.push_back(convolution3d.featureInputs.back());
    }
    if (convolution3d.featureInputs.empty()) {
        throw runtime_error("Convolution3d serialized layer requires at least one feature input.");
    }
    const vector<uint64_t>& referenceInputDimensions = convolution3d.featureInputs.front().getDimensions();
    if (referenceInputDimensions.size() != 4 || referenceInputDimensions[0] == 0 || referenceInputDimensions[1] == 0 ||
        referenceInputDimensions[2] == 0 || referenceInputDimensions[3] == 0) {
        throw runtime_error("Convolution3d serialized feature input must be a non-empty [D, H, W, C] tensor.");
    }
    for (const Tensor& input : convolution3d.featureInputs) {
        if (input.getDimensions() != referenceInputDimensions) {
            throw runtime_error("Convolution3d serialized feature inputs must have identical [D, H, W, C] dimensions.");
        }
        if (input.getDimensions()[3] % convolution3d.groups != 0 || convolution3d.numOutputChannels % convolution3d.groups != 0) {
            throw runtime_error("Convolution3d serialized groups must divide input and output channels.");
        }
    }
    if (convolution3d.paddingMode == Convolution3dPaddingMode::SAME_UPPER) {
        const auto [expectedFront, expectedBack] = Convolution3d::Builder::computeSamePadding(
            static_cast<uint32_t>(referenceInputDimensions[0]),
            convolution3d.spatial.stride_d,
            convolution3d.filterDepth,
            convolution3d.spatial.dilation_d);
        const auto [expectedTop, expectedBottom] = Convolution3d::Builder::computeSamePadding(
            static_cast<uint32_t>(referenceInputDimensions[1]),
            convolution3d.spatial.stride_h,
            convolution3d.filterHeight,
            convolution3d.spatial.dilation_h);
        const auto [expectedLeft, expectedRight] = Convolution3d::Builder::computeSamePadding(
            static_cast<uint32_t>(referenceInputDimensions[2]),
            convolution3d.spatial.stride_w,
            convolution3d.filterWidth,
            convolution3d.spatial.dilation_w);
        if (convolution3d.spatial.pre_padding_d != static_cast<int32_t>(expectedFront) ||
            convolution3d.spatial.post_padding_d != static_cast<int32_t>(expectedBack) ||
            convolution3d.spatial.pre_padding_h != static_cast<int32_t>(expectedTop) ||
            convolution3d.spatial.post_padding_h != static_cast<int32_t>(expectedBottom) ||
            convolution3d.spatial.pre_padding_w != static_cast<int32_t>(expectedLeft) ||
            convolution3d.spatial.post_padding_w != static_cast<int32_t>(expectedRight)) {
            throw runtime_error(
                "Convolution3d serialized SAME_UPPER padding does not match its input shape, stride, dilation, and filter.");
        }
    }
    const vector<uint64_t> expectedOutputDimensions = {
        Convolution3d::Builder::computeOutputDimension(static_cast<uint32_t>(referenceInputDimensions[0]),
                                                       convolution3d.spatial.stride_d,
                                                       convolution3d.filterDepth,
                                                       convolution3d.spatial.pre_padding_d,
                                                       convolution3d.spatial.post_padding_d,
                                                       convolution3d.spatial.dilation_d),
        Convolution3d::Builder::computeOutputDimension(static_cast<uint32_t>(referenceInputDimensions[1]),
                                                       convolution3d.spatial.stride_h,
                                                       convolution3d.filterHeight,
                                                       convolution3d.spatial.pre_padding_h,
                                                       convolution3d.spatial.post_padding_h,
                                                       convolution3d.spatial.dilation_h),
        Convolution3d::Builder::computeOutputDimension(static_cast<uint32_t>(referenceInputDimensions[2]),
                                                       convolution3d.spatial.stride_w,
                                                       convolution3d.filterWidth,
                                                       convolution3d.spatial.pre_padding_w,
                                                       convolution3d.spatial.post_padding_w,
                                                       convolution3d.spatial.dilation_w),
        convolution3d.numOutputChannels};
    for (const json& outputJson : j.at("outputs")) {
        Tensor output = Tensor::deserialize(outputJson, archiveReader.get());
        convolution3d.featureOutputs.push_back(output);
        convolution3d.standaloneLayerFeatureOutputs.push_back(output);
    }
    if (convolution3d.featureInputs.size() != convolution3d.featureOutputs.size()) {
        throw runtime_error("Convolution3d deserialize expected equal numbers of inputs and outputs.");
    }
    for (const Tensor& output : convolution3d.featureOutputs) {
        if (output.getDimensions() != expectedOutputDimensions) {
            throw runtime_error("Convolution3d serialized feature output shape does not match its spatial geometry.");
        }
        if (output.getDataType() != convolution3d.featureInputs.front().getDataType()) {
            throw runtime_error("Convolution3d serialized feature output dtype must match its feature input dtype.");
        }
    }
    if (convolution3d.computeDataType == DataType::TF32 && convolution3d.featureInputs.front().getDataType() != DataType::FP32) {
        throw runtime_error("Convolution3d serialized TF32 compute requires FP32 input/weights/output storage.");
    }
    for (uint32_t i = 0; i < convolution3d.featureInputs.size(); ++i) {
        convolution3d.outputTensorFromInputTensor[convolution3d.featureInputs[i]] = convolution3d.featureOutputs[i];
        convolution3d.inputTensorFromOutputTensor[convolution3d.featureOutputs[i]] = convolution3d.featureInputs[i];
    }
    if (!convolution3d.epilogueInputBindings.empty()) {
        if (convolution3d.featureOutputs.size() != 1) {
            throw runtime_error("Convolution3d serialized epilogue_inputs require exactly one primary convolution output.");
        }
        for (const auto& [name, tensor] : convolution3d.epilogueInputBindings) {
            (void)name;
            if (tensor.getDataType() != convolution3d.featureOutputs[0].getDataType()) {
                throw runtime_error("Convolution3d serialized epilogue input dtype does not match the convolution output dtype.");
            }
            if (tensor.getDimensions() != convolution3d.featureOutputs[0].getDimensions()) {
                throw runtime_error("Convolution3d serialized epilogue input shape does not match the convolution output shape.");
            }
            convolution3d.outputTensorFromInputTensor[tensor] = convolution3d.featureOutputs[0];
        }
    }

    const json& parametersJson = j.at("parameters");
    if (!parametersJson.is_object()) {
        throw runtime_error("Convolution3d parameters must be an object keyed by parameter name.");
    }
    for (auto it = parametersJson.begin(); it != parametersJson.end(); ++it) {
        ParameterSpecification parameter = ParameterSpecification::deserialize(it.value(), archiveReader);
        convolution3d.addParameter(std::make_shared<ParameterSpecification>(std::move(parameter)));
    }

    if (!convolution3d.hasParameter("weights")) {
        throw runtime_error("Convolution3d deserialize did not find required weights parameter.");
    }
    if (convolution3d.hasBias && !convolution3d.hasParameter("biases")) {
        throw runtime_error("Convolution3d deserialize did not find required biases parameter.");
    }

    convolution3d.initialized = true;
    convolution3d.addToNetwork(network);
}


}  // namespace Thor

namespace {
static const bool registered = [] {
    Thor::TrainableLayer::register_layer("convolution_3d", &Thor::Convolution3d::deserialize);
    return true;
}();
}  // namespace

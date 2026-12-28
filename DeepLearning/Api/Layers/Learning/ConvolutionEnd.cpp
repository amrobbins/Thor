#include "DeepLearning/Api/Layers/Learning/ConvolutionEnd.h"

#include "DeepLearning/Api/Layers/Utility/BatchNormalization.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/ThorError.h"

namespace Thor {

ConvolutionEnd ConvolutionEnd::of(bool hasBias,
                                  const std::shared_ptr<Activation>& activation,
                                  const std::shared_ptr<Layer>& foldedLayer,
                                  const std::vector<std::shared_ptr<ThorImplementation::PhysicalParameter>>& parameters) {
    if (foldedLayer == nullptr) {
        return {hasBias, activation, nullptr};
    }
    const auto normalization = std::dynamic_pointer_cast<BatchNormalization>(foldedLayer);
    THOR_THROW_IF_FALSE(normalization != nullptr && activation == nullptr);
    std::shared_ptr<ThorImplementation::PhysicalParameter> filter;
    std::shared_ptr<ThorImplementation::PhysicalParameter> bias;
    for (const std::shared_ptr<ThorImplementation::PhysicalParameter>& parameter : parameters) {
        if (parameter->getName() == "weights") {
            filter = parameter;
        } else if (parameter->getName() == "biases") {
            bias = parameter;
        }
    }
    // The normalization's layer hands its parameters to the fold when it is stamped (BatchNormalization::stamp).
    return {true, normalization->getActivation(), std::make_shared<ThorImplementation::BatchNormFold>(filter, bias, "biases")};
}

ConvolutionDirectKernels::ConvolutionDirectKernels(const EpilogueOf& epilogueOf, bool inferenceOnly)
    : placed(std::make_shared<std::weak_ptr<ThorImplementation::CustomLayer>>()) {
    withInputGradient.epilogue = epilogueOf(withInputGradient.choice, /*inputGradient=*/true);
    if (inferenceOnly) {
        withoutInputGradient = withInputGradient;
        return;
    }
    withoutInputGradient.epilogue = epilogueOf(withoutInputGradient.choice, /*inputGradient=*/false);
    withoutInputGradient.inputGradient = false;
}

void ConvolutionDirectKernels::belongTo(const std::shared_ptr<ThorImplementation::CustomLayer>& layer) const { *placed = layer; }

const ConvolutionDirectKernels::Route& ConvolutionDirectKernels::route() const {
    const std::shared_ptr<ThorImplementation::CustomLayer> layer = placed->lock();
    THOR_THROW_IF_FALSE(layer != nullptr);
    return layer->givesInputGradient(0) ? withInputGradient : withoutInputGradient;
}

bool convolutionFoldsAtInference(const Layer& next,
                                 const std::vector<Tensor>& featureInputs,
                                 const std::vector<Tensor>& featureOutputs,
                                 bool nothingBetween) {
    const auto* const normalization = dynamic_cast<const BatchNormalization*>(&next);
    if (normalization == nullptr || !nothingBetween || featureInputs.size() != 1 || featureOutputs.size() != 1) {
        return false;
    }
    const std::vector<Tensor> normalized = normalization->getFeatureInputs();
    if (normalized.size() != 1 || normalized.front() != featureOutputs.front()) {
        return false;
    }
    // The normalization's activation becomes the convolution's.
    const std::shared_ptr<Activation> after = normalization->getActivation();
    return after == nullptr || after->supportsLearningLayerFusion();
}

std::optional<ThorImplementation::DataType> convolutionParameterGradientDataType(ThorImplementation::DataType storage) {
    if (storage == ThorImplementation::DataType::FP16) return ThorImplementation::DataType::FP32;
    return std::nullopt;
}

}  // namespace Thor

#pragma once

#include "DeepLearning/Api/Layers/Activations/Activation.h"
#include "DeepLearning/Api/Layers/Layer.h"
#include "DeepLearning/Api/Tensor/Tensor.h"
#include "DeepLearning/Implementation/Layers/NeuralNetwork/BatchNormFold.h"
#include "DeepLearning/Implementation/Parameter/PhysicalParameter.h"
#include "Utilities/Expression/DirectConvNdStage.h"
#include "Utilities/Expression/Expression.h"

#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace ThorImplementation {
class CustomLayer;
}  // namespace ThorImplementation

namespace Thor {

/**
 * What a stamped convolution (Convolution1d, Convolution2d, Convolution3d) runs behind its sums: its own bias and
 * activation, or, in an inference-only stamp with the batch normalization after it folded in, a bias in any case, the
 * normalization's activation, and the fold whose tensors the layer's expression reads in place of its filter and bias:
 *
 *     W'[k] = s[k] W[k],  b'[k] = s[k] (b[k] - mean[k]) + shift[k],  s = scale / sqrt(variance + epsilon)
 *
 * The convolution's kernels then give the normalization's output, and the normalization's layer launches nothing
 * (ThorImplementation::BatchNormFold). The layers' parameters are untouched: W' and b' are the placement's own, computed
 * in FP32 from the parameters when it is placed and again whenever one of them is loaded or copied in.
 */
struct ConvolutionEnd {
    bool hasBias = false;
    std::shared_ptr<Activation> activation;
    std::shared_ptr<ThorImplementation::BatchNormFold> fold;  // nullptr: nothing is folded

    // foldedLayer: the layer the network says this stamp takes (Layer::stampFoldPartner_), or nullptr. parameters: the
    // convolution's, stamped, "weights" and, where it has a bias, "biases".
    static ConvolutionEnd of(bool hasBias,
                             const std::shared_ptr<Activation>& activation,
                             const std::shared_ptr<Layer>& foldedLayer,
                             const std::vector<std::shared_ptr<ThorImplementation::PhysicalParameter>>& parameters);
};

/**
 * Whether a stamped convolution (Convolution2d, Convolution3d, a dense Convolution1d) runs or times the N-d direct kernels, for
 * its expression, which asks each time it is built.
 *
 * What the kernels cover depends on whether the layer's input wants a gradient, which the network settles when it connects the
 * layer, after the stamp: an input's gradient of more than 16 outputs a group has no kernel, so a network's first layer, 3
 * channels to 64, is the kernels' only because its backward has no such gradient. The layer is asked when the expression is
 * built, its inputs connected by then.
 */
class ConvolutionDirectKernels {
   public:
    // epilogueOf: the layer's epilogue for the kernels and what it runs on, with an input gradient or without
    // (directConvNdLayerChoice). An inference stamp has no backward and is asked as a layer with every gradient.
    using EpilogueOf =
        std::function<std::optional<ThorImplementation::Expression>(ThorImplementation::ConvNdLayerChoice& choice, bool inputGradient)>;
    ConvolutionDirectKernels(const EpilogueOf& epilogueOf, bool inferenceOnly);

    // The layer the expression is of, which does not own it.
    void belongTo(const std::shared_ptr<ThorImplementation::CustomLayer>& layer) const;

    // What the layer runs, as it is connected now.
    struct Route {
        std::optional<ThorImplementation::Expression> epilogue;  // std::nullopt: cuDNN
        ThorImplementation::ConvNdLayerChoice choice = ThorImplementation::ConvNdLayerChoice::CUDNN;
        bool inputGradient = true;
    };
    [[nodiscard]] const Route& route() const;

   private:
    Route withInputGradient, withoutInputGradient;
    std::shared_ptr<std::weak_ptr<ThorImplementation::CustomLayer>> placed;
};

// Layer::foldsNextLayerAtInference of a convolution of these inputs and outputs: whether `next` is a BatchNormalization
// that reads its one output alone, with an activation the convolution can take as its own. nothingBetween: the
// convolution has neither an activation nor an epilogue, which would run before the normalization.
[[nodiscard]] bool convolutionFoldsAtInference(const Layer& next,
                                               const std::vector<Tensor>& featureInputs,
                                               const std::vector<Tensor>& featureOutputs,
                                               bool nothingBetween);

/**
 * The dtype in which a convolution layer's expression declares the gradient of its filter or bias (Expression::input's
 * gradient_dtype), by what the parameter is stored in: FP32 for FP16. The gradient is a sum over the batch and every position,
 * which FP16's range does not hold; an FP16 filter gradient's operands are scaled for it (Utilities/Expression/ScaledFp16.h).
 * Nothing for the others: BF16 has FP32's range.
 */
[[nodiscard]] std::optional<ThorImplementation::DataType> convolutionParameterGradientDataType(ThorImplementation::DataType storage);

}  // namespace Thor

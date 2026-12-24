#pragma once

#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Parameter/PhysicalParameter.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/StampedEquation.h"

#include <array>
#include <memory>
#include <optional>
#include <string>

namespace ThorImplementation {

/**
 * A convolution's filter and bias with the batch normalization after it folded in, for inference.
 *
 * On its running statistics the normalization is a scale and a shift of each channel, y = s (z - mean) + shift with
 * s = scale / sqrt(variance + epsilon), and z = W * x + b is linear in the filter and the bias, so
 *
 *     W'[k, ...] = s[k] W[k, ...]        b'[k] = s[k] (b[k] - mean[k]) + shift[k]        (b = 0 without a bias)
 *
 * give the normalization's output from the convolution's layer alone, which takes its activation. Where the
 * convolution's kernel adds the bias and runs the activation in its own launch (Thor's direct kernels), the
 * normalization's pass over the tensor is gone. Where a kernel of the layer's adds them after the convolution (cuDNN's
 * convolution, the FP8 GEMMs), that kernel stands where the normalization's did: one pass as before, but a stage of an
 * expression, which the network's kernel fusion can join to the next layer's (a normalization's own kernels it cannot).
 *
 * The six parameters stay what the two layers hold, initialize, load, save and return: nothing here writes them, and a
 * filter another layer shares is not touched. W' and b' are tensors of the inference placement's own, which the
 * convolution's expression reads in place of its filter and its bias (CustomLayer::DerivedInputs). They are computed in
 * FP32 and rounded once to the filter's type, before the first forward and again before any forward that follows a
 * change of one of the six (PhysicalParameter::getValuesGeneration: initialization, and PlacedNetwork's copies and loads).
 * An FP8 convolution quantizes W' (after the fold, so the block scales are the folded filter's).
 *
 * The convolution's layer is given the fold when it is stamped, with its own two parameters; the normalization's layer
 * hands in its four when it is stamped after it (BatchNormalization::foldInto).
 */
class BatchNormFold : public CustomLayer::DerivedInputs {
   public:
    // filter: [K, ...], output channels first, FP32, BF16 or FP16. bias: [K] of any of those types, or nullptr where the
    // convolution has none. biasName: the expression's input the folded bias is bound to (the bias parameter's own name
    // where there is one).
    BatchNormFold(std::shared_ptr<PhysicalParameter> filter, std::shared_ptr<PhysicalParameter> bias, std::string biasName);

    // The normalization's parameters, each [K] FP32, and its epsilon. Once, before the plan is stamped.
    void setNormalization(std::shared_ptr<PhysicalParameter> scale,
                          std::shared_ptr<PhysicalParameter> shift,
                          std::shared_ptr<PhysicalParameter> mean,
                          std::shared_ptr<PhysicalParameter> variance,
                          double epsilon);
    [[nodiscard]] bool hasNormalization() const { return scale != nullptr; }

    // W' under the filter's name and b' under biasName: the filter's placement, its descriptor and [K] of its type.
    // The filter's storage must be compiled.
    PreparedDynamicExpression::TensorMap tensors() override;
    // The plan that writes them runs on the convolution's forward stream, so that a forward reads what was written before
    // it: the convolution's layer gives the stream when it compiles, the normalization's layer says when its parameters'
    // storage is compiled (normalizationCompiled), and whichever comes second stamps the plan. refresh stamps it where
    // neither could.
    void compile(Stream stream) override;
    void normalizationCompiled();
    [[nodiscard]] bool stamped() const { return plan != nullptr; }
    bool refresh() override;
    // How many times the folded tensors have been written.
    [[nodiscard]] uint64_t folds() const { return timesFolded; }

    // The fold as expressions, each node computed in FP32 and each result rounded once to its type. Two kernels of the
    // plainest kinds write the tensors: s and b', which are all [K], in one, and W' = s W, the filter against one
    // factor an output channel, in the other.
    // s = scale / sqrt(variance + epsilon): [K], FP32.
    [[nodiscard]] static Expression channelScale(const Expression& scale, const Expression& variance, double epsilon);
    // filter: [K, ...] of `filterRank` axes; s: [K].
    [[nodiscard]] static Expression foldedFilter(const Expression& filter, const Expression& s, size_t filterRank, DataType filterDataType);
    // s (bias - mean) + shift; bias: [K], or nullopt for none (shift - s mean).
    [[nodiscard]] static Expression foldedBias(const std::optional<Expression>& bias,
                                               const Expression& s,
                                               const Expression& shift,
                                               const Expression& mean,
                                               DataType biasDataType);

   private:
    // The six, in the order filter, bias, scale, shift, mean, variance (bias nullptr where there is none).
    [[nodiscard]] std::array<std::shared_ptr<PhysicalParameter>, 6> sources() const;
    // Whether the stream is known and every source's storage is compiled.
    [[nodiscard]] bool readyToStamp() const;
    void stamp();

    const std::shared_ptr<PhysicalParameter> filter;
    const std::shared_ptr<PhysicalParameter> bias;
    const std::string biasName;
    std::shared_ptr<PhysicalParameter> scale;
    std::shared_ptr<PhysicalParameter> shift;
    std::shared_ptr<PhysicalParameter> mean;
    std::shared_ptr<PhysicalParameter> variance;
    double epsilon = 0.0;

    std::optional<Stream> stream;
    std::optional<Tensor> foldedFilterTensor;
    std::optional<Tensor> foldedBiasTensor;
    // s, [K] FP32: written with b', read for W'.
    std::optional<Tensor> channelScaleTensor;
    // The plan that writes s and b', and the one that writes W' from s (run in that order).
    std::shared_ptr<StampedExecutionPlan> plan;
    std::shared_ptr<StampedExecutionPlan> filterPlan;
    // The values generation of each source the tensors were last written from.
    std::optional<std::array<uint64_t, 6>> foldedGenerations;
    uint64_t timesFolded = 0;
};

}  // namespace ThorImplementation

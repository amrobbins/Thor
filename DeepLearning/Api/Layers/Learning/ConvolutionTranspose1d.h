#pragma once
#include "DeepLearning/Api/Layers/Learning/ConvolutionTransposeNd.h"

namespace Thor {

// A transposed convolution over [W, C] (the batch is the network's): the layer that undoes a Convolution1d's change of
// shape, and the learned upsampling of vocoders and sequence decoders. The output is [W', numOutputChannels] and the
// weights are [C, filterWidth, numOutputChannels / groups], with
//
//     W' = (W - 1) * stride + dilation * (filterWidth - 1) + 1 - paddingLeft - paddingRight + outputPadding
//
// (ConvolutionTransposeNd.h has what the layer computes, its paddings and its output padding). A dense input only.
class ConvolutionTranspose1d : public ConvolutionTransposeNd {
   public:
    class Builder;

    ConvolutionTranspose1d() = default;
    ~ConvolutionTranspose1d() override = default;

    std::shared_ptr<Layer> clone() const override { return std::make_shared<ConvolutionTranspose1d>(*this); }

    std::string getLayerType() const override { return "ConvolutionTranspose1d"; }

    static void deserialize(std::shared_ptr<thor_file::TarReader> &archiveReader, const nlohmann::json &j, Network *network);

    [[nodiscard]] uint32_t getFilterWidth() const { return getAxes()[0].filter; }
    [[nodiscard]] uint32_t getStride() const { return getAxes()[0].stride; }
    [[nodiscard]] uint32_t getDilation() const { return getAxes()[0].dilation; }
    [[nodiscard]] uint32_t getPaddingLeft() const { return getAxes()[0].prePadding; }
    [[nodiscard]] uint32_t getPaddingRight() const { return getAxes()[0].postPadding; }
    [[nodiscard]] uint32_t getOutputPadding() const { return getAxes()[0].outputPadding; }

   protected:
    [[nodiscard]] const char *serializedLayerType() const override { return "convolution_transpose_1d"; }
    [[nodiscard]] std::shared_ptr<ConvolutionTransposeNd> emptyLayerOfThisRank() const override {
        return std::make_shared<ConvolutionTranspose1d>();
    }
};

// featureInput, numOutputChannels and filterWidth are required, all other parameters are optional. The options every
// rank has (groups, padding modes, bias, activation, epilogue, optimizers, batchNormalization(), dropOut()) are
// ConvolutionTransposeNdBuilder's.
class ConvolutionTranspose1d::Builder : public ConvolutionTransposeNdBuilder<ConvolutionTranspose1d, ConvolutionTranspose1d::Builder> {
   public:
    Builder() : ConvolutionTransposeNdBuilder(1) {}

    Builder &filterWidth(uint32_t filterWidth) { return filterAlong(0, filterWidth); }
    Builder &stride(uint32_t stride) { return strideAlong(0, stride); }
    Builder &dilation(uint32_t dilation) { return dilationAlong(0, dilation); }
    // What the convolution this transposes would pad its input with: each shortens this layer's output by as much.
    Builder &padding(uint32_t left, uint32_t right) { return explicitPadding({{left, right}}); }
    // Positions after the last of the shortest output the geometry gives; less than the stride.
    Builder &outputPadding(uint32_t outputPadding) { return outputPaddingAlong(0, outputPadding); }
};

}  // namespace Thor

#pragma once
#include "DeepLearning/Api/Layers/Learning/ConvolutionTransposeNd.h"

namespace Thor {

// A transposed convolution over [H, W, C] (the batch is the network's): the layer that undoes a Convolution2d's change
// of shape, and the usual learned upsampling of image decoders, generators and segmentation heads. The output is
// [H', W', numOutputChannels] and the weights are [C, filterHeight, filterWidth, numOutputChannels / groups], with
//
//     H' = (H - 1) * verticalStride + verticalDilation * (filterHeight - 1) + 1 - paddingTop - paddingBottom
//          + verticalOutputPadding
//
// and W' likewise (ConvolutionTransposeNd.h has what the layer computes, its paddings and its output padding).
class ConvolutionTranspose2d : public ConvolutionTransposeNd {
   public:
    class Builder;

    ConvolutionTranspose2d() = default;
    ~ConvolutionTranspose2d() override = default;

    std::shared_ptr<Layer> clone() const override { return std::make_shared<ConvolutionTranspose2d>(*this); }

    std::string getLayerType() const override { return "ConvolutionTranspose2d"; }

    static void deserialize(std::shared_ptr<thor_file::TarReader> &archiveReader, const nlohmann::json &j, Network *network);

    [[nodiscard]] uint32_t getFilterHeight() const { return getAxes()[0].filter; }
    [[nodiscard]] uint32_t getFilterWidth() const { return getAxes()[1].filter; }
    [[nodiscard]] uint32_t getVerticalStride() const { return getAxes()[0].stride; }
    [[nodiscard]] uint32_t getHorizontalStride() const { return getAxes()[1].stride; }
    [[nodiscard]] uint32_t getVerticalDilation() const { return getAxes()[0].dilation; }
    [[nodiscard]] uint32_t getHorizontalDilation() const { return getAxes()[1].dilation; }
    [[nodiscard]] uint32_t getPaddingTop() const { return getAxes()[0].prePadding; }
    [[nodiscard]] uint32_t getPaddingBottom() const { return getAxes()[0].postPadding; }
    [[nodiscard]] uint32_t getPaddingLeft() const { return getAxes()[1].prePadding; }
    [[nodiscard]] uint32_t getPaddingRight() const { return getAxes()[1].postPadding; }
    [[nodiscard]] uint32_t getVerticalOutputPadding() const { return getAxes()[0].outputPadding; }
    [[nodiscard]] uint32_t getHorizontalOutputPadding() const { return getAxes()[1].outputPadding; }

   protected:
    [[nodiscard]] const char *serializedLayerType() const override { return "convolution_transpose_2d"; }
    [[nodiscard]] std::shared_ptr<ConvolutionTransposeNd> emptyLayerOfThisRank() const override {
        return std::make_shared<ConvolutionTranspose2d>();
    }
};

// featureInput, numOutputChannels, filterHeight and filterWidth are required, all other parameters are optional. The
// options every rank has (groups, padding modes, bias, activation, epilogue, optimizers, batchNormalization(),
// dropOut()) are ConvolutionTransposeNdBuilder's.
class ConvolutionTranspose2d::Builder : public ConvolutionTransposeNdBuilder<ConvolutionTranspose2d, ConvolutionTranspose2d::Builder> {
   public:
    Builder() : ConvolutionTransposeNdBuilder(2) {}

    Builder &filterHeight(uint32_t filterHeight) { return filterAlong(0, filterHeight); }
    Builder &filterWidth(uint32_t filterWidth) { return filterAlong(1, filterWidth); }
    Builder &verticalStride(uint32_t verticalStride) { return strideAlong(0, verticalStride); }
    Builder &horizontalStride(uint32_t horizontalStride) { return strideAlong(1, horizontalStride); }
    Builder &verticalDilation(uint32_t verticalDilation) { return dilationAlong(0, verticalDilation); }
    Builder &horizontalDilation(uint32_t horizontalDilation) { return dilationAlong(1, horizontalDilation); }
    Builder &dilation(uint32_t dilation) {
        dilationAlong(0, dilation);
        return dilationAlong(1, dilation);
    }
    // What the convolution this transposes would pad its input with: each shortens this layer's output by as much.
    Builder &padding(uint32_t top, uint32_t bottom, uint32_t left, uint32_t right) {
        return explicitPadding({{top, bottom}, {left, right}});
    }
    // Rows after the last (columns after the last) of the shortest output the geometry gives; less than the stride.
    Builder &verticalOutputPadding(uint32_t verticalOutputPadding) { return outputPaddingAlong(0, verticalOutputPadding); }
    Builder &horizontalOutputPadding(uint32_t horizontalOutputPadding) { return outputPaddingAlong(1, horizontalOutputPadding); }
    Builder &outputPadding(uint32_t outputPadding) {
        outputPaddingAlong(0, outputPadding);
        return outputPaddingAlong(1, outputPadding);
    }
};

}  // namespace Thor

#pragma once
#include "DeepLearning/Api/Layers/Learning/ConvolutionTransposeNd.h"

namespace Thor {

// A transposed convolution over [D, H, W, C] (the batch is the network's): the layer that undoes a Convolution3d's
// change of shape, and the learned upsampling of volumetric decoders (3-d U-Nets) and video generators. The output is
// [D', H', W', numOutputChannels] and the weights are
// [C, filterDepth, filterHeight, filterWidth, numOutputChannels / groups], with
//
//     D' = (D - 1) * depthStride + depthDilation * (filterDepth - 1) + 1 - paddingFront - paddingBack
//          + depthOutputPadding
//
// and H' and W' likewise (ConvolutionTransposeNd.h has what the layer computes, its paddings and its output padding).
class ConvolutionTranspose3d : public ConvolutionTransposeNd {
   public:
    class Builder;

    ConvolutionTranspose3d() = default;
    ~ConvolutionTranspose3d() override = default;

    std::shared_ptr<Layer> clone() const override { return std::make_shared<ConvolutionTranspose3d>(*this); }

    std::string getLayerType() const override { return "ConvolutionTranspose3d"; }

    static void deserialize(std::shared_ptr<thor_file::TarReader> &archiveReader, const nlohmann::json &j, Network *network);

    [[nodiscard]] uint32_t getFilterDepth() const { return getAxes()[0].filter; }
    [[nodiscard]] uint32_t getFilterHeight() const { return getAxes()[1].filter; }
    [[nodiscard]] uint32_t getFilterWidth() const { return getAxes()[2].filter; }
    [[nodiscard]] uint32_t getDepthStride() const { return getAxes()[0].stride; }
    [[nodiscard]] uint32_t getVerticalStride() const { return getAxes()[1].stride; }
    [[nodiscard]] uint32_t getHorizontalStride() const { return getAxes()[2].stride; }
    [[nodiscard]] uint32_t getDepthDilation() const { return getAxes()[0].dilation; }
    [[nodiscard]] uint32_t getVerticalDilation() const { return getAxes()[1].dilation; }
    [[nodiscard]] uint32_t getHorizontalDilation() const { return getAxes()[2].dilation; }
    [[nodiscard]] uint32_t getPaddingFront() const { return getAxes()[0].prePadding; }
    [[nodiscard]] uint32_t getPaddingBack() const { return getAxes()[0].postPadding; }
    [[nodiscard]] uint32_t getPaddingTop() const { return getAxes()[1].prePadding; }
    [[nodiscard]] uint32_t getPaddingBottom() const { return getAxes()[1].postPadding; }
    [[nodiscard]] uint32_t getPaddingLeft() const { return getAxes()[2].prePadding; }
    [[nodiscard]] uint32_t getPaddingRight() const { return getAxes()[2].postPadding; }
    [[nodiscard]] uint32_t getDepthOutputPadding() const { return getAxes()[0].outputPadding; }
    [[nodiscard]] uint32_t getVerticalOutputPadding() const { return getAxes()[1].outputPadding; }
    [[nodiscard]] uint32_t getHorizontalOutputPadding() const { return getAxes()[2].outputPadding; }

   protected:
    [[nodiscard]] const char *serializedLayerType() const override { return "convolution_transpose_3d"; }
    [[nodiscard]] std::shared_ptr<ConvolutionTransposeNd> emptyLayerOfThisRank() const override {
        return std::make_shared<ConvolutionTranspose3d>();
    }
};

// featureInput, numOutputChannels, filterDepth, filterHeight and filterWidth are required, all other parameters are
// optional. The options every rank has (groups, padding modes, bias, activation, epilogue, optimizers,
// batchNormalization(), dropOut()) are ConvolutionTransposeNdBuilder's.
class ConvolutionTranspose3d::Builder : public ConvolutionTransposeNdBuilder<ConvolutionTranspose3d, ConvolutionTranspose3d::Builder> {
   public:
    Builder() : ConvolutionTransposeNdBuilder(3) {}

    Builder &filterDepth(uint32_t filterDepth) { return filterAlong(0, filterDepth); }
    Builder &filterHeight(uint32_t filterHeight) { return filterAlong(1, filterHeight); }
    Builder &filterWidth(uint32_t filterWidth) { return filterAlong(2, filterWidth); }
    Builder &depthStride(uint32_t depthStride) { return strideAlong(0, depthStride); }
    Builder &verticalStride(uint32_t verticalStride) { return strideAlong(1, verticalStride); }
    Builder &horizontalStride(uint32_t horizontalStride) { return strideAlong(2, horizontalStride); }
    Builder &depthDilation(uint32_t depthDilation) { return dilationAlong(0, depthDilation); }
    Builder &verticalDilation(uint32_t verticalDilation) { return dilationAlong(1, verticalDilation); }
    Builder &horizontalDilation(uint32_t horizontalDilation) { return dilationAlong(2, horizontalDilation); }
    Builder &dilation(uint32_t dilation) {
        dilationAlong(0, dilation);
        dilationAlong(1, dilation);
        return dilationAlong(2, dilation);
    }
    // What the convolution this transposes would pad its input with: each shortens this layer's output by as much.
    Builder &padding(uint32_t front, uint32_t back, uint32_t top, uint32_t bottom, uint32_t left, uint32_t right) {
        return explicitPadding({{front, back}, {top, bottom}, {left, right}});
    }
    // Planes, rows and columns after the last of the shortest output the geometry gives; each less than its stride.
    Builder &depthOutputPadding(uint32_t depthOutputPadding) { return outputPaddingAlong(0, depthOutputPadding); }
    Builder &verticalOutputPadding(uint32_t verticalOutputPadding) { return outputPaddingAlong(1, verticalOutputPadding); }
    Builder &horizontalOutputPadding(uint32_t horizontalOutputPadding) { return outputPaddingAlong(2, horizontalOutputPadding); }
    Builder &outputPadding(uint32_t outputPadding) {
        outputPaddingAlong(0, outputPadding);
        outputPaddingAlong(1, outputPadding);
        return outputPaddingAlong(2, outputPadding);
    }
};

}  // namespace Thor

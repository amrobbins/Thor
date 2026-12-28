// Fusing kernels across the layers of a placed network (NetworkKernelFusion): each network placed with it and without
// (Network::setKernelFusionEnabled), from the same seed. BF16 but where a name says fp8, channels-last. Measures only.
//
//   blocks   four residual blocks, each conv -> relu -> conv -> + the block's input -> relu, every layer an API layer of its
//            own and no normalization. "3x3 dw": depthwise 3x3 (Thor's kernels, so the convolutions join the groups);
//            "3x3 mix": a full 3x3, which may run on cuDNN: then [add relu] is fused, without the convolution. In training the backward too: a
//            block's convolutions' gradients of x with the gradients of the ReLUs before them, the first's with the sum of
//            it and the skip's gradient between (the first block's input takes no gradient). "relu6", "elu": with that
//            activation in place of ReLU
//   post-norm  four of + the network's input -> LayerNorm -> relu, on [batch, channels] rows: a LayerNorm between pointwise
//            layers, as after a residual sum. "rms": an RMSNorm in its place;
//            "ada": an AdaptiveLayerNorm on [batch, tokens, features], whose scales and biases are the network's inputs
//            "bn": a BatchNormalization, "gn": a GroupNorm of 32 groups, on [batch, height, width, channels] images
//   resnet   four blocks conv -> BatchNormalization with ReLU -> conv -> BatchNormalization -> + the block's input -> relu, full 3x3
//            convolutions. In inference the convolutions take the normalizations: [bias add relu], behind cuDNN's sums
//   preact   four blocks BatchNormalization with ReLU -> conv, twice -> + the block's input, full 3x3 convolutions
//   unet     four blocks GroupNorm -> swish -> conv -> + the block's input, full 3x3 convolutions
//   pyramid  four branches of the network's input concatenated, of the channels, then tanh: relu, a 3x3 average pooling of
//            step 1, and twice a 2x2 max pooling and swish brought back by nearest x2. What makes a branch writes it in its
//            place, and in the backward what reads its gradient reads it there. No convolutions. A branch's part of a
//            pixel is 2 bytes a channel. Of 20 and 6 channels it shares sectors of 32 bytes with the next, so nothing is
//            written in place, and of 6 nothing read there either (Concatenate::isWrittenInSectors)
//   skips    four of swish -> a 3x3 average pooling of step 1 -> + what the swish read -> relu: every block's result is read by
//            two layers, of which the first is in one kernel with what makes it, and that stores it for the second
//   biased   four of conv -> relu, 3x3 convolutions with a bias, whose gradient is summed in the kernel of the ReLU's gradient
//            where the L2 does not hold that one (from 224x224x64 on)
//   normed   four of conv -> a normalization -> swish, 3x3 convolutions with a bias: the statistics are summed in the kernel that
//            adds the bias, the backward's sums in that of the swish's gradient, at the same sizes. "bn", "gn" (32 groups), "in" (a group a channel)
//   dropout  four of a feed-forward half block on [batch, channels] rows: linear to four times the channels -> swish -> dropout ->
//            linear back -> dropout -> + the block's input. In training each dropout is in the kernel of the activation or the
//            sum beside it, and in the backward its gradient in that of the activation's; the hidden one is stored for the
//            matmul after it. In inference there is none. "built in": the linear layers' own activation and dropout
//            (FullyConnected's), which are one kernel in the layer: what is fused is that kernel with the sum after it.
//            "built in, tanh": four of linear with swish and dropout of its own -> tanh, whose gradient is in the kernel of the
//            layer's own, as nothing else reads it
//   attention  four of self-attention with dropout on its output -> swish, on [batch, tokens, features], heads of 64: in the
//            backward the dropout's gradient is in the kernel of the swish's. Nothing else in it is to be fused
//   split    four of swish -> split in two of half the channels -> relu and tanh of them -> concatenated: the swish writes the
//            halves in the split's place, and in the backward its gradient reads theirs. Of 32 channels a half of a pixel is
//            one sector of 32 bytes
//   chain    four of tanh -> + the network's input -> relu -> + the network's input: pointwise layers only, nothing timed.
//            Training fuses the forward alone: each gradient is also a part of the input's, so none has one reader.
//            "fp8": every tensor FP8 E4M3 (the loss FP32), whose values keep FP32 between fused kernels; "fp8 rounded": rounded to
//            FP8 there, as each tensor would hold them (Network::setFp8PromotedBetweenFusedKernels(false)): differ is then 0
//
// us/batch   the GPU's time, the host out of it: PlacedNetworkTiming::Runner::gated, median of --samples
// fuse ms    what finding, compiling and timing the groups added to place(): the first placement of the network in the
//            process / the same network again, whose results are kept. The driver's own cache hides compile time: run with
//            CUDA_CACHE_DISABLE=1
// graphs     a line below a network with convolutions of cuDNN's that kernels follow: how many run with these as one graph of
//            cuDNN's, faster so in a contest (CudnnFusedConvolution.h), and the network placed with fusing but without that:
//            "saved" is what the graphs alone give
// differ     the root mean square of the two placements' output difference over the output's: fused values are not rounded to
//            BF16 between kernels, so about 1e-3 to 1e-2; FP8 ones are, so 0 but for the compiler's contraction of a multiply and an add
// Usage: thor_network_fusion_benchmark [--batches=16] [--samples=5] [--only=<text in the name>] [--groups]
// --groups prints every convolution of cuDNN's with what follows it, timed both ways, and every group, what it reads with how much other memory the network has used since the last use of each,
// and how it was timed (an equal group's timing once).

#include "PlacedNetworkTiming.h"

#include "DeepLearning/Api/Layers/Activations/Elu.h"
#include "DeepLearning/Api/Layers/Activations/Relu.h"
#include "DeepLearning/Api/Layers/Activations/Relu6.h"
#include "DeepLearning/Api/Layers/Activations/Swish.h"
#include "DeepLearning/Api/Layers/Activations/Tanh.h"
#include "DeepLearning/Api/Layers/Learning/Attention.h"
#include "DeepLearning/Api/Layers/Learning/Convolution2d.h"
#include "DeepLearning/Api/Layers/Learning/FullyConnected.h"
#include "DeepLearning/Api/Layers/Loss/MeanSquaredError.h"
#include "DeepLearning/Api/Layers/Utility/AdaptiveLayerNorm.h"
#include "DeepLearning/Api/Layers/Utility/Add.h"
#include "DeepLearning/Api/Layers/Utility/BatchNormalization.h"
#include "DeepLearning/Api/Layers/Utility/Concatenate.h"
#include "DeepLearning/Api/Layers/Utility/DropOut.h"
#include "DeepLearning/Api/Layers/Utility/GroupNorm.h"
#include "DeepLearning/Api/Layers/Utility/LayerNorm.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/Pooling.h"
#include "DeepLearning/Api/Layers/Utility/RMSNorm.h"
#include "DeepLearning/Api/Layers/Utility/Split.h"
#include "DeepLearning/Api/Layers/Utility/TypeConverter.h"
#include "DeepLearning/Api/Layers/Utility/Upsample.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Layers/NetworkKernelFusion.h"
#include "Utilities/Expression/CudnnFusedConvolution.h"
#include "test/DeepLearning/Api/Helpers/GradientRivet.h"

#include <cuda_fp8.h>

#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace {

using namespace PlacedNetworkTiming;

enum class Act { Relu, Relu6, Elu };

struct Case {
    std::string name;
    uint64_t batch, size, channels;
    uint32_t filter;  // 0: the chain of pointwise layers
    bool depthwise;
    Act activation = Act::Relu;
    enum class Norm { None, Layer, Rms, Adaptive, Batch, Group };
    bool norm_first = false;  // the blocks start with their normalization
    Norm norm = Norm::None;   // in each block; without a filter [batch, channels], Adaptive [batch, size, channels], Batch and Group images
    Impl::DataType dtype = Impl::DataType::BF16;  // of the network's tensors
    bool fp8_rounded = false;                     // FP8 values rounded between fused kernels (Network::setFp8PromotedBetweenFusedKernels)

    bool pyramid = false;                         // branches concatenated, in place of blocks
    bool skips = false;                           // blocks around a pooling
    bool biased = false;                          // convolutions with a bias, each with its activation, and its normalization where there is one
    uint32_t groups = 32;                         // of a GroupNorm
    bool dropout = false;                         // feed-forward blocks, on [batch, channels]
    bool built_in = false;                        // with the linear layers' own dropout
    bool then_tanh = false;                       // and a tanh behind each, with no skip
    bool split = false;                           // blocks of a split and a concatenation
    bool attention = false;                       // blocks of an attention with dropout, on [batch, size, channels]

    [[nodiscard]] std::vector<uint64_t> outputDims() const { return pyramid ? std::vector<uint64_t>{size, size, 4 * channels} : dims(); }
    [[nodiscard]] std::vector<uint64_t> dims() const {
        if (dropout) return {channels};
        if (attention) return {size, channels};
        if (norm == Norm::None || norm == Norm::Batch || norm == Norm::Group) return {size, size, channels};
        return norm == Norm::Adaptive ? std::vector<uint64_t>{size, channels} : std::vector<uint64_t>{channels};
    }
};

struct Options {
    uint32_t batches = 16;
    int samples = 5;
    std::string only;
    bool groups = false;
};

std::shared_ptr<Thor::PlacedNetwork> place(const Case& c, bool fused, bool inference) {
    const Impl::DataType bf16 = Impl::DataType::BF16, fp32 = Impl::DataType::FP32, dtype = c.dtype;
    Thor::Network network("network_fusion");
    network.setSeed(7);
    network.setKernelFusionEnabled(fused);
    network.setFp8PromotedBetweenFusedKernels(!c.fp8_rounded);
    const std::vector<uint64_t> dims = c.dims();
    const auto input = [&](const char* name, const std::vector<uint64_t>& of) {
        const Thor::Tensor in = Thor::NetworkInput::Builder().network(network).name(name).dimensions(of).dataType(dtype).build().getFeatureOutput().value();
        return inference ? in : Thor::GradientRivet::Builder().network(network).tensor(in).build().getFeatureOutput().value();
    };
    const Thor::Tensor x = input("x", dims);
    std::optional<Thor::Tensor> scales, biases;  // a row a sample
    if (c.norm == Case::Norm::Adaptive) {
        const auto fp32Input = [&](const char* name) {
            return Thor::TypeConverter::Builder().network(network).featureInput(input(name, {c.channels})).newDataType(fp32).build().getFeatureOutput().value();
        };
        scales = fp32Input("scales");
        biases = fp32Input("biases");
    }
    const auto activation = [&](Thor::Tensor in) {
        const auto of = [&](auto builder) { return builder.network(network).featureInput(in).build()->getFeatureOutput().value(); };
        return c.activation == Act::Relu6 ? of(Thor::Relu6::Builder()) : c.activation == Act::Elu ? of(Thor::Elu::Builder()) : of(Thor::Relu::Builder());
    };
    const auto tanh = [&](Thor::Tensor in) { return Thor::Tanh::Builder().network(network).featureInput(in).build()->getFeatureOutput().value(); };
    const auto add = [&](Thor::Tensor left, Thor::Tensor right) {
        return Thor::Add::Builder().network(network).left(left).right(right).build().getFeatureOutput().value();
    };
    const auto norm = [&](Thor::Tensor in, bool with_relu = false) {
        if (c.norm == Case::Norm::Batch) {
            Thor::BatchNormalization::Builder builder;
            if (with_relu) builder.activation(Thor::Relu::Builder().build());
            return builder.network(network).featureInput(in).build().getFeatureOutput().value();
        }
        if (c.norm == Case::Norm::Group) return Thor::GroupNorm::Builder().network(network).featureInput(in).groups(c.groups).build().getFeatureOutput().value();
        if (c.norm == Case::Norm::Adaptive)
            return Thor::AdaptiveLayerNorm::Builder().network(network).featureInput(in).scaleInput(*scales).biasInput(*biases).build().getFeatureOutput().value();
        return c.norm == Case::Norm::Rms ? Thor::RMSNorm::Builder().network(network).featureInput(in).build().getFeatureOutput().value()
                                         : Thor::LayerNorm::Builder().network(network).featureInput(in).build().getFeatureOutput().value();
    };
    const auto conv = [&](Thor::Tensor in) {
        return Thor::Convolution2d::Builder()
            .network(network)
            .featureInput(in)
            .numOutputChannels(static_cast<uint32_t>(c.channels))
            .filterHeight(c.filter)
            .filterWidth(c.filter)
            .groups(c.depthwise ? static_cast<uint32_t>(c.channels) : 1)
            .verticalStride(1)
            .horizontalStride(1)
            .samePadding()
            .hasBias(c.biased)
            .noActivation()
            .build()
            .getFeatureOutput()
            .value();
    };
    const auto swish = [&](Thor::Tensor in) { return Thor::Swish::Builder().network(network).featureInput(in).build()->getFeatureOutput().value(); };
    const auto linear = [&](Thor::Tensor in, uint64_t width) {
        return Thor::FullyConnected::Builder().network(network).featureInput(in).numOutputFeatures(static_cast<uint32_t>(width)).hasBias(true).noActivation().build().getFeatureOutput().value();
    };
    const auto dropout = [&](Thor::Tensor in) { return Thor::DropOut::Builder().network(network).featureInput(in).dropProportion(0.1f).build().getFeatureOutput().value(); };
    const auto droppingLinear = [&](Thor::Tensor in, uint64_t width, bool activated) {
        Thor::FullyConnected::Builder builder;
        builder.network(network).featureInput(in).numOutputFeatures(static_cast<uint32_t>(width)).hasBias(true).outputDropoutProbability(0.1f);
        return (activated ? builder.activation(Thor::Swish::Builder().build()).build() : builder.noActivation().build()).getFeatureOutput().value();
    };
    const auto droppingAttention = [&](Thor::Tensor in) {
        return Thor::Attention::Builder()
            .network(network)
            .queryInput(in)
            .keyInput(in)
            .valueInput(in)
            .numHeads(static_cast<uint32_t>(c.channels / 64))
            .hasBias(true)
            .outputDropoutProbability(0.1f)
            .build()
            .getFeatureOutput()
            .value();
    };
    const auto splitBlock = [&](Thor::Tensor in) {
        const std::vector<Thor::Tensor> halves = Thor::Split::Builder().network(network).featureInput(swish(in)).axis(2).sizes({c.channels / 2, c.channels / 2}).build().getFeatureOutputs();
        return Thor::Concatenate::Builder().network(network).featureInput(activation(halves[0])).featureInput(tanh(halves[1])).concatenationAxis(2).build().getFeatureOutput().value();
    };
    const bool normed = c.norm != Case::Norm::None && c.filter == 0;
    Thor::Tensor y = normed ? tanh(x) : x;  // no sum of a tensor with itself
    const auto pooledOf = [&](Thor::Tensor in, Thor::Pooling::Type type, uint32_t window, uint32_t stride, uint32_t padding) {
        return Thor::Pooling::Builder().network(network).featureInput(in).type(type).window({window, window}).stride({stride, stride}).padding({padding, padding}).build().getFeatureOutput().value();
    };
    if (c.pyramid) {
        const auto pooled = [&](Thor::Pooling::Type type, uint32_t window, uint32_t stride, uint32_t padding) { return pooledOf(x, type, window, stride, padding); };
        const auto raised = [&] {
            return Thor::Upsample::Builder().network(network).featureInput(swish(pooled(Thor::Pooling::Type::MAX, 2, 2, 0))).scale({2, 2}).build().getFeatureOutput().value();
        };
        const Thor::Tensor first = activation(x), second = pooled(Thor::Pooling::Type::AVERAGE, 3, 1, 1), third = raised(), fourth = raised();
        y = tanh(Thor::Concatenate::Builder().network(network).featureInput(first).featureInput(second).featureInput(third).featureInput(fourth).concatenationAxis(2).build().getFeatureOutput().value());
    }
    for (int block = 0; block < (c.pyramid ? 0 : 4); ++block) {
        if (c.biased)
            y = c.norm == Case::Norm::None ? activation(conv(y)) : swish(norm(conv(y)));
        else if (c.attention)
            y = swish(droppingAttention(y));
        else if (c.split)
            y = splitBlock(y);
        else if (c.dropout && c.then_tanh)
            y = tanh(droppingLinear(y, c.channels, true));
        else if (c.dropout && c.built_in)
            y = add(y, droppingLinear(droppingLinear(y, 4 * c.channels, true), c.channels, false));
        else if (c.dropout)
            y = add(y, dropout(linear(dropout(swish(linear(y, 4 * c.channels))), c.channels)));
        else if (c.skips)
            y = activation(add(pooledOf(swish(y), Thor::Pooling::Type::AVERAGE, 3, 1, 1), y));
        else if (normed)
            y = activation(norm(add(y, x)));
        else if (c.filter == 0)
            y = add(activation(add(tanh(y), x)), x);
        else if (c.norm == Case::Norm::Batch && c.norm_first)
            y = add(y, conv(norm(conv(norm(y, true)), true)));
        else if (c.norm == Case::Norm::Batch)
            y = activation(add(y, norm(conv(norm(conv(y), true)))));
        else if (c.norm == Case::Norm::Group)
            y = add(y, conv(swish(norm(y))));
        else
            y = activation(add(y, conv(activation(conv(y)))));
    }
    if (inference) {
        Thor::NetworkOutput::Builder().network(network).name("y").inputTensor(y).dataType(bf16).build();
    } else {
        Thor::NetworkInput labels = Thor::NetworkInput::Builder().network(network).name("labels").dimensions(c.outputDims()).dataType(dtype).build();
        Thor::MSE loss = Thor::MSE::Builder().network(network).predictions(y).labels(labels.getFeatureOutput().value()).build();
        Thor::NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(fp32).build();
        (void)Thor::Sgd::Builder().network(network).initialLearningRate(1.0e-20f).decay(0.0f).momentum(0.0f).build();
    }
    return network.place(static_cast<uint32_t>(c.batch), inference, std::vector<int32_t>{0}, 1, /*networkOutputsOnGpu=*/inference);
}

// deviceBf16's values in another dtype.
Impl::Tensor deviceOf(Impl::DataType dtype, const std::vector<uint64_t>& dimensions, uint64_t salt) {
    if (dtype == Impl::DataType::BF16) return deviceBf16(dimensions, salt, 1.0f);
    if (dtype != Impl::DataType::FP8_E4M3) throw std::invalid_argument("a network's tensors are BF16 or FP8 E4M3");
    Impl::Tensor host(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU), Impl::TensorDescriptor(dtype, dimensions));
    __nv_fp8_e4m3* p = host.getMemPtr<__nv_fp8_e4m3>();
    for (uint64_t i = 0; i < host.getTotalNumElements(); ++i) p[i] = __nv_fp8_e4m3(std::sin(0.37f * static_cast<float>(i % 100003) + 1.3f * static_cast<float>(salt)));
    Impl::Tensor device(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::GPU, 0), host.getDescriptor());
    Stream stream(0);
    device.copyFromAsync(host, stream);
    stream.synchronize();
    return device;
}

std::map<std::string, Impl::Tensor> inputsOf(const Case& c, bool inference) {
    std::vector<uint64_t> dims = c.dims();
    dims.insert(dims.begin(), c.batch);
    std::map<std::string, Impl::Tensor> inputs = {{"x", deviceOf(c.dtype, dims, 1)}};
    std::vector<uint64_t> of_labels = c.outputDims();
    of_labels.insert(of_labels.begin(), c.batch);
    if (!inference) inputs.emplace("labels", deviceOf(c.dtype, of_labels, 2));
    if (c.norm == Case::Norm::Adaptive) {
        inputs.emplace("scales", deviceBf16({c.batch, c.channels}, 3, 1.0f));
        inputs.emplace("biases", deviceBf16({c.batch, c.channels}, 4, 1.0f));
    }
    return inputs;
}

std::vector<float> outputOf(const std::shared_ptr<Thor::PlacedNetwork>& placed, const std::map<std::string, Impl::Tensor>& inputs) {
    ::Batch batch;
    for (const auto& [name, tensor] : inputs) batch.insert(name, tensor);
    std::map<std::string, Impl::Tensor> outputs;
    std::map<std::string, Event> ready;
    Event done = placed->submitBatch(0, batch, outputs, ready, /*isInferenceOnly=*/true);
    done.synchronize();
    placed->synchronize();
    const Impl::Tensor& output = outputs.at("y");
    Impl::Tensor host(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU), output.getDescriptor());
    Stream stream(0);
    host.copyFromAsync(output, stream);
    stream.synchronize();
    std::vector<float> values(host.getTotalNumElements());
    for (uint64_t i = 0; i < values.size(); ++i) values[i] = __bfloat162float(host.getMemPtr<__nv_bfloat16>()[i]);
    return values;
}

double microsecondsABatch(Runner& runner, const Options& options) {
    runner.warm(8);
    std::vector<double> samples;
    for (int s = 0; s < options.samples; ++s)
        if (const std::optional<double> us = runner.gated(options.batches); us.has_value()) samples.push_back(*us);
    return samples.empty() ? std::nan("") : median(samples);
}

const char* nameOf(Impl::CustomLayer::Pass pass) { return pass == Impl::CustomLayer::Pass::Training ? "training" : pass == Impl::CustomLayer::Pass::Backward ? "backward" : "evaluation"; }

void printGroups(const Impl::NetworkKernelFusion& fusion) {
    for (const Impl::NetworkKernelFusion::Convolution& convolution : fusion.convolutions()) {
        std::string kernels;
        for (const std::string& kernel : convolution.kernels) kernels += " + " + kernel;
        std::printf("    %-10s convolution%s: ", nameOf(convolution.pass), kernels.c_str());
        if (!convolution.why_not.empty()) {
            std::printf("no graph of cuDNN's: %s\n", convolution.why_not.c_str());
        } else {
            std::printf("%zu in cuDNN's graph (%s) %.1f us%s, apart %.1f us%s\n", convolution.in_graph, convolution.engine.c_str(), convolution.graph_microseconds, convolution.fused ? " *" : "",
                        convolution.apart_microseconds, convolution.fused ? "" : " *");
        }
    }
    for (const Impl::NetworkKernelFusion::Group& group : fusion.groups()) {
        std::string kernels;
        for (const std::string& kernel : group.kernels) kernels += (kernels.empty() ? "" : " + ") + kernel;
        std::printf("    %-10s %-60s %zu launches%s, %.1f MB not written%s\n", nameOf(group.pass),
                    kernels.c_str(), group.fused ? group.launches : group.kernels.size(), group.fused ? "" : " (as stamped)",
                    static_cast<double>(group.unwritten_bytes) / 1e6, group.failure.empty() ? "" : (", FAILED: " + group.failure).c_str());
        std::string reads;
        for (const Impl::NetworkKernelFusion::Operand& operand : group.operands) {
            char text[64];
            std::snprintf(text, sizeof(text), "%.1f MB", static_cast<double>(operand.bytes) / 1e6);
            reads += (reads.empty() ? "" : ", ") + std::string(text);
            if (operand.since.has_value()) std::snprintf(text, sizeof(text), " (%.1f MB back)", static_cast<double>(*operand.since) / 1e6);
            reads += operand.since.has_value() ? text : " (in memory)";
        }
        std::printf("               reads %s\n", reads.c_str());
        for (const Impl::StitchedKernels::Unit& unit : group.units) {
            if (unit.cached) std::printf("               as an equal group before it was timed\n");
            if (unit.cached) continue;
            for (const Impl::StitchedKernels::Timed& timed : unit.timed)
                std::printf("               %s%s %.1f us%s\n",
                            timed.grouping == Impl::KernelStitcher::Grouping::Separate         ? "apart"
                            : timed.grouping == Impl::KernelStitcher::Grouping::SensitiveAlone ? "the sensitive one alone"
                                                                                               : "fused",
                            timed.at_limit ? " at the limit" : "", timed.microseconds, timed.chosen ? " *" : "");
        }
    }
}

void measure(const Case& c, bool inference, const Options& options) {
    const std::map<std::string, Impl::Tensor> inputs = inputsOf(c, inference);
    // The placement without comes first: what both compile is then not in the other's time.
    const std::shared_ptr<Thor::PlacedNetwork> apart = place(c, false, inference);
    const std::shared_ptr<Thor::PlacedNetwork> fused = place(c, true, inference);
    const Impl::NetworkKernelFusion* const fusion = fused->getStampedNetwork(0).getKernelFusion();
    if (fusion == nullptr) throw std::runtime_error("fusing is off (THOR_KERNEL_FUSION)");
    const double first_ms = fusion->milliseconds();
    const double again_ms = place(c, true, inference)->getStampedNetwork(0).getKernelFusion()->milliseconds();
    double apart_us = 0.0, fused_us = 0.0;
    {
        Runner runner(apart, inputs, inference);
        apart_us = microsecondsABatch(runner, options);
    }
    {
        Runner runner(fused, inputs, inference);
        fused_us = microsecondsABatch(runner, options);
    }
    char differ[32] = "-";
    if (inference) {
        // After the Runners: a network's first batch settles how it loads its inputs, and theirs are on the GPU.
        const std::vector<float> a = outputOf(apart, inputs), b = outputOf(fused, inputs);
        double difference = 0.0, size = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            difference += std::pow(static_cast<double>(a[i]) - b[i], 2);
            size += std::pow(static_cast<double>(a[i]), 2);
        }
        std::snprintf(differ, sizeof(differ), "%.1e", std::sqrt(difference / (size + 1e-30)));
    }
    size_t made = 0;
    for (const Impl::NetworkKernelFusion::Group& group : fusion->groups()) made += group.fused ? 1 : 0;
    std::printf("%-31s %-9s %9.1f %9.1f %7.1f %%   %3zu of %-3zu %8.0f / %-6.0f %s\n", c.name.c_str(), inference ? "inference" : "training", apart_us, fused_us,
                100.0 * (1.0 - fused_us / apart_us), made, fusion->groups().size(), first_ms, again_ms, differ);
    size_t convolutions = 0, graphs = 0;
    for (const Impl::NetworkKernelFusion::Convolution& convolution : fusion->convolutions()) {
        if (convolution.pass != (inference ? Impl::CustomLayer::Pass::Evaluation : Impl::CustomLayer::Pass::Training)) continue;
        ++convolutions;
        graphs += convolution.fused ? 1 : 0;
    }
    if (convolutions > 0) {
        const Impl::ScopedCudnnFusedGraph never(Impl::CudnnFusedGraph::Never);
        Runner runner(place(c, true, inference), inputs, inference);
        const double without_us = microsecondsABatch(runner, options);
        std::printf("    cuDNN runs %zu of %zu convolutions with what follows them; fused without that %.1f us: saved %.1f %%\n", graphs, convolutions, without_us, 100.0 * (1.0 - fused_us / without_us));
    }
    if (options.groups) printGroups(*fusion);
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        const auto valueOf = [&](const char* name) -> std::optional<std::string> {
            const std::string prefix = std::string(name) + "=";
            return argument.rfind(prefix, 0) == 0 ? std::optional<std::string>(argument.substr(prefix.size())) : std::nullopt;
        };
        if (const auto batches = valueOf("--batches")) {
            options.batches = static_cast<uint32_t>(std::stoul(*batches));
        } else if (const auto samples = valueOf("--samples")) {
            options.samples = std::stoi(*samples);
        } else if (const auto only = valueOf("--only")) {
            options.only = *only;
        } else if (argument == "--groups") {
            options.groups = true;
        } else {
            std::fprintf(stderr, "unknown argument %s\n", argv[i]);
            return 1;
        }
    }
    std::vector<Case> cases = {
        {"blocks 3x3 dw 64x56x56x64", 64, 56, 64, 3, true},   {"blocks 3x3 dw 32x112x112x64", 32, 112, 64, 3, true},
        {"blocks 3x3 dw 64x28x28x256", 64, 28, 256, 3, true}, {"blocks 5x5 dw 64x56x56x64", 64, 56, 64, 5, true},
        {"blocks 7x7 dw 64x56x56x96", 64, 56, 96, 7, true},   {"blocks 3x3 mix 64x56x56x64", 64, 56, 64, 3, false},
        {"blocks 3x3 dw relu6 64x56x56x64", 64, 56, 64, 3, true, Act::Relu6},
        {"blocks 3x3 dw elu 64x56x56x64", 64, 56, 64, 3, true, Act::Elu},
        {"post-norm 16384x384", 16384, 0, 384, 0, false, Act::Relu, false, Case::Norm::Layer},
        {"post-norm 16384x768", 16384, 0, 768, 0, false, Act::Relu, false, Case::Norm::Layer},
        {"post-norm 65536x768", 65536, 0, 768, 0, false, Act::Relu, false, Case::Norm::Layer},
        {"post-norm 16384x2048", 16384, 0, 2048, 0, false, Act::Relu, false, Case::Norm::Layer},
        {"post-norm 4096x4096", 4096, 0, 4096, 0, false, Act::Relu, false, Case::Norm::Layer},
        {"post-norm rms 16384x768", 16384, 0, 768, 0, false, Act::Relu, false, Case::Norm::Rms},
        {"post-norm rms 65536x768", 65536, 0, 768, 0, false, Act::Relu, false, Case::Norm::Rms},
        {"post-norm rms 16384x2048", 16384, 0, 2048, 0, false, Act::Relu, false, Case::Norm::Rms},
        {"post-norm ada 64x256x1152", 64, 256, 1152, 0, false, Act::Relu, false, Case::Norm::Adaptive},
        {"post-norm ada 256x64x1152", 256, 64, 1152, 0, false, Act::Relu, false, Case::Norm::Adaptive},
        {"post-norm ada 32x1024x1152", 32, 1024, 1152, 0, false, Act::Relu, false, Case::Norm::Adaptive},
        {"post-norm bn 64x56x56x64", 64, 56, 64, 0, false, Act::Relu, false, Case::Norm::Batch},
        {"post-norm bn 64x56x56x256", 64, 56, 256, 0, false, Act::Relu, false, Case::Norm::Batch},
        {"post-norm bn 64x14x14x1024", 64, 14, 1024, 0, false, Act::Relu, false, Case::Norm::Batch},
        {"post-norm gn 64x56x56x64", 64, 56, 64, 0, false, Act::Relu, false, Case::Norm::Group},
        {"post-norm gn 32x64x64x320", 32, 64, 320, 0, false, Act::Relu, false, Case::Norm::Group},
        {"resnet 64x56x56x64", 64, 56, 64, 3, false, Act::Relu, false, Case::Norm::Batch},
        {"resnet 64x28x28x128", 64, 28, 128, 3, false, Act::Relu, false, Case::Norm::Batch},
        {"preact 64x56x56x64", 64, 56, 64, 3, false, Act::Relu, true, Case::Norm::Batch},
        {"unet 16x64x64x128", 16, 64, 128, 3, false, Act::Relu, true, Case::Norm::Group},
        {"chain 64x56x56x64", 64, 56, 64, 0, false},          {"chain 64x112x112x128", 64, 112, 128, 0, false},
        {"chain fp8 64x56x56x64", 64, 56, 64, 0, false, Act::Relu, false, Case::Norm::None, Impl::DataType::FP8_E4M3},
        {"chain fp8 64x112x112x128", 64, 112, 128, 0, false, Act::Relu, false, Case::Norm::None, Impl::DataType::FP8_E4M3},
        {"chain fp8 rounded 64x56x56x64", 64, 56, 64, 0, false, Act::Relu, false, Case::Norm::None, Impl::DataType::FP8_E4M3, true},
        {"chain fp8 rounded 64x112x112x128", 64, 112, 128, 0, false, Act::Relu, false, Case::Norm::None, Impl::DataType::FP8_E4M3, true},
    };
    const auto addPyramid = [&](const char* name, uint64_t batch, uint64_t size, uint64_t channels) {
        Case c{name, batch, size, channels, 0, false};
        c.pyramid = true;
        cases.push_back(c);
    };
    addPyramid("pyramid 32x64x64x128", 32, 64, 128);
    addPyramid("pyramid 32x128x128x64", 32, 128, 64);
    addPyramid("pyramid 16x32x32x256", 16, 32, 256);
    addPyramid("pyramid 32x128x128x48", 32, 128, 48);
    addPyramid("pyramid 32x128x128x32", 32, 128, 32);
    addPyramid("pyramid 32x128x128x16", 32, 128, 16);
    addPyramid("pyramid 32x128x128x20", 32, 128, 20);
    addPyramid("pyramid 32x256x256x6", 32, 256, 6);
    const auto addSkips = [&](const char* name, uint64_t batch, uint64_t size, uint64_t channels) {
        Case c{name, batch, size, channels, 0, false};
        c.skips = true;
        cases.push_back(c);
    };
    addSkips("skips 32x64x64x128", 32, 64, 128);
    addSkips("skips 32x128x128x64", 32, 128, 64);
    addSkips("skips 16x32x32x256", 16, 32, 256);
    const auto addBiased = [&](const char* name, uint64_t batch, uint64_t size, uint64_t channels, Case::Norm norm = Case::Norm::None, uint32_t groups = 32) {
        Case c{name, batch, size, channels, 3, false};
        c.biased = true;
        c.norm = norm;
        c.groups = groups;
        cases.push_back(c);
    };
    addBiased("biased 32x112x112x64", 32, 112, 64);
    addBiased("biased 32x224x224x64", 32, 224, 64);
    addBiased("biased 32x56x56x128", 32, 56, 128);
    addBiased("biased 32x56x56x256", 32, 56, 256);
    addBiased("biased 32x28x28x512", 32, 28, 512);
    addBiased("normed bn 32x112x112x64", 32, 112, 64, Case::Norm::Batch);
    addBiased("normed bn 32x224x224x64", 32, 224, 64, Case::Norm::Batch);
    addBiased("normed bn 32x28x28x512", 32, 28, 512, Case::Norm::Batch);
    addBiased("normed gn 32x112x112x64", 32, 112, 64, Case::Norm::Group);
    addBiased("normed gn 32x224x224x64", 32, 224, 64, Case::Norm::Group);
    addBiased("normed gn 16x64x64x256", 16, 64, 256, Case::Norm::Group);
    addBiased("normed in 32x112x112x64", 32, 112, 64, Case::Norm::Group, 64);
    const auto addDropout = [&](const char* name, uint64_t batch, uint64_t channels, bool built_in = false, bool then_tanh = false) {
        Case c{name, batch, 0, channels, 0, false};
        c.dropout = true;
        c.built_in = built_in;
        c.then_tanh = then_tanh;
        cases.push_back(c);
    };
    addDropout("dropout 65536x384", 65536, 384);
    addDropout("dropout 16384x512", 16384, 512);
    addDropout("dropout 4096x768", 4096, 768);
    addDropout("dropout built in 65536x384", 65536, 384, true);
    addDropout("dropout built in 4096x768", 4096, 768, true);
    addDropout("dropout built in, tanh 65536x384", 65536, 384, true, true);
    addDropout("dropout built in, tanh 4096x768", 4096, 768, true, true);
    const auto addSplit = [&](const char* name, uint64_t batch, uint64_t size, uint64_t channels) {
        Case c{name, batch, size, channels, 0, false};
        c.split = true;
        cases.push_back(c);
    };
    addSplit("split 32x128x128x128", 32, 128, 128);
    addSplit("split 32x80x80x128", 32, 80, 128);
    addSplit("split 32x64x64x256", 32, 64, 256);
    addSplit("split 32x128x128x32", 32, 128, 32);
    addSplit("split 16x32x32x256", 16, 32, 256);
    const auto addAttention = [&](const char* name, uint64_t batch, uint64_t tokens, uint64_t features) {
        Case c{name, batch, tokens, features, 0, false};
        c.attention = true;
        cases.push_back(c);
    };
    addAttention("attention 32x1024x768", 32, 1024, 768);
    addAttention("attention 16x512x768", 16, 512, 768);
    std::printf("%-31s %-9s %9s %9s %9s   %-10s %-17s %s\n", "network", "", "apart us", "fused us", "saved", "groups", "fuse ms 1st/again", "differ");
    int failed = 0;
    for (const Case& c : cases) {
        if (!options.only.empty() && c.name.find(options.only) == std::string::npos) continue;
        for (const bool inference : {true, false}) {
            try {
                measure(c, inference, options);
            } catch (const std::exception& error) {
                std::printf("%-31s %-9s FAILED: %s\n", c.name.c_str(), inference ? "inference" : "training", error.what());
                ++failed;
            }
        }
    }
    return failed == 0 ? 0 : 1;
}

// Fusing kernels across the layers of a placed network (NetworkKernelFusion): each network placed with it and without
// (Network::setKernelFusionEnabled), from the same seed. BF16, channels-last. Measures only.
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
//   chain    four of tanh -> + the network's input -> relu -> + the network's input: pointwise layers only, nothing timed
//
// us/batch   the GPU's time, the host out of it: PlacedNetworkTiming::Runner::gated, median of --samples
// fuse ms    what finding, compiling and timing the groups added to place(): the first placement of the network in the
//            process / the same network again, whose results are kept. The driver's own cache hides compile time: run with
//            CUDA_CACHE_DISABLE=1
// differ     the root mean square of the two placements' output difference over the output's: fused values are not rounded to
//            BF16 between kernels, so about 1e-3 to 1e-2
// Usage: thor_network_fusion_benchmark [--batches=16] [--samples=5] [--only=<text in the name>] [--groups]
// --groups prints every group, what it reads with how much other memory the network has used since the last use of each,
// and how it was timed (an equal group's timing once).

#include "PlacedNetworkTiming.h"

#include "DeepLearning/Api/Layers/Activations/Elu.h"
#include "DeepLearning/Api/Layers/Activations/Relu.h"
#include "DeepLearning/Api/Layers/Activations/Relu6.h"
#include "DeepLearning/Api/Layers/Activations/Swish.h"
#include "DeepLearning/Api/Layers/Activations/Tanh.h"
#include "DeepLearning/Api/Layers/Learning/Convolution2d.h"
#include "DeepLearning/Api/Layers/Loss/MeanSquaredError.h"
#include "DeepLearning/Api/Layers/Utility/AdaptiveLayerNorm.h"
#include "DeepLearning/Api/Layers/Utility/Add.h"
#include "DeepLearning/Api/Layers/Utility/BatchNormalization.h"
#include "DeepLearning/Api/Layers/Utility/GroupNorm.h"
#include "DeepLearning/Api/Layers/Utility/LayerNorm.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/RMSNorm.h"
#include "DeepLearning/Api/Layers/Utility/TypeConverter.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Layers/NetworkKernelFusion.h"
#include "test/DeepLearning/Api/Helpers/GradientRivet.h"

#include <cstdlib>
#include <cstring>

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

    [[nodiscard]] std::vector<uint64_t> dims() const {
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
    const Impl::DataType bf16 = Impl::DataType::BF16, fp32 = Impl::DataType::FP32;
    Thor::Network network("network_fusion");
    network.setSeed(7);
    network.setKernelFusionEnabled(fused);
    const std::vector<uint64_t> dims = c.dims();
    const auto input = [&](const char* name, const std::vector<uint64_t>& of) {
        const Thor::Tensor in = Thor::NetworkInput::Builder().network(network).name(name).dimensions(of).dataType(bf16).build().getFeatureOutput().value();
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
        if (c.norm == Case::Norm::Group) return Thor::GroupNorm::Builder().network(network).featureInput(in).groups(32).build().getFeatureOutput().value();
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
            .hasBias(false)
            .noActivation()
            .build()
            .getFeatureOutput()
            .value();
    };
    const auto swish = [&](Thor::Tensor in) { return Thor::Swish::Builder().network(network).featureInput(in).build()->getFeatureOutput().value(); };
    const bool normed = c.norm != Case::Norm::None && c.filter == 0;
    Thor::Tensor y = normed ? tanh(x) : x;  // no sum of a tensor with itself
    for (int block = 0; block < 4; ++block) {
        if (normed)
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
        Thor::NetworkInput labels = Thor::NetworkInput::Builder().network(network).name("labels").dimensions(dims).dataType(bf16).build();
        Thor::MSE loss = Thor::MSE::Builder().network(network).predictions(y).labels(labels.getFeatureOutput().value()).build();
        Thor::NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(fp32).build();
        (void)Thor::Sgd::Builder().network(network).initialLearningRate(1.0e-20f).decay(0.0f).momentum(0.0f).build();
    }
    return network.place(static_cast<uint32_t>(c.batch), inference, std::vector<int32_t>{0}, 1, /*networkOutputsOnGpu=*/inference);
}

std::map<std::string, Impl::Tensor> inputsOf(const Case& c, bool inference) {
    std::vector<uint64_t> dims = c.dims();
    dims.insert(dims.begin(), c.batch);
    std::map<std::string, Impl::Tensor> inputs = {{"x", deviceBf16(dims, 1, 1.0f)}};
    if (!inference) inputs.emplace("labels", deviceBf16(dims, 2, 1.0f));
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

void printGroups(const Impl::NetworkKernelFusion& fusion) {
    for (const Impl::NetworkKernelFusion::Group& group : fusion.groups()) {
        std::string kernels;
        for (const std::string& kernel : group.kernels) kernels += (kernels.empty() ? "" : " + ") + kernel;
        std::printf("    %-10s %-60s %zu launches%s, %.1f MB not written%s\n", group.pass == Impl::CustomLayer::Pass::Training ? "training" : group.pass == Impl::CustomLayer::Pass::Backward ? "backward" : "evaluation",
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
    const std::vector<Case> cases = {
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
    };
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

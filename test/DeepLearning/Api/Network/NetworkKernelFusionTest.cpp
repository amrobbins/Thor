// Kernels fused across the layers of a placed network (NetworkKernelFusion, Network::setKernelFusionEnabled): the setting,
// what is fused, and that a network placed with fusing computes and trains as one placed without.

#include "DeepLearning/Api/Initializers/UniformRandom.h"
#include "DeepLearning/Api/Layers/Activations/Elu.h"
#include "DeepLearning/Api/Layers/Activations/Gelu.h"
#include "DeepLearning/Api/Layers/Activations/HardTanh.h"
#include "DeepLearning/Api/Layers/Activations/Relu.h"
#include "DeepLearning/Api/Layers/Activations/Relu6.h"
#include "DeepLearning/Api/Layers/Activations/Swiglu.h"
#include "DeepLearning/Api/Layers/Activations/Tanh.h"
#include "DeepLearning/Api/Layers/Learning/Attention.h"
#include "DeepLearning/Api/Layers/Learning/Convolution2d.h"
#include "DeepLearning/Api/Layers/Learning/CustomLayer.h"
#include "DeepLearning/Api/Layers/Learning/FullyConnected.h"
#include "DeepLearning/Api/Layers/Loss/BinaryCrossEntropy.h"
#include "DeepLearning/Api/Layers/Loss/HuberLoss.h"
#include "DeepLearning/Api/Layers/Loss/LossShaper.h"
#include "DeepLearning/Api/Layers/Loss/MeanSquaredError.h"
#include "DeepLearning/Api/Layers/Loss/MultiInputCustomLoss.h"
#include "DeepLearning/Api/Layers/Utility/AdaptiveLayerNorm.h"
#include "DeepLearning/Api/Layers/Utility/Add.h"
#include "DeepLearning/Api/Layers/Utility/BatchNormalization.h"
#include "DeepLearning/Api/Layers/Utility/Concatenate.h"
#include "DeepLearning/Api/Layers/Utility/DropOut.h"
#include "DeepLearning/Api/Layers/Utility/GroupNorm.h"
#include "DeepLearning/Api/Layers/Utility/InstanceNorm.h"
#include "DeepLearning/Api/Layers/Utility/LayerNorm.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/RMSNorm.h"
#include "DeepLearning/Api/Layers/Utility/Reshape.h"
#include "DeepLearning/Api/Layers/Utility/Split.h"
#include "DeepLearning/Api/Layers/Utility/TypeConverter.h"
#include "DeepLearning/Api/Layers/Utility/Pooling.h"
#include "DeepLearning/Api/Layers/Utility/Upsample.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Network/StampedNetwork.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Layers/Loss/LossShaper.h"
#include "DeepLearning/Implementation/Layers/MemoryTimeline.h"
#include "DeepLearning/Implementation/Layers/NetworkKernelFusion.h"
#include "DeepLearning/Implementation/Parameter/Parameterizable.h"
#include "Utilities/Common/Event.h"
#include "Utilities/ComputeTopology/MachineEvaluator.h"
#include "Utilities/Expression/CudnnFusedConvolution.h"
#include "Utilities/Expression/DirectConvNdStage.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/StitchedKernels.h"

#include "test/DeepLearning/Api/Helpers/GradientRivet.h"

#include <cuda_fp8.h>

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace {

namespace Impl = ThorImplementation;
using Pass = Impl::CustomLayer::Pass;
using Impl::NetworkKernelFusion;

constexpr uint32_t kBatch = 4;

#define REQUIRE_GPU() \
    if (MachineEvaluator::instance().getNumGpus() == 0) GTEST_SKIP() << "placement requires a GPU"

Thor::Tensor relu(Thor::Network& network, Thor::Tensor in) { return Thor::Relu::Builder().network(network).featureInput(in).build()->getFeatureOutput().value(); }
Thor::Tensor tanhOf(Thor::Network& network, Thor::Tensor in) { return Thor::Tanh::Builder().network(network).featureInput(in).build()->getFeatureOutput().value(); }
Thor::Tensor add(Thor::Network& network, Thor::Tensor left, Thor::Tensor right) {
    return Thor::Add::Builder().network(network).left(left).right(right).build().getFeatureOutput().value();
}

// A network of one output, made and placed twice: with fusing and without, from the same weights.
struct Model {
    std::vector<uint64_t> input_dims, output_dims;
    std::function<Thor::Tensor(Thor::Network&, Thor::Tensor, std::vector<uint64_t>& trainable)> layers;
    // The loss is a sum, so a convolution's gradient grows with the positions: a model of many needs a small rate, or its
    // training diverges, and two networks that differ by a rounding part within a few batches.
    float learning_rate = 1.0e-1f;
};

struct Placed {
    std::shared_ptr<Thor::PlacedNetwork> network;
    std::vector<uint64_t> trainable;  // API ids of the layers with parameters
    bool inference = false;

    [[nodiscard]] const NetworkKernelFusion* fusion() const { return network->getStampedNetwork(0).getKernelFusion(); }
};

// Whether networks run cuDNN's convolutions with what follows them as one graph. Never, but for the test of that: which way is
// faster at a test's small shapes is chance, and the graph may use TF32 tensor cores in FP32 where the convolution does not.
Impl::CudnnFusedGraph cudnn_graphs = Impl::CudnnFusedGraph::Never;

// fp8Rounded: an FP8 tensor's values are rounded to FP8 between fused kernels (Network::setFp8PromotedBetweenFusedKernels).
Placed place(const Model& model, bool fused, bool inference, Impl::DataType dtype, bool fp8Rounded = false) {
    const Impl::ScopedCudnnFusedGraph graphs(cudnn_graphs);
    Placed placed;
    placed.inference = inference;
    Thor::Network network("kernel_fusion");
    network.setSeed(17);
    network.setKernelFusionEnabled(fused);
    network.setFp8PromotedBetweenFusedKernels(!fp8Rounded);
    Thor::NetworkInput x = Thor::NetworkInput::Builder().network(network).name("x").dimensions(model.input_dims).dataType(dtype).build();
    const Thor::Tensor y = model.layers(network, x.getFeatureOutput().value(), placed.trainable);
    Thor::NetworkOutput::Builder().network(network).name("y").inputTensor(y).dataType(Impl::DataType::FP32).build();
    if (!inference) {
        Thor::NetworkInput labels = Thor::NetworkInput::Builder().network(network).name("labels").dimensions(model.output_dims).dataType(dtype).build();
        Thor::MSE loss = Thor::MSE::Builder().network(network).predictions(y).labels(labels.getFeatureOutput().value()).build();
        Thor::NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(Impl::DataType::FP32).build();
        (void)Thor::Sgd::Builder().network(network).initialLearningRate(model.learning_rate).decay(0.0f).momentum(0.9f).build();
    }
    placed.network = network.place(kBatch, inference, std::vector<int32_t>{0}, 1);
    return placed;
}

Impl::Tensor hostValues(const std::vector<uint64_t>& dims, Impl::DataType dtype, uint64_t salt) {
    std::vector<uint64_t> with_batch = {kBatch};
    with_batch.insert(with_batch.end(), dims.begin(), dims.end());
    Impl::Tensor tensor(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU), Impl::TensorDescriptor(dtype, with_batch));
    for (uint64_t i = 0; i < tensor.getTotalNumElements(); ++i) {
        const float value = std::sin(0.37f * static_cast<float>(i) + 1.3f * static_cast<float>(salt));
        if (dtype == Impl::DataType::FP32)
            tensor.getMemPtr<float>()[i] = value;
        else if (dtype == Impl::DataType::FP8_E4M3)
            tensor.getMemPtr<__nv_fp8_e4m3>()[i] = __nv_fp8_e4m3(value);
        else if (dtype == Impl::DataType::FP8_E5M2)
            tensor.getMemPtr<__nv_fp8_e5m2>()[i] = __nv_fp8_e5m2(value);
        else
            tensor.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16(value);
    }
    return tensor;
}

// The outputs of one batch, by name; of its first `valid` examples, where given.
std::map<std::string, std::vector<float>> run(const Model& model, const Placed& placed, Impl::DataType dtype, uint64_t salt, bool training, std::optional<uint32_t> valid = {}) {
    std::map<std::string, Impl::Tensor> inputs = {{"x", hostValues(model.input_dims, dtype, salt)}};
    if (!placed.inference) inputs.emplace("labels", hostValues(model.output_dims, dtype, 100 + salt));
    std::map<std::string, Impl::Tensor> outputs;
    std::map<std::string, Event> ready;
    Batch batch(inputs);
    if (valid.has_value()) batch.setValidExampleCount(valid.value());
    Event done = placed.network->submitBatch(0, batch, outputs, ready, /*isInferenceOnly=*/!training);
    done.synchronize();
    placed.network->synchronize();
    std::map<std::string, std::vector<float>> values;
    Stream stream(0);
    for (const auto& [name, output] : outputs) {
        ready.at(name).synchronize();
        Impl::Tensor host(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU), output.getDescriptor());
        host.copyFromAsync(output, stream);
        stream.synchronize();
        values[name] = std::vector<float>(host.getMemPtr<float>(), host.getMemPtr<float>() + host.getTotalNumElements());
    }
    return values;
}

std::vector<std::vector<float>> parametersOf(const Placed& placed) {
    std::vector<std::vector<float>> all;
    Stream stream(0);
    for (const uint64_t id : placed.trainable) {
        const auto layer = std::dynamic_pointer_cast<Impl::Parameterizable>(placed.network->getStampedNetwork(0).getPhysicalLayerFromApiLayer(id));
        for (const std::string& name : layer->listParameters()) {
            Impl::Tensor device = layer->getParameter(name)->getStorage().value();
            Impl::Tensor host = device.clone(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU));
            host.copyFromAsync(device, stream);
            stream.synchronize();
            std::vector<float>& values = all.emplace_back();
            for (uint64_t i = 0; i < host.getTotalNumElements(); ++i)
                values.push_back(host.getDataType() == Impl::DataType::FP32 ? host.getMemPtr<float>()[i] : __bfloat162float(host.getMemPtr<__nv_bfloat16>()[i]));
        }
    }
    return all;
}

// The root of the mean squared difference, over that of the values.
double differenceOf(const std::vector<float>& got, const std::vector<float>& want) {
    if (got.size() != want.size() || want.empty()) return INFINITY;
    double difference = 0.0, size = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        difference += std::pow(static_cast<double>(got[i]) - want[i], 2);
        size += std::pow(static_cast<double>(want[i]), 2);
    }
    return std::sqrt(difference / (size + 1e-30));
}

void expectSame(const std::map<std::string, std::vector<float>>& got, const std::map<std::string, std::vector<float>>& want, double allowed) {
    ASSERT_EQ(got.size(), want.size());
    for (const auto& [name, values] : want) EXPECT_LE(differenceOf(got.at(name), values), allowed) << name;
}

// Two models trained alike from the same parameters: every one ends where the other's does, but for a hundredth of how far
// it was trained, and some has been trained.
void expectTrainedAlike(const std::vector<std::vector<float>>& got, const std::vector<std::vector<float>>& want, const std::vector<std::vector<float>>& before) {
    ASSERT_EQ(got.size(), want.size());
    double most = 0.0;
    for (size_t p = 0; p < got.size(); ++p) {
        const double trained = differenceOf(before[p], want[p]);
        EXPECT_LE(differenceOf(got[p], want[p]), 1e-2 * trained + 1e-6) << "parameter " << p << ", trained by " << trained;
        most = std::max(most, trained);
    }
    EXPECT_GT(most, 1e-4);
}

// The outputs of training batches. In BF16 two batches, the second after one step of the optimizer, which a wrong gradient
// shows in: fused kernels round less often, and from the third batch on training from weights that differ in their last
// bits drifts apart by itself, further than any bound that would still tell an error.
void expectTrainsTheSame(const Model& model, const Placed& got, const Placed& want, Impl::DataType dtype) {
    const bool fp32 = dtype == Impl::DataType::FP32;
    for (uint64_t batch = 0; batch < (fp32 ? 4u : 2u); ++batch) {
        SCOPED_TRACE((fp32 ? "FP32, batch " : "BF16, batch ") + std::to_string(batch));
        expectSame(run(model, got, dtype, batch, true), run(model, want, dtype, batch, true), fp32 ? 1e-4 : 2e-2);
    }
}

// The groups of a pass, none of which failed.
std::vector<NetworkKernelFusion::Group> groupsOf(const Placed& placed, Pass pass) {
    std::vector<NetworkKernelFusion::Group> groups;
    if (placed.fusion() == nullptr) return groups;
    for (const NetworkKernelFusion::Group& group : placed.fusion()->groups()) {
        EXPECT_EQ(group.failure, "");
        if (group.pass == pass) groups.push_back(group);
    }
    return groups;
}

// The most kernels a pass runs as one.
size_t mostInOneKernel(const Placed& placed, Pass pass) {
    size_t most = 0;
    for (const NetworkKernelFusion::Group& group : groupsOf(placed, pass))
        if (group.fused && group.launches == 1) most = std::max(most, group.kernels.size());
    return most;
}

// fc -> relu -> + another fc's -> tanh -> fc: pointwise kernels between matmuls, fused with nothing timed.
Model pointwiseModel() {
    Model model;
    model.input_dims = {24};
    model.output_dims = {8};
    model.layers = [](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
        const auto fc = [&](Thor::Tensor in, uint64_t width) {
            Thor::FullyConnected layer = Thor::FullyConnected::Builder().network(network).featureInput(in).numOutputFeatures(width).hasBias(true).noActivation().build();
            trainable.push_back(layer.getId());
            return layer.getFeatureOutput().value();
        };
        const Thor::Tensor activated = relu(network, fc(x, 32));
        const Thor::Tensor joined = add(network, fc(x, 32), activated);
        return fc(tanhOf(network, joined), 8);
    };
    return model;
}

// Two equal residual blocks of depthwise convolutions, conv -> relu -> conv -> + the block's input -> relu.
Model convolutionModel() {
    Model model;
    model.input_dims = {12, 12, 8};
    model.output_dims = {12, 12, 8};
    model.layers = [](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
        const auto conv = [&](Thor::Tensor in) {
            Thor::Convolution2d layer = Thor::Convolution2d::Builder().network(network).featureInput(in).numOutputChannels(8).filterHeight(3).filterWidth(3).groups(8)
                                            .verticalStride(1).horizontalStride(1).samePadding().hasBias(true).noActivation().build();
            trainable.push_back(layer.getId());
            return layer.getFeatureOutput().value();
        };
        for (int block = 0; block < 2; ++block) x = relu(network, add(network, x, conv(relu(network, conv(x)))));
        return x;
    };
    return model;
}

// fc -> + another fc's -> a norm -> relu -> fc. AdaptiveLayerNorm's scale and bias are other fcs'. Tokens: the norm and what is
// beside it are on [batch, 4, 16] tensors.
enum class Norm { Layer, Rms, Adaptive, Batch, Instance, Group };

// The normalizations that run their kernels themselves.
Thor::Tensor normalizedBy(Norm kind, Thor::Network& network, Thor::Tensor in, std::vector<uint64_t>& trainable) {
    const auto built = [&](auto builder) {
        const auto norm = builder.network(network).featureInput(in).build();
        trainable.push_back(norm.getId());
        return norm.getFeatureOutput().value();
    };
    if (kind == Norm::Batch) return built(Thor::BatchNormalization::Builder());
    if (kind == Norm::Instance) return built(Thor::InstanceNorm::Builder());
    Thor::GroupNorm::Builder groups;
    groups.groups(4);
    return built(groups);
}

Model normModel(Norm kind, bool tokens) {
    Model model;
    model.input_dims = {24};
    model.output_dims = {8};
    model.layers = [kind, tokens](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
        const auto fc = [&](Thor::Tensor in, uint64_t width) {
            Thor::FullyConnected layer = Thor::FullyConnected::Builder().network(network).featureInput(in).numOutputFeatures(width).hasBias(true).noActivation().build();
            trainable.push_back(layer.getId());
            return layer.getFeatureOutput().value();
        };
        const auto shaped = [&](Thor::Tensor in, const std::vector<uint64_t>& dims) {
            return tokens ? Thor::Reshape::Builder().network(network).featureInput(in).newDimensions(dims).build().getFeatureOutput().value() : in;
        };
        const Thor::Tensor sum = add(network, shaped(fc(x, 64), {4, 16}), shaped(fc(x, 64), {4, 16}));
        const auto scale = Thor::UniformRandom::Builder().minValue(0.5f).maxValue(1.5f).build();
        std::optional<Thor::Tensor> normalized;
        if (kind == Norm::Batch || kind == Norm::Instance || kind == Norm::Group) {
            normalized = normalizedBy(kind, network, sum, trainable);
        } else if (kind == Norm::Layer) {
            Thor::LayerNorm norm = Thor::LayerNorm::Builder().network(network).featureInput(sum).weightsInitializer(scale)
                                       .biasesInitializer(Thor::UniformRandom::Builder().minValue(-0.5f).maxValue(0.5f).build()).build();
            trainable.push_back(norm.getId());
            normalized = norm.getFeatureOutput();
        } else if (kind == Norm::Adaptive) {
            const auto ofTheSample = [&]() {
                const Thor::Tensor of_x = fc(x, tokens ? 16 : 64);
                if (of_x.getDataType() == Impl::DataType::FP32) return of_x;
                return Thor::TypeConverter::Builder().network(network).featureInput(of_x).newDataType(Impl::DataType::FP32).build().getFeatureOutput().value();
            };
            const Thor::Tensor sample_scale = ofTheSample(), sample_bias = ofTheSample();
            normalized = Thor::AdaptiveLayerNorm::Builder().network(network).featureInput(sum).scaleInput(sample_scale).biasInput(sample_bias).build().getFeatureOutput();
        } else {
            Thor::RMSNorm norm = Thor::RMSNorm::Builder().network(network).featureInput(sum).weightsInitializer(scale).build();
            trainable.push_back(norm.getId());
            normalized = norm.getFeatureOutput();
        }
        return fc(shaped(relu(network, normalized.value()), {64}), 8);
    };
    return model;
}

// fc -> tanh -> + (a norm -> relu -> fc) -> fc, on [batch, 4, 16] tensors: the norm first in the branch beside a skip.
Model residualNormModel(Norm kind) {
    Model model;
    model.input_dims = {24};
    model.output_dims = {8};
    model.layers = [kind](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
        const auto fc = [&](Thor::Tensor in, uint64_t width) {
            Thor::FullyConnected layer = Thor::FullyConnected::Builder().network(network).featureInput(in).numOutputFeatures(width).hasBias(true).noActivation().build();
            trainable.push_back(layer.getId());
            return layer.getFeatureOutput().value();
        };
        const auto shaped = [&](Thor::Tensor in, const std::vector<uint64_t>& dims) {
            return Thor::Reshape::Builder().network(network).featureInput(in).newDimensions(dims).build().getFeatureOutput().value();
        };
        const Thor::Tensor skip = tanhOf(network, shaped(fc(x, 64), {4, 16}));
        const Thor::Tensor branch = fc(shaped(relu(network, normalizedBy(kind, network, skip, trainable)), {64}), 64);
        return fc(shaped(add(network, skip, shaped(branch, {4, 16})), {64}), 8);
    };
    return model;
}

// fc -> tanh, which drives the loss, or fc alone -> a loss: of `features` predictions an example.
enum class Report { Batch, PerExample, PerOutput, BatchAndRaw, None };
enum class LossOf { Mse, Huber, Bce, SeveralInputs };

Placed placeLoss(const Model& model, LossOf kind, Report report, bool activated, bool fused, Impl::DataType dtype) {
    Placed placed;
    Thor::Network network("loss_fusion");
    network.setSeed(17);
    network.setKernelFusionEnabled(fused);
    Thor::NetworkInput x = Thor::NetworkInput::Builder().network(network).name("x").dimensions(model.input_dims).dataType(dtype).build();
    Thor::NetworkInput labels = Thor::NetworkInput::Builder().network(network).name("labels").dimensions(model.output_dims).dataType(dtype).build();
    Thor::FullyConnected fc = Thor::FullyConnected::Builder().network(network).featureInput(x.getFeatureOutput().value()).numOutputFeatures(model.output_dims.front()).hasBias(true).noActivation().build();
    placed.trainable.push_back(fc.getId());
    const Thor::Tensor predictions = activated ? tanhOf(network, fc.getFeatureOutput().value()) : fc.getFeatureOutput().value();
    const auto reported = [&](auto& builder) -> std::optional<Thor::Tensor> {
        if (report == Report::Batch) builder.reportsBatchLoss();
        if (report == Report::PerExample) builder.reportsPerExampleLoss();
        if (report == Report::PerOutput) builder.reportsPerOutputLoss();
        if (report == Report::BatchAndRaw) builder.reportsRawLoss();
        if (report == Report::None) builder.reportsNoLoss();
        const auto loss = builder.build();
        if (report == Report::None) return std::nullopt;
        return loss.getLoss();
    };
    const auto built = [&](auto builder) {
        builder.network(network).predictions(predictions).labels(labels.getFeatureOutput().value());
        return reported(builder);
    };
    std::optional<Thor::Tensor> loss;
    if (kind == LossOf::Mse) loss = built(Thor::MSE::Builder());
    if (kind == LossOf::Huber) loss = built(Thor::HuberLoss::Builder());
    if (kind == LossOf::Bce) loss = built(Thor::BinaryCrossEntropy::Builder());
    if (kind == LossOf::SeveralInputs) {
        const Impl::Expression difference = Impl::Expression::input("predictions", Impl::DataType::FP32, Impl::DataType::FP32) - Impl::Expression::input("labels", Impl::DataType::FP32, Impl::DataType::FP32);
        Thor::MultiInputCustomLoss::Builder builder;
        builder.network(network)
            .lossExpression(Impl::DynamicExpression::fromExpressionDefinition(
                Impl::ExpressionDefinition::fromOutputs(Impl::Expression::outputs({{"loss", (difference * difference).withOutputDType(Impl::DataType::FP32)}}))))
            .input("predictions", predictions)
            .auxiliaryInput("labels", labels.getFeatureOutput().value());
        loss = reported(builder);
    }
    if (report == Report::BatchAndRaw) {
        Thor::NetworkOutput::Builder().network(network).name("raw").inputTensor(loss.value()).dataType(Impl::DataType::FP32).build();
        loss = Thor::LossShaper::Builder().network(network).lossInput(loss.value()).reportsBatchLoss().build().getLossOutput();
    }
    if (loss.has_value()) Thor::NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.value()).dataType(Impl::DataType::FP32).build();
    (void)Thor::Sgd::Builder().network(network).initialLearningRate(1.0e-1f).decay(0.0f).momentum(0.9f).build();
    placed.network = network.place(kBatch, /*inferenceOnly=*/false, std::vector<int32_t>{0}, 1);
    return placed;
}

// Whether the network's one loss has given its raw loss's memory back.
bool rawLossReleased(const Placed& placed) {
    size_t losses = 0, released = 0;
    for (const std::shared_ptr<Impl::Layer>& layer : placed.network->getStampedNetwork(0).getOtherLayers())
        if (const auto loss = std::dynamic_pointer_cast<Impl::Loss>(layer); loss != nullptr) {
            ++losses;
            released += loss->getFeatureOutput().value().valuesReleased() ? 1 : 0;
        }
    EXPECT_EQ(losses, 1u);
    return released == 1;
}

// tanh -> + x -> relu -> + x, twice: pointwise layers only. x takes a gradient, so that a training placement has a backward.
// Its backward fuses nothing: an add's gradient is the one it is given, so each relu's and tanh's gradient is also a
// part of x's, and none has one reader.
Model chainModel() {
    Model model;
    model.input_dims = {16, 48};
    model.output_dims = {16, 48};
    model.layers = [](Thor::Network& network, Thor::Tensor input, std::vector<uint64_t>&) {
        const Thor::Tensor x = Thor::GradientRivet::Builder().network(network).tensor(input).passThrough().build().getFeatureOutput().value();
        Thor::Tensor y = x;
        for (int block = 0; block < 2; ++block) y = add(network, relu(network, add(network, tanhOf(network, y), x)), x);
        return y;
    };
    return model;
}

// tanh -> relu -> tanh -> relu of x, which takes a gradient: each gradient of the backward is read by the next alone.
Model unbranchedChainModel() {
    Model model;
    model.input_dims = {16, 48};
    model.output_dims = {16, 48};
    model.layers = [](Thor::Network& network, Thor::Tensor input, std::vector<uint64_t>&) {
        const Thor::Tensor x = Thor::GradientRivet::Builder().network(network).tensor(input).passThrough().build().getFeatureOutput().value();
        return relu(network, tanhOf(network, relu(network, tanhOf(network, x))));
    };
    return model;
}

// Whether the network's loss makes its shaper's sum.
bool lossMakesItsSum(const Placed& placed) {
    size_t shapers = 0, summed = 0;
    for (const std::shared_ptr<Impl::Layer>& layer : placed.network->getStampedNetwork(0).getOtherLayers())
        if (const auto shaper = std::dynamic_pointer_cast<Impl::LossShaper>(layer); shaper != nullptr) {
            ++shapers;
            summed += shaper->isSummedWithLoss() ? 1 : 0;
        }
    EXPECT_EQ(shapers, 1u);
    return summed == 1;
}

struct FusionSwitchedOff {
    FusionSwitchedOff() { setenv("THOR_KERNEL_FUSION", "0", 1); }
    ~FusionSwitchedOff() { unsetenv("THOR_KERNEL_FUSION"); }
};

}  // namespace

// Launches on tensors of 100 bytes, at 1000, 2000, ...
TEST(MemoryTimeline, SaysHowMuchOtherMemoryWasUsedSince) {
    const auto tensor = [](uintptr_t which) { return Impl::MemoryTimeline::Use{1000 * which, 100}; };
    Impl::MemoryTimeline timeline;
    timeline.add({tensor(1), tensor(2)});
    timeline.add({tensor(2), tensor(3)});
    timeline.add({tensor(4)});
    timeline.add({tensor(4), tensor(3)});
    timeline.add({});
    constexpr uint64_t any = 1u << 20;
    ASSERT_EQ(timeline.size(), 5u);
    EXPECT_EQ(timeline.bytesSince(tensor(3), 5, any), 50u);          // half of 4, used with it
    EXPECT_EQ(timeline.bytesSince(tensor(2), 5, any), 200u);         // 4, and 3 once though in two launches
    EXPECT_EQ(timeline.bytesSince(tensor(1), 5, any), 300u);         // and 2, all of it used after 1 was
    EXPECT_EQ(timeline.bytesSince(tensor(4), 3, any), 0u);           // of the launches before the fourth
    EXPECT_EQ(timeline.bytesSince(tensor(1), 0, any), std::nullopt);
    EXPECT_EQ(timeline.bytesSince(tensor(5), 5, any), std::nullopt);  // never used
    EXPECT_EQ(timeline.bytesSince(tensor(1), 5, 299), std::nullopt);  // too much
    EXPECT_EQ(timeline.bytesSince({2050, 10}, 5, any), 200u);         // a part of 2
    EXPECT_EQ(timeline.bytesSince({1900, 100}, 5, any), std::nullopt);  // next to it
    timeline.add({tensor(1)}, /*loads=*/true);
    timeline.add({tensor(2)});
    EXPECT_TRUE(timeline.justLoaded(tensor(1), 7));
    EXPECT_FALSE(timeline.justLoaded(tensor(1), 5));  // before it
    EXPECT_FALSE(timeline.justLoaded(tensor(2), 7));
    EXPECT_FALSE(timeline.justLoaded(tensor(5), 7));
}

TEST(NetworkKernelFusion, IsOnUnlessSetOff) {
    Thor::Network network("kernel_fusion_setting");
    EXPECT_TRUE(network.isKernelFusionEnabled());
    network.setKernelFusionEnabled(false);
    EXPECT_FALSE(network.isKernelFusionEnabled());
}

// What a trainer places is composed from the user's networks.
TEST(NetworkKernelFusion, ANetworkComposedFromOneThatIsOffIsOff) {
    for (const bool enabled : {true, false}) {
        Thor::Network source("source");
        Thor::NetworkInput in = Thor::NetworkInput::Builder().network(source).name("x").dimensions({3}).dataType(Thor::DataType::FP32).build();
        Thor::NetworkOutput::Builder().network(source).name("y").inputTensor(relu(source, in.getFeatureOutput().value())).build();
        source.setKernelFusionEnabled(enabled);
        Thor::Network composed("composed");
        Thor::NetworkInput own = Thor::NetworkInput::Builder().network(composed).name("x").dimensions({3}).dataType(Thor::DataType::FP32).build();
        Thor::ApiTensorRemap remap;
        remap.map(in.getFeatureOutput().value(), own.getFeatureOutput().value());
        (void)composed.cloneSubgraphInto(source, {"y"}, remap);
        EXPECT_EQ(composed.isKernelFusionEnabled(), enabled);
    }
}

TEST(NetworkKernelFusion, TheSettingAndTheProcessSwitchTurnItOff) {
    REQUIRE_GPU();
    const Model model = pointwiseModel();
    EXPECT_NE(place(model, true, true, Impl::DataType::FP32).fusion(), nullptr);
    EXPECT_EQ(place(model, false, true, Impl::DataType::FP32).fusion(), nullptr);
    const FusionSwitchedOff off;
    EXPECT_EQ(place(model, true, true, Impl::DataType::FP32).fusion(), nullptr);
}

// A layer that has opted out (Outputs::withoutKernelFusion) is no part of a kernel, and those around it still are.
TEST(NetworkKernelFusion, ALayerThatHasOptedOutIsByItself) {
    REQUIRE_GPU();
    const Impl::DataType fp32 = Impl::DataType::FP32;
    for (const bool opted_out : {false, true}) {
        Model model;
        model.input_dims = model.output_dims = {24};
        model.layers = [opted_out](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>&) {
            const Thor::Tensor before = tanhOf(network, relu(network, x));
            const Impl::Expression in = Impl::Expression::input("in", Impl::DataType::FP32, Impl::DataType::FP32);
            const Impl::Outputs doubled = Impl::Expression::outputs({{"out", in + in}});
            const Impl::ExpressionDefinition definition = Impl::ExpressionDefinition::fromOutputs(opted_out ? doubled.withoutKernelFusion() : doubled);
            Thor::CustomLayer custom = Thor::CustomLayer::Builder().network(network).expression(Impl::DynamicExpression::fromExpressionDefinition(definition)).inputInterface({{"in", before}}).build();
            return tanhOf(network, relu(network, custom.getOutput("out")));
        };
        const Placed fused = place(model, true, true, fp32), apart = place(model, false, true, fp32);
        EXPECT_EQ(mostInOneKernel(fused, Pass::Evaluation), opted_out ? 2u : 5u);
        expectSame(run(model, fused, fp32, 1, false), run(model, apart, fp32, 1, false), 1e-5);
    }
}

// Kernels that read part of a tensor (a strided span: SwiGLU's halves) are placed, and trained, with fusing on.
TEST(NetworkKernelFusion, LayersThatReadPartsOfTensorsArePlaced) {
    REQUIRE_GPU();
    const Impl::DataType fp32 = Impl::DataType::FP32;
    Model model;
    model.input_dims = {24};
    model.output_dims = {16};
    model.layers = [](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
        Thor::FullyConnected layer = Thor::FullyConnected::Builder().network(network).featureInput(x).numOutputFeatures(32).hasBias(true).noActivation().build();
        trainable.push_back(layer.getId());
        return relu(network, Thor::Swiglu::Builder().network(network).featureInput(layer.getFeatureOutput().value()).build()->getFeatureOutput().value());
    };
    const Placed fused = place(model, true, false, fp32), apart = place(model, false, false, fp32);
    for (uint64_t batch = 0; batch < 3; ++batch) expectSame(run(model, fused, fp32, batch, true), run(model, apart, fp32, batch, true), 1e-4);
}

TEST(NetworkKernelFusion, InferenceOfPointwiseLayersIsOneKernel) {
    REQUIRE_GPU();
    const Model model = pointwiseModel();
    for (const Impl::DataType dtype : {Impl::DataType::FP32, Impl::DataType::BF16}) {
        const Placed fused = place(model, true, true, dtype), apart = place(model, false, true, dtype);
        EXPECT_GE(mostInOneKernel(fused, Pass::Evaluation), 3u);  // relu, add, tanh (and a matmul's bias)
        uint64_t unwritten = 0;
        for (const auto& group : groupsOf(fused, Pass::Evaluation)) unwritten += group.unwritten_bytes;
        EXPECT_GT(unwritten, 0u);
        for (uint64_t salt = 1; salt < 4; ++salt)
            expectSame(run(model, fused, dtype, salt, false), run(model, apart, dtype, salt, false), dtype == Impl::DataType::FP32 ? 1e-5 : 2e-2);
    }
}

// Training batches with validation between them: the two forwards are fused each by itself, and what a backward reads is
// there.
TEST(NetworkKernelFusion, TrainsToTheSameWeights) {
    REQUIRE_GPU();
    const Impl::DataType fp32 = Impl::DataType::FP32;
    for (const Model& model : {pointwiseModel(), convolutionModel()}) {
        const Placed fused = place(model, true, false, fp32), apart = place(model, false, false, fp32);
        ASSERT_NE(fused.fusion(), nullptr);
        EXPECT_GE(groupsOf(fused, Pass::Training).size(), 1u);
        EXPECT_GE(groupsOf(fused, Pass::Evaluation).size(), 1u);
        const std::vector<std::vector<float>> before = parametersOf(fused);
        for (uint64_t batch = 0; batch < 6; ++batch) {
            const bool training = batch % 3 != 2;
            expectSame(run(model, fused, fp32, batch, training), run(model, apart, fp32, batch, training), 1e-4);
        }
        expectTrainedAlike(parametersOf(fused), parametersOf(apart), before);
    }
}

// The kernel of a stage its author wrote (AnnotatedKernels.h) with those around it. In training it also writes the statistics
// its backward reads, and the backward finds them. The backward's kernel takes the ReLU's gradient before it, which is launched
// in the layer behind the norm, and the norm's own layer then makes the gradients of its scale and bias of what that left.
static void expectANormIsFusedWithItsNeighbours(Norm kind) {
    const auto ofTheNorm = [](const Placed& placed, Pass pass) {
        size_t kernels = 0;
        const std::string norm = pass == Pass::Backward ? "row_norm_backward" : "row_norm_forward";
        for (const NetworkKernelFusion::Group& group : groupsOf(placed, pass))
            if (std::find(group.kernels.begin(), group.kernels.end(), norm) != group.kernels.end()) kernels = std::max(kernels, group.kernels.size());
        return kernels;
    };
    for (const bool tokens : {false, true}) {
        SCOPED_TRACE(tokens ? "[batch, tokens, features]" : "[batch, features]");
        const Model model = normModel(kind, tokens);
        for (const Impl::DataType dtype : {Impl::DataType::FP32, Impl::DataType::BF16}) {
            {
                const Placed fused = place(model, true, true, dtype), apart = place(model, false, true, dtype);
                EXPECT_GE(ofTheNorm(fused, Pass::Evaluation), 3u);  // add, norm, relu
                expectSame(run(model, fused, dtype, 1, false), run(model, apart, dtype, 1, false), dtype == Impl::DataType::FP32 ? 1e-5 : 2e-2);
            }
            const Placed fused = place(model, true, false, dtype), apart = place(model, false, false, dtype);
            EXPECT_GE(ofTheNorm(fused, Pass::Training), 3u);
            EXPECT_GE(ofTheNorm(fused, Pass::Backward), 2u);  // relu', norm'
            const std::vector<std::vector<float>> before = parametersOf(fused);
            expectTrainsTheSame(model, fused, apart, dtype);
            if (dtype == Impl::DataType::FP32) expectTrainedAlike(parametersOf(fused), parametersOf(apart), before);
        }
    }
}
TEST(NetworkKernelFusion, ALayerNormIsFusedWithItsNeighbours) {
    REQUIRE_GPU();
    expectANormIsFusedWithItsNeighbours(Norm::Layer);
}
TEST(NetworkKernelFusion, AnRmsNormIsFusedWithItsNeighbours) {
    REQUIRE_GPU();
    expectANormIsFusedWithItsNeighbours(Norm::Rms);
}
TEST(NetworkKernelFusion, AnAdaptiveLayerNormIsFusedWithItsNeighbours) {
    REQUIRE_GPU();
    expectANormIsFusedWithItsNeighbours(Norm::Adaptive);
}

// The normalizations that run their kernels themselves (OwnKernels.h). Their apply is fused with what follows it, and with what
// makes its input where it alone reads that: a batch normalization on its running statistics, in validation and inference.
static void expectAnApplyIsFused(Norm kind, const std::string& kernel, bool tokens) {
    SCOPED_TRACE(kernel + (tokens ? ", [batch, tokens, features]" : ", [batch, features]"));
    const auto kernelsWith = [&](const Placed& placed, Pass pass) {
        std::vector<std::string> kernels;
        for (const NetworkKernelFusion::Group& group : groupsOf(placed, pass))
            if (std::find(group.kernels.begin(), group.kernels.end(), kernel) != group.kernels.end()) kernels = group.kernels;
        return kernels.size();
    };
    const size_t on_running_statistics = kind == Norm::Batch ? 3 : 2;  // add, the apply, relu
    const Model model = normModel(kind, tokens);
    for (const Impl::DataType dtype : {Impl::DataType::FP32, Impl::DataType::BF16}) {
        const bool fp32 = dtype == Impl::DataType::FP32;
        {
            const Placed fused = place(model, true, true, dtype), apart = place(model, false, true, dtype);
            EXPECT_GE(kernelsWith(fused, Pass::Evaluation), on_running_statistics);
            for (uint64_t batch = 0; batch < 2; ++batch) expectSame(run(model, fused, dtype, batch, false), run(model, apart, dtype, batch, false), fp32 ? 1e-5 : 2e-2);
        }
        const Placed fused = place(model, true, false, dtype), apart = place(model, false, false, dtype);
        EXPECT_GE(kernelsWith(fused, Pass::Training), 2u);
        EXPECT_GE(kernelsWith(fused, Pass::Evaluation), on_running_statistics);
        const std::vector<std::vector<float>> before = parametersOf(fused);
        expectTrainsTheSame(model, fused, apart, dtype);
        if (!fp32) continue;
        expectTrainedAlike(parametersOf(fused), parametersOf(apart), before);
        for (const bool training : {false, true, false}) expectSame(run(model, fused, dtype, 7, training), run(model, apart, dtype, 7, training), 1e-4);
    }
}
TEST(NetworkKernelFusion, ABatchNormsApplyIsFusedWithItsNeighbours) {
    REQUIRE_GPU();
    for (const bool tokens : {false, true}) expectAnApplyIsFused(Norm::Batch, "batch_norm_apply", tokens);
}
TEST(NetworkKernelFusion, AnInstanceNormsApplyIsFusedWithWhatFollows) {
    REQUIRE_GPU();
    expectAnApplyIsFused(Norm::Instance, "instance_norm_apply", true);
}
TEST(NetworkKernelFusion, AGroupNormsApplyIsFusedWithWhatFollows) {
    REQUIRE_GPU();
    expectAnApplyIsFused(Norm::Group, "group_norm_apply", true);
}

// Their gradient of x, with the sum with a skip's gradient and the gradient of the activation before: the norm's layer launches
// it, after its own gradients.
TEST(NetworkKernelFusion, ANormsGradientIsFusedWithTheSumAfterIt) {
    REQUIRE_GPU();
    for (const auto& [kind, kernel] : {std::pair(Norm::Batch, "batch_norm_backward_apply"), std::pair(Norm::Instance, "instance_norm_backward_apply"),
                                       std::pair(Norm::Group, "group_norm_backward_apply")}) {
        SCOPED_TRACE(kernel);
        const Model model = residualNormModel(kind);
        for (const Impl::DataType dtype : {Impl::DataType::FP32, Impl::DataType::BF16}) {
            const Placed fused = place(model, true, false, dtype), apart = place(model, false, false, dtype);
            const std::vector<NetworkKernelFusion::Group> groups = groupsOf(fused, Pass::Backward);
            EXPECT_TRUE(std::any_of(groups.begin(), groups.end(), [&](const NetworkKernelFusion::Group& group) { return group.kernels.front() == kernel && group.kernels.size() == 3; }));
            const std::vector<std::vector<float>> before = parametersOf(fused);
            expectTrainsTheSame(model, fused, apart, dtype);
            if (dtype == Impl::DataType::FP32) expectTrainedAlike(parametersOf(fused), parametersOf(apart), before);
        }
    }
}

// The two stages of one layer: an RMSNorm and its epilogue, whose value between them is a temporary of the plan.
TEST(NetworkKernelFusion, AnRmsNormIsFusedWithItsEpilogue) {
    REQUIRE_GPU();
    Model model;
    model.input_dims = {24};
    model.output_dims = {8};
    model.layers = [](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
        const auto fc = [&](Thor::Tensor in, uint64_t width) {
            Thor::FullyConnected layer = Thor::FullyConnected::Builder().network(network).featureInput(in).numOutputFeatures(width).hasBias(true).noActivation().build();
            trainable.push_back(layer.getId());
            return layer.getFeatureOutput().value();
        };
        Thor::RMSNorm norm = Thor::RMSNorm::Builder().network(network).featureInput(fc(x, 64)).epilogue(Thor::RMSNorm::epilogueInput().tanh()).build();
        trainable.push_back(norm.getId());
        return fc(norm.getFeatureOutput().value(), 8);
    };
    for (const Impl::DataType dtype : {Impl::DataType::FP32, Impl::DataType::BF16}) {
        {
            const Placed fused = place(model, true, true, dtype), apart = place(model, false, true, dtype);
            const std::vector<NetworkKernelFusion::Group> groups = groupsOf(fused, Pass::Evaluation);
            EXPECT_TRUE(std::any_of(groups.begin(), groups.end(), [](const NetworkKernelFusion::Group& group) { return group.kernels.front() == "row_norm_forward" && group.kernels.size() == 2; }));
            expectSame(run(model, fused, dtype, 1, false), run(model, apart, dtype, 1, false), dtype == Impl::DataType::FP32 ? 1e-5 : 2e-2);
        }
        const Placed fused = place(model, true, false, dtype), apart = place(model, false, false, dtype);
        const std::vector<std::vector<float>> before = parametersOf(fused);
        expectTrainsTheSame(model, fused, apart, dtype);
        if (dtype == Impl::DataType::FP32) expectTrainedAlike(parametersOf(fused), parametersOf(apart), before);
    }
}

// A layer's activation behind its matmul reads the matmul's result where it lies: in memory of the stream's that the next
// plan writes over. What follows is fused with it, and all of it runs at that layer's turn: the skip it adds is there.
TEST(NetworkKernelFusion, WhatReadsATemporaryIsFusedAtItsOwnTurn) {
    REQUIRE_GPU();
    Model model;
    model.input_dims = {24};
    model.output_dims = {8};
    model.layers = [](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
        const auto fc = [&](Thor::Tensor in, uint64_t width, bool activated) {
            Thor::FullyConnected::Builder builder;
            builder.network(network).featureInput(in).numOutputFeatures(width).hasBias(true);
            Thor::FullyConnected layer = activated ? builder.activation(Thor::Tanh::Builder().build()).build() : builder.noActivation().build();
            trainable.push_back(layer.getId());
            return layer.getFeatureOutput().value();
        };
        for (int block = 0; block < 2; ++block) {
            const Thor::Tensor skip = fc(x, 32, false);
            x = relu(network, add(network, skip, fc(fc(skip, 32, true), 32, true)));
        }
        return fc(x, 8, false);
    };
    for (const Impl::DataType dtype : {Impl::DataType::FP32, Impl::DataType::BF16}) {
        const auto expectFused = [](const Placed& placed, Pass pass) {
            const std::vector<NetworkKernelFusion::Group> groups = groupsOf(placed, pass);
            EXPECT_EQ(std::count_if(groups.begin(), groups.end(), [](const NetworkKernelFusion::Group& group) { return group.fused && group.launches == 1 && group.kernels.size() == 3; }), 2);
        };
        {
            const Placed fused = place(model, true, true, dtype), apart = place(model, false, true, dtype);
            expectFused(fused, Pass::Evaluation);
            for (uint64_t batch = 0; batch < 2; ++batch) expectSame(run(model, fused, dtype, batch, false), run(model, apart, dtype, batch, false), dtype == Impl::DataType::FP32 ? 1e-5 : 2e-2);
        }
        const Placed fused = place(model, true, false, dtype), apart = place(model, false, false, dtype);
        expectFused(fused, Pass::Training);
        expectFused(fused, Pass::Evaluation);
        const std::vector<std::vector<float>> before = parametersOf(fused);
        expectTrainsTheSame(model, fused, apart, dtype);
        if (dtype == Impl::DataType::FP32) expectTrainedAlike(parametersOf(fused), parametersOf(apart), before);
    }
}

// A full convolution, on cuDNN or on Thor's kernels: what adds its bias, or runs the normalization folded into it at inference,
// is in one group with the residual sum and the activation after it. The engine is set, not left to the layer's contest:
// which engine wins at these small shapes is a matter of timing, and the groups differ by engine.
//   cuDNN, 16 channels          [bias · add · relu]: the sums are cuDNN's, the bias a stage of its own
//   the kernels, 4 channels     [conv · add · relu]: the kernels' forward is one kernel, with the bias in it
//   the kernels, 16 channels    [add · relu]: a dense 3 x 3 of 16 channels takes the kernels three launches, and a stage of
//                               several kernels is not fused (CompiledDirectConvNd::stageFusion)
// In BF16 the second block's group ends with the conversion of the network's output to FP32.
TEST(NetworkKernelFusion, AConvolutionsBiasIsFusedWithWhatFollows) {
    REQUIRE_GPU();
    struct Engine {
        const char* name;
        Impl::ConvNdLayerKernels kernels;
        uint64_t channels;
        size_t kernels_in_a_group;
    };
    for (const Engine& engine : {Engine{"cuDNN", Impl::ConvNdLayerKernels::CUDNN, 16, 3}, Engine{"the kernels", Impl::ConvNdLayerKernels::DIRECT, 4, 3},
                                 Engine{"the kernels in three launches", Impl::ConvNdLayerKernels::DIRECT, 16, 2}}) {
        SCOPED_TRACE(engine.name);
        const Impl::ScopedConvNdLayerKernelsForTests layerKernels(engine.kernels);
        for (const bool normalized : {false, true}) {
            SCOPED_TRACE(normalized ? "a batch normalization folded in" : "a bias");
            Model model;
            model.input_dims = {8, 8, engine.channels};
            model.output_dims = {8, 8, engine.channels};
            model.layers = [normalized, &engine](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
                for (int block = 0; block < 2; ++block) {
                    Thor::Convolution2d conv = Thor::Convolution2d::Builder().network(network).featureInput(x).numOutputChannels(engine.channels)
                                                   .filterHeight(3).filterWidth(3).verticalStride(1).horizontalStride(1).samePadding()
                                                   .hasBias(!normalized).noActivation().build();
                    trainable.push_back(conv.getId());
                    Thor::Tensor y = conv.getFeatureOutput().value();
                    if (normalized) y = normalizedBy(Norm::Batch, network, y, trainable);
                    x = relu(network, add(network, x, y));
                }
                return x;
            };
            for (const Impl::DataType dtype : {Impl::DataType::FP32, Impl::DataType::BF16}) {
                SCOPED_TRACE(dtype == Impl::DataType::FP32 ? "FP32" : "BF16");
                const Placed fused = place(model, true, true, dtype), apart = place(model, false, true, dtype);
                const std::vector<NetworkKernelFusion::Group> groups = groupsOf(fused, Pass::Evaluation);
                std::string found;
                for (const NetworkKernelFusion::Group& group : groups) {
                    found += " [";
                    for (size_t k = 0; k < group.kernels.size(); ++k) found += (k == 0 ? "" : " · ") + group.kernels[k];
                    found += "]";
                }
                // In BF16 the second block's group also converts the network's output to FP32 (NetworkOutput's dtype).
                std::vector<size_t> sizes;
                for (const NetworkKernelFusion::Group& group : groups) sizes.push_back(group.kernels.size());
                std::sort(sizes.begin(), sizes.end());
                const size_t last = engine.kernels_in_a_group + (dtype == Impl::DataType::BF16 ? 1 : 0);
                EXPECT_EQ(sizes, (std::vector<size_t>{engine.kernels_in_a_group, last})) << "groups:" << found;
                for (uint64_t batch = 0; batch < 2; ++batch) expectSame(run(model, fused, dtype, batch, false), run(model, apart, dtype, batch, false), dtype == Impl::DataType::FP32 ? 1e-5 : 2e-2);
            }
        }
    }
}

// A convolution of cuDNN's and the kernels behind it, run as one graph of cuDNN's wherever it has one, compute and train as the
// convolution and the kernels apart: with a skip; with an activation whose gradient reads the sums, which training stores; with a
// kernel after them that cuDNN has not; and with a single kernel after it, which is in no group.
TEST(NetworkKernelFusion, AConvolutionRunsWithWhatFollowsItInOneGraph) {
    REQUIRE_GPU();
    const Impl::ScopedConvNdLayerKernelsForTests layerKernels(Impl::ConvNdLayerKernels::CUDNN);
    struct ScopedGraphs {
        ScopedGraphs() { cudnn_graphs = Impl::CudnnFusedGraph::Always; }
        ~ScopedGraphs() { cudnn_graphs = Impl::CudnnFusedGraph::Never; }
    } always;
    const Impl::ScopedKernelFusionCensus kept;
    constexpr uint64_t kChannels = 16;
    const auto convolutionOf = [](Thor::Network& network, Thor::Tensor x, bool bias, std::vector<uint64_t>& trainable) {
        Thor::Convolution2d layer = Thor::Convolution2d::Builder().network(network).featureInput(x).numOutputChannels(kChannels).filterHeight(3).filterWidth(3).verticalStride(1).horizontalStride(1)
                                        .samePadding().hasBias(bias).noActivation().build();
        trainable.push_back(layer.getId());
        return layer.getFeatureOutput().value();
    };
    const auto geluOf = [](Thor::Network& network, Thor::Tensor x) { return Thor::Gelu::Builder().network(network).featureInput(x).build()->getFeatureOutput().value(); };
    struct Case {
        const char* name;
        std::function<Thor::Tensor(Thor::Network&, Thor::Tensor, std::vector<uint64_t>&)> block;
        uint64_t size;        // of the output's height and width after two blocks of 8 x 8
        size_t in_graph;      // kernels of a block in cuDNN's graph, at the least
        bool more_after_it;   // a block has kernels that are not
    };
    const std::vector<Case> cases = {
        {"a skip and a ReLU", [&](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) { return relu(network, add(network, x, convolutionOf(network, x, true, trainable))); }, 8, 3, false},
        {"a GELU", [&](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) { return geluOf(network, convolutionOf(network, x, true, trainable)); }, 8, 2, false},
        {"a ReLU and a pooling",
         [&](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
             return Thor::Pooling::Builder().network(network).featureInput(relu(network, convolutionOf(network, x, true, trainable))).type(Thor::Pooling::Type::MAX).window({2, 2}).stride({2, 2}).padding({0, 0})
                 .build().getFeatureOutput().value();
         },
         2, 2, true},
        {"a ReLU alone", [&](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) { return relu(network, convolutionOf(network, x, false, trainable)); }, 8, 1, false}};
    for (const Case& c : cases) {
        Model model;
        model.input_dims = {8, 8, kChannels};
        model.output_dims = {c.size, c.size, kChannels};
        model.learning_rate = 1.0e-4f;
        model.layers = [&c](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) { return c.block(network, c.block(network, x, trainable), trainable); };
        for (const Impl::DataType dtype : {Impl::DataType::FP32, Impl::DataType::BF16}) {
            SCOPED_TRACE(std::string(c.name) + (dtype == Impl::DataType::FP32 ? ", FP32" : ", BF16"));
            const Placed fused = place(model, true, false, dtype), apart = place(model, false, false, dtype);
            ASSERT_NE(fused.fusion(), nullptr);
            for (const Pass pass : {Pass::Training, Pass::Evaluation}) {
                size_t convolutions = 0, whole = 0;
                for (const NetworkKernelFusion::Convolution& convolution : fused.fusion()->convolutions()) {
                    if (convolution.pass != pass) continue;
                    EXPECT_TRUE(convolution.fused) << convolution.layer << ": " << convolution.why_not;
                    EXPECT_GE(convolution.in_graph, c.in_graph);
                    ++convolutions;
                    whole += convolution.kernels.size() == convolution.in_graph ? 1 : 0;
                }
                EXPECT_EQ(convolutions, 2u) << "pass " << static_cast<int>(pass);
                if (c.more_after_it) {
                    EXPECT_LT(whole, convolutions) << "pass " << static_cast<int>(pass);
                } else {
                    EXPECT_GT(whole, 0u) << "pass " << static_cast<int>(pass);
                }
            }
            // What the convolutions write is in the graph, and the census says so.
            ASSERT_NE(fused.fusion()->census(), nullptr);
            for (const Impl::KernelFusionCensus::Pass& pass : fused.fusion()->census()->passes()) {
                if (pass.pass == Pass::Backward) continue;
                size_t sums = 0;
                for (const Impl::KernelFusionCensus::Passage& passage : pass.passages) {
                    if (!passage.written_by.ends_with(" Convolution")) continue;
                    ++sums;
                    EXPECT_EQ(passage.verdict.reach, Impl::KernelFusionCensus::Reach::Fused) << passage.written_by << " -> " << passage.read_by << ": " << passage.verdict.why;
                }
                EXPECT_EQ(sums, 2u);
            }
            // cuDNN may choose TF32 tensor cores for the graph and not for the convolution alone, or the other way round.
            const bool fp32 = dtype == Impl::DataType::FP32;
            const std::vector<std::vector<float>> before = parametersOf(fused);
            expectSame(run(model, fused, dtype, 7, false), run(model, apart, dtype, 7, false), fp32 ? 5e-3 : 2e-2);
            for (uint64_t batch = 0; batch < (fp32 ? 3u : 2u); ++batch) {
                SCOPED_TRACE("batch " + std::to_string(batch));
                expectSame(run(model, fused, dtype, batch, true), run(model, apart, dtype, batch, true), fp32 ? 5e-3 : 2e-2);
            }
            if (fp32) expectTrainedAlike(parametersOf(fused), parametersOf(apart), before);
        }
    }
}

// The gradients of ReLU, ReLU6, hard tanh and ELU read their results, so what is fused before them is not written in training
// either.
static void expectTheOperandUnwritten(const std::function<Thor::Tensor(Thor::Network&, Thor::Tensor)>& activation) {
    Model model;
    model.input_dims = {24};
    model.output_dims = {8};
    model.layers = [&](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
        const auto fc = [&](Thor::Tensor in, uint64_t width) {
            Thor::FullyConnected layer = Thor::FullyConnected::Builder().network(network).featureInput(in).numOutputFeatures(width).hasBias(true).noActivation().build();
            trainable.push_back(layer.getId());
            return layer.getFeatureOutput().value();
        };
        return fc(activation(network, add(network, fc(x, 32), fc(x, 32))), 8);
    };
    for (const Impl::DataType dtype : {Impl::DataType::FP32, Impl::DataType::BF16}) {
        const Placed fused = place(model, true, false, dtype), apart = place(model, false, false, dtype);
        EXPECT_GE(mostInOneKernel(fused, Pass::Training), 2u);  // add, the activation
        uint64_t unwritten = 0;
        for (const auto& group : groupsOf(fused, Pass::Training)) unwritten += group.unwritten_bytes;
        EXPECT_GT(unwritten, 0u);
        const std::vector<std::vector<float>> before = parametersOf(fused);
        expectTrainsTheSame(model, fused, apart, dtype);
        if (dtype == Impl::DataType::FP32) expectTrainedAlike(parametersOf(fused), parametersOf(apart), before);
    }
}
TEST(NetworkKernelFusion, TrainingLeavesAReluOperandUnwritten) {
    REQUIRE_GPU();
    expectTheOperandUnwritten(relu);
}
TEST(NetworkKernelFusion, TrainingLeavesOtherActivationsOperandsUnwritten) {
    REQUIRE_GPU();
    const auto of = [](auto builder, Thor::Network& network, Thor::Tensor in) { return builder.network(network).featureInput(in).build()->getFeatureOutput().value(); };
    {
        SCOPED_TRACE("relu6");
        expectTheOperandUnwritten([&](Thor::Network& network, Thor::Tensor in) { return of(Thor::Relu6::Builder(), network, in); });
    }
    {
        SCOPED_TRACE("hard tanh");
        expectTheOperandUnwritten([&](Thor::Network& network, Thor::Tensor in) { return of(Thor::HardTanh::Builder(), network, in); });
    }
    {
        SCOPED_TRACE("elu");
        expectTheOperandUnwritten([&](Thor::Network& network, Thor::Tensor in) { return of(Thor::Elu::Builder(), network, in); });
    }
}

// Backward, a convolution's gradient of x and the gradient of the activation before it are one group. The convolution
// launches it, and its other gradients by itself.
TEST(NetworkKernelFusion, ABackwardFusesAConvolutionsGradientWithTheActivationsBeforeIt) {
    REQUIRE_GPU();
    const Impl::DataType fp32 = Impl::DataType::FP32;
    Model model;
    model.input_dims = model.output_dims = {12, 12, 8};
    model.layers = [](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
        const auto conv = [&](Thor::Tensor in) {
            Thor::Convolution2d layer = Thor::Convolution2d::Builder().network(network).featureInput(in).numOutputChannels(8).filterHeight(3).filterWidth(3).groups(8)
                                            .verticalStride(1).horizontalStride(1).samePadding().hasBias(true).noActivation().build();
            trainable.push_back(layer.getId());
            return layer.getFeatureOutput().value();
        };
        // Four, for the gradients between them to take turns in the backward pool's buffers.
        x = conv(relu(network, conv(tanhOf(network, conv(relu(network, conv(x)))))));
        return x;
    };
    const Placed fused = place(model, true, false, fp32), apart = place(model, false, false, fp32);
    const std::vector<NetworkKernelFusion::Group> groups = groupsOf(fused, Pass::Backward);
    EXPECT_EQ(groups.size(), 3u);
    for (const NetworkKernelFusion::Group& group : groups) {
        EXPECT_EQ(group.kernels.size(), 2u);
        EXPECT_FALSE(group.units.empty());  // timed: faster apart is as good an answer
        EXPECT_EQ(group.unwritten_bytes > 0, group.fused);
    }
    const std::vector<std::vector<float>> before = parametersOf(fused);
    for (uint64_t batch = 0; batch < 6; ++batch) expectSame(run(model, fused, fp32, batch, true), run(model, apart, fp32, batch, true), 1e-4);
    expectTrainedAlike(parametersOf(fused), parametersOf(apart), before);
}

// A residual block's input goes to its first convolution and to its skip, whose gradients a fanout adds: the convolution's,
// the sum and the gradient of the activation before the block are one group.
TEST(NetworkKernelFusion, ABackwardFusesTheSumWithASkipsGradient) {
    REQUIRE_GPU();
    const Impl::DataType fp32 = Impl::DataType::FP32;
    const Model model = convolutionModel();
    const Placed fused = place(model, true, false, fp32), apart = place(model, false, false, fp32);
    // Of both blocks the second convolution's; of the second block the first's. The first block's input takes no gradient.
    const std::vector<NetworkKernelFusion::Group> groups = groupsOf(fused, Pass::Backward);
    ASSERT_EQ(groups.size(), 3u);
    size_t sums = 0;
    for (const NetworkKernelFusion::Group& group : groups) {
        const bool has_sum = std::any_of(group.layers.begin(), group.layers.end(), [](const std::string& layer) { return layer.starts_with("TensorFanout"); });
        sums += has_sum ? 1 : 0;
        EXPECT_EQ(group.kernels.size(), has_sum ? 3u : 2u);
    }
    EXPECT_EQ(sums, 1u);
    const std::vector<std::vector<float>> before = parametersOf(fused);
    for (uint64_t batch = 0; batch < 6; ++batch) expectSame(run(model, fused, fp32, batch, true), run(model, apart, fp32, batch, true), 1e-4);
    expectTrainedAlike(parametersOf(fused), parametersOf(apart), before);
}

// Two branches that do not wait for each other: the sum is launched where it was, by the fanout, once both gradients are
// there, and the gradient of the activation before the branches with it.
TEST(NetworkKernelFusion, ABackwardFusesASumOfTwoBranches) {
    REQUIRE_GPU();
    const Impl::DataType fp32 = Impl::DataType::FP32;
    Model model;
    model.input_dims = {24};
    model.output_dims = {8};
    model.layers = [](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
        const auto fc = [&](Thor::Tensor in, uint64_t width) {
            Thor::FullyConnected layer = Thor::FullyConnected::Builder().network(network).featureInput(in).numOutputFeatures(width).hasBias(true).noActivation().build();
            trainable.push_back(layer.getId());
            return layer.getFeatureOutput().value();
        };
        const Thor::Tensor shared = tanhOf(network, fc(x, 32));
        return fc(relu(network, add(network, fc(shared, 32), fc(shared, 32))), 8);
    };
    const Placed fused = place(model, true, false, fp32), apart = place(model, false, false, fp32);
    const std::vector<NetworkKernelFusion::Group> groups = groupsOf(fused, Pass::Backward);
    EXPECT_TRUE(std::any_of(groups.begin(), groups.end(), [](const NetworkKernelFusion::Group& group) { return group.fused && group.layers.front().starts_with("TensorFanout") && group.kernels.size() == 2; }));
    const std::vector<std::vector<float>> before = parametersOf(fused);
    for (uint64_t batch = 0; batch < 4; ++batch) expectSame(run(model, fused, fp32, batch, true), run(model, apart, fp32, batch, true), 1e-4);
    expectTrainedAlike(parametersOf(fused), parametersOf(apart), before);
}

// Pointwise layers in a row: their gradients are one kernel, whichever of the pool's buffers they are in.
TEST(NetworkKernelFusion, ABackwardFusesPointwiseLayers) {
    REQUIRE_GPU();
    Model model;
    model.input_dims = {24};
    model.output_dims = {8};
    model.layers = [](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
        const auto fc = [&](Thor::Tensor in, uint64_t width) {
            Thor::FullyConnected layer = Thor::FullyConnected::Builder().network(network).featureInput(in).numOutputFeatures(width).hasBias(true).noActivation().build();
            trainable.push_back(layer.getId());
            return layer.getFeatureOutput().value();
        };
        return fc(tanhOf(network, relu(network, tanhOf(network, fc(x, 32)))), 8);
    };
    for (const Impl::DataType dtype : {Impl::DataType::FP32, Impl::DataType::BF16}) {
        const Placed fused = place(model, true, false, dtype), apart = place(model, false, false, dtype);
        EXPECT_GE(mostInOneKernel(fused, Pass::Backward), 2u);
        const std::vector<std::vector<float>> before = parametersOf(fused);
        expectTrainsTheSame(model, fused, apart, dtype);
        if (dtype == Impl::DataType::FP32) expectTrainedAlike(parametersOf(fused), parametersOf(apart), before);
    }
}

// A sum over separate axes is one joined pass, an elementwise kernel on both sides: tanh -> the sum over the 2s of
// [batch, 24, 2, 24, 2, 16] -> relu is one kernel.
TEST(NetworkKernelFusion, AJoinedReductionIsFusedWithItsNeighbours) {
    REQUIRE_GPU();
    Model model;
    model.input_dims = {24, 2, 24, 2, 16};
    model.output_dims = {24, 24, 16};
    model.layers = [](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>&) {
        const Thor::Tensor before = tanhOf(network, x);
        const Impl::Expression in = Impl::Expression::input("in", Impl::DataType::FP32, before.getDataType());
        const Impl::ExpressionDefinition sum = Impl::ExpressionDefinition::fromOutputs(Impl::Expression::outputs({{"out", in.reduce_sum({2, 4}, {2, 4}, Impl::DataType::FP32).withOutputDType(before.getDataType())}}));
        Thor::CustomLayer custom = Thor::CustomLayer::Builder().network(network).expression(Impl::DynamicExpression::fromExpressionDefinition(sum)).inputInterface({{"in", before}}).build();
        return relu(network, custom.getOutput("out"));
    };
    for (const Impl::DataType dtype : {Impl::DataType::FP32, Impl::DataType::BF16}) {
        SCOPED_TRACE(dtype == Impl::DataType::FP32 ? "FP32" : "BF16");
        const Placed fused = place(model, true, true, dtype), apart = place(model, false, true, dtype);
        const std::vector<NetworkKernelFusion::Group> groups = groupsOf(fused, Pass::Evaluation);
        EXPECT_TRUE(std::any_of(groups.begin(), groups.end(), [](const NetworkKernelFusion::Group& group) {
            return group.kernels.size() >= 3 && std::find(group.kernels.begin(), group.kernels.end(), "joined_reduction") != group.kernels.end();
        }));
        for (uint64_t salt = 1; salt < 3; ++salt) expectSame(run(model, fused, dtype, salt, false), run(model, apart, dtype, salt, false), dtype == Impl::DataType::FP32 ? 1e-5 : 2e-2);
    }
}

// Its use in training: maps of 16 x 16 to which a value for each place in a 2 x 2 cell is added are 32 x 32, and their gradient
// sums over the 2s, as that of an upsampling by whole factors does. Whether it is in a group depends on where the gradients'
// memory is; the network trains as one without fusing.
TEST(NetworkKernelFusion, ABroadcastsGradientTrainsTheSame) {
    REQUIRE_GPU();
    Model model;
    model.input_dims = {8};
    model.output_dims = {32, 32, 16};
    model.layers = [](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
        Thor::FullyConnected fc = Thor::FullyConnected::Builder().network(network).featureInput(x).numOutputFeatures(16 * 16 * 16).hasBias(true).noActivation().build();
        trainable.push_back(fc.getId());
        const Thor::Tensor maps = Thor::Reshape::Builder().network(network).featureInput(fc.getFeatureOutput().value()).newDimensions({16, 16, 16}).build().getFeatureOutput().value();
        const Thor::Tensor before = tanhOf(network, maps);
        // By the batch's size, so it is made from the tensors. (The factors are the other operand's: broadcastTo's dimensions hold
        // the batch as a number, which a CustomLayer cannot save.)
        const Impl::DynamicExpression up({"in", "cell"}, {"out"}, [](const Impl::DynamicExpression::TensorMap& inputs, const Impl::DynamicExpression::TensorMap& outputs, Stream& stream) -> Impl::DynamicExpressionBuild {
            const std::vector<uint64_t> d = inputs.at("in").getDimensions();  // [batch, height, width, channels]
            const Impl::DataType dtype = inputs.at("in").getDataType();
            const Impl::Expression in = Impl::Expression::input("in", Impl::DataType::FP32, dtype), cell = Impl::Expression::input("cell", Impl::DataType::FP32, inputs.at("cell").getDataType());
            const Impl::Expression repeated = (in.reshape({d[0], d[1], 1, d[2], 1, d[3] / 2, 2}) + cell.reshape({d[0], 1, 2, 1, 2, 1, 2})).reshape({d[0], 2 * d[1], 2 * d[2], d[3]});
            const auto definition = std::make_shared<Impl::ExpressionDefinition>(Impl::ExpressionDefinition::fromOutputs(Impl::Expression::outputs({{"out", repeated.withOutputDType(dtype)}})));
            return Impl::DynamicExpressionBuild{
                .equation = std::make_shared<Impl::FusedEquation>(Impl::FusedEquation::compile(definition->outputs, stream.getGpuNum())),
                .stamp_inputs = inputs,
                .tensor_scalar_inputs = {},
                .preallocated_outputs = outputs,
                .requested_output_shapes = {},
                .pre_forward_hook = {},
                .serialized_definition = definition,
            };
        });
        Thor::CustomLayer custom = Thor::CustomLayer::Builder().network(network).expression(up).inputInterface({{"in", before}, {"cell", x}}).build();
        return relu(network, custom.getOutput("out"));
    };
    for (const Impl::DataType dtype : {Impl::DataType::FP32, Impl::DataType::BF16}) {
        const Placed fused = place(model, true, false, dtype), apart = place(model, false, false, dtype);
        (void)groupsOf(fused, Pass::Backward);  // none failed
        const std::vector<std::vector<float>> before = parametersOf(fused);
        expectTrainsTheSame(model, fused, apart, dtype);
        if (dtype == Impl::DataType::FP32) expectTrainedAlike(parametersOf(fused), parametersOf(apart), before);
    }
}

// An upsampling to a size that is no whole multiple, a feature pyramid's top-down step: its kernel, the add of the lateral in
// the same expression and the activation after it are one launch, and so are a resampling and the activation after that.
TEST(NetworkKernelFusion, AnUpsamplingIsFusedWithWhatReadsIt) {
    REQUIRE_GPU();
    Model model;
    model.input_dims = model.output_dims = {25, 25, 16};
    model.layers = [](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>&) {
        const Impl::DataType dtype = x.getDataType();
        const Impl::Expression in = Impl::Expression::input("in", dtype, dtype), lateral = Impl::Expression::input("lateral", dtype, dtype);
        const auto layerOf = [&](const Impl::Expression& out, const Thor::CustomLayer::TensorMap& inputs) {
            const auto definition = Impl::ExpressionDefinition::fromOutputs(Impl::Expression::outputs({{"out", out.withOutputDType(dtype)}}));
            Thor::CustomLayer custom = Thor::CustomLayer::Builder().network(network).expression(Impl::DynamicExpression::fromExpressionDefinition(definition)).inputInterface(inputs).build();
            return custom.getOutput("out");
        };
        const Thor::Tensor small = tanhOf(network, layerOf(in.upsampleTo({13, 13}), {{"in", x}}));
        return relu(network, layerOf(in.upsampleTo({25, 25}) + lateral, {{"in", small}, {"lateral", x}}));
    };
    for (const Impl::DataType dtype : {Impl::DataType::FP32, Impl::DataType::BF16}) {
        SCOPED_TRACE(dtype == Impl::DataType::FP32 ? "FP32" : "BF16");
        const Placed fused = place(model, true, true, dtype), apart = place(model, false, true, dtype);
        std::vector<size_t> kernels;  // of the groups with an upsampling
        for (const NetworkKernelFusion::Group& group : groupsOf(fused, Pass::Evaluation))
            if (group.fused && std::find(group.kernels.begin(), group.kernels.end(), "upsample_nearest_forward") != group.kernels.end()) {
                kernels.push_back(group.kernels.size());
                EXPECT_EQ(group.launches, 1u);
            }
        ASSERT_EQ(kernels.size(), 2u);
        std::sort(kernels.begin(), kernels.end());
        EXPECT_EQ(kernels.front(), 2u);
        EXPECT_GE(kernels.back(), 3u);  // and what converts the network's output
        for (uint64_t salt = 1; salt < 3; ++salt) expectSame(run(model, fused, dtype, salt, false), run(model, apart, dtype, salt, false), dtype == Impl::DataType::FP32 ? 1e-5 : 2e-2);
    }
}

// What a benchmark is given to time a layer with is how its network runs it: the plans' fusions where the pass fused their
// kernels, and none in a network placed without.
TEST(NetworkKernelFusion, TheDiagnosticsHaveHowTheNetworkRunsALayersPlans) {
    REQUIRE_GPU();
    Model model;
    model.input_dims = {13, 13, 16};
    model.output_dims = {25, 25, 16};
    model.layers = [](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& layers) {
        const Thor::Upsample up = Thor::Upsample::Builder().network(network).featureInput(x).outputSize({25, 25}).build();
        layers.push_back(up.getId());
        return tanhOf(network, up.getFeatureOutput().value());
    };
    for (const bool fused : {true, false}) {
        SCOPED_TRACE(fused ? "fused" : "apart");
        const Placed placed = place(model, fused, true, Impl::DataType::BF16);
        const auto layer = std::dynamic_pointer_cast<Impl::CustomLayer>(placed.network->getStampedNetwork(0).getPhysicalLayerFromApiLayer(placed.trainable.at(0)));
        ASSERT_NE(layer, nullptr);
        const Impl::CustomLayer::StampedPlansForDiagnostics plans = layer->stampedPlansForDiagnostics(/*evaluation=*/true);
        ASSERT_NE(plans.forward, nullptr);
        EXPECT_EQ(plans.forward_fusion != nullptr, fused);
        EXPECT_EQ(plans.backward_fusion, nullptr);
    }
}

// In training, the Upsample layer between two activations: its gradient, by whole factors one joined sum and else a kernel, is
// offered as one kernel with the gradient of the activation before it, and a nearest one's with that of the activation after
// it too: the pool puts what each reads and writes apart. The network trains as one without fusing.
TEST(NetworkKernelFusion, AnUpsamplingsGradientIsFusedWithItsNeighbours) {
    REQUIRE_GPU();
    using Mode = Thor::Upsample::Mode;
    struct Case {
        const char* name;
        Mode mode;
        bool whole;
        std::string kernel;
        size_t kernels;
    };
    for (const Case& c : std::vector<Case>{{"nearest x2", Mode::NEAREST, true, "joined_reduction", 3},
                                           {"nearest 13 to 25", Mode::NEAREST, false, "upsample_nearest_backward", 3},
                                           {"linear x2", Mode::LINEAR, true, "upsample_linear_backward", 2}}) {
        SCOPED_TRACE(c.name);
        Model model;
        model.input_dims = {8};
        const uint32_t size = c.whole ? 26 : 25;
        model.output_dims = {size, size, 64};
        model.layers = [&c, size](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
            Thor::FullyConnected fc = Thor::FullyConnected::Builder().network(network).featureInput(x).numOutputFeatures(13 * 13 * 64).hasBias(true).noActivation().build();
            trainable.push_back(fc.getId());
            const Thor::Tensor maps = Thor::Reshape::Builder().network(network).featureInput(fc.getFeatureOutput().value()).newDimensions({13, 13, 64}).build().getFeatureOutput().value();
            Thor::Upsample::Builder up;
            up.network(network).featureInput(tanhOf(network, maps)).mode(c.mode);
            if (c.whole)
                up.scale({2, 2});
            else
                up.outputSize({size, size});
            return tanhOf(network, up.build().getFeatureOutput().value());
        };
        for (const Impl::DataType dtype : {Impl::DataType::FP32, Impl::DataType::BF16}) {
            SCOPED_TRACE(dtype == Impl::DataType::FP32 ? "FP32" : "BF16");
            const Placed fused = place(model, true, false, dtype), apart = place(model, false, false, dtype);
            // No backward reads what an upsampling makes, so in a group it is not written. (Whole factors, nearest, are an
            // expression's broadcast.)
            const std::string made = c.whole && c.mode == Mode::NEAREST ? "expression_broadcastto" : "upsample_";
            const std::vector<NetworkKernelFusion::Group> forward = groupsOf(fused, Pass::Training);
            EXPECT_TRUE(std::any_of(forward.begin(), forward.end(), [&](const NetworkKernelFusion::Group& group) {
                return group.fused && group.unwritten_bytes > 0 && std::any_of(group.kernels.begin(), group.kernels.end(), [&](const std::string& kernel) { return kernel.starts_with(made); });
            }));
            size_t found = 0;
            for (const NetworkKernelFusion::Group& group : groupsOf(fused, Pass::Backward)) {
                const auto at = std::find(group.kernels.begin(), group.kernels.end(), c.kernel);
                if (at == group.kernels.end()) continue;
                ++found;
                EXPECT_GE(group.kernels.size(), c.kernels);
                EXPECT_TRUE(group.fused);
                EXPECT_NE(at + 1, group.kernels.end());  // the gradient of the activation before it
            }
            EXPECT_EQ(found, 1u);
            const std::vector<std::vector<float>> before = parametersOf(fused);
            expectTrainsTheSame(model, fused, apart, dtype);
            if (dtype == Impl::DataType::FP32) expectTrainedAlike(parametersOf(fused), parametersOf(apart), before);
        }
    }
}

// A pooling between two activations. Windows that tile the map read each element once, forward and backward, so the activation in
// front and the gradient behind are in its kernel too; windows that overlap, a maximum's (which keeps places) and an average's,
// take what reads their result. The network computes and trains as one without fusing.
TEST(NetworkKernelFusion, APoolingIsFusedWithItsNeighbours) {
    REQUIRE_GPU();
    using Type = Thor::Pooling::Type;
    struct Case {
        const char* name;
        Type type;
        uint32_t window, stride, padding;
        std::string forward, backward;  // kernels
        size_t together;                // in a group with it, both ways
    };
    for (const Case& c : std::vector<Case>{{"max 2x2 /2", Type::MAX, 2, 2, 0, "pool_forward", "pool_backward_tiled", 3},
                                           {"max 3x3 /2", Type::MAX, 3, 2, 1, "pool_forward", "pool_backward_max_from_places", 2},
                                           {"average 3x3 /1", Type::AVERAGE, 3, 1, 1, "pool_forward", "pool_backward_average", 2}}) {
        SCOPED_TRACE(c.name);
        Model model;
        model.input_dims = {8};
        const uint32_t size = (14 + 2 * c.padding - c.window) / c.stride + 1;
        model.output_dims = {size, size, 64};
        model.layers = [&c](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
            Thor::FullyConnected fc = Thor::FullyConnected::Builder().network(network).featureInput(x).numOutputFeatures(14 * 14 * 64).hasBias(true).noActivation().build();
            trainable.push_back(fc.getId());
            const Thor::Tensor maps = Thor::Reshape::Builder().network(network).featureInput(fc.getFeatureOutput().value()).newDimensions({14, 14, 64}).build().getFeatureOutput().value();
            const Thor::Tensor pooled = Thor::Pooling::Builder().network(network).featureInput(tanhOf(network, maps)).type(c.type).window({c.window, c.window}).stride({c.stride, c.stride}).padding({c.padding, c.padding}).build().getFeatureOutput().value();
            return tanhOf(network, pooled);
        };
        for (const Impl::DataType dtype : {Impl::DataType::FP32, Impl::DataType::BF16}) {
            SCOPED_TRACE(dtype == Impl::DataType::FP32 ? "FP32" : "BF16");
            const Placed fused = place(model, true, false, dtype), apart = place(model, false, false, dtype);
            for (const Pass pass : {Pass::Training, Pass::Evaluation, Pass::Backward}) {
                size_t found = 0;
                for (const NetworkKernelFusion::Group& group : groupsOf(fused, pass)) {
                    if (std::find(group.kernels.begin(), group.kernels.end(), pass == Pass::Backward ? c.backward : c.forward) == group.kernels.end()) continue;
                    ++found;
                    EXPECT_GE(group.kernels.size(), c.together);
                    EXPECT_TRUE(group.fused);
                    EXPECT_EQ(group.launches, 1u);
                }
                EXPECT_EQ(found, 1u) << "pass " << static_cast<int>(pass);
            }
            const std::vector<std::vector<float>> before = parametersOf(fused);
            expectTrainsTheSame(model, fused, apart, dtype);
            if (dtype == Impl::DataType::FP32) expectTrainedAlike(parametersOf(fused), parametersOf(apart), before);
        }
    }
}

// A tensor that several layers read goes on in the kernel of the first of them. Where the others are in the group too nothing of
// it is written; where one is outside, after a matmul that waits for the group, the group stores the tensor for it. Two readers
// that do not wait for each other leave it to neither. The network computes and trains as one without fusing.
TEST(NetworkKernelFusion, ATensorThatSeveralLayersReadIsStoredForTheOthers) {
    REQUIRE_GPU();
    enum class Other { InTheGroup, AfterIt, Beside };
    for (const Other other : {Other::InTheGroup, Other::AfterIt, Other::Beside}) {
        SCOPED_TRACE(other == Other::InTheGroup ? "all in the group" : other == Other::AfterIt ? "one after the group" : "side by side");
        Model model;
        model.input_dims = {24};
        constexpr uint64_t kWidth = 32;
        model.output_dims = {kWidth};
        model.layers = [other](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
            const auto fc = [&](Thor::Tensor in) {
                Thor::FullyConnected layer = Thor::FullyConnected::Builder().network(network).featureInput(in).numOutputFeatures(kWidth).hasBias(false).noActivation().build();
                trainable.push_back(layer.getId());
                return layer.getFeatureOutput().value();
            };
            const Thor::Tensor shared = tanhOf(network, fc(x)), first = relu(network, shared);
            if (other == Other::InTheGroup) return fc(add(network, first, shared));
            if (other == Other::AfterIt) return add(network, fc(first), shared);
            return add(network, fc(first), fc(tanhOf(network, shared)));
        };
        for (const Impl::DataType dtype : {Impl::DataType::FP32, Impl::DataType::BF16}) {
            SCOPED_TRACE(dtype == Impl::DataType::FP32 ? "FP32" : "BF16");
            for (const bool inference : {true, false}) {
                const Placed fused = place(model, true, inference, dtype), apart = place(model, false, inference, dtype);
                size_t together = 0;
                for (const NetworkKernelFusion::Group& group : groupsOf(fused, Pass::Evaluation)) {
                    if (std::find(group.kernels.begin(), group.kernels.end(), "expression_tanh") == group.kernels.end() || std::find(group.kernels.begin(), group.kernels.end(), "expression_max") == group.kernels.end()) continue;
                    ++together;
                    EXPECT_TRUE(group.fused);
                    EXPECT_EQ(group.launches, 1u);
                    // [tanh relu add], of which the sum is written, or [tanh relu], of which what both read is too.
                    const uint64_t tensor = kBatch * kWidth * (dtype == Impl::DataType::FP32 ? 4 : 2);
                    EXPECT_EQ(group.kernels.size(), other == Other::InTheGroup ? 3u : 2u);
                    EXPECT_EQ(group.unwritten_bytes, other == Other::InTheGroup ? 2 * tensor : 0u);
                }
                EXPECT_EQ(together, other == Other::Beside ? 0u : 1u);
                if (inference) {
                    for (uint64_t salt = 1; salt < 3; ++salt) expectSame(run(model, fused, dtype, salt, false), run(model, apart, dtype, salt, false), dtype == Impl::DataType::FP32 ? 1e-5 : 2e-2);
                    continue;
                }
                const std::vector<std::vector<float>> before = parametersOf(fused);
                expectTrainsTheSame(model, fused, apart, dtype);
                if (dtype == Impl::DataType::FP32) expectTrainedAlike(parametersOf(fused), parametersOf(apart), before);
            }
        }
    }
}

// Three branches concatenated, of the channels and of the rows: each is one kernel with what makes it (an activation, an
// upsampling by whole factors, a pooling), which writes it in its place, and in the backward with what reads its gradient. The
// network computes and trains as one without fusing, partial batches too. An input that no kernel on offer makes is still
// copied, beside the others' kernels.
TEST(NetworkKernelFusion, AConcatenationsInputsAreWrittenInTheirPlaces) {
    REQUIRE_GPU();
    for (const uint32_t axis : {2u, 0u}) {
        SCOPED_TRACE(axis == 2 ? "of the channels" : "of the rows");
        Model model;
        model.input_dims = {8};
        model.output_dims = axis == 2 ? std::vector<uint64_t>{26, 26, 128} : std::vector<uint64_t>{78, 26, 64};
        model.layers = [axis](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
            const auto mapsOf = [&](uint64_t size, uint64_t channels) {
                Thor::FullyConnected fc = Thor::FullyConnected::Builder().network(network).featureInput(x).numOutputFeatures(size * size * channels).hasBias(true).noActivation().build();
                trainable.push_back(fc.getId());
                return Thor::Reshape::Builder().network(network).featureInput(fc.getFeatureOutput().value()).newDimensions({size, size, channels}).build().getFeatureOutput().value();
            };
            const uint64_t wide = axis == 2 ? 32 : 64;
            const Thor::Tensor activated = tanhOf(network, mapsOf(26, wide));
            const Thor::Tensor raised = Thor::Upsample::Builder().network(network).featureInput(relu(network, mapsOf(13, 64))).scale({2, 2}).build().getFeatureOutput().value();
            const Thor::Tensor pooled = Thor::Pooling::Builder().network(network).featureInput(mapsOf(26, wide)).type(Thor::Pooling::Type::MAX).window({3, 3}).stride({1, 1}).padding({1, 1}).build().getFeatureOutput().value();
            const Thor::Tensor joined = Thor::Concatenate::Builder().network(network).featureInput(activated).featureInput(raised).featureInput(pooled).concatenationAxis(axis).build().getFeatureOutput().value();
            return tanhOf(network, joined);
        };
        for (const Impl::DataType dtype : {Impl::DataType::FP32, Impl::DataType::BF16}) {
            SCOPED_TRACE(dtype == Impl::DataType::FP32 ? "FP32" : "BF16");
            const Placed fused = place(model, true, false, dtype), apart = place(model, false, false, dtype);
            for (const Pass pass : {Pass::Training, Pass::Evaluation, Pass::Backward}) {
                std::set<std::string> beside;  // what is in a kernel with an input's copy
                for (const NetworkKernelFusion::Group& group : groupsOf(fused, pass)) {
                    const bool backward = pass == Pass::Backward;
                    if ((backward ? group.kernels.front() : group.kernels.back()) != (backward ? "split" : "concatenate")) continue;
                    EXPECT_TRUE(group.fused);
                    EXPECT_EQ(group.launches, 1u);
                    beside.insert(backward ? group.kernels[1] : group.kernels[group.kernels.size() - 2]);
                }
                // (The pooling's gradient reads each element several times, for its windows overlap.)
                EXPECT_EQ(beside.size(), pass == Pass::Backward ? 2u : 3u) << "pass " << static_cast<int>(pass);
            }
            const std::vector<std::vector<float>> before = parametersOf(fused);
            expectTrainsTheSame(model, fused, apart, dtype);
            if (axis != 0) {
                for (const Placed* placed : {&fused, &apart}) (void)run(model, *placed, dtype, 7, true, kBatch - 1);
                expectTrainsTheSame(model, fused, apart, dtype);
            }
            if (dtype == Impl::DataType::FP32) expectTrainedAlike(parametersOf(fused), parametersOf(apart), before);
            expectSame(run(model, fused, dtype, 9, false), run(model, apart, dtype, 9, false), dtype == Impl::DataType::FP32 ? 1e-4 : 2e-2);
        }
    }
    // One branch is made by no kernel that is offered: its copy is launched, and writes nothing over the other's.
    Model model;
    model.input_dims = {8, 16};
    model.output_dims = {8, 32};
    model.layers = [](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>&) {
        return Thor::Concatenate::Builder().network(network).featureInput(x).featureInput(tanhOf(network, x)).concatenationAxis(1).build().getFeatureOutput().value();
    };
    const Placed fused = place(model, true, true, Impl::DataType::FP32), apart = place(model, false, true, Impl::DataType::FP32);
    EXPECT_EQ(mostInOneKernel(fused, Pass::Evaluation), 2u);
    for (uint64_t salt = 1; salt < 3; ++salt) expectSame(run(model, fused, Impl::DataType::FP32, salt, false), run(model, apart, Impl::DataType::FP32, salt, false), 1e-5);
}

// Dropouts between pointwise layers, after a matmul's activation (whose kernel reads a temporary of its plan, and so launches
// the dropout before its layer's turn) and before a sum: each is one kernel with its neighbours, forward and backward, and drops
// what it drops by itself, batch after batch. In validation it is the copy it then is, and with training dropout off in
// training too: the network is fused again when that is set. A network for inference has none, and what is on each side of it
// is one kernel.
TEST(NetworkKernelFusion, ADropoutIsFusedWithItsNeighbours) {
    REQUIRE_GPU();
    Model model;
    model.input_dims = {24};
    model.output_dims = {8};
    model.learning_rate = 1.0e-3f;  // (At 0.1 it diverges: 512 features sum into a gradient.)
    model.layers = [](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
        const auto fc = [&](Thor::Tensor in, uint64_t width, bool activated) {
            Thor::FullyConnected::Builder builder;
            builder.network(network).featureInput(in).numOutputFeatures(width).hasBias(true);
            Thor::FullyConnected layer = activated ? builder.activation(Thor::Tanh::Builder().build()).build() : builder.noActivation().build();
            trainable.push_back(layer.getId());
            return layer.getFeatureOutput().value();
        };
        const auto dropout = [&](Thor::Tensor in) { return Thor::DropOut::Builder().network(network).featureInput(in).dropProportion(0.25f).build().getFeatureOutput().value(); };
        const Thor::Tensor skip = fc(x, 512, false);
        const Thor::Tensor sum = add(network, dropout(fc(skip, 512, true)), skip);
        return fc(dropout(tanhOf(network, sum)), 8, false);
    };
    // The most kernels in one with a `label`; 0: there is none. Each such group is one kernel: one launch in place of
    // several of small tensors is faster by far.
    const auto mostWith = [](const Placed& placed, Pass pass, const std::string& label) {
        size_t most = 0;
        for (const NetworkKernelFusion::Group& group : groupsOf(placed, pass)) {
            if (std::find(group.kernels.begin(), group.kernels.end(), label) == group.kernels.end()) continue;
            EXPECT_TRUE(group.fused);
            most = std::max(most, group.kernels.size());
        }
        return most;
    };
    for (const Impl::DataType dtype : {Impl::DataType::FP32, Impl::DataType::BF16}) {
        SCOPED_TRACE(dtype == Impl::DataType::FP32 ? "FP32" : "BF16");
        const double allowed = dtype == Impl::DataType::FP32 ? 1e-4 : 2e-2;
        {
            const Placed fused = place(model, true, true, dtype), apart = place(model, false, true, dtype);
            EXPECT_GE(mostInOneKernel(fused, Pass::Evaluation), 3u);  // the first activation, the sum and the second
            expectSame(run(model, fused, dtype, 1, false), run(model, apart, dtype, 1, false), allowed);
        }
        const Placed fused = place(model, true, false, dtype), apart = place(model, false, false, dtype);
        EXPECT_EQ(mostWith(fused, Pass::Training, "dropout"), 5u);  // activation, dropout, sum, activation, dropout
        EXPECT_EQ(mostWith(fused, Pass::Training, "copy"), 0u);
        EXPECT_EQ(mostWith(fused, Pass::Evaluation, "copy"), 5u);
        EXPECT_EQ(mostWith(fused, Pass::Evaluation, "dropout"), 0u);
        EXPECT_GE(mostWith(fused, Pass::Backward, "dropout"), 2u);  // with the activation's gradient
        const std::vector<std::vector<float>> before = parametersOf(fused);
        expectTrainsTheSame(model, fused, apart, dtype);
        expectSame(run(model, fused, dtype, 7, false), run(model, apart, dtype, 7, false), allowed);
        for (const bool enabled : {false, true}) {
            SCOPED_TRACE(enabled ? "dropout on again" : "dropout off");
            for (const Placed* placed : {&fused, &apart}) placed->network->setTrainingDropoutEnabled(enabled);
            expectSame(run(model, fused, dtype, 8, true), run(model, apart, dtype, 8, true), allowed);
            EXPECT_EQ(mostWith(fused, Pass::Training, enabled ? "dropout" : "copy"), 5u);
            EXPECT_EQ(mostWith(fused, Pass::Training, enabled ? "copy" : "dropout"), 0u);
            EXPECT_GE(mostWith(fused, Pass::Backward, enabled ? "dropout" : "copy"), 2u);
        }
        if (dtype == Impl::DataType::FP32) expectTrainedAlike(parametersOf(fused), parametersOf(apart), before);
        // What was dropped was dropped: the outputs of training batches and of validation differ.
        EXPECT_GT(differenceOf(run(model, fused, dtype, 9, true).at("y"), run(model, fused, dtype, 9, false).at("y")), 1e-2);
    }
}

// FullyConnected's own dropout, which is in the kernel of its activation: that kernel is one with the layers after it, and its
// gradient's with those before, as a dropout layer's is. In validation, and with training dropout off, the layer has another
// expression, without one.
TEST(NetworkKernelFusion, AFullyConnectedsOwnDropoutIsFusedWithItsNeighbours) {
    REQUIRE_GPU();
    Model model;
    model.input_dims = {24};
    model.output_dims = {8};
    model.learning_rate = 1.0e-3f;
    model.layers = [](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
        const auto fc = [&](Thor::Tensor in, uint64_t width, bool drops) {
            Thor::FullyConnected::Builder builder;
            builder.network(network).featureInput(in).numOutputFeatures(width).hasBias(true);
            if (drops) builder.outputDropoutProbability(0.25f);
            Thor::FullyConnected layer = drops ? builder.activation(Thor::Tanh::Builder().build()).build() : builder.noActivation().build();
            trainable.push_back(layer.getId());
            return layer.getFeatureOutput().value();
        };
        const Thor::Tensor skip = fc(x, 512, false);
        return fc(tanhOf(network, relu(network, fc(tanhOf(network, add(network, fc(skip, 512, true), skip)), 512, true))), 8, false);
    };
    // The most kernels in one whose first or a later one drops.
    const auto mostDropping = [](const Placed& placed, Pass pass) {
        size_t most = 0;
        for (const NetworkKernelFusion::Group& group : groupsOf(placed, pass))
            if (group.fused && std::any_of(group.kernels.begin(), group.kernels.end(), [](const std::string& kernel) { return kernel.find("dropout") != std::string::npos; })) most = std::max(most, group.kernels.size());
        return most;
    };
    for (const Impl::DataType dtype : {Impl::DataType::FP32, Impl::DataType::BF16}) {
        SCOPED_TRACE(dtype == Impl::DataType::FP32 ? "FP32" : "BF16");
        const double allowed = dtype == Impl::DataType::FP32 ? 1e-4 : 2e-2;
        const Placed fused = place(model, true, false, dtype), apart = place(model, false, false, dtype);
        EXPECT_EQ(mostDropping(fused, Pass::Training), 3u);
        // The gradient that arrives at the second is its own: the dropout's is written over it. The first's is the skip's too.
        EXPECT_EQ(mostDropping(fused, Pass::Backward), 3u);
        EXPECT_EQ(mostDropping(fused, Pass::Evaluation), 0u);
        EXPECT_EQ(mostInOneKernel(fused, Pass::Evaluation), 3u);
        const std::vector<std::vector<float>> before = parametersOf(fused);
        expectTrainsTheSame(model, fused, apart, dtype);
        expectSame(run(model, fused, dtype, 7, false), run(model, apart, dtype, 7, false), allowed);
        for (const bool enabled : {false, true}) {
            SCOPED_TRACE(enabled ? "dropout on again" : "dropout off");
            for (const Placed* placed : {&fused, &apart}) placed->network->setTrainingDropoutEnabled(enabled);
            expectSame(run(model, fused, dtype, 8, true), run(model, apart, dtype, 8, true), allowed);
            EXPECT_EQ(mostDropping(fused, Pass::Training), enabled ? 3u : 0u);
            EXPECT_EQ(mostDropping(fused, Pass::Backward), enabled ? 3u : 0u);
            if (!enabled) EXPECT_EQ(mostInOneKernel(fused, Pass::Backward), 3u);  // the layer's activation alone, in the same place
        }
        if (dtype == Impl::DataType::FP32) expectTrainedAlike(parametersOf(fused), parametersOf(apart), before);
        EXPECT_GT(differenceOf(run(model, fused, dtype, 9, true).at("y"), run(model, fused, dtype, 9, false).at("y")), 1e-2);
    }
}

// The dropout on an attention's output, alone and with the residual it adds: its gradient's kernel joins the kernels before it
// in the backward, as another layer's own dropout does.
TEST(NetworkKernelFusion, AnAttentionsOutputDropoutIsFusedInTheBackward) {
    REQUIRE_GPU();
    for (const bool residual : {false, true}) {
        SCOPED_TRACE(residual ? "with a residual" : "without a residual");
        Model model;
        model.input_dims = {24};
        model.output_dims = {8};
        model.learning_rate = 1.0e-3f;
        model.layers = [residual](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
            const auto fc = [&](Thor::Tensor in, uint64_t width) {
                Thor::FullyConnected layer = Thor::FullyConnected::Builder().network(network).featureInput(in).numOutputFeatures(width).hasBias(true).noActivation().build();
                trainable.push_back(layer.getId());
                return layer.getFeatureOutput().value();
            };
            const auto attention = [&](Thor::Tensor in) {
                Thor::Attention::Builder builder;
                builder.network(network).queryInput(in).keyInput(in).valueInput(in).numHeads(4).hasBias(true).outputDropoutProbability(0.25f);
                if (residual) builder.residualInput(in);
                Thor::Attention layer = builder.build();
                trainable.push_back(layer.getId());
                return layer.getFeatureOutput().value();
            };
            const Thor::Tensor rows = Thor::Reshape::Builder().network(network).featureInput(fc(x, 8 * 64)).newDimensions({8, 64}).build().getFeatureOutput().value();
            const Thor::Tensor y = relu(network, attention(tanhOf(network, attention(tanhOf(network, rows)))));
            return fc(Thor::Reshape::Builder().network(network).featureInput(y).newDimensions({8 * 64}).build().getFeatureOutput().value(), 8);
        };
        const auto droppingGroups = [](const Placed& placed) {
            size_t groups = 0;
            for (const NetworkKernelFusion::Group& group : groupsOf(placed, Pass::Backward))
                if (group.fused && std::any_of(group.kernels.begin(), group.kernels.end(), [](const std::string& kernel) { return kernel.find("dropout") != std::string::npos; })) ++groups;
            return groups;
        };
        const Impl::DataType dtype = Impl::DataType::BF16;  // attention trains in BF16 and FP16
        const Placed fused = place(model, true, false, dtype), apart = place(model, false, false, dtype);
        EXPECT_EQ(droppingGroups(fused), 2u);
        expectTrainsTheSame(model, fused, apart, dtype);
        for (const bool enabled : {false, true}) {
            SCOPED_TRACE(enabled ? "dropout on again" : "dropout off");
            for (const Placed* placed : {&fused, &apart}) placed->network->setTrainingDropoutEnabled(enabled);
            expectSame(run(model, fused, dtype, 8, true), run(model, apart, dtype, 8, true), 2e-2);
            EXPECT_EQ(droppingGroups(fused), enabled ? 2u : 0u);
        }
    }
}

// A tensor split, along the channels or the rows: what makes it writes the parts in its place, and in the backward what reads
// its gradient reads the parts' gradients. A split whose parts share sectors of memory is left to its own launch.
TEST(NetworkKernelFusion, ASplitIsFusedWithWhatMakesItsInput) {
    REQUIRE_GPU();
    for (const auto& [axis, sizes] : std::vector<std::pair<uint32_t, std::vector<uint64_t>>>{{2, {32, 64}}, {2, {16, 32, 48}}, {0, {2, 6}}, {2, {33, 63}}}) {
        const bool in_sectors = sizes.front() != 33;
        SCOPED_TRACE("axis " + std::to_string(axis) + ", " + std::to_string(sizes.size()) + " parts, the first of " + std::to_string(sizes.front()));
        Model model;
        model.input_dims = {8};
        model.output_dims = {8, 8, 96};
        model.learning_rate = 1.0e-2f;
        model.layers = [axis = axis, sizes = sizes](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
            Thor::FullyConnected fc = Thor::FullyConnected::Builder().network(network).featureInput(x).numOutputFeatures(8 * 8 * 96).hasBias(true).noActivation().build();
            trainable.push_back(fc.getId());
            const Thor::Tensor maps = Thor::Reshape::Builder().network(network).featureInput(fc.getFeatureOutput().value()).newDimensions({8, 8, 96}).build().getFeatureOutput().value();
            const std::vector<Thor::Tensor> parts = Thor::Split::Builder().network(network).featureInput(tanhOf(network, maps)).axis(axis).sizes(sizes).build().getFeatureOutputs();
            Thor::Concatenate::Builder joined;
            joined.network(network).concatenationAxis(axis);
            for (size_t p = 0; p < parts.size(); ++p) joined.featureInput(p == 0 ? relu(network, parts[p]) : tanhOf(network, parts[p]));
            return tanhOf(network, joined.build().getFeatureOutput().value());
        };
        for (const Impl::DataType dtype : {Impl::DataType::FP32, Impl::DataType::BF16}) {
            SCOPED_TRACE(dtype == Impl::DataType::FP32 ? "FP32" : "BF16");
            const auto withSplit = [&](const Placed& placed, Pass pass) {
                size_t groups = 0;
                for (const NetworkKernelFusion::Group& group : groupsOf(placed, pass))
                    if ((pass == Pass::Backward ? group.kernels.front() : group.kernels.back()) == (pass == Pass::Backward ? "join_parts" : "split_parts")) {
                        EXPECT_TRUE(group.fused);
                        EXPECT_EQ(group.kernels.size(), 2u);
                        ++groups;
                    }
                return groups;
            };
            const size_t expected = in_sectors ? 1 : 0;
            {
                const Placed fused = place(model, true, true, dtype), apart = place(model, false, true, dtype);
                EXPECT_EQ(withSplit(fused, Pass::Evaluation), expected);
                expectSame(run(model, fused, dtype, 1, false), run(model, apart, dtype, 1, false), dtype == Impl::DataType::FP32 ? 1e-5 : 2e-2);
            }
            const Placed fused = place(model, true, false, dtype), apart = place(model, false, false, dtype);
            for (const Pass pass : {Pass::Training, Pass::Evaluation, Pass::Backward}) EXPECT_EQ(withSplit(fused, pass), expected) << "pass " << static_cast<int>(pass);
            const std::vector<std::vector<float>> before = parametersOf(fused);
            expectTrainsTheSame(model, fused, apart, dtype);
            if (axis != 0) {
                for (const Placed* placed : {&fused, &apart}) (void)run(model, *placed, dtype, 7, true, kBatch - 1);
                if (dtype == Impl::DataType::FP32) expectTrainsTheSame(model, fused, apart, dtype);
            }
            if (dtype == Impl::DataType::FP32) expectTrainedAlike(parametersOf(fused), parametersOf(apart), before);
        }
    }
}

// Freezing a parameter makes its layer compile again before the next forward: other tensors are kept for the backward.
TEST(NetworkKernelFusion, IsFusedAgainWhereALayerCompilesAgain) {
    REQUIRE_GPU();
    const Impl::DataType fp32 = Impl::DataType::FP32;
    const Model model = pointwiseModel();
    const Placed fused = place(model, true, false, fp32), apart = place(model, false, false, fp32);
    const std::vector<std::vector<float>> before = parametersOf(fused);
    const size_t kernels = mostInOneKernel(fused, Pass::Training);
    EXPECT_GE(kernels, 3u);
    for (uint64_t batch = 0; batch < 4; ++batch) {
        if (batch == 2) {
            for (const Placed* placed : {&fused, &apart}) {
                const auto layer = std::dynamic_pointer_cast<Impl::Parameterizable>(placed->network->getStampedNetwork(0).getPhysicalLayerFromApiLayer(placed->trainable.front()));
                layer->getParameter(layer->listParameters().front())->setTrainingEnabled(false);
            }
        }
        expectSame(run(model, fused, fp32, batch, true), run(model, apart, fp32, batch, true), 1e-4);
        EXPECT_EQ(mostInOneKernel(fused, Pass::Training), kernels);
    }
    expectTrainedAlike(parametersOf(fused), parametersOf(apart), before);
}

// What a group reads is as far back as the layers before it put it: the network's input has just been loaded, a block's
// skip was last read by its first convolution, and a filter is last used in the batch before.
TEST(NetworkKernelFusion, OperandsAreWhereTheNetworkHasThem) {
    REQUIRE_GPU();
    const Placed placed = place(convolutionModel(), true, true, Impl::DataType::FP32);
    const uint64_t tensor = kBatch * 12 * 12 * 8 * sizeof(float);
    const std::vector<NetworkKernelFusion::Group> groups = groupsOf(placed, Pass::Evaluation);
    ASSERT_EQ(groups.size(), 4u);  // of a block [conv relu] and [conv add relu]
    for (size_t g = 0; g < groups.size(); ++g) {
        SCOPED_TRACE("group " + std::to_string(g));
        std::vector<uint64_t> back;
        for (const NetworkKernelFusion::Operand& operand : groups[g].operands) {
            if (operand.bytes != tensor) {
                EXPECT_FALSE(operand.since.has_value());  // the filter and the bias
                continue;
            }
            ASSERT_TRUE(operand.since.has_value());
            back.push_back(*operand.since);
        }
        EXPECT_EQ(back.size(), g % 2 == 0 ? 1u : 2u);
        // The first block's input has just been loaded, and it is timed as the second's.
        if (g == 2) {
            EXPECT_EQ(back.front(), *groups[0].operands.front().since);
        }
        for (const uint64_t bytes : back) EXPECT_LE(bytes, 2 * tensor);
    }
}

// A group with a convolution of Thor's is timed, once for equal groups and once in the process.
TEST(NetworkKernelFusion, EqualGroupsAreTimedOnce) {
    REQUIRE_GPU();
    const Model model = convolutionModel();
    Impl::clearStitchedKernelContestsForTests();
    const uint64_t before = Impl::stitchedKernelContestsTimed();
    const Placed first = place(model, true, true, Impl::DataType::FP32);
    size_t timed = 0, cached = 0;
    for (const auto& group : groupsOf(first, Pass::Evaluation))
        for (const Impl::StitchedKernels::Unit& unit : group.units) {
            timed += !unit.timed.empty() && !unit.cached ? 1 : 0;
            cached += unit.cached ? 1 : 0;
        }
    if (timed == 0) GTEST_SKIP() << "the convolutions of this network run on cuDNN on this GPU";
    EXPECT_EQ(timed, cached);  // the second block's are the first's
    EXPECT_EQ(Impl::stitchedKernelContestsTimed() - before, timed);
    const Placed second = place(model, true, true, Impl::DataType::FP32);
    EXPECT_EQ(Impl::stitchedKernelContestsTimed() - before, timed);
    expectSame(run(model, second, Impl::DataType::FP32, 3, false), run(model, first, Impl::DataType::FP32, 3, false), 1e-6);
}

// A loss's kernel makes the sum its shaper reports, and its gradient: full batches so, partial ones by the two kernels, in turn.
TEST(NetworkKernelFusion, ALossIsSummedAsItIsMade) {
    REQUIRE_GPU();
    // 64 predictions an example: sums within a block or two; 16384: a batch's in partials that a second kernel adds up.
    for (const uint64_t features : {uint64_t{64}, uint64_t{16384}}) {
        const Model model = {{24}, {features}, {}};
        for (const Impl::DataType dtype : {Impl::DataType::FP32, Impl::DataType::BF16})
            for (const Report report : {Report::Batch, Report::PerExample})
                for (const LossOf kind : {LossOf::Mse, LossOf::Huber, LossOf::Bce, LossOf::SeveralInputs})
                    for (const bool activated : {false, true}) {
                        SCOPED_TRACE(std::to_string(features) + (dtype == Impl::DataType::FP32 ? " FP32" : " BF16") + (report == Report::Batch ? ", batch" : ", per example") + ", loss " +
                                     std::to_string(static_cast<int>(kind)) + (activated ? ", activated" : ""));
                        const Placed fused = placeLoss(model, kind, report, activated, true, dtype), apart = placeLoss(model, kind, report, activated, false, dtype);
                        EXPECT_TRUE(lossMakesItsSum(fused));
                        EXPECT_FALSE(lossMakesItsSum(apart));
                        const std::vector<std::vector<float>> before = parametersOf(fused);
                        const double allowed = dtype == Impl::DataType::FP32 ? 1e-4 : 2e-2;
                        expectSame(run(model, fused, dtype, 0, false), run(model, apart, dtype, 0, false), allowed);
                        expectSame(run(model, fused, dtype, 1, false, 1), run(model, apart, dtype, 1, false, 1), allowed);
                        expectSame(run(model, fused, dtype, 2, true), run(model, apart, dtype, 2, true), allowed);
                        expectSame(run(model, fused, dtype, 3, true, kBatch - 1), run(model, apart, dtype, 3, true, kBatch - 1), allowed);
                        if (dtype != Impl::DataType::FP32) continue;
                        expectSame(run(model, fused, dtype, 4, true), run(model, apart, dtype, 4, true), allowed);
                        expectTrainedAlike(parametersOf(fused), parametersOf(apart), before);
                    }
    }
}

// Where the raw loss is read by something else it is written, and a sum over the examples is not one of rows.
TEST(NetworkKernelFusion, ALossThatIsReadElsewhereIsSummedByItself) {
    REQUIRE_GPU();
    const Model model = {{24}, {64}, {}};
    const Impl::DataType fp32 = Impl::DataType::FP32;
    for (const Report report : {Report::BatchAndRaw, Report::PerOutput}) {
        const Placed fused = placeLoss(model, LossOf::Mse, report, false, true, fp32), apart = placeLoss(model, LossOf::Mse, report, false, false, fp32);
        EXPECT_FALSE(lossMakesItsSum(fused));
        for (uint64_t batch = 0; batch < 2; ++batch) expectSame(run(model, fused, fp32, batch, true), run(model, apart, fp32, batch, true), 1e-4);
    }
}

// A loss that reports nothing makes no raw loss, only its gradient: it trains as the same loss that reports.
TEST(NetworkKernelFusion, ALossThatReportsNothingTrainsTheSame) {
    REQUIRE_GPU();
    const Model model = {{24}, {64}, {}};
    for (const bool fuses : {true, false})
        for (const Impl::DataType dtype : {Impl::DataType::FP32, Impl::DataType::BF16})
            for (const LossOf kind : {LossOf::Mse, LossOf::Bce, LossOf::SeveralInputs})
                for (const bool activated : {false, true}) {
                    SCOPED_TRACE(std::string(fuses ? "fused" : "apart") + (dtype == Impl::DataType::FP32 ? " FP32" : " BF16") + ", loss " + std::to_string(static_cast<int>(kind)) + (activated ? ", activated" : ""));
                    const Placed silent = placeLoss(model, kind, Report::None, activated, fuses, dtype), reports = placeLoss(model, kind, Report::Batch, activated, fuses, dtype);
                    EXPECT_TRUE(rawLossReleased(silent));
                    EXPECT_FALSE(rawLossReleased(reports));
                    const std::vector<std::vector<float>> before = parametersOf(silent);
                    for (const Placed* placed : {&silent, &reports}) {
                        (void)run(model, *placed, dtype, 0, true);
                        (void)run(model, *placed, dtype, 1, false);
                        (void)run(model, *placed, dtype, 2, true, kBatch - 1);
                        (void)run(model, *placed, dtype, 3, true);
                    }
                    expectTrainedAlike(parametersOf(silent), parametersOf(reports), before);
                }
}

// Layers that hand FP8 on are fused. Where the network asks for it, each value between them is rounded to FP8 as its tensor
// would hold it, and the network computes what it computes apart. By default the values keep FP32, and the network's
// outputs move by less than a step of FP8 from what it computes apart (within the same bound of the rounded network's).
// The residual chain's backward fuses nothing (chainModel), so the backward is that of a chain without branches.
TEST(NetworkKernelFusion, Fp8LayersAreFusedAsTheyRunApart) {
    REQUIRE_GPU();
    const Model model = chainModel(), unbranched = unbranchedChainModel();
    for (const Impl::DataType dtype : {Impl::DataType::FP8_E4M3, Impl::DataType::FP8_E5M2}) {
        const double step = dtype == Impl::DataType::FP8_E4M3 ? 0.125 : 0.25;  // relative, with 3 and 2 bits of mantissa
        for (const bool rounded : {true, false}) {
            SCOPED_TRACE(std::string(dtype == Impl::DataType::FP8_E4M3 ? "E4M3" : "E5M2") + (rounded ? ", rounded" : ", promoted"));
            const double allowed = rounded ? 1e-3 : step;
            {
                const Placed fused = place(model, true, true, dtype, rounded), apart = place(model, false, true, dtype, rounded);
                EXPECT_GE(mostInOneKernel(fused, Pass::Evaluation), 8u);
                EXPECT_EQ(mostInOneKernel(apart, Pass::Evaluation), 0u);
                for (uint64_t salt = 1; salt < 4; ++salt) expectSame(run(model, fused, dtype, salt, false), run(model, apart, dtype, salt, false), allowed);
                if (!rounded) {
                    // The setting reaches the kernels: promoted, the fused network computes otherwise than rounded.
                    const Placed as_stored = place(model, true, true, dtype, true);
                    const std::map<std::string, std::vector<float>> got = run(model, fused, dtype, 1, false), want = run(model, as_stored, dtype, 1, false);
                    EXPECT_GT(differenceOf(got.at("y"), want.at("y")), 0.0);
                }
            }
            {
                const Placed fused = place(model, true, false, dtype, rounded), apart = place(model, false, false, dtype, rounded);
                EXPECT_GE(mostInOneKernel(fused, Pass::Training), 8u);
                for (uint64_t batch = 0; batch < 3; ++batch) expectSame(run(model, fused, dtype, batch, true), run(model, apart, dtype, batch, true), allowed);
            }
            const Placed fused = place(unbranched, true, false, dtype, rounded), apart = place(unbranched, false, false, dtype, rounded);
            EXPECT_GE(mostInOneKernel(fused, Pass::Backward), 4u);  // the gradients of relu, tanh, relu and tanh
            EXPECT_EQ(mostInOneKernel(apart, Pass::Backward), 0u);
            for (uint64_t batch = 0; batch < 3; ++batch) expectSame(run(unbranched, fused, dtype, batch, true), run(unbranched, apart, dtype, batch, true), allowed);
        }
    }
}

// A layer whose GEMMs are block-scaled FP8 stores its input's blocks in a stage of its plan. The stage says what it reads,
// so the plan's other stages are placed around it: every layer's bias is in one kernel with the sum after it.
TEST(NetworkKernelFusion, AnFp8BlockStoreKeepsNoNeighboursApart) {
    REQUIRE_GPU();
    int device = 0;
    cudaDeviceProp properties;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    ASSERT_EQ(cudaGetDeviceProperties(&properties, device), cudaSuccess);
    if (properties.major < 10) GTEST_SKIP() << "block-scaled FP8 needs compute capability 10";
    Model model;
    model.input_dims = {64};
    model.output_dims = {64};
    model.layers = [](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
        for (int block = 0; block < 3; ++block) {
            Thor::FullyConnected::Builder builder;
            builder.network(network).featureInput(x).numOutputFeatures(64).hasBias(true).noActivation();
            builder.fp8BlockScaling({.forward = true, .lhs_gradient = true, .rhs_gradient = true});
            Thor::FullyConnected layer = builder.build();
            trainable.push_back(layer.getId());
            x = tanhOf(network, add(network, layer.getFeatureOutput().value(), x));
        }
        return x;
    };
    const Impl::DataType dtype = Impl::DataType::BF16;
    const Placed fused = place(model, true, true, dtype), apart = place(model, false, true, dtype);
    int joined = 0;
    for (const NetworkKernelFusion::Group& group : groupsOf(fused, Pass::Evaluation))
        joined += group.fused && std::count(group.kernels.begin(), group.kernels.end(), "expression_add") == 2;
    EXPECT_EQ(joined, 3);
    for (uint64_t batch = 0; batch < 2; ++batch) expectSame(run(model, fused, dtype, batch, false), run(model, apart, dtype, batch, false), 2e-2);
}

// A layer whose GEMMs are block-scaled FP8 and that quantizes its input itself (FP8 input copies off: THOR_FP8_INPUT_COPIES=0)
// stores the input's blocks in a stage of its plan, and that store is one kernel with the JIT kernel of the layer before it that
// makes the input (a tanh): the tanh runs at the store's load, in FP32, and its result is not written. The group is timed (the
// store is sensitive), so it may run apart; the results are the same either way, but for what FP8 rounds otherwise (below).
TEST(NetworkKernelFusion, AnFp8BlockStoreTakesTheKernelThatMakesItsInput) {
    REQUIRE_GPU();
    int device = 0;
    cudaDeviceProp properties;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    ASSERT_EQ(cudaGetDeviceProperties(&properties, device), cudaSuccess);
    if (properties.major < 10) GTEST_SKIP() << "block-scaled FP8 needs compute capability 10";
    Model model;
    model.input_dims = {64};
    model.output_dims = {64};
    model.layers = [](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
        for (int block = 0; block < 2; ++block) {
            Thor::FullyConnected::Builder builder;
            builder.network(network).featureInput(tanhOf(network, x)).numOutputFeatures(64).hasBias(true).noActivation();
            builder.fp8BlockScaling({.forward = true, .lhs_gradient = true, .rhs_gradient = true});
            Thor::FullyConnected layer = builder.build();
            trainable.push_back(layer.getId());
            x = layer.getFeatureOutput().value();
        }
        return x;
    };
    const Impl::DataType dtype = Impl::DataType::BF16;
    setenv("THOR_FP8_INPUT_COPIES", "0", 1);
    const Placed fused = place(model, true, true, dtype), apart = place(model, false, true, dtype);
    const Placed fused_training = place(model, true, false, dtype), apart_training = place(model, false, false, dtype);
    unsetenv("THOR_FP8_INPUT_COPIES");
    size_t joined = 0;
    for (const NetworkKernelFusion::Group& group : groupsOf(fused, Pass::Evaluation)) {
        if (group.kernels.empty() || group.kernels.back() != "fp8_block_store") continue;
        EXPECT_GE(group.kernels.size(), 2u);
        EXPECT_NE(std::find(group.kernels.begin(), group.kernels.end(), "expression_tanh"), group.kernels.end());
        ++joined;
    }
    EXPECT_EQ(joined, 2u);  // each layer's store, with the tanh before it
    // Fused, the store quantizes the tanh as computed, in FP32; apart, as rounded to BF16. Where that rounding moves a value
    // across an E4M3 rounding boundary its FP8 value moves by a step (1/8 of it), so the outputs differ by a few percent
    // (2.8 to 2.9 % measured, zip 2584), against the 1/8 a value may move. An error in the fused kernel is far larger.
    constexpr double kFp8Steps = 0.0625;
    for (uint64_t batch = 0; batch < 2; ++batch) {
        SCOPED_TRACE("batch " + std::to_string(batch));
        expectSame(run(model, fused, dtype, batch, false), run(model, apart, dtype, batch, false), kFp8Steps);
        expectSame(run(model, fused_training, dtype, batch, true), run(model, apart_training, dtype, batch, true), kFp8Steps);
    }
}

// A normalization's sums are in one kernel with what makes the rows they sum: the forward's statistics with a convolution's bias,
// the backward's sums with the activation's gradient. The rows are stored, for the applies read them. (The sums are timed, so a
// group may run apart: the results are the same either way.) A partial batch, which a batch normalization does not sum, runs
// the kernel for its rows. All of it as on a device whose cache does not hold the rows: from there the sums would read them.
TEST(NetworkKernelFusion, ANormsSumsAreFusedWithWhatMakesItsRows) {
    REQUIRE_GPU();
    // cuDNN's convolutions, not a contest's winner: a network's first layer may run the direct kernels, whose stage has the bias's sum.
    const Impl::ScopedConvNdLayerKernelsForTests layerKernels(Impl::ConvNdLayerKernels::CUDNN);
    struct Kind {
        Norm norm;
        std::string name;
    };
    const Impl::ScopedCacheForFusion none(0);
    for (const Kind& kind : {Kind{Norm::Batch, "batch_norm"}, Kind{Norm::Instance, "instance_norm"}, Kind{Norm::Group, "group_norm"}}) {
        SCOPED_TRACE(kind.name);
        Model model;
        model.learning_rate = 3.0e-6f;
        model.input_dims = {32, 32, 6};
        model.output_dims = {32, 32, 4};
        model.layers = [&kind](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
            const auto conv = [&](Thor::Tensor in, uint32_t channels) {
                Thor::Convolution2d layer = Thor::Convolution2d::Builder().network(network).featureInput(in).numOutputChannels(channels).filterHeight(1).filterWidth(1)
                                                .verticalStride(1).horizontalStride(1).samePadding().hasBias(true).noActivation().build();
                trainable.push_back(layer.getId());
                return layer.getFeatureOutput().value();
            };
            return conv(tanhOf(network, normalizedBy(kind.norm, network, conv(x, 64), trainable)), 4);
        };
        for (const Impl::DataType dtype : {Impl::DataType::FP32, Impl::DataType::BF16}) {
            SCOPED_TRACE(dtype == Impl::DataType::FP32 ? "FP32" : "BF16");
            const auto endsWith = [&](const Placed& placed, Pass pass, const std::string& kernel) {
                const std::vector<NetworkKernelFusion::Group> groups = groupsOf(placed, pass);
                return std::any_of(groups.begin(), groups.end(), [&](const NetworkKernelFusion::Group& group) { return group.kernels.back() == kernel && group.unwritten_bytes == 0; });
            };
            {
                const Placed fused = place(model, true, true, dtype), apart = place(model, false, true, dtype);
                // (Inference of a batch normalization is on its running statistics.)
                EXPECT_EQ(endsWith(fused, Pass::Evaluation, kind.name + "_statistics"), kind.norm != Norm::Batch);
                for (uint64_t salt = 1; salt < 3; ++salt) expectSame(run(model, fused, dtype, salt, false), run(model, apart, dtype, salt, false), dtype == Impl::DataType::FP32 ? 1e-4 : 2e-2);
            }
            const Placed fused = place(model, true, false, dtype), apart = place(model, false, false, dtype);
            EXPECT_TRUE(endsWith(fused, Pass::Training, kind.name + "_statistics"));
            EXPECT_TRUE(endsWith(fused, Pass::Backward, kind.name + "_backward_sums"));
            const std::vector<std::vector<float>> before = parametersOf(fused);
            expectTrainsTheSame(model, fused, apart, dtype);
            if (dtype != Impl::DataType::FP32) continue;
            expectTrainedAlike(parametersOf(fused), parametersOf(apart), before);
            expectSame(run(model, fused, dtype, 9, true, kBatch - 1), run(model, apart, dtype, 9, true, kBatch - 1), 1e-3);
            expectSame(run(model, fused, dtype, 10, true), run(model, apart, dtype, 10, true), 1e-3);
        }
    }
}

// How many groups of a pass end in the kernel: each of two kernels, and storing all they make.
size_t groupsEndingWith(const Placed& placed, Pass pass, const std::string& kernel) {
    size_t found = 0;
    for (const NetworkKernelFusion::Group& group : groupsOf(placed, pass)) {
        if (group.kernels.back() != kernel) continue;
        ++found;
        EXPECT_EQ(group.kernels.size(), 2u);
        EXPECT_EQ(group.unwritten_bytes, 0u);
    }
    return found;
}

// The gradient of a bias is a sum over every axis but the channels. Where it is large it is added up in the kernel that makes
// the gradient it sums: as partials, a row of them for some rows, which the reducer's own kernels then add up. That gradient is
// stored, for the convolution's own kernels read it: so the sum joins only where the cache does not hold it. The activation may
// be a layer of its own, or the convolution's: then the gradient is a temporary of the plan that the three kernels are of.
TEST(NetworkKernelFusion, ABiasGradientIsSummedAsWhatItSumsIsMade) {
    REQUIRE_GPU();
    // cuDNN's convolutions, not a contest's winner: a network's first layer may run the direct kernels, whose stage has the bias's sum.
    const Impl::ScopedConvNdLayerKernelsForTests layerKernels(Impl::ConvNdLayerKernels::CUDNN);
    for (const bool activation_in_layer : {false, true}) {
        SCOPED_TRACE(activation_in_layer ? "the convolution's activation" : "a layer's activation");
        Model model;
        model.input_dims = {64, 64, 8};
        model.output_dims = {64, 64, 4};
        model.learning_rate = 1.0e-5f;
        model.layers = [activation_in_layer](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
            const auto conv = [&](Thor::Tensor in, uint32_t channels, bool bias) {
                Thor::Convolution2d::Builder builder;
                builder.network(network).featureInput(in).numOutputChannels(channels).filterHeight(1).filterWidth(1).verticalStride(1).horizontalStride(1).samePadding().hasBias(bias);
                if (bias && activation_in_layer) {
                    builder.activation(Thor::Tanh::Builder().build());
                } else {
                    builder.noActivation();
                }
                Thor::Convolution2d layer = builder.build();
                trainable.push_back(layer.getId());
                return layer.getFeatureOutput().value();
            };
            const Thor::Tensor hidden = conv(x, 512, true);
            return conv(activation_in_layer ? hidden : tanhOf(network, hidden), 4, false);
        };
        for (const Impl::DataType dtype : {Impl::DataType::FP32, Impl::DataType::BF16}) {
            SCOPED_TRACE(dtype == Impl::DataType::FP32 ? "FP32" : "BF16");
            const uint64_t summed_bytes = kBatch * 64ull * 64 * 512 * (dtype == Impl::DataType::FP32 ? 4 : 2);
            {
                const Impl::ScopedCacheForFusion holds_it(summed_bytes);
                EXPECT_EQ(groupsEndingWith(place(model, true, false, dtype), Pass::Backward, "sum_rows"), 0u);
            }
            const Impl::ScopedCacheForFusion holds_less(summed_bytes - 1);
            const Placed fused = place(model, true, false, dtype), apart = place(model, false, false, dtype);
            EXPECT_EQ(groupsEndingWith(fused, Pass::Backward, "sum_rows"), 1u);
            const std::vector<std::vector<float>> before = parametersOf(fused);
            expectTrainsTheSame(model, fused, apart, dtype);
            if (dtype == Impl::DataType::FP32) expectTrainedAlike(parametersOf(fused), parametersOf(apart), before);
        }
    }
}

// conv -> a batch normalization -> + the skip -> relu, the end of a ResNet's block. The addition hands the ReLU's gradient on as
// it is and launches nothing: the normalization's sums, its apply and the fanout's sum read it, and the first are in its kernel.
TEST(NetworkKernelFusion, ANormsSumsAreFusedAcrossAResidualAddition) {
    REQUIRE_GPU();
    // cuDNN's convolutions, not a contest's winner: a network's first layer may run the direct kernels, whose stage has the bias's sum.
    const Impl::ScopedConvNdLayerKernelsForTests layerKernels(Impl::ConvNdLayerKernels::CUDNN);
    const Impl::ScopedCacheForFusion none(0);
    Model model;
    model.input_dims = {32, 32, 6};
    model.output_dims = {32, 32, 4};
    model.learning_rate = 3.0e-6f;
    model.layers = [](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
        const auto conv = [&](Thor::Tensor in, uint32_t channels) {
            Thor::Convolution2d layer = Thor::Convolution2d::Builder().network(network).featureInput(in).numOutputChannels(channels).filterHeight(1).filterWidth(1)
                                            .verticalStride(1).horizontalStride(1).samePadding().hasBias(false).noActivation().build();
            trainable.push_back(layer.getId());
            return layer.getFeatureOutput().value();
        };
        const Thor::Tensor skip = tanhOf(network, conv(x, 64));
        return conv(relu(network, add(network, normalizedBy(Norm::Batch, network, conv(skip, 64), trainable), skip)), 4);
    };
    for (const Impl::DataType dtype : {Impl::DataType::FP32, Impl::DataType::BF16}) {
        SCOPED_TRACE(dtype == Impl::DataType::FP32 ? "FP32" : "BF16");
        const Placed fused = place(model, true, false, dtype), apart = place(model, false, false, dtype);
        EXPECT_EQ(groupsEndingWith(fused, Pass::Backward, "batch_norm_backward_sums"), 1u);
        const std::vector<std::vector<float>> before = parametersOf(fused);
        expectTrainsTheSame(model, fused, apart, dtype);
        if (dtype == Impl::DataType::FP32) expectTrainedAlike(parametersOf(fused), parametersOf(apart), before);
    }
}

// The census of a network: a tensor that two layers read, both in the kernel that makes it, one that a single layer reads
// there, and one that goes to a matmul.
TEST(NetworkKernelFusion, TheCensusSaysWhatKeepsKernelsApart) {
    REQUIRE_GPU();
    using Census = Impl::KernelFusionCensus;
    Model model;
    model.input_dims = {32};
    model.output_dims = {8};
    model.layers = [](Thor::Network& network, Thor::Tensor x, std::vector<uint64_t>& trainable) {
        const Thor::Tensor twice = tanhOf(network, x);
        const Thor::Tensor sum = add(network, relu(network, twice), twice);
        Thor::FullyConnected layer = Thor::FullyConnected::Builder().network(network).featureInput(sum).numOutputFeatures(8).hasBias(false).noActivation().build();
        trainable.push_back(layer.getId());
        return layer.getFeatureOutput().value();
    };
    EXPECT_EQ(place(model, true, true, Impl::DataType::FP32).fusion()->census(), nullptr);
    const Impl::ScopedKernelFusionCensus kept;
    for (const bool inference : {true, false}) {
        SCOPED_TRACE(inference ? "inference" : "training");
        const Placed placed = place(model, true, inference, Impl::DataType::FP32);
        const Census* const census = placed.fusion()->census();
        ASSERT_NE(census, nullptr);
        EXPECT_EQ(census->passes().size(), inference ? 1u : 3u);
        const Census::Pass& pass = census->passes().front();
        const auto from = [&](const std::string& layer) {
            std::vector<Census::Passage> found;
            for (const Census::Passage& passage : pass.passages)
                if (passage.written_by.find("<" + layer) != std::string::npos) found.push_back(passage);
            return found;
        };
        const std::vector<Census::Passage> twice = from("Tanh"), once = from("Relu"), sum = from("Add");
        ASSERT_TRUE(twice.size() == 1 && once.size() == 1 && sum.size() == 1);
        EXPECT_EQ(twice.front().readers, 2u);
        EXPECT_EQ(twice.front().verdict.reach, Census::Reach::Fused);
        EXPECT_EQ(once.front().readers, 1u);
        EXPECT_EQ(once.front().verdict.reach, Census::Reach::Fused);
        EXPECT_GE(sum.front().verdict.reach, Census::Reach::NotOffered);  // cuBLASLt's or, so small, Thor's batched dot
        EXPECT_FALSE(sum.front().verdict.why.empty());
        EXPECT_EQ(sum.front().kept, !inference);  // the weights' gradient reads it
        EXPECT_LT(pass.moves(), pass.bytes);
    }
}

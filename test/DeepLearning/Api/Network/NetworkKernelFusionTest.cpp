// Kernels fused across the layers of a placed network (NetworkKernelFusion, Network::setKernelFusionEnabled): the setting,
// what is fused, and that a network placed with fusing computes and trains as one placed without.

#include "DeepLearning/Api/Initializers/UniformRandom.h"
#include "DeepLearning/Api/Layers/Activations/Elu.h"
#include "DeepLearning/Api/Layers/Activations/HardTanh.h"
#include "DeepLearning/Api/Layers/Activations/Relu.h"
#include "DeepLearning/Api/Layers/Activations/Relu6.h"
#include "DeepLearning/Api/Layers/Activations/Swiglu.h"
#include "DeepLearning/Api/Layers/Activations/Tanh.h"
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
#include "DeepLearning/Api/Layers/Utility/GroupNorm.h"
#include "DeepLearning/Api/Layers/Utility/InstanceNorm.h"
#include "DeepLearning/Api/Layers/Utility/LayerNorm.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/RMSNorm.h"
#include "DeepLearning/Api/Layers/Utility/Reshape.h"
#include "DeepLearning/Api/Layers/Utility/TypeConverter.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Network/StampedNetwork.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Layers/Loss/LossShaper.h"
#include "DeepLearning/Implementation/Layers/MemoryTimeline.h"
#include "DeepLearning/Implementation/Layers/NetworkKernelFusion.h"
#include "DeepLearning/Implementation/Parameter/Parameterizable.h"
#include "Utilities/Common/Event.h"
#include "Utilities/ComputeTopology/MachineEvaluator.h"
#include "Utilities/Expression/DirectConvNdStage.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/StitchedKernels.h"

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
};

struct Placed {
    std::shared_ptr<Thor::PlacedNetwork> network;
    std::vector<uint64_t> trainable;  // API ids of the layers with parameters
    bool inference = false;

    [[nodiscard]] const NetworkKernelFusion* fusion() const { return network->getStampedNetwork(0).getKernelFusion(); }
};

Placed place(const Model& model, bool fused, bool inference, Impl::DataType dtype) {
    Placed placed;
    placed.inference = inference;
    Thor::Network network("kernel_fusion");
    network.setSeed(17);
    network.setKernelFusionEnabled(fused);
    Thor::NetworkInput x = Thor::NetworkInput::Builder().network(network).name("x").dimensions(model.input_dims).dataType(dtype).build();
    const Thor::Tensor y = model.layers(network, x.getFeatureOutput().value(), placed.trainable);
    Thor::NetworkOutput::Builder().network(network).name("y").inputTensor(y).dataType(Impl::DataType::FP32).build();
    if (!inference) {
        Thor::NetworkInput labels = Thor::NetworkInput::Builder().network(network).name("labels").dimensions(model.output_dims).dataType(dtype).build();
        Thor::MSE loss = Thor::MSE::Builder().network(network).predictions(y).labels(labels.getFeatureOutput().value()).build();
        Thor::NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(Impl::DataType::FP32).build();
        (void)Thor::Sgd::Builder().network(network).initialLearningRate(1.0e-1f).decay(0.0f).momentum(0.9f).build();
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

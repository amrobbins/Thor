// Network::setGradientStreamsEnabled: a training placement with gradient work on streams of its own (the default) or on
// the layers' data streams.

#include "DeepLearning/Api/Layers/Activations/Relu.h"
#include "DeepLearning/Api/Layers/Learning/FullyConnected.h"
#include "DeepLearning/Api/Layers/Loss/MeanSquaredError.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Network/StampedNetwork.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Parameter/Parameterizable.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/Stream.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace Impl = ThorImplementation;

namespace {

constexpr uint32_t kBatch = 64;
constexpr uint64_t kIn = 64;
constexpr uint64_t kHidden = 96;
constexpr uint64_t kOut = 32;

bool haveGpu() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

std::vector<float> values(uint64_t count, uint64_t salt, float scale) {
    std::vector<float> v(count);
    for (uint64_t i = 0; i < count; ++i)
        v[i] = scale * std::sin(0.37f * static_cast<float>(i) + 1.3f * static_cast<float>(salt)) *
               (0.25f + static_cast<float>((i * 5 + salt) % 7) / 4.0f);
    return v;
}

double normalizedDifference(const std::vector<float>& a, const std::vector<float>& b) {
    double difference = 0.0, magnitude = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        difference += (static_cast<double>(a[i]) - b[i]) * (static_cast<double>(a[i]) - b[i]);
        magnitude += static_cast<double>(b[i]) * b[i];
    }
    return std::sqrt(difference / std::max(magnitude, 1e-30));
}

struct Training {
    std::vector<std::vector<float>> weightsAfter;
    // Of each FullyConnected: whether its parameters are updated on one of its data streams, and whether every backward
    // plan it has runs its stages in order on one stream.
    std::vector<bool> updatesOnDataStream;
    std::vector<bool> backwardInOrder;
};

// in -> FC (bias, ReLU) -> FC (bias) -> MSE, SGD; the same parameters and batches every run.
Training train(bool gradientStreams) {
    const Impl::DataType fp32 = Impl::DataType::FP32;
    Thor::Network network(gradientStreams ? "gradient_streams_on" : "gradient_streams_off");
    network.setGradientStreamsEnabled(gradientStreams);
    Thor::NetworkInput features = Thor::NetworkInput::Builder().network(network).name("features").dimensions({kIn}).dataType(fp32).build();
    Thor::NetworkInput labels = Thor::NetworkInput::Builder().network(network).name("labels").dimensions({kOut}).dataType(fp32).build();
    Thor::FullyConnected first = Thor::FullyConnected::Builder()
                                     .network(network)
                                     .featureInput(features.getFeatureOutput().value())
                                     .numOutputFeatures(kHidden)
                                     .hasBias(true)
                                     .activation(Thor::Relu::Builder().build())
                                     .build();
    Thor::FullyConnected second = Thor::FullyConnected::Builder()
                                      .network(network)
                                      .featureInput(first.getFeatureOutput().value())
                                      .numOutputFeatures(kOut)
                                      .hasBias(true)
                                      .noActivation()
                                      .build();
    Thor::MSE loss =
        Thor::MSE::Builder().network(network).predictions(second.getFeatureOutput().value()).labels(labels.getFeatureOutput().value()).build();
    Thor::NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(fp32).build();
    (void)Thor::Sgd::Builder().network(network).initialLearningRate(1.0e-2f).decay(0.0f).momentum(0.0f).build();

    std::shared_ptr<Thor::PlacedNetwork> placed = network.place(kBatch, false, std::vector<int32_t>{0}, 1);
    Training run;
    Stream stream(0);
    uint64_t salt = 0;
    std::vector<std::shared_ptr<Impl::PhysicalParameter>> parameters;
    for (const uint64_t id : {first.getId(), second.getId()}) {
        const std::shared_ptr<Impl::Layer> physical = placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(id);
        const auto layer = std::dynamic_pointer_cast<Impl::CustomLayer>(physical);
        EXPECT_NE(layer, nullptr);
        if (layer == nullptr)
            return run;
        const auto parameterizable = std::dynamic_pointer_cast<Impl::Parameterizable>(physical);
        EXPECT_NE(parameterizable, nullptr);
        if (parameterizable == nullptr)
            return run;
        for (const std::string& name : parameterizable->listParameters()) {
            std::shared_ptr<Impl::PhysicalParameter> parameter = parameterizable->getParameter(name);
            Impl::Tensor device = parameter->getStorage().value();
            Impl::Tensor host = device.clone(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU));
            const std::vector<float> v = values(device.getTotalNumElements(), salt++, 0.12f);
            std::copy(v.begin(), v.end(), host.getMemPtr<float>());
            device.copyFromAsync(host, stream);
            parameters.push_back(parameter);
        }
        const std::optional<Stream> update = layer->getGradientUpdateStream();
        bool onData = false;
        for (const Stream& data : layer->getStreams())
            onData = onData || (update.has_value() && data.getId() == update->getId());
        run.updatesOnDataStream.push_back(onData);
        const Impl::CustomLayer::StampedPlansForDiagnostics plans = layer->stampedPlansForDiagnostics();
        run.backwardInOrder.push_back(plans.backward == nullptr || plans.backward->runsInOrder());
    }
    stream.synchronize();
    for (uint64_t batchIndex = 0; batchIndex < 3; ++batchIndex) {
        const Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
        Impl::Tensor featuresHost(cpu, Impl::TensorDescriptor(fp32, {kBatch, kIn}));
        Impl::Tensor labelsHost(cpu, Impl::TensorDescriptor(fp32, {kBatch, kOut}));
        const std::vector<float> x = values(kBatch * kIn, 100 + batchIndex, 1.0f);
        const std::vector<float> y = values(kBatch * kOut, 200 + batchIndex, 0.5f);
        std::copy(x.begin(), x.end(), featuresHost.getMemPtr<float>());
        std::copy(y.begin(), y.end(), labelsHost.getMemPtr<float>());
        const Batch inputs(std::map<std::string, Impl::Tensor>{{"features", featuresHost}, {"labels", labelsHost}});
        std::map<std::string, Impl::Tensor> outputs;
        std::map<std::string, Event> ready;
        Event done = placed->submitBatch(0, inputs, outputs, ready, /*isInferenceOnly=*/false);
        done.synchronize();
        placed->synchronize();
    }
    for (const std::shared_ptr<Impl::PhysicalParameter>& parameter : parameters) {
        Impl::Tensor device = parameter->getStorage().value();
        Impl::Tensor host = device.clone(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU));
        host.copyFromAsync(device, stream);
        stream.synchronize();
        run.weightsAfter.emplace_back(host.getMemPtr<float>(), host.getMemPtr<float>() + host.getTotalNumElements());
    }
    return run;
}

}  // namespace

// With gradient streams off, each FullyConnected updates its parameters on its data stream and its backward runs its
// stages in order; with them on (the default), its updates are on a gradient-update stream of the model's. Both train to
// the same weights.
TEST(GradientStreams, OffRunsTheGradientWorkOnTheDataStreamsAndTrainsTheSame) {
    if (!haveGpu())
        GTEST_SKIP() << "A CUDA device is required.";
    if (!gradientStreamsAllowed())
        GTEST_SKIP() << "THOR_GRADIENT_STREAMS=0 is set: both runs would be off.";
    const Training on = train(true);
    const Training off = train(false);
    ASSERT_EQ(on.weightsAfter.size(), 4u);
    ASSERT_EQ(off.weightsAfter.size(), on.weightsAfter.size());
    EXPECT_EQ(on.updatesOnDataStream, (std::vector<bool>{false, false}));
    EXPECT_EQ(off.updatesOnDataStream, (std::vector<bool>{true, true}));
    EXPECT_EQ(off.backwardInOrder, (std::vector<bool>{true, true}));
    std::printf("  backward plans in order with gradient streams on: %d, %d\n", static_cast<int>(on.backwardInOrder[0]),
                static_cast<int>(on.backwardInOrder[1]));
    double worst = 0.0;
    for (size_t i = 0; i < on.weightsAfter.size(); ++i) {
        ASSERT_EQ(on.weightsAfter[i].size(), off.weightsAfter[i].size());
        worst = std::max(worst, normalizedDifference(off.weightsAfter[i], on.weightsAfter[i]));
    }
    std::printf("  gradient streams off against on: worst parameter difference %.3g\n", worst);
    EXPECT_LE(worst, 1e-6);
}

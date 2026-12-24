#include "DeepLearning/Api/Layers/Learning/FullyConnected.h"
#include "DeepLearning/Api/Layers/Loss/MeanSquaredError.h"
#include "DeepLearning/Api/Layers/Utility/AdaptiveLayerNorm.h"
#include "DeepLearning/Api/Layers/Utility/Add.h"
#include "DeepLearning/Api/Layers/Utility/BatchNormalization.h"
#include "DeepLearning/Api/Layers/Utility/LayerNorm.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/RMSNorm.h"
#include "DeepLearning/Api/Layers/Utility/Reshape.h"
#include "DeepLearning/Api/Layers/Utility/ScaleGradient.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Network/StampedNetwork.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/MultiConnectionLayer.h"
#include "DeepLearning/Implementation/Parameter/Parameterizable.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Event.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace Impl = ThorImplementation;

namespace {

bool gpuAvailable() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

// Topology tests. Each topology is built twice: as is, where the pool shares error tensors, and as a reference with a
// ScaleGradient(1) in front of every FullyConnected input. ScaleGradient is the identity in both directions, but it is
// not a reader or writer the pool trusts, so every edge of the reference stays private. Same weights, same batches:
// the two must train to the same weights.
constexpr uint32_t kBatch = 8;
constexpr uint64_t kInFeatures = 16;
constexpr uint64_t kWidth = 32;
constexpr uint64_t kOutFeatures = 4;

struct TopologyBuilder {
    Thor::Network& network;
    bool reference;
    std::vector<uint64_t> fcIds;    // in build order: the same order in both builds
    std::vector<uint64_t> normIds;  // the norm layers, in build order
    std::vector<uint64_t> addIds;   // the Add layers, in build order

    Thor::Tensor barrier(Thor::Tensor tensor) {
        if (!reference)
            return tensor;
        return Thor::ScaleGradient::Builder().network(network).featureInput(tensor).scale(1.0f).build().getFeatureOutput().value();
    }

    // One FullyConnected (GELU unless `linear`) applied to every tensor in `inputs`; returns its outputs, in order.
    std::vector<Thor::Tensor> fc(const std::vector<Thor::Tensor>& inputs, uint64_t width, bool linear = false) {
        Thor::FullyConnected::Builder builder;
        builder.network(network).numOutputFeatures(width).hasBias(true);
        std::vector<Thor::Tensor> barriered;
        for (const Thor::Tensor& input : inputs) {
            barriered.push_back(barrier(input));
            builder.featureInput(barriered.back());
        }
        if (linear)
            builder.noActivation();
        Thor::FullyConnected layer = builder.build();
        fcIds.push_back(layer.getId());
        std::vector<Thor::Tensor> outputs;
        for (const Thor::Tensor& input : barriered)
            outputs.push_back(layer.getFeatureOutput(input));
        return outputs;
    }
    Thor::Tensor fc(Thor::Tensor input, uint64_t width = kWidth, bool linear = false) { return fc(std::vector<Thor::Tensor>{input}, width, linear)[0]; }

    Thor::Tensor add(Thor::Tensor left, Thor::Tensor right) {
        Thor::Add layer = Thor::Add::Builder().network(network).left(left).right(right).build();
        addIds.push_back(layer.getId());
        return layer.getFeatureOutput().value();
    }

    Thor::Tensor layerNorm(Thor::Tensor input) {
        Thor::LayerNorm layer = Thor::LayerNorm::Builder().network(network).featureInput(barrier(input)).normalizedShape({kWidth}).build();
        normIds.push_back(layer.getId());
        return layer.getFeatureOutput().value();
    }
    Thor::Tensor rmsNorm(Thor::Tensor input) {
        Thor::RMSNorm layer = Thor::RMSNorm::Builder().network(network).featureInput(barrier(input)).normalizedShape({kWidth}).build();
        normIds.push_back(layer.getId());
        return layer.getFeatureOutput().value();
    }
    Thor::Tensor batchNorm(Thor::Tensor input) {
        Thor::BatchNormalization layer = Thor::BatchNormalization::Builder().network(network).featureInput(barrier(input)).build();
        normIds.push_back(layer.getId());
        return layer.getFeatureOutput().value();
    }
    Thor::Tensor adaptiveLayerNorm(Thor::Tensor input, Thor::Tensor scale, Thor::Tensor bias, uint64_t width) {
        Thor::AdaptiveLayerNorm layer = Thor::AdaptiveLayerNorm::Builder()
                                            .network(network)
                                            .featureInput(barrier(input))
                                            .scaleInput(barrier(scale))
                                            .biasInput(barrier(bias))
                                            .normalizedShape({width})
                                            .build();
        normIds.push_back(layer.getId());
        return layer.getFeatureOutput().value();
    }

    Thor::Tensor reshape(Thor::Tensor input, std::vector<uint64_t> dimensions) {
        return Thor::Reshape::Builder().network(network).featureInput(input).newDimensions(dimensions).build().getFeatureOutput().value();
    }
};

using Topology = std::function<Thor::Tensor(TopologyBuilder&, Thor::Tensor features)>;

struct TopologyRun {
    std::shared_ptr<Thor::PlacedNetwork> placed;
    std::vector<uint64_t> fcIds;
    std::vector<uint64_t> normIds;
    std::vector<uint64_t> addIds;
    std::vector<std::vector<float>> weightsAfter;  // every parameter of every FullyConnected, then of every norm
};

std::vector<float> deterministicValues(uint64_t count, uint64_t salt, float scale) {
    std::vector<float> values(count);
    for (uint64_t i = 0; i < count; ++i)
        values[i] = scale * static_cast<float>(static_cast<int64_t>((i * 7 + salt * 13) % 11) - 5);
    return values;
}

void writeParameter(const std::shared_ptr<Impl::PhysicalParameter>& parameter, const std::vector<float>& values, Stream& stream) {
    ASSERT_NE(parameter, nullptr);
    ASSERT_TRUE(parameter->getStorage().has_value());
    Impl::Tensor device = parameter->getStorage().value();
    ASSERT_EQ(device.getTotalNumElements(), values.size());
    Impl::Tensor host = device.clone(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU));
    std::copy(values.begin(), values.end(), host.getMemPtr<float>());
    device.copyFromAsync(host, stream);
    stream.synchronize();
}

std::vector<float> readParameter(const std::shared_ptr<Impl::PhysicalParameter>& parameter, Stream& stream) {
    Impl::Tensor device = parameter->getStorage().value();
    Impl::Tensor host = device.clone(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU));
    host.copyFromAsync(device, stream);
    stream.synchronize();
    return std::vector<float>(host.getMemPtr<float>(), host.getMemPtr<float>() + host.getTotalNumElements());
}

std::vector<uint64_t> parameterLayerIds(const TopologyRun& run) {
    std::vector<uint64_t> ids = run.fcIds;
    ids.insert(ids.end(), run.normIds.begin(), run.normIds.end());
    return ids;
}

std::shared_ptr<Impl::Parameterizable> parameterizable(const TopologyRun& run, uint64_t apiId) {
    return std::dynamic_pointer_cast<Impl::Parameterizable>(run.placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(apiId));
}

// Builds and places `topology`, sets every FP32 parameter of its FullyConnected and norm layers from its build
// position, trains two batches, and reads the parameters back. The predictions are a linear FullyConnected over the
// topology's output, or, with `topologyIsThePredictions`, the topology's output itself ([batch, kOutFeatures]).
TopologyRun trainTopology(const std::string& name, const Topology& topology, bool reference, bool topologyIsThePredictions = false) {
    const Impl::DataType fp32 = Impl::DataType::FP32;
    TopologyRun run;
    Thor::Network network(name + (reference ? "_reference" : "_pooled"));
    Thor::NetworkInput features =
        Thor::NetworkInput::Builder().network(network).name("features").dimensions({kInFeatures}).dataType(fp32).build();
    Thor::NetworkInput labels =
        Thor::NetworkInput::Builder().network(network).name("labels").dimensions({kOutFeatures}).dataType(fp32).build();
    TopologyBuilder builder{network, reference, {}};
    const Thor::Tensor hidden = topology(builder, features.getFeatureOutput().value());
    const Thor::Tensor predictions = topologyIsThePredictions ? hidden : builder.fc(hidden, kOutFeatures, /*linear=*/true);
    Thor::MSE loss = Thor::MSE::Builder()
                         .network(network)
                         .predictions(predictions)
                         .labels(labels.getFeatureOutput().value())
                         .build();
    Thor::NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(fp32).build();
    (void)Thor::Sgd::Builder().network(network).initialLearningRate(1.0e-2f).decay(0.0f).momentum(0.9f).build();
    run.fcIds = builder.fcIds;
    run.normIds = builder.normIds;
    run.addIds = builder.addIds;

    run.placed = network.place(kBatch, false, std::vector<int32_t>{0}, 1);
    Stream stream(0);
    uint64_t salt = 0;
    for (uint64_t id : parameterLayerIds(run)) {
        std::shared_ptr<Impl::Parameterizable> layer = parameterizable(run, id);
        // AdaptiveLayerNorm takes its scale and bias as inputs, so it has no parameters; every other layer here does.
        const bool isFullyConnected = std::find(run.fcIds.begin(), run.fcIds.end(), id) != run.fcIds.end();
        if (layer == nullptr && !isFullyConnected)
            continue;
        EXPECT_NE(layer, nullptr) << "layer " << id;
        if (layer == nullptr)
            return run;
        for (const std::string& name : layer->listParameters()) {
            const std::shared_ptr<Impl::PhysicalParameter> parameter = layer->getParameter(name);
            if (!parameter->getStorage().has_value() || parameter->getStorage()->getDataType() != fp32)
                continue;
            writeParameter(parameter, deterministicValues(parameter->getStorage()->getTotalNumElements(), salt++, 0.03f), stream);
        }
    }

    for (uint64_t batchIndex = 0; batchIndex < 2; ++batchIndex) {
        Impl::Tensor featuresHost(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU),
                                  Impl::TensorDescriptor(fp32, {kBatch, kInFeatures}));
        Impl::Tensor labelsHost(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU),
                                Impl::TensorDescriptor(fp32, {kBatch, kOutFeatures}));
        const std::vector<float> x = deterministicValues(kBatch * kInFeatures, 100 + batchIndex, 0.2f);
        const std::vector<float> y = deterministicValues(kBatch * kOutFeatures, 200 + batchIndex, 0.3f);
        std::copy(x.begin(), x.end(), featuresHost.getMemPtr<float>());
        std::copy(y.begin(), y.end(), labelsHost.getMemPtr<float>());
        const Batch inputs(std::map<std::string, Impl::Tensor>{{"features", featuresHost}, {"labels", labelsHost}});
        std::map<std::string, Impl::Tensor> outputs;
        std::map<std::string, Event> ready;
        Event done = run.placed->submitBatch(0, inputs, outputs, ready, /*isInferenceOnly=*/false);
        done.synchronize();
        run.placed->synchronize();
    }

    for (uint64_t id : parameterLayerIds(run)) {
        std::shared_ptr<Impl::Parameterizable> layer = parameterizable(run, id);
        if (layer == nullptr)
            continue;
        for (const std::string& name : layer->listParameters()) {
            const std::shared_ptr<Impl::PhysicalParameter> parameter = layer->getParameter(name);
            if (parameter->getStorage().has_value() && parameter->getStorage()->getDataType() == fp32)
                run.weightsAfter.push_back(readParameter(parameter, stream));
        }
    }
    return run;
}

// A physical layer's error outputs (dX of each application or input port).
std::vector<Impl::Tensor> errorOutputsOf(const std::shared_ptr<Impl::Layer>& layer) {
    std::vector<Impl::Tensor> tensors;
    if (auto multi = std::dynamic_pointer_cast<Impl::MultiConnectionLayer>(layer)) {
        for (const std::optional<Impl::Tensor>& tensor : multi->getErrorOutputs())
            if (tensor.has_value() && tensor->isInitialized())
                tensors.push_back(tensor.value());
    }
    return tensors;
}

// The error outputs of every FullyConnected and norm of a placed topology.
std::vector<Impl::Tensor> fullyConnectedErrorOutputs(const TopologyRun& run, uint64_t stampIndex = 0) {
    std::vector<Impl::Tensor> tensors;
    for (uint64_t id : parameterLayerIds(run))
        for (const Impl::Tensor& tensor : errorOutputsOf(run.placed->getStampedNetwork(stampIndex).getPhysicalLayerFromApiLayer(id)))
            tensors.push_back(tensor);
    return tensors;
}

// Whether a norm's error output shares memory with another layer's: the pool moved what a norm writes.
bool aNormWritesAPooledBuffer(const TopologyRun& run) {
    const std::vector<Impl::Tensor> all = fullyConnectedErrorOutputs(run);
    for (uint64_t id : run.normIds)
        for (const Impl::Tensor& written : errorOutputsOf(run.placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(id)))
            for (const Impl::Tensor& other : all)
                if (other.getTensorId() != written.getTensorId() && other.sharesMemoryWith(written))
                    return true;
    return false;
}

// Whether some error tensor a norm reads (an upstream layer's error output) shares memory with another.
bool aNormReadsAPooledBuffer(const TopologyRun& run) {
    const std::vector<Impl::Tensor> all = fullyConnectedErrorOutputs(run);
    for (uint64_t id : run.normIds) {
        std::shared_ptr<Impl::Layer> norm = run.placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(id);
        std::vector<Impl::Tensor> read;
        if (auto multi = std::dynamic_pointer_cast<Impl::MultiConnectionLayer>(norm)) {
            for (const std::optional<Impl::Tensor>& tensor : multi->getErrorInputs())
                if (tensor.has_value())
                    read.push_back(tensor.value());
        } else if (norm->getErrorInput().has_value()) {
            read.push_back(norm->getErrorInput().value());
        }
        for (const Impl::Tensor& input : read)
            for (const Impl::Tensor& other : all)
                if (other.getTensorId() != input.getTensorId() && other.sharesMemoryWith(input))
                    return true;
    }
    return false;
}

size_t sharingPairs(const std::vector<Impl::Tensor>& tensors) {
    size_t pairs = 0;
    for (size_t i = 0; i < tensors.size(); ++i)
        for (size_t j = i + 1; j < tensors.size(); ++j)
            pairs += tensors[i].sharesMemoryWith(tensors[j]) && tensors[i].getTensorId() != tensors[j].getTensorId() ? 1 : 0;
    return pairs;
}

// Pooled and reference builds of `topology` train to the same weights; the pooled one shares at least
// `minimumSharedPairs` pairs of FullyConnected error outputs, the reference none.
TopologyRun expectPoolingKeepsTraining(const std::string& name, const Topology& topology, size_t minimumSharedPairs) {
    TopologyRun pooled = trainTopology(name, topology, false);
    const TopologyRun reference = trainTopology(name, topology, true);
    if (::testing::Test::HasFailure())
        return pooled;

    EXPECT_GE(sharingPairs(fullyConnectedErrorOutputs(pooled)), minimumSharedPairs) << name << ": the pool shared too little";
    EXPECT_EQ(sharingPairs(fullyConnectedErrorOutputs(reference)), 0u) << name << ": the reference must keep every edge private";

    EXPECT_EQ(pooled.weightsAfter.size(), reference.weightsAfter.size()) << name;
    for (size_t p = 0; p < pooled.weightsAfter.size() && p < reference.weightsAfter.size(); ++p) {
        EXPECT_EQ(pooled.weightsAfter[p].size(), reference.weightsAfter[p].size()) << name << " parameter " << p;
        if (pooled.weightsAfter[p].size() != reference.weightsAfter[p].size())
            continue;
        size_t mismatches = 0;
        for (size_t i = 0; i < pooled.weightsAfter[p].size() && mismatches < 8; ++i) {
            const float got = pooled.weightsAfter[p][i];
            const float want = reference.weightsAfter[p][i];
            if (!std::isfinite(got) || std::fabs(got - want) > 1.0e-5f * (1.0f + std::fabs(want))) {
                ++mismatches;
                ADD_FAILURE() << name << " parameter " << p << " element " << i << ": pooled " << got << ", reference "
                              << want;
            }
        }
    }
    return pooled;
}

}  // namespace

// A chain of same-width FullyConnected layers: in backward each layer's dX is dead once its upstream neighbour's
// backward has run, so the chain's error tensors alternate between two shared buffers.
TEST(BackwardTensorPool, ChainOfFullyConnectedLayersAlternatesBetweenTwoBuffers) {
    if (!gpuAvailable())
        GTEST_SKIP() << "Backward tensor pool test requires a GPU";

    constexpr uint32_t kHidden = 6;
    const Impl::DataType fp32 = Impl::DataType::FP32;
    Thor::Network network("backward_tensor_pool_chain");
    Thor::NetworkInput features =
        Thor::NetworkInput::Builder().network(network).name("features").dimensions({16}).dataType(fp32).build();
    Thor::NetworkInput labels =
        Thor::NetworkInput::Builder().network(network).name("labels").dimensions({4}).dataType(fp32).build();
    std::vector<uint64_t> hiddenIds;
    Thor::Tensor activations = features.getFeatureOutput().value();
    for (uint32_t layer = 0; layer < kHidden; ++layer) {
        Thor::FullyConnected fc = Thor::FullyConnected::Builder()
                                      .network(network)
                                      .featureInput(activations)
                                      .numOutputFeatures(32)
                                      .hasBias(true)
                                      .build();
        hiddenIds.push_back(fc.getId());
        activations = fc.getFeatureOutput().value();
    }
    Thor::Tensor predictions = Thor::FullyConnected::Builder()
                                   .network(network)
                                   .featureInput(activations)
                                   .numOutputFeatures(4)
                                   .hasBias(true)
                                   .noActivation()
                                   .build()
                                   .getFeatureOutput()
                                   .value();
    Thor::MSE loss = Thor::MSE::Builder()
                         .network(network)
                         .predictions(predictions)
                         .labels(labels.getFeatureOutput().value())
                         .build();
    Thor::NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(fp32).build();
    (void)Thor::Sgd::Builder().network(network).initialLearningRate(1.0e-3f).decay(0.0f).momentum(0.9f).build();

    std::shared_ptr<Thor::PlacedNetwork> placed = network.place(8, false, std::vector<int32_t>{0}, 1);
    Impl::StampedNetwork& stamped = placed->getStampedNetwork(0);

    // dX of hidden layers 1..5 (layer 0's upstream is the network input, which takes no gradient).
    std::vector<Impl::Tensor> dx;
    for (uint32_t layer = 1; layer < kHidden; ++layer) {
        auto physical = std::dynamic_pointer_cast<Impl::MultiConnectionLayer>(stamped.getPhysicalLayerFromApiLayer(hiddenIds[layer]));
        ASSERT_NE(physical, nullptr);
        const std::vector<std::optional<Impl::Tensor>> errorOutputs = physical->getErrorOutputs();
        ASSERT_FALSE(errorOutputs.empty());
        ASSERT_TRUE(errorOutputs[0].has_value());
        dx.push_back(errorOutputs[0].value());
    }
    for (size_t i = 0; i + 1 < dx.size(); ++i) {
        EXPECT_FALSE(dx[i].sharesMemoryWith(dx[i + 1])) << "neighbouring edges are live together (layer " << i + 1 << ")";
        EXPECT_NE(dx[i].getTensorId(), dx[i + 1].getTensorId());
    }
    for (size_t i = 0; i + 2 < dx.size(); ++i) {
        EXPECT_TRUE(dx[i].sharesMemoryWith(dx[i + 2])) << "edges two apart can share (layer " << i + 1 << ")";
        EXPECT_NE(dx[i].getTensorId(), dx[i + 2].getTensorId()) << "shared memory, distinct tensors";
    }
}

// A residual connection: the skip edge stays live across the whole block it skips.
TEST(BackwardTensorPool, ResidualConnectionTrainsAsWithoutThePool) {
    if (!gpuAvailable())
        GTEST_SKIP() << "Backward tensor pool test requires a GPU";
    expectPoolingKeepsTraining(
        "backward_pool_residual",
        [](TopologyBuilder& b, Thor::Tensor features) {
            Thor::Tensor a = b.fc(features);
            Thor::Tensor block = b.fc(b.fc(b.fc(a)));
            Thor::Tensor sum = b.add(a, block);
            return b.fc(b.fc(b.fc(sum)));
        },
        1);
}

// A summing fanout: one activation read by two layers, whose dX are summed into its error tensor.
TEST(BackwardTensorPool, SummingFanoutTrainsAsWithoutThePool) {
    if (!gpuAvailable())
        GTEST_SKIP() << "Backward tensor pool test requires a GPU";
    expectPoolingKeepsTraining(
        "backward_pool_fanout",
        [](TopologyBuilder& b, Thor::Tensor features) {
            Thor::Tensor a = b.fc(b.fc(b.fc(features)));
            Thor::Tensor left = b.fc(b.fc(a));
            Thor::Tensor right = b.fc(a);
            return b.fc(b.fc(b.add(left, right)));
        },
        1);
}

// Reshapes pass the error tensor through: the edges on both sides are one live range.
TEST(BackwardTensorPool, ReshapePassThroughTrainsAsWithoutThePool) {
    if (!gpuAvailable())
        GTEST_SKIP() << "Backward tensor pool test requires a GPU";
    expectPoolingKeepsTraining(
        "backward_pool_reshape",
        [](TopologyBuilder& b, Thor::Tensor features) {
            Thor::Tensor a = b.fc(b.fc(features));
            Thor::Tensor reshaped = b.reshape(b.reshape(a, {2, kWidth / 2}), {kWidth});
            return b.fc(b.fc(b.fc(reshaped)));
        },
        1);
}

// One FullyConnected applied to two inputs (shared weights): its error outputs and inputs belong to two applications.
// Each application runs its own backward, so the left branch's backward is ordered after the left application only:
// a left-branch dX must not share a buffer with the right application's dY.
TEST(BackwardTensorPool, LayerAppliedTwiceTrainsAsWithoutThePool) {
    if (!gpuAvailable())
        GTEST_SKIP() << "Backward tensor pool test requires a GPU";
    expectPoolingKeepsTraining(
        "backward_pool_shared_layer",
        [](TopologyBuilder& b, Thor::Tensor features) {
            Thor::Tensor left = b.fc(b.fc(b.fc(features)));
            Thor::Tensor right = b.fc(b.fc(features));
            const std::vector<Thor::Tensor> shared = b.fc(std::vector<Thor::Tensor>{left, right}, kWidth);
            return b.fc(b.fc(b.fc(b.add(shared[0], shared[1]))));
        },
        1);
}

// Norm layers in the chain (patch 7): LayerNorm, RMSNorm and BatchNormalization read their error input only before
// the event their upstream backward waits on, and can move their error output, so their edges are pooled too.
TEST(BackwardTensorPool, NormLayersPoolTheirEdgesAndTrainAsWithoutThePool) {
    if (!gpuAvailable())
        GTEST_SKIP() << "Backward tensor pool test requires a GPU";
    const TopologyRun pooled = expectPoolingKeepsTraining(
        "backward_pool_norms",
        [](TopologyBuilder& b, Thor::Tensor features) {
            Thor::Tensor h = b.layerNorm(b.fc(b.fc(features)));
            h = b.rmsNorm(b.fc(h));
            h = b.batchNorm(b.fc(h));
            return b.fc(b.fc(b.layerNorm(b.fc(h))));
        },
        2);
    if (::testing::Test::HasFailure())
        return;
    EXPECT_TRUE(aNormWritesAPooledBuffer(pooled)) << "a norm's dX should be pooled";
    EXPECT_TRUE(aNormReadsAPooledBuffer(pooled)) << "a norm's dY should be pooled";
}

// AdaptiveLayerNorm: one error input, an error output per input port (data, scale, bias), each pooled.
TEST(BackwardTensorPool, AdaptiveLayerNormPoolsItsEdgesAndTrainsAsWithoutThePool) {
    if (!gpuAvailable())
        GTEST_SKIP() << "Backward tensor pool test requires a GPU";
    const TopologyRun pooled = expectPoolingKeepsTraining(
        "backward_pool_adaptive_layer_norm",
        [](TopologyBuilder& b, Thor::Tensor features) {
            // [B, S, H] data with [B, H] scale and bias.
            constexpr uint64_t kNormWidth = 256;
            Thor::Tensor data = b.reshape(b.fc(b.fc(b.fc(features)), 4 * kNormWidth), {4, kNormWidth});
            Thor::Tensor scale = b.fc(b.fc(features), kNormWidth);
            Thor::Tensor bias = b.fc(features, kNormWidth);
            Thor::Tensor normalized = b.reshape(b.adaptiveLayerNorm(data, scale, bias, kNormWidth), {4 * kNormWidth});
            return b.fc(b.fc(b.fc(normalized)));
        },
        1);
    if (::testing::Test::HasFailure())
        return;
    EXPECT_TRUE(aNormWritesAPooledBuffer(pooled) || aNormReadsAPooledBuffer(pooled))
        << "the adaptive norm's edges should take part in the pool";
}

// 2280: an Add hands the gradient it receives upstream as both operands' gradient, in the tensor it arrived in
// (CustomLayer identity gradients), and trains as a build that copies it (THOR_IDENTITY_GRADIENT_SHARING=0).
TEST(BackwardTensorPool, AddSharesItsIncomingGradientWithBothOperandsAndTrainsAsACopyingBuild) {
    if (!gpuAvailable())
        GTEST_SKIP() << "Backward tensor pool test requires a GPU";
    const Topology topology = [](TopologyBuilder& b, Thor::Tensor features) {
        Thor::Tensor a = b.fc(features);
        Thor::Tensor block = b.fc(b.fc(a));
        Thor::Tensor sum = b.add(a, block);
        Thor::Tensor second = b.add(sum, b.fc(sum));
        return b.fc(second);
    };
    const TopologyRun shared = trainTopology("identity_gradient_shared", topology, false);
    setenv("THOR_IDENTITY_GRADIENT_SHARING", "0", 1);
    const TopologyRun copying = trainTopology("identity_gradient_copying", topology, false);
    unsetenv("THOR_IDENTITY_GRADIENT_SHARING");
    if (::testing::Test::HasFailure())
        return;

    auto sharesIncomingGradient = [](const TopologyRun& run, uint64_t addId) {
        auto add = std::dynamic_pointer_cast<Impl::MultiConnectionLayer>(run.placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(addId));
        EXPECT_NE(add, nullptr);
        if (add == nullptr)
            return size_t{0};
        std::vector<Impl::Tensor> incoming;
        for (const std::optional<Impl::Tensor>& tensor : add->getErrorInputs())
            if (tensor.has_value())
                incoming.push_back(tensor.value());
        EXPECT_EQ(incoming.size(), 1u);
        size_t sharing = 0;
        for (const std::optional<Impl::Tensor>& tensor : add->getErrorOutputs())
            sharing += tensor.has_value() && incoming.size() == 1 && tensor->getTensorId() == incoming[0].getTensorId() ? 1 : 0;
        return sharing;
    };
    ASSERT_EQ(shared.addIds.size(), 2u);
    for (uint64_t addId : shared.addIds) {
        EXPECT_EQ(sharesIncomingGradient(shared, addId), 2u) << "Add " << addId << " copies its incoming gradient";
    }
    for (uint64_t addId : copying.addIds) {
        EXPECT_EQ(sharesIncomingGradient(copying, addId), 0u) << "the copying build shares anyway";
    }

    ASSERT_EQ(shared.weightsAfter.size(), copying.weightsAfter.size());
    for (size_t p = 0; p < shared.weightsAfter.size(); ++p) {
        ASSERT_EQ(shared.weightsAfter[p].size(), copying.weightsAfter[p].size()) << "parameter " << p;
        size_t mismatches = 0;
        for (size_t i = 0; i < shared.weightsAfter[p].size() && mismatches < 8; ++i) {
            const float got = shared.weightsAfter[p][i];
            const float want = copying.weightsAfter[p][i];
            if (!std::isfinite(got) || std::fabs(got - want) > 1.0e-5f * (1.0f + std::fabs(want))) {
                ++mismatches;
                ADD_FAILURE() << "parameter " << p << " element " << i << ": shared " << got << ", copying " << want;
            }
        }
    }
}

// An add whose output is the loss's predictions carries the loss's gradient (MSE's, fused into its backward), so its
// operands cannot take the incoming gradient tensor (the loss never writes it). They still have one gradient: they share
// one tensor, which the add's backward writes once, and training matches the copying build.
TEST(BackwardTensorPool, AddFeedingTheLossWritesItsOperandsOneGradientOnce) {
    if (!gpuAvailable())
        GTEST_SKIP() << "Backward tensor pool test requires a GPU";
    const Topology topology = [](TopologyBuilder& b, Thor::Tensor features) {
        Thor::Tensor a = b.fc(features, kOutFeatures, /*linear=*/true);
        Thor::Tensor block = b.fc(b.fc(a), kOutFeatures, /*linear=*/true);
        return b.add(a, block);
    };
    const TopologyRun shared = trainTopology("loss_add_shared", topology, false, /*topologyIsThePredictions=*/true);
    setenv("THOR_IDENTITY_GRADIENT_SHARING", "0", 1);
    const TopologyRun copying = trainTopology("loss_add_copying", topology, false, /*topologyIsThePredictions=*/true);
    unsetenv("THOR_IDENTITY_GRADIENT_SHARING");
    if (::testing::Test::HasFailure())
        return;

    // The add's error outputs, and whether it carries the loss's gradient.
    auto addErrorOutputs = [](const TopologyRun& run) {
        EXPECT_EQ(run.addIds.size(), 1u);
        std::vector<Impl::Tensor> tensors;
        if (run.addIds.size() != 1)
            return tensors;
        auto add = std::dynamic_pointer_cast<Impl::CustomLayer>(run.placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(run.addIds[0]));
        EXPECT_NE(add, nullptr);
        if (add == nullptr)
            return tensors;
        EXPECT_EQ(add->getNumFusedCustomLossGradients(), 1u) << "the loss's gradient is not fused into the add";
        for (const std::optional<Impl::Tensor>& tensor : add->getErrorOutputs())
            if (tensor.has_value())
                tensors.push_back(tensor.value());
        EXPECT_EQ(tensors.size(), 2u);
        return tensors;
    };
    const std::vector<Impl::Tensor> sharedOutputs = addErrorOutputs(shared);
    const std::vector<Impl::Tensor> copyingOutputs = addErrorOutputs(copying);
    ASSERT_EQ(sharedOutputs.size(), 2u);
    ASSERT_EQ(copyingOutputs.size(), 2u);
    EXPECT_EQ(sharedOutputs[0].getTensorId(), sharedOutputs[1].getTensorId()) << "the add writes its operands' gradient twice";
    EXPECT_NE(copyingOutputs[0].getTensorId(), copyingOutputs[1].getTensorId()) << "the copying build shares anyway";

    ASSERT_EQ(shared.weightsAfter.size(), copying.weightsAfter.size());
    for (size_t p = 0; p < shared.weightsAfter.size(); ++p) {
        ASSERT_EQ(shared.weightsAfter[p].size(), copying.weightsAfter[p].size()) << "parameter " << p;
        size_t mismatches = 0;
        for (size_t i = 0; i < shared.weightsAfter[p].size() && mismatches < 8; ++i) {
            const float got = shared.weightsAfter[p][i];
            const float want = copying.weightsAfter[p][i];
            if (!std::isfinite(got) || std::fabs(got - want) > 1.0e-5f * (1.0f + std::fabs(want))) {
                ++mismatches;
                ADD_FAILURE() << "parameter " << p << " element " << i << ": shared " << got << ", copying " << want;
            }
        }
    }
}

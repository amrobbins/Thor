// Dropout seeded from the network's seed: a dropout layer given no seed takes one for each stamp from the network's
// seed, so a seeded network draws the same masks at every placement, another seed other masks, and every layer (and
// each of a layer's two dropouts) its own masks. An unseeded network draws fresh masks at each placement, which its
// placement seed reproduces. A given seed is kept; an unset one is saved as null.

#include "DeepLearning/Api/Data/Batch.h"
#include "DeepLearning/Api/Layers/Learning/Attention.h"
#include "DeepLearning/Api/Layers/Learning/FullyConnected.h"
#include "DeepLearning/Api/Layers/Learning/ScaledDotProductAttention.h"
#include "DeepLearning/Api/Layers/Utility/DropOut.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkOutput.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Implementation/Layers/NeuralNetwork/DropOut.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/Stream.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "gtest/gtest.h"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace {
namespace Api = Thor;
namespace Impl = ThorImplementation;
using DataType = Impl::DataType;

Impl::TensorPlacement cpuPlacement(Impl::TensorPlacement::MemDevices::CPU);

std::shared_ptr<Api::PlacedNetwork> placeOn(Api::Network& network, uint32_t batchSize, std::vector<int32_t> devices = {0}) {
    std::vector<Event> initDoneEvents;
    std::shared_ptr<Api::PlacedNetwork> placed =
        network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true, devices, /*forcedNumStampsPerGpu=*/1);
    for (Event& event : initDoneEvents) event.synchronize();
    EXPECT_NE(placed, nullptr);
    return placed;
}

std::vector<uint8_t> hostBytes(const Impl::Tensor& tensor) {
    Impl::Tensor host = tensor;
    if (tensor.getPlacement().getMemDevice() != Impl::TensorPlacement::MemDevices::CPU) {
        host = tensor.clone(cpuPlacement);
        Stream stream = Stream::getNextDownloadStream(tensor.getPlacement().getDeviceNum());
        host.copyFromAsync(tensor, stream);
        stream.synchronize();
    }
    std::vector<uint8_t> bytes(host.getArraySizeInBytes());
    std::memcpy(bytes.data(), host.getMemPtr(), bytes.size());
    return bytes;
}

// ---- DropOut layers: the seed each stamp's physical layer gets ----

struct DropOutNetwork {
    std::unique_ptr<Api::Network> network;
    uint64_t firstId;
    uint64_t secondId;
};

// Two dropout layers in a row.
DropOutNetwork buildDropOutNetwork(std::optional<uint64_t> seed) {
    DropOutNetwork n;
    n.network = std::make_unique<Api::Network>("dropout_seed_network");
    n.network->setSeed(seed);
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(*n.network).name("features").dimensions({16}).dataType(DataType::FP16).build();
    Api::DropOut first =
        Api::DropOut::Builder().network(*n.network).featureInput(input.getFeatureOutput().value()).dropProportion(0.5f).build();
    Api::DropOut second =
        Api::DropOut::Builder().network(*n.network).featureInput(first.getFeatureOutput().value()).dropProportion(0.5f).build();
    Api::NetworkOutput::Builder()
        .network(*n.network)
        .name("output")
        .inputTensor(second.getFeatureOutput().value())
        .dataType(DataType::FP16)
        .build();
    n.firstId = first.getId();
    n.secondId = second.getId();
    return n;
}

uint64_t physicalDropOutSeed(const std::shared_ptr<Api::PlacedNetwork>& placed, uint64_t layerId, uint32_t stamp = 0) {
    auto dropOut = std::dynamic_pointer_cast<Impl::DropOut>(placed->getStampedNetwork(stamp).getPhysicalLayerFromApiLayer(layerId));
    EXPECT_NE(dropOut, nullptr);
    return dropOut == nullptr ? 0 : dropOut->getSeed();
}

// ---- ScaledDotProductAttention: masks seen in the output ----

constexpr uint64_t kMq = 4;
constexpr uint64_t kMkv = 6;
constexpr uint64_t kHeadsQ = 4;
constexpr uint64_t kHeadsKv = 2;
constexpr uint64_t kHeadDim = 32;
constexpr uint32_t kBatch = 3;
constexpr float kDropProbability = 0.5f;

std::vector<uint64_t> offsetsFor(bool query) {
    std::vector<uint64_t> result(kBatch + 1, 0);
    for (uint32_t row = 0; row < kBatch; ++row) result[row + 1] = result[row] + (query ? 2 + row % 2 : 3 + row % 3);
    return result;
}

Impl::Tensor offsetsTensor(const std::vector<uint64_t>& offsets) {
    Impl::Tensor result(cpuPlacement, Impl::TensorDescriptor(DataType::UINT32, {static_cast<uint64_t>(offsets.size())}));
    for (size_t i = 0; i < offsets.size(); ++i) result.getMemPtr<uint32_t>()[i] = static_cast<uint32_t>(offsets[i]);
    return result;
}

Impl::Tensor valuesFor(uint64_t m, uint64_t heads, const std::vector<uint64_t>& offsets, int which) {
    Impl::Tensor result(cpuPlacement, Impl::TensorDescriptor(DataType::FP16, {kBatch * m, heads, kHeadDim}));
    half* ptr = result.getMemPtr<half>();
    for (uint64_t token = 0; token < kBatch * m; ++token)
        for (uint64_t head = 0; head < heads; ++head)
            for (uint64_t dim = 0; dim < kHeadDim; ++dim) {
                const float sample = .023f * static_cast<float>((token * 13 + head * 7 + dim * 5 + which * 3) % 37) +
                                     .017f * static_cast<float>((token * 3 + dim + which) % 9) - .29f;
                ptr[(token * heads + head) * kHeadDim + dim] = __float2half(token < offsets.back() ? sample : 0.0f);
            }
    return result;
}

struct SdpaNetwork {
    std::unique_ptr<Api::Network> network;
    std::shared_ptr<Api::PlacedNetwork> placed;
    std::optional<Api::RaggedTensor> q, kv, v;
    std::optional<int64_t> firstSeed;
};

// Two SDPA layers with dropout on the same inputs, outputs "a" and "b"; both with the given dropout seed (none: from
// the network's seed).
SdpaNetwork buildSdpaNetwork(std::optional<uint64_t> networkSeed, std::optional<int64_t> dropoutSeed = std::nullopt) {
    SdpaNetwork n;
    n.network = std::make_unique<Api::Network>("sdpa_dropout_seed_network");
    n.network->setSeed(networkSeed);
    Api::Network& net = *n.network;
    const auto q = Api::RaggedNetworkInput::Builder().network(net).name("q").valuesDataType(DataType::FP16)
                       .offsetsDataType(DataType::UINT32).trailingDimensions({kHeadsQ, kHeadDim}).maxValuesPerRow(kMq).build();
    const auto kv = Api::RaggedNetworkInput::Builder().network(net).name("kv").valuesDataType(DataType::FP16)
                        .offsetsDataType(DataType::UINT32).trailingDimensions({kHeadsKv, kHeadDim}).maxValuesPerRow(kMkv).build();
    const auto v = Api::RaggedNetworkInput::Builder().network(net).name("v").valuesDataType(DataType::FP16)
                       .trailingDimensions({kHeadsKv, kHeadDim}).partition(kv).build();
    for (const char* name : {"a", "b"}) {
        auto builder = Api::ScaledDotProductAttention::Builder();
        builder.network(net).queryInput(q).keyInput(kv).valueInput(v).computeDataType(DataType::FP32)
            .dropoutProbability(kDropProbability).dropoutOffset(0);
        if (dropoutSeed.has_value()) builder.dropoutSeed(dropoutSeed.value());
        auto attention = builder.build();
        if (!n.q.has_value()) {
            n.q = attention.getQueryRaggedInput();
            n.kv = attention.getKeyRaggedInput();
            n.v = attention.getValueRaggedInput();
            n.firstSeed = attention.getDropoutSeed();
        }
        (void)Api::RaggedNetworkOutput::Builder().network(net).name(name).inputTensor(*attention.getRaggedFeatureOutput()).build();
    }
    n.placed = placeOn(net, kBatch);
    return n;
}

struct SdpaOutputs {
    std::vector<uint8_t> a, b;
};

SdpaOutputs forward(SdpaNetwork& n) {
    const auto qo = offsetsFor(true);
    const auto ko = offsetsFor(false);
    Impl::RowPartitionRuntime qp(offsetsTensor(qo), n.q->getDescriptorForPlacement(kBatch).getRowPartition());
    Impl::RowPartitionRuntime kp(offsetsTensor(ko), n.kv->getDescriptorForPlacement(kBatch).getRowPartition());
    qp.setHostOffsets(qo);
    kp.setHostOffsets(ko);
    Batch batch;
    batch.insert("q", Impl::RaggedTensor(valuesFor(kMq, kHeadsQ, qo, 0), qp));
    batch.insert("kv", Impl::RaggedTensor(valuesFor(kMkv, kHeadsKv, ko, 1), kp));
    batch.insert("v", Impl::RaggedTensor(valuesFor(kMkv, kHeadsKv, ko, 2), kp));
    batch.setValidExampleCount(kBatch);
    auto outputs = n.placed->inferLogical(batch);
    // The active query rows only (the rest of the packed capacity is unspecified).
    const uint64_t activeBytes = qo.back() * kHeadsQ * kHeadDim * sizeof(half);
    auto active = [&](const char* name) {
        if (!outputs.contains(name) || !std::holds_alternative<Impl::RaggedTensor>(outputs.at(name)))
            throw std::runtime_error(std::string("Expected ragged SDPA output ") + name);
        std::vector<uint8_t> bytes = hostBytes(std::get<Impl::RaggedTensor>(outputs.at(name)).getValues());
        bytes.resize(activeBytes);
        return bytes;
    };
    return SdpaOutputs{active("a"), active("b")};
}

// ---- Attention: both dropouts unseeded ----

constexpr uint64_t kTokens = 5;
constexpr uint64_t kFeatures = 16;

struct AttentionNetwork {
    std::unique_ptr<Api::Network> network;
    std::shared_ptr<Api::Attention> attention;
};

AttentionNetwork buildAttentionNetwork(std::optional<uint64_t> networkSeed) {
    AttentionNetwork n;
    n.network = std::make_unique<Api::Network>("attention_dropout_seed_network");
    n.network->setSeed(networkSeed);
    Api::NetworkInput input = Api::NetworkInput::Builder().network(*n.network).name("tokens")
                                  .dimensions({kTokens, kFeatures}).dataType(DataType::BF16).build();
    Api::Attention attention = Api::Attention::Builder()
                                   .network(*n.network)
                                   .queryInput(input.getFeatureOutput().value())
                                   .keyInput(input.getFeatureOutput().value())
                                   .valueInput(input.getFeatureOutput().value())
                                   .numHeads(2)
                                   .headDim(8)  // cuDNN: FP16 / BF16 head dimensions are multiples of 8
                                   .weightsDataType(DataType::BF16)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(DataType::BF16)
                                   .sdpaDropoutProbability(0.25f)
                                   .outputDropoutProbability(0.25f)
                                   .build();
    Api::NetworkOutput::Builder().network(*n.network).name("output").inputTensor(attention.getFeatureOutput().value())
        .dataType(DataType::BF16).build();
    n.attention = std::make_shared<Api::Attention>(attention);
    return n;
}

std::vector<uint8_t> forward(AttentionNetwork& n) {
    std::shared_ptr<Api::PlacedNetwork> placed = placeOn(*n.network, 2);
    Impl::Tensor tokens(cpuPlacement, Impl::TensorDescriptor(DataType::BF16, {2, kTokens, kFeatures}));
    __nv_bfloat16* ptr = tokens.getMemPtr<__nv_bfloat16>();
    for (uint64_t i = 0; i < 2 * kTokens * kFeatures; ++i)
        ptr[i] = __float2bfloat16(0.05f * static_cast<float>(i % 17) - 0.4f);
    Batch batch;
    batch.insert("tokens", tokens);
    return hostBytes(placed->infer(batch).at("output"));
}

std::filesystem::path freshArchive(const std::string& stem) {
    return std::filesystem::temp_directory_path() / (stem + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
}

}  // namespace

TEST(NetworkDropoutSeed, DropOutLayersTakeTheirSeedsFromTheNetworkSeed) {
    DropOutNetwork a = buildDropOutNetwork(4242);
    DropOutNetwork b = buildDropOutNetwork(4242);
    DropOutNetwork c = buildDropOutNetwork(4243);
    std::shared_ptr<Api::PlacedNetwork> placedA = placeOn(*a.network, 2);
    std::shared_ptr<Api::PlacedNetwork> placedB = placeOn(*b.network, 2);
    std::shared_ptr<Api::PlacedNetwork> placedC = placeOn(*c.network, 2);
    const uint64_t firstA = physicalDropOutSeed(placedA, a.firstId);
    const uint64_t secondA = physicalDropOutSeed(placedA, a.secondId);
    EXPECT_NE(firstA, secondA) << "each layer draws its own masks";
    EXPECT_EQ(firstA, physicalDropOutSeed(placedB, b.firstId));
    EXPECT_EQ(secondA, physicalDropOutSeed(placedB, b.secondId));
    EXPECT_NE(firstA, physicalDropOutSeed(placedC, c.firstId));
    EXPECT_NE(secondA, physicalDropOutSeed(placedC, c.secondId));
    // A second placement of the same seeded network: the same seeds.
    std::shared_ptr<Api::PlacedNetwork> placedAgain = placeOn(*a.network, 2);
    EXPECT_EQ(firstA, physicalDropOutSeed(placedAgain, a.firstId));
}

TEST(NetworkDropoutSeed, AnUnseededNetworksDropOutSeedsAreReproducedByItsPlacementSeed) {
    DropOutNetwork a = buildDropOutNetwork(std::nullopt);
    std::shared_ptr<Api::PlacedNetwork> first = placeOn(*a.network, 2);
    const std::optional<uint64_t> firstPlacementSeed = a.network->getLastPlacementSeed();
    std::shared_ptr<Api::PlacedNetwork> second = placeOn(*a.network, 2);
    ASSERT_TRUE(firstPlacementSeed.has_value());
    EXPECT_NE(physicalDropOutSeed(first, a.firstId), physicalDropOutSeed(second, a.firstId)) << "fresh masks each placement";

    DropOutNetwork again = buildDropOutNetwork(firstPlacementSeed);
    std::shared_ptr<Api::PlacedNetwork> replayed = placeOn(*again.network, 2);
    EXPECT_EQ(physicalDropOutSeed(first, a.firstId), physicalDropOutSeed(replayed, again.firstId));
    EXPECT_EQ(physicalDropOutSeed(first, a.secondId), physicalDropOutSeed(replayed, again.secondId));
}

// One stamp a GPU, so this needs two GPUs. The stamps of a placement see different examples, so they draw different
// masks (their weights start equal: NetworkSeed.EveryStampOfAPlacementStartsFromTheSameWeights).
TEST(NetworkDropoutSeed, EachStampDrawsItsOwnMasks) {
    int deviceCount = 0;
    if (cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount < 2) {
        GTEST_SKIP() << "Needs two GPUs: a placement has one stamp a GPU.";
    }
    DropOutNetwork a = buildDropOutNetwork(4242);
    std::shared_ptr<Api::PlacedNetwork> placed = placeOn(*a.network, 2, /*devices=*/{0, 1});
    ASSERT_GE(placed->getNumStamps(), 2u);
    EXPECT_NE(physicalDropOutSeed(placed, a.firstId, 0), physicalDropOutSeed(placed, a.firstId, 1));
}

// Before: an SDPA layer given no seed used seed 0, so every such layer drew the same masks, in every run.
TEST(NetworkDropoutSeed, UnseededSdpaLayersDrawTheirOwnMasksFromTheNetworkSeed) {
    SdpaNetwork a = buildSdpaNetwork(9001);
    EXPECT_FALSE(a.firstSeed.has_value());
    const SdpaOutputs outputsA = forward(a);
    EXPECT_NE(outputsA.a, outputsA.b) << "two unseeded layers on the same inputs must draw different masks";

    SdpaNetwork b = buildSdpaNetwork(9001);
    const SdpaOutputs outputsB = forward(b);
    EXPECT_EQ(outputsA.a, outputsB.a) << "the same network seed: the same masks";
    EXPECT_EQ(outputsA.b, outputsB.b);

    SdpaNetwork c = buildSdpaNetwork(9002);
    EXPECT_NE(outputsA.a, forward(c).a) << "another network seed: other masks";
}

TEST(NetworkDropoutSeed, AGivenSdpaSeedIsKept) {
    SdpaNetwork a = buildSdpaNetwork(9001, /*dropoutSeed=*/371223);
    SdpaNetwork b = buildSdpaNetwork(9002, /*dropoutSeed=*/371223);
    EXPECT_EQ(a.firstSeed, std::optional<int64_t>(371223));
    const SdpaOutputs outputsA = forward(a);
    EXPECT_EQ(outputsA.a, outputsA.b) << "the same given seed and offset: the same masks";
    EXPECT_EQ(outputsA.a, forward(b).a) << "a given seed does not depend on the network seed";
}

TEST(NetworkDropoutSeed, SeededAttentionRepeatsBitwise) {
    AttentionNetwork a = buildAttentionNetwork(31337);
    AttentionNetwork b = buildAttentionNetwork(31337);
    EXPECT_FALSE(a.attention->getSdpaDropoutSeed().has_value());
    EXPECT_FALSE(a.attention->getOutputDropoutSeed().has_value());
    EXPECT_EQ(forward(a), forward(b));
}

TEST(NetworkDropoutSeed, UnsetSeedsAreSavedAsNullAndLoadUnset) {
    AttentionNetwork n = buildAttentionNetwork(5);
    const nlohmann::json attention = n.attention->architectureJson();
    EXPECT_TRUE(attention.at("sdpa_dropout_seed").is_null());
    EXPECT_TRUE(attention.at("dropout_seed").is_null());
    EXPECT_TRUE(attention.at("output_dropout_seed").is_null());

    Api::NetworkInput input = Api::NetworkInput::Builder().network(*n.network).name("fc_features").dimensions({8})
                                  .dataType(DataType::FP16).build();
    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(*n.network)
                                 .featureInput(input.getFeatureOutput().value())
                                 .numOutputFeatures(8)
                                 .hasBias(false)
                                 .weightsDataType(DataType::FP16)
                                 .outputDataType(DataType::FP16)
                                 .noActivation()
                                 .outputDropoutProbability(0.25f)
                                 .build();
    Api::NetworkOutput::Builder().network(*n.network).name("fc_output").inputTensor(fc.getFeatureOutput().value())
        .dataType(DataType::FP16).build();
    EXPECT_FALSE(fc.getOutputDropoutSeed().has_value());
    EXPECT_TRUE(fc.architectureJson().at("output_dropout_seed").is_null());

    const std::filesystem::path archive = freshArchive("thor_network_dropout_seed_");
    std::filesystem::remove_all(archive);
    n.network->save(archive.string(), true);
    Api::Network loaded("attention_dropout_seed_network");
    loaded.load(archive.string());
    std::filesystem::remove_all(archive);
    bool sawAttention = false;
    bool sawFullyConnected = false;
    for (uint32_t i = 0; i < loaded.getNumLayers(); ++i) {
        if (auto layer = std::dynamic_pointer_cast<Api::Attention>(loaded.getLayer(i))) {
            sawAttention = true;
            EXPECT_FALSE(layer->getSdpaDropoutSeed().has_value());
            EXPECT_FALSE(layer->getOutputDropoutSeed().has_value());
        }
        if (auto layer = std::dynamic_pointer_cast<Api::FullyConnected>(loaded.getLayer(i))) {
            sawFullyConnected = true;
            EXPECT_FALSE(layer->getOutputDropoutSeed().has_value());
        }
    }
    EXPECT_TRUE(sawAttention);
    EXPECT_TRUE(sawFullyConnected);
}

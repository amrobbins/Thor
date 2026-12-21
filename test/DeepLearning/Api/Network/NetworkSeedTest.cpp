// A network's seed: a seeded network starts from the same weights bitwise at every placement; an unseeded one draws a
// seed for each placement, which reproduces it when set; every stamp of a placement starts from the same weights; and
// the seeded initializers give the same values for any thread count.

#include "DeepLearning/Api/Initializers/Glorot.h"
#include "DeepLearning/Api/Initializers/UniformRandom.h"
#include "DeepLearning/Api/Layers/Learning/FullyConnected.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Implementation/Initializers/Glorot.h"
#include "DeepLearning/Implementation/Initializers/UniformRandom.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Parameter/PhysicalParameter.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/Stream.h"
#include "gtest/gtest.h"
#include <cuda_runtime.h>
#include "omp.h"

#include <cmath>
#include <functional>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace Api = Thor;
namespace Impl = ThorImplementation;
using DataType = Impl::DataType;

namespace {

Impl::TensorPlacement cpuPlacement(Impl::TensorPlacement::MemDevices::CPU);
Impl::TensorPlacement gpuPlacement(Impl::TensorPlacement::MemDevices::GPU, 0);

struct TwoLayerNetwork {
    std::shared_ptr<Api::Network> network;
    uint64_t firstId;
    uint64_t secondId;
};

// Two fully connected layers of the same shape: one with the default initializer (Glorot), one uniform.
TwoLayerNetwork buildNetwork(const std::string& name, std::optional<uint64_t> seed, DataType weightsDataType = DataType::FP32) {
    auto network = std::make_shared<Api::Network>(name);
    network->setSeed(seed);
    // FullyConnected takes 16-bit weights with inputs of the same dtype, so the input and the first layer's output
    // are in the weights' dtype.
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(*network).name("features").dimensions({64}).dataType(weightsDataType).build();
    Api::FullyConnected first = Api::FullyConnected::Builder()
                                    .network(*network)
                                    .featureInput(input.getFeatureOutput().value())
                                    .numOutputFeatures(64)
                                    .hasBias(true)
                                    .weightsDataType(weightsDataType)
                                    .outputDataType(weightsDataType)
                                    .noActivation()
                                    .build();
    Api::FullyConnected second = Api::FullyConnected::Builder()
                                     .network(*network)
                                     .featureInput(first.getFeatureOutput().value())
                                     .numOutputFeatures(64)
                                     .hasBias(true)
                                     .weightsDataType(weightsDataType)
                                     .weightsInitializer(Api::UniformRandom::Builder().minValue(-0.5f).maxValue(0.5f).build())
                                     .biasInitializer(Api::UniformRandom::Builder().minValue(-0.5f).maxValue(0.5f).build())
                                     .noActivation()
                                     .build();
    Api::NetworkOutput::Builder().network(*network).name("prediction").inputTensor(second.getFeatureOutput().value()).dataType(DataType::FP32).build();
    return TwoLayerNetwork{network, first.getId(), second.getId()};
}

std::vector<uint8_t> parameterBytes(const std::shared_ptr<Api::PlacedNetwork>& placed, uint32_t stamp, uint64_t layerId, const std::string& name) {
    auto layer = std::dynamic_pointer_cast<Impl::TrainableLayer>(placed->getStampedNetwork(stamp).getPhysicalLayerFromApiLayer(layerId));
    EXPECT_NE(layer, nullptr);
    std::shared_ptr<Impl::PhysicalParameter> parameter = layer->getParameter(name);
    EXPECT_NE(parameter, nullptr);
    Impl::Tensor storage = parameter->getStorage().value();
    Impl::Tensor host = storage.clone(cpuPlacement);
    Stream stream(0);
    host.copyFromAsync(storage, stream);
    stream.synchronize();
    std::vector<uint8_t> bytes(host.getArraySizeInBytes());
    std::memcpy(bytes.data(), host.getMemPtr(), bytes.size());
    return bytes;
}

struct Weights {
    std::vector<uint8_t> firstWeights, firstBiases, secondWeights, secondBiases;
    bool operator==(const Weights&) const = default;
};

std::shared_ptr<Api::PlacedNetwork> place(const TwoLayerNetwork& n, std::vector<int32_t> devices = {0}) {
    std::shared_ptr<Api::PlacedNetwork> placed =
        n.network->place(/*batchSize=*/2, /*inferenceOnly=*/true, devices, /*forcedNumStampsPerGpu=*/1);
    EXPECT_NE(placed, nullptr);
    return placed;
}

Weights weightsOf(const std::shared_ptr<Api::PlacedNetwork>& placed, const TwoLayerNetwork& n, uint32_t stamp = 0) {
    return Weights{parameterBytes(placed, stamp, n.firstId, "weights"),
                   parameterBytes(placed, stamp, n.firstId, "biases"),
                   parameterBytes(placed, stamp, n.secondId, "weights"),
                   parameterBytes(placed, stamp, n.secondId, "biases")};
}

}  // namespace

// A FullyConnected's biases start at zero when no initializer is given, and by the initializer when one is.
TEST(NetworkSeed, ADefaultBiasStartsAtZero) {
    TwoLayerNetwork n = buildNetwork("network_seed_default_bias", 1234);
    const Weights weights = weightsOf(place(n), n);
    const auto allZero = [](const std::vector<uint8_t>& bytes) {
        for (uint8_t byte : bytes) {
            if (byte != 0)
                return false;
        }
        return true;
    };
    EXPECT_EQ(weights.firstBiases.size(), 64 * sizeof(float));
    EXPECT_TRUE(allZero(weights.firstBiases));
    EXPECT_TRUE(!allZero(weights.firstWeights));
    EXPECT_TRUE(!allZero(weights.secondBiases));  // UniformRandom(-0.5, 0.5)
}

TEST(NetworkSeed, SeededNetworksStartFromTheSameWeightsBitwise) {
    TwoLayerNetwork a = buildNetwork("network_seed_a", 1234);
    TwoLayerNetwork b = buildNetwork("network_seed_b", 1234);
    TwoLayerNetwork c = buildNetwork("network_seed_c", 1235);
    std::shared_ptr<Api::PlacedNetwork> placedA = place(a);
    std::shared_ptr<Api::PlacedNetwork> placedB = place(b);
    std::shared_ptr<Api::PlacedNetwork> placedC = place(c);
    EXPECT_EQ(a.network->getLastPlacementSeed(), std::optional<uint64_t>(1234));

    const Weights weightsA = weightsOf(placedA, a);
    EXPECT_TRUE(weightsA == weightsOf(placedB, b));
    const Weights weightsC = weightsOf(placedC, c);
    EXPECT_NE(weightsA.firstWeights, weightsC.firstWeights);
    EXPECT_NE(weightsA.secondWeights, weightsC.secondWeights);
    // Each layer and each parameter has its own stream.
    EXPECT_NE(weightsA.firstWeights, weightsA.secondWeights);
}

TEST(NetworkSeed, UnseededPlacementsDrawASeedThatReproducesThemWhenSet) {
    TwoLayerNetwork a = buildNetwork("network_unseeded_a", std::nullopt);
    TwoLayerNetwork b = buildNetwork("network_unseeded_b", std::nullopt);
    std::shared_ptr<Api::PlacedNetwork> placedA = place(a);
    std::shared_ptr<Api::PlacedNetwork> placedB = place(b);
    ASSERT_TRUE(a.network->getLastPlacementSeed().has_value());
    ASSERT_TRUE(b.network->getLastPlacementSeed().has_value());
    EXPECT_FALSE(a.network->getSeed().has_value());
    EXPECT_NE(a.network->getLastPlacementSeed(), b.network->getLastPlacementSeed());
    const Weights weightsA = weightsOf(placedA, a);
    EXPECT_NE(weightsA.firstWeights, weightsOf(placedB, b).firstWeights);

    TwoLayerNetwork again = buildNetwork("network_unseeded_again", a.network->getLastPlacementSeed());
    EXPECT_TRUE(weightsA == weightsOf(place(again), again));
}

// One stamp a GPU (what place allows), so this needs two GPUs.
TEST(NetworkSeed, EveryStampOfAPlacementStartsFromTheSameWeights) {
    int deviceCount = 0;
    if (cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount < 2) {
        GTEST_SKIP() << "Needs two GPUs: a placement has one stamp a GPU.";
    }
    for (std::optional<uint64_t> seed : {std::optional<uint64_t>{}, std::optional<uint64_t>{77}}) {
        TwoLayerNetwork n = buildNetwork(seed.has_value() ? "network_seed_stamps_seeded" : "network_seed_stamps_unseeded", seed);
        std::shared_ptr<Api::PlacedNetwork> placed = place(n, /*devices=*/{0, 1});
        ASSERT_GE(placed->getNumStamps(), 2u);
        EXPECT_TRUE(weightsOf(placed, n, 0) == weightsOf(placed, n, 1)) << (seed.has_value() ? "seeded" : "unseeded");
    }
}

TEST(NetworkSeed, SixteenBitWeightsAreReproducibleToo) {
    for (DataType dataType : {DataType::FP16, DataType::BF16}) {
        TwoLayerNetwork a = buildNetwork("network_seed_16_a", 99, dataType);
        TwoLayerNetwork b = buildNetwork("network_seed_16_b", 99, dataType);
        EXPECT_TRUE(weightsOf(place(a), a) == weightsOf(place(b), b));
    }
}

TEST(NetworkSeed, TheSeedIsInTheNetworkJson) {
    TwoLayerNetwork seeded = buildNetwork("network_seed_json", 5);
    EXPECT_EQ(seeded.network->architectureJson().at("seed").get<uint64_t>(), 5u);
    TwoLayerNetwork unseeded = buildNetwork("network_seed_json_unseeded", std::nullopt);
    EXPECT_FALSE(unseeded.network->architectureJson().contains("seed"));
}

// The seeded initializers' values depend on the seed and the element only: the same for any thread count, different
// for another seed, and from the right distribution.
TEST(NetworkSeed, SeededInitializersAreTheSameForAnyThreadCount) {
    Stream stream(gpuPlacement);
    const std::vector<uint64_t> dims = {600, 700};  // 420,000 elements: several threads' worth
    const uint64_t count = dims[0] * dims[1];
    struct Case {
        const char* name;
        std::function<std::shared_ptr<Impl::Initializer>()> make;
        double expectedMean;
        double expectedStd;
        double bound;  // values in [-bound, bound] (0: unbounded)
    };
    const double glorotUniformBound = std::sqrt(6.0 / (600.0 + 700.0));
    const std::vector<Case> cases = {
        {"uniform", [] { return std::make_shared<Impl::UniformRandom>(0.25f, -0.75f); }, -0.25, 1.0 / std::sqrt(12.0), 0.5},
        {"glorot uniform", [] { return std::make_shared<Impl::Glorot>(Impl::Glorot::Mode::UNIFORM); }, 0.0, glorotUniformBound / std::sqrt(3.0), glorotUniformBound},
        {"glorot normal", [] { return std::make_shared<Impl::Glorot>(Impl::Glorot::Mode::NORMAL); }, 0.0, std::sqrt(2.0 / 1300.0), 0.0},
    };
    for (const Case& c : cases) {
        std::vector<std::vector<float>> results;
        for (int threads : {1, 3, 8}) {
            for (uint64_t seed : {uint64_t{11}, uint64_t{12}}) {
                Impl::Tensor weights(gpuPlacement, Impl::TensorDescriptor(DataType::FP32, dims));
                std::shared_ptr<Impl::Initializer> initializer = c.make();
                initializer->compile(weights, 600, 700);
                initializer->setSeed(seed);
                omp_set_num_threads(threads);
                initializer->initialize(stream);
                Impl::Tensor host = weights.clone(cpuPlacement);
                host.copyFromAsync(weights, stream);
                stream.synchronize();
                results.emplace_back(host.getMemPtr<float>(), host.getMemPtr<float>() + count);
            }
        }
        // results: (1 thread, seed 11), (1, 12), (3, 11), (3, 12), (8, 11), (8, 12)
        EXPECT_EQ(results[0], results[2]) << c.name;
        EXPECT_EQ(results[0], results[4]) << c.name;
        EXPECT_EQ(results[1], results[3]) << c.name;
        EXPECT_NE(results[0], results[1]) << c.name;

        double sum = 0.0, sumSquares = 0.0;
        for (float v : results[0]) {
            sum += v;
            sumSquares += static_cast<double>(v) * v;
            if (c.bound > 0.0) {
                EXPECT_LE(std::fabs(v - (c.name[0] == 'u' ? -0.25 : 0.0)), c.bound + 1e-6) << c.name;
            }
        }
        const double mean = sum / count;
        const double std = std::sqrt(sumSquares / count - mean * mean);
        EXPECT_NEAR(mean, c.expectedMean, 5.0 * c.expectedStd / std::sqrt(static_cast<double>(count))) << c.name;
        EXPECT_NEAR(std, c.expectedStd, 0.01 * c.expectedStd) << c.name;
    }
    omp_set_num_threads(omp_get_num_procs());
}

// A training run places with its own seed (Network::setPlacementSeedOverride): it wins over the network's seed while
// set, is reported as the placement's seed, is not saved, and once cleared the network's seed is back.
TEST(NetworkSeed, APlacementSeedOverrideWinsWhileSetAndIsNotSaved) {
    TwoLayerNetwork seeded = buildNetwork("network_seed_override", 5);
    TwoLayerNetwork reference = buildNetwork("network_seed_override_reference", 777);
    const Weights referenceWeights = weightsOf(place(reference), reference);

    seeded.network->setPlacementSeedOverride(777);
    std::shared_ptr<Api::PlacedNetwork> overridden = place(seeded);
    EXPECT_EQ(seeded.network->getLastPlacementSeed(), std::optional<uint64_t>(777));
    EXPECT_TRUE(weightsOf(overridden, seeded) == referenceWeights);
    EXPECT_EQ(seeded.network->architectureJson().at("seed").get<uint64_t>(), 5u);
    EXPECT_EQ(seeded.network->getSeed(), std::optional<uint64_t>(5));

    seeded.network->setPlacementSeedOverride(std::nullopt);
    std::shared_ptr<Api::PlacedNetwork> again = place(seeded);
    EXPECT_EQ(seeded.network->getLastPlacementSeed(), std::optional<uint64_t>(5));
    TwoLayerNetwork five = buildNetwork("network_seed_override_five", 5);
    EXPECT_TRUE(weightsOf(again, seeded) == weightsOf(place(five), five));
}

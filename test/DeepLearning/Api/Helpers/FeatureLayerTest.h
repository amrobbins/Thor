#pragma once

// A layer of one feature input and one feature output, channels-last, against its definition: placed for training between
// two rivets, or for inference, and its values compared. For the layers that are an expression (Pooling, Upsample).

#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkOutput.h"
#include "test/DeepLearning/Api/Helpers/GradientRivet.h"

#include "cuda_bf16.h"
#include "cuda_fp16.h"
#include "gtest/gtest.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace Thor::FeatureLayerTest {

namespace Api = ::Thor;
namespace Impl = ::ThorImplementation;
using DataType = Impl::DataType;

inline const Impl::TensorPlacement cpuPlacement(Impl::TensorPlacement::MemDevices::CPU);

inline uint64_t tensorNumel(const Impl::Tensor& tensor) {
    uint64_t numel = 1;
    for (uint64_t d : tensor.getDimensions())
        numel *= d;
    return numel;
}

inline void writeCpuTensor(Impl::Tensor& tensor, const std::vector<float>& values) {
    ASSERT_EQ(tensor.getPlacement(), cpuPlacement);
    ASSERT_EQ(tensorNumel(tensor), values.size());
    switch (tensor.getDataType()) {
        case DataType::FP16: {
            auto* ptr = static_cast<half*>(tensor.getMemPtr());
            for (uint64_t i = 0; i < values.size(); ++i)
                ptr[i] = __float2half(values[i]);
            break;
        }
        case DataType::BF16: {
            auto* ptr = static_cast<__nv_bfloat16*>(tensor.getMemPtr());
            for (uint64_t i = 0; i < values.size(); ++i)
                ptr[i] = __float2bfloat16(values[i]);
            break;
        }
        case DataType::FP32: {
            auto* ptr = static_cast<float*>(tensor.getMemPtr());
            for (uint64_t i = 0; i < values.size(); ++i)
                ptr[i] = values[i];
            break;
        }
        default:
            FAIL() << "Unsupported tensor dtype in writeCpuTensor.";
    }
}

inline std::vector<float> readCpuTensor(const Impl::Tensor& tensor) {
    EXPECT_EQ(tensor.getPlacement(), cpuPlacement);
    std::vector<float> values(tensorNumel(tensor));
    switch (tensor.getDataType()) {
        case DataType::FP16: {
            const auto* ptr = static_cast<const half*>(tensor.getMemPtr());
            for (uint64_t i = 0; i < values.size(); ++i)
                values[i] = __half2float(ptr[i]);
            break;
        }
        case DataType::BF16: {
            const auto* ptr = static_cast<const __nv_bfloat16*>(tensor.getMemPtr());
            for (uint64_t i = 0; i < values.size(); ++i)
                values[i] = __bfloat162float(ptr[i]);
            break;
        }
        case DataType::FP32: {
            const auto* ptr = static_cast<const float*>(tensor.getMemPtr());
            for (uint64_t i = 0; i < values.size(); ++i)
                values[i] = ptr[i];
            break;
        }
        default:
            ADD_FAILURE() << "Unsupported tensor dtype in readCpuTensor.";
            break;
    }
    return values;
}

inline Impl::Tensor copyTensorToCpu(const Impl::Tensor& tensor, Stream& stream) {
    Impl::Tensor cpuTensor = tensor.clone(cpuPlacement);
    cpuTensor.copyFromAsync(tensor, stream);
    Event copied = stream.putEvent();
    copied.synchronize();
    return cpuTensor;
}

inline void expectAllClose(const std::vector<float>& actual, const std::vector<float>& expected, float atol, float rtol, const std::string& what) {
    ASSERT_EQ(actual.size(), expected.size()) << what;
    uint64_t reported = 0;
    for (uint64_t i = 0; i < actual.size(); ++i) {
        const float diff = std::fabs(actual[i] - expected[i]);
        const float tol = atol + rtol * std::fabs(expected[i]);
        if (diff <= tol || reported++ >= 5)
            continue;
        ADD_FAILURE() << what << " mismatch at index " << i << ": actual=" << actual[i] << ", expected=" << expected[i];
    }
    EXPECT_EQ(reported, 0u) << what;
}

// Eighths between -2 and 2 in no pattern a wrong index would reproduce: exact in every float type here, with the equal
// values among them that a maximum's first-in-row-order rule is about.
inline std::vector<float> eighths(uint64_t count, uint64_t seed) {
    std::vector<float> values(count);
    uint64_t state = seed * 0x9E3779B97F4A7C15ull + 0x2545F4914F6CDD1Dull;
    for (uint64_t i = 0; i < count; ++i) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        values[i] = static_cast<float>(static_cast<int64_t>((state >> 33) % 33) - 16) / 8.0f;
    }
    return values;
}

// What a type's rounding of an average or of a sum of gradients may be off the definition by.
inline float toleranceOf(DataType dataType) { return dataType == DataType::FP32 ? 1e-5f : dataType == DataType::FP16 ? 2e-3f : 1.6e-2f; }

inline std::filesystem::path makeUniqueTestArchiveDir(const std::string& testName) {
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    std::filesystem::path dir = std::filesystem::temp_directory_path() / (testName + "_" + std::to_string(now));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    return dir;
}

template <typename LayerT>
std::shared_ptr<LayerT> findOnlyLayerOfType(Api::Network& network) {
    std::shared_ptr<LayerT> found;
    uint32_t count = 0;
    for (uint32_t i = 0; i < network.getNumLayers(); ++i) {
        std::shared_ptr<LayerT> candidate = std::dynamic_pointer_cast<LayerT>(network.getLayer(i));
        if (candidate != nullptr) {
            found = candidate;
            ++count;
        }
    }
    EXPECT_EQ(count, 1u);
    return found;
}

inline std::vector<float> runForward(Impl::NetworkInput& physicalInput, Impl::NetworkOutput& physicalOutput, Impl::Tensor& featureInHost, uint32_t batchSize) {
    physicalInput.forward(featureInHost, false, batchSize);
    Event featureOutReadyEvent = physicalOutput.getOutputReadyEvent();
    featureOutReadyEvent.synchronize();
    return readCpuTensor(physicalOutput.getFeatureOutput().value());
}

// What a layer is built as: its id and its output.
struct Built {
    uint64_t id = 0;
    Api::Tensor output;
};

// A layer over `batch` examples of a [spatial..., C] input.
struct Case {
    std::string name;
    uint64_t batch = 0;
    std::vector<uint64_t> input, output;  // without the batch
    std::function<Built(Api::Network&, Api::Tensor)> build;
};

// Values, and how far the layer's may be from them, both ways, absolutely and relatively: 0 is the same bits.
struct Expected {
    std::vector<float> x, dy, y, dx;
    float forwardTolerance = 0.0f, backwardTolerance = 0.0f;
};

inline std::vector<uint64_t> batched(uint64_t batch, const std::vector<uint64_t>& dims) {
    std::vector<uint64_t> placed = {batch};
    placed.insert(placed.end(), dims.begin(), dims.end());
    return placed;
}

inline Impl::Tensor hostInput(const Case& c, DataType dataType, const std::vector<float>& x) {
    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(dataType, batched(c.batch, c.input)));
    writeCpuTensor(featureInHost, x);
    return featureInHost;
}

inline std::string traceOf(const Case& c, DataType dataType) { return c.name + ", " + Impl::TensorDescriptor::getElementTypeName(dataType); }

// The layer placed for training: its forward, then a backward pass's input gradient.
inline void expectTrains(const Case& c, DataType dataType, const Expected& expected) {
    SCOPED_TRACE(traceOf(c, dataType));
    const uint32_t batchSize = static_cast<uint32_t>(c.batch);
    Api::Network network("featureLayerTrains");
    Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions(c.input).dataType(dataType).build();
    Api::GradientRivet inputRivet = Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
    const Built layer = c.build(network, inputRivet.getFeatureOutput().value());
    ASSERT_EQ(layer.output.getDimensions(), c.output);
    ASSERT_EQ(layer.output.getDataType(), dataType);
    Api::GradientRivet outputRivet = Api::GradientRivet::Builder().network(network).tensor(layer.output).build();
    Api::NetworkOutput output =
        Api::NetworkOutput::Builder().network(network).name("output").inputTensor(outputRivet.getFeatureOutput().value()).dataType(dataType).build();

    std::shared_ptr<Api::PlacedNetwork> placedNetwork = network.place(batchSize, /*inferenceOnly=*/false);
    ASSERT_NE(placedNetwork, nullptr);
    Impl::StampedNetwork& stampedNetwork = placedNetwork->getStampedNetwork(0);
    auto physicalInput = std::dynamic_pointer_cast<Impl::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(input.getId()));
    auto physicalOutput = std::dynamic_pointer_cast<Impl::NetworkOutput>(stampedNetwork.getPhysicalLayerFromApiLayer(output.getId()));
    // The layer is an expression.
    auto physicalLayer = std::dynamic_pointer_cast<Impl::CustomLayer>(stampedNetwork.getPhysicalLayerFromApiLayer(layer.id));
    ASSERT_NE(physicalInput, nullptr);
    ASSERT_NE(physicalOutput, nullptr);
    ASSERT_NE(physicalLayer, nullptr);
    Stream stream = physicalLayer->getStreams()[0];

    Impl::Tensor featureInHost = hostInput(c, dataType, expected.x);
    const std::vector<float> actualForward = runForward(*physicalInput, *physicalOutput, featureInHost, batchSize);
    expectAllClose(actualForward, expected.y, expected.forwardTolerance, expected.forwardTolerance, "feature out");

    ASSERT_GT(physicalLayer->getErrorInputs().size(), 0u);
    ASSERT_TRUE(physicalLayer->getErrorInputs()[0].has_value());
    ASSERT_GT(physicalLayer->getErrorOutputs().size(), 0u);
    ASSERT_TRUE(physicalLayer->getErrorOutputs()[0].has_value());
    Impl::Tensor errorInput = physicalLayer->getErrorInputs()[0].value();
    Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
    writeCpuTensor(errorInputHost, expected.dy);
    errorInput.copyFromAsync(errorInputHost, stream);
    physicalLayer->backward(errorInput, batchSize);

    Impl::Tensor errorOutputHost = copyTensorToCpu(physicalLayer->getErrorOutputs()[0].value(), stream);
    stream.synchronize();
    expectAllClose(readCpuTensor(errorOutputHost), expected.dx, expected.backwardTolerance, expected.backwardTolerance, "error out");
}

// A network of an input, the layer and an output, placed for inference: its output is expected.y of expected.x.
inline void expectNetworkInfers(Api::Network& network,
                                uint64_t inputId,
                                uint64_t layerId,
                                uint64_t outputId,
                                const Case& c,
                                DataType dataType,
                                const Expected& expected) {
    const uint32_t batchSize = static_cast<uint32_t>(c.batch);
    std::shared_ptr<Api::PlacedNetwork> placedNetwork = network.place(batchSize, /*inferenceOnly=*/true);
    ASSERT_NE(placedNetwork, nullptr);
    Impl::StampedNetwork& stampedNetwork = placedNetwork->getStampedNetwork(0);
    auto physicalInput = std::dynamic_pointer_cast<Impl::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(inputId));
    auto physicalOutput = std::dynamic_pointer_cast<Impl::NetworkOutput>(stampedNetwork.getPhysicalLayerFromApiLayer(outputId));
    ASSERT_NE(physicalInput, nullptr);
    ASSERT_NE(physicalOutput, nullptr);
    ASSERT_NE(std::dynamic_pointer_cast<Impl::CustomLayer>(stampedNetwork.getPhysicalLayerFromApiLayer(layerId)), nullptr);
    ASSERT_EQ(physicalOutput->getFeatureOutput().value().getDimensions(), batched(c.batch, c.output));
    Impl::Tensor featureInHost = hostInput(c, dataType, expected.x);
    expectAllClose(
        runForward(*physicalInput, *physicalOutput, featureInHost, batchSize), expected.y, expected.forwardTolerance, expected.forwardTolerance, "feature out");
}

// The layer placed for inference.
inline void expectInfers(const Case& c, DataType dataType, const Expected& expected) {
    SCOPED_TRACE(traceOf(c, dataType) + ", inference");
    Api::Network network("featureLayerInfers");
    Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions(c.input).dataType(dataType).build();
    const Built layer = c.build(network, input.getFeatureOutput().value());
    Api::NetworkOutput output = Api::NetworkOutput::Builder().network(network).name("output").inputTensor(layer.output).dataType(dataType).build();
    expectNetworkInfers(network, input.getId(), layer.id, output.getId(), c, dataType, expected);
}

// The layer saved in a network and loaded: `check` gets the loaded layer and the saved one's record, and the loaded network
// infers as the saved one is expected to.
template <typename LayerT>
void expectLoads(const Case& c, DataType dataType, const Expected& expected, const std::function<void(const LayerT&, const nlohmann::json&)>& check) {
    SCOPED_TRACE(traceOf(c, dataType) + ", loaded");
    const std::filesystem::path archiveDir = makeUniqueTestArchiveDir("feature_layer_round_trip");
    try {
        Api::Network network("feature_layer_round_trip");
        Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions(c.input).dataType(dataType).build();
        const Built layer = c.build(network, input.getFeatureOutput().value());
        (void)Api::NetworkOutput::Builder().network(network).name("output").inputTensor(layer.output).dataType(dataType).build();
        const nlohmann::json record = findOnlyLayerOfType<LayerT>(network)->architectureJson();
        network.save(archiveDir.string(), true);

        Api::Network loadedNetwork("feature_layer_round_trip");
        loadedNetwork.load(archiveDir.string());
        std::shared_ptr<Api::NetworkInput> loadedInput = findOnlyLayerOfType<Api::NetworkInput>(loadedNetwork);
        std::shared_ptr<LayerT> loadedLayer = findOnlyLayerOfType<LayerT>(loadedNetwork);
        std::shared_ptr<Api::NetworkOutput> loadedOutput = findOnlyLayerOfType<Api::NetworkOutput>(loadedNetwork);
        ASSERT_NE(loadedInput, nullptr);
        ASSERT_NE(loadedLayer, nullptr);
        ASSERT_NE(loadedOutput, nullptr);
        EXPECT_EQ(loadedLayer->getFeatureOutput().value().getDimensions(), c.output);
        EXPECT_EQ(loadedLayer->getFeatureOutput().value().getDataType(), dataType);
        check(*loadedLayer, record);
        expectNetworkInfers(loadedNetwork, loadedInput->getId(), loadedLayer->getId(), loadedOutput->getId(), c, dataType, expected);
    } catch (...) {
        std::filesystem::remove_all(archiveDir);
        throw;
    }
    std::filesystem::remove_all(archiveDir);
}

}  // namespace Thor::FeatureLayerTest

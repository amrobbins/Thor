#include "DeepLearning/Api/Initializers/UniformRandom.h"
#include "DeepLearning/Api/Layers/Learning/Convolution2d.h"
#include "DeepLearning/Api/Layers/Learning/FullyConnected.h"
#include "DeepLearning/Api/Layers/Utility/BatchNormalization.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Optimizers/Adafactor.h"
#include "DeepLearning/Api/Optimizers/Adam.h"
#include "DeepLearning/Api/Optimizers/Muon.h"
#include "DeepLearning/Api/Optimizers/RMSprop.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Api/Training/PhaseGraphConnector.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/NeuralNetwork/BatchNormalization.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Adam.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Optimizer.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Implementation/Parameter/PhysicalParameter.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/Stream.h"

#include "cuda_bf16.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace Api = Thor;
namespace Impl = ThorImplementation;

namespace {

constexpr uint32_t kBatchSize = 2;
constexpr uint32_t kNumInputFeatures = 2;
constexpr uint32_t kNumOutputFeatures = 3;
constexpr Impl::DataType kDataType = Impl::DataType::FP32;

Impl::TensorPlacement cpuPlacement(Impl::TensorPlacement::MemDevices::CPU);

uint64_t tensorNumel(const Impl::Tensor& tensor) {
    uint64_t numel = 1;
    for (uint64_t dim : tensor.getDimensions()) {
        numel *= dim;
    }
    return numel;
}

void writeCpuTensor(Impl::Tensor& tensor, const std::vector<float>& values) {
    ASSERT_EQ(tensor.getPlacement(), cpuPlacement);
    ASSERT_EQ(tensorNumel(tensor), values.size());

    switch (tensor.getDataType()) {
        case Impl::DataType::BF16: {
            auto* ptr = static_cast<__nv_bfloat16*>(tensor.getMemPtr());
            for (uint64_t i = 0; i < values.size(); ++i) {
                ptr[i] = __float2bfloat16(values[i]);
            }
            break;
        }
        case Impl::DataType::FP32: {
            float* ptr = static_cast<float*>(tensor.getMemPtr());
            for (uint64_t i = 0; i < values.size(); ++i) {
                ptr[i] = values[i];
            }
            break;
        }
        default:
            FAIL() << "Unsupported tensor dtype in PlacedNetworkArtifactHandoffTest::writeCpuTensor.";
    }
}

std::vector<float> readCpuTensor(const Impl::Tensor& tensor) {
    EXPECT_EQ(tensor.getPlacement(), cpuPlacement);

    std::vector<float> values(tensorNumel(tensor));
    switch (tensor.getDataType()) {
        case Impl::DataType::BF16: {
            const auto* ptr = static_cast<const __nv_bfloat16*>(tensor.getMemPtr());
            for (uint64_t i = 0; i < values.size(); ++i) {
                values[i] = __bfloat162float(ptr[i]);
            }
            break;
        }
        case Impl::DataType::FP32: {
            const float* ptr = static_cast<const float*>(tensor.getMemPtr());
            for (uint64_t i = 0; i < values.size(); ++i) {
                values[i] = ptr[i];
            }
            break;
        }
        default:
            ADD_FAILURE() << "Unsupported tensor dtype in PlacedNetworkArtifactHandoffTest::readCpuTensor.";
    }
    return values;
}

void setDeviceTensor(Impl::Tensor destination, const std::vector<float>& values, Stream& stream) {
    Impl::Tensor cpuTensor = destination.clone(cpuPlacement);
    writeCpuTensor(cpuTensor, values);
    destination.copyFromAsync(cpuTensor, stream);
}

std::vector<float> readDeviceTensor(Impl::Tensor source, Stream& stream) {
    Impl::Tensor cpuTensor = source.clone(cpuPlacement);
    cpuTensor.copyFromAsync(source, stream);
    Event copied = stream.putEvent();
    copied.synchronize();
    return readCpuTensor(cpuTensor);
}

std::vector<uint8_t> readDeviceTensorBytes(Impl::Tensor source, Stream& stream) {
    Impl::Tensor cpuTensor = source.clone(cpuPlacement);
    cpuTensor.copyFromAsync(source, stream);
    Event copied = stream.putEvent();
    copied.synchronize();

    std::vector<uint8_t> bytes(cpuTensor.getArraySizeInBytes());
    std::memcpy(bytes.data(), cpuTensor.getMemPtr(), bytes.size());
    return bytes;
}

void expectAllClose(const std::vector<float>& actual,
                    const std::vector<float>& expected,
                    const std::string& context,
                    float absoluteTolerance = 1e-5f) {
    ASSERT_EQ(actual.size(), expected.size()) << context;
    for (uint64_t i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], absoluteTolerance) << context << " mismatch at index " << i;
    }
}

std::filesystem::path makeUniqueTestArchiveDir(const std::string& testName) {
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

std::shared_ptr<Api::Network> buildFullyConnectedPhaseNetwork(const std::string& networkName,
                                                              bool attachAdamOptimizers = true,
                                                              Impl::DataType inputDataType = kDataType,
                                                              Impl::DataType weightsDataType = kDataType,
                                                              Impl::DataType computeDataType = kDataType,
                                                              uint32_t numOutputFeatures = kNumOutputFeatures,
                                                              std::optional<Impl::DataType> adamStateDataType = std::nullopt,
                                                              std::function<std::shared_ptr<Api::Optimizer>(float alpha)> makeOptimizer = {}) {
    auto network = std::make_shared<Api::Network>(networkName);
    Api::NetworkInput input = Api::NetworkInput::Builder()
                                  .network(*network)
                                  .name("features")
                                  .dimensions({kNumInputFeatures})
                                  .dataType(inputDataType)
                                  .build();

    Api::FullyConnected::Builder fcBuilder = Api::FullyConnected::Builder()
                                                 .network(*network)
                                                 .featureInput(input.getFeatureOutput().value())
                                                 .numOutputFeatures(numOutputFeatures)
                                                 .hasBias(true)
                                                 .weightsDataType(weightsDataType)
                                                 .computeDataType(computeDataType)
                                                 .outputDataType(kDataType)
                                                 .weightsInitializer(Api::UniformRandom::Builder().minValue(-0.01f).maxValue(0.01f).build())
                                                 .biasInitializer(Api::UniformRandom::Builder().minValue(-0.01f).maxValue(0.01f).build())
                                                 .noActivation();
    if (attachAdamOptimizers && makeOptimizer) {
        fcBuilder.weightsOptimizer(makeOptimizer(0.002f));
        fcBuilder.biasesOptimizer(makeOptimizer(0.003f));
    } else if (attachAdamOptimizers) {
        fcBuilder.weightsOptimizer(Api::Adam::Builder().alpha(0.002f).stateDataType(adamStateDataType).build());
        fcBuilder.biasesOptimizer(Api::Adam::Builder().alpha(0.003f).stateDataType(adamStateDataType).build());
    }

    Api::FullyConnected fc = fcBuilder.build();
    Api::NetworkOutput::Builder()
        .network(*network)
        .name("prediction")
        .inputTensor(fc.getFeatureOutput().value())
        .dataType(kDataType)
        .build();
    return network;
}

struct PlacedFcGraph {
    std::shared_ptr<Api::Network> network;
    std::shared_ptr<Api::PlacedNetwork> placed;
    std::shared_ptr<Api::FullyConnected> apiFc;
    std::shared_ptr<Impl::NetworkInput> physicalInput;
    std::shared_ptr<Impl::NetworkOutput> physicalOutput;
    std::shared_ptr<Impl::CustomLayer> physicalFc;
};

PlacedFcGraph placeNetworkWithSingleFc(std::shared_ptr<Api::Network> network) {
    std::shared_ptr<Api::PlacedNetwork> placed = network->place(kBatchSize,
                                                                /*inferenceOnly=*/false,
                                                                std::vector<int32_t>{0},
                                                                /*forcedNumStampsPerGpu=*/1);
    EXPECT_NE(placed, nullptr);

    std::shared_ptr<Api::FullyConnected> apiFc = findOnlyLayerOfType<Api::FullyConnected>(*network);
    EXPECT_NE(apiFc, nullptr);
    std::shared_ptr<Api::NetworkInput> apiInput = findOnlyLayerOfType<Api::NetworkInput>(*network);
    std::shared_ptr<Api::NetworkOutput> apiOutput = findOnlyLayerOfType<Api::NetworkOutput>(*network);
    EXPECT_NE(apiInput, nullptr);
    EXPECT_NE(apiOutput, nullptr);
    std::shared_ptr<Impl::NetworkInput> physicalInput =
        std::dynamic_pointer_cast<Impl::NetworkInput>(placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(apiInput->getId()));
    std::shared_ptr<Impl::NetworkOutput> physicalOutput =
        std::dynamic_pointer_cast<Impl::NetworkOutput>(placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(apiOutput->getId()));
    std::shared_ptr<Impl::CustomLayer> physicalFc =
        std::dynamic_pointer_cast<Impl::CustomLayer>(placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(apiFc->getId()));
    EXPECT_NE(physicalInput, nullptr);
    EXPECT_NE(physicalOutput, nullptr);
    EXPECT_NE(physicalFc, nullptr);
    return PlacedFcGraph{std::move(network),
                         std::move(placed),
                         std::move(apiFc),
                         std::move(physicalInput),
                         std::move(physicalOutput),
                         std::move(physicalFc)};
}

PlacedFcGraph placeComposedFcGraph(const std::string& composedNetworkName, const std::shared_ptr<Api::Network>& phaseNetwork) {
    Api::PhaseGraphComposeOptions options;
    options.networkName = composedNetworkName;
    options.inferenceOnly = false;
    options.exposePhaseOutputsAsNetworkOutputs = true;
    Api::ComposedPhaseGraph graph = Api::buildComposedPhaseGraphByName(
        std::vector<Api::PhaseGraphNetworkSpec>{{"forecast_phase", phaseNetwork, true}}, options);
    return placeNetworkWithSingleFc(graph.network);
}


std::shared_ptr<Api::Network> buildBf16Convolution2dPhaseNetwork(const std::string& networkName) {
    auto network = std::make_shared<Api::Network>(networkName);
    Api::NetworkInput input = Api::NetworkInput::Builder()
                                  .network(*network)
                                  .name("features")
                                  .dimensions({2, 2, 1})
                                  .dataType(Impl::DataType::BF16)
                                  .build();
    Api::Convolution2d convolution = Api::Convolution2d::Builder()
                                         .network(*network)
                                         .featureInput(input.getFeatureOutput().value())
                                         .numOutputChannels(1)
                                         .filterHeight(1)
                                         .filterWidth(1)
                                         .hasBias(true)
                                         .weightsOptimizer(Api::Adam::Builder().alpha(0.002f).build())
                                         .biasesOptimizer(Api::Adam::Builder().alpha(0.003f).build())
                                         .noActivation()
                                         .build();
    Api::NetworkOutput::Builder()
        .network(*network)
        .name("prediction")
        .inputTensor(convolution.getFeatureOutput().value())
        .dataType(Impl::DataType::BF16)
        .build();
    return network;
}

struct PlacedConvolution2dGraph {
    std::shared_ptr<Api::Network> network;
    std::shared_ptr<Api::PlacedNetwork> placed;
    std::shared_ptr<Impl::NetworkInput> physicalInput;
    std::shared_ptr<Impl::NetworkOutput> physicalOutput;
    std::shared_ptr<Impl::CustomLayer> physicalConvolution;
};

PlacedConvolution2dGraph placeComposedConvolution2dGraph(const std::string& composedNetworkName,
                                                         const std::shared_ptr<Api::Network>& phaseNetwork) {
    Api::PhaseGraphComposeOptions options;
    options.networkName = composedNetworkName;
    options.inferenceOnly = false;
    options.exposePhaseOutputsAsNetworkOutputs = true;
    Api::ComposedPhaseGraph graph = Api::buildComposedPhaseGraphByName(
        std::vector<Api::PhaseGraphNetworkSpec>{{"forecast_phase", phaseNetwork, true}}, options);

    std::shared_ptr<Api::PlacedNetwork> placed = graph.network->place(kBatchSize,
                                                                      /*inferenceOnly=*/false,
                                                                      std::vector<int32_t>{0},
                                                                      /*forcedNumStampsPerGpu=*/1);
    EXPECT_NE(placed, nullptr);

    auto apiInput = findOnlyLayerOfType<Api::NetworkInput>(*graph.network);
    auto apiOutput = findOnlyLayerOfType<Api::NetworkOutput>(*graph.network);
    auto apiConvolution = findOnlyLayerOfType<Api::Convolution2d>(*graph.network);
    EXPECT_NE(apiInput, nullptr);
    EXPECT_NE(apiOutput, nullptr);
    EXPECT_NE(apiConvolution, nullptr);

    auto physicalInput = std::dynamic_pointer_cast<Impl::NetworkInput>(
        placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(apiInput->getId()));
    auto physicalOutput = std::dynamic_pointer_cast<Impl::NetworkOutput>(
        placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(apiOutput->getId()));
    auto physicalConvolution = std::dynamic_pointer_cast<Impl::CustomLayer>(
        placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(apiConvolution->getId()));
    EXPECT_NE(physicalInput, nullptr);
    EXPECT_NE(physicalOutput, nullptr);
    EXPECT_NE(physicalConvolution, nullptr);

    return PlacedConvolution2dGraph{
        std::move(graph.network), std::move(placed), std::move(physicalInput), std::move(physicalOutput), std::move(physicalConvolution)};
}

std::vector<float> runForward(PlacedConvolution2dGraph& graph, const std::vector<float>& inputValues) {
    Impl::Tensor input(cpuPlacement, Impl::TensorDescriptor(Impl::DataType::BF16, {kBatchSize, 2, 2, 1}));
    writeCpuTensor(input, inputValues);
    graph.physicalInput->forward(input, false, kBatchSize);
    Event ready = graph.physicalOutput->getOutputReadyEvent();
    ready.synchronize();
    return readCpuTensor(graph.physicalOutput->getFeatureOutput().value());
}

void expectRuntimeErrorContains(const std::function<void()>& fn, const std::string& expectedFragment) {
    try {
        fn();
        FAIL() << "Expected std::runtime_error containing: " << expectedFragment;
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find(expectedFragment), std::string::npos) << "Actual error: " << error.what();
    } catch (...) {
        FAIL() << "Expected std::runtime_error containing: " << expectedFragment;
    }
}

std::vector<float> fullyConnectedReference(const std::vector<float>& input,
                                           const std::vector<float>& weights,
                                           const std::vector<float>& biases) {
    std::vector<float> output(kBatchSize * kNumOutputFeatures, 0.0f);
    for (uint64_t batch = 0; batch < kBatchSize; ++batch) {
        for (uint64_t out = 0; out < kNumOutputFeatures; ++out) {
            float value = biases[out];
            for (uint64_t in = 0; in < kNumInputFeatures; ++in) {
                value += input[batch * kNumInputFeatures + in] * weights[in * kNumOutputFeatures + out];
            }
            output[batch * kNumOutputFeatures + out] = value;
        }
    }
    return output;
}

std::vector<float> runForward(PlacedFcGraph& graph, const std::vector<float>& inputValues) {
    if (!graph.physicalInput->getFeatureOutput().has_value()) {
        throw std::runtime_error("Placed fully connected graph is missing the physical network input tensor.");
    }
    const Impl::DataType inputDataType = graph.physicalInput->getFeatureOutput()->getDataType();
    Impl::Tensor input(cpuPlacement, Impl::TensorDescriptor(inputDataType, {kBatchSize, kNumInputFeatures}));
    writeCpuTensor(input, inputValues);
    graph.physicalInput->forward(input, false, kBatchSize);
    Event ready = graph.physicalOutput->getOutputReadyEvent();
    ready.synchronize();
    return readCpuTensor(graph.physicalOutput->getFeatureOutput().value());
}

}  // namespace

TEST(PlacedNetworkArtifactHandoff, DirectArtifactLoadRestoresCloneSourceMatchedParameterAndOptimizerState) {
    const std::vector<float> weightValues = {0.25f, -0.5f, 1.25f, 0.75f, -1.5f, 2.0f};
    const std::vector<float> biasValues = {0.5f, -1.0f, 1.5f};
    const std::vector<float> weightsMValues = {0.01f, 0.02f, -0.03f, 0.04f, -0.05f, 0.06f};
    const std::vector<float> weightsVValues = {0.11f, 0.12f, 0.13f, 0.14f, 0.15f, 0.16f};

    const std::filesystem::path archiveDir = makeUniqueTestArchiveDir("direct_clone_handoff_positive");
    try {
        std::shared_ptr<Api::Network> phaseNetwork = buildFullyConnectedPhaseNetwork("direct_clone_handoff_phase");
        PlacedFcGraph source = placeComposedFcGraph("direct_clone_handoff_source", phaseNetwork);
        Stream sourceStream = source.physicalFc->getStreams()[0];

        std::shared_ptr<Impl::PhysicalParameter> sourceWeights = source.physicalFc->getParameter("weights");
        std::shared_ptr<Impl::PhysicalParameter> sourceBiases = source.physicalFc->getParameter("biases");
        ASSERT_NE(sourceWeights, nullptr);
        ASSERT_NE(sourceBiases, nullptr);
        ASSERT_TRUE(sourceWeights->getStorage().has_value());
        ASSERT_TRUE(sourceBiases->getStorage().has_value());
        ASSERT_NE(sourceWeights->getOptimizer(), nullptr);
        ASSERT_TRUE(sourceWeights->getOptimizer()->isCompiled());
        std::shared_ptr<Impl::Adam> sourceWeightsAdam = std::dynamic_pointer_cast<Impl::Adam>(sourceWeights->getOptimizer());
        ASSERT_NE(sourceWeightsAdam, nullptr);
        sourceWeightsAdam->setT(17.0f);

        setDeviceTensor(sourceWeights->getStorage().value(), weightValues, sourceStream);
        setDeviceTensor(sourceBiases->getStorage().value(), biasValues, sourceStream);
        setDeviceTensor(sourceWeights->getOptimizer()->getOptimizerParameterTensor("m"), weightsMValues, sourceStream);
        setDeviceTensor(sourceWeights->getOptimizer()->getOptimizerParameterTensor("v"), weightsVValues, sourceStream);
        sourceStream.synchronize();
        source.placed->save(archiveDir.string(), /*overwrite=*/true, /*saveOptimizerState=*/true);

        PlacedFcGraph destination = placeComposedFcGraph("direct_clone_handoff_destination", phaseNetwork);
        destination.placed->loadMatchingTrainingStateFromArtifact(archiveDir.string(), source.network->getNetworkName());
        Stream destinationStream = destination.physicalFc->getStreams()[0];

        std::shared_ptr<Impl::PhysicalParameter> destinationWeights = destination.physicalFc->getParameter("weights");
        std::shared_ptr<Impl::PhysicalParameter> destinationBiases = destination.physicalFc->getParameter("biases");
        ASSERT_NE(destinationWeights, nullptr);
        ASSERT_NE(destinationBiases, nullptr);
        ASSERT_TRUE(destinationWeights->getStorage().has_value());
        ASSERT_TRUE(destinationBiases->getStorage().has_value());
        ASSERT_NE(destinationWeights->getOptimizer(), nullptr);
        ASSERT_TRUE(destinationWeights->getOptimizer()->isCompiled());
        std::shared_ptr<Impl::Adam> destinationWeightsAdam = std::dynamic_pointer_cast<Impl::Adam>(destinationWeights->getOptimizer());
        ASSERT_NE(destinationWeightsAdam, nullptr);
        EXPECT_FLOAT_EQ(destinationWeightsAdam->getT(), 17.0f);

        expectAllClose(readDeviceTensor(destinationWeights->getStorage().value(), destinationStream), weightValues, "weights");
        expectAllClose(readDeviceTensor(destinationBiases->getStorage().value(), destinationStream), biasValues, "biases");
        expectAllClose(readDeviceTensor(destinationWeights->getOptimizer()->getOptimizerParameterTensor("m"), destinationStream),
                       weightsMValues,
                       "weights Adam m");
        expectAllClose(readDeviceTensor(destinationWeights->getOptimizer()->getOptimizerParameterTensor("v"), destinationStream),
                       weightsVValues,
                       "weights Adam v");
    } catch (...) {
        std::filesystem::remove_all(archiveDir);
        throw;
    }
    std::filesystem::remove_all(archiveDir);
}

TEST(PlacedNetworkArtifactHandoff, MatchingArtifactLoadRestoresBf16WeightBytesAndExecution) {
    const std::vector<float> inputValues = {1.0f, -2.0f, 3.0f, 0.5f};
    const std::vector<float> weightValues = {0.5f, -1.0f, 0.25f, 2.0f, -0.5f, 0.75f};
    const std::vector<float> biasValues = {0.25f, -0.5f, 1.0f};
    const std::vector<float> expected = fullyConnectedReference(inputValues, weightValues, biasValues);

    const std::filesystem::path archiveDir = makeUniqueTestArchiveDir("direct_clone_handoff_bf16");
    try {
        std::shared_ptr<Api::Network> phaseNetwork = buildFullyConnectedPhaseNetwork(
            "direct_clone_handoff_bf16_phase",
            /*attachAdamOptimizers=*/true,
            /*inputDataType=*/Impl::DataType::BF16,
            /*weightsDataType=*/Impl::DataType::BF16,
            /*computeDataType=*/Impl::DataType::BF16);
        PlacedFcGraph source = placeComposedFcGraph("direct_clone_handoff_bf16_source", phaseNetwork);
        ASSERT_NE(source.apiFc, nullptr);
        EXPECT_EQ(source.apiFc->getWeightsDataType(), Impl::DataType::BF16);
        EXPECT_EQ(source.apiFc->getComputeDataType(), Impl::DataType::BF16);
        EXPECT_EQ(source.apiFc->getOutputDataType(), Impl::DataType::FP32);
        Stream sourceStream = source.physicalFc->getStreams()[0];

        std::shared_ptr<Impl::PhysicalParameter> sourceWeights = source.physicalFc->getParameter("weights");
        std::shared_ptr<Impl::PhysicalParameter> sourceBiases = source.physicalFc->getParameter("biases");
        ASSERT_NE(sourceWeights, nullptr);
        ASSERT_NE(sourceBiases, nullptr);
        ASSERT_TRUE(sourceWeights->getStorage().has_value());
        ASSERT_TRUE(sourceBiases->getStorage().has_value());
        ASSERT_EQ(sourceWeights->getStorage()->getDataType(), Impl::DataType::BF16);
        ASSERT_EQ(sourceBiases->getStorage()->getDataType(), Impl::DataType::FP32);

        setDeviceTensor(sourceWeights->getStorage().value(), weightValues, sourceStream);
        setDeviceTensor(sourceBiases->getStorage().value(), biasValues, sourceStream);
        sourceStream.synchronize();
        const std::vector<uint8_t> sourceWeightBytes = readDeviceTensorBytes(sourceWeights->getStorage().value(), sourceStream);
        const std::vector<uint8_t> sourceBiasBytes = readDeviceTensorBytes(sourceBiases->getStorage().value(), sourceStream);
        const std::vector<float> sourceOutput = runForward(source, inputValues);
        expectAllClose(sourceOutput, expected, "source BF16 output", 6e-2f);
        source.placed->save(archiveDir.string(), /*overwrite=*/true, /*saveOptimizerState=*/false);

        PlacedFcGraph destination = placeComposedFcGraph("direct_clone_handoff_bf16_destination", phaseNetwork);
        destination.placed->loadMatchingTrainingStateFromArtifact(archiveDir.string(), source.network->getNetworkName());
        Stream destinationStream = destination.physicalFc->getStreams()[0];

        std::shared_ptr<Impl::PhysicalParameter> destinationWeights = destination.physicalFc->getParameter("weights");
        std::shared_ptr<Impl::PhysicalParameter> destinationBiases = destination.physicalFc->getParameter("biases");
        ASSERT_NE(destinationWeights, nullptr);
        ASSERT_NE(destinationBiases, nullptr);
        ASSERT_TRUE(destinationWeights->getStorage().has_value());
        ASSERT_TRUE(destinationBiases->getStorage().has_value());
        EXPECT_EQ(readDeviceTensorBytes(destinationWeights->getStorage().value(), destinationStream), sourceWeightBytes);
        EXPECT_EQ(readDeviceTensorBytes(destinationBiases->getStorage().value(), destinationStream), sourceBiasBytes);

        const std::vector<float> actual = runForward(destination, inputValues);
        expectAllClose(actual, sourceOutput, "matching-state BF16 round-trip output", 6e-2f);
        expectAllClose(actual, expected, "matching-state BF16 output", 6e-2f);
    } catch (...) {
        std::filesystem::remove_all(archiveDir);
        throw;
    }
    std::filesystem::remove_all(archiveDir);
}


TEST(PlacedNetworkArtifactHandoff, MatchingArtifactLoadRestoresBf16ConvolutionFilterBytesAndExecution) {
    const std::vector<float> inputValues = {1.0f, -2.0f, 0.5f, 3.0f, -0.25f, 4.0f, 2.0f, -1.0f};
    const std::vector<float> weightValues = {1.5f};
    const std::vector<float> biasValues = {-0.25f};
    const std::filesystem::path archiveDir = makeUniqueTestArchiveDir("direct_clone_handoff_bf16_convolution2d");

    try {
        std::shared_ptr<Api::Network> phaseNetwork =
            buildBf16Convolution2dPhaseNetwork("direct_clone_handoff_bf16_convolution2d_phase");
        PlacedConvolution2dGraph source =
            placeComposedConvolution2dGraph("direct_clone_handoff_bf16_convolution2d_source", phaseNetwork);
        Stream sourceStream = source.physicalConvolution->getStreams()[0];
        auto sourceWeights = source.physicalConvolution->getParameter("weights");
        auto sourceBiases = source.physicalConvolution->getParameter("biases");
        ASSERT_NE(sourceWeights, nullptr);
        ASSERT_NE(sourceBiases, nullptr);
        ASSERT_TRUE(sourceWeights->getStorage().has_value());
        ASSERT_TRUE(sourceBiases->getStorage().has_value());
        ASSERT_EQ(sourceWeights->getStorage()->getDataType(), Impl::DataType::BF16);
        ASSERT_EQ(sourceBiases->getStorage()->getDataType(), Impl::DataType::BF16);

        setDeviceTensor(sourceWeights->getStorage().value(), weightValues, sourceStream);
        setDeviceTensor(sourceBiases->getStorage().value(), biasValues, sourceStream);
        sourceStream.synchronize();
        const std::vector<uint8_t> sourceWeightBytes = readDeviceTensorBytes(sourceWeights->getStorage().value(), sourceStream);
        const std::vector<uint8_t> sourceBiasBytes = readDeviceTensorBytes(sourceBiases->getStorage().value(), sourceStream);
        const std::vector<float> sourceOutput = runForward(source, inputValues);
        source.placed->save(archiveDir.string(), /*overwrite=*/true, /*saveOptimizerState=*/false);

        PlacedConvolution2dGraph destination =
            placeComposedConvolution2dGraph("direct_clone_handoff_bf16_convolution2d_destination", phaseNetwork);
        destination.placed->loadMatchingTrainingStateFromArtifact(archiveDir.string(), source.network->getNetworkName());
        Stream destinationStream = destination.physicalConvolution->getStreams()[0];
        auto destinationWeights = destination.physicalConvolution->getParameter("weights");
        auto destinationBiases = destination.physicalConvolution->getParameter("biases");
        ASSERT_NE(destinationWeights, nullptr);
        ASSERT_NE(destinationBiases, nullptr);
        ASSERT_TRUE(destinationWeights->getStorage().has_value());
        ASSERT_TRUE(destinationBiases->getStorage().has_value());
        EXPECT_EQ(readDeviceTensorBytes(destinationWeights->getStorage().value(), destinationStream), sourceWeightBytes);
        EXPECT_EQ(readDeviceTensorBytes(destinationBiases->getStorage().value(), destinationStream), sourceBiasBytes);

        const std::vector<float> actual = runForward(destination, inputValues);
        expectAllClose(actual, sourceOutput, "matching-state BF16 convolution2d round-trip output", 3e-2f);
    } catch (...) {
        std::filesystem::remove_all(archiveDir);
        throw;
    }
    std::filesystem::remove_all(archiveDir);
}

TEST(PlacedNetworkArtifactHandoff, CopyMatchingTrainingStateRestoresOptimizerNonTensorState) {
    const std::vector<float> weightValues = {0.75f, -0.25f, 1.5f, -1.0f, 0.5f, -0.5f};
    const std::vector<float> weightsMValues = {0.31f, 0.32f, 0.33f, 0.34f, 0.35f, 0.36f};

    std::shared_ptr<Api::Network> phaseNetwork = buildFullyConnectedPhaseNetwork("copy_matching_non_tensor_phase");
    PlacedFcGraph source = placeComposedFcGraph("copy_matching_non_tensor_source", phaseNetwork);
    PlacedFcGraph destination = placeComposedFcGraph("copy_matching_non_tensor_destination", phaseNetwork);

    Stream sourceStream = source.physicalFc->getStreams()[0];
    std::shared_ptr<Impl::PhysicalParameter> sourceWeights = source.physicalFc->getParameter("weights");
    ASSERT_NE(sourceWeights, nullptr);
    ASSERT_TRUE(sourceWeights->getStorage().has_value());
    ASSERT_NE(sourceWeights->getOptimizer(), nullptr);
    ASSERT_TRUE(sourceWeights->getOptimizer()->isCompiled());

    std::shared_ptr<Impl::Adam> sourceWeightsAdam = std::dynamic_pointer_cast<Impl::Adam>(sourceWeights->getOptimizer());
    ASSERT_NE(sourceWeightsAdam, nullptr);
    sourceWeightsAdam->setT(41.0f);
    sourceWeightsAdam->setStateRoundStep(4321);
    setDeviceTensor(sourceWeights->getStorage().value(), weightValues, sourceStream);
    setDeviceTensor(sourceWeights->getOptimizer()->getOptimizerParameterTensor("m"), weightsMValues, sourceStream);
    sourceStream.synchronize();

    destination.placed->copyMatchingTrainingStateFrom(*source.placed);

    Stream destinationStream = destination.physicalFc->getStreams()[0];
    std::shared_ptr<Impl::PhysicalParameter> destinationWeights = destination.physicalFc->getParameter("weights");
    ASSERT_NE(destinationWeights, nullptr);
    ASSERT_TRUE(destinationWeights->getStorage().has_value());
    ASSERT_NE(destinationWeights->getOptimizer(), nullptr);
    ASSERT_TRUE(destinationWeights->getOptimizer()->isCompiled());

    std::shared_ptr<Impl::Adam> destinationWeightsAdam = std::dynamic_pointer_cast<Impl::Adam>(destinationWeights->getOptimizer());
    ASSERT_NE(destinationWeightsAdam, nullptr);
    EXPECT_FLOAT_EQ(destinationWeightsAdam->getT(), 41.0f);
    EXPECT_EQ(destinationWeightsAdam->getStateRoundStep(), 4321u);
    expectAllClose(readDeviceTensor(destinationWeights->getStorage().value(), destinationStream), weightValues, "copied weights");
    expectAllClose(readDeviceTensor(destinationWeights->getOptimizer()->getOptimizerParameterTensor("m"), destinationStream),
                   weightsMValues,
                   "copied weights Adam m");
}

TEST(PlacedNetworkArtifactHandoff, DirectSameNetworkArtifactLoadRestoresApiLayerMatchedParameterAndOptimizerState) {
    const std::vector<float> weightValues = {-0.75f, 0.125f, 0.5f, 1.0f, -1.25f, 1.75f};
    const std::vector<float> biasValues = {-0.25f, 0.75f, 1.25f};
    const std::vector<float> weightsMValues = {0.21f, -0.22f, 0.23f, -0.24f, 0.25f, -0.26f};

    const std::filesystem::path archiveDir = makeUniqueTestArchiveDir("direct_same_network_handoff_positive");
    try {
        std::shared_ptr<Api::Network> network = buildFullyConnectedPhaseNetwork("direct_same_network_handoff");
        PlacedFcGraph source = placeNetworkWithSingleFc(network);
        Stream sourceStream = source.physicalFc->getStreams()[0];

        std::shared_ptr<Impl::PhysicalParameter> sourceWeights = source.physicalFc->getParameter("weights");
        std::shared_ptr<Impl::PhysicalParameter> sourceBiases = source.physicalFc->getParameter("biases");
        ASSERT_NE(sourceWeights, nullptr);
        ASSERT_NE(sourceBiases, nullptr);
        ASSERT_TRUE(sourceWeights->getStorage().has_value());
        ASSERT_TRUE(sourceBiases->getStorage().has_value());
        ASSERT_NE(sourceWeights->getOptimizer(), nullptr);
        ASSERT_TRUE(sourceWeights->getOptimizer()->isCompiled());
        std::shared_ptr<Impl::Adam> sourceWeightsAdam = std::dynamic_pointer_cast<Impl::Adam>(sourceWeights->getOptimizer());
        ASSERT_NE(sourceWeightsAdam, nullptr);
        sourceWeightsAdam->setT(23.0f);

        setDeviceTensor(sourceWeights->getStorage().value(), weightValues, sourceStream);
        setDeviceTensor(sourceBiases->getStorage().value(), biasValues, sourceStream);
        setDeviceTensor(sourceWeights->getOptimizer()->getOptimizerParameterTensor("m"), weightsMValues, sourceStream);
        sourceStream.synchronize();
        source.placed->save(archiveDir.string(), /*overwrite=*/true, /*saveOptimizerState=*/true);

        PlacedFcGraph destination = placeNetworkWithSingleFc(network);
        destination.placed->loadTrainingStateFromSameNetworkArtifact(archiveDir.string(), source.network->getNetworkName());
        Stream destinationStream = destination.physicalFc->getStreams()[0];

        std::shared_ptr<Impl::PhysicalParameter> destinationWeights = destination.physicalFc->getParameter("weights");
        std::shared_ptr<Impl::PhysicalParameter> destinationBiases = destination.physicalFc->getParameter("biases");
        ASSERT_NE(destinationWeights, nullptr);
        ASSERT_NE(destinationBiases, nullptr);
        ASSERT_TRUE(destinationWeights->getStorage().has_value());
        ASSERT_TRUE(destinationBiases->getStorage().has_value());
        ASSERT_NE(destinationWeights->getOptimizer(), nullptr);
        ASSERT_TRUE(destinationWeights->getOptimizer()->isCompiled());
        std::shared_ptr<Impl::Adam> destinationWeightsAdam = std::dynamic_pointer_cast<Impl::Adam>(destinationWeights->getOptimizer());
        ASSERT_NE(destinationWeightsAdam, nullptr);
        EXPECT_FLOAT_EQ(destinationWeightsAdam->getT(), 23.0f);

        expectAllClose(readDeviceTensor(destinationWeights->getStorage().value(), destinationStream), weightValues, "same-network weights");
        expectAllClose(readDeviceTensor(destinationBiases->getStorage().value(), destinationStream), biasValues, "same-network biases");
        expectAllClose(readDeviceTensor(destinationWeights->getOptimizer()->getOptimizerParameterTensor("m"), destinationStream),
                       weightsMValues,
                       "same-network weights Adam m");
    } catch (...) {
        std::filesystem::remove_all(archiveDir);
        throw;
    }
    std::filesystem::remove_all(archiveDir);
}

TEST(PlacedNetworkArtifactHandoff, DirectSameNetworkArtifactLoadRestoresAcrossReconstructedEquivalentNetwork) {
    const std::vector<float> weightValues = {-0.75f, 0.125f, 0.5f, 1.0f, -1.25f, 1.75f};
    const std::vector<float> weightsMValues = {0.31f, -0.32f, 0.33f, -0.34f, 0.35f, -0.36f};
    const std::filesystem::path archiveDir = makeUniqueTestArchiveDir("direct_same_network_handoff_reconstructed");
    try {
        PlacedFcGraph source = placeNetworkWithSingleFc(buildFullyConnectedPhaseNetwork("same_network_source"));
        Stream sourceStream = source.physicalFc->getStreams()[0];
        std::shared_ptr<Impl::PhysicalParameter> sourceWeights = source.physicalFc->getParameter("weights");
        ASSERT_NE(sourceWeights, nullptr);
        ASSERT_TRUE(sourceWeights->getStorage().has_value());
        ASSERT_NE(sourceWeights->getOptimizer(), nullptr);
        ASSERT_TRUE(sourceWeights->getOptimizer()->isCompiled());
        std::shared_ptr<Impl::Adam> sourceWeightsAdam = std::dynamic_pointer_cast<Impl::Adam>(sourceWeights->getOptimizer());
        ASSERT_NE(sourceWeightsAdam, nullptr);
        sourceWeightsAdam->setT(29.0f);
        setDeviceTensor(sourceWeights->getStorage().value(), weightValues, sourceStream);
        setDeviceTensor(sourceWeights->getOptimizer()->getOptimizerParameterTensor("m"), weightsMValues, sourceStream);
        sourceStream.synchronize();
        source.placed->save(archiveDir.string(), /*overwrite=*/true, /*saveOptimizerState=*/true);

        // Reconstructing the same API graph allocates new process-global layer
        // ids. Crash recovery must match the stable serialized layer position,
        // not those ephemeral ids.
        PlacedFcGraph reconstructed =
            placeNetworkWithSingleFc(buildFullyConnectedPhaseNetwork("same_network_reconstructed"));
        ASSERT_NE(source.apiFc, nullptr);
        ASSERT_NE(reconstructed.apiFc, nullptr);
        ASSERT_NE(source.apiFc->getId(), reconstructed.apiFc->getId());
        reconstructed.placed->loadTrainingStateFromSameNetworkArtifact(archiveDir.string(),
                                                                        source.network->getNetworkName());

        Stream destinationStream = reconstructed.physicalFc->getStreams()[0];
        std::shared_ptr<Impl::PhysicalParameter> destinationWeights = reconstructed.physicalFc->getParameter("weights");
        ASSERT_NE(destinationWeights, nullptr);
        ASSERT_TRUE(destinationWeights->getStorage().has_value());
        ASSERT_NE(destinationWeights->getOptimizer(), nullptr);
        ASSERT_TRUE(destinationWeights->getOptimizer()->isCompiled());
        std::shared_ptr<Impl::Adam> destinationWeightsAdam =
            std::dynamic_pointer_cast<Impl::Adam>(destinationWeights->getOptimizer());
        ASSERT_NE(destinationWeightsAdam, nullptr);
        EXPECT_FLOAT_EQ(destinationWeightsAdam->getT(), 29.0f);
        expectAllClose(readDeviceTensor(destinationWeights->getStorage().value(), destinationStream),
                       weightValues,
                       "reconstructed same-network weights");
        expectAllClose(readDeviceTensor(destinationWeights->getOptimizer()->getOptimizerParameterTensor("m"), destinationStream),
                       weightsMValues,
                       "reconstructed same-network weights Adam m");
    } catch (...) {
        std::filesystem::remove_all(archiveDir);
        throw;
    }
    std::filesystem::remove_all(archiveDir);
}

// Adam's moments may be stored in FP32 or BF16, and every artifact from before that choice holds them in FP32. A load
// into an optimizer that stores them in the other dtype converts them (to BF16: rounded to nearest), and the update
// count and the rounding step come along.
TEST(PlacedNetworkArtifactHandoff, DirectSameNetworkArtifactLoadConvertsAdamStateBetweenFp32AndBf16) {
    const std::vector<float> weightValues = {-0.75f, 0.125f, 0.5f, 1.0f, -1.25f, 1.75f};
    const std::vector<float> weightsMValues = {0.31f, -0.32f, 0.33f, -0.34f, 0.35f, -0.36f};
    const std::vector<float> weightsVValues = {0.011f, 0.012f, 0.013f, 0.014f, 0.015f, 1e-9f};

    const auto roundedToBf16 = [](const std::vector<float>& values) {
        std::vector<float> rounded(values.size());
        for (uint64_t i = 0; i < values.size(); ++i) rounded[i] = __bfloat162float(__float2bfloat16(values[i]));
        return rounded;
    };

    struct Direction {
        Impl::DataType sourceState;
        Impl::DataType destinationState;
        const char* name;
    };
    for (const Direction& direction : {Direction{Impl::DataType::FP32, Impl::DataType::BF16, "fp32_to_bf16"},
                                       Direction{Impl::DataType::BF16, Impl::DataType::FP32, "bf16_to_fp32"}}) {
        const std::filesystem::path archiveDir = makeUniqueTestArchiveDir(std::string("same_network_adam_state_") + direction.name);
        try {
            PlacedFcGraph source = placeNetworkWithSingleFc(buildFullyConnectedPhaseNetwork(std::string("adam_state_source_") + direction.name,
                                                                                            /*attachAdamOptimizers=*/true,
                                                                                            kDataType,
                                                                                            kDataType,
                                                                                            kDataType,
                                                                                            kNumOutputFeatures,
                                                                                            direction.sourceState));
            Stream sourceStream = source.physicalFc->getStreams()[0];
            std::shared_ptr<Impl::PhysicalParameter> sourceWeights = source.physicalFc->getParameter("weights");
            ASSERT_NE(sourceWeights, nullptr);
            ASSERT_TRUE(sourceWeights->getStorage().has_value());
            std::shared_ptr<Impl::Adam> sourceWeightsAdam = std::dynamic_pointer_cast<Impl::Adam>(sourceWeights->getOptimizer());
            ASSERT_NE(sourceWeightsAdam, nullptr);
            ASSERT_TRUE(sourceWeightsAdam->isCompiled());
            ASSERT_EQ(sourceWeightsAdam->getOptimizerParameterTensor("m").getDataType(), direction.sourceState);
            sourceWeightsAdam->setT(29.0f);
            sourceWeightsAdam->setStateRoundStep(1234);
            setDeviceTensor(sourceWeights->getStorage().value(), weightValues, sourceStream);
            // Written into a BF16 tensor, the values are rounded to BF16 here on the host.
            setDeviceTensor(sourceWeightsAdam->getOptimizerParameterTensor("m"), weightsMValues, sourceStream);
            setDeviceTensor(sourceWeightsAdam->getOptimizerParameterTensor("v"), weightsVValues, sourceStream);
            sourceStream.synchronize();
            source.placed->save(archiveDir.string(), /*overwrite=*/true, /*saveOptimizerState=*/true);

            PlacedFcGraph destination =
                placeNetworkWithSingleFc(buildFullyConnectedPhaseNetwork(std::string("adam_state_destination_") + direction.name,
                                                                         /*attachAdamOptimizers=*/true,
                                                                         kDataType,
                                                                         kDataType,
                                                                         kDataType,
                                                                         kNumOutputFeatures,
                                                                         direction.destinationState));
            destination.placed->loadTrainingStateFromSameNetworkArtifact(archiveDir.string(), source.network->getNetworkName());

            Stream destinationStream = destination.physicalFc->getStreams()[0];
            std::shared_ptr<Impl::PhysicalParameter> destinationWeights = destination.physicalFc->getParameter("weights");
            ASSERT_NE(destinationWeights, nullptr);
            ASSERT_TRUE(destinationWeights->getStorage().has_value());
            std::shared_ptr<Impl::Adam> destinationWeightsAdam =
                std::dynamic_pointer_cast<Impl::Adam>(destinationWeights->getOptimizer());
            ASSERT_NE(destinationWeightsAdam, nullptr);
            ASSERT_EQ(destinationWeightsAdam->getOptimizerParameterTensor("m").getDataType(), direction.destinationState);
            ASSERT_EQ(destinationWeightsAdam->getOptimizerParameterTensor("v").getDataType(), direction.destinationState);
            EXPECT_FLOAT_EQ(destinationWeightsAdam->getT(), 29.0f) << direction.name;
            EXPECT_EQ(destinationWeightsAdam->getStateRoundStep(), 1234u) << direction.name;

            expectAllClose(readDeviceTensor(destinationWeights->getStorage().value(), destinationStream),
                           weightValues,
                           std::string(direction.name) + " weights");
            // Either way the moments pass through BF16 once: the destination holds the BF16 value nearest to each.
            expectAllClose(readDeviceTensor(destinationWeightsAdam->getOptimizerParameterTensor("m"), destinationStream),
                           roundedToBf16(weightsMValues),
                           std::string(direction.name) + " weights Adam m",
                           /*absoluteTolerance=*/0.0f);
            expectAllClose(readDeviceTensor(destinationWeightsAdam->getOptimizerParameterTensor("v"), destinationStream),
                           roundedToBf16(weightsVValues),
                           std::string(direction.name) + " weights Adam v",
                           /*absoluteTolerance=*/0.0f);
        } catch (...) {
            std::filesystem::remove_all(archiveDir);
            throw;
        }
        std::filesystem::remove_all(archiveDir);
    }
}

// Another optimizer's state (RMSprop's square average), recorded in the artifact with its dtype: converted on load
// into the dtype the destination stores it in, either way.
TEST(PlacedNetworkArtifactHandoff, DirectSameNetworkArtifactLoadConvertsRecordedRMSpropStateBetweenFp32AndBf16) {
    const std::vector<float> weightValues = {-0.75f, 0.125f, 0.5f, 1.0f, -1.25f, 1.75f};
    const std::vector<float> squareAverageValues = {0.011f, 0.0123f, 0.31f, 1.7f, 2.9e-5f, 1e-9f};

    const auto roundedToBf16 = [](const std::vector<float>& values) {
        std::vector<float> rounded(values.size());
        for (uint64_t i = 0; i < values.size(); ++i) rounded[i] = __bfloat162float(__float2bfloat16(values[i]));
        return rounded;
    };
    const auto rmsprop = [](Impl::DataType stateDataType) {
        return [stateDataType](float alpha) -> std::shared_ptr<Api::Optimizer> {
            return Api::RMSprop::Builder().alpha(alpha).stateDataType(stateDataType).build();
        };
    };

    struct Direction {
        Impl::DataType sourceState;
        Impl::DataType destinationState;
        const char* name;
    };
    for (const Direction& direction : {Direction{Impl::DataType::FP32, Impl::DataType::BF16, "fp32_to_bf16"},
                                       Direction{Impl::DataType::BF16, Impl::DataType::FP32, "bf16_to_fp32"}}) {
        const std::filesystem::path archiveDir = makeUniqueTestArchiveDir(std::string("same_network_rmsprop_state_") + direction.name);
        try {
            PlacedFcGraph source =
                placeNetworkWithSingleFc(buildFullyConnectedPhaseNetwork(std::string("rmsprop_state_source_") + direction.name,
                                                                         /*attachAdamOptimizers=*/true,
                                                                         kDataType,
                                                                         kDataType,
                                                                         kDataType,
                                                                         kNumOutputFeatures,
                                                                         std::nullopt,
                                                                         rmsprop(direction.sourceState)));
            Stream sourceStream = source.physicalFc->getStreams()[0];
            std::shared_ptr<Impl::PhysicalParameter> sourceWeights = source.physicalFc->getParameter("weights");
            ASSERT_NE(sourceWeights, nullptr);
            ASSERT_TRUE(sourceWeights->getStorage().has_value());
            std::shared_ptr<Impl::Optimizer> sourceOptimizer = sourceWeights->getOptimizer();
            ASSERT_NE(sourceOptimizer, nullptr);
            ASSERT_TRUE(sourceOptimizer->isCompiled());
            ASSERT_EQ(sourceOptimizer->getOptimizerParameterTensor("square_average").getDataType(), direction.sourceState);
            sourceOptimizer->setStateRoundStep(4321);
            setDeviceTensor(sourceWeights->getStorage().value(), weightValues, sourceStream);
            setDeviceTensor(sourceOptimizer->getOptimizerParameterTensor("square_average"), squareAverageValues, sourceStream);
            sourceStream.synchronize();
            source.placed->save(archiveDir.string(), /*overwrite=*/true, /*saveOptimizerState=*/true);

            PlacedFcGraph destination =
                placeNetworkWithSingleFc(buildFullyConnectedPhaseNetwork(std::string("rmsprop_state_destination_") + direction.name,
                                                                         /*attachAdamOptimizers=*/true,
                                                                         kDataType,
                                                                         kDataType,
                                                                         kDataType,
                                                                         kNumOutputFeatures,
                                                                         std::nullopt,
                                                                         rmsprop(direction.destinationState)));
            destination.placed->loadTrainingStateFromSameNetworkArtifact(archiveDir.string(), source.network->getNetworkName());

            Stream destinationStream = destination.physicalFc->getStreams()[0];
            std::shared_ptr<Impl::PhysicalParameter> destinationWeights = destination.physicalFc->getParameter("weights");
            ASSERT_NE(destinationWeights, nullptr);
            std::shared_ptr<Impl::Optimizer> destinationOptimizer = destinationWeights->getOptimizer();
            ASSERT_NE(destinationOptimizer, nullptr);
            ASSERT_EQ(destinationOptimizer->getOptimizerParameterTensor("square_average").getDataType(), direction.destinationState);
            EXPECT_EQ(destinationOptimizer->getStateRoundStep(), 4321u) << direction.name;

            expectAllClose(readDeviceTensor(destinationWeights->getStorage().value(), destinationStream),
                           weightValues,
                           std::string(direction.name) + " weights");
            // Either way the state passes through BF16 once: the destination holds the BF16 value nearest to each.
            expectAllClose(readDeviceTensor(destinationOptimizer->getOptimizerParameterTensor("square_average"), destinationStream),
                           roundedToBf16(squareAverageValues),
                           std::string(direction.name) + " weights RMSprop square average",
                           /*absoluteTolerance=*/0.0f);
        } catch (...) {
            std::filesystem::remove_all(archiveDir);
            throw;
        }
        std::filesystem::remove_all(archiveDir);
    }
}

// A momentum SGD's velocity is saved with the network and comes back through both load
// paths: a loaded network placed anew, and a placed network's training state loaded from the artifact.
TEST(PlacedNetworkArtifactHandoff, SavedMomentumSgdVelocityLoadsThroughNetworkLoadAndArtifactLoad) {
    const std::vector<float> weightValues = {-0.75f, 0.125f, 0.5f, 1.0f, -1.25f, 1.75f};
    const std::vector<float> velocityValues = {0.031f, -0.0125f, 0.5f, -1.75f, 2.5e-4f, -3.0f};
    const auto momentumSgd = [](float alpha) -> std::shared_ptr<Api::Optimizer> {
        return Api::Sgd::Builder().initialLearningRate(alpha).momentum(0.9f).build();
    };
    const auto weightsAndVelocity = [](PlacedFcGraph& graph) {
        std::shared_ptr<Impl::PhysicalParameter> weights = graph.physicalFc->getParameter("weights");
        EXPECT_NE(weights, nullptr);
        std::shared_ptr<Impl::Optimizer> optimizer = weights->getOptimizer();
        EXPECT_NE(optimizer, nullptr);
        return std::make_pair(weights, optimizer);
    };

    const std::filesystem::path archiveDir = makeUniqueTestArchiveDir("momentum_sgd_velocity");
    try {
        PlacedFcGraph source = placeNetworkWithSingleFc(buildFullyConnectedPhaseNetwork("momentum_sgd_velocity_source",
                                                                                        /*attachAdamOptimizers=*/true,
                                                                                        kDataType,
                                                                                        kDataType,
                                                                                        kDataType,
                                                                                        kNumOutputFeatures,
                                                                                        std::nullopt,
                                                                                        momentumSgd));
        Stream sourceStream = source.physicalFc->getStreams()[0];
        auto [sourceWeights, sourceOptimizer] = weightsAndVelocity(source);
        ASSERT_NE(sourceOptimizer, nullptr);
        ASSERT_TRUE(sourceOptimizer->hasParameter("velocity"));
        setDeviceTensor(sourceWeights->getStorage().value(), weightValues, sourceStream);
        setDeviceTensor(sourceOptimizer->getOptimizerParameterTensor("velocity"), velocityValues, sourceStream);
        sourceStream.synchronize();
        source.placed->save(archiveDir.string(), /*overwrite=*/true, /*saveOptimizerState=*/true);

        {
            auto loaded = std::make_shared<Api::Network>(source.network->getNetworkName());
            loaded->load(archiveDir.string());
            PlacedFcGraph placed = placeNetworkWithSingleFc(loaded);
            auto [weights, optimizer] = weightsAndVelocity(placed);
            ASSERT_NE(optimizer, nullptr);
            Stream stream = placed.physicalFc->getStreams()[0];
            expectAllClose(readDeviceTensor(weights->getStorage().value(), stream), weightValues, "network load weights");
            expectAllClose(readDeviceTensor(optimizer->getOptimizerParameterTensor("velocity"), stream),
                           velocityValues,
                           "network load velocity",
                           /*absoluteTolerance=*/0.0f);
        }
        {
            PlacedFcGraph destination = placeNetworkWithSingleFc(buildFullyConnectedPhaseNetwork("momentum_sgd_velocity_destination",
                                                                                                 /*attachAdamOptimizers=*/true,
                                                                                                 kDataType,
                                                                                                 kDataType,
                                                                                                 kDataType,
                                                                                                 kNumOutputFeatures,
                                                                                                 std::nullopt,
                                                                                                 momentumSgd));
            destination.placed->loadTrainingStateFromSameNetworkArtifact(archiveDir.string(), source.network->getNetworkName());
            auto [weights, optimizer] = weightsAndVelocity(destination);
            ASSERT_NE(optimizer, nullptr);
            Stream stream = destination.physicalFc->getStreams()[0];
            expectAllClose(readDeviceTensor(weights->getStorage().value(), stream), weightValues, "artifact load weights");
            expectAllClose(readDeviceTensor(optimizer->getOptimizerParameterTensor("velocity"), stream),
                           velocityValues,
                           "artifact load velocity",
                           /*absoluteTolerance=*/0.0f);
        }
    } catch (...) {
        std::filesystem::remove_all(archiveDir);
        throw;
    }
    std::filesystem::remove_all(archiveDir);
}

// Muon and Adafactor hand each parameter's updates to an optimizer they select for its weights; their state is the
// selected optimizer's. It is saved with the network and comes back through both load paths: a loaded network placed
// anew, and a placed network's training state loaded from the artifact.
static void expectSelectedOptimizerStateLoadsThroughNetworkLoadAndArtifactLoad(
    const std::string& testName,
    const std::function<std::shared_ptr<Api::Optimizer>(float alpha)>& makeOptimizer,
    const std::map<std::string, std::vector<std::string>>& expectedStateByParameter) {
    const auto buildPlaced = [&](const std::string& networkName) {
        return placeNetworkWithSingleFc(buildFullyConnectedPhaseNetwork(networkName,
                                                                        /*attachAdamOptimizers=*/true,
                                                                        kDataType,
                                                                        kDataType,
                                                                        kDataType,
                                                                        kNumOutputFeatures,
                                                                        std::nullopt,
                                                                        makeOptimizer));
    };
    const auto optimizerOf = [](PlacedFcGraph& graph, const std::string& parameterName) {
        std::shared_ptr<Impl::PhysicalParameter> parameter = graph.physicalFc->getParameter(parameterName);
        EXPECT_NE(parameter, nullptr);
        return parameter == nullptr ? nullptr : parameter->getOptimizer();
    };
    const auto expectStateRestored = [&](PlacedFcGraph& graph,
                                         const std::map<std::string, std::vector<float>>& expectedValues,
                                         const std::string& loadPath) {
        Stream stream = graph.physicalFc->getStreams()[0];
        for (const auto& [key, values] : expectedValues) {
            const std::string parameterName = key.substr(0, key.find('/'));
            const std::string stateName = key.substr(key.find('/') + 1);
            std::shared_ptr<Impl::Optimizer> optimizer = optimizerOf(graph, parameterName);
            ASSERT_NE(optimizer, nullptr);
            expectAllClose(readDeviceTensor(optimizer->getOptimizerParameterTensor(stateName), stream),
                           values,
                           loadPath + " " + key,
                           /*absoluteTolerance=*/0.0f);
        }
    };

    const std::filesystem::path archiveDir = makeUniqueTestArchiveDir(testName);
    try {
        PlacedFcGraph source = buildPlaced(testName + "_source");
        Stream sourceStream = source.physicalFc->getStreams()[0];
        std::map<std::string, std::vector<float>> expectedValues;
        float next = 0.125f;
        for (const auto& [parameterName, expectedStateNames] : expectedStateByParameter) {
            std::shared_ptr<Impl::Optimizer> optimizer = optimizerOf(source, parameterName);
            ASSERT_NE(optimizer, nullptr);
            std::vector<std::string> stateNames = optimizer->stateOptimizer().listParameters();
            std::sort(stateNames.begin(), stateNames.end());
            ASSERT_EQ(stateNames, expectedStateNames) << parameterName;
            for (const std::string& stateName : stateNames) {
                Impl::Tensor state = optimizer->getOptimizerParameterTensor(stateName);
                std::vector<float> values(state.getTotalNumElements());
                for (float& value : values) {
                    value = next;
                    next += 0.25f;
                }
                setDeviceTensor(state, values, sourceStream);
                expectedValues.emplace(parameterName + "/" + stateName, std::move(values));
            }
        }
        sourceStream.synchronize();
        source.placed->save(archiveDir.string(), /*overwrite=*/true, /*saveOptimizerState=*/true);

        {
            auto loaded = std::make_shared<Api::Network>(source.network->getNetworkName());
            loaded->load(archiveDir.string());
            PlacedFcGraph placed = placeNetworkWithSingleFc(loaded);
            expectStateRestored(placed, expectedValues, "network load");
        }
        {
            PlacedFcGraph destination = buildPlaced(testName + "_destination");
            destination.placed->loadTrainingStateFromSameNetworkArtifact(archiveDir.string(), source.network->getNetworkName());
            expectStateRestored(destination, expectedValues, "artifact load");
        }
    } catch (...) {
        std::filesystem::remove_all(archiveDir);
        throw;
    }
    std::filesystem::remove_all(archiveDir);
}

TEST(PlacedNetworkArtifactHandoff, SavedMuonStateLoadsThroughNetworkLoadAndArtifactLoad) {
    // The 2-D weights take Muon's matrix optimizer, the biases its AdamW fallback.
    expectSelectedOptimizerStateLoadsThroughNetworkLoadAndArtifactLoad(
        "muon_state",
        [](float alpha) -> std::shared_ptr<Api::Optimizer> { return Api::Muon::Builder().alpha(alpha).build(); },
        {{"weights", {"momentum"}}, {"biases", {"m", "v"}}});
}

TEST(PlacedNetworkArtifactHandoff, SavedAdafactorStateLoadsThroughNetworkLoadAndArtifactLoad) {
    // The 2-D weights take the factored second moment, the biases the full one.
    expectSelectedOptimizerStateLoadsThroughNetworkLoadAndArtifactLoad(
        "adafactor_state",
        [](float alpha) -> std::shared_ptr<Api::Optimizer> { return Api::Adafactor::Builder().alpha(alpha).build(); },
        {{"weights", {"column_second_moment", "row_second_moment"}}, {"biases", {"second_moment"}}});
}

TEST(PlacedNetworkArtifactHandoff, DirectSameNetworkArtifactLoadRejectsStructurallyIncompatibleNetwork) {
    const std::filesystem::path archiveDir = makeUniqueTestArchiveDir("direct_same_network_handoff_incompatible");
    try {
        PlacedFcGraph source = placeNetworkWithSingleFc(buildFullyConnectedPhaseNetwork("same_network_source"));
        source.placed->save(archiveDir.string(), /*overwrite=*/true, /*saveOptimizerState=*/true);

        PlacedFcGraph incompatible = placeNetworkWithSingleFc(
            buildFullyConnectedPhaseNetwork("same_network_incompatible",
                                            /*attachAdamOptimizers=*/true,
                                            kDataType,
                                            kDataType,
                                            kDataType,
                                            kNumOutputFeatures + 1));
        expectRuntimeErrorContains(
            [&]() {
                incompatible.placed->loadTrainingStateFromSameNetworkArtifact(archiveDir.string(),
                                                                               source.network->getNetworkName());
            },
            "archive tensor byte size");
    } catch (...) {
        std::filesystem::remove_all(archiveDir);
        throw;
    }
    std::filesystem::remove_all(archiveDir);
}

TEST(PlacedNetworkArtifactHandoff, DirectArtifactLoadRejectsArtifactWithoutCloneSourceKeys) {
    const std::filesystem::path archiveDir = makeUniqueTestArchiveDir("direct_clone_handoff_no_source_keys");
    try {
        PlacedFcGraph plainSource = placeNetworkWithSingleFc(buildFullyConnectedPhaseNetwork("source_without_clone_keys"));
        plainSource.placed->save(archiveDir.string(), /*overwrite=*/true, /*saveOptimizerState=*/true);

        PlacedFcGraph plainDestination = placeNetworkWithSingleFc(buildFullyConnectedPhaseNetwork("destination_without_clone_keys_plain"));
        expectRuntimeErrorContains(
            [&]() {
                plainDestination.placed->loadMatchingTrainingStateFromArtifact(archiveDir.string(), plainSource.network->getNetworkName());
            },
            "artifact is missing clone_source_keys");
    } catch (...) {
        std::filesystem::remove_all(archiveDir);
        throw;
    }
    std::filesystem::remove_all(archiveDir);
}

TEST(PlacedNetworkArtifactHandoff, DirectArtifactLoadRejectsDestinationWithoutCloneSourceKeys) {
    const std::filesystem::path archiveDir = makeUniqueTestArchiveDir("direct_clone_handoff_no_destination_keys");
    try {
        std::shared_ptr<Api::Network> phaseNetwork = buildFullyConnectedPhaseNetwork("destination_key_source_phase");
        PlacedFcGraph source = placeComposedFcGraph("destination_key_source_composed", phaseNetwork);
        source.placed->save(archiveDir.string(), /*overwrite=*/true, /*saveOptimizerState=*/false);

        PlacedFcGraph destinationWithoutCloneKeys =
            placeNetworkWithSingleFc(buildFullyConnectedPhaseNetwork("destination_without_clone_keys"));
        expectRuntimeErrorContains(
            [&]() {
                destinationWithoutCloneKeys.placed->loadMatchingTrainingStateFromArtifact(archiveDir.string(),
                                                                                         source.network->getNetworkName());
            },
            "no destination parameters matched clone-source keyed artifact parameters");
    } catch (...) {
        std::filesystem::remove_all(archiveDir);
        throw;
    }
    std::filesystem::remove_all(archiveDir);
}

// A batch normalization's running mean and variance are parameters no optimizer trains, and its placed layer counts the
// batches they average: the next batch's weight in them is 1 / (count + 1) while that is above the configured factor.
// All of it is a placement's training state, and a placement that takes over another's, or a saved one's, takes it all.
namespace {

constexpr uint64_t kNormChannels = 3;
constexpr uint64_t kNormBatchesObserved = 9;
const std::vector<float> kNormScale = {1.5f, -0.75f, 2.25f};
const std::vector<float> kNormShift = {0.25f, -1.25f, 0.5f};
const std::vector<float> kNormRunningMean = {10.0f, 20.0f, 30.0f};
const std::vector<float> kNormRunningVariance = {4.0f, 0.25f, 9.0f};

std::shared_ptr<Api::Network> buildNormalizedPhaseNetwork(const std::string& networkName) {
    auto network = std::make_shared<Api::Network>(networkName);
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(*network).name("features").dimensions({2, 2, kNormChannels}).dataType(kDataType).build();
    Api::BatchNormalization normalization = Api::BatchNormalization::Builder()
                                                .network(*network)
                                                .featureInput(input.getFeatureOutput().value())
                                                .exponentialRunningAverageFactor(0.01)
                                                .optimizer(Api::Adam::Builder().alpha(0.002f).build())
                                                .build();
    Api::NetworkOutput::Builder().network(*network).name("prediction").inputTensor(normalization.getFeatureOutput().value()).dataType(kDataType).build();
    return network;
}

struct PlacedNormalizedGraph {
    std::shared_ptr<Api::Network> network;
    std::shared_ptr<Api::PlacedNetwork> placed;
    std::shared_ptr<Impl::NetworkInput> physicalInput;
    std::shared_ptr<Impl::NetworkOutput> physicalOutput;
    std::shared_ptr<Impl::BatchNormalization> physicalNormalization;

    [[nodiscard]] bool whole() const { return placed != nullptr && physicalInput != nullptr && physicalOutput != nullptr && physicalNormalization != nullptr; }
    [[nodiscard]] Impl::Tensor parameter(const std::string& name) const { return physicalNormalization->getParameter(name)->getStorage().value(); }
};

PlacedNormalizedGraph placeNormalizedGraph(std::shared_ptr<Api::Network> network) {
    PlacedNormalizedGraph graph;
    graph.placed = network->place(kBatchSize, /*inferenceOnly=*/false, std::vector<int32_t>{0}, /*forcedNumStampsPerGpu=*/1);
    EXPECT_NE(graph.placed, nullptr);
    auto apiInput = findOnlyLayerOfType<Api::NetworkInput>(*network);
    auto apiOutput = findOnlyLayerOfType<Api::NetworkOutput>(*network);
    auto apiNormalization = findOnlyLayerOfType<Api::BatchNormalization>(*network);
    if (graph.placed != nullptr && apiInput != nullptr && apiOutput != nullptr && apiNormalization != nullptr) {
        Impl::StampedNetwork& stamp = graph.placed->getStampedNetwork(0);
        graph.physicalInput = std::dynamic_pointer_cast<Impl::NetworkInput>(stamp.getPhysicalLayerFromApiLayer(apiInput->getId()));
        graph.physicalOutput = std::dynamic_pointer_cast<Impl::NetworkOutput>(stamp.getPhysicalLayerFromApiLayer(apiOutput->getId()));
        graph.physicalNormalization = std::dynamic_pointer_cast<Impl::BatchNormalization>(stamp.getPhysicalLayerFromApiLayer(apiNormalization->getId()));
    }
    EXPECT_NE(graph.physicalInput, nullptr);
    EXPECT_NE(graph.physicalOutput, nullptr);
    EXPECT_NE(graph.physicalNormalization, nullptr);
    graph.network = std::move(network);
    return graph;
}

PlacedNormalizedGraph placeComposedNormalizedGraph(const std::string& composedNetworkName, const std::shared_ptr<Api::Network>& phaseNetwork) {
    Api::PhaseGraphComposeOptions options;
    options.networkName = composedNetworkName;
    options.inferenceOnly = false;
    options.exposePhaseOutputsAsNetworkOutputs = true;
    Api::ComposedPhaseGraph graph =
        Api::buildComposedPhaseGraphByName(std::vector<Api::PhaseGraphNetworkSpec>{{"normalized_phase", phaseNetwork, true}}, options);
    return placeNormalizedGraph(graph.network);
}

// A placement that has trained: nine batches in its running statistics.
void trainNormalization(PlacedNormalizedGraph& graph) {
    Stream stream = graph.physicalNormalization->getStreams()[0];
    setDeviceTensor(graph.parameter("weights"), kNormScale, stream);
    setDeviceTensor(graph.parameter("biases"), kNormShift, stream);
    setDeviceTensor(graph.parameter("running_mean"), kNormRunningMean, stream);
    setDeviceTensor(graph.parameter("running_variance"), kNormRunningVariance, stream);
    stream.synchronize();
    graph.physicalNormalization->setNumItemsObserved(kNormBatchesObserved);
}

// A placement as placed: nothing observed, the statistics of a standard normal.
void expectFreshNormalization(PlacedNormalizedGraph& graph) {
    Stream stream = graph.physicalNormalization->getStreams()[0];
    EXPECT_EQ(graph.physicalNormalization->getNumItemsObserved(), 0u);
    expectAllClose(readDeviceTensor(graph.parameter("running_mean"), stream), std::vector<float>(kNormChannels, 0.0f), "fresh running mean");
    expectAllClose(readDeviceTensor(graph.parameter("running_variance"), stream), std::vector<float>(kNormChannels, 1.0f), "fresh running variance");
}

// The placement holds what trainNormalization left in another, and trains on from there: its next batch (channel c's
// mean 2 (c + 1)) is the tenth, a tenth of the running mean, where a count begun again would make it the whole of it.
void expectNormalizationTrainsOn(PlacedNormalizedGraph& graph, const std::string& how) {
    Stream stream = graph.physicalNormalization->getStreams()[0];
    expectAllClose(readDeviceTensor(graph.parameter("weights"), stream), kNormScale, how + ": scale");
    expectAllClose(readDeviceTensor(graph.parameter("biases"), stream), kNormShift, how + ": shift");
    expectAllClose(readDeviceTensor(graph.parameter("running_mean"), stream), kNormRunningMean, how + ": running mean");
    expectAllClose(readDeviceTensor(graph.parameter("running_variance"), stream), kNormRunningVariance, how + ": running variance");
    EXPECT_EQ(graph.physicalNormalization->getNumItemsObserved(), kNormBatchesObserved) << how;

    const uint64_t rows = kBatchSize * 2 * 2;
    std::vector<float> batch(rows * kNormChannels);
    for (uint64_t row = 0; row < rows; ++row)
        for (uint64_t c = 0; c < kNormChannels; ++c) batch[row * kNormChannels + c] = (row % 2 == 0 ? 1.0f : 3.0f) * static_cast<float>(c + 1);
    Impl::Tensor input(cpuPlacement, Impl::TensorDescriptor(kDataType, {kBatchSize, 2, 2, kNormChannels}));
    writeCpuTensor(input, batch);
    graph.physicalInput->forward(input, false, kBatchSize);
    Event ready = graph.physicalOutput->getOutputReadyEvent();
    ready.synchronize();

    EXPECT_EQ(graph.physicalNormalization->getNumItemsObserved(), kNormBatchesObserved + 1) << how;
    std::vector<float> averaged(kNormChannels);
    for (uint64_t c = 0; c < kNormChannels; ++c) averaged[c] = 0.9f * kNormRunningMean[c] + 0.1f * 2.0f * static_cast<float>(c + 1);
    expectAllClose(readDeviceTensor(graph.parameter("running_mean"), stream), averaged, how + ": running mean after the next batch", 1e-4f);
}

}  // namespace

TEST(PlacedNetworkArtifactHandoff, CopiedTrainingStateCarriesANormalizationsRunningStatisticsAndItsCount) {
    std::shared_ptr<Api::Network> network = buildNormalizedPhaseNetwork("normalized_copy");
    PlacedNormalizedGraph source = placeNormalizedGraph(network);
    PlacedNormalizedGraph destination = placeNormalizedGraph(network);
    ASSERT_TRUE(source.whole() && destination.whole());
    trainNormalization(source);
    expectFreshNormalization(destination);

    destination.placed->copyTrainingStateFrom(*source.placed);

    expectNormalizationTrainsOn(destination, "copied");
    EXPECT_EQ(source.physicalNormalization->getNumItemsObserved(), kNormBatchesObserved);
}

TEST(PlacedNetworkArtifactHandoff, MatchingCopyCarriesANormalizationsRunningStatisticsAndItsCount) {
    std::shared_ptr<Api::Network> phaseNetwork = buildNormalizedPhaseNetwork("normalized_matching_copy_phase");
    PlacedNormalizedGraph source = placeComposedNormalizedGraph("normalized_matching_copy_source", phaseNetwork);
    PlacedNormalizedGraph destination = placeComposedNormalizedGraph("normalized_matching_copy_destination", phaseNetwork);
    ASSERT_TRUE(source.whole() && destination.whole());
    trainNormalization(source);
    expectFreshNormalization(destination);

    destination.placed->copyMatchingTrainingStateFrom(*source.placed);

    expectNormalizationTrainsOn(destination, "copied by clone source");
}

TEST(PlacedNetworkArtifactHandoff, SameNetworkArtifactLoadCarriesANormalizationsRunningStatisticsAndItsCount) {
    const std::filesystem::path archiveDir = makeUniqueTestArchiveDir("normalized_same_network_handoff");
    try {
        std::shared_ptr<Api::Network> network = buildNormalizedPhaseNetwork("normalized_same_network");
        PlacedNormalizedGraph source = placeNormalizedGraph(network);
        ASSERT_TRUE(source.whole());
        trainNormalization(source);
        source.placed->save(archiveDir.string(), /*overwrite=*/true, /*saveOptimizerState=*/true);

        PlacedNormalizedGraph destination = placeNormalizedGraph(network);
        ASSERT_TRUE(destination.whole());
        expectFreshNormalization(destination);
        destination.placed->loadTrainingStateFromSameNetworkArtifact(archiveDir.string(), source.network->getNetworkName());

        expectNormalizationTrainsOn(destination, "loaded by layer position");
    } catch (...) {
        std::filesystem::remove_all(archiveDir);
        throw;
    }
    std::filesystem::remove_all(archiveDir);
}

TEST(PlacedNetworkArtifactHandoff, MatchingArtifactLoadCarriesANormalizationsRunningStatisticsAndItsCount) {
    const std::filesystem::path archiveDir = makeUniqueTestArchiveDir("normalized_matching_handoff");
    try {
        std::shared_ptr<Api::Network> phaseNetwork = buildNormalizedPhaseNetwork("normalized_matching_phase");
        PlacedNormalizedGraph source = placeComposedNormalizedGraph("normalized_matching_source", phaseNetwork);
        ASSERT_TRUE(source.whole());
        trainNormalization(source);
        source.placed->save(archiveDir.string(), /*overwrite=*/true, /*saveOptimizerState=*/true);

        PlacedNormalizedGraph destination = placeComposedNormalizedGraph("normalized_matching_destination", phaseNetwork);
        ASSERT_TRUE(destination.whole());
        expectFreshNormalization(destination);
        destination.placed->loadMatchingTrainingStateFromArtifact(archiveDir.string(), source.network->getNetworkName());

        expectNormalizationTrainsOn(destination, "loaded by clone source");
    } catch (...) {
        std::filesystem::remove_all(archiveDir);
        throw;
    }
    std::filesystem::remove_all(archiveDir);
}

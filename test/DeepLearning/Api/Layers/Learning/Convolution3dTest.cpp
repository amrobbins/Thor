#include "DeepLearning/Api/Layers/Learning/Convolution3d.h"
#include "DeepLearning/Api/Layers/Activations/Gelu.h"
#include "DeepLearning/Api/Layers/Activations/Relu.h"
#include "DeepLearning/Api/Layers/Activations/Tanh.h"
#include "DeepLearning/Api/Layers/Utility/BatchNormalization.h"
#include "DeepLearning/Api/Layers/Utility/DropOut.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkOutput.h"
#include "test/DeepLearning/Api/Helpers/GradientRivet.h"
#include "Utilities/Expression/ConvNdLayerContest.h"
#include "Utilities/Expression/CudnnFusedConvolution.h"
#include "Utilities/Expression/DirectConvNdStage.h"
#include "Utilities/Expression/ExecutionDiagnostics.h"
#include "Utilities/Expression/ForwardAsBackwardDataFilterTensor.h"
#include "Utilities/Expression/StampedEquation.h"

#include "cuda_bf16.h"
#include "cuda_fp16.h"
#include "gtest/gtest.h"

#include <chrono>
#include <cmath>
#include <functional>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace std;
namespace Api = Thor;
namespace Impl = ThorImplementation;
using DataType = Impl::DataType;
using json = nlohmann::json;

namespace {

Impl::TensorPlacement cpuPlacement(Impl::TensorPlacement::MemDevices::CPU);

uint64_t tensorNumel(const Impl::Tensor& tensor) {
    uint64_t numel = 1;
    for (uint64_t d : tensor.getDimensions())
        numel *= d;
    return numel;
}



void writeCpuTensor(Impl::Tensor& tensor, const vector<float>& values) {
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

vector<float> readCpuTensor(const Impl::Tensor& tensor) {
    EXPECT_EQ(tensor.getPlacement(), cpuPlacement);

    vector<float> values(tensorNumel(tensor));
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

Impl::Tensor copyTensorToCpu(const Impl::Tensor& tensor, Stream& stream) {
    Impl::Tensor cpuTensor = tensor.clone(cpuPlacement);
    cpuTensor.copyFromAsync(tensor, stream);
    Event copied = stream.putEvent();
    copied.synchronize();
    return cpuTensor;
}

vector<uint8_t> readTensorBytes(const Impl::Tensor& tensor, Stream& stream) {
    Impl::Tensor cpuTensor = copyTensorToCpu(tensor, stream);
    vector<uint8_t> bytes(cpuTensor.getArraySizeInBytes());
    std::memcpy(bytes.data(), cpuTensor.getMemPtr(), bytes.size());
    return bytes;
}

void expectAllClose(
    const vector<float>& actual, const vector<float>& expected, float atol = 8e-2f, float rtol = 8e-2f, const string& what = "") {
    ASSERT_EQ(actual.size(), expected.size());
    for (uint64_t i = 0; i < actual.size(); ++i) {
        const float diff = fabs(actual[i] - expected[i]);
        const float tol = atol + rtol * fabs(expected[i]);
        EXPECT_LE(diff, tol) << what << " mismatch at index " << i << ": actual=" << actual[i] << ", expected=" << expected[i];
    }
}

void setParameterTensor(const shared_ptr<Impl::PhysicalParameter>& parameter, const vector<float>& values, Stream& stream) {
    ASSERT_NE(parameter, nullptr);
    ASSERT_TRUE(parameter->getStorage().has_value());
    Impl::Tensor deviceTensor = parameter->getStorage().value();
    Impl::Tensor cpuTensor = deviceTensor.clone(cpuPlacement);
    writeCpuTensor(cpuTensor, values);
    deviceTensor.copyFromAsync(cpuTensor, stream);
}

uint32_t convOutputDim(uint32_t input, uint32_t stride, uint32_t filter, uint32_t padding) {
    return 1 + (((input + 2 * padding) - filter) / stride);
}

// Conv3d is channels-last: data [N, D, H, W, C] and filters [K, T, R, S, C/groups].
uint64_t ndhwcIndex(uint64_t n, uint64_t c, uint64_t d, uint64_t h, uint64_t w, uint64_t C, uint64_t D, uint64_t H, uint64_t W) {
    return (((n * D + d) * H + h) * W + w) * C + c;
}

uint64_t ktrscIndex(uint64_t k, uint64_t c, uint64_t z, uint64_t r, uint64_t s, uint64_t C, uint64_t Z, uint64_t R, uint64_t S) {
    return (((k * Z + z) * R + r) * S + s) * C + c;
}

uint64_t convolutionFilterIndex(
    uint64_t k, uint64_t c, uint64_t z, uint64_t r, uint64_t s, uint64_t C, uint64_t Z, uint64_t R, uint64_t S) {
    // Match cuDNN's deep-learning convention: convolution layers use cross-correlation,
    // so the filter is addressed in natural (unflipped) tap order.
    return ktrscIndex(k, c, z, r, s, C, Z, R, S);
}

vector<float> conv3dForwardReference(const vector<float>& input,
                                     const vector<float>& weights,
                                     const vector<float>& biases,
                                     uint64_t N,
                                     uint64_t C,
                                     uint64_t D,
                                     uint64_t H,
                                     uint64_t W,
                                     uint64_t K,
                                     uint64_t Z,
                                     uint64_t R,
                                     uint64_t S,
                                     uint64_t strideD,
                                     uint64_t strideH,
                                     uint64_t strideW,
                                     uint64_t padD,
                                     uint64_t padH,
                                     uint64_t padW,
                                     bool hasBias,
                                     uint64_t groups = 1) {
    const uint64_t OD = convOutputDim(D, strideD, Z, padD);
    const uint64_t OH = convOutputDim(H, strideH, R, padH);
    const uint64_t OW = convOutputDim(W, strideW, S, padW);
    vector<float> output(N * K * OD * OH * OW, 0.0f);

    for (uint64_t n = 0; n < N; ++n) {
        for (uint64_t k = 0; k < K; ++k) {
            for (uint64_t od = 0; od < OD; ++od) {
                for (uint64_t oh = 0; oh < OH; ++oh) {
                    for (uint64_t ow = 0; ow < OW; ++ow) {
                        float acc = hasBias ? biases[k] : 0.0f;
                        const uint64_t channelsPerGroup = C / groups;
                        const uint64_t outputsPerGroup = K / groups;
                        const uint64_t group = k / outputsPerGroup;
                        const uint64_t channelBegin = group * channelsPerGroup;
                        for (uint64_t cLocal = 0; cLocal < channelsPerGroup; ++cLocal) {
                            const uint64_t c = channelBegin + cLocal;
                            for (uint64_t z = 0; z < Z; ++z) {
                                const int64_t id = static_cast<int64_t>(od * strideD + z) - static_cast<int64_t>(padD);
                                if (id < 0 || id >= static_cast<int64_t>(D))
                                    continue;
                                for (uint64_t r = 0; r < R; ++r) {
                                    const int64_t ih = static_cast<int64_t>(oh * strideH + r) - static_cast<int64_t>(padH);
                                    if (ih < 0 || ih >= static_cast<int64_t>(H))
                                        continue;
                                    for (uint64_t s = 0; s < S; ++s) {
                                        const int64_t iw = static_cast<int64_t>(ow * strideW + s) - static_cast<int64_t>(padW);
                                        if (iw < 0 || iw >= static_cast<int64_t>(W))
                                            continue;
                                        acc += input[ndhwcIndex(n, c, id, ih, iw, C, D, H, W)] *
                                               weights[convolutionFilterIndex(k, cLocal, z, r, s, channelsPerGroup, Z, R, S)];
                                    }
                                }
                            }
                        }
                        output[ndhwcIndex(n, k, od, oh, ow, K, OD, OH, OW)] = acc;
                    }
                }
            }
        }
    }
    return output;
}

vector<float> conv3dErrorReference(const vector<float>& errorInput,
                                   const vector<float>& weights,
                                   uint64_t N,
                                   uint64_t C,
                                   uint64_t D,
                                   uint64_t H,
                                   uint64_t W,
                                   uint64_t K,
                                   uint64_t Z,
                                   uint64_t R,
                                   uint64_t S,
                                   uint64_t strideD,
                                   uint64_t strideH,
                                   uint64_t strideW,
                                   uint64_t padD,
                                   uint64_t padH,
                                   uint64_t padW,
                                   uint64_t groups = 1) {
    const uint64_t OD = convOutputDim(D, strideD, Z, padD);
    const uint64_t OH = convOutputDim(H, strideH, R, padH);
    const uint64_t OW = convOutputDim(W, strideW, S, padW);
    vector<float> errorOutput(N * C * D * H * W, 0.0f);

    for (uint64_t n = 0; n < N; ++n) {
        for (uint64_t k = 0; k < K; ++k) {
            for (uint64_t od = 0; od < OD; ++od) {
                for (uint64_t oh = 0; oh < OH; ++oh) {
                    for (uint64_t ow = 0; ow < OW; ++ow) {
                        const float dy = errorInput[ndhwcIndex(n, k, od, oh, ow, K, OD, OH, OW)];
                        const uint64_t channelsPerGroup = C / groups;
                        const uint64_t outputsPerGroup = K / groups;
                        const uint64_t group = k / outputsPerGroup;
                        const uint64_t channelBegin = group * channelsPerGroup;
                        for (uint64_t cLocal = 0; cLocal < channelsPerGroup; ++cLocal) {
                            const uint64_t c = channelBegin + cLocal;
                            for (uint64_t z = 0; z < Z; ++z) {
                                const int64_t id = static_cast<int64_t>(od * strideD + z) - static_cast<int64_t>(padD);
                                if (id < 0 || id >= static_cast<int64_t>(D))
                                    continue;
                                for (uint64_t r = 0; r < R; ++r) {
                                    const int64_t ih = static_cast<int64_t>(oh * strideH + r) - static_cast<int64_t>(padH);
                                    if (ih < 0 || ih >= static_cast<int64_t>(H))
                                        continue;
                                    for (uint64_t s = 0; s < S; ++s) {
                                        const int64_t iw = static_cast<int64_t>(ow * strideW + s) - static_cast<int64_t>(padW);
                                        if (iw < 0 || iw >= static_cast<int64_t>(W))
                                            continue;
                                        errorOutput[ndhwcIndex(n, c, id, ih, iw, C, D, H, W)] +=
                                            dy * weights[convolutionFilterIndex(k, cLocal, z, r, s, channelsPerGroup, Z, R, S)];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return errorOutput;
}

vector<float> conv3dWeightGradReference(const vector<float>& input,
                                        const vector<float>& errorInput,
                                        uint64_t N,
                                        uint64_t C,
                                        uint64_t D,
                                        uint64_t H,
                                        uint64_t W,
                                        uint64_t K,
                                        uint64_t Z,
                                        uint64_t R,
                                        uint64_t S,
                                        uint64_t strideD,
                                        uint64_t strideH,
                                        uint64_t strideW,
                                        uint64_t padD,
                                        uint64_t padH,
                                        uint64_t padW,
                                        uint64_t groups = 1) {
    const uint64_t OD = convOutputDim(D, strideD, Z, padD);
    const uint64_t OH = convOutputDim(H, strideH, R, padH);
    const uint64_t OW = convOutputDim(W, strideW, S, padW);
    const uint64_t channelsPerGroup = C / groups;
    const uint64_t outputsPerGroup = K / groups;
    vector<float> grad(K * channelsPerGroup * Z * R * S, 0.0f);

    for (uint64_t k = 0; k < K; ++k) {
        const uint64_t group = k / outputsPerGroup;
        const uint64_t channelBegin = group * channelsPerGroup;
        for (uint64_t cLocal = 0; cLocal < channelsPerGroup; ++cLocal) {
            const uint64_t c = channelBegin + cLocal;
            for (uint64_t z = 0; z < Z; ++z) {
                for (uint64_t r = 0; r < R; ++r) {
                    for (uint64_t s = 0; s < S; ++s) {
                        float acc = 0.0f;
                        for (uint64_t n = 0; n < N; ++n) {
                            for (uint64_t od = 0; od < OD; ++od) {
                                const int64_t id = static_cast<int64_t>(od * strideD + z) - static_cast<int64_t>(padD);
                                if (id < 0 || id >= static_cast<int64_t>(D))
                                    continue;
                                for (uint64_t oh = 0; oh < OH; ++oh) {
                                    const int64_t ih = static_cast<int64_t>(oh * strideH + r) - static_cast<int64_t>(padH);
                                    if (ih < 0 || ih >= static_cast<int64_t>(H))
                                        continue;
                                    for (uint64_t ow = 0; ow < OW; ++ow) {
                                        const int64_t iw = static_cast<int64_t>(ow * strideW + s) - static_cast<int64_t>(padW);
                                        if (iw < 0 || iw >= static_cast<int64_t>(W))
                                            continue;
                                        acc += input[ndhwcIndex(n, c, id, ih, iw, C, D, H, W)] *
                                               errorInput[ndhwcIndex(n, k, od, oh, ow, K, OD, OH, OW)];
                                    }
                                }
                            }
                        }
                        grad[ktrscIndex(k, cLocal, z, r, s, channelsPerGroup, Z, R, S)] = acc;
                    }
                }
            }
        }
    }
    return grad;
}

vector<float> conv3dBiasGradReference(const vector<float>& errorInput, uint64_t N, uint64_t K, uint64_t OD, uint64_t OH, uint64_t OW) {
    vector<float> grad(K, 0.0f);
    for (uint64_t n = 0; n < N; ++n)
        for (uint64_t k = 0; k < K; ++k)
            for (uint64_t od = 0; od < OD; ++od)
                for (uint64_t oh = 0; oh < OH; ++oh)
                    for (uint64_t ow = 0; ow < OW; ++ow)
                        grad[k] += errorInput[ndhwcIndex(n, k, od, oh, ow, K, OD, OH, OW)];
    return grad;
}

vector<float> sgdUpdatedReference(const vector<float>& initial, const vector<float>& rawGradient, uint64_t batchSize, float lr) {
    const float step = lr / static_cast<float>(batchSize);
    vector<float> updated(initial.size());
    for (uint64_t i = 0; i < initial.size(); ++i)
        updated[i] = initial[i] - step * rawGradient[i];
    return updated;
}

vector<float> makeDeterministicValues(uint64_t count, int seed, float scale = 0.125f) {
    vector<float> values(count);
    for (uint64_t i = 0; i < count; ++i) {
        const int centered = static_cast<int>((i * 37 + seed * 19) % 17) - 8;
        const int small = static_cast<int>((i * 11 + seed * 7) % 5) - 2;
        values[i] = static_cast<float>(centered) * scale + static_cast<float>(small) * 0.03125f;
    }
    return values;
}

vector<vector<float>> makeDeterministicPassValues(uint64_t count, int firstSeed, uint32_t numPasses) {
    vector<vector<float>> values;
    values.reserve(numPasses);
    for (uint32_t pass = 0; pass < numPasses; ++pass)
        values.push_back(makeDeterministicValues(count, firstSeed + static_cast<int>(pass)));
    return values;
}

struct PlacedConvolution3dFixture {
    shared_ptr<Api::PlacedNetwork> placedNetwork;
    Impl::StampedNetwork* stampedNetwork = nullptr;
    shared_ptr<Impl::NetworkInput> physicalInput;
    shared_ptr<Impl::NetworkOutput> physicalOutput;
    shared_ptr<Impl::CustomLayer> physicalConvolution;
};

PlacedConvolution3dFixture placeSingleConvolution3dNetwork(Api::Network& network,
                                                           const Api::NetworkInput& apiInput,
                                                           const Api::NetworkOutput& apiOutput,
                                                           const Api::Convolution3d& apiConvolution,
                                                           uint32_t batchSize,
                                                           bool inferenceOnly) {
    PlacedConvolution3dFixture fixture;
    fixture.placedNetwork = network.place(batchSize, inferenceOnly);
    EXPECT_NE(fixture.placedNetwork, nullptr);
    fixture.stampedNetwork = &fixture.placedNetwork->getStampedNetwork(0);

    fixture.physicalInput =
        dynamic_pointer_cast<Impl::NetworkInput>(fixture.stampedNetwork->getPhysicalLayerFromApiLayer(apiInput.getId()));
    fixture.physicalOutput =
        dynamic_pointer_cast<Impl::NetworkOutput>(fixture.stampedNetwork->getPhysicalLayerFromApiLayer(apiOutput.getId()));
    fixture.physicalConvolution =
        dynamic_pointer_cast<Impl::CustomLayer>(fixture.stampedNetwork->getPhysicalLayerFromApiLayer(apiConvolution.getId()));

    EXPECT_NE(fixture.physicalInput, nullptr);
    EXPECT_NE(fixture.physicalOutput, nullptr);
    EXPECT_NE(fixture.physicalConvolution, nullptr);
    return fixture;
}

vector<float> runForward(Impl::NetworkInput& physicalInput,
                         Impl::NetworkOutput& physicalOutput,
                         Impl::Tensor& featureInHost,
                         uint32_t batchSize) {
    physicalInput.forward(featureInHost, false, batchSize);
    Event featureOutReadyEvent = physicalOutput.getOutputReadyEvent();
    featureOutReadyEvent.synchronize();
    return readCpuTensor(physicalOutput.getFeatureOutput().value());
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

}  // namespace


TEST(Convolution3dApi, PlacedSaveLoadRoundTripRestoresBf16FilterBytesAndExecution) {
    constexpr uint32_t batchSize = 2;
    const vector<float> inputValues = {
        1.0f, -2.0f, 0.5f, 3.0f, -0.25f, 4.0f, 2.0f, -1.0f,
        0.75f, 1.5f, -3.0f, 0.25f, 2.5f, -0.5f, 1.0f, -4.0f,
    };
    const vector<float> weightValues = {-1.25f};
    const vector<float> biasValues = {0.75f};
    const string networkName = "conv3d_bf16_parameter_round_trip";
    filesystem::path archiveDir = makeUniqueTestArchiveDir(networkName);

    try {
        Api::Network network(networkName);
        Api::NetworkInput input = Api::NetworkInput::Builder()
                                      .network(network)
                                      .name("input")
                                      .dimensions({2, 2, 2, 1})
                                      .dataType(DataType::BF16)
                                      .build();
        Api::Convolution3d conv = Api::Convolution3d::Builder()
                                      .network(network)
                                      .featureInput(input.getFeatureOutput().value())
                                      .numOutputChannels(1)
                                      .filterDepth(1)
                                      .filterHeight(1)
                                      .filterWidth(1)
                                      .padding(0, 0, 0, 0, 0, 0)
                                      .hasBias(true)
                                      .noActivation()
                                      .build();
        Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                        .network(network)
                                        .name("output")
                                        .inputTensor(conv.getFeatureOutput().value())
                                        .dataType(DataType::BF16)
                                        .build();

        PlacedConvolution3dFixture source = placeSingleConvolution3dNetwork(network, input, output, conv, batchSize, true);
        Stream sourceStream = source.physicalConvolution->getStreams()[0];
        auto sourceWeights = source.physicalConvolution->getParameter("weights");
        auto sourceBiases = source.physicalConvolution->getParameter("biases");
        setParameterTensor(sourceWeights, weightValues, sourceStream);
        setParameterTensor(sourceBiases, biasValues, sourceStream);
        sourceStream.synchronize();
        ASSERT_EQ(sourceWeights->getStorage()->getDataType(), DataType::BF16);
        ASSERT_EQ(sourceBiases->getStorage()->getDataType(), DataType::BF16);
        const vector<uint8_t> sourceWeightBytes = readTensorBytes(sourceWeights->getStorage().value(), sourceStream);
        const vector<uint8_t> sourceBiasBytes = readTensorBytes(sourceBiases->getStorage().value(), sourceStream);

        Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(DataType::BF16, {batchSize, 2, 2, 2, 1}));
        writeCpuTensor(featureInHost, inputValues);
        const vector<float> sourceOutput = runForward(*source.physicalInput, *source.physicalOutput, featureInHost, batchSize);
        source.placedNetwork->save(archiveDir.string(), true, false);

        Api::Network loadedNetwork(networkName);
        loadedNetwork.load(archiveDir.string());
        auto loadedInput = findOnlyLayerOfType<Api::NetworkInput>(loadedNetwork);
        auto loadedConv = findOnlyLayerOfType<Api::Convolution3d>(loadedNetwork);
        auto loadedOutput = findOnlyLayerOfType<Api::NetworkOutput>(loadedNetwork);
        ASSERT_NE(loadedInput, nullptr);
        ASSERT_NE(loadedConv, nullptr);
        ASSERT_NE(loadedOutput, nullptr);
        const json loadedArchitecture = loadedConv->architectureJson();
        EXPECT_EQ(loadedArchitecture.at("parameters").at("weights").at("dtype").get<DataType>(), DataType::BF16);
        EXPECT_EQ(loadedArchitecture.at("parameters").at("biases").at("dtype").get<DataType>(), DataType::BF16);

        PlacedConvolution3dFixture loaded =
            placeSingleConvolution3dNetwork(loadedNetwork, *loadedInput, *loadedOutput, *loadedConv, batchSize, true);
        Stream loadedStream = loaded.physicalConvolution->getStreams()[0];
        auto loadedWeights = loaded.physicalConvolution->getParameter("weights");
        auto loadedBiases = loaded.physicalConvolution->getParameter("biases");
        ASSERT_EQ(loadedWeights->getStorage()->getDataType(), DataType::BF16);
        ASSERT_EQ(loadedBiases->getStorage()->getDataType(), DataType::BF16);
        EXPECT_EQ(readTensorBytes(loadedWeights->getStorage().value(), loadedStream), sourceWeightBytes);
        EXPECT_EQ(readTensorBytes(loadedBiases->getStorage().value(), loadedStream), sourceBiasBytes);

        const vector<float> loadedOutputValues =
            runForward(*loaded.physicalInput, *loaded.physicalOutput, featureInHost, batchSize);
        expectAllClose(loadedOutputValues, sourceOutput, 3e-2f, 3e-2f, "loaded BF16 convolution3d");
    } catch (...) {
        filesystem::remove_all(archiveDir);
        throw;
    }
    filesystem::remove_all(archiveDir);
}

// batchNormalization(): the convolution (no bias, no activation), then BatchNormalization with the layer's activation in
// its kernels (GELU here), then DropOut; the compound layer's output is the last of them. A bias with it is refused.
TEST(Convolution3dApi, BatchNormalizationFollowsTheConvolutionAndTakesTheActivation) {
    Api::Network network("conv3dBatchNorm");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({4, 6, 5, 3}).dataType(DataType::BF16).build();
    const uint32_t layersBefore = network.getNumLayers();
    Api::Convolution3d conv = Api::Convolution3d::Builder()
                                  .network(network)
                                  .featureInput(input.getFeatureOutput().value())
                                  .numOutputChannels(4)
                                  .filterDepth(3)
                                  .filterHeight(3)
                                  .filterWidth(3)
                                  .samePadding()
                                  .activation(Api::Gelu::Builder().build())
                                  .batchNormalization()
                                  .dropOut(0.25f)
                                  .build();

    ASSERT_EQ(network.getNumLayers(), layersBefore + 3);
    const auto inner = dynamic_pointer_cast<Api::Convolution3d>(network.getLayer(layersBefore));
    const auto batchNorm = dynamic_pointer_cast<Api::BatchNormalization>(network.getLayer(layersBefore + 1));
    const auto dropOut = dynamic_pointer_cast<Api::DropOut>(network.getLayer(layersBefore + 2));
    ASSERT_NE(inner, nullptr);
    ASSERT_NE(batchNorm, nullptr);
    ASSERT_NE(dropOut, nullptr);
    const json innerJson = inner->architectureJson();
    EXPECT_TRUE(innerJson.at("activation").is_null());
    EXPECT_FALSE(innerJson.at("has_bias").get<bool>());
    EXPECT_EQ(conv.getId(), inner->getId());
    EXPECT_EQ(batchNorm->getFeatureInput().value(), inner->getFeatureOutput().value());
    EXPECT_NE(dynamic_pointer_cast<Api::Gelu>(batchNorm->getActivation()), nullptr);
    EXPECT_EQ(dropOut->getFeatureInput().value(), batchNorm->getFeatureOutput().value());
    EXPECT_EQ(conv.getFeatureOutput().value(), dropOut->getFeatureOutput().value());
    EXPECT_EQ(conv.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{4, 6, 5, 4}));

    EXPECT_THROW(Api::Convolution3d::Builder()
                     .network(network)
                     .featureInput(input.getFeatureOutput().value())
                     .numOutputChannels(4)
                     .filterDepth(3)
                     .filterHeight(3)
                     .filterWidth(3)
                     .hasBias(true)
                     .batchNormalization()
                     .build(),
                 std::invalid_argument);
}

TEST(Convolution3dApi, DefaultsToSwishAndExplicitNoActivationShape) {
    Api::Network defaultNetwork("conv3dDefaults");
    Api::NetworkInput defaultInput =
        Api::NetworkInput::Builder().network(defaultNetwork).name("input").dimensions({5, 6, 7, 2}).dataType(DataType::FP16).build();
    Api::Convolution3d defaultConv = Api::Convolution3d::Builder()
                                         .network(defaultNetwork)
                                         .featureInput(defaultInput.getFeatureOutput().value())
                                         .numOutputChannels(3)
                                         .filterDepth(3)
                                         .filterHeight(3)
                                         .filterWidth(3)
                                         .padding(1, 1, 1, 1, 1, 1)
                                         .build();

    ASSERT_TRUE(defaultConv.isInitialized());
    EXPECT_EQ(defaultConv.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{5, 6, 7, 3}));
    const json defaultJson = defaultConv.architectureJson();
    ASSERT_TRUE(defaultJson.contains("activation"));
    ASSERT_FALSE(defaultJson.at("activation").is_null());
    EXPECT_EQ(defaultJson.at("activation").at("layer_type").get<string>(), "swish");
    EXPECT_EQ(defaultConv.getComputeDataType(), DataType::FP32);
    EXPECT_EQ(defaultJson.at("compute_data_type").get<DataType>(), DataType::FP32);

    Api::Network explicitNetwork("conv3dExplicit");
    Api::NetworkInput explicitInput =
        Api::NetworkInput::Builder().network(explicitNetwork).name("input").dimensions({5, 6, 7, 2}).dataType(DataType::FP16).build();
    Api::Convolution3d explicitConv = Api::Convolution3d::Builder()
                                          .network(explicitNetwork)
                                          .featureInput(explicitInput.getFeatureOutput().value())
                                          .numOutputChannels(4)
                                          .filterDepth(2)
                                          .filterHeight(3)
                                          .filterWidth(2)
                                          .depthStride(2)
                                          .verticalStride(2)
                                          .horizontalStride(3)
                                          .padding(0, 0, 1, 1, 0, 0)
                                          .hasBias(true)
                                          .noActivation()
                                          .build();

    EXPECT_EQ(explicitConv.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{2, 3, 2, 4}));
    const json explicitJson = explicitConv.architectureJson();
    ASSERT_TRUE(explicitJson.contains("activation"));
    EXPECT_TRUE(explicitJson.at("activation").is_null());
    EXPECT_TRUE(explicitJson.at("has_bias").get<bool>());
}

TEST(Convolution3dApi, ExplicitAsymmetricPaddingStrideAndDilationResolveGeometryAndOutputShape) {
    Api::Network network("conv3dGeneralExplicitGeometry");
    Api::NetworkInput input = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("input")
                                  .dimensions({7, 8, 9, 4})
                                  .dataType(DataType::FP16)
                                  .build();

    Api::Convolution3d conv = Api::Convolution3d::Builder()
                                  .network(network)
                                  .featureInput(input.getFeatureOutput().value())
                                  .numOutputChannels(6)
                                  .filterDepth(3)
                                  .filterHeight(2)
                                  .filterWidth(4)
                                  .depthStride(2)
                                  .verticalStride(1)
                                  .horizontalStride(2)
                                  .depthDilation(2)
                                  .verticalDilation(3)
                                  .horizontalDilation(1)
                                  .padding(1, 3, 2, 0, 0, 2)
                                  .noActivation()
                                  .build();

    EXPECT_EQ(conv.getPaddingMode(), Api::Convolution3dPaddingMode::EXPLICIT);
    EXPECT_EQ(conv.getDepthStride(), 2u);
    EXPECT_EQ(conv.getVerticalStride(), 1u);
    EXPECT_EQ(conv.getHorizontalStride(), 2u);
    EXPECT_EQ(conv.getDepthDilation(), 2u);
    EXPECT_EQ(conv.getVerticalDilation(), 3u);
    EXPECT_EQ(conv.getHorizontalDilation(), 1u);
    EXPECT_EQ(conv.getPaddingFront(), 1u);
    EXPECT_EQ(conv.getPaddingBack(), 3u);
    EXPECT_EQ(conv.getPaddingTop(), 2u);
    EXPECT_EQ(conv.getPaddingBottom(), 0u);
    EXPECT_EQ(conv.getPaddingLeft(), 0u);
    EXPECT_EQ(conv.getPaddingRight(), 2u);
    EXPECT_EQ(conv.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{4, 7, 4, 6}));

    const json j = conv.architectureJson();
    EXPECT_EQ(j.at("version").get<string>(), "1.0.0");
    EXPECT_FALSE(j.contains("depth_padding"));
    EXPECT_FALSE(j.contains("vertical_padding"));
    EXPECT_FALSE(j.contains("horizontal_padding"));
    EXPECT_EQ(j.at("depth_dilation").get<int32_t>(), 2);
    EXPECT_EQ(j.at("vertical_dilation").get<int32_t>(), 3);
    EXPECT_EQ(j.at("horizontal_dilation").get<int32_t>(), 1);
    EXPECT_EQ(j.at("padding_mode").get<string>(), "explicit");
    EXPECT_EQ(j.at("padding_front").get<int32_t>(), 1);
    EXPECT_EQ(j.at("padding_back").get<int32_t>(), 3);
    EXPECT_EQ(j.at("padding_top").get<int32_t>(), 2);
    EXPECT_EQ(j.at("padding_bottom").get<int32_t>(), 0);
    EXPECT_EQ(j.at("padding_left").get<int32_t>(), 0);
    EXPECT_EQ(j.at("padding_right").get<int32_t>(), 2);
}

TEST(Convolution3dApi, SameUpperUsesCeilOutputAndPlacesOddPaddingOnPostSide) {
    Api::Network network("conv3dSameUpperGeometry");
    Api::NetworkInput input = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("input")
                                  .dimensions({6, 7, 8, 2})
                                  .dataType(DataType::FP16)
                                  .build();

    Api::Convolution3d conv = Api::Convolution3d::Builder()
                                  .network(network)
                                  .featureInput(input.getFeatureOutput().value())
                                  .numOutputChannels(3)
                                  .filterDepth(3)
                                  .filterHeight(3)
                                  .filterWidth(3)
                                  .depthStride(2)
                                  .verticalStride(3)
                                  .horizontalStride(2)
                                  .depthDilation(2)
                                  .verticalDilation(1)
                                  .horizontalDilation(2)
                                  .samePadding()
                                  .noActivation()
                                  .build();

    EXPECT_EQ(conv.getPaddingMode(), Api::Convolution3dPaddingMode::SAME_UPPER);
    EXPECT_EQ(conv.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{3, 3, 4, 3}));
    EXPECT_EQ(conv.getPaddingFront(), 1u);
    EXPECT_EQ(conv.getPaddingBack(), 2u);
    EXPECT_EQ(conv.getPaddingTop(), 1u);
    EXPECT_EQ(conv.getPaddingBottom(), 1u);
    EXPECT_EQ(conv.getPaddingLeft(), 1u);
    EXPECT_EQ(conv.getPaddingRight(), 2u);
}

TEST(Convolution3dApi, ExplicitPaddingMayBeLargerThanKernel) {
    Api::Network network("conv3dExplicitPaddingLargerThanKernel");
    Api::NetworkInput input = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("input")
                                  .dimensions({2, 2, 2, 2})
                                  .dataType(DataType::FP16)
                                  .build();

    Api::Convolution3d conv = Api::Convolution3d::Builder()
                                  .network(network)
                                  .featureInput(input.getFeatureOutput().value())
                                  .numOutputChannels(2)
                                  .filterDepth(1)
                                  .filterHeight(1)
                                  .filterWidth(1)
                                  .padding(5, 5, 3, 3, 4, 4)
                                  .dilation(2)
                                  .noActivation()
                                  .build();

    EXPECT_EQ(conv.getPaddingMode(), Api::Convolution3dPaddingMode::EXPLICIT);
    EXPECT_EQ(conv.getPaddingFront(), 5u);
    EXPECT_EQ(conv.getPaddingBack(), 5u);
    EXPECT_EQ(conv.getPaddingTop(), 3u);
    EXPECT_EQ(conv.getPaddingBottom(), 3u);
    EXPECT_EQ(conv.getPaddingLeft(), 4u);
    EXPECT_EQ(conv.getPaddingRight(), 4u);
    EXPECT_EQ(conv.getDepthDilation(), 2u);
    EXPECT_EQ(conv.getVerticalDilation(), 2u);
    EXPECT_EQ(conv.getHorizontalDilation(), 2u);
    EXPECT_EQ(conv.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{12, 8, 10, 2}));
}

TEST(Convolution3dApi, RejectsInvalidEffectiveFilterAndConflictingPaddingModes) {
    Api::Network network("conv3dInvalidEffectiveFilter");
    Api::NetworkInput input = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("input")
                                  .dimensions({3, 3, 3, 2})
                                  .dataType(DataType::FP16)
                                  .build();

    EXPECT_THROW((void)Api::Convolution3d::Builder()
                     .network(network)
                     .featureInput(input.getFeatureOutput().value())
                     .numOutputChannels(2)
                     .filterDepth(3)
                     .filterHeight(1)
                     .filterWidth(1)
                     .depthDilation(2)
                     .validPadding()
                     .noActivation()
                     .build(),
                 std::logic_error);

    Api::Convolution3d::Builder paddingBuilder;
    paddingBuilder.samePadding();
    EXPECT_THROW(paddingBuilder.padding(1, 1, 1, 1, 1, 1), std::logic_error);

    Api::Convolution3d::Builder explicitPaddingBuilder;
    explicitPaddingBuilder.padding(1, 2, 3, 4, 5, 6);
    EXPECT_THROW(explicitPaddingBuilder.padding(1, 1, 1, 1, 1, 1), std::logic_error);
}

TEST(Convolution3dApi, ExplicitTf32ComputeIsUserSelectableAndRequiresFp32Storage) {
    Api::Network network("conv3dTf32");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({6, 6, 6, 4}).dataType(DataType::FP32).build();
    Api::Convolution3d conv = Api::Convolution3d::Builder()
                                  .network(network)
                                  .featureInput(input.getFeatureOutput().value())
                                  .numOutputChannels(8)
                                  .filterDepth(3)
                                  .filterHeight(3)
                                  .filterWidth(3)
                                  .computeDataType(DataType::TF32)
                                  .noActivation()
                                  .build();
    EXPECT_EQ(conv.getComputeDataType(), DataType::TF32);
    EXPECT_EQ(conv.architectureJson().at("compute_data_type").get<DataType>(), DataType::TF32);

    Api::Network fp16Network("conv3dTf32RejectFp16");
    Api::NetworkInput fp16Input =
        Api::NetworkInput::Builder().network(fp16Network).name("input").dimensions({6, 6, 6, 4}).dataType(DataType::FP16).build();
    EXPECT_THROW((void)Api::Convolution3d::Builder()
                     .network(fp16Network)
                     .featureInput(fp16Input.getFeatureOutput().value())
                     .numOutputChannels(8)
                     .filterDepth(3)
                     .filterHeight(3)
                     .filterWidth(3)
                     .computeDataType(DataType::TF32)
                     .noActivation()
                     .build(),
                 std::invalid_argument);
}

TEST(Convolution3dApi, StampsAsPhysicalCustomLayerAllocatesParametersAndSerializesOptimizers) {
    constexpr uint32_t batchSize = 2;
    Api::Network network("conv3dStamp");

    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({5, 5, 5, 8}).dataType(DataType::FP16).build();
    shared_ptr<Api::Sgd> weightsSgd = Api::Sgd::Builder().initialLearningRate(0.01f).decay(0.0f).momentum(0.0f).build();
    shared_ptr<Api::Sgd> biasesSgd = Api::Sgd::Builder().initialLearningRate(0.02f).decay(0.0f).momentum(0.0f).build();
    Api::Convolution3d conv = Api::Convolution3d::Builder()
                                  .network(network)
                                  .featureInput(input.getFeatureOutput().value())
                                  .numOutputChannels(8)
                                  .filterDepth(2)
                                  .filterHeight(3)
                                  .filterWidth(2)
                                  .padding(0, 0, 0, 0, 0, 0)
                                  .hasBias(true)
                                  .weightsOptimizer(weightsSgd)
                                  .biasesOptimizer(biasesSgd)
                                  .noActivation()
                                  .build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(conv.getFeatureOutput().value())
                                    .dataType(DataType::FP16)
                                    .build();

    const json j = conv.architectureJson();
    ASSERT_TRUE(j.contains("parameters"));
    ASSERT_TRUE(j.at("parameters").contains("weights"));
    ASSERT_TRUE(j.at("parameters").contains("biases"));
    EXPECT_EQ(j.at("groups").get<uint32_t>(), 1u);
    ASSERT_TRUE(j.at("parameters").at("weights").contains("optimizer_override"));
    ASSERT_TRUE(j.at("parameters").at("biases").contains("optimizer_override"));

    PlacedConvolution3dFixture fixture = placeSingleConvolution3dNetwork(network, input, output, conv, batchSize, false);
    ASSERT_EQ(fixture.stampedNetwork->getNumTrainableLayers(), 1u);
    EXPECT_EQ(fixture.physicalConvolution->getLayerType(), "CustomLayer<Convolution3d>");
    EXPECT_EQ(fixture.physicalConvolution->listParameters(), (vector<string>{"weights", "biases"}));

    Impl::Tensor weights = fixture.physicalConvolution->getParameter("weights")->getStorage().value();
    Impl::Tensor biases = fixture.physicalConvolution->getParameter("biases")->getStorage().value();
    EXPECT_EQ(weights.getDimensions(), (vector<uint64_t>{8, 2, 3, 2, 8}));
    EXPECT_EQ(biases.getDimensions(), (vector<uint64_t>{8}));
    EXPECT_EQ(weights.getDataType(), DataType::FP16);
    EXPECT_EQ(biases.getDataType(), DataType::FP16);
    EXPECT_TRUE(fixture.physicalConvolution->getParameter("weights")->hasOptimizer());
    EXPECT_TRUE(fixture.physicalConvolution->getParameter("biases")->hasOptimizer());
}


TEST(Convolution3dApi, ThreePassForwardBackwardWithSgdUpdatesWeightsAndBiases) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t C = 8;
    constexpr uint32_t D = 3;
    constexpr uint32_t H = 3;
    constexpr uint32_t W = 3;
    constexpr uint32_t K = 8;
    constexpr uint32_t groups = 2;
    constexpr uint32_t Z = 2;
    constexpr uint32_t R = 2;
    constexpr uint32_t S = 2;
    constexpr uint32_t strideD = 1;
    constexpr uint32_t strideH = 1;
    constexpr uint32_t strideW = 1;
    constexpr uint32_t padD = 0;
    constexpr uint32_t padH = 0;
    constexpr uint32_t padW = 0;
    constexpr uint32_t OD = 2;
    constexpr uint32_t OH = 2;
    constexpr uint32_t OW = 2;
    constexpr float learningRate = 0.1f;
    const DataType dataType = DataType::FP16;

    vector<float> currentWeights = makeDeterministicValues(K * (C / groups) * Z * R * S, 3);
    vector<float> currentBiases = makeDeterministicValues(K, 5);

    const vector<vector<float>> inputsByPass = makeDeterministicPassValues(batchSize * C * D * H * W, 11, 3);
    const vector<vector<float>> errorsByPass = makeDeterministicPassValues(batchSize * K * OD * OH * OW, 23, 3);

    shared_ptr<Api::Sgd> weightsSgd = Api::Sgd::Builder().initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();
    shared_ptr<Api::Sgd> biasesSgd = Api::Sgd::Builder().initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();

    Api::Network network("conv3dThreePasses");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({D, H, W, C}).dataType(dataType).build();
    Api::GradientRivet inputRivet = Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
    Api::Convolution3d conv = Api::Convolution3d::Builder()
                                  .network(network)
                                  .featureInput(inputRivet.getFeatureOutput().value())
                                  .numOutputChannels(K)
                                  .filterDepth(Z)
                                  .filterHeight(R)
                                  .filterWidth(S)
                                  .depthStride(strideD)
                                  .verticalStride(strideH)
                                  .horizontalStride(strideW)
                                  .padding(padD, padD, padH, padH, padW, padW)
                                  .groups(groups)
                                  .hasBias(true)
                                  .weightsOptimizer(weightsSgd)
                                  .biasesOptimizer(biasesSgd)
                                  .noActivation()
                                  .build();
    Api::GradientRivet outputRivet = Api::GradientRivet::Builder().network(network).tensor(conv.getFeatureOutput().value()).build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(outputRivet.getFeatureOutput().value())
                                    .dataType(dataType)
                                    .build();

    PlacedConvolution3dFixture fixture = placeSingleConvolution3dNetwork(network, input, output, conv, batchSize, false);
    EXPECT_EQ(fixture.physicalConvolution->getParameter("weights")->getStorage().value().getDimensions(),
              (vector<uint64_t>{K, Z, R, S, C / groups}));
    ASSERT_TRUE(fixture.physicalConvolution->getGradientUpdateStream().has_value());
    Stream stream = fixture.physicalConvolution->getStreams()[0];
    Stream gradientStream = fixture.physicalConvolution->getGradientUpdateStream().value();

    setParameterTensor(fixture.physicalConvolution->getParameter("weights"), currentWeights, stream);
    setParameterTensor(fixture.physicalConvolution->getParameter("biases"), currentBiases, stream);
    stream.synchronize();

    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, D, H, W, C}));

    for (uint32_t pass = 0; pass < inputsByPass.size(); ++pass) {
        writeCpuTensor(featureInHost, inputsByPass[pass]);
        const vector<float> actualForward = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, batchSize);
        const vector<float> expectedForward = conv3dForwardReference(inputsByPass[pass],
                                                                     currentWeights,
                                                                     currentBiases,
                                                                     batchSize,
                                                                     C,
                                                                     D,
                                                                     H,
                                                                     W,
                                                                     K,
                                                                     Z,
                                                                     R,
                                                                     S,
                                                                     strideD,
                                                                     strideH,
                                                                     strideW,
                                                                     padD,
                                                                     padH,
                                                                     padW,
                                                                     true,
                                                                     groups);
        expectAllClose(actualForward, expectedForward, 1e-1f, 1e-1f, "pass " + to_string(pass) + " feature out");

        ASSERT_GT(fixture.physicalConvolution->getErrorInputs().size(), 0u);
        ASSERT_TRUE(fixture.physicalConvolution->getErrorInputs()[0].has_value());
        ASSERT_GT(fixture.physicalConvolution->getErrorOutputs().size(), 0u);
        ASSERT_TRUE(fixture.physicalConvolution->getErrorOutputs()[0].has_value());

        Impl::Tensor errorInput = fixture.physicalConvolution->getErrorInputs()[0].value();
        Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
        writeCpuTensor(errorInputHost, errorsByPass[pass]);
        errorInput.copyFromAsync(errorInputHost, stream);
        fixture.physicalConvolution->backward(errorInput, batchSize);

        Impl::Tensor errorOutputHost = copyTensorToCpu(fixture.physicalConvolution->getErrorOutputs()[0].value(), stream);
        EXPECT_TRUE(fixture.physicalConvolution->getParameter("weights")->getOptimizer()->getWeightsGradient().has_value())
            << "Convolution3d shared-backward preparation must materialize the weights gradient.";
        EXPECT_TRUE(fixture.physicalConvolution->getParameter("biases")->getOptimizer()->getWeightsGradient().has_value())
            << "Convolution3d shared-backward preparation must materialize the biases gradient.";
        for (const char* parameter : {"weights", "biases"}) {
            EXPECT_EQ(fixture.physicalConvolution->getParameter(parameter)->getOptimizer()->getWeightsGradient()->getDataType(), DataType::FP32)
                << parameter << ": a sum over the batch and every position, out of FP16's range.";
        }
        Impl::Tensor weightsAfterHost =
            copyTensorToCpu(fixture.physicalConvolution->getParameter("weights")->getStorage().value(), gradientStream);
        Impl::Tensor biasesAfterHost =
            copyTensorToCpu(fixture.physicalConvolution->getParameter("biases")->getStorage().value(), gradientStream);
        stream.synchronize();
        gradientStream.synchronize();

        const vector<float> expectedErrorOut = conv3dErrorReference(
            errorsByPass[pass], currentWeights, batchSize, C, D, H, W, K, Z, R, S, strideD, strideH, strideW, padD, padH, padW, groups);
        const vector<float> expectedWeightsGrad = conv3dWeightGradReference(
            inputsByPass[pass], errorsByPass[pass], batchSize, C, D, H, W, K, Z, R, S, strideD, strideH, strideW, padD, padH, padW, groups);
        const vector<float> expectedBiasesGrad = conv3dBiasGradReference(errorsByPass[pass], batchSize, K, OD, OH, OW);
        currentWeights = sgdUpdatedReference(currentWeights, expectedWeightsGrad, batchSize, learningRate);
        currentBiases = sgdUpdatedReference(currentBiases, expectedBiasesGrad, batchSize, learningRate);

        expectAllClose(readCpuTensor(errorOutputHost), expectedErrorOut, 1e-1f, 1e-1f, "pass " + to_string(pass) + " error out");
        expectAllClose(readCpuTensor(weightsAfterHost), currentWeights, 1e-1f, 1e-1f, "pass " + to_string(pass) + " weights after");
        expectAllClose(readCpuTensor(biasesAfterHost), currentBiases, 1e-1f, 1e-1f, "pass " + to_string(pass) + " biases after");
    }
}

TEST(Convolution3dApi, ArchitectureSaveLoadRoundTripPreservesConfigurationAndDeserializedLayerRunsForward) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t C = 8;
    constexpr uint32_t D = 3;
    constexpr uint32_t H = 3;
    constexpr uint32_t W = 3;
    constexpr uint32_t K = 8;
    constexpr uint32_t groups = 4;
    constexpr uint32_t Z = 2;
    constexpr uint32_t R = 2;
    constexpr uint32_t S = 2;
    const DataType dataType = DataType::FP16;

    const vector<float> inputValues = makeDeterministicValues(batchSize * C * D * H * W, 31);
    const vector<float> weightValues = makeDeterministicValues(K * (C / groups) * Z * R * S, 37);
    const vector<float> biasValues = makeDeterministicValues(K, 41);

    const string networkName = "conv3d_arch_round_trip";
    filesystem::path archiveDir = makeUniqueTestArchiveDir(networkName);

    try {
        Api::Network network(networkName);
        Api::NetworkInput input =
            Api::NetworkInput::Builder().network(network).name("input").dimensions({D, H, W, C}).dataType(dataType).build();
        Api::Convolution3d conv = Api::Convolution3d::Builder()
                                      .network(network)
                                      .featureInput(input.getFeatureOutput().value())
                                      .numOutputChannels(K)
                                      .filterDepth(Z)
                                      .filterHeight(R)
                                      .filterWidth(S)
                                      .padding(0, 0, 0, 0, 0, 0)
                                      .groups(groups)
                                      .hasBias(true)
                                      .noActivation()
                                      .build();
        Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                        .network(network)
                                        .name("output")
                                        .inputTensor(conv.getFeatureOutput().value())
                                        .dataType(dataType)
                                        .build();

        network.save(archiveDir.string(), true);

        Api::Network loadedNetwork(networkName);
        loadedNetwork.load(archiveDir.string());

        shared_ptr<Api::NetworkInput> loadedInput = findOnlyLayerOfType<Api::NetworkInput>(loadedNetwork);
        shared_ptr<Api::Convolution3d> loadedConv = findOnlyLayerOfType<Api::Convolution3d>(loadedNetwork);
        shared_ptr<Api::NetworkOutput> loadedOutput = findOnlyLayerOfType<Api::NetworkOutput>(loadedNetwork);
        ASSERT_NE(loadedInput, nullptr);
        ASSERT_NE(loadedConv, nullptr);
        ASSERT_NE(loadedOutput, nullptr);

        const json j = loadedConv->architectureJson();
        EXPECT_EQ(j.at("version").get<string>(), "1.0.0");
        EXPECT_EQ(j.at("layer_type").get<string>(), "convolution_3d");
        EXPECT_EQ(j.at("padding_mode").get<string>(), "explicit");
        EXPECT_EQ(j.at("depth_dilation").get<int32_t>(), 1);
        EXPECT_EQ(j.at("vertical_dilation").get<int32_t>(), 1);
        EXPECT_EQ(j.at("horizontal_dilation").get<int32_t>(), 1);
        EXPECT_EQ(j.at("padding_front").get<int32_t>(), 0);
        EXPECT_EQ(j.at("padding_back").get<int32_t>(), 0);
        EXPECT_EQ(j.at("padding_top").get<int32_t>(), 0);
        EXPECT_EQ(j.at("padding_bottom").get<int32_t>(), 0);
        EXPECT_EQ(j.at("padding_left").get<int32_t>(), 0);
        EXPECT_EQ(j.at("padding_right").get<int32_t>(), 0);
        EXPECT_FALSE(j.contains("depth_padding"));
        EXPECT_FALSE(j.contains("vertical_padding"));
        EXPECT_FALSE(j.contains("horizontal_padding"));
        EXPECT_EQ(j.at("filter_depth").get<uint32_t>(), Z);
        EXPECT_EQ(j.at("filter_height").get<uint32_t>(), R);
        EXPECT_EQ(j.at("filter_width").get<uint32_t>(), S);
        EXPECT_EQ(j.at("num_output_channels").get<uint32_t>(), K);
        EXPECT_EQ(j.at("groups").get<uint32_t>(), groups);
        EXPECT_EQ(j.at("parameters").at("weights").at("shape").get<vector<uint64_t>>(),
                  (vector<uint64_t>{K, Z, R, S, C / groups}));
        EXPECT_EQ(loadedConv->getGroups(), groups);
        EXPECT_TRUE(j.at("has_bias").get<bool>());
        EXPECT_TRUE(j.at("activation").is_null());

        PlacedConvolution3dFixture fixture =
            placeSingleConvolution3dNetwork(loadedNetwork, *loadedInput, *loadedOutput, *loadedConv, batchSize, true);
        Stream stream = fixture.physicalConvolution->getStreams()[0];
        setParameterTensor(fixture.physicalConvolution->getParameter("weights"), weightValues, stream);
        setParameterTensor(fixture.physicalConvolution->getParameter("biases"), biasValues, stream);
        stream.synchronize();

        Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, D, H, W, C}));
        writeCpuTensor(featureInHost, inputValues);

        const vector<float> actual = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, batchSize);
        const vector<float> expected =
            conv3dForwardReference(inputValues, weightValues, biasValues, batchSize, C, D, H, W, K, Z, R, S, 1, 1, 1, 0, 0, 0, true, groups);
        expectAllClose(actual, expected, 1e-1f, 1e-1f, "loaded conv3d output");
    } catch (...) {
        filesystem::remove_all(archiveDir);
        throw;
    }
    filesystem::remove_all(archiveDir);
}

TEST(Convolution3dApi, ArchitectureSaveLoadRoundTripPreservesGeneralExplicitSpatialGeometry) {
    const string networkName = "conv3d_general_spatial_arch_round_trip";
    filesystem::path archiveDir = makeUniqueTestArchiveDir(networkName);

    try {
        Api::Network network(networkName);
        Api::NetworkInput input = Api::NetworkInput::Builder()
                                      .network(network)
                                      .name("input")
                                      .dimensions({7, 8, 9, 4})
                                      .dataType(DataType::FP16)
                                      .build();
        Api::Convolution3d conv = Api::Convolution3d::Builder()
                                      .network(network)
                                      .featureInput(input.getFeatureOutput().value())
                                      .numOutputChannels(6)
                                      .filterDepth(3)
                                      .filterHeight(2)
                                      .filterWidth(4)
                                      .depthStride(2)
                                      .verticalStride(1)
                                      .horizontalStride(2)
                                      .depthDilation(2)
                                      .verticalDilation(3)
                                      .horizontalDilation(1)
                                      .padding(1, 3, 2, 0, 0, 2)
                                      .groups(2)
                                      .noActivation()
                                      .build();
        Api::NetworkOutput::Builder()
            .network(network)
            .name("output")
            .inputTensor(conv.getFeatureOutput().value())
            .dataType(DataType::FP16)
            .build();

        network.save(archiveDir.string(), true);

        Api::Network loadedNetwork(networkName);
        loadedNetwork.load(archiveDir.string());
        shared_ptr<Api::Convolution3d> loadedConv = findOnlyLayerOfType<Api::Convolution3d>(loadedNetwork);
        ASSERT_NE(loadedConv, nullptr);

        const json j = loadedConv->architectureJson();
        EXPECT_EQ(j.at("version").get<string>(), "1.0.0");
        EXPECT_EQ(j.at("padding_mode").get<string>(), "explicit");
        EXPECT_EQ(j.at("depth_stride").get<int32_t>(), 2);
        EXPECT_EQ(j.at("vertical_stride").get<int32_t>(), 1);
        EXPECT_EQ(j.at("horizontal_stride").get<int32_t>(), 2);
        EXPECT_EQ(j.at("depth_dilation").get<int32_t>(), 2);
        EXPECT_EQ(j.at("vertical_dilation").get<int32_t>(), 3);
        EXPECT_EQ(j.at("horizontal_dilation").get<int32_t>(), 1);
        EXPECT_EQ(j.at("padding_front").get<int32_t>(), 1);
        EXPECT_EQ(j.at("padding_back").get<int32_t>(), 3);
        EXPECT_EQ(j.at("padding_top").get<int32_t>(), 2);
        EXPECT_EQ(j.at("padding_bottom").get<int32_t>(), 0);
        EXPECT_EQ(j.at("padding_left").get<int32_t>(), 0);
        EXPECT_EQ(j.at("padding_right").get<int32_t>(), 2);
        EXPECT_EQ(j.at("groups").get<uint32_t>(), 2u);
        EXPECT_EQ(loadedConv->getPaddingMode(), Api::Convolution3dPaddingMode::EXPLICIT);
        EXPECT_EQ(loadedConv->getDepthDilation(), 2u);
        EXPECT_EQ(loadedConv->getVerticalDilation(), 3u);
        EXPECT_EQ(loadedConv->getHorizontalDilation(), 1u);
        EXPECT_EQ(loadedConv->getPaddingFront(), 1u);
        EXPECT_EQ(loadedConv->getPaddingBack(), 3u);
        EXPECT_EQ(loadedConv->getPaddingTop(), 2u);
        EXPECT_EQ(loadedConv->getPaddingBottom(), 0u);
        EXPECT_EQ(loadedConv->getPaddingLeft(), 0u);
        EXPECT_EQ(loadedConv->getPaddingRight(), 2u);
    } catch (...) {
        filesystem::remove_all(archiveDir);
        throw;
    }
    filesystem::remove_all(archiveDir);
}

TEST(Convolution3dApi, ArchitectureSaveLoadRoundTripPreservesSameUpperModeAndResolvedPadding) {
    const string networkName = "conv3d_same_upper_arch_round_trip";
    filesystem::path archiveDir = makeUniqueTestArchiveDir(networkName);

    try {
        Api::Network network(networkName);
        Api::NetworkInput input = Api::NetworkInput::Builder()
                                      .network(network)
                                      .name("input")
                                      .dimensions({6, 7, 8, 2})
                                      .dataType(DataType::FP16)
                                      .build();
        Api::Convolution3d conv = Api::Convolution3d::Builder()
                                      .network(network)
                                      .featureInput(input.getFeatureOutput().value())
                                      .numOutputChannels(3)
                                      .filterDepth(3)
                                      .filterHeight(3)
                                      .filterWidth(3)
                                      .depthStride(2)
                                      .verticalStride(3)
                                      .horizontalStride(2)
                                      .depthDilation(2)
                                      .verticalDilation(1)
                                      .horizontalDilation(2)
                                      .samePadding()
                                      .noActivation()
                                      .build();
        Api::NetworkOutput::Builder()
            .network(network)
            .name("output")
            .inputTensor(conv.getFeatureOutput().value())
            .dataType(DataType::FP16)
            .build();

        network.save(archiveDir.string(), true);

        Api::Network loadedNetwork(networkName);
        loadedNetwork.load(archiveDir.string());
        shared_ptr<Api::Convolution3d> loadedConv = findOnlyLayerOfType<Api::Convolution3d>(loadedNetwork);
        ASSERT_NE(loadedConv, nullptr);

        const json j = loadedConv->architectureJson();
        EXPECT_EQ(j.at("version").get<string>(), "1.0.0");
        EXPECT_EQ(j.at("padding_mode").get<string>(), "same_upper");
        EXPECT_EQ(j.at("depth_dilation").get<int32_t>(), 2);
        EXPECT_EQ(j.at("vertical_dilation").get<int32_t>(), 1);
        EXPECT_EQ(j.at("horizontal_dilation").get<int32_t>(), 2);
        EXPECT_EQ(j.at("padding_front").get<int32_t>(), 1);
        EXPECT_EQ(j.at("padding_back").get<int32_t>(), 2);
        EXPECT_EQ(j.at("padding_top").get<int32_t>(), 1);
        EXPECT_EQ(j.at("padding_bottom").get<int32_t>(), 1);
        EXPECT_EQ(j.at("padding_left").get<int32_t>(), 1);
        EXPECT_EQ(j.at("padding_right").get<int32_t>(), 2);
        EXPECT_EQ(loadedConv->getPaddingMode(), Api::Convolution3dPaddingMode::SAME_UPPER);
    } catch (...) {
        filesystem::remove_all(archiveDir);
        throw;
    }
    filesystem::remove_all(archiveDir);
}

TEST(Convolution3dApi, DeserializeRejectsPaddingModeGeometryMismatch) {
    Api::Network network("conv3d_reject_serialized_padding_mismatch");
    Api::NetworkInput input = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("input")
                                  .dimensions({6, 7, 8, 2})
                                  .dataType(DataType::FP16)
                                  .build();

    Api::Convolution3d validConv = Api::Convolution3d::Builder()
                                       .network(network)
                                       .featureInput(input.getFeatureOutput().value())
                                       .numOutputChannels(3)
                                       .filterDepth(3)
                                       .filterHeight(3)
                                       .filterWidth(3)
                                       .validPadding()
                                       .noActivation()
                                       .build();
    json invalidValid = validConv.architectureJson();
    invalidValid["padding_front"] = 1;
    shared_ptr<thor_file::TarReader> archiveReader;
    EXPECT_THROW(Api::Convolution3d::deserialize(archiveReader, invalidValid, &network), runtime_error);

    Api::Convolution3d sameConv = Api::Convolution3d::Builder()
                                      .network(network)
                                      .featureInput(input.getFeatureOutput().value())
                                      .numOutputChannels(3)
                                      .filterDepth(3)
                                      .filterHeight(3)
                                      .filterWidth(3)
                                      .depthStride(2)
                                      .verticalStride(3)
                                      .horizontalStride(2)
                                      .depthDilation(2)
                                      .verticalDilation(1)
                                      .horizontalDilation(2)
                                      .samePadding()
                                      .noActivation()
                                      .build();
    json invalidSame = sameConv.architectureJson();
    invalidSame["padding_right"] = invalidSame.at("padding_right").get<int32_t>() + 1;
    EXPECT_THROW(Api::Convolution3d::deserialize(archiveReader, invalidSame, &network), runtime_error);
}

TEST(Convolution3dApi, MultiInputEpilogueRunsForwardBackwardResidualAddAndUpdatesWeights) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t C = 1;
    constexpr uint32_t D = 2;
    constexpr uint32_t H = 2;
    constexpr uint32_t W = 2;
    constexpr uint32_t K = 1;
    constexpr uint32_t Z = 1;
    constexpr uint32_t R = 1;
    constexpr uint32_t S = 1;
    constexpr uint32_t strideD = 1;
    constexpr uint32_t strideH = 1;
    constexpr uint32_t strideW = 1;
    constexpr uint32_t padD = 0;
    constexpr uint32_t padH = 0;
    constexpr uint32_t padW = 0;
    constexpr float learningRate = 0.1f;
    const DataType dataType = DataType::FP16;

    const vector<float> inputValues = {
        1.0f, 2.0f, -1.0f, 0.5f,
        -0.5f, 1.5f, 2.5f, -2.0f,
        0.25f, -1.5f, 0.75f, 1.25f,
        0.0f, -0.25f, 2.0f, 1.0f,
    };
    const vector<float> residualValues = {
        0.25f, -0.50f, 0.75f, 1.0f,
        -1.25f, 1.50f, -0.25f, 0.50f,
        -0.75f, 1.25f, -1.50f, 0.25f,
        -0.50f, 0.75f, -1.0f, 0.5f,
    };
    const vector<float> upstreamErrors = {
        0.5f, -1.0f, 1.5f, -0.25f,
        0.75f, -1.25f, 1.0f, 0.25f,
        -0.5f, -1.5f, 0.5f, 0.25f,
        1.25f, -0.75f, 1.0f, 0.5f,
    };
    const vector<float> initialWeights = {2.0f};

    shared_ptr<Api::Sgd> weightsSgd = Api::Sgd::Builder().initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();

    Api::Network network("conv3dMultiInputEpilogueForwardBackward");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({D, H, W, C}).dataType(dataType).build();
    Api::NetworkInput residual =
        Api::NetworkInput::Builder().network(network).name("residual").dimensions({D, H, W, K}).dataType(dataType).build();
    Api::GradientRivet inputRivet = Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
    Api::GradientRivet residualRivet = Api::GradientRivet::Builder().network(network).tensor(residual.getFeatureOutput().value()).build();

    Impl::Expression convOutput = Api::Convolution3d::epilogueInput(DataType::FP32, dataType);
    Impl::Expression residualInput = Api::Convolution3d::epilogueAuxInput("residual", DataType::FP32, dataType);
    Api::Convolution3d conv = Api::Convolution3d::Builder()
                                  .network(network)
                                  .featureInput(inputRivet.getFeatureOutput().value())
                                  .numOutputChannels(K)
                                  .filterDepth(Z)
                                  .filterHeight(R)
                                  .filterWidth(S)
                                  .depthStride(strideD)
                                  .verticalStride(strideH)
                                  .horizontalStride(strideW)
                                  .padding(padD, padD, padH, padH, padW, padW)
                                  .hasBias(false)
                                  .weightsOptimizer(weightsSgd)
                                  .noActivation()
                                  .epilogueInput("residual", residualRivet.getFeatureOutput().value())
                                  .epilogue(convOutput + residualInput)
                                  .build();
    Api::GradientRivet outputRivet = Api::GradientRivet::Builder().network(network).tensor(conv.getFeatureOutput().value()).build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(outputRivet.getFeatureOutput().value())
                                    .dataType(dataType)
                                    .build();

    shared_ptr<Api::PlacedNetwork> placedNetwork = network.place(batchSize, /*inferenceOnly=*/false);
    ASSERT_NE(placedNetwork, nullptr);
    Impl::StampedNetwork& stampedNetwork = placedNetwork->getStampedNetwork(0);
    auto physicalInput = dynamic_pointer_cast<Impl::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(input.getId()));
    auto physicalResidual = dynamic_pointer_cast<Impl::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(residual.getId()));
    auto physicalOutput = dynamic_pointer_cast<Impl::NetworkOutput>(stampedNetwork.getPhysicalLayerFromApiLayer(output.getId()));
    auto physicalConvolution = dynamic_pointer_cast<Impl::CustomLayer>(stampedNetwork.getPhysicalLayerFromApiLayer(conv.getId()));
    ASSERT_NE(physicalInput, nullptr);
    ASSERT_NE(physicalResidual, nullptr);
    ASSERT_NE(physicalOutput, nullptr);
    ASSERT_NE(physicalConvolution, nullptr);
    ASSERT_TRUE(physicalConvolution->getGradientUpdateStream().has_value());

    Stream stream = physicalConvolution->getStreams()[0];
    Stream gradientStream = physicalConvolution->getGradientUpdateStream().value();
    setParameterTensor(physicalConvolution->getParameter("weights"), initialWeights, stream);
    stream.synchronize();

    Impl::Tensor inputHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, D, H, W, C}));
    Impl::Tensor residualHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, D, H, W, K}));
    writeCpuTensor(inputHost, inputValues);
    writeCpuTensor(residualHost, residualValues);

    physicalInput->forward(inputHost, false, batchSize);
    physicalResidual->forward(residualHost, false, batchSize);
    Event outputReady = physicalOutput->getOutputReadyEvent();
    outputReady.synchronize();

    vector<float> expectedForward = conv3dForwardReference(inputValues,
                                                           initialWeights,
                                                           {},
                                                           batchSize,
                                                           C,
                                                           D,
                                                           H,
                                                           W,
                                                           K,
                                                           Z,
                                                           R,
                                                           S,
                                                           strideD,
                                                           strideH,
                                                           strideW,
                                                           padD,
                                                           padH,
                                                           padW,
                                                           false);
    for (uint64_t i = 0; i < expectedForward.size(); ++i) {
        expectedForward[i] += residualValues[i];
    }
    expectAllClose(readCpuTensor(physicalOutput->getFeatureOutput().value()), expectedForward, 8e-2f, 8e-2f,
                   "conv3d residual epilogue forward");

    ASSERT_EQ(physicalConvolution->getErrorInputs().size(), 1u);
    ASSERT_TRUE(physicalConvolution->getErrorInputs()[0].has_value());
    ASSERT_EQ(physicalConvolution->getErrorOutputs().size(), 2u)
        << "Multi-input epilogue backward must produce gradients for the primary convolution input and auxiliary residual input.";
    ASSERT_TRUE(physicalConvolution->getErrorOutputs()[0].has_value());
    ASSERT_TRUE(physicalConvolution->getErrorOutputs()[1].has_value());

    Impl::Tensor errorInput = physicalConvolution->getErrorInputs()[0].value();
    Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
    writeCpuTensor(errorInputHost, upstreamErrors);
    errorInput.copyFromAsync(errorInputHost, stream);
    physicalConvolution->backward(errorInput, batchSize);

    Impl::Tensor primaryErrorOutputHost = copyTensorToCpu(physicalConvolution->getErrorOutputs()[0].value(), stream);
    Impl::Tensor residualErrorOutputHost = copyTensorToCpu(physicalConvolution->getErrorOutputs()[1].value(), stream);
    Impl::Tensor weightsAfterHost = copyTensorToCpu(physicalConvolution->getParameter("weights")->getStorage().value(), gradientStream);
    stream.synchronize();
    gradientStream.synchronize();

    const vector<float> expectedPrimaryError = conv3dErrorReference(upstreamErrors,
                                                                    initialWeights,
                                                                    batchSize,
                                                                    C,
                                                                    D,
                                                                    H,
                                                                    W,
                                                                    K,
                                                                    Z,
                                                                    R,
                                                                    S,
                                                                    strideD,
                                                                    strideH,
                                                                    strideW,
                                                                    padD,
                                                                    padH,
                                                                    padW);
    const vector<float> expectedWeightsGrad = conv3dWeightGradReference(inputValues,
                                                                        upstreamErrors,
                                                                        batchSize,
                                                                        C,
                                                                        D,
                                                                        H,
                                                                        W,
                                                                        K,
                                                                        Z,
                                                                        R,
                                                                        S,
                                                                        strideD,
                                                                        strideH,
                                                                        strideW,
                                                                        padD,
                                                                        padH,
                                                                        padW);
    const vector<float> expectedWeightsAfter = sgdUpdatedReference(initialWeights, expectedWeightsGrad, batchSize, learningRate);

    expectAllClose(readCpuTensor(primaryErrorOutputHost), expectedPrimaryError, 8e-2f, 8e-2f,
                   "conv3d residual epilogue primary error out");
    expectAllClose(readCpuTensor(residualErrorOutputHost), upstreamErrors, 8e-2f, 8e-2f,
                   "conv3d residual epilogue auxiliary residual error out");
    expectAllClose(readCpuTensor(weightsAfterHost), expectedWeightsAfter, 8e-2f, 8e-2f,
                   "conv3d residual epilogue weights after");
}

// Rule: depthwise convolutions whose forward and gradients the direct kernels hold run on them; the others they cover
// run on the faster of them and cuDNN, timed when the layer is placed; every other is cuDNN's.
TEST(Convolution3dApi, DepthwiseConvolutionsTakeTheDirectKernel) {
    const auto layer = [](DataType dtype, uint32_t channels, uint32_t outputs, uint32_t groups, uint32_t filter, auto configure) {
        Api::Network network("conv3d_direct_rule");
        Api::NetworkInput input =
            Api::NetworkInput::Builder().network(network).name("input").dimensions({8, 9, 10, channels}).dataType(dtype).build();
        Api::Convolution3d::Builder builder;
        builder.network(network)
            .featureInput(input.getFeatureOutput().value())
            .numOutputChannels(outputs)
            .filterDepth(filter)
            .filterHeight(filter)
            .filterWidth(filter)
            .groups(groups)
            .hasBias(true);
        configure(builder);
        return builder.build();
    };
    const auto direct = [&](DataType dtype, uint32_t channels, uint32_t outputs, uint32_t groups, uint32_t filter, auto configure) {
        return layer(dtype, channels, outputs, groups, filter, configure).usesDirectKernel();
    };
    const auto contested = [&](DataType dtype, uint32_t channels, uint32_t outputs, uint32_t groups, uint32_t filter, auto configure) {
        return layer(dtype, channels, outputs, groups, filter, configure).contestsDirectKernel();
    };
    const auto same = [](Api::Convolution3d::Builder& b) { b.samePadding(); };
    EXPECT_TRUE(direct(DataType::BF16, 16, 16, 16, 3, same));  // Swish, the default
    EXPECT_TRUE(direct(DataType::BF16, 16, 16, 16, 3, [](auto& b) { b.samePadding().activation(Api::Gelu::Builder().build()); }));
    EXPECT_TRUE(direct(DataType::FP16, 16, 16, 16, 3, same));
    EXPECT_TRUE(direct(DataType::FP32, 16, 16, 16, 3, same));
    EXPECT_TRUE(direct(DataType::BF16, 16, 16, 16, 3, [](auto& b) { b.samePadding().noActivation(); }));
    EXPECT_TRUE(direct(DataType::BF16, 16, 16, 16, 3, [](auto& b) { b.samePadding().noActivation().epilogue(Api::Convolution3d::epilogueInput().relu()); }));
    EXPECT_TRUE(direct(DataType::BF16, 16, 16, 16, 3, [](auto& b) { b.samePadding().depthStride(2).verticalStride(2).horizontalStride(2); }));
    EXPECT_TRUE(direct(DataType::BF16, 16, 16, 16, 3, [](auto& b) { b.validPadding(); }));
    EXPECT_TRUE(direct(DataType::BF16, 16, 16, 16, 5, same));  // in parts cut on the middle axis, its gradient too
    EXPECT_FALSE(direct(DataType::BF16, 16, 16, 8, 3, same));   // 2 in, 2 out a group
    EXPECT_FALSE(direct(DataType::BF16, 16, 32, 16, 3, same));  // a depth multiplier
    EXPECT_FALSE(direct(DataType::BF16, 16, 16, 1, 3, same));   // channel mixing
    // Not depthwise and covered (at rank 3: a few channels a group): the faster of the two when the layer is placed.
    EXPECT_TRUE(contested(DataType::BF16, 16, 16, 8, 3, same));
    EXPECT_TRUE(contested(DataType::FP32, 16, 16, 4, 3, same));  // 4 a group
    EXPECT_TRUE(contested(DataType::BF16, 16, 16, 4, 3, [](auto& b) { b.samePadding().depthStride(2).verticalStride(2).horizontalStride(2); }));
    EXPECT_FALSE(contested(DataType::BF16, 16, 16, 16, 3, same));  // depthwise: the direct kernels'
    EXPECT_FALSE(contested(DataType::BF16, 16, 16, 1, 3, same));   // 16 a group at 3 x 3 x 3: cuDNN's
}

// A depthwise layer with a bias trains on the direct kernels, kept and at stride 2: its output, its error output and its
// updated weights and biases over three passes of SGD are the definition's (the grouped references with a group a
// channel).
TEST(Convolution3dApi, DepthwiseTrainsOnTheDirectKernel) {
    constexpr uint32_t batchSize = 2, C = 8, D = 4, H = 5, W = 6, Z = 3, R = 3, S = 3, pad = 1;
    constexpr float learningRate = 0.1f;
    const DataType dataType = DataType::FP32;
    for (const uint32_t stride : {1u, 2u}) {
        SCOPED_TRACE("stride " + to_string(stride));
        const uint32_t OD = convOutputDim(D, stride, Z, pad), OH = convOutputDim(H, stride, R, pad), OW = convOutputDim(W, stride, S, pad);
        vector<float> currentWeights = makeDeterministicValues(C * Z * R * S, 3);
        vector<float> currentBiases = makeDeterministicValues(C, 5);
        const vector<vector<float>> inputsByPass = makeDeterministicPassValues(batchSize * C * D * H * W, 11, 3);
        const vector<vector<float>> errorsByPass = makeDeterministicPassValues(batchSize * C * OD * OH * OW, 23, 3);

        shared_ptr<Api::Sgd> weightsSgd = Api::Sgd::Builder().initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();
        shared_ptr<Api::Sgd> biasesSgd = Api::Sgd::Builder().initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();
        Api::Network network("conv3dDepthwiseDirect");
        Api::NetworkInput input =
            Api::NetworkInput::Builder().network(network).name("input").dimensions({D, H, W, C}).dataType(dataType).build();
        Api::GradientRivet inputRivet = Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
        Api::Convolution3d conv = Api::Convolution3d::Builder()
                                      .network(network)
                                      .featureInput(inputRivet.getFeatureOutput().value())
                                      .numOutputChannels(C)
                                      .filterDepth(Z)
                                      .filterHeight(R)
                                      .filterWidth(S)
                                      .depthStride(stride)
                                      .verticalStride(stride)
                                      .horizontalStride(stride)
                                      .padding(pad, pad, pad, pad, pad, pad)
                                      .groups(C)
                                      .hasBias(true)
                                      .weightsOptimizer(weightsSgd)
                                      .biasesOptimizer(biasesSgd)
                                      .noActivation()
                                      .build();
        ASSERT_TRUE(conv.usesDirectKernel());
        Api::GradientRivet outputRivet = Api::GradientRivet::Builder().network(network).tensor(conv.getFeatureOutput().value()).build();
        Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                        .network(network)
                                        .name("output")
                                        .inputTensor(outputRivet.getFeatureOutput().value())
                                        .dataType(dataType)
                                        .build();

        PlacedConvolution3dFixture fixture = placeSingleConvolution3dNetwork(network, input, output, conv, batchSize, false);
        ASSERT_TRUE(fixture.physicalConvolution->getGradientUpdateStream().has_value());
        Stream stream = fixture.physicalConvolution->getStreams()[0];
        Stream gradientStream = fixture.physicalConvolution->getGradientUpdateStream().value();
        setParameterTensor(fixture.physicalConvolution->getParameter("weights"), currentWeights, stream);
        setParameterTensor(fixture.physicalConvolution->getParameter("biases"), currentBiases, stream);
        stream.synchronize();

        Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, D, H, W, C}));
        for (uint32_t pass = 0; pass < inputsByPass.size(); ++pass) {
            writeCpuTensor(featureInHost, inputsByPass[pass]);
            const vector<float> actualForward = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, batchSize);
            const vector<float> expectedForward = conv3dForwardReference(inputsByPass[pass], currentWeights, currentBiases, batchSize, C, D, H, W, C, Z,
                                                                         R, S, stride, stride, stride, pad, pad, pad, true, C);
            expectAllClose(actualForward, expectedForward, 1e-4f, 1e-4f, "pass " + to_string(pass) + " feature out");

            Impl::Tensor errorInput = fixture.physicalConvolution->getErrorInputs()[0].value();
            Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
            writeCpuTensor(errorInputHost, errorsByPass[pass]);
            errorInput.copyFromAsync(errorInputHost, stream);
            fixture.physicalConvolution->backward(errorInput, batchSize);

            Impl::Tensor errorOutputHost = copyTensorToCpu(fixture.physicalConvolution->getErrorOutputs()[0].value(), stream);
            Impl::Tensor weightsAfterHost =
                copyTensorToCpu(fixture.physicalConvolution->getParameter("weights")->getStorage().value(), gradientStream);
            Impl::Tensor biasesAfterHost =
                copyTensorToCpu(fixture.physicalConvolution->getParameter("biases")->getStorage().value(), gradientStream);
            stream.synchronize();
            gradientStream.synchronize();

            const vector<float> expectedErrorOut = conv3dErrorReference(
                errorsByPass[pass], currentWeights, batchSize, C, D, H, W, C, Z, R, S, stride, stride, stride, pad, pad, pad, C);
            const vector<float> expectedWeightsGrad = conv3dWeightGradReference(
                inputsByPass[pass], errorsByPass[pass], batchSize, C, D, H, W, C, Z, R, S, stride, stride, stride, pad, pad, pad, C);
            const vector<float> expectedBiasesGrad = conv3dBiasGradReference(errorsByPass[pass], batchSize, C, OD, OH, OW);
            currentWeights = sgdUpdatedReference(currentWeights, expectedWeightsGrad, batchSize, learningRate);
            currentBiases = sgdUpdatedReference(currentBiases, expectedBiasesGrad, batchSize, learningRate);
            expectAllClose(readCpuTensor(errorOutputHost), expectedErrorOut, 1e-4f, 1e-4f, "pass " + to_string(pass) + " error out");
            expectAllClose(readCpuTensor(weightsAfterHost), currentWeights, 1e-4f, 1e-4f, "pass " + to_string(pass) + " weights after");
            expectAllClose(readCpuTensor(biasesAfterHost), currentBiases, 1e-4f, 1e-4f, "pass " + to_string(pass) + " biases after");
        }
    }
}

namespace {

// The forward's form for a test's scope (ConvNdLayerContest.h), the environment's after it.
class ScopedForwardAsBackwardData {
   public:
    explicit ScopedForwardAsBackwardData(Impl::ConvForwardAsBackwardData setting) { Impl::setConvForwardAsBackwardDataForTests(setting); }
    ~ScopedForwardAsBackwardData() { Impl::setConvForwardAsBackwardDataForTests(std::nullopt); }
    ScopedForwardAsBackwardData(const ScopedForwardAsBackwardData&) = delete;
    ScopedForwardAsBackwardData& operator=(const ScopedForwardAsBackwardData&) = delete;
};

// A grouped 3x3x3 with a bias on [N, D, H, W, C], NetworkInput -> the layer -> NetworkOutput: 8 channels to 12 in 2
// groups (4 inputs and 6 outputs a group, so the two are not interchangeable), depth 2 as a 3-d ResNeXt's third stage.
struct GroupedForwardCase {
    static constexpr uint32_t batchSize = 2, C = 8, K = 12, groups = 2, D = 2, H = 3, W = 4, Z = 3, R = 3, S = 3;
    static constexpr float learningRate = 0.1f;
    // What follows the bias. No sum of the case is within 1e-3 of zero, ReLU's kink (the references on the host).
    enum class After { NOTHING, RELU, TANH };
    vector<float> weights = makeDeterministicValues(K * Z * R * S * (C / groups), 3);
    vector<float> biases = makeDeterministicValues(K, 5);
    vector<float> input = makeDeterministicValues(batchSize * D * H * W * C, 11);

    vector<float> reference(uint32_t stride) const {
        return conv3dForwardReference(input, weights, biases, batchSize, C, D, H, W, K, Z, R, S, stride, stride, stride, 1, 1, 1, true, groups);
    }

    // What a pass of the layer gave: its output and its forward plan's stage kinds, '|' between them; after a training
    // step (an upstream gradient given) the gradient it hands back and its parameters after SGD's update too.
    struct Pass {
        vector<float> output, errorOutput, weightsAfter, biasesAfter;
        string stages;
    };

    // The layer's output and its forward plan's stage kinds.
    void run(uint32_t stride, bool inferenceOnly, vector<float>& output, string& stages) const {
        Pass pass;
        ASSERT_NO_FATAL_FAILURE(run(stride, inferenceOnly, After::NOTHING, nullptr, pass));
        output = pass.output;
        stages = pass.stages;
    }

    // A forward and, where upstream is given (a training placement's), a backward with that gradient of the output.
    // afterForward, where given, is called with the placed layer and the input once the forward's results are in `pass`.
    void run(uint32_t stride,
             bool inferenceOnly,
             After after,
             const vector<float>* upstream,
             Pass& pass,
             const std::function<void(PlacedConvolution3dFixture&, Impl::Tensor&)>& afterForward = {}) const {
        // Its values are held to 1e-4: cuDNN's graph of the convolution with its bias may use TF32 tensor cores.
        const Impl::ScopedCudnnFusedGraph never(Impl::CudnnFusedGraph::Never);
        Api::Network network("conv3dGroupedForward");
        Api::NetworkInput networkInput =
            Api::NetworkInput::Builder().network(network).name("input").dimensions({D, H, W, C}).dataType(DataType::FP32).build();
        // A training placement wants optimizers, and gradients on both sides of the layer.
        Api::Tensor layerInput = networkInput.getFeatureOutput().value();
        if (!inferenceOnly) {
            layerInput = Api::GradientRivet::Builder().network(network).tensor(layerInput).build().getFeatureOutput().value();
        }
        Api::Convolution3d::Builder builder;
        builder.network(network)
            .featureInput(layerInput)
            .numOutputChannels(K)
            .filterDepth(Z)
            .filterHeight(R)
            .filterWidth(S)
            .depthStride(stride)
            .verticalStride(stride)
            .horizontalStride(stride)
            .padding(1, 1, 1, 1, 1, 1)
            .groups(groups)
            .hasBias(true);
        if (after == After::TANH) {
            builder.activation(Api::Tanh::Builder().build());
        } else if (after == After::RELU) {
            builder.activation(Api::Relu::Builder().build());
        } else {
            builder.noActivation();
        }
        if (!inferenceOnly) {
            builder.weightsOptimizer(Api::Sgd::Builder().initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build())
                .biasesOptimizer(Api::Sgd::Builder().initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build());
        }
        Api::Convolution3d conv = builder.build();
        Api::Tensor layerOutput = conv.getFeatureOutput().value();
        if (!inferenceOnly) {
            layerOutput = Api::GradientRivet::Builder().network(network).tensor(layerOutput).build().getFeatureOutput().value();
        }
        Api::NetworkOutput networkOutput =
            Api::NetworkOutput::Builder().network(network).name("output").inputTensor(layerOutput).dataType(DataType::FP32).build();
        PlacedConvolution3dFixture fixture = placeSingleConvolution3dNetwork(network, networkInput, networkOutput, conv, batchSize, inferenceOnly);
        ASSERT_NE(fixture.physicalConvolution, nullptr);
        Stream stream = fixture.physicalConvolution->getStreams()[0];
        setParameterTensor(fixture.physicalConvolution->getParameter("weights"), weights, stream);
        setParameterTensor(fixture.physicalConvolution->getParameter("biases"), biases, stream);
        stream.synchronize();
        Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(DataType::FP32, {batchSize, D, H, W, C}));
        writeCpuTensor(featureInHost, input);
        pass.output = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, batchSize);
        const std::shared_ptr<Impl::StampedExecutionPlan> plan = fixture.physicalConvolution->stampedPlansForDiagnostics(inferenceOnly).forward;
        ASSERT_NE(plan, nullptr);
        pass.stages.clear();
        for (const std::string& kind : plan->stageKindNames()) pass.stages += (pass.stages.empty() ? "" : "|") + kind;
        if (afterForward) afterForward(fixture, featureInHost);
        if (upstream == nullptr) return;

        ASSERT_FALSE(inferenceOnly);
        ASSERT_TRUE(fixture.physicalConvolution->getGradientUpdateStream().has_value());
        Stream gradientStream = fixture.physicalConvolution->getGradientUpdateStream().value();
        ASSERT_GT(fixture.physicalConvolution->getErrorInputs().size(), 0u);
        ASSERT_TRUE(fixture.physicalConvolution->getErrorInputs()[0].has_value());
        ASSERT_GT(fixture.physicalConvolution->getErrorOutputs().size(), 0u);
        ASSERT_TRUE(fixture.physicalConvolution->getErrorOutputs()[0].has_value());
        Impl::Tensor errorInput = fixture.physicalConvolution->getErrorInputs()[0].value();
        Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
        writeCpuTensor(errorInputHost, *upstream);
        errorInput.copyFromAsync(errorInputHost, stream);
        fixture.physicalConvolution->backward(errorInput, batchSize);
        Impl::Tensor errorOutputHost = copyTensorToCpu(fixture.physicalConvolution->getErrorOutputs()[0].value(), stream);
        Impl::Tensor weightsAfterHost = copyTensorToCpu(fixture.physicalConvolution->getParameter("weights")->getStorage().value(), gradientStream);
        Impl::Tensor biasesAfterHost = copyTensorToCpu(fixture.physicalConvolution->getParameter("biases")->getStorage().value(), gradientStream);
        stream.synchronize();
        gradientStream.synchronize();
        pass.errorOutput = readCpuTensor(errorOutputHost);
        pass.weightsAfter = readCpuTensor(weightsAfterHost);
        pass.biasesAfter = readCpuTensor(biasesAfterHost);
    }

    // A training step's results at stride 1 by the references: the activation after the bias, SGD's update.
    Pass trainingReference(After after, const vector<float>& upstream) const {
        Pass expected;
        expected.output = reference(1);
        vector<float> delta = upstream;  // the gradient at the convolution's sums
        for (uint64_t i = 0; i < expected.output.size(); ++i) {
            if (after == After::TANH) {
                expected.output[i] = std::tanh(expected.output[i]);
                delta[i] *= 1.0f - expected.output[i] * expected.output[i];
            } else if (after == After::RELU) {
                delta[i] = expected.output[i] > 0.0f ? delta[i] : 0.0f;
                expected.output[i] = std::max(expected.output[i], 0.0f);
            }
        }
        expected.errorOutput = conv3dErrorReference(delta, weights, batchSize, C, D, H, W, K, Z, R, S, 1, 1, 1, 1, 1, 1, groups);
        expected.weightsAfter = sgdUpdatedReference(
            weights, conv3dWeightGradReference(input, delta, batchSize, C, D, H, W, K, Z, R, S, 1, 1, 1, 1, 1, 1, groups), batchSize, learningRate);
        expected.biasesAfter = sgdUpdatedReference(biases, conv3dBiasGradReference(delta, batchSize, K, D, H, W), batchSize, learningRate);
        return expected;
    }
};

// Whether a plan's stage kinds ('|' between them) have that kind: "Convolution" is not "ConvolutionBackward".
bool hasStage(const string& stages, const string& kind) { return ("|" + stages + "|").find("|" + kind + "|") != string::npos; }

}  // namespace

// The forward as the backward-data pass of the convolution the other way round gives the forward's values: the other
// filter (an inference layer's, kept in a tensor of its own), cuDNN's backward-data engine, then the bias.
TEST(Convolution3dApi, AGroupedInferenceForwardRunsAsABackwardDataPassWithTheForwardsValues) {
    const Impl::ScopedConvNdLayerKernelsForTests library(Impl::ConvNdLayerKernels::CUDNN);  // the direct kernels would take these groups
    const GroupedForwardCase layer;
    vector<float> output;
    string stages;
    {
        const ScopedForwardAsBackwardData always(Impl::ConvForwardAsBackwardData::ALWAYS);
        ASSERT_NO_FATAL_FAILURE(layer.run(1, /*inferenceOnly=*/true, output, stages));
        // The pass and the bias: an inference layer's plan has no kernel that gathers the filter (it is written when
        // the weights change, ForwardAsBackwardDataFilterTensor.h).
        EXPECT_EQ(stages, "ConvolutionBackward|FusedKernel");
        expectAllClose(output, layer.reference(1), 1e-4f, 1e-4f, "as a backward-data pass");
    }
    {
        const ScopedForwardAsBackwardData never(Impl::ConvForwardAsBackwardData::NEVER);
        ASSERT_NO_FATAL_FAILURE(layer.run(1, /*inferenceOnly=*/true, output, stages));
        EXPECT_EQ(stages.find("ConvolutionBackward"), string::npos) << stages;
        expectAllClose(output, layer.reference(1), 1e-4f, 1e-4f, "cuDNN's forward");
    }
}

// An inference layer keeps the other convolution's filter in a tensor of its own (ForwardAsBackwardDataFilterTensor.h):
// written before the first forward, not by the forwards after it, and again once its weights have changed. A training
// layer gathers it in its plan, every step.
TEST(Convolution3dApi, AGroupedInferenceLayerWritesTheOtherFilterWhenItsWeightsChangeAndNotEveryForward) {
    const Impl::ScopedConvNdLayerKernelsForTests library(Impl::ConvNdLayerKernels::CUDNN);
    const ScopedForwardAsBackwardData always(Impl::ConvForwardAsBackwardData::ALWAYS);
    const GroupedForwardCase layer;
    const auto writes = []() { return Impl::ForwardAsBackwardDataFilterTensor::writesForTests(); };
    const uint64_t writesBefore = writes();
    GroupedForwardCase::Pass pass;
    ASSERT_NO_FATAL_FAILURE(layer.run(
        1, /*inferenceOnly=*/true, GroupedForwardCase::After::NOTHING, nullptr, pass, [&](PlacedConvolution3dFixture& fixture, Impl::Tensor& featureInHost) {
            // The first forward wrote it.
            EXPECT_EQ(writes(), writesBefore + 1);
            expectAllClose(pass.output, layer.reference(1), 1e-4f, 1e-4f, "the first forward");
            // A second forward does not write it again.
            const vector<float> again = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, layer.batchSize);
            EXPECT_EQ(writes(), writesBefore + 1);
            expectAllClose(again, layer.reference(1), 1e-4f, 1e-4f, "the second forward");
            // Other weights, written to the parameter's storage and noted as PhysicalParameter asks: the next forward
            // writes the other filter again and gives the new weights' values.
            const vector<float> otherWeights = makeDeterministicValues(layer.weights.size(), 29);
            const shared_ptr<Impl::PhysicalParameter> filter = fixture.physicalConvolution->getParameter("weights");
            Stream stream = fixture.physicalConvolution->getStreams()[0];
            setParameterTensor(filter, otherWeights, stream);
            stream.synchronize();
            filter->noteValuesChanged();
            const vector<float> changed = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, layer.batchSize);
            EXPECT_EQ(writes(), writesBefore + 2);
            expectAllClose(changed,
                           conv3dForwardReference(layer.input, otherWeights, layer.biases, layer.batchSize, layer.C, layer.D, layer.H, layer.W, layer.K,
                                                  layer.Z, layer.R, layer.S, 1, 1, 1, 1, 1, 1, true, layer.groups),
                           1e-4f, 1e-4f, "other weights");
        }));
    EXPECT_EQ(pass.stages, "ConvolutionBackward|FusedKernel");

    // A training layer's plan gathers it: the first of its forward's kernels, and nothing is written outside the plan.
    const uint64_t writesAfter = writes();
    vector<float> output;
    string stages;
    ASSERT_NO_FATAL_FAILURE(layer.run(1, /*inferenceOnly=*/false, output, stages));
    EXPECT_EQ(stages, "FusedKernel|ConvolutionBackward|FusedKernel");
    EXPECT_EQ(writes(), writesAfter);
}

// It is a layer's at stride 1: a strided one keeps cuDNN's forward whatever the setting.
TEST(Convolution3dApi, OnlyALayerAtStrideOneTakesTheBackwardDataPass) {
    const Impl::ScopedConvNdLayerKernelsForTests library(Impl::ConvNdLayerKernels::CUDNN);
    const ScopedForwardAsBackwardData always(Impl::ConvForwardAsBackwardData::ALWAYS);
    const GroupedForwardCase layer;
    vector<float> output;
    string stages;
    for (const bool inferenceOnly : {true, false}) {
        SCOPED_TRACE(inferenceOnly ? "inference" : "training");
        ASSERT_NO_FATAL_FAILURE(layer.run(2, inferenceOnly, output, stages));
        EXPECT_FALSE(hasStage(stages, "ConvolutionBackward")) << stages;
        EXPECT_TRUE(hasStage(stages, "Convolution")) << stages;
        expectAllClose(output, layer.reference(2), 1e-4f, 1e-4f, "stride 2");
    }
}

// A training layer takes it too: its value from the backward-data pass, no forward convolution run, and its gradients
// the convolution's own (Expression::conv3d's `forward`): the gradient it hands back and its parameters after the
// update are those of the layer on cuDNN's forward. Without an activation, and with ReLU and tanh, whose derivatives
// the backward takes at values the forward kept: values the pass wrote, or computed from them.
TEST(Convolution3dApi, AGroupedTrainingLayerTakesItsValueFromTheBackwardDataPassAndKeepsItsGradients) {
    const Impl::ScopedConvNdLayerKernelsForTests library(Impl::ConvNdLayerKernels::CUDNN);
    const GroupedForwardCase layer;
    const vector<float> upstream = makeDeterministicValues(layer.batchSize * layer.D * layer.H * layer.W * layer.K, 17);
    using After = GroupedForwardCase::After;
    for (const After after : {After::NOTHING, After::RELU, After::TANH}) {
        SCOPED_TRACE(after == After::TANH ? "tanh after the bias" : after == After::RELU ? "ReLU after the bias" : "no activation");
        const GroupedForwardCase::Pass expected = layer.trainingReference(after, upstream);
        // The step moves the parameters by more than the comparison's tolerance, so the comparison is of the update.
        float moved = 0.0f;
        for (uint64_t i = 0; i < layer.weights.size(); ++i) moved = std::max(moved, std::fabs(expected.weightsAfter[i] - layer.weights[i]));
        ASSERT_GT(moved, 1e-2f);

        GroupedForwardCase::Pass asBackwardData, asForward;
        {
            const ScopedForwardAsBackwardData always(Impl::ConvForwardAsBackwardData::ALWAYS);
            ASSERT_NO_FATAL_FAILURE(layer.run(1, /*inferenceOnly=*/false, after, &upstream, asBackwardData));
        }
        {
            const ScopedForwardAsBackwardData never(Impl::ConvForwardAsBackwardData::NEVER);
            ASSERT_NO_FATAL_FAILURE(layer.run(1, /*inferenceOnly=*/false, after, &upstream, asForward));
        }
        EXPECT_TRUE(hasStage(asBackwardData.stages, "ConvolutionBackward")) << asBackwardData.stages;
        EXPECT_FALSE(hasStage(asBackwardData.stages, "Convolution")) << asBackwardData.stages;
        EXPECT_FALSE(hasStage(asForward.stages, "ConvolutionBackward")) << asForward.stages;
        EXPECT_TRUE(hasStage(asForward.stages, "Convolution")) << asForward.stages;
        for (const GroupedForwardCase::Pass* pass : {&asBackwardData, &asForward}) {
            const string form = pass == &asBackwardData ? "as a backward-data pass: " : "cuDNN's forward: ";
            expectAllClose(pass->output, expected.output, 1e-4f, 1e-4f, form + "output");
            // The gradient at the sums is exact in TF32 but for tanh's derivative, and cuDNN may run this pass on tensor cores.
            const float ofError = after == After::TANH ? 2e-3f : 1e-4f;
            expectAllClose(pass->errorOutput, expected.errorOutput, ofError, ofError, form + "error out");
            expectAllClose(pass->weightsAfter, expected.weightsAfter, 1e-4f, 1e-4f, form + "weights after");
            expectAllClose(pass->biasesAfter, expected.biasesAfter, 1e-4f, 1e-4f, form + "biases after");
        }
    }
}

// By the rule the two forms are timed when the layer is placed, once a configuration, and either gives the values.
TEST(Convolution3dApi, AGroupedInferenceLayerTimesItsForwardAgainstTheBackwardDataPass) {
    const Impl::ScopedConvNdLayerKernelsForTests library(Impl::ConvNdLayerKernels::CUDNN);
    const ScopedForwardAsBackwardData rule(Impl::ConvForwardAsBackwardData::RULE);
    Impl::clearConvNdLayerContestsForTests();
    const uint64_t timedBefore = Impl::convNdLayerContestsTimed();
    const GroupedForwardCase layer;
    vector<float> output;
    string stages;
    ASSERT_NO_FATAL_FAILURE(layer.run(1, /*inferenceOnly=*/true, output, stages));
    // Timed, and more than once: a layer builds its expression before its output's tensor is known and again with it,
    // and the two are configurations of their own (as the direct kernels' contest's are).
    const uint64_t timedAfter = Impl::convNdLayerContestsTimed();
    EXPECT_GT(timedAfter, timedBefore);
    const std::optional<Impl::ConvNdLayerContestResult> contest = Impl::lastConvNdLayerContest();
    ASSERT_TRUE(contest.has_value());
    EXPECT_NE(contest->key.find("forward-as-backward-data"), string::npos) << contest->key;
    EXPECT_FALSE(contest->training);
    EXPECT_TRUE(contest->direct_failure.empty()) << contest->direct_failure;  // cuDNN's forward: the contest's first engine
    EXPECT_TRUE(contest->cudnn_failure.empty()) << contest->cudnn_failure;    // the backward-data pass: its second
    // What the layer runs is what the contest chose.
    EXPECT_EQ(stages.find("ConvolutionBackward") != string::npos, contest->forward == Impl::ConvNdLayerEngine::CUDNN) << stages;
    expectAllClose(output, layer.reference(1), 1e-4f, 1e-4f, "by the rule");

    // A second layer of the same configuration is not timed again.
    ASSERT_NO_FATAL_FAILURE(layer.run(1, /*inferenceOnly=*/true, output, stages));
    EXPECT_EQ(Impl::convNdLayerContestsTimed(), timedAfter);
    expectAllClose(output, layer.reference(1), 1e-4f, 1e-4f, "by the rule, cached");
}

// A training layer's two forms are timed whole, each its forward with its own backward, in a contest of its own beside
// the inference layer's; the layer runs the one chosen and trains as the references say either way.
TEST(Convolution3dApi, AGroupedTrainingLayerTimesTheTwoFormsForwardAndBackward) {
    const Impl::ScopedConvNdLayerKernelsForTests library(Impl::ConvNdLayerKernels::CUDNN);
    const ScopedForwardAsBackwardData rule(Impl::ConvForwardAsBackwardData::RULE);
    Impl::clearConvNdLayerContestsForTests();
    const uint64_t timedBefore = Impl::convNdLayerContestsTimed();
    const GroupedForwardCase layer;
    const vector<float> upstream = makeDeterministicValues(layer.batchSize * layer.D * layer.H * layer.W * layer.K, 17);
    const GroupedForwardCase::Pass expected = layer.trainingReference(GroupedForwardCase::After::RELU, upstream);
    GroupedForwardCase::Pass pass;
    ASSERT_NO_FATAL_FAILURE(layer.run(1, /*inferenceOnly=*/false, GroupedForwardCase::After::RELU, &upstream, pass));
    EXPECT_GT(Impl::convNdLayerContestsTimed(), timedBefore);
    const std::optional<Impl::ConvNdLayerContestResult> contest = Impl::lastConvNdLayerContest();
    ASSERT_TRUE(contest.has_value());
    EXPECT_NE(contest->key.find("forward-as-backward-data"), string::npos) << contest->key;
    EXPECT_TRUE(contest->training);
    EXPECT_TRUE(contest->direct_failure.empty()) << contest->direct_failure;  // cuDNN's forward: the contest's first form
    EXPECT_TRUE(contest->cudnn_failure.empty()) << contest->cudnn_failure;    // the backward-data pass: its second
    EXPECT_TRUE(std::isfinite(contest->direct_backward_us) && std::isfinite(contest->cudnn_backward_us));
    // A form is a whole: never one's forward with the other's backward.
    EXPECT_EQ(contest->forward, contest->backward);
    // What the layer runs is what the contest chose.
    EXPECT_EQ(hasStage(pass.stages, "ConvolutionBackward"), contest->forward == Impl::ConvNdLayerEngine::CUDNN) << pass.stages;
    EXPECT_NE(hasStage(pass.stages, "Convolution"), contest->forward == Impl::ConvNdLayerEngine::CUDNN) << pass.stages;
    expectAllClose(pass.output, expected.output, 1e-4f, 1e-4f, "by the rule: output");
    expectAllClose(pass.errorOutput, expected.errorOutput, 1e-4f, 1e-4f, "by the rule: error out");
    expectAllClose(pass.weightsAfter, expected.weightsAfter, 1e-4f, 1e-4f, "by the rule: weights after");
    expectAllClose(pass.biasesAfter, expected.biasesAfter, 1e-4f, 1e-4f, "by the rule: biases after");
}

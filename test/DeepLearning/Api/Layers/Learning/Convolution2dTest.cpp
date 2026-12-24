#include "DeepLearning/Api/Layers/Learning/Convolution2d.h"
#include "DeepLearning/Api/Layers/Activations/Gelu.h"
#include "DeepLearning/Api/Layers/Activations/Relu.h"
#include "DeepLearning/Api/Layers/Activations/Softmax.h"
#include "DeepLearning/Api/Layers/Utility/BatchNormalization.h"
#include "DeepLearning/Api/Layers/Utility/DropOut.h"
#include "Utilities/Expression/ConvNdLayerContest.h"
#include "Utilities/Expression/DirectConvNdStage.h"
#include "Utilities/Expression/Fp8ConvolutionStage.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkOutput.h"
#include "test/DeepLearning/Api/Helpers/GradientRivet.h"
#include "test/Utilities/TensorOperations/ConvolutionTestHelper.h"
#include "Utilities/Expression/ExecutionDiagnostics.h"

#include "cuda_bf16.h"
#include "cuda_fp16.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <optional>
#include <random>
#include <set>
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
    const vector<float>& actual, const vector<float>& expected, float atol = 6e-2f, float rtol = 6e-2f, const string& what = "") {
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

Impl::ConvolutionTestRequirement makeConvolutionTestRequirement(uint64_t batchSize,
                                                                uint32_t numInputChannels,
                                                                uint64_t inputH,
                                                                uint64_t inputW,
                                                                uint32_t numOutputChannels,
                                                                uint32_t filterH,
                                                                uint32_t filterW,
                                                                uint32_t strideH,
                                                                uint32_t strideW,
                                                                uint32_t padH,
                                                                uint32_t padW) {
    return Impl::ConvolutionTestRequirement(
        filterW, filterH, strideW, strideH, padW, padH, numInputChannels, numOutputChannels, batchSize, inputW, inputH);
}

// Convolution2d is channels-last (data [N, H, W, C], weights [K, R, S, C]); ConvolutionTestHelper's CPU convolutions
// are channels-first, so the references below permute at their boundaries. A weight tensor permutes as data with
// N = K. toChannelsLast: [n, c, h, w] -> [n, h, w, c]; otherwise the inverse.
vector<float> permuteChannels(const vector<float>& values, uint64_t n, uint64_t c, uint64_t h, uint64_t w, bool toChannelsLast) {
    vector<float> out(values.size());
    for (uint64_t in = 0; in < n; ++in)
        for (uint64_t ic = 0; ic < c; ++ic)
            for (uint64_t ih = 0; ih < h; ++ih)
                for (uint64_t iw = 0; iw < w; ++iw) {
                    const uint64_t first = ((in * c + ic) * h + ih) * w + iw;
                    const uint64_t last = ((in * h + ih) * w + iw) * c + ic;
                    if (toChannelsLast)
                        out[last] = values[first];
                    else
                        out[first] = values[last];
                }
    return out;
}

vector<float> toChannelsFirst(const vector<float>& values, uint64_t n, uint64_t c, uint64_t h, uint64_t w) {
    return permuteChannels(values, n, c, h, w, false);
}

vector<float> toChannelsLast(const vector<float>& values, uint64_t n, uint64_t c, uint64_t h, uint64_t w) {
    return permuteChannels(values, n, c, h, w, true);
}

Impl::Tensor makeCpuTensor(DataType dataType, const vector<uint64_t>& dims, const vector<float>& values) {
    Impl::Tensor tensor(cpuPlacement, Impl::TensorDescriptor(dataType, dims));
    writeCpuTensor(tensor, values);
    return tensor;
}

vector<float> conv2dForwardReference(const vector<float>& inputValues,
                                     const vector<float>& weightValues,
                                     const vector<float>& biasValues,
                                     uint64_t batchSize,
                                     uint32_t numInputChannels,
                                     uint64_t inputH,
                                     uint64_t inputW,
                                     uint32_t numOutputChannels,
                                     uint32_t filterH,
                                     uint32_t filterW,
                                     uint32_t strideH,
                                     uint32_t strideW,
                                     uint32_t padH,
                                     uint32_t padW,
                                     bool hasBias) {
    const auto requirement = makeConvolutionTestRequirement(
        batchSize, numInputChannels, inputH, inputW, numOutputChannels, filterH, filterW, strideH, strideW, padH, padW);

    Impl::Tensor inputTensor = makeCpuTensor(DataType::FP16,
                                             {batchSize, numInputChannels, inputH, inputW},
                                             toChannelsFirst(inputValues, batchSize, numInputChannels, inputH, inputW));
    Impl::Tensor weightsTensor = makeCpuTensor(DataType::FP16,
                                               {numOutputChannels, numInputChannels, filterH, filterW},
                                               toChannelsFirst(weightValues, numOutputChannels, numInputChannels, filterH, filterW));
    Impl::Tensor outputTensor(cpuPlacement,
                              Impl::TensorDescriptor(DataType::FP16,
                                                     {batchSize,
                                                      numOutputChannels,
                                                      static_cast<uint64_t>(requirement.getNumOutputRows()),
                                                      static_cast<uint64_t>(requirement.getNumOutputColumns())}));

    std::optional<Impl::Tensor> biasTensor = std::nullopt;
    if (hasBias)
        biasTensor = makeCpuTensor(DataType::FP16, {numOutputChannels}, biasValues);

    Impl::ConvolutionTestHelper::cpuConvolutionForward(inputTensor, weightsTensor, biasTensor, outputTensor, requirement);
    return toChannelsLast(readCpuTensor(outputTensor),
                          batchSize,
                          numOutputChannels,
                          static_cast<uint64_t>(requirement.getNumOutputRows()),
                          static_cast<uint64_t>(requirement.getNumOutputColumns()));
}


vector<float> conv2dForwardReferenceGeneral(const vector<float>& inputValues,
                                            const vector<float>& weightValues,
                                            uint64_t batchSize,
                                            uint32_t numInputChannels,
                                            uint32_t inputH,
                                            uint32_t inputW,
                                            uint32_t numOutputChannels,
                                            uint32_t filterH,
                                            uint32_t filterW,
                                            uint32_t strideH,
                                            uint32_t strideW,
                                            uint32_t dilationH,
                                            uint32_t dilationW,
                                            uint32_t paddingTop,
                                            uint32_t paddingBottom,
                                            uint32_t paddingLeft,
                                            uint32_t paddingRight) {
    const uint32_t effectiveH = dilationH * (filterH - 1) + 1;
    const uint32_t effectiveW = dilationW * (filterW - 1) + 1;
    const uint32_t outputH = 1 + (inputH + paddingTop + paddingBottom - effectiveH) / strideH;
    const uint32_t outputW = 1 + (inputW + paddingLeft + paddingRight - effectiveW) / strideW;
    vector<float> output(batchSize * numOutputChannels * outputH * outputW, 0.0f);

    // Channels-last: input [N, H, W, C], weights [K, R, S, C], output [N, H_out, W_out, K].
    auto inputIndex = [=](uint64_t n, uint32_t c, uint32_t h, uint32_t w) {
        return ((n * inputH + h) * inputW + w) * numInputChannels + c;
    };
    auto weightIndex = [=](uint32_t k, uint32_t c, uint32_t r, uint32_t col) {
        return ((k * filterH + r) * filterW + col) * numInputChannels + c;
    };
    auto outputIndex = [=](uint64_t n, uint32_t k, uint32_t h, uint32_t w) {
        return ((n * outputH + h) * outputW + w) * numOutputChannels + k;
    };

    for (uint64_t n = 0; n < batchSize; ++n) {
        for (uint32_t k = 0; k < numOutputChannels; ++k) {
            for (uint32_t oh = 0; oh < outputH; ++oh) {
                for (uint32_t ow = 0; ow < outputW; ++ow) {
                    float sum = 0.0f;
                    for (uint32_t c = 0; c < numInputChannels; ++c) {
                        for (uint32_t r = 0; r < filterH; ++r) {
                            const int64_t ih = static_cast<int64_t>(oh * strideH + r * dilationH) -
                                               static_cast<int64_t>(paddingTop);
                            if (ih < 0 || ih >= static_cast<int64_t>(inputH))
                                continue;
                            for (uint32_t col = 0; col < filterW; ++col) {
                                const int64_t iw = static_cast<int64_t>(ow * strideW + col * dilationW) -
                                                   static_cast<int64_t>(paddingLeft);
                                if (iw < 0 || iw >= static_cast<int64_t>(inputW))
                                    continue;
                                sum += inputValues[inputIndex(n, c, static_cast<uint32_t>(ih), static_cast<uint32_t>(iw))] *
                                       weightValues[weightIndex(k, c, r, col)];
                            }
                        }
                    }
                    output[outputIndex(n, k, oh, ow)] = sum;
                }
            }
        }
    }
    return output;
}

vector<float> conv2dErrorReference(const vector<float>& errorInputValues,
                                   const vector<float>& weightValues,
                                   uint64_t batchSize,
                                   uint32_t numInputChannels,
                                   uint64_t inputH,
                                   uint64_t inputW,
                                   uint32_t numOutputChannels,
                                   uint32_t filterH,
                                   uint32_t filterW,
                                   uint32_t strideH,
                                   uint32_t strideW,
                                   uint32_t padH,
                                   uint32_t padW) {
    const auto requirement = makeConvolutionTestRequirement(
        batchSize, numInputChannels, inputH, inputW, numOutputChannels, filterH, filterW, strideH, strideW, padH, padW);

    Impl::Tensor errorInputTensor = makeCpuTensor(DataType::FP16,
                                                  {batchSize,
                                                   numOutputChannels,
                                                   static_cast<uint64_t>(requirement.getNumOutputRows()),
                                                   static_cast<uint64_t>(requirement.getNumOutputColumns())},
                                                  toChannelsFirst(errorInputValues,
                                                                  batchSize,
                                                                  numOutputChannels,
                                                                  static_cast<uint64_t>(requirement.getNumOutputRows()),
                                                                  static_cast<uint64_t>(requirement.getNumOutputColumns())));
    Impl::Tensor weightsTensor = makeCpuTensor(DataType::FP16,
                                               {numOutputChannels, numInputChannels, filterH, filterW},
                                               toChannelsFirst(weightValues, numOutputChannels, numInputChannels, filterH, filterW));
    Impl::Tensor errorOutputTensor(cpuPlacement, Impl::TensorDescriptor(DataType::FP16, {batchSize, numInputChannels, inputH, inputW}));

    Impl::ConvolutionTestHelper::cpuConvolutionBackwardData(errorInputTensor, weightsTensor, errorOutputTensor, requirement);
    return toChannelsLast(readCpuTensor(errorOutputTensor), batchSize, numInputChannels, inputH, inputW);
}

vector<float> conv2dWeightGradReference(const vector<float>& inputValues,
                                        const vector<float>& errorInputValues,
                                        uint64_t batchSize,
                                        uint32_t numInputChannels,
                                        uint64_t inputH,
                                        uint64_t inputW,
                                        uint32_t numOutputChannels,
                                        uint32_t filterH,
                                        uint32_t filterW,
                                        uint32_t strideH,
                                        uint32_t strideW,
                                        uint32_t padH,
                                        uint32_t padW) {
    const auto requirement = makeConvolutionTestRequirement(
        batchSize, numInputChannels, inputH, inputW, numOutputChannels, filterH, filterW, strideH, strideW, padH, padW);

    Impl::Tensor inputTensor = makeCpuTensor(DataType::FP16,
                                             {batchSize, numInputChannels, inputH, inputW},
                                             toChannelsFirst(inputValues, batchSize, numInputChannels, inputH, inputW));
    Impl::Tensor errorInputTensor = makeCpuTensor(DataType::FP16,
                                                  {batchSize,
                                                   numOutputChannels,
                                                   static_cast<uint64_t>(requirement.getNumOutputRows()),
                                                   static_cast<uint64_t>(requirement.getNumOutputColumns())},
                                                  toChannelsFirst(errorInputValues,
                                                                  batchSize,
                                                                  numOutputChannels,
                                                                  static_cast<uint64_t>(requirement.getNumOutputRows()),
                                                                  static_cast<uint64_t>(requirement.getNumOutputColumns())));
    Impl::Tensor weightsGradTensor(cpuPlacement,
                                   Impl::TensorDescriptor(DataType::FP32, {numOutputChannels, numInputChannels, filterH, filterW}));

    Impl::ConvolutionTestHelper::cpuConvolutionBackwardFilter(inputTensor, errorInputTensor, weightsGradTensor, requirement, false);
    return toChannelsLast(readCpuTensor(weightsGradTensor), numOutputChannels, numInputChannels, filterH, filterW);
}

vector<float> conv2dBiasGradReference(
    const vector<float>& errorInputValues, uint64_t batchSize, uint32_t numOutputChannels, uint64_t outputH, uint64_t outputW) {
    Impl::Tensor errorInputTensor = makeCpuTensor(DataType::FP16,
                                                  {batchSize, numOutputChannels, outputH, outputW},
                                                  toChannelsFirst(errorInputValues, batchSize, numOutputChannels, outputH, outputW));
    Impl::Tensor biasGradTensor(cpuPlacement, Impl::TensorDescriptor(DataType::FP32, {numOutputChannels}));
    Impl::ConvolutionTestHelper::cpuConvolutionBackwardBias(errorInputTensor, biasGradTensor, false);
    return readCpuTensor(biasGradTensor);
}

vector<float> sgdUpdatedReference(const vector<float>& initial, const vector<float>& rawGradient, uint64_t batchSize, float lr) {
    const float step = lr / (static_cast<float>(batchSize) * Impl::Loss::getLossScalingFactor());
    vector<float> updated(initial.size());
    for (uint64_t i = 0; i < initial.size(); ++i)
        updated[i] = initial[i] - step * rawGradient[i];
    return updated;
}

struct PlacedConvolution2dFixture {
    shared_ptr<Api::PlacedNetwork> placedNetwork;
    Impl::StampedNetwork* stampedNetwork = nullptr;
    shared_ptr<Impl::NetworkInput> physicalInput;
    shared_ptr<Impl::NetworkOutput> physicalOutput;
    shared_ptr<Impl::CustomLayer> physicalConvolution;
};

PlacedConvolution2dFixture placeSingleConvolution2dNetwork(Api::Network& network,
                                                           const Api::NetworkInput& apiInput,
                                                           const Api::NetworkOutput& apiOutput,
                                                           const Api::Convolution2d& apiConvolution,
                                                           uint32_t batchSize,
                                                           bool inferenceOnly) {
    PlacedConvolution2dFixture fixture;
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


TEST(Convolution2dApi, Bf16PlacedFilterMutationChangesExecutionWithoutRebinding) {
    constexpr uint32_t batchSize = 1;
    const vector<float> inputValues = {1.0f, -2.0f, 0.5f, 3.0f};

    Api::Network network("conv2d_bf16_live_filter_identity");
    Api::NetworkInput input = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("input")
                                  .dimensions({2, 2, 1})
                                  .dataType(DataType::BF16)
                                  .build();
    Api::Convolution2d conv = Api::Convolution2d::Builder()
                                  .network(network)
                                  .featureInput(input.getFeatureOutput().value())
                                  .numOutputChannels(1)
                                  .filterHeight(1)
                                  .filterWidth(1)
                                  .padding(0, 0, 0, 0)
                                  .hasBias(false)
                                  .noActivation()
                                  .build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(conv.getFeatureOutput().value())
                                    .dataType(DataType::BF16)
                                    .build();

    PlacedConvolution2dFixture fixture = placeSingleConvolution2dNetwork(network, input, output, conv, batchSize, true);
    Stream stream = fixture.physicalConvolution->getStreams()[0];
    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(DataType::BF16, {batchSize, 2, 2, 1}));
    writeCpuTensor(featureInHost, inputValues);

    setParameterTensor(fixture.physicalConvolution->getParameter("weights"), {2.0f}, stream);
    stream.synchronize();
    const vector<float> first = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, batchSize);
    expectAllClose(first, {2.0f, -4.0f, 1.0f, 6.0f}, 2e-2f, 2e-2f, "first BF16 filter");

    setParameterTensor(fixture.physicalConvolution->getParameter("weights"), {-3.0f}, stream);
    stream.synchronize();
    const vector<float> second = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, batchSize);
    expectAllClose(second, {-3.0f, 6.0f, -1.5f, -9.0f}, 2e-2f, 2e-2f, "mutated BF16 filter");
    EXPECT_NE(first, second);
}

TEST(Convolution2dApi, PlacedSaveLoadRoundTripRestoresBf16FilterBytesAndExecution) {
    constexpr uint32_t batchSize = 2;
    const vector<float> inputValues = {1.0f, -2.0f, 0.5f, 3.0f, -0.25f, 4.0f, 2.0f, -1.0f};
    const vector<float> weightValues = {1.75f};
    const vector<float> biasValues = {-0.5f};
    const string networkName = "conv2d_bf16_parameter_round_trip";
    filesystem::path archiveDir = makeUniqueTestArchiveDir(networkName);

    try {
        Api::Network network(networkName);
        Api::NetworkInput input = Api::NetworkInput::Builder()
                                      .network(network)
                                      .name("input")
                                      .dimensions({2, 2, 1})
                                      .dataType(DataType::BF16)
                                      .build();
        Api::Convolution2d conv = Api::Convolution2d::Builder()
                                      .network(network)
                                      .featureInput(input.getFeatureOutput().value())
                                      .numOutputChannels(1)
                                      .filterHeight(1)
                                      .filterWidth(1)
                                      .padding(0, 0, 0, 0)
                                      .hasBias(true)
                                      .noActivation()
                                      .build();
        Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                        .network(network)
                                        .name("output")
                                        .inputTensor(conv.getFeatureOutput().value())
                                        .dataType(DataType::BF16)
                                        .build();

        PlacedConvolution2dFixture source = placeSingleConvolution2dNetwork(network, input, output, conv, batchSize, true);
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

        Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(DataType::BF16, {batchSize, 2, 2, 1}));
        writeCpuTensor(featureInHost, inputValues);
        const vector<float> sourceOutput = runForward(*source.physicalInput, *source.physicalOutput, featureInHost, batchSize);
        source.placedNetwork->save(archiveDir.string(), true, false);

        Api::Network loadedNetwork(networkName);
        loadedNetwork.load(archiveDir.string());
        auto loadedInput = findOnlyLayerOfType<Api::NetworkInput>(loadedNetwork);
        auto loadedConv = findOnlyLayerOfType<Api::Convolution2d>(loadedNetwork);
        auto loadedOutput = findOnlyLayerOfType<Api::NetworkOutput>(loadedNetwork);
        ASSERT_NE(loadedInput, nullptr);
        ASSERT_NE(loadedConv, nullptr);
        ASSERT_NE(loadedOutput, nullptr);
        const json loadedArchitecture = loadedConv->architectureJson();
        EXPECT_EQ(loadedArchitecture.at("parameters").at("weights").at("dtype").get<DataType>(), DataType::BF16);
        EXPECT_EQ(loadedArchitecture.at("parameters").at("biases").at("dtype").get<DataType>(), DataType::BF16);

        PlacedConvolution2dFixture loaded =
            placeSingleConvolution2dNetwork(loadedNetwork, *loadedInput, *loadedOutput, *loadedConv, batchSize, true);
        Stream loadedStream = loaded.physicalConvolution->getStreams()[0];
        auto loadedWeights = loaded.physicalConvolution->getParameter("weights");
        auto loadedBiases = loaded.physicalConvolution->getParameter("biases");
        ASSERT_EQ(loadedWeights->getStorage()->getDataType(), DataType::BF16);
        ASSERT_EQ(loadedBiases->getStorage()->getDataType(), DataType::BF16);
        EXPECT_EQ(readTensorBytes(loadedWeights->getStorage().value(), loadedStream), sourceWeightBytes);
        EXPECT_EQ(readTensorBytes(loadedBiases->getStorage().value(), loadedStream), sourceBiasBytes);

        const vector<float> loadedOutputValues =
            runForward(*loaded.physicalInput, *loaded.physicalOutput, featureInHost, batchSize);
        expectAllClose(loadedOutputValues, sourceOutput, 2e-2f, 2e-2f, "loaded BF16 convolution2d");
    } catch (...) {
        filesystem::remove_all(archiveDir);
        throw;
    }
    filesystem::remove_all(archiveDir);
}

TEST(Convolution2dApi, DefaultsToNoPaddingSwishActivationAndCanDisableActivation) {
    Api::Network defaultNetwork("conv2dDefaults");
    Api::NetworkInput defaultInput =
        Api::NetworkInput::Builder().network(defaultNetwork).name("input").dimensions({8, 10, 3}).dataType(DataType::FP16).build();
    Api::Convolution2d defaultConv = Api::Convolution2d::Builder()
                                         .network(defaultNetwork)
                                         .featureInput(defaultInput.getFeatureOutput().value())
                                         .numOutputChannels(4)
                                         .filterHeight(3)
                                         .filterWidth(5)
                                         .build();

    ASSERT_TRUE(defaultConv.isInitialized());
    EXPECT_EQ(defaultConv.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{6, 6, 4}));
    const json defaultJson = defaultConv.architectureJson();
    ASSERT_TRUE(defaultJson.contains("activation"));
    ASSERT_FALSE(defaultJson.at("activation").is_null());
    EXPECT_EQ(defaultJson.at("activation").at("layer_type").get<string>(), "swish");
    EXPECT_EQ(defaultConv.getPaddingMode(), Api::ConvolutionPaddingMode::VALID);
    EXPECT_EQ(defaultJson.at("padding_mode").get<string>(), "valid");
    EXPECT_EQ(defaultJson.at("padding_top").get<uint32_t>(), 0u);
    EXPECT_EQ(defaultJson.at("padding_bottom").get<uint32_t>(), 0u);
    EXPECT_EQ(defaultJson.at("padding_left").get<uint32_t>(), 0u);
    EXPECT_EQ(defaultJson.at("padding_right").get<uint32_t>(), 0u);
    EXPECT_EQ(defaultJson.at("vertical_dilation").get<uint32_t>(), 1u);
    EXPECT_EQ(defaultJson.at("horizontal_dilation").get<uint32_t>(), 1u);
    EXPECT_EQ(defaultConv.getComputeDataType(), DataType::FP32);
    EXPECT_EQ(defaultJson.at("compute_data_type").get<DataType>(), DataType::FP32);

    Api::Network explicitNetwork("conv2dExplicit");
    Api::NetworkInput explicitInput =
        Api::NetworkInput::Builder().network(explicitNetwork).name("input").dimensions({7, 8, 3}).dataType(DataType::FP16).build();
    Api::Convolution2d explicitConv = Api::Convolution2d::Builder()
                                          .network(explicitNetwork)
                                          .featureInput(explicitInput.getFeatureOutput().value())
                                          .numOutputChannels(5)
                                          .filterHeight(3)
                                          .filterWidth(2)
                                          .verticalStride(2)
                                          .horizontalStride(2)
                                          .padding(1, 2, 3, 0)
                                          .hasBias(true)
                                          .noActivation()
                                          .build();

    EXPECT_EQ(explicitConv.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{4, 5, 5}));
    EXPECT_EQ(explicitConv.getPaddingMode(), Api::ConvolutionPaddingMode::EXPLICIT);
    EXPECT_EQ(explicitConv.getPaddingTop(), 1u);
    EXPECT_EQ(explicitConv.getPaddingBottom(), 2u);
    EXPECT_EQ(explicitConv.getPaddingLeft(), 3u);
    EXPECT_EQ(explicitConv.getPaddingRight(), 0u);
    const json explicitJson = explicitConv.architectureJson();
    ASSERT_TRUE(explicitJson.contains("activation"));
    EXPECT_TRUE(explicitJson.at("activation").is_null());
    EXPECT_TRUE(explicitJson.at("has_bias").get<bool>());
    EXPECT_EQ(explicitJson.at("padding_mode").get<string>(), "explicit");
    EXPECT_EQ(explicitJson.at("padding_top").get<uint32_t>(), 1u);
    EXPECT_EQ(explicitJson.at("padding_bottom").get<uint32_t>(), 2u);
    EXPECT_EQ(explicitJson.at("padding_left").get<uint32_t>(), 3u);
    EXPECT_EQ(explicitJson.at("padding_right").get<uint32_t>(), 0u);
}

// batchNormalization(): the convolution (no bias, no activation), then BatchNormalization with the layer's activation in
// its kernels, then DropOut; the compound layer's output is the last of them. An activation the normalization's kernels
// cannot run (Softmax) is a layer of its own after it.
TEST(Convolution2dApi, BatchNormalizationFollowsTheConvolutionAndTakesTheActivation) {
    Api::Network network("conv2dBatchNorm");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({8, 10, 3}).dataType(DataType::BF16).build();
    const uint32_t layersBefore = network.getNumLayers();
    Api::Convolution2d conv = Api::Convolution2d::Builder()
                                  .network(network)
                                  .featureInput(input.getFeatureOutput().value())
                                  .numOutputChannels(4)
                                  .filterHeight(3)
                                  .filterWidth(3)
                                  .samePadding()
                                  .activation(Api::Relu::Builder().build())
                                  .batchNormalization()
                                  .dropOut(0.25f)
                                  .build();

    ASSERT_EQ(network.getNumLayers(), layersBefore + 3);
    const shared_ptr<Api::Layer> innerLayer = network.getLayer(layersBefore);
    const shared_ptr<Api::Layer> batchNormLayer = network.getLayer(layersBefore + 1);
    const shared_ptr<Api::Layer> dropOutLayer = network.getLayer(layersBefore + 2);

    const auto inner = dynamic_pointer_cast<Api::Convolution2d>(innerLayer);
    ASSERT_NE(inner, nullptr);
    const json innerJson = inner->architectureJson();
    EXPECT_TRUE(innerJson.at("activation").is_null());
    EXPECT_FALSE(innerJson.at("has_bias").get<bool>());
    EXPECT_EQ(inner->getFeatureInputs().front(), input.getFeatureOutput().value());
    EXPECT_EQ(conv.getId(), inner->getId());

    const auto batchNorm = dynamic_pointer_cast<Api::BatchNormalization>(batchNormLayer);
    ASSERT_NE(batchNorm, nullptr);
    EXPECT_EQ(batchNorm->getFeatureInput().value(), inner->getFeatureOutput().value());
    ASSERT_NE(dynamic_pointer_cast<Api::Relu>(batchNorm->getActivation()), nullptr);
    EXPECT_EQ(batchNorm->architectureJson().at("activation").at("layer_type").get<string>(), "relu");

    const auto dropOut = dynamic_pointer_cast<Api::DropOut>(dropOutLayer);
    ASSERT_NE(dropOut, nullptr);
    EXPECT_EQ(dropOut->getFeatureInput().value(), batchNorm->getFeatureOutput().value());
    EXPECT_EQ(conv.getFeatureOutput().value(), dropOut->getFeatureOutput().value());
    EXPECT_EQ(conv.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{8, 10, 4}));

    // Softmax is not pointwise: the normalization takes none, and the Softmax follows it as a layer.
    const uint32_t softmaxLayersBefore = network.getNumLayers();
    Api::Convolution2d softmaxConv = Api::Convolution2d::Builder()
                                         .network(network)
                                         .featureInput(input.getFeatureOutput().value())
                                         .numOutputChannels(4)
                                         .filterHeight(3)
                                         .filterWidth(3)
                                         .samePadding()
                                         .activation(Api::Softmax::Builder().build())
                                         .batchNormalization()
                                         .build();
    ASSERT_EQ(network.getNumLayers(), softmaxLayersBefore + 3);
    const auto softmaxBatchNorm = dynamic_pointer_cast<Api::BatchNormalization>(network.getLayer(softmaxLayersBefore + 1));
    const auto softmax = dynamic_pointer_cast<Api::Softmax>(network.getLayer(softmaxLayersBefore + 2));
    ASSERT_NE(softmaxBatchNorm, nullptr);
    ASSERT_NE(softmax, nullptr);
    EXPECT_EQ(softmaxBatchNorm->getActivation(), nullptr);
    EXPECT_TRUE(softmaxBatchNorm->architectureJson().at("activation").is_null());
    EXPECT_EQ(softmax->getFeatureInput().value(), softmaxBatchNorm->getFeatureOutput().value());
    EXPECT_EQ(softmaxConv.getFeatureOutput().value(), softmax->getFeatureOutput().value());
}

TEST(Convolution2dApi, BatchNormalizationRefusesABiasAndAnEpilogue) {
    Api::Network network("conv2dBatchNormRefusals");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({8, 10, 3}).dataType(DataType::BF16).build();
    EXPECT_THROW(Api::Convolution2d::Builder()
                     .network(network)
                     .featureInput(input.getFeatureOutput().value())
                     .numOutputChannels(4)
                     .filterHeight(3)
                     .filterWidth(3)
                     .hasBias(true)
                     .batchNormalization()
                     .build(),
                 std::invalid_argument);
    EXPECT_THROW(Api::Convolution2d::Builder()
                     .network(network)
                     .featureInput(input.getFeatureOutput().value())
                     .numOutputChannels(4)
                     .filterHeight(3)
                     .filterWidth(3)
                     .noActivation()
                     .epilogue(Api::Convolution2d::epilogueInput().relu())
                     .batchNormalization()
                     .build(),
                 std::invalid_argument);
}

TEST(Convolution2dApi, ExplicitTf32ComputeIsUserSelectableAndRequiresFp32Storage) {
    Api::Network network("conv2dTf32");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({8, 8, 4}).dataType(DataType::FP32).build();
    Api::Convolution2d conv = Api::Convolution2d::Builder()
                                  .network(network)
                                  .featureInput(input.getFeatureOutput().value())
                                  .numOutputChannels(8)
                                  .filterHeight(3)
                                  .filterWidth(3)
                                  .computeDataType(DataType::TF32)
                                  .noActivation()
                                  .build();
    EXPECT_EQ(conv.getComputeDataType(), DataType::TF32);
    EXPECT_EQ(conv.architectureJson().at("compute_data_type").get<DataType>(), DataType::TF32);

    Api::Network fp16Network("conv2dTf32RejectFp16");
    Api::NetworkInput fp16Input =
        Api::NetworkInput::Builder().network(fp16Network).name("input").dimensions({8, 8, 4}).dataType(DataType::FP16).build();
    EXPECT_THROW((void)Api::Convolution2d::Builder()
                     .network(fp16Network)
                     .featureInput(fp16Input.getFeatureOutput().value())
                     .numOutputChannels(8)
                     .filterHeight(3)
                     .filterWidth(3)
                     .computeDataType(DataType::TF32)
                     .noActivation()
                     .build(),
                 std::invalid_argument);
}

TEST(Convolution2dApi, DilationUsesEffectiveKernelAndSerializes) {
    Api::Network network("conv2dDilation");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({11, 13, 3}).dataType(DataType::FP16).build();

    Api::Convolution2d conv = Api::Convolution2d::Builder()
                                  .network(network)
                                  .featureInput(input.getFeatureOutput().value())
                                  .numOutputChannels(5)
                                  .filterHeight(3)
                                  .filterWidth(2)
                                  .verticalStride(2)
                                  .horizontalStride(1)
                                  .verticalDilation(2)
                                  .horizontalDilation(3)
                                  .padding(1, 1, 2, 2)
                                  .noActivation()
                                  .build();

    // Effective kernel is 5x4, so output is floor((11+2-5)/2)+1 by (13+4-4)+1.
    EXPECT_EQ(conv.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{5, 14, 5}));
    EXPECT_EQ(conv.getVerticalDilation(), 2u);
    EXPECT_EQ(conv.getHorizontalDilation(), 3u);
    const json arch = conv.architectureJson();
    EXPECT_EQ(arch.at("vertical_dilation").get<uint32_t>(), 2u);
    EXPECT_EQ(arch.at("horizontal_dilation").get<uint32_t>(), 3u);
}


TEST(Convolution2dApi, RejectsZeroDilation) {
    Api::Network network("conv2dZeroDilation");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({9, 11, 2}).dataType(DataType::FP16).build();

    EXPECT_THROW(Api::Convolution2d::Builder()
                     .network(network)
                     .featureInput(input.getFeatureOutput().value())
                     .numOutputChannels(4)
                     .filterHeight(3)
                     .filterWidth(3)
                     .verticalDilation(0),
                 exception);
    EXPECT_THROW(Api::Convolution2d::Builder()
                     .network(network)
                     .featureInput(input.getFeatureOutput().value())
                     .numOutputChannels(4)
                     .filterHeight(3)
                     .filterWidth(3)
                     .horizontalDilation(0),
                 exception);
    EXPECT_THROW(Api::Convolution2d::Builder()
                     .network(network)
                     .featureInput(input.getFeatureOutput().value())
                     .numOutputChannels(4)
                     .filterHeight(3)
                     .filterWidth(3)
                     .dilation(0),
                 exception);
}

TEST(Convolution2dApi, SameUpperSupportsOddPaddingStrideAndDilation) {
    Api::Network network("conv2dModernSame");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({10, 11, 2}).dataType(DataType::FP16).build();

    Api::Convolution2d conv = Api::Convolution2d::Builder()
                                  .network(network)
                                  .featureInput(input.getFeatureOutput().value())
                                  .numOutputChannels(4)
                                  .filterHeight(4)
                                  .filterWidth(3)
                                  .verticalStride(2)
                                  .horizontalStride(3)
                                  .verticalDilation(2)
                                  .horizontalDilation(2)
                                  .samePadding()
                                  .noActivation()
                                  .build();

    EXPECT_EQ(conv.getPaddingMode(), Api::ConvolutionPaddingMode::SAME_UPPER);
    EXPECT_EQ(conv.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{5, 4, 4}));
    EXPECT_EQ(conv.getPaddingTop(), 2u);
    EXPECT_EQ(conv.getPaddingBottom(), 3u);
    EXPECT_EQ(conv.getPaddingLeft(), 1u);
    EXPECT_EQ(conv.getPaddingRight(), 2u);

    const json arch = conv.architectureJson();
    EXPECT_EQ(arch.at("padding_mode").get<string>(), "same_upper");
    EXPECT_EQ(arch.at("padding_top").get<uint32_t>(), 2u);
    EXPECT_EQ(arch.at("padding_bottom").get<uint32_t>(), 3u);
    EXPECT_EQ(arch.at("padding_left").get<uint32_t>(), 1u);
    EXPECT_EQ(arch.at("padding_right").get<uint32_t>(), 2u);
    EXPECT_EQ(arch.at("vertical_dilation").get<uint32_t>(), 2u);
    EXPECT_EQ(arch.at("horizontal_dilation").get<uint32_t>(), 2u);
}


TEST(Convolution2dApi, SameUpperStrideDilationForwardMatchesIndependentReference) {
    constexpr uint32_t batchSize = 1;
    constexpr uint32_t C = 1;
    constexpr uint32_t H = 5;
    constexpr uint32_t W = 6;
    constexpr uint32_t K = 1;
    constexpr uint32_t R = 4;
    constexpr uint32_t S = 2;
    constexpr uint32_t strideH = 2;
    constexpr uint32_t strideW = 2;
    constexpr uint32_t dilationH = 1;
    constexpr uint32_t dilationW = 2;
    constexpr uint32_t paddingTop = 1;
    constexpr uint32_t paddingBottom = 2;
    constexpr uint32_t paddingLeft = 0;
    constexpr uint32_t paddingRight = 1;

    const vector<float> inputValues = {
        1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f,
        7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f,
        13.0f, 14.0f, 15.0f, 16.0f, 17.0f, 18.0f,
        19.0f, 20.0f, 21.0f, 22.0f, 23.0f, 24.0f,
        25.0f, 26.0f, 27.0f, 28.0f, 29.0f, 30.0f,
    };
    const vector<float> weights = {0.25f, -0.5f, 0.75f, 0.5f, -0.25f, 1.0f, 0.125f, -0.375f};

    Api::Network network("conv2dSameUpperNumerical");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({H, W, C}).dataType(DataType::FP16).build();
    Api::Convolution2d conv = Api::Convolution2d::Builder()
                                  .network(network)
                                  .featureInput(input.getFeatureOutput().value())
                                  .numOutputChannels(K)
                                  .filterHeight(R)
                                  .filterWidth(S)
                                  .verticalStride(strideH)
                                  .horizontalStride(strideW)
                                  .verticalDilation(dilationH)
                                  .horizontalDilation(dilationW)
                                  .samePadding()
                                  .hasBias(false)
                                  .noActivation()
                                  .build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(conv.getFeatureOutput().value())
                                    .dataType(DataType::FP16)
                                    .build();

    ASSERT_EQ(conv.getPaddingTop(), paddingTop);
    ASSERT_EQ(conv.getPaddingBottom(), paddingBottom);
    ASSERT_EQ(conv.getPaddingLeft(), paddingLeft);
    ASSERT_EQ(conv.getPaddingRight(), paddingRight);
    ASSERT_EQ(conv.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{3, 3, K}));

    PlacedConvolution2dFixture fixture = placeSingleConvolution2dNetwork(network, input, output, conv, batchSize, true);
    Stream stream = fixture.physicalConvolution->getStreams()[0];
    setParameterTensor(fixture.physicalConvolution->getParameter("weights"), weights, stream);
    stream.synchronize();

    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(DataType::FP16, {batchSize, H, W, C}));
    writeCpuTensor(featureInHost, inputValues);
    const vector<float> actual = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, batchSize);
    const vector<float> expected = conv2dForwardReferenceGeneral(inputValues,
                                                                 weights,
                                                                 batchSize,
                                                                 C,
                                                                 H,
                                                                 W,
                                                                 K,
                                                                 R,
                                                                 S,
                                                                 strideH,
                                                                 strideW,
                                                                 dilationH,
                                                                 dilationW,
                                                                 paddingTop,
                                                                 paddingBottom,
                                                                 paddingLeft,
                                                                 paddingRight);
    expectAllClose(actual, expected, 7e-2f, 7e-2f, "SAME_UPPER stride+dilation forward");
}

TEST(Convolution2dApi, ValidPaddingIsExplicitFirstClassMode) {
    Api::Network network("conv2dValidMode");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({8, 9, 2}).dataType(DataType::FP16).build();

    Api::Convolution2d conv = Api::Convolution2d::Builder()
                                  .network(network)
                                  .featureInput(input.getFeatureOutput().value())
                                  .numOutputChannels(3)
                                  .filterHeight(3)
                                  .filterWidth(2)
                                  .verticalStride(2)
                                  .validPadding()
                                  .noActivation()
                                  .build();

    EXPECT_EQ(conv.getPaddingMode(), Api::ConvolutionPaddingMode::VALID);
    EXPECT_EQ(conv.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{3, 8, 3}));
    const json arch = conv.architectureJson();
    EXPECT_EQ(arch.at("padding_mode").get<string>(), "valid");
    EXPECT_EQ(arch.at("padding_top").get<uint32_t>(), 0u);
    EXPECT_EQ(arch.at("padding_bottom").get<uint32_t>(), 0u);
    EXPECT_EQ(arch.at("padding_left").get<uint32_t>(), 0u);
    EXPECT_EQ(arch.at("padding_right").get<uint32_t>(), 0u);
}

TEST(Convolution2dApi, MultiInputEpilogueSerializesAuxiliaryBindings) {
    Api::Network network("conv2dMultiInputEpilogue");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({8, 8, 3}).dataType(DataType::FP16).build();
    Api::NetworkInput residual =
        Api::NetworkInput::Builder().network(network).name("residual").dimensions({8, 8, 4}).dataType(DataType::FP16).build();

    Impl::Expression convOutput = Api::Convolution2d::epilogueInput(DataType::FP32, DataType::FP16);
    Impl::Expression residualInput = Api::Convolution2d::epilogueAuxInput("residual", DataType::FP32, DataType::FP16);
    Api::Convolution2d conv = Api::Convolution2d::Builder()
                                  .network(network)
                                  .featureInput(input.getFeatureOutput().value())
                                  .numOutputChannels(4)
                                  .filterHeight(3)
                                  .filterWidth(3)
                                  .padding(1, 1, 1, 1)
                                  .hasBias(false)
                                  .noActivation()
                                  .epilogueInput("residual", residual.getFeatureOutput().value())
                                  .epilogue(convOutput + residualInput)
                                  .build();

    ASSERT_TRUE(conv.isInitialized());
    EXPECT_EQ(conv.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{8, 8, 4}));

    const json j = conv.architectureJson();
    ASSERT_TRUE(j.contains("epilogue"));
    ASSERT_FALSE(j.at("epilogue").is_null());
    ASSERT_TRUE(j.at("epilogue").contains("expected_input_names"));
    const vector<string> expectedInputNames = j.at("epilogue").at("expected_input_names").get<vector<string>>();
    EXPECT_EQ(set<string>(expectedInputNames.begin(), expectedInputNames.end()),
              (set<string>{Api::Convolution2d::epilogueInputName(), "residual"}));
    ASSERT_TRUE(j.contains("epilogue_inputs"));
    ASSERT_EQ(j.at("epilogue_inputs").size(), 1u);
    EXPECT_EQ(j.at("epilogue_inputs").at(0).at("name").get<string>(), "residual");
    EXPECT_EQ(j.at("epilogue_inputs").at(0).at("tensor").at("id").get<uint64_t>(),
              residual.getFeatureOutput().value().getOriginalId());
    ASSERT_EQ(j.at("inputs").size(), 1u) << "primary convolution inputs stay in inputs; aux bindings serialize separately.";
}


TEST(Convolution2dApi, MultiInputEpilogueRunsForwardResidualAdd) {
    constexpr uint32_t batchSize = 1;
    const DataType dataType = DataType::FP16;

    Api::Network network("conv2dMultiInputEpilogueForward");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({3, 3, 1}).dataType(dataType).build();
    Api::NetworkInput residual =
        Api::NetworkInput::Builder().network(network).name("residual").dimensions({3, 3, 1}).dataType(dataType).build();

    Impl::Expression convOutput = Api::Convolution2d::epilogueInput(DataType::FP32, dataType);
    Impl::Expression residualInput = Api::Convolution2d::epilogueAuxInput("residual", DataType::FP32, dataType);
    Api::Convolution2d conv = Api::Convolution2d::Builder()
                                  .network(network)
                                  .featureInput(input.getFeatureOutput().value())
                                  .numOutputChannels(1)
                                  .filterHeight(1)
                                  .filterWidth(1)
                                  .padding(0, 0, 0, 0)
                                  .hasBias(false)
                                  .noActivation()
                                  .epilogueInput("residual", residual.getFeatureOutput().value())
                                  .epilogue(convOutput + residualInput)
                                  .build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(conv.getFeatureOutput().value())
                                    .dataType(dataType)
                                    .build();

    // This test only drives forward inference after manually setting the
    // convolution weights.  Placing for training requires every trainable
    // layer to have an optimizer, which is intentionally irrelevant here.
    shared_ptr<Api::PlacedNetwork> placedNetwork = network.place(batchSize, /*inferenceOnly=*/true);
    Impl::StampedNetwork& stampedNetwork = placedNetwork->getStampedNetwork(0);
    auto physicalInput = dynamic_pointer_cast<Impl::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(input.getId()));
    auto physicalResidual = dynamic_pointer_cast<Impl::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(residual.getId()));
    auto physicalOutput = dynamic_pointer_cast<Impl::NetworkOutput>(stampedNetwork.getPhysicalLayerFromApiLayer(output.getId()));
    auto physicalConv = dynamic_pointer_cast<Impl::CustomLayer>(stampedNetwork.getPhysicalLayerFromApiLayer(conv.getId()));
    ASSERT_NE(physicalInput, nullptr);
    ASSERT_NE(physicalResidual, nullptr);
    ASSERT_NE(physicalOutput, nullptr);
    ASSERT_NE(physicalConv, nullptr);

    Stream stream = physicalConv->getStreams()[0];
    setParameterTensor(physicalConv->getParameter("weights"), {2.0f}, stream);
    stream.synchronize();

    Impl::Tensor inputHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, 3, 3, 1}));
    Impl::Tensor residualHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, 3, 3, 1}));
    const vector<float> inputValues = {1.0f, 2.0f, 3.0f, -1.0f, -2.0f, -3.0f, 0.5f, 1.5f, 2.5f};
    const vector<float> residualValues = {0.25f, 0.50f, 0.75f, 1.0f, 1.25f, 1.50f, -0.25f, -0.50f, -0.75f};
    writeCpuTensor(inputHost, inputValues);
    writeCpuTensor(residualHost, residualValues);

    physicalInput->forward(inputHost, false, batchSize);
    physicalResidual->forward(residualHost, false, batchSize);
    Event outputReady = physicalOutput->getOutputReadyEvent();
    outputReady.synchronize();

    vector<float> expected(inputValues.size());
    for (uint32_t i = 0; i < inputValues.size(); ++i) {
        expected[i] = inputValues[i] * 2.0f + residualValues[i];
    }
    expectAllClose(readCpuTensor(physicalOutput->getFeatureOutput().value()), expected, 7e-2f, 7e-2f, "conv2d residual epilogue");
}


TEST(Convolution2dApi, MultiInputEpilogueRunsForwardBackwardResidualAddAndUpdatesWeights) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t C = 1;
    constexpr uint32_t H = 3;
    constexpr uint32_t W = 3;
    constexpr uint32_t K = 1;
    constexpr uint32_t R = 1;
    constexpr uint32_t S = 1;
    constexpr uint32_t strideH = 1;
    constexpr uint32_t strideW = 1;
    constexpr uint32_t padH = 0;
    constexpr uint32_t padW = 0;
    constexpr float learningRate = 0.1f;
    const DataType dataType = DataType::FP16;

    const vector<float> inputValues = {
        1.0f, 2.0f, -1.0f,
        0.5f, -0.5f, 1.5f,
        2.5f, -2.0f, 0.25f,
        -1.5f, 0.75f, 1.25f,
        0.0f, -0.25f, 2.0f,
        1.0f, -1.0f, 0.5f,
    };
    const vector<float> residualValues = {
        0.25f, -0.50f, 0.75f,
        1.0f, -1.25f, 1.50f,
        -0.25f, 0.50f, -0.75f,
        1.25f, -1.50f, 0.25f,
        -0.50f, 0.75f, -1.0f,
        0.5f, -0.25f, 1.0f,
    };
    const vector<float> upstreamErrors = {
        0.5f, -1.0f, 1.5f,
        -0.25f, 0.75f, -1.25f,
        1.0f, 0.25f, -0.5f,
        -1.5f, 0.5f, 0.25f,
        1.25f, -0.75f, 1.0f,
        0.5f, 1.5f, -1.0f,
    };
    const vector<float> initialWeights = {2.0f};

    shared_ptr<Api::Sgd> weightsSgd = Api::Sgd::Builder().initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();

    Api::Network network("conv2dMultiInputEpilogueForwardBackward");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({H, W, C}).dataType(dataType).build();
    Api::NetworkInput residual =
        Api::NetworkInput::Builder().network(network).name("residual").dimensions({H, W, K}).dataType(dataType).build();
    Api::GradientRivet inputRivet = Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
    Api::GradientRivet residualRivet =
        Api::GradientRivet::Builder().network(network).tensor(residual.getFeatureOutput().value()).build();

    Impl::Expression convOutput = Api::Convolution2d::epilogueInput(DataType::FP32, dataType);
    Impl::Expression residualInput = Api::Convolution2d::epilogueAuxInput("residual", DataType::FP32, dataType);
    Api::Convolution2d conv = Api::Convolution2d::Builder()
                                  .network(network)
                                  .featureInput(inputRivet.getFeatureOutput().value())
                                  .numOutputChannels(K)
                                  .filterHeight(R)
                                  .filterWidth(S)
                                  .verticalStride(strideH)
                                  .horizontalStride(strideW)
                                  .padding(padH, padH, padW, padW)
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
    auto physicalConv = dynamic_pointer_cast<Impl::CustomLayer>(stampedNetwork.getPhysicalLayerFromApiLayer(conv.getId()));
    ASSERT_NE(physicalInput, nullptr);
    ASSERT_NE(physicalResidual, nullptr);
    ASSERT_NE(physicalOutput, nullptr);
    ASSERT_NE(physicalConv, nullptr);
    ASSERT_TRUE(physicalConv->getGradientUpdateStream().has_value());

    Stream stream = physicalConv->getStreams()[0];
    Stream gradientStream = physicalConv->getGradientUpdateStream().value();
    setParameterTensor(physicalConv->getParameter("weights"), initialWeights, stream);
    stream.synchronize();

    Impl::Tensor inputHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, H, W, C}));
    Impl::Tensor residualHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, H, W, K}));
    writeCpuTensor(inputHost, inputValues);
    writeCpuTensor(residualHost, residualValues);

    physicalInput->forward(inputHost, false, batchSize);
    physicalResidual->forward(residualHost, false, batchSize);
    Event outputReady = physicalOutput->getOutputReadyEvent();
    outputReady.synchronize();

    vector<float> expectedForward(inputValues.size());
    for (uint64_t i = 0; i < inputValues.size(); ++i) {
        expectedForward[i] = inputValues[i] * initialWeights[0] + residualValues[i];
    }
    expectAllClose(readCpuTensor(physicalOutput->getFeatureOutput().value()), expectedForward, 7e-2f, 7e-2f,
                   "conv2d residual epilogue forward/backward feature out");

    ASSERT_EQ(physicalConv->getErrorInputs().size(), 1u);
    ASSERT_TRUE(physicalConv->getErrorInputs()[0].has_value());
    ASSERT_EQ(physicalConv->getErrorOutputs().size(), 2u)
        << "Multi-input epilogue backward must produce gradients for the primary convolution input and auxiliary residual input.";
    ASSERT_TRUE(physicalConv->getErrorOutputs()[0].has_value());
    ASSERT_TRUE(physicalConv->getErrorOutputs()[1].has_value());

    Impl::Tensor errorInput = physicalConv->getErrorInputs()[0].value();
    Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
    writeCpuTensor(errorInputHost, upstreamErrors);
    errorInput.copyFromAsync(errorInputHost, stream);
    physicalConv->backward(errorInput, batchSize);

    Impl::Tensor primaryErrorOutputHost = copyTensorToCpu(physicalConv->getErrorOutputs()[0].value(), stream);
    Impl::Tensor residualErrorOutputHost = copyTensorToCpu(physicalConv->getErrorOutputs()[1].value(), stream);
    Impl::Tensor weightsAfterHost = copyTensorToCpu(physicalConv->getParameter("weights")->getStorage().value(), gradientStream);
    stream.synchronize();
    gradientStream.synchronize();

    const vector<float> expectedPrimaryError =
        conv2dErrorReference(upstreamErrors, initialWeights, batchSize, C, H, W, K, R, S, strideH, strideW, padH, padW);
    const vector<float> expectedWeightsGrad =
        conv2dWeightGradReference(inputValues, upstreamErrors, batchSize, C, H, W, K, R, S, strideH, strideW, padH, padW);
    const vector<float> expectedWeightsAfter = sgdUpdatedReference(initialWeights, expectedWeightsGrad, batchSize, learningRate);

    expectAllClose(readCpuTensor(primaryErrorOutputHost), expectedPrimaryError, 8e-2f, 8e-2f,
                   "conv2d residual epilogue primary error out");
    expectAllClose(readCpuTensor(residualErrorOutputHost), upstreamErrors, 8e-2f, 8e-2f,
                   "conv2d residual epilogue auxiliary residual error out");
    expectAllClose(readCpuTensor(weightsAfterHost), expectedWeightsAfter, 8e-2f, 8e-2f,
                   "conv2d residual epilogue weights after");
}

TEST(Convolution2dApi, MultiInputEpilogueRejectsMissingOrInvalidAuxiliaryBindings) {
    Api::Network network("conv2dMultiInputEpilogueRejects");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({8, 8, 3}).dataType(DataType::FP16).build();
    Api::NetworkInput wrongResidual =
        Api::NetworkInput::Builder().network(network).name("wrong_residual").dimensions({8, 8, 5}).dataType(DataType::FP16).build();

    Impl::Expression convOutput = Api::Convolution2d::epilogueInput(DataType::FP32, DataType::FP16);
    Impl::Expression residualInput = Api::Convolution2d::epilogueAuxInput("residual", DataType::FP32, DataType::FP16);

    EXPECT_THROW(static_cast<void>(Api::Convolution2d::epilogueAuxInput("__reserved")), invalid_argument);
    EXPECT_THROW(static_cast<void>(Api::Convolution2d::epilogueAuxInput("weights")), invalid_argument);

    EXPECT_THROW(Api::Convolution2d::Builder()
                     .network(network)
                     .featureInput(input.getFeatureOutput().value())
                     .numOutputChannels(4)
                     .filterHeight(3)
                     .filterWidth(3)
                     .padding(1, 1, 1, 1)
                     .hasBias(false)
                     .noActivation()
                     .epilogue(convOutput + residualInput)
                     .build(),
                 invalid_argument);

    EXPECT_THROW(Api::Convolution2d::Builder()
                     .network(network)
                     .featureInput(input.getFeatureOutput().value())
                     .numOutputChannels(4)
                     .filterHeight(3)
                     .filterWidth(3)
                     .padding(1, 1, 1, 1)
                     .hasBias(false)
                     .noActivation()
                     .epilogueInput("residual", wrongResidual.getFeatureOutput().value())
                     .epilogue(convOutput + residualInput)
                     .build(),
                 exception);
}

TEST(Convolution2dApi, StampsAsPhysicalCustomLayerAllocatesParametersAndSerializesOptimizers) {
    constexpr uint32_t batchSize = 2;
    Api::Network network("conv2dStamp");

    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({6, 6, 3}).dataType(DataType::FP16).build();
    shared_ptr<Api::Sgd> weightsSgd = Api::Sgd::Builder().initialLearningRate(0.01f).decay(0.0f).momentum(0.0f).build();
    shared_ptr<Api::Sgd> biasesSgd = Api::Sgd::Builder().initialLearningRate(0.02f).decay(0.0f).momentum(0.0f).build();
    Api::Convolution2d conv = Api::Convolution2d::Builder()
                                  .network(network)
                                  .featureInput(input.getFeatureOutput().value())
                                  .numOutputChannels(2)
                                  .filterHeight(3)
                                  .filterWidth(3)
                                  .padding(0, 0, 0, 0)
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
    ASSERT_TRUE(j.at("parameters").at("weights").contains("optimizer_override"));
    ASSERT_TRUE(j.at("parameters").at("biases").contains("optimizer_override"));

    PlacedConvolution2dFixture fixture = placeSingleConvolution2dNetwork(network, input, output, conv, batchSize, false);
    ASSERT_EQ(fixture.stampedNetwork->getNumTrainableLayers(), 1u);
    EXPECT_EQ(fixture.physicalConvolution->getLayerType(), "CustomLayer<Convolution2d>");
    EXPECT_EQ(fixture.physicalConvolution->listParameters(), (vector<string>{"weights", "biases"}));

    Impl::Tensor weights = fixture.physicalConvolution->getParameter("weights")->getStorage().value();
    Impl::Tensor biases = fixture.physicalConvolution->getParameter("biases")->getStorage().value();
    EXPECT_EQ(weights.getDimensions(), (vector<uint64_t>{2, 3, 3, 3}));
    EXPECT_EQ(biases.getDimensions(), (vector<uint64_t>{2}));
    EXPECT_EQ(weights.getDataType(), DataType::FP16);
    EXPECT_EQ(biases.getDataType(), DataType::FP16);
    EXPECT_TRUE(fixture.physicalConvolution->getParameter("weights")->hasOptimizer());
    EXPECT_TRUE(fixture.physicalConvolution->getParameter("biases")->hasOptimizer());
}


TEST(Convolution2dApi, ThreePassForwardBackwardWithSgdUpdatesWeightsAndBiases) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t C = 1;
    constexpr uint32_t H = 3;
    constexpr uint32_t W = 3;
    constexpr uint32_t K = 1;
    constexpr uint32_t R = 2;
    constexpr uint32_t S = 2;
    constexpr uint32_t strideH = 1;
    constexpr uint32_t strideW = 1;
    constexpr uint32_t padH = 0;
    constexpr uint32_t padW = 0;
    constexpr uint32_t OH = 2;
    constexpr uint32_t OW = 2;
    constexpr float learningRate = 0.1f;
    const DataType dataType = DataType::FP16;

    vector<float> currentWeights = {0.25f, -0.50f, 0.75f, 0.50f};
    vector<float> currentBiases = {0.125f};

    const vector<vector<float>> inputsByPass = {
        {1.0f, 0.5f, -0.5f, 0.25f, -1.0f, 0.75f, 1.5f, -0.25f, 0.0f, -0.5f, 1.0f, 0.25f, -1.25f, 0.5f, 1.25f, 0.75f, -0.75f, 1.5f},
        {0.5f, -1.5f, 1.0f, 1.25f, 0.0f, -0.25f, -1.0f, 0.75f, 0.5f, 1.5f, -0.5f, 0.25f, 0.0f, 1.0f, -1.25f, 0.5f, 0.25f, -0.75f},
        {-1.0f, 0.25f, 1.25f, 0.75f, -0.5f, 0.5f, 1.0f, -1.5f, 0.0f, 0.25f, 1.5f, -0.75f, -0.5f, 0.75f, 1.0f, -1.25f, 0.5f, 0.0f},
    };
    const vector<vector<float>> errorsByPass = {
        {0.5f, -1.0f, 1.5f, -0.25f, 0.75f, -1.25f, 1.0f, 0.25f},
        {-1.5f, 0.5f, 0.25f, 1.25f, -0.75f, 1.0f, 0.5f, 1.5f},
        {0.75f, 1.25f, -0.25f, -1.0f, 0.5f, 1.75f, 1.5f, -1.25f},
    };

    shared_ptr<Api::Sgd> weightsSgd = Api::Sgd::Builder().initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();
    shared_ptr<Api::Sgd> biasesSgd = Api::Sgd::Builder().initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();

    Api::Network network("conv2dThreePasses");
    Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions({H, W, C}).dataType(dataType).build();
    Api::GradientRivet inputRivet = Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
    Api::Convolution2d conv = Api::Convolution2d::Builder()
                                  .network(network)
                                  .featureInput(inputRivet.getFeatureOutput().value())
                                  .numOutputChannels(K)
                                  .filterHeight(R)
                                  .filterWidth(S)
                                  .verticalStride(strideH)
                                  .horizontalStride(strideW)
                                  .padding(padH, padH, padW, padW)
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

    PlacedConvolution2dFixture fixture = placeSingleConvolution2dNetwork(network, input, output, conv, batchSize, false);
    ASSERT_TRUE(fixture.physicalConvolution->getGradientUpdateStream().has_value());
    Stream stream = fixture.physicalConvolution->getStreams()[0];
    Stream gradientStream = fixture.physicalConvolution->getGradientUpdateStream().value();

    setParameterTensor(fixture.physicalConvolution->getParameter("weights"), currentWeights, stream);
    setParameterTensor(fixture.physicalConvolution->getParameter("biases"), currentBiases, stream);
    stream.synchronize();

    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, H, W, C}));

    for (uint32_t pass = 0; pass < inputsByPass.size(); ++pass) {
        writeCpuTensor(featureInHost, inputsByPass[pass]);
        const vector<float> actualForward = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, batchSize);
        const vector<float> expectedForward = conv2dForwardReference(
            inputsByPass[pass], currentWeights, currentBiases, batchSize, C, H, W, K, R, S, strideH, strideW, padH, padW, true);
        expectAllClose(actualForward, expectedForward, 7e-2f, 7e-2f, "pass " + to_string(pass) + " feature out");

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
            << "Convolution2d shared-backward preparation must materialize the weights gradient.";
        EXPECT_TRUE(fixture.physicalConvolution->getParameter("biases")->getOptimizer()->getWeightsGradient().has_value())
            << "Convolution2d shared-backward preparation must materialize the biases gradient.";
        Impl::Tensor weightsAfterHost =
            copyTensorToCpu(fixture.physicalConvolution->getParameter("weights")->getStorage().value(), gradientStream);
        Impl::Tensor biasesAfterHost =
            copyTensorToCpu(fixture.physicalConvolution->getParameter("biases")->getStorage().value(), gradientStream);
        stream.synchronize();
        gradientStream.synchronize();

        const vector<float> expectedErrorOut =
            conv2dErrorReference(errorsByPass[pass], currentWeights, batchSize, C, H, W, K, R, S, strideH, strideW, padH, padW);
        const vector<float> expectedWeightsGrad =
            conv2dWeightGradReference(inputsByPass[pass], errorsByPass[pass], batchSize, C, H, W, K, R, S, strideH, strideW, padH, padW);
        const vector<float> expectedBiasesGrad = conv2dBiasGradReference(errorsByPass[pass], batchSize, K, OH, OW);
        currentWeights = sgdUpdatedReference(currentWeights, expectedWeightsGrad, batchSize, learningRate);
        currentBiases = sgdUpdatedReference(currentBiases, expectedBiasesGrad, batchSize, learningRate);

        expectAllClose(readCpuTensor(errorOutputHost), expectedErrorOut, 8e-2f, 8e-2f, "pass " + to_string(pass) + " error out");
        expectAllClose(readCpuTensor(weightsAfterHost), currentWeights, 8e-2f, 8e-2f, "pass " + to_string(pass) + " weights after");
        expectAllClose(readCpuTensor(biasesAfterHost), currentBiases, 8e-2f, 8e-2f, "pass " + to_string(pass) + " biases after");
    }
}

TEST(Convolution2dApi, ArchitectureSaveLoadRoundTripPreservesConfigurationAndDeserializedLayerRunsForward) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t C = 1;
    constexpr uint32_t H = 3;
    constexpr uint32_t W = 3;
    constexpr uint32_t K = 1;
    constexpr uint32_t R = 2;
    constexpr uint32_t S = 2;
    const DataType dataType = DataType::FP16;

    const vector<float> inputValues = {
        1.0f, 0.5f, -0.5f, 0.25f, -1.0f, 0.75f, 1.5f, -0.25f, 0.0f, -0.5f, 1.0f, 0.25f, -1.25f, 0.5f, 1.25f, 0.75f, -0.75f, 1.5f};
    const vector<float> weightValues = {0.25f, -0.50f, 0.75f, 0.50f};
    const vector<float> biasValues = {0.125f};

    const string networkName = "conv2d_arch_round_trip";
    filesystem::path archiveDir = makeUniqueTestArchiveDir(networkName);

    try {
        Api::Network network(networkName);
        Api::NetworkInput input =
            Api::NetworkInput::Builder().network(network).name("input").dimensions({H, W, C}).dataType(dataType).build();
        Api::Convolution2d conv = Api::Convolution2d::Builder()
                                      .network(network)
                                      .featureInput(input.getFeatureOutput().value())
                                      .numOutputChannels(K)
                                      .filterHeight(R)
                                      .filterWidth(S)
                                      .validPadding()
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
        shared_ptr<Api::Convolution2d> loadedConv = findOnlyLayerOfType<Api::Convolution2d>(loadedNetwork);
        shared_ptr<Api::NetworkOutput> loadedOutput = findOnlyLayerOfType<Api::NetworkOutput>(loadedNetwork);
        ASSERT_NE(loadedInput, nullptr);
        ASSERT_NE(loadedConv, nullptr);
        ASSERT_NE(loadedOutput, nullptr);

        const json j = loadedConv->architectureJson();
        EXPECT_EQ(j.at("layer_type").get<string>(), "convolution_2d");
        EXPECT_EQ(j.at("filter_height").get<uint32_t>(), R);
        EXPECT_EQ(j.at("filter_width").get<uint32_t>(), S);
        EXPECT_EQ(j.at("num_output_channels").get<uint32_t>(), K);
        EXPECT_EQ(loadedConv->getPaddingMode(), Api::ConvolutionPaddingMode::VALID);
        EXPECT_EQ(j.at("padding_mode").get<string>(), "valid");
        EXPECT_TRUE(j.at("has_bias").get<bool>());
        EXPECT_TRUE(j.at("activation").is_null());

        PlacedConvolution2dFixture fixture =
            placeSingleConvolution2dNetwork(loadedNetwork, *loadedInput, *loadedOutput, *loadedConv, batchSize, true);
        Stream stream = fixture.physicalConvolution->getStreams()[0];
        setParameterTensor(fixture.physicalConvolution->getParameter("weights"), weightValues, stream);
        setParameterTensor(fixture.physicalConvolution->getParameter("biases"), biasValues, stream);
        stream.synchronize();

        Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, H, W, C}));
        writeCpuTensor(featureInHost, inputValues);

        const vector<float> actual = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, batchSize);
        const vector<float> expected =
            conv2dForwardReference(inputValues, weightValues, biasValues, batchSize, C, H, W, K, R, S, 1, 1, 0, 0, true);
        expectAllClose(actual, expected, 7e-2f, 7e-2f, "loaded conv2d output");
    } catch (...) {
        filesystem::remove_all(archiveDir);
        throw;
    }
    filesystem::remove_all(archiveDir);
}

TEST(Convolution2dApi, AsymmetricPaddingSaveLoadRoundTripPreservesAllFourSides) {
    const string networkName = "conv2d_asymmetric_padding_round_trip";
    filesystem::path archiveDir = makeUniqueTestArchiveDir(networkName);

    try {
        Api::Network network(networkName);
        Api::NetworkInput input = Api::NetworkInput::Builder()
                                      .network(network)
                                      .name("input")
                                      .dimensions({7, 8, 4})
                                      .dataType(DataType::FP16)
                                      .build();
        Api::Convolution2d conv = Api::Convolution2d::Builder()
                                      .network(network)
                                      .featureInput(input.getFeatureOutput().value())
                                      .numOutputChannels(6)
                                      .filterHeight(3)
                                      .filterWidth(4)
                                      .padding(1, 2, 3, 0)
                                      .groups(2)
                                      .noActivation()
                                      .build();
        Api::NetworkOutput::Builder()
            .network(network)
            .name("output")
            .inputTensor(conv.getFeatureOutput().value())
            .dataType(DataType::FP16)
            .build();

        const json source = conv.architectureJson();
        EXPECT_EQ(source.at("version").get<string>(), "1.0.0");
        EXPECT_EQ(source.at("padding_mode").get<string>(), "explicit");
        EXPECT_EQ(source.at("padding_top").get<uint32_t>(), 1u);
        EXPECT_EQ(source.at("padding_bottom").get<uint32_t>(), 2u);
        EXPECT_EQ(source.at("padding_left").get<uint32_t>(), 3u);
        EXPECT_EQ(source.at("padding_right").get<uint32_t>(), 0u);
        EXPECT_EQ(source.at("groups").get<uint32_t>(), 2u);
        EXPECT_EQ(source.at("parameters").at("weights").at("shape"), json::array({6, 3, 4, 2}));
        EXPECT_FALSE(source.contains("vertical_padding"));
        EXPECT_FALSE(source.contains("horizontal_padding"));

        network.save(archiveDir.string(), true);

        Api::Network loadedNetwork(networkName);
        loadedNetwork.load(archiveDir.string());
        shared_ptr<Api::Convolution2d> loadedConv = findOnlyLayerOfType<Api::Convolution2d>(loadedNetwork);
        ASSERT_NE(loadedConv, nullptr);

        EXPECT_EQ(loadedConv->getPaddingMode(), Api::ConvolutionPaddingMode::EXPLICIT);
        EXPECT_EQ(loadedConv->getPaddingTop(), 1u);
        EXPECT_EQ(loadedConv->getPaddingBottom(), 2u);
        EXPECT_EQ(loadedConv->getPaddingLeft(), 3u);
        EXPECT_EQ(loadedConv->getPaddingRight(), 0u);
        EXPECT_EQ(loadedConv->getGroups(), 2u);
        const json loaded = loadedConv->architectureJson();
        EXPECT_EQ(loaded.at("version").get<string>(), "1.0.0");
        EXPECT_EQ(loaded.at("padding_mode").get<string>(), "explicit");
        EXPECT_EQ(loaded.at("padding_top").get<uint32_t>(), 1u);
        EXPECT_EQ(loaded.at("padding_bottom").get<uint32_t>(), 2u);
        EXPECT_EQ(loaded.at("padding_left").get<uint32_t>(), 3u);
        EXPECT_EQ(loaded.at("padding_right").get<uint32_t>(), 0u);
        EXPECT_EQ(loaded.at("groups").get<uint32_t>(), 2u);
        EXPECT_EQ(loaded.at("parameters").at("weights").at("shape"), json::array({6, 3, 4, 2}));
        EXPECT_FALSE(loaded.contains("vertical_padding"));
        EXPECT_FALSE(loaded.contains("horizontal_padding"));
    } catch (...) {
        filesystem::remove_all(archiveDir);
        throw;
    }
    filesystem::remove_all(archiveDir);
}

TEST(Convolution2dApi, SameUpperSaveLoadRoundTripPreservesSemanticModeAndResolvedSides) {
    const string networkName = "conv2d_same_upper_round_trip";
    filesystem::path archiveDir = makeUniqueTestArchiveDir(networkName);

    try {
        Api::Network network(networkName);
        Api::NetworkInput input = Api::NetworkInput::Builder()
                                      .network(network)
                                      .name("input")
                                      .dimensions({10, 11, 2})
                                      .dataType(DataType::FP16)
                                      .build();
        Api::Convolution2d conv = Api::Convolution2d::Builder()
                                      .network(network)
                                      .featureInput(input.getFeatureOutput().value())
                                      .numOutputChannels(3)
                                      .filterHeight(4)
                                      .filterWidth(3)
                                      .verticalStride(2)
                                      .horizontalStride(3)
                                      .verticalDilation(2)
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

        ASSERT_EQ(conv.getPaddingMode(), Api::ConvolutionPaddingMode::SAME_UPPER);
        ASSERT_EQ(conv.getPaddingTop(), 2u);
        ASSERT_EQ(conv.getPaddingBottom(), 3u);
        ASSERT_EQ(conv.getPaddingLeft(), 1u);
        ASSERT_EQ(conv.getPaddingRight(), 2u);

        network.save(archiveDir.string(), true);

        Api::Network loadedNetwork(networkName);
        loadedNetwork.load(archiveDir.string());
        shared_ptr<Api::Convolution2d> loadedConv = findOnlyLayerOfType<Api::Convolution2d>(loadedNetwork);
        ASSERT_NE(loadedConv, nullptr);

        EXPECT_EQ(loadedConv->getPaddingMode(), Api::ConvolutionPaddingMode::SAME_UPPER);
        EXPECT_EQ(loadedConv->getPaddingTop(), 2u);
        EXPECT_EQ(loadedConv->getPaddingBottom(), 3u);
        EXPECT_EQ(loadedConv->getPaddingLeft(), 1u);
        EXPECT_EQ(loadedConv->getPaddingRight(), 2u);
        const json loaded = loadedConv->architectureJson();
        EXPECT_EQ(loaded.at("padding_mode").get<string>(), "same_upper");
        EXPECT_EQ(loaded.at("padding_top").get<uint32_t>(), 2u);
        EXPECT_EQ(loaded.at("padding_bottom").get<uint32_t>(), 3u);
        EXPECT_EQ(loaded.at("padding_left").get<uint32_t>(), 1u);
        EXPECT_EQ(loaded.at("padding_right").get<uint32_t>(), 2u);
    } catch (...) {
        filesystem::remove_all(archiveDir);
        throw;
    }
    filesystem::remove_all(archiveDir);
}

// Rule: depthwise convolutions whose forward and gradients the direct kernels hold run on them; the others they cover
// (groups of several channels) run on the faster of them and cuDNN, timed when the layer is placed; every other is
// cuDNN's. By the measuring switch the direct kernels run every layer they cover, or none.
TEST(Convolution2dApi, DepthwiseConvolutionsTakeTheDirectKernel) {
    const auto layer = [](DataType dtype, uint32_t channels, uint32_t outputs, uint32_t groups, uint32_t filter, auto configure) {
        Api::Network network("conv2d_direct_rule");
        Api::NetworkInput input =
            Api::NetworkInput::Builder().network(network).name("input").dimensions({16, 17, channels}).dataType(dtype).build();
        Api::Convolution2d::Builder builder;
        builder.network(network)
            .featureInput(input.getFeatureOutput().value())
            .numOutputChannels(outputs)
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
    const auto same = [](Api::Convolution2d::Builder& b) { b.samePadding(); };
    const auto strided = [](Api::Convolution2d::Builder& b) { b.samePadding().verticalStride(2).horizontalStride(2); };
    EXPECT_TRUE(direct(DataType::BF16, 8, 8, 8, 3, same));  // Swish, the default
    EXPECT_TRUE(direct(DataType::FP16, 8, 8, 8, 3, same));
    EXPECT_TRUE(direct(DataType::FP32, 8, 8, 8, 3, same));
    EXPECT_TRUE(direct(DataType::BF16, 8, 8, 8, 3, [](auto& b) { b.samePadding().noActivation(); }));
    EXPECT_TRUE(direct(DataType::BF16, 8, 8, 8, 3, [](auto& b) { b.samePadding().activation(Api::Gelu::Builder().build()); }));
    EXPECT_TRUE(direct(DataType::BF16, 8, 8, 8, 3, [](auto& b) { b.samePadding().activation(Api::Relu::Builder().build()); }));
    EXPECT_TRUE(direct(DataType::BF16, 8, 8, 8, 3, [](auto& b) { b.samePadding().noActivation().epilogue(Api::Convolution2d::epilogueInput().relu()); }));
    EXPECT_TRUE(direct(DataType::BF16, 8, 8, 8, 3, [](auto& b) { b.samePadding().verticalStride(2).horizontalStride(2); }));
    EXPECT_TRUE(direct(DataType::BF16, 8, 8, 8, 3, [](auto& b) { b.samePadding().dilation(2); }));
    EXPECT_TRUE(direct(DataType::BF16, 8, 8, 8, 3, [](auto& b) { b.validPadding(); }));
    EXPECT_TRUE(direct(DataType::BF16, 8, 8, 8, 5, [](auto& b) { b.samePadding().verticalStride(2).horizontalStride(2); }));
    EXPECT_TRUE(direct(DataType::BF16, 8, 8, 8, 7, same));
    EXPECT_TRUE(direct(DataType::BF16, 8, 8, 8, 9, same));
    EXPECT_TRUE(direct(DataType::BF16, 1, 1, 1, 1, [](auto& b) { b.validPadding(); }));  // one channel: depthwise too
    EXPECT_TRUE(direct(DataType::BF16, 8, 8, 8, 11, same));  // in two window kernels, its gradient in parts too
    EXPECT_TRUE(direct(DataType::BF16, 8, 8, 8, 11, [](auto& b) { b.samePadding().verticalStride(2).horizontalStride(2); }));
    EXPECT_FALSE(direct(DataType::BF16, 8, 8, 8, 3, [](auto& b) { b.padding(3, 1, 1, 1); }));  // zeros past the filter's reach
    EXPECT_FALSE(direct(DataType::BF16, 8, 8, 4, 3, same));    // 2 in, 2 out a group
    EXPECT_FALSE(direct(DataType::BF16, 8, 16, 8, 3, same));   // a depth multiplier: 1 in, 2 out
    EXPECT_FALSE(direct(DataType::BF16, 8, 8, 1, 3, same));    // channel mixing
    // Batch normalization after it: the layer stamped is an inner convolution of the same geometry, with no bias and no
    // activation (the normalization follows it, with the activation in its kernels).
    {
        Api::Network network("conv2d_direct_rule_batch_norm");
        Api::NetworkInput input =
            Api::NetworkInput::Builder().network(network).name("input").dimensions({16, 17, 8}).dataType(DataType::BF16).build();
        Api::Convolution2d conv = Api::Convolution2d::Builder()
                                      .network(network)
                                      .featureInput(input.getFeatureOutput().value())
                                      .numOutputChannels(8)
                                      .filterHeight(3)
                                      .filterWidth(3)
                                      .groups(8)
                                      .samePadding()
                                      .noActivation()
                                      .batchNormalization()
                                      .build();
        EXPECT_TRUE(conv.usesDirectKernel());
    }

    // Not depthwise and covered: the faster of the two when the layer is placed. Groups of up to 16 input channels (a
    // dense convolution of that few among them) and of up to 16 output channels, at any stride: past that the input's
    // gradient has no kernel.
    EXPECT_TRUE(contested(DataType::BF16, 8, 8, 4, 3, same));
    EXPECT_TRUE(contested(DataType::FP32, 8, 8, 4, 3, same));
    EXPECT_TRUE(contested(DataType::BF16, 8, 16, 8, 3, same));
    EXPECT_TRUE(contested(DataType::BF16, 8, 8, 1, 3, same));
    EXPECT_TRUE(contested(DataType::BF16, 32, 32, 2, 3, strided));  // 16 a group
    EXPECT_TRUE(contested(DataType::BF16, 8, 8, 2, 5, same));       // 5 x 5 at 4 a group
    EXPECT_FALSE(contested(DataType::BF16, 8, 8, 8, 3, same));      // depthwise: the direct kernels'
    EXPECT_FALSE(contested(DataType::BF16, 64, 64, 2, 3, same));    // 32 a group: cuDNN's
    EXPECT_FALSE(direct(DataType::BF16, 64, 64, 2, 3, same));
    EXPECT_FALSE(contested(DataType::BF16, 3, 32, 1, 3, strided));  // a stem: its input's gradient has no kernel
    EXPECT_FALSE(contested(DataType::BF16, 3, 32, 1, 3, same));     // at a stride or not
    EXPECT_TRUE(contested(DataType::BF16, 3, 16, 1, 3, same));      // 16 outputs a group
    EXPECT_FALSE(contested(DataType::BF16, 8, 8, 4, 3, [](auto& b) { b.padding(3, 1, 1, 1); }));

    // The measuring switch sends every layer to cuDNN (THOR_DIRECT_CONVND_LAYERS=cudnn), and back.
    Impl::setConvNdLayerKernelsForTests(Impl::ConvNdLayerKernels::CUDNN);
    EXPECT_FALSE(direct(DataType::BF16, 8, 8, 8, 3, same));
    EXPECT_FALSE(contested(DataType::BF16, 8, 8, 4, 3, same));
    // =direct: the direct kernels wherever they cover, without a contest.
    Impl::setConvNdLayerKernelsForTests(Impl::ConvNdLayerKernels::DIRECT);
    EXPECT_TRUE(direct(DataType::BF16, 8, 8, 8, 3, same));
    EXPECT_FALSE(contested(DataType::BF16, 8, 8, 4, 3, same));
    EXPECT_TRUE(direct(DataType::BF16, 8, 8, 4, 3, same));    // 2 in, 2 out a group
    EXPECT_TRUE(direct(DataType::FP32, 8, 8, 4, 3, same));
    EXPECT_TRUE(direct(DataType::BF16, 8, 16, 8, 3, same));   // a depth multiplier: 1 in, 2 out
    EXPECT_TRUE(direct(DataType::BF16, 8, 8, 1, 3, same));    // channel mixing, 8 to 8
    EXPECT_TRUE(direct(DataType::BF16, 32, 32, 2, 3, same));  // 16 a group
    EXPECT_TRUE(direct(DataType::BF16, 32, 32, 2, 3, strided));
    EXPECT_TRUE(direct(DataType::BF16, 8, 8, 2, 5, same));    // 5 x 5 at 4 a group, in parts
    EXPECT_FALSE(direct(DataType::BF16, 64, 64, 2, 3, same));  // 32 a group
    EXPECT_FALSE(direct(DataType::BF16, 32, 32, 1, 3, same));  // dense of 32
    // A stem: its forward is covered, its input's gradient (32 outputs a group) is not.
    EXPECT_FALSE(direct(DataType::BF16, 3, 32, 1, 3, strided));
    EXPECT_FALSE(direct(DataType::BF16, 8, 8, 4, 3, [](auto& b) { b.padding(3, 1, 1, 1); }));
    // =mixed: cuDNN's forward with the kernels' backward wherever they cover, neither the kernels' layer nor a contest.
    Impl::setConvNdLayerKernelsForTests(Impl::ConvNdLayerKernels::MIXED);
    EXPECT_FALSE(direct(DataType::BF16, 8, 8, 8, 3, same));
    EXPECT_FALSE(direct(DataType::BF16, 8, 8, 4, 3, same));
    EXPECT_FALSE(contested(DataType::BF16, 8, 8, 4, 3, same));
    // =rule is the default.
    Impl::setConvNdLayerKernelsForTests(Impl::ConvNdLayerKernels::RULE);
    EXPECT_TRUE(direct(DataType::BF16, 8, 8, 8, 3, same));
    EXPECT_FALSE(direct(DataType::BF16, 8, 8, 4, 3, same));
    EXPECT_TRUE(contested(DataType::BF16, 8, 8, 4, 3, same));
    Impl::setConvNdLayerKernelsForTests(std::nullopt);
    EXPECT_FALSE(direct(DataType::BF16, 8, 8, 4, 3, same));
    EXPECT_TRUE(contested(DataType::BF16, 8, 8, 4, 3, same));
    EXPECT_EQ(Impl::parseConvNdLayerKernels(nullptr), Impl::ConvNdLayerKernels::RULE);
    EXPECT_EQ(Impl::parseConvNdLayerKernels(""), Impl::ConvNdLayerKernels::RULE);
    EXPECT_EQ(Impl::parseConvNdLayerKernels("rule"), Impl::ConvNdLayerKernels::RULE);
    EXPECT_EQ(Impl::parseConvNdLayerKernels("direct"), Impl::ConvNdLayerKernels::DIRECT);
    EXPECT_EQ(Impl::parseConvNdLayerKernels("cudnn"), Impl::ConvNdLayerKernels::CUDNN);
    EXPECT_EQ(Impl::parseConvNdLayerKernels("mixed"), Impl::ConvNdLayerKernels::MIXED);
    for (const char* text : {"CUDNN", "library", " direct", "1"}) {
        SCOPED_TRACE(text);
        EXPECT_THROW((void)Impl::parseConvNdLayerKernels(text), std::invalid_argument);
    }
}

namespace {

struct Grouped2dReference {
    vector<float> y, dx, dw, db;
};

// A convolution of x [N, H, W, C] with the filter [K, R, S, C / groups] (depthwise: [C, R, S, 1]), a bias and ReLU, and
// its gradients from dY, in double: an output channel k reads its group's C / groups input channels, group
// k / (K / groups). ReLU's gradient at z == 0 is autodiff's 0.5 (the tests' values never make a tie).
Grouped2dReference grouped2dReference(const vector<float>& x,
                                      const vector<float>& w,
                                      const vector<float>& b,
                                      const vector<float>& dy,
                                      uint64_t N,
                                      uint64_t H,
                                      uint64_t W,
                                      uint64_t C,
                                      uint64_t K,
                                      uint64_t groups,
                                      uint64_t R,
                                      uint64_t S,
                                      uint64_t stride,
                                      uint64_t pad) {
    const uint64_t OH = (H + 2 * pad - R) / stride + 1, OW = (W + 2 * pad - S) / stride + 1;
    const uint64_t groupInputs = C / groups, groupOutputs = K / groups;
    vector<double> y(N * OH * OW * K), dx(x.size(), 0.0), dw(w.size(), 0.0), db(K, 0.0);
    for (uint64_t n = 0; n < N; ++n)
        for (uint64_t oh = 0; oh < OH; ++oh)
            for (uint64_t ow = 0; ow < OW; ++ow)
                for (uint64_t k = 0; k < K; ++k) {
                    const uint64_t firstInput = (k / groupOutputs) * groupInputs;
                    double z = b[k];
                    for (uint64_t r = 0; r < R; ++r)
                        for (uint64_t s = 0; s < S; ++s) {
                            const int64_t ih = static_cast<int64_t>(oh * stride + r) - static_cast<int64_t>(pad);
                            const int64_t iw = static_cast<int64_t>(ow * stride + s) - static_cast<int64_t>(pad);
                            if (ih < 0 || iw < 0 || ih >= static_cast<int64_t>(H) || iw >= static_cast<int64_t>(W))
                                continue;
                            for (uint64_t i = 0; i < groupInputs; ++i)
                                z += static_cast<double>(x[((n * H + ih) * W + iw) * C + firstInput + i]) *
                                     w[((k * R + r) * S + s) * groupInputs + i];
                        }
                    const uint64_t at = ((n * OH + oh) * OW + ow) * K + k;
                    y[at] = std::max(z, 0.0);
                    const double dz = dy[at] * (z > 0.0 ? 1.0 : z < 0.0 ? 0.0 : 0.5);
                    db[k] += dz;
                    for (uint64_t r = 0; r < R; ++r)
                        for (uint64_t s = 0; s < S; ++s) {
                            const int64_t ih = static_cast<int64_t>(oh * stride + r) - static_cast<int64_t>(pad);
                            const int64_t iw = static_cast<int64_t>(ow * stride + s) - static_cast<int64_t>(pad);
                            if (ih < 0 || iw < 0 || ih >= static_cast<int64_t>(H) || iw >= static_cast<int64_t>(W))
                                continue;
                            for (uint64_t i = 0; i < groupInputs; ++i) {
                                const uint64_t xi = ((n * H + ih) * W + iw) * C + firstInput + i;
                                const uint64_t wi = ((k * R + r) * S + s) * groupInputs + i;
                                dw[wi] += dz * x[xi];
                                dx[xi] += dz * w[wi];
                            }
                        }
                }
    const auto toFloat = [](const vector<double>& v) { return vector<float>(v.begin(), v.end()); };
    return {toFloat(y), toFloat(dx), toFloat(dw), toFloat(db)};
}

// Values that are not multiples of a small power of two, so a sum is never exactly 0.
vector<float> irregularValues(uint64_t count, double seed) {
    vector<float> values(count);
    for (uint64_t i = 0; i < count; ++i)
        values[i] = static_cast<float>(0.5 * std::sin(0.731 * static_cast<double>(i) + seed));
    return values;
}

// A layer of an R x R filter with a bias and ReLU, C channels to K in `groups` groups, trains on the direct kernels:
// its output, its error output and its updated weights and biases over two passes of SGD are the definition's. A layer
// that is not depthwise is the direct kernels' by the layers' setting, which this sets and leaves as it was; or, with
// contested, it is left to the rule: the layer times the direct kernels against cuDNN when it is placed, a direction,
// and trains on the faster of what it can run, to the same values (cuDNN's within its algorithms' rounding); or, with
// mixed, it runs cuDNN's forward and the kernels' backward by setting.
void trainsOnTheDirectKernel(uint32_t H,
                             uint32_t W,
                             uint32_t R,
                             uint32_t stride,
                             uint32_t pad,
                             uint32_t C = 8,
                             uint32_t K = 8,
                             uint32_t groups = 8,
                             bool contested = false,
                             bool mixed = false) {
    constexpr uint32_t batchSize = 2;
    const uint32_t S = R;
    const float tolerance = contested || mixed ? 2e-3f : 1e-4f;
    std::optional<Impl::ScopedConvNdLayerKernelsForTests> layerKernels;
    if (mixed) {
        layerKernels.emplace(Impl::ConvNdLayerKernels::MIXED);
    } else if (!contested && (groups != C || K != C)) {
        layerKernels.emplace(Impl::ConvNdLayerKernels::DIRECT);
    }
    if (contested) Impl::clearConvNdLayerContestsForTests();
    const uint64_t contestsBefore = Impl::convNdLayerContestsTimed();
    const uint32_t OH = (H + 2 * pad - R) / stride + 1, OW = (W + 2 * pad - S) / stride + 1;
    constexpr float learningRate = 0.1f;
    const DataType dataType = DataType::FP32;

    vector<float> currentWeights = irregularValues(K * R * S * (C / groups), 1.0);
    vector<float> currentBiases = irregularValues(K, 2.0);

    shared_ptr<Api::Sgd> weightsSgd = Api::Sgd::Builder().initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();
    shared_ptr<Api::Sgd> biasesSgd = Api::Sgd::Builder().initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();
    Api::Network network("conv2dDirect" + to_string(R) + "g" + to_string(groups));
    Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions({H, W, C}).dataType(dataType).build();
    Api::GradientRivet inputRivet = Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
    Api::Convolution2d conv = Api::Convolution2d::Builder()
                                  .network(network)
                                  .featureInput(inputRivet.getFeatureOutput().value())
                                  .numOutputChannels(K)
                                  .filterHeight(R)
                                  .filterWidth(S)
                                  .groups(groups)
                                  .verticalStride(stride)
                                  .horizontalStride(stride)
                                  .padding(pad, pad, pad, pad)
                                  .hasBias(true)
                                  .weightsOptimizer(weightsSgd)
                                  .biasesOptimizer(biasesSgd)
                                  .activation(Api::Relu::Builder().build())
                                  .build();
    ASSERT_EQ(conv.usesDirectKernel(), !contested && !mixed);
    ASSERT_EQ(conv.contestsDirectKernel(), contested);
    Api::GradientRivet outputRivet = Api::GradientRivet::Builder().network(network).tensor(conv.getFeatureOutput().value()).build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(outputRivet.getFeatureOutput().value())
                                    .dataType(dataType)
                                    .build();

    PlacedConvolution2dFixture fixture = placeSingleConvolution2dNetwork(network, input, output, conv, batchSize, false);
    ASSERT_TRUE(fixture.physicalConvolution->getGradientUpdateStream().has_value());
    // The engines of the layer's plans, read off their stages.
    const Impl::CustomLayer::StampedPlansForDiagnostics stamped = fixture.physicalConvolution->stampedPlansForDiagnostics();
    ASSERT_NE(stamped.forward, nullptr);
    ASSERT_NE(stamped.backward, nullptr);
    const auto has = [](const std::vector<std::string>& kinds, const char* kind) { return std::find(kinds.begin(), kinds.end(), kind) != kinds.end(); };
    const std::vector<std::string> forwardKinds = stamped.forward->stageKindNames(), backwardKinds = stamped.backward->stageKindNames();
    const bool forwardOnDirectKernels = has(forwardKinds, "DirectConvNd"), backwardOnDirectKernels = has(backwardKinds, "DirectConvNdBackward");
    EXPECT_NE(forwardOnDirectKernels, has(forwardKinds, "Convolution"));
    EXPECT_NE(backwardOnDirectKernels, has(backwardKinds, "ConvolutionBackward"));
    if (contested) {
        // Placing the layer timed both engines, a training layer's forwards and its backwards, and both ran.
        EXPECT_GT(Impl::convNdLayerContestsTimed(), contestsBefore);
        const std::optional<Impl::ConvNdLayerContestResult> contest = Impl::lastConvNdLayerContest();
        ASSERT_TRUE(contest.has_value());
        EXPECT_TRUE(contest->training);
        EXPECT_TRUE(contest->direct_failure.empty()) << contest->direct_failure;
        EXPECT_TRUE(contest->cudnn_failure.empty()) << contest->cudnn_failure;
        EXPECT_TRUE(std::isfinite(contest->direct_forward_us) && std::isfinite(contest->cudnn_forward_us));
        EXPECT_TRUE(std::isfinite(contest->direct_backward_us) && std::isfinite(contest->cudnn_backward_us));
        // The layer's plans are what the contest chose, a direction.
        EXPECT_EQ(forwardOnDirectKernels, contest->forward == Impl::ConvNdLayerEngine::DIRECT);
        EXPECT_EQ(backwardOnDirectKernels, contest->backward == Impl::ConvNdLayerEngine::DIRECT);
    } else {
        EXPECT_EQ(Impl::convNdLayerContestsTimed(), contestsBefore);
        EXPECT_EQ(forwardOnDirectKernels, !mixed);
        EXPECT_TRUE(backwardOnDirectKernels);
    }
    Stream stream = fixture.physicalConvolution->getStreams()[0];
    Stream gradientStream = fixture.physicalConvolution->getGradientUpdateStream().value();
    setParameterTensor(fixture.physicalConvolution->getParameter("weights"), currentWeights, stream);
    setParameterTensor(fixture.physicalConvolution->getParameter("biases"), currentBiases, stream);
    stream.synchronize();

    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, H, W, C}));
    for (uint32_t pass = 0; pass < 2; ++pass) {
        const vector<float> x = irregularValues(batchSize * H * W * C, 3.0 + pass);
        const vector<float> dy = irregularValues(batchSize * OH * OW * K, 7.0 + pass);
        const Grouped2dReference expected = grouped2dReference(x, currentWeights, currentBiases, dy, batchSize, H, W, C, K, groups, R, S, stride, pad);

        writeCpuTensor(featureInHost, x);
        const vector<float> actualForward = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, batchSize);
        expectAllClose(actualForward, expected.y, tolerance, tolerance, "pass " + to_string(pass) + " feature out");

        Impl::Tensor errorInput = fixture.physicalConvolution->getErrorInputs()[0].value();
        Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
        writeCpuTensor(errorInputHost, dy);
        errorInput.copyFromAsync(errorInputHost, stream);
        fixture.physicalConvolution->backward(errorInput, batchSize);

        Impl::Tensor errorOutputHost = copyTensorToCpu(fixture.physicalConvolution->getErrorOutputs()[0].value(), stream);
        Impl::Tensor weightsAfterHost =
            copyTensorToCpu(fixture.physicalConvolution->getParameter("weights")->getStorage().value(), gradientStream);
        Impl::Tensor biasesAfterHost =
            copyTensorToCpu(fixture.physicalConvolution->getParameter("biases")->getStorage().value(), gradientStream);
        stream.synchronize();
        gradientStream.synchronize();

        currentWeights = sgdUpdatedReference(currentWeights, expected.dw, batchSize, learningRate);
        currentBiases = sgdUpdatedReference(currentBiases, expected.db, batchSize, learningRate);
        expectAllClose(readCpuTensor(errorOutputHost), expected.dx, tolerance, tolerance, "pass " + to_string(pass) + " error out");
        expectAllClose(readCpuTensor(weightsAfterHost), currentWeights, tolerance, tolerance, "pass " + to_string(pass) + " weights after");
        expectAllClose(readCpuTensor(biasesAfterHost), currentBiases, tolerance, tolerance, "pass " + to_string(pass) + " biases after");
    }
}

}  // namespace

// 3 x 3 at stride 2: the gradient kernel recomputes the pre-activation, and nothing of the forward is kept.
TEST(Convolution2dApi, DepthwiseTrainsOnTheDirectKernel) { trainsOnTheDirectKernel(9, 10, 3, 2, 1); }

// 9 x 9: the gradient kernel takes ReLU's derivative at the layer's own output, which the backward reads of the forward
// (directConvNdBackwardReadsResult). No pre-activation of these values is within 1e-4 of zero.
TEST(Convolution2dApi, DepthwiseTrainsOnTheDirectKernelAtItsResult) { trainsOnTheDirectKernel(12, 13, 9, 1, 4); }

// Groups of several channels, on the direct kernels by the layers' setting (the rule sends them to cuDNN until the layer
// times both). 2 a group at stride 2: the pre-activation is the gradient kernel's own, and the input's gradient the
// lattice's kernel. No pre-activation of these values is within 1e-4 of zero.
TEST(Convolution2dApi, GroupsOfTwoTrainOnTheDirectKernelBySetting) { trainsOnTheDirectKernel(10, 9, 3, 2, 1, 8, 8, 4); }

// 8 a group: the forward is window kernels of the filter's parts, and the backward reads its result for ReLU's derivative.
TEST(Convolution2dApi, GroupsOfEightTrainOnTheDirectKernelBySetting) { trainsOnTheDirectKernel(9, 10, 3, 1, 1, 16, 16, 2); }

// 2 inputs and 3 outputs a group at stride 2: the lattice's kernel sums a group's three dZ channels.
TEST(Convolution2dApi, GroupsOfTwoInThreeOutTrainOnTheDirectKernelBySetting) { trainsOnTheDirectKernel(9, 10, 3, 2, 1, 8, 12, 4); }

// By the rule: the layer times the direct kernels against cuDNN when it is placed and trains on the faster. Whichever
// wins on these small tensors, both ran in the contest, the layer's plan is the winner's, and it trains to the
// definition's values.
TEST(Convolution2dApi, GroupsOfTwoTrainOnTheFasterEngine) { trainsOnTheDirectKernel(10, 9, 3, 2, 1, 8, 8, 4, /*contested=*/true); }

TEST(Convolution2dApi, GroupsOfEightTrainOnTheFasterEngine) { trainsOnTheDirectKernel(9, 10, 3, 1, 1, 16, 16, 2, /*contested=*/true); }

// cuDNN's forward with the direct kernels' backward, by the layers' setting (what a contested layer runs where that is
// the least): the forward plan is cuDNN's convolution and the bias and ReLU after it, the backward the kernels' one
// stage, and the layer trains to the definition's values. 2 a group at stride 2: the backward recomputes the
// pre-activation and reads nothing of the forward.
TEST(Convolution2dApi, GroupsOfTwoTrainOnCudnnsForwardAndTheDirectBackward) {
    trainsOnTheDirectKernel(10, 9, 3, 2, 1, 8, 8, 4, /*contested=*/false, /*mixed=*/true);
}

// 8 a group: the backward takes ReLU's derivative at the layer's output, which here cuDNN wrote.
TEST(Convolution2dApi, GroupsOfEightTrainOnCudnnsForwardAndTheDirectBackwardAtItsResult) {
    trainsOnTheDirectKernel(9, 10, 3, 1, 1, 16, 16, 2, /*contested=*/false, /*mixed=*/true);
}

// fp8BlockScaling is the layer's, in its record and through a save and load; unset it is null.
TEST(Convolution2dApi, Fp8BlockScalingIsTheLayersAndSerializes) {
    const auto layer = [](Api::Network& network, std::optional<Impl::Expression::Fp8MatmulRecipe> recipe, bool batchNormalization) {
        Api::NetworkInput input =
            Api::NetworkInput::Builder().network(network).name("input").dimensions({7, 7, 32}).dataType(DataType::BF16).build();
        Api::Convolution2d::Builder builder;
        builder.network(network).featureInput(input.getFeatureOutput().value()).numOutputChannels(64).filterHeight(3).filterWidth(3).samePadding();
        if (recipe.has_value()) builder.fp8BlockScaling(recipe.value());
        if (batchNormalization) builder.batchNormalization();
        Api::Convolution2d conv = builder.build();
        Api::NetworkOutput::Builder().network(network).name("output").inputTensor(conv.getFeatureOutput().value()).dataType(DataType::BF16).build();
        return conv;
    };
    Api::Network plain("conv2dFp8Unset");
    EXPECT_FALSE(layer(plain, std::nullopt, false).getFp8BlockScaling().has_value());
    EXPECT_TRUE(findOnlyLayerOfType<Api::Convolution2d>(plain)->architectureJson().at("fp8_block_scaling").is_null());

    const Impl::Expression::Fp8MatmulRecipe recipe{.forward = true, .lhs_gradient = false, .rhs_gradient = true};
    for (const bool batchNormalization : {false, true}) {
        SCOPED_TRACE(batchNormalization);
        Api::Network network(batchNormalization ? "conv2dFp8Normalized" : "conv2dFp8");
        (void)layer(network, recipe, batchNormalization);
        // Of a compound layer the convolution in the network has it.
        const auto inNetwork = findOnlyLayerOfType<Api::Convolution2d>(network);
        ASSERT_NE(inNetwork, nullptr);
        ASSERT_TRUE(inNetwork->getFp8BlockScaling().has_value());
        const json record = inNetwork->architectureJson().at("fp8_block_scaling");
        EXPECT_EQ(record, (json{{"forward", true}, {"input_gradient", false}, {"weights_gradient", true}}));
        const string networkName = network.getNetworkName();
        const filesystem::path archiveDir = makeUniqueTestArchiveDir(networkName);
        try {
            network.save(archiveDir.string(), true);
            Api::Network loaded(networkName);
            loaded.load(archiveDir.string());
            const auto loadedConv = findOnlyLayerOfType<Api::Convolution2d>(loaded);
            ASSERT_NE(loadedConv, nullptr);
            EXPECT_EQ(loadedConv->architectureJson().at("fp8_block_scaling"), record);
        } catch (...) {
            filesystem::remove_all(archiveDir);
            throw;
        }
        filesystem::remove_all(archiveDir);
    }
}

// A layer with a bias and ReLU whose passes run on FP8, all three at stride 1 and the forward and the weight gradient at
// a stride of 2 (a zero all around, as ResNet's; its input gradient is cuDNN's): its output, its error output and its
// updated weights are the definition's. The operands hold eighths, which FP8's blocks hold exactly.
void trainsOnFp8(uint32_t stride, uint32_t C = 64, uint32_t K = 32) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0 || !Impl::deviceRunsFp8BlockScales(0))
        GTEST_SKIP() << "FP8 block scales need compute capability 10.";
    const Impl::ScopedFp8ConvolutionEnginesForTests engines(Impl::Fp8ConvolutionEngines::FP8);
    constexpr uint32_t batchSize = 3, H = 6, W = 5, R = 3;
    constexpr float learningRate = 0.1f;
    const DataType dataType = DataType::FP32;
    const auto eighths = [](uint64_t count, uint64_t seed) {
        vector<float> values(count);
        std::mt19937 gen(static_cast<uint32_t>(seed));
        std::uniform_int_distribution<int> eighth(-7, 7);
        for (float& value : values) value = static_cast<float>(eighth(gen)) / 8.0f;
        return values;
    };
    const vector<float> weights = eighths(K * R * R * C, 1), biases = irregularValues(K, 2.0);

    Api::Network network(std::string(stride == 1 ? "conv2dFp8Trains" : "conv2dFp8TrainsStrided") + std::to_string(C) + "to" + std::to_string(K));
    Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions({H, W, C}).dataType(dataType).build();
    Api::GradientRivet inputRivet = Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
    const auto sgd = [&]() { return Api::Sgd::Builder().initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build(); };
    shared_ptr<Api::Sgd> weightsSgd = sgd(), biasesSgd = sgd();
    Api::Convolution2d::Builder builder;
    builder.network(network)
        .featureInput(inputRivet.getFeatureOutput().value())
        .numOutputChannels(K)
        .filterHeight(R)
        .filterWidth(R)
        .verticalStride(stride)
        .horizontalStride(stride)
        .hasBias(true)
        .weightsOptimizer(weightsSgd)
        .biasesOptimizer(biasesSgd)
        .activation(Api::Relu::Builder().build())
        .fp8BlockScaling({});
    if (stride == 1)
        builder.samePadding();
    else
        builder.padding(R / 2, R / 2, R / 2, R / 2);
    Api::Convolution2d conv = builder.build();
    const uint32_t OH = (H + 2 * (R / 2) - R) / stride + 1, OW = (W + 2 * (R / 2) - R) / stride + 1;
    Api::GradientRivet outputRivet = Api::GradientRivet::Builder().network(network).tensor(conv.getFeatureOutput().value()).build();
    Api::NetworkOutput output =
        Api::NetworkOutput::Builder().network(network).name("output").inputTensor(outputRivet.getFeatureOutput().value()).dataType(dataType).build();
    PlacedConvolution2dFixture fixture = placeSingleConvolution2dNetwork(network, input, output, conv, batchSize, false);
    const Impl::CustomLayer::StampedPlansForDiagnostics stamped = fixture.physicalConvolution->stampedPlansForDiagnostics();
    ASSERT_NE(stamped.forward, nullptr);
    ASSERT_NE(stamped.backward, nullptr);
    const auto countOf = [](const std::vector<std::string>& kinds, const char* kind) { return std::count(kinds.begin(), kinds.end(), kind); };
    EXPECT_EQ(countOf(stamped.forward->stageKindNames(), "Fp8Convolution"), 1);
    // Its two gradients: in one stage where they are stamped one after the other. At a stride the weight gradient alone.
    EXPECT_GE(countOf(stamped.backward->stageKindNames(), "Fp8Convolution"), 1);
    EXPECT_EQ(countOf(stamped.backward->stageKindNames(), "ConvolutionBackward"), stride == 1 ? 0 : 1);

    Stream stream = fixture.physicalConvolution->getStreams()[0];
    ASSERT_TRUE(fixture.physicalConvolution->getGradientUpdateStream().has_value());
    Stream gradientStream = fixture.physicalConvolution->getGradientUpdateStream().value();
    setParameterTensor(fixture.physicalConvolution->getParameter("weights"), weights, stream);
    setParameterTensor(fixture.physicalConvolution->getParameter("biases"), biases, stream);
    stream.synchronize();

    const vector<float> x = eighths(batchSize * H * W * C, 3), dy = eighths(batchSize * OH * OW * K, 4);
    const Grouped2dReference expected = grouped2dReference(x, weights, biases, dy, batchSize, H, W, C, K, 1, R, R, stride, R / 2);
    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, H, W, C}));
    writeCpuTensor(featureInHost, x);
    const vector<float> actualForward = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, batchSize);
    expectAllClose(actualForward, expected.y, 5e-3f, 1e-3f, "feature out");

    Impl::Tensor errorInput = fixture.physicalConvolution->getErrorInputs()[0].value();
    Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
    writeCpuTensor(errorInputHost, dy);
    errorInput.copyFromAsync(errorInputHost, stream);
    fixture.physicalConvolution->backward(errorInput, batchSize);
    Impl::Tensor errorOutputHost = copyTensorToCpu(fixture.physicalConvolution->getErrorOutputs()[0].value(), stream);
    Impl::Tensor weightsAfterHost = copyTensorToCpu(fixture.physicalConvolution->getParameter("weights")->getStorage().value(), gradientStream);
    Impl::Tensor biasesAfterHost = copyTensorToCpu(fixture.physicalConvolution->getParameter("biases")->getStorage().value(), gradientStream);
    stream.synchronize();
    gradientStream.synchronize();
    expectAllClose(readCpuTensor(errorOutputHost), expected.dx, 5e-3f, 1e-3f, "error out");
    expectAllClose(readCpuTensor(weightsAfterHost), sgdUpdatedReference(weights, expected.dw, batchSize, learningRate), 1e-3f, 1e-3f, "weights after");
    expectAllClose(readCpuTensor(biasesAfterHost), sgdUpdatedReference(biases, expected.db, batchSize, learningRate), 1e-3f, 1e-3f, "biases after");
}

TEST(Convolution2dApi, TrainsOnFp8) { trainsOnFp8(1); }
TEST(Convolution2dApi, TrainsOnFp8AtAStride) { trainsOnFp8(2); }
// Channels in sixteens: 48 in, 80 out.
TEST(Convolution2dApi, TrainsOnFp8WithChannelsInSixteens) { trainsOnFp8(1, 48, 80); }
TEST(Convolution2dApi, TrainsOnFp8AtAStrideWithChannelsInSixteens) { trainsOnFp8(2, 80, 48); }

// An inference-only layer on FP8 quantizes its filter once, and again when the weights change; what it computes is the
// definition's before and after.
TEST(Convolution2dApi, AnInferenceOnlyLayerQuantizesItsFilterOnce) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0 || !Impl::deviceRunsFp8BlockScales(0))
        GTEST_SKIP() << "FP8 block scales need compute capability 10.";
    const Impl::ScopedFp8ConvolutionEnginesForTests engines(Impl::Fp8ConvolutionEngines::FP8);
    constexpr uint32_t batchSize = 2, H = 5, W = 6, R = 3, C = 32, K = 64;
    const DataType dataType = DataType::FP32;
    const auto eighths = [](uint64_t count, uint32_t seed) {
        vector<float> values(count);
        std::mt19937 gen(seed);
        std::uniform_int_distribution<int> eighth(-7, 7);
        for (float& value : values) value = static_cast<float>(eighth(gen)) / 8.0f;
        return values;
    };
    Api::Network network("conv2dFp8Infers");
    Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions({H, W, C}).dataType(dataType).build();
    Api::Convolution2d conv = Api::Convolution2d::Builder()
                                  .network(network)
                                  .featureInput(input.getFeatureOutput().value())
                                  .numOutputChannels(K)
                                  .filterHeight(R)
                                  .filterWidth(R)
                                  .samePadding()
                                  .hasBias(true)
                                  .activation(Api::Relu::Builder().build())
                                  .fp8BlockScaling({})
                                  .build();
    Api::NetworkOutput output =
        Api::NetworkOutput::Builder().network(network).name("output").inputTensor(conv.getFeatureOutput().value()).dataType(dataType).build();
    PlacedConvolution2dFixture fixture = placeSingleConvolution2dNetwork(network, input, output, conv, batchSize, true);
    const vector<const Impl::StampedFp8Convolution*> stages =
        fixture.physicalConvolution->stampedPlansForDiagnostics(/*evaluation=*/true).forward->fp8Convolutions();
    ASSERT_EQ(stages.size(), 1u);
    EXPECT_TRUE(stages.front()->keepsFilter());

    Stream stream = fixture.physicalConvolution->getStreams()[0];
    const vector<float> biases = irregularValues(K, 2.0), dy(batchSize * H * W * K, 0.0f);
    setParameterTensor(fixture.physicalConvolution->getParameter("biases"), biases, stream);
    const uint64_t before = fixture.physicalConvolution->fp8WeightQuantizationsForDiagnostics();
    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, H, W, C}));
    for (uint32_t round = 0; round < 2; ++round) {
        const vector<float> weights = eighths(K * R * R * C, 10 + round);
        setParameterTensor(fixture.physicalConvolution->getParameter("weights"), weights, stream);
        stream.synchronize();
        fixture.physicalConvolution->getParameter("weights")->noteValuesChanged();
        for (uint32_t batch = 0; batch < 2; ++batch) {
            const vector<float> x = eighths(batchSize * H * W * C, 20 + 2 * round + batch);
            writeCpuTensor(featureInHost, x);
            const vector<float> actual = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, batchSize);
            expectAllClose(actual, grouped2dReference(x, weights, biases, dy, batchSize, H, W, C, K, 1, R, R, 1, 1).y, 5e-3f, 1e-3f,
                           "round " + to_string(round) + " batch " + to_string(batch));
        }
        EXPECT_EQ(fixture.physicalConvolution->fp8WeightQuantizationsForDiagnostics(), before + round + 1);
    }
}

namespace {

// input -> Convolution2d (no activation) -> BatchNormalization (with ReLU or none) -> "output", in the input's type
// throughout (an output of another type would put a TypeConverter between the pair and the output).
struct NormalizedConvolutionShape {
    DataType dataType = DataType::FP32;
    uint32_t H = 6, W = 5, C = 8, K = 16, R = 3, groups = 1, stride = 1;
    bool bias = false;  // the convolution's own
    bool relu = true;   // the normalization's activation
    // ReLU as a layer of its own behind the normalization (which then has no activation): an expression layer reads
    // what the folded convolution wrote, and the network's kernel fusion may join the two layers' kernels.
    bool reluLayer = false;
    bool fp8 = false;   // the convolution's forward on block-scaled FP8
    // Values that FP8's blocks hold exactly, before the fold and after: eighths, and scales that are powers of two.
    bool dyadic = false;
    double epsilon = 1.0e-3;
};

struct NormalizedConvolutionNetwork {
    shared_ptr<Api::Network> network;
    uint64_t inputId = 0, convolutionId = 0, normalizationId = 0, outputId = 0;
};

NormalizedConvolutionNetwork buildNormalizedConvolution(const NormalizedConvolutionShape& shape, const string& name) {
    NormalizedConvolutionNetwork built;
    built.network = make_shared<Api::Network>(name);
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(*built.network).name("input").dimensions({shape.H, shape.W, shape.C}).dataType(shape.dataType).build();
    Api::Convolution2d::Builder builder;
    builder.network(*built.network)
        .featureInput(input.getFeatureOutput().value())
        .numOutputChannels(shape.K)
        .filterHeight(shape.R)
        .filterWidth(shape.R)
        .groups(shape.groups)
        .verticalStride(shape.stride)
        .horizontalStride(shape.stride)
        .padding(shape.R / 2, shape.R / 2, shape.R / 2, shape.R / 2)
        .hasBias(shape.bias)
        .noActivation();
    if (shape.fp8) builder.fp8BlockScaling({});
    Api::Convolution2d conv = builder.build();
    Api::BatchNormalization::Builder normalizationBuilder;
    normalizationBuilder.network(*built.network).featureInput(conv.getFeatureOutput().value()).epsilon(shape.epsilon);
    if (shape.relu && !shape.reluLayer) normalizationBuilder.activation(Api::Relu::Builder().build());
    Api::BatchNormalization normalization = normalizationBuilder.build();
    Api::Tensor result = normalization.getFeatureOutput().value();
    if (shape.reluLayer) result = Api::Relu::Builder().network(*built.network).featureInput(result).build()->getFeatureOutput().value();
    Api::NetworkOutput output =
        Api::NetworkOutput::Builder().network(*built.network).name("output").inputTensor(result).dataType(shape.dataType).build();
    built.inputId = input.getId();
    built.convolutionId = conv.getId();
    built.normalizationId = normalization.getId();
    built.outputId = output.getId();
    return built;
}

struct PlacedNormalizedConvolution {
    shared_ptr<Api::PlacedNetwork> placedNetwork;
    shared_ptr<Impl::NetworkInput> input;
    shared_ptr<Impl::NetworkOutput> output;
    shared_ptr<Impl::CustomLayer> convolution;
    shared_ptr<Impl::BatchNormalization> normalization;
};

// Placed for inference: folded, as a placement is, or with THOR_BATCHNORM_FOLD=0, the two layers as they are built.
PlacedNormalizedConvolution placeNormalizedConvolution(const NormalizedConvolutionNetwork& built, uint32_t batchSize, bool fold) {
    PlacedNormalizedConvolution placed;
    if (!fold) setenv("THOR_BATCHNORM_FOLD", "0", 1);
    try {
        placed.placedNetwork = built.network->place(batchSize, /*inferenceOnly=*/true);
    } catch (...) {
        unsetenv("THOR_BATCHNORM_FOLD");
        throw;
    }
    unsetenv("THOR_BATCHNORM_FOLD");
    EXPECT_NE(placed.placedNetwork, nullptr);
    Impl::StampedNetwork& stamped = placed.placedNetwork->getStampedNetwork(0);
    placed.input = dynamic_pointer_cast<Impl::NetworkInput>(stamped.getPhysicalLayerFromApiLayer(built.inputId));
    placed.output = dynamic_pointer_cast<Impl::NetworkOutput>(stamped.getPhysicalLayerFromApiLayer(built.outputId));
    placed.convolution = dynamic_pointer_cast<Impl::CustomLayer>(stamped.getPhysicalLayerFromApiLayer(built.convolutionId));
    placed.normalization = dynamic_pointer_cast<Impl::BatchNormalization>(stamped.getPhysicalLayerFromApiLayer(built.normalizationId));
    EXPECT_NE(placed.input, nullptr);
    EXPECT_NE(placed.output, nullptr);
    EXPECT_NE(placed.convolution, nullptr);
    EXPECT_NE(placed.normalization, nullptr);
    return placed;
}

// `values` as a tensor of `dataType` holds them.
vector<float> heldAs(DataType dataType, vector<float> values) {
    for (float& value : values) {
        if (dataType == DataType::BF16) value = __bfloat162float(__float2bfloat16(value));
        if (dataType == DataType::FP16) value = __half2float(__float2half(value));
    }
    return values;
}

// The six parameters of the pair (the bias empty where the convolution has none).
struct NormalizedConvolutionValues {
    vector<float> weights, biases, scale, shift, mean, variance;
};

NormalizedConvolutionValues normalizedConvolutionValues(const NormalizedConvolutionShape& shape, uint32_t round) {
    const uint64_t filter = static_cast<uint64_t>(shape.K) * shape.R * shape.R * (shape.C / shape.groups);
    NormalizedConvolutionValues values;
    values.scale.resize(shape.K);
    values.variance.resize(shape.K);
    if (shape.dyadic) {
        std::mt19937 gen(100 + round);
        std::uniform_int_distribution<int> eighth(-7, 7), power(0, 2);
        const auto eighths = [&](uint64_t count) {
            vector<float> made(count);
            for (float& value : made) value = static_cast<float>(eighth(gen)) / 8.0f;
            return made;
        };
        values.weights = eighths(filter);
        if (shape.bias) values.biases = eighths(shape.K);
        values.shift = eighths(shape.K);
        values.mean = eighths(shape.K);
        // sqrt(variance + epsilon) is 1/2, 1 or 2 exactly, and the scale 1/2, 1 or 2 of either sign: s is a power of two.
        for (uint32_t k = 0; k < shape.K; ++k) {
            const float root = std::ldexp(1.0f, power(gen) - 1);
            values.variance[k] = root * root - static_cast<float>(shape.epsilon);
            values.scale[k] = (k % 3 == 1 ? -1.0f : 1.0f) * std::ldexp(1.0f, power(gen) - 1);
        }
        return values;
    }
    values.weights = heldAs(shape.dataType, irregularValues(filter, 1.0 + round));
    if (shape.bias) values.biases = heldAs(shape.dataType, irregularValues(shape.K, 2.0 + round));
    values.shift = irregularValues(shape.K, 3.0 + round);
    values.mean = irregularValues(shape.K, 4.0 + round);
    const vector<float> wobble = irregularValues(shape.K, 5.0 + round), spread = irregularValues(shape.K, 6.0 + round);
    for (uint32_t k = 0; k < shape.K; ++k) {
        // Scales of both signs, 0.5 to 1.5 in size; variances 0.5 to 1.5.
        values.scale[k] = (k % 5 == 2 ? -1.0f : 1.0f) * (1.0f + wobble[k]);
        values.variance[k] = 1.0f + spread[k];
    }
    return values;
}

void setNormalizedConvolutionValues(const PlacedNormalizedConvolution& placed, const NormalizedConvolutionValues& values) {
    Stream stream = placed.convolution->getStreams()[0];
    const auto set = [&](const shared_ptr<Impl::PhysicalParameter>& parameter, const vector<float>& of) {
        setParameterTensor(parameter, of, stream);
        stream.synchronize();
        parameter->noteValuesChanged();
    };
    set(placed.convolution->getParameter("weights"), values.weights);
    if (!values.biases.empty()) set(placed.convolution->getParameter("biases"), values.biases);
    set(placed.normalization->getParameter("weights"), values.scale);
    set(placed.normalization->getParameter("biases"), values.shift);
    set(placed.normalization->getParameter("running_mean"), values.mean);
    set(placed.normalization->getParameter("running_variance"), values.variance);
}

// The definition, in double: the convolution's sums and its bias, each channel normalized by its running statistics,
// then ReLU where the normalization has it. Nothing of it is the fold's arithmetic.
vector<float> normalizedConvolutionReference(const NormalizedConvolutionShape& shape,
                                             const NormalizedConvolutionValues& values,
                                             const vector<float>& x,
                                             uint64_t N) {
    const uint64_t H = shape.H, W = shape.W, C = shape.C, K = shape.K, R = shape.R, stride = shape.stride, pad = shape.R / 2;
    const uint64_t OH = (H + 2 * pad - R) / stride + 1, OW = (W + 2 * pad - R) / stride + 1;
    const uint64_t groupInputs = C / shape.groups, groupOutputs = K / shape.groups;
    vector<float> y(N * OH * OW * K);
    for (uint64_t n = 0; n < N; ++n)
        for (uint64_t oh = 0; oh < OH; ++oh)
            for (uint64_t ow = 0; ow < OW; ++ow)
                for (uint64_t k = 0; k < K; ++k) {
                    const uint64_t firstInput = (k / groupOutputs) * groupInputs;
                    double z = values.biases.empty() ? 0.0 : static_cast<double>(values.biases[k]);
                    for (uint64_t r = 0; r < R; ++r)
                        for (uint64_t s = 0; s < R; ++s) {
                            const int64_t ih = static_cast<int64_t>(oh * stride + r) - static_cast<int64_t>(pad);
                            const int64_t iw = static_cast<int64_t>(ow * stride + s) - static_cast<int64_t>(pad);
                            if (ih < 0 || iw < 0 || ih >= static_cast<int64_t>(H) || iw >= static_cast<int64_t>(W)) continue;
                            for (uint64_t i = 0; i < groupInputs; ++i)
                                z += static_cast<double>(x[((n * H + ih) * W + iw) * C + firstInput + i]) *
                                     values.weights[((k * R + r) * R + s) * groupInputs + i];
                        }
                    const double normalized =
                        values.scale[k] * (z - values.mean[k]) / std::sqrt(static_cast<double>(values.variance[k]) + shape.epsilon) +
                        values.shift[k];
                    y[((n * OH + oh) * OW + ow) * K + k] =
                        static_cast<float>(shape.relu || shape.reluLayer ? std::max(normalized, 0.0) : normalized);
                }
    return y;
}

// The pair placed for inference computes the definition, folded and not: before any parameter changes and after each
// change of them. Folded, the normalization's layer hands its input on, the convolution reads the fold's tensors (written
// once a change, not a batch), and the six parameters are what was written to them. Returns the folded placement.
PlacedNormalizedConvolution foldedPairComputesTheDefinition(const NormalizedConvolutionShape& shape, const string& name, float atol, float rtol) {
    constexpr uint32_t batchSize = 2;
    const NormalizedConvolutionNetwork built = buildNormalizedConvolution(shape, name);
    PlacedNormalizedConvolution folded = placeNormalizedConvolution(built, batchSize, true);
    PlacedNormalizedConvolution apart = placeNormalizedConvolution(built, batchSize, false);
    for (const PlacedNormalizedConvolution* placed : {&folded, &apart}) {
        if (placed->input == nullptr || placed->output == nullptr || placed->convolution == nullptr || placed->normalization == nullptr) {
            ADD_FAILURE() << "the network's layers were not all found in the placement";
            return PlacedNormalizedConvolution{};
        }
    }

    // Folded: the convolution reads derived tensors, and the normalization's output is its input's tensor.
    EXPECT_NE(folded.convolution->getDerivedInputs(), nullptr);
    EXPECT_TRUE(folded.normalization->isFolded());
    EXPECT_FALSE(folded.normalization->getKernelPlan().has_value());
    EXPECT_EQ(folded.normalization->getFeatureInputs()[0]->getTensorId(), folded.normalization->getFeatureOutputs()[0]->getTensorId());
    EXPECT_EQ(folded.convolution->derivedInputRefreshesForDiagnostics(), 0u) << "nothing runs before the first batch";
    // Apart: neither.
    EXPECT_EQ(apart.convolution->getDerivedInputs(), nullptr);
    EXPECT_FALSE(apart.normalization->isFolded());
    EXPECT_TRUE(apart.normalization->getKernelPlan().has_value());
    EXPECT_NE(apart.normalization->getFeatureInputs()[0]->getTensorId(), apart.normalization->getFeatureOutputs()[0]->getTensorId());

    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(shape.dataType, {batchSize, shape.H, shape.W, shape.C}));
    vector<float> previous;
    for (uint32_t round = 0; round < 2; ++round) {
        const NormalizedConvolutionValues values = normalizedConvolutionValues(shape, round);
        setNormalizedConvolutionValues(folded, values);
        setNormalizedConvolutionValues(apart, values);
        for (uint32_t batch = 0; batch < 2; ++batch) {
            const string what = "round " + to_string(round) + " batch " + to_string(batch);
            vector<float> x = irregularValues(static_cast<uint64_t>(batchSize) * shape.H * shape.W * shape.C, 7.0 + 2 * round + batch);
            if (shape.dyadic)
                for (float& value : x) value = std::round(value * 14.0f) / 8.0f;
            x = heldAs(shape.dataType, x);
            writeCpuTensor(featureInHost, x);
            const vector<float> expected = normalizedConvolutionReference(shape, values, x, batchSize);
            expectAllClose(runForward(*folded.input, *folded.output, featureInHost, batchSize), expected, atol, rtol, "folded, " + what);
            expectAllClose(runForward(*apart.input, *apart.output, featureInHost, batchSize), expected, atol, rtol, "apart, " + what);
            if (batch == 0 && round == 0) previous = expected;
            if (batch == 0 && round == 1) {
                // The second round's parameters give other values: the fold ran again, or the check above would not hold.
                double moved = 0.0;
                const vector<float> before = normalizedConvolutionReference(shape, normalizedConvolutionValues(shape, 0), x, batchSize);
                for (size_t i = 0; i < expected.size(); ++i) moved = std::max(moved, static_cast<double>(std::fabs(expected[i] - before[i])));
                EXPECT_GT(moved, 10.0 * atol);
            }
        }
        EXPECT_EQ(folded.convolution->derivedInputRefreshesForDiagnostics(), round + 1) << "once a change of the parameters";
        EXPECT_EQ(apart.convolution->derivedInputRefreshesForDiagnostics(), 0u);

        // The parameters are what was written to them: the fold's tensors are its own.
        Stream stream = folded.convolution->getStreams()[0];
        EXPECT_EQ(readCpuTensor(copyTensorToCpu(folded.convolution->getParameter("weights")->getStorage().value(), stream)), values.weights);
        EXPECT_EQ(readCpuTensor(copyTensorToCpu(folded.normalization->getParameter("weights")->getStorage().value(), stream)), values.scale);
        EXPECT_EQ(readCpuTensor(copyTensorToCpu(folded.normalization->getParameter("running_variance")->getStorage().value(), stream)),
                  values.variance);
        EXPECT_EQ(folded.convolution->hasParameter("biases"), shape.bias) << "the folded bias is no parameter of the layer";
    }
    EXPECT_FALSE(previous.empty());
    return folded;
}

}  // namespace

// A dense convolution with a normalization and its ReLU behind it, FP32: whichever engine the layer is placed on.
TEST(Convolution2dApi, AnInferencePlacementFoldsTheBatchNormalizationIntoTheConvolution) {
    (void)foldedPairComputesTheDefinition({}, "conv2dFoldsBatchNorm", 5e-4f, 5e-4f);
}

// A convolution with a bias of its own, at a stride, and a normalization without an activation: b' = s (b - mean) + shift.
TEST(Convolution2dApi, TheFoldTakesTheConvolutionsBiasAndNoActivation) {
    NormalizedConvolutionShape shape;
    shape.stride = 2;
    shape.bias = true;
    shape.relu = false;
    shape.H = 7;
    (void)foldedPairComputesTheDefinition(shape, "conv2dFoldsBatchNormWithABias", 5e-4f, 5e-4f);
}

// A depthwise convolution runs on Thor's direct kernels, which take the folded bias and the normalization's ReLU into
// the convolution's launch: folded, the pair is one stage.
TEST(Convolution2dApi, AFoldedDepthwiseConvolutionIsOneKernel) {
    NormalizedConvolutionShape shape;
    shape.H = 10;
    shape.W = 9;
    shape.C = 8;
    shape.K = 8;
    shape.groups = 8;
    const PlacedNormalizedConvolution folded = foldedPairComputesTheDefinition(shape, "conv2dFoldsBatchNormDepthwise", 5e-4f, 5e-4f);
    ASSERT_NE(folded.convolution, nullptr);
    const Impl::CustomLayer::StampedPlansForDiagnostics stamped = folded.convolution->stampedPlansForDiagnostics(/*evaluation=*/true);
    ASSERT_NE(stamped.forward, nullptr);
    EXPECT_EQ(stamped.forward->stageKindNames(), (vector<string>{"DirectConvNd"}));
}

// A layer behind the folded normalization reads the tensor the convolution wrote (the normalization only hands it on):
// ReLU as a layer of its own, behind a dense convolution and behind a depthwise one. With the network's kernel fusion
// the two layers' kernels may run as one; the values are the definition's either way.
TEST(Convolution2dApi, TheLayerBehindAFoldedNormalizationReadsWhatTheConvolutionWrote) {
    NormalizedConvolutionShape shape;
    shape.relu = false;
    shape.reluLayer = true;
    (void)foldedPairComputesTheDefinition(shape, "conv2dFoldsBatchNormThenRelu", 5e-4f, 5e-4f);
    shape.H = 10;
    shape.W = 9;
    shape.C = 8;
    shape.K = 8;
    shape.groups = 8;
    (void)foldedPairComputesTheDefinition(shape, "conv2dFoldsBatchNormDepthwiseThenRelu", 5e-4f, 5e-4f);
}

// BF16: the folded filter is rounded to BF16 once, from the FP32 fold.
TEST(Convolution2dApi, TheFoldRoundsABf16FilterOnce) {
    NormalizedConvolutionShape shape;
    shape.dataType = DataType::BF16;
    (void)foldedPairComputesTheDefinition(shape, "conv2dFoldsBatchNormBf16", 5e-2f, 2e-2f);
}

// On FP8 the convolution quantizes the folded filter, and keeps it: once a change of the six parameters, as an unfolded
// layer keeps its own filter. The values are ones FP8's blocks hold exactly, before the fold and after.
TEST(Convolution2dApi, AnFp8ConvolutionQuantizesTheFoldedFilterOnce) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0 || !Impl::deviceRunsFp8BlockScales(0))
        GTEST_SKIP() << "FP8 block scales need compute capability 10.";
    const Impl::ScopedFp8ConvolutionEnginesForTests engines(Impl::Fp8ConvolutionEngines::FP8);
    NormalizedConvolutionShape shape;
    shape.C = 32;
    shape.K = 64;
    shape.fp8 = true;
    shape.dyadic = true;
    shape.epsilon = 1.0 / 1024.0;
    const PlacedNormalizedConvolution folded = foldedPairComputesTheDefinition(shape, "conv2dFoldsBatchNormFp8", 5e-3f, 1e-3f);
    ASSERT_NE(folded.convolution, nullptr);
    const vector<const Impl::StampedFp8Convolution*> stages =
        folded.convolution->stampedPlansForDiagnostics(/*evaluation=*/true).forward->fp8Convolutions();
    ASSERT_EQ(stages.size(), 1u);
    EXPECT_TRUE(stages.front()->keepsFilter());
    // Two rounds of parameters, four batches.
    EXPECT_EQ(folded.convolution->fp8WeightQuantizationsForDiagnostics(), 2u);
}

// What a placement does not fold: a convolution with an activation of its own (it would run before the normalization), a
// convolution whose output something else reads too, and anything but a normalization behind a convolution.
TEST(Convolution2dApi, WhatDoesNotFoldIsPlacedAsBuilt) {
    constexpr uint32_t batchSize = 2;
    const auto placedPair = [&](Api::Network& network, const Api::Convolution2d& conv, const Api::BatchNormalization& normalization) {
        shared_ptr<Api::PlacedNetwork> placed = network.place(batchSize, /*inferenceOnly=*/true);
        Impl::StampedNetwork& stamped = placed->getStampedNetwork(0);
        const auto convolution = dynamic_pointer_cast<Impl::CustomLayer>(stamped.getPhysicalLayerFromApiLayer(conv.getId()));
        const auto physicalNormalization = dynamic_pointer_cast<Impl::BatchNormalization>(stamped.getPhysicalLayerFromApiLayer(normalization.getId()));
        EXPECT_NE(convolution, nullptr);
        EXPECT_NE(physicalNormalization, nullptr);
        return convolution != nullptr && physicalNormalization != nullptr &&
               (convolution->getDerivedInputs() != nullptr || physicalNormalization->isFolded());
    };
    const auto convolution = [](Api::Network& network, const Api::Tensor& from, bool activation) {
        Api::Convolution2d::Builder builder;
        builder.network(network).featureInput(from).numOutputChannels(16).filterHeight(3).filterWidth(3).samePadding();
        if (activation)
            builder.activation(Api::Relu::Builder().build());
        else
            builder.noActivation();
        return builder.build();
    };
    const auto findLayer = [](Api::Network& network, uint64_t id) {
        for (uint32_t i = 0; i < network.getNumLayers(); ++i)
            if (network.getLayer(i)->getId() == id) return network.getLayer(i);
        return shared_ptr<Api::Layer>();
    };

    {
        SCOPED_TRACE("the convolution has an activation of its own");
        Api::Network network("conv2dDoesNotFoldItsOwnActivation");
        Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions({6, 5, 8}).dataType(DataType::FP32).build();
        Api::Convolution2d conv = convolution(network, input.getFeatureOutput().value(), true);
        Api::BatchNormalization normalization =
            Api::BatchNormalization::Builder().network(network).featureInput(conv.getFeatureOutput().value()).build();
        Api::NetworkOutput::Builder().network(network).name("output").inputTensor(normalization.getFeatureOutput().value()).dataType(DataType::FP32).build();
        EXPECT_FALSE(findLayer(network, conv.getId())->foldsNextLayerAtInference(*findLayer(network, normalization.getId())));
        EXPECT_FALSE(placedPair(network, conv, normalization));
    }
    {
        SCOPED_TRACE("a network output reads the convolution's output too");
        Api::Network network("conv2dDoesNotFoldWithTwoReaders");
        Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions({6, 5, 8}).dataType(DataType::FP32).build();
        Api::Convolution2d conv = convolution(network, input.getFeatureOutput().value(), false);
        Api::BatchNormalization normalization =
            Api::BatchNormalization::Builder().network(network).featureInput(conv.getFeatureOutput().value()).build();
        Api::NetworkOutput::Builder().network(network).name("output").inputTensor(normalization.getFeatureOutput().value()).dataType(DataType::FP32).build();
        Api::NetworkOutput::Builder().network(network).name("sums").inputTensor(conv.getFeatureOutput().value()).dataType(DataType::FP32).build();
        // The two layers would fold: it is the second reader that keeps them apart.
        EXPECT_TRUE(findLayer(network, conv.getId())->foldsNextLayerAtInference(*findLayer(network, normalization.getId())));
        EXPECT_FALSE(placedPair(network, conv, normalization));
    }
    {
        SCOPED_TRACE("the normalization is in front of the convolution");
        Api::Network network("conv2dDoesNotFoldANormalizationInFront");
        Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions({6, 5, 8}).dataType(DataType::FP32).build();
        Api::BatchNormalization normalization =
            Api::BatchNormalization::Builder().network(network).featureInput(input.getFeatureOutput().value()).build();
        Api::Convolution2d conv = convolution(network, normalization.getFeatureOutput().value(), false);
        Api::NetworkOutput::Builder().network(network).name("output").inputTensor(conv.getFeatureOutput().value()).dataType(DataType::FP32).build();
        EXPECT_FALSE(findLayer(network, normalization.getId())->foldsNextLayerAtInference(*findLayer(network, conv.getId())));
        EXPECT_FALSE(findLayer(network, conv.getId())->foldsNextLayerAtInference(*findLayer(network, normalization.getId())));
        EXPECT_FALSE(placedPair(network, conv, normalization));
    }
    {
        SCOPED_TRACE("batchNormalization() builds a pair that folds");
        Api::Network network("conv2dFoldsItsOwnBatchNormalization");
        Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions({6, 5, 8}).dataType(DataType::FP32).build();
        Api::Convolution2d conv = Api::Convolution2d::Builder()
                                      .network(network)
                                      .featureInput(input.getFeatureOutput().value())
                                      .numOutputChannels(16)
                                      .filterHeight(3)
                                      .filterWidth(3)
                                      .samePadding()
                                      .activation(Api::Relu::Builder().build())
                                      .batchNormalization()
                                      .build();
        Api::NetworkOutput::Builder().network(network).name("output").inputTensor(conv.getFeatureOutput().value()).dataType(DataType::FP32).build();
        const auto inner = findOnlyLayerOfType<Api::Convolution2d>(network);
        const auto normalization = findOnlyLayerOfType<Api::BatchNormalization>(network);
        ASSERT_NE(inner, nullptr);
        ASSERT_NE(normalization, nullptr);
        EXPECT_TRUE(inner->foldsNextLayerAtInference(*normalization));
        EXPECT_TRUE(placedPair(network, *inner, *normalization));
    }
}

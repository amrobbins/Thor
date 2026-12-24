#include "DeepLearning/Api/Layers/Learning/Convolution1d.h"
#include "DeepLearning/Api/Layers/Utility/BatchNormalization.h"
#include "DeepLearning/Api/Layers/Utility/DropOut.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Api/Layers/Activations/Gelu.h"
#include "DeepLearning/Api/Layers/Activations/Relu.h"
#include "DeepLearning/Api/Layers/Activations/Softmax.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/RaggedCustomLayer.h"
#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Layers/TrainableLayer.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionDescriptor.h"
#include "Utilities/Expression/ConvNdLayerContest.h"
#include "Utilities/Expression/DirectConv1dSource.h"
#include "Utilities/Expression/DirectConvNdStage.h"
#include "Utilities/Expression/RaggedMixConv1dDirect.h"
#include "Utilities/Expression/StampedEquation.h"
#include "test/DeepLearning/Api/Helpers/GradientRivet.h"
#include "cuda_runtime.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <functional>
#include <limits>
#include <stdexcept>
#include <memory>
#include <string>
#include <vector>

namespace Api = Thor;
namespace Impl = ThorImplementation;
using DataType = ThorImplementation::DataType;
using json = nlohmann::json;
using std::string;
using std::vector;

namespace {

Impl::TensorPlacement cpuPlacement(Impl::TensorPlacement::MemDevices::CPU);

uint64_t tensorNumel(const Impl::Tensor &tensor) {
    uint64_t n = 1;
    for (uint64_t dim : tensor.getDimensions())
        n *= dim;
    return n;
}

void writeCpuFp32(Impl::Tensor &tensor, const vector<float> &values) {
    ASSERT_EQ(tensor.getPlacement(), cpuPlacement);
    ASSERT_EQ(tensor.getDataType(), DataType::FP32);
    ASSERT_EQ(tensorNumel(tensor), values.size());
    std::copy(values.begin(), values.end(), tensor.getMemPtr<float>());
}

vector<float> readCpuFp32(const Impl::Tensor &tensor) {
    EXPECT_EQ(tensor.getPlacement(), cpuPlacement);
    EXPECT_EQ(tensor.getDataType(), DataType::FP32);
    const float *ptr = tensor.getMemPtr<float>();
    return vector<float>(ptr, ptr + tensorNumel(tensor));
}

Impl::Tensor copyToCpu(const Impl::Tensor &tensor, Stream &stream) {
    Impl::Tensor cpu = tensor.clone(cpuPlacement);
    cpu.copyFromAsync(tensor, stream);
    stream.putEvent().synchronize();
    return cpu;
}

void setParameterFp32(const std::shared_ptr<Impl::PhysicalParameter> &parameter,
                      const vector<float> &values,
                      Stream &stream) {
    ASSERT_NE(parameter, nullptr);
    ASSERT_TRUE(parameter->getStorage().has_value());
    Impl::Tensor storage = parameter->getStorage().value();
    Impl::Tensor cpu = storage.clone(cpuPlacement);
    writeCpuFp32(cpu, values);
    storage.copyFromAsync(cpu, stream);
}


std::filesystem::path makeUniqueConvolution1dArchiveDir(const std::string &testName) {
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    std::filesystem::path dir = std::filesystem::temp_directory_path() / (testName + "_" + std::to_string(now));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    return dir;
}

template <typename LayerT>
std::shared_ptr<LayerT> findOnlyConvolution1dTestLayerOfType(Api::Network &network) {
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

vector<float> runRaggedConvolution1dNetworkForward(
    Api::PlacedNetwork &placed,
    const Api::RaggedNetworkInputReference &inputReference,
    const Api::RaggedNetworkOutputReference &outputReference,
    const vector<uint32_t> &offsets,
    const vector<float> &values,
    uint32_t batchSize,
    uint64_t maxTotalValues,
    uint64_t maxValuesPerRow,
    uint64_t activeValueCount,
    uint64_t activeMaxRowLength,
    uint64_t inputChannels) {
    Impl::StampedNetwork &stamped = placed.getStampedNetwork(0);
    auto physicalValuesInput = stamped.getNamedInput(inputReference.valuesInputName);
    auto physicalOffsetsInput = stamped.getManagedPartitionOffsetsInputForTest(inputReference.raggedTensor.getRowPartitionId());
    auto physicalValuesOutput = stamped.getNamedOutput(outputReference.valuesOutputName);
    EXPECT_NE(physicalValuesInput, nullptr);
    EXPECT_NE(physicalOffsetsInput, nullptr);
    EXPECT_NE(physicalValuesOutput, nullptr);
    if (physicalValuesInput == nullptr || physicalOffsetsInput == nullptr || physicalValuesOutput == nullptr)
        return {};

    Impl::Tensor offsetsHost(cpuPlacement, Impl::TensorDescriptor(DataType::UINT32, {batchSize + 1}));
    auto *offsetsPtr = offsetsHost.getMemPtr<uint32_t>();
    for (uint32_t i = 0; i <= batchSize; ++i)
        offsetsPtr[i] = offsets[i];
    physicalOffsetsInput->forwardRowPartitionOffsets(offsetsHost,
                                                     false,
                                                     Impl::RowPartitionDescriptor(
                                                         batchSize, maxTotalValues, DataType::UINT32, maxValuesPerRow),
                                                     batchSize,
                                                     std::vector<uint64_t>(offsets.begin(), offsets.end()));

    Impl::Tensor valuesHost(cpuPlacement, Impl::TensorDescriptor(DataType::FP32, {maxTotalValues, inputChannels}));
    writeCpuFp32(valuesHost, values);
    physicalValuesInput->forward(valuesHost, false, batchSize);
    physicalValuesOutput->getOutputReadyEvent().synchronize();
    return readCpuFp32(physicalValuesOutput->getFeatureOutput().value());
}

vector<float> causalConvReference(const vector<float> &x,
                                  const vector<uint64_t> &offsets,
                                  const vector<float> &w,
                                  uint64_t maxRows,
                                  uint64_t inputChannels,
                                  uint64_t outputChannels,
                                  uint64_t kernelWidth,
                                  uint64_t dilation,
                                  uint64_t groups) {
    const uint64_t inputChannelsPerGroup = inputChannels / groups;
    const uint64_t outputChannelsPerGroup = outputChannels / groups;
    vector<float> y(maxRows * outputChannels, 0.0f);
    for (uint64_t row = 0; row + 1 < offsets.size(); ++row) {
        const uint64_t begin = offsets[row];
        const uint64_t end = offsets[row + 1];
        for (uint64_t timestep = 0; timestep < end - begin; ++timestep) {
            for (uint64_t outputChannel = 0; outputChannel < outputChannels; ++outputChannel) {
                float acc = 0.0f;
                const uint64_t group = outputChannel / outputChannelsPerGroup;
                const uint64_t inputChannelBegin = group * inputChannelsPerGroup;
                for (uint64_t filterPosition = 0; filterPosition < kernelWidth; ++filterPosition) {
                    const uint64_t lag = (kernelWidth - 1 - filterPosition) * dilation;
                    if (timestep < lag)
                        continue;
                    const uint64_t sourceValue = begin + timestep - lag;
                    for (uint64_t inputChannelInGroup = 0; inputChannelInGroup < inputChannelsPerGroup;
                         ++inputChannelInGroup) {
                        const uint64_t inputChannel = inputChannelBegin + inputChannelInGroup;
                        const size_t filterIndex =
                            (outputChannel * inputChannelsPerGroup + inputChannelInGroup) * kernelWidth + filterPosition;
                        acc += x[sourceValue * inputChannels + inputChannel] * w[filterIndex];
                    }
                }
                y[(begin + timestep) * outputChannels + outputChannel] = acc;
            }
        }
    }
    return y;
}

vector<float> causalConvDgradReference(const vector<float> &dy,
                                       const vector<uint64_t> &offsets,
                                       const vector<float> &w,
                                       uint64_t maxRows,
                                       uint64_t inputChannels,
                                       uint64_t outputChannels,
                                       uint64_t kernelWidth,
                                       uint64_t dilation,
                                       uint64_t groups) {
    const uint64_t inputChannelsPerGroup = inputChannels / groups;
    const uint64_t outputChannelsPerGroup = outputChannels / groups;
    vector<float> dx(maxRows * inputChannels, 0.0f);
    for (uint64_t row = 0; row + 1 < offsets.size(); ++row) {
        const uint64_t begin = offsets[row];
        const uint64_t end = offsets[row + 1];
        for (uint64_t timestep = 0; timestep < end - begin; ++timestep) {
            for (uint64_t outputChannel = 0; outputChannel < outputChannels; ++outputChannel) {
                const float grad = dy[(begin + timestep) * outputChannels + outputChannel];
                const uint64_t group = outputChannel / outputChannelsPerGroup;
                const uint64_t inputChannelBegin = group * inputChannelsPerGroup;
                for (uint64_t filterPosition = 0; filterPosition < kernelWidth; ++filterPosition) {
                    const uint64_t lag = (kernelWidth - 1 - filterPosition) * dilation;
                    if (timestep < lag)
                        continue;
                    const uint64_t sourceValue = begin + timestep - lag;
                    for (uint64_t inputChannelInGroup = 0; inputChannelInGroup < inputChannelsPerGroup;
                         ++inputChannelInGroup) {
                        const uint64_t inputChannel = inputChannelBegin + inputChannelInGroup;
                        const size_t filterIndex =
                            (outputChannel * inputChannelsPerGroup + inputChannelInGroup) * kernelWidth + filterPosition;
                        dx[sourceValue * inputChannels + inputChannel] += grad * w[filterIndex];
                    }
                }
            }
        }
    }
    return dx;
}

vector<float> causalConvWgradReference(const vector<float> &x,
                                       const vector<float> &dy,
                                       const vector<uint64_t> &offsets,
                                       uint64_t inputChannels,
                                       uint64_t outputChannels,
                                       uint64_t kernelWidth,
                                       uint64_t dilation,
                                       uint64_t groups) {
    const uint64_t inputChannelsPerGroup = inputChannels / groups;
    const uint64_t outputChannelsPerGroup = outputChannels / groups;
    vector<float> dw(outputChannels * inputChannelsPerGroup * kernelWidth, 0.0f);
    for (uint64_t row = 0; row + 1 < offsets.size(); ++row) {
        const uint64_t begin = offsets[row];
        const uint64_t end = offsets[row + 1];
        for (uint64_t timestep = 0; timestep < end - begin; ++timestep) {
            for (uint64_t outputChannel = 0; outputChannel < outputChannels; ++outputChannel) {
                const float grad = dy[(begin + timestep) * outputChannels + outputChannel];
                const uint64_t group = outputChannel / outputChannelsPerGroup;
                const uint64_t inputChannelBegin = group * inputChannelsPerGroup;
                for (uint64_t filterPosition = 0; filterPosition < kernelWidth; ++filterPosition) {
                    const uint64_t lag = (kernelWidth - 1 - filterPosition) * dilation;
                    if (timestep < lag)
                        continue;
                    const uint64_t sourceValue = begin + timestep - lag;
                    for (uint64_t inputChannelInGroup = 0; inputChannelInGroup < inputChannelsPerGroup;
                         ++inputChannelInGroup) {
                        const uint64_t inputChannel = inputChannelBegin + inputChannelInGroup;
                        const size_t filterIndex =
                            (outputChannel * inputChannelsPerGroup + inputChannelInGroup) * kernelWidth + filterPosition;
                        dw[filterIndex] += x[sourceValue * inputChannels + inputChannel] * grad;
                    }
                }
            }
        }
    }
    return dw;
}

void expectNearPrefix(const vector<float> &actual, const vector<float> &expected, uint64_t count, float tolerance) {
    ASSERT_GE(actual.size(), count);
    ASSERT_GE(expected.size(), count);
    for (uint64_t i = 0; i < count; ++i)
        EXPECT_NEAR(actual[i], expected[i], tolerance) << "mismatch at index " << i;
}

}  // namespace

TEST(Convolution1dApi, DefaultsToValidPaddingAndOwnsRankThreeWeights) {
    Api::Network network("conv1dDefaults");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({16, 3}).dataType(DataType::FP16).build();

    Api::Convolution1d conv = Api::Convolution1d::Builder()
                                  .network(network)
                                  .featureInput(input.getFeatureOutput().value())
                                  .numOutputChannels(5)
                                  .filterWidth(3)
                                  .build();

    ASSERT_TRUE(conv.isInitialized());
    EXPECT_EQ(conv.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{14, 5}));  // channels last: [W_out, K]
    EXPECT_EQ(conv.getPaddingMode(), Api::Convolution1dPaddingMode::VALID);
    EXPECT_EQ(conv.getPaddingLeft(), 0u);
    EXPECT_EQ(conv.getPaddingRight(), 0u);
    EXPECT_EQ(conv.getComputeDataType(), DataType::FP32);

    const json arch = conv.architectureJson();
    EXPECT_EQ(arch.at("layer_type").get<string>(), "convolution_1d");
    EXPECT_EQ(arch.at("version").get<string>(), "1.0.0");
    EXPECT_FALSE(arch.contains("data_layout"));  // channels last is the only layout
    EXPECT_EQ(arch.at("padding_mode").get<string>(), "valid");
    EXPECT_EQ(arch.at("groups").get<uint32_t>(), 1u);
    EXPECT_EQ(arch.at("compute_data_type").get<DataType>(), DataType::FP32);
    EXPECT_EQ(arch.at("activation").at("layer_type").get<string>(), "swish");  // the default; noActivation() for none
    EXPECT_EQ(arch.at("parameters").at("weights").at("shape"), json::array({5, 3, 3}));  // [K, R, C / groups]
}

// batchNormalization(): the convolution (no bias, no activation), then BatchNormalization with the layer's activation in
// its kernels, then DropOut; the layer the builder returns has the convolution's id and the last stage's output. A bias
// or an epilogue with it is refused, and an activation the kernels cannot run (Softmax) is a layer of its own.
TEST(Convolution1dApi, BatchNormalizationFollowsTheConvolutionAndTakesTheActivation) {
    Api::Network network("conv1dBatchNorm");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({16, 3}).dataType(DataType::BF16).build();
    const uint32_t layersBefore = network.getNumLayers();
    Api::Convolution1d conv = Api::Convolution1d::Builder()
                                  .network(network)
                                  .featureInput(input.getFeatureOutput().value())
                                  .numOutputChannels(5)
                                  .filterWidth(3)
                                  .samePadding()
                                  .activation(Api::Relu::Builder().build())
                                  .batchNormalization()
                                  .dropOut(0.25f)
                                  .build();

    ASSERT_EQ(network.getNumLayers(), layersBefore + 3);
    const auto inner = std::dynamic_pointer_cast<Api::Convolution1d>(network.getLayer(layersBefore));
    const auto batchNorm = std::dynamic_pointer_cast<Api::BatchNormalization>(network.getLayer(layersBefore + 1));
    const auto dropOut = std::dynamic_pointer_cast<Api::DropOut>(network.getLayer(layersBefore + 2));
    ASSERT_NE(inner, nullptr);
    ASSERT_NE(batchNorm, nullptr);
    ASSERT_NE(dropOut, nullptr);
    const json innerJson = inner->architectureJson();
    EXPECT_TRUE(innerJson.at("activation").is_null());
    EXPECT_FALSE(innerJson.at("has_bias").get<bool>());
    EXPECT_EQ(conv.getId(), inner->getId());
    EXPECT_EQ(batchNorm->getFeatureInput().value(), inner->getFeatureOutput().value());
    EXPECT_NE(std::dynamic_pointer_cast<Api::Relu>(batchNorm->getActivation()), nullptr);
    EXPECT_EQ(dropOut->getFeatureInput().value(), batchNorm->getFeatureOutput().value());
    EXPECT_EQ(conv.getFeatureOutput().value(), dropOut->getFeatureOutput().value());
    EXPECT_EQ(conv.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{16, 5}));

    const uint32_t softmaxLayersBefore = network.getNumLayers();
    Api::Convolution1d softmaxConv = Api::Convolution1d::Builder()
                                         .network(network)
                                         .featureInput(input.getFeatureOutput().value())
                                         .numOutputChannels(5)
                                         .filterWidth(3)
                                         .samePadding()
                                         .activation(Api::Softmax::Builder().build())
                                         .batchNormalization()
                                         .build();
    ASSERT_EQ(network.getNumLayers(), softmaxLayersBefore + 3);
    const auto softmaxBatchNorm = std::dynamic_pointer_cast<Api::BatchNormalization>(network.getLayer(softmaxLayersBefore + 1));
    const auto softmax = std::dynamic_pointer_cast<Api::Softmax>(network.getLayer(softmaxLayersBefore + 2));
    ASSERT_NE(softmaxBatchNorm, nullptr);
    ASSERT_NE(softmax, nullptr);
    EXPECT_EQ(softmaxBatchNorm->getActivation(), nullptr);
    EXPECT_EQ(softmaxConv.getFeatureOutput().value(), softmax->getFeatureOutput().value());

    EXPECT_THROW(Api::Convolution1d::Builder()
                     .network(network)
                     .featureInput(input.getFeatureOutput().value())
                     .numOutputChannels(5)
                     .filterWidth(3)
                     .hasBias(true)
                     .batchNormalization()
                     .build(),
                 std::invalid_argument);
}

TEST(Convolution1dApi, ExplicitTf32ComputeIsUserSelectableAndRequiresFp32Storage) {
    Api::Network network("conv1dTf32");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({16, 4}).dataType(DataType::FP32).build();

    Api::Convolution1d conv = Api::Convolution1d::Builder()
                                  .network(network)
                                  .featureInput(input.getFeatureOutput().value())
                                  .numOutputChannels(8)
                                  .filterWidth(3)
                                  .computeDataType(DataType::TF32)
                                  .noActivation()
                                  .build();
    EXPECT_EQ(conv.getComputeDataType(), DataType::TF32);
    EXPECT_EQ(conv.architectureJson().at("compute_data_type").get<DataType>(), DataType::TF32);

    Api::Network fp16Network("conv1dTf32RejectFp16");
    Api::NetworkInput fp16Input =
        Api::NetworkInput::Builder().network(fp16Network).name("input").dimensions({16, 4}).dataType(DataType::FP16).build();
    EXPECT_THROW((void)Api::Convolution1d::Builder()
                     .network(fp16Network)
                     .featureInput(fp16Input.getFeatureOutput().value())
                     .numOutputChannels(8)
                     .filterWidth(3)
                     .computeDataType(DataType::TF32)
                     .noActivation()
                     .build(),
                 std::invalid_argument);
}

TEST(Convolution1dApi, SameUpperAndCausalResolveStrideAndDilationAwarePadding) {
    Api::Network sameNetwork("conv1dSame");
    Api::NetworkInput sameInput =
        Api::NetworkInput::Builder().network(sameNetwork).name("input").dimensions({8, 2}).dataType(DataType::FP16).build();
    Api::Convolution1d same = Api::Convolution1d::Builder()
                                  .network(sameNetwork)
                                  .featureInput(sameInput.getFeatureOutput().value())
                                  .numOutputChannels(4)
                                  .filterWidth(4)
                                  .stride(2)
                                  .dilation(2)
                                  .samePadding()
                                  .noActivation()
                                  .build();
    EXPECT_EQ(same.getPaddingMode(), Api::Convolution1dPaddingMode::SAME_UPPER);
    EXPECT_EQ(same.getPaddingLeft(), 2u);
    EXPECT_EQ(same.getPaddingRight(), 3u);
    EXPECT_EQ(same.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{4, 4}));

    Api::Network causalNetwork("conv1dCausal");
    Api::NetworkInput causalInput =
        Api::NetworkInput::Builder().network(causalNetwork).name("input").dimensions({8, 2}).dataType(DataType::FP16).build();
    Api::Convolution1d causal = Api::Convolution1d::Builder()
                                    .network(causalNetwork)
                                    .featureInput(causalInput.getFeatureOutput().value())
                                    .numOutputChannels(4)
                                    .filterWidth(4)
                                    .stride(2)
                                    .dilation(2)
                                    .causalPadding()
                                    .noActivation()
                                    .build();
    EXPECT_EQ(causal.getPaddingMode(), Api::Convolution1dPaddingMode::CAUSAL);
    EXPECT_EQ(causal.getPaddingLeft(), 6u);
    EXPECT_EQ(causal.getPaddingRight(), 0u);
    EXPECT_EQ(causal.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{4, 4}));
}

TEST(Convolution1dApi, ExplicitPaddingUsesIndependentLeftAndRight) {
    Api::Network network("conv1dExplicit");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({11, 2}).dataType(DataType::FP16).build();
    Api::Convolution1d conv = Api::Convolution1d::Builder()
                                  .network(network)
                                  .featureInput(input.getFeatureOutput().value())
                                  .numOutputChannels(3)
                                  .filterWidth(3)
                                  .stride(2)
                                  .dilation(2)
                                  .padding(2, 1)
                                  .noActivation()
                                  .build();
    EXPECT_EQ(conv.getPaddingMode(), Api::Convolution1dPaddingMode::EXPLICIT);
    EXPECT_EQ(conv.getPaddingLeft(), 2u);
    EXPECT_EQ(conv.getPaddingRight(), 1u);
    EXPECT_EQ(conv.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{5, 3}));  // [W_out, K]
    const json arch = conv.architectureJson();
    EXPECT_EQ(arch.at("padding_mode").get<string>(), "explicit");
    EXPECT_EQ(arch.at("padding_left").get<uint32_t>(), 2u);
    EXPECT_EQ(arch.at("padding_right").get<uint32_t>(), 1u);
}


TEST(Convolution1dApi, GroupedAndDepthwiseWeightsUsePerGroupInputChannels) {
    Api::Network groupedNetwork("conv1dGrouped");
    Api::NetworkInput groupedInput = Api::NetworkInput::Builder()
                                         .network(groupedNetwork)
                                         .name("input")
                                         .dimensions({16, 8})
                                         .dataType(DataType::FP16)
                                         .build();
    Api::Convolution1d grouped = Api::Convolution1d::Builder()
                                     .network(groupedNetwork)
                                     .featureInput(groupedInput.getFeatureOutput().value())
                                     .numOutputChannels(12)
                                     .filterWidth(3)
                                     .groups(4)
                                     .noActivation()
                                     .build();
    EXPECT_EQ(grouped.getGroups(), 4u);
    const json groupedArch = grouped.architectureJson();
    EXPECT_EQ(groupedArch.at("groups").get<uint32_t>(), 4u);
    EXPECT_EQ(groupedArch.at("parameters").at("weights").at("shape"), json::array({12, 3, 2}));  // [K, R, C / groups]

    Api::Network depthwiseNetwork("conv1dDepthwise");
    Api::NetworkInput depthwiseInput = Api::NetworkInput::Builder()
                                           .network(depthwiseNetwork)
                                           .name("input")
                                           .dimensions({16, 8})
                                           .dataType(DataType::FP16)
                                           .build();
    Api::Convolution1d depthwise = Api::Convolution1d::Builder()
                                       .network(depthwiseNetwork)
                                       .featureInput(depthwiseInput.getFeatureOutput().value())
                                       .numOutputChannels(8)
                                       .filterWidth(5)
                                       .groups(8)
                                       .causalPadding()
                                       .noActivation()
                                       .build();
    EXPECT_EQ(depthwise.architectureJson().at("parameters").at("weights").at("shape"), json::array({8, 5, 1}));
}

TEST(Convolution1dApi, RejectsInvalidGroupDivisibility) {
    Api::Network network("conv1dBadGroups");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({16, 6}).dataType(DataType::FP16).build();
    EXPECT_THROW((void)Api::Convolution1d::Builder()
                     .network(network)
                     .featureInput(input.getFeatureOutput().value())
                     .numOutputChannels(8)
                     .filterWidth(3)
                     .groups(4)
                     .build(),
                 std::invalid_argument);
}


TEST(Convolution1dApi, RaggedBuilderPreservesCanonicalPartitionAndChangesOnlyChannels) {
    Api::Network network("raggedConv1dBuilder");
    Api::RaggedTensor input = Api::RaggedNetworkInput::Builder()
                                  .network(network)
                                  .name("tokens")
                                  .valuesDataType(DataType::FP32)
                                  .offsetsDataType(DataType::UINT32)
                                  .trailingDimensions({8})
                                  .maxValuesPerRow(17)
                                  .build();

    Api::Convolution1d conv = Api::Convolution1d::Builder()
                                  .network(network)
                                  .featureInput(input)
                                  .numOutputChannels(12)
                                  .filterWidth(5)
                                  .groups(4)
                                  .dilation(7)
                                  .causalPadding()
                                  .noActivation()
                                  .build();

    ASSERT_TRUE(conv.getUseRagged());
    ASSERT_TRUE(conv.getRaggedFeatureInput().has_value());
    ASSERT_TRUE(conv.getRaggedFeatureOutput().has_value());
    EXPECT_EQ(conv.getRaggedFeatureInput()->getValues(), input.getValues());
    EXPECT_EQ(conv.getRaggedFeatureInput()->getRowPartitionToken(), input.getRowPartitionToken());
    EXPECT_EQ(conv.getRaggedFeatureOutput()->getRowPartitionToken(), input.getRowPartitionToken());
    EXPECT_EQ(conv.getRaggedFeatureOutput()->getMaxValuesPerRow(), input.getMaxValuesPerRow());
    EXPECT_TRUE(conv.getRaggedFeatureOutput()->sharesPartitionWith(input));
    ASSERT_TRUE(conv.getRaggedFeatureOutput()->hasMaxValuesPerRow());
    EXPECT_EQ(conv.getRaggedFeatureOutput()->getMaxValuesPerRow(), input.getMaxValuesPerRow());
    EXPECT_EQ(conv.getRaggedFeatureOutput()->getValuesDimensions(), (vector<uint64_t>{17, 12}));
    EXPECT_EQ(conv.getDilation(), 7u);
    EXPECT_EQ(conv.getStride(), 1u);
    EXPECT_EQ(conv.getPaddingMode(), Api::Convolution1dPaddingMode::CAUSAL);
    EXPECT_EQ(conv.getPaddingLeft(), 28u);
    EXPECT_EQ(conv.getPaddingRight(), 0u);

    const json arch = conv.architectureJson();
    EXPECT_EQ(arch.at("version").get<string>(), "1.0.0");
    EXPECT_TRUE(arch.at("use_ragged").get<bool>());
    // A ragged grouped convolution holds its weights as its GEMM by group reads them: [C_in, R * C_out / groups].
    EXPECT_EQ(arch.at("parameters").at("weights").at("shape"), json::array({8, 15}));
    EXPECT_EQ(arch.at("row_partition").at("id").get<uint64_t>(), input.getRowPartitionToken().getId());
    EXPECT_EQ(arch.at("inputs").at(0).at("dimensions"), json::array({17, 8}));
    EXPECT_EQ(arch.at("outputs").at(0).at("dimensions"), json::array({17, 12}));

    ASSERT_EQ(conv.getFeatureInputs().size(), 2u);
    EXPECT_EQ(conv.getFeatureInputs()[0], input.getValues());
    EXPECT_EQ(conv.getFeatureInputs()[1], input.getRowPartitionToken());
    EXPECT_TRUE(conv.mustConnectAllInputsToDriveOutput());
    EXPECT_EQ(conv.getConnectionType(input.getValues()), 0);
    EXPECT_EQ(conv.getConnectionType(input.getRowPartitionToken()), 1);
    EXPECT_EQ(conv.getConnectionType(conv.getRaggedFeatureOutput()->getValues()), 0);

    conv.resetGraphTraversalState();
    conv.informThatInputConnectionMade(input.getValues());
    EXPECT_TRUE(conv.getOutputsFromInput(input.getValues()).empty());
    conv.informThatInputConnectionMade(input.getRowPartitionToken());
    const vector<Api::Tensor> ready = conv.getOutputsFromInput(input.getRowPartitionToken());
    ASSERT_EQ(ready.size(), 1u);
    EXPECT_EQ(ready[0], conv.getRaggedFeatureOutput()->getValues());
}

TEST(Convolution1dApi, RaggedDeserializeRebuildsTheLayerFromItsInputAndRowPartition) {
    Api::Network network("ragged_conv_deserialize_from_architecture");
    Api::RaggedTensor input = Api::RaggedNetworkInput::Builder()
                                  .network(network)
                                  .name("tokens")
                                  .valuesDataType(DataType::FP32)
                                  .offsetsDataType(DataType::UINT32)
                                  .trailingDimensions({4})
                                  .maxValuesPerRow(6)
                                  .build();
    Api::Convolution1d conv = Api::Convolution1d::Builder()
                                  .network(network)
                                  .featureInput(input)
                                  .numOutputChannels(8)
                                  .filterWidth(3)
                                  .dilation(2)
                                  .causalPadding()
                                  .noActivation()
                                  .build();

    std::shared_ptr<thor_file::TarReader> reader;
    const json arch = conv.architectureJson();
    const uint32_t layerCount = network.getNumLayers();

    json wrongOutput = arch;
    wrongOutput.at("outputs").at(0)["dimensions"] = json::array({6, 9});
    EXPECT_THROW(Api::Convolution1d::deserialize(reader, wrongOutput, &network), std::invalid_argument);
    ASSERT_EQ(network.getNumLayers(), layerCount);

    Api::Convolution1d::deserialize(reader, arch, &network);
    ASSERT_EQ(network.getNumLayers(), layerCount + 1);
    const auto recovered = std::dynamic_pointer_cast<Api::Convolution1d>(network.getLayer(layerCount));
    ASSERT_NE(recovered, nullptr);
    ASSERT_TRUE(recovered->getRaggedFeatureOutput().has_value());
    EXPECT_EQ(recovered->getRaggedFeatureInput()->getValuesDimensions(), (vector<uint64_t>{6, 4}));
    EXPECT_EQ(recovered->getRaggedFeatureOutput()->getValuesDimensions(), (vector<uint64_t>{6, 8}));
    EXPECT_EQ(recovered->getRaggedFeatureOutput()->getMaxValuesPerRow(), 6u);
    EXPECT_TRUE(recovered->getRaggedFeatureOutput()->sharesPartitionWith(input));
    EXPECT_EQ(recovered->getPaddingLeft(), 4u);
    EXPECT_EQ(recovered->getPaddingRight(), 0u);
    EXPECT_EQ(recovered->getDilation(), 2u);
    EXPECT_EQ(recovered->getRaggedFeatureOutput()->getDescriptorForPlacement(7).getValuesDimensions(),
              (vector<uint64_t>{42, 8}));
}

TEST(Convolution1dApi, LogicalRaggedConvolutionPlacesIndependentlyAtTwoBatchSizes) {
    int deviceCount = 0;
    if (cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount == 0)
        GTEST_SKIP() << "CUDA required to verify physical ragged convolution stamping.";

    Api::Network network("ragged_conv_logical_two_placements");
    Api::RaggedTensor input = Api::RaggedNetworkInput::Builder()
                                  .network(network)
                                  .name("tokens")
                                  .valuesDataType(DataType::FP32)
                                  .offsetsDataType(DataType::UINT32)
                                  .trailingDimensions({4})
                                  .maxValuesPerRow(6)
                                  .build();
    Api::Convolution1d conv = Api::Convolution1d::Builder()
                                  .network(network)
                                  .featureInput(input)
                                  .numOutputChannels(8)
                                  .filterWidth(3)
                                  .causalPadding()
                                  .noActivation()
                                  .build();
    (void)Api::RaggedNetworkOutput::Builder()
        .network(network)
        .name("output")
        .inputTensor(conv.getRaggedFeatureOutput().value())
        .build();
    for (uint32_t b : {2u, 7u}) {
        // This checks inference stamping at independent placements, not
        // training; no weight optimizer is configured for this network.
        const auto placed = network.place(b, true, {0}, 1);
        ASSERT_NE(placed, nullptr);
        auto physical = std::dynamic_pointer_cast<Impl::RaggedCustomLayer>(
            placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(conv.getId()));
        ASSERT_NE(physical, nullptr);
        EXPECT_EQ(conv.getRaggedFeatureOutput()->getDescriptorForPlacement(b).getValuesDimensions(),
                  (vector<uint64_t>{b * 6, 8}));
    }
}

TEST(Convolution1dApi, RaggedBuilderRejectsUnsupportedPublicConfigurations) {
    auto makeInput = [](Api::Network& network, bool withMaxValuesPerRow = true) {
        Api::RaggedNetworkInput::Builder builder;
        builder.network(network)
            .name("tokens")
            .valuesDataType(DataType::FP32)
            .offsetsDataType(DataType::UINT32)
            .trailingDimensions({4});
        if (withMaxValuesPerRow)
            builder.maxValuesPerRow(16);
        return builder.build();
    };

    {
        Api::Network network("ragged_conv1d_reject_stride");
        Api::RaggedTensor input = makeInput(network);
        EXPECT_THROW((void)Api::Convolution1d::Builder()
                         .network(network)
                         .featureInput(input)
                         .numOutputChannels(4)
                         .filterWidth(3)
                         .stride(2)
                         .causalPadding()
                         .build(),
                     std::invalid_argument);
    }
    {
        Api::Network network("ragged_conv1d_reject_valid");
        Api::RaggedTensor input = makeInput(network);
        EXPECT_THROW((void)Api::Convolution1d::Builder()
                         .network(network)
                         .featureInput(input)
                         .numOutputChannels(4)
                         .filterWidth(3)
                         .validPadding()
                         .build(),
                     std::invalid_argument);
    }
    {
        // Same padding: channel mixing takes it at every group count, as depthwise does with a pointwise activation.
        Api::Network network("ragged_conv1d_same_grouped");
        Api::RaggedTensor input = makeInput(network);
        EXPECT_NO_THROW((void)Api::Convolution1d::Builder()
                            .network(network)
                            .featureInput(input)
                            .numOutputChannels(4)
                            .filterWidth(3)
                            .groups(2)
                            .samePadding()
                            .build());
    }
    {
        Api::Network network("ragged_conv1d_reject_explicit");
        Api::RaggedTensor input = makeInput(network);
        EXPECT_THROW((void)Api::Convolution1d::Builder()
                         .network(network)
                         .featureInput(input)
                         .numOutputChannels(4)
                         .filterWidth(3)
                         .padding(2, 0)
                         .build(),
                     std::invalid_argument);
    }
    {
        Api::Network network("ragged_conv1d_reject_missing_capacity");
        // Independent logical ragged inputs must declare semantic M at
        // construction time; no Convolution1d builder can repair its absence.
        EXPECT_THROW((void)makeInput(network, false), std::logic_error);
    }
    {
        Api::Network network("ragged_conv1d_reject_groups");
        Api::RaggedTensor input = makeInput(network);
        EXPECT_THROW((void)Api::Convolution1d::Builder()
                         .network(network)
                         .featureInput(input)
                         .numOutputChannels(6)
                         .filterWidth(3)
                         .groups(3)
                         .causalPadding()
                         .build(),
                     std::invalid_argument);
    }
    {
        Api::Network network("ragged_conv1d_reject_epilogue");
        Api::RaggedTensor input = makeInput(network);
        EXPECT_THROW((void)Api::Convolution1d::Builder()
                         .network(network)
                         .featureInput(input)
                         .numOutputChannels(4)
                         .filterWidth(3)
                         .causalPadding()
                         .epilogue(Api::Convolution1d::epilogueInput().relu())
                         .build(),
                     std::invalid_argument);
    }
    {
        Api::Network network("ragged_conv1d_reject_non_ragged_activation");
        Api::RaggedTensor input = makeInput(network);
        EXPECT_THROW((void)Api::Convolution1d::Builder()
                         .network(network)
                         .featureInput(input)
                         .numOutputChannels(4)
                         .filterWidth(3)
                         .causalPadding()
                         .activation(Api::Softmax::Builder().build())
                         .build(),
                     std::invalid_argument);
    }
    {
        Api::Network network("ragged_conv1d_reject_fp64_storage");
        Api::RaggedTensor input = Api::RaggedNetworkInput::Builder()
                                      .network(network)
                                      .name("tokens")
                                      .valuesDataType(DataType::FP64)
                                      .offsetsDataType(DataType::UINT32)
                                      .trailingDimensions({4})
                                      .maxValuesPerRow(16)
                                      .build();
        EXPECT_THROW((void)Api::Convolution1d::Builder()
                         .network(network)
                         .featureInput(input)
                         .numOutputChannels(4)
                         .filterWidth(3)
                         .causalPadding()
                         .build(),
                     std::invalid_argument);
    }
}

TEST(Convolution1dApi, RaggedGroupedAndDepthwiseWeightGeometryUsesTrailingChannels) {
    Api::Network groupedNetwork("raggedConv1dGrouped");
    Api::RaggedTensor groupedInput = Api::RaggedNetworkInput::Builder()
                                         .network(groupedNetwork)
                                         .name("tokens")
                                         .valuesDataType(DataType::FP16)
                                         .offsetsDataType(DataType::UINT32)
                                         .trailingDimensions({8})
                                         .maxValuesPerRow(20)
                                         .build();
    Api::Convolution1d grouped = Api::Convolution1d::Builder()
                                     .network(groupedNetwork)
                                     .featureInput(groupedInput)
                                     .numOutputChannels(12)
                                     .filterWidth(3)
                                     .groups(4)
                                     .causalPadding()
                                     .noActivation()
                                     .build();
    EXPECT_EQ(grouped.architectureJson().at("parameters").at("weights").at("shape"), json::array({8, 9}));
    ASSERT_TRUE(grouped.getRaggedFeatureOutput().has_value());
    EXPECT_EQ(grouped.getRaggedFeatureOutput()->getValuesDimensions(), (vector<uint64_t>{20, 12}));
    EXPECT_EQ(grouped.getRaggedFeatureOutput()->getDescriptorForPlacement(2).getValuesDimensions(),
              (vector<uint64_t>{40, 12}));
    EXPECT_EQ(grouped.getRaggedFeatureOutput()->getDescriptorForPlacement(7).getValuesDimensions(),
              (vector<uint64_t>{140, 12}));

    Api::Network depthwiseNetwork("raggedConv1dDepthwise");
    Api::RaggedTensor depthwiseInput = Api::RaggedNetworkInput::Builder()
                                           .network(depthwiseNetwork)
                                           .name("tokens")
                                           .valuesDataType(DataType::BF16)
                                           .offsetsDataType(DataType::UINT32)
                                           .trailingDimensions({8})
                                           .maxValuesPerRow(20)
                                           .build();
    Api::Convolution1d depthwise = Api::Convolution1d::Builder()
                                       .network(depthwiseNetwork)
                                       .featureInput(depthwiseInput)
                                       .numOutputChannels(8)
                                       .filterWidth(5)
                                       .groups(8)
                                       .dilation(3)
                                       .causalPadding()
                                       .noActivation()
                                       .build();
    EXPECT_EQ(depthwise.architectureJson().at("parameters").at("weights").at("shape"), json::array({8, 1, 5}));
    ASSERT_TRUE(depthwise.getRaggedFeatureOutput().has_value());
    EXPECT_EQ(depthwise.getRaggedFeatureOutput()->getValuesDimensions(), (vector<uint64_t>{20, 8}));
    EXPECT_EQ(depthwise.getRaggedFeatureOutput()->getDescriptorForPlacement(2).getValuesDimensions(),
              (vector<uint64_t>{40, 8}));
    EXPECT_EQ(depthwise.getRaggedFeatureOutput()->getDescriptorForPlacement(7).getValuesDimensions(),
              (vector<uint64_t>{140, 8}));
    EXPECT_EQ(depthwise.getRaggedFeatureOutput()->getRowPartitionToken(), depthwiseInput.getRowPartitionToken());
    EXPECT_EQ(depthwise.getRaggedFeatureOutput()->getMaxValuesPerRow(), 20u);
}


TEST(Convolution1dApi, RaggedPublicLayerLowersToQualifiedCausalBackendForwardAndBackward) {
    int deviceCount = 0;
    if (cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount == 0)
        GTEST_SKIP() << "CUDA device required for ragged Convolution1d integration test.";

    constexpr uint32_t batchSize = 3;
    constexpr uint64_t maxTotalValues = 12;
    constexpr uint64_t maxValuesPerRow = 4;
    constexpr uint64_t activeValues = 9;
    constexpr uint64_t inputChannels = 4;
    constexpr uint64_t outputChannels = 4;
    constexpr uint64_t kernelWidth = 3;
    constexpr uint64_t dilation = 2;
    constexpr uint64_t groups = 2;
    constexpr float learningRate = 0.001f;
    const vector<uint64_t> offsets = {0, 4, 7, 9};

    Api::Network network("ragged_public_conv1d_forward_backward");
    Api::RaggedTensor networkInput = Api::RaggedNetworkInput::Builder()
                                         .network(network)
                                         .name("tokens")
                                         .valuesDataType(DataType::FP32)
                                         .offsetsDataType(DataType::UINT32)
                                         .trailingDimensions({inputChannels})
                                         .maxValuesPerRow(maxValuesPerRow)
                                         .build();
    Api::GradientRivet inputRivet =
        Api::GradientRivet::Builder().network(network).tensor(networkInput.getValues()).build();
    Api::RaggedTensor raggedInput(inputRivet.getFeatureOutput().value(), networkInput.getRowPartitionToken(), maxValuesPerRow);

    Api::Convolution1d conv = Api::Convolution1d::Builder()
                                  .network(network)
                                  .featureInput(raggedInput)
                                  .numOutputChannels(outputChannels)
                                  .filterWidth(kernelWidth)
                                  .groups(groups)
                                  .dilation(dilation)
                                  .causalPadding()
                                  .hasBias(true)
                                  .activation(Api::Relu::Builder().build())
                                  .build();
    ASSERT_TRUE(conv.getRaggedFeatureOutput().has_value());
    Api::GradientRivet outputRivet = Api::GradientRivet::Builder()
                                         .network(network)
                                         .tensor(conv.getRaggedFeatureOutput()->getValues())
                                         .build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(outputRivet.getFeatureOutput().value())
                                    .dataType(DataType::FP32)
                                    .build();
    std::shared_ptr<Api::Sgd> sgd = Api::Sgd::Builder()
                                        .network(network)
                                        .initialLearningRate(learningRate)
                                        .decay(0.0f)
                                        .momentum(0.0f)
                                        .build();
    (void)sgd;

    std::shared_ptr<Api::PlacedNetwork> placed = network.place(batchSize, false);
    ASSERT_NE(placed, nullptr);
    Impl::StampedNetwork &stamped = placed->getStampedNetwork(0);
    auto physicalValuesInput = stamped.getNamedInput("tokens.values");
    auto physicalOffsetsInput = stamped.getManagedPartitionOffsetsInputForTest(networkInput.getRowPartitionId());
    auto physicalConv = std::dynamic_pointer_cast<Impl::RaggedCustomLayer>(stamped.getPhysicalLayerFromApiLayer(conv.getId()));
    auto physicalOutput =
        std::dynamic_pointer_cast<Impl::NetworkOutput>(stamped.getPhysicalLayerFromApiLayer(output.getId()));
    ASSERT_NE(physicalValuesInput, nullptr);
    ASSERT_NE(physicalOffsetsInput, nullptr);
    ASSERT_NE(physicalConv, nullptr);
    ASSERT_NE(physicalOutput, nullptr);

    // The convolution's filter [C_out, C_in / groups, R], which the references read. Thirty-seconds here and sixteenths
    // for the input: exact on the TF32 tensor cores a ragged grouped convolution's GEMM by group computes FP32 on.
    vector<float> weights(outputChannels * (inputChannels / groups) * kernelWidth);
    for (uint64_t i = 0; i < weights.size(); ++i)
        weights[i] = 0.03125f * static_cast<float>(static_cast<int>(i % 9) - 4);
    // The layer holds it as that GEMM reads it: [C_in, R * m], element [ci, k * m + c] the filter's
    // [(ci / cg) * m + c, ci mod cg, k].
    const uint64_t cg = inputChannels / groups, m = outputChannels / groups;
    const auto asTheLayerHoldsIt = [&](const vector<float> &filter) {
        vector<float> held(filter.size());
        for (uint64_t ci = 0; ci < inputChannels; ++ci)
            for (uint64_t k = 0; k < kernelWidth; ++k)
                for (uint64_t c = 0; c < m; ++c)
                    held[ci * (kernelWidth * m) + k * m + c] = filter[((ci / cg) * m + c) * (cg * kernelWidth) + (ci % cg) * kernelWidth + k];
        return held;
    };
    const vector<float> biases = {0.15f, -0.10f, 0.05f, 0.20f};
    vector<float> inputValues(maxTotalValues * inputChannels, 0.0f);
    for (uint64_t row = 0; row < activeValues; ++row) {
        for (uint64_t channel = 0; channel < inputChannels; ++channel) {
            inputValues[row * inputChannels + channel] =
                0.0625f * static_cast<float>(static_cast<int>((row * 3 + channel) % 11) - 5);
        }
    }

    Stream stream = physicalConv->getStreams()[0];
    ASSERT_TRUE(physicalConv->getGradientUpdateStream().has_value());
    Stream gradientStream = physicalConv->getGradientUpdateStream().value();
    ASSERT_TRUE(conv.usesMixingGemm());
    setParameterFp32(physicalConv->getParameter("weights"), asTheLayerHoldsIt(weights), stream);
    setParameterFp32(physicalConv->getParameter("biases"), biases, stream);
    stream.synchronize();

    Impl::Tensor offsetsHost(cpuPlacement, Impl::TensorDescriptor(DataType::UINT32, {batchSize + 1}));
    auto *offsetsPtr = offsetsHost.getMemPtr<uint32_t>();
    for (uint32_t i = 0; i <= batchSize; ++i)
        offsetsPtr[i] = static_cast<uint32_t>(offsets[i]);
    physicalOffsetsInput->forwardRowPartitionOffsets(offsetsHost,
                                                     false,
                                                     Impl::RowPartitionDescriptor(
                                                         batchSize, maxTotalValues, DataType::UINT32, maxValuesPerRow),
                                                     batchSize,
                                                     std::vector<uint64_t>(offsets.begin(), offsets.end()));
    Impl::Tensor valuesHost(cpuPlacement, Impl::TensorDescriptor(DataType::FP32, {maxTotalValues, inputChannels}));
    writeCpuFp32(valuesHost, inputValues);
    physicalValuesInput->forward(valuesHost, false, batchSize);
    physicalOutput->getOutputReadyEvent().synchronize();

    vector<float> preactivation = causalConvReference(inputValues,
                                                      offsets,
                                                      weights,
                                                      maxTotalValues,
                                                      inputChannels,
                                                      outputChannels,
                                                      kernelWidth,
                                                      dilation,
                                                      groups);
    vector<float> expectedForward = preactivation;
    for (uint64_t row = 0; row < activeValues; ++row) {
        for (uint64_t channel = 0; channel < outputChannels; ++channel) {
            const uint64_t index = row * outputChannels + channel;
            preactivation[index] += biases[channel];
            expectedForward[index] = std::max(preactivation[index], 0.0f);
        }
    }
    const vector<float> actualForward = readCpuFp32(physicalOutput->getFeatureOutput().value());
    expectNearPrefix(actualForward, expectedForward, activeValues * outputChannels, 4e-4f);

    ASSERT_FALSE(physicalConv->getErrorInputs().empty());
    ASSERT_TRUE(physicalConv->getErrorInputs()[0].has_value());
    ASSERT_FALSE(physicalConv->getErrorOutputs().empty());
    ASSERT_TRUE(physicalConv->getErrorOutputs()[0].has_value());
    vector<float> upstreamDY(maxTotalValues * outputChannels, 0.0f);
    vector<float> convDY(maxTotalValues * outputChannels, 0.0f);
    for (uint64_t row = 0; row < activeValues; ++row) {
        for (uint64_t channel = 0; channel < outputChannels; ++channel) {
            const uint64_t index = row * outputChannels + channel;
            upstreamDY[index] = 0.11f * static_cast<float>(static_cast<int>((row + 2 * channel) % 7) - 3);
            convDY[index] = preactivation[index] > 0.0f ? upstreamDY[index] : 0.0f;
        }
    }

    Impl::Tensor errorInput = physicalConv->getErrorInputs()[0].value();
    Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
    writeCpuFp32(errorInputHost, upstreamDY);
    errorInput.copyFromAsync(errorInputHost, stream);
    physicalConv->backward(errorInput, batchSize);
    gradientStream.synchronize();
    stream.synchronize();

    const vector<float> expectedDX = causalConvDgradReference(convDY,
                                                              offsets,
                                                              weights,
                                                              maxTotalValues,
                                                              inputChannels,
                                                              outputChannels,
                                                              kernelWidth,
                                                              dilation,
                                                              groups);
    const vector<float> expectedDW = causalConvWgradReference(inputValues,
                                                              convDY,
                                                              offsets,
                                                              inputChannels,
                                                              outputChannels,
                                                              kernelWidth,
                                                              dilation,
                                                              groups);
    vector<float> expectedDB(outputChannels, 0.0f);
    for (uint64_t row = 0; row < activeValues; ++row)
        for (uint64_t channel = 0; channel < outputChannels; ++channel)
            expectedDB[channel] += convDY[row * outputChannels + channel];

    const vector<float> actualDX =
        readCpuFp32(copyToCpu(physicalConv->getErrorOutputs()[0].value(), stream));
    // The gradient GEMMs round what the unfold gives them to TF32's 10 bits.
    expectNearPrefix(actualDX, expectedDX, activeValues * inputChannels, 2e-3f);

    const float step = learningRate / (static_cast<float>(batchSize) * Impl::Loss::getLossScalingFactor());
    vector<float> expectedUpdatedWeights = weights;
    vector<float> expectedUpdatedBiases = biases;
    for (uint64_t i = 0; i < expectedUpdatedWeights.size(); ++i)
        expectedUpdatedWeights[i] -= step * expectedDW[i];
    for (uint64_t i = 0; i < expectedUpdatedBiases.size(); ++i)
        expectedUpdatedBiases[i] -= step * expectedDB[i];

    const vector<float> actualUpdatedWeights =
        readCpuFp32(copyToCpu(physicalConv->getParameter("weights")->getStorage().value(), gradientStream));
    const vector<float> actualUpdatedBiases =
        readCpuFp32(copyToCpu(physicalConv->getParameter("biases")->getStorage().value(), gradientStream));
    expectNearPrefix(actualUpdatedWeights, asTheLayerHoldsIt(expectedUpdatedWeights), expectedUpdatedWeights.size(), 8e-4f);
    expectNearPrefix(actualUpdatedBiases, expectedUpdatedBiases, expectedUpdatedBiases.size(), 8e-4f);
}



TEST(Convolution1dApi, RaggedSerializationRoundTripPreservesExactCapacityContract) {
    const std::string networkName = "ragged_conv1d_serialization_contract";
    std::filesystem::path archiveDir = makeUniqueConvolution1dArchiveDir(networkName);

    try {
        Api::Network network(networkName);
        Api::RaggedTensor input = Api::RaggedNetworkInput::Builder()
                                      .network(network)
                                      .name("tokens")
                                      .valuesDataType(DataType::FP32)
                                      .offsetsDataType(DataType::UINT32)
                                      .trailingDimensions({8})
                                      .maxValuesPerRow(48)
                                      .build();
        Api::Convolution1d conv = Api::Convolution1d::Builder()
                                      .network(network)
                                      .featureInput(input)
                                      .numOutputChannels(12)
                                      .filterWidth(5)
                                      .groups(4)
                                      .dilation(7)
                                      .computeDataType(DataType::TF32)
                                      .causalPadding()
                                      .hasBias(true)
                                      .activation(Api::Relu::Builder().build())
                                      .build();
        ASSERT_TRUE(conv.getRaggedFeatureOutput().has_value());
        (void)Api::RaggedNetworkOutput::Builder()
            .network(network)
            .name("output")
            .inputTensor(conv.getRaggedFeatureOutput().value())
            .build();

        const json before = conv.architectureJson();
        EXPECT_EQ(before.at("version").get<string>(), "1.0.0");
        EXPECT_TRUE(before.at("use_ragged").get<bool>());
        EXPECT_EQ(before.at("compute_data_type").get<DataType>(), DataType::TF32);
        EXPECT_EQ(before.at("row_partition").at("id").get<uint64_t>(), input.getRowPartitionToken().getId());
        EXPECT_FALSE(before.contains("ragged_input"));
        EXPECT_FALSE(before.contains("ragged_output"));

        network.save(archiveDir.string(), true);

        Api::Network loadedNetwork(networkName);
        loadedNetwork.load(archiveDir.string());
        std::shared_ptr<Api::Convolution1d> loadedConv =
            findOnlyConvolution1dTestLayerOfType<Api::Convolution1d>(loadedNetwork);
        ASSERT_NE(loadedConv, nullptr);
        ASSERT_TRUE(loadedConv->getUseRagged());
        EXPECT_EQ(loadedConv->getComputeDataType(), DataType::TF32);
        ASSERT_TRUE(loadedConv->getRaggedFeatureInput().has_value());
        ASSERT_TRUE(loadedConv->getRaggedFeatureOutput().has_value());
        EXPECT_EQ(loadedConv->getFilterWidth(), 5u);
        EXPECT_EQ(loadedConv->getDilation(), 7u);
        EXPECT_EQ(loadedConv->getGroups(), 4u);
        EXPECT_EQ(loadedConv->getPaddingMode(), Api::Convolution1dPaddingMode::CAUSAL);
        EXPECT_EQ(loadedConv->getStride(), 1u);
        EXPECT_TRUE(loadedConv->getHasBias());
        EXPECT_EQ(loadedConv->getRaggedFeatureInput()->getValuesDimensions(), (vector<uint64_t>{48, 8}));
        EXPECT_EQ(loadedConv->getRaggedFeatureOutput()->getValuesDimensions(), (vector<uint64_t>{48, 12}));
        EXPECT_EQ(loadedConv->getRaggedFeatureInput()->getRowPartitionToken(), loadedConv->getRaggedFeatureOutput()->getRowPartitionToken());
        EXPECT_EQ(loadedConv->getRaggedFeatureInput()->getValuesDimensions().front(), 48u);
        EXPECT_EQ(loadedConv->getRaggedFeatureInput()->getOffsetsDimensions(), (vector<uint64_t>{1}));
        ASSERT_TRUE(loadedConv->getRaggedFeatureInput()->hasMaxValuesPerRow());
        ASSERT_TRUE(loadedConv->getRaggedFeatureOutput()->hasMaxValuesPerRow());
        EXPECT_EQ(loadedConv->getRaggedFeatureInput()->getMaxValuesPerRow(), 48u);
        EXPECT_EQ(loadedConv->getRaggedFeatureOutput()->getMaxValuesPerRow(), 48u);

        const json after = loadedConv->architectureJson();
        EXPECT_EQ(after.at("version").get<string>(), "1.0.0");
        EXPECT_TRUE(after.at("use_ragged").get<bool>());
        EXPECT_EQ(after.at("row_partition").at("id").get<uint64_t>(),
                  loadedConv->getRaggedFeatureInput()->getRowPartitionToken().getId());
        EXPECT_EQ(after.at("inputs").at(0).at("dimensions"), json::array({48, 8}));
        EXPECT_EQ(after.at("outputs").at(0).at("dimensions"), json::array({48, 12}));
        ASSERT_FALSE(after.at("activation").is_null());
        EXPECT_EQ(after.at("activation").at("layer_type").get<string>(), "relu");
        EXPECT_EQ(after.at("parameters").at("weights").at("shape"), json::array({8, 15}));
        EXPECT_TRUE(after.at("parameters").contains("biases"));
    } catch (...) {
        std::filesystem::remove_all(archiveDir);
        throw;
    }
    std::filesystem::remove_all(archiveDir);
}


TEST(Convolution1dApi, RaggedPlacedSaveLoadRestoresStateAndTrainingExecution) {
    int deviceCount = 0;
    if (cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount == 0)
        GTEST_SKIP() << "CUDA device required for ragged Convolution1d save/load execution test.";

    constexpr uint32_t batchSize = 3;
    constexpr uint64_t maxValuesPerRow = 6;
    constexpr uint64_t maxTotalValues = batchSize * maxValuesPerRow;
    constexpr uint64_t activeValues = 12;
    constexpr uint64_t activeMaxRowLength = 5;
    constexpr uint64_t inputChannels = 4;
    constexpr uint64_t outputChannels = 6;
    constexpr uint64_t kernelWidth = 3;
    constexpr uint64_t dilation = 2;
    constexpr uint64_t groups = 2;
    const vector<uint32_t> offsets = {0, 5, 9, 12};
    const std::string networkName = "ragged_conv1d_state_round_trip";
    std::filesystem::path archiveDir = makeUniqueConvolution1dArchiveDir(networkName);

    try {
        Api::Network network(networkName);
        Api::RaggedTensor input = Api::RaggedNetworkInput::Builder()
                                      .network(network)
                                      .name("tokens")
                                      .valuesDataType(DataType::FP32)
                                      .offsetsDataType(DataType::UINT32)
                                      .trailingDimensions({inputChannels})
                                      .maxValuesPerRow(maxValuesPerRow)
                                      .build();
        Api::Convolution1d conv = Api::Convolution1d::Builder()
                                      .network(network)
                                      .featureInput(input)
                                      .numOutputChannels(outputChannels)
                                      .filterWidth(kernelWidth)
                                      .groups(groups)
                                      .dilation(dilation)
                                      .causalPadding()
                                      .hasBias(true)
                                      .activation(Api::Relu::Builder().build())
                                      .build();
        ASSERT_TRUE(conv.getRaggedFeatureOutput().has_value());
        (void)Api::RaggedNetworkOutput::Builder()
            .network(network)
            .name("output")
            .inputTensor(conv.getRaggedFeatureOutput().value())
            .build();
        (void)Api::Sgd::Builder()
            .network(network)
            .initialLearningRate(0.01f)
            .decay(0.0f)
            .momentum(0.0f)
            .build();

        std::shared_ptr<Api::PlacedNetwork> placed = network.place(batchSize, false, {0}, 1);
        ASSERT_NE(placed, nullptr);
        Impl::StampedNetwork &stamped = placed->getStampedNetwork(0);
        auto physicalConv = std::dynamic_pointer_cast<Impl::RaggedCustomLayer>(stamped.getPhysicalLayerFromApiLayer(conv.getId()));
        ASSERT_NE(physicalConv, nullptr);
        ASSERT_TRUE(physicalConv->getGradientUpdateStream().has_value());

        vector<float> weights(outputChannels * (inputChannels / groups) * kernelWidth);
        for (uint64_t i = 0; i < weights.size(); ++i)
            weights[i] = 0.03f * static_cast<float>(static_cast<int>(i % 11) - 5);
        const vector<float> biases = {0.2f, -0.1f, 0.05f, 0.12f, -0.08f, 0.17f};
        vector<float> inputValues(maxTotalValues * inputChannels, 0.0f);
        for (uint64_t row = 0; row < activeValues; ++row) {
            for (uint64_t channel = 0; channel < inputChannels; ++channel) {
                inputValues[row * inputChannels + channel] =
                    0.07f * static_cast<float>(static_cast<int>((row * 5 + channel * 3) % 13) - 6);
            }
        }

        Stream stream = physicalConv->getStreams()[0];
        setParameterFp32(physicalConv->getParameter("weights"), weights, stream);
        setParameterFp32(physicalConv->getParameter("biases"), biases, stream);
        stream.synchronize();

        const auto sourceInputs = network.getExternalRaggedNetworkInputs();
        const auto sourceOutputs = network.getExternalRaggedNetworkOutputs();
        ASSERT_EQ(sourceInputs.size(), 1u);
        ASSERT_EQ(sourceOutputs.size(), 1u);
        const vector<float> sourceForward = runRaggedConvolution1dNetworkForward(*placed,
                                                                                 sourceInputs.front(),
                                                                                 sourceOutputs.front(),
                                                                                 offsets,
                                                                                 inputValues,
                                                                                 batchSize,
                                                                                 maxTotalValues,
                                                                                 maxValuesPerRow,
                                                                                 activeValues,
                                                                                 activeMaxRowLength,
                                                                                 inputChannels);
        ASSERT_EQ(sourceForward.size(), maxTotalValues * outputChannels);

        placed->save(archiveDir.string(), true, false);

        Api::Network loadedNetwork(networkName);
        loadedNetwork.load(archiveDir.string());
        std::shared_ptr<Api::Convolution1d> loadedConv =
            findOnlyConvolution1dTestLayerOfType<Api::Convolution1d>(loadedNetwork);
        ASSERT_NE(loadedConv, nullptr);
        ASSERT_TRUE(loadedConv->getUseRagged());
        ASSERT_TRUE(loadedConv->getRaggedFeatureInput().has_value());
        ASSERT_TRUE(loadedConv->getRaggedFeatureOutput().has_value());
        EXPECT_EQ(loadedConv->getRaggedFeatureInput()->getRowPartitionToken(), loadedConv->getRaggedFeatureOutput()->getRowPartitionToken());
        EXPECT_EQ(loadedConv->getRaggedFeatureInput()->getMaxValuesPerRow(), maxValuesPerRow);
        EXPECT_EQ(loadedConv->getRaggedFeatureOutput()->getMaxValuesPerRow(), maxValuesPerRow);

        std::shared_ptr<Api::PlacedNetwork> loadedPlaced = loadedNetwork.place(batchSize, false, {0}, 1);
        ASSERT_NE(loadedPlaced, nullptr);
        Impl::StampedNetwork &loadedStamped = loadedPlaced->getStampedNetwork(0);
        auto loadedPhysicalConv =
            std::dynamic_pointer_cast<Impl::RaggedCustomLayer>(loadedStamped.getPhysicalLayerFromApiLayer(loadedConv->getId()));
        ASSERT_NE(loadedPhysicalConv, nullptr);
        ASSERT_TRUE(loadedPhysicalConv->getGradientUpdateStream().has_value());
        Stream loadedStream = loadedPhysicalConv->getStreams()[0];
        const vector<float> loadedWeights =
            readCpuFp32(copyToCpu(loadedPhysicalConv->getParameter("weights")->getStorage().value(), loadedStream));
        const vector<float> loadedBiases =
            readCpuFp32(copyToCpu(loadedPhysicalConv->getParameter("biases")->getStorage().value(), loadedStream));
        expectNearPrefix(loadedWeights, weights, weights.size(), 0.0f);
        expectNearPrefix(loadedBiases, biases, biases.size(), 0.0f);

        const auto loadedInputs = loadedNetwork.getExternalRaggedNetworkInputs();
        const auto loadedOutputs = loadedNetwork.getExternalRaggedNetworkOutputs();
        ASSERT_EQ(loadedInputs.size(), 1u);
        ASSERT_EQ(loadedOutputs.size(), 1u);
        ASSERT_TRUE(loadedInputs.front().raggedTensor.hasMaxValuesPerRow());
        ASSERT_TRUE(loadedOutputs.front().raggedTensor.hasMaxValuesPerRow());
        EXPECT_EQ(loadedInputs.front().raggedTensor.getMaxValuesPerRow(), maxValuesPerRow);
        EXPECT_EQ(loadedOutputs.front().raggedTensor.getMaxValuesPerRow(), maxValuesPerRow);

        const vector<float> loadedForward = runRaggedConvolution1dNetworkForward(*loadedPlaced,
                                                                                 loadedInputs.front(),
                                                                                 loadedOutputs.front(),
                                                                                 offsets,
                                                                                 inputValues,
                                                                                 batchSize,
                                                                                 maxTotalValues,
                                                                                 maxValuesPerRow,
                                                                                 activeValues,
                                                                                 activeMaxRowLength,
                                                                                 inputChannels);
        ASSERT_EQ(loadedForward.size(), sourceForward.size());
        expectNearPrefix(loadedForward, sourceForward, activeValues * outputChannels, 5e-4f);
    } catch (...) {
        std::filesystem::remove_all(archiveDir);
        throw;
    }
    std::filesystem::remove_all(archiveDir);
}

TEST(Convolution1dApi, SerializationContractRejectsPreviousConvolutionVersion) {
    Api::Network network("conv1d_no_legacy_serialization");
    json payload{{"version", "2.0.0"}};
    std::shared_ptr<thor_file::TarReader> archiveReader;
    EXPECT_THROW(Api::Convolution1d::deserialize(archiveReader, payload, &network), std::runtime_error);
}

namespace {

double geluValue(double z) { return 0.5 * z * (1.0 + std::erf(z / std::sqrt(2.0))); }
double geluDerivative(double z) { return 0.5 * (1.0 + std::erf(z / std::sqrt(2.0))) + z * std::exp(-0.5 * z * z) / std::sqrt(2.0 * M_PI); }
// Swish, the convolution layers' default: z * s(z) with s the logistic function.
double swishValue(double z) { return z / (1.0 + std::exp(-z)); }
double swishDerivative(double z) {
    const double s = 1.0 / (1.0 + std::exp(-z));
    return s * (1.0 + z * (1.0 - s));
}

vector<float> rampValues(uint64_t count, float scale, uint64_t period, uint64_t phase) {
    vector<float> values(count);
    for (uint64_t i = 0; i < count; ++i)
        values[i] = scale * static_cast<float>(static_cast<int64_t>((i * 7 + phase) % period) - static_cast<int64_t>(period / 2));
    return values;
}

// One training step of a depthwise convolution with bias and GELU: the forward values, dX, and the weights and biases
// after one SGD step. Each row is one sequence: dense rows are the n of [N, W, C]; ragged rows are the rows of the
// partition (both channels last). `position` maps (row, output index, tap) to the input index or -1.
struct DepthwiseStepReference {
    vector<float> y, dx, dw, db;
};

DepthwiseStepReference depthwiseGeluReference(const vector<float> &x,
                                              const vector<float> &w,
                                              const vector<float> &b,
                                              const vector<float> &dy,
                                              uint64_t channels,
                                              uint64_t kernelWidth,
                                              uint64_t xSize,
                                              uint64_t ySize,
                                              const std::function<void(const std::function<void(uint64_t, uint64_t, const vector<int64_t> &)> &)> &forEachOutput) {
    vector<double> y(ySize, 0.0), dx(xSize, 0.0), dw(channels * kernelWidth, 0.0), db(channels, 0.0);
    // forEachOutput calls back (output index, channel, input index per tap or -1).
    forEachOutput([&](uint64_t out, uint64_t c, const vector<int64_t> &taps) {
        double z = b[c];
        for (uint64_t k = 0; k < kernelWidth; ++k)
            if (taps[k] >= 0)
                z += static_cast<double>(w[c * kernelWidth + k]) * x[taps[k]];
        y[out] = geluValue(z);
        const double dz = dy[out] * geluDerivative(z);
        db[c] += dz;
        for (uint64_t k = 0; k < kernelWidth; ++k) {
            if (taps[k] < 0)
                continue;
            dw[c * kernelWidth + k] += dz * x[taps[k]];
            dx[taps[k]] += dz * w[c * kernelWidth + k];
        }
    });
    return {vector<float>(y.begin(), y.end()), vector<float>(dx.begin(), dx.end()), vector<float>(dw.begin(), dw.end()),
            vector<float>(db.begin(), db.end())};
}

// `relative` is of the step. An FP32 convolution on cuDNN may compute on TF32 tensor cores, which the looser pair the
// cuDNN cases pass allows for.
void expectSgdStep(const vector<float> &actual,
                   const vector<float> &before,
                   const vector<float> &gradient,
                   float step,
                   const char *what,
                   float relative = 1e-4f,
                   float absolute = 1e-6f) {
    ASSERT_EQ(actual.size(), before.size()) << what;
    for (size_t i = 0; i < before.size(); ++i)
        EXPECT_NEAR(actual[i], before[i] - step * gradient[i], absolute + relative * std::fabs(step * gradient[i])) << what << " " << i;
}

}  // namespace

TEST(Convolution1dApi, RuleTSendsDepthwiseConvolutionsToTheDirectKernel) {
    auto dense = [](uint64_t channels, uint64_t outputs, uint64_t groups, uint32_t filterWidth, auto configure) {
        Api::Network network("conv1d_rule_t");
        Api::NetworkInput input =
            Api::NetworkInput::Builder().network(network).name("input").dimensions({160, channels}).dataType(DataType::BF16).build();
        Api::Convolution1d::Builder builder;
        builder.network(network)
            .featureInput(input.getFeatureOutput().value())
            .numOutputChannels(outputs)
            .filterWidth(filterWidth)
            .groups(groups)
            .hasBias(true);
        configure(builder);  // sets the padding
        return builder.build().usesDirectKernel();
    };
    const auto keep = [](Api::Convolution1d::Builder &b) { b.causalPadding(); };
    const uint32_t widest = ThorImplementation::DirectConv1d::kMaxWideKernelWidth;
    const uint32_t unkept = ThorImplementation::DirectConv1d::kChannelsLastUnkeptMaxTaps;
    // Dense: depthwise at stride 1 with a padding that keeps the width, to the wide kernels' limit.
    EXPECT_TRUE(dense(8, 8, 8, 4, keep));                                                   // Swish, the default
    EXPECT_TRUE(dense(8, 8, 8, 4, [](auto &b) { b.causalPadding().noActivation(); }));
    EXPECT_TRUE(dense(8, 8, 8, 4, [](auto &b) { b.causalPadding().activation(Api::Gelu::Builder().build()); }));
    EXPECT_TRUE(dense(8, 8, 8, 4, [](auto &b) { b.causalPadding().activation(Api::Relu::Builder().build()); }));
    EXPECT_TRUE(dense(8, 8, 8, 4, [](auto &b) { b.causalPadding().noActivation().epilogue(Api::Convolution1d::epilogueInput().relu()); }));
    EXPECT_TRUE(dense(8, 8, 8, 3, [](auto &b) { b.dilation(3).samePadding(); }));
    EXPECT_TRUE(dense(8, 8, 8, 64, keep));
    EXPECT_TRUE(dense(8, 8, 8, 65, keep));                                                  // the wide kernels
    EXPECT_TRUE(dense(8, 8, 8, widest, keep));
    EXPECT_FALSE(dense(8, 8, 8, widest + 1, keep));                                         // wider than the kernels take
    EXPECT_FALSE(dense(8, 8, 8, 4, [](auto &b) { b.causalPadding().activation(Api::Softmax::Builder().build()); }));  // not pointwise
    // Dense at a stride or with a width that changes: the dense kernels, up to the taps their backward holds and where
    // the stride and the dilation share no factor.
    EXPECT_TRUE(dense(8, 8, 8, 3, [](auto &b) { b.stride(2).dilation(3).samePadding(); }));
    EXPECT_TRUE(dense(8, 8, 8, 4, [](auto &b) { b.stride(2).causalPadding(); }));
    EXPECT_TRUE(dense(8, 8, 8, 4, [](auto &b) { b.validPadding(); }));                      // the rows shorten
    EXPECT_TRUE(dense(8, 8, 8, 4, [](auto &b) { b.padding(3, 1); }));                       // one value longer
    EXPECT_TRUE(dense(8, 8, 8, 4, [](auto &b) { b.padding(1, 1); }));                       // one value shorter
    EXPECT_TRUE(dense(8, 8, 8, unkept, [](auto &b) { b.stride(3).validPadding(); }));
    EXPECT_FALSE(dense(8, 8, 8, unkept + 1, [](auto &b) { b.validPadding(); }));            // wider than the dense backward holds: cuDNN's
    EXPECT_FALSE(dense(8, 8, 8, unkept + 1, [](auto &b) { b.stride(2).samePadding(); }));
    EXPECT_FALSE(dense(8, 8, 8, 3, [](auto &b) { b.stride(2).dilation(2).samePadding(); }));  // a common factor: cuDNN's
    EXPECT_FALSE(dense(8, 8, 8, 3, [](auto &b) { b.stride(6).dilation(4).validPadding(); }));
    EXPECT_FALSE(dense(8, 8, 8, 4, [](auto &b) { b.padding(4, 0); }));                      // padding past the filter's reach
    EXPECT_FALSE(dense(8, 8, 8, 4, [](auto &b) { b.padding(1, 5); }));
    // Every other group count is cuDNN's.
    EXPECT_FALSE(dense(8, 8, 4, 4, keep));                                                  // 2 in, 2 out a group
    EXPECT_FALSE(dense(8, 8, 2, 3, keep));                                                  // 4 in, 4 out
    EXPECT_FALSE(dense(8, 16, 8, 4, keep));                                                 // a depth multiplier: 1 in, 2 out
    EXPECT_FALSE(dense(8, 2, 2, 3, keep));                                                  // a reduction: 4 in, 1 out
    EXPECT_FALSE(dense(8, 8, 1, 3, keep));                                                  // channel mixing
    EXPECT_FALSE(dense(16, 16, 1, 1, keep));

    auto ragged = [](uint64_t outputs, uint64_t groups, auto configure) {
        Api::Network network("ragged_conv1d_rule_t");
        Api::RaggedTensor input = Api::RaggedNetworkInput::Builder()
                                      .network(network)
                                      .name("tokens")
                                      .valuesDataType(DataType::FP16)
                                      .offsetsDataType(DataType::UINT32)
                                      .trailingDimensions({8})
                                      .maxValuesPerRow(16)
                                      .build();
        Api::Convolution1d::Builder builder;
        builder.network(network).featureInput(input).numOutputChannels(outputs).filterWidth(4).dilation(3).groups(groups);
        configure(builder);
        return builder.build();
    };
    EXPECT_TRUE(ragged(8, 8, [](auto &b) { b.causalPadding(); }).usesDirectKernel());
    EXPECT_FALSE(ragged(8, 4, [](auto &b) { b.causalPadding(); }).usesDirectKernel());  // the ragged kernels are depthwise
    const Api::Convolution1d same = ragged(8, 8, [](auto &b) { b.samePadding(); });
    EXPECT_TRUE(same.usesDirectKernel());
    EXPECT_EQ(same.getPaddingMode(), Api::Convolution1dPaddingMode::SAME_UPPER);
    EXPECT_EQ(same.getPaddingLeft(), 4u);  // 3 * (4 - 1) = 9 zeros: 4 before, 5 after
    EXPECT_EQ(same.getPaddingRight(), 5u);
    EXPECT_EQ(same.getRaggedFeatureOutput()->getValuesDimensions(), (vector<uint64_t>{16, 8}));
    // Grouped but not depthwise: same padding on the GEMM by group and fold.
    const Api::Convolution1d sameGrouped = ragged(8, 4, [](auto &b) { b.samePadding(); });
    EXPECT_FALSE(sameGrouped.usesDirectKernel());
    EXPECT_TRUE(sameGrouped.usesMixingGemm());
    EXPECT_EQ(sameGrouped.getPaddingLeft(), 4u);
    EXPECT_EQ(sameGrouped.getPaddingRight(), 5u);
}

TEST(Convolution1dApi, DenseDepthwiseTrainsOnTheDirectKernelOrTheLibrary) {
    int deviceCount = 0;
    if (cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount == 0)
        GTEST_SKIP() << "CUDA device required.";

    constexpr uint32_t batchSize = 3;
    constexpr uint64_t channels = 8, width = 37, kernelWidth = 4;
    constexpr float learningRate = 0.01f;
    // Stride 1 keeping the width runs on the direct kernels, and so does a stride or a padding that changes the width
    // where the stride and the dilation share no factor; where they share one, the faster of the N-d direct kernels
    // and cuDNN, timed when the layer is placed (checked to TF32 accuracy, cuDNN's).
    struct Case {
        const char *name;
        uint32_t stride, dilation;
        Api::Convolution1dPaddingMode mode;
        bool direct;
    };
    for (const Case &geometry : {Case{"causal", 1, 1, Api::Convolution1dPaddingMode::CAUSAL, true},
                                 Case{"same dilation 2", 1, 2, Api::Convolution1dPaddingMode::SAME_UPPER, true},
                                 Case{"valid stride 2", 2, 1, Api::Convolution1dPaddingMode::VALID, true},
                                 Case{"valid", 1, 1, Api::Convolution1dPaddingMode::VALID, true},
                                 Case{"same stride 2", 2, 1, Api::Convolution1dPaddingMode::SAME_UPPER, true},
                                 Case{"causal stride 3 dilation 2", 3, 2, Api::Convolution1dPaddingMode::CAUSAL, true},
                                 Case{"valid stride 2 dilation 2", 2, 2, Api::Convolution1dPaddingMode::VALID, false}}) {
        SCOPED_TRACE(geometry.name);
        const float tolerance = geometry.direct ? 2e-5f : 2e-3f;
        Api::Network network(string("dense_depthwise_") + geometry.name);
        Api::NetworkInput networkInput =
            Api::NetworkInput::Builder().network(network).name("input").dimensions({width, channels}).dataType(DataType::FP32).build();
        Api::GradientRivet inputRivet =
            Api::GradientRivet::Builder().network(network).tensor(networkInput.getFeatureOutput().value()).build();
        Api::Convolution1d::Builder builder;
        builder.network(network)
            .featureInput(inputRivet.getFeatureOutput().value())
            .numOutputChannels(channels)
            .filterWidth(kernelWidth)
            .groups(channels)
            .stride(geometry.stride)
            .dilation(geometry.dilation)
            .hasBias(true)
            .activation(Api::Gelu::Builder().build());  // the references below are GELU's
        if (geometry.mode == Api::Convolution1dPaddingMode::CAUSAL)
            builder.causalPadding();
        else if (geometry.mode == Api::Convolution1dPaddingMode::SAME_UPPER)
            builder.samePadding();
        else
            builder.validPadding();
        Api::Convolution1d conv = builder.build();
        ASSERT_EQ(conv.usesDirectKernel(), geometry.direct);
        if (Impl::convNdLayerKernels() == Impl::ConvNdLayerKernels::RULE)
            EXPECT_EQ(conv.contestsDirectKernel(), !geometry.direct);
        ASSERT_EQ(conv.getWeightsShape(), (vector<uint64_t>{channels, kernelWidth, 1}));
        Api::GradientRivet outputRivet =
            Api::GradientRivet::Builder().network(network).tensor(conv.getFeatureOutput().value()).build();
        Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                        .network(network)
                                        .name("output")
                                        .inputTensor(outputRivet.getFeatureOutput().value())
                                        .dataType(DataType::FP32)
                                        .build();
        (void)Api::Sgd::Builder().network(network).initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();

        std::shared_ptr<Api::PlacedNetwork> placed = network.place(batchSize, false);
        ASSERT_NE(placed, nullptr);
        Impl::StampedNetwork &stamped = placed->getStampedNetwork(0);
        auto physicalInput = stamped.getNamedInput("input");
        auto physicalConv = stamped.getPhysicalLayerFromApiLayer(conv.getId());
        auto physicalOutput = std::dynamic_pointer_cast<Impl::NetworkOutput>(stamped.getPhysicalLayerFromApiLayer(output.getId()));
        ASSERT_NE(physicalInput, nullptr);
        ASSERT_NE(physicalConv, nullptr);
        ASSERT_NE(physicalOutput, nullptr);
        auto trainable = std::dynamic_pointer_cast<Impl::TrainableLayer>(physicalConv);
        ASSERT_NE(trainable, nullptr);

        const uint64_t outputWidth = conv.getFeatureOutput().value().getDimensions()[0];
        ASSERT_EQ(conv.getFeatureOutput().value().getDimensions()[1], channels);
        const vector<float> weights = rampValues(channels * kernelWidth, 0.07f, 9, 1);  // [C, R, 1]
        const vector<float> biases = rampValues(channels, 0.05f, 5, 2);
        const vector<float> x = rampValues(batchSize * width * channels, 0.09f, 13, 3);
        const vector<float> dy = rampValues(batchSize * outputWidth * channels, 0.06f, 11, 4);

        Stream stream = trainable->getStreams()[0];
        ASSERT_TRUE(trainable->getGradientUpdateStream().has_value());
        Stream gradientStream = trainable->getGradientUpdateStream().value();
        setParameterFp32(trainable->getParameter("weights"), weights, stream);
        setParameterFp32(trainable->getParameter("biases"), biases, stream);
        stream.synchronize();

        Impl::Tensor xHost(cpuPlacement, Impl::TensorDescriptor(DataType::FP32, {batchSize, width, channels}));
        writeCpuFp32(xHost, x);
        physicalInput->forward(xHost, false, batchSize);
        physicalOutput->getOutputReadyEvent().synchronize();

        const ThorImplementation::ConvolutionSpatial1d spatial = ThorImplementation::ConvolutionSpatial1d::explicitPadding(
            conv.getPaddingLeft(), conv.getPaddingRight(), geometry.stride, geometry.dilation);
        const DepthwiseStepReference expected = depthwiseGeluReference(
            x, weights, biases, dy, channels, kernelWidth, x.size(), dy.size(), [&](const auto &visit) {
                vector<int64_t> taps(kernelWidth);
                for (uint64_t n = 0; n < batchSize; ++n) {
                    for (uint64_t c = 0; c < channels; ++c) {
                        for (uint64_t o = 0; o < outputWidth; ++o) {
                            for (uint64_t k = 0; k < kernelWidth; ++k) {
                                const int64_t p = static_cast<int64_t>(o * spatial.stride) - spatial.pre_padding +
                                                  static_cast<int64_t>(k * spatial.dilation);
                                taps[k] = p >= 0 && p < static_cast<int64_t>(width) ? static_cast<int64_t>((n * width + p) * channels + c) : -1;
                            }
                            visit((n * outputWidth + o) * channels + c, c, taps);
                        }
                    }
                }
            });
        expectNearPrefix(readCpuFp32(physicalOutput->getFeatureOutput().value()), expected.y, expected.y.size(), tolerance);

        Impl::Tensor errorInput = trainable->getErrorInputs()[0].value();
        Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
        writeCpuFp32(errorInputHost, dy);
        errorInput.copyFromAsync(errorInputHost, stream);
        trainable->backward(errorInput, batchSize);
        gradientStream.synchronize();
        stream.synchronize();

        expectNearPrefix(readCpuFp32(copyToCpu(trainable->getErrorOutputs()[0].value(), stream)), expected.dx, expected.dx.size(), tolerance);
        const float step = learningRate / (static_cast<float>(batchSize) * Impl::Loss::getLossScalingFactor());
        const float relative = geometry.direct ? 1e-4f : 4e-3f, absolute = geometry.direct ? 1e-6f : 3e-5f;
        expectSgdStep(readCpuFp32(copyToCpu(trainable->getParameter("weights")->getStorage().value(), gradientStream)),
                      weights, expected.dw, step, "weights", relative, absolute);
        expectSgdStep(readCpuFp32(copyToCpu(trainable->getParameter("biases")->getStorage().value(), gradientStream)),
                      biases, expected.db, step, "biases", relative, absolute);
    }
}

// benchmarks/ConvolutionProductionBenchmark.cpp times the plans a placed layer stamped, replayed on their stamping
// streams (CustomLayer::stampedPlansForDiagnostics). Those must be the plans the layer runs: replayed, they reproduce
// the layer's own forward output and input gradient bit for bit.
TEST(Convolution1dApi, TheStampedPlansAreTheOnesTheLayerRuns) {
    int deviceCount = 0;
    if (cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount == 0)
        GTEST_SKIP() << "CUDA device required.";

    constexpr uint32_t batchSize = 3;
    constexpr uint64_t channels = 8, width = 37, kernelWidth = 4;
    Api::Network network("conv1d_stamped_plans_for_diagnostics");
    Api::NetworkInput networkInput =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({width, channels}).dataType(DataType::FP32).build();
    Api::GradientRivet inputRivet = Api::GradientRivet::Builder().network(network).tensor(networkInput.getFeatureOutput().value()).build();
    Api::Convolution1d conv = Api::Convolution1d::Builder()
                                  .network(network)
                                  .featureInput(inputRivet.getFeatureOutput().value())
                                  .numOutputChannels(channels)
                                  .filterWidth(kernelWidth)
                                  .groups(channels)
                                  .causalPadding()
                                  .hasBias(true)
                                  // Biases away from zero: the tiny learning rate below leaves a parameter as it is
                                  // only where the step is under half its ulp, and a zero bias has no such ulp (a
                                  // zero default bias moved to about 1e-21, and the replay differed by that).
                                  .biasInitializer(Api::Glorot::Builder().build())
                                  .build();
    ASSERT_TRUE(conv.usesDirectKernel());
    Api::GradientRivet outputRivet = Api::GradientRivet::Builder().network(network).tensor(conv.getFeatureOutput().value()).build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(outputRivet.getFeatureOutput().value())
                                    .dataType(DataType::FP32)
                                    .build();
    // A learning rate that leaves the weights and biases as they are (none of them is zero), so the backward can be
    // replayed after the layer's.
    (void)Api::Sgd::Builder().network(network).initialLearningRate(1e-20f).decay(0.0f).momentum(0.0f).build();

    std::shared_ptr<Api::PlacedNetwork> placed = network.place(batchSize, false);
    ASSERT_NE(placed, nullptr);
    Impl::StampedNetwork &stamped = placed->getStampedNetwork(0);
    auto physicalInput = stamped.getNamedInput("input");
    auto physicalConv = std::dynamic_pointer_cast<Impl::CustomLayer>(stamped.getPhysicalLayerFromApiLayer(conv.getId()));
    auto physicalOutput = std::dynamic_pointer_cast<Impl::NetworkOutput>(stamped.getPhysicalLayerFromApiLayer(output.getId()));
    ASSERT_NE(physicalInput, nullptr);
    ASSERT_NE(physicalConv, nullptr);
    ASSERT_NE(physicalOutput, nullptr);

    Stream stream = physicalConv->getStreams()[0];
    Impl::Tensor xHost(cpuPlacement, Impl::TensorDescriptor(DataType::FP32, {batchSize, width, channels}));
    writeCpuFp32(xHost, rampValues(batchSize * channels * width, 0.09f, 13, 3));
    physicalInput->forward(xHost, false, batchSize);
    physicalOutput->getOutputReadyEvent().synchronize();
    const vector<float> y = readCpuFp32(copyToCpu(physicalConv->getFeatureOutputs()[0].value(), stream));

    Impl::Tensor errorInput = physicalConv->getErrorInputs()[0].value();
    Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
    writeCpuFp32(errorInputHost, rampValues(batchSize * channels * width, 0.06f, 11, 4));
    errorInput.copyFromAsync(errorInputHost, stream);
    physicalConv->backward(errorInput, batchSize);
    if (physicalConv->getGradientUpdateStream().has_value())
        physicalConv->getGradientUpdateStream().value().synchronize();
    stream.synchronize();
    const vector<float> dx = readCpuFp32(copyToCpu(physicalConv->getErrorOutputs()[0].value(), stream));

    const Impl::CustomLayer::StampedPlansForDiagnostics plans = physicalConv->stampedPlansForDiagnostics();
    ASSERT_NE(plans.forward, nullptr);
    ASSERT_NE(plans.backward, nullptr);
    EXPECT_FALSE(plans.forward->stageKindNames().empty());
    EXPECT_FALSE(plans.backward->stageKindNames().empty());

    // Overwrite both results, replay, and get them back.
    Stream forwardStream = plans.forward->stampingStream();
    physicalConv->getFeatureOutputs()[0].value().memsetAsync(forwardStream, 0);
    plans.forward->runOn(forwardStream);
    forwardStream.synchronize();
    EXPECT_EQ(readCpuFp32(copyToCpu(physicalConv->getFeatureOutputs()[0].value(), stream)), y);

    Stream backwardStream = plans.backward->stampingStream();
    physicalConv->getErrorOutputs()[0].value().memsetAsync(backwardStream, 0);
    if (plans.backward_runtime_scalars.empty())
        plans.backward->runOn(backwardStream);
    else
        plans.backward->runOn(backwardStream, plans.backward_runtime_scalars);
    backwardStream.synchronize();
    EXPECT_EQ(readCpuFp32(copyToCpu(physicalConv->getErrorOutputs()[0].value(), stream)), dx);
}

TEST(Convolution1dApi, RaggedDepthwiseCausalAndSameTrainOnTheDirectKernel) {
    int deviceCount = 0;
    if (cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount == 0)
        GTEST_SKIP() << "CUDA device required.";

    constexpr uint32_t batchSize = 3;
    constexpr uint64_t maxValuesPerRow = 8, maxTotalValues = batchSize * maxValuesPerRow;
    constexpr uint64_t channels = 8, kernelWidth = 3, dilation = 2;
    constexpr float learningRate = 0.01f;
    const vector<uint64_t> offsets = {0, 6, 6, 13};  // an empty row, and rows shorter than the receptive field's 5
    const uint64_t activeValues = offsets.back();

    for (const bool same : {false, true}) {
        SCOPED_TRACE(same ? "same" : "causal");
        Api::Network network(same ? "ragged_depthwise_direct_same" : "ragged_depthwise_direct_causal");
        Api::RaggedTensor networkInput = Api::RaggedNetworkInput::Builder()
                                             .network(network)
                                             .name("tokens")
                                             .valuesDataType(DataType::FP32)
                                             .offsetsDataType(DataType::UINT32)
                                             .trailingDimensions({channels})
                                             .maxValuesPerRow(maxValuesPerRow)
                                             .build();
        Api::GradientRivet inputRivet = Api::GradientRivet::Builder().network(network).tensor(networkInput.getValues()).build();
        Api::RaggedTensor raggedInput(inputRivet.getFeatureOutput().value(), networkInput.getRowPartitionToken(), maxValuesPerRow);
        Api::Convolution1d::Builder builder;
        builder.network(network)
            .featureInput(raggedInput)
            .numOutputChannels(channels)
            .filterWidth(kernelWidth)
            .groups(channels)
            .dilation(dilation)
            .hasBias(true)
            .activation(Api::Gelu::Builder().build());  // the references below are GELU's
        if (same)
            builder.samePadding();
        else
            builder.causalPadding();
        Api::Convolution1d conv = builder.build();
        ASSERT_TRUE(conv.usesDirectKernel());
        const int64_t pre = conv.getPaddingLeft();
        EXPECT_EQ(pre, same ? 2 : 4);
        Api::GradientRivet outputRivet =
            Api::GradientRivet::Builder().network(network).tensor(conv.getRaggedFeatureOutput()->getValues()).build();
        Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                        .network(network)
                                        .name("output")
                                        .inputTensor(outputRivet.getFeatureOutput().value())
                                        .dataType(DataType::FP32)
                                        .build();
        (void)Api::Sgd::Builder().network(network).initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();

        std::shared_ptr<Api::PlacedNetwork> placed = network.place(batchSize, false);
        ASSERT_NE(placed, nullptr);
        Impl::StampedNetwork &stamped = placed->getStampedNetwork(0);
        auto physicalValuesInput = stamped.getNamedInput("tokens.values");
        auto physicalOffsetsInput = stamped.getManagedPartitionOffsetsInputForTest(networkInput.getRowPartitionId());
        auto physicalConv = std::dynamic_pointer_cast<Impl::RaggedCustomLayer>(stamped.getPhysicalLayerFromApiLayer(conv.getId()));
        auto physicalOutput = std::dynamic_pointer_cast<Impl::NetworkOutput>(stamped.getPhysicalLayerFromApiLayer(output.getId()));
        ASSERT_NE(physicalValuesInput, nullptr);
        ASSERT_NE(physicalOffsetsInput, nullptr);
        ASSERT_NE(physicalConv, nullptr);
        ASSERT_NE(physicalOutput, nullptr);

        const vector<float> weights = rampValues(channels * kernelWidth, 0.07f, 9, 1);
        const vector<float> biases = rampValues(channels, 0.05f, 5, 2);
        vector<float> x = rampValues(maxTotalValues * channels, 0.09f, 13, 3);
        vector<float> dy = rampValues(maxTotalValues * channels, 0.06f, 11, 4);
        for (uint64_t i = activeValues * channels; i < x.size(); ++i)
            x[i] = dy[i] = std::numeric_limits<float>::quiet_NaN();  // never read into a result

        Stream stream = physicalConv->getStreams()[0];
        ASSERT_TRUE(physicalConv->getGradientUpdateStream().has_value());
        Stream gradientStream = physicalConv->getGradientUpdateStream().value();
        setParameterFp32(physicalConv->getParameter("weights"), weights, stream);
        setParameterFp32(physicalConv->getParameter("biases"), biases, stream);
        stream.synchronize();

        Impl::Tensor offsetsHost(cpuPlacement, Impl::TensorDescriptor(DataType::UINT32, {batchSize + 1}));
        for (uint32_t i = 0; i <= batchSize; ++i)
            offsetsHost.getMemPtr<uint32_t>()[i] = static_cast<uint32_t>(offsets[i]);
        physicalOffsetsInput->forwardRowPartitionOffsets(offsetsHost,
                                                         false,
                                                         Impl::RowPartitionDescriptor(batchSize, maxTotalValues, DataType::UINT32, maxValuesPerRow),
                                                         batchSize,
                                                         offsets);
        Impl::Tensor valuesHost(cpuPlacement, Impl::TensorDescriptor(DataType::FP32, {maxTotalValues, channels}));
        writeCpuFp32(valuesHost, x);
        physicalValuesInput->forward(valuesHost, false, batchSize);
        physicalOutput->getOutputReadyEvent().synchronize();

        const DepthwiseStepReference expected = depthwiseGeluReference(
            x, weights, biases, dy, channels, kernelWidth, activeValues * channels, activeValues * channels, [&](const auto &visit) {
                vector<int64_t> taps(kernelWidth);
                for (size_t row = 0; row + 1 < offsets.size(); ++row) {
                    const int64_t begin = static_cast<int64_t>(offsets[row]), end = static_cast<int64_t>(offsets[row + 1]);
                    for (int64_t t = begin; t < end; ++t) {
                        for (uint64_t c = 0; c < channels; ++c) {
                            for (uint64_t k = 0; k < kernelWidth; ++k) {
                                const int64_t p = t - pre + static_cast<int64_t>(k * dilation);
                                taps[k] = p >= begin && p < end ? p * static_cast<int64_t>(channels) + static_cast<int64_t>(c) : -1;
                            }
                            visit(static_cast<uint64_t>(t) * channels + c, c, taps);
                        }
                    }
                }
            });
        expectNearPrefix(readCpuFp32(physicalOutput->getFeatureOutput().value()), expected.y, expected.y.size(), 2e-5f);

        Impl::Tensor errorInput = physicalConv->getErrorInputs()[0].value();
        Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
        writeCpuFp32(errorInputHost, dy);
        errorInput.copyFromAsync(errorInputHost, stream);
        physicalConv->backward(errorInput, batchSize);
        gradientStream.synchronize();
        stream.synchronize();

        expectNearPrefix(readCpuFp32(copyToCpu(physicalConv->getErrorOutputs()[0].value(), stream)), expected.dx, expected.dx.size(), 2e-5f);
        const float step = learningRate / (static_cast<float>(batchSize) * Impl::Loss::getLossScalingFactor());
        expectSgdStep(readCpuFp32(copyToCpu(physicalConv->getParameter("weights")->getStorage().value(), gradientStream)),
                      weights, expected.dw, step, "weights");
        expectSgdStep(readCpuFp32(copyToCpu(physicalConv->getParameter("biases")->getStorage().value(), gradientStream)),
                      biases, expected.db, step, "biases");
    }
}

TEST(Convolution1dApi, RaggedSamePaddingIsRecordedInTheArchitecture) {
    Api::Network network("ragged_conv1d_same_round_trip");
    Api::RaggedTensor input = Api::RaggedNetworkInput::Builder()
                                  .network(network)
                                  .name("tokens")
                                  .valuesDataType(DataType::BF16)
                                  .offsetsDataType(DataType::UINT32)
                                  .trailingDimensions({16})
                                  .maxValuesPerRow(32)
                                  .build();
    Api::Convolution1d conv = Api::Convolution1d::Builder()
                                  .network(network)
                                  .featureInput(input)
                                  .numOutputChannels(16)
                                  .filterWidth(4)
                                  .groups(16)
                                  .samePadding()
                                  .build();
    const json arch = conv.architectureJson();
    EXPECT_EQ(arch.at("padding_mode").get<string>(), "same_upper");
    EXPECT_EQ(arch.at("padding_left").get<int32_t>(), 1);
    EXPECT_EQ(arch.at("padding_right").get<int32_t>(), 2);
    EXPECT_TRUE(arch.at("use_ragged").get<bool>());
}

namespace {

// Dense convolutions that are not the 1-d direct kernels' (groups of several channels, channel mixing, a stride),
// channels last: x [N, W, C], weights [K, R, C / groups], y [N, W_out, K]. One step of SGD against the definition, with
// what the layer ran on read off its plans' stages. Groups of up to 16 input and 16 output channels are the N-d direct
// kernels' or cuDNN's (DIRECT_CONVND at rank 1 against Expression::conv1d), by the layers' setting:
//   CUDNN   the library, whatever the kernels cover;
//   DIRECT  the kernels, forward and backward;
//   MIXED   cuDNN's forward and the kernels' backward;
//   RULE    the layer's own: each direction on the faster of the two, timed when the layer is placed.
// A convolution of more channels a group is cuDNN's under every one of them. Checked to TF32 accuracy, cuDNN's.
void denseGroupsTrain(Impl::ConvNdLayerKernels kernels) {
    int deviceCount = 0;
    if (cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount == 0)
        GTEST_SKIP() << "CUDA device required.";

    const Impl::ScopedConvNdLayerKernelsForTests layerKernels(kernels);
    const bool byRule = kernels == Impl::ConvNdLayerKernels::RULE;
    if (byRule)
        Impl::clearConvNdLayerContestsForTests();
    constexpr uint32_t batchSize = 3;
    constexpr uint64_t width = 40;
    constexpr float learningRate = 0.01f;
    struct Case {
        const char *name;
        uint64_t inputChannels, outputChannels, groups;
        uint32_t stride;
        bool same;
        uint32_t kernelWidth;
        bool covered = true;  // by the N-d direct kernels
    };
    for (const Case &c : {Case{"2 in 2 out causal", 8, 8, 4, 1, false, 3},
                          Case{"4 in 4 out same", 8, 8, 2, 1, true, 3},
                          Case{"4 in 4 out same, 7 taps", 8, 8, 2, 1, true, 7},
                          Case{"8 in 8 out same", 8, 8, 1, 1, true, 3},
                          Case{"4 in 1 out same stride 2", 8, 2, 2, 2, true, 3},
                          Case{"1 in 2 out causal", 4, 8, 4, 1, false, 3},
                          Case{"16 in 16 out same", 32, 32, 2, 1, true, 3},
                          Case{"32 in 32 out same (past the kernels)", 32, 32, 1, 1, true, 3, false}}) {
        SCOPED_TRACE(c.name);
        const uint64_t kernelWidth = c.kernelWidth;
        const uint64_t cg = c.inputChannels / c.groups, m = c.outputChannels / c.groups;
        Api::Network network(string("dense_grouped_library_") + c.name);
        Api::NetworkInput networkInput = Api::NetworkInput::Builder()
                                             .network(network)
                                             .name("input")
                                             .dimensions({width, c.inputChannels})
                                             .dataType(DataType::FP32)
                                             .build();
        Api::GradientRivet inputRivet =
            Api::GradientRivet::Builder().network(network).tensor(networkInput.getFeatureOutput().value()).build();
        Api::Convolution1d::Builder builder;
        builder.network(network)
            .featureInput(inputRivet.getFeatureOutput().value())
            .numOutputChannels(c.outputChannels)
            .filterWidth(c.kernelWidth)
            .groups(c.groups)
            .stride(c.stride)
            .hasBias(true)
            .activation(Api::Gelu::Builder().build());  // the references below are GELU's
        if (c.same)
            builder.samePadding();
        else
            builder.causalPadding();
        Api::Convolution1d conv = builder.build();
        ASSERT_FALSE(conv.usesDirectKernel());
        ASSERT_EQ(conv.contestsDirectKernel(), byRule && c.covered);
        ASSERT_EQ(conv.getWeightsShape(), (vector<uint64_t>{c.outputChannels, c.kernelWidth, cg}));
        const uint64_t contestsBefore = Impl::convNdLayerContestsTimed();
        Api::GradientRivet outputRivet =
            Api::GradientRivet::Builder().network(network).tensor(conv.getFeatureOutput().value()).build();
        Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                        .network(network)
                                        .name("output")
                                        .inputTensor(outputRivet.getFeatureOutput().value())
                                        .dataType(DataType::FP32)
                                        .build();
        (void)Api::Sgd::Builder().network(network).initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();

        std::shared_ptr<Api::PlacedNetwork> placed = network.place(batchSize, false);
        ASSERT_NE(placed, nullptr);
        Impl::StampedNetwork &stamped = placed->getStampedNetwork(0);
        auto physicalInput = stamped.getNamedInput("input");
        auto trainable = std::dynamic_pointer_cast<Impl::TrainableLayer>(stamped.getPhysicalLayerFromApiLayer(conv.getId()));
        auto physicalOutput = std::dynamic_pointer_cast<Impl::NetworkOutput>(stamped.getPhysicalLayerFromApiLayer(output.getId()));
        ASSERT_NE(physicalInput, nullptr);
        ASSERT_NE(trainable, nullptr);
        ASSERT_NE(physicalOutput, nullptr);

        // The engines of the layer's plans, read off their stages.
        auto custom = std::dynamic_pointer_cast<Impl::CustomLayer>(stamped.getPhysicalLayerFromApiLayer(conv.getId()));
        ASSERT_NE(custom, nullptr);
        const Impl::CustomLayer::StampedPlansForDiagnostics plans = custom->stampedPlansForDiagnostics();
        ASSERT_NE(plans.forward, nullptr);
        ASSERT_NE(plans.backward, nullptr);
        const auto has = [](const vector<string> &kinds, const char *kind) { return std::find(kinds.begin(), kinds.end(), kind) != kinds.end(); };
        const vector<string> forwardKinds = plans.forward->stageKindNames(), backwardKinds = plans.backward->stageKindNames();
        const bool forwardOnDirectKernels = has(forwardKinds, "DirectConvNd"), backwardOnDirectKernels = has(backwardKinds, "DirectConvNdBackward");
        EXPECT_NE(forwardOnDirectKernels, has(forwardKinds, "Convolution"));
        EXPECT_NE(backwardOnDirectKernels, has(backwardKinds, "ConvolutionBackward"));
        if (byRule && c.covered) {
            // Placing the layer timed both engines, its forwards and its backwards, and both ran; its plans are what the
            // contest chose, a direction.
            EXPECT_GT(Impl::convNdLayerContestsTimed(), contestsBefore);
            const std::optional<Impl::ConvNdLayerContestResult> contest = Impl::lastConvNdLayerContest();
            ASSERT_TRUE(contest.has_value());
            EXPECT_TRUE(contest->training);
            EXPECT_TRUE(contest->direct_failure.empty()) << contest->direct_failure;
            EXPECT_TRUE(contest->cudnn_failure.empty()) << contest->cudnn_failure;
            EXPECT_TRUE(std::isfinite(contest->direct_forward_us) && std::isfinite(contest->cudnn_forward_us));
            EXPECT_TRUE(std::isfinite(contest->direct_backward_us) && std::isfinite(contest->cudnn_backward_us));
            EXPECT_EQ(forwardOnDirectKernels, contest->forward == Impl::ConvNdLayerEngine::DIRECT);
            EXPECT_EQ(backwardOnDirectKernels, contest->backward == Impl::ConvNdLayerEngine::DIRECT);
        } else {
            EXPECT_EQ(Impl::convNdLayerContestsTimed(), contestsBefore);
            EXPECT_EQ(forwardOnDirectKernels, c.covered && kernels == Impl::ConvNdLayerKernels::DIRECT);
            EXPECT_EQ(backwardOnDirectKernels,
                      c.covered && (kernels == Impl::ConvNdLayerKernels::DIRECT || kernels == Impl::ConvNdLayerKernels::MIXED));
        }

        const uint64_t outputWidth = conv.getFeatureOutput().value().getDimensions()[0];
        ASSERT_EQ(conv.getFeatureOutput().value().getDimensions()[1], c.outputChannels);
        const int64_t pre = conv.getPaddingLeft();
        const vector<float> weights = rampValues(c.outputChannels * cg * kernelWidth, 0.07f, 9, 1);
        const vector<float> biases = rampValues(c.outputChannels, 0.05f, 5, 2);
        const vector<float> x = rampValues(batchSize * c.inputChannels * width, 0.09f, 13, 3);
        const vector<float> dy = rampValues(batchSize * c.outputChannels * outputWidth, 0.06f, 11, 4);

        Stream stream = trainable->getStreams()[0];
        ASSERT_TRUE(trainable->getGradientUpdateStream().has_value());
        Stream gradientStream = trainable->getGradientUpdateStream().value();
        setParameterFp32(trainable->getParameter("weights"), weights, stream);
        setParameterFp32(trainable->getParameter("biases"), biases, stream);
        stream.synchronize();

        Impl::Tensor xHost(cpuPlacement, Impl::TensorDescriptor(DataType::FP32, {batchSize, width, c.inputChannels}));
        writeCpuFp32(xHost, x);
        physicalInput->forward(xHost, false, batchSize);
        physicalOutput->getOutputReadyEvent().synchronize();

        // Output channel co reads the cg input channels of its group, (co / m) * cg + ci.
        vector<double> y(dy.size(), 0.0), dx(x.size(), 0.0), dw(weights.size(), 0.0), db(biases.size(), 0.0);
        for (uint64_t n = 0; n < batchSize; ++n) {
            for (uint64_t co = 0; co < c.outputChannels; ++co) {
                for (uint64_t o = 0; o < outputWidth; ++o) {
                    const auto position = [&](uint64_t k) { return static_cast<int64_t>(o * c.stride) - pre + static_cast<int64_t>(k); };
                    const auto inputAt = [&](uint64_t ci, int64_t p) {
                        return (n * width + static_cast<uint64_t>(p)) * c.inputChannels + co / m * cg + ci;
                    };
                    const auto weightAt = [&](uint64_t ci, uint64_t k) { return (co * kernelWidth + k) * cg + ci; };
                    double z = biases[co];
                    for (uint64_t ci = 0; ci < cg; ++ci) {
                        for (uint64_t k = 0; k < kernelWidth; ++k) {
                            const int64_t p = position(k);
                            if (p >= 0 && p < static_cast<int64_t>(width))
                                z += static_cast<double>(weights[weightAt(ci, k)]) * x[inputAt(ci, p)];
                        }
                    }
                    const uint64_t out = (n * outputWidth + o) * c.outputChannels + co;
                    y[out] = geluValue(z);
                    const double dz = dy[out] * geluDerivative(z);
                    db[co] += dz;
                    for (uint64_t ci = 0; ci < cg; ++ci) {
                        for (uint64_t k = 0; k < kernelWidth; ++k) {
                            const int64_t p = position(k);
                            if (p < 0 || p >= static_cast<int64_t>(width))
                                continue;
                            dw[weightAt(ci, k)] += dz * x[inputAt(ci, p)];
                            dx[inputAt(ci, p)] += dz * weights[weightAt(ci, k)];
                        }
                    }
                }
            }
        }
        const auto asFloat = [](const vector<double> &values) { return vector<float>(values.begin(), values.end()); };
        expectNearPrefix(readCpuFp32(physicalOutput->getFeatureOutput().value()), asFloat(y), y.size(), 2e-3f);

        Impl::Tensor errorInput = trainable->getErrorInputs()[0].value();
        Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
        writeCpuFp32(errorInputHost, dy);
        errorInput.copyFromAsync(errorInputHost, stream);
        trainable->backward(errorInput, batchSize);
        gradientStream.synchronize();
        stream.synchronize();

        expectNearPrefix(readCpuFp32(copyToCpu(trainable->getErrorOutputs()[0].value(), stream)), asFloat(dx), dx.size(), 2e-3f);
        const float step = learningRate / (static_cast<float>(batchSize) * Impl::Loss::getLossScalingFactor());
        expectSgdStep(readCpuFp32(copyToCpu(trainable->getParameter("weights")->getStorage().value(), gradientStream)),
                      weights, asFloat(dw), step, "weights", 4e-3f, 3e-5f);
        expectSgdStep(readCpuFp32(copyToCpu(trainable->getParameter("biases")->getStorage().value(), gradientStream)),
                      biases, asFloat(db), step, "biases", 4e-3f, 3e-5f);
    }
}

}  // namespace

TEST(Convolution1dApi, DenseGroupedAndMixingTrainOnTheLibrary) { denseGroupsTrain(Impl::ConvNdLayerKernels::CUDNN); }
TEST(Convolution1dApi, DenseGroupsTrainOnTheNdDirectKernelsBySetting) { denseGroupsTrain(Impl::ConvNdLayerKernels::DIRECT); }
TEST(Convolution1dApi, DenseGroupsTrainOnCudnnsForwardAndTheDirectBackward) { denseGroupsTrain(Impl::ConvNdLayerKernels::MIXED); }
TEST(Convolution1dApi, DenseGroupsTrainOnTheFasterEngine) { denseGroupsTrain(Impl::ConvNdLayerKernels::RULE); }

namespace {

// One training step of a channel-mixing convolution on ragged rows, with its weights as the layer holds them:
// w[ci, k * C_out + co] is tap k from input channel ci to output channel co. The *Scale vectors are the sums of the
// terms' magnitudes, which a tolerance on a sum of rounded products is relative to.
struct MixingStepReference {
    vector<float> y, dx, dw, db, dxScale, dwScale;
};

MixingStepReference mixingStepReference(const vector<float> &x,
                                        const vector<float> &w,
                                        const vector<float> &b,
                                        const vector<float> &dy,
                                        const vector<uint64_t> &offsets,
                                        uint64_t inputChannels,
                                        uint64_t outputChannels,
                                        uint64_t kernelWidth,
                                        uint64_t dilation,
                                        int64_t pre,
                                        const std::function<double(double)> &activation,
                                        const std::function<double(double)> &derivative) {
    const uint64_t active = offsets.back(), columns = kernelWidth * outputChannels;
    vector<double> y(active * outputChannels, 0.0), dx(active * inputChannels, 0.0), dw(inputChannels * columns, 0.0),
        db(outputChannels, 0.0), dxScale(dx.size(), 0.0), dwScale(dw.size(), 0.0);
    for (size_t row = 0; row + 1 < offsets.size(); ++row) {
        const int64_t begin = static_cast<int64_t>(offsets[row]), end = static_cast<int64_t>(offsets[row + 1]);
        for (int64_t t = begin; t < end; ++t) {
            for (uint64_t co = 0; co < outputChannels; ++co) {
                const auto position = [&](uint64_t k) { return t - pre + static_cast<int64_t>(k * dilation); };
                double z = b.empty() ? 0.0 : b[co];
                for (uint64_t k = 0; k < kernelWidth; ++k) {
                    const int64_t p = position(k);
                    if (p < begin || p >= end)
                        continue;
                    for (uint64_t ci = 0; ci < inputChannels; ++ci)
                        z += static_cast<double>(w[ci * columns + k * outputChannels + co]) * x[p * inputChannels + ci];
                }
                y[t * outputChannels + co] = activation(z);
                const double dz = dy[t * outputChannels + co] * derivative(z);
                db[co] += dz;
                for (uint64_t k = 0; k < kernelWidth; ++k) {
                    const int64_t p = position(k);
                    if (p < begin || p >= end)
                        continue;
                    for (uint64_t ci = 0; ci < inputChannels; ++ci) {
                        const size_t wi = ci * columns + k * outputChannels + co, xi = p * inputChannels + ci;
                        dw[wi] += dz * x[xi];
                        dwScale[wi] += std::fabs(dz * x[xi]);
                        dx[xi] += dz * w[wi];
                        dxScale[xi] += std::fabs(dz * w[wi]);
                    }
                }
            }
        }
    }
    const auto narrow = [](const vector<double> &v) { return vector<float>(v.begin(), v.end()); };
    return {narrow(y), narrow(dx), narrow(dw), narrow(db), narrow(dxScale), narrow(dwScale)};
}

}  // namespace

// Ragged channel mixing (groups = 1) is the GEMM on the packed values and the fold; the layer holds its weights as the
// GEMM reads them. Same padding comes with it.
TEST(Convolution1dApi, RaggedChannelMixingUsesTheGemmWithItsWeightsInTheGemmsLayout) {
    // Each convolution on an input of its own (a network's inputs have distinct names).
    uint32_t inputCount = 0;
    auto ragged = [&inputCount](Api::Network &network, DataType dtype, uint64_t channels, uint64_t outputs, uint64_t groups, auto configure,
                                uint32_t filterWidth = 4, uint32_t dilation = 3) {
        Api::RaggedTensor input = Api::RaggedNetworkInput::Builder()
                                      .network(network)
                                      .name("tokens" + std::to_string(inputCount++))
                                      .valuesDataType(dtype)
                                      .offsetsDataType(DataType::UINT32)
                                      .trailingDimensions({channels})
                                      .maxValuesPerRow(16)
                                      .build();
        Api::Convolution1d::Builder builder;
        builder.network(network).featureInput(input).numOutputChannels(outputs).filterWidth(filterWidth).dilation(dilation).groups(groups);
        configure(builder);
        return builder.build();
    };
    const auto causal = [](Api::Convolution1d::Builder &b) { b.causalPadding(); };
    for (const DataType dtype : {DataType::FP16, DataType::BF16, DataType::FP32}) {
        Api::Network network("ragged_conv1d_mixing_rule");
        const Api::Convolution1d mixing = ragged(network, dtype, 8, 12, 1, causal);  // Swish, the default
        EXPECT_TRUE(mixing.usesMixingGemm());
        EXPECT_FALSE(mixing.usesDirectKernel());
        // [C_in, R * C_out]
        EXPECT_EQ(mixing.getWeightsShape(), (vector<uint64_t>{8, 48}));
        EXPECT_EQ(mixing.architectureJson().at("parameters").at("weights").at("shape"), json::array({8, 48}));
        EXPECT_EQ(mixing.getRaggedFeatureOutput()->getValuesDimensions(), (vector<uint64_t>{16, 12}));
    }
    {
        Api::Network network("ragged_conv1d_mixing_rule_others");
        EXPECT_TRUE(ragged(network, DataType::FP32, 8, 8, 1, [](auto &b) { b.causalPadding().noActivation(); }).usesMixingGemm());
        EXPECT_TRUE(ragged(network, DataType::FP32, 8, 8, 1, [](auto &b) { b.causalPadding().activation(Api::Gelu::Builder().build()); })
                        .usesMixingGemm());
        EXPECT_TRUE(ragged(network, DataType::FP32, 8, 8, 1, [](auto &b) { b.causalPadding().activation(Api::Relu::Builder().build()); })
                        .usesMixingGemm());
        EXPECT_TRUE(ragged(network, DataType::FP32, 1, 8, 1, causal).usesMixingGemm());   // one input channel, several outputs
        EXPECT_TRUE(ragged(network, DataType::FP32, 8, 1, 1, causal).usesMixingGemm());   // several inputs, one output
        // One channel in and out is depthwise: the direct kernels', with the filter's own layout.
        const Api::Convolution1d single = ragged(network, DataType::FP32, 1, 1, 1, causal);
        EXPECT_FALSE(single.usesMixingGemm());
        EXPECT_TRUE(single.usesDirectKernel());
        EXPECT_EQ(single.getWeightsShape(), (vector<uint64_t>{1, 1, 4}));
        // Depthwise keeps [C_out, 1, R].
        const Api::Convolution1d depthwise = ragged(network, DataType::FP32, 8, 8, 8, causal);
        EXPECT_FALSE(depthwise.usesMixingGemm());
        EXPECT_EQ(depthwise.getWeightsShape(), (vector<uint64_t>{8, 1, 4}));
        // The other group counts mix by group: [C_in, R * C_out / groups].
        const Api::Convolution1d grouped = ragged(network, DataType::FP32, 8, 12, 4, causal);
        EXPECT_TRUE(grouped.usesMixingGemm());
        EXPECT_FALSE(grouped.usesDirectKernel());
        EXPECT_EQ(grouped.getWeightsShape(), (vector<uint64_t>{8, 12}));
        EXPECT_EQ(grouped.architectureJson().at("parameters").at("weights").at("shape"), json::array({8, 12}));
        // One input channel a group with more outputs is not depthwise.
        EXPECT_TRUE(ragged(network, DataType::FP32, 8, 16, 8, causal).usesMixingGemm());

        // Same padding: 3 * (4 - 1) = 9 zeros, 4 before and 5 after.
        const Api::Convolution1d same = ragged(network, DataType::FP32, 8, 12, 1, [](auto &b) { b.samePadding(); });
        EXPECT_TRUE(same.usesMixingGemm());
        EXPECT_EQ(same.getPaddingMode(), Api::Convolution1dPaddingMode::SAME_UPPER);
        EXPECT_EQ(same.getPaddingLeft(), 4u);
        EXPECT_EQ(same.getPaddingRight(), 5u);
        EXPECT_EQ(same.getRaggedFeatureOutput()->getValuesDimensions(), (vector<uint64_t>{16, 12}));
        EXPECT_EQ(same.architectureJson().at("padding_mode").get<string>(), "same_upper");

        // Wider than the direct kernels' 64 taps: the fold holds no taps and takes it, causal or same, grouped or not.
        const Api::Convolution1d wide = ragged(network, DataType::FP32, 8, 12, 1, causal, 65, 1);
        EXPECT_TRUE(wide.usesMixingGemm());
        EXPECT_EQ(wide.getWeightsShape(), (vector<uint64_t>{8, 65 * 12}));
        const Api::Convolution1d wideGrouped = ragged(network, DataType::BF16, 8, 12, 4, [](auto &b) { b.samePadding(); }, 128, 2);
        EXPECT_TRUE(wideGrouped.usesMixingGemm());
        EXPECT_EQ(wideGrouped.getWeightsShape(), (vector<uint64_t>{8, 128 * 3}));
        EXPECT_EQ(wideGrouped.getPaddingLeft(), 127u);
        EXPECT_EQ(wideGrouped.getPaddingRight(), 127u);
        EXPECT_TRUE(ragged(network, DataType::FP32, 8, 12, 1, causal, ThorImplementation::DirectConv1d::kMaxFoldKernelWidth, 1).usesMixingGemm());
        // Depthwise is the direct kernels' at every width: past the 64 taps a strand holds, the wide ones, causal or same,
        // with the filter in the convolution's own layout.
        const Api::Convolution1d wideDepthwise = ragged(network, DataType::FP32, 8, 8, 8, causal, 65, 1);
        EXPECT_FALSE(wideDepthwise.usesMixingGemm());
        EXPECT_TRUE(wideDepthwise.usesDirectKernel());
        EXPECT_EQ(wideDepthwise.getWeightsShape(), (vector<uint64_t>{8, 1, 65}));
        const Api::Convolution1d wideDepthwiseSame = ragged(network, DataType::BF16, 8, 8, 8, [](auto &b) { b.samePadding(); }, 128, 2);
        EXPECT_TRUE(wideDepthwiseSame.usesDirectKernel());
        EXPECT_EQ(wideDepthwiseSame.getPaddingLeft(), 127u);
        EXPECT_EQ(wideDepthwiseSame.getPaddingRight(), 127u);
        EXPECT_TRUE(
            ragged(network, DataType::FP32, 8, 8, 8, causal, ThorImplementation::DirectConv1d::kMaxWideKernelWidth, 1).usesDirectKernel());
        // What neither engine takes is refused at build: a ragged convolution has no padded library path behind them.
        // The limits are 4,096 taps and a dilation of 2^20.
        EXPECT_TRUE(ragged(network, DataType::FP32, 8, 12, 1, causal, 4, 1u << 20).usesMixingGemm());
        EXPECT_TRUE(ragged(network, DataType::FP32, 8, 8, 8, causal, 4, 1u << 20).usesDirectKernel());
        EXPECT_THROW((void)ragged(network, DataType::FP32, 8, 12, 1, causal, 4, (1u << 20) + 1), std::invalid_argument);
        EXPECT_THROW((void)ragged(network, DataType::FP32, 8, 8, 8, causal, 4, (1u << 20) + 1), std::invalid_argument);
        EXPECT_THROW((void)ragged(network, DataType::FP32, 8, 12, 1, causal, ThorImplementation::DirectConv1d::kMaxFoldKernelWidth + 1, 1),
                     std::invalid_argument);
        EXPECT_THROW((void)ragged(network, DataType::FP32, 8, 8, 8, causal, ThorImplementation::DirectConv1d::kMaxWideKernelWidth + 1, 1),
                     std::invalid_argument);
    }
    {
        // A dense convolution is not one, whatever its groups.
        Api::Network network("dense_conv1d_no_mixing_gemm");
        Api::NetworkInput input =
            Api::NetworkInput::Builder().network(network).name("input").dimensions({40, 8}).dataType(DataType::FP32).build();
        const Api::Convolution1d dense = Api::Convolution1d::Builder()
                                             .network(network)
                                             .featureInput(input.getFeatureOutput().value())
                                             .numOutputChannels(12)
                                             .filterWidth(4)
                                             .causalPadding()
                                             .build();
        EXPECT_FALSE(dense.usesMixingGemm());
        EXPECT_EQ(dense.getWeightsShape(), (vector<uint64_t>{12, 4, 8}));  // [K, R, C / groups]
    }
    {
        // The architecture rebuilds the layer with its weights in the same layout, and an archive that holds them as
        // [C_out, C_in, R] is refused where it is read.
        Api::Network network("ragged_conv1d_mixing_deserialize");
        const Api::Convolution1d mixing = ragged(network, DataType::FP32, 8, 12, 1, causal);
        const json arch = mixing.architectureJson();
        const uint32_t layerCount = network.getNumLayers();
        std::shared_ptr<thor_file::TarReader> reader;
        Api::Convolution1d::deserialize(reader, arch, &network);
        ASSERT_EQ(network.getNumLayers(), layerCount + 1);
        const auto recovered = std::dynamic_pointer_cast<Api::Convolution1d>(network.getLayer(layerCount));
        ASSERT_NE(recovered, nullptr);
        EXPECT_TRUE(recovered->usesMixingGemm());
        EXPECT_EQ(recovered->architectureJson().at("parameters").at("weights").at("shape"), json::array({8, 48}));

        json filterLayout = arch;
        filterLayout.at("parameters").at("weights")["shape"] = json::array({12, 8, 4});
        EXPECT_THROW(Api::Convolution1d::deserialize(reader, filterLayout, &network), std::runtime_error);
        EXPECT_EQ(network.getNumLayers(), layerCount + 1);
    }
}

// On what the mixing stage runs by the rule (RaggedMixConv1dDirect.h): the N-d family's ragged kernels, whatever the
// activation's derivative needs (Swish's and GELU's training forward keeps its pre-activation on either engine);
// and, by setting, on the GEMM and the fold.
TEST(Convolution1dApi, RaggedChannelMixingCausalAndSameTrainOnTheKernelsAndOnTheGemmAndFold) {
    int deviceCount = 0;
    if (cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount == 0)
        GTEST_SKIP() << "CUDA device required.";

    constexpr uint32_t batchSize = 3;
    constexpr uint64_t maxValuesPerRow = 8, maxTotalValues = batchSize * maxValuesPerRow;
    constexpr uint64_t inputChannels = 6, outputChannels = 10, kernelWidth = 3, dilation = 2;
    constexpr float learningRate = 0.01f;
    const vector<uint64_t> offsets = {0, 6, 6, 13};  // an empty row, and rows shorter than the receptive field's 5
    const uint64_t activeValues = offsets.back();
    struct Act {
        const char *name;
        std::function<void(Api::Convolution1d::Builder &)> configure;
        std::function<double(double)> value, derivative;
        // The mixing stage's engine: the setting the layer is placed under, and what its stamped stages then run on.
        Impl::RaggedMixKernels kernels;
        const char *engine;
    };
    const auto gelu = [](Api::Convolution1d::Builder &b) { b.activation(Api::Gelu::Builder().build()); };
    const auto relu = [](Api::Convolution1d::Builder &b) { b.activation(Api::Relu::Builder().build()); };
    const auto byDefault = [](Api::Convolution1d::Builder &) {};  // Swish
    const auto none = [](Api::Convolution1d::Builder &b) { b.noActivation(); };
    const auto reluValue = [](double z) { return std::max(z, 0.0); };
    const auto reluDerivative = [](double z) { return z > 0.0 ? 1.0 : 0.0; };
    const auto identity = [](double z) { return z; };
    const auto one = [](double) { return 1.0; };
    const vector<Act> activations = {
        // Swish, the layer's default, and GELU: their derivative needs the pre-activation. The kernels' backward sums it
        // again and the GEMMs' unfold reads what the forward kept; the layer's plans are linked, so the training
        // forward stores it only for the unfold.
        {"default", byDefault, swishValue, swishDerivative, Impl::RaggedMixKernels::RULE, Impl::kRaggedMixOnDirectKernels},
        {"default_by_setting", byDefault, swishValue, swishDerivative, Impl::RaggedMixKernels::GEMM, Impl::kRaggedMixOnGemms},
        {"gelu", gelu, geluValue, geluDerivative, Impl::RaggedMixKernels::RULE, Impl::kRaggedMixOnDirectKernels},
        {"gelu_by_setting", gelu, geluValue, geluDerivative, Impl::RaggedMixKernels::GEMM, Impl::kRaggedMixOnGemms},
        // ReLU's is its result's (0 at z == 0): the kernels take it of the result they sum again, the GEMMs' unfold
        // from the fold's output.
        {"relu", relu, reluValue, reluDerivative, Impl::RaggedMixKernels::RULE, Impl::kRaggedMixOnDirectKernels},
        {"relu_by_setting", relu, reluValue, reluDerivative, Impl::RaggedMixKernels::GEMM, Impl::kRaggedMixOnGemms},
        {"none", none, identity, one, Impl::RaggedMixKernels::RULE, Impl::kRaggedMixOnDirectKernels},
        {"none_by_setting", none, identity, one, Impl::RaggedMixKernels::GEMM, Impl::kRaggedMixOnGemms},
    };
    const auto stageDetail = [](const Impl::StampedExecutionPlan &plan, const string &kind) {
        const vector<string> kinds = plan.stageKindNames();
        const vector<Impl::StageIoDiagnostic> io = plan.stageIoDiagnostics();
        for (size_t i = 0; i < kinds.size() && i < io.size(); ++i) {
            if (kinds[i] == kind)
                return io[i].detail;
        }
        return "no " + kind + " stage";
    };

    for (const bool same : {false, true}) {
        for (const Act &activation : activations) {
            SCOPED_TRACE(string(same ? "same " : "causal ") + activation.name);
            const Impl::ScopedRaggedMixKernelsForTests scopedKernels(activation.kernels);
            Api::Network network(string("ragged_mixing_gemm_") + (same ? "same_" : "causal_") + activation.name);
            Api::RaggedTensor networkInput = Api::RaggedNetworkInput::Builder()
                                                 .network(network)
                                                 .name("tokens")
                                                 .valuesDataType(DataType::FP32)
                                                 .offsetsDataType(DataType::UINT32)
                                                 .trailingDimensions({inputChannels})
                                                 .maxValuesPerRow(maxValuesPerRow)
                                                 .build();
            Api::GradientRivet inputRivet = Api::GradientRivet::Builder().network(network).tensor(networkInput.getValues()).build();
            Api::RaggedTensor raggedInput(inputRivet.getFeatureOutput().value(), networkInput.getRowPartitionToken(), maxValuesPerRow);
            Api::Convolution1d::Builder builder;
            builder.network(network)
                .featureInput(raggedInput)
                .numOutputChannels(outputChannels)
                .filterWidth(kernelWidth)
                .dilation(dilation)
                .hasBias(true);
            activation.configure(builder);
            if (same)
                builder.samePadding();
            else
                builder.causalPadding();
            Api::Convolution1d conv = builder.build();
            ASSERT_TRUE(conv.usesMixingGemm());
            const int64_t pre = conv.getPaddingLeft();
            EXPECT_EQ(pre, same ? 2 : 4);
            Api::GradientRivet outputRivet =
                Api::GradientRivet::Builder().network(network).tensor(conv.getRaggedFeatureOutput()->getValues()).build();
            Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                            .network(network)
                                            .name("output")
                                            .inputTensor(outputRivet.getFeatureOutput().value())
                                            .dataType(DataType::FP32)
                                            .build();
            (void)Api::Sgd::Builder().network(network).initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();

            std::shared_ptr<Api::PlacedNetwork> placed = network.place(batchSize, false);
            ASSERT_NE(placed, nullptr);
            Impl::StampedNetwork &stamped = placed->getStampedNetwork(0);
            auto physicalValuesInput = stamped.getNamedInput("tokens.values");
            auto physicalOffsetsInput = stamped.getManagedPartitionOffsetsInputForTest(networkInput.getRowPartitionId());
            auto physicalConv = std::dynamic_pointer_cast<Impl::RaggedCustomLayer>(stamped.getPhysicalLayerFromApiLayer(conv.getId()));
            auto physicalOutput = std::dynamic_pointer_cast<Impl::NetworkOutput>(stamped.getPhysicalLayerFromApiLayer(output.getId()));
            ASSERT_NE(physicalValuesInput, nullptr);
            ASSERT_NE(physicalOffsetsInput, nullptr);
            ASSERT_NE(physicalConv, nullptr);
            ASSERT_NE(physicalOutput, nullptr);
            // The weights are held as the GEMM reads them.
            ASSERT_TRUE(physicalConv->getParameter("weights")->getStorage().has_value());
            ASSERT_EQ(physicalConv->getParameter("weights")->getStorage()->getDimensions(),
                      (vector<uint64_t>{inputChannels, kernelWidth * outputChannels}));

            // Eighths and sixteenths: the GEMM's operands are exact on TF32 tensor cores, which FP32 storage computes
            // on, so the forward is exact up to the fold's FP32 sums. dY is not, and neither is what the backward's
            // GEMMs read (dY times the derivative): their tolerances are TF32's, relative to the sums' terms.
            const vector<float> weights = rampValues(inputChannels * kernelWidth * outputChannels, 0.0625f, 9, 1);
            const vector<float> biases = rampValues(outputChannels, 0.05f, 5, 2);
            vector<float> x = rampValues(maxTotalValues * inputChannels, 0.125f, 13, 3);
            vector<float> dy = rampValues(maxTotalValues * outputChannels, 0.06f, 11, 4);
            for (uint64_t i = activeValues * inputChannels; i < x.size(); ++i)
                x[i] = std::numeric_limits<float>::quiet_NaN();  // never read into a result
            for (uint64_t i = activeValues * outputChannels; i < dy.size(); ++i)
                dy[i] = std::numeric_limits<float>::quiet_NaN();

            Stream stream = physicalConv->getStreams()[0];
            ASSERT_TRUE(physicalConv->getGradientUpdateStream().has_value());
            Stream gradientStream = physicalConv->getGradientUpdateStream().value();
            setParameterFp32(physicalConv->getParameter("weights"), weights, stream);
            setParameterFp32(physicalConv->getParameter("biases"), biases, stream);
            stream.synchronize();

            Impl::Tensor offsetsHost(cpuPlacement, Impl::TensorDescriptor(DataType::UINT32, {batchSize + 1}));
            for (uint32_t i = 0; i <= batchSize; ++i)
                offsetsHost.getMemPtr<uint32_t>()[i] = static_cast<uint32_t>(offsets[i]);
            physicalOffsetsInput->forwardRowPartitionOffsets(offsetsHost,
                                                             false,
                                                             Impl::RowPartitionDescriptor(batchSize, maxTotalValues, DataType::UINT32, maxValuesPerRow),
                                                             batchSize,
                                                             offsets);
            Impl::Tensor valuesHost(cpuPlacement, Impl::TensorDescriptor(DataType::FP32, {maxTotalValues, inputChannels}));
            writeCpuFp32(valuesHost, x);
            physicalValuesInput->forward(valuesHost, false, batchSize);
            physicalOutput->getOutputReadyEvent().synchronize();

            const MixingStepReference expected = mixingStepReference(
                x, weights, biases, dy, offsets, inputChannels, outputChannels, kernelWidth, dilation, pre, activation.value, activation.derivative);
            expectNearPrefix(readCpuFp32(physicalOutput->getFeatureOutput().value()), expected.y, expected.y.size(), 2e-5f);

            Impl::Tensor errorInput = physicalConv->getErrorInputs()[0].value();
            Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
            writeCpuFp32(errorInputHost, dy);
            errorInput.copyFromAsync(errorInputHost, stream);
            physicalConv->backward(errorInput, batchSize);
            gradientStream.synchronize();
            stream.synchronize();

            const Impl::CustomLayer::StampedPlansForDiagnostics plans = physicalConv->stampedPlansForDiagnostics();
            ASSERT_NE(plans.forward, nullptr);
            ASSERT_NE(plans.backward, nullptr);
            EXPECT_EQ(stageDetail(*plans.forward, "DirectConv1d"), activation.engine);
            EXPECT_EQ(stageDetail(*plans.backward, "DirectConv1dBackward"), activation.engine);
            // The pre-activation is stored where a stage reads it: for Swish and GELU on the GEMMs.
            const string name = activation.name;
            const bool derivativeNeedsZ = name.rfind("default", 0) == 0 || name.rfind("gelu", 0) == 0;
            bool storesPreactivation = false;
            {
                const vector<string> kinds = plans.forward->stageKindNames();
                const vector<Impl::StageIoDiagnostic> io = plans.forward->stageIoDiagnostics();
                for (size_t i = 0; i < kinds.size() && i < io.size(); ++i) {
                    if (kinds[i] != "DirectConv1d")
                        continue;
                    for (const Impl::StageTensorDiagnostic &written : io[i].writes)
                        storesPreactivation = storesPreactivation || written.role == "preactivation";
                }
            }
            EXPECT_EQ(storesPreactivation, derivativeNeedsZ && string(activation.engine) == Impl::kRaggedMixOnGemms);

            constexpr float tf32 = 2e-3f;  // operands rounded to 10 bits, with room
            const vector<float> dx = readCpuFp32(copyToCpu(physicalConv->getErrorOutputs()[0].value(), stream));
            ASSERT_GE(dx.size(), expected.dx.size());
            for (size_t i = 0; i < expected.dx.size(); ++i)
                EXPECT_NEAR(dx[i], expected.dx[i], 1e-6f + tf32 * expected.dxScale[i]) << "dX " << i;
            const float step = learningRate / (static_cast<float>(batchSize) * Impl::Loss::getLossScalingFactor());
            const vector<float> updatedWeights =
                readCpuFp32(copyToCpu(physicalConv->getParameter("weights")->getStorage().value(), gradientStream));
            ASSERT_EQ(updatedWeights.size(), weights.size());
            float largestUpdate = 0.0f;
            for (size_t i = 0; i < weights.size(); ++i) {
                EXPECT_NEAR(updatedWeights[i], weights[i] - step * expected.dw[i], 1e-6f + step * tf32 * expected.dwScale[i]) << "weights " << i;
                largestUpdate = std::max(largestUpdate, std::fabs(step * expected.dw[i]));
            }
            // The step is not lost in the tolerance.
            EXPECT_GT(largestUpdate, 2e-5f);
            expectSgdStep(readCpuFp32(copyToCpu(physicalConv->getParameter("biases")->getStorage().value(), gradientStream)),
                          biases, expected.db, step, "biases");
        }
    }

    // The 16-bit storage dtypes place for training too (their GEMM computes on its own type).
    for (const DataType dtype : {DataType::BF16, DataType::FP16}) {
        SCOPED_TRACE(dtype == DataType::BF16 ? "bf16" : "fp16");
        Api::Network network(dtype == DataType::BF16 ? "ragged_mixing_gemm_bf16_place" : "ragged_mixing_gemm_fp16_place");
        Api::RaggedTensor input = Api::RaggedNetworkInput::Builder()
                                      .network(network)
                                      .name("tokens")
                                      .valuesDataType(dtype)
                                      .offsetsDataType(DataType::UINT32)
                                      .trailingDimensions({inputChannels})
                                      .maxValuesPerRow(maxValuesPerRow)
                                      .build();
        Api::Convolution1d conv = Api::Convolution1d::Builder()
                                      .network(network)
                                      .featureInput(input)
                                      .numOutputChannels(outputChannels)
                                      .filterWidth(kernelWidth)
                                      .dilation(dilation)
                                      .causalPadding()
                                      .hasBias(true)
                                      .build();
        ASSERT_TRUE(conv.usesMixingGemm());
        (void)Api::RaggedNetworkOutput::Builder().network(network).name("output").inputTensor(conv.getRaggedFeatureOutput().value()).build();
        (void)Api::Sgd::Builder().network(network).initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();
        std::shared_ptr<Api::PlacedNetwork> placed = network.place(batchSize, false);
        ASSERT_NE(placed, nullptr);
        auto physicalConv =
            std::dynamic_pointer_cast<Impl::RaggedCustomLayer>(placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(conv.getId()));
        ASSERT_NE(physicalConv, nullptr);
        ASSERT_TRUE(physicalConv->getParameter("weights")->getStorage().has_value());
        EXPECT_EQ(physicalConv->getParameter("weights")->getStorage()->getDimensions(),
                  (vector<uint64_t>{inputChannels, kernelWidth * outputChannels}));
        EXPECT_EQ(physicalConv->getParameter("weights")->getStorage()->getDataType(), dtype);
    }
}

// Every engine initializes its filter with a convolution's fans: fan_in = (C_in / groups) * R and fan_out =
// (C_out / groups) * R, so a Glorot uniform filter lies within sqrt(6 / (fan_in + fan_out)) and reaches close to it.
TEST(Convolution1dApi, EveryEngineInitializesItsFilterWithAConvolutionsFans) {
    int deviceCount = 0;
    if (cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount == 0)
        GTEST_SKIP() << "CUDA device required.";

    constexpr uint32_t batchSize = 2;
    struct Case {
        const char *name;
        bool ragged;
        uint64_t channels, outputs, groups;
        uint32_t filterWidth;
        bool direct, mixing;
    };
    const vector<Case> cases = {
        {"dense depthwise, direct kernel", false, 64, 64, 64, 3, true, false},
        {"dense depthwise, wider than 64 taps", false, 64, 64, 64, 70, true, false},
        {"dense small groups, the N-d kernels or cuDNN", false, 32, 32, 8, 3, false, false},
        {"dense channel mixing, cuDNN", false, 32, 48, 1, 3, false, false},
        {"ragged depthwise, direct kernel", true, 64, 64, 64, 3, true, false},
        {"ragged channel mixing, GEMM and fold", true, 32, 48, 1, 3, false, true},
        {"ragged grouped, GEMM by group and fold", true, 32, 48, 4, 3, false, true},
        {"ragged grouped, wider than 64 taps", true, 32, 48, 4, 70, false, true},
        {"ragged depthwise, wider than 64 taps", true, 64, 64, 64, 70, true, false},
    };
    for (const Case &c : cases) {
        SCOPED_TRACE(c.name);
        Api::Network network("conv1d_glorot_fans");
        std::optional<Api::Convolution1d> conv;
        Api::Convolution1d::Builder builder;
        builder.network(network).numOutputChannels(c.outputs).filterWidth(c.filterWidth).groups(c.groups).causalPadding().hasBias(true);
        if (c.ragged) {
            Api::RaggedTensor input = Api::RaggedNetworkInput::Builder()
                                          .network(network)
                                          .name("tokens")
                                          .valuesDataType(DataType::FP32)
                                          .offsetsDataType(DataType::UINT32)
                                          .trailingDimensions({c.channels})
                                          .maxValuesPerRow(16)
                                          .build();
            conv.emplace(builder.featureInput(input).build());
            (void)Api::RaggedNetworkOutput::Builder().network(network).name("output").inputTensor(conv->getRaggedFeatureOutput().value()).build();
        } else {
            Api::NetworkInput input =
                Api::NetworkInput::Builder().network(network).name("input").dimensions({24, c.channels}).dataType(DataType::FP32).build();
            conv.emplace(builder.featureInput(input.getFeatureOutput().value()).build());
            (void)Api::NetworkOutput::Builder()
                .network(network)
                .name("output")
                .inputTensor(conv->getFeatureOutput().value())
                .dataType(DataType::FP32)
                .build();
        }
        ASSERT_EQ(conv->usesDirectKernel(), c.direct);
        ASSERT_EQ(conv->usesMixingGemm(), c.mixing);
        (void)Api::Sgd::Builder().network(network).initialLearningRate(0.01f).decay(0.0f).momentum(0.0f).build();

        std::shared_ptr<Api::PlacedNetwork> placed = network.place(batchSize, false);
        ASSERT_NE(placed, nullptr);
        auto trainable =
            std::dynamic_pointer_cast<Impl::TrainableLayer>(placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(conv->getId()));
        ASSERT_NE(trainable, nullptr);
        ASSERT_TRUE(trainable->getParameter("weights")->getStorage().has_value());
        Stream stream = trainable->getStreams()[0];
        const vector<float> weights = readCpuFp32(copyToCpu(trainable->getParameter("weights")->getStorage().value(), stream));
        ASSERT_EQ(weights.size(), c.outputs * (c.channels / c.groups) * c.filterWidth);

        const double fanIn = static_cast<double>((c.channels / c.groups) * c.filterWidth);
        const double fanOut = static_cast<double>((c.outputs / c.groups) * c.filterWidth);
        const float limit = static_cast<float>(std::sqrt(6.0 / (fanIn + fanOut)));
        float largest = 0.0f;
        for (float w : weights)
            largest = std::max(largest, std::fabs(w));
        EXPECT_LE(largest, limit * (1.0f + 1e-5f)) << "fan_in " << fanIn << " fan_out " << fanOut;
        // At least 192 values, uniform up to the limit: the largest is within 10% of it (but for a chance under 1e-8).
        EXPECT_GE(largest, 0.9f * limit) << "fan_in " << fanIn << " fan_out " << fanOut;

        // The biases, given no initializer, start at zero.
        ASSERT_TRUE(trainable->getParameter("biases")->getStorage().has_value());
        const vector<float> biases = readCpuFp32(copyToCpu(trainable->getParameter("biases")->getStorage().value(), stream));
        ASSERT_EQ(biases.size(), c.outputs);
        for (float b : biases)
            EXPECT_EQ(b, 0.0f);
    }
}

#include "DeepLearning/Api/Data/Batch.h"
#include "DeepLearning/Api/Layers/Learning/Attention.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/Add.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Api/Optimizers/AdamW.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/NeuralNetwork/Attention.h"
#include "DeepLearning/Implementation/Layers/RaggedCustomLayer.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Implementation/Layers/Utility/TensorFanout.h"
#include "DeepLearning/Implementation/Parameter/PhysicalParameter.h"
#include "Utilities/TensorOperations/GpuAttention/CudnnAttention.h"
#include "test/DeepLearning/Api/Helpers/GradientRivet.h"
#include "test/DeepLearning/RaggedTestUtils.h"

#include <cuda_bf16.h>
#include "cuda_fp16.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <unordered_map>
#include <vector>

using namespace std;
namespace Api = Thor;
namespace Impl = ThorImplementation;
using DataType = Impl::DataType;

namespace {

Impl::TensorPlacement cpuPlacement(Impl::TensorPlacement::MemDevices::CPU);

uint64_t tensorNumel(const Impl::Tensor& tensor) {
    uint64_t numel = 1;
    for (uint64_t d : tensor.getDimensions())
        numel *= d;
    return numel;
}

void synchronizeEvents(vector<Event>& events) {
    for (Event& event : events)
        event.synchronize();
    events.clear();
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

void writeCpuInt32Tensor(Impl::Tensor& tensor, const vector<int32_t>& values) {
    ASSERT_EQ(tensor.getPlacement(), cpuPlacement);
    ASSERT_EQ(tensor.getDataType(), DataType::INT32);
    ASSERT_EQ(tensorNumel(tensor), values.size());
    auto* ptr = static_cast<int32_t*>(tensor.getMemPtr());
    for (uint64_t i = 0; i < values.size(); ++i)
        ptr[i] = values[i];
}

void writeCpuUint32Tensor(Impl::Tensor& tensor, const vector<uint32_t>& values) {
    ASSERT_EQ(tensor.getPlacement(), cpuPlacement);
    ASSERT_EQ(tensor.getDataType(), DataType::UINT32);
    ASSERT_EQ(tensorNumel(tensor), values.size());
    auto* ptr = static_cast<uint32_t*>(tensor.getMemPtr());
    for (uint64_t i = 0; i < values.size(); ++i)
        ptr[i] = values[i];
}

void writeCpuUint64Tensor(Impl::Tensor& tensor, const vector<uint64_t>& values) {
    ASSERT_EQ(tensor.getPlacement(), cpuPlacement);
    ASSERT_EQ(tensor.getDataType(), DataType::UINT64);
    ASSERT_EQ(tensorNumel(tensor), values.size());
    auto* ptr = static_cast<uint64_t*>(tensor.getMemPtr());
    for (uint64_t i = 0; i < values.size(); ++i)
        ptr[i] = values[i];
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

void expectAllClose(const vector<float>& actual, const vector<float>& expected, float atol = 6e-2f, float rtol = 6e-2f) {
    ASSERT_EQ(actual.size(), expected.size());
    for (uint64_t i = 0; i < actual.size(); ++i) {
        const float diff = fabs(actual[i] - expected[i]);
        const float tol = atol + rtol * fabs(expected[i]);
        EXPECT_LE(diff, tol) << "mismatch at index " << i << ": actual=" << actual[i] << ", expected=" << expected[i];
    }
}

vector<float> elementwiseSum(std::initializer_list<vector<float>> terms) {
    if (terms.size() == 0) return {};

    const size_t size = terms.begin()->size();
    vector<float> sum(size, 0.0f);
    for (const vector<float>& term : terms) {
        if (term.size() != size) {
            throw runtime_error("Cannot sum gradient vectors with different sizes.");
        }
        for (size_t i = 0; i < size; ++i) {
            sum[i] += term[i];
        }
    }
    return sum;
}

void expectNotAllClose(const vector<float>& lhs, const vector<float>& rhs, float atol = 6e-2f, float rtol = 6e-2f) {
    ASSERT_EQ(lhs.size(), rhs.size());
    for (uint64_t i = 0; i < lhs.size(); ++i) {
        const float diff = fabs(lhs[i] - rhs[i]);
        const float tol = atol + rtol * fabs(rhs[i]);
        if (diff > tol) {
            return;
        }
    }
    FAIL() << "sentinel references are too close; this test would not catch the intended feature mismatch";
}

float castToStorage(float value, DataType dataType) {
    switch (dataType) {
        case DataType::FP16:
            return __half2float(__float2half(value));
        case DataType::BF16:
            return __bfloat162float(__float2bfloat16(value));
        case DataType::FP32:
            return value;
        default:
            throw std::runtime_error("Unsupported dtype in castToStorage.");
    }
}

vector<float> castVectorToStorage(vector<float> values, DataType dataType) {
    for (float& value : values)
        value = castToStorage(value, dataType);
    return values;
}

void setParameterTensor(const shared_ptr<Impl::PhysicalParameter>& parameter, const vector<float>& values, Stream& stream) {
    ASSERT_NE(parameter, nullptr);
    ASSERT_TRUE(parameter->getStorage().has_value());
    Impl::Tensor deviceTensor = parameter->getStorage().value();
    Impl::Tensor cpuTensor = deviceTensor.clone(cpuPlacement);
    writeCpuTensor(cpuTensor, values);
    deviceTensor.copyFromAsync(cpuTensor, stream);
}

struct PlacedAttentionFixture {
    shared_ptr<Api::PlacedNetwork> placedNetwork;
    Impl::StampedNetwork* stampedNetwork = nullptr;
    shared_ptr<Impl::NetworkInput> physicalInput;
    shared_ptr<Impl::NetworkOutput> physicalOutput;
    shared_ptr<Impl::CustomLayer> physicalAttention;
};

PlacedAttentionFixture placeSingleAttentionNetwork(Api::Network& network,
                                                   const Api::NetworkInput& apiInput,
                                                   const Api::NetworkOutput& apiOutput,
                                                   const Api::Attention& apiAttention,
                                                   uint32_t batchSize,
                                                   bool inferenceOnly) {
    vector<Event> initDoneEvents;
    PlacedAttentionFixture fixture;
    fixture.placedNetwork = network.place(batchSize, initDoneEvents, inferenceOnly);
    synchronizeEvents(initDoneEvents);
    EXPECT_NE(fixture.placedNetwork, nullptr);
    fixture.stampedNetwork = &fixture.placedNetwork->getStampedNetwork(0);

    fixture.physicalInput =
        dynamic_pointer_cast<Impl::NetworkInput>(fixture.stampedNetwork->getPhysicalLayerFromApiLayer(apiInput.getId()));
    fixture.physicalOutput =
        dynamic_pointer_cast<Impl::NetworkOutput>(fixture.stampedNetwork->getPhysicalLayerFromApiLayer(apiOutput.getId()));
    fixture.physicalAttention =
        dynamic_pointer_cast<Impl::CustomLayer>(fixture.stampedNetwork->getPhysicalLayerFromApiLayer(apiAttention.getId()));

    EXPECT_NE(fixture.physicalInput, nullptr);
    EXPECT_NE(fixture.physicalOutput, nullptr);
    EXPECT_NE(fixture.physicalAttention, nullptr);
    return fixture;
}

vector<float> runForward(Impl::NetworkInput& physicalInput,
                         Impl::NetworkOutput& physicalOutput,
                         Impl::Tensor& featureInHost,
                         uint32_t batchSize,
                         bool validationPass = false) {
    physicalInput.forward(featureInHost, validationPass, batchSize);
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

vector<float> scaledIdentity(uint32_t width, float scale) {
    vector<float> values(static_cast<uint64_t>(width) * width, 0.0f);
    for (uint32_t i = 0; i < width; ++i) {
        values[static_cast<uint64_t>(i) * width + i] = scale;
    }
    return values;
}

vector<float> runForwardWithMetadata(Impl::NetworkInput& physicalInput,
                                     Impl::NetworkInput& physicalSequenceLengthsInput,
                                     Impl::NetworkOutput& physicalOutput,
                                     Impl::Tensor& featureInHost,
                                     Impl::Tensor& sequenceLengthsHost,
                                     uint32_t batchSize) {
    physicalInput.forward(featureInHost, false, batchSize);
    physicalSequenceLengthsInput.forward(sequenceLengthsHost, false, batchSize);
    Event featureOutReadyEvent = physicalOutput.getOutputReadyEvent();
    featureOutReadyEvent.synchronize();
    return readCpuTensor(physicalOutput.getFeatureOutput().value());
}

void forwardPhysicalRowPartitionOffsets(Impl::NetworkInput& physicalRaggedOffsetsInput,
                                        Impl::Tensor& raggedOffsetsHost,
                                        uint32_t batchSize,
                                        uint64_t maxTotalValues,
                                        uint64_t activeRows) {
    if (!physicalRaggedOffsetsInput.getFeatureOutput().has_value()) {
        throw std::runtime_error("Ragged attention direct-physical test requires a placed offsets input.");
    }
    Impl::Tensor offsets = physicalRaggedOffsetsInput.getFeatureOutput().value();
    if (!Impl::RowPartitionDescriptor::isValidOffsetsDataType(offsets.getDataType()) ||
        raggedOffsetsHost.getDataType() != offsets.getDataType()) {
        throw std::runtime_error("Ragged attention direct-physical test requires matching canonical UINT32/UINT64 offsets.");
    }
    std::vector<uint64_t> hostOffsets(batchSize + 1, 0);
    if (raggedOffsetsHost.getDataType() == DataType::UINT32) {
        const auto* raw = raggedOffsetsHost.getMemPtr<uint32_t>();
        for (uint32_t i = 0; i <= batchSize; ++i) hostOffsets[i] = raw[i];
    } else {
        const auto* raw = raggedOffsetsHost.getMemPtr<uint64_t>();
        for (uint32_t i = 0; i <= batchSize; ++i) hostOffsets[i] = raw[i];
    }
    ASSERT_EQ(hostOffsets.back(), activeRows);
    physicalRaggedOffsetsInput.forwardRowPartitionOffsets(
        raggedOffsetsHost,
        /*validationPass=*/false,
        Impl::RowPartitionDescriptor(batchSize, maxTotalValues, offsets.getDataType()),
        batchSize,
        std::move(hostOffsets));
}

vector<float> runForwardWithRaggedRowPartitionRuntime(Impl::NetworkInput& physicalInput,
                                           Impl::NetworkInput& physicalRaggedOffsetsInput,
                                           Impl::NetworkOutput& physicalOutput,
                                           Impl::Tensor& featureInHost,
                                           Impl::Tensor& raggedOffsetsHost,
                                           uint32_t batchSize) {
    if (!physicalInput.getFeatureOutput().has_value() || !physicalRaggedOffsetsInput.getFeatureOutput().has_value()) {
        throw std::runtime_error("Ragged attention direct-physical helper requires placed values and offsets inputs.");
    }

    uint64_t activeRows = 0;
    if (raggedOffsetsHost.getDataType() == DataType::UINT32) {
        activeRows = raggedOffsetsHost.getMemPtr<uint32_t>()[batchSize];
    } else if (raggedOffsetsHost.getDataType() == DataType::UINT64) {
        activeRows = raggedOffsetsHost.getMemPtr<uint64_t>()[batchSize];
    } else {
        throw std::runtime_error("Ragged attention test requires canonical UINT32/UINT64 offsets.");
    }

    const uint64_t maxTotalValues = physicalInput.getFeatureOutput()->getDimensions().front();

    // Keep the packed values payload untouched so poison in inactive capacity
    // reaches Attention. The row-partition edge separately publishes the host
    // active-row count required by host-dispatched packed consumers.
    physicalInput.forward(featureInHost, false, batchSize);
    forwardPhysicalRowPartitionOffsets(
        physicalRaggedOffsetsInput, raggedOffsetsHost, batchSize, maxTotalValues, activeRows);
    Event featureOutReadyEvent = physicalOutput.getOutputReadyEvent();
    featureOutReadyEvent.synchronize();
    return readCpuTensor(physicalOutput.getFeatureOutput().value());
}

uint64_t idx3(uint32_t d0, uint32_t d1, uint32_t d2, uint32_t dim1, uint32_t dim2) {
    return (static_cast<uint64_t>(d0) * dim1 + d1) * dim2 + d2;
}

uint64_t idx4(uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3, uint32_t dim1, uint32_t dim2, uint32_t dim3) {
    return ((static_cast<uint64_t>(d0) * dim1 + d1) * dim2 + d2) * dim3 + d3;
}

uint64_t idxBshd(uint32_t b, uint32_t s, uint32_t h, uint32_t d, uint32_t sequenceLength, uint32_t heads, uint32_t dim) {
    return ((static_cast<uint64_t>(b) * sequenceLength + s) * heads + h) * dim + d;
}

struct AttentionReferenceCase {
    uint32_t batchSize;
    uint32_t sequenceLength;
    uint32_t inputFeatures;
    uint32_t outputFeatures;
    uint32_t numHeads;
    uint32_t numKeyValueHeads;
    uint32_t headDim;
    uint32_t valueDim;
    bool hasBias = false;
    bool useRope = false;
    Impl::RotaryPositionEmbeddingOptions ropeOptions;
    optional<int64_t> queryRopePositionOffset;
    optional<int64_t> keyRopePositionOffset;
    Impl::AttentionMaskKind maskKind = Impl::AttentionMaskKind::None;
    int64_t diagonalLeftBound = 0;
    int64_t diagonalRightBound = 0;
    bool useAlibiMask = false;
    float attentionScale = 1.0f;
    vector<int32_t> sequenceLengths;
    DataType dataType = DataType::FP16;
};

struct AttentionReferenceInputs {
    vector<float> featureInput;
    vector<float> queryWeights;
    vector<float> keyWeights;
    vector<float> valueWeights;
    vector<float> outputWeights;
    vector<float> queryBias;
    vector<float> keyBias;
    vector<float> valueBias;
    vector<float> outputBias;
};

uint32_t qWidth(const AttentionReferenceCase& c) { return c.numHeads * c.headDim; }
uint32_t kWidth(const AttentionReferenceCase& c) { return c.numKeyValueHeads * c.headDim; }
uint32_t vWidth(const AttentionReferenceCase& c) { return c.numKeyValueHeads * c.valueDim; }
uint32_t mergedWidth(const AttentionReferenceCase& c) { return c.numHeads * c.valueDim; }

uint32_t effectiveSequenceLength(const AttentionReferenceCase& c, uint32_t batch) {
    if (c.sequenceLengths.empty())
        return c.sequenceLength;
    return static_cast<uint32_t>(c.sequenceLengths.at(batch));
}
vector<float> makePatternVector(uint64_t count, float scale, int64_t a, int64_t b, int64_t modulus) {
    vector<float> values(count, 0.0f);
    for (uint64_t i = 0; i < count; ++i) {
        const int64_t centered = static_cast<int64_t>((a * static_cast<int64_t>(i) + b) % modulus) - (modulus / 2);
        values[i] = scale * static_cast<float>(centered);
    }
    return values;
}

AttentionReferenceInputs makeAttentionReferenceInputs(const AttentionReferenceCase& c) {
    AttentionReferenceInputs inputs;
    inputs.featureInput.resize(static_cast<uint64_t>(c.batchSize) * c.sequenceLength * c.inputFeatures, 0.0f);
    for (uint32_t b = 0; b < c.batchSize; ++b) {
        for (uint32_t s = 0; s < c.sequenceLength; ++s) {
            for (uint32_t f = 0; f < c.inputFeatures; ++f) {
                const float signedFeature = static_cast<float>(static_cast<int32_t>(f % 9) - 4);
                inputs.featureInput[idx3(b, s, f, c.sequenceLength, c.inputFeatures)] =
                    0.18f + 0.071f * static_cast<float>(b) + 0.093f * static_cast<float>(s) + 0.011f * signedFeature;
            }
        }
    }

    inputs.queryWeights = makePatternVector(static_cast<uint64_t>(c.inputFeatures) * qWidth(c), 0.010f, 37, 5, 17);
    inputs.keyWeights = makePatternVector(static_cast<uint64_t>(c.inputFeatures) * kWidth(c), 0.011f, 29, 3, 19);
    inputs.valueWeights = makePatternVector(static_cast<uint64_t>(c.inputFeatures) * vWidth(c), 0.013f, 31, 7, 23);
    inputs.outputWeights = makePatternVector(static_cast<uint64_t>(mergedWidth(c)) * c.outputFeatures, 0.009f, 41, 11, 29);

    // Add identity-like diagonals on top of the deterministic background.  This keeps the reference numerically
    // well-conditioned and makes head/sequence mixups produce large, easy-to-debug differences.
    for (uint32_t h = 0; h < c.numHeads; ++h) {
        for (uint32_t d = 0; d < c.headDim; ++d) {
            const uint32_t inFeature = (h * c.valueDim + d) % c.inputFeatures;
            inputs.queryWeights[static_cast<uint64_t>(inFeature) * qWidth(c) + h * c.headDim + d] += 0.19f + 0.003f * d;
        }
    }
    for (uint32_t kvh = 0; kvh < c.numKeyValueHeads; ++kvh) {
        const uint32_t firstQueryHeadForKv = kvh * (c.numHeads / c.numKeyValueHeads);
        for (uint32_t d = 0; d < c.headDim; ++d) {
            const uint32_t inFeature = (firstQueryHeadForKv * c.valueDim + d) % c.inputFeatures;
            inputs.keyWeights[static_cast<uint64_t>(inFeature) * kWidth(c) + kvh * c.headDim + d] += 0.17f + 0.002f * d;
        }
        for (uint32_t d = 0; d < c.valueDim; ++d) {
            const uint32_t inFeature = (firstQueryHeadForKv * c.valueDim + d) % c.inputFeatures;
            inputs.valueWeights[static_cast<uint64_t>(inFeature) * vWidth(c) + kvh * c.valueDim + d] += 0.82f;
        }
    }
    for (uint32_t i = 0; i < std::min<uint32_t>(mergedWidth(c), c.outputFeatures); ++i)
        inputs.outputWeights[static_cast<uint64_t>(i) * c.outputFeatures + i] += 0.74f;

    if (c.hasBias) {
        inputs.queryBias = makePatternVector(qWidth(c), 0.006f, 5, 1, 13);
        inputs.keyBias = makePatternVector(kWidth(c), 0.005f, 7, 2, 11);
        inputs.valueBias = makePatternVector(vWidth(c), 0.007f, 11, 3, 17);
        inputs.outputBias = makePatternVector(c.outputFeatures, 0.008f, 13, 4, 19);
    }

    inputs.featureInput = castVectorToStorage(std::move(inputs.featureInput), c.dataType);
    inputs.queryWeights = castVectorToStorage(std::move(inputs.queryWeights), c.dataType);
    inputs.keyWeights = castVectorToStorage(std::move(inputs.keyWeights), c.dataType);
    inputs.valueWeights = castVectorToStorage(std::move(inputs.valueWeights), c.dataType);
    inputs.outputWeights = castVectorToStorage(std::move(inputs.outputWeights), c.dataType);
    if (c.hasBias) {
        inputs.queryBias = castVectorToStorage(std::move(inputs.queryBias), c.dataType);
        inputs.keyBias = castVectorToStorage(std::move(inputs.keyBias), c.dataType);
        inputs.valueBias = castVectorToStorage(std::move(inputs.valueBias), c.dataType);
        inputs.outputBias = castVectorToStorage(std::move(inputs.outputBias), c.dataType);
    }
    return inputs;
}

AttentionReferenceInputs makeRopeLayoutSentinelInputs(const AttentionReferenceCase& c) {
    if (c.numHeads != c.numKeyValueHeads || c.headDim != c.valueDim || c.inputFeatures != qWidth(c) || c.outputFeatures != mergedWidth(c) ||
        c.hasBias) {
        throw std::runtime_error("RoPE layout sentinel input helper expects bias-free MHA with identity-sized projections.");
    }

    AttentionReferenceInputs inputs;
    inputs.featureInput.resize(static_cast<uint64_t>(c.batchSize) * c.sequenceLength * c.inputFeatures, 0.0f);
    for (uint32_t b = 0; b < c.batchSize; ++b) {
        for (uint32_t s = 0; s < c.sequenceLength; ++s) {
            for (uint32_t h = 0; h < c.numHeads; ++h) {
                for (uint32_t d = 0; d < c.headDim; ++d) {
                    float value = 0.20f * static_cast<float>(b + 1) + 0.70f * static_cast<float>(s + 1) +
                                  0.11f * static_cast<float>(h + 1) + 0.03f * static_cast<float>(d + 1);
                    if ((d & 1U) != 0U) {
                        value *= -0.80f;
                    }
                    inputs.featureInput[idx3(b, s, h * c.headDim + d, c.sequenceLength, c.inputFeatures)] = value;
                }
            }
        }
    }

    inputs.queryWeights.resize(static_cast<uint64_t>(c.inputFeatures) * qWidth(c), 0.0f);
    inputs.keyWeights.resize(static_cast<uint64_t>(c.inputFeatures) * kWidth(c), 0.0f);
    inputs.valueWeights.resize(static_cast<uint64_t>(c.inputFeatures) * vWidth(c), 0.0f);
    inputs.outputWeights.resize(static_cast<uint64_t>(mergedWidth(c)) * c.outputFeatures, 0.0f);
    for (uint32_t i = 0; i < c.inputFeatures; ++i) {
        inputs.queryWeights[static_cast<uint64_t>(i) * qWidth(c) + i] = 1.0f;
        inputs.keyWeights[static_cast<uint64_t>(i) * kWidth(c) + i] = 1.0f;
        inputs.valueWeights[static_cast<uint64_t>(i) * vWidth(c) + i] = 1.0f;
        inputs.outputWeights[static_cast<uint64_t>(i) * c.outputFeatures + i] = 1.0f;
    }

    inputs.featureInput = castVectorToStorage(std::move(inputs.featureInput), c.dataType);
    inputs.queryWeights = castVectorToStorage(std::move(inputs.queryWeights), c.dataType);
    inputs.keyWeights = castVectorToStorage(std::move(inputs.keyWeights), c.dataType);
    inputs.valueWeights = castVectorToStorage(std::move(inputs.valueWeights), c.dataType);
    inputs.outputWeights = castVectorToStorage(std::move(inputs.outputWeights), c.dataType);
    return inputs;
}

AttentionReferenceInputs makeAlibiSentinelInputs(const AttentionReferenceCase& c) {
    if (c.numHeads != c.numKeyValueHeads || c.headDim != c.valueDim || c.inputFeatures < mergedWidth(c) ||
        c.outputFeatures > mergedWidth(c) || c.hasBias || c.useRope) {
        throw std::runtime_error(
            "ALiBi sentinel input helper expects bias-free non-RoPE MHA with input/output widths compatible with the merged head width.");
    }

    AttentionReferenceInputs inputs;
    inputs.featureInput.resize(static_cast<uint64_t>(c.batchSize) * c.sequenceLength * c.inputFeatures, 0.0f);
    for (uint32_t b = 0; b < c.batchSize; ++b) {
        for (uint32_t s = 0; s < c.sequenceLength; ++s) {
            for (uint32_t h = 0; h < c.numHeads; ++h) {
                for (uint32_t d = 0; d < c.valueDim; ++d) {
                    const uint32_t f = h * c.valueDim + d;
                    inputs.featureInput[idx3(b, s, f, c.sequenceLength, c.inputFeatures)] =
                        0.05f * static_cast<float>(b + 1) + 0.40f * static_cast<float>(s + 1) + 0.03f * static_cast<float>(h + 1) +
                        0.002f * static_cast<float>(d + 1);
                }
            }
        }
    }

    inputs.queryWeights.resize(static_cast<uint64_t>(c.inputFeatures) * qWidth(c), 0.0f);
    inputs.keyWeights.resize(static_cast<uint64_t>(c.inputFeatures) * kWidth(c), 0.0f);
    inputs.valueWeights.resize(static_cast<uint64_t>(c.inputFeatures) * vWidth(c), 0.0f);
    inputs.outputWeights.resize(static_cast<uint64_t>(mergedWidth(c)) * c.outputFeatures, 0.0f);

    // Keep Q/K logits at zero so the no-ALiBi reference is a uniform average over the causal prefix.
    // Value/output identity projections make the ALiBi preference for recent keys directly visible in feature_output.
    for (uint32_t i = 0; i < mergedWidth(c); ++i) {
        inputs.valueWeights[static_cast<uint64_t>(i) * vWidth(c) + i] = 1.0f;
        if (i < c.outputFeatures) {
            inputs.outputWeights[static_cast<uint64_t>(i) * c.outputFeatures + i] = 1.0f;
        }
    }

    inputs.featureInput = castVectorToStorage(std::move(inputs.featureInput), c.dataType);
    inputs.queryWeights = castVectorToStorage(std::move(inputs.queryWeights), c.dataType);
    inputs.keyWeights = castVectorToStorage(std::move(inputs.keyWeights), c.dataType);
    inputs.valueWeights = castVectorToStorage(std::move(inputs.valueWeights), c.dataType);
    inputs.outputWeights = castVectorToStorage(std::move(inputs.outputWeights), c.dataType);
    return inputs;
}

vector<float> projectToBhsd(const vector<float>& featureInput,
                            const vector<float>& weights,
                            const vector<float>* bias,
                            uint32_t batchSize,
                            uint32_t sequenceLength,
                            uint32_t inputFeatures,
                            uint32_t heads,
                            uint32_t dim,
                            DataType dataType) {
    const uint32_t width = heads * dim;
    vector<float> out(static_cast<uint64_t>(batchSize) * heads * sequenceLength * dim, 0.0f);
    for (uint32_t b = 0; b < batchSize; ++b) {
        for (uint32_t s = 0; s < sequenceLength; ++s) {
            for (uint32_t h = 0; h < heads; ++h) {
                for (uint32_t d = 0; d < dim; ++d) {
                    const uint32_t o = h * dim + d;
                    float sum = bias == nullptr ? 0.0f : (*bias)[o];
                    for (uint32_t f = 0; f < inputFeatures; ++f) {
                        sum += featureInput[idx3(b, s, f, sequenceLength, inputFeatures)] * weights[static_cast<uint64_t>(f) * width + o];
                    }
                    out[idx4(b, h, s, d, heads, sequenceLength, dim)] = castToStorage(sum, dataType);
                }
            }
        }
    }
    return out;
}

void applyRopeInPlace(vector<float>& bhsd,
                      const AttentionReferenceCase& c,
                      uint32_t heads,
                      uint32_t dim,
                      int64_t positionOffset) {
    Impl::RotaryPositionEmbeddingOptions opts = c.ropeOptions;
    opts.position_offset = positionOffset;
    const uint64_t rotaryDim = opts.rotary_dim == 0 ? dim : opts.rotary_dim;
    ASSERT_TRUE(rotaryDim > 0 && rotaryDim <= dim && (rotaryDim % 2) == 0);

    const vector<float> in = bhsd;
    for (uint32_t b = 0; b < c.batchSize; ++b) {
        for (uint32_t h = 0; h < heads; ++h) {
            for (uint32_t s = 0; s < c.sequenceLength; ++s) {
                float ropePosition = static_cast<float>(s) + static_cast<float>(opts.position_offset);
                if (opts.scaling_kind == Impl::RotaryScalingKind::Linear) {
                    ropePosition /= static_cast<float>(opts.scaling_factor);
                }
                float ropeBase = static_cast<float>(opts.base);
                const uint32_t logicalBatchMaxSequenceLength =
                    c.sequenceLengths.empty()
                        ? c.sequenceLength
                        : static_cast<uint32_t>(*std::max_element(c.sequenceLengths.begin(), c.sequenceLengths.end()));
                const int64_t queryOffset = c.queryRopePositionOffset.value_or(c.ropeOptions.position_offset);
                const int64_t keyOffset = c.keyRopePositionOffset.value_or(c.ropeOptions.position_offset);
                const float ropeSeqLen = std::max(
                    std::max(static_cast<float>(logicalBatchMaxSequenceLength) +
                                 static_cast<float>(std::max<int64_t>(0, queryOffset)),
                             static_cast<float>(logicalBatchMaxSequenceLength) +
                                 static_cast<float>(std::max<int64_t>(0, keyOffset))),
                    1.0f);
                if (opts.scaling_kind == Impl::RotaryScalingKind::DynamicNTK) {
                    const float ropeOriginalMax = static_cast<float>(opts.original_max_position_embeddings);
                    if (ropeSeqLen > ropeOriginalMax && rotaryDim > 2) {
                        const float ratio = static_cast<float>(opts.scaling_factor) * ropeSeqLen / ropeOriginalMax -
                                            (static_cast<float>(opts.scaling_factor) - 1.0f);
                        ropeBase *= powf(ratio, static_cast<float>(rotaryDim) / static_cast<float>(rotaryDim - 2));
                    }
                }
                for (uint32_t d = 0; d < dim; ++d) {
                    const uint64_t outIndex = idx4(b, h, s, d, heads, c.sequenceLength, dim);
                    if (d >= rotaryDim) {
                        bhsd[outIndex] = in[outIndex];
                        continue;
                    }
                    const uint64_t halfDim = rotaryDim / 2;
                    const bool firstLane = opts.interleaved ? ((d & 1U) == 0U) : (d < halfDim);
                    const uint64_t pairIndex = opts.interleaved ? (d >> 1U) : (d < halfDim ? d : d - halfDim);
                    const uint64_t peerDelta = opts.interleaved ? 1U : halfDim;
                    const uint32_t peerD = static_cast<uint32_t>(firstLane ? d + peerDelta : d - peerDelta);
                    float ropeFreq =
                        powf(ropeBase, -2.0f * static_cast<float>(pairIndex) / static_cast<float>(rotaryDim));
                    if (opts.scaling_kind == Impl::RotaryScalingKind::LongRope) {
                        const bool useLongFactors = ropeSeqLen > static_cast<float>(opts.original_max_position_embeddings);
                        const float factor = static_cast<float>(useLongFactors ? opts.long_rope_long_factors.at(pairIndex)
                                                                             : opts.long_rope_short_factors.at(pairIndex));
                        ropeFreq /= factor;
                    }
                    const float theta = ropePosition * ropeFreq;
                    float sTheta = sinf(theta);
                    const float cTheta = cosf(theta);
                    if (opts.inverse)
                        sTheta = -sTheta;
                    const float current = in[outIndex];
                    const float peer = in[idx4(b, h, s, peerD, heads, c.sequenceLength, dim)];
                    const float rotated = firstLane ? (current * cTheta - peer * sTheta) : (peer * sTheta + current * cTheta);
                    bhsd[outIndex] = castToStorage(rotated, c.dataType);
                }
            }
        }
    }
}

bool attentionKeyAllowed(const AttentionReferenceCase& c, uint32_t queryIndex, uint32_t keyIndex) {
    const int64_t q = static_cast<int64_t>(queryIndex);
    const int64_t k = static_cast<int64_t>(keyIndex);

    switch (c.maskKind) {
        case Impl::AttentionMaskKind::None:
            return true;
        case Impl::AttentionMaskKind::CausalTopLeft:
            return k <= (q + c.diagonalRightBound);
        case Impl::AttentionMaskKind::CausalBottomRight:
            // Attention layer is self-attention today, so query length and KV length are the same; bottom-right
            // diagonal alignment numerically matches top-left alignment, but still exercises the cuDNN option path.
            return k <= q;
        case Impl::AttentionMaskKind::SlidingWindowTopLeft:
            return k > (q - c.diagonalLeftBound) && k <= (q + c.diagonalRightBound);
        case Impl::AttentionMaskKind::SlidingWindowBottomRight:
            return k > (q - c.diagonalLeftBound) && k <= (q + c.diagonalRightBound);
        default:
            throw std::runtime_error("Unsupported mask kind in Attention API CPU reference test.");
    }
}

float alibiSlope(uint32_t numHeads, uint32_t head) {
    const uint32_t closestPowerOfTwo = 1U << static_cast<uint32_t>(std::floor(std::log2(static_cast<float>(numHeads))));
    if (head < closestPowerOfTwo) {
        const float base = std::pow(2.0f, -8.0f / static_cast<float>(closestPowerOfTwo));
        return std::pow(base, static_cast<float>(head + 1));
    }

    const float extraBase = std::pow(2.0f, -4.0f / static_cast<float>(closestPowerOfTwo));
    const uint32_t extraIndex = head - closestPowerOfTwo;
    return std::pow(extraBase, static_cast<float>(1 + 2 * extraIndex));
}

float alibiBias(uint32_t numHeads, uint32_t head, uint32_t queryIndex, uint32_t keyIndex) {
    return alibiSlope(numHeads, head) * (static_cast<float>(static_cast<int64_t>(keyIndex) - static_cast<int64_t>(queryIndex)));
}

vector<float> sdpaReference(const vector<float>& q, const vector<float>& k, const vector<float>& v, const AttentionReferenceCase& c) {
    vector<float> out(static_cast<uint64_t>(c.batchSize) * c.numHeads * c.sequenceLength * c.valueDim, 0.0f);
    const uint32_t headsPerKvHead = c.numHeads / c.numKeyValueHeads;
    for (uint32_t b = 0; b < c.batchSize; ++b) {
        const uint32_t validLength = effectiveSequenceLength(c, b);
        for (uint32_t h = 0; h < c.numHeads; ++h) {
            const uint32_t kvHead = h / headsPerKvHead;
            for (uint32_t sq = 0; sq < c.sequenceLength; ++sq) {
                if (sq >= validLength)
                    continue;
                vector<float> scores(c.sequenceLength, -std::numeric_limits<float>::infinity());
                float maxScore = -std::numeric_limits<float>::infinity();
                for (uint32_t sk = 0; sk < c.sequenceLength; ++sk) {
                    if (sk >= validLength || !attentionKeyAllowed(c, sq, sk))
                        continue;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < c.headDim; ++d) {
                        dot += q[idx4(b, h, sq, d, c.numHeads, c.sequenceLength, c.headDim)] *
                               k[idx4(b, kvHead, sk, d, c.numKeyValueHeads, c.sequenceLength, c.headDim)];
                    }
                    scores[sk] = dot * c.attentionScale;
                    if (c.useAlibiMask)
                        scores[sk] += alibiBias(c.numHeads, h, sq, sk);
                    maxScore = std::max(maxScore, scores[sk]);
                }

                float denom = 0.0f;
                for (uint32_t sk = 0; sk < c.sequenceLength; ++sk) {
                    if (scores[sk] == -std::numeric_limits<float>::infinity())
                        continue;
                    scores[sk] = expf(scores[sk] - maxScore);
                    denom += scores[sk];
                }
                for (uint32_t dv = 0; dv < c.valueDim; ++dv) {
                    float sum = 0.0f;
                    for (uint32_t sk = 0; sk < c.sequenceLength; ++sk) {
                        if (scores[sk] == -std::numeric_limits<float>::infinity())
                            continue;
                        sum += (scores[sk] / denom) * v[idx4(b, kvHead, sk, dv, c.numKeyValueHeads, c.sequenceLength, c.valueDim)];
                    }
                    out[idx4(b, h, sq, dv, c.numHeads, c.sequenceLength, c.valueDim)] = castToStorage(sum, c.dataType);
                }
            }
        }
    }
    return out;
}

vector<float> bhsdSemanticToBshdStorage(
    const vector<float>& bhsd, uint32_t batchSize, uint32_t sequenceLength, uint32_t heads, uint32_t dim) {
    vector<float> storage(static_cast<uint64_t>(batchSize) * sequenceLength * heads * dim, 0.0f);
    for (uint32_t b = 0; b < batchSize; ++b) {
        for (uint32_t h = 0; h < heads; ++h) {
            for (uint32_t s = 0; s < sequenceLength; ++s) {
                for (uint32_t d = 0; d < dim; ++d) {
                    storage[idxBshd(b, s, h, d, sequenceLength, heads, dim)] = bhsd[idx4(b, h, s, d, heads, sequenceLength, dim)];
                }
            }
        }
    }
    return storage;
}

vector<float> bshdStorageToBhsdSemantic(
    const vector<float>& storage, uint32_t batchSize, uint32_t sequenceLength, uint32_t heads, uint32_t dim) {
    vector<float> bhsd(static_cast<uint64_t>(batchSize) * heads * sequenceLength * dim, 0.0f);
    for (uint32_t b = 0; b < batchSize; ++b) {
        for (uint32_t h = 0; h < heads; ++h) {
            for (uint32_t s = 0; s < sequenceLength; ++s) {
                for (uint32_t d = 0; d < dim; ++d) {
                    bhsd[idx4(b, h, s, d, heads, sequenceLength, dim)] = storage[idxBshd(b, s, h, d, sequenceLength, heads, dim)];
                }
            }
        }
    }
    return bhsd;
}

vector<uint32_t> canonicalRaggedRowOffsets(const vector<int32_t>& lengths) {
    vector<uint32_t> offsets(lengths.size() + 1, 0);
    uint64_t cursor = 0;
    constexpr uint64_t MAX_UINT32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
    for (uint64_t i = 0; i < lengths.size(); ++i) {
        if (lengths[i] < 0)
            throw std::invalid_argument("Ragged sequence lengths must be non-negative.");

        const uint64_t length = static_cast<uint64_t>(lengths[i]);
        if (length > MAX_UINT32 - cursor)
            throw std::overflow_error("Canonical ragged row offsets exceed UINT32 capacity.");

        cursor += length;
        offsets[i + 1] = static_cast<uint32_t>(cursor);
    }
    return offsets;
}

vector<float> packBsfRaggedStorage(const vector<float>& dense,
                                   const vector<int32_t>& lengths,
                                   uint32_t batchSize,
                                   uint32_t sequenceLength,
                                   uint32_t width) {
    vector<float> packed(static_cast<uint64_t>(batchSize) * sequenceLength * width, 0.0f);
    uint64_t cursor = 0;
    for (uint32_t b = 0; b < batchSize; ++b) {
        const uint32_t valid = static_cast<uint32_t>(lengths.at(b));
        for (uint32_t s = 0; s < valid; ++s) {
            const uint64_t src = idx3(b, s, 0, sequenceLength, width);
            std::copy(dense.begin() + src, dense.begin() + src + width, packed.begin() + cursor);
            cursor += width;
        }
    }
    return packed;
}

vector<float> packedBsfRaggedValidValues(const vector<float>& storage, const vector<int32_t>& lengths, uint32_t width) {
    vector<float> values;
    for (int32_t length : lengths) {
        values.resize(values.size() + static_cast<uint64_t>(length) * width);
    }
    std::copy(storage.begin(), storage.begin() + values.size(), values.begin());
    return values;
}

vector<float> mergeBhsdToBsd(const vector<float>& bhsd, const AttentionReferenceCase& c) {
    vector<float> merged(static_cast<uint64_t>(c.batchSize) * c.sequenceLength * mergedWidth(c), 0.0f);
    for (uint32_t b = 0; b < c.batchSize; ++b) {
        for (uint32_t s = 0; s < c.sequenceLength; ++s) {
            for (uint32_t h = 0; h < c.numHeads; ++h) {
                for (uint32_t d = 0; d < c.valueDim; ++d) {
                    merged[idx3(b, s, h * c.valueDim + d, c.sequenceLength, mergedWidth(c))] =
                        bhsd[idx4(b, h, s, d, c.numHeads, c.sequenceLength, c.valueDim)];
                }
            }
        }
    }
    return merged;
}

vector<float> outputProjectionReference(const vector<float>& merged,
                                        const AttentionReferenceInputs& inputs,
                                        const AttentionReferenceCase& c) {
    vector<float> out(static_cast<uint64_t>(c.batchSize) * c.sequenceLength * c.outputFeatures, 0.0f);
    for (uint32_t b = 0; b < c.batchSize; ++b) {
        for (uint32_t s = 0; s < c.sequenceLength; ++s) {
            for (uint32_t o = 0; o < c.outputFeatures; ++o) {
                float sum = c.hasBias ? inputs.outputBias[o] : 0.0f;
                for (uint32_t i = 0; i < mergedWidth(c); ++i) {
                    sum += merged[idx3(b, s, i, c.sequenceLength, mergedWidth(c))] *
                           inputs.outputWeights[static_cast<uint64_t>(i) * c.outputFeatures + o];
                }
                out[idx3(b, s, o, c.sequenceLength, c.outputFeatures)] = castToStorage(sum, c.dataType);
            }
        }
    }
    return out;
}

vector<float> attentionLayerReference(const AttentionReferenceInputs& inputs, const AttentionReferenceCase& c) {
    const vector<float>* qBias = c.hasBias ? &inputs.queryBias : nullptr;
    const vector<float>* kBias = c.hasBias ? &inputs.keyBias : nullptr;
    const vector<float>* vBias = c.hasBias ? &inputs.valueBias : nullptr;
    vector<float> q = projectToBhsd(
        inputs.featureInput, inputs.queryWeights, qBias, c.batchSize, c.sequenceLength, c.inputFeatures, c.numHeads, c.headDim, c.dataType);
    vector<float> k = projectToBhsd(inputs.featureInput,
                                    inputs.keyWeights,
                                    kBias,
                                    c.batchSize,
                                    c.sequenceLength,
                                    c.inputFeatures,
                                    c.numKeyValueHeads,
                                    c.headDim,
                                    c.dataType);
    vector<float> v = projectToBhsd(inputs.featureInput,
                                    inputs.valueWeights,
                                    vBias,
                                    c.batchSize,
                                    c.sequenceLength,
                                    c.inputFeatures,
                                    c.numKeyValueHeads,
                                    c.valueDim,
                                    c.dataType);
    if (c.useRope) {
        applyRopeInPlace(q, c, c.numHeads, c.headDim, c.queryRopePositionOffset.value_or(c.ropeOptions.position_offset));
        applyRopeInPlace(k, c, c.numKeyValueHeads, c.headDim, c.keyRopePositionOffset.value_or(c.ropeOptions.position_offset));
    }
    return outputProjectionReference(mergeBhsdToBsd(sdpaReference(q, k, v, c), c), inputs, c);
}

vector<float> attentionLayerReferenceWithRopeAppliedAfterBadBshdReinterpret(const AttentionReferenceInputs& inputs,
                                                                            const AttentionReferenceCase& c) {
    const vector<float>* qBias = c.hasBias ? &inputs.queryBias : nullptr;
    const vector<float>* kBias = c.hasBias ? &inputs.keyBias : nullptr;
    const vector<float>* vBias = c.hasBias ? &inputs.valueBias : nullptr;
    vector<float> q = projectToBhsd(
        inputs.featureInput, inputs.queryWeights, qBias, c.batchSize, c.sequenceLength, c.inputFeatures, c.numHeads, c.headDim, c.dataType);
    vector<float> k = projectToBhsd(inputs.featureInput,
                                    inputs.keyWeights,
                                    kBias,
                                    c.batchSize,
                                    c.sequenceLength,
                                    c.inputFeatures,
                                    c.numKeyValueHeads,
                                    c.headDim,
                                    c.dataType);
    vector<float> v = projectToBhsd(inputs.featureInput,
                                    inputs.valueWeights,
                                    vBias,
                                    c.batchSize,
                                    c.sequenceLength,
                                    c.inputFeatures,
                                    c.numKeyValueHeads,
                                    c.valueDim,
                                    c.dataType);

    vector<float> qStorage = bhsdSemanticToBshdStorage(q, c.batchSize, c.sequenceLength, c.numHeads, c.headDim);
    vector<float> kStorage = bhsdSemanticToBshdStorage(k, c.batchSize, c.sequenceLength, c.numKeyValueHeads, c.headDim);

    // This intentionally models the layout bug we want the end-to-end test to catch: RoPE is applied by a
    // generic dense op after BSHD projection storage has been reinterpreted as dense [B,H,S,D] metadata.
    // The subsequent SDPA call still reads the buffer through BSHD strides, so the sequence/head positions
    // seen by RoPE and attention disagree.
    applyRopeInPlace(qStorage, c, c.numHeads, c.headDim, c.queryRopePositionOffset.value_or(c.ropeOptions.position_offset));
    applyRopeInPlace(kStorage, c, c.numKeyValueHeads, c.headDim, c.keyRopePositionOffset.value_or(c.ropeOptions.position_offset));

    q = bshdStorageToBhsdSemantic(qStorage, c.batchSize, c.sequenceLength, c.numHeads, c.headDim);
    k = bshdStorageToBhsdSemantic(kStorage, c.batchSize, c.sequenceLength, c.numKeyValueHeads, c.headDim);
    return outputProjectionReference(mergeBhsdToBsd(sdpaReference(q, k, v, c), c), inputs, c);
}

void setAttentionParameters(const shared_ptr<Impl::CustomLayer>& physicalAttention,
                            const AttentionReferenceInputs& inputs,
                            const AttentionReferenceCase& c,
                            Stream& stream) {
    setParameterTensor(physicalAttention->getParameter("query_weights"), inputs.queryWeights, stream);
    setParameterTensor(physicalAttention->getParameter("key_weights"), inputs.keyWeights, stream);
    setParameterTensor(physicalAttention->getParameter("value_weights"), inputs.valueWeights, stream);
    setParameterTensor(physicalAttention->getParameter("output_weights"), inputs.outputWeights, stream);
    if (c.hasBias) {
        setParameterTensor(physicalAttention->getParameter("query_bias"), inputs.queryBias, stream);
        setParameterTensor(physicalAttention->getParameter("key_bias"), inputs.keyBias, stream);
        setParameterTensor(physicalAttention->getParameter("value_bias"), inputs.valueBias, stream);
        setParameterTensor(physicalAttention->getParameter("output_bias"), inputs.outputBias, stream);
    }
    stream.synchronize();
}

void runAttentionApiReferenceCaseWithInputs(const std::string& networkName,
                                            const AttentionReferenceCase& c,
                                            const AttentionReferenceInputs& inputs,
                                            float atol = 9e-2f,
                                            float rtol = 9e-2f) {
    Api::Network network(networkName);
    Api::NetworkInput input = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("tokens")
                                  .dimensions({c.sequenceLength, c.inputFeatures})
                                  .dataType(c.dataType)
                                  .build();
    Api::Attention::Builder builder;
    builder.network(network)
        .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
        .numHeads(c.numHeads)
        .numKeyValueHeads(c.numKeyValueHeads)
        .headDim(c.headDim)
        .valueDim(c.valueDim)
        .outputFeatures(c.outputFeatures)
        .hasBias(c.hasBias)
        .maskKind(c.maskKind)
        .diagonalLeftBound(c.diagonalLeftBound)
        .diagonalRightBound(c.diagonalRightBound)
        .useAlibiMask(c.useAlibiMask)
        .weightsDataType(c.dataType)
        .computeDataType(DataType::FP32)
        .outputDataType(c.dataType)
        .attentionScale(c.attentionScale);
    if (c.useRope) {
        builder.ropeOptions(c.ropeOptions);
        if (c.queryRopePositionOffset.has_value()) {
            builder.queryRopePositionOffset(c.queryRopePositionOffset.value());
        }
        if (c.keyRopePositionOffset.has_value()) {
            builder.keyRopePositionOffset(c.keyRopePositionOffset.value());
        }
    }
    Api::Attention attention = builder.build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(attention.getOutput("feature_output"))
                                    .dataType(c.dataType)
                                    .build();

    PlacedAttentionFixture fixture = placeSingleAttentionNetwork(network, input, output, attention, c.batchSize, true);
    Stream stream = fixture.physicalAttention->getStreams()[0];
    setAttentionParameters(fixture.physicalAttention, inputs, c, stream);

    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(c.dataType, {c.batchSize, c.sequenceLength, c.inputFeatures}));
    writeCpuTensor(featureInHost, inputs.featureInput);

    const vector<float> expected = attentionLayerReference(inputs, c);
    const vector<float> actual = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, c.batchSize);
    expectAllClose(actual, expected, atol, rtol);
}

void runAttentionApiReferenceCase(const std::string& networkName, const AttentionReferenceCase& c, float atol = 9e-2f, float rtol = 9e-2f) {
    runAttentionApiReferenceCaseWithInputs(networkName, c, makeAttentionReferenceInputs(c), atol, rtol);
}

vector<float> deterministicValues(uint64_t count, float scale, float phase) {
    vector<float> values(count);
    for (uint64_t i = 0; i < count; ++i) {
        values[i] = scale * std::sin((static_cast<float>(i) + 1.0f) * (0.17f + phase));
    }
    return values;
}

float deterministicParameterPhase(const string& parameterName) {
    uint32_t accumulator = 0;
    for (unsigned char c : parameterName) {
        accumulator = accumulator * 131U + c;
    }
    return 0.001f * static_cast<float>(1U + accumulator % 251U);
}

struct ResidualAttentionTrainingResult {
    vector<float> output;
    vector<float> queryGradient;
    optional<vector<float>> contextGradient;
    optional<vector<float>> residualGradient;
    unordered_map<string, vector<float>> parametersAfter;
    vector<float> residualValues;
    vector<float> upstreamGradient;
    vector<string> nativeBackwardStageKinds;
    vector<Impl::StampedExecutionPlan::AttentionBackwardStateDiagnostic> nativeAttentionBackwardDiagnostics;
    uintptr_t nativeRetainedForwardStateId = 0;
#ifdef THOR_DEBUG
    Impl::CudnnScaledDotProductAttention::TestExecutionCounters attentionExecutionsAfterForward;
    Impl::CudnnScaledDotProductAttention::TestExecutionCounters attentionExecutionsAfterBackward;
#endif
};

struct RaggedAttentionPoisonTrainingResult {
    vector<float> outputActive;
    vector<float> queryGradientActive;
    optional<vector<float>> contextGradient;
    unordered_map<string, vector<float>> parametersAfter;
#ifdef THOR_DEBUG
    Impl::CudnnScaledDotProductAttention::TestExecutionCounters attentionExecutionsAfterForward;
    Impl::CudnnScaledDotProductAttention::TestExecutionCounters attentionExecutionsAfterBackward;
#endif
};

RaggedAttentionPoisonTrainingResult runRaggedQueryAttentionPoisonTrainingCase(
    const string& networkName,
    bool denseContext,
    ThorTest::RaggedInactivePoison inputPoison,
    ThorTest::RaggedInactivePoison upstreamPoison) {
    constexpr uint32_t batchSize = 2;
    constexpr uint64_t queryCapacity = 8;
    constexpr uint64_t activeQueryRows = 5;
    constexpr uint64_t contextLength = 4;
    constexpr uint32_t features = 16;
    const DataType dataType = DataType::FP16;

    shared_ptr<Api::Sgd> sgd =
        Api::Sgd::Builder().initialLearningRate(0.01f).decay(0.0f).momentum(0.0f).build();

    Api::Network network(networkName);
    Api::RaggedTensor query = Api::RaggedNetworkInput::Builder()
                                  .network(network)
                                  .name("query")
                                  .valuesDataType(dataType)
                                  .offsetsDataType(DataType::UINT32)
                                  .trailingDimensions({features})
                                  .maxValuesPerRow(4).build();
    Api::GradientRivet queryRivet =
        Api::GradientRivet::Builder().network(network).tensor(query.getValues()).build();
    Api::RaggedTensor queryForAttention = query.withValues(queryRivet.getFeatureOutput().value());

    optional<Api::NetworkInput> context;
    optional<Api::GradientRivet> contextRivet;
    if (denseContext) {
        context = Api::NetworkInput::Builder()
                      .network(network)
                      .name("context")
                      .dimensions({contextLength, features})
                      .dataType(dataType)
                      .build();
        contextRivet = Api::GradientRivet::Builder()
                           .network(network)
                           .tensor(context->getFeatureOutput().value())
                           .build();
    }

    Api::Attention::Builder builder;
    builder.network(network)
        .queryInput(queryForAttention)
        .numHeads(1)
        .headDim(features)
        .valueDim(features)
        .outputFeatures(features)
        .hasBias(false)
        .sdpaDropoutProbability(0.0f)
        .weightsDataType(dataType)
        .computeDataType(DataType::FP32)
        .outputDataType(dataType)
        .optimizer(sgd);
    if (denseContext) {
        builder.keyInput(contextRivet->getFeatureOutput().value()).valueInput(contextRivet->getFeatureOutput().value());
    } else {
        builder.keyInput(queryForAttention).valueInput(queryForAttention);
    }
    Api::Attention attention = builder.build();
    if (!attention.getRaggedFeatureOutput().has_value()) {
        throw runtime_error("Ragged Attention poison training case expected a ragged output.");
    }

    Api::GradientRivet outputRivet = Api::GradientRivet::Builder()
                                         .network(network)
                                         .tensor(attention.getRaggedFeatureOutput()->getValues())
                                         .build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(outputRivet.getFeatureOutput().value())
                                    .dataType(dataType)
                                    .build();

    vector<Event> initDoneEvents;
    shared_ptr<Api::PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/false);
    synchronizeEvents(initDoneEvents);
    if (placed == nullptr) throw runtime_error("Ragged Attention poison training case failed to place network.");
    Impl::StampedNetwork& stamped = placed->getStampedNetwork(0);

    auto queryValuesInput = stamped.getNamedInput("query.values");
    auto queryOffsetsInput = stamped.getManagedPartitionOffsetsInputForTest(query.getRowPartitionId());
    auto physicalContext = denseContext ? stamped.getNamedInput("context") : nullptr;
    auto physicalAttention =
        dynamic_pointer_cast<Impl::Attention>(stamped.getPhysicalLayerFromApiLayer(attention.getId()));
    auto physicalOutput =
        dynamic_pointer_cast<Impl::NetworkOutput>(stamped.getPhysicalLayerFromApiLayer(output.getId()));
    if (queryValuesInput == nullptr || queryOffsetsInput == nullptr || physicalAttention == nullptr ||
        physicalOutput == nullptr || (denseContext && physicalContext == nullptr)) {
        throw runtime_error("Ragged Attention poison training case failed to resolve physical layers.");
    }
    if (!denseContext) {
        // One tensor feeds the query, key and value ports: the fanout between them sums only the active packed rows.
        auto physicalQueryRivet = stamped.getPhysicalLayerFromApiLayer(queryRivet.getId());
        auto* queryFanout = physicalQueryRivet != nullptr && physicalQueryRivet->getNextLayer().has_value()
                                ? dynamic_cast<Impl::TensorFanout*>(physicalQueryRivet->getNextLayer().value())
                                : nullptr;
        if (queryFanout == nullptr || !queryFanout->sumsActivePackedRowsOnly() ||
            queryFanout->getPackedRowsElementsPerRow() != features) {
            throw runtime_error("Ragged Attention query/key/value fanout does not sum only the active packed rows.");
        }
    }
    const Impl::AttentionNativeExecutionVariantPlans& retainedVariant =
        physicalAttention->getNativeExecutionPlans().at(0, Impl::kPrimaryDynamicExpressionVariant);
    if (!retainedVariant.hasRetainedForward()) {
        throw runtime_error("Ragged Attention training forward did not retain Q/K/V/O/stats during stamping.");
    }

    Stream stream = physicalAttention->getStreams()[0];
    if (!physicalAttention->getGradientUpdateStream().has_value()) {
        throw runtime_error("Ragged Attention poison training case requires a gradient update stream.");
    }
    Stream gradientStream = physicalAttention->getGradientUpdateStream().value();
    for (const string& parameterName : physicalAttention->listParameters()) {
        const shared_ptr<Impl::PhysicalParameter> parameter = physicalAttention->getParameter(parameterName);
        if (parameter == nullptr || !parameter->getStorage().has_value()) {
            throw runtime_error("Ragged Attention poison training case encountered an unbacked parameter.");
        }
        setParameterTensor(parameter,
                           deterministicValues(tensorNumel(parameter->getStorage().value()),
                                               0.04f,
                                               deterministicParameterPhase(parameterName)),
                           stream);
    }
    stream.synchronize();

#ifdef THOR_DEBUG
    Impl::CudnnScaledDotProductAttention::resetTestExecutionCounters();
#endif

    vector<float> queryValues(queryCapacity * features, 0.0f);
    for (uint64_t row = 0; row < activeQueryRows; ++row) {
        for (uint32_t feature = 0; feature < features; ++feature) {
            queryValues[row * features + feature] =
                0.02f * static_cast<float>(1 + row * features + feature);
        }
    }
    ThorTest::poisonInactiveRows(queryValues, activeQueryRows, features, inputPoison);
    Impl::Tensor queryValuesHost(cpuPlacement, Impl::TensorDescriptor(dataType, {queryCapacity, features}));
    writeCpuTensor(queryValuesHost, queryValues);
    Impl::Tensor queryOffsetsHost(cpuPlacement, Impl::TensorDescriptor(DataType::UINT32, {batchSize + 1}));
    writeCpuUint32Tensor(queryOffsetsHost, {0U, 2U, static_cast<uint32_t>(activeQueryRows)});

    optional<Impl::Tensor> contextHost;
    if (denseContext) {
        vector<float> contextValues(batchSize * contextLength * features, 0.0f);
        for (uint64_t i = 0; i < contextValues.size(); ++i) {
            contextValues[i] = 0.015f * static_cast<float>(1 + i);
        }
        contextHost.emplace(cpuPlacement,
                            Impl::TensorDescriptor(dataType, {batchSize, contextLength, features}));
        writeCpuTensor(contextHost.value(), contextValues);
    }

    queryValuesInput->forward(queryValuesHost, false, batchSize);
    forwardPhysicalRowPartitionOffsets(
        *queryOffsetsInput, queryOffsetsHost, batchSize, queryCapacity, activeQueryRows);
    if (denseContext) physicalContext->forward(contextHost.value(), false, batchSize);
    physicalOutput->getOutputReadyEvent().synchronize();

    RaggedAttentionPoisonTrainingResult result;
#ifdef THOR_DEBUG
    result.attentionExecutionsAfterForward = Impl::CudnnScaledDotProductAttention::testExecutionCounters();
#endif
    const vector<float> outputValues = readCpuTensor(physicalOutput->getFeatureOutput().value());
    result.outputActive.assign(outputValues.begin(), outputValues.begin() + activeQueryRows * features);

    if (physicalAttention->getErrorInputs().size() != 1U ||
        !physicalAttention->getErrorInputs().front().has_value()) {
        throw runtime_error("Ragged Attention poison training case expected one downstream error input.");
    }
    Impl::Tensor errorInput = physicalAttention->getErrorInputs().front().value();
    vector<float> upstreamGradient(queryCapacity * features, 0.0f);
    for (uint64_t i = 0; i < activeQueryRows * features; ++i) {
        upstreamGradient[i] = 0.01f * static_cast<float>(1 + (i % features));
    }
    ThorTest::poisonInactiveRows(upstreamGradient, activeQueryRows, features, upstreamPoison);
    Impl::Tensor errorInputHost(cpuPlacement, errorInput.getDescriptor());
    writeCpuTensor(errorInputHost, upstreamGradient);
    errorInput.copyFromAsync(errorInputHost, stream);
    physicalAttention->backward(errorInput, batchSize);

    // CustomLayer errorOutputs is indexed by input port, including structural
    // inputs such as ragged row partitions.  Those structural ports do not
    // produce gradients, so count allocated tensors rather than assuming the
    // vector size equals the number of differentiable inputs.
    const vector<optional<Impl::Tensor>> errorOutputs = physicalAttention->getErrorOutputs();
    // Attention now exposes Q, K, and V as three independent differentiable ports.
    // Structural ragged row-partition ports remain non-differentiable.
    const size_t actualGradientOutputs =
        static_cast<size_t>(std::count_if(errorOutputs.begin(), errorOutputs.end(), [](const auto& errorOutput) {
            return errorOutput.has_value();
        }));
    if (actualGradientOutputs != 3U || errorOutputs.size() < 3U || !errorOutputs.at(0).has_value() ||
        !errorOutputs.at(1).has_value() || !errorOutputs.at(2).has_value()) {
        throw runtime_error("Ragged Attention poison training case produced an unexpected Q/K/V upstream gradient layout.");
    }

    const vector<float> queryPortGradient =
        readCpuTensor(copyTensorToCpu(errorOutputs.at(0).value(), stream));
    const vector<float> keyPortGradient =
        readCpuTensor(copyTensorToCpu(errorOutputs.at(1).value(), stream));
    const vector<float> valuePortGradient =
        readCpuTensor(copyTensorToCpu(errorOutputs.at(2).value(), stream));

    // Report gradients with respect to the logical source tensors used by this test.
    // Self-attention aliases Q=K=V, so its source gradient is dQ+dK+dV.
    // Conventional cross-attention uses an independent Q source and aliases K=V
    // to one context source, so the context gradient is dK+dV.
    const vector<float> queryGradient =
        denseContext ? queryPortGradient : elementwiseSum({queryPortGradient, keyPortGradient, valuePortGradient});
    result.queryGradientActive.assign(
        queryGradient.begin(), queryGradient.begin() + activeQueryRows * features);
    if (denseContext) {
        result.contextGradient = elementwiseSum({keyPortGradient, valuePortGradient});
    }
    for (const string& parameterName : physicalAttention->listParameters()) {
        result.parametersAfter.emplace(
            parameterName,
            readCpuTensor(copyTensorToCpu(
                physicalAttention->getParameter(parameterName)->getStorage().value(), gradientStream)));
    }
    stream.synchronize();
    gradientStream.synchronize();
#ifdef THOR_DEBUG
    result.attentionExecutionsAfterBackward = Impl::CudnnScaledDotProductAttention::testExecutionCounters();
#endif
    return result;
}

void expectRaggedAttentionPoisonTrainingInvariant(bool denseContext) {
    const string mode = denseContext ? "ragged_query_dense_kv" : "fully_ragged_self";
    const RaggedAttentionPoisonTrainingResult positive = runRaggedQueryAttentionPoisonTrainingCase(
        "attention_api_cr3_" + mode + "_positive",
        denseContext,
        ThorTest::RaggedInactivePoison::PositiveFinite,
        ThorTest::RaggedInactivePoison::NegativeFinite);
    const RaggedAttentionPoisonTrainingResult negative = runRaggedQueryAttentionPoisonTrainingCase(
        "attention_api_cr3_" + mode + "_negative",
        denseContext,
        ThorTest::RaggedInactivePoison::NegativeFinite,
        ThorTest::RaggedInactivePoison::NaN);
    const RaggedAttentionPoisonTrainingResult nan = runRaggedQueryAttentionPoisonTrainingCase(
        "attention_api_cr3_" + mode + "_nan",
        denseContext,
        ThorTest::RaggedInactivePoison::NaN,
        ThorTest::RaggedInactivePoison::PositiveFinite);

    expectAllClose(negative.outputActive, positive.outputActive, 6.0e-2f, 6.0e-2f);
    expectAllClose(nan.outputActive, positive.outputActive, 6.0e-2f, 6.0e-2f);
    expectAllClose(negative.queryGradientActive, positive.queryGradientActive, 8.0e-2f, 8.0e-2f);
    expectAllClose(nan.queryGradientActive, positive.queryGradientActive, 8.0e-2f, 8.0e-2f);

    ASSERT_EQ(positive.contextGradient.has_value(), denseContext);
    ASSERT_EQ(negative.contextGradient.has_value(), denseContext);
    ASSERT_EQ(nan.contextGradient.has_value(), denseContext);
    if (denseContext) {
        expectAllClose(negative.contextGradient.value(), positive.contextGradient.value(), 8.0e-2f, 8.0e-2f);
        expectAllClose(nan.contextGradient.value(), positive.contextGradient.value(), 8.0e-2f, 8.0e-2f);
    }

    ASSERT_EQ(negative.parametersAfter.size(), positive.parametersAfter.size());
    ASSERT_EQ(nan.parametersAfter.size(), positive.parametersAfter.size());
    for (const auto& [name, expected] : positive.parametersAfter) {
        ASSERT_TRUE(negative.parametersAfter.contains(name));
        ASSERT_TRUE(nan.parametersAfter.contains(name));
        expectAllClose(negative.parametersAfter.at(name), expected, 8.0e-2f, 8.0e-2f);
        expectAllClose(nan.parametersAfter.at(name), expected, 8.0e-2f, 8.0e-2f);
    }
}

ResidualAttentionTrainingResult runResidualAttentionTrainingCase(const string& networkName,
                                                                 bool fused,
                                                                 bool crossAttention,
                                                                 float dropoutProbability = 0.0f,
                                                                 bool trainingDropoutEnabled = true,
                                                                 bool useAdamW = false,
                                                                 bool hasBias = false,
                                                                 bool useRope = false,
                                                                 bool freezeAttentionTraining = false,
                                                                 bool centerOverQuery = false) {
    auto require = [](bool condition, const string& message) {
        if (!condition) {
            throw runtime_error(message);
        }
    };

    constexpr uint32_t batchSize = 2;
    constexpr uint32_t querySequenceLength = 3;
    constexpr uint32_t keyValueSequenceLength = 4;
    constexpr uint32_t queryFeatures = 8;
    constexpr uint32_t contextFeatures = 12;
    constexpr uint32_t outputFeatures = 8;
    constexpr uint32_t numHeads = 2;
    constexpr uint32_t numKeyValueHeads = 1;
    constexpr uint32_t headDim = 8;
    constexpr uint32_t valueDim = 8;
    constexpr float learningRate = 0.01f;
    const DataType dataType = DataType::BF16;
    // The epilogue, or (unfused) the same expression in a layer after Attention: attention + residual, or with the
    // attention output's mean over the query axis taken off first, which is not pointwise, so Attention runs that
    // epilogue on [B, Q, O] rather than on its projection's [B*Q, O]. A mean is FP32 unless told otherwise, and an
    // epilogue must give the layer's output dtype itself, so the centered result is stored as the output dtype.
    auto combine = [centerOverQuery](const Impl::Expression& attentionValue, const Impl::Expression& residualValue) {
        return centerOverQuery
                   ? (attentionValue - attentionValue.reduce_mean({1}) + residualValue).withOutputDType(dataType)
                   : attentionValue + residualValue;
    };

    const vector<float> queryValues = deterministicValues(
        static_cast<uint64_t>(batchSize) * querySequenceLength * queryFeatures, 0.25f, 0.03f);
    const vector<float> contextValues = deterministicValues(
        static_cast<uint64_t>(batchSize) * keyValueSequenceLength * contextFeatures, 0.20f, 0.11f);
    const vector<float> residualValues = deterministicValues(
        static_cast<uint64_t>(batchSize) * querySequenceLength * outputFeatures, 0.15f, 0.19f);
    const vector<float> upstreamGradient = deterministicValues(
        static_cast<uint64_t>(batchSize) * querySequenceLength * outputFeatures, 0.10f, 0.29f);

    shared_ptr<Api::Optimizer> optimizer;
    if (useAdamW) {
        optimizer = Api::AdamW::Builder()
                        .alpha(learningRate)
                        .beta1(0.9f)
                        .beta2(0.99f)
                        .epsilon(1.0e-8f)
                        .weightDecay(0.0f)
                        .build();
    } else {
        optimizer = Api::Sgd::Builder().initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();
    }

    Api::Network network(networkName);
    Api::NetworkInput query = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("query")
                                  .dimensions({querySequenceLength, queryFeatures})
                                  .dataType(dataType)
                                  .build();
    optional<Api::NetworkInput> context;
    if (crossAttention) {
        context = Api::NetworkInput::Builder()
                      .network(network)
                      .name("context")
                      .dimensions({keyValueSequenceLength, contextFeatures})
                      .dataType(dataType)
                      .build();
    }
    Api::NetworkInput residual = Api::NetworkInput::Builder()
                                     .network(network)
                                     .name("residual")
                                     .dimensions({querySequenceLength, outputFeatures})
                                     .dataType(dataType)
                                     .build();

    Api::GradientRivet queryRivet = Api::GradientRivet::Builder().network(network).tensor(query.getFeatureOutput().value()).build();
    optional<Api::GradientRivet> contextRivet;
    if (crossAttention) {
        contextRivet = Api::GradientRivet::Builder().network(network).tensor(context->getFeatureOutput().value()).build();
    }
    Api::GradientRivet residualRivet =
        Api::GradientRivet::Builder().network(network).tensor(residual.getFeatureOutput().value()).build();

    Api::Attention::Builder builder;
    builder.network(network)
        .queryInput(queryRivet.getFeatureOutput().value())
        .numHeads(numHeads)
        .numKeyValueHeads(numKeyValueHeads)
        .headDim(headDim)
        .valueDim(valueDim)
        .outputFeatures(outputFeatures)
        .hasBias(hasBias)
        .weightsDataType(dataType)
        .computeDataType(DataType::FP32)
        .outputDataType(dataType)
        .optimizer(optimizer);
    if (crossAttention) {
        builder.keyInput(contextRivet->getFeatureOutput().value()).valueInput(contextRivet->getFeatureOutput().value());
    } else {
        builder.keyInput(queryRivet.getFeatureOutput().value()).valueInput(queryRivet.getFeatureOutput().value());
    }
    if (dropoutProbability > 0.0f) {
        builder.sdpaDropout(dropoutProbability, 1234, 5678);
    }
    if (useRope) {
        Impl::RotaryPositionEmbeddingOptions rope;
        rope.rotary_dim = headDim;
        rope.compute_dtype = DataType::FP32;
        rope.output_dtype = dataType;
        builder.ropeOptions(rope).queryRopePositionOffset(17).keyRopePositionOffset(29);
    }
    if (fused) {
        Impl::Expression attentionOutput = Api::Attention::epilogueInput(DataType::FP32, dataType);
        Impl::Expression residualInput = Api::Attention::epilogueAuxInput("residual", DataType::FP32, dataType);
        builder.epilogueInput("residual", residualRivet.getFeatureOutput().value()).epilogue(combine(attentionOutput, residualInput));
    }
    Api::Attention attention = builder.build();
    if (freezeAttentionTraining) {
        attention.freezeTraining();
    }

    optional<Api::CustomLayer> residualAdd;
    Api::Tensor transformerOutput = attention.getFeatureOutput().value();
    if (!fused) {
        Impl::Expression attentionInput = Impl::Expression::input("attention", DataType::FP32, dataType);
        Impl::Expression residualInput = Impl::Expression::input("residual", DataType::FP32, dataType);
        Impl::ExpressionDefinition definition =
            Impl::ExpressionDefinition::fromOutputs(Impl::Expression::outputs({{"output", combine(attentionInput, residualInput)}}));
        residualAdd.emplace(Api::CustomLayer::Builder()
                                .network(network)
                                .expression(Impl::DynamicExpression::fromExpressionDefinition(definition))
                                .inputNames({"attention", "residual"})
                                .outputNames({"output"})
                                .inputInterface({{"attention", transformerOutput},
                                                 {"residual", residualRivet.getFeatureOutput().value()}})
                                .build());
        transformerOutput = residualAdd->getOutput("output");
    }

    Api::GradientRivet outputRivet =
        Api::GradientRivet::Builder().network(network).tensor(transformerOutput).build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(outputRivet.getFeatureOutput().value())
                                    .dataType(dataType)
                                    .build();

    vector<Event> initDoneEvents;
    shared_ptr<Api::PlacedNetwork> placedNetwork = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/false);
    synchronizeEvents(initDoneEvents);
    placedNetwork->setTrainingDropoutEnabled(trainingDropoutEnabled);
    require(placedNetwork->getNumTrainingDropoutControllableLayers() == 1,
            "Residual attention test expected one training-dropout-controllable physical layer.");
    require(placedNetwork->isTrainingDropoutEnabled() == trainingDropoutEnabled,
            "Residual attention test observed the wrong placed training-dropout policy.");
    Impl::StampedNetwork& stampedNetwork = placedNetwork->getStampedNetwork(0);
    auto physicalQuery = dynamic_pointer_cast<Impl::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(query.getId()));
    auto physicalContext = crossAttention
                               ? dynamic_pointer_cast<Impl::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(context->getId()))
                               : nullptr;
    auto physicalResidual =
        dynamic_pointer_cast<Impl::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(residual.getId()));
    auto physicalOutput = dynamic_pointer_cast<Impl::NetworkOutput>(stampedNetwork.getPhysicalLayerFromApiLayer(output.getId()));
    auto physicalAttention = dynamic_pointer_cast<Impl::Attention>(stampedNetwork.getPhysicalLayerFromApiLayer(attention.getId()));
    auto physicalResidualAdd = !fused
                                   ? dynamic_pointer_cast<Impl::CustomLayer>(
                                         stampedNetwork.getPhysicalLayerFromApiLayer(residualAdd->getId()))
                                   : nullptr;
    require(physicalQuery != nullptr, "Residual attention test failed to place query NetworkInput.");
    require(physicalOutput != nullptr, "Residual attention test failed to place NetworkOutput.");
    require(physicalAttention != nullptr, "Residual attention test failed to place Attention.");
    if (crossAttention) require(physicalContext != nullptr, "Residual attention test failed to place context NetworkInput.");
    require(physicalResidual != nullptr, "Residual attention test failed to place residual NetworkInput.");
    if (!fused) require(physicalResidualAdd != nullptr, "Residual attention test failed to place unfused residual add.");

    Stream stream = physicalAttention->getStreams()[0];
    const optional<Stream> gradientStream = physicalAttention->getGradientUpdateStream();
    if (!freezeAttentionTraining) {
        require(gradientStream.has_value(),
                "Trainable residual attention test requires a gradient update stream.");
    }
    Stream parameterReadStream = gradientStream.value_or(stream);

    for (const string& parameterName : physicalAttention->listParameters()) {
        const shared_ptr<Impl::PhysicalParameter> parameter = physicalAttention->getParameter(parameterName);
        require(parameter != nullptr, "Residual attention test encountered a null parameter.");
        require(parameter->getStorage().has_value(), "Residual attention test parameter has no storage.");
        const uint64_t count = tensorNumel(parameter->getStorage().value());
        vector<float> values = deterministicValues(count, 0.04f, deterministicParameterPhase(parameterName));
        setParameterTensor(parameter, values, stream);
    }
    stream.synchronize();

#ifdef THOR_DEBUG
    // AB0 execution accounting starts after placement/initialization so it measures only
    // the one logical Attention operation exercised by this training batch.
    Impl::CudnnScaledDotProductAttention::resetTestExecutionCounters();
#endif

    Impl::Tensor queryHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, querySequenceLength, queryFeatures}));
    writeCpuTensor(queryHost, queryValues);
    physicalQuery->forward(queryHost, false, batchSize);
    optional<Impl::Tensor> contextHost;
    if (crossAttention) {
        contextHost.emplace(cpuPlacement,
                            Impl::TensorDescriptor(dataType, {batchSize, keyValueSequenceLength, contextFeatures}));
        writeCpuTensor(contextHost.value(), contextValues);
        physicalContext->forward(contextHost.value(), false, batchSize);
    }
    Impl::Tensor residualHost(cpuPlacement,
                              Impl::TensorDescriptor(dataType, {batchSize, querySequenceLength, outputFeatures}));
    writeCpuTensor(residualHost, residualValues);
    physicalResidual->forward(residualHost, false, batchSize);
    physicalOutput->getOutputReadyEvent().synchronize();

    ResidualAttentionTrainingResult result;
    const Impl::DynamicExpressionVariantId activeVariant =
        physicalAttention->getTrainingExecutionContract().activeTrainingVariant();
    const Impl::AttentionNativeExecutionVariantPlans& nativeVariant =
        physicalAttention->getNativeExecutionPlans().at(0, activeVariant);
    require(nativeVariant.hasBackward(), "A3 expected Attention to own a stamped native shared backward plan.");
    require(nativeVariant.hasRetainedForward() && nativeVariant.retained_forward->forward_state != nullptr,
            "A4 expected Attention native backward ownership to retain the real forward state.");
    result.nativeRetainedForwardStateId =
        reinterpret_cast<uintptr_t>(nativeVariant.retained_forward->forward_state.get());
    result.nativeBackwardStageKinds = nativeVariant.backward->stageKindNames();
    result.nativeAttentionBackwardDiagnostics = nativeVariant.backward->attentionBackwardStateDiagnostics();
#ifdef THOR_DEBUG
    result.attentionExecutionsAfterForward = Impl::CudnnScaledDotProductAttention::testExecutionCounters();
#endif
    result.output = readCpuTensor(physicalOutput->getFeatureOutput().value());
    result.residualValues = residualValues;
    result.upstreamGradient = upstreamGradient;

    Impl::CustomLayer* physicalTerminal = fused ? physicalAttention.get() : physicalResidualAdd.get();
    Stream terminalStream = physicalTerminal->getStreams()[0];
    require(physicalTerminal->getErrorInputs().size() == 1U,
            "Residual attention test expected exactly one downstream error input.");
    require(physicalTerminal->getErrorInputs().front().has_value(),
            "Residual attention test downstream error input was not allocated.");
    const size_t expectedAttentionErrorOutputs = fused ? 4U : 3U;
    require(physicalAttention->getErrorOutputs().size() == expectedAttentionErrorOutputs,
            "Residual attention test produced an unexpected number of Attention Q/K/V[/residual] upstream gradients.");
    for (const optional<Impl::Tensor>& errorOutput : physicalAttention->getErrorOutputs()) {
        require(errorOutput.has_value(), "Residual attention test Attention upstream gradient was not allocated.");
    }
    if (!fused) {
        require(physicalResidualAdd->getErrorOutputs().size() == 2U,
                "Unfused residual add must produce Attention and residual gradients.");
        for (const optional<Impl::Tensor>& errorOutput : physicalResidualAdd->getErrorOutputs()) {
            require(errorOutput.has_value(), "Unfused residual add upstream gradient was not allocated.");
        }
    }

    Impl::Tensor errorInput = physicalTerminal->getErrorInputs().front().value();
    Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
    writeCpuTensor(errorInputHost, upstreamGradient);
    errorInput.copyFromAsync(errorInputHost, terminalStream);
    physicalTerminal->backward(errorInput, batchSize);

    const vector<float> queryPortGradient =
        readCpuTensor(copyTensorToCpu(physicalAttention->getErrorOutputs().at(0).value(), stream));
    const vector<float> keyPortGradient =
        readCpuTensor(copyTensorToCpu(physicalAttention->getErrorOutputs().at(1).value(), stream));
    const vector<float> valuePortGradient =
        readCpuTensor(copyTensorToCpu(physicalAttention->getErrorOutputs().at(2).value(), stream));
    if (crossAttention) {
        result.queryGradient = queryPortGradient;
        result.contextGradient = elementwiseSum({keyPortGradient, valuePortGradient});
    } else {
        result.queryGradient = elementwiseSum({queryPortGradient, keyPortGradient, valuePortGradient});
    }
    result.residualGradient = fused
                                  ? readCpuTensor(copyTensorToCpu(
                                        physicalAttention->getErrorOutputs().at(3).value(), stream))
                                  : readCpuTensor(copyTensorToCpu(
                                        physicalResidualAdd->getErrorOutputs().at(1).value(), terminalStream));

    for (const string& parameterName : physicalAttention->listParameters()) {
        result.parametersAfter.emplace(
            parameterName,
            readCpuTensor(copyTensorToCpu(physicalAttention->getParameter(parameterName)->getStorage().value(), parameterReadStream)));
    }
    stream.synchronize();
    if (gradientStream.has_value()) {
        gradientStream->synchronize();
    }
#ifdef THOR_DEBUG
    result.attentionExecutionsAfterBackward = Impl::CudnnScaledDotProductAttention::testExecutionCounters();
#endif
    return result;
}

void expectResidualAttentionTrainingMatchesUnfused(bool crossAttention, bool centerOverQuery = false) {
    const string kind = string(crossAttention ? "cross" : "self") + (centerOverQuery ? "_centered" : "");
    ResidualAttentionTrainingResult unfused = runResidualAttentionTrainingCase(
        "attention_api_unfused_" + kind + "_training_reference", false, crossAttention, 0.0f, true, false, false, false, false,
        centerOverQuery);
    ResidualAttentionTrainingResult fused = runResidualAttentionTrainingCase(
        "attention_api_fused_" + kind + "_training_reference", true, crossAttention, 0.0f, true, false, false, false, false,
        centerOverQuery);

    ASSERT_EQ(fused.output.size(), unfused.output.size());
    expectAllClose(fused.output, unfused.output, 1.8e-1f, 1.8e-1f);
    expectAllClose(fused.queryGradient, unfused.queryGradient, 1.8e-1f, 1.8e-1f);

    if (crossAttention) {
        ASSERT_TRUE(fused.contextGradient.has_value());
        ASSERT_TRUE(unfused.contextGradient.has_value());
        expectAllClose(fused.contextGradient.value(), unfused.contextGradient.value(), 1.8e-1f, 1.8e-1f);
    }

    ASSERT_TRUE(fused.residualGradient.has_value());
    ASSERT_TRUE(unfused.residualGradient.has_value());
    expectAllClose(fused.residualGradient.value(), unfused.residualGradient.value(), 1.8e-1f, 1.8e-1f);
    expectAllClose(fused.residualGradient.value(), fused.upstreamGradient, 1.8e-1f, 1.8e-1f);

    ASSERT_EQ(fused.parametersAfter.size(), unfused.parametersAfter.size());
    for (const auto& [parameterName, fusedValues] : fused.parametersAfter) {
        ASSERT_TRUE(unfused.parametersAfter.contains(parameterName));
        expectAllClose(fusedValues, unfused.parametersAfter.at(parameterName), 1.8e-1f, 1.8e-1f);
    }
}

}  // namespace

TEST(AttentionApi, A1NativeTrainingExecutionContractForbidsReplay) {
    using Contract = Impl::AttentionTrainingExecutionContract;

    EXPECT_FALSE(Contract::kForwardReplayAllowed);
    EXPECT_EQ(Contract::kPhysicalForwardExecutionsPerApplication, 1U);
    EXPECT_EQ(Contract::kPhysicalBackwardExecutionsPerApplication, 1U);
    EXPECT_TRUE(Contract::kBackwardRequiresMatchingForwardState);

    constexpr Impl::DynamicExpressionVariantId deterministicVariant = 7;
    Contract contract(deterministicVariant, true);
    EXPECT_EQ(contract.activeTrainingVariant(), Impl::kPrimaryDynamicExpressionVariant);
    EXPECT_TRUE(contract.isTrainingDropoutEnabled());

    contract.setTrainingDropoutEnabled(false);
    EXPECT_EQ(contract.activeTrainingVariant(), deterministicVariant);
    EXPECT_FALSE(contract.isTrainingDropoutEnabled());

    Contract noDeterministicVariant(std::nullopt, false);
    EXPECT_EQ(noDeterministicVariant.activeTrainingVariant(), Impl::kPrimaryDynamicExpressionVariant);
}

TEST(AttentionApi, A2RealForwardRetainsExactQkvoAndStatsWithoutRestamping) {
    constexpr uint32_t batchSize = 2;
    constexpr uint64_t sequenceLength = 3;
    constexpr uint64_t features = 16;

    Api::Network network("attention_api_a2_retained_real_forward_values");
    Api::NetworkInput input = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("tokens")
                                  .dimensions({sequenceLength, features})
                                  .dataType(DataType::FP16)
                                  .build();
    shared_ptr<Api::Sgd> sgd =
        Api::Sgd::Builder().initialLearningRate(0.01f).decay(0.0f).momentum(0.0f).build();
    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(input.getFeatureOutput().value())
                                   .keyInput(input.getFeatureOutput().value())
                                   .valueInput(input.getFeatureOutput().value())
                                   .numHeads(2)
                                   .headDim(8)
                                   .hasBias(false)
                                   .sdpaDropout(0.125f, 1234, 5678)
                                   .optimizer(sgd)
                                   .build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(attention.getFeatureOutput().value())
                                    .dataType(DataType::FP16)
                                    .build();

    vector<Event> initDoneEvents;
    shared_ptr<Api::PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/false);
    synchronizeEvents(initDoneEvents);
    ASSERT_NE(placed, nullptr);
    Impl::StampedNetwork& stamped = placed->getStampedNetwork(0);
    auto physicalInput =
        dynamic_pointer_cast<Impl::NetworkInput>(stamped.getPhysicalLayerFromApiLayer(input.getId()));
    auto physicalOutput =
        dynamic_pointer_cast<Impl::NetworkOutput>(stamped.getPhysicalLayerFromApiLayer(output.getId()));
    auto physicalAttention =
        dynamic_pointer_cast<Impl::Attention>(stamped.getPhysicalLayerFromApiLayer(attention.getId()));
    ASSERT_NE(physicalInput, nullptr);
    ASSERT_NE(physicalOutput, nullptr);
    ASSERT_NE(physicalAttention, nullptr);

    const Impl::AttentionNativeExecutionPlans& nativePlans = physicalAttention->getNativeExecutionPlans();
    ASSERT_EQ(nativePlans.applications.size(), 1U);

    auto verifyRetainedVariant = [&](Impl::DynamicExpressionVariantId variantId,
                                     Impl::RetainedAttentionForwardValues& retainedOut) {
        const Impl::AttentionNativeExecutionVariantPlans& variant = nativePlans.at(0, variantId);
        ASSERT_TRUE(variant.hasForward());
        EXPECT_FALSE(variant.hasBackward());
        ASSERT_TRUE(variant.hasRetainedForward());
        ASSERT_TRUE(variant.retained_forward.has_value());
        const Impl::RetainedAttentionForwardValues& retained = variant.retained_forward.value();
        ASSERT_NE(retained.forward_state, nullptr);
        EXPECT_TRUE(retained.forward_state->retain_for_backward);
        EXPECT_FALSE(retained.forward_state->has_valid_stats);
        EXPECT_TRUE(retained.forward_state->stats.isInitialized());
        EXPECT_EQ(retained.forward_state->output.getTensorId(), retained.o.getTensorId());
        EXPECT_NE(retained.q.getTensorId(), 0U);
        EXPECT_NE(retained.k.getTensorId(), 0U);
        EXPECT_NE(retained.v.getTensorId(), 0U);
        EXPECT_NE(retained.o.getTensorId(), 0U);
        EXPECT_EQ(retained.q.getDimensions(),
                  (vector<uint64_t>{batchSize, sequenceLength, 2, 8}));
        EXPECT_EQ(retained.k.getDimensions(),
                  (vector<uint64_t>{batchSize, sequenceLength, 2, 8}));
        EXPECT_EQ(retained.v.getDimensions(),
                  (vector<uint64_t>{batchSize, sequenceLength, 2, 8}));
        EXPECT_EQ(retained.o.getDimensions(),
                  (vector<uint64_t>{batchSize, sequenceLength, 2, 8}));
        EXPECT_EQ(retained.forward_state->stats.getDimensions(),
                  (vector<uint64_t>{batchSize, 2, sequenceLength, 1}));
        retainedOut = retained;
    };

    Impl::RetainedAttentionForwardValues primary;
    verifyRetainedVariant(Impl::kPrimaryDynamicExpressionVariant, primary);
    const optional<Impl::DynamicExpressionVariantId> deterministicVariant =
        physicalAttention->getTrainingExecutionContract().getDeterministicTrainingVariantId();
    ASSERT_TRUE(deterministicVariant.has_value());
    Impl::RetainedAttentionForwardValues deterministic;
    verifyRetainedVariant(deterministicVariant.value(), deterministic);

    // Both training-capable forward variants have their retention state prepared
    // before the first batch. The saved O handle within each variant is the exact
    // SDPA stage output; no D2D save copy exists.
    EXPECT_TRUE(primary.complete());
    EXPECT_TRUE(deterministic.complete());
    // A stamped execution variant owns its own retained Attention state. Switching
    // dropout policy selects a different stamped variant; it must not alias the
    // mutable cuDNN stats/output state of the other variant.
    EXPECT_NE(primary.forward_state.get(), deterministic.forward_state.get());

#ifdef THOR_DEBUG
    Impl::CudnnScaledDotProductAttention::resetTestExecutionCounters();
#endif
    Impl::Tensor hostInput(cpuPlacement,
                           Impl::TensorDescriptor(DataType::FP16, {batchSize, sequenceLength, features}));
    writeCpuTensor(hostInput, deterministicValues(batchSize * sequenceLength * features, 0.02f, 0.3f));
    const vector<float> forwardOutput =
        runForward(*physicalInput, *physicalOutput, hostInput, batchSize, /*validationPass=*/false);
    EXPECT_EQ(forwardOutput.size(), batchSize * sequenceLength * features);

    // The first forward may legitimately recompile/restamp the CustomLayer when a
    // parameter reports needsExpressionRecompile(). Reacquire the Attention-owned
    // plans after execution so these assertions inspect the state belonging to the
    // plan that actually ran rather than a pre-restamp snapshot.
    const Impl::AttentionNativeExecutionPlans& nativePlansAfterForward =
        physicalAttention->getNativeExecutionPlans();
    const Impl::AttentionNativeExecutionVariantPlans& primaryAfterForward =
        nativePlansAfterForward.at(0, Impl::kPrimaryDynamicExpressionVariant);
    const Impl::AttentionNativeExecutionVariantPlans& deterministicAfterForward =
        nativePlansAfterForward.at(0, deterministicVariant.value());
    ASSERT_TRUE(primaryAfterForward.retained_forward.has_value());
    ASSERT_TRUE(deterministicAfterForward.retained_forward.has_value());
    ASSERT_NE(primaryAfterForward.retained_forward->forward_state, nullptr);
    ASSERT_NE(deterministicAfterForward.retained_forward->forward_state, nullptr);

    // Only the selected training variant ran. Its stats now belong to this exact
    // real forward execution; the separately stamped deterministic variant remains
    // prepared but has not falsely become valid.
    EXPECT_TRUE(primaryAfterForward.retained_forward->forward_state->has_valid_stats);
    EXPECT_FALSE(deterministicAfterForward.retained_forward->forward_state->has_valid_stats);
    EXPECT_EQ(primaryAfterForward.retained_forward->forward_state->output.getTensorId(),
              primaryAfterForward.retained_forward->o.getTensorId());
#ifdef THOR_DEBUG
    const Impl::CudnnScaledDotProductAttention::TestExecutionCounters counters =
        Impl::CudnnScaledDotProductAttention::testExecutionCounters();
    EXPECT_EQ(counters.forwardCalls, 1U);
    EXPECT_EQ(counters.backwardCalls, 0U);
#endif
}

TEST(AttentionApi, A2InferenceForwardDoesNotAllocateBackwardRetentionState) {
    constexpr uint32_t batchSize = 2;
    Api::Network network("attention_api_a2_inference_has_no_retained_backward_state");
    Api::NetworkInput input = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("tokens")
                                  .dimensions({3, 16})
                                  .dataType(DataType::FP16)
                                  .build();
    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(input.getFeatureOutput().value())
                                   .keyInput(input.getFeatureOutput().value())
                                   .valueInput(input.getFeatureOutput().value())
                                   .numHeads(2)
                                   .headDim(8)
                                   .hasBias(false)
                                   .build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(attention.getFeatureOutput().value())
                                    .dataType(DataType::FP16)
                                    .build();

    vector<Event> initDoneEvents;
    shared_ptr<Api::PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    synchronizeEvents(initDoneEvents);
    ASSERT_NE(placed, nullptr);
    Impl::StampedNetwork& stamped = placed->getStampedNetwork(0);
    auto physicalAttention =
        dynamic_pointer_cast<Impl::Attention>(stamped.getPhysicalLayerFromApiLayer(attention.getId()));
    ASSERT_NE(physicalAttention, nullptr);

    const Impl::AttentionNativeExecutionVariantPlans& variant =
        physicalAttention->getNativeExecutionPlans().at(0, Impl::kPrimaryDynamicExpressionVariant);
    EXPECT_TRUE(variant.hasForward());
    EXPECT_FALSE(variant.hasBackward());
    EXPECT_FALSE(variant.retained_forward.has_value());
}

TEST(AttentionApi, BuildsComposedCausalSelfAttention) {
    Api::Network network("attention_api_builds_composed_causal_self_attention");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("tokens").dimensions({16, 64}).dataType(DataType::FP16).build();

    Api::Attention attention =
        Api::Attention::Builder().network(network).queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value()).numHeads(4).causal().build();

    EXPECT_EQ(attention.getLayerType(), "Attention");
    EXPECT_EQ(attention.getInputNames(), (std::vector<std::string>{"query_input", "key_input", "value_input"}));
    EXPECT_EQ(attention.getOutputNames(), (std::vector<std::string>{"feature_output"}));
    EXPECT_EQ(attention.getOutput("feature_output").getDataType(), DataType::FP16);
    EXPECT_EQ(attention.getOutput("feature_output").getDimensions(), (std::vector<uint64_t>{16, 64}));
    EXPECT_EQ(attention.getNumHeads(), 4U);
    EXPECT_EQ(attention.getNumKeyValueHeads(), 4U);
    EXPECT_EQ(attention.getHeadDim(), 16U);
    EXPECT_EQ(attention.getValueDim(), 16U);
    EXPECT_EQ(attention.getOutputFeatures(), 64U);
    EXPECT_EQ(attention.getMaskKind(), Impl::AttentionMaskKind::CausalTopLeft);
    EXPECT_FALSE(attention.hasEpilogue());
    EXPECT_TRUE(attention.getEpilogueInputBindings().empty());
    EXPECT_TRUE(attention.architectureJson().at("epilogue").is_null());
    EXPECT_TRUE(attention.architectureJson().at("epilogue_inputs").empty());
}

TEST(AttentionApi, AcceptsIndependentQueryKeyValueSourcesAndProjectionWidths) {
    Api::Network network("attention_api_independent_qkv_sources");
    Api::NetworkInput query =
        Api::NetworkInput::Builder().network(network).name("query").dimensions({5, 32}).dataType(DataType::FP16).build();
    Api::NetworkInput key =
        Api::NetworkInput::Builder().network(network).name("key").dimensions({7, 48}).dataType(DataType::FP16).build();
    Api::NetworkInput value =
        Api::NetworkInput::Builder().network(network).name("value").dimensions({7, 24}).dataType(DataType::FP16).build();

    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(query.getFeatureOutput().value())
                                   .keyInput(key.getFeatureOutput().value())
                                   .valueInput(value.getFeatureOutput().value())
                                   .numHeads(4)
                                   .numKeyValueHeads(2)
                                   .headDim(8)
                                   .valueDim(6)
                                   .outputFeatures(40)
                                   .hasBias(true)
                                   .build();

    EXPECT_EQ(attention.getQueryInput(), query.getFeatureOutput().value());
    EXPECT_EQ(attention.getKeyInput(), key.getFeatureOutput().value());
    EXPECT_EQ(attention.getValueInput(), value.getFeatureOutput().value());
    EXPECT_EQ(attention.getInputNames(),
              (std::vector<std::string>{"query_input", "key_input", "value_input"}));
    EXPECT_EQ(attention.getFeatureOutput()->getDimensions(), (std::vector<uint64_t>{5, 40}));

    const nlohmann::json arch = attention.architectureJson();
    EXPECT_EQ(arch.at("version").get<std::string>(), "2.0.0");
    EXPECT_EQ(arch.at("query_input").at("dimensions"), nlohmann::json::array({5, 32}));
    EXPECT_EQ(arch.at("key_input").at("dimensions"), nlohmann::json::array({7, 48}));
    EXPECT_EQ(arch.at("value_input").at("dimensions"), nlohmann::json::array({7, 24}));
    EXPECT_EQ(arch.at("parameters").at("query_weights").at("shape"), nlohmann::json::array({32, 32}));
    EXPECT_EQ(arch.at("parameters").at("key_weights").at("shape"), nlohmann::json::array({48, 16}));
    EXPECT_EQ(arch.at("parameters").at("value_weights").at("shape"), nlohmann::json::array({24, 12}));
    EXPECT_EQ(arch.at("parameters").at("output_weights").at("shape"), nlohmann::json::array({24, 40}));
}

TEST(AttentionApi, RejectsKeyValueSequenceGeometryMismatch) {
    Api::Network network("attention_api_rejects_kv_sequence_mismatch");
    Api::NetworkInput query =
        Api::NetworkInput::Builder().network(network).name("query").dimensions({5, 32}).dataType(DataType::FP16).build();
    Api::NetworkInput key =
        Api::NetworkInput::Builder().network(network).name("key").dimensions({7, 48}).dataType(DataType::FP16).build();
    Api::NetworkInput value =
        Api::NetworkInput::Builder().network(network).name("value").dimensions({6, 24}).dataType(DataType::FP16).build();

    EXPECT_THROW(Api::Attention::Builder()
                     .network(network)
                     .queryInput(query.getFeatureOutput().value())
                     .keyInput(key.getFeatureOutput().value())
                     .valueInput(value.getFeatureOutput().value())
                     .numHeads(4)
                     .headDim(8)
                     .build(),
                 std::invalid_argument);
}

TEST(AttentionApi, FirstClassResidualSeparatesSdpaAndOutputDropoutConfiguration) {
    Api::Network network("attention_api_first_class_residual_dropout_configuration");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("tokens").dimensions({5, 8}).dataType(DataType::BF16).build();
    Api::NetworkInput residual =
        Api::NetworkInput::Builder().network(network).name("residual").dimensions({5, 8}).dataType(DataType::BF16).build();

    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                                   .numHeads(2)
                                   .headDim(4)
                                   .weightsDataType(DataType::BF16)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(DataType::BF16)
                                   .sdpaDropoutProbability(0.20f)
                                   .sdpaDropoutSeed(11)
                                   .sdpaDropoutOffset(13)
                                   .outputDropoutProbability(0.10f)
                                   .outputDropoutSeed(17)
                                   .residualInput(residual.getFeatureOutput().value())
                                   .build();

    EXPECT_FLOAT_EQ(attention.getSdpaDropoutProbability(), 0.20f);
    EXPECT_FLOAT_EQ(attention.getOutputDropoutProbability(), 0.10f);
    EXPECT_EQ(attention.getSdpaDropoutSeed(), 11);
    EXPECT_EQ(attention.getSdpaDropoutOffset(), 13);
    EXPECT_EQ(attention.getOutputDropoutSeed(), 17);
    EXPECT_TRUE(attention.getUseResidual());
    ASSERT_TRUE(attention.getResidualInput().has_value());
    EXPECT_EQ(attention.getResidualInput()->getOriginalId(), residual.getFeatureOutput()->getOriginalId());
    EXPECT_EQ(attention.getInputNames(), (std::vector<std::string>{"query_input", "key_input", "value_input", "residual_input"}));
    EXPECT_FALSE(attention.hasEpilogue());

    const nlohmann::json architecture = attention.architectureJson();
    EXPECT_EQ(architecture.at("version").get<std::string>(), "2.0.0");
    EXPECT_FLOAT_EQ(architecture.at("sdpa_dropout_probability").get<float>(), 0.20f);
    EXPECT_FALSE(architecture.contains("dropout_probability") || architecture.contains("dropout_seed") || architecture.contains("dropout_offset"));
    EXPECT_EQ(architecture.at("sdpa_dropout_seed").get<int64_t>(), 11);
    EXPECT_EQ(architecture.at("sdpa_dropout_offset").get<int64_t>(), 13);
    EXPECT_FLOAT_EQ(architecture.at("output_dropout_probability").get<float>(), 0.10f);
    EXPECT_EQ(architecture.at("output_dropout_seed").get<int64_t>(), 17);
    EXPECT_TRUE(architecture.at("use_residual").get<bool>());
    EXPECT_EQ(architecture.at("residual_input").at("id").get<uint64_t>(),
              residual.getFeatureOutput()->getOriginalId());
}

// The ragged residual stream: one tensor feeds the query, key, value and residual ports of a training Attention, so
// Network puts a fanout in front of it whose gradients are all packed on the query partition.
TEST(AttentionApi, RaggedResidualStreamFanoutSumsOnlyActiveRows) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) GTEST_SKIP() << "CUDA device unavailable";
    constexpr uint32_t features = 8;
    Api::Network network("attention_api_ragged_residual_stream_fanout");
    Api::RaggedTensor tokens = Api::RaggedNetworkInput::Builder()
                                   .network(network)
                                   .name("tokens")
                                   .valuesDataType(DataType::BF16)
                                   .offsetsDataType(DataType::UINT32)
                                   .trailingDimensions({features})
                                   .maxValuesPerRow(4).build();
    // The rivet gives the fanout an upstream that takes a gradient (the network input itself takes none).
    Api::GradientRivet rivet = Api::GradientRivet::Builder().network(network).tensor(tokens.getValues()).build();
    Api::RaggedTensor x = tokens.withValues(rivet.getFeatureOutput().value());
    shared_ptr<Api::Sgd> sgd = Api::Sgd::Builder().initialLearningRate(0.01f).decay(0.0f).momentum(0.0f).build();
    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(x).keyInput(x).valueInput(x)
                                   .numHeads(1)
                                   .headDim(features)
                                   .valueDim(features)
                                   .outputFeatures(features)
                                   .hasBias(false)
                                   .weightsDataType(DataType::BF16)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(DataType::BF16)
                                   .residualInput(x)
                                   .optimizer(sgd)
                                   .build();
    ASSERT_TRUE(attention.getRaggedFeatureOutput().has_value());
    Api::GradientRivet outputRivet =
        Api::GradientRivet::Builder().network(network).tensor(attention.getRaggedFeatureOutput()->getValues()).build();
    (void)Api::NetworkOutput::Builder()
        .network(network)
        .name("output")
        .inputTensor(outputRivet.getFeatureOutput().value())
        .dataType(DataType::BF16)
        .build();

    vector<Event> initialization;
    shared_ptr<Api::PlacedNetwork> placed = network.place(2, initialization, /*inferenceOnly=*/false);
    ASSERT_NE(placed, nullptr);
    synchronizeEvents(initialization);
    Impl::StampedNetwork& stamped = placed->getStampedNetwork(0);
    auto physicalRivet = stamped.getPhysicalLayerFromApiLayer(rivet.getId());
    ASSERT_NE(physicalRivet, nullptr);
    ASSERT_TRUE(physicalRivet->getNextLayer().has_value());
    auto* fanout = dynamic_cast<Impl::TensorFanout*>(physicalRivet->getNextLayer().value());
    ASSERT_NE(fanout, nullptr);
    uint32_t gradients = 0;
    for (const optional<Impl::Tensor>& errorInput : fanout->getErrorInputs()) gradients += errorInput.has_value() ? 1 : 0;
    EXPECT_EQ(gradients, 4U) << "query, key, value and residual";
    EXPECT_TRUE(fanout->sumsActivePackedRowsOnly());
    EXPECT_EQ(fanout->getPackedRowsElementsPerRow(), features);
}

TEST(AttentionApi, FirstClassResidualPreservesRaggedQueryPartition) {
    Api::Network network("attention_api_first_class_residual_preserves_ragged_partition");
    Api::RaggedTensor input = Api::RaggedNetworkInput::Builder()
                                  .network(network)
                                  .name("tokens")
                                  .valuesDataType(DataType::BF16)
                                  .offsetsDataType(DataType::UINT32)
                                  .trailingDimensions({8})
                                  .maxValuesPerRow(4).build();

    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(input).keyInput(input).valueInput(input)
                                   .numHeads(2)
                                   .headDim(4)
                                   .weightsDataType(DataType::BF16)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(DataType::BF16)
                                   .outputDropoutProbability(0.10f)
                                   .outputDropoutSeed(31)
                                   .residualInput(input)
                                   .build();

    EXPECT_TRUE(attention.getUseResidual());
    ASSERT_TRUE(attention.getRaggedResidualInput().has_value());
    EXPECT_EQ(attention.getRaggedResidualInput()->getOffsets(), input.getOffsets());
    EXPECT_EQ(attention.getInputNames(),
              (std::vector<std::string>{"query_input", "key_input", "value_input", "query_row_partition", "key_value_row_partition", "residual_input"}));
    ASSERT_TRUE(attention.getRaggedFeatureOutput().has_value());
    EXPECT_EQ(attention.getRaggedFeatureOutput()->getOffsets(), input.getOffsets());
    EXPECT_EQ(attention.getRaggedFeatureOutput()->getValuesDimensions(), (std::vector<uint64_t>{4, 8}));

    Api::RaggedTensor differentPartition = Api::RaggedNetworkInput::Builder()
                                               .network(network)
                                               .name("different_partition")
                                               .valuesDataType(DataType::BF16)
                                               .offsetsDataType(DataType::UINT32)
                                               .trailingDimensions({8})
                                               .maxValuesPerRow(4).build();
    EXPECT_THROW(Api::Attention::Builder()
                     .network(network)
                     .queryInput(input).keyInput(input).valueInput(input)
                     .numHeads(2)
                     .headDim(4)
                     .weightsDataType(DataType::BF16)
                     .computeDataType(DataType::FP32)
                     .outputDataType(DataType::BF16)
                     .residualInput(differentPartition)
                     .build(),
                 std::invalid_argument);
}

TEST(AttentionApi, FirstClassResidualAndOutputDropoutDeserializeRoundTrip) {
    Api::Network network("attention_api_first_class_residual_dropout_round_trip");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("tokens").dimensions({5, 8}).dataType(DataType::BF16).build();
    Api::NetworkInput residual =
        Api::NetworkInput::Builder().network(network).name("residual").dimensions({5, 8}).dataType(DataType::BF16).build();

    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                                   .numHeads(2)
                                   .headDim(4)
                                   .weightsDataType(DataType::BF16)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(DataType::BF16)
                                   .sdpaDropoutProbability(0.15f)
                                   .sdpaDropoutSeed(71)
                                   .sdpaDropoutOffset(73)
                                   .outputDropoutProbability(0.25f)
                                   .outputDropoutSeed(123)
                                   .residualInput(residual.getFeatureOutput().value())
                                   .build();

    const uint32_t previousTrainableLayerCount = network.getNumTrainableLayers();
    std::shared_ptr<thor_file::TarReader> archiveReader;
    Api::Attention::deserialize(archiveReader, attention.architectureJson(), &network);
    ASSERT_EQ(network.getNumTrainableLayers(), previousTrainableLayerCount + 1);
    auto restored = std::dynamic_pointer_cast<Api::Attention>(network.getTrainableLayer(previousTrainableLayerCount));
    ASSERT_NE(restored, nullptr);
    EXPECT_FLOAT_EQ(restored->getSdpaDropoutProbability(), 0.15f);
    EXPECT_EQ(restored->getSdpaDropoutSeed(), 71);
    EXPECT_EQ(restored->getSdpaDropoutOffset(), 73);
    EXPECT_FLOAT_EQ(restored->getOutputDropoutProbability(), 0.25f);
    EXPECT_EQ(restored->getOutputDropoutSeed(), 123);
    EXPECT_TRUE(restored->getUseResidual());
    ASSERT_TRUE(restored->getResidualInput().has_value());
    EXPECT_EQ(restored->getResidualInput()->getOriginalId(), residual.getFeatureOutput()->getOriginalId());
    EXPECT_EQ(restored->getInputNames(), (std::vector<std::string>{"query_input", "key_input", "value_input", "residual_input"}));

    nlohmann::json falselyLegacy = attention.architectureJson();
    falselyLegacy["version"] = "1.0.0";
    EXPECT_THROW(Api::Attention::deserialize(archiveReader, falselyLegacy, &network), std::runtime_error);
}

TEST(AttentionApi, RejectsInvalidFirstClassResidualAndOutputDropoutConfiguration) {
    Api::Network network("attention_api_rejects_invalid_first_class_residual_dropout");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("tokens").dimensions({5, 8}).dataType(DataType::BF16).build();
    Api::NetworkInput residual =
        Api::NetworkInput::Builder().network(network).name("residual").dimensions({5, 8}).dataType(DataType::BF16).build();
    Api::NetworkInput badShape =
        Api::NetworkInput::Builder().network(network).name("bad_shape").dimensions({4, 8}).dataType(DataType::BF16).build();
    Api::NetworkInput badDtype =
        Api::NetworkInput::Builder().network(network).name("bad_dtype").dimensions({5, 8}).dataType(DataType::FP32).build();

    EXPECT_THROW(Api::Attention::Builder()
                     .network(network)
                     .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                     .numHeads(2)
                     .headDim(4)
                     .outputDropoutProbability(1.0f)
                     .build(),
                 std::invalid_argument);

    EXPECT_THROW(Api::Attention::Builder()
                     .network(network)
                     .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                     .numHeads(2)
                     .headDim(4)
                     .outputDataType(DataType::BF16)
                     .residualInput(badShape.getFeatureOutput().value())
                     .build(),
                 std::invalid_argument);

    EXPECT_THROW(Api::Attention::Builder()
                     .network(network)
                     .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                     .numHeads(2)
                     .headDim(4)
                     .outputDataType(DataType::BF16)
                     .residualInput(badDtype.getFeatureOutput().value())
                     .build(),
                 std::invalid_argument);

    Impl::Expression projected = Api::Attention::epilogueInput(DataType::FP32, DataType::BF16);
    EXPECT_THROW(Api::Attention::Builder()
                     .network(network)
                     .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                     .numHeads(2)
                     .headDim(4)
                     .outputDataType(DataType::BF16)
                     .residualInput(residual.getFeatureOutput().value())
                     .epilogue(projected)
                     .build(),
                 std::invalid_argument);

    EXPECT_THROW(Api::Attention::Builder()
                     .network(network)
                     .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                     .numHeads(2)
                     .headDim(4)
                     .outputDataType(DataType::BF16)
                     .outputDropoutProbability(0.1f)
                     .epilogue(projected)
                     .build(),
                 std::invalid_argument);
}

TEST(AttentionApi, DeserializeRejectsVersionOneAttentionSourceInterface) {
    Api::Network network("attention_api_deserialize_rejects_v1_source_interface");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("tokens").dimensions({5, 8}).dataType(DataType::BF16).build();
    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(input.getFeatureOutput().value())
                                   .keyInput(input.getFeatureOutput().value())
                                   .valueInput(input.getFeatureOutput().value())
                                   .numHeads(2)
                                   .headDim(4)
                                   .weightsDataType(DataType::BF16)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(DataType::BF16)
                                   .build();

    nlohmann::json legacyArchitecture = attention.architectureJson();
    legacyArchitecture["version"] = "1.0.0";
    std::shared_ptr<thor_file::TarReader> archiveReader;
    EXPECT_THROW(Api::Attention::deserialize(archiveReader, legacyArchitecture, &network), std::runtime_error);
}

TEST(AttentionApi, BuildsSelfAttentionWithResidualAddEpilogue) {
    Api::Network network("attention_api_builds_self_attention_with_residual_add_epilogue");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("tokens").dimensions({5, 8}).dataType(DataType::BF16).build();
    Api::NetworkInput residual =
        Api::NetworkInput::Builder().network(network).name("residual").dimensions({5, 8}).dataType(DataType::BF16).build();

    Impl::Expression attentionOutput = Api::Attention::epilogueInput(DataType::FP32, DataType::BF16);
    Impl::Expression residualInput = Api::Attention::epilogueAuxInput("residual", DataType::FP32, DataType::BF16);
    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                                   .numHeads(2)
                                   .headDim(4)
                                   .weightsDataType(DataType::BF16)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(DataType::BF16)
                                   .epilogueInput("residual", residual.getFeatureOutput().value())
                                   .epilogue(attentionOutput + residualInput)
                                   .build();

    EXPECT_TRUE(attention.hasEpilogue());
    EXPECT_EQ(attention.getInputNames(), (std::vector<std::string>{"query_input", "key_input", "value_input", "residual"}));
    ASSERT_EQ(attention.getEpilogueInputBindings().size(), 1U);
    EXPECT_EQ(attention.getEpilogueInputBindings().front().first, "residual");
    EXPECT_EQ(attention.getEpilogueInputBindings().front().second.getOriginalId(), residual.getFeatureOutput()->getOriginalId());
    EXPECT_EQ(attention.getFeatureOutput()->getDimensions(), (std::vector<uint64_t>{5, 8}));
    EXPECT_EQ(attention.getFeatureOutput()->getDataType(), DataType::BF16);
}

TEST(AttentionApi, BuildsCrossAttentionWithResidualAddEpilogue) {
    Api::Network network("attention_api_builds_cross_attention_with_residual_add_epilogue");
    Api::NetworkInput query =
        Api::NetworkInput::Builder().network(network).name("query").dimensions({5, 8}).dataType(DataType::BF16).build();
    Api::NetworkInput context =
        Api::NetworkInput::Builder().network(network).name("context").dimensions({7, 12}).dataType(DataType::BF16).build();
    Api::NetworkInput residual =
        Api::NetworkInput::Builder().network(network).name("residual").dimensions({5, 8}).dataType(DataType::BF16).build();

    Impl::Expression attentionOutput = Api::Attention::epilogueInput(DataType::FP32, DataType::BF16);
    Impl::Expression residualInput = Api::Attention::epilogueAuxInput("residual", DataType::FP32, DataType::BF16);
    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(query.getFeatureOutput().value())
                                   .keyInput(context.getFeatureOutput().value()).valueInput(context.getFeatureOutput().value())
                                   .numHeads(2)
                                   .numKeyValueHeads(1)
                                   .headDim(4)
                                   .valueDim(4)
                                   .outputFeatures(8)
                                   .weightsDataType(DataType::BF16)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(DataType::BF16)
                                   .epilogueInput("residual", residual.getFeatureOutput().value())
                                   .epilogue(attentionOutput + residualInput)
                                   .build();

    EXPECT_EQ(attention.getKeyInput(), context.getFeatureOutput().value());
    EXPECT_EQ(attention.getValueInput(), context.getFeatureOutput().value());
    EXPECT_TRUE(attention.hasEpilogue());
    EXPECT_EQ(attention.getInputNames(), (std::vector<std::string>{"query_input", "key_input", "value_input", "residual"}));
    ASSERT_EQ(attention.getEpilogueInputBindings().size(), 1U);
    EXPECT_EQ(attention.getEpilogueInputBindings().front().first, "residual");
    EXPECT_EQ(attention.getFeatureOutput()->getDimensions(), (std::vector<uint64_t>{5, 8}));
    EXPECT_EQ(attention.getFeatureOutput()->getDataType(), DataType::BF16);
}

TEST(AttentionApi, SelfAttentionResidualEpilogueDeserializeRoundTrip) {
    Api::Network network("attention_api_self_residual_epilogue_deserialize_round_trip");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("tokens").dimensions({5, 8}).dataType(DataType::BF16).build();
    Api::NetworkInput residual =
        Api::NetworkInput::Builder().network(network).name("residual").dimensions({5, 8}).dataType(DataType::BF16).build();

    Impl::Expression attentionOutput = Api::Attention::epilogueInput(DataType::FP32, DataType::BF16);
    Impl::Expression residualInput = Api::Attention::epilogueAuxInput("residual", DataType::FP32, DataType::BF16);
    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                                   .numHeads(2)
                                   .headDim(4)
                                   .weightsDataType(DataType::BF16)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(DataType::BF16)
                                   .epilogueInput("residual", residual.getFeatureOutput().value())
                                   .epilogue(attentionOutput + residualInput)
                                   .build();

    const uint32_t previousTrainableLayerCount = network.getNumTrainableLayers();
    std::shared_ptr<thor_file::TarReader> archiveReader;
    Api::Attention::deserialize(archiveReader, attention.architectureJson(), &network);
    ASSERT_EQ(network.getNumTrainableLayers(), previousTrainableLayerCount + 1);
    auto restored = std::dynamic_pointer_cast<Api::Attention>(network.getTrainableLayer(previousTrainableLayerCount));
    ASSERT_NE(restored, nullptr);
    EXPECT_EQ(restored->getQueryInput(), input.getFeatureOutput().value());
    EXPECT_EQ(restored->getKeyInput(), input.getFeatureOutput().value());
    EXPECT_EQ(restored->getValueInput(), input.getFeatureOutput().value());
    EXPECT_TRUE(restored->hasEpilogue());
    ASSERT_EQ(restored->getEpilogueInputBindings().size(), 1U);
    EXPECT_EQ(restored->getEpilogueInputBindings().front().first, "residual");
    EXPECT_EQ(restored->getEpilogueInputBindings().front().second.getOriginalId(),
              residual.getFeatureOutput()->getOriginalId());
}

TEST(AttentionApi, ResidualEpilogueArchitectureJsonAndDeserializeRoundTrip) {
    Api::Network network("attention_api_residual_epilogue_architecture_round_trip");
    Api::NetworkInput query =
        Api::NetworkInput::Builder().network(network).name("query").dimensions({5, 8}).dataType(DataType::BF16).build();
    Api::NetworkInput context =
        Api::NetworkInput::Builder().network(network).name("context").dimensions({7, 8}).dataType(DataType::BF16).build();
    Api::NetworkInput residual =
        Api::NetworkInput::Builder().network(network).name("residual").dimensions({5, 8}).dataType(DataType::BF16).build();

    Impl::Expression attentionOutput = Api::Attention::epilogueInput(DataType::FP32, DataType::BF16);
    Impl::Expression residualInput = Api::Attention::epilogueAuxInput("residual", DataType::FP32, DataType::BF16);
    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(query.getFeatureOutput().value())
                                   .keyInput(context.getFeatureOutput().value()).valueInput(context.getFeatureOutput().value())
                                   .numHeads(2)
                                   .headDim(4)
                                   .weightsDataType(DataType::BF16)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(DataType::BF16)
                                   .epilogueInput("residual", residual.getFeatureOutput().value())
                                   .epilogue(attentionOutput + residualInput)
                                   .build();

    const nlohmann::json arch = attention.architectureJson();
    ASSERT_TRUE(arch.contains("epilogue"));
    ASSERT_FALSE(arch.at("epilogue").is_null());
    const std::vector<std::string> serializedEpilogueInputNames =
        arch.at("epilogue").at("expected_input_names").get<std::vector<std::string>>();
    const std::set<std::string> serializedEpilogueInputs(
        serializedEpilogueInputNames.begin(), serializedEpilogueInputNames.end());
    EXPECT_EQ(serializedEpilogueInputs,
              (std::set<std::string>{Api::Attention::epilogueInputName(), "residual"}));
    ASSERT_TRUE(arch.contains("epilogue_inputs"));
    ASSERT_EQ(arch.at("epilogue_inputs").size(), 1U);
    EXPECT_EQ(arch.at("epilogue_inputs").at(0).at("name").get<std::string>(), "residual");
    EXPECT_EQ(arch.at("epilogue_inputs").at(0).at("tensor").at("id").get<uint64_t>(),
              residual.getFeatureOutput()->getOriginalId());

    const uint32_t previousTrainableLayerCount = network.getNumTrainableLayers();
    std::shared_ptr<thor_file::TarReader> archiveReader;
    Api::Attention::deserialize(archiveReader, arch, &network);
    ASSERT_EQ(network.getNumTrainableLayers(), previousTrainableLayerCount + 1);
    auto restored = std::dynamic_pointer_cast<Api::Attention>(network.getTrainableLayer(previousTrainableLayerCount));
    ASSERT_NE(restored, nullptr);
    EXPECT_TRUE(restored->hasEpilogue());
    EXPECT_EQ(restored->getKeyInput(), context.getFeatureOutput().value());
    EXPECT_EQ(restored->getValueInput(), context.getFeatureOutput().value());
    ASSERT_EQ(restored->getEpilogueInputBindings().size(), 1U);
    EXPECT_EQ(restored->getEpilogueInputBindings().front().first, "residual");
    EXPECT_EQ(restored->getEpilogueInputBindings().front().second.getOriginalId(),
              residual.getFeatureOutput()->getOriginalId());
    EXPECT_FALSE(restored->architectureJson().at("epilogue").is_null());
}

TEST(AttentionApi, RejectsInvalidResidualEpilogueBindings) {
    Api::Network network("attention_api_rejects_invalid_residual_epilogue_bindings");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("tokens").dimensions({5, 8}).dataType(DataType::BF16).build();
    Api::NetworkInput residual =
        Api::NetworkInput::Builder().network(network).name("residual").dimensions({5, 8}).dataType(DataType::BF16).build();
    Api::NetworkInput badShape =
        Api::NetworkInput::Builder().network(network).name("bad_shape").dimensions({4, 8}).dataType(DataType::BF16).build();
    Api::NetworkInput badDtype =
        Api::NetworkInput::Builder().network(network).name("bad_dtype").dimensions({5, 8}).dataType(DataType::FP32).build();

    Impl::Expression attentionOutput = Api::Attention::epilogueInput(DataType::FP32, DataType::BF16);
    Impl::Expression residualInput = Api::Attention::epilogueAuxInput("residual", DataType::FP32, DataType::BF16);

    EXPECT_THROW(Api::Attention::Builder()
                     .network(network)
                     .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                     .numHeads(2)
                     .headDim(4)
                     .outputDataType(DataType::BF16)
                     .epilogue(attentionOutput + residualInput),
                 std::invalid_argument);

    EXPECT_THROW(Api::Attention::Builder()
                     .network(network)
                     .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                     .numHeads(2)
                     .headDim(4)
                     .outputDataType(DataType::BF16)
                     .epilogueInput("residual", residual.getFeatureOutput().value())
                     .epilogue(residualInput),
                 std::invalid_argument);

    EXPECT_THROW(Api::Attention::Builder()
                     .network(network)
                     .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                     .numHeads(2)
                     .headDim(4)
                     .outputDataType(DataType::BF16)
                     .epilogueInput("residual", badShape.getFeatureOutput().value())
                     .epilogue(attentionOutput + residualInput)
                     .build(),
                 std::invalid_argument);

    EXPECT_THROW(Api::Attention::Builder()
                     .network(network)
                     .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                     .numHeads(2)
                     .headDim(4)
                     .outputDataType(DataType::BF16)
                     .epilogueInput("residual", badDtype.getFeatureOutput().value())
                     .epilogue(attentionOutput + residualInput)
                     .build(),
                 std::invalid_argument);

    Impl::Expression wrongResidualStorageAnnotation =
        Api::Attention::epilogueAuxInput("residual", DataType::FP32, DataType::FP16);
    EXPECT_THROW(Api::Attention::Builder()
                     .network(network)
                     .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                     .numHeads(2)
                     .headDim(4)
                     .outputDataType(DataType::BF16)
                     .epilogueInput("residual", residual.getFeatureOutput().value())
                     .epilogue(attentionOutput + wrongResidualStorageAnnotation)
                     .build(),
                 std::invalid_argument);

    Api::Attention::Builder duplicateBuilder;
    duplicateBuilder.network(network)
        .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
        .numHeads(2)
        .headDim(4)
        .epilogueInput("residual", residual.getFeatureOutput().value());
    EXPECT_THROW(duplicateBuilder.epilogueInput("residual", residual.getFeatureOutput().value()), std::invalid_argument);

    EXPECT_THROW(static_cast<void>(Api::Attention::epilogueAuxInput("query_input", DataType::FP32, DataType::BF16)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(Api::Attention::epilogueAuxInput("key_input", DataType::FP32, DataType::BF16)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(Api::Attention::epilogueAuxInput("value_input", DataType::FP32, DataType::BF16)),
                 std::invalid_argument);

    EXPECT_THROW(Api::Attention::Builder()
                     .network(network)
                     .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                     .numHeads(2)
                     .headDim(4)
                     .outputDataType(DataType::BF16)
                     .epilogue(attentionOutput.reshape({1}))
                     .build(),
                 std::invalid_argument);
}

TEST(AttentionApi, DeserializeRejectsInvalidResidualEpilogueMetadata) {
    Api::Network network("attention_api_deserialize_rejects_invalid_residual_epilogue_metadata");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("tokens").dimensions({5, 8}).dataType(DataType::BF16).build();
    Api::NetworkInput residual =
        Api::NetworkInput::Builder().network(network).name("residual").dimensions({5, 8}).dataType(DataType::BF16).build();
    Impl::Expression attentionOutput = Api::Attention::epilogueInput(DataType::FP32, DataType::BF16);
    Impl::Expression residualInput = Api::Attention::epilogueAuxInput("residual", DataType::FP32, DataType::BF16);
    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                                   .numHeads(2)
                                   .headDim(4)
                                   .weightsDataType(DataType::BF16)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(DataType::BF16)
                                   .epilogueInput("residual", residual.getFeatureOutput().value())
                                   .epilogue(attentionOutput + residualInput)
                                   .build();

    std::shared_ptr<thor_file::TarReader> archiveReader;
    nlohmann::json missingExpression = attention.architectureJson();
    missingExpression["epilogue"] = nullptr;
    EXPECT_THROW(Api::Attention::deserialize(archiveReader, missingExpression, &network), std::runtime_error);

    nlohmann::json duplicateBinding = attention.architectureJson();
    duplicateBinding["epilogue_inputs"].push_back(duplicateBinding["epilogue_inputs"].at(0));
    EXPECT_THROW(Api::Attention::deserialize(archiveReader, duplicateBinding, &network), std::runtime_error);

    nlohmann::json missingBinding = attention.architectureJson();
    missingBinding["epilogue_inputs"] = nlohmann::json::array();
    EXPECT_THROW(Api::Attention::deserialize(archiveReader, missingBinding, &network), std::invalid_argument);
}

TEST(AttentionApi, FullyRaggedForwardBackwardAndUpdatesIgnoreInactivePoison) {
    expectRaggedAttentionPoisonTrainingInvariant(/*denseContext=*/false);
}

TEST(AttentionApi, RaggedQueryDenseKvForwardBackwardAndUpdatesIgnoreInactivePoison) {
    expectRaggedAttentionPoisonTrainingInvariant(/*denseContext=*/true);
}

TEST(AttentionApi, A3NativeSharedBackwardUsesRetainedForwardAndContainsNoAttentionReplay) {
    for (const bool crossAttention : {false, true}) {
        SCOPED_TRACE(crossAttention ? "cross attention" : "self attention");
        const ResidualAttentionTrainingResult result = runResidualAttentionTrainingCase(
            crossAttention ? "attention_api_a3_native_shared_backward_cross"
                           : "attention_api_a3_native_shared_backward_self",
            true,
            crossAttention,
            0.125f,
            true,
            false);

        EXPECT_EQ(std::count(result.nativeBackwardStageKinds.begin(),
                             result.nativeBackwardStageKinds.end(),
                             "Attention"),
                  0);
        EXPECT_EQ(std::count(result.nativeBackwardStageKinds.begin(),
                             result.nativeBackwardStageKinds.end(),
                             "AttentionBackward"),
                  1);
        ASSERT_EQ(result.nativeAttentionBackwardDiagnostics.size(), 1U);
        const auto& diagnostic = result.nativeAttentionBackwardDiagnostics.front();
        EXPECT_TRUE(diagnostic.linked_forward_state);
        EXPECT_NE(diagnostic.backward_executable_id, 0U);
        EXPECT_EQ(diagnostic.fallback_forward_executable_id, 0U);
        EXPECT_EQ(diagnostic.fallback_forward_workspace_bytes, 0U);
        EXPECT_FALSE(diagnostic.fallback_forward_scratch_present);
    }
}

TEST(AttentionApi, A4NativeBackwardIsStaticallyOwnedByExactStampedForwardState) {
    for (const bool crossAttention : {false, true}) {
        SCOPED_TRACE(crossAttention ? "cross attention" : "self attention");
        const ResidualAttentionTrainingResult result = runResidualAttentionTrainingCase(
            crossAttention ? "attention_api_a4_exact_forward_state_cross"
                           : "attention_api_a4_exact_forward_state_self",
            true,
            crossAttention,
            0.125f,
            true,
            false);

        ASSERT_NE(result.nativeRetainedForwardStateId, 0U);
        ASSERT_EQ(result.nativeAttentionBackwardDiagnostics.size(), 1U);
        const auto& diagnostic = result.nativeAttentionBackwardDiagnostics.front();
        ASSERT_TRUE(diagnostic.linked_forward_state);
        EXPECT_EQ(diagnostic.linked_forward_state_id, result.nativeRetainedForwardStateId);

        // A4 deliberately has no generation counters or runtime forward/backward
        // sequencing protocol. The ownership relationship is established once at
        // stamping: the native backward holds the exact state object retained by
        // its corresponding stamped real forward, and Thor's normal layer schedule
        // provides the forward-then-backward lifetime contract.
        EXPECT_EQ(diagnostic.fallback_forward_executable_id, 0U);
        EXPECT_EQ(diagnostic.fallback_forward_workspace_bytes, 0U);
        EXPECT_FALSE(diagnostic.fallback_forward_scratch_present);
    }
}

TEST(AttentionApi, A4DistinctPlacedAttentionStampsOwnDistinctForwardState) {
    struct PlacedAttentionOwner {
        shared_ptr<Api::Network> network;
        shared_ptr<Api::PlacedNetwork> placed;
        shared_ptr<Impl::Attention> physicalAttention;
        uintptr_t retainedForwardStateId = 0;
        uintptr_t linkedBackwardForwardStateId = 0;
    };

    auto placeAttention = [](const string& networkName) {
        constexpr uint32_t batchSize = 2;
        auto network = make_shared<Api::Network>(networkName);
        Api::NetworkInput input = Api::NetworkInput::Builder()
                                      .network(*network)
                                      .name("tokens")
                                      .dimensions({3, 16})
                                      .dataType(DataType::FP16)
                                      .build();
        shared_ptr<Api::Sgd> sgd =
            Api::Sgd::Builder().initialLearningRate(0.01f).decay(0.0f).momentum(0.0f).build();
        Api::Attention attention = Api::Attention::Builder()
                                       .network(*network)
                                       .queryInput(input.getFeatureOutput().value())
                                       .keyInput(input.getFeatureOutput().value())
                                       .valueInput(input.getFeatureOutput().value())
                                       .numHeads(2)
                                       .headDim(8)
                                       .hasBias(false)
                                       .sdpaDropout(0.125f, 1234, 5678)
                                       .optimizer(sgd)
                                       .build();
        // A4 is testing ownership of a stamped training backward, so provide an
        // explicit downstream gradient endpoint.  A bare NetworkOutput is forward-only
        // and correctly gives Attention no backward plan to own.
        Api::GradientRivet outputRivet =
            Api::GradientRivet::Builder().network(*network).tensor(attention.getFeatureOutput().value()).build();
        Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                        .network(*network)
                                        .name("output")
                                        .inputTensor(outputRivet.getFeatureOutput().value())
                                        .dataType(DataType::FP16)
                                        .build();

        vector<Event> initDoneEvents;
        shared_ptr<Api::PlacedNetwork> placed = network->place(batchSize, initDoneEvents, /*inferenceOnly=*/false);
        synchronizeEvents(initDoneEvents);
        Impl::StampedNetwork& stamped = placed->getStampedNetwork(0);
        auto physicalAttention =
            dynamic_pointer_cast<Impl::Attention>(stamped.getPhysicalLayerFromApiLayer(attention.getId()));
        if (physicalAttention == nullptr) {
            throw runtime_error("A4 failed to place physical Attention.");
        }

        const Impl::AttentionNativeExecutionVariantPlans& variant =
            physicalAttention->getNativeExecutionPlans().at(0, Impl::kPrimaryDynamicExpressionVariant);
        if (!variant.hasRetainedForward() || !variant.hasBackward() || variant.retained_forward->forward_state == nullptr) {
            throw runtime_error("A4 expected complete native forward/backward ownership for placed Attention.");
        }
        const auto diagnostics = variant.backward->attentionBackwardStateDiagnostics();
        if (diagnostics.size() != 1U || !diagnostics.front().linked_forward_state) {
            throw runtime_error("A4 expected one native AttentionBackward linked to its real forward state.");
        }

        const uintptr_t retainedForwardStateId =
            reinterpret_cast<uintptr_t>(variant.retained_forward->forward_state.get());
        const uintptr_t linkedBackwardForwardStateId = diagnostics.front().linked_forward_state_id;
        return PlacedAttentionOwner{
            .network = std::move(network),
            .placed = std::move(placed),
            .physicalAttention = std::move(physicalAttention),
            .retainedForwardStateId = retainedForwardStateId,
            .linkedBackwardForwardStateId = linkedBackwardForwardStateId,
        };
    };

    PlacedAttentionOwner first = placeAttention("attention_api_a4_stamp_state_owner_first");
    PlacedAttentionOwner second = placeAttention("attention_api_a4_stamp_state_owner_second");

    ASSERT_NE(first.retainedForwardStateId, 0U);
    ASSERT_NE(second.retainedForwardStateId, 0U);
    EXPECT_EQ(first.linkedBackwardForwardStateId, first.retainedForwardStateId);
    EXPECT_EQ(second.linkedBackwardForwardStateId, second.retainedForwardStateId);
    EXPECT_NE(first.retainedForwardStateId, second.retainedForwardStateId);
}

TEST(AttentionApi, A3NativeSharedBackwardIgnoresUnusedSavedForwardBindings) {
    constexpr uint32_t batchSize = 2;
    Api::Network network("attention_api_a3_unused_saved_forward_binding");
    Api::NetworkInput input = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("tokens")
                                  .dimensions({3, 16})
                                  .dataType(DataType::FP16)
                                  .build();
    Api::GradientRivet inputRivet =
        Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(inputRivet.getFeatureOutput().value())
                                   .keyInput(inputRivet.getFeatureOutput().value())
                                   .valueInput(inputRivet.getFeatureOutput().value())
                                   .numHeads(2)
                                   .headDim(8)
                                   .hasBias(false)
                                   .build();
    attention.freezeTraining();
    Api::GradientRivet outputRivet =
        Api::GradientRivet::Builder().network(network).tensor(attention.getFeatureOutput().value()).build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(outputRivet.getFeatureOutput().value())
                                    .dataType(DataType::FP16)
                                    .build();

    vector<Event> initDoneEvents;
    shared_ptr<Api::PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/false);
    synchronizeEvents(initDoneEvents);
    Impl::StampedNetwork& stamped = placed->getStampedNetwork(0);
    auto physicalAttention =
        dynamic_pointer_cast<Impl::Attention>(stamped.getPhysicalLayerFromApiLayer(attention.getId()));
    ASSERT_NE(physicalAttention, nullptr);

    // With Attention's parameters frozen, this native plan only propagates the
    // downstream gradient to its inputs.  Saved SDPA O is therefore a valid A2
    // retained candidate but is not referenced by this differentiated graph.
    // Placement must not pass that unused candidate to FusedEquation::stamp().
    const Impl::AttentionNativeExecutionVariantPlans& variant =
        physicalAttention->getNativeExecutionPlans().at(0, Impl::kPrimaryDynamicExpressionVariant);
    ASSERT_TRUE(variant.hasBackward());
    const vector<string> kinds = variant.backward->stageKindNames();
    EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "Attention"), 0);
    EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "AttentionBackward"), 1);
}

TEST(AttentionApi, A5NativeSharedBackwardWritesConnectedAndOptimizerGradientsDirectly) {
    constexpr uint32_t batchSize = 2;
    Api::Network network("attention_api_a5_native_gradient_destinations");
    Api::NetworkInput input = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("tokens")
                                  .dimensions({3, 16})
                                  .dataType(DataType::FP16)
                                  .build();
    Api::GradientRivet inputRivet =
        Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
    shared_ptr<Api::Sgd> sgd =
        Api::Sgd::Builder().initialLearningRate(0.01f).decay(0.0f).momentum(0.0f).build();
    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(inputRivet.getFeatureOutput().value())
                                   .keyInput(inputRivet.getFeatureOutput().value())
                                   .valueInput(inputRivet.getFeatureOutput().value())
                                   .numHeads(2)
                                   .headDim(8)
                                   .hasBias(false)
                                   .optimizer(sgd)
                                   .build();
    Api::GradientRivet outputRivet =
        Api::GradientRivet::Builder().network(network).tensor(attention.getFeatureOutput().value()).build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(outputRivet.getFeatureOutput().value())
                                    .dataType(DataType::FP16)
                                    .build();

    vector<Event> initDoneEvents;
    shared_ptr<Api::PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/false);
    synchronizeEvents(initDoneEvents);
    Impl::StampedNetwork& stamped = placed->getStampedNetwork(0);
    auto physicalAttention =
        dynamic_pointer_cast<Impl::Attention>(stamped.getPhysicalLayerFromApiLayer(attention.getId()));
    ASSERT_NE(physicalAttention, nullptr);

    const Impl::AttentionNativeExecutionVariantPlans& variant =
        physicalAttention->getNativeExecutionPlans().at(0, Impl::kPrimaryDynamicExpressionVariant);
    ASSERT_TRUE(variant.hasBackward());
    const auto finalOutputs = variant.backward->getFinalOutputs();

    ASSERT_EQ(physicalAttention->getErrorOutputs().size(), 3U);
    ASSERT_TRUE(physicalAttention->getErrorOutputs().at(0).has_value());
    ASSERT_TRUE(physicalAttention->getErrorOutputs().at(1).has_value());
    ASSERT_TRUE(physicalAttention->getErrorOutputs().at(2).has_value());
    ASSERT_TRUE(finalOutputs.contains("query_input_grad"));
    ASSERT_TRUE(finalOutputs.contains("key_input_grad"));
    ASSERT_TRUE(finalOutputs.contains("value_input_grad"));
    EXPECT_EQ(finalOutputs.at("query_input_grad"), physicalAttention->getErrorOutputs().at(0).value());
    EXPECT_EQ(finalOutputs.at("key_input_grad"), physicalAttention->getErrorOutputs().at(1).value());
    EXPECT_EQ(finalOutputs.at("value_input_grad"), physicalAttention->getErrorOutputs().at(2).value());

    for (const string& parameterName : physicalAttention->listParameters()) {
        const shared_ptr<Impl::PhysicalParameter> parameter = physicalAttention->getParameter(parameterName);
        ASSERT_NE(parameter, nullptr);
        ASSERT_TRUE(parameter->hasOptimizer());
        ASSERT_NE(parameter->getOptimizer(), nullptr);
        ASSERT_TRUE(parameter->getOptimizer()->getWeightsGradient().has_value());
        const string gradientName = parameterName + "_grad";
        ASSERT_TRUE(finalOutputs.contains(gradientName));
        EXPECT_EQ(finalOutputs.at(gradientName), parameter->getOptimizer()->getWeightsGradient().value());
    }
}

#ifdef THOR_DEBUG
TEST(AttentionApi, A5TrainingPhysicalAttentionExecutesExactlyOnceForwardAndBackward) {
    for (const bool useAdamW : {false, true}) {
        SCOPED_TRACE(useAdamW ? "AdamW optimizer" : "SGD optimizer");
        const ResidualAttentionTrainingResult result = runResidualAttentionTrainingCase(
            useAdamW ? "attention_api_a5_physical_execution_invariant_adamw"
                     : "attention_api_a5_physical_execution_invariant_sgd",
            true,
            false,
            0.0f,
            true,
            useAdamW);

        // AB0 measured 4 forwards / 2 backwards for this same logical Attention.
        // A5 cuts runtime over to the retained-state native shared VJP: backward
        // must add no forward dispatch and exactly one physical AttentionBackward.
        EXPECT_EQ(result.attentionExecutionsAfterForward.forwardCalls, 1U);
        EXPECT_EQ(result.attentionExecutionsAfterForward.backwardCalls, 0U);
        EXPECT_EQ(result.attentionExecutionsAfterBackward.forwardCalls, 1U);
        EXPECT_EQ(result.attentionExecutionsAfterBackward.backwardCalls, 1U);
    }
}


void expectSinglePhysicalAttentionForwardBackward(
    const Impl::CudnnScaledDotProductAttention::TestExecutionCounters& afterForward,
    const Impl::CudnnScaledDotProductAttention::TestExecutionCounters& afterBackward) {
    EXPECT_EQ(afterForward.forwardCalls, 1U);
    EXPECT_EQ(afterForward.backwardCalls, 0U);
    EXPECT_EQ(afterBackward.forwardCalls, 1U);
    EXPECT_EQ(afterBackward.backwardCalls, 1U);
}

Impl::CudnnScaledDotProductAttention::TestExecutionCounters runDenseQueryRaggedKvExecutionCountCase(
    Impl::CudnnScaledDotProductAttention::TestExecutionCounters& afterForward) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t queryLength = 4;
    constexpr uint32_t features = 16;
    constexpr uint64_t contextCapacity = 8;
    constexpr uint64_t activeContextRows = 7;
    const DataType dataType = DataType::FP16;

    Api::Network network("attention_api_a6_dense_query_ragged_kv_execution_count");
    Api::NetworkInput query = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("query")
                                  .dimensions({queryLength, features})
                                  .dataType(dataType)
                                  .build();
    Api::GradientRivet queryRivet =
        Api::GradientRivet::Builder().network(network).tensor(query.getFeatureOutput().value()).build();
    Api::RaggedTensor context = Api::RaggedNetworkInput::Builder()
                                    .network(network)
                                    .name("context")
                                    .valuesDataType(dataType)
                                    .offsetsDataType(DataType::UINT32)
                                    .trailingDimensions({features})
                                    .maxValuesPerRow(4).build();
    Api::GradientRivet contextRivet =
        Api::GradientRivet::Builder().network(network).tensor(context.getValues()).build();
    Api::RaggedTensor contextForAttention = context.withValues(contextRivet.getFeatureOutput().value());

    shared_ptr<Api::Sgd> sgd =
        Api::Sgd::Builder().initialLearningRate(0.01f).decay(0.0f).momentum(0.0f).build();
    Impl::RotaryPositionEmbeddingOptions rope;
    rope.rotary_dim = features;
    rope.compute_dtype = DataType::FP32;
    rope.output_dtype = dataType;
    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(queryRivet.getFeatureOutput().value())
                                   .keyInput(contextForAttention)
                                   .valueInput(contextForAttention)
                                   .numHeads(1)
                                   .headDim(features)
                                   .valueDim(features)
                                   .outputFeatures(features)
                                   .hasBias(false)
                                   .ropeOptions(rope)
                                   .queryRopePositionOffset(17)
                                   .keyRopePositionOffset(29)
                                   .weightsDataType(dataType)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(dataType)
                                   .optimizer(sgd)
                                   .build();
    Api::GradientRivet outputRivet =
        Api::GradientRivet::Builder().network(network).tensor(attention.getFeatureOutput().value()).build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(outputRivet.getFeatureOutput().value())
                                    .dataType(dataType)
                                    .build();

    vector<Event> initDoneEvents;
    shared_ptr<Api::PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/false);
    synchronizeEvents(initDoneEvents);
    if (placed == nullptr) throw runtime_error("A6 dense-query/ragged-KV case failed to place network.");
    Impl::StampedNetwork& stamped = placed->getStampedNetwork(0);
    auto physicalQuery = stamped.getNamedInput("query");
    auto physicalContextValues = stamped.getNamedInput("context.values");
    auto physicalContextOffsets = stamped.getManagedPartitionOffsetsInputForTest(context.getRowPartitionId());
    auto physicalAttention =
        dynamic_pointer_cast<Impl::Attention>(stamped.getPhysicalLayerFromApiLayer(attention.getId()));
    auto physicalOutput =
        dynamic_pointer_cast<Impl::NetworkOutput>(stamped.getPhysicalLayerFromApiLayer(output.getId()));
    if (physicalQuery == nullptr || physicalContextValues == nullptr || physicalContextOffsets == nullptr ||
        physicalAttention == nullptr || physicalOutput == nullptr) {
        throw runtime_error("A6 dense-query/ragged-KV case failed to resolve physical layers.");
    }
    if (!physicalAttention->getGradientUpdateStream().has_value()) {
        throw runtime_error("A6 dense-query/ragged-KV case requires a gradient update stream.");
    }
    Stream computeStream = physicalAttention->getStreams()[0];
    Stream gradientStream = physicalAttention->getGradientUpdateStream().value();
    for (const string& parameterName : physicalAttention->listParameters()) {
        const shared_ptr<Impl::PhysicalParameter> parameter = physicalAttention->getParameter(parameterName);
        if (parameter == nullptr || !parameter->getStorage().has_value()) {
            throw runtime_error("A6 dense-query/ragged-KV case encountered an unbacked parameter.");
        }
        setParameterTensor(parameter,
                           deterministicValues(tensorNumel(parameter->getStorage().value()),
                                               0.04f,
                                               deterministicParameterPhase(parameterName)),
                           computeStream);
    }
    computeStream.synchronize();

    Impl::Tensor queryHost(cpuPlacement,
                           Impl::TensorDescriptor(dataType, {batchSize, queryLength, features}));
    writeCpuTensor(queryHost,
                   deterministicValues(static_cast<uint64_t>(batchSize) * queryLength * features, 0.02f, 0.11f));
    Impl::Tensor contextValuesHost(cpuPlacement,
                                   Impl::TensorDescriptor(dataType, {contextCapacity, features}));
    vector<float> contextValues = deterministicValues(contextCapacity * features, 0.015f, 0.23f);
    Impl::Tensor contextOffsetsHost(cpuPlacement,
                                    Impl::TensorDescriptor(DataType::UINT32, {batchSize + 1}));
    writeCpuTensor(contextValuesHost, contextValues);
    writeCpuUint32Tensor(contextOffsetsHost, {0U, 3U, static_cast<uint32_t>(activeContextRows)});

    Impl::CudnnScaledDotProductAttention::resetTestExecutionCounters();
    physicalQuery->forward(queryHost, false, batchSize);
    physicalContextValues->forward(contextValuesHost, false, batchSize);
    forwardPhysicalRowPartitionOffsets(
        *physicalContextOffsets, contextOffsetsHost, batchSize, contextCapacity, activeContextRows);
    physicalOutput->getOutputReadyEvent().synchronize();
    afterForward = Impl::CudnnScaledDotProductAttention::testExecutionCounters();

    if (physicalAttention->getErrorInputs().size() != 1U || !physicalAttention->getErrorInputs().front().has_value()) {
        throw runtime_error("A6 dense-query/ragged-KV case expected one downstream error input.");
    }
    Impl::Tensor errorInput = physicalAttention->getErrorInputs().front().value();
    Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
    writeCpuTensor(errorInputHost, deterministicValues(tensorNumel(errorInput), 0.01f, 0.31f));
    errorInput.copyFromAsync(errorInputHost, computeStream);
    physicalAttention->backward(errorInput, batchSize);
    computeStream.synchronize();
    gradientStream.synchronize();
    return Impl::CudnnScaledDotProductAttention::testExecutionCounters();
}

TEST(AttentionApi, A6DenseCrossBiasRopeSdpaDropoutExecutesExactlyOnce) {
    const ResidualAttentionTrainingResult result = runResidualAttentionTrainingCase(
        "attention_api_a6_dense_cross_bias_rope_sdpa_dropout",
        /*fused=*/true,
        /*crossAttention=*/true,
        /*dropoutProbability=*/0.125f,
        /*trainingDropoutEnabled=*/true,
        /*useAdamW=*/true,
        /*hasBias=*/true,
        /*useRope=*/true);
    expectSinglePhysicalAttentionForwardBackward(
        result.attentionExecutionsAfterForward, result.attentionExecutionsAfterBackward);
}

TEST(AttentionApi, A6FrozenParametersStillExecuteOneAttentionBackwardForInputGradient) {
    const ResidualAttentionTrainingResult result = runResidualAttentionTrainingCase(
        "attention_api_a6_frozen_parameters_input_gradient",
        /*fused=*/true,
        /*crossAttention=*/false,
        /*dropoutProbability=*/0.0f,
        /*trainingDropoutEnabled=*/true,
        /*useAdamW=*/false,
        /*hasBias=*/true,
        /*useRope=*/false,
        /*freezeAttentionTraining=*/true);
    expectSinglePhysicalAttentionForwardBackward(
        result.attentionExecutionsAfterForward, result.attentionExecutionsAfterBackward);
}

TEST(AttentionApi, A6DisabledTrainingDropoutVariantStillExecutesExactlyOnce) {
    const ResidualAttentionTrainingResult result = runResidualAttentionTrainingCase(
        "attention_api_a6_disabled_training_dropout_execution_count",
        /*fused=*/true,
        /*crossAttention=*/false,
        /*dropoutProbability=*/0.5f,
        /*trainingDropoutEnabled=*/false,
        /*useAdamW=*/true);
    expectSinglePhysicalAttentionForwardBackward(
        result.attentionExecutionsAfterForward, result.attentionExecutionsAfterBackward);
}

TEST(AttentionApi, A6OutputDropoutResidualExecutesExactlyOnce) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t sequenceLength = 3;
    constexpr uint32_t features = 8;
    const DataType dataType = DataType::BF16;

    Api::Network network("attention_api_a6_output_dropout_execution_count");
    Api::NetworkInput input = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("tokens")
                                  .dimensions({sequenceLength, features})
                                  .dataType(dataType)
                                  .build();
    Api::NetworkInput residual = Api::NetworkInput::Builder()
                                     .network(network)
                                     .name("residual")
                                     .dimensions({sequenceLength, features})
                                     .dataType(dataType)
                                     .build();
    Api::GradientRivet inputRivet =
        Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
    Api::GradientRivet residualRivet =
        Api::GradientRivet::Builder().network(network).tensor(residual.getFeatureOutput().value()).build();
    shared_ptr<Api::AdamW> adamw = Api::AdamW::Builder()
                                       .alpha(0.003f)
                                       .beta1(0.9f)
                                       .beta2(0.99f)
                                       .epsilon(1.0e-8f)
                                       .weightDecay(0.0f)
                                       .build();
    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(inputRivet.getFeatureOutput().value())
                                   .keyInput(inputRivet.getFeatureOutput().value())
                                   .valueInput(inputRivet.getFeatureOutput().value())
                                   .numHeads(1)
                                   .headDim(features)
                                   .valueDim(features)
                                   .outputFeatures(features)
                                   .weightsDataType(dataType)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(dataType)
                                   .optimizer(adamw)
                                   .outputDropoutProbability(0.25f)
                                   .outputDropoutSeed(9876)
                                   .residualInput(residualRivet.getFeatureOutput().value())
                                   .build();
    Api::GradientRivet outputRivet =
        Api::GradientRivet::Builder().network(network).tensor(attention.getFeatureOutput().value()).build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(outputRivet.getFeatureOutput().value())
                                    .dataType(dataType)
                                    .build();

    vector<Event> initDoneEvents;
    shared_ptr<Api::PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/false);
    synchronizeEvents(initDoneEvents);
    ASSERT_NE(placed, nullptr);
    Impl::StampedNetwork& stamped = placed->getStampedNetwork(0);
    auto physicalInput =
        dynamic_pointer_cast<Impl::NetworkInput>(stamped.getPhysicalLayerFromApiLayer(input.getId()));
    auto physicalResidual =
        dynamic_pointer_cast<Impl::NetworkInput>(stamped.getPhysicalLayerFromApiLayer(residual.getId()));
    auto physicalOutput =
        dynamic_pointer_cast<Impl::NetworkOutput>(stamped.getPhysicalLayerFromApiLayer(output.getId()));
    auto physicalAttention =
        dynamic_pointer_cast<Impl::Attention>(stamped.getPhysicalLayerFromApiLayer(attention.getId()));
    ASSERT_NE(physicalInput, nullptr);
    ASSERT_NE(physicalResidual, nullptr);
    ASSERT_NE(physicalOutput, nullptr);
    ASSERT_NE(physicalAttention, nullptr);
    ASSERT_TRUE(physicalAttention->getGradientUpdateStream().has_value());

    Impl::Tensor inputHost(cpuPlacement,
                           Impl::TensorDescriptor(dataType, {batchSize, sequenceLength, features}));
    Impl::Tensor residualHost(cpuPlacement,
                              Impl::TensorDescriptor(dataType, {batchSize, sequenceLength, features}));
    writeCpuTensor(inputHost,
                   deterministicValues(static_cast<uint64_t>(batchSize) * sequenceLength * features, 0.08f, 0.17f));
    writeCpuTensor(residualHost,
                   deterministicValues(static_cast<uint64_t>(batchSize) * sequenceLength * features, 0.04f, 0.41f));

    Impl::CudnnScaledDotProductAttention::resetTestExecutionCounters();
    physicalInput->forward(inputHost, false, batchSize);
    physicalResidual->forward(residualHost, false, batchSize);
    physicalOutput->getOutputReadyEvent().synchronize();
    const auto afterForward = Impl::CudnnScaledDotProductAttention::testExecutionCounters();

    ASSERT_EQ(physicalAttention->getErrorInputs().size(), 1U);
    ASSERT_TRUE(physicalAttention->getErrorInputs().front().has_value());
    Impl::Tensor errorInput = physicalAttention->getErrorInputs().front().value();
    Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
    writeCpuTensor(errorInputHost, deterministicValues(tensorNumel(errorInput), 0.02f, 0.29f));
    Stream computeStream = physicalAttention->getStreams()[0];
    errorInput.copyFromAsync(errorInputHost, computeStream);
    physicalAttention->backward(errorInput, batchSize);
    computeStream.synchronize();
    physicalAttention->getGradientUpdateStream().value().synchronize();
    const auto afterBackward = Impl::CudnnScaledDotProductAttention::testExecutionCounters();
    expectSinglePhysicalAttentionForwardBackward(afterForward, afterBackward);
}

TEST(AttentionApi, A6RaggedTrainingModesExecuteExactlyOnce) {
    for (const bool denseContext : {false, true}) {
        SCOPED_TRACE(denseContext ? "ragged query + dense K/V" : "fully ragged self-attention");
        const RaggedAttentionPoisonTrainingResult result = runRaggedQueryAttentionPoisonTrainingCase(
            denseContext ? "attention_api_a6_ragged_query_dense_kv" : "attention_api_a6_fully_ragged_self",
            denseContext,
            ThorTest::RaggedInactivePoison::PositiveFinite,
            ThorTest::RaggedInactivePoison::NaN);
        expectSinglePhysicalAttentionForwardBackward(
            result.attentionExecutionsAfterForward, result.attentionExecutionsAfterBackward);
    }

    Impl::CudnnScaledDotProductAttention::TestExecutionCounters denseQueryRaggedKvAfterForward;
    const auto denseQueryRaggedKvAfterBackward =
        runDenseQueryRaggedKvExecutionCountCase(denseQueryRaggedKvAfterForward);
    expectSinglePhysicalAttentionForwardBackward(
        denseQueryRaggedKvAfterForward, denseQueryRaggedKvAfterBackward);
}

TEST(AttentionApi, A6ThreeLayerStackExecutesThreeForwardsAndThreeBackwards) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t sequenceLength = 4;
    constexpr uint32_t features = 16;
    const DataType dataType = DataType::BF16;

    Api::Network network("attention_api_a6_three_layer_execution_count");
    Api::NetworkInput input = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("tokens")
                                  .dimensions({sequenceLength, features})
                                  .dataType(dataType)
                                  .build();
    Api::GradientRivet inputRivet =
        Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
    shared_ptr<Api::Sgd> sgd =
        Api::Sgd::Builder().initialLearningRate(0.01f).decay(0.0f).momentum(0.0f).build();

    Api::Tensor current = inputRivet.getFeatureOutput().value();
    vector<uint64_t> attentionIds;
    attentionIds.reserve(3);
    for (uint32_t i = 0; i < 3; ++i) {
        Api::Attention attention = Api::Attention::Builder()
                                       .network(network)
                                       .queryInput(current)
                                       .keyInput(current)
                                       .valueInput(current)
                                       .numHeads(2)
                                       .headDim(8)
                                       .valueDim(8)
                                       .outputFeatures(features)
                                       .hasBias(i == 1)
                                       .weightsDataType(dataType)
                                       .computeDataType(DataType::FP32)
                                       .outputDataType(dataType)
                                       .optimizer(sgd)
                                       .build();
        current = attention.getFeatureOutput().value();
        attentionIds.push_back(attention.getId());
    }
    Api::GradientRivet outputRivet = Api::GradientRivet::Builder().network(network).tensor(current).build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(outputRivet.getFeatureOutput().value())
                                    .dataType(dataType)
                                    .build();

    vector<Event> initDoneEvents;
    shared_ptr<Api::PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/false);
    synchronizeEvents(initDoneEvents);
    ASSERT_NE(placed, nullptr);
    Impl::StampedNetwork& stamped = placed->getStampedNetwork(0);
    auto physicalInput =
        dynamic_pointer_cast<Impl::NetworkInput>(stamped.getPhysicalLayerFromApiLayer(input.getId()));
    auto physicalOutput =
        dynamic_pointer_cast<Impl::NetworkOutput>(stamped.getPhysicalLayerFromApiLayer(output.getId()));
    ASSERT_NE(physicalInput, nullptr);
    ASSERT_NE(physicalOutput, nullptr);

    vector<shared_ptr<Impl::Attention>> physicalAttentions;
    for (uint32_t i = 0; i < attentionIds.size(); ++i) {
        auto physicalAttention =
            dynamic_pointer_cast<Impl::Attention>(stamped.getPhysicalLayerFromApiLayer(attentionIds[i]));
        ASSERT_NE(physicalAttention, nullptr);
        ASSERT_TRUE(physicalAttention->getGradientUpdateStream().has_value());
        Stream stream = physicalAttention->getStreams()[0];
        for (const string& parameterName : physicalAttention->listParameters()) {
            const shared_ptr<Impl::PhysicalParameter> parameter = physicalAttention->getParameter(parameterName);
            ASSERT_NE(parameter, nullptr);
            ASSERT_TRUE(parameter->getStorage().has_value());
            setParameterTensor(parameter,
                               deterministicValues(tensorNumel(parameter->getStorage().value()),
                                                   0.03f,
                                                   deterministicParameterPhase(parameterName) + 0.07f * i),
                               stream);
        }
        stream.synchronize();
        physicalAttentions.push_back(std::move(physicalAttention));
    }

    Impl::Tensor inputHost(cpuPlacement,
                           Impl::TensorDescriptor(dataType, {batchSize, sequenceLength, features}));
    writeCpuTensor(inputHost,
                   deterministicValues(static_cast<uint64_t>(batchSize) * sequenceLength * features, 0.08f, 0.13f));

    Impl::CudnnScaledDotProductAttention::resetTestExecutionCounters();
    physicalInput->forward(inputHost, false, batchSize);
    physicalOutput->getOutputReadyEvent().synchronize();
    const auto afterForward = Impl::CudnnScaledDotProductAttention::testExecutionCounters();
    EXPECT_EQ(afterForward.forwardCalls, 3U);
    EXPECT_EQ(afterForward.backwardCalls, 0U);

    shared_ptr<Impl::Attention> terminalAttention = physicalAttentions.back();
    ASSERT_EQ(terminalAttention->getErrorInputs().size(), 1U);
    ASSERT_TRUE(terminalAttention->getErrorInputs().front().has_value());
    Impl::Tensor errorInput = terminalAttention->getErrorInputs().front().value();
    Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
    writeCpuTensor(errorInputHost, deterministicValues(tensorNumel(errorInput), 0.02f, 0.37f));
    Stream terminalStream = terminalAttention->getStreams()[0];
    errorInput.copyFromAsync(errorInputHost, terminalStream);
    terminalAttention->backward(errorInput, batchSize);

    for (const shared_ptr<Impl::Attention>& physicalAttention : physicalAttentions) {
        physicalAttention->getStreams()[0].synchronize();
        physicalAttention->getGradientUpdateStream().value().synchronize();
    }
    const auto afterBackward = Impl::CudnnScaledDotProductAttention::testExecutionCounters();
    EXPECT_EQ(afterBackward.forwardCalls, 3U)
        << "No Attention forward may be replayed after backward begins.";
    EXPECT_EQ(afterBackward.backwardCalls, 3U);
}

#endif

TEST(AttentionApi, ResidualEpilogueForwardBackwardMatchesUnfusedSelfAttention) {
    expectResidualAttentionTrainingMatchesUnfused(false);
}

TEST(AttentionApi, ResidualEpilogueForwardBackwardMatchesUnfusedCrossAttention) {
    expectResidualAttentionTrainingMatchesUnfused(true);
}

// An epilogue that is not pointwise (the mean over the query axis, taken off) runs on Attention's public [B, Q, O]: it
// trains exactly as the same expression in a layer after Attention. On the projection's [B*Q, O] the mean would be over
// the output features.
TEST(AttentionApi, EpilogueOverTheQueryAxisForwardBackwardMatchesTheSameExpressionAfterSelfAttention) {
    expectResidualAttentionTrainingMatchesUnfused(false, /*centerOverQuery=*/true);
}

TEST(AttentionApi, EpilogueOverTheQueryAxisForwardBackwardMatchesTheSameExpressionAfterCrossAttention) {
    expectResidualAttentionTrainingMatchesUnfused(true, /*centerOverQuery=*/true);
}

TEST(AttentionApi, TrainingDropoutFusedAdamWUpdateBindsTensorRuntimeScalars) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t sequenceLength = 3;
    constexpr uint32_t features = 8;
    const DataType dataType = DataType::BF16;

    shared_ptr<Api::AdamW> adamw = Api::AdamW::Builder()
                                        .alpha(0.003f)
                                        .beta1(0.9f)
                                        .beta2(0.99f)
                                        .epsilon(1.0e-8f)
                                        .weightDecay(0.0f)
                                        .build();

    Api::Network network("attention_api_training_dropout_fused_adamw_runtime_scalars");
    Api::NetworkInput input = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("tokens")
                                  .dimensions({sequenceLength, features})
                                  .dataType(dataType)
                                  .build();
    Api::GradientRivet inputRivet =
        Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(inputRivet.getFeatureOutput().value()).keyInput(inputRivet.getFeatureOutput().value()).valueInput(inputRivet.getFeatureOutput().value())
                                   .numHeads(2)
                                   .headDim(8)
                                   .weightsDataType(dataType)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(dataType)
                                   .optimizer(adamw)
                                   .sdpaDropout(0.25f, 1234, 0)
                                   .build();
    Api::GradientRivet outputRivet =
        Api::GradientRivet::Builder().network(network).tensor(attention.getFeatureOutput().value()).build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(outputRivet.getFeatureOutput().value())
                                    .dataType(dataType)
                                    .build();

    vector<Event> initDoneEvents;
    shared_ptr<Api::PlacedNetwork> placedNetwork;
    ASSERT_NO_THROW(placedNetwork = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/false));
    ASSERT_NE(placedNetwork, nullptr);
    synchronizeEvents(initDoneEvents);

    Impl::StampedNetwork& stampedNetwork = placedNetwork->getStampedNetwork(0);
    auto physicalInput =
        dynamic_pointer_cast<Impl::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(input.getId()));
    auto physicalOutput =
        dynamic_pointer_cast<Impl::NetworkOutput>(stampedNetwork.getPhysicalLayerFromApiLayer(output.getId()));
    auto physicalAttention =
        dynamic_pointer_cast<Impl::CustomLayer>(stampedNetwork.getPhysicalLayerFromApiLayer(attention.getId()));
    ASSERT_NE(physicalInput, nullptr);
    ASSERT_NE(physicalOutput, nullptr);
    ASSERT_NE(physicalAttention, nullptr);
    ASSERT_TRUE(physicalAttention->getGradientUpdateStream().has_value());

    const vector<float> inputValues =
        deterministicValues(static_cast<uint64_t>(batchSize) * sequenceLength * features, 0.20f, 0.17f);
    Impl::Tensor inputHost(cpuPlacement,
                           Impl::TensorDescriptor(dataType, {batchSize, sequenceLength, features}));
    writeCpuTensor(inputHost, inputValues);
    ASSERT_NO_THROW(physicalInput->forward(inputHost, false, batchSize));
    ASSERT_NO_THROW(physicalOutput->getOutputReadyEvent().synchronize());

    ASSERT_EQ(physicalAttention->getErrorInputs().size(), 1U);
    ASSERT_TRUE(physicalAttention->getErrorInputs().front().has_value());
    Impl::Tensor errorInput = physicalAttention->getErrorInputs().front().value();
    Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
    writeCpuTensor(errorInputHost,
                   deterministicValues(tensorNumel(errorInput), 0.10f, 0.31f));
    Stream computeStream = physicalAttention->getStreams()[0];
    errorInput.copyFromAsync(errorInputHost, computeStream);

    ASSERT_NO_THROW(physicalAttention->backward(errorInput, batchSize));
    ASSERT_NO_THROW(computeStream.synchronize());
    ASSERT_NO_THROW(physicalAttention->getGradientUpdateStream().value().synchronize());
}

TEST(AttentionApi, OutputDropoutResidualUsesResidualPlusDroppedProjectionAndIdentityResidualGradient) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t sequenceLength = 3;
    constexpr uint32_t features = 8;
    constexpr float dropoutProbability = 0.5f;
    constexpr float dropoutScale = 1.0f / (1.0f - dropoutProbability);
    const DataType dataType = DataType::BF16;

    shared_ptr<Api::AdamW> adamw = Api::AdamW::Builder()
                                        .alpha(0.003f)
                                        .beta1(0.9f)
                                        .beta2(0.99f)
                                        .epsilon(1.0e-8f)
                                        .weightDecay(0.0f)
                                        .build();

    Api::Network network("attention_api_output_dropout_residual_numerical_semantics");
    Api::NetworkInput input = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("tokens")
                                  .dimensions({sequenceLength, features})
                                  .dataType(dataType)
                                  .build();
    Api::NetworkInput residual = Api::NetworkInput::Builder()
                                     .network(network)
                                     .name("residual")
                                     .dimensions({sequenceLength, features})
                                     .dataType(dataType)
                                     .build();
    Api::GradientRivet inputRivet =
        Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
    Api::GradientRivet residualRivet =
        Api::GradientRivet::Builder().network(network).tensor(residual.getFeatureOutput().value()).build();
    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(inputRivet.getFeatureOutput().value()).keyInput(inputRivet.getFeatureOutput().value()).valueInput(inputRivet.getFeatureOutput().value())
                                   .numHeads(1)
                                   .headDim(8)
                                   .weightsDataType(dataType)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(dataType)
                                   .optimizer(adamw)
                                   .outputDropoutProbability(dropoutProbability)
                                   .outputDropoutSeed(12345)
                                   .residualInput(residualRivet.getFeatureOutput().value())
                                   .build();
    Api::GradientRivet outputRivet =
        Api::GradientRivet::Builder().network(network).tensor(attention.getFeatureOutput().value()).build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(outputRivet.getFeatureOutput().value())
                                    .dataType(dataType)
                                    .build();

    vector<Event> initDoneEvents;
    shared_ptr<Api::PlacedNetwork> placedNetwork = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/false);
    synchronizeEvents(initDoneEvents);

    Impl::StampedNetwork& stampedNetwork = placedNetwork->getStampedNetwork(0);
    auto physicalInput =
        dynamic_pointer_cast<Impl::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(input.getId()));
    auto physicalResidual =
        dynamic_pointer_cast<Impl::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(residual.getId()));
    auto physicalOutput =
        dynamic_pointer_cast<Impl::NetworkOutput>(stampedNetwork.getPhysicalLayerFromApiLayer(output.getId()));
    auto physicalAttention =
        dynamic_pointer_cast<Impl::CustomLayer>(stampedNetwork.getPhysicalLayerFromApiLayer(attention.getId()));
    ASSERT_NE(physicalInput, nullptr);
    ASSERT_NE(physicalResidual, nullptr);
    ASSERT_NE(physicalOutput, nullptr);
    ASSERT_NE(physicalAttention, nullptr);

    const uint64_t numElements = static_cast<uint64_t>(batchSize) * sequenceLength * features;
    const vector<float> inputValues = deterministicValues(numElements, 0.20f, 0.17f);
    const vector<float> residualValues = deterministicValues(numElements, 0.07f, 0.41f);
    Impl::Tensor inputHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, sequenceLength, features}));
    Impl::Tensor residualHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, sequenceLength, features}));
    writeCpuTensor(inputHost, inputValues);
    writeCpuTensor(residualHost, residualValues);

    // Validation selects Attention's deterministic evaluation variant and, unlike a
    // training forward, drains the forward-pass bookkeeping without requiring a
    // backward pass. This gives us a same-parameter projection + residual baseline
    // without abandoning a training variant whose backward would still be pending.
    physicalInput->forward(inputHost, true, batchSize);
    physicalResidual->forward(residualHost, true, batchSize);
    physicalOutput->getOutputReadyEvent().synchronize();
    const vector<float> deterministicOutput = readCpuTensor(physicalOutput->getFeatureOutput().value());

#ifdef THOR_DEBUG
    // A6 measures only the training pass. The deterministic validation forward above
    // is an intentional reference computation and is excluded from the invariant.
    Impl::CudnnScaledDotProductAttention::resetTestExecutionCounters();
#endif
    physicalInput->forward(inputHost, false, batchSize);
    physicalResidual->forward(residualHost, false, batchSize);
    physicalOutput->getOutputReadyEvent().synchronize();
#ifdef THOR_DEBUG
    const auto a6AfterForward = Impl::CudnnScaledDotProductAttention::testExecutionCounters();
    EXPECT_EQ(a6AfterForward.forwardCalls, 1U);
    EXPECT_EQ(a6AfterForward.backwardCalls, 0U);
#endif
    const vector<float> stochasticOutput = readCpuTensor(physicalOutput->getFeatureOutput().value());

    ASSERT_EQ(deterministicOutput.size(), residualValues.size());
    ASSERT_EQ(stochasticOutput.size(), residualValues.size());
    uint64_t kept = 0;
    uint64_t dropped = 0;
    for (size_t i = 0; i < stochasticOutput.size(); ++i) {
        const float projected = deterministicOutput[i] - residualValues[i];
        const float expectedDropped = residualValues[i];
        const float expectedKept = residualValues[i] + projected * dropoutScale;
        const float droppedError = std::abs(stochasticOutput[i] - expectedDropped);
        const float keptError = std::abs(stochasticOutput[i] - expectedKept);
        EXPECT_LT(std::min(droppedError, keptError), 6.0e-2f) << "at element " << i;
        if (droppedError <= keptError) {
            ++dropped;
        } else {
            ++kept;
        }
    }
    EXPECT_GT(kept, 0U);
    EXPECT_GT(dropped, 0U);

    ASSERT_EQ(physicalAttention->getErrorInputs().size(), 1U);
    ASSERT_TRUE(physicalAttention->getErrorInputs().front().has_value());
    ASSERT_EQ(physicalAttention->getErrorOutputs().size(), 4U);
    ASSERT_TRUE(physicalAttention->getErrorOutputs().at(3).has_value());
    const vector<float> upstreamGradient = deterministicValues(numElements, 0.10f, 0.31f);
    Impl::Tensor errorInput = physicalAttention->getErrorInputs().front().value();
    Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
    writeCpuTensor(errorInputHost, upstreamGradient);
    Stream computeStream = physicalAttention->getStreams()[0];
    errorInput.copyFromAsync(errorInputHost, computeStream);
    physicalAttention->backward(errorInput, batchSize);
    const vector<float> residualGradient =
        readCpuTensor(copyTensorToCpu(physicalAttention->getErrorOutputs().at(3).value(), computeStream));
    expectAllClose(residualGradient, upstreamGradient, 2.0e-2f, 2.0e-2f);
    computeStream.synchronize();
    physicalAttention->getGradientUpdateStream().value().synchronize();
#ifdef THOR_DEBUG
    const auto a6AfterBackward = Impl::CudnnScaledDotProductAttention::testExecutionCounters();
    EXPECT_EQ(a6AfterBackward.forwardCalls, 1U)
        << "Output-dropout backward must not replay Attention forward.";
    EXPECT_EQ(a6AfterBackward.backwardCalls, 1U);
#endif
}

TEST(AttentionApi, OutputDropoutResidualFusedAdamWUpdateBindsTensorRuntimeScalars) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t sequenceLength = 3;
    constexpr uint32_t features = 8;
    const DataType dataType = DataType::BF16;

    shared_ptr<Api::AdamW> adamw = Api::AdamW::Builder()
                                        .alpha(0.003f)
                                        .beta1(0.9f)
                                        .beta2(0.99f)
                                        .epsilon(1.0e-8f)
                                        .weightDecay(0.0f)
                                        .build();

    Api::Network network("attention_api_output_dropout_residual_fused_adamw_runtime_scalars");
    Api::NetworkInput input = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("tokens")
                                  .dimensions({sequenceLength, features})
                                  .dataType(dataType)
                                  .build();
    Api::NetworkInput residual = Api::NetworkInput::Builder()
                                     .network(network)
                                     .name("residual")
                                     .dimensions({sequenceLength, features})
                                     .dataType(dataType)
                                     .build();
    Api::GradientRivet inputRivet =
        Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
    Api::GradientRivet residualRivet =
        Api::GradientRivet::Builder().network(network).tensor(residual.getFeatureOutput().value()).build();
    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(inputRivet.getFeatureOutput().value()).keyInput(inputRivet.getFeatureOutput().value()).valueInput(inputRivet.getFeatureOutput().value())
                                   .numHeads(2)
                                   .headDim(8)
                                   .weightsDataType(dataType)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(dataType)
                                   .optimizer(adamw)
                                   .outputDropoutProbability(0.25f)
                                   .outputDropoutSeed(9876)
                                   .residualInput(residualRivet.getFeatureOutput().value())
                                   .build();
    Api::GradientRivet outputRivet =
        Api::GradientRivet::Builder().network(network).tensor(attention.getFeatureOutput().value()).build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(outputRivet.getFeatureOutput().value())
                                    .dataType(dataType)
                                    .build();

    vector<Event> initDoneEvents;
    shared_ptr<Api::PlacedNetwork> placedNetwork;
    ASSERT_NO_THROW(placedNetwork = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/false));
    ASSERT_NE(placedNetwork, nullptr);
    synchronizeEvents(initDoneEvents);

    Impl::StampedNetwork& stampedNetwork = placedNetwork->getStampedNetwork(0);
    auto physicalInput =
        dynamic_pointer_cast<Impl::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(input.getId()));
    auto physicalResidual =
        dynamic_pointer_cast<Impl::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(residual.getId()));
    auto physicalOutput =
        dynamic_pointer_cast<Impl::NetworkOutput>(stampedNetwork.getPhysicalLayerFromApiLayer(output.getId()));
    auto physicalAttention =
        dynamic_pointer_cast<Impl::CustomLayer>(stampedNetwork.getPhysicalLayerFromApiLayer(attention.getId()));
    ASSERT_NE(physicalInput, nullptr);
    ASSERT_NE(physicalResidual, nullptr);
    ASSERT_NE(physicalOutput, nullptr);
    ASSERT_NE(physicalAttention, nullptr);
    ASSERT_TRUE(physicalAttention->getGradientUpdateStream().has_value());

    const uint64_t numElements = static_cast<uint64_t>(batchSize) * sequenceLength * features;
    Impl::Tensor inputHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, sequenceLength, features}));
    Impl::Tensor residualHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, sequenceLength, features}));
    writeCpuTensor(inputHost, deterministicValues(numElements, 0.20f, 0.17f));
    writeCpuTensor(residualHost, deterministicValues(numElements, 0.07f, 0.41f));
    ASSERT_NO_THROW(physicalInput->forward(inputHost, false, batchSize));
    ASSERT_NO_THROW(physicalResidual->forward(residualHost, false, batchSize));
    ASSERT_NO_THROW(physicalOutput->getOutputReadyEvent().synchronize());

    ASSERT_EQ(physicalAttention->getErrorInputs().size(), 1U);
    ASSERT_TRUE(physicalAttention->getErrorInputs().front().has_value());
    Impl::Tensor errorInput = physicalAttention->getErrorInputs().front().value();
    Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
    writeCpuTensor(errorInputHost, deterministicValues(tensorNumel(errorInput), 0.10f, 0.31f));
    Stream computeStream = physicalAttention->getStreams()[0];
    errorInput.copyFromAsync(errorInputHost, computeStream);

    ASSERT_NO_THROW(physicalAttention->backward(errorInput, batchSize));
    ASSERT_NO_THROW(computeStream.synchronize());
    ASSERT_NO_THROW(physicalAttention->getGradientUpdateStream().value().synchronize());
}

TEST(AttentionApi, DisabledTrainingDropoutUsesDeterministicForwardAndMatchingBackwardVariant) {
    const ResidualAttentionTrainingResult noDropout =
        runResidualAttentionTrainingCase("attention_api_training_dropout_disabled_control",
                                         /*fused=*/true,
                                         /*crossAttention=*/false,
                                         /*dropoutProbability=*/0.0f,
                                         /*trainingDropoutEnabled=*/true);
    const ResidualAttentionTrainingResult configuredButDisabled =
        runResidualAttentionTrainingCase("attention_api_training_dropout_configured_but_disabled",
                                         /*fused=*/true,
                                         /*crossAttention=*/false,
                                         /*dropoutProbability=*/0.5f,
                                         /*trainingDropoutEnabled=*/false);

    expectAllClose(configuredButDisabled.output, noDropout.output, 1.8e-1f, 1.8e-1f);
    expectAllClose(configuredButDisabled.queryGradient, noDropout.queryGradient, 1.8e-1f, 1.8e-1f);
    ASSERT_EQ(configuredButDisabled.parametersAfter.size(), noDropout.parametersAfter.size());
    for (const auto& [parameterName, configuredValues] : configuredButDisabled.parametersAfter) {
        ASSERT_TRUE(noDropout.parametersAfter.contains(parameterName));
        expectAllClose(configuredValues, noDropout.parametersAfter.at(parameterName), 1.8e-1f, 1.8e-1f);
    }
}

TEST(AttentionApi, DynamicNtkRejectsSequenceLengthMetadataBeyondFp32ExactIntegerRange) {
    constexpr uint64_t maxExactFp32Integer = uint64_t{1} << 24;

    Impl::RotaryPositionEmbeddingOptions rope;
    rope.rotary_dim = 8;
    rope.scaling_kind = Impl::RotaryScalingKind::DynamicNTK;
    rope.scaling_factor = 2.0;
    rope.original_max_position_embeddings = 4096;
    rope.output_dtype = DataType::BF16;
    rope.compute_dtype = DataType::FP32;

    Api::Network boundaryNetwork("attention_api_dynamic_ntk_fp32_exact_boundary");
    Api::NetworkInput boundaryInput = Api::NetworkInput::Builder()
                                          .network(boundaryNetwork)
                                          .name("tokens")
                                          .dimensions({64, 8})
                                          .dataType(DataType::BF16)
                                          .build();
    rope.position_offset = static_cast<int64_t>(maxExactFp32Integer - 64);
    EXPECT_NO_THROW((Api::Attention::Builder()
                         .network(boundaryNetwork)
                         .queryInput(boundaryInput.getFeatureOutput().value()).keyInput(boundaryInput.getFeatureOutput().value()).valueInput(boundaryInput.getFeatureOutput().value())
                         .numHeads(1)
                         .headDim(8)
                         .ropeOptions(rope)
                         .build()));

    Api::Network overflowNetwork("attention_api_dynamic_ntk_fp32_exact_overflow");
    Api::NetworkInput overflowInput = Api::NetworkInput::Builder()
                                          .network(overflowNetwork)
                                          .name("tokens")
                                          .dimensions({64, 8})
                                          .dataType(DataType::BF16)
                                          .build();
    rope.position_offset = static_cast<int64_t>(maxExactFp32Integer - 63);
    EXPECT_THROW((Api::Attention::Builder()
                      .network(overflowNetwork)
                      .queryInput(overflowInput.getFeatureOutput().value()).keyInput(overflowInput.getFeatureOutput().value()).valueInput(overflowInput.getFeatureOutput().value())
                      .numHeads(1)
                      .headDim(8)
                      .ropeOptions(rope)
                      .build()),
                 std::invalid_argument);

    Api::Network independentOverflowNetwork("attention_api_dynamic_ntk_independent_query_offset_fp32_overflow");
    Api::NetworkInput independentOverflowInput = Api::NetworkInput::Builder()
                                                     .network(independentOverflowNetwork)
                                                     .name("tokens")
                                                     .dimensions({64, 8})
                                                     .dataType(DataType::BF16)
                                                     .build();
    rope.position_offset = 0;
    EXPECT_THROW((Api::Attention::Builder()
                      .network(independentOverflowNetwork)
                      .queryInput(independentOverflowInput.getFeatureOutput().value()).keyInput(independentOverflowInput.getFeatureOutput().value()).valueInput(independentOverflowInput.getFeatureOutput().value())
                      .numHeads(1)
                      .headDim(8)
                      .ropeOptions(rope)
                      .queryRopePositionOffset(static_cast<int64_t>(maxExactFp32Integer - 63))
                      .keyRopePositionOffset(0)
                      .build()),
                 std::invalid_argument);
}

TEST(AttentionApi, RaggedDynamicNtkRejectsCapacityBeyondFp32ExactIntegerRange) {
    constexpr uint64_t maxExactFp32Integer = uint64_t{1} << 24;

    Api::Network network("attention_api_ragged_dynamic_ntk_fp32_capacity_guard");
    Api::RaggedTensor tokens = Api::RaggedNetworkInput::Builder()
                                   .network(network)
                                   .name("tokens")
                                   .valuesDataType(DataType::BF16)
                                   .trailingDimensions({8})
                                   .maxValuesPerRow(maxExactFp32Integer + 1).build();

    Impl::RotaryPositionEmbeddingOptions rope;
    rope.rotary_dim = 8;
    rope.scaling_kind = Impl::RotaryScalingKind::DynamicNTK;
    rope.scaling_factor = 2.0;
    rope.original_max_position_embeddings = 4096;
    rope.output_dtype = DataType::BF16;
    rope.compute_dtype = DataType::FP32;

    EXPECT_THROW((Api::Attention::Builder()
                      .network(network)
                      .queryInput(tokens).keyInput(tokens).valueInput(tokens)
                      .numHeads(1)
                      .headDim(8)
                      .ropeOptions(rope)
                      .build()),
                 std::invalid_argument);
}

TEST(AttentionApi, LongRopeRejectsOriginalMaxBeyondFp32ExactIntegerRangeAndDeserializeRevalidates) {
    constexpr uint64_t maxExactFp32Integer = uint64_t{1} << 24;

    Api::Network network("attention_api_long_rope_fp32_original_max_guard");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("tokens").dimensions({8, 8}).dataType(DataType::BF16).build();

    Impl::RotaryPositionEmbeddingOptions rope;
    rope.rotary_dim = 8;
    rope.scaling_kind = Impl::RotaryScalingKind::LongRope;
    rope.scaling_factor = 2.0;
    rope.original_max_position_embeddings = maxExactFp32Integer;
    rope.long_rope_short_factors = {1.0, 1.0, 1.0, 1.0};
    rope.long_rope_long_factors = {2.0, 2.0, 2.0, 2.0};
    rope.output_dtype = DataType::BF16;
    rope.compute_dtype = DataType::FP32;

    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                                   .numHeads(1)
                                   .headDim(8)
                                   .ropeOptions(rope)
                                   .build();

    Impl::RotaryPositionEmbeddingOptions invalidRope = rope;
    invalidRope.original_max_position_embeddings = maxExactFp32Integer + 1;
    Api::Network invalidNetwork("attention_api_long_rope_fp32_original_max_reject");
    Api::NetworkInput invalidInput = Api::NetworkInput::Builder()
                                         .network(invalidNetwork)
                                         .name("tokens")
                                         .dimensions({8, 8})
                                         .dataType(DataType::BF16)
                                         .build();
    EXPECT_THROW((Api::Attention::Builder()
                      .network(invalidNetwork)
                      .queryInput(invalidInput.getFeatureOutput().value()).keyInput(invalidInput.getFeatureOutput().value()).valueInput(invalidInput.getFeatureOutput().value())
                      .numHeads(1)
                      .headDim(8)
                      .ropeOptions(invalidRope)
                      .build()),
                 std::invalid_argument);

    nlohmann::json invalidArchive = attention.architectureJson();
    invalidArchive["rope_options"]["original_max_position_embeddings"] = maxExactFp32Integer + 1;
    std::shared_ptr<thor_file::TarReader> archiveReader;
    EXPECT_THROW(Api::Attention::deserialize(archiveReader, invalidArchive, &network), std::runtime_error);
}

TEST(AttentionApi, BuildsComposedGqaAttentionWithExplicitDimsBiasAndRope) {
    Api::Network network("attention_api_builds_composed_gqa_attention_with_explicit_dims_bias_and_rope");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("tokens").dimensions({8, 96}).dataType(DataType::BF16).build();

    Impl::RotaryPositionEmbeddingOptions rope;
    rope.rotary_dim = 16;
    rope.sequence_axis = 1;
    rope.head_dim_axis = 3;
    rope.output_dtype = DataType::BF16;
    rope.compute_dtype = DataType::FP32;

    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                                   .numHeads(6)
                                   .numKeyValueHeads(2)
                                   .headDim(16)
                                   .valueDim(12)
                                   .outputFeatures(80)
                                   .hasBias(true)
                                   .ropeOptions(rope)
                                   .ropeInPlace(true)
                                   .attentionScale(0.25)
                                   .sdpaDropout(0.125f, 123456789LL, 987654321LL)
                                   .outputDataType(DataType::BF16)
                                   .build();

    EXPECT_EQ(attention.getOutput("feature_output").getDimensions(), (std::vector<uint64_t>{8, 80}));
    EXPECT_EQ(attention.getNumHeads(), 6U);
    EXPECT_EQ(attention.getNumKeyValueHeads(), 2U);
    EXPECT_EQ(attention.getHeadDim(), 16U);
    EXPECT_EQ(attention.getValueDim(), 12U);
    EXPECT_EQ(attention.getOutputFeatures(), 80U);
    EXPECT_TRUE(attention.getHasBias());
    EXPECT_TRUE(attention.getUseRope());
    EXPECT_TRUE(attention.getRopeInPlace());
    ASSERT_TRUE(attention.getAttentionScale().has_value());
    EXPECT_DOUBLE_EQ(attention.getAttentionScale().value(), 0.25);
    EXPECT_FLOAT_EQ(attention.getSdpaDropoutProbability(), 0.125f);
    EXPECT_EQ(attention.getSdpaDropoutSeed(), 123456789LL);
    EXPECT_EQ(attention.getSdpaDropoutOffset(), 987654321LL);
}

TEST(AttentionApi, RopePositionOffsetsSupportSharedConvenienceAndIndependentQueryKeyOrigins) {
    Api::Network network("attention_api_independent_rope_position_offsets");
    Api::NetworkInput query =
        Api::NetworkInput::Builder().network(network).name("query").dimensions({3, 32}).dataType(DataType::BF16).build();
    Api::NetworkInput context =
        Api::NetworkInput::Builder().network(network).name("context").dimensions({5, 32}).dataType(DataType::BF16).build();

    Impl::RotaryPositionEmbeddingOptions rope;
    rope.rotary_dim = 8;
    rope.position_offset = 7;
    rope.output_dtype = DataType::BF16;
    rope.compute_dtype = DataType::FP32;

    Api::Attention legacyShared = Api::Attention::Builder()
                                      .network(network)
                                      .queryInput(query.getFeatureOutput().value())
                                      .keyInput(context.getFeatureOutput().value()).valueInput(context.getFeatureOutput().value())
                                      .numHeads(4)
                                      .headDim(8)
                                      .ropeOptions(rope)
                                      .build();
    EXPECT_EQ(legacyShared.getQueryRopePositionOffset(), 7);
    EXPECT_EQ(legacyShared.getKeyRopePositionOffset(), 7);

    Api::Attention explicitShared = Api::Attention::Builder()
                                        .network(network)
                                        .queryInput(query.getFeatureOutput().value())
                                        .keyInput(context.getFeatureOutput().value()).valueInput(context.getFeatureOutput().value())
                                        .numHeads(4)
                                        .headDim(8)
                                        .ropeOptions(rope)
                                        .ropePositionOffset(11)
                                        .build();
    EXPECT_EQ(explicitShared.getQueryRopePositionOffset(), 11);
    EXPECT_EQ(explicitShared.getKeyRopePositionOffset(), 11);
    EXPECT_EQ(explicitShared.architectureJson().at("rope_options").at("position_offset").get<int64_t>(), 11);

    Api::Attention independent = Api::Attention::Builder()
                                     .network(network)
                                     .queryInput(query.getFeatureOutput().value())
                                     .keyInput(context.getFeatureOutput().value()).valueInput(context.getFeatureOutput().value())
                                     .numHeads(4)
                                     .headDim(8)
                                     .ropeOptions(rope)
                                     .queryRopePositionOffset(100)
                                     .keyRopePositionOffset(0)
                                     .build();
    EXPECT_EQ(independent.getQueryRopePositionOffset(), 100);
    EXPECT_EQ(independent.getKeyRopePositionOffset(), 0);
    const nlohmann::json arch = independent.architectureJson();
    EXPECT_EQ(arch.at("rope_query_position_offset").get<int64_t>(), 100);
    EXPECT_EQ(arch.at("rope_key_position_offset").get<int64_t>(), 0);

    const uint32_t beforeRestoreCount = network.getNumTrainableLayers();
    shared_ptr<thor_file::TarReader> archiveReader;
    Api::Attention::deserialize(archiveReader, arch, &network);
    auto restored = dynamic_pointer_cast<Api::Attention>(network.getTrainableLayer(beforeRestoreCount));
    ASSERT_NE(restored, nullptr);
    EXPECT_EQ(restored->getQueryRopePositionOffset(), 100);
    EXPECT_EQ(restored->getKeyRopePositionOffset(), 0);
}


TEST(AttentionApi, ArchitectureJsonAndDeserializePreserveReleaseCriticalOptions) {
    Api::Network network("attention_api_architecture_json_and_deserialize_preserve_release_critical_options");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("tokens").dimensions({12, 96}).dataType(DataType::BF16).build();

    Impl::RotaryPositionEmbeddingOptions rope;
    rope.rotary_dim = 16;
    rope.base = 2048.0;
    rope.position_offset = 7;
    rope.interleaved = true;
    rope.scaling_kind = Impl::RotaryScalingKind::LongRope;
    rope.scaling_factor = 4.0;
    rope.original_max_position_embeddings = 8;
    rope.attention_factor = 1.125;
    rope.long_rope_short_factors = {1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7};
    rope.long_rope_long_factors = {2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7};
    rope.output_dtype = DataType::BF16;
    rope.compute_dtype = DataType::FP32;

    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                                   .numHeads(6)
                                   .numKeyValueHeads(2)
                                   .headDim(16)
                                   .valueDim(12)
                                   .outputFeatures(80)
                                   .hasBias(true)
                                   .ropeOptions(rope)
                                   .maskKind(Impl::AttentionMaskKind::SlidingWindowTopLeft)
                                   .diagonalLeftBound(3)
                                   .useAlibiMask(true)
                                   .attentionScale(0.25)
                                   .sdpaDropout(0.2f, 424242LL, 31337LL)
                                   .weightsDataType(DataType::BF16)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(DataType::BF16)
                                   .build();

    const nlohmann::json arch = attention.architectureJson();
    EXPECT_EQ(arch.at("layer_type").get<string>(), "attention");
    EXPECT_NE(arch.at("layer_type").get<string>(), "custom_layer");
    EXPECT_EQ(arch.at("num_heads").get<uint32_t>(), 6U);
    EXPECT_EQ(arch.at("num_key_value_heads").get<uint32_t>(), 2U);
    EXPECT_EQ(arch.at("head_dim").get<uint32_t>(), 16U);
    EXPECT_EQ(arch.at("value_dim").get<uint32_t>(), 12U);
    EXPECT_EQ(arch.at("output_features").get<uint32_t>(), 80U);
    EXPECT_TRUE(arch.at("has_bias").get<bool>());
    EXPECT_TRUE(arch.at("use_rope").get<bool>());
    EXPECT_FALSE(arch.at("rope_in_place").get<bool>());
    EXPECT_EQ(arch.at("rope_query_position_offset").get<int64_t>(), 7);
    EXPECT_EQ(arch.at("rope_key_position_offset").get<int64_t>(), 7);
    EXPECT_EQ(arch.at("mask_kind").get<string>(), "sliding_window_top_left");
    EXPECT_EQ(arch.at("diagonal_left_bound").get<int64_t>(), 3);
    EXPECT_TRUE(arch.at("use_alibi_mask").get<bool>());
    EXPECT_DOUBLE_EQ(arch.at("attention_scale").get<double>(), 0.25);
    EXPECT_FLOAT_EQ(arch.at("sdpa_dropout_probability").get<float>(), 0.2f);
    EXPECT_FALSE(arch.contains("dropout_probability") || arch.contains("dropout_seed") || arch.contains("dropout_offset"));
    EXPECT_EQ(arch.at("sdpa_dropout_seed").get<int64_t>(), 424242LL);
    EXPECT_EQ(arch.at("sdpa_dropout_offset").get<int64_t>(), 31337LL);
    EXPECT_EQ(arch.at("parameters").size(), 8U);

    const nlohmann::json ropeJson = arch.at("rope_options");
    EXPECT_EQ(ropeJson.at("rotary_dim").get<uint64_t>(), 16U);
    EXPECT_DOUBLE_EQ(ropeJson.at("base").get<double>(), 2048.0);
    EXPECT_EQ(ropeJson.at("position_offset").get<int64_t>(), 7);
    EXPECT_TRUE(ropeJson.at("interleaved").get<bool>());
    EXPECT_EQ(ropeJson.at("scaling_kind").get<string>(), "longrope");
    EXPECT_DOUBLE_EQ(ropeJson.at("scaling_factor").get<double>(), 4.0);
    EXPECT_EQ(ropeJson.at("original_max_position_embeddings").get<uint64_t>(), 8U);
    EXPECT_DOUBLE_EQ(ropeJson.at("attention_factor").get<double>(), 1.125);
    EXPECT_EQ(ropeJson.at("long_rope_short_factors").get<vector<double>>(), rope.long_rope_short_factors);
    EXPECT_EQ(ropeJson.at("long_rope_long_factors").get<vector<double>>(), rope.long_rope_long_factors);

    const nlohmann::json networkArch = network.architectureJson();
    ASSERT_EQ(networkArch.at("layers").size(), 2U);
    EXPECT_EQ(networkArch.at("layers").at(1).at("layer_type").get<string>(), "attention");

    const uint32_t previousTrainableLayerCount = network.getNumTrainableLayers();
    shared_ptr<thor_file::TarReader> archiveReader;
    Api::Attention::deserialize(archiveReader, arch, &network);
    ASSERT_EQ(network.getNumTrainableLayers(), previousTrainableLayerCount + 1);
    auto restored = dynamic_pointer_cast<Api::Attention>(network.getTrainableLayer(previousTrainableLayerCount));
    ASSERT_NE(restored, nullptr);

    EXPECT_EQ(restored->getNumHeads(), attention.getNumHeads());
    EXPECT_EQ(restored->getNumKeyValueHeads(), attention.getNumKeyValueHeads());
    EXPECT_EQ(restored->getHeadDim(), attention.getHeadDim());
    EXPECT_EQ(restored->getValueDim(), attention.getValueDim());
    EXPECT_EQ(restored->getOutputFeatures(), attention.getOutputFeatures());
    EXPECT_EQ(restored->getHasBias(), attention.getHasBias());
    EXPECT_EQ(restored->getUseRope(), attention.getUseRope());
    EXPECT_EQ(restored->getQueryRopePositionOffset(), 7);
    EXPECT_EQ(restored->getKeyRopePositionOffset(), 7);
    EXPECT_EQ(restored->getMaskKind(), attention.getMaskKind());
    EXPECT_EQ(restored->getDiagonalLeftBound(), attention.getDiagonalLeftBound());
    EXPECT_EQ(restored->getDiagonalRightBound(), attention.getDiagonalRightBound());
    EXPECT_EQ(restored->getUseAlibiMask(), attention.getUseAlibiMask());
    ASSERT_TRUE(restored->getAttentionScale().has_value());
    EXPECT_DOUBLE_EQ(restored->getAttentionScale().value(), 0.25);
    EXPECT_FLOAT_EQ(restored->getSdpaDropoutProbability(), attention.getSdpaDropoutProbability());
    EXPECT_EQ(restored->getSdpaDropoutSeed(), attention.getSdpaDropoutSeed());
    EXPECT_EQ(restored->getSdpaDropoutOffset(), attention.getSdpaDropoutOffset());

    const Impl::RotaryPositionEmbeddingOptions& restoredRope = restored->getRopeOptions();
    EXPECT_EQ(restoredRope.rotary_dim, rope.rotary_dim);
    EXPECT_DOUBLE_EQ(restoredRope.base, rope.base);
    EXPECT_EQ(restoredRope.position_offset, rope.position_offset);
    EXPECT_EQ(restoredRope.interleaved, rope.interleaved);
    EXPECT_EQ(restoredRope.scaling_kind, rope.scaling_kind);
    EXPECT_DOUBLE_EQ(restoredRope.scaling_factor, rope.scaling_factor);
    EXPECT_EQ(restoredRope.original_max_position_embeddings, rope.original_max_position_embeddings);
    ASSERT_TRUE(restoredRope.attention_factor.has_value());
    EXPECT_DOUBLE_EQ(restoredRope.attention_factor.value(), rope.attention_factor.value());
    EXPECT_EQ(restoredRope.long_rope_short_factors, rope.long_rope_short_factors);
    EXPECT_EQ(restoredRope.long_rope_long_factors, rope.long_rope_long_factors);

    nlohmann::json legacyArch = arch;
    legacyArch.erase("rope_query_position_offset");
    legacyArch.erase("rope_key_position_offset");
    const uint32_t beforeLegacyRestoreCount = network.getNumTrainableLayers();
    Api::Attention::deserialize(archiveReader, legacyArch, &network);
    auto legacyRestored = dynamic_pointer_cast<Api::Attention>(network.getTrainableLayer(beforeLegacyRestoreCount));
    ASSERT_NE(legacyRestored, nullptr);
    EXPECT_EQ(legacyRestored->getQueryRopePositionOffset(), rope.position_offset);
    EXPECT_EQ(legacyRestored->getKeyRopePositionOffset(), rope.position_offset);
}

TEST(AttentionApi, RejectsProjectionStorageDtypeMismatchInsteadOfDeferringToExpressionCompilation) {
    Api::Network network("attention_api_rejects_projection_storage_dtype_mismatch");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("tokens").dimensions({8, 64}).dataType(DataType::BF16).build();

    EXPECT_THROW(Api::Attention::Builder()
                     .network(network)
                     .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                     .numHeads(4)
                     .weightsDataType(DataType::FP16)
                     .outputDataType(DataType::BF16)
                     .build(),
                 std::invalid_argument);

    EXPECT_THROW(Api::Attention::Builder()
                     .network(network)
                     .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                     .numHeads(4)
                     .weightsDataType(DataType::BF16)
                     .outputDataType(DataType::FP16)
                     .build(),
                 std::invalid_argument);
}

TEST(AttentionApi, RejectsInvalidHeadConfiguration) {
    Api::Network network("attention_api_rejects_invalid_head_configuration");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("tokens").dimensions({8, 64}).dataType(DataType::FP16).build();

    EXPECT_THROW(Api::Attention::Builder()
                     .network(network)
                     .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                     .numHeads(6)
                     .numKeyValueHeads(4)
                     .headDim(16)
                     .build(),
                 std::invalid_argument);
}

TEST(AttentionApi, RejectsInvalidDropoutProbability) {
    Api::Network network("attention_api_rejects_invalid_dropout_probability");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("tokens").dimensions({8, 64}).dataType(DataType::FP16).build();

    EXPECT_THROW(Api::Attention::Builder()
                     .network(network)
                     .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                     .numHeads(4)
                     .sdpaDropoutProbability(-0.01f)
                     .build(),
                 std::invalid_argument);

    EXPECT_THROW(Api::Attention::Builder()
                     .network(network)
                     .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                     .numHeads(4)
                     .sdpaDropoutProbability(1.0f)
                     .build(),
                 std::invalid_argument);
}

TEST(AttentionApi, RejectsRank3FeatureInputForComposedAttention) {
    Api::Network network("attention_api_rejects_rank3_feature_input_for_composed_attention");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("tokens").dimensions({2, 8, 64}).dataType(DataType::FP16).build();

    EXPECT_THROW(Api::Attention::Builder().network(network).queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value()).numHeads(4).build(),
                 std::invalid_argument);
}

TEST(AttentionApi, RejectsBottomRightMaskWithAlibi) {
    Api::Network network("attention_api_rejects_bottom_right_mask_with_alibi");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("tokens").dimensions({8, 64}).dataType(DataType::FP16).build();

    EXPECT_THROW(Api::Attention::Builder()
                     .network(network)
                     .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                     .numHeads(4)
                     .maskKind(Impl::AttentionMaskKind::SlidingWindowBottomRight)
                     .diagonalLeftBound(4)
                     .useAlibiMask()
                     .build(),
                 std::invalid_argument);
}

TEST(AttentionApi, RejectsBottomRightMaskWithDropout) {
    Api::Network network("attention_api_rejects_bottom_right_mask_with_dropout");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("tokens").dimensions({8, 64}).dataType(DataType::FP16).build();

    EXPECT_THROW(Api::Attention::Builder()
                     .network(network)
                     .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                     .numHeads(4)
                     .maskKind(Impl::AttentionMaskKind::SlidingWindowBottomRight)
                     .diagonalLeftBound(4)
                     .sdpaDropout(0.1f, 7, 11)
                     .build(),
                 std::invalid_argument);
}


TEST(AttentionApi, BuildsComposedAttentionWithCanonicalRaggedTensorInput) {
    Api::Network network("attention_api_builds_composed_attention_with_canonical_ragged_tensor_input");
    Api::RaggedTensor input = Api::RaggedNetworkInput::Builder()
                                  .network(network)
                                  .name("tokens")
                                  .valuesDataType(DataType::FP16)
                                  .offsetsDataType(DataType::UINT32)
                                  .trailingDimensions({64})
                                  .maxValuesPerRow(4).build();

    Api::Attention attention = Api::Attention::Builder().network(network).queryInput(input).keyInput(input).valueInput(input).numHeads(4).headDim(16).build();

    EXPECT_EQ(attention.getInputNames(),
              (std::vector<std::string>{"query_input", "key_input", "value_input", "query_row_partition", "key_value_row_partition"}));
    EXPECT_FALSE(attention.getUseSequenceLengths());
    EXPECT_TRUE(attention.getUseRagged());
    ASSERT_TRUE(attention.getRaggedQueryInput().has_value());
    ASSERT_TRUE(attention.getRaggedFeatureOutput().has_value());
    EXPECT_EQ(attention.getRaggedQueryInput()->getOffsets(), input.getOffsets());
    EXPECT_EQ(attention.getRaggedFeatureOutput()->getOffsets(), input.getOffsets());
    EXPECT_EQ(attention.getRaggedFeatureOutput()->getValuesDimensions(), (std::vector<uint64_t>{4, 64}));
    EXPECT_EQ(attention.getRaggedFeatureOutput()->getMaxValuesPerRow(), input.getMaxValuesPerRow());
    EXPECT_EQ(attention.getRaggedFeatureOutput()->getOffsetsDimensions(), (std::vector<uint64_t>{1}));
}

TEST(AttentionApi, ArchitectureJsonAndDeserializePreserveCanonicalRaggedTensorInput) {
    Api::Network network("attention_api_architecture_json_and_deserialize_preserve_canonical_ragged_tensor_input");
    Api::RaggedTensor input = Api::RaggedNetworkInput::Builder()
                                  .network(network)
                                  .name("tokens")
                                  .valuesDataType(DataType::FP16)
                                  .offsetsDataType(DataType::UINT64)
                                  .trailingDimensions({64})
                                  
                                  .maxValuesPerRow(8)
                                  
                                  .build();

    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(input).keyInput(input).valueInput(input)
                                   .numHeads(4)
                                   .headDim(16)
                                   .attentionScale(0.25)
                                   .build();

    const nlohmann::json arch = attention.architectureJson();
    EXPECT_FALSE(arch.at("use_sequence_lengths").get<bool>());
    EXPECT_TRUE(arch.at("use_ragged").get<bool>());
    EXPECT_FALSE(arch.contains("use_ragged_offsets"));
    EXPECT_FALSE(arch.contains("query_ragged_offsets_input"));
    EXPECT_FALSE(arch.contains("key_value_ragged_offsets_input"));
    ASSERT_TRUE(arch.contains("ragged_query_input"));
    ASSERT_TRUE(arch.contains("ragged_feature_output"));
    EXPECT_EQ(arch.at("ragged_query_input").at("offsets").at("data_type").get<DataType>(), DataType::UINT64);
    EXPECT_FALSE(arch.at("ragged_query_input").contains("max_total_values"));
    EXPECT_EQ(arch.at("ragged_query_input").at("max_values_per_row").get<uint64_t>(), 8u);
    EXPECT_EQ(arch.at("ragged_feature_output").at("max_values_per_row").get<uint64_t>(), 8u);

    const uint32_t previousTrainableLayerCount = network.getNumTrainableLayers();
    shared_ptr<thor_file::TarReader> archiveReader;
    Api::Attention::deserialize(archiveReader, arch, &network);
    ASSERT_EQ(network.getNumTrainableLayers(), previousTrainableLayerCount + 1);
    auto restored = dynamic_pointer_cast<Api::Attention>(network.getTrainableLayer(previousTrainableLayerCount));
    ASSERT_NE(restored, nullptr);
    EXPECT_FALSE(restored->getUseSequenceLengths());
    EXPECT_TRUE(restored->getUseRagged());
    ASSERT_TRUE(restored->getRaggedQueryInput().has_value());
    ASSERT_TRUE(restored->getRaggedFeatureOutput().has_value());
    EXPECT_EQ(restored->getRaggedQueryInput()->getOffsetsDataType(), DataType::UINT64);
    EXPECT_TRUE(restored->getRaggedQueryInput()->hasMaxValuesPerRow());
    EXPECT_EQ(restored->getRaggedQueryInput()->getMaxValuesPerRow(), 8u);
    EXPECT_EQ(restored->getRaggedQueryInput()->getValuesDimensions().front(), 8u);
    EXPECT_TRUE(restored->getRaggedFeatureOutput()->hasMaxValuesPerRow());
    EXPECT_EQ(restored->getRaggedFeatureOutput()->getMaxValuesPerRow(), 8u);
    EXPECT_EQ(restored->getRaggedFeatureOutput()->getOffsets(), restored->getRaggedQueryInput()->getOffsets());
    EXPECT_EQ(restored->getInputNames(),
              (std::vector<std::string>{"query_input", "key_input", "value_input", "query_row_partition", "key_value_row_partition"}));
}

TEST(AttentionApi, DeserializeRejectsRemovedRawRaggedMetadataFields) {
    Api::Network network("attention_api_deserialize_rejects_removed_raw_ragged_metadata_fields");
    Api::RaggedTensor input = Api::RaggedNetworkInput::Builder()
                                  .network(network)
                                  .name("tokens")
                                  .valuesDataType(DataType::FP16)
                                  .offsetsDataType(DataType::UINT32)
                                  .trailingDimensions({64})
                                  .maxValuesPerRow(4).build();
    Api::Attention attention = Api::Attention::Builder().network(network).queryInput(input).keyInput(input).valueInput(input).numHeads(4).headDim(16).build();
    const nlohmann::json arch = attention.architectureJson();
    shared_ptr<thor_file::TarReader> archiveReader;

    for (const char* removedField : {"ragged_offsets_input",
                                     "use_separate_ragged_offsets",
                                     "use_ragged_offsets",
                                     "query_ragged_offsets_input",
                                     "key_value_ragged_offsets_input"}) {
        nlohmann::json invalid = arch;
        invalid[removedField] = true;
        EXPECT_THROW(Api::Attention::deserialize(archiveReader, invalid, &network), std::runtime_error) << removedField;
    }
}

TEST(AttentionApi, BuildsRaggedCrossAttentionWithIndependentPartitionsWithoutRope) {
    Api::Network network("attention_api_builds_ragged_cross_attention_with_independent_partitions_without_rope");
    Api::RaggedTensor decoder = Api::RaggedNetworkInput::Builder()
                                    .network(network)
                                    .name("decoder")
                                    .valuesDataType(DataType::FP16)
                                    .offsetsDataType(DataType::UINT32)
                                    .trailingDimensions({32})
                                    .maxValuesPerRow(3).build();
    Api::RaggedTensor encoder = Api::RaggedNetworkInput::Builder()
                                    .network(network)
                                    .name("encoder")
                                    .valuesDataType(DataType::FP16)
                                    .offsetsDataType(DataType::UINT64)
                                    .trailingDimensions({48})
                                    .maxValuesPerRow(4).build();

    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(decoder)
                                   .keyInput(encoder).valueInput(encoder)
                                   .numHeads(4)
                                   .numKeyValueHeads(2)
                                   .headDim(8)
                                   .valueDim(12)
                                   .outputFeatures(40)
                                   .sdpaDropout(0.125f, 17, 23)
                                   .build();

    EXPECT_EQ(attention.getRaggedKeyInput().value(), encoder);
    EXPECT_EQ(attention.getRaggedValueInput().value(), encoder);
    EXPECT_TRUE(attention.getUseRagged());
    ASSERT_TRUE(attention.getRaggedKeyInput().has_value());
    ASSERT_TRUE(attention.getRaggedFeatureOutput().has_value());
    EXPECT_EQ(attention.getRaggedQueryInput()->getOffsetsDataType(), DataType::UINT32);
    EXPECT_EQ(attention.getRaggedKeyInput()->getOffsetsDataType(), DataType::UINT64);
    EXPECT_EQ(attention.getRaggedFeatureOutput()->getValuesDimensions(), (std::vector<uint64_t>{3, 40}));
    EXPECT_EQ(attention.getRaggedFeatureOutput()->getOffsets(), decoder.getOffsets());
    EXPECT_EQ(attention.getInputNames(),
              (std::vector<std::string>{"query_input", "key_input", "value_input", "query_row_partition", "key_value_row_partition"}));
}


TEST(AttentionApi, DenseQueryRaggedKvInfersMixedModeAndRoundTripsArchitecture) {
    Api::Network network("attention_api_dense_query_ragged_kv_round_trip");
    Api::NetworkInput query = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("query")
                                  .dimensions({5, 32})
                                  .dataType(DataType::FP16)
                                  .build();
    Api::RaggedTensor context = Api::RaggedNetworkInput::Builder()
                                    .network(network)
                                    .name("context")
                                    .valuesDataType(DataType::FP16)
                                    .offsetsDataType(DataType::UINT64)
                                    .trailingDimensions({32})
                                    .maxValuesPerRow(4).build();
    Api::NetworkInput keyOrigins =
        Api::NetworkInput::Builder().network(network).name("key_origins").dimensions({1}).dataType(DataType::INT32).build();

    Impl::RotaryPositionEmbeddingOptions rope;
    rope.rotary_dim = 8;
    rope.base = 10000.0;

    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(query.getFeatureOutput().value())
                                   .keyInput(context).valueInput(context)
                                   .numHeads(4)
                                   .headDim(8)
                                   .ropeOptions(rope)
                                   .queryRopePositionOffset(371)
                                   .keyRopePositionOffsetsInput(keyOrigins.getFeatureOutput().value())
                                   .build();

    EXPECT_TRUE(attention.getUseRagged());
    EXPECT_FALSE(attention.getQueryRagged());
    EXPECT_TRUE(attention.getKeyValueRagged());
    EXPECT_FALSE(attention.getRaggedQueryInput().has_value());
    ASSERT_TRUE(attention.getRaggedKeyInput().has_value());
    EXPECT_FALSE(attention.getRaggedFeatureOutput().has_value());
    ASSERT_TRUE(attention.getFeatureOutput().has_value());
    EXPECT_EQ(attention.getFeatureOutput()->getDimensions(), (std::vector<uint64_t>{5, 32}));
    EXPECT_EQ(attention.getInputNames(),
              (std::vector<std::string>{"query_input", "key_input", "value_input", "key_value_row_partition", "key_rope_position_offsets"}));

    const nlohmann::json arch = attention.architectureJson();
    EXPECT_TRUE(arch.at("use_ragged").get<bool>());
    EXPECT_FALSE(arch.at("query_ragged").get<bool>());
    EXPECT_TRUE(arch.at("key_value_ragged").get<bool>());
    EXPECT_FALSE(arch.contains("ragged_query_input"));
    EXPECT_FALSE(arch.contains("ragged_feature_output"));
    EXPECT_TRUE(arch.contains("ragged_key_input"));
    EXPECT_EQ(arch.at("rope_query_position_offset").get<int64_t>(), 371);

    const uint32_t beforeRestoreCount = network.getNumTrainableLayers();
    std::shared_ptr<thor_file::TarReader> archiveReader;
    Api::Attention::deserialize(archiveReader, arch, &network);
    auto restored = std::dynamic_pointer_cast<Api::Attention>(network.getTrainableLayer(beforeRestoreCount));
    ASSERT_NE(restored, nullptr);
    EXPECT_FALSE(restored->getQueryRagged());
    EXPECT_TRUE(restored->getKeyValueRagged());
    EXPECT_FALSE(restored->getRaggedFeatureOutput().has_value());
    ASSERT_TRUE(restored->getRaggedKeyInput().has_value());
    EXPECT_EQ(restored->getRaggedKeyInput()->getOffsetsDataType(), DataType::UINT64);
    EXPECT_EQ(restored->getQueryRopePositionOffset(), 371);
}

TEST(AttentionApi, RaggedQueryDenseKvInfersMixedModeAndRoundTripsArchitecture) {
    Api::Network network("attention_api_ragged_query_dense_kv_round_trip");
    Api::RaggedTensor query = Api::RaggedNetworkInput::Builder()
                                  .network(network)
                                  .name("query")
                                  .valuesDataType(DataType::FP16)
                                  .offsetsDataType(DataType::UINT32)
                                  .trailingDimensions({32})
                                  .maxValuesPerRow(3).build();
    Api::NetworkInput context = Api::NetworkInput::Builder()
                                    .network(network)
                                    .name("context")
                                    .dimensions({7, 32})
                                    .dataType(DataType::FP16)
                                    .build();
    Api::NetworkInput queryOrigins =
        Api::NetworkInput::Builder().network(network).name("query_origins").dimensions({1}).dataType(DataType::INT32).build();

    Impl::RotaryPositionEmbeddingOptions rope;
    rope.rotary_dim = 8;
    rope.base = 10000.0;

    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(query)
                                   .keyInput(context.getFeatureOutput().value()).valueInput(context.getFeatureOutput().value())
                                   .numHeads(4)
                                   .headDim(8)
                                   .ropeOptions(rope)
                                   .queryRopePositionOffsetsInput(queryOrigins.getFeatureOutput().value())
                                   .keyRopePositionOffset(40)
                                   .build();

    EXPECT_TRUE(attention.getUseRagged());
    EXPECT_TRUE(attention.getQueryRagged());
    EXPECT_FALSE(attention.getKeyValueRagged());
    ASSERT_TRUE(attention.getRaggedQueryInput().has_value());
    EXPECT_FALSE(attention.getRaggedKeyInput().has_value());
    ASSERT_TRUE(attention.getRaggedFeatureOutput().has_value());
    EXPECT_EQ(attention.getRaggedFeatureOutput()->getOffsets(), query.getOffsets());
    EXPECT_EQ(attention.getInputNames(),
              (std::vector<std::string>{"query_input", "key_input", "value_input", "query_row_partition", "query_rope_position_offsets"}));

    const nlohmann::json arch = attention.architectureJson();
    EXPECT_TRUE(arch.at("query_ragged").get<bool>());
    EXPECT_FALSE(arch.at("key_value_ragged").get<bool>());
    EXPECT_TRUE(arch.contains("ragged_query_input"));
    EXPECT_TRUE(arch.contains("ragged_feature_output"));
    EXPECT_FALSE(arch.contains("ragged_key_input"));

    const uint32_t beforeRestoreCount = network.getNumTrainableLayers();
    std::shared_ptr<thor_file::TarReader> archiveReader;
    Api::Attention::deserialize(archiveReader, arch, &network);
    auto restored = std::dynamic_pointer_cast<Api::Attention>(network.getTrainableLayer(beforeRestoreCount));
    ASSERT_NE(restored, nullptr);
    EXPECT_TRUE(restored->getQueryRagged());
    EXPECT_FALSE(restored->getKeyValueRagged());
    ASSERT_TRUE(restored->getRaggedFeatureOutput().has_value());
    EXPECT_EQ(restored->getRaggedFeatureOutput()->getOffsets(), restored->getRaggedQueryInput()->getOffsets());
    EXPECT_EQ(restored->getKeyRopePositionOffset(), 40);
}


TEST(AttentionApi, MixedCrossAttentionModesPlaceWithRopeForTraining) {
    auto placeDenseQueryRaggedKv = []() {
        Api::Network network("attention_api_dense_query_ragged_kv_places_training");
        shared_ptr<Api::Sgd> sgd = Api::Sgd::Builder().initialLearningRate(0.01f).decay(0.0f).momentum(0.0f).build();
        Api::NetworkInput query = Api::NetworkInput::Builder()
                                      .network(network)
                                      .name("query")
                                      .dimensions({4, 16})
                                      .dataType(DataType::FP16)
                                      .build();
        Api::RaggedTensor context = Api::RaggedNetworkInput::Builder()
                                        .network(network)
                                        .name("context")
                                        .valuesDataType(DataType::FP16)
                                        .offsetsDataType(DataType::UINT64)
                                        .trailingDimensions({16})
                                        .maxValuesPerRow(4).build();
        Api::NetworkInput keyOrigins = Api::NetworkInput::Builder()
                                           .network(network)
                                           .name("key_origins")
                                           .dimensions({1})
                                           .dataType(DataType::INT32)
                                           .build();
        Impl::RotaryPositionEmbeddingOptions rope;
        rope.rotary_dim = 16;
        rope.compute_dtype = DataType::FP32;
        rope.output_dtype = DataType::FP16;
        Api::Attention attention = Api::Attention::Builder()
                                       .network(network)
                                       .queryInput(query.getFeatureOutput().value())
                                       .keyInput(context).valueInput(context)
                                       .numHeads(1)
                                       .headDim(16)
                                       .ropeOptions(rope)
                                       .queryRopePositionOffset(371)
                                       .keyRopePositionOffsetsInput(keyOrigins.getFeatureOutput().value())
                                       .optimizer(sgd)
                                       .build();
        Api::GradientRivet rivet =
            Api::GradientRivet::Builder().network(network).tensor(attention.getFeatureOutput().value()).build();
        (void)Api::NetworkOutput::Builder()
            .network(network)
            .name("output")
            .inputTensor(rivet.getFeatureOutput().value())
            .dataType(DataType::FP16)
            .build();
        std::vector<Event> initDoneEvents;
        std::shared_ptr<Api::PlacedNetwork> placed = network.place(2, initDoneEvents, /*inferenceOnly=*/false);
        synchronizeEvents(initDoneEvents);
        ASSERT_NE(placed, nullptr);
    };

    auto placeRaggedQueryDenseKv = []() {
        Api::Network network("attention_api_ragged_query_dense_kv_places_training");
        shared_ptr<Api::Sgd> sgd = Api::Sgd::Builder().initialLearningRate(0.01f).decay(0.0f).momentum(0.0f).build();
        Api::RaggedTensor query = Api::RaggedNetworkInput::Builder()
                                      .network(network)
                                      .name("query")
                                      .valuesDataType(DataType::FP16)
                                      .offsetsDataType(DataType::UINT32)
                                      .trailingDimensions({16})
                                      .maxValuesPerRow(3).build();
        Api::NetworkInput context = Api::NetworkInput::Builder()
                                        .network(network)
                                        .name("context")
                                        .dimensions({5, 16})
                                        .dataType(DataType::FP16)
                                        .build();
        Api::NetworkInput queryOrigins = Api::NetworkInput::Builder()
                                             .network(network)
                                             .name("query_origins")
                                             .dimensions({1})
                                             .dataType(DataType::INT32)
                                             .build();
        Impl::RotaryPositionEmbeddingOptions rope;
        rope.rotary_dim = 16;
        rope.compute_dtype = DataType::FP32;
        rope.output_dtype = DataType::FP16;
        Api::Attention attention = Api::Attention::Builder()
                                       .network(network)
                                       .queryInput(query)
                                       .keyInput(context.getFeatureOutput().value()).valueInput(context.getFeatureOutput().value())
                                       .numHeads(1)
                                       .headDim(16)
                                       .ropeOptions(rope)
                                       .queryRopePositionOffsetsInput(queryOrigins.getFeatureOutput().value())
                                       .keyRopePositionOffset(40)
                                       .optimizer(sgd)
                                       .build();
        Api::GradientRivet rivet =
            Api::GradientRivet::Builder().network(network).tensor(attention.getRaggedFeatureOutput()->getValues()).build();
        (void)Api::NetworkOutput::Builder()
            .network(network)
            .name("output")
            .inputTensor(rivet.getFeatureOutput().value())
            .dataType(DataType::FP16)
            .build();
        std::vector<Event> initDoneEvents;
        std::shared_ptr<Api::PlacedNetwork> placed = network.place(2, initDoneEvents, /*inferenceOnly=*/false);
        synchronizeEvents(initDoneEvents);
        ASSERT_NE(placed, nullptr);
    };

    placeDenseQueryRaggedKv();
    placeRaggedQueryDenseKv();
}


TEST(AttentionApi, DenseQueryRaggedKvRopeMatchesUniformRaggedQueryReference) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t features = 16;
    constexpr uint64_t queryLength = 2;
    constexpr uint64_t queryCapacity = batchSize * queryLength;
    constexpr uint64_t contextCapacity = batchSize * 4;
    constexpr int64_t historyBoundary = 371;

    Api::Network network("attention_api_dense_query_ragged_kv_rope_matches_uniform_ragged_query");
    Api::NetworkInput denseQuery = Api::NetworkInput::Builder()
                                       .network(network)
                                       .name("dense_query")
                                       .dimensions({queryLength, features})
                                       .dataType(DataType::FP16)
                                       .build();
    Api::RaggedTensor raggedQuery = Api::RaggedNetworkInput::Builder()
                                        .network(network)
                                        .name("ragged_query")
                                        .valuesDataType(DataType::FP16)
                                        .offsetsDataType(DataType::UINT32)
                                        .trailingDimensions({features})
                                        .maxValuesPerRow(queryLength).build();
    Api::RaggedTensor context = Api::RaggedNetworkInput::Builder()
                                    .network(network)
                                    .name("context")
                                    .valuesDataType(DataType::FP16)
                                    .offsetsDataType(DataType::UINT64)
                                    .trailingDimensions({features})
                                    .maxValuesPerRow(4).build();
    Api::NetworkInput raggedQueryOrigins = Api::NetworkInput::Builder()
                                               .network(network)
                                               .name("ragged_query_origins")
                                               .dimensions({1})
                                               .dataType(DataType::INT32)
                                               .build();
    Api::NetworkInput keyOrigins = Api::NetworkInput::Builder()
                                       .network(network)
                                       .name("key_origins")
                                       .dimensions({1})
                                       .dataType(DataType::INT32)
                                       .build();

    Impl::RotaryPositionEmbeddingOptions rope;
    rope.rotary_dim = features;
    rope.base = 10000.0;
    rope.compute_dtype = DataType::FP32;
    rope.output_dtype = DataType::FP16;

    Api::Attention mixed = Api::Attention::Builder()
                               .network(network)
                               .queryInput(denseQuery.getFeatureOutput().value())
                               .keyInput(context).valueInput(context)
                               .numHeads(1)
                               .headDim(features)
                               .valueDim(features)
                               .outputFeatures(features)
                               .hasBias(false)
                               .ropeOptions(rope)
                               .queryRopePositionOffset(historyBoundary)
                               .keyRopePositionOffsetsInput(keyOrigins.getFeatureOutput().value())
                               .weightsDataType(DataType::FP16)
                               .computeDataType(DataType::FP32)
                               .outputDataType(DataType::FP16)
                               .build();
    Api::Attention raggedReference = Api::Attention::Builder()
                                         .network(network)
                                         .queryInput(raggedQuery)
                                         .keyInput(context).valueInput(context)
                                         .numHeads(1)
                                         .headDim(features)
                                         .valueDim(features)
                                         .outputFeatures(features)
                                         .hasBias(false)
                                         .ropeOptions(rope)
                                         .queryRopePositionOffsetsInput(raggedQueryOrigins.getFeatureOutput().value())
                                         .keyRopePositionOffsetsInput(keyOrigins.getFeatureOutput().value())
                                         .weightsDataType(DataType::FP16)
                                         .computeDataType(DataType::FP32)
                                         .outputDataType(DataType::FP16)
                                         .build();

    Api::NetworkOutput mixedOutput = Api::NetworkOutput::Builder()
                                         .network(network)
                                         .name("mixed_output")
                                         .inputTensor(mixed.getFeatureOutput().value())
                                         .dataType(DataType::FP16)
                                         .build();
    Api::NetworkOutput raggedOutput = Api::NetworkOutput::Builder()
                                          .network(network)
                                          .name("ragged_output")
                                          .inputTensor(raggedReference.getRaggedFeatureOutput()->getValues())
                                          .dataType(DataType::FP16)
                                          .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<Api::PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    synchronizeEvents(initDoneEvents);
    ASSERT_NE(placed, nullptr);
    Impl::StampedNetwork& stamped = placed->getStampedNetwork(0);

    auto physicalMixed = std::dynamic_pointer_cast<Impl::CustomLayer>(stamped.getPhysicalLayerFromApiLayer(mixed.getId()));
    auto physicalReference =
        std::dynamic_pointer_cast<Impl::CustomLayer>(stamped.getPhysicalLayerFromApiLayer(raggedReference.getId()));
    auto physicalMixedOutput =
        std::dynamic_pointer_cast<Impl::NetworkOutput>(stamped.getPhysicalLayerFromApiLayer(mixedOutput.getId()));
    auto physicalRaggedOutput =
        std::dynamic_pointer_cast<Impl::NetworkOutput>(stamped.getPhysicalLayerFromApiLayer(raggedOutput.getId()));
    auto denseQueryInput = stamped.getNamedInput("dense_query");
    auto raggedQueryValuesInput = stamped.getNamedInput("ragged_query.values");
    auto raggedQueryOffsetsInput = stamped.getManagedPartitionOffsetsInputForTest(raggedQuery.getRowPartitionId());
    auto contextValuesInput = stamped.getNamedInput("context.values");
    auto contextOffsetsInput = stamped.getManagedPartitionOffsetsInputForTest(context.getRowPartitionId());
    auto raggedQueryOriginsInput = stamped.getNamedInput("ragged_query_origins");
    auto keyOriginsInput = stamped.getNamedInput("key_origins");
    ASSERT_NE(physicalMixed, nullptr);
    ASSERT_NE(physicalReference, nullptr);
    ASSERT_NE(physicalMixedOutput, nullptr);
    ASSERT_NE(physicalRaggedOutput, nullptr);
    ASSERT_NE(denseQueryInput, nullptr);
    ASSERT_NE(raggedQueryValuesInput, nullptr);
    ASSERT_NE(raggedQueryOffsetsInput, nullptr);
    ASSERT_NE(contextValuesInput, nullptr);
    ASSERT_NE(contextOffsetsInput, nullptr);
    ASSERT_NE(raggedQueryOriginsInput, nullptr);
    ASSERT_NE(keyOriginsInput, nullptr);

    Stream stream = physicalMixed->getStreams()[0];
    const std::vector<float> identity = scaledIdentity(features, 1.0f);
    for (const auto& layer : {physicalMixed, physicalReference}) {
        setParameterTensor(layer->getParameter("query_weights"), identity, stream);
        setParameterTensor(layer->getParameter("key_weights"), identity, stream);
        setParameterTensor(layer->getParameter("value_weights"), identity, stream);
        setParameterTensor(layer->getParameter("output_weights"), identity, stream);
    }
    stream.synchronize();

    std::vector<float> queryValues(batchSize * queryLength * features, 0.0f);
    for (uint32_t b = 0; b < batchSize; ++b) {
        for (uint64_t q = 0; q < queryLength; ++q) {
            const uint64_t row = static_cast<uint64_t>(b) * queryLength + q;
            queryValues[row * features + 0] = 1.0f + static_cast<float>(b);
            queryValues[row * features + 1] = 0.25f * static_cast<float>(q + 1);
            queryValues[row * features + 4] = -0.5f + 0.1f * static_cast<float>(row);
        }
    }
    std::vector<float> contextValues(contextCapacity * features, 0.0f);
    const std::vector<uint64_t> contextLengths{2, 3};
    uint64_t packedRow = 0;
    for (uint32_t b = 0; b < batchSize; ++b) {
        for (uint64_t t = 0; t < contextLengths[b]; ++t, ++packedRow) {
            std::fill(contextValues.begin() + packedRow * features,
                      contextValues.begin() + (packedRow + 1) * features,
                      0.0f);
            contextValues[packedRow * features + 0] = 0.5f + static_cast<float>(t);
            contextValues[packedRow * features + 1] = static_cast<float>(b + 1);
            contextValues[packedRow * features + 4] = 0.2f * static_cast<float>(packedRow + 1);
        }
    }
    ThorTest::poisonInactiveRows(
        contextValues, packedRow, features, ThorTest::RaggedInactivePoison::PositiveFinite);

    Impl::Tensor denseQueryHost(
        cpuPlacement, Impl::TensorDescriptor(DataType::FP16, {batchSize, queryLength, features}));
    Impl::Tensor raggedQueryValuesHost(
        cpuPlacement, Impl::TensorDescriptor(DataType::FP16, {queryCapacity, features}));
    Impl::Tensor raggedQueryOffsetsHost(
        cpuPlacement, Impl::TensorDescriptor(DataType::UINT32, {batchSize + 1}));
    Impl::Tensor contextValuesHost(
        cpuPlacement, Impl::TensorDescriptor(DataType::FP16, {contextCapacity, features}));
    Impl::Tensor contextOffsetsHost(
        cpuPlacement, Impl::TensorDescriptor(DataType::UINT64, {batchSize + 1}));
    Impl::Tensor raggedQueryOriginsHost(
        cpuPlacement, Impl::TensorDescriptor(DataType::INT32, {batchSize, 1}));
    Impl::Tensor keyOriginsHost(
        cpuPlacement, Impl::TensorDescriptor(DataType::INT32, {batchSize, 1}));
    writeCpuTensor(denseQueryHost, queryValues);
    writeCpuTensor(raggedQueryValuesHost, queryValues);
    writeCpuUint32Tensor(raggedQueryOffsetsHost, {0U, 2U, 4U});
    writeCpuTensor(contextValuesHost, contextValues);
    writeCpuUint64Tensor(contextOffsetsHost, {0ULL, 2ULL, 5ULL});
    writeCpuInt32Tensor(raggedQueryOriginsHost, {historyBoundary, historyBoundary});
    writeCpuInt32Tensor(keyOriginsHost,
                        {static_cast<int32_t>(historyBoundary - static_cast<int64_t>(contextLengths[0])),
                         static_cast<int32_t>(historyBoundary - static_cast<int64_t>(contextLengths[1]))});

    // This test drives physical NetworkInput layers directly rather than using
    // PlacedNetwork::infer(). Use the explicit ragged boundary to publish the
    // authoritative host partition together with its offsets execution mirror.
    denseQueryInput->forward(denseQueryHost, false, batchSize);
    raggedQueryValuesInput->forward(raggedQueryValuesHost, false, batchSize);
    forwardPhysicalRowPartitionOffsets(
        *raggedQueryOffsetsInput,
        raggedQueryOffsetsHost,
        batchSize,
        queryCapacity,
        queryCapacity);
    const uint64_t contextActiveRows = contextLengths[0] + contextLengths[1];
    contextValuesInput->forward(contextValuesHost, false, batchSize);
    forwardPhysicalRowPartitionOffsets(
        *contextOffsetsInput, contextOffsetsHost, batchSize, contextCapacity, contextActiveRows);
    raggedQueryOriginsInput->forward(raggedQueryOriginsHost, false, batchSize);
    keyOriginsInput->forward(keyOriginsHost, false, batchSize);
    physicalMixedOutput->getOutputReadyEvent().synchronize();
    physicalRaggedOutput->getOutputReadyEvent().synchronize();

    const std::vector<float> mixedValues = readCpuTensor(physicalMixedOutput->getFeatureOutput().value());
    const std::vector<float> referenceValues = readCpuTensor(physicalRaggedOutput->getFeatureOutput().value());
    ASSERT_EQ(mixedValues.size(), referenceValues.size());
    expectAllClose(mixedValues, referenceValues, 5.0e-2f, 5.0e-2f);
}


TEST(AttentionApi, DenseQueryRaggedKvMatchesRightAlignedPaddedMaskedReference) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t features = 16;
    constexpr uint64_t queryLength = 3;
    constexpr uint64_t historyExtent = 371;
    // Physical capacity is placement B times the logical per-row M,
    // independent of how many of those packed rows are active.
    constexpr uint64_t raggedHistoryCapacity = batchSize * historyExtent;
    const std::vector<uint64_t> historyLengths{371, 187};

    Api::Network network("attention_api_dense_query_ragged_kv_matches_right_aligned_padded_reference");
    Api::NetworkInput query = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("query")
                                  .dimensions({queryLength, features})
                                  .dataType(DataType::FP16)
                                  .build();
    Api::RaggedTensor raggedContext = Api::RaggedNetworkInput::Builder()
                                          .network(network)
                                          .name("ragged_context")
                                          .valuesDataType(DataType::FP16)
                                          .offsetsDataType(DataType::UINT64)
                                          .trailingDimensions({features})
                                          .maxValuesPerRow(historyExtent).build();
    Api::NetworkInput paddedContext = Api::NetworkInput::Builder()
                                          .network(network)
                                          .name("padded_context")
                                          .dimensions({historyExtent, features})
                                          .dataType(DataType::FP16)
                                          .build();
    Api::NetworkInput paddedMask = Api::NetworkInput::Builder()
                                       .network(network)
                                       .name("padded_mask")
                                       .dimensions({1, queryLength, historyExtent})
                                       .dataType(DataType::FP32)
                                       .build();
    Api::NetworkInput keyOrigins = Api::NetworkInput::Builder()
                                       .network(network)
                                       .name("key_origins")
                                       .dimensions({1})
                                       .dataType(DataType::INT32)
                                       .build();

    Impl::RotaryPositionEmbeddingOptions rope;
    rope.rotary_dim = features;
    rope.base = 10000.0;
    rope.compute_dtype = DataType::FP32;
    rope.output_dtype = DataType::FP16;

    Api::Attention nativeRagged = Api::Attention::Builder()
                                      .network(network)
                                      .queryInput(query.getFeatureOutput().value())
                                      .keyInput(raggedContext).valueInput(raggedContext)
                                      .numHeads(1)
                                      .headDim(features)
                                      .valueDim(features)
                                      .outputFeatures(features)
                                      .hasBias(false)
                                      .ropeOptions(rope)
                                      .queryRopePositionOffset(historyExtent)
                                      .keyRopePositionOffsetsInput(keyOrigins.getFeatureOutput().value())
                                      .sdpaDropoutProbability(0.0f)
                                      .weightsDataType(DataType::FP16)
                                      .computeDataType(DataType::FP32)
                                      .outputDataType(DataType::FP16)
                                      .build();
    Api::Attention paddedReference = Api::Attention::Builder()
                                         .network(network)
                                         .queryInput(query.getFeatureOutput().value())
                                         .keyInput(paddedContext.getFeatureOutput().value()).valueInput(paddedContext.getFeatureOutput().value())
                                         .scoreBiasInput(paddedMask.getFeatureOutput().value())
                                         .numHeads(1)
                                         .headDim(features)
                                         .valueDim(features)
                                         .outputFeatures(features)
                                         .hasBias(false)
                                         .ropeOptions(rope)
                                         .queryRopePositionOffset(historyExtent)
                                         .keyRopePositionOffset(0)
                                         .sdpaDropoutProbability(0.0f)
                                         .weightsDataType(DataType::FP16)
                                         .computeDataType(DataType::FP32)
                                         .outputDataType(DataType::FP16)
                                         .build();

    Api::NetworkOutput nativeOutput = Api::NetworkOutput::Builder()
                                          .network(network)
                                          .name("native_output")
                                          .inputTensor(nativeRagged.getFeatureOutput().value())
                                          .dataType(DataType::FP16)
                                          .build();
    Api::NetworkOutput referenceOutput = Api::NetworkOutput::Builder()
                                             .network(network)
                                             .name("reference_output")
                                             .inputTensor(paddedReference.getFeatureOutput().value())
                                             .dataType(DataType::FP16)
                                             .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<Api::PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    synchronizeEvents(initDoneEvents);
    ASSERT_NE(placed, nullptr);
    Impl::StampedNetwork& stamped = placed->getStampedNetwork(0);

    auto physicalNative =
        std::dynamic_pointer_cast<Impl::CustomLayer>(stamped.getPhysicalLayerFromApiLayer(nativeRagged.getId()));
    auto physicalReference =
        std::dynamic_pointer_cast<Impl::CustomLayer>(stamped.getPhysicalLayerFromApiLayer(paddedReference.getId()));
    auto physicalNativeOutput =
        std::dynamic_pointer_cast<Impl::NetworkOutput>(stamped.getPhysicalLayerFromApiLayer(nativeOutput.getId()));
    auto physicalReferenceOutput =
        std::dynamic_pointer_cast<Impl::NetworkOutput>(stamped.getPhysicalLayerFromApiLayer(referenceOutput.getId()));
    auto queryInput = stamped.getNamedInput("query");
    auto raggedContextValuesInput = stamped.getNamedInput("ragged_context.values");
    auto raggedContextOffsetsInput = stamped.getManagedPartitionOffsetsInputForTest(raggedContext.getRowPartitionId());
    auto paddedContextInput = stamped.getNamedInput("padded_context");
    auto paddedMaskInput = stamped.getNamedInput("padded_mask");
    auto keyOriginsInput = stamped.getNamedInput("key_origins");
    ASSERT_NE(physicalNative, nullptr);
    ASSERT_NE(physicalReference, nullptr);
    ASSERT_NE(physicalNativeOutput, nullptr);
    ASSERT_NE(physicalReferenceOutput, nullptr);
    ASSERT_NE(queryInput, nullptr);
    ASSERT_NE(raggedContextValuesInput, nullptr);
    ASSERT_NE(raggedContextOffsetsInput, nullptr);
    ASSERT_NE(paddedContextInput, nullptr);
    ASSERT_NE(paddedMaskInput, nullptr);
    ASSERT_NE(keyOriginsInput, nullptr);

    Stream stream = physicalNative->getStreams()[0];
    const std::vector<float> identity = scaledIdentity(features, 1.0f);
    for (const auto& layer : {physicalNative, physicalReference}) {
        setParameterTensor(layer->getParameter("query_weights"), identity, stream);
        setParameterTensor(layer->getParameter("key_weights"), identity, stream);
        setParameterTensor(layer->getParameter("value_weights"), identity, stream);
        setParameterTensor(layer->getParameter("output_weights"), identity, stream);
    }
    stream.synchronize();

    std::vector<float> queryValues(batchSize * queryLength * features, 0.0f);
    for (uint32_t b = 0; b < batchSize; ++b) {
        for (uint64_t q = 0; q < queryLength; ++q) {
            const uint64_t row = static_cast<uint64_t>(b) * queryLength + q;
            queryValues[row * features + 0] = 0.35f * static_cast<float>(row + 1);
            queryValues[row * features + 1] = 1.0f + 0.2f * static_cast<float>(b);
            queryValues[row * features + 4] = -0.3f + 0.1f * static_cast<float>(q);
        }
    }

    // The padded reference is the old representation: each history is right-aligned inside
    // [0, historyExtent), and a dense additive mask excludes the left padding. Padding values
    // are deliberately large so any mask regression becomes numerically obvious.
    std::vector<float> paddedContextValues(batchSize * historyExtent * features, 256.0f);
    std::vector<float> raggedContextValues(raggedHistoryCapacity * features, 0.0f);
    uint64_t packedRow = 0;
    for (uint32_t b = 0; b < batchSize; ++b) {
        const uint64_t firstValid = historyExtent - historyLengths[b];
        for (uint64_t t = 0; t < historyLengths[b]; ++t, ++packedRow) {
            const uint64_t denseRow = static_cast<uint64_t>(b) * historyExtent + firstValid + t;
            for (uint32_t f = 0; f < features; ++f) {
                paddedContextValues[denseRow * features + f] = 0.0f;
                raggedContextValues[packedRow * features + f] = 0.0f;
            }
            const float token = static_cast<float>(1 + b * 10 + t);
            paddedContextValues[denseRow * features + 0] = 0.2f * token;
            paddedContextValues[denseRow * features + 1] = -0.15f * token;
            paddedContextValues[denseRow * features + 4] = 0.05f * token;
            raggedContextValues[packedRow * features + 0] = 0.2f * token;
            raggedContextValues[packedRow * features + 1] = -0.15f * token;
            raggedContextValues[packedRow * features + 4] = 0.05f * token;
        }
    }
    ASSERT_EQ(packedRow, historyLengths[0] + historyLengths[1]);
    ThorTest::poisonInactiveRows(
        raggedContextValues, packedRow, features, ThorTest::RaggedInactivePoison::NegativeFinite);

    std::vector<float> maskValues(batchSize * queryLength * historyExtent, 0.0f);
    for (uint32_t b = 0; b < batchSize; ++b) {
        const uint64_t firstValid = historyExtent - historyLengths[b];
        for (uint64_t q = 0; q < queryLength; ++q) {
            for (uint64_t k = 0; k < firstValid; ++k) {
                const uint64_t index = (static_cast<uint64_t>(b) * queryLength + q) * historyExtent + k;
                maskValues[index] = -10000.0f;
            }
        }
    }

    Impl::Tensor queryHost(cpuPlacement, Impl::TensorDescriptor(DataType::FP16, {batchSize, queryLength, features}));
    Impl::Tensor raggedContextHost(
        cpuPlacement, Impl::TensorDescriptor(DataType::FP16, {raggedHistoryCapacity, features}));
    Impl::Tensor raggedOffsetsHost(cpuPlacement, Impl::TensorDescriptor(DataType::UINT64, {batchSize + 1}));
    Impl::Tensor paddedContextHost(
        cpuPlacement, Impl::TensorDescriptor(DataType::FP16, {batchSize, historyExtent, features}));
    Impl::Tensor paddedMaskHost(
        cpuPlacement, Impl::TensorDescriptor(DataType::FP32, {batchSize, 1, queryLength, historyExtent}));
    Impl::Tensor keyOriginsHost(cpuPlacement, Impl::TensorDescriptor(DataType::INT32, {batchSize, 1}));
    writeCpuTensor(queryHost, queryValues);
    writeCpuTensor(raggedContextHost, raggedContextValues);
    writeCpuUint64Tensor(raggedOffsetsHost, {0ULL, historyLengths[0], historyLengths[0] + historyLengths[1]});
    writeCpuTensor(paddedContextHost, paddedContextValues);
    writeCpuTensor(paddedMaskHost, maskValues);
    writeCpuInt32Tensor(keyOriginsHost,
                        {static_cast<int32_t>(historyExtent - historyLengths[0]),
                         static_cast<int32_t>(historyExtent - historyLengths[1])});

    queryInput->forward(queryHost, false, batchSize);
    const uint64_t raggedContextActiveRows = historyLengths[0] + historyLengths[1];
    raggedContextValuesInput->forward(raggedContextHost, false, batchSize);
    forwardPhysicalRowPartitionOffsets(*raggedContextOffsetsInput,
                                       raggedOffsetsHost,
                                       batchSize,
                                       raggedHistoryCapacity,
                                       raggedContextActiveRows);
    paddedContextInput->forward(paddedContextHost, false, batchSize);
    paddedMaskInput->forward(paddedMaskHost, false, batchSize);
    keyOriginsInput->forward(keyOriginsHost, false, batchSize);
    physicalNativeOutput->getOutputReadyEvent().synchronize();
    physicalReferenceOutput->getOutputReadyEvent().synchronize();

    const std::vector<float> nativeValues = readCpuTensor(physicalNativeOutput->getFeatureOutput().value());
    const std::vector<float> referenceValues = readCpuTensor(physicalReferenceOutput->getFeatureOutput().value());
    expectAllClose(nativeValues, referenceValues, 6.0e-2f, 6.0e-2f);
}

TEST(AttentionApi, RaggedQueryDenseKvMatchesRightAlignedPaddedQueryReference) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t features = 16;
    constexpr uint64_t queryExtent = 371;
    constexpr uint64_t raggedQueryCapacity = batchSize * queryExtent;
    constexpr uint64_t keyValueLength = 3;
    const std::vector<uint64_t> queryLengths{371, 187};

    Api::Network network("attention_api_ragged_query_dense_kv_matches_right_aligned_padded_reference");
    Api::RaggedTensor raggedQuery = Api::RaggedNetworkInput::Builder()
                                        .network(network)
                                        .name("ragged_query")
                                        .valuesDataType(DataType::FP16)
                                        .offsetsDataType(DataType::UINT32)
                                        .trailingDimensions({features})
                                        .maxValuesPerRow(queryExtent).build();
    Api::NetworkInput paddedQuery = Api::NetworkInput::Builder()
                                        .network(network)
                                        .name("padded_query")
                                        .dimensions({queryExtent, features})
                                        .dataType(DataType::FP16)
                                        .build();
    Api::NetworkInput context = Api::NetworkInput::Builder()
                                    .network(network)
                                    .name("context")
                                    .dimensions({keyValueLength, features})
                                    .dataType(DataType::FP16)
                                    .build();
    Api::NetworkInput queryOrigins = Api::NetworkInput::Builder()
                                         .network(network)
                                         .name("query_origins")
                                         .dimensions({1})
                                         .dataType(DataType::INT32)
                                         .build();

    Impl::RotaryPositionEmbeddingOptions rope;
    rope.rotary_dim = features;
    rope.base = 10000.0;
    rope.compute_dtype = DataType::FP32;
    rope.output_dtype = DataType::FP16;

    Api::Attention nativeRagged = Api::Attention::Builder()
                                      .network(network)
                                      .queryInput(raggedQuery)
                                      .keyInput(context.getFeatureOutput().value()).valueInput(context.getFeatureOutput().value())
                                      .numHeads(1)
                                      .headDim(features)
                                      .valueDim(features)
                                      .outputFeatures(features)
                                      .hasBias(false)
                                      .ropeOptions(rope)
                                      .queryRopePositionOffsetsInput(queryOrigins.getFeatureOutput().value())
                                      .keyRopePositionOffset(queryExtent)
                                      .sdpaDropoutProbability(0.0f)
                                      .weightsDataType(DataType::FP16)
                                      .computeDataType(DataType::FP32)
                                      .outputDataType(DataType::FP16)
                                      .build();
    Api::Attention paddedReference = Api::Attention::Builder()
                                         .network(network)
                                         .queryInput(paddedQuery.getFeatureOutput().value())
                                         .keyInput(context.getFeatureOutput().value()).valueInput(context.getFeatureOutput().value())
                                         .numHeads(1)
                                         .headDim(features)
                                         .valueDim(features)
                                         .outputFeatures(features)
                                         .hasBias(false)
                                         .ropeOptions(rope)
                                         .queryRopePositionOffset(0)
                                         .keyRopePositionOffset(queryExtent)
                                         .sdpaDropoutProbability(0.0f)
                                         .weightsDataType(DataType::FP16)
                                         .computeDataType(DataType::FP32)
                                         .outputDataType(DataType::FP16)
                                         .build();

    Api::NetworkOutput nativeOutput = Api::NetworkOutput::Builder()
                                          .network(network)
                                          .name("native_output")
                                          .inputTensor(nativeRagged.getRaggedFeatureOutput()->getValues())
                                          .dataType(DataType::FP16)
                                          .build();
    Api::NetworkOutput referenceOutput = Api::NetworkOutput::Builder()
                                             .network(network)
                                             .name("reference_output")
                                             .inputTensor(paddedReference.getFeatureOutput().value())
                                             .dataType(DataType::FP16)
                                             .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<Api::PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    synchronizeEvents(initDoneEvents);
    ASSERT_NE(placed, nullptr);
    Impl::StampedNetwork& stamped = placed->getStampedNetwork(0);

    auto physicalNative =
        std::dynamic_pointer_cast<Impl::CustomLayer>(stamped.getPhysicalLayerFromApiLayer(nativeRagged.getId()));
    auto physicalReference =
        std::dynamic_pointer_cast<Impl::CustomLayer>(stamped.getPhysicalLayerFromApiLayer(paddedReference.getId()));
    auto physicalNativeOutput =
        std::dynamic_pointer_cast<Impl::NetworkOutput>(stamped.getPhysicalLayerFromApiLayer(nativeOutput.getId()));
    auto physicalReferenceOutput =
        std::dynamic_pointer_cast<Impl::NetworkOutput>(stamped.getPhysicalLayerFromApiLayer(referenceOutput.getId()));
    auto raggedQueryValuesInput = stamped.getNamedInput("ragged_query.values");
    auto raggedQueryOffsetsInput = stamped.getManagedPartitionOffsetsInputForTest(raggedQuery.getRowPartitionId());
    auto paddedQueryInput = stamped.getNamedInput("padded_query");
    auto contextInput = stamped.getNamedInput("context");
    auto queryOriginsInput = stamped.getNamedInput("query_origins");
    ASSERT_NE(physicalNative, nullptr);
    ASSERT_NE(physicalReference, nullptr);
    ASSERT_NE(physicalNativeOutput, nullptr);
    ASSERT_NE(physicalReferenceOutput, nullptr);
    ASSERT_NE(raggedQueryValuesInput, nullptr);
    ASSERT_NE(raggedQueryOffsetsInput, nullptr);
    ASSERT_NE(paddedQueryInput, nullptr);
    ASSERT_NE(contextInput, nullptr);
    ASSERT_NE(queryOriginsInput, nullptr);

    Stream stream = physicalNative->getStreams()[0];
    const std::vector<float> identity = scaledIdentity(features, 1.0f);
    for (const auto& layer : {physicalNative, physicalReference}) {
        setParameterTensor(layer->getParameter("query_weights"), identity, stream);
        setParameterTensor(layer->getParameter("key_weights"), identity, stream);
        setParameterTensor(layer->getParameter("value_weights"), identity, stream);
        setParameterTensor(layer->getParameter("output_weights"), identity, stream);
    }
    stream.synchronize();

    std::vector<float> paddedQueryValues(batchSize * queryExtent * features, 384.0f);
    std::vector<float> raggedQueryValues(raggedQueryCapacity * features, 0.0f);
    uint64_t packedRow = 0;
    for (uint32_t b = 0; b < batchSize; ++b) {
        const uint64_t firstValid = queryExtent - queryLengths[b];
        for (uint64_t t = 0; t < queryLengths[b]; ++t, ++packedRow) {
            const uint64_t denseRow = static_cast<uint64_t>(b) * queryExtent + firstValid + t;
            std::fill(paddedQueryValues.begin() + denseRow * features,
                      paddedQueryValues.begin() + (denseRow + 1) * features,
                      0.0f);
            std::fill(raggedQueryValues.begin() + packedRow * features,
                      raggedQueryValues.begin() + (packedRow + 1) * features,
                      0.0f);
            const float token = static_cast<float>(1 + b * 10 + t);
            paddedQueryValues[denseRow * features + 0] = 0.1f * token;
            paddedQueryValues[denseRow * features + 1] = 0.25f + 0.05f * token;
            paddedQueryValues[denseRow * features + 4] = -0.08f * token;
            raggedQueryValues[packedRow * features + 0] = 0.1f * token;
            raggedQueryValues[packedRow * features + 1] = 0.25f + 0.05f * token;
            raggedQueryValues[packedRow * features + 4] = -0.08f * token;
        }
    }
    ASSERT_EQ(packedRow, queryLengths[0] + queryLengths[1]);
    ThorTest::poisonInactiveRows(
        raggedQueryValues, packedRow, features, ThorTest::RaggedInactivePoison::NaN);

    std::vector<float> contextValues(batchSize * keyValueLength * features, 0.0f);
    for (uint32_t b = 0; b < batchSize; ++b) {
        for (uint64_t k = 0; k < keyValueLength; ++k) {
            const uint64_t row = static_cast<uint64_t>(b) * keyValueLength + k;
            const float token = static_cast<float>(1 + b * 7 + k);
            contextValues[row * features + 0] = 0.2f * token;
            contextValues[row * features + 1] = -0.1f * token;
            contextValues[row * features + 4] = 0.07f * token;
        }
    }

    Impl::Tensor raggedQueryHost(
        cpuPlacement, Impl::TensorDescriptor(DataType::FP16, {raggedQueryCapacity, features}));
    Impl::Tensor raggedOffsetsHost(cpuPlacement, Impl::TensorDescriptor(DataType::UINT32, {batchSize + 1}));
    Impl::Tensor paddedQueryHost(
        cpuPlacement, Impl::TensorDescriptor(DataType::FP16, {batchSize, queryExtent, features}));
    Impl::Tensor contextHost(
        cpuPlacement, Impl::TensorDescriptor(DataType::FP16, {batchSize, keyValueLength, features}));
    Impl::Tensor queryOriginsHost(cpuPlacement, Impl::TensorDescriptor(DataType::INT32, {batchSize, 1}));
    writeCpuTensor(raggedQueryHost, raggedQueryValues);
    writeCpuUint32Tensor(raggedOffsetsHost, {0U,
                                             static_cast<uint32_t>(queryLengths[0]),
                                             static_cast<uint32_t>(queryLengths[0] + queryLengths[1])});
    writeCpuTensor(paddedQueryHost, paddedQueryValues);
    writeCpuTensor(contextHost, contextValues);
    writeCpuInt32Tensor(queryOriginsHost,
                        {static_cast<int32_t>(queryExtent - queryLengths[0]),
                         static_cast<int32_t>(queryExtent - queryLengths[1])});

    const uint64_t activeQueryRows = queryLengths[0] + queryLengths[1];
    raggedQueryValuesInput->forward(raggedQueryHost, false, batchSize);
    forwardPhysicalRowPartitionOffsets(
        *raggedQueryOffsetsInput,
        raggedOffsetsHost,
        batchSize,
        raggedQueryCapacity,
        activeQueryRows);
    paddedQueryInput->forward(paddedQueryHost, false, batchSize);
    contextInput->forward(contextHost, false, batchSize);
    queryOriginsInput->forward(queryOriginsHost, false, batchSize);
    physicalNativeOutput->getOutputReadyEvent().synchronize();
    physicalReferenceOutput->getOutputReadyEvent().synchronize();

    const std::vector<float> nativeValues = readCpuTensor(physicalNativeOutput->getFeatureOutput().value());
    const std::vector<float> referenceValues = readCpuTensor(physicalReferenceOutput->getFeatureOutput().value());
    ASSERT_EQ(nativeValues.size(), raggedQueryCapacity * features);
    ASSERT_EQ(referenceValues.size(), batchSize * queryExtent * features);

    uint64_t logicalRow = 0;
    for (uint32_t b = 0; b < batchSize; ++b) {
        const uint64_t firstValid = queryExtent - queryLengths[b];
        for (uint64_t t = 0; t < queryLengths[b]; ++t, ++logicalRow) {
            const uint64_t denseRow = static_cast<uint64_t>(b) * queryExtent + firstValid + t;
            const std::vector<float> nativeRow(nativeValues.begin() + logicalRow * features,
                                               nativeValues.begin() + (logicalRow + 1) * features);
            const std::vector<float> referenceRow(referenceValues.begin() + denseRow * features,
                                                  referenceValues.begin() + (denseRow + 1) * features);
            expectAllClose(nativeRow, referenceRow, 6.0e-2f, 6.0e-2f);
        }
    }
}

TEST(AttentionApi, RaggedRopeAllowsSelfAttentionAndIndependentCrossPartitions) {
    Impl::RotaryPositionEmbeddingOptions rope;
    rope.rotary_dim = 16;
    rope.base = 10000.0;

    {
        Api::Network network("attention_api_ragged_rope_allows_self_attention");
        Api::RaggedTensor input = Api::RaggedNetworkInput::Builder()
                                      .network(network)
                                      .name("tokens")
                                      .valuesDataType(DataType::FP16)
                                      .offsetsDataType(DataType::UINT32)
                                      .trailingDimensions({64})
                                      .maxValuesPerRow(4).build();
        EXPECT_NO_THROW(Api::Attention::Builder()
                            .network(network)
                            .queryInput(input).keyInput(input).valueInput(input)
                            .numHeads(4)
                            .headDim(16)
                            .ropeOptions(rope)
                            .build());
    }

    {
        Api::Network network("attention_api_ragged_rope_allows_independent_cross_partitions");
        Api::RaggedTensor query = Api::RaggedNetworkInput::Builder()
                                      .network(network)
                                      .name("query")
                                      .valuesDataType(DataType::FP16)
                                      .offsetsDataType(DataType::UINT32)
                                      .trailingDimensions({64})
                                      .maxValuesPerRow(4).build();
        Api::RaggedTensor context = Api::RaggedNetworkInput::Builder()
                                        .network(network)
                                        .name("context")
                                        .valuesDataType(DataType::FP16)
                                        .offsetsDataType(DataType::UINT64)
                                        .trailingDimensions({64})
                                        .maxValuesPerRow(5).build();
        Api::Attention attention = Api::Attention::Builder()
                                       .network(network)
                                       .queryInput(query)
                                       .keyInput(context).valueInput(context)
                                       .numHeads(4)
                                       .headDim(16)
                                       .ropeOptions(rope)
                                       .build();
        EXPECT_EQ(attention.getInputNames(),
                  (std::vector<std::string>{"query_input", "key_input", "value_input",
                                            "query_row_partition",
                                            "key_value_row_partition"}));
        EXPECT_EQ(attention.getRaggedQueryInput()->getOffsetsDataType(), DataType::UINT32);
        EXPECT_EQ(attention.getRaggedKeyInput()->getOffsetsDataType(), DataType::UINT64);
    }
}

TEST(AttentionApi, RaggedRopePerRowOriginsArePublicInputsAndRoundTripThroughArchitectureJson) {
    Api::Network network("attention_api_ragged_rope_per_row_origins_round_trip");
    Api::RaggedTensor query = Api::RaggedNetworkInput::Builder()
                                  .network(network)
                                  .name("query")
                                  .valuesDataType(DataType::FP16)
                                  .offsetsDataType(DataType::UINT32)
                                  .trailingDimensions({32})
                                  .maxValuesPerRow(3).build();
    Api::RaggedTensor context = Api::RaggedNetworkInput::Builder()
                                    .network(network)
                                    .name("context")
                                    .valuesDataType(DataType::FP16)
                                    .offsetsDataType(DataType::UINT64)
                                    .trailingDimensions({32})
                                    .maxValuesPerRow(4).build();
    Api::NetworkInput queryOrigins =
        Api::NetworkInput::Builder().network(network).name("query_origins").dimensions({1}).dataType(DataType::INT32).build();
    Api::NetworkInput keyOrigins =
        Api::NetworkInput::Builder().network(network).name("key_origins").dimensions({1}).dataType(DataType::INT32).build();

    Impl::RotaryPositionEmbeddingOptions rope;
    rope.rotary_dim = 8;
    rope.base = 10000.0;

    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(query)
                                   .keyInput(context).valueInput(context)
                                   .numHeads(4)
                                   .headDim(8)
                                   .ropeOptions(rope)
                                   .queryRopePositionOffsetsInput(queryOrigins.getFeatureOutput().value())
                                   .keyRopePositionOffsetsInput(keyOrigins.getFeatureOutput().value())
                                   .build();

    ASSERT_TRUE(attention.getQueryRopePositionOffsetsInput().has_value());
    ASSERT_TRUE(attention.getKeyRopePositionOffsetsInput().has_value());
    EXPECT_EQ(attention.getQueryRopePositionOffsetsInput().value(), queryOrigins.getFeatureOutput().value());
    EXPECT_EQ(attention.getKeyRopePositionOffsetsInput().value(), keyOrigins.getFeatureOutput().value());
    EXPECT_EQ(attention.getInputNames(),
              (std::vector<std::string>{"query_input", "key_input", "value_input",
                                        "query_row_partition",
                                        "key_value_row_partition",
                                        "query_rope_position_offsets",
                                        "key_rope_position_offsets"}));

    const nlohmann::json arch = attention.architectureJson();
    EXPECT_TRUE(arch.at("use_query_rope_position_offsets").get<bool>());
    EXPECT_TRUE(arch.at("use_key_rope_position_offsets").get<bool>());
    EXPECT_EQ(arch.at("query_rope_position_offsets_input").at("id").get<uint64_t>(),
              queryOrigins.getFeatureOutput()->getOriginalId());
    EXPECT_EQ(arch.at("key_rope_position_offsets_input").at("id").get<uint64_t>(),
              keyOrigins.getFeatureOutput()->getOriginalId());

    const uint32_t beforeRestoreCount = network.getNumTrainableLayers();
    std::shared_ptr<thor_file::TarReader> archiveReader;
    Api::Attention::deserialize(archiveReader, arch, &network);
    auto restored = std::dynamic_pointer_cast<Api::Attention>(network.getTrainableLayer(beforeRestoreCount));
    ASSERT_NE(restored, nullptr);
    ASSERT_TRUE(restored->getQueryRopePositionOffsetsInput().has_value());
    ASSERT_TRUE(restored->getKeyRopePositionOffsetsInput().has_value());
    EXPECT_EQ(restored->getQueryRopePositionOffsetsInput().value(), queryOrigins.getFeatureOutput().value());
    EXPECT_EQ(restored->getKeyRopePositionOffsetsInput().value(), keyOrigins.getFeatureOutput().value());
    EXPECT_EQ(restored->getRaggedQueryInput()->getOffsetsDataType(), DataType::UINT32);
    EXPECT_EQ(restored->getRaggedKeyInput()->getOffsetsDataType(), DataType::UINT64);
}

TEST(AttentionApi, RaggedRopePerRowOriginsRejectInvalidInputsAndDenseMode) {
    Impl::RotaryPositionEmbeddingOptions rope;
    rope.rotary_dim = 8;

    {
        Api::Network network("attention_api_dense_rejects_per_row_rope_origins");
        Api::NetworkInput tokens =
            Api::NetworkInput::Builder().network(network).name("tokens").dimensions({4, 32}).dataType(DataType::FP16).build();
        Api::NetworkInput origins =
            Api::NetworkInput::Builder().network(network).name("origins").dimensions({1}).dataType(DataType::INT32).build();
        EXPECT_THROW(Api::Attention::Builder()
                         .network(network)
                         .queryInput(tokens.getFeatureOutput().value()).keyInput(tokens.getFeatureOutput().value()).valueInput(tokens.getFeatureOutput().value())
                         .numHeads(4)
                         .headDim(8)
                         .ropeOptions(rope)
                         .queryRopePositionOffsetsInput(origins.getFeatureOutput().value())
                         .build(),
                     std::invalid_argument);
    }

    {
        Api::Network network("attention_api_ragged_rejects_invalid_per_row_rope_origins");
        Api::RaggedTensor tokens = Api::RaggedNetworkInput::Builder()
                                       .network(network)
                                       .name("tokens")
                                       .valuesDataType(DataType::FP16)
                                       .trailingDimensions({32})
                                       .maxValuesPerRow(3).build();
        Api::NetworkInput badDtype =
            Api::NetworkInput::Builder().network(network).name("bad_dtype").dimensions({1}).dataType(DataType::FP16).build();
        Api::NetworkInput badShape =
            Api::NetworkInput::Builder().network(network).name("bad_shape").dimensions({2}).dataType(DataType::INT32).build();

        EXPECT_THROW(Api::Attention::Builder()
                         .network(network)
                         .queryInput(tokens).keyInput(tokens).valueInput(tokens)
                         .numHeads(4)
                         .headDim(8)
                         .ropeOptions(rope)
                         .queryRopePositionOffsetsInput(badDtype.getFeatureOutput().value())
                         .build(),
                     std::invalid_argument);
        EXPECT_THROW(Api::Attention::Builder()
                         .network(network)
                         .queryInput(tokens).keyInput(tokens).valueInput(tokens)
                         .numHeads(4)
                         .headDim(8)
                         .ropeOptions(rope)
                         .queryRopePositionOffsetsInput(badShape.getFeatureOutput().value())
                         .build(),
                     std::invalid_argument);
    }

    {
        Api::Network network("attention_api_ragged_rope_requires_matching_logical_row_counts");
        Api::RaggedTensor query = Api::RaggedNetworkInput::Builder()
                                      .network(network)
                                      .name("query")
                                      .valuesDataType(DataType::FP16)
                                      .trailingDimensions({32})
                                      .maxValuesPerRow(3).build();
        Api::RaggedTensor context = Api::RaggedNetworkInput::Builder()
                                        .network(network)
                                        .name("context")
                                        .valuesDataType(DataType::FP16)
                                        .trailingDimensions({32})
                                        .maxValuesPerRow(3).build();

        // Separate Q and KV logical partitions are valid, even without
        // explicit per-row origins.  The output follows the Q partition.
        Api::Attention cross = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(query)
                                   .keyInput(context).valueInput(context)
                                   .numHeads(4)
                                   .headDim(8)
                                   .ropeOptions(rope)
                                   .build();
        ASSERT_TRUE(cross.getRaggedFeatureOutput().has_value());
        EXPECT_TRUE(cross.getRaggedFeatureOutput()->sharesPartitionWith(query));
        EXPECT_FALSE(cross.getRaggedFeatureOutput()->sharesPartitionWith(context));
    }
}

TEST(AttentionApi, RaggedCrossAttentionRopePerRowOriginsExecuteWithIndependentPartitions) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t features = 16;
    constexpr uint64_t queryCapacity = batchSize * 2;
    constexpr uint64_t keyCapacity = batchSize * 3;

    Api::Network network("attention_api_ragged_cross_attention_rope_per_row_origins_execute");
    Api::RaggedTensor query = Api::RaggedNetworkInput::Builder()
                                  .network(network)
                                  .name("query")
                                  .valuesDataType(DataType::FP16)
                                  .offsetsDataType(DataType::UINT32)
                                  .trailingDimensions({features})
                                  .maxValuesPerRow(2).build();
    Api::RaggedTensor context = Api::RaggedNetworkInput::Builder()
                                    .network(network)
                                    .name("context")
                                    .valuesDataType(DataType::FP16)
                                    .offsetsDataType(DataType::UINT64)
                                    .trailingDimensions({features})
                                    .maxValuesPerRow(3).build();
    Api::NetworkInput queryOrigins =
        Api::NetworkInput::Builder().network(network).name("query_origins").dimensions({1}).dataType(DataType::INT32).build();
    Api::NetworkInput keyOrigins =
        Api::NetworkInput::Builder().network(network).name("key_origins").dimensions({1}).dataType(DataType::INT32).build();

    Impl::RotaryPositionEmbeddingOptions rope;
    rope.rotary_dim = features;
    rope.base = 10000.0;
    rope.output_dtype = DataType::FP16;
    rope.compute_dtype = DataType::FP32;

    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(query)
                                   .keyInput(context).valueInput(context)
                                   .numHeads(1)
                                   .headDim(features)
                                   .valueDim(features)
                                   .outputFeatures(features)
                                   .hasBias(false)
                                   .ropeOptions(rope)
                                   .queryRopePositionOffsetsInput(queryOrigins.getFeatureOutput().value())
                                   .keyRopePositionOffsetsInput(keyOrigins.getFeatureOutput().value())
                                   .attentionScale(2.0)
                                   .weightsDataType(DataType::FP16)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(DataType::FP16)
                                   .build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(attention.getRaggedFeatureOutput()->getValues())
                                    .dataType(DataType::FP16)
                                    .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<Api::PlacedNetwork> placed = network.place(batchSize, initDoneEvents, true);
    synchronizeEvents(initDoneEvents);
    ASSERT_NE(placed, nullptr);
    Impl::StampedNetwork& stamped = placed->getStampedNetwork(0);

    auto physicalAttention =
        std::dynamic_pointer_cast<Impl::CustomLayer>(stamped.getPhysicalLayerFromApiLayer(attention.getId()));
    auto physicalOutput =
        std::dynamic_pointer_cast<Impl::NetworkOutput>(stamped.getPhysicalLayerFromApiLayer(output.getId()));
    auto queryValuesInput = stamped.getNamedInput("query.values");
    auto queryOffsetsInput = stamped.getManagedPartitionOffsetsInputForTest(query.getRowPartitionId());
    auto contextValuesInput = stamped.getNamedInput("context.values");
    auto contextOffsetsInput = stamped.getManagedPartitionOffsetsInputForTest(context.getRowPartitionId());
    auto queryOriginsInput = stamped.getNamedInput("query_origins");
    auto keyOriginsInput = stamped.getNamedInput("key_origins");
    ASSERT_NE(physicalAttention, nullptr);
    ASSERT_NE(physicalOutput, nullptr);
    ASSERT_NE(queryValuesInput, nullptr);
    ASSERT_NE(queryOffsetsInput, nullptr);
    ASSERT_NE(contextValuesInput, nullptr);
    ASSERT_NE(contextOffsetsInput, nullptr);
    ASSERT_NE(queryOriginsInput, nullptr);
    ASSERT_NE(keyOriginsInput, nullptr);

    Stream stream = physicalAttention->getStreams()[0];
    const std::vector<float> identity = scaledIdentity(features, 1.0f);
    setParameterTensor(physicalAttention->getParameter("query_weights"), identity, stream);
    setParameterTensor(physicalAttention->getParameter("key_weights"), identity, stream);
    setParameterTensor(physicalAttention->getParameter("value_weights"), identity, stream);
    setParameterTensor(physicalAttention->getParameter("output_weights"), identity, stream);
    stream.synchronize();

    std::vector<float> queryValues(queryCapacity * features, 0.0f);
    // The two logical query rows are intentionally identical. Correct row-local RoPE therefore produces
    // identical outputs for them when their key/value rows and origins are likewise identical.
    queryValues[0 * features + 0] = 1.0f;
    queryValues[1 * features + 0] = 1.0f;

    std::vector<float> contextValues(keyCapacity * features, 0.0f);
    for (uint64_t row = 0; row < batchSize; ++row) {
        const uint64_t first = row * 2;
        const uint64_t second = first + 1;
        contextValues[first * features + 0] = 1.0f;
        contextValues[second * features + 0] = 1.0f;
        // Q has zero in this rotary lane, so this does not affect Q·K. It does make the V mixture
        // visibly change when the Q origin moves relative to the two key positions.
        contextValues[second * features + 1] = 4.0f;
    }
    ThorTest::poisonInactiveRows(
        queryValues, /*activeRows=*/2, features, ThorTest::RaggedInactivePoison::NegativeFinite);
    ThorTest::poisonInactiveRows(
        contextValues, /*activeRows=*/4, features, ThorTest::RaggedInactivePoison::NaN);

    Impl::Tensor queryValuesHost(cpuPlacement, Impl::TensorDescriptor(DataType::FP16, {queryCapacity, features}));
    Impl::Tensor contextValuesHost(cpuPlacement, Impl::TensorDescriptor(DataType::FP16, {keyCapacity, features}));
    Impl::Tensor queryOffsetsHost(cpuPlacement, Impl::TensorDescriptor(DataType::UINT32, {batchSize + 1}));
    Impl::Tensor contextOffsetsHost(cpuPlacement, Impl::TensorDescriptor(DataType::UINT64, {batchSize + 1}));
    Impl::Tensor queryOriginsHost(cpuPlacement, Impl::TensorDescriptor(DataType::INT32, {batchSize, 1}));
    Impl::Tensor keyOriginsHost(cpuPlacement, Impl::TensorDescriptor(DataType::INT32, {batchSize, 1}));
    writeCpuTensor(queryValuesHost, queryValues);
    writeCpuTensor(contextValuesHost, contextValues);
    writeCpuUint32Tensor(queryOffsetsHost, {0U, 1U, 2U});
    writeCpuUint64Tensor(contextOffsetsHost, {0ULL, 2ULL, 4ULL});

    auto runWithOrigins = [&](const std::vector<int32_t>& queryOriginValues,
                              const std::vector<int32_t>& keyOriginValues) -> std::vector<float> {
        writeCpuInt32Tensor(queryOriginsHost, queryOriginValues);
        writeCpuInt32Tensor(keyOriginsHost, keyOriginValues);
        queryValuesInput->forward(queryValuesHost, false, batchSize);
        contextValuesInput->forward(contextValuesHost, false, batchSize);
        forwardPhysicalRowPartitionOffsets(
            *queryOffsetsInput,
            queryOffsetsHost,
            batchSize,
            queryCapacity,
            /*activeRows=*/2);
        forwardPhysicalRowPartitionOffsets(
            *contextOffsetsInput,
            contextOffsetsHost,
            batchSize,
            keyCapacity,
            /*activeRows=*/4);
        queryOriginsInput->forward(queryOriginsHost, false, batchSize);
        keyOriginsInput->forward(keyOriginsHost, false, batchSize);
        Event ready = physicalOutput->getOutputReadyEvent();
        ready.synchronize();
        return readCpuTensor(physicalOutput->getFeatureOutput().value());
    };

    const std::vector<float> zeroOrigins = runWithOrigins({0, 0}, {0, 0});
    const std::vector<float> commonPerRowShift = runWithOrigins({5, 11}, {5, 11});
    const std::vector<float> queryShiftedByOne = runWithOrigins({1, 1}, {0, 0});

    ASSERT_GE(zeroOrigins.size(), static_cast<size_t>(2 * features));
    // Distinct packed starts are Q:[0,1,2] and K:[0,2,4]. If packed indices leaked into RoPE positions,
    // the otherwise-identical second row would not match the first.
    for (uint32_t d = 0; d < features; ++d) {
        EXPECT_NEAR(zeroOrigins[d], zeroOrigins[features + d], 5.0e-2f) << "feature " << d;
    }

    const std::vector<float> zeroActive(zeroOrigins.begin(), zeroOrigins.begin() + 2 * features);
    const std::vector<float> commonShiftActive(commonPerRowShift.begin(), commonPerRowShift.begin() + 2 * features);
    const std::vector<float> queryShiftedActive(queryShiftedByOne.begin(), queryShiftedByOne.begin() + 2 * features);
    // RoPE depends only on Q/K relative phase, so a common per-row absolute shift must leave attention unchanged.
    expectAllClose(commonShiftActive, zeroActive, 5.0e-2f, 5.0e-2f);
    // Moving only Q by one position changes the relative phase and must visibly change the value mixture.
    expectNotAllClose(queryShiftedActive, zeroActive, 8.0e-2f, 8.0e-2f);
}

TEST(AttentionApi, RaggedCrossAttentionWithRopeAllowsSharedPartition) {
    Api::Network network("attention_api_ragged_cross_attention_with_rope_allows_shared_partition");
    Api::RaggedTensor query = Api::RaggedNetworkInput::Builder()
                                  .network(network)
                                  .name("query")
                                  .valuesDataType(DataType::FP16)
                                  .trailingDimensions({32})
                                  .maxValuesPerRow(4).build();
    Api::RaggedTensor context = query.withValues(query.getValues());

    Impl::RotaryPositionEmbeddingOptions rope;
    rope.rotary_dim = 8;
    rope.base = 10000.0;
    EXPECT_NO_THROW(Api::Attention::Builder()
                        .network(network)
                        .queryInput(query)
                        .keyInput(context).valueInput(context)
                        .numHeads(4)
                        .headDim(8)
                        .ropeOptions(rope)
                        .build());
}

TEST(AttentionApi, RejectsInvalidVariableLengthInputs) {
    Api::Network network("attention_api_rejects_invalid_variable_length_inputs");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("tokens").dimensions({8, 64}).dataType(DataType::FP16).build();
    Api::NetworkInput sequenceLengths =
        Api::NetworkInput::Builder().network(network).name("sequence_lengths").dimensions({1}).dataType(DataType::INT32).build();
    Api::NetworkInput badSequenceLengthsDtype =
        Api::NetworkInput::Builder().network(network).name("bad_sequence_lengths_dtype").dimensions({1}).dataType(DataType::FP16).build();
    Api::NetworkInput badSequenceLengthsShape =
        Api::NetworkInput::Builder().network(network).name("bad_sequence_lengths_shape").dimensions({2}).dataType(DataType::INT32).build();

    EXPECT_THROW(Api::Attention::Builder()
                     .network(network)
                     .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                     .querySequenceLengthsInput(badSequenceLengthsDtype.getFeatureOutput().value())
                     .keyValueSequenceLengthsInput(badSequenceLengthsDtype.getFeatureOutput().value())
                     .numHeads(4)
                     .build(),
                 std::invalid_argument);
    EXPECT_THROW(Api::Attention::Builder()
                     .network(network)
                     .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                     .querySequenceLengthsInput(badSequenceLengthsShape.getFeatureOutput().value())
                     .keyValueSequenceLengthsInput(badSequenceLengthsShape.getFeatureOutput().value())
                     .numHeads(4)
                     .build(),
                 std::invalid_argument);

    Api::RaggedTensor ragged = Api::RaggedNetworkInput::Builder()
                                   .network(network)
                                   .name("ragged")
                                   .valuesDataType(DataType::FP16)
                                   .trailingDimensions({64})
                                   .maxValuesPerRow(4).build();
    EXPECT_THROW(Api::Attention::Builder()
                     .network(network)
                     .queryInput(ragged).keyInput(ragged).valueInput(ragged)
                     .querySequenceLengthsInput(sequenceLengths.getFeatureOutput().value())
                     .keyValueSequenceLengthsInput(sequenceLengths.getFeatureOutput().value())
                     .numHeads(4)
                     .build(),
                 std::invalid_argument);
}

TEST(AttentionApi, ForwardWithCanonicalRaggedTensorMatchesPackedReference) {
    AttentionReferenceCase c;
    c.batchSize = 2;
    c.sequenceLength = 4;
    c.numHeads = 2;
    c.numKeyValueHeads = 2;
    c.headDim = 16;
    c.valueDim = 24;
    c.inputFeatures = 32;
    c.outputFeatures = 32;
    c.hasBias = false;
    c.maskKind = Impl::AttentionMaskKind::None;
    c.attentionScale = 0.21f;
    c.sequenceLengths = {4, 2};
    c.dataType = DataType::FP16;

    const AttentionReferenceInputs denseInputs = makeAttentionReferenceInputs(c);
    AttentionReferenceInputs packedInputs = denseInputs;
    packedInputs.featureInput =
        packBsfRaggedStorage(denseInputs.featureInput, c.sequenceLengths, c.batchSize, c.sequenceLength, c.inputFeatures);
    ThorTest::poisonInactiveRows(
        packedInputs.featureInput,
        static_cast<uint64_t>(c.sequenceLengths[0] + c.sequenceLengths[1]),
        c.inputFeatures,
        ThorTest::RaggedInactivePoison::NaN);
    const vector<float> expectedDense = attentionLayerReference(denseInputs, c);
    const vector<float> expectedPacked =
        packBsfRaggedStorage(expectedDense, c.sequenceLengths, c.batchSize, c.sequenceLength, c.outputFeatures);

    Api::Network network("attention_api_forward_with_canonical_ragged_tensor_matches_packed_reference");
    const uint64_t maxTotalValues = static_cast<uint64_t>(c.batchSize) * c.sequenceLength;
    Api::RaggedTensor input = Api::RaggedNetworkInput::Builder()
                                  .network(network)
                                  .name("tokens")
                                  .valuesDataType(c.dataType)
                                  .offsetsDataType(DataType::UINT32)
                                  .trailingDimensions({c.inputFeatures})
                                  .maxValuesPerRow(c.sequenceLength).build();

    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(input).keyInput(input).valueInput(input)
                                   .numHeads(c.numHeads)
                                   .numKeyValueHeads(c.numKeyValueHeads)
                                   .headDim(c.headDim)
                                   .valueDim(c.valueDim)
                                   .outputFeatures(c.outputFeatures)
                                   .hasBias(c.hasBias)
                                   .weightsDataType(c.dataType)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(c.dataType)
                                   .attentionScale(c.attentionScale)
                                   .build();
    ASSERT_TRUE(attention.getRaggedFeatureOutput().has_value());
    EXPECT_EQ(attention.getRaggedPartitionRequirementForInput(input.getOffsets()),
              Impl::RaggedPartitionRequirement::HOST_EXTENT |
                  Impl::RaggedPartitionRequirement::DEVICE_OFFSETS);
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(attention.getRaggedFeatureOutput()->getValues())
                                    .dataType(c.dataType)
                                    .build();

    std::shared_ptr<Api::NetworkInput> valuesApiInput;
    for (const auto& candidate : network.getExternalNetworkInputs()) {
        if (candidate != nullptr && candidate->getName() == "tokens.values") {
            valuesApiInput = candidate;
            break;
        }
    }
    ASSERT_NE(valuesApiInput, nullptr);

    PlacedAttentionFixture fixture = placeSingleAttentionNetwork(network, *valuesApiInput, output, attention, c.batchSize, true);
    auto physicalRaggedOffsetsInput = fixture.stampedNetwork->getManagedPartitionOffsetsInputForTest(input.getRowPartitionId());
    ASSERT_NE(physicalRaggedOffsetsInput, nullptr);
    EXPECT_EQ(fixture.stampedNetwork->getManagedPartitionActiveCountInputForTest(input.getRowPartitionId()), nullptr);

    Stream stream = fixture.physicalAttention->getStreams()[0];
    setAttentionParameters(fixture.physicalAttention, denseInputs, c, stream);

    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(c.dataType, {maxTotalValues, c.inputFeatures}));
    writeCpuTensor(featureInHost, packedInputs.featureInput);

    const vector<uint32_t> offsets = canonicalRaggedRowOffsets(c.sequenceLengths);
    ASSERT_FALSE(offsets.empty());
    Impl::Tensor raggedOffsetsHost(cpuPlacement, Impl::TensorDescriptor(DataType::UINT32, {c.batchSize + 1}));
    writeCpuUint32Tensor(raggedOffsetsHost, offsets);

    const vector<float> actual = runForwardWithRaggedRowPartitionRuntime(*fixture.physicalInput,
                                                             *physicalRaggedOffsetsInput,
                                                             *fixture.physicalOutput,
                                                             featureInHost,
                                                             raggedOffsetsHost,
                                                             c.batchSize);
    ASSERT_TRUE(fixture.physicalAttention->getFeatureOutput().has_value());
    expectAllClose(packedBsfRaggedValidValues(actual, c.sequenceLengths, c.outputFeatures),
                   packedBsfRaggedValidValues(expectedPacked, c.sequenceLengths, c.outputFeatures),
                   1.2e-1f,
                   1.2e-1f);
}


TEST(AttentionApi, RaggedAttentionResidualAddUsesOffsetsRuntimeWithoutValuesMetadata) {
    constexpr uint32_t batchSize = 2;
    constexpr uint64_t maxTotalValues = 8;
    constexpr uint64_t activeRows = 5;
    constexpr uint32_t features = 32;

    Api::Network network("attention_api_ragged_attention_residual_add_uses_offsets_runtime");
    Api::RaggedTensor input = Api::RaggedNetworkInput::Builder()
                                  .network(network)
                                  .name("tokens")
                                  .valuesDataType(DataType::FP16)
                                  .offsetsDataType(DataType::UINT32)
                                  .trailingDimensions({features})
                                  .maxValuesPerRow(4).build();
    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(input).keyInput(input).valueInput(input)
                                   .numHeads(2)
                                   .headDim(16)
                                   .hasBias(false)
                                   .weightsDataType(DataType::FP16)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(DataType::FP16)
                                   .build();
    ASSERT_TRUE(attention.getRaggedFeatureOutput().has_value());
    Api::Add residual = Api::Add::Builder()
                            .network(network)
                            .left(attention.getRaggedFeatureOutput().value())
                            .right(input)
                            .build();
    ASSERT_TRUE(residual.getRaggedFeatureOutput().has_value());
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(residual.getRaggedFeatureOutput()->getValues())
                                    .dataType(DataType::FP16)
                                    .build();

    vector<Event> initDoneEvents;
    shared_ptr<Api::PlacedNetwork> placed = network.place(batchSize, initDoneEvents, true);
    synchronizeEvents(initDoneEvents);
    ASSERT_NE(placed, nullptr);
    Impl::StampedNetwork& stamped = placed->getStampedNetwork(0);

    auto physicalValuesInput = stamped.getNamedInput("tokens.values");
    auto physicalOffsetsInput = stamped.getManagedPartitionOffsetsInputForTest(input.getRowPartitionId());
    auto physicalAttention = dynamic_pointer_cast<Impl::CustomLayer>(stamped.getPhysicalLayerFromApiLayer(attention.getId()));
    auto physicalResidual = dynamic_pointer_cast<Impl::RaggedCustomLayer>(stamped.getPhysicalLayerFromApiLayer(residual.getId()));
    auto physicalOutput = dynamic_pointer_cast<Impl::NetworkOutput>(stamped.getPhysicalLayerFromApiLayer(output.getId()));
    ASSERT_NE(physicalValuesInput, nullptr);
    ASSERT_NE(physicalOffsetsInput, nullptr);
    ASSERT_NE(physicalAttention, nullptr);
    ASSERT_NE(physicalResidual, nullptr);
    ASSERT_NE(physicalOutput, nullptr);
    ASSERT_TRUE(physicalValuesInput->getFeatureOutput().has_value());
    ASSERT_TRUE(physicalOffsetsInput->getFeatureOutput().has_value());

    vector<float> packed(maxTotalValues * features, 0.0f);
    for (uint64_t row = 0; row < activeRows; ++row) {
        for (uint32_t column = 0; column < features; ++column) {
            packed[row * features + column] = 0.01f * static_cast<float>(1 + row * features + column);
        }
    }
    ThorTest::poisonInactiveRows(
        packed, activeRows, features, ThorTest::RaggedInactivePoison::NaN);

    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(DataType::FP16, {maxTotalValues, features}));
    writeCpuTensor(featureInHost, packed);

    Impl::Tensor offsetsHost(cpuPlacement, Impl::TensorDescriptor(DataType::UINT32, {batchSize + 1}));
    writeCpuUint32Tensor(offsetsHost, {0, 2, 5});

    // A normal logical batch owns authoritative host partition state on the source
    // row partition. StampedNetwork transfers that complete publication to the
    // statically placed runtime while forwarding the offsets execution mirror.
    Impl::Tensor logicalValuesHost(cpuPlacement, Impl::TensorDescriptor(DataType::FP16, {maxTotalValues, features}));
    writeCpuTensor(logicalValuesHost, packed);
    Impl::Tensor logicalOffsetsHost(cpuPlacement, Impl::TensorDescriptor(DataType::UINT32, {batchSize + 1}));
    writeCpuUint32Tensor(logicalOffsetsHost, {0, 2, 5});
    Impl::RaggedTensor logicalInput(logicalValuesHost, logicalOffsetsHost, 4);
    logicalInput.getRowPartitionRuntime().setHostOffsets({0, 2, 5});
    Batch logicalBatch;
    logicalBatch.insert("tokens", logicalInput);
    const auto logicalOutputs = placed->infer(logicalBatch);
    ASSERT_TRUE(logicalOutputs.contains("output"));
    const std::optional<uint64_t> placedActiveRows =
        Impl::RowPartitionRuntime(
            physicalOffsetsInput->getFeatureOutput().value(),
            Impl::RowPartitionDescriptor(batchSize, maxTotalValues, DataType::UINT32))
            .getHostActiveValueCountIfAvailable();
    ASSERT_EQ(placedActiveRows, std::optional<uint64_t>(activeRows));

    // Drive the physical graph directly without any values-owned metadata. The
    // row partition is the logical boundary; no assertion below assigns semantics
    // to storage beyond offsets[B].
    physicalValuesInput->forward(featureInHost, false, batchSize);
    forwardPhysicalRowPartitionOffsets(
        *physicalOffsetsInput,
        offsetsHost,
        batchSize,
        maxTotalValues,
        activeRows);
    Event outputReady = physicalOutput->getOutputReadyEvent();
    outputReady.synchronize();

    ASSERT_TRUE(physicalAttention->getFeatureOutput().has_value());
    ASSERT_TRUE(physicalResidual->getFeatureOutput().has_value());

    const vector<float> actual = readCpuTensor(physicalOutput->getFeatureOutput().value());
    ASSERT_EQ(actual.size(), maxTotalValues * features);
    for (uint64_t i = 0; i < activeRows * features; ++i) {
        EXPECT_TRUE(std::isfinite(actual[i])) << "logical packed output index " << i;
    }
}

TEST(AttentionApi, RaggedDynamicNtkUsesLongestLogicalRowNotPackedCapacity) {
    AttentionReferenceCase c;
    c.batchSize = 2;
    c.sequenceLength = 8;
    c.numHeads = 2;
    c.numKeyValueHeads = 2;
    c.headDim = 16;
    c.valueDim = 16;
    c.inputFeatures = 32;
    c.outputFeatures = 32;
    c.hasBias = false;
    c.useRope = true;
    c.ropeOptions.rotary_dim = 16;
    c.ropeOptions.base = 37.0;
    c.ropeOptions.scaling_kind = Impl::RotaryScalingKind::DynamicNTK;
    c.ropeOptions.scaling_factor = 8.0;
    c.ropeOptions.original_max_position_embeddings = 4;
    c.ropeOptions.output_dtype = DataType::FP16;
    c.ropeOptions.compute_dtype = DataType::FP32;
    c.maskKind = Impl::AttentionMaskKind::None;
    c.attentionScale = 0.25f;
    c.sequenceLengths = {4, 3};
    c.dataType = DataType::FP16;

    const AttentionReferenceInputs denseInputs = makeRopeLayoutSentinelInputs(c);
    AttentionReferenceInputs packedInputs = denseInputs;
    packedInputs.featureInput =
        packBsfRaggedStorage(denseInputs.featureInput, c.sequenceLengths, c.batchSize, c.sequenceLength, c.inputFeatures);
    const vector<float> expectedDense = attentionLayerReference(denseInputs, c);
    const vector<float> expectedPacked =
        packBsfRaggedStorage(expectedDense, c.sequenceLengths, c.batchSize, c.sequenceLength, c.outputFeatures);

    Api::Network network("attention_api_ragged_dynamic_ntk_uses_longest_logical_row");
    // Capacity is 16 tokens while the active rows contain only 4 and 3 tokens. The old implementation
    // incorrectly used 16 for Dynamic-NTK and therefore crossed original_max_position_embeddings=4.
    // The deliberately small base/high scaling factor makes that wrong basis numerically obvious.
    const uint64_t maxTotalValues = static_cast<uint64_t>(c.batchSize) * c.sequenceLength;
    Api::RaggedTensor input = Api::RaggedNetworkInput::Builder()
                                  .network(network)
                                  .name("tokens")
                                  .valuesDataType(c.dataType)
                                  .offsetsDataType(DataType::UINT64)
                                  .trailingDimensions({c.inputFeatures})
                                  .maxValuesPerRow(c.sequenceLength).build();

    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(input).keyInput(input).valueInput(input)
                                   .numHeads(c.numHeads)
                                   .numKeyValueHeads(c.numKeyValueHeads)
                                   .headDim(c.headDim)
                                   .valueDim(c.valueDim)
                                   .outputFeatures(c.outputFeatures)
                                   .hasBias(c.hasBias)
                                   .ropeOptions(c.ropeOptions)
                                   .weightsDataType(c.dataType)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(c.dataType)
                                   .attentionScale(c.attentionScale)
                                   .build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(attention.getRaggedFeatureOutput()->getValues())
                                    .dataType(c.dataType)
                                    .build();

    std::shared_ptr<Api::NetworkInput> valuesApiInput;
    for (const auto& candidate : network.getExternalNetworkInputs()) {
        if (candidate != nullptr && candidate->getName() == "tokens.values") {
            valuesApiInput = candidate;
            break;
        }
    }
    ASSERT_NE(valuesApiInput, nullptr);

    PlacedAttentionFixture fixture = placeSingleAttentionNetwork(network, *valuesApiInput, output, attention, c.batchSize, true);
    auto physicalRaggedOffsetsInput = fixture.stampedNetwork->getManagedPartitionOffsetsInputForTest(input.getRowPartitionId());
    ASSERT_NE(physicalRaggedOffsetsInput, nullptr);

    Stream stream = fixture.physicalAttention->getStreams()[0];
    setAttentionParameters(fixture.physicalAttention, denseInputs, c, stream);

    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(c.dataType, {maxTotalValues, c.inputFeatures}));
    writeCpuTensor(featureInHost, packedInputs.featureInput);
    // Prime the reusable RoPE position-id storage through the full packed capacity.
    // The following short logical batch deliberately leaves those larger position ids
    // in inactive storage. Dynamic-NTK must derive its effective length from the row
    // partition rather than from a full-capacity reduction over stale producer bytes.
    Impl::Tensor fullOffsetsHost(cpuPlacement, Impl::TensorDescriptor(DataType::UINT64, {c.batchSize + 1}));
    writeCpuUint64Tensor(fullOffsetsHost, {0ULL, c.sequenceLength, maxTotalValues});
    (void)runForwardWithRaggedRowPartitionRuntime(*fixture.physicalInput,
                                                  *physicalRaggedOffsetsInput,
                                                  *fixture.physicalOutput,
                                                  featureInHost,
                                                  fullOffsetsHost,
                                                  c.batchSize);

    const vector<uint32_t> offsets32 = canonicalRaggedRowOffsets(c.sequenceLengths);
    const vector<uint64_t> offsets(offsets32.begin(), offsets32.end());
    Impl::Tensor raggedOffsetsHost(cpuPlacement, Impl::TensorDescriptor(DataType::UINT64, {c.batchSize + 1}));
    writeCpuUint64Tensor(raggedOffsetsHost, offsets);

    const vector<float> actual = runForwardWithRaggedRowPartitionRuntime(*fixture.physicalInput,
                                                             *physicalRaggedOffsetsInput,
                                                             *fixture.physicalOutput,
                                                             featureInHost,
                                                             raggedOffsetsHost,
                                                             c.batchSize);
    expectAllClose(packedBsfRaggedValidValues(actual, c.sequenceLengths, c.outputFeatures),
                   packedBsfRaggedValidValues(expectedPacked, c.sequenceLengths, c.outputFeatures),
                   1.2e-1f,
                   1.2e-1f);
}

TEST(AttentionApi, ForwardWithSequenceLengthsMatchesPaddingMaskReference) {
    AttentionReferenceCase c;
    c.batchSize = 2;
    c.sequenceLength = 4;
    c.numHeads = 2;
    c.numKeyValueHeads = 2;
    c.headDim = 16;
    c.valueDim = 16;
    c.inputFeatures = 32;
    c.outputFeatures = 32;
    c.hasBias = false;
    c.maskKind = Impl::AttentionMaskKind::None;
    c.attentionScale = 0.21f;
    c.sequenceLengths = {4, 2};
    c.dataType = DataType::FP16;

    const AttentionReferenceInputs inputs = makeAttentionReferenceInputs(c);

    Api::Network network("attention_api_forward_with_sequence_lengths_matches_padding_mask_reference");
    Api::NetworkInput input = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("tokens")
                                  .dimensions({c.sequenceLength, c.inputFeatures})
                                  .dataType(c.dataType)
                                  .build();
    Api::NetworkInput sequenceLengths =
        Api::NetworkInput::Builder().network(network).name("sequence_lengths").dimensions({1}).dataType(DataType::INT32).build();

    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                                   .querySequenceLengthsInput(sequenceLengths.getFeatureOutput().value())
                     .keyValueSequenceLengthsInput(sequenceLengths.getFeatureOutput().value())
                                   .numHeads(c.numHeads)
                                   .numKeyValueHeads(c.numKeyValueHeads)
                                   .headDim(c.headDim)
                                   .valueDim(c.valueDim)
                                   .outputFeatures(c.outputFeatures)
                                   .hasBias(c.hasBias)
                                   .weightsDataType(c.dataType)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(c.dataType)
                                   .attentionScale(c.attentionScale)
                                   .build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(attention.getOutput("feature_output"))
                                    .dataType(c.dataType)
                                    .build();

    PlacedAttentionFixture fixture = placeSingleAttentionNetwork(network, input, output, attention, c.batchSize, true);
    auto physicalSequenceLengthsInput =
        dynamic_pointer_cast<Impl::NetworkInput>(fixture.stampedNetwork->getPhysicalLayerFromApiLayer(sequenceLengths.getId()));
    ASSERT_NE(physicalSequenceLengthsInput, nullptr);

    Stream stream = fixture.physicalAttention->getStreams()[0];
    setAttentionParameters(fixture.physicalAttention, inputs, c, stream);

    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(c.dataType, {c.batchSize, c.sequenceLength, c.inputFeatures}));
    writeCpuTensor(featureInHost, inputs.featureInput);
    Impl::Tensor sequenceLengthsHost(cpuPlacement, Impl::TensorDescriptor(DataType::INT32, {c.batchSize, 1}));
    writeCpuInt32Tensor(sequenceLengthsHost, c.sequenceLengths);

    const vector<float> expected = attentionLayerReference(inputs, c);
    const vector<float> actual = runForwardWithMetadata(
        *fixture.physicalInput, *physicalSequenceLengthsInput, *fixture.physicalOutput, featureInHost, sequenceLengthsHost, c.batchSize);
    expectAllClose(actual, expected, 1.2e-1f, 1.2e-1f);
}


TEST(AttentionApi, DenseVariableLengthLongRopeUsesActiveMaximumNotPaddedSequenceExtent) {
    AttentionReferenceCase c;
    c.batchSize = 2;
    c.sequenceLength = 8;
    c.numHeads = 2;
    c.numKeyValueHeads = 2;
    c.headDim = 16;
    c.valueDim = 16;
    c.inputFeatures = 32;
    c.outputFeatures = 32;
    c.hasBias = false;
    c.useRope = true;
    c.ropeOptions.rotary_dim = 8;
    c.ropeOptions.base = 37.0;
    c.ropeOptions.scaling_kind = Impl::RotaryScalingKind::LongRope;
    c.ropeOptions.scaling_factor = 2.0;
    c.ropeOptions.original_max_position_embeddings = 4;
    c.ropeOptions.attention_factor = 1.0;
    c.ropeOptions.long_rope_short_factors = {1.0, 1.0, 1.0, 1.0};
    c.ropeOptions.long_rope_long_factors = {4.0, 4.0, 4.0, 4.0};
    c.ropeOptions.output_dtype = DataType::FP16;
    c.ropeOptions.compute_dtype = DataType::FP32;
    c.maskKind = Impl::AttentionMaskKind::None;
    c.attentionScale = 0.25f;
    c.sequenceLengths = {4, 3};
    c.dataType = DataType::FP16;

    const AttentionReferenceInputs inputs = makeRopeLayoutSentinelInputs(c);

    Api::Network network("attention_api_dense_variable_length_longrope_uses_active_maximum");
    Api::NetworkInput input = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("tokens")
                                  .dimensions({c.sequenceLength, c.inputFeatures})
                                  .dataType(c.dataType)
                                  .build();
    Api::NetworkInput sequenceLengths =
        Api::NetworkInput::Builder().network(network).name("sequence_lengths").dimensions({1}).dataType(DataType::INT32).build();

    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                                   .querySequenceLengthsInput(sequenceLengths.getFeatureOutput().value())
                                   .keyValueSequenceLengthsInput(sequenceLengths.getFeatureOutput().value())
                                   .numHeads(c.numHeads)
                                   .numKeyValueHeads(c.numKeyValueHeads)
                                   .headDim(c.headDim)
                                   .valueDim(c.valueDim)
                                   .outputFeatures(c.outputFeatures)
                                   .hasBias(c.hasBias)
                                   .ropeOptions(c.ropeOptions)
                                   .weightsDataType(c.dataType)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(c.dataType)
                                   .attentionScale(c.attentionScale)
                                   .build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(attention.getOutput("feature_output"))
                                    .dataType(c.dataType)
                                    .build();

    PlacedAttentionFixture fixture = placeSingleAttentionNetwork(network, input, output, attention, c.batchSize, true);
    auto physicalSequenceLengthsInput =
        dynamic_pointer_cast<Impl::NetworkInput>(fixture.stampedNetwork->getPhysicalLayerFromApiLayer(sequenceLengths.getId()));
    ASSERT_NE(physicalSequenceLengthsInput, nullptr);

    Stream stream = fixture.physicalAttention->getStreams()[0];
    setAttentionParameters(fixture.physicalAttention, inputs, c, stream);

    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(c.dataType, {c.batchSize, c.sequenceLength, c.inputFeatures}));
    writeCpuTensor(featureInHost, inputs.featureInput);
    Impl::Tensor sequenceLengthsHost(cpuPlacement, Impl::TensorDescriptor(DataType::INT32, {c.batchSize, 1}));
    writeCpuInt32Tensor(sequenceLengthsHost, c.sequenceLengths);

    const vector<float> expected = attentionLayerReference(inputs, c);
    const vector<float> actual = runForwardWithMetadata(
        *fixture.physicalInput, *physicalSequenceLengthsInput, *fixture.physicalOutput, featureInHost, sequenceLengthsHost, c.batchSize);
    expectAllClose(actual, expected, 1.2e-1f, 1.2e-1f);
}

TEST(AttentionApi, DropoutIsTrainingOnlyForValidationAndInference) {
    AttentionReferenceCase c;
    c.batchSize = 2;
    c.sequenceLength = 4;
    c.numHeads = 2;
    c.numKeyValueHeads = 2;
    c.headDim = 16;
    c.valueDim = 16;
    c.inputFeatures = 32;
    c.outputFeatures = 32;
    c.hasBias = false;
    c.useRope = false;
    c.maskKind = Impl::AttentionMaskKind::None;
    c.attentionScale = 0.25f;
    c.dataType = DataType::FP16;

    const AttentionReferenceInputs referenceInputs = makeAttentionReferenceInputs(c);
    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(c.dataType, {c.batchSize, c.sequenceLength, c.inputFeatures}));
    writeCpuTensor(featureInHost, referenceInputs.featureInput);

    auto runLayer = [&](const string& networkName,
                        float dropoutProbability,
                        bool inferenceOnly,
                        bool validationPass,
                        uint32_t forwardCount) {
        Api::Network network(networkName);
        Api::NetworkInput input = Api::NetworkInput::Builder()
                                      .network(network)
                                      .name("tokens")
                                      .dimensions({c.sequenceLength, c.inputFeatures})
                                      .dataType(c.dataType)
                                      .build();
        Api::Attention::Builder builder;
        builder.network(network)
            .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
            .numHeads(c.numHeads)
            .numKeyValueHeads(c.numKeyValueHeads)
            .headDim(c.headDim)
            .valueDim(c.valueDim)
            .outputFeatures(c.outputFeatures)
            .hasBias(c.hasBias)
            .weightsDataType(c.dataType)
            .computeDataType(DataType::FP32)
            .outputDataType(c.dataType)
            .attentionScale(c.attentionScale);
        if (dropoutProbability > 0.0f) {
            builder.sdpaDropout(dropoutProbability, 1234, 5678);
        }
        Api::Attention attention = builder.build();
        Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                        .network(network)
                                        .name("output")
                                        .inputTensor(attention.getOutput("feature_output"))
                                        .dataType(c.dataType)
                                        .build();

        if (!inferenceOnly) {
            // Validation and training-mode forward are exercised without a
            // backward/update step. Keep the training-capable graph while
            // explicitly freezing Attention's projection parameters.
            network.freezeTraining();
        }
        PlacedAttentionFixture fixture =
            placeSingleAttentionNetwork(network, input, output, attention, c.batchSize, inferenceOnly);
        Stream stream = fixture.physicalAttention->getStreams()[0];
        setAttentionParameters(fixture.physicalAttention, referenceInputs, c, stream);

        vector<vector<float>> results;
        for (uint32_t i = 0; i < forwardCount; ++i) {
            results.push_back(runForward(
                *fixture.physicalInput, *fixture.physicalOutput, featureInHost, c.batchSize, validationPass));
        }
        return results;
    };

    const vector<vector<float>> validationRuns =
        runLayer("attention_dropout_validation_bypass", 0.5f, false, true, 2);
    const vector<vector<float>> inferenceRuns =
        runLayer("attention_dropout_inference_bypass", 0.5f, true, false, 1);
    const vector<vector<float>> noDropoutControl =
        runLayer("attention_dropout_zero_control", 0.0f, true, false, 1);
    const vector<vector<float>> trainingRuns =
        runLayer("attention_dropout_training_enabled", 0.5f, false, false, 1);

    ASSERT_EQ(validationRuns.size(), 2u);
    ASSERT_EQ(inferenceRuns.size(), 1u);
    ASSERT_EQ(noDropoutControl.size(), 1u);
    ASSERT_EQ(trainingRuns.size(), 1u);

    expectAllClose(validationRuns[0], validationRuns[1], 1.0e-3f, 1.0e-3f);
    expectAllClose(validationRuns[0], inferenceRuns[0], 1.0e-3f, 1.0e-3f);
    expectAllClose(validationRuns[0], noDropoutControl[0], 1.0e-3f, 1.0e-3f);
    expectNotAllClose(trainingRuns[0], noDropoutControl[0], 1.0e-3f, 1.0e-3f);
}

TEST(AttentionApi, ForwardUniformAttentionMatchesBshdProjectionLayoutReference) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t sequenceLength = 3;
    constexpr uint32_t numHeads = 2;
    constexpr uint32_t headDim = 16;
    constexpr uint32_t valueDim = 16;
    constexpr uint32_t inputFeatures = numHeads * valueDim;
    constexpr uint32_t outputFeatures = numHeads * valueDim;
    const DataType dataType = DataType::FP16;

    Api::Network network("attention_api_forward_uniform_attention_matches_bshd_projection_layout_reference");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("tokens").dimensions({sequenceLength, inputFeatures}).dataType(dataType).build();
    Api::Attention attention = Api::Attention::Builder()
                                   .network(network)
                                   .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                                   .numHeads(numHeads)
                                   .numKeyValueHeads(numHeads)
                                   .headDim(headDim)
                                   .valueDim(valueDim)
                                   .outputFeatures(outputFeatures)
                                   .hasBias(false)
                                   .weightsDataType(dataType)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(dataType)
                                   .attentionScale(1.0)
                                   .build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(attention.getOutput("feature_output"))
                                    .dataType(dataType)
                                    .build();

    PlacedAttentionFixture fixture = placeSingleAttentionNetwork(network, input, output, attention, batchSize, true);
    ASSERT_EQ(fixture.stampedNetwork->getNumTrainableLayers(), 1u);
    ASSERT_EQ(fixture.physicalAttention->listParameters(),
              (vector<string>{"query_weights", "key_weights", "value_weights", "output_weights"}));

    vector<float> queryWeights(inputFeatures * numHeads * headDim, 0.0f);
    vector<float> keyWeights(inputFeatures * numHeads * headDim, 0.0f);
    vector<float> valueWeights(inputFeatures * numHeads * valueDim, 0.0f);
    vector<float> outputWeights(outputFeatures * outputFeatures, 0.0f);
    for (uint32_t i = 0; i < outputFeatures; ++i) {
        valueWeights[i * outputFeatures + i] = 1.0f;
        outputWeights[i * outputFeatures + i] = 1.0f;
    }

    AttentionReferenceCase parameterCase;
    parameterCase.batchSize = batchSize;
    parameterCase.sequenceLength = sequenceLength;
    parameterCase.inputFeatures = inputFeatures;
    parameterCase.outputFeatures = outputFeatures;
    parameterCase.numHeads = numHeads;
    parameterCase.numKeyValueHeads = numHeads;
    parameterCase.headDim = headDim;
    parameterCase.valueDim = valueDim;
    parameterCase.hasBias = false;
    parameterCase.useRope = false;
    parameterCase.dataType = dataType;

    AttentionReferenceInputs parameterInputs;
    parameterInputs.queryWeights = queryWeights;
    parameterInputs.keyWeights = keyWeights;
    parameterInputs.valueWeights = valueWeights;
    parameterInputs.outputWeights = outputWeights;

    Stream stream = fixture.physicalAttention->getStreams()[0];
    setAttentionParameters(fixture.physicalAttention, parameterInputs, parameterCase, stream);

    vector<float> inputValues(batchSize * sequenceLength * inputFeatures, 0.0f);
    auto inputIndex = [=](uint32_t b, uint32_t s, uint32_t feature) { return (b * sequenceLength + s) * inputFeatures + feature; };
    for (uint32_t b = 0; b < batchSize; ++b) {
        for (uint32_t s = 0; s < sequenceLength; ++s) {
            for (uint32_t h = 0; h < numHeads; ++h) {
                for (uint32_t d = 0; d < valueDim; ++d) {
                    const uint32_t feature = h * valueDim + d;
                    inputValues[inputIndex(b, s, feature)] = 0.25f * static_cast<float>(b + 1) + 0.10f * static_cast<float>(s) +
                                                             0.03f * static_cast<float>(h) + 0.001f * static_cast<float>(d);
                }
            }
        }
    }

    vector<float> expected(batchSize * sequenceLength * outputFeatures, 0.0f);
    for (uint32_t b = 0; b < batchSize; ++b) {
        for (uint32_t s = 0; s < sequenceLength; ++s) {
            for (uint32_t h = 0; h < numHeads; ++h) {
                for (uint32_t d = 0; d < valueDim; ++d) {
                    const uint32_t feature = h * valueDim + d;
                    float sum = 0.0f;
                    for (uint32_t t = 0; t < sequenceLength; ++t)
                        sum += inputValues[inputIndex(b, t, feature)];
                    expected[inputIndex(b, s, feature)] = sum / static_cast<float>(sequenceLength);
                }
            }
        }
    }

    // The sentinel must vary across the true sequence axis.  Otherwise a layout
    // bug that swaps sequence/head semantics could still produce the same answer.
    ASSERT_NE(expected[inputIndex(0, 0, 0)], inputValues[inputIndex(0, 0, 0)]);

    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, sequenceLength, inputFeatures}));
    writeCpuTensor(featureInHost, inputValues);

    const vector<float> actual = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, batchSize);
    expectAllClose(actual, expected);
}

TEST(AttentionApi, ForwardMhaNoBiasMatchesFullCpuReference) {
    AttentionReferenceCase c;
    c.batchSize = 2;
    c.sequenceLength = 3;
    c.numHeads = 2;
    c.numKeyValueHeads = 2;
    c.headDim = 16;
    c.valueDim = 16;
    c.inputFeatures = 32;
    c.outputFeatures = 32;
    c.hasBias = false;
    c.maskKind = Impl::AttentionMaskKind::None;
    c.attentionScale = 0.25f;
    c.dataType = DataType::FP16;

    runAttentionApiReferenceCase("attention_api_forward_mha_no_bias_matches_full_cpu_reference", c, 1.1e-1f, 1.1e-1f);
}

TEST(AttentionApi, ForwardGqaWithBiasAndCausalMaskMatchesFullCpuReference) {
    AttentionReferenceCase c;
    c.batchSize = 2;
    c.sequenceLength = 3;
    c.numHeads = 4;
    c.numKeyValueHeads = 2;
    c.headDim = 16;
    c.valueDim = 16;
    c.inputFeatures = 64;
    c.outputFeatures = 24;
    c.hasBias = true;
    c.maskKind = Impl::AttentionMaskKind::CausalTopLeft;
    c.attentionScale = 0.20f;
    c.dataType = DataType::FP16;

    runAttentionApiReferenceCase("attention_api_forward_gqa_with_bias_and_causal_mask_matches_full_cpu_reference", c, 1.2e-1f, 1.2e-1f);
}

TEST(AttentionApi, ForwardMqaWithBiasMatchesFullCpuReference) {
    AttentionReferenceCase c;
    c.batchSize = 2;
    c.sequenceLength = 3;
    c.numHeads = 4;
    c.numKeyValueHeads = 1;
    c.headDim = 16;
    c.valueDim = 16;
    c.inputFeatures = 64;
    c.outputFeatures = 40;
    c.hasBias = true;
    c.maskKind = Impl::AttentionMaskKind::None;
    c.attentionScale = 0.20f;
    c.dataType = DataType::FP16;

    runAttentionApiReferenceCase("attention_api_forward_mqa_with_bias_matches_full_cpu_reference", c, 1.2e-1f, 1.2e-1f);
}

TEST(AttentionApi, ForwardRopeMhaMatchesFullCpuReference) {
    AttentionReferenceCase c;
    c.batchSize = 2;
    c.sequenceLength = 3;
    c.numHeads = 2;
    c.numKeyValueHeads = 2;
    c.headDim = 16;
    c.valueDim = 16;
    c.inputFeatures = 32;
    c.outputFeatures = 32;
    c.hasBias = false;
    c.useRope = true;
    c.ropeOptions.rotary_dim = 8;
    c.ropeOptions.base = 1000.0;
    c.ropeOptions.position_offset = 1;
    c.ropeOptions.output_dtype = DataType::FP16;
    c.ropeOptions.compute_dtype = DataType::FP32;
    c.maskKind = Impl::AttentionMaskKind::None;
    c.attentionScale = 0.25f;
    c.dataType = DataType::FP16;

    runAttentionApiReferenceCase("attention_api_forward_rope_mha_matches_full_cpu_reference", c, 1.2e-1f, 1.2e-1f);
}

TEST(AttentionApi, ForwardRopeIndependentQueryKeyPositionOffsetsMatchFullCpuReference) {
    AttentionReferenceCase c;
    c.batchSize = 2;
    c.sequenceLength = 4;
    c.numHeads = 2;
    c.numKeyValueHeads = 2;
    c.headDim = 16;
    c.valueDim = 16;
    c.inputFeatures = 32;
    c.outputFeatures = 32;
    c.hasBias = false;
    c.useRope = true;
    c.ropeOptions.rotary_dim = 16;
    c.ropeOptions.base = 37.0;
    c.ropeOptions.position_offset = 3;
    c.ropeOptions.scaling_kind = Impl::RotaryScalingKind::DynamicNTK;
    c.ropeOptions.scaling_factor = 2.0;
    c.ropeOptions.original_max_position_embeddings = 4;
    c.ropeOptions.output_dtype = DataType::FP16;
    c.ropeOptions.compute_dtype = DataType::FP32;
    c.queryRopePositionOffset = 11;
    c.keyRopePositionOffset = 0;
    c.maskKind = Impl::AttentionMaskKind::None;
    c.attentionScale = 0.25f;
    c.dataType = DataType::FP16;

    runAttentionApiReferenceCase(
        "attention_api_forward_rope_independent_query_key_offsets_match_full_cpu_reference", c, 1.2e-1f, 1.2e-1f);
}

TEST(AttentionApi, ForwardRopeLayoutSentinelMatchesFullCpuReference) {
    AttentionReferenceCase c;
    c.batchSize = 2;
    c.sequenceLength = 5;
    c.numHeads = 4;
    c.numKeyValueHeads = 4;
    c.headDim = 16;
    c.valueDim = 16;
    c.inputFeatures = 64;
    c.outputFeatures = 64;
    c.hasBias = false;
    c.useRope = true;
    c.ropeOptions.rotary_dim = 16;
    c.ropeOptions.base = 37.0;
    c.ropeOptions.position_offset = 1;
    c.ropeOptions.interleaved = true;
    c.ropeOptions.output_dtype = DataType::FP16;
    c.ropeOptions.compute_dtype = DataType::FP32;
    c.maskKind = Impl::AttentionMaskKind::None;
    c.attentionScale = 0.25f;
    c.dataType = DataType::FP16;

    const AttentionReferenceInputs inputs = makeRopeLayoutSentinelInputs(c);
    const vector<float> expected = attentionLayerReference(inputs, c);
    const vector<float> badLayoutReference = attentionLayerReferenceWithRopeAppliedAfterBadBshdReinterpret(inputs, c);
    expectNotAllClose(expected, badLayoutReference, 2.5e-1f, 2.5e-1f);

    runAttentionApiReferenceCaseWithInputs(
        "attention_api_forward_rope_layout_sentinel_matches_full_cpu_reference", c, inputs, 2.0e-1f, 2.0e-1f);
}

TEST(AttentionApi, ForwardBf16MhaWithBiasMatchesFullCpuReference) {
    AttentionReferenceCase c;
    c.batchSize = 2;
    c.sequenceLength = 4;
    c.numHeads = 2;
    c.numKeyValueHeads = 2;
    c.headDim = 16;
    c.valueDim = 16;
    c.inputFeatures = 32;
    c.outputFeatures = 24;
    c.hasBias = true;
    c.maskKind = Impl::AttentionMaskKind::None;
    c.attentionScale = 0.17f;
    c.dataType = DataType::BF16;

    runAttentionApiReferenceCase("attention_api_forward_bf16_mha_with_bias_matches_full_cpu_reference", c, 1.8e-1f, 1.8e-1f);
}

TEST(AttentionApi, PlacedSaveLoadRoundTripRestoresBf16ProjectionBytesAndExecution) {
    constexpr uint32_t batchSize = 1;
    constexpr uint32_t sequenceLength = 2;
    constexpr uint32_t featureWidth = 16;
    const string networkName = "attention_bf16_parameter_round_trip";
    const filesystem::path archiveDir = makeUniqueTestArchiveDir(networkName);

    vector<float> inputValues(static_cast<uint64_t>(batchSize) * sequenceLength * featureWidth);
    for (uint64_t i = 0; i < inputValues.size(); ++i) {
        inputValues[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.125f;
    }

    const vector<string> parameterNames = {
        "query_weights",
        "key_weights",
        "value_weights",
        "output_weights",
        "query_bias",
        "key_bias",
        "value_bias",
        "output_bias",
    };
    const vector<vector<float>> parameterValues = {
        scaledIdentity(featureWidth, 0.5f),
        scaledIdentity(featureWidth, 0.75f),
        scaledIdentity(featureWidth, 1.25f),
        scaledIdentity(featureWidth, 0.8f),
        vector<float>(featureWidth, 0.03125f),
        vector<float>(featureWidth, -0.046875f),
        vector<float>(featureWidth, 0.0625f),
        vector<float>(featureWidth, -0.015625f),
    };

    try {
        Api::Network network(networkName);
        Api::NetworkInput input = Api::NetworkInput::Builder()
                                      .network(network)
                                      .name("tokens")
                                      .dimensions({sequenceLength, featureWidth})
                                      .dataType(DataType::BF16)
                                      .build();
        Api::Attention attention = Api::Attention::Builder()
                                       .network(network)
                                       .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                                       .numHeads(1)
                                       .headDim(featureWidth)
                                       .valueDim(featureWidth)
                                       .outputFeatures(featureWidth)
                                       .hasBias(true)
                                       .weightsDataType(DataType::BF16)
                                       .computeDataType(DataType::FP32)
                                       .outputDataType(DataType::BF16)
                                       .build();
        Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                        .network(network)
                                        .name("output")
                                        .inputTensor(attention.getFeatureOutput().value())
                                        .dataType(DataType::BF16)
                                        .build();

        PlacedAttentionFixture source =
            placeSingleAttentionNetwork(network, input, output, attention, batchSize, true);
        Stream sourceStream = source.physicalAttention->getStreams()[0];
        vector<vector<uint8_t>> sourceParameterBytes;
        sourceParameterBytes.reserve(parameterNames.size());
        for (uint64_t i = 0; i < parameterNames.size(); ++i) {
            auto parameter = source.physicalAttention->getParameter(parameterNames[i]);
            ASSERT_NE(parameter, nullptr);
            ASSERT_TRUE(parameter->getStorage().has_value());
            ASSERT_EQ(parameter->getStorage()->getDataType(), DataType::BF16);
            setParameterTensor(parameter, parameterValues[i], sourceStream);
        }
        sourceStream.synchronize();
        for (const string& parameterName : parameterNames) {
            auto parameter = source.physicalAttention->getParameter(parameterName);
            sourceParameterBytes.push_back(readTensorBytes(parameter->getStorage().value(), sourceStream));
        }

        Impl::Tensor featureInHost(
            cpuPlacement, Impl::TensorDescriptor(DataType::BF16, {batchSize, sequenceLength, featureWidth}));
        writeCpuTensor(featureInHost, inputValues);
        const vector<float> sourceOutput =
            runForward(*source.physicalInput, *source.physicalOutput, featureInHost, batchSize);
        EXPECT_TRUE(std::any_of(sourceOutput.begin(), sourceOutput.end(), [](float value) { return std::fabs(value) > 1.0e-3f; }));
        source.placedNetwork->save(archiveDir.string(), true, false);

        Api::Network loadedNetwork(networkName);
        loadedNetwork.load(archiveDir.string());
        auto loadedInput = findOnlyLayerOfType<Api::NetworkInput>(loadedNetwork);
        auto loadedAttention = findOnlyLayerOfType<Api::Attention>(loadedNetwork);
        auto loadedOutput = findOnlyLayerOfType<Api::NetworkOutput>(loadedNetwork);
        ASSERT_NE(loadedInput, nullptr);
        ASSERT_NE(loadedAttention, nullptr);
        ASSERT_NE(loadedOutput, nullptr);

        const nlohmann::json loadedArchitecture = loadedAttention->architectureJson();
        EXPECT_EQ(loadedArchitecture.at("weights_data_type").get<DataType>(), DataType::BF16);
        EXPECT_EQ(loadedArchitecture.at("output_data_type").get<DataType>(), DataType::BF16);
        for (const string& parameterName : parameterNames) {
            EXPECT_EQ(loadedArchitecture.at("parameters").at(parameterName).at("dtype").get<DataType>(), DataType::BF16);
        }

        PlacedAttentionFixture loaded =
            placeSingleAttentionNetwork(loadedNetwork, *loadedInput, *loadedOutput, *loadedAttention, batchSize, true);
        Stream loadedStream = loaded.physicalAttention->getStreams()[0];
        for (uint64_t i = 0; i < parameterNames.size(); ++i) {
            auto parameter = loaded.physicalAttention->getParameter(parameterNames[i]);
            ASSERT_NE(parameter, nullptr);
            ASSERT_TRUE(parameter->getStorage().has_value());
            ASSERT_EQ(parameter->getStorage()->getDataType(), DataType::BF16);
            EXPECT_EQ(readTensorBytes(parameter->getStorage().value(), loadedStream), sourceParameterBytes[i]);
        }

        const vector<float> loadedOutputValues =
            runForward(*loaded.physicalInput, *loaded.physicalOutput, featureInHost, batchSize);
        expectAllClose(loadedOutputValues, sourceOutput, 2e-2f, 2e-2f);
    } catch (...) {
        filesystem::remove_all(archiveDir);
        throw;
    }
    filesystem::remove_all(archiveDir);
}

TEST(AttentionApi, ForwardCausalBottomRightNoBiasMatchesFullCpuReference) {
    AttentionReferenceCase c;
    c.batchSize = 2;
    c.sequenceLength = 5;
    c.numHeads = 2;
    c.numKeyValueHeads = 2;
    c.headDim = 16;
    c.valueDim = 16;
    c.inputFeatures = 32;
    c.outputFeatures = 32;
    c.hasBias = false;
    c.maskKind = Impl::AttentionMaskKind::CausalBottomRight;
    c.attentionScale = 0.21f;
    c.dataType = DataType::FP16;

    runAttentionApiReferenceCase("attention_api_forward_causal_bottom_right_no_bias_matches_full_cpu_reference", c, 1.2e-1f, 1.2e-1f);
}

TEST(AttentionApi, ForwardSlidingWindowTopLeftWithRightBoundMatchesFullCpuReference) {
    AttentionReferenceCase c;
    c.batchSize = 2;
    c.sequenceLength = 5;
    c.numHeads = 4;
    c.numKeyValueHeads = 2;
    c.headDim = 16;
    c.valueDim = 16;
    c.inputFeatures = 64;
    c.outputFeatures = 48;
    c.hasBias = true;
    c.maskKind = Impl::AttentionMaskKind::SlidingWindowTopLeft;
    c.diagonalLeftBound = 2;
    c.diagonalRightBound = 1;
    c.attentionScale = 0.19f;
    c.dataType = DataType::FP16;

    runAttentionApiReferenceCase(
        "attention_api_forward_sliding_window_top_left_with_right_bound_matches_full_cpu_reference", c, 1.3e-1f, 1.3e-1f);
}

TEST(AttentionApi, RejectsCausalTopLeftAlibiWithPositiveRightBound) {
    Api::Network network("attention_api_rejects_causal_top_left_alibi_positive_right_bound");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("tokens").dimensions({8, 64}).dataType(DataType::FP16).build();

    EXPECT_THROW(Api::Attention::Builder()
                     .network(network)
                     .queryInput(input.getFeatureOutput().value()).keyInput(input.getFeatureOutput().value()).valueInput(input.getFeatureOutput().value())
                     .numHeads(4)
                     .maskKind(Impl::AttentionMaskKind::CausalTopLeft)
                     .diagonalRightBound(1)
                     .useAlibiMask()
                     .build(),
                 std::invalid_argument);
}


TEST(AttentionApi, ForwardCausalTopLeftWithAlibiMatchesFullCpuReferenceAndDiffersFromPlainMask) {
    AttentionReferenceCase c;
    c.batchSize = 2;
    c.sequenceLength = 5;
    c.numHeads = 4;
    c.numKeyValueHeads = 4;
    c.headDim = 16;
    c.valueDim = 16;
    c.inputFeatures = 64;
    c.outputFeatures = 40;
    c.hasBias = false;
    c.maskKind = Impl::AttentionMaskKind::CausalTopLeft;
    c.useAlibiMask = true;
    c.attentionScale = 0.18f;
    c.dataType = DataType::FP16;

    const AttentionReferenceInputs inputs = makeAlibiSentinelInputs(c);
    AttentionReferenceCase plainMaskCase = c;
    plainMaskCase.useAlibiMask = false;
    const vector<float> expected = attentionLayerReference(inputs, c);
    const vector<float> plainMaskExpected = attentionLayerReference(inputs, plainMaskCase);
    expectNotAllClose(expected, plainMaskExpected, 2.0e-2f, 2.0e-2f);

    runAttentionApiReferenceCaseWithInputs(
        "attention_api_forward_causal_top_left_with_alibi_matches_full_cpu_reference", c, inputs, 1.5e-1f, 1.5e-1f);
}

TEST(AttentionApi, ForwardRopeLinearInverseGqaWithBiasMatchesFullCpuReference) {
    AttentionReferenceCase c;
    c.batchSize = 2;
    c.sequenceLength = 4;
    c.numHeads = 4;
    c.numKeyValueHeads = 2;
    c.headDim = 16;
    c.valueDim = 16;
    c.inputFeatures = 64;
    c.outputFeatures = 48;
    c.hasBias = true;
    c.useRope = true;
    c.ropeOptions.rotary_dim = 8;
    c.ropeOptions.base = 256.0;
    c.ropeOptions.position_offset = 2;
    c.ropeOptions.inverse = true;
    c.ropeOptions.scaling_kind = Impl::RotaryScalingKind::Linear;
    c.ropeOptions.scaling_factor = 2.0;
    c.ropeOptions.output_dtype = DataType::FP16;
    c.ropeOptions.compute_dtype = DataType::FP32;
    c.maskKind = Impl::AttentionMaskKind::None;
    c.attentionScale = 0.18f;
    c.dataType = DataType::FP16;

    runAttentionApiReferenceCase("attention_api_forward_rope_linear_inverse_gqa_with_bias_matches_full_cpu_reference", c, 1.5e-1f, 1.5e-1f);
}

TEST(AttentionApi, ForwardRopeDynamicNtkInterleavedMhaMatchesFullCpuReference) {
    AttentionReferenceCase c;
    c.batchSize = 2;
    c.sequenceLength = 6;
    c.numHeads = 2;
    c.numKeyValueHeads = 2;
    c.headDim = 16;
    c.valueDim = 16;
    c.inputFeatures = 32;
    c.outputFeatures = 32;
    c.hasBias = false;
    c.useRope = true;
    c.ropeOptions.rotary_dim = 8;
    c.ropeOptions.base = 10000.0;
    c.ropeOptions.position_offset = 1;
    c.ropeOptions.interleaved = true;
    c.ropeOptions.scaling_kind = Impl::RotaryScalingKind::DynamicNTK;
    c.ropeOptions.scaling_factor = 2.0;
    c.ropeOptions.original_max_position_embeddings = 4;
    c.ropeOptions.output_dtype = DataType::FP16;
    c.ropeOptions.compute_dtype = DataType::FP32;
    c.maskKind = Impl::AttentionMaskKind::None;
    c.attentionScale = 0.22f;
    c.dataType = DataType::FP16;

    runAttentionApiReferenceCase("attention_api_forward_rope_dynamic_ntk_interleaved_mha_matches_full_cpu_reference", c, 1.6e-1f, 1.6e-1f);
}

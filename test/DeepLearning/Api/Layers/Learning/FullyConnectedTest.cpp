#include "DeepLearning/Api/Initializers/Glorot.h"
#include "DeepLearning/Api/Layers/Learning/FullyConnected.h"
#include "DeepLearning/Api/Layers/Loss/MeanSquaredError.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/SegmentedReduction.h"
#include "DeepLearning/Api/Layers/Utility/DropOut.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Optimizers/Adam.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/NeuralNetwork/RaggedFullyConnected.h"
#include "DeepLearning/Implementation/Layers/NeuralNetwork/DropOut.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkOutput.h"
#include "test/DeepLearning/Api/Helpers/GradientRivet.h"
#include "test/DeepLearning/RaggedTestUtils.h"
#include "test/DeepLearning/ManagedPartitionCarrierForTest.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/RaggedMatmulCapacityBuckets.h"
#include "Utilities/Expression/ExecutionDiagnostics.h"

#include <regex>
#include "cuda_bf16.h"
#include "cuda_fp16.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "DeepLearning/Api/Layers/Activations/Relu.h"

using namespace std;
namespace Api = Thor;
namespace Impl = ThorImplementation;
using DataType = Impl::DataType;

namespace {

Impl::TensorPlacement cpuPlacement(Impl::TensorPlacement::MemDevices::CPU);
Impl::TensorPlacement gpuPlacement(Impl::TensorPlacement::MemDevices::GPU, 0);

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
            FAIL() << "Unsupported tensor dtype in test writeCpuTensor.";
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
            ADD_FAILURE() << "Unsupported tensor dtype in test readCpuTensor.";
            break;
    }
    return values;
}

float roundToDataType(float value, DataType dataType) {
    switch (dataType) {
        case DataType::FP16:
            return __half2float(__float2half(value));
        case DataType::BF16:
            return __bfloat162float(__float2bfloat16(value));
        case DataType::FP32:
            return value;
        default:
            throw std::invalid_argument("Unsupported dtype in roundToDataType test helper.");
    }
}

vector<float> roundToDataType(const vector<float>& values, DataType dataType) {
    vector<float> rounded(values.size());
    for (uint64_t i = 0; i < values.size(); ++i)
        rounded[i] = roundToDataType(values[i], dataType);
    return rounded;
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
    const vector<float>& actual, const vector<float>& expected, float atol = 2e-2f, float rtol = 2e-2f, const string& what = "") {
    ASSERT_EQ(actual.size(), expected.size());
    for (uint64_t i = 0; i < actual.size(); ++i) {
        const float diff = fabs(actual[i] - expected[i]);
        const float tol = atol + rtol * fabs(expected[i]);
        EXPECT_LE(diff, tol) << what << " mismatch at index " << i << ": actual=" << actual[i] << ", expected=" << expected[i];
    }
}

vector<float> fullyConnectedReference(const vector<float>& input,
                                      const vector<float>& weights,
                                      const vector<float>& biases,
                                      uint64_t batchSize,
                                      uint64_t numInputFeatures,
                                      uint64_t numOutputFeatures,
                                      bool hasBias) {
    vector<float> output(batchSize * numOutputFeatures, 0.0f);
    for (uint64_t b = 0; b < batchSize; ++b) {
        for (uint64_t o = 0; o < numOutputFeatures; ++o) {
            float acc = hasBias ? biases[o] : 0.0f;
            for (uint64_t i = 0; i < numInputFeatures; ++i)
                acc += input[b * numInputFeatures + i] * weights[i * numOutputFeatures + o];
            output[b * numOutputFeatures + o] = acc;
        }
    }
    return output;
}

vector<float> fullyConnectedBackwardErrorReference(const vector<float>& errorInput,
                                                   const vector<float>& weights,
                                                   uint64_t batchSize,
                                                   uint64_t numInputFeatures,
                                                   uint64_t numOutputFeatures) {
    vector<float> errorOutput(batchSize * numInputFeatures, 0.0f);
    for (uint64_t b = 0; b < batchSize; ++b) {
        for (uint64_t i = 0; i < numInputFeatures; ++i) {
            float acc = 0.0f;
            for (uint64_t o = 0; o < numOutputFeatures; ++o)
                acc += errorInput[b * numOutputFeatures + o] * weights[i * numOutputFeatures + o];
            errorOutput[b * numInputFeatures + i] = acc;
        }
    }
    return errorOutput;
}

vector<float> fullyConnectedWeightGradReference(const vector<float>& input,
                                                const vector<float>& errorInput,
                                                uint64_t batchSize,
                                                uint64_t numInputFeatures,
                                                uint64_t numOutputFeatures) {
    vector<float> gradWeights(numInputFeatures * numOutputFeatures, 0.0f);
    for (uint64_t i = 0; i < numInputFeatures; ++i) {
        for (uint64_t o = 0; o < numOutputFeatures; ++o) {
            float acc = 0.0f;
            for (uint64_t b = 0; b < batchSize; ++b)
                acc += input[b * numInputFeatures + i] * errorInput[b * numOutputFeatures + o];
            gradWeights[i * numOutputFeatures + o] = acc;
        }
    }
    return gradWeights;
}

vector<float> fullyConnectedBiasGradReference(const vector<float>& errorInput, uint64_t batchSize, uint64_t numOutputFeatures) {
    vector<float> gradBiases(numOutputFeatures, 0.0f);
    for (uint64_t o = 0; o < numOutputFeatures; ++o) {
        float acc = 0.0f;
        for (uint64_t b = 0; b < batchSize; ++b)
            acc += errorInput[b * numOutputFeatures + o];
        gradBiases[o] = acc;
    }
    return gradBiases;
}



vector<float> sgdUpdatedReference(const vector<float>& initial, const vector<float>& rawGradient, uint64_t batchSize, float lr) {
    const float step = lr / static_cast<float>(batchSize);
    vector<float> updated(initial.size());
    for (uint64_t i = 0; i < initial.size(); ++i)
        updated[i] = initial[i] - step * rawGradient[i];
    return updated;
}

void setParameterTensor(const shared_ptr<Impl::PhysicalParameter>& parameter, const vector<float>& values, Stream& stream) {
    ASSERT_NE(parameter, nullptr);
    ASSERT_TRUE(parameter->getStorage().has_value());
    Impl::Tensor deviceTensor = parameter->getStorage().value();
    Impl::Tensor cpuTensor = deviceTensor.clone(cpuPlacement);
    writeCpuTensor(cpuTensor, values);
    deviceTensor.copyFromAsync(cpuTensor, stream);
}

struct PlacedFullyConnectedFixture {
    shared_ptr<Api::PlacedNetwork> placedNetwork;
    Impl::StampedNetwork* stampedNetwork = nullptr;
    shared_ptr<Impl::NetworkInput> physicalInput;
    shared_ptr<Impl::NetworkOutput> physicalOutput;
    shared_ptr<Impl::CustomLayer> physicalFc;
};

PlacedFullyConnectedFixture placeSingleFullyConnectedNetwork(Api::Network& network,
                                                             const Api::NetworkInput& apiInput,
                                                             const Api::NetworkOutput& apiOutput,
                                                             const Api::FullyConnected& apiFc,
                                                             uint32_t batchSize,
                                                             bool inferenceOnly) {
    PlacedFullyConnectedFixture fixture;
    fixture.placedNetwork = network.place(batchSize, inferenceOnly);
    EXPECT_NE(fixture.placedNetwork, nullptr);
    fixture.stampedNetwork = &fixture.placedNetwork->getStampedNetwork(0);

    fixture.physicalInput =
        dynamic_pointer_cast<Impl::NetworkInput>(fixture.stampedNetwork->getPhysicalLayerFromApiLayer(apiInput.getId()));
    fixture.physicalOutput =
        dynamic_pointer_cast<Impl::NetworkOutput>(fixture.stampedNetwork->getPhysicalLayerFromApiLayer(apiOutput.getId()));
    fixture.physicalFc = dynamic_pointer_cast<Impl::CustomLayer>(fixture.stampedNetwork->getPhysicalLayerFromApiLayer(apiFc.getId()));

    EXPECT_NE(fixture.physicalInput, nullptr);
    EXPECT_NE(fixture.physicalOutput, nullptr);
    EXPECT_NE(fixture.physicalFc, nullptr);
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

struct PlacedRaggedFullyConnectedFixture {
    shared_ptr<Api::PlacedNetwork> placedNetwork;
    Impl::StampedNetwork* stampedNetwork = nullptr;
    shared_ptr<Impl::NetworkInput> physicalValuesInput;
    shared_ptr<Impl::NetworkInput> physicalOffsetsInput;
    Impl::RowPartitionId rowPartitionId = 0;
    shared_ptr<Impl::NetworkOutput> physicalOutput;
    shared_ptr<Impl::RaggedFullyConnected> physicalFc;
};

PlacedRaggedFullyConnectedFixture placeSingleRaggedFullyConnectedNetwork(Api::Network& network,
                                                                         const Api::NetworkOutput& apiOutput,
                                                                         const Api::FullyConnected& apiFc,
                                                                         const string& raggedInputName,
                                                                         uint32_t batchSize,
                                                                         bool inferenceOnly) {
    PlacedRaggedFullyConnectedFixture fixture;
    fixture.placedNetwork = network.place(batchSize, inferenceOnly);
    EXPECT_NE(fixture.placedNetwork, nullptr);
    fixture.stampedNetwork = &fixture.placedNetwork->getStampedNetwork(0);
    fixture.physicalValuesInput = fixture.stampedNetwork->getNamedInput(raggedInputName + ".values");
    for (const Api::RaggedNetworkInputReference& inputReference : network.getExternalRaggedNetworkInputs()) {
        if (inputReference.name == raggedInputName) {
            fixture.rowPartitionId = inputReference.raggedTensor.getRowPartitionId();
            break;
        }
    }
    EXPECT_NE(fixture.rowPartitionId, 0u);
    fixture.physicalOffsetsInput = fixture.stampedNetwork->getManagedPartitionOffsetsInputForTest(fixture.rowPartitionId);
    fixture.physicalOutput =
        dynamic_pointer_cast<Impl::NetworkOutput>(fixture.stampedNetwork->getPhysicalLayerFromApiLayer(apiOutput.getId()));
    fixture.physicalFc =
        dynamic_pointer_cast<Impl::RaggedFullyConnected>(fixture.stampedNetwork->getPhysicalLayerFromApiLayer(apiFc.getId()));
    EXPECT_NE(fixture.physicalValuesInput, nullptr);
    EXPECT_NE(fixture.physicalOutput, nullptr);
    EXPECT_NE(fixture.physicalFc, nullptr);
    return fixture;
}

vector<float> runRaggedForward(PlacedRaggedFullyConnectedFixture& fixture,
                               Impl::Tensor& featureInHost,
                               uint64_t activeRows,
                               uint32_t logicalBatchSize,
                               uint64_t fullCapacityRows,
                               DataType offsetsDataType) {
    if (offsetsDataType != DataType::UINT32 && offsetsDataType != DataType::UINT64) {
        ADD_FAILURE() << "Unsupported offsets dtype for ragged FC test.";
        return {};
    }

    std::vector<uint64_t> hostOffsets(logicalBatchSize + 1, 0);
    for (uint32_t i = 0; i <= logicalBatchSize; ++i)
        hostOffsets[i] = (activeRows * i) / logicalBatchSize;

    const Impl::RowPartitionDescriptor descriptor(
        logicalBatchSize, fullCapacityRows, offsetsDataType);
    fixture.physicalValuesInput->forwardWithRowPartitionHostState(
        featureInHost,
        false,
        logicalBatchSize,
        descriptor,
        fixture.rowPartitionId,
        hostOffsets);
    if (fixture.physicalOffsetsInput != nullptr) {
        ThorTest::forwardManagedRowPartitionCarrierForTest(
            *fixture.physicalOffsetsInput, false, descriptor, logicalBatchSize, hostOffsets, fixture.rowPartitionId);
    }
    Event featureOutReadyEvent = fixture.physicalOutput->getOutputReadyEvent();
    featureOutReadyEvent.synchronize();
    return readCpuTensor(fixture.physicalOutput->getFeatureOutput().value());
}

struct FullyConnectedAdamPassReference {
    vector<float> featureOut;
    vector<float> errorOut;

    vector<float> weightsGrad;
    vector<float> weightsM;
    vector<float> weightsV;
    vector<float> weightsAfter;

    vector<float> biasesGrad;
    vector<float> biasesM;
    vector<float> biasesV;
    vector<float> biasesAfter;
};

vector<FullyConnectedAdamPassReference> computeFullyConnectedAdamReferenceSequence(const vector<vector<float>>& inputValuesByPass,
                                                                                   const vector<vector<float>>& errorInputValuesByPass,
                                                                                   const vector<float>& initialWeightValues,
                                                                                   const vector<float>& initialBiasValues,
                                                                                   uint64_t batchSize,
                                                                                   uint64_t numInputFeatures,
                                                                                   uint64_t numOutputFeatures,
                                                                                   bool hasBias,
                                                                                   float alpha,
                                                                                   float beta1,
                                                                                   float beta2,
                                                                                   float epsilon) {
    EXPECT_EQ(inputValuesByPass.size(), errorInputValuesByPass.size());

    vector<FullyConnectedAdamPassReference> refs;
    refs.reserve(inputValuesByPass.size());

    vector<float> weights = initialWeightValues;
    vector<float> weightsM(weights.size(), 0.0f);
    vector<float> weightsV(weights.size(), 0.0f);

    vector<float> biases = initialBiasValues;
    vector<float> biasesM(hasBias ? biases.size() : 0, 0.0f);
    vector<float> biasesV(hasBias ? biases.size() : 0, 0.0f);

    const float scale = 1.0f / static_cast<float>(batchSize);

    for (uint64_t pass = 0; pass < inputValuesByPass.size(); ++pass) {
        FullyConnectedAdamPassReference ref;

        ref.featureOut =
            fullyConnectedReference(inputValuesByPass[pass], weights, biases, batchSize, numInputFeatures, numOutputFeatures, hasBias);

        ref.errorOut =
            fullyConnectedBackwardErrorReference(errorInputValuesByPass[pass], weights, batchSize, numInputFeatures, numOutputFeatures);

        ref.weightsGrad = fullyConnectedWeightGradReference(
            inputValuesByPass[pass], errorInputValuesByPass[pass], batchSize, numInputFeatures, numOutputFeatures);

        const uint64_t t = pass + 1;
        const double alphaT64 =
            static_cast<double>(alpha) * sqrt(1.0 - pow(static_cast<double>(beta2), t)) / (1.0 - pow(static_cast<double>(beta1), t));
        const float alphaT = static_cast<float>(alphaT64);

        ref.weightsM.resize(weights.size());
        ref.weightsV.resize(weights.size());
        ref.weightsAfter.resize(weights.size());

        for (uint64_t i = 0; i < weights.size(); ++i) {
            const float g = ref.weightsGrad[i] * scale;

            weightsM[i] = beta1 * weightsM[i] + (1.0f - beta1) * g;
            weightsV[i] = beta2 * weightsV[i] + (1.0f - beta2) * g * g;
            weights[i] = weights[i] - alphaT * weightsM[i] / (sqrt(weightsV[i]) + epsilon);

            ref.weightsM[i] = weightsM[i];
            ref.weightsV[i] = weightsV[i];
            ref.weightsAfter[i] = weights[i];
        }

        if (hasBias) {
            ref.biasesGrad = fullyConnectedBiasGradReference(errorInputValuesByPass[pass], batchSize, numOutputFeatures);

            ref.biasesM.resize(biases.size());
            ref.biasesV.resize(biases.size());
            ref.biasesAfter.resize(biases.size());

            for (uint64_t i = 0; i < biases.size(); ++i) {
                const float g = ref.biasesGrad[i] * scale;

                biasesM[i] = beta1 * biasesM[i] + (1.0f - beta1) * g;
                biasesV[i] = beta2 * biasesV[i] + (1.0f - beta2) * g * g;
                biases[i] = biases[i] - alphaT * biasesM[i] / (sqrt(biasesV[i]) + epsilon);

                ref.biasesM[i] = biasesM[i];
                ref.biasesV[i] = biasesV[i];
                ref.biasesAfter[i] = biases[i];
            }
        }

        refs.push_back(std::move(ref));
    }

    return refs;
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

float geluReference(float x) { return 0.5f * x * (1.0f + std::erf(x / std::sqrt(2.0f))); }

vector<float> applyGeluThenTestEpilogue(const vector<float>& values) {
    vector<float> out(values.size());
    for (uint64_t i = 0; i < values.size(); ++i)
        out[i] = 2.0f * geluReference(values[i]) + 1.0f;
    return out;
}

}  // namespace

TEST(FullyConnectedApi, RaggedMemoryAccountingCountsPackedBatchCapacityExactlyOnce) {
    constexpr uint64_t sequenceCapacity = 819;
    constexpr uint64_t inputFeatures = 48;
    constexpr uint64_t outputFeatures = 80;
    constexpr uint32_t batch32 = 32;
    constexpr uint32_t batch64 = 64;

    auto buildRaggedFc = [=](Api::Network& network, uint32_t batchSize) {
        Api::RaggedTensor input = Api::RaggedNetworkInput::Builder()
                                 .network(network)
                                 .name("tokens")
                                 .valuesDataType(DataType::FP32)
                                 .offsetsDataType(DataType::UINT32)
                                 .trailingDimensions({inputFeatures})
                                 .maxValuesPerRow(sequenceCapacity)
                                 .build();
        return Api::FullyConnected::Builder()
            .network(network)
            .featureInput(input)
            .numOutputFeatures(outputFeatures)
            .weightsDataType(DataType::FP32)
            .computeDataType(DataType::FP32)
            .outputDataType(DataType::FP32)
            .noActivation()
            .build();
    };

    Api::Network network32("ragged_fc_memory_batch_32");
    Api::Network network64("ragged_fc_memory_batch_64");
    Api::FullyConnected fc32 = buildRaggedFc(network32, batch32);
    Api::FullyConnected fc64 = buildRaggedFc(network64, batch64);

    ASSERT_TRUE(fc32.getRaggedFeatureOutput().has_value());
    ASSERT_TRUE(fc64.getRaggedFeatureOutput().has_value());
    const Api::Tensor output32 = fc32.getRaggedFeatureOutput()->getValues();
    const Api::Tensor output64 = fc64.getRaggedFeatureOutput()->getValues();
    const uint64_t outputBytes32 = output32.getTotalSizeInBytes();
    const uint64_t outputBytes64 = output64.getTotalSizeInBytes();

    EXPECT_EQ(outputBytes32, sequenceCapacity * outputFeatures * sizeof(float));
    EXPECT_EQ(outputBytes64, outputBytes32);
    // Logical output shapes never contain placement B. Physical allocation
    // accounts for the packed B*M capacity exactly once.
    EXPECT_EQ(fc32.getOutputTensorBytes(batch32), batch32 * outputBytes32);
    EXPECT_EQ(fc64.getOutputTensorBytes(batch64), batch64 * outputBytes64);
    EXPECT_EQ(fc64.getOutputTensorBytes(batch64), 2 * fc32.getOutputTensorBytes(batch32));

    EXPECT_EQ(fc32.getNonFirstInstanceMemRequirementInBytes(batch32, gpuPlacement), batch32 * outputBytes32);
    EXPECT_EQ(fc64.getNonFirstInstanceMemRequirementInBytes(batch64, gpuPlacement), batch64 * outputBytes64);
    EXPECT_EQ(fc64.getNonFirstInstanceMemRequirementInBytes(batch64, gpuPlacement),
              2 * fc32.getNonFirstInstanceMemRequirementInBytes(batch32, gpuPlacement));

    ASSERT_EQ(fc32.getParameterBytes(), fc64.getParameterBytes());
    EXPECT_EQ(fc32.getFirstInstanceMemRequirementInBytes(batch32, gpuPlacement),
              batch32 * outputBytes32 + fc32.getParameterBytes());
    EXPECT_EQ(fc64.getFirstInstanceMemRequirementInBytes(batch64, gpuPlacement),
              batch64 * outputBytes64 + fc64.getParameterBytes());
}

TEST(FullyConnectedApi, DenseMemoryAccountingStillAppliesLogicalBatchExactlyOnce) {
    constexpr uint64_t inputFeatures = 48;
    constexpr uint64_t outputFeatures = 80;

    Api::Network network("dense_fc_memory_accounting");
    Api::NetworkInput input = Api::NetworkInput::Builder()
                             .network(network)
                             .name("features")
                             .dimensions({inputFeatures})
                             .dataType(DataType::FP32)
                             .build();
    Api::FullyConnected fc = Api::FullyConnected::Builder()
                            .network(network)
                            .featureInput(input.getFeatureOutput().value())
                            .numOutputFeatures(outputFeatures)
                            .weightsDataType(DataType::FP32)
                            .computeDataType(DataType::FP32)
                            .outputDataType(DataType::FP32)
                            .noActivation()
                            .build();

    const Api::Tensor output = fc.getFeatureOutput().value();
    const uint64_t oneExampleBytes = output.getTotalSizeInBytes();
    EXPECT_FALSE(fc.outputTensorDimensionsIncludeBatch(output));
    EXPECT_EQ(fc.getOutputTensorBytes(32), 32 * oneExampleBytes);
    EXPECT_EQ(fc.getOutputTensorBytes(64), 64 * oneExampleBytes);
    EXPECT_EQ(fc.getNonFirstInstanceMemRequirementInBytes(32, gpuPlacement), 32 * oneExampleBytes);
    EXPECT_EQ(fc.getNonFirstInstanceMemRequirementInBytes(64, gpuPlacement), 64 * oneExampleBytes);
}

TEST(FullyConnectedApi, RaggedBuilderPreservesRowPartitionAndUsesTokenWiseOutputShape) {
    Api::Network network("ragged_fc_builder_preserves_partition");
    Api::RaggedTensor input = Api::RaggedNetworkInput::Builder()
                                  .network(network)
                                  .name("tokens")
                                  .valuesDataType(DataType::FP32)
                                  .offsetsDataType(DataType::UINT32)
                                  .trailingDimensions({4})
                                  
                                  .maxValuesPerRow(17)
                                  
                                  .build();

    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(network)
                                 .featureInput(input)
                                 .numOutputFeatures(3)
                                 .hasBias(true)
                                 .weightsDataType(DataType::FP32)
                                 .computeDataType(DataType::FP32)
                                 .outputDataType(DataType::FP32)
                                 .noActivation()
                                 .build();

    ASSERT_TRUE(fc.getUseRagged());
    ASSERT_TRUE(fc.getRaggedFeatureInput().has_value());
    ASSERT_TRUE(fc.getRaggedFeatureOutput().has_value());
    EXPECT_EQ(fc.getRaggedFeatureInput()->getValues(), input.getValues());
    EXPECT_EQ(fc.getRaggedFeatureOutput()->getRowPartitionToken(), input.getRowPartitionToken());
    ASSERT_TRUE(fc.getRaggedFeatureOutput()->hasMaxValuesPerRow());
    EXPECT_EQ(fc.getRaggedFeatureOutput()->getMaxValuesPerRow(), 17u);
    EXPECT_EQ(fc.getRaggedFeatureOutput()->getValuesDimensions(), (vector<uint64_t>{17, 3}));
    ASSERT_EQ(fc.getFeatureInputs().size(), 2u);
    EXPECT_EQ(fc.getFeatureInputs()[0], input.getValues());
    EXPECT_EQ(fc.getFeatureInputs()[1], input.getRowPartitionToken());
    EXPECT_TRUE(fc.mustConnectAllInputsToDriveOutput());
    EXPECT_EQ(fc.getConnectionType(input.getValues()), 0);
    EXPECT_EQ(fc.getConnectionType(input.getRowPartitionToken()), 1);
    EXPECT_EQ(fc.getConnectionType(fc.getRaggedFeatureOutput()->getValues()), 0);
    fc.resetGraphTraversalState();

    const auto architecture = fc.architectureJson();
    EXPECT_TRUE(architecture.at("use_ragged").get<bool>());
    EXPECT_FALSE(architecture.contains("ragged_inputs"));
    EXPECT_FALSE(architecture.contains("ragged_outputs"));
    ASSERT_EQ(architecture.at("row_partitions").size(), 1u);
    EXPECT_EQ(architecture.at("row_partitions").at(0).at("id").get<uint64_t>(), input.getRowPartitionToken().getId());
    EXPECT_EQ(architecture.at("application_row_partitions"), nlohmann::json::array({0}));
    EXPECT_EQ(architecture.at("inputs").at(0).at("dimensions").at(0).get<uint64_t>(), 17u);
    EXPECT_EQ(architecture.at("outputs").at(0).at("dimensions").at(0).get<uint64_t>(), 17u);
}

TEST(FullyConnectedApi, RaggedMultipleApplicationsExposeIndependentStructuralOffsetsPorts) {
    Api::Network network("ragged_fc_multiple_structural_ports");
    Api::RaggedTensor input0 = Api::RaggedNetworkInput::Builder()
                                   .network(network)
                                   .name("tokens0")
                                   .valuesDataType(DataType::FP32)
                                   .offsetsDataType(DataType::UINT32)
                                   .trailingDimensions({4})
                                   .maxValuesPerRow(33)
                                   .build();
    Api::RaggedTensor input1 = Api::RaggedNetworkInput::Builder()
                                   .network(network)
                                   .name("tokens1")
                                   .valuesDataType(DataType::FP32)
                                   .offsetsDataType(DataType::UINT32)
                                   .trailingDimensions({4})
                                   .maxValuesPerRow(33)
                                   .build();

    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(network)
                                 .featureInput(input0)
                                 .featureInput(input1)
                                 .numOutputFeatures(3)
                                 .hasBias(false)
                                 .weightsDataType(DataType::FP32)
                                 .computeDataType(DataType::FP32)
                                 .outputDataType(DataType::FP32)
                                 .noActivation()
                                 .build();

    // Both logical applications are owned by one FC and one shared weight parameter.
    ASSERT_EQ(fc.getParameters().size(), 1u);
    EXPECT_FALSE(input0.sharesPartitionWith(input1));
    ASSERT_TRUE(fc.getRaggedFeatureOutput(0).has_value());
    ASSERT_TRUE(fc.getRaggedFeatureOutput(1).has_value());
    EXPECT_TRUE(fc.getRaggedFeatureOutput(0)->sharesPartitionWith(input0));
    EXPECT_TRUE(fc.getRaggedFeatureOutput(1)->sharesPartitionWith(input1));
    EXPECT_FALSE(fc.getRaggedFeatureOutput(0)->sharesPartitionWith(input1));
    EXPECT_EQ(fc.getRaggedFeatureOutput(0)->getValues().getDimensions(),
              (vector<uint64_t>{33, 3}));
    EXPECT_EQ(fc.getRaggedFeatureOutput(1)->getValues().getDimensions(),
              (vector<uint64_t>{33, 3}));

    ASSERT_EQ(fc.getFeatureInputs().size(), 4u);
    EXPECT_EQ(fc.getFeatureInputs()[0], input0.getValues());
    EXPECT_EQ(fc.getFeatureInputs()[1], input0.getRowPartitionToken());
    EXPECT_EQ(fc.getFeatureInputs()[2], input1.getValues());
    EXPECT_EQ(fc.getFeatureInputs()[3], input1.getRowPartitionToken());
    EXPECT_EQ(fc.getConnectionType(input0.getValues()), 0);
    EXPECT_EQ(fc.getConnectionType(input0.getRowPartitionToken()), 1);
    EXPECT_EQ(fc.getConnectionType(input1.getValues()), 2);
    EXPECT_EQ(fc.getConnectionType(input1.getRowPartitionToken()), 3);
    EXPECT_EQ(fc.getConnectionType(fc.getRaggedFeatureOutput(0)->getValues()), 0);
    EXPECT_EQ(fc.getConnectionType(fc.getRaggedFeatureOutput(1)->getValues()), 1);

    fc.resetGraphTraversalState();
    fc.informThatInputConnectionMade(input0.getValues());
    EXPECT_TRUE(fc.getOutputsFromInput(input0.getValues()).empty());
    fc.informThatInputConnectionMade(input1.getValues());
    EXPECT_TRUE(fc.getOutputsFromInput(input1.getValues()).empty());
    fc.informThatInputConnectionMade(input0.getRowPartitionToken());
    const vector<Api::Tensor> firstReady = fc.getOutputsFromInput(input0.getRowPartitionToken());
    ASSERT_EQ(firstReady.size(), 1u);
    EXPECT_EQ(firstReady[0], fc.getRaggedFeatureOutput(0)->getValues());
    fc.informThatInputConnectionMade(input1.getRowPartitionToken());
    const vector<Api::Tensor> secondReady = fc.getOutputsFromInput(input1.getRowPartitionToken());
    ASSERT_EQ(secondReady.size(), 1u);
    EXPECT_EQ(secondReady[0], fc.getRaggedFeatureOutput(1)->getValues());
}

TEST(FullyConnectedApi, MultipleApplicationsAllowDistinctMAndRequireMatchingOffsetsDtype) {
    Api::Network network("neutral_fc_multi_geometry_validation");
    auto input = [&](const string& name, uint64_t m, DataType offsetsDtype) {
        return Api::RaggedNetworkInput::Builder()
            .network(network)
            .name(name)
            .valuesDataType(DataType::FP32)
            .offsetsDataType(offsetsDtype)
            .trailingDimensions({4})
            .maxValuesPerRow(m)
            .build();
    };
    const Api::RaggedTensor first = input("first", 5, DataType::UINT32);
    const Api::RaggedTensor differentM = input("different_m", 6, DataType::UINT32);
    const Api::RaggedTensor differentOffsetsDtype = input("different_offsets", 5, DataType::UINT64);

    // Independent semantic M values are permitted while sharing one projection.
    const Api::FullyConnected fc = Api::FullyConnected::Builder()
        .network(network)
        .featureInput(first)
        .featureInput(differentM)
        .numOutputFeatures(3)
        .hasBias(false)
        .weightsDataType(DataType::FP32)
        .computeDataType(DataType::FP32)
        .outputDataType(DataType::FP32)
        .noActivation()
        .build();
    ASSERT_EQ(fc.getParameters().size(), 1u);
    ASSERT_TRUE(fc.getRaggedFeatureOutput(0).has_value());
    ASSERT_TRUE(fc.getRaggedFeatureOutput(1).has_value());
    EXPECT_EQ(fc.getRaggedFeatureOutput(0)->getValuesDimensions(),
              (vector<uint64_t>{5, 3}));
    EXPECT_EQ(fc.getRaggedFeatureOutput(1)->getValuesDimensions(),
              (vector<uint64_t>{6, 3}));
    EXPECT_TRUE(fc.getRaggedFeatureOutput(0)->sharesPartitionWith(first));
    EXPECT_TRUE(fc.getRaggedFeatureOutput(1)->sharesPartitionWith(differentM));
    EXPECT_FALSE(fc.getRaggedFeatureOutput(0)->sharesPartitionWith(differentM));
    EXPECT_EQ(fc.architectureJson().at("version"), "1.0.0");

    // Different M is valid, but applications still require compatible partition
    // offset dtypes for their shared physical projection implementation.
    EXPECT_ANY_THROW((Api::FullyConnected::Builder()
                          .network(network)
                          .featureInput(first)
                          .featureInput(differentOffsetsDtype)));
}

TEST(FullyConnectedApi, RaggedBuilderUsesRegularDefaultActivationPattern) {
    Api::Network network("ragged_fc_default_activation");
    Api::RaggedTensor input = Api::RaggedNetworkInput::Builder()
                                  .network(network)
                                  .name("tokens")
                                  .valuesDataType(DataType::FP32)
                                  .trailingDimensions({4})
                                  .maxValuesPerRow(17).build();
    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(network)
                                 .featureInput(input)
                                 .numOutputFeatures(3)
                                 .hasBias(false)
                                 .weightsDataType(DataType::FP32)
                                 .computeDataType(DataType::FP32)
                                 .outputDataType(DataType::FP32)
                                 .build();
    ASSERT_TRUE(fc.getRaggedFeatureOutput().has_value());
    EXPECT_FALSE(fc.architectureJson().at("activation").is_null());
}

TEST(FullyConnectedApi, RaggedArchitectureSaveLoadRoundTripPreservesRowPartition) {
    const std::string networkName = "ragged_fc_arch_round_trip";
    std::filesystem::path archiveDir = makeUniqueTestArchiveDir(networkName);

    try {
        Api::Network network(networkName);
        Api::RaggedTensor input = Api::RaggedNetworkInput::Builder()
                                      .network(network)
                                      .name("tokens")
                                      .valuesDataType(DataType::FP32)
                                      .offsetsDataType(DataType::UINT64)
                                      .trailingDimensions({4})
                                      
                                      .maxValuesPerRow(17)
                                      
                                      .build();
        Api::FullyConnected fc = Api::FullyConnected::Builder()
                                     .network(network)
                                     .featureInput(input)
                                     .numOutputFeatures(3)
                                     .hasBias(true)
                                     .weightsDataType(DataType::FP32)
                                     .computeDataType(DataType::FP32)
                                     .outputDataType(DataType::FP32)
                                     .noActivation()
                                     .build();
        Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                        .network(network)
                                        .name("output")
                                        .inputTensor(fc.getRaggedFeatureOutput()->getValues())
                                        .dataType(DataType::FP32)
                                        .build();
        (void)output;

        network.save(archiveDir.string(), true);

        Api::Network loadedNetwork(networkName);
        loadedNetwork.load(archiveDir.string());
        std::shared_ptr<Api::FullyConnected> loadedFc = findOnlyLayerOfType<Api::FullyConnected>(loadedNetwork);
        ASSERT_NE(loadedFc, nullptr);
        ASSERT_TRUE(loadedFc->getUseRagged());
        ASSERT_TRUE(loadedFc->getRaggedFeatureInput().has_value());
        ASSERT_TRUE(loadedFc->getRaggedFeatureOutput().has_value());
        EXPECT_EQ(loadedFc->getRaggedFeatureInput()->getValuesDimensions().front(), 17u);
        EXPECT_EQ(loadedFc->getRaggedFeatureInput()->getOffsetsDimensions(), (vector<uint64_t>{1}));
        ASSERT_TRUE(loadedFc->getRaggedFeatureInput()->hasMaxValuesPerRow());
        EXPECT_EQ(loadedFc->getRaggedFeatureInput()->getMaxValuesPerRow(), 17u);
        EXPECT_EQ(loadedFc->getRaggedFeatureInput()->getOffsetsDataType(), DataType::UINT64);
        EXPECT_EQ(loadedFc->getRaggedFeatureOutput()->getValuesDimensions(), (vector<uint64_t>{17, 3}));
        ASSERT_TRUE(loadedFc->getRaggedFeatureOutput()->hasMaxValuesPerRow());
        EXPECT_EQ(loadedFc->getRaggedFeatureOutput()->getMaxValuesPerRow(), 17u);
        EXPECT_EQ(loadedFc->getRaggedFeatureOutput()->getRowPartitionToken(), loadedFc->getRaggedFeatureInput()->getRowPartitionToken());
        const auto loadedArchitecture = loadedFc->architectureJson();
        EXPECT_TRUE(loadedArchitecture.at("use_ragged").get<bool>());
        EXPECT_EQ(loadedArchitecture.at("inputs").at(0).at("dimensions").at(0).get<uint64_t>(), 17u);
        EXPECT_EQ(loadedArchitecture.at("outputs").at(0).at("dimensions").at(0).get<uint64_t>(), 17u);
        EXPECT_EQ(loadedArchitecture.at("row_partitions").size(), 1u);
    } catch (...) {
        std::filesystem::remove_all(archiveDir);
        throw;
    }
    std::filesystem::remove_all(archiveDir);
}

TEST(FullyConnectedApi, RaggedDropOutToFcLeavesInactiveCapacityToTheFcConsumer) {
    constexpr uint32_t logicalBatchSize = 2;
    constexpr uint64_t fullRows = 100;
    constexpr uint64_t activeRows = 9;
    constexpr uint64_t inputFeatures = 4;
    constexpr uint64_t outputFeatures = 3;

    Api::Network network("ragged_dropout_to_fc_consumer_responsibility");
    Api::RaggedTensor input = Api::RaggedNetworkInput::Builder()
                                  .network(network)
                                  .name("tokens")
                                  .valuesDataType(DataType::FP32)
                                  .offsetsDataType(DataType::UINT32)
                                  .trailingDimensions({inputFeatures})
                                  .maxValuesPerRow(50).build();
    Api::DropOut dropOut =
        Api::DropOut::Builder().network(network).featureInput(input).dropProportion(0.5f).build();
    ASSERT_TRUE(dropOut.getRaggedFeatureOutput().has_value());
    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(network)
                                 .featureInput(dropOut.getRaggedFeatureOutput().value())
                                 .numOutputFeatures(outputFeatures)
                                 .hasBias(false)
                                 .weightsDataType(DataType::FP32)
                                 .computeDataType(DataType::FP32)
                                 .outputDataType(DataType::FP32)
                                 .noActivation()
                                 .build();
    ASSERT_TRUE(fc.getRaggedFeatureOutput().has_value());
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(fc.getRaggedFeatureOutput()->getValues())
                                    .dataType(DataType::FP32)
                                    .build();

    shared_ptr<Api::PlacedNetwork> placed =
        network.place(logicalBatchSize, /*inferenceOnly=*/true);
    ASSERT_NE(placed, nullptr);
    Impl::StampedNetwork& stamped = placed->getStampedNetwork(0);
    auto physicalValuesInput = stamped.getNamedInput("tokens.values");
    auto physicalOffsetsInput = stamped.getManagedPartitionOffsetsInputForTest(input.getRowPartitionId());
    auto physicalDropOut =
        dynamic_pointer_cast<Impl::DropOut>(stamped.getPhysicalLayerFromApiLayer(dropOut.getId()));
    auto physicalFc =
        dynamic_pointer_cast<Impl::RaggedFullyConnected>(stamped.getPhysicalLayerFromApiLayer(fc.getId()));
    auto physicalOutput =
        dynamic_pointer_cast<Impl::NetworkOutput>(stamped.getPhysicalLayerFromApiLayer(output.getId()));
    ASSERT_NE(physicalValuesInput, nullptr);
    EXPECT_EQ(physicalOffsetsInput, nullptr)
        << "HOST_EXTENT-only DropOut -> FullyConnected must not materialize full device offsets";
    ASSERT_NE(physicalDropOut, nullptr);
    ASSERT_NE(physicalFc, nullptr);
    ASSERT_NE(physicalOutput, nullptr);
    ASSERT_TRUE(physicalDropOut->getFeatureInput().has_value());
    ASSERT_TRUE(physicalDropOut->getFeatureOutput().has_value());
    EXPECT_EQ(physicalDropOut->getFeatureInput().value(), physicalDropOut->getFeatureOutput().value())
        << "inference DropOut should be an identity alias and must not canonicalize ragged capacity";

    vector<float> values(fullRows * inputFeatures, 0.0f);
    for (uint64_t row = 0; row < activeRows; ++row) {
        for (uint64_t col = 0; col < inputFeatures; ++col) {
            values[row * inputFeatures + col] = 0.05f * static_cast<float>(1 + row * inputFeatures + col);
        }
    }
    ThorTest::poisonInactiveRows(values, activeRows, inputFeatures, ThorTest::RaggedInactivePoison::NaN);
    Impl::Tensor valuesHost(cpuPlacement, Impl::TensorDescriptor(DataType::FP32, {fullRows, inputFeatures}));
    writeCpuTensor(valuesHost, values);
    Impl::Tensor offsetsHost(cpuPlacement, Impl::TensorDescriptor(DataType::UINT32, {logicalBatchSize + 1}));
    offsetsHost.getMemPtr<uint32_t>()[0] = 0;
    offsetsHost.getMemPtr<uint32_t>()[1] = 4;
    offsetsHost.getMemPtr<uint32_t>()[2] = static_cast<uint32_t>(activeRows);

    physicalValuesInput->forwardWithRowPartitionHostState(
        valuesHost,
        /*validationPass=*/false,
        logicalBatchSize,
        Impl::RowPartitionDescriptor(logicalBatchSize, fullRows, DataType::UINT32),
        input.getRowPartitionId(),
        std::vector<uint64_t>{0, 4, activeRows});
    physicalOutput->getOutputReadyEvent().synchronize();

    const uint64_t selectedRows = Impl::chooseRaggedMatmulCapacityBucket(
        activeRows, Impl::makeRaggedMatmulCapacityBuckets(fullRows));
    ASSERT_EQ(selectedRows, 16u);
    ASSERT_FALSE(physicalFc->getFeatureInputs().empty());
    ASSERT_TRUE(physicalFc->getFeatureInputs()[0].has_value());
    Stream stream = physicalFc->getStreams()[0];
    const vector<float> consumed =
        readCpuTensor(copyTensorToCpu(physicalFc->getFeatureInputs()[0].value(), stream));
    for (uint64_t row = activeRows; row < selectedRows; ++row) {
        for (uint64_t col = 0; col < inputFeatures; ++col) {
            EXPECT_EQ(consumed[row * inputFeatures + col], 0.0f)
                << "FC did not sanitize the exact bucket slack it physically reads";
        }
    }
    for (uint64_t row = selectedRows; row < fullRows; ++row) {
        for (uint64_t col = 0; col < inputFeatures; ++col) {
            EXPECT_TRUE(std::isnan(consumed[row * inputFeatures + col]))
                << "DropOut or FC canonicalized storage beyond the selected FC bucket";
        }
    }
}

TEST(FullyConnectedApi, RaggedForwardBackwardSanitizesOnlySelectedConsumerBucketSlack) {
    constexpr uint32_t logicalBatchSize = 2;
    constexpr uint64_t fullRows = 66;
    constexpr uint64_t inputFeatures = 3;
    constexpr uint64_t outputFeatures = 2;
    const DataType dataType = DataType::FP32;

    Api::Network network("ragged_fc_forward_backward_bucketed");
    Api::RaggedTensor networkInput = Api::RaggedNetworkInput::Builder()
                                         .network(network)
                                         .name("tokens")
                                         .valuesDataType(dataType)
                                         .offsetsDataType(DataType::UINT32)
                                         .trailingDimensions({inputFeatures})
                                         .maxValuesPerRow(33).build();
    Api::GradientRivet inputRivet =
        Api::GradientRivet::Builder().network(network).tensor(networkInput.getValues()).build();
    Api::RaggedTensor raggedInput = networkInput.withValues(inputRivet.getFeatureOutput().value());
    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(network)
                                 .featureInput(raggedInput)
                                 .numOutputFeatures(outputFeatures)
                                 .hasBias(true)
                                 .weightsDataType(dataType)
                                 .computeDataType(DataType::FP32)
                                 .outputDataType(dataType)
                                 .noActivation()
                                 .build();
    ASSERT_TRUE(fc.getRaggedFeatureOutput().has_value());
    Api::GradientRivet outputRivet =
        Api::GradientRivet::Builder().network(network).tensor(fc.getRaggedFeatureOutput()->getValues()).build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(outputRivet.getFeatureOutput().value())
                                    .dataType(dataType)
                                    .build();
    shared_ptr<Api::Sgd> sgd = Api::Sgd::Builder()
                                   .network(network)
                                   .initialLearningRate(0.001f)
                                   .decay(0.0f)
                                   .momentum(0.0f)
                                   .build();
    (void)sgd;

    PlacedRaggedFullyConnectedFixture fixture =
        placeSingleRaggedFullyConnectedNetwork(network, output, fc, "tokens", logicalBatchSize, false);
    const vector<uint64_t> capacityBuckets = Impl::makeRaggedMatmulCapacityBuckets(fullRows);
    auto selectedCapacityRows = [&](uint64_t activeRows) {
        return Impl::chooseRaggedMatmulCapacityBucket(activeRows, capacityBuckets);
    };
    ASSERT_EQ(selectedCapacityRows(7), 8u);
    ASSERT_EQ(selectedCapacityRows(9), 16u);
    ASSERT_EQ(selectedCapacityRows(31), 32u);
    ASSERT_EQ(selectedCapacityRows(33), 64u);
    ASSERT_EQ(selectedCapacityRows(fullRows), fullRows);

    const vector<float> weights = {0.5f, -0.25f, 1.0f, 0.75f, -0.5f, 0.125f};
    const vector<float> biases = {0.2f, -0.3f};
    Stream stream = fixture.physicalFc->getStreams()[0];
    ASSERT_TRUE(fixture.physicalFc->getGradientUpdateStream().has_value());
    Stream gradientStream = fixture.physicalFc->getGradientUpdateStream().value();

    constexpr float learningRate = 0.001f;
    const float sgdStep =
        learningRate / static_cast<float>(logicalBatchSize);

    for (const uint64_t activeRows : vector<uint64_t>{7, 9, 31, 33, fullRows}) {
        SCOPED_TRACE("activeRows=" + std::to_string(activeRows));
        setParameterTensor(fixture.physicalFc->getParameter("weights"), weights, stream);
        setParameterTensor(fixture.physicalFc->getParameter("biases"), biases, stream);
        stream.synchronize();

        vector<float> inputValues(fullRows * inputFeatures, 0.0f);
        for (uint64_t row = 0; row < activeRows; ++row) {
            for (uint64_t col = 0; col < inputFeatures; ++col) {
                inputValues[row * inputFeatures + col] =
                    static_cast<float>(static_cast<int>(row % 7) - 3) * 0.1f + static_cast<float>(col) * 0.25f;
            }
        }
        ThorTest::poisonInactiveRows(
            inputValues, activeRows, inputFeatures, ThorTest::RaggedInactivePoison::NaN);
        const vector<float> validInput(inputValues.begin(), inputValues.begin() + activeRows * inputFeatures);
        Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(dataType, {fullRows, inputFeatures}));
        writeCpuTensor(featureInHost, inputValues);

        const uint64_t selectedRows = selectedCapacityRows(activeRows);
        ASSERT_GT(fixture.physicalFc->getFeatureOutputs().size(), 0u);
        ASSERT_TRUE(fixture.physicalFc->getFeatureOutputs()[0].has_value());
        Impl::Tensor fcFeatureOutput = fixture.physicalFc->getFeatureOutputs()[0].value();
        Impl::Tensor poisonedFeatureOutputHost = fcFeatureOutput.clone(cpuPlacement);
        writeCpuTensor(poisonedFeatureOutputHost,
                       vector<float>(fullRows * outputFeatures, std::numeric_limits<float>::quiet_NaN()));
        fcFeatureOutput.copyFromAsync(poisonedFeatureOutputHost, stream);

        const vector<float> actualForward = runRaggedForward(
            fixture, featureInHost, activeRows, logicalBatchSize, fullRows, DataType::UINT32);
        const vector<float> expectedForward =
            fullyConnectedReference(validInput, weights, biases, activeRows, inputFeatures, outputFeatures, true);
        expectAllClose(vector<float>(actualForward.begin(), actualForward.begin() + activeRows * outputFeatures),
                       expectedForward,
                       2e-4f,
                       2e-4f,
                       "ragged feature out");

        // The bucketed forward MATMUL is the consumer. It may mutate precisely the
        // rows it will over-read, but it must not canonicalize storage beyond the
        // selected physical bucket.
        ASSERT_GE(fixture.physicalFc->getFeatureInputs().size(), 1u);
        ASSERT_TRUE(fixture.physicalFc->getFeatureInputs()[0].has_value());
        const vector<float> consumedInput = readCpuTensor(
            copyTensorToCpu(fixture.physicalFc->getFeatureInputs()[0].value(), stream));
        for (uint64_t row = activeRows; row < selectedRows; ++row) {
            for (uint64_t col = 0; col < inputFeatures; ++col) {
                EXPECT_EQ(consumedInput[row * inputFeatures + col], 0.0f)
                    << "forward bucket slack was not sanitized";
            }
        }
        for (uint64_t row = selectedRows; row < fullRows; ++row) {
            for (uint64_t col = 0; col < inputFeatures; ++col) {
                EXPECT_TRUE(std::isnan(consumedInput[row * inputFeatures + col]))
                    << "forward consumer touched storage beyond its selected bucket";
            }
        }
        // The bucketed producer should write only the selected physical bucket.
        // Preserve poison beyond it as a performance invariant: a full-capacity
        // output materialization would turn a small ragged bucket into O(capacity)
        // memory traffic even though those rows are not part of this execution.
        for (uint64_t row = selectedRows; row < fullRows; ++row) {
            for (uint64_t col = 0; col < outputFeatures; ++col) {
                EXPECT_TRUE(std::isnan(actualForward[row * outputFeatures + col]))
                    << "ragged FC producer canonicalized storage beyond the selected bucket";
            }
        }

        ASSERT_GT(fixture.physicalFc->getErrorInputs().size(), 0u);
        ASSERT_TRUE(fixture.physicalFc->getErrorInputs()[0].has_value());
        ASSERT_GT(fixture.physicalFc->getErrorOutputs().size(), 0u);
        ASSERT_TRUE(fixture.physicalFc->getErrorOutputs()[0].has_value());

        vector<float> dYValues(fullRows * outputFeatures, 0.0f);
        for (uint64_t row = 0; row < activeRows; ++row) {
            for (uint64_t col = 0; col < outputFeatures; ++col) {
                dYValues[row * outputFeatures + col] =
                    static_cast<float>(static_cast<int>((row + 2 * col) % 9) - 4) * 0.2f;
            }
        }
        ThorTest::poisonInactiveRows(
            dYValues, activeRows, outputFeatures, ThorTest::RaggedInactivePoison::NaN);
        const vector<float> validDY(dYValues.begin(), dYValues.begin() + activeRows * outputFeatures);

        Impl::Tensor fcErrorInput = fixture.physicalFc->getErrorInputs()[0].value();
        Impl::Tensor fcErrorInputHost = fcErrorInput.clone(cpuPlacement);
        writeCpuTensor(fcErrorInputHost, dYValues);
        fcErrorInput.copyFromAsync(fcErrorInputHost, stream);

        Impl::Tensor fcErrorOutput = fixture.physicalFc->getErrorOutputs()[0].value();
        Impl::Tensor poisonedErrorOutputHost = fcErrorOutput.clone(cpuPlacement);
        writeCpuTensor(poisonedErrorOutputHost,
                       vector<float>(fullRows * inputFeatures, std::numeric_limits<float>::quiet_NaN()));
        fcErrorOutput.copyFromAsync(poisonedErrorOutputHost, stream);
        fixture.physicalFc->backward(fcErrorInput, logicalBatchSize);
        gradientStream.synchronize();
        stream.synchronize();

        const vector<float> expectedDX =
            fullyConnectedBackwardErrorReference(validDY, weights, activeRows, inputFeatures, outputFeatures);
        const vector<float> expectedDW =
            fullyConnectedWeightGradReference(validInput, validDY, activeRows, inputFeatures, outputFeatures);
        const vector<float> expectedDB = fullyConnectedBiasGradReference(validDY, activeRows, outputFeatures);

        const vector<float> actualDX = readCpuTensor(
            copyTensorToCpu(fixture.physicalFc->getErrorOutputs()[0].value(), stream));
        expectAllClose(vector<float>(actualDX.begin(), actualDX.begin() + activeRows * inputFeatures),
                       expectedDX,
                       2e-4f,
                       2e-4f,
                       "ragged dX");

        // dX and dW MATMULs consume dY with the same packed-row bucket. The
        // incoming gradient remains poisoned beyond that bucket; db is computed
        // through the logical ragged reduction and therefore must not require a
        // full-capacity dY clear.
        const vector<float> consumedDY = readCpuTensor(copyTensorToCpu(fcErrorInput, stream));
        for (uint64_t row = activeRows; row < selectedRows; ++row) {
            for (uint64_t col = 0; col < outputFeatures; ++col) {
                EXPECT_EQ(consumedDY[row * outputFeatures + col], 0.0f)
                    << "backward bucket slack was not sanitized";
            }
        }
        for (uint64_t row = selectedRows; row < fullRows; ++row) {
            for (uint64_t col = 0; col < outputFeatures; ++col) {
                EXPECT_TRUE(std::isnan(consumedDY[row * outputFeatures + col]))
                    << "backward consumer touched storage beyond its selected bucket";
            }
        }
        // The dX producer is bucketed as well.  Rows beyond the selected bucket
        // must remain untouched so backward does not pay a full-capacity output
        // materialization cost for a short ragged batch.
        for (uint64_t row = selectedRows; row < fullRows; ++row) {
            for (uint64_t col = 0; col < inputFeatures; ++col) {
                EXPECT_TRUE(std::isnan(actualDX[row * inputFeatures + col]))
                    << "ragged FC backward producer canonicalized dX beyond its selected bucket";
            }
        }

        // Shared backward deliberately materializes parameter gradients for generic
        // shared-backward candidates.  Validate the raw dW/db buffers directly
        // as well as the resulting SGD update.  This also ensures poisoned rows
        // beyond the selected ragged bucket do not contaminate the materialized
        // parameter gradients.
        const auto weightsGradient = fixture.physicalFc->getParameter("weights")->getOptimizer()->getWeightsGradient();
        const auto biasesGradient = fixture.physicalFc->getParameter("biases")->getOptimizer()->getWeightsGradient();
        ASSERT_TRUE(weightsGradient.has_value());
        ASSERT_TRUE(biasesGradient.has_value());

        const vector<float> actualDW =
            readCpuTensor(copyTensorToCpu(weightsGradient.value(), gradientStream));
        const vector<float> actualDB =
            readCpuTensor(copyTensorToCpu(biasesGradient.value(), gradientStream));
        expectAllClose(actualDW, expectedDW, 2e-4f, 2e-4f, "ragged materialized dW");
        expectAllClose(actualDB, expectedDB, 2e-4f, 2e-4f, "ragged materialized db");

        vector<float> expectedUpdatedWeights = weights;
        vector<float> expectedUpdatedBiases = biases;
        for (uint64_t i = 0; i < expectedUpdatedWeights.size(); ++i) {
            expectedUpdatedWeights[i] -= sgdStep * expectedDW[i];
        }
        for (uint64_t i = 0; i < expectedUpdatedBiases.size(); ++i) {
            expectedUpdatedBiases[i] -= sgdStep * expectedDB[i];
        }

        const vector<float> actualUpdatedWeights = readCpuTensor(
            copyTensorToCpu(fixture.physicalFc->getParameter("weights")->getStorage().value(), gradientStream));
        const vector<float> actualUpdatedBiases = readCpuTensor(
            copyTensorToCpu(fixture.physicalFc->getParameter("biases")->getStorage().value(), gradientStream));
        expectAllClose(actualUpdatedWeights, expectedUpdatedWeights, 2e-4f, 2e-4f, "ragged fused-SGD dW update");
        expectAllClose(actualUpdatedBiases, expectedUpdatedBiases, 2e-4f, 2e-4f, "ragged fused-SGD db update");
    }
}

TEST(FullyConnectedApi, BuilderCreatesParameterSpecsOutputsAndConnectionTypes) {
    Api::Network network("testNetwork");
    // Keep this topology/metadata test on a directly supported dtype plan. Mixed
    // operand rejection is covered separately by
    // BuilderRejectsUnsupportedMixedInputAndWeightDtypesInsteadOfFallingBack.
    Api::Tensor featureInput0(DataType::FP32, {4});
    Api::Tensor featureInput1(DataType::FP32, {4});

    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(network)
                                 .featureInput(featureInput0)
                                 .featureInput(featureInput1)
                                 .numOutputFeatures(3)
                                 .hasBias(true)
                                 .weightsDataType(DataType::FP32)
                                 .computeDataType(DataType::FP32)
                                 .outputDataType(DataType::FP32)
                                 .noActivation()
                                 .build();

    ASSERT_TRUE(fc.isInitialized());
    ASSERT_EQ(fc.getFeatureInputs().size(), 2u);
    ASSERT_EQ(fc.getFeatureOutputs().size(), 2u);
    EXPECT_EQ(fc.getFeatureOutput(featureInput0), fc.getFeatureOutputs()[0]);
    EXPECT_EQ(fc.getFeatureOutput(featureInput1), fc.getFeatureOutputs()[1]);
    EXPECT_EQ(fc.getFeatureInput(fc.getFeatureOutputs()[0]), featureInput0);
    EXPECT_EQ(fc.getFeatureInput(fc.getFeatureOutputs()[1]), featureInput1);
    EXPECT_EQ(fc.getConnectionType(featureInput0), 0);
    EXPECT_EQ(fc.getConnectionType(featureInput1), 1);
    EXPECT_EQ(fc.getConnectionType(fc.getFeatureOutputs()[0]), 0);
    EXPECT_EQ(fc.getConnectionType(fc.getFeatureOutputs()[1]), 1);

    EXPECT_EQ(fc.listParameters(), (vector<string>{"weights", "biases"}));
    EXPECT_EQ(fc.getParameterBytes(), static_cast<uint64_t>((4u * 3u + 3u) * Api::Tensor::getBytesPerElement(DataType::FP32)));

    const nlohmann::json j = fc.architectureJson();
    EXPECT_EQ(j.at("layer_type").get<string>(), "fully_connected");
    EXPECT_EQ(j.at("weights_data_type").get<DataType>(), DataType::FP32);
    EXPECT_EQ(j.at("compute_data_type").get<DataType>(), DataType::FP32);
    EXPECT_EQ(j.at("output_data_type").get<DataType>(), DataType::FP32);
    ASSERT_TRUE(j.contains("parameters"));
    ASSERT_TRUE(j.at("parameters").contains("weights"));
    ASSERT_TRUE(j.at("parameters").contains("biases"));
    EXPECT_EQ(j.at("parameters").at("weights").at("shape").get<vector<uint64_t>>(), (vector<uint64_t>{4, 3}));
    EXPECT_EQ(j.at("parameters").at("biases").at("shape").get<vector<uint64_t>>(), (vector<uint64_t>{3}));
}

TEST(FullyConnectedApi, StampsAsPhysicalCustomLayerAndAllocatesParameters) {
    constexpr uint32_t batchSize = 4;
    Api::Network network("testNetwork");

    // This test verifies stamping and parameter allocation, not implicit dtype
    // adaptation. Use the same FP32 storage dtype for the input and weights.
    Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions({5}).dataType(DataType::FP32).build();
    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(network)
                                 .featureInput(input.getFeatureOutput().value())
                                 .numOutputFeatures(2)
                                 .hasBias(true)
                                 .weightsDataType(DataType::FP32)
                                 .computeDataType(DataType::FP32)
                                 .outputDataType(DataType::FP32)
                                 .noActivation()
                                 .build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(fc.getFeatureOutput().value())
                                    .dataType(DataType::FP32)
                                    .build();

    PlacedFullyConnectedFixture fixture = placeSingleFullyConnectedNetwork(network, input, output, fc, batchSize, true);

    ASSERT_EQ(fixture.stampedNetwork->getNumTrainableLayers(), 1u);
    EXPECT_TRUE(std::regex_match(fixture.physicalFc->getLayerType(), std::regex(R"(CustomLayer<FullyConnected#[0-9]+>)")));
    EXPECT_EQ(fixture.physicalFc->listParameters(), (vector<string>{"weights", "biases"}));

    Impl::Tensor weights = fixture.physicalFc->getParameter("weights")->getStorage().value();
    Impl::Tensor biases = fixture.physicalFc->getParameter("biases")->getStorage().value();
    EXPECT_EQ(weights.getDimensions(), (vector<uint64_t>{5, 2}));
    EXPECT_EQ(biases.getDimensions(), (vector<uint64_t>{2}));
    EXPECT_EQ(weights.getDataType(), DataType::FP32);
    EXPECT_EQ(biases.getDataType(), DataType::FP32);
}

TEST(FullyConnectedApi, DefaultsToGeluActivationWhenActivationIsOmitted) {
    Api::Network network("testNetwork");
    Api::Tensor featureInput(DataType::FP32, {4});

    Api::FullyConnected fc =
        Api::FullyConnected::Builder().network(network).featureInput(featureInput).numOutputFeatures(3).hasBias(true).build();

    const nlohmann::json j = fc.architectureJson();
    ASSERT_TRUE(j.contains("activation"));
    ASSERT_FALSE(j.at("activation").is_null());
    EXPECT_EQ(j.at("activation").at("layer_type").get<string>(), "gelu");
}

TEST(FullyConnectedApi, Fp32StorageDefaultsToFp32ComputeAndAllowsExplicitTf32) {
    Api::Network network("testNetwork");
    Api::Tensor featureInput(DataType::FP32, {4});

    Api::FullyConnected defaultFc =
        Api::FullyConnected::Builder().network(network).featureInput(featureInput).numOutputFeatures(3).hasBias(false).noActivation().build();
    EXPECT_EQ(defaultFc.getWeightsDataType(), DataType::FP32);
    EXPECT_EQ(defaultFc.getComputeDataType(), DataType::FP32);
    EXPECT_EQ(defaultFc.getOutputDataType(), DataType::FP32);
    EXPECT_EQ(defaultFc.architectureJson().at("compute_data_type").get<DataType>(), DataType::FP32);

    Api::FullyConnected tf32Fc = Api::FullyConnected::Builder()
                                     .network(network)
                                     .featureInput(featureInput)
                                     .numOutputFeatures(3)
                                     .hasBias(false)
                                     .computeDataType(DataType::TF32)
                                     .noActivation()
                                     .build();
    EXPECT_EQ(tf32Fc.getComputeDataType(), DataType::TF32);
    EXPECT_EQ(tf32Fc.architectureJson().at("compute_data_type").get<DataType>(), DataType::TF32);
}

TEST(FullyConnectedApi, SupportedFp8StoragePlansDefaultToFp32Compute) {
    struct Case {
        DataType input;
        DataType weights;
        DataType output;
    };

    for (const Case testCase : {
             Case{DataType::FP8_E4M3, DataType::FP8_E4M3, DataType::FP16},
             Case{DataType::FP8_E5M2, DataType::FP8_E4M3, DataType::BF16},
         }) {
        Api::Network network("fp8_fc_default_compute");
        Api::Tensor featureInput(testCase.input, {16});

        Api::FullyConnected fc = Api::FullyConnected::Builder()
                                     .network(network)
                                     .featureInput(featureInput)
                                     .numOutputFeatures(8)
                                     .hasBias(false)
                                     .weightsDataType(testCase.weights)
                                     .outputDataType(testCase.output)
                                     .noActivation()
                                     .build();

        EXPECT_EQ(fc.getWeightsDataType(), testCase.weights);
        EXPECT_EQ(fc.getComputeDataType(), DataType::FP32);
        EXPECT_EQ(fc.getOutputDataType(), testCase.output);
        EXPECT_EQ(fc.architectureJson().at("compute_data_type").get<DataType>(), DataType::FP32);
    }
}

TEST(FullyConnectedApi, Fp8DefaultFp32ComputeSurvivesArchitectureSaveLoad) {
    const std::string networkName = "fp8_fc_compute_round_trip";
    std::filesystem::path archiveDir = makeUniqueTestArchiveDir(networkName);

    try {
        Api::Network network(networkName);
        Api::NetworkInput input = Api::NetworkInput::Builder()
                                      .network(network)
                                      .name("input")
                                      .dimensions({16})
                                      .dataType(DataType::FP8_E4M3)
                                      .build();
        Api::FullyConnected fc = Api::FullyConnected::Builder()
                                     .network(network)
                                     .featureInput(input.getFeatureOutput().value())
                                     .numOutputFeatures(8)
                                     .hasBias(false)
                                     .weightsDataType(DataType::FP8_E4M3)
                                     .outputDataType(DataType::FP16)
                                     .noActivation()
                                     .build();
        Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                        .network(network)
                                        .name("output")
                                        .inputTensor(fc.getFeatureOutput().value())
                                        .dataType(DataType::FP16)
                                        .build();
        (void)output;

        ASSERT_EQ(fc.getComputeDataType(), DataType::FP32);
        network.save(archiveDir.string(), true);

        Api::Network loaded(networkName);
        loaded.load(archiveDir.string());
        std::shared_ptr<Api::FullyConnected> loadedFc = findOnlyLayerOfType<Api::FullyConnected>(loaded);
        ASSERT_NE(loadedFc, nullptr);
        EXPECT_EQ(loadedFc->getWeightsDataType(), DataType::FP8_E4M3);
        EXPECT_EQ(loadedFc->getComputeDataType(), DataType::FP32);
        EXPECT_EQ(loadedFc->getOutputDataType(), DataType::FP16);
        EXPECT_EQ(loadedFc->architectureJson().at("compute_data_type").get<DataType>(), DataType::FP32);
    } catch (...) {
        std::filesystem::remove_all(archiveDir);
        throw;
    }
    std::filesystem::remove_all(archiveDir);
}

TEST(FullyConnectedApi, Fp8StorageRejectsExplicitNonFp32ComputeEarly) {
    for (const DataType computeDataType : {DataType::FP16, DataType::BF16, DataType::TF32}) {
        Api::Network network("fp8_fc_reject_non_fp32_compute");
        Api::Tensor featureInput(DataType::FP8_E4M3, {16});

        try {
            (void)Api::FullyConnected::Builder()
                .network(network)
                .featureInput(featureInput)
                .numOutputFeatures(8)
                .hasBias(false)
                .weightsDataType(DataType::FP8_E4M3)
                .computeDataType(computeDataType)
                .outputDataType(DataType::FP16)
                .noActivation()
                .build();
            FAIL() << "Expected FP8 FullyConnected with non-FP32 compute to be rejected.";
        } catch (const std::invalid_argument& error) {
            const std::string message = error.what();
            EXPECT_NE(message.find("FullyConnected FP8 storage requires computeDataType fp32"), std::string::npos) << message;
        }
    }
}

// An FP8 operand with a wider one (the owner's rule, 27 Dec 2026): the layer builds, computes in FP32, and writes BF16
// by default when its input is FP8 (its input's dtype otherwise); fp8BlockScaling takes an FP8 input or FP8 weights as
// they are. An FP8 output, two E5M2 operands, and a wider mixture with no FP8 in it are refused.
// An FP8 GEMM based FullyConnected (fp8BlockScaling, or an FP8 input) stores its weights as BF16 by default (the owner,
// 27 Dec 2026), and takes FP32 or FP16 weights when asked, beside any input. Only where a GEMM the layer does not run FP8
// reads the weights beside a tensor of another dtype do they default to that tensor's dtype: an FP8 forward with a plain
// input gradient in FP32, or an FP8 input with an FP32 output (its plain input gradient reads the FP32 dY). A layer with
// no FP8 GEMM keeps its input's dtype.
TEST(FullyConnectedApi, AnFp8GemmLayersWeightsAreBf16ByDefaultAndFp32OrFp16WhenAsked) {
    using Recipe = Impl::Expression::Fp8MatmulRecipe;
    const Recipe all{.forward = true, .lhs_gradient = true, .rhs_gradient = true};
    const Recipe forwardOnly{.forward = true, .lhs_gradient = false, .rhs_gradient = false};
    struct Case {
        DataType input;
        std::optional<Recipe> recipe;
        std::optional<DataType> output;
        std::optional<DataType> weights;  // asked for; none for the default
        DataType expectedWeights;
    };
    for (const Case& testCase : {
             Case{DataType::FP32, all, std::nullopt, std::nullopt, DataType::BF16},
             Case{DataType::FP16, all, std::nullopt, std::nullopt, DataType::BF16},
             Case{DataType::BF16, all, std::nullopt, std::nullopt, DataType::BF16},
             Case{DataType::FP8_E4M3, std::nullopt, std::nullopt, std::nullopt, DataType::BF16},
             Case{DataType::FP8_E4M3, all, std::nullopt, std::nullopt, DataType::BF16},
             Case{DataType::FP8_E4M3, std::nullopt, DataType::FP32, std::nullopt, DataType::FP32},
             Case{DataType::FP32, forwardOnly, std::nullopt, std::nullopt, DataType::FP32},
             Case{DataType::BF16, forwardOnly, std::nullopt, std::nullopt, DataType::BF16},
             Case{DataType::FP32, all, std::nullopt, DataType::FP32, DataType::FP32},
             Case{DataType::FP32, all, std::nullopt, DataType::FP16, DataType::FP16},
             Case{DataType::BF16, all, std::nullopt, DataType::FP32, DataType::FP32},
             Case{DataType::BF16, all, std::nullopt, DataType::FP16, DataType::FP16},
             Case{DataType::FP16, all, std::nullopt, DataType::FP32, DataType::FP32},
             Case{DataType::FP8_E4M3, std::nullopt, std::nullopt, DataType::FP32, DataType::FP32},
             Case{DataType::FP8_E4M3, std::nullopt, std::nullopt, DataType::FP16, DataType::FP16},
             Case{DataType::FP32, std::nullopt, std::nullopt, std::nullopt, DataType::FP32},
             Case{DataType::BF16, std::nullopt, std::nullopt, std::nullopt, DataType::BF16},
         }) {
        SCOPED_TRACE(Impl::TensorDescriptor::getElementTypeName(testCase.input) + (testCase.recipe.has_value() ? (testCase.recipe->lhs_gradient ? ", all FP8" : ", FP8 forward") : ", no recipe") +
                     (testCase.weights.has_value() ? ", weights " + Impl::TensorDescriptor::getElementTypeName(testCase.weights.value()) : ", default weights"));
        Api::Network network("fp8_fc_weights_default");
        Api::Tensor featureInput(testCase.input, {32});
        Api::FullyConnected::Builder builder;
        builder.network(network).featureInput(featureInput).numOutputFeatures(16).hasBias(true).noActivation();
        if (testCase.recipe.has_value())
            builder.fp8BlockScaling(testCase.recipe.value());
        if (testCase.output.has_value())
            builder.outputDataType(testCase.output.value());
        if (testCase.weights.has_value())
            builder.weightsDataType(testCase.weights.value());
        const Api::FullyConnected fc = builder.build();
        EXPECT_EQ(fc.getWeightsDataType(), testCase.expectedWeights);
        EXPECT_EQ(fc.architectureJson().at("weights_data_type").get<DataType>(), testCase.expectedWeights);
    }
}

TEST(FullyConnectedApi, AnFp8OperandWithAWiderOneBuildsAndAnFp8InputWritesBf16ByDefault) {
    struct Case {
        DataType input;
        DataType weights;
        DataType expectedOutput;
    };
    for (const Case testCase : {
             Case{DataType::FP8_E4M3, DataType::BF16, DataType::BF16},
             Case{DataType::FP8_E5M2, DataType::FP32, DataType::BF16},
             Case{DataType::BF16, DataType::FP8_E4M3, DataType::BF16},
             Case{DataType::FP32, DataType::FP8_E5M2, DataType::FP32},
             Case{DataType::FP8_E4M3, DataType::FP8_E4M3, DataType::BF16},
         }) {
        for (const bool blockScaled : {false, true}) {
            SCOPED_TRACE(Impl::TensorDescriptor::getElementTypeName(testCase.input) + " x " + Impl::TensorDescriptor::getElementTypeName(testCase.weights) + (blockScaled ? ", fp8BlockScaling" : ""));
            Api::Network network("fp8_mixed_fc");
            Api::Tensor featureInput(testCase.input, {32});
            Api::FullyConnected::Builder builder;
            builder.network(network).featureInput(featureInput).numOutputFeatures(16).hasBias(true).weightsDataType(testCase.weights);
            if (blockScaled)
                builder.fp8BlockScaling({});
            const Api::FullyConnected fc = builder.build();
            EXPECT_EQ(fc.getComputeDataType(), DataType::FP32);
            EXPECT_EQ(fc.getOutputDataType(), testCase.expectedOutput);
        }
    }

    // A GEMM writes FP16, BF16 or FP32: an FP8 output is refused at build, with or without FP8 operands.
    for (const DataType weights : {DataType::FP8_E4M3, DataType::BF16}) {
        Api::Network network("fp8_fc_fp8_output_refused");
        Api::Tensor featureInput(DataType::BF16, {32});
        try {
            (void)Api::FullyConnected::Builder()
                .network(network)
                .featureInput(featureInput)
                .numOutputFeatures(16)
                .weightsDataType(weights)
                .computeDataType(DataType::FP32)
                .outputDataType(DataType::FP8_E4M3)
                .noActivation()
                .build();
            ADD_FAILURE() << "an FP8 output was not refused";
        } catch (const std::invalid_argument& error) {
            EXPECT_NE(std::string(error.what()).find("write no FP8"), std::string::npos) << error.what();
        }
    }

    const auto refused = [](DataType input, DataType weights, const std::string& expected) {
        Api::Network network("fp8_mixed_fc_refused");
        Api::Tensor featureInput(input, {32});
        try {
            (void)Api::FullyConnected::Builder()
                .network(network)
                .featureInput(featureInput)
                .numOutputFeatures(16)
                .weightsDataType(weights)
                .computeDataType(DataType::FP32)
                .noActivation()
                .build();
            ADD_FAILURE() << "not refused: " << expected;
        } catch (const std::invalid_argument& error) {
            EXPECT_NE(std::string(error.what()).find(expected), std::string::npos) << error.what();
        }
    };
    refused(DataType::FP8_E5M2, DataType::FP8_E5M2, "E5M2");
    // FP32 into a 16-bit GEMM is the user's to resolve: which GEMM did they mean?
    refused(DataType::FP32, DataType::BF16, "will not implicitly convert");
}

TEST(FullyConnectedApi, ArchitectureSaveLoadRoundTripPreservesGeluActivationEpilogueParametersAndRuns) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t numInputFeatures = 3;
    constexpr uint32_t numOutputFeatures = 2;
    const DataType dataType = DataType::FP32;

    const vector<float> inputValues = {1.0f, -2.0f, 0.5f, -1.0f, 3.0f, 2.0f};
    const vector<float> weightValues = {0.5f, -1.0f, 1.5f, 0.25f, -0.75f, 2.0f};
    const vector<float> biasValues = {0.1f, -0.2f};

    const std::string networkName = "fc_arch_round_trip";
    std::filesystem::path archiveDir = makeUniqueTestArchiveDir(networkName);

    try {
        Api::Network network(networkName);
        Api::NetworkInput input =
            Api::NetworkInput::Builder().network(network).name("input").dimensions({numInputFeatures}).dataType(dataType).build();

        Impl::Expression epilogueInput = Api::FullyConnected::epilogueInput(dataType, dataType);
        Impl::Expression epilogue = epilogueInput * 2.0f + 1.0f;

        Api::FullyConnected fc = Api::FullyConnected::Builder()
                                     .network(network)
                                     .featureInput(input.getFeatureOutput().value())
                                     .numOutputFeatures(numOutputFeatures)
                                     .hasBias(true)
                                     .weightsDataType(dataType)
                                     .computeDataType(dataType)
                                     .outputDataType(dataType)
                                     .epilogue(epilogue)
                                     .build();
        Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                        .network(network)
                                        .name("output")
                                        .inputTensor(fc.getFeatureOutput().value())
                                        .dataType(dataType)
                                        .build();

        network.save(archiveDir.string(), true);

        Api::Network loadedNetwork(networkName);
        loadedNetwork.load(archiveDir.string());

        ASSERT_EQ(loadedNetwork.getNumLayers(), 3u);
        std::shared_ptr<Api::NetworkInput> loadedInput = findOnlyLayerOfType<Api::NetworkInput>(loadedNetwork);
        std::shared_ptr<Api::FullyConnected> loadedFc = findOnlyLayerOfType<Api::FullyConnected>(loadedNetwork);
        std::shared_ptr<Api::NetworkOutput> loadedOutput = findOnlyLayerOfType<Api::NetworkOutput>(loadedNetwork);
        ASSERT_NE(loadedInput, nullptr);
        ASSERT_NE(loadedFc, nullptr);
        ASSERT_NE(loadedOutput, nullptr);

        const nlohmann::json j = loadedFc->architectureJson();
        EXPECT_EQ(j.at("layer_type").get<string>(), "fully_connected");
        EXPECT_EQ(j.at("num_output_features").get<uint32_t>(), numOutputFeatures);
        EXPECT_TRUE(j.at("has_bias").get<bool>());
        EXPECT_EQ(j.at("weights_data_type").get<DataType>(), dataType);
        EXPECT_EQ(j.at("compute_data_type").get<DataType>(), dataType);
        EXPECT_EQ(j.at("output_data_type").get<DataType>(), dataType);
        ASSERT_FALSE(j.at("activation").is_null());
        EXPECT_EQ(j.at("activation").at("layer_type").get<string>(), "gelu");
        ASSERT_FALSE(j.at("epilogue").is_null());
        ASSERT_TRUE(j.at("parameters").contains("weights"));
        ASSERT_TRUE(j.at("parameters").contains("biases"));
        EXPECT_EQ(j.at("parameters").at("weights").at("shape").get<vector<uint64_t>>(),
                  (vector<uint64_t>{numInputFeatures, numOutputFeatures}));
        EXPECT_EQ(j.at("parameters").at("biases").at("shape").get<vector<uint64_t>>(), (vector<uint64_t>{numOutputFeatures}));

        PlacedFullyConnectedFixture fixture =
            placeSingleFullyConnectedNetwork(loadedNetwork, *loadedInput, *loadedOutput, *loadedFc, batchSize, true);
        Stream stream = fixture.physicalFc->getStreams()[0];
        setParameterTensor(fixture.physicalFc->getParameter("weights"), weightValues, stream);
        setParameterTensor(fixture.physicalFc->getParameter("biases"), biasValues, stream);
        stream.synchronize();

        Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, numInputFeatures}));
        writeCpuTensor(featureInHost, inputValues);

        const vector<float> actual = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, batchSize);
        const vector<float> affine =
            fullyConnectedReference(inputValues, weightValues, biasValues, batchSize, numInputFeatures, numOutputFeatures, true);
        // The GELU runs in Thor's fused kernel after the GEMM (exact GELU), with the test epilogue.
        const vector<float> expected = applyGeluThenTestEpilogue(affine);
        expectAllClose(actual, expected, 3e-4f, 3e-4f, "loaded FC Gelu+epilogue output");
    } catch (...) {
        std::filesystem::remove_all(archiveDir);
        throw;
    }
    std::filesystem::remove_all(archiveDir);
}

TEST(FullyConnectedApi, PlacedSaveLoadRoundTripRestoresParameterStorageAndRuns) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t numInputFeatures = 3;
    constexpr uint32_t numOutputFeatures = 2;
    const DataType dataType = DataType::FP32;

    const vector<float> inputValues = {2.0f, -1.0f, 0.25f, -0.5f, 1.5f, 3.0f};
    const vector<float> weightValues = {0.25f, -0.5f, 1.25f, 0.75f, -1.5f, 2.0f};
    const vector<float> biasValues = {0.5f, -1.0f};

    const std::string networkName = "fc_state_round_trip";
    std::filesystem::path archiveDir = makeUniqueTestArchiveDir(networkName);

    try {
        Api::Network network(networkName);
        Api::NetworkInput input =
            Api::NetworkInput::Builder().network(network).name("input").dimensions({numInputFeatures}).dataType(dataType).build();
        Api::FullyConnected fc = Api::FullyConnected::Builder()
                                     .network(network)
                                     .featureInput(input.getFeatureOutput().value())
                                     .numOutputFeatures(numOutputFeatures)
                                     .hasBias(true)
                                     .weightsDataType(dataType)
                                     .computeDataType(dataType)
                                     .outputDataType(dataType)
                                     .noActivation()
                                     .build();
        Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                        .network(network)
                                        .name("output")
                                        .inputTensor(fc.getFeatureOutput().value())
                                        .dataType(dataType)
                                        .build();

        PlacedFullyConnectedFixture fixture = placeSingleFullyConnectedNetwork(network, input, output, fc, batchSize, true);
        Stream stream = fixture.physicalFc->getStreams()[0];
        setParameterTensor(fixture.physicalFc->getParameter("weights"), weightValues, stream);
        setParameterTensor(fixture.physicalFc->getParameter("biases"), biasValues, stream);
        stream.synchronize();

        fixture.placedNetwork->save(archiveDir.string(), true, false);

        Api::Network loadedNetwork(networkName);
        loadedNetwork.load(archiveDir.string());
        std::shared_ptr<Api::NetworkInput> loadedInput = findOnlyLayerOfType<Api::NetworkInput>(loadedNetwork);
        std::shared_ptr<Api::FullyConnected> loadedFc = findOnlyLayerOfType<Api::FullyConnected>(loadedNetwork);
        std::shared_ptr<Api::NetworkOutput> loadedOutput = findOnlyLayerOfType<Api::NetworkOutput>(loadedNetwork);
        ASSERT_NE(loadedInput, nullptr);
        ASSERT_NE(loadedFc, nullptr);
        ASSERT_NE(loadedOutput, nullptr);

        PlacedFullyConnectedFixture loadedFixture =
            placeSingleFullyConnectedNetwork(loadedNetwork, *loadedInput, *loadedOutput, *loadedFc, batchSize, true);

        Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, numInputFeatures}));
        writeCpuTensor(featureInHost, inputValues);

        const vector<float> actual = runForward(*loadedFixture.physicalInput, *loadedFixture.physicalOutput, featureInHost, batchSize);
        const vector<float> expected =
            fullyConnectedReference(inputValues, weightValues, biasValues, batchSize, numInputFeatures, numOutputFeatures, true);
        expectAllClose(actual, expected, 2e-4f, 2e-4f, "loaded FC restored parameter output");
    } catch (...) {
        std::filesystem::remove_all(archiveDir);
        throw;
    }
    std::filesystem::remove_all(archiveDir);
}

TEST(FullyConnectedApi, PlacedSaveLoadRoundTripRestoresBf16WeightBytesAndExecution) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t numInputFeatures = 3;
    constexpr uint32_t numOutputFeatures = 2;

    const vector<float> inputValues = {2.0f, -1.0f, 0.25f, -0.5f, 1.5f, 3.0f};
    const vector<float> weightValues = {0.25f, -0.5f, 1.25f, 0.75f, -1.5f, 2.0f};
    const vector<float> biasValues = {0.5f, -1.0f};

    const std::string networkName = "fc_bf16_state_round_trip";
    std::filesystem::path archiveDir = makeUniqueTestArchiveDir(networkName);

    try {
        Api::Network network(networkName);
        Api::NetworkInput input = Api::NetworkInput::Builder()
                                      .network(network)
                                      .name("input")
                                      .dimensions({numInputFeatures})
                                      .dataType(DataType::BF16)
                                      .build();
        Api::FullyConnected fc = Api::FullyConnected::Builder()
                                     .network(network)
                                     .featureInput(input.getFeatureOutput().value())
                                     .numOutputFeatures(numOutputFeatures)
                                     .hasBias(true)
                                     .weightsDataType(DataType::BF16)
                                     .computeDataType(DataType::BF16)
                                     .outputDataType(DataType::FP32)
                                     .noActivation()
                                     .build();
        Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                        .network(network)
                                        .name("output")
                                        .inputTensor(fc.getFeatureOutput().value())
                                        .dataType(DataType::FP32)
                                        .build();

        PlacedFullyConnectedFixture fixture = placeSingleFullyConnectedNetwork(network, input, output, fc, batchSize, true);
        Stream stream = fixture.physicalFc->getStreams()[0];
        std::shared_ptr<Impl::PhysicalParameter> sourceWeights = fixture.physicalFc->getParameter("weights");
        std::shared_ptr<Impl::PhysicalParameter> sourceBiases = fixture.physicalFc->getParameter("biases");
        setParameterTensor(sourceWeights, weightValues, stream);
        setParameterTensor(sourceBiases, biasValues, stream);
        stream.synchronize();

        const vector<uint8_t> sourceWeightBytes = readTensorBytes(sourceWeights->getStorage().value(), stream);
        const vector<uint8_t> sourceBiasBytes = readTensorBytes(sourceBiases->getStorage().value(), stream);

        Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(DataType::BF16, {batchSize, numInputFeatures}));
        writeCpuTensor(featureInHost, inputValues);
        const vector<float> expected =
            fullyConnectedReference(inputValues, weightValues, biasValues, batchSize, numInputFeatures, numOutputFeatures, true);
        const vector<float> sourceOutput = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, batchSize);
        expectAllClose(sourceOutput, expected, 6e-2f, 6e-2f, "source FC BF16 parameter output");

        fixture.placedNetwork->save(archiveDir.string(), true, false);

        Api::Network loadedNetwork(networkName);
        loadedNetwork.load(archiveDir.string());
        std::shared_ptr<Api::NetworkInput> loadedInput = findOnlyLayerOfType<Api::NetworkInput>(loadedNetwork);
        std::shared_ptr<Api::FullyConnected> loadedFc = findOnlyLayerOfType<Api::FullyConnected>(loadedNetwork);
        std::shared_ptr<Api::NetworkOutput> loadedOutput = findOnlyLayerOfType<Api::NetworkOutput>(loadedNetwork);
        ASSERT_NE(loadedInput, nullptr);
        ASSERT_NE(loadedFc, nullptr);
        ASSERT_NE(loadedOutput, nullptr);
        EXPECT_EQ(loadedInput->getFeatureOutput()->getDataType(), DataType::BF16);
        EXPECT_EQ(loadedFc->getWeightsDataType(), DataType::BF16);
        EXPECT_EQ(loadedFc->getComputeDataType(), DataType::BF16);
        EXPECT_EQ(loadedFc->getOutputDataType(), DataType::FP32);

        PlacedFullyConnectedFixture loadedFixture =
            placeSingleFullyConnectedNetwork(loadedNetwork, *loadedInput, *loadedOutput, *loadedFc, batchSize, true);
        Stream loadedStream = loadedFixture.physicalFc->getStreams()[0];
        std::shared_ptr<Impl::PhysicalParameter> loadedWeights = loadedFixture.physicalFc->getParameter("weights");
        std::shared_ptr<Impl::PhysicalParameter> loadedBiases = loadedFixture.physicalFc->getParameter("biases");
        ASSERT_EQ(loadedWeights->getStorage()->getDataType(), DataType::BF16);
        ASSERT_EQ(loadedBiases->getStorage()->getDataType(), DataType::FP32);
        EXPECT_EQ(readTensorBytes(loadedWeights->getStorage().value(), loadedStream), sourceWeightBytes);
        EXPECT_EQ(readTensorBytes(loadedBiases->getStorage().value(), loadedStream), sourceBiasBytes);

        const vector<float> actual =
            runForward(*loadedFixture.physicalInput, *loadedFixture.physicalOutput, featureInHost, batchSize);
        expectAllClose(actual, sourceOutput, 6e-2f, 6e-2f, "loaded FC BF16 round-trip output");
        expectAllClose(actual, expected, 6e-2f, 6e-2f, "loaded FC BF16 restored parameter output");
    } catch (...) {
        std::filesystem::remove_all(archiveDir);
        throw;
    }
    std::filesystem::remove_all(archiveDir);
}

TEST(FullyConnectedApi, ForwardNumericalWithBias) {
    constexpr uint32_t batchSize = 3;
    constexpr uint32_t numInputFeatures = 4;
    constexpr uint32_t numOutputFeatures = 3;
    const DataType dataType = DataType::FP16;

    const vector<float> inputValues = {1.0f, -2.0f, 0.5f, 3.0f, -1.5f, 2.0f, 4.0f, -0.5f, 0.25f, -3.0f, 1.5f, 2.0f};
    const vector<float> weightValues = {0.5f, -1.0f, 2.0f, -0.25f, 0.75f, 1.5f, 1.25f, -2.0f, -0.5f, 0.0f, 1.0f, -1.5f};
    const vector<float> biasValues = {0.25f, -0.5f, 1.0f};

    Api::Network network("testNetwork");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({numInputFeatures}).dataType(dataType).build();
    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(network)
                                 .featureInput(input.getFeatureOutput().value())
                                 .numOutputFeatures(numOutputFeatures)
                                 .hasBias(true)
                                 .noActivation()
                                 .build();
    Api::NetworkOutput output =
        Api::NetworkOutput::Builder().network(network).name("output").inputTensor(fc.getFeatureOutput().value()).dataType(dataType).build();

    PlacedFullyConnectedFixture fixture = placeSingleFullyConnectedNetwork(network, input, output, fc, batchSize, true);
    Stream stream = fixture.physicalFc->getStreams()[0];
    setParameterTensor(fixture.physicalFc->getParameter("weights"), weightValues, stream);
    setParameterTensor(fixture.physicalFc->getParameter("biases"), biasValues, stream);
    stream.synchronize();

    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, numInputFeatures}));
    writeCpuTensor(featureInHost, inputValues);

    const vector<float> actual = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, batchSize);
    const vector<float> expected =
        fullyConnectedReference(inputValues, weightValues, biasValues, batchSize, numInputFeatures, numOutputFeatures, true);
    expectAllClose(actual, expected);
}

TEST(FullyConnectedApi, ForwardNumericalWithoutBias) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t numInputFeatures = 3;
    constexpr uint32_t numOutputFeatures = 4;
    const DataType dataType = DataType::FP16;

    const vector<float> inputValues = {2.0f, -1.0f, 0.25f, -3.0f, 4.0f, 1.5f};
    const vector<float> weightValues = {1.0f, -2.0f, 0.5f, 0.0f, -1.5f, 0.25f, 2.0f, -0.75f, 0.5f, 1.25f, -1.0f, 3.0f};

    Api::Network network("testNetwork");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({numInputFeatures}).dataType(dataType).build();
    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(network)
                                 .featureInput(input.getFeatureOutput().value())
                                 .numOutputFeatures(numOutputFeatures)
                                 .hasBias(false)
                                 .noActivation()
                                 .build();
    Api::NetworkOutput output =
        Api::NetworkOutput::Builder().network(network).name("output").inputTensor(fc.getFeatureOutput().value()).dataType(dataType).build();

    PlacedFullyConnectedFixture fixture = placeSingleFullyConnectedNetwork(network, input, output, fc, batchSize, true);
    ASSERT_EQ(fixture.physicalFc->listParameters(), (vector<string>{"weights"}));

    Stream stream = fixture.physicalFc->getStreams()[0];
    setParameterTensor(fixture.physicalFc->getParameter("weights"), weightValues, stream);
    stream.synchronize();

    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, numInputFeatures}));
    writeCpuTensor(featureInHost, inputValues);

    const vector<float> actual = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, batchSize);
    const vector<float> expected =
        fullyConnectedReference(inputValues, weightValues, {}, batchSize, numInputFeatures, numOutputFeatures, false);
    expectAllClose(actual, expected);
}

TEST(FullyConnectedApi, ForwardFlattensHigherRankFeatureInput) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t flattenedFeatures = 4;
    constexpr uint32_t numOutputFeatures = 2;
    const DataType dataType = DataType::FP16;

    const vector<float> inputValues = {1.0f, 2.0f, -1.0f, 0.5f, -2.0f, 1.5f, 0.25f, 3.0f};
    const vector<float> weightValues = {0.5f, 1.0f, -1.0f, 0.25f, 2.0f, -0.5f, 1.5f, 0.75f};

    Api::Network network("testNetwork");
    Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions({2, 2}).dataType(dataType).build();
    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(network)
                                 .featureInput(input.getFeatureOutput().value())
                                 .numOutputFeatures(numOutputFeatures)
                                 .hasBias(false)
                                 .noActivation()
                                 .build();
    Api::NetworkOutput output =
        Api::NetworkOutput::Builder().network(network).name("output").inputTensor(fc.getFeatureOutput().value()).dataType(dataType).build();

    PlacedFullyConnectedFixture fixture = placeSingleFullyConnectedNetwork(network, input, output, fc, batchSize, true);
    Stream stream = fixture.physicalFc->getStreams()[0];
    setParameterTensor(fixture.physicalFc->getParameter("weights"), weightValues, stream);
    stream.synchronize();

    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, 2, 2}));
    writeCpuTensor(featureInHost, inputValues);

    const vector<float> actual = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, batchSize);
    const vector<float> expected =
        fullyConnectedReference(inputValues, weightValues, {}, batchSize, flattenedFeatures, numOutputFeatures, false);
    expectAllClose(actual, expected);
}

TEST(FullyConnectedApi, BackwardFlattensHigherRankFeatureInputWithoutMaterializedFlatten) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t flattenedFeatures = 4;
    constexpr uint32_t numOutputFeatures = 2;
    constexpr float learningRate = 0.1f;
    const DataType dataType = DataType::FP32;

    const vector<float> inputValues = {1.0f, 2.0f, -1.0f, 0.5f, -2.0f, 1.5f, 0.25f, 3.0f};
    const vector<float> weightValues = {0.5f, -1.0f, 2.0f, -0.25f, 0.75f, 1.5f, -1.25f, 0.5f};
    const vector<float> errorInputValues = {1.0f, -0.5f, 0.25f, 2.0f};

    Api::Network network("testNetwork");
    Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions({2, 2}).dataType(dataType).build();
    Api::GradientRivet inputRivet = Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(network)
                                 .featureInput(inputRivet.getFeatureOutput().value())
                                 .numOutputFeatures(numOutputFeatures)
                                 .hasBias(false)
                                 .computeDataType(DataType::FP32)
                                 .outputDataType(DataType::FP32)
                                 .noActivation()
                                 .build();
    Api::GradientRivet outputRivet = Api::GradientRivet::Builder().network(network).tensor(fc.getFeatureOutput().value()).build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(outputRivet.getFeatureOutput().value())
                                    .dataType(dataType)
                                    .build();
    shared_ptr<Api::Sgd> sgd = Api::Sgd::Builder().network(network).initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();
    (void)sgd;

    PlacedFullyConnectedFixture fixture = placeSingleFullyConnectedNetwork(network, input, output, fc, batchSize, false);
    ASSERT_EQ(fixture.physicalFc->listParameters(), (vector<string>{"weights"}));

    Stream stream = fixture.physicalFc->getStreams()[0];
    setParameterTensor(fixture.physicalFc->getParameter("weights"), weightValues, stream);
    stream.synchronize();

    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, 2, 2}));
    writeCpuTensor(featureInHost, inputValues);
    const vector<float> actualForward = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, batchSize);

    ASSERT_GT(fixture.physicalFc->getErrorInputs().size(), 0u);
    ASSERT_TRUE(fixture.physicalFc->getErrorInputs()[0].has_value());
    ASSERT_GT(fixture.physicalFc->getErrorOutputs().size(), 0u);
    ASSERT_TRUE(fixture.physicalFc->getErrorOutputs()[0].has_value());
    EXPECT_EQ(fixture.physicalFc->getErrorOutputs()[0].value().getDimensions(), (vector<uint64_t>{batchSize, 2, 2}));
    ASSERT_TRUE(fixture.physicalFc->getGradientUpdateStream().has_value());

    Impl::Tensor fcErrorInput = fixture.physicalFc->getErrorInputs()[0].value();
    Impl::Tensor fcErrorInputHost = fcErrorInput.clone(cpuPlacement);
    writeCpuTensor(fcErrorInputHost, errorInputValues);
    fcErrorInput.copyFromAsync(fcErrorInputHost, stream);
    fixture.physicalFc->backward(fcErrorInput, batchSize);

    Stream gradientStream = fixture.physicalFc->getGradientUpdateStream().value();
    Impl::Tensor errorOutputHost = copyTensorToCpu(fixture.physicalFc->getErrorOutputs()[0].value(), stream);
    Impl::Tensor weightsAfterHost = copyTensorToCpu(fixture.physicalFc->getParameter("weights")->getStorage().value(), gradientStream);
    EXPECT_TRUE(fixture.physicalFc->getParameter("weights")->getOptimizer()->getWeightsGradient().has_value())
        << "FullyConnected shared-backward preparation must materialize the weights gradient.";

    stream.synchronize();
    gradientStream.synchronize();

    const vector<float> expectedForward =
        fullyConnectedReference(inputValues, weightValues, {}, batchSize, flattenedFeatures, numOutputFeatures, false);
    const vector<float> expectedErrorOutput =
        fullyConnectedBackwardErrorReference(errorInputValues, weightValues, batchSize, flattenedFeatures, numOutputFeatures);
    const vector<float> expectedWeightsGrad =
        fullyConnectedWeightGradReference(inputValues, errorInputValues, batchSize, flattenedFeatures, numOutputFeatures);
    const vector<float> expectedWeightsAfter = sgdUpdatedReference(weightValues, expectedWeightsGrad, batchSize, learningRate);

    expectAllClose(actualForward, expectedForward, 1e-5f, 1e-5f, "feature out");
    expectAllClose(readCpuTensor(errorOutputHost), expectedErrorOutput, 1e-5f, 1e-5f, "error out");
    expectAllClose(readCpuTensor(weightsAfterHost), expectedWeightsAfter, 1e-5f, 1e-5f, "weights after");
}

// Thor's partial-batch contract: NetworkInput fills the inactive rows with the last valid example (here over NaN
// garbage), and the loss gives those rows an exactly zero gradient; FullyConnected masks nothing itself.
TEST(FullyConnectedApi, PartialBatchInactiveRowsHoldTheLastValidExampleAndAddNothingToTheUpdate) {
    constexpr uint32_t physicalBatchSize = 2;
    constexpr uint32_t validBatchSize = 1;
    constexpr uint32_t numInputFeatures = 2;
    constexpr uint32_t numOutputFeatures = 2;
    constexpr float learningRate = 0.1f;
    const DataType dataType = DataType::FP32;

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const vector<float> inputValues = {
        1.0f, 2.0f,
        nan, nan,
    };
    const vector<float> weightValues = {0.5f, -1.0f, 2.0f, 0.25f};
    // What a loss writes for a partial batch: the inactive row's gradient is masked to exactly zero.
    const vector<float> errorInputValues = {
        1.0f, -0.5f,
        0.0f, 0.0f,
    };

    Api::Network network("partial_batch_filled_fc");
    Api::NetworkInput input = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("input")
                                  .dimensions({numInputFeatures})
                                  .dataType(dataType)
                                  .build();
    Api::GradientRivet inputRivet = Api::GradientRivet::Builder()
                                        .network(network)
                                        .tensor(input.getFeatureOutput().value())
                                        .build();
    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(network)
                                 .featureInput(inputRivet.getFeatureOutput().value())
                                 .numOutputFeatures(numOutputFeatures)
                                 .hasBias(false)
                                 .computeDataType(DataType::FP32)
                                 .outputDataType(DataType::FP32)
                                 .noActivation()
                                 .build();
    Api::GradientRivet outputRivet = Api::GradientRivet::Builder()
                                         .network(network)
                                         .tensor(fc.getFeatureOutput().value())
                                         .build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(outputRivet.getFeatureOutput().value())
                                    .dataType(dataType)
                                    .build();
    shared_ptr<Api::Sgd> sgd = Api::Sgd::Builder()
                                   .network(network)
                                   .initialLearningRate(learningRate)
                                   .decay(0.0f)
                                   .momentum(0.0f)
                                   .build();
    (void)sgd;

    PlacedFullyConnectedFixture fixture =
        placeSingleFullyConnectedNetwork(network, input, output, fc, physicalBatchSize, false);
    ASSERT_EQ(fixture.physicalFc->listParameters(), (vector<string>{"weights"}));

    Stream stream = fixture.physicalFc->getStreams()[0];
    setParameterTensor(fixture.physicalFc->getParameter("weights"), weightValues, stream);
    stream.synchronize();

    Impl::Tensor featureInHost(
        cpuPlacement, Impl::TensorDescriptor(dataType, {physicalBatchSize, numInputFeatures}));
    writeCpuTensor(featureInHost, inputValues);
    const vector<float> actualForward =
        runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, validBatchSize);
    ASSERT_GE(actualForward.size(), static_cast<size_t>(numOutputFeatures));
    EXPECT_TRUE(std::isfinite(actualForward[0]));
    EXPECT_TRUE(std::isfinite(actualForward[1]));
    // On the GPU, the inactive row is computed from the copy of the valid example.
    ASSERT_TRUE(fixture.physicalFc->getFeatureOutputs()[0].has_value());
    Impl::Tensor fcOutputHost = copyTensorToCpu(fixture.physicalFc->getFeatureOutputs()[0].value(), stream);
    stream.synchronize();
    const vector<float> fcOutput = readCpuTensor(fcOutputHost);
    ASSERT_EQ(fcOutput.size(), static_cast<size_t>(physicalBatchSize * numOutputFeatures));
    for (uint32_t col = 0; col < numOutputFeatures; ++col) {
        EXPECT_TRUE(std::isfinite(fcOutput[col])) << "col " << col;
        EXPECT_EQ(fcOutput[numOutputFeatures + col], fcOutput[col]) << "col " << col;
    }

    ASSERT_GT(fixture.physicalFc->getErrorInputs().size(), 0u);
    ASSERT_TRUE(fixture.physicalFc->getErrorInputs()[0].has_value());
    Impl::Tensor fcErrorInput = fixture.physicalFc->getErrorInputs()[0].value();
    Impl::Tensor fcErrorInputHost = fcErrorInput.clone(cpuPlacement);
    writeCpuTensor(fcErrorInputHost, errorInputValues);
    fcErrorInput.copyFromAsync(fcErrorInputHost, stream);
    fixture.physicalFc->backward(fcErrorInput, validBatchSize);

    Stream gradientStream = fixture.physicalFc->getGradientUpdateStream().value();
    Impl::Tensor weightsAfterHost =
        copyTensorToCpu(fixture.physicalFc->getParameter("weights")->getStorage().value(), gradientStream);
    gradientStream.synchronize();

    const vector<float> expectedWeightsGrad = fullyConnectedWeightGradReference(
        {1.0f, 2.0f}, {1.0f, -0.5f}, validBatchSize, numInputFeatures, numOutputFeatures);
    const vector<float> expectedWeightsAfter =
        sgdUpdatedReference(weightValues, expectedWeightsGrad, validBatchSize, learningRate);
    const vector<float> actualWeightsAfter = readCpuTensor(weightsAfterHost);
    ASSERT_EQ(actualWeightsAfter.size(), expectedWeightsAfter.size());
    for (size_t i = 0; i < actualWeightsAfter.size(); ++i) {
        ASSERT_TRUE(std::isfinite(actualWeightsAfter[i])) << "weight index " << i;
        EXPECT_NEAR(actualWeightsAfter[i], expectedWeightsAfter[i], 1.0e-5f) << "weight index " << i;
    }
}

TEST(FullyConnectedApi, ForwardAppliesEpilogueAfterMatmulBiasAndActivation) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t numInputFeatures = 2;
    constexpr uint32_t numOutputFeatures = 2;
    const DataType dataType = DataType::FP32;

    const vector<float> inputValues = {1.0f, 2.0f, -1.0f, 0.5f};
    const vector<float> weightValues = {0.5f, -1.0f, 2.0f, 0.25f};
    const vector<float> biasValues = {0.25f, -0.5f};

    auto epilogueInput = Api::FullyConnected::epilogueInput(DataType::FP32, DataType::FP32);
    auto epilogue = epilogueInput * Impl::Expression::constantScalar(2.0) + Impl::Expression::constantScalar(1.0);
    std::shared_ptr<Api::Activation> relu = Api::Relu::Builder().build();

    Api::Network network("testNetwork");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({numInputFeatures}).dataType(dataType).build();
    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(network)
                                 .featureInput(input.getFeatureOutput().value())
                                 .numOutputFeatures(numOutputFeatures)
                                 .hasBias(true)
                                 .computeDataType(DataType::FP32)
                                 .outputDataType(DataType::FP32)
                                 .activation(relu)
                                 .epilogue(epilogue)
                                 .build();
    Api::NetworkOutput output =
        Api::NetworkOutput::Builder().network(network).name("output").inputTensor(fc.getFeatureOutput().value()).dataType(dataType).build();

    PlacedFullyConnectedFixture fixture = placeSingleFullyConnectedNetwork(network, input, output, fc, batchSize, true);
    Stream stream = fixture.physicalFc->getStreams()[0];
    setParameterTensor(fixture.physicalFc->getParameter("weights"), weightValues, stream);
    setParameterTensor(fixture.physicalFc->getParameter("biases"), biasValues, stream);
    stream.synchronize();

    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, numInputFeatures}));
    writeCpuTensor(featureInHost, inputValues);

    vector<float> expected =
        fullyConnectedReference(inputValues, weightValues, biasValues, batchSize, numInputFeatures, numOutputFeatures, true);
    for (float& value : expected) {
        value = std::max(0.0f, value);
        value = value * 2.0f + 1.0f;
    }

    const vector<float> actual = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, batchSize);
    expectAllClose(actual, expected, 1e-5f, 1e-5f);
}

TEST(FullyConnectedApi, ForwardHonorsExplicitInputWeightComputeAndOutputDtypes) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t numInputFeatures = 3;
    constexpr uint32_t numOutputFeatures = 2;

    const vector<float> inputValues = {1.0f, -2.0f, 0.5f, 3.0f, -1.5f, 2.0f};
    const vector<float> weightValues = {0.5f, -1.0f, 2.0f, -0.25f, 0.75f, 1.5f};

    Api::Network network("testNetwork");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({numInputFeatures}).dataType(DataType::FP16).build();
    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(network)
                                 .featureInput(input.getFeatureOutput().value())
                                 .numOutputFeatures(numOutputFeatures)
                                 .hasBias(false)
                                 .weightsDataType(DataType::FP16)
                                 .computeDataType(DataType::FP32)
                                 .outputDataType(DataType::FP32)
                                 .noActivation()
                                 .build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(fc.getFeatureOutput().value())
                                    .dataType(DataType::FP32)
                                    .build();

    PlacedFullyConnectedFixture fixture = placeSingleFullyConnectedNetwork(network, input, output, fc, batchSize, true);
    EXPECT_EQ(fixture.physicalFc->getParameter("weights")->getStorage().value().getDataType(), DataType::FP16);
    EXPECT_EQ(fixture.physicalOutput->getFeatureOutput().value().getDataType(), DataType::FP32);

    Stream stream = fixture.physicalFc->getStreams()[0];
    setParameterTensor(fixture.physicalFc->getParameter("weights"), weightValues, stream);
    stream.synchronize();

    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(DataType::FP16, {batchSize, numInputFeatures}));
    writeCpuTensor(featureInHost, inputValues);

    const vector<float> actual = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, batchSize);
    const vector<float> expected =
        fullyConnectedReference(inputValues, weightValues, {}, batchSize, numInputFeatures, numOutputFeatures, false);
    expectAllClose(actual, expected, 3e-2f, 3e-2f);
}

TEST(FullyConnectedApi, BuilderRejectsUnsupportedMixedInputAndWeightDtypesInsteadOfFallingBack) {
    constexpr uint32_t numInputFeatures = 3;
    constexpr uint32_t numOutputFeatures = 2;

    Api::Network fp32InputNetwork("fc_rejects_fp32_input_bf16_weights");
    Api::NetworkInput fp32Input = Api::NetworkInput::Builder()
                                      .network(fp32InputNetwork)
                                      .name("input")
                                      .dimensions({numInputFeatures})
                                      .dataType(DataType::FP32)
                                      .build();

    EXPECT_THROW(
        (void)Api::FullyConnected::Builder()
            .network(fp32InputNetwork)
            .featureInput(fp32Input.getFeatureOutput().value())
            .numOutputFeatures(numOutputFeatures)
            .hasBias(false)
            .weightsDataType(DataType::BF16)
            .computeDataType(DataType::FP32)
            .outputDataType(DataType::FP32)
            .noActivation()
            .build(),
        std::invalid_argument);

    Api::Network bf16InputNetwork("fc_rejects_bf16_input_fp32_weights");
    Api::NetworkInput bf16Input = Api::NetworkInput::Builder()
                                      .network(bf16InputNetwork)
                                      .name("input")
                                      .dimensions({numInputFeatures})
                                      .dataType(DataType::BF16)
                                      .build();

    EXPECT_THROW(
        (void)Api::FullyConnected::Builder()
            .network(bf16InputNetwork)
            .featureInput(bf16Input.getFeatureOutput().value())
            .numOutputFeatures(numOutputFeatures)
            .hasBias(false)
            .weightsDataType(DataType::FP32)
            .computeDataType(DataType::FP32)
            .outputDataType(DataType::FP32)
            .noActivation()
            .build(),
        std::invalid_argument);
}


TEST(FullyConnectedApi, BackwardNumericalWithSgdUpdate) {
    constexpr uint32_t batchSize = 4;
    constexpr uint32_t numInputFeatures = 3;
    constexpr uint32_t numOutputFeatures = 2;
    constexpr float learningRate = 0.1f;
    const DataType dataType = DataType::FP32;

    const vector<float> inputValues = {1.0f, -2.0f, 0.5f, 3.0f, -1.5f, 2.0f, -0.25f, 1.25f, -3.0f, 0.75f, -0.5f, 1.5f};
    const vector<float> weightValues = {0.5f, -1.0f, 2.0f, -0.25f, 0.75f, 1.5f};
    const vector<float> biasValues = {0.25f, -0.5f};
    const vector<float> errorInputValues = {1.0f, -0.5f, 0.25f, 2.0f, -1.0f, 1.5f, 0.75f, -0.25f};

    Api::Network network("testNetwork");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({numInputFeatures}).dataType(dataType).build();
    Api::GradientRivet inputRivet = Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(network)
                                 .featureInput(inputRivet.getFeatureOutput().value())
                                 .numOutputFeatures(numOutputFeatures)
                                 .hasBias(true)
                                 .computeDataType(DataType::FP32)
                                 .outputDataType(DataType::FP32)
                                 .noActivation()
                                 .build();
    Api::GradientRivet outputRivet = Api::GradientRivet::Builder().network(network).tensor(fc.getFeatureOutput().value()).build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(outputRivet.getFeatureOutput().value())
                                    .dataType(dataType)
                                    .build();
    shared_ptr<Api::Sgd> sgd = Api::Sgd::Builder().network(network).initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();
    (void)sgd;

    PlacedFullyConnectedFixture fixture = placeSingleFullyConnectedNetwork(network, input, output, fc, batchSize, false);
    Stream stream = fixture.physicalFc->getStreams()[0];
    setParameterTensor(fixture.physicalFc->getParameter("weights"), weightValues, stream);
    setParameterTensor(fixture.physicalFc->getParameter("biases"), biasValues, stream);
    stream.synchronize();

    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, numInputFeatures}));
    writeCpuTensor(featureInHost, inputValues);
    const vector<float> actualForward = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, batchSize);

    ASSERT_GT(fixture.physicalFc->getErrorInputs().size(), 0u);
    ASSERT_TRUE(fixture.physicalFc->getErrorInputs()[0].has_value());
    ASSERT_GT(fixture.physicalFc->getErrorOutputs().size(), 0u);
    ASSERT_TRUE(fixture.physicalFc->getErrorOutputs()[0].has_value());
    ASSERT_TRUE(fixture.physicalFc->getGradientUpdateStream().has_value());

    Impl::Tensor fcErrorInput = fixture.physicalFc->getErrorInputs()[0].value();
    Impl::Tensor fcErrorInputHost = fcErrorInput.clone(cpuPlacement);
    writeCpuTensor(fcErrorInputHost, errorInputValues);
    fcErrorInput.copyFromAsync(fcErrorInputHost, stream);
    fixture.physicalFc->backward(fcErrorInput, batchSize);

    Stream gradientStream = fixture.physicalFc->getGradientUpdateStream().value();
    Impl::Tensor errorOutputHost = copyTensorToCpu(fixture.physicalFc->getErrorOutputs()[0].value(), stream);
    Impl::Tensor weightsAfterHost = copyTensorToCpu(fixture.physicalFc->getParameter("weights")->getStorage().value(), gradientStream);
    Impl::Tensor biasesAfterHost = copyTensorToCpu(fixture.physicalFc->getParameter("biases")->getStorage().value(), gradientStream);
    EXPECT_TRUE(fixture.physicalFc->getParameter("weights")->getOptimizer()->getWeightsGradient().has_value())
        << "FullyConnected shared-backward preparation must materialize the weights gradient.";
    EXPECT_TRUE(fixture.physicalFc->getParameter("biases")->getOptimizer()->getWeightsGradient().has_value())
        << "FullyConnected shared-backward preparation must materialize the biases gradient.";

    stream.synchronize();
    gradientStream.synchronize();

    const vector<float> expectedForward =
        fullyConnectedReference(inputValues, weightValues, biasValues, batchSize, numInputFeatures, numOutputFeatures, true);
    const vector<float> expectedErrorOutput =
        fullyConnectedBackwardErrorReference(errorInputValues, weightValues, batchSize, numInputFeatures, numOutputFeatures);
    const vector<float> expectedWeightsGrad =
        fullyConnectedWeightGradReference(inputValues, errorInputValues, batchSize, numInputFeatures, numOutputFeatures);
    const vector<float> expectedBiasesGrad = fullyConnectedBiasGradReference(errorInputValues, batchSize, numOutputFeatures);
    const vector<float> expectedWeightsAfter = sgdUpdatedReference(weightValues, expectedWeightsGrad, batchSize, learningRate);
    const vector<float> expectedBiasesAfter = sgdUpdatedReference(biasValues, expectedBiasesGrad, batchSize, learningRate);

    expectAllClose(actualForward, expectedForward, 1e-5f, 1e-5f, "feature out");
    expectAllClose(readCpuTensor(errorOutputHost), expectedErrorOutput, 1e-5f, 1e-5f, "error out");
    expectAllClose(readCpuTensor(weightsAfterHost), expectedWeightsAfter, 1e-5f, 1e-5f, "weights after");
    expectAllClose(readCpuTensor(biasesAfterHost), expectedBiasesAfter, 1e-5f, 1e-5f, "biases after");
}

void runLowPrecisionInputsFp32OutputSgd(DataType operandDataType) {
    constexpr uint32_t batchSize = 4;
    constexpr uint32_t numInputFeatures = 3;
    constexpr uint32_t numOutputFeatures = 2;
    constexpr float learningRate = 0.1f;

    const vector<float> inputValues = {
        1.0f, -2.0f, 0.5f,
        3.0f, -1.5f, 2.0f,
        -0.25f, 1.25f, -3.0f,
        0.75f, -0.5f, 1.5f,
    };
    const vector<float> weightValues = {
        0.5f, -1.0f,
        2.0f, -0.25f,
        0.75f, 1.5f,
    };
    const vector<float> biasValues = {0.25f, -0.5f};
    const vector<float> errorInputValues = {
        0.1234f, -0.5678f,
        0.2345f, 1.2345f,
        -0.3456f, 0.7891f,
        0.4567f, -0.1123f,
    };

    Api::Network network(operandDataType == DataType::BF16 ? "fcBf16InputsFp32OutputSgd" : "fcFp16InputsFp32OutputSgd");
    Api::NetworkInput input = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("input")
                                  .dimensions({numInputFeatures})
                                  .dataType(operandDataType)
                                  .build();
    Api::GradientRivet inputRivet =
        Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(network)
                                 .featureInput(inputRivet.getFeatureOutput().value())
                                 .numOutputFeatures(numOutputFeatures)
                                 .hasBias(true)
                                 .weightsDataType(operandDataType)
                                 .computeDataType(DataType::FP32)
                                 .outputDataType(DataType::FP32)
                                 .noActivation()
                                 .build();
    Api::GradientRivet outputRivet =
        Api::GradientRivet::Builder().network(network).tensor(fc.getFeatureOutput().value()).build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(outputRivet.getFeatureOutput().value())
                                    .dataType(DataType::FP32)
                                    .build();
    shared_ptr<Api::Sgd> sgd =
        Api::Sgd::Builder().network(network).initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();
    (void)sgd;

    PlacedFullyConnectedFixture fixture = placeSingleFullyConnectedNetwork(network, input, output, fc, batchSize, false);
    ASSERT_NE(fixture.physicalFc->getParameter("weights"), nullptr);
    ASSERT_NE(fixture.physicalFc->getParameter("biases"), nullptr);
    ASSERT_TRUE(fixture.physicalFc->getParameter("weights")->getStorage().has_value());
    ASSERT_TRUE(fixture.physicalFc->getParameter("biases")->getStorage().has_value());
    ASSERT_NE(fixture.physicalFc->getParameter("weights")->getOptimizer(), nullptr);
    ASSERT_NE(fixture.physicalFc->getParameter("biases")->getOptimizer(), nullptr);
    ASSERT_TRUE(fixture.physicalOutput->getFeatureOutput().has_value());
    ASSERT_EQ(fixture.physicalFc->getErrorInputs().size(), 1u);
    ASSERT_TRUE(fixture.physicalFc->getErrorInputs()[0].has_value());
    ASSERT_EQ(fixture.physicalFc->getErrorOutputs().size(), 1u);
    ASSERT_TRUE(fixture.physicalFc->getErrorOutputs()[0].has_value());
    ASSERT_EQ(fixture.physicalFc->getParameter("weights")->getStorage().value().getDataType(), operandDataType);
    ASSERT_EQ(fixture.physicalFc->getParameter("biases")->getStorage().value().getDataType(), DataType::FP32);
    ASSERT_EQ(fixture.physicalOutput->getFeatureOutput().value().getDataType(), DataType::FP32);
    ASSERT_EQ(fixture.physicalFc->getErrorInputs()[0].value().getDataType(), DataType::FP32);
    ASSERT_EQ(fixture.physicalFc->getErrorOutputs()[0].value().getDataType(), operandDataType);

    Stream stream = fixture.physicalFc->getStreams()[0];
    setParameterTensor(fixture.physicalFc->getParameter("weights"), weightValues, stream);
    setParameterTensor(fixture.physicalFc->getParameter("biases"), biasValues, stream);
    stream.synchronize();

    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(operandDataType, {batchSize, numInputFeatures}));
    writeCpuTensor(featureInHost, inputValues);
    const vector<float> actualForward = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, batchSize);

    Impl::Tensor errorInput = fixture.physicalFc->getErrorInputs()[0].value();
    Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
    writeCpuTensor(errorInputHost, errorInputValues);
    errorInput.copyFromAsync(errorInputHost, stream);
    fixture.physicalFc->backward(errorInput, batchSize);

    ASSERT_TRUE(fixture.physicalFc->getGradientUpdateStream().has_value());
    Stream gradientStream = fixture.physicalFc->getGradientUpdateStream().value();
    Impl::Tensor errorOutputHost = copyTensorToCpu(fixture.physicalFc->getErrorOutputs()[0].value(), stream);
    Impl::Tensor weightsAfterHost =
        copyTensorToCpu(fixture.physicalFc->getParameter("weights")->getStorage().value(), gradientStream);
    Impl::Tensor biasesAfterHost =
        copyTensorToCpu(fixture.physicalFc->getParameter("biases")->getStorage().value(), gradientStream);
    stream.synchronize();
    gradientStream.synchronize();

    const vector<float> effectiveInputs = roundToDataType(inputValues, operandDataType);
    const vector<float> effectiveWeights = roundToDataType(weightValues, operandDataType);
    const vector<float> effectiveMatrixGradient = roundToDataType(errorInputValues, operandDataType);

    const vector<float> expectedForward = fullyConnectedReference(
        effectiveInputs, effectiveWeights, biasValues, batchSize, numInputFeatures, numOutputFeatures, true);
    const vector<float> expectedErrorOutput = roundToDataType(
        fullyConnectedBackwardErrorReference(
            effectiveMatrixGradient, effectiveWeights, batchSize, numInputFeatures, numOutputFeatures),
        operandDataType);
    const vector<float> expectedWeightGradient = roundToDataType(
        fullyConnectedWeightGradReference(
            effectiveInputs, effectiveMatrixGradient, batchSize, numInputFeatures, numOutputFeatures),
        operandDataType);
    const vector<float> expectedBiasGradient =
        fullyConnectedBiasGradReference(errorInputValues, batchSize, numOutputFeatures);
    const vector<float> expectedWeightsAfter = roundToDataType(
        sgdUpdatedReference(effectiveWeights, expectedWeightGradient, batchSize, learningRate), operandDataType);
    const vector<float> expectedBiasesAfter =
        sgdUpdatedReference(biasValues, expectedBiasGradient, batchSize, learningRate);

    const float tolerance = operandDataType == DataType::BF16 ? 4e-2f : 8e-3f;
    expectAllClose(actualForward, expectedForward, tolerance, tolerance, "low-precision/fp32 feature out");
    expectAllClose(readCpuTensor(errorOutputHost), expectedErrorOutput, tolerance, tolerance,
                   "low-precision/fp32 error out");
    expectAllClose(readCpuTensor(weightsAfterHost), expectedWeightsAfter, tolerance, tolerance,
                   "low-precision/fp32 weights after SGD");
    expectAllClose(readCpuTensor(biasesAfterHost), expectedBiasesAfter, 2e-4f, 2e-4f,
                   "low-precision/fp32 biases after SGD");

    EXPECT_TRUE(fixture.physicalFc->getParameter("weights")->getOptimizer()->getWeightsGradient().has_value());
    EXPECT_TRUE(fixture.physicalFc->getParameter("biases")->getOptimizer()->getWeightsGradient().has_value());
}

TEST(FullyConnectedApi, Bf16InputsAndWeightsFp32OutputTrainWithSgd) {
    runLowPrecisionInputsFp32OutputSgd(DataType::BF16);
}

TEST(FullyConnectedApi, Fp16InputsAndWeightsFp32OutputTrainWithSgd) {
    runLowPrecisionInputsFp32OutputSgd(DataType::FP16);
}

// One Adam update of a fully connected layer with BF16 inputs and weights. stateOption: the Adam builder's state
// dtype; nullopt leaves the builder's default (the state follows each parameter's storage: BF16 moments for 16-bit
// storage, FP32 otherwise).
void runBf16InputsAndWeightsFp32OutputAdam(std::optional<DataType> stateOption) {
    constexpr uint32_t batchSize = 3;
    constexpr uint32_t numInputFeatures = 4;
    constexpr uint32_t numOutputFeatures = 3;
    constexpr float alpha = 0.001f;
    constexpr float beta1 = 0.9f;
    constexpr float beta2 = 0.999f;
    constexpr float epsilon = 1e-7f;

    const vector<float> inputValues = {
        1.0f, -2.0f, 0.5f, 0.25f,
        3.0f, -1.5f, 2.0f, -0.75f,
        -0.25f, 1.25f, -3.0f, 0.5f,
    };
    const vector<float> initialWeightValues = {
        0.25f, -0.5f, 0.75f,
        1.0f, -0.25f, 0.5f,
        -0.75f, 0.25f, -0.5f,
        0.5f, 1.0f, -0.25f,
    };
    const vector<float> initialBiasValues = {0.125f, -0.25f, 0.5f};
    const vector<float> errorInputValues = {
        0.1234f, -0.5678f, 1.2345f,
        -0.2345f, 0.7891f, -1.1123f,
        0.4567f, 0.3456f, -0.6789f,
    };

    const auto buildAdam = [&]() {
        Api::Adam::Builder builder;
        builder.alpha(alpha).beta1(beta1).beta2(beta2).epsilon(epsilon);
        if (stateOption.has_value())
            builder.stateDataType(stateOption);
        return builder.build();
    };
    shared_ptr<Api::Adam> weightsAdam = buildAdam();
    shared_ptr<Api::Adam> biasesAdam = buildAdam();

    Api::Network network("fcBf16InputsFp32OutputAdam");
    Api::NetworkInput input = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("input")
                                  .dimensions({numInputFeatures})
                                  .dataType(DataType::BF16)
                                  .build();
    Api::GradientRivet inputRivet =
        Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(network)
                                 .featureInput(inputRivet.getFeatureOutput().value())
                                 .numOutputFeatures(numOutputFeatures)
                                 .hasBias(true)
                                 .weightsDataType(DataType::BF16)
                                 .computeDataType(DataType::FP32)
                                 .outputDataType(DataType::FP32)
                                 .weightsOptimizer(weightsAdam)
                                 .biasesOptimizer(biasesAdam)
                                 .noActivation()
                                 .build();
    Api::GradientRivet outputRivet =
        Api::GradientRivet::Builder().network(network).tensor(fc.getFeatureOutput().value()).build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(outputRivet.getFeatureOutput().value())
                                    .dataType(DataType::FP32)
                                    .build();

    PlacedFullyConnectedFixture fixture = placeSingleFullyConnectedNetwork(network, input, output, fc, batchSize, false);
    ASSERT_NE(fixture.physicalFc->getParameter("weights"), nullptr);
    ASSERT_NE(fixture.physicalFc->getParameter("biases"), nullptr);
    ASSERT_NE(fixture.physicalFc->getParameter("weights")->getOptimizer(), nullptr);
    ASSERT_NE(fixture.physicalFc->getParameter("biases")->getOptimizer(), nullptr);
    ASSERT_EQ(fixture.physicalFc->getErrorInputs().size(), 1u);
    ASSERT_TRUE(fixture.physicalFc->getErrorInputs()[0].has_value());
    ASSERT_EQ(fixture.physicalFc->getErrorOutputs().size(), 1u);
    ASSERT_TRUE(fixture.physicalFc->getErrorOutputs()[0].has_value());
    ASSERT_EQ(fixture.physicalFc->getErrorInputs()[0].value().getDataType(), DataType::FP32);
    ASSERT_EQ(fixture.physicalFc->getErrorOutputs()[0].value().getDataType(), DataType::BF16);
    Stream stream = fixture.physicalFc->getStreams()[0];
    setParameterTensor(fixture.physicalFc->getParameter("weights"), initialWeightValues, stream);
    setParameterTensor(fixture.physicalFc->getParameter("biases"), initialBiasValues, stream);
    stream.synchronize();

    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(DataType::BF16, {batchSize, numInputFeatures}));
    writeCpuTensor(featureInHost, inputValues);
    const vector<float> actualForward = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, batchSize);

    Impl::Tensor errorInput = fixture.physicalFc->getErrorInputs()[0].value();
    Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
    writeCpuTensor(errorInputHost, errorInputValues);
    errorInput.copyFromAsync(errorInputHost, stream);
    fixture.physicalFc->backward(errorInput, batchSize);

    ASSERT_TRUE(fixture.physicalFc->getGradientUpdateStream().has_value());
    Stream gradientStream = fixture.physicalFc->getGradientUpdateStream().value();
    shared_ptr<Impl::Optimizer> physicalWeightsAdam = fixture.physicalFc->getParameter("weights")->getOptimizer();
    shared_ptr<Impl::Optimizer> physicalBiasesAdam = fixture.physicalFc->getParameter("biases")->getOptimizer();
    Impl::Tensor weightsAfterHost =
        copyTensorToCpu(fixture.physicalFc->getParameter("weights")->getStorage().value(), gradientStream);
    Impl::Tensor biasesAfterHost =
        copyTensorToCpu(fixture.physicalFc->getParameter("biases")->getStorage().value(), gradientStream);
    Impl::Tensor weightsMHost = copyTensorToCpu(physicalWeightsAdam->getOptimizerParameterTensor("m"), gradientStream);
    Impl::Tensor weightsVHost = copyTensorToCpu(physicalWeightsAdam->getOptimizerParameterTensor("v"), gradientStream);
    Impl::Tensor biasesMHost = copyTensorToCpu(physicalBiasesAdam->getOptimizerParameterTensor("m"), gradientStream);
    Impl::Tensor biasesVHost = copyTensorToCpu(physicalBiasesAdam->getOptimizerParameterTensor("v"), gradientStream);
    stream.synchronize();
    gradientStream.synchronize();

    // The moments' dtype: the one asked for, or by the parameter's own storage.
    const auto expectedStateDataType = [&](const char* parameterName) {
        if (stateOption.has_value())
            return stateOption.value();
        const DataType storageDataType = fixture.physicalFc->getParameter(parameterName)->getStorage().value().getDataType();
        return Impl::CustomOptimizerStateSpec::isNarrowWeightsDType(storageDataType) ? DataType::BF16 : DataType::FP32;
    };
    const DataType weightsStateDataType = expectedStateDataType("weights");
    const DataType biasesStateDataType = expectedStateDataType("biases");
    EXPECT_EQ(fixture.physicalFc->getParameter("weights")->getStorage().value().getDataType(), DataType::BF16);
    if (!stateOption.has_value()) {
        EXPECT_EQ(weightsStateDataType, DataType::BF16);
    }
    EXPECT_EQ(physicalWeightsAdam->getOptimizerParameterTensor("m").getDataType(), weightsStateDataType);
    EXPECT_EQ(physicalWeightsAdam->getOptimizerParameterTensor("v").getDataType(), weightsStateDataType);
    EXPECT_EQ(physicalBiasesAdam->getOptimizerParameterTensor("m").getDataType(), biasesStateDataType);
    EXPECT_EQ(physicalBiasesAdam->getOptimizerParameterTensor("v").getDataType(), biasesStateDataType);

    const vector<float> effectiveInputs = roundToDataType(inputValues, DataType::BF16);
    const vector<float> effectiveWeights = roundToDataType(initialWeightValues, DataType::BF16);
    const vector<float> effectiveMatrixGradient = roundToDataType(errorInputValues, DataType::BF16);
    const vector<float> expectedForward = fullyConnectedReference(
        effectiveInputs, effectiveWeights, initialBiasValues, batchSize, numInputFeatures, numOutputFeatures, true);
    const vector<float> rawWeightGradient = roundToDataType(
        fullyConnectedWeightGradReference(
            effectiveInputs, effectiveMatrixGradient, batchSize, numInputFeatures, numOutputFeatures),
        DataType::BF16);
    const vector<float> rawBiasGradient =
        fullyConnectedBiasGradReference(errorInputValues, batchSize, numOutputFeatures);

    const float scale = 1.0f / static_cast<float>(batchSize);
    const float alphaT = alpha * std::sqrt(1.0f - beta2) / (1.0f - beta1);
    vector<float> expectedWeightsM(rawWeightGradient.size());
    vector<float> expectedWeightsV(rawWeightGradient.size());
    vector<float> expectedWeightsAfter(rawWeightGradient.size());
    for (uint64_t i = 0; i < rawWeightGradient.size(); ++i) {
        const float g = rawWeightGradient[i] * scale;
        expectedWeightsM[i] = (1.0f - beta1) * g;
        expectedWeightsV[i] = (1.0f - beta2) * g * g;
        expectedWeightsAfter[i] = roundToDataType(
            effectiveWeights[i] - alphaT * expectedWeightsM[i] / (std::sqrt(expectedWeightsV[i]) + epsilon),
            DataType::BF16);
    }
    vector<float> expectedBiasesM(rawBiasGradient.size());
    vector<float> expectedBiasesV(rawBiasGradient.size());
    vector<float> expectedBiasesAfter(rawBiasGradient.size());
    for (uint64_t i = 0; i < rawBiasGradient.size(); ++i) {
        const float g = rawBiasGradient[i] * scale;
        expectedBiasesM[i] = (1.0f - beta1) * g;
        expectedBiasesV[i] = (1.0f - beta2) * g * g;
        expectedBiasesAfter[i] =
            initialBiasValues[i] - alphaT * expectedBiasesM[i] / (std::sqrt(expectedBiasesV[i]) + epsilon);
    }

    // A moment stored in BF16 is one of the two BF16 values around the FP32 one: up to 2^-7 of it away.
    const auto stateRtol = [](DataType stateDataType, float fp32Rtol) { return stateDataType == DataType::BF16 ? 1e-2f : fp32Rtol; };

    expectAllClose(actualForward, expectedForward, 4e-2f, 4e-2f, "bf16/fp32 Adam feature out");
    expectAllClose(readCpuTensor(weightsMHost), expectedWeightsM, 4e-3f, stateRtol(weightsStateDataType, 4e-3f), "bf16/fp32 Adam weights m");
    expectAllClose(readCpuTensor(weightsVHost), expectedWeightsV, 4e-3f, stateRtol(weightsStateDataType, 4e-3f), "bf16/fp32 Adam weights v");
    expectAllClose(readCpuTensor(weightsAfterHost), expectedWeightsAfter, 4e-2f, 4e-2f,
                   "bf16/fp32 Adam weights after");
    expectAllClose(readCpuTensor(biasesMHost), expectedBiasesM, 2e-4f, stateRtol(biasesStateDataType, 2e-4f), "bf16/fp32 Adam biases m");
    expectAllClose(readCpuTensor(biasesVHost), expectedBiasesV, 2e-4f, stateRtol(biasesStateDataType, 2e-4f), "bf16/fp32 Adam biases v");
    expectAllClose(readCpuTensor(biasesAfterHost), expectedBiasesAfter, 2e-4f, 2e-4f,
                   "bf16/fp32 Adam biases after");

    EXPECT_TRUE(physicalWeightsAdam->getWeightsGradient().has_value());
    EXPECT_TRUE(physicalBiasesAdam->getWeightsGradient().has_value());
}

TEST(FullyConnectedApi, Bf16InputsAndWeightsFp32OutputTrainWithAdamAndFp32State) {
    runBf16InputsAndWeightsFp32OutputAdam(DataType::FP32);
}

// The default: the weights' moments are BF16 here, stored through the stochastic rounding by the layer's own update.
TEST(FullyConnectedApi, Bf16InputsAndWeightsFp32OutputTrainWithAdamAndStateByTheWeights) {
    runBf16InputsAndWeightsFp32OutputAdam(std::nullopt);
}

void runFullyConnectedAdamThreePasses(bool hasBias) {
    constexpr uint32_t batchSize = 3;
    constexpr uint32_t numInputFeatures = 4;
    constexpr uint32_t numOutputFeatures = 3;

    constexpr float alpha = 0.001f;
    constexpr float beta1 = 0.9f;
    constexpr float beta2 = 0.999f;
    constexpr float epsilon = 1e-7f;

    const DataType dataType = DataType::FP32;

    const vector<float> initialWeightValues = {
        0.25f,
        -0.50f,
        0.75f,
        1.00f,
        -0.25f,
        0.50f,
        -0.75f,
        0.30f,
        -0.60f,
        0.40f,
        0.90f,
        -0.20f,
    };

    const vector<float> initialBiasValues = hasBias ? vector<float>{0.10f, -0.20f, 0.30f} : vector<float>{};

    const vector<vector<float>> inputValuesByPass = {
        {
            1.00f,
            -2.00f,
            0.50f,
            0.25f,
            3.00f,
            -1.50f,
            2.00f,
            -0.75f,
            -0.25f,
            1.25f,
            -3.00f,
            0.50f,
        },
        {
            -1.00f,
            0.75f,
            2.25f,
            -0.50f,
            0.50f,
            -2.50f,
            1.00f,
            1.50f,
            2.00f,
            0.25f,
            -1.25f,
            -0.75f,
        },
        {
            1.50f,
            0.50f,
            -0.25f,
            2.00f,
            -2.00f,
            1.75f,
            0.75f,
            -1.50f,
            0.25f,
            -0.50f,
            1.25f,
            3.00f,
        },
    };

    const vector<vector<float>> errorInputValuesByPass = {
        {
            0.50f,
            -1.00f,
            1.50f,
            -0.25f,
            0.75f,
            -1.25f,
            1.00f,
            0.25f,
            -0.50f,
        },
        {
            -1.50f,
            0.50f,
            0.25f,
            1.25f,
            -0.75f,
            1.00f,
            0.50f,
            1.50f,
            -1.00f,
        },
        {
            0.75f,
            1.25f,
            -0.25f,
            -1.00f,
            0.50f,
            1.75f,
            1.50f,
            -1.25f,
            0.25f,
        },
    };

    shared_ptr<Api::Adam> weightsAdam = Api::Adam::Builder().alpha(alpha).beta1(beta1).beta2(beta2).epsilon(epsilon).build();
    shared_ptr<Api::Adam> biasesAdam =
        hasBias ? Api::Adam::Builder().alpha(alpha).beta1(beta1).beta2(beta2).epsilon(epsilon).build() : nullptr;

    Api::Network network(hasBias ? "fullyConnectedAdamThreePassesWithBias" : "fullyConnectedAdamThreePassesWithoutBias");

    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({numInputFeatures}).dataType(dataType).build();

    Api::GradientRivet inputRivet = Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();

    Api::FullyConnected::Builder fcBuilder;
    fcBuilder.network(network)
        .featureInput(inputRivet.getFeatureOutput().value())
        .numOutputFeatures(numOutputFeatures)
        .hasBias(hasBias)
        .weightsDataType(dataType)
        .computeDataType(DataType::FP32)
        .outputDataType(dataType)
        .weightsOptimizer(weightsAdam)
        .noActivation();

    if (hasBias)
        fcBuilder.biasesOptimizer(biasesAdam);

    Api::FullyConnected fc = fcBuilder.build();

    Api::GradientRivet outputRivet = Api::GradientRivet::Builder().network(network).tensor(fc.getFeatureOutput().value()).build();

    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(outputRivet.getFeatureOutput().value())
                                    .dataType(dataType)
                                    .build();

    PlacedFullyConnectedFixture fixture = placeSingleFullyConnectedNetwork(network, input, output, fc, batchSize, false);

    ASSERT_NE(fixture.physicalFc->getParameter("weights"), nullptr);
    ASSERT_NE(fixture.physicalFc->getParameter("weights")->getOptimizer(), nullptr);
    ASSERT_TRUE(fixture.physicalFc->getParameter("weights")->getStorage().has_value());

    if (hasBias) {
        ASSERT_NE(fixture.physicalFc->getParameter("biases"), nullptr);
        ASSERT_NE(fixture.physicalFc->getParameter("biases")->getOptimizer(), nullptr);
        ASSERT_TRUE(fixture.physicalFc->getParameter("biases")->getStorage().has_value());
    }

    Stream stream = fixture.physicalFc->getStreams()[0];
    setParameterTensor(fixture.physicalFc->getParameter("weights"), initialWeightValues, stream);
    if (hasBias)
        setParameterTensor(fixture.physicalFc->getParameter("biases"), initialBiasValues, stream);
    stream.synchronize();

    const vector<FullyConnectedAdamPassReference> references = computeFullyConnectedAdamReferenceSequence(inputValuesByPass,
                                                                                                          errorInputValuesByPass,
                                                                                                          initialWeightValues,
                                                                                                          initialBiasValues,
                                                                                                          batchSize,
                                                                                                          numInputFeatures,
                                                                                                          numOutputFeatures,
                                                                                                          hasBias,
                                                                                                          alpha,
                                                                                                          beta1,
                                                                                                          beta2,
                                                                                                          epsilon);

    ASSERT_EQ(references.size(), inputValuesByPass.size());

    ASSERT_GT(fixture.physicalFc->getErrorInputs().size(), 0u);
    ASSERT_TRUE(fixture.physicalFc->getErrorInputs()[0].has_value());
    ASSERT_GT(fixture.physicalFc->getErrorOutputs().size(), 0u);
    ASSERT_TRUE(fixture.physicalFc->getErrorOutputs()[0].has_value());
    ASSERT_TRUE(fixture.physicalFc->getGradientUpdateStream().has_value());

    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, numInputFeatures}));
    Impl::Tensor fcErrorInput = fixture.physicalFc->getErrorInputs()[0].value();
    Impl::Tensor fcErrorInputHost = fcErrorInput.clone(cpuPlacement);

    shared_ptr<Impl::Optimizer> physicalWeightsAdam = fixture.physicalFc->getParameter("weights")->getOptimizer();
    shared_ptr<Impl::Optimizer> physicalBiasesAdam = hasBias ? fixture.physicalFc->getParameter("biases")->getOptimizer() : nullptr;

    for (uint64_t pass = 0; pass < inputValuesByPass.size(); ++pass) {
        SCOPED_TRACE(::testing::Message() << "pass=" << pass << " hasBias=" << hasBias);

        writeCpuTensor(featureInHost, inputValuesByPass[pass]);

        const vector<float> actualFeatureOut = runForward(*fixture.physicalInput, *fixture.physicalOutput, featureInHost, batchSize);

        writeCpuTensor(fcErrorInputHost, errorInputValuesByPass[pass]);
        fcErrorInput.copyFromAsync(fcErrorInputHost, stream);
        fixture.physicalFc->backward(fcErrorInput, batchSize);

        Stream gradientStream = fixture.physicalFc->getGradientUpdateStream().value();

        Impl::Tensor errorOutputHost = copyTensorToCpu(fixture.physicalFc->getErrorOutputs()[0].value(), stream);
        EXPECT_TRUE(physicalWeightsAdam->getWeightsGradient().has_value())
            << "FullyConnected must keep the Adam weights gradient materialized.";
        Impl::Tensor weightsAfterHost = copyTensorToCpu(fixture.physicalFc->getParameter("weights")->getStorage().value(), gradientStream);
        Impl::Tensor weightsMHost = copyTensorToCpu(physicalWeightsAdam->getOptimizerParameterTensor("m"), gradientStream);
        Impl::Tensor weightsVHost = copyTensorToCpu(physicalWeightsAdam->getOptimizerParameterTensor("v"), gradientStream);

        stream.synchronize();
        gradientStream.synchronize();

        const FullyConnectedAdamPassReference& reference = references[pass];

        expectAllClose(actualFeatureOut, reference.featureOut, 2e-4f, 2e-4f, "feature out");
        expectAllClose(readCpuTensor(errorOutputHost), reference.errorOut, 2e-4f, 2e-4f, "error out");
        expectAllClose(readCpuTensor(weightsMHost), reference.weightsM, 2e-4f, 2e-4f, "weights m");
        expectAllClose(readCpuTensor(weightsVHost), reference.weightsV, 2e-4f, 2e-4f, "weights v");
        expectAllClose(readCpuTensor(weightsAfterHost), reference.weightsAfter, 2e-4f, 2e-4f, "weights after");

        if (hasBias) {
            ASSERT_NE(physicalBiasesAdam, nullptr);

            EXPECT_TRUE(physicalBiasesAdam->getWeightsGradient().has_value())
                << "FullyConnected must keep the Adam biases gradient materialized.";
            Impl::Tensor biasesAfterHost =
                copyTensorToCpu(fixture.physicalFc->getParameter("biases")->getStorage().value(), gradientStream);
            Impl::Tensor biasesMHost = copyTensorToCpu(physicalBiasesAdam->getOptimizerParameterTensor("m"), gradientStream);
            Impl::Tensor biasesVHost = copyTensorToCpu(physicalBiasesAdam->getOptimizerParameterTensor("v"), gradientStream);

            gradientStream.synchronize();

            expectAllClose(readCpuTensor(biasesMHost), reference.biasesM, 2e-4f, 2e-4f, "biases m");
            expectAllClose(readCpuTensor(biasesVHost), reference.biasesV, 2e-4f, 2e-4f, "biases v");
            expectAllClose(readCpuTensor(biasesAfterHost), reference.biasesAfter, 2e-4f, 2e-4f, "biases after");
        }
    }
}

TEST(FullyConnectedApi, AdamThreePassesForwardBackwardAndUpdateWithBias) { runFullyConnectedAdamThreePasses(true); }

TEST(FullyConnectedApi, AdamThreePassesForwardBackwardAndUpdateWithoutBias) { runFullyConnectedAdamThreePasses(false); }


TEST(FullyConnectedApi, FirstClassResidualConfigurationSaveLoadRoundTrip) {
    constexpr uint32_t numFeatures = 4;
    constexpr float dropoutProbability = 0.25f;
    constexpr int64_t dropoutSeed = 1234567;
    const DataType dataType = DataType::FP32;
    const std::string networkName = "fc_first_class_residual_round_trip";
    std::filesystem::path archiveDir = makeUniqueTestArchiveDir(networkName);

    try {
        Api::Network network(networkName);
        Api::NetworkInput input = Api::NetworkInput::Builder()
                                      .network(network)
                                      .name("input")
                                      .dimensions({numFeatures})
                                      .dataType(dataType)
                                      .build();
        Api::NetworkInput residual = Api::NetworkInput::Builder()
                                         .network(network)
                                         .name("residual")
                                         .dimensions({numFeatures})
                                         .dataType(dataType)
                                         .build();
        Api::FullyConnected fc = Api::FullyConnected::Builder()
                                     .network(network)
                                     .featureInput(input.getFeatureOutput().value())
                                     .numOutputFeatures(numFeatures)
                                     .hasBias(false)
                                     .weightsDataType(dataType)
                                     .computeDataType(dataType)
                                     .outputDataType(dataType)
                                     .noActivation()
                                     .residualInput(residual.getFeatureOutput().value())
                                     .outputDropoutProbability(dropoutProbability)
                                     .outputDropoutSeed(dropoutSeed)
                                     .build();
        Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                        .network(network)
                                        .name("output")
                                        .inputTensor(fc.getFeatureOutput().value())
                                        .dataType(dataType)
                                        .build();
        (void)output;

        EXPECT_TRUE(fc.getUseResidual());
        ASSERT_TRUE(fc.getResidualInput().has_value());
        EXPECT_EQ(fc.getResidualInput()->getOriginalId(), residual.getFeatureOutput()->getOriginalId());
        EXPECT_FLOAT_EQ(fc.getOutputDropoutProbability(), dropoutProbability);
        EXPECT_EQ(fc.getOutputDropoutSeed(), dropoutSeed);
        const nlohmann::json before = fc.architectureJson();
        EXPECT_EQ(before.at("version").get<string>(), "1.0.0");
        EXPECT_TRUE(before.at("use_residual").get<bool>());
        EXPECT_FLOAT_EQ(before.at("output_dropout_probability").get<float>(), dropoutProbability);
        EXPECT_EQ(before.at("output_dropout_seed").get<int64_t>(), dropoutSeed);

        network.save(archiveDir.string(), true);

        Api::Network loadedNetwork(networkName);
        loadedNetwork.load(archiveDir.string());
        std::shared_ptr<Api::FullyConnected> loadedFc = findOnlyLayerOfType<Api::FullyConnected>(loadedNetwork);
        ASSERT_NE(loadedFc, nullptr);
        EXPECT_TRUE(loadedFc->getUseResidual());
        ASSERT_TRUE(loadedFc->getResidualInput().has_value());
        EXPECT_EQ(loadedFc->getResidualInput()->getDimensions(), (vector<uint64_t>{numFeatures}));
        EXPECT_EQ(loadedFc->getResidualInput()->getDataType(), dataType);
        EXPECT_FLOAT_EQ(loadedFc->getOutputDropoutProbability(), dropoutProbability);
        EXPECT_EQ(loadedFc->getOutputDropoutSeed(), dropoutSeed);
        EXPECT_EQ(loadedFc->architectureJson().at("version").get<string>(), "1.0.0");
    } catch (...) {
        std::filesystem::remove_all(archiveDir);
        throw;
    }
    std::filesystem::remove_all(archiveDir);
}

TEST(FullyConnectedApi, FirstClassResidualRunsForwardBackwardAndUpdatesWeights) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t numInputFeatures = 3;
    constexpr uint32_t numOutputFeatures = 2;
    constexpr float learningRate = 0.1f;
    const DataType dataType = DataType::FP32;

    const vector<float> inputValues = {
        1.0f, -2.0f, 0.5f,
        -1.5f, 0.25f, 2.0f,
    };
    const vector<float> residualValues = {
        0.25f, -0.50f,
        1.25f, 0.75f,
    };
    const vector<float> upstreamErrors = {
        0.5f, -1.0f,
        1.5f, -0.25f,
    };
    const vector<float> initialWeights = {
        0.25f, -0.50f,
        0.75f, 1.00f,
        -0.25f, 0.50f,
    };

    shared_ptr<Api::Sgd> weightsSgd =
        Api::Sgd::Builder().initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();

    Api::Network network("fullyConnectedFirstClassResidualForwardBackward");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({numInputFeatures}).dataType(dataType).build();
    Api::NetworkInput residual =
        Api::NetworkInput::Builder().network(network).name("residual").dimensions({numOutputFeatures}).dataType(dataType).build();
    Api::GradientRivet inputRivet =
        Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
    Api::GradientRivet residualRivet =
        Api::GradientRivet::Builder().network(network).tensor(residual.getFeatureOutput().value()).build();

    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(network)
                                 .featureInput(inputRivet.getFeatureOutput().value())
                                 .numOutputFeatures(numOutputFeatures)
                                 .hasBias(false)
                                 .weightsDataType(dataType)
                                 .computeDataType(dataType)
                                 .outputDataType(dataType)
                                 .weightsOptimizer(weightsSgd)
                                 .noActivation()
                                 .residualInput(residualRivet.getFeatureOutput().value())
                                 .build();
    Api::GradientRivet outputRivet =
        Api::GradientRivet::Builder().network(network).tensor(fc.getFeatureOutput().value()).build();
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
    auto physicalFc = dynamic_pointer_cast<Impl::CustomLayer>(stampedNetwork.getPhysicalLayerFromApiLayer(fc.getId()));
    ASSERT_NE(physicalInput, nullptr);
    ASSERT_NE(physicalResidual, nullptr);
    ASSERT_NE(physicalOutput, nullptr);
    ASSERT_NE(physicalFc, nullptr);
    ASSERT_TRUE(physicalFc->getGradientUpdateStream().has_value());

    Stream stream = physicalFc->getStreams()[0];
    Stream gradientStream = physicalFc->getGradientUpdateStream().value();
    setParameterTensor(physicalFc->getParameter("weights"), initialWeights, stream);
    stream.synchronize();

    Impl::Tensor inputHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, numInputFeatures}));
    Impl::Tensor residualHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, numOutputFeatures}));
    writeCpuTensor(inputHost, inputValues);
    writeCpuTensor(residualHost, residualValues);

    physicalInput->forward(inputHost, false, batchSize);
    physicalResidual->forward(residualHost, false, batchSize);
    physicalOutput->getOutputReadyEvent().synchronize();

    vector<float> expectedForward =
        fullyConnectedReference(inputValues, initialWeights, {}, batchSize, numInputFeatures, numOutputFeatures, false);
    for (uint64_t i = 0; i < expectedForward.size(); ++i) expectedForward[i] += residualValues[i];
    expectAllClose(readCpuTensor(physicalOutput->getFeatureOutput().value()), expectedForward, 2e-4f, 2e-4f,
                   "fully connected first-class residual forward");

    ASSERT_EQ(physicalFc->getErrorInputs().size(), 1u);
    ASSERT_TRUE(physicalFc->getErrorInputs()[0].has_value());
    ASSERT_EQ(physicalFc->getErrorOutputs().size(), 2u);
    ASSERT_TRUE(physicalFc->getErrorOutputs()[0].has_value());
    ASSERT_TRUE(physicalFc->getErrorOutputs()[1].has_value());

    Impl::Tensor errorInput = physicalFc->getErrorInputs()[0].value();
    Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
    writeCpuTensor(errorInputHost, upstreamErrors);
    errorInput.copyFromAsync(errorInputHost, stream);
    physicalFc->backward(errorInput, batchSize);

    Impl::Tensor primaryErrorOutputHost = copyTensorToCpu(physicalFc->getErrorOutputs()[0].value(), stream);
    Impl::Tensor residualErrorOutputHost = copyTensorToCpu(physicalFc->getErrorOutputs()[1].value(), stream);
    Impl::Tensor weightsAfterHost = copyTensorToCpu(physicalFc->getParameter("weights")->getStorage().value(), gradientStream);
    stream.synchronize();
    gradientStream.synchronize();

    const vector<float> expectedPrimaryError =
        fullyConnectedBackwardErrorReference(upstreamErrors, initialWeights, batchSize, numInputFeatures, numOutputFeatures);
    const vector<float> expectedWeightsGrad =
        fullyConnectedWeightGradReference(inputValues, upstreamErrors, batchSize, numInputFeatures, numOutputFeatures);
    const vector<float> expectedWeightsAfter =
        sgdUpdatedReference(initialWeights, expectedWeightsGrad, batchSize, learningRate);

    expectAllClose(readCpuTensor(primaryErrorOutputHost), expectedPrimaryError, 2e-4f, 2e-4f,
                   "fully connected first-class residual primary error");
    expectAllClose(readCpuTensor(residualErrorOutputHost), upstreamErrors, 2e-4f, 2e-4f,
                   "fully connected first-class residual identity gradient");
    expectAllClose(readCpuTensor(weightsAfterHost), expectedWeightsAfter, 2e-4f, 2e-4f,
                   "fully connected first-class residual weights update");
}

TEST(FullyConnectedApi, OutputDropoutResidualUsesResidualPlusDroppedFcAndIdentityResidualGradient) {
    constexpr uint32_t batchSize = 4;
    constexpr uint32_t numFeatures = 4;
    constexpr float probability = 0.5f;
    const DataType dataType = DataType::FP32;

    const vector<float> inputValues = {
        1.0f, 2.0f, 3.0f, 4.0f,
        5.0f, 6.0f, 7.0f, 8.0f,
        9.0f, 10.0f, 11.0f, 12.0f,
        13.0f, 14.0f, 15.0f, 16.0f,
    };
    const vector<float> residualValues = {
        0.25f, -0.5f, 0.75f, -1.0f,
        1.25f, -1.5f, 1.75f, -2.0f,
        2.25f, -2.5f, 2.75f, -3.0f,
        3.25f, -3.5f, 3.75f, -4.0f,
    };
    const vector<float> identityWeights = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f,
    };
    const vector<float> upstreamErrors(batchSize * numFeatures, 1.0f);

    shared_ptr<Api::Sgd> weightsSgd =
        Api::Sgd::Builder().initialLearningRate(0.01f).decay(0.0f).momentum(0.0f).build();

    Api::Network network("fullyConnectedOutputDropoutResidual");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({numFeatures}).dataType(dataType).build();
    Api::NetworkInput residual =
        Api::NetworkInput::Builder().network(network).name("residual").dimensions({numFeatures}).dataType(dataType).build();
    Api::GradientRivet inputRivet =
        Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
    Api::GradientRivet residualRivet =
        Api::GradientRivet::Builder().network(network).tensor(residual.getFeatureOutput().value()).build();

    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(network)
                                 .featureInput(inputRivet.getFeatureOutput().value())
                                 .numOutputFeatures(numFeatures)
                                 .hasBias(false)
                                 .weightsDataType(dataType)
                                 .computeDataType(dataType)
                                 .outputDataType(dataType)
                                 .weightsOptimizer(weightsSgd)
                                 .noActivation()
                                 .residualInput(residualRivet.getFeatureOutput().value())
                                 .outputDropoutProbability(probability)
                                 .outputDropoutSeed(987654321)
                                 .build();
    Api::GradientRivet outputRivet =
        Api::GradientRivet::Builder().network(network).tensor(fc.getFeatureOutput().value()).build();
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
    auto physicalFc = dynamic_pointer_cast<Impl::CustomLayer>(stampedNetwork.getPhysicalLayerFromApiLayer(fc.getId()));
    ASSERT_NE(physicalInput, nullptr);
    ASSERT_NE(physicalResidual, nullptr);
    ASSERT_NE(physicalOutput, nullptr);
    ASSERT_NE(physicalFc, nullptr);

    Stream stream = physicalFc->getStreams()[0];
    setParameterTensor(physicalFc->getParameter("weights"), identityWeights, stream);
    stream.synchronize();

    Impl::Tensor inputHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, numFeatures}));
    Impl::Tensor residualHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, numFeatures}));
    writeCpuTensor(inputHost, inputValues);
    writeCpuTensor(residualHost, residualValues);

    physicalInput->forward(inputHost, false, batchSize);
    physicalResidual->forward(residualHost, false, batchSize);
    physicalOutput->getOutputReadyEvent().synchronize();

    const vector<float> actualOutput = readCpuTensor(physicalOutput->getFeatureOutput().value());
    vector<bool> kept(actualOutput.size(), false);
    bool sawKept = false;
    bool sawDropped = false;
    for (uint64_t i = 0; i < actualOutput.size(); ++i) {
        const float branch = actualOutput[i] - residualValues[i];
        const float keptValue = 2.0f * inputValues[i];
        if (std::fabs(branch - keptValue) <= 2e-4f) {
            kept[i] = true;
            sawKept = true;
        } else {
            EXPECT_NEAR(branch, 0.0f, 2e-4f) << "dropout branch mismatch at index " << i;
            sawDropped = true;
        }
    }
    EXPECT_TRUE(sawKept);
    EXPECT_TRUE(sawDropped);

    ASSERT_EQ(physicalFc->getErrorInputs().size(), 1u);
    ASSERT_TRUE(physicalFc->getErrorInputs()[0].has_value());
    ASSERT_EQ(physicalFc->getErrorOutputs().size(), 2u);
    ASSERT_TRUE(physicalFc->getErrorOutputs()[0].has_value());
    ASSERT_TRUE(physicalFc->getErrorOutputs()[1].has_value());

    Impl::Tensor errorInput = physicalFc->getErrorInputs()[0].value();
    Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
    writeCpuTensor(errorInputHost, upstreamErrors);
    errorInput.copyFromAsync(errorInputHost, stream);
    physicalFc->backward(errorInput, batchSize);

    const vector<float> inputGradient = readCpuTensor(copyTensorToCpu(physicalFc->getErrorOutputs()[0].value(), stream));
    const vector<float> residualGradient = readCpuTensor(copyTensorToCpu(physicalFc->getErrorOutputs()[1].value(), stream));
    stream.synchronize();

    ASSERT_EQ(inputGradient.size(), kept.size());
    for (uint64_t i = 0; i < inputGradient.size(); ++i) {
        EXPECT_NEAR(inputGradient[i], kept[i] ? 2.0f : 0.0f, 2e-4f) << "input gradient mismatch at index " << i;
        EXPECT_NEAR(residualGradient[i], 1.0f, 2e-4f) << "residual gradient mismatch at index " << i;
    }
}


TEST(FullyConnectedApi, RaggedFirstClassResidualWidthChangingProjectionPlacesForTraining) {
    constexpr uint32_t batchSize = 2;
    Api::Network network("raggedFcResidualWidthChangingProjectionTraining");
    Api::RaggedTensor feature = Api::RaggedNetworkInput::Builder()
                                    .network(network)
                                    .name("feature")
                                    .valuesDataType(DataType::BF16)
                                    .offsetsDataType(DataType::UINT32)
                                    .trailingDimensions({4})
                                    .maxValuesPerRow(4).build();

    shared_ptr<Api::Sgd> expandSgd =
        Api::Sgd::Builder().initialLearningRate(0.01f).decay(0.0f).momentum(0.0f).build();
    Api::FullyConnected expand = Api::FullyConnected::Builder()
                                     .network(network)
                                     .featureInput(feature)
                                     .numOutputFeatures(12)
                                     .hasBias(false)
                                     .weightsDataType(DataType::BF16)
                                     .computeDataType(DataType::FP32)
                                     .outputDataType(DataType::BF16)
                                     .weightsOptimizer(expandSgd)
                                     .noActivation()
                                     .build();
    ASSERT_TRUE(expand.getRaggedFeatureOutput().has_value());
    EXPECT_EQ(expand.getRaggedFeatureOutput()->getRowPartitionToken(), feature.getRowPartitionToken());

    shared_ptr<Api::Sgd> projectSgd =
        Api::Sgd::Builder().initialLearningRate(0.01f).decay(0.0f).momentum(0.0f).build();
    Api::FullyConnected project = Api::FullyConnected::Builder()
                                      .network(network)
                                      .featureInput(expand.getRaggedFeatureOutput().value())
                                      .numOutputFeatures(4)
                                      .hasBias(false)
                                      .weightsDataType(DataType::BF16)
                                      .computeDataType(DataType::FP32)
                                      .outputDataType(DataType::BF16)
                                      .weightsOptimizer(projectSgd)
                                      .noActivation()
                                      .residualInput(feature)
                                      .outputDropoutProbability(0.0f)
                                      .build();
    ASSERT_TRUE(project.getRaggedFeatureOutput().has_value());
    EXPECT_EQ(project.getRaggedFeatureOutput()->getRowPartitionToken(), feature.getRowPartitionToken());
    (void)Api::RaggedNetworkOutput::Builder()
        .network(network)
        .name("output")
        .inputTensor(project.getRaggedFeatureOutput().value())
        .build();

    shared_ptr<Api::PlacedNetwork> placed;
    ASSERT_NO_THROW(placed = network.place(batchSize, /*inferenceOnly=*/false));
    ASSERT_NE(placed, nullptr);
}

TEST(FullyConnectedApi, RaggedFirstClassResidualWidthChangingProjectionWithOutputDropoutPlacesForTraining) {
    constexpr uint32_t batchSize = 2;
    Api::Network network("raggedFcResidualWidthChangingProjectionDropoutTraining");
    Api::RaggedTensor feature = Api::RaggedNetworkInput::Builder()
                                    .network(network)
                                    .name("feature")
                                    .valuesDataType(DataType::BF16)
                                    .offsetsDataType(DataType::UINT32)
                                    .trailingDimensions({4})
                                    .maxValuesPerRow(4).build();

    shared_ptr<Api::Sgd> expandSgd =
        Api::Sgd::Builder().initialLearningRate(0.01f).decay(0.0f).momentum(0.0f).build();
    Api::FullyConnected expand = Api::FullyConnected::Builder()
                                     .network(network)
                                     .featureInput(feature)
                                     .numOutputFeatures(12)
                                     .hasBias(false)
                                     .weightsDataType(DataType::BF16)
                                     .computeDataType(DataType::FP32)
                                     .outputDataType(DataType::BF16)
                                     .weightsOptimizer(expandSgd)
                                     .noActivation()
                                     .build();
    ASSERT_TRUE(expand.getRaggedFeatureOutput().has_value());

    shared_ptr<Api::Sgd> projectSgd =
        Api::Sgd::Builder().initialLearningRate(0.01f).decay(0.0f).momentum(0.0f).build();
    Api::FullyConnected project = Api::FullyConnected::Builder()
                                      .network(network)
                                      .featureInput(expand.getRaggedFeatureOutput().value())
                                      .numOutputFeatures(4)
                                      .hasBias(false)
                                      .weightsDataType(DataType::BF16)
                                      .computeDataType(DataType::FP32)
                                      .outputDataType(DataType::BF16)
                                      .weightsOptimizer(projectSgd)
                                      .noActivation()
                                      .residualInput(feature)
                                      .outputDropoutProbability(0.1f)
                                      .outputDropoutSeed(3333)
                                      .build();
    ASSERT_TRUE(project.getRaggedFeatureOutput().has_value());
    EXPECT_EQ(project.getRaggedFeatureOutput()->getRowPartitionToken(), feature.getRowPartitionToken());
    (void)Api::RaggedNetworkOutput::Builder()
        .network(network)
        .name("output")
        .inputTensor(project.getRaggedFeatureOutput().value())
        .build();

    shared_ptr<Api::PlacedNetwork> placed;
    ASSERT_NO_THROW(placed = network.place(batchSize, /*inferenceOnly=*/false));
    ASSERT_NE(placed, nullptr);
}

TEST(FullyConnectedApi, RaggedFirstClassResidualOutputDropoutPlacesForTraining) {
    constexpr uint32_t batchSize = 2;
    Api::Network network("raggedFcResidualOutputDropoutTraining");
    Api::RaggedTensor feature = Api::RaggedNetworkInput::Builder()
                                    .network(network)
                                    .name("feature")
                                    .valuesDataType(DataType::BF16)
                                    .offsetsDataType(DataType::UINT32)
                                    .trailingDimensions({4})
                                    .maxValuesPerRow(4).build();
    Api::DropOut residualIdentity =
        Api::DropOut::Builder().network(network).featureInput(feature).dropProportion(0.0f).build();
    ASSERT_TRUE(residualIdentity.getRaggedFeatureOutput().has_value());

    shared_ptr<Api::Sgd> weightsSgd =
        Api::Sgd::Builder().initialLearningRate(0.01f).decay(0.0f).momentum(0.0f).build();
    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(network)
                                 .featureInput(feature)
                                 .numOutputFeatures(4)
                                 .hasBias(false)
                                 .weightsDataType(DataType::BF16)
                                 .computeDataType(DataType::FP32)
                                 .outputDataType(DataType::BF16)
                                 .weightsOptimizer(weightsSgd)
                                 .noActivation()
                                 .residualInput(residualIdentity.getRaggedFeatureOutput().value())
                                 .outputDropoutProbability(0.1f)
                                 .outputDropoutSeed(2222)
                                 .build();
    ASSERT_TRUE(fc.getRaggedFeatureOutput().has_value());
    // Residual + dropout adds no fields beyond output_dropout_probability/seed.
    EXPECT_EQ(fc.architectureJson().at("version"), "1.0.0");
    EXPECT_FLOAT_EQ(fc.architectureJson().at("output_dropout_probability").get<float>(), 0.1f);
    EXPECT_EQ(fc.getRaggedFeatureOutput()->getRowPartitionToken(), feature.getRowPartitionToken());
    (void)Api::RaggedNetworkOutput::Builder()
        .network(network)
        .name("output")
        .inputTensor(fc.getRaggedFeatureOutput().value())
        .build();

    shared_ptr<Api::PlacedNetwork> placed;
    ASSERT_NO_THROW(placed = network.place(batchSize, /*inferenceOnly=*/false));
    ASSERT_NE(placed, nullptr);
    auto physicalFc = dynamic_pointer_cast<Impl::RaggedFullyConnected>(
        placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(fc.getId()));
    ASSERT_NE(physicalFc, nullptr);
    EXPECT_TRUE(physicalFc->isTrainingDropoutEnabled());
}

TEST(FullyConnectedApi, RaggedFirstClassResidualOutputDropoutWithDownstreamLossPlacesForTraining) {
    constexpr uint32_t batchSize = 2;
    Api::Network network("raggedFcResidualOutputDropoutDownstreamLossTraining");
    Api::RaggedTensor feature = Api::RaggedNetworkInput::Builder()
                                    .network(network)
                                    .name("feature")
                                    .valuesDataType(DataType::BF16)
                                    .offsetsDataType(DataType::UINT32)
                                    .trailingDimensions({4})
                                    .maxValuesPerRow(4).build();

    shared_ptr<Api::Sgd> weightsSgd =
        Api::Sgd::Builder().initialLearningRate(0.01f).decay(0.0f).momentum(0.0f).build();
    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(network)
                                 .featureInput(feature)
                                 .numOutputFeatures(4)
                                 .hasBias(false)
                                 .weightsDataType(DataType::BF16)
                                 .computeDataType(DataType::FP32)
                                 .outputDataType(DataType::BF16)
                                 .weightsOptimizer(weightsSgd)
                                 .noActivation()
                                 .residualInput(feature)
                                 .outputDropoutProbability(0.1f)
                                 .outputDropoutSeed(4444)
                                 .build();
    ASSERT_TRUE(fc.getRaggedFeatureOutput().has_value());

    Api::SegmentedReduction mean = Api::SegmentedReduction::Builder()
                                       .network(network)
                                       .featureInput(fc.getRaggedFeatureOutput().value())
                                       .reductionType(Api::SegmentedReduction::Type::MEAN)
                                       .build();
    Api::NetworkInput labels = Api::NetworkInput::Builder()
                                   .network(network)
                                   .name("labels")
                                   .dimensions({4})
                                   .dataType(DataType::BF16)
                                   .build();
    Api::MSE loss = Api::MSE::Builder()
                        .network(network)
                        .predictions(mean.getFeatureOutput().value())
                        .labels(labels.getFeatureOutput().value())
                        .reportsBatchLoss()
                        .build();
    (void)Api::NetworkOutput::Builder()
        .network(network)
        .name("loss")
        .inputTensor(loss.getLoss())
        .dataType(DataType::FP32)
        .build();

    shared_ptr<Api::PlacedNetwork> placed;
    ASSERT_NO_THROW(placed = network.place(batchSize, /*inferenceOnly=*/false));
    ASSERT_NE(placed, nullptr);
}

TEST(FullyConnectedApi, RaggedFirstClassResidualRequiresExactRowPartition) {
    Api::Network network("raggedFcResidualPartitionGuard");
    Api::RaggedTensor feature = Api::RaggedNetworkInput::Builder()
                                    .network(network)
                                    .name("feature")
                                    .valuesDataType(DataType::BF16)
                                    .offsetsDataType(DataType::UINT32)
                                    .trailingDimensions({4})
                                    .maxValuesPerRow(4).build();
    Api::RaggedTensor differentPartition = Api::RaggedNetworkInput::Builder()
                                               .network(network)
                                               .name("residual")
                                               .valuesDataType(DataType::BF16)
                                               .offsetsDataType(DataType::UINT32)
                                               .trailingDimensions({4})
                                               .maxValuesPerRow(4).build();

    EXPECT_THROW(
        (void)Api::FullyConnected::Builder()
            .network(network)
            .featureInput(feature)
            .numOutputFeatures(4)
            .hasBias(false)
            .weightsDataType(DataType::BF16)
            .computeDataType(DataType::FP32)
            .outputDataType(DataType::BF16)
            .noActivation()
            .residualInput(differentPartition)
            .build(),
        std::invalid_argument);
}


TEST(FullyConnectedApi, RaggedEpilogueAuxiliaryPreservesPartitionAndPlaces) {
    constexpr uint32_t batchSize = 3;
    Api::Network network("raggedFcEpilogueAuxiliary");
    Api::RaggedTensor feature = Api::RaggedNetworkInput::Builder()
                                    .network(network)
                                    .name("feature")
                                    .valuesDataType(DataType::FP32)
                                    .offsetsDataType(DataType::UINT32)
                                    .trailingDimensions({4})
                                    
                                    .maxValuesPerRow(5)
                                    
                                    .build();
    shared_ptr<Api::Activation> relu = Api::Relu::Builder().network(network).featureInput(feature).build();
    ASSERT_TRUE(relu->getRaggedFeatureOutput().has_value());
    Api::RaggedTensor auxiliary = relu->getRaggedFeatureOutput().value();

    Impl::Expression projected = Api::FullyConnected::epilogueInput(DataType::FP32, DataType::FP32);
    Impl::Expression auxiliaryInput = Api::FullyConnected::epilogueAuxInput("aux", DataType::FP32, DataType::FP32);
    shared_ptr<Api::Sgd> weightsSgd =
        Api::Sgd::Builder().initialLearningRate(0.01f).decay(0.0f).momentum(0.0f).build();
    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(network)
                                 .featureInput(feature)
                                 .numOutputFeatures(4)
                                 .hasBias(false)
                                 .weightsDataType(DataType::FP32)
                                 .computeDataType(DataType::FP32)
                                 .outputDataType(DataType::FP32)
                                 .weightsOptimizer(weightsSgd)
                                 .noActivation()
                                 .epilogueInput("aux", auxiliary)
                                 .epilogue(projected * 0.0f + auxiliaryInput)
                                 .build();
    ASSERT_TRUE(fc.getRaggedFeatureOutput().has_value());
    EXPECT_EQ(fc.getRaggedFeatureOutput()->getRowPartitionToken(), feature.getRowPartitionToken());
    (void)Api::RaggedNetworkOutput::Builder()
        .network(network)
        .name("output")
        .inputTensor(fc.getRaggedFeatureOutput().value())
        .build();

    const nlohmann::json architecture = fc.architectureJson();
    ASSERT_EQ(architecture.at("version").get<string>(), "1.0.0");
    ASSERT_EQ(architecture.at("epilogue_inputs").size(), 1u);
    EXPECT_FALSE(architecture.at("epilogue_inputs").at(0).contains("ragged_tensor"));
    EXPECT_EQ(architecture.at("row_partitions").at(0).at("id").get<uint64_t>(), feature.getRowPartitionToken().getOriginalId());

    shared_ptr<Api::PlacedNetwork> placed;
    ASSERT_NO_THROW(placed = network.place(batchSize, /*inferenceOnly=*/false));
    ASSERT_NE(placed, nullptr);
    auto physicalFc = dynamic_pointer_cast<Impl::RaggedFullyConnected>(
        placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(fc.getId()));
    ASSERT_NE(physicalFc, nullptr);
    EXPECT_EQ(physicalFc->getFeatureInputs().size(), 3u);
}

TEST(FullyConnectedApi, RaggedEpilogueAuxiliaryRequiresExactRowPartition) {
    constexpr uint32_t batchSize = 3;
    Api::Network network("raggedFcEpilogueAuxiliaryPartitionGuard");
    Api::RaggedTensor feature = Api::RaggedNetworkInput::Builder()
                                    .network(network)
                                    .name("feature")
                                    .valuesDataType(DataType::FP32)
                                    .offsetsDataType(DataType::UINT32)
                                    .trailingDimensions({4})
                                    
                                    .maxValuesPerRow(5)
                                    
                                    .build();
    Api::RaggedTensor differentPartition = Api::RaggedNetworkInput::Builder()
                                               .network(network)
                                               .name("different")
                                               .valuesDataType(DataType::FP32)
                                               .offsetsDataType(DataType::UINT32)
                                               .trailingDimensions({4})
                                               
                                               .maxValuesPerRow(5)
                                               
                                               .build();
    Impl::Expression projected = Api::FullyConnected::epilogueInput(DataType::FP32, DataType::FP32);
    Impl::Expression auxiliaryInput = Api::FullyConnected::epilogueAuxInput("aux", DataType::FP32, DataType::FP32);

    EXPECT_THROW(
        (void)Api::FullyConnected::Builder()
            .network(network)
            .featureInput(feature)
            .numOutputFeatures(4)
            .hasBias(false)
            .weightsDataType(DataType::FP32)
            .computeDataType(DataType::FP32)
            .outputDataType(DataType::FP32)
            .noActivation()
            .epilogueInput("aux", differentPartition)
            .epilogue(projected + auxiliaryInput)
            .build(),
        std::invalid_argument);

    // A logically inconsistent M cannot even construct a RaggedTensor;
    // builder rejection for a different *valid* partition is covered above.
    EXPECT_ANY_THROW((void)Api::RaggedTensor(feature.getValues(), feature.getRowPartitionToken(), 4));
}

TEST(FullyConnectedApi, FirstClassResidualOutputDropoutRejectsCustomEpilogue) {
    Api::Network network("fcResidualCustomEpilogueGuard");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({4}).dataType(DataType::FP32).build();
    Api::NetworkInput residual =
        Api::NetworkInput::Builder().network(network).name("residual").dimensions({4}).dataType(DataType::FP32).build();
    Impl::Expression projected = Api::FullyConnected::epilogueInput(DataType::FP32, DataType::FP32);

    EXPECT_THROW(
        (void)Api::FullyConnected::Builder()
            .network(network)
            .featureInput(input.getFeatureOutput().value())
            .numOutputFeatures(4)
            .hasBias(false)
            .weightsDataType(DataType::FP32)
            .computeDataType(DataType::FP32)
            .outputDataType(DataType::FP32)
            .noActivation()
            .residualInput(residual.getFeatureOutput().value())
            .outputDropoutProbability(0.1f)
            .epilogue(projected)
            .build(),
        std::invalid_argument);
}

TEST(FullyConnectedApi, MultiInputEpilogueRunsForwardBackwardResidualAddAndUpdatesWeights) {
    constexpr uint32_t batchSize = 2;
    constexpr uint32_t numInputFeatures = 3;
    constexpr uint32_t numOutputFeatures = 2;
    constexpr float learningRate = 0.1f;
    const DataType dataType = DataType::FP16;

    const vector<float> inputValues = {
        1.0f, -2.0f, 0.5f,
        -1.5f, 0.25f, 2.0f,
    };
    const vector<float> residualValues = {
        0.25f, -0.50f,
        1.25f, 0.75f,
    };
    const vector<float> upstreamErrors = {
        0.5f, -1.0f,
        1.5f, -0.25f,
    };
    const vector<float> initialWeights = {
        0.25f, -0.50f,
        0.75f, 1.00f,
        -0.25f, 0.50f,
    };

    shared_ptr<Api::Sgd> weightsSgd = Api::Sgd::Builder().initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();

    Api::Network network("fullyConnectedMultiInputEpilogueForwardBackward");
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(network).name("input").dimensions({numInputFeatures}).dataType(dataType).build();
    Api::NetworkInput residual =
        Api::NetworkInput::Builder().network(network).name("residual").dimensions({numOutputFeatures}).dataType(dataType).build();
    Api::GradientRivet inputRivet = Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
    Api::GradientRivet residualRivet = Api::GradientRivet::Builder().network(network).tensor(residual.getFeatureOutput().value()).build();

    Impl::Expression fcOutput = Api::FullyConnected::epilogueInput(DataType::FP32, dataType);
    Impl::Expression residualInput = Api::FullyConnected::epilogueAuxInput("residual", DataType::FP32, dataType);
    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(network)
                                 .featureInput(inputRivet.getFeatureOutput().value())
                                 .numOutputFeatures(numOutputFeatures)
                                 .hasBias(false)
                                 .weightsDataType(dataType)
                                 .computeDataType(DataType::FP32)
                                 .outputDataType(dataType)
                                 .weightsOptimizer(weightsSgd)
                                 .noActivation()
                                 .epilogueInput("residual", residualRivet.getFeatureOutput().value())
                                 .epilogue(fcOutput + residualInput)
                                 .build();
    Api::GradientRivet outputRivet = Api::GradientRivet::Builder().network(network).tensor(fc.getFeatureOutput().value()).build();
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
    auto physicalFc = dynamic_pointer_cast<Impl::CustomLayer>(stampedNetwork.getPhysicalLayerFromApiLayer(fc.getId()));
    ASSERT_NE(physicalInput, nullptr);
    ASSERT_NE(physicalResidual, nullptr);
    ASSERT_NE(physicalOutput, nullptr);
    ASSERT_NE(physicalFc, nullptr);
    ASSERT_TRUE(physicalFc->getGradientUpdateStream().has_value());

    Stream stream = physicalFc->getStreams()[0];
    Stream gradientStream = physicalFc->getGradientUpdateStream().value();
    setParameterTensor(physicalFc->getParameter("weights"), initialWeights, stream);
    stream.synchronize();

    Impl::Tensor inputHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, numInputFeatures}));
    Impl::Tensor residualHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, numOutputFeatures}));
    writeCpuTensor(inputHost, inputValues);
    writeCpuTensor(residualHost, residualValues);

    physicalInput->forward(inputHost, false, batchSize);
    physicalResidual->forward(residualHost, false, batchSize);
    Event outputReady = physicalOutput->getOutputReadyEvent();
    outputReady.synchronize();

    vector<float> expectedForward = fullyConnectedReference(
        inputValues, initialWeights, {}, batchSize, numInputFeatures, numOutputFeatures, false);
    for (uint64_t i = 0; i < expectedForward.size(); ++i) {
        expectedForward[i] += residualValues[i];
    }
    expectAllClose(readCpuTensor(physicalOutput->getFeatureOutput().value()), expectedForward, 8e-2f, 8e-2f,
                   "fully connected residual epilogue forward");

    ASSERT_EQ(physicalFc->getErrorInputs().size(), 1u);
    ASSERT_TRUE(physicalFc->getErrorInputs()[0].has_value());
    ASSERT_EQ(physicalFc->getErrorOutputs().size(), 2u)
        << "Multi-input epilogue backward must produce gradients for the primary feature input and auxiliary residual input.";
    ASSERT_TRUE(physicalFc->getErrorOutputs()[0].has_value());
    ASSERT_TRUE(physicalFc->getErrorOutputs()[1].has_value());

    Impl::Tensor errorInput = physicalFc->getErrorInputs()[0].value();
    Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
    writeCpuTensor(errorInputHost, upstreamErrors);
    errorInput.copyFromAsync(errorInputHost, stream);
    physicalFc->backward(errorInput, batchSize);

    Impl::Tensor primaryErrorOutputHost = copyTensorToCpu(physicalFc->getErrorOutputs()[0].value(), stream);
    Impl::Tensor residualErrorOutputHost = copyTensorToCpu(physicalFc->getErrorOutputs()[1].value(), stream);
    Impl::Tensor weightsAfterHost = copyTensorToCpu(physicalFc->getParameter("weights")->getStorage().value(), gradientStream);
    stream.synchronize();
    gradientStream.synchronize();

    const vector<float> expectedPrimaryError = fullyConnectedBackwardErrorReference(
        upstreamErrors, initialWeights, batchSize, numInputFeatures, numOutputFeatures);
    const vector<float> expectedWeightsGrad = fullyConnectedWeightGradReference(
        inputValues, upstreamErrors, batchSize, numInputFeatures, numOutputFeatures);
    const vector<float> expectedWeightsAfter = sgdUpdatedReference(initialWeights, expectedWeightsGrad, batchSize, learningRate);

    expectAllClose(readCpuTensor(primaryErrorOutputHost), expectedPrimaryError, 8e-2f, 8e-2f,
                   "fully connected residual epilogue primary error out");
    expectAllClose(readCpuTensor(residualErrorOutputHost), upstreamErrors, 8e-2f, 8e-2f,
                   "fully connected residual epilogue auxiliary residual error out");
    expectAllClose(readCpuTensor(weightsAfterHost), expectedWeightsAfter, 8e-2f, 8e-2f,
                   "fully connected residual epilogue weights after");
}

TEST(FullyConnectedApi, PrefixPreservingRank3ResidualEpiloguePlacesAndKeepsPublicShape) {
    constexpr uint32_t batchSize = 3;
    constexpr uint64_t sequenceLength = 100;
    constexpr uint64_t numInputFeatures = 128;
    constexpr uint64_t numOutputFeatures = 1;
    const DataType dataType = DataType::BF16;

    Api::Network network("prefixPreservingRank3ResidualEpilogue");
    Api::NetworkInput input = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("input")
                                  .dimensions({sequenceLength, numInputFeatures})
                                  .dataType(dataType)
                                  .build();
    Api::NetworkInput residual = Api::NetworkInput::Builder()
                                     .network(network)
                                     .name("residual")
                                     .dimensions({sequenceLength, numOutputFeatures})
                                     .dataType(dataType)
                                     .build();

    Impl::Expression projected = Api::FullyConnected::epilogueInput(DataType::FP32, dataType);
    Impl::Expression residualInput = Api::FullyConnected::epilogueAuxInput("residual", DataType::FP32, dataType);
    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(network)
                                 .featureInput(input.getFeatureOutput().value())
                                 .numOutputFeatures(numOutputFeatures)
                                 .preserveInputPrefixDimensions(true)
                                 .hasBias(true)
                                 .weightsDataType(dataType)
                                 .computeDataType(DataType::FP32)
                                 .outputDataType(dataType)
                                 .noActivation()
                                 .epilogueInput("residual", residual.getFeatureOutput().value())
                                 .epilogue(projected + residualInput)
                                 .build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(fc.getFeatureOutput().value())
                                    .dataType(dataType)
                                    .build();

    shared_ptr<Api::PlacedNetwork> placedNetwork;
    ASSERT_NO_THROW(placedNetwork = network.place(batchSize, /*inferenceOnly=*/true));
    ASSERT_NE(placedNetwork, nullptr);

    Impl::StampedNetwork& stampedNetwork = placedNetwork->getStampedNetwork(0);
    auto physicalFc = dynamic_pointer_cast<Impl::CustomLayer>(stampedNetwork.getPhysicalLayerFromApiLayer(fc.getId()));
    auto physicalOutput =
        dynamic_pointer_cast<Impl::NetworkOutput>(stampedNetwork.getPhysicalLayerFromApiLayer(output.getId()));
    ASSERT_NE(physicalFc, nullptr);
    ASSERT_NE(physicalOutput, nullptr);
    ASSERT_TRUE(physicalOutput->getFeatureOutput().has_value());
    EXPECT_EQ(physicalOutput->getFeatureOutput()->getDimensions(),
              (vector<uint64_t>{batchSize, sequenceLength, numOutputFeatures}));
}

TEST(FullyConnectedApi, PrefixPreservingRank3ResidualEpilogueTrainingBuildsFoldedBackward) {
    constexpr uint32_t batchSize = 3;
    constexpr uint64_t sequenceLength = 53;
    constexpr uint64_t numInputFeatures = 256;
    constexpr uint64_t numOutputFeatures = 128;
    const DataType dataType = DataType::BF16;

    shared_ptr<Api::Sgd> optimizer =
        Api::Sgd::Builder().initialLearningRate(0.01f).decay(0.0f).momentum(0.0f).build();

    Api::Network network("prefixPreservingRank3ResidualEpilogueTraining");
    Api::NetworkInput input = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("input")
                                  .dimensions({sequenceLength, numInputFeatures})
                                  .dataType(dataType)
                                  .build();
    Api::NetworkInput residual = Api::NetworkInput::Builder()
                                     .network(network)
                                     .name("residual")
                                     .dimensions({sequenceLength, numOutputFeatures})
                                     .dataType(dataType)
                                     .build();
    Api::GradientRivet inputRivet =
        Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
    Api::GradientRivet residualRivet =
        Api::GradientRivet::Builder().network(network).tensor(residual.getFeatureOutput().value()).build();

    Impl::Expression projected = Api::FullyConnected::epilogueInput(DataType::FP32, dataType);
    Impl::Expression residualInput = Api::FullyConnected::epilogueAuxInput("residual", DataType::FP32, dataType);
    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(network)
                                 .featureInput(inputRivet.getFeatureOutput().value())
                                 .numOutputFeatures(numOutputFeatures)
                                 .preserveInputPrefixDimensions(true)
                                 .hasBias(true)
                                 .weightsDataType(dataType)
                                 .computeDataType(DataType::FP32)
                                 .outputDataType(dataType)
                                 .weightsOptimizer(optimizer)
                                 .biasesOptimizer(optimizer)
                                 .noActivation()
                                 .epilogueInput("residual", residualRivet.getFeatureOutput().value())
                                 .epilogue(projected + residualInput)
                                 .build();
    Api::GradientRivet outputRivet =
        Api::GradientRivet::Builder().network(network).tensor(fc.getFeatureOutput().value()).build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(outputRivet.getFeatureOutput().value())
                                    .dataType(dataType)
                                    .build();

    shared_ptr<Api::PlacedNetwork> placedNetwork;
    ASSERT_NO_THROW(placedNetwork = network.place(batchSize, /*inferenceOnly=*/false));
    ASSERT_NE(placedNetwork, nullptr);

    Impl::StampedNetwork& stampedNetwork = placedNetwork->getStampedNetwork(0);
    auto physicalFc = dynamic_pointer_cast<Impl::CustomLayer>(stampedNetwork.getPhysicalLayerFromApiLayer(fc.getId()));
    auto physicalOutput =
        dynamic_pointer_cast<Impl::NetworkOutput>(stampedNetwork.getPhysicalLayerFromApiLayer(output.getId()));
    ASSERT_NE(physicalFc, nullptr);
    ASSERT_NE(physicalOutput, nullptr);
    ASSERT_TRUE(physicalOutput->getFeatureOutput().has_value());
    EXPECT_EQ(physicalOutput->getFeatureOutput()->getDimensions(),
              (vector<uint64_t>{batchSize, sequenceLength, numOutputFeatures}));

    ASSERT_EQ(physicalFc->getErrorOutputs().size(), 2u);
    ASSERT_TRUE(physicalFc->getErrorOutputs()[0].has_value());
    ASSERT_TRUE(physicalFc->getErrorOutputs()[1].has_value());
    EXPECT_EQ(physicalFc->getErrorOutputs()[0]->getDimensions(),
              (vector<uint64_t>{batchSize, sequenceLength, numInputFeatures}));
    EXPECT_EQ(physicalFc->getErrorOutputs()[1]->getDimensions(),
              (vector<uint64_t>{batchSize, sequenceLength, numOutputFeatures}));
}


namespace {

// values [d0, d1, d2] minus their mean over axis 1, broadcast back.
vector<float> centeredOverAxis1(const vector<float>& values, uint64_t d0, uint64_t d1, uint64_t d2) {
    vector<float> centered(values.size());
    for (uint64_t a = 0; a < d0; ++a) {
        for (uint64_t c = 0; c < d2; ++c) {
            float mean = 0.0f;
            for (uint64_t b = 0; b < d1; ++b)
                mean += values[(a * d1 + b) * d2 + c];
            mean /= static_cast<float>(d1);
            for (uint64_t b = 0; b < d1; ++b)
                centered[(a * d1 + b) * d2 + c] = values[(a * d1 + b) * d2 + c] - mean;
        }
    }
    return centered;
}

}  // namespace

// An epilogue that is not pointwise runs on the public [B, P, O], not on the folded [B*P, O] the matmul writes. Its mean
// over the prefix axis P would be a mean over the output features O on the fold. Training: the auxiliary input's
// gradient is the upstream one, and the matmul's is the upstream one centered over P.
TEST(FullyConnectedApi, PrefixPreservingEpilogueOverThePrefixAxisRunsOnThePublicShapeAndTrains) {
    constexpr uint32_t batchSize = 2;
    constexpr uint64_t prefix = 3;
    constexpr uint64_t numInputFeatures = 4;
    constexpr uint64_t numOutputFeatures = 2;
    constexpr uint64_t rows = batchSize * prefix;
    constexpr float learningRate = 0.1f;
    const DataType dataType = DataType::FP16;

    auto pattern = [](uint64_t count, int64_t a, int64_t b) {
        vector<float> values(count);
        for (uint64_t i = 0; i < count; ++i)
            values[i] = 0.125f * static_cast<float>((static_cast<int64_t>(i) * a + b) % 11 - 5);
        return values;
    };
    const vector<float> inputValues = pattern(rows * numInputFeatures, 7, 3);
    const vector<float> residualValues = pattern(rows * numOutputFeatures, 5, 1);
    const vector<float> upstreamErrors = pattern(rows * numOutputFeatures, 3, 4);
    const vector<float> initialWeights = pattern(numInputFeatures * numOutputFeatures, 4, 2);

    shared_ptr<Api::Sgd> weightsSgd = Api::Sgd::Builder().initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();

    Api::Network network("fullyConnectedEpilogueOverThePrefixAxis");
    Api::NetworkInput input = Api::NetworkInput::Builder()
                                  .network(network)
                                  .name("input")
                                  .dimensions({prefix, numInputFeatures})
                                  .dataType(dataType)
                                  .build();
    Api::NetworkInput residual = Api::NetworkInput::Builder()
                                     .network(network)
                                     .name("residual")
                                     .dimensions({prefix, numOutputFeatures})
                                     .dataType(dataType)
                                     .build();
    Api::GradientRivet inputRivet = Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
    Api::GradientRivet residualRivet = Api::GradientRivet::Builder().network(network).tensor(residual.getFeatureOutput().value()).build();

    Impl::Expression fcOutput = Api::FullyConnected::epilogueInput(DataType::FP32, dataType);
    Impl::Expression residualInput = Api::FullyConnected::epilogueAuxInput("residual", DataType::FP32, dataType);
    Api::FullyConnected fc = Api::FullyConnected::Builder()
                                 .network(network)
                                 .featureInput(inputRivet.getFeatureOutput().value())
                                 .numOutputFeatures(numOutputFeatures)
                                 .preserveInputPrefixDimensions(true)
                                 .hasBias(false)
                                 .weightsDataType(dataType)
                                 .computeDataType(DataType::FP32)
                                 .outputDataType(dataType)
                                 .weightsOptimizer(weightsSgd)
                                 .noActivation()
                                 .epilogueInput("residual", residualRivet.getFeatureOutput().value())
                                 .epilogue(fcOutput - fcOutput.reduce_mean({1}) + residualInput)
                                 .build();
    Api::GradientRivet outputRivet = Api::GradientRivet::Builder().network(network).tensor(fc.getFeatureOutput().value()).build();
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
    auto physicalFc = dynamic_pointer_cast<Impl::CustomLayer>(stampedNetwork.getPhysicalLayerFromApiLayer(fc.getId()));
    ASSERT_NE(physicalInput, nullptr);
    ASSERT_NE(physicalResidual, nullptr);
    ASSERT_NE(physicalOutput, nullptr);
    ASSERT_NE(physicalFc, nullptr);
    ASSERT_TRUE(physicalFc->getGradientUpdateStream().has_value());
    ASSERT_TRUE(physicalOutput->getFeatureOutput().has_value());
    EXPECT_EQ(physicalOutput->getFeatureOutput()->getDimensions(), (vector<uint64_t>{batchSize, prefix, numOutputFeatures}));

    Stream stream = physicalFc->getStreams()[0];
    Stream gradientStream = physicalFc->getGradientUpdateStream().value();
    setParameterTensor(physicalFc->getParameter("weights"), initialWeights, stream);
    stream.synchronize();

    Impl::Tensor inputHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, prefix, numInputFeatures}));
    Impl::Tensor residualHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, prefix, numOutputFeatures}));
    writeCpuTensor(inputHost, inputValues);
    writeCpuTensor(residualHost, residualValues);
    physicalInput->forward(inputHost, false, batchSize);
    physicalResidual->forward(residualHost, false, batchSize);
    physicalOutput->getOutputReadyEvent().synchronize();

    vector<float> expectedForward = centeredOverAxis1(
        fullyConnectedReference(inputValues, initialWeights, {}, rows, numInputFeatures, numOutputFeatures, false),
        batchSize, prefix, numOutputFeatures);
    for (uint64_t i = 0; i < expectedForward.size(); ++i)
        expectedForward[i] += residualValues[i];
    expectAllClose(readCpuTensor(physicalOutput->getFeatureOutput().value()), expectedForward, 8e-2f, 8e-2f,
                   "prefix-axis epilogue forward");

    ASSERT_EQ(physicalFc->getErrorOutputs().size(), 2u);
    ASSERT_TRUE(physicalFc->getErrorOutputs()[0].has_value());
    ASSERT_TRUE(physicalFc->getErrorOutputs()[1].has_value());
    Impl::Tensor errorInput = physicalFc->getErrorInputs()[0].value();
    Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
    writeCpuTensor(errorInputHost, upstreamErrors);
    errorInput.copyFromAsync(errorInputHost, stream);
    physicalFc->backward(errorInput, batchSize);

    Impl::Tensor primaryErrorOutputHost = copyTensorToCpu(physicalFc->getErrorOutputs()[0].value(), stream);
    Impl::Tensor residualErrorOutputHost = copyTensorToCpu(physicalFc->getErrorOutputs()[1].value(), stream);
    Impl::Tensor weightsAfterHost = copyTensorToCpu(physicalFc->getParameter("weights")->getStorage().value(), gradientStream);
    stream.synchronize();
    gradientStream.synchronize();

    const vector<float> matmulErrors = centeredOverAxis1(upstreamErrors, batchSize, prefix, numOutputFeatures);
    const vector<float> expectedPrimaryError =
        fullyConnectedBackwardErrorReference(matmulErrors, initialWeights, rows, numInputFeatures, numOutputFeatures);
    const vector<float> expectedWeightsGrad =
        fullyConnectedWeightGradReference(inputValues, matmulErrors, rows, numInputFeatures, numOutputFeatures);
    const vector<float> expectedWeightsAfter = sgdUpdatedReference(initialWeights, expectedWeightsGrad, batchSize, learningRate);
    expectAllClose(readCpuTensor(primaryErrorOutputHost), expectedPrimaryError, 8e-2f, 8e-2f, "prefix-axis epilogue primary error out");
    expectAllClose(readCpuTensor(residualErrorOutputHost), upstreamErrors, 8e-2f, 8e-2f, "prefix-axis epilogue residual error out");
    expectAllClose(readCpuTensor(weightsAfterHost), expectedWeightsAfter, 8e-2f, 8e-2f, "prefix-axis epilogue weights after");
}

// fp16TensorScaling (GEMMs on tensor-scaled FP16 copies made from FP32 tensors): the input and output are FP32, the weights
// FP32 by default and BF16 or FP16 where the recipe runs both GEMMs that read them; it is serialized, and it is refused
// beside fp8BlockScaling, FP8 or 16-bit tensors, and other weights.
TEST(FullyConnectedApi, AnFp16TensorScaledLayerIsFp32WithFp32WeightsByDefault) {
    using Recipe = Impl::Expression::Fp16MatmulRecipe;
    const Recipe all{.forward = true, .lhs_gradient = true, .rhs_gradient = true};
    const Recipe forwardOnly{.forward = true, .lhs_gradient = false, .rhs_gradient = false};
    struct Case {
        DataType input;
        Recipe recipe;
        std::optional<DataType> output;
        std::optional<DataType> weights;
        std::optional<DataType> expectedWeights;  // none: refused
    };
    for (const Case& testCase : {
             Case{DataType::FP32, all, std::nullopt, std::nullopt, DataType::FP32},
             Case{DataType::FP32, forwardOnly, std::nullopt, std::nullopt, DataType::FP32},
             Case{DataType::FP32, all, DataType::FP32, DataType::FP32, DataType::FP32},
             Case{DataType::FP32, all, std::nullopt, DataType::BF16, DataType::BF16},
             Case{DataType::FP32, all, std::nullopt, DataType::FP16, DataType::FP16},
             Case{DataType::FP32, forwardOnly, std::nullopt, DataType::BF16, std::nullopt},  // dX = dY W^T is a plain GEMM
             Case{DataType::FP32, all, std::nullopt, DataType::FP8_E4M3, std::nullopt},
             Case{DataType::BF16, all, std::nullopt, std::nullopt, std::nullopt},
             Case{DataType::FP16, all, std::nullopt, std::nullopt, std::nullopt},
             Case{DataType::FP8_E4M3, all, std::nullopt, std::nullopt, std::nullopt},
             Case{DataType::FP32, all, DataType::BF16, std::nullopt, std::nullopt},
         }) {
        SCOPED_TRACE(Impl::TensorDescriptor::getElementTypeName(testCase.input) + (testCase.recipe.lhs_gradient ? ", all three" : ", forward only") +
                     (testCase.output.has_value() ? ", output " + Impl::TensorDescriptor::getElementTypeName(testCase.output.value()) : "") +
                     (testCase.weights.has_value() ? ", weights " + Impl::TensorDescriptor::getElementTypeName(testCase.weights.value()) : ", default weights"));
        Api::Network network("fp16_fc_tensor_scaling");
        Api::Tensor featureInput(testCase.input, {32});
        Api::FullyConnected::Builder builder;
        builder.network(network).featureInput(featureInput).numOutputFeatures(16).hasBias(true).noActivation().fp16TensorScaling(testCase.recipe);
        if (testCase.output.has_value())
            builder.outputDataType(testCase.output.value());
        if (testCase.weights.has_value())
            builder.weightsDataType(testCase.weights.value());
        if (!testCase.expectedWeights.has_value()) {
            EXPECT_THROW((void)builder.build(), std::invalid_argument);
            continue;
        }
        const Api::FullyConnected fc = builder.build();
        EXPECT_EQ(fc.getWeightsDataType(), testCase.expectedWeights.value());
        EXPECT_EQ(fc.getOutputDataType(), DataType::FP32);
        ASSERT_TRUE(fc.getFp16TensorScaling().has_value());
        EXPECT_EQ(fc.getFp16TensorScaling()->rhs_gradient, testCase.recipe.rhs_gradient);
        const nlohmann::json architecture = fc.architectureJson();
        ASSERT_TRUE(architecture.contains("fp16_tensor_scaling"));
        EXPECT_EQ(architecture.at("fp16_tensor_scaling").at("forward").get<bool>(), testCase.recipe.forward);
        EXPECT_EQ(architecture.at("fp16_tensor_scaling").at("input_gradient").get<bool>(), testCase.recipe.lhs_gradient);
        EXPECT_EQ(architecture.at("fp16_tensor_scaling").at("weights_gradient").get<bool>(), testCase.recipe.rhs_gradient);
        EXPECT_FALSE(architecture.contains("fp8_block_scaling"));
    }
    // Not both recipes.
    Api::Network network("fp16_and_fp8");
    Api::Tensor featureInput(DataType::FP32, {32});
    Api::FullyConnected::Builder both;
    both.network(network).featureInput(featureInput).numOutputFeatures(16).hasBias(true).noActivation().fp16TensorScaling(all).fp8BlockScaling(all);
    EXPECT_THROW((void)both.build(), std::invalid_argument);
}

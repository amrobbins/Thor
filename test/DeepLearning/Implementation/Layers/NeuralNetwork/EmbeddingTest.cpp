#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Layers/NeuralNetwork/Embedding.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Adam.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Parameter/PhysicalParameter.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/TensorOperations/Embedding/EmbeddingKernels.h"
#include "Utilities/Expression/StochasticRound.h"
#include "Utilities/TensorOperations/Embedding/EmbeddingSparseGradient.h"
#include "Utilities/TensorOperations/Ragged/RuntimeExtent.h"

#include "cuda_bf16.h"
#include "cuda_fp16.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace ThorImplementation;

namespace {

TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

class EmbeddingErrorSink final : public Layer {
   public:
    void forward(std::optional<Tensor> featureInput, bool validationPass, uint32_t batchSize = 0) override {
        (void)featureInput;
        (void)validationPass;
        (void)batchSize;
        THOR_THROW_IF_FALSE(running);
    }

   private:
    void infer(std::optional<Tensor> inputTensor, std::optional<Tensor> outputTensor, Stream stream) override {
        (void)inputTensor;
        (void)outputTensor;
        (void)stream;
    }

    void backProp(std::optional<Tensor> dataIn, std::optional<Tensor> errorIn, std::optional<Tensor> errorOut, Stream stream) override {
        (void)dataIn;
        (void)errorIn;
        (void)errorOut;
        (void)stream;
    }
};

uint64_t tensorNumel(const Tensor& tensor) {
    uint64_t n = 1;
    for (uint64_t d : tensor.getDimensions())
        n *= d;
    return n;
}

void writeCpuFloatTensor(Tensor& tensor, const std::vector<float>& values) {
    ASSERT_EQ(tensor.getPlacement(), cpuPlacement);
    ASSERT_EQ(tensorNumel(tensor), values.size());

    switch (tensor.getDataType()) {
        case DataType::FP32: {
            float* ptr = tensor.getMemPtr<float>();
            for (uint64_t i = 0; i < values.size(); ++i)
                ptr[i] = values[i];
            break;
        }
        case DataType::FP16: {
            auto* ptr = static_cast<__half*>(tensor.getMemPtr());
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
        default:
            FAIL() << "Unsupported float dtype in writeCpuFloatTensor.";
    }
}

std::vector<float> readCpuFloatTensor(const Tensor& tensor) {
    EXPECT_EQ(tensor.getPlacement(), cpuPlacement);

    std::vector<float> values(tensorNumel(tensor));
    switch (tensor.getDataType()) {
        case DataType::FP32: {
            const float* ptr = tensor.getMemPtr<float>();
            for (uint64_t i = 0; i < values.size(); ++i)
                values[i] = ptr[i];
            break;
        }
        case DataType::FP16: {
            const auto* ptr = static_cast<const __half*>(tensor.getMemPtr());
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
        default:
            ADD_FAILURE() << "Unsupported float dtype in readCpuFloatTensor.";
            break;
    }
    return values;
}

void writeCpuUint32Tensor(Tensor& tensor, const std::vector<uint32_t>& values) {
    ASSERT_EQ(tensor.getPlacement(), cpuPlacement);
    ASSERT_EQ(tensor.getDataType(), DataType::UINT32);
    ASSERT_EQ(tensorNumel(tensor), values.size());

    uint32_t* ptr = tensor.getMemPtr<uint32_t>();
    for (uint64_t i = 0; i < values.size(); ++i)
        ptr[i] = values[i];
}

void writeCpuUint64Tensor(Tensor& tensor, const std::vector<uint64_t>& values) {
    ASSERT_EQ(tensor.getPlacement(), cpuPlacement);
    ASSERT_EQ(tensor.getDataType(), DataType::UINT64);
    ASSERT_EQ(tensorNumel(tensor), values.size());

    uint64_t* ptr = tensor.getMemPtr<uint64_t>();
    for (uint64_t i = 0; i < values.size(); ++i)
        ptr[i] = values[i];
}

std::vector<uint64_t> readCpuRowTensorAsUint64(const Tensor& tensor) {
    EXPECT_EQ(tensor.getPlacement(), cpuPlacement);

    std::vector<uint64_t> values(tensorNumel(tensor));
    switch (tensor.getDataType()) {
        case DataType::UINT16: {
            const uint16_t* ptr = tensor.getMemPtr<uint16_t>();
            for (uint64_t i = 0; i < values.size(); ++i)
                values[i] = static_cast<uint64_t>(ptr[i]);
            break;
        }
        case DataType::UINT32: {
            const uint32_t* ptr = tensor.getMemPtr<uint32_t>();
            for (uint64_t i = 0; i < values.size(); ++i)
                values[i] = static_cast<uint64_t>(ptr[i]);
            break;
        }
        case DataType::UINT64: {
            const uint64_t* ptr = tensor.getMemPtr<uint64_t>();
            for (uint64_t i = 0; i < values.size(); ++i)
                values[i] = ptr[i];
            break;
        }
        default:
            ADD_FAILURE() << "Unsupported sparse row dtype in readCpuRowTensorAsUint64.";
            break;
    }
    return values;
}

Tensor makeCpuFloatTensor(DataType dtype, const std::vector<uint64_t>& dims, const std::vector<float>& values) {
    Tensor tensor(cpuPlacement, TensorDescriptor(dtype, dims));
    writeCpuFloatTensor(tensor, values);
    return tensor;
}

Tensor makeCpuUint32Tensor(const std::vector<uint64_t>& dims, const std::vector<uint32_t>& values) {
    Tensor tensor(cpuPlacement, TensorDescriptor(DataType::UINT32, dims));
    writeCpuUint32Tensor(tensor, values);
    return tensor;
}

Tensor makeCpuUint64Tensor(const std::vector<uint64_t>& dims, const std::vector<uint64_t>& values) {
    Tensor tensor(cpuPlacement, TensorDescriptor(DataType::UINT64, dims));
    writeCpuUint64Tensor(tensor, values);
    return tensor;
}

Tensor copyCpuToGpu(Tensor& cpuTensor, Stream& stream) {
    Tensor gpuTensor(gpuPlacement, cpuTensor.getDescriptor());
    gpuTensor.copyFromAsync(cpuTensor, stream);
    stream.synchronize();
    return gpuTensor;
}

void copyCpuToExistingGpu(Tensor& gpuTensor, Tensor& cpuTensor, Stream& stream) {
    ASSERT_EQ(gpuTensor.getPlacement(), gpuPlacement);
    ASSERT_EQ(cpuTensor.getPlacement(), cpuPlacement);
    ASSERT_EQ(gpuTensor.getDataType(), cpuTensor.getDataType());
    ASSERT_EQ(gpuTensor.getDimensions(), cpuTensor.getDimensions());
    gpuTensor.copyFromAsync(cpuTensor, stream);
    stream.synchronize();
}

std::vector<float> copyGpuFloatTensorToValues(const Tensor& gpuTensor, Stream& stream) {
    EXPECT_EQ(gpuTensor.getPlacement(), gpuPlacement);
    Tensor host = gpuTensor.clone(cpuPlacement);
    host.copyFromAsync(gpuTensor, stream);
    stream.synchronize();
    return readCpuFloatTensor(host);
}

std::vector<uint64_t> copyGpuRowTensorToUint64Values(const Tensor& gpuTensor, Stream& stream) {
    EXPECT_EQ(gpuTensor.getPlacement(), gpuPlacement);
    Tensor host = gpuTensor.clone(cpuPlacement);
    host.copyFromAsync(gpuTensor, stream);
    stream.synchronize();
    return readCpuRowTensorAsUint64(host);
}

void expectAllClose(const std::vector<float>& actual,
                    const std::vector<float>& expected,
                    float atol = 1e-5f,
                    float rtol = 1e-5f,
                    const std::string& label = "") {
    ASSERT_EQ(actual.size(), expected.size());
    uint32_t printed = 0;
    for (uint64_t i = 0; i < actual.size(); ++i) {
        const float diff = std::fabs(actual[i] - expected[i]);
        const float tol = atol + rtol * std::fabs(expected[i]);
        EXPECT_LE(diff, tol) << label << " mismatch at index " << i << ": actual=" << actual[i] << ", expected=" << expected[i];
        if (diff > tol && ++printed == 10)
            return;
    }
}

float computeStep(float lr, uint32_t batchSize) { return lr / (static_cast<float>(batchSize) * Loss::getLossScalingFactor()); }

struct SgdReferenceState {
    std::vector<float> weights;
    std::vector<float> velocity;
};

void applyEmbeddingSgdReferencePass(SgdReferenceState& state,
                                    const std::vector<uint64_t>& indices,
                                    const std::vector<float>& upstreamGradient,
                                    uint64_t vocabularySize,
                                    uint64_t embeddingDim,
                                    std::optional<uint64_t> paddingIndex,
                                    uint32_t batchSize,
                                    float lr,
                                    float momentum,
                                    bool useNesterovMomentum) {
    ASSERT_EQ(state.weights.size(), vocabularySize * embeddingDim);
    ASSERT_EQ(upstreamGradient.size(), indices.size() * embeddingDim);
    if (momentum != 0.0f)
        ASSERT_EQ(state.velocity.size(), state.weights.size());

    std::vector<float> denseGrad(vocabularySize * embeddingDim, 0.0f);
    std::vector<bool> touched(vocabularySize, false);
    for (uint64_t token = 0; token < indices.size(); ++token) {
        const uint64_t row = indices[token];
        if (row >= vocabularySize || (paddingIndex.has_value() && row == paddingIndex.value()))
            continue;

        touched[row] = true;
        for (uint64_t d = 0; d < embeddingDim; ++d)
            denseGrad[row * embeddingDim + d] += upstreamGradient[token * embeddingDim + d];
    }

    const float step = computeStep(lr, batchSize);
    for (uint64_t row = 0; row < vocabularySize; ++row) {
        if (!touched[row])
            continue;

        for (uint64_t d = 0; d < embeddingDim; ++d) {
            const uint64_t i = row * embeddingDim + d;
            const float g = denseGrad[i];
            if (momentum == 0.0f) {
                state.weights[i] -= step * g;
            } else {
                const float vNext = momentum * state.velocity[i] - step * g;
                if (useNesterovMomentum) {
                    state.weights[i] += momentum * vNext - step * g;
                } else {
                    state.weights[i] += vNext;
                }
                state.velocity[i] = vNext;
            }
        }
    }
}

struct AdamReferenceState {
    std::vector<float> weights;
    std::vector<float> m;
    std::vector<float> v;
    float t = 0.0f;
};

void applyEmbeddingAdamReferencePass(AdamReferenceState& state,
                                     const std::vector<uint64_t>& indices,
                                     const std::vector<float>& upstreamGradient,
                                     uint64_t vocabularySize,
                                     uint64_t embeddingDim,
                                     std::optional<uint64_t> paddingIndex,
                                     uint32_t batchSize,
                                     float alpha,
                                     float beta1,
                                     float beta2,
                                     float epsilon) {
    ASSERT_EQ(state.weights.size(), vocabularySize * embeddingDim);
    ASSERT_EQ(state.m.size(), state.weights.size());
    ASSERT_EQ(state.v.size(), state.weights.size());
    ASSERT_EQ(upstreamGradient.size(), indices.size() * embeddingDim);

    std::vector<float> denseGrad(vocabularySize * embeddingDim, 0.0f);
    std::vector<bool> touched(vocabularySize, false);
    for (uint64_t token = 0; token < indices.size(); ++token) {
        const uint64_t row = indices[token];
        if (row >= vocabularySize || (paddingIndex.has_value() && row == paddingIndex.value()))
            continue;

        touched[row] = true;
        for (uint64_t d = 0; d < embeddingDim; ++d)
            denseGrad[row * embeddingDim + d] += upstreamGradient[token * embeddingDim + d];
    }

    state.t += 1.0f;
    const float invBatchLossScale = 1.0f / (static_cast<float>(batchSize) * Loss::getLossScalingFactor());
    const float alphaT = static_cast<float>(static_cast<double>(alpha) * std::sqrt(1.0 - std::pow(static_cast<double>(beta2), state.t)) /
                                            (1.0 - std::pow(static_cast<double>(beta1), state.t)));
    for (uint64_t row = 0; row < vocabularySize; ++row) {
        if (!touched[row])
            continue;

        for (uint64_t d = 0; d < embeddingDim; ++d) {
            const uint64_t i = row * embeddingDim + d;
            const float g = denseGrad[i] * invBatchLossScale;
            const float mNext = beta1 * state.m[i] + (1.0f - beta1) * g;
            const float vNext = beta2 * state.v[i] + (1.0f - beta2) * g * g;
            state.weights[i] -= alphaT * mNext / (std::sqrt(vNext) + epsilon);
            state.m[i] = mNext;
            state.v[i] = vNext;
        }
    }
}

std::vector<uint64_t> toUint64(const std::vector<uint32_t>& values) {
    std::vector<uint64_t> out(values.size());
    for (uint64_t i = 0; i < values.size(); ++i)
        out[i] = values[i];
    return out;
}

struct EmbeddingNetworkFixture {
    std::shared_ptr<NetworkInput> input;
    std::shared_ptr<Embedding> embedding;
    std::shared_ptr<EmbeddingErrorSink> sink;
    std::shared_ptr<PhysicalParameter> weightsParameter;
    std::shared_ptr<Optimizer> optimizer;
};

struct RaggedEmbeddingNetworkFixture {
    std::shared_ptr<NetworkInput> valuesInput;
    std::shared_ptr<NetworkInput> activeCountInput;
    std::shared_ptr<Embedding> embedding;
    std::shared_ptr<EmbeddingErrorSink> sink;
    std::shared_ptr<PhysicalParameter> weightsParameter;
    std::shared_ptr<Optimizer> optimizer;
};

class SparseRowGradientOnlyOptimizer final : public Optimizer {
   public:
    explicit SparseRowGradientOnlyOptimizer(uint64_t id) : Optimizer(id) {}

    void compile(const Tensor& weights, Stream& gradientUpdateStream, bool materializeDenseGradient = true) override {
        (void)weights;
        (void)gradientUpdateStream;
        (void)materializeDenseGradient;
        throw std::runtime_error("SparseRowGradientOnlyOptimizer dense compile should not be used by Embedding.");
    }

    SparseRowGradient compileSparseRows(const Tensor& weights, uint64_t maxSparseRows, Stream& gradientUpdateStream) override {
        (void)gradientUpdateStream;
        return SparseRowGradient::allocate(weights.getPlacement(),
                                           maxSparseRows,
                                           weights.getDimensions()[0],
                                           weights.getDimensions()[1],
                                           DataType::FP32,
                                           SparseRowGradient::chooseRowDataType(weights.getDimensions()[0]));
    }

    [[nodiscard]] bool supportsSparseRowGradients() const override { return true; }
    [[nodiscard]] bool supportsSparseRowUpdateFusion() const override { return false; }

    void updateWeights(uint32_t batchSize) override {
        (void)batchSize;
        throw std::runtime_error("SparseRowGradientOnlyOptimizer dense update should not be used by Embedding.");
    }

    std::unordered_map<std::string, float> updateHyperParameters(uint64_t epoch, uint64_t batch, uint64_t batchesPerEpoch) override {
        (void)epoch;
        (void)batch;
        (void)batchesPerEpoch;
        return {};
    }

    std::unordered_map<std::string, float> getAllHyperParameters() override { return {}; }

    std::shared_ptr<Optimizer> clone() const override { return std::make_shared<SparseRowGradientOnlyOptimizer>(getId()); }
};

EmbeddingNetworkFixture makeEmbeddingNetworkWithOptimizer(uint64_t vocabularySize,
                                                          uint64_t embeddingDim,
                                                          const std::vector<uint64_t>& indexDims,
                                                          DataType indexDataType,
                                                          DataType weightsDataType,
                                                          std::optional<uint64_t> paddingIndex,
                                                          std::shared_ptr<Optimizer> optimizer) {
    EmbeddingNetworkFixture f;
    f.input = std::make_shared<NetworkInput>(gpuPlacement, indexDataType, indexDims);
    f.weightsParameter =
        std::make_shared<PhysicalParameter>("weights", true, std::vector<uint64_t>{vocabularySize, embeddingDim}, weightsDataType);
    f.optimizer = std::move(optimizer);
    f.weightsParameter->setOptimizer(f.optimizer);
    f.embedding = std::make_shared<Embedding>(gpuPlacement,
                                              std::vector<std::shared_ptr<PhysicalParameter>>{f.weightsParameter},
                                              vocabularySize,
                                              embeddingDim,
                                              weightsDataType,
                                              paddingIndex,
                                              /*sparseGradients=*/true,
                                              /*inferenceOnly=*/false);
    f.sink = std::make_shared<EmbeddingErrorSink>();

    f.input->connectToNextLayer(f.embedding.get());
    f.embedding->connectToNextLayer(f.sink.get());

    f.input->compile();
    f.embedding->compile();
    f.sink->compile();

    f.input->initialize();
    f.embedding->initialize();
    f.sink->initialize();
    return f;
}

EmbeddingNetworkFixture makeEmbeddingNetwork(uint64_t vocabularySize,
                                             uint64_t embeddingDim,
                                             const std::vector<uint64_t>& indexDims,
                                             DataType indexDataType,
                                             DataType weightsDataType,
                                             std::optional<uint64_t> paddingIndex,
                                             float learningRate,
                                             float decay,
                                             float momentum,
                                             bool useNesterovMomentum) {
    return makeEmbeddingNetworkWithOptimizer(vocabularySize,
                                             embeddingDim,
                                             indexDims,
                                             indexDataType,
                                             weightsDataType,
                                             paddingIndex,
                                             std::make_shared<Sgd>(1001, learningRate, decay, momentum, useNesterovMomentum));
}

void runEmbeddingTrainingPass(EmbeddingNetworkFixture& f,
                              Tensor& cpuIndices,
                              const std::vector<float>& upstreamGradient,
                              uint32_t batchSize) {
    f.input->forward(cpuIndices, /*validationPass=*/false, batchSize);

    std::vector<Stream> dataStreams = f.embedding->getStreams();
    ASSERT_EQ(dataStreams.size(), 1u);
    Stream dataStream = dataStreams[0];

    std::optional<Tensor> errorTensorOpt = f.sink->getErrorOutput();
    ASSERT_TRUE(errorTensorOpt.has_value());
    Tensor errorTensor = errorTensorOpt.value();
    Tensor cpuError = makeCpuFloatTensor(errorTensor.getDataType(), errorTensor.getDimensions(), upstreamGradient);
    copyCpuToExistingGpu(errorTensor, cpuError, dataStream);

    f.embedding->backward(errorTensor, batchSize);
    ASSERT_TRUE(f.embedding->getGradientUpdateStream().has_value());
    f.embedding->getGradientUpdateStream().value().synchronize();
}

RaggedEmbeddingNetworkFixture makeRaggedEmbeddingNetwork(uint64_t vocabularySize,
                                                         uint64_t embeddingDim,
                                                         uint64_t maxTotalValues,
                                                         uint32_t batchSize,
                                                         DataType offsetsDataType,
                                                         std::optional<uint64_t> paddingIndex,
                                                         float learningRate) {
    RaggedEmbeddingNetworkFixture f;
    f.valuesInput = std::make_shared<NetworkInput>(gpuPlacement, DataType::UINT32, std::vector<uint64_t>{maxTotalValues});
    f.activeCountInput =
        std::make_shared<NetworkInput>(gpuPlacement, offsetsDataType, std::vector<uint64_t>{1});
    f.weightsParameter =
        std::make_shared<PhysicalParameter>("weights", true, std::vector<uint64_t>{vocabularySize, embeddingDim}, DataType::FP32);
    f.optimizer = std::make_shared<Sgd>(1002, learningRate, /*decay=*/0.0f, /*momentum=*/0.0f, /*useNesterovMomentum=*/false);
    f.weightsParameter->setOptimizer(f.optimizer);
    f.embedding = std::make_shared<Embedding>(gpuPlacement,
                                              std::vector<std::shared_ptr<PhysicalParameter>>{f.weightsParameter},
                                              vocabularySize,
                                              embeddingDim,
                                              DataType::FP32,
                                              paddingIndex,
                                              /*sparseGradients=*/true,
                                              /*inferenceOnly=*/false,
                                              /*stampedId=*/-1,
                                              RaggedEmbeddingConfig{.batchSize = batchSize,
                                                                    .maxTotalValues = maxTotalValues,
                                                                    .elementsPerValue = 1,
                                                                    .offsetsDataType = offsetsDataType});
    f.sink = std::make_shared<EmbeddingErrorSink>();

    // RP6B represents this direct physical ragged application as values port 0
    // plus the managed active-count scalar on port 1. Only values backpropagate.
    f.valuesInput->connectToNextLayer(f.embedding.get(), /*driverConnectionType=*/0, /*loaderConnectionType=*/0);
    f.activeCountInput->connectToNextLayer(f.embedding.get(), /*driverConnectionType=*/0, /*loaderConnectionType=*/1);
    f.embedding->connectToNextLayer(f.sink.get(), /*driverConnectionType=*/0);

    f.valuesInput->compile();
    f.activeCountInput->compile();
    f.embedding->compile();
    f.sink->compile();

    f.valuesInput->initialize();
    f.activeCountInput->initialize();
    f.embedding->initialize();
    f.sink->initialize();
    return f;
}

void runRaggedEmbeddingTrainingPass(RaggedEmbeddingNetworkFixture& f,
                                    Tensor& cpuIndices,
                                    Tensor& cpuOffsets,
                                    const std::vector<float>& upstreamGradient,
                                    uint32_t batchSize) {
    f.valuesInput->forward(cpuIndices, /*validationPass=*/false, batchSize);

    Tensor cpuActiveCount(cpuOffsets.getPlacement(), TensorDescriptor(cpuOffsets.getDataType(), {1}));
    if (cpuOffsets.getDataType() == DataType::UINT32) {
        cpuActiveCount.getMemPtr<uint32_t>()[0] = cpuOffsets.getMemPtr<uint32_t>()[batchSize];
    } else if (cpuOffsets.getDataType() == DataType::UINT64) {
        cpuActiveCount.getMemPtr<uint64_t>()[0] = cpuOffsets.getMemPtr<uint64_t>()[batchSize];
    } else {
        throw std::runtime_error("Ragged Embedding test received a non-canonical offsets dtype.");
    }
    f.activeCountInput->forward(cpuActiveCount, /*validationPass=*/false, batchSize);

    std::vector<Stream> dataStreams = f.embedding->getStreams();
    ASSERT_EQ(dataStreams.size(), 2u);
    Stream valuesStream = dataStreams[0];

    std::optional<Tensor> errorTensorOpt = f.sink->getErrorOutput();
    ASSERT_TRUE(errorTensorOpt.has_value());
    Tensor errorTensor = errorTensorOpt.value();
    Tensor cpuError = makeCpuFloatTensor(errorTensor.getDataType(), errorTensor.getDimensions(), upstreamGradient);
    copyCpuToExistingGpu(errorTensor, cpuError, valuesStream);

    f.embedding->backward(errorTensor, batchSize);
    ASSERT_TRUE(f.embedding->getGradientUpdateStream().has_value());
    f.embedding->getGradientUpdateStream().value().synchronize();
}

}  // namespace

TEST(EmbeddingRaggedRuntimeTest, ForwardUsesActiveExtentAndNeverTouchesInactiveIndexCapacity) {
    Stream stream(gpuPlacement);

    constexpr uint64_t vocabularySize = 4;
    constexpr uint64_t embeddingDim = 2;
    constexpr uint64_t maxTotalValues = 6;
    Tensor cpuWeights = makeCpuFloatTensor(DataType::FP32,
                                           {vocabularySize, embeddingDim},
                                           {0.0f, 1.0f, 10.0f, 11.0f, 20.0f, 21.0f, 30.0f, 31.0f});
    Tensor gpuWeights = copyCpuToGpu(cpuWeights, stream);

    for (DataType offsetsDtype : {DataType::UINT32, DataType::UINT64}) {
        Tensor cpuIndices = makeCpuUint32Tensor(
            {maxTotalValues}, {1U, 2U, 3U, std::numeric_limits<uint32_t>::max(), std::numeric_limits<uint32_t>::max(),
                               std::numeric_limits<uint32_t>::max()});
        Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);

        Tensor cpuOffsets = offsetsDtype == DataType::UINT32
            ? makeCpuUint32Tensor({4}, {0U, 1U, 1U, 3U})
            : makeCpuUint64Tensor({4}, {0ULL, 1ULL, 1ULL, 3ULL});
        Tensor gpuOffsets = copyCpuToGpu(cpuOffsets, stream);
        RaggedRuntimeExtent extent = raggedRuntimeExtentFromOffsets(gpuOffsets, 3, maxTotalValues, 1);

        const float nan = std::numeric_limits<float>::quiet_NaN();
        Tensor cpuOutput = makeCpuFloatTensor(
            DataType::FP32, {maxTotalValues, embeddingDim}, std::vector<float>(maxTotalValues * embeddingDim, nan));
        Tensor gpuOutput = copyCpuToGpu(cpuOutput, stream);
        auto prepared = prepareEmbeddingForwardRagged(gpuIndices, gpuWeights, gpuOutput, std::nullopt, extent);
        launchPreparedEmbeddingForward(*prepared, gpuIndices, gpuWeights, gpuOutput, stream);
        stream.synchronize();

        const std::vector<float> output = copyGpuFloatTensorToValues(gpuOutput, stream);
        expectAllClose(std::vector<float>(output.begin(), output.begin() + 6), {10.0f, 11.0f, 20.0f, 21.0f, 30.0f, 31.0f});
        for (size_t i = 6; i < output.size(); ++i) EXPECT_TRUE(std::isnan(output[i]));

        // Reuse the same prepared executable with an all-empty partition and
        // completely poisoned index capacity. No index may be read.
        Tensor cpuPoisonedIndices = makeCpuUint32Tensor(
            {maxTotalValues}, std::vector<uint32_t>(maxTotalValues, std::numeric_limits<uint32_t>::max()));
        copyCpuToExistingGpu(gpuIndices, cpuPoisonedIndices, stream);
        Tensor cpuEmptyOffsets = offsetsDtype == DataType::UINT32
            ? makeCpuUint32Tensor({4}, {0U, 0U, 0U, 0U})
            : makeCpuUint64Tensor({4}, {0ULL, 0ULL, 0ULL, 0ULL});
        copyCpuToExistingGpu(gpuOffsets, cpuEmptyOffsets, stream);
        copyCpuToExistingGpu(gpuOutput, cpuOutput, stream);
        launchPreparedEmbeddingForward(*prepared, gpuIndices, gpuWeights, gpuOutput, stream);
        stream.synchronize();
        const std::vector<float> emptyOutput = copyGpuFloatTensorToValues(gpuOutput, stream);
        for (float value : emptyOutput) EXPECT_TRUE(std::isnan(value));
    }
}

// Rows wider than a warp whose width is not a whole number of warp chunks take the row-packets copy. The widths give
// every packet: FP16 33 / 34 / 36 / 40 elements are 66 / 68 / 72 / 80 bytes (2, 4, 8, 16-byte packets), FP32 33 / 34 /
// 36 are 4, 8, 16 bytes, and wide rows (300, 1000) more packets than a warp has lanes. Out-of-range and padding rows are
// zeros; dense and ragged (the inactive capacity untouched). Values are small integers, exact in every dtype.
TEST(EmbeddingRaggedRuntimeTest, ForwardCopiesRowsOfAnyWidthInWholePackets) {
    Stream stream(gpuPlacement);
    constexpr uint64_t vocabularySize = 11;
    constexpr uint64_t paddingIndex = 4;
    constexpr uint64_t tokens = 70;
    constexpr uint64_t activeTokens = 45;
    const float nan = std::numeric_limits<float>::quiet_NaN();

    struct Case {
        DataType dtype;
        uint64_t width;
    };
    for (const Case c : {Case{DataType::FP16, 33}, Case{DataType::FP16, 34}, Case{DataType::FP16, 36}, Case{DataType::FP16, 40},
                         Case{DataType::BF16, 100}, Case{DataType::BF16, 300}, Case{DataType::FP32, 33}, Case{DataType::FP32, 34},
                         Case{DataType::FP32, 36}, Case{DataType::FP32, 1000}}) {
        SCOPED_TRACE(TensorDescriptor::getElementTypeName(c.dtype) + " width " + std::to_string(c.width));
        std::vector<float> table(vocabularySize * c.width);
        for (uint64_t r = 0; r < vocabularySize; ++r)
            for (uint64_t k = 0; k < c.width; ++k) table[r * c.width + k] = static_cast<float>(static_cast<int64_t>((r * 37 + k * 7) % 200) - 100);
        Tensor cpuWeights = makeCpuFloatTensor(c.dtype, {vocabularySize, c.width}, table);
        Tensor gpuWeights = copyCpuToGpu(cpuWeights, stream);

        std::vector<uint32_t> indexValues(tokens);
        for (uint64_t t = 0; t < tokens; ++t) indexValues[t] = static_cast<uint32_t>((t * 5 + 3) % (vocabularySize + 2));  // some >= vocab
        Tensor cpuIndices = makeCpuUint32Tensor({tokens}, indexValues);
        Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);

        std::vector<float> expected(tokens * c.width);
        for (uint64_t t = 0; t < tokens; ++t) {
            const uint64_t row = indexValues[t];
            const bool zero = row >= vocabularySize || row == paddingIndex;
            for (uint64_t k = 0; k < c.width; ++k) expected[t * c.width + k] = zero ? 0.0f : table[row * c.width + k];
        }

        Tensor cpuPoison = makeCpuFloatTensor(c.dtype, {tokens, c.width}, std::vector<float>(tokens * c.width, nan));
        Tensor gpuOutput = copyCpuToGpu(cpuPoison, stream);
        auto dense = prepareEmbeddingForward(gpuIndices, gpuWeights, gpuOutput, paddingIndex);
        launchPreparedEmbeddingForward(*dense, gpuIndices, gpuWeights, gpuOutput, stream);
        stream.synchronize();
        expectAllClose(copyGpuFloatTensorToValues(gpuOutput, stream), expected, 0.0f, 0.0f, "dense");

        Tensor cpuOffsets = makeCpuUint32Tensor({3}, {0U, 20U, static_cast<uint32_t>(activeTokens)});
        Tensor gpuOffsets = copyCpuToGpu(cpuOffsets, stream);
        RaggedRuntimeExtent extent = raggedRuntimeExtentFromOffsets(gpuOffsets, 2, tokens, 1);
        copyCpuToExistingGpu(gpuOutput, cpuPoison, stream);
        auto ragged = prepareEmbeddingForwardRagged(gpuIndices, gpuWeights, gpuOutput, paddingIndex, extent);
        launchPreparedEmbeddingForward(*ragged, gpuIndices, gpuWeights, gpuOutput, stream);
        stream.synchronize();
        const std::vector<float> output = copyGpuFloatTensorToValues(gpuOutput, stream);
        expectAllClose(std::vector<float>(output.begin(), output.begin() + activeTokens * c.width),
                       std::vector<float>(expected.begin(), expected.begin() + activeTokens * c.width),
                       0.0f,
                       0.0f,
                       "ragged");
        for (uint64_t i = activeTokens * c.width; i < output.size(); ++i) ASSERT_TRUE(std::isnan(output[i])) << "inactive element " << i;
    }
}

TEST(EmbeddingRaggedRuntimeTest, TrailingIndexDimensionsScaleActiveExtentByElementsPerValue) {
    Stream stream(gpuPlacement);

    constexpr uint64_t vocabularySize = 5;
    constexpr uint64_t maxTotalValues = 3;
    constexpr uint64_t elementsPerValue = 2;
    Tensor cpuIndices = makeCpuUint32Tensor(
        {maxTotalValues, elementsPerValue}, {1U, 2U, 3U, 1U, std::numeric_limits<uint32_t>::max(), std::numeric_limits<uint32_t>::max()});
    Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);
    Tensor cpuOffsets = makeCpuUint32Tensor({3}, {0U, 1U, 2U});
    Tensor gpuOffsets = copyCpuToGpu(cpuOffsets, stream);
    RaggedRuntimeExtent extent = raggedRuntimeExtentFromOffsets(gpuOffsets, 2, maxTotalValues, elementsPerValue);

    Tensor cpuWeights = makeCpuFloatTensor(DataType::FP32, {vocabularySize, 1}, {0.0f, 10.0f, 20.0f, 30.0f, 40.0f});
    Tensor gpuWeights = copyCpuToGpu(cpuWeights, stream);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    Tensor cpuOutput = makeCpuFloatTensor(DataType::FP32, {maxTotalValues, elementsPerValue, 1},
                                          std::vector<float>(maxTotalValues * elementsPerValue, nan));
    Tensor gpuOutput = copyCpuToGpu(cpuOutput, stream);
    auto forward = prepareEmbeddingForwardRagged(gpuIndices, gpuWeights, gpuOutput, std::nullopt, extent);
    launchPreparedEmbeddingForward(*forward, gpuIndices, gpuWeights, gpuOutput, stream);
    stream.synchronize();
    const std::vector<float> output = copyGpuFloatTensorToValues(gpuOutput, stream);
    expectAllClose(std::vector<float>(output.begin(), output.begin() + 4), {10.0f, 20.0f, 30.0f, 10.0f});
    EXPECT_TRUE(std::isnan(output[4]));
    EXPECT_TRUE(std::isnan(output[5]));

    Tensor cpuUpstream = makeCpuFloatTensor(DataType::FP32,
                                            {maxTotalValues, elementsPerValue, 1},
                                            {1.0f, 2.0f, 3.0f, 4.0f, nan, nan});
    Tensor gpuUpstream = copyCpuToGpu(cpuUpstream, stream);
    SparseRowGradient gradient = SparseRowGradient::allocate(gpuPlacement,
                                                             std::min<uint64_t>(maxTotalValues * elementsPerValue, vocabularySize),
                                                             vocabularySize,
                                                             1,
                                                             DataType::FP32,
                                                             SparseRowGradient::chooseRowDataType(vocabularySize));
    auto backward = prepareEmbeddingSparseGradientRagged(gpuIndices, gpuUpstream, gradient, std::nullopt, extent);
    launchPreparedEmbeddingSparseGradient(*backward, gpuIndices, gpuUpstream, gradient, stream);
    stream.synchronize();

    const std::vector<uint64_t> numRows = copyGpuRowTensorToUint64Values(gradient.numRows, stream);
    ASSERT_EQ(numRows, (std::vector<uint64_t>{3}));
    std::vector<uint64_t> rows = copyGpuRowTensorToUint64Values(gradient.rows, stream);
    rows.resize(3);
    EXPECT_EQ(rows, (std::vector<uint64_t>{1, 2, 3}));
    std::vector<float> values = copyGpuFloatTensorToValues(gradient.values, stream);
    values.resize(3);
    expectAllClose(values, {5.0f, 2.0f, 3.0f});
}

TEST(EmbeddingRaggedRuntimeTest, SparseGradientMapsInactiveCapacityToSentinelWithoutReadingPoison) {
    Stream stream(gpuPlacement);

    constexpr uint64_t vocabularySize = 5;
    constexpr uint64_t embeddingDim = 2;
    constexpr uint64_t maxTotalValues = 6;
    Tensor cpuIndices = makeCpuUint32Tensor(
        {maxTotalValues}, {1U, 2U, 1U, std::numeric_limits<uint32_t>::max(), std::numeric_limits<uint32_t>::max(),
                           std::numeric_limits<uint32_t>::max()});
    Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    Tensor cpuUpstream = makeCpuFloatTensor(
        DataType::FP32, {maxTotalValues, embeddingDim}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, nan, nan, nan, nan, nan, nan});
    Tensor gpuUpstream = copyCpuToGpu(cpuUpstream, stream);

    for (DataType offsetsDtype : {DataType::UINT32, DataType::UINT64}) {
        Tensor cpuOffsets = offsetsDtype == DataType::UINT32
            ? makeCpuUint32Tensor({4}, {0U, 1U, 1U, 3U})
            : makeCpuUint64Tensor({4}, {0ULL, 1ULL, 1ULL, 3ULL});
        Tensor gpuOffsets = copyCpuToGpu(cpuOffsets, stream);
        RaggedRuntimeExtent extent = raggedRuntimeExtentFromOffsets(gpuOffsets, 3, maxTotalValues, 1);

        SparseRowGradient gradient = SparseRowGradient::allocate(gpuPlacement,
                                                                 std::min<uint64_t>(maxTotalValues, vocabularySize),
                                                                 vocabularySize,
                                                                 embeddingDim,
                                                                 DataType::FP32,
                                                                 SparseRowGradient::chooseRowDataType(vocabularySize));
        auto prepared = prepareEmbeddingSparseGradientRagged(gpuIndices, gpuUpstream, gradient, std::nullopt, extent);
        launchPreparedEmbeddingSparseGradient(*prepared, gpuIndices, gpuUpstream, gradient, stream);
        stream.synchronize();

        const std::vector<uint64_t> numRows = copyGpuRowTensorToUint64Values(gradient.numRows, stream);
        ASSERT_EQ(numRows, (std::vector<uint64_t>{2}));
        std::vector<uint64_t> rows = copyGpuRowTensorToUint64Values(gradient.rows, stream);
        rows.resize(2);
        EXPECT_EQ(rows, (std::vector<uint64_t>{1, 2}));
        std::vector<float> values = copyGpuFloatTensorToValues(gradient.values, stream);
        values.resize(4);
        expectAllClose(values, {6.0f, 8.0f, 3.0f, 4.0f});
    }
}

TEST(EmbeddingRaggedRuntimeTest, Lwa4e3LogicalBytesUseActivePrefixAndSelectedRowsOnly) {
    constexpr uint64_t vocabularySize = 6;
    constexpr uint64_t embeddingDim = 2;
    constexpr uint32_t batchSize = 3;

    auto workForCapacity = [&](uint64_t capacity) {
        RaggedEmbeddingNetworkFixture f = makeRaggedEmbeddingNetwork(vocabularySize,
                                                                     embeddingDim,
                                                                     capacity,
                                                                     batchSize,
                                                                     DataType::UINT32,
                                                                     /*paddingIndex=*/0,
                                                                     /*learningRate=*/0.1f);
        EXPECT_TRUE(f.activeCountInput->getFeatureOutput().has_value());
        if (!f.activeCountInput->getFeatureOutput().has_value()) return std::vector<uint64_t>{};
        Tensor carrier = f.activeCountInput->getFeatureOutput().value();
        const RowPartitionDescriptor descriptor(batchSize, capacity, DataType::UINT32);
        RowPartitionRuntime::publishHostState(carrier, descriptor, carrier.getTensorId(), {0, 1, 1, 3});

        EXPECT_EQ(f.embedding->logicalByteCountForward(0), 60U);
        EXPECT_EQ(f.embedding->logicalByteCountBackward(0), 60U);
        EXPECT_EQ(f.embedding->logicalByteCountForward(2), 20U);
        EXPECT_EQ(f.embedding->logicalByteCountBackward(2), 20U);
        const std::vector<uint64_t> work{f.embedding->logicalByteCountForward(0),
                                         f.embedding->logicalByteCountBackward(0),
                                         f.embedding->logicalByteCountForward(2),
                                         f.embedding->logicalByteCountBackward(2)};

        // Sparse row ids are representation metadata; an all-empty partition has
        // no selected embedding rows and therefore no logical tensor traffic.
        RowPartitionRuntime::publishHostState(carrier, descriptor, carrier.getTensorId(), {0, 0, 0, 0});
        EXPECT_EQ(f.embedding->logicalByteCountForward(0), 0U);
        EXPECT_EQ(f.embedding->logicalByteCountBackward(0), 0U);

        f.sink->cleanup();
        f.embedding->cleanup();
        f.activeCountInput->cleanup();
        f.valuesInput->cleanup();
        return work;
    };

    EXPECT_EQ(workForCapacity(6), workForCapacity(12));
}

TEST(EmbeddingRaggedRuntimeTest, SparseGradientSortsOnlyTheActiveTokensAcrossTilesAndPassCounts) {
    // The sort and the run-length encode take only the active tokens, read on the device. Vocabularies of 9 and 17 key
    // bits (2 and 3 sort passes: the sorted pairs end in the materialized arrays and in the alternates), invalid and
    // padding tokens among the active ones, and one prepared producer launched with active counts that shrink, grow
    // and reach 0, so nothing an earlier launch left past the count may be read. Token capacities of 5000 (several
    // sort and run tiles), 4096 (the most the one-block sort takes) and 1000 (a part-full block).
    Stream stream(gpuPlacement);
    constexpr uint64_t embeddingDim = 4;
    constexpr uint64_t paddingIndex = 7;
    struct Shape {
        uint64_t maxTotalValues;
        uint64_t vocabularySize;
    };
    for (const Shape shape : {Shape{5000, 300}, Shape{5000, 70000}, Shape{4096, 300}, Shape{4096, 70000}, Shape{1000, 300},
                              Shape{1000, 70000}}) {
        const uint64_t maxTotalValues = shape.maxTotalValues;
        const uint64_t vocabularySize = shape.vocabularySize;
        SCOPED_TRACE("capacity " + std::to_string(maxTotalValues) + " vocabulary " + std::to_string(vocabularySize));
        std::vector<uint32_t> indices(maxTotalValues);
        std::vector<float> upstream(maxTotalValues * embeddingDim);
        uint64_t state = 0x9e3779b97f4a7c15ULL ^ vocabularySize;
        auto next = [&state]() {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            return static_cast<uint32_t>(state >> 33);
        };
        for (uint64_t t = 0; t < maxTotalValues; ++t) {
            const uint32_t r = next();
            // Mostly a few hundred rows (long runs), some anywhere in the vocabulary, some invalid, some padding.
            indices[t] = r % 16 == 0   ? static_cast<uint32_t>(vocabularySize + r % 5)
                         : r % 16 == 1 ? static_cast<uint32_t>(paddingIndex)
                         : r % 4 == 0  ? static_cast<uint32_t>(next() % vocabularySize)
                                       : static_cast<uint32_t>(next() % 200);
            for (uint64_t d = 0; d < embeddingDim; ++d)
                upstream[t * embeddingDim + d] = static_cast<float>(next() % 9) - 4.0f;
        }
        Tensor cpuIndices = makeCpuUint32Tensor({maxTotalValues}, indices);
        Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);
        Tensor cpuUpstream = makeCpuFloatTensor(DataType::FP32, {maxTotalValues, embeddingDim}, upstream);
        Tensor gpuUpstream = copyCpuToGpu(cpuUpstream, stream);
        Tensor cpuOffsets = makeCpuUint32Tensor({2}, {0U, 0U});
        Tensor gpuOffsets = copyCpuToGpu(cpuOffsets, stream);
        RaggedRuntimeExtent extent = raggedRuntimeExtentFromOffsets(gpuOffsets, 1, maxTotalValues, 1);

        SparseRowGradient gradient = SparseRowGradient::allocate(gpuPlacement,
                                                                 std::min<uint64_t>(maxTotalValues, vocabularySize),
                                                                 vocabularySize,
                                                                 embeddingDim,
                                                                 DataType::FP32,
                                                                 SparseRowGradient::chooseRowDataType(vocabularySize));
        auto prepared = prepareEmbeddingSparseGradientRagged(gpuIndices, gpuUpstream, gradient, paddingIndex, extent);

        for (const uint32_t requested : {3001U, 1200U, 0U, 5000U, 513U, 4097U}) {
            const uint32_t active = static_cast<uint32_t>(std::min<uint64_t>(requested, maxTotalValues));
            SCOPED_TRACE("active " + std::to_string(active));
            Tensor cpuActiveOffsets = makeCpuUint32Tensor({2}, {0U, active});
            copyCpuToExistingGpu(gpuOffsets, cpuActiveOffsets, stream);
            launchPreparedEmbeddingSparseGradient(*prepared, gpuIndices, gpuUpstream, gradient, stream);
            stream.synchronize();

            std::vector<uint64_t> expectedRows;
            std::vector<float> sums(vocabularySize * embeddingDim, 0.0f);
            std::vector<bool> seen(vocabularySize, false);
            for (uint64_t t = 0; t < active; ++t) {
                const uint64_t row = indices[t];
                if (row >= vocabularySize || row == paddingIndex) continue;
                seen[row] = true;
                for (uint64_t d = 0; d < embeddingDim; ++d)
                    sums[row * embeddingDim + d] += upstream[t * embeddingDim + d];
            }
            std::vector<float> expectedValues;
            for (uint64_t row = 0; row < vocabularySize; ++row) {
                if (!seen[row]) continue;
                expectedRows.push_back(row);
                for (uint64_t d = 0; d < embeddingDim; ++d) expectedValues.push_back(sums[row * embeddingDim + d]);
            }

            const std::vector<uint64_t> numRows = copyGpuRowTensorToUint64Values(gradient.numRows, stream);
            ASSERT_EQ(numRows[0], expectedRows.size());
            std::vector<uint64_t> rows = copyGpuRowTensorToUint64Values(gradient.rows, stream);
            rows.resize(expectedRows.size());
            EXPECT_EQ(rows, expectedRows);
            std::vector<float> values = copyGpuFloatTensorToValues(gradient.values, stream);
            values.resize(expectedValues.size());
            expectAllClose(values, expectedValues, 0.0f, 0.0f, "ragged sparse gradient over the active tokens");
        }
    }
}

TEST(EmbeddingRaggedRuntimeTest, EndToEndSparseTrainingReusesCapturedGraphAcrossChangingActiveExtent) {
    constexpr uint64_t vocabularySize = 6;
    constexpr uint64_t embeddingDim = 2;
    constexpr uint64_t maxTotalValues = 6;
    constexpr uint32_t batchSize = 3;
    constexpr float learningRate = 0.3f;

    RaggedEmbeddingNetworkFixture f = makeRaggedEmbeddingNetwork(vocabularySize,
                                                                 embeddingDim,
                                                                 maxTotalValues,
                                                                 batchSize,
                                                                 DataType::UINT32,
                                                                 /*paddingIndex=*/0,
                                                                 learningRate);

    const std::vector<float> initialWeights{
        1.0f, 2.0f,
        3.0f, 4.0f,
        5.0f, 6.0f,
        7.0f, 8.0f,
        9.0f, 10.0f,
        11.0f, 12.0f,
    };
    ASSERT_TRUE(f.weightsParameter->getStorage().has_value());
    Tensor weights = f.weightsParameter->getStorage().value();
    Stream valuesStream = f.embedding->getStreams().at(0);
    Tensor cpuWeights = makeCpuFloatTensor(DataType::FP32, {vocabularySize, embeddingDim}, initialWeights);
    copyCpuToExistingGpu(weights, cpuWeights, valuesStream);

    SgdReferenceState expected;
    expected.weights = initialWeights;
    const float nan = std::numeric_limits<float>::quiet_NaN();

    // Pass 1: only the first three packed tokens are active. The inactive
    // capacity intentionally contains valid vocabulary rows and NaN gradients;
    // reading either would poison otherwise untouched weights.
    std::vector<uint32_t> pass1Indices{1U, 2U, 1U, 3U, 4U, 5U};
    std::vector<float> pass1Upstream{
        1.0f, 2.0f,
        3.0f, 4.0f,
        5.0f, 6.0f,
        nan, nan,
        nan, nan,
        nan, nan,
    };
    Tensor pass1CpuIndices = makeCpuUint32Tensor({maxTotalValues}, pass1Indices);
    Tensor pass1CpuOffsets = makeCpuUint32Tensor({batchSize + 1}, {0U, 1U, 1U, 3U});
    // The dense reference helper sees the physical tail, so replace inactive
    // indices with out-of-range sentinels before computing the expected update.
    std::vector<uint32_t> pass1ReferenceIndices = pass1Indices;
    for (uint64_t i = 3; i < pass1ReferenceIndices.size(); ++i) pass1ReferenceIndices[i] = static_cast<uint32_t>(vocabularySize);
    applyEmbeddingSgdReferencePass(expected,
                                   toUint64(pass1ReferenceIndices),
                                   pass1Upstream,
                                   vocabularySize,
                                   embeddingDim,
                                   /*paddingIndex=*/0,
                                   batchSize,
                                   learningRate,
                                   /*momentum=*/0.0f,
                                   /*useNesterovMomentum=*/false);
    runRaggedEmbeddingTrainingPass(f, pass1CpuIndices, pass1CpuOffsets, pass1Upstream, batchSize);
    Stream gradientStream = f.embedding->getGradientUpdateStream().value();
    expectAllClose(copyGpuFloatTensorToValues(weights, gradientStream), expected.weights, 2e-5f, 2e-5f, "ragged embedding pass 1");

    // Pass 2 reuses the captured sparse-update graph but shrinks the active
    // extent to one token. Valid, very large tail gradients must remain ignored.
    std::vector<uint32_t> pass2Indices{4U, 1U, 2U, 3U, 1U, 2U};
    std::vector<float> pass2Upstream{
        2.0f, -1.0f,
        1000.0f, 1000.0f,
        1000.0f, 1000.0f,
        1000.0f, 1000.0f,
        1000.0f, 1000.0f,
        1000.0f, 1000.0f,
    };
    Tensor pass2CpuIndices = makeCpuUint32Tensor({maxTotalValues}, pass2Indices);
    Tensor pass2CpuOffsets = makeCpuUint32Tensor({batchSize + 1}, {0U, 0U, 1U, 1U});
    std::vector<uint32_t> pass2ReferenceIndices = pass2Indices;
    for (uint64_t i = 1; i < pass2ReferenceIndices.size(); ++i) pass2ReferenceIndices[i] = static_cast<uint32_t>(vocabularySize);
    applyEmbeddingSgdReferencePass(expected,
                                   toUint64(pass2ReferenceIndices),
                                   pass2Upstream,
                                   vocabularySize,
                                   embeddingDim,
                                   /*paddingIndex=*/0,
                                   batchSize,
                                   learningRate,
                                   /*momentum=*/0.0f,
                                   /*useNesterovMomentum=*/false);
    runRaggedEmbeddingTrainingPass(f, pass2CpuIndices, pass2CpuOffsets, pass2Upstream, batchSize);
    expectAllClose(copyGpuFloatTensorToValues(weights, gradientStream), expected.weights, 2e-5f, 2e-5f, "ragged embedding pass 2");

    // Pass 3 is all-empty. It exercises active_count==0 through the same
    // captured graph and must not update any row.
    std::vector<uint32_t> pass3Indices{1U, 2U, 3U, 4U, 5U, 1U};
    std::vector<float> pass3Upstream(maxTotalValues * embeddingDim, 5000.0f);
    Tensor pass3CpuIndices = makeCpuUint32Tensor({maxTotalValues}, pass3Indices);
    Tensor pass3CpuOffsets = makeCpuUint32Tensor({batchSize + 1}, {0U, 0U, 0U, 0U});
    runRaggedEmbeddingTrainingPass(f, pass3CpuIndices, pass3CpuOffsets, pass3Upstream, batchSize);
    expectAllClose(copyGpuFloatTensorToValues(weights, gradientStream), expected.weights, 2e-5f, 2e-5f, "ragged embedding all-empty pass");

    EXPECT_FALSE(f.optimizer->getWeightsGradient().has_value());
    ASSERT_TRUE(f.optimizer->getSparseRowGradient().has_value());
    EXPECT_EQ(copyGpuRowTensorToUint64Values(f.optimizer->getSparseRowGradient()->numRows, gradientStream)[0], 0u);
}

TEST(EmbeddingSparseBackwardTest, SparseGradientProducerReducesDuplicatesAndSkipsPaddingAndOutOfRangeRows) {
    Stream stream(gpuPlacement);

    constexpr uint64_t vocabularySize = 6;
    constexpr uint64_t embeddingDim = 3;
    const std::vector<uint32_t> indices{4, 2, 4, 1, 6, 2, 0, 1};
    const std::vector<float> upstream{
        1.0f,   2.0f,   3.0f,   4.0f,  5.0f,  6.0f,  7.0f,   8.0f,   9.0f,   10.0f, 11.0f, 12.0f,
        100.0f, 100.0f, 100.0f, 13.0f, 14.0f, 15.0f, 200.0f, 200.0f, 200.0f, 16.0f, 17.0f, 18.0f,
    };

    Tensor cpuIndices = makeCpuUint32Tensor({indices.size()}, indices);
    Tensor cpuUpstream = makeCpuFloatTensor(DataType::FP32, {indices.size(), embeddingDim}, upstream);
    Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);
    Tensor gpuUpstream = copyCpuToGpu(cpuUpstream, stream);

    SparseRowGradient gradient = SparseRowGradient::allocate(gpuPlacement,
                                                             /*capacity=*/std::min<uint64_t>(indices.size(), vocabularySize),
                                                             vocabularySize,
                                                             embeddingDim,
                                                             DataType::FP32,
                                                             SparseRowGradient::chooseRowDataType(vocabularySize));
    ASSERT_EQ(gradient.rows.getDataType(), DataType::UINT16);
    auto prepared = prepareEmbeddingSparseGradient(gpuIndices, gpuUpstream, gradient, /*paddingIndex=*/0);
    launchPreparedEmbeddingSparseGradient(*prepared, gpuIndices, gpuUpstream, gradient, stream);
    stream.synchronize();

    const std::vector<uint64_t> numRows = copyGpuRowTensorToUint64Values(gradient.numRows, stream);
    ASSERT_EQ(numRows.size(), 1u);
    ASSERT_EQ(numRows[0], 3u);

    std::vector<uint64_t> rows = copyGpuRowTensorToUint64Values(gradient.rows, stream);
    rows.resize(numRows[0]);
    EXPECT_EQ(rows, (std::vector<uint64_t>{1, 2, 4}));

    std::vector<float> values = copyGpuFloatTensorToValues(gradient.values, stream);
    values.resize(numRows[0] * embeddingDim);
    expectAllClose(values,
                   std::vector<float>{
                       26.0f,
                       28.0f,
                       30.0f,
                       17.0f,
                       19.0f,
                       21.0f,
                       8.0f,
                       10.0f,
                       12.0f,
                   },
                   1e-5f,
                   1e-5f,
                   "sparse gradient values");
}

TEST(EmbeddingSparseBackwardTest, SparseGradientProducerRleWritesDirectlyIntoRowsWithSentinelScratchSlot) {
    Stream stream(gpuPlacement);

    constexpr uint64_t vocabularySize = 4;
    constexpr uint64_t embeddingDim = 2;
    const std::vector<uint32_t> indices{0, 1, 2, 3, 4, 1, 3};
    const std::vector<float> upstream{
        1.0f,
        10.0f,
        2.0f,
        20.0f,
        3.0f,
        30.0f,
        4.0f,
        40.0f,
        100.0f,
        100.0f,
        5.0f,
        50.0f,
        6.0f,
        60.0f,
    };

    Tensor cpuIndices = makeCpuUint32Tensor({indices.size()}, indices);
    Tensor cpuUpstream = makeCpuFloatTensor(DataType::FP32, {indices.size(), embeddingDim}, upstream);
    Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);
    Tensor gpuUpstream = copyCpuToGpu(cpuUpstream, stream);

    SparseRowGradient gradient = SparseRowGradient::allocate(gpuPlacement,
                                                             /*capacity=*/std::min<uint64_t>(indices.size(), vocabularySize),
                                                             vocabularySize,
                                                             embeddingDim,
                                                             DataType::FP32,
                                                             SparseRowGradient::chooseRowDataType(vocabularySize));
    ASSERT_EQ(gradient.capacity, vocabularySize);
    ASSERT_EQ(gradient.rows.getTotalNumElements(), vocabularySize + 1);

    auto prepared = prepareEmbeddingSparseGradient(gpuIndices, gpuUpstream, gradient, std::nullopt);
    launchPreparedEmbeddingSparseGradient(*prepared, gpuIndices, gpuUpstream, gradient, stream);
    stream.synchronize();

    const std::vector<uint64_t> numRows = copyGpuRowTensorToUint64Values(gradient.numRows, stream);
    ASSERT_EQ(numRows.size(), 1u);
    ASSERT_EQ(numRows[0], vocabularySize);

    std::vector<uint64_t> rows = copyGpuRowTensorToUint64Values(gradient.rows, stream);
    ASSERT_GE(rows.size(), vocabularySize + 1);
    rows.resize(numRows[0]);
    EXPECT_EQ(rows, (std::vector<uint64_t>{0, 1, 2, 3}));

    std::vector<float> values = copyGpuFloatTensorToValues(gradient.values, stream);
    values.resize(numRows[0] * embeddingDim);
    expectAllClose(values,
                   std::vector<float>{
                       1.0f,
                       10.0f,
                       7.0f,
                       70.0f,
                       3.0f,
                       30.0f,
                       10.0f,
                       100.0f,
                   },
                   1e-5f,
                   1e-5f,
                   "sparse gradient values with direct RLE rows");
}

TEST(EmbeddingSparseBackwardTest, SparseGradientProducerReducesSmallAndWideFixedEmbeddingDimensions) {
    Stream stream(gpuPlacement);

    constexpr uint64_t vocabularySize = 3;
    const std::vector<uint32_t> indices{2, 0, 2, 1};

    for (uint64_t embeddingDim : {4ULL, 8ULL, 512ULL, 768ULL, 1024ULL, 2048ULL, 4096ULL}) {
        std::vector<float> upstream(indices.size() * embeddingDim);
        for (uint64_t token = 0; token < indices.size(); ++token) {
            const float tokenBase = token == 0 ? 1.0f : token == 1 ? 10.0f : token == 2 ? 100.0f : 1000.0f;
            for (uint64_t d = 0; d < embeddingDim; ++d) {
                upstream[token * embeddingDim + d] = tokenBase + static_cast<float>(d);
            }
        }

        Tensor cpuIndices = makeCpuUint32Tensor({indices.size()}, indices);
        Tensor cpuUpstream = makeCpuFloatTensor(DataType::FP32, {indices.size(), embeddingDim}, upstream);
        Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);
        Tensor gpuUpstream = copyCpuToGpu(cpuUpstream, stream);

        SparseRowGradient gradient = SparseRowGradient::allocate(gpuPlacement,
                                                                 /*capacity=*/std::min<uint64_t>(indices.size(), vocabularySize),
                                                                 vocabularySize,
                                                                 embeddingDim,
                                                                 DataType::FP32,
                                                                 SparseRowGradient::chooseRowDataType(vocabularySize));
        auto prepared = prepareEmbeddingSparseGradient(gpuIndices, gpuUpstream, gradient, std::nullopt);
        launchPreparedEmbeddingSparseGradient(*prepared, gpuIndices, gpuUpstream, gradient, stream);
        stream.synchronize();

        const std::vector<uint64_t> numRows = copyGpuRowTensorToUint64Values(gradient.numRows, stream);
        ASSERT_EQ(numRows.size(), 1u);
        ASSERT_EQ(numRows[0], 3u) << "embeddingDim=" << embeddingDim;

        std::vector<uint64_t> rows = copyGpuRowTensorToUint64Values(gradient.rows, stream);
        rows.resize(numRows[0]);
        EXPECT_EQ(rows, (std::vector<uint64_t>{0, 1, 2})) << "embeddingDim=" << embeddingDim;

        std::vector<float> expected;
        expected.reserve(numRows[0] * embeddingDim);
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            expected.push_back(10.0f + static_cast<float>(d));
        }
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            expected.push_back(1000.0f + static_cast<float>(d));
        }
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            expected.push_back(101.0f + 2.0f * static_cast<float>(d));
        }

        std::vector<float> values = copyGpuFloatTensorToValues(gradient.values, stream);
        values.resize(expected.size());
        expectAllClose(values, expected, 1e-5f, 1e-5f, "small/wide fixed-D sparse gradient values");
    }
}

TEST(EmbeddingSparseBackwardTest, SparseGradientProducerHandlesOddLargeVectorizedJitEmbeddingDimensions) {
    Stream stream(gpuPlacement);

    constexpr uint64_t vocabularySize = 4;
    const std::vector<uint32_t> indices{2, 1, 2, 3};

    for (uint64_t embeddingDim : {4097ULL, 16385ULL}) {
        std::vector<float> upstream(indices.size() * embeddingDim);
        for (uint64_t token = 0; token < indices.size(); ++token) {
            const float tokenBase = token == 0 ? 1.0f : token == 1 ? 10.0f : token == 2 ? 100.0f : 1000.0f;
            for (uint64_t d = 0; d < embeddingDim; ++d) {
                upstream[token * embeddingDim + d] = tokenBase + static_cast<float>(d % 97) * 0.01f;
            }
        }

        Tensor cpuIndices = makeCpuUint32Tensor({indices.size()}, indices);
        Tensor cpuUpstream = makeCpuFloatTensor(DataType::FP32, {indices.size(), embeddingDim}, upstream);
        Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);
        Tensor gpuUpstream = copyCpuToGpu(cpuUpstream, stream);

        SparseRowGradient gradient = SparseRowGradient::allocate(gpuPlacement,
                                                                 /*capacity=*/std::min<uint64_t>(indices.size(), vocabularySize),
                                                                 vocabularySize,
                                                                 embeddingDim,
                                                                 DataType::FP32,
                                                                 SparseRowGradient::chooseRowDataType(vocabularySize));
        auto prepared = prepareEmbeddingSparseGradient(gpuIndices, gpuUpstream, gradient, std::nullopt);
        launchPreparedEmbeddingSparseGradient(*prepared, gpuIndices, gpuUpstream, gradient, stream);
        stream.synchronize();

        const std::vector<uint64_t> numRows = copyGpuRowTensorToUint64Values(gradient.numRows, stream);
        ASSERT_EQ(numRows.size(), 1u);
        ASSERT_EQ(numRows[0], 3u) << "embeddingDim=" << embeddingDim;

        std::vector<uint64_t> rows = copyGpuRowTensorToUint64Values(gradient.rows, stream);
        rows.resize(numRows[0]);
        EXPECT_EQ(rows, (std::vector<uint64_t>{1, 2, 3})) << "embeddingDim=" << embeddingDim;

        std::vector<float> expected;
        expected.reserve(numRows[0] * embeddingDim);
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            expected.push_back(upstream[1ULL * embeddingDim + d]);
        }
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            expected.push_back(upstream[0ULL * embeddingDim + d] + upstream[2ULL * embeddingDim + d]);
        }
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            expected.push_back(upstream[3ULL * embeddingDim + d]);
        }

        std::vector<float> values = copyGpuFloatTensorToValues(gradient.values, stream);
        values.resize(expected.size());
        expectAllClose(values, expected, 1e-5f, 1e-5f, "odd large-D sparse gradient values");
    }
}

TEST(EmbeddingSparseBackwardTest, SparseGradientProducerBucketizesLowHighAndUltraHighRuns) {
    Stream stream(gpuPlacement);

    constexpr uint64_t vocabularySize = 5;
    constexpr uint64_t embeddingDim = 16;
    std::vector<uint32_t> indices;
    auto appendRun = [&](uint32_t row, uint32_t count) {
        for (uint32_t i = 0; i < count; ++i) {
            indices.push_back(row);
        }
    };
    appendRun(4, 1025);  // ultra-high bucket: count >= 1024, including a partial-tail chunk.
    appendRun(2, 16);    // low bucket: count <= 16.
    appendRun(1, 1);     // low bucket: singleton.
    appendRun(3, 17);    // high bucket: 17 <= count < 1024.

    std::vector<float> upstream(indices.size() * embeddingDim, 1.0f);
    Tensor cpuIndices = makeCpuUint32Tensor({indices.size()}, indices);
    Tensor cpuUpstream = makeCpuFloatTensor(DataType::FP32, {indices.size(), embeddingDim}, upstream);
    Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);
    Tensor gpuUpstream = copyCpuToGpu(cpuUpstream, stream);

    SparseRowGradient gradient = SparseRowGradient::allocate(gpuPlacement,
                                                             /*capacity=*/std::min<uint64_t>(indices.size(), vocabularySize),
                                                             vocabularySize,
                                                             embeddingDim,
                                                             DataType::FP32,
                                                             SparseRowGradient::chooseRowDataType(vocabularySize));
    auto prepared = prepareEmbeddingSparseGradient(gpuIndices, gpuUpstream, gradient, std::nullopt);
    EmbeddingSparseGradientProfileResult profile =
        profilePreparedEmbeddingSparseGradient(*prepared, gpuIndices, gpuUpstream, gradient, stream);
    stream.synchronize();

    EXPECT_EQ(profile.activeRows, 4u);
    EXPECT_EQ(profile.singletonRows, 1u);
    EXPECT_EQ(profile.duplicateRows, 3u);
    EXPECT_EQ(profile.lowRunRows, 2u);
    EXPECT_EQ(profile.highRunRows, 1u);
    EXPECT_EQ(profile.ultraHighRunRows, 1u);
    EXPECT_EQ(profile.lowRunTokens, 17u);
    EXPECT_EQ(profile.highRunTokens, 17u);
    EXPECT_EQ(profile.ultraHighRunTokens, 1025u);
    EXPECT_EQ(profile.maxRunCount, 1025u);

    const std::vector<uint64_t> numRows = copyGpuRowTensorToUint64Values(gradient.numRows, stream);
    ASSERT_EQ(numRows[0], 4u);
    std::vector<uint64_t> rows = copyGpuRowTensorToUint64Values(gradient.rows, stream);
    rows.resize(numRows[0]);
    EXPECT_EQ(rows, (std::vector<uint64_t>{1, 2, 3, 4}));

    std::vector<float> expected;
    for (float count : {1.0f, 16.0f, 17.0f, 1025.0f}) {
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            expected.push_back(count);
        }
    }
    std::vector<float> values = copyGpuFloatTensorToValues(gradient.values, stream);
    values.resize(expected.size());
    expectAllClose(values, expected, 1e-5f, 1e-5f, "bucketized sparse gradient values");
}

// 1627: the high-run reducer sums a row with eight lanes a vector, four tokens a lane at a time, a few rows a block.
// Rows of every length class of the high bucket (just past the low bucket, around the lanes' and the batches'
// multiples, the longest), an odd number of them so the last block is part full, at dimensions with several rows a
// block (D7), two (D64) and one row over two vector tiles (D260). Small integer values: every order of the sum is
// exact, so the values must match the host's exactly.
TEST(EmbeddingSparseBackwardTest, SparseGradientProducerSumsHighRunsOfEveryLengthAcrossBlocks) {
    Stream stream(gpuPlacement);

    constexpr uint64_t vocabularySize = 64;
    const std::vector<uint32_t> lengths{17, 18, 31, 32, 33, 40, 63, 64, 65, 100, 255, 256, 511};
    std::vector<uint32_t> indices;
    for (uint32_t r = 0; r < lengths.size(); ++r) {
        for (uint32_t k = 0; k < lengths[r]; ++k) {
            indices.push_back(r + 1U);
        }
    }
    std::mt19937 rng(1627);
    std::shuffle(indices.begin(), indices.end(), rng);

    for (uint64_t embeddingDim : {7ULL, 64ULL, 260ULL}) {
        SCOPED_TRACE("D=" + std::to_string(embeddingDim));
        std::vector<float> upstream(indices.size() * embeddingDim);
        for (uint64_t token = 0; token < indices.size(); ++token) {
            for (uint64_t d = 0; d < embeddingDim; ++d) {
                upstream[token * embeddingDim + d] = static_cast<float>(static_cast<int>(token % 11) - 5 + static_cast<int>(d % 3));
            }
        }
        Tensor cpuIndices = makeCpuUint32Tensor({indices.size()}, indices);
        Tensor cpuUpstream = makeCpuFloatTensor(DataType::FP32, {indices.size(), embeddingDim}, upstream);
        Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);
        Tensor gpuUpstream = copyCpuToGpu(cpuUpstream, stream);

        SparseRowGradient gradient = SparseRowGradient::allocate(gpuPlacement,
                                                                 /*capacity=*/std::min<uint64_t>(indices.size(), vocabularySize),
                                                                 vocabularySize,
                                                                 embeddingDim,
                                                                 DataType::FP32,
                                                                 SparseRowGradient::chooseRowDataType(vocabularySize));
        auto prepared = prepareEmbeddingSparseGradient(gpuIndices, gpuUpstream, gradient, std::nullopt);
        EmbeddingSparseGradientProfileResult profile =
            profilePreparedEmbeddingSparseGradient(*prepared, gpuIndices, gpuUpstream, gradient, stream);
        stream.synchronize();

        EXPECT_EQ(profile.activeRows, lengths.size());
        EXPECT_EQ(profile.highRunRows, lengths.size());
        EXPECT_EQ(profile.lowRunRows, 0u);
        EXPECT_EQ(profile.ultraHighRunRows, 0u);

        const std::vector<uint64_t> numRows = copyGpuRowTensorToUint64Values(gradient.numRows, stream);
        ASSERT_EQ(numRows[0], lengths.size());
        std::vector<float> expected(lengths.size() * embeddingDim, 0.0f);
        for (uint64_t token = 0; token < indices.size(); ++token) {
            for (uint64_t d = 0; d < embeddingDim; ++d) {
                expected[(indices[token] - 1U) * embeddingDim + d] += upstream[token * embeddingDim + d];
            }
        }
        std::vector<float> values = copyGpuFloatTensorToValues(gradient.values, stream);
        values.resize(expected.size());
        expectAllClose(values, expected, 0.0f, 0.0f, "high-run sparse gradient values");
    }
}

TEST(EmbeddingSparseBackwardTest, SparseGradientProducerBucketizesMoreThanOneLowRunBufferHalf) {
    Stream stream(gpuPlacement);

    constexpr uint64_t vocabularySize = 1300;
    constexpr uint64_t embeddingDim = 1;
    std::vector<uint32_t> indices;
    indices.reserve(vocabularySize);
    for (uint32_t row = 0; row < vocabularySize; ++row) {
        indices.push_back(row);
    }
    std::vector<float> upstream(indices.size() * embeddingDim, 1.0f);

    Tensor cpuIndices = makeCpuUint32Tensor({indices.size()}, indices);
    Tensor cpuUpstream = makeCpuFloatTensor(DataType::FP32, {indices.size(), embeddingDim}, upstream);
    Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);
    Tensor gpuUpstream = copyCpuToGpu(cpuUpstream, stream);

    SparseRowGradient gradient = SparseRowGradient::allocate(gpuPlacement,
                                                             /*capacity=*/vocabularySize,
                                                             vocabularySize,
                                                             embeddingDim,
                                                             DataType::FP32,
                                                             SparseRowGradient::chooseRowDataType(vocabularySize));
    auto prepared = prepareEmbeddingSparseGradient(gpuIndices, gpuUpstream, gradient, std::nullopt);
    launchPreparedEmbeddingSparseGradient(*prepared, gpuIndices, gpuUpstream, gradient, stream);
    stream.synchronize();

    const std::vector<uint64_t> numRows = copyGpuRowTensorToUint64Values(gradient.numRows, stream);
    ASSERT_EQ(numRows[0], vocabularySize);

    std::vector<uint64_t> rows = copyGpuRowTensorToUint64Values(gradient.rows, stream);
    rows.resize(numRows[0]);
    ASSERT_EQ(rows.size(), vocabularySize);
    for (uint64_t row = 0; row < vocabularySize; ++row) {
        EXPECT_EQ(rows[row], row);
    }

    std::vector<float> values = copyGpuFloatTensorToValues(gradient.values, stream);
    values.resize(vocabularySize * embeddingDim);
    for (float value : values) {
        EXPECT_FLOAT_EQ(value, 1.0f);
    }
}

TEST(EmbeddingSparseBackwardTest, SparseGradientProducerBucketizesMoreThanOneHighRunBufferHalf) {
    Stream stream(gpuPlacement);

    constexpr uint64_t vocabularySize = 1100;
    constexpr uint64_t embeddingDim = 1;
    constexpr uint32_t repeatsPerRow = 17;
    std::vector<uint32_t> indices;
    indices.reserve(vocabularySize * repeatsPerRow);
    for (uint32_t row = 0; row < vocabularySize; ++row) {
        for (uint32_t i = 0; i < repeatsPerRow; ++i) {
            indices.push_back(row);
        }
    }
    std::vector<float> upstream(indices.size() * embeddingDim, 1.0f);

    Tensor cpuIndices = makeCpuUint32Tensor({indices.size()}, indices);
    Tensor cpuUpstream = makeCpuFloatTensor(DataType::FP32, {indices.size(), embeddingDim}, upstream);
    Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);
    Tensor gpuUpstream = copyCpuToGpu(cpuUpstream, stream);

    SparseRowGradient gradient = SparseRowGradient::allocate(gpuPlacement,
                                                             /*capacity=*/vocabularySize,
                                                             vocabularySize,
                                                             embeddingDim,
                                                             DataType::FP32,
                                                             SparseRowGradient::chooseRowDataType(vocabularySize));
    auto prepared = prepareEmbeddingSparseGradient(gpuIndices, gpuUpstream, gradient, std::nullopt);
    launchPreparedEmbeddingSparseGradient(*prepared, gpuIndices, gpuUpstream, gradient, stream);
    stream.synchronize();

    const std::vector<uint64_t> numRows = copyGpuRowTensorToUint64Values(gradient.numRows, stream);
    ASSERT_EQ(numRows[0], vocabularySize);

    std::vector<uint64_t> rows = copyGpuRowTensorToUint64Values(gradient.rows, stream);
    rows.resize(numRows[0]);
    ASSERT_EQ(rows.size(), vocabularySize);
    for (uint64_t row = 0; row < vocabularySize; ++row) {
        EXPECT_EQ(rows[row], row);
    }

    std::vector<float> values = copyGpuFloatTensorToValues(gradient.values, stream);
    values.resize(vocabularySize * embeddingDim);
    for (float value : values) {
        EXPECT_FLOAT_EQ(value, static_cast<float>(repeatsPerRow));
    }
}


// 16 tiles of the finalize kernel (2,048 runs each), and a part of a 17th in the tests below.
constexpr uint32_t kManyFinalizeTilesRuns = 32768U;

TEST(EmbeddingSparseBackwardTest, CapturedSparseGradientFinalizerHandlesManyTilesOfUniqueRowsThenOneRow) {
    constexpr int deviceNum = 0;
    Stream stream(deviceNum);

    const uint64_t vocabularySize = kManyFinalizeTilesRuns + 512ULL;
    const uint64_t embeddingDim = 1;
    std::vector<uint32_t> indices(static_cast<size_t>(vocabularySize));
    for (uint32_t row = 0; row < indices.size(); ++row) {
        indices[row] = row;
    }
    std::vector<float> upstream(indices.size(), 1.0f);

    Tensor cpuIndices = makeCpuUint32Tensor({indices.size()}, indices);
    Tensor cpuUpstream = makeCpuFloatTensor(DataType::FP32, {indices.size(), embeddingDim}, upstream);
    Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);
    Tensor gpuUpstream = copyCpuToGpu(cpuUpstream, stream);

    SparseRowGradient gradient = SparseRowGradient::allocate(gpuPlacement,
                                                             /*capacity=*/vocabularySize,
                                                             vocabularySize,
                                                             embeddingDim,
                                                             DataType::FP32,
                                                             SparseRowGradient::chooseRowDataType(vocabularySize));
    auto prepared = prepareEmbeddingSparseGradient(gpuIndices, gpuUpstream, gradient, std::nullopt);

    CapturedEmbeddingSparseGradient captured(deviceNum);
    CudaGraphCaptureBuilder builder(stream);
    capturePreparedEmbeddingSparseGradient(builder, *prepared, gpuIndices, gpuUpstream, gradient, captured);
    CudaGraphExecutable executable = builder.endCaptureAndInstantiate(stream);
    captured.uploadTargetNodes(stream);

    executable.launch(stream);
    stream.synchronize();

    std::vector<uint64_t> numRows = copyGpuRowTensorToUint64Values(gradient.numRows, stream);
    ASSERT_EQ(numRows[0], vocabularySize);
    std::vector<uint64_t> rows = copyGpuRowTensorToUint64Values(gradient.rows, stream);
    rows.resize(numRows[0]);
    ASSERT_EQ(rows.size(), vocabularySize);
    std::vector<float> values = copyGpuFloatTensorToValues(gradient.values, stream);
    values.resize(numRows[0]);
    for (uint64_t row = 0; row < vocabularySize; row += 9973ULL) {
        EXPECT_EQ(rows[row], row) << "sampled row mismatch at " << row;
        EXPECT_FLOAT_EQ(values[row], 1.0f) << "sampled value mismatch at row " << row;
    }
    EXPECT_EQ(rows.back(), vocabularySize - 1ULL);
    EXPECT_FLOAT_EQ(values.back(), 1.0f);

    // The same captured graph with one run: the finalize's first tile writes the totals and every other tile does
    // nothing.
    std::fill(indices.begin(), indices.end(), 7U);
    std::fill(upstream.begin(), upstream.end(), 1.0f);
    Tensor smallCpuIndices = makeCpuUint32Tensor({indices.size()}, indices);
    Tensor smallCpuUpstream = makeCpuFloatTensor(DataType::FP32, {indices.size(), embeddingDim}, upstream);
    copyCpuToExistingGpu(gpuIndices, smallCpuIndices, stream);
    copyCpuToExistingGpu(gpuUpstream, smallCpuUpstream, stream);

    executable.launch(stream);
    stream.synchronize();

    numRows = copyGpuRowTensorToUint64Values(gradient.numRows, stream);
    ASSERT_EQ(numRows[0], 1u);
    rows = copyGpuRowTensorToUint64Values(gradient.rows, stream);
    rows.resize(numRows[0]);
    EXPECT_EQ(rows, (std::vector<uint64_t>{7}));
    values = copyGpuFloatTensorToValues(gradient.values, stream);
    values.resize(numRows[0]);
    EXPECT_FLOAT_EQ(values[0], static_cast<float>(indices.size()));
}

TEST(EmbeddingSparseBackwardTest, CapturedSparseGradientFinalizerBucketizesAcrossTilesAndTrimsSentinel) {
    constexpr int deviceNum = 0;
    Stream stream(deviceNum);

    const uint32_t lowUniqueRows = kManyFinalizeTilesRuns + 4U;
    const uint32_t highRow = lowUniqueRows;
    const uint32_t ultraRow = lowUniqueRows + 1U;
    const uint32_t sentinelRow = lowUniqueRows + 2U;
    const uint64_t vocabularySize = sentinelRow;
    constexpr uint64_t embeddingDim = 1;
    constexpr uint32_t highRepeats = 17U;
    constexpr uint32_t ultraRepeats = 1025U;
    constexpr uint32_t sentinelRepeats = 9U;

    std::vector<uint32_t> indices;
    indices.reserve(static_cast<size_t>(lowUniqueRows) + highRepeats + ultraRepeats + sentinelRepeats);
    for (uint32_t row = 0; row < lowUniqueRows; ++row) {
        indices.push_back(row);
    }
    for (uint32_t i = 0; i < highRepeats; ++i) {
        indices.push_back(highRow);
    }
    for (uint32_t i = 0; i < ultraRepeats; ++i) {
        indices.push_back(ultraRow);
    }
    for (uint32_t i = 0; i < sentinelRepeats; ++i) {
        indices.push_back(sentinelRow);  // out-of-range sentinel row; finalizer must trim it.
    }

    std::vector<float> upstream(indices.size(), 1.0f);
    Tensor cpuIndices = makeCpuUint32Tensor({indices.size()}, indices);
    Tensor cpuUpstream = makeCpuFloatTensor(DataType::FP32, {indices.size(), embeddingDim}, upstream);
    Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);
    Tensor gpuUpstream = copyCpuToGpu(cpuUpstream, stream);

    SparseRowGradient gradient = SparseRowGradient::allocate(gpuPlacement,
                                                             /*capacity=*/std::min<uint64_t>(indices.size(), vocabularySize),
                                                             vocabularySize,
                                                             embeddingDim,
                                                             DataType::FP32,
                                                             SparseRowGradient::chooseRowDataType(vocabularySize));
    auto prepared = prepareEmbeddingSparseGradient(gpuIndices, gpuUpstream, gradient, std::nullopt);

    CapturedEmbeddingSparseGradient captured(deviceNum);
    CudaGraphCaptureBuilder builder(stream);
    capturePreparedEmbeddingSparseGradient(builder, *prepared, gpuIndices, gpuUpstream, gradient, captured);
    CudaGraphExecutable executable = builder.endCaptureAndInstantiate(stream);
    captured.uploadTargetNodes(stream);

    executable.launch(stream);
    stream.synchronize();

    const uint64_t expectedRows = static_cast<uint64_t>(lowUniqueRows) + 2ULL;
    const std::vector<uint64_t> numRows = copyGpuRowTensorToUint64Values(gradient.numRows, stream);
    ASSERT_EQ(numRows[0], expectedRows);

    std::vector<uint64_t> rows = copyGpuRowTensorToUint64Values(gradient.rows, stream);
    rows.resize(numRows[0]);
    ASSERT_EQ(rows.size(), expectedRows);
    for (uint64_t row = 0; row < static_cast<uint64_t>(lowUniqueRows); row += 8191ULL) {
        EXPECT_EQ(rows[row], row) << "sampled low row mismatch at " << row;
    }
    EXPECT_EQ(rows[lowUniqueRows], static_cast<uint64_t>(highRow));
    EXPECT_EQ(rows[lowUniqueRows + 1ULL], static_cast<uint64_t>(ultraRow));

    std::vector<float> values = copyGpuFloatTensorToValues(gradient.values, stream);
    values.resize(numRows[0]);
    for (uint64_t row = 0; row < static_cast<uint64_t>(lowUniqueRows); row += 8191ULL) {
        EXPECT_FLOAT_EQ(values[row], 1.0f) << "sampled low value mismatch at row " << row;
    }
    EXPECT_FLOAT_EQ(values[lowUniqueRows], static_cast<float>(highRepeats));
    EXPECT_FLOAT_EQ(values[lowUniqueRows + 1ULL], static_cast<float>(ultraRepeats));

}

TEST(EmbeddingSparseBackwardTest, CapturedFusedSparseRowUpdateFinalizesManyTilesWithoutMaterializingValues) {
    constexpr int deviceNum = 0;
    Stream stream(deviceNum);

    const uint64_t vocabularySize = kManyFinalizeTilesRuns + 256ULL;
    const uint64_t embeddingDim = 1;
    constexpr float step = 0.25f;

    std::vector<uint32_t> indices(static_cast<size_t>(vocabularySize));
    for (uint32_t row = 0; row < indices.size(); ++row) {
        indices[row] = row;
    }
    // Add duplicates to prove the bucket metadata of a many-tile finalize still drives the fused update reducer.
    indices.push_back(3U);
    indices.push_back(3U);
    indices.push_back(11U);

    std::vector<float> upstream(indices.size(), 1.0f);
    std::vector<float> initialWeights(vocabularySize, 2.0f);

    Tensor cpuIndices = makeCpuUint32Tensor({indices.size()}, indices);
    Tensor cpuUpstream = makeCpuFloatTensor(DataType::FP32, {indices.size(), embeddingDim}, upstream);
    Tensor cpuWeights = makeCpuFloatTensor(DataType::FP32, {vocabularySize, embeddingDim}, initialWeights);
    Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);
    Tensor gpuUpstream = copyCpuToGpu(cpuUpstream, stream);
    Tensor weights = copyCpuToGpu(cpuWeights, stream);

    SparseRowGradient gradient = SparseRowGradient::allocate(gpuPlacement,
                                                             /*capacity=*/std::min<uint64_t>(indices.size(), vocabularySize),
                                                             vocabularySize,
                                                             embeddingDim,
                                                             DataType::FP32,
                                                             SparseRowGradient::chooseRowDataType(vocabularySize));
    std::vector<float> sentinelValues(gradient.capacity * embeddingDim, -777.0f);
    Tensor cpuSentinelValues = makeCpuFloatTensor(DataType::FP32, {gradient.capacity, embeddingDim}, sentinelValues);
    copyCpuToExistingGpu(gradient.values, cpuSentinelValues, stream);

    auto w = Expression::input("weights_in", DataType::FP32, DataType::FP32);
    auto g = Expression::input("gradient", DataType::FP32, DataType::FP32);
    auto stepScalar = Expression::runtimeScalar("step", DataType::FP32, DataType::FP32);
    auto updateOutputs = Expression::outputs({{"weights", (w - stepScalar * g).withOutputDType(DataType::FP32)}});

    std::unordered_map<std::string, SparseRowUpdateTensorBinding> updateInputs;
    updateInputs["weights_in"] = SparseRowUpdateTensorBinding{weights, SparseRowUpdateTensorKind::IndexedRows};
    updateInputs["gradient"] = SparseRowUpdateTensorBinding{gradient.values, SparseRowUpdateTensorKind::DenseLogicalRows};
    std::unordered_map<std::string, Tensor> indexedUpdateOutputs;
    indexedUpdateOutputs["weights"] = weights;

    auto prepared = prepareEmbeddingSparseGradientWithSparseRowUpdate(gpuIndices,
                                                                      gpuUpstream,
                                                                      gradient,
                                                                      updateOutputs.physicalOutputs(),
                                                                      updateInputs,
                                                                      indexedUpdateOutputs,
                                                                      std::nullopt);
    ASSERT_TRUE(preparedEmbeddingSparseGradientHasSparseRowUpdate(*prepared));

    CapturedEmbeddingSparseGradient captured(deviceNum);
    CudaGraphCaptureBuilder builder(stream);
    capturePreparedEmbeddingSparseGradientWithSparseRowUpdate(builder,
                                                             *prepared,
                                                             gpuIndices,
                                                             gpuUpstream,
                                                             gradient,
                                                             {{"step", step}},
                                                             captured);
    CudaGraphExecutable executable = builder.endCaptureAndInstantiate(stream);
    captured.uploadTargetNodes(stream);

    executable.launch(stream);
    stream.synchronize();

    std::vector<float> expectedWeights = initialWeights;
    for (uint64_t row = 0; row < vocabularySize; ++row) {
        expectedWeights[row] -= step;
    }
    expectedWeights[3] -= 2.0f * step;
    expectedWeights[11] -= step;

    std::vector<float> weightsActual = copyGpuFloatTensorToValues(weights, stream);
    ASSERT_EQ(weightsActual.size(), expectedWeights.size());
    for (uint64_t row = 0; row < vocabularySize; row += 9973ULL) {
        EXPECT_FLOAT_EQ(weightsActual[row], expectedWeights[row]) << "sampled fused weight mismatch at row " << row;
    }
    EXPECT_FLOAT_EQ(weightsActual[3], expectedWeights[3]);
    EXPECT_FLOAT_EQ(weightsActual[11], expectedWeights[11]);
    EXPECT_FLOAT_EQ(weightsActual.back(), expectedWeights.back());

    const std::vector<uint64_t> numRows = copyGpuRowTensorToUint64Values(gradient.numRows, stream);
    ASSERT_EQ(numRows[0], vocabularySize);
    expectAllClose(copyGpuFloatTensorToValues(gradient.values, stream),
                   sentinelValues,
                   1e-5f,
                   1e-5f,
                   "the captured fused update should not materialize gradient values");
}


TEST(EmbeddingSparseBackwardTest, PreparedSparseGradientProducerReadsCurrentIndicesAcrossRelaunches) {
    Stream stream(gpuPlacement);

    constexpr uint64_t vocabularySize = 5;
    constexpr uint64_t embeddingDim = 1;
    const std::vector<uint32_t> firstIndices{1, 1, 0, 2, 4};
    const std::vector<float> firstUpstream{2.0f, 3.0f, 100.0f, 5.0f, 7.0f};

    Tensor cpuIndices = makeCpuUint32Tensor({firstIndices.size()}, firstIndices);
    Tensor cpuUpstream = makeCpuFloatTensor(DataType::FP32, {firstIndices.size(), embeddingDim}, firstUpstream);
    Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);
    Tensor gpuUpstream = copyCpuToGpu(cpuUpstream, stream);

    SparseRowGradient gradient = SparseRowGradient::allocate(gpuPlacement,
                                                             /*capacity=*/std::min<uint64_t>(firstIndices.size(), vocabularySize),
                                                             vocabularySize,
                                                             embeddingDim,
                                                             DataType::FP32,
                                                             SparseRowGradient::chooseRowDataType(vocabularySize));
    auto prepared = prepareEmbeddingSparseGradient(gpuIndices, gpuUpstream, gradient, /*paddingIndex=*/0);

    launchPreparedEmbeddingSparseGradient(*prepared, gpuIndices, gpuUpstream, gradient, stream);
    stream.synchronize();

    std::vector<uint64_t> numRows = copyGpuRowTensorToUint64Values(gradient.numRows, stream);
    ASSERT_EQ(numRows[0], 3u);
    std::vector<uint64_t> rows = copyGpuRowTensorToUint64Values(gradient.rows, stream);
    rows.resize(numRows[0]);
    EXPECT_EQ(rows, (std::vector<uint64_t>{1, 2, 4}));
    std::vector<float> values = copyGpuFloatTensorToValues(gradient.values, stream);
    values.resize(numRows[0] * embeddingDim);
    expectAllClose(values, std::vector<float>{5.0f, 5.0f, 7.0f}, 1e-5f, 1e-5f, "first prepared sparse gradient values");

    const std::vector<uint32_t> secondIndices{3, 0, 3, 3, 1};
    const std::vector<float> secondUpstream{11.0f, 100.0f, -2.0f, 4.0f, 9.0f};
    Tensor secondCpuIndices = makeCpuUint32Tensor({secondIndices.size()}, secondIndices);
    Tensor secondCpuUpstream = makeCpuFloatTensor(DataType::FP32, {secondIndices.size(), embeddingDim}, secondUpstream);
    copyCpuToExistingGpu(gpuIndices, secondCpuIndices, stream);
    copyCpuToExistingGpu(gpuUpstream, secondCpuUpstream, stream);

    launchPreparedEmbeddingSparseGradient(*prepared, gpuIndices, gpuUpstream, gradient, stream);
    stream.synchronize();

    numRows = copyGpuRowTensorToUint64Values(gradient.numRows, stream);
    ASSERT_EQ(numRows[0], 2u);
    rows = copyGpuRowTensorToUint64Values(gradient.rows, stream);
    rows.resize(numRows[0]);
    EXPECT_EQ(rows, (std::vector<uint64_t>{1, 3}));
    values = copyGpuFloatTensorToValues(gradient.values, stream);
    values.resize(numRows[0] * embeddingDim);
    expectAllClose(values, std::vector<float>{9.0f, 13.0f}, 1e-5f, 1e-5f, "second prepared sparse gradient values");
}

TEST(EmbeddingSparseBackwardTest, SparseGradientProducerUsesUint32RowStorageForVocabulariesThatDoNotFitUint16) {
    Stream stream(gpuPlacement);

    constexpr uint64_t vocabularySize = static_cast<uint64_t>(std::numeric_limits<uint16_t>::max()) + 1ULL;
    constexpr uint64_t embeddingDim = 1;
    const std::vector<uint32_t> indices{static_cast<uint32_t>(std::numeric_limits<uint16_t>::max()), 1, 1, 7};
    const std::vector<float> upstream{2.0f, 3.0f, 5.0f, -11.0f};

    Tensor cpuIndices = makeCpuUint32Tensor({indices.size()}, indices);
    Tensor cpuUpstream = makeCpuFloatTensor(DataType::FP32, {indices.size(), embeddingDim}, upstream);
    Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);
    Tensor gpuUpstream = copyCpuToGpu(cpuUpstream, stream);

    SparseRowGradient gradient = SparseRowGradient::allocate(gpuPlacement,
                                                             /*capacity=*/std::min<uint64_t>(indices.size(), vocabularySize),
                                                             vocabularySize,
                                                             embeddingDim,
                                                             DataType::FP32,
                                                             SparseRowGradient::chooseRowDataType(vocabularySize));
    ASSERT_EQ(gradient.rows.getDataType(), DataType::UINT32);
    auto prepared = prepareEmbeddingSparseGradient(gpuIndices, gpuUpstream, gradient, std::nullopt);
    launchPreparedEmbeddingSparseGradient(*prepared, gpuIndices, gpuUpstream, gradient, stream);
    stream.synchronize();

    const std::vector<uint64_t> numRows = copyGpuRowTensorToUint64Values(gradient.numRows, stream);
    ASSERT_EQ(numRows[0], 3u);

    std::vector<uint64_t> rows = copyGpuRowTensorToUint64Values(gradient.rows, stream);
    rows.resize(numRows[0]);
    EXPECT_EQ(rows, (std::vector<uint64_t>{1, 7, static_cast<uint64_t>(std::numeric_limits<uint16_t>::max())}));

    std::vector<float> values = copyGpuFloatTensorToValues(gradient.values, stream);
    values.resize(numRows[0] * embeddingDim);
    expectAllClose(values, std::vector<float>{8.0f, -11.0f, 2.0f}, 1e-5f, 1e-5f, "uint32 sparse gradient values");
}

TEST(EmbeddingSparseBackwardTest, SparseGradientSortCoversRowKeysUpToTheSentinel) {
    // The sort covers bit_width(vocabularySize) bits: the row keys are at most vocabularySize, the sentinel of invalid
    // tokens. With vocabularySize a power of two the sentinel is the one key that needs the top bit, so a sort a bit
    // short would order the invalid tokens among row 0's and split its run. Row vocabularySize - 1 is the largest valid
    // key.
    Stream stream(gpuPlacement);
    struct Case {
        uint64_t vocabularySize;
        DataType rowDataType;
        uint32_t sortKeyBits;
    };
    for (const Case& c : {Case{1, DataType::UINT16, 1},
                          Case{1024, DataType::UINT16, 11},
                          Case{1024, DataType::UINT64, 11},
                          Case{65536, DataType::UINT32, 17}}) {
        SCOPED_TRACE("vocabulary " + std::to_string(c.vocabularySize));
        const uint32_t vocab = static_cast<uint32_t>(c.vocabularySize);
        const std::vector<uint32_t> indices{0, vocab, 0, vocab - 1, vocab + 7, vocab - 1, 0};
        const std::vector<float> upstream{1.0f, 2.0f, 4.0f, 8.0f, 16.0f, 32.0f, 64.0f};

        Tensor cpuIndices = makeCpuUint32Tensor({indices.size()}, indices);
        Tensor cpuUpstream = makeCpuFloatTensor(DataType::FP32, {indices.size(), 1}, upstream);
        Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);
        Tensor gpuUpstream = copyCpuToGpu(cpuUpstream, stream);

        SparseRowGradient gradient = SparseRowGradient::allocate(gpuPlacement,
                                                                 /*capacity=*/std::min<uint64_t>(indices.size(), c.vocabularySize),
                                                                 c.vocabularySize,
                                                                 /*embeddingDim=*/1,
                                                                 DataType::FP32,
                                                                 c.rowDataType);
        auto prepared = prepareEmbeddingSparseGradient(gpuIndices, gpuUpstream, gradient, std::nullopt);
        EmbeddingSparseGradientProfileResult profile =
            profilePreparedEmbeddingSparseGradient(*prepared, gpuIndices, gpuUpstream, gradient, stream);
        stream.synchronize();
        EXPECT_EQ(profile.sortKeyBits, c.sortKeyBits);

        const std::vector<uint64_t> expectedRows = vocab == 1 ? std::vector<uint64_t>{0} : std::vector<uint64_t>{0, vocab - 1};
        const std::vector<float> expectedValues = vocab == 1 ? std::vector<float>{109.0f} : std::vector<float>{69.0f, 40.0f};
        const std::vector<uint64_t> numRows = copyGpuRowTensorToUint64Values(gradient.numRows, stream);
        ASSERT_EQ(numRows[0], expectedRows.size());
        std::vector<uint64_t> rows = copyGpuRowTensorToUint64Values(gradient.rows, stream);
        rows.resize(numRows[0]);
        EXPECT_EQ(rows, expectedRows);
        std::vector<float> values = copyGpuFloatTensorToValues(gradient.values, stream);
        values.resize(expectedValues.size());
        expectAllClose(values, expectedValues, 1e-5f, 1e-5f, "sparse gradient values at the top of the key range");
    }
}

TEST(EmbeddingSparseBackwardTest, SparseGradientProducerAccumulatesFp16AndBf16UpstreamIntoFp32Values) {
    Stream stream(gpuPlacement);

    constexpr uint64_t vocabularySize = 4;
    constexpr uint64_t embeddingDim = 2;
    const std::vector<uint64_t> indices{3, 1, 3, 1, 2};
    const std::vector<float> upstream{
        1.5f,
        -2.0f,
        3.0f,
        4.5f,
        -0.5f,
        1.0f,
        2.0f,
        -1.5f,
        7.0f,
        -8.0f,
    };

    for (DataType upstreamDType : {DataType::FP16, DataType::BF16}) {
        Tensor cpuIndices = makeCpuUint64Tensor({indices.size()}, indices);
        Tensor cpuUpstream = makeCpuFloatTensor(upstreamDType, {indices.size(), embeddingDim}, upstream);
        Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);
        Tensor gpuUpstream = copyCpuToGpu(cpuUpstream, stream);

        SparseRowGradient gradient = SparseRowGradient::allocate(gpuPlacement,
                                                                 /*capacity=*/std::min<uint64_t>(indices.size(), vocabularySize),
                                                                 vocabularySize,
                                                                 embeddingDim,
                                                                 DataType::FP32,
                                                                 SparseRowGradient::chooseRowDataType(vocabularySize));
        auto prepared = prepareEmbeddingSparseGradient(gpuIndices, gpuUpstream, gradient, std::nullopt);
        launchPreparedEmbeddingSparseGradient(*prepared, gpuIndices, gpuUpstream, gradient, stream);
        stream.synchronize();

        const std::vector<uint64_t> numRows = copyGpuRowTensorToUint64Values(gradient.numRows, stream);
        ASSERT_EQ(numRows[0], 3u);

        std::vector<uint64_t> rows = copyGpuRowTensorToUint64Values(gradient.rows, stream);
        rows.resize(numRows[0]);
        EXPECT_EQ(rows, (std::vector<uint64_t>{1, 2, 3}));

        std::vector<float> values = copyGpuFloatTensorToValues(gradient.values, stream);
        values.resize(numRows[0] * embeddingDim);
        expectAllClose(values,
                       std::vector<float>{
                           5.0f,
                           3.0f,
                           7.0f,
                           -8.0f,
                           1.0f,
                           -1.0f,
                       },
                       upstreamDType == DataType::FP16 ? 1e-5f : 2e-2f,
                       upstreamDType == DataType::FP16 ? 1e-5f : 2e-2f,
                       upstreamDType == DataType::FP16 ? "fp16 sparse gradient values" : "bf16 sparse gradient values");
    }
}

TEST(EmbeddingSparseBackwardTest, FusedSparseRowUpdateReducesAndAppliesPlainSgdWithoutMaterializingValues) {
    Stream stream(gpuPlacement);

    constexpr uint64_t vocabularySize = 4;
    constexpr uint64_t embeddingDim = 4096;
    constexpr float step = 0.25f;
    std::vector<uint32_t> indices;
    indices.reserve(36);
    for (uint32_t i = 0; i < 33; ++i) {
        indices.push_back(1);  // high-run bucket: count > 32.
    }
    indices.push_back(3);
    indices.push_back(0);  // padding row is skipped.
    indices.push_back(3);

    std::vector<float> upstream(indices.size() * embeddingDim);
    for (uint64_t token = 0; token < indices.size(); ++token) {
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            upstream[token * embeddingDim + d] = static_cast<float>(token * 100 + d + 1);
        }
    }

    std::vector<float> initialWeights(vocabularySize * embeddingDim);
    for (uint64_t row = 0; row < vocabularySize; ++row) {
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            initialWeights[row * embeddingDim + d] = static_cast<float>(1000 + row * 100 + d);
        }
    }

    Tensor cpuIndices = makeCpuUint32Tensor({indices.size()}, indices);
    Tensor cpuUpstream = makeCpuFloatTensor(DataType::FP32, {indices.size(), embeddingDim}, upstream);
    Tensor cpuWeights = makeCpuFloatTensor(DataType::FP32, {vocabularySize, embeddingDim}, initialWeights);
    Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);
    Tensor gpuUpstream = copyCpuToGpu(cpuUpstream, stream);
    Tensor weights = copyCpuToGpu(cpuWeights, stream);

    SparseRowGradient gradient = SparseRowGradient::allocate(gpuPlacement,
                                                             /*capacity=*/std::min<uint64_t>(indices.size(), vocabularySize),
                                                             vocabularySize,
                                                             embeddingDim,
                                                             DataType::FP32,
                                                             SparseRowGradient::chooseRowDataType(vocabularySize));
    std::vector<float> sentinelValues(gradient.capacity * embeddingDim, -777.0f);
    Tensor cpuSentinelValues = makeCpuFloatTensor(DataType::FP32, {gradient.capacity, embeddingDim}, sentinelValues);
    copyCpuToExistingGpu(gradient.values, cpuSentinelValues, stream);

    auto w = Expression::input("weights_in", DataType::FP32, DataType::FP32);
    auto g = Expression::input("gradient", DataType::FP32, DataType::FP32);
    auto stepScalar = Expression::runtimeScalar("step", DataType::FP32, DataType::FP32);
    auto updateOutputs = Expression::outputs({{"weights", (w - stepScalar * g).withOutputDType(DataType::FP32)}});

    std::unordered_map<std::string, SparseRowUpdateTensorBinding> updateInputs;
    updateInputs["weights_in"] = SparseRowUpdateTensorBinding{weights, SparseRowUpdateTensorKind::IndexedRows};
    updateInputs["gradient"] = SparseRowUpdateTensorBinding{gradient.values, SparseRowUpdateTensorKind::DenseLogicalRows};
    std::unordered_map<std::string, Tensor> indexedUpdateOutputs;
    indexedUpdateOutputs["weights"] = weights;

    auto prepared = prepareEmbeddingSparseGradientWithSparseRowUpdate(gpuIndices,
                                                                      gpuUpstream,
                                                                      gradient,
                                                                      updateOutputs.physicalOutputs(),
                                                                      updateInputs,
                                                                      indexedUpdateOutputs,
                                                                      /*paddingIndex=*/0);
    ASSERT_TRUE(preparedEmbeddingSparseGradientHasSparseRowUpdate(*prepared));

    launchPreparedEmbeddingSparseGradientWithSparseRowUpdate(*prepared, gpuIndices, gpuUpstream, gradient, {{"step", step}}, stream);
    stream.synchronize();

    std::vector<float> expectedWeights = initialWeights;
    auto applyToken = [&](uint64_t token) {
        const uint64_t row = indices[token];
        if (row == 0 || row >= vocabularySize) {
            return;
        }
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            expectedWeights[row * embeddingDim + d] -= step * upstream[token * embeddingDim + d];
        }
    };
    for (uint64_t token = 0; token < indices.size(); ++token) {
        applyToken(token);
    }

    expectAllClose(copyGpuFloatTensorToValues(weights, stream), expectedWeights, 2e-5f, 2e-5f, "fused sparse SGD weights");

    const std::vector<uint64_t> numRows = copyGpuRowTensorToUint64Values(gradient.numRows, stream);
    ASSERT_EQ(numRows[0], 2u);
    std::vector<uint64_t> rows = copyGpuRowTensorToUint64Values(gradient.rows, stream);
    rows.resize(numRows[0]);
    EXPECT_EQ(rows, (std::vector<uint64_t>{1, 3}));

    expectAllClose(copyGpuFloatTensorToValues(gradient.values, stream),
                   sentinelValues,
                   1e-5f,
                   1e-5f,
                   "fused sparse SGD should not materialize gradient values");
}

TEST(EmbeddingSparseBackwardTest, SparseOptimizerFusionCapabilityExtendsToLargeJitDimensions) {
    EXPECT_FALSE(supportsEmbeddingSparseGradientFusedSparseRowUpdate(0));
    EXPECT_TRUE(supportsEmbeddingSparseGradientFusedSparseRowUpdate(4096));
    EXPECT_TRUE(supportsEmbeddingSparseGradientFusedSparseRowUpdate(4097));
    EXPECT_TRUE(supportsEmbeddingSparseGradientFusedSparseRowUpdate(16385));
    EXPECT_TRUE(supportsEmbeddingSparseGradientFusedSparseRowUpdate(32768));
    EXPECT_TRUE(supportsEmbeddingSparseGradientFusedSparseRowUpdate(65536));      // 256 KiB FP32 row.
    EXPECT_TRUE(supportsEmbeddingSparseGradientFusedSparseRowUpdate(262144));     // 1 MiB FP32 row.
    EXPECT_TRUE(supportsEmbeddingSparseGradientFusedSparseRowUpdate(1048576));    // 4 MiB FP32 row.
    EXPECT_FALSE(supportsEmbeddingSparseGradientFusedSparseRowUpdate(1048577));
}

TEST(EmbeddingSparseBackwardTest, FusedSparseRowUpdateSupportsOddLargeVectorizedJitEmbeddingDimension) {
    Stream stream(gpuPlacement);

    constexpr uint64_t vocabularySize = 4;
    constexpr uint64_t embeddingDim = 16385;
    constexpr float step = 0.5f;
    const std::vector<uint32_t> indices{1, 2, 1, 0, 3};  // row 0 is padding and must be skipped.

    std::vector<float> upstream(indices.size() * embeddingDim);
    for (uint64_t token = 0; token < indices.size(); ++token) {
        const float tokenBase = static_cast<float>(1 + token * 1000);
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            upstream[token * embeddingDim + d] = tokenBase + static_cast<float>(d % 103) * 0.01f;
        }
    }

    std::vector<float> initialWeights(vocabularySize * embeddingDim);
    for (uint64_t row = 0; row < vocabularySize; ++row) {
        const float rowBase = static_cast<float>(10000 + row * 1000);
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            initialWeights[row * embeddingDim + d] = rowBase + static_cast<float>(d % 127) * 0.01f;
        }
    }

    Tensor cpuIndices = makeCpuUint32Tensor({indices.size()}, indices);
    Tensor cpuUpstream = makeCpuFloatTensor(DataType::FP32, {indices.size(), embeddingDim}, upstream);
    Tensor cpuWeights = makeCpuFloatTensor(DataType::FP32, {vocabularySize, embeddingDim}, initialWeights);
    Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);
    Tensor gpuUpstream = copyCpuToGpu(cpuUpstream, stream);
    Tensor weights = copyCpuToGpu(cpuWeights, stream);

    SparseRowGradient gradient = SparseRowGradient::allocate(gpuPlacement,
                                                             /*capacity=*/std::min<uint64_t>(indices.size(), vocabularySize),
                                                             vocabularySize,
                                                             embeddingDim,
                                                             DataType::FP32,
                                                             SparseRowGradient::chooseRowDataType(vocabularySize));
    std::vector<float> sentinelValues(gradient.capacity * embeddingDim, -777.0f);
    Tensor cpuSentinelValues = makeCpuFloatTensor(DataType::FP32, {gradient.capacity, embeddingDim}, sentinelValues);
    copyCpuToExistingGpu(gradient.values, cpuSentinelValues, stream);

    auto w = Expression::input("weights_in", DataType::FP32, DataType::FP32);
    auto g = Expression::input("gradient", DataType::FP32, DataType::FP32);
    auto stepScalar = Expression::runtimeScalar("step", DataType::FP32, DataType::FP32);
    auto updateOutputs = Expression::outputs({{"weights", (w - stepScalar * g).withOutputDType(DataType::FP32)}});

    std::unordered_map<std::string, SparseRowUpdateTensorBinding> updateInputs;
    updateInputs["weights_in"] = SparseRowUpdateTensorBinding{weights, SparseRowUpdateTensorKind::IndexedRows};
    updateInputs["gradient"] = SparseRowUpdateTensorBinding{gradient.values, SparseRowUpdateTensorKind::DenseLogicalRows};
    std::unordered_map<std::string, Tensor> indexedUpdateOutputs;
    indexedUpdateOutputs["weights"] = weights;

    auto prepared = prepareEmbeddingSparseGradientWithSparseRowUpdate(gpuIndices,
                                                                      gpuUpstream,
                                                                      gradient,
                                                                      updateOutputs.physicalOutputs(),
                                                                      updateInputs,
                                                                      indexedUpdateOutputs,
                                                                      /*paddingIndex=*/0);
    ASSERT_TRUE(preparedEmbeddingSparseGradientHasSparseRowUpdate(*prepared));

    launchPreparedEmbeddingSparseGradientWithSparseRowUpdate(*prepared, gpuIndices, gpuUpstream, gradient, {{"step", step}}, stream);
    stream.synchronize();

    std::vector<float> expectedWeights = initialWeights;
    for (uint64_t token = 0; token < indices.size(); ++token) {
        const uint64_t row = indices[token];
        if (row == 0 || row >= vocabularySize) {
            continue;
        }
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            expectedWeights[row * embeddingDim + d] -= step * upstream[token * embeddingDim + d];
        }
    }
    expectAllClose(copyGpuFloatTensorToValues(weights, stream), expectedWeights, 1e-5f, 1e-5f, "odd large-D fused sparse SGD weights");

    const std::vector<uint64_t> numRows = copyGpuRowTensorToUint64Values(gradient.numRows, stream);
    ASSERT_EQ(numRows[0], 3u);
    std::vector<uint64_t> rows = copyGpuRowTensorToUint64Values(gradient.rows, stream);
    rows.resize(numRows[0]);
    EXPECT_EQ(rows, (std::vector<uint64_t>{1, 2, 3}));

    expectAllClose(copyGpuFloatTensorToValues(gradient.values, stream),
                   sentinelValues,
                   1e-5f,
                   1e-5f,
                   "odd large-D fused sparse SGD should not materialize gradient values");
}

TEST(EmbeddingSparseBackwardTest, FusedSparseRowUpdateWritesTwoByteWeightsExactlyAtEveryRowAlignment) {
    // 1624: FP16 and BF16 weight rows are read and written 8, 4 or 2 bytes at a time, chosen from the address. D = 16
    // keeps every row 8-byte aligned. D = 7 and D = 258 start rows at every 2-byte offset within an 8-byte word, so each
    // path runs, as does the masked tail. All the FP32 math is exact, so the weights must match the host's rounding of
    // the reference bit for bit.
    Stream stream(gpuPlacement);

    constexpr uint64_t vocabularySize = 9;
    constexpr float step = 0.25f;
    const std::vector<uint32_t> indices{1, 2, 3, 4, 2, 0, 5, 6, 7, 8, 1, 4};  // row 0 is padding and must be skipped.

    for (DataType weightDType : {DataType::FP16, DataType::BF16}) {
        for (uint64_t embeddingDim : {16ULL, 7ULL, 258ULL}) {
            SCOPED_TRACE(std::string(weightDType == DataType::FP16 ? "fp16" : "bf16") + " weights, D=" + std::to_string(embeddingDim));

            std::vector<float> upstream(indices.size() * embeddingDim);
            for (uint64_t token = 0; token < indices.size(); ++token) {
                for (uint64_t d = 0; d < embeddingDim; ++d) {
                    upstream[token * embeddingDim + d] = static_cast<float>(token % 5 + 1) * static_cast<float>(d % 7 + 1);
                }
            }
            std::vector<float> initialWeights(vocabularySize * embeddingDim);
            for (uint64_t row = 0; row < vocabularySize; ++row) {
                for (uint64_t d = 0; d < embeddingDim; ++d) {
                    initialWeights[row * embeddingDim + d] = static_cast<float>(row * 16 + d % 13) * 0.5f;
                }
            }

            Tensor cpuIndices = makeCpuUint32Tensor({indices.size()}, indices);
            Tensor cpuUpstream = makeCpuFloatTensor(DataType::FP32, {indices.size(), embeddingDim}, upstream);
            Tensor cpuWeights = makeCpuFloatTensor(weightDType, {vocabularySize, embeddingDim}, initialWeights);
            Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);
            Tensor gpuUpstream = copyCpuToGpu(cpuUpstream, stream);
            Tensor weights = copyCpuToGpu(cpuWeights, stream);

            SparseRowGradient gradient = SparseRowGradient::allocate(gpuPlacement,
                                                                     /*capacity=*/std::min<uint64_t>(indices.size(), vocabularySize),
                                                                     vocabularySize,
                                                                     embeddingDim,
                                                                     DataType::FP32,
                                                                     SparseRowGradient::chooseRowDataType(vocabularySize));

            auto w = Expression::input("weights_in", DataType::FP32, DataType::FP32);
            auto g = Expression::input("gradient", DataType::FP32, DataType::FP32);
            auto stepScalar = Expression::runtimeScalar("step", DataType::FP32, DataType::FP32);
            auto updateOutputs = Expression::outputs({{"weights", (w - stepScalar * g).withOutputDType(weightDType)}});

            std::unordered_map<std::string, SparseRowUpdateTensorBinding> updateInputs;
            updateInputs["weights_in"] = SparseRowUpdateTensorBinding{weights, SparseRowUpdateTensorKind::IndexedRows};
            updateInputs["gradient"] = SparseRowUpdateTensorBinding{gradient.values, SparseRowUpdateTensorKind::DenseLogicalRows};
            std::unordered_map<std::string, Tensor> indexedUpdateOutputs;
            indexedUpdateOutputs["weights"] = weights;

            auto prepared = prepareEmbeddingSparseGradientWithSparseRowUpdate(gpuIndices,
                                                                              gpuUpstream,
                                                                              gradient,
                                                                              updateOutputs.physicalOutputs(),
                                                                              updateInputs,
                                                                              indexedUpdateOutputs,
                                                                              /*paddingIndex=*/0);
            ASSERT_TRUE(preparedEmbeddingSparseGradientHasSparseRowUpdate(*prepared));

            launchPreparedEmbeddingSparseGradientWithSparseRowUpdate(
                *prepared, gpuIndices, gpuUpstream, gradient, {{"step", step}}, stream);
            stream.synchronize();

            std::vector<float> sums(vocabularySize * embeddingDim, 0.0f);
            for (uint64_t token = 0; token < indices.size(); ++token) {
                const uint64_t row = indices[token];
                for (uint64_t d = 0; d < embeddingDim; ++d) {
                    sums[row * embeddingDim + d] += upstream[token * embeddingDim + d];
                }
            }
            std::vector<float> expected = readCpuFloatTensor(cpuWeights);
            for (uint64_t row = 1; row < vocabularySize; ++row) {
                for (uint64_t d = 0; d < embeddingDim; ++d) {
                    expected[row * embeddingDim + d] -= step * sums[row * embeddingDim + d];
                }
            }
            Tensor cpuExpected = makeCpuFloatTensor(weightDType, {vocabularySize, embeddingDim}, expected);
            expectAllClose(copyGpuFloatTensorToValues(weights, stream),
                           readCpuFloatTensor(cpuExpected),
                           0.0f,
                           0.0f,
                           "two-byte fused sparse SGD weights");
        }
    }
}

// 1684: SGD's sparse-row update of BF16 weights, through CustomOptimizer: the new weight is an FP32 value, so it is
// stored rounded stochastically with the weights' seed. The data of the test above, at every row alignment, with a
// step of 1/64 (1697: with the test above's 1/4, almost every new weight was a BF16 value, and none rounded away from
// the nearest): weights up to 70 less multiples of 1/64, up to 13 significant bits, exact in FP32, and most must round.
// The weights must equal the host's stochastic rounding of the exact value bit for bit, and some must differ from the
// value rounded to nearest (a host model of this data: 42, 23 and 601 of them at D = 16, 7 and 258).
TEST(EmbeddingSparseBackwardTest, FusedSparseRowSgdUpdateRoundsBf16WeightsStochastically) {
    Stream stream(gpuPlacement);

    constexpr uint64_t vocabularySize = 9;
    constexpr uint32_t batchSize = 4;
    constexpr float learningRate = 0.0625f;  // step = 1 / 64, exact
    const std::vector<uint32_t> indices{1, 2, 3, 4, 2, 0, 5, 6, 7, 8, 1, 4};  // row 0 is padding and must be skipped.

    uint64_t id = 2240;
    for (uint64_t embeddingDim : {16ULL, 7ULL, 258ULL}) {
        SCOPED_TRACE("D=" + std::to_string(embeddingDim));

        std::vector<float> upstream(indices.size() * embeddingDim);
        for (uint64_t token = 0; token < indices.size(); ++token) {
            for (uint64_t d = 0; d < embeddingDim; ++d) {
                upstream[token * embeddingDim + d] = static_cast<float>(token % 5 + 1) * static_cast<float>(d % 7 + 1);
            }
        }
        std::vector<float> initialWeights(vocabularySize * embeddingDim);
        for (uint64_t row = 0; row < vocabularySize; ++row) {
            for (uint64_t d = 0; d < embeddingDim; ++d) {
                initialWeights[row * embeddingDim + d] = static_cast<float>(row * 16 + d % 13) * 0.5f;
            }
        }

        Tensor cpuIndices = makeCpuUint32Tensor({indices.size()}, indices);
        Tensor cpuUpstream = makeCpuFloatTensor(DataType::FP32, {indices.size(), embeddingDim}, upstream);
        Tensor cpuWeights = makeCpuFloatTensor(DataType::BF16, {vocabularySize, embeddingDim}, initialWeights);
        Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);
        Tensor gpuUpstream = copyCpuToGpu(cpuUpstream, stream);
        Tensor weights = copyCpuToGpu(cpuWeights, stream);

        Sgd sgd(id++, learningRate, /*decay=*/0.0f, /*momentum=*/0.0f, /*useNesterovMomentum=*/false);
        SparseRowGradient gradient =
            sgd.compileSparseRows(weights, /*maxSparseRows=*/std::min<uint64_t>(indices.size(), vocabularySize), stream);
        SparseRowOptimizerExpression updateExpression = sgd.toSparseRowUpdateExpression(weights, gradient);
        auto prepared = prepareEmbeddingSparseGradientWithSparseRowUpdate(gpuIndices,
                                                                          gpuUpstream,
                                                                          gradient,
                                                                          updateExpression.outputs,
                                                                          updateExpression.inputs,
                                                                          updateExpression.indexedOutputs,
                                                                          /*paddingIndex=*/0);
        ASSERT_TRUE(preparedEmbeddingSparseGradientHasSparseRowUpdate(*prepared));

        ASSERT_EQ(sgd.getStateRoundStep(), 0U);
        const std::unordered_map<std::string, float> runtimeScalars = sgd.sparseRowUpdateRuntimeScalars(batchSize);
        ASSERT_TRUE(runtimeScalars.contains(CustomOptimizer::kWeightsRoundSeedName));
        const float seed = CustomOptimizer::weightsStochasticRoundSeed(0);
        EXPECT_EQ(runtimeScalars.at(CustomOptimizer::kWeightsRoundSeedName), seed);
        EXPECT_FALSE(runtimeScalars.contains(CustomOptimizer::kStateRoundSeedName));  // SGD without momentum: no state
        EXPECT_EQ(sgd.getStateRoundStep(), 1U);
        launchPreparedEmbeddingSparseGradientWithSparseRowUpdate(*prepared, gpuIndices, gpuUpstream, gradient, runtimeScalars, stream);
        stream.synchronize();

        std::vector<float> sums(vocabularySize * embeddingDim, 0.0f);
        for (uint64_t token = 0; token < indices.size(); ++token) {
            const uint64_t row = indices[token];
            for (uint64_t d = 0; d < embeddingDim; ++d) {
                sums[row * embeddingDim + d] += upstream[token * embeddingDim + d];
            }
        }
        const float step = learningRate / (static_cast<float>(batchSize) * Loss::getLossScalingFactor());
        std::vector<float> expected = readCpuFloatTensor(cpuWeights);
        uint64_t awayFromNearest = 0;
        for (uint64_t row = 1; row < vocabularySize; ++row) {
            for (uint64_t d = 0; d < embeddingDim; ++d) {
                const uint64_t i = row * embeddingDim + d;
                const float exact = expected[i] - step * sums[i];
                expected[i] = stochasticRoundBf16(exact, seed);
                awayFromNearest += expected[i] != __bfloat162float(__float2bfloat16(exact)) ? 1U : 0U;
            }
        }
        EXPECT_GT(awayFromNearest, 0U) << "the data must tell stochastic rounding from rounding to nearest";
        expectAllClose(copyGpuFloatTensorToValues(weights, stream), expected, 0.0f, 0.0f, "stochastically rounded BF16 weights");
    }
}

TEST(EmbeddingSparseBackwardTest, FusedSparseRowUpdateSupportsVeryLargeVectorizedJitEmbeddingDimension) {
    Stream stream(gpuPlacement);

    constexpr uint64_t vocabularySize = 3;
    constexpr uint64_t embeddingDim = 262144;
    constexpr float step = 0.5f;
    const std::vector<uint32_t> indices{1, 2, 1, 0};  // row 0 is padding and must be skipped.

    std::vector<float> upstream(indices.size() * embeddingDim);
    for (uint64_t token = 0; token < indices.size(); ++token) {
        const float tokenBase = static_cast<float>(1 + token * 1000);
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            upstream[token * embeddingDim + d] = tokenBase + static_cast<float>(d);
        }
    }

    std::vector<float> initialWeights(vocabularySize * embeddingDim);
    for (uint64_t row = 0; row < vocabularySize; ++row) {
        const float rowBase = static_cast<float>(10000 + row * 1000);
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            initialWeights[row * embeddingDim + d] = rowBase + static_cast<float>(d);
        }
    }

    Tensor cpuIndices = makeCpuUint32Tensor({indices.size()}, indices);
    Tensor cpuUpstream = makeCpuFloatTensor(DataType::FP32, {indices.size(), embeddingDim}, upstream);
    Tensor cpuWeights = makeCpuFloatTensor(DataType::FP32, {vocabularySize, embeddingDim}, initialWeights);
    Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);
    Tensor gpuUpstream = copyCpuToGpu(cpuUpstream, stream);
    Tensor weights = copyCpuToGpu(cpuWeights, stream);

    SparseRowGradient gradient = SparseRowGradient::allocate(gpuPlacement,
                                                             /*capacity=*/std::min<uint64_t>(indices.size(), vocabularySize),
                                                             vocabularySize,
                                                             embeddingDim,
                                                             DataType::FP32,
                                                             SparseRowGradient::chooseRowDataType(vocabularySize));
    std::vector<float> sentinelValues(gradient.capacity * embeddingDim, -777.0f);
    Tensor cpuSentinelValues = makeCpuFloatTensor(DataType::FP32, {gradient.capacity, embeddingDim}, sentinelValues);
    copyCpuToExistingGpu(gradient.values, cpuSentinelValues, stream);

    auto w = Expression::input("weights_in", DataType::FP32, DataType::FP32);
    auto g = Expression::input("gradient", DataType::FP32, DataType::FP32);
    auto stepScalar = Expression::runtimeScalar("step", DataType::FP32, DataType::FP32);
    auto updateOutputs = Expression::outputs({{"weights", (w - stepScalar * g).withOutputDType(DataType::FP32)}});

    std::unordered_map<std::string, SparseRowUpdateTensorBinding> updateInputs;
    updateInputs["weights_in"] = SparseRowUpdateTensorBinding{weights, SparseRowUpdateTensorKind::IndexedRows};
    updateInputs["gradient"] = SparseRowUpdateTensorBinding{gradient.values, SparseRowUpdateTensorKind::DenseLogicalRows};
    std::unordered_map<std::string, Tensor> indexedUpdateOutputs;
    indexedUpdateOutputs["weights"] = weights;

    auto prepared = prepareEmbeddingSparseGradientWithSparseRowUpdate(gpuIndices,
                                                                      gpuUpstream,
                                                                      gradient,
                                                                      updateOutputs.physicalOutputs(),
                                                                      updateInputs,
                                                                      indexedUpdateOutputs,
                                                                      /*paddingIndex=*/0);
    ASSERT_TRUE(preparedEmbeddingSparseGradientHasSparseRowUpdate(*prepared));

    launchPreparedEmbeddingSparseGradientWithSparseRowUpdate(*prepared, gpuIndices, gpuUpstream, gradient, {{"step", step}}, stream);
    stream.synchronize();

    std::vector<float> expectedWeights = initialWeights;
    for (uint64_t token = 0; token < indices.size(); ++token) {
        const uint64_t row = indices[token];
        if (row == 0 || row >= vocabularySize) {
            continue;
        }
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            expectedWeights[row * embeddingDim + d] -= step * upstream[token * embeddingDim + d];
        }
    }
    expectAllClose(copyGpuFloatTensorToValues(weights, stream), expectedWeights, 1e-5f, 1e-5f, "large-D fused sparse SGD weights");

    const std::vector<uint64_t> numRows = copyGpuRowTensorToUint64Values(gradient.numRows, stream);
    ASSERT_EQ(numRows[0], 2u);
    std::vector<uint64_t> rows = copyGpuRowTensorToUint64Values(gradient.rows, stream);
    rows.resize(numRows[0]);
    EXPECT_EQ(rows, (std::vector<uint64_t>{1, 2}));

    expectAllClose(copyGpuFloatTensorToValues(gradient.values, stream),
                   sentinelValues,
                   1e-5f,
                   1e-5f,
                   "large-D fused sparse SGD should not materialize gradient values");
}

TEST(EmbeddingSparseBackwardTest, FusedSparseRowUpdateHandlesUltraHighRunsWithoutMaterializingValues) {
    Stream stream(gpuPlacement);

    constexpr uint64_t vocabularySize = 5;
    constexpr uint64_t embeddingDim = 16;
    constexpr float step = 0.125f;
    std::vector<uint32_t> indices;
    indices.reserve(4097 + 33 + 3);
    for (uint32_t i = 0; i < 4097; ++i) {
        indices.push_back(4);  // ultra-high bucket, split into multiple partial chunks plus a tail.
    }
    for (uint32_t i = 0; i < 33; ++i) {
        indices.push_back(1);  // high-run bucket.
    }
    indices.push_back(3);
    indices.push_back(0);  // padding row is skipped.
    indices.push_back(3);

    std::vector<float> upstream(indices.size() * embeddingDim, 1.0f);
    std::vector<float> initialWeights(vocabularySize * embeddingDim);
    for (uint64_t row = 0; row < vocabularySize; ++row) {
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            initialWeights[row * embeddingDim + d] = static_cast<float>(1000 + row * 100 + d);
        }
    }

    Tensor cpuIndices = makeCpuUint32Tensor({indices.size()}, indices);
    Tensor cpuUpstream = makeCpuFloatTensor(DataType::FP32, {indices.size(), embeddingDim}, upstream);
    Tensor cpuWeights = makeCpuFloatTensor(DataType::FP32, {vocabularySize, embeddingDim}, initialWeights);
    Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);
    Tensor gpuUpstream = copyCpuToGpu(cpuUpstream, stream);
    Tensor weights = copyCpuToGpu(cpuWeights, stream);

    SparseRowGradient gradient = SparseRowGradient::allocate(gpuPlacement,
                                                             /*capacity=*/std::min<uint64_t>(indices.size(), vocabularySize),
                                                             vocabularySize,
                                                             embeddingDim,
                                                             DataType::FP32,
                                                             SparseRowGradient::chooseRowDataType(vocabularySize));
    std::vector<float> sentinelValues(gradient.capacity * embeddingDim, -777.0f);
    Tensor cpuSentinelValues = makeCpuFloatTensor(DataType::FP32, {gradient.capacity, embeddingDim}, sentinelValues);
    copyCpuToExistingGpu(gradient.values, cpuSentinelValues, stream);

    auto w = Expression::input("weights_in", DataType::FP32, DataType::FP32);
    auto g = Expression::input("gradient", DataType::FP32, DataType::FP32);
    auto stepScalar = Expression::runtimeScalar("step", DataType::FP32, DataType::FP32);
    auto updateOutputs = Expression::outputs({{"weights", (w - stepScalar * g).withOutputDType(DataType::FP32)}});

    std::unordered_map<std::string, SparseRowUpdateTensorBinding> updateInputs;
    updateInputs["weights_in"] = SparseRowUpdateTensorBinding{weights, SparseRowUpdateTensorKind::IndexedRows};
    updateInputs["gradient"] = SparseRowUpdateTensorBinding{gradient.values, SparseRowUpdateTensorKind::DenseLogicalRows};
    std::unordered_map<std::string, Tensor> indexedUpdateOutputs;
    indexedUpdateOutputs["weights"] = weights;

    auto prepared = prepareEmbeddingSparseGradientWithSparseRowUpdate(gpuIndices,
                                                                      gpuUpstream,
                                                                      gradient,
                                                                      updateOutputs.physicalOutputs(),
                                                                      updateInputs,
                                                                      indexedUpdateOutputs,
                                                                      /*paddingIndex=*/0);
    ASSERT_TRUE(preparedEmbeddingSparseGradientHasSparseRowUpdate(*prepared));

    launchPreparedEmbeddingSparseGradientWithSparseRowUpdate(*prepared, gpuIndices, gpuUpstream, gradient, {{"step", step}}, stream);
    stream.synchronize();

    std::vector<float> expectedWeights = initialWeights;
    auto applyRun = [&](uint64_t row, float count) {
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            expectedWeights[row * embeddingDim + d] -= step * count;
        }
    };
    applyRun(1, 33.0f);
    applyRun(3, 2.0f);
    applyRun(4, 4097.0f);

    expectAllClose(copyGpuFloatTensorToValues(weights, stream), expectedWeights, 2e-5f, 2e-5f, "fused ultra-high sparse SGD weights");

    const std::vector<uint64_t> numRows = copyGpuRowTensorToUint64Values(gradient.numRows, stream);
    ASSERT_EQ(numRows[0], 3u);
    std::vector<uint64_t> rows = copyGpuRowTensorToUint64Values(gradient.rows, stream);
    rows.resize(numRows[0]);
    EXPECT_EQ(rows, (std::vector<uint64_t>{1, 3, 4}));

    expectAllClose(copyGpuFloatTensorToValues(gradient.values, stream),
                   sentinelValues,
                   1e-5f,
                   1e-5f,
                   "fused ultra-high sparse SGD should not materialize gradient values");
}

// Adam with m and v stored in BF16, through the fused reducer: one update from zero moments, where the kernel's FP32
// moments are the host's exactly (a product each; two tokens' sum is the same in either order), so the stored moments
// are the host's stochastic rounding of them with the first update's seed, and the weights are as with FP32 moments.
TEST(EmbeddingSparseBackwardTest, FusedSparseRowUpdateAppliesAdamWithBf16Moments) {
    Stream stream(gpuPlacement);

    constexpr uint64_t vocabularySize = 5;
    constexpr uint64_t embeddingDim = 16;
    constexpr uint32_t batchSize = 5;
    constexpr float alpha = 0.01f;
    constexpr float beta1 = 0.8f;
    constexpr float beta2 = 0.9f;
    constexpr float epsilon = 1e-5f;
    const std::vector<uint32_t> indices{2, 1, 2, 0, 3, 1};

    std::vector<float> upstream(indices.size() * embeddingDim);
    for (uint64_t token = 0; token < indices.size(); ++token) {
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            upstream[token * embeddingDim + d] = 0.0137f * static_cast<float>((token + 1) * (d + 2)) - 0.21f;
        }
    }
    std::vector<float> initialWeights(vocabularySize * embeddingDim);
    for (uint64_t i = 0; i < initialWeights.size(); ++i) initialWeights[i] = 1.0f + 0.013f * static_cast<float>(i);

    Tensor cpuIndices = makeCpuUint32Tensor({indices.size()}, indices);
    Tensor cpuUpstream = makeCpuFloatTensor(DataType::FP32, {indices.size(), embeddingDim}, upstream);
    Tensor cpuWeights = makeCpuFloatTensor(DataType::FP32, {vocabularySize, embeddingDim}, initialWeights);
    Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);
    Tensor gpuUpstream = copyCpuToGpu(cpuUpstream, stream);
    Tensor weights = copyCpuToGpu(cpuWeights, stream);

    Adam adam(/*id=*/2223, alpha, beta1, beta2, epsilon, /*amsgrad=*/false, DataType::BF16);
    SparseRowGradient gradient =
        adam.compileSparseRows(weights, /*maxSparseRows=*/std::min<uint64_t>(indices.size(), vocabularySize), stream);
    ASSERT_EQ(adam.getOptimizerParameterTensor("m").getDataType(), DataType::BF16);
    ASSERT_EQ(adam.getOptimizerParameterTensor("v").getDataType(), DataType::BF16);

    SparseRowOptimizerExpression updateExpression = adam.toSparseRowUpdateExpression(weights, gradient);
    auto prepared = prepareEmbeddingSparseGradientWithSparseRowUpdate(gpuIndices,
                                                                      gpuUpstream,
                                                                      gradient,
                                                                      updateExpression.outputs,
                                                                      updateExpression.inputs,
                                                                      updateExpression.indexedOutputs,
                                                                      /*paddingIndex=*/0);
    ASSERT_TRUE(preparedEmbeddingSparseGradientHasSparseRowUpdate(*prepared));

    const std::unordered_map<std::string, float> runtimeScalars = adam.sparseRowUpdateRuntimeScalars(batchSize);
    ASSERT_TRUE(runtimeScalars.contains("stateRoundSeed"));
    const float seed = stochasticRoundSeed(0);
    EXPECT_EQ(runtimeScalars.at("stateRoundSeed"), seed);
    launchPreparedEmbeddingSparseGradientWithSparseRowUpdate(*prepared, gpuIndices, gpuUpstream, gradient, runtimeScalars, stream);
    stream.synchronize();

    std::vector<float> denseGrad(vocabularySize * embeddingDim, 0.0f);
    std::vector<bool> touched(vocabularySize, false);
    for (uint64_t token = 0; token < indices.size(); ++token) {
        const uint64_t row = indices[token];
        if (row == 0) continue;  // the padding row
        touched[row] = true;
        for (uint64_t d = 0; d < embeddingDim; ++d) denseGrad[row * embeddingDim + d] += upstream[token * embeddingDim + d];
    }

    const float invBatchLossScale = 1.0f / (static_cast<float>(batchSize) * Loss::getLossScalingFactor());
    const float alphaT = static_cast<float>(static_cast<double>(alpha) * std::sqrt(1.0 - static_cast<double>(beta2)) /
                                            (1.0 - static_cast<double>(beta1)));
    std::vector<float> expectedWeights = initialWeights;
    std::vector<float> expectedM(vocabularySize * embeddingDim, 0.0f);
    std::vector<float> expectedV(vocabularySize * embeddingDim, 0.0f);
    for (uint64_t row = 0; row < vocabularySize; ++row) {
        if (!touched[row]) continue;
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            const uint64_t i = row * embeddingDim + d;
            const float g = denseGrad[i] * invBatchLossScale;
            const float m = (1.0f - beta1) * g;
            const float v = (1.0f - beta2) * g * g;
            expectedWeights[i] -= alphaT * m / (std::sqrt(v) + epsilon);
            expectedM[i] = stochasticRoundBf16(m, seed);
            expectedV[i] = stochasticRoundBf16(v, seed);
        }
    }

    expectAllClose(copyGpuFloatTensorToValues(weights, stream), expectedWeights, 2e-5f, 2e-5f, "fused Adam BF16-moment weights");
    // Within one BF16 step (2^-7 of the value) everywhere, and the untouched rows exactly zero.
    const std::vector<float> m = copyGpuFloatTensorToValues(adam.getOptimizerParameterTensor("m"), stream);
    const std::vector<float> v = copyGpuFloatTensorToValues(adam.getOptimizerParameterTensor("v"), stream);
    ASSERT_EQ(m.size(), expectedM.size());
    ASSERT_EQ(v.size(), expectedV.size());
    uint64_t exact = 0;
    for (uint64_t i = 0; i < m.size(); ++i) {
        EXPECT_LE(std::fabs(m[i] - expectedM[i]), std::fabs(expectedM[i]) * 0x1.02p-7f) << "m at " << i;
        EXPECT_LE(std::fabs(v[i] - expectedV[i]), std::fabs(expectedV[i]) * 0x1.02p-7f) << "v at " << i;
        exact += (m[i] == expectedM[i] ? 1U : 0U) + (v[i] == expectedV[i] ? 1U : 0U);
    }
    EXPECT_GE(exact, 2 * m.size() - 4) << "moments equal to the host's rounding";
}

TEST(EmbeddingSparseBackwardTest, FusedSparseRowUpdateReducesAndAppliesAdamWithoutMaterializingValues) {
    Stream stream(gpuPlacement);

    constexpr uint64_t vocabularySize = 4;
    constexpr uint64_t embeddingDim = 16;
    constexpr uint32_t batchSize = 5;
    constexpr float alpha = 0.01f;
    constexpr float beta1 = 0.8f;
    constexpr float beta2 = 0.9f;
    constexpr float epsilon = 1e-5f;
    const std::vector<uint32_t> indices{2, 1, 2, 0, 3, 1};

    std::vector<float> upstream(indices.size() * embeddingDim);
    for (uint64_t token = 0; token < indices.size(); ++token) {
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            upstream[token * embeddingDim + d] = 0.01f * static_cast<float>((token + 1) * (d + 2));
        }
    }

    std::vector<float> initialWeights(vocabularySize * embeddingDim);
    for (uint64_t row = 0; row < vocabularySize; ++row) {
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            initialWeights[row * embeddingDim + d] = static_cast<float>(1.0 + 0.1 * row + 0.01 * d);
        }
    }

    Tensor cpuIndices = makeCpuUint32Tensor({indices.size()}, indices);
    Tensor cpuUpstream = makeCpuFloatTensor(DataType::FP32, {indices.size(), embeddingDim}, upstream);
    Tensor cpuWeights = makeCpuFloatTensor(DataType::FP32, {vocabularySize, embeddingDim}, initialWeights);
    Tensor gpuIndices = copyCpuToGpu(cpuIndices, stream);
    Tensor gpuUpstream = copyCpuToGpu(cpuUpstream, stream);
    Tensor weights = copyCpuToGpu(cpuWeights, stream);

    Adam adam(/*id=*/2222, alpha, beta1, beta2, epsilon);
    SparseRowGradient gradient = adam.compileSparseRows(weights,
                                                        /*maxSparseRows=*/std::min<uint64_t>(indices.size(), vocabularySize),
                                                        stream);
    std::vector<float> sentinelValues(gradient.capacity * embeddingDim, -1234.0f);
    Tensor cpuSentinelValues = makeCpuFloatTensor(DataType::FP32, {gradient.capacity, embeddingDim}, sentinelValues);
    copyCpuToExistingGpu(gradient.values, cpuSentinelValues, stream);

    SparseRowOptimizerExpression updateExpression = adam.toSparseRowUpdateExpression(weights, gradient);
    auto prepared = prepareEmbeddingSparseGradientWithSparseRowUpdate(gpuIndices,
                                                                      gpuUpstream,
                                                                      gradient,
                                                                      updateExpression.outputs,
                                                                      updateExpression.inputs,
                                                                      updateExpression.indexedOutputs,
                                                                      /*paddingIndex=*/0);
    ASSERT_TRUE(preparedEmbeddingSparseGradientHasSparseRowUpdate(*prepared));

    launchPreparedEmbeddingSparseGradientWithSparseRowUpdate(
        *prepared, gpuIndices, gpuUpstream, gradient, adam.sparseRowUpdateRuntimeScalars(batchSize), stream);
    stream.synchronize();

    std::vector<float> denseGrad(vocabularySize * embeddingDim, 0.0f);
    std::vector<bool> touched(vocabularySize, false);
    for (uint64_t token = 0; token < indices.size(); ++token) {
        const uint64_t row = indices[token];
        if (row == 0 || row >= vocabularySize) {
            continue;
        }
        touched[row] = true;
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            denseGrad[row * embeddingDim + d] += upstream[token * embeddingDim + d];
        }
    }

    const float invBatchLossScale = 1.0f / (static_cast<float>(batchSize) * Loss::getLossScalingFactor());
    const float alphaT = static_cast<float>(static_cast<double>(alpha) * std::sqrt(1.0 - std::pow(static_cast<double>(beta2), 1.0)) /
                                            (1.0 - std::pow(static_cast<double>(beta1), 1.0)));
    std::vector<float> expectedWeights = initialWeights;
    std::vector<float> expectedM(vocabularySize * embeddingDim, 0.0f);
    std::vector<float> expectedV(vocabularySize * embeddingDim, 0.0f);
    for (uint64_t row = 0; row < vocabularySize; ++row) {
        if (!touched[row]) {
            continue;
        }
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            const uint64_t i = row * embeddingDim + d;
            const float g = denseGrad[i] * invBatchLossScale;
            expectedM[i] = (1.0f - beta1) * g;
            expectedV[i] = (1.0f - beta2) * g * g;
            expectedWeights[i] -= alphaT * expectedM[i] / (std::sqrt(expectedV[i]) + epsilon);
        }
    }

    expectAllClose(copyGpuFloatTensorToValues(weights, stream), expectedWeights, 2e-5f, 2e-5f, "fused sparse Adam weights");
    expectAllClose(
        copyGpuFloatTensorToValues(adam.getOptimizerParameterTensor("m"), stream), expectedM, 2e-6f, 2e-5f, "fused sparse Adam m");
    expectAllClose(
        copyGpuFloatTensorToValues(adam.getOptimizerParameterTensor("v"), stream), expectedV, 2e-6f, 2e-5f, "fused sparse Adam v");

    const std::vector<uint64_t> numRows = copyGpuRowTensorToUint64Values(gradient.numRows, stream);
    ASSERT_EQ(numRows[0], 3u);
    std::vector<uint64_t> rows = copyGpuRowTensorToUint64Values(gradient.rows, stream);
    rows.resize(numRows[0]);
    EXPECT_EQ(rows, (std::vector<uint64_t>{1, 2, 3}));

    expectAllClose(copyGpuFloatTensorToValues(gradient.values, stream),
                   sentinelValues,
                   1e-5f,
                   1e-5f,
                   "fused sparse Adam should not materialize gradient values");
    EXPECT_FLOAT_EQ(adam.getT(), 1.0f);
}

TEST(EmbeddingSparseBackwardTest, EmbeddingCompileRejectsSparseOptimizerWithoutFusedSparseRowUpdate) {
    EXPECT_THROW(
        {
            EmbeddingNetworkFixture f = makeEmbeddingNetworkWithOptimizer(/*vocabularySize=*/4,
                                                                          /*embeddingDim=*/8,
                                                                          /*indexDims=*/{2, 2},
                                                                          DataType::UINT32,
                                                                          DataType::FP32,
                                                                          std::nullopt,
                                                                          std::make_shared<SparseRowGradientOnlyOptimizer>(7001));
            (void)f;
        },
        std::invalid_argument);
}

TEST(EmbeddingSparseBackwardTest, EmbeddingCompileRejectsDimensionsBeyondFusedSparseRowUpdateLimit) {
    constexpr uint64_t unsupportedEmbeddingDim = 1048577ULL;
    ASSERT_FALSE(supportsEmbeddingSparseGradientFusedSparseRowUpdate(unsupportedEmbeddingDim));

    EXPECT_THROW(
        {
            EmbeddingNetworkFixture f = makeEmbeddingNetwork(/*vocabularySize=*/1,
                                                             unsupportedEmbeddingDim,
                                                             /*indexDims=*/{1},
                                                             DataType::UINT32,
                                                             DataType::FP32,
                                                             std::nullopt,
                                                             /*learningRate=*/0.1f,
                                                             /*decay=*/0.0f,
                                                             /*momentum=*/0.0f,
                                                             /*useNesterovMomentum=*/false);
            (void)f;
        },
        std::invalid_argument);
}

TEST(EmbeddingSparseBackwardTest, EndToEndAdamTwoPassesPatchRuntimeScalarsAndDoNotMaterializeValues) {
    constexpr uint64_t vocabularySize = 5;
    constexpr uint64_t embeddingDim = 7;
    constexpr uint32_t batchSize = 2;
    constexpr float alpha = 0.03f;
    constexpr float beta1 = 0.75f;
    constexpr float beta2 = 0.85f;
    constexpr float epsilon = 1e-4f;
    const std::optional<uint64_t> paddingIndex = 0;

    auto adam = std::make_shared<Adam>(8101, alpha, beta1, beta2, epsilon);
    EmbeddingNetworkFixture f = makeEmbeddingNetworkWithOptimizer(vocabularySize,
                                                                  embeddingDim,
                                                                  /*indexDims=*/{batchSize, 3},
                                                                  DataType::UINT32,
                                                                  DataType::FP32,
                                                                  paddingIndex,
                                                                  adam);

    std::vector<float> initialWeights(vocabularySize * embeddingDim);
    for (uint64_t row = 0; row < vocabularySize; ++row) {
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            initialWeights[row * embeddingDim + d] = static_cast<float>(0.5 + 0.2 * row + 0.01 * d);
        }
    }

    Stream stream = f.embedding->getStreams()[0];
    Tensor weights = f.weightsParameter->getStorage().value();
    Tensor cpuWeights = makeCpuFloatTensor(DataType::FP32, {vocabularySize, embeddingDim}, initialWeights);
    copyCpuToExistingGpu(weights, cpuWeights, stream);

    ASSERT_TRUE(adam->getSparseRowGradient().has_value());
    SparseRowGradient sparseGradient = adam->getSparseRowGradient().value();
    std::vector<float> sentinelValues(sparseGradient.capacity * embeddingDim, 123.0f);
    Tensor cpuSentinel = makeCpuFloatTensor(DataType::FP32, {sparseGradient.capacity, embeddingDim}, sentinelValues);
    Stream gradientStream = f.embedding->getGradientUpdateStream().value();
    copyCpuToExistingGpu(sparseGradient.values, cpuSentinel, gradientStream);

    struct Pass {
        std::vector<uint32_t> indices;
        std::vector<float> upstream;
    };
    std::vector<Pass> passes;
    for (const std::vector<uint32_t>& indices : {std::vector<uint32_t>{2, 0, 2, 4, 1, 2},
                                                std::vector<uint32_t>{3, 1, 3, 0, 4, 1}}) {
        Pass pass;
        pass.indices = indices;
        pass.upstream.resize(indices.size() * embeddingDim);
        const uint64_t passIndex = passes.size();
        for (uint64_t token = 0; token < indices.size(); ++token) {
            for (uint64_t d = 0; d < embeddingDim; ++d) {
                pass.upstream[token * embeddingDim + d] =
                    0.02f * static_cast<float>((passIndex + 2) * (token + 1)) - 0.005f * static_cast<float>(d + 1);
            }
        }
        passes.push_back(std::move(pass));
    }

    AdamReferenceState expected;
    expected.weights = initialWeights;
    expected.m.assign(initialWeights.size(), 0.0f);
    expected.v.assign(initialWeights.size(), 0.0f);

    for (const Pass& pass : passes) {
        Tensor cpuIndices = makeCpuUint32Tensor({batchSize, 3}, pass.indices);
        applyEmbeddingAdamReferencePass(expected,
                                        toUint64(pass.indices),
                                        pass.upstream,
                                        vocabularySize,
                                        embeddingDim,
                                        paddingIndex,
                                        batchSize,
                                        alpha,
                                        beta1,
                                        beta2,
                                        epsilon);
        runEmbeddingTrainingPass(f, cpuIndices, pass.upstream, batchSize);
    }

    expectAllClose(copyGpuFloatTensorToValues(weights, gradientStream), expected.weights, 2e-4f, 2e-4f, "fused sparse Adam weights");
    expectAllClose(copyGpuFloatTensorToValues(adam->getOptimizerParameterTensor("m"), gradientStream),
                   expected.m,
                   2e-5f,
                   2e-4f,
                   "fused sparse Adam m");
    expectAllClose(copyGpuFloatTensorToValues(adam->getOptimizerParameterTensor("v"), gradientStream),
                   expected.v,
                   2e-5f,
                   2e-4f,
                   "fused sparse Adam v");
    expectAllClose(copyGpuFloatTensorToValues(sparseGradient.values, gradientStream),
                   sentinelValues,
                   1e-5f,
                   1e-5f,
                   "end-to-end Adam must not materialize SparseRowGradient::values");
    EXPECT_FLOAT_EQ(adam->getT(), static_cast<float>(passes.size()));

    EXPECT_EQ(copyGpuRowTensorToUint64Values(sparseGradient.numRows, gradientStream)[0], 3u);
    std::vector<uint64_t> sparseRows = copyGpuRowTensorToUint64Values(sparseGradient.rows, gradientStream);
    sparseRows.resize(3);
    EXPECT_EQ(sparseRows, (std::vector<uint64_t>{1, 3, 4}));
}

TEST(EmbeddingSparseBackwardTest, EndToEndPlainSgdUpdatesDuplicateRowsAndSkipsPaddingRow) {
    constexpr uint64_t vocabularySize = 5;
    constexpr uint64_t embeddingDim = 3;
    constexpr uint32_t batchSize = 2;
    constexpr float learningRate = 0.2f;
    const std::optional<uint64_t> paddingIndex = 0;

    EmbeddingNetworkFixture f = makeEmbeddingNetwork(vocabularySize,
                                                     embeddingDim,
                                                     /*indexDims=*/{batchSize, 4},
                                                     DataType::UINT32,
                                                     DataType::FP32,
                                                     paddingIndex,
                                                     learningRate,
                                                     /*decay=*/0.0f,
                                                     /*momentum=*/0.0f,
                                                     /*useNesterovMomentum=*/false);

    const std::vector<float> initialWeights{
        1.0f,
        2.0f,
        3.0f,
        4.0f,
        5.0f,
        6.0f,
        7.0f,
        8.0f,
        9.0f,
        10.0f,
        11.0f,
        12.0f,
        13.0f,
        14.0f,
        15.0f,
    };
    ASSERT_TRUE(f.weightsParameter->getStorage().has_value());
    Stream stream = f.embedding->getStreams()[0];
    Tensor cpuWeights = makeCpuFloatTensor(DataType::FP32, {vocabularySize, embeddingDim}, initialWeights);
    Tensor weights = f.weightsParameter->getStorage().value();
    copyCpuToExistingGpu(weights, cpuWeights, stream);

    const std::vector<uint32_t> indices32{2, 0, 2, 4, 1, 2, 0, 1};
    Tensor cpuIndices = makeCpuUint32Tensor({batchSize, 4}, indices32);
    const std::vector<float> upstream{
        1.0f,  -2.0f, 3.0f,  100.0f, 100.0f, 100.0f, 4.0f,   5.0f,   -6.0f,  7.0f, -8.0f, 9.0f,
        -1.0f, 2.0f,  -3.0f, 10.0f,  -11.0f, 12.0f,  200.0f, 200.0f, 200.0f, 5.0f, -4.0f, 3.0f,
    };

    SgdReferenceState expected;
    expected.weights = initialWeights;
    applyEmbeddingSgdReferencePass(expected,
                                   toUint64(indices32),
                                   upstream,
                                   vocabularySize,
                                   embeddingDim,
                                   paddingIndex,
                                   batchSize,
                                   learningRate,
                                   /*momentum=*/0.0f,
                                   /*useNesterovMomentum=*/false);

    runEmbeddingTrainingPass(f, cpuIndices, upstream, batchSize);

    Stream gradientStream = f.embedding->getGradientUpdateStream().value();
    expectAllClose(copyGpuFloatTensorToValues(weights, gradientStream), expected.weights, 2e-5f, 2e-5f, "weights");
    EXPECT_FALSE(f.optimizer->getWeightsGradient().has_value()) << "Embedding sparse path must not allocate a dense weights gradient.";
    ASSERT_TRUE(f.optimizer->getSparseRowGradient().has_value());
    SparseRowGradient sparseGradient = f.optimizer->getSparseRowGradient().value();
    EXPECT_EQ(sparseGradient.rows.getDataType(), DataType::UINT16);
    EXPECT_EQ(copyGpuRowTensorToUint64Values(sparseGradient.numRows, gradientStream)[0], 3u);
    std::vector<uint64_t> sparseRows = copyGpuRowTensorToUint64Values(sparseGradient.rows, gradientStream);
    sparseRows.resize(3);
    EXPECT_EQ(sparseRows, (std::vector<uint64_t>{1, 2, 4}));
}

TEST(EmbeddingSparseBackwardTest, EndToEndPlainSgdFixedWidthFusesOptimizerUpdateWithoutMaterializingValues) {
    constexpr uint64_t vocabularySize = 5;
    constexpr uint64_t embeddingDim = 16;
    constexpr uint32_t batchSize = 2;
    constexpr float learningRate = 0.125f;
    const std::optional<uint64_t> paddingIndex = 0;

    EmbeddingNetworkFixture f = makeEmbeddingNetwork(vocabularySize,
                                                     embeddingDim,
                                                     /*indexDims=*/{batchSize, 3},
                                                     DataType::UINT32,
                                                     DataType::FP32,
                                                     paddingIndex,
                                                     learningRate,
                                                     /*decay=*/0.0f,
                                                     /*momentum=*/0.0f,
                                                     /*useNesterovMomentum=*/false);

    std::vector<float> initialWeights(vocabularySize * embeddingDim);
    for (uint64_t row = 0; row < vocabularySize; ++row) {
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            initialWeights[row * embeddingDim + d] = static_cast<float>(1.0 + 0.5 * row + 0.01 * d);
        }
    }

    Stream stream = f.embedding->getStreams()[0];
    Tensor weights = f.weightsParameter->getStorage().value();
    Tensor cpuWeights = makeCpuFloatTensor(DataType::FP32, {vocabularySize, embeddingDim}, initialWeights);
    copyCpuToExistingGpu(weights, cpuWeights, stream);

    ASSERT_TRUE(f.optimizer->getSparseRowGradient().has_value());
    SparseRowGradient sparseGradient = f.optimizer->getSparseRowGradient().value();
    std::vector<float> sentinelValues(sparseGradient.capacity * embeddingDim, -991.0f);
    Tensor cpuSentinel = makeCpuFloatTensor(DataType::FP32, {sparseGradient.capacity, embeddingDim}, sentinelValues);
    Stream gradientStream = f.embedding->getGradientUpdateStream().value();
    copyCpuToExistingGpu(sparseGradient.values, cpuSentinel, gradientStream);

    const std::vector<uint32_t> indices{2, 0, 2, 4, 1, 2};
    std::vector<float> upstream(indices.size() * embeddingDim);
    for (uint64_t token = 0; token < indices.size(); ++token) {
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            upstream[token * embeddingDim + d] = 0.25f * static_cast<float>((token + 1) * (d + 1));
        }
    }

    SgdReferenceState expected;
    expected.weights = initialWeights;
    applyEmbeddingSgdReferencePass(expected,
                                   toUint64(indices),
                                   upstream,
                                   vocabularySize,
                                   embeddingDim,
                                   paddingIndex,
                                   batchSize,
                                   learningRate,
                                   /*momentum=*/0.0f,
                                   /*useNesterovMomentum=*/false);

    Tensor cpuIndices = makeCpuUint32Tensor({batchSize, 3}, indices);
    runEmbeddingTrainingPass(f, cpuIndices, upstream, batchSize);

    expectAllClose(copyGpuFloatTensorToValues(weights, gradientStream), expected.weights, 3e-5f, 3e-5f, "fused fixed-width SGD weights");
    expectAllClose(copyGpuFloatTensorToValues(sparseGradient.values, gradientStream),
                   sentinelValues,
                   1e-5f,
                   1e-5f,
                   "fixed-width fused SGD path must not materialize SparseRowGradient::values");

    EXPECT_EQ(copyGpuRowTensorToUint64Values(sparseGradient.numRows, gradientStream)[0], 3u);
    std::vector<uint64_t> sparseRows = copyGpuRowTensorToUint64Values(sparseGradient.rows, gradientStream);
    sparseRows.resize(3);
    EXPECT_EQ(sparseRows, (std::vector<uint64_t>{1, 2, 4}));
}


TEST(EmbeddingSparseBackwardTest, EndToEndPlainSgdGenericWidthFusesOptimizerUpdateWithoutMaterializingValues) {
    constexpr uint64_t vocabularySize = 5;
    constexpr uint32_t batchSize = 2;
    constexpr float learningRate = 0.03125f;
    const std::optional<uint64_t> paddingIndex = 0;

    for (uint64_t embeddingDim : std::vector<uint64_t>{96ULL, 97ULL, 160ULL, 192ULL, 320ULL, 768ULL}) {
        SCOPED_TRACE(::testing::Message() << "embeddingDim=" << embeddingDim);

    EmbeddingNetworkFixture f = makeEmbeddingNetwork(vocabularySize,
                                                     embeddingDim,
                                                     /*indexDims=*/{batchSize, 3},
                                                     DataType::UINT32,
                                                     DataType::FP32,
                                                     paddingIndex,
                                                     learningRate,
                                                     /*decay=*/0.0f,
                                                     /*momentum=*/0.0f,
                                                     /*useNesterovMomentum=*/false);

    std::vector<float> initialWeights(vocabularySize * embeddingDim);
    for (uint64_t row = 0; row < vocabularySize; ++row) {
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            initialWeights[row * embeddingDim + d] = static_cast<float>(1.0 + 0.25 * row + 0.001 * d);
        }
    }

    Stream stream = f.embedding->getStreams()[0];
    Tensor weights = f.weightsParameter->getStorage().value();
    Tensor cpuWeights = makeCpuFloatTensor(DataType::FP32, {vocabularySize, embeddingDim}, initialWeights);
    copyCpuToExistingGpu(weights, cpuWeights, stream);

    ASSERT_TRUE(f.optimizer->getSparseRowGradient().has_value());
    SparseRowGradient sparseGradient = f.optimizer->getSparseRowGradient().value();
    std::vector<float> sentinelValues(sparseGradient.capacity * embeddingDim, -313.0f);
    Tensor cpuSentinel = makeCpuFloatTensor(DataType::FP32, {sparseGradient.capacity, embeddingDim}, sentinelValues);
    Stream gradientStream = f.embedding->getGradientUpdateStream().value();
    copyCpuToExistingGpu(sparseGradient.values, cpuSentinel, gradientStream);

    const std::vector<uint32_t> indices{2, 0, 2, 4, 1, 2};
    std::vector<float> upstream(indices.size() * embeddingDim);
    for (uint64_t token = 0; token < indices.size(); ++token) {
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            upstream[token * embeddingDim + d] = 0.05f * static_cast<float>((token + 1) * ((d % 17U) + 1U));
        }
    }

    SgdReferenceState expected;
    expected.weights = initialWeights;
    applyEmbeddingSgdReferencePass(expected,
                                   toUint64(indices),
                                   upstream,
                                   vocabularySize,
                                   embeddingDim,
                                   paddingIndex,
                                   batchSize,
                                   learningRate,
                                   /*momentum=*/0.0f,
                                   /*useNesterovMomentum=*/false);

    Tensor cpuIndices = makeCpuUint32Tensor({batchSize, 3}, indices);
    runEmbeddingTrainingPass(f, cpuIndices, upstream, batchSize);

    expectAllClose(copyGpuFloatTensorToValues(weights, gradientStream), expected.weights, 5e-5f, 5e-5f, "wide fixed-width fused SGD weights");
    expectAllClose(copyGpuFloatTensorToValues(sparseGradient.values, gradientStream),
                   sentinelValues,
                   1e-5f,
                   1e-5f,
                   "wide fixed-width fused SGD path must not materialize SparseRowGradient::values");

    EXPECT_EQ(copyGpuRowTensorToUint64Values(sparseGradient.numRows, gradientStream)[0], 3u);
    std::vector<uint64_t> sparseRows = copyGpuRowTensorToUint64Values(sparseGradient.rows, gradientStream);
    sparseRows.resize(3);
    EXPECT_EQ(sparseRows, (std::vector<uint64_t>{1, 2, 4}));
    }
}

TEST(EmbeddingSparseBackwardTest, EndToEndMomentumSgdFixedWidthFusesOptimizerUpdateAndVelocityWithoutMaterializingValues) {
    constexpr uint64_t vocabularySize = 5;
    constexpr uint64_t embeddingDim = 16;
    constexpr uint32_t batchSize = 2;
    constexpr float learningRate = 0.08f;
    constexpr float momentum = 0.65f;
    const std::optional<uint64_t> paddingIndex = 4;

    EmbeddingNetworkFixture f = makeEmbeddingNetwork(vocabularySize,
                                                     embeddingDim,
                                                     /*indexDims=*/{batchSize, 3},
                                                     DataType::UINT64,
                                                     DataType::FP32,
                                                     paddingIndex,
                                                     learningRate,
                                                     /*decay=*/0.0f,
                                                     momentum,
                                                     /*useNesterovMomentum=*/false);

    std::vector<float> initialWeights(vocabularySize * embeddingDim);
    for (uint64_t row = 0; row < vocabularySize; ++row) {
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            initialWeights[row * embeddingDim + d] = static_cast<float>(-2.0 + row + 0.02 * d);
        }
    }

    Stream stream = f.embedding->getStreams()[0];
    Tensor weights = f.weightsParameter->getStorage().value();
    Tensor cpuWeights = makeCpuFloatTensor(DataType::FP32, {vocabularySize, embeddingDim}, initialWeights);
    copyCpuToExistingGpu(weights, cpuWeights, stream);

    ASSERT_TRUE(f.optimizer->getSparseRowGradient().has_value());
    SparseRowGradient sparseGradient = f.optimizer->getSparseRowGradient().value();
    std::vector<float> sentinelValues(sparseGradient.capacity * embeddingDim, 551.0f);
    Tensor cpuSentinel = makeCpuFloatTensor(DataType::FP32, {sparseGradient.capacity, embeddingDim}, sentinelValues);
    Stream gradientStream = f.embedding->getGradientUpdateStream().value();
    copyCpuToExistingGpu(sparseGradient.values, cpuSentinel, gradientStream);

    struct Pass {
        std::vector<uint64_t> indices;
        std::vector<float> upstream;
    };
    std::vector<Pass> passes;
    for (const std::vector<uint64_t>& indices : {std::vector<uint64_t>{3, 1, 3, 4, 0, 1}, std::vector<uint64_t>{2, 3, 2, 1, 4, 0}}) {
        Pass pass;
        pass.indices = indices;
        pass.upstream.resize(indices.size() * embeddingDim);
        const uint64_t passIndex = passes.size();
        for (uint64_t token = 0; token < indices.size(); ++token) {
            for (uint64_t d = 0; d < embeddingDim; ++d) {
                pass.upstream[token * embeddingDim + d] =
                    0.1f * static_cast<float>((passIndex + 1) * (token + 2)) - 0.03f * static_cast<float>(d);
            }
        }
        passes.push_back(std::move(pass));
    }

    SgdReferenceState expected;
    expected.weights = initialWeights;
    expected.velocity.assign(initialWeights.size(), 0.0f);

    for (const Pass& pass : passes) {
        Tensor cpuIndices = makeCpuUint64Tensor({batchSize, 3}, pass.indices);
        applyEmbeddingSgdReferencePass(expected,
                                       pass.indices,
                                       pass.upstream,
                                       vocabularySize,
                                       embeddingDim,
                                       paddingIndex,
                                       batchSize,
                                       learningRate,
                                       momentum,
                                       /*useNesterovMomentum=*/false);
        runEmbeddingTrainingPass(f, cpuIndices, pass.upstream, batchSize);
    }

    expectAllClose(
        copyGpuFloatTensorToValues(weights, gradientStream), expected.weights, 4e-5f, 4e-5f, "fused fixed-width momentum SGD weights");
    Tensor velocity = f.optimizer->getOptimizerParameterTensor("velocity");
    expectAllClose(
        copyGpuFloatTensorToValues(velocity, gradientStream), expected.velocity, 4e-5f, 4e-5f, "fused fixed-width momentum SGD velocity");
    expectAllClose(copyGpuFloatTensorToValues(sparseGradient.values, gradientStream),
                   sentinelValues,
                   1e-5f,
                   1e-5f,
                   "fixed-width fused momentum SGD path must not materialize SparseRowGradient::values");
}

TEST(EmbeddingSparseBackwardTest, EndToEndMomentumSgdThreePassesMatchUniqueRowReferenceAndCarryVelocity) {
    constexpr uint64_t vocabularySize = 6;
    constexpr uint64_t embeddingDim = 2;
    constexpr uint32_t batchSize = 2;
    constexpr float learningRate = 0.12f;
    constexpr float decay = 0.0f;
    constexpr float momentum = 0.7f;
    const std::optional<uint64_t> paddingIndex = 5;

    EmbeddingNetworkFixture f = makeEmbeddingNetwork(vocabularySize,
                                                     embeddingDim,
                                                     /*indexDims=*/{batchSize, 3},
                                                     DataType::UINT64,
                                                     DataType::FP32,
                                                     paddingIndex,
                                                     learningRate,
                                                     decay,
                                                     momentum,
                                                     /*useNesterovMomentum=*/false);

    const std::vector<float> initialWeights{
        1.0f,
        -1.0f,
        2.0f,
        -2.0f,
        3.0f,
        -3.0f,
        4.0f,
        -4.0f,
        5.0f,
        -5.0f,
        6.0f,
        -6.0f,
    };
    ASSERT_TRUE(f.weightsParameter->getStorage().has_value());
    Stream stream = f.embedding->getStreams()[0];
    Tensor weights = f.weightsParameter->getStorage().value();
    Tensor cpuWeights = makeCpuFloatTensor(DataType::FP32, {vocabularySize, embeddingDim}, initialWeights);
    copyCpuToExistingGpu(weights, cpuWeights, stream);

    struct Pass {
        std::vector<uint64_t> indices;
        std::vector<float> upstream;
    };
    const std::vector<Pass> passes{
        Pass{{1, 3, 1, 5, 0, 3},
             {
                 1.0f,
                 2.0f,
                 -3.0f,
                 4.0f,
                 5.0f,
                 -6.0f,
                 100.0f,
                 100.0f,
                 -2.0f,
                 1.0f,
                 7.0f,
                 -8.0f,
             }},
        Pass{{4, 1, 4, 0, 5, 1},
             {
                 0.5f,
                 -1.5f,
                 2.5f,
                 -3.5f,
                 -4.0f,
                 6.0f,
                 1.0f,
                 -2.0f,
                 200.0f,
                 200.0f,
                 -1.0f,
                 3.0f,
             }},
        Pass{{3, 2, 3, 2, 1, 5},
             {
                 4.0f,
                 -5.0f,
                 6.0f,
                 7.0f,
                 -8.0f,
                 9.0f,
                 1.0f,
                 -2.0f,
                 3.0f,
                 -4.0f,
                 300.0f,
                 300.0f,
             }},
    };

    SgdReferenceState expected;
    expected.weights = initialWeights;
    expected.velocity.assign(initialWeights.size(), 0.0f);

    for (const Pass& pass : passes) {
        Tensor cpuIndices = makeCpuUint64Tensor({batchSize, 3}, pass.indices);
        applyEmbeddingSgdReferencePass(expected,
                                       pass.indices,
                                       pass.upstream,
                                       vocabularySize,
                                       embeddingDim,
                                       paddingIndex,
                                       batchSize,
                                       learningRate,
                                       momentum,
                                       /*useNesterovMomentum=*/false);
        runEmbeddingTrainingPass(f, cpuIndices, pass.upstream, batchSize);
    }

    Stream gradientStream = f.embedding->getGradientUpdateStream().value();
    expectAllClose(copyGpuFloatTensorToValues(weights, gradientStream), expected.weights, 3e-5f, 3e-5f, "weights");
    Tensor velocity = f.optimizer->getOptimizerParameterTensor("velocity");
    expectAllClose(copyGpuFloatTensorToValues(velocity, gradientStream), expected.velocity, 3e-5f, 3e-5f, "velocity");
}

TEST(EmbeddingSparseBackwardTest, EndToEndNesterovSgdTwoPassesMatchUniqueRowReference) {
    constexpr uint64_t vocabularySize = 4;
    constexpr uint64_t embeddingDim = 2;
    constexpr uint32_t batchSize = 1;
    constexpr float learningRate = 0.05f;
    constexpr float momentum = 0.6f;

    EmbeddingNetworkFixture f = makeEmbeddingNetwork(vocabularySize,
                                                     embeddingDim,
                                                     /*indexDims=*/{batchSize, 5},
                                                     DataType::UINT32,
                                                     DataType::FP32,
                                                     std::nullopt,
                                                     learningRate,
                                                     /*decay=*/0.0f,
                                                     momentum,
                                                     /*useNesterovMomentum=*/true);

    const std::vector<float> initialWeights{
        2.0f,
        -1.0f,
        3.0f,
        -2.0f,
        4.0f,
        -3.0f,
        5.0f,
        -4.0f,
    };
    Stream stream = f.embedding->getStreams()[0];
    Tensor weights = f.weightsParameter->getStorage().value();
    Tensor cpuWeights = makeCpuFloatTensor(DataType::FP32, {vocabularySize, embeddingDim}, initialWeights);
    copyCpuToExistingGpu(weights, cpuWeights, stream);

    const std::vector<std::vector<uint32_t>> indicesPasses{{0, 2, 0, 1, 2}, {3, 1, 3, 0, 1}};
    const std::vector<std::vector<float>> upstreamPasses{
        {
            1.0f,
            -2.0f,
            3.0f,
            4.0f,
            -5.0f,
            6.0f,
            7.0f,
            -8.0f,
            9.0f,
            10.0f,
        },
        {
            -1.0f,
            2.0f,
            -3.0f,
            4.0f,
            5.0f,
            -6.0f,
            7.0f,
            8.0f,
            -9.0f,
            10.0f,
        },
    };

    SgdReferenceState expected;
    expected.weights = initialWeights;
    expected.velocity.assign(initialWeights.size(), 0.0f);

    for (uint64_t pass = 0; pass < indicesPasses.size(); ++pass) {
        Tensor cpuIndices = makeCpuUint32Tensor({batchSize, 5}, indicesPasses[pass]);
        applyEmbeddingSgdReferencePass(expected,
                                       toUint64(indicesPasses[pass]),
                                       upstreamPasses[pass],
                                       vocabularySize,
                                       embeddingDim,
                                       std::nullopt,
                                       batchSize,
                                       learningRate,
                                       momentum,
                                       /*useNesterovMomentum=*/true);
        runEmbeddingTrainingPass(f, cpuIndices, upstreamPasses[pass], batchSize);
    }

    Stream gradientStream = f.embedding->getGradientUpdateStream().value();
    expectAllClose(copyGpuFloatTensorToValues(weights, gradientStream), expected.weights, 3e-5f, 3e-5f, "weights");
    Tensor velocity = f.optimizer->getOptimizerParameterTensor("velocity");
    expectAllClose(copyGpuFloatTensorToValues(velocity, gradientStream), expected.velocity, 3e-5f, 3e-5f, "velocity");
}

TEST(EmbeddingSparseBackwardTest, PartialBatchDuplicateTailWithZeroGradientMatchesValidPrefixUpdate) {
    constexpr uint64_t vocabularySize = 5;
    constexpr uint64_t embeddingDim = 3;
    constexpr uint32_t physicalBatchCapacity = 2;
    constexpr uint32_t validExampleCount = 1;
    constexpr float learningRate = 0.2f;

    EmbeddingNetworkFixture f = makeEmbeddingNetwork(vocabularySize,
                                                     embeddingDim,
                                                     /*indexDims=*/{physicalBatchCapacity, 2},
                                                     DataType::UINT32,
                                                     DataType::FP32,
                                                     std::nullopt,
                                                     learningRate,
                                                     /*decay=*/0.0f,
                                                     /*momentum=*/0.0f,
                                                     /*useNesterovMomentum=*/false);

    const std::vector<float> initialWeights{
        1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f,
        7.0f, 8.0f, 9.0f,
        10.0f, 11.0f, 12.0f,
        13.0f, 14.0f, 15.0f,
    };
    Stream stream = f.embedding->getStreams()[0];
    Tensor weights = f.weightsParameter->getStorage().value();
    Tensor cpuWeights = makeCpuFloatTensor(DataType::FP32, {vocabularySize, embeddingDim}, initialWeights);
    copyCpuToExistingGpu(weights, cpuWeights, stream);

    // The invalid physical row repeats the final valid example, matching the
    // exact-tail batch-session contract. Its upstream gradient is zero.
    const std::vector<uint32_t> indices32{1, 2, 1, 2};
    Tensor cpuIndices = makeCpuUint32Tensor({physicalBatchCapacity, 2}, indices32);
    const std::vector<float> upstream{
        1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f,
        0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f,
    };

    SgdReferenceState expected;
    expected.weights = initialWeights;
    applyEmbeddingSgdReferencePass(expected,
                                   toUint64(indices32),
                                   upstream,
                                   vocabularySize,
                                   embeddingDim,
                                   std::nullopt,
                                   validExampleCount,
                                   learningRate,
                                   /*momentum=*/0.0f,
                                   /*useNesterovMomentum=*/false);

    runEmbeddingTrainingPass(f, cpuIndices, upstream, validExampleCount);

    Stream gradientStream = f.embedding->getGradientUpdateStream().value();
    expectAllClose(copyGpuFloatTensorToValues(weights, gradientStream), expected.weights, 2e-5f, 2e-5f, "partial batch weights");
    ASSERT_TRUE(f.optimizer->getSparseRowGradient().has_value());
    SparseRowGradient sparseGradient = f.optimizer->getSparseRowGradient().value();
    EXPECT_EQ(copyGpuRowTensorToUint64Values(sparseGradient.numRows, gradientStream)[0], 2u);
    std::vector<uint64_t> sparseRows = copyGpuRowTensorToUint64Values(sparseGradient.rows, gradientStream);
    sparseRows.resize(2);
    EXPECT_EQ(sparseRows, (std::vector<uint64_t>{1, 2}));
}

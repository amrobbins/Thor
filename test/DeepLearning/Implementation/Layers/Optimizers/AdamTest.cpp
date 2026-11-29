#include <optional>
#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Adam.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/StochasticRound.h"
#include "test/Utilities/Common/StochasticRoundingForTest.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace ThorImplementation;

namespace {

TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

void expectMapHasValue(const std::unordered_map<std::string, float>& values, const std::string& name, float expected) {
    ASSERT_TRUE(values.contains(name)) << "Missing hyperparameter: " << name;
    EXPECT_FLOAT_EQ(values.at(name), expected) << "Hyperparameter mismatch for " << name;
}

void writeCpuFp32Tensor(Tensor& tensor, const std::vector<float>& values) {
    ASSERT_EQ(tensor.getPlacement(), cpuPlacement);
    ASSERT_EQ(tensor.getDataType(), DataType::FP32);
    ASSERT_EQ(tensor.getTotalNumElements(), values.size());

    float* ptr = tensor.getMemPtr<float>();
    for (uint64_t i = 0; i < values.size(); ++i)
        ptr[i] = values[i];
}

void writeCpuUint16Tensor(Tensor& tensor, const std::vector<uint64_t>& values) {
    ASSERT_EQ(tensor.getPlacement(), cpuPlacement);
    ASSERT_EQ(tensor.getDataType(), DataType::UINT16);
    ASSERT_EQ(tensor.getTotalNumElements(), values.size());

    uint16_t* ptr = tensor.getMemPtr<uint16_t>();
    for (uint64_t i = 0; i < values.size(); ++i)
        ptr[i] = static_cast<uint16_t>(values[i]);
}

void writeCpuUint32Tensor(Tensor& tensor, const std::vector<uint64_t>& values) {
    ASSERT_EQ(tensor.getPlacement(), cpuPlacement);
    ASSERT_EQ(tensor.getDataType(), DataType::UINT32);
    ASSERT_EQ(tensor.getTotalNumElements(), values.size());

    uint32_t* ptr = tensor.getMemPtr<uint32_t>();
    for (uint64_t i = 0; i < values.size(); ++i)
        ptr[i] = static_cast<uint32_t>(values[i]);
}

void writeCpuUint64Tensor(Tensor& tensor, const std::vector<uint64_t>& values) {
    ASSERT_EQ(tensor.getPlacement(), cpuPlacement);
    ASSERT_EQ(tensor.getDataType(), DataType::UINT64);
    ASSERT_EQ(tensor.getTotalNumElements(), values.size());

    uint64_t* ptr = tensor.getMemPtr<uint64_t>();
    for (uint64_t i = 0; i < values.size(); ++i)
        ptr[i] = values[i];
}

std::vector<float> readCpuFp32Tensor(const Tensor& tensor) {
    EXPECT_EQ(tensor.getPlacement(), cpuPlacement);
    EXPECT_EQ(tensor.getDataType(), DataType::FP32);

    std::vector<float> values(tensor.getTotalNumElements());
    const float* ptr = tensor.getMemPtr<float>();
    for (uint64_t i = 0; i < values.size(); ++i)
        values[i] = ptr[i];

    return values;
}


void enqueueValuesToGpuFp32Tensor(Tensor& gpuTensor,
                                  const std::vector<float>& values,
                                  Stream& stream,
                                  std::deque<Tensor>& hostKeepAlive) {
    ASSERT_EQ(gpuTensor.getPlacement(), gpuPlacement);
    ASSERT_EQ(gpuTensor.getDataType(), DataType::FP32);
    ASSERT_EQ(gpuTensor.getTotalNumElements(), values.size());

    hostKeepAlive.emplace_back(cpuPlacement, gpuTensor.getDescriptor());
    writeCpuFp32Tensor(hostKeepAlive.back(), values);
    gpuTensor.copyFromAsync(hostKeepAlive.back(), stream);
}

void enqueueRowValuesToGpuTensor(Tensor& gpuTensor,
                                 const std::vector<uint64_t>& values,
                                 Stream& stream,
                                 std::deque<Tensor>& hostKeepAlive) {
    ASSERT_EQ(gpuTensor.getPlacement(), gpuPlacement);
    ASSERT_EQ(gpuTensor.getTotalNumElements(), values.size());

    hostKeepAlive.emplace_back(cpuPlacement, gpuTensor.getDescriptor());
    switch (gpuTensor.getDataType()) {
        case DataType::UINT16:
            writeCpuUint16Tensor(hostKeepAlive.back(), values);
            break;
        case DataType::UINT32:
            writeCpuUint32Tensor(hostKeepAlive.back(), values);
            break;
        case DataType::UINT64:
            writeCpuUint64Tensor(hostKeepAlive.back(), values);
            break;
        default:
            FAIL() << "Unsupported sparse row dtype in enqueueRowValuesToGpuTensor.";
    }

    gpuTensor.copyFromAsync(hostKeepAlive.back(), stream);
}

void copyValuesToGpuFp32Tensor(Tensor& gpuTensor, const std::vector<float>& values, Stream& stream) {
    ASSERT_EQ(gpuTensor.getPlacement(), gpuPlacement);
    ASSERT_EQ(gpuTensor.getDataType(), DataType::FP32);
    ASSERT_EQ(gpuTensor.getTotalNumElements(), values.size());

    Tensor host(cpuPlacement, gpuTensor.getDescriptor());
    writeCpuFp32Tensor(host, values);

    gpuTensor.copyFromAsync(host, stream);
    stream.synchronize();
}

void copyRowValuesToGpuTensor(Tensor& gpuTensor, const std::vector<uint64_t>& values, Stream& stream) {
    ASSERT_EQ(gpuTensor.getPlacement(), gpuPlacement);
    ASSERT_EQ(gpuTensor.getTotalNumElements(), values.size());

    Tensor host(cpuPlacement, gpuTensor.getDescriptor());
    switch (gpuTensor.getDataType()) {
        case DataType::UINT16:
            writeCpuUint16Tensor(host, values);
            break;
        case DataType::UINT32:
            writeCpuUint32Tensor(host, values);
            break;
        case DataType::UINT64:
            writeCpuUint64Tensor(host, values);
            break;
        default:
            FAIL() << "Unsupported sparse row dtype in copyRowValuesToGpuTensor.";
    }

    gpuTensor.copyFromAsync(host, stream);
    stream.synchronize();
}

std::vector<float> copyGpuFp32TensorToValues(const Tensor& gpuTensor, Stream& stream) {
    EXPECT_EQ(gpuTensor.getPlacement(), gpuPlacement);
    EXPECT_EQ(gpuTensor.getDataType(), DataType::FP32);

    Tensor host = gpuTensor.clone(cpuPlacement);
    host.copyFromAsync(gpuTensor, stream);
    stream.synchronize();

    return readCpuFp32Tensor(host);
}

void expectAllClose(const std::vector<float>& actual, const std::vector<float>& expected, float atol = 1e-5f, float rtol = 1e-5f) {
    ASSERT_EQ(actual.size(), expected.size());

    for (uint64_t i = 0; i < actual.size(); ++i) {
        const float diff = std::fabs(actual[i] - expected[i]);
        const float tol = atol + rtol * std::fabs(expected[i]);
        EXPECT_LE(diff, tol) << "Mismatch at index " << i << ": actual=" << actual[i] << ", expected=" << expected[i];
    }
}

struct AdamReferenceState {
    std::vector<float> weights;
    std::vector<float> m;
    std::vector<float> v;
    std::vector<float> vhat;
    float t = 0.0f;

    bool amsgrad() const { return !vhat.empty(); }
};

void applyAdamReferenceStep(AdamReferenceState& state,
                            const std::vector<float>& rawGradient,
                            uint32_t batchSize,
                            float alpha,
                            float beta1,
                            float beta2,
                            float epsilon) {
    ASSERT_EQ(state.weights.size(), rawGradient.size());
    ASSERT_EQ(state.m.size(), rawGradient.size());
    ASSERT_EQ(state.v.size(), rawGradient.size());
    if (state.amsgrad())
        ASSERT_EQ(state.vhat.size(), rawGradient.size());
    ASSERT_GT(batchSize, 0u);

    state.t += 1.0f;

    const float invBatchLossScale = 1.0f / (static_cast<float>(batchSize) * Loss::getLossScalingFactor());
    const double alphaT64 = static_cast<double>(alpha) * std::sqrt(1.0 - std::pow(static_cast<double>(beta2), state.t)) /
                            (1.0 - std::pow(static_cast<double>(beta1), state.t));
    const float alphaT = static_cast<float>(alphaT64);

    for (uint64_t i = 0; i < rawGradient.size(); ++i) {
        const float g = rawGradient[i] * invBatchLossScale;

        state.m[i] = beta1 * state.m[i] + (1.0f - beta1) * g;
        state.v[i] = beta2 * state.v[i] + (1.0f - beta2) * g * g;
        const float denominatorSecondMoment = state.amsgrad() ? (state.vhat[i] = std::max(state.vhat[i], state.v[i])) : state.v[i];

        state.weights[i] = state.weights[i] - alphaT * state.m[i] / (std::sqrt(denominatorSecondMoment) + epsilon);
    }
}


void applySparseAdamReferenceStep(AdamReferenceState& state,
                                  const std::vector<uint64_t>& rows,
                                  const std::vector<float>& sparseGradientValues,
                                  uint64_t numRows,
                                  uint64_t embeddingDim,
                                  uint32_t batchSize,
                                  float alpha,
                                  float beta1,
                                  float beta2,
                                  float epsilon) {
    ASSERT_LE(numRows, rows.size());
    ASSERT_GE(sparseGradientValues.size(), numRows * embeddingDim);
    ASSERT_EQ(state.weights.size(), state.m.size());
    ASSERT_EQ(state.weights.size(), state.v.size());
    if (state.amsgrad())
        ASSERT_EQ(state.weights.size(), state.vhat.size());
    ASSERT_GT(batchSize, 0u);

    state.t += 1.0f;

    const float invBatchLossScale = 1.0f / (static_cast<float>(batchSize) * Loss::getLossScalingFactor());
    const double alphaT64 = static_cast<double>(alpha) * std::sqrt(1.0 - std::pow(static_cast<double>(beta2), state.t)) /
                            (1.0 - std::pow(static_cast<double>(beta1), state.t));
    const float alphaT = static_cast<float>(alphaT64);

    for (uint64_t u = 0; u < numRows; ++u) {
        const uint64_t row = rows[u];
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            const uint64_t denseIndex = row * embeddingDim + d;
            ASSERT_LT(denseIndex, state.weights.size());
            const float g = sparseGradientValues[u * embeddingDim + d] * invBatchLossScale;

            state.m[denseIndex] = beta1 * state.m[denseIndex] + (1.0f - beta1) * g;
            state.v[denseIndex] = beta2 * state.v[denseIndex] + (1.0f - beta2) * g * g;
            const float denominatorSecondMoment = state.amsgrad()
                                                      ? (state.vhat[denseIndex] = std::max(state.vhat[denseIndex], state.v[denseIndex]))
                                                      : state.v[denseIndex];
            state.weights[denseIndex] -= alphaT * state.m[denseIndex] / (std::sqrt(denominatorSecondMoment) + epsilon);
        }
    }
}

void writeSparseGradient(SparseRowGradient& gradient,
                         const std::vector<uint64_t>& rows,
                         const std::vector<float>& values,
                         uint64_t numRows,
                         Stream& stream) {
    ASSERT_LE(numRows, gradient.capacity);
    ASSERT_LE(rows.size(), gradient.rows.getTotalNumElements());
    ASSERT_EQ(values.size(), gradient.capacity * gradient.embeddingDim);

    std::vector<uint64_t> rowStorage(gradient.rows.getTotalNumElements(), 0);
    std::copy(rows.begin(), rows.end(), rowStorage.begin());
    copyRowValuesToGpuTensor(gradient.rows, rowStorage, stream);
    copyValuesToGpuFp32Tensor(gradient.values, values, stream);
    copyRowValuesToGpuTensor(gradient.numRows, {numRows}, stream);
}


void enqueueSparseGradient(SparseRowGradient& gradient,
                           const std::vector<uint64_t>& rows,
                           const std::vector<float>& values,
                           uint64_t numRows,
                           Stream& stream,
                           std::deque<Tensor>& hostKeepAlive) {
    ASSERT_LE(numRows, gradient.capacity);
    ASSERT_LE(rows.size(), gradient.rows.getTotalNumElements());
    ASSERT_EQ(values.size(), gradient.capacity * gradient.embeddingDim);

    std::vector<uint64_t> rowStorage(gradient.rows.getTotalNumElements(), 0);
    std::copy(rows.begin(), rows.end(), rowStorage.begin());
    enqueueRowValuesToGpuTensor(gradient.rows, rowStorage, stream, hostKeepAlive);
    enqueueValuesToGpuFp32Tensor(gradient.values, values, stream, hostKeepAlive);
    enqueueRowValuesToGpuTensor(gradient.numRows, {numRows}, stream, hostKeepAlive);
}

void runSparseAdamStep(Adam& adam,
                       SparseRowGradient& gradient,
                       const std::vector<uint64_t>& rows,
                       const std::vector<float>& values,
                       uint64_t numRows,
                       uint32_t batchSize,
                       Stream& stream) {
    writeSparseGradient(gradient, rows, values, numRows, stream);
    adam.updateSparseRows(batchSize);
    stream.synchronize();
}

void runAdamStep(Adam& adam, const std::vector<float>& rawGradient, uint32_t batchSize, Stream& stream) {
    std::optional<Tensor> gradientOpt = adam.getWeightsGradient();
    ASSERT_TRUE(gradientOpt.has_value());

    Tensor gradient = gradientOpt.value();
    copyValuesToGpuFp32Tensor(gradient, rawGradient, stream);

    adam.updateWeights(batchSize);
    stream.synchronize();
}

float quantizeE5M2ToFloat(float value) { return static_cast<float>(__nv_fp8_e5m2(value)); }

std::vector<float> quantizeE5M2ToFloat(const std::vector<float>& values) {
    std::vector<float> quantized(values.size());
    for (uint64_t i = 0; i < values.size(); ++i)
        quantized[i] = quantizeE5M2ToFloat(values[i]);
    return quantized;
}

void writeCpuFp8E5M2Tensor(Tensor& tensor, const std::vector<float>& values) {
    ASSERT_EQ(tensor.getPlacement(), cpuPlacement);
    ASSERT_EQ(tensor.getDataType(), DataType::FP8_E5M2);
    ASSERT_EQ(tensor.getTotalNumElements(), values.size());

    auto* ptr = tensor.getMemPtr<__nv_fp8_e5m2>();
    for (uint64_t i = 0; i < values.size(); ++i)
        ptr[i] = __nv_fp8_e5m2(values[i]);
}

std::vector<float> readCpuFp8E5M2TensorAsFloat(const Tensor& tensor) {
    EXPECT_EQ(tensor.getPlacement(), cpuPlacement);
    EXPECT_EQ(tensor.getDataType(), DataType::FP8_E5M2);

    std::vector<float> values(tensor.getTotalNumElements());
    const auto* ptr = tensor.getMemPtr<__nv_fp8_e5m2>();
    for (uint64_t i = 0; i < values.size(); ++i)
        values[i] = static_cast<float>(ptr[i]);

    return values;
}

void copyValuesToGpuFp8E5M2Tensor(Tensor& gpuTensor, const std::vector<float>& values, Stream& stream) {
    ASSERT_EQ(gpuTensor.getPlacement(), gpuPlacement);
    ASSERT_EQ(gpuTensor.getDataType(), DataType::FP8_E5M2);
    ASSERT_EQ(gpuTensor.getTotalNumElements(), values.size());

    Tensor host(cpuPlacement, gpuTensor.getDescriptor());
    writeCpuFp8E5M2Tensor(host, values);

    gpuTensor.copyFromAsync(host, stream);
    stream.synchronize();
}

std::vector<float> copyGpuFp8E5M2TensorToFloatValues(const Tensor& gpuTensor, Stream& stream) {
    EXPECT_EQ(gpuTensor.getPlacement(), gpuPlacement);
    EXPECT_EQ(gpuTensor.getDataType(), DataType::FP8_E5M2);

    Tensor host = gpuTensor.clone(cpuPlacement);
    host.copyFromAsync(gpuTensor, stream);
    stream.synchronize();

    return readCpuFp8E5M2TensorAsFloat(host);
}

void applyAdamReferenceStepE5M2Weights(AdamReferenceState& state,
                                       const std::vector<float>& rawGradient,
                                       uint32_t batchSize,
                                       float alpha,
                                       float beta1,
                                       float beta2,
                                       float epsilon) {
    ASSERT_EQ(state.weights.size(), rawGradient.size());
    ASSERT_EQ(state.m.size(), rawGradient.size());
    ASSERT_EQ(state.v.size(), rawGradient.size());
    if (state.amsgrad())
        ASSERT_EQ(state.vhat.size(), rawGradient.size());
    ASSERT_GT(batchSize, 0u);

    state.t += 1.0f;

    const float invBatchLossScale = 1.0f / (static_cast<float>(batchSize) * Loss::getLossScalingFactor());
    const double alphaT64 = static_cast<double>(alpha) * std::sqrt(1.0 - std::pow(static_cast<double>(beta2), state.t)) /
                            (1.0 - std::pow(static_cast<double>(beta1), state.t));
    const float alphaT = static_cast<float>(alphaT64);

    for (uint64_t i = 0; i < rawGradient.size(); ++i) {
        // The gradient tensor is cloned from FP8 weights, so the injected gradient
        // is quantized before Adam reads it as FP32.
        const float g = quantizeE5M2ToFloat(rawGradient[i]) * invBatchLossScale;

        state.m[i] = beta1 * state.m[i] + (1.0f - beta1) * g;
        state.v[i] = beta2 * state.v[i] + (1.0f - beta2) * g * g;
        const float denominatorSecondMoment = state.amsgrad() ? (state.vhat[i] = std::max(state.vhat[i], state.v[i])) : state.v[i];

        const float wNext = state.weights[i] - alphaT * state.m[i] / (std::sqrt(denominatorSecondMoment) + epsilon);

        // Adam writes weights with output dtype equal to the original weights dtype.
        state.weights[i] = quantizeE5M2ToFloat(wNext);
    }
}

void runAdamStepFp8E5M2Gradient(Adam& adam, const std::vector<float>& rawGradient, uint32_t batchSize, Stream& stream) {
    std::optional<Tensor> gradientOpt = adam.getWeightsGradient();
    ASSERT_TRUE(gradientOpt.has_value());

    Tensor gradient = gradientOpt.value();
    ASSERT_EQ(gradient.getDataType(), DataType::FP8_E5M2);

    copyValuesToGpuFp8E5M2Tensor(gradient, rawGradient, stream);

    adam.updateWeights(batchSize);
    stream.synchronize();
}

}  // namespace

TEST(AdamTest, ConstructorGettersSettersAndHyperParameters) {
    constexpr uint64_t id = 17;
    Adam adam(id, 0.001f, 0.9f, 0.999f, 1e-8f);

    EXPECT_EQ(adam.getId(), id);
    EXPECT_FLOAT_EQ(adam.getAlpha(), 0.001f);
    EXPECT_FLOAT_EQ(adam.getBeta1(), 0.9f);
    EXPECT_FLOAT_EQ(adam.getBeta2(), 0.999f);
    EXPECT_FLOAT_EQ(adam.getEpsilon(), 1e-8f);
    EXPECT_FALSE(adam.getAmsgrad());
    EXPECT_FLOAT_EQ(adam.getT(), 0.0f);

    adam.setAlpha(0.01f);
    adam.setBeta1(0.8f);
    adam.setBeta2(0.95f);
    adam.setEpsilon(1e-5f);
    adam.setT(7.0f);

    EXPECT_FLOAT_EQ(adam.getAlpha(), 0.01f);
    EXPECT_FLOAT_EQ(adam.getBeta1(), 0.8f);
    EXPECT_FLOAT_EQ(adam.getBeta2(), 0.95f);
    EXPECT_FLOAT_EQ(adam.getEpsilon(), 1e-5f);
    EXPECT_FALSE(adam.getAmsgrad());
    EXPECT_FLOAT_EQ(adam.getT(), 7.0f);

    std::unordered_map<std::string, float> updated = adam.updateHyperParameters(/*epoch=*/3, /*batch=*/4, /*batchesPerEpoch=*/5);
    ASSERT_EQ(updated.size(), 1u);
    expectMapHasValue(updated, "t", 7.0f);

    std::unordered_map<std::string, float> all = adam.getAllHyperParameters();
    ASSERT_EQ(all.size(), 6u);
    expectMapHasValue(all, "t", 7.0f);
    expectMapHasValue(all, "alpha", 0.01f);
    expectMapHasValue(all, "beta1", 0.8f);
    expectMapHasValue(all, "beta2", 0.95f);
    expectMapHasValue(all, "epsilon", 1e-5f);
    expectMapHasValue(all, "stateRoundStep", 0.0f);

    // The rounding step is runtime state like t: in the snapshot, and restored from one (modulo 2^24).
    adam.setStateRoundStep(123456);
    expectMapHasValue(adam.getAllHyperParameters(), "stateRoundStep", 123456.0f);
    Adam other(id + 1, 0.001f, 0.9f, 0.999f, 1e-8f);
    other.restoreHyperParameters(adam.getAllHyperParameters());
    EXPECT_FLOAT_EQ(other.getT(), 7.0f);
    EXPECT_EQ(other.getStateRoundStep(), 123456u);
    EXPECT_FLOAT_EQ(other.getAlpha(), 0.001f);  // configuration is not restored
    other.restoreHyperParameters({{"stateRoundStep", static_cast<float>(kStochasticRoundSeedSteps)}});
    EXPECT_EQ(other.getStateRoundStep(), 0u);
    other.restoreHyperParameters({{"t", 9.0f}});  // a snapshot without the step leaves it
    EXPECT_EQ(other.getStateRoundStep(), 0u);
    other.setStateRoundStep(5);
    other.restoreHyperParameters({{"t", 9.0f}});
    EXPECT_EQ(other.getStateRoundStep(), 5u);
}

TEST(AdamTest, CompileCreatesGradientMomentsAndNamedOutputs) {
    Stream stream(gpuPlacement);

    Tensor weights(gpuPlacement, TensorDescriptor(DataType::FP16, {2, 3}));

    Adam adam(1, 0.001f, 0.9f, 0.999f, 1e-8f);
    EXPECT_FALSE(adam.isCompiled());

    adam.compile(weights, stream);
    stream.synchronize();

    EXPECT_TRUE(adam.isCompiled());

    std::optional<Tensor> gradientOpt = adam.getWeightsGradient();
    ASSERT_TRUE(gradientOpt.has_value());

    Tensor gradient = gradientOpt.value();
    EXPECT_EQ(gradient.getPlacement(), gpuPlacement);
    EXPECT_EQ(gradient.getDataType(), DataType::FP16);
    EXPECT_EQ(gradient.getDimensions(), weights.getDimensions());

    EXPECT_TRUE(adam.hasParameter("m"));
    EXPECT_TRUE(adam.hasParameter("v"));

    Tensor weightsOut = adam.getOptimizerParameterTensor("weights");
    Tensor m = adam.getOptimizerParameterTensor("m");
    Tensor v = adam.getOptimizerParameterTensor("v");

    EXPECT_EQ(weightsOut, weights);
    EXPECT_EQ(m.getPlacement(), gpuPlacement);
    EXPECT_EQ(v.getPlacement(), gpuPlacement);
    // By default the state follows the weights: BF16 for these FP16 weights.
    EXPECT_EQ(m.getDataType(), DataType::BF16);
    EXPECT_EQ(v.getDataType(), DataType::BF16);
    EXPECT_EQ(m.getDimensions(), weights.getDimensions());
    EXPECT_EQ(v.getDimensions(), weights.getDimensions());

    std::vector<std::string> outputNames = adam.getOptimizerParameterNames();
    std::set<std::string> names(outputNames.begin(), outputNames.end());
    EXPECT_EQ(names, (std::set<std::string>{"weights", "m", "v"}));

    EXPECT_THROW((void)adam.getOptimizerParameterTensor("missing"), std::runtime_error);
}

TEST(AdamTest, CompileInitializesMomentsToZero) {
    Stream stream(gpuPlacement);

    Tensor weights(gpuPlacement, TensorDescriptor(DataType::FP32, {2, 2}));
    copyValuesToGpuFp32Tensor(weights, {1.0f, 2.0f, 3.0f, 4.0f}, stream);

    Adam adam(2, 0.001f, 0.9f, 0.999f, 1e-8f);
    adam.compile(weights, stream);
    stream.synchronize();

    Tensor m = adam.getOptimizerParameterTensor("m");
    Tensor v = adam.getOptimizerParameterTensor("v");

    expectAllClose(copyGpuFp32TensorToValues(m, stream), {0.0f, 0.0f, 0.0f, 0.0f});
    expectAllClose(copyGpuFp32TensorToValues(v, stream), {0.0f, 0.0f, 0.0f, 0.0f});
}

TEST(AdamTest, CompileAmsgradCreatesAndInitializesVhat) {
    Stream stream(gpuPlacement);

    Tensor weights(gpuPlacement, TensorDescriptor(DataType::FP32, {2, 2}));
    copyValuesToGpuFp32Tensor(weights, {1.0f, 2.0f, 3.0f, 4.0f}, stream);

    Adam adam(21, 0.001f, 0.9f, 0.999f, 1e-8f, /*amsgrad=*/true);
    EXPECT_TRUE(adam.getAmsgrad());

    adam.compile(weights, stream);
    stream.synchronize();

    EXPECT_TRUE(adam.hasParameter("m"));
    EXPECT_TRUE(adam.hasParameter("v"));
    EXPECT_TRUE(adam.hasParameter("vhat"));

    Tensor vhat = adam.getOptimizerParameterTensor("vhat");
    EXPECT_EQ(vhat.getDataType(), DataType::FP32);
    EXPECT_EQ(vhat.getDimensions(), weights.getDimensions());
    expectAllClose(copyGpuFp32TensorToValues(vhat, stream), {0.0f, 0.0f, 0.0f, 0.0f});

    std::vector<std::string> outputNames = adam.getOptimizerParameterNames();
    std::set<std::string> names(outputNames.begin(), outputNames.end());
    EXPECT_EQ(names, (std::set<std::string>{"weights", "m", "v", "vhat"}));
}

TEST(AdamTest, AmsgradTwoStepsUsesMaximumSecondMoment) {
    Stream stream(gpuPlacement);

    const std::vector<float> initialWeights{1.0f, -2.0f, 3.0f, -4.0f};
    const std::vector<float> gradient1{100.0f, -50.0f, 25.0f, -12.5f};
    const std::vector<float> gradient2{1.0f, -0.5f, 0.25f, -0.125f};

    constexpr float alpha = 0.05f;
    constexpr float beta1 = 0.8f;
    constexpr float beta2 = 0.5f;
    constexpr float epsilon = 1e-4f;

    Tensor weights(gpuPlacement, TensorDescriptor(DataType::FP32, {2, 2}));
    copyValuesToGpuFp32Tensor(weights, initialWeights, stream);

    Adam adam(22, alpha, beta1, beta2, epsilon, /*amsgrad=*/true);
    adam.compile(weights, stream);
    stream.synchronize();

    AdamReferenceState expected;
    expected.weights = initialWeights;
    expected.m.assign(initialWeights.size(), 0.0f);
    expected.v.assign(initialWeights.size(), 0.0f);
    expected.vhat.assign(initialWeights.size(), 0.0f);

    applyAdamReferenceStep(expected, gradient1, /*batchSize=*/1, alpha, beta1, beta2, epsilon);
    runAdamStep(adam, gradient1, /*batchSize=*/1, stream);

    applyAdamReferenceStep(expected, gradient2, /*batchSize=*/1, alpha, beta1, beta2, epsilon);
    runAdamStep(adam, gradient2, /*batchSize=*/1, stream);

    Tensor m = adam.getOptimizerParameterTensor("m");
    Tensor v = adam.getOptimizerParameterTensor("v");
    Tensor vhat = adam.getOptimizerParameterTensor("vhat");

    EXPECT_FLOAT_EQ(adam.getT(), 2.0f);
    expectAllClose(copyGpuFp32TensorToValues(weights, stream), expected.weights, 3e-5f, 3e-5f);
    expectAllClose(copyGpuFp32TensorToValues(m, stream), expected.m, 3e-5f, 3e-5f);
    expectAllClose(copyGpuFp32TensorToValues(v, stream), expected.v, 3e-5f, 3e-5f);
    expectAllClose(copyGpuFp32TensorToValues(vhat, stream), expected.vhat, 3e-5f, 3e-5f);
}

TEST(AdamTest, SingleStepFromPrecomputedGradientMatchesCpuReference) {
    Stream stream(gpuPlacement);

    const std::vector<float> initialWeights{1.0f, -2.0f, 3.0f, -4.0f};
    const std::vector<float> gradient{8.0f, -12.0f, 0.5f, -2.0f};

    constexpr uint32_t batchSize = 2;
    constexpr float alpha = 0.1f;
    constexpr float beta1 = 0.9f;
    constexpr float beta2 = 0.999f;
    constexpr float epsilon = 1e-4f;

    Tensor weights(gpuPlacement, TensorDescriptor(DataType::FP32, {2, 2}));
    copyValuesToGpuFp32Tensor(weights, initialWeights, stream);

    Adam adam(3, alpha, beta1, beta2, epsilon);
    adam.compile(weights, stream);
    stream.synchronize();

    AdamReferenceState expected;
    expected.weights = initialWeights;
    expected.m.assign(initialWeights.size(), 0.0f);
    expected.v.assign(initialWeights.size(), 0.0f);

    applyAdamReferenceStep(expected, gradient, batchSize, alpha, beta1, beta2, epsilon);
    runAdamStep(adam, gradient, batchSize, stream);

    Tensor m = adam.getOptimizerParameterTensor("m");
    Tensor v = adam.getOptimizerParameterTensor("v");

    EXPECT_FLOAT_EQ(adam.getT(), 1.0f);
    expectAllClose(copyGpuFp32TensorToValues(weights, stream), expected.weights, 2e-5f, 2e-5f);
    expectAllClose(copyGpuFp32TensorToValues(m, stream), expected.m, 2e-5f, 2e-5f);
    expectAllClose(copyGpuFp32TensorToValues(v, stream), expected.v, 2e-5f, 2e-5f);
}

TEST(AdamTest, TwoStepsCarryMomentsAndUseBiasCorrection) {
    Stream stream(gpuPlacement);

    const std::vector<float> initialWeights{1.0f, 2.0f, -3.0f, 4.0f, -5.0f, 6.0f};
    const std::vector<float> gradient1{10.0f, -20.0f, 0.5f, -4.0f, 8.0f, -16.0f};
    const std::vector<float> gradient2{-3.0f, 5.0f, 7.0f, -11.0f, 13.0f, -17.0f};

    constexpr float alpha = 0.05f;
    constexpr float beta1 = 0.8f;
    constexpr float beta2 = 0.95f;
    constexpr float epsilon = 1e-3f;

    Tensor weights(gpuPlacement, TensorDescriptor(DataType::FP32, {2, 3}));
    copyValuesToGpuFp32Tensor(weights, initialWeights, stream);

    Adam adam(4, alpha, beta1, beta2, epsilon);
    adam.compile(weights, stream);
    stream.synchronize();

    AdamReferenceState expected;
    expected.weights = initialWeights;
    expected.m.assign(initialWeights.size(), 0.0f);
    expected.v.assign(initialWeights.size(), 0.0f);

    applyAdamReferenceStep(expected, gradient1, /*batchSize=*/2, alpha, beta1, beta2, epsilon);
    runAdamStep(adam, gradient1, /*batchSize=*/2, stream);

    applyAdamReferenceStep(expected, gradient2, /*batchSize=*/4, alpha, beta1, beta2, epsilon);
    runAdamStep(adam, gradient2, /*batchSize=*/4, stream);

    Tensor m = adam.getOptimizerParameterTensor("m");
    Tensor v = adam.getOptimizerParameterTensor("v");

    EXPECT_FLOAT_EQ(adam.getT(), 2.0f);
    expectAllClose(copyGpuFp32TensorToValues(weights, stream), expected.weights, 3e-5f, 3e-5f);
    expectAllClose(copyGpuFp32TensorToValues(m, stream), expected.m, 3e-5f, 3e-5f);
    expectAllClose(copyGpuFp32TensorToValues(v, stream), expected.v, 3e-5f, 3e-5f);

    std::unordered_map<std::string, float> updated = adam.updateHyperParameters(/*epoch=*/0, /*batch=*/0, /*batchesPerEpoch=*/1);
    ASSERT_EQ(updated.size(), 1u);
    expectMapHasValue(updated, "t", 2.0f);

    std::unordered_map<std::string, float> all = adam.getAllHyperParameters();
    expectMapHasValue(all, "t", 2.0f);
}


TEST(AdamTest, QueuedDenseUpdatesCaptureRuntimeScalarsBeforeRuntimeStateMutation) {
    Stream stream(gpuPlacement);

    constexpr uint64_t numQueuedSteps = 12;
    constexpr float beta1 = 0.65f;
    constexpr float beta2 = 0.82f;
    constexpr float epsilon = 1e-4f;

    const std::vector<float> initialWeights{1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f};
    Tensor weights(gpuPlacement, TensorDescriptor(DataType::FP32, {2, 3}));
    copyValuesToGpuFp32Tensor(weights, initialWeights, stream);

    Adam adam(71, /*alpha=*/0.01f, beta1, beta2, epsilon);
    adam.compile(weights, stream);
    stream.synchronize();

    std::optional<Tensor> gradientOpt = adam.getWeightsGradient();
    ASSERT_TRUE(gradientOpt.has_value());
    Tensor gradient = gradientOpt.value();

    AdamReferenceState expected;
    expected.weights = initialWeights;
    expected.m.assign(initialWeights.size(), 0.0f);
    expected.v.assign(initialWeights.size(), 0.0f);

    std::deque<Tensor> queuedHostCopies;
    for (uint64_t stepIdx = 0; stepIdx < numQueuedSteps; ++stepIdx) {
        std::vector<float> rawGradient(initialWeights.size());
        for (uint64_t i = 0; i < rawGradient.size(); ++i) {
            const float sign = ((stepIdx + i) % 2 == 0) ? 1.0f : -1.0f;
            rawGradient[i] = sign * 0.25f * static_cast<float>((stepIdx + 1) * (i + 2));
        }

        const uint32_t batchSize = static_cast<uint32_t>((stepIdx % 4) + 1);
        const float alpha = 0.008f + 0.0015f * static_cast<float>(stepIdx);

        adam.setT(expected.t);
        adam.setAlpha(alpha);
        enqueueValuesToGpuFp32Tensor(gradient, rawGradient, stream, queuedHostCopies);
        applyAdamReferenceStep(expected, rawGradient, batchSize, alpha, beta1, beta2, epsilon);
        adam.updateWeights(batchSize);

        // Poison the mutable CPU-side RuntimeState after the launch has been queued.
        // Correct execution depends only on the scalar values captured for that launch,
        // not on whatever RuntimeState contains by the time the GPU reaches the queued work.
        adam.setAlpha(100.0f + static_cast<float>(stepIdx));
        adam.setT(1000.0f + static_cast<float>(stepIdx));
    }

    stream.synchronize();
    adam.setT(expected.t);

    EXPECT_FLOAT_EQ(adam.getT(), static_cast<float>(numQueuedSteps));
    expectAllClose(copyGpuFp32TensorToValues(weights, stream), expected.weights, 1e-4f, 1e-4f);
    expectAllClose(copyGpuFp32TensorToValues(adam.getOptimizerParameterTensor("m"), stream), expected.m, 1e-4f, 1e-4f);
    expectAllClose(copyGpuFp32TensorToValues(adam.getOptimizerParameterTensor("v"), stream), expected.v, 1e-4f, 1e-4f);
}

TEST(AdamTest, CompileSparseRowsCreatesSparseGradientMomentsAndNoDenseGradient) {
    Stream stream(gpuPlacement);

    Tensor weights(gpuPlacement, TensorDescriptor(DataType::FP32, {5, 4}));

    Adam adam(61, /*alpha=*/0.01f, /*beta1=*/0.8f, /*beta2=*/0.9f, /*epsilon=*/1e-5f);
    EXPECT_TRUE(adam.supportsSparseRowGradients());
    EXPECT_TRUE(adam.supportsSparseRowUpdateFusion());

    SparseRowGradient gradient = adam.compileSparseRows(weights, /*maxSparseRows=*/3, stream);
    stream.synchronize();

    EXPECT_TRUE(adam.isCompiled());
    EXPECT_FALSE(adam.getWeightsGradient().has_value());
    ASSERT_TRUE(adam.getSparseRowGradient().has_value());

    gradient.validate();
    EXPECT_EQ(gradient.capacity, 3u);
    EXPECT_EQ(gradient.vocabularySize, 5u);
    EXPECT_EQ(gradient.embeddingDim, 4u);
    EXPECT_EQ(gradient.values.getDataType(), DataType::FP32);
    EXPECT_EQ(gradient.values.getDimensions(), (std::vector<uint64_t>{3, 4}));
    EXPECT_EQ(gradient.rows.getDataType(), DataType::UINT16);
    EXPECT_EQ(gradient.numRows.getDataType(), DataType::UINT16);

    Tensor weightsOut = adam.getOptimizerParameterTensor("weights");
    Tensor m = adam.getOptimizerParameterTensor("m");
    Tensor v = adam.getOptimizerParameterTensor("v");
    EXPECT_EQ(weightsOut, weights);
    EXPECT_EQ(m.getDataType(), DataType::FP32);
    EXPECT_EQ(v.getDataType(), DataType::FP32);
    EXPECT_EQ(m.getDimensions(), weights.getDimensions());
    EXPECT_EQ(v.getDimensions(), weights.getDimensions());

    std::vector<std::string> outputNames = adam.getOptimizerParameterNames();
    std::set<std::string> names(outputNames.begin(), outputNames.end());
    EXPECT_EQ(names, (std::set<std::string>{"weights", "m", "v"}));
}

TEST(AdamTest, SparseRowUpdateTwoStepsCarryMomentsOnlyForTouchedRows) {
    Stream stream(gpuPlacement);

    constexpr uint64_t vocabularySize = 5;
    constexpr uint64_t embeddingDim = 4;
    constexpr uint64_t capacity = 4;
    constexpr float alpha = 0.02f;
    constexpr float beta1 = 0.7f;
    constexpr float beta2 = 0.8f;
    constexpr float epsilon = 1e-4f;

    const std::vector<float> initialWeights{
        1.0f, 1.1f, 1.2f, 1.3f,
        2.0f, 2.1f, 2.2f, 2.3f,
        3.0f, 3.1f, 3.2f, 3.3f,
        4.0f, 4.1f, 4.2f, 4.3f,
        5.0f, 5.1f, 5.2f, 5.3f,
    };
    const std::vector<uint64_t> rows1{3, 1, 4, 0};
    const std::vector<float> values1{
        0.4f, -0.8f, 1.2f, -1.6f,
        2.0f, -2.4f, 2.8f, -3.2f,
        1000.0f, 1000.0f, 1000.0f, 1000.0f,
        -1000.0f, -1000.0f, -1000.0f, -1000.0f,
    };
    const std::vector<uint64_t> rows2{1, 2, 3, 4};
    const std::vector<float> values2{
        -1.0f, 1.5f, -2.0f, 2.5f,
        3.0f, -3.5f, 4.0f, -4.5f,
        -0.25f, 0.5f, -0.75f, 1.0f,
        999.0f, 999.0f, 999.0f, 999.0f,
    };

    Tensor weights(gpuPlacement, TensorDescriptor(DataType::FP32, {vocabularySize, embeddingDim}));
    copyValuesToGpuFp32Tensor(weights, initialWeights, stream);

    Adam adam(62, alpha, beta1, beta2, epsilon);
    SparseRowGradient gradient = adam.compileSparseRows(weights, capacity, stream);
    stream.synchronize();

    AdamReferenceState expected;
    expected.weights = initialWeights;
    expected.m.assign(initialWeights.size(), 0.0f);
    expected.v.assign(initialWeights.size(), 0.0f);

    applySparseAdamReferenceStep(expected,
                                 rows1,
                                 values1,
                                 /*numRows=*/2,
                                 embeddingDim,
                                 /*batchSize=*/2,
                                 alpha,
                                 beta1,
                                 beta2,
                                 epsilon);
    runSparseAdamStep(adam, gradient, rows1, values1, /*numRows=*/2, /*batchSize=*/2, stream);

    applySparseAdamReferenceStep(expected,
                                 rows2,
                                 values2,
                                 /*numRows=*/3,
                                 embeddingDim,
                                 /*batchSize=*/5,
                                 alpha,
                                 beta1,
                                 beta2,
                                 epsilon);
    runSparseAdamStep(adam, gradient, rows2, values2, /*numRows=*/3, /*batchSize=*/5, stream);

    EXPECT_FLOAT_EQ(adam.getT(), 2.0f);
    expectAllClose(copyGpuFp32TensorToValues(weights, stream), expected.weights, 3e-5f, 3e-5f);
    expectAllClose(copyGpuFp32TensorToValues(adam.getOptimizerParameterTensor("m"), stream), expected.m, 3e-5f, 3e-5f);
    expectAllClose(copyGpuFp32TensorToValues(adam.getOptimizerParameterTensor("v"), stream), expected.v, 3e-5f, 3e-5f);
}

TEST(AdamTest, SparseRowAmsgradCarriesMaximumSecondMomentForTouchedRows) {
    Stream stream(gpuPlacement);

    constexpr uint64_t vocabularySize = 4;
    constexpr uint64_t embeddingDim = 3;
    constexpr uint64_t capacity = 3;
    constexpr float alpha = 0.02f;
    constexpr float beta1 = 0.7f;
    constexpr float beta2 = 0.5f;
    constexpr float epsilon = 1e-4f;

    const std::vector<float> initialWeights{
        1.0f, 1.1f, 1.2f,
        2.0f, 2.1f, 2.2f,
        3.0f, 3.1f, 3.2f,
        4.0f, 4.1f, 4.2f,
    };
    const std::vector<uint64_t> rows1{2, 0, 3};
    const std::vector<float> values1{
        30.0f, -20.0f, 10.0f,
        -15.0f, 12.0f, -9.0f,
        1111.0f, 1111.0f, 1111.0f,
    };
    const std::vector<uint64_t> rows2{0, 2, 1};
    const std::vector<float> values2{
        -0.3f, 0.2f, -0.1f,
        0.4f, -0.2f, 0.1f,
        2222.0f, 2222.0f, 2222.0f,
    };

    Tensor weights(gpuPlacement, TensorDescriptor(DataType::FP32, {vocabularySize, embeddingDim}));
    copyValuesToGpuFp32Tensor(weights, initialWeights, stream);

    Adam adam(63, alpha, beta1, beta2, epsilon, /*amsgrad=*/true);
    SparseRowGradient gradient = adam.compileSparseRows(weights, capacity, stream);
    stream.synchronize();

    AdamReferenceState expected;
    expected.weights = initialWeights;
    expected.m.assign(initialWeights.size(), 0.0f);
    expected.v.assign(initialWeights.size(), 0.0f);
    expected.vhat.assign(initialWeights.size(), 0.0f);

    applySparseAdamReferenceStep(expected,
                                 rows1,
                                 values1,
                                 /*numRows=*/2,
                                 embeddingDim,
                                 /*batchSize=*/1,
                                 alpha,
                                 beta1,
                                 beta2,
                                 epsilon);
    runSparseAdamStep(adam, gradient, rows1, values1, /*numRows=*/2, /*batchSize=*/1, stream);

    applySparseAdamReferenceStep(expected,
                                 rows2,
                                 values2,
                                 /*numRows=*/2,
                                 embeddingDim,
                                 /*batchSize=*/1,
                                 alpha,
                                 beta1,
                                 beta2,
                                 epsilon);
    runSparseAdamStep(adam, gradient, rows2, values2, /*numRows=*/2, /*batchSize=*/1, stream);

    EXPECT_FLOAT_EQ(adam.getT(), 2.0f);
    expectAllClose(copyGpuFp32TensorToValues(weights, stream), expected.weights, 3e-5f, 3e-5f);
    expectAllClose(copyGpuFp32TensorToValues(adam.getOptimizerParameterTensor("m"), stream), expected.m, 3e-5f, 3e-5f);
    expectAllClose(copyGpuFp32TensorToValues(adam.getOptimizerParameterTensor("v"), stream), expected.v, 3e-5f, 3e-5f);
    expectAllClose(copyGpuFp32TensorToValues(adam.getOptimizerParameterTensor("vhat"), stream), expected.vhat, 3e-5f, 3e-5f);
}


TEST(AdamTest, QueuedSparseRowUpdatesCaptureRuntimeScalarsBeforeRuntimeStateMutation) {
    Stream stream(gpuPlacement);

    constexpr uint64_t numQueuedSteps = 12;
    constexpr uint64_t vocabularySize = 8;
    constexpr uint64_t embeddingDim = 4;
    constexpr uint64_t capacity = 4;
    constexpr uint64_t activeRows = 3;
    constexpr float beta1 = 0.6f;
    constexpr float beta2 = 0.85f;
    constexpr float epsilon = 1e-4f;

    std::vector<float> initialWeights(vocabularySize * embeddingDim);
    for (uint64_t i = 0; i < initialWeights.size(); ++i) {
        initialWeights[i] = -2.0f + 0.125f * static_cast<float>(i);
    }

    Tensor weights(gpuPlacement, TensorDescriptor(DataType::FP32, {vocabularySize, embeddingDim}));
    copyValuesToGpuFp32Tensor(weights, initialWeights, stream);

    Adam adam(72, /*alpha=*/0.01f, beta1, beta2, epsilon);
    SparseRowGradient gradient = adam.compileSparseRows(weights, capacity, stream);
    stream.synchronize();

    AdamReferenceState expected;
    expected.weights = initialWeights;
    expected.m.assign(initialWeights.size(), 0.0f);
    expected.v.assign(initialWeights.size(), 0.0f);

    std::deque<Tensor> queuedHostCopies;
    for (uint64_t stepIdx = 0; stepIdx < numQueuedSteps; ++stepIdx) {
        const uint64_t row0 = stepIdx % vocabularySize;
        const std::vector<uint64_t> rows{row0, (row0 + 3) % vocabularySize, (row0 + 5) % vocabularySize};

        std::vector<float> values(capacity * embeddingDim, 12345.0f);
        for (uint64_t r = 0; r < activeRows; ++r) {
            for (uint64_t d = 0; d < embeddingDim; ++d) {
                const float sign = ((stepIdx + r + d) % 2 == 0) ? 1.0f : -1.0f;
                values[r * embeddingDim + d] = sign * 0.125f * static_cast<float>((stepIdx + 1) * (r + 1) * (d + 1));
            }
        }

        const uint32_t batchSize = static_cast<uint32_t>((stepIdx % 5) + 1);
        const float alpha = 0.006f + 0.00125f * static_cast<float>(stepIdx);

        adam.setT(expected.t);
        adam.setAlpha(alpha);
        enqueueSparseGradient(gradient, rows, values, activeRows, stream, queuedHostCopies);
        applySparseAdamReferenceStep(expected, rows, values, activeRows, embeddingDim, batchSize, alpha, beta1, beta2, epsilon);
        adam.updateSparseRows(batchSize);

        // Mutate the CPU RuntimeState immediately after enqueue. The sparse update
        // must have copied alphaT/invBatchLossScale into this launch's parameters.
        adam.setAlpha(200.0f + static_cast<float>(stepIdx));
        adam.setT(2000.0f + static_cast<float>(stepIdx));
    }

    stream.synchronize();
    adam.setT(expected.t);

    EXPECT_FLOAT_EQ(adam.getT(), static_cast<float>(numQueuedSteps));
    expectAllClose(copyGpuFp32TensorToValues(weights, stream), expected.weights, 1e-4f, 1e-4f);
    expectAllClose(copyGpuFp32TensorToValues(adam.getOptimizerParameterTensor("m"), stream), expected.m, 1e-4f, 1e-4f);
    expectAllClose(copyGpuFp32TensorToValues(adam.getOptimizerParameterTensor("v"), stream), expected.v, 1e-4f, 1e-4f);
}

TEST(AdamTest, ThreeStepsWithFp8E5M2WeightsCarryMomentsAndQuantizeWeights) {
    Stream stream(gpuPlacement);

    const std::vector<float> initialWeights{
        1.0f,
        -2.0f,
        4.0f,
        -8.0f,
        0.5f,
        -0.25f,
    };

    const std::vector<float> gradient1{
        8.0f,
        -4.0f,
        2.0f,
        -1.0f,
        0.5f,
        -0.25f,
    };

    const std::vector<float> gradient2{
        -2.0f,
        4.0f,
        -8.0f,
        1.0f,
        -0.5f,
        0.25f,
    };

    const std::vector<float> gradient3{
        1.0f,
        2.0f,
        -4.0f,
        -8.0f,
        0.25f,
        -0.5f,
    };

    constexpr float alpha = 0.25f;
    constexpr float beta1 = 0.8f;
    constexpr float beta2 = 0.95f;
    constexpr float epsilon = 1e-3f;

    // FP8 weights round to nearest here (E5M2's stochastic rounding off): this test holds the weights' quantization to a
    // host loop exactly, and a stochastic draw hashes every bit of the FP32 weight, which the kernel's Adam may compute a
    // unit in its last place from the host's. WeightsStochasticRoundingTest covers FP8 weights rounded stochastically.
    const StochasticRoundingForTest nearestFp8Weights(thor::rounding::kStochasticRoundingDefault & ~thor::rounding::kStochasticRoundingE5m2);
    Tensor weights(gpuPlacement, TensorDescriptor(DataType::FP8_E5M2, {2, 3}));
    copyValuesToGpuFp8E5M2Tensor(weights, initialWeights, stream);

    // FP32 moments, chosen: this test holds the weights' quantization to a host loop exactly. (By default the
    // moments of FP8 weights are BF16: Bf16StateDenseStepsWithFp8WeightsMatchTheHostReference.)
    Adam adam(5, alpha, beta1, beta2, epsilon, /*amsgrad=*/false, DataType::FP32);
    adam.compile(weights, stream);
    stream.synchronize();

    std::optional<Tensor> gradientOpt = adam.getWeightsGradient();
    ASSERT_TRUE(gradientOpt.has_value());
    EXPECT_EQ(gradientOpt.value().getDataType(), DataType::FP8_E5M2);

    Tensor m = adam.getOptimizerParameterTensor("m");
    Tensor v = adam.getOptimizerParameterTensor("v");

    EXPECT_EQ(m.getDataType(), DataType::FP32);
    EXPECT_EQ(v.getDataType(), DataType::FP32);
    EXPECT_EQ(m.getDimensions(), weights.getDimensions());
    EXPECT_EQ(v.getDimensions(), weights.getDimensions());

    AdamReferenceState expected;
    expected.weights = quantizeE5M2ToFloat(initialWeights);
    expected.m.assign(initialWeights.size(), 0.0f);
    expected.v.assign(initialWeights.size(), 0.0f);

    applyAdamReferenceStepE5M2Weights(expected, gradient1, /*batchSize=*/2, alpha, beta1, beta2, epsilon);
    runAdamStepFp8E5M2Gradient(adam, gradient1, /*batchSize=*/2, stream);

    applyAdamReferenceStepE5M2Weights(expected, gradient2, /*batchSize=*/4, alpha, beta1, beta2, epsilon);
    runAdamStepFp8E5M2Gradient(adam, gradient2, /*batchSize=*/4, stream);

    applyAdamReferenceStepE5M2Weights(expected, gradient3, /*batchSize=*/1, alpha, beta1, beta2, epsilon);
    runAdamStepFp8E5M2Gradient(adam, gradient3, /*batchSize=*/1, stream);

    EXPECT_FLOAT_EQ(adam.getT(), 3.0f);

    // Weights are FP8, so exact agreement after CPU-side E5M2 quantization is expected.
    expectAllClose(copyGpuFp8E5M2TensorToFloatValues(weights, stream), expected.weights, 0.0f, 0.0f);

    // Moments remain FP32, but the fused GPU path can differ by small FP32 rounding.
    expectAllClose(copyGpuFp32TensorToValues(m, stream), expected.m, 3e-5f, 3e-5f);
    expectAllClose(copyGpuFp32TensorToValues(v, stream), expected.v, 3e-5f, 3e-5f);

    std::unordered_map<std::string, float> all = adam.getAllHyperParameters();
    expectMapHasValue(all, "t", 3.0f);
}

// ---- m and v stored in BF16 (stochastic rounding) ----

namespace {

std::vector<float> copyGpuBf16TensorToValues(const Tensor& gpuTensor, Stream& stream) {
    EXPECT_EQ(gpuTensor.getPlacement(), gpuPlacement);
    EXPECT_EQ(gpuTensor.getDataType(), DataType::BF16);

    Tensor host = gpuTensor.clone(cpuPlacement);
    host.copyFromAsync(gpuTensor, stream);
    stream.synchronize();

    // A BF16 value is the upper half of the FP32 value it equals.
    const uint16_t* halves = static_cast<const uint16_t*>(host.getMemPtr());
    std::vector<float> values(host.getTotalNumElements());
    for (uint64_t i = 0; i < values.size(); ++i) {
        const uint32_t bits = static_cast<uint32_t>(halves[i]) << 16;
        std::memcpy(&values[i], &bits, sizeof(float));
    }
    return values;
}

// [bf16-reference-begin] (this block is also compiled into a host model of these tests)

// Whether a product of two FP32 values, formed in double (where it is exact), is itself an FP32 value.
bool isExactFp32(double value) { return static_cast<double>(static_cast<float>(value)) == value; }

// One Adam update of the listed elements as the kernels make it with BF16 moments: the weights from the FP32 moments,
// then each moment rounded with the update's seed.
//
// The rounding hashes the FP32 moment's bits, so a moment one unit in its last place away rounds on its own. A
// kernel may contract either multiply of a moment's multiply-add into the add (the dense kernel and the scalar sparse-row
// kernel do not contract the same one), and a contracted multiply is not rounded, so with betas like 0.9 the kernels
// and a host loop agree on the FP32 moment only most of the time. A test that holds the kernels to this reference bit
// for bit therefore uses betas and gradients whose products are all exact in FP32 (requireExactProducts): then every
// way of contracting rounds the same exact sum once, and so does the host.
void applyAdamBf16StateReferenceStep(AdamReferenceState& state,
                                     const std::vector<uint64_t>& elements,
                                     const std::vector<float>& rawGradient,
                                     uint32_t batchSize,
                                     float alpha,
                                     float beta1,
                                     float beta2,
                                     float epsilon,
                                     uint32_t roundStep,
                                     bool requireExactProducts) {
    ASSERT_EQ(elements.size(), rawGradient.size());
    state.t += 1.0f;

    const float invBatchLossScale = 1.0f / (static_cast<float>(batchSize) * Loss::getLossScalingFactor());
    const double alphaT64 = static_cast<double>(alpha) * std::sqrt(1.0 - std::pow(static_cast<double>(beta2), state.t)) /
                            (1.0 - std::pow(static_cast<double>(beta1), state.t));
    const float alphaT = static_cast<float>(alphaT64);
    const float seed = stochasticRoundSeed(roundStep);
    const float oneMinusBeta1 = 1.0f - beta1;
    const float oneMinusBeta2 = 1.0f - beta2;

    for (uint64_t k = 0; k < elements.size(); ++k) {
        const uint64_t i = elements[k];
        ASSERT_LT(i, state.weights.size());
        const float g = rawGradient[k] * invBatchLossScale;
        if (requireExactProducts) {
            const double g64 = static_cast<double>(g);
            const double m64 = static_cast<double>(state.m[i]);
            const double v64 = static_cast<double>(state.v[i]);
            const double b1 = static_cast<double>(beta1);
            const double b2 = static_cast<double>(beta2);
            const double c1 = static_cast<double>(oneMinusBeta1);
            const double c2 = static_cast<double>(oneMinusBeta2);
            ASSERT_TRUE(isExactFp32(static_cast<double>(rawGradient[k]) * static_cast<double>(invBatchLossScale)))
                << "gradient " << rawGradient[k] << " scaled by " << invBatchLossScale;
            ASSERT_TRUE(isExactFp32(b1 * m64) && isExactFp32(c1 * g64)) << "m " << state.m[i] << ", gradient " << g;
            ASSERT_TRUE(isExactFp32(b2 * v64) && isExactFp32(c2 * g64) && isExactFp32(g64 * g64) && isExactFp32(c2 * g64 * g64))
                << "v " << state.v[i] << ", gradient " << g;
        }
        const float mNext = beta1 * state.m[i] + oneMinusBeta1 * g;
        const float vNext = beta2 * state.v[i] + oneMinusBeta2 * g * g;
        state.weights[i] -= alphaT * mNext / (std::sqrt(vNext) + epsilon);
        state.m[i] = stochasticRoundBf16(mNext, seed);
        state.v[i] = stochasticRoundBf16(vNext, seed);
    }
}

void expectBf16StateEquals(const std::vector<float>& actual, const std::vector<float>& expected, const std::string& label) {
    ASSERT_EQ(actual.size(), expected.size());
    uint64_t different = 0;
    for (uint64_t i = 0; i < actual.size(); ++i) {
        if (actual[i] == expected[i]) {
            continue;
        }
        if (++different <= 4) {
            ADD_FAILURE() << label << " at " << i << ": actual " << actual[i] << ", expected " << expected[i];
        }
    }
    EXPECT_EQ(different, 0u) << label << ": " << different << " of " << actual.size() << " differ";
}

std::vector<float> pseudoRandomValues(uint64_t count, uint32_t seed, float scale) {
    std::vector<float> values(count);
    uint32_t x = seed * 2654435761U + 12345U;
    for (uint64_t i = 0; i < count; ++i) {
        x = x * 1664525U + 1013904223U;
        values[i] = scale * (static_cast<float>(x >> 8) / 8388608.0f - 1.0f);  // [-scale, scale)
    }
    return values;
}

// Multiples of `quantum` (a power of two) in [-levels * quantum, levels * quantum): with levels <= 2048 a value has
// at most 11 significant bits, so its square is exact in FP32.
std::vector<float> pseudoRandomGridValues(uint64_t count, uint32_t seed, float quantum, uint32_t levels) {
    std::vector<float> values(count);
    uint32_t x = seed * 2654435761U + 12345U;
    for (uint64_t i = 0; i < count; ++i) {
        x = x * 1664525U + 1013904223U;
        const int32_t k = static_cast<int32_t>((x >> 8) % (2U * levels)) - static_cast<int32_t>(levels);
        values[i] = quantum * static_cast<float>(k);
    }
    return values;
}

// The distance between neighbouring BF16 values at a magnitude (8 significant bits).
float bf16StepAt(float magnitude) {
    if (magnitude == 0.0f) {
        return 0.0f;
    }
    int exponent = 0;
    std::frexp(magnitude, &exponent);  // magnitude = f * 2^exponent, f in [0.5, 1)
    return std::ldexp(1.0f, exponent - 8);
}

// [bf16-reference-end]

}  // namespace

TEST(AdamTest, StateDataTypeFollowsTheWeightsByDefaultOrIsChosen) {
    Stream stream(gpuPlacement);

    EXPECT_FALSE(Adam(1, 0.001f, 0.9f, 0.999f, 1e-8f).getStateDataType().has_value());
    EXPECT_THROW(Adam(1, 0.001f, 0.9f, 0.999f, 1e-8f, false, DataType::FP16), std::invalid_argument);

    // The default: BF16 state for weights of 16 bits or fewer, FP32 otherwise.
    {
        uint64_t defaultId = 200;
        for (const auto& [weightsDType, expected] : std::vector<std::pair<DataType, DataType>>{{DataType::FP32, DataType::FP32},
                                                                                                {DataType::BF16, DataType::BF16},
                                                                                                {DataType::FP16, DataType::BF16},
                                                                                                {DataType::FP8_E5M2, DataType::BF16}}) {
            Tensor weights(gpuPlacement, TensorDescriptor(weightsDType, {4, 8}));
            Adam adam(defaultId++, 0.001f, 0.9f, 0.999f, 1e-8f);
            adam.compile(weights, stream);
            stream.synchronize();
            EXPECT_EQ(adam.getOptimizerParameterTensor("m").getDataType(), expected);
            EXPECT_EQ(adam.getOptimizerParameterTensor("v").getDataType(), expected);
        }
    }

    struct Case {
        DataType weightsDType;
        std::optional<DataType> stateDataType;
        DataType expected;
    };
    const std::vector<Case> cases{
        {DataType::FP32, DataType::FP32, DataType::FP32}, {DataType::BF16, DataType::FP32, DataType::FP32},
        {DataType::FP32, DataType::BF16, DataType::BF16}, {DataType::BF16, DataType::BF16, DataType::BF16},
        {DataType::FP32, std::nullopt, DataType::FP32},   {DataType::BF16, std::nullopt, DataType::BF16},
        {DataType::FP16, std::nullopt, DataType::BF16},
    };
    uint64_t id = 100;
    for (const Case& c : cases) {
        Tensor weights(gpuPlacement, TensorDescriptor(c.weightsDType, {4, 8}));
        Adam adam(id++, 0.001f, 0.9f, 0.999f, 1e-8f, /*amsgrad=*/true, c.stateDataType);
        adam.compile(weights, stream);
        stream.synchronize();
        for (const char* name : {"m", "v", "vhat"}) {
            EXPECT_EQ(adam.getOptimizerParameterTensor(name).getDataType(), c.expected) << name;
        }
        // A clone keeps the choice.
        auto clone = std::dynamic_pointer_cast<Adam>(adam.clone());
        ASSERT_TRUE(clone != nullptr);
        EXPECT_EQ(clone->getStateDataType(), c.stateDataType);
    }
}

// Betas of few bits (1 - beta a power of two) and gradients of 11 bits: every product is exact, so the kernel's
// moments are the host's bit for bit whichever multiply-add it contracts. The sums are not exact: they are rounded to
// FP32 and then, with the update's seed, to BF16.
TEST(AdamTest, Bf16StateDenseStepsMatchTheHostReference) {
    Stream stream(gpuPlacement);

    constexpr uint64_t rows = 8;
    constexpr uint64_t cols = 16;
    constexpr uint64_t count = rows * cols;
    constexpr float alpha = 0.25f;
    constexpr float beta1 = 0.875f;
    constexpr float beta2 = 0.9375f;
    constexpr float epsilon = 1e-3f;
    constexpr uint32_t batchSize = 4;

    const std::vector<float> initialWeights = pseudoRandomValues(count, 1, 3.0f);
    Tensor weights(gpuPlacement, TensorDescriptor(DataType::FP32, {rows, cols}));
    copyValuesToGpuFp32Tensor(weights, initialWeights, stream);

    Adam adam(70, alpha, beta1, beta2, epsilon, /*amsgrad=*/false, DataType::BF16);
    adam.compile(weights, stream);
    stream.synchronize();
    ASSERT_EQ(adam.getOptimizerParameterTensor("m").getDataType(), DataType::BF16);
    ASSERT_EQ(adam.getOptimizerParameterTensor("v").getDataType(), DataType::BF16);

    AdamReferenceState expected;
    expected.weights = initialWeights;
    expected.m.assign(count, 0.0f);
    expected.v.assign(count, 0.0f);
    std::vector<uint64_t> everyElement(count);
    for (uint64_t i = 0; i < count; ++i) everyElement[i] = i;

    constexpr uint32_t steps = 6;
    for (uint32_t step = 0; step < steps; ++step) {
        // Multiples of 1/64 in [-16, 16); a quarter of that after the batch scale.
        const std::vector<float> gradient = pseudoRandomGridValues(count, 10 + step, 1.0f / 64.0f, 1024);
        EXPECT_EQ(adam.getStateRoundStep(), step);
        ASSERT_NO_FATAL_FAILURE(applyAdamBf16StateReferenceStep(
            expected, everyElement, gradient, batchSize, alpha, beta1, beta2, epsilon, /*roundStep=*/step, /*requireExactProducts=*/true));
        runAdamStep(adam, gradient, batchSize, stream);
    }
    EXPECT_EQ(adam.getStateRoundStep(), steps);
    EXPECT_FLOAT_EQ(adam.getT(), static_cast<float>(steps));

    expectBf16StateEquals(copyGpuBf16TensorToValues(adam.getOptimizerParameterTensor("m"), stream), expected.m, "m");
    expectBf16StateEquals(copyGpuBf16TensorToValues(adam.getOptimizerParameterTensor("v"), stream), expected.v, "v");
    // The weights' update uses the FP32 moments, not the rounded ones (which would move the weights by up to 0.8% of
    // a step, far past this tolerance).
    expectAllClose(copyGpuFp32TensorToValues(weights, stream), expected.weights, 3e-5f, 3e-5f);
}

namespace {

// FP16 and BF16 tensors: values the dtype holds exactly, to the device and back.
void copyValuesToGpuTwoByteTensor(Tensor& gpuTensor, const std::vector<float>& values, Stream& stream) {
    ASSERT_EQ(gpuTensor.getPlacement(), gpuPlacement);
    ASSERT_EQ(gpuTensor.getTotalNumElements(), values.size());

    Tensor host(cpuPlacement, gpuTensor.getDescriptor());
    if (gpuTensor.getDataType() == DataType::FP16) {
        half* ptr = host.getMemPtr<half>();
        for (uint64_t i = 0; i < values.size(); ++i) {
            ptr[i] = __float2half(values[i]);
            ASSERT_EQ(__half2float(ptr[i]), values[i]) << "not an FP16 value: " << values[i];
        }
    } else {
        ASSERT_EQ(gpuTensor.getDataType(), DataType::BF16);
        __nv_bfloat16* ptr = host.getMemPtr<__nv_bfloat16>();
        for (uint64_t i = 0; i < values.size(); ++i) {
            ptr[i] = __float2bfloat16(values[i]);
            ASSERT_EQ(__bfloat162float(ptr[i]), values[i]) << "not a BF16 value: " << values[i];
        }
    }
    gpuTensor.copyFromAsync(host, stream);
    stream.synchronize();
}

std::vector<float> copyGpuTwoByteTensorToValues(const Tensor& gpuTensor, Stream& stream) {
    EXPECT_EQ(gpuTensor.getPlacement(), gpuPlacement);

    Tensor host = gpuTensor.clone(cpuPlacement);
    host.copyFromAsync(gpuTensor, stream);
    stream.synchronize();

    std::vector<float> values(host.getTotalNumElements());
    if (gpuTensor.getDataType() == DataType::FP16) {
        const half* ptr = host.getMemPtr<half>();
        for (uint64_t i = 0; i < values.size(); ++i) values[i] = __half2float(ptr[i]);
    } else {
        EXPECT_EQ(gpuTensor.getDataType(), DataType::BF16);
        const __nv_bfloat16* ptr = host.getMemPtr<__nv_bfloat16>();
        for (uint64_t i = 0; i < values.size(); ++i) values[i] = __bfloat162float(ptr[i]);
    }
    return values;
}

float roundToTwoByteDataType(float value, DataType dataType) {
    return dataType == DataType::FP16 ? __half2float(__float2half(value)) : __bfloat162float(__float2bfloat16(value));
}

// The distance between neighbouring values of the dtype at a magnitude: FP16 has 11 significant bits, BF16 8.
float twoByteStepAt(float magnitude, DataType dataType) {
    return dataType == DataType::FP16 ? bf16StepAt(magnitude) / 8.0f : bf16StepAt(magnitude);
}

}  // namespace

// What a layer with 16-bit weights runs once the state follows the weights: the dense kernel reads a 16-bit gradient
// and weights, stores m and v through the stochastic rounding, and the weights rounded to nearest (FP16) or
// stochastically (BF16, since 1684), all in one expression. Exact products again, so the moments must equal the host's
// bit for bit.
TEST(AdamTest, Bf16StateDenseStepsWithSixteenBitWeightsMatchTheHostReference) {
    Stream stream(gpuPlacement);

    constexpr uint64_t rows = 8;
    constexpr uint64_t cols = 16;
    constexpr uint64_t count = rows * cols;
    constexpr float alpha = 0.125f;
    constexpr float beta1 = 0.875f;
    constexpr float beta2 = 0.9375f;
    constexpr float epsilon = 1e-3f;
    constexpr uint32_t batchSize = 4;
    constexpr uint32_t steps = 5;

    uint64_t id = 80;
    for (DataType weightsDataType : {DataType::BF16, DataType::FP16}) {
        const std::string label = weightsDataType == DataType::FP16 ? "FP16 weights" : "BF16 weights";
        // Multiples of 1/16 in [-4, 4): 7 bits, exact in both dtypes.
        const std::vector<float> initialWeights = pseudoRandomGridValues(count, 3, 1.0f / 16.0f, 64);
        Tensor weights(gpuPlacement, TensorDescriptor(weightsDataType, {rows, cols}));
        copyValuesToGpuTwoByteTensor(weights, initialWeights, stream);

        // The state's dtype is left to the weights.
        Adam adam(id++, alpha, beta1, beta2, epsilon, /*amsgrad=*/false, std::nullopt);
        adam.compile(weights, stream);
        stream.synchronize();
        ASSERT_EQ(adam.getOptimizerParameterTensor("m").getDataType(), DataType::BF16) << label;
        ASSERT_EQ(adam.getOptimizerParameterTensor("v").getDataType(), DataType::BF16) << label;
        std::optional<Tensor> gradient = adam.getWeightsGradient();
        ASSERT_TRUE(gradient.has_value());
        ASSERT_EQ(gradient.value().getDataType(), weightsDataType) << label;

        uint64_t bf16WeightsTotal = 0;
        uint64_t bf16WeightsAsTheHostRounds = 0;
        uint64_t bf16WeightsAwayFromNearest = 0;
        AdamReferenceState expected;
        expected.weights = initialWeights;
        expected.m.assign(count, 0.0f);
        expected.v.assign(count, 0.0f);
        std::vector<uint64_t> everyElement(count);
        for (uint64_t i = 0; i < count; ++i) everyElement[i] = i;

        for (uint32_t step = 0; step < steps; ++step) {
            // Multiples of 1/8 in [-16, 16]: 8 bits, exact in both dtypes; a quarter of that after the batch scale.
            const std::vector<float> rawGradient = pseudoRandomGridValues(count, 40 + step, 1.0f / 8.0f, 128);
            ASSERT_NO_FATAL_FAILURE(applyAdamBf16StateReferenceStep(expected,
                                                                    everyElement,
                                                                    rawGradient,
                                                                    batchSize,
                                                                    alpha,
                                                                    beta1,
                                                                    beta2,
                                                                    epsilon,
                                                                    /*roundStep=*/step,
                                                                    /*requireExactProducts=*/true));
            if (weightsDataType == DataType::FP16) {
                // The kernel stores FP16 weights rounded to nearest.
                for (float& w : expected.weights) w = roundToTwoByteDataType(w, weightsDataType);
            }

            const float weightsSeed = CustomOptimizer::weightsStochasticRoundSeed(adam.getStateRoundStep());
            copyValuesToGpuTwoByteTensor(gradient.value(), rawGradient, stream);
            adam.updateWeights(batchSize);
            stream.synchronize();

            if (weightsDataType == DataType::BF16) {
                // BF16 weights are rounded stochastically: one of the two BF16 values around the FP32 weight, the
                // host's rounding of it where the kernel's FP32 value is the host's (the update's sqrt and division
                // may differ in the last place, and then the rounding is a different draw). The host continues from
                // the kernel's weights, so a different draw does not carry into the next step's comparison.
                const std::vector<float> actualWeights = copyGpuTwoByteTensorToValues(weights, stream);
                ASSERT_EQ(actualWeights.size(), count);
                for (uint64_t i = 0; i < count; ++i) {
                    const float fp32Weight = expected.weights[i];
                    const float hostRounding = stochasticRoundBf16(fp32Weight, weightsSeed);
                    EXPECT_LE(std::fabs(actualWeights[i] - fp32Weight),
                              bf16StepAt(std::max(std::fabs(fp32Weight), std::fabs(actualWeights[i]))))
                        << label << " step " << step << " weights at " << i << ": actual " << actualWeights[i]
                        << ", FP32 " << fp32Weight;
                    bf16WeightsTotal += 1;
                    bf16WeightsAsTheHostRounds += actualWeights[i] == hostRounding ? 1U : 0U;
                    bf16WeightsAwayFromNearest += hostRounding != roundToTwoByteDataType(fp32Weight, DataType::BF16) ? 1U : 0U;
                }
                expected.weights = actualWeights;
            }
        }

        expectBf16StateEquals(copyGpuBf16TensorToValues(adam.getOptimizerParameterTensor("m"), stream), expected.m, label + " m");
        expectBf16StateEquals(copyGpuBf16TensorToValues(adam.getOptimizerParameterTensor("v"), stream), expected.v, label + " v");

        if (weightsDataType == DataType::BF16) {
            // Most roundings agree either way; the data still has roundings that go away from the nearest value, and
            // the kernel's are mostly the host's draws.
            EXPECT_GT(bf16WeightsAwayFromNearest, 0U) << label;
            EXPECT_GE(bf16WeightsAsTheHostRounds, bf16WeightsTotal / 2) << label;
            EXPECT_EQ(adam.getStateRoundStep(), steps) << label;
            continue;
        }

        // The weights' FP32 value may differ from the host's in its last places (the update's own contractions),
        // which can move a rounding to the neighbouring value; the moments do not depend on the weights.
        const std::vector<float> actualWeights = copyGpuTwoByteTensorToValues(weights, stream);
        ASSERT_EQ(actualWeights.size(), count);
        uint64_t differing = 0;
        for (uint64_t i = 0; i < count; ++i) {
            if (actualWeights[i] == expected.weights[i]) continue;
            ++differing;
            EXPECT_LE(std::fabs(actualWeights[i] - expected.weights[i]),
                      2.0f * twoByteStepAt(std::max(std::fabs(expected.weights[i]), 1.0f), weightsDataType))
                << label << " weights at " << i << ": actual " << actualWeights[i] << ", expected " << expected.weights[i];
        }
        EXPECT_LE(differing, count / 8) << label << ": " << differing << " of " << count << " weights differ";
    }
}

// FP8 weights take BF16 moments by default too. Gradients and weights that are powers of two (FP8 values), exact
// products, so the moments must equal the host's bit for bit; the weights are stored in FP8, whose step is up to a
// quarter of the value.
TEST(AdamTest, Bf16StateDenseStepsWithFp8WeightsMatchTheHostReference) {
    Stream stream(gpuPlacement);

    const std::vector<float> initialWeights{1.0f, -2.0f, 4.0f, -8.0f, 0.5f, -0.25f};
    const std::vector<std::vector<float>> gradients{
        {8.0f, -4.0f, 2.0f, -1.0f, 0.5f, -0.25f},
        {-2.0f, 4.0f, -8.0f, 1.0f, -0.5f, 0.25f},
        {1.0f, 2.0f, -4.0f, -8.0f, 0.25f, -0.5f},
        {4.0f, 0.5f, 1.0f, 2.0f, -8.0f, 0.25f},
    };
    const std::vector<uint32_t> batchSizes{2, 4, 1, 2};
    constexpr float alpha = 0.25f;
    constexpr float beta1 = 0.875f;
    constexpr float beta2 = 0.9375f;
    constexpr float epsilon = 1e-3f;

    // The weights round to nearest (E5M2's stochastic rounding off), as the host reference does; the moments, BF16, are
    // rounded stochastically as by default.
    const StochasticRoundingForTest nearestFp8Weights(thor::rounding::kStochasticRoundingDefault & ~thor::rounding::kStochasticRoundingE5m2);
    Tensor weights(gpuPlacement, TensorDescriptor(DataType::FP8_E5M2, {2, 3}));
    copyValuesToGpuFp8E5M2Tensor(weights, initialWeights, stream);

    Adam adam(90, alpha, beta1, beta2, epsilon);
    adam.compile(weights, stream);
    stream.synchronize();
    ASSERT_EQ(adam.getOptimizerParameterTensor("m").getDataType(), DataType::BF16);
    ASSERT_EQ(adam.getOptimizerParameterTensor("v").getDataType(), DataType::BF16);

    AdamReferenceState expected;
    expected.weights = initialWeights;
    expected.m.assign(initialWeights.size(), 0.0f);
    expected.v.assign(initialWeights.size(), 0.0f);
    std::vector<uint64_t> everyElement(initialWeights.size());
    for (uint64_t i = 0; i < everyElement.size(); ++i) everyElement[i] = i;

    for (uint32_t step = 0; step < gradients.size(); ++step) {
        ASSERT_NO_FATAL_FAILURE(applyAdamBf16StateReferenceStep(expected,
                                                                everyElement,
                                                                gradients[step],
                                                                batchSizes[step],
                                                                alpha,
                                                                beta1,
                                                                beta2,
                                                                epsilon,
                                                                /*roundStep=*/step,
                                                                /*requireExactProducts=*/true));
        for (float& w : expected.weights) w = quantizeE5M2ToFloat(w);
        runAdamStepFp8E5M2Gradient(adam, gradients[step], batchSizes[step], stream);
    }

    expectBf16StateEquals(copyGpuBf16TensorToValues(adam.getOptimizerParameterTensor("m"), stream), expected.m, "FP8 weights m");
    expectBf16StateEquals(copyGpuBf16TensorToValues(adam.getOptimizerParameterTensor("v"), stream), expected.v, "FP8 weights v");
    expectAllClose(copyGpuFp8E5M2TensorToFloatValues(weights, stream), expected.weights, 0.05f, 0.25f);
}

// The usual betas: the kernel's FP32 moment may differ from a host loop's in its last places (a contracted
// multiply-add), so each update is held to its own bound: from the moments the kernel stored a step earlier, the
// stored moment is one of the two BF16 values around the FP32 one.
TEST(AdamTest, Bf16StateWithDefaultBetasStaysWithinOneBf16StepOfTheFp32Moments) {
    Stream stream(gpuPlacement);

    constexpr uint64_t count = 128;
    constexpr float beta1 = 0.9f;
    constexpr float beta2 = 0.999f;
    constexpr uint32_t batchSize = 4;
    constexpr uint32_t steps = 6;

    Tensor weights(gpuPlacement, TensorDescriptor(DataType::FP32, {8, 16}));
    copyValuesToGpuFp32Tensor(weights, pseudoRandomValues(count, 2, 3.0f), stream);

    Adam adam(74, 0.001f, beta1, beta2, 1e-8f, /*amsgrad=*/false, DataType::BF16);
    adam.compile(weights, stream);
    stream.synchronize();

    const float invBatchLossScale = 1.0f / (static_cast<float>(batchSize) * Loss::getLossScalingFactor());
    std::vector<float> m(count, 0.0f);
    std::vector<float> v(count, 0.0f);
    for (uint32_t step = 0; step < steps; ++step) {
        const std::vector<float> gradient = pseudoRandomValues(count, 20 + step, 20.0f);
        runAdamStep(adam, gradient, batchSize, stream);
        const std::vector<float> mStored = copyGpuBf16TensorToValues(adam.getOptimizerParameterTensor("m"), stream);
        const std::vector<float> vStored = copyGpuBf16TensorToValues(adam.getOptimizerParameterTensor("v"), stream);
        ASSERT_EQ(mStored.size(), count);
        ASSERT_EQ(vStored.size(), count);

        const float seed = stochasticRoundSeed(step);
        for (uint64_t i = 0; i < count; ++i) {
            const float g = gradient[i] * invBatchLossScale;
            const float mKept = beta1 * m[i];
            const float mAdded = (1.0f - beta1) * g;
            const float vKept = beta2 * v[i];
            const float vAdded = (1.0f - beta2) * g * g;
            const float mNext = mKept + mAdded;
            const float vNext = vKept + vAdded;
            if (step == 0) {
                // From zero moments nothing is added to the product, so there is nothing to contract.
                EXPECT_EQ(mStored[i], stochasticRoundBf16(mNext, seed)) << "m at " << i;
                EXPECT_EQ(vStored[i], stochasticRoundBf16(vNext, seed)) << "v at " << i;
                continue;
            }
            // What a contraction can move the FP32 moment by: a rounding of one of the two terms.
            const float mSlack = 4.0f * FLT_EPSILON * (std::fabs(mKept) + std::fabs(mAdded));
            const float vSlack = 4.0f * FLT_EPSILON * (vKept + vAdded);
            EXPECT_LE(std::fabs(mStored[i] - mNext), bf16StepAt(std::fabs(mNext) + mSlack) + mSlack)
                << "step " << step << " m at " << i << ": stored " << mStored[i] << ", FP32 " << mNext;
            EXPECT_LE(std::fabs(vStored[i] - vNext), bf16StepAt(vNext + vSlack) + vSlack)
                << "step " << step << " v at " << i << ": stored " << vStored[i] << ", FP32 " << vNext;
        }
        m = mStored;
        v = vStored;
    }
}

// The reason for the stochastic rounding: v must follow the gradient down. Rounded to nearest, a BF16 v cannot
// decay (0.1% a step against a last place of 0.4-0.8%) and would stay about 19 times too large here.
TEST(AdamTest, Bf16SecondMomentFollowsTheGradientDown) {
    Stream stream(gpuPlacement);

    constexpr uint64_t count = 256;
    constexpr float beta1 = 0.9f;
    constexpr float beta2 = 0.999f;
    constexpr uint32_t batchSize = 1;
    constexpr uint32_t largeSteps = 200;
    constexpr uint32_t smallSteps = 3000;
    constexpr float smallScale = 0.02f;

    Tensor weights(gpuPlacement, TensorDescriptor(DataType::FP32, {16, 16}));
    copyValuesToGpuFp32Tensor(weights, std::vector<float>(count, 1.0f), stream);

    Adam adam(71, 1e-4f, beta1, beta2, 1e-8f, /*amsgrad=*/false, DataType::BF16);
    adam.compile(weights, stream);
    stream.synchronize();

    // Each element its own magnitude in [0.5, 2), so no two share a value.
    std::vector<float> magnitude(count);
    for (uint64_t i = 0; i < count; ++i) magnitude[i] = 0.5f + 1.5f * (static_cast<float>(i) + 0.37f) / static_cast<float>(count);
    std::vector<float> smallGradient(count);
    for (uint64_t i = 0; i < count; ++i) smallGradient[i] = smallScale * magnitude[i];

    std::optional<Tensor> gradient = adam.getWeightsGradient();
    ASSERT_TRUE(gradient.has_value());
    copyValuesToGpuFp32Tensor(gradient.value(), magnitude, stream);
    for (uint32_t step = 0; step < largeSteps; ++step) adam.updateWeights(batchSize);
    stream.synchronize();
    copyValuesToGpuFp32Tensor(gradient.value(), smallGradient, stream);
    for (uint32_t step = 0; step < smallSteps; ++step) adam.updateWeights(batchSize);
    stream.synchronize();

    const std::vector<float> v = copyGpuBf16TensorToValues(adam.getOptimizerParameterTensor("v"), stream);
    const double scale = 1.0 / static_cast<double>(Loss::getLossScalingFactor());
    const double decay = std::pow(static_cast<double>(beta2), static_cast<double>(smallSteps));
    const double largePart = (1.0 - std::pow(static_cast<double>(beta2), static_cast<double>(largeSteps))) * decay;
    const double smallPart = static_cast<double>(smallScale) * static_cast<double>(smallScale) * (1.0 - decay);
    double meanRatio = 0.0;
    for (uint64_t i = 0; i < count; ++i) {
        const double g = static_cast<double>(magnitude[i]) * scale;
        const double exact = g * g * (largePart + smallPart);
        const double ratio = static_cast<double>(v[i]) / exact;
        // One element's v wanders around the exact value: 3,000 roundings of a decaying value leave it about 12% off
        // (a standard deviation; a host model of this test gives 0.68 to 1.33 over the elements, mean 0.994).
        EXPECT_GT(ratio, 0.4) << "element " << i;
        EXPECT_LT(ratio, 2.5) << "element " << i;
        meanRatio += ratio / static_cast<double>(count);
    }
    EXPECT_NEAR(meanRatio, 1.0, 0.05);
}

// The sparse-row kernels, with exact products as in the dense test above.
TEST(AdamTest, Bf16StateSparseRowStepsMatchTheHostReference) {
    Stream stream(gpuPlacement);

    constexpr uint64_t vocabularySize = 6;
    constexpr uint64_t capacity = 3;
    constexpr float alpha = 0.25f;
    constexpr float beta1 = 0.75f;
    constexpr float beta2 = 0.875f;
    constexpr float epsilon = 1e-4f;
    constexpr uint32_t batchSize = 2;

    // 8 dims: four-element vectors; 6 dims: the scalar kernel.
    for (uint64_t embeddingDim : {uint64_t{8}, uint64_t{6}}) {
        const uint64_t count = vocabularySize * embeddingDim;
        const std::vector<float> initialWeights = pseudoRandomValues(count, 30 + static_cast<uint32_t>(embeddingDim), 2.0f);
        Tensor weights(gpuPlacement, TensorDescriptor(DataType::FP32, {vocabularySize, embeddingDim}));
        copyValuesToGpuFp32Tensor(weights, initialWeights, stream);

        Adam adam(72 + embeddingDim, alpha, beta1, beta2, epsilon, /*amsgrad=*/false, DataType::BF16);
        SparseRowGradient gradient = adam.compileSparseRows(weights, capacity, stream);
        stream.synchronize();
        ASSERT_EQ(adam.getOptimizerParameterTensor("m").getDataType(), DataType::BF16);

        AdamReferenceState expected;
        expected.weights = initialWeights;
        expected.m.assign(count, 0.0f);
        expected.v.assign(count, 0.0f);

        const std::vector<std::vector<uint64_t>> rowsByStep{{4, 1, 2}, {1, 5, 4}, {2, 4, 0}, {4, 2, 1}};
        for (uint32_t step = 0; step < rowsByStep.size(); ++step) {
            const std::vector<uint64_t>& rows = rowsByStep[step];
            // Multiples of 1/32 in [-16, 16); half of that after the batch scale.
            const std::vector<float> values = pseudoRandomGridValues(capacity * embeddingDim, 50 + step, 1.0f / 32.0f, 512);
            std::vector<uint64_t> elements;
            for (uint64_t row : rows) {
                for (uint64_t d = 0; d < embeddingDim; ++d) elements.push_back(row * embeddingDim + d);
            }
            ASSERT_NO_FATAL_FAILURE(applyAdamBf16StateReferenceStep(
                expected, elements, values, batchSize, alpha, beta1, beta2, epsilon, /*roundStep=*/step, /*requireExactProducts=*/true));
            runSparseAdamStep(adam, gradient, rows, values, rows.size(), batchSize, stream);
        }

        const std::string label = "dim " + std::to_string(embeddingDim);
        expectBf16StateEquals(copyGpuBf16TensorToValues(adam.getOptimizerParameterTensor("m"), stream), expected.m, label + " m");
        expectBf16StateEquals(copyGpuBf16TensorToValues(adam.getOptimizerParameterTensor("v"), stream), expected.v, label + " v");
        expectAllClose(copyGpuFp32TensorToValues(weights, stream), expected.weights, 3e-5f, 3e-5f);
    }
}

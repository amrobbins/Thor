#include "DeepLearning/Implementation/Layers/NeuralNetwork/BatchNormalization.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Adam.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkOutput.h"

#include "cuda_fp16.h"
#include "gtest/gtest.h"

#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "test/DeepLearning/Implementation/Layers/Helpers/GradientRivet.h"

using namespace std;
using namespace ThorImplementation;

namespace {

TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

uint64_t tensorNumel(const Tensor& tensor) {
    uint64_t numel = 1;
    for (uint64_t d : tensor.getDimensions())
        numel *= d;
    return numel;
}

// BatchNormalization is channels-last: [N, H, W, C] ([N, D, H, W, C] indexes the same with H = D * H).
uint64_t bnIndex(uint64_t n, uint64_t c, uint64_t h, uint64_t w, uint64_t numChannels, uint64_t height, uint64_t width) {
    return ((n * height + h) * width + w) * numChannels + c;
}

void writeCpuTensor(Tensor& tensor, const vector<float>& values) {
    ASSERT_EQ(tensor.getPlacement(), cpuPlacement);
    ASSERT_EQ(tensorNumel(tensor), values.size());

    switch (tensor.getDataType()) {
        case DataType::BF16: {
            auto* ptr = static_cast<__nv_bfloat16*>(tensor.getMemPtr());
            for (uint64_t i = 0; i < values.size(); ++i)
                ptr[i] = __float2bfloat16(values[i]);
            break;
        }
        case DataType::FP16: {
            auto* ptr = static_cast<half*>(tensor.getMemPtr());
            for (uint64_t i = 0; i < values.size(); ++i)
                ptr[i] = __float2half(values[i]);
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

vector<float> readCpuTensor(const Tensor& tensor) {
    if (!(tensor.getPlacement() == cpuPlacement)) {
        ADD_FAILURE() << "Expected CPU tensor in readCpuTensor.";
        return {};
    }

    vector<float> values(tensorNumel(tensor));
    switch (tensor.getDataType()) {
        case DataType::BF16: {
            const auto* ptr = static_cast<const __nv_bfloat16*>(tensor.getMemPtr());
            for (uint64_t i = 0; i < values.size(); ++i)
                values[i] = __bfloat162float(ptr[i]);
            break;
        }
        case DataType::FP16: {
            const auto* ptr = static_cast<const half*>(tensor.getMemPtr());
            for (uint64_t i = 0; i < values.size(); ++i)
                values[i] = __half2float(ptr[i]);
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

Tensor copyTensorToCpu(const Tensor& tensor, Stream& stream) {
    Tensor cpuTensor = tensor.clone(cpuPlacement);
    cpuTensor.copyFromAsync(tensor, stream);
    Event copied = stream.putEvent();
    copied.synchronize();
    return cpuTensor;
}

void expectAllClose(
    const vector<float>& actual, const vector<float>& expected, float atol = 2e-4f, float rtol = 2e-4f, const string& paramName = "") {
    ASSERT_EQ(actual.size(), expected.size());
    for (uint64_t i = 0; i < actual.size(); ++i) {
        const float diff = fabs(actual[i] - expected[i]);
        const float tol = atol + rtol * fabs(expected[i]);
        EXPECT_LE(diff, tol) << paramName << " mismatch at index " << i << ": actual=" << actual[i] << ", expected=" << expected[i];
    }
}

vector<float> randomFloatVector(mt19937& rng, uint64_t size, float low, float high) {
    uniform_real_distribution<float> dist(low, high);
    vector<float> values(size);
    for (float& value : values)
        value = dist(rng);
    return values;
}

void setParameterTensor(shared_ptr<PhysicalParameter> parameter, const vector<float>& values, Stream& stream) {
    ASSERT_NE(parameter, nullptr);
    ASSERT_TRUE(parameter->getStorage().has_value());
    Tensor deviceTensor = parameter->getStorage().value();
    Tensor cpuTensor = deviceTensor.clone(cpuPlacement);
    writeCpuTensor(cpuTensor, values);
    deviceTensor.copyFromAsync(cpuTensor, stream);
}

void compileAndInitialize(NetworkInput& ni, BatchNormalization& bn, NetworkOutput& no) {
    ni.compile();
    bn.compile();
    no.compile();
    ni.initialize();
    bn.initialize();
    no.initialize();
}

vector<float> adamFirstMomentReference(const vector<float>& rawGradient, uint64_t batchSize, float lossScalingFactor, float beta1) {
    const float scale = 1.0f / (static_cast<float>(batchSize) * lossScalingFactor);
    vector<float> m(rawGradient.size(), 0.0f);
    for (uint64_t i = 0; i < rawGradient.size(); ++i)
        m[i] = (1.0f - beta1) * (rawGradient[i] * scale);
    return m;
}

vector<float> adamFirstVelocityReference(const vector<float>& rawGradient, uint64_t batchSize, float lossScalingFactor, float beta2) {
    const float scale = 1.0f / (static_cast<float>(batchSize) * lossScalingFactor);
    vector<float> v(rawGradient.size(), 0.0f);
    for (uint64_t i = 0; i < rawGradient.size(); ++i) {
        const float g = rawGradient[i] * scale;
        v[i] = (1.0f - beta2) * g * g;
    }
    return v;
}

vector<float> adamFirstUpdatedWeightsReference(const vector<float>& initialWeights,
                                               const vector<float>& rawGradient,
                                               uint64_t batchSize,
                                               float lossScalingFactor,
                                               float alpha,
                                               float beta1,
                                               float beta2,
                                               float epsilon) {
    const double alphaT = static_cast<double>(alpha) * sqrt(1.0 - static_cast<double>(beta2)) / (1.0 - static_cast<double>(beta1));
    const float scale = 1.0f / (static_cast<float>(batchSize) * lossScalingFactor);
    vector<float> updated(initialWeights.size(), 0.0f);
    for (uint64_t i = 0; i < initialWeights.size(); ++i) {
        const float g = rawGradient[i] * scale;
        const float m = (1.0f - beta1) * g;
        const float v = (1.0f - beta2) * g * g;
        updated[i] = initialWeights[i] - static_cast<float>(alphaT) * m / (sqrt(v) + epsilon);
    }
    return updated;
}

struct BatchNormForwardReference {
    vector<float> featureOut;
    vector<float> batchMean;
    vector<float> batchVariance;
    vector<float> runningMeanAfter;
    vector<float> runningVarianceAfter;
    vector<float> xhat;
};

struct BatchNormBackwardReference {
    vector<float> errorOut;
    vector<float> weightsGrad;
    vector<float> biasesGrad;
};

struct BatchNormDirectBackwardReference {
    vector<float> featureOut;
    vector<float> runningMeanAfter;
    vector<float> runningVarianceAfter;
    vector<float> errorOut;
    vector<float> weightsGrad;
    vector<float> biasesGrad;
    vector<float> weightsM;
    vector<float> weightsV;
    vector<float> weightsAfter;
    vector<float> biasesM;
    vector<float> biasesV;
    vector<float> biasesAfter;
};

BatchNormForwardReference batchNormForwardTrainingReference(const vector<float>& inputValues,
                                                            const vector<float>& weightValues,
                                                            const vector<float>& biasValues,
                                                            const vector<float>& runningMeanBefore,
                                                            const vector<float>& runningVarianceBefore,
                                                            uint64_t batchSize,
                                                            uint64_t numChannels,
                                                            uint64_t height,
                                                            uint64_t width,
                                                            double exponentialRunningAverageFactor,
                                                            double epsilon) {
    const uint64_t reduceCount = batchSize * height * width;

    BatchNormForwardReference ref;
    ref.featureOut.resize(inputValues.size(), 0.0f);
    ref.batchMean.resize(numChannels, 0.0f);
    ref.batchVariance.resize(numChannels, 0.0f);
    ref.runningMeanAfter.resize(numChannels, 0.0f);
    ref.runningVarianceAfter.resize(numChannels, 0.0f);
    ref.xhat.resize(inputValues.size(), 0.0f);

    for (uint64_t c = 0; c < numChannels; ++c) {
        double mean = 0.0;
        for (uint64_t n = 0; n < batchSize; ++n) {
            for (uint64_t h = 0; h < height; ++h) {
                for (uint64_t w = 0; w < width; ++w) {
                    mean += inputValues[bnIndex(n, c, h, w, numChannels, height, width)];
                }
            }
        }
        mean /= static_cast<double>(reduceCount);
        ref.batchMean[c] = static_cast<float>(mean);

        double variance = 0.0;
        for (uint64_t n = 0; n < batchSize; ++n) {
            for (uint64_t h = 0; h < height; ++h) {
                for (uint64_t w = 0; w < width; ++w) {
                    const double centered = inputValues[bnIndex(n, c, h, w, numChannels, height, width)] - mean;
                    variance += centered * centered;
                }
            }
        }
        variance /= static_cast<double>(reduceCount);
        ref.batchVariance[c] = static_cast<float>(variance);

        const double invStd = 1.0 / sqrt(variance + epsilon);
        for (uint64_t n = 0; n < batchSize; ++n) {
            for (uint64_t h = 0; h < height; ++h) {
                for (uint64_t w = 0; w < width; ++w) {
                    const uint64_t idx = bnIndex(n, c, h, w, numChannels, height, width);
                    const float xhat = static_cast<float>((inputValues[idx] - mean) * invStd);
                    ref.xhat[idx] = xhat;
                    ref.featureOut[idx] = weightValues[c] * xhat + biasValues[c];
                }
            }
        }

        ref.runningMeanAfter[c] =
            static_cast<float>((1.0 - exponentialRunningAverageFactor) * runningMeanBefore[c] + exponentialRunningAverageFactor * mean);

        double varianceForRunning = variance;
        if (reduceCount > 1) {
            varianceForRunning *= static_cast<double>(reduceCount) / static_cast<double>(reduceCount - 1);
        }
        ref.runningVarianceAfter[c] = static_cast<float>((1.0 - exponentialRunningAverageFactor) * runningVarianceBefore[c] +
                                                         exponentialRunningAverageFactor * varianceForRunning);
    }

    return ref;
}

vector<float> batchNormForwardInferenceReference(const vector<float>& inputValues,
                                                 const vector<float>& weightValues,
                                                 const vector<float>& biasValues,
                                                 const vector<float>& runningMean,
                                                 const vector<float>& runningVariance,
                                                 uint64_t batchSize,
                                                 uint64_t numChannels,
                                                 uint64_t height,
                                                 uint64_t width,
                                                 double epsilon) {
    vector<float> featureOut(inputValues.size(), 0.0f);
    for (uint64_t n = 0; n < batchSize; ++n) {
        for (uint64_t c = 0; c < numChannels; ++c) {
            const double invStd = 1.0 / sqrt(static_cast<double>(runningVariance[c]) + epsilon);
            for (uint64_t h = 0; h < height; ++h) {
                for (uint64_t w = 0; w < width; ++w) {
                    const uint64_t idx = bnIndex(n, c, h, w, numChannels, height, width);
                    const float xhat = static_cast<float>((inputValues[idx] - runningMean[c]) * invStd);
                    featureOut[idx] = weightValues[c] * xhat + biasValues[c];
                }
            }
        }
    }
    return featureOut;
}

vector<float> batchNormInferenceBackwardReference(const vector<float>& errorInputValues,
                                                  const vector<float>& weightValues,
                                                  const vector<float>& runningVariance,
                                                  uint64_t batchSize,
                                                  uint64_t numChannels,
                                                  uint64_t height,
                                                  uint64_t width,
                                                  double epsilon) {
    vector<float> errorOut(errorInputValues.size(), 0.0f);
    for (uint64_t n = 0; n < batchSize; ++n) {
        for (uint64_t c = 0; c < numChannels; ++c) {
            const double inverseStandardDeviation =
                1.0 / sqrt(static_cast<double>(runningVariance[c]) + epsilon);
            for (uint64_t h = 0; h < height; ++h) {
                for (uint64_t w = 0; w < width; ++w) {
                    const uint64_t index =
                        bnIndex(n, c, h, w, numChannels, height, width);
                    errorOut[index] = static_cast<float>(
                        errorInputValues[index] * weightValues[c] *
                        inverseStandardDeviation);
                }
            }
        }
    }
    return errorOut;
}

BatchNormBackwardReference batchNormBackwardReference(const vector<float>& inputValues,
                                                      const vector<float>& errorInputValues,
                                                      const vector<float>& weightValues,
                                                      const vector<float>& batchMean,
                                                      const vector<float>& batchVariance,
                                                      uint64_t batchSize,
                                                      uint64_t numChannels,
                                                      uint64_t height,
                                                      uint64_t width,
                                                      double epsilon) {
    const uint64_t reduceCount = batchSize * height * width;

    BatchNormBackwardReference ref;
    ref.errorOut.resize(inputValues.size(), 0.0f);
    ref.weightsGrad.resize(numChannels, 0.0f);
    ref.biasesGrad.resize(numChannels, 0.0f);

    for (uint64_t c = 0; c < numChannels; ++c) {
        const double mean = batchMean[c];
        const double variance = batchVariance[c];
        const double invStd = 1.0 / sqrt(variance + epsilon);

        double sumDy = 0.0;
        double sumDyXhat = 0.0;
        for (uint64_t n = 0; n < batchSize; ++n) {
            for (uint64_t h = 0; h < height; ++h) {
                for (uint64_t w = 0; w < width; ++w) {
                    const uint64_t idx = bnIndex(n, c, h, w, numChannels, height, width);
                    const double dy = errorInputValues[idx];
                    const double xhat = (inputValues[idx] - mean) * invStd;
                    sumDy += dy;
                    sumDyXhat += dy * xhat;
                }
            }
        }

        ref.biasesGrad[c] = static_cast<float>(sumDy);
        ref.weightsGrad[c] = static_cast<float>(sumDyXhat);

        for (uint64_t n = 0; n < batchSize; ++n) {
            for (uint64_t h = 0; h < height; ++h) {
                for (uint64_t w = 0; w < width; ++w) {
                    const uint64_t idx = bnIndex(n, c, h, w, numChannels, height, width);
                    const double dy = errorInputValues[idx];
                    const double xhat = (inputValues[idx] - mean) * invStd;
                    const double dx = (static_cast<double>(weightValues[c]) * invStd / static_cast<double>(reduceCount)) *
                                      (static_cast<double>(reduceCount) * dy - sumDy - xhat * sumDyXhat);
                    ref.errorOut[idx] = static_cast<float>(dx);
                }
            }
        }
    }

    return ref;
}

BatchNormDirectBackwardReference computeBatchNormDirectBackwardReference(const vector<float>& inputValues,
                                                                         const vector<float>& weightValues,
                                                                         const vector<float>& biasValues,
                                                                         const vector<float>& runningMeanBefore,
                                                                         const vector<float>& runningVarianceBefore,
                                                                         const vector<float>& errorInputValues,
                                                                         uint64_t batchSize,
                                                                         uint64_t numChannels,
                                                                         uint64_t height,
                                                                         uint64_t width,
                                                                         double exponentialRunningAverageFactor,
                                                                         double epsilon,
                                                                         float lossScalingFactor,
                                                                         float alpha,
                                                                         float beta1,
                                                                         float beta2,
                                                                         float adamEpsilon) {
    BatchNormDirectBackwardReference ref;
    const BatchNormForwardReference forward = batchNormForwardTrainingReference(inputValues,
                                                                                weightValues,
                                                                                biasValues,
                                                                                runningMeanBefore,
                                                                                runningVarianceBefore,
                                                                                batchSize,
                                                                                numChannels,
                                                                                height,
                                                                                width,
                                                                                exponentialRunningAverageFactor,
                                                                                epsilon);
    const BatchNormBackwardReference backward = batchNormBackwardReference(inputValues,
                                                                           errorInputValues,
                                                                           weightValues,
                                                                           forward.batchMean,
                                                                           forward.batchVariance,
                                                                           batchSize,
                                                                           numChannels,
                                                                           height,
                                                                           width,
                                                                           epsilon);

    ref.featureOut = forward.featureOut;
    ref.runningMeanAfter = forward.runningMeanAfter;
    ref.runningVarianceAfter = forward.runningVarianceAfter;
    ref.errorOut = backward.errorOut;
    ref.weightsGrad = backward.weightsGrad;
    ref.biasesGrad = backward.biasesGrad;
    ref.weightsM = adamFirstMomentReference(ref.weightsGrad, batchSize, lossScalingFactor, beta1);
    ref.weightsV = adamFirstVelocityReference(ref.weightsGrad, batchSize, lossScalingFactor, beta2);
    ref.weightsAfter =
        adamFirstUpdatedWeightsReference(weightValues, ref.weightsGrad, batchSize, lossScalingFactor, alpha, beta1, beta2, adamEpsilon);
    ref.biasesM = adamFirstMomentReference(ref.biasesGrad, batchSize, lossScalingFactor, beta1);
    ref.biasesV = adamFirstVelocityReference(ref.biasesGrad, batchSize, lossScalingFactor, beta2);
    ref.biasesAfter =
        adamFirstUpdatedWeightsReference(biasValues, ref.biasesGrad, batchSize, lossScalingFactor, alpha, beta1, beta2, adamEpsilon);
    return ref;
}

float bnFeatureTolerance(DataType dataType) {
    switch (dataType) {
        case DataType::BF16:
            return 3e-2f;
        case DataType::FP16:
            return 3e-3f;
        default:
            return 3e-4f;
    }
}

float bnStatsTolerance(DataType dataType) {
    switch (dataType) {
        case DataType::BF16:
            return 1e-2f;
        case DataType::FP16:
            return 3e-3f;
        default:
            return 3e-4f;
    }
}

float bnBackwardTolerance(DataType dataType) {
    switch (dataType) {
        case DataType::BF16:
            return 4e-2f;
        case DataType::FP16:
            return 5e-3f;
        default:
            return 9e-4f;
    }
}

}  // namespace

TEST(BatchNormalization, ParameterNamesAndShapes) {
    const uint64_t batchSize = 4;
    const uint64_t numChannels = 5;
    const DataType dataType = DataType::FP32;

    TensorDescriptor featureInDescriptor(dataType, {batchSize, numChannels});
    NetworkInput ni(gpuPlacement, dataType, featureInDescriptor.getDimensions());
    BatchNormalization bn(gpuPlacement, false, 0);
    NetworkOutput no(cpuPlacement);

    bn.setOptimizer("weights", make_shared<Adam>(4000, 0.001f, 0.9f, 0.999f, 1e-7f));
    bn.setOptimizer("biases", make_shared<Adam>(4001, 0.001f, 0.9f, 0.999f, 1e-7f));

    ni.connectToNextLayer(&bn);
    bn.connectToNextLayer(&no);
    compileAndInitialize(ni, bn, no);

    ASSERT_EQ(bn.listParameters(), (vector<string>{"weights", "biases", "running_mean", "running_variance"}));
    ASSERT_TRUE(bn.getParameter("weights")->getStorage().has_value());
    ASSERT_TRUE(bn.getParameter("biases")->getStorage().has_value());
    ASSERT_TRUE(bn.getParameter("running_mean")->getStorage().has_value());
    ASSERT_TRUE(bn.getParameter("running_variance")->getStorage().has_value());

    Tensor weights = bn.getParameter("weights")->getStorage().value();
    Tensor biases = bn.getParameter("biases")->getStorage().value();
    Tensor runningMean = bn.getParameter("running_mean")->getStorage().value();
    Tensor runningVariance = bn.getParameter("running_variance")->getStorage().value();

    EXPECT_EQ(weights.getDimensions(), (vector<uint64_t>{numChannels}));
    EXPECT_EQ(biases.getDimensions(), (vector<uint64_t>{numChannels}));
    EXPECT_EQ(runningMean.getDimensions(), (vector<uint64_t>{numChannels}));
    EXPECT_EQ(runningVariance.getDimensions(), (vector<uint64_t>{numChannels}));

    EXPECT_EQ(weights.getDataType(), DataType::FP32);
    EXPECT_EQ(biases.getDataType(), DataType::FP32);
    EXPECT_EQ(runningMean.getDataType(), DataType::FP32);
    EXPECT_EQ(runningVariance.getDataType(), DataType::FP32);
}

TEST(BatchNormalization, PartialTrainingBatchUsesRunningStatisticsAndOnlyBackPropagatesDx) {
    const uint64_t batchCapacity = 4;
    const uint32_t validExampleCount = 3;
    const uint64_t numChannels = 2;
    const uint64_t height = 1;
    const uint64_t width = 1;
    const float learningRate = 0.01f;

    const vector<float> inputValues = {
        1.0f, -1.0f,
        2.0f, 0.5f,
        -0.5f, 3.0f,
        100.0f, -100.0f,
    };
    const vector<float> errorInputValues = {
        0.25f, -0.5f,
        1.0f, 0.75f,
        -0.25f, 0.5f,
        0.0f, 0.0f,
    };
    const vector<float> weightValues = {1.5f, -0.75f};
    const vector<float> biasValues = {0.2f, -0.3f};
    const vector<float> runningMean = {0.4f, -0.2f};
    const vector<float> runningVariance = {1.2f, 0.8f};

    TensorDescriptor featureInDescriptor(
        DataType::FP32,
        {batchCapacity, numChannels});
    Tensor inputCpu(cpuPlacement, featureInDescriptor);
    writeCpuTensor(inputCpu, inputValues);

    NetworkInput ni(gpuPlacement, DataType::FP32, featureInDescriptor.getDimensions());
    GradientRivet beforeBatchNorm;
    BatchNormalization bn(gpuPlacement, false, 0);
    GradientRivet afterBatchNorm;
    NetworkOutput no(cpuPlacement);

    bn.setOptimizer("weights", make_shared<Sgd>(4000, learningRate, 0.0f, 0.0f, false));
    bn.setOptimizer("biases", make_shared<Sgd>(4001, learningRate, 0.0f, 0.0f, false));

    ni.connectToNextLayer(&beforeBatchNorm);
    beforeBatchNorm.connectToNextLayer(&bn);
    bn.connectToNextLayer(&afterBatchNorm);
    afterBatchNorm.connectToNextLayer(&no);

    ni.compile();
    beforeBatchNorm.compile();
    bn.compile();
    afterBatchNorm.compile();
    no.compile();
    ni.initialize();
    beforeBatchNorm.initialize();
    bn.initialize();
    afterBatchNorm.initialize();
    no.initialize();

    Stream stream = bn.getStreams().at(0);
    setParameterTensor(bn.getParameter("weights"), weightValues, stream);
    setParameterTensor(bn.getParameter("biases"), biasValues, stream);
    setParameterTensor(bn.getParameter("running_mean"), runningMean, stream);
    setParameterTensor(bn.getParameter("running_variance"), runningVariance, stream);

    ni.forward(inputCpu, false, validExampleCount);
    no.getOutputReadyEvent().synchronize();

    const vector<float> actualFeatureOut =
        readCpuTensor(no.getFeatureOutput().value());
    const vector<float> expectedFeatureOut = batchNormForwardInferenceReference(
        inputValues,
        weightValues,
        biasValues,
        runningMean,
        runningVariance,
        batchCapacity,
        numChannels,
        height,
        width,
        bn.getEpsilon());
    expectAllClose(actualFeatureOut,
                   expectedFeatureOut,
                   2e-4f,
                   2e-4f,
                   "partial featureOut");
    EXPECT_EQ(bn.getNumItemsObserved(), 0u);

    ASSERT_TRUE(bn.getErrorInputs().at(0).has_value());
    ASSERT_TRUE(bn.getErrorOutputs().at(0).has_value());
    Tensor bnErrorInput = bn.getErrorInputs().at(0).value();
    Tensor errorInputCpu = bnErrorInput.clone(cpuPlacement);
    writeCpuTensor(errorInputCpu, errorInputValues);
    bnErrorInput.copyFromAsync(errorInputCpu, stream);
    bn.backward(bnErrorInput, validExampleCount);

    const vector<float> actualErrorOut = readCpuTensor(
        copyTensorToCpu(bn.getErrorOutputs().at(0).value(), stream));
    const vector<float> expectedErrorOut = batchNormInferenceBackwardReference(
        errorInputValues,
        weightValues,
        runningVariance,
        batchCapacity,
        numChannels,
        height,
        width,
        bn.getEpsilon());
    expectAllClose(actualErrorOut,
                   expectedErrorOut,
                   2e-4f,
                   2e-4f,
                   "partial errorOut");

    const vector<float> actualWeights = readCpuTensor(copyTensorToCpu(
        bn.getParameter("weights")->getStorage().value(), stream));
    const vector<float> actualBiases = readCpuTensor(copyTensorToCpu(
        bn.getParameter("biases")->getStorage().value(), stream));
    const vector<float> actualRunningMean = readCpuTensor(copyTensorToCpu(
        bn.getParameter("running_mean")->getStorage().value(), stream));
    const vector<float> actualRunningVariance = readCpuTensor(copyTensorToCpu(
        bn.getParameter("running_variance")->getStorage().value(), stream));
    expectAllClose(actualWeights, weightValues, 2e-6f, 2e-6f, "weights");
    expectAllClose(actualBiases, biasValues, 2e-6f, 2e-6f, "biases");
    expectAllClose(actualRunningMean, runningMean, 2e-6f, 2e-6f, "runningMean");
    expectAllClose(actualRunningVariance,
                   runningVariance,
                   2e-6f,
                   2e-6f,
                   "runningVariance");
}

TEST(BatchNormalization, PartialTrainingBatchDoesNotReapplyPriorFullBatchGradient) {
    const uint64_t batchCapacity = 4;
    const uint32_t partialValidExampleCount = 3;
    const uint64_t numChannels = 2;
    const float learningRate = 0.01f;

    const vector<float> inputValues = {
        1.0f, -1.0f,
        2.0f, 0.5f,
        -0.5f, 3.0f,
        4.0f, -2.0f,
    };
    const vector<float> fullBatchErrorInputValues = {
        0.25f, 0.5f,
        1.0f, 0.75f,
        0.5f, 0.25f,
        1.5f, 1.0f,
    };
    const vector<float> partialBatchErrorInputValues = {
        2.0f, -1.0f,
        0.5f, 1.5f,
        -0.25f, 0.75f,
        0.0f, 0.0f,
    };

    TensorDescriptor featureInDescriptor(
        DataType::FP32,
        {batchCapacity, numChannels});
    Tensor inputCpu(cpuPlacement, featureInDescriptor);
    writeCpuTensor(inputCpu, inputValues);

    NetworkInput ni(gpuPlacement, DataType::FP32, featureInDescriptor.getDimensions());
    GradientRivet beforeBatchNorm;
    BatchNormalization bn(gpuPlacement, false, 0);
    GradientRivet afterBatchNorm;
    NetworkOutput no(cpuPlacement);

    bn.setOptimizer("weights", make_shared<Sgd>(4100, learningRate, 0.0f, 0.0f, false));
    bn.setOptimizer("biases", make_shared<Sgd>(4101, learningRate, 0.0f, 0.0f, false));

    ni.connectToNextLayer(&beforeBatchNorm);
    beforeBatchNorm.connectToNextLayer(&bn);
    bn.connectToNextLayer(&afterBatchNorm);
    afterBatchNorm.connectToNextLayer(&no);

    ni.compile();
    beforeBatchNorm.compile();
    bn.compile();
    afterBatchNorm.compile();
    no.compile();
    ni.initialize();
    beforeBatchNorm.initialize();
    bn.initialize();
    afterBatchNorm.initialize();
    no.initialize();

    Stream stream = bn.getStreams().at(0);
    setParameterTensor(bn.getParameter("weights"), {1.5f, -0.75f}, stream);
    setParameterTensor(bn.getParameter("biases"), {0.2f, -0.3f}, stream);
    setParameterTensor(bn.getParameter("running_mean"), {0.4f, -0.2f}, stream);
    setParameterTensor(bn.getParameter("running_variance"), {1.2f, 0.8f}, stream);

    ni.forward(inputCpu, false, static_cast<uint32_t>(batchCapacity));
    no.getOutputReadyEvent().synchronize();
    Tensor bnErrorInput = bn.getErrorInputs().at(0).value();
    Tensor errorInputCpu = bnErrorInput.clone(cpuPlacement);
    writeCpuTensor(errorInputCpu, fullBatchErrorInputValues);
    bnErrorInput.copyFromAsync(errorInputCpu, stream);
    bn.backward(bnErrorInput, static_cast<uint32_t>(batchCapacity));
    ASSERT_TRUE(bn.getGradientUpdateStream().has_value());
    bn.getGradientUpdateStream().value().synchronize();

    const vector<float> weightsAfterFull = readCpuTensor(copyTensorToCpu(
        bn.getParameter("weights")->getStorage().value(), stream));
    const vector<float> biasesAfterFull = readCpuTensor(copyTensorToCpu(
        bn.getParameter("biases")->getStorage().value(), stream));
    const vector<float> runningMeanAfterFull = readCpuTensor(copyTensorToCpu(
        bn.getParameter("running_mean")->getStorage().value(), stream));
    const vector<float> runningVarianceAfterFull = readCpuTensor(copyTensorToCpu(
        bn.getParameter("running_variance")->getStorage().value(), stream));
    const uint64_t itemsObservedAfterFull = bn.getNumItemsObserved();

    ni.forward(inputCpu, false, partialValidExampleCount);
    no.getOutputReadyEvent().synchronize();
    writeCpuTensor(errorInputCpu, partialBatchErrorInputValues);
    bnErrorInput.copyFromAsync(errorInputCpu, stream);
    bn.backward(bnErrorInput, partialValidExampleCount);

    expectAllClose(
        readCpuTensor(copyTensorToCpu(
            bn.getParameter("weights")->getStorage().value(), stream)),
        weightsAfterFull,
        2e-6f,
        2e-6f,
        "weights after partial batch");
    expectAllClose(
        readCpuTensor(copyTensorToCpu(
            bn.getParameter("biases")->getStorage().value(), stream)),
        biasesAfterFull,
        2e-6f,
        2e-6f,
        "biases after partial batch");
    expectAllClose(
        readCpuTensor(copyTensorToCpu(
            bn.getParameter("running_mean")->getStorage().value(), stream)),
        runningMeanAfterFull,
        2e-6f,
        2e-6f,
        "running mean after partial batch");
    expectAllClose(
        readCpuTensor(copyTensorToCpu(
            bn.getParameter("running_variance")->getStorage().value(), stream)),
        runningVarianceAfterFull,
        2e-6f,
        2e-6f,
        "running variance after partial batch");
    EXPECT_EQ(bn.getNumItemsObserved(), itemsObservedAfterFull);
}

TEST(BatchNormalization, DirectForwardTrainingPerActivation2DNumerical) {
    const uint64_t batchSize = 4;
    const uint64_t numChannels = 3;
    const uint64_t height = 1;
    const uint64_t width = 1;
    const DataType dataType = DataType::FP32;

    const vector<float> inputValues = {
        1.0f,
        -2.0f,
        0.5f,
        0.0f,
        1.0f,
        -1.5f,
        2.0f,
        -1.0f,
        3.0f,
        -3.0f,
        0.5f,
        -0.25f,
    };
    const vector<float> weightValues = {1.5f, -0.75f, 0.25f};
    const vector<float> biasValues = {0.2f, -0.3f, 1.1f};
    const vector<float> runningMeanBefore = {0.4f, -0.2f, 0.7f};
    const vector<float> runningVarianceBefore = {1.2f, 0.8f, 2.5f};

    TensorDescriptor featureInDescriptor(dataType, {batchSize, numChannels});
    Tensor featureIn_h(cpuPlacement, featureInDescriptor);
    writeCpuTensor(featureIn_h, inputValues);

    NetworkInput ni(gpuPlacement, dataType, featureInDescriptor.getDimensions());
    BatchNormalization bn(gpuPlacement, false, 0);
    NetworkOutput no(cpuPlacement);

    bn.setOptimizer("weights", make_shared<Adam>(4000, 0.001f, 0.9f, 0.999f, 1e-7f));
    bn.setOptimizer("biases", make_shared<Adam>(4001, 0.001f, 0.9f, 0.999f, 1e-7f));
    ni.connectToNextLayer(&bn);
    bn.connectToNextLayer(&no);
    compileAndInitialize(ni, bn, no);

    Stream stream = bn.getStreams()[0];
    setParameterTensor(bn.getParameter("weights"), weightValues, stream);
    setParameterTensor(bn.getParameter("biases"), biasValues, stream);
    setParameterTensor(bn.getParameter("running_mean"), runningMeanBefore, stream);
    setParameterTensor(bn.getParameter("running_variance"), runningVarianceBefore, stream);

    ni.forward(featureIn_h, false, batchSize);

    Event featureOutReadyEvent = no.getOutputReadyEvent();
    featureOutReadyEvent.synchronize();

    const vector<float> actualFeatureOut = readCpuTensor(no.getFeatureOutput().value());
    const vector<float> actualRunningMean = readCpuTensor(copyTensorToCpu(bn.getParameter("running_mean")->getStorage().value(), stream));
    const vector<float> actualRunningVariance =
        readCpuTensor(copyTensorToCpu(bn.getParameter("running_variance")->getStorage().value(), stream));

    const double epsilon = bn.getEpsilon();
    const BatchNormForwardReference reference = batchNormForwardTrainingReference(inputValues,
                                                                                  weightValues,
                                                                                  biasValues,
                                                                                  runningMeanBefore,
                                                                                  runningVarianceBefore,
                                                                                  batchSize,
                                                                                  numChannels,
                                                                                  height,
                                                                                  width,
                                                                                  1.0,
                                                                                  epsilon);

    expectAllClose(actualFeatureOut, reference.featureOut, 2e-4f, 2e-4f, "featureOut");
    expectAllClose(actualRunningMean, reference.runningMeanAfter, 2e-4f, 2e-4f, "runningMean");
    expectAllClose(actualRunningVariance, reference.runningVarianceAfter, 2e-4f, 2e-4f, "runningVariance");
}

TEST(BatchNormalization, DirectForwardTrainingSpatialTwoPassesRunningStats) {
    const uint64_t batchSize = 2;
    const uint64_t numChannels = 2;
    const uint64_t height = 2;
    const uint64_t width = 3;
    const DataType dataType = DataType::FP32;

    const vector<float> inputValuesPass1 = {
        1.0f,  0.5f,   -1.0f, 2.0f, -0.5f,  0.0f,  -1.0f, 1.5f,  0.25f, 0.5f, 2.5f,  -2.0f,
        0.75f, -1.25f, 0.5f,  1.0f, -0.75f, 1.25f, 2.0f,  -0.5f, -1.5f, 0.0f, 1.25f, 0.75f,
    };
    const vector<float> inputValuesPass2 = {
        -0.75f, 1.25f, 0.5f,  -1.5f,  0.25f, 2.0f,  1.5f, -0.25f, 0.75f, -0.5f, 1.0f,   -1.25f,
        -1.0f,  0.0f,  1.25f, -0.75f, 0.5f,  1.75f, 0.5f, -1.5f,  2.25f, 1.0f,  -0.25f, -0.5f,
    };
    const vector<float> weightValues = {1.25f, -0.8f};
    const vector<float> biasValues = {-0.1f, 0.35f};
    const vector<float> runningMeanBefore = {0.2f, -0.4f};
    const vector<float> runningVarianceBefore = {1.0f, 1.7f};

    TensorDescriptor featureInDescriptor(dataType, {batchSize, height, width, numChannels});
    Tensor featureIn_h(cpuPlacement, featureInDescriptor);

    NetworkInput ni(gpuPlacement, dataType, featureInDescriptor.getDimensions());
    BatchNormalization bn(gpuPlacement, false, 0);
    NetworkOutput no(cpuPlacement);

    bn.setOptimizer("weights", make_shared<Adam>(4000, 0.001f, 0.9f, 0.999f, 1e-7f));
    bn.setOptimizer("biases", make_shared<Adam>(4001, 0.001f, 0.9f, 0.999f, 1e-7f));

    ni.connectToNextLayer(&bn);
    bn.connectToNextLayer(&no);
    compileAndInitialize(ni, bn, no);

    Stream stream = bn.getStreams()[0];
    setParameterTensor(bn.getParameter("weights"), weightValues, stream);
    setParameterTensor(bn.getParameter("biases"), biasValues, stream);
    setParameterTensor(bn.getParameter("running_mean"), runningMeanBefore, stream);
    setParameterTensor(bn.getParameter("running_variance"), runningVarianceBefore, stream);

    const double epsilon = bn.getEpsilon();

    writeCpuTensor(featureIn_h, inputValuesPass1);
    ni.forward(featureIn_h, false, batchSize);
    no.getOutputReadyEvent().synchronize();

    const vector<float> actualFeatureOutPass1 = readCpuTensor(no.getFeatureOutput().value());
    const vector<float> actualRunningMeanPass1 =
        readCpuTensor(copyTensorToCpu(bn.getParameter("running_mean")->getStorage().value(), stream));
    const vector<float> actualRunningVariancePass1 =
        readCpuTensor(copyTensorToCpu(bn.getParameter("running_variance")->getStorage().value(), stream));

    const BatchNormForwardReference refPass1 = batchNormForwardTrainingReference(inputValuesPass1,
                                                                                 weightValues,
                                                                                 biasValues,
                                                                                 runningMeanBefore,
                                                                                 runningVarianceBefore,
                                                                                 batchSize,
                                                                                 numChannels,
                                                                                 height,
                                                                                 width,
                                                                                 1.0,
                                                                                 epsilon);

    expectAllClose(actualFeatureOutPass1, refPass1.featureOut, 2e-4f, 2e-4f, "featureOut pass1");
    expectAllClose(actualRunningMeanPass1, refPass1.runningMeanAfter, 2e-4f, 2e-4f, "runningMean pass1");
    expectAllClose(actualRunningVariancePass1, refPass1.runningVarianceAfter, 2e-4f, 2e-4f, "runningVariance pass1");

    writeCpuTensor(featureIn_h, inputValuesPass2);
    ni.forward(featureIn_h, false, batchSize);
    no.getOutputReadyEvent().synchronize();

    const vector<float> actualFeatureOutPass2 = readCpuTensor(no.getFeatureOutput().value());
    const vector<float> actualRunningMeanPass2 =
        readCpuTensor(copyTensorToCpu(bn.getParameter("running_mean")->getStorage().value(), stream));
    const vector<float> actualRunningVariancePass2 =
        readCpuTensor(copyTensorToCpu(bn.getParameter("running_variance")->getStorage().value(), stream));

    const BatchNormForwardReference refPass2 = batchNormForwardTrainingReference(inputValuesPass2,
                                                                                 weightValues,
                                                                                 biasValues,
                                                                                 refPass1.runningMeanAfter,
                                                                                 refPass1.runningVarianceAfter,
                                                                                 batchSize,
                                                                                 numChannels,
                                                                                 height,
                                                                                 width,
                                                                                 0.5,
                                                                                 epsilon);

    expectAllClose(actualFeatureOutPass2, refPass2.featureOut, 2e-4f, 2e-4f, "featureOut pass2");
    expectAllClose(actualRunningMeanPass2, refPass2.runningMeanAfter, 2e-4f, 2e-4f, "runningMean pass2");
    expectAllClose(actualRunningVariancePass2, refPass2.runningVarianceAfter, 2e-4f, 2e-4f, "runningVariance pass2");
}

TEST(BatchNormalization, DirectForwardInferenceSpatialNumerical) {
    const uint64_t batchSize = 2;
    const uint64_t numChannels = 3;
    const uint64_t height = 2;
    const uint64_t width = 2;
    const DataType dataType = DataType::FP32;

    const vector<float> inputValues = {
        1.0f,   -1.0f, 0.5f,  2.0f,   -0.25f, 1.5f,  -1.5f, 0.75f, 2.5f,  -0.5f, 0.0f,  1.0f,
        -1.25f, 0.25f, 1.75f, -0.75f, 0.5f,   -2.0f, 1.0f,  0.25f, -1.0f, 0.5f,  -0.5f, 1.5f,
    };
    const vector<float> weightValues = {1.1f, -0.7f, 0.35f};
    const vector<float> biasValues = {0.15f, -0.2f, 0.8f};
    const vector<float> runningMean = {0.5f, -0.25f, 1.2f};
    const vector<float> runningVariance = {1.5f, 0.75f, 2.25f};

    TensorDescriptor featureInDescriptor(dataType, {batchSize, height, width, numChannels});
    Tensor featureIn_h(cpuPlacement, featureInDescriptor);
    writeCpuTensor(featureIn_h, inputValues);

    NetworkInput ni(gpuPlacement, dataType, featureInDescriptor.getDimensions());
    BatchNormalization bn(gpuPlacement, true, 0);
    NetworkOutput no(cpuPlacement);

    bn.setOptimizer("weights", make_shared<Adam>(4000, 0.001f, 0.9f, 0.999f, 1e-7f));
    bn.setOptimizer("biases", make_shared<Adam>(4001, 0.001f, 0.9f, 0.999f, 1e-7f));

    ni.connectToNextLayer(&bn);
    bn.connectToNextLayer(&no);
    compileAndInitialize(ni, bn, no);

    Stream stream = bn.getStreams()[0];
    setParameterTensor(bn.getParameter("weights"), weightValues, stream);
    setParameterTensor(bn.getParameter("biases"), biasValues, stream);
    setParameterTensor(bn.getParameter("running_mean"), runningMean, stream);
    setParameterTensor(bn.getParameter("running_variance"), runningVariance, stream);

    ni.forward(featureIn_h, true, batchSize);
    no.getOutputReadyEvent().synchronize();

    const vector<float> actualFeatureOut = readCpuTensor(no.getFeatureOutput().value());
    const vector<float> actualRunningMean = readCpuTensor(copyTensorToCpu(bn.getParameter("running_mean")->getStorage().value(), stream));
    const vector<float> actualRunningVariance =
        readCpuTensor(copyTensorToCpu(bn.getParameter("running_variance")->getStorage().value(), stream));

    const vector<float> expectedFeatureOut = batchNormForwardInferenceReference(
        inputValues, weightValues, biasValues, runningMean, runningVariance, batchSize, numChannels, height, width, bn.getEpsilon());

    expectAllClose(actualFeatureOut, expectedFeatureOut, 2e-4f, 2e-4f, "featureOut");
    expectAllClose(actualRunningMean, runningMean, 2e-6f, 2e-6f, "runningMean");
    expectAllClose(actualRunningVariance, runningVariance, 2e-6f, 2e-6f, "runningVariance");
}


TEST(BatchNormalization, ValidationUsesRunningStatisticsWithoutUpdatingState) {
    const uint64_t batchSize = 2;
    const uint64_t numChannels = 2;
    const vector<float> inputValues = {
        1.0f, -1.0f,
        2.0f, 0.5f,
    };
    const vector<float> weightValues = {1.5f, -0.75f};
    const vector<float> biasValues = {0.2f, -0.3f};
    const vector<float> runningMean = {0.4f, -0.2f};
    const vector<float> runningVariance = {1.2f, 0.8f};

    TensorDescriptor featureInDescriptor(
        DataType::FP32,
        {batchSize, numChannels});
    Tensor featureInCpu(cpuPlacement, featureInDescriptor);
    writeCpuTensor(featureInCpu, inputValues);

    NetworkInput ni(gpuPlacement, DataType::FP32, featureInDescriptor.getDimensions());
    BatchNormalization bn(gpuPlacement, false, 7);
    NetworkOutput no(cpuPlacement);
    bn.setOptimizer("weights", make_shared<Sgd>(4200, 0.01f, 0.0f, 0.0f, false));
    bn.setOptimizer("biases", make_shared<Sgd>(4201, 0.01f, 0.0f, 0.0f, false));
    ni.connectToNextLayer(&bn);
    bn.connectToNextLayer(&no);
    compileAndInitialize(ni, bn, no);

    Stream stream = bn.getStreams().at(0);
    setParameterTensor(bn.getParameter("weights"), weightValues, stream);
    setParameterTensor(bn.getParameter("biases"), biasValues, stream);
    setParameterTensor(bn.getParameter("running_mean"), runningMean, stream);
    setParameterTensor(bn.getParameter("running_variance"), runningVariance, stream);

    ni.forward(featureInCpu, true, static_cast<uint32_t>(batchSize));
    no.getOutputReadyEvent().synchronize();

    expectAllClose(
        readCpuTensor(no.getFeatureOutput().value()),
        batchNormForwardInferenceReference(
            inputValues,
            weightValues,
            biasValues,
            runningMean,
            runningVariance,
            batchSize,
            numChannels,
            1,
            1,
            bn.getEpsilon()),
        2e-4f,
        2e-4f,
        "validation featureOut");
    expectAllClose(
        readCpuTensor(copyTensorToCpu(
            bn.getParameter("running_mean")->getStorage().value(), stream)),
        runningMean,
        2e-6f,
        2e-6f,
        "validation running mean");
    expectAllClose(
        readCpuTensor(copyTensorToCpu(
            bn.getParameter("running_variance")->getStorage().value(), stream)),
        runningVariance,
        2e-6f,
        2e-6f,
        "validation running variance");
    EXPECT_EQ(bn.getNumItemsObserved(), 7u);
}

TEST(BatchNormalization, DirectForwardTrainingSpatial5DNumerical) {
    const uint64_t batchSize = 2;
    const uint64_t numChannels = 3;
    const uint64_t depth = 2;
    const uint64_t height = 2;
    const uint64_t width = 3;
    const uint64_t collapsedHeight = depth * height;
    const DataType dataType = DataType::FP32;

    mt19937 rng(9091);
    const vector<float> inputValues = randomFloatVector(rng, batchSize * numChannels * depth * height * width, -1.25f, 1.25f);
    const vector<float> weightValues = randomFloatVector(rng, numChannels, 0.5f, 1.5f);
    const vector<float> biasValues = randomFloatVector(rng, numChannels, -0.4f, 0.4f);
    const vector<float> runningMeanBefore = randomFloatVector(rng, numChannels, -0.3f, 0.3f);
    const vector<float> runningVarianceBefore = randomFloatVector(rng, numChannels, 0.8f, 2.0f);

    TensorDescriptor featureInDescriptor(dataType, {batchSize, depth, height, width, numChannels});
    Tensor featureIn_h(cpuPlacement, featureInDescriptor);
    writeCpuTensor(featureIn_h, inputValues);

    NetworkInput ni(gpuPlacement, dataType, featureInDescriptor.getDimensions());
    BatchNormalization bn(gpuPlacement, false, 0);
    NetworkOutput no(cpuPlacement);

    bn.setOptimizer("weights", make_shared<Adam>(4000, 0.001f, 0.9f, 0.999f, 1e-7f));
    bn.setOptimizer("biases", make_shared<Adam>(4001, 0.001f, 0.9f, 0.999f, 1e-7f));

    ni.connectToNextLayer(&bn);
    bn.connectToNextLayer(&no);
    compileAndInitialize(ni, bn, no);

    ASSERT_EQ(bn.getParameter("weights")->getStorage().value().getDimensions(), (vector<uint64_t>{numChannels}));
    ASSERT_EQ(bn.getParameter("biases")->getStorage().value().getDimensions(), (vector<uint64_t>{numChannels}));

    Stream stream = bn.getStreams()[0];
    setParameterTensor(bn.getParameter("weights"), weightValues, stream);
    setParameterTensor(bn.getParameter("biases"), biasValues, stream);
    setParameterTensor(bn.getParameter("running_mean"), runningMeanBefore, stream);
    setParameterTensor(bn.getParameter("running_variance"), runningVarianceBefore, stream);

    ni.forward(featureIn_h, false, batchSize);
    no.getOutputReadyEvent().synchronize();

    const vector<float> actualFeatureOut = readCpuTensor(no.getFeatureOutput().value());
    const vector<float> actualRunningMean = readCpuTensor(copyTensorToCpu(bn.getParameter("running_mean")->getStorage().value(), stream));
    const vector<float> actualRunningVariance =
        readCpuTensor(copyTensorToCpu(bn.getParameter("running_variance")->getStorage().value(), stream));

    const BatchNormForwardReference reference = batchNormForwardTrainingReference(inputValues,
                                                                                  weightValues,
                                                                                  biasValues,
                                                                                  runningMeanBefore,
                                                                                  runningVarianceBefore,
                                                                                  batchSize,
                                                                                  numChannels,
                                                                                  collapsedHeight,
                                                                                  width,
                                                                                  1.0,
                                                                                  bn.getEpsilon());

    expectAllClose(actualFeatureOut, reference.featureOut, 3e-4f, 3e-4f, "featureOut5d");
    expectAllClose(actualRunningMean, reference.runningMeanAfter, 3e-4f, 3e-4f, "runningMean5d");
    expectAllClose(actualRunningVariance, reference.runningVarianceAfter, 3e-4f, 3e-4f, "runningVariance5d");
}

TEST(BatchNormalization, DirectBackwardSpatial5DNumerical) {
    const uint64_t batchSize = 2;
    const uint64_t numChannels = 2;
    const uint64_t depth = 2;
    const uint64_t height = 2;
    const uint64_t width = 3;
    const uint64_t collapsedHeight = depth * height;
    const DataType dataType = DataType::FP32;

    mt19937 rng(9092);
    const vector<float> inputValues = randomFloatVector(rng, batchSize * numChannels * depth * height * width, -1.0f, 1.0f);
    const vector<float> weightValues = randomFloatVector(rng, numChannels, -0.6f, 0.6f);
    const vector<float> biasValues = randomFloatVector(rng, numChannels, -0.4f, 0.4f);
    const vector<float> runningMeanBefore = randomFloatVector(rng, numChannels, -0.5f, 0.5f);
    const vector<float> runningVarianceBefore = randomFloatVector(rng, numChannels, 0.5f, 2.0f);
    const vector<float> errorInputValues = randomFloatVector(rng, batchSize * numChannels * depth * height * width, -0.75f, 0.75f);

    TensorDescriptor featureInDescriptor(dataType, {batchSize, depth, height, width, numChannels});
    Tensor featureIn_h(cpuPlacement, featureInDescriptor);
    writeCpuTensor(featureIn_h, inputValues);

    NetworkInput ni(gpuPlacement, dataType, featureInDescriptor.getDimensions());
    GradientRivet gr1, gr2;
    BatchNormalization bn(gpuPlacement, false, 0);
    NetworkOutput no(cpuPlacement);

    shared_ptr<Adam> adamWeights = make_shared<Adam>(5100, 0.001f, 0.9f, 0.999f, 1e-7f);
    shared_ptr<Adam> adamBiases = make_shared<Adam>(5101, 0.001f, 0.9f, 0.999f, 1e-7f);
    bn.setOptimizer("weights", adamWeights);
    bn.setOptimizer("biases", adamBiases);

    ni.connectToNextLayer(&gr1);
    gr1.connectToNextLayer(&bn);
    bn.connectToNextLayer(&gr2);
    gr2.connectToNextLayer(&no);

    ni.compile();
    gr1.compile();
    bn.compile();
    gr2.compile();
    no.compile();
    ni.initialize();
    gr1.initialize();
    bn.initialize();
    gr2.initialize();
    no.initialize();

    Stream stream = bn.getStreams()[0];
    setParameterTensor(bn.getParameter("weights"), weightValues, stream);
    setParameterTensor(bn.getParameter("biases"), biasValues, stream);
    setParameterTensor(bn.getParameter("running_mean"), runningMeanBefore, stream);
    setParameterTensor(bn.getParameter("running_variance"), runningVarianceBefore, stream);

    ni.forward(featureIn_h, false, batchSize);
    no.getOutputReadyEvent().synchronize();

    ASSERT_GT(bn.getErrorInputs().size(), 0);
    ASSERT_TRUE(bn.getErrorInputs()[0].has_value());
    ASSERT_GT(bn.getErrorOutputs().size(), 0);
    ASSERT_TRUE(bn.getErrorOutputs()[0].has_value());
    ASSERT_TRUE(bn.getGradientUpdateStream().has_value());

    Tensor bnErrorInput = bn.getErrorInputs()[0].value();
    Tensor bnErrorOutput = bn.getErrorOutputs()[0].value();
    Stream gradientUpdateStream = bn.getGradientUpdateStream().value();

    Tensor bnErrorInput_h = bnErrorInput.clone(cpuPlacement);
    writeCpuTensor(bnErrorInput_h, errorInputValues);
    bnErrorInput.copyFromAsync(bnErrorInput_h, stream);
    bn.backward(bnErrorInput, batchSize);

    Tensor bnErrorOutput_h = copyTensorToCpu(bnErrorOutput, gradientUpdateStream);
    ASSERT_TRUE(adamWeights->getWeightsGradient().has_value());
    ASSERT_TRUE(adamBiases->getWeightsGradient().has_value());
    Tensor weightsGrad_h = copyTensorToCpu(adamWeights->getWeightsGradient().value(), gradientUpdateStream);
    Tensor biasesGrad_h = copyTensorToCpu(adamBiases->getWeightsGradient().value(), gradientUpdateStream);
    Tensor weightsAfter_h = copyTensorToCpu(bn.getParameter("weights")->getStorage().value(), gradientUpdateStream);
    Tensor biasesAfter_h = copyTensorToCpu(bn.getParameter("biases")->getStorage().value(), gradientUpdateStream);
    Tensor weightsM_h = copyTensorToCpu(adamWeights->getOptimizerParameterTensor("m"), gradientUpdateStream);
    Tensor weightsV_h = copyTensorToCpu(adamWeights->getOptimizerParameterTensor("v"), gradientUpdateStream);
    Tensor biasesM_h = copyTensorToCpu(adamBiases->getOptimizerParameterTensor("m"), gradientUpdateStream);
    Tensor biasesV_h = copyTensorToCpu(adamBiases->getOptimizerParameterTensor("v"), gradientUpdateStream);

    const vector<float> actualErrorOut = readCpuTensor(bnErrorOutput_h);
    const vector<float> actualWeightsGrad = readCpuTensor(weightsGrad_h);
    const vector<float> actualBiasesGrad = readCpuTensor(biasesGrad_h);
    const vector<float> actualWeightsAfter = readCpuTensor(weightsAfter_h);
    const vector<float> actualBiasesAfter = readCpuTensor(biasesAfter_h);
    const vector<float> actualWeightsM = readCpuTensor(weightsM_h);
    const vector<float> actualWeightsV = readCpuTensor(weightsV_h);
    const vector<float> actualBiasesM = readCpuTensor(biasesM_h);
    const vector<float> actualBiasesV = readCpuTensor(biasesV_h);

    const float lossScalingFactor = Loss::getLossScalingFactor();
    const BatchNormDirectBackwardReference reference = computeBatchNormDirectBackwardReference(inputValues,
                                                                                               weightValues,
                                                                                               biasValues,
                                                                                               runningMeanBefore,
                                                                                               runningVarianceBefore,
                                                                                               errorInputValues,
                                                                                               batchSize,
                                                                                               numChannels,
                                                                                               collapsedHeight,
                                                                                               width,
                                                                                               1.0,
                                                                                               bn.getEpsilon(),
                                                                                               lossScalingFactor,
                                                                                               0.001f,
                                                                                               0.9f,
                                                                                               0.999f,
                                                                                               1e-7f);

    expectAllClose(actualErrorOut, reference.errorOut, 8e-4f, 8e-4f, "errorOut5d");
    expectAllClose(actualWeightsGrad, reference.weightsGrad, 8e-4f, 8e-4f, "weightsGrad5d");
    expectAllClose(actualBiasesGrad, reference.biasesGrad, 8e-4f, 8e-4f, "biasesGrad5d");
    expectAllClose(actualWeightsM, reference.weightsM, 8e-4f, 8e-4f, "weightsM5d");
    expectAllClose(actualWeightsV, reference.weightsV, 8e-4f, 8e-4f, "weightsV5d");
    expectAllClose(actualBiasesM, reference.biasesM, 8e-4f, 8e-4f, "biasesM5d");
    expectAllClose(actualBiasesV, reference.biasesV, 8e-4f, 8e-4f, "biasesV5d");
    expectAllClose(actualWeightsAfter, reference.weightsAfter, 8e-4f, 8e-4f, "weightsAfter5d");
    expectAllClose(actualBiasesAfter, reference.biasesAfter, 8e-4f, 8e-4f, "biasesAfter5d");
}

TEST(BatchNormalization, DirectBackwardSpatialNumerical) {
    const uint64_t batchSize = 3;
    const uint64_t numChannels = 2;
    const uint64_t height = 2;
    const uint64_t width = 2;
    const DataType dataType = DataType::FP32;

    mt19937 rng(7777);
    const vector<float> inputValues = randomFloatVector(rng, batchSize * numChannels * height * width, -1.25f, 1.25f);
    const vector<float> weightValues = randomFloatVector(rng, numChannels, -0.75f, 0.75f);
    const vector<float> biasValues = randomFloatVector(rng, numChannels, -0.5f, 0.5f);
    const vector<float> runningMeanBefore = randomFloatVector(rng, numChannels, -0.5f, 0.5f);
    const vector<float> runningVarianceBefore = randomFloatVector(rng, numChannels, 0.5f, 2.0f);
    const vector<float> errorInputValues = randomFloatVector(rng, batchSize * numChannels * height * width, -0.8f, 0.8f);

    TensorDescriptor featureInDescriptor(dataType, {batchSize, height, width, numChannels});
    Tensor featureIn_h(cpuPlacement, featureInDescriptor);
    writeCpuTensor(featureIn_h, inputValues);

    NetworkInput ni(gpuPlacement, dataType, featureInDescriptor.getDimensions());
    GradientRivet gr1, gr2;
    BatchNormalization bn(gpuPlacement, false, 0);
    NetworkOutput no(cpuPlacement);

    shared_ptr<Adam> adamWeights = make_shared<Adam>(4000, 0.001f, 0.9f, 0.999f, 1e-7f);
    shared_ptr<Adam> adamBiases = make_shared<Adam>(4001, 0.001f, 0.9f, 0.999f, 1e-7f);
    bn.setOptimizer("weights", adamWeights);
    bn.setOptimizer("biases", adamBiases);

    ni.connectToNextLayer(&gr1);
    gr1.connectToNextLayer(&bn);
    bn.connectToNextLayer(&gr2);
    gr2.connectToNextLayer(&no);

    ni.compile();
    gr1.compile();
    bn.compile();
    gr2.compile();
    no.compile();
    ni.initialize();
    gr1.initialize();
    bn.initialize();
    gr2.initialize();
    no.initialize();

    Stream stream = bn.getStreams()[0];
    setParameterTensor(bn.getParameter("weights"), weightValues, stream);
    setParameterTensor(bn.getParameter("biases"), biasValues, stream);
    setParameterTensor(bn.getParameter("running_mean"), runningMeanBefore, stream);
    setParameterTensor(bn.getParameter("running_variance"), runningVarianceBefore, stream);

    ni.forward(featureIn_h, false, batchSize);
    no.getOutputReadyEvent().synchronize();

    const vector<float> actualFeatureOut = readCpuTensor(no.getFeatureOutput().value());
    const vector<float> actualRunningMean = readCpuTensor(copyTensorToCpu(bn.getParameter("running_mean")->getStorage().value(), stream));
    const vector<float> actualRunningVariance =
        readCpuTensor(copyTensorToCpu(bn.getParameter("running_variance")->getStorage().value(), stream));

    ASSERT_GT(bn.getErrorInputs().size(), 0);
    ASSERT_TRUE(bn.getErrorInputs()[0].has_value());
    ASSERT_GT(bn.getErrorOutputs().size(), 0);
    ASSERT_TRUE(bn.getErrorOutputs()[0].has_value());
    ASSERT_TRUE(bn.getGradientUpdateStream().has_value());

    Tensor bnErrorInput = bn.getErrorInputs()[0].value();
    Tensor bnErrorOutput = bn.getErrorOutputs()[0].value();
    Stream gradientUpdateStream = bn.getGradientUpdateStream().value();

    Tensor bnErrorInput_h = bnErrorInput.clone(cpuPlacement);
    writeCpuTensor(bnErrorInput_h, errorInputValues);
    bnErrorInput.copyFromAsync(bnErrorInput_h, stream);
    bn.backward(bnErrorInput, batchSize);

    Tensor bnErrorOutput_h = copyTensorToCpu(bnErrorOutput, gradientUpdateStream);
    ASSERT_TRUE(adamWeights->getWeightsGradient().has_value());
    ASSERT_TRUE(adamBiases->getWeightsGradient().has_value());
    Tensor weightsGrad_h = copyTensorToCpu(adamWeights->getWeightsGradient().value(), gradientUpdateStream);
    Tensor biasesGrad_h = copyTensorToCpu(adamBiases->getWeightsGradient().value(), gradientUpdateStream);
    Tensor weightsAfter_h = copyTensorToCpu(bn.getParameter("weights")->getStorage().value(), gradientUpdateStream);
    Tensor biasesAfter_h = copyTensorToCpu(bn.getParameter("biases")->getStorage().value(), gradientUpdateStream);
    Tensor weightsM_h = copyTensorToCpu(adamWeights->getOptimizerParameterTensor("m"), gradientUpdateStream);
    Tensor weightsV_h = copyTensorToCpu(adamWeights->getOptimizerParameterTensor("v"), gradientUpdateStream);
    Tensor biasesM_h = copyTensorToCpu(adamBiases->getOptimizerParameterTensor("m"), gradientUpdateStream);
    Tensor biasesV_h = copyTensorToCpu(adamBiases->getOptimizerParameterTensor("v"), gradientUpdateStream);

    const vector<float> actualErrorOut = readCpuTensor(bnErrorOutput_h);
    const vector<float> actualWeightsGrad = readCpuTensor(weightsGrad_h);
    const vector<float> actualBiasesGrad = readCpuTensor(biasesGrad_h);
    const vector<float> actualWeightsAfter = readCpuTensor(weightsAfter_h);
    const vector<float> actualBiasesAfter = readCpuTensor(biasesAfter_h);
    const vector<float> actualWeightsM = readCpuTensor(weightsM_h);
    const vector<float> actualWeightsV = readCpuTensor(weightsV_h);
    const vector<float> actualBiasesM = readCpuTensor(biasesM_h);
    const vector<float> actualBiasesV = readCpuTensor(biasesV_h);

    const float lossScalingFactor = Loss::getLossScalingFactor();
    const BatchNormDirectBackwardReference reference = computeBatchNormDirectBackwardReference(inputValues,
                                                                                               weightValues,
                                                                                               biasValues,
                                                                                               runningMeanBefore,
                                                                                               runningVarianceBefore,
                                                                                               errorInputValues,
                                                                                               batchSize,
                                                                                               numChannels,
                                                                                               height,
                                                                                               width,
                                                                                               1.0,
                                                                                               bn.getEpsilon(),
                                                                                               lossScalingFactor,
                                                                                               0.001f,
                                                                                               0.9f,
                                                                                               0.999f,
                                                                                               1e-7f);

    expectAllClose(actualFeatureOut, reference.featureOut, 3e-4f, 3e-4f, "featureOut");
    expectAllClose(actualRunningMean, reference.runningMeanAfter, 3e-4f, 3e-4f, "runningMean");
    expectAllClose(actualRunningVariance, reference.runningVarianceAfter, 3e-4f, 3e-4f, "runningVariance");
    expectAllClose(actualErrorOut, reference.errorOut, 7e-4f, 7e-4f, "errorOut");
    expectAllClose(actualWeightsGrad, reference.weightsGrad, 7e-4f, 7e-4f, "weightsGrad");
    expectAllClose(actualBiasesGrad, reference.biasesGrad, 7e-4f, 7e-4f, "biasesGrad");
    expectAllClose(actualWeightsM, reference.weightsM, 7e-4f, 7e-4f, "weightsM");
    expectAllClose(actualWeightsV, reference.weightsV, 7e-4f, 7e-4f, "weightsV");
    expectAllClose(actualBiasesM, reference.biasesM, 7e-4f, 7e-4f, "biasesM");
    expectAllClose(actualBiasesV, reference.biasesV, 7e-4f, 7e-4f, "biasesV");
    expectAllClose(actualWeightsAfter, reference.weightsAfter, 7e-4f, 7e-4f, "weightsAfter");
    expectAllClose(actualBiasesAfter, reference.biasesAfter, 7e-4f, 7e-4f, "biasesAfter");
}

TEST(BatchNormalization, DirectForwardTrainingSpatialRunningAverageWarmupAndClamp) {
    const uint64_t batchSize = 2;
    const uint64_t numChannels = 1;
    const uint64_t height = 1;
    const uint64_t width = 2;
    const DataType dataType = DataType::FP32;
    const double exponentialRunningAverageFactor = 0.25;

    // Each pass has 4 elements total (N * H * W = 4), so the running-variance
    // update uses the unbiased correction factor 4/3 internally.
    const vector<float> inputValuesPass1 = {1.0f, 3.0f, 1.0f, 3.0f};      // mean = 2,  var = 1
    const vector<float> inputValuesPass2 = {4.0f, 8.0f, 4.0f, 8.0f};      // mean = 6,  var = 4
    const vector<float> inputValuesPass3 = {-5.0f, -1.0f, -5.0f, -1.0f};  // mean = -3, var = 4
    const vector<float> inputValuesPass4 = {7.0f, 13.0f, 7.0f, 13.0f};    // mean = 10, var = 9
    const vector<float> inputValuesPass5 = {10.0f, 18.0f, 10.0f, 18.0f};  // mean = 14, var = 16

    const vector<float> weightValues = {1.0f};
    const vector<float> biasValues = {0.0f};
    const vector<float> runningMeanBefore = {0.5f};
    const vector<float> runningVarianceBefore = {2.0f};

    TensorDescriptor featureInDescriptor(dataType, {batchSize, height, width, numChannels});
    Tensor featureIn_h(cpuPlacement, featureInDescriptor);

    NetworkInput ni(gpuPlacement, dataType, featureInDescriptor.getDimensions());
    BatchNormalization bn(gpuPlacement, false, 0.0, exponentialRunningAverageFactor);
    NetworkOutput no(cpuPlacement);

    bn.setOptimizer("weights", make_shared<Adam>(4000, 0.001f, 0.9f, 0.999f, 1e-7f));
    bn.setOptimizer("biases", make_shared<Adam>(4001, 0.001f, 0.9f, 0.999f, 1e-7f));

    ni.connectToNextLayer(&bn);
    bn.connectToNextLayer(&no);
    compileAndInitialize(ni, bn, no);

    Stream stream = bn.getStreams()[0];
    setParameterTensor(bn.getParameter("weights"), weightValues, stream);
    setParameterTensor(bn.getParameter("biases"), biasValues, stream);
    setParameterTensor(bn.getParameter("running_mean"), runningMeanBefore, stream);
    setParameterTensor(bn.getParameter("running_variance"), runningVarianceBefore, stream);

    vector<float> expectedRunningMean = runningMeanBefore;
    vector<float> expectedRunningVariance = runningVarianceBefore;

    auto runPass = [&](const vector<float>& inputValues, double expectedFactor, const string& label) {
        writeCpuTensor(featureIn_h, inputValues);
        ni.forward(featureIn_h, false, batchSize);
        no.getOutputReadyEvent().synchronize();

        const vector<float> actualRunningMean =
            readCpuTensor(copyTensorToCpu(bn.getParameter("running_mean")->getStorage().value(), stream));
        const vector<float> actualRunningVariance =
            readCpuTensor(copyTensorToCpu(bn.getParameter("running_variance")->getStorage().value(), stream));

        const BatchNormForwardReference ref = batchNormForwardTrainingReference(inputValues,
                                                                                weightValues,
                                                                                biasValues,
                                                                                expectedRunningMean,
                                                                                expectedRunningVariance,
                                                                                batchSize,
                                                                                numChannels,
                                                                                height,
                                                                                width,
                                                                                expectedFactor,
                                                                                bn.getEpsilon());

        expectAllClose(actualRunningMean, ref.runningMeanAfter, 2e-4f, 2e-4f, "runningMean " + label);
        expectAllClose(actualRunningVariance, ref.runningVarianceAfter, 2e-4f, 2e-4f, "runningVariance " + label);

        expectedRunningMean = ref.runningMeanAfter;
        expectedRunningVariance = ref.runningVarianceAfter;
    };

    runPass(inputValuesPass1, 1.0, "pass1");
    runPass(inputValuesPass2, 0.5, "pass2");
    runPass(inputValuesPass3, 1.0 / 3.0, "pass3");
    runPass(inputValuesPass4, 0.25, "pass4");

    // Pass 5 is the important one:
    // once the warmup factor reaches the configured floor (0.25 at pass 4),
    // the implementation should keep using 0.25 rather than continuing to 1/5.
    writeCpuTensor(featureIn_h, inputValuesPass5);
    ni.forward(featureIn_h, false, batchSize);
    no.getOutputReadyEvent().synchronize();

    const vector<float> actualRunningMeanPass5 =
        readCpuTensor(copyTensorToCpu(bn.getParameter("running_mean")->getStorage().value(), stream));
    const vector<float> actualRunningVariancePass5 =
        readCpuTensor(copyTensorToCpu(bn.getParameter("running_variance")->getStorage().value(), stream));

    const BatchNormForwardReference refPass5 = batchNormForwardTrainingReference(inputValuesPass5,
                                                                                 weightValues,
                                                                                 biasValues,
                                                                                 expectedRunningMean,
                                                                                 expectedRunningVariance,
                                                                                 batchSize,
                                                                                 numChannels,
                                                                                 height,
                                                                                 width,
                                                                                 0.25,
                                                                                 bn.getEpsilon());

    expectAllClose(actualRunningMeanPass5, refPass5.runningMeanAfter, 2e-4f, 2e-4f, "runningMean pass5");
    expectAllClose(actualRunningVariancePass5, refPass5.runningVarianceAfter, 2e-4f, 2e-4f, "runningVariance pass5");

    // And explicitly show it did NOT behave like 1/5.
    const BatchNormForwardReference wrongRefPass5 = batchNormForwardTrainingReference(inputValuesPass5,
                                                                                      weightValues,
                                                                                      biasValues,
                                                                                      expectedRunningMean,
                                                                                      expectedRunningVariance,
                                                                                      batchSize,
                                                                                      numChannels,
                                                                                      height,
                                                                                      width,
                                                                                      0.2,
                                                                                      bn.getEpsilon());

    EXPECT_GT(fabs(actualRunningMeanPass5[0] - wrongRefPass5.runningMeanAfter[0]), 1e-3f);
    EXPECT_GT(fabs(actualRunningVariancePass5[0] - wrongRefPass5.runningVarianceAfter[0]), 1e-3f);
}

TEST(BatchNormalization, DirectForwardTrainingPreservesObservedCountAcrossCompileForWarmup) {
    const uint64_t batchSize = 2;
    const uint64_t numChannels = 1;
    const uint64_t height = 1;
    const uint64_t width = 2;
    const DataType dataType = DataType::FP32;
    const uint64_t itemsObservedBeforeCompile = 3;
    const double exponentialRunningAverageFactor = 0.25;

    const vector<float> inputValues = {7.0f, 13.0f, 7.0f, 13.0f};  // mean = 10, var = 9
    const vector<float> weightValues = {1.0f};
    const vector<float> biasValues = {0.0f};
    const vector<float> runningMeanBefore = {0.5f};
    const vector<float> runningVarianceBefore = {2.0f};

    TensorDescriptor featureInDescriptor(dataType, {batchSize, height, width, numChannels});
    Tensor featureIn_h(cpuPlacement, featureInDescriptor);
    writeCpuTensor(featureIn_h, inputValues);

    NetworkInput ni(gpuPlacement, dataType, featureInDescriptor.getDimensions());
    BatchNormalization bn(gpuPlacement, false, itemsObservedBeforeCompile, exponentialRunningAverageFactor);
    NetworkOutput no(cpuPlacement);

    bn.setOptimizer("weights", make_shared<Adam>(4100, 0.001f, 0.9f, 0.999f, 1e-7f));
    bn.setOptimizer("biases", make_shared<Adam>(4101, 0.001f, 0.9f, 0.999f, 1e-7f));

    ni.connectToNextLayer(&bn);
    bn.connectToNextLayer(&no);
    compileAndInitialize(ni, bn, no);

    EXPECT_EQ(bn.getNumItemsObserved(), itemsObservedBeforeCompile);

    Stream stream = bn.getStreams()[0];
    setParameterTensor(bn.getParameter("weights"), weightValues, stream);
    setParameterTensor(bn.getParameter("biases"), biasValues, stream);
    setParameterTensor(bn.getParameter("running_mean"), runningMeanBefore, stream);
    setParameterTensor(bn.getParameter("running_variance"), runningVarianceBefore, stream);

    ni.forward(featureIn_h, false, batchSize);
    no.getOutputReadyEvent().synchronize();

    EXPECT_EQ(bn.getNumItemsObserved(), itemsObservedBeforeCompile + 1);

    const vector<float> actualRunningMean = readCpuTensor(copyTensorToCpu(bn.getParameter("running_mean")->getStorage().value(), stream));
    const vector<float> actualRunningVariance =
        readCpuTensor(copyTensorToCpu(bn.getParameter("running_variance")->getStorage().value(), stream));

    // The resumed fourth observation is exactly the transition point for factor 0.25.
    const BatchNormForwardReference expected = batchNormForwardTrainingReference(inputValues,
                                                                                 weightValues,
                                                                                 biasValues,
                                                                                 runningMeanBefore,
                                                                                 runningVarianceBefore,
                                                                                 batchSize,
                                                                                 numChannels,
                                                                                 height,
                                                                                 width,
                                                                                 0.25,
                                                                                 bn.getEpsilon());
    expectAllClose(actualRunningMean, expected.runningMeanAfter, 2e-4f, 2e-4f, "runningMean resumed pass");
    expectAllClose(actualRunningVariance, expected.runningVarianceAfter, 2e-4f, 2e-4f, "runningVariance resumed pass");

    const BatchNormForwardReference wrongIfCompileResetCount = batchNormForwardTrainingReference(inputValues,
                                                                                                  weightValues,
                                                                                                  biasValues,
                                                                                                  runningMeanBefore,
                                                                                                  runningVarianceBefore,
                                                                                                  batchSize,
                                                                                                  numChannels,
                                                                                                  height,
                                                                                                  width,
                                                                                                  1.0,
                                                                                                  bn.getEpsilon());
    EXPECT_GT(fabs(actualRunningMean[0] - wrongIfCompileResetCount.runningMeanAfter[0]), 1e-3f);
    EXPECT_GT(fabs(actualRunningVariance[0] - wrongIfCompileResetCount.runningVarianceAfter[0]), 1e-3f);
}

vector<float> sgdUpdatedWeightsReference(const vector<float>& initialWeights,
                                         const vector<float>& rawGradient,
                                         uint64_t batchSize,
                                         float lossScalingFactor,
                                         float learningRate) {
    const float scale = 1.0f / (static_cast<float>(batchSize) * lossScalingFactor);
    vector<float> updated(initialWeights.size(), 0.0f);
    for (uint64_t i = 0; i < initialWeights.size(); ++i) {
        updated[i] = initialWeights[i] - learningRate * (rawGradient[i] * scale);
    }
    return updated;
}

struct BatchNormDirectBackwardSgdReference {
    vector<float> featureOut;
    vector<float> runningMeanAfter;
    vector<float> runningVarianceAfter;
    vector<float> errorOut;
    vector<float> weightsGrad;
    vector<float> biasesGrad;
    vector<float> weightsAfter;
    vector<float> biasesAfter;
};

BatchNormDirectBackwardSgdReference computeBatchNormDirectBackwardSgdReference(const vector<float>& inputValues,
                                                                               const vector<float>& weightValues,
                                                                               const vector<float>& biasValues,
                                                                               const vector<float>& runningMeanBefore,
                                                                               const vector<float>& runningVarianceBefore,
                                                                               const vector<float>& errorInputValues,
                                                                               uint64_t batchSize,
                                                                               uint64_t numChannels,
                                                                               uint64_t height,
                                                                               uint64_t width,
                                                                               double exponentialRunningAverageFactor,
                                                                               double epsilon,
                                                                               float lossScalingFactor,
                                                                               float learningRate) {
    BatchNormDirectBackwardSgdReference ref;
    const BatchNormForwardReference forward = batchNormForwardTrainingReference(inputValues,
                                                                                weightValues,
                                                                                biasValues,
                                                                                runningMeanBefore,
                                                                                runningVarianceBefore,
                                                                                batchSize,
                                                                                numChannels,
                                                                                height,
                                                                                width,
                                                                                exponentialRunningAverageFactor,
                                                                                epsilon);
    const BatchNormBackwardReference backward = batchNormBackwardReference(inputValues,
                                                                           errorInputValues,
                                                                           weightValues,
                                                                           forward.batchMean,
                                                                           forward.batchVariance,
                                                                           batchSize,
                                                                           numChannels,
                                                                           height,
                                                                           width,
                                                                           epsilon);

    ref.featureOut = forward.featureOut;
    ref.runningMeanAfter = forward.runningMeanAfter;
    ref.runningVarianceAfter = forward.runningVarianceAfter;
    ref.errorOut = backward.errorOut;
    ref.weightsGrad = backward.weightsGrad;
    ref.biasesGrad = backward.biasesGrad;
    ref.weightsAfter = sgdUpdatedWeightsReference(weightValues, ref.weightsGrad, batchSize, lossScalingFactor, learningRate);
    ref.biasesAfter = sgdUpdatedWeightsReference(biasValues, ref.biasesGrad, batchSize, lossScalingFactor, learningRate);
    return ref;
}

TEST(BatchNormalization, DirectBackwardSpatialNumericalWithSgd) {
    const uint64_t batchSize = 3;
    const uint64_t numChannels = 2;
    const uint64_t height = 2;
    const uint64_t width = 2;
    const DataType dataType = DataType::FP32;
    const float learningRate = 0.01f;

    mt19937 rng(8888);
    const vector<float> inputValues = randomFloatVector(rng, batchSize * numChannels * height * width, -1.0f, 1.0f);
    const vector<float> weightValues = randomFloatVector(rng, numChannels, -0.6f, 0.6f);
    const vector<float> biasValues = randomFloatVector(rng, numChannels, -0.4f, 0.4f);
    const vector<float> runningMeanBefore = randomFloatVector(rng, numChannels, -0.5f, 0.5f);
    const vector<float> runningVarianceBefore = randomFloatVector(rng, numChannels, 0.5f, 2.0f);
    const vector<float> errorInputValues = randomFloatVector(rng, batchSize * numChannels * height * width, -0.75f, 0.75f);

    TensorDescriptor featureInDescriptor(dataType, {batchSize, height, width, numChannels});
    Tensor featureIn_h(cpuPlacement, featureInDescriptor);
    writeCpuTensor(featureIn_h, inputValues);

    NetworkInput ni(gpuPlacement, dataType, featureInDescriptor.getDimensions());
    GradientRivet gr1, gr2;
    BatchNormalization bn(gpuPlacement, false, 0);
    NetworkOutput no(cpuPlacement);

    shared_ptr<Sgd> sgdWeights = make_shared<Sgd>(5000, learningRate, 0.0f, 0.0f, false);
    shared_ptr<Sgd> sgdBiases = make_shared<Sgd>(5001, learningRate, 0.0f, 0.0f, false);
    bn.setOptimizer("weights", sgdWeights);
    bn.setOptimizer("biases", sgdBiases);

    ni.connectToNextLayer(&gr1);
    gr1.connectToNextLayer(&bn);
    bn.connectToNextLayer(&gr2);
    gr2.connectToNextLayer(&no);

    ni.compile();
    gr1.compile();
    bn.compile();
    gr2.compile();
    no.compile();
    ni.initialize();
    gr1.initialize();
    bn.initialize();
    gr2.initialize();
    no.initialize();

    Stream stream = bn.getStreams()[0];
    setParameterTensor(bn.getParameter("weights"), weightValues, stream);
    setParameterTensor(bn.getParameter("biases"), biasValues, stream);
    setParameterTensor(bn.getParameter("running_mean"), runningMeanBefore, stream);
    setParameterTensor(bn.getParameter("running_variance"), runningVarianceBefore, stream);

    ni.forward(featureIn_h, false, batchSize);
    no.getOutputReadyEvent().synchronize();

    const vector<float> actualFeatureOut = readCpuTensor(no.getFeatureOutput().value());
    const vector<float> actualRunningMean = readCpuTensor(copyTensorToCpu(bn.getParameter("running_mean")->getStorage().value(), stream));
    const vector<float> actualRunningVariance =
        readCpuTensor(copyTensorToCpu(bn.getParameter("running_variance")->getStorage().value(), stream));

    ASSERT_GT(bn.getErrorInputs().size(), 0);
    ASSERT_TRUE(bn.getErrorInputs()[0].has_value());
    ASSERT_GT(bn.getErrorOutputs().size(), 0);
    ASSERT_TRUE(bn.getErrorOutputs()[0].has_value());
    ASSERT_TRUE(bn.getGradientUpdateStream().has_value());

    Tensor bnErrorInput = bn.getErrorInputs()[0].value();
    Tensor bnErrorOutput = bn.getErrorOutputs()[0].value();
    Stream gradientUpdateStream = bn.getGradientUpdateStream().value();

    Tensor bnErrorInput_h = bnErrorInput.clone(cpuPlacement);
    writeCpuTensor(bnErrorInput_h, errorInputValues);
    bnErrorInput.copyFromAsync(bnErrorInput_h, stream);
    bn.backward(bnErrorInput, batchSize);

    Tensor bnErrorOutput_h = copyTensorToCpu(bnErrorOutput, gradientUpdateStream);
    ASSERT_TRUE(sgdWeights->getWeightsGradient().has_value());
    ASSERT_TRUE(sgdBiases->getWeightsGradient().has_value());
    Tensor weightsGrad_h = copyTensorToCpu(sgdWeights->getWeightsGradient().value(), gradientUpdateStream);
    Tensor biasesGrad_h = copyTensorToCpu(sgdBiases->getWeightsGradient().value(), gradientUpdateStream);
    Tensor weightsAfter_h = copyTensorToCpu(bn.getParameter("weights")->getStorage().value(), gradientUpdateStream);
    Tensor biasesAfter_h = copyTensorToCpu(bn.getParameter("biases")->getStorage().value(), gradientUpdateStream);

    const vector<float> actualErrorOut = readCpuTensor(bnErrorOutput_h);
    const vector<float> actualWeightsGrad = readCpuTensor(weightsGrad_h);
    const vector<float> actualBiasesGrad = readCpuTensor(biasesGrad_h);
    const vector<float> actualWeightsAfter = readCpuTensor(weightsAfter_h);
    const vector<float> actualBiasesAfter = readCpuTensor(biasesAfter_h);

    const float lossScalingFactor = Loss::getLossScalingFactor();
    const BatchNormDirectBackwardSgdReference reference = computeBatchNormDirectBackwardSgdReference(inputValues,
                                                                                                     weightValues,
                                                                                                     biasValues,
                                                                                                     runningMeanBefore,
                                                                                                     runningVarianceBefore,
                                                                                                     errorInputValues,
                                                                                                     batchSize,
                                                                                                     numChannels,
                                                                                                     height,
                                                                                                     width,
                                                                                                     1.0,
                                                                                                     bn.getEpsilon(),
                                                                                                     lossScalingFactor,
                                                                                                     learningRate);

    expectAllClose(actualFeatureOut, reference.featureOut, 7e-4f, 7e-4f, "featureOut");
    expectAllClose(actualRunningMean, reference.runningMeanAfter, 7e-4f, 7e-4f, "runningMean");
    expectAllClose(actualRunningVariance, reference.runningVarianceAfter, 7e-4f, 7e-4f, "runningVariance");
    expectAllClose(actualErrorOut, reference.errorOut, 9e-4f, 9e-4f, "errorOut");
    expectAllClose(actualWeightsGrad, reference.weightsGrad, 9e-4f, 9e-4f, "weightsGrad");
    expectAllClose(actualBiasesGrad, reference.biasesGrad, 9e-4f, 9e-4f, "biasesGrad");
    expectAllClose(actualWeightsAfter, reference.weightsAfter, 9e-4f, 9e-4f, "weightsAfter");
    expectAllClose(actualBiasesAfter, reference.biasesAfter, 9e-4f, 9e-4f, "biasesAfter");
}

void runBatchNormalizationParametersStayFp32ForInputType(DataType dataType) {
    const uint64_t batchSize = 4;
    const uint64_t numChannels = 5;

    TensorDescriptor featureInDescriptor(dataType, {batchSize, numChannels});
    NetworkInput ni(gpuPlacement, dataType, featureInDescriptor.getDimensions());
    BatchNormalization bn(gpuPlacement, false, 0);
    NetworkOutput no(cpuPlacement);

    bn.setOptimizer("weights", make_shared<Adam>(4000, 0.001f, 0.9f, 0.999f, 1e-7f));
    bn.setOptimizer("biases", make_shared<Adam>(4001, 0.001f, 0.9f, 0.999f, 1e-7f));

    ni.connectToNextLayer(&bn);
    bn.connectToNextLayer(&no);
    compileAndInitialize(ni, bn, no);

    ASSERT_EQ(bn.listParameters(), (vector<string>{"weights", "biases", "running_mean", "running_variance"}));

    ASSERT_TRUE(bn.getParameter("weights")->getStorage().has_value());
    ASSERT_TRUE(bn.getParameter("biases")->getStorage().has_value());
    ASSERT_TRUE(bn.getParameter("running_mean")->getStorage().has_value());
    ASSERT_TRUE(bn.getParameter("running_variance")->getStorage().has_value());

    Tensor weights = bn.getParameter("weights")->getStorage().value();
    Tensor biases = bn.getParameter("biases")->getStorage().value();
    Tensor runningMean = bn.getParameter("running_mean")->getStorage().value();
    Tensor runningVariance = bn.getParameter("running_variance")->getStorage().value();

    EXPECT_EQ(weights.getDimensions(), (vector<uint64_t>{numChannels}));
    EXPECT_EQ(biases.getDimensions(), (vector<uint64_t>{numChannels}));
    EXPECT_EQ(runningMean.getDimensions(), (vector<uint64_t>{numChannels}));
    EXPECT_EQ(runningVariance.getDimensions(), (vector<uint64_t>{numChannels}));

    EXPECT_EQ(weights.getDataType(), DataType::FP32);
    EXPECT_EQ(biases.getDataType(), DataType::FP32);
    EXPECT_EQ(runningMean.getDataType(), DataType::FP32);
    EXPECT_EQ(runningVariance.getDataType(), DataType::FP32);
}

TEST(BatchNormalization, ParametersStayFp32ForFp16Input) { runBatchNormalizationParametersStayFp32ForInputType(DataType::FP16); }

TEST(BatchNormalization, ParametersStayFp32ForBf16Input) { runBatchNormalizationParametersStayFp32ForInputType(DataType::BF16); }

void runBatchNormalizationDirectForwardTrainingSpatialNumericalForInputType(DataType dataType) {
    const uint64_t batchSize = 2;
    const uint64_t numChannels = 3;
    const uint64_t height = 2;
    const uint64_t width = 2;

    const vector<float> inputValues = {
        1.0f,   -1.0f, 0.5f,  2.0f,   -0.25f, 1.5f,  -1.5f, 0.75f, 2.5f,  -0.5f, 0.0f,  1.0f,
        -1.25f, 0.25f, 1.75f, -0.75f, 0.5f,   -2.0f, 1.0f,  0.25f, -1.0f, 0.5f,  -0.5f, 1.5f,
    };
    const vector<float> weightValues = {1.1f, -0.7f, 0.35f};
    const vector<float> biasValues = {0.15f, -0.2f, 0.8f};
    const vector<float> runningMeanBefore = {0.5f, -0.25f, 1.2f};
    const vector<float> runningVarianceBefore = {1.5f, 0.75f, 2.25f};

    TensorDescriptor featureInDescriptor(dataType, {batchSize, height, width, numChannels});
    Tensor featureIn_h(cpuPlacement, featureInDescriptor);
    writeCpuTensor(featureIn_h, inputValues);

    const vector<float> referenceInputValues = readCpuTensor(featureIn_h);

    NetworkInput ni(gpuPlacement, dataType, featureInDescriptor.getDimensions());
    BatchNormalization bn(gpuPlacement, false, 0);
    NetworkOutput no(cpuPlacement);

    bn.setOptimizer("weights", make_shared<Adam>(4000, 0.001f, 0.9f, 0.999f, 1e-7f));
    bn.setOptimizer("biases", make_shared<Adam>(4001, 0.001f, 0.9f, 0.999f, 1e-7f));

    ni.connectToNextLayer(&bn);
    bn.connectToNextLayer(&no);
    compileAndInitialize(ni, bn, no);

    Stream stream = bn.getStreams()[0];
    setParameterTensor(bn.getParameter("weights"), weightValues, stream);
    setParameterTensor(bn.getParameter("biases"), biasValues, stream);
    setParameterTensor(bn.getParameter("running_mean"), runningMeanBefore, stream);
    setParameterTensor(bn.getParameter("running_variance"), runningVarianceBefore, stream);

    ni.forward(featureIn_h, false, batchSize);
    no.getOutputReadyEvent().synchronize();

    const vector<float> actualFeatureOut = readCpuTensor(no.getFeatureOutput().value());
    const vector<float> actualRunningMean = readCpuTensor(copyTensorToCpu(bn.getParameter("running_mean")->getStorage().value(), stream));
    const vector<float> actualRunningVariance =
        readCpuTensor(copyTensorToCpu(bn.getParameter("running_variance")->getStorage().value(), stream));

    const BatchNormForwardReference reference = batchNormForwardTrainingReference(referenceInputValues,
                                                                                  weightValues,
                                                                                  biasValues,
                                                                                  runningMeanBefore,
                                                                                  runningVarianceBefore,
                                                                                  batchSize,
                                                                                  numChannels,
                                                                                  height,
                                                                                  width,
                                                                                  1.0,
                                                                                  bn.getEpsilon());

    const float featureTol = bnFeatureTolerance(dataType);
    const float statsTol = bnStatsTolerance(dataType);

    expectAllClose(actualFeatureOut, reference.featureOut, featureTol, featureTol, "featureOut");
    expectAllClose(actualRunningMean, reference.runningMeanAfter, statsTol, statsTol, "runningMean");
    expectAllClose(actualRunningVariance, reference.runningVarianceAfter, statsTol, statsTol, "runningVariance");
}

TEST(BatchNormalization, DirectForwardTrainingSpatialNumericalFp16Input) {
    runBatchNormalizationDirectForwardTrainingSpatialNumericalForInputType(DataType::FP16);
}

TEST(BatchNormalization, DirectForwardTrainingSpatialNumericalBf16Input) {
    runBatchNormalizationDirectForwardTrainingSpatialNumericalForInputType(DataType::BF16);
}

void runBatchNormalizationDirectForwardInferenceSpatialNumericalForInputType(DataType dataType) {
    const uint64_t batchSize = 2;
    const uint64_t numChannels = 3;
    const uint64_t height = 2;
    const uint64_t width = 2;

    const vector<float> inputValues = {
        0.75f,  -1.0f, 0.5f,  1.25f,  -0.25f, 1.5f,  -1.5f, 0.75f, 2.0f,  -0.5f, 0.0f,  1.0f,
        -1.25f, 0.25f, 1.75f, -0.75f, 0.5f,   -2.0f, 1.0f,  0.25f, -1.0f, 0.5f,  -0.5f, 1.5f,
    };
    const vector<float> weightValues = {1.1f, -0.7f, 0.35f};
    const vector<float> biasValues = {0.15f, -0.2f, 0.8f};
    const vector<float> runningMean = {0.5f, -0.25f, 1.2f};
    const vector<float> runningVariance = {1.5f, 0.75f, 2.25f};

    TensorDescriptor featureInDescriptor(dataType, {batchSize, height, width, numChannels});
    Tensor featureIn_h(cpuPlacement, featureInDescriptor);
    writeCpuTensor(featureIn_h, inputValues);

    const vector<float> referenceInputValues = readCpuTensor(featureIn_h);

    NetworkInput ni(gpuPlacement, dataType, featureInDescriptor.getDimensions());
    BatchNormalization bn(gpuPlacement, true, 0);
    NetworkOutput no(cpuPlacement);

    bn.setOptimizer("weights", make_shared<Adam>(4000, 0.001f, 0.9f, 0.999f, 1e-7f));
    bn.setOptimizer("biases", make_shared<Adam>(4001, 0.001f, 0.9f, 0.999f, 1e-7f));

    ni.connectToNextLayer(&bn);
    bn.connectToNextLayer(&no);
    compileAndInitialize(ni, bn, no);

    Stream stream = bn.getStreams()[0];
    setParameterTensor(bn.getParameter("weights"), weightValues, stream);
    setParameterTensor(bn.getParameter("biases"), biasValues, stream);
    setParameterTensor(bn.getParameter("running_mean"), runningMean, stream);
    setParameterTensor(bn.getParameter("running_variance"), runningVariance, stream);

    ni.forward(featureIn_h, true, batchSize);
    no.getOutputReadyEvent().synchronize();

    const vector<float> actualFeatureOut = readCpuTensor(no.getFeatureOutput().value());
    const vector<float> actualRunningMean = readCpuTensor(copyTensorToCpu(bn.getParameter("running_mean")->getStorage().value(), stream));
    const vector<float> actualRunningVariance =
        readCpuTensor(copyTensorToCpu(bn.getParameter("running_variance")->getStorage().value(), stream));

    const vector<float> expectedFeatureOut = batchNormForwardInferenceReference(referenceInputValues,
                                                                                weightValues,
                                                                                biasValues,
                                                                                runningMean,
                                                                                runningVariance,
                                                                                batchSize,
                                                                                numChannels,
                                                                                height,
                                                                                width,
                                                                                bn.getEpsilon());

    const float featureTol = bnFeatureTolerance(dataType);

    expectAllClose(actualFeatureOut, expectedFeatureOut, featureTol, featureTol, "featureOut");
    expectAllClose(actualRunningMean, runningMean, 2e-6f, 2e-6f, "runningMean");
    expectAllClose(actualRunningVariance, runningVariance, 2e-6f, 2e-6f, "runningVariance");
}

TEST(BatchNormalization, DirectForwardInferenceSpatialNumericalFp16Input) {
    runBatchNormalizationDirectForwardInferenceSpatialNumericalForInputType(DataType::FP16);
}

TEST(BatchNormalization, DirectForwardInferenceSpatialNumericalBf16Input) {
    runBatchNormalizationDirectForwardInferenceSpatialNumericalForInputType(DataType::BF16);
}

void runBatchNormalizationDirectBackwardSpatialNumericalWithSgdForInputType(DataType dataType) {
    const uint64_t batchSize = 3;
    const uint64_t numChannels = 2;
    const uint64_t height = 2;
    const uint64_t width = 2;
    const float learningRate = 0.01f;

    mt19937 rng(9999);
    const vector<float> inputValues = randomFloatVector(rng, batchSize * numChannels * height * width, -1.0f, 1.0f);
    const vector<float> weightValues = randomFloatVector(rng, numChannels, -0.6f, 0.6f);
    const vector<float> biasValues = randomFloatVector(rng, numChannels, -0.4f, 0.4f);
    const vector<float> runningMeanBefore = randomFloatVector(rng, numChannels, -0.5f, 0.5f);
    const vector<float> runningVarianceBefore = randomFloatVector(rng, numChannels, 0.5f, 2.0f);
    const vector<float> errorInputValues = randomFloatVector(rng, batchSize * numChannels * height * width, -0.75f, 0.75f);

    TensorDescriptor featureInDescriptor(dataType, {batchSize, height, width, numChannels});
    Tensor featureIn_h(cpuPlacement, featureInDescriptor);
    writeCpuTensor(featureIn_h, inputValues);

    const vector<float> referenceInputValues = readCpuTensor(featureIn_h);

    NetworkInput ni(gpuPlacement, dataType, featureInDescriptor.getDimensions());
    GradientRivet gr1, gr2;
    BatchNormalization bn(gpuPlacement, false, 0);
    NetworkOutput no(cpuPlacement);

    shared_ptr<Sgd> sgdWeights = make_shared<Sgd>(5000, learningRate, 0.0f, 0.0f, false);
    shared_ptr<Sgd> sgdBiases = make_shared<Sgd>(5001, learningRate, 0.0f, 0.0f, false);
    bn.setOptimizer("weights", sgdWeights);
    bn.setOptimizer("biases", sgdBiases);

    ni.connectToNextLayer(&gr1);
    gr1.connectToNextLayer(&bn);
    bn.connectToNextLayer(&gr2);
    gr2.connectToNextLayer(&no);

    ni.compile();
    gr1.compile();
    bn.compile();
    gr2.compile();
    no.compile();
    ni.initialize();
    gr1.initialize();
    bn.initialize();
    gr2.initialize();
    no.initialize();

    Stream stream = bn.getStreams()[0];
    setParameterTensor(bn.getParameter("weights"), weightValues, stream);
    setParameterTensor(bn.getParameter("biases"), biasValues, stream);
    setParameterTensor(bn.getParameter("running_mean"), runningMeanBefore, stream);
    setParameterTensor(bn.getParameter("running_variance"), runningVarianceBefore, stream);

    ni.forward(featureIn_h, false, batchSize);
    no.getOutputReadyEvent().synchronize();

    const vector<float> actualFeatureOut = readCpuTensor(no.getFeatureOutput().value());
    const vector<float> actualRunningMean = readCpuTensor(copyTensorToCpu(bn.getParameter("running_mean")->getStorage().value(), stream));
    const vector<float> actualRunningVariance =
        readCpuTensor(copyTensorToCpu(bn.getParameter("running_variance")->getStorage().value(), stream));

    ASSERT_GT(bn.getErrorInputs().size(), 0);
    ASSERT_TRUE(bn.getErrorInputs()[0].has_value());
    ASSERT_GT(bn.getErrorOutputs().size(), 0);
    ASSERT_TRUE(bn.getErrorOutputs()[0].has_value());
    ASSERT_TRUE(bn.getGradientUpdateStream().has_value());

    Tensor bnErrorInput = bn.getErrorInputs()[0].value();
    Tensor bnErrorOutput = bn.getErrorOutputs()[0].value();
    Stream gradientUpdateStream = bn.getGradientUpdateStream().value();

    Tensor bnErrorInput_h = bnErrorInput.clone(cpuPlacement);
    writeCpuTensor(bnErrorInput_h, errorInputValues);

    const vector<float> referenceErrorInputValues = readCpuTensor(bnErrorInput_h);

    bnErrorInput.copyFromAsync(bnErrorInput_h, stream);
    bn.backward(bnErrorInput, batchSize);

    Tensor bnErrorOutput_h = copyTensorToCpu(bnErrorOutput, gradientUpdateStream);

    ASSERT_TRUE(sgdWeights->getWeightsGradient().has_value());
    ASSERT_TRUE(sgdBiases->getWeightsGradient().has_value());

    Tensor weightsGrad_h = copyTensorToCpu(sgdWeights->getWeightsGradient().value(), gradientUpdateStream);
    Tensor biasesGrad_h = copyTensorToCpu(sgdBiases->getWeightsGradient().value(), gradientUpdateStream);
    Tensor weightsAfter_h = copyTensorToCpu(bn.getParameter("weights")->getStorage().value(), gradientUpdateStream);
    Tensor biasesAfter_h = copyTensorToCpu(bn.getParameter("biases")->getStorage().value(), gradientUpdateStream);

    const vector<float> actualErrorOut = readCpuTensor(bnErrorOutput_h);
    const vector<float> actualWeightsGrad = readCpuTensor(weightsGrad_h);
    const vector<float> actualBiasesGrad = readCpuTensor(biasesGrad_h);
    const vector<float> actualWeightsAfter = readCpuTensor(weightsAfter_h);
    const vector<float> actualBiasesAfter = readCpuTensor(biasesAfter_h);

    const float lossScalingFactor = Loss::getLossScalingFactor();
    const BatchNormDirectBackwardSgdReference reference = computeBatchNormDirectBackwardSgdReference(referenceInputValues,
                                                                                                     weightValues,
                                                                                                     biasValues,
                                                                                                     runningMeanBefore,
                                                                                                     runningVarianceBefore,
                                                                                                     referenceErrorInputValues,
                                                                                                     batchSize,
                                                                                                     numChannels,
                                                                                                     height,
                                                                                                     width,
                                                                                                     1.0,
                                                                                                     bn.getEpsilon(),
                                                                                                     lossScalingFactor,
                                                                                                     learningRate);

    const float featureTol = bnFeatureTolerance(dataType);
    const float statsTol = bnStatsTolerance(dataType);
    const float backwardTol = bnBackwardTolerance(dataType);

    expectAllClose(actualFeatureOut, reference.featureOut, featureTol, featureTol, "featureOut");
    expectAllClose(actualRunningMean, reference.runningMeanAfter, statsTol, statsTol, "runningMean");
    expectAllClose(actualRunningVariance, reference.runningVarianceAfter, statsTol, statsTol, "runningVariance");
    expectAllClose(actualErrorOut, reference.errorOut, backwardTol, backwardTol, "errorOut");
    expectAllClose(actualWeightsGrad, reference.weightsGrad, backwardTol, backwardTol, "weightsGrad");
    expectAllClose(actualBiasesGrad, reference.biasesGrad, backwardTol, backwardTol, "biasesGrad");
    expectAllClose(actualWeightsAfter, reference.weightsAfter, backwardTol, backwardTol, "weightsAfter");
    expectAllClose(actualBiasesAfter, reference.biasesAfter, backwardTol, backwardTol, "biasesAfter");
}

TEST(BatchNormalization, DirectBackwardSpatialNumericalWithSgdFp16Input) {
    runBatchNormalizationDirectBackwardSpatialNumericalWithSgdForInputType(DataType::FP16);
}

TEST(BatchNormalization, DirectBackwardSpatialNumericalWithSgdBf16Input) {
    runBatchNormalizationDirectBackwardSpatialNumericalWithSgdForInputType(DataType::BF16);
}

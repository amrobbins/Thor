// 1684: BF16 weights are stored rounded stochastically wherever the optimizer computes the new weight in FP32 (every
// built-in optimizer's update is a fused pointwise expression computing in FP32). FP16 weights stay rounded to
// nearest. SGD without momentum has no state, so these tests also cover the rounding step advancing for the weights
// alone. Every FP32 value here is exact, so the kernel must equal the host's rounding bit for bit.

#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/StochasticRound.h"

#include "cuda_bf16.h"
#include "cuda_fp16.h"
#include "gtest/gtest.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

constexpr uint64_t kRows = 8;
constexpr uint64_t kCols = 16;
constexpr uint64_t kCount = kRows * kCols;

void writeGpuTwoByte(Tensor gpuTensor, const std::vector<float>& values, Stream& stream) {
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

std::vector<float> readGpuTwoByte(const Tensor& gpuTensor, Stream& stream) {
    Tensor host = gpuTensor.clone(cpuPlacement);
    host.copyFromAsync(gpuTensor, stream);
    stream.synchronize();
    std::vector<float> values(host.getTotalNumElements());
    if (host.getDataType() == DataType::FP16) {
        const half* ptr = host.getMemPtr<half>();
        for (uint64_t i = 0; i < values.size(); ++i) values[i] = __half2float(ptr[i]);
    } else {
        EXPECT_EQ(host.getDataType(), DataType::BF16);
        const __nv_bfloat16* ptr = host.getMemPtr<__nv_bfloat16>();
        for (uint64_t i = 0; i < values.size(); ++i) values[i] = __bfloat162float(ptr[i]);
    }
    return values;
}

// Multiples of `quantum` in [-levels, levels) * quantum.
std::vector<float> gridValues(uint64_t count, uint32_t seed, float quantum, int32_t levels) {
    std::vector<float> values(count);
    uint32_t x = seed * 2654435761U + 12345U;
    for (uint64_t i = 0; i < count; ++i) {
        x = x * 1664525U + 1013904223U;
        values[i] = quantum * static_cast<float>(static_cast<int32_t>((x >> 8) % static_cast<uint32_t>(2 * levels)) - levels);
    }
    return values;
}

float bf16RoundToNearest(float x) { return __bfloat162float(__float2bfloat16(x)); }

// A plain SGD (no momentum, no learning rate decay) on 16-bit weights, with its 16-bit gradient tensor.
struct SgdOnTwoByteWeights {
    Stream stream{gpuPlacement};
    Tensor weights;
    Sgd sgd;
    Tensor gradient;

    SgdOnTwoByteWeights(uint64_t id, DataType weightsDataType, float learningRate, const std::vector<float>& initialWeights)
        : weights(gpuPlacement, TensorDescriptor(weightsDataType, {kRows, kCols})),
          sgd(id, learningRate, /*decay=*/0.0f, /*momentum=*/0.0f, /*useNesterovMomentum=*/false) {
        writeGpuTwoByte(weights, initialWeights, stream);
        sgd.compile(weights, stream);
        stream.synchronize();
        std::optional<Tensor> g = sgd.getWeightsGradient();
        EXPECT_TRUE(g.has_value());
        gradient = g.value();
        EXPECT_EQ(gradient.getDataType(), weightsDataType);
    }

    void step(const std::vector<float>& rawGradient, uint32_t batchSize) {
        writeGpuTwoByte(gradient, rawGradient, stream);
        sgd.updateWeights(batchSize);
        stream.synchronize();
    }
};

}  // namespace

// w - step * g with w multiples of 1/16 and step * g multiples of 1/256: exact in FP32, up to 11 significant bits, so
// BF16 must round. Each update's weights equal the host's stochastic rounding with that update's weights seed.
TEST(WeightsStochasticRounding, Bf16WeightsAreTheHostsStochasticRoundingOfTheExactSgdUpdate) {
    constexpr float learningRate = 0.125f;
    constexpr uint32_t batchSize = 4;
    constexpr uint32_t steps = 5;
    const float step = learningRate / (static_cast<float>(batchSize) * Loss::getLossScalingFactor());

    std::vector<float> expected = gridValues(kCount, 3, 1.0f / 16.0f, 64);
    SgdOnTwoByteWeights f(4100, DataType::BF16, learningRate, expected);

    uint64_t awayFromNearest = 0;
    for (uint32_t s = 0; s < steps; ++s) {
        ASSERT_EQ(f.sgd.getStateRoundStep(), s);
        const float seed = CustomOptimizer::weightsStochasticRoundSeed(s);
        const std::vector<float> rawGradient = gridValues(kCount, 40 + s, 1.0f / 8.0f, 128);
        for (uint64_t i = 0; i < kCount; ++i) {
            const float exact = expected[i] - step * rawGradient[i];
            expected[i] = stochasticRoundBf16(exact, seed);
            awayFromNearest += expected[i] != bf16RoundToNearest(exact) ? 1U : 0U;
        }
        f.step(rawGradient, batchSize);

        const std::vector<float> actual = readGpuTwoByte(f.weights, f.stream);
        ASSERT_EQ(actual.size(), kCount);
        for (uint64_t i = 0; i < kCount; ++i) {
            ASSERT_EQ(actual[i], expected[i]) << "step " << s << " weights at " << i;
        }
    }
    EXPECT_EQ(f.sgd.getStateRoundStep(), steps);
    EXPECT_GT(awayFromNearest, 0U) << "the data must tell stochastic rounding from rounding to nearest";
}

// Updates under half a BF16 step: rounded to nearest the weights never move; rounded stochastically they follow the
// FP32 weights on average. Weights 1 + k/128 near 1 (BF16 steps 2^-7 above 1, 2^-8 below), a step of 2^-10 and
// gradients 1 + j/8 (j = k mod 8: weights of the same value but another gradient compute different values, so they
// do not round alike from there on), 64 times: the FP32 weights fall by 1/16 to 1/8, eight to sixteen BF16 steps.
TEST(WeightsStochasticRounding, Bf16WeightsFollowUpdatesUnderHalfABf16StepOnAverage) {
    constexpr uint32_t batchSize = 4;
    constexpr uint32_t steps = 64;
    const float learningRate = std::ldexp(1.0f, -8) * Loss::getLossScalingFactor();
    const float step = learningRate / (static_cast<float>(batchSize) * Loss::getLossScalingFactor());
    ASSERT_EQ(step, std::ldexp(1.0f, -10));

    std::vector<float> initial(kCount);
    for (uint64_t k = 0; k < kCount; ++k) initial[k] = 1.0f + static_cast<float>(k) / 128.0f;
    SgdOnTwoByteWeights f(4200, DataType::BF16, learningRate, initial);

    std::vector<float> rawGradient(kCount);
    for (uint64_t k = 0; k < kCount; ++k) rawGradient[k] = 1.0f + static_cast<float>(k % 8) / 8.0f;
    std::vector<float> expected = initial;
    double meanFp32Change = 0.0;
    for (uint64_t i = 0; i < kCount; ++i) meanFp32Change -= static_cast<double>(steps) * step * rawGradient[i];
    meanFp32Change /= static_cast<double>(kCount);

    for (uint32_t s = 0; s < steps; ++s) {
        const float seed = CustomOptimizer::weightsStochasticRoundSeed(f.sgd.getStateRoundStep());
        for (uint64_t i = 0; i < kCount; ++i) {
            const float exact = expected[i] - step * rawGradient[i];
            ASSERT_EQ(bf16RoundToNearest(exact), expected[i]) << "the update must be under half a BF16 step";
            expected[i] = stochasticRoundBf16(exact, seed);
        }
        f.step(rawGradient, batchSize);
    }

    const std::vector<float> actual = readGpuTwoByte(f.weights, f.stream);
    ASSERT_EQ(actual.size(), kCount);
    double meanChange = 0.0;
    for (uint64_t i = 0; i < kCount; ++i) {
        EXPECT_EQ(actual[i], expected[i]) << "weights at " << i;
        meanChange += static_cast<double>(actual[i]) - static_cast<double>(initial[i]);
    }
    meanChange /= static_cast<double>(kCount);
    // The FP32 change averages -0.09. Each weight's rounding noise after 64 draws is a few BF16 steps (2^-7 to 2^-8);
    // over 128 weights the mean's is a few thousandths. Rounded to nearest the change would be 0.
    EXPECT_NEAR(meanChange, meanFp32Change, 1.0 / 64.0);
}

// FP16 weights are rounded to nearest as before: an update of an eighth of an FP16 step never moves them. With no
// state and no stochastically rounded weights, the rounding step does not advance.
TEST(WeightsStochasticRounding, Fp16WeightsStayRoundedToNearest) {
    constexpr uint32_t batchSize = 4;
    constexpr uint32_t steps = 16;
    const float learningRate = std::ldexp(1.0f, -11) * Loss::getLossScalingFactor();  // step 2^-13; FP16 steps 2^-10

    std::vector<float> initial(kCount);
    for (uint64_t k = 0; k < kCount; ++k) initial[k] = 1.0f + static_cast<float>(k) / 1024.0f;
    SgdOnTwoByteWeights f(4300, DataType::FP16, learningRate, initial);

    const std::vector<float> ones(kCount, 1.0f);
    for (uint32_t s = 0; s < steps; ++s) f.step(ones, batchSize);

    const std::vector<float> actual = readGpuTwoByte(f.weights, f.stream);
    ASSERT_EQ(actual.size(), kCount);
    for (uint64_t i = 0; i < kCount; ++i) {
        EXPECT_EQ(actual[i], initial[i]) << "weights at " << i;
    }
    EXPECT_EQ(f.sgd.getStateRoundStep(), 0U);
}

// A weight whose update is zero is a BF16 value already, so its rounding is exact whatever the draw.
TEST(WeightsStochasticRounding, Bf16WeightsWithAZeroUpdateStayExact) {
    constexpr uint32_t batchSize = 4;
    const std::vector<float> initial = gridValues(kCount, 7, 1.0f / 64.0f, 128);
    SgdOnTwoByteWeights f(4400, DataType::BF16, /*learningRate=*/0.5f, initial);

    const std::vector<float> zeros(kCount, 0.0f);
    for (uint32_t s = 0; s < 4; ++s) f.step(zeros, batchSize);

    const std::vector<float> actual = readGpuTwoByte(f.weights, f.stream);
    ASSERT_EQ(actual.size(), kCount);
    for (uint64_t i = 0; i < kCount; ++i) {
        EXPECT_EQ(actual[i], initial[i]) << "weights at " << i;
    }
    EXPECT_EQ(f.sgd.getStateRoundStep(), 4U);
}

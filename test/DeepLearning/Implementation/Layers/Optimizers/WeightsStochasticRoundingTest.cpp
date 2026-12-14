// Narrow weights (BF16, FP16, FP8) are an accumulating store: wherever the optimizer computes the new weight in FP32
// (every built-in optimizer's update is a fused pointwise expression computing in FP32), they are stored as Thor's
// stochastic-rounding setting says for their dtype (stochastically for BF16 and both FP8 by default, to nearest for
// FP16). SGD without momentum has no state, so these tests also cover the rounding step advancing for the weights
// alone. A custom update whose final op asks for 16-bit compute has that op moved to FP32 for the store (the last
// tests). Every FP32 value here is exact, so the kernel must equal the host's rounding bit for bit.

#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Layers/Optimizers/CustomOptimizer.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/StochasticRound.h"
#include "test/Utilities/Common/StochasticRoundingForTest.h"

#include "cuda_bf16.h"
#include "cuda_fp16.h"
#include "cuda_fp8.h"
#include "gtest/gtest.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

namespace {

TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

constexpr uint64_t kRows = 8;
constexpr uint64_t kCols = 16;
constexpr uint64_t kCount = kRows * kCols;

void writeGpuNarrow(Tensor gpuTensor, const std::vector<float>& values, Stream& stream) {
    ASSERT_EQ(gpuTensor.getTotalNumElements(), values.size());
    Tensor host(cpuPlacement, gpuTensor.getDescriptor());
    for (uint64_t i = 0; i < values.size(); ++i) {
        float stored = 0.0f;
        switch (gpuTensor.getDataType()) {
            case DataType::FP32:
                host.getMemPtr<float>()[i] = values[i];
                stored = values[i];
                break;
            case DataType::FP16:
                host.getMemPtr<half>()[i] = __float2half(values[i]);
                stored = __half2float(host.getMemPtr<half>()[i]);
                break;
            case DataType::BF16:
                host.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16(values[i]);
                stored = __bfloat162float(host.getMemPtr<__nv_bfloat16>()[i]);
                break;
            case DataType::FP8_E4M3:
                host.getMemPtr<__nv_fp8_e4m3>()[i] = __nv_fp8_e4m3(values[i]);
                stored = static_cast<float>(host.getMemPtr<__nv_fp8_e4m3>()[i]);
                break;
            case DataType::FP8_E5M2:
                host.getMemPtr<__nv_fp8_e5m2>()[i] = __nv_fp8_e5m2(values[i]);
                stored = static_cast<float>(host.getMemPtr<__nv_fp8_e5m2>()[i]);
                break;
            default:
                FAIL() << "not a narrow float";
        }
        ASSERT_EQ(stored, values[i]) << "not a " << TensorDescriptor::getElementTypeName(gpuTensor.getDataType()) << " value: " << values[i];
    }
    gpuTensor.copyFromAsync(host, stream);
    stream.synchronize();
}

std::vector<float> readGpuNarrow(const Tensor& gpuTensor, Stream& stream) {
    Tensor host = gpuTensor.clone(cpuPlacement);
    host.copyFromAsync(gpuTensor, stream);
    stream.synchronize();
    std::vector<float> values(host.getTotalNumElements());
    for (uint64_t i = 0; i < values.size(); ++i) {
        switch (host.getDataType()) {
            case DataType::FP16:
                values[i] = __half2float(host.getMemPtr<half>()[i]);
                break;
            case DataType::BF16:
                values[i] = __bfloat162float(host.getMemPtr<__nv_bfloat16>()[i]);
                break;
            case DataType::FP8_E4M3:
                values[i] = static_cast<float>(host.getMemPtr<__nv_fp8_e4m3>()[i]);
                break;
            case DataType::FP8_E5M2:
                values[i] = static_cast<float>(host.getMemPtr<__nv_fp8_e5m2>()[i]);
                break;
            default:
                ADD_FAILURE() << "not a narrow float";
        }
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

float roundToNearest(DataType dtype, float x) {
    switch (dtype) {
        case DataType::FP16:
            return __half2float(thor::rounding::toFp16(x));
        case DataType::FP8_E4M3:
            return static_cast<float>(thor::rounding::toE4m3(x));
        case DataType::FP8_E5M2:
            return static_cast<float>(thor::rounding::toE5m2(x));
        default:
            return __bfloat162float(thor::rounding::toBf16(x));
    }
}

// A plain SGD (no momentum, no learning rate decay) on narrow weights, with its gradient tensor of the same dtype.
struct SgdOnNarrowWeights {
    Stream stream{gpuPlacement};
    Tensor weights;
    Sgd sgd;
    Tensor gradient;

    SgdOnNarrowWeights(uint64_t id, DataType weightsDataType, float learningRate, const std::vector<float>& initialWeights)
        : weights(gpuPlacement, TensorDescriptor(weightsDataType, {kRows, kCols})),
          sgd(id, learningRate, /*decay=*/0.0f, /*momentum=*/0.0f, /*useNesterovMomentum=*/false) {
        writeGpuNarrow(weights, initialWeights, stream);
        sgd.compile(weights, stream);
        stream.synchronize();
        std::optional<Tensor> g = sgd.getWeightsGradient();
        EXPECT_TRUE(g.has_value());
        gradient = g.value();
        EXPECT_EQ(gradient.getDataType(), weightsDataType);
    }

    void step(const std::vector<float>& rawGradient, uint32_t batchSize) {
        writeGpuNarrow(gradient, rawGradient, stream);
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
    SgdOnNarrowWeights f(4100, DataType::BF16, learningRate, expected);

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

        const std::vector<float> actual = readGpuNarrow(f.weights, f.stream);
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
    SgdOnNarrowWeights f(4200, DataType::BF16, learningRate, initial);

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

    const std::vector<float> actual = readGpuNarrow(f.weights, f.stream);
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

// FP16 weights are rounded to nearest by default (FP16's stochastic rounding is off): an update of an eighth of an FP16
// step never moves them. With no state and no stochastically rounded weights, the rounding step does not advance.
TEST(WeightsStochasticRounding, Fp16WeightsStayRoundedToNearest) {
    constexpr uint32_t batchSize = 4;
    constexpr uint32_t steps = 16;
    const float learningRate = std::ldexp(1.0f, -11) * Loss::getLossScalingFactor();  // step 2^-13; FP16 steps 2^-10

    std::vector<float> initial(kCount);
    for (uint64_t k = 0; k < kCount; ++k) initial[k] = 1.0f + static_cast<float>(k) / 1024.0f;
    SgdOnNarrowWeights f(4300, DataType::FP16, learningRate, initial);

    const std::vector<float> ones(kCount, 1.0f);
    for (uint32_t s = 0; s < steps; ++s) f.step(ones, batchSize);

    const std::vector<float> actual = readGpuNarrow(f.weights, f.stream);
    ASSERT_EQ(actual.size(), kCount);
    for (uint64_t i = 0; i < kCount; ++i) {
        EXPECT_EQ(actual[i], initial[i]) << "weights at " << i;
    }
    EXPECT_EQ(f.sgd.getStateRoundStep(), 0U);
}

// w - step * g exact in FP32 with more significant bits than `dtype` holds: each update's weights equal the host's
// rounding of the exact value with that update's weights seed, under the setting in force when SGD was compiled.
static void expectWeightsAreTheHostsRoundingOfTheExactSgdUpdate(uint64_t id,
                                                                DataType dtype,
                                                                float learningRate,
                                                                float weightQuantum,
                                                                int32_t weightLevels,
                                                                float gradientQuantum,
                                                                int32_t gradientLevels,
                                                                bool stochastic) {
    SCOPED_TRACE(TensorDescriptor::getElementTypeName(dtype));
    constexpr uint32_t batchSize = 4;
    constexpr uint32_t steps = 5;
    const float step = learningRate / (static_cast<float>(batchSize) * Loss::getLossScalingFactor());

    std::vector<float> expected = gridValues(kCount, 3, weightQuantum, weightLevels);
    SgdOnNarrowWeights f(id, dtype, learningRate, expected);

    uint64_t awayFromNearest = 0;
    for (uint32_t s = 0; s < steps; ++s) {
        ASSERT_EQ(f.sgd.getStateRoundStep(), stochastic ? s : 0U);
        const float seed = CustomOptimizer::weightsStochasticRoundSeed(s);
        const std::vector<float> rawGradient = gridValues(kCount, 40 + s, gradientQuantum, gradientLevels);
        for (uint64_t i = 0; i < kCount; ++i) {
            const float exact = expected[i] - step * rawGradient[i];
            const float nearest = roundToNearest(dtype, exact);
            expected[i] = stochastic ? stochasticRound(dtype, exact, seed) : nearest;
            awayFromNearest += expected[i] != nearest ? 1U : 0U;
        }
        f.step(rawGradient, batchSize);

        const std::vector<float> actual = readGpuNarrow(f.weights, f.stream);
        ASSERT_EQ(actual.size(), kCount);
        for (uint64_t i = 0; i < kCount; ++i) {
            ASSERT_EQ(actual[i], expected[i]) << "step " << s << " weights at " << i;
        }
    }
    EXPECT_EQ(f.sgd.getStateRoundStep(), stochastic ? steps : 0U);
    if (stochastic) {
        EXPECT_GT(awayFromNearest, 0U) << "the data must tell stochastic rounding from rounding to nearest";
    }
}

// FP16 weights with FP16's stochastic rounding turned on: w multiples of 1/16 under 4, steps multiples of 2^-11 (up to
// 13 significant bits; FP16 holds 11).
TEST(WeightsStochasticRounding, Fp16WeightsRoundStochasticallyWhenTheSettingSaysSo) {
    const StochasticRoundingForTest set(thor::rounding::kStochasticRoundingDefault | thor::rounding::kStochasticRoundingFp16);
    expectWeightsAreTheHostsRoundingOfTheExactSgdUpdate(
        4500, DataType::FP16, std::ldexp(1.0f, -6) * Loss::getLossScalingFactor(), 1.0f / 16.0f, 64, 1.0f / 8.0f, 128, true);
}

// FP8 weights round stochastically by default. E4M3: w multiples of 1/4 under 4 (4 significant bits), gradients
// multiples of 1/2 under 8, steps multiples of 2^-6 (up to 9 bits). E5M2: w multiples of 1/4 under 2 (3 bits),
// gradients multiples of 1/2 under 4.
TEST(WeightsStochasticRounding, Fp8WeightsRoundStochasticallyByDefault) {
    const float learningRate = std::ldexp(1.0f, -3) * Loss::getLossScalingFactor();
    expectWeightsAreTheHostsRoundingOfTheExactSgdUpdate(4600, DataType::FP8_E4M3, learningRate, 0.25f, 16, 0.5f, 16, true);
    expectWeightsAreTheHostsRoundingOfTheExactSgdUpdate(4700, DataType::FP8_E5M2, learningRate, 0.25f, 8, 0.5f, 8, true);
}

// With a dtype's stochastic rounding turned off, its weights round to nearest, and with no state the rounding step
// does not advance.
TEST(WeightsStochasticRounding, WeightsRoundToNearestWhenTheSettingTurnsTheirDtypeOff) {
    const StochasticRoundingForTest set(0U);
    expectWeightsAreTheHostsRoundingOfTheExactSgdUpdate(4800, DataType::BF16, 0.125f, 1.0f / 16.0f, 64, 1.0f / 8.0f, 128, false);
    const float learningRate = std::ldexp(1.0f, -3) * Loss::getLossScalingFactor();
    expectWeightsAreTheHostsRoundingOfTheExactSgdUpdate(4900, DataType::FP8_E4M3, learningRate, 0.25f, 16, 0.5f, 16, false);
    expectWeightsAreTheHostsRoundingOfTheExactSgdUpdate(5000, DataType::FP8_E5M2, learningRate, 0.25f, 8, 0.5f, 8, false);
}

// A weight whose update is zero is a BF16 value already, so its rounding is exact whatever the draw.
TEST(WeightsStochasticRounding, Bf16WeightsWithAZeroUpdateStayExact) {
    constexpr uint32_t batchSize = 4;
    const std::vector<float> initial = gridValues(kCount, 7, 1.0f / 64.0f, 128);
    SgdOnNarrowWeights f(4400, DataType::BF16, /*learningRate=*/0.5f, initial);

    const std::vector<float> zeros(kCount, 0.0f);
    for (uint32_t s = 0; s < 4; ++s) f.step(zeros, batchSize);

    const std::vector<float> actual = readGpuNarrow(f.weights, f.stream);
    ASSERT_EQ(actual.size(), kCount);
    for (uint64_t i = 0; i < kCount; ++i) {
        EXPECT_EQ(actual[i], initial[i]) << "weights at " << i;
    }
    EXPECT_EQ(f.sgd.getStateRoundStep(), 4U);
}

namespace {

float bf16ComputeRoundToNearest(float x) { return __bfloat162float(thor::rounding::toBf16(x)); }

// A custom plain SGD on narrow weights whose ops ask for BF16 compute: w' = w - step * g, with step * g a BF16 product
// and the subtraction asking for BF16 too. The store moves the subtraction to FP32; step * g stays BF16.
struct Bf16ComputeSgdOnNarrowWeights {
    Stream stream{gpuPlacement};
    Tensor weights;
    CustomOptimizer optimizer;
    Tensor gradient;

    Bf16ComputeSgdOnNarrowWeights(uint64_t id, DataType weightsDataType, float step, const std::vector<float>& initialWeights)
        : weights(gpuPlacement, TensorDescriptor(weightsDataType, {kRows, kCols})),
          optimizer(id,
                    {},
                    [](const CustomOptimizerUpdateContext& ctx) {
                        auto stepScalar = ctx.runtimeScalar("step", DataType::FP32, DataType::FP32);
                        auto w = ctx.weights(DataType::FP32, DataType::FP32);
                        auto delta = (stepScalar * ctx.gradient()).withComputeDType(DataType::BF16);
                        return CustomOptimizerUpdateExpression{{{"weights", (w - delta).withComputeDType(DataType::BF16)}}};
                    },
                    [step](uint32_t, const std::string& prefix) { return std::unordered_map<std::string, float>{{prefix + "step", step}}; }) {
        writeGpuNarrow(weights, initialWeights, stream);
        optimizer.compile(weights, stream);
        stream.synchronize();
        std::optional<Tensor> g = optimizer.getWeightsGradient();
        EXPECT_TRUE(g.has_value());
        gradient = g.value();
    }

    void step(const std::vector<float>& rawGradient) {
        writeGpuNarrow(gradient, rawGradient, stream);
        optimizer.updateWeights(/*batchSize=*/1);
        stream.synchronize();
    }
};

// w multiples of 1/4, gradients multiples of 1/2 (both representable in `dtype`), step 2^-8: step * g is exact in
// BF16, and w - step * g, exact in FP32, has up to 11 significant bits, so BF16 would round it. Each update's weights
// equal the host's stochastic rounding of the exact FP32 value with that update's weights seed. Rounding the BF16 value
// (the subtraction left in BF16) instead differs for some elements, which the data must show.
void expectBf16ComputeWeightsAreRoundedFromTheFp32Update(uint64_t id, DataType dtype, int32_t weightLevels, int32_t gradientLevels) {
    SCOPED_TRACE(TensorDescriptor::getElementTypeName(dtype));
    constexpr uint32_t steps = 5;
    const float step = std::ldexp(1.0f, -8);

    std::vector<float> expected = gridValues(kCount, 3, 0.25f, weightLevels);
    Bf16ComputeSgdOnNarrowWeights f(id, dtype, step, expected);

    uint64_t awayFromNearest = 0;
    uint64_t awayFromTheBf16Value = 0;
    for (uint32_t s = 0; s < steps; ++s) {
        ASSERT_EQ(f.optimizer.getStateRoundStep(), s);
        const float seed = CustomOptimizer::weightsStochasticRoundSeed(s);
        const std::vector<float> rawGradient = gridValues(kCount, 40 + s, 0.5f, gradientLevels);
        for (uint64_t i = 0; i < kCount; ++i) {
            const float delta = step * rawGradient[i];
            ASSERT_EQ(bf16ComputeRoundToNearest(delta), delta) << "step * g must be exact in BF16";
            const float exact = expected[i] - delta;
            const float fromBf16 = stochasticRound(dtype, bf16ComputeRoundToNearest(exact), seed);
            expected[i] = stochasticRound(dtype, exact, seed);
            awayFromNearest += expected[i] != roundToNearest(dtype, exact) ? 1U : 0U;
            awayFromTheBf16Value += expected[i] != fromBf16 ? 1U : 0U;
        }
        f.step(rawGradient);

        const std::vector<float> actual = readGpuNarrow(f.weights, f.stream);
        ASSERT_EQ(actual.size(), kCount);
        for (uint64_t i = 0; i < kCount; ++i) {
            ASSERT_EQ(actual[i], expected[i]) << "step " << s << " weights at " << i;
        }
    }
    EXPECT_EQ(f.optimizer.getStateRoundStep(), steps);
    EXPECT_GT(awayFromNearest, 0U) << "the data must tell stochastic rounding from rounding to nearest";
    EXPECT_GT(awayFromTheBf16Value, 0U) << "the data must tell the FP32 update's rounding from the BF16 update's";
}

}  // namespace

// FP8 weights whose update asks for BF16 compute round stochastically from the FP32 value of the final subtraction.
// E4M3: w under 4 (4 significant bits), gradients under 8. E5M2: w under 2 (3 bits), gradients under 4.
TEST(WeightsStochasticRounding, Fp8WeightsWithABf16ComputeUpdateRoundFromTheFp32Update) {
    expectBf16ComputeWeightsAreRoundedFromTheFp32Update(6100, DataType::FP8_E4M3, 16, 16);
    expectBf16ComputeWeightsAreRoundedFromTheFp32Update(6200, DataType::FP8_E5M2, 8, 8);
}

// BF16 weights too: left in BF16 the subtraction would round to nearest (the BF16 value rounds to itself), losing
// every update under half a BF16 step.
TEST(WeightsStochasticRounding, Bf16WeightsWithABf16ComputeUpdateRoundFromTheFp32Update) {
    expectBf16ComputeWeightsAreRoundedFromTheFp32Update(6300, DataType::BF16, 16, 16);
}

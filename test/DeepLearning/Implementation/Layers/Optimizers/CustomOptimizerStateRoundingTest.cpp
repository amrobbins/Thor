// A custom optimizer's fixed-dtype state (CustomOptimizerStateSpec::sameShapeAsWeights, the API Builder's state(name,
// dtype)) stored narrower than FP32: an Accumulating one (the default) is rounded as Thor's stochastic-rounding setting
// says for its dtype wherever the update computes its new value in FP32, with the state's seed of that update; a Nearest
// one, or an Accumulating one whose dtype the setting rounds to nearest, is rounded to nearest. An update whose final op
// asks for 16-bit compute has that op moved to FP32 for the store, for a fixed-dtype state and for one following the
// state dtype option alike. The weights are FP32 here, so only the state rounds. Every FP32 value is exact, so the kernel
// must equal the host's rounding bit for bit.

#include "DeepLearning/Api/Optimizers/CustomOptimizer.h"
#include "DeepLearning/Implementation/Layers/Optimizers/CustomOptimizer.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/StochasticRound.h"
#include "test/Utilities/Common/StochasticRoundingForTest.h"

#include "cuda_bf16.h"
#include "gtest/gtest.h"

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

namespace {

TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

constexpr uint64_t kCount = 128;
constexpr float kStep = 1.0f / 256.0f;

void writeGpu(Tensor gpuTensor, const std::vector<float>& values, Stream& stream) {
    ASSERT_EQ(gpuTensor.getTotalNumElements(), values.size());
    Tensor host(cpuPlacement, gpuTensor.getDescriptor());
    for (uint64_t i = 0; i < values.size(); ++i) {
        if (gpuTensor.getDataType() == DataType::BF16) {
            host.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16(values[i]);
            ASSERT_EQ(__bfloat162float(host.getMemPtr<__nv_bfloat16>()[i]), values[i]) << "not a BF16 value: " << values[i];
        } else {
            ASSERT_EQ(gpuTensor.getDataType(), DataType::FP32);
            host.getMemPtr<float>()[i] = values[i];
        }
    }
    gpuTensor.copyFromAsync(host, stream);
    stream.synchronize();
}

std::vector<float> readGpu(const Tensor& gpuTensor, Stream& stream) {
    Tensor host = gpuTensor.clone(cpuPlacement);
    host.copyFromAsync(gpuTensor, stream);
    stream.synchronize();
    std::vector<float> values(host.getTotalNumElements());
    for (uint64_t i = 0; i < values.size(); ++i) {
        values[i] = host.getDataType() == DataType::BF16 ? __bfloat162float(host.getMemPtr<__nv_bfloat16>()[i])
                                                         : host.getMemPtr<float>()[i];
    }
    return values;
}

// Multiples of `quantum` in [-levels, levels) * quantum.
std::vector<float> gridValues(uint32_t seed, float quantum, int32_t levels) {
    std::vector<float> values(kCount);
    uint32_t x = seed * 2654435761U + 12345U;
    for (uint64_t i = 0; i < kCount; ++i) {
        x = x * 1664525U + 1013904223U;
        values[i] = quantum * static_cast<float>(static_cast<int32_t>((x >> 8) % static_cast<uint32_t>(2 * levels)) - levels);
    }
    return values;
}

float bf16RoundToNearest(float x) { return __bfloat162float(thor::rounding::toBf16(x)); }

// FP32 weights and one BF16 state: acc' = acc + step * g, w' = w - acc'. acc multiples of 1/16 under 4, step * g
// multiples of 2^-11 under 1/16: exact in FP32 with up to 11 significant bits, so BF16 (8) must round. step * g alone
// has at most 7 significant bits, so it is exact in BF16 too.
//
// computeDType: the compute dtype both of the state's ops ask for (FP32 by default, the default anyway). Asked for BF16,
// the sum is rounded to nearest in BF16 unless the store moves the final add to FP32.
// followsStateDataType: the state is CustomOptimizerStateSpec::optimizerState (stored in the state dtype option, set to
// BF16 here, and returned in FP32 as such a state is) instead of a fixed-dtype BF16 state.
struct AccumulatorOptimizer {
    Stream stream{gpuPlacement};
    Tensor weights{gpuPlacement, TensorDescriptor(DataType::FP32, {kCount})};
    CustomOptimizer optimizer;
    Tensor accumulator;
    Tensor gradient;

    static CustomOptimizerStateSpec accumulatorSpec(CustomOptimizerStateRounding rounding, bool followsStateDataType) {
        return followsStateDataType ? CustomOptimizerStateSpec::optimizerState("acc", rounding)
                                    : CustomOptimizerStateSpec::sameShapeAsWeights("acc", DataType::BF16, rounding);
    }

    AccumulatorOptimizer(uint64_t id,
                         CustomOptimizerStateRounding rounding,
                         DataType computeDType = DataType::FP32,
                         bool followsStateDataType = false)
        : optimizer(id,
                    {accumulatorSpec(rounding, followsStateDataType)},
                    [computeDType, followsStateDataType](const CustomOptimizerUpdateContext& ctx) {
                        auto step = ctx.runtimeScalar("step", DataType::FP32, DataType::FP32);
                        auto w = ctx.weights(DataType::FP32, DataType::FP32);
                        auto acc = ctx.state("acc", DataType::FP32, DataType::FP32);
                        auto accNext = acc + (step * ctx.gradient()).withComputeDType(computeDType);
                        accNext = accNext.withComputeDType(computeDType);
                        return CustomOptimizerUpdateExpression{
                            {{"weights", (w - accNext).withOutputDType(DataType::FP32)},
                             {"acc", followsStateDataType ? accNext : accNext.withOutputDType(DataType::BF16)}}};
                    },
                    [](uint32_t, const std::string& prefix) { return std::unordered_map<std::string, float>{{prefix + "step", kStep}}; }) {
        if (followsStateDataType) {
            optimizer.setStateDataType(DataType::BF16);
        }
        writeGpu(weights, std::vector<float>(kCount, 0.0f), stream);
        optimizer.compile(weights, stream);
        stream.synchronize();
        accumulator = optimizer.getParameter("acc")->getStorage().value();
        EXPECT_EQ(accumulator.getDataType(), DataType::BF16);
        gradient = optimizer.getWeightsGradient().value();
    }

    void update(const std::vector<float>& rawGradient) {
        writeGpu(gradient, rawGradient, stream);
        optimizer.updateWeights(/*batchSize=*/1);
        stream.synchronize();
    }
};

// Runs four updates from a grid of accumulator values and checks the state against `expectedRounding` (the host's
// rounding of the exact FP32 sum, given the update's state seed). Returns how many stores differed from nearest.
template <typename Rounding>
uint64_t runAndCheck(AccumulatorOptimizer& f, Rounding expectedRounding) {
    std::vector<float> expected = gridValues(5, 1.0f / 16.0f, 64);
    writeGpu(f.accumulator, expected, f.stream);
    uint64_t awayFromNearest = 0;
    for (uint32_t s = 0; s < 4; ++s) {
        const float seed = stochasticRoundSeed(f.optimizer.getStateRoundStep());
        const std::vector<float> rawGradient = gridValues(60 + s, 1.0f / 8.0f, 128);
        for (uint64_t i = 0; i < kCount; ++i) {
            const float exact = expected[i] + kStep * rawGradient[i];
            expected[i] = expectedRounding(exact, seed);
            awayFromNearest += expected[i] != bf16RoundToNearest(exact) ? 1U : 0U;
        }
        f.update(rawGradient);
        const std::vector<float> actual = readGpu(f.accumulator, f.stream);
        for (uint64_t i = 0; i < kCount; ++i) {
            EXPECT_EQ(actual[i], expected[i]) << "update " << s << " state at " << i;
        }
    }
    return awayFromNearest;
}

}  // namespace

TEST(CustomOptimizerStateRounding, AccumulatingFixedDtypeBf16StateIsTheHostsStochasticRounding) {
    AccumulatorOptimizer f(5100, CustomOptimizerStateRounding::Accumulating);
    const uint64_t awayFromNearest = runAndCheck(f, [](float exact, float seed) { return stochasticRoundBf16(exact, seed); });
    EXPECT_GT(awayFromNearest, 0U) << "the data must tell stochastic rounding from rounding to nearest";
    EXPECT_EQ(f.optimizer.getStateRoundStep(), 4U);
    EXPECT_TRUE(f.optimizer.getAllHyperParameters().contains(CustomOptimizer::kStateRoundStepName));
}

TEST(CustomOptimizerStateRounding, NearestFixedDtypeBf16StateRoundsToNearestAndKeepsNoRoundingStep) {
    AccumulatorOptimizer f(5200, CustomOptimizerStateRounding::Nearest);
    runAndCheck(f, [](float exact, float) { return bf16RoundToNearest(exact); });
    EXPECT_EQ(f.optimizer.getStateRoundStep(), 0U);
    EXPECT_FALSE(f.optimizer.getAllHyperParameters().contains(CustomOptimizer::kStateRoundStepName));
}

TEST(CustomOptimizerStateRounding, AccumulatingFixedDtypeStateRoundsToNearestWhenTheSettingTurnsItsDtypeOff) {
    const StochasticRoundingForTest set(0U);
    AccumulatorOptimizer f(5300, CustomOptimizerStateRounding::Accumulating);
    runAndCheck(f, [](float exact, float) { return bf16RoundToNearest(exact); });
    EXPECT_EQ(f.optimizer.getStateRoundStep(), 0U);
}

// The state's ops ask for BF16 compute: step * g stays a BF16 product (exact here), and the final add is moved to FP32
// for the store, so the state is the stochastic rounding of the exact FP32 sum. Rounded to nearest in BF16 first, as
// it was before the store moved it, every store would equal round to nearest.
TEST(CustomOptimizerStateRounding, AccumulatingFixedDtypeStateComputedInBf16IsRoundedFromItsFp32Sum) {
    AccumulatorOptimizer f(5400, CustomOptimizerStateRounding::Accumulating, DataType::BF16);
    const uint64_t awayFromNearest = runAndCheck(f, [](float exact, float seed) { return stochasticRoundBf16(exact, seed); });
    EXPECT_GT(awayFromNearest, 0U) << "the data must tell the FP32 sum's rounding from the BF16 sum's";
    EXPECT_EQ(f.optimizer.getStateRoundStep(), 4U);
}

TEST(CustomOptimizerStateRounding, StateFollowingTheStateDtypeComputedInBf16IsRoundedFromItsFp32Sum) {
    AccumulatorOptimizer f(5500, CustomOptimizerStateRounding::Accumulating, DataType::BF16, /*followsStateDataType=*/true);
    const uint64_t awayFromNearest = runAndCheck(f, [](float exact, float seed) { return stochasticRoundBf16(exact, seed); });
    EXPECT_GT(awayFromNearest, 0U) << "the data must tell the FP32 sum's rounding from the BF16 sum's";
    EXPECT_EQ(f.optimizer.getStateRoundStep(), 4U);
}

// The same state in FP32 compute, following the state dtype: rounded stochastically from its FP32 value, as before.
TEST(CustomOptimizerStateRounding, StateFollowingTheStateDtypeIsTheHostsStochasticRounding) {
    AccumulatorOptimizer f(5600, CustomOptimizerStateRounding::Accumulating, DataType::FP32, /*followsStateDataType=*/true);
    const uint64_t awayFromNearest = runAndCheck(f, [](float exact, float seed) { return stochasticRoundBf16(exact, seed); });
    EXPECT_GT(awayFromNearest, 0U) << "the data must tell stochastic rounding from rounding to nearest";
}

TEST(CustomOptimizerStateRounding, ApiBuilderStatesAreAccumulatingUnlessToldNearest) {
    auto optimizer = Thor::CustomOptimizer::Builder()
                         .state("m", Thor::DataType::BF16)
                         .state("max", Thor::DataType::BF16, Thor::CustomOptimizer::Builder::StateRounding::Nearest)
                         .state("rows", std::vector<uint64_t>{4, 1}, Thor::DataType::BF16,
                                Thor::CustomOptimizer::Builder::StateRounding::Nearest)
                         .updateExpression([](const CustomOptimizerUpdateContext& ctx) {
                             return CustomOptimizerUpdateExpression{{{"weights", ctx.weights()}}};
                         })
                         .build();
    const auto& specs = optimizer->getStateSpecs();
    ASSERT_EQ(specs.size(), 3U);
    EXPECT_EQ(specs[0].rounding, CustomOptimizerStateRounding::Accumulating);
    EXPECT_EQ(specs[1].rounding, CustomOptimizerStateRounding::Nearest);
    EXPECT_EQ(specs[2].rounding, CustomOptimizerStateRounding::Nearest);
    ASSERT_TRUE(specs[2].shape.has_value());
    EXPECT_EQ(specs[2].shape.value(), (std::vector<uint64_t>{4, 1}));
    for (const auto& spec : specs) {
        EXPECT_FALSE(spec.followsStateDataType);
        EXPECT_EQ(spec.dtype, DataType::BF16);
    }
}

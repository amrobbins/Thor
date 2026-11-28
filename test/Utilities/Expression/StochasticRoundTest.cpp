#include "Utilities/Expression/StochasticRound.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"

#include "cuda_runtime.h"

#include "gtest/gtest.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

uint32_t bitsOf(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
}

float floatOf(uint32_t bits) {
    float x;
    std::memcpy(&x, &bits, sizeof(x));
    return x;
}

// A spread of finite values: every exponent the test cares about and random low bits.
std::vector<float> assortedValues(uint64_t count, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<float> values;
    values.reserve(count);
    for (uint64_t i = 0; i < count; ++i) {
        const uint32_t sign = static_cast<uint32_t>(rng() & 1U) << 31;
        const uint32_t exponent = static_cast<uint32_t>(1U + rng() % 250U) << 23;  // normal, below the top binades
        const uint32_t mantissa = static_cast<uint32_t>(rng()) & 0x007FFFFFU;
        values.push_back(floatOf(sign | exponent | mantissa));
    }
    return values;
}

TEST(StochasticRoundBf16, ResultIsOneOfTheTwoBf16ValuesAroundTheInput) {
    const std::vector<float> values = assortedValues(20000, 1);
    for (uint32_t step : {0U, 1U, 2U, 999U, kStochasticRoundSeedSteps - 1U}) {
        const float seed = stochasticRoundSeed(step);
        for (float x : values) {
            const uint32_t bits = bitsOf(x);
            const uint32_t rounded = bitsOf(stochasticRoundBf16(x, seed));
            ASSERT_EQ(rounded & 0xFFFFU, 0U) << "not a BF16 value: " << x;
            const uint32_t down = bits & 0xFFFF0000U;  // toward zero
            if ((bits & 0xFFFFU) == 0U) {
                ASSERT_EQ(rounded, bits) << "a BF16 value moved: " << x;
            } else {
                ASSERT_TRUE(rounded == down || rounded == down + 0x10000U) << "not next to the input: " << x;
            }
        }
    }
}

TEST(StochasticRoundBf16, ZerosInfinitiesAndNansAreKept) {
    const float seed = stochasticRoundSeed(7);
    for (uint32_t bits : {0x00000000U, 0x80000000U, 0x7F800000U, 0xFF800000U}) {
        EXPECT_EQ(bitsOf(stochasticRoundBf16(floatOf(bits), seed)), bits);
    }
    // CUDA's NaN is 0x7FFFFFFF: adding to its bits would carry into the sign.
    for (uint32_t bits : {0x7FFFFFFFU, 0x7FC00000U, 0xFFFFFFFFU, 0x7F800001U}) {
        EXPECT_TRUE(std::isnan(stochasticRoundBf16(floatOf(bits), seed))) << std::hex << bits;
        EXPECT_EQ(bitsOf(stochasticRoundBf16(floatOf(bits), seed)), bits);
    }
    // Past BF16's largest value the two neighbours are that value and infinity.
    const float nearMax = floatOf(0x7F7F8000U);
    for (uint32_t step = 0; step < 64; ++step) {
        const uint32_t rounded = bitsOf(stochasticRoundBf16(nearMax, stochasticRoundSeed(step)));
        EXPECT_TRUE(rounded == 0x7F7F0000U || rounded == 0x7F800000U);
    }
}

TEST(StochasticRoundBf16, RoundsAwayFromZeroWithTheProbabilityOfTheDroppedBits) {
    // One value over many updates: the share rounded away from zero is the dropped bits' fraction.
    constexpr uint32_t steps = 1U << 16;
    for (uint32_t dropped : {0x0001U, 0x0100U, 0x4000U, 0x8000U, 0xC000U, 0xFFFFU}) {
        for (uint32_t upper : {0x3F800000U, 0xBF810000U, 0x00830000U, 0x7E000000U}) {
            const float x = floatOf(upper | dropped);
            uint32_t away = 0;
            for (uint32_t step = 0; step < steps; ++step) {
                away += bitsOf(stochasticRoundBf16(x, stochasticRoundSeed(step))) != (bitsOf(x) & 0xFFFF0000U) ? 1U : 0U;
            }
            const double expected = static_cast<double>(dropped) / 65536.0;
            // Six standard deviations of a binomial share of 65,536 draws is at most 0.012.
            EXPECT_NEAR(static_cast<double>(away) / steps, expected, 0.012) << std::hex << (upper | dropped);
        }
    }

    // Many values in one update: no bias across values either.
    const std::vector<float> values = assortedValues(1U << 18, 2);
    for (uint32_t step : {0U, 1U, 12345U}) {
        const float seed = stochasticRoundSeed(step);
        double relativeError = 0.0;
        for (float x : values) {
            relativeError += (static_cast<double>(stochasticRoundBf16(x, seed)) - static_cast<double>(x)) / std::fabs(static_cast<double>(x));
        }
        // One rounding's relative error has a standard deviation of about 0.0024; the mean of 262,144 is 4.6e-6.
        EXPECT_LT(std::fabs(relativeError / static_cast<double>(values.size())), 3e-5) << "step " << step;
    }
}

TEST(StochasticRoundBf16, SeedIsA24BitIntegerAndWrapsAt2To24) {
    for (uint32_t step : {0U, 1U, 2U, 77U, kStochasticRoundSeedSteps - 1U}) {
        const float seed = stochasticRoundSeed(step);
        EXPECT_GE(seed, 0.0f);
        EXPECT_LT(seed, 16777216.0f);
        EXPECT_EQ(seed, std::floor(seed));
        EXPECT_EQ(bitsOf(seed), bitsOf(stochasticRoundSeed(step + kStochasticRoundSeedSteps)));
    }
    EXPECT_NE(bitsOf(stochasticRoundSeed(1)), bitsOf(stochasticRoundSeed(2)));
}

TEST(StochasticRoundBf16, ExpressionNodeComputesInFp32AndOutputsBf16) {
    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto seed = Expression::runtimeScalar("seed", DataType::FP32, DataType::FP32);
    const PhysicalOutputs outputs = Expression::outputs({{"y", x.stochasticRoundToBF16(seed)}}).physicalOutputs();
    ASSERT_TRUE(outputs.expr != nullptr);
    ASSERT_EQ(outputs.outputs.size(), 1u);
    const ExprNode& node = outputs.expr->nodes.at(outputs.outputs[0].node_idx);
    EXPECT_EQ(node.op, ExprOp::STOCHASTIC_ROUND_BF16);
    ASSERT_TRUE(node.compute_dtype.has_value());
    EXPECT_EQ(node.compute_dtype.value(), DataType::FP32);
    ASSERT_TRUE(node.output_dtype.has_value());
    EXPECT_EQ(node.output_dtype.value(), DataType::BF16);
    EXPECT_TRUE(Expression::isBinaryOp(ExprOp::STOCHASTIC_ROUND_BF16));
}

// The fused kernel against the host function, bit for bit: finite values of every size, both zeros, both infinities.
TEST(StochasticRoundBf16, FusedKernelMatchesTheHostFunctionBitForBit) {
    int deviceCount = 0;
    if (cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount <= 0) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    Stream stream(0);

    // 4,099 values: not a multiple of any elements-per-thread the emitter uses.
    std::vector<float> values = assortedValues(4095, 3);
    values.push_back(0.0f);
    values.push_back(-0.0f);
    values.push_back(std::numeric_limits<float>::infinity());
    values.push_back(-std::numeric_limits<float>::infinity());
    const uint64_t count = values.size();

    Tensor cpuX(cpuPlacement, TensorDescriptor(DataType::FP32, {count}));
    std::memcpy(cpuX.getMemPtr(), values.data(), count * sizeof(float));
    Tensor gpuX(gpuPlacement, TensorDescriptor(DataType::FP32, {count}));
    gpuX.copyFromAsync(cpuX, stream);
    stream.synchronize();

    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto seed = Expression::runtimeScalar("seed", DataType::FP32, DataType::FP32);
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", x.stochasticRoundToBF16(seed)}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"x", gpuX}}, stream);

    for (uint32_t step : {0U, 1U, 2U, 4242U}) {
        const float seedValue = stochasticRoundSeed(step);
        plan.run({{"seed", seedValue}});
        Tensor gpuY = plan.output("y");
        ASSERT_EQ(gpuY.getDataType(), DataType::BF16);
        ASSERT_EQ(gpuY.getTotalNumElements(), count);
        Tensor cpuY = gpuY.clone(cpuPlacement);
        cpuY.copyFromAsync(gpuY, stream);
        stream.synchronize();
        const uint16_t* actual = static_cast<const uint16_t*>(cpuY.getMemPtr());
        uint64_t mismatches = 0;
        for (uint64_t i = 0; i < count; ++i) {
            const uint16_t expected = static_cast<uint16_t>(bitsOf(stochasticRoundBf16(values[i], seedValue)) >> 16);
            if (actual[i] != expected && ++mismatches <= 5) {
                ADD_FAILURE() << "step " << step << " element " << i << " value " << values[i] << ": kernel 0x" << std::hex << actual[i]
                              << ", host 0x" << expected;
            }
        }
        EXPECT_EQ(mismatches, 0u) << "step " << step;
    }
}

}  // namespace

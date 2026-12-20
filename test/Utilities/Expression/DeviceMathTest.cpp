// Thor's device math functions (Utilities/Common/DeviceMath.h, "thor/Math.h" in JIT kernels) as the emitted kernels
// call them: normcdf for NORMCDF (and so GELU), sigmoid for SIGMOID (and so Swish) and digamma for DIGAMMA.
//
// The accuracy check here is a sample. benchmarks/NormalCdfBenchmark.cpp checks every FP32 input and times normcdf
// against CUDA's normcdff.

#include "Utilities/Expression/AutoDiff.h"
#include "test/Utilities/Expression/PlanningTestSupport.h"
#include "Utilities/Expression/CudaSourceEmitter.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/TensorOperations/DataTypeConversions/TypeConverter.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numbers>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

#define REQUIRE_CUDA_DEVICE()                                                                     \
    do {                                                                                          \
        int cuda_device_count_for_test = 0;                                                       \
        const cudaError_t cuda_status_for_test = cudaGetDeviceCount(&cuda_device_count_for_test); \
        if (cuda_status_for_test != cudaSuccess || cuda_device_count_for_test <= 0) {             \
            GTEST_SKIP() << "CUDA device is required for device math tests.";                     \
        }                                                                                         \
    } while (false)

TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

// values as a GPU tensor of dtype (converted on the GPU from FP32).
Tensor gpuTensor(const std::vector<float>& values, DataType dtype, Stream& stream) {
    const std::vector<uint64_t> dims{static_cast<uint64_t>(values.size())};
    Tensor cpu(cpuPlacement, TensorDescriptor(DataType::FP32, dims));
    std::copy(values.begin(), values.end(), cpu.getMemPtr<float>());
    Tensor fp32(gpuPlacement, TensorDescriptor(DataType::FP32, dims));
    fp32.copyFromAsync(cpu, stream);
    if (dtype == DataType::FP32) {
        stream.synchronize();
        return fp32;
    }
    Tensor converted(gpuPlacement, TensorDescriptor(dtype, dims));
    TypeConverter::convertType(fp32.getMemPtr<void>(),
                               converted.getMemPtr<void>(),
                               DataType::FP32,
                               dtype,
                               static_cast<long>(values.size()),
                               stream,
                               gpuPlacement.getDeviceNum());
    stream.synchronize();
    return converted;
}

std::vector<float> hostValues(Tensor gpu, Stream& stream) {
    Tensor fp32(gpuPlacement, TensorDescriptor(DataType::FP32, gpu.getDimensions()));
    if (gpu.getDataType() == DataType::FP32) {
        fp32.copyFromAsync(gpu, stream);
    } else {
        TypeConverter::convertType(gpu.getMemPtr<void>(),
                                   fp32.getMemPtr<void>(),
                                   gpu.getDataType(),
                                   DataType::FP32,
                                   static_cast<long>(gpu.getTotalNumElements()),
                                   stream,
                                   gpuPlacement.getDeviceNum());
    }
    Tensor cpu(cpuPlacement, TensorDescriptor(DataType::FP32, gpu.getDimensions()));
    cpu.copyFromAsync(fp32, stream);
    stream.synchronize();
    const float* values = cpu.getMemPtr<float>();
    return std::vector<float>(values, values + gpu.getTotalNumElements());
}

Tensor runForward(const Expression& y, const Tensor& x, Stream& stream) {
    FusedEquation eq = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = eq.stamp({{"x", x}}, stream);
    plan.run();
    return plan.output("y");
}

double normalCdf(double z) { return 0.5 * std::erfc(-z / std::sqrt(2.0)); }
double normalPdf(double z) { return std::exp(-0.5 * z * z) * (std::numbers::inv_sqrtpi / std::numbers::sqrt2); }

// The distance of an FP32 value from a double reference in FP32 ulps of the reference (subnormal ulps below the
// normal range).
double ulpError(float value, double reference) {
    if (std::isnan(reference)) {
        return std::isnan(value) ? 0.0 : std::numeric_limits<double>::infinity();
    }
    if (std::isinf(reference)) {
        return value == reference ? 0.0 : std::numeric_limits<double>::infinity();
    }
    int exponent = 0;
    (void)std::frexp(std::fabs(reference), &exponent);  // |reference| in [2^(exponent - 1), 2^exponent)
    const int ulp_exponent = std::max(exponent - 1, -126) - 23;
    return std::fabs(static_cast<double>(value) - reference) / std::ldexp(1.0, ulp_exponent);
}

}  // namespace

// A fused kernel's source includes "thor/Math.h" where its expression calls it, and only there. 16-bit inputs compute
// these functions in FP32 and round the result.
TEST(DeviceMath, KernelsThatCallItIncludeIt) {
    struct Case {
        std::string name;
        DataType dtype;
        Expression (*build)(const Expression&);
        std::string call;
    };
    const std::vector<Case> cases = {
        {"fp32 normcdf", DataType::FP32, [](const Expression& x) { return x.normcdf(); }, "thor::math::normcdf("},
        {"fp32 gelu", DataType::FP32, [](const Expression& x) { return x.gelu(); }, "thor::math::normcdf("},
        {"fp32 digamma", DataType::FP32, [](const Expression& x) { return x.digamma(); }, "thor::math::digamma("},
        {"bf16 normcdf", DataType::BF16, [](const Expression& x) { return x.normcdf(); }, "thor::math::normcdf("},
        {"bf16 digamma", DataType::BF16, [](const Expression& x) { return x.digamma(); }, "thor::math::digamma("},
        {"fp16 gelu", DataType::FP16, [](const Expression& x) { return x.gelu(); }, "thor::math::normcdf("},
        {"fp32 sigmoid", DataType::FP32, [](const Expression& x) { return x.sigmoid(); }, "thor::math::sigmoid("},
        {"bf16 sigmoid", DataType::BF16, [](const Expression& x) { return x.sigmoid(); }, "thor::math::sigmoid("},
        {"fp32 swish", DataType::FP32, [](const Expression& x) { return x.swish(); }, "thor::math::sigmoid("},
        {"fp16 swish", DataType::FP16, [](const Expression& x) { return x.swish(); }, "thor::math::sigmoid("},
        {"bf16 exp (no call)", DataType::BF16, [](const Expression& x) { return x.exp(); }, ""},
    };
    for (const Case& c : cases) {
        SCOPED_TRACE(c.name);
        const Expression x = Expression::input("x", c.dtype, c.dtype);
        PhysicalOutputs physical = Expression::outputs({{"y", c.build(x)}}).physicalOutputs();
        resolveOutputsDTypesInPlace(physical, {c.dtype});
        const std::vector<PhysicalExecutionStage> stages = planStagesForTest(physical);
        ASSERT_EQ(stages.size(), 1U);
        const std::string source = CudaSourceEmitter::emitFlat(stages[0], "device_math_case");
        const bool includes = source.find("#include \"thor/Math.h\"") != std::string::npos;
        if (c.call.empty()) {
            EXPECT_FALSE(includes);
        } else {
            EXPECT_TRUE(includes);
            EXPECT_NE(source.find(c.call), std::string::npos);
            EXPECT_EQ(source.find("normcdff("), std::string::npos);
        }
    }
}

// normcdf against the definition over [-14.75, 8.75] (past both ends the result is 0 or 1 in FP32), and its special
// values. 6 ulps: CUDA's normcdff is documented at 5; the benchmark reports both maxima over every input.
TEST(DeviceMath, NormcdfMatchesTheDefinition) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint32_t kSamples = 1U << 20;
    std::vector<float> values;
    values.reserve(kSamples + 16);
    for (uint32_t i = 0; i < kSamples; ++i) {
        values.push_back(static_cast<float>(-14.75 + 23.5 * (static_cast<double>(i) + 0.5) / kSamples));
    }
    const float kInf = std::numeric_limits<float>::infinity();
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> specials = {0.0f, -0.0f, kInf, -kInf, kNan, 1.0e30f, -1.0e30f, -14.4f, -14.6f, -13.25f,
                                         1.0e-30f, -1.0e-30f, 3.4e38f, -3.4e38f};
    values.insert(values.end(), specials.begin(), specials.end());

    const Tensor x = gpuTensor(values, DataType::FP32, stream);
    const std::vector<float> phi = hostValues(runForward(Expression::input("x").normcdf(), x, stream), stream);
    ASSERT_EQ(phi.size(), values.size());

    double worst = 0.0;
    float worst_input = 0.0f;
    for (size_t i = 0; i < values.size(); ++i) {
        const double error = ulpError(phi[i], normalCdf(static_cast<double>(values[i])));
        if (!(error <= worst)) {
            worst = error;
            worst_input = values[i];
        }
    }
    std::printf("thor::math::normcdf, %zu sampled inputs: max error %.2f ulps at z = %.9g\n", values.size(), worst, worst_input);
    EXPECT_LE(worst, 6.0) << "at z = " << worst_input;

    const size_t s = kSamples;
    EXPECT_EQ(phi[s + 0], 0.5f);
    EXPECT_EQ(phi[s + 1], 0.5f);
    EXPECT_EQ(phi[s + 2], 1.0f);
    EXPECT_EQ(phi[s + 3], 0.0f);
    EXPECT_TRUE(std::isnan(phi[s + 4]));
    EXPECT_EQ(phi[s + 5], 1.0f);
    EXPECT_EQ(phi[s + 6], 0.0f);
    EXPECT_EQ(phi[s + 12], 1.0f);
    EXPECT_EQ(phi[s + 13], 0.0f);
}

// The logistic against the definition over [-104, 20] (past both ends the result is 0 or 1 in FP32), and its special
// values. 6 ulps: a host emulation of the function with CUDA's expf at its documented 2 ulps everywhere gives 5.7
// (DeviceMath.h); the stable form with an IEEE division it replaced, 6.4.
TEST(DeviceMath, SigmoidMatchesTheDefinition) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint32_t kSamples = 1U << 20;
    std::vector<float> values;
    values.reserve(kSamples + 16);
    for (uint32_t i = 0; i < kSamples; ++i) {
        values.push_back(static_cast<float>(-104.0 + 124.0 * (static_cast<double>(i) + 0.5) / kSamples));
    }
    const float kInf = std::numeric_limits<float>::infinity();
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> specials = {0.0f, -0.0f, kInf, -kInf, kNan, 1.0e30f, -1.0e30f, 3.4e38f, -3.4e38f, 1.0e-30f, -1.0e-30f};
    values.insert(values.end(), specials.begin(), specials.end());

    const Tensor x = gpuTensor(values, DataType::FP32, stream);
    const std::vector<float> s = hostValues(runForward(Expression::input("x").sigmoid(), x, stream), stream);
    ASSERT_EQ(s.size(), values.size());

    double worst = 0.0;
    float worst_input = 0.0f;
    for (size_t i = 0; i < values.size(); ++i) {
        const double v = values[i];
        const double reference = std::isnan(v) ? v : 1.0 / (1.0 + std::exp(-v));
        // Below the normal range the kernel may flush to zero (as exp(x) is flushed there): not an error of the function.
        if (reference < static_cast<double>(std::numeric_limits<float>::min()) && s[i] == 0.0f) continue;
        const double error = ulpError(s[i], reference);
        if (!(error <= worst)) {
            worst = error;
            worst_input = values[i];
        }
    }
    std::printf("thor::math::sigmoid, %zu sampled inputs: max error %.2f ulps at x = %.9g\n", values.size(), worst, worst_input);
    EXPECT_LE(worst, 6.0) << "at x = " << worst_input;

    const size_t k = kSamples;
    EXPECT_EQ(s[k + 0], 0.5f);
    EXPECT_EQ(s[k + 1], 0.5f);
    EXPECT_EQ(s[k + 2], 1.0f);
    EXPECT_EQ(s[k + 3], 0.0f);
    EXPECT_TRUE(std::isnan(s[k + 4]));
    EXPECT_EQ(s[k + 5], 1.0f);
    EXPECT_EQ(s[k + 6], 0.0f);
    EXPECT_EQ(s[k + 7], 1.0f);
    EXPECT_EQ(s[k + 8], 0.0f);
    EXPECT_EQ(s[k + 9], 0.5f);
    EXPECT_EQ(s[k + 10], 0.5f);
}

// Swish = z s(z) and its AutoDiff derivative s + z s (1 - s), against the definition: the logistic once, its
// derivative from its value.
TEST(DeviceMath, SwishAndItsGradientMatchTheDefinition) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    std::vector<float> values;
    for (int i = 0; i <= 4096; ++i) {
        values.push_back(static_cast<float>(-16.0 + 32.0 * i / 4096.0));
    }
    std::vector<float> upstream(values.size(), 1.0f);
    const Tensor x = gpuTensor(values, DataType::FP32, stream);
    const Tensor dy = gpuTensor(upstream, DataType::FP32, stream);

    FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", Expression::input("x").swish()}}).physicalOutputs(), 0);
    FusedEquation backward = forward.compileBackward({"x"}, "dy");
    auto [forward_plan, backward_plan] = backward.stampForwardBackwardPair({{"x", x}, {"dy", dy}}, stream);
    forward_plan.run();
    backward_plan.run();
    const std::vector<float> y = hostValues(forward_plan.output("y"), stream);
    const std::vector<float> dx = hostValues(backward_plan.output("x_grad"), stream);
    ASSERT_EQ(y.size(), values.size());
    ASSERT_EQ(dx.size(), values.size());

    for (size_t i = 0; i < values.size(); ++i) {
        const double z = values[i];
        const double s = 1.0 / (1.0 + std::exp(-z));
        const double swish = z * s;
        const double derivative = s + z * s * (1.0 - s);
        EXPECT_NEAR(y[i], swish, 2.0e-6 * std::fabs(swish) + 1.0e-37) << "z = " << z;
        EXPECT_NEAR(dx[i], derivative, 2.0e-6 * std::fabs(derivative) + 2.0e-7) << "z = " << z;
    }
}

// GELU = z * Phi(z) and its AutoDiff derivative Phi(z) + z * phi(z), against the definition. The derivative's exp is
// the one inside normcdf (DeviceMath.h); this checks the pair computes it correctly, not that it is shared.
TEST(DeviceMath, GeluAndItsGradientMatchTheDefinition) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    std::vector<float> values;
    for (int i = 0; i <= 4096; ++i) {
        values.push_back(static_cast<float>(-12.0 + 20.0 * i / 4096.0));
    }
    std::vector<float> upstream(values.size(), 1.0f);
    const Tensor x = gpuTensor(values, DataType::FP32, stream);
    const Tensor dy = gpuTensor(upstream, DataType::FP32, stream);

    FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", Expression::input("x").gelu()}}).physicalOutputs(), 0);
    FusedEquation backward = forward.compileBackward({"x"}, "dy");
    auto [forward_plan, backward_plan] = backward.stampForwardBackwardPair({{"x", x}, {"dy", dy}}, stream);
    forward_plan.run();
    backward_plan.run();
    const std::vector<float> y = hostValues(forward_plan.output("y"), stream);
    const std::vector<float> dx = hostValues(backward_plan.output("x_grad"), stream);
    ASSERT_EQ(y.size(), values.size());
    ASSERT_EQ(dx.size(), values.size());

    for (size_t i = 0; i < values.size(); ++i) {
        const double z = values[i];
        const double gelu = z * normalCdf(z);
        const double derivative = normalCdf(z) + z * normalPdf(z);
        EXPECT_NEAR(y[i], gelu, 1.0e-6 * std::fabs(gelu) + 1.0e-37) << "z = " << z;
        EXPECT_NEAR(dx[i], derivative, 2.0e-6 * std::fabs(derivative) + 1.0e-7) << "z = " << z;
    }
}

// BF16 in and out: normcdf, sigmoid and digamma in FP32, each result rounded to BF16.
TEST(DeviceMath, Bf16KernelsCallThem) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    std::vector<float> values;
    for (int i = 0; i < 64; ++i) {
        values.push_back(static_cast<float>(0.25 + 0.125 * i));  // exact in BF16
    }
    const Tensor x = gpuTensor(values, DataType::BF16, stream);
    const Expression input = Expression::input("x", DataType::BF16, DataType::BF16);
    const std::vector<float> phi = hostValues(runForward(input.normcdf(), x, stream), stream);
    const std::vector<float> psi = hostValues(runForward(input.digamma(), x, stream), stream);
    const std::vector<float> sig = hostValues(runForward(input.sigmoid(), x, stream), stream);
    ASSERT_EQ(phi.size(), values.size());
    ASSERT_EQ(psi.size(), values.size());
    ASSERT_EQ(sig.size(), values.size());

    const auto digammaReference = [](double v) {
        double result = 0.0;
        while (v < 16.0) {
            result -= 1.0 / v;
            v += 1.0;
        }
        const double inv2 = 1.0 / (v * v);
        return result + std::log(v) - 0.5 / v - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 / 252.0));
    };
    for (size_t i = 0; i < values.size(); ++i) {
        const double z = values[i];
        // One BF16 rounding of a result within a few FP32 ulps: at most half a BF16 step (2^-8 relative), plus slack.
        EXPECT_NEAR(phi[i], normalCdf(z), 0.0040 * normalCdf(z)) << "z = " << z;
        EXPECT_NEAR(psi[i], digammaReference(z), 0.0040 * std::fabs(digammaReference(z)) + 1.0e-6) << "z = " << z;
        const double logistic = 1.0 / (1.0 + std::exp(-z));
        EXPECT_NEAR(sig[i], logistic, 0.0040 * logistic) << "z = " << z;
    }
}

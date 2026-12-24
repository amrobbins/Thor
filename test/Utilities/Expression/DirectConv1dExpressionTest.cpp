#include "Utilities/Expression/AutoDiff.h"
#include "test/Utilities/Expression/PlanningTestSupport.h"
#include "test/Utilities/Expression/AutoDiffTestSupport.h"
#include "Utilities/Expression/BatchedMatmulPlan.h"
#include "Utilities/Expression/DirectConv1dEpilogue.h"
#include "Utilities/Expression/DirectConv1dStage.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/RaggedExpression.h"

#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/PlanTemporaryArena.h"
#include "Utilities/Common/Stream.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

namespace {

#define REQUIRE_CUDA_DEVICE()                                                              \
    do {                                                                                    \
        int cuda_device_count_for_test = 0;                                                 \
        if (cudaGetDeviceCount(&cuda_device_count_for_test) != cudaSuccess ||               \
            cuda_device_count_for_test <= 0) {                                              \
            GTEST_SKIP() << "A CUDA device is required for direct Conv1D execution tests."; \
        }                                                                                   \
    } while (false)

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

// The value a float becomes when stored as dtype (round to nearest).
float stored(DataType dtype, float value) {
    switch (dtype) {
        case DataType::FP16:
            return __half2float(__float2half(value));
        case DataType::BF16:
            return __bfloat162float(__float2bfloat16(value));
        default:
            return value;
    }
}

Tensor toGpu(DataType dtype, const std::vector<uint64_t>& dims, const std::vector<float>& values, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(dtype, dims));
    EXPECT_EQ(cpu.getTotalNumElements(), values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        switch (dtype) {
            case DataType::FP16:
                cpu.getMemPtr<__half>()[i] = __float2half(values[i]);
                break;
            case DataType::BF16:
                cpu.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16(values[i]);
                break;
            default:
                cpu.getMemPtr<float>()[i] = values[i];
                break;
        }
    }
    Tensor gpu(gpuPlacement, TensorDescriptor(dtype, dims));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

std::vector<float> fromGpu(const Tensor& gpu, Stream& stream) {
    Tensor cpu = gpu.clone(cpuPlacement);
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    std::vector<float> values(cpu.getTotalNumElements());
    for (size_t i = 0; i < values.size(); ++i) {
        switch (gpu.getDataType()) {
            case DataType::FP16:
                values[i] = __half2float(cpu.getMemPtr<__half>()[i]);
                break;
            case DataType::BF16:
                values[i] = __bfloat162float(cpu.getMemPtr<__nv_bfloat16>()[i]);
                break;
            default:
                values[i] = cpu.getMemPtr<float>()[i];
                break;
        }
    }
    return values;
}

Tensor offsetsToGpu(const std::vector<uint64_t>& offsets, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(DataType::UINT32, {offsets.size()}));
    for (size_t i = 0; i < offsets.size(); ++i) cpu.getMemPtr<uint32_t>()[i] = static_cast<uint32_t>(offsets[i]);
    Tensor gpu(gpuPlacement, TensorDescriptor(DataType::UINT32, {offsets.size()}));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

// Values representable in every dtype the tests use, so inputs mean the same in all of them.
std::vector<float> randomValues(size_t count, std::mt19937& rng) {
    std::uniform_int_distribution<int> dist(-64, 64);
    std::vector<float> values(count);
    for (float& value : values) value = static_cast<float>(dist(rng)) / 64.0F;
    return values;
}

struct Activation {
    std::string name;
    std::function<Expression(const Expression&)> expression;  // nullptr: none
    std::function<double(double)> reference;
    std::function<double(double)> derivative;
};

double normalPdf(double z) { return std::exp(-0.5 * z * z) / std::sqrt(2.0 * M_PI); }
double normalCdf(double z) { return 0.5 * std::erfc(-z / std::sqrt(2.0)); }
double logistic(double z) { return 1.0 / (1.0 + std::exp(-z)); }

std::vector<Activation> activations() {
    return {
        {"none", nullptr, [](double z) { return z; }, [](double) { return 1.0; }},
        // max's gradient at a tie is split evenly, as everywhere in Thor's autodiff.
        {"relu", [](const Expression& z) { return z.max(Expression(0.0)); }, [](double z) { return std::max(z, 0.0); },
         [](double z) { return z > 0.0 ? 1.0 : z < 0.0 ? 0.0 : 0.5; }},
        {"gelu", [](const Expression& z) { return z.gelu(); }, [](double z) { return z * normalCdf(z); },
         [](double z) { return normalCdf(z) + z * normalPdf(z); }},
        {"tanh", [](const Expression& z) { return z.tanh(); }, [](double z) { return std::tanh(z); },
         [](double z) { return 1.0 - std::tanh(z) * std::tanh(z); }},
        {"swish", [](const Expression& z) { return z.swish(); }, [](double z) { return z * logistic(z); },
         [](double z) { return logistic(z) * (1.0 + z * (1.0 - logistic(z))); }},
        {"softplus", [](const Expression& z) { return z.softplus(); }, [](double z) { return std::log1p(std::exp(z)); },
         [](double z) { return logistic(z); }},
    };
}

float tolerance(DataType dtype, float reference) {
    const float relative = dtype == DataType::FP32 ? 2e-5F : dtype == DataType::FP16 ? 2e-3F : 1.6e-2F;
    return relative * std::max(1.0F, std::fabs(reference));
}

// A dense [N, W, C] tensor is the packed values of N rows of W values: these are the rows' offsets. The dense direct
// convolution (depthwise, stride 1, a padding that keeps the width) is then the ragged one, so the ragged references
// below are the dense ones too, with the filter [C, R, 1] read as they read [C, 1, R].
std::vector<uint64_t> uniformOffsets(uint64_t n, uint64_t w) {
    std::vector<uint64_t> offsets(n + 1);
    for (uint64_t row = 0; row <= n; ++row) offsets[row] = row * w;
    return offsets;
}

// Ragged depthwise reference: y[t, c] = act(bias[c] + sum over k of filter[c, 0, k] * x[t - pre + k * dilation, c]),
// a tap outside t's row reading zero.
std::vector<float> raggedReference(const std::vector<float>& x,
                                   const std::vector<float>& filter,
                                   const std::vector<float>& bias,
                                   const std::vector<uint64_t>& offsets,
                                   uint64_t c,
                                   uint64_t r,
                                   uint64_t dilation,
                                   uint64_t pre,
                                   const std::function<double(double)>& act) {
    std::vector<float> y(offsets.back() * c);
    for (size_t row = 0; row + 1 < offsets.size(); ++row) {
        for (uint64_t t = offsets[row]; t < offsets[row + 1]; ++t) {
            for (uint64_t ch = 0; ch < c; ++ch) {
                double sum = bias.empty() ? 0.0 : bias[ch];
                for (uint64_t k = 0; k < r; ++k) {
                    const int64_t p = static_cast<int64_t>(t) - static_cast<int64_t>(pre) + static_cast<int64_t>(k * dilation);
                    if (p < static_cast<int64_t>(offsets[row]) || p >= static_cast<int64_t>(offsets[row + 1])) continue;
                    sum += static_cast<double>(filter[ch * r + k]) * x[static_cast<uint64_t>(p) * c + ch];
                }
                y[t * c + ch] = static_cast<float>(act(sum));
            }
        }
    }
    return y;
}

// The stages the compiler plans for y, every input taken as FP32.
std::vector<PhysicalExecutionStage::Kind> plannedKinds(const Expression& y) {
    PhysicalOutputs outputs = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(outputs, std::vector<DataType>(outputs.expr->numInputs(), DataType::FP32));
    std::vector<PhysicalExecutionStage::Kind> kinds;
    for (const PhysicalExecutionStage& stage : planStagesForTest(outputs)) {
        kinds.push_back(stage.kind);
    }
    return kinds;
}

}  // namespace

TEST(DirectConv1dExpression, AnEpilogueOfZAloneIsStoredAsNone) {
    EXPECT_EQ(directConv1dEpilogueJson(Expression::input(kDirectConv1dEpilogueInput)), "");
    const Expression z = Expression::input(kDirectConv1dEpilogueInput);
    EXPECT_FALSE(directConv1dEpilogueJson(z.max(Expression(0.0))).empty());
}

TEST(DirectConv1dExpression, RejectsEpiloguesTheKernelCannotRun) {
    const Expression z = Expression::input(kDirectConv1dEpilogueInput);
    // Another input than z, two inputs, and an op that is not pointwise.
    EXPECT_THROW((void)directConv1dEpilogueJson(Expression::input("x").tanh()), std::invalid_argument);
    EXPECT_THROW((void)directConv1dEpilogueJson(z * Expression::input("scale")), std::invalid_argument);
    EXPECT_THROW((void)directConv1dEpilogueJson(z.softmax(CUDNN_SOFTMAX_ACCURATE, CUDNN_SOFTMAX_MODE_CHANNEL)),
                 std::invalid_argument);
    EXPECT_THROW((void)directConv1dEpilogueJson(z.reshape({1, 1})), std::invalid_argument);
}

TEST(DirectConv1dExpression, EveryPointwiseActivationBecomesKernelStatements) {
    const Expression z = Expression::input(kDirectConv1dEpilogueInput);
    const std::vector<Expression> epilogues = {z.max(Expression(0.0)), z.gelu(),     z.tanh(),     z.sigmoid(),
                                               z.swish(),              z.softplus(), z.elu(1.0),   z.selu(),
                                               z.mish(),               z.relu6(),    z.hardTanh(), z.hardSwish(),
                                               z.threshold(0.5, -1.0), z.exp(),      z / (z.abs() + Expression(1.0))};
    for (const Expression& epilogue : epilogues) {
        const std::string json = directConv1dEpilogueJson(epilogue);
        ASSERT_FALSE(json.empty());
        const DirectConv1d::Epilogue with_bias = directConv1dKernelEpilogue(json, DataType::BF16);
        EXPECT_EQ(with_bias.channel_operands, std::vector<DataType>{DataType::BF16});
        EXPECT_EQ(with_bias.bias_operand, 0);
        ASSERT_FALSE(with_bias.statements.empty());
        EXPECT_NE(with_bias.statements.front().find("{acc} + {e0}"), std::string::npos) << with_bias.statements.front();
        EXPECT_FALSE(with_bias.result.empty());
        const DirectConv1d::Epilogue without_bias = directConv1dKernelEpilogue(json, 0.0);
        EXPECT_TRUE(without_bias.channel_operands.empty());
        EXPECT_EQ(without_bias.bias_operand, -1);
    }
    // No epilogue: z itself.
    EXPECT_EQ(directConv1dKernelEpilogue("", DataType::FP32).result, "({acc} + {e0})");
    EXPECT_EQ(directConv1dKernelEpilogue("", 0.0).result, "{acc}");
}

TEST(DirectConv1dExpression, PlansOneStageAndRoundTripsThroughSerialization) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression w = Expression::input("w", DataType::FP32, DataType::FP32);
    const Expression b = Expression::input("b", DataType::FP32, DataType::FP32);
    const Expression y = Expression::directConv1d(x, w, b, 4, ConvolutionSpatial1d::causal(4), 8,
                                                  Expression::input(kDirectConv1dEpilogueInput).gelu());
    EXPECT_EQ(plannedKinds(y), std::vector<PhysicalExecutionStage::Kind>{PhysicalExecutionStage::Kind::DirectConv1d});

    // A computed input and a consumer are stages of their own around it.
    using Kind = PhysicalExecutionStage::Kind;
    const Expression scaled = Expression::directConv1d(x * Expression(2.0), w, b, 4, ConvolutionSpatial1d::causal(4), 8);
    EXPECT_EQ(plannedKinds(scaled + Expression(1.0)), (std::vector<Kind>{Kind::FusedKernel, Kind::DirectConv1d, Kind::FusedKernel}));

    const ExpressionDefinition definition = ExpressionDefinition::fromOutputs(Expression::outputs({{"y", y}}));
    const ExpressionDefinition loaded = ExpressionDefinition::deserialize(definition.architectureJson());
    EXPECT_EQ(loaded.architectureJson(), definition.architectureJson());
    EXPECT_EQ(canonicalize(loaded.outputs), canonicalize(definition.outputs));

    // A different epilogue is a different expression.
    const Expression relu = Expression::directConv1d(x, w, b, 4, ConvolutionSpatial1d::causal(4), 8,
                                                     Expression::input(kDirectConv1dEpilogueInput).max(Expression(0.0)));
    EXPECT_NE(canonicalize(Expression::outputs({{"y", relu}}).physicalOutputs()), canonicalize(definition.outputs));
}

TEST(DirectConv1dExpression, DenseMatchesTheReference) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(1834);

    // Depthwise, channels last, stride 1, the width kept; 70 taps run on the kernels that read the filter by tap.
    struct Geometry {
        std::string name;
        uint64_t n, c, w, r;
        ConvolutionSpatial1d spatial;
    };
    const std::vector<Geometry> geometries = {
        {"causal", 3, 8, 37, 4, ConvolutionSpatial1d::causal(4)},
        {"same dilation 2", 2, 16, 40, 3, ConvolutionSpatial1d::explicitPadding(2, 2, 1, 2)},
        {"same 5 taps odd channels", 2, 5, 33, 5, ConvolutionSpatial1d::explicitPadding(2, 2)},
        {"causal 70 taps", 2, 8, 96, 70, ConvolutionSpatial1d::causal(70)},
    };
    for (const DataType dtype : {DataType::FP32, DataType::BF16, DataType::FP16}) {
        for (const Geometry& g : geometries) {
            for (const Activation& activation : activations()) {
                for (const bool with_bias : {true, false}) {
                    // Every activation once (FP32, the first geometry, with a bias); elsewhere none and GELU, the layer's
                    // default, and no bias once. Each case compiles a kernel.
                    const bool everything = dtype == DataType::FP32 && &g == &geometries.front() && with_bias;
                    if (!everything && activation.name != "none" && activation.name != "gelu") continue;
                    if (!with_bias && activation.name != "gelu") continue;
                    SCOPED_TRACE(g.name + " " + TensorDescriptor::getElementTypeName(dtype) + " " + activation.name +
                                 (with_bias ? " bias" : ""));
                    const std::vector<float> x = randomValues(g.n * g.w * g.c, rng);
                    const std::vector<float> filter = randomValues(g.c * g.r, rng);
                    const std::vector<float> bias = with_bias ? randomValues(g.c, rng) : std::vector<float>{};

                    const Expression x_expr = Expression::input("x");
                    const Expression w_expr = Expression::input("w");
                    std::optional<Expression> b_expr;
                    if (with_bias) b_expr = Expression::input("b");
                    std::optional<Expression> epilogue;
                    if (activation.expression) epilogue = activation.expression(Expression::input(kDirectConv1dEpilogueInput));
                    const Expression y = Expression::directConv1d(x_expr, w_expr, b_expr, g.r, g.spatial, g.c, epilogue);
                    ASSERT_EQ(plannedKinds(y), std::vector<PhysicalExecutionStage::Kind>{PhysicalExecutionStage::Kind::DirectConv1d});

                    std::unordered_map<std::string, Tensor> inputs = {
                        {"x", toGpu(dtype, {g.n, g.w, g.c}, x, stream)}, {"w", toGpu(dtype, {g.c, g.r, 1}, filter, stream)}};
                    if (with_bias) inputs.emplace("b", toGpu(dtype, {g.c}, bias, stream));
                    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
                    StampedExecutionPlan plan = equation.stamp(inputs, stream);
                    plan.run();
                    stream.synchronize();
                    const Tensor output = plan.output("y");
                    ASSERT_EQ(output.getDataType(), dtype);
                    ASSERT_EQ(output.getDimensions(), (std::vector<uint64_t>{g.n, g.w, g.c}));

                    // The reference reads the values the kernel reads: inputs as stored in dtype.
                    std::vector<float> xs = x, fs = filter, bs = bias;
                    for (float& v : xs) v = stored(dtype, v);
                    for (float& v : fs) v = stored(dtype, v);
                    for (float& v : bs) v = stored(dtype, v);
                    const std::vector<float> expected =
                        raggedReference(xs, fs, bs, uniformOffsets(g.n, g.w), g.c, g.r, static_cast<uint64_t>(g.spatial.dilation),
                                        static_cast<uint64_t>(g.spatial.pre_padding), activation.reference);
                    const std::vector<float> got = fromGpu(output, stream);
                    ASSERT_EQ(got.size(), expected.size());
                    for (size_t i = 0; i < got.size(); ++i) {
                        ASSERT_NEAR(got[i], expected[i], tolerance(dtype, expected[i])) << "element " << i;
                    }
                }
            }
        }
    }
}

// Which kernel a dense forward takes: the measured rule (the dense one up to its taps, and at every width under a
// dilation), and the two settings that override it where both kernels can.
TEST(DirectConv1dExpression, DenseForwardKernelFollowsTheMeasuredRule) {
    const uint32_t shared = DirectConv1d::kChannelsLastSharedShapeMaxTaps, widest = DirectConv1d::kMaxKernelWidth;
    ASSERT_LT(shared, widest);
    setDenseForwardKernelsForTests(DenseKernels::MEASURED);
    EXPECT_TRUE(denseForwardTakesTheDenseKernel(1, 1, true));
    EXPECT_TRUE(denseForwardTakesTheDenseKernel(shared, 1, true));
    EXPECT_FALSE(denseForwardTakesTheDenseKernel(shared + 1, 1, true));
    EXPECT_FALSE(denseForwardTakesTheDenseKernel(widest, 1, true));
    EXPECT_TRUE(denseForwardTakesTheDenseKernel(shared + 1, 2, true));
    EXPECT_TRUE(denseForwardTakesTheDenseKernel(widest, 8, true));
    EXPECT_FALSE(denseForwardTakesTheDenseKernel(widest + 1, 8, true));  // the wide kernels
    EXPECT_TRUE(denseForwardTakesTheDenseKernel(widest, 1, false));      // a stride or a width that changes: only the dense kernel
    EXPECT_FALSE(denseForwardTakesTheDenseKernel(widest + 1, 1, true));
    setDenseForwardKernelsForTests(DenseKernels::DENSE);
    EXPECT_TRUE(denseForwardTakesTheDenseKernel(widest, 1, true));
    EXPECT_FALSE(denseForwardTakesTheDenseKernel(widest + 1, 1, true));
    setDenseForwardKernelsForTests(DenseKernels::RAGGED);
    EXPECT_FALSE(denseForwardTakesTheDenseKernel(1, 1, true));
    EXPECT_FALSE(denseForwardTakesTheDenseKernel(3, 2, true));
    EXPECT_TRUE(denseForwardTakesTheDenseKernel(3, 1, false));
    setDenseForwardKernelsForTests(std::nullopt);
}

// Which kernels a dense backward takes: where both can, the measured rule (the dense ones at every width they have)
// or what is set; the dense ones alone at a stride or a width that changes, where the stride and the dilation share no
// factor.
TEST(DirectConv1dExpression, DenseBackwardKernelFollowsItsRule) {
    const uint32_t widest = DirectConv1d::kMaxKernelWidth;
    for (const DenseKernels kernels : {DenseKernels::MEASURED, DenseKernels::DENSE}) {
        setDenseBackwardKernelsForTests(kernels);
        EXPECT_TRUE(denseBackwardTakesTheDenseKernel(1, 1, 1, true));
        EXPECT_TRUE(denseBackwardTakesTheDenseKernel(3, 1, 8, true));
        EXPECT_TRUE(denseBackwardTakesTheDenseKernel(widest, 1, 1, true));
        EXPECT_TRUE(denseBackwardTakesTheDenseKernel(widest, 1, 2, true));
        EXPECT_FALSE(denseBackwardTakesTheDenseKernel(widest + 1, 1, 1, true));  // the wide kernels
        EXPECT_TRUE(denseBackwardTakesTheDenseKernel(3, 2, 1, false));
        EXPECT_TRUE(denseBackwardTakesTheDenseKernel(widest, 1, 1, false));  // valid padding
        EXPECT_FALSE(denseBackwardTakesTheDenseKernel(widest + 1, 1, 1, false));
        EXPECT_FALSE(denseBackwardTakesTheDenseKernel(3, 2, 2, false));  // a common factor: no direct backward
    }
    setDenseBackwardKernelsForTests(DenseKernels::RAGGED);
    EXPECT_FALSE(denseBackwardTakesTheDenseKernel(3, 1, 1, true));
    EXPECT_FALSE(denseBackwardTakesTheDenseKernel(3, 1, 8, true));
    EXPECT_TRUE(denseBackwardTakesTheDenseKernel(3, 2, 1, false));
    setDenseBackwardKernelsForTests(std::nullopt);
}

// The environment's grid multiple: nothing set leaves the kernel's own, a number in (0, 1024] is taken, and anything
// else is refused, so that a mistyped setting is not measured as the default.
TEST(DirectConv1dExpression, DenseGridMultipleIsANumberInRange) {
    EXPECT_FALSE(parseDenseGridMultiple(nullptr).has_value());
    EXPECT_FALSE(parseDenseGridMultiple("").has_value());
    EXPECT_EQ(parseDenseGridMultiple("0.5").value(), 0.5);
    EXPECT_EQ(parseDenseGridMultiple("1").value(), 1.0);
    EXPECT_EQ(parseDenseGridMultiple("1024").value(), 1024.0);
    EXPECT_EQ(parseDenseGridMultiple("1.25e-1").value(), 0.125);
    for (const char* text : {"0", "-1", "1025", "half", "0.5x", " ", "nan", "inf"}) {
        EXPECT_THROW((void)parseDenseGridMultiple(text), std::invalid_argument) << text;
    }
}

TEST(DirectConv1dExpression, DensePassStepsIsAPassTheKernelsHave) {
    EXPECT_FALSE(parseDensePassSteps(nullptr).has_value());
    EXPECT_FALSE(parseDensePassSteps("").has_value());
    for (const uint32_t steps : {1U, 2U, 4U, 8U, 16U}) {
        EXPECT_EQ(parseDensePassSteps(std::to_string(steps).c_str()).value(), steps);
    }
    for (const char* text : {"0", "3", "32", "-1", "4.0", "four", " 4", "4 ", "04", "+4"}) {
        EXPECT_THROW((void)parseDensePassSteps(text), std::invalid_argument) << text;
    }
}

// The one rule for which dense depthwise convolutions are the direct kernels' (the layer's and the stage's).
TEST(DirectConv1dExpression, DenseDepthwiseRule) {
    const uint32_t wide = DirectConv1d::kMaxWideKernelWidth, unkept = DirectConv1d::kChannelsLastUnkeptMaxTaps;
    // Stride 1 with the width kept: every width the wide kernels take, any dilation.
    EXPECT_TRUE(DirectConv1d::denseDepthwiseCovers(1, 1, 1, true));
    EXPECT_TRUE(DirectConv1d::denseDepthwiseCovers(wide, 1, 8, true));
    EXPECT_FALSE(DirectConv1d::denseDepthwiseCovers(wide + 1, 1, 1, true));
    // A stride, or a width that changes: the dense kernels, up to the taps their backward holds.
    EXPECT_TRUE(DirectConv1d::denseDepthwiseCovers(3, 2, 1, false));
    EXPECT_TRUE(DirectConv1d::denseDepthwiseCovers(3, 2, 1, true));   // a row of one value keeps its width at any stride
    EXPECT_TRUE(DirectConv1d::denseDepthwiseCovers(unkept, 1, 1, false));
    EXPECT_TRUE(DirectConv1d::denseDepthwiseCovers(unkept, 3, 4, false));
    EXPECT_FALSE(DirectConv1d::denseDepthwiseCovers(unkept + 1, 1, 1, false));
    EXPECT_FALSE(DirectConv1d::denseDepthwiseCovers(unkept + 1, 2, 1, true));
    // The dense backward has no geometry where the stride and the dilation share a factor.
    EXPECT_FALSE(DirectConv1d::denseDepthwiseCovers(3, 2, 2, false));
    EXPECT_FALSE(DirectConv1d::denseDepthwiseCovers(3, 6, 4, false));
    EXPECT_FALSE(DirectConv1d::denseDepthwiseCovers(0, 1, 1, true));
    EXPECT_FALSE(DirectConv1d::denseDepthwiseCovers(3, 0, 1, true));
    EXPECT_FALSE(DirectConv1d::denseDepthwiseCovers(3, 1, 0, true));
}

// A dense stage's forward on the dense channels-last kernel and on the ragged kernels with uniform rows: either gives
// the reference's values.
TEST(DirectConv1dExpression, DenseForwardMatchesOnEitherKernel) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(18342);
    const uint64_t n = 3, c = 16, w = 41, r = 5;
    const std::vector<float> x = randomValues(n * w * c, rng), filter = randomValues(c * r, rng), bias = randomValues(c, rng);
    const std::vector<float> expected =
        raggedReference(x, filter, bias, uniformOffsets(n, w), c, r, 1, 2, [](double v) { return std::max(v, 0.0); });
    for (const DenseKernels kernels : {DenseKernels::DENSE, DenseKernels::RAGGED}) {
        SCOPED_TRACE(kernels == DenseKernels::RAGGED ? "ragged kernels" : "dense kernel");
        setDenseForwardKernelsForTests(kernels);
        EXPECT_EQ(denseForwardKernels(), kernels);
        const Expression y = Expression::directConv1d(Expression::input("x"), Expression::input("w"), Expression::input("b"), r,
                                                      ConvolutionSpatial1d::explicitPadding(2, 2), c,
                                                      Expression::input(kDirectConv1dEpilogueInput).max(Expression(0.0)));
        FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
        StampedExecutionPlan plan = equation.stamp({{"x", toGpu(DataType::FP32, {n, w, c}, x, stream)},
                                                    {"w", toGpu(DataType::FP32, {c, r, 1}, filter, stream)},
                                                    {"b", toGpu(DataType::FP32, {c}, bias, stream)}},
                                                   stream);
        plan.run();
        stream.synchronize();
        const std::vector<float> got = fromGpu(plan.output("y"), stream);
        ASSERT_EQ(got.size(), expected.size());
        for (size_t i = 0; i < got.size(); ++i) ASSERT_NEAR(got[i], expected[i], tolerance(DataType::FP32, expected[i])) << "element " << i;
    }
    setDenseForwardKernelsForTests(std::nullopt);
}

TEST(DirectConv1dExpression, DenseConstantBiasIsAddedInTheKernel) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(18341);
    const uint64_t n = 2, c = 8, w = 20, r = 3;
    const std::vector<float> x = randomValues(n * w * c, rng);
    const std::vector<float> filter = randomValues(c * r, rng);
    const Expression y = Expression::directConv1d(Expression::input("x"), Expression::input("w"), Expression(0.25), r,
                                                  ConvolutionSpatial1d::causal(r), c);
    EXPECT_EQ(plannedKinds(y), std::vector<PhysicalExecutionStage::Kind>{PhysicalExecutionStage::Kind::DirectConv1d});
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
    StampedExecutionPlan plan =
        equation.stamp({{"x", toGpu(DataType::FP32, {n, w, c}, x, stream)}, {"w", toGpu(DataType::FP32, {c, r, 1}, filter, stream)}},
                       stream);
    plan.run();
    stream.synchronize();
    const std::vector<float> expected =
        raggedReference(x, filter, std::vector<float>(c, 0.25F), uniformOffsets(n, w), c, r, 1, r - 1, [](double v) { return v; });
    const std::vector<float> got = fromGpu(plan.output("y"), stream);
    ASSERT_EQ(got.size(), expected.size());
    for (size_t i = 0; i < got.size(); ++i) ASSERT_NEAR(got[i], expected[i], tolerance(DataType::FP32, expected[i]));
}

TEST(DirectConv1dExpression, RaggedMatchesTheReferenceAndReadsOnlyActiveValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(18342);

    const uint64_t batch = 4, capacity = 40, c = 16;
    // An empty row, a row shorter than the receptive field, 30 of 40 values active.
    const std::vector<uint64_t> host_offsets{0, 5, 5, 7, 30};
    struct Geometry {
        std::string name;
        uint64_t r, dilation, pre;
    };
    const std::vector<Geometry> geometries = {
        {"causal 4 taps", 4, 1, 3}, {"same 4 taps", 4, 1, 1}, {"causal 3 taps dilation 2", 3, 2, 4}, {"same 8 taps", 8, 1, 3}};
    constexpr float kUntouched = 512.0F;
    for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
        for (const Geometry& g : geometries) {
            for (const Activation& activation : activations()) {
                const bool everything = dtype == DataType::FP32 && &g == &geometries.front();
                if (!everything && activation.name != "none" && activation.name != "gelu") continue;
                SCOPED_TRACE(g.name + " " + TensorDescriptor::getElementTypeName(dtype) + " " + activation.name);
                std::vector<float> x = randomValues(capacity * c, rng);
                // Values past the active ones are NaN: no output may read them.
                for (uint64_t i = host_offsets.back() * c; i < x.size(); ++i) x[i] = std::numeric_limits<float>::quiet_NaN();
                const std::vector<float> filter = randomValues(c * g.r, rng);
                const std::vector<float> bias = randomValues(c, rng);

                const RaggedTensorDescriptor descriptor(dtype, {c}, batch, capacity, DataType::UINT32);
                const RaggedExpression input = RaggedExpression::input("x", "offsets", descriptor);
                std::optional<Expression> epilogue;
                if (activation.expression) epilogue = activation.expression(Expression::input(kDirectConv1dEpilogueInput));
                const RaggedExpression output = input.directConv1d(Expression::input("w"), Expression::input("b"), c, g.r,
                                                                   static_cast<uint32_t>(g.dilation),
                                                                   static_cast<uint32_t>(g.pre), c, epilogue);
                EXPECT_EQ(output.getDescriptor().getRowPartition(), input.getDescriptor().getRowPartition());
                EXPECT_EQ(output.getValuesDimensions(), (std::vector<uint64_t>{capacity, c}));

                Tensor offsets = offsetsToGpu(host_offsets, stream);
                RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch, capacity, DataType::UINT32));
                partition.setHostOffsets(host_offsets);
                Tensor y_tensor = toGpu(dtype, {capacity, c}, std::vector<float>(capacity * c, kUntouched), stream);

                FusedEquation equation =
                    FusedEquation::compile(Expression::outputs({{"y", output.getValues()}}).physicalOutputs(), 0);
                StampedExecutionPlan plan = equation.stamp({{"x", toGpu(dtype, {capacity, c}, x, stream)},
                                                            {"offsets", offsets},
                                                            {"w", toGpu(dtype, {c, 1, g.r}, filter, stream)},
                                                            {"b", toGpu(dtype, {c}, bias, stream)}},
                                                           stream,
                                                           {},
                                                           {{"y", y_tensor}});
                plan.run();
                stream.synchronize();

                std::vector<float> xs = x, fs = filter, bs = bias;
                for (float& v : xs) v = stored(dtype, v);
                for (float& v : fs) v = stored(dtype, v);
                for (float& v : bs) v = stored(dtype, v);
                const std::vector<float> expected =
                    raggedReference(xs, fs, bs, host_offsets, c, g.r, g.dilation, g.pre, activation.reference);
                const std::vector<float> got = fromGpu(plan.output("y"), stream);
                ASSERT_EQ(got.size(), capacity * c);
                for (size_t i = 0; i < expected.size(); ++i) {
                    ASSERT_NEAR(got[i], expected[i], tolerance(dtype, expected[i])) << "element " << i;
                }
                for (size_t i = expected.size(); i < got.size(); ++i) {
                    ASSERT_EQ(got[i], kUntouched) << "inactive element " << i << " was written";
                }
            }
        }
    }
}

TEST(DirectConv1dExpression, RaggedEmptyBatchWritesNothing) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const uint64_t batch = 2, capacity = 8, c = 4, r = 3;
    const RaggedTensorDescriptor descriptor(DataType::FP32, {c}, batch, capacity, DataType::UINT32);
    const RaggedExpression output = RaggedExpression::input("x", "offsets", descriptor)
                                        .directConv1d(Expression::input("w"), std::nullopt, c, r, 1, r - 1, c);
    const std::vector<uint64_t> host_offsets{0, 0, 0};
    Tensor offsets = offsetsToGpu(host_offsets, stream);
    RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch, capacity, DataType::UINT32));
    partition.setHostOffsets(host_offsets);
    Tensor y_tensor = toGpu(DataType::FP32, {capacity, c}, std::vector<float>(capacity * c, 7.0F), stream);
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", output.getValues()}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"x", toGpu(DataType::FP32, {capacity, c}, std::vector<float>(capacity * c, 1.0F), stream)},
                                                {"offsets", offsets},
                                                {"w", toGpu(DataType::FP32, {c, 1, r}, std::vector<float>(c * r, 1.0F), stream)}},
                                               stream,
                                               {},
                                               {{"y", y_tensor}});
    plan.run();
    stream.synchronize();
    for (float v : fromGpu(plan.output("y"), stream)) ASSERT_EQ(v, 7.0F);
}

TEST(DirectConv1dExpression, RaggedRejectsGeometryItDoesNotCover) {
    const RaggedTensorDescriptor descriptor(DataType::FP32, {8}, 2, 16, DataType::UINT32);
    const RaggedExpression input = RaggedExpression::input("x", "offsets", descriptor);
    const Expression w = Expression::input("w");
    // Pre-padding past the receptive field, zero dilation, channels not divisible by groups.
    EXPECT_THROW((void)input.directConv1d(w, std::nullopt, 8, 3, 1, 3, 8), std::invalid_argument);
    EXPECT_THROW((void)input.directConv1d(w, std::nullopt, 8, 3, 0, 0, 8), std::invalid_argument);
    EXPECT_THROW((void)input.directConv1d(w, std::nullopt, 8, 3, 1, 2, 3), std::invalid_argument);
}

// Channel mixing on ragged values: one GEMM into tap planes, then the fold (RaggedExpression::mixConv1d).
namespace {

// Multiples of 1/4 in [-1, 1]: sums of up to 15 products of two of them are exact in BF16, and of any count the tests
// use in FP32, so the tap planes a GEMM stores are exactly the products' sums.
std::vector<float> quarterValues(size_t count, std::mt19937& rng) {
    std::uniform_int_distribution<int> dist(-4, 4);
    std::vector<float> values(count);
    for (float& value : values) value = static_cast<float>(dist(rng)) / 4.0F;
    return values;
}

// y[t, co] = act(bias[co] + sum over k, ci of planes[ci, k * C_out + co] * x[t - pre + k * dilation, ci]), a tap
// outside t's row reading zero.
std::vector<float> mixReference(const std::vector<float>& x,
                                const std::vector<float>& planes,
                                const std::vector<float>& bias,  // empty: none
                                const std::vector<uint64_t>& offsets,
                                uint64_t c_in,
                                uint64_t c_out,
                                uint64_t r,
                                uint64_t dilation,
                                uint64_t pre,
                                const std::function<double(double)>& act) {
    std::vector<float> y(offsets.back() * c_out);
    for (size_t row = 0; row + 1 < offsets.size(); ++row) {
        for (uint64_t t = offsets[row]; t < offsets[row + 1]; ++t) {
            for (uint64_t co = 0; co < c_out; ++co) {
                double sum = bias.empty() ? 0.0 : bias[co];
                for (uint64_t k = 0; k < r; ++k) {
                    const int64_t p = static_cast<int64_t>(t) - static_cast<int64_t>(pre) + static_cast<int64_t>(k * dilation);
                    if (p < static_cast<int64_t>(offsets[row]) || p >= static_cast<int64_t>(offsets[row + 1])) continue;
                    for (uint64_t ci = 0; ci < c_in; ++ci) {
                        sum += static_cast<double>(planes[ci * (r * c_out) + k * c_out + co]) * x[static_cast<uint64_t>(p) * c_in + ci];
                    }
                }
                y[t * c_out + co] = static_cast<float>(act(sum));
            }
        }
    }
    return y;
}

// The stages the compiler plans for a ragged output: offsets UINT32, every other input value_dtype.
std::vector<PhysicalExecutionStage> plannedRaggedStages(const Expression& y, DataType value_dtype, PhysicalOutputs* resolved = nullptr) {
    PhysicalOutputs outputs = Expression::outputs({{"y", y}}).physicalOutputs();
    std::vector<DataType> dtypes(outputs.expr->numInputs(), value_dtype);
    for (const NamedInput& input : outputs.expr->inputs) {
        if (input.name == "offsets") dtypes.at(input.slot) = DataType::UINT32;
    }
    resolveOutputsDTypesInPlace(outputs, dtypes);
    std::vector<PhysicalExecutionStage> stages = planStagesForTest(outputs);
    if (resolved != nullptr) *resolved = std::move(outputs);
    return stages;
}

size_t countNamed(const std::vector<std::string>& names, const std::string& name) {
    return static_cast<size_t>(std::count(names.begin(), names.end(), name));
}

// What a plan's stage of this kind says it runs on (StageIoDiagnostic::detail): a mixing stage's is
// kRaggedMixOnDirectKernels or kRaggedMixOnGemms (RaggedMixConv1dDirect.h).
std::string stageDetail(const StampedExecutionPlan& plan, const std::string& kind) {
    const std::vector<std::string> kinds = plan.stageKindNames();
    const std::vector<StageIoDiagnostic> io = plan.stageIoDiagnostics();
    for (size_t i = 0; i < kinds.size() && i < io.size(); ++i) {
        if (kinds[i] == kind) return io[i].detail;
    }
    return "no " + kind + " stage";
}

// The kernel a plan's stage of this kind runs (StageIoDiagnostic::executable): a mixing forward's on the kernels, 0
// until it is compiled.
uintptr_t stageExecutable(const StampedExecutionPlan& plan, const std::string& kind) {
    const std::vector<std::string> kinds = plan.stageKindNames();
    const std::vector<StageIoDiagnostic> io = plan.stageIoDiagnostics();
    for (size_t i = 0; i < kinds.size() && i < io.size(); ++i) {
        if (kinds[i] == kind) return io[i].executable;
    }
    return 0;
}

// Whether the plan's first stage of the kind names a tensor of the role among its reads or its writes.
bool stageNames(const StampedExecutionPlan& plan, const std::string& kind, const std::string& role, bool among_reads) {
    const std::vector<std::string> kinds = plan.stageKindNames();
    const std::vector<StageIoDiagnostic> io = plan.stageIoDiagnostics();
    for (size_t i = 0; i < kinds.size() && i < io.size(); ++i) {
        if (kinds[i] != kind) continue;
        const std::vector<StageTensorDiagnostic>& tensors = among_reads ? io[i].reads : io[i].writes;
        return std::any_of(tensors.begin(), tensors.end(), [&](const StageTensorDiagnostic& tensor) { return tensor.role == role; });
    }
    return false;
}
// A training pair's plans are linked: the forward stores the pre-activation it keeps exactly where the backward reads it.
bool forwardStoresThePreactivation(const StampedExecutionPlan& forward_plan, const StampedExecutionPlan& backward_plan) {
    const bool stored = stageNames(forward_plan, "DirectConv1d", "preactivation", false);
    EXPECT_EQ(stored, stageNames(backward_plan, "DirectConv1dBackward", "derivative_at", true));
    return stored;
}

}  // namespace

// The expression is a GEMM into tap planes and a fold without a filter; the plan joins the two into one stage
// (EquationCompiler's fuseMixConv1dStages).
TEST(DirectConv1dExpression, MixingIsAGemmAndAFoldThatThePlanJoins) {
    using Kind = PhysicalExecutionStage::Kind;
    const uint64_t batch = 4, capacity = 40, c_in = 12, c_out = 20, r = 4;
    const RaggedTensorDescriptor descriptor(DataType::BF16, {c_in}, batch, capacity, DataType::UINT32);
    const RaggedExpression input = RaggedExpression::input("x", "offsets", descriptor);
    const Expression gelu = Expression::input(kDirectConv1dEpilogueInput).gelu();
    const RaggedExpression output = input.mixConv1d(Expression::input("w"), Expression::input("b"), c_out, r, 1, 3, gelu);
    EXPECT_EQ(output.getDescriptor().getRowPartition(), input.getDescriptor().getRowPartition());
    EXPECT_EQ(output.getValuesDimensions(), (std::vector<uint64_t>{capacity, c_out}));

    // The joined stage's inputs: x, the filter, the bias, the offsets.
    const std::vector<PhysicalExecutionStage> stages = plannedRaggedStages(output.getValues(), DataType::BF16);
    ASSERT_EQ(stages.size(), 1U);
    ASSERT_EQ(stages[0].kind, Kind::DirectConv1d);
    EXPECT_EQ(stages[0].input_value_ids.size(), 4U);
    const std::shared_ptr<CompiledDirectConv1d> mix = compileDirectConv1dStage(stages[0].expr);
    EXPECT_TRUE(mix->mix);
    EXPECT_FALSE(mix->fold);
    EXPECT_TRUE(mix->ragged());
    EXPECT_TRUE(mix->hasBiasTensor());
    EXPECT_EQ(mix->output_channels, c_out);
    EXPECT_EQ(mix->kernel_width, r);
    EXPECT_EQ(mix->groups, 1U);
    EXPECT_EQ(mix->input_dtype, DataType::BF16);
    EXPECT_EQ(mix->filter_dtype, DataType::BF16);
    EXPECT_EQ(mix->output_dtype, DataType::BF16);
    EXPECT_EQ(mix->outputDims({capacity, c_in}, {c_in, r * c_out}), (std::vector<uint64_t>{capacity, c_out}));
    // The GEMM's multiply-adds for the R planes, and the fold's R adds.
    EXPECT_EQ(mix->flopsPerOutputElement({c_in, r * c_out}), 2 * c_in * r + r);
    // Planes are not its values: it takes x [A, C_in] with the filter [C_in, R * C_out].
    EXPECT_THROW((void)mix->outputDims({capacity, r * c_out}, {c_in, r * c_out}), std::runtime_error);

    // The fold alone, of planes no GEMM of the plan made: the planes, the bias, the offsets. No filter.
    const RaggedTensorDescriptor planes_descriptor(DataType::BF16, {r * c_out}, batch, capacity, DataType::UINT32);
    const RaggedExpression folded =
        RaggedExpression::input("p", "offsets", planes_descriptor).foldTapPlanes(Expression::input("b"), c_out, r, 1, 3, gelu);
    const std::vector<PhysicalExecutionStage> fold_stages = plannedRaggedStages(folded.getValues(), DataType::BF16);
    ASSERT_EQ(fold_stages.size(), 1U);
    ASSERT_EQ(fold_stages[0].kind, Kind::DirectConv1d);
    EXPECT_EQ(fold_stages[0].input_value_ids.size(), 3U);
    const std::shared_ptr<CompiledDirectConv1d> fold = compileDirectConv1dStage(fold_stages[0].expr);
    EXPECT_TRUE(fold->fold);
    EXPECT_FALSE(fold->mix);
    EXPECT_TRUE(fold->ragged());
    EXPECT_TRUE(fold->hasBiasTensor());
    EXPECT_EQ(fold->input_channels, r * c_out);
    EXPECT_EQ(fold->output_channels, c_out);
    EXPECT_EQ(fold->kernel_width, r);
    EXPECT_EQ(fold->groups, 1U);
    EXPECT_EQ(fold->input_dtype, DataType::BF16);
    EXPECT_EQ(fold->output_dtype, DataType::BF16);
    EXPECT_EQ(fold->outputDims({capacity, r * c_out}, {}), (std::vector<uint64_t>{capacity, c_out}));
    EXPECT_EQ(fold->flopsPerOutputElement({}), r);
    EXPECT_THROW((void)fold->outputDims({capacity, c_out}, {}), std::runtime_error);

    // Without a bias the joined stage's inputs are x, the filter and the offsets.
    const RaggedExpression plain = input.mixConv1d(Expression::input("w"), std::nullopt, c_out, r, 1, 3);
    const std::vector<PhysicalExecutionStage> plain_stages = plannedRaggedStages(plain.getValues(), DataType::BF16);
    ASSERT_EQ(plain_stages.size(), 1U);
    ASSERT_EQ(plain_stages[0].kind, Kind::DirectConv1d);
    EXPECT_EQ(plain_stages[0].input_value_ids.size(), 3U);
    EXPECT_FALSE(compileDirectConv1dStage(plain_stages[0].expr)->hasBiasTensor());

    // The fold survives serialization, and is another expression than a convolution with a filter.
    const ExpressionDefinition definition = ExpressionDefinition::fromOutputs(Expression::outputs({{"y", output.getValues()}}));
    const ExpressionDefinition loaded = ExpressionDefinition::deserialize(definition.architectureJson());
    EXPECT_EQ(loaded.architectureJson(), definition.architectureJson());
    EXPECT_EQ(canonicalize(loaded.outputs), canonicalize(definition.outputs));
    EXPECT_NE(canonicalize(definition.outputs).find("direct_conv1d_fold=1;"), std::string::npos);
    EXPECT_NE(definition.architectureJson().dump().find("direct_conv1d_fold"), std::string::npos);

}

TEST(DirectConv1dExpression, MixingRejectsValuesThatAreNotItsPlanes) {
    const RaggedTensorDescriptor descriptor(DataType::FP32, {24}, 2, 16, DataType::UINT32);
    const RaggedExpression planes = RaggedExpression::input("p", "offsets", descriptor);
    // 24 channels are 3 planes of 8 or 4 of 6, not 4 of 8; pre-padding past the receptive field; zero dilation.
    EXPECT_NO_THROW((void)planes.foldTapPlanes(std::nullopt, 8, 3, 1, 2));
    EXPECT_NO_THROW((void)planes.foldTapPlanes(std::nullopt, 6, 4, 2, 6));
    EXPECT_THROW((void)planes.foldTapPlanes(std::nullopt, 8, 4, 1, 3), std::invalid_argument);
    EXPECT_THROW((void)planes.foldTapPlanes(std::nullopt, 8, 3, 1, 3), std::invalid_argument);
    EXPECT_THROW((void)planes.foldTapPlanes(std::nullopt, 8, 3, 0, 0), std::invalid_argument);
    EXPECT_THROW((void)planes.foldTapPlanes(std::nullopt, 0, 3, 1, 0), std::invalid_argument);
    EXPECT_THROW((void)planes.mixConv1d(Expression::input("w"), std::nullopt, 0, 3, 1, 0), std::invalid_argument);
}

TEST(DirectConv1dExpression, MixingMatchesTheReferenceAndWritesOnlyActiveValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(18531);

    const uint64_t batch = 4, capacity = 40, c_in = 12, c_out = 20;
    // An empty row, a row shorter than the receptive field, 30 of 40 values active.
    const std::vector<uint64_t> host_offsets{0, 5, 5, 7, 30};
    struct Geometry {
        std::string name;
        uint64_t r, dilation, pre;
    };
    const std::vector<Geometry> geometries = {{"causal 4 taps", 4, 1, 3},
                                              {"same 4 taps", 4, 1, 1},
                                              {"causal 3 taps dilation 2", 3, 2, 4},
                                              {"same 8 taps", 8, 1, 3},
                                              {"1 tap", 1, 1, 0}};
    struct Numeric {
        std::string name;
        DataType dtype;
        std::optional<DataType> compute;
    };
    // The storage dtype's default compute type, and the convolution's other one (the first geometry only).
    const std::vector<Numeric> numerics = {{"fp32", DataType::FP32, std::nullopt},
                                           {"bf16", DataType::BF16, std::nullopt},
                                           {"fp32 on tf32", DataType::FP32, DataType::TF32},
                                           {"bf16 on fp32", DataType::BF16, DataType::FP32}};
    constexpr float kUntouched = 512.0F;
    for (const Geometry& g : geometries) {
        for (const Numeric& numeric : numerics) {
            if (numeric.compute.has_value() && &g != &geometries.front()) continue;
            const DataType dtype = numeric.dtype;
            for (const Activation& activation : activations()) {
                const bool everything = dtype == DataType::FP32 && !numeric.compute.has_value() && &g == &geometries.front();
                if (!everything && activation.name != "none" && activation.name != "gelu") continue;
                // The first geometry's "none" also runs without a bias: the fold's bias is then a constant.
                for (const bool with_bias : {true, false}) {
                    if (!with_bias && (activation.name != "none" || &g != &geometries.front())) continue;
                    SCOPED_TRACE(g.name + " " + numeric.name + " " + activation.name + (with_bias ? "" : " no bias"));
                    std::vector<float> x = quarterValues(capacity * c_in, rng);
                    // Values past the active ones are NaN: no output may come from them.
                    for (uint64_t i = host_offsets.back() * c_in; i < x.size(); ++i) x[i] = std::numeric_limits<float>::quiet_NaN();
                    const std::vector<float> planes = quarterValues(c_in * g.r * c_out, rng);
                    const std::vector<float> bias = with_bias ? randomValues(c_out, rng) : std::vector<float>{};

                    const RaggedTensorDescriptor descriptor(dtype, {c_in}, batch, capacity, DataType::UINT32);
                    const RaggedExpression input = RaggedExpression::input("x", "offsets", descriptor);
                    std::optional<Expression> epilogue;
                    if (activation.expression) epilogue = activation.expression(Expression::input(kDirectConv1dEpilogueInput));
                    const RaggedExpression output =
                        input.mixConv1d(Expression::input("w"), with_bias ? std::optional<Expression>(Expression::input("b")) : std::nullopt,
                                        c_out, g.r, static_cast<uint32_t>(g.dilation), static_cast<uint32_t>(g.pre), epilogue, numeric.compute);

                    Tensor offsets = offsetsToGpu(host_offsets, stream);
                    RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch, capacity, DataType::UINT32));
                    partition.setHostOffsets(host_offsets);
                    Tensor y_tensor = toGpu(dtype, {capacity, c_out}, std::vector<float>(capacity * c_out, kUntouched), stream);

                    FusedEquation equation =
                        FusedEquation::compile(Expression::outputs({{"y", output.getValues()}}).physicalOutputs(), 0);
                    std::unordered_map<std::string, Tensor> inputs = {{"x", toGpu(dtype, {capacity, c_in}, x, stream)},
                                                                      {"offsets", offsets},
                                                                      {"w", toGpu(dtype, {c_in, g.r * c_out}, planes, stream)}};
                    if (with_bias) inputs.emplace("b", toGpu(dtype, {c_out}, bias, stream));
                    StampedExecutionPlan plan = equation.stamp(inputs, stream, {}, {{"y", y_tensor}});
                    const std::vector<std::string> kinds = plan.stageKindNames();
                    // The GEMM and the fold are one stage.
                    EXPECT_EQ(countNamed(kinds, "Matmul"), 0U);
                    EXPECT_EQ(countNamed(kinds, "DirectConv1d"), 1U);
                    EXPECT_EQ(countNamed(kinds, "FusedKernel"), 0U);
                    plan.run();
                    stream.synchronize();

                    std::vector<float> xs = x, bs = bias;
                    for (float& v : xs) v = stored(dtype, v);
                    for (float& v : bs) v = stored(dtype, v);
                    const std::vector<float> expected =
                        mixReference(xs, planes, bs, host_offsets, c_in, c_out, g.r, g.dilation, g.pre, activation.reference);
                    const std::vector<float> got = fromGpu(plan.output("y"), stream);
                    ASSERT_EQ(got.size(), capacity * c_out);
                    for (size_t i = 0; i < expected.size(); ++i) {
                        ASSERT_NEAR(got[i], expected[i], tolerance(dtype, expected[i])) << "element " << i;
                    }
                    for (size_t i = expected.size(); i < got.size(); ++i) {
                        ASSERT_EQ(got[i], kUntouched) << "inactive element " << i << " was written";
                    }
                }
            }
        }
    }
}

// As the layers stamp, with plan temporaries in the stream's arena: the tap planes are not one, they are a chunk in the
// joined stage's scratch. More channels than a packet, and rows that end inside one.
TEST(DirectConv1dExpression, MixingRunsWithItsPlanesInItsStagesScratch) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(18532);
    const uint64_t batch = 3, capacity = 64, c_in = 48, c_out = 40, r = 3;
    const std::vector<uint64_t> host_offsets{0, 17, 18, 51};
    const DataType dtype = DataType::FP32;
    const std::vector<float> x = quarterValues(capacity * c_in, rng);
    const std::vector<float> planes = quarterValues(c_in * r * c_out, rng);
    const std::vector<float> bias = randomValues(c_out, rng);

    const RaggedTensorDescriptor descriptor(dtype, {c_in}, batch, capacity, DataType::UINT32);
    const RaggedExpression output = RaggedExpression::input("x", "offsets", descriptor)
                                        .mixConv1d(Expression::input("w"), Expression::input("b"), c_out, r, 1, 1,
                                                   Expression::input(kDirectConv1dEpilogueInput).max(Expression(0.0)));
    Tensor offsets = offsetsToGpu(host_offsets, stream);
    RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch, capacity, DataType::UINT32));
    partition.setHostOffsets(host_offsets);
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", output.getValues()}}).physicalOutputs(), 0);
    const std::unordered_map<std::string, Tensor> inputs = {{"x", toGpu(dtype, {capacity, c_in}, x, stream)},
                                                            {"offsets", offsets},
                                                            {"w", toGpu(dtype, {c_in, r * c_out}, planes, stream)},
                                                            {"b", toGpu(dtype, {c_out}, bias, stream)}};
    const std::vector<float> expected =
        mixReference(x, planes, bias, host_offsets, c_in, c_out, r, 1, 1, [](double z) { return std::max(z, 0.0); });
    std::vector<float> first;
    for (const bool temporaries : {false, true}) {
        SCOPED_TRACE(temporaries ? "with plan temporaries in the stream's arena" : "without plan temporaries");
        std::optional<ScopedPlanTemporaries> scope;
        if (temporaries) scope.emplace();
        StampedExecutionPlan plan = equation.stamp(inputs, stream);
        // The GEMM and the fold are one stage, and the planes a chunk in its scratch: no plan temporary their size.
        if (temporaries) EXPECT_LT(scope->packedBytes(), capacity * r * c_out * sizeof(float));
        scope.reset();
        plan.run();
        stream.synchronize();
        const std::vector<float> got = fromGpu(plan.output("y"), stream);
        ASSERT_GE(got.size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            ASSERT_NEAR(got[i], expected[i], tolerance(dtype, expected[i])) << "element " << i;
        }
        // The same sums in the same order either way.
        if (first.empty()) {
            first = got;
        } else {
            EXPECT_EQ(std::memcmp(first.data(), got.data(), expected.size() * sizeof(float)), 0);
        }
    }
}

TEST(DirectConv1dExpression, MixingAnEmptyBatchWritesNothing) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const uint64_t batch = 2, capacity = 8, c_in = 4, c_out = 6, r = 3;
    const RaggedTensorDescriptor descriptor(DataType::FP32, {c_in}, batch, capacity, DataType::UINT32);
    const RaggedExpression output =
        RaggedExpression::input("x", "offsets", descriptor).mixConv1d(Expression::input("w"), std::nullopt, c_out, r, 1, r - 1);
    const std::vector<uint64_t> host_offsets{0, 0, 0};
    Tensor offsets = offsetsToGpu(host_offsets, stream);
    RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch, capacity, DataType::UINT32));
    partition.setHostOffsets(host_offsets);
    Tensor y_tensor = toGpu(DataType::FP32, {capacity, c_out}, std::vector<float>(capacity * c_out, 7.0F), stream);
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", output.getValues()}}).physicalOutputs(), 0);
    StampedExecutionPlan plan =
        equation.stamp({{"x", toGpu(DataType::FP32, {capacity, c_in}, std::vector<float>(capacity * c_in, 1.0F), stream)},
                        {"offsets", offsets},
                        {"w", toGpu(DataType::FP32, {c_in, r * c_out}, std::vector<float>(c_in * r * c_out, 1.0F), stream)}},
                       stream,
                       {},
                       {{"y", y_tensor}});
    plan.run();
    stream.synchronize();
    for (float v : fromGpu(plan.output("y"), stream)) ASSERT_EQ(v, 7.0F);
}

namespace {

struct Gradients {
    std::vector<float> dx, dw, db;
};

// Ragged depthwise, taps inside the value's row only.
Gradients raggedBackwardReference(const std::vector<float>& x,
                                  const std::vector<float>& filter,
                                  const std::vector<float>& bias,
                                  const std::vector<float>& dy,
                                  const std::vector<uint64_t>& offsets,
                                  uint64_t c,
                                  uint64_t r,
                                  uint64_t dilation,
                                  uint64_t pre,
                                  const std::function<double(double)>& derivative) {
    std::vector<double> dx(offsets.back() * c, 0.0), dw(c * r, 0.0), db(c, 0.0);
    for (size_t row = 0; row + 1 < offsets.size(); ++row) {
        const int64_t begin = static_cast<int64_t>(offsets[row]), end = static_cast<int64_t>(offsets[row + 1]);
        for (int64_t t = begin; t < end; ++t) {
            for (uint64_t ch = 0; ch < c; ++ch) {
                double z = bias.empty() ? 0.0 : bias[ch];
                for (uint64_t k = 0; k < r; ++k) {
                    const int64_t p = t - static_cast<int64_t>(pre) + static_cast<int64_t>(k * dilation);
                    if (p >= begin && p < end) z += static_cast<double>(filter[ch * r + k]) * x[p * c + ch];
                }
                const double dz = dy[t * c + ch] * derivative(z);
                db[ch] += dz;
                for (uint64_t k = 0; k < r; ++k) {
                    const int64_t p = t - static_cast<int64_t>(pre) + static_cast<int64_t>(k * dilation);
                    if (p < begin || p >= end) continue;
                    dw[ch * r + k] += dz * x[p * c + ch];
                    dx[p * c + ch] += dz * filter[ch * r + k];
                }
            }
        }
    }
    return {std::vector<float>(dx.begin(), dx.end()), std::vector<float>(dw.begin(), dw.end()), std::vector<float>(db.begin(), db.end())};
}

// Sums of many terms: the tolerance grows with the sum of the terms' magnitudes, which `scale` stands for.
void expectNear(const std::vector<float>& got, const std::vector<float>& expected, DataType dtype, float scale, const char* what) {
    ASSERT_GE(got.size(), expected.size()) << what;
    for (size_t i = 0; i < expected.size(); ++i) {
        const float relative = dtype == DataType::FP32 ? 1e-4F : 1.6e-2F;
        ASSERT_NEAR(got[i], expected[i], relative * std::max({1.0F, std::fabs(expected[i]), scale})) << what << " element " << i;
    }
}

std::vector<float> storedAll(DataType dtype, std::vector<float> values) {
    for (float& v : values) v = stored(dtype, v);
    return values;
}

size_t countKind(const PhysicalOutputs& outputs, PhysicalExecutionStage::Kind kind, size_t* stage_outputs = nullptr) {
    PhysicalOutputs resolved = outputs;
    resolveOutputsDTypesInPlace(resolved, std::vector<DataType>(resolved.expr->numInputs(), DataType::FP32));
    size_t count = 0;
    for (const PhysicalExecutionStage& stage : planStagesForTest(resolved)) {
        if (stage.kind != kind) continue;
        ++count;
        if (stage_outputs != nullptr) *stage_outputs = stage.outputs.size();
    }
    return count;
}

}  // namespace

TEST(DirectConv1dExpression, EveryEpilogueHasItsDerivative) {
    const Expression z = Expression::input(kDirectConv1dEpilogueInput);
    for (const Activation& activation : activations()) {
        SCOPED_TRACE(activation.name);
        const DirectConv1d::Epilogue epilogue =
            activation.expression ? directConv1dKernelEpilogue(activation.expression(z), DataType::FP32) : directConv1dKernelEpilogue(z, DataType::FP32);
        if (!activation.expression) {
            EXPECT_TRUE(epilogue.derivative.empty());  // 1: the backward does not recompute the convolution
            EXPECT_TRUE(epilogue.derivative_statements.empty());
            continue;
        }
        EXPECT_FALSE(epilogue.derivative.empty());
        ASSERT_FALSE(epilogue.derivative_statements.empty());
        EXPECT_NE(epilogue.derivative_statements.front().find("{acc} + {e0}"), std::string::npos);
    }
    // tanh's derivative reads the forward's output: its statements recompute it.
    const DirectConv1d::Epilogue tanh_epilogue = directConv1dKernelEpilogue(z.tanh(), 0.0);
    bool recomputes_tanh = false;
    for (const std::string& statement : tanh_epilogue.derivative_statements) recomputes_tanh |= statement.find("tanhf(") != std::string::npos;
    EXPECT_TRUE(recomputes_tanh);
}

TEST(DirectConv1dExpression, GradientsAreOneStageWithEveryRoute) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression w = Expression::input("w", DataType::FP32, DataType::FP32);
    const Expression b = Expression::input("b", DataType::FP32, DataType::FP32);
    const Expression y = Expression::directConv1d(x, w, b, 4, ConvolutionSpatial1d::causal(4), 8,
                                                  Expression::input(kDirectConv1dEpilogueInput).gelu());
    PhysicalOutputs forward = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(forward, std::vector<DataType>(forward.expr->numInputs(), DataType::FP32));
    const std::unordered_map<std::string, std::vector<uint64_t>> dims = {{"x", {2, 20, 8}}, {"w", {8, 4, 1}}, {"b", {8}}};
    size_t outputs = 0;
    EXPECT_EQ(countKind(buildSelfContainedBackwardOutputs(forward, {"x", "w", "b"}, std::string("dy"), dims), PhysicalExecutionStage::Kind::DirectConv1dBackward,
                        &outputs),
              1U);
    EXPECT_EQ(outputs, 3U);
    EXPECT_EQ(countKind(buildSelfContainedBackwardOutputs(forward, {"w"}, std::string("dy"), dims), PhysicalExecutionStage::Kind::DirectConv1dBackward, &outputs),
              1U);
    EXPECT_EQ(outputs, 1U);
}

// Runs body with a dense backward on the ragged kernels and then on the dense ones (where they can: up to
// DirectConv1d::kMaxKernelWidth taps).
static void onEitherDenseBackward(const std::function<void()>& body) {
    for (const DenseKernels kernels : {DenseKernels::RAGGED, DenseKernels::DENSE}) {
        SCOPED_TRACE(kernels == DenseKernels::RAGGED ? "ragged backward kernels" : "dense backward kernels");
        setDenseBackwardKernelsForTests(kernels);
        body();
    }
    setDenseBackwardKernelsForTests(std::nullopt);
}

static void denseGradientsMatchTheReference() {
    Stream stream(0);
    std::mt19937 rng(1836);
    struct Geometry {
        std::string name;
        uint64_t n, c, w, r;
        ConvolutionSpatial1d spatial;
    };
    const std::vector<Geometry> geometries = {
        {"causal", 3, 8, 37, 4, ConvolutionSpatial1d::causal(4)},
        {"same dilation 2", 2, 16, 40, 3, ConvolutionSpatial1d::explicitPadding(2, 2, 1, 2)},
        {"causal 70 taps", 2, 8, 96, 70, ConvolutionSpatial1d::causal(70)},
    };
    for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
        for (const Geometry& g : geometries) {
            for (const Activation& activation : activations()) {
                for (const bool with_bias : {true, false}) {
                    const bool everything = dtype == DataType::FP32 && &g == &geometries.front() && with_bias;
                    if (!everything && activation.name != "none" && activation.name != "gelu") continue;
                    if (!with_bias && activation.name != "gelu") continue;
                    SCOPED_TRACE(g.name + " " + TensorDescriptor::getElementTypeName(dtype) + " " + activation.name +
                                 (with_bias ? " bias" : ""));
                    const std::vector<float> x = storedAll(dtype, randomValues(g.n * g.w * g.c, rng));
                    const std::vector<float> filter = storedAll(dtype, randomValues(g.c * g.r, rng));
                    const std::vector<float> bias = with_bias ? storedAll(dtype, randomValues(g.c, rng)) : std::vector<float>{};
                    const std::vector<float> dy = storedAll(dtype, randomValues(g.n * g.w * g.c, rng));

                    std::optional<Expression> b_expr;
                    if (with_bias) b_expr = Expression::input("b");
                    std::optional<Expression> epilogue;
                    if (activation.expression) epilogue = activation.expression(Expression::input(kDirectConv1dEpilogueInput));
                    const Expression y = Expression::directConv1d(Expression::input("x"), Expression::input("w"), b_expr, g.r, g.spatial, g.c,
                                                                  epilogue);
                    FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
                    std::vector<std::string> wrt = {"x", "w"};
                    if (with_bias) wrt.push_back("b");
                    FusedEquation backward = forward.compileBackward(wrt, "dy");

                    std::unordered_map<std::string, Tensor> inputs = {{"x", toGpu(dtype, {g.n, g.w, g.c}, x, stream)},
                                                                      {"w", toGpu(dtype, {g.c, g.r, 1}, filter, stream)},
                                                                      {"dy", toGpu(dtype, {g.n, g.w, g.c}, dy, stream)}};
                    if (with_bias) inputs.emplace("b", toGpu(dtype, {g.c}, bias, stream));
                    StampedExecutionPlan plan = backward.stamp(inputs, stream);
                    // The stage writes each gradient into the tensor handed out: no copy after it (the shape-deferred
                    // template's placeholder made w_grad and b_grad look like duplicates of x_grad, 2265).
                    EXPECT_EQ(plan.outputCopyCountForDiagnostics(), 0u);
                    plan.run();
                    stream.synchronize();

                    const Gradients expected =
                        raggedBackwardReference(x, filter, bias, dy, uniformOffsets(g.n, g.w), g.c, g.r,
                                                static_cast<uint64_t>(g.spatial.dilation), static_cast<uint64_t>(g.spatial.pre_padding),
                                                activation.derivative);
                    const float scale = static_cast<float>(g.n * g.w) * 0.25F;  // dW / dBias: N * W terms of about 0.25
                    expectNear(fromGpu(plan.output("x_grad"), stream), expected.dx, dtype, 1.0F, "dX");
                    expectNear(fromGpu(plan.output("w_grad"), stream), expected.dw, dtype, scale, "dW");
                    if (with_bias) expectNear(fromGpu(plan.output("b_grad"), stream), expected.db, dtype, scale, "dBias");
                }
            }
        }
    }
}

TEST(DirectConv1dExpression, DenseGradientsMatchTheReference) {
    REQUIRE_CUDA_DEVICE();
    onEitherDenseBackward(denseGradientsMatchTheReference);
}

static void oneGradientAloneAndRepeatedRunsAreBitwiseEqual() {
    Stream stream(0);
    std::mt19937 rng(18361);
    const uint64_t n = 4, c = 16, w = 300, r = 4;
    const ConvolutionSpatial1d spatial = ConvolutionSpatial1d::causal(r);
    const std::vector<float> x = randomValues(n * w * c, rng), filter = randomValues(c * r, rng), bias = randomValues(c, rng),
                             dy = randomValues(n * w * c, rng);
    const Expression y = Expression::directConv1d(Expression::input("x"), Expression::input("w"), Expression::input("b"), r, spatial, c,
                                                  Expression::input(kDirectConv1dEpilogueInput).gelu());
    FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
    const std::unordered_map<std::string, Tensor> inputs = {{"x", toGpu(DataType::FP32, {n, w, c}, x, stream)},
                                                            {"w", toGpu(DataType::FP32, {c, r, 1}, filter, stream)},
                                                            {"b", toGpu(DataType::FP32, {c}, bias, stream)},
                                                            {"dy", toGpu(DataType::FP32, {n, w, c}, dy, stream)}};
    const Gradients expected =
        raggedBackwardReference(x, filter, bias, dy, uniformOffsets(n, w), c, r, 1, r - 1, activations()[2].derivative);
    for (const std::string& only : {std::string("x"), std::string("w"), std::string("b")}) {
        SCOPED_TRACE(only);
        StampedExecutionPlan plan = forward.compileBackward({only}, "dy").stamp(inputs, stream);
        plan.run();
        stream.synchronize();
        const std::vector<float> first = fromGpu(plan.output(only + "_grad"), stream);
        expectNear(first, only == "x" ? expected.dx : only == "w" ? expected.dw : expected.db, DataType::FP32, n * w * 0.25F, "gradient");
        plan.run();
        stream.synchronize();
        const std::vector<float> second = fromGpu(plan.output(only + "_grad"), stream);
        ASSERT_EQ(first.size(), second.size());
        EXPECT_EQ(std::memcmp(first.data(), second.data(), first.size() * sizeof(float)), 0) << "not bitwise reproducible";
    }
}

TEST(DirectConv1dExpression, OneGradientAloneAndRepeatedRunsAreBitwiseEqual) {
    REQUIRE_CUDA_DEVICE();
    onEitherDenseBackward(oneGradientAloneAndRepeatedRunsAreBitwiseEqual);
}

TEST(DirectConv1dExpression, RaggedGradientsMatchTheReferenceAndTouchOnlyActiveValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(18362);
    const uint64_t batch = 4, capacity = 40, c = 16;
    const std::vector<uint64_t> host_offsets{0, 5, 5, 7, 30};
    const uint64_t active = host_offsets.back();
    struct Geometry {
        std::string name;
        uint64_t r, dilation, pre;
    };
    const std::vector<Geometry> geometries = {
        {"causal 4 taps", 4, 1, 3}, {"same 4 taps", 4, 1, 1}, {"causal 3 taps dilation 2", 3, 2, 4}, {"same 8 taps", 8, 1, 3}};
    constexpr float kUntouched = 512.0F;
    for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
        for (const Geometry& g : geometries) {
            for (const Activation& activation : activations()) {
                const bool everything = dtype == DataType::FP32 && &g == &geometries.front();
                if (!everything && activation.name != "none" && activation.name != "gelu") continue;
                SCOPED_TRACE(g.name + " " + TensorDescriptor::getElementTypeName(dtype) + " " + activation.name);
                std::vector<float> x = storedAll(dtype, randomValues(capacity * c, rng));
                std::vector<float> dy = storedAll(dtype, randomValues(capacity * c, rng));
                for (uint64_t i = active * c; i < x.size(); ++i) x[i] = dy[i] = std::numeric_limits<float>::quiet_NaN();
                const std::vector<float> filter = storedAll(dtype, randomValues(c * g.r, rng));
                const std::vector<float> bias = storedAll(dtype, randomValues(c, rng));

                const RaggedTensorDescriptor descriptor(dtype, {c}, batch, capacity, DataType::UINT32);
                std::optional<Expression> epilogue;
                if (activation.expression) epilogue = activation.expression(Expression::input(kDirectConv1dEpilogueInput));
                const RaggedExpression output = RaggedExpression::input("x", "offsets", descriptor)
                                                    .directConv1d(Expression::input("w"), Expression::input("b"), c, g.r,
                                                                  static_cast<uint32_t>(g.dilation), static_cast<uint32_t>(g.pre), c, epilogue);
                FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", output.getValues()}}).physicalOutputs(), 0);
                FusedEquation backward = forward.compileBackward({"x", "w", "b"}, "dy");

                Tensor offsets = offsetsToGpu(host_offsets, stream);
                RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch, capacity, DataType::UINT32));
                partition.setHostOffsets(host_offsets);
                Tensor dx_tensor = toGpu(dtype, {capacity, c}, std::vector<float>(capacity * c, kUntouched), stream);
                StampedExecutionPlan plan = backward.stamp({{"x", toGpu(dtype, {capacity, c}, x, stream)},
                                                            {"offsets", offsets},
                                                            {"w", toGpu(dtype, {c, 1, g.r}, filter, stream)},
                                                            {"b", toGpu(dtype, {c}, bias, stream)},
                                                            {"dy", toGpu(dtype, {capacity, c}, dy, stream)}},
                                                           stream,
                                                           {},
                                                           {{"x_grad", dx_tensor}});
                plan.run();
                stream.synchronize();
                // One launch pair per direction: the output markers reuse the stages' outputs (no identity copy).
                EXPECT_EQ(plan.stageKindNames(), std::vector<std::string>{"DirectConv1dBackward"});
                if (&g == &geometries.front() && activation.name == "gelu") {
                    StampedExecutionPlan forward_plan = forward.stamp({{"x", toGpu(dtype, {capacity, c}, x, stream)},
                                                                       {"offsets", offsets},
                                                                       {"w", toGpu(dtype, {c, 1, g.r}, filter, stream)},
                                                                       {"b", toGpu(dtype, {c}, bias, stream)}},
                                                                      stream);
                    EXPECT_EQ(forward_plan.stageKindNames(), std::vector<std::string>{"DirectConv1d"});
                }

                const Gradients expected =
                    raggedBackwardReference(x, filter, bias, dy, host_offsets, c, g.r, g.dilation, g.pre, activation.derivative);
                const std::vector<float> dx = fromGpu(plan.output("x_grad"), stream);
                expectNear(dx, expected.dx, dtype, 1.0F, "dX");
                for (size_t i = expected.dx.size(); i < dx.size(); ++i) ASSERT_EQ(dx[i], kUntouched) << "inactive dX element " << i << " was written";
                const float scale = static_cast<float>(active) * 0.25F;
                expectNear(fromGpu(plan.output("w_grad"), stream), expected.dw, dtype, scale, "dW");
                expectNear(fromGpu(plan.output("b_grad"), stream), expected.db, dtype, scale, "dBias");
            }
        }
    }
}

TEST(DirectConv1dExpression, RaggedEmptyBatchHasZeroParameterGradients) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const uint64_t batch = 2, capacity = 8, c = 4, r = 3;
    const RaggedTensorDescriptor descriptor(DataType::FP32, {c}, batch, capacity, DataType::UINT32);
    const RaggedExpression output = RaggedExpression::input("x", "offsets", descriptor)
                                        .directConv1d(Expression::input("w"), Expression::input("b"), c, r, 1, r - 1, c,
                                                      Expression::input(kDirectConv1dEpilogueInput).gelu());
    FusedEquation backward =
        FusedEquation::compile(Expression::outputs({{"y", output.getValues()}}).physicalOutputs(), 0).compileBackward({"x", "w", "b"}, "dy");
    const std::vector<uint64_t> host_offsets{0, 0, 0};
    Tensor offsets = offsetsToGpu(host_offsets, stream);
    RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch, capacity, DataType::UINT32));
    partition.setHostOffsets(host_offsets);
    Tensor dx = toGpu(DataType::FP32, {capacity, c}, std::vector<float>(capacity * c, 7.0F), stream);
    Tensor dw = toGpu(DataType::FP32, {c, 1, r}, std::vector<float>(c * r, 7.0F), stream);
    Tensor db = toGpu(DataType::FP32, {c}, std::vector<float>(c, 7.0F), stream);
    StampedExecutionPlan plan =
        backward.stamp({{"x", toGpu(DataType::FP32, {capacity, c}, std::vector<float>(capacity * c, 1.0F), stream)},
                        {"offsets", offsets},
                        {"w", toGpu(DataType::FP32, {c, 1, r}, std::vector<float>(c * r, 1.0F), stream)},
                        {"b", toGpu(DataType::FP32, {c}, std::vector<float>(c, 1.0F), stream)},
                        {"dy", toGpu(DataType::FP32, {capacity, c}, std::vector<float>(capacity * c, 1.0F), stream)}},
                       stream,
                       {},
                       {{"x_grad", dx}, {"w_grad", dw}, {"b_grad", db}});
    plan.run();
    stream.synchronize();
    for (float v : fromGpu(plan.output("x_grad"), stream)) ASSERT_EQ(v, 7.0F);
    for (float v : fromGpu(plan.output("w_grad"), stream)) ASSERT_EQ(v, 0.0F);
    for (float v : fromGpu(plan.output("b_grad"), stream)) ASSERT_EQ(v, 0.0F);
}

TEST(DirectConv1dExpression, EqualConvolutionsCompileOnce) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(18391);
    const uint64_t n = 2, c = 40, w = 50, r = 6;  // a shape no other test keeps alive
    const ConvolutionSpatial1d spatial = ConvolutionSpatial1d::causal(r);
    const auto compile = [&]() {
        const Expression y = Expression::directConv1d(Expression::input("x"), Expression::input("w"), Expression::input("b"), r, spatial, c,
                                                      Expression::input(kDirectConv1dEpilogueInput).gelu());
        return FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
    };
    // The forward takes x, w and b; the backward takes dy too (a stamp refuses inputs its equation does not read).
    const std::unordered_map<std::string, Tensor> forward_inputs = {
        {"x", toGpu(DataType::BF16, {n, w, c}, randomValues(n * w * c, rng), stream)},
        {"w", toGpu(DataType::BF16, {c, r, 1}, randomValues(c * r, rng), stream)},
        {"b", toGpu(DataType::BF16, {c}, randomValues(c, rng), stream)}};
    std::unordered_map<std::string, Tensor> inputs = forward_inputs;
    inputs.emplace("dy", toGpu(DataType::BF16, {n, w, c}, randomValues(n * w * c, rng), stream));
    const uint64_t before = directConv1dModulesCompiled();
    FusedEquation first = compile();
    StampedExecutionPlan first_forward = first.stamp(forward_inputs, stream);
    StampedExecutionPlan first_backward = first.compileBackward({"x", "w", "b"}, "dy").stamp(inputs, stream);
    const uint64_t after_first = directConv1dModulesCompiled();
    EXPECT_GT(after_first, before);

    // An equal layer: the same sources, so no compile.
    FusedEquation second = compile();
    StampedExecutionPlan second_forward = second.stamp(forward_inputs, stream);
    StampedExecutionPlan second_backward = second.compileBackward({"x", "w", "b"}, "dy").stamp(inputs, stream);
    EXPECT_EQ(directConv1dModulesCompiled(), after_first);

    first_forward.run();
    second_forward.run();
    stream.synchronize();
    const std::vector<float> a = fromGpu(first_forward.output("y"), stream), b = fromGpu(second_forward.output("y"), stream);
    ASSERT_EQ(a.size(), b.size());
    EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), 0);
}

namespace {

// The dense depthwise definition, channels last, and its gradients for dy:
//   y[n, o, c] = act(z), z = bias[c] + sum over k of filter[c, k] * x[n, o * stride - pre + k * dilation, c],
// a tap outside the row reading zero.
struct DenseDefinition {
    std::vector<float> y;
    Gradients gradients;
};

DenseDefinition denseDefinition(const std::vector<float>& x,
                                const std::vector<float>& filter,
                                const std::vector<float>& bias,
                                const std::vector<float>& dy,
                                uint64_t n,
                                uint64_t w,
                                uint64_t w_out,
                                uint64_t c,
                                uint64_t r,
                                const ConvolutionSpatial1d& spatial,
                                const Activation& activation) {
    DenseDefinition out;
    out.y.resize(n * w_out * c);
    std::vector<double> dx(n * w * c, 0.0), dw(c * r, 0.0), db(c, 0.0);
    for (uint64_t row = 0; row < n; ++row) {
        for (uint64_t o = 0; o < w_out; ++o) {
            for (uint64_t ch = 0; ch < c; ++ch) {
                const auto position = [&](uint64_t k) {
                    return static_cast<int64_t>(o) * spatial.stride - spatial.pre_padding + static_cast<int64_t>(k) * spatial.dilation;
                };
                double z = bias.empty() ? 0.0 : bias[ch];
                for (uint64_t k = 0; k < r; ++k) {
                    const int64_t p = position(k);
                    if (p >= 0 && p < static_cast<int64_t>(w)) z += static_cast<double>(filter[ch * r + k]) * x[(row * w + p) * c + ch];
                }
                const uint64_t at = (row * w_out + o) * c + ch;
                out.y[at] = static_cast<float>(activation.reference(z));
                const double dz = dy[at] * activation.derivative(z);
                db[ch] += dz;
                for (uint64_t k = 0; k < r; ++k) {
                    const int64_t p = position(k);
                    if (p < 0 || p >= static_cast<int64_t>(w)) continue;
                    dw[ch * r + k] += dz * x[(row * w + p) * c + ch];
                    dx[(row * w + p) * c + ch] += dz * filter[ch * r + k];
                }
            }
        }
    }
    out.gradients = {std::vector<float>(dx.begin(), dx.end()), std::vector<float>(dw.begin(), dw.end()),
                     std::vector<float>(db.begin(), db.end())};
    return out;
}

}  // namespace

// A dense stage at a stride or with a padding that changes the width: the dense channels-last kernels alone, forward
// and backward, against the definition. Positions of x no output reads get a zero gradient.
TEST(DirectConv1dExpression, DenseStridesAndPaddingsMatchTheDefinition) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(1867);
    struct Geometry {
        std::string name;
        uint64_t n, c, w, r;
        ConvolutionSpatial1d spatial;
    };
    const std::vector<Geometry> geometries = {
        {"stride 2 same", 3, 8, 37, 4, ConvolutionSpatial1d::sameUpper(37, 4, 2)},
        {"valid", 2, 16, 40, 5, ConvolutionSpatial1d::valid()},
        {"stride 3 dilation 2 valid", 2, 5, 45, 3, ConvolutionSpatial1d::valid(3, 2)},
        {"stride 2 causal 7 taps", 2, 8, 33, 7, ConvolutionSpatial1d::causal(7, 2)},
        {"stride 5 of 3 taps valid", 2, 12, 43, 3, ConvolutionSpatial1d::valid(5)},  // the stride skips positions
        {"stride 4 same 17 taps", 2, 6, 70, 17, ConvolutionSpatial1d::sameUpper(70, 17, 4)},
        {"valid 32 taps", 2, 8, 96, 32, ConvolutionSpatial1d::valid()},
        {"a value longer", 2, 8, 30, 4, ConvolutionSpatial1d::explicitPadding(3, 1)},
    };
    const std::vector<Activation> all = activations();
    const Activation& none = all[0];
    const Activation& gelu = all[2];
    ASSERT_EQ(none.name, "none");
    ASSERT_EQ(gelu.name, "gelu");
    for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
        for (const Geometry& g : geometries) {
            for (const bool with_bias : {true, false}) {
                // GELU with a bias, and no activation without one. Each case compiles a forward and a backward kernel.
                const Activation& activation = with_bias ? gelu : none;
                SCOPED_TRACE(g.name + " " + TensorDescriptor::getElementTypeName(dtype) + " " + activation.name + (with_bias ? " bias" : ""));
                const uint64_t w_out = g.spatial.outputWidth(g.w, g.r);
                const std::vector<float> x = storedAll(dtype, randomValues(g.n * g.w * g.c, rng));
                const std::vector<float> filter = storedAll(dtype, randomValues(g.c * g.r, rng));
                const std::vector<float> bias = with_bias ? storedAll(dtype, randomValues(g.c, rng)) : std::vector<float>{};
                const std::vector<float> dy = storedAll(dtype, randomValues(g.n * w_out * g.c, rng));

                std::optional<Expression> b_expr;
                if (with_bias) b_expr = Expression::input("b");
                std::optional<Expression> epilogue;
                if (activation.expression) epilogue = activation.expression(Expression::input(kDirectConv1dEpilogueInput));
                const Expression y = Expression::directConv1d(Expression::input("x"), Expression::input("w"), b_expr, g.r, g.spatial, g.c, epilogue);
                ASSERT_EQ(plannedKinds(y), std::vector<PhysicalExecutionStage::Kind>{PhysicalExecutionStage::Kind::DirectConv1d});
                FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);

                std::unordered_map<std::string, Tensor> inputs = {{"x", toGpu(dtype, {g.n, g.w, g.c}, x, stream)},
                                                                  {"w", toGpu(dtype, {g.c, g.r, 1}, filter, stream)}};
                if (with_bias) inputs.emplace("b", toGpu(dtype, {g.c}, bias, stream));
                const DenseDefinition expected = denseDefinition(x, filter, bias, dy, g.n, g.w, w_out, g.c, g.r, g.spatial, activation);

                StampedExecutionPlan forward_plan = forward.stamp(inputs, stream);
                forward_plan.run();
                stream.synchronize();
                const Tensor output = forward_plan.output("y");
                ASSERT_EQ(output.getDataType(), dtype);
                ASSERT_EQ(output.getDimensions(), (std::vector<uint64_t>{g.n, w_out, g.c}));
                const std::vector<float> got = fromGpu(output, stream);
                ASSERT_EQ(got.size(), expected.y.size());
                for (size_t i = 0; i < got.size(); ++i) ASSERT_NEAR(got[i], expected.y[i], tolerance(dtype, expected.y[i])) << "y element " << i;

                std::vector<std::string> wrt = {"x", "w"};
                if (with_bias) wrt.push_back("b");
                FusedEquation backward = forward.compileBackward(wrt, "dy");
                inputs.emplace("dy", toGpu(dtype, {g.n, w_out, g.c}, dy, stream));
                StampedExecutionPlan backward_plan = backward.stamp(inputs, stream);
                backward_plan.run();
                stream.synchronize();
                ASSERT_EQ(backward_plan.output("x_grad").getDimensions(), (std::vector<uint64_t>{g.n, g.w, g.c}));
                const float scale = static_cast<float>(g.n * w_out) * 0.25F;  // dW / dBias: N * W_out terms of about 0.25
                expectNear(fromGpu(backward_plan.output("x_grad"), stream), expected.gradients.dx, dtype, 1.0F, "dX");
                expectNear(fromGpu(backward_plan.output("w_grad"), stream), expected.gradients.dw, dtype, scale, "dW");
                if (with_bias) expectNear(fromGpu(backward_plan.output("b_grad"), stream), expected.gradients.db, dtype, scale, "dBias");
            }
        }
    }
}

// The dense direct convolution is the depthwise one within DirectConv1d::denseDepthwiseCovers. Groups of several
// channels, a stride that shares a factor with the dilation, and a filter the dense backward does not hold at a stride or
// a width that changes are cuDNN's (Expression::conv1d), and the direct op refuses them.
TEST(DirectConv1dExpression, DenseTakesDepthwiseWithinItsRule) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(1841);
    const uint64_t n = 2, c = 8, w = 160;  // wide enough for the widest strided filter under a dilation
    const Tensor x = toGpu(DataType::FP32, {n, w, c}, randomValues(n * w * c, rng), stream);
    const auto stamp = [&](uint64_t r, const ConvolutionSpatial1d& spatial, uint64_t groups, const std::vector<uint64_t>& filter_dims) {
        uint64_t filter_elements = 1;
        for (uint64_t d : filter_dims) filter_elements *= d;
        const Expression y = Expression::directConv1d(Expression::input("x"), Expression::input("w"), std::nullopt, r, spatial, groups);
        FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
        StampedExecutionPlan plan =
            equation.stamp({{"x", x}, {"w", toGpu(DataType::FP32, filter_dims, randomValues(filter_elements, rng), stream)}}, stream);
        plan.run();
        stream.synchronize();
        return plan.output("y").getDimensions();
    };
    const uint64_t unkept = DirectConv1d::kChannelsLastUnkeptMaxTaps;
    EXPECT_EQ(stamp(3, ConvolutionSpatial1d::explicitPadding(1, 1), c, {c, 3, 1}), (std::vector<uint64_t>{n, w, c}));
    EXPECT_EQ(stamp(3, ConvolutionSpatial1d::explicitPadding(1, 1, 2), c, {c, 3, 1}), (std::vector<uint64_t>{n, w / 2, c}));  // stride 2
    EXPECT_EQ(stamp(3, ConvolutionSpatial1d::valid(), c, {c, 3, 1}), (std::vector<uint64_t>{n, w - 2, c}));                  // the rows shorten
    EXPECT_EQ(stamp(3, ConvolutionSpatial1d::explicitPadding(2, 2), c, {c, 3, 1}), (std::vector<uint64_t>{n, w + 2, c}));    // and lengthen
    EXPECT_EQ(stamp(unkept, ConvolutionSpatial1d::valid(3, 2), c, {c, unkept, 1}),
              (std::vector<uint64_t>{n, (w - 2 * (unkept - 1) - 1) / 3 + 1, c}));
    EXPECT_EQ(stamp(unkept + 1, ConvolutionSpatial1d::causal(unkept + 1), c, {c, unkept + 1, 1}), (std::vector<uint64_t>{n, w, c}));
    EXPECT_ANY_THROW(stamp(unkept + 1, ConvolutionSpatial1d::valid(), c, {c, unkept + 1, 1}));      // wider than the dense backward holds
    EXPECT_ANY_THROW(stamp(3, ConvolutionSpatial1d::explicitPadding(2, 2, 2, 2), c, {c, 3, 1}));   // stride 2, dilation 2
    EXPECT_ANY_THROW(stamp(3, ConvolutionSpatial1d::explicitPadding(1, 3), c, {c, 3, 1}));         // padding past the filter's reach
    EXPECT_ANY_THROW(stamp(3, ConvolutionSpatial1d::explicitPadding(1, 1), c / 2, {c, 3, 2}));     // two channels a group
    EXPECT_ANY_THROW(stamp(3, ConvolutionSpatial1d::explicitPadding(1, 1), c, {c, 1, 3}));         // the filter is not channels last
}

// A channel-mixing convolution's gradients: the unfold (the fold's backward), then the GEMM's own two.
namespace {

// What the fold's backward computes, in its order: z, y as it is stored, dZ = dY * d result / d z taken at y, the
// planes' gradient dZ stored in the planes' dtype (the GEMMs read that), and dBias from dZ itself.
// With derivative_at_preactivation the derivative is taken where an epilogue that needs z has it taken: at the sum the
// fold kept, which is stored without the bias in the output dtype, plus the bias.
Gradients mixBackwardReference(const std::vector<float>& x,
                               const std::vector<float>& planes,
                               const std::vector<float>& bias,
                               const std::vector<float>& dy,
                               const std::vector<uint64_t>& offsets,
                               uint64_t c_in,
                               uint64_t c_out,
                               uint64_t r,
                               uint64_t dilation,
                               uint64_t pre,
                               DataType dtype,
                               const std::function<double(double)>& act,
                               const std::function<double(double)>& derivative_from_result,
                               const std::function<double(double)>& derivative_at_preactivation = nullptr) {
    std::vector<double> dx(offsets.back() * c_in, 0.0), dw(c_in * r * c_out, 0.0), db(c_out, 0.0);
    for (size_t row = 0; row + 1 < offsets.size(); ++row) {
        const int64_t begin = static_cast<int64_t>(offsets[row]), end = static_cast<int64_t>(offsets[row + 1]);
        for (int64_t t = begin; t < end; ++t) {
            for (uint64_t co = 0; co < c_out; ++co) {
                const auto position = [&](uint64_t k) { return t - static_cast<int64_t>(pre) + static_cast<int64_t>(k * dilation); };
                const double channel_bias = bias.empty() ? 0.0 : bias[co];
                double sum = 0.0;
                for (uint64_t k = 0; k < r; ++k) {
                    const int64_t p = position(k);
                    if (p < begin || p >= end) continue;
                    for (uint64_t ci = 0; ci < c_in; ++ci) sum += static_cast<double>(planes[ci * (r * c_out) + k * c_out + co]) * x[p * c_in + ci];
                }
                const double y = stored(dtype, static_cast<float>(act(sum + channel_bias)));
                const double dz =
                    dy[t * c_out + co] * (derivative_at_preactivation
                                              ? derivative_at_preactivation(stored(dtype, static_cast<float>(sum)) + channel_bias)
                                              : derivative_from_result(y));
                db[co] += dz;
                const double plane_gradient = stored(dtype, static_cast<float>(dz));
                for (uint64_t k = 0; k < r; ++k) {
                    const int64_t p = position(k);
                    if (p < begin || p >= end) continue;
                    for (uint64_t ci = 0; ci < c_in; ++ci) {
                        dw[ci * (r * c_out) + k * c_out + co] += plane_gradient * x[p * c_in + ci];
                        dx[p * c_in + ci] += plane_gradient * planes[ci * (r * c_out) + k * c_out + co];
                    }
                }
            }
        }
    }
    return {std::vector<float>(dx.begin(), dx.end()), std::vector<float>(dw.begin(), dw.end()), std::vector<float>(db.begin(), db.end())};
}

// The epilogues whose derivative the result gives, with that derivative. max(z, 0) from its result is 0 at z == 0.
struct ResultActivation {
    std::string name;
    std::function<Expression(const Expression&)> expression;  // nullptr: none
    std::function<double(double)> reference;
    std::function<double(double)> derivative_from_result;
};

std::vector<ResultActivation> resultActivations() {
    return {{"none", nullptr, [](double z) { return z; }, [](double) { return 1.0; }},
            {"relu", [](const Expression& z) { return z.max(Expression(0.0)); }, [](double z) { return std::max(z, 0.0); },
             [](double y) { return y > 0.0 ? 1.0 : 0.0; }},
            {"tanh", [](const Expression& z) { return z.tanh(); }, [](double z) { return std::tanh(z); }, [](double y) { return 1.0 - y * y; }}};
}

// Offsets UINT32, every other input value_dtype.
void resolveRaggedDTypes(PhysicalOutputs& outputs, DataType value_dtype) {
    std::vector<DataType> dtypes(outputs.expr->numInputs(), value_dtype);
    for (const NamedInput& input : outputs.expr->inputs) {
        if (input.name == "offsets") dtypes.at(input.slot) = DataType::UINT32;
    }
    resolveOutputsDTypesInPlace(outputs, dtypes);
}

}  // namespace

TEST(DirectConv1dExpression, AnEpilogueGivesItsDerivativeFromItsResultWhereItCan) {
    const Expression z = Expression::input(kDirectConv1dEpilogueInput);
    // max(z, 0), either way round: positive exactly where the result is.
    for (const Expression& relu : {z.max(Expression(0.0)), Expression(0.0).max(z), z.relu()}) {
        const DirectConv1d::Epilogue epilogue = directConv1dKernelEpilogue(relu, DataType::BF16);
        EXPECT_EQ(epilogue.result_derivative, "({y} > 0.0f ? 1.0f : 0.0f)");
        EXPECT_TRUE(epilogue.result_derivative_statements.empty());
        EXPECT_FALSE(epilogue.derivative.empty());
    }
    // tanh's derivative reads tanh's output and nothing else: the same expression at y, without recomputing tanh.
    const DirectConv1d::Epilogue tanh_epilogue = directConv1dKernelEpilogue(z.tanh(), DataType::FP32);
    ASSERT_FALSE(tanh_epilogue.result_derivative.empty());
    std::string from_result = tanh_epilogue.result_derivative;
    for (const std::string& statement : tanh_epilogue.result_derivative_statements) from_result += statement;
    EXPECT_NE(from_result.find("{y}"), std::string::npos);
    EXPECT_EQ(from_result.find("tanhf("), std::string::npos);
    EXPECT_EQ(from_result.find("{acc}"), std::string::npos);
    EXPECT_EQ(from_result.find("dc1dz"), std::string::npos);
    // The logistic's, s (1 - s), likewise: one op whose derivative AutoDiff writes from its value.
    const DirectConv1d::Epilogue sigmoid_epilogue = directConv1dKernelEpilogue(z.sigmoid(), DataType::FP32);
    ASSERT_FALSE(sigmoid_epilogue.result_derivative.empty());
    std::string sigmoid_from_result = sigmoid_epilogue.result_derivative;
    for (const std::string& statement : sigmoid_epilogue.result_derivative_statements) sigmoid_from_result += statement;
    EXPECT_NE(sigmoid_from_result.find("{y}"), std::string::npos);
    EXPECT_EQ(sigmoid_from_result.find("thor::math::sigmoid("), std::string::npos);
    EXPECT_EQ(sigmoid_from_result.find("{acc}"), std::string::npos);
    EXPECT_EQ(sigmoid_from_result.find("dc1dz"), std::string::npos);
    // Bounds without a gradient of their own, and ELU.
    EXPECT_EQ(directConv1dKernelEpilogue(z.relu6(), DataType::BF16).result_derivative,
              "({y} > 0.000000000e+00f && {y} < 6.000000000e+00f ? 1.0f : 0.0f)");
    EXPECT_EQ(directConv1dKernelEpilogue(z.hardTanh(), DataType::BF16).result_derivative,
              "({y} > -1.000000000e+00f && {y} < 1.000000000e+00f ? 1.0f : 0.0f)");
    EXPECT_EQ(directConv1dKernelEpilogue(z.elu(0.25), DataType::BF16).result_derivative,
              "({y} > 0.0f ? 1.000000000e+00f : {y} + 2.500000000e-01f)");
    // A derivative that reads z, or a value on the way to the result: not from the result. Nor where a dtype y may be stored
    // in does not hold a constant (0.7, SELU's), or there is none to hold.
    for (const Expression& epilogue : {z.gelu(), z.swish(), z.max(Expression(1.0)), z.max(Expression(0.0)) * Expression(2.0), z.hardTanh(-0.3, 0.7),
                                       z.elu(0.7), z.selu(), z.hardTanh(0.0, std::numeric_limits<double>::infinity())}) {
        EXPECT_TRUE(directConv1dKernelEpilogue(epilogue, DataType::FP32).result_derivative.empty());
    }
    // No epilogue: the derivative is 1 and nothing is read.
    const DirectConv1d::Epilogue none = directConv1dKernelEpilogue(z, DataType::FP32);
    EXPECT_TRUE(none.derivative.empty());
    EXPECT_TRUE(none.result_derivative.empty());
}

// Swish is z times one logistic op (thor::math::sigmoid): the kernel's text calls it once in the forward and once in
// the derivative (which takes s (1 - s) from the value it recomputes), with no exp of its own and no division. To zip
// 2310 the logistic was written in primitive ops: two expf and a division in the forward, and a derivative with three
// divisions, which in the convolution kernels at 16 channels a group cost a third of the threads an SM held (log 104).
TEST(DirectConv1dExpression, SwishIsOneLogisticAndItsDerivativeIsFromItsValue) {
    const Expression z = Expression::input(kDirectConv1dEpilogueInput);
    const auto count = [](const std::vector<std::string>& statements, const std::string& text) {
        size_t n = 0;
        for (const std::string& statement : statements) {
            for (size_t at = statement.find(text); at != std::string::npos; at = statement.find(text, at + 1)) ++n;
        }
        return n;
    };
    for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
        SCOPED_TRACE(dtype == DataType::FP32 ? "fp32" : "bf16");
        const DirectConv1d::Epilogue swish = directConv1dKernelEpilogue(z.swish(), dtype);
        std::vector<std::string> forward = swish.statements;
        forward.push_back(swish.result);
        std::vector<std::string> derivative = swish.derivative_statements;
        derivative.push_back(swish.derivative);
        EXPECT_EQ(count(forward, "thor::math::sigmoid("), 1U);
        EXPECT_EQ(count(derivative, "thor::math::sigmoid("), 1U);
        for (const std::vector<std::string>* statements : {&forward, &derivative}) {
            EXPECT_EQ(count(*statements, "expf("), 0U);
            EXPECT_EQ(count(*statements, " / "), 0U);
        }
        // Its derivative needs z (z s (1 - s)), so it is not from the result alone.
        EXPECT_TRUE(swish.result_derivative.empty());
    }
}

// AutoDiff's gradients of a mixing convolution are the fold's unfold and the GEMM's own for dX and for dW. The plan
// joins the unfold and the GEMMs a backward has into one stage; dBias alone is the unfold alone.
TEST(DirectConv1dExpression, MixingGradientsAreOneStage) {
    using Kind = PhysicalExecutionStage::Kind;
    const uint64_t batch = 4, capacity = 40, c_in = 12, c_out = 20, r = 4;
    const RaggedTensorDescriptor descriptor(DataType::FP32, {c_in}, batch, capacity, DataType::UINT32);
    const RaggedExpression input = RaggedExpression::input("x", "offsets", descriptor);
    const std::unordered_map<std::string, std::vector<uint64_t>> dims = {
        {"x", {capacity, c_in}}, {"offsets", {batch + 1}}, {"w", {c_in, r * c_out}}, {"b", {c_out}}};
    const auto stagesOf = [&](const RaggedExpression& output, const std::unordered_map<std::string, std::vector<uint64_t>>& input_dims,
                              const std::vector<std::string>& wrt, ForwardValueRequirementKind needed) {
        PhysicalOutputs forward = Expression::outputs({{"y", output.getValues()}}).physicalOutputs();
        resolveRaggedDTypes(forward, DataType::FP32);
        // The one value the backward needs from the forward is what the derivative is taken at: the fold's output,
        // or the pre-activation its stage stores beside it.
        BackwardBuildResult built = buildBackwardOutputsWithForwardValueRequirements(forward, wrt, std::string("dy"), input_dims);
        EXPECT_EQ(built.forward_value_requirements.size(), 1U);
        for (const ForwardValueRequirement& requirement : built.forward_value_requirements) {
            EXPECT_EQ(requirement.kind, needed);
            EXPECT_LT(requirement.forward_node_index, forward.expr->nodes.size());
            if (requirement.forward_node_index < forward.expr->nodes.size()) {
                const ExprNode& retained = forward.expr->nodes[requirement.forward_node_index];
                EXPECT_TRUE(retained.op == ExprOp::DIRECT_CONV1D && retained.direct_conv1d_fold);
            }
        }
        PhysicalOutputs backward = std::move(built.outputs);
        resolveRaggedDTypes(backward, DataType::FP32);
        return planStagesForTest(backward);
    };
    const auto backwardStages = [&](const Expression& epilogue, const std::vector<std::string>& wrt,
                                    ForwardValueRequirementKind needed = ForwardValueRequirementKind::NodeOutput) {
        return stagesOf(input.mixConv1d(Expression::input("w"), Expression::input("b"), c_out, r, 1, 3, epilogue), dims, wrt, needed);
    };
    const auto only = [](const std::vector<PhysicalExecutionStage>& stages, Kind kind) -> const PhysicalExecutionStage* {
        const PhysicalExecutionStage* found = nullptr;
        for (const PhysicalExecutionStage& stage : stages) {
            if (stage.kind != kind) continue;
            if (found != nullptr) return nullptr;
            found = &stage;
        }
        return found;
    };
    const auto count = [](const std::vector<PhysicalExecutionStage>& stages, Kind kind) {
        return std::count_if(stages.begin(), stages.end(), [&](const PhysicalExecutionStage& stage) { return stage.kind == kind; });
    };
    const Expression z = Expression::input(kDirectConv1dEpilogueInput);
    const std::vector<uint64_t> x_dims = {capacity, c_in}, filter_dims = {c_in, r * c_out}, y_dims = {capacity, c_out};

    // What a backward holds, the joined stage's local inputs in their order, and where dY and the derivative's operand
    // are among them. x is read for dW, the filter for dX.
    struct Held {
        std::string name;
        std::vector<std::string> wrt;
        bool dx, dw, dbias;
        std::vector<std::vector<uint64_t>> input_dims;
        uint32_t grad_output_input, derivative_input;
    };
    const std::vector<Held> held = {
        {"dX, dW and dBias", {"x", "w", "b"}, true, true, true, {x_dims, filter_dims, y_dims, {c_out}, y_dims, {batch + 1}}, 2, 4},
        {"dW and dBias, a first layer's", {"w", "b"}, false, true, true, {x_dims, y_dims, {c_out}, y_dims, {batch + 1}}, 1, 3},
        {"dX and dBias", {"x", "b"}, true, false, true, {filter_dims, y_dims, {c_out}, y_dims, {batch + 1}}, 1, 3},
        {"dX alone", {"x"}, true, false, false, {filter_dims, y_dims, {c_out}, y_dims, {batch + 1}}, 1, 3},
        {"dW alone", {"w"}, false, true, false, {x_dims, y_dims, {c_out}, y_dims, {batch + 1}}, 1, 3},
    };
    struct Activation {
        std::string name;
        Expression epilogue;
        bool at_preactivation;
    };
    // ReLU's derivative is taken at the output; GELU's and swish's need z, the forward's kept pre-activation.
    const std::vector<Activation> activations = {{"relu", z.relu(), false}, {"gelu", z.gelu(), true}, {"swish", z.swish(), true}};
    for (const Held& h : held) {
        for (const Activation& activation : activations) {
            SCOPED_TRACE(h.name + ", " + activation.name);
            const std::vector<PhysicalExecutionStage> stages = backwardStages(
                activation.epilogue, h.wrt,
                activation.at_preactivation ? ForwardValueRequirementKind::Preactivation : ForwardValueRequirementKind::NodeOutput);
            EXPECT_EQ(count(stages, Kind::Matmul), 0);
            // A gradient is the stage's own output: the extent marker over dX is an alias, not a kernel that copies it.
            EXPECT_EQ(count(stages, Kind::FusedKernel), 0);
            EXPECT_EQ(stages.size(), 1U);
            const PhysicalExecutionStage* stage = only(stages, Kind::DirectConv1dBackward);
            ASSERT_NE(stage, nullptr);
            EXPECT_EQ(stage->outputs.size(), (h.dx ? 1U : 0U) + (h.dw ? 1U : 0U) + (h.dbias ? 1U : 0U));
            EXPECT_EQ(stage->input_value_ids.size(), h.input_dims.size());
            const std::shared_ptr<CompiledDirectConv1dBackward> joined = compileDirectConv1dBackwardStage(stage->expr);
            EXPECT_TRUE(joined->forward.mix);
            EXPECT_FALSE(joined->forward.fold);
            EXPECT_EQ(joined->forward.mix_has_input, h.dw);
            EXPECT_EQ(joined->forward.mix_has_filter, h.dx);
            EXPECT_EQ(joined->input_gradient, h.dx);
            EXPECT_EQ(joined->filter_gradient, h.dw);
            EXPECT_EQ(joined->bias_gradient, h.dbias);
            EXPECT_EQ(joined->stageInputCount(), h.input_dims.size());
            EXPECT_EQ(joined->gradOutputInput(), h.grad_output_input);
            EXPECT_EQ(joined->mix_derivative_input_slot, h.derivative_input);
            EXPECT_EQ(joined->forward.input_dtype, DataType::FP32);
            EXPECT_EQ(joined->derivative_at_preactivation, activation.at_preactivation);
            // The backward stores no pre-activation of its own.
            EXPECT_FALSE(joined->forward.keep_preactivation);
            EXPECT_EQ(joined->filterDimsFrom(h.input_dims), filter_dims);
            if (h.dx) {
                EXPECT_EQ(joined->outputDimsFor(ExprOp::DIRECT_CONV1D_BACKWARD_X, h.input_dims), x_dims);
            } else {
                EXPECT_THROW((void)joined->outputDimsFor(ExprOp::DIRECT_CONV1D_BACKWARD_X, h.input_dims), std::runtime_error);
            }
            if (h.dw) {
                EXPECT_EQ(joined->outputDimsFor(ExprOp::DIRECT_CONV1D_BACKWARD_FILTER, h.input_dims), filter_dims);
            } else {
                EXPECT_THROW((void)joined->outputDimsFor(ExprOp::DIRECT_CONV1D_BACKWARD_FILTER, h.input_dims), std::runtime_error);
            }
            EXPECT_EQ(joined->outputDimsFor(ExprOp::DIRECT_CONV1D_BACKWARD_BIAS, h.input_dims), (std::vector<uint64_t>{c_out}));
            // Routes that name the other operand for the derivative: y where the epilogue needs z, and z where the
            // derivative is taken at y.
            PhysicalExpression other = stage->expr;
            for (ExprNode& node : other.nodes) {
                if (node.op == ExprOp::DIRECT_CONV1D_BACKWARD_X || node.op == ExprOp::DIRECT_CONV1D_BACKWARD_FILTER ||
                    node.op == ExprOp::DIRECT_CONV1D_BACKWARD_BIAS) {
                    node.direct_conv1d_fold_preactivation = !activation.at_preactivation;
                }
            }
            if (activation.at_preactivation) {
                EXPECT_THROW((void)compileDirectConv1dBackwardStage(other), std::runtime_error);
            }
        }
        // Routes that say z is their operand, for an epilogue without a derivative: nothing would read it.
        const std::vector<PhysicalExecutionStage> plain = backwardStages(z, h.wrt);
        const PhysicalExecutionStage* plain_stage = only(plain, Kind::DirectConv1dBackward);
        ASSERT_NE(plain_stage, nullptr);
        PhysicalExpression at_preactivation = plain_stage->expr;
        for (ExprNode& node : at_preactivation.nodes) {
            if (node.op == ExprOp::DIRECT_CONV1D_BACKWARD_X || node.op == ExprOp::DIRECT_CONV1D_BACKWARD_FILTER ||
                node.op == ExprOp::DIRECT_CONV1D_BACKWARD_BIAS) {
                node.direct_conv1d_fold_preactivation = true;
            }
        }
        EXPECT_THROW((void)compileDirectConv1dBackwardStage(at_preactivation), std::runtime_error);
    }

    // dBias alone needs no GEMM: the unfold, with its one route.
    const std::vector<PhysicalExecutionStage> bias_only = backwardStages(z.relu(), {"b"});
    EXPECT_EQ(count(bias_only, Kind::Matmul), 0);
    const PhysicalExecutionStage* bias_stage = only(bias_only, Kind::DirectConv1dBackward);
    ASSERT_NE(bias_stage, nullptr);
    EXPECT_EQ(bias_stage->outputs.size(), 1U);
    const std::shared_ptr<CompiledDirectConv1dBackward> bias_unfold = compileDirectConv1dBackwardStage(bias_stage->expr);
    EXPECT_TRUE(bias_unfold->forward.fold);
    EXPECT_FALSE(bias_unfold->input_gradient);
    EXPECT_TRUE(bias_unfold->bias_gradient);

    // The unfold with its planes' gradient, of a fold whose planes no GEMM of the plan made: y, dY, the bias, the
    // offsets; no planes and no filter.
    const RaggedTensorDescriptor planes_descriptor(DataType::FP32, {r * c_out}, batch, capacity, DataType::UINT32);
    const std::unordered_map<std::string, std::vector<uint64_t>> fold_dims = {
        {"p", {capacity, r * c_out}}, {"offsets", {batch + 1}}, {"b", {c_out}}};
    const std::vector<std::vector<uint64_t>> unfold_input_dims = {y_dims, y_dims, {c_out}, {batch + 1}};
    for (const Activation& activation : activations) {
        SCOPED_TRACE("the unfold alone, " + activation.name);
        const RaggedExpression folded =
            RaggedExpression::input("p", "offsets", planes_descriptor).foldTapPlanes(Expression::input("b"), c_out, r, 1, 3, activation.epilogue);
        const std::vector<PhysicalExecutionStage> stages = stagesOf(
            folded, fold_dims, {"p", "b"},
            activation.at_preactivation ? ForwardValueRequirementKind::Preactivation : ForwardValueRequirementKind::NodeOutput);
        EXPECT_EQ(count(stages, Kind::Matmul), 0);
        const PhysicalExecutionStage* unfold_stage = only(stages, Kind::DirectConv1dBackward);
        ASSERT_NE(unfold_stage, nullptr);
        EXPECT_EQ(unfold_stage->outputs.size(), 2U);
        EXPECT_EQ(unfold_stage->input_value_ids.size(), 4U);
        const std::shared_ptr<CompiledDirectConv1dBackward> unfold = compileDirectConv1dBackwardStage(unfold_stage->expr);
        EXPECT_TRUE(unfold->forward.fold);
        EXPECT_FALSE(unfold->forward.mix);
        EXPECT_TRUE(unfold->input_gradient);
        EXPECT_FALSE(unfold->filter_gradient);
        EXPECT_TRUE(unfold->bias_gradient);
        EXPECT_EQ(unfold->stageInputCount(), 4U);
        EXPECT_EQ(unfold->gradOutputInput(), 1U);
        EXPECT_EQ(unfold->forward.input_dtype, DataType::FP32);
        EXPECT_EQ(unfold->derivative_at_preactivation, activation.at_preactivation);
        EXPECT_TRUE(unfold->filterDimsFrom(unfold_input_dims).empty());
        EXPECT_EQ(unfold->outputDimsFor(ExprOp::DIRECT_CONV1D_BACKWARD_X, unfold_input_dims), (std::vector<uint64_t>{capacity, r * c_out}));
        EXPECT_EQ(unfold->outputDimsFor(ExprOp::DIRECT_CONV1D_BACKWARD_BIAS, unfold_input_dims), (std::vector<uint64_t>{c_out}));
        EXPECT_THROW((void)unfold->outputDimsFor(ExprOp::DIRECT_CONV1D_BACKWARD_FILTER, unfold_input_dims), std::runtime_error);
    }
}

// The fold stores its pre-activation only in a forward compiled to retain it, which only a backward whose epilogue
// needs it asks for.
TEST(DirectConv1dExpression, AFoldKeepsItsPreActivationOnlyWhereItsBackwardNeedsIt) {
    using Kind = PhysicalExecutionStage::Kind;
    const Expression z = Expression::input(kDirectConv1dEpilogueInput);
    const DirectConv1dBias tensor_bias = DataType::FP32;
    EXPECT_FALSE(directConv1dFoldBackwardNeedsPreactivation("", tensor_bias));
    for (const Expression& epilogue : {z.max(Expression(0.0)), z.relu(), z.tanh(), z.sigmoid(), z.relu6(), z.hardTanh(), z.elu()}) {
        EXPECT_FALSE(directConv1dFoldBackwardNeedsPreactivation(directConv1dEpilogueJson(epilogue), tensor_bias));
    }
    for (const Expression& epilogue : {z.gelu(), z.swish(), z.softplus(), z.max(Expression(1.0))}) {
        EXPECT_TRUE(directConv1dFoldBackwardNeedsPreactivation(directConv1dEpilogueJson(epilogue), tensor_bias));
        EXPECT_TRUE(directConv1dFoldBackwardNeedsPreactivation(directConv1dEpilogueJson(epilogue), DirectConv1dBias(0.0)));
    }

    const uint64_t batch = 4, capacity = 40, c_in = 12, c_out = 20, r = 4;
    const RaggedTensorDescriptor descriptor(DataType::BF16, {c_in}, batch, capacity, DataType::UINT32);
    const RaggedExpression output =
        RaggedExpression::input("x", "offsets", descriptor).mixConv1d(Expression::input("w"), Expression::input("b"), c_out, r, 1, 3, z.gelu());
    PhysicalOutputs forward;
    // The plan joins the GEMM and the fold into one stage, which stores what the fold would.
    const std::vector<PhysicalExecutionStage> stages = plannedRaggedStages(output.getValues(), DataType::BF16, &forward);
    ASSERT_EQ(stages.size(), 1U);
    ASSERT_EQ(stages[0].kind, Kind::DirectConv1d);
    // As the builders make it, and as an inference forward runs it: no pre-activation.
    const std::shared_ptr<CompiledDirectConv1d> plain = compileDirectConv1dStage(stages[0].expr);
    EXPECT_TRUE(plain->mix);
    EXPECT_FALSE(plain->keep_preactivation);
    EXPECT_EQ(plain->preactivation_node, UINT32_MAX);

    // As a forward compiled to retain it marks the fold: the same stage, still with its one output (the pre-activation
    // is the stage's own tensor), named for the fold's node it is kept for.
    uint32_t fold_node = UINT32_MAX;
    for (uint32_t i = 0; i < forward.expr->nodes.size(); ++i) {
        if (forward.expr->nodes[i].op == ExprOp::DIRECT_CONV1D) fold_node = i;
    }
    ASSERT_NE(fold_node, UINT32_MAX);
    PhysicalOutputs retaining = forward;
    retaining.expr = std::make_shared<PhysicalExpression>(*forward.expr);
    retaining.expr->nodes[fold_node].direct_conv1d_fold_preactivation = true;
    retaining.expr->nodes[fold_node].direct_conv1d_fold_preactivation_node = fold_node;
    EXPECT_NE(canonicalize(retaining), canonicalize(forward));
    const std::vector<PhysicalExecutionStage> retaining_stages = planStagesForTest(retaining);
    ASSERT_EQ(retaining_stages.size(), 1U);
    ASSERT_EQ(retaining_stages[0].kind, Kind::DirectConv1d);
    EXPECT_EQ(retaining_stages[0].outputs.size(), 1U);
    EXPECT_EQ(retaining_stages[0].input_value_ids.size(), 4U);
    const std::shared_ptr<CompiledDirectConv1d> keeping = compileDirectConv1dStage(retaining_stages[0].expr);
    EXPECT_TRUE(keeping->mix);
    EXPECT_TRUE(keeping->keep_preactivation);
    EXPECT_EQ(keeping->preactivation_node, fold_node);
    EXPECT_EQ(keeping->output_dtype, DataType::BF16);

    // The mark without the node it is for is not a stage.
    PhysicalExpression unnamed = retaining_stages[0].expr;
    unnamed.nodes[unnamed.output_node].direct_conv1d_fold_preactivation_node = UINT32_MAX;
    EXPECT_THROW((void)compileDirectConv1dStage(unnamed), std::runtime_error);
}

TEST(DirectConv1dExpression, MixingGradientsMatchTheReference) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(18541);
    const uint64_t batch = 4, capacity = 40, c_in = 12, c_out = 20;
    const std::vector<uint64_t> host_offsets{0, 5, 5, 7, 30};
    const uint64_t active = host_offsets.back();
    struct Geometry {
        std::string name;
        uint64_t r, dilation, pre;
    };
    const std::vector<Geometry> geometries = {
        {"causal 4 taps", 4, 1, 3}, {"same 4 taps", 4, 1, 1}, {"causal 3 taps dilation 2", 3, 2, 4}, {"1 tap", 1, 1, 0}};
    struct Numeric {
        std::string name;
        DataType dtype;
        std::optional<DataType> compute;
        DataType tolerance;  // TF32 rounds a GEMM's operands to 10 bits: BF16's tolerance
    };
    const std::vector<Numeric> numerics = {{"fp32", DataType::FP32, std::nullopt, DataType::FP32},
                                           {"bf16", DataType::BF16, std::nullopt, DataType::BF16},
                                           {"fp32 on tf32", DataType::FP32, DataType::TF32, DataType::BF16},
                                           {"bf16 on fp32", DataType::BF16, DataType::FP32, DataType::BF16}};
    for (const Geometry& g : geometries) {
        for (const Numeric& numeric : numerics) {
            if (numeric.compute.has_value() && &g != &geometries.front()) continue;
            const DataType dtype = numeric.dtype;
            for (const ResultActivation& activation : resultActivations()) {
                if (&g != &geometries.front() && activation.name != "relu") continue;
                SCOPED_TRACE(g.name + " " + numeric.name + " " + activation.name);
                std::vector<float> x = quarterValues(capacity * c_in, rng);
                std::vector<float> dy = randomValues(capacity * c_out, rng);
                // Nothing may come from the values past the active ones.
                for (uint64_t i = active * c_in; i < x.size(); ++i) x[i] = std::numeric_limits<float>::quiet_NaN();
                for (uint64_t i = active * c_out; i < dy.size(); ++i) dy[i] = std::numeric_limits<float>::quiet_NaN();
                const std::vector<float> planes = quarterValues(c_in * g.r * c_out, rng);
                const std::vector<float> bias = randomValues(c_out, rng);

                const RaggedTensorDescriptor descriptor(dtype, {c_in}, batch, capacity, DataType::UINT32);
                std::optional<Expression> epilogue;
                if (activation.expression) epilogue = activation.expression(Expression::input(kDirectConv1dEpilogueInput));
                const RaggedExpression output = RaggedExpression::input("x", "offsets", descriptor)
                                                    .mixConv1d(Expression::input("w"), Expression::input("b"), c_out, g.r,
                                                               static_cast<uint32_t>(g.dilation), static_cast<uint32_t>(g.pre), epilogue,
                                                               numeric.compute);
                FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", output.getValues()}}).physicalOutputs(), 0);
                FusedEquation backward = forward.compileBackward({"x", "w", "b"}, "dy");
                // The derivative is taken at the forward's own output.
                ASSERT_TRUE(backward.requiresForwardExecutionForBackward());

                Tensor offsets = offsetsToGpu(host_offsets, stream);
                RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch, capacity, DataType::UINT32));
                partition.setHostOffsets(host_offsets);
                auto [forward_plan, plan] = backward.stampForwardBackwardPair({{"x", toGpu(dtype, {capacity, c_in}, x, stream)},
                                                                               {"offsets", offsets},
                                                                               {"w", toGpu(dtype, {c_in, g.r * c_out}, planes, stream)},
                                                                               {"b", toGpu(dtype, {c_out}, bias, stream)},
                                                                               {"dy", toGpu(dtype, {capacity, c_out}, dy, stream)}},
                                                                              stream);
                const std::vector<std::string> kinds = plan.stageKindNames();
                EXPECT_EQ(countNamed(kinds, "DirectConv1dBackward"), 1U);
                EXPECT_EQ(countNamed(kinds, "Matmul"), 0U);  // the unfold and its two GEMMs are one stage
                // No copy of dX through its extent marker.
                EXPECT_EQ(countNamed(kinds, "FusedKernel"), 0U);
                forward_plan.run();
                plan.run();
                stream.synchronize();

                const Gradients expected = mixBackwardReference(x, planes, bias, dy, host_offsets, c_in, c_out, g.r, g.dilation, g.pre, dtype,
                                                                activation.reference, activation.derivative_from_result);
                // dX sums R * C_out terms of at most 1, dW and dBias the active values'.
                expectNear(fromGpu(plan.output("x_grad"), stream), expected.dx, numeric.tolerance, 8.0F, "dX");
                const float scale = static_cast<float>(active) * 0.25F;
                expectNear(fromGpu(plan.output("w_grad"), stream), expected.dw, numeric.tolerance, scale, "dW");
                expectNear(fromGpu(plan.output("b_grad"), stream), expected.db, numeric.tolerance, scale, "dBias");
            }
        }
    }
}

// A packed-row MATMUL by column group (the products of a grouped mixing convolution): the groups are on the node, its
// gradients are the two other forms with the same groups, and it is a different expression from the ungrouped product.
TEST(DirectConv1dExpression, AColumnGroupMatmulKeepsItsGroupsThroughItsGradients) {
    const uint64_t batch = 4, capacity = 40, k = 3, n = 5;
    const uint32_t groups = 4;
    const uint64_t c_in = groups * k, c_out = groups * n;
    const RaggedTensorDescriptor descriptor(DataType::FP32, {c_in}, batch, capacity, DataType::UINT32);
    const RaggedExpression input = RaggedExpression::input("x", "offsets", descriptor);
    const RaggedExpression products = input.columnGroupMatmul(Expression::input("w"), groups, c_out);
    EXPECT_EQ(products.getDescriptor().getTrailingDimensions(), std::vector<uint64_t>{c_out});

    PhysicalOutputs forward = Expression::outputs({{"p", products.getValues()}}).physicalOutputs();
    resolveRaggedDTypes(forward, DataType::FP32);
    size_t matmuls = 0;
    for (const ExprNode& node : forward.expr->nodes) {
        if (node.op != ExprOp::MATMUL) continue;
        ++matmuls;
        EXPECT_EQ(node.matmul_column_groups, groups);
        EXPECT_EQ(node.matmul_packed_row_binding, MatmulPackedRowBinding::RowsA);
    }
    EXPECT_EQ(matmuls, 1U);

    const std::unordered_map<std::string, std::vector<uint64_t>> dims = {
        {"x", {capacity, c_in}}, {"offsets", {batch + 1}}, {"w", {c_in, n}}, {"dp", {capacity, c_out}}};
    BackwardBuildResult built = buildBackwardOutputsWithForwardValueRequirements(forward, {"x", "w"}, std::string("dp"), dims);
    EXPECT_TRUE(built.forward_value_requirements.empty());
    size_t rows_of_lhs = 0, rows_of_both = 0;
    for (const ExprNode& node : built.outputs.expr->nodes) {
        if (node.op != ExprOp::MATMUL) continue;
        EXPECT_EQ(node.matmul_column_groups, groups);
        if (node.matmul_packed_row_binding == MatmulPackedRowBinding::RowsA) {
            ++rows_of_lhs;
            EXPECT_TRUE(!node.transpose_lhs && node.transpose_rhs);
        } else if (node.matmul_packed_row_binding == MatmulPackedRowBinding::RowsAAndRowsB) {
            ++rows_of_both;
            EXPECT_TRUE(node.transpose_lhs && !node.transpose_rhs);
        }
    }
    EXPECT_EQ(rows_of_lhs, 1U);
    EXPECT_EQ(rows_of_both, 1U);

    const ExpressionDefinition definition = ExpressionDefinition::fromOutputs(Expression::outputs({{"p", products.getValues()}}));
    const ExpressionDefinition loaded = ExpressionDefinition::deserialize(definition.architectureJson());
    EXPECT_EQ(loaded.architectureJson(), definition.architectureJson());
    EXPECT_EQ(canonicalize(loaded.outputs), canonicalize(definition.outputs));
    const RaggedExpression other = input.columnGroupMatmul(Expression::input("w"), 2, c_out);
    EXPECT_NE(canonicalize(Expression::outputs({{"p", other.getValues()}}).physicalOutputs()), canonicalize(definition.outputs));

    using Dims = std::vector<uint64_t>;
    EXPECT_EQ(columnGroupMatmulOutputDims(8, false, {1000, 512}, {512, 192}, false, false), (Dims{1000, 1536}));
    EXPECT_EQ(columnGroupMatmulOutputDims(8, false, {1000, 1536}, {512, 192}, false, true), (Dims{1000, 512}));
    EXPECT_EQ(columnGroupMatmulOutputDims(8, true, {1000, 512}, {1000, 1536}, true, false), (Dims{512, 192}));
    EXPECT_THROW((void)columnGroupMatmulOutputDims(8, false, {1000, 510}, {510, 192}, false, false), std::invalid_argument);
    EXPECT_THROW((void)columnGroupMatmulOutputDims(8, false, {1000, 512}, {256, 192}, false, false), std::invalid_argument);
    EXPECT_THROW((void)columnGroupMatmulOutputDims(8, true, {1000, 512}, {999, 1536}, true, false), std::invalid_argument);
    EXPECT_THROW((void)input.columnGroupMatmul(Expression::input("w"), 5, c_out), std::invalid_argument);
    EXPECT_THROW((void)input.columnGroupMatmul(Expression::input("w"), groups, c_out + 1), std::invalid_argument);
    EXPECT_THROW((void)Expression::matmul(Expression::input("a"), Expression::input("b"), false, false, std::nullopt, std::nullopt,
                                          std::nullopt, 4),
                 std::invalid_argument);
}

// On the GPU, with 30 active values of 40: the products and both gradients against host sums, for one group (the
// ordinary packed-row matmul) and more, and nothing read from past the active values.
TEST(DirectConv1dExpression, ColumnGroupMatmulAndItsGradientsMatchTheReference) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(18730);
    const uint64_t batch = 4, capacity = 40;
    const std::vector<uint64_t> host_offsets{0, 5, 5, 7, 30};
    const uint64_t active = host_offsets.back();
    struct Shape {
        uint32_t groups;
        uint64_t k, n;
    };
    const std::vector<Shape> shapes = {{1, 12, 20}, {2, 6, 10}, {4, 3, 5}, {5, 2, 3}, {3, 4, 1}};
    struct Numeric {
        std::string name;
        DataType dtype;
        std::optional<DataType> compute;
        DataType tolerance;
    };
    const std::vector<Numeric> numerics = {{"fp32", DataType::FP32, std::nullopt, DataType::FP32},
                                           {"bf16", DataType::BF16, std::nullopt, DataType::BF16},
                                           {"fp32 on tf32", DataType::FP32, DataType::TF32, DataType::BF16}};
    for (const Shape& shape : shapes) {
        for (const Numeric& numeric : numerics) {
            SCOPED_TRACE(std::to_string(shape.groups) + " groups of " + std::to_string(shape.k) + " into " + std::to_string(shape.n) + ", " +
                         numeric.name);
            const DataType dtype = numeric.dtype;
            const uint64_t g = shape.groups, k = shape.k, n = shape.n, c_in = g * k, c_out = g * n;
            std::vector<float> x = quarterValues(capacity * c_in, rng);
            std::vector<float> dp = storedAll(dtype, randomValues(capacity * c_out, rng));
            for (uint64_t i = active * c_in; i < x.size(); ++i) x[i] = std::numeric_limits<float>::quiet_NaN();
            for (uint64_t i = active * c_out; i < dp.size(); ++i) dp[i] = std::numeric_limits<float>::quiet_NaN();
            const std::vector<float> w = quarterValues(c_in * n, rng);

            const RaggedTensorDescriptor descriptor(dtype, {c_in}, batch, capacity, DataType::UINT32);
            const RaggedExpression products =
                RaggedExpression::input("x", "offsets", descriptor).columnGroupMatmul(Expression::input("w"), shape.groups, c_out, numeric.compute);
            FusedEquation forward = FusedEquation::compile(Expression::outputs({{"p", products.getValues()}}).physicalOutputs(), 0);
            FusedEquation backward = forward.compileBackward({"x", "w"}, "dp");
            ASSERT_FALSE(backward.requiresForwardExecutionForBackward());

            Tensor offsets = offsetsToGpu(host_offsets, stream);
            RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch, capacity, DataType::UINT32));
            partition.setHostOffsets(host_offsets);
            const Tensor x_gpu = toGpu(dtype, {capacity, c_in}, x, stream);
            const Tensor w_gpu = toGpu(dtype, {c_in, n}, w, stream);
            StampedExecutionPlan forward_plan = forward.stamp({{"x", x_gpu}, {"offsets", offsets}, {"w", w_gpu}}, stream);
            EXPECT_EQ(countNamed(forward_plan.stageKindNames(), "Matmul"), 1U);
            forward_plan.run();
            StampedExecutionPlan plan = backward.stamp(
                {{"x", x_gpu}, {"offsets", offsets}, {"w", w_gpu}, {"dp", toGpu(dtype, {capacity, c_out}, dp, stream)}}, stream);
            EXPECT_EQ(countNamed(plan.stageKindNames(), "Matmul"), 2U);
            plan.run();
            stream.synchronize();

            // products[t, j n + q] = sum over c of x[t, j k + c] * w[j k + c, q], and its gradients.
            std::vector<float> expected_p(active * c_out, 0.0F), expected_dx(active * c_in, 0.0F), expected_dw(c_in * n, 0.0F);
            for (uint64_t t = 0; t < active; ++t) {
                for (uint64_t j = 0; j < g; ++j) {
                    for (uint64_t c = 0; c < k; ++c) {
                        for (uint64_t q = 0; q < n; ++q) {
                            const float xv = x[t * c_in + j * k + c], wv = w[(j * k + c) * n + q], dv = dp[t * c_out + j * n + q];
                            expected_p[t * c_out + j * n + q] += xv * wv;
                            expected_dx[t * c_in + j * k + c] += dv * wv;
                            expected_dw[(j * k + c) * n + q] += xv * dv;
                        }
                    }
                }
            }
            EXPECT_EQ(forward_plan.output("p").getDimensions(), (std::vector<uint64_t>{capacity, c_out}));
            EXPECT_EQ(plan.output("x_grad").getDimensions(), (std::vector<uint64_t>{capacity, c_in}));
            EXPECT_EQ(plan.output("w_grad").getDimensions(), (std::vector<uint64_t>{c_in, n}));
            expectNear(fromGpu(forward_plan.output("p"), stream), expected_p, numeric.tolerance, static_cast<float>(k), "products");
            expectNear(fromGpu(plan.output("x_grad"), stream), expected_dx, numeric.tolerance, static_cast<float>(n), "dX");
            expectNear(fromGpu(plan.output("w_grad"), stream), expected_dw, numeric.tolerance, static_cast<float>(active) * 0.25F, "dW");
        }
    }
}

// A grouped mixing convolution: a GEMM by column group, then a fold that reads the planes group by group; both carry
// the groups, and so do the gradients' nodes and the stage the plan joins them into.
TEST(DirectConv1dExpression, GroupedMixingIsAGemmByColumnGroupThenAFoldOfItsGroups) {
    const uint64_t batch = 4, capacity = 40, groups = 4, c_in = 12, c_out = 20, r = 3;
    const RaggedTensorDescriptor descriptor(DataType::FP32, {c_in}, batch, capacity, DataType::UINT32);
    const RaggedExpression input = RaggedExpression::input("x", "offsets", descriptor);
    const RaggedExpression output =
        input.mixConv1d(Expression::input("w"), Expression::input("b"), c_out, r, 1, 2, std::nullopt, std::nullopt, std::nullopt, groups);
    PhysicalOutputs forward = Expression::outputs({{"y", output.getValues()}}).physicalOutputs();
    resolveRaggedDTypes(forward, DataType::FP32);
    size_t matmuls = 0, folds = 0;
    for (const ExprNode& node : forward.expr->nodes) {
        if (node.op == ExprOp::MATMUL) {
            ++matmuls;
            EXPECT_EQ(node.matmul_column_groups, groups);
        } else if (node.op == ExprOp::DIRECT_CONV1D) {
            ++folds;
            EXPECT_TRUE(node.direct_conv1d_fold);
            EXPECT_EQ(node.ragged_conv1d_groups, groups);
        }
    }
    EXPECT_EQ(matmuls, 1U);
    EXPECT_EQ(folds, 1U);
    using Kind = PhysicalExecutionStage::Kind;
    const std::vector<PhysicalExecutionStage> stages = planStagesForTest(forward);
    ASSERT_EQ(stages.size(), 1U);
    ASSERT_EQ(stages[0].kind, Kind::DirectConv1d);
    const std::shared_ptr<CompiledDirectConv1d> mix = compileDirectConv1dStage(stages[0].expr);
    EXPECT_TRUE(mix->mix);
    EXPECT_EQ(mix->groups, groups);
    // x [A, C_in] with the filter [C_in, R * C_out / groups].
    EXPECT_EQ(mix->outputDims({capacity, c_in}, {c_in, r * c_out / groups}), (std::vector<uint64_t>{capacity, c_out}));
    EXPECT_THROW((void)mix->outputDims({capacity, c_in}, {c_in, r * c_out}), std::runtime_error);
    // The fold alone, of grouped planes no GEMM of the plan made.
    const RaggedTensorDescriptor planes_descriptor(DataType::FP32, {r * c_out}, batch, capacity, DataType::UINT32);
    const RaggedExpression folded = RaggedExpression::input("p", "offsets", planes_descriptor)
                                        .foldTapPlanes(Expression::input("b"), c_out, r, 1, 2, std::nullopt, std::nullopt, groups);
    const std::vector<PhysicalExecutionStage> fold_stages = plannedRaggedStages(folded.getValues(), DataType::FP32);
    ASSERT_EQ(fold_stages.size(), 1U);
    ASSERT_EQ(fold_stages[0].kind, Kind::DirectConv1d);
    const std::shared_ptr<CompiledDirectConv1d> fold = compileDirectConv1dStage(fold_stages[0].expr);
    EXPECT_TRUE(fold->fold);
    EXPECT_EQ(fold->groups, groups);

    // The definition accepts a fold with groups and keeps them.
    const ExpressionDefinition definition = ExpressionDefinition::fromOutputs(Expression::outputs({{"y", output.getValues()}}));
    const ExpressionDefinition loaded = ExpressionDefinition::deserialize(definition.architectureJson());
    EXPECT_EQ(canonicalize(loaded.outputs), canonicalize(definition.outputs));
    const RaggedExpression ungrouped = input.mixConv1d(Expression::input("w"), Expression::input("b"), c_out, r, 1, 2);
    EXPECT_NE(canonicalize(Expression::outputs({{"y", ungrouped.getValues()}}).physicalOutputs()), canonicalize(definition.outputs));

    EXPECT_THROW((void)input.mixConv1d(Expression::input("w"), std::nullopt, c_out, r, 1, 2, std::nullopt, std::nullopt, std::nullopt, 5),
                 std::invalid_argument);
    EXPECT_THROW((void)input.mixConv1d(Expression::input("w"), std::nullopt, c_out, r, 1, 2, std::nullopt, std::nullopt, std::nullopt, 0),
                 std::invalid_argument);

    // The kernels: a packet stays within a group of the planes.
    DirectConv1d::RaggedForwardSpec spec;
    spec.channels = 8;
    spec.kernel_width = 3;
    spec.fold = true;
    EXPECT_EQ(DirectConv1d::packetElements(spec), 4U);
    spec.fold_group_channels = 4;
    EXPECT_EQ(DirectConv1d::packetElements(spec), 4U);
    spec.fold_group_channels = 2;
    EXPECT_EQ(DirectConv1d::packetElements(spec), 2U);
    spec.channels = 6;
    spec.fold_group_channels = 3;
    EXPECT_EQ(DirectConv1d::packetElements(spec), 1U);
    spec.fold_group_channels = 4;
    EXPECT_THROW((void)DirectConv1d::emitRaggedForward(spec), std::invalid_argument);
    spec.fold_group_channels = 3;
    spec.fold = false;
    EXPECT_THROW((void)DirectConv1d::emitRaggedForward(spec), std::invalid_argument);
}

// On the GPU: a grouped mixing convolution is the ungrouped one whose filter is zero between groups, so its output
// and gradients are the ungrouped reference's on that filter. Groups of 8, 5 and 2 outputs: whole packets, one channel
// at a time, and packets of two.
namespace {

void groupedMixingMatchesTheReference(const char* expected_engine) {
    Stream stream(0);
    std::mt19937 rng(18750);
    const uint64_t batch = 4, capacity = 40;
    const std::vector<uint64_t> host_offsets{0, 5, 5, 7, 30};
    const uint64_t active = host_offsets.back();
    struct Shape {
        uint64_t groups, cg, m;
    };
    const std::vector<Shape> shapes = {{2, 6, 8}, {4, 3, 5}, {4, 2, 2}};
    struct Geometry {
        std::string name;
        uint64_t r, dilation, pre;
    };
    const std::vector<Geometry> geometries = {{"causal 3 taps", 3, 1, 2}, {"same 4 taps", 4, 1, 1}, {"causal 3 taps dilation 2", 3, 2, 4}};
    struct Numeric {
        std::string name;
        DataType dtype;
        std::optional<DataType> compute;
        DataType tolerance;
    };
    const std::vector<Numeric> numerics = {{"fp32", DataType::FP32, std::nullopt, DataType::FP32},
                                           {"bf16", DataType::BF16, std::nullopt, DataType::BF16},
                                           {"fp32 on tf32", DataType::FP32, DataType::TF32, DataType::BF16}};
    for (const Shape& shape : shapes) {
        const uint64_t groups = shape.groups, cg = shape.cg, m = shape.m, c_in = groups * cg, c_out = groups * m;
        for (const Geometry& g : geometries) {
            for (const Numeric& numeric : numerics) {
                if (numeric.compute.has_value() && &g != &geometries.front()) continue;
                const DataType dtype = numeric.dtype;
                for (const ResultActivation& activation : resultActivations()) {
                    if (activation.name == "tanh" || (&g != &geometries.front() && activation.name != "relu")) continue;
                    SCOPED_TRACE(std::to_string(groups) + " groups of " + std::to_string(cg) + " into " + std::to_string(m) + ", " + g.name + " " +
                                 numeric.name + " " + activation.name);
                    std::vector<float> x = quarterValues(capacity * c_in, rng);
                    std::vector<float> dy = randomValues(capacity * c_out, rng);
                    for (uint64_t i = active * c_in; i < x.size(); ++i) x[i] = std::numeric_limits<float>::quiet_NaN();
                    for (uint64_t i = active * c_out; i < dy.size(); ++i) dy[i] = std::numeric_limits<float>::quiet_NaN();
                    // The layer's filter [C_in, R * m], and the ungrouped filter [C_in, R * C_out] it stands for.
                    const std::vector<float> w = quarterValues(c_in * g.r * m, rng);
                    std::vector<float> planes(c_in * g.r * c_out, 0.0F);
                    for (uint64_t ci = 0; ci < c_in; ++ci) {
                        for (uint64_t k = 0; k < g.r; ++k) {
                            for (uint64_t c = 0; c < m; ++c) planes[ci * (g.r * c_out) + k * c_out + (ci / cg) * m + c] = w[ci * (g.r * m) + k * m + c];
                        }
                    }
                    const std::vector<float> bias = randomValues(c_out, rng);

                    const RaggedTensorDescriptor descriptor(dtype, {c_in}, batch, capacity, DataType::UINT32);
                    std::optional<Expression> epilogue;
                    if (activation.expression) epilogue = activation.expression(Expression::input(kDirectConv1dEpilogueInput));
                    const RaggedExpression output = RaggedExpression::input("x", "offsets", descriptor)
                                                        .mixConv1d(Expression::input("w"), Expression::input("b"), c_out, g.r,
                                                                   static_cast<uint32_t>(g.dilation), static_cast<uint32_t>(g.pre), epilogue,
                                                                   numeric.compute, std::nullopt, groups);
                    FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", output.getValues()}}).physicalOutputs(), 0);
                    FusedEquation backward = forward.compileBackward({"x", "w", "b"}, "dy");
                    ASSERT_TRUE(backward.requiresForwardExecutionForBackward());

                    Tensor offsets = offsetsToGpu(host_offsets, stream);
                    RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch, capacity, DataType::UINT32));
                    partition.setHostOffsets(host_offsets);
                    auto [forward_plan, plan] = backward.stampForwardBackwardPair({{"x", toGpu(dtype, {capacity, c_in}, x, stream)},
                                                                                   {"offsets", offsets},
                                                                                   {"w", toGpu(dtype, {c_in, g.r * m}, w, stream)},
                                                                                   {"b", toGpu(dtype, {c_out}, bias, stream)},
                                                                                   {"dy", toGpu(dtype, {capacity, c_out}, dy, stream)}},
                                                                                  stream);
                    const std::vector<std::string> forward_kinds = forward_plan.stageKindNames();
                    EXPECT_EQ(countNamed(forward_kinds, "Matmul"), 0U);  // the GEMM and the fold are one stage
                    EXPECT_EQ(countNamed(forward_kinds, "DirectConv1d"), 1U);
                    const std::vector<std::string> kinds = plan.stageKindNames();
                    EXPECT_EQ(countNamed(kinds, "DirectConv1dBackward"), 1U);
                    EXPECT_EQ(countNamed(kinds, "Matmul"), 0U);  // the unfold and its two GEMMs are one stage
                    EXPECT_EQ(countNamed(kinds, "FusedKernel"), 0U);
                    EXPECT_EQ(stageDetail(forward_plan, "DirectConv1d"), expected_engine);
                    EXPECT_EQ(stageDetail(plan, "DirectConv1dBackward"), expected_engine);
                    forward_plan.run();
                    plan.run();
                    stream.synchronize();

                    const std::vector<float> bs = storedAll(dtype, bias);
                    const std::vector<float> expected_y =
                        mixReference(x, planes, bs, host_offsets, c_in, c_out, g.r, g.dilation, g.pre, activation.reference);
                    expectNear(fromGpu(forward_plan.output("y"), stream), storedAll(dtype, expected_y), numeric.tolerance, 4.0F, "y");

                    const Gradients expected = mixBackwardReference(x, planes, bias, dy, host_offsets, c_in, c_out, g.r, g.dilation, g.pre,
                                                                    dtype, activation.reference, activation.derivative_from_result);
                    std::vector<float> expected_dw(c_in * g.r * m);
                    for (uint64_t ci = 0; ci < c_in; ++ci) {
                        for (uint64_t k = 0; k < g.r; ++k) {
                            for (uint64_t c = 0; c < m; ++c) {
                                expected_dw[ci * (g.r * m) + k * m + c] = expected.dw[ci * (g.r * c_out) + k * c_out + (ci / cg) * m + c];
                            }
                        }
                    }
                    EXPECT_EQ(plan.output("w_grad").getDimensions(), (std::vector<uint64_t>{c_in, g.r * m}));
                    expectNear(fromGpu(plan.output("x_grad"), stream), expected.dx, numeric.tolerance, 8.0F, "dX");
                    const float scale = static_cast<float>(active) * 0.25F;
                    expectNear(fromGpu(plan.output("w_grad"), stream), expected_dw, numeric.tolerance, scale, "dW");
                    expectNear(fromGpu(plan.output("b_grad"), stream), expected.db, numeric.tolerance, scale, "dBias");
                }
            }
        }
    }
}

}  // namespace

// On each engine (RaggedMixConv1dDirect.h): by the rule these filters are the N-d family's ragged kernels' both ways,
// and by setting the GEMMs' and folds'. The same values either way.
TEST(DirectConv1dExpression, GroupedMixingAndItsGradientsMatchTheReference) {
    REQUIRE_CUDA_DEVICE();
    for (const RaggedMixKernels engine : {RaggedMixKernels::RULE, RaggedMixKernels::GEMM}) {
        const ScopedRaggedMixKernelsForTests scoped_engine(engine);
        const char* const expected_engine = engine == RaggedMixKernels::RULE ? kRaggedMixOnDirectKernels : kRaggedMixOnGemms;
        SCOPED_TRACE(expected_engine);
        groupedMixingMatchesTheReference(expected_engine);
    }
}

// The kernels' larger groups, by the rule: 16 channels a group at 3 and 7 taps (at 7 the forward and the gradients
// are several kernels, with partial sums and dZ in the stage's scratch), 9 taps at 8 a group, and 15 taps at 2 a
// group on rows shorter than the filter. Quarters and 64ths, so the sums are exact and a ReLU's ties are ties on
// every side.
TEST(DirectConv1dExpression, GroupedMixingOnTheKernelsAtSixteenAGroupMatchesTheReference) {
    REQUIRE_CUDA_DEVICE();
    const ScopedRaggedMixKernelsForTests by_the_rule(RaggedMixKernels::RULE);
    Stream stream(0);
    std::mt19937 rng(22570);
    const uint64_t batch = 5, capacity = 72;
    const std::vector<uint64_t> host_offsets{0, 5, 5, 7, 30, 66};  // rows of 5, none, 2, 23 and 36 values
    const uint64_t active = host_offsets.back();
    struct Shape {
        std::string name;
        uint64_t groups, cg, m, r, dilation, pre;
    };
    const std::vector<Shape> shapes = {{"16 a group, same 3 taps", 2, 16, 16, 3, 1, 1},
                                       {"16 a group, same 7 taps", 2, 16, 16, 7, 1, 3},
                                       {"16 a group, causal 3 taps dilation 8", 2, 16, 16, 3, 8, 16},
                                       {"8 a group, same 9 taps", 3, 8, 8, 9, 1, 4},
                                       {"2 into 4 a group, causal 15 taps", 4, 2, 4, 15, 1, 14},
                                       {"12 into 16 a group, same 5 taps dilation 2", 2, 12, 16, 5, 2, 4}};
    for (const Shape& shape : shapes) {
        const uint64_t groups = shape.groups, cg = shape.cg, m = shape.m, r = shape.r, c_in = groups * cg, c_out = groups * m;
        for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
            for (const ResultActivation& activation : resultActivations()) {
                if (activation.name == "tanh") continue;
                SCOPED_TRACE(shape.name + (dtype == DataType::FP32 ? " fp32 " : " bf16 ") + activation.name);
                std::vector<float> x = quarterValues(capacity * c_in, rng);
                std::vector<float> dy = randomValues(capacity * c_out, rng);
                for (uint64_t i = active * c_in; i < x.size(); ++i) x[i] = std::numeric_limits<float>::quiet_NaN();
                for (uint64_t i = active * c_out; i < dy.size(); ++i) dy[i] = std::numeric_limits<float>::quiet_NaN();
                // The layer's filter [C_in, R * m], and the ungrouped filter [C_in, R * C_out] it stands for.
                const std::vector<float> w = quarterValues(c_in * r * m, rng);
                std::vector<float> planes(c_in * r * c_out, 0.0F);
                for (uint64_t ci = 0; ci < c_in; ++ci) {
                    for (uint64_t k = 0; k < r; ++k) {
                        for (uint64_t c = 0; c < m; ++c) planes[ci * (r * c_out) + k * c_out + (ci / cg) * m + c] = w[ci * (r * m) + k * m + c];
                    }
                }
                const std::vector<float> bias = randomValues(c_out, rng);

                const RaggedTensorDescriptor descriptor(dtype, {c_in}, batch, capacity, DataType::UINT32);
                std::optional<Expression> epilogue;
                if (activation.expression) epilogue = activation.expression(Expression::input(kDirectConv1dEpilogueInput));
                const RaggedExpression output = RaggedExpression::input("x", "offsets", descriptor)
                                                    .mixConv1d(Expression::input("w"), Expression::input("b"), c_out, r,
                                                               static_cast<uint32_t>(shape.dilation), static_cast<uint32_t>(shape.pre), epilogue,
                                                               std::nullopt, std::nullopt, groups);
                FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", output.getValues()}}).physicalOutputs(), 0);
                FusedEquation backward = forward.compileBackward({"x", "w", "b"}, "dy");

                Tensor offsets = offsetsToGpu(host_offsets, stream);
                RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch, capacity, DataType::UINT32));
                partition.setHostOffsets(host_offsets);
                Tensor gpu_x = toGpu(dtype, {capacity, c_in}, x, stream);
                auto [forward_plan, plan] = backward.stampForwardBackwardPair({{"x", gpu_x},
                                                                               {"offsets", offsets},
                                                                               {"w", toGpu(dtype, {c_in, r * m}, w, stream)},
                                                                               {"b", toGpu(dtype, {c_out}, bias, stream)},
                                                                               {"dy", toGpu(dtype, {capacity, c_out}, dy, stream)}},
                                                                              stream);
                EXPECT_EQ(stageDetail(forward_plan, "DirectConv1d"), kRaggedMixOnDirectKernels);
                EXPECT_EQ(stageDetail(plan, "DirectConv1dBackward"), kRaggedMixOnDirectKernels);
                forward_plan.run();
                plan.run();
                stream.synchronize();

                const std::vector<float> expected_y =
                    mixReference(x, planes, storedAll(dtype, bias), host_offsets, c_in, c_out, r, shape.dilation, shape.pre, activation.reference);
                expectNear(fromGpu(forward_plan.output("y"), stream), storedAll(dtype, expected_y), dtype, 16.0F, "y");
                const Gradients expected = mixBackwardReference(x, planes, bias, dy, host_offsets, c_in, c_out, r, shape.dilation, shape.pre, dtype,
                                                                activation.reference, activation.derivative_from_result);
                std::vector<float> expected_dw(c_in * r * m);
                for (uint64_t ci = 0; ci < c_in; ++ci) {
                    for (uint64_t k = 0; k < r; ++k) {
                        for (uint64_t c = 0; c < m; ++c) {
                            expected_dw[ci * (r * m) + k * m + c] = expected.dw[ci * (r * c_out) + k * c_out + (ci / cg) * m + c];
                        }
                    }
                }
                expectNear(fromGpu(plan.output("x_grad"), stream), expected.dx, dtype, 16.0F, "dX");
                const float scale = static_cast<float>(active) * 0.25F;
                expectNear(fromGpu(plan.output("w_grad"), stream), expected_dw, dtype, scale, "dW");
                expectNear(fromGpu(plan.output("b_grad"), stream), expected.db, dtype, scale, "dBias");
                // The kernels write nothing of x: what is past the active values is as it was.
                const std::vector<float> x_after = fromGpu(gpu_x, stream);
                for (uint64_t i = active * c_in; i < x_after.size(); ++i) ASSERT_TRUE(std::isnan(x_after[i])) << "x element " << i;
            }
        }
    }
}

// The joined stages cut the taps into chunks where a row bucket's planes are past the rule's cap
// (RaggedMixConv1d.h). With the cap set to two taps' planes at capacity, so that these small convolutions run in
// chunks: the same output and gradients as in one chunk, and the same stages.
TEST(DirectConv1dExpression, MixingInChunksOfItsTapsMatchesOneChunk) {
    REQUIRE_CUDA_DEVICE();
    const ScopedRaggedMixKernelsForTests on_the_gemms(RaggedMixKernels::GEMM);  // the chunks are that engine's
    Stream stream(0);
    std::mt19937 rng(19040);
    struct RestoreCap {
        ~RestoreCap() { setMixConv1dPlaneCapBytesForTests(std::nullopt); }
    } restore;
    const uint64_t batch = 4, capacity = 40;
    const std::vector<uint64_t> host_offsets{0, 5, 5, 7, 30};
    const uint64_t active = host_offsets.back();
    struct Geometry {
        std::string name;
        uint64_t groups, cg, m, r, dilation, pre;
    };
    const std::vector<Geometry> geometries = {{"ungrouped, causal 5 taps", 1, 12, 8, 5, 1, 4},
                                              {"2 groups, same 4 taps dilation 2", 2, 6, 8, 4, 2, 3},
                                              {"4 groups, causal 7 taps", 4, 2, 4, 7, 1, 6}};
    for (const Geometry& g : geometries) {
        const uint64_t c_in = g.groups * g.cg, c_out = g.groups * g.m;
        for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
            SCOPED_TRACE(g.name + (dtype == DataType::FP32 ? " fp32" : " bf16"));
            const uint64_t element_bytes = dtype == DataType::FP32 ? 4 : 2;
            std::vector<float> x = quarterValues(capacity * c_in, rng);
            std::vector<float> dy = randomValues(capacity * c_out, rng);
            for (uint64_t i = active * c_in; i < x.size(); ++i) x[i] = std::numeric_limits<float>::quiet_NaN();
            for (uint64_t i = active * c_out; i < dy.size(); ++i) dy[i] = std::numeric_limits<float>::quiet_NaN();
            const std::vector<float> w = quarterValues(c_in * g.r * g.m, rng);
            const std::vector<float> bias = randomValues(c_out, rng);

            const RaggedTensorDescriptor descriptor(dtype, {c_in}, batch, capacity, DataType::UINT32);
            const RaggedExpression output = RaggedExpression::input("x", "offsets", descriptor)
                                                .mixConv1d(Expression::input("w"), Expression::input("b"), c_out, g.r,
                                                           static_cast<uint32_t>(g.dilation), static_cast<uint32_t>(g.pre),
                                                           Expression::input(kDirectConv1dEpilogueInput).max(Expression(0.0)), std::nullopt,
                                                           std::nullopt, g.groups);
            FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", output.getValues()}}).physicalOutputs(), 0);
            FusedEquation backward = forward.compileBackward({"x", "w", "b"}, "dy");
            Tensor offsets = offsetsToGpu(host_offsets, stream);
            RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch, capacity, DataType::UINT32));
            partition.setHostOffsets(host_offsets);
            const Tensor w_gpu = toGpu(dtype, {c_in, g.r * g.m}, w, stream), b_gpu = toGpu(dtype, {c_out}, bias, stream);
            const Tensor dy_gpu = toGpu(dtype, {capacity, c_out}, dy, stream);

            struct Results {
                std::vector<float> y, dx, dw, db;
            };
            const auto run = [&]() {
                // The stages zero x between the active rows and their bucket: a fresh copy for each.
                const std::unordered_map<std::string, Tensor> inputs = {
                    {"x", toGpu(dtype, {capacity, c_in}, x, stream)}, {"offsets", offsets}, {"w", w_gpu}, {"b", b_gpu}, {"dy", dy_gpu}};
                auto [forward_plan, plan] = backward.stampForwardBackwardPair(inputs, stream);
                EXPECT_EQ(countNamed(forward_plan.stageKindNames(), "Matmul"), 0U);
                EXPECT_EQ(countNamed(forward_plan.stageKindNames(), "DirectConv1d"), 1U);
                EXPECT_EQ(countNamed(plan.stageKindNames(), "Matmul"), 0U);
                EXPECT_EQ(countNamed(plan.stageKindNames(), "DirectConv1dBackward"), 1U);
                forward_plan.run();
                plan.run();
                stream.synchronize();
                return Results{fromGpu(forward_plan.output("y"), stream), fromGpu(plan.output("x_grad"), stream),
                               fromGpu(plan.output("w_grad"), stream), fromGpu(plan.output("b_grad"), stream)};
            };
            setMixConv1dPlaneCapBytesForTests(std::nullopt);
            const Results whole = run();
            // Two taps' planes at capacity: every bucket that holds these 30 values runs in chunks, both directions.
            const uint64_t cap = 2 * capacity * c_out * element_bytes;
            setMixConv1dPlaneCapBytesForTests(cap);
            ASSERT_GT(mixConv1dChunks(32, c_out, static_cast<uint32_t>(g.r), element_bytes, mixConv1dPlaneCapBytes(0, false, g.cg)).chunks, 1U);
            ASSERT_GT(mixConv1dChunks(32, c_out, static_cast<uint32_t>(g.r), element_bytes, mixConv1dPlaneCapBytes(0, true, g.cg)).chunks, 1U);
            const Results chunked = run();
            setMixConv1dPlaneCapBytesForTests(std::nullopt);

            const auto activeOf = [&](std::vector<float> values, uint64_t channels) {
                values.resize(active * channels);
                return values;
            };
            const float scale = static_cast<float>(active) * 0.25F;
            expectNear(activeOf(chunked.y, c_out), activeOf(whole.y, c_out), dtype, 4.0F, "y");
            expectNear(activeOf(chunked.dx, c_in), activeOf(whole.dx, c_in), dtype, 8.0F, "dX");
            expectNear(chunked.dw, whole.dw, dtype, scale, "dW");
            expectNear(chunked.db, whole.db, dtype, scale, "dBias");
        }
    }
}

// A backward that holds dW without dX (a first layer's) or dX without dW is one stage too, with the one GEMM it has and
// without the operand that GEMM does not read. Its gradients are those of the backward that holds every one, in one
// chunk and in chunks of the taps.
TEST(DirectConv1dExpression, MixingWithOneOfDxAndDwMatchesTheBackwardWithBoth) {
    REQUIRE_CUDA_DEVICE();
    // The GEMMs' either way: a backward with one of dX and dW is theirs under every setting, and with both the rule
    // would take the kernels.
    const ScopedRaggedMixKernelsForTests on_the_gemms(RaggedMixKernels::GEMM);
    Stream stream(0);
    std::mt19937 rng(19130);
    struct RestoreCap {
        ~RestoreCap() { setMixConv1dPlaneCapBytesForTests(std::nullopt); }
    } restore;
    const uint64_t batch = 4, capacity = 40;
    const std::vector<uint64_t> host_offsets{0, 5, 5, 7, 30};
    const uint64_t active = host_offsets.back();
    struct Geometry {
        std::string name;
        uint64_t groups, cg, m, r, dilation, pre;
    };
    const std::vector<Geometry> geometries = {{"ungrouped, causal 5 taps", 1, 12, 8, 5, 1, 4}, {"4 groups, causal 7 taps", 4, 2, 4, 7, 1, 6}};
    const Expression z = Expression::input(kDirectConv1dEpilogueInput);
    struct Activation {
        std::string name;
        Expression epilogue;
    };
    // ReLU's derivative is taken at the output, GELU's at the pre-activation the forward keeps.
    const std::vector<Activation> activations = {{"relu", z.max(Expression(0.0))}, {"gelu", z.gelu()}};
    const std::vector<std::vector<std::string>> subsets = {{"w", "b"}, {"x", "b"}, {"x"}, {"w"}};
    for (const Geometry& g : geometries) {
        const uint64_t c_in = g.groups * g.cg, c_out = g.groups * g.m;
        for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
            for (const Activation& activation : activations) {
                const uint64_t element_bytes = dtype == DataType::FP32 ? 4 : 2;
                std::vector<float> x = quarterValues(capacity * c_in, rng);
                std::vector<float> dy = randomValues(capacity * c_out, rng);
                for (uint64_t i = active * c_in; i < x.size(); ++i) x[i] = std::numeric_limits<float>::quiet_NaN();
                for (uint64_t i = active * c_out; i < dy.size(); ++i) dy[i] = std::numeric_limits<float>::quiet_NaN();
                const std::vector<float> w = quarterValues(c_in * g.r * g.m, rng);
                const std::vector<float> bias = randomValues(c_out, rng);

                const RaggedTensorDescriptor descriptor(dtype, {c_in}, batch, capacity, DataType::UINT32);
                const RaggedExpression output = RaggedExpression::input("x", "offsets", descriptor)
                                                    .mixConv1d(Expression::input("w"), Expression::input("b"), c_out, g.r,
                                                               static_cast<uint32_t>(g.dilation), static_cast<uint32_t>(g.pre), activation.epilogue,
                                                               std::nullopt, std::nullopt, g.groups);
                FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", output.getValues()}}).physicalOutputs(), 0);
                Tensor offsets = offsetsToGpu(host_offsets, stream);
                RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch, capacity, DataType::UINT32));
                partition.setHostOffsets(host_offsets);
                const Tensor w_gpu = toGpu(dtype, {c_in, g.r * g.m}, w, stream), b_gpu = toGpu(dtype, {c_out}, bias, stream);
                const Tensor dy_gpu = toGpu(dtype, {capacity, c_out}, dy, stream);

                const auto run = [&](const std::vector<std::string>& wrt) {
                    FusedEquation backward = forward.compileBackward(wrt, "dy");
                    // The stages zero x between the active rows and their bucket: a fresh copy for each.
                    const std::unordered_map<std::string, Tensor> inputs = {
                        {"x", toGpu(dtype, {capacity, c_in}, x, stream)}, {"offsets", offsets}, {"w", w_gpu}, {"b", b_gpu}, {"dy", dy_gpu}};
                    auto [forward_plan, plan] = backward.stampForwardBackwardPair(inputs, stream);
                    EXPECT_EQ(countNamed(plan.stageKindNames(), "Matmul"), 0U);
                    EXPECT_EQ(countNamed(plan.stageKindNames(), "DirectConv1dBackward"), 1U);
                    forward_plan.run();
                    plan.run();
                    stream.synchronize();
                    std::unordered_map<std::string, std::vector<float>> gradients;
                    for (const std::string& name : wrt) gradients[name] = fromGpu(plan.output(name + "_grad"), stream);
                    // dX's values past the active ones are not written.
                    if (gradients.contains("x")) gradients["x"].resize(active * c_in);
                    return gradients;
                };
                for (const bool chunked : {false, true}) {
                    // Two taps' planes at capacity: every bucket that holds these 30 values runs in chunks.
                    setMixConv1dPlaneCapBytesForTests(chunked ? std::optional<uint64_t>(2 * capacity * c_out * element_bytes) : std::nullopt);
                    const std::unordered_map<std::string, std::vector<float>> all = run({"x", "w", "b"});
                    for (const std::vector<std::string>& subset : subsets) {
                        std::string held;
                        for (const std::string& name : subset) held += (held.empty() ? "" : " ") + name;
                        SCOPED_TRACE(g.name + (dtype == DataType::FP32 ? " fp32 " : " bf16 ") + activation.name + (chunked ? ", in chunks" : ", one chunk") +
                                     ", gradients of " + held);
                        const std::unordered_map<std::string, std::vector<float>> got = run(subset);
                        for (const std::string& name : subset) {
                            const float scale = name == "x" ? 8.0F : static_cast<float>(active) * 0.25F;
                            expectNear(got.at(name), all.at(name), dtype, scale, name.c_str());
                        }
                    }
                }
                setMixConv1dPlaneCapBytesForTests(std::nullopt);
            }
        }
    }
}

// Filters wider than the 1-d direct kernels' 64 taps (DirectConv1d::kMaxKernelWidth). Rows longer than the filter and
// shorter, one group and two, causal and same, widths that are and are not whole chunks of the fold's 16 taps (the
// GEMM engine's fold and unfold take their taps as loops).
namespace {

void wideMixingMatchesTheReference(const char* expected_engine) {
    Stream stream(0);
    std::mt19937 rng(18930);
    const uint64_t batch = 4, capacity = 400;
    const std::vector<uint64_t> host_offsets{0, 150, 150, 163, 390};  // 150 values, none, 13 and 227
    const uint64_t active = host_offsets.back();
    struct Shape {
        uint64_t groups, cg, m;
    };
    const std::vector<Shape> shapes = {{1, 5, 4}, {2, 3, 4}};
    struct Geometry {
        std::string name;
        uint64_t r, dilation, pre;
    };
    const std::vector<Geometry> geometries = {
        {"causal 70 taps", 70, 1, 69}, {"same 96 taps dilation 2", 96, 2, 95}, {"same 129 taps", 129, 1, 64}};
    struct Numeric {
        std::string name;
        DataType dtype;
        std::optional<DataType> compute;
        DataType tolerance;
    };
    const std::vector<Numeric> numerics = {{"fp32", DataType::FP32, std::nullopt, DataType::FP32},
                                           {"bf16", DataType::BF16, std::nullopt, DataType::BF16},
                                           {"fp32 on tf32", DataType::FP32, DataType::TF32, DataType::BF16}};
    for (const Shape& shape : shapes) {
        const uint64_t groups = shape.groups, cg = shape.cg, m = shape.m, c_in = groups * cg, c_out = groups * m;
        for (const Geometry& g : geometries) {
            ASSERT_GT(g.r, DirectConv1d::kMaxKernelWidth);
            for (const Numeric& numeric : numerics) {
                if (numeric.compute.has_value() && &g != &geometries.front()) continue;
                const DataType dtype = numeric.dtype;
                for (const ResultActivation& activation : resultActivations()) {
                    if (activation.name == "tanh" || (&g != &geometries.front() && activation.name != "relu")) continue;
                    SCOPED_TRACE(std::to_string(groups) + " groups of " + std::to_string(cg) + " into " + std::to_string(m) + ", " + g.name + " " +
                                 numeric.name + " " + activation.name);
                    std::vector<float> x = quarterValues(capacity * c_in, rng);
                    std::vector<float> dy = randomValues(capacity * c_out, rng);
                    for (uint64_t i = active * c_in; i < x.size(); ++i) x[i] = std::numeric_limits<float>::quiet_NaN();
                    for (uint64_t i = active * c_out; i < dy.size(); ++i) dy[i] = std::numeric_limits<float>::quiet_NaN();
                    // The layer's filter [C_in, R * m], and the ungrouped filter [C_in, R * C_out] it stands for.
                    const std::vector<float> w = quarterValues(c_in * g.r * m, rng);
                    std::vector<float> planes(c_in * g.r * c_out, 0.0F);
                    for (uint64_t ci = 0; ci < c_in; ++ci) {
                        for (uint64_t k = 0; k < g.r; ++k) {
                            for (uint64_t c = 0; c < m; ++c) planes[ci * (g.r * c_out) + k * c_out + (ci / cg) * m + c] = w[ci * (g.r * m) + k * m + c];
                        }
                    }
                    const std::vector<float> bias = randomValues(c_out, rng);

                    const RaggedTensorDescriptor descriptor(dtype, {c_in}, batch, capacity, DataType::UINT32);
                    std::optional<Expression> epilogue;
                    if (activation.expression) epilogue = activation.expression(Expression::input(kDirectConv1dEpilogueInput));
                    const RaggedExpression output = RaggedExpression::input("x", "offsets", descriptor)
                                                        .mixConv1d(Expression::input("w"), Expression::input("b"), c_out, g.r,
                                                                   static_cast<uint32_t>(g.dilation), static_cast<uint32_t>(g.pre), epilogue,
                                                                   numeric.compute, std::nullopt, groups);
                    FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", output.getValues()}}).physicalOutputs(), 0);
                    FusedEquation backward = forward.compileBackward({"x", "w", "b"}, "dy");

                    Tensor offsets = offsetsToGpu(host_offsets, stream);
                    RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch, capacity, DataType::UINT32));
                    partition.setHostOffsets(host_offsets);
                    auto [forward_plan, plan] = backward.stampForwardBackwardPair({{"x", toGpu(dtype, {capacity, c_in}, x, stream)},
                                                                                   {"offsets", offsets},
                                                                                   {"w", toGpu(dtype, {c_in, g.r * m}, w, stream)},
                                                                                   {"b", toGpu(dtype, {c_out}, bias, stream)},
                                                                                   {"dy", toGpu(dtype, {capacity, c_out}, dy, stream)}},
                                                                                  stream);
                    const std::vector<std::string> forward_kinds = forward_plan.stageKindNames();
                    EXPECT_EQ(countNamed(forward_kinds, "Matmul"), 0U);  // one stage on either engine
                    EXPECT_EQ(countNamed(forward_kinds, "DirectConv1d"), 1U);
                    const std::vector<std::string> kinds = plan.stageKindNames();
                    EXPECT_EQ(countNamed(kinds, "DirectConv1dBackward"), 1U);
                    EXPECT_EQ(countNamed(kinds, "Matmul"), 0U);  // one stage on either engine
                    EXPECT_EQ(countNamed(kinds, "FusedKernel"), 0U);
                    EXPECT_EQ(stageDetail(forward_plan, "DirectConv1d"), expected_engine);
                    EXPECT_EQ(stageDetail(plan, "DirectConv1dBackward"), expected_engine);
                    forward_plan.run();
                    plan.run();
                    stream.synchronize();

                    // Sums of up to r * cg products of quarters: the reference's and either engine's FP32 sums are exact.
                    const std::vector<float> bs = storedAll(dtype, bias);
                    const std::vector<float> expected_y =
                        mixReference(x, planes, bs, host_offsets, c_in, c_out, g.r, g.dilation, g.pre, activation.reference);
                    expectNear(fromGpu(forward_plan.output("y"), stream), storedAll(dtype, expected_y), numeric.tolerance, 4.0F, "y");

                    const Gradients expected = mixBackwardReference(x, planes, bias, dy, host_offsets, c_in, c_out, g.r, g.dilation, g.pre,
                                                                    dtype, activation.reference, activation.derivative_from_result);
                    std::vector<float> expected_dw(c_in * g.r * m);
                    for (uint64_t ci = 0; ci < c_in; ++ci) {
                        for (uint64_t k = 0; k < g.r; ++k) {
                            for (uint64_t c = 0; c < m; ++c) {
                                expected_dw[ci * (g.r * m) + k * m + c] = expected.dw[ci * (g.r * c_out) + k * c_out + (ci / cg) * m + c];
                            }
                        }
                    }
                    EXPECT_EQ(plan.output("w_grad").getDimensions(), (std::vector<uint64_t>{c_in, g.r * m}));
                    // The gradients' terms are products of quarters and sixty-fourths too: exact sums, so what is left
                    // is the rounding of each result to its dtype.
                    expectNear(fromGpu(plan.output("x_grad"), stream), expected.dx, numeric.tolerance, 8.0F, "dX");
                    expectNear(fromGpu(plan.output("w_grad"), stream), expected_dw, numeric.tolerance, 8.0F, "dW");
                    expectNear(fromGpu(plan.output("b_grad"), stream), expected.db, numeric.tolerance, 8.0F, "dBias");
                }
            }
        }
    }
}

}  // namespace

// On each engine (RaggedMixConv1dDirect.h), the same values either way: by the rule the N-d family's ragged kernels,
// which take a filter this wide in several kernels a direction (up to eight of the forward here, their partial sums
// in the stage's scratch), and by setting the GEMMs, the fold and the unfold.
TEST(DirectConv1dExpression, WideMixingAndItsGradientsMatchTheReference) {
    REQUIRE_CUDA_DEVICE();
    for (const RaggedMixKernels engine : {RaggedMixKernels::RULE, RaggedMixKernels::GEMM}) {
        const ScopedRaggedMixKernelsForTests scoped_engine(engine);
        const char* const expected_engine = engine == RaggedMixKernels::RULE ? kRaggedMixOnDirectKernels : kRaggedMixOnGemms;
        SCOPED_TRACE(expected_engine);
        wideMixingMatchesTheReference(expected_engine);
    }
}

// The epilogues whose derivative needs z: the forward stamped for training stores the fold's pre-activation, the
// backward takes the derivative there, and the forward's output is what a forward without it computes.
TEST(DirectConv1dExpression, MixingGradientsThroughAKeptPreActivationMatchTheReference) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(18611);
    const uint64_t batch = 4, capacity = 40, c_in = 12, c_out = 20;
    const std::vector<uint64_t> host_offsets{0, 5, 5, 7, 30};
    const uint64_t active = host_offsets.back();
    struct Geometry {
        std::string name;
        uint64_t r, dilation, pre;
    };
    const std::vector<Geometry> geometries = {
        {"causal 4 taps", 4, 1, 3}, {"same 4 taps", 4, 1, 1}, {"causal 3 taps dilation 2", 3, 2, 4}, {"1 tap", 1, 1, 0}};
    struct Numeric {
        std::string name;
        DataType dtype;
        std::optional<DataType> compute;
        DataType tolerance;
    };
    const std::vector<Numeric> numerics = {{"fp32", DataType::FP32, std::nullopt, DataType::FP32},
                                           {"bf16", DataType::BF16, std::nullopt, DataType::BF16},
                                           {"fp32 on tf32", DataType::FP32, DataType::TF32, DataType::BF16},
                                           {"bf16 on fp32", DataType::BF16, DataType::FP32, DataType::BF16}};
    for (const Geometry& g : geometries) {
        for (const Numeric& numeric : numerics) {
            if (numeric.compute.has_value() && &g != &geometries.front()) continue;
            const DataType dtype = numeric.dtype;
            for (const Activation& activation : activations()) {
                if (activation.name != "gelu" && activation.name != "swish" && activation.name != "softplus") continue;
                if (&g != &geometries.front() && activation.name != "gelu") continue;
                for (const bool with_bias : {true, false}) {
                    if (!with_bias && (&g != &geometries.front() || activation.name != "gelu")) continue;
                    SCOPED_TRACE(g.name + " " + numeric.name + " " + activation.name + (with_bias ? "" : " without a bias"));
                    std::vector<float> x = quarterValues(capacity * c_in, rng);
                    std::vector<float> dy = randomValues(capacity * c_out, rng);
                    // Nothing may come from the values past the active ones.
                    for (uint64_t i = active * c_in; i < x.size(); ++i) x[i] = std::numeric_limits<float>::quiet_NaN();
                    for (uint64_t i = active * c_out; i < dy.size(); ++i) dy[i] = std::numeric_limits<float>::quiet_NaN();
                    const std::vector<float> planes = quarterValues(c_in * g.r * c_out, rng);
                    const std::vector<float> bias = with_bias ? storedAll(dtype, randomValues(c_out, rng)) : std::vector<float>{};

                    const RaggedTensorDescriptor descriptor(dtype, {c_in}, batch, capacity, DataType::UINT32);
                    const RaggedExpression output =
                        RaggedExpression::input("x", "offsets", descriptor)
                            .mixConv1d(Expression::input("w"), with_bias ? std::optional<Expression>(Expression::input("b")) : std::nullopt,
                                       c_out, g.r, static_cast<uint32_t>(g.dilation), static_cast<uint32_t>(g.pre),
                                       activation.expression(Expression::input(kDirectConv1dEpilogueInput)), numeric.compute);
                    FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", output.getValues()}}).physicalOutputs(), 0);
                    std::vector<std::string> wrt = {"x", "w"};
                    if (with_bias) wrt.push_back("b");
                    FusedEquation backward = forward.compileBackward(wrt, "dy");
                    ASSERT_TRUE(backward.requiresForwardExecutionForBackward());

                    Tensor offsets = offsetsToGpu(host_offsets, stream);
                    RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch, capacity, DataType::UINT32));
                    partition.setHostOffsets(host_offsets);
                    std::unordered_map<std::string, Tensor> forward_inputs = {{"x", toGpu(dtype, {capacity, c_in}, x, stream)},
                                                                              {"offsets", offsets},
                                                                              {"w", toGpu(dtype, {c_in, g.r * c_out}, planes, stream)}};
                    if (with_bias) forward_inputs.emplace("b", toGpu(dtype, {c_out}, bias, stream));
                    std::unordered_map<std::string, Tensor> inputs = forward_inputs;
                    inputs.emplace("dy", toGpu(dtype, {capacity, c_out}, dy, stream));

                    // A forward alone keeps nothing.
                    StampedExecutionPlan inference = forward.stamp(forward_inputs, stream);
                    EXPECT_TRUE(inference.retainedForwardPreactivationValues().empty());
                    EXPECT_TRUE(inference.retainedForwardValues().empty());
                    inference.run();
                    stream.synchronize();
                    const std::vector<float> inference_y = fromGpu(inference.output("y"), stream);

                    auto [forward_plan, plan] = backward.stampForwardBackwardPair(inputs, stream);
                    // The training forward is the inference forward's stage (the GEMM and the fold joined, which zeroes
                    // x between the active rows and their bucket itself); the pre-activation is the one value it retains.
                    const std::vector<std::string> forward_kinds = forward_plan.stageKindNames();
                    EXPECT_EQ(forward_kinds, inference.stageKindNames());
                    EXPECT_EQ(countNamed(forward_kinds, "Matmul"), 0U);  // the GEMM and the fold are one stage
                    EXPECT_EQ(countNamed(forward_kinds, "DirectConv1d"), 1U);
                    ASSERT_EQ(forward_plan.retainedForwardPreactivationValues().size(), 1U);
                    EXPECT_TRUE(forward_plan.retainedForwardValues().empty());
                    const Tensor kept = forward_plan.retainedForwardPreactivationValues().begin()->second;
                    EXPECT_EQ(kept.getDataType(), dtype);
                    EXPECT_EQ(kept.getDimensions(), (std::vector<uint64_t>{capacity, c_out}));
                    const std::vector<std::string> kinds = plan.stageKindNames();
                    EXPECT_EQ(countNamed(kinds, "DirectConv1dBackward"), 1U);
                    EXPECT_EQ(countNamed(kinds, "Matmul"), 0U);  // the unfold and its two GEMMs are one stage
                    EXPECT_EQ(countNamed(kinds, "FusedKernel"), 0U);
                    forward_plan.run();
                    plan.run();
                    stream.synchronize();

                    // Storing the pre-activation changes nothing of the output.
                    const std::vector<float> training_y = fromGpu(forward_plan.output("y"), stream);
                    ASSERT_EQ(training_y.size(), inference_y.size());
                    EXPECT_EQ(std::memcmp(training_y.data(), inference_y.data(), active * c_out * sizeof(float)), 0);
                    // What is kept: the taps' sums, before the bias and the epilogue. Stored where the backward reads
                    // it: not for these filters on the kernels, whose one gradient kernel sums Z again.
                    const bool stored = forwardStoresThePreactivation(forward_plan, plan);
                    EXPECT_EQ(stored, stageDetail(plan, "DirectConv1dBackward") != kRaggedMixOnDirectKernels);
                    if (stored) {
                        const std::vector<float> sums =
                            mixReference(x, planes, {}, host_offsets, c_in, c_out, g.r, g.dilation, g.pre, [](double z) { return z; });
                        expectNear(fromGpu(kept, stream), storedAll(dtype, sums), numeric.tolerance, 1.0F, "the kept pre-activation");
                    }

                    const Gradients expected = mixBackwardReference(x, planes, bias, dy, host_offsets, c_in, c_out, g.r, g.dilation, g.pre, dtype,
                                                                    activation.reference, nullptr, activation.derivative);
                    expectNear(fromGpu(plan.output("x_grad"), stream), expected.dx, numeric.tolerance, 8.0F, "dX");
                    const float scale = static_cast<float>(active) * 0.25F;
                    expectNear(fromGpu(plan.output("w_grad"), stream), expected.dw, numeric.tolerance, scale, "dW");
                    if (with_bias) expectNear(fromGpu(plan.output("b_grad"), stream), expected.db, numeric.tolerance, scale, "dBias");
                }
            }
        }
    }
}

// The same on each engine, for the groups the N-d family's ragged kernels take: epilogues whose derivative needs z
// (by what their expression's derivative reads, whatever they are called). The training forward keeps the taps' sums
// on either engine. A backward that holds x (dW asked for) is the forward's engine's: the kernels read what was kept
// where a gradient is several kernels and where the stage holds no filter (dW alone), and sum Z again where one
// kernel does. dX alone is the GEMMs', reading the pre-activation whichever engine's forward stored it. The pair's
// plans are linked, and the forward stores the pre-activation where the backward reads it and not where it does not.
namespace {

void groupedMixingThroughAKeptPreActivationMatchesTheReference(const char* expected_engine) {
    Stream stream(0);
    std::mt19937 rng(22960);
    const uint64_t batch = 4, capacity = 40;
    const std::vector<uint64_t> host_offsets{0, 5, 5, 7, 30};
    const uint64_t active = host_offsets.back();
    struct Case {
        std::string name;
        uint64_t groups, cg, m, r, dilation, pre;
        DataType dtype;
        std::string activation;
        std::vector<std::string> wrt;
        // The kernels' gradient at Z is one kernel, which sums Z again: with x and the filter held, their backward
        // does not read the kept pre-activation.
        bool one_kernel_at_z = false;
    };
    const std::vector<std::string> all = {"x", "w", "b"};
    const std::vector<Case> cases = {
        {"3 into 5, causal 3 taps", 4, 3, 5, 3, 1, 2, DataType::FP32, "gelu", all, true},
        {"3 into 5, causal 3 taps", 4, 3, 5, 3, 1, 2, DataType::BF16, "gelu", all, true},
        {"3 into 5, causal 3 taps", 4, 3, 5, 3, 1, 2, DataType::FP32, "swish", all, true},
        {"3 into 5, causal 3 taps", 4, 3, 5, 3, 1, 2, DataType::BF16, "swish", all, true},
        {"3 into 5, causal 3 taps", 4, 3, 5, 3, 1, 2, DataType::FP32, "softplus", all, true},
        {"6 into 8, same 4 taps", 2, 6, 8, 4, 1, 1, DataType::BF16, "swish", all, true},
        {"2 into 2, causal 3 taps at dilation 2", 4, 2, 2, 3, 2, 4, DataType::FP32, "gelu", all, true},
        // A forward and a backward of several kernels each: the last forward kernel keeps the sums, and the backward's
        // kernels read them (the 3-tap cases above are one kernel, which sums Z again).
        {"16 into 16, same 7 taps", 2, 16, 16, 7, 1, 3, DataType::BF16, "swish", all},
        {"16 into 16, same 7 taps", 2, 16, 16, 7, 1, 3, DataType::FP32, "gelu", all},
        {"16 into 16, same 7 taps", 2, 16, 16, 7, 1, 3, DataType::FP32, "softplus", all},
        {"16 into 16, causal 9 taps at dilation 2", 3, 16, 16, 9, 2, 16, DataType::BF16, "gelu", all},
        // dW alone, a first layer's, which holds no filter: the kernels that read the kept sums, of one kernel and of
        // several.
        {"3 into 5, causal 3 taps, dW and dBias alone", 4, 3, 5, 3, 1, 2, DataType::BF16, "gelu", {"w", "b"}},
        {"3 into 5, causal 3 taps, dW and dBias alone", 4, 3, 5, 3, 1, 2, DataType::FP32, "swish", {"w", "b"}},
        {"16 into 16, same 7 taps, dW and dBias alone", 2, 16, 16, 7, 1, 3, DataType::BF16, "swish", {"w", "b"}},
        {"16 into 16, same 7 taps, dW and dBias alone", 2, 16, 16, 7, 1, 3, DataType::FP32, "gelu", {"w", "b"}},
        // dX alone, which holds no x: the GEMMs' backward on the pre-activation the forward's engine kept.
        {"3 into 5, causal 3 taps, dX alone", 4, 3, 5, 3, 1, 2, DataType::FP32, "swish", {"x"}},
        {"16 into 16, same 7 taps, dX alone", 2, 16, 16, 7, 1, 3, DataType::BF16, "swish", {"x"}},
    };
    const std::vector<Activation> every = activations();
    for (const Case& c : cases) {
        const uint64_t groups = c.groups, cg = c.cg, m = c.m, c_in = groups * cg, c_out = groups * m;
        const DataType dtype = c.dtype;
        const auto found = std::find_if(every.begin(), every.end(), [&](const Activation& a) { return a.name == c.activation; });
        ASSERT_NE(found, every.end());
        const Activation& activation = *found;
        const bool has_dx = std::find(c.wrt.begin(), c.wrt.end(), "x") != c.wrt.end();
        const bool has_dw = std::find(c.wrt.begin(), c.wrt.end(), "w") != c.wrt.end();
        SCOPED_TRACE(c.name + " " + (dtype == DataType::FP32 ? "fp32 " : "bf16 ") + c.activation);
        std::vector<float> x = quarterValues(capacity * c_in, rng);
        std::vector<float> dy = randomValues(capacity * c_out, rng);
        for (uint64_t i = active * c_in; i < x.size(); ++i) x[i] = std::numeric_limits<float>::quiet_NaN();
        for (uint64_t i = active * c_out; i < dy.size(); ++i) dy[i] = std::numeric_limits<float>::quiet_NaN();
        // The layer's filter [C_in, R * m], and the ungrouped filter [C_in, R * C_out] it stands for.
        const std::vector<float> w = quarterValues(c_in * c.r * m, rng);
        std::vector<float> planes(c_in * c.r * c_out, 0.0F);
        for (uint64_t ci = 0; ci < c_in; ++ci) {
            for (uint64_t k = 0; k < c.r; ++k) {
                for (uint64_t co = 0; co < m; ++co) planes[ci * (c.r * c_out) + k * c_out + (ci / cg) * m + co] = w[ci * (c.r * m) + k * m + co];
            }
        }
        const std::vector<float> bias = storedAll(dtype, randomValues(c_out, rng));

        const RaggedTensorDescriptor descriptor(dtype, {c_in}, batch, capacity, DataType::UINT32);
        const RaggedExpression output = RaggedExpression::input("x", "offsets", descriptor)
                                            .mixConv1d(Expression::input("w"), Expression::input("b"), c_out, c.r, static_cast<uint32_t>(c.dilation),
                                                       static_cast<uint32_t>(c.pre),
                                                       activation.expression(Expression::input(kDirectConv1dEpilogueInput)), std::nullopt,
                                                       std::nullopt, groups);
        FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", output.getValues()}}).physicalOutputs(), 0);
        FusedEquation backward = forward.compileBackward(c.wrt, "dy");
        ASSERT_TRUE(backward.requiresForwardExecutionForBackward());

        Tensor offsets = offsetsToGpu(host_offsets, stream);
        RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch, capacity, DataType::UINT32));
        partition.setHostOffsets(host_offsets);
        std::unordered_map<std::string, Tensor> forward_inputs = {{"x", toGpu(dtype, {capacity, c_in}, x, stream)},
                                                                  {"offsets", offsets},
                                                                  {"w", toGpu(dtype, {c_in, c.r * m}, w, stream)},
                                                                  {"b", toGpu(dtype, {c_out}, bias, stream)}};
        std::unordered_map<std::string, Tensor> inputs = forward_inputs;
        inputs.emplace("dy", toGpu(dtype, {capacity, c_out}, dy, stream));

        // A forward alone keeps nothing.
        StampedExecutionPlan inference = forward.stamp(forward_inputs, stream);
        EXPECT_TRUE(inference.retainedForwardPreactivationValues().empty());
        EXPECT_EQ(stageDetail(inference, "DirectConv1d"), expected_engine);
        inference.run();
        stream.synchronize();
        const std::vector<float> inference_y = fromGpu(inference.output("y"), stream);

        auto [forward_plan, plan] = backward.stampForwardBackwardPair(inputs, stream);
        const std::vector<std::string> forward_kinds = forward_plan.stageKindNames();
        EXPECT_EQ(forward_kinds, inference.stageKindNames());
        EXPECT_EQ(countNamed(forward_kinds, "DirectConv1d"), 1U);
        ASSERT_EQ(forward_plan.retainedForwardPreactivationValues().size(), 1U);
        const Tensor kept = forward_plan.retainedForwardPreactivationValues().begin()->second;
        EXPECT_EQ(kept.getDataType(), dtype);
        EXPECT_EQ(kept.getDimensions(), (std::vector<uint64_t>{capacity, c_out}));
        const std::vector<std::string> kinds = plan.stageKindNames();
        EXPECT_EQ(countNamed(kinds, "DirectConv1dBackward"), 1U);
        EXPECT_EQ(countNamed(kinds, "Matmul"), 0U);
        EXPECT_EQ(countNamed(kinds, "FusedKernel"), 0U);
        // The forward's engine whatever the backward asks for; the backward's where it holds x (dW is asked for).
        EXPECT_EQ(stageDetail(forward_plan, "DirectConv1d"), expected_engine);
        EXPECT_EQ(stageDetail(plan, "DirectConv1dBackward"), has_dw ? expected_engine : kRaggedMixOnGemms);
        // On the kernels the forward's kernel is compiled by now, at the link and not at its first run.
        const uintptr_t inference_kernel = stageExecutable(inference, "DirectConv1d");
        const uintptr_t training_kernel = stageExecutable(forward_plan, "DirectConv1d");
        forward_plan.run();
        plan.run();
        stream.synchronize();

        // Storing the pre-activation changes nothing of the output.
        const std::vector<float> training_y = fromGpu(forward_plan.output("y"), stream);
        ASSERT_EQ(training_y.size(), inference_y.size());
        EXPECT_EQ(std::memcmp(training_y.data(), inference_y.data(), active * c_out * sizeof(float)), 0);
        const DataType tolerance = dtype;
        const std::vector<float> expected_y = mixReference(x, planes, bias, host_offsets, c_in, c_out, c.r, c.dilation, c.pre, activation.reference);
        expectNear(training_y, storedAll(dtype, expected_y), tolerance, 4.0F, "y");
        // What is kept: the taps' sums, before the bias and the epilogue. Stored where the backward reads it: not where
        // the kernels' backward holds x and the filter and sums Z again in its one kernel.
        const bool stored = forwardStoresThePreactivation(forward_plan, plan);
        const bool on_kernels = std::string(expected_engine) == kRaggedMixOnDirectKernels;
        EXPECT_EQ(stored, !(on_kernels && has_dx && has_dw && c.one_kernel_at_z));
        // Which kernel: the inference kernel itself (one module, while the inference plan lives) where the sums are not
        // stored, and another, which stores them, where they are. The kernel that keeps the sums is slower than the
        // inference kernel even at a launch without a tensor for them (RaggedMixConv1dDirect.h), so it is not run there.
        if (on_kernels) {
            EXPECT_NE(inference_kernel, 0U);
            EXPECT_NE(training_kernel, 0U);
            EXPECT_EQ(training_kernel == inference_kernel, !stored);
            EXPECT_EQ(stageExecutable(forward_plan, "DirectConv1d"), training_kernel);
        } else {
            EXPECT_EQ(training_kernel, 0U);
        }
        if (stored) {
            const std::vector<float> sums =
                mixReference(x, planes, {}, host_offsets, c_in, c_out, c.r, c.dilation, c.pre, [](double z) { return z; });
            expectNear(fromGpu(kept, stream), storedAll(dtype, sums), tolerance, 1.0F, "the kept pre-activation");
        }

        const Gradients expected = mixBackwardReference(x, planes, bias, dy, host_offsets, c_in, c_out, c.r, c.dilation, c.pre, dtype,
                                                        activation.reference, nullptr, activation.derivative);
        if (has_dx) expectNear(fromGpu(plan.output("x_grad"), stream), expected.dx, tolerance, 8.0F, "dX");
        if (has_dw) {
            std::vector<float> expected_dw(c_in * c.r * m);
            for (uint64_t ci = 0; ci < c_in; ++ci) {
                for (uint64_t k = 0; k < c.r; ++k) {
                    for (uint64_t co = 0; co < m; ++co) {
                        expected_dw[ci * (c.r * m) + k * m + co] = expected.dw[ci * (c.r * c_out) + k * c_out + (ci / cg) * m + co];
                    }
                }
            }
            const float scale = static_cast<float>(active) * 0.25F;
            EXPECT_EQ(plan.output("w_grad").getDimensions(), (std::vector<uint64_t>{c_in, c.r * m}));
            expectNear(fromGpu(plan.output("w_grad"), stream), expected_dw, tolerance, scale, "dW");
            expectNear(fromGpu(plan.output("b_grad"), stream), expected.db, tolerance, scale, "dBias");
        }
    }
}

}  // namespace

TEST(DirectConv1dExpression, GroupedMixingThroughAKeptPreActivationMatchesTheReferenceOnEachEngine) {
    REQUIRE_CUDA_DEVICE();
    for (const RaggedMixKernels engine : {RaggedMixKernels::RULE, RaggedMixKernels::GEMM}) {
        const ScopedRaggedMixKernelsForTests scoped_engine(engine);
        const char* const expected_engine = engine == RaggedMixKernels::RULE ? kRaggedMixOnDirectKernels : kRaggedMixOnGemms;
        SCOPED_TRACE(expected_engine);
        groupedMixingThroughAKeptPreActivationMatchesTheReference(expected_engine);
    }
}

// The kernels' forward itself, apart from a plan: built to keep its pre-activation it compiles nothing, then the
// kernels of the runs it is told of or makes, one of each at most. The run that stores y alone is the inference
// kernel (one module with a forward built to keep nothing), and both runs give the same y.
TEST(DirectConv1dExpression, AMixingForwardOnTheKernelsCompilesTheKernelsOfTheRunsItMakes) {
    REQUIRE_CUDA_DEVICE();
    const ScopedRaggedMixKernelsForTests rule(RaggedMixKernels::RULE);
    Stream stream(0);
    std::mt19937 rng(23150);
    const uint64_t capacity = 40, groups = 4, cg = 3, m = 5, r = 3, c_in = groups * cg, c_out = groups * m;
    const std::vector<uint64_t> host_offsets{0, 5, 5, 7, 30};
    const uint64_t active = host_offsets.back(), rows = host_offsets.size() - 1;
    constexpr float kUnwritten = 96.0F;
    for (const DataType dtype : {DataType::BF16, DataType::FP32}) {
        SCOPED_TRACE(dtype == DataType::FP32 ? "fp32" : "bf16");
        RaggedMixConv1dSpec spec;
        spec.dtype = spec.output_dtype = dtype;
        spec.capacity = capacity;
        spec.input_channels = c_in;
        spec.output_channels = c_out;
        spec.groups = static_cast<uint32_t>(groups);
        spec.kernel_width = static_cast<uint32_t>(r);
        spec.pre_padding = 1;
        spec.epilogue = DirectConv1d::Epilogue::biasRelu(dtype);
        ASSERT_TRUE(raggedMixConv1dForwardOnDirectKernels(spec, true));

        const RaggedMixConv1dDirectForward inference(spec, false, 0);
        EXPECT_TRUE(inference.prepared(false));
        EXPECT_NE(inference.kernelFunction(false), 0U);
        const RaggedMixConv1dDirectForward keeping(spec, true, 0);
        EXPECT_FALSE(keeping.prepared(false));
        EXPECT_FALSE(keeping.prepared(true));
        EXPECT_EQ(keeping.kernelFunction(false), 0U);
        EXPECT_EQ(keeping.kernelFunction(true), 0U);
        EXPECT_EQ(keeping.scratchBytes(), inference.scratchBytes());
        ASSERT_EQ(keeping.scratchBytes(), 0U);

        // Told that nothing reads the sums: the inference kernel, and not the other.
        keeping.prepare(false);
        EXPECT_TRUE(keeping.prepared(false));
        EXPECT_FALSE(keeping.prepared(true));
        EXPECT_EQ(keeping.kernelFunction(false), inference.kernelFunction(false));
        EXPECT_EQ(keeping.kernelSource(false), inference.kernelSource(false));
        EXPECT_EQ(keeping.kernelSource(false).find("kept_sums"), std::string::npos);

        const Tensor x = toGpu(dtype, {capacity, c_in}, quarterValues(capacity * c_in, rng), stream);
        const Tensor filter = toGpu(dtype, {c_in, r * m}, quarterValues(c_in * r * m, rng), stream);
        const Tensor bias = toGpu(dtype, {c_out}, storedAll(dtype, randomValues(c_out, rng)), stream);
        const Tensor offsets = offsetsToGpu(host_offsets, stream);
        const std::vector<float> unwritten(capacity * c_out, kUnwritten);
        Tensor y_alone = toGpu(dtype, {capacity, c_out}, unwritten, stream);
        Tensor y_keeping = toGpu(dtype, {capacity, c_out}, unwritten, stream);
        Tensor kept = toGpu(dtype, {capacity, c_out}, unwritten, stream);

        // A run without a tensor for the sums stores y alone, and compiles nothing more.
        keeping.run(x, offsets, filter, {bias}, y_alone, nullptr, nullptr, active, rows, stream);
        stream.synchronize();
        EXPECT_FALSE(keeping.prepared(true));
        EXPECT_EQ(fromGpu(kept, stream), unwritten);

        // The first run with one compiles the kernel that stores them: another kernel, of the same y.
        keeping.run(x, offsets, filter, {bias}, y_keeping, &kept, nullptr, active, rows, stream);
        stream.synchronize();
        EXPECT_TRUE(keeping.prepared(true));
        EXPECT_NE(keeping.kernelFunction(true), 0U);
        EXPECT_NE(keeping.kernelFunction(true), keeping.kernelFunction(false));
        EXPECT_NE(keeping.kernelSource(true).find("kept_sums"), std::string::npos);
        const std::vector<float> alone = fromGpu(y_alone, stream), with_sums = fromGpu(y_keeping, stream), sums = fromGpu(kept, stream);
        ASSERT_EQ(alone.size(), with_sums.size());
        EXPECT_EQ(std::memcmp(alone.data(), with_sums.data(), alone.size() * sizeof(float)), 0);
        // Of y and of the sums the active values are written and no others; y is the sums' ReLU after the bias, so
        // where y is positive the sums are y less the bias, to the dtype's rounding.
        const std::vector<float> host_bias = fromGpu(bias, stream);
        for (uint64_t i = 0; i < capacity * c_out; ++i) {
            if (i >= active * c_out) {
                EXPECT_EQ(alone[i], kUnwritten) << "y " << i;
                EXPECT_EQ(sums[i], kUnwritten) << "sums " << i;
            } else if (alone[i] > 0.0F) {
                EXPECT_NEAR(sums[i], alone[i] - host_bias[i % c_out], dtype == DataType::FP32 ? 1.0e-4F : 0.15F) << "sums " << i;
            }
        }
        // An inference forward takes no tensor for them.
        EXPECT_THROW(inference.run(x, offsets, filter, {bias}, y_alone, &kept, nullptr, active, rows, stream), std::invalid_argument);
        EXPECT_THROW(inference.prepare(true), std::invalid_argument);
    }
}

// As the layers stamp, with plan temporaries in the stream's arena: the kept pre-activation is not one (the next plan
// on the stream would overwrite it before the backward reads it), and neither are the planes or their gradient, which
// are chunks in their stages' scratch. Also dBias alone, and a second step.
TEST(DirectConv1dExpression, MixingAKeptPreActivationOutlivesThePlanTemporaries) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(18612);
    const uint64_t batch = 3, capacity = 64, c_in = 48, c_out = 40, r = 3;
    const std::vector<uint64_t> host_offsets{0, 17, 18, 51};
    const uint64_t active = host_offsets.back();
    const DataType dtype = DataType::FP32;
    const std::vector<float> x = quarterValues(capacity * c_in, rng);
    const std::vector<float> planes = quarterValues(c_in * r * c_out, rng);
    const std::vector<float> bias = randomValues(c_out, rng);
    const std::vector<float> dy = randomValues(capacity * c_out, rng);

    const RaggedTensorDescriptor descriptor(dtype, {c_in}, batch, capacity, DataType::UINT32);
    const RaggedExpression output = RaggedExpression::input("x", "offsets", descriptor)
                                        .mixConv1d(Expression::input("w"), Expression::input("b"), c_out, r, 1, 1,
                                                   Expression::input(kDirectConv1dEpilogueInput).gelu());
    Tensor offsets = offsetsToGpu(host_offsets, stream);
    RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch, capacity, DataType::UINT32));
    partition.setHostOffsets(host_offsets);
    FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", output.getValues()}}).physicalOutputs(), 0);
    const std::unordered_map<std::string, Tensor> inputs = {{"x", toGpu(dtype, {capacity, c_in}, x, stream)},
                                                            {"offsets", offsets},
                                                            {"w", toGpu(dtype, {c_in, r * c_out}, planes, stream)},
                                                            {"b", toGpu(dtype, {c_out}, bias, stream)},
                                                            {"dy", toGpu(dtype, {capacity, c_out}, dy, stream)}};
    const Activation gelu = activations().at(2);
    ASSERT_EQ(gelu.name, "gelu");
    const Gradients expected =
        mixBackwardReference(x, planes, bias, dy, host_offsets, c_in, c_out, r, 1, 1, dtype, gelu.reference, nullptr, gelu.derivative);
    const float scale = static_cast<float>(active) * 0.25F;

    FusedEquation backward = forward.compileBackward({"x", "w", "b"}, "dy");
    std::vector<float> first_dx, first_dw, first_db;
    for (const bool temporaries : {false, true}) {
        SCOPED_TRACE(temporaries ? "with plan temporaries in the stream's arena" : "without plan temporaries");
        std::optional<ScopedPlanTemporaries> scope;
        if (temporaries) scope.emplace();
        auto [forward_plan, plan] = backward.stampForwardBackwardPair(inputs, stream);
        // The planes forward and their gradient backward are chunks in their stages' scratch: no plan temporary their
        // size, and not the pre-activation either.
        if (temporaries) EXPECT_LT(scope->packedBytes(), capacity * r * c_out * sizeof(float));
        scope.reset();
        ASSERT_EQ(forward_plan.retainedForwardPreactivationValues().size(), 1U);
        // Two steps: the second reads the pre-activation the second forward stored.
        for (int step = 0; step < 2; ++step) {
            forward_plan.run();
            plan.run();
            stream.synchronize();
            const std::vector<float> dx = fromGpu(plan.output("x_grad"), stream);
            const std::vector<float> dw = fromGpu(plan.output("w_grad"), stream);
            const std::vector<float> db = fromGpu(plan.output("b_grad"), stream);
            expectNear(dx, expected.dx, dtype, 8.0F, "dX");
            expectNear(dw, expected.dw, dtype, scale, "dW");
            expectNear(db, expected.db, dtype, scale, "dBias");
            // The same sums in the same order at every step, either way.
            if (first_dw.empty()) {
                first_dx = dx;
                first_dw = dw;
                first_db = db;
            } else {
                EXPECT_EQ(std::memcmp(first_dx.data(), dx.data(), expected.dx.size() * sizeof(float)), 0);
                EXPECT_EQ(std::memcmp(first_dw.data(), dw.data(), dw.size() * sizeof(float)), 0);
                EXPECT_EQ(std::memcmp(first_db.data(), db.data(), db.size() * sizeof(float)), 0);
            }
        }
    }

    // dBias alone: the unfold at the pre-activation, without a GEMM.
    FusedEquation bias_backward = forward.compileBackward({"b"}, "dy");
    auto [bias_forward_plan, bias_plan] = bias_backward.stampForwardBackwardPair(inputs, stream);
    EXPECT_EQ(countNamed(bias_plan.stageKindNames(), "Matmul"), 0U);
    EXPECT_EQ(countNamed(bias_plan.stageKindNames(), "DirectConv1dBackward"), 1U);
    EXPECT_EQ(bias_forward_plan.retainedForwardPreactivationValues().size(), 1U);
    bias_forward_plan.run();
    bias_plan.run();
    stream.synchronize();
    const std::vector<float> db = fromGpu(bias_plan.output("b_grad"), stream);
    expectNear(db, expected.db, dtype, scale, "dBias alone");
    EXPECT_EQ(std::memcmp(first_db.data(), db.data(), db.size() * sizeof(float)), 0);

    // An empty batch: no pre-activation is stored or read, and the parameter gradients are zero.
    const std::vector<uint64_t> no_values(batch + 1, 0);
    Tensor empty_offsets = offsetsToGpu(no_values, stream);
    RowPartitionRuntime empty_partition(empty_offsets, RowPartitionDescriptor(batch, capacity, DataType::UINT32));
    empty_partition.setHostOffsets(no_values);
    std::unordered_map<std::string, Tensor> empty_inputs = inputs;
    empty_inputs["offsets"] = empty_offsets;
    Tensor empty_dw = toGpu(dtype, {c_in, r * c_out}, std::vector<float>(c_in * r * c_out, 7.0F), stream);
    Tensor empty_db = toGpu(dtype, {c_out}, std::vector<float>(c_out, 7.0F), stream);
    auto [empty_forward_plan, empty_plan] =
        backward.stampForwardBackwardPair(empty_inputs, stream, {}, {{"w_grad", empty_dw}, {"b_grad", empty_db}});
    empty_forward_plan.run();
    empty_plan.run();
    stream.synchronize();
    for (float v : fromGpu(empty_plan.output("w_grad"), stream)) ASSERT_EQ(v, 0.0F);
    for (float v : fromGpu(empty_plan.output("b_grad"), stream)) ASSERT_EQ(v, 0.0F);
}

// As the layers stamp, with plan temporaries in the stream's arena: the planes and their gradient are chunks in their
// stages' scratch. Also dBias alone, which runs the unfold without a GEMM.
TEST(DirectConv1dExpression, MixingGradientsRunWithThePlaneGradientInItsStagesScratch) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(18542);
    const uint64_t batch = 3, capacity = 64, c_in = 48, c_out = 40, r = 3;
    const std::vector<uint64_t> host_offsets{0, 17, 18, 51};
    const uint64_t active = host_offsets.back();
    const DataType dtype = DataType::FP32;
    const std::vector<float> x = quarterValues(capacity * c_in, rng);
    const std::vector<float> planes = quarterValues(c_in * r * c_out, rng);
    const std::vector<float> bias = randomValues(c_out, rng);
    const std::vector<float> dy = randomValues(capacity * c_out, rng);

    const RaggedTensorDescriptor descriptor(dtype, {c_in}, batch, capacity, DataType::UINT32);
    const RaggedExpression output = RaggedExpression::input("x", "offsets", descriptor)
                                        .mixConv1d(Expression::input("w"), Expression::input("b"), c_out, r, 1, 1,
                                                   Expression::input(kDirectConv1dEpilogueInput).max(Expression(0.0)));
    Tensor offsets = offsetsToGpu(host_offsets, stream);
    RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch, capacity, DataType::UINT32));
    partition.setHostOffsets(host_offsets);
    FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", output.getValues()}}).physicalOutputs(), 0);
    const std::unordered_map<std::string, Tensor> inputs = {{"x", toGpu(dtype, {capacity, c_in}, x, stream)},
                                                            {"offsets", offsets},
                                                            {"w", toGpu(dtype, {c_in, r * c_out}, planes, stream)},
                                                            {"b", toGpu(dtype, {c_out}, bias, stream)},
                                                            {"dy", toGpu(dtype, {capacity, c_out}, dy, stream)}};
    const Gradients expected =
        mixBackwardReference(x, planes, bias, dy, host_offsets, c_in, c_out, r, 1, 1, dtype, [](double z) { return std::max(z, 0.0); },
                             [](double y) { return y > 0.0 ? 1.0 : 0.0; });
    const float scale = static_cast<float>(active) * 0.25F;

    FusedEquation backward = forward.compileBackward({"x", "w", "b"}, "dy");
    std::vector<float> first_dx, first_dw, first_db;
    for (const bool temporaries : {false, true}) {
        SCOPED_TRACE(temporaries ? "with plan temporaries in the stream's arena" : "without plan temporaries");
        std::optional<ScopedPlanTemporaries> scope;
        if (temporaries) scope.emplace();
        auto [forward_plan, plan] = backward.stampForwardBackwardPair(inputs, stream);
        // The planes forward and their gradient backward are chunks in their stages' scratch: no plan temporary their
        // size.
        if (temporaries) EXPECT_LT(scope->packedBytes(), capacity * r * c_out * sizeof(float));
        scope.reset();
        forward_plan.run();
        plan.run();
        stream.synchronize();
        const std::vector<float> dx = fromGpu(plan.output("x_grad"), stream);
        const std::vector<float> dw = fromGpu(plan.output("w_grad"), stream);
        const std::vector<float> db = fromGpu(plan.output("b_grad"), stream);
        expectNear(dx, expected.dx, dtype, 8.0F, "dX");
        expectNear(dw, expected.dw, dtype, scale, "dW");
        expectNear(db, expected.db, dtype, scale, "dBias");
        // The same sums in the same order either way.
        if (first_dw.empty()) {
            first_dx = dx;
            first_dw = dw;
            first_db = db;
        } else {
            EXPECT_EQ(std::memcmp(first_dx.data(), dx.data(), expected.dx.size() * sizeof(float)), 0);
            EXPECT_EQ(std::memcmp(first_dw.data(), dw.data(), dw.size() * sizeof(float)), 0);
            EXPECT_EQ(std::memcmp(first_db.data(), db.data(), db.size() * sizeof(float)), 0);
        }
    }

    FusedEquation bias_backward = forward.compileBackward({"b"}, "dy");
    auto [bias_forward_plan, bias_plan] = bias_backward.stampForwardBackwardPair(inputs, stream);
    EXPECT_EQ(countNamed(bias_plan.stageKindNames(), "Matmul"), 0U);
    EXPECT_EQ(countNamed(bias_plan.stageKindNames(), "DirectConv1dBackward"), 1U);
    bias_forward_plan.run();
    bias_plan.run();
    stream.synchronize();
    const std::vector<float> db = fromGpu(bias_plan.output("b_grad"), stream);
    expectNear(db, expected.db, dtype, scale, "dBias alone");
    EXPECT_EQ(std::memcmp(first_db.data(), db.data(), db.size() * sizeof(float)), 0);
}

// max(z, 0) from the result takes 0 at z == 0, where the result does not tell z == 0 from z < 0 (elsewhere in Thor a
// tie of max splits its gradient evenly). And an empty batch writes zero parameter gradients.
TEST(DirectConv1dExpression, MixingReluGradientIsZeroAtATieAndAnEmptyBatchHasZeroParameterGradients) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const uint64_t batch = 2, capacity = 8, c_in = 4, c_out = 6, r = 3;
    const DataType dtype = DataType::FP32;
    const RaggedTensorDescriptor descriptor(dtype, {c_in}, batch, capacity, DataType::UINT32);
    const RaggedExpression output = RaggedExpression::input("x", "offsets", descriptor)
                                        .mixConv1d(Expression::input("w"), Expression::input("b"), c_out, r, 1, r - 1,
                                                   Expression::input(kDirectConv1dEpilogueInput).max(Expression(0.0)));
    FusedEquation backward =
        FusedEquation::compile(Expression::outputs({{"y", output.getValues()}}).physicalOutputs(), 0).compileBackward({"x", "w", "b"}, "dy");
    // On the kernels (the rule's for this filter), whose derivative is the result's of the result they sum again, and
    // on the GEMMs, which read the stored result.
    for (const RaggedMixKernels engine : {RaggedMixKernels::RULE, RaggedMixKernels::GEMM}) {
        for (const bool empty : {false, true}) {
            const ScopedRaggedMixKernelsForTests scoped_engine(engine);
            SCOPED_TRACE(engine == RaggedMixKernels::RULE ? kRaggedMixOnDirectKernels : kRaggedMixOnGemms);
            SCOPED_TRACE(empty ? "empty batch" : "every pre-activation zero");
            const std::vector<uint64_t> host_offsets = empty ? std::vector<uint64_t>{0, 0, 0} : std::vector<uint64_t>{0, 3, 8};
            Tensor offsets = offsetsToGpu(host_offsets, stream);
            RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch, capacity, DataType::UINT32));
            partition.setHostOffsets(host_offsets);
            Tensor dw = toGpu(dtype, {c_in, r * c_out}, std::vector<float>(c_in * r * c_out, 7.0F), stream);
            Tensor db = toGpu(dtype, {c_out}, std::vector<float>(c_out, 7.0F), stream);
            // x zero and the bias zero: z == 0 at every value. The filter and dY are ones.
            auto [forward_plan, plan] =
                backward.stampForwardBackwardPair({{"x", toGpu(dtype, {capacity, c_in}, std::vector<float>(capacity * c_in, 0.0F), stream)},
                                                   {"offsets", offsets},
                                                   {"w", toGpu(dtype, {c_in, r * c_out}, std::vector<float>(c_in * r * c_out, 1.0F), stream)},
                                                   {"b", toGpu(dtype, {c_out}, std::vector<float>(c_out, 0.0F), stream)},
                                                   {"dy", toGpu(dtype, {capacity, c_out}, std::vector<float>(capacity * c_out, 1.0F), stream)}},
                                                  stream,
                                                  {},
                                                  {{"w_grad", dw}, {"b_grad", db}});
            EXPECT_EQ(stageDetail(plan, "DirectConv1dBackward"), engine == RaggedMixKernels::RULE ? kRaggedMixOnDirectKernels : kRaggedMixOnGemms);
            forward_plan.run();
            plan.run();
            stream.synchronize();
            for (float v : fromGpu(plan.output("w_grad"), stream)) ASSERT_EQ(v, 0.0F);
            for (float v : fromGpu(plan.output("b_grad"), stream)) ASSERT_EQ(v, 0.0F);
            const std::vector<float> dx = fromGpu(plan.output("x_grad"), stream);
            for (size_t i = 0; i < host_offsets.back() * c_in; ++i) ASSERT_EQ(dx[i], 0.0F) << "dX element " << i;
        }
    }
}

// Depthwise filters past the 64 taps a strand holds, through the plan: one stage each way on the wide kernels, the
// forward's filter by tap in its stage's scratch, the backward's dZ in its own. Rows longer than the filter (the
// unchecked loads), shorter (every tap checked) and empty.
TEST(DirectConv1dExpression, WideRaggedDepthwiseAndItsGradientsMatchTheReference) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(19140);
    const uint64_t batch = 4, capacity = 420, c = 12;
    const std::vector<uint64_t> host_offsets{0, 180, 180, 187, 400};
    const uint64_t active = host_offsets.back();
    struct Geometry {
        std::string name;
        uint64_t r, dilation, pre;
        uint32_t wide_backward_from = 0;  // 0: the rule's width
    };
    // Past 64 taps both directions are the wide form's. From 32 taps (and from 8 where a test says so) the backward is,
    // while the forward holds its taps.
    const std::vector<Geometry> geometries = {{"causal 70 taps", 70, 1, 69},
                                              {"same 66 taps dilation 2", 66, 2, 65},
                                              {"causal 129 taps", 129, 1, 128},
                                              {"causal 50 taps", 50, 1, 49},
                                              {"same 32 taps", 32, 1, 15},
                                              {"same 16 taps, the wide backward from 8", 16, 1, 7, 8}};
    constexpr float kUntouched = 512.0F;
    struct RestoreRule {
        ~RestoreRule() { setRaggedWideBackwardMinTapsForTests(std::nullopt); }
    } restore_rule;
    for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
        for (const Geometry& g : geometries) {
            setRaggedWideBackwardMinTapsForTests(g.wide_backward_from != 0 ? std::optional<uint32_t>(g.wide_backward_from) : std::nullopt);
            ASSERT_GE(g.r, raggedWideBackwardMinTaps());
            for (const Activation& activation : activations()) {
                if (activation.name != "none" && activation.name != "relu" && activation.name != "gelu") continue;
                SCOPED_TRACE(g.name + " " + TensorDescriptor::getElementTypeName(dtype) + " " + activation.name);
                std::vector<float> x = storedAll(dtype, randomValues(capacity * c, rng));
                std::vector<float> dy = storedAll(dtype, randomValues(capacity * c, rng));
                // Values past the active ones are NaN: nothing may read them.
                for (uint64_t i = active * c; i < x.size(); ++i) x[i] = dy[i] = std::numeric_limits<float>::quiet_NaN();
                const std::vector<float> filter = storedAll(dtype, randomValues(c * g.r, rng));
                const std::vector<float> bias = storedAll(dtype, randomValues(c, rng));

                const RaggedTensorDescriptor descriptor(dtype, {c}, batch, capacity, DataType::UINT32);
                std::optional<Expression> epilogue;
                if (activation.expression) epilogue = activation.expression(Expression::input(kDirectConv1dEpilogueInput));
                const RaggedExpression output = RaggedExpression::input("x", "offsets", descriptor)
                                                    .directConv1d(Expression::input("w"), Expression::input("b"), c, g.r,
                                                                  static_cast<uint32_t>(g.dilation), static_cast<uint32_t>(g.pre), c, epilogue);
                FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", output.getValues()}}).physicalOutputs(), 0);
                FusedEquation backward = forward.compileBackward({"x", "w", "b"}, "dy");

                Tensor offsets = offsetsToGpu(host_offsets, stream);
                RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch, capacity, DataType::UINT32));
                partition.setHostOffsets(host_offsets);
                Tensor x_tensor = toGpu(dtype, {capacity, c}, x, stream);
                Tensor w_tensor = toGpu(dtype, {c, 1, g.r}, filter, stream);
                Tensor b_tensor = toGpu(dtype, {c}, bias, stream);

                Tensor y_tensor = toGpu(dtype, {capacity, c}, std::vector<float>(capacity * c, kUntouched), stream);
                StampedExecutionPlan forward_plan =
                    forward.stamp({{"x", x_tensor}, {"offsets", offsets}, {"w", w_tensor}, {"b", b_tensor}}, stream, {}, {{"y", y_tensor}});
                EXPECT_EQ(forward_plan.stageKindNames(), std::vector<std::string>{"DirectConv1d"});
                forward_plan.run();
                stream.synchronize();
                const std::vector<float> expected = raggedReference(x, filter, bias, host_offsets, c, g.r, g.dilation, g.pre, activation.reference);
                const std::vector<float> got = fromGpu(forward_plan.output("y"), stream);
                ASSERT_EQ(got.size(), capacity * c);
                for (size_t i = 0; i < expected.size(); ++i) ASSERT_NEAR(got[i], expected[i], tolerance(dtype, expected[i])) << "element " << i;
                for (size_t i = expected.size(); i < got.size(); ++i) ASSERT_EQ(got[i], kUntouched) << "inactive element " << i << " was written";

                Tensor dx_tensor = toGpu(dtype, {capacity, c}, std::vector<float>(capacity * c, kUntouched), stream);
                StampedExecutionPlan plan = backward.stamp(
                    {{"x", x_tensor}, {"offsets", offsets}, {"w", w_tensor}, {"b", b_tensor}, {"dy", toGpu(dtype, {capacity, c}, dy, stream)}},
                    stream,
                    {},
                    {{"x_grad", dx_tensor}});
                EXPECT_EQ(plan.stageKindNames(), std::vector<std::string>{"DirectConv1dBackward"});
                plan.run();
                stream.synchronize();
                const Gradients gradients =
                    raggedBackwardReference(x, filter, bias, dy, host_offsets, c, g.r, g.dilation, g.pre, activation.derivative);
                const std::vector<float> dx = fromGpu(plan.output("x_grad"), stream);
                expectNear(dx, gradients.dx, dtype, 1.0F, "dX");
                for (size_t i = gradients.dx.size(); i < dx.size(); ++i) ASSERT_EQ(dx[i], kUntouched) << "inactive dX element " << i << " was written";
                const float scale = static_cast<float>(active) * 0.25F;
                expectNear(fromGpu(plan.output("w_grad"), stream), gradients.dw, dtype, scale, "dW");
                expectNear(fromGpu(plan.output("b_grad"), stream), gradients.db, dtype, scale, "dBias");

                // A second run of the same plan: the scratch is written again and the results are the same bits.
                const std::vector<float> first_dw = fromGpu(plan.output("w_grad"), stream);
                plan.run();
                stream.synchronize();
                EXPECT_EQ(fromGpu(plan.output("w_grad"), stream), first_dw);
                EXPECT_EQ(fromGpu(plan.output("x_grad"), stream), dx);
            }
        }
    }

    // The first layer's backward, dW and dBias without dX: the filter gradient's kernel alone (after dZ for the ReLU).
    {
        const uint64_t r = 70;
        const DataType dtype = DataType::FP32;
        std::vector<float> x = randomValues(capacity * c, rng), dy = randomValues(capacity * c, rng);
        for (uint64_t i = active * c; i < x.size(); ++i) x[i] = dy[i] = std::numeric_limits<float>::quiet_NaN();
        const std::vector<float> filter = randomValues(c * r, rng), bias = randomValues(c, rng);
        const Activation relu = activations()[1];
        const RaggedTensorDescriptor descriptor(dtype, {c}, batch, capacity, DataType::UINT32);
        const RaggedExpression output =
            RaggedExpression::input("x", "offsets", descriptor)
                .directConv1d(Expression::input("w"), Expression::input("b"), c, r, 1, static_cast<uint32_t>(r - 1), c,
                              relu.expression(Expression::input(kDirectConv1dEpilogueInput)));
        FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", output.getValues()}}).physicalOutputs(), 0);
        FusedEquation backward = forward.compileBackward({"w", "b"}, "dy");
        Tensor offsets = offsetsToGpu(host_offsets, stream);
        RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch, capacity, DataType::UINT32));
        partition.setHostOffsets(host_offsets);
        StampedExecutionPlan plan = backward.stamp({{"x", toGpu(dtype, {capacity, c}, x, stream)},
                                                    {"offsets", offsets},
                                                    {"w", toGpu(dtype, {c, 1, r}, filter, stream)},
                                                    {"b", toGpu(dtype, {c}, bias, stream)},
                                                    {"dy", toGpu(dtype, {capacity, c}, dy, stream)}},
                                                   stream);
        EXPECT_EQ(plan.stageKindNames(), std::vector<std::string>{"DirectConv1dBackward"});
        plan.run();
        stream.synchronize();
        const Gradients gradients = raggedBackwardReference(x, filter, bias, dy, host_offsets, c, r, 1, r - 1, relu.derivative);
        const float scale = static_cast<float>(active) * 0.25F;
        expectNear(fromGpu(plan.output("w_grad"), stream), gradients.dw, dtype, scale, "dW");
        expectNear(fromGpu(plan.output("b_grad"), stream), gradients.db, dtype, scale, "dBias");
    }
}

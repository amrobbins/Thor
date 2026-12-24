// A dense convolution's passes as block-scaled FP8 GEMMs (Fp8Convolution.h), and the stage that runs a pass on them or on
// cuDNN (Fp8ConvolutionStage.h): what is covered, and on a device each pass against the convolution's own sums, by
// itself and through Expression::fp8Conv2d and its gradients, at stride 1 with "same" padding and at other strides and
// paddings.
//
// The operands hold multiples of 1/8 of at most 7/8, which E4M3 holds exactly under any block's power of 2: what a pass
// computes is then the convolution of the values given, to the rounding of its sums and of its output's dtype.

#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/Fp8Convolution.h"
#include "Utilities/Expression/Fp8ConvolutionStage.h"
#include "Utilities/Expression/FusedEquation.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace ThorImplementation;

namespace {

using Pass = Fp8ConvolutionPass;

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

bool gpuTakesBlockScales() {
    int devices = 0;
    return cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0 && deviceRunsFp8BlockScales(0);
}
#define REQUIRE_BLOCK_SCALES()                                                                     \
    do {                                                                                           \
        if (!gpuTakesBlockScales()) GTEST_SKIP() << "FP8 block scales need compute capability 10."; \
    } while (false)

constexpr uint64_t kHalf = ~0ULL;  // of a padding: half the filter's side

struct Shape {
    uint64_t images, height, width, in, out, kernel_height, kernel_width;
    // The stride, and the zeros before and after the image along both axes. As they are here y is as large as x.
    uint64_t stride = 1;
    uint64_t before = kHalf;
    uint64_t after = kHalf;
    [[nodiscard]] uint64_t taps() const { return kernel_height * kernel_width; }
    [[nodiscard]] uint64_t beforeOf(uint64_t side) const { return before == kHalf ? side / 2 : before; }
    [[nodiscard]] uint64_t afterOf(uint64_t side) const { return after == kHalf ? side / 2 : after; }
    [[nodiscard]] uint64_t outOf(uint64_t size, uint64_t side) const { return (size + beforeOf(side) + afterOf(side) - side) / stride + 1; }
    [[nodiscard]] uint64_t outHeight() const { return outOf(height, kernel_height); }
    [[nodiscard]] uint64_t outWidth() const { return outOf(width, kernel_width); }
    [[nodiscard]] std::vector<uint64_t> x() const { return {images, height, width, in}; }
    [[nodiscard]] std::vector<uint64_t> y() const { return {images, outHeight(), outWidth(), out}; }
    [[nodiscard]] std::vector<uint64_t> filter() const { return {out, kernel_height, kernel_width, in}; }
    [[nodiscard]] ConvolutionSpatial2d spatial() const {
        ConvolutionSpatial2d spatial;
        spatial.stride_h = spatial.stride_w = static_cast<int32_t>(stride);
        spatial.pre_padding_h = static_cast<int32_t>(beforeOf(kernel_height));
        spatial.post_padding_h = static_cast<int32_t>(afterOf(kernel_height));
        spatial.pre_padding_w = static_cast<int32_t>(beforeOf(kernel_width));
        spatial.post_padding_w = static_cast<int32_t>(afterOf(kernel_width));
        return spatial;
    }
    [[nodiscard]] std::string name() const {
        std::string text;
        for (const uint64_t v : {images, height, width, in, out, kernel_height, kernel_width}) text += (text.empty() ? "" : "x") + std::to_string(v);
        if (stride != 1 || before != kHalf || after != kHalf)
            text += " stride " + std::to_string(stride) + " padding " + std::to_string(beforeOf(kernel_height)) + "," + std::to_string(afterOf(kernel_height)) +
                    " by " + std::to_string(beforeOf(kernel_width)) + "," + std::to_string(afterOf(kernel_width));
        return text;
    }
};

ConvolutionSpatial2d same(const Shape& shape, int32_t stride = 1) {
    ConvolutionSpatial2d spatial;
    spatial.stride_h = spatial.stride_w = stride;
    spatial.pre_padding_h = spatial.post_padding_h = static_cast<int32_t>(shape.kernel_height / 2);
    spatial.pre_padding_w = spatial.post_padding_w = static_cast<int32_t>(shape.kernel_width / 2);
    return spatial;
}

std::vector<float> eighths(uint64_t count, uint32_t seed) {
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> eighth(-7, 7);
    std::vector<float> values(count);
    for (float& value : values) value = static_cast<float>(eighth(gen)) / 8.0f;
    return values;
}

uint64_t elements(const std::vector<uint64_t>& dims) {
    uint64_t n = 1;
    for (const uint64_t dim : dims) n *= dim;
    return n;
}

Tensor toGpu(DataType dtype, const std::vector<uint64_t>& dims, const std::vector<float>& values, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(dtype, dims));
    EXPECT_EQ(cpu.getTotalNumElements(), values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        if (dtype == DataType::FP16)
            cpu.getMemPtr<__half>()[i] = __float2half(values[i]);
        else if (dtype == DataType::BF16)
            cpu.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16(values[i]);
        else
            cpu.getMemPtr<float>()[i] = values[i];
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
        if (gpu.getDataType() == DataType::FP16)
            values[i] = __half2float(cpu.getMemPtr<__half>()[i]);
        else if (gpu.getDataType() == DataType::BF16)
            values[i] = __bfloat162float(cpu.getMemPtr<__nv_bfloat16>()[i]);
        else
            values[i] = cpu.getMemPtr<float>()[i];
    }
    return values;
}

// The convolution's sums: y of x and the filter, and dX and dW of dY.
struct Sums {
    std::vector<double> y, dx, dw;
};
Sums sumsOf(const Shape& s, const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>& dy) {
    Sums sums{std::vector<double>(elements(s.y())), std::vector<double>(elements(s.x())), std::vector<double>(elements(s.filter()))};
    for (uint64_t n = 0; n < s.images; ++n)
        for (uint64_t h = 0; h < s.outHeight(); ++h)
            for (uint64_t v = 0; v < s.outWidth(); ++v)
                for (uint64_t kh = 0; kh < s.kernel_height; ++kh)
                    for (uint64_t kw = 0; kw < s.kernel_width; ++kw) {
                        const int64_t fh = static_cast<int64_t>(h * s.stride + kh) - static_cast<int64_t>(s.beforeOf(s.kernel_height));
                        const int64_t fv = static_cast<int64_t>(v * s.stride + kw) - static_cast<int64_t>(s.beforeOf(s.kernel_width));
                        if (fh < 0 || fh >= static_cast<int64_t>(s.height) || fv < 0 || fv >= static_cast<int64_t>(s.width)) continue;
                        const uint64_t to = ((n * s.outHeight() + h) * s.outWidth() + v) * s.out;
                        const uint64_t from = ((n * s.height + static_cast<uint64_t>(fh)) * s.width + static_cast<uint64_t>(fv)) * s.in;
                        for (uint64_t o = 0; o < s.out; ++o)
                            for (uint64_t i = 0; i < s.in; ++i) {
                                const uint64_t tap = ((o * s.kernel_height + kh) * s.kernel_width + kw) * s.in + i;
                                sums.y[to + o] += static_cast<double>(x[from + i]) * w[tap];
                                sums.dx[from + i] += static_cast<double>(dy[to + o]) * w[tap];
                                sums.dw[tap] += static_cast<double>(dy[to + o]) * x[from + i];
                            }
                    }
    return sums;
}

// Of the largest value: what the sums' and the output's rounding leave.
double toleranceOf(DataType output) { return output == DataType::FP32 ? 1e-4 : 8e-3; }

void expectNear(const std::vector<float>& got, const std::vector<double>& want, double tolerance, const std::string& what) {
    ASSERT_EQ(got.size(), want.size()) << what;
    double largest = 0.0, worst = 0.0;
    size_t at = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        largest = std::max(largest, std::abs(want[i]));
        const double error = std::isfinite(got[i]) ? std::abs(got[i] - want[i]) : INFINITY;
        if (error > worst) {
            worst = error;
            at = i;
        }
    }
    ASSERT_GT(largest, 0.0) << what;
    EXPECT_LE(worst / largest, tolerance) << what << " at " << at << ": " << got[at] << " for " << want[at] << ", the largest " << largest;
}

std::optional<Fp8ConvolutionSpec> specOf(Pass pass, const Shape& s, const ConvolutionSpatial2d& spatial, uint64_t groups, DataType dtype,
                                         std::string* refusal = nullptr) {
    const std::vector<uint64_t> first = pass == Pass::INPUT_GRADIENT ? s.filter() : s.x();
    const std::vector<uint64_t> second = pass == Pass::FORWARD ? s.filter() : s.y();
    const std::vector<uint64_t> output = pass == Pass::FORWARD ? s.y() : pass == Pass::INPUT_GRADIENT ? s.x() : s.filter();
    return fp8ConvolutionSpec(pass, spatial, groups, first, dtype, second, dtype, output, dtype, refusal);
}

constexpr Pass kPasses[] = {Pass::FORWARD, Pass::INPUT_GRADIENT, Pass::FILTER_GRADIENT};

// y = fp8Conv2d(x, w) and its gradients of dy on one stream: the stages' kinds and the values.
struct ThroughExpression {
    std::vector<std::string> forward_kinds, backward_kinds;
    std::vector<float> y, dx, dw;
    DataType dx_dtype = DataType::FP32, dw_dtype = DataType::FP32;
};
ThroughExpression runExpression(const ConvolutionSpatial2d& spatial, Expression::Fp8MatmulRecipe recipe, DataType dtype,
                                const Tensor& x, const Tensor& w, const Tensor& dy, Stream& stream) {
    const Expression y = Expression::fp8Conv2d(
        Expression::input("x", dtype, dtype), Expression::input("w", dtype, dtype), spatial, DataType::FP32, dtype, 1, recipe);
    const FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
    const FusedEquation backward = forward.compileBackward({"x", "w"}, "dy");
    const std::unordered_map<std::string, Tensor> inputs = {{"x", x}, {"w", w}, {"dy", dy}};
    std::pair<StampedExecutionPlan, StampedExecutionPlan> plans = backward.stampForwardBackwardPair(inputs, stream);
    ThroughExpression result;
    result.forward_kinds = plans.first.stageKindNames();
    result.backward_kinds = plans.second.stageKindNames();
    for (int run = 0; run < 2; ++run) {  // a second run finds the scratch as the first left it
        plans.first.run();
        plans.second.run();
    }
    stream.synchronize();
    result.y = fromGpu(plans.first.output("y"), stream);
    const Tensor dx = plans.second.output("x_grad"), dw = plans.second.output("w_grad");
    result.dx_dtype = dx.getDataType();
    result.dw_dtype = dw.getDataType();
    result.dx = fromGpu(dx, stream);
    result.dw = fromGpu(dw, stream);
    return result;
}

uint64_t countOf(const std::vector<std::string>& kinds, const std::string& kind) {
    return static_cast<uint64_t>(std::count(kinds.begin(), kinds.end(), kind));
}

}  // namespace

TEST(Fp8Convolution, WhatThePassesCover) {
    const Shape s{4, 14, 14, 256, 512, 3, 3};
    for (const Pass pass : kPasses) {
        SCOPED_TRACE(fp8ConvolutionPassName(pass));
        const std::optional<Fp8ConvolutionSpec> spec = specOf(pass, s, same(s), 1, DataType::BF16);
        ASSERT_TRUE(spec.has_value());
        EXPECT_EQ(spec->images, 4u);
        EXPECT_EQ(spec->height, 14u);
        EXPECT_EQ(spec->channels_in, 256u);
        EXPECT_EQ(spec->channels_out, 512u);
        EXPECT_EQ(spec->taps(), 9u);

        const auto refused = [&](const Shape& shape, const ConvolutionSpatial2d& spatial, uint64_t groups = 1, DataType dtype = DataType::BF16) {
            std::string why;
            const bool refuses = !specOf(pass, shape, spatial, groups, dtype, &why).has_value();
            return refuses && !why.empty();
        };
        EXPECT_FALSE(refused({4, 14, 14, 32, 32, 1, 1}, same({4, 14, 14, 32, 32, 1, 1})));
        EXPECT_FALSE(refused({1, 7, 7, 32, 64, 5, 5}, same({1, 7, 7, 32, 64, 5, 5}), 1, DataType::FP32));
        EXPECT_FALSE(refused(s, same(s), 1, DataType::FP16));
        EXPECT_TRUE(refused(s, same(s), 2));
        EXPECT_TRUE(refused(s, same(s, 2)));  // y as large as x is not that convolution's
        ConvolutionSpatial2d spatial = same(s);
        spatial.dilation_h = 2;
        EXPECT_TRUE(refused(s, spatial));
        spatial = same(s);
        spatial.post_padding_w = 0;
        EXPECT_TRUE(refused(s, spatial));
        EXPECT_TRUE(refused({4, 14, 14, 40, 64, 3, 3}, same(s)));  // channels not in 16s
        EXPECT_TRUE(refused({4, 14, 14, 64, 40, 3, 3}, same(s)));
        EXPECT_TRUE(refused({4, 14, 14, 24, 144, 1, 1}, same({4, 14, 14, 24, 144, 1, 1})));
        EXPECT_FALSE(refused({4, 14, 14, 48, 64, 3, 3}, same(s)));  // in 16s, as FullyConnected's features
        EXPECT_FALSE(refused({4, 14, 14, 64, 80, 3, 3}, same(s)));
        EXPECT_FALSE(refused({4, 14, 14, 16, 16, 3, 3}, same(s)));
        EXPECT_FALSE(refused({4, 14, 14, 144, 32, 1, 1}, same({4, 14, 14, 144, 32, 1, 1})));
        EXPECT_TRUE(refused({4, 14, 14, 64, 64, 7, 7}, same({4, 14, 14, 64, 64, 7, 7})));  // 49 taps
        EXPECT_TRUE(refused({4, 14, 14, 64, 64, 2, 3}, same({4, 14, 14, 64, 64, 2, 3})));
        EXPECT_TRUE(refused({4, 1, 14, 64, 64, 5, 1}, same({4, 1, 14, 64, 64, 5, 1})));  // past the whole image
        EXPECT_TRUE(refused(s, same(s), 1, DataType::FP8_E4M3));
    }
    // Strided, or padded otherwise than by half: the forward and the filter gradient, and not the input gradient.
    for (const Shape& strided : {Shape{4, 14, 14, 256, 512, 3, 3, 2},           // ResNet's, a zero all around
                                 Shape{4, 14, 14, 256, 512, 3, 3, 2, 0, 1},     // the zeros below and to the right alone
                                 Shape{4, 14, 14, 256, 512, 1, 1, 2},           // its shortcut
                                 Shape{4, 14, 14, 96, 192, 2, 2, 2, 0, 0},      // ConvNeXt's
                                 Shape{4, 15, 15, 64, 64, 3, 3, 2, 1, 1},       // an odd image
                                 Shape{4, 14, 14, 64, 64, 3, 3, 1, 0, 0},       // no padding
                                 Shape{4, 14, 14, 64, 64, 2, 3, 1, 1, 0}}) {    // an even side
        SCOPED_TRACE(strided.name());
        for (const Pass pass : kPasses) {
            std::string why;
            const std::optional<Fp8ConvolutionSpec> spec = specOf(pass, strided, strided.spatial(), 1, DataType::BF16, &why);
            if (pass == Pass::INPUT_GRADIENT) {
                EXPECT_FALSE(spec.has_value());
                EXPECT_NE(why.find("input gradient"), std::string::npos) << why;
                continue;
            }
            ASSERT_TRUE(spec.has_value()) << why;
            EXPECT_FALSE(spec->same());
            EXPECT_EQ(spec->stride_height, strided.stride);
            EXPECT_EQ(spec->paddingHeight(), strided.beforeOf(strided.kernel_height));
            EXPECT_EQ(spec->paddingWidth(), strided.beforeOf(strided.kernel_width));
            EXPECT_EQ(spec->outHeight(), strided.outHeight());
            EXPECT_EQ(spec->outWidth(), strided.outWidth());
            EXPECT_EQ(spec->yPositions(), 4u * strided.outHeight() * strided.outWidth());
            EXPECT_NE(toString(spec.value()).find(" stride=" + std::to_string(strided.stride) + "x"), std::string::npos);
            EXPECT_FALSE(fp8GradientsSpec(spec.value(), spec.value()).has_value());
        }
    }
    {
        const Fp8ConvolutionSpec spec = specOf(Pass::FORWARD, s, same(s), 1, DataType::BF16).value();
        EXPECT_TRUE(spec.same());
        EXPECT_EQ(toString(spec).find("stride"), std::string::npos);  // a "same" convolution's contests keep their keys
        EXPECT_EQ(spec.xPositions(), spec.yPositions());
    }
    for (const Pass pass : {Pass::FORWARD, Pass::FILTER_GRADIENT}) {
        std::string why;
        const Shape wide_stride{4, 16, 16, 64, 64, 3, 3, 4, 0, 0};  // rows of x between the filter's places
        EXPECT_FALSE(specOf(pass, wide_stride, wide_stride.spatial(), 1, DataType::BF16, &why).has_value());
        EXPECT_NE(why.find("narrower than its stride"), std::string::npos) << why;
        const Shape grows{4, 14, 14, 64, 64, 3, 3, 1, 2, 2};  // y larger than x
        EXPECT_FALSE(specOf(pass, grows, grows.spatial(), 1, DataType::BF16, &why).has_value());
        EXPECT_NE(why.find("more positions"), std::string::npos) << why;
    }

    // The two gradients of one convolution are one pass; a forward, or another convolution's gradient, is not.
    const Fp8ConvolutionSpec dx = specOf(Pass::INPUT_GRADIENT, s, same(s), 1, DataType::BF16).value();
    const Fp8ConvolutionSpec dw = specOf(Pass::FILTER_GRADIENT, s, same(s), 1, DataType::BF16).value();
    const std::optional<Fp8ConvolutionSpec> both = fp8GradientsSpec(dx, dw);
    ASSERT_TRUE(both.has_value());
    EXPECT_TRUE(both->writesDx() && both->writesDw() && both->readsX() && both->readsFilter() && !both->forward());
    EXPECT_FALSE(fp8GradientsSpec(dw, dx).has_value());
    EXPECT_FALSE(fp8GradientsSpec(specOf(Pass::FORWARD, s, same(s), 1, DataType::BF16).value(), dw).has_value());
    EXPECT_FALSE(fp8GradientsSpec(dx, specOf(Pass::FILTER_GRADIENT, {8, 14, 14, 256, 512, 3, 3}, same(s), 1, DataType::BF16).value()).has_value());
    EXPECT_FALSE(fp8GradientsSpec(dx, specOf(Pass::FILTER_GRADIENT, s, same(s), 1, DataType::FP32).value()).has_value());  // another dY

    // One pass runs where it beats cuDNN's two and the best of the gradients apart.
    const auto timed = [](double fp8_us, double cudnn_us) {
        Fp8ConvolutionContestResult result;
        result.fp8_us = fp8_us;
        result.cudnn_us = cudnn_us;
        result.fp8 = fp8_us < cudnn_us;
        return result;
    };
    EXPECT_TRUE(fp8GradientsWin(timed(150, 170), timed(85, 80), timed(88, 86)));   // each apart is cuDNN's
    EXPECT_FALSE(fp8GradientsWin(timed(180, 170), timed(85, 80), timed(88, 86)));
    EXPECT_FALSE(fp8GradientsWin(timed(70, 78), timed(27, 39), timed(55, 39)));    // dX on FP8 with cuDNN's dW is faster
    EXPECT_FALSE(fp8GradientsWin(timed(INFINITY, 78), timed(27, 39), timed(55, 39)));

    EXPECT_EQ(parseFp8ConvolutionEngines(nullptr), Fp8ConvolutionEngines::TIMED);
    EXPECT_EQ(parseFp8ConvolutionEngines("timed"), Fp8ConvolutionEngines::TIMED);
    EXPECT_EQ(parseFp8ConvolutionEngines("fp8"), Fp8ConvolutionEngines::FP8);
    EXPECT_EQ(parseFp8ConvolutionEngines("cudnn"), Fp8ConvolutionEngines::CUDNN);
    EXPECT_THROW((void)parseFp8ConvolutionEngines("yes"), std::invalid_argument);
}

// Each pass by itself: batches that are and are not multiples of 32, filters of 1 to 25 taps, C_in below and above C_out,
// each dtype; in a scratch no longer than it asks for, filled beforehand.
TEST(Fp8Convolution, EachPassIsTheConvolutionsSums) {
    REQUIRE_BLOCK_SCALES();
    struct Case {
        Shape shape;
        DataType dtype, output;
    };
    uint32_t seed = 2439;
    for (const Case& c : {Case{{40, 5, 6, 32, 64, 3, 3}, DataType::BF16, DataType::BF16},
                          // Channels in sixteens: a plane and the filter's taps as wide as the next 32 (3x3), or as they are (1x1).
                          Case{{5, 6, 5, 48, 80, 3, 3}, DataType::BF16, DataType::BF16},
                          Case{{33, 4, 4, 16, 48, 3, 3}, DataType::BF16, DataType::FP32},
                          Case{{6, 5, 5, 80, 16, 3, 5}, DataType::FP32, DataType::FP32},
                          Case{{35, 3, 5, 144, 48, 1, 1}, DataType::BF16, DataType::BF16},
                          Case{{4, 6, 4, 16, 80, 1, 1}, DataType::FP16, DataType::FP32},
                          Case{{32, 7, 7, 64, 32, 3, 3}, DataType::BF16, DataType::FP32},
                          Case{{3, 4, 9, 96, 64, 1, 1}, DataType::BF16, DataType::BF16},
                          Case{{64, 3, 3, 32, 32, 1, 1}, DataType::FP32, DataType::FP32},
                          Case{{5, 6, 7, 32, 96, 3, 5}, DataType::FP32, DataType::FP32},
                          Case{{33, 5, 5, 32, 32, 5, 5}, DataType::FP16, DataType::FP32},
                          Case{{1, 14, 14, 64, 64, 3, 3}, DataType::FP16, DataType::FP16}}) {
        const Shape& s = c.shape;
        SCOPED_TRACE(s.name());
        Stream stream(0);
        const std::vector<float> x = eighths(elements(s.x()), seed++), w = eighths(elements(s.filter()), seed++), dy = eighths(elements(s.y()), seed++);
        const Sums sums = sumsOf(s, x, w, dy);
        const Tensor x_gpu = toGpu(c.dtype, s.x(), x, stream), w_gpu = toGpu(c.dtype, s.filter(), w, stream), dy_gpu = toGpu(c.dtype, s.y(), dy, stream);
        const auto on = [&](const std::vector<uint64_t>& dims) { return Tensor(gpuPlacement, TensorDescriptor(c.output, dims)); };
        const auto run = [&](const Fp8ConvolutionSpec& spec, const Fp8ConvolutionTensors& tensors) {
            const Fp8Convolution convolution(spec, 0, 256);  // new tensors start on 256 bytes
            Tensor scratch(gpuPlacement, TensorDescriptor(DataType::UINT8, {convolution.scratchBytes()}));
            scratch.memsetAsync(stream, static_cast<int8_t>(0xA5));
            convolution.run(tensors, scratch, stream);
            const auto check = [&](const Tensor& got, const std::vector<double>& want, const char* what) {
                expectNear(fromGpu(got, stream), want, toleranceOf(c.output), std::string(what) + " of " + convolution.describe());
            };
            if (spec.forward()) check(tensors.y, sums.y, "y");
            if (spec.writesDx()) check(tensors.dx, sums.dx, "dX");
            if (spec.writesDw()) check(tensors.dw, sums.dw, "dW");
        };
        std::vector<Fp8ConvolutionSpec> gradients;
        for (const Pass pass : kPasses) {
            SCOPED_TRACE(fp8ConvolutionPassName(pass));
            const Tensor& first = pass == Pass::INPUT_GRADIENT ? w_gpu : x_gpu;
            const Tensor& second = pass == Pass::FORWARD ? w_gpu : dy_gpu;
            const Tensor output = on(pass == Pass::FORWARD ? s.y() : pass == Pass::INPUT_GRADIENT ? s.x() : s.filter());
            const std::optional<Fp8ConvolutionSpec> spec = fp8ConvolutionSpec(pass, same(s), 1, first.getDimensions(), c.dtype, second.getDimensions(),
                                                                              c.dtype, output.getDimensions(), c.output);
            ASSERT_TRUE(spec.has_value());
            run(spec.value(), fp8ConvolutionTensors(pass, first, second, output));
            const Fp8Convolution convolution(spec.value(), 0, 256);
            if (pass != Pass::FORWARD) {
                gradients.push_back(spec.value());
                EXPECT_THROW(convolution.keepFilter(w_gpu, x_gpu, stream), std::invalid_argument);
                continue;
            }
            // The forward on its filter quantized beforehand: the same, and the filter itself is not read.
            const Tensor kept(gpuPlacement, TensorDescriptor(DataType::UINT8, {convolution.keptFilterBytes()}));
            convolution.keepFilter(w_gpu, kept, stream);
            const Tensor again = on(s.y()), zeros = toGpu(c.dtype, s.filter(), std::vector<float>(elements(s.filter()), 0.0f), stream);
            Tensor scratch(gpuPlacement, TensorDescriptor(DataType::UINT8, {convolution.scratchBytes()}));
            convolution.run(fp8ConvolutionTensors(pass, first, zeros, again), scratch, stream, &kept);
            expectNear(fromGpu(again, stream), sums.y, toleranceOf(c.output), "y on a kept filter");
        }
        // The two gradients as one pass.
        const std::optional<Fp8ConvolutionSpec> both = fp8GradientsSpec(gradients.at(0), gradients.at(1));
        ASSERT_TRUE(both.has_value());
        run(both.value(), Fp8ConvolutionTensors{.x = x_gpu, .filter = w_gpu, .y = dy_gpu, .dx = on(s.x()), .dw = on(s.filter())});
    }
}

// Through the expression: with the engines set to FP8 every pass the recipe names is an FP8 stage and the others are
// cuDNN's, and the values are the convolution's either way.
TEST(Fp8Convolution, TheRecipesPassesRunOnFp8) {
    REQUIRE_BLOCK_SCALES();
    const Shape s{6, 7, 5, 64, 32, 3, 3};
    Stream stream(0);
    const std::vector<float> x = eighths(elements(s.x()), 1), w = eighths(elements(s.filter()), 2), dy = eighths(elements(s.y()), 3);
    const Sums sums = sumsOf(s, x, w, dy);
    const Tensor x_gpu = toGpu(DataType::BF16, s.x(), x, stream), w_gpu = toGpu(DataType::BF16, s.filter(), w, stream);
    const Tensor dy_gpu = toGpu(DataType::BF16, s.y(), dy, stream);
    const auto check = [&](Fp8ConvolutionEngines engines, Expression::Fp8MatmulRecipe recipe, bool forward, uint64_t gradients) {
        SCOPED_TRACE(std::to_string(static_cast<int>(engines)) + ": " + std::to_string(recipe.forward) + std::to_string(recipe.lhs_gradient) +
                     std::to_string(recipe.rhs_gradient));
        const ScopedFp8ConvolutionEnginesForTests scoped(engines);
        const ThroughExpression got = runExpression(same(s), recipe, DataType::BF16, x_gpu, w_gpu, dy_gpu, stream);
        EXPECT_EQ(countOf(got.forward_kinds, "Fp8Convolution"), forward ? 1u : 0u);
        EXPECT_EQ(countOf(got.forward_kinds, "Convolution"), forward ? 0u : 1u);
        EXPECT_EQ(countOf(got.backward_kinds, "Fp8Convolution"), gradients == 0 ? 0u : 1u);  // two are one stage
        EXPECT_EQ(countOf(got.backward_kinds, "ConvolutionBackward"), 2u - gradients);
        expectNear(got.y, sums.y, toleranceOf(DataType::BF16), "y");
        expectNear(got.dx, sums.dx, toleranceOf(got.dx_dtype), "dX");
        expectNear(got.dw, sums.dw, toleranceOf(got.dw_dtype), "dW");
    };
    check(Fp8ConvolutionEngines::FP8, {}, true, 2);
    check(Fp8ConvolutionEngines::FP8, {.forward = true, .lhs_gradient = false, .rhs_gradient = false}, true, 0);
    check(Fp8ConvolutionEngines::FP8, {.forward = false, .lhs_gradient = true, .rhs_gradient = false}, false, 1);
    check(Fp8ConvolutionEngines::FP8, {.forward = false, .lhs_gradient = false, .rhs_gradient = true}, false, 1);
    check(Fp8ConvolutionEngines::CUDNN, {}, false, 0);
}

// Strided, or padded otherwise than by half: the forward and the filter gradient by themselves, the forward on a kept
// filter as well. ResNet's 3x3 at stride 2, the same padded below and to the right alone, an odd image, its shortcut's
// 1x1 at stride 2, a 2x2 at its own stride, no padding, an even side, stride 3; batches that are and are not thirty-twos.
TEST(Fp8Convolution, AStridedForwardAndFilterGradientAreTheConvolutionsSums) {
    REQUIRE_BLOCK_SCALES();
    struct Case {
        Shape shape;
        DataType dtype, output;
    };
    uint32_t seed = 2443;
    for (const Case& c : {Case{{40, 8, 8, 32, 64, 3, 3, 2}, DataType::BF16, DataType::BF16},
                          Case{{32, 14, 14, 64, 32, 3, 3, 2}, DataType::BF16, DataType::FP32},
                          Case{{5, 8, 6, 32, 32, 3, 3, 2, 0, 1}, DataType::BF16, DataType::BF16},
                          Case{{33, 7, 9, 64, 32, 3, 3, 2, 1, 1}, DataType::FP32, DataType::FP32},
                          Case{{35, 8, 8, 64, 96, 1, 1, 2}, DataType::BF16, DataType::BF16},
                          Case{{3, 7, 5, 32, 64, 1, 1, 2, 0, 0}, DataType::FP16, DataType::FP32},
                          Case{{34, 8, 8, 96, 32, 2, 2, 2, 0, 0}, DataType::BF16, DataType::BF16},
                          Case{{6, 6, 7, 32, 32, 3, 3, 1, 0, 0}, DataType::FP32, DataType::FP32},
                          Case{{4, 6, 6, 32, 32, 2, 3, 1, 1, 0}, DataType::BF16, DataType::FP32},
                          Case{{20, 9, 9, 32, 32, 3, 3, 3, 1, 1}, DataType::BF16, DataType::BF16},
                          // Channels in sixteens.
                          Case{{6, 8, 8, 48, 80, 3, 3, 2}, DataType::BF16, DataType::BF16},
                          Case{{35, 8, 6, 80, 48, 1, 1, 2}, DataType::BF16, DataType::FP32},
                          Case{{4, 8, 8, 16, 16, 2, 2, 2, 0, 0}, DataType::FP32, DataType::FP32},
                          Case{{5, 6, 7, 48, 16, 3, 3, 1, 0, 0}, DataType::BF16, DataType::BF16}}) {
        const Shape& s = c.shape;
        SCOPED_TRACE(s.name());
        Stream stream(0);
        const std::vector<float> x = eighths(elements(s.x()), seed++), w = eighths(elements(s.filter()), seed++), dy = eighths(elements(s.y()), seed++);
        const Sums sums = sumsOf(s, x, w, dy);
        const Tensor x_gpu = toGpu(c.dtype, s.x(), x, stream), w_gpu = toGpu(c.dtype, s.filter(), w, stream), dy_gpu = toGpu(c.dtype, s.y(), dy, stream);
        const auto on = [&](const std::vector<uint64_t>& dims) { return Tensor(gpuPlacement, TensorDescriptor(c.output, dims)); };
        for (const Pass pass : {Pass::FORWARD, Pass::FILTER_GRADIENT}) {
            SCOPED_TRACE(fp8ConvolutionPassName(pass));
            const bool forward = pass == Pass::FORWARD;
            const Tensor& second = forward ? w_gpu : dy_gpu;
            const Tensor output = on(forward ? s.y() : s.filter());
            const std::optional<Fp8ConvolutionSpec> spec = fp8ConvolutionSpec(pass, s.spatial(), 1, s.x(), c.dtype, second.getDimensions(), c.dtype,
                                                                              output.getDimensions(), c.output);
            ASSERT_TRUE(spec.has_value());
            const Fp8Convolution convolution(spec.value(), 0, 256);
            Tensor scratch(gpuPlacement, TensorDescriptor(DataType::UINT8, {convolution.scratchBytes()}));
            scratch.memsetAsync(stream, static_cast<int8_t>(0xA5));
            convolution.run(fp8ConvolutionTensors(pass, x_gpu, second, output), scratch, stream);
            expectNear(fromGpu(output, stream), forward ? sums.y : sums.dw, toleranceOf(c.output),
                       std::string(forward ? "y" : "dW") + " of " + convolution.describe());
            if (!forward) continue;
            const Tensor kept(gpuPlacement, TensorDescriptor(DataType::UINT8, {convolution.keptFilterBytes()}));
            convolution.keepFilter(w_gpu, kept, stream);
            const Tensor again = on(s.y()), zeros = toGpu(c.dtype, s.filter(), std::vector<float>(elements(s.filter()), 0.0f), stream);
            convolution.run(fp8ConvolutionTensors(pass, x_gpu, zeros, again), scratch, stream, &kept);
            expectNear(fromGpu(again, stream), sums.y, toleranceOf(c.output), "y on a kept filter");
        }
        // Its input gradient is not a pass of these.
        Fp8ConvolutionSpec dx = fp8ConvolutionSpec(Pass::FORWARD, s.spatial(), 1, s.x(), c.dtype, s.filter(), c.dtype, s.y(), c.output).value();
        dx.pass = Pass::INPUT_GRADIENT;
        EXPECT_THROW(Fp8Convolution(dx, 0, 256), std::invalid_argument);
    }
}

// Through the expression with channels in sixteens: every pass the recipe names is an FP8 stage, a 3x3's and a 1x1's, and
// the values are the convolution's.
TEST(Fp8Convolution, ChannelsInSixteensRunOnFp8) {
    REQUIRE_BLOCK_SCALES();
    for (const Shape& s : {Shape{6, 7, 5, 48, 80, 3, 3}, Shape{33, 5, 4, 144, 16, 1, 1}}) {
        SCOPED_TRACE(s.name());
        Stream stream(0);
        const std::vector<float> x = eighths(elements(s.x()), 11), w = eighths(elements(s.filter()), 12), dy = eighths(elements(s.y()), 13);
        const Sums sums = sumsOf(s, x, w, dy);
        const Tensor x_gpu = toGpu(DataType::BF16, s.x(), x, stream), w_gpu = toGpu(DataType::BF16, s.filter(), w, stream);
        const Tensor dy_gpu = toGpu(DataType::BF16, s.y(), dy, stream);
        const ScopedFp8ConvolutionEnginesForTests scoped(Fp8ConvolutionEngines::FP8);
        const ThroughExpression got = runExpression(same(s), {}, DataType::BF16, x_gpu, w_gpu, dy_gpu, stream);
        EXPECT_EQ(countOf(got.forward_kinds, "Fp8Convolution"), 1u);
        EXPECT_EQ(countOf(got.forward_kinds, "Convolution"), 0u);
        EXPECT_EQ(countOf(got.backward_kinds, "Fp8Convolution"), 1u);  // the two gradients are one stage
        EXPECT_EQ(countOf(got.backward_kinds, "ConvolutionBackward"), 0u);
        expectNear(got.y, sums.y, toleranceOf(DataType::BF16), "y");
        expectNear(got.dx, sums.dx, toleranceOf(got.dx_dtype), "dX");
        expectNear(got.dw, sums.dw, toleranceOf(got.dw_dtype), "dW");
    }
}

// Through the expression at a stride of 2: the forward and the filter gradient are FP8 stages, the input gradient is
// cuDNN's, and the values are the convolution's.
TEST(Fp8Convolution, AStridedConvolutionsForwardAndFilterGradientRunOnFp8) {
    REQUIRE_BLOCK_SCALES();
    for (const Shape& s : {Shape{6, 8, 8, 32, 64, 3, 3, 2}, Shape{33, 8, 6, 64, 32, 1, 1, 2}}) {
        SCOPED_TRACE(s.name());
        Stream stream(0);
        const std::vector<float> x = eighths(elements(s.x()), 4), w = eighths(elements(s.filter()), 5), dy = eighths(elements(s.y()), 6);
        const Sums sums = sumsOf(s, x, w, dy);
        const Tensor x_gpu = toGpu(DataType::BF16, s.x(), x, stream), w_gpu = toGpu(DataType::BF16, s.filter(), w, stream);
        const Tensor dy_gpu = toGpu(DataType::BF16, s.y(), dy, stream);
        for (const Fp8ConvolutionEngines engines : {Fp8ConvolutionEngines::FP8, Fp8ConvolutionEngines::CUDNN, Fp8ConvolutionEngines::TIMED}) {
            SCOPED_TRACE(static_cast<int>(engines));
            const ScopedFp8ConvolutionEnginesForTests scoped(engines);
            const ThroughExpression got = runExpression(s.spatial(), {}, DataType::BF16, x_gpu, w_gpu, dy_gpu, stream);
            if (engines == Fp8ConvolutionEngines::FP8) {
                EXPECT_EQ(countOf(got.forward_kinds, "Fp8Convolution"), 1u);
                EXPECT_EQ(countOf(got.forward_kinds, "Convolution"), 0u);
                EXPECT_EQ(countOf(got.backward_kinds, "Fp8Convolution"), 1u);       // dW
                EXPECT_EQ(countOf(got.backward_kinds, "ConvolutionBackward"), 1u);  // dX
            } else if (engines == Fp8ConvolutionEngines::CUDNN) {
                EXPECT_EQ(countOf(got.forward_kinds, "Convolution"), 1u);
                EXPECT_EQ(countOf(got.backward_kinds, "ConvolutionBackward"), 2u);
            } else {
                EXPECT_EQ(countOf(got.forward_kinds, "Fp8Convolution") + countOf(got.forward_kinds, "Convolution"), 1u);
                EXPECT_GE(countOf(got.backward_kinds, "ConvolutionBackward"), 1u);  // dX is cuDNN's whoever is faster
                EXPECT_EQ(countOf(got.backward_kinds, "Fp8Convolution") + countOf(got.backward_kinds, "ConvolutionBackward"), 2u);
            }
            expectNear(got.y, sums.y, toleranceOf(DataType::BF16), "y");
            expectNear(got.dx, sums.dx, toleranceOf(got.dx_dtype), "dX");
            expectNear(got.dw, sums.dw, toleranceOf(got.dw_dtype), "dW");
        }
    }
}

// Channels that are not sixteens are cuDNN's whatever is asked.
TEST(Fp8Convolution, WhatFp8DoesNotCoverIsCudnns) {
    REQUIRE_BLOCK_SCALES();
    const Shape s{2, 8, 8, 40, 32, 3, 3};
    Stream stream(0);
    const ScopedFp8ConvolutionEnginesForTests scoped(Fp8ConvolutionEngines::FP8);
    const Tensor x = toGpu(DataType::BF16, s.x(), eighths(elements(s.x()), 4), stream);
    const Tensor w = toGpu(DataType::BF16, s.filter(), eighths(elements(s.filter()), 5), stream);
    const Tensor dy = toGpu(DataType::BF16, s.y(), eighths(elements(s.y()), 6), stream);
    const ThroughExpression got = runExpression(same(s), {}, DataType::BF16, x, w, dy, stream);
    EXPECT_EQ(countOf(got.forward_kinds, "Convolution"), 1u);
    EXPECT_EQ(countOf(got.backward_kinds, "ConvolutionBackward"), 2u);
    EXPECT_EQ(countOf(got.forward_kinds, "Fp8Convolution") + countOf(got.backward_kinds, "Fp8Convolution"), 0u);
}

// Timed: each pass is on the engine its contest found the faster, the two gradients in one stage where that wins, both
// engines ran, and a second placement of the same shapes times nothing.
TEST(Fp8Convolution, EachPassRunsOnTheFasterEngine) {
    REQUIRE_BLOCK_SCALES();
    const Shape s{32, 7, 7, 256, 256, 3, 3};
    Stream stream(0);
    const ScopedFp8ConvolutionEnginesForTests scoped(Fp8ConvolutionEngines::TIMED);
    clearFp8ConvolutionContestsForTests();
    const std::vector<float> x = eighths(elements(s.x()), 7), w = eighths(elements(s.filter()), 8), dy = eighths(elements(s.y()), 9);
    const Tensor x_gpu = toGpu(DataType::BF16, s.x(), x, stream), w_gpu = toGpu(DataType::BF16, s.filter(), w, stream);
    const Tensor dy_gpu = toGpu(DataType::BF16, s.y(), dy, stream);

    const uint64_t before = fp8ConvolutionContestsTimed();
    const Expression::Fp8MatmulRecipe forward_only{.forward = true, .lhs_gradient = false, .rhs_gradient = false};
    ThroughExpression got = runExpression(same(s), forward_only, DataType::BF16, x_gpu, w_gpu, dy_gpu, stream);
    EXPECT_EQ(fp8ConvolutionContestsTimed(), before + 1);
    const std::optional<Fp8ConvolutionContestResult> contest = lastFp8ConvolutionContest();
    ASSERT_TRUE(contest.has_value());
    EXPECT_TRUE(contest->fp8_failure.empty()) << contest->fp8_failure;
    EXPECT_TRUE(contest->cudnn_failure.empty()) << contest->cudnn_failure;
    EXPECT_TRUE(std::isfinite(contest->fp8_us) && std::isfinite(contest->cudnn_us));
    std::printf("  %s: FP8 %.1f us, cuDNN %.1f us\n", contest->key.c_str(), contest->fp8_us, contest->cudnn_us);
    EXPECT_EQ(countOf(got.forward_kinds, "Fp8Convolution"), contest->fp8 ? 1u : 0u);
    EXPECT_EQ(countOf(got.forward_kinds, "Convolution"), contest->fp8 ? 0u : 1u);

    got = runExpression(same(s), {}, DataType::BF16, x_gpu, w_gpu, dy_gpu, stream);
    EXPECT_EQ(fp8ConvolutionContestsTimed(), before + 4);
    const std::vector<std::string> forward_kinds = got.forward_kinds, backward_kinds = got.backward_kinds;
    // The passes' contests, by name in their keys: the forward's, each gradient's, and the two as one.
    const auto contestOf = [](const std::string& pass) {
        for (const Fp8ConvolutionContestResult& kept : keptFp8ConvolutionContests())
            if (kept.key.find("|" + pass + " x=") != std::string::npos) return kept;
        ADD_FAILURE() << "no contest of the " << pass;
        return Fp8ConvolutionContestResult{};
    };
    const Fp8ConvolutionContestResult dx = contestOf("input gradient"), dw = contestOf("filter gradient"), both = contestOf("gradients");
    EXPECT_TRUE(both.fp8_failure.empty() && both.cudnn_failure.empty()) << both.fp8_failure << both.cudnn_failure;
    std::printf("  gradients: FP8 %.1f and %.1f us, as one %.1f; cuDNN %.1f and %.1f, together %.1f\n", dx.fp8_us, dw.fp8_us, both.fp8_us, dx.cudnn_us,
                dw.cudnn_us, both.cudnn_us);
    const bool joined = fp8GradientsWin(both, dx, dw);
    EXPECT_EQ(countOf(backward_kinds, "Fp8Convolution"), joined ? 1u : (dx.fp8 ? 1u : 0u) + (dw.fp8 ? 1u : 0u));
    EXPECT_EQ(countOf(backward_kinds, "ConvolutionBackward"), joined ? 0u : (dx.fp8 ? 0u : 1u) + (dw.fp8 ? 0u : 1u));
    got = runExpression(same(s), {}, DataType::BF16, x_gpu, w_gpu, dy_gpu, stream);
    EXPECT_EQ(fp8ConvolutionContestsTimed(), before + 4);
    EXPECT_TRUE(lastFp8ConvolutionContest()->cached);
    EXPECT_EQ(got.forward_kinds, forward_kinds);
    EXPECT_EQ(got.backward_kinds, backward_kinds);
    // The contest ran on tensors of its own: the operands are what they were.
    const Sums sums = sumsOf(s, x, w, dy);
    expectNear(got.y, sums.y, toleranceOf(DataType::BF16), "y");
    expectNear(got.dx, sums.dx, toleranceOf(got.dx_dtype), "dX");
    expectNear(got.dw, sums.dw, toleranceOf(got.dw_dtype), "dW");
}

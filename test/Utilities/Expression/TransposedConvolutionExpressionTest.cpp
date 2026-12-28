// A convolution's backward-data pass as a value of its own is the transposed convolution of its operand
// (Expression::conv1dBackwardData / conv2dBackwardData / conv3dBackwardData), and it has gradients: its operand's is the
// convolution of the output's gradient, and the filter's is that convolution's filter gradient with the output's
// gradient as its input. Values and both gradients against a reference written from the definition, at ranks 1 to 3.

#include "Utilities/Expression/ConvolutionSpatial.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace ThorImplementation;

namespace {

#define REQUIRE_CUDA_DEVICE_FOR_TRANSPOSED_CONVOLUTION()                                                                \
    do {                                                                                                                 \
        int cuda_device_count_for_test = 0;                                                                              \
        const cudaError_t cuda_status_for_test = cudaGetDeviceCount(&cuda_device_count_for_test);                        \
        if (cuda_status_for_test != cudaSuccess || cuda_device_count_for_test <= 0) {                                     \
            GTEST_SKIP() << "CUDA device is required for the transposed convolution expression tests.";                 \
        }                                                                                                                \
    } while (false)

TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

uint64_t numel(const std::vector<uint64_t>& dims) {
    uint64_t count = 1;
    for (uint64_t dim : dims) count *= dim;
    return count;
}

Tensor makeGpuTensor(const std::vector<uint64_t>& dims, const std::vector<float>& values, Stream& stream) {
    if (numel(dims) != values.size()) throw std::runtime_error("makeGpuTensor value count mismatch.");
    Tensor cpu(cpuPlacement, TensorDescriptor(DataType::FP32, dims));
    std::copy(values.begin(), values.end(), static_cast<float*>(cpu.getMemPtr()));
    Tensor gpu(gpuPlacement, TensorDescriptor(DataType::FP32, dims));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

std::vector<float> copyToCpu(const Tensor& gpu, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(gpu.getDataType(), gpu.getDimensions()));
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    const auto* values = static_cast<const float*>(cpu.getMemPtr());
    return std::vector<float>(values, values + numel(cpu.getDimensions()));
}

// FP32-compute convolutions may run on TF32 tensor cores, so FP32 results are checked to TF32 accuracy.
void expectAllClose(const std::vector<float>& actual, const std::vector<float>& expected, const char* what) {
    ASSERT_EQ(actual.size(), expected.size()) << what;
    for (size_t i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], 2.0e-3F * std::max(1.0F, std::fabs(expected[i]))) << what << " at " << i;
    }
}

// One case: x [N, extents..., K], the filter [K, taps..., C / groups], y [N, outputs..., C]. Axes past the rank have
// extent 1, one tap, stride 1 and no padding.
struct Case {
    const char* name;
    uint32_t rank;
    uint64_t n, k, c, groups;
    std::array<uint64_t, 3> extent, taps;
    std::array<int32_t, 3> stride, dilation, pre, post;

    uint64_t output(size_t axis) const {
        return (extent[axis] - 1) * stride[axis] - pre[axis] - post[axis] + dilation[axis] * (taps[axis] - 1) + 1;
    }
    std::vector<uint64_t> withSpatial(uint64_t first, const std::array<uint64_t, 3>& spatial, uint64_t last) const {
        std::vector<uint64_t> dims{first};
        for (uint32_t axis = 0; axis < rank; ++axis) dims.push_back(spatial[axis]);
        dims.push_back(last);
        return dims;
    }
    std::vector<uint64_t> xDims() const { return withSpatial(n, extent, k); }
    std::vector<uint64_t> filterDims() const { return withSpatial(k, taps, c / groups); }
    std::vector<uint64_t> yDims() const { return withSpatial(n, {output(0), output(1), output(2)}, c); }
};

struct Reference {
    std::vector<float> y, x_grad, filter_grad;
};

// From the definition, as a scatter: each x[n, o, k] adds x * w[k, t, c] to y[n, o * stride - pre + t * dilation, c] for
// the channels c of k's group, where that position exists. With dy given, the same triples give the two gradients:
// x_grad[n, o, k] += dy[n, position, c] * w[k, t, c] and filter_grad[k, t, c] += dy[n, position, c] * x[n, o, k].
Reference reference(const Case& test, const std::vector<float>& x, const std::vector<float>& filter, const std::vector<float>& dy) {
    const uint64_t group_inputs = test.k / test.groups, group_outputs = test.c / test.groups;
    const std::array<uint64_t, 3> out = {test.output(0), test.output(1), test.output(2)};
    const uint64_t positions = test.extent[0] * test.extent[1] * test.extent[2], taps = test.taps[0] * test.taps[1] * test.taps[2];
    const uint64_t out_positions = out[0] * out[1] * out[2];
    Reference result;
    std::vector<double> y(test.n * out_positions * test.c, 0.0), x_grad(x.size(), 0.0), filter_grad(filter.size(), 0.0);
    for (uint64_t n = 0; n < test.n; ++n)
        for (uint64_t o0 = 0; o0 < test.extent[0]; ++o0)
            for (uint64_t o1 = 0; o1 < test.extent[1]; ++o1)
                for (uint64_t o2 = 0; o2 < test.extent[2]; ++o2)
                    for (uint64_t t0 = 0; t0 < test.taps[0]; ++t0)
                        for (uint64_t t1 = 0; t1 < test.taps[1]; ++t1)
                            for (uint64_t t2 = 0; t2 < test.taps[2]; ++t2) {
                                const std::array<int64_t, 3> at = {
                                    static_cast<int64_t>(o0) * test.stride[0] - test.pre[0] + static_cast<int64_t>(t0) * test.dilation[0],
                                    static_cast<int64_t>(o1) * test.stride[1] - test.pre[1] + static_cast<int64_t>(t1) * test.dilation[1],
                                    static_cast<int64_t>(o2) * test.stride[2] - test.pre[2] + static_cast<int64_t>(t2) * test.dilation[2]};
                                if (at[0] < 0 || at[1] < 0 || at[2] < 0 || at[0] >= static_cast<int64_t>(out[0]) ||
                                    at[1] >= static_cast<int64_t>(out[1]) || at[2] >= static_cast<int64_t>(out[2])) {
                                    continue;
                                }
                                const uint64_t position = (o0 * test.extent[1] + o1) * test.extent[2] + o2;
                                const uint64_t tap = (t0 * test.taps[1] + t1) * test.taps[2] + t2;
                                const uint64_t out_position = (static_cast<uint64_t>(at[0]) * out[1] + static_cast<uint64_t>(at[1])) * out[2] +
                                                              static_cast<uint64_t>(at[2]);
                                for (uint64_t k = 0; k < test.k; ++k) {
                                    const uint64_t group = k / group_inputs;
                                    const uint64_t x_index = (n * positions + position) * test.k + k;
                                    for (uint64_t cg = 0; cg < group_outputs; ++cg) {
                                        const uint64_t filter_index = (k * taps + tap) * group_outputs + cg;
                                        const uint64_t y_index = (n * out_positions + out_position) * test.c + group * group_outputs + cg;
                                        y[y_index] += static_cast<double>(x[x_index]) * filter[filter_index];
                                        x_grad[x_index] += static_cast<double>(dy[y_index]) * filter[filter_index];
                                        filter_grad[filter_index] += static_cast<double>(dy[y_index]) * x[x_index];
                                    }
                                }
                            }
    result.y.assign(y.begin(), y.end());
    result.x_grad.assign(x_grad.begin(), x_grad.end());
    result.filter_grad.assign(filter_grad.begin(), filter_grad.end());
    return result;
}

Expression transposedConvolution(const Case& test, const Expression& filter, const Expression& x) {
    if (test.rank == 1) {
        ConvolutionSpatial1d spatial;
        spatial.stride = test.stride[0];
        spatial.dilation = test.dilation[0];
        spatial.pre_padding = test.pre[0];
        spatial.post_padding = test.post[0];
        return Expression::conv1dBackwardData(filter, x, spatial, DataType::FP32, DataType::FP32, test.groups);
    }
    if (test.rank == 2) {
        ConvolutionSpatial2d spatial;
        spatial.stride_h = test.stride[0];
        spatial.stride_w = test.stride[1];
        spatial.dilation_h = test.dilation[0];
        spatial.dilation_w = test.dilation[1];
        spatial.pre_padding_h = test.pre[0];
        spatial.post_padding_h = test.post[0];
        spatial.pre_padding_w = test.pre[1];
        spatial.post_padding_w = test.post[1];
        return Expression::conv2dBackwardData(filter, x, spatial, DataType::FP32, DataType::FP32, test.groups);
    }
    ConvolutionSpatial3d spatial;
    spatial.stride_d = test.stride[0];
    spatial.stride_h = test.stride[1];
    spatial.stride_w = test.stride[2];
    spatial.dilation_d = test.dilation[0];
    spatial.dilation_h = test.dilation[1];
    spatial.dilation_w = test.dilation[2];
    spatial.pre_padding_d = test.pre[0];
    spatial.post_padding_d = test.post[0];
    spatial.pre_padding_h = test.pre[1];
    spatial.post_padding_h = test.post[1];
    spatial.pre_padding_w = test.pre[2];
    spatial.post_padding_w = test.post[2];
    return Expression::conv3dBackwardData(filter, x, spatial, DataType::FP32, DataType::FP32, test.groups);
}

void runCase(const Case& test) {
    SCOPED_TRACE(test.name);
    Stream stream(0);
    std::vector<float> x(numel(test.xDims())), filter(numel(test.filterDims())), dy(numel(test.yDims()));
    for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(static_cast<int>((i * 3) % 17) - 8) * 0.075F;
    for (size_t i = 0; i < filter.size(); ++i) filter[i] = static_cast<float>(static_cast<int>((i * 5) % 13) - 6) * 0.09F;
    for (size_t i = 0; i < dy.size(); ++i) dy[i] = static_cast<float>(static_cast<int>((i * 7) % 19) - 9) * 0.06F;
    const Reference expected = reference(test, x, filter, dy);

    const std::unordered_map<std::string, Tensor> tensors = {
        {"x", makeGpuTensor(test.xDims(), x, stream)},
        {"filter", makeGpuTensor(test.filterDims(), filter, stream)},
        {"dy", makeGpuTensor(test.yDims(), dy, stream)},
    };
    const Expression value = transposedConvolution(
        test, Expression::input("filter", DataType::FP32, DataType::FP32), Expression::input("x", DataType::FP32, DataType::FP32));
    FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", value}}).physicalOutputs(), 0);
    FusedEquation backward = forward.compileBackward({"x", "filter"}, std::optional<std::string>{"dy"});
    std::pair<StampedExecutionPlan, StampedExecutionPlan> plans = backward.stampForwardBackwardPair(tensors, stream);
    plans.first.run();
    plans.second.run();
    stream.synchronize();

    // The value is one backward-data pass. Its gradients are a convolution (the operand's) and a filter gradient.
    const std::vector<std::string> forward_stages = plans.first.stageKindNames();
    EXPECT_EQ(std::count(forward_stages.begin(), forward_stages.end(), "ConvolutionBackward"), 1);
    EXPECT_EQ(std::count(forward_stages.begin(), forward_stages.end(), "Convolution"), 0);
    const std::vector<std::string> backward_stages = plans.second.stageKindNames();
    EXPECT_EQ(std::count(backward_stages.begin(), backward_stages.end(), "Convolution"), 1);
    EXPECT_EQ(std::count(backward_stages.begin(), backward_stages.end(), "ConvolutionBackward"), 1);

    EXPECT_EQ(plans.first.output("y").getDimensions(), test.yDims());
    expectAllClose(copyToCpu(plans.first.output("y"), stream), expected.y, "y");
    EXPECT_EQ(plans.second.output("x_grad").getDimensions(), test.xDims());
    expectAllClose(copyToCpu(plans.second.output("x_grad"), stream), expected.x_grad, "x's gradient");
    EXPECT_EQ(plans.second.output("filter_grad").getDimensions(), test.filterDims());
    expectAllClose(copyToCpu(plans.second.output("filter_grad"), stream), expected.filter_grad, "the filter's gradient");
}

}  // namespace

TEST(ExpressionTransposedConvolution, ValuesAndGradientsMatchTheDefinitionAtRanksOneToThree) {
    REQUIRE_CUDA_DEVICE_FOR_TRANSPOSED_CONVOLUTION();
    const std::vector<Case> cases = {
        // Along a sequence: stride 2 in two groups, the padding 1 before and none after (twice the length).
        {"rank 1, stride 2, 2 groups", 1, 2, 4, 6, 2, {5, 1, 1}, {3, 1, 1}, {2, 1, 1}, {1, 1, 1}, {1, 0, 0}, {0, 0, 0}},
        // Stride 1 with the padding on both sides: the extent stays.
        {"rank 1, stride 1", 1, 2, 3, 5, 1, {7, 1, 1}, {3, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 0, 0}, {1, 0, 0}},
        // Rank 2: stride 2 by 1, a dilated width, three groups, unequal paddings.
        {"rank 2, stride 2x1, dilation 1x2, 3 groups", 2, 2, 6, 6, 3, {3, 4, 1}, {3, 2, 1}, {2, 1, 1}, {1, 2, 1}, {1, 0, 0}, {1, 1, 0}},
        // Rank 2: the common upsampling by two, 4 taps at stride 2 with a padding of 1.
        {"rank 2, 4 taps at stride 2", 2, 1, 4, 3, 1, {3, 3, 1}, {4, 4, 1}, {2, 2, 1}, {1, 1, 1}, {1, 1, 0}, {1, 1, 0}},
        // Rank 3: strides 2, 2 and 1.
        {"rank 3, stride 2x2x1", 3, 1, 4, 3, 1, {2, 3, 2}, {2, 3, 2}, {2, 2, 1}, {1, 1, 1}, {0, 1, 0}, {0, 1, 0}},
        // Rank 3 in two groups at stride 1.
        {"rank 3, stride 1, 2 groups", 3, 2, 4, 4, 2, {2, 2, 3}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}},
    };
    for (const Case& test : cases) runCase(test);
}

// Each gradient asked for alone runs only its own pass.
TEST(ExpressionTransposedConvolution, TheOperandsAndTheFiltersGradientsCanBeAskedForAlone) {
    REQUIRE_CUDA_DEVICE_FOR_TRANSPOSED_CONVOLUTION();
    const Case test = {"rank 2, stride 2", 2, 2, 4, 2, 2, {3, 3, 1}, {3, 3, 1}, {2, 2, 1}, {1, 1, 1}, {1, 1, 0}, {0, 0, 0}};
    Stream stream(0);
    std::vector<float> x(numel(test.xDims())), filter(numel(test.filterDims())), dy(numel(test.yDims()));
    for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(static_cast<int>((i * 3) % 17) - 8) * 0.075F;
    for (size_t i = 0; i < filter.size(); ++i) filter[i] = static_cast<float>(static_cast<int>((i * 5) % 13) - 6) * 0.09F;
    for (size_t i = 0; i < dy.size(); ++i) dy[i] = static_cast<float>(static_cast<int>((i * 7) % 19) - 9) * 0.06F;
    const Reference expected = reference(test, x, filter, dy);
    const std::unordered_map<std::string, Tensor> tensors = {
        {"x", makeGpuTensor(test.xDims(), x, stream)},
        {"filter", makeGpuTensor(test.filterDims(), filter, stream)},
        {"dy", makeGpuTensor(test.yDims(), dy, stream)},
    };
    const Expression value = transposedConvolution(
        test, Expression::input("filter", DataType::FP32, DataType::FP32), Expression::input("x", DataType::FP32, DataType::FP32));
    FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", value}}).physicalOutputs(), 0);
    {
        // The filter's alone, as a layer's whose input needs no gradient: one filter gradient pass and no convolution.
        FusedEquation backward = forward.compileBackward({"filter"}, std::optional<std::string>{"dy"});
        std::pair<StampedExecutionPlan, StampedExecutionPlan> plans = backward.stampForwardBackwardPair(tensors, stream);
        plans.first.run();
        plans.second.run();
        stream.synchronize();
        const std::vector<std::string> stages = plans.second.stageKindNames();
        EXPECT_EQ(std::count(stages.begin(), stages.end(), "Convolution"), 0);
        expectAllClose(copyToCpu(plans.second.output("filter_grad"), stream), expected.filter_grad, "the filter's gradient alone");
    }
    {
        // The operand's alone, as a layer's whose filter is frozen: one convolution.
        FusedEquation backward = forward.compileBackward({"x"}, std::optional<std::string>{"dy"});
        std::pair<StampedExecutionPlan, StampedExecutionPlan> plans = backward.stampForwardBackwardPair(tensors, stream);
        plans.first.run();
        plans.second.run();
        stream.synchronize();
        const std::vector<std::string> stages = plans.second.stageKindNames();
        EXPECT_EQ(std::count(stages.begin(), stages.end(), "ConvolutionBackward"), 0);
        expectAllClose(copyToCpu(plans.second.output("x_grad"), stream), expected.x_grad, "x's gradient alone");
    }
}

// A transposed convolution's value computed another way (conv2dBackwardData's `forward`) is that expression, read where the
// convolution is: here a GEMM's output through a permutation, which the bias behind it reads in one kernel. The gradients stay the
// convolution's own two passes.
TEST(ExpressionTransposedConvolution, AValueComputedAnotherWayIsReadInItsReadersKernel) {
    REQUIRE_CUDA_DEVICE_FOR_TRANSPOSED_CONVOLUTION();
    const Case test = {"rank 2, 2x3 taps at their strides", 2, 2, 4, 3, 1, {3, 4, 1}, {2, 3, 1}, {2, 3, 1}, {1, 1, 1}, {0, 0, 0}, {0, 0, 0}};
    Stream stream(0);
    std::vector<float> x(numel(test.xDims())), filter(numel(test.filterDims())), dy(numel(test.yDims()));
    for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(static_cast<int>((i * 3) % 17) - 8) * 0.075F;
    for (size_t i = 0; i < filter.size(); ++i) filter[i] = static_cast<float>(static_cast<int>((i * 5) % 13) - 6) * 0.09F;
    for (size_t i = 0; i < dy.size(); ++i) dy[i] = static_cast<float>(static_cast<int>((i * 7) % 19) - 9) * 0.06F;
    const std::vector<float> bias = {0.5F, -0.25F, 0.125F};
    Reference expected = reference(test, x, filter, dy);
    for (size_t i = 0; i < expected.y.size(); ++i) expected.y[i] += bias[i % 3];
    const std::unordered_map<std::string, Tensor> tensors = {
        {"x", makeGpuTensor(test.xDims(), x, stream)},
        {"filter", makeGpuTensor(test.filterDims(), filter, stream)},
        {"bias", makeGpuTensor({3}, bias, stream)},
        {"dy", makeGpuTensor(test.yDims(), dy, stream)},
    };
    const Expression a = Expression::input("x", DataType::FP32, DataType::FP32), w = Expression::input("filter", DataType::FP32, DataType::FP32);
    const Expression b = Expression::input("bias", DataType::FP32, DataType::FP32);
    // [2 * 3 * 4, 4] x [4, 2 * 3 * 3], its axes (n h, w, r, s c) put in the order (n h, r, w, s c).
    const Expression product = Expression::matmul(a.reshape({24, 4}), w.reshape({4, 18}));
    const Expression blocks = product.stridedView({6, 2, 4, 9}, {72, 9, 18, 1}).reshape(test.yDims());
    ConvolutionSpatial2d spatial;
    spatial.stride_h = 2;
    spatial.stride_w = 3;
    const Expression value = Expression::conv2dBackwardData(w, a, spatial, DataType::FP32, DataType::FP32, 1, test.yDims(), blocks) + b.unsqueeze({0, 1, 2});
    FusedEquation backward =
        FusedEquation::compile(Expression::outputs({{"y", value}}).physicalOutputs(), 0).compileBackward({"x", "filter", "bias"}, std::optional<std::string>{"dy"});
    std::pair<StampedExecutionPlan, StampedExecutionPlan> plans = backward.stampForwardBackwardPair(tensors, stream);
    plans.first.run();
    plans.second.run();
    stream.synchronize();
    EXPECT_EQ(plans.first.stageKindNames(), (std::vector<std::string>{"Matmul", "FusedKernel"}));
    const std::vector<std::string> gradients = plans.second.stageKindNames();
    EXPECT_EQ(std::count(gradients.begin(), gradients.end(), "Matmul"), 0);
    EXPECT_EQ(std::count(gradients.begin(), gradients.end(), "Convolution"), 1);
    EXPECT_EQ(std::count(gradients.begin(), gradients.end(), "ConvolutionBackward"), 1);
    expectAllClose(copyToCpu(plans.first.output("y"), stream), expected.y, "y");
    expectAllClose(copyToCpu(plans.second.output("x_grad"), stream), expected.x_grad, "x's gradient");
    expectAllClose(copyToCpu(plans.second.output("filter_grad"), stream), expected.filter_grad, "the filter's gradient");
}

// A reshape of a view that is not dense (a permutation) has no strides of its own, so it is no storage alias: what reads it reads the
// view's source through the view's index, in its own kernel. As an output, in arithmetic and as a GEMM's operand. (Through patch 2602
// the view alone was made an alias, and the stamp refused the reshape of it.)
TEST(ExpressionTransposedConvolution, AReshapeOfAPermutingViewIsComputedWhereItIsRead) {
    REQUIRE_CUDA_DEVICE_FOR_TRANSPOSED_CONVOLUTION();
    Stream stream(0);
    std::vector<float> x(24), unit(36, 0.0F);
    for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(i) * 0.25F - 2.0F;
    for (size_t i = 0; i < 6; ++i) unit[i * 7] = 1.0F;
    const std::unordered_map<std::string, Tensor> tensors = {{"x", makeGpuTensor({4, 6}, x, stream)}, {"unit", makeGpuTensor({6, 6}, unit, stream)}};
    const Expression a = Expression::input("x", DataType::FP32, DataType::FP32), one = Expression::input("unit", DataType::FP32, DataType::FP32);
    // [4, 3, 2] with its last two axes the other way round, as [4, 6]: element (i, j, k) is x[i * 6 + k * 2 + j].
    std::vector<float> permuted(24);
    for (size_t i = 0; i < 4; ++i)
        for (size_t j = 0; j < 2; ++j)
            for (size_t k = 0; k < 3; ++k) permuted[i * 6 + j * 3 + k] = x[i * 6 + k * 2 + j];
    const auto permute = [](const Expression& of) { return of.stridedView({4, 2, 3}, {6, 1, 2}).reshape({4, 6}); };
    const Expression made = Expression::matmul(a, one);  // a stage's output, not an input
    for (const Expression& source : {a, made, a * Expression(1.0)}) {
        FusedEquation equation = FusedEquation::compile(Expression::outputs({{"alone", permute(source)},
                                                                             {"in_arithmetic", permute(source) + Expression(1.0)},
                                                                             {"in_a_gemm", Expression::matmul(permute(source), one)}})
                                                            .physicalOutputs(),
                                                        0);
        StampedExecutionPlan plan = equation.stamp(tensors, stream);
        plan.run();
        std::vector<float> plus_one = permuted;
        for (float& value : plus_one) value += 1.0F;
        expectAllClose(copyToCpu(plan.output("alone"), stream), permuted, "the output");
        expectAllClose(copyToCpu(plan.output("in_arithmetic"), stream), plus_one, "in arithmetic");
        expectAllClose(copyToCpu(plan.output("in_a_gemm"), stream), permuted, "as a GEMM's operand");
    }
}

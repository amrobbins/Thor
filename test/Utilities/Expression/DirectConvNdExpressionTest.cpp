#include "Utilities/Expression/AutoDiff.h"
#include "test/Utilities/Expression/PlanningTestSupport.h"
#include "Utilities/Expression/ConvNdLayerContest.h"
#include "Utilities/Expression/CudnnFusedConvolution.h"
#include "test/Utilities/Expression/AutoDiffTestSupport.h"
#include "Utilities/Expression/DirectConv1dEpilogue.h"
#include "Utilities/Expression/DirectConvNdStage.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/ExprTraversal.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/PlanFusion.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// DIRECT_CONVND through the expression layer: Expression::directConv2d / directConv3d (and directConvNd1d, rank 1:
// the geometries named "rank 1") plan one stage, round-trip
// through serialization, and compute what the cuDNN convolution with the bias and the activation after it computes.
// Its gradients are one stage with a route a gradient, and are the definition's.

using namespace ThorImplementation;

namespace {

#define REQUIRE_CUDA_DEVICE()                                                              \
    do {                                                                                    \
        int cuda_device_count_for_test = 0;                                                 \
        if (cudaGetDeviceCount(&cuda_device_count_for_test) != cudaSuccess ||               \
            cuda_device_count_for_test <= 0) {                                              \
            GTEST_SKIP() << "A CUDA device is required for direct convNd execution tests."; \
        }                                                                                   \
    } while (false)

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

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

// Values representable in every dtype the tests use, so inputs mean the same in all of them.
std::vector<float> randomValues(size_t count, std::mt19937& rng) {
    std::uniform_int_distribution<int> dist(-64, 64);
    std::vector<float> values(count);
    for (float& value : values) value = static_cast<float>(dist(rng)) / 64.0F;
    return values;
}

std::vector<PhysicalExecutionStage::Kind> plannedKinds(const Expression& y) {
    PhysicalOutputs outputs = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(outputs, std::vector<DataType>(outputs.expr->numInputs(), DataType::FP32));
    std::vector<PhysicalExecutionStage::Kind> kinds;
    for (const PhysicalExecutionStage& stage : planStagesForTest(outputs)) {
        kinds.push_back(stage.kind);
    }
    return kinds;
}

ConvolutionSpatial2d spatial2d(int32_t stride, int32_t dilation, int32_t pre_h, int32_t post_h, int32_t pre_w, int32_t post_w) {
    ConvolutionSpatial2d spatial;
    spatial.stride_h = spatial.stride_w = stride;
    spatial.dilation_h = spatial.dilation_w = dilation;
    spatial.pre_padding_h = pre_h;
    spatial.post_padding_h = post_h;
    spatial.pre_padding_w = pre_w;
    spatial.post_padding_w = post_w;
    return spatial;
}

ConvolutionSpatial3d spatial3d(int32_t stride, int32_t pre, int32_t post) {
    ConvolutionSpatial3d spatial;
    spatial.stride_d = spatial.stride_h = spatial.stride_w = stride;
    spatial.pre_padding_d = spatial.pre_padding_h = spatial.pre_padding_w = pre;
    spatial.post_padding_d = spatial.post_padding_h = spatial.post_padding_w = post;
    return spatial;
}

ExprNode nodeOf(const ConvolutionSpatial3d& spatial, uint64_t groups) {
    ExprNode node;
    node.op = ExprOp::DIRECT_CONVND;
    node.conv_spatial_3d = spatial;
    node.conv_groups = groups;
    return node;
}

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

struct Activation {
    std::string name;
    std::function<Expression(const Expression&)> apply;  // nullptr: none
    std::function<double(double)> derivative;
};

// max's gradient at a tie is split evenly, as everywhere in Thor's autodiff: the epilogue's derivative is autodiff's
// (at the pre-activation; where a backward reads the forward's result, derivativeTaken).
std::vector<Activation> activations() {
    const auto normal_pdf = [](double z) { return std::exp(-0.5 * z * z) / std::sqrt(2.0 * M_PI); };
    const auto normal_cdf = [](double z) { return 0.5 * std::erfc(-z / std::sqrt(2.0)); };
    return {
        {"none", nullptr, [](double) { return 1.0; }},
        {"relu", [](const Expression& z) { return z.max(Expression(0.0)); }, [](double z) { return z > 0.0 ? 1.0 : z < 0.0 ? 0.0 : 0.5; }},
        {"gelu", [](const Expression& z) { return z.gelu(); }, [=](double z) { return normal_cdf(z) + z * normal_pdf(z); }},
    };
}

// A convolution of the tests: the same stride, dilation and padding on every axis.
struct Geometry {
    std::string name;
    std::vector<uint64_t> input;   // [N, spatial..., C]
    std::vector<uint64_t> kernel;  // the taps
    int32_t stride, dilation, pre, post;
    uint64_t channels_per_group = 1;  // a group's input channels (1: depthwise where the outputs are the inputs)
    uint64_t outputs = 0;             // the output channels K; 0: the input's

    [[nodiscard]] uint64_t groups() const { return input.back() / channels_per_group; }
    [[nodiscard]] uint64_t outputChannels() const { return outputs == 0 ? input.back() : outputs; }
    // [K, taps..., C / groups]
    [[nodiscard]] std::vector<uint64_t> filterDims() const {
        std::vector<uint64_t> dims = {outputChannels()};
        dims.insert(dims.end(), kernel.begin(), kernel.end());
        dims.push_back(channels_per_group);
        return dims;
    }
    [[nodiscard]] std::vector<uint64_t> outputDims() const {
        std::vector<uint64_t> dims = {input.front()};
        for (size_t axis = 0; axis < kernel.size(); ++axis) {
            const uint64_t padded = input[1 + axis] + static_cast<uint64_t>(pre) + static_cast<uint64_t>(post);
            dims.push_back((padded - static_cast<uint64_t>(dilation) * (kernel[axis] - 1) - 1) / static_cast<uint64_t>(stride) + 1);
        }
        dims.push_back(outputChannels());
        return dims;
    }
    // Rank 1's geometry.
    [[nodiscard]] ConvolutionSpatial1d spatial1d() const { return ConvolutionSpatial1d::explicitPadding(pre, post, stride, dilation); }
    // The direct convolution of x, w and (with_bias) b with this epilogue.
    [[nodiscard]] Expression direct(bool with_bias, const std::optional<Expression>& epilogue) const {
        const Expression x = Expression::input("x"), w = Expression::input("w");
        std::optional<Expression> b;
        if (with_bias) b = Expression::input("b");
        if (kernel.size() == 1) {
            return Expression::directConvNd1d(x, w, b, spatial1d(), groups(), epilogue);
        }
        if (kernel.size() == 2) {
            return Expression::directConv2d(x, w, b, spatial2d(stride, dilation, pre, post, pre, post), groups(), epilogue);
        }
        ConvolutionSpatial3d spatial = spatial3d(stride, pre, post);
        spatial.dilation_d = spatial.dilation_h = spatial.dilation_w = dilation;
        return Expression::directConv3d(x, w, b, spatial, groups(), epilogue);
    }
};

uint64_t countOf(const std::vector<uint64_t>& dims) {
    uint64_t count = 1;
    for (uint64_t dim : dims) count *= dim;
    return count;
}

struct Gradients {
    std::vector<float> dx, dw, db;
};

// The definition, on the values as stored: z = the sum over the taps and the group's input channels + bias;
// dZ = dY * derivative(z); dBias[k] = the sum of dZ; dW[k, tap, i] = the sum of dZ * the x the tap read of the group's
// input i; dX = the sum, over the outputs and taps that read an element, of the filter's value * dZ, with dZ as its
// dtype stores it (the stage's dX reads the dZ the gradient kernel stored). x [N, spatial..., C], the filter
// [K, taps..., C / groups], an output channel k of group k / (K / groups). bias: empty for none. Rank 2 is rank 3 with
// a depth of one, and rank 1 with a height of one too.
// at_kept_sums: the derivative is taken at the sums as the forward kept them, in dtype, with the bias added after: what
// a backward that reads them takes (in 16 bits the sums are rounded as y is; in FP32 they are the sums).
Gradients backwardReference(const Geometry& g,
                            const std::vector<float>& x,
                            const std::vector<float>& filter,
                            const std::vector<float>& bias,
                            const std::vector<float>& dy,
                            DataType dtype,
                            const std::function<double(double)>& derivative,
                            bool at_kept_sums = false) {
    const size_t rank = g.kernel.size();
    const std::vector<uint64_t> output_dims = g.outputDims();
    const uint64_t items = g.input.front(), in_channels = g.input.back(), channels = g.outputChannels();
    const uint64_t group_inputs = g.channels_per_group, group_outputs = channels / g.groups();
    std::array<uint64_t, 3> in = {1, 1, 1}, out = {1, 1, 1}, k = {1, 1, 1};
    std::array<int64_t, 3> stride = {1, 1, 1}, dilation = {1, 1, 1}, pre = {0, 0, 0};
    for (size_t axis = 0; axis < rank; ++axis) {
        const size_t at = 3 - rank + axis;
        in[at] = g.input[1 + axis];
        out[at] = output_dims[1 + axis];
        k[at] = g.kernel[axis];
        stride[at] = g.stride;
        dilation[at] = g.dilation;
        pre[at] = g.pre;
    }
    const uint64_t taps = k[0] * k[1] * k[2];
    std::vector<double> dx(x.size(), 0.0), dw(filter.size(), 0.0), db(channels, 0.0);
    struct Read {
        uint64_t x_index, filter_index;
    };
    std::vector<Read> reads;
    for (uint64_t n = 0; n < items; ++n) {
        for (uint64_t od = 0; od < out[0]; ++od) {
            for (uint64_t oh = 0; oh < out[1]; ++oh) {
                for (uint64_t ow = 0; ow < out[2]; ++ow) {
                    for (uint64_t c = 0; c < channels; ++c) {
                        reads.clear();
                        for (uint64_t kd = 0; kd < k[0]; ++kd) {
                            for (uint64_t kh = 0; kh < k[1]; ++kh) {
                                for (uint64_t kw = 0; kw < k[2]; ++kw) {
                                    const int64_t id = static_cast<int64_t>(od) * stride[0] - pre[0] + static_cast<int64_t>(kd) * dilation[0];
                                    const int64_t ih = static_cast<int64_t>(oh) * stride[1] - pre[1] + static_cast<int64_t>(kh) * dilation[1];
                                    const int64_t iw = static_cast<int64_t>(ow) * stride[2] - pre[2] + static_cast<int64_t>(kw) * dilation[2];
                                    if (id < 0 || ih < 0 || iw < 0 || id >= static_cast<int64_t>(in[0]) || ih >= static_cast<int64_t>(in[1]) ||
                                        iw >= static_cast<int64_t>(in[2])) {
                                        continue;
                                    }
                                    const uint64_t place = ((n * in[0] + static_cast<uint64_t>(id)) * in[1] + static_cast<uint64_t>(ih)) * in[2] +
                                                           static_cast<uint64_t>(iw);
                                    for (uint64_t i = 0; i < group_inputs; ++i) {
                                        reads.push_back({place * in_channels + (c / group_outputs) * group_inputs + i,
                                                         (c * taps + (kd * k[1] + kh) * k[2] + kw) * group_inputs + i});
                                    }
                                }
                            }
                        }
                        double sum = 0.0;
                        for (const Read& read : reads) sum += static_cast<double>(x[read.x_index]) * static_cast<double>(filter[read.filter_index]);
                        if (at_kept_sums) sum = static_cast<double>(stored(dtype, static_cast<float>(sum)));
                        const double z = sum + (bias.empty() ? 0.0 : static_cast<double>(bias[c]));
                        const uint64_t y_index = (((n * out[0] + od) * out[1] + oh) * out[2] + ow) * channels + c;
                        const double dz = static_cast<double>(dy[y_index]) * derivative(z);
                        const double dz_stored = static_cast<double>(stored(dtype, static_cast<float>(dz)));
                        db[c] += dz;
                        for (const Read& read : reads) {
                            dw[read.filter_index] += dz * static_cast<double>(x[read.x_index]);
                            dx[read.x_index] += static_cast<double>(filter[read.filter_index]) * dz_stored;
                        }
                    }
                }
            }
        }
    }
    Gradients gradients;
    for (double value : dx) gradients.dx.push_back(static_cast<float>(value));
    for (double value : dw) gradients.dw.push_back(static_cast<float>(value));
    for (double value : db) gradients.db.push_back(static_cast<float>(value));
    return gradients;
}

// Sums of many terms: the tolerance grows with the sum of the terms' magnitudes, which `scale` stands for.
void expectNear(const std::vector<float>& got, const std::vector<float>& expected, DataType dtype, float scale, const char* what) {
    ASSERT_EQ(got.size(), expected.size()) << what;
    const float relative = dtype == DataType::FP32 ? 1e-4F : 1.6e-2F;
    size_t failures = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (!(std::fabs(got[i] - expected[i]) <= relative * std::max({1.0F, std::fabs(expected[i]), scale}))) {
            if (failures++ < 8) ADD_FAILURE() << what << " element " << i << ": " << got[i] << ", the definition " << expected[i];
        }
    }
    EXPECT_EQ(failures, 0U) << what;
}

size_t countNamed(const std::vector<std::string>& names, const std::string& name) {
    return static_cast<size_t>(std::count(names.begin(), names.end(), name));
}

// The stages of the backward of `forward` (its output y, in FP32) with respect to wrt, from dY "dy" in y's dtype.
std::vector<PhysicalExecutionStage> backwardStages(const PhysicalOutputs& forward,
                                                   const std::vector<std::string>& wrt,
                                                   const std::unordered_map<std::string, std::vector<uint64_t>>& dims,
                                                   DataType dtype = DataType::FP32) {
    PhysicalOutputs backward = buildSelfContainedBackwardOutputs(forward, wrt, std::unordered_map<std::string, std::string>{{"y", "dy"}},
                                                    std::unordered_map<std::string, DataType>{{"y", dtype}}, dims);
    resolveOutputsDTypesInPlace(backward, std::vector<DataType>(backward.expr->numInputs(), dtype));
    return planStagesForTest(backward);
}

// Whether the backward of g's convolution for wrt reads a value its forward stored, by the rules AutoDiff asks, with
// every tensor of dtype: the forward's result (directConvNdBackwardReadsResult), or with kept_sums the sums the
// forward's own stage kept (directConvNdBackwardReadsKeptSums).
bool backwardReadsStored(const Geometry& g, bool with_bias, const std::optional<Expression>& epilogue, DataType dtype, const std::vector<std::string>& wrt,
                         bool kept_sums) {
    PhysicalOutputs forward = Expression::outputs({{"y", g.direct(with_bias, epilogue)}}).physicalOutputs();
    resolveOutputsDTypesInPlace(forward, std::vector<DataType>(forward.expr->numInputs(), dtype));
    const auto asks = [&](const char* name) { return std::find(wrt.begin(), wrt.end(), name) != wrt.end(); };
    const DirectConv1dBias bias = with_bias ? DirectConv1dBias(dtype) : DirectConv1dBias(0.0);
    for (const ExprNode& node : forward.expr->nodes) {
        if (node.op == ExprOp::DIRECT_CONVND) {
            return kept_sums ? directConvNdBackwardReadsKeptSums(node, g.input, g.filterDims(), dtype, dtype, bias, asks("x"), asks("w"), asks("b"))
                             : directConvNdBackwardReadsResult(node, g.input, g.filterDims(), dtype, dtype, bias, asks("x"), asks("w"), asks("b"));
        }
    }
    throw std::runtime_error("backwardReadsStored: no direct convolution in the forward.");
}
bool backwardReadsResult(const Geometry& g, bool with_bias, const std::optional<Expression>& epilogue, DataType dtype, const std::vector<std::string>& wrt) {
    return backwardReadsStored(g, with_bias, epilogue, dtype, wrt, /*kept_sums=*/false);
}
bool backwardReadsKeptSums(const Geometry& g, bool with_bias, const std::optional<Expression>& epilogue, DataType dtype, const std::vector<std::string>& wrt) {
    return backwardReadsStored(g, with_bias, epilogue, dtype, wrt, /*kept_sums=*/true);
}

// The derivative a backward takes, for the definition: the activation's own at the pre-activation, or ReLU's as the
// forward's result gives it where the backward reads that. They differ at a tie only: max's own splits it (0.5), and the
// result does not tell z == 0 from z < 0, so there it is 0. The tests' values are 64ths, their sums exact, and ties
// are among them.
std::function<double(double)> derivativeTaken(const Activation& activation, bool reads_result) {
    if (!reads_result) return activation.derivative;
    if (activation.name != "relu") throw std::runtime_error("derivativeTaken: of the tests' activations only ReLU's result gives its derivative.");
    return [](double z) { return z > 0.0 ? 1.0 : 0.0; };
}

// A backward stamped to run: alone where it reads nothing of the forward, else with its forward, which keeps the value
// the backward reads (its result, or with reads_kept_sums the sums its kernel stores beside it) and has run once here.
// Standalone, a backward that reads a value the forward stored is refused.
struct StampedBackward {
    std::optional<StampedExecutionPlan> forward;
    StampedExecutionPlan plan;
};
StampedBackward stampBackward(const FusedEquation& backward,
                              const std::unordered_map<std::string, Tensor>& inputs,
                              Stream& stream,
                              bool reads_result,
                              bool reads_kept_sums = false) {
    if (!reads_result && !reads_kept_sums) return StampedBackward{std::nullopt, backward.stamp(inputs, stream)};
    EXPECT_THROW((void)backward.stamp(inputs, stream), std::runtime_error);
    std::pair<StampedExecutionPlan, StampedExecutionPlan> pair = backward.stampForwardBackwardPair(inputs, stream);
    EXPECT_EQ(pair.first.retainedForwardValues().size(), reads_result ? 1U : 0U);
    EXPECT_EQ(pair.first.retainedForwardPreactivationValues().size(), reads_kept_sums ? 1U : 0U);
    pair.first.run();
    stream.synchronize();
    return StampedBackward{std::move(pair.first), std::move(pair.second)};
}

}  // namespace

TEST(DirectConvNdExpression, PlansOneStageAndRoundTripsThroughSerialization) {
    using Kind = PhysicalExecutionStage::Kind;
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression w = Expression::input("w", DataType::FP32, DataType::FP32);
    const Expression b = Expression::input("b", DataType::FP32, DataType::FP32);
    const Expression relu = Expression::input(kDirectConv1dEpilogueInput).max(Expression(0.0));
    const Expression y2 = Expression::directConv2d(x, w, b, spatial2d(2, 1, 1, 1, 1, 1), 8, relu);
    const Expression y3 = Expression::directConv3d(x, w, std::nullopt, spatial3d(1, 1, 1), 8);
    EXPECT_EQ(plannedKinds(y2), std::vector<Kind>{Kind::DirectConvNd});
    EXPECT_EQ(plannedKinds(y3), std::vector<Kind>{Kind::DirectConvNd});

    // A computed input and a consumer are stages of their own around it.
    const Expression scaled = Expression::directConv2d(x * Expression(2.0), w, b, spatial2d(1, 1, 1, 1, 1, 1), 8);
    EXPECT_EQ(plannedKinds(scaled + Expression(1.0)), (std::vector<Kind>{Kind::FusedKernel, Kind::DirectConvNd, Kind::FusedKernel}));

    // A convolution whose value is computed another way has no stage of its own: the plan is that expression's
    // stages. It is another expression than the convolution alone.
    const Expression library =
        (Expression::conv2d(x, w, spatial2d(2, 1, 1, 1, 1, 1), std::nullopt, std::nullopt, 8) + b.unsqueeze({0, 1, 2})).max(Expression(0.0));
    const Expression elsewhere = Expression::directConv2d(x, w, b, spatial2d(2, 1, 1, 1, 1, 1), 8, relu, std::nullopt, library);
    EXPECT_EQ(plannedKinds(elsewhere), (std::vector<Kind>{Kind::Convolution, Kind::FusedKernel}));
    EXPECT_EQ(plannedKinds(elsewhere), plannedKinds(library));
    EXPECT_EQ(exprOperandRole(ExprOp::DIRECT_CONVND, LogicalDependencyKind::Beta), ExprOperandRole::ForwardValue);
    // As the library's rank 3 convolution's (Expression::conv3d's `forward`) and its transposed ones'; its rank 2 convolution has none.
    EXPECT_EQ(exprOperandRole(ExprOp::CONV3D, LogicalDependencyKind::Beta), ExprOperandRole::ForwardValue);
    EXPECT_EQ(exprOperandRole(ExprOp::CONV2D_BACKWARD_DATA, LogicalDependencyKind::Beta), ExprOperandRole::ForwardValue);
    EXPECT_EQ(exprOperandRole(ExprOp::CONV3D_BACKWARD_DATA, LogicalDependencyKind::Beta), ExprOperandRole::ForwardValue);
    EXPECT_EQ(exprOperandRole(ExprOp::CONV2D, LogicalDependencyKind::Beta), ExprOperandRole::None);
    EXPECT_FALSE(isDifferentiableOperandRole(ExprOperandRole::ForwardValue));
    EXPECT_EQ(exprOperandRole(ExprOp::DIRECT_CONV1D, LogicalDependencyKind::Beta), ExprOperandRole::None);

    // The library's rank 3 convolution's value computed another way is planned the same way: that expression's stages
    // (the backward-data pass of the convolution the other way round, as Convolution3d passes it) and none of its own.
    const Expression plain3 = Expression::conv3d(x, w, spatial3d(1, 1, 1), std::nullopt, std::nullopt, 8);
    const Expression pass = Expression::conv3dBackwardData(
        Expression::input("w_other_way", DataType::FP32, DataType::FP32), x, spatial3d(1, 1, 1), std::nullopt, std::nullopt, 8);
    const Expression by_the_pass = Expression::conv3d(x, w, spatial3d(1, 1, 1), std::nullopt, std::nullopt, 8, pass);
    EXPECT_EQ(plannedKinds(plain3), std::vector<Kind>{Kind::Convolution});
    EXPECT_EQ(plannedKinds(by_the_pass), std::vector<Kind>{Kind::ConvolutionBackward});

    const Expression transposed = Expression::conv2dBackwardData(w, x, spatial2d(2, 2, 0, 0, 0, 0), std::nullopt, std::nullopt, 1, {}, x * Expression(2.0));
    EXPECT_EQ(plannedKinds(transposed + Expression(1.0)), std::vector<Kind>{Kind::FusedKernel});  // the value's arithmetic with its reader's
    for (const Expression& y : {y2, y3, elsewhere, by_the_pass, transposed}) {
        const ExpressionDefinition definition = ExpressionDefinition::fromOutputs(Expression::outputs({{"y", y}}));
        const ExpressionDefinition loaded = ExpressionDefinition::deserialize(definition.architectureJson());
        EXPECT_EQ(loaded.architectureJson(), definition.architectureJson());
        EXPECT_EQ(canonicalize(loaded.outputs), canonicalize(definition.outputs));
    }

    // Another stride, another epilogue and another bias are other expressions.
    const auto canonical = [](const Expression& y) { return canonicalize(Expression::outputs({{"y", y}}).physicalOutputs()); };
    EXPECT_NE(canonical(Expression::directConv2d(x, w, b, spatial2d(1, 1, 1, 1, 1, 1), 8, relu)), canonical(y2));
    EXPECT_NE(canonical(Expression::directConv2d(x, w, b, spatial2d(2, 1, 1, 1, 1, 1), 8)), canonical(y2));
    EXPECT_NE(canonical(Expression::directConv2d(x, w, std::nullopt, spatial2d(2, 1, 1, 1, 1, 1), 8, relu)), canonical(y2));
    EXPECT_NE(canonical(elsewhere), canonical(y2));
    EXPECT_NE(canonical(elsewhere), canonical(library));
    EXPECT_NE(canonical(by_the_pass), canonical(plain3));

    // What the builders refuse.
    EXPECT_THROW((void)Expression::directConv2d(x, w, b, spatial2d(0, 1, 0, 0, 0, 0), 8), std::invalid_argument);
    EXPECT_THROW((void)Expression::directConv2d(x, w, b, spatial2d(1, 1, -1, 0, 0, 0), 8), std::invalid_argument);
    EXPECT_THROW((void)Expression::directConv3d(x, w, b, spatial3d(1, 0, 0), 0), std::invalid_argument);
}

TEST(DirectConvNdExpression, OutputDimsAndWhatTheKernelsCover) {
    // Rank 2, 3 x 3 at stride 2 padded by one; rank 3, 3 x 3 x 3 kept.
    ConvolutionSpatial3d two;
    two.stride_h = two.stride_w = 2;
    two.pre_padding_h = two.post_padding_h = two.pre_padding_w = two.post_padding_w = 1;
    EXPECT_EQ(inferDirectConvNdOutputDims(nodeOf(two, 8), {4, 12, 13, 8}, {8, 3, 3, 1}), (std::vector<uint64_t>{4, 6, 7, 8}));
    EXPECT_EQ(inferDirectConvNdOutputDims(nodeOf(spatial3d(1, 1, 1), 8), {2, 5, 6, 7, 8}, {8, 3, 3, 3, 1}), (std::vector<uint64_t>{2, 5, 6, 7, 8}));
    // Dilation, and padding on one side.
    ConvolutionSpatial3d dilated;
    dilated.dilation_h = dilated.dilation_w = 2;
    dilated.pre_padding_h = 4;
    EXPECT_EQ(inferDirectConvNdOutputDims(nodeOf(dilated, 8), {1, 9, 9, 8}, {8, 3, 3, 1}), (std::vector<uint64_t>{1, 9, 5, 8}));

    // Groups of several channels: the filter [K, taps..., C / groups] gives K channels.
    EXPECT_EQ(inferDirectConvNdOutputDims(nodeOf(two, 4), {4, 12, 13, 8}, {8, 3, 3, 2}), (std::vector<uint64_t>{4, 6, 7, 8}));
    EXPECT_EQ(inferDirectConvNdOutputDims(nodeOf(two, 8), {4, 12, 13, 8}, {16, 3, 3, 1}), (std::vector<uint64_t>{4, 6, 7, 16}));  // 1 in, 2 out
    EXPECT_EQ(inferDirectConvNdOutputDims(nodeOf(two, 1), {4, 12, 13, 3}, {32, 3, 3, 3}), (std::vector<uint64_t>{4, 6, 7, 32}));  // a stem
    EXPECT_EQ(inferDirectConvNdOutputDims(nodeOf(spatial3d(1, 1, 1), 2), {2, 5, 6, 7, 8}, {6, 3, 3, 3, 4}), (std::vector<uint64_t>{2, 5, 6, 7, 6}));

    // The node's groups are the filter's; a group's channels divide the input's, and the groups the outputs; the filter
    // of the input's rank; no depth geometry at rank 2; a filter that fits.
    EXPECT_THROW((void)inferDirectConvNdOutputDims(nodeOf(two, 4), {4, 12, 13, 8}, {8, 3, 3, 1}), std::runtime_error);
    EXPECT_THROW((void)inferDirectConvNdOutputDims(nodeOf(two, 8), {4, 12, 13, 8}, {8, 3, 3, 2}), std::runtime_error);
    EXPECT_THROW((void)inferDirectConvNdOutputDims(nodeOf(two, 2), {4, 12, 13, 8}, {8, 3, 3, 3}), std::runtime_error);
    EXPECT_THROW((void)inferDirectConvNdOutputDims(nodeOf(two, 4), {4, 12, 13, 8}, {6, 3, 3, 2}), std::runtime_error);
    EXPECT_THROW((void)inferDirectConvNdOutputDims(nodeOf(two, 8), {4, 12, 13, 8}, {8, 3, 3, 3, 1}), std::runtime_error);
    EXPECT_THROW((void)inferDirectConvNdOutputDims(nodeOf(ConvolutionSpatial3d{}, 8), {12, 8}, {8, 1}), std::runtime_error);  // no spatial axis
    // Rank 1: x [N, W, C] under [K, R, C / groups], its geometry the width's; no height or depth geometry there.
    const ConvolutionSpatial3d sequence = ConvolutionSpatial1d::explicitPadding(1, 1, 2, 1).asRank3();
    EXPECT_EQ(sequence.stride_w, 2);
    EXPECT_EQ(sequence.stride_h, 1);
    EXPECT_EQ(inferDirectConvNdOutputDims(nodeOf(sequence, 8), {4, 13, 8}, {8, 3, 1}), (std::vector<uint64_t>{4, 7, 8}));
    EXPECT_EQ(inferDirectConvNdOutputDims(nodeOf(sequence, 2), {4, 13, 8}, {6, 3, 4}), (std::vector<uint64_t>{4, 7, 6}));
    const ConvolutionSpatial3d causal = ConvolutionSpatial1d::causal(3, 1, 2).asRank3();
    EXPECT_EQ(inferDirectConvNdOutputDims(nodeOf(causal, 4), {2, 40, 8}, {8, 3, 2}), (std::vector<uint64_t>{2, 40, 8}));
    EXPECT_THROW((void)inferDirectConvNdOutputDims(nodeOf(two, 8), {4, 12, 8}, {8, 3, 1}), std::runtime_error);        // a height's geometry
    EXPECT_THROW((void)inferDirectConvNdOutputDims(nodeOf(sequence, 8), {4, 13, 8}, {8, 3, 3, 1}), std::runtime_error);  // the filter's rank
    EXPECT_THROW((void)inferDirectConvNdOutputDims(nodeOf(ConvolutionSpatial3d{}, 8), {4, 2, 8}, {8, 3, 1}), std::runtime_error);
    ConvolutionSpatial3d depth = two;
    depth.stride_d = 2;
    EXPECT_THROW((void)inferDirectConvNdOutputDims(nodeOf(depth, 8), {4, 12, 13, 8}, {8, 3, 3, 1}), std::runtime_error);
    EXPECT_THROW((void)inferDirectConvNdOutputDims(nodeOf(ConvolutionSpatial3d{}, 8), {4, 2, 13, 8}, {8, 3, 3, 1}), std::runtime_error);

    // Coverage: depthwise FP16 / BF16 / FP32 of rank 2 and 3, the filters no one thread holds included.
    const auto covers = [](const std::vector<uint64_t>& input_dims, const std::vector<uint64_t>& filter_dims, const ConvolutionSpatial3d& spatial,
                           uint64_t groups, DataType dtype) {
        return directConvNdForwardCovers(input_dims, filter_dims, spatial, groups, dtype, dtype, dtype);
    };
    EXPECT_TRUE(covers({4, 12, 13, 8}, {8, 3, 3, 1}, two, 8, DataType::BF16));
    EXPECT_TRUE(covers({2, 5, 6, 7, 8}, {8, 3, 3, 3, 1}, spatial3d(1, 1, 1), 8, DataType::FP32));
    ConvolutionSpatial3d eleven;
    eleven.pre_padding_h = eleven.post_padding_h = eleven.pre_padding_w = eleven.post_padding_w = 5;
    EXPECT_TRUE(covers({2, 28, 28, 16}, {16, 11, 11, 1}, eleven, 16, DataType::FP16));
    // To 1024 taps (DirectConvNd::kMaxTaps), in window kernels of the filter's parts: 21 x 21 is seven, 33 x 33 is past it.
    ConvolutionSpatial3d twenty_one;
    twenty_one.pre_padding_h = twenty_one.post_padding_h = twenty_one.pre_padding_w = twenty_one.post_padding_w = 10;
    EXPECT_TRUE(covers({2, 28, 28, 16}, {16, 21, 21, 1}, twenty_one, 16, DataType::BF16));
    ConvolutionSpatial3d thirty_three;
    thirty_three.pre_padding_h = thirty_three.post_padding_h = thirty_three.pre_padding_w = thirty_three.post_padding_w = 16;
    EXPECT_FALSE(covers({2, 56, 56, 16}, {16, 33, 33, 1}, thirty_three, 16, DataType::BF16));
    EXPECT_FALSE(covers({4, 12, 13, 8}, {8, 3, 3, 1}, two, 4, DataType::BF16));    // not the filter's groups
    EXPECT_FALSE(covers({4, 12, 13, 8}, {8, 3, 3, 1}, two, 8, DataType::UINT32));  // not a value dtype
    // Groups of up to 16 input channels (DirectConvNd::kMaxGroupChannels), a dense convolution of that few among them.
    EXPECT_TRUE(covers({4, 12, 13, 8}, {8, 3, 3, 2}, two, 4, DataType::BF16));
    EXPECT_TRUE(covers({4, 12, 13, 32}, {32, 3, 3, 16}, two, 2, DataType::FP32));
    EXPECT_TRUE(covers({4, 12, 13, 3}, {32, 3, 3, 3}, two, 1, DataType::BF16));    // a stem
    EXPECT_TRUE(covers({4, 12, 13, 8}, {16, 3, 3, 8}, two, 1, DataType::FP16));    // dense, 8 to 16
    EXPECT_FALSE(covers({4, 12, 13, 64}, {64, 3, 3, 32}, two, 2, DataType::BF16));  // 32 a group
    EXPECT_FALSE(covers({4, 12, 13, 32}, {32, 3, 3, 32}, two, 1, DataType::BF16));  // dense of 32
    ConvolutionSpatial3d padded_past = two;
    padded_past.pre_padding_h = 3;  // more zeros before a row than the filter's reach
    EXPECT_FALSE(covers({4, 12, 13, 8}, {8, 3, 3, 1}, padded_past, 8, DataType::BF16));
    // Rank 1, on the kernels of rank 2 with a last axis of one position: the same groups.
    EXPECT_TRUE(covers({4, 13, 8}, {8, 3, 2}, sequence, 4, DataType::BF16));
    EXPECT_TRUE(covers({4, 40, 32}, {32, 3, 16}, causal, 2, DataType::FP32));
    EXPECT_TRUE(covers({4, 13, 8}, {8, 3, 1}, sequence, 8, DataType::FP16));       // depthwise
    EXPECT_FALSE(covers({4, 40, 64}, {64, 3, 32}, causal, 2, DataType::BF16));     // 32 a group
    EXPECT_FALSE(covers({4, 13, 8}, {8, 3, 2}, two, 4, DataType::BF16));           // a height's geometry
    // And a layer of them: every one is timed against cuDNN by the rule, a depthwise one too (at rank 2 that is the
    // kernels' untimed), and runs what the setting says otherwise.
    const Expression relu = Expression::input(kDirectConv1dEpilogueInput).max(Expression(0.0));
    const ConvolutionSpatial3d kept = ConvolutionSpatial1d::explicitPadding(1, 1).asRank3();
    {
        ScopedConvNdLayerKernelsForTests rule(ConvNdLayerKernels::RULE);
        EXPECT_EQ(directConvNdLayerChoice({40, 16}, {3}, kept, 4, 16, DataType::BF16, true, relu), ConvNdLayerChoice::CONTEST);
        EXPECT_EQ(directConvNdLayerChoice({40, 16}, {3}, kept, 16, 16, DataType::BF16, true, relu), ConvNdLayerChoice::CONTEST);
        EXPECT_EQ(directConvNdLayerChoice({9, 40, 16}, {3, 3}, ConvolutionSpatial3d{}, 16, 16, DataType::BF16, true, relu), ConvNdLayerChoice::DIRECT);
        EXPECT_EQ(directConvNdLayerChoice({40, 64}, {3}, kept, 2, 64, DataType::BF16, true, relu), ConvNdLayerChoice::CUDNN);  // 32 a group
        // Three channels to 64: the contest's where the input wants no gradient, and cuDNN's where it does.
        EXPECT_EQ(directConvNdLayerChoice({40, 40, 3}, {3, 3}, ConvolutionSpatial3d{}, 1, 64, DataType::BF16, true, relu), ConvNdLayerChoice::CUDNN);
        EXPECT_EQ(directConvNdLayerChoice({40, 40, 3}, {3, 3}, ConvolutionSpatial3d{}, 1, 64, DataType::BF16, true, relu, /*input_gradient=*/false),
                  ConvNdLayerChoice::CONTEST);
        EXPECT_EQ(directConvNdLayerChoice({40, 40, 32}, {3, 3}, ConvolutionSpatial3d{}, 1, 64, DataType::BF16, true, relu, /*input_gradient=*/false),
                  ConvNdLayerChoice::CUDNN);  // 32 inputs a group
    }
    {
        ScopedConvNdLayerKernelsForTests direct(ConvNdLayerKernels::DIRECT);
        EXPECT_EQ(directConvNdLayerChoice({40, 16}, {3}, kept, 4, 16, DataType::BF16, true, relu), ConvNdLayerChoice::DIRECT);
    }
    {
        ScopedConvNdLayerKernelsForTests mixed(ConvNdLayerKernels::MIXED);
        EXPECT_EQ(directConvNdLayerChoice({40, 16}, {3}, kept, 4, 16, DataType::BF16, true, relu), ConvNdLayerChoice::MIXED);
    }
}

// The direct stage against the cuDNN convolution of the same operands with the bias added and the activation applied
// after it: the same layout of x and of the filter, and the same values within the dtype's rounding.
TEST(DirectConvNdExpression, MatchesTheCudnnConvolutionWithItsBiasAndActivation) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(2138);

    const std::vector<Geometry> geometries = {
        {"3 x 3 kept", {3, 9, 11, 16}, {3, 3}, 1, 1, 1, 1},
        {"3 x 3 at stride 2", {2, 12, 13, 24}, {3, 3}, 2, 1, 1, 1},
        {"5 x 5 kept, odd channels", {2, 10, 9, 5}, {5, 5}, 1, 1, 2, 2},
        {"7 x 7 kept", {2, 14, 15, 8}, {7, 7}, 1, 1, 3, 3},
        {"3 x 3 at dilation 2", {2, 11, 12, 16}, {3, 3}, 1, 2, 2, 2},
        {"3 x 3 without padding", {2, 9, 10, 16}, {3, 3}, 1, 1, 0, 0},
        // In parts: window kernels of some of the filter's taps each, their sums between them in y (FP32) or in the
        // stage's scratch (BF16).
        {"11 x 11 kept (two kernels)", {2, 13, 14, 8}, {11, 11}, 1, 1, 5, 5},
        {"5 x 5 x 5 kept (three kernels)", {2, 6, 8, 9, 8}, {5, 5, 5}, 1, 1, 2, 2},
        // Few taps, which a dilation keeps from one thread: three kernels of a row of taps each.
        {"3 x 3 at dilation 9 (three kernels)", {2, 20, 21, 8}, {3, 3}, 1, 9, 9, 9},
        {"3 x 3 x 3 kept", {2, 5, 7, 8, 16}, {3, 3, 3}, 1, 1, 1, 1},
        {"3 x 3 x 3 at stride 2", {2, 6, 8, 9, 8}, {3, 3, 3}, 2, 1, 1, 1},
        // Groups of several channels: the filter [K, taps..., C / groups], a thread an output channel with its group's
        // inputs. 8 and 16 a group, and 5 x 5 at 4, are window kernels of the filter's parts.
        {"3 x 3 kept, 2 a group", {2, 9, 11, 16}, {3, 3}, 1, 1, 1, 1, 2},
        {"3 x 3 kept, 4 a group", {2, 9, 11, 16}, {3, 3}, 1, 1, 1, 1, 4},
        {"3 x 3 kept, 8 a group", {2, 9, 11, 16}, {3, 3}, 1, 1, 1, 1, 8},
        {"3 x 3 kept, 16 a group", {2, 7, 9, 32}, {3, 3}, 1, 1, 1, 1, 16},
        {"3 x 3 at stride 2, 4 a group", {2, 12, 13, 16}, {3, 3}, 2, 1, 1, 1, 4},
        {"3 x 3 at stride 2, 2 in 3 out a group", {2, 12, 13, 8}, {3, 3}, 2, 1, 1, 1, 2, 12},
        {"3 x 3 kept, 1 in 2 out a group", {2, 9, 11, 8}, {3, 3}, 1, 1, 1, 1, 1, 16},
        {"3 x 3 at stride 2, 3 channels to 32 (a stem)", {2, 12, 13, 3}, {3, 3}, 2, 1, 1, 1, 3, 32},
        {"5 x 5 kept, 4 a group", {2, 10, 9, 8}, {5, 5}, 1, 1, 2, 2, 4},
        {"3 x 3 x 3 kept, 4 a group", {2, 5, 7, 8, 16}, {3, 3, 3}, 1, 1, 1, 1, 4},
        {"3 x 3 x 3 at stride 2, 4 a group", {2, 6, 8, 9, 8}, {3, 3, 3}, 2, 1, 1, 1, 4},
        // Rank 1: a sequence, against cuDNN's conv1d.
        {"rank 1: 3 taps kept, 4 a group", {2, 40, 16}, {3}, 1, 1, 1, 1, 4},
        {"rank 1: 5 taps at stride 2, 8 a group", {2, 41, 16}, {5}, 2, 1, 2, 2, 8},
        {"rank 1: 3 taps kept, 16 a group", {2, 33, 32}, {3}, 1, 1, 1, 1, 16},
        {"rank 1: 3 taps at dilation 3, 2 in 3 out a group", {2, 40, 8}, {3}, 1, 3, 3, 3, 2, 12},
        {"rank 1: 3 taps, causal, 8 channels to 8 (dense)", {2, 40, 8}, {3}, 1, 1, 2, 0, 8},
    };
    for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
        for (const Geometry& g : geometries) {
            for (const Activation& activation : activations()) {
                for (const bool with_bias : {true, false}) {
                    // Every activation and no bias once (FP32, the first geometry); elsewhere ReLU with a bias.
                    const bool everything = dtype == DataType::FP32 && &g == &geometries.front();
                    if (!everything && (activation.name != "relu" || !with_bias)) continue;
                    SCOPED_TRACE(g.name + " " + TensorDescriptor::getElementTypeName(dtype) + " " + activation.name + (with_bias ? " bias" : ""));
                    const size_t rank = g.kernel.size();
                    const uint64_t channels = g.outputChannels(), groups = g.groups();
                    const std::vector<uint64_t> filter_dims = g.filterDims();
                    uint64_t x_count = 1, filter_count = 1;
                    for (uint64_t dim : g.input) x_count *= dim;
                    for (uint64_t dim : filter_dims) filter_count *= dim;

                    const Expression x_expr = Expression::input("x");
                    const Expression w_expr = Expression::input("w");
                    std::optional<Expression> b_expr;
                    if (with_bias) b_expr = Expression::input("b");
                    std::optional<Expression> epilogue;
                    if (activation.apply) epilogue = activation.apply(Expression::input(kDirectConv1dEpilogueInput));

                    Expression direct = x_expr, reference = x_expr;
                    if (rank == 1) {
                        direct = Expression::directConvNd1d(x_expr, w_expr, b_expr, g.spatial1d(), groups, epilogue);
                        reference = Expression::conv1d(x_expr, w_expr, g.spatial1d(), std::nullopt, std::nullopt, groups);
                        if (with_bias) reference = reference + Expression::input("b").unsqueeze({0, 1});
                    } else if (rank == 2) {
                        const ConvolutionSpatial2d spatial = spatial2d(g.stride, g.dilation, g.pre, g.post, g.pre, g.post);
                        direct = Expression::directConv2d(x_expr, w_expr, b_expr, spatial, groups, epilogue);
                        reference = Expression::conv2d(x_expr, w_expr, spatial, std::nullopt, std::nullopt, groups);
                        if (with_bias) reference = reference + Expression::input("b").unsqueeze({0, 1, 2});
                    } else {
                        ConvolutionSpatial3d spatial = spatial3d(g.stride, g.pre, g.post);
                        spatial.dilation_d = spatial.dilation_h = spatial.dilation_w = g.dilation;
                        direct = Expression::directConv3d(x_expr, w_expr, b_expr, spatial, groups, epilogue);
                        reference = Expression::conv3d(x_expr, w_expr, spatial, std::nullopt, std::nullopt, groups);
                        if (with_bias) reference = reference + Expression::input("b").unsqueeze({0, 1, 2, 3});
                    }
                    if (activation.apply) reference = activation.apply(reference);
                    ASSERT_EQ(plannedKinds(direct), std::vector<PhysicalExecutionStage::Kind>{PhysicalExecutionStage::Kind::DirectConvNd});

                    std::unordered_map<std::string, Tensor> inputs = {{"x", toGpu(dtype, g.input, randomValues(x_count, rng), stream)},
                                                                      {"w", toGpu(dtype, filter_dims, randomValues(filter_count, rng), stream)}};
                    if (with_bias) inputs.emplace("b", toGpu(dtype, {channels}, randomValues(channels, rng), stream));

                    FusedEquation direct_equation = FusedEquation::compile(Expression::outputs({{"y", direct}}).physicalOutputs(), 0);
                    StampedExecutionPlan direct_plan = direct_equation.stamp(inputs, stream);
                    direct_plan.run();
                    FusedEquation reference_equation = FusedEquation::compile(Expression::outputs({{"y", reference}}).physicalOutputs(), 0);
                    StampedExecutionPlan reference_plan = reference_equation.stamp(inputs, stream);
                    reference_plan.run();
                    stream.synchronize();

                    const Tensor got_tensor = direct_plan.output("y");
                    const Tensor want_tensor = reference_plan.output("y");
                    ASSERT_EQ(got_tensor.getDataType(), dtype);
                    ASSERT_EQ(got_tensor.getDimensions(), want_tensor.getDimensions());
                    const std::vector<float> got = fromGpu(got_tensor, stream);
                    const std::vector<float> want = fromGpu(want_tensor, stream);
                    ASSERT_EQ(got.size(), want.size());
                    // cuDNN sums in its own order and, in BF16, rounds the convolution before the bias and the
                    // activation; the direct kernel rounds once, after them.
                    const float rtol = dtype == DataType::FP32 ? 2.0e-4F : 4.0e-2F;
                    const float atol = dtype == DataType::FP32 ? 2.0e-4F : 6.0e-2F;
                    size_t failures = 0;
                    for (size_t i = 0; i < got.size(); ++i) {
                        if (!(std::fabs(got[i] - want[i]) <= atol + rtol * std::fabs(want[i]))) {
                            if (failures++ < 8) ADD_FAILURE() << "element " << i << ": direct " << got[i] << ", cuDNN " << want[i];
                        }
                    }
                    EXPECT_EQ(failures, 0U);
                }
            }
        }
    }
}

// A constant bias of zero (no bias operand) and an output dtype other than the input's.
TEST(DirectConvNdExpression, WritesTheOutputDtypeItIsAsked) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(2139);
    const std::vector<uint64_t> x_dims = {2, 8, 9, 16}, w_dims = {16, 3, 3, 1};
    const Expression y = Expression::directConv2d(Expression::input("x"), Expression::input("w"), std::nullopt, spatial2d(1, 1, 1, 1, 1, 1), 16,
                                                  std::nullopt, DataType::FP32);
    std::unordered_map<std::string, Tensor> inputs = {{"x", toGpu(DataType::BF16, x_dims, randomValues(2 * 8 * 9 * 16, rng), stream)},
                                                      {"w", toGpu(DataType::BF16, w_dims, randomValues(16 * 9, rng), stream)}};
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp(inputs, stream);
    plan.run();
    stream.synchronize();
    const Tensor output = plan.output("y");
    EXPECT_EQ(output.getDataType(), DataType::FP32);
    EXPECT_EQ(output.getDimensions(), x_dims);
    // The sums of BF16 values in FP32, not rounded to BF16: the centre element of a filter of ones is its window's sum.
    const std::vector<float> got = fromGpu(output, stream);
    bool any_not_bf16 = false;
    for (float value : got) any_not_bf16 = any_not_bf16 || __bfloat162float(__float2bfloat16(value)) != value;
    EXPECT_TRUE(any_not_bf16);
}

// The routes of one convolution are one stage, and the whole backward: it reads x, the filter, dY and the bias, and
// compiles to the forward as it ran and the gradients asked for.
TEST(DirectConvNdExpression, GradientsAreOneStageWithEveryRoute) {
    const Expression gelu = Expression::input(kDirectConv1dEpilogueInput).gelu();
    const Geometry strided = {"3 x 3 at stride 2", {2, 12, 13, 8}, {3, 3}, 2, 1, 1, 1};
    PhysicalOutputs forward = Expression::outputs({{"y", strided.direct(true, gelu)}}).physicalOutputs();
    resolveOutputsDTypesInPlace(forward, std::vector<DataType>(forward.expr->numInputs(), DataType::FP32));
    const std::unordered_map<std::string, std::vector<uint64_t>> dims = {{"x", strided.input}, {"w", strided.filterDims()}, {"b", {8}}};

    struct Asked {
        std::vector<std::string> wrt;
        bool dx, dw, dbias;
    };
    const std::vector<Asked> asked = {
        {{"x", "w", "b"}, true, true, true}, {{"w"}, false, true, false}, {{"x", "b"}, true, false, true}, {{"x"}, true, false, false}};
    for (const Asked& a : asked) {
        SCOPED_TRACE("with respect to " + std::to_string(a.wrt.size()) + " of x, w and b, the first " + a.wrt.front());
        const std::vector<PhysicalExecutionStage> stages = backwardStages(forward, a.wrt, dims);
        ASSERT_EQ(stages.size(), 1U);
        const PhysicalExecutionStage& stage = stages.front();
        ASSERT_EQ(executionStageKindName(stage.kind), "DirectConvNdBackward");
        EXPECT_EQ(stage.outputs.size(), a.wrt.size());
        EXPECT_EQ(stage.input_value_ids.size(), 4U);  // x, the filter, dY and the bias, whatever is asked for
        const std::shared_ptr<CompiledDirectConvNdBackward> compiled = compileDirectConvNdBackwardStage(stage.expr);
        EXPECT_EQ(compiled->input_gradient, a.dx);
        EXPECT_EQ(compiled->filter_gradient, a.dw);
        EXPECT_EQ(compiled->bias_gradient, a.dbias);
        EXPECT_TRUE(compiled->hasDerivative());
        EXPECT_TRUE(compiled->forward.hasBiasTensor());
        EXPECT_EQ(compiled->forward.spatial.stride_h, 2);
        // The kernel reduces dBias only where it is asked for.
        EXPECT_EQ(compiled->forward.epilogue.bias_operand >= 0, a.dbias);
        const std::vector<std::vector<uint64_t>> input_dims = {strided.input, strided.filterDims(), strided.outputDims(), {8}};
        if (a.dx) EXPECT_EQ(compiled->outputDimsFor(ExprOp::DIRECT_CONVND_BACKWARD_X, input_dims), strided.input);
        if (a.dw) EXPECT_EQ(compiled->outputDimsFor(ExprOp::DIRECT_CONVND_BACKWARD_FILTER, input_dims), strided.filterDims());
        if (a.dbias) EXPECT_EQ(compiled->outputDimsFor(ExprOp::DIRECT_CONVND_BACKWARD_BIAS, input_dims), std::vector<uint64_t>{8});
    }

    // Rank 3, no bias and no activation: three inputs, and dZ is dY.
    const Geometry volume = {"3 x 3 x 3 kept", {2, 5, 6, 7, 8}, {3, 3, 3}, 1, 1, 1, 1};
    PhysicalOutputs plain = Expression::outputs({{"y", volume.direct(false, std::nullopt)}}).physicalOutputs();
    resolveOutputsDTypesInPlace(plain, std::vector<DataType>(plain.expr->numInputs(), DataType::FP32));
    const std::vector<PhysicalExecutionStage> plain_stages =
        backwardStages(plain, {"x", "w"}, {{"x", volume.input}, {"w", volume.filterDims()}});
    ASSERT_EQ(plain_stages.size(), 1U);
    ASSERT_EQ(executionStageKindName(plain_stages.front().kind), "DirectConvNdBackward");
    EXPECT_EQ(plain_stages.front().outputs.size(), 2U);
    EXPECT_EQ(plain_stages.front().input_value_ids.size(), 3U);
    const std::shared_ptr<CompiledDirectConvNdBackward> plain_compiled = compileDirectConvNdBackwardStage(plain_stages.front().expr);
    EXPECT_FALSE(plain_compiled->hasDerivative());
    EXPECT_FALSE(plain_compiled->forward.hasBiasTensor());
    EXPECT_TRUE(plain_compiled->input_gradient);
    EXPECT_TRUE(plain_compiled->filter_gradient);
    EXPECT_FALSE(plain_compiled->bias_gradient);
}

// What a backward stage gives the kernel stitcher: its kernel for the gradient of x alone, a window over dY that writes dX
// element by element, where that is one kernel and dZ is dY (host only).
TEST(DirectConvNdExpression, OfItsGradientsTheStageGivesUpThatOfX) {
    const auto fusionOf = [](const Geometry& geometry, const std::optional<Expression>& epilogue, const std::vector<std::string>& wrt, std::optional<size_t>& only) {
        PhysicalOutputs forward = Expression::outputs({{"y", geometry.direct(true, epilogue)}}).physicalOutputs();
        resolveOutputsDTypesInPlace(forward, std::vector<DataType>(forward.expr->numInputs(), DataType::BF16));
        const uint64_t channels = geometry.outputChannels();
        const std::vector<PhysicalExecutionStage> stages =
            backwardStages(forward, wrt, {{"x", geometry.input}, {"w", geometry.filterDims()}, {"b", {channels}}}, DataType::BF16);
        EXPECT_EQ(stages.size(), 1U);
        const std::shared_ptr<CompiledDirectConvNdBackward> payload = compileDirectConvNdBackwardStage(stages.front().expr);
        const CompiledExecutionStage stage(stages.front().expr, payload, stages.front().input_value_ids, stages.front().outputs);
        only = payload->onlyFusedOutput(stage);
        const std::vector<std::vector<uint64_t>> dims = {geometry.input, geometry.filterDims(), geometry.outputDims(), {channels}};
        std::vector<StageFusionTensor> inputs, outputs;
        for (size_t i = 0; i < stage.input_value_ids.size(); ++i) inputs.push_back({std::vector<std::string>{"x", "w", "dy", "b"}.at(i), DataType::BF16, dims.at(i)});
        for (const CompiledStageOutput& output : stage.outputs) {
            const ExprOp route = stage.expr.nodes[output.local_node_idx].op;
            outputs.push_back({route == ExprOp::DIRECT_CONVND_BACKWARD_X ? "dx" : route == ExprOp::DIRECT_CONVND_BACKWARD_FILTER ? "dw" : "db", DataType::BF16, payload->outputDimsFor(route, dims)});
        }
        if (only.has_value()) {
            EXPECT_EQ(outputs.at(*only).tensor, "dx");
        }
        return payload->stageFusion(stage, inputs, outputs);
    };
    const Geometry kept = {"3 x 3 kept", {2, 12, 13, 8}, {3, 3}, 1, 1, 1, 1};
    const Geometry volume = {"3 x 3 x 3 kept", {2, 5, 6, 7, 8}, {3, 3, 3}, 1, 1, 1, 1};
    std::optional<size_t> only;
    for (const Geometry& geometry : {kept, volume}) {
        for (const std::vector<std::string>& wrt : {std::vector<std::string>{"x", "w", "b"}, std::vector<std::string>{"x"}}) {
            const StageFusion fusion = fusionOf(geometry, std::nullopt, wrt, only);
            EXPECT_EQ(only.has_value(), wrt.size() > 1) << geometry.name;  // alone it is the whole stage
            ASSERT_TRUE(fusion.fusable()) << geometry.name << ": " << fusion.why_not;
            ASSERT_EQ(fusion.kernels.size(), 1U);
            const KernelStitcher::KernelSource& kernel = fusion.kernels.front().source;
            EXPECT_TRUE(kernel.sensitive);
            std::map<std::string, KernelStitcher::PortAccess> read;
            for (const KernelStitcher::KernelPort& port : kernel.inputs) read.emplace(port.tensor, port.access);
            EXPECT_EQ(read, (std::map<std::string, KernelStitcher::PortAccess>{{"dy", KernelStitcher::PortAccess::Other}, {"w", KernelStitcher::PortAccess::Other}}));
            ASSERT_EQ(kernel.outputs.size(), 1U);
            EXPECT_EQ(kernel.outputs.front().tensor, "dx");
            EXPECT_EQ(kernel.outputs.front().access, KernelStitcher::PortAccess::Elementwise);
        }
    }
    EXPECT_FALSE(fusionOf(kept, std::nullopt, {"w", "b"}, only).fusable());  // no gradient of x
    EXPECT_FALSE(only.has_value());
    EXPECT_FALSE(fusionOf(kept, Expression::input(kDirectConv1dEpilogueInput).gelu(), {"x", "w"}, only).fusable());  // dZ is made in the stage
}

// Where the pre-activation would be kernels of its own, the routes have a value the forward stored and the gradient
// kernel takes the epilogue's derivative there: the forward's result where that gives it (ReLU), else the sums the
// forward's kernel kept beside it (GELU). A value the backward asks of the real forward, and its stage's last input
// (host only). Elsewhere the routes are as they were, and the backward asks nothing of the forward.
TEST(DirectConvNdExpression, GradientsTakeTheDerivativeAtTheResultWhereZWouldBeKernelsOfItsOwn) {
    const Expression relu = Expression::input(kDirectConv1dEpilogueInput).max(Expression(0.0));
    const Expression gelu = Expression::input(kDirectConv1dEpilogueInput).gelu();
    const Geometry nine = {"9 x 9 kept", {2, 12, 13, 8}, {9, 9}, 1, 1, 4, 4};
    const Geometry three = {"3 x 3 kept", {2, 12, 13, 8}, {3, 3}, 1, 1, 1, 1};
    struct Asked {
        std::string name;
        Geometry geometry;
        Expression epilogue;
        bool with_bias;
        std::vector<std::string> wrt;
        bool reads_result;
        bool reads_kept_sums = false;  // the sums the forward kept, where its result gives no derivative
    };
    const std::vector<Asked> asked = {
        {"9 x 9 with ReLU, every gradient", nine, relu, true, {"x", "w", "b"}, true},
        {"9 x 9 with ReLU, dW alone and no bias", nine, relu, false, {"w"}, true},
        {"9 x 9 with ReLU, dX alone (no sums: dZ from x)", nine, relu, true, {"x"}, false},
        {"9 x 9 with GELU (its result does not give its derivative: the kept sums)", nine, gelu, true, {"x", "w", "b"}, false, true},
        {"9 x 9 with GELU, dW alone and no bias", nine, gelu, false, {"w"}, false, true},
        {"9 x 9 with GELU, dX alone (no sums: dZ from x)", nine, gelu, true, {"x"}, false, false},
        {"3 x 3 with ReLU (one kernel at the pre-activation)", three, relu, true, {"x", "w", "b"}, false},
        {"3 x 3 with GELU (one kernel at the pre-activation)", three, gelu, true, {"x", "w", "b"}, false, false},
    };
    for (const Asked& a : asked) {
        SCOPED_TRACE(a.name);
        EXPECT_EQ(backwardReadsResult(a.geometry, a.with_bias, a.epilogue, DataType::FP32, a.wrt), a.reads_result);
        EXPECT_EQ(backwardReadsKeptSums(a.geometry, a.with_bias, a.epilogue, DataType::FP32, a.wrt), a.reads_kept_sums);
        const bool reads_stored = a.reads_result || a.reads_kept_sums;
        PhysicalOutputs forward = Expression::outputs({{"y", a.geometry.direct(a.with_bias, a.epilogue)}}).physicalOutputs();
        resolveOutputsDTypesInPlace(forward, std::vector<DataType>(forward.expr->numInputs(), DataType::FP32));
        std::unordered_map<std::string, std::vector<uint64_t>> dims = {{"x", a.geometry.input}, {"w", a.geometry.filterDims()}};
        if (a.with_bias) dims["b"] = {a.geometry.outputChannels()};
        BackwardBuildResult built =
            buildBackwardOutputsWithForwardValueRequirements(forward, a.wrt, std::unordered_map<std::string, std::string>{{"y", "dy"}},
                                                             std::unordered_map<std::string, DataType>{{"y", DataType::FP32}}, dims);
        // What the backward asks of the real forward: the convolution's own output, its pre-activation, or nothing.
        ASSERT_EQ(built.forward_value_requirements.size(), reads_stored ? 1U : 0U);
        if (reads_stored) {
            const ForwardValueRequirement& requirement = built.forward_value_requirements.front();
            EXPECT_EQ(requirement.kind, a.reads_result ? ForwardValueRequirementKind::NodeOutput : ForwardValueRequirementKind::Preactivation);
            ASSERT_LT(requirement.forward_node_index, forward.expr->nodes.size());
            EXPECT_EQ(forward.expr->nodes[requirement.forward_node_index].op, ExprOp::DIRECT_CONVND);
        }
        // The routes say which of the two their stored value is.
        for (const ExprNode& node : built.outputs.expr->nodes) {
            if (!isDirectConvNdBackwardOp(node.op)) continue;
            EXPECT_EQ(node.beta_node != UINT32_MAX, reads_stored);
            EXPECT_EQ(node.direct_conv1d_fold_preactivation, a.reads_kept_sums);
            EXPECT_EQ(node.direct_conv1d_fold_preactivation_node, UINT32_MAX);
        }
        resolveOutputsDTypesInPlace(built.outputs, std::vector<DataType>(built.outputs.expr->numInputs(), DataType::FP32));
        const std::vector<PhysicalExecutionStage> stages = planStagesForTest(built.outputs);
        // The convolution's routes are one stage, with the result or without.
        ASSERT_EQ(stages.size(), 1U);
        const PhysicalExecutionStage& backward = stages[0];
        EXPECT_EQ(executionStageKindName(backward.kind), "DirectConvNdBackward");
        EXPECT_EQ(backward.outputs.size(), a.wrt.size());
        const std::shared_ptr<CompiledDirectConvNdBackward> compiled = compileDirectConvNdBackwardStage(backward.expr);
        EXPECT_EQ(compiled->reads_result, reads_stored);
        EXPECT_EQ(compiled->at_kept_sums, a.reads_kept_sums);
        // The forward as a gradient's keeps nothing, whatever its routes read.
        EXPECT_FALSE(compiled->forward.keep_preactivation);
        EXPECT_EQ(backward.input_value_ids.size(), 3U + (a.with_bias ? 1U : 0U) + (reads_stored ? 1U : 0U));
        EXPECT_EQ(compiled->stageInputCount(), backward.input_value_ids.size());
        // The stored value is the last input, after the bias: the gradients' dims are read past it.
        std::vector<std::vector<uint64_t>> input_dims = {a.geometry.input, a.geometry.filterDims(), a.geometry.outputDims()};
        if (a.with_bias) input_dims.push_back({a.geometry.outputChannels()});
        if (reads_stored) input_dims.push_back(a.geometry.outputDims());
        if (compiled->filter_gradient) {
            EXPECT_EQ(compiled->outputDimsFor(ExprOp::DIRECT_CONVND_BACKWARD_FILTER, input_dims), a.geometry.filterDims());
        }
        if (compiled->input_gradient) EXPECT_EQ(compiled->outputDimsFor(ExprOp::DIRECT_CONVND_BACKWARD_X, input_dims), a.geometry.input);
    }
    // A convolution whose value is computed another way has no stage of its own to keep the sums: its backward takes
    // GELU's derivative at a pre-activation it sums again, as before.
    {
        const Expression x = Expression::input("x"), w = Expression::input("w"), b = Expression::input("b");
        const ConvolutionSpatial2d spatial = spatial2d(nine.stride, nine.dilation, nine.pre, nine.post, nine.pre, nine.post);
        Expression library = Expression::conv2d(x, w, spatial, std::nullopt, DataType::FP32, nine.groups()) + b.unsqueeze({0, 1, 2});
        library = library.gelu().withOutputDType(DataType::FP32);
        PhysicalOutputs elsewhere =
            Expression::outputs({{"y", Expression::directConv2d(x, w, b, spatial, nine.groups(), gelu, DataType::FP32, library)}}).physicalOutputs();
        resolveOutputsDTypesInPlace(elsewhere, std::vector<DataType>(elsewhere.expr->numInputs(), DataType::FP32));
        size_t convolutions = 0;
        for (const ExprNode& node : elsewhere.expr->nodes) {
            if (node.op != ExprOp::DIRECT_CONVND) continue;
            ++convolutions;
            EXPECT_NE(node.beta_node, UINT32_MAX);
            EXPECT_FALSE(directConvNdBackwardReadsKeptSums(node, nine.input, nine.filterDims(), DataType::FP32, DataType::FP32,
                                                           DirectConv1dBias(DataType::FP32), true, true, true));
        }
        EXPECT_EQ(convolutions, 1U);
    }
    // The forward compiled to retain the sums (as FusedEquation marks its node): its stage keeps them, for the node of
    // the forward expression named; unmarked it keeps none. The compiled stage's spec is the forward's either way: the
    // stamped stage adds the sums to its own kernel's.
    {
        PhysicalOutputs forward = Expression::outputs({{"y", nine.direct(true, gelu)}}).physicalOutputs();
        resolveOutputsDTypesInPlace(forward, std::vector<DataType>(forward.expr->numInputs(), DataType::FP32));
        for (const bool keep : {false, true}) {
            SCOPED_TRACE(keep ? "kept" : "not kept");
            PhysicalOutputs marked = forward;
            marked.expr = std::make_shared<PhysicalExpression>(*forward.expr);
            uint32_t node_idx = UINT32_MAX;
            for (uint32_t i = 0; i < marked.expr->nodes.size(); ++i) {
                if (marked.expr->nodes[i].op == ExprOp::DIRECT_CONVND) node_idx = i;
            }
            ASSERT_NE(node_idx, UINT32_MAX);
            if (keep) {
                marked.expr->nodes[node_idx].direct_conv1d_fold_preactivation = true;
                marked.expr->nodes[node_idx].direct_conv1d_fold_preactivation_node = node_idx;
            }
            const std::vector<PhysicalExecutionStage> stages = planStagesForTest(marked);
            ASSERT_EQ(stages.size(), 1U);
            EXPECT_EQ(executionStageKindName(stages[0].kind), "DirectConvNd");
            const std::shared_ptr<CompiledDirectConvNd> compiled = compileDirectConvNdStage(stages[0].expr);
            EXPECT_EQ(compiled->keep_preactivation, keep);
            EXPECT_EQ(compiled->preactivation_node, keep ? node_idx : UINT32_MAX);
            EXPECT_FALSE(compiled->forwardSpec(nine.input, nine.filterDims()).kept_sums.has_value());
        }
    }
    // The stored value is an operand the N-d routes read (their beta), as a definition's validation asks of every operand set.
    for (const ExprOp route : {ExprOp::DIRECT_CONVND_BACKWARD_X, ExprOp::DIRECT_CONVND_BACKWARD_FILTER, ExprOp::DIRECT_CONVND_BACKWARD_BIAS}) {
        EXPECT_EQ(exprOperandRole(route, LogicalDependencyKind::Beta), ExprOperandRole::Value);
    }
    EXPECT_EQ(exprOperandRole(ExprOp::DIRECT_CONV1D_BACKWARD_FILTER, LogicalDependencyKind::Beta), ExprOperandRole::None);
}

// What the gradient kernels hold: every gradient of the filters a thread holds, in one walk or (9 x 9 with an
// activation) two; the filters no one thread holds, in parts (Z for dZ and the sums, each a run of the taps of the
// axis the filter is cut on), a row or plane of taps no thread holds among them (1 x 100, 3 x 9 x 9); not the
// gradient of x of a strided filter with a class of taps no thread holds.
TEST(DirectConvNdExpression, WhatTheGradientKernelsCover) {
    const DirectConvNd::Epilogue none = DirectConvNd::Epilogue::none();
    const auto relu = [](DataType dtype) {
        return directConv1dKernelEpilogue(Expression::input(kDirectConv1dEpilogueInput).max(Expression(0.0)), DirectConv1dBias{dtype});
    };
    const auto spatialOf = [](const Geometry& g) {
        ConvolutionSpatial3d spatial;
        if (g.kernel.size() == 3) {
            spatial = spatial3d(g.stride, g.pre, g.post);
            spatial.dilation_d = g.dilation;
        } else {
            spatial.stride_h = spatial.stride_w = g.stride;
            spatial.pre_padding_h = spatial.pre_padding_w = g.pre;
            spatial.post_padding_h = spatial.post_padding_w = g.post;
        }
        spatial.dilation_h = spatial.dilation_w = g.dilation;
        return spatial;
    };
    const auto covers = [&](const Geometry& g, DataType dtype, const DirectConvNd::Epilogue& epilogue, uint64_t groups) {
        return directConvNdBackwardCovers(g.input, g.filterDims(), spatialOf(g), groups, dtype, dtype, dtype, epilogue);
    };
    const std::vector<Geometry> held = {
        {"3 x 3 kept", {3, 9, 11, 16}, {3, 3}, 1, 1, 1, 1},        {"3 x 3 at stride 2", {2, 12, 13, 24}, {3, 3}, 2, 1, 1, 1},
        {"5 x 5 at stride 2", {2, 14, 15, 8}, {5, 5}, 2, 1, 2, 2}, {"7 x 7 kept", {2, 14, 15, 8}, {7, 7}, 1, 1, 3, 3},
        {"9 x 9 kept", {2, 12, 13, 8}, {9, 9}, 1, 1, 4, 4},        {"3 x 3 at dilation 2", {2, 11, 12, 16}, {3, 3}, 1, 2, 2, 2},
        {"3 x 3 x 3 kept", {2, 5, 7, 8, 16}, {3, 3, 3}, 1, 1, 1, 1}, {"3 x 3 x 3 at stride 2", {2, 6, 8, 9, 8}, {3, 3, 3}, 2, 1, 1, 1},
    };
    for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
        for (const Geometry& g : held) {
            SCOPED_TRACE(g.name + " " + TensorDescriptor::getElementTypeName(dtype));
            EXPECT_TRUE(covers(g, dtype, none, g.input.back()));
            EXPECT_TRUE(covers(g, dtype, relu(dtype), g.input.back()));
            EXPECT_FALSE(covers(g, dtype, none, 1));  // not the filter's groups
        }
    }
    // Groups of several channels: every gradient too, the input's at a stride among them. A stem's forward is covered
    // and its gradients' sums, but not its input's gradient at a stride (32 outputs a group are past a thread's).
    const std::vector<Geometry> grouped = {
        {"3 x 3 kept, 2 a group", {2, 9, 11, 16}, {3, 3}, 1, 1, 1, 1, 2},          {"3 x 3 kept, 8 a group", {2, 9, 11, 16}, {3, 3}, 1, 1, 1, 1, 8},
        {"3 x 3 kept, 16 a group", {2, 7, 9, 32}, {3, 3}, 1, 1, 1, 1, 16},         {"3 x 3 at stride 2, 4 a group", {2, 12, 13, 16}, {3, 3}, 2, 1, 1, 1, 4},
        {"3 x 3 at stride 2, 16 a group", {2, 12, 13, 32}, {3, 3}, 2, 1, 1, 1, 16}, {"3 x 3 at stride 2, 2 in 3 out", {2, 12, 13, 8}, {3, 3}, 2, 1, 1, 1, 2, 12},
        {"5 x 5 kept, 4 a group", {2, 10, 9, 8}, {5, 5}, 1, 1, 2, 2, 4},           {"3 x 3 x 3 at stride 2, 4 a group", {2, 6, 8, 9, 8}, {3, 3, 3}, 2, 1, 1, 1, 4},
        {"3 x 3 kept, 3 channels to 8 (dense)", {2, 9, 11, 3}, {3, 3}, 1, 1, 1, 1, 3, 8},
    };
    for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
        for (const Geometry& g : grouped) {
            SCOPED_TRACE(g.name + " " + TensorDescriptor::getElementTypeName(dtype));
            EXPECT_TRUE(directConvNdForwardCovers(g.input, g.filterDims(), spatialOf(g), g.groups(), dtype, dtype, dtype));
            EXPECT_TRUE(covers(g, dtype, none, g.groups()));
            EXPECT_TRUE(covers(g, dtype, relu(dtype), g.groups()));
        }
    }
    const Geometry stem = {"3 x 3 at stride 2, 3 channels to 32", {2, 12, 13, 3}, {3, 3}, 2, 1, 1, 1, 3, 32};
    EXPECT_TRUE(directConvNdForwardCovers(stem.input, stem.filterDims(), spatialOf(stem), 1, DataType::BF16, DataType::BF16, DataType::BF16));
    EXPECT_FALSE(covers(stem, DataType::BF16, relu(DataType::BF16), 1));
    // Of a layer whose input wants no gradient the kernels have the rest.
    const auto covers_parameters = [&](const Geometry& g, DataType dtype, const DirectConvNd::Epilogue& epilogue, uint64_t groups) {
        return directConvNdBackwardCovers(g.input, g.filterDims(), spatialOf(g), groups, dtype, dtype, dtype, epilogue, /*input_gradient=*/false);
    };
    for (const DataType dtype : {DataType::FP32, DataType::BF16, DataType::FP16}) {
        EXPECT_TRUE(covers_parameters(stem, dtype, none, 1));
        EXPECT_TRUE(covers_parameters(stem, dtype, relu(dtype), 1));
    }
    // No one thread holds these: the forward and its gradients are taken in parts.
    const Geometry eleven = {"11 x 11 kept", {2, 13, 14, 8}, {11, 11}, 1, 1, 5, 5};
    const Geometry eleven_strided = {"11 x 11 at stride 2", {2, 20, 22, 8}, {11, 11}, 2, 1, 5, 5};
    const Geometry five_cubed = {"5 x 5 x 5 kept", {2, 6, 8, 9, 8}, {5, 5, 5}, 1, 1, 2, 2};
    const Geometry twenty_one = {"21 x 21 kept", {2, 24, 25, 8}, {21, 21}, 1, 1, 10, 10};  // 441 taps, seven kernels
    // A row or a plane of these filters' taps is more than a thread holds: cut on their last and their middle axis.
    const Geometry long_row = {"1 x 100 without padding", {2, 4, 120, 8}, {1, 100}, 1, 1, 0, 0};
    const Geometry slab = {"3 x 9 x 9", {2, 6, 12, 12, 8}, {3, 9, 9}, 1, 1, 1, 1};
    for (const Geometry& g : {eleven, eleven_strided, five_cubed, twenty_one, long_row, slab}) {
        SCOPED_TRACE(g.name);
        EXPECT_TRUE(directConvNdForwardCovers(g.input, g.filterDims(), spatialOf(g), 8, DataType::BF16, DataType::BF16, DataType::BF16));
        EXPECT_TRUE(covers(g, DataType::BF16, none, 8));
        EXPECT_TRUE(covers(g, DataType::BF16, relu(DataType::BF16), 8));
        EXPECT_TRUE(covers(g, DataType::FP32, relu(DataType::FP32), 8));
    }
    // 21 x 21 at stride 2: the forward and the filter's gradients are in parts, but the gradient of x is a kernel a
    // class of dX's elements, and a class of this filter's taps (11 x 11) is more than a thread holds.
    const Geometry strided = {"21 x 21 at stride 2", {2, 24, 25, 8}, {21, 21}, 2, 1, 10, 10};
    EXPECT_TRUE(directConvNdForwardCovers(strided.input, strided.filterDims(), spatialOf(strided), 8, DataType::BF16, DataType::BF16, DataType::BF16));
    EXPECT_FALSE(covers(strided, DataType::BF16, none, 8));
    EXPECT_FALSE(covers(strided, DataType::BF16, relu(DataType::BF16), 8));
    EXPECT_TRUE(covers_parameters(strided, DataType::BF16, relu(DataType::BF16), 8));
    EXPECT_FALSE(covers(held.front(), DataType::UINT32, none, 16));  // not a value dtype
}

// dX, dW and dBias of the direct stage against the definition, on values every dtype holds exactly (so a ReLU's ties
// are ties in the kernel too).
TEST(DirectConvNdExpression, GradientsMatchTheDefinition) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(2143);

    struct Case {
        Geometry geometry;
        bool thorough;  // every activation, with a bias and without, in FP32; elsewhere ReLU with a bias
        bool without_bias_too = false;  // and ReLU without a bias: the result is then the stage's input after dY
    };
    const std::vector<Case> cases = {
        {{"3 x 3 kept", {3, 9, 11, 16}, {3, 3}, 1, 1, 1, 1}, true},
        {{"3 x 3 at stride 2", {2, 12, 13, 24}, {3, 3}, 2, 1, 1, 1}, true},
        {{"5 x 5 kept, odd channels", {2, 10, 9, 5}, {5, 5}, 1, 1, 2, 2}, false},
        {{"5 x 5 at stride 2", {2, 14, 15, 8}, {5, 5}, 2, 1, 2, 2}, false},
        {{"7 x 7 kept", {2, 14, 15, 8}, {7, 7}, 1, 1, 3, 3}, false},
        {{"9 x 9 kept (two walks with an activation)", {2, 12, 13, 8}, {9, 9}, 1, 1, 4, 4}, false, true},
        {{"11 x 11 kept (Z and the sums in two kernels each, dX in two)", {2, 13, 14, 8}, {11, 11}, 1, 1, 5, 5}, false},
        {{"11 x 11 at stride 2", {2, 20, 22, 8}, {11, 11}, 2, 1, 5, 5}, false},
        {{"5 x 5 x 5 kept (Z, the sums and dX in three kernels each)", {2, 6, 8, 9, 8}, {5, 5, 5}, 1, 1, 2, 2}, false},
        {{"3 x 3 at dilation 9 (Z, the sums and dX in three kernels each)", {2, 20, 21, 8}, {3, 3}, 1, 9, 9, 9}, false},
        {{"19 x 19 kept (361 taps, in parts)", {2, 20, 21, 8}, {19, 19}, 1, 1, 9, 9}, false},
        {{"3 x 3 at dilation 2", {2, 11, 12, 16}, {3, 3}, 1, 2, 2, 2}, false},
        {{"3 x 3 without padding", {2, 9, 10, 16}, {3, 3}, 1, 1, 0, 0}, false},
        {{"3 x 3 x 3 kept", {2, 5, 7, 8, 16}, {3, 3, 3}, 1, 1, 1, 1}, false},
        {{"3 x 3 x 3 at stride 2", {2, 6, 8, 9, 8}, {3, 3, 3}, 2, 1, 1, 1}, false},
        // Groups of several channels. 8 a group is thorough: with GELU its Z is the forward's kernels and dZ a kernel
        // after them, with ReLU the derivative is taken at the result. At a stride dX is the lattice's kernels.
        {{"3 x 3 kept, 2 a group", {2, 9, 11, 16}, {3, 3}, 1, 1, 1, 1, 2}, false},
        {{"3 x 3 kept, 4 a group", {2, 9, 11, 16}, {3, 3}, 1, 1, 1, 1, 4}, false},
        {{"3 x 3 kept, 8 a group", {2, 9, 11, 16}, {3, 3}, 1, 1, 1, 1, 8}, true},
        {{"3 x 3 kept, 16 a group", {2, 7, 9, 32}, {3, 3}, 1, 1, 1, 1, 16}, false, true},
        {{"3 x 3 at stride 2, 4 a group", {2, 12, 13, 16}, {3, 3}, 2, 1, 1, 1, 4}, false},
        {{"3 x 3 at stride 2, 16 a group", {2, 12, 13, 32}, {3, 3}, 2, 1, 1, 1, 16}, false},
        {{"3 x 3 at stride 2, 2 in 3 out a group", {2, 12, 13, 8}, {3, 3}, 2, 1, 1, 1, 2, 12}, false},
        {{"3 x 3 kept, 1 in 2 out a group", {2, 9, 11, 8}, {3, 3}, 1, 1, 1, 1, 1, 16}, false},
        {{"3 x 3 kept, 3 channels to 8 (dense)", {2, 9, 11, 3}, {3, 3}, 1, 1, 1, 1, 3, 8}, false},
        {{"5 x 5 kept, 4 a group", {2, 10, 9, 8}, {5, 5}, 1, 1, 2, 2, 4}, false},
        {{"3 x 3 x 3 kept, 4 a group", {2, 5, 7, 8, 16}, {3, 3, 3}, 1, 1, 1, 1, 4}, false},
        {{"3 x 3 x 3 at stride 2, 4 a group", {2, 6, 8, 9, 8}, {3, 3, 3}, 2, 1, 1, 1, 4}, false},
        // Rank 1: a sequence. 4 a group is thorough; at a stride dX is the lattice's kernels.
        {{"rank 1: 3 taps kept, 4 a group", {2, 40, 16}, {3}, 1, 1, 1, 1, 4}, true},
        {{"rank 1: 3 taps kept, 2 a group", {3, 37, 16}, {3}, 1, 1, 1, 1, 2}, false},
        {{"rank 1: 5 taps at stride 2, 8 a group", {2, 41, 16}, {5}, 2, 1, 2, 2, 8}, false},
        {{"rank 1: 3 taps kept, 16 a group", {2, 33, 32}, {3}, 1, 1, 1, 1, 16}, false, true},
        {{"rank 1: 3 taps at stride 2, 16 a group", {2, 40, 32}, {3}, 2, 1, 1, 1, 16}, false},
        {{"rank 1: 7 taps kept, 4 a group", {2, 50, 8}, {7}, 1, 1, 3, 3, 4}, false},
        {{"rank 1: 3 taps at dilation 3, 2 in 3 out a group", {2, 40, 8}, {3}, 1, 3, 3, 3, 2, 12}, false},
        {{"rank 1: 3 taps, causal, 8 channels to 8 (dense)", {2, 40, 8}, {3}, 1, 1, 2, 0, 8}, false},
        {{"rank 1: 4 taps at stride 2 and dilation 2 without padding, depthwise", {2, 37, 8}, {4}, 2, 2, 0, 0}, false},
    };
    for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
        for (const Case& c : cases) {
            const Geometry& g = c.geometry;
            for (const Activation& activation : activations()) {
                for (const bool with_bias : {true, false}) {
                    const bool everything = dtype == DataType::FP32 && c.thorough;
                    if (!everything && (activation.name != "relu" || (!with_bias && !c.without_bias_too))) continue;
                    SCOPED_TRACE(g.name + " " + TensorDescriptor::getElementTypeName(dtype) + " " + activation.name + (with_bias ? " bias" : ""));
                    const uint64_t channels = g.outputChannels();
                    const std::vector<uint64_t> filter_dims = g.filterDims(), output_dims = g.outputDims();
                    const std::vector<float> x = randomValues(countOf(g.input), rng);
                    const std::vector<float> filter = randomValues(countOf(filter_dims), rng);
                    const std::vector<float> bias = with_bias ? randomValues(channels, rng) : std::vector<float>{};
                    const std::vector<float> dy = randomValues(countOf(output_dims), rng);

                    std::optional<Expression> epilogue;
                    if (activation.apply) epilogue = activation.apply(Expression::input(kDirectConv1dEpilogueInput));
                    FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", g.direct(with_bias, epilogue)}}).physicalOutputs(), 0);
                    std::vector<std::string> wrt = {"x", "w"};
                    if (with_bias) wrt.push_back("b");
                    FusedEquation backward = forward.compileBackward(wrt, "dy");
                    // By the shapes, so not known to the equation before it is stamped.
                    EXPECT_FALSE(backward.requiresForwardExecutionForBackward());

                    std::unordered_map<std::string, Tensor> inputs = {{"x", toGpu(dtype, g.input, x, stream)},
                                                                      {"w", toGpu(dtype, filter_dims, filter, stream)},
                                                                      {"dy", toGpu(dtype, output_dims, dy, stream)}};
                    if (with_bias) inputs.emplace("b", toGpu(dtype, {channels}, bias, stream));
                    // 9 x 9 and larger, 5 x 5 x 5 and dilation 9 with ReLU take the derivative at the forward's result, and
                    // so do the groups whose gradient at the pre-activation is several kernels.
                    // With GELU those read the sums the forward kept, where its result gives no derivative.
                    const bool reads_result = backwardReadsResult(g, with_bias, epilogue, dtype, wrt);
                    const bool reads_kept_sums = backwardReadsKeptSums(g, with_bias, epilogue, dtype, wrt);
                    EXPECT_FALSE(reads_result && reads_kept_sums);
                    if (activation.name == "gelu") {
                        // The one rule: where ReLU's result is read, GELU's kept sums are.
                        const std::optional<Expression> relu_epilogue = Expression::input(kDirectConv1dEpilogueInput).max(Expression(0.0));
                        EXPECT_EQ(reads_kept_sums, backwardReadsResult(g, with_bias, relu_epilogue, dtype, wrt));
                    }
                    StampedBackward stamped = stampBackward(backward, inputs, stream, reads_result, reads_kept_sums);
                    StampedExecutionPlan& plan = stamped.plan;
                    EXPECT_EQ(countNamed(plan.stageKindNames(), "DirectConvNdBackward"), 1U);
                    plan.run();
                    stream.synchronize();

                    const Gradients expected =
                        backwardReference(g, x, filter, bias, dy, dtype, derivativeTaken(activation, reads_result), reads_kept_sums);
                    // dW and dBias: a term an output of a channel, of about 0.25.
                    const float scale = static_cast<float>(countOf(output_dims) / channels) * 0.25F;
                    const Tensor dx = plan.output("x_grad");
                    EXPECT_EQ(dx.getDimensions(), g.input);
                    EXPECT_EQ(plan.output("w_grad").getDimensions(), filter_dims);
                    expectNear(fromGpu(dx, stream), expected.dx, dtype, 1.0F, "dX");
                    expectNear(fromGpu(plan.output("w_grad"), stream), expected.dw, dtype, scale, "dW");
                    if (with_bias) expectNear(fromGpu(plan.output("b_grad"), stream), expected.db, dtype, scale, "dBias");
                }
            }
        }
    }
}

// A gradient asked for alone is the same gradient, and a second run of a plan writes the same bits. Alone, dX of a
// convolution without an activation is dX's kernels on dY and no gradient kernel; dBias is the finish's with a dW
// nobody reads; and dW or dBias of 9 x 9 with ReLU takes the derivative at the forward's result, where dX alone
// reads nothing of the forward.
TEST(DirectConvNdExpression, OneGradientAloneAndRepeatedRunsAreBitwiseEqual) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(21431);
    struct Case {
        Geometry geometry;
        std::string activation;
    };
    const std::vector<Case> cases = {
        {{"3 x 3 at stride 2", {4, 12, 13, 24}, {3, 3}, 2, 1, 1, 1}, "gelu"},
        {{"3 x 3 kept", {3, 9, 11, 16}, {3, 3}, 1, 1, 1, 1}, "none"},
        {{"9 x 9 kept", {2, 12, 13, 8}, {9, 9}, 1, 1, 4, 4}, "relu"},
        {{"3 x 3 x 3 kept", {2, 5, 7, 8, 16}, {3, 3, 3}, 1, 1, 1, 1}, "relu"},
    };
    for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
        for (const Case& c : cases) {
            const Geometry& g = c.geometry;
            const std::vector<Activation> all = activations();
            const auto found = std::find_if(all.begin(), all.end(), [&](const Activation& a) { return a.name == c.activation; });
            ASSERT_TRUE(found != all.end());
            const Activation& activation = *found;
            const uint64_t channels = g.outputChannels();
            const std::vector<uint64_t> filter_dims = g.filterDims(), output_dims = g.outputDims();
            const std::vector<float> x = randomValues(countOf(g.input), rng), filter = randomValues(countOf(filter_dims), rng),
                                     bias = randomValues(channels, rng), dy = randomValues(countOf(output_dims), rng);
            std::optional<Expression> epilogue;
            if (activation.apply) epilogue = activation.apply(Expression::input(kDirectConv1dEpilogueInput));
            FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", g.direct(true, epilogue)}}).physicalOutputs(), 0);
            const std::unordered_map<std::string, Tensor> inputs = {{"x", toGpu(dtype, g.input, x, stream)},
                                                                    {"w", toGpu(dtype, filter_dims, filter, stream)},
                                                                    {"b", toGpu(dtype, {channels}, bias, stream)},
                                                                    {"dy", toGpu(dtype, output_dims, dy, stream)}};
            const float scale = static_cast<float>(countOf(output_dims) / channels) * 0.25F;
            for (const std::string& only : {std::string("x"), std::string("w"), std::string("b")}) {
                SCOPED_TRACE(g.name + " " + TensorDescriptor::getElementTypeName(dtype) + " " + activation.name + ", " + only + " alone");
                const bool reads_result = backwardReadsResult(g, true, epilogue, dtype, {only});
                EXPECT_EQ(reads_result, g.kernel[0] == 9 && only != "x");
                // One kernel takes GELU's 3 x 3 at the pre-activation: no sums are kept for it.
                EXPECT_FALSE(backwardReadsKeptSums(g, true, epilogue, dtype, {only}));
                // By the gradient asked for: 9 x 9's dX alone takes ReLU's derivative at the pre-activation.
                const Gradients expected = backwardReference(g, x, filter, bias, dy, dtype, derivativeTaken(activation, reads_result));
                StampedBackward stamped = stampBackward(forward.compileBackward({only}, "dy"), inputs, stream, reads_result);
                StampedExecutionPlan& plan = stamped.plan;
                EXPECT_EQ(countNamed(plan.stageKindNames(), "DirectConvNdBackward"), 1U);
                plan.run();
                stream.synchronize();
                const std::vector<float> first = fromGpu(plan.output(only + "_grad"), stream);
                expectNear(first, only == "x" ? expected.dx : only == "w" ? expected.dw : expected.db, dtype, only == "x" ? 1.0F : scale, "gradient");
                plan.run();
                stream.synchronize();
                const std::vector<float> second = fromGpu(plan.output(only + "_grad"), stream);
                ASSERT_EQ(first.size(), second.size());
                EXPECT_EQ(std::memcmp(first.data(), second.data(), first.size() * sizeof(float)), 0) << "not bitwise reproducible";
            }
        }
    }
}

// ReLU6's, hard tanh's and ELU's results give their derivatives too: where several kernels would sum the pre-activation
// again, the gradients are taken at the result, as it is stored, and no sums are kept for them. The expected derivative is of
// the stored result: at a bound (which a value near it may round to) it is 0. A hard tanh whose bounds no 16-bit dtype holds
// keeps its sums.
TEST(DirectConvNdExpression, BoundedAndExponentialActivationsAreTakenAtTheResult) {
    const Geometry g = {"9 x 9 kept", {2, 12, 13, 8}, {9, 9}, 1, 1, 4, 4};
    const std::vector<std::string> wrt = {"x", "w", "b"};
    const Expression z = Expression::input(kDirectConv1dEpilogueInput);
    EXPECT_FALSE(backwardReadsResult(g, true, z.hardTanh(-0.3, 0.7), DataType::BF16, wrt));
    EXPECT_TRUE(backwardReadsKeptSums(g, true, z.hardTanh(-0.3, 0.7), DataType::BF16, wrt));

    REQUIRE_CUDA_DEVICE();
    struct AtResult {
        std::string name;
        Expression epilogue;
        std::function<double(double)> value, derivative;  // of the pre-activation; at the result
    };
    const std::vector<AtResult> activations_at_result = {
        {"relu6", z.relu6(), [](double v) { return std::min(6.0, std::max(0.0, v)); }, [](double y) { return y > 0.0 && y < 6.0 ? 1.0 : 0.0; }},
        {"hard tanh", z.hardTanh(), [](double v) { return std::min(1.0, std::max(-1.0, v)); }, [](double y) { return y > -1.0 && y < 1.0 ? 1.0 : 0.0; }},
        {"elu", z.elu(), [](double v) { return v > 0.0 ? v : std::expm1(v); }, [](double y) { return y > 0.0 ? 1.0 : y + 1.0; }},
    };
    Stream stream(0);
    std::mt19937 rng(24351);
    const uint64_t channels = g.outputChannels();
    const std::vector<uint64_t> filter_dims = g.filterDims(), output_dims = g.outputDims();
    for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
        for (const AtResult& activation : activations_at_result) {
            SCOPED_TRACE(TensorDescriptor::getElementTypeName(dtype) + " " + activation.name);
            const std::vector<float> x = randomValues(countOf(g.input), rng), filter = randomValues(countOf(filter_dims), rng),
                                     bias = randomValues(channels, rng), dy = randomValues(countOf(output_dims), rng);
            EXPECT_TRUE(backwardReadsResult(g, true, activation.epilogue, dtype, wrt));
            EXPECT_FALSE(backwardReadsKeptSums(g, true, activation.epilogue, dtype, wrt));
            FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", g.direct(true, activation.epilogue)}}).physicalOutputs(), 0);
            const std::unordered_map<std::string, Tensor> inputs = {{"x", toGpu(dtype, g.input, x, stream)},
                                                                    {"w", toGpu(dtype, filter_dims, filter, stream)},
                                                                    {"b", toGpu(dtype, {channels}, bias, stream)},
                                                                    {"dy", toGpu(dtype, output_dims, dy, stream)}};
            StampedBackward stamped = stampBackward(forward.compileBackward(wrt, "dy"), inputs, stream, /*reads_result=*/true);
            stamped.plan.run();
            stream.synchronize();
            const Gradients expected = backwardReference(g, x, filter, bias, dy, dtype, [&](double v) {
                return activation.derivative(static_cast<double>(stored(dtype, static_cast<float>(activation.value(v)))));
            });
            const float scale = static_cast<float>(countOf(output_dims) / channels) * 0.25F;
            expectNear(fromGpu(stamped.plan.output("x_grad"), stream), expected.dx, dtype, 1.0F, "dX");
            expectNear(fromGpu(stamped.plan.output("w_grad"), stream), expected.dw, dtype, scale, "dW");
            expectNear(fromGpu(stamped.plan.output("b_grad"), stream), expected.db, dtype, scale, "dBias");
        }
    }
}

// A training forward keeps its sums where its backward reads them: GELU and Swish, whose result does not give their
// derivative, on the shapes whose gradient at the pre-activation is several kernels (rank 1 at 7 taps and 16 a group,
// the dense layer of plans/Thor_Convolution_Performance_Log114, among them). The pair's forward stores them beside y,
// in a tensor of its own: y the inference forward's bits, the sums the convolution without its bias and epilogue. Its
// backward is given them and sums no pre-activation again; its gradients are the definition's, a second step's too.
// Where one kernel takes the gradient at the pre-activation nothing is kept, and the backward stamps alone.
TEST(DirectConvNdExpression, ATrainingForwardKeepsItsSumsWhereItsBackwardReadsThem) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(23201);
    const std::vector<Activation> smooth = {
        activations().at(2),
        {"swish", [](const Expression& z) { return z.swish(); },
         [](double z) {
             const double s = 1.0 / (1.0 + std::exp(-z));
             return s * (1.0 + z * (1.0 - s));
         }},
    };
    ASSERT_EQ(smooth.front().name, "gelu");
    struct Case {
        Geometry geometry;
        bool kept;
    };
    const std::vector<Case> cases = {
        {{"rank 1: 7 taps kept, 16 a group", {3, 50, 32}, {7}, 1, 1, 3, 3, 16}, true},
        {{"rank 1: 3 taps kept, 16 a group (one kernel)", {2, 33, 32}, {3}, 1, 1, 1, 1, 16}, false},
        {{"9 x 9 kept, depthwise", {2, 12, 13, 8}, {9, 9}, 1, 1, 4, 4}, true},
        {{"3 x 3 kept, 16 a group", {2, 9, 11, 32}, {3, 3}, 1, 1, 1, 1, 16}, true},
        {{"5 x 5 x 5 kept, depthwise (the forward in parts)", {2, 6, 8, 9, 8}, {5, 5, 5}, 1, 1, 2, 2}, true},
        {{"3 x 3 kept, depthwise (one kernel)", {3, 9, 11, 16}, {3, 3}, 1, 1, 1, 1}, false},
    };
    size_t kept_cases = 0;
    for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
        for (const Case& c : cases) {
            const Geometry& g = c.geometry;
            for (const Activation& activation : smooth) {
                SCOPED_TRACE(g.name + " " + TensorDescriptor::getElementTypeName(dtype) + " " + activation.name);
                const uint64_t channels = g.outputChannels();
                const std::vector<uint64_t> filter_dims = g.filterDims(), output_dims = g.outputDims();
                const std::vector<float> x = randomValues(countOf(g.input), rng), filter = randomValues(countOf(filter_dims), rng),
                                         bias = randomValues(channels, rng), dy = randomValues(countOf(output_dims), rng);
                const std::optional<Expression> epilogue = activation.apply(Expression::input(kDirectConv1dEpilogueInput));
                FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", g.direct(true, epilogue)}}).physicalOutputs(), 0);
                const std::vector<std::string> wrt = {"x", "w", "b"};
                FusedEquation backward = forward.compileBackward(wrt, "dy");
                EXPECT_FALSE(backward.requiresForwardExecutionForBackward());
                const std::unordered_map<std::string, Tensor> forward_inputs = {{"x", toGpu(dtype, g.input, x, stream)},
                                                                                {"w", toGpu(dtype, filter_dims, filter, stream)},
                                                                                {"b", toGpu(dtype, {channels}, bias, stream)}};
                std::unordered_map<std::string, Tensor> inputs = forward_inputs;
                inputs.emplace("dy", toGpu(dtype, output_dims, dy, stream));

                EXPECT_FALSE(backwardReadsResult(g, true, epilogue, dtype, wrt));
                const bool reads_kept_sums = backwardReadsKeptSums(g, true, epilogue, dtype, wrt);
                EXPECT_EQ(reads_kept_sums, c.kept);
                // dX alone sums no dW: its dZ is from x, and nothing is kept for it.
                EXPECT_FALSE(backwardReadsKeptSums(g, true, epilogue, dtype, {"x"}));

                // The inference forward: one stage, which keeps nothing.
                StampedExecutionPlan inference = forward.stamp(forward_inputs, stream);
                EXPECT_EQ(countNamed(inference.stageKindNames(), "DirectConvNd"), 1U);
                EXPECT_TRUE(inference.retainedForwardPreactivationValues().empty());
                inference.run();
                stream.synchronize();
                const std::vector<float> y_inference = fromGpu(inference.output("y"), stream);

                StampedBackward stamped = stampBackward(backward, inputs, stream, false, reads_kept_sums);
                ASSERT_EQ(stamped.forward.has_value(), reads_kept_sums);
                StampedExecutionPlan& plan = stamped.plan;
                EXPECT_EQ(countNamed(plan.stageKindNames(), "DirectConvNdBackward"), 1U);
                if (reads_kept_sums) {
                    ++kept_cases;
                    StampedExecutionPlan& training = stamped.forward.value();
                    EXPECT_EQ(countNamed(training.stageKindNames(), "DirectConvNd"), 1U);
                    // y: the inference forward's, bit for bit (the kernel that keeps the sums stores the same y).
                    const std::vector<float> y_training = fromGpu(training.output("y"), stream);
                    ASSERT_EQ(y_training.size(), y_inference.size());
                    EXPECT_EQ(std::memcmp(y_training.data(), y_inference.data(), y_training.size() * sizeof(float)), 0);
                    // The sums: a tensor of y's dtype and dims that is not y, holding the convolution before its bias
                    // and epilogue.
                    ASSERT_EQ(training.retainedForwardPreactivationValues().size(), 1U);
                    const Tensor kept = training.retainedForwardPreactivationValues().begin()->second;
                    EXPECT_EQ(kept.getDataType(), dtype);
                    EXPECT_EQ(kept.getDimensions(), output_dims);
                    EXPECT_FALSE(kept == training.output("y"));
                    FusedEquation sums = FusedEquation::compile(Expression::outputs({{"y", g.direct(false, std::nullopt)}}).physicalOutputs(), 0);
                    StampedExecutionPlan sums_plan = sums.stamp({{"x", forward_inputs.at("x")}, {"w", forward_inputs.at("w")}}, stream);
                    sums_plan.run();
                    stream.synchronize();
                    expectNear(fromGpu(kept, stream), fromGpu(sums_plan.output("y"), stream), dtype, 1.0F, "the kept sums");
                }

                // The gradients, at the pre-activation either way: as the forward kept it where that is read (in 16 bits
                // the sums rounded as y is), else summed again.
                const Gradients expected = backwardReference(g, x, filter, bias, dy, dtype, activation.derivative, reads_kept_sums);
                const float scale = static_cast<float>(countOf(output_dims) / channels) * 0.25F;
                std::vector<float> first_dw;
                for (int step = 0; step < 2; ++step) {
                    SCOPED_TRACE("step " + std::to_string(step));
                    if (step != 0 && stamped.forward.has_value()) stamped.forward->run();
                    plan.run();
                    stream.synchronize();
                    expectNear(fromGpu(plan.output("x_grad"), stream), expected.dx, dtype, 1.0F, "dX");
                    const std::vector<float> dw = fromGpu(plan.output("w_grad"), stream);
                    expectNear(dw, expected.dw, dtype, scale, "dW");
                    expectNear(fromGpu(plan.output("b_grad"), stream), expected.db, dtype, scale, "dBias");
                    // The same operands: the same bits.
                    if (step == 0) {
                        first_dw = dw;
                    } else {
                        ASSERT_EQ(dw.size(), first_dw.size());
                        EXPECT_EQ(std::memcmp(dw.data(), first_dw.data(), dw.size() * sizeof(float)), 0);
                    }
                }
            }
        }
    }
    EXPECT_EQ(kept_cases, 4U * 2U * 2U);
}

// A direct convolution whose value is computed another way (directConv2d's and directConv3d's `forward`: cuDNN's
// convolution with the bias and the activation after it), as a layer runs where cuDNN's forward and the kernels'
// backward are the faster. The plan's forward is that expression's stages and no direct kernel, and its value that
// expression's; the gradients are still the kernels' one stage and nothing of cuDNN's. Where that stage takes ReLU's
// derivative at the forward's result it reads what cuDNN wrote (kept by the forward it is stamped with); where it
// recomputes the pre-activation it reads nothing of the forward, and stamps alone.
// The bias is 1/8192: the convolutions of these values are 4096ths, so no pre-activation is zero, nor is one as cuDNN
// rounds it (a BF16 convolution is rounded before its bias): the derivative is the same wherever it is taken.
TEST(DirectConvNdExpression, AForwardComputedAnotherWayKeepsTheDirectGradients) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(2221);

    const std::vector<Geometry> geometries = {
        {"3 x 3 at stride 2, 4 a group", {2, 12, 13, 16}, {3, 3}, 2, 1, 1, 1, 4},
        {"3 x 3 kept, 8 a group", {2, 9, 11, 16}, {3, 3}, 1, 1, 1, 1, 8},
        {"3 x 3 at stride 2, 16 a group", {2, 12, 13, 32}, {3, 3}, 2, 1, 1, 1, 16},
        {"3 x 3 kept, 3 channels to 8 (dense)", {2, 9, 11, 3}, {3, 3}, 1, 1, 1, 1, 3, 8},
        {"9 x 9 kept, depthwise", {2, 12, 13, 8}, {9, 9}, 1, 1, 4, 4},
        {"3 x 3 x 3 kept, 4 a group", {2, 5, 7, 8, 16}, {3, 3, 3}, 1, 1, 1, 1, 4},
        {"rank 1: 3 taps at stride 2, 4 a group", {2, 41, 16}, {3}, 2, 1, 1, 1, 4},
        {"rank 1: 3 taps kept, 16 a group", {2, 33, 32}, {3}, 1, 1, 1, 1, 16},
    };
    size_t at_result = 0, at_preactivation = 0;
    for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
        for (const Geometry& g : geometries) {
            for (const Activation& activation : activations()) {
                // ReLU everywhere; GELU and no activation once (FP32, the first geometry).
                if (activation.name != "relu" && !(dtype == DataType::FP32 && &g == &geometries.front())) continue;
                SCOPED_TRACE(g.name + " " + TensorDescriptor::getElementTypeName(dtype) + " " + activation.name);
                const uint64_t channels = g.outputChannels();
                const std::vector<uint64_t> filter_dims = g.filterDims(), output_dims = g.outputDims();
                const std::vector<float> x = randomValues(countOf(g.input), rng);
                const std::vector<float> filter = randomValues(countOf(filter_dims), rng);
                const std::vector<float> bias(channels, 1.0F / 8192.0F);
                const std::vector<float> dy = randomValues(countOf(output_dims), rng);

                const Expression x_expr = Expression::input("x"), w_expr = Expression::input("w"), b_expr = Expression::input("b");
                std::optional<Expression> epilogue;
                if (activation.apply) epilogue = activation.apply(Expression::input(kDirectConv1dEpilogueInput));
                // cuDNN's expression as the layers build it, and the direct convolution whose value it is.
                Expression library = x_expr, elsewhere = x_expr;
                if (g.kernel.size() == 1) {
                    library = Expression::conv1d(x_expr, w_expr, g.spatial1d(), std::nullopt, dtype, g.groups()) + b_expr.unsqueeze({0, 1});
                    if (activation.apply) library = activation.apply(library);
                    library = library.withOutputDType(dtype);
                    elsewhere = Expression::directConvNd1d(x_expr, w_expr, b_expr, g.spatial1d(), g.groups(), epilogue, dtype, library);
                } else if (g.kernel.size() == 2) {
                    const ConvolutionSpatial2d spatial = spatial2d(g.stride, g.dilation, g.pre, g.post, g.pre, g.post);
                    library = Expression::conv2d(x_expr, w_expr, spatial, std::nullopt, dtype, g.groups()) + b_expr.unsqueeze({0, 1, 2});
                    if (activation.apply) library = activation.apply(library);
                    library = library.withOutputDType(dtype);
                    elsewhere = Expression::directConv2d(x_expr, w_expr, b_expr, spatial, g.groups(), epilogue, dtype, library);
                } else {
                    ConvolutionSpatial3d spatial = spatial3d(g.stride, g.pre, g.post);
                    spatial.dilation_d = spatial.dilation_h = spatial.dilation_w = g.dilation;
                    library = Expression::conv3d(x_expr, w_expr, spatial, std::nullopt, dtype, g.groups()) + b_expr.unsqueeze({0, 1, 2, 3});
                    if (activation.apply) library = activation.apply(library);
                    library = library.withOutputDType(dtype);
                    elsewhere = Expression::directConv3d(x_expr, w_expr, b_expr, spatial, g.groups(), epilogue, dtype, library);
                }

                std::unordered_map<std::string, Tensor> inputs = {{"x", toGpu(dtype, g.input, x, stream)},
                                                                  {"w", toGpu(dtype, filter_dims, filter, stream)},
                                                                  {"b", toGpu(dtype, {channels}, bias, stream)}};
                FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", elsewhere}}).physicalOutputs(), 0);
                FusedEquation library_equation = FusedEquation::compile(Expression::outputs({{"y", library}}).physicalOutputs(), 0);
                {
                    // The forward: the library's stages and values.
                    StampedExecutionPlan plan = forward.stamp(inputs, stream);
                    StampedExecutionPlan library_plan = library_equation.stamp(inputs, stream);
                    EXPECT_EQ(plan.stageKindNames(), library_plan.stageKindNames());
                    EXPECT_EQ(countNamed(plan.stageKindNames(), "Convolution"), 1U);
                    EXPECT_EQ(countNamed(plan.stageKindNames(), "DirectConvNd"), 0U);
                    plan.run();
                    library_plan.run();
                    stream.synchronize();
                    const Tensor got = plan.output("y"), want = library_plan.output("y");
                    ASSERT_EQ(got.getDataType(), dtype);
                    ASSERT_EQ(got.getDimensions(), output_dims);
                    ASSERT_EQ(want.getDimensions(), output_dims);
                    // The same stages; cuDNN may run another of its algorithms in a second plan.
                    expectNear(fromGpu(got, stream), fromGpu(want, stream), dtype, 1.0F, "y");
                }

                const std::vector<std::string> wrt = {"x", "w", "b"};
                FusedEquation backward = forward.compileBackward(wrt, "dy");
                EXPECT_FALSE(backward.requiresForwardExecutionForBackward());
                inputs.emplace("dy", toGpu(dtype, output_dims, dy, stream));
                const bool reads_result = backwardReadsResult(g, true, epilogue, dtype, wrt);
                ++(reads_result ? at_result : at_preactivation);
                StampedBackward stamped = stampBackward(backward, inputs, stream, reads_result);
                if (stamped.forward.has_value()) {
                    // The forward the backward is stamped with: cuDNN's, keeping the value the kernels read.
                    EXPECT_EQ(countNamed(stamped.forward->stageKindNames(), "Convolution"), 1U);
                    EXPECT_EQ(countNamed(stamped.forward->stageKindNames(), "DirectConvNd"), 0U);
                }
                StampedExecutionPlan& plan = stamped.plan;
                // The kernels' one stage, and nothing of cuDNN's: no gradient goes into the value computed another way.
                EXPECT_EQ(countNamed(plan.stageKindNames(), "DirectConvNdBackward"), 1U);
                EXPECT_EQ(countNamed(plan.stageKindNames(), "ConvolutionBackward"), 0U);
                EXPECT_EQ(countNamed(plan.stageKindNames(), "Convolution"), 0U);
                EXPECT_EQ(countNamed(plan.stageKindNames(), "DirectConvNd"), 0U);
                plan.run();
                stream.synchronize();

                const Gradients expected = backwardReference(g, x, filter, bias, dy, dtype, derivativeTaken(activation, reads_result));
                const float scale = static_cast<float>(countOf(output_dims) / channels) * 0.25F;
                EXPECT_EQ(plan.output("x_grad").getDimensions(), g.input);
                EXPECT_EQ(plan.output("w_grad").getDimensions(), filter_dims);
                expectNear(fromGpu(plan.output("x_grad"), stream), expected.dx, dtype, 1.0F, "dX");
                expectNear(fromGpu(plan.output("w_grad"), stream), expected.dw, dtype, scale, "dW");
                expectNear(fromGpu(plan.output("b_grad"), stream), expected.db, dtype, scale, "dBias");
            }
        }
    }
    // Both ways of taking the derivative were among them.
    EXPECT_GT(at_result, 0U);
    EXPECT_GT(at_preactivation, 0U);

    // The two are one value: a forward value of another dtype is refused when the plan is made.
    {
        const Expression x_expr = Expression::input("x"), w_expr = Expression::input("w"), b_expr = Expression::input("b");
        const ConvolutionSpatial2d spatial = spatial2d(1, 1, 1, 1, 1, 1);
        const Expression library =
            (Expression::conv2d(x_expr, w_expr, spatial, std::nullopt, DataType::FP32, 4) + b_expr.unsqueeze({0, 1, 2})).withOutputDType(DataType::FP32);
        const Expression elsewhere = Expression::directConv2d(x_expr, w_expr, b_expr, spatial, 4, std::nullopt, DataType::BF16, library);
        const std::unordered_map<std::string, Tensor> inputs = {{"x", toGpu(DataType::FP32, {2, 6, 7, 8}, randomValues(2 * 6 * 7 * 8, rng), stream)},
                                                                {"w", toGpu(DataType::FP32, {8, 3, 3, 2}, randomValues(8 * 3 * 3 * 2, rng), stream)},
                                                                {"b", toGpu(DataType::FP32, {8}, randomValues(8, rng), stream)}};
        FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", elsewhere}}).physicalOutputs(), 0);
        EXPECT_THROW((void)equation.stamp(inputs, stream), std::runtime_error);
    }
}

// cuDNN's gradients of a rank-1 convolution are reshapes of its two backward convolutions' results ([N, W, 1, C] and
// [K, R, 1, C / groups]). Given the tensors the gradients go into, as a layer gives its backward the network's, the
// convolutions write them there: the plan copies no output after its stages, and the values are those of a plan left
// to tensors of its own. (Through patch 2238 the convolution stages took a destination only by their own output's
// name, and a reshaped one was copied into place every run.)
TEST(DirectConvNdExpression, CudnnsRankOneGradientsAreWrittenWhereTheyGo) {
    Stream stream(0);
    std::mt19937 rng(2239);
    const std::vector<Geometry> geometries = {
        {"3 taps kept, 4 a group", {4, 64, 16}, {3}, 1, 1, 1, 1, 4},
        {"3 taps kept, dense", {2, 32, 8}, {3}, 1, 1, 1, 1, 8},
    };
    for (const Geometry& g : geometries) {
        for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
            SCOPED_TRACE(g.name + " " + TensorDescriptor::getElementTypeName(dtype));
            const Expression x = Expression::input("x"), w = Expression::input("w");
            const Expression convolution = Expression::conv1d(x, w, g.spatial1d(), std::nullopt, std::nullopt, g.groups());
            const FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", convolution}}).physicalOutputs(), 0);
            const std::vector<uint64_t> filter_dims = g.filterDims(), output_dims = g.outputDims();
            const std::unordered_map<std::string, Tensor> inputs = {
                {"x", toGpu(dtype, g.input, randomValues(countOf(g.input), rng), stream)},
                {"w", toGpu(dtype, filter_dims, randomValues(countOf(filter_dims), rng), stream)},
                {"dy", toGpu(dtype, output_dims, randomValues(countOf(output_dims), rng), stream)},
            };
            const std::vector<std::string> wrt = {"x", "w"};
            const FusedEquation backward = forward.compileBackward(wrt, "dy");
            // Alone where it reads nothing of the forward; else with its forward, run once.
            const auto stamped = [&](const std::unordered_map<std::string, Tensor>& into) {
                if (!backward.requiresForwardExecutionForBackward()) {
                    return StampedBackward{std::nullopt, backward.stamp(inputs, stream, {}, into)};
                }
                std::pair<StampedExecutionPlan, StampedExecutionPlan> pair = backward.stampForwardBackwardPair(inputs, stream, {}, into);
                pair.first.run();
                stream.synchronize();
                return StampedBackward{std::move(pair.first), std::move(pair.second)};
            };
            StampedBackward own = stamped({});
            std::unordered_map<std::string, Tensor> gradients;
            for (const std::string& name : wrt) {
                const Tensor produced = own.plan.output(name + "_grad");
                gradients.emplace(name + "_grad", Tensor(produced.getPlacement(), produced.getDescriptor()));
            }
            StampedBackward given = stamped(gradients);
            EXPECT_EQ(given.plan.outputCopyCountForDiagnostics(), 0U);
            own.plan.run();
            given.plan.run();
            stream.synchronize();
            for (const std::string& name : wrt) {
                const std::string gradient = name + "_grad";
                // Its output is the tensor it was given, and holds what the other plan computed.
                EXPECT_EQ(given.plan.output(gradient).getMemPtr<void>(), gradients.at(gradient).getMemPtr<void>()) << gradient;
                expectNear(fromGpu(gradients.at(gradient), stream), fromGpu(own.plan.output(gradient), stream), dtype, 16.0F, gradient.c_str());
            }
        }
    }
}

// The layers' contest of their two engines (ConvNdLayerContest.h): the direct kernels' expression and cuDNN's with the
// bias and the activation after it are both stamped on operands of these shapes and timed, each engine's forward and,
// in a training contest, each engine's backward of x, the filter and the bias by itself (the direct kernels' reading
// the forward's result at 8 a group and at rank 3). Which wins is the machine's; that both ran, that what is chosen is
// the least of what a layer can run, and that the result is kept by its key are not.
TEST(DirectConvNdExpression, TheLayersContestTimesBothEnginesAndKeepsItsResult) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(2216);
    clearConvNdLayerContestsForTests();

    struct Contested {
        Geometry geometry;
        DataType dtype;
    };
    const std::vector<Contested> contested = {
        {{"3 x 3 kept, 2 a group", {4, 14, 15, 16}, {3, 3}, 1, 1, 1, 1, 2}, DataType::FP32},
        {{"3 x 3 at stride 2, 8 a group", {4, 14, 15, 16}, {3, 3}, 2, 1, 1, 1, 8}, DataType::BF16},
        {{"3 x 3 x 3 kept, 4 a group", {2, 5, 7, 8, 16}, {3, 3, 3}, 1, 1, 1, 1, 4}, DataType::FP32},
        {{"rank 1: 3 taps kept, 4 a group", {4, 64, 16}, {3}, 1, 1, 1, 1, 4}, DataType::BF16},
    };
    const Expression relu = Expression::input(kDirectConv1dEpilogueInput).max(Expression(0.0));
    for (const Contested& c : contested) {
        const Geometry& g = c.geometry;
        const Expression x = Expression::input("x"), w = Expression::input("w"), b = Expression::input("b");
        Expression library = x;
        if (g.kernel.size() == 1) {
            library = Expression::conv1d(x, w, g.spatial1d(), std::nullopt, std::nullopt, g.groups()) + b.unsqueeze({0, 1});
        } else if (g.kernel.size() == 2) {
            library = Expression::conv2d(x, w, spatial2d(g.stride, g.dilation, g.pre, g.post, g.pre, g.post), std::nullopt, std::nullopt, g.groups()) +
                      b.unsqueeze({0, 1, 2});
        } else {
            ConvolutionSpatial3d spatial = spatial3d(g.stride, g.pre, g.post);
            spatial.dilation_d = spatial.dilation_h = spatial.dilation_w = g.dilation;
            library = Expression::conv3d(x, w, spatial, std::nullopt, std::nullopt, g.groups()) + b.unsqueeze({0, 1, 2, 3});
        }
        library = library.max(Expression(0.0));
        const PhysicalOutputs direct_outputs = Expression::outputs({{"y", g.direct(true, relu)}}).physicalOutputs();
        const PhysicalOutputs library_outputs = Expression::outputs({{"y", library}}).physicalOutputs();
        const std::vector<uint64_t> filter_dims = g.filterDims();
        const std::unordered_map<std::string, Tensor> inputs = {
            {"x", toGpu(c.dtype, g.input, randomValues(countOf(g.input), rng), stream)},
            {"w", toGpu(c.dtype, filter_dims, randomValues(countOf(filter_dims), rng), stream)},
            {"b", toGpu(c.dtype, {g.outputChannels()}, randomValues(g.outputChannels(), rng), stream)},
        };
        for (const bool training : {false, true}) {
            SCOPED_TRACE(g.name + " " + TensorDescriptor::getElementTypeName(c.dtype) + (training ? " training" : " inference"));
            const uint64_t timed_before = convNdLayerContestsTimed();
            const ConvNdLayerContestResult result = convNdLayerContest(direct_outputs, library_outputs, inputs, "x", {"w", "b"}, "y", "test", training, /*input_gradient=*/true, stream);
            EXPECT_FALSE(result.cached);
            EXPECT_EQ(result.training, training);
            EXPECT_EQ(convNdLayerContestsTimed(), timed_before + 1);
            // Both ran.
            EXPECT_TRUE(result.direct_failure.empty()) << result.direct_failure;
            EXPECT_TRUE(result.cudnn_failure.empty()) << result.cudnn_failure;
            EXPECT_TRUE(std::isfinite(result.direct_forward_us) && result.direct_forward_us > 0.0) << result.direct_forward_us;
            EXPECT_TRUE(std::isfinite(result.cudnn_forward_us) && result.cudnn_forward_us > 0.0) << result.cudnn_forward_us;
            // The backwards are a training contest's.
            EXPECT_EQ(std::isfinite(result.direct_backward_us), training) << result.direct_backward_us;
            EXPECT_EQ(std::isfinite(result.cudnn_backward_us), training) << result.cudnn_backward_us;
            // What each engine's time is of: its samples a direction (one where the screening took it out, else the ten
            // rounds'), the host's queueing of an execution, and how many samples were taken again.
            for (const ConvNdLayerContestTiming* timing : {&result.direct_forward_timing, &result.cudnn_forward_timing}) {
                EXPECT_FALSE(timing->samples_us.empty());
                EXPECT_LE(timing->samples_us.size(), 10U);  // the timed contest's rounds
                EXPECT_TRUE(std::isfinite(timing->host_us) && timing->host_us >= 0.0) << timing->host_us;
                EXPECT_GE(timing->launches_per_sample, 1U);
                EXPECT_LE(timing->launches_per_sample, std::max<uint32_t>(result.slots, 1U));
                EXPECT_LE(timing->retaken_samples, static_cast<uint32_t>(timing->samples_us.size()));
            }
            EXPECT_EQ(result.direct_backward_timing.samples_us.empty(), !training);
            EXPECT_EQ(result.cudnn_backward_timing.samples_us.empty(), !training);
            // The plans it timed: each engine's own stages a direction (no backward plans in an inference contest).
            EXPECT_NE(result.direct_forward_timing.stages.find("DirectConvNd"), std::string::npos) << result.direct_forward_timing.stages;
            EXPECT_FALSE(result.cudnn_forward_timing.stages.empty());
            EXPECT_EQ(result.cudnn_forward_timing.stages.find("DirectConvNd"), std::string::npos) << result.cudnn_forward_timing.stages;
            EXPECT_EQ(result.direct_backward_timing.stages.find("DirectConvNdBackward") != std::string::npos, training)
                << result.direct_backward_timing.stages;
            EXPECT_EQ(result.cudnn_backward_timing.stages.empty(), !training) << result.cudnn_backward_timing.stages;
            EXPECT_GE(result.slots, 1U);
            // Never the direct kernels' forward with cuDNN's backward.
            EXPECT_FALSE(result.forward == ConvNdLayerEngine::DIRECT && result.backward == ConvNdLayerEngine::CUDNN);
            // An engine the screen took out on its first slot (convNdLayerContestScreens) was stamped on that one only,
            // and is not among what the layer can run: its times are of one slot's warm operands. Never both.
            const bool direct_in = result.direct_slots == result.slots, cudnn_in = result.cudnn_slots == result.slots;
            EXPECT_TRUE(direct_in || cudnn_in);
            EXPECT_TRUE(direct_in || result.direct_slots == 1U) << result.direct_slots;
            EXPECT_TRUE(cudnn_in || result.cudnn_slots == 1U) << result.cudnn_slots;
            if (!training) {
                // The faster forward's (within a percent either may be it: a tie is the direct kernels').
                EXPECT_EQ(result.backward, result.forward);
                if (!direct_in) EXPECT_EQ(result.forward, ConvNdLayerEngine::CUDNN);
                if (!cudnn_in) EXPECT_EQ(result.forward, ConvNdLayerEngine::DIRECT);
                if (direct_in && cudnn_in) {
                    if (result.direct_forward_us < 0.99 * result.cudnn_forward_us) EXPECT_EQ(result.forward, ConvNdLayerEngine::DIRECT);
                    if (result.cudnn_forward_us < 0.99 * result.direct_forward_us) EXPECT_EQ(result.forward, ConvNdLayerEngine::CUDNN);
                }
            } else {
                // The least forward + backward of the three a layer can run.
                EXPECT_GT(result.direct_backward_us, 0.0);
                EXPECT_GT(result.cudnn_backward_us, 0.0);
                const double infinity = std::numeric_limits<double>::infinity();
                const double both_direct = direct_in ? result.direct_forward_us + result.direct_backward_us : infinity;
                const double mixed = direct_in && cudnn_in ? result.cudnn_forward_us + result.direct_backward_us : infinity;
                const double both_cudnn = cudnn_in ? result.cudnn_forward_us + result.cudnn_backward_us : infinity;
                const double chosen = result.forward == ConvNdLayerEngine::DIRECT    ? both_direct
                                      : result.backward == ConvNdLayerEngine::DIRECT ? mixed
                                                                                     : both_cudnn;
                EXPECT_LE(chosen, 1.01 * std::min({both_direct, mixed, both_cudnn}));
            }

            // Kept: the same key is answered without timing.
            const ConvNdLayerContestResult again = convNdLayerContest(direct_outputs, library_outputs, inputs, "x", {"w", "b"}, "y", "test", training, /*input_gradient=*/true, stream);
            EXPECT_TRUE(again.cached);
            EXPECT_EQ(again.forward, result.forward);
            EXPECT_EQ(again.backward, result.backward);
            EXPECT_EQ(again.key, result.key);
            EXPECT_EQ(convNdLayerContestsTimed(), timed_before + 1);
            const std::optional<ConvNdLayerContestResult> last = lastConvNdLayerContest();
            ASSERT_TRUE(last.has_value());
            EXPECT_EQ(last->key, result.key);
        }
        // An input that is not among the operands.
        EXPECT_THROW((void)convNdLayerContest(direct_outputs, library_outputs, inputs, "feature_input", {"w", "b"}, "y", "test", false, /*input_gradient=*/true, stream),
                     std::invalid_argument);
        // Parameters that are not the other inputs, each once.
        EXPECT_THROW((void)convNdLayerContest(direct_outputs, library_outputs, inputs, "x", {"w"}, "y", "test", false, /*input_gradient=*/true, stream), std::invalid_argument);
        EXPECT_THROW((void)convNdLayerContest(direct_outputs, library_outputs, inputs, "x", {"w", "w"}, "y", "test", false, /*input_gradient=*/true, stream),
                     std::invalid_argument);
        EXPECT_THROW((void)convNdLayerContest(direct_outputs, library_outputs, inputs, "x", {"x", "b"}, "y", "test", false, /*input_gradient=*/true, stream),
                     std::invalid_argument);
        // The library's expression in the direct kernels' place: two forms of the library's convolution (Convolution3d's
        // forward and that forward as a backward-data pass) are timed against each other, an inference contest's by
        // their forwards and a training contest's each as a whole: one form's forward never runs with the other's
        // backward, as cuDNN's forward does with the direct kernels' backward.
        for (const bool training : {false, true}) {
            SCOPED_TRACE(g.name + (training ? " two forms, training" : " two forms, inference"));
            const ConvNdLayerContestResult forms =
                convNdLayerContest(library_outputs, library_outputs, inputs, "x", {"w", "b"}, "y", "two forms", training, /*input_gradient=*/true, stream);
            EXPECT_EQ(forms.training, training);
            EXPECT_TRUE(forms.direct_failure.empty()) << forms.direct_failure;
            EXPECT_TRUE(forms.cudnn_failure.empty()) << forms.cudnn_failure;
            EXPECT_TRUE(std::isfinite(forms.direct_forward_us) && std::isfinite(forms.cudnn_forward_us));
            EXPECT_EQ(std::isfinite(forms.direct_backward_us) && std::isfinite(forms.cudnn_backward_us), training);
            EXPECT_EQ(forms.forward, forms.backward);
        }
    }
    clearConvNdLayerContestsForTests();
    EXPECT_FALSE(lastConvNdLayerContest().has_value());
}

// cuDNN's convolution and the bias and activation behind it are one graph of cuDNN's in a network that fuses kernels, where that is
// the faster, and the contest times them so: of plans stamped where the network's are (a ScopedKernelFusion), and of no others.
// The plan gives the same values that way.
TEST(DirectConvNdExpression, TheLayersContestTimesCudnnsForwardAsTheNetworkRunsIt) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(2602);
    const Geometry g = {"3 x 3 kept, dense", {4, 16, 16, 16}, {3, 3}, 1, 1, 1, 1, 16};
    const Expression relu = Expression::input(kDirectConv1dEpilogueInput).max(Expression(0.0));
    const Expression x = Expression::input("x"), w = Expression::input("w"), b = Expression::input("b");
    const Expression library =
        (Expression::conv2d(x, w, spatial2d(1, 1, 1, 1, 1, 1), std::nullopt, std::nullopt, 1) + b.unsqueeze({0, 1, 2})).max(Expression(0.0));
    const PhysicalOutputs direct_outputs = Expression::outputs({{"y", g.direct(true, relu)}}).physicalOutputs();
    const PhysicalOutputs library_outputs = Expression::outputs({{"y", library}}).physicalOutputs();
    const ScopedCudnnFusedGraph always(CudnnFusedGraph::Always);
    for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
        const std::unordered_map<std::string, Tensor> inputs = {
            {"x", toGpu(dtype, g.input, randomValues(countOf(g.input), rng), stream)},
            {"w", toGpu(dtype, g.filterDims(), randomValues(countOf(g.filterDims()), rng), stream)},
            {"b", toGpu(dtype, {g.outputChannels()}, randomValues(g.outputChannels(), rng), stream)},
        };
        for (const bool fusing : {true, false}) {
            SCOPED_TRACE(TensorDescriptor::getElementTypeName(dtype) + (fusing ? " in a network that fuses" : " in none"));
            const ScopedKernelFusion scope(fusing);
            clearConvNdLayerContestsForTests();
            for (const bool training : {false, true}) {
                const ConvNdLayerContestResult result =
                    convNdLayerContest(direct_outputs, library_outputs, inputs, "x", {"w", "b"}, "y", "one graph", training, /*input_gradient=*/true, stream);
                EXPECT_TRUE(result.cudnn_failure.empty()) << result.cudnn_failure;
                EXPECT_FALSE(result.cached);
                EXPECT_EQ(result.cudnn_forward_timing.one_graph, fusing);
                EXPECT_FALSE(result.direct_forward_timing.one_graph);
            }
            StampedExecutionPlan plan = FusedEquation::compile(library_outputs, 0).stamp(inputs, stream);
            plan.run();
            const std::vector<float> apart = fromGpu(plan.output("y"), stream);
            const std::shared_ptr<const PlanFusion> graph = plan.fusionWithConvolution({inputs.at("x")});
            ASSERT_EQ(graph != nullptr, fusing);
            if (!fusing) continue;
            plan.output("y").fillRandom(2.0, 3.0, stream);
            plan.runFused(*graph);
            const std::vector<float> together = fromGpu(plan.output("y"), stream);
            ASSERT_EQ(together.size(), apart.size());
            const float tolerance = dtype == DataType::FP32 ? 2e-3F : 4e-2F;  // cuDNN's fast algorithms round differently
            for (size_t i = 0; i < apart.size(); ++i) ASSERT_NEAR(together[i], apart[i], tolerance * std::max(1.0F, std::fabs(apart[i]))) << i;
        }
    }
    clearConvNdLayerContestsForTests();
}

// A plan and its backward stamped together take ReLU's gradient at the forward's output, as a layer's do, so nothing keeps what ReLU
// reads: cuDNN's convolution hands its sums to one reader, and one graph of the two writes the output alone. (Through patch 2602 the
// pair kept the values in front of the activation, and the layers' contest timed cuDNN's forward with them written.)
TEST(DirectConvNdExpression, AForwardStampedWithItsBackwardKeepsNothingInFrontOfARelu) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(2603);
    const Geometry g = {"3 x 3 kept, dense", {2, 8, 8, 8}, {3, 3}, 1, 1, 1, 1, 8};
    const Expression x = Expression::input("x"), w = Expression::input("w"), b = Expression::input("b");
    const Expression z = Expression::conv2d(x, w, spatial2d(1, 1, 1, 1, 1, 1), std::nullopt, std::nullopt, 1) + b.unsqueeze({0, 1, 2});
    const std::vector<uint64_t> y_dims = {2, 8, 8, g.outputChannels()};
    const std::unordered_map<std::string, Tensor> inputs = {
        {"x", toGpu(DataType::FP32, g.input, randomValues(countOf(g.input), rng), stream)},
        {"w", toGpu(DataType::FP32, g.filterDims(), randomValues(countOf(g.filterDims()), rng), stream)},
        {"b", toGpu(DataType::FP32, {g.outputChannels()}, randomValues(g.outputChannels(), rng), stream)},
        {"dy", toGpu(DataType::FP32, y_dims, randomValues(countOf(y_dims), rng), stream)},
    };
    const ScopedKernelFusion keeps_offers(true);
    std::vector<std::vector<float>> filter_gradients;
    // relu() has its gradient at the result; an explicit max splits a tie, and is taken where it was computed.
    for (const Expression& y : {z.relu(), z.max(Expression(0.0))}) {
        const bool at_result = filter_gradients.empty();
        SCOPED_TRACE(at_result ? "relu" : "max");
        const FusedEquation backward =
            FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0).compileBackward({"x", "w", "b"}, std::string("dy"));
        std::pair<StampedExecutionPlan, StampedExecutionPlan> pair = backward.stampForwardBackwardPair(inputs, stream);
        pair.first.run();
        pair.second.run();
        filter_gradients.push_back(fromGpu(pair.second.output("w_grad"), stream));
        EXPECT_EQ(pair.second.mayRead(pair.first.output("y")), at_result);
        ASSERT_NE(pair.first.fusionOffer(0), nullptr);
        EXPECT_FALSE(at_result && pair.first.fusionOffer(0)->only_reader == nullptr);
    }
    for (size_t i = 0; i < filter_gradients[0].size(); ++i) {
        const float expected = filter_gradients[1][i];  // no sum of these values is exactly 0
        ASSERT_NEAR(filter_gradients[0][i], expected, 1e-4F * std::max(1.0F, std::fabs(expected))) << i;
    }
}

// Rule: the contest stamps each engine on its first slot and runs it there before it stamps the other slots, and an
// engine far behind (the best the layer could run with it over 1.5 times the best without it) is not stamped on them
// and is not what the layer runs. A stamp is not always cheap: cuDNN builds a grouped 3x3x3 forward's plan in 228 ms
// each time (plans/Thor_Convolution_Performance_Log244). Two forms of one layer here, the slow one four convolutions
// where the other is one, in either place, in an inference contest and a training one; and the same contests with the
// screen off, which stamp every slot of both.
TEST(DirectConvNdExpression, TheLayersContestScreensAnEngineFarBehindOnItsFirstSlot) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(2489);
    struct Screen {
        explicit Screen(bool on) { setConvNdLayerContestScreenForTests(on); }
        ~Screen() { setConvNdLayerContestScreenForTests(std::nullopt); }
    };
    // A small layer, so that the contest has several slots: a 3x3x3 of 16 channels in 4 groups.
    const std::vector<uint64_t> input_dims = {2, 5, 7, 8, 16}, filter_dims = {16, 3, 3, 3, 4};
    const Expression x = Expression::input("x"), w = Expression::input("w");
    const auto convolution = [&](const Expression& filter) {
        return Expression::conv3d(x, filter, spatial3d(1, 1, 1), std::nullopt, std::nullopt, 4);
    };
    const PhysicalOutputs once = Expression::outputs({{"y", convolution(w)}}).physicalOutputs();
    const PhysicalOutputs four_times =
        Expression::outputs({{"y", convolution(w) + convolution(w * Expression(2.0)) + convolution(w * Expression(3.0)) +
                                       convolution(w * Expression(4.0))}})
            .physicalOutputs();
    const std::unordered_map<std::string, Tensor> inputs = {
        {"x", toGpu(DataType::FP32, input_dims, randomValues(countOf(input_dims), rng), stream)},
        {"w", toGpu(DataType::FP32, filter_dims, randomValues(countOf(filter_dims), rng), stream)},
    };
    for (const bool training : {false, true}) {
        for (const bool slow_first : {false, true}) {
            SCOPED_TRACE(std::string(training ? "training" : "inference") + (slow_first ? ", the slow form first" : ", the slow form second"));
            const PhysicalOutputs& first = slow_first ? four_times : once;
            const PhysicalOutputs& second = slow_first ? once : four_times;
            const ConvNdLayerEngine fast = slow_first ? ConvNdLayerEngine::CUDNN : ConvNdLayerEngine::DIRECT;
            for (const bool screens : {true, false}) {
                SCOPED_TRACE(screens ? "screened" : "not screened");
                const Screen screen(screens);
                clearConvNdLayerContestsForTests();
                const ConvNdLayerContestResult result = convNdLayerContest(first, second, inputs, "x", {"w"}, "y", "the screen", training, /*input_gradient=*/true, stream);
                ASSERT_GT(result.slots, 1U);
                // The slow form is stamped on one slot where the contest screens, the other on all of them.
                EXPECT_EQ(slow_first ? result.direct_slots : result.cudnn_slots, screens ? 1U : result.slots);
                EXPECT_EQ(slow_first ? result.cudnn_slots : result.direct_slots, result.slots);
                // The layer runs the other, both ways; the one screened out ran and has its times all the same.
                EXPECT_EQ(result.forward, fast);
                EXPECT_EQ(result.backward, fast);
                EXPECT_TRUE(result.direct_failure.empty()) << result.direct_failure;
                EXPECT_TRUE(result.cudnn_failure.empty()) << result.cudnn_failure;
                EXPECT_TRUE(std::isfinite(result.direct_forward_us) && std::isfinite(result.cudnn_forward_us));
                EXPECT_EQ(std::isfinite(result.direct_backward_us) && std::isfinite(result.cudnn_backward_us), training);
            }
        }
    }
    clearConvNdLayerContestsForTests();
}

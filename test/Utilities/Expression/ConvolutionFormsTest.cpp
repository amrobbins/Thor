#include "Utilities/Expression/ConvolutionForms.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/ConvolutionSpatial.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/ScaledFp16.h"
#include "Utilities/Expression/StampedEquation.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace ThorImplementation;

namespace {

bool hasGpu() {
    int devices = 0;
    return cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0;
}

uint64_t product(const std::vector<uint64_t>& dims) {
    uint64_t of = 1;
    for (const uint64_t dim : dims) of *= dim;
    return of;
}

struct Axis {
    uint64_t size;
    int64_t taps = 1, stride = 1, dilation = 1, before = 0, after = 0;
};

ConvolutionForm convolution(const std::vector<Axis>& axes, uint64_t in, uint64_t out, uint64_t groups = 1, uint64_t batch = 2) {
    ConvolutionForm form;
    form.x = {batch}, form.w = {out}, form.y = {batch};
    form.groups = groups;
    for (const Axis& axis : axes) {
        form.x.push_back(axis.size);
        form.w.push_back(static_cast<uint64_t>(axis.taps));
        const int64_t reach = axis.dilation * (axis.taps - 1);
        form.y.push_back(static_cast<uint64_t>((static_cast<int64_t>(axis.size) + axis.before + axis.after - reach - 1) / axis.stride + 1));
        form.strides.push_back(axis.stride);
        form.dilations.push_back(axis.dilation);
        form.pre_padding.push_back(axis.before);
        form.post_padding.push_back(axis.after);
    }
    form.x.push_back(in), form.w.push_back(in / groups), form.y.push_back(out);
    return form;
}

std::vector<std::string> namesOf(const std::vector<ConvolutionForm>& forms) {
    std::vector<std::string> names;
    for (const ConvolutionForm& form : forms) names.push_back(form.name);
    return names;
}

// Calls visit(x's element, w's, y's) for every product in the sums of the convolution that a form describes, by its extents
// alone.
template <typename Visit>
void forEachProduct(ConvolutionForm form, Visit visit) {
    if (form.strides.size() == 2) {
        for (std::vector<uint64_t>* const dims : {&form.x, &form.w, &form.y}) dims->insert(dims->begin() + 1, 1);
        for (std::vector<int64_t>* const of : {&form.strides, &form.dilations}) of->insert(of->begin(), 1);
        for (std::vector<int64_t>* const of : {&form.pre_padding, &form.post_padding}) of->insert(of->begin(), 0);
    }
    const uint64_t in = form.x.back(), out = form.y.back(), group_inputs = form.w.back(), group_outputs = out / form.groups;
    const auto position = [](const std::vector<uint64_t>& dims, uint64_t n, uint64_t d, uint64_t h, uint64_t w) {
        return ((n * dims[1] + d) * dims[2] + h) * dims[3] + w;
    };
    // The position on x's axis that a tap reads, or nothing among its zeros.
    const auto read = [&](size_t axis, uint64_t at, uint64_t tap) -> std::optional<uint64_t> {
        const int64_t of = static_cast<int64_t>(at) * form.strides[axis] + static_cast<int64_t>(tap) * form.dilations[axis] - form.pre_padding[axis];
        return of < 0 || of >= static_cast<int64_t>(form.x[axis + 1]) ? std::nullopt : std::optional<uint64_t>(static_cast<uint64_t>(of));
    };
    for (uint64_t n = 0; n < form.x[0]; ++n)
        for (uint64_t d = 0; d < form.y[1]; ++d)
            for (uint64_t h = 0; h < form.y[2]; ++h)
                for (uint64_t w = 0; w < form.y[3]; ++w)
                    for (uint64_t tap = 0; tap < form.w[1] * form.w[2] * form.w[3]; ++tap) {
                        const std::optional<uint64_t> xd = read(0, d, tap / form.w[3] / form.w[2]);
                        const std::optional<uint64_t> xh = read(1, h, tap / form.w[3] % form.w[2]);
                        const std::optional<uint64_t> xw = read(2, w, tap % form.w[3]);
                        if (!xd.has_value() || !xh.has_value() || !xw.has_value()) continue;
                        const uint64_t x = position(form.x, n, *xd, *xh, *xw) * in;
                        const uint64_t y = position(form.y, n, d, h, w) * out;
                        for (uint64_t k = 0; k < out; ++k)
                            for (uint64_t i = 0; i < group_inputs; ++i)
                                visit(x + k / group_outputs * group_inputs + i, (k * form.w[1] * form.w[2] * form.w[3] + tap) * group_inputs + i, y + k);
                    }
}

struct Passes {
    std::vector<float> y, dx, dw;
};
Passes passesOf(const ConvolutionForm& form, const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>& dy) {
    Passes of{std::vector<float>(dy.size()), std::vector<float>(x.size()), std::vector<float>(w.size())};
    forEachProduct(form, [&](uint64_t xi, uint64_t wi, uint64_t yi) {
        of.y[yi] += x[xi] * w[wi];
        of.dx[xi] += dy[yi] * w[wi];
        of.dw[wi] += x[xi] * dy[yi];
    });
    return of;
}

std::vector<float> turned(const FilterTurn& turn, const std::vector<float>& filter) {
    std::vector<float> of(filter.size());
    for (uint64_t e = 0; e < of.size(); ++e) of[e] = filter[turnedFilterSource<uint64_t>(e, turn.outputs / turn.groups, turn.taps, turn.group_inputs)];
    return of;
}

// Whole numbers, so that sums of their products are exact in FP32, and in what a tensor core computes.
std::vector<float> values(uint64_t count, uint32_t seed) {
    std::mt19937 generator(seed);
    std::vector<float> of(count);
    for (float& value : of) value = static_cast<float>(static_cast<int>(generator() % 9) - 4);
    return of;
}

// The convolutions that have every kind of form between them.
struct Case {
    std::string name;
    ConvolutionForm convolution;
    std::vector<std::string> forms;
};
std::vector<Case> cases() {
    const Axis same{6, 3, 1, 1, 1, 1};
    return {
        {"3x3 in groups, unequal zeros", convolution({same, {7, 4, 1, 1, 0, 2}}, 4, 6, 2), {"as it is", "as it is turned round"}},
        {"3x3 at stride 2", convolution({{6, 3, 2, 1, 1, 1}, {6, 3, 2, 1, 1, 1}}, 4, 6), {"as it is"}},
        {"of rank 1, dilated", convolution({{9, 3, 1, 2, 2, 1}, {1}}, 4, 6),
         {"as it is", "along the other axis", "as it is turned round", "along the other axis turned round"}},
        {"1x3x3", convolution({{4}, same, same}, 4, 6), {"as it is", "of rank 2", "as it is turned round", "of rank 2 turned round"}},
        {"3x1x1", convolution({same, {4}, {5}}, 4, 6), {"as it is", "of rank 2", "as it is turned round", "of rank 2 turned round"}},
        {"3x1x1 at stride 2", convolution({{6, 3, 2, 1, 1, 1}, {4}, {5}}, 4, 6), {"as it is", "of rank 2"}},
        {"3x3x3 in groups", convolution({same, same, same}, 4, 4, 2), {"as it is", "as it is turned round"}},
        {"1x1x1", convolution({{4}, {5}, {6}}, 4, 6), {"as it is"}},
    };
}

Tensor onGpu(const std::vector<uint64_t>& dims, const std::vector<float>& of, DataType dtype, Stream& stream) {
    Tensor host(TensorPlacement(TensorPlacement::MemDevices::CPU), TensorDescriptor(DataType::FP32, dims));
    std::copy(of.begin(), of.end(), static_cast<float*>(host.getMemPtr()));
    Tensor floats(TensorPlacement(TensorPlacement::MemDevices::GPU, 0), host.getDescriptor());
    floats.copyFromAsync(host, stream);
    Tensor tensor = floats;
    if (dtype != DataType::FP32) {
        tensor = Tensor(floats.getPlacement(), TensorDescriptor(dtype, dims));
        tensor.copyFromAsync(floats, stream);
    }
    stream.synchronize();
    return tensor;
}

std::vector<float> onHost(const Tensor& tensor, Stream& stream) {
    Tensor floats = tensor;
    if (tensor.getDataType() != DataType::FP32) {
        floats = Tensor(tensor.getPlacement(), TensorDescriptor(DataType::FP32, tensor.getDimensions()));
        floats.copyFromAsync(tensor, stream);
    }
    Tensor host(TensorPlacement(TensorPlacement::MemDevices::CPU), floats.getDescriptor());
    host.copyFromAsync(floats, stream);
    stream.synchronize();
    const auto* const at = static_cast<const float*>(host.getMemPtr());
    return std::vector<float>(at, at + host.getTotalNumElements());
}

// As near as the type holds them: 2^-8 of a value in BF16, and what a fast algorithm of cuDNN's rounds in FP32.
void expectNear(const std::vector<float>& actual, const std::vector<float>& expected, DataType dtype, const char* what) {
    ASSERT_EQ(actual.size(), expected.size()) << what;
    size_t off = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const float tolerance = (dtype == DataType::FP32 ? 1.0e-4F : 0x1p-8F) * std::max(1.0F, std::fabs(expected[i]));
        if (std::fabs(actual[i] - expected[i]) > tolerance && off++ < 3) ADD_FAILURE() << what << " at " << i << ": " << actual[i] << ", not " << expected[i];
    }
    EXPECT_EQ(off, 0U) << what;
}

Expression expressionOf(const ConvolutionForm& form, std::optional<DataType> filter_gradient = std::nullopt) {
    const auto at = [](const std::vector<int64_t>& of, size_t axis) { return static_cast<int32_t>(of[axis]); };
    const Expression input = Expression::input("input"), filter = Expression::input("filter", std::nullopt, std::nullopt, filter_gradient);
    if (form.strides.size() == 2) {
        ConvolutionSpatial2d spatial;
        spatial.stride_h = at(form.strides, 0), spatial.stride_w = at(form.strides, 1);
        spatial.dilation_h = at(form.dilations, 0), spatial.dilation_w = at(form.dilations, 1);
        spatial.pre_padding_h = at(form.pre_padding, 0), spatial.pre_padding_w = at(form.pre_padding, 1);
        spatial.post_padding_h = at(form.post_padding, 0), spatial.post_padding_w = at(form.post_padding, 1);
        return Expression::conv2d(input, filter, spatial, std::nullopt, std::nullopt, form.groups);
    }
    ConvolutionSpatial3d spatial;
    spatial.stride_d = at(form.strides, 0), spatial.stride_h = at(form.strides, 1), spatial.stride_w = at(form.strides, 2);
    spatial.dilation_d = at(form.dilations, 0), spatial.dilation_h = at(form.dilations, 1), spatial.dilation_w = at(form.dilations, 2);
    spatial.pre_padding_d = at(form.pre_padding, 0), spatial.pre_padding_h = at(form.pre_padding, 1), spatial.pre_padding_w = at(form.pre_padding, 2);
    spatial.post_padding_d = at(form.post_padding, 0), spatial.post_padding_h = at(form.post_padding, 1), spatial.post_padding_w = at(form.post_padding, 2);
    return Expression::conv3d(input, filter, spatial, std::nullopt, std::nullopt, form.groups);
}

}  // namespace

TEST(ConvolutionForms, AConvolutionHasTheFormsItsAxesAllow) {
    for (const Case& test : cases()) EXPECT_EQ(namesOf(convolutionForms(test.convolution)), test.forms) << test.name;
    // More zeros than the filter reaches cannot be turned round.
    EXPECT_EQ(namesOf(convolutionForms(convolution({{6, 3, 1, 1, 3, 0}, {6, 3, 1, 1, 1, 1}}, 4, 4))), (std::vector<std::string>{"as it is"}));
    ConvolutionForm wrong = convolution({{6, 3}, {6, 3}}, 4, 4);
    wrong.groups = 3;
    EXPECT_THROW((void)convolutionForms(wrong), std::invalid_argument);
}

// Each form's sums, on the tensors where they lie, are the convolution's and its gradients.
TEST(ConvolutionForms, EveryFormIsTheSameArithmeticOnTheSameTensors) {
    for (const Case& test : cases()) {
        const ConvolutionForm& layer = test.convolution;
        const std::vector<float> x = values(product(layer.x), 1), w = values(product(layer.w), 2), dy = values(product(layer.y), 3);
        const Passes expected = passesOf(layer, x, w, dy);
        for (const ConvolutionForm& form : convolutionForms(layer)) {
            SCOPED_TRACE(test.name + ", " + form.name);
            // Its extents are those its zeros give.
            for (size_t axis = 0; axis < form.strides.size(); ++axis) {
                const int64_t reach = form.dilations[axis] * (static_cast<int64_t>(form.w[axis + 1]) - 1);
                const int64_t padded = static_cast<int64_t>(form.x[axis + 1]) + form.pre_padding[axis] + form.post_padding[axis];
                EXPECT_EQ((padded - reach - 1) / form.strides[axis] + 1, static_cast<int64_t>(form.y[axis + 1])) << axis;
            }
            if (!form.turned) {
                const Passes passes = passesOf(form, x, w, dy);
                EXPECT_EQ(passes.y, expected.y);
                EXPECT_EQ(passes.dx, expected.dx);
                EXPECT_EQ(passes.dw, expected.dw);
                continue;
            }
            // Turned round: dy is what it reads, and x the gradient at its output.
            EXPECT_EQ(turned(form.turn().back(), turned(form.turn(), w)), w);
            const Passes passes = passesOf(form, dy, turned(form.turn(), w), x);
            EXPECT_EQ(passes.dx, expected.y);
            EXPECT_EQ(passes.y, expected.dx);
            EXPECT_EQ(turned(form.turn().back(), passes.dw), expected.dw);
        }
    }
}

// A tensor's elements in that order.
std::vector<float> ordered(const TensorOrder& order, const std::vector<float>& of) {
    std::vector<float> to(product(order.dims));
    for (uint64_t e = 0; e < to.size(); ++e) {
        uint64_t from = 0, rest = e;
        for (size_t axis = order.dims.size(); axis-- > 0; rest /= order.dims[axis]) from += rest % order.dims[axis] * order.strides[axis];
        to[e] = of.at(from);
    }
    return to;
}

TEST(ConvolutionForms, AFilterGradientIsAForwardWithTheExamplesAsChannels) {
    for (const Case& test : cases()) {
        SCOPED_TRACE(test.name);
        const ConvolutionForm& layer = test.convolution;
        const std::vector<float> x = values(product(layer.x), 1), w = values(product(layer.w), 2), dy = values(product(layer.y), 3);
        const std::optional<ConvolutionForm> exchanged = filterGradientAsForward(layer);
        ASSERT_TRUE(exchanged.has_value());
        const ConvolutionForm::Exchange exchange = exchanged->exchange();
        const std::vector<float> data = ordered(exchange.x, x), filter = ordered(exchange.dy, dy);
        ASSERT_EQ(data.size(), x.size());
        ASSERT_EQ(filter.size(), dy.size());
        const std::vector<float> sums = passesOf(*exchanged, data, filter, std::vector<float>(product(exchanged->y))).y;
        EXPECT_EQ(ordered(exchange.dw, sums), passesOf(layer, x, w, dy).dw);
    }
    // A 1x1 at stride 2 leaves out the last of an even size's positions.
    EXPECT_FALSE(filterGradientAsForward(convolution({{6, 1, 2}, {6, 1, 2}}, 4, 6)).has_value());
    EXPECT_THROW((void)cases().front().convolution.exchange(), std::logic_error);
}

TEST(ConvolutionForms, TheTurnOnTheGpuIsTheHosts) {
    if (!hasGpu()) GTEST_SKIP() << "A CUDA device is required.";
    Stream stream(0);
    for (const FilterTurn& turn : {FilterTurn{6, 27, 5, 1}, FilterTurn{12, 9, 7, 3}, FilterTurn{64, 9, 32, 1}, FilterTurn{1, 1, 1, 1}}) {
        for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
            const std::vector<float> filter = values(turn.elements(), 7);
            const Tensor from = onGpu({turn.elements()}, filter, dtype, stream);
            Tensor to(from.getPlacement(), from.getDescriptor()), again(from.getPlacement(), from.getDescriptor());
            const uint32_t bytes = dtype == DataType::FP32 ? 4 : 2;
            launchFilterTurn(turn, from.getMemPtr(), to.getMemPtr(), bytes, stream);
            launchFilterTurn(turn.back(), to.getMemPtr(), again.getMemPtr(), bytes, stream);
            EXPECT_EQ(onHost(to, stream), turned(turn, filter));
            EXPECT_EQ(onHost(again, stream), filter);
        }
    }
    EXPECT_THROW(launchFilterTurn(FilterTurn{6, 27, 5, 1}, nullptr, nullptr, 1, stream), std::invalid_argument);
    EXPECT_THROW(launchFilterTurn(FilterTurn{6, 27, 5, 4}, nullptr, nullptr, 4, stream), std::invalid_argument);
}

// The stages run each form where it is asked for, more than once (a plan replays as a CUDA graph from its third run), and give
// the convolution's values.
TEST(ConvolutionForms, AStampedPassRunsEachForm) {
    if (!hasGpu()) GTEST_SKIP() << "A CUDA device is required.";
    Stream stream(0);
    for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
        for (const Case& test : cases()) {
            if (dtype == DataType::BF16 && test.forms.size() < 4) continue;
            const ConvolutionForm& layer = test.convolution;
            const std::vector<float> x = values(product(layer.x), 1), w = values(product(layer.w), 2), dy = values(product(layer.y), 3);
            const Passes expected = passesOf(layer, x, w, dy);
            const FusedEquation forward = FusedEquation::compile(Expression::outputs({{"output", expressionOf(layer)}}).physicalOutputs(), 0);
            const FusedEquation backward = forward.compileBackward({"input", "filter"}, std::optional<std::string>{"doutput"});
            const Tensor input = onGpu(layer.x, x, dtype, stream), filter = onGpu(layer.w, w, dtype, stream), doutput = onGpu(layer.y, dy, dtype, stream);
            for (const std::string& form : test.forms) {
                SCOPED_TRACE(test.name + ", " + form + (dtype == DataType::FP32 ? ", FP32" : ", BF16"));
                const ScopedConvolutionFormForTests only(form);
                StampedExecutionPlan y = forward.stamp({{"input", input}, {"filter", filter}}, stream);
                StampedExecutionPlan gradients = backward.stamp({{"input", input}, {"filter", filter}, {"doutput", doutput}}, stream);
                for (int run = 0; run < 4; ++run) {
                    y.run();
                    gradients.run();
                    stream.synchronize();
                    expectNear(onHost(y.output("output"), stream), expected.y, dtype, "y");
                    expectNear(onHost(gradients.output("input_grad"), stream), expected.dx, dtype, "dX");
                    expectNear(onHost(gradients.output("filter_grad"), stream), expected.dw, dtype, "dW");
                }
                EXPECT_EQ(onHost(filter, stream), w) << "the layer's filter is read alone";
                const bool turns = form.ends_with("turned round");
                for (const auto& diagnostic : gradients.convolutionOwnershipDiagnostics()) EXPECT_EQ(diagnostic.form, form);
                // A forward has no turned form: it chooses among the others.
                for (const auto& diagnostic : y.convolutionOwnershipDiagnostics()) {
                    if (turns) {
                        EXPECT_FALSE(diagnostic.form.ends_with("turned round"));
                    } else {
                        EXPECT_EQ(diagnostic.form, form);
                    }
                }
            }
        }
    }
}

// What cuDNN runs as a forward (the layer's, and its input gradient turned round) is also asked for as a graph of any size, whose
// kernels are kept: the second size here finds the first one's.
TEST(ConvolutionForms, AForwardIsAskedForOfAnySizeAsWell) {
    if (!hasGpu()) GTEST_SKIP() << "A CUDA device is required.";
    if (cudnnGetVersion() < 90500) GTEST_SKIP() << "This cuDNN has no kernel cache.";
    Stream stream(0);
    const std::string any_size = kAnySizeForm;
    for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
        for (const uint64_t size : {uint64_t{8}, uint64_t{12}}) {
            SCOPED_TRACE((dtype == DataType::FP32 ? "FP32 at " : "BF16 at ") + std::to_string(size));
            const ConvolutionForm layer = convolution({{size, 3, 1, 1, 1, 1}, {size, 3, 1, 1, 1, 1}}, 96, 96, 2);
            const std::vector<float> x = values(product(layer.x), 1), w = values(product(layer.w), 2), dy = values(product(layer.y), 3);
            const Passes expected = passesOf(layer, x, w, dy);
            const FusedEquation forward = FusedEquation::compile(Expression::outputs({{"output", expressionOf(layer)}}).physicalOutputs(), 0);
            const FusedEquation backward = forward.compileBackward({"input", "filter"}, std::optional<std::string>{"doutput"});
            const Tensor input = onGpu(layer.x, x, dtype, stream), filter = onGpu(layer.w, w, dtype, stream), doutput = onGpu(layer.y, dy, dtype, stream);
            const auto run = [&](StampedExecutionPlan plan, const std::string& form, const char* output, const std::vector<float>& values_expected) {
                for (int times = 0; times < 4; ++times) {
                    plan.run();
                    stream.synchronize();
                    expectNear(onHost(plan.output(output), stream), values_expected, dtype, output);
                }
                const auto diagnostics = plan.convolutionOwnershipDiagnostics();
                EXPECT_EQ(std::count_if(diagnostics.begin(), diagnostics.end(), [&](const auto& of) { return of.form == form; }), 1);
            };
            {
                const ScopedConvolutionFormForTests only("as it is" + any_size);
                run(forward.stamp({{"input", input}, {"filter", filter}}, stream), "as it is" + any_size, "output", expected.y);
            }
            const ScopedConvolutionFormForTests only("as it is turned round" + any_size);
            StampedExecutionPlan gradients = backward.stamp({{"input", input}, {"filter", filter}, {"doutput", doutput}}, stream);
            run(std::move(gradients), "as it is turned round" + any_size, "input_grad", expected.dx);  // (its dW is in another form)
        }
    }
}

// The stage runs a grouped filter gradient with the examples as the channels, x and dY written over in its workspace and dW read
// from there, for a second size with the first one's kernels.
TEST(ConvolutionForms, AGroupedFilterGradientIsAskedForWithTheExamplesAsChannels) {
    if (!hasGpu()) GTEST_SKIP() << "A CUDA device is required.";
    if (cudnnGetVersion() < 90500) GTEST_SKIP() << "This cuDNN has no kernel cache.";
    Stream stream(0);
    const std::string form = std::string(kExchangedForm) + kAnySizeForm;
    const auto same = [](uint64_t size, int64_t stride) { return Axis{size, 3, stride, 1, 1, 1}; };
    const std::vector<std::pair<std::string, ConvolutionForm>> layers = {
        {"3x3 at 7x7", convolution({same(7, 1), same(7, 1)}, 64, 96, 4, 8)},
        {"3x3 at 9x7", convolution({same(9, 1), same(7, 1)}, 64, 96, 4, 8)},
        {"3x3 at stride 2", convolution({same(8, 2), same(8, 2)}, 64, 64, 4, 8)},
        {"3x3x3 at 2x7x7", convolution({same(2, 1), same(7, 1), same(7, 1)}, 128, 128, 8, 8)},
        {"3x3x3 at stride 2", convolution({same(4, 2), same(8, 2), same(8, 2)}, 128, 128, 8, 8)},
    };
    for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
        for (const auto& [name, layer] : layers) {
            SCOPED_TRACE(name + (dtype == DataType::FP32 ? ", FP32" : ", BF16"));
            const std::vector<float> x = values(product(layer.x), 1), w = values(product(layer.w), 2), dy = values(product(layer.y), 3);
            const std::vector<float> expected = passesOf(layer, x, w, dy).dw;
            const FusedEquation backward = FusedEquation::compile(Expression::outputs({{"output", expressionOf(layer)}}).physicalOutputs(), 0)
                                               .compileBackward({"input", "filter"}, std::optional<std::string>{"doutput"});
            const Tensor input = onGpu(layer.x, x, dtype, stream), doutput = onGpu(layer.y, dy, dtype, stream), filter = onGpu(layer.w, w, dtype, stream);
            const ScopedConvolutionFormForTests only(form);
            StampedExecutionPlan gradients = backward.stamp({{"input", input}, {"filter", filter}, {"doutput", doutput}}, stream);
            for (int run = 0; run < 4; ++run) {
                gradients.run();
                stream.synchronize();
                expectNear(onHost(gradients.output("filter_grad"), stream), expected, dtype, "dW");
            }
            // The layer's own are as they were.
            EXPECT_EQ(onHost(input, stream), x);
            EXPECT_EQ(onHost(doutput, stream), dy);
            const auto diagnostics = gradients.convolutionOwnershipDiagnostics();
            EXPECT_EQ(std::count_if(diagnostics.begin(), diagnostics.end(), [&](const auto& of) { return of.form == form; }), 1);  // (its dX is in another)
        }
    }
}

// The power of a channel puts the root of its squares' sum under the bound, by less than a factor of two.
TEST(ScaledFp16, APowerPutsAChannelsNormUnderTheBound) {
    const double bound = std::ldexp(1.0, kScaledNormExponent);
    for (const float sum : {0x1p-48F, 1.0e-6F, 0.99F, 1.0F, 1.01F, 2.0F, 3.9F, 4.0F, 4.3e9F, 9.0e18F}) {
        const double norm = std::ldexp(std::sqrt(static_cast<double>(sum)), scaledFp16Exponent(sum));
        EXPECT_LT(norm, bound) << sum;
        EXPECT_GE(norm, bound / 2) << sum;
    }
    // Of zeros, and of what is not finite: the values as they are.
    EXPECT_EQ(scaledFp16Exponent(0.0F), 0);
    EXPECT_EQ(scaledFp16Exponent(std::numeric_limits<float>::infinity()), 0);
    EXPECT_EQ(scaledFp16Exponent(std::numeric_limits<float>::quiet_NaN()), 0);
}

namespace {

struct FilterGradientRun {
    std::vector<float> dw;
    std::string form;
    DataType dtype = DataType::FP32;
};
// The filter gradient of tensors of `dtype`, asked for in `gradient_dtype`.
FilterGradientRun filterGradientOf(const ConvolutionForm& layer, const std::vector<float>& x, const std::vector<float>& dy, DataType dtype,
                                   DataType gradient_dtype, Stream& stream) {
    const FusedEquation backward = FusedEquation::compile(Expression::outputs({{"output", expressionOf(layer, gradient_dtype)}}).physicalOutputs(), 0)
                                       .compileBackward({"filter"}, std::optional<std::string>{"doutput"});
    const Tensor input = onGpu(layer.x, x, dtype, stream), doutput = onGpu(layer.y, dy, dtype, stream);
    const Tensor filter = onGpu(layer.w, std::vector<float>(product(layer.w)), dtype, stream);
    StampedExecutionPlan gradient = backward.stamp({{"input", input}, {"filter", filter}, {"doutput", doutput}}, stream);
    FilterGradientRun of;
    for (int run = 0; run < 4; ++run) {  // (a plan may replay as a CUDA graph from its third run)
        gradient.run();
        stream.synchronize();
        of.dw = onHost(gradient.output("filter_grad"), stream);
    }
    of.dtype = gradient.output("filter_grad").getDataType();
    for (const auto& diagnostic : gradient.convolutionOwnershipDiagnostics()) of.form = diagnostic.form;
    return of;
}

// Those of cases() that have a group's worth of channels or more, a stride, another rank, a turn.
std::vector<ConvolutionForm> scaledFp16Layers() {
    const auto same = [](uint64_t size, int64_t stride) { return Axis{size, 3, stride, 1, 1, 1}; };
    return {convolution({same(12, 1), same(10, 1)}, 16, 24, 1, 4), convolution({same(12, 2), same(10, 2)}, 16, 24, 1, 4),
            convolution({same(12, 1), same(10, 1)}, 32, 48, 2, 4), convolution({{40, 3, 2, 1, 1, 1}, {1}}, 30, 18, 1, 4),
            convolution({same(6, 1), same(8, 1), same(8, 1)}, 8, 12, 1, 2), convolution({same(6, 1), {8}, {8}}, 8, 12, 1, 2),
            convolution({{6}, same(8, 1), same(8, 1)}, 8, 12, 1, 2)};
}

}  // namespace

// The FP32 filter gradient of FP16 tensors, in every form, where the sums are far out of FP16's range both ways: x's and dY's
// channels are 2^-12 to 2^10 of a few, with a channel of zeros in each.
TEST(ScaledFp16, AnFp16FilterGradientIsTheGradientWhateverTheChannelsSizes) {
    if (!hasGpu()) GTEST_SKIP() << "A CUDA device is required.";
    Stream stream(0);
    for (const ConvolutionForm& layer : scaledFp16Layers()) {
        const std::vector<float> x = values(product(layer.x), 1), dy = values(product(layer.y), 3);
        std::vector<float> scaled_x = x, scaled_dy = dy;
        const uint64_t in = layer.x.back(), out = layer.y.back(), group_outputs = out / layer.groups;
        const auto powerOf = [](uint64_t channel) { return static_cast<int>(channel * 17 % 23) - 12; };
        for (uint64_t e = 0; e < x.size(); ++e) scaled_x[e] = e % in == 1 ? 0.0F : std::ldexp(x[e], powerOf(e % in));
        for (uint64_t e = 0; e < dy.size(); ++e) scaled_dy[e] = e % out == 2 ? 0.0F : std::ldexp(dy[e], powerOf(e % out + 5));
        const std::vector<float> dw = passesOf(layer, x, std::vector<float>(product(layer.w)), dy).dw;
        for (const ConvolutionForm& of_layer : convolutionForms(layer)) {
            const std::string form = of_layer.name + kScaledFp16Form;
            SCOPED_TRACE(form + ", " + std::to_string(in) + " > " + std::to_string(out) + " in " + std::to_string(layer.groups) + " groups, rank " +
                         std::to_string(layer.strides.size()));
            const ScopedConvolutionFormForTests only(form);
            const FilterGradientRun of = filterGradientOf(layer, scaled_x, scaled_dy, DataType::FP16, DataType::FP32, stream);
            EXPECT_EQ(of.form, form);
            EXPECT_EQ(of.dtype, DataType::FP32);
            ASSERT_EQ(of.dw.size(), dw.size());
            const uint64_t group_inputs = layer.w.back(), row = dw.size() / out;
            size_t off = 0;
            float largest = 0.0F;
            for (uint64_t e = 0; e < dw.size(); ++e) {
                const uint64_t output = e / row, input = output / group_outputs * group_inputs + e % group_inputs;
                // Whole numbers have to come out as they are but for the rounding to FP16, and for what a fast algorithm rounds.
                const float unit = input == 1 || output == 2 ? 0.0F : std::ldexp(1.0F, powerOf(input) + powerOf(output + 5)), expected = dw[e] * unit;
                const float tolerance = 0x1p-10F * std::fabs(expected) + 1.0e-2F * unit;
                if (!(std::fabs(of.dw[e] - expected) <= tolerance) && off++ < 3) ADD_FAILURE() << "dW at " << e << ": " << of.dw[e] << ", not " << expected;
                largest = std::max(largest, std::fabs(expected));
            }
            EXPECT_EQ(off, 0U);
            EXPECT_GT(largest, 65504.0F) << "within FP16's range";
        }
    }
}

// A value that is not finite reaches the gradient of its channel and no other's.
TEST(ScaledFp16, WhatIsNotFiniteReachesTheGradientOfItsChannel) {
    if (!hasGpu()) GTEST_SKIP() << "A CUDA device is required.";
    Stream stream(0);
    const ConvolutionForm layer = scaledFp16Layers().front();
    const std::string form = std::string("as it is") + kScaledFp16Form;
    const ScopedConvolutionFormForTests only(form);
    const std::vector<float> dy = values(product(layer.y), 3);
    for (const float value : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        std::vector<float> x = values(product(layer.x), 1);
        const uint64_t in = layer.x.back(), middle = (layer.x[2] * 6 + 5) * in + 3;  // every tap reads it
        x[middle] = value;
        const FilterGradientRun of = filterGradientOf(layer, x, dy, DataType::FP16, DataType::FP32, stream);
        EXPECT_EQ(of.form, form);
        for (uint64_t e = 0; e < of.dw.size(); ++e) {
            if (e % in != 3) {
                EXPECT_TRUE(std::isfinite(of.dw[e])) << e;
            }
        }
        EXPECT_TRUE(std::any_of(of.dw.begin(), of.dw.end(), [](float dw) { return !std::isfinite(dw); }));
    }
}

// FP32 is FP32, and a gradient that is stored in FP16 is cuDNN's own.
TEST(ScaledFp16, NoOtherGradientIsScaled) {
    if (!hasGpu()) GTEST_SKIP() << "A CUDA device is required.";
    Stream stream(0);
    const ConvolutionForm layer = scaledFp16Layers().front();
    const std::vector<float> x = values(product(layer.x), 1), dy = values(product(layer.y), 3);
    for (const DataType dtype : {DataType::FP32, DataType::FP16, DataType::BF16}) {
        const FilterGradientRun of = filterGradientOf(layer, x, dy, dtype, dtype, stream);
        EXPECT_EQ(of.dtype, dtype);
        EXPECT_FALSE(of.form.empty());
        EXPECT_EQ(of.form.find("FP16"), std::string::npos) << of.form;
    }
}

// The bias's gradient in FP32, of FP16 tensors: the reduction writes it, so its sums may leave FP16's range and nothing runs
// behind it.
TEST(ScaledFp16, AnFp16LayersBiasGradientIsTheReductionsInFp32) {
    if (!hasGpu()) GTEST_SKIP() << "A CUDA device is required.";
    Stream stream(0);
    constexpr uint64_t kBatch = 4, kHeight = 12, kWidth = 10, kIn = 16, kOut = 24;
    const Expression x = Expression::input("input", DataType::FP16, DataType::FP16);
    const Expression w = Expression::input("filter", DataType::FP16, DataType::FP16, DataType::FP32);
    const Expression b = Expression::input("bias", DataType::FP16, DataType::FP16, DataType::FP32);
    ConvolutionSpatial2d same;
    same.pre_padding_h = same.post_padding_h = same.pre_padding_w = same.post_padding_w = 1;
    const Expression y =
        (Expression::conv2d(x, w, same, DataType::FP16, DataType::FP16) + b.unsqueeze({0, 1, 2})).withOutputDType(DataType::FP16);
    const FusedEquation backward =
        FusedEquation::compile(Expression::outputs({{"output", y}}).physicalOutputs(), 0).compileBackward({"input", "filter", "bias"}, std::optional<std::string>{"doutput"});
    // 200 (k + 1) at every position: a channel's sum over the 480 positions is 96000 (k + 1).
    std::vector<float> dy(kBatch * kHeight * kWidth * kOut);
    for (uint64_t e = 0; e < dy.size(); ++e) dy[e] = 200.0F * static_cast<float>(e % kOut + 1);
    const std::vector<uint64_t> x_dims = {kBatch, kHeight, kWidth, kIn}, y_dims = {kBatch, kHeight, kWidth, kOut}, w_dims = {kOut, 3, 3, kIn};
    StampedExecutionPlan gradient = backward.stamp({{"input", onGpu(x_dims, values(product(x_dims), 1), DataType::FP16, stream)},
                                                    {"filter", onGpu(w_dims, std::vector<float>(product(w_dims)), DataType::FP16, stream)},
                                                    {"bias", onGpu({kOut}, std::vector<float>(kOut), DataType::FP16, stream)},
                                                    {"doutput", onGpu(y_dims, dy, DataType::FP16, stream)}},
                                                   stream);
    gradient.run();
    stream.synchronize();
    EXPECT_EQ(gradient.output("bias_grad").getDataType(), DataType::FP32);
    const std::vector<float> db = onHost(gradient.output("bias_grad"), stream);
    ASSERT_EQ(db.size(), kOut);
    for (uint64_t k = 0; k < kOut; ++k) EXPECT_EQ(db[k], 96000.0F * static_cast<float>(k + 1)) << k;
    std::vector<std::string> stages = gradient.stageKindNames();
    std::sort(stages.begin(), stages.end());
    EXPECT_EQ(stages, (std::vector<std::string>{"ConvolutionBackward", "ConvolutionBackward", "Reduction"}));
}

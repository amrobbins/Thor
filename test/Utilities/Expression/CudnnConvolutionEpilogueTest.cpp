#include "Utilities/Expression/CudnnConvolutionEpilogue.h"

#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusableKernels.h"

#include "gtest/gtest.h"

#include <cmath>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

// The epilogue of a convolution as cuDNN's graph gets it, against the arithmetic it stands for. That cuDNN computes it is
// NetworkKernelFusionTest's (AConvolutionRunsWithWhatFollowsItInOneGraph).
namespace ThorImplementation {
namespace {

using Op = CudnnEpilogue::Op;
using Kind = CudnnEpilogue::Value::Kind;
constexpr uint64_t kChannels = 8, kElements = 5 * kChannels;

FusableTensor rows(const std::string& name, DataType dtype = DataType::FP32) { return {name, dtype, kElements, {}}; }
FusableTensor channels(const std::string& name) { return {name, DataType::FP32, kChannels, {}}; }
Expression in(const char* name) { return Expression::input(name); }

FusableKernel kernel(const std::string& label, const Expression& value, const std::map<std::string, FusableTensor>& inputs, const std::string& to) {
    return fusablePointwise(label, Expression::outputs({{"y", value}}).physicalOutputs(), inputs, {{"y", rows(to)}}, kChannels);
}

double computed(const CudnnEpilogue::Step& step, double a, double b) {
    switch (step.op) {
        case Op::Add: return a + b;
        case Op::Subtract: return a - b;
        case Op::Multiply: return a * b;
        case Op::Divide: return a / b;
        case Op::Maximum: return std::max(a, b);
        case Op::Minimum: return std::min(a, b);
        case Op::Negate: return -a;
        case Op::Absolute: return std::fabs(a);
        case Op::Exponential: return std::exp(a);
        case Op::Logarithm: return std::log(a);
        case Op::SquareRoot: return std::sqrt(a);
        case Op::Sine: return std::sin(a);
        case Op::Cosine: return std::cos(a);
        case Op::Tangent: return std::tan(a);
        case Op::Floor: return std::floor(a);
        case Op::Ceiling: return std::ceil(a);
        case Op::ErrorFunction: return std::erf(a);
        case Op::Sigmoid: return 1.0 / (1.0 + std::exp(-a));
        case Op::Tanh: return std::tanh(a);
        case Op::Relu: return a < 0.0 ? a * step.slope : std::min<double>(a, step.most.value_or(INFINITY));
        case Op::Gelu: return a * 0.5 * std::erfc(-a / std::sqrt(2.0));
        case Op::Swish: return a / (1.0 + std::exp(-a));
    }
    return NAN;
}

// The epilogue's outputs, by tensor, where the sums are `sums` and each input is as given.
std::map<std::string, double> outputsOf(const CudnnEpilogue& epilogue, double sums, const std::map<std::string, double>& inputs) {
    std::vector<double> steps;
    const auto of = [&](const CudnnEpilogue::Value& value) {
        return value.kind == Kind::Sums ? sums : value.kind == Kind::Input ? inputs.at(epilogue.inputs.at(value.index).tensor) : value.kind == Kind::Step ? steps.at(value.index) : value.constant;
    };
    for (const CudnnEpilogue::Step& step : epilogue.steps) steps.push_back(computed(step, of(step.a), step.b.has_value() ? of(*step.b) : 0.0));
    std::map<std::string, double> outputs;
    for (const CudnnEpilogue::Output& output : epilogue.outputs) outputs[output.tensor] = of(output.value);
    return outputs;
}

CudnnEpilogueFound found(const std::vector<FusableKernel>& kernels, const std::set<std::string>& stored) { return cudnnEpilogueOf(kernels, "sums", kElements, kChannels, stored); }

TEST(CudnnConvolutionEpilogue, ActivationsAreTheOperationsCudnnNames) {
    struct Case {
        const char* name;
        Expression value;
        Op op;
        std::optional<float> most;
        float slope;
    };
    for (const Case& c : std::vector<Case>{{"relu", in("a").relu(), Op::Relu, {}, 0.0F},
                                           {"relu6", in("a").relu6(), Op::Relu, 6.0F, 0.0F},
                                           {"leaky relu", in("a").leakyRelu(0.125), Op::Relu, {}, 0.125F},
                                           {"gelu", in("a").gelu(), Op::Gelu, {}, 0.0F},
                                           {"swish", in("a").swish(), Op::Swish, {}, 0.0F},
                                           {"sigmoid", in("a").sigmoid(), Op::Sigmoid, {}, 0.0F},
                                           {"tanh", in("a").tanh(), Op::Tanh, {}, 0.0F}}) {
        SCOPED_TRACE(c.name);
        const CudnnEpilogueFound one = found({kernel("activation", c.value, {{"a", rows("sums")}}, "y")}, {"y"});
        ASSERT_TRUE(one.epilogue.has_value()) << one.why_not;
        ASSERT_EQ(one.epilogue->steps.size(), 1u);
        const CudnnEpilogue::Step& step = one.epilogue->steps.front();
        EXPECT_EQ(step.op, c.op);
        EXPECT_EQ(step.most, c.most);
        EXPECT_EQ(step.slope, c.slope);
        EXPECT_EQ(step.a.kind, Kind::Sums);
        EXPECT_FALSE(step.b.has_value());
        EXPECT_TRUE(one.epilogue->inputs.empty());
    }
}

// [+ bias] [+ skip] [relu], three kernels, the sum before the ReLU stored for a backward; and a convolution's layer scale.
TEST(CudnnConvolutionEpilogue, KernelsOfSeveralLayersAreOneEpilogue) {
    const std::vector<FusableKernel> residual = {kernel("bias", in("a") + in("b"), {{"a", rows("sums")}, {"b", channels("bias")}}, "biased"),
                                                 kernel("add", in("a") + in("b"), {{"a", rows("biased")}, {"b", rows("skip", DataType::BF16)}}, "sum"),
                                                 kernel("relu", in("a").relu(), {{"a", rows("sum")}}, "y")};
    const CudnnEpilogueFound one = found(residual, {"sum", "y"});
    ASSERT_TRUE(one.epilogue.has_value()) << one.why_not;
    ASSERT_EQ(one.epilogue->inputs.size(), 2u);
    EXPECT_EQ(one.epilogue->steps.size(), 3u);
    for (const CudnnEpilogue::Input& input : one.epilogue->inputs) {
        EXPECT_EQ(input.by_channel, input.tensor == "bias");
        EXPECT_EQ(input.dtype, input.tensor == "bias" ? DataType::FP32 : DataType::BF16);
    }
    for (const double sums : {-3.0, 0.25, 7.0}) {
        const std::map<std::string, double> outputs = outputsOf(*one.epilogue, sums, {{"bias", 0.5}, {"skip", -1.25}});
        ASSERT_EQ(outputs.size(), 2u);
        EXPECT_DOUBLE_EQ(outputs.at("sum"), sums - 0.75);
        EXPECT_DOUBLE_EQ(outputs.at("y"), std::max(sums - 0.75, 0.0));
    }

    const CudnnEpilogueFound scaled = found({kernel("scale", (in("a") + in("b")) * in("s") - in("k").tanh() * 2.0, {{"a", rows("sums")}, {"b", channels("bias")}, {"s", channels("scale")}, {"k", rows("skip")}}, "y")}, {"y"});
    ASSERT_TRUE(scaled.epilogue.has_value()) << scaled.why_not;
    EXPECT_NEAR(outputsOf(*scaled.epilogue, 1.5, {{"bias", 0.5}, {"scale", 0.25}, {"skip", 0.3}}).at("y"), 0.5 - 2.0 * std::tanh(0.3), 1e-9);
    EXPECT_NE(scaled.epilogue->key(), one.epilogue->key());
}

// What the kernels are called and their tensors' names are nothing to cuDNN: equal blocks of a network have one plan.
TEST(CudnnConvolutionEpilogue, TheKeyIsOfWhatIsComputed) {
    const auto keyOf = [](const std::string& skip, const std::string& to, const Expression& value) {
        const CudnnEpilogueFound one = found({kernel("k_" + to, value, {{"a", rows("sums")}, {"b", rows(skip)}}, to)}, {to});
        return one.epilogue.has_value() ? one.epilogue->key() : one.why_not;
    };
    const std::string key = keyOf("s", "y", (in("a") + in("b")).relu());
    EXPECT_EQ(keyOf("other", "z", (in("a") + in("b")).relu()), key);
    EXPECT_NE(keyOf("s", "y", (in("a") - in("b")).relu()), key);
    EXPECT_NE(keyOf("s", "y", (in("a") + in("b")).relu6()), key);
    EXPECT_NE(keyOf("s", "y", (in("a") + in("b")).leakyRelu(0.2)), key);
}

TEST(CudnnConvolutionEpilogue, WhatCudnnDoesNotHaveIsSaid) {
    const FusableKernel relu = kernel("relu", in("a").relu(), {{"a", rows("sums")}}, "y");
    // An operation it has not.
    const CudnnEpilogueFound unknown = found({kernel("asinh", in("a").asinh(), {{"a", rows("sums")}}, "y")}, {"y"});
    EXPECT_FALSE(unknown.epilogue.has_value());
    EXPECT_NE(unknown.why_not.find("cuDNN's graph has no"), std::string::npos) << unknown.why_not;
    // A dtype.
    EXPECT_FALSE(found({kernel("add", in("a") + in("b"), {{"a", rows("sums")}, {"b", rows("skip", DataType::FP8_E4M3)}}, "y")}, {"y"}).epilogue.has_value());
    // A kernel that its author wrote.
    FusableKernel written = relu;
    written.values = nullptr;
    EXPECT_FALSE(found({written}, {"y"}).epilogue.has_value());
    // One that opted out.
    FusableKernel out = relu;
    out.source.opted_out = true;
    EXPECT_FALSE(found({out}, {"y"}).epilogue.has_value());
}

}  // namespace
}  // namespace ThorImplementation

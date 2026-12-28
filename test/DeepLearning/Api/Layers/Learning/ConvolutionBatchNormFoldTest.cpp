// A batch normalization folded into the convolution in front of it, at inference (ConvolutionEnd.h): Convolution1d,
// Convolution2d and Convolution3d placed as a network places them, against the definition of the two layers.

#include "DeepLearning/Api/Layers/Activations/Relu.h"
#include "DeepLearning/Api/Layers/Learning/Convolution1d.h"
#include "DeepLearning/Api/Layers/Learning/Convolution2d.h"
#include "DeepLearning/Api/Layers/Learning/Convolution3d.h"
#include "DeepLearning/Api/Layers/Utility/BatchNormalization.h"
#include "DeepLearning/Implementation/Layers/NeuralNetwork/BatchNormalization.h"
#include "Utilities/Expression/ConvNdLayerContest.h"
#include "Utilities/Expression/Fp8ConvolutionStage.h"
#include "test/DeepLearning/Api/Helpers/FeatureLayerTest.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <random>

using namespace std;
namespace Api = Thor;
namespace Impl = ThorImplementation;
using DataType = Impl::DataType;
using Api::FeatureLayerTest::copyTensorToCpu;
using Api::FeatureLayerTest::cpuPlacement;
using Api::FeatureLayerTest::expectAllClose;
using Api::FeatureLayerTest::findOnlyLayerOfType;
using Api::FeatureLayerTest::readCpuTensor;
using Api::FeatureLayerTest::runForward;
using Api::FeatureLayerTest::writeCpuTensor;

namespace {

// input -> convolution (no activation) -> BatchNormalization (with ReLU or none) -> "output", in the input's type
// throughout (an output of another type would put a TypeConverter between the pair and the output).
struct Shape {
    DataType dataType = DataType::FP32;
    vector<uint32_t> size = {6, 5};  // the input's spatial axes: one, two or three
    uint32_t C = 8, K = 16, R = 3, groups = 1, stride = 1;  // R taps, the same stride and R / 2 zeros an axis
    bool bias = false;  // the convolution's own
    bool relu = true;   // the normalization's activation
    // ReLU as a layer of its own behind the normalization (which then has no activation): an expression layer reads
    // what the folded convolution wrote, and the network's kernel fusion may join the two layers' kernels.
    bool reluLayer = false;
    bool fp8 = false;  // a Convolution2d's forward on block-scaled FP8
    // Values that FP8's blocks hold exactly, before the fold and after: eighths, and scales that are powers of two.
    bool dyadic = false;
    double epsilon = 1.0e-3;

    [[nodiscard]] uint64_t outputSize(size_t axis) const { return (size[axis] + 2 * (R / 2) - R) / stride + 1; }
    [[nodiscard]] vector<uint64_t> example() const {
        vector<uint64_t> dims(size.begin(), size.end());
        dims.push_back(C);
        return dims;
    }
    [[nodiscard]] uint64_t examples(uint64_t batch) const {
        for (const uint64_t dim : example()) batch *= dim;
        return batch;
    }
    [[nodiscard]] uint64_t weights() const { return static_cast<uint64_t>(K) * (C / groups) * static_cast<uint64_t>(std::pow(R, size.size()) + 0.5); }
};

// What the convolution's layer has behind its sums: nothing, as a pair's has, ReLU, or batchNormalization() and ReLU.
enum class Behind { Nothing, Relu, NormalizationAndRelu };

// Adds the layer reading x; y is its output. Returns its id.
uint64_t addConvolution(const Shape& shape, Api::Network& network, const Api::Tensor& x, Behind behind, Api::Tensor& y) {
    const auto finish = [&](auto& builder) {
        builder.network(network).featureInput(x).numOutputChannels(shape.K).groups(shape.groups).hasBias(shape.bias);
        if (behind == Behind::Nothing) {
            builder.noActivation();
        } else {
            builder.activation(Api::Relu::Builder().build());
        }
        if (behind == Behind::NormalizationAndRelu) builder.batchNormalization();
        const auto layer = builder.build();
        y = layer.getFeatureOutput().value();
        return layer.getId();
    };
    const uint32_t R = shape.R, pad = shape.R / 2, stride = shape.stride;
    if (shape.size.size() == 1) {
        Api::Convolution1d::Builder builder;
        builder.filterWidth(R).stride(stride).padding(pad, pad);
        return finish(builder);
    }
    if (shape.size.size() == 2) {
        Api::Convolution2d::Builder builder;
        builder.filterHeight(R).filterWidth(R).verticalStride(stride).horizontalStride(stride).padding(pad, pad, pad, pad);
        if (shape.fp8) builder.fp8BlockScaling({});
        return finish(builder);
    }
    Api::Convolution3d::Builder builder;
    builder.filterDepth(R).filterHeight(R).filterWidth(R).depthStride(stride).verticalStride(stride).horizontalStride(stride);
    builder.padding(pad, pad, pad, pad, pad, pad);
    return finish(builder);
}

struct Built {
    shared_ptr<Api::Network> network;
    uint64_t inputId = 0, convolutionId = 0, normalizationId = 0, outputId = 0;
};

Built build(const Shape& shape, const string& name) {
    Built built;
    built.network = make_shared<Api::Network>(name);
    Api::NetworkInput input =
        Api::NetworkInput::Builder().network(*built.network).name("input").dimensions(shape.example()).dataType(shape.dataType).build();
    Api::Tensor sums;
    built.convolutionId = addConvolution(shape, *built.network, input.getFeatureOutput().value(), Behind::Nothing, sums);
    Api::BatchNormalization::Builder normalizationBuilder;
    normalizationBuilder.network(*built.network).featureInput(sums).epsilon(shape.epsilon);
    if (shape.relu && !shape.reluLayer) normalizationBuilder.activation(Api::Relu::Builder().build());
    Api::BatchNormalization normalization = normalizationBuilder.build();
    Api::Tensor result = normalization.getFeatureOutput().value();
    if (shape.reluLayer) result = Api::Relu::Builder().network(*built.network).featureInput(result).build()->getFeatureOutput().value();
    Api::NetworkOutput output =
        Api::NetworkOutput::Builder().network(*built.network).name("output").inputTensor(result).dataType(shape.dataType).build();
    built.inputId = input.getId();
    built.normalizationId = normalization.getId();
    built.outputId = output.getId();
    return built;
}

struct Placed {
    shared_ptr<Api::PlacedNetwork> placedNetwork;
    shared_ptr<Impl::NetworkInput> input;
    shared_ptr<Impl::NetworkOutput> output;
    shared_ptr<Impl::CustomLayer> convolution;
    shared_ptr<Impl::BatchNormalization> normalization;
    [[nodiscard]] bool complete() const {
        return input != nullptr && output != nullptr && convolution != nullptr && normalization != nullptr;
    }
};

// Placed for inference: folded, as a placement is, or with THOR_BATCHNORM_FOLD=0, the two layers as they are built.
Placed place(const Built& built, uint32_t batchSize, bool fold) {
    Placed placed;
    if (!fold) setenv("THOR_BATCHNORM_FOLD", "0", 1);
    try {
        placed.placedNetwork = built.network->place(batchSize, /*inferenceOnly=*/true);
    } catch (...) {
        unsetenv("THOR_BATCHNORM_FOLD");
        throw;
    }
    unsetenv("THOR_BATCHNORM_FOLD");
    Impl::StampedNetwork& stamped = placed.placedNetwork->getStampedNetwork(0);
    placed.input = dynamic_pointer_cast<Impl::NetworkInput>(stamped.getPhysicalLayerFromApiLayer(built.inputId));
    placed.output = dynamic_pointer_cast<Impl::NetworkOutput>(stamped.getPhysicalLayerFromApiLayer(built.outputId));
    placed.convolution = dynamic_pointer_cast<Impl::CustomLayer>(stamped.getPhysicalLayerFromApiLayer(built.convolutionId));
    placed.normalization = dynamic_pointer_cast<Impl::BatchNormalization>(stamped.getPhysicalLayerFromApiLayer(built.normalizationId));
    return placed;
}

// Values in no pattern a wrong index would reproduce, between -1/2 and 1/2.
vector<float> irregularValues(uint64_t count, double seed) {
    std::mt19937_64 gen(static_cast<uint64_t>(seed * 1024.0));
    std::uniform_real_distribution<float> uniform(-0.5f, 0.5f);
    vector<float> values(count);
    for (float& value : values) value = uniform(gen);
    return values;
}

// `values` as a tensor of `dataType` holds them.
vector<float> heldAs(DataType dataType, vector<float> values) {
    for (float& value : values) {
        if (dataType == DataType::BF16) value = __bfloat162float(__float2bfloat16(value));
        if (dataType == DataType::FP16) value = __half2float(__float2half(value));
    }
    return values;
}

// The six parameters of the pair (the bias empty where the convolution has none).
struct Values {
    vector<float> weights, biases, scale, shift, mean, variance;
};

Values valuesOf(const Shape& shape, uint32_t round) {
    Values values;
    values.scale.resize(shape.K);
    values.variance.resize(shape.K);
    if (shape.dyadic) {
        std::mt19937 gen(100 + round);
        std::uniform_int_distribution<int> eighth(-7, 7), power(0, 2);
        const auto eighths = [&](uint64_t count) {
            vector<float> made(count);
            for (float& value : made) value = static_cast<float>(eighth(gen)) / 8.0f;
            return made;
        };
        values.weights = eighths(shape.weights());
        if (shape.bias) values.biases = eighths(shape.K);
        values.shift = eighths(shape.K);
        values.mean = eighths(shape.K);
        // sqrt(variance + epsilon) is 1/2, 1 or 2 exactly, and the scale 1/2, 1 or 2 of either sign: s is a power of two.
        for (uint32_t k = 0; k < shape.K; ++k) {
            const float root = std::ldexp(1.0f, power(gen) - 1);
            values.variance[k] = root * root - static_cast<float>(shape.epsilon);
            values.scale[k] = (k % 3 == 1 ? -1.0f : 1.0f) * std::ldexp(1.0f, power(gen) - 1);
        }
        return values;
    }
    values.weights = heldAs(shape.dataType, irregularValues(shape.weights(), 1.0 + round));
    if (shape.bias) values.biases = heldAs(shape.dataType, irregularValues(shape.K, 2.0 + round));
    values.shift = irregularValues(shape.K, 3.0 + round);
    values.mean = irregularValues(shape.K, 4.0 + round);
    const vector<float> wobble = irregularValues(shape.K, 5.0 + round), spread = irregularValues(shape.K, 6.0 + round);
    for (uint32_t k = 0; k < shape.K; ++k) {
        // Scales of both signs, 0.5 to 1.5 in size; variances 0.5 to 1.5.
        values.scale[k] = (k % 5 == 2 ? -1.0f : 1.0f) * (1.0f + wobble[k]);
        values.variance[k] = 1.0f + spread[k];
    }
    return values;
}

void setValues(const Placed& placed, const Values& values) {
    Stream stream = placed.convolution->getStreams()[0];
    const auto set = [&](const shared_ptr<Impl::PhysicalParameter>& parameter, const vector<float>& of) {
        Impl::Tensor storage = parameter->getStorage().value();
        Impl::Tensor host(cpuPlacement, storage.getDescriptor());
        writeCpuTensor(host, of);
        storage.copyFromAsync(host, stream);
        stream.synchronize();
        parameter->noteValuesChanged();
    };
    set(placed.convolution->getParameter("weights"), values.weights);
    if (!values.biases.empty()) set(placed.convolution->getParameter("biases"), values.biases);
    set(placed.normalization->getParameter("weights"), values.scale);
    set(placed.normalization->getParameter("biases"), values.shift);
    set(placed.normalization->getParameter("running_mean"), values.mean);
    set(placed.normalization->getParameter("running_variance"), values.variance);
}

// The definition, in double: the convolution's sums and its bias, each channel normalized by its running statistics,
// then ReLU where the normalization has it. Nothing of it is the fold's arithmetic. A rank below three has axes of one
// in front, without taps or zeros of their own.
vector<float> reference(const Shape& shape, const Values& values, const vector<float>& x, uint64_t N) {
    const size_t absent = 3 - shape.size.size();
    int64_t in[3], out[3], taps[3], pad[3], stride[3];
    for (size_t axis = 0; axis < 3; ++axis) {
        const bool present = axis >= absent;
        in[axis] = present ? shape.size[axis - absent] : 1;
        out[axis] = present ? static_cast<int64_t>(shape.outputSize(axis - absent)) : 1;
        taps[axis] = present ? shape.R : 1;
        pad[axis] = present ? shape.R / 2 : 0;
        stride[axis] = present ? shape.stride : 1;
    }
    const uint64_t C = shape.C, K = shape.K, groupInputs = C / shape.groups, groupOutputs = K / shape.groups;
    vector<float> y;
    y.reserve(N * static_cast<uint64_t>(out[0] * out[1] * out[2]) * K);
    for (uint64_t n = 0; n < N; ++n)
        for (int64_t od = 0; od < out[0]; ++od)
            for (int64_t oh = 0; oh < out[1]; ++oh)
                for (int64_t ow = 0; ow < out[2]; ++ow)
                    for (uint64_t k = 0; k < K; ++k) {
                        const uint64_t firstInput = (k / groupOutputs) * groupInputs;
                        double z = values.biases.empty() ? 0.0 : static_cast<double>(values.biases[k]);
                        size_t w = k * static_cast<uint64_t>(taps[0] * taps[1] * taps[2]) * groupInputs;
                        for (int64_t q = 0; q < taps[0]; ++q)
                            for (int64_t r = 0; r < taps[1]; ++r)
                                for (int64_t s = 0; s < taps[2]; ++s, w += groupInputs) {
                                    const int64_t d = od * stride[0] + q - pad[0], h = oh * stride[1] + r - pad[1], v = ow * stride[2] + s - pad[2];
                                    if (d < 0 || h < 0 || v < 0 || d >= in[0] || h >= in[1] || v >= in[2]) continue;
                                    const uint64_t at = (((n * in[0] + d) * in[1] + h) * in[2] + v) * C + firstInput;
                                    for (uint64_t i = 0; i < groupInputs; ++i) z += static_cast<double>(x[at + i]) * values.weights[w + i];
                                }
                        const double normalized =
                            values.scale[k] * (z - values.mean[k]) / std::sqrt(static_cast<double>(values.variance[k]) + shape.epsilon) +
                            values.shift[k];
                        y.push_back(static_cast<float>(shape.relu || shape.reluLayer ? std::max(normalized, 0.0) : normalized));
                    }
    return y;
}

// The pair placed for inference computes the definition, folded and not, after each change of its parameters. Folded,
// the normalization's layer hands its input on, the convolution reads the fold's tensors (written once a change, not a
// batch), and the six parameters are what was written to them. Returns the folded placement.
Placed foldedPairComputesTheDefinition(const Shape& shape, const string& name, float atol, float rtol) {
    constexpr uint32_t batchSize = 2;
    const Built built = build(shape, name);
    Placed folded = place(built, batchSize, true);
    Placed apart = place(built, batchSize, false);
    if (!folded.complete() || !apart.complete()) {
        ADD_FAILURE() << "the network's layers were not all found in the placement";
        return {};
    }

    // Folded: the convolution reads derived tensors, and the normalization's output is its input's tensor.
    EXPECT_NE(folded.convolution->getDerivedInputs(), nullptr);
    EXPECT_TRUE(folded.normalization->isFolded());
    EXPECT_FALSE(folded.normalization->getKernelPlan().has_value());
    EXPECT_EQ(folded.normalization->getFeatureInputs()[0]->getTensorId(), folded.normalization->getFeatureOutputs()[0]->getTensorId());
    EXPECT_EQ(folded.convolution->derivedInputRefreshesForDiagnostics(), 0u) << "nothing runs before the first batch";
    // Apart: neither.
    EXPECT_EQ(apart.convolution->getDerivedInputs(), nullptr);
    EXPECT_FALSE(apart.normalization->isFolded());
    EXPECT_TRUE(apart.normalization->getKernelPlan().has_value());
    EXPECT_NE(apart.normalization->getFeatureInputs()[0]->getTensorId(), apart.normalization->getFeatureOutputs()[0]->getTensorId());

    vector<uint64_t> dims = shape.example();
    dims.insert(dims.begin(), batchSize);
    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(shape.dataType, dims));
    for (uint32_t round = 0; round < 2; ++round) {
        const Values values = valuesOf(shape, round);
        setValues(folded, values);
        setValues(apart, values);
        for (uint32_t batch = 0; batch < 2; ++batch) {
            const string what = "round " + to_string(round) + " batch " + to_string(batch);
            vector<float> x = irregularValues(shape.examples(batchSize), 7.0 + 2 * round + batch);
            if (shape.dyadic)
                for (float& value : x) value = std::round(value * 14.0f) / 8.0f;
            x = heldAs(shape.dataType, x);
            writeCpuTensor(featureInHost, x);
            const vector<float> expected = reference(shape, values, x, batchSize);
            expectAllClose(runForward(*folded.input, *folded.output, featureInHost, batchSize), expected, atol, rtol, "folded, " + what);
            expectAllClose(runForward(*apart.input, *apart.output, featureInHost, batchSize), expected, atol, rtol, "apart, " + what);
            if (batch == 0 && round == 1) {
                // The second round's parameters give other values: the fold ran again, or the check above would not hold.
                const vector<float> before = reference(shape, valuesOf(shape, 0), x, batchSize);
                double moved = 0.0;
                for (size_t i = 0; i < expected.size(); ++i) moved = std::max(moved, static_cast<double>(std::fabs(expected[i] - before[i])));
                EXPECT_GT(moved, 10.0 * atol);
            }
        }
        EXPECT_EQ(folded.convolution->derivedInputRefreshesForDiagnostics(), round + 1) << "once a change of the parameters";
        EXPECT_EQ(apart.convolution->derivedInputRefreshesForDiagnostics(), 0u);

        // The parameters are what was written to them: the fold's tensors are its own.
        Stream stream = folded.convolution->getStreams()[0];
        const auto held = [&](const auto& layer, const char* parameter) {
            return readCpuTensor(copyTensorToCpu(layer->getParameter(parameter)->getStorage().value(), stream));
        };
        EXPECT_EQ(held(folded.convolution, "weights"), values.weights);
        EXPECT_EQ(held(folded.normalization, "weights"), values.scale);
        EXPECT_EQ(held(folded.normalization, "running_variance"), values.variance);
        EXPECT_EQ(folded.convolution->hasParameter("biases"), shape.bias) << "the folded bias is no parameter of the layer";
    }
    return folded;
}

// FP32 sums may run on TF32 tensor cores: what up to 27 x 8 products of values below 1/2 are then off by.
constexpr float kFp32 = 2e-3f;

vector<string> forwardStages(const Placed& placed) {
    const Impl::CustomLayer::StampedPlansForDiagnostics stamped = placed.convolution->stampedPlansForDiagnostics(/*evaluation=*/true);
    return stamped.forward != nullptr ? stamped.forward->stageKindNames() : vector<string>{};
}

// An input of about the same number of positions at each rank.
Shape ofRank(size_t rank) {
    Shape shape;
    if (rank == 1) shape.size = {33};
    if (rank == 3) shape.size = {4, 6, 5};
    return shape;
}

class ConvolutionBatchNormFold : public testing::TestWithParam<size_t> {
   protected:
    [[nodiscard]] static string named(const string& what) { return "conv" + to_string(GetParam()) + "dFolds" + what; }
};
INSTANTIATE_TEST_SUITE_P(Ranks, ConvolutionBatchNormFold, testing::Values(1, 2, 3), [](const auto& info) { return "Convolution" + to_string(info.param) + "d"; });

}  // namespace

// A dense convolution with a normalization and its ReLU behind it, FP32: whichever engine the layer is placed on.
TEST_P(ConvolutionBatchNormFold, AnInferencePlacementFoldsTheNormalizationIntoTheConvolution) {
    (void)foldedPairComputesTheDefinition(ofRank(GetParam()), named("BatchNorm"), kFp32, 5e-4f);
}

// A convolution with a bias of its own, at a stride, and a normalization without an activation: b' = s (b - mean) + shift.
TEST_P(ConvolutionBatchNormFold, TheFoldTakesTheConvolutionsBiasAndNoActivation) {
    Shape shape = ofRank(GetParam());
    shape.stride = 2;
    shape.bias = true;
    shape.relu = false;
    shape.size.front() = 7;
    (void)foldedPairComputesTheDefinition(shape, named("BatchNormWithABias"), kFp32, 5e-4f);
}

// A depthwise convolution runs on Thor's direct kernels, which take the folded bias and the normalization's ReLU into
// the convolution's launch: folded, the pair is one stage.
TEST_P(ConvolutionBatchNormFold, AFoldedDepthwiseConvolutionIsOneKernel) {
    Shape shape = ofRank(GetParam());
    shape.K = shape.groups = shape.C;
    const Placed folded = foldedPairComputesTheDefinition(shape, named("BatchNormDepthwise"), kFp32, 5e-4f);
    ASSERT_NE(folded.convolution, nullptr);
    EXPECT_EQ(forwardStages(folded), (vector<string>{GetParam() == 1 ? "DirectConv1d" : "DirectConvNd"}));
}

// Groups of several channels: a contest of the direct kernels and cuDNN, both with the folded bias and the activation.
TEST_P(ConvolutionBatchNormFold, AGroupedConvolutionFolds) {
    Shape shape = ofRank(GetParam());
    shape.C = 16;
    shape.groups = 4;
    (void)foldedPairComputesTheDefinition(shape, named("BatchNormInGroups"), kFp32, 5e-4f);
}

// A layer behind the folded normalization reads the tensor the convolution wrote (the normalization only hands it on):
// ReLU as a layer of its own, behind a dense convolution and behind a depthwise one. With the network's kernel fusion
// the two layers' kernels may run as one; the values are the definition's either way.
TEST_P(ConvolutionBatchNormFold, TheLayerBehindAFoldedNormalizationReadsWhatTheConvolutionWrote) {
    Shape shape = ofRank(GetParam());
    shape.relu = false;
    shape.reluLayer = true;
    (void)foldedPairComputesTheDefinition(shape, named("BatchNormThenRelu"), kFp32, 5e-4f);
    shape.K = shape.groups = shape.C;
    (void)foldedPairComputesTheDefinition(shape, named("BatchNormDepthwiseThenRelu"), kFp32, 5e-4f);
}

// BF16: the folded filter is rounded to BF16 once, from the FP32 fold.
TEST_P(ConvolutionBatchNormFold, TheFoldRoundsABf16FilterOnce) {
    Shape shape = ofRank(GetParam());
    shape.dataType = DataType::BF16;
    (void)foldedPairComputesTheDefinition(shape, named("BatchNormBf16"), 5e-2f, 2e-2f);
}

// A Convolution3d in groups whose forward is cuDNN's backward-data pass writes that pass's filter once, from its own: from
// the folded one, and again after the fold has written it again.
TEST(Convolution3dBatchNormFold, TheBackwardDataPassReadsTheFoldedFilter) {
    struct Restore {
        ~Restore() { Impl::setConvForwardAsBackwardDataForTests(std::nullopt); }
    } restore;
    Impl::setConvForwardAsBackwardDataForTests(Impl::ConvForwardAsBackwardData::ALWAYS);
    Shape shape = ofRank(3);
    shape.C = 64;  // 32 channels a group: past the direct kernels
    shape.K = 64;
    shape.groups = 2;
    const Placed folded = foldedPairComputesTheDefinition(shape, "conv3dFoldsBatchNormAsBackwardData", 4e-3f, 1e-3f);
    ASSERT_NE(folded.convolution, nullptr);
    const vector<string> stages = forwardStages(folded);
    ASSERT_FALSE(stages.empty());
    EXPECT_EQ(stages.front(), "ConvolutionBackward");
}

// On FP8 the convolution quantizes the folded filter, and keeps it: once a change of the six parameters, as an unfolded
// layer keeps its own filter. The values are ones FP8's blocks hold exactly, before the fold and after.
TEST(Convolution2dBatchNormFold, AnFp8ConvolutionQuantizesTheFoldedFilterOnce) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0 || !Impl::deviceRunsFp8BlockScales(0))
        GTEST_SKIP() << "FP8 block scales need compute capability 10.";
    const Impl::ScopedFp8ConvolutionEnginesForTests engines(Impl::Fp8ConvolutionEngines::FP8);
    Shape shape;
    shape.C = 32;
    shape.K = 64;
    shape.fp8 = true;
    shape.dyadic = true;
    shape.epsilon = 1.0 / 1024.0;
    const Placed folded = foldedPairComputesTheDefinition(shape, "conv2dFoldsBatchNormFp8", 5e-3f, 1e-3f);
    ASSERT_NE(folded.convolution, nullptr);
    const vector<const Impl::StampedFp8Convolution*> stages =
        folded.convolution->stampedPlansForDiagnostics(/*evaluation=*/true).forward->fp8Convolutions();
    ASSERT_EQ(stages.size(), 1u);
    EXPECT_TRUE(stages.front()->keepsFilter());
    // Two rounds of parameters, four batches.
    EXPECT_EQ(folded.convolution->fp8WeightQuantizationsForDiagnostics(), 2u);
}

// What a placement does not fold: a convolution with an activation of its own (it would run before the normalization), a
// convolution whose output something else reads too, and anything but a normalization behind a convolution. A layer's own
// batchNormalization() builds a pair that folds.
TEST_P(ConvolutionBatchNormFold, WhatDoesNotFoldIsPlacedAsBuilt) {
    const Shape shape = ofRank(GetParam());
    const auto placedFolded = [&](Api::Network& network, uint64_t convolutionId, uint64_t normalizationId) {
        const shared_ptr<Api::PlacedNetwork> placed = network.place(2, /*inferenceOnly=*/true);
        Impl::StampedNetwork& stamped = placed->getStampedNetwork(0);
        const auto convolution = dynamic_pointer_cast<Impl::CustomLayer>(stamped.getPhysicalLayerFromApiLayer(convolutionId));
        const auto normalization = dynamic_pointer_cast<Impl::BatchNormalization>(stamped.getPhysicalLayerFromApiLayer(normalizationId));
        EXPECT_NE(convolution, nullptr);
        EXPECT_NE(normalization, nullptr);
        return convolution != nullptr && normalization != nullptr && (convolution->getDerivedInputs() != nullptr || normalization->isFolded());
    };
    const auto layer = [](Api::Network& network, uint64_t id) {
        for (uint32_t i = 0; i < network.getNumLayers(); ++i)
            if (network.getLayer(i)->getId() == id) return network.getLayer(i);
        return shared_ptr<Api::Layer>();
    };
    const auto inputOf = [&](Api::Network& network) {
        return Api::NetworkInput::Builder().network(network).name("input").dimensions(shape.example()).dataType(DataType::FP32).build().getFeatureOutput().value();
    };
    const auto outputOf = [](Api::Network& network, const string& name, const Api::Tensor& from) {
        Api::NetworkOutput::Builder().network(network).name(name).inputTensor(from).dataType(DataType::FP32).build();
    };

    {
        SCOPED_TRACE("the convolution has an activation of its own");
        Api::Network network(named("NotItsOwnActivation"));
        Api::Tensor sums;
        const uint64_t convolution = addConvolution(shape, network, inputOf(network), Behind::Relu, sums);
        Api::BatchNormalization normalization = Api::BatchNormalization::Builder().network(network).featureInput(sums).build();
        outputOf(network, "output", normalization.getFeatureOutput().value());
        EXPECT_FALSE(layer(network, convolution)->foldsNextLayerAtInference(*layer(network, normalization.getId())));
        EXPECT_FALSE(placedFolded(network, convolution, normalization.getId()));
    }
    {
        SCOPED_TRACE("a network output reads the convolution's output too");
        Api::Network network(named("NotWithTwoReaders"));
        Api::Tensor sums;
        const uint64_t convolution = addConvolution(shape, network, inputOf(network), Behind::Nothing, sums);
        Api::BatchNormalization normalization = Api::BatchNormalization::Builder().network(network).featureInput(sums).build();
        outputOf(network, "output", normalization.getFeatureOutput().value());
        outputOf(network, "sums", sums);
        // The two layers would fold: it is the second reader that keeps them apart.
        EXPECT_TRUE(layer(network, convolution)->foldsNextLayerAtInference(*layer(network, normalization.getId())));
        EXPECT_FALSE(placedFolded(network, convolution, normalization.getId()));
    }
    {
        SCOPED_TRACE("the normalization is in front of the convolution");
        Api::Network network(named("NotANormalizationInFront"));
        Api::BatchNormalization normalization = Api::BatchNormalization::Builder().network(network).featureInput(inputOf(network)).build();
        Api::Tensor sums;
        const uint64_t convolution = addConvolution(shape, network, normalization.getFeatureOutput().value(), Behind::Nothing, sums);
        outputOf(network, "output", sums);
        EXPECT_FALSE(layer(network, normalization.getId())->foldsNextLayerAtInference(*layer(network, convolution)));
        EXPECT_FALSE(layer(network, convolution)->foldsNextLayerAtInference(*layer(network, normalization.getId())));
        EXPECT_FALSE(placedFolded(network, convolution, normalization.getId()));
    }
    {
        SCOPED_TRACE("batchNormalization() builds a pair that folds");
        Api::Network network(named("ItsOwnBatchNormalization"));
        Api::Tensor y;
        (void)addConvolution(shape, network, inputOf(network), Behind::NormalizationAndRelu, y);
        outputOf(network, "output", y);
        const auto normalization = findOnlyLayerOfType<Api::BatchNormalization>(network);
        ASSERT_NE(normalization, nullptr);
        shared_ptr<Api::Layer> convolution;
        for (uint32_t i = 0; i < network.getNumLayers(); ++i)
            if (network.getLayer(i)->foldsNextLayerAtInference(*normalization)) convolution = network.getLayer(i);
        ASSERT_NE(convolution, nullptr);
        EXPECT_TRUE(placedFolded(network, convolution->getId(), normalization->getId()));
    }
}

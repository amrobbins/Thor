#include "DeepLearning/Api/Layers/Learning/ConvolutionTranspose2d.h"
#include "DeepLearning/Api/Layers/Activations/Relu.h"
#include "DeepLearning/Api/Layers/Activations/Swish.h"
#include "DeepLearning/Api/Layers/Learning/Convolution2d.h"
#include "DeepLearning/Api/Layers/Utility/BatchNormalization.h"
#include "DeepLearning/Api/Layers/Utility/DropOut.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkOutput.h"
#include "Utilities/Expression/ConvNdLayerContest.h"
#include "test/DeepLearning/Api/Helpers/GradientRivet.h"

#include "cuda_bf16.h"
#include "cuda_fp16.h"
#include "gtest/gtest.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace std;
namespace Api = Thor;
namespace Impl = ThorImplementation;
using DataType = Impl::DataType;
using json = nlohmann::json;

namespace {

Impl::TensorPlacement cpuPlacement(Impl::TensorPlacement::MemDevices::CPU);

uint64_t tensorNumel(const Impl::Tensor& tensor) {
    uint64_t numel = 1;
    for (uint64_t d : tensor.getDimensions())
        numel *= d;
    return numel;
}

void writeCpuTensor(Impl::Tensor& tensor, const vector<float>& values) {
    ASSERT_EQ(tensor.getPlacement(), cpuPlacement);
    ASSERT_EQ(tensorNumel(tensor), values.size());
    switch (tensor.getDataType()) {
        case DataType::FP16: {
            auto* ptr = static_cast<half*>(tensor.getMemPtr());
            for (uint64_t i = 0; i < values.size(); ++i)
                ptr[i] = __float2half(values[i]);
            break;
        }
        case DataType::BF16: {
            auto* ptr = static_cast<__nv_bfloat16*>(tensor.getMemPtr());
            for (uint64_t i = 0; i < values.size(); ++i)
                ptr[i] = __float2bfloat16(values[i]);
            break;
        }
        case DataType::FP32: {
            auto* ptr = static_cast<float*>(tensor.getMemPtr());
            for (uint64_t i = 0; i < values.size(); ++i)
                ptr[i] = values[i];
            break;
        }
        default:
            FAIL() << "Unsupported tensor dtype in writeCpuTensor.";
    }
}

vector<float> readCpuTensor(const Impl::Tensor& tensor) {
    EXPECT_EQ(tensor.getPlacement(), cpuPlacement);
    vector<float> values(tensorNumel(tensor));
    switch (tensor.getDataType()) {
        case DataType::FP16: {
            const auto* ptr = static_cast<const half*>(tensor.getMemPtr());
            for (uint64_t i = 0; i < values.size(); ++i)
                values[i] = __half2float(ptr[i]);
            break;
        }
        case DataType::BF16: {
            const auto* ptr = static_cast<const __nv_bfloat16*>(tensor.getMemPtr());
            for (uint64_t i = 0; i < values.size(); ++i)
                values[i] = __bfloat162float(ptr[i]);
            break;
        }
        case DataType::FP32: {
            const auto* ptr = static_cast<const float*>(tensor.getMemPtr());
            for (uint64_t i = 0; i < values.size(); ++i)
                values[i] = ptr[i];
            break;
        }
        default:
            ADD_FAILURE() << "Unsupported tensor dtype in readCpuTensor.";
            break;
    }
    return values;
}

Impl::Tensor copyTensorToCpu(const Impl::Tensor& tensor, Stream& stream) {
    Impl::Tensor cpuTensor = tensor.clone(cpuPlacement);
    cpuTensor.copyFromAsync(tensor, stream);
    Event copied = stream.putEvent();
    copied.synchronize();
    return cpuTensor;
}

void expectAllClose(const vector<float>& actual, const vector<float>& expected, float atol, float rtol, const string& what) {
    ASSERT_EQ(actual.size(), expected.size()) << what;
    for (uint64_t i = 0; i < actual.size(); ++i) {
        const float diff = fabs(actual[i] - expected[i]);
        const float tol = atol + rtol * fabs(expected[i]);
        EXPECT_LE(diff, tol) << what << " mismatch at index " << i << ": actual=" << actual[i] << ", expected=" << expected[i];
    }
}

void setParameterTensor(const shared_ptr<Impl::PhysicalParameter>& parameter, const vector<float>& values, Stream& stream) {
    ASSERT_NE(parameter, nullptr);
    ASSERT_TRUE(parameter->getStorage().has_value());
    Impl::Tensor deviceTensor = parameter->getStorage().value();
    Impl::Tensor cpuTensor = deviceTensor.clone(cpuPlacement);
    writeCpuTensor(cpuTensor, values);
    deviceTensor.copyFromAsync(cpuTensor, stream);
}

// Eighths between -2 and 2 that follow no pattern a wrong index would reproduce: exact in every float type here, as
// are their products' sums at these sizes in FP32.
vector<float> eighths(uint64_t count, double seed) {
    vector<float> values(count);
    for (uint64_t i = 0; i < count; ++i)
        values[i] = static_cast<float>(std::round(16.0 * std::sin(seed + 0.731 * static_cast<double>(i) + 0.013 * static_cast<double>(i * i)))) / 8.0f;
    return values;
}

// A transposed convolution by its definition: x [N, H, W, C], w [C, R, S, K / groups], y [N, OH, OW, K]. Input (h, w)
// and tap (r, s) meet at output (h * strideH - top + r * dilationH, w * strideW - left + s * dilationW), where that is
// inside the output; input channel c of group g = c / (C / groups) reaches that group's K / groups output channels.
struct TransposeGeometry {
    uint64_t N, H, W, C, K, R, S, groups;
    uint64_t strideH, strideW, dilationH, dilationW;
    uint64_t top, left;
    uint64_t OH, OW;

    // visit(index into x, index into w, index into y) for every product of the definition.
    template <typename Visit>
    void forEachProduct(Visit visit) const {
        const uint64_t cPerGroup = C / groups, kPerGroup = K / groups;
        for (uint64_t n = 0; n < N; ++n)
            for (uint64_t h = 0; h < H; ++h)
                for (uint64_t w = 0; w < W; ++w)
                    for (uint64_t c = 0; c < C; ++c)
                        for (uint64_t r = 0; r < R; ++r)
                            for (uint64_t s = 0; s < S; ++s) {
                                const int64_t oh = static_cast<int64_t>(h * strideH + r * dilationH) - static_cast<int64_t>(top);
                                const int64_t ow = static_cast<int64_t>(w * strideW + s * dilationW) - static_cast<int64_t>(left);
                                if (oh < 0 || ow < 0 || oh >= static_cast<int64_t>(OH) || ow >= static_cast<int64_t>(OW))
                                    continue;
                                for (uint64_t kLocal = 0; kLocal < kPerGroup; ++kLocal) {
                                    const uint64_t k = (c / cPerGroup) * kPerGroup + kLocal;
                                    visit(((n * H + h) * W + w) * C + c,
                                          ((c * R + r) * S + s) * kPerGroup + kLocal,
                                          ((n * OH + static_cast<uint64_t>(oh)) * OW + static_cast<uint64_t>(ow)) * K + k);
                                }
                            }
    }

    vector<float> forward(const vector<float>& x, const vector<float>& w, const vector<float>& bias) const {
        vector<double> y(N * OH * OW * K, 0.0);
        forEachProduct([&](uint64_t xi, uint64_t wi, uint64_t yi) { y[yi] += static_cast<double>(x[xi]) * w[wi]; });
        vector<float> out(y.size());
        for (uint64_t i = 0; i < y.size(); ++i)
            out[i] = static_cast<float>(y[i] + (bias.empty() ? 0.0 : static_cast<double>(bias[i % K])));
        return out;
    }
    vector<float> inputGradient(const vector<float>& dy, const vector<float>& w) const {
        vector<double> dx(N * H * W * C, 0.0);
        forEachProduct([&](uint64_t xi, uint64_t wi, uint64_t yi) { dx[xi] += static_cast<double>(dy[yi]) * w[wi]; });
        return vector<float>(dx.begin(), dx.end());
    }
    vector<float> weightsGradient(const vector<float>& x, const vector<float>& dy) const {
        vector<double> dw(C * R * S * (K / groups), 0.0);
        forEachProduct([&](uint64_t xi, uint64_t wi, uint64_t yi) { dw[wi] += static_cast<double>(x[xi]) * dy[yi]; });
        return vector<float>(dw.begin(), dw.end());
    }
    vector<float> biasGradient(const vector<float>& dy) const {
        vector<double> db(K, 0.0);
        for (uint64_t i = 0; i < dy.size(); ++i)
            db[i % K] += dy[i];
        return vector<float>(db.begin(), db.end());
    }
};

vector<float> sgdUpdatedReference(const vector<float>& initial, const vector<float>& rawGradient, uint64_t batchSize, float lr) {
    const float step = lr / static_cast<float>(batchSize);
    vector<float> updated(initial.size());
    for (uint64_t i = 0; i < initial.size(); ++i)
        updated[i] = initial[i] - step * rawGradient[i];
    return updated;
}

enum class Padding { VALID, SAME, EXPLICIT };

struct TransposeCase {
    string name;
    DataType dataType;
    TransposeGeometry geometry;  // top, left, OH and OW as the test expects them of the layer, worked by hand.
    Padding padding;
    uint32_t bottom, right;  // EXPLICIT's other two.
    uint32_t outputPaddingH, outputPaddingW;
    bool hasBias;
    float atol, rtol;
};

Api::ConvolutionTranspose2d::Builder builderFor(const TransposeCase& c, Api::Network& network, Api::Tensor featureInput) {
    const TransposeGeometry& g = c.geometry;
    Api::ConvolutionTranspose2d::Builder builder;
    builder.network(network)
        .featureInput(featureInput)
        .numOutputChannels(static_cast<uint32_t>(g.K))
        .filterHeight(static_cast<uint32_t>(g.R))
        .filterWidth(static_cast<uint32_t>(g.S))
        .groups(static_cast<uint32_t>(g.groups))
        .verticalStride(static_cast<uint32_t>(g.strideH))
        .horizontalStride(static_cast<uint32_t>(g.strideW))
        .verticalDilation(static_cast<uint32_t>(g.dilationH))
        .horizontalDilation(static_cast<uint32_t>(g.dilationW))
        .hasBias(c.hasBias)
        .noActivation();
    switch (c.padding) {
        case Padding::VALID:
            builder.validPadding();
            break;
        case Padding::SAME:
            builder.samePadding();
            break;
        case Padding::EXPLICIT:
            builder.padding(static_cast<uint32_t>(g.top), c.bottom, static_cast<uint32_t>(g.left), c.right);
            break;
    }
    // samePadding() works its own out.
    if (c.padding != Padding::SAME) {
        builder.verticalOutputPadding(c.outputPaddingH).horizontalOutputPadding(c.outputPaddingW);
    }
    return builder;
}

const vector<TransposeCase>& transposeCases() {
    static const vector<TransposeCase> cases = {
        // The decoder's doubling: (3 - 1) * 2 + 3 - 2 + 1 = 6, (4 - 1) * 2 + 3 - 2 + 1 = 8.
        {"3x3, stride 2, padding 1, output padding 1", DataType::FP32, {2, 3, 4, 2, 3, 3, 3, 1, 2, 2, 1, 1, 1, 1, 6, 8},
         Padding::EXPLICIT, 1, 1, 1, 1, true, 1e-3f, 1e-3f},
        // (3 - 1) * 2 + 2 - 0 - 1 = 5; the width's filter reaches 2 * 2 + 1 = 5: (4 - 1) + 5 - 2 - 1 = 5.
        {"two groups, strides 2 and 1, dilations 1 and 2, uneven padding", DataType::FP32,
         {2, 3, 4, 4, 6, 2, 3, 2, 2, 1, 1, 2, 0, 2, 5, 5}, Padding::EXPLICIT, 1, 1, 0, 0, false, 1e-3f, 1e-3f},
        // Output padding with nothing padded: (2 - 1) * 2 + 3 + 1 = 6 and (3 - 1) * 3 + 2 + 2 = 10, whose last row and
        // last two columns no window reaches (the bias alone).
        {"no padding, output padding past the last window", DataType::FP32, {1, 2, 3, 2, 2, 3, 2, 1, 2, 3, 1, 1, 0, 0, 6, 10},
         Padding::VALID, 0, 0, 1, 2, true, 1e-3f, 1e-3f},
        // samePadding(): 3 * 3 = 9 with a 2-tap filter (output padding 1, no padding), 3 * 2 = 6 with a 3-tap one
        // (padding 0 before, 1 after).
        {"same padding, a filter shorter than its stride", DataType::BF16, {2, 3, 3, 4, 4, 2, 3, 1, 3, 2, 1, 1, 0, 0, 9, 6},
         Padding::SAME, 0, 0, 0, 0, true, 8e-2f, 8e-2f},
        // Stride 1: samePadding() keeps the extents (padding 1 and 1).
        {"stride 1, same padding, two groups", DataType::FP16, {2, 4, 5, 4, 4, 3, 3, 2, 1, 1, 1, 1, 1, 1, 4, 5},
         Padding::SAME, 0, 0, 0, 0, false, 8e-2f, 8e-2f},
    };
    return cases;
}

std::filesystem::path makeUniqueTestArchiveDir(const std::string& testName) {
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    std::filesystem::path dir = std::filesystem::temp_directory_path() / (testName + "_" + std::to_string(now));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    return dir;
}

template <typename LayerT>
std::shared_ptr<LayerT> findOnlyLayerOfType(Api::Network& network) {
    std::shared_ptr<LayerT> found;
    uint32_t count = 0;
    for (uint32_t i = 0; i < network.getNumLayers(); ++i) {
        std::shared_ptr<LayerT> candidate = std::dynamic_pointer_cast<LayerT>(network.getLayer(i));
        if (candidate != nullptr) {
            found = candidate;
            ++count;
        }
    }
    EXPECT_EQ(count, 1u);
    return found;
}

vector<float> runForward(Impl::NetworkInput& physicalInput, Impl::NetworkOutput& physicalOutput, Impl::Tensor& featureInHost, uint32_t batchSize) {
    physicalInput.forward(featureInHost, false, batchSize);
    Event featureOutReadyEvent = physicalOutput.getOutputReadyEvent();
    featureOutReadyEvent.synchronize();
    return readCpuTensor(physicalOutput.getFeatureOutput().value());
}

}  // namespace

TEST(ConvolutionTranspose2dApi, DefaultsToNoPaddingSwishAndNoBiasAndItsWeightsAreTheTransposedConvolutionsFilter) {
    Api::Network network("convTranspose2dDefaults");
    Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions({5, 7, 6}).dataType(DataType::BF16).build();
    Api::ConvolutionTranspose2d layer = Api::ConvolutionTranspose2d::Builder()
                                            .network(network)
                                            .featureInput(input.getFeatureOutput().value())
                                            .numOutputChannels(4)
                                            .filterHeight(3)
                                            .filterWidth(2)
                                            .groups(2)
                                            .build();

    // No padding: (5 - 1) + 3 = 7 and (7 - 1) + 2 = 8.
    EXPECT_EQ(layer.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{7, 8, 4}));
    EXPECT_EQ(layer.getFeatureOutput().value().getDataType(), DataType::BF16);
    EXPECT_EQ(layer.getPaddingMode(), Api::ConvolutionPaddingMode::VALID);
    EXPECT_EQ(layer.getLayerType(), "ConvolutionTranspose2d");
    EXPECT_EQ(layer.getFilterHeight(), 3u);
    EXPECT_EQ(layer.getFilterWidth(), 2u);
    EXPECT_EQ(layer.getVerticalStride(), 1u);
    EXPECT_EQ(layer.getHorizontalDilation(), 1u);
    EXPECT_EQ(layer.getVerticalOutputPadding(), 0u);
    EXPECT_FALSE(layer.getHasBias());
    EXPECT_EQ(layer.getComputeDataType(), DataType::FP32);

    const json j = layer.architectureJson();
    EXPECT_EQ(j.size(), 20u);
    EXPECT_EQ(j.at("layer_type").get<string>(), "convolution_transpose_2d");
    EXPECT_EQ(j.at("version").get<string>(), "1.0.0");
    EXPECT_EQ(j.at("filter_size"), json::parse("[3, 2]"));
    EXPECT_EQ(j.at("stride"), json::parse("[1, 1]"));
    EXPECT_EQ(j.at("dilation"), json::parse("[1, 1]"));
    EXPECT_EQ(j.at("padding_mode").get<string>(), "valid");
    EXPECT_EQ(j.at("padding"), json::parse("[[0, 0], [0, 0]]"));
    EXPECT_EQ(j.at("output_padding"), json::parse("[0, 0]"));
    EXPECT_EQ(j.at("activation").at("layer_type").get<string>(), "swish");
    EXPECT_FALSE(j.at("has_bias").get<bool>());
    // [C_in, R, S, C_out / groups], and no bias.
    ASSERT_TRUE(j.at("parameters").contains("weights"));
    EXPECT_FALSE(j.at("parameters").contains("biases"));
    ASSERT_TRUE(layer.hasParameter("weights"));
    EXPECT_EQ(layer.getParameters().size(), 1u);
    EXPECT_EQ(j.at("parameters").at("weights").at("shape"), json::parse("[6, 3, 2, 2]"));
}

TEST(ConvolutionTranspose2dApi, OutputExtentsFollowTheFormulaInEveryPaddingMode) {
    for (const TransposeCase& c : transposeCases()) {
        SCOPED_TRACE(c.name);
        const TransposeGeometry& g = c.geometry;
        Api::Network network("convTranspose2dExtents");
        Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions({g.H, g.W, g.C}).dataType(c.dataType).build();
        Api::ConvolutionTranspose2d layer = builderFor(c, network, input.getFeatureOutput().value()).build();
        EXPECT_EQ(layer.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{g.OH, g.OW, g.K}));
        EXPECT_EQ(layer.getPaddingTop(), g.top);
        EXPECT_EQ(layer.getPaddingLeft(), g.left);
        // The convolution these weights are the filter of takes the output's extents back to the input's.
        const auto convolved = [](uint64_t extent, uint64_t filter, uint64_t stride, uint64_t dilation, uint64_t pre, uint64_t post) {
            return (extent + pre + post - (dilation * (filter - 1) + 1)) / stride + 1;
        };
        EXPECT_EQ(convolved(g.OH, g.R, g.strideH, g.dilationH, layer.getPaddingTop(), layer.getPaddingBottom()), g.H);
        EXPECT_EQ(convolved(g.OW, g.S, g.strideW, g.dilationW, layer.getPaddingLeft(), layer.getPaddingRight()), g.W);
    }

    // samePadding() is a Convolution2d's samePadding() the other way: the same four paddings, and an output stride
    // times the input.
    Api::Network network("convTranspose2dSame");
    Api::NetworkInput small = Api::NetworkInput::Builder().network(network).name("small").dimensions({3, 4, 5}).dataType(DataType::FP32).build();
    Api::NetworkInput large = Api::NetworkInput::Builder().network(network).name("large").dimensions({6, 12, 2}).dataType(DataType::FP32).build();
    Api::ConvolutionTranspose2d up = Api::ConvolutionTranspose2d::Builder()
                                         .network(network)
                                         .featureInput(small.getFeatureOutput().value())
                                         .numOutputChannels(2)
                                         .filterHeight(3)
                                         .filterWidth(5)
                                         .verticalStride(2)
                                         .horizontalStride(3)
                                         .samePadding()
                                         .build();
    Api::Convolution2d down = Api::Convolution2d::Builder()
                                  .network(network)
                                  .featureInput(large.getFeatureOutput().value())
                                  .numOutputChannels(5)
                                  .filterHeight(3)
                                  .filterWidth(5)
                                  .verticalStride(2)
                                  .horizontalStride(3)
                                  .samePadding()
                                  .build();
    EXPECT_EQ(up.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{6, 12, 2}));
    EXPECT_EQ(down.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{3, 4, 5}));
    EXPECT_EQ(up.getPaddingTop(), down.getPaddingTop());
    EXPECT_EQ(up.getPaddingBottom(), down.getPaddingBottom());
    EXPECT_EQ(up.getPaddingLeft(), down.getPaddingLeft());
    EXPECT_EQ(up.getPaddingRight(), down.getPaddingRight());
    EXPECT_EQ(up.getVerticalOutputPadding(), 0u);
    EXPECT_EQ(up.getHorizontalOutputPadding(), 0u);
}

TEST(ConvolutionTranspose2dApi, RefusesAGeometryOrOptionsItCannotBe) {
    Api::Network network("convTranspose2dRefusals");
    Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions({4, 4, 4}).dataType(DataType::BF16).build();
    const auto base = [&]() {
        Api::ConvolutionTranspose2d::Builder builder;
        builder.network(network).featureInput(input.getFeatureOutput().value()).numOutputChannels(4).filterHeight(3).filterWidth(3);
        return builder;
    };
    // An output padding of a whole stride is another input extent's output.
    EXPECT_THROW(base().verticalStride(2).horizontalStride(2).verticalOutputPadding(2).build(), std::invalid_argument);
    EXPECT_THROW(base().horizontalOutputPadding(1).build(), std::invalid_argument);
    EXPECT_THROW(base().verticalStride(2).horizontalStride(2).samePadding().outputPadding(1).build(), std::invalid_argument);
    // (4 - 1) + 3 = 6 of output, all of it padded away.
    EXPECT_THROW(base().padding(3, 3, 0, 0).build(), std::invalid_argument);
    EXPECT_THROW(base().groups(3).build(), std::invalid_argument);
    EXPECT_THROW(base().computeDataType(DataType::TF32).build(), std::invalid_argument);
    EXPECT_THROW(base().computeDataType(DataType::BF16), std::invalid_argument);
    EXPECT_THROW(base().hasBias(true).batchNormalization().build(), std::invalid_argument);
    EXPECT_THROW(base().batchNormalization().epilogue(Api::ConvolutionTranspose2d::epilogueInput() * Impl::Expression(2.0)).build(), std::invalid_argument);
    EXPECT_THROW(base().epilogueInput("residual", input.getFeatureOutput().value()).build(), std::invalid_argument);
    EXPECT_NO_THROW(base().verticalStride(2).horizontalStride(2).outputPadding(1).build());
}

// The layer placed for training, one case of transposeCases(): its forward against the definition, then a backward
// pass's input gradient, and its weights and bias after one SGD step against the definition's gradients.
void forwardAndGradientsMatchTheDefinition(const TransposeCase& c) {
    SCOPED_TRACE(c.name);
    const TransposeGeometry& g = c.geometry;
    const uint32_t batchSize = static_cast<uint32_t>(g.N);
    constexpr float learningRate = 0.25f;

    shared_ptr<Api::Sgd> weightsSgd = Api::Sgd::Builder().initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();
    shared_ptr<Api::Sgd> biasesSgd = Api::Sgd::Builder().initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();

    Api::Network network("convTranspose2dTrains");
    Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions({g.H, g.W, g.C}).dataType(c.dataType).build();
    Api::GradientRivet inputRivet = Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
    Api::ConvolutionTranspose2d layer =
        builderFor(c, network, inputRivet.getFeatureOutput().value()).weightsOptimizer(weightsSgd).biasesOptimizer(biasesSgd).build();
    ASSERT_EQ(layer.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{g.OH, g.OW, g.K}));
    Api::GradientRivet outputRivet = Api::GradientRivet::Builder().network(network).tensor(layer.getFeatureOutput().value()).build();
    Api::NetworkOutput output =
        Api::NetworkOutput::Builder().network(network).name("output").inputTensor(outputRivet.getFeatureOutput().value()).dataType(c.dataType).build();

    shared_ptr<Api::PlacedNetwork> placedNetwork = network.place(batchSize, /*inferenceOnly=*/false);
    ASSERT_NE(placedNetwork, nullptr);
    Impl::StampedNetwork& stampedNetwork = placedNetwork->getStampedNetwork(0);
    auto physicalInput = dynamic_pointer_cast<Impl::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(input.getId()));
    auto physicalOutput = dynamic_pointer_cast<Impl::NetworkOutput>(stampedNetwork.getPhysicalLayerFromApiLayer(output.getId()));
    auto physicalLayer = dynamic_pointer_cast<Impl::CustomLayer>(stampedNetwork.getPhysicalLayerFromApiLayer(layer.getId()));
    ASSERT_NE(physicalInput, nullptr);
    ASSERT_NE(physicalOutput, nullptr);
    ASSERT_NE(physicalLayer, nullptr);
    EXPECT_EQ(physicalLayer->getLayerType(), "CustomLayer<ConvolutionTranspose2d>");
    ASSERT_TRUE(physicalLayer->getGradientUpdateStream().has_value());
    Stream stream = physicalLayer->getStreams()[0];
    Stream gradientStream = physicalLayer->getGradientUpdateStream().value();

    const vector<float> x = eighths(g.N * g.H * g.W * g.C, 0.3);
    const vector<float> w = eighths(g.C * g.R * g.S * (g.K / g.groups), 1.7);
    const vector<float> bias = c.hasBias ? eighths(g.K, 2.9) : vector<float>{};
    const vector<float> dy = eighths(g.N * g.OH * g.OW * g.K, 4.1);

    ASSERT_EQ(physicalLayer->getParameter("weights")->getStorage().value().getDimensions(),
              (vector<uint64_t>{g.C, g.R, g.S, g.K / g.groups}));
    setParameterTensor(physicalLayer->getParameter("weights"), w, stream);
    if (c.hasBias)
        setParameterTensor(physicalLayer->getParameter("biases"), bias, stream);
    stream.synchronize();

    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(c.dataType, {g.N, g.H, g.W, g.C}));
    writeCpuTensor(featureInHost, x);
    const vector<float> actualForward = runForward(*physicalInput, *physicalOutput, featureInHost, batchSize);
    expectAllClose(actualForward, g.forward(x, w, bias), c.atol, c.rtol, "feature out");

    ASSERT_GT(physicalLayer->getErrorInputs().size(), 0u);
    ASSERT_TRUE(physicalLayer->getErrorInputs()[0].has_value());
    ASSERT_GT(physicalLayer->getErrorOutputs().size(), 0u);
    ASSERT_TRUE(physicalLayer->getErrorOutputs()[0].has_value());
    Impl::Tensor errorInput = physicalLayer->getErrorInputs()[0].value();
    ASSERT_EQ(errorInput.getDimensions(), (vector<uint64_t>{g.N, g.OH, g.OW, g.K}));
    Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
    writeCpuTensor(errorInputHost, dy);
    errorInput.copyFromAsync(errorInputHost, stream);
    physicalLayer->backward(errorInput, batchSize);

    Impl::Tensor errorOutputHost = copyTensorToCpu(physicalLayer->getErrorOutputs()[0].value(), stream);
    Impl::Tensor weightsAfterHost = copyTensorToCpu(physicalLayer->getParameter("weights")->getStorage().value(), gradientStream);
    stream.synchronize();
    gradientStream.synchronize();

    expectAllClose(readCpuTensor(errorOutputHost), g.inputGradient(dy, w), c.atol, c.rtol, "error out");
    expectAllClose(readCpuTensor(weightsAfterHost), sgdUpdatedReference(w, g.weightsGradient(x, dy), batchSize, learningRate), c.atol, c.rtol,
                   "weights after");
    if (c.hasBias) {
        Impl::Tensor biasesAfterHost = copyTensorToCpu(physicalLayer->getParameter("biases")->getStorage().value(), gradientStream);
        gradientStream.synchronize();
        expectAllClose(readCpuTensor(biasesAfterHost), sgdUpdatedReference(bias, g.biasGradient(dy), batchSize, learningRate), c.atol, c.rtol,
                       "biases after");
    }
}

TEST(ConvolutionTranspose2dApi, DoublesAnExtentWithOutputPaddingAndTrains) { forwardAndGradientsMatchTheDefinition(transposeCases().at(0)); }
TEST(ConvolutionTranspose2dApi, GroupsStridesDilationsAndUnevenPaddingTrain) { forwardAndGradientsMatchTheDefinition(transposeCases().at(1)); }
TEST(ConvolutionTranspose2dApi, OutputPaddingPastTheLastWindowIsTheBiasAlone) { forwardAndGradientsMatchTheDefinition(transposeCases().at(2)); }
TEST(ConvolutionTranspose2dApi, SamePaddingWithAFilterShorterThanItsStrideTrainsInBf16) {
    forwardAndGradientsMatchTheDefinition(transposeCases().at(3));
}
TEST(ConvolutionTranspose2dApi, StrideOneSamePaddingInTwoGroupsTrainsInFp16) { forwardAndGradientsMatchTheDefinition(transposeCases().at(4)); }

// A filter of the stride's extent without padding: every input position gives a block of the output, and the layer runs cuDNN's
// passes, GEMMs, or a GEMM forward with cuDNN's gradients, by what is the fastest when it is placed (ConvTransposeForm).
struct ScopedTransposeForm {
    explicit ScopedTransposeForm(Impl::ConvTransposeForm form) { Impl::setConvTransposeFormForTests(form); }
    ~ScopedTransposeForm() { Impl::setConvTransposeFormForTests(std::nullopt); }
};

TEST(ConvolutionTranspose2dApi, BlocksOfAMatrixProductTrainInEveryForm) {
    // 3 * 2 = 6 by 4 * 3 = 12, and one axis alone at a stride: 3 by 4 * 2 = 8.
    const TransposeGeometry both{2, 3, 4, 4, 3, 2, 3, 1, 2, 3, 1, 1, 0, 0, 6, 12}, width{2, 3, 4, 4, 5, 1, 2, 1, 1, 2, 1, 1, 0, 0, 3, 8};
    const vector<TransposeCase> cases = {
        {"2x3 at stride 2x3, FP32", DataType::FP32, both, Padding::VALID, 0, 0, 0, 0, true, 1e-3f, 1e-3f},
        {"2x3 at stride 2x3, BF16", DataType::BF16, both, Padding::VALID, 0, 0, 0, 0, true, 8e-2f, 8e-2f},
        {"2x3 at stride 2x3, FP16", DataType::FP16, both, Padding::VALID, 0, 0, 0, 0, true, 8e-2f, 8e-2f},
        {"1x2 at stride 1x2, no bias", DataType::FP32, width, Padding::VALID, 0, 0, 0, 0, false, 1e-3f, 1e-3f},
    };
    using Impl::ConvTransposeForm;
    for (const ConvTransposeForm form : {ConvTransposeForm::LIBRARY, ConvTransposeForm::GEMM, ConvTransposeForm::MIXED, ConvTransposeForm::RULE}) {
        SCOPED_TRACE("form " + to_string(static_cast<int>(form)));
        const ScopedTransposeForm scope(form);
        for (const TransposeCase& c : cases) forwardAndGradientsMatchTheDefinition(c);
    }
}

// What each form runs: the permutation, the bias and the ReLU are one kernel behind the GEMM.
TEST(ConvolutionTranspose2dApi, TheFormsRunTheseStages) {
    using Impl::ConvTransposeForm;
    using Kinds = vector<string>;
    const auto kindsOf = [](ConvTransposeForm form, DataType dataType, uint32_t filter) {
        const ScopedTransposeForm scope(form);
        Api::Network network("convTranspose2dForms");
        Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions({3, 4, 4}).dataType(dataType).build();
        Api::GradientRivet inputRivet = Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
        Api::ConvolutionTranspose2d layer = Api::ConvolutionTranspose2d::Builder()
                                                .network(network)
                                                .featureInput(inputRivet.getFeatureOutput().value())
                                                .numOutputChannels(3)
                                                .filterHeight(filter)
                                                .filterWidth(filter)
                                                .verticalStride(2)
                                                .horizontalStride(2)
                                                .hasBias(true)
                                                .activation(Api::Relu::Builder().build())
                                                .build();
        Api::GradientRivet outputRivet = Api::GradientRivet::Builder().network(network).tensor(layer.getFeatureOutput().value()).build();
        Api::NetworkOutput output =
            Api::NetworkOutput::Builder().network(network).name("output").inputTensor(outputRivet.getFeatureOutput().value()).dataType(dataType).build();
        (void)Api::Sgd::Builder().network(network).initialLearningRate(0.25f).decay(0.0f).momentum(0.0f).build();
        shared_ptr<Api::PlacedNetwork> placed = network.place(2, /*inferenceOnly=*/false);
        auto physical = dynamic_pointer_cast<Impl::CustomLayer>(placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(layer.getId()));
        const auto plans = physical->stampedPlansForDiagnostics();
        return std::make_pair(plans.forward->stageKindNames(), plans.backward->stageKindNames());
    };
    const auto has = [](const Kinds& kinds, const string& kind) { return std::count(kinds.begin(), kinds.end(), kind); };
    for (const DataType dataType : {DataType::FP32, DataType::BF16, DataType::FP16}) {
        SCOPED_TRACE(Impl::TensorDescriptor::getElementTypeName(dataType));
        const auto [libraryForward, libraryBackward] = kindsOf(ConvTransposeForm::LIBRARY, dataType, 2);
        EXPECT_EQ(libraryForward, (Kinds{"ConvolutionBackward", "FusedKernel"}));
        const auto [gemmForward, gemmBackward] = kindsOf(ConvTransposeForm::GEMM, dataType, 2);
        EXPECT_EQ(gemmForward, (Kinds{"Matmul", "FusedKernel"}));
        // An FP16 layer's gradients stay the library's, whose filter gradient scales its operands.
        EXPECT_EQ(has(gemmBackward, "Matmul"), dataType == DataType::FP16 ? 0 : 2);
        const auto [mixedForward, mixedBackward] = kindsOf(ConvTransposeForm::MIXED, dataType, 2);
        EXPECT_EQ(mixedForward, gemmForward);
        EXPECT_EQ(mixedBackward, libraryBackward);
        // Windows that overlap are the library's in every form.
        EXPECT_EQ(kindsOf(ConvTransposeForm::GEMM, dataType, 3).first, libraryForward);
    }
    EXPECT_EQ(Impl::parseConvTransposeForm(nullptr), ConvTransposeForm::RULE);
    EXPECT_EQ(Impl::parseConvTransposeForm("mixed"), ConvTransposeForm::MIXED);
    EXPECT_THROW((void)Impl::parseConvTransposeForm("matmul"), std::invalid_argument);
}

// <convolution(u), x> == <u, transposed convolution(x)> with the same weights in both layers: the layer is
// Convolution2d's transpose, whatever the two engines are, here with samePadding() at strides 2 and 3.
TEST(ConvolutionTranspose2dApi, IsTheTransposeOfConvolution2dWithTheSameWeights) {
    constexpr uint32_t batchSize = 2;
    constexpr uint64_t H = 3, W = 4, CSmall = 4, CLarge = 2, R = 3, S = 4, strideH = 2, strideW = 3;
    const DataType dataType = DataType::FP32;

    Api::Network network("convTranspose2dAdjoint");
    Api::NetworkInput small = Api::NetworkInput::Builder().network(network).name("small").dimensions({H, W, CSmall}).dataType(dataType).build();
    Api::NetworkInput large =
        Api::NetworkInput::Builder().network(network).name("large").dimensions({H * strideH, W * strideW, CLarge}).dataType(dataType).build();
    Api::ConvolutionTranspose2d up = Api::ConvolutionTranspose2d::Builder()
                                         .network(network)
                                         .featureInput(small.getFeatureOutput().value())
                                         .numOutputChannels(CLarge)
                                         .filterHeight(R)
                                         .filterWidth(S)
                                         .verticalStride(strideH)
                                         .horizontalStride(strideW)
                                         .samePadding()
                                         .noActivation()
                                         .build();
    Api::Convolution2d down = Api::Convolution2d::Builder()
                                  .network(network)
                                  .featureInput(large.getFeatureOutput().value())
                                  .numOutputChannels(CSmall)
                                  .filterHeight(R)
                                  .filterWidth(S)
                                  .verticalStride(strideH)
                                  .horizontalStride(strideW)
                                  .samePadding()
                                  .noActivation()
                                  .build();
    Api::NetworkOutput upOutput =
        Api::NetworkOutput::Builder().network(network).name("up").inputTensor(up.getFeatureOutput().value()).dataType(dataType).build();
    Api::NetworkOutput downOutput =
        Api::NetworkOutput::Builder().network(network).name("down").inputTensor(down.getFeatureOutput().value()).dataType(dataType).build();

    shared_ptr<Api::PlacedNetwork> placedNetwork = network.place(batchSize, /*inferenceOnly=*/true);
    Impl::StampedNetwork& stampedNetwork = placedNetwork->getStampedNetwork(0);
    auto physicalSmall = dynamic_pointer_cast<Impl::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(small.getId()));
    auto physicalLarge = dynamic_pointer_cast<Impl::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(large.getId()));
    auto physicalUpOutput = dynamic_pointer_cast<Impl::NetworkOutput>(stampedNetwork.getPhysicalLayerFromApiLayer(upOutput.getId()));
    auto physicalDownOutput = dynamic_pointer_cast<Impl::NetworkOutput>(stampedNetwork.getPhysicalLayerFromApiLayer(downOutput.getId()));
    auto physicalUp = dynamic_pointer_cast<Impl::CustomLayer>(stampedNetwork.getPhysicalLayerFromApiLayer(up.getId()));
    auto physicalDown = dynamic_pointer_cast<Impl::CustomLayer>(stampedNetwork.getPhysicalLayerFromApiLayer(down.getId()));
    ASSERT_NE(physicalSmall, nullptr);
    ASSERT_NE(physicalLarge, nullptr);
    ASSERT_NE(physicalUpOutput, nullptr);
    ASSERT_NE(physicalDownOutput, nullptr);
    ASSERT_NE(physicalUp, nullptr);
    ASSERT_NE(physicalDown, nullptr);

    // Both [CSmall, R, S, CLarge]: the convolution's filter is the transposed convolution's weights.
    const vector<float> weights = eighths(CSmall * R * S * CLarge, 0.9);
    ASSERT_EQ(physicalUp->getParameter("weights")->getStorage().value().getDimensions(),
              physicalDown->getParameter("weights")->getStorage().value().getDimensions());
    Stream upStream = physicalUp->getStreams()[0];
    Stream downStream = physicalDown->getStreams()[0];
    setParameterTensor(physicalUp->getParameter("weights"), weights, upStream);
    setParameterTensor(physicalDown->getParameter("weights"), weights, downStream);
    upStream.synchronize();
    downStream.synchronize();

    const vector<float> x = eighths(batchSize * H * W * CSmall, 2.2);
    const vector<float> u = eighths(batchSize * H * strideH * W * strideW * CLarge, 3.3);
    Impl::Tensor smallHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, H, W, CSmall}));
    Impl::Tensor largeHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, H * strideH, W * strideW, CLarge}));
    writeCpuTensor(smallHost, x);
    writeCpuTensor(largeHost, u);
    physicalSmall->forward(smallHost, false, batchSize);
    physicalLarge->forward(largeHost, false, batchSize);
    Event upReady = physicalUpOutput->getOutputReadyEvent();
    Event downReady = physicalDownOutput->getOutputReadyEvent();
    upReady.synchronize();
    downReady.synchronize();
    const vector<float> transposed = readCpuTensor(physicalUpOutput->getFeatureOutput().value());
    const vector<float> convolved = readCpuTensor(physicalDownOutput->getFeatureOutput().value());
    ASSERT_EQ(transposed.size(), u.size());
    ASSERT_EQ(convolved.size(), x.size());

    double throughTheConvolution = 0.0, throughTheTranspose = 0.0, scale = 0.0;
    for (uint64_t i = 0; i < x.size(); ++i) {
        throughTheConvolution += static_cast<double>(convolved[i]) * x[i];
        scale += std::fabs(static_cast<double>(convolved[i]) * x[i]);
    }
    for (uint64_t i = 0; i < u.size(); ++i)
        throughTheTranspose += static_cast<double>(u[i]) * transposed[i];
    EXPECT_GT(scale, 1.0);
    EXPECT_LE(std::fabs(throughTheConvolution - throughTheTranspose), 1e-4 * scale)
        << "convolution " << throughTheConvolution << ", transposed convolution " << throughTheTranspose;
}

TEST(ConvolutionTranspose2dApi, BatchNormalizationAndDropOutFollowTheLayerAndTheNormalizationTakesTheActivation) {
    Api::Network network("convTranspose2dBatchNorm");
    Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions({4, 5, 3}).dataType(DataType::BF16).build();
    const uint32_t layersBefore = network.getNumLayers();
    Api::ConvolutionTranspose2d layer = Api::ConvolutionTranspose2d::Builder()
                                            .network(network)
                                            .featureInput(input.getFeatureOutput().value())
                                            .numOutputChannels(4)
                                            .filterHeight(4)
                                            .filterWidth(4)
                                            .verticalStride(2)
                                            .horizontalStride(2)
                                            .samePadding()
                                            .activation(Api::Relu::Builder().build())
                                            .batchNormalization()
                                            .dropOut(0.25f)
                                            .build();

    ASSERT_EQ(network.getNumLayers(), layersBefore + 3);
    const auto inner = dynamic_pointer_cast<Api::ConvolutionTranspose2d>(network.getLayer(layersBefore));
    const auto batchNorm = dynamic_pointer_cast<Api::BatchNormalization>(network.getLayer(layersBefore + 1));
    const auto dropOut = dynamic_pointer_cast<Api::DropOut>(network.getLayer(layersBefore + 2));
    ASSERT_NE(inner, nullptr);
    ASSERT_NE(batchNorm, nullptr);
    ASSERT_NE(dropOut, nullptr);

    const json innerJson = inner->architectureJson();
    EXPECT_TRUE(innerJson.at("activation").is_null());
    EXPECT_FALSE(innerJson.at("has_bias").get<bool>());
    EXPECT_EQ(inner->getFeatureInputs().front(), input.getFeatureOutput().value());
    EXPECT_EQ(layer.getId(), inner->getId());
    // The layer the user holds has the network's layer's parameters.
    ASSERT_EQ(layer.getParameters().size(), 1u);
    EXPECT_EQ(layer.getParameters().front(), inner->getParameters().front());

    EXPECT_EQ(batchNorm->getFeatureInput().value(), inner->getFeatureOutput().value());
    ASSERT_NE(dynamic_pointer_cast<Api::Relu>(batchNorm->getActivation()), nullptr);
    EXPECT_EQ(dropOut->getFeatureInput().value(), batchNorm->getFeatureOutput().value());
    EXPECT_EQ(layer.getFeatureOutput().value(), dropOut->getFeatureOutput().value());
    EXPECT_EQ(layer.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{8, 10, 4}));

    // dropOut() alone keeps the layer's own activation, bias and all.
    const uint32_t dropOutLayersBefore = network.getNumLayers();
    Api::ConvolutionTranspose2d dropped = Api::ConvolutionTranspose2d::Builder()
                                              .network(network)
                                              .featureInput(input.getFeatureOutput().value())
                                              .numOutputChannels(2)
                                              .filterHeight(2)
                                              .filterWidth(2)
                                              .hasBias(true)
                                              .dropOut(0.5f)
                                              .build();
    ASSERT_EQ(network.getNumLayers(), dropOutLayersBefore + 2);
    const auto droppedInner = dynamic_pointer_cast<Api::ConvolutionTranspose2d>(network.getLayer(dropOutLayersBefore));
    ASSERT_NE(droppedInner, nullptr);
    EXPECT_EQ(droppedInner->architectureJson().at("activation").at("layer_type").get<string>(), "swish");
    EXPECT_TRUE(droppedInner->architectureJson().at("has_bias").get<bool>());
    EXPECT_EQ(dropped.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{5, 6, 2}));
}

TEST(ConvolutionTranspose2dApi, AnEpilogueAddsAResidualOfTheOutputsShape) {
    constexpr uint32_t batchSize = 1;
    const DataType dataType = DataType::FP32;
    // 2 x 2 by a 2 x 2 filter at stride 2: every output is one input times one tap.
    const TransposeGeometry g{1, 2, 2, 1, 1, 2, 2, 1, 2, 2, 1, 1, 0, 0, 4, 4};

    Api::Network network("convTranspose2dResidual");
    Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions({2, 2, 1}).dataType(dataType).build();
    Api::NetworkInput residual = Api::NetworkInput::Builder().network(network).name("residual").dimensions({4, 4, 1}).dataType(dataType).build();
    Impl::Expression value = Api::ConvolutionTranspose2d::epilogueInput(DataType::FP32, dataType);
    Impl::Expression skip = Api::ConvolutionTranspose2d::epilogueAuxInput("residual", DataType::FP32, dataType);
    Api::ConvolutionTranspose2d layer = Api::ConvolutionTranspose2d::Builder()
                                            .network(network)
                                            .featureInput(input.getFeatureOutput().value())
                                            .numOutputChannels(1)
                                            .filterHeight(2)
                                            .filterWidth(2)
                                            .verticalStride(2)
                                            .horizontalStride(2)
                                            .noActivation()
                                            .epilogueInput("residual", residual.getFeatureOutput().value())
                                            .epilogue(value + skip)
                                            .build();
    Api::NetworkOutput output =
        Api::NetworkOutput::Builder().network(network).name("output").inputTensor(layer.getFeatureOutput().value()).dataType(dataType).build();
    EXPECT_EQ(layer.architectureJson().at("epilogue_inputs").size(), 1u);
    EXPECT_FALSE(layer.architectureJson().at("epilogue").is_null());

    shared_ptr<Api::PlacedNetwork> placedNetwork = network.place(batchSize, /*inferenceOnly=*/true);
    Impl::StampedNetwork& stampedNetwork = placedNetwork->getStampedNetwork(0);
    auto physicalInput = dynamic_pointer_cast<Impl::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(input.getId()));
    auto physicalResidual = dynamic_pointer_cast<Impl::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(residual.getId()));
    auto physicalOutput = dynamic_pointer_cast<Impl::NetworkOutput>(stampedNetwork.getPhysicalLayerFromApiLayer(output.getId()));
    auto physicalLayer = dynamic_pointer_cast<Impl::CustomLayer>(stampedNetwork.getPhysicalLayerFromApiLayer(layer.getId()));
    ASSERT_NE(physicalInput, nullptr);
    ASSERT_NE(physicalResidual, nullptr);
    ASSERT_NE(physicalOutput, nullptr);
    ASSERT_NE(physicalLayer, nullptr);

    const vector<float> x = {1.0f, -2.0f, 0.5f, 3.0f};
    const vector<float> w = {2.0f, -1.0f, 0.25f, 4.0f};
    const vector<float> skipValues = eighths(16, 5.5);
    Stream stream = physicalLayer->getStreams()[0];
    setParameterTensor(physicalLayer->getParameter("weights"), w, stream);
    stream.synchronize();

    Impl::Tensor inputHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, 2, 2, 1}));
    Impl::Tensor residualHost(cpuPlacement, Impl::TensorDescriptor(dataType, {batchSize, 4, 4, 1}));
    writeCpuTensor(inputHost, x);
    writeCpuTensor(residualHost, skipValues);
    physicalInput->forward(inputHost, false, batchSize);
    physicalResidual->forward(residualHost, false, batchSize);
    Event outputReady = physicalOutput->getOutputReadyEvent();
    outputReady.synchronize();

    vector<float> expected = g.forward(x, w, {});
    for (uint64_t i = 0; i < expected.size(); ++i)
        expected[i] += skipValues[i];
    expectAllClose(readCpuTensor(physicalOutput->getFeatureOutput().value()), expected, 1e-4f, 1e-4f, "transposed convolution residual epilogue");
}

TEST(ConvolutionTranspose2dApi, ArchitectureSaveLoadRoundTripPreservesTheGeometryAndTheLoadedLayerRunsForward) {
    const TransposeCase& c = transposeCases().at(0);
    const TransposeGeometry& g = c.geometry;
    const uint32_t batchSize = static_cast<uint32_t>(g.N);
    const string networkName = "conv_transpose_2d_arch_round_trip";
    filesystem::path archiveDir = makeUniqueTestArchiveDir(networkName);

    try {
        Api::Network network(networkName);
        Api::NetworkInput input =
            Api::NetworkInput::Builder().network(network).name("input").dimensions({g.H, g.W, g.C}).dataType(c.dataType).build();
        Api::ConvolutionTranspose2d layer = builderFor(c, network, input.getFeatureOutput().value()).build();
        Api::NetworkOutput output =
            Api::NetworkOutput::Builder().network(network).name("output").inputTensor(layer.getFeatureOutput().value()).dataType(c.dataType).build();
        const json saved = layer.architectureJson();

        network.save(archiveDir.string(), true);

        Api::Network loadedNetwork(networkName);
        loadedNetwork.load(archiveDir.string());

        shared_ptr<Api::NetworkInput> loadedInput = findOnlyLayerOfType<Api::NetworkInput>(loadedNetwork);
        shared_ptr<Api::ConvolutionTranspose2d> loadedLayer = findOnlyLayerOfType<Api::ConvolutionTranspose2d>(loadedNetwork);
        shared_ptr<Api::NetworkOutput> loadedOutput = findOnlyLayerOfType<Api::NetworkOutput>(loadedNetwork);
        ASSERT_NE(loadedInput, nullptr);
        ASSERT_NE(loadedLayer, nullptr);
        ASSERT_NE(loadedOutput, nullptr);

        const json j = loadedLayer->architectureJson();
        EXPECT_EQ(j.at("layer_type").get<string>(), "convolution_transpose_2d");
        for (const char* key : {"filter_size", "stride", "dilation", "padding_mode", "padding", "output_padding", "num_output_channels", "groups",
                                "has_bias", "compute_data_type", "activation", "epilogue"})
            EXPECT_EQ(j.at(key), saved.at(key)) << key;
        EXPECT_EQ(j.at("padding"), json::parse("[[1, 1], [1, 1]]"));
        EXPECT_EQ(j.at("output_padding"), json::parse("[1, 1]"));
        EXPECT_EQ(loadedLayer->getPaddingMode(), Api::ConvolutionPaddingMode::EXPLICIT);
        EXPECT_EQ(loadedLayer->getVerticalOutputPadding(), 1u);
        EXPECT_EQ(loadedLayer->getFeatureOutput().value().getDimensions(), (vector<uint64_t>{g.OH, g.OW, g.K}));

        shared_ptr<Api::PlacedNetwork> placedNetwork = loadedNetwork.place(batchSize, /*inferenceOnly=*/true);
        Impl::StampedNetwork& stampedNetwork = placedNetwork->getStampedNetwork(0);
        auto physicalInput = dynamic_pointer_cast<Impl::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(loadedInput->getId()));
        auto physicalOutput = dynamic_pointer_cast<Impl::NetworkOutput>(stampedNetwork.getPhysicalLayerFromApiLayer(loadedOutput->getId()));
        auto physicalLayer = dynamic_pointer_cast<Impl::CustomLayer>(stampedNetwork.getPhysicalLayerFromApiLayer(loadedLayer->getId()));
        ASSERT_NE(physicalInput, nullptr);
        ASSERT_NE(physicalOutput, nullptr);
        ASSERT_NE(physicalLayer, nullptr);

        const vector<float> x = eighths(g.N * g.H * g.W * g.C, 0.6);
        const vector<float> w = eighths(g.C * g.R * g.S * (g.K / g.groups), 1.1);
        const vector<float> bias = eighths(g.K, 2.4);
        Stream stream = physicalLayer->getStreams()[0];
        setParameterTensor(physicalLayer->getParameter("weights"), w, stream);
        setParameterTensor(physicalLayer->getParameter("biases"), bias, stream);
        stream.synchronize();

        Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(c.dataType, {g.N, g.H, g.W, g.C}));
        writeCpuTensor(featureInHost, x);
        const vector<float> actual = runForward(*physicalInput, *physicalOutput, featureInHost, batchSize);
        expectAllClose(actual, g.forward(x, w, bias), c.atol, c.rtol, "loaded transposed convolution output");

        // Records the layer could not have written are refused: an output padding of a whole stride, paddings that are
        // not samePadding()'s under its name (a 3-tap filter at stride 2 pads 0 before and 1 after), a missing field.
        shared_ptr<thor_file::TarReader> noArchive;
        Api::Network scratch("conv_transpose_2d_wrong_record");
        json wrongOutputPadding = saved;
        wrongOutputPadding["output_padding"] = json::parse("[2, 1]");
        EXPECT_THROW(Api::ConvolutionTranspose2d::deserialize(noArchive, wrongOutputPadding, &scratch), std::runtime_error);
        json wrongMode = saved;
        wrongMode["output_padding"] = json::parse("[0, 0]");
        wrongMode["padding_mode"] = "same_upper";
        EXPECT_THROW(Api::ConvolutionTranspose2d::deserialize(noArchive, wrongMode, &scratch), std::runtime_error);
        json missingField = saved;
        missingField.erase("groups");
        EXPECT_THROW(Api::ConvolutionTranspose2d::deserialize(noArchive, missingField, &scratch), std::runtime_error);
    } catch (...) {
        filesystem::remove_all(archiveDir);
        throw;
    }
    filesystem::remove_all(archiveDir);
}

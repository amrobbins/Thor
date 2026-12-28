#include "DeepLearning/Api/Layers/Learning/ConvolutionTranspose1d.h"
#include "DeepLearning/Api/Layers/Learning/ConvolutionTranspose3d.h"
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

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

// ConvolutionTranspose1d and ConvolutionTranspose3d: the ranks beside ConvolutionTranspose2d (its tests are
// ConvolutionTranspose2dTest.cpp) on the implementation the three share, each against the definition.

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

// A transposed convolution by its definition at rank 3: x [N, D, H, W, C], w [C, T, R, S, K / groups],
// y [N, OD, OH, OW, K]; an axis the layer does not have is 1 long with a 1-tap filter, where the bytes are the lower
// rank's own ([N, W, C] is [N, 1, 1, W, C]). Input position i and tap t of an axis meet at output
// i * stride - pre + t * dilation, where that is inside the output; input channel c of group g = c / (C / groups)
// reaches that group's K / groups output channels.
struct TransposeGeometry3 {
    uint64_t N;
    array<uint64_t, 3> in;
    uint64_t C, K;
    array<uint64_t, 3> filter;
    uint64_t groups;
    array<uint64_t, 3> stride, dilation, pre, out;

    // visit(index into x, index into w, index into y) for every product of the definition.
    template <typename Visit>
    void forEachProduct(Visit visit) const {
        const uint64_t cPerGroup = C / groups, kPerGroup = K / groups;
        array<uint64_t, 3> i{}, t{};
        for (uint64_t n = 0; n < N; ++n)
            for (i[0] = 0; i[0] < in[0]; ++i[0])
                for (i[1] = 0; i[1] < in[1]; ++i[1])
                    for (i[2] = 0; i[2] < in[2]; ++i[2])
                        for (t[0] = 0; t[0] < filter[0]; ++t[0])
                            for (t[1] = 0; t[1] < filter[1]; ++t[1])
                                for (t[2] = 0; t[2] < filter[2]; ++t[2]) {
                                    array<uint64_t, 3> o{};
                                    bool inside = true;
                                    for (int axis = 0; axis < 3; ++axis) {
                                        const int64_t at = static_cast<int64_t>(i[axis] * stride[axis] + t[axis] * dilation[axis]) -
                                                           static_cast<int64_t>(pre[axis]);
                                        inside = inside && at >= 0 && at < static_cast<int64_t>(out[axis]);
                                        o[axis] = static_cast<uint64_t>(at);
                                    }
                                    if (!inside)
                                        continue;
                                    const uint64_t xAt = ((n * in[0] + i[0]) * in[1] + i[1]) * in[2] + i[2];
                                    const uint64_t yAt = ((n * out[0] + o[0]) * out[1] + o[1]) * out[2] + o[2];
                                    const uint64_t tapAt = (t[0] * filter[1] + t[1]) * filter[2] + t[2];
                                    for (uint64_t c = 0; c < C; ++c)
                                        for (uint64_t kLocal = 0; kLocal < kPerGroup; ++kLocal)
                                            visit(xAt * C + c,
                                                  ((c * filter[0] * filter[1] * filter[2]) + tapAt) * kPerGroup + kLocal,
                                                  yAt * K + (c / cPerGroup) * kPerGroup + kLocal);
                                }
    }

    uint64_t inputCount() const { return N * in[0] * in[1] * in[2] * C; }
    uint64_t outputCount() const { return N * out[0] * out[1] * out[2] * K; }
    uint64_t weightCount() const { return C * filter[0] * filter[1] * filter[2] * (K / groups); }

    vector<float> forward(const vector<float>& x, const vector<float>& w, const vector<float>& bias) const {
        vector<double> y(outputCount(), 0.0);
        forEachProduct([&](uint64_t xi, uint64_t wi, uint64_t yi) { y[yi] += static_cast<double>(x[xi]) * w[wi]; });
        vector<float> values(y.size());
        for (uint64_t at = 0; at < y.size(); ++at)
            values[at] = static_cast<float>(y[at] + (bias.empty() ? 0.0 : static_cast<double>(bias[at % K])));
        return values;
    }
    vector<float> inputGradient(const vector<float>& dy, const vector<float>& w) const {
        vector<double> dx(inputCount(), 0.0);
        forEachProduct([&](uint64_t xi, uint64_t wi, uint64_t yi) { dx[xi] += static_cast<double>(dy[yi]) * w[wi]; });
        return vector<float>(dx.begin(), dx.end());
    }
    vector<float> weightsGradient(const vector<float>& x, const vector<float>& dy) const {
        vector<double> dw(weightCount(), 0.0);
        forEachProduct([&](uint64_t xi, uint64_t wi, uint64_t yi) { dw[wi] += static_cast<double>(x[xi]) * dy[yi]; });
        return vector<float>(dw.begin(), dw.end());
    }
    vector<float> biasGradient(const vector<float>& dy) const {
        vector<double> db(K, 0.0);
        for (uint64_t at = 0; at < dy.size(); ++at)
            db[at % K] += dy[at];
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

// A layer of `g` built by makeLayer(network, input tensor, weights' optimizer, bias's optimizer), placed for training:
// its forward against the definition, then a backward pass's input gradient, and its weights and bias after one SGD
// step against the definition's gradients. inputDims and outputDims are the layer's own, without the batch.
template <typename MakeLayer>
void trainsAgainstTheDefinition(DataType dataType,
                                const TransposeGeometry3& g,
                                const vector<uint64_t>& inputDims,
                                const vector<uint64_t>& outputDims,
                                bool hasBias,
                                float atol,
                                float rtol,
                                MakeLayer makeLayer) {
    const uint32_t batchSize = static_cast<uint32_t>(g.N);
    constexpr float learningRate = 0.25f;
    shared_ptr<Api::Sgd> weightsSgd = Api::Sgd::Builder().initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();
    shared_ptr<Api::Sgd> biasesSgd = Api::Sgd::Builder().initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();

    Api::Network network("convTransposeTrains");
    Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions(inputDims).dataType(dataType).build();
    Api::GradientRivet inputRivet = Api::GradientRivet::Builder().network(network).tensor(input.getFeatureOutput().value()).build();
    const auto layer = makeLayer(network, inputRivet.getFeatureOutput().value(), weightsSgd, biasesSgd);
    ASSERT_EQ(layer.getFeatureOutput().value().getDimensions(), outputDims);
    Api::GradientRivet outputRivet = Api::GradientRivet::Builder().network(network).tensor(layer.getFeatureOutput().value()).build();
    Api::NetworkOutput output =
        Api::NetworkOutput::Builder().network(network).name("output").inputTensor(outputRivet.getFeatureOutput().value()).dataType(dataType).build();

    shared_ptr<Api::PlacedNetwork> placedNetwork = network.place(batchSize, /*inferenceOnly=*/false);
    ASSERT_NE(placedNetwork, nullptr);
    Impl::StampedNetwork& stampedNetwork = placedNetwork->getStampedNetwork(0);
    auto physicalInput = dynamic_pointer_cast<Impl::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(input.getId()));
    auto physicalOutput = dynamic_pointer_cast<Impl::NetworkOutput>(stampedNetwork.getPhysicalLayerFromApiLayer(output.getId()));
    auto physicalLayer = dynamic_pointer_cast<Impl::CustomLayer>(stampedNetwork.getPhysicalLayerFromApiLayer(layer.getId()));
    ASSERT_NE(physicalInput, nullptr);
    ASSERT_NE(physicalOutput, nullptr);
    ASSERT_NE(physicalLayer, nullptr);
    ASSERT_TRUE(physicalLayer->getGradientUpdateStream().has_value());
    Stream stream = physicalLayer->getStreams()[0];
    Stream gradientStream = physicalLayer->getGradientUpdateStream().value();

    const vector<float> x = eighths(g.inputCount(), 0.3);
    const vector<float> w = eighths(g.weightCount(), 1.7);
    const vector<float> bias = hasBias ? eighths(g.K, 2.9) : vector<float>{};
    const vector<float> dy = eighths(g.outputCount(), 4.1);
    setParameterTensor(physicalLayer->getParameter("weights"), w, stream);
    if (hasBias)
        setParameterTensor(physicalLayer->getParameter("biases"), bias, stream);
    stream.synchronize();

    vector<uint64_t> placedInputDims = {g.N};
    placedInputDims.insert(placedInputDims.end(), inputDims.begin(), inputDims.end());
    Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(dataType, placedInputDims));
    writeCpuTensor(featureInHost, x);
    const vector<float> actualForward = runForward(*physicalInput, *physicalOutput, featureInHost, batchSize);
    expectAllClose(actualForward, g.forward(x, w, bias), atol, rtol, "feature out");

    ASSERT_GT(physicalLayer->getErrorInputs().size(), 0u);
    ASSERT_TRUE(physicalLayer->getErrorInputs()[0].has_value());
    ASSERT_GT(physicalLayer->getErrorOutputs().size(), 0u);
    ASSERT_TRUE(physicalLayer->getErrorOutputs()[0].has_value());
    Impl::Tensor errorInput = physicalLayer->getErrorInputs()[0].value();
    Impl::Tensor errorInputHost = errorInput.clone(cpuPlacement);
    writeCpuTensor(errorInputHost, dy);
    errorInput.copyFromAsync(errorInputHost, stream);
    physicalLayer->backward(errorInput, batchSize);

    Impl::Tensor errorOutputHost = copyTensorToCpu(physicalLayer->getErrorOutputs()[0].value(), stream);
    Impl::Tensor weightsAfterHost = copyTensorToCpu(physicalLayer->getParameter("weights")->getStorage().value(), gradientStream);
    stream.synchronize();
    gradientStream.synchronize();
    expectAllClose(readCpuTensor(errorOutputHost), g.inputGradient(dy, w), atol, rtol, "error out");
    expectAllClose(readCpuTensor(weightsAfterHost), sgdUpdatedReference(w, g.weightsGradient(x, dy), batchSize, learningRate), atol, rtol,
                   "weights after");
    if (hasBias) {
        Impl::Tensor biasesAfterHost = copyTensorToCpu(physicalLayer->getParameter("biases")->getStorage().value(), gradientStream);
        gradientStream.synchronize();
        expectAllClose(readCpuTensor(biasesAfterHost), sgdUpdatedReference(bias, g.biasGradient(dy), batchSize, learningRate), atol, rtol,
                       "biases after");
    }
}

// A network of the layer makeLayer(network, input tensor) builds, saved and loaded: the loaded layer's record is the
// saved one's, and its forward is the definition's.
template <typename LayerT, typename MakeLayer>
void saveLoadRoundTrip(const string& networkName,
                       DataType dataType,
                       const TransposeGeometry3& g,
                       const vector<uint64_t>& inputDims,
                       const vector<uint64_t>& outputDims,
                       MakeLayer makeLayer) {
    const uint32_t batchSize = static_cast<uint32_t>(g.N);
    filesystem::path archiveDir = makeUniqueTestArchiveDir(networkName);
    try {
        Api::Network network(networkName);
        Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions(inputDims).dataType(dataType).build();
        const LayerT layer = makeLayer(network, input.getFeatureOutput().value());
        Api::NetworkOutput output =
            Api::NetworkOutput::Builder().network(network).name("output").inputTensor(layer.getFeatureOutput().value()).dataType(dataType).build();
        const json saved = layer.architectureJson();
        network.save(archiveDir.string(), true);

        Api::Network loadedNetwork(networkName);
        loadedNetwork.load(archiveDir.string());
        shared_ptr<Api::NetworkInput> loadedInput = findOnlyLayerOfType<Api::NetworkInput>(loadedNetwork);
        shared_ptr<LayerT> loadedLayer = findOnlyLayerOfType<LayerT>(loadedNetwork);
        shared_ptr<Api::NetworkOutput> loadedOutput = findOnlyLayerOfType<Api::NetworkOutput>(loadedNetwork);
        ASSERT_NE(loadedInput, nullptr);
        ASSERT_NE(loadedLayer, nullptr);
        ASSERT_NE(loadedOutput, nullptr);
        const json j = loadedLayer->architectureJson();
        for (const char* key : {"layer_type", "filter_size", "stride", "dilation", "padding_mode", "padding", "output_padding",
                                "num_output_channels", "groups", "has_bias", "compute_data_type", "activation", "epilogue"})
            EXPECT_EQ(j.at(key), saved.at(key)) << key;
        EXPECT_EQ(loadedLayer->getAxes(), layer.getAxes());
        EXPECT_EQ(loadedLayer->getFeatureOutput().value().getDimensions(), outputDims);

        shared_ptr<Api::PlacedNetwork> placedNetwork = loadedNetwork.place(batchSize, /*inferenceOnly=*/true);
        Impl::StampedNetwork& stampedNetwork = placedNetwork->getStampedNetwork(0);
        auto physicalInput = dynamic_pointer_cast<Impl::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(loadedInput->getId()));
        auto physicalOutput = dynamic_pointer_cast<Impl::NetworkOutput>(stampedNetwork.getPhysicalLayerFromApiLayer(loadedOutput->getId()));
        auto physicalLayer = dynamic_pointer_cast<Impl::CustomLayer>(stampedNetwork.getPhysicalLayerFromApiLayer(loadedLayer->getId()));
        ASSERT_NE(physicalInput, nullptr);
        ASSERT_NE(physicalOutput, nullptr);
        ASSERT_NE(physicalLayer, nullptr);
        const vector<float> x = eighths(g.inputCount(), 0.6);
        const vector<float> w = eighths(g.weightCount(), 1.1);
        const vector<float> bias = eighths(g.K, 2.4);
        Stream stream = physicalLayer->getStreams()[0];
        setParameterTensor(physicalLayer->getParameter("weights"), w, stream);
        setParameterTensor(physicalLayer->getParameter("biases"), bias, stream);
        stream.synchronize();
        vector<uint64_t> placedInputDims = {g.N};
        placedInputDims.insert(placedInputDims.end(), inputDims.begin(), inputDims.end());
        Impl::Tensor featureInHost(cpuPlacement, Impl::TensorDescriptor(dataType, placedInputDims));
        writeCpuTensor(featureInHost, x);
        const vector<float> actual = runForward(*physicalInput, *physicalOutput, featureInHost, batchSize);
        expectAllClose(actual, g.forward(x, w, bias), 1e-3f, 1e-3f, "loaded transposed convolution output");
    } catch (...) {
        filesystem::remove_all(archiveDir);
        throw;
    }
    filesystem::remove_all(archiveDir);
}

// Rank 1, FP32: 5 positions of 4 channels in 2 groups to 6 channels, 4 taps at stride 3, padding 1 and 2, output
// padding 2: (5 - 1) * 3 + 4 - 3 + 2 = 15.
const TransposeGeometry3 kSequence{2, {1, 1, 5}, 4, 6, {1, 1, 4}, 2, {1, 1, 3}, {1, 1, 1}, {0, 0, 1}, {1, 1, 15}};
// Rank 3, FP32: the decoder's doubling of 2 x 3 x 2, 3 x 3 x 3 at stride 2 with padding 1 and output padding 1.
const TransposeGeometry3 kVolume{1, {2, 3, 2}, 2, 3, {3, 3, 3}, 1, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}, {4, 6, 4}};

Api::ConvolutionTranspose1d::Builder sequenceBuilder(Api::Network& network, Api::Tensor tensor) {
    Api::ConvolutionTranspose1d::Builder builder;
    builder.network(network).featureInput(tensor).numOutputChannels(6).filterWidth(4).groups(2).stride(3).padding(1, 2).outputPadding(2);
    builder.hasBias(true).noActivation();
    return builder;
}

Api::ConvolutionTranspose3d::Builder volumeBuilder(Api::Network& network, Api::Tensor tensor) {
    Api::ConvolutionTranspose3d::Builder builder;
    builder.network(network).featureInput(tensor).numOutputChannels(3).filterDepth(3).filterHeight(3).filterWidth(3);
    builder.depthStride(2).verticalStride(2).horizontalStride(2).padding(1, 1, 1, 1, 1, 1).outputPadding(1).hasBias(true).noActivation();
    return builder;
}

}  // namespace

TEST(ConvolutionTranspose1dApi, DefaultsShapeWeightsAndRecord) {
    Api::Network network("convTranspose1dDefaults");
    Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions({7, 6}).dataType(DataType::BF16).build();
    Api::ConvolutionTranspose1d layer = Api::ConvolutionTranspose1d::Builder()
                                            .network(network)
                                            .featureInput(input.getFeatureOutput().value())
                                            .numOutputChannels(4)
                                            .filterWidth(3)
                                            .groups(2)
                                            .build();

    // No padding: (7 - 1) + 3 = 9.
    EXPECT_EQ(layer.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{9, 4}));
    EXPECT_EQ(layer.getLayerType(), "ConvolutionTranspose1d");
    EXPECT_EQ(layer.getRank(), 1u);
    EXPECT_EQ(layer.getFilterWidth(), 3u);
    EXPECT_EQ(layer.getStride(), 1u);
    EXPECT_EQ(layer.getDilation(), 1u);
    EXPECT_EQ(layer.getOutputPadding(), 0u);
    EXPECT_FALSE(layer.getHasBias());
    const json j = layer.architectureJson();
    EXPECT_EQ(j.size(), 20u);
    EXPECT_EQ(j.at("layer_type").get<string>(), "convolution_transpose_1d");
    EXPECT_EQ(j.at("filter_size"), json::parse("[3]"));
    EXPECT_EQ(j.at("padding"), json::parse("[[0, 0]]"));
    EXPECT_EQ(j.at("activation").at("layer_type").get<string>(), "swish");
    EXPECT_EQ(j.at("parameters").at("weights").at("shape"), json::parse("[6, 3, 2]"));

    // A sequence, not an image; an output padding of a whole stride; a bias in front of a normalization.
    EXPECT_ANY_THROW(Api::ConvolutionTranspose1d::Builder().featureInput(Api::Tensor(DataType::BF16, {4, 4, 6})));
    const auto base = [&]() {
        Api::ConvolutionTranspose1d::Builder builder;
        builder.network(network).featureInput(input.getFeatureOutput().value()).numOutputChannels(4).filterWidth(3);
        return builder;
    };
    EXPECT_THROW(base().stride(2).outputPadding(2).build(), std::invalid_argument);
    EXPECT_THROW(base().hasBias(true).batchNormalization().build(), std::invalid_argument);
    // samePadding(): twice the input at stride 2.
    EXPECT_EQ(base().stride(2).samePadding().build().getFeatureOutput().value().getDimensions(), (vector<uint64_t>{14, 4}));
}

TEST(ConvolutionTranspose1dApi, GroupsAStrideUnevenPaddingAndOutputPaddingTrain) {
    trainsAgainstTheDefinition(DataType::FP32, kSequence, {5, 4}, {15, 6}, true, 1e-3f, 1e-3f,
                               [](Api::Network& network, Api::Tensor tensor, shared_ptr<Api::Sgd> weightsSgd, shared_ptr<Api::Sgd> biasesSgd) {
                                   return sequenceBuilder(network, tensor).weightsOptimizer(weightsSgd).biasesOptimizer(biasesSgd).build();
                               });
}

TEST(ConvolutionTranspose1dApi, SamePaddingWithADilatedFilterTrainsInBf16) {
    // 6 positions, 3 taps at dilation 3 (reaching 7) and stride 2: padding 2 before and 3 after, 12 positions out.
    const TransposeGeometry3 g{2, {1, 1, 6}, 4, 4, {1, 1, 3}, 1, {1, 1, 2}, {1, 1, 3}, {0, 0, 2}, {1, 1, 12}};
    trainsAgainstTheDefinition(DataType::BF16, g, {6, 4}, {12, 4}, false, 8e-2f, 8e-2f,
                               [](Api::Network& network, Api::Tensor tensor, shared_ptr<Api::Sgd> weightsSgd, shared_ptr<Api::Sgd> biasesSgd) {
                                   Api::ConvolutionTranspose1d::Builder builder;
                                   builder.network(network).featureInput(tensor).numOutputChannels(4).filterWidth(3).stride(2).dilation(3);
                                   return builder.samePadding().noActivation().weightsOptimizer(weightsSgd).biasesOptimizer(biasesSgd).build();
                               });
}

TEST(ConvolutionTranspose1dApi, ArchitectureSaveLoadRoundTripPreservesTheGeometryAndTheLoadedLayerRunsForward) {
    saveLoadRoundTrip<Api::ConvolutionTranspose1d>(
        "conv_transpose_1d_arch_round_trip", DataType::FP32, kSequence, {5, 4}, {15, 6},
        [](Api::Network& network, Api::Tensor tensor) { return sequenceBuilder(network, tensor).build(); });
}

TEST(ConvolutionTranspose3dApi, DefaultsShapeWeightsAndRecord) {
    Api::Network network("convTranspose3dDefaults");
    Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions({3, 4, 5, 6}).dataType(DataType::BF16).build();
    Api::ConvolutionTranspose3d layer = Api::ConvolutionTranspose3d::Builder()
                                            .network(network)
                                            .featureInput(input.getFeatureOutput().value())
                                            .numOutputChannels(4)
                                            .filterDepth(2)
                                            .filterHeight(3)
                                            .filterWidth(2)
                                            .groups(2)
                                            .build();

    // No padding: (3 - 1) + 2, (4 - 1) + 3 and (5 - 1) + 2.
    EXPECT_EQ(layer.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{4, 6, 6, 4}));
    EXPECT_EQ(layer.getLayerType(), "ConvolutionTranspose3d");
    EXPECT_EQ(layer.getRank(), 3u);
    EXPECT_EQ(layer.getFilterDepth(), 2u);
    EXPECT_EQ(layer.getFilterHeight(), 3u);
    EXPECT_EQ(layer.getFilterWidth(), 2u);
    EXPECT_EQ(layer.getDepthStride(), 1u);
    EXPECT_EQ(layer.getHorizontalDilation(), 1u);
    EXPECT_EQ(layer.getPaddingBack(), 0u);
    EXPECT_EQ(layer.getVerticalOutputPadding(), 0u);
    const json j = layer.architectureJson();
    EXPECT_EQ(j.size(), 20u);
    EXPECT_EQ(j.at("layer_type").get<string>(), "convolution_transpose_3d");
    EXPECT_EQ(j.at("filter_size"), json::parse("[2, 3, 2]"));
    EXPECT_EQ(j.at("padding"), json::parse("[[0, 0], [0, 0], [0, 0]]"));
    EXPECT_EQ(j.at("parameters").at("weights").at("shape"), json::parse("[6, 2, 3, 2, 2]"));

    const auto base = [&]() {
        Api::ConvolutionTranspose3d::Builder builder;
        builder.network(network).featureInput(input.getFeatureOutput().value()).numOutputChannels(4).filterDepth(3).filterHeight(3).filterWidth(3);
        return builder;
    };
    EXPECT_THROW(base().depthStride(2).verticalStride(2).horizontalStride(2).depthOutputPadding(2).build(), std::invalid_argument);
    EXPECT_THROW(base().groups(4).build(), std::invalid_argument);
    // samePadding(): each stride times its extent; the paddings a Convolution3d's samePadding() has (3 taps at stride 2:
    // none before, 1 after).
    Api::ConvolutionTranspose3d same = base().depthStride(2).verticalStride(1).horizontalStride(2).samePadding().build();
    EXPECT_EQ(same.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{6, 4, 10, 4}));
    EXPECT_EQ(same.getPaddingFront(), 0u);
    EXPECT_EQ(same.getPaddingBack(), 1u);
    EXPECT_EQ(same.getPaddingTop(), 1u);
    EXPECT_EQ(same.getPaddingBottom(), 1u);
}

TEST(ConvolutionTranspose3dApi, DoublesAVolumeWithOutputPaddingAndTrains) {
    trainsAgainstTheDefinition(DataType::FP32, kVolume, {2, 3, 2, 2}, {4, 6, 4, 3}, true, 1e-3f, 1e-3f,
                               [](Api::Network& network, Api::Tensor tensor, shared_ptr<Api::Sgd> weightsSgd, shared_ptr<Api::Sgd> biasesSgd) {
                                   return volumeBuilder(network, tensor).weightsOptimizer(weightsSgd).biasesOptimizer(biasesSgd).build();
                               });
}

// A filter of the stride's extent, without padding, in each of the forms a layer has then (ConvTransposeForm).
TEST(ConvolutionTranspose3dApi, BlocksOfAMatrixProductTrainInEveryFormAtRanksOneAndThree) {
    using Impl::ConvTransposeForm;
    const TransposeGeometry3 sequence{2, {1, 1, 5}, 4, 3, {1, 1, 3}, 1, {1, 1, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 15}};
    const TransposeGeometry3 volume{2, {2, 3, 2}, 4, 3, {2, 1, 3}, 1, {2, 1, 3}, {1, 1, 1}, {0, 0, 0}, {4, 3, 6}};
    struct ScopedForm {
        explicit ScopedForm(ConvTransposeForm form) { Impl::setConvTransposeFormForTests(form); }
        ~ScopedForm() { Impl::setConvTransposeFormForTests(std::nullopt); }
    };
    for (const ConvTransposeForm form : {ConvTransposeForm::LIBRARY, ConvTransposeForm::GEMM, ConvTransposeForm::MIXED, ConvTransposeForm::RULE}) {
        const ScopedForm scope(form);
        for (const DataType dataType : {DataType::FP32, DataType::BF16, DataType::FP16}) {
            SCOPED_TRACE("form " + to_string(static_cast<int>(form)) + ", " + Impl::TensorDescriptor::getElementTypeName(dataType));
            const float tolerance = dataType == DataType::FP32 ? 1e-3f : 8e-2f;
            trainsAgainstTheDefinition(dataType, sequence, {5, 4}, {15, 3}, true, tolerance, tolerance,
                                       [](Api::Network& network, Api::Tensor tensor, shared_ptr<Api::Sgd> weightsSgd, shared_ptr<Api::Sgd> biasesSgd) {
                                           Api::ConvolutionTranspose1d::Builder builder;
                                           builder.network(network).featureInput(tensor).numOutputChannels(3).filterWidth(3).stride(3);
                                           return builder.hasBias(true).noActivation().weightsOptimizer(weightsSgd).biasesOptimizer(biasesSgd).build();
                                       });
            trainsAgainstTheDefinition(dataType, volume, {2, 3, 2, 4}, {4, 3, 6, 3}, true, tolerance, tolerance,
                                       [](Api::Network& network, Api::Tensor tensor, shared_ptr<Api::Sgd> weightsSgd, shared_ptr<Api::Sgd> biasesSgd) {
                                           Api::ConvolutionTranspose3d::Builder builder;
                                           builder.network(network).featureInput(tensor).numOutputChannels(3).filterDepth(2).filterHeight(1).filterWidth(3);
                                           builder.depthStride(2).horizontalStride(3).hasBias(true).noActivation();
                                           return builder.weightsOptimizer(weightsSgd).biasesOptimizer(biasesSgd).build();
                                       });
        }
    }
}

TEST(ConvolutionTranspose3dApi, GroupsUnevenStridesAndADilationWithSamePaddingTrainInFp16) {
    // 2 x 2 x 3 in two groups: 2 x 1 x 3 taps, the depth at stride 2 (4 planes), the width at dilation 2 (reaching 5:
    // padding 2 and 2).
    const TransposeGeometry3 g{2, {2, 2, 3}, 4, 4, {2, 1, 3}, 2, {2, 1, 1}, {1, 1, 2}, {0, 0, 2}, {4, 2, 3}};
    trainsAgainstTheDefinition(DataType::FP16, g, {2, 2, 3, 4}, {4, 2, 3, 4}, false, 8e-2f, 8e-2f,
                               [](Api::Network& network, Api::Tensor tensor, shared_ptr<Api::Sgd> weightsSgd, shared_ptr<Api::Sgd> biasesSgd) {
                                   Api::ConvolutionTranspose3d::Builder builder;
                                   builder.network(network).featureInput(tensor).numOutputChannels(4).filterDepth(2).filterHeight(1).filterWidth(3);
                                   builder.groups(2).depthStride(2).horizontalDilation(2).samePadding().noActivation();
                                   return builder.weightsOptimizer(weightsSgd).biasesOptimizer(biasesSgd).build();
                               });
}

TEST(ConvolutionTranspose3dApi, ArchitectureSaveLoadRoundTripPreservesTheGeometryAndTheLoadedLayerRunsForward) {
    saveLoadRoundTrip<Api::ConvolutionTranspose3d>(
        "conv_transpose_3d_arch_round_trip", DataType::FP32, kVolume, {2, 3, 2, 2}, {4, 6, 4, 3},
        [](Api::Network& network, Api::Tensor tensor) { return volumeBuilder(network, tensor).build(); });
}

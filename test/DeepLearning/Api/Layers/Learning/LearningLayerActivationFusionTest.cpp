// A learning layer (FullyConnected, Convolution1d/2d/3d) applies its activation in its own equation, on an output it
// sized before the activation. A gated linear unit halves the last axis, so it cannot be a learning layer's activation:
// the layers refuse it when they are built and when they are deserialized, and say to add it as its own layer after.
// None of these tests needs a GPU.

#include "DeepLearning/Api/Layers/Activations/BilinearGlu.h"
#include "DeepLearning/Api/Layers/Activations/Geglu.h"
#include "DeepLearning/Api/Layers/Activations/Gelu.h"
#include "DeepLearning/Api/Layers/Activations/Glu.h"
#include "DeepLearning/Api/Layers/Activations/Reglu.h"
#include "DeepLearning/Api/Layers/Activations/Relu.h"
#include "DeepLearning/Api/Layers/Activations/Softmax.h"
#include "DeepLearning/Api/Layers/Activations/Swiglu.h"
#include "DeepLearning/Api/Layers/Learning/Convolution1d.h"
#include "DeepLearning/Api/Layers/Learning/Convolution2d.h"
#include "DeepLearning/Api/Layers/Learning/Convolution3d.h"
#include "DeepLearning/Api/Layers/Learning/FullyConnected.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkInput.h"
#include "DeepLearning/Api/Network/Network.h"

#include "gtest/gtest.h"

#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace Api = Thor;
using DataType = ThorImplementation::DataType;
using json = nlohmann::json;
using std::shared_ptr;
using std::string;
using std::vector;

namespace {

// Every gated linear unit, as a learning layer's builder takes it (a template: no network, no feature input).
vector<shared_ptr<Api::Activation>> gatedLinearUnits() {
    return {Api::Glu::Builder().build(),
            Api::Reglu::Builder().build(),
            Api::Geglu::Builder().build(),
            Api::Swiglu::Builder().build(),
            Api::BilinearGlu::Builder().build()};
}

// Runs build, which must throw std::invalid_argument naming the layer and the activation and saying to add the
// activation as its own layer.
void expectRefused(const std::function<void()>& build, const string& layer, const shared_ptr<Api::Activation>& activation) {
    SCOPED_TRACE(layer + " with " + activation->getLayerType());
    try {
        build();
        ADD_FAILURE() << "the layer was built";
    } catch (const std::invalid_argument& e) {
        const string message = e.what();
        EXPECT_NE(message.find(layer + " cannot take the " + activation->getLayerType() + " activation as its own"), string::npos)
            << message;
        EXPECT_NE(message.find("as its own layer after it"), string::npos) << message;
    }
}

Api::RaggedTensor raggedTokens(Api::Network& network, uint64_t channels, uint64_t maxValuesPerRow = 6) {
    return Api::RaggedNetworkInput::Builder()
        .network(network)
        .name("tokens")
        .valuesDataType(DataType::FP32)
        .offsetsDataType(DataType::UINT32)
        .trailingDimensions({channels})
        .maxValuesPerRow(maxValuesPerRow)
        .build();
}

Api::Tensor denseInput(Api::Network& network, const vector<uint64_t>& dimensions) {
    return Api::NetworkInput::Builder()
        .network(network)
        .name("input")
        .dimensions(dimensions)
        .dataType(DataType::FP32)
        .build()
        .getFeatureOutput()
        .value();
}

}  // namespace

TEST(LearningLayerActivationFusion, GatedLinearUnitsAreNotALearningLayersActivation) {
    for (const shared_ptr<Api::Activation>& glu : gatedLinearUnits()) {
        SCOPED_TRACE(glu->getLayerType());
        EXPECT_FALSE(glu->supportsLearningLayerFusion());
        EXPECT_FALSE(glu->supportsRaggedLearningLayerFusion());
        EXPECT_TRUE(glu->supportsRaggedStandalone());  // still a standalone ragged activation
        EXPECT_THROW(Api::Activation::requireLearningLayerFusion(glu, "FullyConnected"), std::invalid_argument);
    }

    // Shape-preserving activations stay fusable; Softmax keeps its own ragged boundary.
    const shared_ptr<Api::Activation> relu = Api::Relu::Builder().build();
    const shared_ptr<Api::Activation> gelu = Api::Gelu::Builder().build();
    const shared_ptr<Api::Activation> softmax = Api::Softmax::Builder().build();
    for (const shared_ptr<Api::Activation>& activation : {relu, gelu, softmax}) {
        EXPECT_TRUE(activation->supportsLearningLayerFusion()) << activation->getLayerType();
        EXPECT_NO_THROW(Api::Activation::requireLearningLayerFusion(activation, "FullyConnected"));
    }
    EXPECT_TRUE(relu->supportsRaggedLearningLayerFusion());
    EXPECT_FALSE(softmax->supportsRaggedLearningLayerFusion());
    EXPECT_NO_THROW(Api::Activation::requireLearningLayerFusion(nullptr, "FullyConnected"));
}

TEST(LearningLayerActivationFusion, FullyConnectedRefusesAGatedLinearUnitOnDenseAndRaggedInputs) {
    for (const shared_ptr<Api::Activation>& glu : gatedLinearUnits()) {
        Api::Network dense("fc_glu_dense");
        const Api::Tensor input = denseInput(dense, {8});
        expectRefused(
            [&]() { (void)Api::FullyConnected::Builder().network(dense).featureInput(input).numOutputFeatures(16).activation(shared_ptr<Api::Activation>(glu)).build(); },
            "FullyConnected",
            glu);

        Api::Network ragged("fc_glu_ragged");
        const Api::RaggedTensor tokens = raggedTokens(ragged, 8);
        expectRefused(
            [&]() { (void)Api::FullyConnected::Builder().network(ragged).featureInput(tokens).numOutputFeatures(16).activation(shared_ptr<Api::Activation>(glu)).build(); },
            "FullyConnected",
            glu);
    }
}

TEST(LearningLayerActivationFusion, Convolution1dRefusesAGatedLinearUnitOnEveryEngine) {
    for (const shared_ptr<Api::Activation>& glu : gatedLinearUnits()) {
        // Dense: channel mixing (cuDNN) and depthwise (the direct kernels' geometry).
        for (const uint32_t groups : {1u, 8u}) {
            Api::Network network("conv1d_glu_dense");
            const Api::Tensor input = denseInput(network, {16, 8});  // [W, C]
            expectRefused(
                [&]() {
                    (void)Api::Convolution1d::Builder()
                        .network(network)
                        .featureInput(input)
                        .numOutputChannels(8)
                        .filterWidth(3)
                        .groups(groups)
                        .activation(shared_ptr<Api::Activation>(glu))
                        .build();
                },
                "Convolution1d",
                glu);
        }
        // Ragged: channel mixing (the GEMM and fold) and depthwise (the direct kernels).
        for (const uint32_t groups : {1u, 8u}) {
            Api::Network network("conv1d_glu_ragged");
            const Api::RaggedTensor tokens = raggedTokens(network, 8);
            expectRefused(
                [&]() {
                    (void)Api::Convolution1d::Builder()
                        .network(network)
                        .featureInput(tokens)
                        .numOutputChannels(8)
                        .filterWidth(3)
                        .groups(groups)
                        .causalPadding()
                        .activation(shared_ptr<Api::Activation>(glu))
                        .build();
                },
                "Convolution1d",
                glu);
        }
    }
}

TEST(LearningLayerActivationFusion, Convolution2dAnd3dRefuseAGatedLinearUnit) {
    for (const shared_ptr<Api::Activation>& glu : gatedLinearUnits()) {
        Api::Network network2d("conv2d_glu");
        const Api::Tensor input2d = denseInput(network2d, {6, 6, 4});
        expectRefused(
            [&]() {
                (void)Api::Convolution2d::Builder()
                    .network(network2d)
                    .featureInput(input2d)
                    .numOutputChannels(8)
                    .filterHeight(3)
                    .filterWidth(3)
                    .activation(shared_ptr<Api::Activation>(glu))
                    .build();
            },
            "Convolution2d",
            glu);

        Api::Network network3d("conv3d_glu");
        const Api::Tensor input3d = denseInput(network3d, {5, 6, 6, 4});
        expectRefused(
            [&]() {
                (void)Api::Convolution3d::Builder()
                    .network(network3d)
                    .featureInput(input3d)
                    .numOutputChannels(8)
                    .filterDepth(3)
                    .filterHeight(3)
                    .filterWidth(3)
                    .activation(shared_ptr<Api::Activation>(glu))
                    .build();
            },
            "Convolution3d",
            glu);
    }
}

TEST(LearningLayerActivationFusion, DeserializingALayerWithAGatedLinearUnitIsRefusedBeforeItJoinsTheNetwork) {
    const shared_ptr<Api::Activation> swiglu = Api::Swiglu::Builder().build();
    std::shared_ptr<thor_file::TarReader> reader;

    {
        Api::Network network("conv1d_glu_deserialize");
        const Api::RaggedTensor tokens = raggedTokens(network, 4);
        Api::Convolution1d conv = Api::Convolution1d::Builder()
                                      .network(network)
                                      .featureInput(tokens)
                                      .numOutputChannels(8)
                                      .filterWidth(3)
                                      .causalPadding()
                                      .activation(Api::Relu::Builder().build())
                                      .build();
        json arch = conv.architectureJson();
        arch["activation"] = swiglu->architectureJson();
        const uint32_t layerCount = network.getNumLayers();
        expectRefused([&]() { Api::Convolution1d::deserialize(reader, arch, &network); }, "Convolution1d", swiglu);
        EXPECT_EQ(network.getNumLayers(), layerCount);
    }
    {
        Api::Network network("fc_glu_deserialize");
        const Api::Tensor input = denseInput(network, {8});
        Api::FullyConnected fc = Api::FullyConnected::Builder()
                                     .network(network)
                                     .featureInput(input)
                                     .numOutputFeatures(16)
                                     .activation(Api::Relu::Builder().build())
                                     .build();
        json arch = fc.architectureJson();
        arch["activation"] = swiglu->architectureJson();
        const uint32_t layerCount = network.getNumLayers();
        expectRefused([&]() { Api::FullyConnected::deserialize(reader, arch, &network); }, "FullyConnected", swiglu);
        EXPECT_EQ(network.getNumLayers(), layerCount);
    }
}

TEST(LearningLayerActivationFusion, AGatedLinearUnitAfterTheLayerBuilds) {
    // What the refusal tells the user to do: the layer without an activation, then the gated linear unit as its own
    // layer, which halves the channels.
    Api::Network network("conv1d_then_swiglu");
    const Api::RaggedTensor tokens = raggedTokens(network, 8);
    Api::Convolution1d conv = Api::Convolution1d::Builder()
                                  .network(network)
                                  .featureInput(tokens)
                                  .numOutputChannels(16)
                                  .filterWidth(3)
                                  .causalPadding()
                                  .noActivation()
                                  .build();
    ASSERT_TRUE(conv.getRaggedFeatureOutput().has_value());
    const shared_ptr<Api::Activation> swiglu =
        Api::Swiglu::Builder().network(network).featureInput(conv.getRaggedFeatureOutput().value()).build();
    ASSERT_TRUE(swiglu->getRaggedFeatureOutput().has_value());
    EXPECT_EQ(swiglu->getRaggedFeatureOutput()->getValuesDimensions(), (vector<uint64_t>{6, 8}));
}

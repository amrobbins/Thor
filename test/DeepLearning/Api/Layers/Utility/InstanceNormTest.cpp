#include "DeepLearning/Api/Layers/Utility/InstanceNorm.h"
#include "DeepLearning/Api/Network/Network.h"

#include "gtest/gtest.h"

using namespace Thor;
using namespace std;
using json = nlohmann::json;

TEST(UtilityApiLayers, InstanceNormDerivesChannelCountFromLastFeatureDimension) {
    Network network("instance_norm_default_config");
    Tensor input(DataType::FP16, {16, 16, 8});

    InstanceNorm layer = InstanceNorm::Builder().network(network).featureInput(input).build();

    ASSERT_TRUE(layer.isInitialized());
    ASSERT_EQ(layer.getChannelCount(), 8u);
    ASSERT_DOUBLE_EQ(layer.getEpsilon(), 1.0e-5);
    ASSERT_EQ(layer.getParameterDataType(), DataType::FP32);

    optional<Tensor> output = layer.getFeatureOutput();
    ASSERT_TRUE(output.has_value());
    EXPECT_EQ(output.value().getDimensions(), input.getDimensions());
    EXPECT_EQ(output.value().getDataType(), input.getDataType());
}

TEST(UtilityApiLayers, InstanceNormAcceptsOneDimensionalSpatialInput) {
    Network network("instance_norm_1d_spatial");
    Tensor input(DataType::BF16, {32, 8});

    InstanceNorm layer = InstanceNorm::Builder().network(network).featureInput(input).epsilon(1.0e-4).build();

    EXPECT_EQ(layer.getChannelCount(), 8u);
    EXPECT_DOUBLE_EQ(layer.getEpsilon(), 1.0e-4);
    EXPECT_EQ(layer.getFeatureOutput().value().getDimensions(), input.getDimensions());
}

TEST(UtilityApiLayers, InstanceNormRejectsBadInputShape) {
    Network network("instance_norm_bad_shape");
    Tensor rankOne(DataType::FP16, {8});
    EXPECT_THROW(InstanceNorm::Builder().network(network).featureInput(rankOne).build(), std::invalid_argument);

}

// Thor's kernels take any channel count (cuDNN's primary engines wanted 16-bit channels in multiples of 8).
TEST(UtilityApiLayers, InstanceNormAcceptsAnyReducedPrecisionChannelCount) {
    Network network("instance_norm_any_channels");
    Tensor fp16FourChannels(DataType::FP16, {32, 4});
    EXPECT_NO_THROW(InstanceNorm::Builder().network(network).featureInput(fp16FourChannels).build());

    Tensor bf16ThreeChannels(DataType::BF16, {32, 3});
    EXPECT_NO_THROW(InstanceNorm::Builder().network(network).featureInput(bf16ThreeChannels).build());
}

TEST(UtilityApiLayers, InstanceNormRejectsUnsupportedDtypes) {
    Network network("instance_norm_bad_dtype");
    Tensor intInput(DataType::INT32, {16, 16, 8});
    EXPECT_THROW(InstanceNorm::Builder().network(network).featureInput(intInput).build(), std::invalid_argument);

    Tensor fpInput(DataType::FP16, {16, 16, 8});
    EXPECT_THROW(InstanceNorm::Builder().network(network).featureInput(fpInput).parameterDataType(DataType::FP16).build(),
                 std::invalid_argument);
}

TEST(UtilityApiLayers, InstanceNormArchitectureJsonContainsParameters) {
    Network network("instance_norm_architecture");
    Tensor input(DataType::FP32, {32, 32, 8});

    InstanceNorm layer = InstanceNorm::Builder().network(network).featureInput(input).build();
    json arch = layer.architectureJson();

    EXPECT_EQ(arch.at("layer_type").get<string>(), "instance_norm");
    EXPECT_EQ(arch.at("channel_count").get<uint64_t>(), 8u);
    EXPECT_TRUE(arch.at("parameters").contains("weights"));
    EXPECT_TRUE(arch.at("parameters").contains("biases"));
}

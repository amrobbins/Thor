#include "DeepLearning/Api/Layers/Utility/GroupNorm.h"
#include "DeepLearning/Api/Network/Network.h"

#include "gtest/gtest.h"

using namespace Thor;
using namespace std;
using json = nlohmann::json;

TEST(UtilityApiLayers, GroupNormDerivesChannelCountFromLastFeatureDimension) {
    Network network("group_norm_default_config");
    Tensor input(DataType::BF16, {16, 16, 320});

    GroupNorm layer = GroupNorm::Builder().network(network).featureInput(input).groups(32).build();

    ASSERT_TRUE(layer.isInitialized());
    ASSERT_EQ(layer.getChannelCount(), 320u);
    ASSERT_EQ(layer.getGroupCount(), 32u);
    ASSERT_DOUBLE_EQ(layer.getEpsilon(), 1.0e-5);
    ASSERT_EQ(layer.getParameterDataType(), DataType::FP32);

    optional<Tensor> output = layer.getFeatureOutput();
    ASSERT_TRUE(output.has_value());
    EXPECT_EQ(output.value().getDimensions(), input.getDimensions());
    EXPECT_EQ(output.value().getDataType(), input.getDataType());
}

// Any number of spatial dimensions, none included: [C] is a group's channels alone.
TEST(UtilityApiLayers, GroupNormAcceptsAnySpatialRank) {
    Network network("group_norm_spatial_ranks");
    Tensor sequence(DataType::FP16, {128, 64});
    GroupNorm oneGroup = GroupNorm::Builder().network(network).featureInput(sequence).groups(1).epsilon(1.0e-4).build();
    EXPECT_EQ(oneGroup.getGroupCount(), 1u);
    EXPECT_DOUBLE_EQ(oneGroup.getEpsilon(), 1.0e-4);

    Tensor volume(DataType::FP32, {4, 8, 8, 48});
    EXPECT_EQ(GroupNorm::Builder().network(network).featureInput(volume).groups(48).build().getGroupCount(), 48u);

    Tensor features(DataType::FP32, {64});
    GroupNorm noSpatial = GroupNorm::Builder().network(network).featureInput(features).groups(8).build();
    EXPECT_EQ(noSpatial.getFeatureOutput().value().getDimensions(), features.getDimensions());
}

TEST(UtilityApiLayers, GroupNormRequiresGroupsThatDivideTheChannels) {
    Network network("group_norm_bad_groups");
    Tensor input(DataType::FP16, {16, 16, 48});
    EXPECT_THROW(GroupNorm::Builder().network(network).featureInput(input).build(), std::invalid_argument);            // groups() is required
    EXPECT_THROW(GroupNorm::Builder().network(network).featureInput(input).groups(0).build(), std::invalid_argument);
    EXPECT_THROW(GroupNorm::Builder().network(network).featureInput(input).groups(32).build(), std::invalid_argument);  // 48 % 32 != 0
    EXPECT_THROW(GroupNorm::Builder().network(network).featureInput(input).groups(96).build(), std::invalid_argument);
    EXPECT_NO_THROW(GroupNorm::Builder().network(network).featureInput(input).groups(16).build());
}

TEST(UtilityApiLayers, GroupNormRejectsUnsupportedDtypesAndEpsilon) {
    Network network("group_norm_bad_dtype");
    Tensor intInput(DataType::INT32, {16, 16, 8});
    EXPECT_THROW(GroupNorm::Builder().network(network).featureInput(intInput).groups(2).build(), std::invalid_argument);

    Tensor fpInput(DataType::FP16, {16, 16, 8});
    EXPECT_THROW(GroupNorm::Builder().network(network).featureInput(fpInput).groups(2).parameterDataType(DataType::FP16).build(),
                 std::invalid_argument);
    EXPECT_THROW(GroupNorm::Builder().network(network).featureInput(fpInput).groups(2).epsilon(0.0).build(), std::invalid_argument);
}

TEST(UtilityApiLayers, GroupNormArchitectureJsonContainsGroupsAndParameters) {
    Network network("group_norm_architecture");
    Tensor input(DataType::FP32, {32, 32, 64});

    GroupNorm layer = GroupNorm::Builder().network(network).featureInput(input).groups(8).build();
    json arch = layer.architectureJson();

    EXPECT_EQ(arch.at("layer_type").get<string>(), "group_norm");
    EXPECT_EQ(arch.at("version").get<string>(), "1.0.0");
    EXPECT_EQ(arch.at("channel_count").get<uint64_t>(), 64u);
    EXPECT_EQ(arch.at("group_count").get<uint64_t>(), 8u);
    EXPECT_TRUE(arch.at("parameters").contains("weights"));
    EXPECT_TRUE(arch.at("parameters").contains("biases"));
}

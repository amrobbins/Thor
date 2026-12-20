#include "DeepLearning/Api/Layers/Learning/Attention.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Network/Network.h"
#include "gtest/gtest.h"

#include <chrono>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace Api = Thor;
using DataType = ThorImplementation::DataType;
using json = nlohmann::json;

namespace {
Api::RaggedTensor neutralQuery(Api::Network& network, const char* name, uint64_t m = 5) {
    return Api::RaggedNetworkInput::Builder().network(network).name(name)
        .valuesDataType(DataType::FP16).offsetsDataType(DataType::UINT32)
        .trailingDimensions({32}).maxValuesPerRow(m).build();
}

Api::RaggedTensor neutralKey(Api::Network& network, const char* name, uint64_t m = 7) {
    return Api::RaggedNetworkInput::Builder().network(network).name(name)
        .valuesDataType(DataType::FP16).offsetsDataType(DataType::UINT64)
        .trailingDimensions({32}).maxValuesPerRow(m).build();
}

Api::Attention makeAttention(Api::Network& network, const Api::RaggedTensor& q, const Api::RaggedTensor& k) {
    auto v = Api::RaggedNetworkInput::Builder().network(network).name("v")
        .valuesDataType(DataType::FP16).trailingDimensions({32}).partition(k).build();
    return Api::Attention::Builder().network(network)
        .queryInput(q).keyInput(k).valueInput(v).numHeads(4).numKeyValueHeads(2)
        .headDim(8).valueDim(8).outputFeatures(32).build();
}

std::shared_ptr<Api::Attention> rehydrate(Api::Network& network, const json& architecture) {
    const uint32_t before = network.getNumTrainableLayers();
    std::shared_ptr<thor_file::TarReader> reader;
    Api::Attention::deserialize(reader, architecture, &network);
    EXPECT_EQ(network.getNumTrainableLayers(), before + 1);
    return std::dynamic_pointer_cast<Api::Attention>(network.getTrainableLayer(before));
}
}  // namespace

TEST(AttentionLogicalRagged, LogicalMIndependentPartitionsCloneAndStrictRoundTrip) {
    Api::Network network("attention_logical_neutral_metadata");
    auto q = neutralQuery(network, "q", 5);
    auto k = neutralKey(network, "k", 7);
    auto attention = makeAttention(network, q, k);
    ASSERT_TRUE(attention.getRaggedFeatureOutput().has_value());
    EXPECT_TRUE(attention.getRaggedFeatureOutput()->sharesPartitionWith(q));
    EXPECT_FALSE(attention.getRaggedFeatureOutput()->sharesPartitionWith(k));
    EXPECT_EQ(attention.getRaggedFeatureOutput()->getValuesDimensions(), (std::vector<uint64_t>{5, 32}));
    EXPECT_TRUE(attention.getRaggedKeyInput()->sharesPartitionWith(*attention.getRaggedValueInput()));
    auto copied = std::dynamic_pointer_cast<Api::Attention>(attention.clone());
    ASSERT_NE(copied, nullptr);
    ASSERT_TRUE(copied->getRaggedFeatureOutput().has_value());
    EXPECT_TRUE(copied->getRaggedFeatureOutput()->sharesPartitionWith(*copied->getRaggedQueryInput()));

    const json schema = attention.architectureJson();
    ASSERT_EQ(schema.at("version"), "1.0.0");
    // Each tensor once; each side's row partition once, named by index (the sides' M are their values' leading extents).
    for (const char* field : {"ragged_query_input", "ragged_key_input", "ragged_value_input", "ragged_feature_output"})
        EXPECT_FALSE(schema.contains(field)) << field;
    EXPECT_EQ(schema.at("row_partitions"),
              json::array({q.getRowPartitionToken().architectureJson(), k.getRowPartitionToken().architectureJson()}));
    EXPECT_EQ(schema.at("query_row_partition"), 0);
    EXPECT_EQ(schema.at("key_value_row_partition"), 1);
    EXPECT_EQ(schema.at("query_input").at("dimensions").at(0), 5);
    EXPECT_EQ(schema.at("key_input").at("dimensions").at(0), 7);
    EXPECT_FALSE(schema.contains("batch_size"));
    json previouslyWritten = schema;
    previouslyWritten["row_partitions"][1]["geometry_mode"] = "placement_neutral";
    {
        std::shared_ptr<thor_file::TarReader> reader;
        EXPECT_THROW(Api::Attention::deserialize(reader, previouslyWritten, &network), std::exception);
    }

    EXPECT_FALSE(schema.contains("max_total_values"));

    auto restored = rehydrate(network, schema);
    ASSERT_NE(restored, nullptr);
    ASSERT_TRUE(restored->getRaggedFeatureOutput().has_value());
    EXPECT_TRUE(restored->getRaggedFeatureOutput()->sharesPartitionWith(*restored->getRaggedQueryInput()));
    EXPECT_TRUE(restored->getRaggedKeyInput()->sharesPartitionWith(*restored->getRaggedValueInput()));
    EXPECT_FALSE(restored->getRaggedQueryInput()->sharesPartitionWith(*restored->getRaggedKeyInput()));
    EXPECT_EQ(restored->getRaggedFeatureOutput()->getValuesDimensions(), (std::vector<uint64_t>{5, 32}));
    EXPECT_EQ(restored->getRaggedKeyInput()->getMaxValuesPerRow(), 7);
    EXPECT_EQ(restored->getRaggedKeyInput()->getOffsetsDataType(), DataType::UINT64);
    EXPECT_EQ(restored->architectureJson().at("version"), "1.0.0");
}

// Self-attention: both sides on one row partition, written once; both sides name it.
TEST(AttentionLogicalRagged, SelfAttentionWritesItsOnePartitionOnce) {
    Api::Network network("attention_logical_self_attention_record");
    auto tokens = neutralQuery(network, "tokens", 5);
    auto attention = Api::Attention::Builder().network(network)
        .queryInput(tokens).keyInput(tokens).valueInput(tokens).numHeads(4).numKeyValueHeads(2)
        .headDim(8).valueDim(8).outputFeatures(32).build();
    const json schema = attention.architectureJson();
    EXPECT_EQ(schema.at("row_partitions"), json::array({tokens.getRowPartitionToken().architectureJson()}));
    EXPECT_EQ(schema.at("query_row_partition"), 0);
    EXPECT_EQ(schema.at("key_value_row_partition"), 0);
    auto restored = rehydrate(network, schema);
    ASSERT_NE(restored, nullptr);
    EXPECT_TRUE(restored->getRaggedQueryInput()->sharesPartitionWith(*restored->getRaggedKeyInput()));
    EXPECT_TRUE(restored->getRaggedFeatureOutput()->sharesPartitionWith(tokens));
    json listedTwice = schema;
    listedTwice["row_partitions"].push_back(schema.at("row_partitions").at(0));
    listedTwice["key_value_row_partition"] = 1;
    std::shared_ptr<thor_file::TarReader> reader;
    EXPECT_THROW(Api::Attention::deserialize(reader, listedTwice, &network), std::exception);
}

TEST(AttentionLogicalRagged, RejectsCorruptOriginalIdsDtypesShapesPartitionsAndRuntimeGeometry) {
    Api::Network network("attention_logical_bad_metadata");
    auto q = neutralQuery(network, "q");
    auto k = neutralKey(network, "k");
    auto attention = makeAttention(network, q, k);
    const json good = attention.architectureJson();
    auto rejects = [&](const json& candidate) {
        std::shared_ptr<thor_file::TarReader> reader;
        EXPECT_THROW(Api::Attention::deserialize(reader, candidate, &network), std::exception);
    };
    json invalid = good;
    invalid["query_input"]["data_type"] = DataType::BF16;
    rejects(invalid);
    invalid = good;
    invalid["key_input"]["dimensions"] = std::vector<uint64_t>{6, 32};
    rejects(invalid);
    invalid = good;
    invalid["key_value_row_partition"] = 0;  // the key/value partition then goes unused
    rejects(invalid);
    invalid = good;
    invalid["query_row_partition"] = 1;  // not first-use order
    rejects(invalid);
    invalid = good;
    invalid.erase("key_value_row_partition");
    rejects(invalid);
    invalid = good;
    invalid["feature_output"]["id"] = good.at("query_input").at("id");
    rejects(invalid);
    invalid = good;
    invalid["row_partitions"][0]["batch_size"] = 2;
    rejects(invalid);
    invalid = good;
    invalid["row_partitions"][0]["id"] = good.at("query_input").at("id");
    rejects(invalid);
    invalid = good;
    invalid["batch_size"] = 7;
    rejects(invalid);
    invalid = good;
    invalid["version"] = "2.1.0";
    rejects(invalid);
    invalid = good;
    invalid["key_value_ragged"] = false;
    rejects(invalid);
}

TEST(AttentionLogicalRagged, MixedDirectionBuildersUseSemanticRaggedGeometry) {
    {
        Api::Network network("attention_logical_q_neutral_kv_dense");
        auto q = neutralQuery(network, "q", 3);
        auto k = Api::NetworkInput::Builder().network(network).name("k")
            .dataType(DataType::FP16).dimensions({6, 32}).build();
        auto v = Api::NetworkInput::Builder().network(network).name("v")
            .dataType(DataType::FP16).dimensions({6, 32}).build();
        auto layer = Api::Attention::Builder().network(network)
            .queryInput(q).keyInput(k.getFeatureOutput().value())
            .valueInput(v.getFeatureOutput().value()).numHeads(4).headDim(8).build();
        EXPECT_EQ(layer.architectureJson().at("version"), "1.0.0");
        EXPECT_TRUE(layer.getRaggedFeatureOutput()->sharesPartitionWith(q));
        EXPECT_NE(rehydrate(network, layer.architectureJson()), nullptr);
    }
    {
        Api::Network network("attention_logical_q_dense_kv_neutral");
        auto q = Api::NetworkInput::Builder().network(network).name("q")
            .dataType(DataType::FP16).dimensions({4, 32}).build();
        auto k = neutralKey(network, "k", 6);
        auto v = Api::RaggedNetworkInput::Builder().network(network).name("v")
            .valuesDataType(DataType::FP16).trailingDimensions({32}).partition(k).build();
        auto layer = Api::Attention::Builder().network(network)
            .queryInput(q.getFeatureOutput().value()).keyInput(k)
            .valueInput(v).numHeads(4).headDim(8).build();
        EXPECT_EQ(layer.architectureJson().at("version"), "1.0.0");
        EXPECT_FALSE(layer.getRaggedFeatureOutput().has_value());
        EXPECT_NE(rehydrate(network, layer.architectureJson()), nullptr);
    }
}

TEST(AttentionLogicalRagged, RejectsMismatchedLogicalKvPartitionAtBuildTime) {
    Api::Network network("attention_logical_wrong_partition");
    auto q = neutralQuery(network, "q");
    auto k = neutralKey(network, "k");
    auto wrongV = neutralKey(network, "wrong_v");
    EXPECT_THROW((Api::Attention::Builder().network(network)
        .queryInput(q).keyInput(k).valueInput(wrongV).numHeads(4).headDim(8).build()), std::invalid_argument);
}

TEST(AttentionLogicalRagged, ArchitectureOnlyDiskSaveReloadPreservesTopology) {
    const auto archive = std::filesystem::temp_directory_path() /
        ("attention_logical_neutral_disk_" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::remove_all(archive);
    {
        Api::Network network("attention_logical_neutral_saved");
        auto q = neutralQuery(network, "q", 5);
        auto k = neutralKey(network, "k", 7);
        auto attention = makeAttention(network, q, k);
        (void)Api::RaggedNetworkOutput::Builder().network(network).name("out")
            .inputTensor(*attention.getRaggedFeatureOutput()).build();
        ASSERT_NO_THROW(network.save(archive.string(), true));
    }
    {
        Api::Network restored("attention_logical_neutral_saved");
        ASSERT_NO_THROW(restored.load(archive.string()));
        std::shared_ptr<Api::Attention> layer;
        for (uint32_t index = 0; index < restored.getNumTrainableLayers(); ++index) {
            if (auto candidate = std::dynamic_pointer_cast<Api::Attention>(restored.getTrainableLayer(index))) {
                layer = std::move(candidate);
                break;
            }
        }
        ASSERT_NE(layer, nullptr);
        EXPECT_EQ(layer->architectureJson().at("version"), "1.0.0");
        EXPECT_EQ(layer->getRaggedQueryInput()->getMaxValuesPerRow(), 5);
        EXPECT_EQ(layer->getRaggedKeyInput()->getMaxValuesPerRow(), 7);
        EXPECT_TRUE(layer->getRaggedFeatureOutput()->sharesPartitionWith(*layer->getRaggedQueryInput()));
        EXPECT_TRUE(layer->getRaggedKeyInput()->sharesPartitionWith(*layer->getRaggedValueInput()));
        EXPECT_FALSE(layer->getRaggedQueryInput()->sharesPartitionWith(*layer->getRaggedKeyInput()));
        EXPECT_EQ(layer->listParameters().size(), 4u);
    }
    std::filesystem::remove_all(archive);
}

TEST(AttentionLogicalRagged, ResidualMustReuseQueryPartition) {
    Api::Network network("attention_logical_neutral_residual");
    auto q = neutralQuery(network, "q", 5);
    auto k = neutralKey(network, "k", 7);
    auto v = Api::RaggedNetworkInput::Builder().network(network).name("v")
        .valuesDataType(DataType::FP16).trailingDimensions({32}).partition(k).build();
    auto residual = Api::RaggedNetworkInput::Builder().network(network).name("residual")
        .valuesDataType(DataType::FP16).trailingDimensions({32}).partition(q).build();
    auto wrongResidual = neutralQuery(network, "wrong_residual", 5);
    EXPECT_THROW((Api::Attention::Builder().network(network)
        .queryInput(q).keyInput(k).valueInput(v).residualInput(wrongResidual)
        .numHeads(4).headDim(8).build()), std::invalid_argument);
    auto layer = Api::Attention::Builder().network(network)
        .queryInput(q).keyInput(k).valueInput(v).residualInput(residual)
        .numHeads(4).headDim(8).build();
    const json schema = layer.architectureJson();
    EXPECT_EQ(schema.at("version"), "1.0.0");
    // The residual is named once, as its values, on the query's row partition.
    EXPECT_FALSE(schema.contains("ragged_residual_input"));
    EXPECT_EQ(schema.at("residual_input"), residual.getValues().architectureJson());
    EXPECT_EQ(schema.at("row_partitions").at(schema.at("query_row_partition").get<uint64_t>()),
              q.getRowPartitionToken().architectureJson());
    EXPECT_TRUE(layer.getRaggedResidualInput()->sharesPartitionWith(q));
    auto restored = rehydrate(network, schema);
    ASSERT_NE(restored, nullptr);
    EXPECT_TRUE(restored->getRaggedResidualInput()->sharesPartitionWith(*restored->getRaggedQueryInput()));
}

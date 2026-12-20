#include "DeepLearning/Api/Layers/Learning/ScaledDotProductAttention.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkInput.h"

#include "gtest/gtest.h"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>

namespace {
namespace Api = Thor;
using DataType = ThorImplementation::DataType;
using json = nlohmann::json;

Api::RaggedTensor input(Api::Network& net, const char* name, uint64_t m, uint64_t heads,
                        DataType offsets = DataType::UINT64) {
    return Api::RaggedNetworkInput::Builder().network(net).name(name)
        .valuesDataType(DataType::FP16).offsetsDataType(offsets)
        .maxValuesPerRow(m).trailingDimensions({heads, 32}).build();
}

std::shared_ptr<Api::ScaledDotProductAttention> restore(Api::Network& network, const json& arch) {
    const uint32_t before = network.getNumTrainableLayers();
    std::shared_ptr<thor_file::TarReader> reader;
    Api::ScaledDotProductAttention::deserialize(reader, arch, &network);
    return std::dynamic_pointer_cast<Api::ScaledDotProductAttention>(network.getTrainableLayer(before));
}

struct CrossFixture {
    Api::Network network{"sdpa_neutral_serialization"};
    Api::RaggedTensor q = input(network, "q", 3, 4, DataType::UINT32);
    Api::RaggedTensor kv = input(network, "kv", 7, 2, DataType::UINT64);
    Api::ScaledDotProductAttention sdpa = Api::ScaledDotProductAttention::Builder()
        .network(network).queryInput(q).keyInput(kv).valueInput(kv).build();
    json arch = sdpa.architectureJson();
};

void expectBad(CrossFixture& f, const json& bad) {
    EXPECT_ANY_THROW((void)restore(f.network, bad));
}
} // namespace

TEST(SdpaLogicalRaggedSerialization, VersionedSemanticQKvReferencesRoundTripWithoutRuntimeGeometry) {
    CrossFixture f;
    ASSERT_EQ(f.arch.at("version"), "1.0.0");
    EXPECT_FALSE(f.arch.contains("batch_size"));
    EXPECT_FALSE(f.arch.contains("max_total_values"));
    // Each tensor once; the query's and the key/value's row partitions once each, named by index. M is each side's
    // values' leading extent.
    for (const char* key : {"query_ragged_input", "key_ragged_input", "value_ragged_input"})
        EXPECT_FALSE(f.arch.contains(key)) << key;
    EXPECT_EQ(f.arch.at("row_partitions"),
              json::array({f.q.getRowPartitionToken().architectureJson(), f.kv.getRowPartitionToken().architectureJson()}));
    EXPECT_EQ(f.arch.at("query_row_partition"), 0);
    EXPECT_EQ(f.arch.at("key_value_row_partition"), 1);
    EXPECT_EQ(f.arch.at("query_input").at("dimensions").at(0), 3);
    EXPECT_EQ(f.arch.at("key_input").at("dimensions").at(0), 7);

    auto restored = restore(f.network, f.arch);
    ASSERT_NE(restored, nullptr);
    ASSERT_TRUE(restored->getQueryRaggedInput().has_value());
    ASSERT_TRUE(restored->getKeyRaggedInput().has_value());
    EXPECT_TRUE(restored->getQueryRaggedInput()->sharesPartitionWith(f.q));
    EXPECT_TRUE(restored->getKeyRaggedInput()->sharesPartitionWith(f.kv));
    EXPECT_FALSE(restored->getQueryRaggedInput()->sharesPartitionWith(f.kv));
    EXPECT_EQ(restored->getOutput("output").getDimensions(), (std::vector<uint64_t>{3, 4, 32}));
    EXPECT_EQ(restored->architectureJson().at("version"), "1.0.0");
}

TEST(SdpaLogicalRaggedSerialization, SelfAttentionAndMixedDenseGeometryRoundTrip) {
    Api::Network network("sdpa_serialization_modes");
    auto q = input(network, "q", 5, 4);
    auto kv = input(network, "kv", 7, 2);
    auto denseQ = Api::NetworkInput::Builder().network(network).name("dense_q")
        .dataType(DataType::FP16).dimensions({4, 4, 32}).build();
    auto denseKV = Api::NetworkInput::Builder().network(network).name("dense_kv")
        .dataType(DataType::FP16).dimensions({7, 2, 32}).build();
    for (const auto& layer : {
             Api::ScaledDotProductAttention::Builder().network(network).selfInput(q).build(),
             Api::ScaledDotProductAttention::Builder().network(network).queryInput(q)
                 .keyInput(denseKV.getFeatureOutput().value()).valueInput(denseKV.getFeatureOutput().value()).build(),
             Api::ScaledDotProductAttention::Builder().network(network).queryInput(denseQ.getFeatureOutput().value())
                 .keyInput(kv).valueInput(kv).build()}) {
        const json arch = layer.architectureJson();
        ASSERT_EQ(arch.at("version"), "1.0.0");
        // Self-attention's one partition is written once; a mixed layer writes its one ragged side's.
        EXPECT_EQ(arch.at("row_partitions").size(), 1u);
        if (layer.getQueryIsRagged() && layer.getKeyValueIsRagged()) {
            EXPECT_EQ(arch.at("query_row_partition"), 0);
            EXPECT_EQ(arch.at("key_value_row_partition"), 0);
        }
        auto loaded = restore(network, arch);
        ASSERT_NE(loaded, nullptr);
        EXPECT_EQ(loaded->getOutput("output").getDimensions(), layer.getOutput("output").getDimensions());
        EXPECT_EQ(loaded->getQueryIsRagged(), layer.getQueryIsRagged());
        EXPECT_EQ(loaded->getKeyValueIsRagged(), layer.getKeyValueIsRagged());
        EXPECT_EQ(loaded->getRaggedFeatureOutput().has_value(), layer.getRaggedFeatureOutput().has_value());
    }
}

TEST(SdpaLogicalRaggedSerialization, RejectsTamperedTensorIdentityDtypeAndDimensions) {
    CrossFixture f;
    auto bad = f.arch;
    bad["query_input"]["id"] = f.kv.getValues().getId();
    expectBad(f, bad);
    bad = f.arch;
    bad["query_input"]["dimensions"] = std::vector<uint64_t>{99, 4, 32};
    expectBad(f, bad);
    bad = f.arch;
    bad["query_input"]["data_type"] = DataType::BF16;
    expectBad(f, bad);
    bad = f.arch;
    bad["row_partitions"][0]["id"] = f.kv.getRowPartitionToken().getId();
    expectBad(f, bad);
    bad = f.arch;
    bad["output"]["dimensions"] = std::vector<uint64_t>{7, 4, 32};
    expectBad(f, bad);
    bad = f.arch;
    bad["output"]["data_type"] = DataType::BF16;
    expectBad(f, bad);
}

TEST(SdpaLogicalRaggedSerialization, RejectsMismatchedSemanticAndCanonicalKvMetadata) {
    CrossFixture f;
    auto bad = f.arch;
    bad["output"]["dimensions"] = std::vector<uint64_t>{4, 4, 32};  // not the query's M
    expectBad(f, bad);
    bad = f.arch;
    bad["key_value_row_partition"] = 0;  // the key/value partition then goes unused
    expectBad(f, bad);
    bad = f.arch;
    bad["row_partitions"][1]["dimensions"] = std::vector<uint64_t>{8};
    expectBad(f, bad);
    bad = f.arch;
    bad.erase("query_row_partition");
    expectBad(f, bad);
}

TEST(SdpaLogicalRaggedSerialization, RejectsCanonicalRuntimeCapacityAndMalformedMetadata) {
    CrossFixture f;
    auto bad = f.arch;
    bad["batch_size"] = 7;
    expectBad(f, bad);
    bad = f.arch;
    bad["row_partitions"][0]["max_total_values"] = 21;
    expectBad(f, bad);
    bad = f.arch;
    bad["row_partitions"][1]["batch_size"] = 2;
    expectBad(f, bad);
    bad = f.arch;
    bad["query_row_partition"] = -1;
    expectBad(f, bad);
    bad = f.arch;
    bad["version"] = "2.2.0";
    expectBad(f, bad);
    bad = f.arch;
    bad["query_ragged"] = false;
    expectBad(f, bad);
}

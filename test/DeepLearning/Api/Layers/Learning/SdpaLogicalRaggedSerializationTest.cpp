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
    const auto& qr = f.arch.at("query_ragged_input");
    const auto& kr = f.arch.at("key_ragged_input");
    const auto& vr = f.arch.at("value_ragged_input");
    for (const json* ref : {&qr, &kr, &vr}) {
        ASSERT_FALSE(ref->contains("geometry_mode"));
        EXPECT_FALSE(ref->contains("batch_size"));
        EXPECT_FALSE(ref->contains("max_total_values"));
        EXPECT_EQ(ref->at("offsets").at("dimensions"), json::array({1}));
    }
    EXPECT_EQ(qr.at("max_values_per_row"), 3);
    EXPECT_EQ(kr.at("max_values_per_row"), 7);
    EXPECT_EQ(kr.at("offsets").at("id"), vr.at("offsets").at("id"));
    EXPECT_NE(qr.at("offsets").at("id"), kr.at("offsets").at("id"));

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
    bad["query_ragged_input"]["values"]["data_type"] = DataType::BF16;
    expectBad(f, bad);
    bad = f.arch;
    bad["query_ragged_input"]["offsets"]["id"] = f.kv.getRowPartitionToken().getId();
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
    bad["query_ragged_input"]["max_values_per_row"] = 4;
    expectBad(f, bad);
    bad = f.arch;
    bad["value_ragged_input"]["offsets"]["id"] = f.q.getRowPartitionToken().getId();
    expectBad(f, bad);
    bad = f.arch;
    bad["key_ragged_input"]["offsets"]["dimensions"] = std::vector<uint64_t>{8};
    expectBad(f, bad);
    bad = f.arch;
    bad["query_ragged_input"].erase("offsets");
    expectBad(f, bad);
}

TEST(SdpaLogicalRaggedSerialization, RejectsCanonicalRuntimeCapacityAndMalformedMetadata) {
    CrossFixture f;
    auto bad = f.arch;
    bad["batch_size"] = 7;
    expectBad(f, bad);
    bad = f.arch;
    bad["query_ragged_input"]["max_total_values"] = 21;
    expectBad(f, bad);
    bad = f.arch;
    bad["key_ragged_input"]["batch_size"] = 2;
    expectBad(f, bad);
    bad = f.arch;
    bad["query_ragged_input"]["layer_ragged_reference_version"] = "9.9.9";
    expectBad(f, bad);
    bad = f.arch;
    bad["version"] = "2.2.0";
    expectBad(f, bad);
    bad = f.arch;
    bad["query_ragged"] = false;
    expectBad(f, bad);
}

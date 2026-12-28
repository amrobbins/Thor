#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/Upsample.h"
#include "DeepLearning/Api/Network/Network.h"
#include "Utilities/Expression/ExprShapeRules.h"
#include "Utilities/Expression/Expression.h"
#include "test/DeepLearning/Api/Helpers/FeatureLayerTest.h"
#include "test/Utilities/TensorOperations/DeepLearning/UpsamplingReference.h"

#include "gtest/gtest.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

// The Upsample layer: one class that takes its rank (1 to 3 spatial axes) from its input, an upsampling expression.
// Built, recorded and loaded at each rank, and trained against the definition. The kernels' own tests are
// UpsamplingKernelsTest.cpp; the expression's, UpsamplingExpressionTest.cpp.

using namespace std;
namespace Api = Thor;
namespace Impl = ThorImplementation;
using DataType = Impl::DataType;
using json = nlohmann::json;
namespace FeatureLayerTest = Thor::FeatureLayerTest;
using FeatureLayerTest::eighths;
using FeatureLayerTest::toleranceOf;

namespace {

using Mode = Api::Upsample::Mode;

// An upsampling of a [spatial..., C] input over `batch` examples, by factors or to a size.
struct Up {
    const char* name;
    Mode mode;
    bool alignCorners;
    uint64_t batch;
    vector<uint64_t> input;  // [spatial..., C]
    optional<vector<uint32_t>> scale, size;

    uint32_t rank() const { return static_cast<uint32_t>(input.size() - 1); }
    vector<uint64_t> output() const {
        vector<uint64_t> dims = input;
        for (uint32_t a = 0; a < rank(); ++a)
            dims[a] = scale.has_value() ? input[a] * scale->at(a) : size->at(a);
        return dims;
    }

    Api::Upsample build(Api::Network& network, Api::Tensor tensor) const {
        Api::Upsample::Builder builder;
        builder.network(network).featureInput(tensor).mode(mode).alignCorners(alignCorners);
        if (scale.has_value())
            builder.scale(*scale);
        else
            builder.outputSize(*size);
        return builder.build();
    }

    FeatureLayerTest::Case testCase() const {
        return {name, batch, input, output(), [up = *this](Api::Network& network, Api::Tensor tensor) {
                    const Api::Upsample layer = up.build(network, tensor);
                    return FeatureLayerTest::Built{layer.getId(), layer.getFeatureOutput().value()};
                }};
    }

    FeatureLayerTest::Expected expected(DataType dataType, uint64_t seed) const {
        const vector<uint64_t> out = output();
        Impl::UpsamplingShape shape;
        shape.kind = mode == Mode::LINEAR ? Impl::UpsamplingKind::Linear : Impl::UpsamplingKind::Nearest;
        shape.align_corners = alignCorners;
        shape.batch = batch;
        shape.channels = input.back();
        shape.rank = rank();
        uint64_t inputs = batch * input.back(), outputs = inputs;
        for (uint32_t a = 0; a < rank(); ++a) {
            inputs *= shape.input[a] = input[a];
            outputs *= shape.output[a] = out[a];
        }
        FeatureLayerTest::Expected expected{.x = eighths(inputs, seed), .dy = eighths(outputs, seed + 38), .y = {}, .dx = {}};
        const Impl::UpsamplingReference::Reference reference = Impl::UpsamplingReference::referenceOf(shape, expected.x, expected.dy);
        expected.y.assign(reference.y.begin(), reference.y.end());
        expected.dx.assign(reference.dx.begin(), reference.dx.end());
        // A repeated value is the input's: the same bits.
        expected.forwardTolerance = mode == Mode::NEAREST ? 0.0f : toleranceOf(dataType);
        expected.backwardTolerance = toleranceOf(dataType);
        return expected;
    }
};

vector<Up> upsamplings() {
    return {
        {"nearest x2, rank 1", Mode::NEAREST, false, 3, {19, 8}, {{2}}, {}},
        {"nearest x2, a U-Net's", Mode::NEAREST, false, 2, {8, 8, 32}, {{2, 2}}, {}},
        {"nearest x2, large enough for one joined sum", Mode::NEAREST, false, 2, {16, 16, 64}, {{2, 2}}, {}},
        {"nearest x3,1", Mode::NEAREST, false, 2, {5, 7, 6}, {{3, 1}}, {}},
        {"nearest x1,1", Mode::NEAREST, false, 2, {5, 7, 6}, {{1, 1}}, {}},
        {"nearest x2, rank 3", Mode::NEAREST, false, 2, {3, 4, 5, 8}, {{2, 2, 2}}, {}},
        {"nearest 13 to 25, a pyramid's", Mode::NEAREST, false, 2, {13, 13, 16}, {}, {{25, 25}}},
        {"nearest 8 to 16, a size of whole factors", Mode::NEAREST, false, 2, {8, 8, 16}, {}, {{16, 16}}},
        {"nearest 12x9 to 5x14", Mode::NEAREST, false, 2, {12, 9, 6}, {}, {{5, 14}}},
        {"linear x2, rank 1", Mode::LINEAR, false, 3, {19, 8}, {{2}}, {}},
        {"linear x2", Mode::LINEAR, false, 2, {8, 8, 32}, {{2, 2}}, {}},
        {"linear x2, corners", Mode::LINEAR, true, 2, {8, 8, 32}, {{2, 2}}, {}},
        {"linear x8, a segmentation head's", Mode::LINEAR, false, 2, {6, 5, 21}, {{8, 8}}, {}},
        {"linear 1x1 to 7x7", Mode::LINEAR, false, 2, {1, 1, 16}, {}, {{7, 7}}},
        {"linear 12x9 to 5x14, corners", Mode::LINEAR, true, 2, {12, 9, 6}, {}, {{5, 14}}},
        {"linear x2, rank 3", Mode::LINEAR, false, 2, {3, 4, 5, 8}, {{2, 2, 2}}, {}},
    };
}

}  // namespace

TEST(UtilityApiLayers, UpsampleTakesItsRankFromItsInput) {
    Api::Network network("testNetwork");
    Api::Upsample two = Api::Upsample::Builder().network(network).featureInput(Api::Tensor(DataType::BF16, {32, 24, 64})).scale({2, 3}).build();
    ASSERT_TRUE(two.isInitialized());
    EXPECT_EQ(two.getOutputDimensions(), (vector<uint64_t>{64, 72, 64}));
    EXPECT_EQ(two.getFeatureOutput().value().getDataType(), DataType::BF16);
    EXPECT_EQ(two.getSpatialRank(), 2u);
    EXPECT_EQ(two.getScale().value(), (vector<uint32_t>{2, 3}));
    EXPECT_EQ(two.getOutputSize(), (vector<uint32_t>{64, 72}));
    // Without a mode it repeats.
    EXPECT_EQ(two.getMode(), Mode::NEAREST);
    EXPECT_FALSE(two.getAlignCorners());

    const Api::Upsample one = Api::Upsample::Builder()
                                  .network(network)
                                  .featureInput(Api::Tensor(DataType::FP32, {19, 8}))
                                  .outputSize({30})
                                  .mode(Mode::LINEAR)
                                  .alignCorners()
                                  .build();
    EXPECT_EQ(one.getOutputDimensions(), (vector<uint64_t>{30, 8}));
    EXPECT_FALSE(one.getScale().has_value());
    EXPECT_EQ(one.getOutputSize(), (vector<uint32_t>{30}));
    EXPECT_EQ(one.getMode(), Mode::LINEAR);
    EXPECT_TRUE(one.getAlignCorners());

    const Api::Upsample three = Api::Upsample::Builder().network(network).featureInput(Api::Tensor(DataType::FP16, {4, 5, 6, 8})).scale({1, 2, 2}).build();
    EXPECT_EQ(three.getOutputDimensions(), (vector<uint64_t>{4, 10, 12, 8}));
    EXPECT_EQ(three.getSpatialRank(), 3u);

    const shared_ptr<Api::Layer> layer = three.clone();
    auto* cloned = dynamic_cast<Api::Upsample*>(layer.get());
    ASSERT_NE(cloned, nullptr);
    EXPECT_EQ(cloned->getOutputDimensions(), three.getOutputDimensions());
    EXPECT_EQ(cloned->getScale(), three.getScale());
}

TEST(UtilityApiLayers, UpsampleRefusesWhatIsNotAnUpsampling) {
    Api::Network network("testNetwork");
    const auto builder = [&]() { return Api::Upsample::Builder().network(network).featureInput(Api::Tensor(DataType::FP32, {8, 8, 4})); };
    // Factors or a size, one of the two, once, with an entry for each spatial axis of the input.
    EXPECT_ANY_THROW(builder().build());
    EXPECT_ANY_THROW(builder().scale({2, 2}).outputSize({16, 16}));
    EXPECT_ANY_THROW(builder().outputSize({16, 16}).scale({2, 2}));
    EXPECT_ANY_THROW(builder().scale({2, 2}).scale({2, 2}));
    EXPECT_ANY_THROW(builder().mode(Mode::LINEAR).mode(Mode::LINEAR));
    EXPECT_ANY_THROW(builder().scale({2}).build());
    EXPECT_ANY_THROW(builder().outputSize({16, 16, 16}).build());
    // No factor or length of 0, and none past 32 bits.
    EXPECT_ANY_THROW(builder().scale({0, 2}).build());
    EXPECT_ANY_THROW(builder().outputSize({16, 0}).build());
    EXPECT_ANY_THROW(builder().scale({UINT32_MAX, 1}).build());
    // Corners are a linear upsampling's.
    EXPECT_ANY_THROW(builder().scale({2, 2}).alignCorners().build());
    EXPECT_NO_THROW(builder().scale({2, 2}).alignCorners(false).build());
    EXPECT_NO_THROW(builder().scale({2, 2}).mode(Mode::LINEAR).alignCorners().build());
    // A batch of scalars or of four spatial axes, and counts.
    for (const vector<uint64_t>& dims : vector<vector<uint64_t>>{{8}, {4, 4, 4, 4, 4}}) {
        const Api::Tensor input(DataType::FP32, dims);
        EXPECT_ANY_THROW(Api::Upsample::Builder().network(network).featureInput(input).scale(vector<uint32_t>(dims.size() - 1, 1)).build());
    }
    EXPECT_ANY_THROW(Api::Upsample::Builder().network(network).featureInput(Api::Tensor(DataType::INT32, {8, 8, 4})).scale({2, 2}).build());
}

TEST(UtilityApiLayers, UpsampleIsTheUpsamplingExpressionOfItsFactorsOrItsSize) {
    for (const Up& up : upsamplings()) {
        SCOPED_TRACE(up.name);
        Api::Network network("testNetwork");
        const Api::Upsample layer = up.build(network, Api::Tensor(DataType::BF16, up.input));
        EXPECT_EQ(layer.getFeatureOutput().value().getDimensions(), up.output());
        const Impl::PhysicalOutputs outputs = Impl::Expression::outputs({{"feature_output", layer.outputExpression()}}).physicalOutputs();
        // The expression's dims of the placed input are the layer's, behind the batch.
        const vector<vector<uint64_t>> inferred = Impl::inferOutputDims(outputs, {{"feature_input", FeatureLayerTest::batched(up.batch, up.input)}});
        ASSERT_EQ(inferred.size(), 1u);
        EXPECT_EQ(inferred[0], FeatureLayerTest::batched(up.batch, up.output()));
        uint32_t ups = 0;
        for (const Impl::ExprNode& node : outputs.expr->nodes) {
            if (!Impl::isUpsampleOp(node.op))
                continue;
            ++ups;
            EXPECT_EQ(node.upsample_linear, up.mode == Mode::LINEAR);
            EXPECT_EQ(node.upsample_align_corners, up.alignCorners);
            EXPECT_EQ(node.upsample_scale, up.scale.has_value() ? vector<uint64_t>(up.scale->begin(), up.scale->end()) : vector<uint64_t>{});
            EXPECT_EQ(node.upsample_size, up.size.has_value() ? vector<uint64_t>(up.size->begin(), up.size->end()) : vector<uint64_t>{});
        }
        EXPECT_EQ(ups, 1u);
    }
}

TEST(UtilityApiLayers, UpsampleRecordsItsFactorsOrItsSize) {
    Api::Network network("testNetwork");
    Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions({5, 7, 6, 8}).dataType(DataType::BF16).build();
    const auto builder = [&]() { return Api::Upsample::Builder().network(network).featureInput(input.getFeatureOutput().value()); };
    const json byFactors = builder().scale({2, 3, 1}).build().architectureJson();
    EXPECT_EQ(byFactors.at("factory"), Api::Layer::Factory::Layer.value());
    EXPECT_EQ(byFactors.at("version"), "1.0.0");
    EXPECT_EQ(byFactors.at("layer_type"), "upsample");
    EXPECT_EQ(byFactors.at("mode"), "nearest");
    EXPECT_FALSE(byFactors.at("align_corners").get<bool>());
    EXPECT_EQ(byFactors.at("scale").get<vector<uint32_t>>(), (vector<uint32_t>{2, 3, 1}));
    EXPECT_FALSE(byFactors.contains("output_size"));
    EXPECT_EQ(byFactors.at("feature_input").at("dimensions").get<vector<uint64_t>>(), (vector<uint64_t>{5, 7, 6, 8}));
    EXPECT_EQ(byFactors.at("feature_output").at("dimensions").get<vector<uint64_t>>(), (vector<uint64_t>{10, 21, 6, 8}));
    EXPECT_EQ(byFactors.at("feature_output").at("data_type").get<string>(), "bf16");

    const json toSize = builder().outputSize({4, 9, 11}).mode(Mode::LINEAR).alignCorners().build().architectureJson();
    EXPECT_EQ(toSize.at("mode"), "linear");
    EXPECT_TRUE(toSize.at("align_corners").get<bool>());
    EXPECT_EQ(toSize.at("output_size").get<vector<uint32_t>>(), (vector<uint32_t>{4, 9, 11}));
    EXPECT_FALSE(toSize.contains("scale"));
}

TEST(UtilityApiLayers, UpsampleSerializeDeserialize) {
    // Saved, loaded and run: the loaded layer's record is the saved one's and its forward the definition's.
    for (const Up& up : upsamplings()) {
        const DataType dataType = up.rank() == 2 ? DataType::FP16 : DataType::FP32;
        FeatureLayerTest::expectLoads<Api::Upsample>(
            up.testCase(), dataType, up.expected(dataType, 6), [&](const Api::Upsample& loaded, const json& record) {
                const json j = loaded.architectureJson();
                for (const char* key : {"layer_type", "version", "mode", "align_corners", up.scale.has_value() ? "scale" : "output_size"})
                    EXPECT_EQ(j.at(key), record.at(key)) << key;
                EXPECT_EQ(loaded.getMode(), up.mode);
                EXPECT_EQ(loaded.getAlignCorners(), up.alignCorners);
                EXPECT_EQ(loaded.getScale(), up.scale);
            });
    }
}

TEST(UtilityApiLayers, UpsampleRefusesARecordWhoseOutputIsNotItsUpsamplings) {
    Api::Network network("testNetwork");
    Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions({8, 6, 16}).dataType(DataType::FP32).build();
    const json record = Api::Upsample::Builder().network(network).featureInput(input.getFeatureOutput().value()).scale({2, 2}).build().architectureJson();
    // The record as written loads beside its input.
    EXPECT_NO_THROW(Api::Upsample::deserialize(record, &network));
    const auto refused = [&](const char* key, const json& value) {
        json changed = record;
        changed[key] = value;
        EXPECT_ANY_THROW(Api::Upsample::deserialize(changed, &network)) << key;
    };
    refused("scale", vector<uint32_t>{3, 2});  // 24 rows, not the recorded 16
    refused("scale", vector<uint32_t>{2});
    refused("output_size", vector<uint32_t>{16, 12});  // beside the factors
    refused("align_corners", true);    // of a nearest one
    refused("layer_type", "pooling");
    refused("version", "0.9.0");
    json neither = record;
    neither.erase("scale");
    EXPECT_ANY_THROW(Api::Upsample::deserialize(neither, &network));
}

TEST(UtilityApiLayers, UpsampleTrainsAgainstTheDefinitionAtEveryRank) {
    for (const Up& up : upsamplings())
        for (const DataType dataType : {DataType::FP32, DataType::BF16, DataType::FP16})
            FeatureLayerTest::expectTrains(up.testCase(), dataType, up.expected(dataType, 3));
}

TEST(UtilityApiLayers, UpsampleInfersTheDefinitionAtEveryRank) {
    for (const Up& up : upsamplings()) {
        const DataType dataType = up.rank() == 2 ? DataType::BF16 : DataType::FP32;
        FeatureLayerTest::expectInfers(up.testCase(), dataType, up.expected(dataType, 7));
    }
}

TEST(UtilityApiLayers, UpsamplesFirstInstanceMemoryIsItsOutput) {
    Api::Network network("testNetwork");
    for (const Mode mode : {Mode::NEAREST, Mode::LINEAR}) {
        const shared_ptr<Api::Layer> layer =
            Api::Upsample::Builder().network(network).featureInput(Api::Tensor(DataType::FP16, {32, 32, 16})).scale({2, 2}).mode(mode).build().clone();
        EXPECT_EQ(layer->getFirstInstanceMemRequirementInBytes(4, Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::GPU, 0)), 4ull * 64 * 64 * 16 * 2);
    }
}

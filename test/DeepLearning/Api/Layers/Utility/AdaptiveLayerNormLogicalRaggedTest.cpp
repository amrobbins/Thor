#include "DeepLearning/Api/Layers/Utility/AdaptiveLayerNorm.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Layers/Loss/RaggedCustomLoss.h"
#include "test/DeepLearning/Api/Helpers/GradientRivet.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Data/Batch.h"
#include "DeepLearning/Implementation/Layers/RaggedCustomLayer.h"
#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/Stream.h"
#include "gtest/gtest.h"
#include <cuda_runtime.h>
#include <array>
#include <algorithm>
#include <map>
#include <variant>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <limits>
#include <memory>
#include <vector>

using namespace Thor;
using namespace std;
using json = nlohmann::json;
namespace Impl = ThorImplementation;
namespace {
constexpr uint32_t kMaxValuesPerRow = 4;
constexpr uint32_t kChannels = 3;

RaggedTensor makeTokens(Network& n) {
    return RaggedNetworkInput::Builder().network(n).name("tokens")
        .valuesDataType(DataType::FP32).offsetsDataType(DataType::UINT64)
        .trailingDimensions({kChannels}).maxValuesPerRow(kMaxValuesPerRow).build();
}

struct AdaptiveFixture {
    RaggedTensor tokens;
    AdaptiveLayerNorm layer;
};

AdaptiveFixture makeFixture(Network& n) {
    const auto tokens = makeTokens(n);
    const auto scale = NetworkInput::Builder().network(n).name("scale")
        .dimensions({kChannels}).dataType(DataType::FP32).build();
    const auto bias = NetworkInput::Builder().network(n).name("bias")
        .dimensions({kChannels}).dataType(DataType::FP32).build();
    const auto layer = AdaptiveLayerNorm::Builder().network(n).featureInput(tokens)
        .scaleInput(scale.getFeatureOutput().value())
        .biasInput(bias.getFeatureOutput().value()).build();
    (void)RaggedNetworkOutput::Builder().network(n).name("normalized")
        .inputTensor(layer.getRaggedFeatureOutput().value()).build();
    return {tokens, layer};
}

// Keep all three externally supplied differentiable inputs live through
// backward. Without these test-only rivets the network may legitimately prune
// gradients at its input boundary before this test can inspect them.
AdaptiveFixture makeTraining(Network& n) {
    const auto tokens = makeTokens(n);
    const auto scale = NetworkInput::Builder().network(n).name("scale")
        .dimensions({kChannels}).dataType(DataType::FP32).build();
    const auto bias = NetworkInput::Builder().network(n).name("bias")
        .dimensions({kChannels}).dataType(DataType::FP32).build();
    const auto valuesRivet = GradientRivet::Builder().network(n)
        .tensor(tokens.getValues()).build();
    const auto scaleRivet = GradientRivet::Builder().network(n)
        .tensor(scale.getFeatureOutput().value()).build();
    const auto biasRivet = GradientRivet::Builder().network(n)
        .tensor(bias.getFeatureOutput().value()).build();
    const auto layer = AdaptiveLayerNorm::Builder().network(n)
        .featureInput(tokens.withValues(valuesRivet.getFeatureOutput().value()))
        .scaleInput(scaleRivet.getFeatureOutput().value())
        .biasInput(biasRivet.getFeatureOutput().value()).build();
    return {tokens, layer};
}

class AdaptiveProbe : public AdaptiveLayerNorm {
 public:
    explicit AdaptiveProbe(const AdaptiveLayerNorm& original) : AdaptiveLayerNorm(original) {}
    using AdaptiveLayerNorm::stamp;
};

vector<uint64_t> rowEnds(uint32_t b) {
    vector<uint64_t> ends(b + 1, 0);
    for (uint32_t r = 0; r < b; ++r)
        ends[r+1] = ends[r] + (r % 4 == 0 ? 0u : r % 4 == 1 ? 2u : r % 4 == 2 ? 1u : 3u);
    return ends;
}

float inputValue(uint64_t t, uint32_t c) {
    return 0.21f * t + (c == 0 ? -0.5f : c == 1 ? 0.2f : 0.9f) + 0.021f * ((t + c) % 3);
}
float scaleValue(uint32_t r, uint32_t c) { return 0.8f + 0.13f * r + 0.05f * c; }
float biasValue(uint32_t r, uint32_t c) { return -0.12f + 0.08f * r - 0.04f * c; }

Batch makeBatch(const RaggedTensor& tokens, uint32_t b) {
    Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    const auto d = tokens.getDescriptorForPlacement(b);
    Impl::Tensor values(cpu, d.getValuesDescriptor());
    const auto ends = rowEnds(b);
    for (uint64_t t = 0; t < b*kMaxValuesPerRow; ++t)
        for (uint32_t c = 0; c < kChannels; ++c)
            values.getMemPtr<float>()[t*kChannels+c] =
                t < ends.back() ? inputValue(t,c) : numeric_limits<float>::quiet_NaN();
    Impl::Tensor offsets(cpu, d.getOffsetsDescriptor());
    for (uint32_t r = 0; r <= b; ++r) offsets.getMemPtr<uint64_t>()[r] = ends[r];
    Impl::RowPartitionRuntime partition(offsets, d.getRowPartition());
    partition.setHostOffsets(ends);
    Impl::Tensor scale(cpu, Impl::TensorDescriptor(DataType::FP32, {b,kChannels}));
    Impl::Tensor bias(cpu, Impl::TensorDescriptor(DataType::FP32, {b,kChannels}));
    for (uint32_t r = 0; r < b; ++r)
        for (uint32_t c = 0; c < kChannels; ++c) {
            scale.getMemPtr<float>()[r*kChannels+c] = scaleValue(r,c);
            bias.getMemPtr<float>()[r*kChannels+c] = biasValue(r,c);
        }
    Batch result;
    result.insert("tokens", Impl::RaggedTensor(values, partition));
    result.insert("scale", scale);
    result.insert("bias", bias);
    result.setValidExampleCount(b);
    return result;
}

shared_ptr<AdaptiveLayerNorm> findLayer(Network& n) {
    for (uint32_t i = 0; i < n.getNumLayers(); ++i) {
        auto value = dynamic_pointer_cast<AdaptiveLayerNorm>(n.getLayer(i));
        if (value) return value;
    }
    return {};
}
filesystem::path archivePath(const char* name) {
    return filesystem::temp_directory_path() /
        (string(name) + "_" + to_string(chrono::steady_clock::now().time_since_epoch().count()) + ".tar");
}

float targetValue(uint64_t t, uint32_t c) { return 0.16f * (t % 5) + 0.10f * c; }

Batch trainingBatch(const RaggedTensor& tokens, const RaggedTensor& labels, uint32_t b) {
    Batch result = makeBatch(tokens,b);
    Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    Impl::Tensor targets(cpu, labels.getDescriptorForPlacement(b).getValuesDescriptor());
    const auto ends = rowEnds(b);
    for (uint64_t t = 0; t < b*kMaxValuesPerRow; ++t)
        for (uint32_t c = 0; c < kChannels; ++c)
            targets.getMemPtr<float>()[t*kChannels+c] =
                t < ends.back() ? targetValue(t,c) : numeric_limits<float>::quiet_NaN();
    result.insert("labels", result.getRaggedTensor("tokens").withValues(targets));
    return result;
}

vector<float> downloadFloats(Impl::Tensor source, uint64_t size) {
    Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    Impl::Tensor host = source.clone(cpu);
    Stream stream = Stream::getNextDownloadStream(source.getPlacement().getDeviceNum());
    host.downloadSection(source,stream,0,0,size*sizeof(float));
    stream.synchronize();
    return vector<float>(host.getMemPtr<float>(),host.getMemPtr<float>()+size);
}

float tokenLoss(const array<float,kChannels>& x, const array<float,kChannels>& scale,
                  const array<float,kChannels>& bias, uint64_t t) {
    float mean = 0;
    for (float v : x) mean += v/kChannels;
    float var = 0;
    for (float v : x) var += (v-mean)*(v-mean)/kChannels;
    float total = 0;
    for (uint32_t c = 0; c < kChannels; ++c) {
        float delta = ((x[c]-mean)/sqrtf(var+1.0e-5f))*scale[c] + bias[c] - targetValue(t,c);
        total += delta*delta;
    }
    return total;
}

float normalizedValue(uint64_t t, uint32_t c) {
    array<float,kChannels> x;
    for (uint32_t k = 0; k < kChannels; ++k) x[k] = inputValue(t,k);
    float mean = 0;
    for (float v : x) mean += v / kChannels;
    float var = 0;
    for (float v : x) var += (v-mean)*(v-mean)/kChannels;
    return (x[c]-mean) / sqrtf(var + 1.0e-5f);
}

} // namespace

TEST(AdaptiveLayerNormLogicalRagged, SemanticSchemaMemoryAndDenseRecord) {
    Network n("adaptive_logical_schema");
    const auto fixture = makeFixture(n);
    const auto out = fixture.layer.getRaggedFeatureOutput().value();
    EXPECT_TRUE(out.sharesPartitionWith(fixture.tokens));
    EXPECT_NE(out.getValues().getOriginalId(), fixture.tokens.getValues().getOriginalId());
    EXPECT_EQ(fixture.layer.getFeatureInputs().size(), 4u);
    EXPECT_EQ(fixture.layer.getFeatureInputs()[1], fixture.tokens.getRowPartitionToken());
    EXPECT_EQ(fixture.layer.getRaggedPartitionRequirementForInput(fixture.tokens.getRowPartitionToken()),
              Impl::RaggedPartitionRequirement::DEVICE_OFFSETS);
    Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    for (uint32_t b : {2u,7u}) {
        EXPECT_EQ(fixture.layer.getOutputTensorBytes(b), b*kMaxValuesPerRow*kChannels*sizeof(float));
        EXPECT_EQ(fixture.layer.getFirstInstanceMemRequirementInBytes(b,cpu), fixture.layer.getOutputTensorBytes(b));
        EXPECT_EQ(fixture.layer.getNonFirstInstanceMemRequirementInBytes(b,cpu), fixture.layer.getOutputTensorBytes(b));
    }
    EXPECT_ANY_THROW((void)fixture.layer.getOutputTensorBytes(0));
    const json j = fixture.layer.architectureJson();
    ASSERT_EQ(j.at("version"), "1.0.0");
    for (const char* key : {"ragged_feature_input", "ragged_feature_output"}) {
        const json& record = j.at(key);
        EXPECT_FALSE(record.contains("geometry_mode"));
        EXPECT_FALSE(record.contains("batch_size"));
        EXPECT_FALSE(record.contains("max_total_values"));
        EXPECT_EQ(record.at("max_values_per_row"), kMaxValuesPerRow);
    }
    auto reject = [&](json jBad) { EXPECT_ANY_THROW(AdaptiveLayerNorm::deserialize(jBad, &n)); };
    json bad = j; bad["version"] = "1.1.0"; reject(bad);
    bad = j; bad["use_ragged"] = false; reject(bad);
    bad = j; bad["some_placement_field"] = 7; reject(bad);
    bad = j; bad["ragged_feature_input"]["batch_size"] = 2; reject(bad);
    bad = j; bad["ragged_feature_output"]["max_total_values"] = 28; reject(bad);
    bad = j; bad["ragged_feature_input"]["max_values_per_row"] = 5; reject(bad);
    bad = j; bad["ragged_feature_input"]["offsets"]["id"] = fixture.tokens.getValues().getOriginalId(); reject(bad);
    bad = j; bad["ragged_feature_input"]["values"]["dimensions"] = vector<uint64_t>{5,kChannels}; reject(bad);
    bad = j; bad["ragged_feature_output"]["values"]["data_type"] = DataType::BF16; reject(bad);
    bad = j; bad["ragged_feature_output"]["offsets"]["id"] = fixture.tokens.getValues().getOriginalId(); reject(bad);
    bad = j; bad["inputs"][1]["port"] = "bias_input"; reject(bad);
    bad = j; bad["inputs"][2]["dimensions"] = vector<uint64_t>{4}; reject(bad);
    bad = j; bad["normalized_shape"] = vector<uint64_t>{4}; reject(bad);
    bad = j; bad["outputs"][0]["id"] = fixture.tokens.getValues().getOriginalId(); reject(bad);

    Network dense("adaptive_logical_dense");
    const auto ordinary = AdaptiveLayerNorm::Builder().network(dense)
        .featureInput(Tensor(DataType::FP32, {8,32})).scaleInput(Tensor(DataType::FP32, {32}))
        .biasInput(Tensor(DataType::FP32, {32})).build();
    EXPECT_EQ(ordinary.architectureJson().at("version"), "1.0.0");
}

TEST(AdaptiveLayerNormLogicalRagged, ValuesOffsetsScaleAndBiasCanDriveIndependentStamp) {
    Network n("adaptive_logical_drivers");
    const auto fixture = makeFixture(n);
    AdaptiveProbe probe(fixture.layer);
    Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    for (uint32_t b : {2u,7u}) {
        const auto desc = fixture.tokens.getDescriptorForPlacement(b);
        const auto physicalInputs = fixture.layer.getFeatureInputs();
        const vector<vector<uint64_t>> shapes = {
            desc.getValuesDescriptor().getDimensions(), desc.getOffsetsDescriptor().getDimensions(),
            {b,kChannels}, {b,kChannels}};
        for (uint32_t port = 0; port < 4; ++port) {
            const DataType dtype = port == 1 ? fixture.tokens.getOffsetsDataType() : DataType::FP32;
            auto driver = make_shared<Impl::NetworkInput>(cpu, dtype, shapes[port]);
            auto physical = dynamic_pointer_cast<Impl::RaggedCustomLayer>(
                probe.stamp(cpu,driver,nullptr,physicalInputs[port],true));
            ASSERT_NE(physical,nullptr) << "B=" << b << " input port=" << port;
        }
        auto wrongScale = make_shared<Impl::NetworkInput>(cpu,DataType::FP32,vector<uint64_t>{b,4});
        EXPECT_ANY_THROW((void)probe.stamp(cpu,wrongScale,nullptr,physicalInputs[2],true));
        auto wrongOffsets = make_shared<Impl::NetworkInput>(cpu,DataType::UINT64,vector<uint64_t>{1});
        EXPECT_ANY_THROW((void)probe.stamp(cpu,wrongOffsets,nullptr,physicalInputs[1],true));
    }
}

TEST(AdaptiveLayerNormLogicalRagged, SavedB2AndB7InferenceRespectsNonuniformConditioningAndEmptyRows) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) GTEST_SKIP() << "CUDA device unavailable";
    const auto archive = archivePath("adaptive_logical_infer");
    {
        Network n("adaptive_logical_infer");
        (void)makeFixture(n);
        n.save(archive.string(), true);
    }
    for (uint32_t b : {2u,7u}) {
        SCOPED_TRACE(::testing::Message() << "B=" << b);
        Network n("adaptive_logical_infer");
        ASSERT_NO_THROW(n.load(archive.string()));
        const auto tokens = n.getExternalRaggedNetworkInputs().front().raggedTensor;
        const auto layer = findLayer(n);
        ASSERT_NE(layer,nullptr);
        EXPECT_TRUE(layer->getRaggedFeatureOutput()->sharesPartitionWith(tokens));
        const json before = n.architectureJson();
        shared_ptr<PlacedNetwork> placed;
        ASSERT_NO_THROW(placed = n.place(b,true));
        ASSERT_NE(placed,nullptr);
        auto& stamped = placed->getStampedNetwork(0);
        const auto requirement = stamped.getExternalRowPartitionRequirementsForTest(tokens.getRowPartitionId());
        ASSERT_TRUE(requirement.has_value());
        EXPECT_EQ(requirement.value(), Impl::RaggedPartitionRequirement::DEVICE_OFFSETS);
        EXPECT_NE(stamped.getManagedPartitionOffsetsInputForTest(tokens.getRowPartitionId()),nullptr);
        auto physical = dynamic_pointer_cast<Impl::RaggedCustomLayer>(
            stamped.getPhysicalLayerFromApiLayer(layer->getId()));
        ASSERT_NE(physical,nullptr);
        ASSERT_TRUE(physical->getFeatureOutput().has_value());
        EXPECT_EQ(physical->getFeatureOutput()->getDimensions(), (vector<uint64_t>{b*kMaxValuesPerRow,kChannels}));
        EXPECT_EQ(n.architectureJson(),before);
        const auto result = placed->inferLogical(makeBatch(tokens,b));
        ASSERT_TRUE(result.contains("normalized"));
        ASSERT_TRUE(holds_alternative<Impl::RaggedTensor>(result.at("normalized")));
        const auto output = get<Impl::RaggedTensor>(result.at("normalized"));
        const auto ends = output.getHostOffsetsIfAvailable();
        ASSERT_TRUE(ends.has_value());
        EXPECT_EQ(ends.value(),rowEnds(b));
        const float* y = output.getValues().getMemPtr<float>();
        for (uint32_t row = 0; row < b; ++row)
            for (uint64_t t = (*ends)[row]; t < (*ends)[row+1]; ++t)
                for (uint32_t c = 0; c < kChannels; ++c)
                    EXPECT_NEAR(y[t*kChannels+c],normalizedValue(t,c)*scaleValue(row,c)+biasValue(row,c),3e-3f)
                        << "row=" << row << " token=" << t << " channel=" << c;
    }
    filesystem::remove_all(archive);
}

// Independently reload one saved architecture at B=2 and B=7 and
// validate values plus per-example scale/bias derivatives on the active prefix.
TEST(AdaptiveLayerNormLogicalRagged, SavedBackwardToValuesScaleAndBias) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) GTEST_SKIP() << "CUDA device unavailable";
    Network n("adaptive_logical_training_future");
    const auto fixture = makeTraining(n);
    const auto labels = RaggedNetworkInput::Builder().network(n).name("labels")
        .valuesDataType(DataType::FP32)
        .trailingDimensions({kChannels}).partition(fixture.tokens).build();
    const auto pred = Impl::Expression::input("predictions", DataType::FP32,DataType::FP32);
    const auto gold = Impl::Expression::input("labels", DataType::FP32,DataType::FP32);
    const auto delta = pred-gold;
    const auto loss = Impl::DynamicExpression::fromExpressionDefinition(
        Impl::ExpressionDefinition::fromOutputs(Impl::Expression::outputs({{
            "loss",(delta*delta).withOutputDType(DataType::FP32)}})));
    const auto raw = RaggedCustomLoss::Builder().network(n)
        .predictions(fixture.layer.getRaggedFeatureOutput().value())
        .labels(labels).lossExpression(loss).build();
    (void)NetworkOutput::Builder().network(n).name("raw_loss")
        .inputTensor(raw.getRaggedRawLoss().getValues()).dataType(DataType::FP32).build();
    const auto archive = archivePath("adaptive_logical_training_future");
    n.save(archive.string(),true);
    for (uint32_t b : {2u,7u}) {
        SCOPED_TRACE(::testing::Message() << "B=" << b);
        Network reloaded("adaptive_logical_training_future");
        ASSERT_NO_THROW(reloaded.load(archive.string()));
        const json before = reloaded.architectureJson();
        auto placed = reloaded.place(b,false);
        ASSERT_NE(placed,nullptr);
        auto layer = findLayer(reloaded);
        ASSERT_NE(layer,nullptr);
        auto physical = dynamic_pointer_cast<Impl::RaggedCustomLayer>(
            placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(layer->getId()));
        ASSERT_NE(physical,nullptr);
        const auto external = reloaded.getExternalRaggedNetworkInputs();
        const auto tokensIt = find_if(external.begin(),external.end(),[](const auto& e){return e.name=="tokens";});
        const auto labelsIt = find_if(external.begin(),external.end(),[](const auto& e){return e.name=="labels";});
        ASSERT_NE(tokensIt,external.end());
        ASSERT_NE(labelsIt,external.end());
        map<string,Impl::Tensor> results;
        map<string,Event> ready;
        auto completed = placed->submitBatch(0,trainingBatch(tokensIt->raggedTensor,labelsIt->raggedTensor,b),
                                             results,ready,false);
        completed.synchronize();
        placed->synchronize();
        ASSERT_TRUE(results.contains("raw_loss"));
        EXPECT_EQ(reloaded.architectureJson(),before);
        const auto ends = rowEnds(b);
        ASSERT_GT(ends.back(),0u);
        ASSERT_LT(ends.back(),static_cast<uint64_t>(b)*kMaxValuesPerRow)
            << "Poisoned inactive storage must be present in this test";
        const auto activeLoss = downloadFloats(results.at("raw_loss"),ends.back()*kChannels);
        for (float v : activeLoss) EXPECT_TRUE(isfinite(v));
        // All four physical inputs must preserve their distinct gradient
        // obligations. Offsets are non-differentiable, values and the two dense
        // conditioning ports have nonzero gradients on active rows only.
        const auto errors = physical->getErrorOutputs();
        ASSERT_EQ(errors.size(),4u);
        ASSERT_TRUE(errors[0].has_value());
        EXPECT_FALSE(errors[1].has_value());
        ASSERT_TRUE(errors[2].has_value());
        ASSERT_TRUE(errors[3].has_value());
        const auto dx = downloadFloats(errors[0].value(),b*kMaxValuesPerRow*kChannels);
        const auto dscale = downloadFloats(errors[2].value(),b*kChannels);
        const auto dbias = downloadFloats(errors[3].value(),b*kChannels);
        const float factor = Impl::Loss::getLossScalingFactor();
        constexpr float h = 0.001f;
        for (uint32_t r = 0; r < b; ++r) {
            array<float,kChannels> scale, bias;
            for (uint32_t c = 0; c < kChannels; ++c) {
                scale[c] = scaleValue(r,c);
                bias[c] = biasValue(r,c);
            }
            for (uint64_t t = ends[r]; t < ends[r+1]; ++t) {
                array<float,kChannels> x;
                for (uint32_t c = 0; c < kChannels; ++c) x[c] = inputValue(t,c);
                for (uint32_t c = 0; c < kChannels; ++c) {
                    auto upper=x, lower=x;
                    upper[c]+=h; lower[c]-=h;
                    const float numerical = (tokenLoss(upper,scale,bias,t)-
                                             tokenLoss(lower,scale,bias,t))/(2*h);
                    EXPECT_NEAR(dx[t*kChannels+c]/factor,numerical,3e-2f)
                        << "B=" << b << " row=" << r << " token=" << t << " channel=" << c;
                }
            }
            for (uint32_t c = 0; c < kChannels; ++c) {
                auto scalePlus=scale,scaleMinus=scale,biasPlus=bias,biasMinus=bias;
                scalePlus[c]+=h; scaleMinus[c]-=h;
                biasPlus[c]+=h; biasMinus[c]-=h;
                float numericalScale = 0, numericalBias = 0;
                for (uint64_t t = ends[r]; t < ends[r+1]; ++t) {
                    array<float,kChannels> x;
                    for (uint32_t k = 0; k < kChannels; ++k) x[k] = inputValue(t,k);
                    numericalScale += (tokenLoss(x,scalePlus,bias,t)-
                                       tokenLoss(x,scaleMinus,bias,t))/(2*h);
                    numericalBias += (tokenLoss(x,scale,biasPlus,t)-
                                      tokenLoss(x,scale,biasMinus,t))/(2*h);
                }
                EXPECT_NEAR(dscale[r*kChannels+c]/factor,numericalScale,3e-2f);
                EXPECT_NEAR(dbias[r*kChannels+c]/factor,numericalBias,3e-2f);
            }
        }
    }
    filesystem::remove_all(archive);
}

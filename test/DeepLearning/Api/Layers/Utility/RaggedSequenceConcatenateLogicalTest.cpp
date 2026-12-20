#include "DeepLearning/Api/Layers/Utility/RaggedSequenceConcatenate.h"
#include "DeepLearning/Api/Layers/Utility/RaggedToPaddedDense.h"
#include "DeepLearning/Api/Layers/Utility/Slice.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Layers/Loss/CustomLoss.h"
#include "DeepLearning/Api/Data/Batch.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Layers/Utility/RaggedSequenceConcatenate.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Common/Event.h"
#include "test/DeepLearning/Api/Helpers/GradientRivet.h"
#include "gtest/gtest.h"
#include "cuda_runtime.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace Thor;
using namespace std;
using json = nlohmann::json;
namespace Impl = ThorImplementation;
namespace {
RaggedTensor makeInput(Network& n, const string& name, uint64_t m) {
    return RaggedNetworkInput::Builder().network(n).name(name)
        .valuesDataType(DataType::FP32).offsetsDataType(DataType::UINT32)
        .trailingDimensions({2}).maxValuesPerRow(m).build();
}
Impl::DynamicExpression trainingLoss() {
    auto p = Impl::Expression::input("predictions", DataType::FP32, DataType::FP32);
    auto y = Impl::Expression::input("labels", DataType::FP32, DataType::FP32);
    auto d = p - y;
    auto v = d * d;
    return Impl::DynamicExpression::fromExpressionDefinition(
        Impl::ExpressionDefinition::fromOutputs(Impl::Expression::outputs({{
            "loss", v.withOutputDType(DataType::FP32)}})));
}
float inputValue(uint32_t source, uint64_t token, uint32_t f) {
    return 0.23f * static_cast<float>(source + 1) + 0.071f * static_cast<float>(token) - 0.11f * static_cast<float>(f);
}
float upstreamDelta(uint32_t row, uint32_t column, uint32_t f) {
    return ((row + column + f) % 2 ? -1.f : 1.f) *
        (0.06f + 0.03f * static_cast<float>((row + 2 * column + f) % 7));
}
vector<float> downloadFloats(const Impl::Tensor& gpu, uint64_t n) {
    Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    Impl::Tensor host = gpu.clone(cpu);
    Impl::Tensor source = gpu;
    Stream stream = Stream::getNextDownloadStream(gpu.getPlacement().getDeviceNum());
    host.downloadSection(source, stream, 0, 0, n * sizeof(float));
    stream.synchronize();
    return vector<float>(host.getMemPtr<float>(), host.getMemPtr<float>() + n);
}
class ConcatenateStampProbe : public RaggedSequenceConcatenate {
public:
    explicit ConcatenateStampProbe(const RaggedSequenceConcatenate& layer) : RaggedSequenceConcatenate(layer) {}
    using RaggedSequenceConcatenate::stamp;
};
void expectRejected(Network& n, const json& record) {
    EXPECT_ANY_THROW(RaggedSequenceConcatenate::deserialize(record, &n));
}
}

TEST(RaggedSequenceConcatenateLogical, SemanticGeometry) {
    Network n("concat_sequence_geometry");
    auto a = makeInput(n, "a", 3);
    auto b = makeInput(n, "b", 2);
    auto c = makeInput(n, "c", 4);
    auto op = RaggedSequenceConcatenate::Builder().network(n)
        .featureInput(a).featureInput(b).featureInput(c).build();
    auto out = op.getRaggedFeatureOutput();
    EXPECT_EQ(out.getValuesDimensions(), (vector<uint64_t>{9,2}));
    EXPECT_EQ(out.getOffsetsDimensions(), (vector<uint64_t>{1}));
    EXPECT_NE(out.getRowPartitionToken(), a.getRowPartitionToken());
    EXPECT_NE(out.getRowPartitionToken(), b.getRowPartitionToken());
    EXPECT_NE(out.getRowPartitionToken(), c.getRowPartitionToken());
    EXPECT_EQ(op.getFeatureInputs().size(), 6U);
    auto record = op.architectureJson();
    EXPECT_EQ(record.at("version"), "1.0.0");
    // Each input's values once, each distinct input partition once (by index), the output's values and new partition once.
    for (const char* oldKey : {"ragged_inputs", "ragged_output"}) EXPECT_FALSE(record.contains(oldKey));
    EXPECT_EQ(record.at("inputs"), json::array({a.getValues().architectureJson(), b.getValues().architectureJson(),
                                                c.getValues().architectureJson()}));
    EXPECT_EQ(record.at("row_partitions").size(), 3U);
    EXPECT_EQ(record.at("input_row_partitions"), json::array({0, 1, 2}));
    EXPECT_EQ(record.at("feature_output"), out.getValues().architectureJson());
    EXPECT_EQ(record.at("output_row_partition"), out.getRowPartitionToken().architectureJson());
    EXPECT_NO_THROW(RaggedSequenceConcatenate::deserialize(record, &n));
    Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    for (uint32_t B : {2U,7U}) {
        EXPECT_EQ(op.getOutputTensorBytes(B), B * 9U * 2U * sizeof(float));
        EXPECT_GT(op.getFirstInstanceMemRequirementInBytes(B,cpu), op.getOutputTensorBytes(B));
        EXPECT_EQ(out.getDescriptorForPlacement(B).getOffsetsDescriptor().getDimensions(), (vector<uint64_t>{B+1U}));
    }
    EXPECT_ANY_THROW((void)op.getOutputTensorBytes(0));
    auto shared = RaggedSequenceConcatenate::Builder().network(n).featureInput(a)
        .featureInput(a.withValues(Tensor(DataType::FP32,{3,2}))).build();
    EXPECT_EQ(shared.getFeatureInputs().size(), 3U);
    EXPECT_EQ(shared.architectureJson().at("row_partitions").size(), 1U);
    EXPECT_EQ(shared.architectureJson().at("input_row_partitions"), json::array({0, 0}));
    EXPECT_NO_THROW(RaggedSequenceConcatenate::deserialize(shared.architectureJson(), &n));
    EXPECT_EQ(shared.getRaggedFeatureOutput().getMaxValuesPerRow(), 6U);
    EXPECT_THROW((void)RaggedSequenceConcatenate::Builder().network(n)
        .featureInput(a).featureInput(a).build(), invalid_argument);
    // Distinct values with the same logical partition still require matching trailing dimensions.
    EXPECT_THROW((void)RaggedSequenceConcatenate::Builder().network(n)
        .featureInput(a).featureInput(a.withValues(Tensor(DataType::FP32, {3, 3}))).build(),
        invalid_argument);
}

TEST(RaggedSequenceConcatenateLogical, StrictReferences) {
    Network n("concat_sequence_bad");
    auto a = makeInput(n, "a", 3);
    auto b = makeInput(n, "b", 2);
    auto op = RaggedSequenceConcatenate::Builder().network(n).featureInput(a).featureInput(b).build();
    json j = op.architectureJson(), bad;
    bad = j; bad["version"] = "2.0.0"; expectRejected(n,bad);
    bad = j; bad["version"] = "1.1.0"; expectRejected(n,bad);
    bad = j; bad["batch_size"] = 7; expectRejected(n,bad);
    bad = j; bad["inputs"][0]["max_total_values"] = 6; expectRejected(n,bad);
    bad = j; bad["inputs"][1]["id"] = a.getValues().getOriginalId(); expectRejected(n,bad);
    bad = j; bad["inputs"][0]["data_type"] = DataType::FP16; expectRejected(n,bad);
    bad = j; bad["row_partitions"][0]["dimensions"] = vector<uint64_t>{3}; expectRejected(n,bad);
    bad = j; bad["input_row_partitions"] = json::array({1U, 0U}); expectRejected(n,bad);
    bad = j; bad["input_row_partitions"] = json::array({0U, 0U}); expectRejected(n,bad);
    bad = j; bad["input_row_partitions"] = json::array({0U}); expectRejected(n,bad);
    bad = j; bad["feature_output"]["batch_size"] = 2; expectRejected(n,bad);
    bad = j; bad["feature_output"]["dimensions"] = vector<uint64_t>{6,2}; expectRejected(n,bad);
    bad = j; bad["output_row_partition"]["id"] = b.getRowPartitionToken().getOriginalId(); expectRejected(n,bad);
    bad = j; bad["feature_output"]["id"] = a.getValues().getOriginalId(); expectRejected(n,bad);
    bad = j; bad["output_row_partition"]["extra"] = 9; expectRejected(n,bad);
    bad = j; bad["inputs"] = json::array({j["inputs"][0]}); expectRejected(n,bad);
    bad = j; bad["ragged_output"] = j.at("feature_output"); expectRejected(n,bad);
}

TEST(RaggedSequenceConcatenateLogical, EachPortCanDriveStamp) {
    Network n("concat_sequence_stamps");
    auto a = makeInput(n, "a", 3);
    auto b = makeInput(n, "b", 2);
    auto op = RaggedSequenceConcatenate::Builder().network(n).featureInput(a).featureInput(b).build();
    ConcatenateStampProbe probe(op);
    Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    for (uint32_t B : {2U,7U}) {
        auto da = a.getDescriptorForPlacement(B), db = b.getDescriptorForPlacement(B);
        auto va = make_shared<Impl::NetworkInput>(cpu,DataType::FP32,da.getValuesDimensions());
        auto vb = make_shared<Impl::NetworkInput>(cpu,DataType::FP32,db.getValuesDimensions());
        auto oa = make_shared<Impl::NetworkInput>(cpu,DataType::UINT32,da.getOffsetsDescriptor().getDimensions());
        auto ob = make_shared<Impl::NetworkInput>(cpu,DataType::UINT32,db.getOffsetsDescriptor().getDimensions());
        EXPECT_NE(probe.stamp(cpu,va,nullptr,a.getValues(),true),nullptr);
        EXPECT_NE(probe.stamp(cpu,vb,nullptr,b.getValues(),true),nullptr);
        EXPECT_NE(probe.stamp(cpu,va,nullptr,a.getRowPartitionToken(),true),nullptr); // HOST_EXTENT values carrier
        EXPECT_NE(probe.stamp(cpu,vb,nullptr,b.getRowPartitionToken(),true),nullptr);
        EXPECT_NE(probe.stamp(cpu,oa,nullptr,a.getRowPartitionToken(),true),nullptr); // legacy real offsets carrier
        EXPECT_NE(probe.stamp(cpu,ob,nullptr,b.getRowPartitionToken(),true),nullptr);
        auto bad = make_shared<Impl::NetworkInput>(cpu,DataType::FP32,vector<uint64_t>{B*3U,3});
        EXPECT_ANY_THROW((void)probe.stamp(cpu,bad,nullptr,a.getValues(),true));
    }
}

TEST(RaggedSequenceConcatenateLogical, SavedThreeInputForwardBackwardAtTwoAndSeven) {
    int count=0;
    if (cudaGetDeviceCount(&count)!=cudaSuccess || count==0) GTEST_SKIP() << "CUDA device unavailable";
    const filesystem::path path = filesystem::temp_directory_path() /
        ("concat_sequence_"+to_string(chrono::steady_clock::now().time_since_epoch().count()));
    filesystem::remove_all(path);
    const vector<string> names{"a","b","c"};
    const vector<uint32_t> maxima{3,2,4};
    uint64_t qId=0;
    {
        Network n("concat_sequence_training");
        vector<RaggedTensor> sources;
        RaggedSequenceConcatenate::Builder builder;
        builder.network(n);
        for (uint32_t i=0;i<3;++i) {
            auto source=makeInput(n,names[i],maxima[i]);
            sources.push_back(source);
            auto rivet=GradientRivet::Builder().network(n).tensor(source.getValues()).build();
            builder.featureInput(source.withValues(rivet.getFeatureOutput().value()));
        }
        auto op=builder.build();
        auto out=op.getRaggedFeatureOutput();
        qId=out.getRowPartitionToken().getOriginalId();
        auto pad=RaggedToPaddedDense::Builder().network(n).featureInput(out).paddingValue(-8.0).build();
        auto labels=NetworkInput::Builder().network(n).name("targets")
            .dataType(DataType::FP32).dimensions({9,2}).build();
        auto loss=CustomLoss::Builder().network(n)
            .predictions(pad.getPaddedFeatureOutput()).labels(labels.getFeatureOutput().value())
            .lossExpression(trainingLoss()).reportsRawLoss().build();
        (void)NetworkOutput::Builder().network(n).name("joined")
            .inputTensor(pad.getPaddedFeatureOutput()).dataType(DataType::FP32).build();
        (void)NetworkOutput::Builder().network(n).name("raw_loss")
            .inputTensor(loss.getRawLoss()).dataType(DataType::FP32).build();
        n.save(path.string(),true);
    }
    for (uint32_t B : {2U,7U}) {
        SCOPED_TRACE(::testing::Message()<<"B="<<B);
        Network n("concat_sequence_training");
        ASSERT_NO_THROW(n.load(path.string()));
        shared_ptr<RaggedSequenceConcatenate> op;
        for (uint32_t i=0;i<n.getNumLayers();++i)
            if (auto c=dynamic_pointer_cast<RaggedSequenceConcatenate>(n.getLayer(i))) op=c;
        ASSERT_NE(op,nullptr);
        const auto out=op->getRaggedFeatureOutput();
        EXPECT_EQ(out.getRowPartitionToken().getOriginalId(),qId);
        EXPECT_EQ(out.getMaxValuesPerRow(),9U);
        const json before=n.architectureJson();
        auto placed=n.place(B,false);
        ASSERT_NE(placed,nullptr);
        auto& stamped=placed->getStampedNetwork(0);
        auto physical=dynamic_pointer_cast<Impl::RaggedSequenceConcatenate>(
            stamped.getPhysicalLayerFromApiLayer(op->getId()));
        ASSERT_NE(physical,nullptr);
        auto ports=physical->getFeatureInputs();
        ASSERT_EQ(ports.size(),6U);
        for (uint32_t i=0;i<3;++i) {
            ASSERT_TRUE(ports[i].has_value());
            EXPECT_EQ(ports[i]->getDimensions(),(vector<uint64_t>{B*maxima[i],2}));
        }
        ASSERT_TRUE(physical->getFeatureOutput().has_value());
        EXPECT_EQ(physical->getFeatureOutput()->getDimensions(),(vector<uint64_t>{B*9U,2}));
        EXPECT_EQ(n.architectureJson(),before);
        vector<vector<uint64_t>> offsets(3,vector<uint64_t>(B+1,0));
        vector<uint64_t> qOffsets(B+1,0);
        for (uint32_t row=0;row<B;++row) {
            for (uint32_t i=0;i<3;++i) {
                const uint32_t length=(row+i)%4==0?0U:(row+i)%4==1?maxima[i]:
                    (row+i)%4==2?1U:min<uint32_t>(2U,maxima[i]);
                offsets[i][row+1]=offsets[i][row]+length;
                qOffsets[row+1]+=length;
            }
            qOffsets[row+1]+=qOffsets[row];
        }
        Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
        Batch batch;
        for (uint32_t i=0;i<3;++i) {
            auto source=op->getRaggedFeatureInputs()[i];
            auto desc=source.getDescriptorForPlacement(B);
            Impl::Tensor off(cpu,desc.getOffsetsDescriptor());
            for (uint32_t row=0;row<=B;++row)
                off.getMemPtr<uint32_t>()[row]=static_cast<uint32_t>(offsets[i][row]);
            Impl::RowPartitionRuntime part(off,desc.getRowPartition());
            part.setHostOffsets(offsets[i]);
            Impl::Tensor vals(cpu,desc.getValuesDescriptor());
            for (uint64_t t=0;t<B*maxima[i];++t)
                for (uint32_t f=0;f<2;++f)
                    vals.getMemPtr<float>()[t*2+f]=t<offsets[i].back()?inputValue(i,t,f):
                        numeric_limits<float>::quiet_NaN();
            batch.insert(names[i],Impl::RaggedTensor(vals,part));
        }
        Impl::Tensor targets(cpu,Impl::TensorDescriptor(DataType::FP32,{B,9,2}));
        for (uint32_t row=0;row<B;++row) {
            uint32_t col=0;
            for (uint32_t i=0;i<3;++i) {
                const uint32_t len=static_cast<uint32_t>(offsets[i][row+1]-offsets[i][row]);
                for (uint32_t j=0;j<len;++j,++col)
                    for (uint32_t f=0;f<2;++f)
                        targets.getMemPtr<float>()[(row*9+col)*2+f]=
                            inputValue(i,offsets[i][row]+j,f)-upstreamDelta(row,col,f);
            }
            for (;col<9;++col)
                for (uint32_t f=0;f<2;++f)
                    targets.getMemPtr<float>()[(row*9+col)*2+f]=-8.f-upstreamDelta(row,col,f);
        }
        batch.insert("targets",targets);
        batch.setValidExampleCount(B);
        map<string,Impl::Tensor> results;
        map<string,Event> ready;
        auto done=placed->submitBatch(0,batch,results,ready,false);
        done.synchronize(); placed->synchronize();
        ASSERT_TRUE(results.contains("joined"));
        auto forward=downloadFloats(results.at("joined"),static_cast<uint64_t>(B)*9*2);
        const auto grads=physical->getErrorOutputs();
        ASSERT_EQ(grads.size(),6U);
        for (uint32_t i=0;i<3;++i) ASSERT_TRUE(grads[i].has_value()) << i;
        for (uint32_t i=3;i<6;++i) EXPECT_FALSE(grads[i].has_value());
        for (uint32_t row=0;row<B;++row) {
            uint32_t col=0;
            for (uint32_t i=0;i<3;++i) {
                const uint32_t len=static_cast<uint32_t>(offsets[i][row+1]-offsets[i][row]);
                for (uint32_t j=0;j<len;++j,++col)
                    for (uint32_t f=0;f<2;++f)
                        EXPECT_NEAR(forward[(row*9+col)*2+f],inputValue(i,offsets[i][row]+j,f),3e-4f);
            }
            for (;col<9;++col)
                for (uint32_t f=0;f<2;++f)
                    EXPECT_NEAR(forward[(row*9+col)*2+f],-8.f,3e-4f);
        }
        for (uint32_t i=0;i<3;++i) {
            auto grad=downloadFloats(grads[i].value(),offsets[i].back()*2);
            for (uint32_t row=0;row<B;++row) {
                uint32_t baseCol=0;
                for (uint32_t prior=0;prior<i;++prior)
                    baseCol+=static_cast<uint32_t>(offsets[prior][row+1]-offsets[prior][row]);
                for (uint64_t j=0;j<offsets[i][row+1]-offsets[i][row];++j)
                    for (uint32_t f=0;f<2;++f) {
                        const float expected=2.f*upstreamDelta(row,baseCol+j,f)*Impl::Loss::getLossScalingFactor();
                        EXPECT_NEAR(grad[(offsets[i][row]+j)*2+f],expected,7e-3f)
                            << "gradient source=" << i << " row=" << row << " token=" << j;
                    }
            }
        }
    }
    filesystem::remove_all(path);
}

TEST(RaggedSequenceConcatenateLogical, CloneRetainsNewPartition) {
    Network source("concat_sequence_clone_source");
    const auto a = makeInput(source, "a", 3);
    const auto b = makeInput(source, "b", 2);
    const auto concat = RaggedSequenceConcatenate::Builder().network(source)
        .featureInput(a).featureInput(b).build();
    (void)RaggedNetworkOutput::Builder().network(source).name("joined")
        .inputTensor(concat.getRaggedFeatureOutput()).build();
    Network destination("concat_sequence_clone_destination");
    const auto da = makeInput(destination, "a", 3);
    const auto db = makeInput(destination, "b", 2);
    ApiTensorRemap remap;
    remap.map(a.getValues(),da.getValues());
    remap.map(a.getRowPartitionToken(),da.getRowPartitionToken());
    remap.map(b.getValues(),db.getValues());
    remap.map(b.getRowPartitionToken(),db.getRowPartitionToken());
    ApiSubgraphCloneOptions options;
    options.inferenceOnly=true;
    auto cloned=destination.cloneSubgraphInto(source,{"__thor_ragged_output.joined.values"},remap,options);
    ASSERT_EQ(cloned.outputTensorsByName.size(),1U);
    EXPECT_EQ(cloned.outputTensorsByName.at("__thor_ragged_output.joined.values").getDimensions(),
        (vector<uint64_t>{5,2}));
    auto q=cloned.clonedTensorBySourceOriginalId.at(
        concat.getRaggedFeatureOutput().getRowPartitionToken().getOriginalId());
    EXPECT_NE(q,da.getRowPartitionToken());
    EXPECT_NE(q,db.getRowPartitionToken());
    EXPECT_EQ(q.getDimensions(),(vector<uint64_t>{1}));
}

TEST(RaggedSequenceConcatenateLogical, SavedSharedPartitionForwardAtTwoAndSeven) {
    int deviceCount=0;
    if (cudaGetDeviceCount(&deviceCount)!=cudaSuccess || deviceCount==0)
        GTEST_SKIP() << "CUDA device unavailable";
    const filesystem::path path=filesystem::temp_directory_path() /
        ("concat_sequence_shared_"+to_string(chrono::steady_clock::now().time_since_epoch().count()));
    filesystem::remove_all(path);
    uint64_t qId=0;
    {
        Network n("concat_sequence_shared");
        auto source=RaggedNetworkInput::Builder().network(n).name("source")
            .valuesDataType(DataType::FP32).offsetsDataType(DataType::UINT32)
            .trailingDimensions({4}).maxValuesPerRow(3).build();
        auto left=Slice::Builder().network(n).featureInput(source).axis(0).start(0).length(2).build();
        auto right=Slice::Builder().network(n).featureInput(source).axis(0).start(2).length(2).build();
        ASSERT_TRUE(left.getRaggedFeatureOutput().has_value());
        ASSERT_TRUE(right.getRaggedFeatureOutput().has_value());
        auto joined=RaggedSequenceConcatenate::Builder().network(n)
            .featureInput(left.getRaggedFeatureOutput().value())
            .featureInput(right.getRaggedFeatureOutput().value()).build();
        EXPECT_EQ(joined.getFeatureInputs().size(),3U);
        qId=joined.getRaggedFeatureOutput().getRowPartitionToken().getOriginalId();
        auto padded=RaggedToPaddedDense::Builder().network(n)
            .featureInput(joined.getRaggedFeatureOutput()).paddingValue(-6.f).build();
        (void)NetworkOutput::Builder().network(n).name("joined")
            .inputTensor(padded.getPaddedFeatureOutput()).dataType(DataType::FP32).build();
        n.save(path.string(),true);
    }
    for (uint32_t B : {2U,7U}) {
        SCOPED_TRACE(::testing::Message()<<"B="<<B);
        Network n("concat_sequence_shared");
        ASSERT_NO_THROW(n.load(path.string()));
        shared_ptr<RaggedSequenceConcatenate> joined;
        for (uint32_t i=0;i<n.getNumLayers();++i)
            if (auto op=dynamic_pointer_cast<RaggedSequenceConcatenate>(n.getLayer(i))) joined=op;
        ASSERT_NE(joined,nullptr);
        EXPECT_EQ(joined->getRaggedFeatureOutput().getRowPartitionToken().getOriginalId(),qId);
        const auto inputs=n.getExternalRaggedNetworkInputs();
        ASSERT_EQ(inputs.size(),1U);
        const auto source=inputs.front().raggedTensor;
        const auto jsonBefore=n.architectureJson();
        auto placed=n.place(B,true);
        ASSERT_NE(placed,nullptr);
        auto& stamped=placed->getStampedNetwork(0);
        auto physical=dynamic_pointer_cast<Impl::RaggedSequenceConcatenate>(
            stamped.getPhysicalLayerFromApiLayer(joined->getId()));
        ASSERT_NE(physical,nullptr);
        const auto ports=physical->getFeatureInputs();
        ASSERT_EQ(ports.size(),3U);
        EXPECT_EQ(ports[0]->getDimensions(),(vector<uint64_t>{B*3U,2}));
        EXPECT_EQ(ports[1]->getDimensions(),(vector<uint64_t>{B*3U,2}));
        ASSERT_TRUE(physical->getFeatureOutput().has_value());
        EXPECT_EQ(physical->getFeatureOutput()->getDimensions(),(vector<uint64_t>{B*6U,2}));
        EXPECT_EQ(n.architectureJson(),jsonBefore);
        vector<uint64_t> offsets(B+1,0);
        for (uint32_t row=0;row<B;++row)
            offsets[row+1]=offsets[row]+(row%3==0?0U:row%3==1?3U:1U);
        Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
        auto desc=source.getDescriptorForPlacement(B);
        Impl::Tensor off(cpu,desc.getOffsetsDescriptor());
        for (uint32_t row=0;row<=B;++row)
            off.getMemPtr<uint32_t>()[row]=static_cast<uint32_t>(offsets[row]);
        Impl::RowPartitionRuntime partition(off,desc.getRowPartition());
        partition.setHostOffsets(offsets);
        Impl::Tensor vals(cpu,desc.getValuesDescriptor());
        for (uint64_t token=0;token<B*3ULL;++token)
            for (uint32_t f=0;f<4;++f)
                vals.getMemPtr<float>()[token*4+f]=token<offsets.back()?
                    0.15f*static_cast<float>(token)+0.08f*static_cast<float>(f):
                    numeric_limits<float>::quiet_NaN();
        Batch batch;
        batch.insert("source",Impl::RaggedTensor(vals,partition));
        batch.setValidExampleCount(B);
        map<string,Impl::Tensor> outputs;
        map<string,Event> ready;
        auto done=placed->submitBatch(0,batch,outputs,ready,false);
        done.synchronize(); placed->synchronize();
        ASSERT_TRUE(outputs.contains("joined"));
        auto actual=downloadFloats(outputs.at("joined"),static_cast<uint64_t>(B)*6*2);
        for (uint32_t row=0;row<B;++row) {
            const uint64_t len=offsets[row+1]-offsets[row];
            for (uint32_t col=0;col<6;++col)
                for (uint32_t f=0;f<2;++f) {
                    const bool active=col<2*len;
                    const uint64_t sourceFeature=col<len?f:f+2;
                    const float expected=active?
                        0.15f*static_cast<float>(offsets[row]+(col%len))+
                            0.08f*static_cast<float>(sourceFeature):-6.f;
                    EXPECT_NEAR(actual[(row*6+col)*2+f],expected,3e-4f);
                }
        }
    }
    filesystem::remove_all(path);
}

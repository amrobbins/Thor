#include "DeepLearning/Api/Layers/Utility/RMSNorm.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Layers/Loss/RaggedCustomLoss.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Data/Batch.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "test/DeepLearning/Api/Helpers/GradientRivet.h"
#include "DeepLearning/Implementation/Layers/NeuralNetwork/RaggedRMSNorm.h"
#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Common/Stream.h"
#include "gtest/gtest.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <limits>
#include <map>
#include <vector>

using namespace Thor;
using namespace std;
using json = nlohmann::json;
namespace Impl = ThorImplementation;

namespace {
constexpr uint64_t kMaxValuesPerRow=4, kHidden=3;
constexpr float kEpsilon=1e-5f;
RaggedTensor makeInput(Network& network) {
    return RaggedNetworkInput::Builder().network(network).name("tokens")
        .valuesDataType(DataType::FP32).offsetsDataType(DataType::UINT64)
        .trailingDimensions({kHidden}).maxValuesPerRow(kMaxValuesPerRow).build();
}
RMSNorm makeLayer(Network& network, const RaggedTensor& input) {
    return RMSNorm::Builder().network(network).featureInput(input)
        .normalizedShape({kHidden}).epsilon(kEpsilon).parameterDataType(DataType::FP32)
        .epilogue(RMSNorm::epilogueInput() + Impl::Expression(0.25)).build();
}
shared_ptr<RMSNorm> findLayer(Network& network) {
    for (uint32_t i=0; i<network.getNumLayers(); ++i) {
        auto rms=dynamic_pointer_cast<RMSNorm>(network.getLayer(i));
        if (rms) return rms;
    }
    return {};
}
filesystem::path archivePath(const string& prefix) {
    return filesystem::temp_directory_path() /
        (prefix+"_"+to_string(chrono::steady_clock::now().time_since_epoch().count()));
}
vector<uint64_t> rowOffsets(uint32_t b) {
    vector<uint64_t> result(b+1,0);
    for (uint32_t r=0; r<b; ++r) result[r+1]=result[r]+(r%3==0?0u:r%3==1?2u:1u);
    return result;
}
float inputValue(uint64_t t, uint32_t c) {
    return .25f+.13f*static_cast<float>(t)+.15f*static_cast<float>(c);
}
Batch makeBatch(const RaggedTensor& input, uint32_t b, bool labels=false) {
    Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    const auto descriptor=input.getDescriptorForPlacement(b);
    const auto ends=rowOffsets(b);
    Impl::Tensor values(cpu,descriptor.getValuesDescriptor());
    Impl::Tensor boundaries(cpu,descriptor.getOffsetsDescriptor());
    for (uint64_t t=0;t<b*kMaxValuesPerRow;++t)
        for (uint32_t c=0;c<kHidden;++c)
            values.getMemPtr<float>()[t*kHidden+c] =
                t<ends.back()?inputValue(t,c):numeric_limits<float>::quiet_NaN();
    for (uint32_t r=0;r<=b;++r) boundaries.getMemPtr<uint64_t>()[r]=ends[r];
    Impl::RowPartitionRuntime partition(boundaries,descriptor.getRowPartition());
    partition.setHostOffsets(ends);
    Batch result;
    result.insert("tokens",Impl::RaggedTensor(values,partition));
    if (labels) {
        Impl::Tensor targets(cpu,Impl::TensorDescriptor(DataType::FP32,{b*kMaxValuesPerRow,kHidden}));
        for (uint64_t i=0;i<b*kMaxValuesPerRow*kHidden;++i) targets.getMemPtr<float>()[i]=0.f;
        result.insert("labels",Impl::RaggedTensor(targets,partition));
    }
    result.setValidExampleCount(b);
    return result;
}
vector<float> downloadFloats(Impl::Tensor value) {
    const auto bytes=value.getArraySizeInBytes();
    EXPECT_EQ(bytes%sizeof(float),0u);
    Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    Impl::Tensor host=value.clone(cpu);
    Stream stream=Stream::getNextDownloadStream(value.getPlacement().getDeviceNum());
    host.downloadSection(value,stream,0,0,bytes);
    stream.synchronize();
    return vector<float>(host.getMemPtr<float>(),host.getMemPtr<float>()+bytes/sizeof(float));
}
float rootMeanSquare(const vector<float>& x) {
    float sum=0;
    for (float v:x) sum+=v*v;
    return sqrtf(sum/static_cast<float>(kHidden)+kEpsilon);
}
float tokenLoss(const vector<float>& x,const vector<float>& weights) {
    float result=0;
    const float rms=rootMeanSquare(x);
    for (uint32_t i=0;i<kHidden;++i) {
        const float y=x[i]*weights[i]/rms+0.25f;
        result+=y*y;
    }
    return result;
}
} // namespace

TEST(RMSNormLogicalRaggedEpilogue, SemanticSchemaMemoryAndFixedCompatibility) {
    Network network("rms_epilogue_semantics");
    const auto input=makeInput(network);
    const auto rms=makeLayer(network,input);
    ASSERT_TRUE(rms.getRaggedFeatureOutput().has_value());
    const auto output=rms.getRaggedFeatureOutput().value();
    EXPECT_TRUE(output.sharesPartitionWith(input));
    EXPECT_NE(output.getValues().getOriginalId(),input.getValues().getOriginalId());
    Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    for (uint32_t b : {2u,7u}) {
        EXPECT_EQ(rms.getOutputTensorBytes(b),b*kMaxValuesPerRow*kHidden*sizeof(float));
        EXPECT_EQ(rms.getNonFirstInstanceMemRequirementInBytes(b,cpu),rms.getOutputTensorBytes(b));
        EXPECT_EQ(rms.getFirstInstanceMemRequirementInBytes(b,cpu),
                  rms.getOutputTensorBytes(b)+kHidden*sizeof(float));
    }
    EXPECT_ANY_THROW((void)rms.getOutputTensorBytes(0));
    const json record=rms.architectureJson();
    EXPECT_EQ(record.at("version"),"1.0.0");
    EXPECT_TRUE(record.at("epilogue").is_object());
    EXPECT_TRUE(record.at("epilogue_inputs").empty());
    // Each tensor once, and the input's row partition once.
    EXPECT_FALSE(record.contains("ragged_inputs"));
    EXPECT_FALSE(record.contains("ragged_outputs"));
    EXPECT_EQ(record.at("row_partition"),input.getRowPartitionToken().architectureJson());
    shared_ptr<thor_file::TarReader> reader;
    auto reject=[&](json broken) { EXPECT_ANY_THROW(RMSNorm::deserialize(reader,broken,&network)); };
    json bad=record; bad["version"]="1.1.0"; reject(bad);
    bad=record; bad.erase("use_ragged"); reject(bad);
    bad=record; bad["epilogue"]={{"bogus",true}}; reject(bad);
    bad=record; bad["batch_size"]=7; reject(bad);
    bad=record; bad.erase("row_partition"); reject(bad);
    bad=record; bad["row_partition"]["batch_size"]=7; reject(bad);
    bad=record; bad["row_partition"]["id"]=input.getValues().getOriginalId(); reject(bad);
    bad=record; bad["inputs"][0]["dimensions"]=vector<uint64_t>{7,kHidden}; reject(bad);
    bad=record; bad["outputs"][0]["dimensions"]=vector<uint64_t>{7,kHidden}; reject(bad); // not the input's M
    bad=record; bad["outputs"][0]["id"]=input.getValues().getOriginalId(); reject(bad);
    bad=record; bad["use_ragged"]=false; reject(bad); // a dense record naming a row partition
    bad=record; bad["inputs"][0]["data_type"]=DataType::BF16; reject(bad);
    bad=record; bad["outputs"][0]["dimensions"]=vector<uint64_t>{kMaxValuesPerRow,4}; reject(bad);
    bad=record; bad["parameters"]["weights"]["shape"]=vector<uint64_t>{4}; reject(bad);
    bad=record; bad["epilogue_inputs"].push_back({{"name","aux"}}); reject(bad);
    bad=record; bad["row_partition"]["dimensions"]=vector<uint64_t>{2}; reject(bad);
    Network fixedNetwork("rms_epilogue_fixed");
    auto fixed=RaggedNetworkInput::Builder().network(fixedNetwork).name("fixed")
        .valuesDataType(DataType::FP32).trailingDimensions({kHidden})
        .maxValuesPerRow(kMaxValuesPerRow).build();
    const auto fixedLayer=makeLayer(fixedNetwork,fixed);
    EXPECT_EQ(fixedLayer.architectureJson().at("version"),"1.0.0");
    EXPECT_EQ(fixedLayer.getOutputTensorBytes(7),7u*kMaxValuesPerRow*kHidden*sizeof(float));
    // Ragged auxiliary inputs do not change the version.
    Network auxiliaryNetwork("rms_epilogue_aux_version_boundary");
    const auto primary=makeInput(auxiliaryNetwork);
    const auto residual=RaggedNetworkInput::Builder().network(auxiliaryNetwork).name("residual")
        .valuesDataType(DataType::FP32).trailingDimensions({kHidden}).partition(primary).build();
    const auto withAux=RMSNorm::Builder().network(auxiliaryNetwork).featureInput(primary)
        .normalizedShape({kHidden}).epilogueInput("residual",residual)
        .epilogue(RMSNorm::epilogueInput()+RMSNorm::epilogueAuxInput("residual")).build();
    EXPECT_EQ(withAux.architectureJson().at("version"), "1.0.0");
    ASSERT_TRUE(withAux.getRaggedFeatureOutput().has_value());
    EXPECT_TRUE(withAux.getRaggedFeatureOutput()->sharesPartitionWith(primary));

    // An auxiliary on an independent canonical partition remains invalid.
    const auto wrongPartition=RaggedNetworkInput::Builder().network(auxiliaryNetwork)
        .name("wrong_partition").valuesDataType(DataType::FP32)
        .offsetsDataType(DataType::UINT64).trailingDimensions({kHidden})
        .maxValuesPerRow(kMaxValuesPerRow).build();
    EXPECT_ANY_THROW((void)RMSNorm::Builder().network(auxiliaryNetwork).featureInput(primary)
        .normalizedShape({kHidden}).epilogueInput("wrong_partition",wrongPartition)
        .epilogue(RMSNorm::epilogueInput()+RMSNorm::epilogueAuxInput("wrong_partition")).build());
}

TEST(RMSNormLogicalRaggedEpilogue, SavedInferenceB2AndB7ActiveOnly) {
    int devices=0;
    if (cudaGetDeviceCount(&devices)!=cudaSuccess || devices==0) GTEST_SKIP()<<"CUDA device unavailable";
    const auto archive=archivePath("rms_epilogue_inference");
    {
        Network network("rms_epilogue_inference");
        const auto input=makeInput(network);
        const auto rms=makeLayer(network,input);
        (void)RaggedNetworkOutput::Builder().network(network).name("normalized")
            .inputTensor(rms.getRaggedFeatureOutput().value()).build();
        network.save(archive.string(),true);
    }
    for (uint32_t b : {2u,7u}) {
        SCOPED_TRACE(::testing::Message()<<"B="<<b);
        Network network("rms_epilogue_inference");
        ASSERT_NO_THROW(network.load(archive.string()));
        auto rms=findLayer(network);
        ASSERT_NE(rms,nullptr);
        const auto before=network.architectureJson();
        const auto input=network.getExternalRaggedNetworkInputs().front().raggedTensor;
        auto placed=network.place(b,true);
        ASSERT_NE(placed,nullptr);
        auto& stamped=placed->getStampedNetwork(0);
        auto physical=dynamic_pointer_cast<Impl::RaggedRMSNorm>(
            stamped.getPhysicalLayerFromApiLayer(rms->getId()));
        ASSERT_NE(physical,nullptr);
        ASSERT_TRUE(physical->getFeatureOutput().has_value());
        EXPECT_EQ(physical->getFeatureOutput()->getDimensions(),(vector<uint64_t>{b*kMaxValuesPerRow,kHidden}));
        const auto weights=downloadFloats(physical->getParameterStorage("weights"));
        auto outputs=placed->inferLogical(makeBatch(input,b));
        ASSERT_TRUE(outputs.contains("normalized"));
        ASSERT_TRUE(holds_alternative<Impl::RaggedTensor>(outputs.at("normalized")));
        const auto result=get<Impl::RaggedTensor>(outputs.at("normalized"));
        const auto ends=result.getHostOffsetsIfAvailable();
        ASSERT_TRUE(ends.has_value());
        EXPECT_EQ(ends.value(),rowOffsets(b));
        const float* actual=result.getValues().getMemPtr<float>();
        for (uint64_t t=0;t<ends->back();++t) {
            vector<float> x(kHidden);
            for (uint32_t c=0;c<kHidden;++c) x[c]=inputValue(t,c);
            const float denom=rootMeanSquare(x);
            for (uint32_t c=0;c<kHidden;++c)
                EXPECT_NEAR(actual[t*kHidden+c],x[c]*weights[c]/denom+0.25f,2e-3f);
        }
        EXPECT_EQ(network.architectureJson(),before);
    }
    filesystem::remove_all(archive);
}

TEST(RMSNormLogicalRaggedEpilogue, SavedTrainingB2AndB7FiniteDifferenceAndWeightUpdate) {
    int devices=0;
    if (cudaGetDeviceCount(&devices)!=cudaSuccess || devices==0) GTEST_SKIP()<<"CUDA device unavailable";
    const auto archive=archivePath("rms_epilogue_training");
    {
        Network network("rms_epilogue_training");
        (void)Sgd::Builder().network(network).initialLearningRate(.001f).decay(0.f).momentum(0.f).build();
        const auto input=makeInput(network);
        const auto labels=RaggedNetworkInput::Builder().network(network).name("labels")
            .valuesDataType(DataType::FP32).trailingDimensions({kHidden}).partition(input).build();
        const auto rivet=GradientRivet::Builder().network(network).tensor(input.getValues()).build();
        const auto rms=makeLayer(network,input.withValues(rivet.getFeatureOutput().value()));
        const auto prediction=Impl::Expression::input("predictions",DataType::FP32,DataType::FP32);
        const auto truth=Impl::Expression::input("labels",DataType::FP32,DataType::FP32);
        const auto diff=prediction-truth;
        auto loss=Impl::DynamicExpression::fromExpressionDefinition(
            Impl::ExpressionDefinition::fromOutputs(Impl::Expression::outputs({{
                "loss",(diff*diff).withOutputDType(DataType::FP32)}})));
        auto raw=RaggedCustomLoss::Builder().network(network)
            .predictions(rms.getRaggedFeatureOutput().value()).labels(labels)
            .lossExpression(loss).build();
        (void)NetworkOutput::Builder().network(network).name("raw_loss")
            .inputTensor(raw.getRaggedRawLoss().getValues()).dataType(DataType::FP32).build();
        network.save(archive.string(),true);
    }
    for (uint32_t b : {2u,7u}) {
        SCOPED_TRACE(::testing::Message()<<"B="<<b);
        Network network("rms_epilogue_training");
        ASSERT_NO_THROW(network.load(archive.string()));
        auto rms=findLayer(network);
        ASSERT_NE(rms,nullptr);
        const auto before=network.architectureJson();
        const auto inputs=network.getExternalRaggedNetworkInputs();
        auto it=find_if(inputs.begin(),inputs.end(),[](const auto& x){return x.name=="tokens";});
        ASSERT_NE(it,inputs.end());
        auto placed=network.place(b,false);
        ASSERT_NE(placed,nullptr);
        auto physical=dynamic_pointer_cast<Impl::RaggedRMSNorm>(
            placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(rms->getId()));
        ASSERT_NE(physical,nullptr);
        const auto oldWeights=downloadFloats(physical->getParameterStorage("weights"));
        map<string,Impl::Tensor> outputs;
        map<string,Event> ready;
        auto finished=placed->submitBatch(0,makeBatch(it->raggedTensor,b,true),outputs,ready,false);
        finished.synchronize();
        placed->synchronize();
        ASSERT_TRUE(outputs.contains("raw_loss"));
        ASSERT_FALSE(physical->getErrorOutputs().empty());
        ASSERT_TRUE(physical->getErrorOutputs()[0].has_value());
        const auto dx=downloadFloats(physical->getErrorOutputs()[0].value());
        const auto newWeights=downloadFloats(physical->getParameterStorage("weights"));
        const float lossScale=Impl::Loss::getLossScalingFactor();
        vector<float> dw(kHidden,0.f);
        for (uint64_t t=0;t<rowOffsets(b).back();++t) {
            vector<float> x(kHidden);
            for (uint32_t c=0;c<kHidden;++c) x[c]=inputValue(t,c);
            const float denom=rootMeanSquare(x);
            for (uint32_t c=0;c<kHidden;++c) {
                dw[c]+=2.f*(x[c]*oldWeights[c]/denom+0.25f)*x[c]/denom;
                const float step=1e-3f;
                auto plus=x,minus=x;
                plus[c]+=step; minus[c]-=step;
                const float expected=(tokenLoss(plus,oldWeights)-tokenLoss(minus,oldWeights))/(2.f*step);
                ASSERT_GT(dx.size(),t*kHidden+c);
                EXPECT_NEAR(dx[t*kHidden+c]/lossScale,expected,3e-2f);
            }
        }
        bool updated=false;
        for (uint32_t c=0;c<kHidden;++c) {
            const float delta=newWeights[c]-oldWeights[c];
            updated|=fabs(delta)>1e-8f;
            if (fabs(dw[c])>1e-4f) EXPECT_LE(delta*dw[c],1e-7f);
        }
        EXPECT_TRUE(updated);
        EXPECT_EQ(network.architectureJson(),before);
    }
    filesystem::remove_all(archive);
}

// Saved neutral SDPA dropout backward, active-value numerical reference, and deterministic per-instance replay.
#include "DeepLearning/Api/Data/Batch.h"
#include "DeepLearning/Api/Layers/Learning/ScaledDotProductAttention.h"
#include "DeepLearning/Api/Layers/Loss/RaggedCustomLoss.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkInput.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Network/StampedNetwork.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Expression/Expression.h"
#include "test/DeepLearning/Api/Helpers/GradientRivet.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "gtest/gtest.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace Api = Thor;
namespace Impl = ThorImplementation;
using DataType = Impl::DataType;
constexpr uint64_t kMaxQueryRows = 4, kMaxKvRows = 5, kQueryHeads = 4, kKvHeads = 2, kHeadDim = 32;
constexpr double kDropScale = 2.0; // probability=0.5, inverted dropout
constexpr int64_t kSeed = 371223, kOffset = 29;
const double kScoreScale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));

std::vector<uint64_t> rowOffsets(uint32_t b, bool query) {
    std::vector<uint64_t> result(b + 1, 0);
    for (uint32_t row = 0; row < b; ++row) {
        const uint64_t n = query ? (row % 4 == 0 ? 0u : 2u + row % 2u)
                                 : (2u + row % 3u);
        result[row+1] = result[row] + n;
    }
    return result;
}

float qkValue(int kind, uint64_t token, uint64_t head, uint64_t dim) {
    const float sample = .07f * (kind+1) + .013f * static_cast<float>(
        (token*11 + head*7 + dim*5 + kind*3) % 31) - .16f
        + .009f * static_cast<float>(dim%7);
    return __half2float(__float2half(sample));
}

Impl::Tensor hostOffsets(const std::vector<uint64_t>& offsets, DataType dtype) {
    Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    Impl::Tensor tensor(cpu, Impl::TensorDescriptor(dtype, {offsets.size()}));
    for (size_t i=0; i<offsets.size(); ++i) {
        if (dtype == DataType::UINT32) tensor.getMemPtr<uint32_t>()[i] = static_cast<uint32_t>(offsets[i]);
        else tensor.getMemPtr<uint64_t>()[i] = offsets[i];
    }
    return tensor;
}

Impl::Tensor hostValues(uint32_t b, uint64_t m, uint64_t heads,
                          const std::vector<uint64_t>& offsets, int kind) {
    Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    Impl::Tensor tensor(cpu, Impl::TensorDescriptor(DataType::FP16, {b*m, heads, kHeadDim}));
    auto* p = tensor.getMemPtr<half>();
    uint64_t row = 0;
    for (uint64_t token=0; token<b*m; ++token) {
        while (row+1<offsets.size() && token>=offsets[row+1]) ++row;
        for (uint64_t h=0; h<heads; ++h)
            for (uint64_t d=0; d<kHeadDim; ++d) {
                // Each live V token is a *different basis vector within its row*.
                // This makes the binary dropout decisions directly observable in Y:
                // Y[local_key] == softmax[local_key] * inverted_dropout_mask.
                const float value = kind == 2 ? (d == token-offsets[row] ? 1.f : 0.f)
                                               : qkValue(kind, token, h, d);
                p[(token*heads+h)*kHeadDim+d] = token<offsets.back()
                    ? __float2half(value)
                    : __float2half(std::numeric_limits<float>::quiet_NaN());
            }
    }
    return tensor;
}

Batch makeBatch(uint32_t b, const Api::RaggedTensor& q, const Api::RaggedTensor& k,
                  const Api::RaggedTensor& v, const Api::RaggedTensor& labels) {
    const auto qo=rowOffsets(b,true), ko=rowOffsets(b,false);
    Impl::RowPartitionRuntime qp(hostOffsets(qo, DataType::UINT32),
        q.getDescriptorForPlacement(b).getRowPartition());
    Impl::RowPartitionRuntime kp(hostOffsets(ko, DataType::UINT64),
        k.getDescriptorForPlacement(b).getRowPartition());
    qp.setHostOffsets(qo);
    kp.setHostOffsets(ko);
    Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    Impl::Tensor zeros(cpu,labels.getDescriptorForPlacement(b).getValuesDescriptor());
    for (uint64_t i=0; i<b*kMaxQueryRows*kQueryHeads*kHeadDim; ++i)
        zeros.getMemPtr<half>()[i] = i<qo.back()*kQueryHeads*kHeadDim
            ? __float2half(0.f) : __float2half(std::numeric_limits<float>::quiet_NaN());
    Batch batch;
    batch.insert("q", Impl::RaggedTensor(hostValues(b,kMaxQueryRows,kQueryHeads,qo,0), qp));
    batch.insert("k", Impl::RaggedTensor(hostValues(b,kMaxKvRows,kKvHeads,ko,1), kp));
    batch.insert("v", Impl::RaggedTensor(hostValues(b,kMaxKvRows,kKvHeads,ko,2), kp));
    batch.insert("labels", Impl::RaggedTensor(zeros, qp));
    batch.setValidExampleCount(b);
    return batch;
}

std::vector<float> readHalf(const Impl::Tensor& src) {
    Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    Impl::Tensor dst = src.clone(cpu);
    Impl::Tensor copy = src;
    Stream stream=Stream::getNextDownloadStream(src.getPlacement().getDeviceNum());
    dst.copyFromAsync(copy,stream);
    stream.synchronize();
    const half* data=dst.getMemPtr<half>();
    std::vector<float> result(dst.getTotalNumElements());
    for (size_t i=0; i<result.size(); ++i) result[i]=__half2float(data[i]);
    return result;
}

Impl::DynamicExpression trainingLoss() {
    auto p=Impl::Expression::input("predictions",DataType::FP16,DataType::FP32);
    auto y=Impl::Expression::input("labels",DataType::FP16,DataType::FP32);
    auto diff=p-y;
    auto result=diff*diff;
    return Impl::DynamicExpression::fromExpressionDefinition(
        Impl::ExpressionDefinition::fromOutputs(Impl::Expression::outputs({{
            "loss",result.withOutputDType(DataType::FP16)}})));
}

std::shared_ptr<Api::ScaledDotProductAttention> findLayer(Api::Network& net) {
    for (uint32_t i=0; i<net.getNumLayers(); ++i)
        if (auto found=std::dynamic_pointer_cast<Api::ScaledDotProductAttention>(net.getLayer(i)))
            return found;
    return {};
}

std::filesystem::path archivePath() {
    return std::filesystem::temp_directory_path()/(
        "thor_sdpa_dropout_backward_"+
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
}

void saveArchive(const std::filesystem::path& path) {
    Api::Network net("sdpa_dropout_backward");
    const auto q=Api::RaggedNetworkInput::Builder().network(net).name("q")
        .valuesDataType(DataType::FP16).offsetsDataType(DataType::UINT32)
        .trailingDimensions({kQueryHeads,kHeadDim}).maxValuesPerRow(kMaxQueryRows).build();
    const auto k=Api::RaggedNetworkInput::Builder().network(net).name("k")
        .valuesDataType(DataType::FP16).offsetsDataType(DataType::UINT64)
        .trailingDimensions({kKvHeads,kHeadDim}).maxValuesPerRow(kMaxKvRows).build();
    const auto v=Api::RaggedNetworkInput::Builder().network(net).name("v")
        .valuesDataType(DataType::FP16).trailingDimensions({kKvHeads,kHeadDim}).partition(k).build();
    const auto labels=Api::RaggedNetworkInput::Builder().network(net).name("labels")
        .valuesDataType(DataType::FP16).trailingDimensions({kQueryHeads,kHeadDim}).partition(q).build();
    const auto qr=Api::GradientRivet::Builder().network(net).tensor(q.getValues()).build();
    const auto kr=Api::GradientRivet::Builder().network(net).tensor(k.getValues()).build();
    const auto vr=Api::GradientRivet::Builder().network(net).tensor(v.getValues()).build();
    const auto attention=Api::ScaledDotProductAttention::Builder().network(net)
        .queryInput(q.withValues(*qr.getFeatureOutput()))
        .keyInput(k.withValues(*kr.getFeatureOutput()))
        .valueInput(v.withValues(*vr.getFeatureOutput()))
        .computeDataType(DataType::FP32).dropout(0.5f,kSeed,kOffset).build();
    if (!attention.getRaggedFeatureOutput().has_value())
        throw std::runtime_error("Expected ragged SDPA output");
    (void)Api::RaggedCustomLoss::Builder().network(net)
        .predictions(*attention.getRaggedFeatureOutput()).labels(labels)
        .lossExpression(trainingLoss()).build();
    // The RAW loss also has a reporting consumer; it must remain the training root.
    for (uint32_t i=0; i<net.getNumLayers(); ++i)
        if (auto loss=std::dynamic_pointer_cast<Api::RaggedCustomLoss>(net.getLayer(i))) {
            (void)Api::NetworkOutput::Builder().network(net).name("raw_loss")
                .inputTensor(loss->getRaggedRawLoss().getValues()).dataType(DataType::FP16).build();
            break;
        }
    net.save(path.string(),true);
}

struct Reference {
    std::vector<double> dq,dk,dv;
    size_t kept=0, dropped=0;
};

Reference cpuReference(uint32_t b, const std::vector<float>& output) {
    const auto qo=rowOffsets(b,true), ko=rowOffsets(b,false);
    Reference result;
    result.dq.resize(b*kMaxQueryRows*kQueryHeads*kHeadDim,0.0);
    result.dk.resize(b*kMaxKvRows*kKvHeads*kHeadDim,0.0);
    result.dv.resize(b*kMaxKvRows*kKvHeads*kHeadDim,0.0);
    for (uint32_t row=0; row<b; ++row)
        for (uint64_t qi=qo[row]; qi<qo[row+1]; ++qi)
            for (uint64_t h=0; h<kQueryHeads; ++h) {
                const uint64_t kh=h/(kQueryHeads/kKvHeads);
                const size_t n=static_cast<size_t>(ko[row+1]-ko[row]);
                std::vector<double> probs(n), weight(n);
                double maxScore=-std::numeric_limits<double>::infinity();
                for (size_t j=0; j<n; ++j) {
                    double score=0;
                    for (uint64_t d=0; d<kHeadDim; ++d)
                        score+=qkValue(0,qi,h,d)*qkValue(1,ko[row]+j,kh,d);
                    probs[j]=score*kScoreScale;
                    maxScore=std::max(maxScore,probs[j]);
                }
                double denom=0;
                for (double& p:probs) {p=std::exp(p-maxScore);denom+=p;}
                for (double& p:probs) p/=denom;
                const uint64_t base=(qi*kQueryHeads+h)*kHeadDim;
                for (size_t j=0; j<n; ++j) {
                    const float observed=output.at(base+j);
                    if (!std::isfinite(observed))
                        throw std::runtime_error("Nonfinite active attention dropout output");
                    const bool kept=observed>0.05f;
                    weight[j]=kept ? kDropScale : 0.0;
                    kept ? ++result.kept : ++result.dropped;
                    // The one-hot V basis makes this an independent *numerical*
                    // test of the dropout-scaled softmax probability, not merely
                    // a self-consistency check between forward and backward.
                    EXPECT_NEAR(observed, probs[j]*weight[j], .012)
                        << "row="<<row<<" head="<<h<<" key="<<j;
                }
                for (uint64_t d=n; d<kHeadDim; ++d)
                    EXPECT_NEAR(output.at(base+d),0.f,.004)
                        << "Unexpected non-basis output at row="<<row<<" d="<<d;
                // RAW MSE dY=2*FP16(Y) (the loss layer scales gradients separately).
                std::vector<double> dp(n);
                double mean=0;
                for (size_t j=0; j<n; ++j) {
                    const double dy=2.0*output[base+j];
                    dp[j]=weight[j]*dy;
                    mean+=probs[j]*dp[j];
                    for (uint64_t d=0; d<kHeadDim; ++d)
                        result.dv[((ko[row]+j)*kKvHeads+kh)*kHeadDim+d] +=
                            probs[j]*weight[j]*2.0*output[base+d];
                }
                for (size_t j=0; j<n; ++j) {
                    const double ds=probs[j]*(dp[j]-mean)*kScoreScale;
                    for (uint64_t d=0; d<kHeadDim; ++d) {
                        result.dq[(qi*kQueryHeads+h)*kHeadDim+d] += ds*qkValue(1,ko[row]+j,kh,d);
                        result.dk[((ko[row]+j)*kKvHeads+kh)*kHeadDim+d] += ds*qkValue(0,qi,h,d);
                    }
                }
            }
    return result;
}

void compare(const std::vector<float>& actual,const std::vector<double>& expected,
               uint64_t active,const char* component) {
    ASSERT_GE(actual.size(),active);
    const double scale=Impl::Loss::getLossScalingFactor();
    bool nonzero=false;
    for (uint64_t i=0; i<active; ++i) {
        SCOPED_TRACE(::testing::Message()<<component<<" i="<<i);
        ASSERT_TRUE(std::isfinite(actual[i]));
        EXPECT_NEAR(actual[i]/scale,expected[i],.012+std::abs(expected[i])*.20);
        nonzero |= std::abs(expected[i])>1e-5;
    }
    EXPECT_TRUE(nonzero)<<component<<" must exercise a nonzero reference gradient";
}

// Physical ragged buffers have B*M capacity, but only the compact active
// prefix is defined.  Padded tails can contain NaNs or uninitialized data;
// neither may determine dropout replay or mask-advancement assertions.
std::vector<float> activePrefix(const std::vector<float>& packed, uint64_t active) {
    if (packed.size() < active)
        throw std::runtime_error("Physical ragged buffer is shorter than its active prefix");
    return std::vector<float>(packed.begin(), packed.begin() + active);
}

struct Step { std::vector<float> output,dq,dk,dv; };
struct Instance {
    std::unique_ptr<Api::Network> net;
    std::shared_ptr<Api::PlacedNetwork> placed;
    std::shared_ptr<Impl::CustomLayer> physical;
    Api::RaggedTensor q,k,v,labels;
    nlohmann::json architecture;
};

Instance loadArchive(const std::filesystem::path& archive,uint32_t b) {
    Instance instance;
    instance.net=std::make_unique<Api::Network>("sdpa_dropout_backward");
    instance.net->load(archive.string());
    const auto attention=findLayer(*instance.net);
    if (!attention) throw std::runtime_error("Missing reloaded SDPA");
    if (attention->architectureJson().at("version")!="1.0.0")
        throw std::runtime_error("Expected neutral 2.2.0 SDPA schema");
    instance.architecture=instance.net->architectureJson();
    auto findInput=[&](const char* name)->Api::RaggedTensor {
        for (const auto& item:instance.net->getExternalRaggedNetworkInputs())
            if (item.name==name) return item.raggedTensor;
        throw std::runtime_error(std::string("Missing input ")+name);
    };
    instance.q=findInput("q"); instance.k=findInput("k");
    instance.v=findInput("v"); instance.labels=findInput("labels");
    if (instance.q.sharesPartitionWith(instance.k) || !instance.k.sharesPartitionWith(instance.v))
        throw std::runtime_error("Incorrect independent Q/KV partition ownership");
    instance.placed=instance.net->place(b,false);
    instance.physical=std::dynamic_pointer_cast<Impl::CustomLayer>(
        instance.placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(attention->getId()));
    if (!instance.physical || !instance.physical->getFeatureOutput().has_value())
        throw std::runtime_error("Missing physical attention output");
    if (instance.physical->getFeatureOutput()->getDimensions()!=
        std::vector<uint64_t>{b*kMaxQueryRows,kQueryHeads,kHeadDim})
        throw std::runtime_error("Unexpected packed attention output capacity");
    return instance;
}

Step trainStep(Instance& instance,uint32_t b) {
    std::map<std::string,Impl::Tensor> outputs;
    std::map<std::string,Event> ready;
    auto done=instance.placed->submitBatch(0,makeBatch(b,instance.q,instance.k,instance.v,instance.labels),
                                           outputs,ready,false);
    done.synchronize();
    instance.placed->synchronize();
    if (!outputs.contains("raw_loss")) throw std::runtime_error("Missing RAW reporting output");
    const auto& gradients=instance.physical->getErrorOutputs();
    if (gradients.size()<3 || !gradients[0] || !gradients[1] || !gradients[2])
        throw std::runtime_error("Missing physical SDPA Q/K/V gradients");
    Step result;
    result.output=readHalf(*instance.physical->getFeatureOutput());
    result.dq=readHalf(*gradients[0]);
    result.dk=readHalf(*gradients[1]);
    result.dv=readHalf(*gradients[2]);
    return result;
}
} // namespace

TEST(SdpaLogicalRaggedDropoutBackward, SavedB2B7NumericalGradientsAndIndependentTrainingReplay) {
    int devices=0;
    if (cudaGetDeviceCount(&devices)!=cudaSuccess || devices==0)
        GTEST_SKIP()<<"CUDA device required for real SDPA dropout backward";
    const auto archive=archivePath();
    std::filesystem::remove_all(archive);
    saveArchive(archive);
    for (uint32_t b:{2u,7u}) {
        SCOPED_TRACE(::testing::Message()<<"B="<<b);
        auto first=loadArchive(archive,b);
        auto second=loadArchive(archive,b);
        const auto a0=trainStep(first,b), a1=trainStep(first,b);
        const auto b0=trainStep(second,b), b1=trainStep(second,b);
        const auto activeQ=rowOffsets(b,true).back()*kQueryHeads*kHeadDim;
        const auto activeKV=rowOffsets(b,false).back()*kKvHeads*kHeadDim;
        // Compare precisely the same active values from both stamped instances.
        // Full B*M buffers contain undefined inactive capacity and must not be
        // used for deterministic replay or dropout-mask advancement checks.
        EXPECT_EQ(activePrefix(a0.output,activeQ),activePrefix(b0.output,activeQ))
            << "first dropout training forward must replay";
        EXPECT_EQ(activePrefix(a1.output,activeQ),activePrefix(b1.output,activeQ))
            << "second dropout training forward must replay";
        EXPECT_EQ(activePrefix(a0.dq,activeQ),activePrefix(b0.dq,activeQ)) << "dQ replay";
        EXPECT_EQ(activePrefix(a1.dq,activeQ),activePrefix(b1.dq,activeQ))
            << "dQ second-step replay";
        EXPECT_EQ(activePrefix(a0.dk,activeKV),activePrefix(b0.dk,activeKV)) << "dK replay";
        EXPECT_EQ(activePrefix(a1.dk,activeKV),activePrefix(b1.dk,activeKV))
            << "dK second-step replay";
        EXPECT_EQ(activePrefix(a0.dv,activeKV),activePrefix(b0.dv,activeKV)) << "dV replay";
        EXPECT_EQ(activePrefix(a1.dv,activeKV),activePrefix(b1.dv,activeKV))
            << "dV second-step replay";
        EXPECT_NE(activePrefix(a0.output,activeQ),activePrefix(a1.output,activeQ))
            << "dropout offset must advance during training";
        for (const auto& step:{a0,a1}) {
            const auto reference=cpuReference(b,step.output);
            EXPECT_GT(reference.kept,0u);
            EXPECT_GT(reference.dropped,0u);
            compare(step.dq,reference.dq,rowOffsets(b,true).back()*kQueryHeads*kHeadDim,"dQ");
            compare(step.dk,reference.dk,rowOffsets(b,false).back()*kKvHeads*kHeadDim,"dK");
            compare(step.dv,reference.dv,rowOffsets(b,false).back()*kKvHeads*kHeadDim,"dV");
        }
        EXPECT_EQ(first.net->architectureJson(),first.architecture)
            <<"runtime dropout offsets must not be rewritten into the saved graph";
        EXPECT_EQ(second.net->architectureJson(),second.architecture);
    }
    std::filesystem::remove_all(archive);
}

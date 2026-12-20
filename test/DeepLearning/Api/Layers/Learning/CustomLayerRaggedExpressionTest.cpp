// CustomLayer's ragged-expression form: the build sees RaggedExpression inputs, may put them on different row
// partitions, and returns ragged outputs on an input's partition or dense ones. Attention in a CustomLayer (self, cross
// and mixed) against a CPU reference, its gradients, a dense output from ragged-only inputs, several applications, and
// what a build may not do. The saved layers are loaded and run at B = 2 and 7, which is what the batch-scaled plan
// (RaggedBuildPlan) is for.
#include "DeepLearning/Api/Data/Batch.h"
#include "DeepLearning/Api/Layers/Learning/CustomLayer.h"
#include "DeepLearning/Api/Layers/Loss/RaggedCustomLoss.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkOutput.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Network/StampedNetwork.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/RaggedExpression.h"
#include "test/DeepLearning/Api/Helpers/GradientRivet.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "gtest/gtest.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <variant>
#include <vector>

namespace {
namespace Api = Thor;
namespace Impl = ThorImplementation;
using DataType = Impl::DataType;
using Impl::Expression;
using Impl::RaggedExpression;

constexpr uint64_t MQ = 4, MKV = 6, HQ = 4, HKV = 2, D = 32;
const double kScale = 1.0 / std::sqrt(static_cast<double>(D));

bool haveGpu() {
    int devices = 0;
    return cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0;
}

std::filesystem::path archivePath(const std::string& label) {
    return std::filesystem::temp_directory_path() /
           (label + "_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
}

// Q has an empty row and uneven lengths; every KV row is nonempty.
std::vector<uint64_t> rowOffsets(uint32_t b, bool query) {
    std::vector<uint64_t> offsets(b + 1, 0);
    for (uint32_t row = 0; row < b; ++row) {
        const uint64_t length = query ? (row % 4 == 0 ? 0u : 1u + row % 3) : (2u + (row * 3u) % 4u);
        offsets[row + 1] = offsets[row] + length;
    }
    return offsets;
}

// which: 0 = q, 1 = k, 2 = v. Values are exactly representable in FP16.
float sample(int which, uint64_t token, uint64_t head, uint64_t dim) {
    const float x = .07f * static_cast<float>(which + 1) +
                    .013f * static_cast<float>((token * 11 + head * 7 + dim * 5 + which * 3) % 31) - .16f +
                    .009f * static_cast<float>(dim % 7);
    return __half2float(__float2half(which == 2 ? x + .13f * static_cast<float>(token % 5) - .2f : x));
}

Impl::Tensor cpuTensor(DataType dataType, std::vector<uint64_t> dims) {
    return Impl::Tensor(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU), Impl::TensorDescriptor(dataType, dims));
}

// tokens [rows, heads, D]; rows at or past `active` are NaN, so a read of an inactive row shows.
Impl::Tensor halfValues(std::vector<uint64_t> dims, uint64_t active, int which) {
    Impl::Tensor values = cpuTensor(DataType::FP16, dims);
    const uint64_t heads = dims[dims.size() - 2];
    const uint64_t rows = values.getTotalNumElements() / (heads * D);
    half* p = values.getMemPtr<half>();
    for (uint64_t t = 0; t < rows; ++t)
        for (uint64_t h = 0; h < heads; ++h)
            for (uint64_t d = 0; d < D; ++d)
                p[(t * heads + h) * D + d] = t < active ? __float2half(sample(which, t, h, d))
                                                        : __float2half(std::numeric_limits<float>::quiet_NaN());
    return values;
}

Impl::Tensor offsetsTensor(const std::vector<uint64_t>& offsets, DataType dataType) {
    Impl::Tensor result = cpuTensor(dataType, {offsets.size()});
    for (size_t i = 0; i < offsets.size(); ++i) {
        if (dataType == DataType::UINT32)
            result.getMemPtr<uint32_t>()[i] = static_cast<uint32_t>(offsets[i]);
        else
            result.getMemPtr<uint64_t>()[i] = offsets[i];
    }
    return result;
}

Impl::RowPartitionRuntime partitionRuntime(uint32_t b, const Api::RaggedTensor& logical, const std::vector<uint64_t>& offsets) {
    Impl::RowPartitionRuntime partition(offsetsTensor(offsets, logical.getOffsetsDataType()),
                                        logical.getDescriptorForPlacement(b).getRowPartition());
    partition.setHostOffsets(offsets);
    return partition;
}

Impl::RaggedTensor raggedAttentionValues(uint32_t b,
                                         const Api::RaggedTensor& logical,
                                         uint64_t m,
                                         uint64_t heads,
                                         int which,
                                         const std::vector<uint64_t>& offsets) {
    return Impl::RaggedTensor(halfValues({b * m, heads, D}, offsets.back(), which), partitionRuntime(b, logical, offsets));
}

Impl::AttentionOptions fp16Attention() {
    Impl::AttentionOptions options;
    options.compute_dtype = DataType::FP32;
    options.output_dtype = DataType::FP16;
    return options;
}

std::shared_ptr<Api::CustomLayer> findCustomLayer(Api::Network& network) {
    for (uint32_t i = 0; i < network.getNumLayers(); ++i)
        if (auto layer = std::dynamic_pointer_cast<Api::CustomLayer>(network.getLayer(i)); layer && layer->getUseRagged())
            return layer;
    return {};
}

Api::RaggedTensor externalRaggedInput(const std::vector<Api::RaggedNetworkInputReference>& inputs,
                                             const std::string& name) {
    for (const auto& input : inputs)
        if (input.name == name) return input.raggedTensor;
    throw std::runtime_error("missing ragged network input " + name);
}

// Scaled dot-product attention on the CPU, token-major BSHD on each side's own (dense or packed) rows.
void expectAttention(const Impl::Tensor& output, uint32_t b, bool raggedQuery, bool raggedKeyValue) {
    const auto qOffsets = rowOffsets(b, true);
    const auto kvOffsets = rowOffsets(b, false);
    ASSERT_EQ(output.getDataType(), DataType::FP16);
    const half* actual = output.getMemPtr<half>();
    uint64_t checked = 0;
    for (uint32_t row = 0; row < b; ++row) {
        const uint64_t queries = raggedQuery ? qOffsets[row + 1] - qOffsets[row] : MQ;
        const uint64_t keys = raggedKeyValue ? kvOffsets[row + 1] - kvOffsets[row] : MKV;
        for (uint64_t qp = 0; qp < queries; ++qp) {
            const uint64_t qt = raggedQuery ? qOffsets[row] + qp : row * MQ + qp;
            for (uint64_t h = 0; h < HQ; ++h) {
                const uint64_t kh = h / (HQ / HKV);
                std::vector<double> scores;
                for (uint64_t kp = 0; kp < keys; ++kp) {
                    const uint64_t kt = raggedKeyValue ? kvOffsets[row] + kp : row * MKV + kp;
                    double dot = 0.0;
                    for (uint64_t d = 0; d < D; ++d) dot += static_cast<double>(sample(0, qt, h, d)) * sample(1, kt, kh, d);
                    scores.push_back(dot * kScale);
                }
                const double peak = *std::max_element(scores.begin(), scores.end());
                double sum = 0.0;
                for (double& score : scores) sum += (score = std::exp(score - peak));
                for (uint64_t d = 0; d < D; ++d) {
                    double expected = 0.0;
                    for (uint64_t kp = 0; kp < keys; ++kp) {
                        const uint64_t kt = raggedKeyValue ? kvOffsets[row] + kp : row * MKV + kp;
                        expected += scores[kp] / sum * sample(2, kt, kh, d);
                    }
                    const float got = __half2float(actual[(qt * HQ + h) * D + d]);
                    ASSERT_TRUE(std::isfinite(got)) << "row=" << row << " query=" << qp << " head=" << h << " d=" << d;
                    EXPECT_NEAR(got, expected, 0.06) << "row=" << row << " query=" << qp << " head=" << h << " d=" << d;
                    ++checked;
                }
            }
        }
    }
    EXPECT_GT(checked, 0u);
}

// Builds the network, saves it, and runs the loaded one at B = 2 and 7 with `check`.
template <typename BuildNetwork, typename RunLoaded>
void saveLoadRun(const std::string& label, BuildNetwork buildNetwork, RunLoaded runLoaded) {
    const auto archive = archivePath(label);
    std::filesystem::remove_all(archive);
    {
        Api::Network network(label);
        buildNetwork(network);
        network.save(archive.string(), true);
    }
    for (uint32_t b : {2u, 7u}) {
        SCOPED_TRACE(::testing::Message() << label << " B=" << b);
        Api::Network loaded(label);
        ASSERT_NO_THROW(loaded.load(archive.string()));
        const auto custom = findCustomLayer(loaded);
        ASSERT_NE(custom, nullptr);
        const auto before = loaded.architectureJson();
        runLoaded(loaded, b);
        EXPECT_EQ(loaded.architectureJson(), before);
    }
    std::filesystem::remove_all(archive);
}

}  // namespace

TEST(CustomLayerRaggedExpression, CrossAttentionOnTwoPartitionsSavedB2B7MatchesCpuReference) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device required";
    saveLoadRun(
        "custom_ragged_cross_attention",
        [](Api::Network& network) {
            const auto q = Api::RaggedNetworkInput::Builder().network(network).name("q").valuesDataType(DataType::FP16)
                               .offsetsDataType(DataType::UINT32).trailingDimensions({HQ, D}).maxValuesPerRow(MQ).build();
            const auto k = Api::RaggedNetworkInput::Builder().network(network).name("k").valuesDataType(DataType::FP16)
                               .offsetsDataType(DataType::UINT64).trailingDimensions({HKV, D}).maxValuesPerRow(MKV).build();
            const auto v = Api::RaggedNetworkInput::Builder().network(network).name("v").valuesDataType(DataType::FP16)
                               .trailingDimensions({HKV, D}).partition(k).build();
            Api::CustomLayer custom =
                Api::CustomLayer::Builder()
                    .network(network)
                    .raggedExpression([](const Api::RaggedBuildInputs& in) {
                        return Api::RaggedBuildOutputs{
                            {"out", RaggedExpression::scaledDotProductAttention(in.ragged("q"), in.ragged("k"), in.ragged("v"),
                                                                                fp16Attention())}};
                    })
                    .raggedExpressionInputs({{"q", q}, {"k", k}, {"v", v}})
                    .build();
            ASSERT_TRUE(custom.getUseRagged());
            const Api::RaggedTensor out = custom.getRaggedOutput("out");
            EXPECT_TRUE(out.sharesPartitionWith(q));
            EXPECT_FALSE(out.sharesPartitionWith(k));
            EXPECT_EQ(out.getValuesDimensions(), (std::vector<uint64_t>{MQ, HQ, D}));
            (void)Api::RaggedNetworkOutput::Builder().network(network).name("out").inputTensor(out).build();
        },
        [](Api::Network& loaded, uint32_t b) {
            const auto inputs = loaded.getExternalRaggedNetworkInputs();
            const Api::RaggedTensor q = externalRaggedInput(inputs, "q");
            const Api::RaggedTensor k = externalRaggedInput(inputs, "k");
            const Api::RaggedTensor v = externalRaggedInput(inputs, "v");
            auto placed = loaded.place(b, true);
            ASSERT_NE(placed, nullptr);
            const auto qOffsets = rowOffsets(b, true), kvOffsets = rowOffsets(b, false);
            Batch batch;
            batch.insert("q", raggedAttentionValues(b, q, MQ, HQ, 0, qOffsets));
            batch.insert("k", raggedAttentionValues(b, k, MKV, HKV, 1, kvOffsets));
            batch.insert("v", raggedAttentionValues(b, v, MKV, HKV, 2, kvOffsets));
            batch.setValidExampleCount(b);
            auto outputs = placed->inferLogical(std::move(batch));
            ASSERT_TRUE(std::holds_alternative<Impl::RaggedTensor>(outputs.at("out")));
            const auto& out = std::get<Impl::RaggedTensor>(outputs.at("out"));
            ASSERT_EQ(out.getValues().getDimensions(), (std::vector<uint64_t>{b * MQ, HQ, D}));
            ASSERT_TRUE(out.getHostOffsetsIfAvailable().has_value());
            EXPECT_EQ(*out.getHostOffsetsIfAvailable(), qOffsets);
            expectAttention(out.getValues(), b, true, true);
        });
}

TEST(CustomLayerRaggedExpression, SelfAttentionAfterAValuewiseOpSavedB2B7MatchesCpuReference) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device required";
    // q = x * 1 (a valuewise op on the ragged values), k = v = x: one partition, read three ways.
    saveLoadRun(
        "custom_ragged_self_attention",
        [](Api::Network& network) {
            const auto x = Api::RaggedNetworkInput::Builder().network(network).name("x").valuesDataType(DataType::FP16)
                               .offsetsDataType(DataType::UINT32).trailingDimensions({HQ, D}).maxValuesPerRow(MKV).build();
            Api::CustomLayer custom =
                Api::CustomLayer::Builder()
                    .network(network)
                    .raggedExpression([](const Api::RaggedBuildInputs& in) {
                        const RaggedExpression& x = in.ragged("x");
                        const RaggedExpression q = x.mapValues([](const Expression& values) { return values * 1.0; });
                        return Api::RaggedBuildOutputs{{"out", RaggedExpression::scaledDotProductAttention(q, x, x, fp16Attention())}};
                    })
                    .raggedExpressionInputs({{"x", x}})
                    .build();
            EXPECT_TRUE(custom.getRaggedOutput("out").sharesPartitionWith(x));
            (void)Api::RaggedNetworkOutput::Builder().network(network).name("out").inputTensor(custom.getRaggedOutput("out")).build();
        },
        [](Api::Network& loaded, uint32_t b) {
            const Api::RaggedTensor x = externalRaggedInput(loaded.getExternalRaggedNetworkInputs(), "x");
            auto placed = loaded.place(b, true);
            ASSERT_NE(placed, nullptr);
            const auto offsets = rowOffsets(b, false);
            Batch batch;
            batch.insert("x", raggedAttentionValues(b, x, MKV, HQ, 0, offsets));
            batch.setValidExampleCount(b);
            auto outputs = placed->inferLogical(std::move(batch));
            const auto& out = std::get<Impl::RaggedTensor>(outputs.at("out"));
            // Reference: q = k = v = sample(0, ...) on the KV rows.
            const half* actual = out.getValues().getMemPtr<half>();
            for (uint32_t row = 0; row < b; ++row) {
                for (uint64_t qt = offsets[row]; qt < offsets[row + 1]; ++qt) {
                    for (uint64_t h = 0; h < HQ; ++h) {
                        std::vector<double> scores;
                        for (uint64_t kt = offsets[row]; kt < offsets[row + 1]; ++kt) {
                            double dot = 0.0;
                            for (uint64_t d = 0; d < D; ++d) dot += static_cast<double>(sample(0, qt, h, d)) * sample(0, kt, h, d);
                            scores.push_back(dot * kScale);
                        }
                        const double peak = *std::max_element(scores.begin(), scores.end());
                        double sum = 0.0;
                        for (double& score : scores) sum += (score = std::exp(score - peak));
                        for (uint64_t d = 0; d < D; ++d) {
                            double expected = 0.0;
                            for (uint64_t j = 0; j < scores.size(); ++j) expected += scores[j] / sum * sample(0, offsets[row] + j, h, d);
                            EXPECT_NEAR(__half2float(actual[(qt * HQ + h) * D + d]), expected, 0.06);
                        }
                    }
                }
            }
        });
}

class CustomLayerRaggedExpressionMixed : public ::testing::TestWithParam<bool> {};

// GetParam(): the query is ragged and K/V dense (output ragged on q's partition), else the reverse (output dense).
TEST_P(CustomLayerRaggedExpressionMixed, DenseBesideRaggedSavedB2B7MatchesCpuReference) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device required";
    const bool raggedQuery = GetParam();
    saveLoadRun(
        raggedQuery ? "custom_ragged_mixed_rq" : "custom_ragged_mixed_rkv",
        [raggedQuery](Api::Network& network) {
            Api::CustomLayer::MixedTensorMap inputs;
            if (raggedQuery) {
                inputs.emplace("q", Api::RaggedNetworkInput::Builder().network(network).name("q").valuesDataType(DataType::FP16)
                                        .offsetsDataType(DataType::UINT32).trailingDimensions({HQ, D}).maxValuesPerRow(MQ).build());
                inputs.emplace("k", *Api::NetworkInput::Builder().network(network).name("k").dataType(DataType::FP16)
                                         .dimensions({MKV, HKV, D}).build().getFeatureOutput());
                inputs.emplace("v", *Api::NetworkInput::Builder().network(network).name("v").dataType(DataType::FP16)
                                         .dimensions({MKV, HKV, D}).build().getFeatureOutput());
            } else {
                const auto k = Api::RaggedNetworkInput::Builder().network(network).name("k").valuesDataType(DataType::FP16)
                                   .offsetsDataType(DataType::UINT64).trailingDimensions({HKV, D}).maxValuesPerRow(MKV).build();
                inputs.emplace("q", *Api::NetworkInput::Builder().network(network).name("q").dataType(DataType::FP16)
                                         .dimensions({MQ, HQ, D}).build().getFeatureOutput());
                inputs.emplace("k", k);
                inputs.emplace("v", Api::RaggedNetworkInput::Builder().network(network).name("v").valuesDataType(DataType::FP16)
                                        .trailingDimensions({HKV, D}).partition(k).build());
            }
            Api::CustomLayer custom =
                Api::CustomLayer::Builder()
                    .network(network)
                    .raggedExpression([raggedQuery](const Api::RaggedBuildInputs& in) {
                        if (raggedQuery)
                            return Api::RaggedBuildOutputs{{"out", RaggedExpression::scaledDotProductAttention(
                                                                       in.ragged("q"), in.input("k"), in.input("v"), D, fp16Attention())}};
                        return Api::RaggedBuildOutputs{{"out", RaggedExpression::scaledDotProductAttention(
                                                                   in.input("q"), in.ragged("k"), in.ragged("v"), fp16Attention())}};
                    })
                    .raggedExpressionInputs(inputs)
                    .build();
            if (raggedQuery) {
                (void)Api::RaggedNetworkOutput::Builder().network(network).name("out").inputTensor(custom.getRaggedOutput("out")).build();
            } else {
                EXPECT_EQ(custom.getOutput("out").getDimensions(), (std::vector<uint64_t>{MQ, HQ, D}));
                (void)Api::NetworkOutput::Builder().network(network).name("out").inputTensor(custom.getOutput("out"))
                    .dataType(DataType::FP16).build();
            }
        },
        [raggedQuery](Api::Network& loaded, uint32_t b) {
            const auto inputs = loaded.getExternalRaggedNetworkInputs();
            auto placed = loaded.place(b, true);
            ASSERT_NE(placed, nullptr);
            Batch batch;
            if (raggedQuery) {
                batch.insert("q", raggedAttentionValues(b, externalRaggedInput(inputs, "q"), MQ, HQ, 0, rowOffsets(b, true)));
                batch.insert("k", halfValues({b, MKV, HKV, D}, b * MKV, 1));
                batch.insert("v", halfValues({b, MKV, HKV, D}, b * MKV, 2));
            } else {
                const auto kvOffsets = rowOffsets(b, false);
                batch.insert("q", halfValues({b, MQ, HQ, D}, b * MQ, 0));
                batch.insert("k", raggedAttentionValues(b, externalRaggedInput(inputs, "k"), MKV, HKV, 1, kvOffsets));
                batch.insert("v", raggedAttentionValues(b, externalRaggedInput(inputs, "v"), MKV, HKV, 2, kvOffsets));
            }
            batch.setValidExampleCount(b);
            auto outputs = placed->inferLogical(std::move(batch));
            if (raggedQuery) {
                ASSERT_TRUE(std::holds_alternative<Impl::RaggedTensor>(outputs.at("out")));
                expectAttention(std::get<Impl::RaggedTensor>(outputs.at("out")).getValues(), b, true, false);
            } else {
                ASSERT_TRUE(std::holds_alternative<Impl::Tensor>(outputs.at("out")));
                const auto& out = std::get<Impl::Tensor>(outputs.at("out"));
                ASSERT_EQ(out.getDimensions(), (std::vector<uint64_t>{b, MQ, HQ, D}));
                expectAttention(out, b, false, true);
            }
        });
}

INSTANTIATE_TEST_SUITE_P(QueryOrKeyValueRagged, CustomLayerRaggedExpressionMixed, ::testing::Bool());

namespace {
struct Gradients {
    std::vector<double> dq, dk, dv;
};

// d(sum of 2 * out^2 / 2) = the MSE loss against zero labels: dOut = 2 * out (as FP16).
Gradients cpuGradients(uint32_t b) {
    const auto qo = rowOffsets(b, true), ko = rowOffsets(b, false);
    Gradients r;
    r.dq.assign(b * MQ * HQ * D, 0.0);
    r.dk.assign(b * MKV * HKV * D, 0.0);
    r.dv.assign(b * MKV * HKV * D, 0.0);
    for (uint32_t row = 0; row < b; ++row)
        for (uint64_t qi = qo[row]; qi < qo[row + 1]; ++qi)
            for (uint64_t h = 0; h < HQ; ++h) {
                const uint64_t kh = h / (HQ / HKV);
                std::vector<double> p;
                for (uint64_t ki = ko[row]; ki < ko[row + 1]; ++ki) {
                    double dot = 0.0;
                    for (uint64_t d = 0; d < D; ++d) dot += static_cast<double>(sample(0, qi, h, d)) * sample(1, ki, kh, d);
                    p.push_back(dot * kScale);
                }
                const double peak = *std::max_element(p.begin(), p.end());
                double sum = 0.0;
                for (double& s : p) sum += (s = std::exp(s - peak));
                for (double& s : p) s /= sum;
                std::vector<double> dy(D), dp(p.size());
                for (uint64_t d = 0; d < D; ++d) {
                    double y = 0.0;
                    for (size_t j = 0; j < p.size(); ++j) y += p[j] * sample(2, ko[row] + j, kh, d);
                    dy[d] = 2.0 * __half2float(__float2half(static_cast<float>(y)));
                }
                double mean = 0.0;
                for (size_t j = 0; j < p.size(); ++j) {
                    const uint64_t ki = ko[row] + j;
                    for (uint64_t d = 0; d < D; ++d) {
                        dp[j] += dy[d] * sample(2, ki, kh, d);
                        r.dv[(ki * HKV + kh) * D + d] += p[j] * dy[d];
                    }
                    mean += p[j] * dp[j];
                }
                for (size_t j = 0; j < p.size(); ++j) {
                    const uint64_t ki = ko[row] + j;
                    const double ds = p[j] * (dp[j] - mean) * kScale;
                    for (uint64_t d = 0; d < D; ++d) {
                        r.dq[(qi * HQ + h) * D + d] += ds * sample(1, ki, kh, d);
                        r.dk[(ki * HKV + kh) * D + d] += ds * sample(0, qi, h, d);
                    }
                }
            }
    return r;
}

std::vector<float> readHalf(const Impl::Tensor& source) {
    Impl::Tensor host = source.clone(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU));
    Impl::Tensor gpu = source;
    Stream stream = Stream::getNextDownloadStream(source.getPlacement().getDeviceNum());
    host.copyFromAsync(gpu, stream);
    stream.synchronize();
    std::vector<float> values(host.getTotalNumElements());
    for (size_t i = 0; i < values.size(); ++i) values[i] = __half2float(host.getMemPtr<half>()[i]);
    return values;
}

void compareGradient(const std::vector<float>& gpu, const std::vector<double>& expected, uint64_t active, const char* what) {
    ASSERT_GE(gpu.size(), active);
    const float lossScale = Impl::Loss::getLossScalingFactor();
    bool nonzero = false;
    for (uint64_t i = 0; i < active; ++i) {
        SCOPED_TRACE(::testing::Message() << what << " index=" << i);
        ASSERT_TRUE(std::isfinite(gpu[i]));
        EXPECT_NEAR(gpu[i] / lossScale, expected[i], .009 + std::abs(expected[i]) * .20);
        nonzero |= std::abs(expected[i]) > 1e-5;
    }
    EXPECT_TRUE(nonzero) << what << " must exercise nonzero gradients";
}

Impl::DynamicExpression mseLoss() {
    auto p = Expression::input("predictions", DataType::FP16, DataType::FP32);
    auto y = Expression::input("labels", DataType::FP16, DataType::FP32);
    auto diff = p - y;
    return Impl::DynamicExpression::fromExpressionDefinition(
        Impl::ExpressionDefinition::fromOutputs(Expression::outputs({{"loss", (diff * diff).withOutputDType(DataType::FP16)}})));
}
}  // namespace

TEST(CustomLayerRaggedExpression, CrossAttentionGradientsSavedB2B7MatchCpuReference) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device required";
    const auto archive = archivePath("custom_ragged_attention_backward");
    std::filesystem::remove_all(archive);
    {
        Api::Network network("custom_ragged_attention_backward");
        const auto q = Api::RaggedNetworkInput::Builder().network(network).name("q").valuesDataType(DataType::FP16)
                           .offsetsDataType(DataType::UINT32).trailingDimensions({HQ, D}).maxValuesPerRow(MQ).build();
        const auto k = Api::RaggedNetworkInput::Builder().network(network).name("k").valuesDataType(DataType::FP16)
                           .offsetsDataType(DataType::UINT64).trailingDimensions({HKV, D}).maxValuesPerRow(MKV).build();
        const auto v = Api::RaggedNetworkInput::Builder().network(network).name("v").valuesDataType(DataType::FP16)
                           .trailingDimensions({HKV, D}).partition(k).build();
        const auto labels = Api::RaggedNetworkInput::Builder().network(network).name("labels").valuesDataType(DataType::FP16)
                                .trailingDimensions({HQ, D}).partition(q).build();
        const auto qr = Api::GradientRivet::Builder().network(network).tensor(q.getValues()).build();
        const auto kr = Api::GradientRivet::Builder().network(network).tensor(k.getValues()).build();
        const auto vr = Api::GradientRivet::Builder().network(network).tensor(v.getValues()).build();
        Api::CustomLayer custom =
            Api::CustomLayer::Builder()
                .network(network)
                .raggedExpression([](const Api::RaggedBuildInputs& in) {
                    return Api::RaggedBuildOutputs{
                        {"out", RaggedExpression::scaledDotProductAttention(in.ragged("q"), in.ragged("k"), in.ragged("v"), fp16Attention())}};
                })
                .raggedExpressionInputs({{"q", q.withValues(qr.getFeatureOutput().value())},
                                         {"k", k.withValues(kr.getFeatureOutput().value())},
                                         {"v", v.withValues(vr.getFeatureOutput().value())}})
                .build();
        (void)Api::RaggedCustomLoss::Builder().network(network).predictions(custom.getRaggedOutput("out")).labels(labels)
            .lossExpression(mseLoss()).build();
        for (uint32_t i = 0; i < network.getNumLayers(); ++i)
            if (auto loss = std::dynamic_pointer_cast<Api::RaggedCustomLoss>(network.getLayer(i))) {
                (void)Api::NetworkOutput::Builder().network(network).name("raw_loss")
                    .inputTensor(loss->getRaggedRawLoss().getValues()).dataType(DataType::FP16).build();
                break;
            }
        network.save(archive.string(), true);
    }
    for (uint32_t b : {2u, 7u}) {
        SCOPED_TRACE(::testing::Message() << "B=" << b);
        Api::Network loaded("custom_ragged_attention_backward");
        ASSERT_NO_THROW(loaded.load(archive.string()));
        const auto custom = findCustomLayer(loaded);
        ASSERT_NE(custom, nullptr);
        const auto inputs = loaded.getExternalRaggedNetworkInputs();
        const Api::RaggedTensor q = externalRaggedInput(inputs, "q");
        const Api::RaggedTensor k = externalRaggedInput(inputs, "k");
        const Api::RaggedTensor v = externalRaggedInput(inputs, "v");
        const Api::RaggedTensor labels = externalRaggedInput(inputs, "labels");
        auto placed = loaded.place(b, false);
        ASSERT_NE(placed, nullptr);
        auto physical =
            std::dynamic_pointer_cast<Impl::CustomLayer>(placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(custom->getId()));
        ASSERT_NE(physical, nullptr);

        const auto qOffsets = rowOffsets(b, true), kvOffsets = rowOffsets(b, false);
        Batch batch;
        batch.insert("q", raggedAttentionValues(b, q, MQ, HQ, 0, qOffsets));
        batch.insert("k", raggedAttentionValues(b, k, MKV, HKV, 1, kvOffsets));
        batch.insert("v", raggedAttentionValues(b, v, MKV, HKV, 2, kvOffsets));
        Impl::Tensor zeros = cpuTensor(DataType::FP16, {b * MQ, HQ, D});
        for (uint64_t i = 0; i < b * MQ * HQ * D; ++i)
            zeros.getMemPtr<half>()[i] = i < qOffsets.back() * HQ * D ? __float2half(0.f)
                                                                      : __float2half(std::numeric_limits<float>::quiet_NaN());
        batch.insert("labels", Impl::RaggedTensor(zeros, partitionRuntime(b, labels, qOffsets)));
        batch.setValidExampleCount(b);
        std::map<std::string, Impl::Tensor> outputs;
        std::map<std::string, Event> ready;
        placed->submitBatch(0, batch, outputs, ready, false).synchronize();
        placed->synchronize();
        ASSERT_TRUE(outputs.contains("raw_loss"));

        // Physical ports: the feature inputs by name (k, q, v), then the row-partition offsets.
        const auto& errors = physical->getErrorOutputs();
        ASSERT_GE(errors.size(), 3u);
        for (unsigned port = 0; port < 3; ++port) ASSERT_TRUE(errors[port].has_value()) << "port=" << port;
        const Gradients expected = cpuGradients(b);
        compareGradient(readHalf(*errors[1]), expected.dq, qOffsets.back() * HQ * D, "dQ");
        compareGradient(readHalf(*errors[0]), expected.dk, kvOffsets.back() * HKV * D, "dK");
        compareGradient(readHalf(*errors[2]), expected.dv, kvOffsets.back() * HKV * D, "dV");
    }
    std::filesystem::remove_all(archive);
}

TEST(CustomLayerRaggedExpression, DenseOutputFromRaggedOnlyInputsTakesBFromThePartition) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device required";
    constexpr uint64_t M = 5, F = 3;
    saveLoadRun(
        "custom_ragged_segment_sum",
        [](Api::Network& network) {
            const auto x = Api::RaggedNetworkInput::Builder().network(network).name("x").valuesDataType(DataType::FP32)
                               .offsetsDataType(DataType::UINT32).trailingDimensions({F}).maxValuesPerRow(M).build();
            Api::CustomLayer custom = Api::CustomLayer::Builder()
                                          .network(network)
                                          .raggedExpression([](const Api::RaggedBuildInputs& in) {
                                              const RaggedExpression& x = in.ragged("x");
                                              return Api::RaggedBuildOutputs{
                                                  {"sum", x.segment_sum()},
                                                  {"doubled", x.mapValues([](const Expression& v) { return v * 2.0; })}};
                                          })
                                          .raggedExpressionInputs({{"x", x}})
                                          .build();
            EXPECT_EQ(custom.getOutput("sum").getDimensions(), (std::vector<uint64_t>{F}));
            EXPECT_TRUE(custom.getRaggedOutput("doubled").sharesPartitionWith(x));
            (void)Api::NetworkOutput::Builder().network(network).name("sum").inputTensor(custom.getOutput("sum"))
                .dataType(DataType::FP32).build();
            (void)Api::RaggedNetworkOutput::Builder().network(network).name("doubled")
                .inputTensor(custom.getRaggedOutput("doubled")).build();
        },
        [](Api::Network& loaded, uint32_t b) {
            const Api::RaggedTensor x = externalRaggedInput(loaded.getExternalRaggedNetworkInputs(), "x");
            auto placed = loaded.place(b, true);
            ASSERT_NE(placed, nullptr);
            const auto offsets = rowOffsets(b, true);
            Impl::Tensor values = cpuTensor(DataType::FP32, {b * M, F});
            for (uint64_t t = 0; t < b * M; ++t)
                for (uint64_t f = 0; f < F; ++f)
                    values.getMemPtr<float>()[t * F + f] =
                        t < offsets.back() ? 0.25f * static_cast<float>(t + 1) + static_cast<float>(f) : std::numeric_limits<float>::quiet_NaN();
            Batch batch;
            batch.insert("x", Impl::RaggedTensor(values, partitionRuntime(b, x, offsets)));
            batch.setValidExampleCount(b);
            auto outputs = placed->inferLogical(std::move(batch));
            ASSERT_TRUE(std::holds_alternative<Impl::Tensor>(outputs.at("sum")));
            const auto& sum = std::get<Impl::Tensor>(outputs.at("sum"));
            ASSERT_EQ(sum.getDimensions(), (std::vector<uint64_t>{b, F}));
            const auto& doubled = std::get<Impl::RaggedTensor>(outputs.at("doubled"));
            for (uint32_t row = 0; row < b; ++row) {
                for (uint64_t f = 0; f < F; ++f) {
                    double expected = 0.0;
                    for (uint64_t t = offsets[row]; t < offsets[row + 1]; ++t) expected += 0.25 * static_cast<double>(t + 1) + f;
                    EXPECT_NEAR(sum.getMemPtr<float>()[row * F + f], expected, 1e-4) << "row=" << row << " f=" << f;
                }
            }
            for (uint64_t t = 0; t < offsets.back(); ++t)
                for (uint64_t f = 0; f < F; ++f)
                    EXPECT_FLOAT_EQ(doubled.getValues().getMemPtr<float>()[t * F + f], 2.0f * values.getMemPtr<float>()[t * F + f]);
        });
}

TEST(CustomLayerRaggedExpression, EachApplicationKeepsItsOwnPartitions) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device required";
    Api::Network network("custom_ragged_two_applications");
    auto input = [&](const char* name, uint64_t m) {
        return Api::RaggedNetworkInput::Builder().network(network).name(name).valuesDataType(DataType::FP16)
            .offsetsDataType(DataType::UINT32).trailingDimensions({HQ, D}).maxValuesPerRow(m).build();
    };
    const auto first = input("first", MQ);
    const auto second = input("second", MQ);
    Api::CustomLayer custom = Api::CustomLayer::Builder()
                                  .network(network)
                                  .raggedExpression([](const Api::RaggedBuildInputs& in) {
                                      const RaggedExpression& x = in.ragged("x");
                                      return Api::RaggedBuildOutputs{{"out", RaggedExpression::scaledDotProductAttention(x, x, x, fp16Attention())}};
                                  })
                                  .raggedExpressionInputs({{"x", first}})
                                  .raggedExpressionInputs({{"x", second}})
                                  .build();
    EXPECT_EQ(custom.getRaggedOutput("out", 0).getRowPartitionToken(), first.getRowPartitionToken());
    EXPECT_EQ(custom.getRaggedOutput("out", 1).getRowPartitionToken(), second.getRowPartitionToken());
    (void)Api::RaggedNetworkOutput::Builder().network(network).name("out0").inputTensor(custom.getRaggedOutput("out", 0)).build();
    (void)Api::RaggedNetworkOutput::Builder().network(network).name("out1").inputTensor(custom.getRaggedOutput("out", 1)).build();
    ASSERT_NE(network.place(3, true), nullptr);

    // Applications must agree on which inputs share a partition.
    Api::Network mismatched("custom_ragged_mismatched_applications");
    const auto a = Api::RaggedNetworkInput::Builder().network(mismatched).name("a").valuesDataType(DataType::FP16)
                       .offsetsDataType(DataType::UINT32).trailingDimensions({HQ, D}).maxValuesPerRow(MQ).build();
    const auto b = Api::RaggedNetworkInput::Builder().network(mismatched).name("b").valuesDataType(DataType::FP16)
                       .offsetsDataType(DataType::UINT32).trailingDimensions({HQ, D}).maxValuesPerRow(MQ).build();
    const auto shared = Api::RaggedNetworkInput::Builder().network(mismatched).name("shared").valuesDataType(DataType::FP16)
                            .trailingDimensions({HQ, D}).partition(a).build();
    EXPECT_THROW((void)Api::CustomLayer::Builder()
                     .network(mismatched)
                     .raggedExpression([](const Api::RaggedBuildInputs& in) {
                         return Api::RaggedBuildOutputs{{"out", RaggedExpression::scaledDotProductAttention(
                                                                    in.ragged("a"), in.ragged("b"), in.ragged("b"), fp16Attention())}};
                     })
                     .raggedExpressionInputs({{"a", a}, {"b", b}})
                     .raggedExpressionInputs({{"a", a}, {"b", shared}})
                     .build(),
                 std::invalid_argument);
}

TEST(CustomLayerRaggedExpression, ABuildThatDependsOnBOtherThanThroughItsInputsIsRefused) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device required";
    Api::Network network("custom_ragged_refusals");
    const auto x = Api::RaggedNetworkInput::Builder().network(network).name("x").valuesDataType(DataType::FP32)
                       .offsetsDataType(DataType::UINT32).trailingDimensions({4}).maxValuesPerRow(5).build();
    auto expectRefusal = [&](Api::RaggedBuildFn build, const std::string& expected) {
        try {
            (void)Api::CustomLayer::Builder().network(network).raggedExpression(std::move(build)).raggedExpressionInputs({{"x", x}}).build();
            ADD_FAILURE() << "expected a refusal mentioning: " << expected;
        } catch (const std::invalid_argument& error) {
            EXPECT_NE(std::string(error.what()).find(expected), std::string::npos) << error.what();
        }
    };
    // A constant made from the batch size.
    expectRefusal(
        [](const Api::RaggedBuildInputs& in) {
            const RaggedExpression& x = in.ragged("x");
            const double batch = static_cast<double>(x.getBatchSize());
            return Api::RaggedBuildOutputs{{"y", x.mapValues([batch](const Expression& v) { return v * batch; })}};
        },
        "does not scale with the batch size");
    // A ragged output on a partition that is none of the inputs'.
    expectRefusal(
        [](const Api::RaggedBuildInputs& in) {
            const RaggedExpression& x = in.ragged("x");
            RaggedExpression other(Expression::input("x"), Expression::input("elsewhere", std::nullopt, DataType::UINT32),
                                   x.getDescriptor());
            return Api::RaggedBuildOutputs{{"y", other}};
        },
        "not on the row partition of any input");
    // A ragged input read as dense.
    expectRefusal([](const Api::RaggedBuildInputs& in) { return Api::RaggedBuildOutputs{{"y", in.input("x")}}; },
                  "is ragged; read it with ragged()");
}

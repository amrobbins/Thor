#include "DeepLearning/Api/Data/Batch.h"
#include "DeepLearning/Api/Layers/Learning/ScaledDotProductAttention.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkOutput.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "gtest/gtest.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace {
namespace Api = Thor;
namespace Impl = ThorImplementation;
using DataType = Impl::DataType;

constexpr uint64_t kMaxQueryRows = 4;
constexpr uint64_t kMaxKvRows = 6;
constexpr uint64_t kQueryHeads = 4;
constexpr uint64_t kKvHeads = 2;
constexpr uint64_t kHeadDim = 32;
constexpr float kDropoutProbability = 0.5f;
constexpr int64_t kSeed = 371223;
constexpr int64_t kOffset = 29;

std::filesystem::path archivePath() {
    return std::filesystem::temp_directory_path() /
        ("thor_sdpa_dropout_" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
}

std::vector<uint64_t> rowOffsets(uint32_t b, bool query) {
    std::vector<uint64_t> result(b + 1, 0);
    for (uint32_t row = 0; row < b; ++row) {
        const uint64_t n = query ? (2 + row % 2) : (3 + row % 3);
        result[row + 1] = result[row] + n;
    }
    return result;
}

Impl::Tensor offsetsTensor(const std::vector<uint64_t>& offsets, DataType type) {
    Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    Impl::Tensor result(cpu, Impl::TensorDescriptor(type, {static_cast<uint64_t>(offsets.size())}));
    for (size_t i = 0; i < offsets.size(); ++i) {
        if (type == DataType::UINT32) result.getMemPtr<uint32_t>()[i] = static_cast<uint32_t>(offsets[i]);
        else result.getMemPtr<uint64_t>()[i] = offsets[i];
    }
    return result;
}

Impl::Tensor values(uint32_t b, uint64_t m, uint64_t heads,
                      const std::vector<uint64_t>& offsets, int which) {
    Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    Impl::Tensor result(cpu, Impl::TensorDescriptor(DataType::FP16, {b * m, heads, kHeadDim}));
    half* ptr = result.getMemPtr<half>();
    for (uint64_t token = 0; token < b * m; ++token)
        for (uint64_t head = 0; head < heads; ++head)
            for (uint64_t dim = 0; dim < kHeadDim; ++dim) {
                const uint64_t i = (token * heads + head) * kHeadDim + dim;
                const float sample = .023f * static_cast<float>((token * 13 + head * 7 + dim * 5 + which * 3) % 37)
                    + .017f * static_cast<float>((token * 3 + dim + which) % 9) - .29f;
                ptr[i] = token < offsets.back() ? __float2half(sample)
                    : __float2half(std::numeric_limits<float>::quiet_NaN());
            }
    return result;
}

Batch makeBatch(uint32_t b, const Api::RaggedTensor& q,
                  const Api::RaggedTensor& kv, const Api::RaggedTensor& v) {
    const auto qo = rowOffsets(b, true);
    const auto ko = rowOffsets(b, false);
    Impl::RowPartitionRuntime qp(offsetsTensor(qo, DataType::UINT32),
                                 q.getDescriptorForPlacement(b).getRowPartition());
    Impl::RowPartitionRuntime kp(offsetsTensor(ko, DataType::UINT64),
                                 kv.getDescriptorForPlacement(b).getRowPartition());
    qp.setHostOffsets(qo);
    kp.setHostOffsets(ko);
    Batch batch;
    batch.insert("q", Impl::RaggedTensor(values(b, kMaxQueryRows, kQueryHeads, qo, 0), qp));
    batch.insert("kv", Impl::RaggedTensor(values(b, kMaxKvRows, kKvHeads, ko, 1), kp));
    batch.insert("v", Impl::RaggedTensor(values(b, kMaxKvRows, kKvHeads, ko, 2), kp));
    batch.setValidExampleCount(b);
    return batch;
}

std::shared_ptr<Api::ScaledDotProductAttention> findLayer(Api::Network& net) {
    for (uint32_t i = 0; i < net.getNumLayers(); ++i)
        if (auto found = std::dynamic_pointer_cast<Api::ScaledDotProductAttention>(net.getLayer(i)))
            return found;
    return {};
}

void saveArchive(const std::filesystem::path& path) {
    Api::Network net("sdpa_neutral_dropout");
    const auto q = Api::RaggedNetworkInput::Builder().network(net).name("q")
        .valuesDataType(DataType::FP16).offsetsDataType(DataType::UINT32)
        .trailingDimensions({kQueryHeads, kHeadDim}).maxValuesPerRow(kMaxQueryRows).build();
    const auto kv = Api::RaggedNetworkInput::Builder().network(net).name("kv")
        .valuesDataType(DataType::FP16).offsetsDataType(DataType::UINT64)
        .trailingDimensions({kKvHeads, kHeadDim}).maxValuesPerRow(kMaxKvRows).build();
    const auto v = Api::RaggedNetworkInput::Builder().network(net).name("v")
        .valuesDataType(DataType::FP16).trailingDimensions({kKvHeads, kHeadDim}).partition(kv).build();
    auto attention = Api::ScaledDotProductAttention::Builder().network(net)
        .queryInput(q).keyInput(kv).valueInput(v)
        .computeDataType(DataType::FP32).dropout(kDropoutProbability, kSeed, kOffset).build();
    ASSERT_TRUE(attention.getRaggedFeatureOutput().has_value());
    ASSERT_TRUE(attention.getRaggedFeatureOutput()->sharesPartitionWith(q));
    (void)Api::RaggedNetworkOutput::Builder().network(net).name("out")
        .inputTensor(*attention.getRaggedFeatureOutput()).build();
    net.save(path.string(), true);
}

struct Instance {
    std::unique_ptr<Api::Network> network;
    std::shared_ptr<Api::PlacedNetwork> placed;
    std::shared_ptr<Api::ScaledDotProductAttention> attention;
    nlohmann::json originalArchitecture;
};

Instance loadArchive(const std::filesystem::path& archive, uint32_t b) {
    Instance result;
    result.network = std::make_unique<Api::Network>("sdpa_neutral_dropout");
    result.network->load(archive.string());
    result.attention = findLayer(*result.network);
    if (!result.attention) throw std::runtime_error("Missing reloaded dropout SDPA");
    result.originalArchitecture = result.network->architectureJson();
    result.placed = result.network->place(b, true);
    return result;
}

std::vector<float> runForward(Instance& instance, uint32_t b) {
    const auto& sdpa = *instance.attention;
    auto outputs = instance.placed->inferLogical(makeBatch(
        b, *sdpa.getQueryRaggedInput(), *sdpa.getKeyRaggedInput(), *sdpa.getValueRaggedInput()));
    if (!outputs.contains("out") || !std::holds_alternative<Impl::RaggedTensor>(outputs.at("out")))
        throw std::runtime_error("Expected ragged SDPA output");
    const Impl::RaggedTensor& output = std::get<Impl::RaggedTensor>(outputs.at("out"));
    if (output.getValues().getDimensions() != std::vector<uint64_t>{b * kMaxQueryRows, kQueryHeads, kHeadDim})
        throw std::runtime_error("Incorrect packed output capacity");
    if (!output.getHostOffsetsIfAvailable().has_value() ||
        output.getHostOffsetsIfAvailable().value() != rowOffsets(b, true))
        throw std::runtime_error("Incorrect output Q partition");
    const uint64_t active = rowOffsets(b, true).back() * kQueryHeads * kHeadDim;
    const half* ptr = output.getValues().getMemPtr<half>();
    std::vector<float> result(active);
    for (uint64_t i = 0; i < active; ++i) {
        result[i] = __half2float(ptr[i]);
        if (!std::isfinite(result[i])) throw std::runtime_error("Nonfinite active dropout output");
    }
    return result;
}

} // namespace

TEST(SdpaLogicalRaggedDropout, SavedConfigurationContainsOnlyInitialSeedOffsetNotRuntimePlacement) {
    const auto path = archivePath();
    std::filesystem::remove_all(path);
    saveArchive(path);
    Api::Network loaded("sdpa_neutral_dropout");
    loaded.load(path.string());
    auto sdpa = findLayer(loaded);
    ASSERT_NE(sdpa, nullptr);
    const auto arch = sdpa->architectureJson();
    EXPECT_EQ(arch.at("version"), "1.0.0");
    EXPECT_FLOAT_EQ(arch.at("dropout_probability").get<float>(), kDropoutProbability);
    EXPECT_EQ(arch.at("dropout_seed").get<int64_t>(), kSeed);
    EXPECT_EQ(arch.at("dropout_offset").get<int64_t>(), kOffset);
    for (const char* forbidden : {"batch_size", "max_total_values", "physical_offsets",
                                  "runtime_dropout_offset", "dropout_counter", "dropout_state"})
        EXPECT_FALSE(arch.contains(forbidden)) << forbidden;
    ASSERT_TRUE(sdpa->getQueryRaggedInput().has_value());
    ASSERT_TRUE(sdpa->getKeyRaggedInput().has_value());
    EXPECT_FALSE(sdpa->getQueryRaggedInput()->sharesPartitionWith(*sdpa->getKeyRaggedInput()));
    std::filesystem::remove_all(path);
}

TEST(SdpaLogicalRaggedDropout, SavedB2B7FreshInstancesReplayAndAdvanceIndependently) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        GTEST_SKIP() << "CUDA device required for real SDPA dropout replay";
    const auto archive = archivePath();
    std::filesystem::remove_all(archive);
    saveArchive(archive);
    for (uint32_t b : {2u, 7u}) {
        SCOPED_TRACE(::testing::Message() << "B=" << b);
        auto first = loadArchive(archive, b);
        const auto a0 = runForward(first, b);
        const auto a1 = runForward(first, b);
        // A fresh, independently stamped network must start at the *saved*
        // initial dropout offset, unaffected by another instance's forwards.
        auto second = loadArchive(archive, b);
        const auto b0 = runForward(second, b);
        const auto b1 = runForward(second, b);
        ASSERT_EQ(a0.size(), b0.size());
        ASSERT_EQ(a1.size(), b1.size());
        EXPECT_EQ(a0, b0) << "fresh instance must replay configured seed/offset";
        EXPECT_EQ(a1, b1) << "independent instances must advance identically";
        // With many nonempty query/key rows and p=0.5, the first and second
        // masks must not be accidentally the same due to a frozen offset.
        EXPECT_NE(a0, a1) << "dropout offset must advance on each actual forward";
        EXPECT_EQ(first.network->architectureJson(), first.originalArchitecture);
        EXPECT_EQ(second.network->architectureJson(), second.originalArchitecture);
        auto record = first.attention->architectureJson();
        EXPECT_EQ(record.at("dropout_offset").get<int64_t>(), kOffset)
            << "runtime advance must not rewrite the saved artifact";
    }
    std::filesystem::remove_all(archive);
}

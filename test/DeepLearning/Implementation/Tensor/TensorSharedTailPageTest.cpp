#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/GpuTailPageAllocation.h"
#include "Utilities/Common/Stream.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <cstdint>
#include <optional>
#include <vector>

using namespace ThorImplementation;

namespace {

constexpr uint64_t MiB = 1ULL << 20;

bool gpuAvailable() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

const TensorPlacement gpu0(TensorPlacement::MemDevices::GPU, 0);

uint64_t freeGpuBytes() {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    EXPECT_EQ(cudaMemGetInfo(&free_bytes, &total_bytes), cudaSuccess);
    return static_cast<uint64_t>(free_bytes);
}

}  // namespace

TEST(TensorSharedTailPage, PaddingSpillsOnlyPastAWholePage) {
    const uint64_t page = 2 * MiB;
    EXPECT_TRUE(gpuPaddingSpillsIntoNewPage(page, page + 128, page));
    EXPECT_TRUE(gpuPaddingSpillsIntoNewPage(8 * page, 8 * page + 128, page));
    EXPECT_TRUE(gpuPaddingSpillsIntoNewPage(page - 64, page + 64, page));
    EXPECT_FALSE(gpuPaddingSpillsIntoNewPage(page - 128, page, page)) << "the padding fills the last page exactly";
    EXPECT_FALSE(gpuPaddingSpillsIntoNewPage(3 * MiB, 3 * MiB + 128, page)) << "fits in the last page's slack";
    EXPECT_FALSE(gpuPaddingSpillsIntoNewPage(MiB, MiB + 128, page)) << "under a page: cudaMalloc's shared pages";
    EXPECT_FALSE(gpuPaddingSpillsIntoNewPage(page, page + 128, 0)) << "no virtual memory support";
}

TEST(TensorSharedTailPage, OnlyPageFillingTensorsMapTheSharedTailPage) {
    if (!gpuAvailable())
        GTEST_SKIP() << "requires CUDA";
    if (gpuTailPageGranularity(0) != 2 * MiB)
        GTEST_SKIP() << "GPU 0 has no 2 MiB virtual memory pages";

    const Tensor pageFilling(gpu0, TensorDescriptor(DataType::FP32, {(2 * MiB) / 4}));
    const Tensor oneShort(gpu0, TensorDescriptor(DataType::FP32, {(2 * MiB) / 4 - 32}));
    const Tensor small(gpu0, TensorDescriptor(DataType::FP32, {1024}));
    const Tensor slack(gpu0, TensorDescriptor(DataType::UINT8, {3 * MiB}));
    EXPECT_TRUE(pageFilling.paddingUsesSharedTailPage());
    EXPECT_FALSE(oneShort.paddingUsesSharedTailPage()) << "its padding fits in its own page";
    EXPECT_FALSE(small.paddingUsesSharedTailPage());
    EXPECT_FALSE(slack.paddingUsesSharedTailPage());

    const Tensor handle = Tensor::startOfAllocation(pageFilling, TensorDescriptor(DataType::UINT8, {16}));
    EXPECT_TRUE(handle.paddingUsesSharedTailPage());
}

TEST(TensorSharedTailPage, DataRoundTripsAndPaddingWritesTouchNoOtherTensor) {
    if (!gpuAvailable())
        GTEST_SKIP() << "requires CUDA";
    if (gpuTailPageGranularity(0) == 0)
        GTEST_SKIP() << "GPU 0 has no virtual memory support";
    const uint64_t elements = (16 * MiB) / 4;
    Tensor a(gpu0, TensorDescriptor(DataType::FP32, {elements}));
    Tensor b(gpu0, TensorDescriptor(DataType::FP32, {elements}));
    ASSERT_TRUE(a.paddingUsesSharedTailPage());
    ASSERT_TRUE(b.paddingUsesSharedTailPage());

    std::vector<float> host_a(elements), host_b(elements);
    for (uint64_t i = 0; i < elements; ++i) {
        host_a[i] = static_cast<float>(i % 1000) * 0.5f;
        host_b[i] = -static_cast<float>(i % 777);
    }
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    Stream stream(0);
    const cudaStream_t s = stream.getStream();
    ASSERT_EQ(cudaMemcpyAsync(a.getMemPtr<void>(), host_a.data(), 16 * MiB, cudaMemcpyHostToDevice, s), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(b.getMemPtr<void>(), host_b.data(), 16 * MiB, cudaMemcpyHostToDevice, s), cudaSuccess);

    // Both tensors' 128 bytes of padding are the same shared page: writing one's padding, and reading either's, is
    // allowed, and leaves every tensor's data alone.
    ASSERT_EQ(cudaMemsetAsync(static_cast<uint8_t*>(a.getMemPtr<void>()) + 16 * MiB, 0xFF, 128, s), cudaSuccess);
    std::vector<uint8_t> padding(128);
    ASSERT_EQ(cudaMemcpyAsync(padding.data(),
                              static_cast<uint8_t*>(b.getMemPtr<void>()) + 16 * MiB,
                              128,
                              cudaMemcpyDeviceToHost,
                              s),
              cudaSuccess);
    stream.synchronize();

    std::vector<float> back_a(elements), back_b(elements);
    ASSERT_EQ(cudaMemcpyAsync(back_a.data(), a.getMemPtr<void>(), 16 * MiB, cudaMemcpyDeviceToHost, s), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(back_b.data(), b.getMemPtr<void>(), 16 * MiB, cudaMemcpyDeviceToHost, s), cudaSuccess);
    stream.synchronize();
    EXPECT_EQ(back_a, host_a);
    EXPECT_EQ(back_b, host_b);
}

// The point of the tail page: a 16 MiB tensor costs 16 MiB, not cudaMalloc's 18 MiB. It reads the GPU's free memory,
// which anything else on the GPU changes, so run_thor_tests_parallel.sh runs it alone.
TEST(TensorSharedTailPage, PageFillingTensorsCostOnlyTheirOwnPages) {
    if (!gpuAvailable())
        GTEST_SKIP() << "requires CUDA";
    if (gpuTailPageGranularity(0) == 0)
        GTEST_SKIP() << "GPU 0 has no virtual memory support";
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    // Make sure the shared tail page already exists, so it is not counted below.
    std::optional<Tensor> warm(Tensor(gpu0, TensorDescriptor(DataType::FP32, {(2 * MiB) / 4})));
    warm.reset();

    constexpr int count = 8;
    const uint64_t before = freeGpuBytes();
    std::vector<Tensor> tensors;
    for (int i = 0; i < count; ++i)
        tensors.emplace_back(gpu0, TensorDescriptor(DataType::FP32, {(16 * MiB) / 4}));
    const uint64_t after = freeGpuBytes();
    for (const Tensor& tensor : tensors)
        EXPECT_TRUE(tensor.paddingUsesSharedTailPage());

    const uint64_t used = before - after;
    EXPECT_GE(used, count * 16 * MiB);
    EXPECT_LT(used, count * 16 * MiB + 2 * MiB) << "cudaMalloc would have used " << count * 18 << " MiB";

    tensors.clear();
    EXPECT_GE(freeGpuBytes() + 2 * MiB, before) << "freeing returns the pages";
}

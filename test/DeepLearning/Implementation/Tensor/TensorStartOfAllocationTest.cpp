#include "DeepLearning/Implementation/Tensor/Tensor.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <cstring>
#include <optional>
#include <stdexcept>

using namespace ThorImplementation;

namespace {

bool gpuAvailable() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);

}  // namespace

TEST(TensorStartOfAllocation, IsADistinctTensorAtTheStartOfTheAllocation) {
    if (!gpuAvailable())
        GTEST_SKIP() << "Tensor allocation test requires CUDA";
    const Tensor allocation(cpuPlacement, TensorDescriptor(DataType::UINT8, {4096}));
    const Tensor handle = Tensor::startOfAllocation(allocation, TensorDescriptor(DataType::FP32, {32, 32}));

    EXPECT_EQ(handle.getMemPtr<void>(), allocation.getMemPtr<void>());
    EXPECT_EQ(handle.getDataType(), DataType::FP32);
    EXPECT_EQ(handle.getDimensions(), (std::vector<uint64_t>{32, 32}));
    EXPECT_EQ(handle.getPlacement(), allocation.getPlacement());
    EXPECT_NE(handle.getTensorId(), allocation.getTensorId());
    EXPECT_TRUE(handle.sharesMemoryWith(allocation));
    EXPECT_TRUE(allocation.sharesMemoryWith(handle));

    const Tensor second = Tensor::startOfAllocation(handle, TensorDescriptor(DataType::FP16, {100}));
    EXPECT_TRUE(second.sharesMemoryWith(allocation)) << "a handle of a handle names the real allocation";
    EXPECT_TRUE(second.sharesMemoryWith(handle));
    EXPECT_NE(second.getTensorId(), handle.getTensorId());

    const Tensor other(cpuPlacement, TensorDescriptor(DataType::UINT8, {4096}));
    EXPECT_FALSE(handle.sharesMemoryWith(other));
}

TEST(TensorStartOfAllocation, RefusesATensorLargerThanTheAllocation) {
    if (!gpuAvailable())
        GTEST_SKIP() << "Tensor allocation test requires CUDA";
    const Tensor allocation(cpuPlacement, TensorDescriptor(DataType::UINT8, {4096}));
    EXPECT_NO_THROW((void)Tensor::startOfAllocation(allocation, TensorDescriptor(DataType::FP32, {1024})));
    EXPECT_THROW((void)Tensor::startOfAllocation(allocation, TensorDescriptor(DataType::FP32, {1025})), std::runtime_error)
        << "the allocation's 128 bytes of padding must stay past the tensor's end";
}

TEST(TensorStartOfAllocation, KeepsTheAllocationAlive) {
    if (!gpuAvailable())
        GTEST_SKIP() << "Tensor allocation test requires CUDA";
    std::optional<Tensor> allocation(Tensor(cpuPlacement, TensorDescriptor(DataType::UINT8, {256})));
    Tensor handle = Tensor::startOfAllocation(allocation.value(), TensorDescriptor(DataType::UINT32, {64}));
    allocation.reset();

    auto* words = handle.getMemPtr<uint32_t>();
    for (uint32_t i = 0; i < 64; ++i)
        words[i] = i * 7u;
    uint32_t sum = 0;
    for (uint32_t i = 0; i < 64; ++i)
        sum += words[i];
    EXPECT_EQ(sum, 7u * (63u * 64u / 2u));
}

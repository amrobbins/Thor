#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/ScopedGpu.h"

#include "gtest/gtest.h"

#include <cuda_runtime.h>

#include <thread>

namespace Impl = ThorImplementation;

namespace {

int cudaCurrentDevice() {
    int device = -1;
    EXPECT_EQ(cudaGetDevice(&device), cudaSuccess);
    return device;
}

int visibleGpuCount() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return count;
}

}  // namespace

TEST(ScopedGpuCurrentDeviceCache, ClosedOutsideAScopeAndAsksCuda) {
    ASSERT_FALSE(ScopedGpuCurrentDeviceCache::isOpenOnThisThread());
    EXPECT_EQ(ScopedGpu::currentDevice(), cudaCurrentDevice());
}

TEST(ScopedGpuCurrentDeviceCache, NestsAndClosesWithTheOutermostScope) {
    const int device = cudaCurrentDevice();
    {
        ScopedGpuCurrentDeviceCache outer;
        EXPECT_TRUE(ScopedGpuCurrentDeviceCache::isOpenOnThisThread());
        EXPECT_EQ(ScopedGpu::currentDevice(), device);
        {
            ScopedGpuCurrentDeviceCache inner;
            {
                ScopedGpu scopedGpu(device);
                EXPECT_EQ(ScopedGpu::currentDevice(), device);
            }
            EXPECT_EQ(ScopedGpu::currentDevice(), device);
        }
        EXPECT_TRUE(ScopedGpuCurrentDeviceCache::isOpenOnThisThread());
        EXPECT_EQ(cudaCurrentDevice(), device);
    }
    EXPECT_FALSE(ScopedGpuCurrentDeviceCache::isOpenOnThisThread());
    EXPECT_EQ(ScopedGpu::currentDevice(), device);
}

TEST(ScopedGpuCurrentDeviceCache, BelongsToTheThreadThatOpenedIt) {
    ScopedGpuCurrentDeviceCache cache;
    (void)ScopedGpu::currentDevice();
    bool openOnOtherThread = true;
    int otherThreadCurrentDevice = -1;
    int otherThreadCudaDevice = -2;
    std::thread other([&]() {
        openOnOtherThread = ScopedGpuCurrentDeviceCache::isOpenOnThisThread();
        otherThreadCurrentDevice = ScopedGpu::currentDevice();
        (void)cudaGetDevice(&otherThreadCudaDevice);
    });
    other.join();
    EXPECT_FALSE(openOnOtherThread);
    EXPECT_EQ(otherThreadCurrentDevice, otherThreadCudaDevice);
    EXPECT_TRUE(ScopedGpuCurrentDeviceCache::isOpenOnThisThread());
}

TEST(ScopedGpuCurrentDeviceCache, AFailedSetLeavesTheDeviceAndForgetsTheCache) {
    const int device = cudaCurrentDevice();
    ScopedGpuCurrentDeviceCache cache;
    EXPECT_EQ(ScopedGpu::currentDevice(), device);
    EXPECT_NE(ScopedGpu::setCurrentDevice(visibleGpuCount() + 1000), cudaSuccess);
    (void)cudaGetLastError();
    EXPECT_EQ(cudaCurrentDevice(), device);
    EXPECT_EQ(ScopedGpu::currentDevice(), device);
}

TEST(ScopedGpuCurrentDeviceCache, TwoGpusScopedGpuAndThorsOwnSwitchesRestoreTheCallersDevice) {
    if (visibleGpuCount() < 2)
        GTEST_SKIP() << "needs two GPUs";

    const int originalDevice = cudaCurrentDevice();
    ASSERT_EQ(ScopedGpu::setCurrentDevice(0), cudaSuccess);
    {
        ScopedGpuCurrentDeviceCache cache;
        EXPECT_EQ(ScopedGpu::currentDevice(), 0);
        {
            ScopedGpu onGpu1(1);
            EXPECT_EQ(cudaCurrentDevice(), 1);
            EXPECT_EQ(ScopedGpu::currentDevice(), 1);
            {
                ScopedGpu backOnGpu0(0);
                EXPECT_EQ(cudaCurrentDevice(), 0);
                EXPECT_EQ(ScopedGpu::currentDevice(), 0);
            }
            EXPECT_EQ(cudaCurrentDevice(), 1);
            EXPECT_EQ(ScopedGpu::currentDevice(), 1);
        }
        EXPECT_EQ(cudaCurrentDevice(), 0);
        EXPECT_EQ(ScopedGpu::currentDevice(), 0);

        // Tensor allocation and free and Event destruction on another GPU switch devices directly and back.
        {
            Impl::Tensor onGpu1(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::GPU, 1),
                                Impl::TensorDescriptor(Impl::DataType::FP32, {1024}));
            EXPECT_EQ(cudaCurrentDevice(), 0);
            EXPECT_EQ(ScopedGpu::currentDevice(), 0);
            Event eventOnGpu1(1, /*enableTiming=*/false);
        }
        EXPECT_EQ(cudaCurrentDevice(), 0);
        EXPECT_EQ(ScopedGpu::currentDevice(), 0);

        // A change the cache cannot see is picked up again once a failed set forgets it.
        ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
        EXPECT_NE(ScopedGpu::setCurrentDevice(visibleGpuCount() + 1000), cudaSuccess);
        (void)cudaGetLastError();
        EXPECT_EQ(ScopedGpu::currentDevice(), 1);
        ASSERT_EQ(ScopedGpu::setCurrentDevice(0), cudaSuccess);
        EXPECT_EQ(ScopedGpu::currentDevice(), 0);
    }
    ASSERT_EQ(cudaSetDevice(originalDevice), cudaSuccess);
}

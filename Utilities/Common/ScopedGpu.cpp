#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "DeepLearning/Implementation/ThorError.h"

namespace {

// Per host thread, like CUDA's current device itself.
thread_local int currentDeviceCacheDepth = 0;
thread_local int cachedCurrentDevice = -1;  // -1: not known yet

// The number of devices this process can see is fixed once CUDA has initialized (CUDA_VISIBLE_DEVICES is read then).
// A failed first query throws and is retried on the next call.
int visibleDeviceCount() {
    static const int count = [] {
        int numGpus = 0;
        CUDA_CHECK(cudaGetDeviceCount(&numGpus));
        return numGpus;
    }();
    return count;
}

}  // namespace

int ScopedGpu::currentDevice() {
    if (currentDeviceCacheDepth > 0 && cachedCurrentDevice >= 0)
        return cachedCurrentDevice;

    int device = -1;
    CUDA_CHECK(cudaGetDevice(&device));
    if (currentDeviceCacheDepth > 0)
        cachedCurrentDevice = device;
    return device;
}

cudaError_t ScopedGpu::setCurrentDevice(int deviceNum) noexcept {
    const cudaError_t status = cudaSetDevice(deviceNum);
    cachedCurrentDevice = (status == cudaSuccess && currentDeviceCacheDepth > 0) ? deviceNum : -1;
    return status;
}

void ScopedGpu::noteCurrentDevice(int deviceNum) noexcept {
    cachedCurrentDevice = currentDeviceCacheDepth > 0 ? deviceNum : -1;
}

int ScopedGpu::swapActiveDevice(int newDeviceNum) {
    THOR_THROW_IF_FALSE(newDeviceNum < visibleDeviceCount());

    const int previousGpuNum = currentDevice();
    if (newDeviceNum != previousGpuNum) {
        CUDA_CHECK(setCurrentDevice(newDeviceNum));
    }

    return previousGpuNum;
}

ScopedGpuCurrentDeviceCache::ScopedGpuCurrentDeviceCache() noexcept { ++currentDeviceCacheDepth; }

ScopedGpuCurrentDeviceCache::~ScopedGpuCurrentDeviceCache() {
    if (--currentDeviceCacheDepth == 0)
        cachedCurrentDevice = -1;
}

bool ScopedGpuCurrentDeviceCache::isOpenOnThisThread() noexcept { return currentDeviceCacheDepth > 0; }

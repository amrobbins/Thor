#pragma once


#include "cuda.h"
#include "cuda_runtime.h"

class ScopedGpu {
   public:
    ScopedGpu(int gpuNum) { setGpuNum(gpuNum); }

    ScopedGpu() = delete;
    ScopedGpu(const ScopedGpu&) = delete;
    ScopedGpu& operator=(const ScopedGpu&) = delete;

    virtual ~ScopedGpu() {
        if (gpuNum != previousGpuNum)
            swapActiveDevice(previousGpuNum);
    }

    // The calling thread's current CUDA device. While a ScopedGpuCurrentDeviceCache is open on this thread it comes from
    // the thread's cache (asking CUDA only the first time); otherwise from cudaGetDevice.
    static int currentDevice();

    // cudaSetDevice, keeping this thread's cache in step: on success the cache holds deviceNum, on failure it is
    // forgotten. Thor changes the current device only through this, or reports a cuCtxSetCurrent through
    // noteCurrentDevice, so that an open cache stays right.
    [[nodiscard]] static cudaError_t setCurrentDevice(int deviceNum) noexcept;

    // Call after cuCtxSetCurrent made deviceNum's context current on this thread.
    static void noteCurrentDevice(int deviceNum) noexcept;

   private:
    int gpuNum;
    int previousGpuNum;

    void setGpuNum(int gpuNum) {
        this->gpuNum = gpuNum;
        previousGpuNum = swapActiveDevice(gpuNum);
    }

    static int swapActiveDevice(int newDeviceNum);
};

// While one of these is open on a thread, ScopedGpu remembers that thread's current CUDA device instead of asking CUDA
// on every construction. CUDA's current device belongs to the host thread, so only code running on this thread can
// change it: another thread setting its own device leaves this one alone. Thor's own changes go through
// ScopedGpu::setCurrentDevice and ScopedGpu::noteCurrentDevice, which keep the cache right. Code that is not Thor's
// (a user callback, another library calling cudaSetDevice) must not run on the thread while one is open, so open it
// only around Thor's own work: PlacedNetwork::submitBatch opens one for each batch it submits. Nests; the cache is
// dropped when the outermost one closes.
class ScopedGpuCurrentDeviceCache {
   public:
    ScopedGpuCurrentDeviceCache() noexcept;
    ~ScopedGpuCurrentDeviceCache();

    ScopedGpuCurrentDeviceCache(const ScopedGpuCurrentDeviceCache&) = delete;
    ScopedGpuCurrentDeviceCache& operator=(const ScopedGpuCurrentDeviceCache&) = delete;

    // True while a cache is open on the calling thread (for tests).
    [[nodiscard]] static bool isOpenOnThisThread() noexcept;
};

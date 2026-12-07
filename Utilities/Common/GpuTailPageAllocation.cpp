#include "Utilities/Common/GpuTailPageAllocation.h"

#include "Utilities/Expression/CudaHelpers.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <map>
#include <mutex>
#include <stdexcept>
#include <string>

namespace ThorImplementation {

namespace {

std::mutex& tailPageMutex() {
    static std::mutex mutex;
    return mutex;
}

CUmemAllocationProp devicePinnedProperties(int gpu_num) {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = gpu_num;
    return prop;
}

// Under tailPageMutex. 0 when the GPU has no virtual memory support.
uint64_t granularityLocked(int gpu_num) {
    static std::map<int, uint64_t> granularity_by_gpu;
    const auto found = granularity_by_gpu.find(gpu_num);
    if (found != granularity_by_gpu.end())
        return found->second;

    // The driver API is not initialized until something initializes it: a tensor allocated (or this asked) before any
    // CUDA runtime call in the process would otherwise fail with CUDA_ERROR_NOT_INITIALIZED. cuInit is idempotent.
    CU_CHECK(cuInit(0));
    CUdevice device = 0;
    CU_CHECK(cuDeviceGet(&device, gpu_num));
    int supported = 0;
    CU_CHECK(cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));
    uint64_t granularity = 0;
    if (supported != 0) {
        const CUmemAllocationProp prop = devicePinnedProperties(gpu_num);
        size_t bytes = 0;
        CU_CHECK(cuMemGetAllocationGranularity(&bytes, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        granularity = static_cast<uint64_t>(bytes);
    }
    granularity_by_gpu.emplace(gpu_num, granularity);
    return granularity;
}

// Under tailPageMutex. The GPU's shared tail page, made on first use and kept for the process: every tensor that maps
// it holds undefined padding bytes there, so they may all share it.
CUmemGenericAllocationHandle tailPageLocked(int gpu_num, uint64_t granularity) {
    static std::map<int, CUmemGenericAllocationHandle> tail_by_gpu;
    const auto found = tail_by_gpu.find(gpu_num);
    if (found != tail_by_gpu.end())
        return found->second;
    const CUmemAllocationProp prop = devicePinnedProperties(gpu_num);
    CUmemGenericAllocationHandle handle = 0;
    CU_CHECK(cuMemCreate(&handle, granularity, &prop, 0));
    tail_by_gpu.emplace(gpu_num, handle);
    return handle;
}

}  // namespace

uint64_t gpuTailPageGranularity(int gpu_num) {
    std::lock_guard<std::mutex> lock(tailPageMutex());
    return granularityLocked(gpu_num);
}

bool gpuPaddingSpillsIntoNewPage(uint64_t data_bytes, uint64_t padded_bytes, uint64_t granularity) {
    if (granularity == 0 || data_bytes == 0 || padded_bytes <= data_bytes)
        return false;
    const uint64_t data_pages = (data_bytes + granularity - 1) / granularity;
    const uint64_t padded_pages = (padded_bytes + granularity - 1) / granularity;
    return padded_pages > data_pages;
}

GpuTailPageAllocation allocateWithSharedTailPage(int gpu_num, uint64_t data_bytes) {
    std::lock_guard<std::mutex> lock(tailPageMutex());
    const uint64_t granularity = granularityLocked(gpu_num);
    if (granularity == 0)
        throw std::runtime_error("allocateWithSharedTailPage: GPU " + std::to_string(gpu_num) +
                                 " has no virtual memory support.");
    const CUmemGenericAllocationHandle tail = tailPageLocked(gpu_num, granularity);

    GpuTailPageAllocation allocation;
    allocation.gpuNum = gpu_num;
    allocation.dataBytes = (data_bytes + granularity - 1) / granularity * granularity;
    allocation.reservedBytes = allocation.dataBytes + granularity;

    auto& driver = CudaDriverApi::instance();
    CUdeviceptr base = 0;
    CU_CHECK(cuMemAddressReserve(&base, allocation.reservedBytes, granularity, 0, 0));

    // Undo whatever was done if a later step fails.
    CUmemGenericAllocationHandle handle = 0;
    bool data_mapped = false;
    bool tail_mapped = false;
    auto undo = [&]() {
        if (tail_mapped)
            (void)driver.cuMemUnmap(base + allocation.dataBytes, granularity);
        if (data_mapped)
            (void)driver.cuMemUnmap(base, allocation.dataBytes);
        if (handle != 0)
            (void)driver.cuMemRelease(handle);
        (void)driver.cuMemAddressFree(base, allocation.reservedBytes);
    };
    try {
        const CUmemAllocationProp prop = devicePinnedProperties(gpu_num);
        CU_CHECK(cuMemCreate(&handle, allocation.dataBytes, &prop, 0));
        CU_CHECK(cuMemMap(base, allocation.dataBytes, 0, handle, 0));
        data_mapped = true;
        CU_CHECK(cuMemMap(base + allocation.dataBytes, granularity, 0, tail, 0));
        tail_mapped = true;
        CUmemAccessDesc access{};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = gpu_num;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CU_CHECK(cuMemSetAccess(base, allocation.reservedBytes, &access, 1));
    } catch (...) {
        undo();
        throw;
    }
    allocation.address = reinterpret_cast<void*>(base);
    allocation.handle = static_cast<unsigned long long>(handle);
    return allocation;
}

unsigned long long gpuSharedTailPageHandle(int gpu_num) {
    std::lock_guard<std::mutex> lock(tailPageMutex());
    const uint64_t granularity = granularityLocked(gpu_num);
    if (granularity == 0)
        throw std::runtime_error("gpuSharedTailPageHandle: GPU " + std::to_string(gpu_num) +
                                 " has no virtual memory support.");
    return static_cast<unsigned long long>(tailPageLocked(gpu_num, granularity));
}

void releaseSharedTailPageAllocation(const GpuTailPageAllocation& allocation) {
    if (allocation.address == nullptr)
        return;
    // cudaFree waits for the device before freeing; so does this, so queued work never reads unmapped memory.
    CUDA_CHECK(cudaDeviceSynchronize());
    const CUdeviceptr base = reinterpret_cast<CUdeviceptr>(allocation.address);
    CU_CHECK(cuMemUnmap(base, allocation.reservedBytes));
    CU_CHECK(cuMemRelease(static_cast<CUmemGenericAllocationHandle>(allocation.handle)));
    CU_CHECK(cuMemAddressFree(base, allocation.reservedBytes));
}

}  // namespace ThorImplementation

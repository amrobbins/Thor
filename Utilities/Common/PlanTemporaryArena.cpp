#include "Utilities/Common/PlanTemporaryArena.h"
#include "Utilities/Common/ScopedGpu.h"

#include "Utilities/Common/GpuMemoryDiagnostics.h"
#include "Utilities/Common/GpuTailPageAllocation.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CudaHelpers.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>

namespace ThorImplementation {

namespace {

constexpr uint64_t kSegmentAlignmentBytes = 256;
// Thor's tensor contract: 128 readable bytes past every tensor's end (Tensor.cpp).
constexpr uint64_t kTensorEndPaddingBytes = 128;

uint64_t roundUp(uint64_t value, uint64_t multiple) { return (value + multiple - 1) / multiple * multiple; }

std::mutex& arenaRegistryMutex() {
    static std::mutex mutex;
    return mutex;
}

std::map<uint64_t, std::weak_ptr<PlanTemporaryArena>>& arenaRegistry() {
    static std::map<uint64_t, std::weak_ptr<PlanTemporaryArena>> registry;
    return registry;
}

thread_local ScopedPlanTemporaries* innermostScope = nullptr;

}  // namespace

std::shared_ptr<PlanTemporaryArena> PlanTemporaryArena::forStream(const Stream& stream) {
    const uint64_t id = stream.getId();
    const int gpu_num = stream.getGpuNum();
    if (gpuTailPageGranularity(gpu_num) == 0)
        return nullptr;  // No virtual memory support: plans keep private temporaries.

    std::lock_guard<std::mutex> lock(arenaRegistryMutex());
    std::weak_ptr<PlanTemporaryArena>& entry = arenaRegistry()[id];
    std::shared_ptr<PlanTemporaryArena> arena = entry.lock();
    if (arena == nullptr) {
        arena = std::shared_ptr<PlanTemporaryArena>(new PlanTemporaryArena(id, gpu_num));
        entry = arena;
    }
    return arena;
}

PlanTemporaryArena::PlanTemporaryArena(uint64_t stream_id, int gpu_num)
    : stream_id(stream_id), gpu_num(gpu_num), granularity(gpuTailPageGranularity(gpu_num)) {
    // Reserve as much address space as the GPU has memory: no plan's temporaries can need more, and address space
    // costs nothing until pages are mapped onto it.
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, gpu_num));
    // One page more than the GPU's memory: the shared tail page follows the mapped pages.
    reserved_bytes = roundUp(static_cast<uint64_t>(properties.totalGlobalMem), granularity) + granularity;
    CUdeviceptr base = 0;
    CU_CHECK(cuMemAddressReserve(&base, reserved_bytes, granularity, 0, 0));
    reserved_base = static_cast<unsigned long long>(base);
}

PlanTemporaryArena::~PlanTemporaryArena() {
    auto& driver = CudaDriverApi::instance();
    const CUdeviceptr base = static_cast<CUdeviceptr>(reserved_base);
    if (mapped_bytes != 0) {
        // Like cudaFree: queued work may still use the pages.
        int previous_gpu = -1;
        const bool restore = cudaGetDevice(&previous_gpu) == cudaSuccess && previous_gpu != gpu_num;
        (void)ScopedGpu::setCurrentDevice(gpu_num);
        (void)cudaDeviceSynchronize();
        if (restore)
            (void)ScopedGpu::setCurrentDevice(previous_gpu);
        (void)driver.cuMemUnmap(base + mapped_bytes, granularity);  // The shared tail page.
        uint64_t chunk_offset = 0;
        for (size_t i = 0; i < handles.size(); ++i) {
            reportGpuTensorFree(reinterpret_cast<const void*>(base + chunk_offset));
            (void)driver.cuMemUnmap(base + chunk_offset, chunk_bytes[i]);
            (void)driver.cuMemRelease(static_cast<CUmemGenericAllocationHandle>(handles[i]));
            chunk_offset += chunk_bytes[i];
        }
    }
    (void)driver.cuMemAddressFree(base, reserved_bytes);

    std::lock_guard<std::mutex> lock(arenaRegistryMutex());
    auto found = arenaRegistry().find(stream_id);
    if (found != arenaRegistry().end() && found->second.expired())
        arenaRegistry().erase(found);
}

uint64_t PlanTemporaryArena::mappedBytes() const {
    std::lock_guard<std::mutex> lock(mutex);
    return mapped_bytes;
}

bool PlanTemporaryArena::contains(const void* address) const {
    const unsigned long long value = reinterpret_cast<unsigned long long>(address);
    return value >= reserved_base && value < reserved_base + reserved_bytes;
}

void PlanTemporaryArena::ensureMapped(uint64_t bytes) {
    std::lock_guard<std::mutex> lock(mutex);
    const uint64_t needed = roundUp(bytes, granularity);
    if (needed <= mapped_bytes)
        return;
    if (needed + granularity > reserved_bytes)
        throw std::runtime_error("PlanTemporaryArena: plan temporaries need " + formatGpuMemoryBytes(needed) +
                                 ", more than GPU " + std::to_string(gpu_num) + " has.");

    const uint64_t growth = needed - mapped_bytes;
    const CUdeviceptr base = static_cast<CUdeviceptr>(reserved_base);
    const CUdeviceptr address = base + mapped_bytes;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = gpu_num;
    const CUmemGenericAllocationHandle tail = static_cast<CUmemGenericAllocationHandle>(gpuSharedTailPageHandle(gpu_num));
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = gpu_num;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    auto& driver = CudaDriverApi::instance();
    if (mapped_bytes != 0) {
        // The shared tail page sits where the new pages go. Queued kernels may read the last segment's padding on it,
        // so let them finish before it moves (growth happens only while stamping).
        int previous_gpu = -1;
        CUDA_CHECK(cudaGetDevice(&previous_gpu));
        CUDA_CHECK(ScopedGpu::setCurrentDevice(gpu_num));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(ScopedGpu::setCurrentDevice(previous_gpu));
        CU_CHECK(cuMemUnmap(address, granularity));
    }

    CUmemGenericAllocationHandle handle = 0;
    bool data_mapped = false;
    bool tail_mapped = false;
    try {
        CU_CHECK(cuMemCreate(&handle, growth, &prop, 0));
        CU_CHECK(cuMemMap(address, growth, 0, handle, 0));
        data_mapped = true;
        CU_CHECK(cuMemMap(address + growth, granularity, 0, tail, 0));
        tail_mapped = true;
        CU_CHECK(cuMemSetAccess(address, growth + granularity, &access, 1));
    } catch (...) {
        if (tail_mapped)
            (void)driver.cuMemUnmap(address + growth, granularity);
        if (data_mapped)
            (void)driver.cuMemUnmap(address, growth);
        if (handle != 0)
            (void)driver.cuMemRelease(handle);
        // Put the tail page back after the pages that stay.
        if (mapped_bytes != 0 && driver.cuMemMap(address, granularity, 0, tail, 0) == CUDA_SUCCESS)
            (void)driver.cuMemSetAccess(address, granularity, &access, 1);
        throw;
    }
    handles.push_back(static_cast<unsigned long long>(handle));
    chunk_bytes.push_back(growth);
    mapped_bytes = needed;

    // Census (THOR_MEMORY_DIAGNOSTICS): the pages are held for every plan on the stream, not by the plan that grew them.
    ScopedGpuAllocationContext label("plan_temporaries");
    reportGpuTensorAllocation(gpu_num, reinterpret_cast<const void*>(address), growth, "uint8", {growth});
}

ScopedPlanTemporaries::ScopedPlanTemporaries() : previous(innermostScope) {
    // A nested scope packs after its enclosing scope's temporaries, whose plan may still be stamping.
    if (previous != nullptr)
        cursor_by_stream_id = previous->cursor_by_stream_id;
    innermostScope = this;
}

ScopedPlanTemporaries::~ScopedPlanTemporaries() {
    innermostScope = previous;
    if (previous == nullptr)
        return;
    for (const auto& [stream_id, cursor] : cursor_by_stream_id) {
        auto found = std::find_if(previous->cursor_by_stream_id.begin(),
                                  previous->cursor_by_stream_id.end(),
                                  [&](const auto& entry) { return entry.first == stream_id; });
        if (found == previous->cursor_by_stream_id.end())
            previous->cursor_by_stream_id.emplace_back(stream_id, cursor);
        else
            found->second = std::max(found->second, cursor);
    }
}

ScopedPlanTemporaries* ScopedPlanTemporaries::active() { return innermostScope; }

std::shared_ptr<PlanTemporaryArena> ScopedPlanTemporaries::reserve(const Stream& stream, uint64_t bytes, uint64_t& offset) {
    std::shared_ptr<PlanTemporaryArena> arena = PlanTemporaryArena::forStream(stream);
    if (arena == nullptr)
        return nullptr;
    const uint64_t stream_id = stream.getId();
    auto found = std::find_if(cursor_by_stream_id.begin(), cursor_by_stream_id.end(), [&](const auto& entry) {
        return entry.first == stream_id;
    });
    if (found == cursor_by_stream_id.end()) {
        cursor_by_stream_id.emplace_back(stream_id, 0);
        found = std::prev(cursor_by_stream_id.end());
    }
    const uint64_t start = roundUp(found->second, kSegmentAlignmentBytes);
    // Only the data needs the arena's own pages: padding past the last mapped page lies on the shared tail page.
    arena->ensureMapped(start + bytes);
    found->second = start + bytes + kTensorEndPaddingBytes;
    offset = start;
    return arena;
}

uint64_t ScopedPlanTemporaries::packedBytes() const {
    uint64_t total = 0;
    for (const auto& [stream_id, cursor] : cursor_by_stream_id) {
        (void)stream_id;
        total += cursor;
    }
    return total;
}

}  // namespace ThorImplementation

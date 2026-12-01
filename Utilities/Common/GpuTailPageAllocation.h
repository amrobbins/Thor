#pragma once

#include <cstdint>

namespace ThorImplementation {

// Every Thor tensor carries 128 bytes of end padding (kernels, cuDNN's included, read past a tensor's end). cudaMalloc
// hands out large allocations in whole 2 MiB pages, so a tensor whose size fills its pages exactly (any power-of-two
// tensor of 2 MiB or more) would take a whole extra page for those 128 bytes.
//
// Such a tensor is allocated through CUDA's virtual memory API instead: its own physical pages, then one 2 MiB tail
// page shared by every such tensor on the GPU, mapped right after them. Padding holds undefined bytes, so sharing it is
// safe; the data pages are ordinary device memory, read and written at the same speed as cudaMalloc's.
struct GpuTailPageAllocation {
    void* address = nullptr;
    uint64_t dataBytes = 0;      // the tensor's own pages
    uint64_t reservedBytes = 0;  // its pages and the shared tail page
    unsigned long long handle = 0;
    int gpuNum = -1;
};

// The page size of `gpu_num`'s device allocations, or 0 when the GPU has no virtual memory support (then tensors stay
// on cudaMalloc).
uint64_t gpuTailPageGranularity(int gpu_num);

// Whether `padded_bytes` would take more pages of `granularity` bytes than `data_bytes` alone. With 128 bytes of
// padding that is only a tensor within 128 bytes below a whole number of pages (at least nearly a page): smaller ones
// share cudaMalloc's pages.
bool gpuPaddingSpillsIntoNewPage(uint64_t data_bytes, uint64_t padded_bytes, uint64_t granularity);

// Allocates `data_bytes` (rounded up to whole pages) on `gpu_num`, followed by the GPU's shared tail page. Throws on
// failure, with nothing left allocated.
GpuTailPageAllocation allocateWithSharedTailPage(int gpu_num, uint64_t data_bytes);

// Waits for the GPU (as cudaFree does), then unmaps and frees.
void releaseSharedTailPageAllocation(const GpuTailPageAllocation& allocation);

// The physical handle (a CUmemGenericAllocationHandle) of `gpu_num`'s shared tail page, made on first use and kept for
// the process, for other virtual-memory owners that map it after their own pages (PlanTemporaryArena). Requires
// virtual memory support (gpuTailPageGranularity != 0).
unsigned long long gpuSharedTailPageHandle(int gpu_num);

}  // namespace ThorImplementation

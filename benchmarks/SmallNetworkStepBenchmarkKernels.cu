// Kernels for SmallNetworkStepBenchmark.cpp: a gate that holds a stream for a set time (so the host can queue many
// batches behind it and the GPU then runs them back to back, with no host in the way), and an empty kernel for the
// launch floor.

#include <cuda_runtime.h>

#include <cstdint>

namespace {

__device__ __forceinline__ uint64_t globalTimerNs() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Every thread holds for holdNs from its own start (see launchSmallNetworkGateKernel).
__global__ void smallNetworkGateKernel(uint64_t holdNs) {
    const uint64_t start = globalTimerNs();
    while (globalTimerNs() - start < holdNs) {
    }
}

__global__ void smallNetworkEmptyKernel() {}

}  // namespace

// A block of 1024 threads a multiprocessor of the current device, every thread holding: the GPU is at work through the
// hold, and all the blocks start together, so the hold is holdNs. (More blocks than the GPU runs at once would hold again
// for the ones that waited.) No memory is touched: the cache is as the work before the gate left it.
//
// The gate was one thread once, the GPU idle beside it for the tens of milliseconds a hold takes. What was queued behind
// it was then the GPU's first work after idle, and about one measurement in three that lasted past 250 us held a pause
// there: one gap of 130 to 600 us, starting 230 to 290 us (less often 360 to 460) after the gate's end, whatever the
// kernels. Not the host (the same with every core kept busy); never under nsys. With the GPU at work through the hold:
// none in 180 measurements (RTX 5090, thor_loss_step_benchmark at 4096 x 4096;
// plans/Thor_Reducer_Fusion_Log8_2026-12-25.md, sections 16 to 20).
cudaError_t launchSmallNetworkGateKernel(cudaStream_t stream, uint64_t holdNs) {
    int device = 0, multiprocessors = 0;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    status = cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device);
    if (status != cudaSuccess) return status;
    smallNetworkGateKernel<<<multiprocessors, 1024, 0, stream>>>(holdNs);
    return cudaGetLastError();
}

cudaError_t launchSmallNetworkEmptyKernel(cudaStream_t stream) {
    smallNetworkEmptyKernel<<<1, 32, 0, stream>>>();
    return cudaGetLastError();
}

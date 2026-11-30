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

__global__ void smallNetworkGateKernel(uint64_t holdNs) {
    if (threadIdx.x != 0) return;
    const uint64_t start = globalTimerNs();
    while (globalTimerNs() - start < holdNs) {
    }
}

__global__ void smallNetworkEmptyKernel() {}

}  // namespace

cudaError_t launchSmallNetworkGateKernel(cudaStream_t stream, uint64_t holdNs) {
    smallNetworkGateKernel<<<1, 32, 0, stream>>>(holdNs);
    return cudaGetLastError();
}

cudaError_t launchSmallNetworkEmptyKernel(cudaStream_t stream) {
    smallNetworkEmptyKernel<<<1, 32, 0, stream>>>();
    return cudaGetLastError();
}

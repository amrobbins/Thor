#include "Utilities/Common/TimingContestHold.h"

#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/CudaHelpers.h"

namespace ThorImplementation {
namespace {

__device__ __forceinline__ uint64_t globalTimerNanoseconds() {
    uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    return now;
}

__global__ void holdStreamKernel(uint64_t nanoseconds) {
    const uint64_t start = globalTimerNanoseconds();
    while (globalTimerNanoseconds() - start < nanoseconds) {
        __nanosleep(1000);
    }
}

}  // namespace

void holdStreamForTimingContest(const Stream &stream, uint32_t microseconds) {
    if (microseconds == 0) {
        return;
    }
    ScopedGpu scopedGpu(stream.getGpuNum());
    holdStreamKernel<<<1, 1, 0, stream.getStream()>>>(static_cast<uint64_t>(microseconds) * 1000u);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace ThorImplementation

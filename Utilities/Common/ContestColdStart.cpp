#include "Utilities/Common/ContestColdStart.h"

#include "Utilities/Common/ScopedGpu.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <exception>
#include <stdexcept>

namespace ThorImplementation {

uint64_t ContestColdStart::bytes(int device_num) {
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, device_num) != cudaSuccess) throw std::runtime_error("Timed contest: no properties for the device.");
    return properties.l2CacheSize > 0 ? static_cast<uint64_t>(properties.l2CacheSize) : 0;
}

ContestColdStart::ContestColdStart(const TensorPlacement& placement, Stream& stream) {
    const uint64_t cache = bytes(stream.getGpuNum());
    if (cache == 0) return;
    try {
        from_.emplace(placement, TensorDescriptor(DataType::UINT8, {cache}));
        to_.emplace(placement, TensorDescriptor(DataType::UINT8, {cache}));
        from_->memsetAsync(stream, 1);
    } catch (const std::exception&) {
        from_.reset();
        to_.reset();
    }
}

void ContestColdStart::emptyCache(Stream& stream) {
    if (to_.has_value()) to_->copyFromAsync(from_.value(), stream);
    used_ = 0;
}

void ContestColdStart::useOtherMemory(uint64_t bytes, Stream& stream) {
    if (!to_.has_value()) return;
    // From the start of the buffers, which emptying the cache left longest ago.
    const uint64_t copied = std::min(bytes / 2, to_->getArraySizeInBytes() - used_);
    if (copied == 0) return;
    ScopedGpu scoped(stream.getGpuNum());
    if (cudaMemcpyAsync(static_cast<char*>(to_->getMemPtr<void>()) + used_, static_cast<const char*>(from_->getMemPtr<void>()) + used_, copied, cudaMemcpyDeviceToDevice, stream.getStream()) != cudaSuccess)
        throw std::runtime_error("Timed contest: a copy failed.");
    used_ += copied;
}

}  // namespace ThorImplementation

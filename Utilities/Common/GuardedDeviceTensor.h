#pragma once

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "DeepLearning/Implementation/Tensor/TensorSpan.h"
#include "Utilities/Common/GpuTailPageAllocation.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CudaHelpers.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace ThorImplementation {

// A device tensor with nothing mapped after its last byte, for tests and probes of how far a kernel reads past its
// operands: a read or a write past the end is a device fault, wherever the process's other allocations happen to be.
// The tensor fills whole pages, so Thor maps the GPU's shared tail page after it (GpuTailPageAllocation.h); that page is
// unmapped here while the tensor lives and mapped back before the tensor frees it. A fault leaves the context unusable,
// so a test that faults ends the process's GPU work (which is the point: it must not pass).
//
// Requires CUDA virtual memory support (supported()).
class GuardedDeviceTensor {
   public:
    static bool supported(int gpuNum) { return gpuTailPageGranularity(gpuNum) != 0; }

    // At least minElements elements of dataType, and at least 4 KiB more, on whole pages.
    GuardedDeviceTensor(DataType dataType, uint64_t minElements, int gpuNum) : gpuNum(gpuNum) {
        granularity = gpuTailPageGranularity(gpuNum);
        if (granularity == 0) {
            throw std::runtime_error("GuardedDeviceTensor needs CUDA virtual memory support.");
        }
        elementBytes = static_cast<uint64_t>(TensorDescriptor::getElementSizeInBytes(dataType));
        bytes = (minElements * elementBytes + 4096 + granularity - 1) / granularity * granularity;
        tensor = Tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, gpuNum), TensorDescriptor(dataType, {bytes / elementBytes}));
        if (!tensor.paddingUsesSharedTailPage()) {
            throw std::runtime_error("GuardedDeviceTensor: the tensor is not on pages of its own.");
        }
        // Zeroed on a Thor stream (Thor's streams are non-blocking: a default-stream memset is not ordered with them).
        Stream stream(gpuNum);
        tensor.memsetAsync(stream, 0);
        stream.synchronize();
        tail = reinterpret_cast<CUdeviceptr>(tensor.getMemPtr()) + bytes;
        CU_CHECK(cuMemUnmap(tail, granularity));
    }

    GuardedDeviceTensor(const GuardedDeviceTensor &) = delete;
    GuardedDeviceTensor &operator=(const GuardedDeviceTensor &) = delete;

    ~GuardedDeviceTensor() {
        // Map the tail page back, so the tensor frees its pages and its tail page together.
        auto &cu = CudaDriverApi::instance();
        (void)cudaDeviceSynchronize();
        const CUmemGenericAllocationHandle handle = static_cast<CUmemGenericAllocationHandle>(gpuSharedTailPageHandle(gpuNum));
        if (cu.cuMemMap(tail, granularity, 0, handle, 0) == CUDA_SUCCESS) {
            CUmemAccessDesc access{};
            access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            access.location.id = gpuNum;
            access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            (void)cu.cuMemSetAccess(tail, granularity, &access, 1);
        }
    }

    // `elements` elements whose last ends guardBytes before the unmapped page, or up to quantum - 1 bytes more, so that
    // the span starts on a multiple of quantum (a power of two: the alignment the kernels are given).
    [[nodiscard]] TensorSpan endingBefore(uint64_t elements, uint64_t guardBytes, uint64_t quantum) const {
        if (elements * elementBytes + guardBytes > bytes) {
            throw std::invalid_argument("GuardedDeviceTensor: the span does not fit.");
        }
        const uint64_t offsetBytes = (bytes - guardBytes - elements * elementBytes) / quantum * quantum;
        return TensorSpan(tensor, offsetBytes / elementBytes, elements);
    }

   private:
    int gpuNum = 0;
    uint64_t granularity = 0;
    uint64_t elementBytes = 0;
    uint64_t bytes = 0;
    CUdeviceptr tail = 0;
    Tensor tensor;
};

}  // namespace ThorImplementation

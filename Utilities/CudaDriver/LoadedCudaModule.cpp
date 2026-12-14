#include "Utilities/CudaDriver/LoadedCudaModule.h"

#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/SharedOwnership.h"
#include "Utilities/CudaDriver/CudaDrivertApi.h"
#include "Utilities/Expression/CudaHelpers.h"

#include <cuda_runtime_api.h>

#include <utility>

namespace ThorImplementation {

namespace {

constexpr const char* kResourceType = "LoadedCudaModule";

void reportRuntimeFailure(const char* operation, cudaError_t status) noexcept {
    SharedOwnership::reportCleanupFailure(kResourceType, operation, cudaGetErrorString(status));
}

}  // namespace

LoadedCudaModule LoadedCudaModule::load(const std::vector<char>& cubin, int deviceNum) {
    THOR_THROW_IF_FALSE(!cubin.empty());
    ScopedGpu scopedGpu(deviceNum);
    LoadedCudaModule loaded;
    CU_CHECK(cuModuleLoadData(&loaded.module, cubin.data()));
    loaded.deviceNum = deviceNum;
    return loaded;
}

LoadedCudaModule::LoadedCudaModule(LoadedCudaModule&& other) noexcept
    : module(std::exchange(other.module, nullptr)), deviceNum(other.deviceNum) {}

LoadedCudaModule& LoadedCudaModule::operator=(LoadedCudaModule&& other) noexcept {
    if (this != &other) {
        reset();
        module = std::exchange(other.module, nullptr);
        deviceNum = other.deviceNum;
    }
    return *this;
}

CUfunction LoadedCudaModule::function(const char* name) const {
    THOR_THROW_IF_FALSE(module != nullptr);
    CUfunction function = nullptr;
    CU_CHECK(cuModuleGetFunction(&function, module, name));
    return function;
}

void LoadedCudaModule::reset() noexcept {
    if (module == nullptr)
        return;
    const CUmodule toUnload = std::exchange(module, nullptr);

    SharedOwnership::cleanupNoThrow(kResourceType, "unload", [&]() {
        int previousDeviceNum = -1;
        const cudaError_t getDeviceStatus = cudaGetDevice(&previousDeviceNum);
        if (getDeviceStatus == cudaErrorCudartUnloading)
            return;  // Process exit: the module went with its context.
        if (getDeviceStatus != cudaSuccess) {
            reportRuntimeFailure("cudaGetDevice before cuModuleUnload", getDeviceStatus);
            return;
        }

        const bool switchDevice = previousDeviceNum != deviceNum;
        if (switchDevice) {
            const cudaError_t setDeviceStatus = ScopedGpu::setCurrentDevice(deviceNum);
            if (setDeviceStatus == cudaErrorCudartUnloading)
                return;
            if (setDeviceStatus != cudaSuccess) {
                reportRuntimeFailure("cudaSetDevice before cuModuleUnload", setDeviceStatus);
                return;
            }
        }

        // The driver API wrapper never closes libcuda, so it is callable at process exit too.
        CudaDriverApi& driver = CudaDriverApi::instance();
        const CUresult unloadStatus = driver.cuModuleUnload(toUnload);

        // Restore the caller's device even when the unload fails.
        const cudaError_t restoreStatus = switchDevice ? ScopedGpu::setCurrentDevice(previousDeviceNum) : cudaSuccess;

        // A driver already shut down (process exit) or a context already destroyed took the module with it.
        if (unloadStatus != CUDA_SUCCESS && unloadStatus != CUDA_ERROR_DEINITIALIZED &&
            unloadStatus != CUDA_ERROR_CONTEXT_IS_DESTROYED) {
            const char* description = nullptr;
            if (driver.cuGetErrorString(unloadStatus, &description) != CUDA_SUCCESS || description == nullptr)
                description = "unknown CUDA driver error";
            SharedOwnership::reportCleanupFailure(kResourceType, "cuModuleUnload", description);
        }
        if (restoreStatus != cudaSuccess && restoreStatus != cudaErrorCudartUnloading)
            reportRuntimeFailure("cudaSetDevice after cuModuleUnload", restoreStatus);
    });
}

}  // namespace ThorImplementation

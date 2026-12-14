#pragma once

#include <cuda.h>

#include <vector>

namespace ThorImplementation {

// A CUDA module Thor compiled at runtime (an NVRTC cubin), owned. A loaded module holds device memory (its code,
// constants and globals) until it is unloaded, so its owner unloads it when it goes: an evicted cache entry, a plan or
// layer torn down. Move-only: a moved-from handle owns nothing.
//
// A module belongs to the context it was loaded in, so it is unloaded with its device current. At process exit, once
// the CUDA driver has shut down, the module went with its context and nothing is reported. Any other unload failure is
// reported (SharedOwnership::reportCleanupFailure), never thrown or dropped silently.
class LoadedCudaModule {
   public:
    LoadedCudaModule() = default;

    // Loads cubin on deviceNum. A caller measuring module memory (ScopedGpuModuleLoadMeasurement) puts this and the
    // function lookups in the measured scope: lazy loading allocates at the lookup.
    [[nodiscard]] static LoadedCudaModule load(const std::vector<char>& cubin, int deviceNum);

    ~LoadedCudaModule() { reset(); }
    LoadedCudaModule(LoadedCudaModule&& other) noexcept;
    LoadedCudaModule& operator=(LoadedCudaModule&& other) noexcept;
    LoadedCudaModule(const LoadedCudaModule&) = delete;
    LoadedCudaModule& operator=(const LoadedCudaModule&) = delete;

    // The module's kernel named name; throws if it has none.
    [[nodiscard]] CUfunction function(const char* name) const;

    [[nodiscard]] CUmodule get() const { return module; }
    [[nodiscard]] explicit operator bool() const { return module != nullptr; }

    // Unloads the module now, if one is loaded.
    void reset() noexcept;

   private:
    CUmodule module = nullptr;
    int deviceNum = -1;
};

}  // namespace ThorImplementation

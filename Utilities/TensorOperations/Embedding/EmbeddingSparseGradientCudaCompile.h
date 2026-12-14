#pragma once

#include "Utilities/CudaDriver/LoadedCudaModule.h"

#include <cuda.h>

#include <string>

namespace ThorImplementation {

struct CompiledEmbeddingSparseGradientCudaKernel {
    LoadedCudaModule module;
    CUfunction function = nullptr;
};

[[nodiscard]] CompiledEmbeddingSparseGradientCudaKernel compileEmbeddingSparseGradientCudaKernel(const std::string& source,
                                                                                                 const std::string& kernelName,
                                                                                                 int deviceNum);

}  // namespace ThorImplementation

#pragma once

// PoolingKernels.cuh's text, for NVRTC. CMake embeds the file in the library at configure time
// (generated/ThorPoolingKernels.cpp, rewritten whenever it changes); PoolingKernels.cpp takes its kernels.
namespace thor::pooling {

extern const char kHeaderSource[];

}  // namespace thor::pooling

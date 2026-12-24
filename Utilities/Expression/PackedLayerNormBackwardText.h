#pragma once

// PackedLayerNormBackwardKernels.cuh's text, for NVRTC. CMake embeds the file in the library at configure time
// (generated/ThorNormBackwardKernels.cpp, rewritten whenever it changes); PackedLayerNormBackwardKernel.cpp takes its kernels.
namespace thor::normbackward {

extern const char kHeaderSource[];

}  // namespace thor::normbackward

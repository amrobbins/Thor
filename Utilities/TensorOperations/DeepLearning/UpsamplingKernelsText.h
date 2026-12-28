#pragma once

// UpsamplingKernels.cuh's text, for NVRTC. CMake embeds the file in the library at configure time
// (generated/ThorUpsamplingKernels.cpp, rewritten whenever it changes); UpsamplingKernels.cpp takes its kernels.
namespace thor::upsampling {

extern const char kHeaderSource[];

}  // namespace thor::upsampling

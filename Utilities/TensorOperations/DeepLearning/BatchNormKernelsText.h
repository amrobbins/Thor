#pragma once

// BatchNormKernels.cuh's text, for NVRTC. CMake embeds the file in the library at configure time
// (generated/ThorBatchNormKernels.cpp, rewritten whenever it changes); BatchNormKernels.cpp and
// Utilities/Expression/BatchNormEpilogueKernels.cpp take its kernels.
namespace thor::batchnorm {

extern const char kHeaderSource[];

}  // namespace thor::batchnorm

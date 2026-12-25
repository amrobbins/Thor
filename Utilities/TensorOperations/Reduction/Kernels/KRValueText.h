#pragma once

// KRValueKernels.cuh's text, for NVRTC. CMake embeds the file in the library at configure time
// (generated/ThorKRValueKernels.cpp, rewritten whenever it changes); FusableKRSum.cpp takes its kernels.
namespace thor::krvalue {

extern const char kHeaderSource[];

}  // namespace thor::krvalue

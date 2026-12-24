#pragma once

// LayerNormForwardKernels.cuh's text, for NVRTC. CMake embeds the file in the library at configure time
// (generated/ThorLayerNormForwardKernels.cpp, rewritten whenever it changes); LayerNormForward.cpp takes its kernels.
namespace thor::normforward {

extern const char kHeaderSource[];

}  // namespace thor::normforward

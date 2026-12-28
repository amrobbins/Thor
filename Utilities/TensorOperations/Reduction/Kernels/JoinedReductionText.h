#pragma once

// JoinedReductionKernels.cuh's text, for NVRTC. CMake embeds the file in the library at configure time
// (generated/ThorJoinedReductionKernels.cpp, rewritten whenever it changes); JoinedReduction.cpp takes its kernel.
namespace thor::joinedreduction {

extern const char kHeaderSource[];

}  // namespace thor::joinedreduction

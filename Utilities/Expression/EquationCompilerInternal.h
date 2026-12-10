#pragma once

// What the equation compiler's files share: EquationCompiler.cpp, EquationCompilerNvrtc.cpp, ExecutionPlanner.cpp,
// StageBuilders.cpp, and the stage families' compile functions (EquationCompiler::compileReduction and the rest, in each
// family's <Family>Stage.cpp).

#include "Utilities/Expression/Expression.h"
#include "Utilities/TensorOperations/GpuAttention/CudnnAttention.h"  // the experimental cuDNN attention switches

namespace ThorImplementation {

// The short op tag (EquationCompiler.cpp).
[[nodiscard]] const char* fusedOpTag(ExprOp op);

// Makes device_num's primary context current (EquationCompilerNvrtc.cpp).
void ensureCudaContextCurrent(int device_num);

}  // namespace ThorImplementation

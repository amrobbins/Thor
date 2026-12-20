#pragma once

#include <string>

// DeviceMath.h's text, for NVRTC. CMake embeds the header in the library at configure time
// (generated/ThorDeviceMathHeaderSource.cpp, rewritten whenever DeviceMath.h changes), and
// EquationCompiler::compileToLtoIr hands it to every JIT program under kHeaderIncludeName, so a JIT kernel
// #includes "thor/Math.h" rather than carrying its own copy of the functions.
namespace thor::math {

extern const char kHeaderSource[];
inline constexpr const char* kHeaderIncludeName = "thor/Math.h";

// The line a JIT source writes to include "thor/Math.h". The header has an include guard, so a source may write it
// more than once.
inline std::string jitInclude() { return std::string("#include \"") + kHeaderIncludeName + "\"\n"; }

}  // namespace thor::math

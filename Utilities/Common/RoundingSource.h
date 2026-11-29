#pragma once

#include <string>

// Rounding.h's text, for NVRTC. CMake embeds the header in the library at configure time
// (generated/ThorRoundingHeaderSource.cpp, rewritten whenever Rounding.h changes), and EquationCompiler::compileToLtoIr
// hands it to every JIT program under kHeaderIncludeName, so JIT kernels #include "thor/Rounding.h" and get the
// compiled kernels' rules, not copies of them.
namespace thor::rounding {

extern const char kHeaderSource[];
inline constexpr const char* kHeaderIncludeName = "thor/Rounding.h";

// The lines a JIT source writes to include "thor/Rounding.h" with only the formats it uses (Rounding.h, "Sections"):
// each format's CUDA header costs NVRTC time, so a kernel parses only what it converts. FP8 brings FP16. Writing this
// again later in a source with more formats adds their sections; with nothing selected it writes nothing.
inline std::string jitInclude(bool fp16, bool bf16, bool fp8) {
    if (!fp16 && !bf16 && !fp8)
        return {};
    std::string lines = "#define THOR_ROUNDING_SELECTED\n";
    if (fp16)
        lines += "#define THOR_ROUNDING_WITH_FP16\n";
    if (bf16)
        lines += "#define THOR_ROUNDING_WITH_BF16\n";
    if (fp8)
        lines += "#define THOR_ROUNDING_WITH_FP8\n";
    lines += "#include \"thor/Rounding.h\"\n";
    return lines;
}

}  // namespace thor::rounding

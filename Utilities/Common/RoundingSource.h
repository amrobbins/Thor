#pragma once

#include <string>
#include <vector>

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

// The kernel text of a scaled FP8 store with its amax (Rounding.h, "The scaled store and its amax"), for any JIT
// emitter that stores a tensor in FP8: the kernel's two arguments, the thread's two locals, what it does at a value it
// stores, and its publish. One tensor's: `tensor` names it in the kernel (y), and the names here are made of it, so a
// kernel that stores two FP8 tensors has two of these. The kernel includes thor/Rounding.h with FP8 (jitInclude).
//   <arguments()>                       const float* y_scale, float* y_amax         in the kernel's signature
//   <begin()>                           once, before the thread's first store and after any early return
//   <observe(v)> ... <scaled(v)>        at each FP32 value v it stores: v into the amax, then toE4m3(scaled(v))
//   <publish()>                         once, after its last store
// The launcher gives the scale's device pointer (one FP32 element, read once a thread) and the amax's (one FP32
// element, which it zeroes on the launch's stream before the launch).
struct Fp8StoreText {
    std::string tensor;

    [[nodiscard]] std::string scalePointer() const { return tensor + "_scale"; }
    [[nodiscard]] std::string amaxPointer() const { return tensor + "_amax"; }
    [[nodiscard]] std::string scaleValue() const { return tensor + "_scale_value"; }
    [[nodiscard]] std::string amaxRunning() const { return tensor + "_amax_running"; }

    [[nodiscard]] std::string arguments() const { return "const float* " + scalePointer() + ", float* " + amaxPointer(); }
    [[nodiscard]] std::string begin() const {
        return "const float " + scaleValue() + " = *" + scalePointer() + "; float " + amaxRunning() + " = 0.0f;";
    }
    [[nodiscard]] std::string observe(const std::string& value) const {
        return amaxRunning() + " = thor::rounding::amaxWith(" + amaxRunning() + ", " + value + ");";
    }
    [[nodiscard]] std::string scaled(const std::string& value) const { return "(" + value + " * " + scaleValue() + ")"; }
    [[nodiscard]] std::string publish() const { return "thor::rounding::publishAmax(" + amaxPointer() + ", " + amaxRunning() + ");"; }
};

// The kernel text of a block-scaled FP8 store (Rounding.h, "Block scales"), for any JIT emitter that stores a tensor by
// the block: a block is 32 elements along the K of the GEMM that reads the tensor; its scale is a UE8M0 byte among the
// tensor's scales, which lie in the GEMM's tiles. One tensor's: `tensor` names it in the kernel, so a kernel that stores
// a tensor scaled along both of its axes (a training step reads it as the K of two GEMMs) has two of these. The kernel
// includes thor/Rounding.h with FP8.
//   <arguments()>                        __nv_fp8_e4m3* y, unsigned char* y_scales          in the kernel's signature
//   <amax(name, values)>                 declares the float `name`: the largest magnitude of FP32 values (a block's,
//                                        or the part of one a thread holds, to be put together with the other parts')
//   <scaleOf(name, amax)>                a block's scale from its amax: declares the byte `name` and
//                                        <reciprocal(name)>, what the block's values are multiplied by
//   <storeScale(name, outer, block, paddedBlocks)>   the byte to its place: the scale of (outer index, block of K)
//   <encoded(scaled)>                    an FP32 value already multiplied by its block's reciprocal, as storage
//   <encodedQuad(s0, s1, s2, s3)>        four such at once, as the 32 bits of four elements (s0 at the lowest address)
// Values a partial block lacks are left out of its amax, or are 0.
// Every scale of the tiles must be written, the GEMM's K padding included (cuBLASLt reads it; it is the scale of a
// block of no values, which is 0): the kernel that stores the tensor covers the padded blocks too.
// A quantization is not an accumulation: round to nearest, whatever the stochastic rounding setting.
struct Fp8BlockStoreText {
    std::string tensor;
    bool e5m2 = false;

    [[nodiscard]] std::string storage() const { return e5m2 ? "__nv_fp8_e5m2" : "__nv_fp8_e4m3"; }
    [[nodiscard]] std::string scales() const { return tensor + "_scales"; }
    [[nodiscard]] std::string arguments() const { return storage() + "* " + tensor + ", unsigned char* " + scales(); }
    [[nodiscard]] std::string reciprocal(const std::string& name) const { return name + "_reciprocal"; }

    [[nodiscard]] static std::string amax(const std::string& name, const std::vector<std::string>& values, const std::string& indent) {
        std::string text = indent + "float " + name + " = 0.0f;\n";
        for (const std::string& value : values) text += indent + name + " = thor::rounding::amaxWith(" + name + ", " + value + ");\n";
        return text;
    }
    [[nodiscard]] std::string scaleOf(const std::string& name, const std::string& amax_value, const std::string& indent) const {
        return indent + "const unsigned char " + name + " = thor::rounding::ue8m0ScaleOf(" + amax_value + ", " +
               (e5m2 ? "thor::rounding::kE5m2Largest" : "thor::rounding::kE4m3Largest") + ");\n" + indent + "const float " + reciprocal(name) +
               " = thor::rounding::ue8m0Reciprocal(" + name + ");\n";
    }
    [[nodiscard]] std::string storeScale(const std::string& name,
                                         const std::string& outer,
                                         const std::string& block,
                                         const std::string& paddedBlocks) const {
        return scales() + "[thor::rounding::ue8m0ScaleOffset(" + outer + ", " + block + ", " + paddedBlocks + ")] = " + name + ";";
    }
    [[nodiscard]] std::string encoded(const std::string& scaled) const {
        return std::string("thor::rounding::") + (e5m2 ? "toE5m2(" : "toE4m3(") + scaled + ")";
    }
    [[nodiscard]] std::string encodedQuad(const std::string& s0, const std::string& s1, const std::string& s2, const std::string& s3) const {
        return std::string("thor::rounding::") + (e5m2 ? "toE5m2x4(" : "toE4m3x4(") + s0 + ", " + s1 + ", " + s2 + ", " + s3 + ").__x";
    }
};

}  // namespace thor::rounding

#pragma once

// thor_fused_reduction_benchmark's kernels: the R / KR value kernels (Reduction/Kernels/KR.cu: Split and its finish,
// Block, Group) as text for NVRTC, with what makes their input written into them. A measurement of what fusing a reducer
// could give before any of Thor's reducers is changed (plans/Thor_Reducer_Fusion_Scope_2026-12-24.md, step 0): nothing in
// the library uses them. Text only: no CUDA here.
//
// A slot is what a thread loads at once: `neighbours` elements next to each other. KR.cu's is a 4-byte word of the reducer's
// input: one element of an FP32 raw loss, two of a BF16 tensor. With neighbours 1, in_flight 4 and Operation::Sum on FP32 the
// Split text is krValueSplitKernel<float>'s, less the parts of it an FP32 sum does not use.
// Rows and chunks are whole slots here.

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ThorImplementation::FusedReductionKernels {

// What is reduced, of the tensors a and b (and v, a value a row). LossGradient also stores 2 (a - b), in a's dtype.
enum class Operation { Sum, Loss, LossGradient, Mean, LossMetric };
inline bool takesB(Operation op) { return op == Operation::Loss || op == Operation::LossGradient || op == Operation::LossMetric; }
inline bool takesRowValue(Operation op) { return op == Operation::Mean || op == Operation::LossMetric; }

// How a thread finds its elements' row value. Element: each slot's row by a division, the reduction being one row of all
// elements. Block: a block's chunk lies in one row, so it is loaded once; the finish then adds every row's chunks up.
enum class RowValue { None, Element, Block };

struct Form {
    Operation operation = Operation::Sum;
    std::string dtype = "float";  // a's and b's: float, __nv_bfloat16 or __nv_fp8_e4m3
    uint32_t neighbours = 1;      // 1, 2, 4, 8 or 16, at most 16 bytes of a
    uint32_t in_flight = 4;       // slots a thread loads before it uses the first
    bool at_the_load = false;     // each slot's values are made where it is loaded, as a stitched load mark alone gives it
    RowValue row_value = RowValue::None;
};

inline uint32_t elementBytes(const std::string& dtype) { return dtype == "float" ? 4 : dtype == "__nv_bfloat16" ? 2 : 1; }

namespace detail {

inline const char* const kText = R"TEXT(
typedef unsigned long long u64;
typedef unsigned int u32;

template <int Bytes> struct RawOf;
template <> struct RawOf<1> { typedef unsigned char type; };
template <> struct RawOf<2> { typedef unsigned short type; };
template <> struct RawOf<4> { typedef unsigned int type; };
template <> struct RawOf<8> { typedef uint2 type; };
template <> struct RawOf<16> { typedef uint4 type; };
typedef RawOf<BYTES * N>::type Raw;

__device__ __forceinline__ u32 wordOf(const uint4& raw, int w) { return w == 0 ? raw.x : w == 1 ? raw.y : w == 2 ? raw.z : raw.w; }
__device__ __forceinline__ u32 wordOf(const uint2& raw, int w) { return w == 0 ? raw.x : raw.y; }
__device__ __forceinline__ u32 wordOf(u32 raw, int) { return raw; }
__device__ __forceinline__ void setWord(uint4& raw, int w, u32 word) { (w == 0 ? raw.x : w == 1 ? raw.y : w == 2 ? raw.z : raw.w) = word; }
__device__ __forceinline__ void setWord(uint2& raw, int w, u32 word) { (w == 0 ? raw.x : raw.y) = word; }
__device__ __forceinline__ void setWord(u32& raw, int, u32 word) { raw = word; }

__device__ __forceinline__ Raw loadSlot(const P* tensor, u64 slot) { return reinterpret_cast<const Raw*>(tensor)[slot]; }

// The shard totals' combine: warp shuffles, then thread 0 over the warps (fp8KRBlockCombine).
__device__ __forceinline__ float blockSum(float value, float (&warps)[8]) {
    for (u32 offset = 16; offset != 0; offset >>= 1) value = value + __shfl_xor_sync(0xffffffffU, value, (int)offset);
    if ((threadIdx.x % 32) == 0) warps[threadIdx.x / 32] = value;
    __syncthreads();
    float total = 0.0f;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int w = 0; w < 8; ++w) total = total + warps[w];
    }
    return total;
}
)TEXT";

inline const char* const kFp32 = R"TEXT(
template <int M> __device__ __forceinline__ void decode(const typename RawOf<BYTES * M>::type& raw, float (&v)[M]) {
#pragma unroll
    for (int e = 0; e < M; ++e) v[e] = __uint_as_float(wordOf(raw, e));
}
template <int M> __device__ __forceinline__ typename RawOf<BYTES * M>::type encode(const float (&v)[M]) {
    typename RawOf<BYTES * M>::type raw;
#pragma unroll
    for (int e = 0; e < M; ++e) setWord(raw, e, __float_as_uint(v[e]));
    return raw;
}
)TEXT";

inline const char* const kBf16 = R"TEXT(
template <int M> __device__ __forceinline__ void decode(const typename RawOf<BYTES * M>::type& raw, float (&v)[M]) {
    if constexpr (M == 1) {
        v[0] = __uint_as_float((u32)raw << 16);
    } else {
#pragma unroll
        for (int e = 0; e < M; ++e) v[e] = __uint_as_float((e & 1) == 0 ? wordOf(raw, e / 2) << 16 : wordOf(raw, e / 2) & 0xffff0000U);
    }
}
template <int M> __device__ __forceinline__ typename RawOf<BYTES * M>::type encode(const float (&v)[M]) {
    typename RawOf<BYTES * M>::type raw;
    if constexpr (M == 1) {
        const __nv_bfloat16 one = thor::rounding::toBf16(v[0]);
        raw = *reinterpret_cast<const unsigned short*>(&one);
    } else {
#pragma unroll
        for (int e = 0; e < M; e += 2) {
            const __nv_bfloat162 two = thor::rounding::toBf16x2(v[e], v[e + 1]);
            setWord(raw, e / 2, *reinterpret_cast<const u32*>(&two));
        }
    }
    return raw;
}
)TEXT";

inline const char* const kFp8 = R"TEXT(
__device__ __forceinline__ float2 decodeTwo(u32 bits) {
    __nv_fp8x2_e4m3 two;
    two.__x = (__nv_fp8x2_storage_t)(bits & 0xffffU);
    return (float2)two;
}
template <int M> __device__ __forceinline__ void decode(const typename RawOf<BYTES * M>::type& raw, float (&v)[M]) {
    if constexpr (M == 1) {
        v[0] = decodeTwo(raw).x;
    } else {
#pragma unroll
        for (int e = 0; e < M; e += 2) {
            u32 bits;
            if constexpr (M == 2) bits = raw;
            else bits = wordOf(raw, e / 4) >> (8 * (e % 4));
            const float2 two = decodeTwo(bits);
            v[e] = two.x;
            v[e + 1] = two.y;
        }
    }
}
template <int M> __device__ __forceinline__ typename RawOf<BYTES * M>::type encode(const float (&v)[M]) {
    typename RawOf<BYTES * M>::type raw;
    if constexpr (M == 1) {
        raw = thor::rounding::toE4m3(v[0]).__x;
    } else if constexpr (M == 2) {
        raw = thor::rounding::toE4m3x2(v[0], v[1]).__x;
    } else {
#pragma unroll
        for (int e = 0; e < M; e += 4)
            setWord(raw, e / 4, (u32)thor::rounding::toE4m3x2(v[e], v[e + 1]).__x | (u32)thor::rounding::toE4m3x2(v[e + 2], v[e + 3]).__x << 16);
    }
    return raw;
}
)TEXT";

}  // namespace detail

// The kernels of a form, in one source each:
//   split   a block a chunk of a row, its total to out[row * chunks + chunk]. With one chunk a row it is KR's Block.
//   group   1 << group_shift lanes a row, its total to out[row].
// Parameters, in order (those a form does not take are left out): a, b, g, v, u64 rows, u64 row_slots, then split: u64
// chunk_slots, u64 chunks; group: u32 group_shift; with RowValue::Element: u32 row_elements (v's rows); float* out.
enum class Kind { Split, Group };

inline std::string source(const Form& form, Kind kind, const std::string& name) {
    using namespace detail;
    const uint32_t bytes = elementBytes(form.dtype), n = form.neighbours;
    if ((n != 1 && n != 2 && n != 4 && n != 8 && n != 16) || bytes * n > 16) throw std::invalid_argument("Fused reduction kernels: no slot of " + std::to_string(n) + " " + form.dtype);
    if (takesRowValue(form.operation) != (form.row_value != RowValue::None)) throw std::invalid_argument("Fused reduction kernels: a row value is read by the operations that take one.");
    if (kind == Kind::Group && form.row_value == RowValue::Element) throw std::invalid_argument("Fused reduction kernels: a group is of one row.");
    const bool b = takesB(form.operation), gradient = form.operation == Operation::LossGradient, by_element = form.row_value == RowValue::Element;
    // One slot's running sums: as KR.cu, two of alternate loads where a slot is one element.
    const uint32_t sums = n == 1 ? 2 : n == 2 ? 2 : 4;

    // As thor::rounding::jitInclude writes it: only the format the kernel uses.
    std::string text;
    if (bytes != 4) text += std::string("#define THOR_ROUNDING_SELECTED\n#define THOR_ROUNDING_WITH_") + (bytes == 2 ? "BF16" : "FP8") + "\n#include \"thor/Rounding.h\"\n";
    text += "typedef " + form.dtype + " P;\n";
    text += "constexpr int BYTES = " + std::to_string(bytes) + ", N = " + std::to_string(n) + ", U = " + std::to_string(form.in_flight) + ", S = " + std::to_string(sums) + ";\n";
    text += kText;
    text += bytes == 4 ? kFp32 : bytes == 2 ? kBf16 : kFp8;

    // The values of a slot, added to the sums; the gradient stored.
    const std::string b_name = b ? ", const Raw& raw_b" : "";
    const std::string tensors = std::string("const P* __restrict__ a") + (b ? ", const P* __restrict__ b" : "") + (gradient ? ", P* __restrict__ g" : "") +
                                (takesRowValue(form.operation) ? ", const float* __restrict__ v" : "");
    const std::string pass = std::string("a") + (b ? ", b" : "") + (gradient ? ", g" : "") + (takesRowValue(form.operation) ? ", v" : "");
    text += "\n__device__ __forceinline__ void valuesOf(const Raw& raw_a" + b_name + ", float row_value, float (&made)[N], float (&gradient)[N]) {\n    float va[N];\n    decode(raw_a, va);\n";
    if (b) text += "    float vb[N];\n    decode(raw_b, vb);\n";
    text += "#pragma unroll\n    for (int e = 0; e < N; ++e) {\n";
    text += b ? "        const float d = va[e] - vb[e];\n        made[e] = d * d;\n" : "        made[e] = va[e];\n";
    if (gradient) text += "        gradient[e] = d * 2.0f;\n";
    if (takesRowValue(form.operation)) text += "        made[e] = made[e] * row_value;\n";
    text += "    }\n}\n";

    const std::string load = std::string("raw_a[u] = loadSlot(a, at);") + (b ? " raw_b[u] = loadSlot(b, at);" : "");
    const std::string make = std::string("float gradient[N]; valuesOf(raw_a[u]") + (b ? ", raw_b[u]" : "") + ", row_values[u], made, gradient);" +
                             (gradient ? " reinterpret_cast<Raw*>(g)[at] = encode(gradient);" : "");
    // Slots first, first + step, ... below end: those of one lane.
    text += "\n__device__ __forceinline__ void accumulate(" + tensors + ", float row_value, u32 row_elements, u64 first, u64 end, u64 step, float (&sums)[S]) {\n"
            "    for (u64 slot = first; slot < end; slot += (u64)U * step) {\n"
            "        Raw raw_a[U]" + (b ? std::string(", raw_b[U]") : std::string()) + ";\n        float row_values[U];\n";
    if (form.at_the_load) text += "        float held[U][N];\n";
    text += "#pragma unroll\n        for (int u = 0; u < U; ++u) {\n            const u64 at = slot + (u64)u * step;\n            if (at < end) {\n";
    text += std::string("                row_values[u] = ") + (by_element ? "v[(u32)(at * N) / row_elements]" : "row_value") + ";\n";
    text += "                " + load + "\n";
    if (form.at_the_load) text += "                float made[N]; " + make + "\n#pragma unroll\n                for (int e = 0; e < N; ++e) held[u][e] = made[e];\n";
    text += "            }\n        }\n#pragma unroll\n        for (int u = 0; u < U; ++u) {\n            const u64 at = slot + (u64)u * step;\n            if (at < end) {\n                float made[N];\n";
    text += form.at_the_load ? "#pragma unroll\n                for (int e = 0; e < N; ++e) made[e] = held[u][e];\n" : "                " + make + "\n";
    text += "#pragma unroll\n                for (int e = 0; e < N; ++e) sums[(N == 1 ? u : e) % S] = sums[(N == 1 ? u : e) % S] + made[e];\n            }\n        }\n    }\n}\n";
    text += "__device__ __forceinline__ float total(const float (&sums)[S]) { return S == 2 ? sums[0] + sums[1] : (sums[0] + sums[1]) + (sums[S - 2] + sums[S - 1]); }\n";

    const std::string row_parameter = by_element ? ", u32 row_elements" : "", row_argument = by_element ? "row_elements" : "1U";
    const std::string row_value = form.row_value == RowValue::Block ? "v[row]" : "1.0f";
    text += "\nextern \"C\" __global__ void __launch_bounds__(256) " + name + "(" + tensors + ", u64 rows, u64 row_slots";
    if (kind == Kind::Split) {
        text += ", u64 chunk_slots, u64 chunks" + row_parameter + ", float* __restrict__ out) {\n"
                "    __shared__ float warps[8];\n"
                "    const u64 segments = rows * chunks;\n"
                "    for (u64 segment = blockIdx.x; segment < segments; segment += gridDim.x) {\n"
                "        const u64 row = chunks == 1 ? segment : segment / chunks;\n"
                "        const u64 offset = (segment - row * chunks) * chunk_slots, rest = row_slots - offset;\n"
                "        const u64 begin = row * row_slots + offset, end = begin + (rest < chunk_slots ? rest : chunk_slots);\n"
                "        float sums[S];\n#pragma unroll\n        for (int s = 0; s < S; ++s) sums[s] = 0.0f;\n"
                "        accumulate(" + pass + ", " + row_value + ", " + row_argument + ", begin + threadIdx.x, end, 256, sums);\n"
                "        const float chunk_total = blockSum(total(sums), warps);\n"
                "        if (threadIdx.x == 0) out[segment] = chunk_total;\n"
                "        __syncthreads();\n    }\n}\n";
    } else {
        text += ", u32 group_shift" + row_parameter + ", float* __restrict__ out) {\n"
                "    const u32 lanes = 1U << group_shift, lane = threadIdx.x & (lanes - 1U);\n"
                "    const u64 groups = 256U >> group_shift, stride = (u64)gridDim.x * groups;\n"
                "    for (u64 base = (u64)blockIdx.x * groups; base < rows; base += stride) {\n"
                "        const u64 row = base + (threadIdx.x >> group_shift);\n"
                "        float sums[S];\n#pragma unroll\n        for (int s = 0; s < S; ++s) sums[s] = 0.0f;\n"
                "        if (row < rows) accumulate(" + pass + ", " + row_value + ", " + row_argument + ", row * row_slots + lane, (row + 1) * row_slots, lanes, sums);\n"
                "        float value = total(sums);\n"
                "        for (u32 offset = lanes >> 1; offset != 0; offset >>= 1) value = value + __shfl_xor_sync(0xffffffffU, value, (int)offset);\n"
                "        if (lane == 0 && row < rows) out[row] = value;\n    }\n}\n";
    }
    return text;
}

// krValueFinishKernel for an FP32 sum: each row's partials in chunk order. Parameters: partials, u64 rows, u64 chunks, float* out.
inline std::string finishSource(const std::string& name) {
    return "constexpr int BYTES = 4, N = 1;\ntypedef float P;\n" + std::string(detail::kText) + "\nextern \"C\" __global__ void __launch_bounds__(256) " + name + R"TEXT((const float* __restrict__ partials, u64 rows, u64 chunks, float* __restrict__ out) {
    __shared__ float warps[8];
    for (u64 row = blockIdx.x; row < rows; row += gridDim.x) {
        const float* of_row = partials + row * chunks;
        float a = 0.0f, b = 0.0f;
        u64 chunk = threadIdx.x;
        for (; chunk + 768 < chunks; chunk += 1024) {
            const float x0 = of_row[chunk], x1 = of_row[chunk + 256], x2 = of_row[chunk + 512], x3 = of_row[chunk + 768];
            a = (a + x0) + x2;
            b = (b + x1) + x3;
        }
        for (; chunk < chunks; chunk += 256) a = a + of_row[chunk];
        const float row_total = blockSum(a + b, warps);
        if (threadIdx.x == 0) out[row] = row_total;
        __syncthreads();
    }
}
)TEXT";
}

}  // namespace ThorImplementation::FusedReductionKernels

// The text of the FP16 tensor store kernel (Fp16TensorStore.h).

#include "Utilities/Expression/Fp16TensorStore.h"

#include <stdexcept>

namespace ThorImplementation::Fp16TensorScale {

std::string deviceText() {
    const std::string amax = std::to_string(kAmaxExponent), least = std::to_string(kLeastExponent), greatest = std::to_string(kGreatestExponent);
    return "__device__ __forceinline__ int thor_fp16_next_exponent(unsigned int amax_bits, int current) {\n"
           "    if (amax_bits == 0u || amax_bits >= 0x7F800000u) return current;\n"
           "    const int biased = (int)(amax_bits >> 23);\n"
           "    const int above = biased != 0 ? biased - 126 : (32 - __clz((int)amax_bits)) - 149;\n"
           "    const int exponent = " + amax + " - above;\n"
           "    return exponent < " + least + " ? " + least + " : exponent > " + greatest + " ? " + greatest + " : exponent;\n"
           "}\n"
           "__device__ __forceinline__ unsigned int thor_fp16_magnitude(float value) { return __float_as_uint(value) & 0x7FFFFFFFu; }\n"
           // Past FP16's largest after the power: the largest, with the value's sign. Infinity and NaN as they are.
           "__device__ __forceinline__ float thor_fp16_saturate(float value) {\n"
           "    const float magnitude = fabsf(value);\n"
           "    return magnitude > 65504.0f && magnitude != __int_as_float(0x7F800000) ? copysignf(65504.0f, value) : value;\n"
           "}\n";
}

}  // namespace ThorImplementation::Fp16TensorScale

namespace ThorImplementation::Fp16TensorStore {

void validate(const Spec& spec) {
    if (spec.input_dtype != DataType::FP32 && spec.input_dtype != DataType::BF16 && spec.input_dtype != DataType::FP16)
        throw std::invalid_argument("FP16 tensor store: z is FP32, BF16 or FP16.");
}

namespace {

// The 8 elements of packet `index` of z, as FP32, into `name`[0..7].
std::string loadPacket(DataType dtype, const std::string& name, const std::string& index) {
    switch (dtype) {
        case DataType::FP32:
            return "        float " + name + "[8];\n"
                   "        {\n"
                   "            const float4 lo = __ldcs(reinterpret_cast<const float4*>(z) + 2 * (" + index + "));\n"
                   "            const float4 hi = __ldcs(reinterpret_cast<const float4*>(z) + 2 * (" + index + ") + 1);\n"
                   "            " + name + "[0] = lo.x; " + name + "[1] = lo.y; " + name + "[2] = lo.z; " + name + "[3] = lo.w;\n"
                   "            " + name + "[4] = hi.x; " + name + "[5] = hi.y; " + name + "[6] = hi.z; " + name + "[7] = hi.w;\n"
                   "        }\n";
        default: {
            const bool bf16 = dtype == DataType::BF16;
            return "        float " + name + "[8];\n"
                   "        {\n"
                   "            const uint4 raw = __ldcs(reinterpret_cast<const uint4*>(z) + (" + index + "));\n"
                   "            const " + std::string(bf16 ? "__nv_bfloat162" : "__half2") + "* pairs = reinterpret_cast<const " +
                   std::string(bf16 ? "__nv_bfloat162" : "__half2") + "*>(&raw);\n"
                   "#pragma unroll\n"
                   "            for (int k = 0; k < 4; ++k) {\n"
                   "                const float2 f = " + std::string(bf16 ? "__bfloat1622float2" : "__half22float2") + "(pairs[k]);\n"
                   "                " + name + "[2 * k] = f.x;\n"
                   "                " + name + "[2 * k + 1] = f.y;\n"
                   "            }\n"
                   "        }\n";
        }
    }
}

// Packet `index`'s values in `name` scaled into y, their magnitudes into amax.
std::string storePacket(const std::string& name, const std::string& index) {
    return "        {\n"
           "            uint4 packed;\n"
           "            __half2* const out = reinterpret_cast<__half2*>(&packed);\n"
           "#pragma unroll\n"
           "            for (int k = 0; k < 4; ++k) {\n"
           "                amax = max(amax, max(thor_fp16_magnitude(" + name + "[2 * k]), thor_fp16_magnitude(" + name + "[2 * k + 1])));\n"
           "                out[k] = __floats2half2_rn(thor_fp16_saturate(" + name + "[2 * k] * scale), thor_fp16_saturate(" + name + "[2 * k + 1] * scale));\n"
           "            }\n"
           "            __stcs(reinterpret_cast<uint4*>(y) + (" + index + "), packed);\n"
           "        }\n";
}

std::string loadOne(DataType dtype) {
    switch (dtype) {
        case DataType::FP32:
            return "z[i]";
        case DataType::BF16:
            return "__bfloat162float(z[i])";
        default:
            return "__half2float(z[i])";
    }
}

std::string typeName(DataType dtype) { return dtype == DataType::FP32 ? "float" : dtype == DataType::BF16 ? "__nv_bfloat16" : "__half"; }

}  // namespace

Source emit(const Spec& spec) {
    validate(spec);
    const std::string threads = std::to_string(kBlockThreads);
    std::string parameters = "const " + typeName(spec.input_dtype) + "* __restrict__ z, __half* __restrict__ y, unsigned char* state";
    parameters += ", unsigned int* scale_out, unsigned long long elements";

    Source out;
    out.kernel_name = "thor_fp16_tensor_store";
    std::string source;
    source += "#include <cuda_fp16.h>\n";
    if (spec.input_dtype == DataType::BF16) source += "#include <cuda_bf16.h>\n";
    source += "\n" + Fp16TensorScale::deviceText() + "\n";
    source += "extern \"C\" __global__ void __launch_bounds__(" + threads + ")\n" + out.kernel_name + "(" + parameters + ") {\n";
    source +=
        "    // The state: next exponent, exponent, amax, arrivals (Fp16TensorScale::Record), then a slot a block.\n"
        "    int* const record = reinterpret_cast<int*>(state);\n"
        "    unsigned int* const slots = reinterpret_cast<unsigned int*>(state + 16);\n"
        "    __shared__ unsigned int amaxes[" + threads + "];\n"
        "    __shared__ int last;\n"
        "    const int exponent = __ldcg(record);\n"
        "    const float scale = __uint_as_float((unsigned int)(exponent + 127) << 23);\n"
        "    unsigned int amax = 0u;\n"
        "    const unsigned long long packets = elements / " + std::to_string(kPacket) + "ull;\n"
        "    const unsigned long long step = (unsigned long long)gridDim.x * " + threads + "ull;\n"
        "    // Two packets a step, both loaded before either is stored.\n"
        "    for (unsigned long long p = (unsigned long long)blockIdx.x * " + threads + "ull + threadIdx.x; p < packets; p += 2 * step) {\n" +
        loadPacket(spec.input_dtype, "v", "p") +
        "        const bool second = p + step < packets;\n"
        "        float w[8];\n"
        "        if (second) {\n" + loadPacket(spec.input_dtype, "loaded", "p + step") +
        "#pragma unroll\n"
        "            for (int k = 0; k < 8; ++k) w[k] = loaded[k];\n"
        "        }\n" +
        storePacket("v", "p") +
        "        if (second) {\n" + storePacket("w", "p + step") + "        }\n"
        "    }\n"
        "    // What is left after the whole packets: block 0's first threads, one element each.\n"
        "    if (blockIdx.x == 0 && threadIdx.x < elements - packets * " + std::to_string(kPacket) + "ull) {\n"
        "        const unsigned long long i = packets * " + std::to_string(kPacket) + "ull + threadIdx.x;\n"
        "        const float value = " + loadOne(spec.input_dtype) + ";\n"
        "        amax = max(amax, thor_fp16_magnitude(value));\n"
        "        y[i] = __float2half_rn(thor_fp16_saturate(value * scale));\n"
        "    }\n"
        "    // The block's amax, in shared memory.\n"
        "    amaxes[threadIdx.x] = amax;\n"
        "    __syncthreads();\n"
        "#pragma unroll\n"
        "    for (unsigned int half = " + std::to_string(kBlockThreads / 2) + "u; half > 0u; half >>= 1) {\n"
        "        if (threadIdx.x < half) amaxes[threadIdx.x] = max(amaxes[threadIdx.x], amaxes[threadIdx.x + half]);\n"
        "        __syncthreads();\n"
        "    }\n"
        "    if (threadIdx.x == 0) {\n"
        "        slots[blockIdx.x] = amaxes[0];\n"
        "        __threadfence();\n"
        "        last = atomicAdd(reinterpret_cast<unsigned int*>(record + 3), 1u) == gridDim.x - 1;\n"
        "    }\n"
        "    __syncthreads();\n"
        "    if (!last) return;\n"
        "    // The last block: the write's amax from every block's slot.\n"
        "    __threadfence();\n"
        "    unsigned int all = 0u;\n"
        "    for (unsigned int b = threadIdx.x; b < gridDim.x; b += " + threads + "u) all = max(all, __ldcg(slots + b));\n"
        "    amaxes[threadIdx.x] = all;\n"
        "    __syncthreads();\n"
        "#pragma unroll\n"
        "    for (unsigned int half = " + std::to_string(kBlockThreads / 2) + "u; half > 0u; half >>= 1) {\n"
        "        if (threadIdx.x < half) amaxes[threadIdx.x] = max(amaxes[threadIdx.x], amaxes[threadIdx.x + half]);\n"
        "        __syncthreads();\n"
        "    }\n"
        "    if (threadIdx.x == 0) {\n"
        "        const unsigned int write_amax = amaxes[0];\n"
        "        record[1] = exponent;\n"
        "        record[2] = (int)write_amax;\n"
        "        record[0] = thor_fp16_next_exponent(write_amax, exponent);\n"
        "        record[3] = 0;\n"
        "        // The stored copy's scale (Fp16TensorScale::Scale): the exponent its values were stored with, and their amax.\n"
        "        scale_out[0] = (unsigned int)exponent;\n"
        "        scale_out[1] = write_amax;\n"
        "        scale_out[2] = 0u;\n"
        "        scale_out[3] = 0u;\n"
        "        __threadfence();\n"
        "    }\n"
        "}\n";
    out.source = source;
    return out;
}

}  // namespace ThorImplementation::Fp16TensorStore

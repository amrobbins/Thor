// A channels-last tensor's slots, for Thor's JIT kernels that read and write whole pixels' channels: the pooling
// kernels (PoolingKernels.cuh) and the upsampling kernels (UpsamplingKernels.cuh).
//
// CUDA text for NVRTC, not compiled with the library: CMake embeds this file (ChannelSlotsText.h), and it goes in front
// of a family's text where a kernel is taken from it (ChannelSlotKernels.h).
//
// A thread has one slot of each tensor of its launch: E elements, a 16-byte packet (where the launch's types are of
// one size, E of them 16 bytes, and a pixel's channels are whole packets) or one element (E == 1). A slot is loaded as
// floats and stored from floats, rounded to nearest even.
//
// The includer brings thor/Rounding.h first, with the format the kernel uses. NVRTC has no standard library.

using uint32_t = unsigned int;

__device__ __forceinline__ float toFloat(float value) { return value; }

// One value of T from a float, rounded to nearest even.
template <typename T>
__device__ __forceinline__ T fromFloat(float value);
template <>
__device__ __forceinline__ float fromFloat<float>(float value) {
    return value;
}

// A 16-byte packet of T from its values, rounded to nearest (Rounding.h's pairs for the 16-bit types).
template <typename T>
__device__ __forceinline__ uint4 toPacket(const float* values);
template <>
__device__ __forceinline__ uint4 toPacket<float>(const float* values) {
    uint4 packet;
    float* out = reinterpret_cast<float*>(&packet);
#pragma unroll
    for (int e = 0; e < 4; ++e)
        out[e] = values[e];
    return packet;
}

#if defined(THOR_ROUNDING_WITH_FP16)
__device__ __forceinline__ float toFloat(__half value) { return __half2float(value); }
template <>
__device__ __forceinline__ __half fromFloat<__half>(float value) {
    return __float2half_rn(value);
}
template <>
__device__ __forceinline__ uint4 toPacket<__half>(const float* values) {
    uint4 packet;
    __half2* out = reinterpret_cast<__half2*>(&packet);
#pragma unroll
    for (int k = 0; k < 4; ++k)
        out[k] = thor::rounding::toFp16x2(values[2 * k], values[2 * k + 1]);
    return packet;
}
#endif

#if defined(THOR_ROUNDING_WITH_BF16)
__device__ __forceinline__ float toFloat(__nv_bfloat16 value) { return __bfloat162float(value); }
template <>
__device__ __forceinline__ __nv_bfloat16 fromFloat<__nv_bfloat16>(float value) {
    return __float2bfloat16_rn(value);
}
template <>
__device__ __forceinline__ uint4 toPacket<__nv_bfloat16>(const float* values) {
    uint4 packet;
    __nv_bfloat162* out = reinterpret_cast<__nv_bfloat162*>(&packet);
#pragma unroll
    for (int k = 0; k < 4; ++k)
        out[k] = thor::rounding::toBf16x2(values[2 * k], values[2 * k + 1]);
    return packet;
}
#endif

// A slot's values as floats, and a slot stored from floats.
template <typename T, int E>
__device__ __forceinline__ void loadSlot(const void* tensor, uint32_t slot, float* values) {
    if constexpr (E == 1) {
        values[0] = toFloat(static_cast<const T*>(tensor)[slot]);
    } else {
        const uint4 packet = static_cast<const uint4*>(tensor)[slot];
        const T* elements = reinterpret_cast<const T*>(&packet);
#pragma unroll
        for (int e = 0; e < E; ++e)
            values[e] = toFloat(elements[e]);
    }
}
template <typename T, int E>
__device__ __forceinline__ void storeSlot(void* tensor, uint32_t slot, const float* values) {
    if constexpr (E == 1) {
        static_cast<T*>(tensor)[slot] = fromFloat<T>(values[0]);
    } else {
        static_cast<uint4*>(tensor)[slot] = toPacket<T>(values);
    }
}

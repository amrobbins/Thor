// Thor's row norm forward kernels: LayerNorm, RMSNorm and AdaptiveLayerNorm (LayerNormForward.h says which form a launch
// takes, and launches it).
//
// CUDA text for NVRTC, not compiled with the library: CMake embeds this file (LayerNormForwardText.h), and a kernel of it
// is taken by its name and template arguments (Utilities/Expression/AnnotatedKernels.h). The lines that start with
// //@stitch say where a kernel loads and stores its rows, and so where the kernels fused with it run (KernelStitcher.h,
// "Annotations"). They are comments: alone, a kernel is this text without them. Until 2435 it was compiled with the library
// (LayerNormForward.cu); through NVRTC and nvJitLink its 60 instances came out the same machine code.
//
// The includer brings thor/Rounding.h first, with the formats the kernel uses. NVRTC has no standard library.

using uint32_t = unsigned int;
using uint64_t = unsigned long;

constexpr uint32_t kThreadsPerBlock = 256;
// The wide kernel: packets of a thread in flight in its two statistics passes, and in its output pass (where each
// packet also brings its scale and bias).
constexpr int kWideStatisticsPackets = 4;
constexpr int kWideOutputPackets = 2;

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

// The sum of `value` over a row's LANES threads (consecutive lanes of one warp, `mask`).
template <int LANES>
__device__ __forceinline__ float rowSum(float value, unsigned mask) {
#pragma unroll
    for (int offset = LANES / 2; offset > 0; offset /= 2)
        value += __shfl_xor_sync(mask, value, offset, LANES);
    return value;
}

// LANES threads a row (a power of two up to a warp, so 256 / LANES rows a block), each holding up to MAXV 16-byte packets
// of it: packet p of the row is thread p % LANES's load p / LANES. The launch takes the smallest LANES that holds the
// row at one packet a thread, and past a warp the smallest MAXV, so a short row leaves few threads idle (96 BF16
// features: 12 packets on 16 threads, two rows a warp) and a long one stays in registers (2048: 8 packets a thread).
template <typename T, int LANES, int MAXV>
__global__ void __launch_bounds__(256) normRowPackets(const uint4* __restrict__ x,
                                                      uint4* __restrict__ y,
                                                      const float* __restrict__ scale,
                                                      const float* __restrict__ bias,
                                                      float* __restrict__ meanOut,
                                                      float* __restrict__ invStdOut,
                                                      uint32_t rows,
                                                      uint32_t packets,
                                                      float invFeatures,
                                                      float epsilon,
                                                      uint32_t rowsPerScale,
                                                      bool centered) {
    constexpr int E = 16 / static_cast<int>(sizeof(T));
    const uint32_t lane = threadIdx.x % LANES;
    const uint64_t row = static_cast<uint64_t>(blockIdx.x) * (kThreadsPerBlock / LANES) + threadIdx.x / LANES;
    if (row >= rows)
        return;  // a row's threads leave together
    const unsigned warpLane = threadIdx.x % 32;
    const unsigned mask = LANES == 32 ? 0xffffffffu : (((1u << LANES) - 1u) << (warpLane / LANES * LANES));

    const uint4* xRow = x + row * packets;
    uint4 v[MAXV];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < MAXV; ++i) {
        const uint32_t p = lane + static_cast<uint32_t>(i) * LANES;
        if (p < packets) {
            //@stitch load ;; x ;; (row * packets + p) * E ;; static_cast<uint64_t>(p) * E ;; v[i]
            v[i] = xRow[p];
            //@stitch end
            const T* values = reinterpret_cast<const T*>(&v[i]);
#pragma unroll
            for (int e = 0; e < E; e += 2)
                sum += toFloat(values[e]) + toFloat(values[e + 1]);
        }
    }
    const float rowTotal = rowSum<LANES>(sum, mask);
    const float mean = centered ? rowTotal * invFeatures : 0.0f;

    float squares = 0.0f;
#pragma unroll
    for (int i = 0; i < MAXV; ++i) {
        const uint32_t p = lane + static_cast<uint32_t>(i) * LANES;
        if (p < packets) {
            const T* values = reinterpret_cast<const T*>(&v[i]);
#pragma unroll
            for (int e = 0; e < E; e += 2) {
                const float a = toFloat(values[e]) - mean;
                const float b = toFloat(values[e + 1]) - mean;
                squares += a * a + b * b;
            }
        }
    }
    const float invStd = rsqrtf(rowSum<LANES>(squares, mask) * invFeatures + epsilon);

    uint4* yRow = y + row * packets;
    const uint64_t affineOffset = static_cast<uint64_t>(static_cast<uint32_t>(row) / rowsPerScale) * packets * E;
    const float* rowScale = scale + affineOffset;
    const float* rowBias = bias != nullptr ? bias + affineOffset : nullptr;
#pragma unroll
    for (int i = 0; i < MAXV; ++i) {
        const uint32_t p = lane + static_cast<uint32_t>(i) * LANES;
        if (p < packets) {
            const T* values = reinterpret_cast<const T*>(&v[i]);
            //@stitch early ;; (row * packets + p) * E ;; static_cast<uint64_t>(p) * E
            alignas(16) float packetScale[E];
            alignas(16) float packetBias[E];
#pragma unroll
            for (int e = 0; e < E; e += 4) {
                *reinterpret_cast<float4*>(packetScale + e) = *reinterpret_cast<const float4*>(rowScale + static_cast<uint64_t>(p) * E + e);
                *reinterpret_cast<float4*>(packetBias + e) = rowBias != nullptr
                                                                ? *reinterpret_cast<const float4*>(rowBias + static_cast<uint64_t>(p) * E + e)
                                                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            alignas(16) float normalized[E];
#pragma unroll
            for (int e = 0; e < E; ++e)
                normalized[e] = (toFloat(values[e]) - mean) * invStd * packetScale[e] + packetBias[e];
            //@stitch store ;; y ;; (row * packets + p) * E ;; normalized[*]
            yRow[p] = toPacket<T>(normalized);
            //@stitch end
        }
    }
    if (lane == 0) {
        if (meanOut != nullptr)
            meanOut[row] = mean;
        if (invStdOut != nullptr)
            invStdOut[row] = invStd;
    }
}
// normRowPackets with a warp a row, whose rows go to the GEMM that reads them as its FP8 operand along rows (the K of
// its forward is the row): the FP8 copy and its block scales (thor/Rounding.h, "Block scales"), and the values too where
// y is not null. A block of 32 of a row's values is LANES_A_BLOCK neighbouring lanes' packet of one load: its amax by
// shuffles, its scale, and each lane's bytes under it. The values are rounded to T first, so the bytes are the FP8 block
// store's of the same rows (Fp8BlockStoreSource.h) to the bit. The scales of one tile of the GEMM's layout hold 128 rows
// by 4 blocks, and a 32-byte piece of it is the 4 blocks of rows r, r + 32, r + 64, r + 96 and r + 1, ..., r + 97: so a
// block takes those 8 rows of a tile (warp w row w / 2 * 32 + w % 2 past the pair's first), and its threads store the
// pieces whole, after a barrier. Every scale of the rows' tiles is written, those past the rows and past the row's
// blocks as 0 (the launch covers the rows to a multiple of 128). Rows of whole packets up to MAXV a lane, features a
// multiple of 16.
template <typename T, int MAXV, bool E5M2>
__global__ void __launch_bounds__(256) normRowPacketsFp8Rows(const uint4* __restrict__ x,
                                                             uint4* __restrict__ y,
                                                             unsigned char* __restrict__ yr,
                                                             unsigned char* __restrict__ yrScales,
                                                             const float* __restrict__ scale,
                                                             const float* __restrict__ bias,
                                                             float* __restrict__ meanOut,
                                                             float* __restrict__ invStdOut,
                                                             uint32_t rows,
                                                             uint32_t packets,
                                                             float invFeatures,
                                                             float epsilon,
                                                             uint32_t rowsPerScale,
                                                             bool centered) {
    constexpr int E = 16 / static_cast<int>(sizeof(T));
    constexpr int LANES_A_BLOCK = thor::rounding::kUe8m0BlockElements / E;
    constexpr int MAX_BLOCKS = MAXV * 32 / LANES_A_BLOCK + 4;
    const float largest = E5M2 ? thor::rounding::kE5m2Largest : thor::rounding::kE4m3Largest;
    const uint32_t lane = threadIdx.x % 32;
    const uint32_t warp = threadIdx.x / 32;
    const uint64_t tile = blockIdx.x / 16;
    const uint32_t pair = blockIdx.x % 16;
    const uint64_t row = tile * 128 + warp / 2 * 32 + pair * 2 + warp % 2;
    const uint64_t features = static_cast<uint64_t>(packets) * E;
    const uint32_t blocks = static_cast<uint32_t>((features + thor::rounding::kUe8m0BlockElements - 1) / thor::rounding::kUe8m0BlockElements);
    const uint32_t paddedBlocks = static_cast<uint32_t>(thor::rounding::ue8m0PaddedBlocks(features));
    __shared__ unsigned char rowScales[kThreadsPerBlock / 32][MAX_BLOCKS];

    if (row < rows) {  // a warp's row: the warp takes the branch together
        const uint4* xRow = x + row * packets;
        uint4 v[MAXV];
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < MAXV; ++i) {
            const uint32_t p = lane + static_cast<uint32_t>(i) * 32;
            if (p < packets) {
                v[i] = xRow[p];
                const T* values = reinterpret_cast<const T*>(&v[i]);
#pragma unroll
                for (int e = 0; e < E; e += 2)
                    sum += toFloat(values[e]) + toFloat(values[e + 1]);
            }
        }
        const float rowTotal = rowSum<32>(sum, 0xffffffffu);
        const float mean = centered ? rowTotal * invFeatures : 0.0f;

        float squares = 0.0f;
#pragma unroll
        for (int i = 0; i < MAXV; ++i) {
            const uint32_t p = lane + static_cast<uint32_t>(i) * 32;
            if (p < packets) {
                const T* values = reinterpret_cast<const T*>(&v[i]);
#pragma unroll
                for (int e = 0; e < E; e += 2) {
                    const float a = toFloat(values[e]) - mean;
                    const float b = toFloat(values[e + 1]) - mean;
                    squares += a * a + b * b;
                }
            }
        }
        const float invStd = rsqrtf(rowSum<32>(squares, 0xffffffffu) * invFeatures + epsilon);

        uint4* yRow = y != nullptr ? y + row * packets : nullptr;
        unsigned char* yrRow = yr + row * features;
        const uint64_t affineOffset = static_cast<uint64_t>(static_cast<uint32_t>(row) / rowsPerScale) * packets * E;
        const float* rowScale = scale + affineOffset;
        const float* rowBias = bias != nullptr ? bias + affineOffset : nullptr;
#pragma unroll
        for (int i = 0; i < MAXV; ++i) {
            const uint32_t p = lane + static_cast<uint32_t>(i) * 32;
            float rounded[E];
            float part = 0.0f;
            if (p < packets) {
                const T* values = reinterpret_cast<const T*>(&v[i]);
                alignas(16) float packetScale[E];
                alignas(16) float packetBias[E];
#pragma unroll
                for (int e = 0; e < E; e += 4) {
                    *reinterpret_cast<float4*>(packetScale + e) = *reinterpret_cast<const float4*>(rowScale + static_cast<uint64_t>(p) * E + e);
                    *reinterpret_cast<float4*>(packetBias + e) = rowBias != nullptr
                                                                    ? *reinterpret_cast<const float4*>(rowBias + static_cast<uint64_t>(p) * E + e)
                                                                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
                alignas(16) float normalized[E];
#pragma unroll
                for (int e = 0; e < E; ++e)
                    normalized[e] = (toFloat(values[e]) - mean) * invStd * packetScale[e] + packetBias[e];
                // The values as T, as the store would read them.
                const uint4 packet = toPacket<T>(normalized);
                if (yRow != nullptr)
                    yRow[p] = packet;
                const T* stored = reinterpret_cast<const T*>(&packet);
#pragma unroll
                for (int e = 0; e < E; ++e) {
                    rounded[e] = toFloat(stored[e]);
                    part = thor::rounding::amaxWith(part, rounded[e]);
                }
            }
            // The block's amax over its lanes: every lane of the warp, in or out of the row.
#pragma unroll
            for (int offset = 1; offset < LANES_A_BLOCK; offset *= 2)
                part = fmaxf(part, __shfl_xor_sync(0xffffffffu, part, offset));
            if (p < packets) {
                const unsigned char blockScale = thor::rounding::ue8m0ScaleOf(part, largest);
                const float reciprocal = thor::rounding::ue8m0Reciprocal(blockScale);
                if (p % LANES_A_BLOCK == 0)
                    rowScales[warp][p / LANES_A_BLOCK] = blockScale;
                unsigned int quads[E / 4];
#pragma unroll
                for (int q = 0; q < E / 4; ++q)
                    quads[q] = E5M2 ? thor::rounding::toE5m2x4(rounded[4 * q] * reciprocal, rounded[4 * q + 1] * reciprocal,
                                                               rounded[4 * q + 2] * reciprocal, rounded[4 * q + 3] * reciprocal).__x
                                    : thor::rounding::toE4m3x4(rounded[4 * q] * reciprocal, rounded[4 * q + 1] * reciprocal,
                                                               rounded[4 * q + 2] * reciprocal, rounded[4 * q + 3] * reciprocal).__x;
                if (E == 8)
                    *reinterpret_cast<unsigned long long*>(yrRow + static_cast<uint64_t>(p) * E) =
                        static_cast<unsigned long long>(quads[0]) | static_cast<unsigned long long>(quads[E / 4 - 1]) << 32;
                else
                    *reinterpret_cast<unsigned int*>(yrRow + static_cast<uint64_t>(p) * E) = quads[0];
            }
        }
        for (uint32_t b = blocks + lane; b < paddedBlocks; b += 32)
            rowScales[warp][b] = 0;
        if (lane == 0) {
            if (meanOut != nullptr)
                meanOut[row] = mean;
            if (invStdOut != nullptr)
                invStdOut[row] = invStd;
        }
    } else {
        for (uint32_t b = lane; b < paddedBlocks; b += 32)
            rowScales[warp][b] = 0;
    }
    __syncthreads();

    // The block's 32-byte pieces of the tile's scales: piece g is blocks 4g to 4g + 3 of its 8 rows, its first 16 bytes
    // of rows w = 0, 2, 4, 6 (warps), the second of 1, 3, 5, 7; within 16 bytes 4 a row, the row's 4 blocks.
    for (uint32_t q = threadIdx.x; q < paddedBlocks / 4 * 2; q += kThreadsPerBlock) {
        const uint32_t g = q / 2, half = q % 2;
        uint4 bytes;
        unsigned int* words = reinterpret_cast<unsigned int*>(&bytes);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned char* s = rowScales[2 * j + half] + 4 * g;
            words[j] = static_cast<unsigned int>(s[0]) | static_cast<unsigned int>(s[1]) << 8 | static_cast<unsigned int>(s[2]) << 16 |
                       static_cast<unsigned int>(s[3]) << 24;
        }
        *reinterpret_cast<uint4*>(yrScales + (static_cast<uint64_t>(4 * g) + tile * paddedBlocks) * 128 + pair * 32 + half * 16) = bytes;
    }
}
// The sum of `value` over the block's 256 threads, in every thread: each warp's sum by shuffles, then the eight warp
// sums through `partial`. The first barrier keeps a call from overwriting what the previous call's threads still read.
__device__ __forceinline__ float blockSum(float value, float* partial) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    __syncthreads();
    if (threadIdx.x % 32 == 0)
        partial[threadIdx.x / 32] = value;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < static_cast<int>(kThreadsPerBlock / 32); ++w)
        total += partial[w];
    return total;
}

// Rows of 257 to 4096 packets (2056 to 32768 16-bit features, 1028 to 16384 FP32): one block a row, its 256 threads
// holding up to MAXV packets each (packet p is thread p % 256's load p / 256), so the row is still read once and
// written once. The launch takes MAXV 2, 4, 8 or 16.
template <typename T, int MAXV>
__global__ void __launch_bounds__(256) normBlockPackets(const uint4* __restrict__ x,
                                                        uint4* __restrict__ y,
                                                        const float* __restrict__ scale,
                                                        const float* __restrict__ bias,
                                                        float* __restrict__ meanOut,
                                                        float* __restrict__ invStdOut,
                                                        uint32_t packets,
                                                        float invFeatures,
                                                        float epsilon,
                                                        uint32_t rowsPerScale,
                                                        bool centered) {
    constexpr int E = 16 / static_cast<int>(sizeof(T));
    __shared__ float partial[kThreadsPerBlock / 32];
    const uint64_t row = blockIdx.x;

    const uint4* xRow = x + row * packets;
    uint4 v[MAXV];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < MAXV; ++i) {
        const uint32_t p = threadIdx.x + static_cast<uint32_t>(i) * kThreadsPerBlock;
        if (p < packets) {
            //@stitch load ;; x ;; (row * packets + p) * E ;; static_cast<uint64_t>(p) * E ;; v[i]
            v[i] = xRow[p];
            //@stitch end
            const T* values = reinterpret_cast<const T*>(&v[i]);
#pragma unroll
            for (int e = 0; e < E; e += 2)
                sum += toFloat(values[e]) + toFloat(values[e + 1]);
        }
    }
    const float rowTotal = blockSum(sum, partial);
    const float mean = centered ? rowTotal * invFeatures : 0.0f;

    float squares = 0.0f;
#pragma unroll
    for (int i = 0; i < MAXV; ++i) {
        const uint32_t p = threadIdx.x + static_cast<uint32_t>(i) * kThreadsPerBlock;
        if (p < packets) {
            const T* values = reinterpret_cast<const T*>(&v[i]);
#pragma unroll
            for (int e = 0; e < E; e += 2) {
                const float a = toFloat(values[e]) - mean;
                const float b = toFloat(values[e + 1]) - mean;
                squares += a * a + b * b;
            }
        }
    }
    const float invStd = rsqrtf(blockSum(squares, partial) * invFeatures + epsilon);

    uint4* yRow = y + row * packets;
    const uint64_t affineOffset = static_cast<uint64_t>(static_cast<uint32_t>(row) / rowsPerScale) * packets * E;
    const float* rowScale = scale + affineOffset;
    const float* rowBias = bias != nullptr ? bias + affineOffset : nullptr;
#pragma unroll
    for (int i = 0; i < MAXV; ++i) {
        const uint32_t p = threadIdx.x + static_cast<uint32_t>(i) * kThreadsPerBlock;
        if (p < packets) {
            const T* values = reinterpret_cast<const T*>(&v[i]);
            //@stitch early ;; (row * packets + p) * E ;; static_cast<uint64_t>(p) * E
            alignas(16) float packetScale[E];
            alignas(16) float packetBias[E];
#pragma unroll
            for (int e = 0; e < E; e += 4) {
                *reinterpret_cast<float4*>(packetScale + e) = *reinterpret_cast<const float4*>(rowScale + static_cast<uint64_t>(p) * E + e);
                *reinterpret_cast<float4*>(packetBias + e) = rowBias != nullptr
                                                                ? *reinterpret_cast<const float4*>(rowBias + static_cast<uint64_t>(p) * E + e)
                                                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            alignas(16) float normalized[E];
#pragma unroll
            for (int e = 0; e < E; ++e)
                normalized[e] = (toFloat(values[e]) - mean) * invStd * packetScale[e] + packetBias[e];
            //@stitch store ;; y ;; (row * packets + p) * E ;; normalized[*]
            yRow[p] = toPacket<T>(normalized);
            //@stitch end
        }
    }
    if (threadIdx.x == 0) {
        if (meanOut != nullptr)
            meanOut[row] = mean;
        if (invStdOut != nullptr)
            invStdOut[row] = invStd;
    }
}

// Rows of more than 4096 packets: a block a row at a time (block b takes rows b, b + grid, ...), thread t taking
// packets t, t + 256, ... of it in that order, a few in flight at once. The row is read three times as in the element
// forms (its sum, the squares about the mean, the output), the second and third from the cache (LayerNormForward.cpp's
// kWideRowsInHandBytes), so nothing of it is held across a reduction and the width has no bound. Until 2416 these rows
// went one value a load (the block element form): FP32 20480 and 32768 features ran at 0.57 and 0.51 of a copy's rate
// from DRAM (the 2413 sweep), a thread waiting on one 4-byte load at a time.
// The kernel takes 112 to 119 registers (48 to 64 before its row loop), two blocks an SM. Holding it to four an SM
// (__launch_bounds__(256, 4), 2423) cost 64 to 208 bytes of stack a thread and 30 to 148 spill moves, and every size
// was slower: 4 MB 6.7 -> 9.1 us, 32 MB 23.7 -> 42.1 and 28.4 -> 42.0, 256 MB 379 -> 413. So the launch fits the
// blocks to the two an SM instead (LayerNormForward.cpp, wideBlocks).
template <typename T>
__global__ void __launch_bounds__(256) normWidePackets(const uint4* __restrict__ x,
                                                       uint4* __restrict__ y,
                                                       const float* __restrict__ scale,
                                                       const float* __restrict__ bias,
                                                       float* __restrict__ meanOut,
                                                       float* __restrict__ invStdOut,
                                                       uint32_t rows,
                                                       uint64_t packets,
                                                       float invFeatures,
                                                       float epsilon,
                                                       uint32_t rowsPerScale,
                                                       bool centered) {
    constexpr int E = 16 / static_cast<int>(sizeof(T));
    __shared__ float partial[kThreadsPerBlock / 32];
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {  // the same rows in every thread of the block
        const uint4* xRow = x + row * packets;

        float sum = 0.0f;
        for (uint64_t p = threadIdx.x; p < packets; p += static_cast<uint64_t>(kWideStatisticsPackets) * kThreadsPerBlock) {
            uint4 v[kWideStatisticsPackets];
#pragma unroll
            for (int u = 0; u < kWideStatisticsPackets; ++u) {
                if (p + static_cast<uint64_t>(u) * kThreadsPerBlock < packets)
                    v[u] = xRow[p + static_cast<uint64_t>(u) * kThreadsPerBlock];
            }
#pragma unroll
            for (int u = 0; u < kWideStatisticsPackets; ++u) {
                if (p + static_cast<uint64_t>(u) * kThreadsPerBlock >= packets)
                    break;
                const T* values = reinterpret_cast<const T*>(&v[u]);
#pragma unroll
                for (int e = 0; e < E; e += 2)
                    sum += toFloat(values[e]) + toFloat(values[e + 1]);
            }
        }
        const float rowTotal = blockSum(sum, partial);
        const float mean = centered ? rowTotal * invFeatures : 0.0f;

        float squares = 0.0f;
        for (uint64_t p = threadIdx.x; p < packets; p += static_cast<uint64_t>(kWideStatisticsPackets) * kThreadsPerBlock) {
            uint4 v[kWideStatisticsPackets];
#pragma unroll
            for (int u = 0; u < kWideStatisticsPackets; ++u) {
                if (p + static_cast<uint64_t>(u) * kThreadsPerBlock < packets)
                    v[u] = xRow[p + static_cast<uint64_t>(u) * kThreadsPerBlock];
            }
#pragma unroll
            for (int u = 0; u < kWideStatisticsPackets; ++u) {
                if (p + static_cast<uint64_t>(u) * kThreadsPerBlock >= packets)
                    break;
                const T* values = reinterpret_cast<const T*>(&v[u]);
#pragma unroll
                for (int e = 0; e < E; e += 2) {
                    const float a = toFloat(values[e]) - mean;
                    const float b = toFloat(values[e + 1]) - mean;
                    squares += a * a + b * b;
                }
            }
        }
        const float invStd = rsqrtf(blockSum(squares, partial) * invFeatures + epsilon);

        uint4* yRow = y + row * packets;
        const uint64_t affineOffset = static_cast<uint64_t>(static_cast<uint32_t>(row) / rowsPerScale) * packets * E;
        const float* rowScale = scale + affineOffset;
        const float* rowBias = bias != nullptr ? bias + affineOffset : nullptr;
        for (uint64_t p = threadIdx.x; p < packets; p += static_cast<uint64_t>(kWideOutputPackets) * kThreadsPerBlock) {
            uint4 v[kWideOutputPackets];
            alignas(16) float packetScale[kWideOutputPackets][E];
            alignas(16) float packetBias[kWideOutputPackets][E];
#pragma unroll
            for (int u = 0; u < kWideOutputPackets; ++u) {
                const uint64_t q = p + static_cast<uint64_t>(u) * kThreadsPerBlock;
                if (q < packets) {
                    v[u] = xRow[q];
#pragma unroll
                    for (int e = 0; e < E; e += 4) {
                        *reinterpret_cast<float4*>(packetScale[u] + e) = *reinterpret_cast<const float4*>(rowScale + q * E + e);
                        *reinterpret_cast<float4*>(packetBias[u] + e) =
                            rowBias != nullptr ? *reinterpret_cast<const float4*>(rowBias + q * E + e) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
            }
#pragma unroll
            for (int u = 0; u < kWideOutputPackets; ++u) {
                const uint64_t q = p + static_cast<uint64_t>(u) * kThreadsPerBlock;
                if (q >= packets)
                    break;
                const T* values = reinterpret_cast<const T*>(&v[u]);
                alignas(16) float normalized[E];
#pragma unroll
                for (int e = 0; e < E; ++e)
                    normalized[e] = (toFloat(values[e]) - mean) * invStd * packetScale[u][e] + packetBias[u][e];
                //@stitch early ;; (row * packets + q) * E ;; q * E
                //@stitch store ;; y ;; (row * packets + q) * E ;; normalized[*]
                yRow[q] = toPacket<T>(normalized);
                //@stitch end
            }
        }
        if (threadIdx.x == 0) {
            if (meanOut != nullptr)
                meanOut[row] = mean;
            if (invStdOut != nullptr)
                invStdOut[row] = invStd;
        }
    }
}

// Every other row: a width that is not whole 16-byte packets, tensors not 16-byte aligned, or an output type other
// than the input's. One value a load: a warp a row up to 1024 features (eight rows a block), a block a row past that.
// The row is read three times (its sum, the squares about the mean, the output); after the first read it comes from
// the cache.
template <typename TIn, typename TOut, bool BLOCK_ROW>
__global__ void __launch_bounds__(256) normElements(const TIn* __restrict__ x,
                                                    TOut* __restrict__ y,
                                                    const float* __restrict__ scale,
                                                    const float* __restrict__ bias,
                                                    float* __restrict__ meanOut,
                                                    float* __restrict__ invStdOut,
                                                    uint32_t rows,
                                                    uint64_t features,
                                                    float invFeatures,
                                                    float epsilon,
                                                    uint32_t rowsPerScale,
                                                    bool centered) {
    constexpr uint32_t kRowThreads = BLOCK_ROW ? kThreadsPerBlock : 32;
    __shared__ float partial[kThreadsPerBlock / 32];
    const uint32_t t = threadIdx.x % kRowThreads;
    const uint64_t row = BLOCK_ROW ? static_cast<uint64_t>(blockIdx.x)
                                   : static_cast<uint64_t>(blockIdx.x) * (kThreadsPerBlock / 32) + threadIdx.x / 32;
    if (!BLOCK_ROW && row >= rows)
        return;  // a warp leaves together; the block form has exactly one block a row
    auto reduce = [&](float value) {
        if constexpr (BLOCK_ROW)
            return blockSum(value, partial);
        else
            return rowSum<32>(value, 0xffffffffu);
    };

    const TIn* xRow = x + row * features;
    float sum = 0.0f;
    for (uint64_t j = t; j < features; j += kRowThreads)
        sum += toFloat(xRow[j]);
    const float rowTotal = reduce(sum);
    const float mean = centered ? rowTotal * invFeatures : 0.0f;

    float squares = 0.0f;
    for (uint64_t j = t; j < features; j += kRowThreads) {
        const float d = toFloat(xRow[j]) - mean;
        squares += d * d;
    }
    const float invStd = rsqrtf(reduce(squares) * invFeatures + epsilon);

    TOut* yRow = y + row * features;
    const uint64_t affineOffset = static_cast<uint64_t>(static_cast<uint32_t>(row) / rowsPerScale) * features;
    const float* rowScale = scale + affineOffset;
    if (bias != nullptr) {
        const float* rowBias = bias + affineOffset;
        for (uint64_t j = t; j < features; j += kRowThreads) {
            //@stitch early ;; row * features + j ;; j
            const float normalized = (toFloat(xRow[j]) - mean) * invStd * rowScale[j] + rowBias[j];
            //@stitch store ;; y ;; row * features + j ;; normalized
            yRow[j] = fromFloat<TOut>(normalized);
            //@stitch end
        }
    } else {
        for (uint64_t j = t; j < features; j += kRowThreads) {
            //@stitch early ;; row * features + j ;; j
            const float normalized = (toFloat(xRow[j]) - mean) * invStd * rowScale[j];
            //@stitch store ;; y ;; row * features + j ;; normalized
            yRow[j] = fromFloat<TOut>(normalized);
            //@stitch end
        }
    }
    if (t == 0) {
        if (meanOut != nullptr)
            meanOut[row] = mean;
        if (invStdOut != nullptr)
            invStdOut[row] = invStd;
    }
}

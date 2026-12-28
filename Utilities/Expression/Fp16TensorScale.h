#pragma once

// Tensor-wide scaling for FP16 GEMM operands, delayed: a tensor stored for an FP16 GEMM holds its values times 2^e, one e
// for the whole tensor, chosen from the largest magnitude (amax) its previous write saw. The write that stores it records
// its own amax, so it is one pass over the values, and the next write's e follows from it.
//
// Why FP16 and why delayed: FP16 GEMMs run at BF16's rate and FP16 holds 3 more bits of mantissa (TF32's), but its range
// (normals from 2^-14 to 65504) is what keeps it out of training. A power of two per tensor moves that range to where the
// tensor is. e puts the amax in [2^(kAmaxExponent - 1), 2^kAmaxExponent) = [32, 64): a value may grow about 1000 times (to
// 65504) in one step before it saturates, and values down to 2^-20 of the amax keep all 11 bits. A power of two loses
// nothing. FP8's E4M3 has about 18 binades in all, which is why delayed scaling is risky there; FP16 has about 30.
//
// A value the write finds past 65504 after its power is stored as 65504 (with its sign), not as infinity; the amax it
// records is the value's own, so the next write backs off. A value that is not finite stays as it is, and an amax that is
// not finite (or 0) keeps the exponent: a write of a tensor of NaN does not move it.
//
// A write with no previous write to go by is made twice (Fp16TensorStoreKernel::runWithOwnScale): the first pass finds the
// amax, the second stores under its exponent. That is a tensor's first write (one pass alone would store with e = 0, the
// values as they are: a gradient of 1e-9 as 0), the one write of frozen or inference weights, and a write of values that
// do not continue the last one's (weights loaded). It costs one more pass, once.
//
// What a stored tensor carries:
//   - Its state (State), the store's own from write to write: the exponent the next write stores with, and, for the write
//     in progress, the blocks that have finished and each block's amax. Each block of the store reduces its own amax in
//     shared memory and leaves it in its own slot; the last block to finish (one atomic add a block) reads the slots and
//     sets the next write's exponent. A write of a tensor is one kernel, and one at a time.
//   - Its scale (Scale), written by each write beside the values and read with them: the exponent those values were
//     stored with. It travels with the copy, as an FP8 copy's block scales travel with theirs, to whatever GEMM reads the
//     copy, in whatever plan (a copy kept from a forward for its backward keeps the scale it was stored with).
//
// The GEMM: cuBLASLt takes no tensor-wide scales for FP16 operands (its A/B scale pointers are FP8's), so the scales go
// into alpha, read from the device (CUBLASLT_POINTER_MODE_DEVICE, beta from the device too):
//   D = alpha (A' B'),  A' = A 2^eA, B' = B 2^eB  =>  alpha = 2^-(eA + eB)
// The GEMM's stage makes alpha of its two operands' scales in a launch of one thread before it (launchFp16ScaledGemmFactors,
// MatmulScalarKernel.h): nothing on the host reads an exponent.

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <string>

namespace ThorImplementation::Fp16TensorScale {

// e puts the amax under 2^kAmaxExponent, at or above half of it.
inline constexpr int32_t kAmaxExponent = 6;
// e's range: 2^e is a normal FP32 for every e in it. The least the rule gives is kAmaxExponent - 128 (an amax in FP32's
// last binade).
inline constexpr int32_t kLeastExponent = -126;
inline constexpr int32_t kGreatestExponent = 127;
// FP16's largest finite value: a value past it after its power is stored as it.
inline constexpr float kFp16Largest = 65504.0F;

// The exponent of the write after one whose amax has these bits (an FP32's, sign cleared): the one that puts the amax in
// [2^(kAmaxExponent - 1), 2^kAmaxExponent), within [kLeastExponent, kGreatestExponent]. `current` for an amax of 0 or one
// that is not finite (bits from 0x7F800000 up: infinity, NaN).
[[nodiscard]] __host__ __device__ inline int32_t nextExponent(uint32_t amax_bits, int32_t current) {
    if (amax_bits == 0U || amax_bits >= 0x7F800000U) return current;
    const int32_t biased = static_cast<int32_t>(amax_bits >> 23);
    int32_t above;  // amax < 2^above, amax >= 2^(above - 1)
    if (biased != 0) {
        above = biased - 126;
    } else {
        // A subnormal: m 2^-149, m < 2^23.
#ifdef __CUDA_ARCH__
        const int32_t bits = 32 - __clz(static_cast<int32_t>(amax_bits));
#else
        const int32_t bits = 32 - __builtin_clz(amax_bits);
#endif
        above = bits - 149;
    }
    const int32_t exponent = kAmaxExponent - above;
    return exponent < kLeastExponent ? kLeastExponent : exponent > kGreatestExponent ? kGreatestExponent : exponent;
}

// The bits of |value| as nextExponent takes them: infinity and NaN order above every finite magnitude.
[[nodiscard]] __host__ __device__ inline uint32_t magnitudeBits(float value) {
    uint32_t bits = 0;
    memcpy(&bits, &value, sizeof(bits));
    return bits & 0x7FFFFFFFU;
}

// A tensor's state, at the start of its State buffer (State::bytes). Zero bytes are a tensor not yet written, whose first
// write is made twice.
struct alignas(16) Record {
    int32_t next_exponent = 0;  // the exponent the next write stores with
    int32_t exponent = 0;       // the exponent the stored values were stored with
    uint32_t amax_bits = 0;     // the amax the last write saw (magnitudeBits)
    uint32_t arrivals = 0;      // blocks of the write in progress that have finished; 0 between writes
};
static_assert(sizeof(Record) == 16);

// A tensor's State buffer: the Record, then a slot for each block of the store's launch (its amax's bits).
struct State {
    [[nodiscard]] static uint64_t bytes(uint64_t blocks) { return sizeof(Record) + 4 * blocks; }
};

// A stored copy's scale: a tensor of kScaleElements UINT32, written by the write that stores the copy.
struct Scale {
    int32_t exponent = 0;    // the copy holds its values times 2^exponent
    uint32_t amax_bits = 0;  // the amax of the values (magnitudeBits), for whoever wants to know
    uint32_t unused[2] = {0, 0};
};
inline constexpr uint64_t kScaleElements = 4;
static_assert(sizeof(Scale) == 4 * kScaleElements);

// The alpha of a GEMM of copies stored with exponents eA and eB: 2^-(eA + eB), a normal FP32 (the sum is kept in FP32's
// normal exponents; exponents the rule gives to finite tensors whose product is finite stay inside them).
[[nodiscard]] __host__ __device__ inline float gemmAlpha(int32_t eA, int32_t eB) {
    int32_t power = -(eA + eB);
    power = power < -126 ? -126 : power > 127 ? 127 : power;
    const uint32_t bits = static_cast<uint32_t>(power + 127) << 23;
    float alpha = 0.0F;
    memcpy(&alpha, &bits, sizeof(alpha));
    return alpha;
}

// A GEMM's alpha and beta on the device, as cuBLASLt reads them: a tensor of two FP32.
inline constexpr uint64_t kGemmFactorElements = 2;

// The text of nextExponent and of the store's magnitude and saturation for a JIT kernel (a test holds the kernel to the
// functions here: Fp16TensorStoreTest).
[[nodiscard]] std::string deviceText();

}  // namespace ThorImplementation::Fp16TensorScale

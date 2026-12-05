#pragma once

#include <cstdint>
#include <string>

namespace ThorImplementation {

// Thor's dropout mask: the one definition every dropout user shares (Expression::dropout, ExprOp::DROPOUT, fused into
// any pointwise stage; the standalone DropOut layer; FullyConnected's and Attention's output dropout).
//
// Element i of a tensor (its flat row-major index) belongs to group i / 4. Philox4x32-10 with key = the seed and
// counter = (group, sequence) gives four 32-bit words; word i % 4 is element i's. It is kept when
// (word + 1) * 2^-32 > p, compared in FP32 (p rounded to FP32 first), and then scaled by 1 / (1 - p) in FP32; a dropped
// element is 0. Nothing depends on the launch: a kernel that evaluates four consecutive
// elements of one group computes one Philox call for them, and backward regenerates the forward's mask from the same
// seed and sequence.
//
// The seed and the sequence are 64-bit (DropOutRuntimeState uploads them each forward and advances the sequence).

inline constexpr uint32_t kDropOutPhiloxM0 = 0xD2511F53U;
inline constexpr uint32_t kDropOutPhiloxM1 = 0xCD9E8D57U;
inline constexpr uint32_t kDropOutPhiloxW0 = 0x9E3779B9U;
inline constexpr uint32_t kDropOutPhiloxW1 = 0xBB67AE85U;

struct DropOutPhiloxWords {
    uint32_t x;
    uint32_t y;
    uint32_t z;
    uint32_t w;
};

// The host reference: the four words of a group.
inline DropOutPhiloxWords dropOutPhilox(uint64_t group, uint64_t seed, uint64_t sequence) {
    uint32_t c0 = static_cast<uint32_t>(group);
    uint32_t c1 = static_cast<uint32_t>(group >> 32U);
    uint32_t c2 = static_cast<uint32_t>(sequence);
    uint32_t c3 = static_cast<uint32_t>(sequence >> 32U);
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32U);
    for (int round = 0; round < 10; ++round) {
        const uint64_t p0 = static_cast<uint64_t>(kDropOutPhiloxM0) * c0;
        const uint64_t p1 = static_cast<uint64_t>(kDropOutPhiloxM1) * c2;
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32U);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32U);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        const uint32_t n0 = hi1 ^ c1 ^ k0;
        const uint32_t n2 = hi0 ^ c3 ^ k1;
        c0 = n0;
        c1 = lo1;
        c2 = n2;
        c3 = lo0;
        if (round != 9) {
            k0 += kDropOutPhiloxW0;
            k1 += kDropOutPhiloxW1;
        }
    }
    return DropOutPhiloxWords{c0, c1, c2, c3};
}

// The host reference: whether element `index` is kept.
inline bool dropOutKeeps(uint64_t index, uint64_t seed, uint64_t sequence, float probability) {
    const DropOutPhiloxWords words = dropOutPhilox(index >> 2U, seed, sequence);
    const uint32_t lane = static_cast<uint32_t>(index & 3U);
    const uint32_t bits = lane == 0 ? words.x : lane == 1 ? words.y : lane == 2 ? words.z : words.w;
    const float unit = (static_cast<float>(bits) + 1.0f) * 2.3283064365386963e-10f;
    return unit > probability;
}

// The scale of a kept element.
inline float dropOutKeptScale(float probability) { return probability < 1.0f ? 1.0f / (1.0f - probability) : 0.0f; }

// The device functions, as source for the JIT emitters: thor_dropout_keeps(index, seed, sequence, probability).
// Inlined, the four calls for the elements of one group compute the same Philox call, and the compiler keeps one.
inline std::string dropOutMaskDeviceSource() {
    return R"cuda(
struct ThorDropOutWords { unsigned int x; unsigned int y; unsigned int z; unsigned int w; };
__device__ __forceinline__ ThorDropOutWords thor_dropout_philox(unsigned long long group, unsigned long long seed,
                                                                unsigned long long sequence) {
  unsigned int c0 = static_cast<unsigned int>(group);
  unsigned int c1 = static_cast<unsigned int>(group >> 32);
  unsigned int c2 = static_cast<unsigned int>(sequence);
  unsigned int c3 = static_cast<unsigned int>(sequence >> 32);
  unsigned int k0 = static_cast<unsigned int>(seed);
  unsigned int k1 = static_cast<unsigned int>(seed >> 32);
#pragma unroll
  for (int round = 0; round < 10; ++round) {
    const unsigned int hi0 = __umulhi(0xD2511F53U, c0);
    const unsigned int lo0 = 0xD2511F53U * c0;
    const unsigned int hi1 = __umulhi(0xCD9E8D57U, c2);
    const unsigned int lo1 = 0xCD9E8D57U * c2;
    const unsigned int n0 = hi1 ^ c1 ^ k0;
    const unsigned int n2 = hi0 ^ c3 ^ k1;
    c0 = n0;
    c1 = lo1;
    c2 = n2;
    c3 = lo0;
    if (round != 9) {
      k0 += 0x9E3779B9U;
      k1 += 0xBB67AE85U;
    }
  }
  ThorDropOutWords words = {c0, c1, c2, c3};
  return words;
}
__device__ __forceinline__ bool thor_dropout_keeps(unsigned long long index, unsigned long long seed,
                                                   unsigned long long sequence, float probability) {
  const ThorDropOutWords words = thor_dropout_philox(index >> 2, seed, sequence);
  const unsigned int lane = static_cast<unsigned int>(index & 3ULL);
  const unsigned int bits = lane == 0U ? words.x : (lane == 1U ? words.y : (lane == 2U ? words.z : words.w));
  return (static_cast<float>(bits) + 1.0f) * 2.3283064365386963e-10f > probability;
}
)cuda";
}

}  // namespace ThorImplementation

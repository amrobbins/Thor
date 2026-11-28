#pragma once

// Seeds for everything random in a network (weight initializers first; dropout and data order to follow), derived from
// one network seed so that a seeded network is bitwise the same run to run and on any machine.
//
// A derived seed is the network's seed mixed with a stable identity (the layer's position in its network, the
// parameter's name), never with the stamp, the GPU, the thread or the time: every stamp of a placement gets the same
// values. Random values are counter-based: value i of a stream is a hash of (seed, i), so they do not depend on how
// many threads fill them or in what order.

#include <chrono>
#include <cstdint>
#include <mutex>
#include <random>
#include <string_view>
#include <unordered_map>

namespace ThorImplementation {

// The SplitMix64 finalizer: a bijection of 64-bit words with good avalanche.
inline uint64_t splitMix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// A seed for a part identified by `identity` within what `seed` seeds.
inline uint64_t deriveSeed(uint64_t seed, uint64_t identity) { return splitMix64(seed ^ splitMix64(identity)); }

// FNV-1a: a stable 64-bit identity for a name (the same in every process and on every platform).
inline uint64_t stableNameHash(std::string_view name) {
    uint64_t hash = 0xCBF29CE484222325ULL;
    for (unsigned char c : name) {
        hash ^= c;
        hash *= 0x100000001B3ULL;
    }
    return hash;
}

// The 64 random bits of value `index` of the stream `seed` (the SplitMix64 sequence started at seed).
inline uint64_t counterRandomBits(uint64_t seed, uint64_t index) { return splitMix64(seed + (index + 1) * 0x9E3779B97F4A7C15ULL); }

// 24 random bits as a float in [0, 1).
inline float unitIntervalFloat(uint64_t randomBits) { return static_cast<float>(randomBits >> 40) * 0x1p-24f; }

// A seed from the process's entropy, for a network placed without one.
inline uint64_t entropySeed() {
    std::random_device device;
    const uint64_t high = static_cast<uint64_t>(device()) << 32;
    const uint64_t low = static_cast<uint64_t>(device());
    const uint64_t time = static_cast<uint64_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count());
    return splitMix64(high ^ low ^ splitMix64(time));
}

// A seed chosen when a layer is stamped, for a callback built before (an expression's prepare): one seed for each
// GPU, since a placement has one stamp a GPU. Shared by the API layer, which sets it at stamp, and the callback, which
// reads it for its tensors' device.
class StampSeedsByDevice {
   public:
    void set(int32_t device, int64_t seed) {
        std::lock_guard<std::mutex> lock(mutex);
        seeds[device] = seed;
    }
    // The stamp's seed for the device; 0 if no stamp set one (a prepare outside a placement, which does not run).
    [[nodiscard]] int64_t get(int32_t device) const {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = seeds.find(device);
        return it == seeds.end() ? 0 : it->second;
    }

   private:
    mutable std::mutex mutex;
    std::unordered_map<int32_t, int64_t> seeds;
};

}  // namespace ThorImplementation

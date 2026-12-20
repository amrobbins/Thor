#include "Utilities/Expression/RopeFrequencies.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ThorImplementation {

std::vector<double> ropeStaticFrequencies(const RopeAttributes& rope, uint64_t rotary_dim, bool long_rope_long_factors) {
    const double R = static_cast<double>(rotary_dim);
    const double base = rope.base;
    const double orig = static_cast<double>(rope.original_max_position_embeddings);
    std::vector<double> freq(rotary_dim / 2);
    for (uint64_t pair = 0; pair < rotary_dim / 2; ++pair) {
        const double i = static_cast<double>(pair);
        const double inv_freq = std::pow(base, -2.0 * i / R);
        double f = inv_freq;
        switch (rope.scaling_kind) {
            case RotaryScalingKind::None:
                break;
            case RotaryScalingKind::Linear:
                f = inv_freq / rope.scaling_factor;
                break;
            case RotaryScalingKind::Yarn: {
                const double two_pi = 6.283185307179586477;
                const double log_base = std::log(base);
                double low = std::floor(R * std::log(orig / (rope.yarn_beta_fast * two_pi)) / (2.0 * log_base));
                double high = std::ceil(R * std::log(orig / (rope.yarn_beta_slow * two_pi)) / (2.0 * log_base));
                low = std::max(low, 0.0);
                high = std::min(high, R - 1.0);
                if (low == high) {
                    high += 0.001;
                }
                const double ramp = std::min(std::max((i - low) / (high - low), 0.0), 1.0);
                f = (inv_freq / rope.scaling_factor) * ramp + inv_freq * (1.0 - ramp);
                break;
            }
            case RotaryScalingKind::LongRope: {
                const std::vector<double>& factors = long_rope_long_factors ? rope.long_rope_long_factors : rope.long_rope_short_factors;
                if (pair >= factors.size()) {
                    throw std::runtime_error("LongRoPE factor list is shorter than rotary_dim / 2.");
                }
                f = inv_freq / factors[pair];
                break;
            }
            case RotaryScalingKind::Llama3: {
                const double wavelen = 6.283185307179586477 / inv_freq;
                const double low_freq_wavelen = orig / rope.llama3_low_freq_factor;
                const double high_freq_wavelen = orig / rope.llama3_high_freq_factor;
                if (wavelen > low_freq_wavelen) {
                    f = inv_freq / rope.scaling_factor;
                } else if (wavelen >= high_freq_wavelen) {
                    const double smooth =
                        (orig / wavelen - rope.llama3_low_freq_factor) / (rope.llama3_high_freq_factor - rope.llama3_low_freq_factor);
                    f = (1.0 - smooth) * (inv_freq / rope.scaling_factor) + smooth * inv_freq;
                }
                break;
            }
            case RotaryScalingKind::DynamicNTK:
                throw std::runtime_error("DynamicNTK RoPE frequencies depend on the runtime sequence length.");
        }
        freq[pair] = f;
    }
    return freq;
}

std::vector<std::pair<float, float>> ropeTurnsPerPosition(const RopeAttributes& rope, uint64_t rotary_dim, bool long_rope_long_factors) {
    const std::vector<double> freq = ropeStaticFrequencies(rope, rotary_dim, long_rope_long_factors);
    std::vector<std::pair<float, float>> turns;
    turns.reserve(freq.size());
    for (const double f : freq) {
        const long double t = static_cast<long double>(f) / 6.283185307179586476925286766559L;
        const float hi = static_cast<float>(t);
        turns.emplace_back(hi, static_cast<float>(t - static_cast<long double>(hi)));
    }
    return turns;
}

RopeAttributes ropeWithDynamicNtkResolved(const RopeAttributes& rope, uint64_t rotary_dim, uint64_t sequence_length) {
    if (rope.scaling_kind != RotaryScalingKind::DynamicNTK) {
        throw std::runtime_error("ropeWithDynamicNtkResolved requires DynamicNTK RoPE.");
    }
    const long double seq_len = std::max<long double>(
        static_cast<long double>(sequence_length) + static_cast<long double>(std::max<int64_t>(0, rope.position_offset)), 1.0L);
    const long double orig = static_cast<long double>(rope.original_max_position_embeddings);
    RopeAttributes scaled = rope;
    scaled.scaling_kind = RotaryScalingKind::None;
    if (seq_len > orig && rotary_dim > 2) {
        const long double factor = static_cast<long double>(rope.scaling_factor);
        const long double ratio = factor * seq_len / orig - (factor - 1.0L);
        const long double R = static_cast<long double>(rotary_dim);
        scaled.base = static_cast<double>(static_cast<long double>(rope.base) * std::pow(ratio, R / (R - 2.0L)));
    }
    return scaled;
}

}  // namespace ThorImplementation

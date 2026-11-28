#include "Glorot.h"

#include "DeepLearning/Implementation/ThorError.h"

#include <cmath>
using namespace std;

namespace ThorImplementation {

Glorot::Glorot(Mode mode) : mode(mode) { THOR_THROW_IF_FALSE(mode == Mode::UNIFORM || mode == Mode::NORMAL); }

void Glorot::initialize(Stream initStream) {
    if (mode == Mode::UNIFORM) {
        initializeUniform(initStream);
    } else {
        initializeNormal(initStream);
    }
}

// Value i is a hash of (seed, i): the same seed gives the same weights for any thread count.
void Glorot::initializeUniform(Stream initStream) {
    const uint64_t seed = resolveSeed();
    const float fanInOutTerm = static_cast<float>(sqrt(6.0 / static_cast<double>(layerFanIn + layerFanOut)));
    fillWeights(initStream, [seed, fanInOutTerm](uint64_t i) {
        const float d = 2.0f * unitIntervalFloat(counterRandomBits(seed, i)) - 1.0f;  // [-1, 1)
        return d * fanInOutTerm;
    });
}

void Glorot::initializeNormal(Stream initStream) {
    const uint64_t seed = resolveSeed();
    const double standardDeviation = sqrt(2.0 / static_cast<double>(layerFanIn + layerFanOut));
    fillWeights(initStream, [seed, standardDeviation](uint64_t i) {
        // Box-Muller from two 24-bit uniforms of one hash: u1 in (0, 1), u2 in [0, 1).
        const uint64_t bits = counterRandomBits(seed, i);
        const double u1 = (static_cast<double>(bits >> 40) + 0.5) * 0x1p-24;
        const double u2 = static_cast<double>((bits >> 16) & 0xFFFFFFULL) * 0x1p-24;
        const double z = sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
        return static_cast<float>(standardDeviation * z);
    });
}

shared_ptr<Initializer> Glorot::clone() { return make_shared<Glorot>(*this); }

}  // namespace ThorImplementation

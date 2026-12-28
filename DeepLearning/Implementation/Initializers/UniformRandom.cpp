#include "DeepLearning/Implementation/Initializers/UniformRandom.h"

#include "DeepLearning/Implementation/ThorError.h"
using namespace std;

namespace ThorImplementation {

UniformRandom::UniformRandom(float maxValue, float minValue) : maxValue(maxValue), minValue(minValue) {
    THOR_THROW_IF_FALSE(isfinite(maxValue));
    THOR_THROW_IF_FALSE(isfinite(minValue));
    THOR_THROW_IF_FALSE(maxValue >= minValue);
}

void UniformRandom::initialize(Stream initStream) {
    refuseRangeOutsideWeights("UniformRandom", minValue, maxValue);
    if (minValue == maxValue) {
        weights.fill(minValue, initStream);
        return;
    }
    // Value i is a hash of (seed, i): the same seed gives the same weights for any thread count.
    const uint64_t seed = resolveSeed();
    const float minimum = minValue;
    const float range = maxValue - minValue;
    fillWeights(initStream, [seed, minimum, range](uint64_t i) {
        return minimum + range * unitIntervalFloat(counterRandomBits(seed, i));
    });
}

shared_ptr<Initializer> UniformRandom::clone() { return make_shared<UniformRandom>(*this); }

}  // namespace ThorImplementation

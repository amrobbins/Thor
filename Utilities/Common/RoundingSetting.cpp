#include "Utilities/Common/RoundingSetting.h"

#include "Utilities/Common/Rounding.h"

#include <atomic>
#include <stdexcept>
#include <string>

namespace thor::rounding {

namespace {

std::atomic<unsigned int> setting{kStochasticRoundingDefault};

unsigned int bitOf(ThorImplementation::DataType dtype) {
    using ThorImplementation::DataType;
    switch (dtype) {
        case DataType::BF16:
            return kStochasticRoundingBf16;
        case DataType::FP16:
            return kStochasticRoundingFp16;
        case DataType::FP8_E4M3:
            return kStochasticRoundingE4m3;
        case DataType::FP8_E5M2:
            return kStochasticRoundingE5m2;
        default:
            throw std::invalid_argument("Stochastic rounding is a setting of BF16, FP16, FP8_E4M3 and FP8_E5M2 only.");
    }
}

}  // namespace

void setStochasticRounding(ThorImplementation::DataType dtype, bool stochastic) {
    const unsigned int bit = bitOf(dtype);
    if (stochastic)
        setting.fetch_or(bit);
    else
        setting.fetch_and(~bit);
}

bool usesStochasticRounding(ThorImplementation::DataType dtype) { return (setting.load() & bitOf(dtype)) != 0; }

unsigned int stochasticRoundingSetting() { return setting.load(); }

void resetStochasticRounding() { setting.store(kStochasticRoundingDefault); }

}  // namespace thor::rounding

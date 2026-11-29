#pragma once

#include "Utilities/Common/Rounding.h"
#include "Utilities/Common/RoundingSetting.h"

// Sets Thor's stochastic-rounding setting (RoundingSetting.h) to bits, as a user would, per dtype, for the life of the
// object; then puts back what it was.
class StochasticRoundingForTest {
   public:
    explicit StochasticRoundingForTest(unsigned int bits) : saved_(thor::rounding::stochasticRoundingSetting()) { apply(bits); }
    ~StochasticRoundingForTest() { apply(saved_); }
    StochasticRoundingForTest(const StochasticRoundingForTest &) = delete;
    StochasticRoundingForTest &operator=(const StochasticRoundingForTest &) = delete;

    static constexpr unsigned int kAll = thor::rounding::kStochasticRoundingBf16 | thor::rounding::kStochasticRoundingFp16 |
                                         thor::rounding::kStochasticRoundingE4m3 | thor::rounding::kStochasticRoundingE5m2;

   private:
    static void apply(unsigned int bits) {
        using ThorImplementation::DataType;
        thor::rounding::setStochasticRounding(DataType::BF16, (bits & thor::rounding::kStochasticRoundingBf16) != 0);
        thor::rounding::setStochasticRounding(DataType::FP16, (bits & thor::rounding::kStochasticRoundingFp16) != 0);
        thor::rounding::setStochasticRounding(DataType::FP8_E4M3, (bits & thor::rounding::kStochasticRoundingE4m3) != 0);
        thor::rounding::setStochasticRounding(DataType::FP8_E5M2, (bits & thor::rounding::kStochasticRoundingE5m2) != 0);
    }
    unsigned int saved_;
};

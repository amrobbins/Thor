#pragma once

#include "Utilities/Expression/Expression.h"

#include <cstdint>
#include <optional>

namespace ThorImplementation {

struct NewtonSchulzOrthogonalizationOptions {
    uint32_t numIterations = 5;
    double coefficientA = 3.4445;
    double coefficientB = -4.775;
    double coefficientC = 2.0315;
    double epsilon = 1.0e-8;
    // The iterations' GEMM compute dtype: FP32, TF32, BF16 or FP16 (nullopt: FP32). With BF16 or FP16 the iterate and
    // its Gram matrices are also stored in that dtype, as the reference Muon runs them (the quintic coefficients are
    // chosen to be stable in BF16); the Frobenius norm is always computed in FP32. With TF32 they stay FP32 and only
    // the GEMMs' multiplies are reduced precision.
    std::optional<DataType> computeDType = DataType::FP32;
    std::optional<DataType> outputDType = std::nullopt;
};

[[nodiscard]] Expression newtonSchulzOrthogonalize(const Expression& input,
                                                   uint64_t numRows,
                                                   uint64_t numCols,
                                                   NewtonSchulzOrthogonalizationOptions options = {});

[[nodiscard]] Expression newtonSchulzOrthogonalization(const Expression& input,
                                                       uint64_t numRows,
                                                       uint64_t numCols,
                                                       NewtonSchulzOrthogonalizationOptions options = {});

}  // namespace ThorImplementation

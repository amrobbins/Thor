#include "Utilities/Expression/NewtonSchulzOrthogonalization.h"

#include "DeepLearning/Implementation/ThorError.h"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace ThorImplementation {

namespace {

DataType matmulComputeDType(const NewtonSchulzOrthogonalizationOptions& options) {
    return options.computeDType.value_or(DataType::FP32);
}

// The dtype the iterate and its Gram matrices are stored in. TF32 is a compute-only dtype: TF32 GEMMs read and write FP32.
DataType storageDType(const NewtonSchulzOrthogonalizationOptions& options) {
    switch (matmulComputeDType(options)) {
        case DataType::BF16:
            return DataType::BF16;
        case DataType::FP16:
            return DataType::FP16;
        default:
            return DataType::FP32;
    }
}

bool storesReducedPrecision(const NewtonSchulzOrthogonalizationOptions& options) { return storageDType(options) != DataType::FP32; }

// Keeps a 16-bit iterate in its storage dtype between steps, so each GEMM's operands share one dtype.
Expression stored(const Expression& x, const NewtonSchulzOrthogonalizationOptions& options) {
    return storesReducedPrecision(options) ? x.withOutputDType(storageDType(options)) : x;
}

void validateOptions(uint64_t numRows, uint64_t numCols, const NewtonSchulzOrthogonalizationOptions& options) {
    THOR_THROW_IF_FALSE(numRows > 0);
    THOR_THROW_IF_FALSE(numCols > 0);
    THOR_THROW_IF_FALSE(std::isfinite(options.coefficientA));
    THOR_THROW_IF_FALSE(std::isfinite(options.coefficientB));
    THOR_THROW_IF_FALSE(std::isfinite(options.coefficientC));
    THOR_THROW_IF_FALSE(std::isfinite(options.epsilon));
    THOR_THROW_IF_FALSE(options.epsilon > 0.0);
    const DataType compute = matmulComputeDType(options);
    if (compute != DataType::FP32 && compute != DataType::TF32 && compute != DataType::BF16 && compute != DataType::FP16) {
        throw std::invalid_argument("Newton-Schulz orthogonalization compute dtype must be FP32, TF32, BF16 or FP16.");
    }
}

Expression normalizeByFrobeniusNorm(const Expression& input, const NewtonSchulzOrthogonalizationOptions& options) {
    // The norm is a reduction, which always accumulates in FP32; asking for FP32 also keeps a TF32 request (a GEMM-only
    // dtype) out of it.
    auto frobeniusNorm = input.reduce_norm2(/*reduction_axes=*/{}, /*squeeze_axes=*/{UINT64_MAX}, DataType::FP32);
    return input / (frobeniusNorm + Expression::constantScalar(options.epsilon));
}

Expression gram(const Expression& x, bool transposeLhs, bool transposeRhs, const NewtonSchulzOrthogonalizationOptions& options) {
    return Expression::matmul(x, x, transposeLhs, transposeRhs, matmulComputeDType(options), storageDType(options));
}

Expression leftNewtonSchulzStep(const Expression& x, const NewtonSchulzOrthogonalizationOptions& options) {
    auto xxT = gram(x, /*transpose_lhs=*/false, /*transpose_rhs=*/true, options);
    auto xxTSquared = Expression::matmul(xxT,
                                         xxT,
                                         /*transpose_lhs=*/false,
                                         /*transpose_rhs=*/false,
                                         matmulComputeDType(options),
                                         storageDType(options));
    auto polynomial =
        stored(Expression::constantScalar(options.coefficientB) * xxT + Expression::constantScalar(options.coefficientC) * xxTSquared,
               options);
    return stored(Expression::constantScalar(options.coefficientA) * x +
                      Expression::matmul(polynomial,
                                         x,
                                         /*transpose_lhs=*/false,
                                         /*transpose_rhs=*/false,
                                         matmulComputeDType(options),
                                         storageDType(options)),
                  options);
}

Expression rightNewtonSchulzStep(const Expression& x, const NewtonSchulzOrthogonalizationOptions& options) {
    auto xTx = gram(x, /*transpose_lhs=*/true, /*transpose_rhs=*/false, options);
    auto xTxSquared = Expression::matmul(xTx,
                                         xTx,
                                         /*transpose_lhs=*/false,
                                         /*transpose_rhs=*/false,
                                         matmulComputeDType(options),
                                         storageDType(options));
    auto polynomial =
        stored(Expression::constantScalar(options.coefficientB) * xTx + Expression::constantScalar(options.coefficientC) * xTxSquared,
               options);
    return stored(Expression::constantScalar(options.coefficientA) * x +
                      Expression::matmul(x,
                                         polynomial,
                                         /*transpose_lhs=*/false,
                                         /*transpose_rhs=*/false,
                                         matmulComputeDType(options),
                                         storageDType(options)),
                  options);
}

}  // namespace

Expression newtonSchulzOrthogonalize(const Expression& input,
                                     uint64_t numRows,
                                     uint64_t numCols,
                                     NewtonSchulzOrthogonalizationOptions options) {
    validateOptions(numRows, numCols, options);

    // Normalized in FP32 (spectral norm <= 1, so a 16-bit iterate cannot overflow), then stored in the iteration dtype.
    Expression x = stored(normalizeByFrobeniusNorm(input, options), options);

    // Each step works on the Gram matrix of the short side: X X^T for a wide matrix (left polynomial), X^T X for a tall
    // one (right polynomial). For a tall X the right polynomial is the left polynomial of X^T, transposed back, with the
    // same Gram matrices and GEMM sizes, so the matrix is never transposed (owner decision 2026-12-19: the former
    // transposeTallMatrices option only added transpose kernels around the same computation, and is removed).
    const bool useLeftPolynomial = numRows <= numCols;

    for (uint32_t i = 0; i < options.numIterations; ++i) {
        x = useLeftPolynomial ? leftNewtonSchulzStep(x, options) : rightNewtonSchulzStep(x, options);
    }

    if (options.outputDType.has_value()) {
        x = x.withOutputDType(options.outputDType.value());
    }
    return x;
}

Expression newtonSchulzOrthogonalization(const Expression& input,
                                         uint64_t numRows,
                                         uint64_t numCols,
                                         NewtonSchulzOrthogonalizationOptions options) {
    return newtonSchulzOrthogonalize(input, numRows, numCols, std::move(options));
}

}  // namespace ThorImplementation

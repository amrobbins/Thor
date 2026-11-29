// RoundingTestKernels.cuh's JIT compile (declared there), kept out of nvcc: the kernels' text through EquationCompiler,
// as every JIT kernel is compiled, with the embedded "thor/Rounding.h".

#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/FusedEquation.h"

#include <vector>

namespace thor_rounding_test {

std::vector<char> compileJit(const char *source, const char *kernelName, int deviceNum, bool fastMath, long long stochasticRounding) {
    ThorImplementation::EquationSignature signature = ThorImplementation::FusedEquation::buildSignature(0, deviceNum, fastMath);
    if (stochasticRounding >= 0)
        signature.stochastic_rounding = static_cast<unsigned int>(stochasticRounding);
    const std::vector<char> lto = ThorImplementation::EquationCompiler::compileToLtoIr(source, kernelName, signature);
    return ThorImplementation::EquationCompiler::linkToCubin(lto, signature);
}

unsigned int signatureStochasticRounding(int deviceNum) {
    return ThorImplementation::FusedEquation::buildSignature(0, deviceNum, false).stochastic_rounding;
}

}  // namespace thor_rounding_test

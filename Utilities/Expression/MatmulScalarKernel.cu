#include "Utilities/Expression/MatmulScalarKernel.h"

#include "Utilities/Expression/Fp16TensorScale.h"

#include <stdexcept>

namespace ThorImplementation {
namespace {

__global__ void scaleFp32DeviceScalarKernel(const float* input, float* output, float scale) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        output[0] = input[0] * scale;
    }
}

__global__ void writeFp32DeviceScalarKernel(float* output, float value) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        output[0] = value;
    }
}

__global__ void fp16ScaledGemmFactorsKernel(const int* lhs_scale, const int* rhs_scale, float* factors) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const int lhs_exponent = lhs_scale != nullptr ? lhs_scale[0] : 0;
        const int rhs_exponent = rhs_scale != nullptr ? rhs_scale[0] : 0;
        factors[0] = Fp16TensorScale::gemmAlpha(lhs_exponent, rhs_exponent);
        factors[1] = 0.0f;
    }
}

}  // namespace

void launchFp16ScaledGemmFactors(const uint32_t* lhs_scale, const uint32_t* rhs_scale, float* factors, cudaStream_t stream) {
    if (factors == nullptr) {
        throw std::runtime_error("launchFp16ScaledGemmFactors received null factors pointer.");
    }
    fp16ScaledGemmFactorsKernel<<<1, 1, 0, stream>>>(reinterpret_cast<const int*>(lhs_scale), reinterpret_cast<const int*>(rhs_scale), factors);
}

void launchScaleFp32DeviceScalar(const float* input, float* output, float scale, cudaStream_t stream) {
    if (input == nullptr || output == nullptr) {
        throw std::runtime_error("launchScaleFp32DeviceScalar received null pointer.");
    }
    scaleFp32DeviceScalarKernel<<<1, 1, 0, stream>>>(input, output, scale);
}

void launchWriteFp32DeviceScalar(float* output, float value, cudaStream_t stream) {
    if (output == nullptr) {
        throw std::runtime_error("launchWriteFp32DeviceScalar received null output pointer.");
    }
    writeFp32DeviceScalarKernel<<<1, 1, 0, stream>>>(output, value);
}

}  // namespace ThorImplementation

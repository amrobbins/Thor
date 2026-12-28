#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace ThorImplementation {

void launchScaleFp32DeviceScalar(const float* input, float* output, float scale, cudaStream_t stream);
void launchWriteFp32DeviceScalar(float* output, float value, cudaStream_t stream);
// The alpha and beta of a GEMM of tensor-scaled FP16 copies (Fp16TensorScale.h), for cuBLASLt to read from the device:
// factors[0] = 2^-(eA + eB) of the operands' scales (each a Fp16TensorScale::Scale; null for an operand stored as plain
// FP16, exponent 0), factors[1] = 0. One thread; the GEMM is queued after it on the same stream.
void launchFp16ScaledGemmFactors(const uint32_t* lhs_scale, const uint32_t* rhs_scale, float* factors, cudaStream_t stream);

}  // namespace ThorImplementation

#pragma once

#include "DeepLearning/Implementation/Tensor/DataType.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/Stream.h"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace ThorImplementation {

// Most tensors one launchSum adds (their addresses are passed by value as kernel parameters).
inline constexpr uint32_t kMaxSumSources = 64;

// The dtypes launchSum takes: FP16, BF16, FP8 E4M3, FP8 E5M2 and FP32, the dtypes of Thor's gradients. FP64 and
// integer tensors carry no gradient.
[[nodiscard]] bool isSumDataType(DataType dataType);

// dest[i] = sources[0][i] + ... + sources[count - 1][i] for i < elements, every tensor of dataType. The sum is
// accumulated in FP32 in source order and rounded once to dataType (FP8 saturates to its largest finite value, FP16
// overflows to inf), so it is the same bits every run. One source is a copy. Device pointers; dest must not overlap a
// source; 1 <= count <= kMaxSumSources; elements == 0 is a no-op. 16-byte loads and stores when every pointer is
// 16-byte aligned, element by element otherwise.
void launchSum(DataType dataType, void *dest, const void *const *sources, uint32_t count, uint64_t elements, Stream stream);

}  // namespace ThorImplementation

#pragma once

// An R / KR sum as the kernel stitcher takes it, so that what makes the reducer's input is fused into it and the input is
// never a tensor (plans/Thor_Reducer_Fusion_Scope_2026-12-24.md). The kernel is the reducer's own (KRValueKernels.cuh) at the
// shape the reducer selected for the input: nothing about selecting a reducer changes. A reduction that runs by itself is
// launched as before (KR.cu), with the kernel nvcc compiled.
//
// Fused, the values are added as they were made, in FP32: they are not rounded to the input's dtype.

#include "DeepLearning/Implementation/Tensor/DataType.h"
#include "Utilities/Expression/StitchedKernels.h"
#include "Utilities/TensorOperations/Reduction/KR/KRSegments.h"

#include <string>

namespace ThorImplementation::ReductionInternal::KR {

// Why the shape's kernel cannot be fused; empty where it can. A Pack (rows of at most 32 bytes) is not given.
[[nodiscard]] std::string whyNoFusableKRSum(const KRSegmentShape& shape, DataType input_dtype);

// The sum of each row of `input`. `shape`: as the reducer has it, in bytes of `input_dtype` (FP32, FP16 or BF16). `sums`: an
// FP32 tensor: a value a row or, for a Split, a value a chunk, of which its finishing kernel then makes the rows'.
[[nodiscard]] FusableKernel fusableKRSum(const KRSegmentShape& shape, DataType input_dtype, const std::string& input, const std::string& sums, float output_scale);

// The FP32 values it writes.
[[nodiscard]] uint64_t fusableKRSumValues(const KRSegmentShape& shape);

}  // namespace ThorImplementation::ReductionInternal::KR

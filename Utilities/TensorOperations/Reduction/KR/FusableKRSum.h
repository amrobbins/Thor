#pragma once

// An R / KR sum as the kernel stitcher takes it, so that what makes the reducer's input is fused into it and the input is
// never a tensor (plans/Thor_Reducer_Fusion_Scope_2026-12-24.md), and what reads the rows' sums a value at a time (a mean's
// division) is fused into it too, at the sums' own size: a slot of the input is up to 4 elements, one of the output is 1. The kernel is the reducer's own (KRValueKernels.cuh) at the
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

// The sum of each row of `input`. `shape`: as the reducer has it, in bytes of `input_dtype` (FP32, FP16, BF16 or FP8). `sums`: an
// FP32 tensor: a value a row, elementwise, or, for a Split, a value a chunk, which nothing but its finishing kernel reads.
[[nodiscard]] FusableKernel fusableKRSum(const KRSegmentShape& shape, DataType input_dtype, const std::string& input, const std::string& sums, float output_scale);

// A Split's finishing kernel: `sums`, a value a row and elementwise, of the `partials` fusableKRSum's writes, at output_scale.
// It is the precompiled one (KR.cu launches that where nothing is fused after it). Throws std::invalid_argument where the
// shape is no Split.
[[nodiscard]] FusableKernel fusableKRFinish(const KRSegmentShape& shape, const std::string& partials, const std::string& sums, float output_scale);

// The FP32 values it writes.
[[nodiscard]] uint64_t fusableKRSumValues(const KRSegmentShape& shape);

// The blocks its launch has: a chunk each (Split), a row each (Block), rows of a block's lanes (Group).
[[nodiscard]] uint64_t fusableKRSumBlocks(const KRSegmentShape& shape);

// The shapes a sum selected at `selected` may be fused at (StampedReducer::fusedSumShapes), timed among themselves where
// there are several, the one where there is one. `selected` first, then shapes of more blocks, three at most, each legal
// (fp8KRSegmentShapeLegal) and of at most 32 blocks a multiprocessor: for a Split its chunks halved, for a Group its lanes a
// row doubled up to 32. But a Group where the reducer itself times a Block first (krBlockFirst) is fused as that Block
// alone, not `selected`, whatever its blocks (FusableKRSum.cpp says why). A family's target stays: a Split's partials, the
// others' output. Nothing more for a Block or a Pack.
[[nodiscard]] std::vector<KRSegmentShape> fusedKRSumShapes(const KRSegmentShape& selected, uint32_t multiprocessors);

}  // namespace ThorImplementation::ReductionInternal::KR

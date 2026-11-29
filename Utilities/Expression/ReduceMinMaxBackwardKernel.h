#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"

namespace ThorImplementation {

/** Rank-sized device metadata prepared once while stamping a min/max backward scatter. */
struct ReduceMinMaxBackwardScatterPlan {
    Tensor metadata;
    uint32_t input_rank = 0;
    uint32_t reduction_rank = 0;
    uint64_t output_numel = 0;
    uint64_t input_numel = 0;
    // The reduced elements per output.
    uint64_t reduction_size = 0;
    // With single_reduced_run, the input reads [outer, reduction_size, inner_numel] (axes of extent 1 aside).
    uint64_t inner_numel = 0;
    bool single_reduced_run = false;
};

[[nodiscard]] ReduceMinMaxBackwardScatterPlan prepareReduceMinMaxBackwardScatter(
    const std::vector<uint64_t>& input_dims,
    const std::vector<uint64_t>& reduction_axes,
    const std::vector<uint64_t>& squeeze_axes,
    const TensorPlacement& placement,
    const Stream& stream);

void launchReduceMinMaxBackwardScatter(const void* grad_output,
                                       const uint32_t* arg_indices,
                                       void* grad_input,
                                       const ReduceMinMaxBackwardScatterPlan& plan,
                                       DataType grad_output_dtype,
                                       DataType grad_input_dtype,
                                       cudaStream_t stream);

/** True when launchReduceMinMaxBackwardFused can write this gradient: one run of reduced axes, a 16-byte boundary. */
[[nodiscard]] bool reduceMinMaxBackwardCanFuse(const ReduceMinMaxBackwardScatterPlan& plan, const void* grad_input);

/**
 * Writes the whole input-sized gradient in one pass: each output's upstream gradient at its winner, zero elsewhere.
 * It replaces zeroing the gradient and launchReduceMinMaxBackwardScatter where reduceMinMaxBackwardCanFuse holds.
 */
void launchReduceMinMaxBackwardFused(const void* grad_output,
                                     const uint32_t* arg_indices,
                                     void* grad_input,
                                     const ReduceMinMaxBackwardScatterPlan& plan,
                                     DataType grad_output_dtype,
                                     DataType grad_input_dtype,
                                     cudaStream_t stream);

void launchSegmentedReduceMinMaxBackwardActivePrefixZero(const void* segment_offsets,
                                                         DataType offset_dtype,
                                                         uint64_t num_segments,
                                                         void* grad_input,
                                                         uint64_t grad_input_numel,
                                                         uint64_t elements_per_value,
                                                         DataType grad_input_dtype,
                                                         cudaStream_t stream);

void launchSegmentedReduceMinMaxBackwardScatter(const void* grad_output,
                                                const void* winner_indices,
                                                DataType winner_index_dtype,
                                                void* grad_input,
                                                uint64_t output_numel,
                                                uint64_t grad_input_numel,
                                                DataType grad_output_dtype,
                                                DataType grad_input_dtype,
                                                cudaStream_t stream);

/** True when launchSegmentedMinMaxWinnerValues converts these dtypes (FP8 / FP16 / BF16 / FP32 in and out). */
[[nodiscard]] bool segmentedMinMaxWinnerValuesSupported(DataType input_dtype, DataType output_dtype);

/**
 * The segmented min / max values from SegmentedArgReducer's winners: value[i] = input[winner[i]], converted exactly as
 * SegmentedReducer stores its FP32 result (so the same bits for the same winner value), and SegmentedReducer's empty
 * value (+inf for min, -inf for max, then converted) where winner[i] is the sentinel. Not part of the reducers.
 */
void launchSegmentedMinMaxWinnerValues(const void* input,
                                       DataType input_dtype,
                                       const void* winner_indices,
                                       DataType winner_index_dtype,
                                       void* value_output,
                                       DataType value_output_dtype,
                                       uint64_t output_numel,
                                       bool minimum,
                                       cudaStream_t stream);

/** True when launchSegmentedReduceMinMaxBackwardFused can write this gradient (a 16-byte boundary, a float type). */
[[nodiscard]] bool segmentedReduceMinMaxBackwardCanFuse(const void* grad_input, DataType grad_dtype);

/**
 * The segmented min / max gradient's active prefix [0, offsets[B] x D) in one pass: each element is its segment's
 * upstream gradient where it is the winner, zero elsewhere. Rows past offsets[B] are untouched. It replaces
 * launchSegmentedReduceMinMaxBackwardActivePrefixZero followed by launchSegmentedReduceMinMaxBackwardScatter.
 */
void launchSegmentedReduceMinMaxBackwardFused(const void* grad_output,
                                              const void* winner_indices,
                                              DataType winner_index_dtype,
                                              const void* segment_offsets,
                                              DataType offset_dtype,
                                              uint64_t num_segments,
                                              void* grad_input,
                                              uint64_t capacity_rows,
                                              uint64_t elements_per_value,
                                              DataType grad_dtype,
                                              cudaStream_t stream);

}  // namespace ThorImplementation

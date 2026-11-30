#pragma once

#include "DeepLearning/Implementation/Tensor/StridedSpan.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/BatchedMatmulPlan.h"

#include <array>
#include <cstdint>
#include <optional>

namespace ThorImplementation {

// A plain matmul of a row by a column (M = N = 1): one dot product of length K for each batch entry, as an einsum
// such as bd,bd->b or bhd,bhd->bh lowers to. cuBLASLt runs these at a fixed rate of dot products rather than at the
// read rate: 262144 dots of 256 took 350 / 368 us in BF16 / FP16 where the copy rate moves their bytes in 174 us, and
// 262144 dots of 128 took 196 us in FP32 against 174 (thor_einsum_benchmark, 1757). This kernel reads the two operands
// once, at the read rate, and writes one value per dot.
//
// The product is accumulated in FP32 in a fixed order (each thread over its stride of K, then a tree over the threads of
// a dot), so results repeat bit for bit; the output is rounded to nearest once. Batch axes may have any strides,
// zero (broadcast) included; K may have any stride (16-byte vectors when both K strides are 1 and the addresses, the
// batch strides and K allow it, single elements otherwise).
struct BatchedDotPlan {
    static constexpr uint32_t kMaxBatchRank = 4;
    static constexpr uint32_t kThreads = 256;
    // Fewer dots than this stay on cuBLASLt: they cannot give the kernel's threads enough independent work.
    static constexpr uint64_t kMinRows = 512;

    DataType input_dtype = DataType::FP32;
    DataType output_dtype = DataType::FP32;
    uint64_t rows = 0;
    uint64_t k = 0;
    // Batch axes, outermost first, extent-one axes dropped and mergeable neighbours merged. Strides in elements.
    uint32_t batch_rank = 0;
    std::array<uint64_t, kMaxBatchRank> extents{};
    std::array<uint64_t, kMaxBatchRank> lhs_strides{};
    std::array<uint64_t, kMaxBatchRank> rhs_strides{};
    uint64_t lhs_k_stride = 1;
    uint64_t rhs_k_stride = 1;
    // Elements a load moves (16 bytes at most); 1 is the single-element path, which takes the K strides.
    uint32_t vector_elements = 1;
    // Threads that share one dot: a power of two, at most kThreads.
    uint32_t threads_per_row = 1;
    uint32_t blocks = 1;
    float alpha = 1.0f;

    bool operator==(const BatchedDotPlan& other) const = default;
};

// The plan for `layout` (a plain matmul of these spans into `output`) when it is a batched dot product that this
// kernel takes: M = N = 1, at least kMinRows dots, inputs of one dtype and output each FP32, FP16 or BF16, a dense
// output and at most kMaxBatchRank batch axes once merged. Otherwise nothing, and the matmul stays on cuBLASLt.
[[nodiscard]] std::optional<BatchedDotPlan> planBatchedDot(const BatchedMatmulLayoutPlan& layout,
                                                           const StridedSpan& lhs,
                                                           const StridedSpan& rhs,
                                                           const Tensor& output,
                                                           double alpha);

// One launch, stream-ordered, no allocation or synchronization. The spans and output must have the layouts, dtypes
// and alignment the plan was made for.
void launchBatchedDot(const BatchedDotPlan& plan,
                      const StridedSpan& lhs,
                      const StridedSpan& rhs,
                      const Tensor& output,
                      Stream stream);

}  // namespace ThorImplementation

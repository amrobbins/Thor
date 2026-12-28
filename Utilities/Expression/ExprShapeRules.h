#pragma once

// Shape rules shared by the expression shape walkers: the GEMM-lowering pass's (GemmPatternRewrite.cpp) and the fused
// stage's (StageCostAccounting.cpp), AutoDiff's forward dims pass, and the stages' own output dims. One rule per op, so the walkers
// agree.

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "Utilities/Expression/Expression.h"

namespace ThorImplementation {

// One node's output dims from its operands' dims (node_dims, indexed by node): the rule each shape walker applies to
// every op but the leaves (INPUT and the three scalars), whose dims each walker supplies. The strictest of the walkers'
// checks.
[[nodiscard]] std::vector<uint64_t> inferNodeOutputDims(const PhysicalExpression& expr,
                                                        uint32_t node_idx,
                                                        const std::vector<std::vector<uint64_t>>& node_dims);

// Each output's dims of a whole expression, from its tensor inputs' dims by name (scalars are {1}), by the same rules.
// For callers outside the shape walkers, such as a layer checking that its epilogue keeps its output's shape. Throws
// std::runtime_error where a rule does (a reshape to another element count, for one).
[[nodiscard]] std::vector<std::vector<uint64_t>> inferOutputDims(
    const PhysicalOutputs& outputs, const std::unordered_map<std::string, std::vector<uint64_t>>& input_dims);

// EMBEDDING_LOOKUP: the indices' dims with the embedding width appended; weights are [vocabulary_size, embedding_dim].
[[nodiscard]] std::vector<uint64_t> inferEmbeddingLookupOutputDims(const std::vector<uint64_t>& index_dims,
                                                                   const std::vector<uint64_t>& weights_dims);

// TAKE_ALONG_AXIS and its backward: the gather axis of a node (reduction_axes; none or UINT64_MAX is the last axis) for
// tensors of this rank.
[[nodiscard]] uint64_t normalizedTakeAlongAxis(const ExprNode& node, uint64_t rank);

// TAKE_ALONG_AXIS: the indices' dims; input and indices have one rank and agree except on the selected axis.
[[nodiscard]] std::vector<uint64_t> inferTakeAlongAxisOutputDims(const ExprNode& node,
                                                                 const std::vector<uint64_t>& input_dims,
                                                                 const std::vector<uint64_t>& indices_dims);

// TAKE_ALONG_AXIS_BACKWARD: the indices' dims with the gather axis replaced by take_along_axis_source_length; the
// gradient has the indices' dims.
[[nodiscard]] std::vector<uint64_t> inferTakeAlongAxisBackwardOutputDims(const ExprNode& node,
                                                                         const std::vector<uint64_t>& grad_dims,
                                                                         const std::vector<uint64_t>& indices_dims);

// POOL and POOL_BACKWARD: the node's spatial axes (pool_window's length), 1 to 3. Throws where its windows are not
// well formed: a window, a stride, a padding before and a padding after for each axis, windows and strides at least 1,
// and a padding before less than its window (so that no window is of padding only).
[[nodiscard]] uint64_t poolSpatialRank(const ExprNode& node);

// POOL: [N, spatial..., C] with each spatial extent the windows that fit in the padded input
// (poolingOutputExtent, PoolingKernels.h), each of them with an input position in it.
[[nodiscard]] std::vector<uint64_t> inferPoolOutputDims(const ExprNode& node, const std::vector<uint64_t>& input_dims);

// POOL_BACKWARD: the forward input's dims (fill_dims), whose pooling has the gradient's dims.
[[nodiscard]] std::vector<uint64_t> inferPoolBackwardOutputDims(const ExprNode& node, const std::vector<uint64_t>& grad_dims);

// A maximum whose windows share input positions (a stride less than its window along some axis): its training forward
// keeps each maximum's place beside its output, and its backward reads them (PoolingKernels.h). By the node alone, so
// that a backward built before the dims are known asks its forward for the same.
[[nodiscard]] bool poolKeepsPlaces(const ExprNode& node);

// What the places a POOL keeps are stored as: UINT8 where its window has at most 255 positions, else UINT32
// (poolingPlacesDType, PoolingKernels.h).
[[nodiscard]] DataType poolPlacesDType(const ExprNode& node);

// UPSAMPLE and UPSAMPLE_BACKWARD: the node's spatial axes, 1 to 3. Throws where it is not well formed: it has either a
// whole factor or a size an axis, each at least 1, and aligns corners only where it is linear.
[[nodiscard]] uint64_t upsampleSpatialRank(const ExprNode& node);

// UPSAMPLE: [N, spatial..., C] with each spatial extent the input's times its factor, or the size.
[[nodiscard]] std::vector<uint64_t> inferUpsampleOutputDims(const ExprNode& node, const std::vector<uint64_t>& input_dims);

// UPSAMPLE_BACKWARD: the forward input's dims (fill_dims), whose upsampling has the gradient's dims.
[[nodiscard]] std::vector<uint64_t> inferUpsampleBackwardOutputDims(const ExprNode& node, const std::vector<uint64_t>& grad_dims);

// STRIDED_VIEW_BACKWARD: the source dims the view's gradient is scattered back into (fill_dims).
[[nodiscard]] std::vector<uint64_t> inferStridedViewBackwardOutputDims(const ExprNode& node);

// Helpers of the shared rule that FusedEquation's files and AutoDiff.cpp also call.

// The element count of resolved dims; throws if a dynamic marker (copy or infer) is left or the count overflows.
[[nodiscard]] uint64_t dimsNumelForRuntimeAlias(const std::vector<uint64_t>& dims, const std::string& what);

// RESHAPE and STRIDED_VIEW's requested dims with the copy markers (0) taken from source_dims and, when
// must_preserve_numel, the one infer marker (UINT64_MAX) solved so the element count is kept.
[[nodiscard]] std::vector<uint64_t> resolveDynamicAliasDims(const std::vector<uint64_t>& source_dims,
                                                            const std::vector<uint64_t>& requested_dims,
                                                            bool must_preserve_numel,
                                                            const std::string& what);

// An attention tensor's dims in logical order, whatever its layout.
struct AttentionTensorLogicalDims {
    uint64_t batch = 0;
    uint64_t heads = 0;
    uint64_t sequence_length = 0;
    uint64_t head_dim = 0;
};

// A rank-4 attention tensor's logical dims under its layout (BHSD or BSHD).
[[nodiscard]] AttentionTensorLogicalDims logicalAttentionDims(const std::vector<uint64_t>& dims,
                                                              AttentionTensorLayout layout,
                                                              const char* tensor_name);

// Logical attention dims laid out as Thor stores them in the given layout (BHSD or BSHD).
[[nodiscard]] std::vector<uint64_t> thorAttentionDims(AttentionTensorLayout layout,
                                                      uint64_t batch,
                                                      uint64_t heads,
                                                      uint64_t sequence_length,
                                                      uint64_t head_dim);

// TRANSPOSE: the last two dims swapped; rank >= 2.
// Swaps the last two axes. With vector_as_row (ExprNode::transpose_vector_as_row) a rank-1 operand [K] is the row
// [1, K] first, so it gives [K, 1], and a rank-0 one stays as it is; otherwise rank < 2 is refused.
[[nodiscard]] std::vector<uint64_t> inferTransposeOutputDims(const std::vector<uint64_t>& input_dims, bool vector_as_row = false);

// The dense score-bias gradient's dims [B, H, Sq, Sk] for an attention node's q and k; dense attention only.
[[nodiscard]] std::vector<uint64_t> inferAttentionDenseBiasDims(const ExprNode& node,
                                                                const std::vector<uint64_t>& q_dims,
                                                                const std::vector<uint64_t>& k_dims);

}  // namespace ThorImplementation

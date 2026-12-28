#include "Utilities/Expression/ExprShapeRules.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Rounding.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "Utilities/Expression/AutoDiffForwardDims.h"
#include "Utilities/Expression/BatchedMatmulPlan.h"
#include "Utilities/Expression/CudaKernelExpression.h"
#include "Utilities/Expression/DirectConv1dStage.h"
#include "Utilities/Expression/Fp16TensorScale.h"
#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/SqueezeAxes.h"
#include "Utilities/Expression/StampedEquation.h"
#include "Utilities/TensorOperations/DeepLearning/PoolingKernels.h"
#include "Utilities/TensorOperations/Einsum/EinsumShape.h"

namespace ThorImplementation {

std::vector<uint64_t> inferEmbeddingLookupOutputDims(const std::vector<uint64_t>& index_dims,
                                                     const std::vector<uint64_t>& weights_dims) {
    if (weights_dims.size() != 2 || weights_dims[0] == 0 || weights_dims[1] == 0) {
        throw std::runtime_error("EmbeddingLookup shape inference requires weights shape [vocabulary_size, embedding_dim].");
    }
    std::vector<uint64_t> out = index_dims;
    out.push_back(weights_dims[1]);
    return out;
}

uint64_t normalizedTakeAlongAxis(const ExprNode& node, uint64_t rank) {
    if (rank == 0) {
        throw std::runtime_error("take_along_axis requires rank >= 1.");
    }
    if (node.reduction_axes.empty()) {
        return rank - 1;
    }
    const uint64_t encoded_axis = node.reduction_axes.front();
    if (encoded_axis == UINT64_MAX) {
        return rank - 1;
    }
    if (encoded_axis >= rank) {
        throw std::runtime_error("take_along_axis axis is out of range for the input rank.");
    }
    return encoded_axis;
}

std::vector<uint64_t> inferTakeAlongAxisOutputDims(const ExprNode& node,
                                                   const std::vector<uint64_t>& input_dims,
                                                   const std::vector<uint64_t>& indices_dims) {
    if (input_dims.empty() || indices_dims.empty()) {
        throw std::runtime_error("take_along_axis requires non-scalar input and indices tensors.");
    }
    if (input_dims.size() != indices_dims.size()) {
        throw std::runtime_error("take_along_axis input and indices must have the same rank.");
    }
    const uint64_t axis = normalizedTakeAlongAxis(node, static_cast<uint64_t>(input_dims.size()));
    for (uint64_t dim = 0; dim < input_dims.size(); ++dim) {
        if (dim == axis) {
            continue;
        }
        if (input_dims[dim] != indices_dims[dim]) {
            throw std::runtime_error("take_along_axis input and indices dimensions must match except on the selected axis.");
        }
    }
    return indices_dims;
}

uint64_t poolSpatialRank(const ExprNode& node) {
    const uint64_t rank = node.pool_window.size();
    if (rank < 1 || rank > 3) {
        throw std::runtime_error("Pooling takes windows over 1 to 3 spatial axes.");
    }
    if (node.pool_stride.size() != rank || node.pool_padding_before.size() != rank || node.pool_padding_after.size() != rank) {
        throw std::runtime_error("Pooling takes a stride, a padding before and a padding after for each spatial axis of its window.");
    }
    for (uint64_t a = 0; a < rank; ++a) {
        if (node.pool_window[a] == 0 || node.pool_stride[a] == 0) {
            throw std::runtime_error("Pooling windows and strides must be at least 1.");
        }
        if (node.pool_padding_before[a] >= node.pool_window[a]) {
            throw std::runtime_error("Pooling padding before an axis must be less than its window.");
        }
    }
    return rank;
}

std::vector<uint64_t> inferPoolOutputDims(const ExprNode& node, const std::vector<uint64_t>& input_dims) {
    const uint64_t rank = poolSpatialRank(node);
    if (input_dims.size() != rank + 2) {
        throw std::runtime_error("Pooling over " + std::to_string(rank) + " spatial axes takes an input [N, spatial..., C] of rank " +
                                 std::to_string(rank + 2) + ".");
    }
    std::vector<uint64_t> out = input_dims;
    for (uint64_t a = 0; a < rank; ++a) {
        const uint64_t in = input_dims[a + 1];
        const uint64_t extent =
            poolingOutputExtent(in, node.pool_window[a], node.pool_stride[a], node.pool_padding_before[a], node.pool_padding_after[a]);
        if (extent == 0) {
            throw std::runtime_error("A pooling window is larger than its padded input.");
        }
        // The last window's first position is an input position: no window is of padding after only.
        if ((extent - 1) * node.pool_stride[a] >= in + node.pool_padding_before[a]) {
            throw std::runtime_error("Pooling padding after an axis leaves a window with no input position in it.");
        }
        out[a + 1] = extent;
    }
    return out;
}

std::vector<uint64_t> inferPoolBackwardOutputDims(const ExprNode& node, const std::vector<uint64_t>& grad_dims) {
    if (node.fill_dims.empty()) {
        throw std::runtime_error("pool_backward requires the forward input's dims.");
    }
    if (inferPoolOutputDims(node, node.fill_dims) != grad_dims) {
        throw std::runtime_error("pool_backward gradient dimensions must be the pooling's output dimensions.");
    }
    return node.fill_dims;
}

uint64_t upsampleSpatialRank(const ExprNode& node) {
    if (node.upsample_scale.empty() == node.upsample_size.empty()) {
        throw std::runtime_error("Upsampling takes either a whole factor or a size for each spatial axis.");
    }
    const std::vector<uint64_t>& extents = node.upsample_scale.empty() ? node.upsample_size : node.upsample_scale;
    if (extents.size() > 3) {
        throw std::runtime_error("Upsampling takes 1 to 3 spatial axes.");
    }
    for (const uint64_t extent : extents) {
        if (extent == 0) {
            throw std::runtime_error("Upsampling factors and sizes must be at least 1.");
        }
    }
    if (node.upsample_align_corners && !node.upsample_linear) {
        throw std::runtime_error("Upsampling aligns corners only where it is linear.");
    }
    return extents.size();
}

std::vector<uint64_t> inferUpsampleOutputDims(const ExprNode& node, const std::vector<uint64_t>& input_dims) {
    const uint64_t rank = upsampleSpatialRank(node);
    if (input_dims.size() != rank + 2) {
        throw std::runtime_error("Upsampling over " + std::to_string(rank) + " spatial axes takes an input [N, spatial..., C] of rank " +
                                 std::to_string(rank + 2) + ".");
    }
    std::vector<uint64_t> out = input_dims;
    for (uint64_t a = 0; a < rank; ++a) {
        const uint64_t in = input_dims[a + 1];
        if (in == 0) {
            throw std::runtime_error("Upsampling takes an input with at least one position along each spatial axis.");
        }
        if (node.upsample_scale.empty()) {
            out[a + 1] = node.upsample_size[a];
            continue;
        }
        if (node.upsample_scale[a] > std::numeric_limits<uint64_t>::max() / in) {
            throw std::runtime_error("An upsampling's output size overflows uint64_t.");
        }
        out[a + 1] = in * node.upsample_scale[a];
    }
    return out;
}

std::vector<uint64_t> inferUpsampleBackwardOutputDims(const ExprNode& node, const std::vector<uint64_t>& grad_dims) {
    if (node.fill_dims.empty()) {
        throw std::runtime_error("upsample_backward requires the forward input's dims.");
    }
    if (inferUpsampleOutputDims(node, node.fill_dims) != grad_dims) {
        throw std::runtime_error("upsample_backward gradient dimensions must be the upsampling's output dimensions.");
    }
    return node.fill_dims;
}

bool poolKeepsPlaces(const ExprNode& node) {
    if (node.pool_average) return false;
    for (size_t a = 0; a < node.pool_window.size() && a < node.pool_stride.size(); ++a) {
        if (node.pool_stride[a] < node.pool_window[a]) return true;
    }
    return false;
}

DataType poolPlacesDType(const ExprNode& node) {
    uint64_t positions = 1;
    for (const uint64_t extent : node.pool_window) {
        positions = extent != 0 && positions > UINT32_MAX / extent ? UINT32_MAX : positions * extent;
    }
    return poolingPlacesDType(positions);
}

std::vector<uint64_t> inferTakeAlongAxisBackwardOutputDims(const ExprNode& node,
                                                           const std::vector<uint64_t>& grad_dims,
                                                           const std::vector<uint64_t>& indices_dims) {
    if (grad_dims.empty() || indices_dims.empty()) {
        throw std::runtime_error("take_along_axis_backward requires non-scalar gradient and indices tensors.");
    }
    if (grad_dims != indices_dims) {
        throw std::runtime_error("take_along_axis_backward gradient dimensions must match the indices dimensions.");
    }
    if (node.take_along_axis_source_length == 0) {
        throw std::runtime_error("take_along_axis_backward requires the input's non-zero length on the gather axis.");
    }
    const uint64_t axis = normalizedTakeAlongAxis(node, static_cast<uint64_t>(indices_dims.size()));
    std::vector<uint64_t> out = indices_dims;
    out[axis] = node.take_along_axis_source_length;
    return out;
}

std::vector<uint64_t> inferStridedViewBackwardOutputDims(const ExprNode& node) {
    if (node.fill_dims.empty() || node.view_dims.empty() || node.view_strides.size() != node.view_dims.size()) {
        throw std::runtime_error(
            "Expression strided_view_backward requires source dimensions and matching view dimensions/strides.");
    }
    return node.fill_dims;
}

static constexpr uint64_t EXPRESSION_COPY_DIM = 0;
static constexpr uint64_t EXPRESSION_INFER_DIM = std::numeric_limits<uint64_t>::max();

uint64_t dimsNumelForRuntimeAlias(const std::vector<uint64_t>& dims, const std::string& what) {
    uint64_t result = 1;
    for (uint64_t dim : dims) {
        if (dim == EXPRESSION_COPY_DIM || dim == EXPRESSION_INFER_DIM) {
            throw std::runtime_error(what + " contains unresolved dynamic dimensions.");
        }
        if (dim != 0 && result > std::numeric_limits<uint64_t>::max() / dim) {
            throw std::runtime_error(what + " dimensions overflow uint64_t.");
        }
        result *= dim;
    }
    return result;
}

std::vector<uint64_t> resolveDynamicAliasDims(const std::vector<uint64_t>& source_dims,
                                             const std::vector<uint64_t>& requested_dims,
                                             bool must_preserve_numel,
                                             const std::string& what) {
    if (requested_dims.empty()) {
        throw std::runtime_error(what + " requires non-empty dimensions.");
    }

    std::vector<uint64_t> resolved = requested_dims;
    std::optional<size_t> infer_index;
    uint64_t known_product = 1;
    for (size_t i = 0; i < resolved.size(); ++i) {
        uint64_t dim = resolved[i];
        if (dim == EXPRESSION_COPY_DIM) {
            if (i >= source_dims.size()) {
                throw std::runtime_error(what + " copy-dimension marker is out of range for source rank.");
            }
            dim = source_dims[i];
            if (dim == 0) {
                throw std::runtime_error(what + " resolved copy dimension must be non-zero.");
            }
            resolved[i] = dim;
        } else if (dim == EXPRESSION_INFER_DIM) {
            if (!must_preserve_numel) {
                throw std::runtime_error(what + " does not support infer-dimension markers.");
            }
            if (infer_index.has_value()) {
                throw std::runtime_error(what + " supports at most one infer-dimension marker.");
            }
            infer_index = i;
            continue;
        } else if (dim == 0) {
            throw std::runtime_error(what + " dimensions must be non-zero after dynamic resolution.");
        }

        if (known_product > std::numeric_limits<uint64_t>::max() / dim) {
            throw std::runtime_error(what + " resolved dimensions overflow uint64_t.");
        }
        known_product *= dim;
    }

    if (must_preserve_numel) {
        const uint64_t source_numel = dimsNumelForRuntimeAlias(source_dims, what + " source");
        if (infer_index.has_value()) {
            if (known_product == 0 || source_numel % known_product != 0) {
                throw std::runtime_error(what + " cannot infer a dimension that preserves the number of elements.");
            }
            resolved[infer_index.value()] = source_numel / known_product;
        } else if (source_numel != known_product) {
            throw std::runtime_error(what + " must preserve the number of elements.");
        }
    }

    return resolved;
}

static bool resolveLayoutFromDims(const std::vector<std::vector<uint64_t>>& inputs, std::vector<uint64_t>& outputDimensions) {
    if (inputs.empty()) {
        throw std::runtime_error("resolveLayoutFromDims requires at least one input shape.");
    }

    uint64_t maxRank = 0;
    for (const auto& dims : inputs) {
        maxRank = std::max<uint64_t>(maxRank, dims.size());
    }

    outputDimensions.assign(maxRank, 1);

    for (uint64_t axis = 0; axis < maxRank; ++axis) {
        uint64_t resolvedDim = 1;

        for (const auto& dims : inputs) {
            const uint64_t pad = maxRank - dims.size();
            const uint64_t dim = (axis < pad) ? 1ULL : dims[axis - pad];

            if (dim == 1) {
                continue;
            }

            if (resolvedDim == 1) {
                resolvedDim = dim;
            } else if (resolvedDim != dim) {
                throw std::runtime_error("resolveLayoutFromDims found non-broadcast-compatible dimensions.");
            }
        }

        outputDimensions[axis] = resolvedDim;
    }

    bool requiresBroadcast = false;
    for (const auto& dims : inputs) {
        std::vector<uint64_t> padded(maxRank - dims.size(), 1ULL);
        padded.insert(padded.end(), dims.begin(), dims.end());
        if (padded != outputDimensions) {
            requiresBroadcast = true;
            break;
        }
    }

    return requiresBroadcast;
}

static std::vector<uint64_t> applyNormalizedSqueezeDims(const std::vector<uint64_t>& input_dims,
                                                        const std::vector<uint64_t>& squeeze_axes) {
    // A rank-0 input (none of the walkers gives one: scalars are {1}) stays rank 0.
    if (input_dims.empty()) {
        return {};
    }

    const std::vector<uint64_t> actual_axes = normalizeSqueezeAxesForInputDims(input_dims, squeeze_axes);

    if (actual_axes.empty()) {
        return input_dims;
    }

    std::vector<uint64_t> output_dims;
    output_dims.reserve(input_dims.size() - actual_axes.size());

    size_t next_remove = 0;
    for (uint64_t axis = 0; axis < input_dims.size(); ++axis) {
        if (next_remove < actual_axes.size() && actual_axes[next_remove] == axis) {
            ++next_remove;
            continue;
        }
        output_dims.push_back(input_dims[axis]);
    }

    // Squeezing every dim leaves [1], not rank 0: Thor has no rank-0 tensors (as a full reduction with squeeze).
    if (output_dims.empty()) {
        output_dims.push_back(1);
    }
    return output_dims;
}

static std::vector<uint64_t> applyNormalizedUnsqueezeDims(const std::vector<uint64_t>& input_dims,
                                                          const std::vector<uint64_t>& unsqueeze_axes) {
    // Scalar literals are rank-0 broadcastable leaves in the IR.
    // Unsqueezing a scalar produces an all-ones shape of the requested rank.
    if (input_dims.empty()) {
        std::vector<uint64_t> normalized = unsqueeze_axes;
        std::sort(normalized.begin(), normalized.end());
        normalized.erase(std::unique(normalized.begin(), normalized.end()), normalized.end());

        for (uint64_t i = 0; i < normalized.size(); ++i) {
            if (normalized[i] != i) {
                throw std::runtime_error("unsqueeze axes are invalid for scalar input.");
            }
        }

        return std::vector<uint64_t>(normalized.size(), 1ULL);
    }

    const std::vector<uint64_t> actual_axes = normalizeUnsqueezeAxesForInputDims(input_dims, unsqueeze_axes);

    std::vector<uint64_t> output_dims = input_dims;
    for (uint64_t axis : actual_axes) {
        output_dims.insert(output_dims.begin() + static_cast<std::ptrdiff_t>(axis), 1ULL);
    }
    return output_dims;
}

static std::vector<uint64_t> inferExpressionMatmulOutputDims(const ExprNode& node,
                                                             const std::vector<uint64_t>& lhs_dims,
                                                             const std::vector<uint64_t>& rhs_dims,
                                                             const std::vector<uint64_t>* aux_dims = nullptr) {
    if (node.op == ExprOp::MATMUL) {
        if (aux_dims != nullptr) {
            throw std::runtime_error("MATMUL shape inference does not accept an auxiliary addend tensor.");
        }
        if (node.matmul_column_groups != 1) {
            return columnGroupMatmulOutputDims(node.matmul_column_groups,
                                               node.matmul_packed_row_binding == MatmulPackedRowBinding::RowsAAndRowsB,
                                               lhs_dims,
                                               rhs_dims,
                                               node.transpose_lhs,
                                               node.transpose_rhs);
        }
        return planBatchedMatmulShape(lhs_dims, rhs_dims, node.transpose_lhs, node.transpose_rhs).output_dimensions;
    }

    if (lhs_dims.size() != 2 || rhs_dims.size() != 2) {
        throw std::runtime_error("GEMM shape inference currently only supports rank-2 matrix operands.");
    }

    const uint64_t a_rows = node.transpose_lhs ? lhs_dims[1] : lhs_dims[0];
    const uint64_t a_cols = node.transpose_lhs ? lhs_dims[0] : lhs_dims[1];
    const uint64_t b_rows = node.transpose_rhs ? rhs_dims[1] : rhs_dims[0];
    const uint64_t b_cols = node.transpose_rhs ? rhs_dims[0] : rhs_dims[1];

    if (a_cols != b_rows) {
        throw std::runtime_error("GEMM shape inference found incompatible matrix dimensions.");
    }

    std::vector<uint64_t> out_dims{a_rows, b_cols};
    if (aux_dims) {
        if (aux_dims->size() == 1) {
            if (node.transpose_aux || aux_dims->at(0) != out_dims[1]) {
                throw std::runtime_error("GEMM bias epilogue addend must have shape [output_columns].");
            }
        } else if (aux_dims->size() == 2) {
            const std::vector<uint64_t> expected_aux = node.transpose_aux ? std::vector<uint64_t>{out_dims[1], out_dims[0]} : out_dims;
            if (*aux_dims != expected_aux) {
                throw std::runtime_error("GEMM addend shape inference found incompatible addend dimensions.");
            }
        } else {
            throw std::runtime_error("GEMM addend shape inference currently supports rank-2 addends or rank-1 bias epilogue vectors.");
        }
    }

    return out_dims;
}

std::vector<uint64_t> inferTransposeOutputDims(const std::vector<uint64_t>& input_dims, bool vector_as_row) {
    if (vector_as_row && input_dims.size() < 2) {
        return input_dims.empty() ? input_dims : std::vector<uint64_t>{input_dims[0], 1};
    }
    if (input_dims.size() < 2) {
        throw std::runtime_error("Transpose shape inference requires rank >= 2 tensors.");
    }
    std::vector<uint64_t> out_dims = input_dims;
    std::swap(out_dims[out_dims.size() - 2], out_dims[out_dims.size() - 1]);
    return out_dims;
}

AttentionTensorLogicalDims logicalAttentionDims(const std::vector<uint64_t>& dims,
                                                AttentionTensorLayout layout,
                                                const char* tensor_name) {
    if (dims.size() != 4) {
        throw std::runtime_error(std::string("Attention stage requires rank-4 tensor '") + tensor_name + "'.");
    }

    switch (layout) {
        case AttentionTensorLayout::BHSD:
            return {dims.at(0), dims.at(1), dims.at(2), dims.at(3)};
        case AttentionTensorLayout::BSHD:
            return {dims.at(0), dims.at(2), dims.at(1), dims.at(3)};
        default:
            throw std::runtime_error(std::string("Unsupported attention layout for tensor '") + tensor_name + "'.");
    }
}

std::vector<uint64_t> thorAttentionDims(AttentionTensorLayout layout,
                                        uint64_t batch,
                                        uint64_t heads,
                                        uint64_t sequence_length,
                                        uint64_t head_dim) {
    switch (layout) {
        case AttentionTensorLayout::BHSD:
            return {batch, heads, sequence_length, head_dim};
        case AttentionTensorLayout::BSHD:
            return {batch, sequence_length, heads, head_dim};
        default:
            throw std::runtime_error("Unsupported attention output layout.");
    }
}

static void validateRopeEffectiveSequenceLengthDims(const ExprNode& node,
                                                    const std::vector<std::vector<uint64_t>>& node_dims) {
    if (node.rope_effective_sequence_length_node == UINT32_MAX) {
        return;
    }
    if (node.rope_effective_sequence_length_node >= node_dims.size()) {
        throw std::runtime_error("RoPE effective sequence length node index is out of range.");
    }
    if (numelFromDims(node_dims[node.rope_effective_sequence_length_node]) != 1) {
        throw std::runtime_error("RoPE effective sequence length metadata must contain exactly one value.");
    }
}

static void validateRopePositionIdsDims(const ExprNode& node,
                                        const std::vector<std::vector<uint64_t>>& node_dims) {
    if (node.rope_position_ids_node == UINT32_MAX) {
        return;
    }
    if (node.lhs >= node_dims.size() || node.rope_position_ids_node >= node_dims.size()) {
        throw std::runtime_error("RoPE position ids node index is out of range.");
    }
    const std::vector<uint64_t>& input_dims = node_dims[node.lhs];
    if (node.rope->sequence_axis >= input_dims.size()) {
        throw std::runtime_error("RoPE sequence axis is out of range while validating position ids.");
    }
    const std::vector<uint64_t>& position_dims = node_dims[node.rope_position_ids_node];
    if (position_dims != std::vector<uint64_t>{input_dims[node.rope->sequence_axis]}) {
        throw std::runtime_error("RoPE explicit position ids must have shape [sequence_axis_extent].");
    }
}

static std::vector<uint64_t> inferRaggedValuewiseExtentDims(const ExprNode& node,
                                                               const std::vector<uint64_t>& values_dims,
                                                               const std::vector<uint64_t>& partition_carrier_dims) {
    if (node.ragged_runtime_max_active_values == 0 || node.ragged_runtime_elements_per_value == 0) {
        throw std::runtime_error("ragged valuewise extent metadata must be non-zero.");
    }
    (void)partition_carrier_dims;

    // RAGGED_VALUEWISE_EXTENT does not change the logical value shape. Shape
    // inference is also used while CustomLayer graph connections are being
    // constructed, before compile() owns the physical execution contract.
    // Validate DEVICE_OFFSETS / DEVICE_ACTIVE_COUNT carrier shapes at plan
    // stamp time instead, so malformed physical metadata is rejected by
    // compile() rather than by connectToNextLayer().
    uint64_t expected_numel = node.ragged_runtime_max_active_values;
    if (node.ragged_runtime_elements_per_value > std::numeric_limits<uint64_t>::max() / expected_numel) {
        throw std::runtime_error("ragged valuewise extent maximum element count overflows uint64_t.");
    }
    expected_numel *= node.ragged_runtime_elements_per_value;
    if (numelFromDims(values_dims) != expected_numel) {
        throw std::runtime_error("ragged valuewise extent metadata does not match values capacity.");
    }
    return values_dims;
}

// Attention's output dims: the strictest of the shape walkers' rules (AutoDiff's): dense BHSD/BSHD, or ragged/mixed BSHD
// with packed rank-3 q or k/v. Every dim non-zero, k/v alike, q heads a multiple of k/v heads, q/k head dims equal.
static std::vector<uint64_t> inferAttentionNodeOutputDims(const ExprNode& node,
                                                          const std::vector<uint64_t>& q_dims,
                                                          const std::vector<uint64_t>& k_dims,
                                                          const std::vector<uint64_t>& v_dims) {
    if (node.attention->use_ragged_offsets) {
        const bool queryRagged = q_dims.size() == 3;
        const bool keyValueRagged = k_dims.size() == 3;
        if ((q_dims.size() != 3 && q_dims.size() != 4) || (k_dims.size() != 3 && k_dims.size() != 4) ||
            (v_dims.size() != 3 && v_dims.size() != 4) || (v_dims.size() == 3) != keyValueRagged) {
            throw std::runtime_error(
                "Ragged attention requires Q to be packed rank-3 or dense rank-4 and K/V to share the same rank-3/rank-4 domain.");
        }
        if (node.attention->q_layout != AttentionTensorLayout::BSHD || node.attention->k_layout != AttentionTensorLayout::BSHD ||
            node.attention->v_layout != AttentionTensorLayout::BSHD || node.attention->o_layout != AttentionTensorLayout::BSHD) {
            throw std::runtime_error("Ragged or mixed attention requires BSHD layouts.");
        }

        const uint64_t queryHeads = queryRagged ? q_dims.at(1) : q_dims.at(2);
        const uint64_t queryHeadDim = q_dims.at(3 - (queryRagged ? 1 : 0));
        const uint64_t keyValueHeads = keyValueRagged ? k_dims.at(1) : k_dims.at(2);
        const uint64_t keyHeadDim = k_dims.at(3 - (keyValueRagged ? 1 : 0));
        const uint64_t valueHeads = keyValueRagged ? v_dims.at(1) : v_dims.at(2);
        const uint64_t valueDim = v_dims.at(3 - (keyValueRagged ? 1 : 0));
        const uint64_t keyTokenExtent = keyValueRagged ? k_dims.at(0) : k_dims.at(1);
        const uint64_t valueTokenExtent = keyValueRagged ? v_dims.at(0) : v_dims.at(1);

        if (queryHeads == 0 || keyValueHeads == 0 || queryHeadDim == 0 || valueDim == 0 || keyTokenExtent == 0 ||
            valueTokenExtent == 0) {
            throw std::runtime_error("Ragged or mixed attention q/k/v dimensions must be non-zero.");
        }
        if (keyValueHeads != valueHeads || keyTokenExtent != valueTokenExtent) {
            throw std::runtime_error("Ragged or mixed attention found mismatched K/V dimensions.");
        }
        if (queryHeads % keyValueHeads != 0) {
            throw std::runtime_error("Attention query heads must be an integer multiple of key/value heads.");
        }
        if (queryHeadDim != keyHeadDim) {
            throw std::runtime_error("Attention q/k head dimensions must match.");
        }
        if (!queryRagged && !keyValueRagged && q_dims.at(0) != k_dims.at(0)) {
            throw std::runtime_error("Attention shape inference found mismatched q/k batch dimensions.");
        }
        if (queryRagged) {
            if (q_dims.at(0) == 0) {
                throw std::runtime_error("Ragged attention query packed capacity must be non-zero.");
            }
            return {q_dims.at(0), queryHeads, valueDim};
        }
        return thorAttentionDims(node.attention->o_layout, q_dims.at(0), queryHeads, q_dims.at(1), valueDim);
    }

    const AttentionTensorLogicalDims q = logicalAttentionDims(q_dims, node.attention->q_layout, "q");
    const AttentionTensorLogicalDims k = logicalAttentionDims(k_dims, node.attention->k_layout, "k");
    const AttentionTensorLogicalDims v = logicalAttentionDims(v_dims, node.attention->v_layout, "v");

    if (q.batch != k.batch || q.batch != v.batch) {
        throw std::runtime_error("Attention shape inference found mismatched q/k/v batch dimensions.");
    }
    if (k.heads != v.heads) {
        throw std::runtime_error("Attention shape inference found mismatched k/v head counts.");
    }
    if (k.heads == 0 || q.heads == 0 || q.heads % k.heads != 0) {
        throw std::runtime_error("Attention query heads must be an integer multiple of key/value heads.");
    }
    if (k.sequence_length != v.sequence_length) {
        throw std::runtime_error("Attention shape inference found mismatched k/v sequence lengths.");
    }
    if (q.head_dim != k.head_dim) {
        throw std::runtime_error("Attention q/k head dimensions must match.");
    }
    if (q.sequence_length == 0 || k.sequence_length == 0 || q.head_dim == 0 || v.head_dim == 0) {
        throw std::runtime_error("Attention q/k/v dimensions must be non-zero.");
    }

    return thorAttentionDims(node.attention->o_layout, q.batch, q.heads, q.sequence_length, v.head_dim);
}

std::vector<uint64_t> inferAttentionDenseBiasDims(const ExprNode& node,
                                                  const std::vector<uint64_t>& q_dims,
                                                  const std::vector<uint64_t>& k_dims) {
    if (node.attention->use_ragged_offsets) {
        throw std::runtime_error("Attention dBias shape inference does not support ragged or mixed attention.");
    }
    const AttentionTensorLogicalDims q = logicalAttentionDims(q_dims, node.attention->q_layout, "q");
    const AttentionTensorLogicalDims k = logicalAttentionDims(k_dims, node.attention->k_layout, "k");
    if (q.batch != k.batch) {
        throw std::runtime_error("Attention dBias shape inference found mismatched q/k batch dimensions.");
    }
    return {q.batch, q.heads, q.sequence_length, k.sequence_length};
}

// An attention-backward route's output dims: dQ, dK, dV take q, k, v's dims; dBias is the dense score-bias gradient
// [B, H, Sq, Sk]. dO must have the forward output's dims.
static std::vector<uint64_t> inferAttentionBackwardNodeOutputDims(const ExprNode& node,
                                                                  const std::vector<uint64_t>& q_dims,
                                                                  const std::vector<uint64_t>& k_dims,
                                                                  const std::vector<uint64_t>& v_dims,
                                                                  const std::vector<uint64_t>& dO_dims) {
    const std::vector<uint64_t> forward_dims = inferAttentionNodeOutputDims(node, q_dims, k_dims, v_dims);
    if (dO_dims != forward_dims) {
        throw std::runtime_error("Attention-backward dO shape must match the attention output shape.");
    }

    switch (node.op) {
        case ExprOp::ATTENTION_BACKWARD_Q:
            return q_dims;
        case ExprOp::ATTENTION_BACKWARD_K:
            return k_dims;
        case ExprOp::ATTENTION_BACKWARD_V:
            return v_dims;
        case ExprOp::ATTENTION_BACKWARD_BIAS:
            return inferAttentionDenseBiasDims(node, q_dims, k_dims);
        default:
            throw std::runtime_error("Attention-backward shape inference received a non-attention-backward op.");
    }
}

// One node's output dims from its operands' dims: the shape rule every expression shape walker uses (ExprShapeRules.h).
// The leaves (INPUT and the three scalars) are each walker's own: they read its input source and its scalar convention.
std::vector<uint64_t> inferNodeOutputDims(const PhysicalExpression& expr,
                                          uint32_t node_idx,
                                          const std::vector<std::vector<uint64_t>>& node_dims) {
    if (node_idx >= expr.nodes.size() || node_idx >= node_dims.size()) {
        throw std::runtime_error("Shape inference node index is out of range.");
    }
    const ExprNode& node = expr.nodes[node_idx];
    // Exhaustive over ExprOp (no default): a new op fails the build here until it is handled.
    switch (node.op) {
        case ExprOp::FILL:
            return node.fill_dims;
        case ExprOp::RAGGED_VALUEWISE_EXTENT:
            return inferRaggedValuewiseExtentDims(node, node_dims.at(node.lhs), node_dims.at(node.rhs));
        case ExprOp::SEGMENTED_REDUCE_SUM:
        case ExprOp::SEGMENTED_REDUCE_MIN:
        case ExprOp::SEGMENTED_REDUCE_MAX:
        case ExprOp::SEGMENTED_REDUCE_MEAN: {
            const std::vector<uint64_t>& value_dims = node_dims.at(node.lhs);
            const std::vector<uint64_t>& offsets_dims = node_dims.at(node.rhs);
            if (value_dims.empty() || offsets_dims.size() != 1 || offsets_dims[0] == 0) {
                throw std::runtime_error(
                    "Segmented reduction shape inference requires values [N,D...] and non-empty rank-1 offsets.");
            }
            if (node.ragged_runtime_elements_per_value == 0) {
                throw std::runtime_error(
                    "Segmented reduction shape inference requires non-zero elements-per-value metadata.");
            }
            std::vector<uint64_t> out = value_dims;
            out[0] = offsets_dims[0] - 1;
            const uint64_t value_numel = numelFromDims(value_dims);
            if (value_dims[0] == 0 || value_numel % value_dims[0] != 0 ||
                value_numel / value_dims[0] != node.ragged_runtime_elements_per_value) {
                throw std::runtime_error(
                    "Segmented reduction shape inference found inconsistent elements-per-value metadata.");
            }
            return out;
        }
        case ExprOp::SCAN:
        case ExprOp::SEGMENTED_SCAN:
            return node_dims.at(node.lhs);
        case ExprOp::SEGMENTED_BROADCAST: {
            if (node.ragged_runtime_max_active_values == 0 || node.ragged_runtime_elements_per_value == 0) {
                throw std::runtime_error(
                    "Segmented broadcast shape inference requires non-zero packed capacity metadata.");
            }
            const std::vector<uint64_t>& per_segment_dims = node_dims.at(node.lhs);
            const std::vector<uint64_t>& offsets_dims = node_dims.at(node.rhs);
            if (per_segment_dims.empty() || offsets_dims.size() != 1 || offsets_dims[0] != per_segment_dims[0] + 1) {
                throw std::runtime_error(
                    "Segmented broadcast shape inference requires values [B,D...] and offsets [B+1].");
            }
            if (per_segment_dims[0] == 0 ||
                numelFromDims(per_segment_dims) / per_segment_dims[0] != node.ragged_runtime_elements_per_value) {
                throw std::runtime_error(
                    "Segmented broadcast shape inference found inconsistent elements-per-value metadata.");
            }
            std::vector<uint64_t> out = per_segment_dims;
            out[0] = node.ragged_runtime_max_active_values;
            return out;
        }
        case ExprOp::ADD:
        case ExprOp::SUB:
        case ExprOp::MUL:
        case ExprOp::DIV:
        case ExprOp::POW:
        case ExprOp::EQUAL:
        case ExprOp::NOT_EQUAL:
        case ExprOp::LESS:
        case ExprOp::LESS_EQUAL:
        case ExprOp::GREATER:
        case ExprOp::GREATER_EQUAL:
        case ExprOp::LOGICAL_AND:
        case ExprOp::LOGICAL_OR:
        case ExprOp::MIN:
        case ExprOp::MAX:
        case ExprOp::MIN_GRAD_LEFT:
        case ExprOp::MIN_GRAD_RIGHT:
        case ExprOp::MAX_GRAD_LEFT:
        case ExprOp::STOCHASTIC_ROUND_BF16:
        case ExprOp::STOCHASTIC_ROUND_FP16:
        case ExprOp::STOCHASTIC_ROUND_FP8_E4M3:
        case ExprOp::STOCHASTIC_ROUND_FP8_E5M2:
        case ExprOp::MAX_GRAD_RIGHT: {
            std::vector<std::vector<uint64_t>> non_scalar_inputs;
            if (!node_dims[node.lhs].empty()) {
                non_scalar_inputs.push_back(node_dims[node.lhs]);
            }
            if (!node_dims[node.rhs].empty()) {
                non_scalar_inputs.push_back(node_dims[node.rhs]);
            }
            if (non_scalar_inputs.empty()) {
                return {};
            }
            if (non_scalar_inputs.size() == 1) {
                return non_scalar_inputs[0];
            }
            std::vector<uint64_t> out_dims;
            resolveLayoutFromDims(non_scalar_inputs, out_dims);
            return out_dims;
        }
        case ExprOp::DROPOUT:
            // The seed and the sequence are scalars: the value's dimensions.
            return node_dims[node.lhs];
        case ExprOp::FP8_QUANTIZE_BLOCKS:
        case ExprOp::FP8_BLOCKS_ALONG_ROWS:
        case ExprOp::FP8_BLOCKS_ALONG_COLUMNS: {
            // The matrix itself, stored as FP8: its dimensions. A quantization is a GEMM's operand, a matrix. A copy is
            // of a value of rank 2 or more, as the matrix of its leading dimensions together by its last
            // (fp8BlockMatrixDimensions): a layer's [batch, tokens, features] output, stored for the GEMMs that read it
            // so flattened.
            const std::vector<uint64_t>& value = node_dims[node.lhs];
            if (node.op == ExprOp::FP8_QUANTIZE_BLOCKS ? value.size() != 2 : value.size() < 2) {
                throw std::runtime_error(std::string(node.op == ExprOp::FP8_QUANTIZE_BLOCKS ? "quantizeFp8Blocks takes a matrix ([rows, columns])"
                                                                                            : "An FP8 block copy is of a [..., columns] value") +
                                         "; this value has rank " + std::to_string(value.size()) + ".");
            }
            const std::vector<uint64_t> matrix = fp8BlockMatrixDimensions(value);
            // A quantization's stored copies (StoredFp8Blocks) are of this matrix: its dimensions, and the scales one byte
            // a block in cuBLASLt's tiles.
            // A tensor-scaled FP16 quantization's stored copy comes with its scale (Fp16TensorScale::Scale).
            const bool fp16_tensor = node.output_dtype == DataType::FP16;
            const auto require_stored = [&](uint32_t values, uint32_t scales, bool along_rows) {
                if (values == UINT32_MAX) return;
                const std::vector<uint64_t> expected_scales{
                    fp16_tensor ? Fp16TensorScale::kScaleElements
                                : static_cast<uint64_t>(
                                      thor::rounding::ue8m0ScaleBytes(along_rows ? matrix[0] : matrix[1], along_rows ? matrix[1] : matrix[0]))};
                if (node_dims[values] != matrix || numelFromDims(node_dims[scales]) != expected_scales[0]) {
                    throw std::runtime_error(std::string("A stored FP8 copy ") + (along_rows ? "along rows" : "down columns") +
                                             " is not of its quantization's matrix: the copy has the matrix's dimensions and " +
                                             std::to_string(expected_scales[0]) + " scale elements.");
                }
            };
            if (node.op == ExprOp::FP8_QUANTIZE_BLOCKS) {
                require_stored(node.fp8_stored_rows_node, node.fp8_stored_rows_scales_node, true);
                require_stored(node.fp8_stored_columns_node, node.fp8_stored_columns_scales_node, false);
            }
            return matrix;
        }
        case ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS:
        case ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS: {
            // One byte a block, in cuBLASLt's tiles (padding included): along rows a row is an outer index and the
            // columns are K; down the columns the reverse.
            if (node_dims[node.lhs].size() < 2) {
                throw std::runtime_error("FP8 block scales are of a [..., columns] value.");
            }
            // A tensor-scaled FP16 copy's scale (UINT32): one for the tensor, whatever its dimensions.
            if (node.output_dtype == DataType::UINT32) return {Fp16TensorScale::kScaleElements};
            const std::vector<uint64_t> matrix = fp8BlockMatrixDimensions(node_dims[node.lhs]);
            const bool along_rows = node.op == ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS;
            return {static_cast<uint64_t>(thor::rounding::ue8m0ScaleBytes(along_rows ? matrix[0] : matrix[1], along_rows ? matrix[1] : matrix[0]))};
        }
        case ExprOp::SCALE_GRADIENT:
            // The scale is a scalar: the value's dimensions.
            if (!node_dims[node.rhs].empty() && numelFromDims(node_dims[node.rhs]) != 1) {
                throw std::runtime_error("scaleGradient's scale must be a scalar.");
            }
            return node_dims[node.lhs];
        case ExprOp::WHERE: {
            std::vector<std::vector<uint64_t>> non_scalar_inputs;
            if (!node_dims[node.lhs].empty()) {
                non_scalar_inputs.push_back(node_dims[node.lhs]);
            }
            if (!node_dims[node.rhs].empty()) {
                non_scalar_inputs.push_back(node_dims[node.rhs]);
            }
            if (!node_dims[node.aux].empty()) {
                non_scalar_inputs.push_back(node_dims[node.aux]);
            }
            if (non_scalar_inputs.empty()) {
                return {};
            }
            if (non_scalar_inputs.size() == 1) {
                return non_scalar_inputs[0];
            }
            std::vector<uint64_t> out_dims;
            resolveLayoutFromDims(non_scalar_inputs, out_dims);
            return out_dims;
        }
        case ExprOp::NEG:
        case ExprOp::ABS:
        case ExprOp::CEIL:
        case ExprOp::FLOOR:
        case ExprOp::ROUND:
        case ExprOp::TRUNC:
        case ExprOp::SIN:
        case ExprOp::COS:
        case ExprOp::TAN:
        case ExprOp::ASIN:
        case ExprOp::ACOS:
        case ExprOp::ATAN:
        case ExprOp::SINH:
        case ExprOp::COSH:
        case ExprOp::ASINH:
        case ExprOp::ACOSH:
        case ExprOp::ATANH:
        case ExprOp::ERF:
        case ExprOp::ERFC:
        case ExprOp::ERFCX:
        case ExprOp::ERFINV:
        case ExprOp::ERFCINV:
        case ExprOp::TGAMMA:
        case ExprOp::LGAMMA:
        case ExprOp::DIGAMMA:
        case ExprOp::EXP:
        case ExprOp::EXPM1:
        case ExprOp::EXP2:
        case ExprOp::EXP10:
        case ExprOp::LN:
        case ExprOp::LOG1P:
        case ExprOp::LOG2:
        case ExprOp::LOG10:
        case ExprOp::SQRT:
        case ExprOp::TANH:
        case ExprOp::NORMCDF:
        case ExprOp::SIGMOID:
        case ExprOp::LOGICAL_NOT:
        case ExprOp::CAST:
            return node_dims[node.lhs];
        case ExprOp::BROADCAST_TO:
            return inferBroadcastToOutputDims(node_dims[node.lhs], node.broadcast_dims);
        case ExprOp::ROPE: {
            validateRopeEffectiveSequenceLengthDims(node, node_dims);
            validateRopePositionIdsDims(node, node_dims);
            const std::vector<uint64_t>& dims = node_dims[node.lhs];
            if (dims.empty()) {
                throw std::runtime_error("RoPE requires a tensor input.");
            }
            if (node.rope->sequence_axis >= dims.size() || node.rope->head_dim_axis >= dims.size()) {
                throw std::runtime_error("RoPE sequence_axis/head_dim_axis are out of range for the input rank.");
            }
            if (node.rope->head_dim_axis + 1 != dims.size()) {
                throw std::runtime_error(
                    "RoPE currently requires head_dim_axis to be the innermost dimension for coalesced pair rotation.");
            }
            const uint64_t head_dim = dims[node.rope->head_dim_axis];
            const uint64_t rotary_dim = node.rope->rotary_dim == 0 ? head_dim : node.rope->rotary_dim;
            if (rotary_dim == 0 || (rotary_dim & 1ULL) != 0ULL || rotary_dim > head_dim) {
                throw std::runtime_error("RoPE rotary_dim must be even, non-zero, and <= the head dimension.");
            }
            if (node.rope->scaling_kind == RotaryScalingKind::LongRope) {
                const uint64_t expected = rotary_dim / 2;
                if (node.rope->long_rope_short_factors.size() != expected ||
                    node.rope->long_rope_long_factors.size() != expected) {
                    throw std::runtime_error("LongRoPE short/long factor lists must have length rotary_dim / 2.");
                }
            }
            return dims;
        }
        case ExprOp::SOFTMAX:
            return node_dims[node.lhs];
        case ExprOp::RAGGED_SOFTMAX_BACKWARD:
            if (node.rhs == UINT32_MAX || node.rhs >= node_dims.size() || node.aux == UINT32_MAX ||
                node_dims[node.rhs] != node_dims[node.lhs]) {
                throw std::runtime_error("Ragged Softmax backward requires Y and dY with identical shapes.");
            }
            return node_dims[node.lhs];
        case ExprOp::RMSNORM:
            return inferRmsNormOutputDims(node, node_dims[node.lhs], node_dims[node.rhs]);
        case ExprOp::LAYERNORM:
            return inferLayerNormOutputDims(node, node_dims[node.lhs], node_dims[node.rhs], node_dims[node.aux]);
        case ExprOp::LAYERNORM_BACKWARD_X:
        case ExprOp::LAYERNORM_BACKWARD_SCALE:
        case ExprOp::LAYERNORM_BACKWARD_BIAS:
            return inferLayerNormBackwardOutputDims(
                node, node_dims[node.lhs], node_dims[node.rhs], node_dims[node.aux]);
        case ExprOp::RMSNORM_BACKWARD_X:
        case ExprOp::RMSNORM_BACKWARD_SCALE: {
            const std::vector<uint64_t> forward_dims = inferRmsNormOutputDims(node, node_dims[node.lhs], node_dims[node.rhs]);
            if (node.aux == UINT32_MAX || node.aux >= node_dims.size() || node_dims[node.aux] != forward_dims) {
                throw std::runtime_error("RMSNorm backward dY dimensions must match RMSNorm output dimensions.");
            }
            return node.op == ExprOp::RMSNORM_BACKWARD_X ? node_dims[node.lhs] : node_dims[node.rhs];
        }
        case ExprOp::EMBEDDING_LOOKUP:
            return inferEmbeddingLookupOutputDims(node_dims[node.lhs], node_dims[node.rhs]);
        case ExprOp::TAKE_ALONG_AXIS:
            return inferTakeAlongAxisOutputDims(node, node_dims[node.lhs], node_dims[node.rhs]);
        case ExprOp::TAKE_ALONG_AXIS_BACKWARD:
            return inferTakeAlongAxisBackwardOutputDims(node, node_dims[node.lhs], node_dims[node.rhs]);
        case ExprOp::POOL:
            return inferPoolOutputDims(node, node_dims[node.lhs]);
        case ExprOp::POOL_BACKWARD:
            return inferPoolBackwardOutputDims(node, node_dims[node.lhs]);
        case ExprOp::UPSAMPLE:
            return inferUpsampleOutputDims(node, node_dims[node.lhs]);
        case ExprOp::UPSAMPLE_BACKWARD:
            return inferUpsampleBackwardOutputDims(node, node_dims[node.lhs]);
        case ExprOp::TRANSPOSE:
            return inferTransposeOutputDims(node_dims[node.lhs], node.transpose_vector_as_row);
        case ExprOp::RESHAPE:
            return resolveDynamicAliasDims(node_dims[node.lhs], node.reshape_dims, true, "Expression reshape");
        case ExprOp::STRIDED_VIEW:
            if (node.view_dims.empty() || node.view_strides.size() != node.view_dims.size()) {
                throw std::runtime_error("Expression strided_view requires dimensions and strides with the same non-zero rank.");
            }
            return resolveDynamicAliasDims(node_dims[node.lhs], node.view_dims, false, "Expression strided_view");
        case ExprOp::STRIDED_VIEW_BACKWARD:
            return inferStridedViewBackwardOutputDims(node);
        case ExprOp::UNSQUEEZE:
            return applyNormalizedUnsqueezeDims(node_dims[node.lhs], node.unsqueeze_axes);
        case ExprOp::SQUEEZE:
            return applyNormalizedSqueezeDims(node_dims[node.lhs], node.squeeze_axes);
        case ExprOp::REDUCE_SUM:
        case ExprOp::REDUCE_PROD:
        case ExprOp::REDUCE_MIN:
        case ExprOp::REDUCE_MAX:
        case ExprOp::REDUCE_ARGMIN:
        case ExprOp::REDUCE_ARGMAX:
        case ExprOp::REDUCE_AVG:
        case ExprOp::REDUCE_NORM1:
        case ExprOp::REDUCE_NORM2:
        case ExprOp::REDUCE_SUM_SQUARES: {
            const std::vector<uint64_t>& lhs_dims = node_dims[node.lhs];
            const std::vector<uint64_t> reduction_axes = resolveReductionAxesForInputRank(node.reduction_axes, lhs_dims.size());
            return StampedEquation::computeReductionOutputDims(lhs_dims, reduction_axes, node.squeeze_axes);
        }
        case ExprOp::MATMUL:
            return inferExpressionMatmulOutputDims(node, node_dims[node.lhs], node_dims[node.rhs]);
        case ExprOp::GEMM:
            return inferExpressionMatmulOutputDims(node, node_dims[node.lhs], node_dims[node.rhs], &node_dims[node.aux]);
        case ExprOp::CONV2D:
        case ExprOp::CONV3D:
            return inferExpressionConvolutionOutputDims(node, node_dims[node.lhs], node_dims[node.rhs]);
        case ExprOp::CONV2D_BACKWARD_DATA:
        case ExprOp::CONV3D_BACKWARD_DATA:
            return inferExpressionConvolutionBackwardDataOutputDims(node, node_dims[node.lhs], node_dims[node.rhs]);
        case ExprOp::CONV2D_BACKWARD_FILTER:
        case ExprOp::CONV3D_BACKWARD_FILTER:
            return inferExpressionConvolutionBackwardFilterOutputDims(node, node_dims[node.lhs], node_dims[node.rhs]);
        case ExprOp::REDUCE_MIN_BACKWARD:
        case ExprOp::REDUCE_MAX_BACKWARD:
        case ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD:
        case ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD:
        case ExprOp::SCAN_MIN_BACKWARD:
        case ExprOp::SCAN_MAX_BACKWARD:
        case ExprOp::SEGMENTED_SCAN_MIN_BACKWARD:
        case ExprOp::SEGMENTED_SCAN_MAX_BACKWARD:
            return node_dims[node.lhs];
        case ExprOp::ATTENTION:
            if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX) {
                throw std::runtime_error("Attention shape inference found a malformed ATTENTION node.");
            }
            return inferAttentionNodeOutputDims(node, node_dims[node.lhs], node_dims[node.rhs], node_dims[node.aux]);
        case ExprOp::DIRECT_CONV1D:
            return inferDirectConv1dOutputDims(node, node_dims[node.lhs], node_dims[node.rhs]);
        case ExprOp::DIRECT_CONVND:
            return inferDirectConvNdOutputDims(node, node_dims[node.lhs], node_dims[node.rhs]);
        case ExprOp::DIRECT_CONV1D_BACKWARD_X:
            return directConv1dInputGradientDims(node, node_dims[node.lhs]);
        case ExprOp::DIRECT_CONVND_BACKWARD_X:
            return node_dims[node.lhs];
        case ExprOp::DIRECT_CONV1D_BACKWARD_FILTER:
        case ExprOp::DIRECT_CONVND_BACKWARD_FILTER:
            return node_dims[node.rhs];
        case ExprOp::DIRECT_CONV1D_BACKWARD_BIAS:
        case ExprOp::DIRECT_CONVND_BACKWARD_BIAS:
            return node_dims[node.alpha_node];
        case ExprOp::ATTENTION_BACKWARD_Q:
        case ExprOp::ATTENTION_BACKWARD_K:
        case ExprOp::ATTENTION_BACKWARD_V:
        case ExprOp::ATTENTION_BACKWARD_BIAS:
            // A backward node's alpha_node is dO and its beta_node the bias (AutoDiff's attentionBackward).
            if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX || node.alpha_node == UINT32_MAX) {
                throw std::runtime_error("Attention-backward shape inference found a malformed node.");
            }
            if (node.op == ExprOp::ATTENTION_BACKWARD_BIAS && (!node.attention->use_bias || node.beta_node == UINT32_MAX)) {
                throw std::runtime_error("Attention dBias shape inference requires a bias input.");
            }
            return inferAttentionBackwardNodeOutputDims(
                node, node_dims[node.lhs], node_dims[node.rhs], node_dims[node.aux], node_dims[node.alpha_node]);
        case ExprOp::CUDA_KERNEL_OUTPUT: {
            if (node.cuda_kernel_spec_index >= expr.cuda_kernel_expressions.size()) {
                throw std::runtime_error("CUDA kernel shape inference found an invalid kernel spec index.");
            }
            const auto& kernel = expr.cuda_kernel_expressions[node.cuda_kernel_spec_index];
            if (!kernel) {
                throw std::runtime_error("CUDA kernel shape inference found a null kernel definition.");
            }
            const auto& input_specs = kernel->inputs();
            if (input_specs.size() != node.operand_list_nodes.size()) {
                throw std::runtime_error("CUDA kernel shape inference found an input binding count mismatch.");
            }

            std::unordered_map<std::string, std::vector<uint64_t>> input_shapes;
            input_shapes.reserve(input_specs.size());
            for (size_t input_idx = 0; input_idx < input_specs.size(); ++input_idx) {
                const uint32_t input_node_idx = node.operand_list_nodes[input_idx];
                if (input_node_idx >= node_dims.size() || input_node_idx >= node_idx) {
                    throw std::runtime_error(
                        "CUDA kernel shape inference found an invalid or forward input node reference.");
                }
                input_shapes.emplace(input_specs[input_idx].name, node_dims[input_node_idx]);
            }

            const auto output_shapes = kernel->inferOutputShapesFromInputShapes(input_shapes);
            if (node.cuda_kernel_output_index >= output_shapes.size()) {
                throw std::runtime_error("CUDA kernel shape inference found an invalid output index.");
            }
            return output_shapes[node.cuda_kernel_output_index];
        }
        case ExprOp::EINSUM: {
            std::vector<std::vector<uint64_t>> operand_dims;
            operand_dims.reserve(node.operand_list_nodes.size());
            for (uint32_t operand : node.operand_list_nodes) {
                if (operand >= node_dims.size() || operand >= node_idx) {
                    throw std::runtime_error("Einsum shape inference found an invalid or forward operand reference.");
                }
                operand_dims.push_back(node_dims[operand]);
            }
            return einsumOutputDimensions(node.einsum_equation, operand_dims);
        }
        case ExprOp::EINSUM_BACKWARD: {
            // An operand's gradient has the operand's dims: operand_list_nodes is dOutput, then the forward operands.
            if (node.operand_list_nodes.size() < 2 || node.einsum_operand_index >= node.operand_list_nodes.size() - 1) {
                throw std::runtime_error("Einsum backward shape inference found a malformed node.");
            }
            const uint32_t operand = node.operand_list_nodes[node.einsum_operand_index + 1];
            if (operand >= node_dims.size() || operand >= node_idx) {
                throw std::runtime_error("Einsum backward shape inference found an invalid or forward operand reference.");
            }
            return node_dims[operand];
        }
        case ExprOp::INPUT:
        case ExprOp::RUNTIME_SCALAR:
        case ExprOp::TENSOR_RUNTIME_SCALAR:
        case ExprOp::SCALAR_FP:
            throw std::runtime_error("Shape inference leaves take their dims from the walker, not the shared rule.");
    }
    // A value outside the enum (no case matched).
    throw std::runtime_error("Shape inference has no rule for ExprOp " + opName(node.op) + ".");
}

std::vector<std::vector<uint64_t>> inferOutputDims(const PhysicalOutputs& outputs,
                                                   const std::unordered_map<std::string, std::vector<uint64_t>>& input_dims) {
    if (!outputs.expr || outputs.isConditional()) {
        throw std::runtime_error("inferOutputDims requires one unconditional expression.");
    }
    // The walker AutoDiff uses for a shape-specialized backward: its leaves are tensor inputs by name and scalars {1}.
    const std::vector<std::vector<uint64_t>> node_dims = autodiff_detail::inferForwardNodeDims(*outputs.expr, input_dims);
    std::vector<std::vector<uint64_t>> output_dims;
    output_dims.reserve(outputs.outputs.size());
    for (const NamedOutput& output : outputs.outputs) {
        if (output.node_idx >= node_dims.size()) {
            throw std::runtime_error("inferOutputDims output " + output.name + " names a node outside the expression.");
        }
        output_dims.push_back(node_dims[output.node_idx]);
    }
    return output_dims;
}

}  // namespace ThorImplementation

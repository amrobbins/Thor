// Broadcast, layout and alias resolution for a fused stage's inputs: effective dims through reshapes, whether a stage
// needs a broadcast launch, input strides and the resolved broadcast groups. Split from FusedEquation.cpp.
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/FusedEquationParts.h"
#include "Utilities/Expression/ExprTraversal.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace std;
using DataType = ThorImplementation::DataType;

namespace ThorImplementation {

using namespace fused_equation_parts;

static bool anyRuntimeInputIsNonDenseTensorView(const std::vector<RuntimeInputValue>& values) {
    return std::any_of(values.begin(), values.end(), [](const RuntimeInputValue& value) {
        return runtimeInputIsNonDenseTensorView(value);
    });
}

static std::vector<uint64_t> computePackedOutputStrides(const std::vector<uint64_t>& outputDimensions) {
    const uint32_t rank = static_cast<uint32_t>(outputDimensions.size());
    std::vector<uint64_t> strides(rank, 1);

    if (rank == 0)
        return strides;

    strides[rank - 1] = 1;
    for (int64_t i = static_cast<int64_t>(rank) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * outputDimensions[static_cast<size_t>(i) + 1];
    }

    return strides;
}

// The input slots a fused stage's value at node_idx reads. Not a ragged marker's partition: the offsets tensor stays a
// stage input, read by the ragged launch wrapper, outside the fused value/broadcast input set.
static void collectReferencedLocalInputSlots(const PhysicalExpression& expr, uint32_t node_idx, std::unordered_set<uint32_t>& slots) {
    std::unordered_set<uint32_t> visited;
    visitReachable(
        expr,
        node_idx,
        visited,
        [&](uint32_t idx) {
            if (isInputOp(expr.nodes[idx].op)) {
                slots.insert(expr.nodes[idx].input_slot);
            }
        },
        DescendEverywhere{},
        [](const ExprNode& consumer, LogicalDependencyKind kind, uint32_t) {
            return isFusableOperandKind(kind) && !isRaggedMarkerPartition(consumer, kind);
        });
}

// The input slots read in the ordinary output/broadcast domain, which take broadcast offsets. Not:
//  - a ragged marker's partition (it selects the launch extent);
//  - what a STRIDED_VIEW_BACKWARD reads: its emitter evaluates the view-gradient source at an explicit view-linear
//    index, and that source may be a non-dense runtime view alias whose rank differs from the output's;
//  - a RoPE's position ids, read at the RoPE's own position index.
static void collectBroadcastOffsetLocalInputSlots(const PhysicalExpression& expr, uint32_t node_idx, std::unordered_set<uint32_t>& slots) {
    std::unordered_set<uint32_t> visited;
    visitReachable(
        expr,
        node_idx,
        visited,
        [&](uint32_t idx) {
            if (isInputOp(expr.nodes[idx].op)) {
                slots.insert(expr.nodes[idx].input_slot);
            }
        },
        [&](uint32_t idx) { return expr.nodes[idx].op != ExprOp::STRIDED_VIEW_BACKWARD; },
        [](const ExprNode& consumer, LogicalDependencyKind kind, uint32_t) {
            return isFusableOperandKind(kind) && !isRaggedMarkerPartition(consumer, kind) &&
                   kind != LogicalDependencyKind::RopePositionIds;
        });
}

static std::vector<uint64_t> logicalDimsForBroadcastComparison(const CompiledExecutionStage& stage,
                                                               size_t output_idx,
                                                               std::vector<uint64_t> physical_output_dims) {
    if (stage.outputs[output_idx].materialized_layout == MaterializedTensorLayout::Transposed) {
        if (stage.outputs[output_idx].transposed_vector_as_row && physical_output_dims.size() == 2 && physical_output_dims[1] == 1) {
            // A [K] value stored as [K, 1]: its logical (pre-transpose) dims are the row [1, K].
            return {1, physical_output_dims[0]};
        }
        if (physical_output_dims.size() < 2) {
            throw std::runtime_error("Transposed fused materialization requires a rank >= 2 output.");
        }
        std::swap(physical_output_dims[physical_output_dims.size() - 2], physical_output_dims[physical_output_dims.size() - 1]);
    }
    return physical_output_dims;
}

static bool stageHasShapeOnlyOps(const CompiledExecutionStage& stage) {
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel) {
        return false;
    }
    for (const ExprNode& node : stage.expr.nodes) {
        if (node.op == ExprOp::RESHAPE || node.op == ExprOp::STRIDED_VIEW || node.op == ExprOp::UNSQUEEZE || node.op == ExprOp::SQUEEZE) {
            return true;
        }
    }
    return false;
}

TensorPlacement pickStageOutputPlacement(const std::vector<RuntimeInputValue>& stage_inputs,
                                                const std::unordered_map<uint32_t, RuntimeInputValue>& available_values) {
    for (const RuntimeInputValue& input : stage_inputs) {
        std::optional<TensorPlacement> placement = runtimeInputPlacementOrNull(input);
        if (placement.has_value()) {
            return placement.value();
        }
    }
    if (!available_values.empty()) {
        for (const auto& [value_id, value] : available_values) {
            (void)value_id;
            std::optional<TensorPlacement> placement = runtimeInputPlacementOrNull(value);
            if (placement.has_value()) {
                return placement.value();
            }
        }
    }
    throw std::runtime_error("Unable to infer output placement for fused stage with no available tensors.");
}

static void mergeEffectiveInputDimsMaps(std::unordered_map<uint32_t, std::set<std::vector<uint64_t>>>& dst,
                                        const std::unordered_map<uint32_t, std::set<std::vector<uint64_t>>>& src) {
    for (const auto& [slot, dims_set] : src) {
        auto& out = dst[slot];
        out.insert(dims_set.begin(), dims_set.end());
    }
}

std::unordered_map<std::string, std::vector<uint64_t>> fused_equation_parts::defaultBackwardRequestedOutputShapes(
    const std::optional<BackwardEquationConfig>& backward_config,
    const std::vector<NamedInput>& root_inputs,
    const std::unordered_map<uint32_t, RuntimeInputValue>& root_values,
    const std::unordered_map<std::string, std::vector<uint64_t>>& requested_output_shapes) {
    std::unordered_map<std::string, std::vector<uint64_t>> effective = requested_output_shapes;

    if (!backward_config.has_value()) {
        return effective;
    }

    std::unordered_map<std::string, uint32_t> root_slot_by_name;
    root_slot_by_name.reserve(root_inputs.size());
    for (const NamedInput& input : root_inputs) {
        root_slot_by_name.emplace(input.name, input.slot);
    }

    for (const std::string& wrt_name : backward_config->wrt_names) {
        const std::string output_name = wrt_name + "_grad";
        if (effective.contains(output_name)) {
            continue;
        }

        auto slot_it = root_slot_by_name.find(wrt_name);
        if (slot_it == root_slot_by_name.end()) {
            continue;
        }

        auto value_it = root_values.find(slot_it->second);
        if (value_it == root_values.end()) {
            continue;
        }

        effective.emplace(output_name, runtimeInputDims(value_it->second));
    }

    return effective;
}

// An operand's broadcast dims below a reshape, carried to the reshape's output domain. Nullopt where the reshape merges
// or splits an axis along which the operand broadcasts (effective [2, 1, 4] under [2, 3, 4] -> [6, 4]): broadcast
// strides in the output domain cannot express that, and the stage is emitted index-mapped instead, evaluating each node
// in its own dims (SpecializedBroadcastGroup::index_mapped_reshape).
static std::optional<std::vector<uint64_t>> mapEffectiveDimsThroughDenseReshapeAlias(const std::vector<uint64_t>& source_dims,
                                                                                    const std::vector<uint64_t>& target_dims,
                                                                                    const std::vector<uint64_t>& effective_source_dims) {
    if (effective_source_dims == source_dims) {
        return target_dims;
    }

    if (effective_source_dims.size() > source_dims.size()) {
        std::ostringstream oss;
        oss << "Cannot map broadcast shape through dense reshape alias: effective rank exceeds source rank. "
            << "source_dims=" << dimsToString(source_dims) << ", effective_dims=" << dimsToString(effective_source_dims)
            << ", target_dims=" << dimsToString(target_dims);
        throw std::runtime_error(oss.str());
    }

    std::vector<uint64_t> padded_effective_source_dims(source_dims.size(), 1ULL);
    std::copy(effective_source_dims.begin(),
              effective_source_dims.end(),
              padded_effective_source_dims.begin() +
                  static_cast<std::ptrdiff_t>(source_dims.size() - effective_source_dims.size()));
    for (size_t axis = 0; axis < source_dims.size(); ++axis) {
        const uint64_t effective_dim = padded_effective_source_dims[axis];
        if (effective_dim != 1ULL && effective_dim != source_dims[axis]) {
            std::ostringstream oss;
            oss << "Cannot map non-broadcast-compatible effective shape through dense reshape alias. "
                << "source_dims=" << dimsToString(source_dims) << ", effective_dims=" << dimsToString(effective_source_dims)
                << ", padded_effective_dims=" << dimsToString(padded_effective_source_dims)
                << ", target_dims=" << dimsToString(target_dims);
            throw std::runtime_error(oss.str());
        }
    }

    if (numelFromDims(source_dims) != numelFromDims(target_dims)) {
        std::ostringstream oss;
        oss << "Cannot map broadcast shape through dense reshape alias with mismatched element counts. "
            << "source_dims=" << dimsToString(source_dims) << ", target_dims=" << dimsToString(target_dims);
        throw std::runtime_error(oss.str());
    }

    std::vector<uint64_t> mapped;
    mapped.reserve(target_dims.size());

    size_t src_begin = 0;
    size_t dst_begin = 0;
    while (src_begin < source_dims.size() || dst_begin < target_dims.size()) {
        if (src_begin >= source_dims.size() || dst_begin >= target_dims.size()) {
            std::ostringstream oss;
            oss << "Cannot map broadcast shape through dense reshape alias with unmatched axes. "
                << "source_dims=" << dimsToString(source_dims) << ", effective_dims=" << dimsToString(effective_source_dims)
                << ", target_dims=" << dimsToString(target_dims);
            throw std::runtime_error(oss.str());
        }

        uint64_t src_product = source_dims[src_begin];
        uint64_t dst_product = target_dims[dst_begin];
        size_t src_end = src_begin + 1;
        size_t dst_end = dst_begin + 1;

        while (src_product != dst_product) {
            if (src_product < dst_product) {
                if (src_end >= source_dims.size()) {
                    break;
                }
                if (src_product > std::numeric_limits<uint64_t>::max() / source_dims[src_end]) {
                    throw std::runtime_error("Source reshape partition product overflows uint64_t.");
                }
                src_product *= source_dims[src_end++];
            } else {
                if (dst_end >= target_dims.size()) {
                    break;
                }
                if (dst_product > std::numeric_limits<uint64_t>::max() / target_dims[dst_end]) {
                    throw std::runtime_error("Target reshape partition product overflows uint64_t.");
                }
                dst_product *= target_dims[dst_end++];
            }
        }

        if (src_product != dst_product) {
            std::ostringstream oss;
            oss << "Cannot partition dense reshape alias axes. source_dims=" << dimsToString(source_dims)
                << ", effective_dims=" << dimsToString(effective_source_dims) << ", target_dims=" << dimsToString(target_dims);
            throw std::runtime_error(oss.str());
        }

        bool source_chunk_is_full = true;
        bool source_chunk_is_scalar_broadcast = true;
        for (size_t axis = src_begin; axis < src_end; ++axis) {
            if (padded_effective_source_dims[axis] != source_dims[axis]) {
                source_chunk_is_full = false;
            }
            if (padded_effective_source_dims[axis] != 1ULL) {
                source_chunk_is_scalar_broadcast = false;
            }
        }

        if (source_chunk_is_full) {
            mapped.insert(mapped.end(), target_dims.begin() + static_cast<std::ptrdiff_t>(dst_begin),
                          target_dims.begin() + static_cast<std::ptrdiff_t>(dst_end));
        } else if (source_chunk_is_scalar_broadcast) {
            mapped.insert(mapped.end(), dst_end - dst_begin, 1ULL);
        } else if ((src_end - src_begin) == (dst_end - dst_begin)) {
            bool axes_match = true;
            for (size_t src_axis = src_begin, dst_axis = dst_begin; src_axis < src_end; ++src_axis, ++dst_axis) {
                if (source_dims[src_axis] != target_dims[dst_axis]) {
                    axes_match = false;
                    break;
                }
            }
            if (axes_match) {
                mapped.insert(mapped.end(), padded_effective_source_dims.begin() + static_cast<std::ptrdiff_t>(src_begin),
                              padded_effective_source_dims.begin() + static_cast<std::ptrdiff_t>(src_end));
            } else {
                return std::nullopt;  // a partial broadcast inside axes the reshape regroups
            }
        } else {
            return std::nullopt;  // a partial broadcast inside axes the reshape merges or splits
        }

        src_begin = src_end;
        dst_begin = dst_end;
    }

    if (mapped.size() != target_dims.size()) {
        throw std::runtime_error("Dense reshape broadcast mapping produced wrong rank.");
    }
    return mapped;
}

static std::unordered_map<uint32_t, std::set<std::vector<uint64_t>>> collectEffectiveInputDimsForNode(
    const PhysicalExpression& expr, const std::vector<std::vector<uint64_t>>& node_dims, uint32_t node_idx) {
    if (node_idx >= expr.nodes.size() || node_idx >= node_dims.size()) {
        throw std::runtime_error("collectEffectiveInputDimsForNode node index out of range.");
    }

    const ExprNode& node = expr.nodes[node_idx];
    // Exhaustive over ExprOp (no default): a new op fails the build here until it is handled.
    switch (node.op) {
        case ExprOp::INPUT: {
            return {{node.input_slot, {node_dims[node_idx]}}};
        }
        case ExprOp::RUNTIME_SCALAR:
        case ExprOp::TENSOR_RUNTIME_SCALAR:
        case ExprOp::SCALAR_FP:
            return {};
        case ExprOp::FILL:
            return {};
        case ExprOp::RAGGED_VALUEWISE_EXTENT:
            // Offsets are launch metadata, not a broadcast operand.
            return collectEffectiveInputDimsForNode(expr, node_dims, node.lhs);
        case ExprOp::TRANSPOSE: {
            auto result = collectEffectiveInputDimsForNode(expr, node_dims, node.lhs);
            // A non-terminal transpose is evaluated by the index-aware fused emitter.
            // For broadcast grouping, treat the child tensor inputs as if they are
            // consumed in the transposed node's output domain. The emitter itself
            // remaps the final output index back to the pre-transpose source index
            // before loading those inputs.
            for (auto& [slot, dims_set] : result) {
                dims_set.clear();
                dims_set.insert(node_dims[node_idx]);
            }
            return result;
        }
        case ExprOp::STRIDED_VIEW_BACKWARD: {
            auto result = collectEffectiveInputDimsForNode(expr, node_dims, node.lhs);
            // strided_view_backward is an index-aware gather from the view-gradient input
            // into the source-gradient output domain. The input tensor's physical rank
            // (the view's rank) is not broadcast against the output tensor rank (the
            // source's rank, e.g. a [B,S,H,D] view of a [B*S,W] source). Treat the referenced input as
            // effectively consumed in the output domain so broadcast planning keeps this
            // as a flat fused kernel instead of trying to build invalid rank-4 -> rank-2
            // broadcast strides.
            for (auto& [slot, dims_set] : result) {
                dims_set.clear();
                dims_set.insert(node_dims[node_idx]);
            }
            return result;
        }
        case ExprOp::RESHAPE: {
            auto result = collectEffectiveInputDimsForNode(expr, node_dims, node.lhs);
            for (auto& [slot, dims_set] : result) {
                std::set<std::vector<uint64_t>> mapped_dims;
                bool unmappable = false;
                for (const auto& dims : dims_set) {
                    std::optional<std::vector<uint64_t>> mapped =
                        mapEffectiveDimsThroughDenseReshapeAlias(node_dims[node.lhs], node_dims[node_idx], dims);
                    if (!mapped.has_value()) {
                        unmappable = true;
                        break;
                    }
                    mapped_dims.insert(std::move(mapped.value()));
                }
                if (unmappable) {
                    // Consumed in the reshape's output domain, as under a strided view: the index-mapped emitter
                    // carries each index back through the reshape and broadcasts the operand in its own dims.
                    mapped_dims = {node_dims[node_idx]};
                }
                dims_set = std::move(mapped_dims);
            }
            return result;
        }
        case ExprOp::STRIDED_VIEW:
        case ExprOp::UNSQUEEZE:
        case ExprOp::SQUEEZE: {
            auto result = collectEffectiveInputDimsForNode(expr, node_dims, node.lhs);
            for (auto& [slot, dims_set] : result) {
                dims_set.clear();
                dims_set.insert(node_dims[node_idx]);
            }
            return result;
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
        case ExprOp::BROADCAST_TO:
        case ExprOp::REDUCE_SUM:
        case ExprOp::REDUCE_PROD:
        case ExprOp::REDUCE_MIN:
        case ExprOp::REDUCE_MAX:
        case ExprOp::REDUCE_ARGMIN:
        case ExprOp::REDUCE_ARGMAX:
        case ExprOp::REDUCE_AVG:
        case ExprOp::REDUCE_NORM1:
        case ExprOp::REDUCE_NORM2:
        case ExprOp::REDUCE_SUM_SQUARES:
            return collectEffectiveInputDimsForNode(expr, node_dims, node.lhs);
        case ExprOp::ROPE: {
            // x's map, merged with those of RoPE's other fused operands (its sequence-length and position tensors).
            auto result = collectEffectiveInputDimsForNode(expr, node_dims, node.lhs);
            forEachNodeOperandOfKind(node, [&](uint32_t operand, LogicalDependencyKind kind) {
                if (kind != LogicalDependencyKind::Lhs && isFusableOperandKind(kind)) {
                    auto metadata = collectEffectiveInputDimsForNode(expr, node_dims, operand);
                    mergeEffectiveInputDimsMaps(result, metadata);
                }
            });
            return result;
        }
        case ExprOp::TAKE_ALONG_AXIS: {
            auto lhs_map = collectEffectiveInputDimsForNode(expr, node_dims, node.lhs);
            auto rhs_map = collectEffectiveInputDimsForNode(expr, node_dims, node.rhs);
            // take_along_axis is an index-aware gather. Both the values tensor
            // and the indices tensor are consumed in the gathered output domain
            // rather than in the values input's physical shape; otherwise
            // broadcast grouping tries to compare the pre-gather values shape
            // against the output/indices shape and rejects valid gathers.
            for (auto& [slot, dims_set] : lhs_map) {
                dims_set.clear();
                dims_set.insert(node_dims[node_idx]);
            }
            for (auto& [slot, dims_set] : rhs_map) {
                dims_set.clear();
                dims_set.insert(node_dims[node_idx]);
            }
            mergeEffectiveInputDimsMaps(lhs_map, rhs_map);
            return lhs_map;
        }
        case ExprOp::ADD:
        case ExprOp::SUB:
        case ExprOp::MUL:
        case ExprOp::DIV:
        case ExprOp::POW:
        case ExprOp::MIN:
        case ExprOp::MAX:
        case ExprOp::MIN_GRAD_LEFT:
        case ExprOp::MIN_GRAD_RIGHT:
        case ExprOp::MAX_GRAD_LEFT:
        case ExprOp::STOCHASTIC_ROUND_BF16:
        case ExprOp::STOCHASTIC_ROUND_FP16:
        case ExprOp::STOCHASTIC_ROUND_FP8_E4M3:
        case ExprOp::STOCHASTIC_ROUND_FP8_E5M2:
        case ExprOp::SCALE_GRADIENT:
        case ExprOp::MAX_GRAD_RIGHT:
        case ExprOp::EQUAL:
        case ExprOp::NOT_EQUAL:
        case ExprOp::LESS:
        case ExprOp::LESS_EQUAL:
        case ExprOp::GREATER:
        case ExprOp::GREATER_EQUAL:
        case ExprOp::LOGICAL_AND:
        case ExprOp::LOGICAL_OR: {
            auto lhs_map = collectEffectiveInputDimsForNode(expr, node_dims, node.lhs);
            auto rhs_map = collectEffectiveInputDimsForNode(expr, node_dims, node.rhs);
            mergeEffectiveInputDimsMaps(lhs_map, rhs_map);
            return lhs_map;
        }
        case ExprOp::DROPOUT:
        case ExprOp::WHERE: {
            auto cond_map = collectEffectiveInputDimsForNode(expr, node_dims, node.lhs);
            auto true_map = collectEffectiveInputDimsForNode(expr, node_dims, node.rhs);
            auto false_map = collectEffectiveInputDimsForNode(expr, node_dims, node.aux);
            mergeEffectiveInputDimsMaps(cond_map, true_map);
            mergeEffectiveInputDimsMaps(cond_map, false_map);
            return cond_map;
        }
        case ExprOp::SOFTMAX:
        case ExprOp::MATMUL:
        case ExprOp::GEMM:
        case ExprOp::CONV2D:
        case ExprOp::CONV2D_BACKWARD_DATA:
        case ExprOp::CONV2D_BACKWARD_FILTER:
        case ExprOp::CONV3D:
        case ExprOp::CONV3D_BACKWARD_DATA:
        case ExprOp::CONV3D_BACKWARD_FILTER:
        case ExprOp::REDUCE_MIN_BACKWARD:
        case ExprOp::REDUCE_MAX_BACKWARD:
        case ExprOp::SCAN_MIN_BACKWARD:
        case ExprOp::SCAN_MAX_BACKWARD:
        case ExprOp::SEGMENTED_SCAN_MIN_BACKWARD:
        case ExprOp::SEGMENTED_SCAN_MAX_BACKWARD:
        case ExprOp::SCAN:
        case ExprOp::RMSNORM:
        case ExprOp::LAYERNORM:
        case ExprOp::RMSNORM_BACKWARD_X:
        case ExprOp::RMSNORM_BACKWARD_SCALE:
        case ExprOp::ATTENTION:
        case ExprOp::ATTENTION_BACKWARD_Q:
        case ExprOp::ATTENTION_BACKWARD_K:
        case ExprOp::ATTENTION_BACKWARD_V:
        case ExprOp::ATTENTION_BACKWARD_BIAS:
        case ExprOp::EMBEDDING_LOOKUP:
        case ExprOp::CUDA_KERNEL_OUTPUT:
        case ExprOp::EINSUM:
        case ExprOp::EINSUM_BACKWARD:
        case ExprOp::SEGMENTED_SCAN:
        case ExprOp::SEGMENTED_REDUCE_SUM:
        case ExprOp::SEGMENTED_REDUCE_MIN:
        case ExprOp::SEGMENTED_REDUCE_MAX:
        case ExprOp::SEGMENTED_REDUCE_MEAN:
        case ExprOp::SEGMENTED_BROADCAST:
        case ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD:
        case ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD:
        case ExprOp::RAGGED_SOFTMAX_BACKWARD:
        case ExprOp::LAYERNORM_BACKWARD_X:
        case ExprOp::LAYERNORM_BACKWARD_SCALE:
        case ExprOp::LAYERNORM_BACKWARD_BIAS:
        case ExprOp::DIRECT_CONV1D:
        case ExprOp::DIRECT_CONV1D_BACKWARD_X:
        case ExprOp::DIRECT_CONV1D_BACKWARD_FILTER:
        case ExprOp::DIRECT_CONV1D_BACKWARD_BIAS:
        case ExprOp::TAKE_ALONG_AXIS_BACKWARD:
        case ExprOp::DIRECT_CONVND:
        case ExprOp::DIRECT_CONVND_BACKWARD_X:
        case ExprOp::DIRECT_CONVND_BACKWARD_FILTER:
        case ExprOp::DIRECT_CONVND_BACKWARD_BIAS:
        case ExprOp::FP8_QUANTIZE_BLOCKS:
        case ExprOp::FP8_BLOCKS_ALONG_ROWS:
        case ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS:
        case ExprOp::FP8_BLOCKS_ALONG_COLUMNS:
        case ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS:
            throw std::runtime_error("collectEffectiveInputDimsForNode encountered unknown ExprOp.");
    }
    throwExprOpOutsideEnum(node.op, "collectEffectiveInputDimsForNode");
}

// Whether a reshape among reachable_nodes merges or splits an axis along which an operand below it broadcasts
// (mapEffectiveDimsThroughDenseReshapeAlias gives nullopt): such a group is emitted index-mapped.
static bool reachableReshapeHidesPartialBroadcast(const PhysicalExpression& expr,
                                                  const std::vector<std::vector<uint64_t>>& node_dims,
                                                  const std::unordered_set<uint32_t>& reachable_nodes) {
    for (uint32_t node_idx : reachable_nodes) {
        if (node_idx >= expr.nodes.size() || expr.nodes[node_idx].op != ExprOp::RESHAPE) {
            continue;
        }
        const ExprNode& node = expr.nodes[node_idx];
        for (const auto& [slot, dims_set] : collectEffectiveInputDimsForNode(expr, node_dims, node.lhs)) {
            (void)slot;
            for (const auto& dims : dims_set) {
                if (!mapEffectiveDimsThroughDenseReshapeAlias(node_dims[node.lhs], node_dims[node_idx], dims).has_value()) {
                    return true;
                }
            }
        }
    }
    return false;
}

bool fused_equation_parts::fusedStageRequiresBroadcastLaunch(const CompiledExecutionStage& stage,
                                                             const std::vector<RuntimeInputValue>& stage_inputs,
                                                             const std::unordered_map<std::string, std::vector<uint64_t>>& requested_output_shapes,
                                                             bool trust_requested_output_shapes,
                                                             std::vector<uint64_t>& resolved_output_dims) {
    resolved_output_dims.clear();

    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel) {
        return false;
    }

    if (expressionNeedsOutputCoordinates(stage.expr)) {
        if (!stage.outputs.empty()) {
            resolved_output_dims = resolveOutputDimsForStageOutput(stage, 0, stage_inputs);
        }
        return true;
    }

    if (stageHasShapeOnlyOps(stage)) {
        if (!stage.outputs.empty()) {
            resolved_output_dims = resolveOutputDimsForStageOutput(stage, 0, stage_inputs);
        }
        return true;
    }

    if (stage_inputs.empty()) {
        if (!stage.outputs.empty()) {
            resolved_output_dims = resolveOutputDimsForStageOutput(stage, 0, stage_inputs);
            auto requested_it = requested_output_shapes.find(stage.outputs[0].name);
            if (requested_it != requested_output_shapes.end() && !requested_it->second.empty()) {
                resolved_output_dims = requested_it->second;
            }
        }
        return false;
    }

    const bool requires_strided_view_broadcast = anyRuntimeInputIsNonDenseTensorView(stage_inputs);

    bool have_common_output_dims = false;
    std::vector<uint64_t> common_output_dims;
    for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
        std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, output_idx, stage_inputs);
        auto requested_it = requested_output_shapes.find(stage.outputs[output_idx].name);
        if (requested_it != requested_output_shapes.end() && !requested_it->second.empty()) {
            if (!trust_requested_output_shapes) {
                verifyRequestedOutputLayout(requested_it->second, output_dims);
            }
            output_dims = requested_it->second;
        }

        output_dims = logicalDimsForBroadcastComparison(stage, output_idx, std::move(output_dims));

        if (!have_common_output_dims) {
            common_output_dims = output_dims;
            have_common_output_dims = true;
        } else if (output_dims != common_output_dims) {
            return true;
        }
    }

    std::vector<std::vector<uint64_t>> stage_input_dims;
    stage_input_dims.reserve(stage_inputs.size());
    for (const RuntimeInputValue& input : stage_inputs) {
        stage_input_dims.push_back(runtimeInputDims(input));
    }

    std::unordered_map<uint32_t, std::set<std::vector<uint64_t>>> effective_dims_by_slot;
    for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
        std::unordered_set<uint32_t> reachable_nodes;
        collectReachableLocalNodes(stage.expr, stage.outputs[output_idx].local_node_idx, reachable_nodes);

        const auto node_dims = inferFusedStageNodeDimsForReachable(stage.expr, stage_input_dims, reachable_nodes);

        auto per_output = collectEffectiveInputDimsForNode(stage.expr, node_dims, stage.outputs[output_idx].local_node_idx);
        mergeEffectiveInputDimsMaps(effective_dims_by_slot, per_output);
    }

    bool requires_broadcast = false;
    for (const auto& [slot, dims_set] : effective_dims_by_slot) {
        for (const auto& dims : dims_set) {
            if (dims.empty()) {
                continue;
            }
            if (dims != common_output_dims) {
                requires_broadcast = true;
                break;
            }
        }
        if (requires_broadcast) {
            break;
        }
    }

    if (have_common_output_dims) {
        resolved_output_dims = common_output_dims;
    }

    return requires_broadcast || requires_strided_view_broadcast;
}

static std::vector<uint64_t> computeInputPackedStridesForBroadcast(const std::vector<uint64_t>& input_dims,
                                                                   const std::vector<uint64_t>& output_dims) {
    if (input_dims.size() > output_dims.size()) {
        throw std::runtime_error("Input rank exceeds broadcast output rank.");
    }

    const size_t rank = output_dims.size();

    std::vector<uint64_t> padded_dims(rank, 1ULL);
    std::copy(input_dims.begin(), input_dims.end(), padded_dims.begin() + (rank - input_dims.size()));

    std::vector<uint64_t> packed_strides(rank, 1ULL);
    if (rank > 0) {
        packed_strides[rank - 1] = 1ULL;
        for (int64_t i = static_cast<int64_t>(rank) - 2; i >= 0; --i) {
            packed_strides[static_cast<size_t>(i)] = packed_strides[static_cast<size_t>(i) + 1] * padded_dims[static_cast<size_t>(i) + 1];
        }
    }

    std::vector<uint64_t> result(rank, 0ULL);
    for (size_t axis = 0; axis < rank; ++axis) {
        const uint64_t in_dim = padded_dims[axis];
        const uint64_t out_dim = output_dims[axis];

        if (in_dim == out_dim) {
            result[axis] = packed_strides[axis];
        } else if (in_dim == 1ULL) {
            result[axis] = 0ULL;
        } else {
            std::ostringstream oss;
            oss << "Input dimensions are not broadcast-compatible with output dimensions. "
                << "axis=" << axis << ", input_dims=" << dimsToString(input_dims) << ", padded_input_dims=" << dimsToString(padded_dims)
                << ", output_dims=" << dimsToString(output_dims) << ", conflicting_in_dim=" << in_dim
                << ", conflicting_out_dim=" << out_dim;
            throw std::runtime_error(oss.str());
        }
    }

    return result;
}

static std::vector<uint64_t> computeInputStridesForBroadcastFromVisibleLayout(
    const std::vector<uint64_t>& visible_dims,
    const std::vector<uint64_t>& visible_strides,
    const std::vector<uint64_t>& output_dims) {
    if (visible_dims.size() != visible_strides.size()) {
        throw std::runtime_error("Visible tensor dimensions and strides must have the same rank.");
    }
    if (visible_dims.size() > output_dims.size()) {
        throw std::runtime_error("Input rank exceeds broadcast output rank.");
    }

    const size_t rank = output_dims.size();

    std::vector<uint64_t> padded_dims(rank, 1ULL);
    std::vector<uint64_t> padded_strides(rank, 0ULL);
    const size_t axis_offset = rank - visible_dims.size();
    for (size_t i = 0; i < visible_dims.size(); ++i) {
        padded_dims[axis_offset + i] = visible_dims[i];
        padded_strides[axis_offset + i] = visible_strides[i];
    }

    std::vector<uint64_t> result(rank, 0ULL);
    for (size_t axis = 0; axis < rank; ++axis) {
        const uint64_t in_dim = padded_dims[axis];
        const uint64_t out_dim = output_dims[axis];

        if (in_dim == out_dim) {
            result[axis] = padded_strides[axis];
        } else if (in_dim == 1ULL) {
            result[axis] = 0ULL;
        } else {
            std::ostringstream oss;
            oss << "Input dimensions are not broadcast-compatible with output dimensions. "
                << "axis=" << axis << ", input_dims=" << dimsToString(visible_dims)
                << ", padded_input_dims=" << dimsToString(padded_dims) << ", output_dims=" << dimsToString(output_dims)
                << ", conflicting_in_dim=" << in_dim << ", conflicting_out_dim=" << out_dim;
            throw std::runtime_error(oss.str());
        }
    }

    return result;
}

static std::vector<uint64_t> mapNonDenseVisibleStridesThroughSingletonShapeChange(
    const std::vector<uint64_t>& visible_dims,
    const std::vector<uint64_t>& visible_strides,
    const std::vector<uint64_t>& effective_dims) {
    if (visible_dims.size() != visible_strides.size()) {
        throw std::runtime_error("Visible tensor dimensions and strides must have the same rank.");
    }
    if (visible_dims == effective_dims) {
        return visible_strides;
    }

    // UNSQUEEZE/SQUEEZE do not alter which storage element a non-singleton
    // logical coordinate names. Explicit RESHAPE retains Thor's stricter dense-alias
    // contract and is validated separately before fused broadcast planning.
    // Preserve the visible stride for every
    // non-singleton axis and give inserted singleton axes stride zero.
    //
    // More general reshapes of a non-dense view are intentionally rejected:
    // flattening/splitting non-singleton axes requires proving affine layout
    // compatibility, which is a different operation from singleton-axis
    // shape changes and must not silently assume packed storage.
    std::vector<uint64_t> visible_non_singleton_dims;
    std::vector<uint64_t> visible_non_singleton_strides;
    visible_non_singleton_dims.reserve(visible_dims.size());
    visible_non_singleton_strides.reserve(visible_dims.size());
    for (size_t axis = 0; axis < visible_dims.size(); ++axis) {
        if (visible_dims[axis] != 1ULL) {
            visible_non_singleton_dims.push_back(visible_dims[axis]);
            visible_non_singleton_strides.push_back(visible_strides[axis]);
        }
    }

    std::vector<uint64_t> effective_non_singleton_dims;
    effective_non_singleton_dims.reserve(effective_dims.size());
    for (uint64_t dim : effective_dims) {
        if (dim != 1ULL) {
            effective_non_singleton_dims.push_back(dim);
        }
    }

    if (visible_non_singleton_dims.size() != effective_non_singleton_dims.size()) {
        std::ostringstream oss;
        oss << "Fused kernels can only consume a non-dense tensor view through shape changes that insert or remove singleton axes. "
            << "visible_dims=" << dimsToString(visible_dims) << ", effective_dims=" << dimsToString(effective_dims);
        throw std::runtime_error(oss.str());
    }
    for (size_t axis = 0; axis < visible_non_singleton_dims.size(); ++axis) {
        if (visible_non_singleton_dims[axis] != effective_non_singleton_dims[axis]) {
            std::ostringstream oss;
            oss << "Fused kernels can only consume a non-dense tensor view through shape changes that insert or remove singleton axes. "
                << "visible_dims=" << dimsToString(visible_dims) << ", effective_dims=" << dimsToString(effective_dims);
            throw std::runtime_error(oss.str());
        }
    }

    std::vector<uint64_t> effective_strides(effective_dims.size(), 0ULL);
    size_t non_singleton_axis = 0;
    for (size_t axis = 0; axis < effective_dims.size(); ++axis) {
        if (effective_dims[axis] == 1ULL) {
            continue;
        }
        effective_strides[axis] = visible_non_singleton_strides[non_singleton_axis++];
    }
    return effective_strides;
}

enum class RuntimeAliasLayoutKind : uint8_t {
    ComputedValue,
    DenseStorageAlias,
    NonDenseStorageAlias,
};

static bool dimensionsAndStridesAreDenseContiguous(const std::vector<uint64_t>& dims,
                                                    const std::vector<uint64_t>& strides) {
    if (dims.size() != strides.size()) {
        throw std::runtime_error("Tensor dimensions and strides must have the same rank.");
    }
    std::vector<uint64_t> dense_strides(dims.size(), 1ULL);
    if (!dims.empty()) {
        for (size_t axis = dims.size() - 1; axis > 0; --axis) {
            dense_strides[axis - 1] = dense_strides[axis] * dims[axis];
        }
    }
    return strides == dense_strides;
}

static RuntimeAliasLayoutKind runtimeAliasLayoutKindForNode(
    const PhysicalExpression& expr,
    const std::vector<std::vector<uint64_t>>& node_dims,
    uint32_t node_idx,
    const std::vector<RuntimeInputValue>& stage_inputs) {
    if (node_idx >= expr.nodes.size() || node_idx >= node_dims.size()) {
        throw std::runtime_error("Runtime alias-layout node index out of range.");
    }

    const ExprNode& node = expr.nodes[node_idx];
    switch (node.op) {
        case ExprOp::INPUT: {
            if (node.input_slot >= stage_inputs.size()) {
                throw std::runtime_error("Runtime alias-layout input slot out of range.");
            }
            return runtimeInputIsNonDenseTensorView(stage_inputs[node.input_slot])
                       ? RuntimeAliasLayoutKind::NonDenseStorageAlias
                       : RuntimeAliasLayoutKind::DenseStorageAlias;
        }
        case ExprOp::STRIDED_VIEW:
            if (node.view_dims.size() != node.view_strides.size()) {
                throw std::runtime_error("Strided-view alias dimensions and strides must have the same rank.");
            }
            return dimensionsAndStridesAreDenseContiguous(node.view_dims, node.view_strides)
                       ? RuntimeAliasLayoutKind::DenseStorageAlias
                       : RuntimeAliasLayoutKind::NonDenseStorageAlias;
        case ExprOp::UNSQUEEZE:
        case ExprOp::SQUEEZE:
            return runtimeAliasLayoutKindForNode(expr, node_dims, node.lhs, stage_inputs);
        case ExprOp::RESHAPE: {
            const RuntimeAliasLayoutKind source_kind =
                runtimeAliasLayoutKindForNode(expr, node_dims, node.lhs, stage_inputs);
            if (source_kind == RuntimeAliasLayoutKind::NonDenseStorageAlias) {
                return RuntimeAliasLayoutKind::NonDenseStorageAlias;
            }
            return source_kind == RuntimeAliasLayoutKind::ComputedValue
                       ? RuntimeAliasLayoutKind::ComputedValue
                       : RuntimeAliasLayoutKind::DenseStorageAlias;
        }
        default:
            // A real computation defines a new dense logical value. A reshape applied
            // to that value is not a storage alias of any non-dense runtime input.
            return RuntimeAliasLayoutKind::ComputedValue;
    }
}

static void validateDenseReshapeAliasSources(
    const PhysicalExpression& expr,
    const std::vector<std::vector<uint64_t>>& node_dims,
    const std::unordered_set<uint32_t>& reachable_nodes,
    const std::vector<RuntimeInputValue>& stage_inputs) {
    for (uint32_t node_idx : reachable_nodes) {
        if (node_idx >= expr.nodes.size()) {
            throw std::runtime_error("Reachable fused node index out of range while validating reshape aliases.");
        }
        const ExprNode& node = expr.nodes[node_idx];
        if (node.op != ExprOp::RESHAPE) {
            continue;
        }
        if (node.lhs == UINT32_MAX) {
            throw std::runtime_error("Expression reshape is missing its source node.");
        }
        if (runtimeAliasLayoutKindForNode(expr, node_dims, node.lhs, stage_inputs) ==
            RuntimeAliasLayoutKind::NonDenseStorageAlias) {
            throw std::runtime_error(
                "Runtime dense reshape alias cannot be applied to a non-dense tensor view; "
                "materialize the view or use an explicit strided/unsqueeze/squeeze alias.");
        }
    }
}

static std::vector<uint64_t> computeRuntimeInputStridesForBroadcast(const RuntimeInputValue& input,
                                                                    const std::vector<uint64_t>& effective_dims,
                                                                    const std::vector<uint64_t>& output_dims) {
    if (!runtimeInputIsNonDenseTensorView(input)) {
        return computeInputPackedStridesForBroadcast(effective_dims, output_dims);
    }

    const std::vector<uint64_t> effective_strides = mapNonDenseVisibleStridesThroughSingletonShapeChange(
        runtimeInputDims(input), runtimeInputStridesForShapeKey(input), effective_dims);
    return computeInputStridesForBroadcastFromVisibleLayout(effective_dims, effective_strides, output_dims);
}

std::vector<ResolvedBroadcastGroup> fused_equation_parts::buildResolvedBroadcastGroups(const CompiledExecutionStage& stage,
                                                                                       const std::vector<RuntimeInputValue>& stage_inputs) {
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel) {
        throw std::runtime_error("buildResolvedBroadcastGroups expects a fused-kernel stage.");
    }
    if (stage_inputs.size() != stage.input_value_ids.size()) {
        throw std::runtime_error("buildResolvedBroadcastGroups stage input count mismatch.");
    }

    std::vector<std::vector<uint64_t>> stage_input_dims;
    stage_input_dims.reserve(stage_inputs.size());
    for (const RuntimeInputValue& input : stage_inputs) {
        stage_input_dims.push_back(runtimeInputDims(input));
    }

    std::map<std::vector<uint64_t>, std::vector<uint32_t>> outputs_by_dims;
    for (uint32_t out_idx = 0; out_idx < stage.outputs.size(); ++out_idx) {
        std::vector<uint64_t> physical_output_dims = resolveOutputDimsForStageOutput(stage, out_idx, stage_input_dims);
        std::vector<uint64_t> logical_output_dims = logicalDimsForBroadcastComparison(stage, out_idx, std::move(physical_output_dims));
        outputs_by_dims[logical_output_dims].push_back(out_idx);
    }

    auto effective_dims_maps_equal = [](const std::unordered_map<uint32_t, std::set<std::vector<uint64_t>>>& a,
                                        const std::unordered_map<uint32_t, std::set<std::vector<uint64_t>>>& b) {
        if (a.size() != b.size()) {
            return false;
        }

        for (const auto& [slot, dims_set_a] : a) {
            auto it = b.find(slot);
            if (it == b.end()) {
                return false;
            }
            if (dims_set_a != it->second) {
                return false;
            }
        }

        return true;
    };

    std::vector<ResolvedBroadcastGroup> groups;

    for (const auto& [output_dims, output_indices] : outputs_by_dims) {
        struct OutputInfo {
            uint32_t out_idx;
            std::vector<std::vector<uint64_t>> node_dims;
            std::unordered_map<uint32_t, std::set<std::vector<uint64_t>>> effective_dims_by_slot;
            std::unordered_set<uint32_t> used_slots_set;
            std::unordered_set<uint32_t> broadcast_offset_slots_set;
            bool index_mapped_reshape = false;
        };

        std::vector<OutputInfo> infos;
        infos.reserve(output_indices.size());

        for (uint32_t out_idx : output_indices) {
            std::unordered_set<uint32_t> reachable_nodes;
            collectReachableLocalNodes(stage.expr, stage.outputs[out_idx].local_node_idx, reachable_nodes);
            const auto node_dims = inferFusedStageNodeDimsForReachable(stage.expr, stage_input_dims, reachable_nodes);
            validateDenseReshapeAliasSources(stage.expr, node_dims, reachable_nodes, stage_inputs);

            OutputInfo info;
            info.out_idx = out_idx;
            info.node_dims = node_dims;
            collectReferencedLocalInputSlots(stage.expr, stage.outputs[out_idx].local_node_idx, info.used_slots_set);
            collectBroadcastOffsetLocalInputSlots(stage.expr, stage.outputs[out_idx].local_node_idx, info.broadcast_offset_slots_set);
            info.effective_dims_by_slot = collectEffectiveInputDimsForNode(stage.expr, node_dims, stage.outputs[out_idx].local_node_idx);
            info.index_mapped_reshape = reachableReshapeHidesPartialBroadcast(stage.expr, node_dims, reachable_nodes);

            infos.push_back(std::move(info));
        }

        std::vector<std::vector<uint32_t>> compatible_subgroups;
        std::vector<std::unordered_map<uint32_t, std::set<std::vector<uint64_t>>>> subgroup_effective_dims;
        std::vector<std::unordered_set<uint32_t>> subgroup_used_slots;
        std::vector<std::unordered_set<uint32_t>> subgroup_broadcast_offset_slots;

        for (const auto& info : infos) {
            bool placed = false;
            for (size_t group_i = 0; group_i < compatible_subgroups.size(); ++group_i) {
                if (effective_dims_maps_equal(subgroup_effective_dims[group_i], info.effective_dims_by_slot)) {
                    compatible_subgroups[group_i].push_back(info.out_idx);
                    subgroup_used_slots[group_i].insert(info.used_slots_set.begin(), info.used_slots_set.end());
                    subgroup_broadcast_offset_slots[group_i].insert(info.broadcast_offset_slots_set.begin(), info.broadcast_offset_slots_set.end());
                    placed = true;
                    break;
                }
            }

            if (!placed) {
                compatible_subgroups.push_back({info.out_idx});
                subgroup_effective_dims.push_back(info.effective_dims_by_slot);
                subgroup_used_slots.push_back(info.used_slots_set);
                subgroup_broadcast_offset_slots.push_back(info.broadcast_offset_slots_set);
            }
        }

        for (size_t subgroup_i = 0; subgroup_i < compatible_subgroups.size(); ++subgroup_i) {
            const auto& subgroup_output_indices = compatible_subgroups[subgroup_i];
            const auto& effective_dims_by_slot = subgroup_effective_dims[subgroup_i];
            const auto& used_slots_set = subgroup_used_slots[subgroup_i];
            const auto& broadcast_offset_slots_set = subgroup_broadcast_offset_slots[subgroup_i];

            std::vector<uint32_t> used_input_slots(used_slots_set.begin(), used_slots_set.end());
            std::sort(used_input_slots.begin(), used_input_slots.end());

            SpecializedBroadcastGroup specialized;
            specialized.output_indices = subgroup_output_indices;
            specialized.output_dims = output_dims;
            specialized.numel = product(output_dims);
            specialized.used_input_slots = used_input_slots;
            specialized.node_dims.assign(stage.expr.nodes.size(), {});
            for (const OutputInfo& info : infos) {
                if (std::find(subgroup_output_indices.begin(), subgroup_output_indices.end(), info.out_idx) == subgroup_output_indices.end()) {
                    continue;
                }
                specialized.index_mapped_reshape = specialized.index_mapped_reshape || info.index_mapped_reshape;
                for (size_t node_i = 0; node_i < info.node_dims.size(); ++node_i) {
                    if (info.node_dims[node_i].empty()) {
                        continue;
                    }
                    if (!specialized.node_dims[node_i].empty() && specialized.node_dims[node_i] != info.node_dims[node_i]) {
                        throw std::runtime_error("Broadcast group resolved conflicting local node dimensions for subgroup.");
                    }
                    specialized.node_dims[node_i] = info.node_dims[node_i];
                }
            }

            const std::vector<uint64_t> output_strides = computePackedOutputStrides(output_dims);
            const bool force_all_output_axes = expressionNeedsOutputCoordinates(stage.expr);

            std::vector<std::vector<uint64_t>> input_strides_by_used;
            input_strides_by_used.reserve(used_input_slots.size());
            specialized.used_input_broadcast_offset_required.reserve(used_input_slots.size());
            specialized.used_input_visible_dims.reserve(used_input_slots.size());
            specialized.used_input_visible_strides.reserve(used_input_slots.size());
            for (uint32_t slot : used_input_slots) {
                if (slot >= stage_inputs.size()) {
                    throw std::runtime_error("Broadcast group input slot out of range.");
                }

                const bool offset_required = broadcast_offset_slots_set.contains(slot);
                specialized.used_input_broadcast_offset_required.push_back(offset_required);
                specialized.used_input_visible_dims.push_back(runtimeInputDims(stage_inputs[slot]));
                specialized.used_input_visible_strides.push_back(runtimeInputStridesForShapeKey(stage_inputs[slot]));

                std::vector<uint64_t> effective_dims = runtimeInputDims(stage_inputs[slot]);
                auto dims_it = effective_dims_by_slot.find(slot);
                if (dims_it != effective_dims_by_slot.end()) {
                    if (dims_it->second.size() > 1) {
                        std::ostringstream oss;
                        oss << "Broadcast group input slot " << slot << " is used with multiple logical shapes in one fused stage. shapes=";
                        bool first = true;
                        for (const auto& dims : dims_it->second) {
                            if (!first) {
                                oss << ", ";
                            }
                            first = false;
                            oss << dimsToString(dims);
                        }
                        throw std::runtime_error(oss.str());
                    }
                    if (!dims_it->second.empty()) {
                        effective_dims = *dims_it->second.begin();
                    }
                }

                if (offset_required) {
                    input_strides_by_used.push_back(
                        computeRuntimeInputStridesForBroadcast(stage_inputs[slot], effective_dims, output_dims));
                } else {
                    input_strides_by_used.emplace_back(output_dims.size(), 0ULL);
                }
            }

            specialized.used_input_load_kinds.assign(used_input_slots.size(), SpecializedInputLoadKind::ScalarPack);
            if (!output_dims.empty() && (output_dims.back() % 2ULL) == 0ULL) {
                const size_t innermost_axis = output_dims.size() - 1ULL;
                for (size_t used_i = 0; used_i < used_input_slots.size(); ++used_i) {
                    // Pair-vector loads are safe when two adjacent output lanes map to two
                    // adjacent input scalars along the innermost logical axis. Requiring an
                    // even innermost output extent avoids pairs crossing a row boundary.
                    if (input_strides_by_used[used_i][innermost_axis] == 1ULL) {
                        specialized.used_input_load_kinds[used_i] = SpecializedInputLoadKind::NativeVector;
                    }
                }
            }

            for (size_t axis = 0; axis < output_dims.size(); ++axis) {
                if (!force_all_output_axes && output_dims[axis] == 1ULL) {
                    continue;
                }

                SpecializedBroadcastAxis axis_desc;
                axis_desc.dim = output_dims[axis];
                axis_desc.output_stride = output_strides[axis];
                axis_desc.input_strides.resize(used_input_slots.size(), 0ULL);

                bool any_nonzero = false;
                for (size_t used_i = 0; used_i < used_input_slots.size(); ++used_i) {
                    axis_desc.input_strides[used_i] = input_strides_by_used[used_i][axis];
                    if (axis_desc.input_strides[used_i] != 0ULL) {
                        any_nonzero = true;
                    }
                }

                if (any_nonzero || force_all_output_axes) {
                    specialized.active_axes.push_back(std::move(axis_desc));
                }
            }

            groups.push_back(ResolvedBroadcastGroup{std::move(specialized)});
        }
    }

    std::sort(groups.begin(), groups.end(), [](const ResolvedBroadcastGroup& a, const ResolvedBroadcastGroup& b) {
        return a.specialized.numel > b.specialized.numel;
    });

    return groups;
}

}  // namespace ThorImplementation

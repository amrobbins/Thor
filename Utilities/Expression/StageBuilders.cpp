#include "Utilities/Expression/StageBuilders.h"
#include "Utilities/Expression/ExprTraversal.h"
#include "Utilities/Expression/ExprNodeFields.h"

#include "Utilities/Expression/CudaKernelExpression.h"
#include "Utilities/Expression/EquationCompilerInternal.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/LogicalExpression.h"
#include "Utilities/TensorOperations/Ragged/RowPartitionDTypePolicy.h"
#include "Utilities/TensorOperations/Reduction/SegmentedReducer.h"
#include "Utilities/TensorOperations/Scan/ScanMinMaxBackward.h"
#include "Utilities/TensorOperations/Scan/SegmentedScan.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace std;

namespace ThorImplementation {

// The fused stage's deduplication key: the whole node, its references already renumbered to the deduplicated nodes.
// Two nodes are one when their op and every field match (ExprNodeFields.h; a double by its bits).
struct StageNodeKey {
    ExprNode node;

    bool operator==(const StageNodeKey& other) const { return exprNodeFieldsEqual(node, other.node); }
};

struct StageNodeKeyHash {
    size_t operator()(const StageNodeKey& key) const noexcept { return exprNodeFieldsHash(key.node); }
};

// Stage-local CSE is an implementation optimization, not expression identity. The key compares every field, so it
// cannot merge two nodes that differ; the list says which ops may be merged at all, and leaves out the ones whose
// identity is the point (an extent marker) or whose stage keeps each application (everything not fusable).
static bool isStageLocalCseEligibleOp(ExprOp op) {
    // Exhaustive over ExprOp (no default): a new op fails the build here until it is handled.
    switch (op) {
        case ExprOp::INPUT:
        case ExprOp::RUNTIME_SCALAR:
        case ExprOp::TENSOR_RUNTIME_SCALAR:
        case ExprOp::SCALAR_FP:
        case ExprOp::FILL:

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
        case ExprOp::MAX_GRAD_RIGHT:
        case ExprOp::STOCHASTIC_ROUND_BF16:
        case ExprOp::STOCHASTIC_ROUND_FP16:
        case ExprOp::STOCHASTIC_ROUND_FP8_E4M3:
        case ExprOp::STOCHASTIC_ROUND_FP8_E5M2:
        case ExprOp::SCALE_GRADIENT:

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

        case ExprOp::WHERE:
        case ExprOp::ROPE:
        case ExprOp::RESHAPE:
        case ExprOp::STRIDED_VIEW:
        case ExprOp::STRIDED_VIEW_BACKWARD:
        case ExprOp::UNSQUEEZE:
        case ExprOp::SQUEEZE:
        case ExprOp::TRANSPOSE:
        case ExprOp::TAKE_ALONG_AXIS:
        case ExprOp::BROADCAST_TO:
            return true;

        case ExprOp::RAGGED_VALUEWISE_EXTENT:
            // This marker carries partition-source/runtime-extent semantics and
            // intentionally remains identity-preserving inside a fused stage.
            return false;

        case ExprOp::SOFTMAX:
        case ExprOp::MATMUL:
        case ExprOp::GEMM:
        case ExprOp::CONV2D:
        case ExprOp::CONV2D_BACKWARD_DATA:
        case ExprOp::CONV2D_BACKWARD_FILTER:
        case ExprOp::CONV3D:
        case ExprOp::CONV3D_BACKWARD_DATA:
        case ExprOp::CONV3D_BACKWARD_FILTER:
        case ExprOp::REDUCE_SUM:
        case ExprOp::REDUCE_PROD:
        case ExprOp::REDUCE_MIN:
        case ExprOp::REDUCE_MAX:
        case ExprOp::REDUCE_ARGMIN:
        case ExprOp::REDUCE_ARGMAX:
        case ExprOp::REDUCE_MIN_BACKWARD:
        case ExprOp::REDUCE_MAX_BACKWARD:
        case ExprOp::SCAN_MIN_BACKWARD:
        case ExprOp::SCAN_MAX_BACKWARD:
        case ExprOp::SEGMENTED_SCAN_MIN_BACKWARD:
        case ExprOp::SEGMENTED_SCAN_MAX_BACKWARD:
        case ExprOp::REDUCE_AVG:
        case ExprOp::REDUCE_NORM1:
        case ExprOp::REDUCE_NORM2:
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
        case ExprOp::REDUCE_SUM_SQUARES:
        case ExprOp::RAGGED_SOFTMAX_BACKWARD:
        case ExprOp::LAYERNORM_BACKWARD_X:
        case ExprOp::LAYERNORM_BACKWARD_SCALE:
        case ExprOp::LAYERNORM_BACKWARD_BIAS:
        case ExprOp::DIRECT_CONV1D:
        case ExprOp::DIRECT_CONV1D_BACKWARD_X:
        case ExprOp::DIRECT_CONV1D_BACKWARD_FILTER:
        case ExprOp::DIRECT_CONV1D_BACKWARD_BIAS:
        case ExprOp::DROPOUT:
        case ExprOp::TAKE_ALONG_AXIS_BACKWARD:
        case ExprOp::POOL:
        case ExprOp::POOL_BACKWARD:
        case ExprOp::UPSAMPLE:
        case ExprOp::UPSAMPLE_BACKWARD:
        case ExprOp::DIRECT_CONVND:
        case ExprOp::DIRECT_CONVND_BACKWARD_X:
        case ExprOp::DIRECT_CONVND_BACKWARD_FILTER:
        case ExprOp::DIRECT_CONVND_BACKWARD_BIAS:
        case ExprOp::FP8_QUANTIZE_BLOCKS:
        case ExprOp::FP8_BLOCKS_ALONG_ROWS:
        case ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS:
        case ExprOp::FP8_BLOCKS_ALONG_COLUMNS:
        case ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS:
            return false;
    }
    throwExprOpOutsideEnum(op, "isStageLocalCseEligibleOp");
}

static void deduplicateFusedStageExpr(PhysicalExpression& stage_expr,
                                        std::vector<CompiledStageOutput>& stage_outputs,
                                        std::vector<uint32_t>& logical_node_multiplicities) {
    if (stage_outputs.empty()) {
        throw std::runtime_error("deduplicateFusedStageExpr requires at least one stage output.");
    }

    std::vector<ExprNode> dedup_nodes;
    dedup_nodes.reserve(stage_expr.nodes.size());
    logical_node_multiplicities.clear();
    logical_node_multiplicities.reserve(stage_expr.nodes.size());

    std::unordered_map<StageNodeKey, uint32_t, StageNodeKeyHash> key_to_new_idx;
    std::vector<uint32_t> old_to_new(stage_expr.nodes.size(), UINT32_MAX);

    std::function<uint32_t(uint32_t)> remapNode = [&](uint32_t old_idx) -> uint32_t {
        if (old_idx >= stage_expr.nodes.size()) {
            throw std::runtime_error("deduplicateFusedStageExpr saw node index out of range.");
        }

        if (old_to_new[old_idx] != UINT32_MAX) {
            return old_to_new[old_idx];
        }

        ExprNode n = stage_expr.nodes[old_idx];
        // buildFusedStage copied only fused-stage operands into the stage (requireFusedStageOperandKind).
        forEachNodeOperandSlotOfKind(n, [&](uint32_t& operand, LogicalDependencyKind) { operand = remapNode(operand); });

        if (isCommutativeOp(n.op) && Expression::isBinaryOp(n.op) && n.lhs > n.rhs) {
            std::swap(n.lhs, n.rhs);
        }

        if (isStageLocalCseEligibleOp(n.op)) {
            StageNodeKey key{n};
            auto it = key_to_new_idx.find(key);
            if (it != key_to_new_idx.end()) {
                if (logical_node_multiplicities.at(it->second) == std::numeric_limits<uint32_t>::max()) {
                    throw std::runtime_error("Fused-stage logical node multiplicity overflow.");
                }
                ++logical_node_multiplicities[it->second];
                old_to_new[old_idx] = it->second;
                return it->second;
            }

            uint32_t new_idx = static_cast<uint32_t>(dedup_nodes.size());
            dedup_nodes.push_back(std::move(n));
            logical_node_multiplicities.push_back(1);
            key_to_new_idx.emplace(std::move(key), new_idx);
            old_to_new[old_idx] = new_idx;
            return new_idx;
        }

        // An op off the list keeps each of its nodes.
        uint32_t new_idx = static_cast<uint32_t>(dedup_nodes.size());
        dedup_nodes.push_back(std::move(n));
        logical_node_multiplicities.push_back(1);
        old_to_new[old_idx] = new_idx;
        return new_idx;
    };

    for (CompiledStageOutput& output : stage_outputs) {
        output.local_node_idx = remapNode(output.local_node_idx);
    }

    stage_expr.nodes = std::move(dedup_nodes);
    stage_expr.output_node = stage_outputs.front().local_node_idx;
}

static void compactFusedStageInputs(PhysicalExpression& stage_expr, std::vector<uint32_t>& stage_input_value_ids) {
    if (stage_expr.inputs.size() != stage_input_value_ids.size()) {
        throw std::runtime_error("Fused stage input metadata mismatch while compacting deduplicated stage inputs.");
    }

    std::vector<uint8_t> slot_used(stage_expr.inputs.size(), 0);
    for (const ExprNode& node : stage_expr.nodes) {
        if (!isInputOp(node.op)) {
            continue;
        }

        if (node.input_slot >= slot_used.size()) {
            throw std::runtime_error("Leaf input slot out of range while compacting deduplicated fused stage inputs.");
        }

        slot_used[node.input_slot] = 1;
    }

    bool needs_compaction = false;
    for (uint32_t slot = 0; slot < slot_used.size(); ++slot) {
        if (!slot_used[slot]) {
            needs_compaction = true;
            break;
        }
    }

    if (!needs_compaction) {
        return;
    }

    std::vector<uint32_t> old_to_new_slot(stage_expr.inputs.size(), UINT32_MAX);

    std::vector<NamedInput> compacted_inputs;
    compacted_inputs.reserve(stage_expr.inputs.size());

    std::vector<uint32_t> compacted_input_value_ids;
    compacted_input_value_ids.reserve(stage_input_value_ids.size());

    for (uint32_t old_slot = 0; old_slot < stage_expr.inputs.size(); ++old_slot) {
        if (!slot_used[old_slot]) {
            continue;
        }

        uint32_t new_slot = static_cast<uint32_t>(compacted_inputs.size());
        old_to_new_slot[old_slot] = new_slot;

        NamedInput input = stage_expr.inputs[old_slot];
        input.slot = new_slot;
        compacted_inputs.push_back(std::move(input));
        compacted_input_value_ids.push_back(stage_input_value_ids[old_slot]);
    }

    for (ExprNode& node : stage_expr.nodes) {
        if (!isInputOp(node.op)) {
            continue;
        }

        if (node.input_slot >= old_to_new_slot.size() || old_to_new_slot[node.input_slot] == UINT32_MAX) {
            throw std::runtime_error("Encountered unresolved leaf input slot while compacting deduplicated fused stage inputs.");
        }

        node.input_slot = old_to_new_slot[node.input_slot];
    }

    stage_expr.inputs = std::move(compacted_inputs);
    stage_input_value_ids = std::move(compacted_input_value_ids);
}

std::optional<uint32_t> directInputSlot(const PhysicalExpression& expr, uint32_t node_idx) {
    if (node_idx == UINT32_MAX || node_idx >= expr.nodes.size()) {
        return std::nullopt;
    }
    const ExprNode& node = expr.nodes[node_idx];
    if (node.op != ExprOp::INPUT) {
        return std::nullopt;
    }
    return node.input_slot;
}

std::optional<DirectRaggedRuntimeExtent> directRaggedRuntimeExtent(const PhysicalExpression& expr, uint32_t node_idx) {
    if (node_idx == UINT32_MAX || node_idx >= expr.nodes.size()) {
        return std::nullopt;
    }
    const ExprNode& marker = expr.nodes[node_idx];
    if (marker.op != ExprOp::RAGGED_VALUEWISE_EXTENT) {
        return std::nullopt;
    }
    if (marker.lhs == UINT32_MAX || marker.lhs >= expr.nodes.size() || marker.rhs == UINT32_MAX || marker.rhs >= expr.nodes.size()) {
        throw std::runtime_error("RAGGED_VALUEWISE_EXTENT is missing values or offsets input.");
    }
    const ExprNode& offsets = expr.nodes[marker.rhs];
    if (offsets.op != ExprOp::INPUT || offsets.input_slot >= expr.inputs.size()) {
        throw std::runtime_error("Ragged stage-boundary runtime extent requires canonical direct-input offsets.");
    }
    if (marker.ragged_runtime_batch_size == 0 || marker.ragged_runtime_max_active_values == 0 ||
        marker.ragged_runtime_elements_per_value == 0) {
        throw std::runtime_error("RAGGED_VALUEWISE_EXTENT is missing runtime partition metadata.");
    }
    return DirectRaggedRuntimeExtent{
        .values_node = marker.lhs,
        .offsets_node = marker.rhs,
        .offsets_input_slot = offsets.input_slot,
        .source = marker.ragged_runtime_extent_source,
        .batch_size = marker.ragged_runtime_batch_size,
        .max_active_values = marker.ragged_runtime_max_active_values,
        .elements_per_value = marker.ragged_runtime_elements_per_value,
    };
}

uint32_t attentionOperandSourceNode(const PhysicalExpression& expr, uint32_t node_idx) {
    const std::optional<DirectRaggedRuntimeExtent> extent = directRaggedRuntimeExtent(expr, node_idx);
    if (!extent.has_value()) {
        return node_idx;
    }
    const ExprNode& marker = expr.nodes[node_idx];
    const ExprNode& values = expr.nodes[extent->values_node];
    const bool same_dtype = !marker.output_dtype.has_value() || !values.output_dtype.has_value() ||
                            marker.output_dtype.value() == values.output_dtype.value();
    return same_dtype ? extent->values_node : node_idx;
}

uint32_t peelExplicitTransposeChain(const PhysicalExpression& expr, uint32_t node_idx, bool& transpose_toggled) {
    transpose_toggled = false;
    uint32_t current = node_idx;
    while (current != UINT32_MAX && current < expr.nodes.size() && expr.nodes[current].op == ExprOp::TRANSPOSE) {
        const ExprNode& transpose = expr.nodes[current];
        if (transpose.lhs == UINT32_MAX || transpose.lhs >= expr.nodes.size()) {
            throw std::runtime_error("Transpose node missing valid lhs input while peeling matmul/gemm transpose dependency.");
        }
        transpose_toggled = !transpose_toggled;
        current = transpose.lhs;
    }
    return current;
}

bool inputRequiresMaterialization(const ExprNode& node) {
    if (node.op != ExprOp::INPUT) {
        return false;
    }
    if (!node.input_tensor_dtype.has_value() || !node.output_dtype.has_value()) {
        return false;
    }
    return node.input_tensor_dtype.value() != node.output_dtype.value();
}

uint32_t viewReadByReshape(const PhysicalExpression& expr, uint32_t reshape_idx) {
    if (expr.nodes.at(reshape_idx).op != ExprOp::RESHAPE) {
        return UINT32_MAX;
    }
    uint32_t view_idx = expr.nodes[reshape_idx].lhs;
    while (view_idx < expr.nodes.size() && (expr.nodes[view_idx].op == ExprOp::SQUEEZE || expr.nodes[view_idx].op == ExprOp::UNSQUEEZE)) {
        view_idx = expr.nodes[view_idx].lhs;
    }
    if (view_idx >= expr.nodes.size() || expr.nodes[view_idx].op != ExprOp::STRIDED_VIEW) {
        return UINT32_MAX;
    }
    const ExprNode& view = expr.nodes[view_idx];
    uint64_t dense = 1;
    for (size_t axis = view.view_dims.size(); axis-- > 0;) {
        if (view.view_strides.at(axis) != dense) return view_idx;
        if (view.view_dims[axis] == 0) return UINT32_MAX;  // the source's extent, which the stamp knows: it decides
        dense *= view.view_dims[axis];
    }
    return UINT32_MAX;
}

void collectFusableRegionStoppingAt(const PhysicalExpression& expr,
                                    uint32_t root_idx,
                                    const std::unordered_set<uint32_t>& forced_boundary_nodes,
                                    std::unordered_set<uint32_t>& region_nodes,
                                    bool allow_internal_strided_view) {
    if (forced_boundary_nodes.count(root_idx)) {
        throw std::runtime_error("collectFusableRegionStoppingAt root cannot be a forced boundary node.");
    }

    // The views a reshape reads as no alias of them could (viewReadByReshape).
    std::unordered_set<uint32_t> views_under_reshapes;
    for (uint32_t i = 0; i < expr.nodes.size(); ++i) {
        if (const uint32_t view_idx = viewReadByReshape(expr, i); view_idx != UINT32_MAX) views_under_reshapes.insert(view_idx);
    }

    auto canTraverseInternalStridedView = [&](uint32_t view_idx) -> bool {
        if (view_idx >= expr.nodes.size() || expr.nodes[view_idx].op != ExprOp::STRIDED_VIEW) {
            return false;
        }
        if (views_under_reshapes.contains(view_idx)) {
            return true;
        }
        // A view straight over an input stored in another dtype than its node's (an FP16 tensor read as an FP32
        // input): as a storage alias it needs that input materialized in the node's dtype first, a stage of its own
        // that writes a converted copy of the whole tensor (BoxIoU on FP16 boxes, zip 2333: one such stage an input).
        // Inside the region the view is an index mapping and the read converts, as any input read does.
        const uint32_t view_source_idx = expr.nodes[view_idx].lhs;
        if (view_source_idx < expr.nodes.size() && expr.nodes[view_source_idx].op == ExprOp::INPUT &&
            inputRequiresMaterialization(expr.nodes[view_source_idx])) {
            return true;
        }
        if (!allow_internal_strided_view) {
            return false;
        }

        // A ragged trailing slice over an already-materialized value (most notably
        // the [T, 2H] projection feeding SwiGLU) should remain a runtime storage
        // alias, not an index-mapped fused operation.  Walking the STRIDED_VIEW
        // into the fused region hides that alias from the runtime broadcast planner
        // and forces the device-runtime ragged stage onto the scalar indexed emitter.
        //
        // Keep an internal view only when externalizing it would require materializing
        // an otherwise-fusable producer. Storage-alias chains that ultimately rest on
        // a root input or an existing stage boundary are free to externalize.
        uint32_t source_idx = expr.nodes[view_idx].lhs;
        while (source_idx < expr.nodes.size() &&
               (expr.nodes[source_idx].op == ExprOp::STRIDED_VIEW || expr.nodes[source_idx].op == ExprOp::RESHAPE)) {
            source_idx = expr.nodes[source_idx].lhs;
        }
        if (source_idx >= expr.nodes.size()) {
            throw std::runtime_error("Internal strided-view source is out of range.");
        }

        const ExprNode& source = expr.nodes[source_idx];
        if (source.op == ExprOp::INPUT) {
            return inputRequiresMaterialization(source);
        }
        return !isExpressionCompilerStageBoundaryOp(source.op);
    };

    // A region grows along a fusable node's operands into every operand that is not a stage boundary (an internal
    // strided view excepted) or a forced boundary.
    auto inRegion = [&](uint32_t idx) {
        return (!isExpressionCompilerStageBoundaryOp(expr.nodes[idx].op) || canTraverseInternalStridedView(idx)) && !forced_boundary_nodes.count(idx);
    };
    visitReachable(
        expr,
        root_idx,
        region_nodes,
        [&](uint32_t node_idx) {
            if (isExpressionCompilerStageBoundaryOp(expr.nodes[node_idx].op) && !canTraverseInternalStridedView(node_idx)) {
                throw std::runtime_error("collectFusableRegion called on stage-boundary root.");
            }
        },
        DescendEverywhere{},
        [&](const ExprNode&, LogicalDependencyKind kind, uint32_t operand) { return isFusableOperandKind(kind) && inRegion(operand); });
}

void collectFusableRegion(const PhysicalExpression& expr, uint32_t root_idx, std::unordered_set<uint32_t>& region_nodes) {
    static const std::unordered_set<uint32_t> no_forced_boundaries;
    collectFusableRegionStoppingAt(expr, root_idx, no_forced_boundaries, region_nodes);
}

// CudaKernelExpression outputs and einsums are opaque stage boundaries. Their dependencies are emitted/materialized
// separately through operand_list_nodes rather than lhs/rhs, so logical-transpose analysis must not descend through them.
static bool descendForLogicalTranspose(const PhysicalExpression& expr, uint32_t node_idx) {
    return expr.nodes[node_idx].op != ExprOp::CUDA_KERNEL_OUTPUT && !isAnyEinsumOp(expr.nodes[node_idx].op);
}

bool subgraphContainsLogicalTranspose(const PhysicalExpression& expr, uint32_t root_idx) {
    return anyReachable(
        expr,
        root_idx,
        [&](uint32_t node_idx) { return expr.nodes[node_idx].op == ExprOp::TRANSPOSE; },
        [&](uint32_t node_idx) { return descendForLogicalTranspose(expr, node_idx); },
        FollowValueOperands{});
}

std::vector<uint32_t> collectReachableLogicalTransposeNodes(const PhysicalExpression& expr, uint32_t root_idx) {
    std::unordered_set<uint32_t> visited;
    std::vector<uint32_t> transpose_nodes;
    visitReachable(
        expr,
        root_idx,
        visited,
        [&](uint32_t node_idx) {
            if (expr.nodes[node_idx].op == ExprOp::TRANSPOSE) {
                transpose_nodes.push_back(node_idx);
            }
        },
        [&](uint32_t node_idx) { return descendForLogicalTranspose(expr, node_idx); },
        FollowValueOperands{});
    return transpose_nodes;
}

// An UNSQUEEZE that only prepends axes (0, 1, ..., k - 1): the output's index stays right-aligned onto its operand's.
static bool unsqueezePrependsAxesOnly(const ExprNode& node) {
    std::vector<uint64_t> axes = node.unsqueeze_axes;
    std::sort(axes.begin(), axes.end());
    axes.erase(std::unique(axes.begin(), axes.end()), axes.end());
    for (uint64_t i = 0; i < axes.size(); ++i) {
        if (axes[i] != i) {
            return false;
        }
    }
    return true;
}

// The ops a stage read through the tiled logical-transpose consumer cannot hold (its emitter has no form for them).
static bool logicalTransposeConsumerCannotHold(ExprOp op) {
    return op == ExprOp::ROPE || op == ExprOp::TAKE_ALONG_AXIS || op == ExprOp::STRIDED_VIEW_BACKWARD || op == ExprOp::DROPOUT;
}

std::unordered_set<uint32_t> collectUnsupportedLogicalTransposeBoundaries(const PhysicalExpression& expr, uint32_t root_idx) {
    std::unordered_set<uint32_t> visited;
    std::unordered_set<uint32_t> forced_boundaries;
    visitReachable(
        expr,
        root_idx,
        visited,
        [&](uint32_t node_idx) {
            // A transpose whose source holds another logical transpose becomes a boundary; the walk stops there.
            const ExprNode& node = expr.nodes[node_idx];
            if (node.op != ExprOp::TRANSPOSE) {
                return;
            }
            if (node.lhs == UINT32_MAX || node.lhs >= expr.nodes.size()) {
                throw std::runtime_error("Malformed transpose while collecting unsupported logical transpose boundaries.");
            }
            if (subgraphContainsLogicalTranspose(expr, node.lhs)) {
                forced_boundaries.insert(node_idx);
            }
        },
        [&](uint32_t node_idx) { return !forced_boundaries.contains(node_idx) && descendForLogicalTranspose(expr, node_idx); },
        FollowValueOperands{});

    // The stage the transposes left in it would be: when it holds an op the consumer cannot emit, every transpose in it
    // becomes a boundary (materialized transposed, then read as an ordinary input).
    std::unordered_set<uint32_t> region;
    collectFusableRegionStoppingAt(expr, root_idx, forced_boundaries, region);
    const bool consumer_cannot_hold_region = std::any_of(region.begin(), region.end(), [&](uint32_t node_idx) {
        return logicalTransposeConsumerCannotHold(expr.nodes[node_idx].op);
    });

    // A transpose reached from the root through a squeeze, a strided view or an unsqueeze that inserts an inner axis is
    // read at an index the consumer's tiles do not give (it reads a frontier at the output element's own (batch, row,
    // column)), so it becomes a boundary too. A reshape is left to the stamp, which knows whether it keeps the index.
    std::set<std::pair<uint32_t, bool>> walked;
    std::vector<std::pair<uint32_t, bool>> stack{{root_idx, false}};
    while (!stack.empty()) {
        const auto [node_idx, index_changed] = stack.back();
        stack.pop_back();
        if (!region.contains(node_idx) || !walked.insert({node_idx, index_changed}).second) {
            continue;
        }
        const ExprNode& node = expr.nodes[node_idx];
        if (node.op == ExprOp::TRANSPOSE) {
            if (index_changed || consumer_cannot_hold_region) {
                forced_boundaries.insert(node_idx);
            }
            continue;
        }
        const bool changes_index = node.op == ExprOp::SQUEEZE || node.op == ExprOp::STRIDED_VIEW ||
                                   (node.op == ExprOp::UNSQUEEZE && !unsqueezePrependsAxesOnly(node));
        forEachNodeOperandOfKind(node, [&](uint32_t operand, LogicalDependencyKind kind) {
            if (FollowValueOperands{}(node, kind, operand)) {
                stack.push_back({operand, index_changed || changes_index});
            }
        });
    }
    return forced_boundaries;
}

void requireFusedStageOperandKind(const ExprNode& node, LogicalDependencyKind kind) {
    if (!isFusableOperandKind(kind)) {
        throw std::runtime_error(std::string("A fused stage cannot read the ") +
                                 (kind == LogicalDependencyKind::Count ? "custom kernel input" : logicalDependencyKindName(kind)) +
                                 " operand of " + opName(node.op) + ".");
    }
}

void collectBoundaryDependencies(const PhysicalExpression& expr,
                                 const std::unordered_set<uint32_t>& region_nodes,
                                 std::unordered_set<uint32_t>& boundary_nodes) {
    for (uint32_t node_idx : region_nodes) {
        forEachNodeOperandOfKind(expr.nodes[node_idx], [&](uint32_t operand, LogicalDependencyKind kind) {
            if (!isFusableOperandKind(kind)) {
                return;
            }
            if (operand >= expr.nodes.size()) {
                throw std::runtime_error("Invalid operand node index in expression.");
            }
            if (!region_nodes.count(operand) && isExpressionCompilerStageBoundaryOp(expr.nodes[operand].op)) {
                boundary_nodes.insert(operand);
            }
        });
    }
}

PhysicalExecutionStage buildFusedStage(const PhysicalExpression& expr,
                                       const std::unordered_set<uint32_t>& region_nodes,
                                       const std::vector<RequestedStageOutput>& requested_outputs,
                                       const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    if (requested_outputs.empty()) {
        throw std::runtime_error("buildFusedStage requires at least one requested output.");
    }

    std::vector<uint32_t> sorted_nodes(region_nodes.begin(), region_nodes.end());
    std::sort(sorted_nodes.begin(), sorted_nodes.end());

    PhysicalExpression stage_expr;
    stage_expr.nodes.reserve(sorted_nodes.size());

    std::unordered_map<uint32_t, uint32_t> old_to_new_node_idx;

    std::vector<uint32_t> stage_input_value_ids;
    std::unordered_map<uint32_t, uint32_t> value_id_to_local_input_slot;

    auto getOrCreateLocalInputSlot =
        [&](uint32_t value_id, NamedInput::Kind kind, const std::optional<std::string>& preferred_name = std::nullopt) -> uint32_t {
        auto it = value_id_to_local_input_slot.find(value_id);
        if (it != value_id_to_local_input_slot.end()) {
            return it->second;
        }

        uint32_t local_slot = static_cast<uint32_t>(stage_input_value_ids.size());
        stage_input_value_ids.push_back(value_id);
        value_id_to_local_input_slot.emplace(value_id, local_slot);

        NamedInput input;
        input.name = preferred_name.has_value() ? *preferred_name : ("__arg" + std::to_string(local_slot));
        input.slot = local_slot;
        input.kind = kind;
        stage_expr.inputs.push_back(std::move(input));

        return local_slot;
    };

    for (uint32_t old_idx : sorted_nodes) {
        ExprNode new_node = expr.nodes[old_idx];

        if (isInputOp(new_node.op)) {
            uint32_t value_id = new_node.input_slot;
            const NamedInput& root_input = expr.inputs.at(value_id);
            new_node.input_slot = getOrCreateLocalInputSlot(value_id, root_input.kind, root_input.name);
        } else {
            auto remapParent = [&](uint32_t old_parent, const char* field_name) -> uint32_t {
                auto it = old_to_new_node_idx.find(old_parent);
                if (it != old_to_new_node_idx.end()) {
                    return it->second;
                }

                auto out_it = node_output_value_id.find(old_parent);
                if (out_it == node_output_value_id.end()) {
                    throw std::runtime_error(std::string("Missing value id for fused stage ") + field_name + " boundary input.");
                }

                ExprNode input_node;
                input_node.op = ExprOp::INPUT;
                input_node.input_slot = getOrCreateLocalInputSlot(out_it->second, NamedInput::Kind::Tensor);

                // This local INPUT stands in for the already-materialized parent value
                // crossing a stage boundary, so it should inherit that value's dtype semantics.
                input_node.input_tensor_dtype = expr.nodes[old_parent].output_dtype;
                input_node.output_dtype = expr.nodes[old_parent].output_dtype;
                input_node.compute_dtype = expr.nodes[old_parent].compute_dtype;
                input_node.backward_output_dtype = expr.nodes[old_parent].backward_output_dtype;
                input_node.backward_compute_dtype = expr.nodes[old_parent].backward_compute_dtype;

                uint32_t new_input_idx = static_cast<uint32_t>(stage_expr.nodes.size());
                stage_expr.nodes.push_back(std::move(input_node));
                old_to_new_node_idx[old_parent] = new_input_idx;
                return new_input_idx;
            };

            forEachNodeOperandSlotOfKind(new_node, [&](uint32_t& operand, LogicalDependencyKind kind) {
                requireFusedStageOperandKind(new_node, kind);
                operand = remapParent(operand, logicalDependencyKindName(kind));
            });
        }

        uint32_t new_idx = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(new_node));
        old_to_new_node_idx[old_idx] = new_idx;
    }

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.reserve(requested_outputs.size());

    for (const RequestedStageOutput& requested : requested_outputs) {
        auto it = old_to_new_node_idx.find(requested.old_root_idx);
        if (it == old_to_new_node_idx.end()) {
            throw std::runtime_error("Failed to remap fused stage output node.");
        }

        stage_outputs.push_back(CompiledStageOutput{
            .name = requested.name,
            .local_node_idx = it->second,
            .value_id = requested.value_id,
            .materialized_layout = requested.materialized_layout,
            .transposed_vector_as_row = requested.transposed_vector_as_row,
        });
    }

    if (!stage_outputs.empty()) {
        stage_expr.output_node = stage_outputs.front().local_node_idx;
    }

    std::vector<uint32_t> logical_node_multiplicities;
    deduplicateFusedStageExpr(stage_expr, stage_outputs, logical_node_multiplicities);
    compactFusedStageInputs(stage_expr, stage_input_value_ids);

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::FusedKernel,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(stage_input_value_ids),
        .outputs = std::move(stage_outputs),
        .logical_node_multiplicities = std::move(logical_node_multiplicities),
    };
}

PhysicalExecutionStage buildCudaKernelStage(const PhysicalExpression& expr,
                                            const std::vector<RequestedStageOutput>& requested_outputs,
                                            const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    if (requested_outputs.empty()) {
        throw std::runtime_error("buildCudaKernelStage requires at least one requested output.");
    }

    const ExprNode& first_output = expr.nodes.at(requested_outputs.front().old_root_idx);
    if (first_output.op != ExprOp::CUDA_KERNEL_OUTPUT) {
        throw std::runtime_error("buildCudaKernelStage called on non-CUDA-kernel output node.");
    }
    const uint32_t spec_idx = first_output.cuda_kernel_spec_index;
    if (spec_idx >= expr.cuda_kernel_expressions.size() || !expr.cuda_kernel_expressions[spec_idx]) {
        throw std::runtime_error("buildCudaKernelStage references missing CUDA kernel spec.");
    }

    PhysicalExpression stage_expr;
    stage_expr.cuda_kernel_expressions.push_back(expr.cuda_kernel_expressions[spec_idx]);

    std::vector<uint32_t> stage_input_value_ids;
    std::vector<uint32_t> local_input_node_indices;
    local_input_node_indices.reserve(first_output.operand_list_nodes.size());

    for (uint32_t input_idx : first_output.operand_list_nodes) {
        if (input_idx >= expr.nodes.size()) {
            throw std::runtime_error("buildCudaKernelStage input node index out of range.");
        }

        const ExprNode& parent = expr.nodes[input_idx];
        uint32_t value_id = UINT32_MAX;
        NamedInput::Kind input_kind = NamedInput::Kind::Tensor;
        std::string local_name = "__arg" + std::to_string(stage_input_value_ids.size());
        if ((isInputOp(parent.op)) &&
            !inputRequiresMaterialization(parent)) {
            value_id = parent.input_slot;
            if (value_id >= expr.inputs.size()) {
                throw std::runtime_error("buildCudaKernelStage root input slot out of range.");
            }
            input_kind = expr.inputs[value_id].kind;
            local_name = expr.inputs[value_id].name;
        } else {
            auto value_it = node_output_value_id.find(input_idx);
            if (value_it == node_output_value_id.end()) {
                throw std::runtime_error("buildCudaKernelStage missing value id for kernel input dependency.");
            }
            value_id = value_it->second;
        }

        const uint32_t local_slot = static_cast<uint32_t>(stage_input_value_ids.size());
        stage_input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{local_name, local_slot, input_kind});

        ExprNode local_input;
        local_input.op = parent.op == ExprOp::TENSOR_RUNTIME_SCALAR ? ExprOp::TENSOR_RUNTIME_SCALAR
                         : parent.op == ExprOp::RUNTIME_SCALAR      ? ExprOp::RUNTIME_SCALAR
                                                                    : ExprOp::INPUT;
        local_input.input_slot = local_slot;
        local_input.input_tensor_dtype = parent.output_dtype;
        local_input.output_dtype = parent.output_dtype;
        local_input.compute_dtype = parent.compute_dtype;
        local_input.backward_output_dtype = parent.backward_output_dtype;
        local_input.backward_compute_dtype = parent.backward_compute_dtype;

        const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(local_input));
        local_input_node_indices.push_back(local_node_idx);
    }

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.reserve(requested_outputs.size());
    for (const RequestedStageOutput& requested : requested_outputs) {
        const ExprNode& old_node = expr.nodes.at(requested.old_root_idx);
        if (old_node.op != ExprOp::CUDA_KERNEL_OUTPUT || old_node.cuda_kernel_spec_index != spec_idx) {
            throw std::runtime_error("buildCudaKernelStage requested output does not belong to the same CUDA kernel spec.");
        }
        if (old_node.operand_list_nodes != first_output.operand_list_nodes) {
            throw std::runtime_error("buildCudaKernelStage requested outputs have mismatched input ABI nodes.");
        }

        ExprNode new_node = old_node;
        new_node.cuda_kernel_spec_index = 0;
        new_node.operand_list_nodes = local_input_node_indices;
        const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(new_node));
        stage_outputs.push_back(CompiledStageOutput{
            .name = requested.name,
            .local_node_idx = local_node_idx,
            .value_id = requested.value_id,
            .materialized_layout = requested.materialized_layout,
        });
    }

    return PhysicalExecutionStage{
        PhysicalExecutionStage::Kind::CudaKernel, std::move(stage_expr), std::move(stage_input_value_ids), std::move(stage_outputs), {}};
}

PhysicalExecutionStage buildReductionStage(const PhysicalExpression& expr,
                                           uint32_t node_idx,
                                           uint32_t output_value_id,
                                           const std::string& output_name,
                                           const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isReductionOp(node.op)) {
        throw std::runtime_error("buildReductionStage called on non-reduction node.");
    }

    if (node.lhs == UINT32_MAX) {
        throw std::runtime_error("Reduction node missing lhs input.");
    }

    PhysicalExpression stage_expr;
    stage_expr.inputs.push_back(NamedInput{"__arg0", 0});

    ExprNode reduction = node;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(1);
    std::optional<DataType> actual_input_dtype = std::nullopt;

    uint32_t parent_idx = reduction.lhs;
    if (parent_idx >= expr.nodes.size()) {
        throw std::runtime_error("Reduction input node index out of range.");
    }

    const ExprNode& parent = expr.nodes[parent_idx];
    auto out_it = node_output_value_id.find(parent_idx);
    if (out_it != node_output_value_id.end()) {
        input_value_ids.push_back(out_it->second);
        actual_input_dtype = parent.output_dtype;
    } else if (parent.op == ExprOp::INPUT) {
        input_value_ids.push_back(parent.input_slot);
        actual_input_dtype = parent.input_tensor_dtype;
    } else {
        throw std::runtime_error("Missing value id for reduction input.");
    }

    if (!parent.output_dtype.has_value()) {
        throw std::runtime_error("Reduction parent node is missing resolved output_dtype.");
    }
    if (!actual_input_dtype.has_value()) {
        throw std::runtime_error("Reduction parent node is missing resolved actual input dtype.");
    }

    const DataType supported_input_dtype = toSupportedInputDType(node.op, actual_input_dtype.value());

    ExprNode input_node;
    input_node.op = ExprOp::INPUT;
    input_node.input_slot = 0;

    // This local INPUT node represents the already-materialized value produced by the parent expression feeding the
    // reduction. Dense value and arg reductions consume that storage dtype directly; FP32 conversion happens lazily
    // inside the central CUB reduction iterator rather than through a materialized compatibility tensor.
    input_node.input_tensor_dtype = supported_input_dtype;
    input_node.output_dtype = supported_input_dtype;
    input_node.compute_dtype = defaultComputeDType(supported_input_dtype);
    input_node.backward_output_dtype = supported_input_dtype;
    input_node.backward_compute_dtype = defaultComputeDType(supported_input_dtype);

    stage_expr.nodes.push_back(std::move(input_node));

    reduction.lhs = 0;
    reduction.rhs = UINT32_MAX;
    reduction.reduction_axes = node.reduction_axes;
    reduction.squeeze_axes = node.squeeze_axes;
    reduction.compute_dtype = node.compute_dtype;

    stage_expr.nodes.push_back(std::move(reduction));
    stage_expr.output_node = 1;

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = 1,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = isArgMinMaxOp(node.op) ? PhysicalExecutionStage::Kind::ArgMinMax : PhysicalExecutionStage::Kind::Reduction,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

static bool isArgScanExpressionOp(ScanOp op) { return op == ScanOp::ArgMin || op == ScanOp::ArgMax; }

static bool isValueScanExpressionOp(ScanOp op) { return op == ScanOp::Min || op == ScanOp::Max; }

static bool scanOpsAreValueIndexPair(ScanOp a, ScanOp b) {
    return (a == ScanOp::Min && b == ScanOp::ArgMin) || (a == ScanOp::ArgMin && b == ScanOp::Min) ||
           (a == ScanOp::Max && b == ScanOp::ArgMax) || (a == ScanOp::ArgMax && b == ScanOp::Max);
}

static bool scanNodesCanShareValueIndexStage(const ExprNode& a, const ExprNode& b) {
    if (!isScanOp(a.op) || !isScanOp(b.op) || a.op != b.op) {
        return false;
    }
    if (!scanOpsAreValueIndexPair(a.scan_op, b.scan_op)) {
        return false;
    }
    return a.lhs == b.lhs && a.rhs == b.rhs && a.scan_mode == b.scan_mode && a.scan_axis == b.scan_axis &&
           a.scan_reverse == b.scan_reverse;
}

uint32_t findPairedScanNode(const PhysicalExpression& expr, uint32_t node_idx) {
    if (node_idx >= expr.nodes.size()) {
        return UINT32_MAX;
    }
    const ExprNode& root = expr.nodes[node_idx];
    if (!isScanOp(root.op) || (!isValueScanExpressionOp(root.scan_op) && !isArgScanExpressionOp(root.scan_op))) {
        return UINT32_MAX;
    }
    for (uint32_t candidate_idx = 0; candidate_idx < expr.nodes.size(); ++candidate_idx) {
        if (candidate_idx == node_idx) {
            continue;
        }
        if (scanNodesCanShareValueIndexStage(root, expr.nodes[candidate_idx])) {
            return candidate_idx;
        }
    }
    return UINT32_MAX;
}

PhysicalExecutionStage buildSegmentedReductionStage(const PhysicalExpression& expr,
                                                              uint32_t node_idx,
                                                              uint32_t output_value_id,
                                                              const std::string& output_name,
                                                              const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isSegmentedReduceOp(node.op)) {
        throw std::runtime_error("buildSegmentedReductionStage called on non-segmented-reduction node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
        throw std::runtime_error("Segmented-reduction node missing values or offsets input.");
    }

    auto resolve_stage_parent = [&](uint32_t parent_idx, const char* what) -> std::pair<uint32_t, DataType> {
        const ExprNode& parent = expr.nodes[parent_idx];
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            if (!parent.output_dtype.has_value()) {
                throw std::runtime_error(std::string("Segmented-reduction ") + what + " parent node is missing output dtype.");
            }
            return {out_it->second, parent.output_dtype.value()};
        }
        if (parent.op == ExprOp::INPUT) {
            if (!parent.input_tensor_dtype.has_value()) {
                throw std::runtime_error(std::string("Segmented-reduction ") + what + " input node is missing input dtype.");
            }
            return {parent.input_slot, parent.input_tensor_dtype.value()};
        }
        throw std::runtime_error(std::string("Missing value id for segmented-reduction ") + what + ".");
    };

    const auto [values_value_id, values_dtype] = resolve_stage_parent(node.lhs, "values");
    const auto [offsets_value_id, offsets_dtype] = resolve_stage_parent(node.rhs, "offsets");
    if (!SegmentedReducer::isOffsetDataTypeSupported(offsets_dtype)) {
        throw std::runtime_error("Expression segmented-reduction offsets dtype is not supported.");
    }

    PhysicalExpression stage_expr;
    stage_expr.inputs.push_back(NamedInput{"__arg0", 0});
    ExprNode values_node;
    values_node.op = ExprOp::INPUT;
    values_node.input_slot = 0;
    values_node.input_tensor_dtype = values_dtype;
    values_node.output_dtype = values_dtype;
    values_node.compute_dtype = values_dtype;
    values_node.backward_output_dtype = values_dtype;
    values_node.backward_compute_dtype = values_dtype;
    stage_expr.nodes.push_back(std::move(values_node));

    stage_expr.inputs.push_back(NamedInput{"__arg1", 1});
    ExprNode offsets_node;
    offsets_node.op = ExprOp::INPUT;
    offsets_node.input_slot = 1;
    offsets_node.input_tensor_dtype = offsets_dtype;
    offsets_node.output_dtype = offsets_dtype;
    offsets_node.compute_dtype = offsets_dtype;
    offsets_node.backward_output_dtype = offsets_dtype;
    offsets_node.backward_compute_dtype = offsets_dtype;
    stage_expr.nodes.push_back(std::move(offsets_node));

    ExprNode reduction = node;
    reduction.lhs = 0;
    reduction.rhs = 1;
    const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size());
    stage_expr.nodes.push_back(std::move(reduction));
    stage_expr.output_node = local_node_idx;

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::SegmentedReduction,
        .expr = std::move(stage_expr),
        .input_value_ids = {values_value_id, offsets_value_id},
        .outputs = {CompiledStageOutput{.name = output_name, .local_node_idx = local_node_idx, .value_id = output_value_id}},
    };
}

PhysicalExecutionStage buildSegmentedBroadcastStage(const PhysicalExpression& expr,
                                                            uint32_t node_idx,
                                                            uint32_t output_value_id,
                                                            const std::string& output_name,
                                                            const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isSegmentedBroadcastOp(node.op)) {
        throw std::runtime_error("buildSegmentedBroadcastStage called on non-segmented-broadcast node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
        throw std::runtime_error("Segmented-broadcast node missing per-segment values or offsets input.");
    }

    auto resolve_stage_parent = [&](uint32_t parent_idx, const char* what) -> std::pair<uint32_t, DataType> {
        const ExprNode& parent = expr.nodes[parent_idx];
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            if (!parent.output_dtype.has_value()) {
                throw std::runtime_error(std::string("Segmented-broadcast ") + what + " parent node is missing output dtype.");
            }
            return {out_it->second, parent.output_dtype.value()};
        }
        if (parent.op == ExprOp::INPUT) {
            if (!parent.input_tensor_dtype.has_value()) {
                throw std::runtime_error(std::string("Segmented-broadcast ") + what + " input node is missing input dtype.");
            }
            return {parent.input_slot, parent.input_tensor_dtype.value()};
        }
        throw std::runtime_error(std::string("Missing value id for segmented-broadcast ") + what + ".");
    };

    const auto [values_value_id, values_dtype] = resolve_stage_parent(node.lhs, "values");
    const auto [offsets_value_id, offsets_dtype] = resolve_stage_parent(node.rhs, "offsets");

    PhysicalExpression stage_expr;
    stage_expr.inputs.push_back(NamedInput{"__arg0", 0});
    ExprNode values_node;
    values_node.op = ExprOp::INPUT;
    values_node.input_slot = 0;
    values_node.input_tensor_dtype = values_dtype;
    values_node.output_dtype = values_dtype;
    values_node.compute_dtype = values_dtype;
    values_node.backward_output_dtype = values_dtype;
    values_node.backward_compute_dtype = values_dtype;
    stage_expr.nodes.push_back(std::move(values_node));

    stage_expr.inputs.push_back(NamedInput{"__arg1", 1});
    ExprNode offsets_node;
    offsets_node.op = ExprOp::INPUT;
    offsets_node.input_slot = 1;
    offsets_node.input_tensor_dtype = offsets_dtype;
    offsets_node.output_dtype = offsets_dtype;
    offsets_node.compute_dtype = offsets_dtype;
    offsets_node.backward_output_dtype = offsets_dtype;
    offsets_node.backward_compute_dtype = offsets_dtype;
    stage_expr.nodes.push_back(std::move(offsets_node));

    ExprNode broadcast = node;
    broadcast.lhs = 0;
    broadcast.rhs = 1;
    const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size());
    stage_expr.nodes.push_back(std::move(broadcast));
    stage_expr.output_node = local_node_idx;

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::SegmentedBroadcast,
        .expr = std::move(stage_expr),
        .input_value_ids = {values_value_id, offsets_value_id},
        .outputs = {CompiledStageOutput{.name = output_name, .local_node_idx = local_node_idx, .value_id = output_value_id}},
    };
}

PhysicalExecutionStage buildScanStage(const PhysicalExpression& expr,
                                            const std::vector<RequestedStageOutput>& requested_outputs,
                                            const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    if (requested_outputs.empty() || requested_outputs.size() > 2) {
        throw std::runtime_error("buildScanStage requires one scan output, or a paired value/index scan output.");
    }

    const ExprNode& first_node = expr.nodes.at(requested_outputs.front().old_root_idx);
    if (!isScanOp(first_node.op)) {
        throw std::runtime_error("buildScanStage called on non-scan node.");
    }
    if (requested_outputs.size() == 2) {
        const ExprNode& second_node = expr.nodes.at(requested_outputs[1].old_root_idx);
        if (!scanNodesCanShareValueIndexStage(first_node, second_node)) {
            throw std::runtime_error("buildScanStage paired outputs must be matching min/arg_min or max/arg_max scans.");
        }
    }

    const ExprNode& node = first_node;
    if (node.lhs == UINT32_MAX || node.lhs >= expr.nodes.size()) {
        throw std::runtime_error("Scan node missing lhs input.");
    }
    if (node.op == ExprOp::SEGMENTED_SCAN && (node.rhs == UINT32_MAX || node.rhs >= expr.nodes.size())) {
        throw std::runtime_error("segmented_scan node missing offsets input.");
    }

    auto resolve_stage_parent = [&](uint32_t parent_idx, const char* what) -> std::pair<uint32_t, DataType> {
        const ExprNode& parent = expr.nodes[parent_idx];
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            if (!parent.output_dtype.has_value()) {
                throw std::runtime_error(std::string("Scan ") + what + " parent node is missing resolved output dtype.");
            }
            return {out_it->second, parent.output_dtype.value()};
        }
        if (parent.op == ExprOp::INPUT) {
            if (!parent.input_tensor_dtype.has_value()) {
                throw std::runtime_error(std::string("Scan ") + what + " input node is missing resolved input dtype.");
            }
            return {parent.input_slot, parent.input_tensor_dtype.value()};
        }
        throw std::runtime_error(std::string("Missing value id for scan ") + what + ".");
    };

    const auto [input_value_id, actual_input_dtype] = resolve_stage_parent(node.lhs, "input");

    for (const RequestedStageOutput& requested : requested_outputs) {
        const ExprNode& requested_node = expr.nodes.at(requested.old_root_idx);
        if (!requested_node.output_dtype.has_value()) {
            throw std::runtime_error("Scan node is missing resolved output dtype.");
        }
        // The arg scan writes a paired scan's values, in the input's dtype (compileScan checks a lone scan's pair).
        const bool arg_scan = requested_node.scan_op == ScanOp::ArgMin || requested_node.scan_op == ScanOp::ArgMax;
        if (requested_outputs.size() == 2 && !arg_scan && actual_input_dtype != requested_node.output_dtype.value()) {
            throw std::runtime_error("A paired scan's values are written in its input's dtype.");
        }
    }

    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(node.op == ExprOp::SEGMENTED_SCAN ? 2 : 1);
    input_value_ids.push_back(input_value_id);

    std::optional<DataType> offsets_dtype = std::nullopt;
    if (node.op == ExprOp::SEGMENTED_SCAN) {
        const auto [offsets_value_id, actual_offsets_dtype] = resolve_stage_parent(node.rhs, "offsets");
        if (!SegmentedScan::isOffsetDataTypeSupported(actual_offsets_dtype)) {
            throw std::runtime_error("Expression segmented_scan offsets must be UINT32 or UINT64.");
        }
        input_value_ids.push_back(offsets_value_id);
        offsets_dtype = actual_offsets_dtype;
    }

    PhysicalExpression stage_expr;
    stage_expr.inputs.push_back(NamedInput{"__arg0", 0});

    ExprNode input_node;
    input_node.op = ExprOp::INPUT;
    input_node.input_slot = 0;
    input_node.input_tensor_dtype = actual_input_dtype;
    input_node.output_dtype = actual_input_dtype;
    input_node.compute_dtype = actual_input_dtype;
    input_node.backward_output_dtype = actual_input_dtype;
    input_node.backward_compute_dtype = actual_input_dtype;
    stage_expr.nodes.push_back(std::move(input_node));

    if (node.op == ExprOp::SEGMENTED_SCAN) {
        stage_expr.inputs.push_back(NamedInput{"__arg1", 1});
        ExprNode offsets_node;
        offsets_node.op = ExprOp::INPUT;
        offsets_node.input_slot = 1;
        offsets_node.input_tensor_dtype = offsets_dtype.value();
        offsets_node.output_dtype = offsets_dtype.value();
        offsets_node.compute_dtype = offsets_dtype.value();
        offsets_node.backward_output_dtype = offsets_dtype.value();
        offsets_node.backward_compute_dtype = offsets_dtype.value();
        stage_expr.nodes.push_back(std::move(offsets_node));
    }

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.reserve(requested_outputs.size());
    uint32_t arg_local_node_idx = UINT32_MAX;

    for (const RequestedStageOutput& requested : requested_outputs) {
        ExprNode scan = expr.nodes.at(requested.old_root_idx);
        scan.lhs = 0;
        scan.rhs = node.op == ExprOp::SEGMENTED_SCAN ? 1 : UINT32_MAX;
        const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(scan));
        if (isArgScanExpressionOp(stage_expr.nodes.back().scan_op)) {
            arg_local_node_idx = local_node_idx;
        }
        stage_outputs.push_back(CompiledStageOutput{
            .name = requested.name,
            .local_node_idx = local_node_idx,
            .value_id = requested.value_id,
        });
    }

    if (requested_outputs.size() == 2 && arg_local_node_idx == UINT32_MAX) {
        throw std::runtime_error("Paired scan stage is missing its arg scan output.");
    }
    stage_expr.output_node = requested_outputs.size() == 2 ? arg_local_node_idx : stage_outputs.front().local_node_idx;

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::Scan,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

PhysicalExecutionStage buildScanStage(const PhysicalExpression& expr,
                                            uint32_t node_idx,
                                            uint32_t output_value_id,
                                            const std::string& output_name,
                                            const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    return buildScanStage(expr,
                          std::vector<RequestedStageOutput>{RequestedStageOutput{
                              .name = output_name,
                              .old_root_idx = node_idx,
                              .value_id = output_value_id,
                          }},
                          node_output_value_id);
}

PhysicalExecutionStage buildSoftmaxStage(const PhysicalExpression& expr,
                                         uint32_t node_idx,
                                         uint32_t output_value_id,
                                         const std::string& output_name,
                                         const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isSoftmaxOp(node.op)) {
        throw std::runtime_error("buildSoftmaxStage called on non-softmax node.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    auto inputNameForSlot = [](uint32_t slot) { return std::string("__arg") + std::to_string(slot); };

    auto add_local_input = [&](uint32_t parent_idx, uint32_t local_slot, bool structural_input = false) {
        if (parent_idx == UINT32_MAX || parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("Softmax stage input node is missing or out of range.");
        }
        const ExprNode& parent = expr.nodes[parent_idx];
        uint32_t value_id = UINT32_MAX;
        std::optional<DataType> actual_input_dtype = std::nullopt;
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            value_id = out_it->second;
            actual_input_dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            value_id = parent.input_slot;
            actual_input_dtype = parent.input_tensor_dtype;
        } else {
            throw std::runtime_error("Missing value id for softmax stage input.");
        }
        if (!actual_input_dtype.has_value() || !parent.output_dtype.has_value()) {
            throw std::runtime_error("Softmax stage input parent is missing resolved dtype metadata.");
        }

        DataType local_dtype = actual_input_dtype.value();
        if (!structural_input) {
            local_dtype = toSupportedInputDType(node.op, local_dtype);
        }
        input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{inputNameForSlot(local_slot), local_slot, NamedInput::Kind::Tensor});
        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = local_dtype;
        input_node.output_dtype = local_dtype;
        input_node.compute_dtype = structural_input ? local_dtype : defaultComputeDType(local_dtype);
        input_node.backward_output_dtype = local_dtype;
        input_node.backward_compute_dtype = input_node.compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
    };

    ExprNode softmax = node;
    if (node.op == ExprOp::SOFTMAX) {
        if (node.lhs == UINT32_MAX || node.lhs >= expr.nodes.size()) {
            throw std::runtime_error("Softmax node missing lhs input.");
        }
        const std::optional<DirectRaggedRuntimeExtent> extent = directRaggedRuntimeExtent(expr, node.lhs);
        add_local_input(extent.has_value() ? extent->values_node : node.lhs, 0);
        softmax.lhs = 0;
        softmax.rhs = UINT32_MAX;
        softmax.aux = UINT32_MAX;
        if (extent.has_value()) {
            add_local_input(extent->offsets_node, 1, true);
            softmax.ragged_runtime_offsets_input_slot = 1;
            softmax.ragged_runtime_batch_size = extent->batch_size;
            softmax.ragged_runtime_max_active_values = extent->max_active_values;
            softmax.ragged_runtime_elements_per_value = extent->elements_per_value;
        }
    } else {
        if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX ||
            node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size() || node.aux >= expr.nodes.size()) {
            throw std::runtime_error("Ragged Softmax backward node is missing Y, dY, or offsets.");
        }
        const std::optional<uint32_t> aux_slot = directInputSlot(expr, node.aux);
        if (!aux_slot.has_value() || node.ragged_runtime_batch_size == 0 ||
            node.ragged_runtime_max_active_values == 0 || node.ragged_runtime_elements_per_value == 0) {
            throw std::runtime_error("Ragged Softmax backward requires canonical row-partition metadata.");
        }
        add_local_input(node.lhs, 0);
        add_local_input(node.rhs, 1);
        add_local_input(node.aux, 2, true);
        softmax.lhs = 0;
        softmax.rhs = 1;
        softmax.aux = 2;
        softmax.ragged_runtime_offsets_input_slot = 2;
    }

    stage_expr.nodes.push_back(std::move(softmax));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = stage_expr.output_node,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::Softmax,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

PhysicalExecutionStage buildRmsNormStage(const PhysicalExpression& expr,
                                         uint32_t node_idx,
                                         uint32_t output_value_id,
                                         const std::string& output_name,
                                         const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isRmsNormOp(node.op)) {
        throw std::runtime_error("buildRmsNormStage called on non-RMSNorm node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
        throw std::runtime_error("RMSNorm node missing input or scale.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(3);
    auto inputNameForSlot = [](uint32_t slot) { return std::string("__arg") + std::to_string(slot); };

    auto add_local_input = [&](uint32_t parent_idx, uint32_t local_slot, bool structural_input = false) {
        const ExprNode& parent = expr.nodes[parent_idx];
        uint32_t value_id = UINT32_MAX;
        std::optional<DataType> actual_input_dtype = std::nullopt;
        std::optional<DataType> output_dtype = std::nullopt;
        std::optional<DataType> compute_dtype = std::nullopt;
        std::optional<DataType> backward_output_dtype = std::nullopt;
        std::optional<DataType> backward_compute_dtype = std::nullopt;

        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            value_id = out_it->second;
            actual_input_dtype = parent.output_dtype;
            output_dtype = parent.output_dtype;
            compute_dtype = parent.compute_dtype;
            backward_output_dtype = parent.backward_output_dtype;
            backward_compute_dtype = parent.backward_compute_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            value_id = parent.input_slot;
            actual_input_dtype = parent.input_tensor_dtype;
            output_dtype = parent.output_dtype;
            compute_dtype = parent.compute_dtype;
            backward_output_dtype = parent.backward_output_dtype;
            backward_compute_dtype = parent.backward_compute_dtype;
        } else {
            throw std::runtime_error("Missing value id for RMSNorm input.");
        }

        if (!actual_input_dtype.has_value() || !output_dtype.has_value()) {
            throw std::runtime_error("RMSNorm input parent is missing resolved dtype metadata.");
        }

        input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{inputNameForSlot(local_slot), local_slot, NamedInput::Kind::Tensor});

        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = output_dtype.value();
        if (structural_input) {
            // Canonical row-partition offsets are structural integer metadata, not a
            // numeric RMSNorm operand. Preserve their exact dtype instead of asking
            // the floating-point compute-dtype policy to promote UINT32/UINT64.
            input_node.compute_dtype = actual_input_dtype.value();
            input_node.backward_output_dtype = actual_input_dtype.value();
            input_node.backward_compute_dtype = actual_input_dtype.value();
        } else {
            input_node.compute_dtype = compute_dtype.value_or(defaultComputeDType(actual_input_dtype.value(), output_dtype.value()));
            input_node.backward_output_dtype = backward_output_dtype.value_or(output_dtype.value());
            input_node.backward_compute_dtype = backward_compute_dtype.value_or(input_node.compute_dtype.value());
        }
        stage_expr.nodes.push_back(std::move(input_node));
    };

    const std::optional<DirectRaggedRuntimeExtent> ragged_extent = directRaggedRuntimeExtent(expr, node.lhs);
    add_local_input(ragged_extent.has_value() ? ragged_extent->values_node : node.lhs, 0);
    add_local_input(node.rhs, 1);
    if (ragged_extent.has_value()) {
        add_local_input(ragged_extent->offsets_node, 2, true);
    }

    ExprNode rms_norm = node;
    rms_norm.lhs = 0;
    rms_norm.rhs = 1;
    rms_norm.aux = UINT32_MAX;
    if (ragged_extent.has_value()) {
        rms_norm.ragged_runtime_offsets_input_slot = 2;
        rms_norm.ragged_runtime_batch_size = ragged_extent->batch_size;
        rms_norm.ragged_runtime_max_active_values = ragged_extent->max_active_values;
        rms_norm.ragged_runtime_elements_per_value = ragged_extent->elements_per_value;
    }
    stage_expr.nodes.push_back(std::move(rms_norm));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = stage_expr.output_node,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::RmsNorm,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

PhysicalExecutionStage buildLayerNormStage(
    const PhysicalExpression& expr,
    uint32_t node_idx,
    uint32_t output_value_id,
    const std::string& output_name,
    const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isLayerNormOp(node.op)) {
        throw std::runtime_error("buildLayerNormStage called on non-LayerNorm node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX ||
        node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size() || node.aux >= expr.nodes.size()) {
        throw std::runtime_error("LayerNorm node is missing input, scale, or bias.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(4);
    auto inputNameForSlot = [](uint32_t slot) { return std::string("__arg") + std::to_string(slot); };

    auto add_local_input = [&](uint32_t parent_idx, uint32_t local_slot, bool structural_input = false) {
        const ExprNode& parent = expr.nodes[parent_idx];
        uint32_t value_id = UINT32_MAX;
        std::optional<DataType> actual_input_dtype = std::nullopt;
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            value_id = out_it->second;
            actual_input_dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            value_id = parent.input_slot;
            actual_input_dtype = parent.input_tensor_dtype;
        } else {
            throw std::runtime_error("Missing value id for LayerNorm input.");
        }
        if (!actual_input_dtype.has_value() || !parent.output_dtype.has_value()) {
            throw std::runtime_error("LayerNorm input parent is missing resolved dtype metadata.");
        }
        input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{inputNameForSlot(local_slot), local_slot, NamedInput::Kind::Tensor});
        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = parent.output_dtype;
        if (structural_input) {
            input_node.compute_dtype = actual_input_dtype.value();
            input_node.backward_output_dtype = actual_input_dtype.value();
            input_node.backward_compute_dtype = actual_input_dtype.value();
        } else {
            input_node.compute_dtype = parent.compute_dtype.value_or(
                defaultComputeDType(actual_input_dtype.value(), parent.output_dtype.value()));
            input_node.backward_output_dtype = parent.backward_output_dtype.value_or(parent.output_dtype.value());
            input_node.backward_compute_dtype = parent.backward_compute_dtype.value_or(input_node.compute_dtype.value());
        }
        stage_expr.nodes.push_back(std::move(input_node));
    };

    const std::optional<DirectRaggedRuntimeExtent> ragged_extent = directRaggedRuntimeExtent(expr, node.lhs);
    add_local_input(ragged_extent.has_value() ? ragged_extent->values_node : node.lhs, 0);
    add_local_input(node.rhs, 1);
    add_local_input(node.aux, 2);
    if (ragged_extent.has_value()) {
        add_local_input(ragged_extent->offsets_node, 3, true);
    }

    ExprNode layer_norm = node;
    layer_norm.lhs = 0;
    layer_norm.rhs = 1;
    layer_norm.aux = 2;
    if (ragged_extent.has_value()) {
        layer_norm.ragged_runtime_offsets_input_slot = 3;
        layer_norm.ragged_runtime_batch_size = ragged_extent->batch_size;
        layer_norm.ragged_runtime_max_active_values = ragged_extent->max_active_values;
        layer_norm.ragged_runtime_elements_per_value = ragged_extent->elements_per_value;
    }
    stage_expr.nodes.push_back(std::move(layer_norm));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = stage_expr.output_node,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::LayerNorm,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

// A fold (direct_conv1d_fold) has no filter input: the tap planes (0), the bias when it is a tensor, then the offsets.
// One DIRECT_CONV1D node as a stage. Local inputs: x (0; the values behind a ragged extent marker), the filter (1),
// the bias when it is a tensor (2), then the ragged offsets (structural). A constant bias stays a local SCALAR_FP.
PhysicalExecutionStage buildDirectConv1dStage(const PhysicalExpression& expr,
                                              uint32_t node_idx,
                                              uint32_t output_value_id,
                                              const std::string& output_name,
                                              const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isDirectConv1dForwardOp(node.op)) {
        throw std::runtime_error("buildDirectConv1dStage called on a non-direct-Conv1D node.");
    }
    if (node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size() || node.aux >= expr.nodes.size()) {
        throw std::runtime_error("Direct Conv1D node is missing its input, filter, or bias.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    auto add_local_input = [&](uint32_t parent_idx, bool structural_input) {
        const ExprNode& parent = expr.nodes[parent_idx];
        const uint32_t local_slot = static_cast<uint32_t>(stage_expr.inputs.size());
        uint32_t value_id = UINT32_MAX;
        std::optional<DataType> actual_input_dtype = std::nullopt;
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            value_id = out_it->second;
            actual_input_dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            value_id = parent.input_slot;
            actual_input_dtype = parent.input_tensor_dtype.has_value() ? parent.input_tensor_dtype : parent.output_dtype;
        } else {
            throw std::runtime_error("Missing value id for a direct Conv1D input.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("Direct Conv1D input parent is missing resolved dtype metadata.");
        }
        input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{"__arg" + std::to_string(local_slot), local_slot, NamedInput::Kind::Tensor});
        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = structural_input ? actual_input_dtype : parent.output_dtype.value_or(actual_input_dtype.value());
        input_node.compute_dtype = input_node.output_dtype;
        input_node.backward_output_dtype = input_node.output_dtype;
        input_node.backward_compute_dtype = input_node.output_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
        return local_slot;
    };

    const std::optional<DirectRaggedRuntimeExtent> ragged_extent = directRaggedRuntimeExtent(expr, node.lhs);
    ExprNode conv = node;
    conv.lhs = add_local_input(ragged_extent.has_value() ? ragged_extent->values_node : node.lhs, false);
    const bool fold = node.direct_conv1d_fold;
    if (fold && expr.nodes[node.rhs].op != ExprOp::SCALAR_FP) {
        throw std::runtime_error("A direct Conv1D fold's filter operand must be a scalar constant.");
    }
    if (!fold) {
        conv.rhs = add_local_input(node.rhs, false);
    }
    const ExprNode& bias = expr.nodes[node.aux];
    const bool constant_bias = bias.op == ExprOp::SCALAR_FP;
    if (!constant_bias) {
        conv.aux = add_local_input(node.aux, false);
    }
    if (ragged_extent.has_value()) {
        conv.ragged_runtime_offsets_input_slot = add_local_input(ragged_extent->offsets_node, true);
    }
    if (constant_bias) {
        ExprNode scalar = bias;
        scalar.lhs = UINT32_MAX;
        scalar.rhs = UINT32_MAX;
        scalar.aux = UINT32_MAX;
        conv.aux = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(scalar));
    }
    if (fold) {
        ExprNode scalar = expr.nodes[node.rhs];
        scalar.lhs = UINT32_MAX;
        scalar.rhs = UINT32_MAX;
        scalar.aux = UINT32_MAX;
        conv.rhs = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(scalar));
    }
    stage_expr.nodes.push_back(std::move(conv));
    const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    stage_expr.output_node = local_node_idx;

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::DirectConv1d,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = {CompiledStageOutput{.name = output_name, .local_node_idx = local_node_idx, .value_id = output_value_id}},
    };
}

// A fold's routes have no filter input: y or the kept z, where the derivative is taken (0), dY (1), the bias when it is
// a tensor, then the offsets.
namespace {

// A stage's local inputs: each is a tensor the stage reads, by the value id of the node that produces it (or of the
// root input it is), with a local INPUT node of the producer's dtype in the stage's expression.
struct StageLocalInputs {
    const PhysicalExpression& expr;
    const std::unordered_map<uint32_t, uint32_t>& node_output_value_id;
    PhysicalExpression& stage_expr;
    std::vector<uint32_t>& input_value_ids;

    // The local node index of parent_idx as a new local input. what names it in a throw.
    uint32_t add(uint32_t parent_idx, const char* what) {
        const ExprNode& parent = expr.nodes.at(parent_idx);
        const uint32_t local_slot = static_cast<uint32_t>(stage_expr.inputs.size());
        uint32_t value_id = UINT32_MAX;
        std::optional<DataType> actual_input_dtype = std::nullopt;
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            value_id = out_it->second;
            actual_input_dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            value_id = parent.input_slot;
            actual_input_dtype = parent.input_tensor_dtype.has_value() ? parent.input_tensor_dtype : parent.output_dtype;
        } else {
            throw std::runtime_error(std::string("Missing value id for ") + what + ".");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error(std::string(what) + " parent is missing resolved dtype metadata.");
        }
        input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{"__arg" + std::to_string(local_slot), local_slot, NamedInput::Kind::Tensor});
        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = parent.output_dtype.value_or(actual_input_dtype.value());
        input_node.compute_dtype = input_node.output_dtype;
        input_node.backward_output_dtype = input_node.output_dtype;
        input_node.backward_compute_dtype = input_node.output_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
        return local_slot;
    }
};

}  // namespace

// One route of an FP8 block store (FP8_BLOCKS_ALONG_* / FP8_BLOCK_SCALES_ALONG_*) as a stage; the planner merges a
// quantized tensor's routes into one (mergeRouteStages). Local input: the matrix quantized (0). A packed-row GEMM's copy
// (the route carries its row partition: Fp8BlockLowering.h) reads the matrix's values through its marker where it has
// one, and the partition's offsets (1), whose local slot the route then carries.
PhysicalExecutionStage buildFp8BlockStoreStage(const PhysicalExpression& expr,
                                               uint32_t node_idx,
                                               uint32_t output_value_id,
                                               const std::string& output_name,
                                               const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isFp8BlockRouteOp(node.op)) {
        throw std::runtime_error("buildFp8BlockStoreStage called on a node that is not an FP8 block store route.");
    }
    if (node.lhs >= expr.nodes.size()) {
        throw std::runtime_error("An FP8 block store route is missing the matrix it quantizes.");
    }
    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    StageLocalInputs local_inputs{expr, node_output_value_id, stage_expr, input_value_ids};
    ExprNode route = node;
    if (node.ragged_runtime_max_active_values == 0) {
        route.lhs = local_inputs.add(node.lhs, "an FP8 block store's matrix");
    } else {
        const std::optional<DirectRaggedRuntimeExtent> extent = directRaggedRuntimeExtent(expr, node.lhs);
        route.lhs = local_inputs.add(extent.has_value() ? extent->values_node : node.lhs, "an FP8 block store's matrix");
        uint32_t offsets = extent.has_value() ? extent->offsets_node : UINT32_MAX;
        for (uint32_t i = 0; offsets == UINT32_MAX && i < expr.nodes.size(); ++i) {
            if (expr.nodes[i].op == ExprOp::INPUT && expr.nodes[i].input_slot == node.ragged_runtime_offsets_input_slot) offsets = i;
        }
        if (offsets == UINT32_MAX || node.ragged_runtime_batch_size == 0) {
            throw std::runtime_error("A packed-row FP8 block store is missing its row partition's offsets.");
        }
        route.ragged_runtime_offsets_input_slot = local_inputs.add(offsets, "a packed-row FP8 block store's row offsets");
    }
    stage_expr.nodes.push_back(std::move(route));
    const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    stage_expr.output_node = local_node_idx;
    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::Fp8BlockStore,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = {CompiledStageOutput{.name = output_name, .local_node_idx = local_node_idx, .value_id = output_value_id}},
    };
}

// One DIRECT_CONVND node as a stage. Local inputs: x (0), the filter (1), and the bias when it is a tensor (2). A
// constant bias stays a local SCALAR_FP.
PhysicalExecutionStage buildDirectConvNdStage(const PhysicalExpression& expr,
                                              uint32_t node_idx,
                                              uint32_t output_value_id,
                                              const std::string& output_name,
                                              const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isDirectConvNdForwardOp(node.op)) {
        throw std::runtime_error("buildDirectConvNdStage called on a non-direct-convNd node.");
    }
    if (node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size() || node.aux >= expr.nodes.size()) {
        throw std::runtime_error("Direct convNd node is missing its input, filter, or bias.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    StageLocalInputs local_inputs{expr, node_output_value_id, stage_expr, input_value_ids};
    ExprNode conv = node;
    conv.lhs = local_inputs.add(node.lhs, "a direct convNd input");
    conv.rhs = local_inputs.add(node.rhs, "a direct convNd filter");
    const ExprNode& bias = expr.nodes[node.aux];
    if (bias.op == ExprOp::SCALAR_FP) {
        ExprNode scalar = bias;
        scalar.lhs = UINT32_MAX;
        scalar.rhs = UINT32_MAX;
        scalar.aux = UINT32_MAX;
        conv.aux = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(scalar));
    } else {
        conv.aux = local_inputs.add(node.aux, "a direct convNd bias");
    }
    stage_expr.nodes.push_back(std::move(conv));
    const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    stage_expr.output_node = local_node_idx;

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::DirectConvNd,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = {CompiledStageOutput{.name = output_name, .local_node_idx = local_node_idx, .value_id = output_value_id}},
    };
}

// One DIRECT_CONVND_BACKWARD_* route as a stage (the planner's mergeRouteStages joins a convolution's routes). Local
// inputs: x (0), the filter (1), dY (2), the bias when it is a tensor (3), and last the forward's stored value where the
// route has one (its beta_node, the result or the kept sums: the epilogue's derivative is taken there). A constant bias
// stays a local SCALAR_FP.
// Every route has all of them, in this order, so the routes of one convolution merge.
PhysicalExecutionStage buildDirectConvNdBackwardStage(const PhysicalExpression& expr,
                                                      uint32_t node_idx,
                                                      uint32_t output_value_id,
                                                      const std::string& output_name,
                                                      const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isDirectConvNdBackwardOp(node.op)) {
        throw std::runtime_error("buildDirectConvNdBackwardStage called on a node that is not a direct convNd gradient.");
    }
    if (node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size() || node.aux >= expr.nodes.size() ||
        node.alpha_node >= expr.nodes.size()) {
        throw std::runtime_error("Direct convNd gradient is missing x, the filter, dY or the bias.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    StageLocalInputs local_inputs{expr, node_output_value_id, stage_expr, input_value_ids};
    ExprNode route = node;
    route.lhs = local_inputs.add(node.lhs, "a direct convNd gradient's x");
    route.rhs = local_inputs.add(node.rhs, "a direct convNd gradient's filter");
    route.aux = local_inputs.add(node.aux, "a direct convNd gradient's dY");
    // The local inputs first, every one: a local input's node index is its slot (StageLocalInputs::add), so a constant
    // bias' scalar comes after the last of them.
    const ExprNode& bias = expr.nodes[node.alpha_node];
    const bool bias_is_constant = bias.op == ExprOp::SCALAR_FP;
    if (!bias_is_constant) {
        route.alpha_node = local_inputs.add(node.alpha_node, "a direct convNd gradient's bias");
    }
    if (node.beta_node != UINT32_MAX) {
        if (node.beta_node >= expr.nodes.size()) throw std::runtime_error("Direct convNd gradient's forward result is not a node.");
        route.beta_node = local_inputs.add(node.beta_node, "a direct convNd gradient's forward result");
    }
    if (bias_is_constant) {
        ExprNode scalar = bias;
        scalar.lhs = UINT32_MAX;
        scalar.rhs = UINT32_MAX;
        scalar.aux = UINT32_MAX;
        route.alpha_node = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(scalar));
    }
    stage_expr.nodes.push_back(std::move(route));
    const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    stage_expr.output_node = local_node_idx;

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::DirectConvNdBackward,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = {CompiledStageOutput{.name = output_name, .local_node_idx = local_node_idx, .value_id = output_value_id}},
    };
}

// One DIRECT_CONV1D_BACKWARD_* route as a stage (the planner's mergeRouteStages joins a convolution's routes). Local
// inputs: x (0; the values behind a ragged extent marker), the filter (1), dY (2), the bias when it is a tensor (3),
// then the ragged offsets (structural). A constant bias stays a local SCALAR_FP.
PhysicalExecutionStage buildDirectConv1dBackwardStage(const PhysicalExpression& expr,
                                                      uint32_t node_idx,
                                                      uint32_t output_value_id,
                                                      const std::string& output_name,
                                                      const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isDirectConv1dBackwardOp(node.op)) {
        throw std::runtime_error("buildDirectConv1dBackwardStage called on a node that is not a direct Conv1D gradient.");
    }
    if (node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size() || node.aux >= expr.nodes.size() ||
        node.alpha_node >= expr.nodes.size()) {
        throw std::runtime_error("Direct Conv1D gradient is missing x, the filter, dY or the bias.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    auto add_local_input = [&](uint32_t parent_idx, bool structural_input) {
        const ExprNode& parent = expr.nodes[parent_idx];
        const uint32_t local_slot = static_cast<uint32_t>(stage_expr.inputs.size());
        uint32_t value_id = UINT32_MAX;
        std::optional<DataType> actual_input_dtype = std::nullopt;
        if (const auto out_it = node_output_value_id.find(parent_idx); out_it != node_output_value_id.end()) {
            value_id = out_it->second;
            actual_input_dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            value_id = parent.input_slot;
            actual_input_dtype = parent.input_tensor_dtype.has_value() ? parent.input_tensor_dtype : parent.output_dtype;
        } else {
            throw std::runtime_error("Missing value id for a direct Conv1D gradient input.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("Direct Conv1D gradient input parent is missing resolved dtype metadata.");
        }
        input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{"__arg" + std::to_string(local_slot), local_slot, NamedInput::Kind::Tensor});
        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = structural_input ? actual_input_dtype : parent.output_dtype.value_or(actual_input_dtype.value());
        input_node.compute_dtype = input_node.output_dtype;
        input_node.backward_output_dtype = input_node.output_dtype;
        input_node.backward_compute_dtype = input_node.output_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
        return local_slot;
    };

    const std::optional<DirectRaggedRuntimeExtent> ragged_extent = directRaggedRuntimeExtent(expr, node.lhs);
    ExprNode route = node;
    route.lhs = add_local_input(ragged_extent.has_value() ? ragged_extent->values_node : node.lhs, false);
    const bool fold = node.direct_conv1d_fold;
    if (fold && (expr.nodes[node.rhs].op != ExprOp::SCALAR_FP || !ragged_extent.has_value())) {
        throw std::runtime_error("A direct Conv1D fold's gradient takes a scalar for the filter and its output behind an extent marker.");
    }
    if (!fold) {
        route.rhs = add_local_input(node.rhs, false);
    }
    const std::optional<DirectRaggedRuntimeExtent> dy_extent = directRaggedRuntimeExtent(expr, node.aux);
    if (dy_extent.has_value() && (!ragged_extent.has_value() || dy_extent->offsets_input_slot != ragged_extent->offsets_input_slot)) {
        throw std::runtime_error("Direct Conv1D gradient dY carries a row partition other than x's.");
    }
    route.aux = add_local_input(dy_extent.has_value() ? dy_extent->values_node : node.aux, false);
    const ExprNode& bias = expr.nodes[node.alpha_node];
    const bool constant_bias = bias.op == ExprOp::SCALAR_FP;
    if (!constant_bias) {
        route.alpha_node = add_local_input(node.alpha_node, false);
    }
    if (ragged_extent.has_value()) {
        route.ragged_runtime_offsets_input_slot = add_local_input(ragged_extent->offsets_node, true);
    }
    if (constant_bias) {
        ExprNode scalar = bias;
        scalar.lhs = UINT32_MAX;
        scalar.rhs = UINT32_MAX;
        scalar.aux = UINT32_MAX;
        route.alpha_node = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(scalar));
    }
    if (fold) {
        ExprNode scalar = expr.nodes[node.rhs];
        scalar.lhs = UINT32_MAX;
        scalar.rhs = UINT32_MAX;
        scalar.aux = UINT32_MAX;
        route.rhs = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(scalar));
    }
    stage_expr.nodes.push_back(std::move(route));
    const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    stage_expr.output_node = local_node_idx;

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::DirectConv1dBackward,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = {CompiledStageOutput{.name = output_name, .local_node_idx = local_node_idx, .value_id = output_value_id}},
    };
}

static bool isEmbeddingRootFusionOp(ExprOp op) {
    switch (op) {
        case ExprOp::ADD:
        case ExprOp::SUB:
        case ExprOp::MUL:
        case ExprOp::DIV:
        case ExprOp::NEG:
            return true;
        default:
            return false;
    }
}

static bool collectEmbeddingRootFusionNodes(const PhysicalExpression& expr,
                                            uint32_t node_idx,
                                            uint32_t& embedding_node_idx,
                                            std::unordered_set<uint32_t>& region) {
    if (node_idx >= expr.nodes.size()) {
        return false;
    }

    const ExprNode& node = expr.nodes[node_idx];
    if (isEmbeddingLookupOp(node.op)) {
        if (embedding_node_idx != UINT32_MAX && embedding_node_idx != node_idx) {
            return false;
        }
        embedding_node_idx = node_idx;
        region.insert(node_idx);
        return true;
    }

    if (node.op == ExprOp::INPUT || node.op == ExprOp::SCALAR_FP) {
        return true;
    }

    if (!isEmbeddingRootFusionOp(node.op)) {
        return false;
    }

    bool ok = true;
    bool saw_embedding = false;
    auto visit_parent = [&](uint32_t parent_idx) {
        if (parent_idx == UINT32_MAX) {
            ok = false;
            return;
        }
        const uint32_t before = embedding_node_idx;
        if (!collectEmbeddingRootFusionNodes(expr, parent_idx, embedding_node_idx, region)) {
            ok = false;
            return;
        }
        if (embedding_node_idx != UINT32_MAX && (before == UINT32_MAX || before == embedding_node_idx)) {
            saw_embedding = true;
        }
    };

    visit_parent(node.lhs);
    if (node.op != ExprOp::NEG) {
        visit_parent(node.rhs);
    }
    if (!ok || embedding_node_idx == UINT32_MAX || !saw_embedding) {
        return false;
    }

    region.insert(node_idx);
    return true;
}

// What buildEmbeddingRootFusedStage, compileEmbeddingLookup and the lookup kernel take, beyond the region's ops: the
// indices and the table are graph inputs and the epilogue does not read them again; the lookup, the root and the table
// share one dtype; every other input is fp16, bf16 or fp32 (the epilogue reads each in its own dtype and computes in
// FP32). Shapes are the stamp's: the epilogue's inputs broadcast to the output, and the output may be larger than the
// lookup. A dtype not yet resolved is not held against the fusion; compileEmbeddingLookup sees them all.
static bool embeddingRootFusionOperandsFit(const PhysicalExpression& expr,
                                           uint32_t root_idx,
                                           uint32_t embedding_node_idx,
                                           const std::unordered_set<uint32_t>& region) {
    const ExprNode& embedding = expr.nodes[embedding_node_idx];
    if (embedding.lhs >= expr.nodes.size() || embedding.rhs >= expr.nodes.size() || expr.nodes[embedding.lhs].op != ExprOp::INPUT ||
        expr.nodes[embedding.rhs].op != ExprOp::INPUT) {
        return false;
    }
    const std::optional<DataType> table = expr.nodes[embedding.rhs].input_tensor_dtype;
    auto agrees = [&](const std::optional<DataType>& dtype) { return !dtype.has_value() || !table.has_value() || dtype == table; };
    if (!agrees(embedding.output_dtype) || !agrees(expr.nodes[root_idx].output_dtype) ||
        (embedding.output_dtype.has_value() && expr.nodes[root_idx].output_dtype.has_value() &&
         embedding.output_dtype != expr.nodes[root_idx].output_dtype)) {
        return false;
    }
    for (uint32_t node_idx : region) {
        if (node_idx == embedding_node_idx) {
            continue;
        }
        const ExprNode& node = expr.nodes[node_idx];
        for (uint32_t operand : {node.lhs, node.rhs}) {
            if (operand == UINT32_MAX || expr.nodes[operand].op != ExprOp::INPUT) {
                continue;
            }
            if (operand == embedding.lhs || operand == embedding.rhs) {
                return false;
            }
            const std::optional<DataType> dtype = expr.nodes[operand].input_tensor_dtype;
            if (dtype.has_value() && !isEmbeddingEpilogueInputDType(dtype.value())) {
                return false;
            }
        }
    }
    return true;
}

bool canBuildEmbeddingRootFusedStage(const PhysicalExpression& expr, uint32_t root_idx, uint32_t& embedding_node_idx) {
    embedding_node_idx = UINT32_MAX;
    std::unordered_set<uint32_t> region;
    if (!collectEmbeddingRootFusionNodes(expr, root_idx, embedding_node_idx, region)) {
        return false;
    }
    return embedding_node_idx != UINT32_MAX && embedding_node_idx != root_idx &&
           embeddingRootFusionOperandsFit(expr, root_idx, embedding_node_idx, region);
}

PhysicalExecutionStage buildEmbeddingRootFusedStage(const PhysicalExpression& expr,
                                                          uint32_t root_idx,
                                                          uint32_t output_value_id,
                                                          const std::string& output_name,
                                                          const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    uint32_t embedding_node_idx = UINT32_MAX;
    std::unordered_set<uint32_t> region;
    if (!collectEmbeddingRootFusionNodes(expr, root_idx, embedding_node_idx, region) || embedding_node_idx == UINT32_MAX ||
        embedding_node_idx == root_idx || !embeddingRootFusionOperandsFit(expr, root_idx, embedding_node_idx, region)) {
        throw std::runtime_error("buildEmbeddingRootFusedStage called for a non-fusible embedding-root expression.");
    }

    const ExprNode& embedding = expr.nodes[embedding_node_idx];
    if (embedding.lhs == UINT32_MAX || embedding.rhs == UINT32_MAX || embedding.lhs >= expr.nodes.size() || embedding.rhs >= expr.nodes.size()) {
        throw std::runtime_error("Embedding-root fused stage has malformed EmbeddingLookup inputs.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    std::unordered_map<uint32_t, uint32_t> local_node_by_old;
    std::unordered_map<uint32_t, uint32_t> local_input_slot_by_old;

    auto add_local_input = [&](uint32_t parent_idx, uint32_t forced_slot) -> uint32_t {
        auto existing = local_node_by_old.find(parent_idx);
        if (existing != local_node_by_old.end()) {
            return existing->second;
        }
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("Embedding-root fused stage input parent is out of range.");
        }
        const ExprNode& parent = expr.nodes[parent_idx];
        if (parent.op != ExprOp::INPUT) {
            throw std::runtime_error("Embedding-root fusion currently supports only direct tensor inputs as external operands.");
        }
        if (!parent.input_tensor_dtype.has_value() || !parent.output_dtype.has_value()) {
            throw std::runtime_error("Embedding-root fusion input is missing dtype metadata.");
        }
        const uint32_t local_slot = forced_slot == UINT32_MAX ? static_cast<uint32_t>(stage_expr.inputs.size()) : forced_slot;
        if (local_slot != stage_expr.inputs.size()) {
            throw std::runtime_error("Embedding-root fusion internal input slots must be appended in order.");
        }
        uint32_t value_id = parent.input_slot;
        auto value_it = node_output_value_id.find(parent_idx);
        if (value_it != node_output_value_id.end()) {
            value_id = value_it->second;
        }
        input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{std::string("__arg") + std::to_string(local_slot), local_slot, NamedInput::Kind::Tensor});

        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = parent.input_tensor_dtype.value();
        input_node.output_dtype = parent.output_dtype.value();
        input_node.compute_dtype = parent.compute_dtype.value_or(parent.output_dtype.value());
        input_node.backward_output_dtype = parent.backward_output_dtype.value_or(parent.output_dtype.value());
        input_node.backward_compute_dtype = parent.backward_compute_dtype.value_or(input_node.compute_dtype.value());
        const uint32_t local_idx = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(input_node));
        local_node_by_old[parent_idx] = local_idx;
        local_input_slot_by_old[parent_idx] = local_slot;
        return local_idx;
    };

    add_local_input(embedding.lhs, 0);
    add_local_input(embedding.rhs, 1);

    std::function<uint32_t(uint32_t)> copy_node = [&](uint32_t old_idx) -> uint32_t {
        auto existing = local_node_by_old.find(old_idx);
        if (existing != local_node_by_old.end()) {
            return existing->second;
        }
        if (old_idx >= expr.nodes.size()) {
            throw std::runtime_error("Embedding-root fusion node index out of range.");
        }
        const ExprNode& old = expr.nodes[old_idx];
        if (old.op == ExprOp::INPUT) {
            return add_local_input(old_idx, UINT32_MAX);
        }
        if (old.op == ExprOp::SCALAR_FP) {
            ExprNode scalar = old;
            const uint32_t local_idx = static_cast<uint32_t>(stage_expr.nodes.size());
            stage_expr.nodes.push_back(std::move(scalar));
            local_node_by_old[old_idx] = local_idx;
            return local_idx;
        }
        if (old_idx == embedding_node_idx) {
            ExprNode lookup = old;
            lookup.lhs = local_node_by_old.at(embedding.lhs);
            lookup.rhs = local_node_by_old.at(embedding.rhs);
            lookup.aux = UINT32_MAX;
            const uint32_t local_idx = static_cast<uint32_t>(stage_expr.nodes.size());
            stage_expr.nodes.push_back(std::move(lookup));
            local_node_by_old[old_idx] = local_idx;
            return local_idx;
        }
        if (!isEmbeddingRootFusionOp(old.op)) {
            throw std::runtime_error("Embedding-root fusion encountered an unsupported epilogue op.");
        }
        ExprNode copy = old;
        copy.lhs = copy_node(old.lhs);
        if (old.op != ExprOp::NEG) {
            copy.rhs = copy_node(old.rhs);
        } else {
            copy.rhs = UINT32_MAX;
        }
        copy.aux = UINT32_MAX;
        const uint32_t local_idx = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(copy));
        local_node_by_old[old_idx] = local_idx;
        return local_idx;
    };

    const uint32_t local_root = copy_node(root_idx);
    stage_expr.output_node = local_root;

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{.name = output_name, .local_node_idx = local_root, .value_id = output_value_id});

    return PhysicalExecutionStage{.kind = PhysicalExecutionStage::Kind::EmbeddingLookup,
                                  .expr = std::move(stage_expr),
                                  .input_value_ids = std::move(input_value_ids),
                                  .outputs = std::move(stage_outputs)};
}

PhysicalExecutionStage buildEmbeddingLookupStage(const PhysicalExpression& expr,
                                                 uint32_t node_idx,
                                                 uint32_t output_value_id,
                                                 const std::string& output_name,
                                                 const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isEmbeddingLookupOp(node.op)) {
        throw std::runtime_error("buildEmbeddingLookupStage called on non-EmbeddingLookup node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
        throw std::runtime_error("EmbeddingLookup node missing indices or weights input.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(2);

    auto add_local_input = [&](uint32_t parent_idx, uint32_t local_slot) {
        const ExprNode& parent = expr.nodes[parent_idx];
        uint32_t value_id = UINT32_MAX;
        std::optional<DataType> actual_input_dtype = std::nullopt;
        std::optional<DataType> output_dtype = std::nullopt;
        std::optional<DataType> compute_dtype = std::nullopt;
        std::optional<DataType> backward_output_dtype = std::nullopt;
        std::optional<DataType> backward_compute_dtype = std::nullopt;

        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            value_id = out_it->second;
            actual_input_dtype = parent.output_dtype;
            output_dtype = parent.output_dtype;
            compute_dtype = parent.compute_dtype;
            backward_output_dtype = parent.backward_output_dtype;
            backward_compute_dtype = parent.backward_compute_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            value_id = parent.input_slot;
            actual_input_dtype = parent.input_tensor_dtype;
            output_dtype = parent.output_dtype;
            compute_dtype = parent.compute_dtype;
            backward_output_dtype = parent.backward_output_dtype;
            backward_compute_dtype = parent.backward_compute_dtype;
        } else {
            throw std::runtime_error("Missing value id for EmbeddingLookup input.");
        }
        if (!actual_input_dtype.has_value() || !output_dtype.has_value()) {
            throw std::runtime_error("EmbeddingLookup parent is missing resolved dtype metadata.");
        }

        input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{std::string("__arg") + std::to_string(local_slot), local_slot, NamedInput::Kind::Tensor});

        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = output_dtype.value();
        input_node.compute_dtype = compute_dtype.value_or(output_dtype.value());
        input_node.backward_output_dtype = backward_output_dtype.value_or(output_dtype.value());
        input_node.backward_compute_dtype = backward_compute_dtype.value_or(input_node.compute_dtype.value());
        stage_expr.nodes.push_back(std::move(input_node));
    };

    add_local_input(node.lhs, 0);
    add_local_input(node.rhs, 1);

    ExprNode lookup = node;
    lookup.lhs = 0;
    lookup.rhs = 1;
    lookup.aux = UINT32_MAX;
    stage_expr.nodes.push_back(std::move(lookup));
    stage_expr.output_node = 2;

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{.name = output_name, .local_node_idx = 2, .value_id = output_value_id});

    return PhysicalExecutionStage{.kind = PhysicalExecutionStage::Kind::EmbeddingLookup,
                                  .expr = std::move(stage_expr),
                                  .input_value_ids = std::move(input_value_ids),
                                  .outputs = std::move(stage_outputs)};
}

PhysicalExecutionStage buildEinsumStage(const PhysicalExpression& expr,
                                        uint32_t node_idx,
                                        uint32_t output_value_id,
                                        const std::string& output_name,
                                        const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isAnyEinsumOp(node.op)) {
        throw std::runtime_error("buildEinsumStage called on a node that is not an einsum.");
    }
    if (node.operand_list_nodes.empty()) {
        throw std::runtime_error("Einsum node has no operands.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(node.operand_list_nodes.size());
    std::vector<uint32_t> local_operands;
    local_operands.reserve(node.operand_list_nodes.size());
    for (const uint32_t parent_idx : node.operand_list_nodes) {
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("Einsum operand node index out of range.");
        }
        const ExprNode& parent = expr.nodes[parent_idx];
        uint32_t value_id = UINT32_MAX;
        std::optional<DataType> actual_input_dtype = std::nullopt;
        if (auto out_it = node_output_value_id.find(parent_idx); out_it != node_output_value_id.end()) {
            value_id = out_it->second;
            actual_input_dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            value_id = parent.input_slot;
            actual_input_dtype = parent.input_tensor_dtype;
        } else if (parent.op == ExprOp::SCALAR_FP || parent.op == ExprOp::RUNTIME_SCALAR) {
            throw std::runtime_error("An einsum operand must be a tensor, not a scalar constant or runtime scalar.");
        } else {
            throw std::runtime_error("Missing value id for an einsum operand.");
        }
        if (!actual_input_dtype.has_value() || !parent.output_dtype.has_value()) {
            throw std::runtime_error("An einsum operand is missing resolved dtype metadata.");
        }

        // One stage input per operand occurrence: an operand passed twice is bound twice, as Einsum takes it.
        const uint32_t local_slot = static_cast<uint32_t>(input_value_ids.size());
        input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{std::string("__arg") + std::to_string(local_slot), local_slot, NamedInput::Kind::Tensor});
        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = parent.output_dtype.value();
        input_node.compute_dtype = parent.compute_dtype.value_or(parent.output_dtype.value());
        input_node.backward_output_dtype = parent.backward_output_dtype.value_or(parent.output_dtype.value());
        input_node.backward_compute_dtype = parent.backward_compute_dtype.value_or(input_node.compute_dtype.value());
        local_operands.push_back(static_cast<uint32_t>(stage_expr.nodes.size()));
        stage_expr.nodes.push_back(std::move(input_node));
    }

    ExprNode einsum = node;
    einsum.operand_list_nodes = std::move(local_operands);
    const uint32_t einsum_local_idx = static_cast<uint32_t>(stage_expr.nodes.size());
    stage_expr.nodes.push_back(std::move(einsum));
    stage_expr.output_node = einsum_local_idx;

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{.name = output_name, .local_node_idx = einsum_local_idx, .value_id = output_value_id});

    return PhysicalExecutionStage{.kind = isEinsumBackwardOp(node.op) ? PhysicalExecutionStage::Kind::EinsumBackward
                                                                      : PhysicalExecutionStage::Kind::Einsum,
                                  .expr = std::move(stage_expr),
                                  .input_value_ids = std::move(input_value_ids),
                                  .outputs = std::move(stage_outputs)};
}

PhysicalExecutionStage buildTakeAlongAxisBackwardStage(const PhysicalExpression& expr,
                                                       uint32_t node_idx,
                                                       uint32_t output_value_id,
                                                       const std::string& output_name,
                                                       const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isTakeAlongAxisBackwardOp(node.op)) {
        throw std::runtime_error("buildTakeAlongAxisBackwardStage called on non-take_along_axis_backward node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
        throw std::runtime_error("take_along_axis_backward node missing its gradient or indices input.");
    }

    auto resolve_stage_parent = [&](uint32_t parent_idx, const char* what) -> std::pair<uint32_t, DataType> {
        const ExprNode& parent = expr.nodes[parent_idx];
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            if (!parent.output_dtype.has_value()) {
                throw std::runtime_error(std::string("take_along_axis_backward ") + what + " parent node is missing output dtype.");
            }
            return {out_it->second, parent.output_dtype.value()};
        }
        if (parent.op == ExprOp::INPUT) {
            if (!parent.input_tensor_dtype.has_value()) {
                throw std::runtime_error(std::string("take_along_axis_backward ") + what + " input node is missing input dtype.");
            }
            return {parent.input_slot, parent.input_tensor_dtype.value()};
        }
        throw std::runtime_error(std::string("Missing value id for take_along_axis_backward ") + what + ".");
    };

    const auto [grad_value_id, grad_dtype] = resolve_stage_parent(node.lhs, "gradient");
    const auto [indices_value_id, indices_dtype] = resolve_stage_parent(node.rhs, "indices");

    auto local_input = [](uint32_t slot, DataType dtype) {
        ExprNode input;
        input.op = ExprOp::INPUT;
        input.input_slot = slot;
        input.input_tensor_dtype = dtype;
        input.output_dtype = dtype;
        input.compute_dtype = dtype;
        input.backward_output_dtype = dtype;
        input.backward_compute_dtype = dtype;
        return input;
    };
    PhysicalExpression stage_expr;
    stage_expr.inputs.push_back(NamedInput{"__arg0", 0});
    stage_expr.nodes.push_back(local_input(0, grad_dtype));
    stage_expr.inputs.push_back(NamedInput{"__arg1", 1});
    stage_expr.nodes.push_back(local_input(1, indices_dtype));

    ExprNode backward = node;
    backward.lhs = 0;
    backward.rhs = 1;
    const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size());
    stage_expr.nodes.push_back(std::move(backward));
    stage_expr.output_node = local_node_idx;

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::TakeAlongAxisBackward,
        .expr = std::move(stage_expr),
        .input_value_ids = {grad_value_id, indices_value_id},
        .outputs = {CompiledStageOutput{.name = output_name, .local_node_idx = local_node_idx, .value_id = output_value_id}},
    };
}

// A node that is a stage of its own on the values of its operands: the stage's expression is a local INPUT for each of
// them, in the order the node holds them, and the node on those. `what` names the op in messages.
static PhysicalExecutionStage buildOneNodeStage(PhysicalExecutionStage::Kind kind,
                                                const std::string& what,
                                                const PhysicalExpression& expr,
                                                uint32_t node_idx,
                                                uint32_t output_value_id,
                                                const std::string& output_name,
                                                const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    auto resolve_stage_parent = [&](uint32_t parent_idx) -> std::pair<uint32_t, DataType> {
        const ExprNode& parent = expr.nodes.at(parent_idx);
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            if (!parent.output_dtype.has_value()) {
                throw std::runtime_error(what + "'s operand is missing its output dtype.");
            }
            return {out_it->second, parent.output_dtype.value()};
        }
        if (parent.op == ExprOp::INPUT) {
            if (!parent.input_tensor_dtype.has_value()) {
                throw std::runtime_error(what + "'s input is missing its dtype.");
            }
            return {parent.input_slot, parent.input_tensor_dtype.value()};
        }
        throw std::runtime_error("Missing value id for an operand of " + what + ".");
    };

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    ExprNode stage_node = expr.nodes.at(node_idx);
    forEachNodeReference(stage_node, [&](uint32_t& operand) {
        if (operand == UINT32_MAX) return;
        const auto [value_id, dtype] = resolve_stage_parent(operand);
        const uint32_t slot = static_cast<uint32_t>(input_value_ids.size());
        ExprNode input;
        input.op = ExprOp::INPUT;
        input.input_slot = slot;
        input.input_tensor_dtype = dtype;
        input.output_dtype = dtype;
        input.compute_dtype = dtype;
        input.backward_output_dtype = dtype;
        input.backward_compute_dtype = dtype;
        stage_expr.inputs.push_back(NamedInput{"__arg" + std::to_string(slot), slot});
        stage_expr.nodes.push_back(std::move(input));
        input_value_ids.push_back(value_id);
        operand = slot;
    });
    const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size());
    stage_expr.nodes.push_back(std::move(stage_node));
    stage_expr.output_node = local_node_idx;

    return PhysicalExecutionStage{
        .kind = kind,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = {CompiledStageOutput{.name = output_name, .local_node_idx = local_node_idx, .value_id = output_value_id}},
    };
}

PhysicalExecutionStage buildPoolingStage(const PhysicalExpression& expr,
                                         uint32_t node_idx,
                                         uint32_t output_value_id,
                                         const std::string& output_name,
                                         const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isAnyPoolOp(node.op)) {
        throw std::runtime_error("buildPoolingStage called on a node that is not a pooling.");
    }
    const bool locates = isPoolBackwardOp(node.op) && !node.pool_average;
    if (node.lhs == UINT32_MAX || (node.alpha_node != UINT32_MAX) != locates) {
        throw std::runtime_error("Pooling node missing its input, or what locates a maximum's gradient.");
    }
    return buildOneNodeStage(
        PhysicalExecutionStage::Kind::Pooling, "A pooling", expr, node_idx, output_value_id, output_name, node_output_value_id);
}

PhysicalExecutionStage buildUpsamplingStage(const PhysicalExpression& expr,
                                            uint32_t node_idx,
                                            uint32_t output_value_id,
                                            const std::string& output_name,
                                            const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isAnyUpsampleOp(node.op)) {
        throw std::runtime_error("buildUpsamplingStage called on a node that is not an upsampling.");
    }
    if (node.lhs == UINT32_MAX) {
        throw std::runtime_error("Upsampling node missing its input.");
    }
    return buildOneNodeStage(
        PhysicalExecutionStage::Kind::Upsampling, "An upsampling", expr, node_idx, output_value_id, output_name, node_output_value_id);
}

PhysicalExecutionStage buildInputTransposedMaterializationStage(const PhysicalExpression& expr,
                                                                uint32_t parent_idx,
                                                                uint32_t output_value_id,
                                                                const std::string& output_name,
                                                                const std::unordered_map<uint32_t, uint32_t>& node_output_value_id,
                                                                bool transposed_vector_as_row) {
    if (parent_idx >= expr.nodes.size()) {
        throw std::runtime_error("buildInputTransposedMaterializationStage parent index out of range.");
    }

    const ExprNode& parent = expr.nodes[parent_idx];

    uint32_t input_value_id = UINT32_MAX;
    std::optional<DataType> actual_input_dtype = std::nullopt;
    std::optional<DataType> output_dtype = std::nullopt;
    std::optional<DataType> compute_dtype = std::nullopt;
    std::optional<DataType> backward_output_dtype = std::nullopt;
    std::optional<DataType> backward_compute_dtype = std::nullopt;

    auto out_it = node_output_value_id.find(parent_idx);
    if (out_it != node_output_value_id.end()) {
        input_value_id = out_it->second;
        actual_input_dtype = parent.output_dtype;
        output_dtype = parent.output_dtype;
        compute_dtype = parent.compute_dtype;
        backward_output_dtype = parent.backward_output_dtype;
        backward_compute_dtype = parent.backward_compute_dtype;
    } else if (parent.op == ExprOp::INPUT) {
        input_value_id = parent.input_slot;
        actual_input_dtype = parent.input_tensor_dtype;
        output_dtype = parent.output_dtype;
        compute_dtype = parent.compute_dtype;
        backward_output_dtype = parent.backward_output_dtype;
        backward_compute_dtype = parent.backward_compute_dtype;
    } else {
        throw std::runtime_error("Missing materialized value id for transposed input materialization parent.");
    }

    if (!actual_input_dtype.has_value() || !output_dtype.has_value()) {
        throw std::runtime_error("Transposed input materialization parent is missing resolved dtype metadata.");
    }

    PhysicalExpression stage_expr;
    stage_expr.inputs.push_back(NamedInput{"__arg0", 0, NamedInput::Kind::Tensor});

    ExprNode input_node;
    input_node.op = ExprOp::INPUT;
    input_node.input_slot = 0;
    input_node.input_tensor_dtype = actual_input_dtype.value();
    input_node.output_dtype = output_dtype;
    input_node.compute_dtype = compute_dtype;
    input_node.backward_output_dtype = backward_output_dtype;
    input_node.backward_compute_dtype = backward_compute_dtype;
    stage_expr.nodes.push_back(std::move(input_node));
    stage_expr.output_node = 0;

    std::vector<uint32_t> input_value_ids{input_value_id};
    std::vector<CompiledStageOutput> stage_outputs{CompiledStageOutput{
        .name = output_name,
        .local_node_idx = 0,
        .value_id = output_value_id,
        .materialized_layout = MaterializedTensorLayout::Transposed,
        .transposed_vector_as_row = transposed_vector_as_row,
    }};

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::FusedKernel,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

PhysicalExecutionStage buildMatmulStage(const PhysicalExpression& expr,
                                        uint32_t node_idx,
                                        uint32_t output_value_id,
                                        const std::string& output_name,
                                        const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isMatmulOp(node.op)) {
        throw std::runtime_error("buildMatmulStage called on non-matmul node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || (node.op == ExprOp::GEMM && node.aux == UINT32_MAX)) {
        throw std::runtime_error("Matmul/gemm node missing required input(s).");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(node.op == ExprOp::MATMUL ? 4u : 5u);

    auto inputNameForSlot = [](uint32_t slot) { return std::string("__arg") + std::to_string(slot); };

    auto bind_parent_to_local_tensor_input = [&](uint32_t parent_idx, uint32_t local_slot) {
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("Matmul/gemm input node index out of range.");
        }

        const ExprNode& parent = expr.nodes[parent_idx];
        std::optional<DataType> actual_input_dtype = std::nullopt;

        std::string input_name;
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            input_value_ids.push_back(out_it->second);
            actual_input_dtype = parent.output_dtype;
            input_name = inputNameForSlot(local_slot) + ":value" + std::to_string(out_it->second) + ":" +
                         opName(parent.op) + ":node" + std::to_string(parent_idx);
        } else if (parent.op == ExprOp::INPUT) {
            input_value_ids.push_back(parent.input_slot);
            actual_input_dtype = parent.input_tensor_dtype;
            if (parent.input_slot >= expr.inputs.size()) {
                throw std::runtime_error("Matmul/gemm root input slot is out of range.");
            }
            input_name = inputNameForSlot(local_slot) + ":root:" + expr.inputs[parent.input_slot].name;
        } else {
            throw std::runtime_error("Missing value id for matmul/gemm input.");
        }

        if (!parent.output_dtype.has_value()) {
            throw std::runtime_error("Matmul/gemm parent node missing resolved output_dtype.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("Matmul/gemm parent node missing resolved actual input dtype.");
        }

        stage_expr.inputs.push_back(NamedInput{input_name.empty() ? inputNameForSlot(local_slot) : input_name,
                                                local_slot,
                                                NamedInput::Kind::Tensor});

        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = parent.output_dtype;
        input_node.compute_dtype = parent.compute_dtype;
        input_node.backward_output_dtype = parent.backward_output_dtype;
        input_node.backward_compute_dtype = parent.backward_compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
    };

    auto bind_parent_to_local_scalar = [&](uint32_t parent_idx, uint32_t local_slot) {
        if (parent_idx == UINT32_MAX) {
            return;
        }
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("Matmul/gemm scalar node index out of range.");
        }

        const ExprNode& parent = expr.nodes[parent_idx];
        if (parent.op == ExprOp::SCALAR_FP) {
            ExprNode scalar_node = parent;
            scalar_node.input_slot = UINT32_MAX;
            stage_expr.nodes.push_back(std::move(scalar_node));
            return;
        }
        if (parent.op == ExprOp::RUNTIME_SCALAR || parent.op == ExprOp::TENSOR_RUNTIME_SCALAR) {
            if (parent.input_slot >= expr.inputs.size()) {
                throw std::runtime_error("Matmul/gemm dynamic scale parent input slot is out of range.");
            }
            input_value_ids.push_back(parent.input_slot);

            const NamedInput::Kind input_kind =
                (parent.op == ExprOp::RUNTIME_SCALAR) ? NamedInput::Kind::RuntimeScalarFp32 : NamedInput::Kind::TensorRuntimeScalar;

            stage_expr.inputs.push_back(NamedInput{expr.inputs[parent.input_slot].name, local_slot, input_kind});

            ExprNode input_node;
            input_node.op = parent.op;
            input_node.input_slot = local_slot;
            input_node.input_tensor_dtype = DataType::FP32;
            input_node.output_dtype = parent.output_dtype.has_value() ? parent.output_dtype.value() : DataType::FP32;
            input_node.compute_dtype = parent.compute_dtype;
            input_node.backward_output_dtype = parent.backward_output_dtype;
            input_node.backward_compute_dtype = parent.backward_compute_dtype;
            stage_expr.nodes.push_back(std::move(input_node));
            return;
        }

        // Arbitrary scalar subexpressions are materialized ahead of the GEMM stage as 1-element tensor values,
        // and direct tensor inputs may also be used as GEMM scales when they resolve to a single element.
        bind_parent_to_local_tensor_input(parent_idx, local_slot);
    };

    bool absorbed_lhs_transpose = false;
    bool absorbed_rhs_transpose = false;
    const uint32_t effective_lhs_parent = peelExplicitTransposeChain(expr, node.lhs, absorbed_lhs_transpose);
    const uint32_t effective_rhs_parent = peelExplicitTransposeChain(expr, node.rhs, absorbed_rhs_transpose);

    const std::optional<DirectRaggedRuntimeExtent> lhs_ragged_extent =
        directRaggedRuntimeExtent(expr, effective_lhs_parent);
    const std::optional<DirectRaggedRuntimeExtent> rhs_ragged_extent =
        directRaggedRuntimeExtent(expr, effective_rhs_parent);
    if (lhs_ragged_extent.has_value() && rhs_ragged_extent.has_value() &&
        (lhs_ragged_extent->offsets_input_slot != rhs_ragged_extent->offsets_input_slot ||
         lhs_ragged_extent->batch_size != rhs_ragged_extent->batch_size ||
         lhs_ragged_extent->max_active_values != rhs_ragged_extent->max_active_values)) {
        throw std::runtime_error("Packed MATMUL operands carry incompatible row partitions.");
    }

    bind_parent_to_local_tensor_input(
        lhs_ragged_extent.has_value() ? lhs_ragged_extent->values_node : effective_lhs_parent,
        static_cast<uint32_t>(stage_expr.inputs.size()));
    const uint32_t lhs_local = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    bind_parent_to_local_tensor_input(
        rhs_ragged_extent.has_value() ? rhs_ragged_extent->values_node : effective_rhs_parent,
        static_cast<uint32_t>(stage_expr.inputs.size()));
    const uint32_t rhs_local = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    uint32_t aux_local = UINT32_MAX;
    if (node.op == ExprOp::GEMM) {
        bind_parent_to_local_tensor_input(node.aux, static_cast<uint32_t>(stage_expr.inputs.size()));
        aux_local = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    }

    uint32_t alpha_local = UINT32_MAX;
    if (node.alpha_node != UINT32_MAX) {
        bind_parent_to_local_scalar(node.alpha_node, static_cast<uint32_t>(stage_expr.inputs.size()));
        alpha_local = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    }
    uint32_t beta_local = UINT32_MAX;
    if (node.beta_node != UINT32_MAX) {
        bind_parent_to_local_scalar(node.beta_node, static_cast<uint32_t>(stage_expr.inputs.size()));
        beta_local = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    }

    const std::optional<DirectRaggedRuntimeExtent> ragged_extent =
        lhs_ragged_extent.has_value() ? lhs_ragged_extent : rhs_ragged_extent;
    uint32_t ragged_offsets_local_slot = UINT32_MAX;
    if (ragged_extent.has_value()) {
        ragged_offsets_local_slot = static_cast<uint32_t>(stage_expr.inputs.size());
        bind_parent_to_local_tensor_input(ragged_extent->offsets_node, ragged_offsets_local_slot);
    }
    // A block-scaled FP8 MATMUL's operand scales, last (Fp8BlockLowering.h). An operand with none is a tensor stored as
    // FP8, taken for what it is: the matmul stage gives it unit scales. A copy is read as stored (its blocks run the way
    // its matmul's K does); a tensor stored as FP8 may be read through a transpose, its scales being all one.
    uint32_t lhs_block_scales_local = UINT32_MAX;
    uint32_t rhs_block_scales_local = UINT32_MAX;
    if (node.matmul_block_scales_lhs_node != UINT32_MAX || node.matmul_block_scales_rhs_node != UINT32_MAX) {
        if ((node.matmul_block_scales_lhs_node != UINT32_MAX && absorbed_lhs_transpose) ||
            (node.matmul_block_scales_rhs_node != UINT32_MAX && absorbed_rhs_transpose)) {
            throw std::runtime_error("A block-scaled FP8 MATMUL reads its operands' copies as stored.");
        }
        if (node.matmul_block_scales_lhs_node != UINT32_MAX) {
            bind_parent_to_local_tensor_input(node.matmul_block_scales_lhs_node, static_cast<uint32_t>(stage_expr.inputs.size()));
            lhs_block_scales_local = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
        }
        if (node.matmul_block_scales_rhs_node != UINT32_MAX) {
            bind_parent_to_local_tensor_input(node.matmul_block_scales_rhs_node, static_cast<uint32_t>(stage_expr.inputs.size()));
            rhs_block_scales_local = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
        }
    }

    ExprNode route = node;
    route.lhs = lhs_local;
    route.rhs = rhs_local;
    route.aux = aux_local;
    route.alpha_node = alpha_local;
    route.beta_node = beta_local;
    route.matmul_block_scales_lhs_node = lhs_block_scales_local;
    route.matmul_block_scales_rhs_node = rhs_block_scales_local;
    if (ragged_extent.has_value()) {
        route.ragged_runtime_offsets_input_slot = ragged_offsets_local_slot;
        route.ragged_runtime_batch_size = ragged_extent->batch_size;
        route.ragged_runtime_max_active_values = ragged_extent->max_active_values;
        route.ragged_runtime_elements_per_value = ragged_extent->elements_per_value;
    }
    route.transpose_lhs = node.transpose_lhs ^ absorbed_lhs_transpose;
    route.transpose_rhs = node.transpose_rhs ^ absorbed_rhs_transpose;
    stage_expr.nodes.push_back(std::move(route));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = stage_expr.output_node,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::Matmul,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

static void forceAttentionSeqLenLocalInputDType(PhysicalExpression& stage_expr, uint32_t local_idx, const char* label) {
    if (local_idx >= stage_expr.nodes.size()) {
        throw std::runtime_error(std::string("Attention sequence-length local input index out of range for ") + label + ".");
    }
    ExprNode& input_node = stage_expr.nodes.at(local_idx);
    if (input_node.op != ExprOp::INPUT) {
        throw std::runtime_error(std::string("Attention sequence-length local node must be an INPUT for ") + label + ".");
    }

    // Runtime sequence lengths are metadata tensors consumed by cuDNN SDPA, not floating-point expression values.
    // Keep both storage and logical metadata pinned to INT32 so dtype resolution for cloned/specialized backward
    // graphs cannot accidentally inherit the surrounding attention compute dtype.
    input_node.input_tensor_dtype = DataType::INT32;
    input_node.output_dtype = DataType::INT32;
    input_node.compute_dtype = DataType::INT32;
    input_node.backward_output_dtype = DataType::INT32;
    input_node.backward_compute_dtype = DataType::INT32;
}

static void forceAttentionCanonicalRowPartitionLocalInputDType(PhysicalExpression& stage_expr, uint32_t local_idx, const char* label) {
    if (local_idx >= stage_expr.nodes.size()) {
        throw std::runtime_error(std::string("Attention row-partition local input index out of range for ") + label + ".");
    }
    ExprNode& input_node = stage_expr.nodes.at(local_idx);
    if (input_node.op != ExprOp::INPUT || !input_node.input_tensor_dtype.has_value()) {
        throw std::runtime_error(std::string("Attention row-partition local node must be a typed INPUT for ") + label + ".");
    }
    const DataType dtype = input_node.input_tensor_dtype.value();
    if (!isCanonicalRowPartitionOffsetDataType(dtype)) {
        throw std::runtime_error(std::string("Attention ") + label + " must use canonical UINT32 or UINT64 row-partition offsets.");
    }
    input_node.output_dtype = dtype;
    input_node.compute_dtype = dtype;
    input_node.backward_output_dtype = dtype;
    input_node.backward_compute_dtype = dtype;
}

static void forceAttentionDropoutLocalInputDType(PhysicalExpression& stage_expr, uint32_t local_idx, const char* label) {
    if (local_idx >= stage_expr.nodes.size()) {
        throw std::runtime_error(std::string("Attention dropout local input index out of range for ") + label + ".");
    }
    ExprNode& input_node = stage_expr.nodes.at(local_idx);
    if (input_node.op != ExprOp::INPUT && input_node.op != ExprOp::TENSOR_RUNTIME_SCALAR) {
        throw std::runtime_error(std::string("Attention dropout local node must be an INPUT or TENSOR_RUNTIME_SCALAR for ") + label + ".");
    }

    // cuDNN SDPA Philox dropout seed/offset are scalar INT64 metadata tensors, not floating expression values.
    // Pin local stage metadata so cloned/specialized backward graphs cannot inherit floating attention dtypes.
    if (input_node.op == ExprOp::INPUT) {
        input_node.input_tensor_dtype = DataType::INT64;
    }
    input_node.output_dtype = DataType::INT64;
    input_node.compute_dtype = DataType::INT64;
    input_node.backward_output_dtype = DataType::INT64;
    input_node.backward_compute_dtype = DataType::INT64;
}

PhysicalExecutionStage buildAttentionStage(const PhysicalExpression& expr,
                                           uint32_t node_idx,
                                           uint32_t output_value_id,
                                           const std::string& output_name,
                                           const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isAttentionForwardOp(node.op)) {
        throw std::runtime_error("buildAttentionStage called on non-attention node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX) {
        throw std::runtime_error("Attention node missing q/k/v input(s).");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(3 + (node.attention->use_bias ? 1 : 0) + (node.attention->use_padding_mask ? 2 : 0) +
                            (node.attention->use_ragged_offsets ? 2 : 0) + (node.attention->use_paged_kv_cache ? 2 : 0) +
                            (node.attention->dropout_probability > 0.0f ? 2 : 0));

    auto inputNameForSlot = [](uint32_t slot) { return std::string("__arg") + std::to_string(slot); };

    auto bind_parent_to_local_tensor_input = [&](uint32_t parent_idx, uint32_t local_slot) -> uint32_t {
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("Attention input node index out of range.");
        }

        const ExprNode& parent = expr.nodes[parent_idx];
        std::optional<DataType> actual_input_dtype = std::nullopt;

        if (parent.op == ExprOp::INPUT || parent.op == ExprOp::TENSOR_RUNTIME_SCALAR) {
            input_value_ids.push_back(parent.input_slot);
            actual_input_dtype = parent.op == ExprOp::INPUT ? parent.input_tensor_dtype : parent.output_dtype;
        } else {
            auto out_it = node_output_value_id.find(parent_idx);
            if (out_it == node_output_value_id.end()) {
                throw std::runtime_error("Missing value id for attention input.");
            }
            input_value_ids.push_back(out_it->second);
            actual_input_dtype = parent.output_dtype;
        }

        if (!parent.output_dtype.has_value()) {
            throw std::runtime_error("Attention parent node missing resolved output_dtype.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("Attention parent node missing resolved actual input dtype.");
        }

        const bool is_tensor_runtime_scalar = parent.op == ExprOp::TENSOR_RUNTIME_SCALAR;
        stage_expr.inputs.push_back(
            NamedInput{inputNameForSlot(local_slot),
                       local_slot,
                       is_tensor_runtime_scalar ? NamedInput::Kind::TensorRuntimeScalar : NamedInput::Kind::Tensor});

        ExprNode input_node;
        input_node.op = is_tensor_runtime_scalar ? ExprOp::TENSOR_RUNTIME_SCALAR : ExprOp::INPUT;
        input_node.input_slot = local_slot;
        if (!is_tensor_runtime_scalar) {
            input_node.input_tensor_dtype = actual_input_dtype.value();
        }
        input_node.output_dtype = parent.output_dtype;
        input_node.compute_dtype = parent.compute_dtype;
        input_node.backward_output_dtype = parent.backward_output_dtype;
        input_node.backward_compute_dtype = parent.backward_compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
        return static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    };

    const uint32_t q_local = bind_parent_to_local_tensor_input(attentionOperandSourceNode(expr, node.lhs), 0);
    const uint32_t k_local = bind_parent_to_local_tensor_input(attentionOperandSourceNode(expr, node.rhs), 1);
    const uint32_t v_local = bind_parent_to_local_tensor_input(attentionOperandSourceNode(expr, node.aux), 2);
    uint32_t next_local_slot = 3;
    uint32_t bias_local = UINT32_MAX;
    if (node.attention->use_bias) {
        if (node.alpha_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using bias but missing bias input.");
        }
        bias_local = bind_parent_to_local_tensor_input(node.alpha_node, next_local_slot++);
    }
    uint32_t q_seq_len_local = UINT32_MAX;
    uint32_t kv_seq_len_local = UINT32_MAX;
    if (node.attention->use_padding_mask) {
        if (node.attention_seq_len_q_node == UINT32_MAX || node.attention_seq_len_kv_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using padding mask but missing q/kv sequence length inputs.");
        }
        q_seq_len_local = bind_parent_to_local_tensor_input(node.attention_seq_len_q_node, next_local_slot++);
        kv_seq_len_local = bind_parent_to_local_tensor_input(node.attention_seq_len_kv_node, next_local_slot++);
        forceAttentionSeqLenLocalInputDType(stage_expr, q_seq_len_local, "q_seq_len");
        forceAttentionSeqLenLocalInputDType(stage_expr, kv_seq_len_local, "kv_seq_len");
    }
    uint32_t q_ragged_offset_local = UINT32_MAX;
    uint32_t kv_ragged_offset_local = UINT32_MAX;
    if (node.attention->use_ragged_offsets) {
        // A side without a row partition is dense; the stage builds its uniform partition when stamped.
        if (node.attention_ragged_offset_q_node == UINT32_MAX && node.attention_ragged_offset_kv_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using ragged offsets has no q or kv row partition.");
        }
        if (node.attention_ragged_offset_q_node != UINT32_MAX) {
            q_ragged_offset_local = bind_parent_to_local_tensor_input(node.attention_ragged_offset_q_node, next_local_slot++);
            forceAttentionCanonicalRowPartitionLocalInputDType(stage_expr, q_ragged_offset_local, "q_ragged_offsets");
        }
        if (node.attention_ragged_offset_kv_node != UINT32_MAX) {
            kv_ragged_offset_local = bind_parent_to_local_tensor_input(node.attention_ragged_offset_kv_node, next_local_slot++);
            forceAttentionCanonicalRowPartitionLocalInputDType(stage_expr, kv_ragged_offset_local, "kv_ragged_offsets");
        }
    }
    uint32_t page_table_k_local = UINT32_MAX;
    uint32_t page_table_v_local = UINT32_MAX;
    if (node.attention->use_paged_kv_cache) {
        if (node.attention_page_table_k_node == UINT32_MAX || node.attention_page_table_v_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using paged KV cache but missing page-table inputs.");
        }
        page_table_k_local = bind_parent_to_local_tensor_input(node.attention_page_table_k_node, next_local_slot++);
        page_table_v_local = bind_parent_to_local_tensor_input(node.attention_page_table_v_node, next_local_slot++);
        forceAttentionSeqLenLocalInputDType(stage_expr, page_table_k_local, "page_table_k");
        forceAttentionSeqLenLocalInputDType(stage_expr, page_table_v_local, "page_table_v");
    }

    uint32_t dropout_seed_local = UINT32_MAX;
    uint32_t dropout_offset_local = UINT32_MAX;
    if (node.attention->dropout_probability > 0.0f) {
        if (node.attention_dropout_seed_node == UINT32_MAX || node.attention_dropout_offset_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using dropout but missing seed/offset inputs.");
        }
        dropout_seed_local = bind_parent_to_local_tensor_input(node.attention_dropout_seed_node, next_local_slot++);
        dropout_offset_local = bind_parent_to_local_tensor_input(node.attention_dropout_offset_node, next_local_slot++);
        forceAttentionDropoutLocalInputDType(stage_expr, dropout_seed_local, "dropout_seed");
        forceAttentionDropoutLocalInputDType(stage_expr, dropout_offset_local, "dropout_offset");
    }

    ExprNode route = node;
    route.lhs = q_local;
    route.rhs = k_local;
    route.aux = v_local;
    route.alpha_node = bias_local;
    route.beta_node = UINT32_MAX;
    route.attention_seq_len_q_node = q_seq_len_local;
    route.attention_seq_len_kv_node = kv_seq_len_local;
    route.attention_ragged_offset_q_node = q_ragged_offset_local;
    route.attention_ragged_offset_kv_node = kv_ragged_offset_local;
    route.attention_page_table_k_node = page_table_k_local;
    route.attention_page_table_v_node = page_table_v_local;
    route.attention_dropout_seed_node = dropout_seed_local;
    route.attention_dropout_offset_node = dropout_offset_local;
    stage_expr.nodes.push_back(std::move(route));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = stage_expr.output_node,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::Attention,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

PhysicalExecutionStage buildRmsNormBackwardStage(
    const PhysicalExpression& expr,
    uint32_t node_idx,
    uint32_t output_value_id,
    const std::string& output_name,
    const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isRmsNormBackwardOp(node.op)) {
        throw std::runtime_error("buildRmsNormBackwardStage called on non-RMSNorm-backward node.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(node.rms_norm_packed_row_capacity == 0 ? 3u : 4u);
    auto inputNameForSlot = [](uint32_t slot) { return std::string("__arg") + std::to_string(slot); };
    auto bind_parent = [&](uint32_t parent_idx, uint32_t local_slot, bool structural_input = false) -> uint32_t {
        if (parent_idx == UINT32_MAX || parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("RMSNorm backward node has invalid parent.");
        }
        const ExprNode& parent = expr.nodes[parent_idx];
        std::optional<DataType> actual_dtype;
        if (parent.op == ExprOp::INPUT) {
            input_value_ids.push_back(parent.input_slot);
            actual_dtype = parent.input_tensor_dtype;
        } else {
            auto value_it = node_output_value_id.find(parent_idx);
            if (value_it == node_output_value_id.end()) {
                throw std::runtime_error("Missing value id for RMSNorm backward input.");
            }
            input_value_ids.push_back(value_it->second);
            actual_dtype = parent.output_dtype;
        }
        if (!actual_dtype.has_value()) {
            throw std::runtime_error("RMSNorm backward parent is missing resolved dtype.");
        }
        stage_expr.inputs.push_back(NamedInput{inputNameForSlot(local_slot), local_slot, NamedInput::Kind::Tensor});
        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_dtype;
        input_node.output_dtype = actual_dtype;
        if (structural_input) {
            input_node.compute_dtype = actual_dtype;
            input_node.backward_output_dtype = actual_dtype;
            input_node.backward_compute_dtype = actual_dtype;
        } else {
            input_node.compute_dtype = parent.compute_dtype;
            input_node.backward_output_dtype = parent.backward_output_dtype;
            input_node.backward_compute_dtype = parent.backward_compute_dtype;
        }
        stage_expr.nodes.push_back(std::move(input_node));
        return static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    };

    const std::optional<DirectRaggedRuntimeExtent> ragged_extent = directRaggedRuntimeExtent(expr, node.lhs);
    if ((node.rms_norm_packed_row_capacity != 0) != ragged_extent.has_value()) {
        throw std::runtime_error("RMSNorm backward packed-row metadata and direct ragged extent disagree.");
    }

    const uint32_t x_local = bind_parent(ragged_extent.has_value() ? ragged_extent->values_node : node.lhs, 0);
    const uint32_t scale_local = bind_parent(node.rhs, 1);
    const uint32_t dy_local = bind_parent(node.aux, 2);
    if (ragged_extent.has_value()) {
        bind_parent(ragged_extent->offsets_node, 3, true);
    }

    ExprNode route = node;
    route.lhs = x_local;
    route.rhs = scale_local;
    route.aux = dy_local;
    if (ragged_extent.has_value()) {
        route.ragged_runtime_offsets_input_slot = 3;
        route.ragged_runtime_batch_size = ragged_extent->batch_size;
        route.ragged_runtime_max_active_values = ragged_extent->max_active_values;
        route.ragged_runtime_elements_per_value = ragged_extent->elements_per_value;
    } else {
        route.ragged_runtime_offsets_input_slot = UINT32_MAX;
        route.ragged_runtime_batch_size = 0;
        route.ragged_runtime_max_active_values = 0;
        route.ragged_runtime_elements_per_value = 0;
    }
    stage_expr.nodes.push_back(std::move(route));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    const uint32_t route_local_idx = stage_expr.output_node;
    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::RmsNormBackward,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = {CompiledStageOutput{.name = output_name,
                                        .local_node_idx = route_local_idx,
                                        .value_id = output_value_id}},
    };
}

// Isolate a LayerNorm backward route at a physical boundary. The
// three gradient results share x, gamma, dY and the original HOST_EXTENT
// carrier; their distinct runtime value ids remain independent after merging.
PhysicalExecutionStage buildLayerNormBackwardStage(
    const PhysicalExpression& expr,
    uint32_t node_idx,
    uint32_t output_value_id,
    const std::string& output_name,
    const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isLayerNormBackwardOp(node.op)) {
        throw std::runtime_error("buildLayerNormBackwardStage received a non-LayerNorm-backward node.");
    }
    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    const std::optional<DirectRaggedRuntimeExtent> extent = directRaggedRuntimeExtent(expr, node.lhs);
    if (extent.has_value() != (node.layer_norm_packed_row_capacity != 0)) {
        throw std::runtime_error("LayerNorm backward packed capacity and direct extent disagree.");
    }
    auto bind_parent = [&](uint32_t parent_idx, uint32_t slot, bool structural = false) {
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("LayerNorm backward parent index out of range.");
        }
        const ExprNode& parent = expr.nodes[parent_idx];
        uint32_t value_id = UINT32_MAX;
        std::optional<DataType> dtype;
        if (const auto it = node_output_value_id.find(parent_idx); it != node_output_value_id.end()) {
            value_id = it->second;
            dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            value_id = parent.input_slot;
            dtype = parent.input_tensor_dtype;
        }
        if (value_id == UINT32_MAX || !dtype.has_value()) {
            throw std::runtime_error("LayerNorm backward input has no materialized value or resolved dtype.");
        }
        input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{"__arg" + std::to_string(slot), slot, NamedInput::Kind::Tensor});
        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = slot;
        input_node.input_tensor_dtype = dtype;
        input_node.output_dtype = dtype;
        input_node.compute_dtype = structural ? dtype : parent.compute_dtype.value_or(dtype.value());
        input_node.backward_output_dtype = dtype;
        input_node.backward_compute_dtype = input_node.compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
    };
    bind_parent(extent.has_value() ? extent->values_node : node.lhs, 0);
    bind_parent(node.rhs, 1);
    bind_parent(node.aux, 2);
    if (extent.has_value()) bind_parent(extent->offsets_node, 3, true);
    ExprNode route = node;
    route.lhs = 0;
    route.rhs = 1;
    route.aux = 2;
    route.ragged_runtime_offsets_input_slot = extent.has_value() ? 3u : UINT32_MAX;
    route.ragged_runtime_batch_size = extent.has_value() ? extent->batch_size : 0u;
    route.ragged_runtime_max_active_values = extent.has_value() ? extent->max_active_values : 0u;
    route.ragged_runtime_elements_per_value = extent.has_value() ? extent->elements_per_value : 0u;
    stage_expr.nodes.push_back(std::move(route));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::LayerNormBackward,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = {CompiledStageOutput{.name = output_name,
                                        .local_node_idx = static_cast<uint32_t>(3u + (extent.has_value() ? 1u : 0u)),
                                        .value_id = output_value_id}},
    };
}

PhysicalExecutionStage buildAttentionBackwardStage(const PhysicalExpression& expr,
                                                   uint32_t node_idx,
                                                   uint32_t output_value_id,
                                                   const std::string& output_name,
                                                   const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isAttentionBackwardOp(node.op)) {
        throw std::runtime_error("buildAttentionBackwardStage called on non-attention-backward node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX || node.alpha_node == UINT32_MAX) {
        throw std::runtime_error("Attention-backward node missing q/k/v/dO input(s).");
    }
    if (node.op == ExprOp::ATTENTION_BACKWARD_BIAS && !node.attention->use_bias) {
        throw std::runtime_error("Attention-backward dBias output requested for an unbiased attention node.");
    }
    if (node.attention->use_ragged_offsets && node.attention->use_bias && !experimentalCudnnRaggedBiasBackwardProbeEnabled()) {
        throw std::runtime_error(
            "cuDNN primary SDPA backward does not support ragged offsets with additive bias; ragged additive bias is forward-only "
            "until a supported dBias/backward path is implemented. Set THOR_EXPERIMENTAL_CUDNN_RAGGED_BIAS_BACKWARD=1 "
            "to bypass this guard for cuDNN support-surface probing only.");
    }
    if (node.attention->use_paged_kv_cache && !experimentalCudnnAttentionSupportSurfaceProbeEnabled()) {
        throw std::runtime_error(
            "Attention-backward with paged KV cache is not enabled; the paged KV path is inference-only until training semantics are "
            "defined.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(4 + (node.attention->use_bias ? 1 : 0) + (node.attention->use_padding_mask ? 2 : 0) +
                            (node.attention->use_ragged_offsets ? 2 : 0) + (node.attention->use_paged_kv_cache ? 2 : 0) +
                            (node.attention->dropout_probability > 0.0f ? 2 : 0));

    auto inputNameForSlot = [](uint32_t slot) { return std::string("__arg") + std::to_string(slot); };

    auto bind_parent_to_local_tensor_input = [&](uint32_t parent_idx, uint32_t local_slot) -> uint32_t {
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("Attention-backward input node index out of range.");
        }

        const ExprNode& parent = expr.nodes[parent_idx];
        std::optional<DataType> actual_input_dtype = std::nullopt;

        if (parent.op == ExprOp::INPUT || parent.op == ExprOp::TENSOR_RUNTIME_SCALAR) {
            input_value_ids.push_back(parent.input_slot);
            actual_input_dtype = parent.op == ExprOp::INPUT ? parent.input_tensor_dtype : parent.output_dtype;
        } else {
            auto out_it = node_output_value_id.find(parent_idx);
            if (out_it == node_output_value_id.end()) {
                throw std::runtime_error("Missing value id for attention-backward input.");
            }
            input_value_ids.push_back(out_it->second);
            actual_input_dtype = parent.output_dtype;
        }

        if (!parent.output_dtype.has_value()) {
            throw std::runtime_error("Attention-backward parent node missing resolved output_dtype.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("Attention-backward parent node missing resolved actual input dtype.");
        }

        const bool is_tensor_runtime_scalar = parent.op == ExprOp::TENSOR_RUNTIME_SCALAR;
        stage_expr.inputs.push_back(
            NamedInput{inputNameForSlot(local_slot),
                       local_slot,
                       is_tensor_runtime_scalar ? NamedInput::Kind::TensorRuntimeScalar : NamedInput::Kind::Tensor});

        ExprNode input_node;
        input_node.op = is_tensor_runtime_scalar ? ExprOp::TENSOR_RUNTIME_SCALAR : ExprOp::INPUT;
        input_node.input_slot = local_slot;
        if (!is_tensor_runtime_scalar) {
            input_node.input_tensor_dtype = actual_input_dtype.value();
        }
        input_node.output_dtype = parent.output_dtype;
        input_node.compute_dtype = parent.compute_dtype;
        input_node.backward_output_dtype = parent.backward_output_dtype;
        input_node.backward_compute_dtype = parent.backward_compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
        return static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    };

    const uint32_t q_local = bind_parent_to_local_tensor_input(attentionOperandSourceNode(expr, node.lhs), 0);
    const uint32_t k_local = bind_parent_to_local_tensor_input(attentionOperandSourceNode(expr, node.rhs), 1);
    const uint32_t v_local = bind_parent_to_local_tensor_input(attentionOperandSourceNode(expr, node.aux), 2);
    const uint32_t dO_local = bind_parent_to_local_tensor_input(attentionOperandSourceNode(expr, node.alpha_node), 3);
    uint32_t next_local_slot = 4;
    uint32_t bias_local = UINT32_MAX;
    if (node.attention->use_bias) {
        if (node.beta_node == UINT32_MAX) {
            throw std::runtime_error("Attention-backward node marked as using bias but missing bias input.");
        }
        bias_local = bind_parent_to_local_tensor_input(node.beta_node, next_local_slot++);
    }
    uint32_t q_seq_len_local = UINT32_MAX;
    uint32_t kv_seq_len_local = UINT32_MAX;
    if (node.attention->use_padding_mask) {
        if (node.attention_seq_len_q_node == UINT32_MAX || node.attention_seq_len_kv_node == UINT32_MAX) {
            throw std::runtime_error("Attention-backward node marked as using padding mask but missing q/kv sequence length inputs.");
        }
        q_seq_len_local = bind_parent_to_local_tensor_input(node.attention_seq_len_q_node, next_local_slot++);
        kv_seq_len_local = bind_parent_to_local_tensor_input(node.attention_seq_len_kv_node, next_local_slot++);
        forceAttentionSeqLenLocalInputDType(stage_expr, q_seq_len_local, "q_seq_len");
        forceAttentionSeqLenLocalInputDType(stage_expr, kv_seq_len_local, "kv_seq_len");
    }
    uint32_t q_ragged_offset_local = UINT32_MAX;
    uint32_t kv_ragged_offset_local = UINT32_MAX;
    if (node.attention->use_ragged_offsets) {
        // A side without a row partition is dense; the stage builds its uniform partition when stamped.
        if (node.attention_ragged_offset_q_node == UINT32_MAX && node.attention_ragged_offset_kv_node == UINT32_MAX) {
            throw std::runtime_error("Attention-backward node marked as using ragged offsets has no q or kv row partition.");
        }
        if (node.attention_ragged_offset_q_node != UINT32_MAX) {
            q_ragged_offset_local = bind_parent_to_local_tensor_input(node.attention_ragged_offset_q_node, next_local_slot++);
            forceAttentionCanonicalRowPartitionLocalInputDType(stage_expr, q_ragged_offset_local, "q_ragged_offsets");
        }
        if (node.attention_ragged_offset_kv_node != UINT32_MAX) {
            kv_ragged_offset_local = bind_parent_to_local_tensor_input(node.attention_ragged_offset_kv_node, next_local_slot++);
            forceAttentionCanonicalRowPartitionLocalInputDType(stage_expr, kv_ragged_offset_local, "kv_ragged_offsets");
        }
    }

    uint32_t dropout_seed_local = UINT32_MAX;
    uint32_t dropout_offset_local = UINT32_MAX;
    if (node.attention->dropout_probability > 0.0f) {
        if (node.attention_dropout_seed_node == UINT32_MAX || node.attention_dropout_offset_node == UINT32_MAX) {
            throw std::runtime_error("Attention-backward node marked as using dropout but missing seed/offset inputs.");
        }
        dropout_seed_local = bind_parent_to_local_tensor_input(node.attention_dropout_seed_node, next_local_slot++);
        dropout_offset_local = bind_parent_to_local_tensor_input(node.attention_dropout_offset_node, next_local_slot++);
        forceAttentionDropoutLocalInputDType(stage_expr, dropout_seed_local, "dropout_seed");
        forceAttentionDropoutLocalInputDType(stage_expr, dropout_offset_local, "dropout_offset");
    }

    ExprNode route = node;
    route.lhs = q_local;
    route.rhs = k_local;
    route.aux = v_local;
    route.alpha_node = dO_local;
    route.beta_node = bias_local;
    if (route.op == ExprOp::ATTENTION_BACKWARD_BIAS) {
        // cuDNN writes dBias in the same native dtype as the Q path for Thor's attention stages.
        // Keep the stage output dtype pinned to the local Q dtype even when the original additive-bias
        // tensor is FP32, so merged backward stages do not hand an FP32 output tensor to cuDNN.
        route.output_dtype = stage_expr.nodes.at(q_local).output_dtype;
    }
    route.attention_seq_len_q_node = q_seq_len_local;
    route.attention_seq_len_kv_node = kv_seq_len_local;
    route.attention_ragged_offset_q_node = q_ragged_offset_local;
    route.attention_ragged_offset_kv_node = kv_ragged_offset_local;
    route.attention_dropout_seed_node = dropout_seed_local;
    route.attention_dropout_offset_node = dropout_offset_local;
    stage_expr.nodes.push_back(std::move(route));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = stage_expr.output_node,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::AttentionBackward,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

PhysicalExecutionStage buildConvolutionStage(const PhysicalExpression& expr,
                                             uint32_t node_idx,
                                             uint32_t output_value_id,
                                             const std::string& output_name,
                                             const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isConvolutionOp(node.op)) {
        throw std::runtime_error("buildConvolutionStage called on non-convolution node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX) {
        throw std::runtime_error("Convolution node missing required inputs.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(2u);

    auto inputNameForSlot = [](uint32_t slot) { return std::string("__arg") + std::to_string(slot); };

    auto bind_parent_to_local_tensor_input = [&](uint32_t parent_idx, uint32_t local_slot) {
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("Convolution input node index out of range.");
        }

        const ExprNode& parent = expr.nodes[parent_idx];
        std::optional<DataType> actual_input_dtype = std::nullopt;

        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            input_value_ids.push_back(out_it->second);
            actual_input_dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            input_value_ids.push_back(parent.input_slot);
            actual_input_dtype = parent.input_tensor_dtype;
        } else {
            throw std::runtime_error("Missing value id for convolution input.");
        }

        if (!parent.output_dtype.has_value()) {
            throw std::runtime_error("Convolution parent node missing resolved output_dtype.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("Convolution parent node missing resolved actual input dtype.");
        }

        stage_expr.inputs.push_back(NamedInput{inputNameForSlot(local_slot), local_slot, NamedInput::Kind::Tensor});

        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = parent.output_dtype;
        input_node.compute_dtype = parent.compute_dtype;
        input_node.backward_output_dtype = parent.backward_output_dtype;
        input_node.backward_compute_dtype = parent.backward_compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
    };

    bind_parent_to_local_tensor_input(node.lhs, static_cast<uint32_t>(stage_expr.inputs.size()));
    const uint32_t lhs_local = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    bind_parent_to_local_tensor_input(node.rhs, static_cast<uint32_t>(stage_expr.inputs.size()));
    const uint32_t rhs_local = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    ExprNode route = node;
    route.lhs = lhs_local;
    route.rhs = rhs_local;
    route.aux = UINT32_MAX;
    route.alpha_node = UINT32_MAX;
    route.beta_node = UINT32_MAX;
    stage_expr.nodes.push_back(std::move(route));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(
        CompiledStageOutput{.name = output_name, .local_node_idx = stage_expr.output_node, .value_id = output_value_id});

    return PhysicalExecutionStage{.kind = PhysicalExecutionStage::Kind::Convolution,
                                  .expr = std::move(stage_expr),
                                  .input_value_ids = std::move(input_value_ids),
                                  .outputs = std::move(stage_outputs)};
}

PhysicalExecutionStage buildConvolutionBackwardStage(const PhysicalExpression& expr,
                                                     uint32_t node_idx,
                                                     uint32_t output_value_id,
                                                     const std::string& output_name,
                                                     const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isConvolutionBackwardOp(node.op)) {
        throw std::runtime_error("buildConvolutionBackwardStage called on unsupported node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX) {
        throw std::runtime_error("ConvolutionBackward node missing lhs or rhs input.");
    }

    PhysicalExpression stage_expr;
    stage_expr.inputs.push_back(NamedInput{"__arg0", 0});
    stage_expr.inputs.push_back(NamedInput{"__arg1", 1});

    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(2);

    auto bind_parent_to_local_input = [&](uint32_t parent_idx, uint32_t local_slot) {
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("ConvolutionBackward input node index out of range.");
        }

        const ExprNode& parent = expr.nodes[parent_idx];
        std::optional<DataType> actual_input_dtype = std::nullopt;

        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            input_value_ids.push_back(out_it->second);
            actual_input_dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            input_value_ids.push_back(parent.input_slot);
            actual_input_dtype = parent.input_tensor_dtype;
        } else {
            throw std::runtime_error("Missing value id for ConvolutionBackward input.");
        }

        if (!parent.output_dtype.has_value()) {
            throw std::runtime_error("ConvolutionBackward parent node missing resolved output_dtype.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("ConvolutionBackward parent node missing resolved actual input dtype.");
        }

        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = parent.output_dtype;
        input_node.compute_dtype = parent.compute_dtype;
        input_node.backward_output_dtype = parent.backward_output_dtype;
        input_node.backward_compute_dtype = parent.backward_compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
    };

    bind_parent_to_local_input(node.lhs, 0);
    bind_parent_to_local_input(node.rhs, 1);

    ExprNode route = node;
    route.lhs = 0;
    route.rhs = 1;
    stage_expr.nodes.push_back(std::move(route));
    stage_expr.output_node = 2;

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = 2,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::ConvolutionBackward,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

PhysicalExecutionStage buildReduceMinMaxBackwardStage(const PhysicalExpression& expr,
                                                      uint32_t node_idx,
                                                      uint32_t output_value_id,
                                                      const std::string& output_name,
                                                      const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isReduceMinMaxBackwardOp(node.op)) {
        throw std::runtime_error("buildReduceMinMaxBackwardStage called on unsupported node.");
    }
    const bool segmented =
        node.op == ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD || node.op == ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD;
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || (segmented && node.aux == UINT32_MAX)) {
        throw std::runtime_error("ReduceMinMaxBackward node missing input, grad, or offsets input.");
    }

    PhysicalExpression stage_expr;
    stage_expr.inputs.push_back(NamedInput{"__arg0", 0});
    stage_expr.inputs.push_back(NamedInput{"__arg1", 1});
    if (segmented) {
        stage_expr.inputs.push_back(NamedInput{"__arg2", 2});
    }

    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(segmented ? 3 : 2);

    auto bind_parent_to_local_input = [&](uint32_t parent_idx, uint32_t local_slot) {
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("ReduceMinMaxBackward input node index out of range.");
        }

        const ExprNode& parent = expr.nodes[parent_idx];
        std::optional<DataType> actual_input_dtype = std::nullopt;

        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            input_value_ids.push_back(out_it->second);
            actual_input_dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            input_value_ids.push_back(parent.input_slot);
            actual_input_dtype = parent.input_tensor_dtype;
        } else {
            throw std::runtime_error("Missing value id for ReduceMinMaxBackward input.");
        }

        if (!parent.output_dtype.has_value()) {
            throw std::runtime_error("ReduceMinMaxBackward parent node missing resolved output_dtype.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("ReduceMinMaxBackward parent node missing resolved actual input dtype.");
        }

        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = parent.output_dtype;
        input_node.compute_dtype = parent.compute_dtype;
        input_node.backward_output_dtype = parent.backward_output_dtype;
        input_node.backward_compute_dtype = parent.backward_compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
    };

    bind_parent_to_local_input(node.lhs, 0);
    bind_parent_to_local_input(node.rhs, 1);
    if (segmented) {
        bind_parent_to_local_input(node.aux, 2);
    }

    ExprNode route = node;
    route.lhs = 0;
    route.rhs = 1;
    route.aux = segmented ? 2 : UINT32_MAX;
    stage_expr.nodes.push_back(std::move(route));
    const uint32_t output_node = segmented ? 3 : 2;
    stage_expr.output_node = output_node;

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = output_node,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::ReduceMinMaxBackward,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

PhysicalExecutionStage buildScanMinMaxBackwardStage(const PhysicalExpression& expr,
                                                    uint32_t node_idx,
                                                    uint32_t output_value_id,
                                                    const std::string& output_name,
                                                    const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isScanMinMaxBackwardOp(node.op)) {
        throw std::runtime_error("buildScanMinMaxBackwardStage called on unsupported node.");
    }
    const bool segmented = node.op == ExprOp::SEGMENTED_SCAN_MIN_BACKWARD || node.op == ExprOp::SEGMENTED_SCAN_MAX_BACKWARD;
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || (segmented && node.aux == UINT32_MAX)) {
        throw std::runtime_error("ScanMinMaxBackward node missing input, grad, or offsets input.");
    }

    PhysicalExpression stage_expr;
    stage_expr.inputs.push_back(NamedInput{"__arg0", 0});
    stage_expr.inputs.push_back(NamedInput{"__arg1", 1});
    if (segmented) {
        stage_expr.inputs.push_back(NamedInput{"__arg2", 2});
    }

    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(segmented ? 3 : 2);

    auto bind_parent_to_local_input = [&](uint32_t parent_idx, uint32_t local_slot) {
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("ScanMinMaxBackward input node index out of range.");
        }

        const ExprNode& parent = expr.nodes[parent_idx];
        std::optional<DataType> actual_input_dtype = std::nullopt;

        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            input_value_ids.push_back(out_it->second);
            actual_input_dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            input_value_ids.push_back(parent.input_slot);
            actual_input_dtype = parent.input_tensor_dtype;
        } else {
            throw std::runtime_error("Missing value id for ScanMinMaxBackward input.");
        }

        if (!parent.output_dtype.has_value()) {
            throw std::runtime_error("ScanMinMaxBackward parent node missing resolved output_dtype.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("ScanMinMaxBackward parent node missing resolved actual input dtype.");
        }

        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = parent.output_dtype;
        input_node.compute_dtype = parent.compute_dtype;
        input_node.backward_output_dtype = parent.backward_output_dtype;
        input_node.backward_compute_dtype = parent.backward_compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
    };

    bind_parent_to_local_input(node.lhs, 0);
    bind_parent_to_local_input(node.rhs, 1);
    if (segmented) {
        bind_parent_to_local_input(node.aux, 2);
    }

    ExprNode route = node;
    route.lhs = 0;
    route.rhs = 1;
    route.aux = segmented ? 2 : UINT32_MAX;
    stage_expr.nodes.push_back(std::move(route));
    stage_expr.output_node = segmented ? 3 : 2;

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = stage_expr.output_node,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::ScanMinMaxBackward,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

}  // namespace ThorImplementation

#include "Utilities/Expression/ExecutionPlanner.h"

#include "Utilities/Expression/CudaKernelExpression.h"
#include "Utilities/Expression/DirectConv1dEpilogue.h"
#include "Utilities/Expression/EquationCompilerInternal.h"
#include "Utilities/Expression/ExprNodeFields.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/Fp8BlockLowering.h"
#include "Utilities/Expression/Fp16TensorRoutes.h"
#include "Utilities/Expression/Fp8BlockStoreStage.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/InPlaceRopeStage.h"
#include "Utilities/Expression/LogicalExpression.h"
#include "Utilities/Expression/StageBuilders.h"

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace std;

namespace ThorImplementation {

static bool isRaggedPartitionAwareStageOp(ExprOp op) {
    return op == ExprOp::SEGMENTED_SCAN || isSegmentedReduceOp(op) ||
           op == ExprOp::SEGMENTED_SCAN_MIN_BACKWARD || op == ExprOp::SEGMENTED_SCAN_MAX_BACKWARD ||
           op == ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD || op == ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD;
}

static uint32_t raggedPartitionOffsetsNode(const ExprNode& node) {
    if (node.op == ExprOp::SEGMENTED_SCAN || isSegmentedReduceOp(node.op)) {
        return node.rhs;
    }
    if (node.op == ExprOp::SEGMENTED_SCAN_MIN_BACKWARD || node.op == ExprOp::SEGMENTED_SCAN_MAX_BACKWARD ||
        node.op == ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD || node.op == ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD) {
        return node.aux;
    }
    return UINT32_MAX;
}

static void validateRaggedRuntimeExtentConsumers(const PhysicalExpression& expr) {
    std::vector<bool> depends_on_ragged_extent(expr.nodes.size(), false);
    std::vector<std::optional<uint32_t>> ragged_offsets_input_slot(expr.nodes.size(), std::nullopt);
    std::vector<bool> ambiguous_ragged_partition(expr.nodes.size(), false);

    for (uint32_t node_idx = 0; node_idx < expr.nodes.size(); ++node_idx) {
        const ExprNode& node = expr.nodes[node_idx];
        if (node.op == ExprOp::RAGGED_VALUEWISE_EXTENT) {
            depends_on_ragged_extent[node_idx] = true;
            ragged_offsets_input_slot[node_idx] = directInputSlot(expr, node.rhs);
            ambiguous_ragged_partition[node_idx] = !ragged_offsets_input_slot[node_idx].has_value();
            continue;
        }

        bool depends = false;
        std::optional<uint32_t> dependency_offsets_slot;
        bool ambiguous_partition = false;
        auto merge_parent = [&](uint32_t parent_idx) {
            if (parent_idx == UINT32_MAX) {
                return;
            }
            if (parent_idx >= depends_on_ragged_extent.size()) {
                throw std::runtime_error("ragged runtime extent consumer references an out-of-range parent node.");
            }
            if (!depends_on_ragged_extent[parent_idx]) {
                return;
            }

            depends = true;
            if (ambiguous_ragged_partition[parent_idx] || !ragged_offsets_input_slot[parent_idx].has_value()) {
                ambiguous_partition = true;
                return;
            }
            const uint32_t parent_offsets_slot = ragged_offsets_input_slot[parent_idx].value();
            if (!dependency_offsets_slot.has_value()) {
                dependency_offsets_slot = parent_offsets_slot;
            } else if (dependency_offsets_slot.value() != parent_offsets_slot) {
                ambiguous_partition = true;
            }
        };

        forEachNodeOperand(node, merge_parent);

        depends_on_ragged_extent[node_idx] = depends;
        ragged_offsets_input_slot[node_idx] = dependency_offsets_slot;
        ambiguous_ragged_partition[node_idx] = ambiguous_partition;

        // RAGGED_SOFTMAX_BACKWARD carries its partition explicitly through the
        // structural offsets operand. Validate that contract even when Y and
        // dY no longer retain a marker dependency of their own.
        if (node.op == ExprOp::RAGGED_SOFTMAX_BACKWARD) {
            if (node.aux == UINT32_MAX || node.aux >= expr.nodes.size()) {
                throw std::runtime_error("ragged Softmax backward requires canonical offsets.");
            }
            const std::optional<uint32_t> aux_offsets_slot = directInputSlot(expr, node.aux);
            if (!aux_offsets_slot.has_value() || node.ragged_runtime_batch_size == 0 ||
                node.ragged_runtime_max_active_values == 0 || node.ragged_runtime_elements_per_value == 0) {
                throw std::runtime_error("ragged Softmax backward is missing canonical row-partition metadata.");
            }
            if (depends && (ambiguous_partition || !dependency_offsets_slot.has_value() ||
                            dependency_offsets_slot.value() != aux_offsets_slot.value())) {
                throw std::runtime_error("ragged Softmax backward dY carries a different or ambiguous row partition.");
            }
            if (node.softmax_mode != CUDNN_SOFTMAX_MODE_CHANNEL) {
                throw std::runtime_error("ragged Softmax backward requires CHANNEL mode.");
            }
            depends_on_ragged_extent[node_idx] = false;
            ragged_offsets_input_slot[node_idx] = std::nullopt;
            ambiguous_ragged_partition[node_idx] = false;
            continue;
        }

        if (!depends) {
            continue;
        }

        if (node.op == ExprOp::SOFTMAX) {
            const std::optional<DirectRaggedRuntimeExtent> extent = directRaggedRuntimeExtent(expr, node.lhs);
            if (extent.has_value()) {
                if (ambiguous_partition || !dependency_offsets_slot.has_value() ||
                    extent->offsets_input_slot != dependency_offsets_slot.value()) {
                    throw std::runtime_error("ragged Softmax received ambiguous row-partition metadata.");
                }
                if (node.softmax_mode != CUDNN_SOFTMAX_MODE_CHANNEL) {
                    throw std::runtime_error("ordinary ragged Softmax must normalize the final trailing dimension in CHANNEL mode.");
                }
                depends_on_ragged_extent[node_idx] = false;
                ragged_offsets_input_slot[node_idx] = std::nullopt;
                ambiguous_ragged_partition[node_idx] = false;
                continue;
            }
        }

        if (isMatmulOp(node.op)) {
            if (node.matmul_packed_row_binding == MatmulPackedRowBinding::None || node.matmul_packed_row_capacity == 0) {
                throw std::runtime_error(
                    "an expression carrying ragged runtime extent reached a non-packed MATMUL/GEMM stage.");
            }
            if (ambiguous_partition || !dependency_offsets_slot.has_value()) {
                throw std::runtime_error("packed MATMUL received ambiguous ragged row-partition metadata.");
            }

            const std::optional<DirectRaggedRuntimeExtent> lhs_extent = directRaggedRuntimeExtent(expr, node.lhs);
            const std::optional<DirectRaggedRuntimeExtent> rhs_extent = directRaggedRuntimeExtent(expr, node.rhs);
            const bool missing_required_extent =
                (node.matmul_packed_row_binding == MatmulPackedRowBinding::RowsA && !lhs_extent.has_value()) ||
                (node.matmul_packed_row_binding == MatmulPackedRowBinding::RowsB && !rhs_extent.has_value()) ||
                (node.matmul_packed_row_binding == MatmulPackedRowBinding::RowsAAndRowsB &&
                 !lhs_extent.has_value() && !rhs_extent.has_value());
            if (missing_required_extent) {
                throw std::runtime_error(
                    "packed MATMUL must receive its row partition through a direct RAGGED_VALUEWISE_EXTENT operand.");
            }
            const DirectRaggedRuntimeExtent& extent = lhs_extent.has_value() ? lhs_extent.value() : rhs_extent.value();
            if (extent.offsets_input_slot != dependency_offsets_slot.value() ||
                extent.max_active_values != node.matmul_packed_row_capacity) {
                throw std::runtime_error("packed MATMUL row-partition metadata does not match its packed row capacity.");
            }
            if (lhs_extent.has_value() && rhs_extent.has_value() &&
                (lhs_extent->offsets_input_slot != rhs_extent->offsets_input_slot ||
                 lhs_extent->source != rhs_extent->source ||
                 lhs_extent->batch_size != rhs_extent->batch_size ||
                 lhs_extent->max_active_values != rhs_extent->max_active_values)) {
                throw std::runtime_error("packed MATMUL operands carry different row partitions.");
            }

            // MATMUL consumes the runtime extent for host bucket dispatch. Its result is
            // an ordinary dense-capacity tensor unless the caller explicitly re-wraps it.
            depends_on_ragged_extent[node_idx] = false;
            ragged_offsets_input_slot[node_idx] = std::nullopt;
            ambiguous_ragged_partition[node_idx] = false;
            continue;
        }

        if (isFp8BlockRouteOp(node.op)) {
            // A packed-row GEMM's FP8 copy of a matrix read behind a marker (Fp8BlockLowering.h): the store reads the
            // marker's values, over the rows of the GEMM's bucket, through the partition its routes carry (the marker's).
            const std::optional<DirectRaggedRuntimeExtent> extent = directRaggedRuntimeExtent(expr, node.lhs);
            if (!extent.has_value() || ambiguous_partition || !dependency_offsets_slot.has_value() ||
                extent->offsets_input_slot != dependency_offsets_slot.value() || node.ragged_runtime_max_active_values == 0 ||
                node.ragged_runtime_offsets_input_slot != extent->offsets_input_slot ||
                node.ragged_runtime_max_active_values != extent->max_active_values) {
                throw std::runtime_error("An FP8 block store of packed rows reads them through the direct ragged extent marker of its GEMM.");
            }
            depends_on_ragged_extent[node_idx] = false;
            ragged_offsets_input_slot[node_idx] = std::nullopt;
            ambiguous_ragged_partition[node_idx] = false;
            continue;
        }

        if (isRmsNormOp(node.op)) {
            const std::optional<DirectRaggedRuntimeExtent> extent = directRaggedRuntimeExtent(expr, node.lhs);
            if (!extent.has_value() || ambiguous_partition || !dependency_offsets_slot.has_value() ||
                extent->offsets_input_slot != dependency_offsets_slot.value()) {
                throw std::runtime_error(
                    "packed RMSNorm must receive its row partition through a direct RAGGED_VALUEWISE_EXTENT feature operand.");
            }
            if (node.rms_norm_packed_row_capacity == 0 ||
                extent->max_active_values != node.rms_norm_packed_row_capacity) {
                throw std::runtime_error("packed RMSNorm row-partition metadata does not match its packed row capacity.");
            }

            // RMSNorm likewise consumes the runtime extent at this stage boundary.
            depends_on_ragged_extent[node_idx] = false;
            ragged_offsets_input_slot[node_idx] = std::nullopt;
            ambiguous_ragged_partition[node_idx] = false;
            continue;
        }

        if (isDirectConv1dForwardOp(node.op) || isDirectConv1dBackwardOp(node.op)) {
            // A ragged direct Conv1D (and its gradients) reads its row partition through x's direct extent marker, over
            // device offsets. dY, when it carries the extent, carries the same one.
            const std::optional<DirectRaggedRuntimeExtent> extent = directRaggedRuntimeExtent(expr, node.lhs);
            if (node.ragged_runtime_max_active_values == 0 || !extent.has_value() || ambiguous_partition ||
                !dependency_offsets_slot.has_value() || extent->offsets_input_slot != dependency_offsets_slot.value()) {
                throw std::runtime_error(
                    "ragged direct Conv1D must receive its row partition through a direct RAGGED_VALUEWISE_EXTENT input operand.");
            }
            // A fold's gradients read the partition through the fold's output, where the derivative is taken.
            const uint64_t marked_channels = node.direct_conv1d_fold && isDirectConv1dBackwardOp(node.op)
                                                 ? node.ragged_conv1d_output_channels
                                                 : node.ragged_conv1d_input_channels;
            if (extent->source != RaggedRuntimeExtentSource::DEVICE_OFFSETS ||
                extent->max_active_values != node.ragged_runtime_max_active_values ||
                extent->batch_size != node.ragged_runtime_batch_size || extent->elements_per_value != marked_channels) {
                throw std::runtime_error("ragged direct Conv1D row-partition metadata does not match its input's.");
            }
            // The stage consumes the runtime extent; its output is re-wrapped by RaggedExpression.
            depends_on_ragged_extent[node_idx] = false;
            ragged_offsets_input_slot[node_idx] = std::nullopt;
            ambiguous_ragged_partition[node_idx] = false;
            continue;
        }

        if (isLayerNormOp(node.op)) {
            const std::optional<DirectRaggedRuntimeExtent> extent = directRaggedRuntimeExtent(expr, node.lhs);
            if (!extent.has_value() || ambiguous_partition || !dependency_offsets_slot.has_value() ||
                extent->offsets_input_slot != dependency_offsets_slot.value()) {
                throw std::runtime_error(
                    "packed LayerNorm must receive its row partition through a direct RAGGED_VALUEWISE_EXTENT feature operand.");
            }
            if (node.layer_norm_packed_row_capacity == 0 ||
                extent->max_active_values != node.layer_norm_packed_row_capacity) {
                throw std::runtime_error("packed LayerNorm row-partition metadata does not match its packed row capacity.");
            }

            // LayerNorm consumes the runtime extent at this stage boundary.
            depends_on_ragged_extent[node_idx] = false;
            ragged_offsets_input_slot[node_idx] = std::nullopt;
            ambiguous_ragged_partition[node_idx] = false;
            continue;
        }

        if (isLayerNormBackwardOp(node.op) && node.layer_norm_packed_row_capacity != 0) {
            const std::optional<DirectRaggedRuntimeExtent> extent = directRaggedRuntimeExtent(expr, node.lhs);
            if (!extent.has_value() || ambiguous_partition || !dependency_offsets_slot.has_value() ||
                extent->offsets_input_slot != dependency_offsets_slot.value() ||
                extent->max_active_values != node.layer_norm_packed_row_capacity) {
                throw std::runtime_error("Packed LayerNorm backward requires its original direct HOST_EXTENT x carrier.");
            }
            // The future physical backward stage owns the active extent. Do not
            // insert a second partition requirement on its result.
            depends_on_ragged_extent[node_idx] = false;
            ragged_offsets_input_slot[node_idx] = std::nullopt;
            ambiguous_ragged_partition[node_idx] = false;
            continue;
        }

        if (isRmsNormBackwardOp(node.op) && node.rms_norm_packed_row_capacity != 0) {
            const std::optional<DirectRaggedRuntimeExtent> extent = directRaggedRuntimeExtent(expr, node.lhs);
            if (!extent.has_value() || ambiguous_partition || !dependency_offsets_slot.has_value() ||
                extent->offsets_input_slot != dependency_offsets_slot.value()) {
                throw std::runtime_error(
                    "packed RMSNorm backward must receive its row partition through a direct RAGGED_VALUEWISE_EXTENT x operand.");
            }
            if (extent->max_active_values != node.rms_norm_packed_row_capacity) {
                throw std::runtime_error("packed RMSNorm backward row-partition metadata does not match its packed row capacity.");
            }

            // The bucketed cuDNN backward stage consumes the runtime extent. dY is
            // sanitized immediately before the physical read; dX slack is undefined.
            depends_on_ragged_extent[node_idx] = false;
            ragged_offsets_input_slot[node_idx] = std::nullopt;
            ambiguous_ragged_partition[node_idx] = false;
            continue;
        }

        if (isRaggedPartitionAwareStageOp(node.op)) {
            if (node.ragged_runtime_batch_size == 0 || node.ragged_runtime_max_active_values == 0 ||
                node.ragged_runtime_elements_per_value == 0) {
                throw std::runtime_error(
                    "a segmented operation consuming ragged valuewise output is missing ragged runtime-extent metadata.");
            }
            const std::optional<uint32_t> stage_offsets_slot = directInputSlot(expr, raggedPartitionOffsetsNode(node));
            if (ambiguous_partition || !dependency_offsets_slot.has_value() || !stage_offsets_slot.has_value() ||
                dependency_offsets_slot.value() != stage_offsets_slot.value()) {
                throw std::runtime_error(
                    "a ragged segmented operation received values carrying a different or non-canonical row partition.");
            }
            if (isSegmentedReduceOp(node.op)) {
                // A segmented reduction consumes the ragged extent and returns one dense value per row.
                depends_on_ragged_extent[node_idx] = false;
                ragged_offsets_input_slot[node_idx] = std::nullopt;
                ambiguous_ragged_partition[node_idx] = false;
            }
            continue;
        }

        if (isAttentionForwardOp(node.op) || isAttentionBackwardOp(node.op)) {
            // Ragged attention reads each side's active tokens through that side's row partition: q's (and dO's, in the
            // backward) through q's, k's and v's through kv's. An operand may carry its own side's partition as runtime
            // extent and no other; a dense side's operands and the bias carry none. The stage consumes the extent.
            const bool backward = isAttentionBackwardOp(node.op);
            const auto requireSidePartition = [&](uint32_t operand, uint32_t side_offsets_node, const char* name) {
                if (operand == UINT32_MAX || operand >= depends_on_ragged_extent.size() || !depends_on_ragged_extent[operand]) {
                    return;
                }
                const std::optional<uint32_t> side_offsets_slot =
                    node.attention->use_ragged_offsets ? directInputSlot(expr, side_offsets_node) : std::nullopt;
                if (!side_offsets_slot.has_value() || ambiguous_ragged_partition[operand] ||
                    ragged_offsets_input_slot[operand] != side_offsets_slot) {
                    throw std::runtime_error(std::string("ragged Attention ") + name +
                                             " carries a row partition other than its own side's (or its side is dense).");
                }
            };
            requireSidePartition(node.lhs, node.attention_ragged_offset_q_node, "q");
            requireSidePartition(node.rhs, node.attention_ragged_offset_kv_node, "k");
            requireSidePartition(node.aux, node.attention_ragged_offset_kv_node, "v");
            if (backward) {
                requireSidePartition(node.alpha_node, node.attention_ragged_offset_q_node, "dO");
            }
            const uint32_t bias = backward ? node.beta_node : node.alpha_node;
            if (node.attention->use_bias && bias != UINT32_MAX && depends_on_ragged_extent.at(bias)) {
                throw std::runtime_error("ragged Attention bias may not carry a row partition.");
            }
            depends_on_ragged_extent[node_idx] = false;
            ragged_offsets_input_slot[node_idx] = std::nullopt;
            ambiguous_ragged_partition[node_idx] = false;
            continue;
        }

        if (node.op == ExprOp::BROADCAST_TO) {
            throw std::runtime_error(
                "BROADCAST_TO may not consume a value carrying ragged runtime extent; "
                "use SEGMENTED_BROADCAST for ragged row-wise expansion.");
        }

        if (isExpressionCompilerStageBoundaryOp(node.op) || node.op == ExprOp::ROPE || node.op == ExprOp::TRANSPOSE ||
            node.op == ExprOp::TAKE_ALONG_AXIS) {
            throw std::runtime_error(
                "an expression carrying ragged runtime extent reached an unsupported operation " +
                opName(node.op) + " (node " + std::to_string(node_idx) +
                "); use an explicit ragged operation or adapter.");
        }
    }
}

static void collectExternalValueIds(const PhysicalExpression& expr,
                                    const std::unordered_set<uint32_t>& region_nodes,
                                    const std::unordered_map<uint32_t, uint32_t>& node_output_value_id,
                                    std::unordered_set<uint32_t>& external_value_ids) {
    auto addExternalValue = [&](uint32_t parent_idx) {
        if (parent_idx == UINT32_MAX)
            return;

        if (region_nodes.contains(parent_idx))
            return;

        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("External dependency node index out of range.");
        }

        const ExprNode& parent = expr.nodes[parent_idx];
        if (isInputOp(parent.op)) {
            external_value_ids.insert(parent.input_slot);
            return;
        }

        if (isExpressionCompilerStageBoundaryOp(parent.op)) {
            auto it = node_output_value_id.find(parent_idx);
            if (it == node_output_value_id.end()) {
                throw std::runtime_error("Missing value id for boundary dependency.");
            }
            external_value_ids.insert(it->second);
            return;
        }

        // A fusable value another stage materializes, which the region reads rather than recomputes
        // (materializedValuesCheaperToRead).
        if (auto it = node_output_value_id.find(parent_idx); it != node_output_value_id.end()) {
            external_value_ids.insert(it->second);
            return;
        }

        throw std::runtime_error("Found non-boundary dependency outside fusable region.");
    };

    for (uint32_t node_idx : region_nodes) {
        const ExprNode& node = expr.nodes[node_idx];

        if (isInputOp(node.op)) {
            external_value_ids.insert(node.input_slot);
            continue;
        }

        // The operands buildFusedStage turns into the stage's inputs, the same walk.
        forEachNodeOperandOfKind(node, [&](uint32_t operand, LogicalDependencyKind kind) {
            requireFusedStageOperandKind(node, kind);
            addExternalValue(operand);
        });
    }
}

// Significand bits a stored floating-point value keeps; nullopt for integer and boolean storage, which a recompute
// reproduces exactly.
static std::optional<int> significandBits(DataType dtype) {
    switch (dtype) {
        case DataType::FP64:
            return 52;
        case DataType::FP32:
        case DataType::TF32:
            return 23;
        case DataType::FP16:
            return 10;
        case DataType::BF16:
            return 7;
        case DataType::FP8_E4M3:
            return 3;
        case DataType::FP8_E5M2:
            return 2;
        default:
            return std::nullopt;
    }
}

// The nodes inside a fused region, other than its root, that another stage already materializes and that the region
// would recompute from two or more tensors: reading the stored value reads fewer bytes than recomputing it (the owner's
// rule: recompute only where it is essentially free; a value materialized anyway saves no memory by being recomputed).
// Owner decision (2026-12-19): the stored value is read when it keeps at least the significand bits of every tensor
// the recompute would read. A BF16 value recomputed from BF16 tensors is read as stored (one more rounding, where
// another stage already rounds); an FP8 copy of a value the region could recompute from BF16 tensors is not.
// Scalars (constants, runtime scalars) do not count as tensors read.
static std::unordered_set<uint32_t> materializedValuesCheaperToRead(const PhysicalExpression& expr,
                                                                    const std::unordered_set<uint32_t>& region_nodes,
                                                                    uint32_t root_idx,
                                                                    const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    // The distinct tensors a region node's subtree reads: root inputs that are tensors, and values from outside the
    // region.
    auto tensorsRecomputingReads = [&](uint32_t start) {
        std::unordered_set<uint32_t> seen;
        std::vector<uint32_t> tensors;
        std::vector<uint32_t> stack{start};
        while (!stack.empty()) {
            const uint32_t at = stack.back();
            stack.pop_back();
            if (at >= expr.nodes.size() || !seen.insert(at).second) {
                continue;
            }
            const ExprNode& node = expr.nodes[at];
            if (!region_nodes.contains(at)) {
                tensors.push_back(at);
                continue;
            }
            if (node.op == ExprOp::INPUT) {
                if (node.input_slot < expr.inputs.size() && expr.inputs[node.input_slot].kind == NamedInput::Kind::Tensor) {
                    tensors.push_back(at);
                }
                continue;
            }
            for (size_t f = 0; f < kExprNodeReferenceFields.size(); ++f) {
                const uint32_t operand = node.*kExprNodeReferenceFields[f];
                if (operand != UINT32_MAX) {
                    stack.push_back(operand);
                }
            }
        }
        return tensors;
    };
    // The dtype a tensor the recompute reads is stored in (the planner plans dtype-resolved expressions only).
    auto readDType = [&](uint32_t tensor_idx) -> DataType {
        const ExprNode& node = expr.nodes[tensor_idx];
        if (node.op == ExprOp::INPUT) {
            return node.input_tensor_dtype.value();
        }
        return materializedValueStorageDType(expr, tensor_idx).value();
    };

    std::unordered_set<uint32_t> cheaper;
    for (uint32_t node_idx : region_nodes) {
        if (node_idx == root_idx || node_idx >= expr.nodes.size() || !node_output_value_id.contains(node_idx)) {
            continue;
        }
        const ExprNode& node = expr.nodes[node_idx];
        if (isInputOp(node.op) || node.op == ExprOp::SCALAR_FP || node.op == ExprOp::RUNTIME_SCALAR ||
            node.op == ExprOp::TENSOR_RUNTIME_SCALAR) {
            continue;
        }
        const std::vector<uint32_t> reads = tensorsRecomputingReads(node_idx);
        if (reads.size() < 2) {
            continue;
        }
        const std::optional<int> stored_bits = significandBits(materializedValueStorageDType(expr, node_idx).value());
        bool keeps_precision = true;
        for (uint32_t read : reads) {
            const std::optional<int> read_bits = significandBits(readDType(read));
            if (read_bits.has_value() && stored_bits.has_value() && stored_bits.value() < read_bits.value()) {
                keeps_precision = false;
                break;
            }
            // Integer and boolean dtypes have no significand: a value stored in one is its node's declared value exactly
            // (a comparison's boolean, an index), so it is read; an integer tensor the recompute reads sets no bound.
        }
        if (keeps_precision) {
            cheaper.insert(node_idx);
        }
    }
    return cheaper;
}

static bool setsOverlap(const std::unordered_set<uint32_t>& a, const std::unordered_set<uint32_t>& b) {
    if (a.size() > b.size()) {
        return setsOverlap(b, a);
    }

    for (uint32_t v : a) {
        if (b.contains(v)) {
            return true;
        }
    }

    return false;
}

static std::string optionalDTypeSignature(const std::optional<DataType>& dtype) {
    if (!dtype.has_value()) {
        return "none";
    }
    return TensorDescriptor::getElementTypeName(dtype.value());
}

// The routes of one backward become one stage: of the stages of `kind`, those with the same key are the first of them
// with the others' route nodes and outputs added. A key holds the stage's input value ids, so merged routes read the
// same inputs in the same order.
template <typename KeyOf>
static void mergeRouteStages(std::vector<PhysicalExecutionStage>& stages, PhysicalExecutionStage::Kind kind, KeyOf&& keyOf) {
    std::unordered_map<std::string, size_t> first_by_key;
    std::vector<PhysicalExecutionStage> merged;
    merged.reserve(stages.size());
    for (PhysicalExecutionStage& stage : stages) {
        if (stage.kind != kind) {
            merged.push_back(std::move(stage));
            continue;
        }
        const std::string key = keyOf(stage);
        const auto it = first_by_key.find(key);
        if (it == first_by_key.end()) {
            first_by_key.emplace(key, merged.size());
            merged.push_back(std::move(stage));
            continue;
        }
        PhysicalExecutionStage& target = merged.at(it->second);
        if (stage.outputs.size() != 1 || stage.expr.output_node >= stage.expr.nodes.size() ||
            stage.input_value_ids != target.input_value_ids) {
            throw std::runtime_error(executionStageKindName(kind) + " merge expected one source output on the merged stage's inputs.");
        }
        const uint32_t local_idx = static_cast<uint32_t>(target.expr.nodes.size());
        target.expr.nodes.push_back(stage.expr.nodes[stage.expr.output_node]);
        CompiledStageOutput output = stage.outputs.front();
        output.local_node_idx = local_idx;
        target.outputs.push_back(std::move(output));
    }
    stages = std::move(merged);
}

// The routes of one convolution (same inputs, same forward metadata) become one stage: one backward launch writes
// every gradient asked for.
static std::string directConv1dBackwardMergeKey(const PhysicalExecutionStage& stage) {
    const ExprNode& node = stage.expr.nodes.at(stage.expr.output_node);
    std::string key = "direct_conv1d_bwd";
    for (uint32_t value_id : stage.input_value_ids) key += ":" + std::to_string(value_id);
    const ConvolutionSpatial1d& spatial = node.ragged_conv_spatial_1d;
    key += ";s=" + std::to_string(spatial.stride) + ",d=" + std::to_string(spatial.dilation) + ",pre=" +
           std::to_string(spatial.pre_padding) + ",post=" + std::to_string(spatial.post_padding);
    key += ";in=" + std::to_string(node.ragged_conv1d_input_channels) + ",out=" + std::to_string(node.ragged_conv1d_output_channels) +
           ",r=" + std::to_string(node.ragged_conv1d_kernel_width) + ",g=" + std::to_string(node.ragged_conv1d_groups);
    key += ";batch=" + std::to_string(node.ragged_runtime_batch_size) + ",active=" + std::to_string(node.ragged_runtime_max_active_values);
    const ExprNode& bias = stage.expr.nodes.at(node.alpha_node);
    if (bias.op == ExprOp::SCALAR_FP) key += ";bias=" + exactDoubleText(bias.scalar_fp);
    key += ";epilogue=" + node.direct_conv1d_epilogue;
    if (node.direct_conv1d_fold) key += ";fold";
    if (node.direct_conv1d_fold_preactivation) key += ";z";
    return key;
}

// The same for the routes of one DIRECT_CONVND.
static std::string directConvNdBackwardMergeKey(const PhysicalExecutionStage& stage) {
    const ExprNode& node = stage.expr.nodes.at(stage.expr.output_node);
    std::string key = "direct_convnd_bwd";
    for (uint32_t value_id : stage.input_value_ids) key += ":" + std::to_string(value_id);
    const ConvolutionSpatial3d& g = node.conv_spatial_3d;
    key += ";s=" + std::to_string(g.stride_d) + "," + std::to_string(g.stride_h) + "," + std::to_string(g.stride_w) + ";d=" +
           std::to_string(g.dilation_d) + "," + std::to_string(g.dilation_h) + "," + std::to_string(g.dilation_w) + ";pre=" +
           std::to_string(g.pre_padding_d) + "," + std::to_string(g.pre_padding_h) + "," + std::to_string(g.pre_padding_w) + ";post=" +
           std::to_string(g.post_padding_d) + "," + std::to_string(g.post_padding_h) + "," + std::to_string(g.post_padding_w);
    key += ";g=" + std::to_string(node.conv_groups);
    const ExprNode& bias = stage.expr.nodes.at(node.alpha_node);
    if (bias.op == ExprOp::SCALAR_FP) key += ";bias=" + exactDoubleText(bias.scalar_fp);
    key += ";epilogue=" + node.direct_conv1d_epilogue;
    if (node.direct_conv1d_fold_preactivation) key += ";z";
    return key;
}

// The routes of one quantized tensor (the same matrix read) become one stage: one launch stores every copy its GEMMs read.
static std::string fp8BlockStoreMergeKey(const PhysicalExecutionStage& stage) {
    std::string key = "fp8_block_store";
    for (uint32_t value_id : stage.input_value_ids) key += ":" + std::to_string(value_id);
    // A packed-row GEMM's copies (stored over the rows of its bucket) are not a dense GEMM's.
    const ExprNode& route = stage.expr.nodes.at(stage.expr.output_node);
    key += ";packed=" + std::to_string(route.ragged_runtime_max_active_values) + "," + std::to_string(route.ragged_runtime_batch_size);
    // Nor is a tensor-scaled FP16 copy an FP8 block store's: its own store writes it (Fp16TensorStoreStage.h).
    if (isFp16TensorRoute(route)) key += ";fp16_tensor";
    return key;
}

static std::string layerNormBackwardMergeKey(const PhysicalExecutionStage& stage) {
    const ExprNode& node = stage.expr.nodes.at(stage.expr.output_node);
    std::string key = "layernorm_bwd";
    for (uint32_t value_id : stage.input_value_ids) key += ":" + std::to_string(value_id);
    key += ";hidden=" + std::to_string(node.layer_norm_normalized_feature_count);
    key += ";packed=" + std::to_string(node.layer_norm_packed_row_capacity);
    key += ";batch=" + std::to_string(node.ragged_runtime_batch_size);
    key += ";eps=" + exactDoubleText(node.layer_norm_epsilon);
    key += ";compute=" + optionalDTypeSignature(node.compute_dtype);
    return key;
}

static std::string rmsNormBackwardMergeKey(const PhysicalExecutionStage& stage) {
    if (stage.kind != PhysicalExecutionStage::Kind::RmsNormBackward || stage.expr.output_node >= stage.expr.nodes.size()) {
        throw std::runtime_error("rmsNormBackwardMergeKey expected an RMSNorm-backward stage.");
    }
    const ExprNode& node = stage.expr.nodes.at(stage.expr.output_node);
    std::string key = "rmsnorm_bwd";
    for (uint32_t value_id : stage.input_value_ids) key += ":" + std::to_string(value_id);
    key += ";hidden=" + std::to_string(node.rms_norm_normalized_feature_count);
    key += ";packedRows=" + std::to_string(node.rms_norm_packed_row_capacity);
    key += ";raggedBatch=" + std::to_string(node.ragged_runtime_batch_size);
    key += ";eps=" + exactDoubleText(node.rms_norm_epsilon);
    key += ";compute=" + optionalDTypeSignature(node.compute_dtype);
    return key;
}

static std::string attentionBackwardMergeKey(const PhysicalExecutionStage& stage) {
    if (stage.kind != PhysicalExecutionStage::Kind::AttentionBackward || stage.expr.output_node >= stage.expr.nodes.size()) {
        throw std::runtime_error("attentionBackwardMergeKey expected an attention-backward stage.");
    }
    const ExprNode& node = stage.expr.nodes[stage.expr.output_node];
    std::string key = "attn_bwd";
    for (uint32_t value_id : stage.input_value_ids) {
        key += ":" + std::to_string(value_id);
    }
    key += ";qL=" + std::to_string(static_cast<int>(node.attention->q_layout));
    key += ";kL=" + std::to_string(static_cast<int>(node.attention->k_layout));
    key += ";vL=" + std::to_string(static_cast<int>(node.attention->v_layout));
    key += ";oL=" + std::to_string(static_cast<int>(node.attention->o_layout));
    key += ";mask=" + std::to_string(static_cast<int>(node.attention->mask_kind));
    key += ";left=" + std::to_string(node.attention->diagonal_left_bound);
    key += ";right=" + std::to_string(node.attention->diagonal_right_bound);
    key += ";hasScale=" + std::to_string(node.attention->has_scale ? 1 : 0);
    key += ";scale=" + exactDoubleText(node.attention->scale);
    key += ";alibi=" + std::to_string(node.attention->use_alibi_mask ? 1 : 0);
    key += ";bias=" + std::to_string(node.attention->use_bias ? 1 : 0);
    key += ";padding=" + std::to_string(node.attention->use_padding_mask ? 1 : 0);
    key += ";ragged=" + std::to_string(node.attention->use_ragged_offsets ? 1 : 0);
    key += ";raggedQ=" + std::to_string(node.attention_ragged_offset_q_node != UINT32_MAX ? 1 : 0);
    key += ";raggedKv=" + std::to_string(node.attention_ragged_offset_kv_node != UINT32_MAX ? 1 : 0);
    key += ";raggedQMax=" + std::to_string(node.attention->ragged_query_max_sequence_length);
    key += ";raggedKvMax=" + std::to_string(node.attention->ragged_kv_max_sequence_length);
    key += ";paged=" + std::to_string(node.attention->use_paged_kv_cache ? 1 : 0);
    key += ";pagedMax=" + std::to_string(node.attention->paged_kv_max_sequence_length);
    key += ";dropout=" + exactDoubleText(node.attention->dropout_probability);
    key += ";compute=" + optionalDTypeSignature(node.compute_dtype);
    return key;
}

// ---- A ragged channel-mixing convolution in one stage per direction.
//
// RaggedExpression::mixConv1d is a packed GEMM by column group (the tap planes) and a fold, and its gradients are an
// unfold and two packed GEMMs (one where a backward holds dX without dW or dW without dX). As separate stages the
// planes are a plan temporary R times the output, and once that is
// larger than the GPU's L2 the convolution runs at DRAM's rate. Joined, one stage runs the GEMMs and the folds over
// chunks of the taps through one plane buffer in its scratch, sized for the row bucket of each batch
// (RaggedMixConv1d.h). The expression and AutoDiff keep the MATMUL and the fold; where a plan does not have exactly
// the pattern below, it keeps their stages.

static const ExprNode* fusedStageRoot(const PhysicalExecutionStage& stage) {
    return stage.expr.output_node < stage.expr.nodes.size() ? &stage.expr.nodes[stage.expr.output_node] : nullptr;
}

// A stage's local INPUT node (a tensor) and the value it reads; nullptr when node_idx is not one.
static const ExprNode* fusedStageInput(const PhysicalExecutionStage& stage, uint32_t node_idx, uint32_t& value_id) {
    if (node_idx >= stage.expr.nodes.size()) return nullptr;
    const ExprNode& node = stage.expr.nodes[node_idx];
    if (node.op != ExprOp::INPUT || node.input_slot >= stage.input_value_ids.size() || node.input_slot >= stage.expr.inputs.size() ||
        stage.expr.inputs[node.input_slot].kind != NamedInput::Kind::Tensor || !node.input_tensor_dtype.has_value()) {
        return nullptr;
    }
    value_id = stage.input_value_ids[node.input_slot];
    return &node;
}

// The local INPUT node of a stage's input slot (its row offsets).
static const ExprNode* fusedStageSlotInput(const PhysicalExecutionStage& stage, uint32_t slot, uint32_t& value_id) {
    for (uint32_t i = 0; i < stage.expr.nodes.size(); ++i) {
        if (stage.expr.nodes[i].op == ExprOp::INPUT && stage.expr.nodes[i].input_slot == slot) return fusedStageInput(stage, i, value_id);
    }
    return nullptr;
}

// A packed-row MATMUL stage with nothing but the product: no scale, epilogue, or second output.
static const ExprNode* plainPackedMatmul(const PhysicalExecutionStage& stage) {
    const ExprNode* node = fusedStageRoot(stage);
    if (stage.kind != PhysicalExecutionStage::Kind::Matmul || node == nullptr || node->op != ExprOp::MATMUL || stage.outputs.size() != 1 ||
        stage.outputs[0].local_node_idx != stage.expr.output_node || stage.input_value_ids.size() != 3 || stage.expr.inputs.size() != 3 ||
        node->alpha_node != UINT32_MAX || node->beta_node != UINT32_MAX || node->matmul_packed_row_capacity == 0 || node->matmul_column_groups == 0 ||
        node->ragged_runtime_offsets_input_slot == UINT32_MAX || !node->output_dtype.has_value()) {
        return nullptr;
    }
    return node;
}

// The next local tensor input of a stage being built: a copy of `source`, an INPUT node of another stage.
static uint32_t addFusedStageInput(PhysicalExpression& stage_expr, std::vector<uint32_t>& input_value_ids, const ExprNode& source, uint32_t value_id) {
    const uint32_t slot = static_cast<uint32_t>(stage_expr.inputs.size());
    if (stage_expr.nodes.size() != slot) {
        throw std::runtime_error("A fused mixing Conv1D stage's inputs come before its other nodes.");
    }
    input_value_ids.push_back(value_id);
    stage_expr.inputs.push_back(NamedInput{"__arg" + std::to_string(slot), slot, NamedInput::Kind::Tensor});
    ExprNode input = source;
    input.input_slot = slot;
    stage_expr.nodes.push_back(std::move(input));
    return slot;
}

static uint32_t addFusedStageScalar(PhysicalExpression& stage_expr, const ExprNode& source) {
    ExprNode scalar = source;
    scalar.lhs = UINT32_MAX;
    scalar.rhs = UINT32_MAX;
    scalar.aux = UINT32_MAX;
    stage_expr.nodes.push_back(std::move(scalar));
    return static_cast<uint32_t>(stage_expr.nodes.size() - 1);
}

// An FP8 block store whose matrix is the one output of a fused pointwise stage, marked fusable
// (ExprNode::fp8_block_fuse_producer: every value there is the matrix or a row of it), takes that stage in: its
// expression becomes the store's, ahead of the routes, so one kernel computes the values (a GEMM's output plus a bias,
// through an activation) and quantizes them, and the matrix is not written and read back in between. Where another
// stage reads the matrix too, the store writes it as well (its values output), at the pointwise stage's place. A
// matrix that is a plan output or has an alias stays its own stage's.
static void fuseFp8BlockStoreProducers(PlannedExecution& planned) {
    std::vector<PhysicalExecutionStage>& stages = planned.stages;
    std::unordered_map<uint32_t, uint32_t> uses;
    for (const PhysicalExecutionStage& stage : stages) {
        for (const uint32_t value_id : stage.input_value_ids) ++uses[value_id];
    }
    // A matrix that is a plan output is written beside its copies (a layer outputs its value and the copies a reader
    // asked for); one with an alias is left alone.
    std::unordered_set<uint32_t> plan_outputs;
    for (const CompiledStageOutput& output : planned.final_outputs) plan_outputs.insert(output.value_id);
    std::unordered_set<uint32_t> aliased;
    for (const CompiledValueAlias& alias : planned.value_aliases) {
        aliased.insert(alias.value_id);
        aliased.insert(alias.source_value_id);
    }
    std::unordered_map<uint32_t, size_t> producer;
    for (size_t i = 0; i < stages.size(); ++i) {
        for (const CompiledStageOutput& output : stages[i].outputs) producer[output.value_id] = i;
    }
    // Pointwise, or a sum of pointwise values scattered into column windows of the value (a GLU's gradient:
    // fp8BlockStoreWindowsOf), every scatter of the stage one of them.
    const auto pointwise = [](const PhysicalExecutionStage& stage) {
        for (const NamedInput& input : stage.expr.inputs) {
            if (input.kind != NamedInput::Kind::Tensor) return false;
        }
        size_t scatters = 0;
        for (const ExprNode& node : stage.expr.nodes) {
            if (node.op == ExprOp::STRIDED_VIEW_BACKWARD) {
                ++scatters;
            } else if (!isDirectKernelEpilogueOp(node.op)) {
                return false;
            }
        }
        return scatters == 0 || fp8BlockStoreWindowsOf(stage.expr, stage.outputs.at(0).local_node_idx).size() == scatters;
    };

    std::vector<bool> removed(stages.size(), false);
    for (size_t s = 0; s < stages.size(); ++s) {
        PhysicalExecutionStage& store = stages[s];
        if (store.kind != PhysicalExecutionStage::Kind::Fp8BlockStore || store.input_value_ids.size() != 1 || store.outputs.empty()) {
            continue;
        }
        bool marked = true;
        for (const CompiledStageOutput& output : store.outputs) {
            const ExprNode& route = store.expr.nodes.at(output.local_node_idx);
            marked = marked && isFp8BlockRouteOp(route.op) && route.fp8_block_fuse_producer;
        }
        const uint32_t matrix_id = store.input_value_ids[0];
        const auto made = producer.find(matrix_id);
        if (!marked || aliased.contains(matrix_id) || made == producer.end() || made->second >= s || removed[made->second]) {
            continue;
        }
        const size_t f = made->second;
        PhysicalExecutionStage& fused = stages[f];
        if (fused.kind != PhysicalExecutionStage::Kind::FusedKernel || fused.outputs.size() != 1 ||
            fused.outputs[0].local_node_idx >= fused.expr.nodes.size() ||
            fused.outputs[0].materialized_layout != MaterializedTensorLayout::RowMajor || !pointwise(fused)) {
            continue;
        }

        PhysicalExecutionStage merged{
            .kind = PhysicalExecutionStage::Kind::Fp8BlockStore,
            .expr = fused.expr,
            .input_value_ids = fused.input_value_ids,
            .outputs = {},
        };
        const uint32_t matrix_local = fused.outputs[0].local_node_idx;
        for (const CompiledStageOutput& output : store.outputs) {
            ExprNode route = store.expr.nodes.at(output.local_node_idx);
            route.lhs = matrix_local;
            merged.expr.nodes.push_back(std::move(route));
            CompiledStageOutput routed = output;
            routed.local_node_idx = static_cast<uint32_t>(merged.expr.nodes.size() - 1);
            merged.outputs.push_back(std::move(routed));
        }
        merged.expr.output_node = merged.outputs.front().local_node_idx;
        if (uses.at(matrix_id) > 1 || plan_outputs.contains(matrix_id)) {
            merged.outputs.push_back(fused.outputs[0]);  // the matrix itself, for its other readers or as a plan output
        }
        stages[f] = std::move(merged);
        removed[s] = true;
    }
    std::vector<PhysicalExecutionStage> kept_stages;
    kept_stages.reserve(stages.size());
    for (size_t i = 0; i < stages.size(); ++i) {
        if (!removed[i]) kept_stages.push_back(std::move(stages[i]));
    }
    stages = std::move(kept_stages);
}

// An FP8 block store of a norm's rows along rows alone (the copy an FP8 GEMM's forward reads, and its scales), with
// nothing in front of the routes, is done by the norm: its kernel writes the copy and the scales
// (NormForwardFp8RowsKernel), and the rows themselves only where another stage reads them or they are a plan output.
// Dense norms of rows of the norm's input type that the kernel takes (normForwardFp8RowsCovers), and a norm whose rows have
// no alias. THOR_NORM_FP8_ROWS=0 leaves every store its own stage.
static void fuseFp8BlockStoresIntoNorms(PlannedExecution& planned) {
    if (const char* setting = std::getenv("THOR_NORM_FP8_ROWS"); setting != nullptr && std::string(setting) == "0") return;
    std::vector<PhysicalExecutionStage>& stages = planned.stages;
    std::unordered_map<uint32_t, uint32_t> uses;
    for (const PhysicalExecutionStage& stage : stages) {
        for (const uint32_t value_id : stage.input_value_ids) ++uses[value_id];
    }
    std::unordered_set<uint32_t> plan_outputs;
    for (const CompiledStageOutput& output : planned.final_outputs) plan_outputs.insert(output.value_id);
    std::unordered_set<uint32_t> aliased;
    for (const CompiledValueAlias& alias : planned.value_aliases) {
        aliased.insert(alias.value_id);
        aliased.insert(alias.source_value_id);
    }
    std::unordered_map<uint32_t, size_t> producer;
    for (size_t i = 0; i < stages.size(); ++i) {
        for (const CompiledStageOutput& output : stages[i].outputs) producer[output.value_id] = i;
    }
    // The features of a dense norm stage of one output whose rows the kernel writes as an FP8 copy; 0 for any other stage.
    const auto normFeatures = [](const PhysicalExecutionStage& stage) -> uint64_t {
        if ((stage.kind != PhysicalExecutionStage::Kind::RmsNorm && stage.kind != PhysicalExecutionStage::Kind::LayerNorm) || stage.outputs.size() != 1 ||
            stage.expr.output_node >= stage.expr.nodes.size() || stage.outputs[0].local_node_idx != stage.expr.output_node ||
            stage.outputs[0].materialized_layout != MaterializedTensorLayout::RowMajor) {
            return 0;
        }
        const ExprNode& norm = stage.expr.nodes[stage.expr.output_node];
        const bool rms = stage.kind == PhysicalExecutionStage::Kind::RmsNorm;
        if (rms ? !isRmsNormOp(norm.op) || norm.rms_norm_packed_row_capacity != 0 : !isLayerNormOp(norm.op) || norm.layer_norm_packed_row_capacity != 0) return 0;
        if (norm.lhs >= stage.expr.nodes.size() || !stage.expr.nodes[norm.lhs].input_tensor_dtype.has_value() || !norm.output_dtype.has_value() ||
            stage.expr.nodes[norm.lhs].input_tensor_dtype != norm.output_dtype) {
            return 0;
        }
        const uint64_t features = rms ? norm.rms_norm_normalized_feature_count : norm.layer_norm_normalized_feature_count;
        return normForwardFp8RowsCovers(norm.output_dtype.value(), features) ? features : 0;
    };

    std::vector<bool> removed(stages.size(), false);
    for (size_t s = 0; s < stages.size(); ++s) {
        const PhysicalExecutionStage& store = stages[s];
        if (store.kind != PhysicalExecutionStage::Kind::Fp8BlockStore || store.input_value_ids.size() != 1 || store.outputs.size() != 2) continue;
        // The store of its one input as it is: an INPUT node and the two routes along rows.
        bool plain = true, copy = false, scales = false;
        for (const CompiledStageOutput& output : store.outputs) {
            const ExprNode& route = store.expr.nodes.at(output.local_node_idx);
            // (The norm writes FP8 rows: a tensor-scaled FP16 copy stays its own store's.)
            plain = plain && !isFp16TensorRoute(route) && route.lhs < store.expr.nodes.size() && store.expr.nodes[route.lhs].op == ExprOp::INPUT;
            copy = copy || route.op == ExprOp::FP8_BLOCKS_ALONG_ROWS;
            scales = scales || route.op == ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS;
        }
        for (const ExprNode& node : store.expr.nodes) plain = plain && (node.op == ExprOp::INPUT || isFp8BlockRouteOp(node.op));
        const uint32_t rows_id = store.input_value_ids[0];
        const auto made = producer.find(rows_id);
        if (!plain || !copy || !scales || aliased.contains(rows_id) || made == producer.end() || made->second >= s || removed[made->second] ||
            normFeatures(stages[made->second]) == 0) {
            continue;
        }
        PhysicalExecutionStage& norm = stages[made->second];
        PhysicalExecutionStage merged{.kind = norm.kind, .expr = norm.expr, .input_value_ids = norm.input_value_ids, .outputs = {}};
        for (const CompiledStageOutput& output : store.outputs) {
            ExprNode route = store.expr.nodes.at(output.local_node_idx);
            route.lhs = norm.expr.output_node;
            merged.expr.nodes.push_back(std::move(route));
            CompiledStageOutput routed = output;
            routed.local_node_idx = static_cast<uint32_t>(merged.expr.nodes.size() - 1);
            merged.outputs.push_back(std::move(routed));
        }
        if (uses.at(rows_id) > 1 || plan_outputs.contains(rows_id)) {
            merged.outputs.push_back(norm.outputs[0]);  // the rows, for their other readers or as a plan output
        }
        norm = std::move(merged);
        removed[s] = true;
    }
    std::vector<PhysicalExecutionStage> kept_stages;
    kept_stages.reserve(stages.size());
    for (size_t i = 0; i < stages.size(); ++i) {
        if (!removed[i]) kept_stages.push_back(std::move(stages[i]));
    }
    stages = std::move(kept_stages);
}

static void fuseMixConv1dStages(PlannedExecution& planned, uint32_t root_input_count) {
    std::vector<PhysicalExecutionStage>& stages = planned.stages;
    // How often each value is read, and what may not disappear into a stage: a plan output, or a value with an alias.
    std::unordered_map<uint32_t, uint32_t> uses;
    for (const PhysicalExecutionStage& stage : stages) {
        for (const uint32_t value_id : stage.input_value_ids) ++uses[value_id];
    }
    std::unordered_set<uint32_t> kept;
    for (const CompiledStageOutput& output : planned.final_outputs) kept.insert(output.value_id);
    for (const CompiledValueAlias& alias : planned.value_aliases) {
        kept.insert(alias.value_id);
        kept.insert(alias.source_value_id);
    }
    std::unordered_map<uint32_t, size_t> producer;
    for (size_t i = 0; i < stages.size(); ++i) {
        for (const CompiledStageOutput& output : stages[i].outputs) producer[output.value_id] = i;
    }
    const auto internal = [&](uint32_t value_id, uint32_t expected_uses) {
        const auto it = uses.find(value_id);
        return !kept.contains(value_id) && it != uses.end() && it->second == expected_uses;
    };
    const auto availableBefore = [&](uint32_t value_id, size_t stage_idx) {
        if (value_id < root_input_count) return true;
        const auto it = producer.find(value_id);
        return it != producer.end() && it->second < stage_idx;
    };

    std::vector<bool> removed(stages.size(), false);

    // Forward: X x W by column group into the planes, then their fold.
    for (size_t f = 0; f < stages.size(); ++f) {
        const PhysicalExecutionStage& fold_stage = stages[f];
        const ExprNode* fold = fusedStageRoot(fold_stage);
        if (removed[f] || fold_stage.kind != PhysicalExecutionStage::Kind::DirectConv1d || fold == nullptr || fold->op != ExprOp::DIRECT_CONV1D ||
            !fold->direct_conv1d_fold || fold->direct_conv1d_mix || fold_stage.outputs.size() != 1 ||
            fold->ragged_runtime_offsets_input_slot == UINT32_MAX || fold->aux >= fold_stage.expr.nodes.size()) {
            continue;
        }
        uint32_t planes_id = UINT32_MAX, fold_offsets_id = UINT32_MAX;
        const ExprNode* planes = fusedStageInput(fold_stage, fold->lhs, planes_id);
        const ExprNode* fold_offsets = fusedStageSlotInput(fold_stage, fold->ragged_runtime_offsets_input_slot, fold_offsets_id);
        const auto made = planes == nullptr ? producer.end() : producer.find(planes_id);
        if (planes == nullptr || fold_offsets == nullptr || made == producer.end() || removed[made->second] || !internal(planes_id, 1)) {
            continue;
        }
        const size_t g = made->second;
        const PhysicalExecutionStage& gemm_stage = stages[g];
        const ExprNode* gemm = plainPackedMatmul(gemm_stage);
        if (gemm == nullptr || g >= f || gemm->matmul_packed_row_binding != MatmulPackedRowBinding::RowsA || gemm->transpose_lhs ||
            gemm->transpose_rhs || gemm->matmul_column_groups != fold->ragged_conv1d_groups ||
            gemm->matmul_packed_row_capacity != fold->ragged_runtime_max_active_values) {
            continue;
        }
        uint32_t x_id = UINT32_MAX, filter_id = UINT32_MAX, gemm_offsets_id = UINT32_MAX;
        const ExprNode* x = fusedStageInput(gemm_stage, gemm->lhs, x_id);
        const ExprNode* filter = fusedStageInput(gemm_stage, gemm->rhs, filter_id);
        const ExprNode* gemm_offsets = fusedStageSlotInput(gemm_stage, gemm->ragged_runtime_offsets_input_slot, gemm_offsets_id);
        // One dtype for the values, the filter and the planes, as the chunks' GEMMs take them.
        if (x == nullptr || filter == nullptr || gemm_offsets == nullptr || gemm_offsets_id != fold_offsets_id ||
            x->input_tensor_dtype != filter->input_tensor_dtype || x->input_tensor_dtype != gemm->output_dtype ||
            planes->input_tensor_dtype != gemm->output_dtype) {
            continue;
        }
        const ExprNode& bias = fold_stage.expr.nodes[fold->aux];
        uint32_t bias_id = UINT32_MAX;
        const ExprNode* bias_input = bias.op == ExprOp::SCALAR_FP ? nullptr : fusedStageInput(fold_stage, fold->aux, bias_id);
        if (bias.op != ExprOp::SCALAR_FP && bias_input == nullptr) {
            continue;
        }

        // Local inputs as a convolution's: x (0), the filter (1), the bias when it is a tensor (2), then the offsets.
        PhysicalExpression stage_expr;
        std::vector<uint32_t> input_value_ids;
        ExprNode conv = *fold;
        conv.direct_conv1d_fold = false;
        conv.direct_conv1d_mix = true;
        conv.direct_conv1d_mix_gemm_compute_dtype = gemm->compute_dtype;
        conv.ragged_conv1d_input_channels = 0;
        conv.lhs = addFusedStageInput(stage_expr, input_value_ids, *x, x_id);
        conv.rhs = addFusedStageInput(stage_expr, input_value_ids, *filter, filter_id);
        if (bias_input != nullptr) conv.aux = addFusedStageInput(stage_expr, input_value_ids, *bias_input, bias_id);
        conv.ragged_runtime_offsets_input_slot = addFusedStageInput(stage_expr, input_value_ids, *fold_offsets, fold_offsets_id);
        if (bias_input == nullptr) conv.aux = addFusedStageScalar(stage_expr, bias);
        stage_expr.nodes.push_back(std::move(conv));
        stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

        PhysicalExecutionStage fused{
            .kind = PhysicalExecutionStage::Kind::DirectConv1d,
            .expr = std::move(stage_expr),
            .input_value_ids = std::move(input_value_ids),
            .outputs = fold_stage.outputs,
        };
        fused.outputs[0].local_node_idx = fused.expr.output_node;
        fused.parameter_fan_overrides = gemm_stage.parameter_fan_overrides;
        fused.parameter_fan_overrides.insert(fused.parameter_fan_overrides.end(), fold_stage.parameter_fan_overrides.begin(),
                                             fold_stage.parameter_fan_overrides.end());
        stages[f] = std::move(fused);
        removed[g] = true;
    }

    // Backward: the unfold of dY into the planes' gradient, then dX = dP x W^T and dW = X^T x dP by column group.
    for (size_t u = 0; u < stages.size(); ++u) {
        const PhysicalExecutionStage& unfold_stage = stages[u];
        if (removed[u] || unfold_stage.kind != PhysicalExecutionStage::Kind::DirectConv1dBackward || unfold_stage.outputs.empty() ||
            unfold_stage.outputs.size() > 2) {
            continue;
        }
        const CompiledStageOutput* planes_output = nullptr;
        const CompiledStageOutput* bias_output = nullptr;
        bool routes_ok = true;
        for (const CompiledStageOutput& output : unfold_stage.outputs) {
            if (output.local_node_idx >= unfold_stage.expr.nodes.size()) {
                routes_ok = false;
                break;
            }
            const ExprNode& route = unfold_stage.expr.nodes[output.local_node_idx];
            if (!route.direct_conv1d_fold || route.direct_conv1d_mix) routes_ok = false;
            if (route.op == ExprOp::DIRECT_CONV1D_BACKWARD_X && planes_output == nullptr) {
                planes_output = &output;
            } else if (route.op == ExprOp::DIRECT_CONV1D_BACKWARD_BIAS && bias_output == nullptr) {
                bias_output = &output;
            } else {
                routes_ok = false;
            }
        }
        // The planes' gradient is read by dX's GEMM, dW's or both, and by nothing else.
        if (!routes_ok || planes_output == nullptr || (!internal(planes_output->value_id, 1) && !internal(planes_output->value_id, 2))) {
            continue;
        }
        const ExprNode& planes_route = unfold_stage.expr.nodes[planes_output->local_node_idx];
        if (planes_route.ragged_runtime_offsets_input_slot == UINT32_MAX || planes_route.alpha_node >= unfold_stage.expr.nodes.size() ||
            !planes_route.output_dtype.has_value()) {
            continue;
        }
        uint32_t at_id = UINT32_MAX, dy_id = UINT32_MAX, offsets_id = UINT32_MAX, bias_id = UINT32_MAX;
        const ExprNode* at = fusedStageInput(unfold_stage, planes_route.lhs, at_id);
        const ExprNode* dy = fusedStageInput(unfold_stage, planes_route.aux, dy_id);
        const ExprNode* offsets = fusedStageSlotInput(unfold_stage, planes_route.ragged_runtime_offsets_input_slot, offsets_id);
        const ExprNode& bias = unfold_stage.expr.nodes[planes_route.alpha_node];
        const ExprNode* bias_input = bias.op == ExprOp::SCALAR_FP ? nullptr : fusedStageInput(unfold_stage, planes_route.alpha_node, bias_id);
        if (at == nullptr || dy == nullptr || offsets == nullptr || (bias.op != ExprOp::SCALAR_FP && bias_input == nullptr)) {
            continue;
        }

        // Its readers: dX's GEMM takes it as its packed lhs, dW's as its packed rhs. A backward may hold one of them
        // alone (a first layer has no dX; a layer whose filter is not trained no dW).
        size_t dx_idx = stages.size(), dw_idx = stages.size();
        bool readers_ok = true;
        uint32_t readers = 0;
        for (size_t i = 0; i < stages.size() && readers_ok; ++i) {
            if (removed[i] ||
                std::count(stages[i].input_value_ids.begin(), stages[i].input_value_ids.end(), planes_output->value_id) == 0) {
                continue;
            }
            ++readers;
            const ExprNode* gemm = plainPackedMatmul(stages[i]);
            uint32_t lhs_id = UINT32_MAX, rhs_id = UINT32_MAX, gemm_offsets_id = UINT32_MAX;
            if (gemm == nullptr || i <= u || fusedStageInput(stages[i], gemm->lhs, lhs_id) == nullptr ||
                fusedStageInput(stages[i], gemm->rhs, rhs_id) == nullptr ||
                fusedStageSlotInput(stages[i], gemm->ragged_runtime_offsets_input_slot, gemm_offsets_id) == nullptr ||
                gemm_offsets_id != offsets_id || gemm->matmul_column_groups != planes_route.ragged_conv1d_groups ||
                gemm->matmul_packed_row_capacity != planes_route.ragged_runtime_max_active_values) {
                readers_ok = false;
            } else if (gemm->matmul_packed_row_binding == MatmulPackedRowBinding::RowsA && !gemm->transpose_lhs && gemm->transpose_rhs &&
                       lhs_id == planes_output->value_id && rhs_id != planes_output->value_id && dx_idx == stages.size()) {
                dx_idx = i;
            } else if (gemm->matmul_packed_row_binding == MatmulPackedRowBinding::RowsAAndRowsB && gemm->transpose_lhs && !gemm->transpose_rhs &&
                       rhs_id == planes_output->value_id && lhs_id != planes_output->value_id && dw_idx == stages.size()) {
                dw_idx = i;
            } else {
                readers_ok = false;
            }
        }
        const bool has_dx = dx_idx != stages.size(), has_dw = dw_idx != stages.size();
        if (!readers_ok || readers == 0 || !internal(planes_output->value_id, readers) || (!has_dx && !has_dw)) {
            continue;
        }
        const PhysicalExecutionStage* dx_stage = has_dx ? &stages[dx_idx] : nullptr;
        const PhysicalExecutionStage* dw_stage = has_dw ? &stages[dw_idx] : nullptr;
        const ExprNode* dx_gemm = has_dx ? fusedStageRoot(*dx_stage) : nullptr;
        const ExprNode* dw_gemm = has_dw ? fusedStageRoot(*dw_stage) : nullptr;
        uint32_t filter_id = UINT32_MAX, x_id = UINT32_MAX;
        // dX reads the filter, dW reads x.
        const ExprNode* filter = has_dx ? fusedStageInput(*dx_stage, dx_gemm->rhs, filter_id) : nullptr;
        const ExprNode* x = has_dw ? fusedStageInput(*dw_stage, dw_gemm->lhs, x_id) : nullptr;
        // One dtype for x, the filter, the planes' gradient, dX and dW; one compute dtype for the GEMMs; and x and the
        // filter there before the unfold, where the joined stage runs.
        const std::optional<DataType> dtype = planes_route.output_dtype;
        if ((has_dx && (filter == nullptr || filter->input_tensor_dtype != dtype || dx_gemm->output_dtype != dtype || !availableBefore(filter_id, u))) ||
            (has_dw && (x == nullptr || x->input_tensor_dtype != dtype || dw_gemm->output_dtype != dtype || !availableBefore(x_id, u))) ||
            (has_dx && has_dw && dx_gemm->compute_dtype != dw_gemm->compute_dtype)) {
            continue;
        }

        // Local inputs: x (where dW is held), the filter (where dX is), dY, the bias when it is a tensor, what the
        // derivative is taken at, then the offsets. The operand a stage does not read is a scalar constant, as a
        // fold's filter is.
        PhysicalExpression stage_expr;
        std::vector<uint32_t> input_value_ids;
        ExprNode route = planes_route;
        route.direct_conv1d_fold = false;
        route.direct_conv1d_mix = true;
        route.direct_conv1d_mix_gemm_compute_dtype = has_dx ? dx_gemm->compute_dtype : dw_gemm->compute_dtype;
        route.ragged_conv1d_input_channels = 0;
        if (has_dw) route.lhs = addFusedStageInput(stage_expr, input_value_ids, *x, x_id);
        if (has_dx) route.rhs = addFusedStageInput(stage_expr, input_value_ids, *filter, filter_id);
        route.aux = addFusedStageInput(stage_expr, input_value_ids, *dy, dy_id);
        if (bias_input != nullptr) route.alpha_node = addFusedStageInput(stage_expr, input_value_ids, *bias_input, bias_id);
        route.beta_node = addFusedStageInput(stage_expr, input_value_ids, *at, at_id);
        route.ragged_runtime_offsets_input_slot = addFusedStageInput(stage_expr, input_value_ids, *offsets, offsets_id);
        if (bias_input == nullptr) route.alpha_node = addFusedStageScalar(stage_expr, bias);
        if (!has_dw || !has_dx) {
            ExprNode not_read;
            not_read.op = ExprOp::SCALAR_FP;
            not_read.scalar_fp = 0.0;
            stage_expr.nodes.push_back(std::move(not_read));
            (has_dw ? route.rhs : route.lhs) = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
        }

        std::vector<CompiledStageOutput> outputs;
        const auto addRoute = [&](ExprOp op, const std::optional<DataType>& output_dtype, const CompiledStageOutput& output) {
            ExprNode node = route;
            node.op = op;
            node.output_dtype = output_dtype;
            stage_expr.nodes.push_back(std::move(node));
            CompiledStageOutput fused_output = output;
            fused_output.local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
            outputs.push_back(std::move(fused_output));
        };
        if (has_dx) addRoute(ExprOp::DIRECT_CONV1D_BACKWARD_X, dx_gemm->output_dtype, dx_stage->outputs[0]);
        if (has_dw) addRoute(ExprOp::DIRECT_CONV1D_BACKWARD_FILTER, dw_gemm->output_dtype, dw_stage->outputs[0]);
        stage_expr.output_node = outputs.front().local_node_idx;
        if (bias_output != nullptr) {
            addRoute(ExprOp::DIRECT_CONV1D_BACKWARD_BIAS, unfold_stage.expr.nodes[bias_output->local_node_idx].output_dtype, *bias_output);
        }

        PhysicalExecutionStage fused{
            .kind = PhysicalExecutionStage::Kind::DirectConv1dBackward,
            .expr = std::move(stage_expr),
            .input_value_ids = std::move(input_value_ids),
            .outputs = std::move(outputs),
        };
        for (const PhysicalExecutionStage* source : {&unfold_stage, dx_stage, dw_stage}) {
            if (source == nullptr) continue;
            fused.parameter_fan_overrides.insert(fused.parameter_fan_overrides.end(), source->parameter_fan_overrides.begin(),
                                                 source->parameter_fan_overrides.end());
        }
        stages[u] = std::move(fused);
        if (has_dx) removed[dx_idx] = true;
        if (has_dw) removed[dw_idx] = true;
    }

    std::vector<PhysicalExecutionStage> remaining;
    remaining.reserve(stages.size());
    for (size_t i = 0; i < stages.size(); ++i) {
        if (!removed[i]) remaining.push_back(std::move(stages[i]));
    }
    stages = std::move(remaining);
}

static bool regionContainsShapeOnlyOp(const PhysicalExpression& expr, const std::unordered_set<uint32_t>& region_nodes) {
    for (uint32_t node_idx : region_nodes) {
        if (node_idx >= expr.nodes.size()) {
            throw std::runtime_error("regionContainsShapeOnlyOp node index out of range.");
        }
        const ExprNode& node = expr.nodes[node_idx];
        if (node.op == ExprOp::RESHAPE || node.op == ExprOp::STRIDED_VIEW || node.op == ExprOp::UNSQUEEZE || node.op == ExprOp::SQUEEZE) {
            return true;
        }
    }
    return false;
}

static bool regionSupportsTiledTransposeMaterialization(const PhysicalExpression& expr, const std::unordered_set<uint32_t>& region_nodes) {
    if (region_nodes.empty()) {
        return false;
    }
    if (regionContainsShapeOnlyOp(expr, region_nodes)) {
        return false;
    }
    // Dropout's mask follows each element's index (DropOutMask.h), which the tiled transpose emitter does not carry,
    // and its emitters have no form for the index-aware ops; such a region materializes in its own layout and is
    // transposed after.
    for (uint32_t node_idx : region_nodes) {
        const ExprOp op = node_idx < expr.nodes.size() ? expr.nodes[node_idx].op : ExprOp::INPUT;
        if (op == ExprOp::DROPOUT || op == ExprOp::ROPE || op == ExprOp::TAKE_ALONG_AXIS || op == ExprOp::STRIDED_VIEW_BACKWARD) {
            return false;
        }
    }

    // The tiled transpose materializer evaluates the fused expression in the
    // producer's logical row-major index space and only changes the final store
    // pattern.  That is valid for ordinary flat elementwise regions with any
    // number of same-shaped tensor inputs: all tensor operands are still read at
    // the same logical flat index, and the computed scalar is staged through the
    // padded shared-memory tile before being written transposed.
    //
    // Broadcast / mixed-shape fused regions are accepted here too.  At stamp
    // time they are compiled through the specialized broadcast emitter, which
    // uses the pre-transpose logical output index space for input-offset math
    // and still stores through the tiled transposed materializer.
    return true;
}

// A node whose value is its operand's storage under other dimensions: a reshape, a strided view, and a squeeze or an
// unsqueeze, which drop or add extent-one axes and so never move a byte (a scalar literal's has no storage to share).
// Not a reshape of a view that is not dense (viewReadByReshape): its elements are not one after another in that storage.
static bool isStorageAliasNode(const PhysicalExpression& expr, uint32_t node_idx) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (node.op == ExprOp::RESHAPE) {
        return viewReadByReshape(expr, node_idx) == UINT32_MAX;
    }
    if (node.op == ExprOp::STRIDED_VIEW) {
        return true;
    }
    if ((node.op != ExprOp::SQUEEZE && node.op != ExprOp::UNSQUEEZE) || node.lhs >= expr.nodes.size()) {
        return false;
    }
    const ExprOp operand_op = expr.nodes[node.lhs].op;
    return operand_op != ExprOp::SCALAR_FP && operand_op != ExprOp::RUNTIME_SCALAR && operand_op != ExprOp::TENSOR_RUNTIME_SCALAR;
}

// A CAST to the storage dtype its operand is already materialized in: the operand's value, bit for bit (the operand's
// stage rounds the same region to the same dtype once). Only a computed operand qualifies: an input's tensor may be
// stored in another dtype than its node says (a synthetic upstream gradient bound to FP32, the reason
// materializeMatmulOperandCast exists), and a view, a broadcast or an extent marker is not a value of its own.
static bool isIdentityStorageCast(const PhysicalExpression& expr, const ExprNode& node) {
    if (node.op != ExprOp::CAST || node.lhs == UINT32_MAX || node.lhs >= expr.nodes.size()) {
        return false;
    }
    const ExprOp operand_op = expr.nodes[node.lhs].op;
    if (isInputOp(operand_op) || operand_op == ExprOp::SCALAR_FP || operand_op == ExprOp::FILL || operand_op == ExprOp::STRIDED_VIEW ||
        operand_op == ExprOp::RESHAPE || operand_op == ExprOp::TRANSPOSE || operand_op == ExprOp::UNSQUEEZE ||
        operand_op == ExprOp::SQUEEZE || operand_op == ExprOp::BROADCAST_TO || operand_op == ExprOp::RAGGED_VALUEWISE_EXTENT) {
        return false;
    }
    return materializedValueStorageDType(expr, node.lhs).value() == node.output_dtype.value();
}

static bool isHostExtentMetadataAlias(const ExprNode& node) {
    return node.op == ExprOp::RAGGED_VALUEWISE_EXTENT &&
           node.ragged_runtime_extent_source == RaggedRuntimeExtentSource::HOST_EXTENT;
}

// An extent marker that needs no launch: HOST_EXTENT ones, and a DEVICE_OFFSETS one directly over a ragged direct
// Conv1D's output or input gradient. Those stages write the active values of their packed output and nothing past them,
// which is all the marker's identity kernel would copy, so the marker reuses the stage's output.
// Likewise a DEVICE_OFFSETS marker directly over a packed-row matmul whose output rows are its packed rows (those of
// A): the marker's kernel would copy the active rows the matmul has just written. The matmul also writes zero rows up
// to its bucket, as it does behind a HOST_EXTENT marker; what lies past the active values is undefined either way.
// So too a DEVICE_OFFSETS marker directly over a ragged attention's output or gradient on its own side's partition (O
// and dQ on q's, dK and dV on kv's): cuDNN writes their active tokens through that partition.
// Only a marker that is itself a stage boundary is asked: one with valuewise work fused onto it runs in that kernel.
static bool isExtentMetadataAlias(const PhysicalExpression& expr, const ExprNode& node) {
    if (isHostExtentMetadataAlias(node)) {
        return true;
    }
    if (node.op != ExprOp::RAGGED_VALUEWISE_EXTENT || node.ragged_runtime_extent_source != RaggedRuntimeExtentSource::DEVICE_OFFSETS ||
        node.lhs == UINT32_MAX || node.lhs >= expr.nodes.size()) {
        return false;
    }
    const ExprNode& values = expr.nodes[node.lhs];
    if (values.op == ExprOp::DIRECT_CONV1D || values.op == ExprOp::DIRECT_CONV1D_BACKWARD_X) {
        return true;
    }
    const bool same_dtype = node.output_dtype.value() == values.output_dtype.value();
    if ((isAttentionForwardOp(values.op) || isAttentionBackwardOp(values.op)) && values.op != ExprOp::ATTENTION_BACKWARD_BIAS &&
        values.attention->use_ragged_offsets) {
        const bool key_value_side = values.op == ExprOp::ATTENTION_BACKWARD_K || values.op == ExprOp::ATTENTION_BACKWARD_V;
        const std::optional<uint32_t> side_slot = directInputSlot(
            expr, key_value_side ? values.attention_ragged_offset_kv_node : values.attention_ragged_offset_q_node);
        return same_dtype && side_slot.has_value() && side_slot == directInputSlot(expr, node.rhs);
    }
    return isMatmulOp(values.op) && values.matmul_packed_row_binding == MatmulPackedRowBinding::RowsA && !values.transpose_lhs &&
           values.matmul_packed_row_capacity != 0 && values.matmul_packed_row_capacity == node.ragged_runtime_max_active_values &&
           same_dtype;
}

static bool reshapeAliasPreservesDType(const PhysicalExpression& expr, uint32_t reshape_idx) {
    if (reshape_idx >= expr.nodes.size()) {
        throw std::runtime_error("reshapeAliasPreservesDType node index out of range.");
    }
    const ExprNode& reshape_node = expr.nodes[reshape_idx];
    if (!isStorageAliasNode(expr, reshape_idx)) {
        return false;
    }
    if (reshape_node.lhs == UINT32_MAX || reshape_node.lhs >= expr.nodes.size()) {
        throw std::runtime_error("Storage alias node is missing a valid source while checking dtype preservation.");
    }
    const ExprNode& source_node = expr.nodes[reshape_node.lhs];
    return reshape_node.output_dtype.value() == source_node.output_dtype.value();
}

// Ops whose node is an application, not a value: the ragged extent marker (it carries a partition), a custom CUDA
// kernel's output (its application is authored explicitly) and dropout (each application draws its own mask). Two such
// nodes are never merged, and neither are values that read them through different nodes.
static bool exprOpKeepsAuthoredIdentity(ExprOp op) {
    return op == ExprOp::RAGGED_VALUEWISE_EXTENT || op == ExprOp::CUDA_KERNEL_OUTPUT || op == ExprOp::DROPOUT;
}

// fn(reference) for every node reference of node (NodeReference and NodeReferenceList fields), unset ones skipped.
// fn takes the reference by reference where node is not const, so it can renumber it.
template <typename Node, typename Fn>
static void forEachSetNodeReference(Node& node, Fn&& fn) {
    forEachExprNodeField(node, [&](const ExprNodeFieldInfo& info, auto& field) {
        using Field = std::decay_t<decltype(field)>;
        if constexpr (std::is_same_v<Field, uint32_t>) {
            if (info.kind == ExprNodeFieldKind::NodeReference && field != UINT32_MAX) {
                fn(field);
            }
        } else if constexpr (std::is_same_v<Field, std::vector<uint32_t>>) {
            if (info.kind == ExprNodeFieldKind::NodeReferenceList) {
                for (auto& reference : field) {
                    if (reference != UINT32_MAX) {
                        fn(reference);
                    }
                }
            }
        }
    });
}

// The nodes reachable from the outputs (and the expression's output node).
static std::vector<uint8_t> nodesReachableFromOutputs(const PhysicalExpression& expr, const std::vector<NamedOutput>& outputs) {
    const uint32_t node_count = static_cast<uint32_t>(expr.nodes.size());
    std::vector<uint8_t> reached(node_count, 0);
    std::vector<uint32_t> pending;
    auto reach = [&](uint32_t idx) {
        if (idx < node_count && !reached[idx]) {
            reached[idx] = 1;
            pending.push_back(idx);
        }
    };
    for (const NamedOutput& output : outputs) {
        reach(output.node_idx);
    }
    reach(expr.output_node);
    while (!pending.empty()) {
        const uint32_t idx = pending.back();
        pending.pop_back();
        forEachSetNodeReference(expr.nodes[idx], [&](uint32_t reference) { reach(reference); });
    }
    return reached;
}

// After a rewrite renumbered readers: drop the nodes it left unread (reachable before, not now) and what only they read,
// so no dead node counts as a reader (computeNodeUseCounts). A node nothing reached before the rewrite stays as it was,
// with what it reads.
static void dropNodesNoLongerRead(PhysicalExpression& expr,
                                  std::vector<NamedOutput>& outputs,
                                  const std::vector<uint8_t>& reachable_before) {
    const uint32_t node_count = static_cast<uint32_t>(expr.nodes.size());
    std::vector<uint8_t> keep = nodesReachableFromOutputs(expr, outputs);
    for (uint32_t i = 0; i < node_count; ++i) {
        keep[i] = keep[i] || !reachable_before[i];
    }
    for (uint32_t i = node_count; i-- > 0;) {
        if (keep[i]) {
            forEachSetNodeReference(expr.nodes[i], [&](uint32_t reference) { keep[reference] = 1; });
        }
    }

    std::vector<uint32_t> new_index(node_count, UINT32_MAX);
    std::vector<ExprNode> kept;
    kept.reserve(node_count);
    for (uint32_t i = 0; i < node_count; ++i) {
        if (keep[i]) {
            new_index[i] = static_cast<uint32_t>(kept.size());
            kept.push_back(std::move(expr.nodes[i]));
        }
    }
    for (ExprNode& node : kept) {
        forEachSetNodeReference(node, [&](uint32_t& reference) { reference = new_index[reference]; });
    }
    for (NamedOutput& output : outputs) {
        output.node_idx = new_index[output.node_idx];
    }
    if (expr.output_node < node_count) {
        expr.output_node = new_index[expr.output_node];
    }
    expr.nodes = std::move(kept);
}

// A marker whose values reach, through reshapes that keep its rows, another marker of the same row partition: the inner
// marker adds nothing (the outer one already says only the partition's active rows are read), so the values are read past
// it. A ragged value's execution values carry their own marker (RaggedExpression::getValues), so a projection of them,
// marker(reshape(marker(O))) (Attention's output projection), otherwise made the reader of the outer marker read the
// inner one as a value of its own: a fused kernel copying O with its marker before the matmul, forward and backward.
// Only where the reshapes are read by nothing else, so every other reader of the chain keeps its marker.
static void readPastRedundantInnerRaggedExtents(PhysicalExpression& expr, std::vector<NamedOutput>& outputs) {
    const uint32_t node_count = static_cast<uint32_t>(expr.nodes.size());
    std::vector<uint32_t> readers(node_count, 0);
    for (const ExprNode& node : expr.nodes) {
        forEachSetNodeReference(node, [&](uint32_t reference) {
            if (reference < node_count) {
                ++readers[reference];
            }
        });
    }
    for (const NamedOutput& output : outputs) {
        if (output.node_idx < node_count) {
            ++readers[output.node_idx];
        }
    }
    auto dtypeOf = [&](uint32_t idx) { return expr.nodes[idx].output_dtype; };
    auto sameDType = [&](uint32_t a, uint32_t b) {
        const std::optional<DataType> da = dtypeOf(a);
        const std::optional<DataType> db = dtypeOf(b);
        return !da.has_value() || !db.has_value() || da.value() == db.value();
    };
    auto samePartition = [&](const ExprNode& outer, const ExprNode& inner) {
        if (outer.rhs >= node_count || inner.rhs >= node_count) {
            return false;
        }
        const ExprNode& outer_offsets = expr.nodes[outer.rhs];
        const ExprNode& inner_offsets = expr.nodes[inner.rhs];
        const bool same_offsets = outer.rhs == inner.rhs || (outer_offsets.op == ExprOp::INPUT && inner_offsets.op == ExprOp::INPUT &&
                                                             outer_offsets.input_slot == inner_offsets.input_slot);
        return same_offsets && outer.ragged_runtime_batch_size == inner.ragged_runtime_batch_size &&
               outer.ragged_runtime_max_active_values == inner.ragged_runtime_max_active_values &&
               outer.ragged_runtime_extent_source == inner.ragged_runtime_extent_source;
    };

    std::vector<uint8_t> reachable_before;
    bool changed = false;
    for (uint32_t i = 0; i < node_count; ++i) {
        const ExprNode& outer = expr.nodes[i];
        if (outer.op != ExprOp::RAGGED_VALUEWISE_EXTENT || outer.lhs >= node_count) {
            continue;
        }
        // The node whose lhs is rewritten: the outer marker, or the last reshape of the chain.
        uint32_t holder = i;
        uint32_t current = outer.lhs;
        while (current < node_count) {
            const ExprNode& node = expr.nodes[current];
            const bool row_preserving_reshape = node.op == ExprOp::RESHAPE && node.lhs < node_count && !node.reshape_dims.empty() &&
                                                node.reshape_dims.front() == outer.ragged_runtime_max_active_values &&
                                                sameDType(current, node.lhs) && readers[current] == 1;
            if (!row_preserving_reshape) {
                break;
            }
            holder = current;
            current = node.lhs;
        }
        if (current >= node_count) {
            continue;
        }
        const ExprNode& inner = expr.nodes[current];
        if (inner.op != ExprOp::RAGGED_VALUEWISE_EXTENT || inner.lhs >= node_count || !samePartition(outer, inner) ||
            !sameDType(current, inner.lhs)) {
            continue;
        }
        if (!changed) {
            reachable_before = nodesReachableFromOutputs(expr, outputs);
        }
        expr.nodes[holder].lhs = inner.lhs;
        changed = true;
    }
    if (changed) {
        dropNodesNoLongerRead(expr, outputs, reachable_before);
    }
}

// A convolution whose value is computed another way (convolutionForwardValueNode: a direct N-d convolution's by cuDNN's convolution
// with the bias and the epilogue after it, the library's rank 3 convolution's by its backward-data pass on the filter the other way
// round, a transposed convolution's by a GEMM and a permutation) has no stage: whatever reads it (an operation, a plan output, a
// retained forward value its gradient routes take the epilogue's derivative at) reads that expression. So a value that ends in
// pointwise work is computed in its reader's kernel. (Through patch 2602 it was always a value of its own: a permutation and the
// bias after it would have been two launches.) The two are one value, so one dtype.
static void readConvolutionsAtTheirForwardValues(PhysicalExpression& expr, std::vector<NamedOutput>& outputs) {
    const uint32_t node_count = static_cast<uint32_t>(expr.nodes.size());
    std::vector<uint32_t> read_at(node_count);
    bool any = false;
    for (uint32_t i = 0; i < node_count; ++i) {
        read_at[i] = i;
        const uint32_t forward = convolutionForwardValueNode(expr.nodes[i]);
        if (forward == UINT32_MAX) {
            continue;
        }
        if (forward >= i) {
            throw std::runtime_error("A convolution's forward value does not come before it.");
        }
        const DataType forward_dtype = materializedValueStorageDType(expr, forward).value();
        const DataType convolution_dtype = expr.nodes[i].output_dtype.value();
        if (forward_dtype != convolution_dtype) {
            throw std::runtime_error("A convolution's forward value is " + TensorDescriptor::getElementTypeName(forward_dtype) +
                                     ", not the convolution's " + TensorDescriptor::getElementTypeName(convolution_dtype) + ".");
        }
        read_at[i] = read_at[forward];  // which may be such a convolution itself
        any = true;
    }
    if (!any) {
        return;
    }
    const std::vector<uint8_t> reachable_before = nodesReachableFromOutputs(expr, outputs);
    for (ExprNode& node : expr.nodes) {
        forEachSetNodeReference(node, [&](uint32_t& reference) { reference = read_at[reference]; });
    }
    for (NamedOutput& output : outputs) {
        output.node_idx = read_at[output.node_idx];
    }
    if (expr.output_node < node_count) {
        expr.output_node = read_at[expr.output_node];
    }
    dropNodesNoLongerRead(expr, outputs, reachable_before);
}

// One value for every set of identical ones that would each cost work of their own: a stage-boundary op (each node of
// one runs its own stage), a requested output and an operand of a stage-boundary op (each is written to memory). Two
// nodes are identical when their op and every field match and their operands are identical (structurally: the
// operands need not be one node, so reduce_sum(x * 2) authored twice is one reduction). Input leaves of one slot are
// merged too. The planner otherwise gives each node a value id of its own, and stage-local CSE merges only within a
// fused stage; it still merges the fused arithmetic that never leaves a stage, and counts each authored operation
// there (logical FLOPs), so those nodes are only compared here, not merged. Owner (2026-12-18): physical node identity
// is not runtime value identity; Thor runs identical work once. A no-op unless every node's operands come before it.
static void mergeIdenticalPlanValues(PhysicalExpression& expr, std::vector<NamedOutput>& outputs) {
    const uint32_t node_count = static_cast<uint32_t>(expr.nodes.size());
    for (uint32_t i = 0; i < node_count; ++i) {
        bool topological = true;
        forEachSetNodeReference(expr.nodes[i], [&](uint32_t reference) { topological = topological && reference < i; });
        if (!topological) {
            return;
        }
    }

    // The nodes whose duplicates cost a stage or a write.
    std::vector<uint8_t> mergeable(node_count, 0);
    for (const NamedOutput& output : outputs) {
        mergeable[output.node_idx] = 1;
    }
    for (uint32_t i = 0; i < node_count; ++i) {
        const ExprNode& node = expr.nodes[i];
        if (exprOpKeepsAuthoredIdentity(node.op)) {
            continue;
        }
        if (isInputOp(node.op)) {
            mergeable[i] = 1;
        }
        if (isExpressionCompilerStageBoundaryOp(node.op)) {
            mergeable[i] = 1;
            forEachSetNodeReference(node, [&](uint32_t reference) { mergeable[reference] = 1; });
        }
    }

    // Value classes in node order: a node's key is the node with its operands renumbered to their classes' first nodes.
    // A mergeable node is redirected to the first mergeable node of its class.
    struct ValueClass {
        uint32_t first;
        uint32_t first_mergeable;
    };
    std::vector<ValueClass> classes;
    std::vector<ExprNode> class_keys;
    std::unordered_map<size_t, std::vector<uint32_t>> classes_by_hash;
    std::vector<uint32_t> class_first(node_count);
    std::vector<uint32_t> redirect(node_count);
    bool merged_any = false;
    for (uint32_t i = 0; i < node_count; ++i) {
        class_first[i] = i;
        redirect[i] = i;
        const ExprNode& node = expr.nodes[i];
        if (exprOpKeepsAuthoredIdentity(node.op)) {
            continue;
        }
        ExprNode key = node;
        forEachSetNodeReference(key, [&](uint32_t& reference) { reference = class_first[reference]; });
        if (isCommutativeOp(key.op) && Expression::isBinaryOp(key.op) && key.lhs > key.rhs) {
            std::swap(key.lhs, key.rhs);
        }
        std::vector<uint32_t>& bucket = classes_by_hash[exprNodeFieldsHash(key)];
        uint32_t match = UINT32_MAX;
        for (uint32_t class_idx : bucket) {
            if (exprNodeFieldsEqual(class_keys[class_idx], key)) {
                match = class_idx;
                break;
            }
        }
        if (match == UINT32_MAX) {
            bucket.push_back(static_cast<uint32_t>(classes.size()));
            classes.push_back(ValueClass{i, mergeable[i] ? i : UINT32_MAX});
            class_keys.push_back(std::move(key));
            continue;
        }
        ValueClass& value_class = classes[match];
        class_first[i] = value_class.first;
        if (!mergeable[i]) {
            continue;
        }
        if (value_class.first_mergeable == UINT32_MAX) {
            value_class.first_mergeable = i;
        } else {
            redirect[i] = value_class.first_mergeable;
            merged_any = true;
        }
    }
    if (!merged_any) {
        return;
    }

    const std::vector<uint8_t> reachable_before = nodesReachableFromOutputs(expr, outputs);

    // Every reader of a duplicate reads its class's node. (A redirect target is never redirected itself.)
    for (ExprNode& node : expr.nodes) {
        forEachSetNodeReference(node, [&](uint32_t& reference) { reference = redirect[reference]; });
    }
    for (NamedOutput& output : outputs) {
        output.node_idx = redirect[output.node_idx];
    }
    if (expr.output_node < node_count) {
        expr.output_node = redirect[expr.output_node];
    }
    dropNodesNoLongerRead(expr, outputs, reachable_before);
}

static std::vector<uint32_t> computeNodeUseCounts(const PhysicalExpression& expr, const std::vector<NamedOutput>& outputs) {
    std::vector<uint32_t> use_counts(expr.nodes.size(), 0);
    auto bump = [&](uint32_t idx) {
        if (idx != UINT32_MAX && idx < use_counts.size()) {
            ++use_counts[idx];
        }
    };
    // Every reader counts: in-place RoPE overwrites a projection only when its reshape is the projection's one reader
    // and RoPE the reshape's. A requested output reads its node too (retained forward values are requested outputs).
    for (const ExprNode& node : expr.nodes) {
        forEachNodeOperand(node, bump);
    }
    for (const NamedOutput& output : outputs) {
        bump(output.node_idx);
    }
    return use_counts;
}

struct InPlaceRopeMaterializationCandidate {
    uint32_t rope_root = UINT32_MAX;
    uint32_t source_node = UINT32_MAX;
    std::vector<uint64_t> logical_dims;
};

static std::optional<InPlaceRopeMaterializationCandidate> classifySplitProjectionInPlaceRopeCandidate(
    const PhysicalExpression& expr, uint32_t rope_root, const std::vector<uint32_t>& node_use_counts) {
    if (rope_root >= expr.nodes.size()) {
        return std::nullopt;
    }
    const ExprNode& rope = expr.nodes.at(rope_root);
    if (rope.op != ExprOp::ROPE || rope.lhs == UINT32_MAX || rope.lhs >= expr.nodes.size()) {
        return std::nullopt;
    }
    if (!rope.rope->allow_in_place_materialization || rope.rope_effective_sequence_length_node != UINT32_MAX ||
        rope.rope_position_ids_node != UINT32_MAX) {
        return std::nullopt;
    }
    const ExprNode& reshape = expr.nodes.at(rope.lhs);
    if (reshape.op != ExprOp::RESHAPE || reshape.lhs == UINT32_MAX || reshape.lhs >= expr.nodes.size()) {
        return std::nullopt;
    }
    if (!reshapeAliasPreservesDType(expr, rope.lhs) || !inPlaceRopeSupports(*rope.rope, reshape.reshape_dims)) {
        return std::nullopt;
    }
    if (node_use_counts.at(rope.lhs) != 1) {
        return std::nullopt;
    }
    const ExprNode& source = expr.nodes.at(reshape.lhs);
    if (!isMatmulOp(source.op) || source.output_dtype.value() != rope.output_dtype.value()) {
        return std::nullopt;
    }
    // This optimization mutates the projection output in-place. Only use it for private split-Q/K projection
    // materializations whose dense reshape is the sole consumer. Bias/GEMM projections and strided views intentionally
    // fall back to the normal out-of-place grouped RoPE path.
    if (source.op != ExprOp::MATMUL || node_use_counts.at(reshape.lhs) != 1) {
        return std::nullopt;
    }
    return InPlaceRopeMaterializationCandidate{.rope_root = rope_root, .source_node = reshape.lhs, .logical_dims = reshape.reshape_dims};
}

static bool sameRopeOptionsForInPlaceGrouping(const PhysicalExpression& expr,
                                              const std::vector<InPlaceRopeMaterializationCandidate>& candidates) {
    if (candidates.empty()) {
        return false;
    }
    // One kernel launch rotates every tensor of the group with one set of attributes.
    const RopeAttributes& first = *expr.nodes.at(candidates.front().rope_root).rope;
    for (const InPlaceRopeMaterializationCandidate& candidate : candidates) {
        if (!(*expr.nodes.at(candidate.rope_root).rope == first)) {
            return false;
        }
    }
    return true;
}

static PhysicalExecutionStage buildInPlaceRopeStage(const PhysicalExpression& expr,
                                                    const std::vector<InPlaceRopeMaterializationCandidate>& candidates,
                                                    const std::unordered_map<uint32_t, uint32_t>& node_output_value_id,
                                                    const std::unordered_map<uint32_t, uint32_t>& rope_output_value_ids) {
    if (candidates.empty()) {
        throw std::runtime_error("buildInPlaceRopeStage requires at least one candidate.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    std::vector<CompiledStageOutput> stage_outputs;
    input_value_ids.reserve(candidates.size());
    stage_outputs.reserve(candidates.size());

    for (size_t i = 0; i < candidates.size(); ++i) {
        const InPlaceRopeMaterializationCandidate& candidate = candidates[i];
        auto value_it = node_output_value_id.find(candidate.source_node);
        if (value_it == node_output_value_id.end()) {
            throw std::runtime_error("In-place RoPE candidate source has not been materialized.");
        }
        input_value_ids.push_back(value_it->second);

        const ExprNode& source = expr.nodes.at(candidate.source_node);
        stage_expr.inputs.push_back(NamedInput{"__arg" + std::to_string(i), static_cast<uint32_t>(i), NamedInput::Kind::Tensor});

        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = static_cast<uint32_t>(i);
        input_node.input_tensor_dtype = source.output_dtype;
        input_node.output_dtype = source.output_dtype;
        input_node.compute_dtype = source.compute_dtype;
        const uint32_t input_local = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(input_node));

        ExprNode reshape_node;
        reshape_node.op = ExprOp::RESHAPE;
        reshape_node.lhs = input_local;
        reshape_node.reshape_dims = candidate.logical_dims;
        reshape_node.output_dtype = source.output_dtype;
        reshape_node.compute_dtype = source.compute_dtype;
        const uint32_t reshape_local = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(reshape_node));

        ExprNode rope_node = expr.nodes.at(candidate.rope_root);
        rope_node.lhs = reshape_local;
        const uint32_t rope_local = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(rope_node));

        auto out_it = rope_output_value_ids.find(candidate.rope_root);
        if (out_it == rope_output_value_ids.end()) {
            throw std::runtime_error("In-place RoPE candidate missing output value id.");
        }
        stage_outputs.push_back(CompiledStageOutput{.name = "", .local_node_idx = rope_local, .value_id = out_it->second});
    }

    stage_expr.output_node = stage_outputs.front().local_node_idx;
    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::InPlaceRope,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

static void lowerOutputStorageDTypes(PhysicalExpression& expr, std::vector<NamedOutput>& outputs) {
    std::map<std::pair<uint32_t, DataType>, uint32_t> lowered_casts;

    for (NamedOutput& output : outputs) {
        if (!output.materialization.storage_dtype.has_value()) {
            continue;
        }
        if (output.node_idx >= expr.nodes.size()) {
            throw std::runtime_error("PhysicalOutputs contains output node_idx out of range.");
        }

        const DataType requested_dtype = output.materialization.storage_dtype.value();
        if (materializedValueStorageDType(expr, output.node_idx).value() == requested_dtype) {
            continue;
        }

        const auto key = std::make_pair(output.node_idx, requested_dtype);
        auto existing = lowered_casts.find(key);
        if (existing != lowered_casts.end()) {
            output.node_idx = existing->second;
            continue;
        }

        ExprNode cast_node{};
        cast_node.op = ExprOp::CAST;
        cast_node.lhs = output.node_idx;
        cast_node.output_dtype = requested_dtype;
        cast_node.compute_dtype = requested_dtype;
        cast_node.backward_output_dtype = requested_dtype;
        cast_node.backward_compute_dtype = requested_dtype;
#ifdef THOR_DEBUG
        // Output-materialization casts are compiler-inserted wrappers around an
        // existing logical value. Preserve that value's provenance so the execution
        // counters do not relabel a backward/replay terminal cast as ordinary forward work.
        cast_node.execution_provenance = expr.nodes.at(output.node_idx).execution_provenance;
#endif
        const uint32_t cast_idx = static_cast<uint32_t>(expr.nodes.size());
        expr.nodes.push_back(std::move(cast_node));
        lowered_casts.emplace(key, cast_idx);
        output.node_idx = cast_idx;
    }
}

// The planner plans dtype-resolved expressions only: FusedEquation resolves every node's dtypes from the bound tensors
// (resolveOutputsDTypesInPlace) before it compiles, so every dtype decision here is made on real dtypes. An expression
// that reaches the planner unresolved is a caller error, not a case with a policy of its own.
static void requireResolvedDTypes(const PhysicalExpression& expr) {
    for (uint32_t node_idx = 0; node_idx < expr.nodes.size(); ++node_idx) {
        const ExprNode& node = expr.nodes[node_idx];
        const bool unresolved =
            !node.output_dtype.has_value() || !node.compute_dtype.has_value() || (isInputOp(node.op) && !node.input_tensor_dtype.has_value());
        if (unresolved) {
            throw std::runtime_error("The execution planner requires dtype-resolved outputs (resolveOutputsDTypesInPlace): node " +
                                     std::to_string(node_idx) + " (" + opName(node.op) + ") has no resolved dtype.");
        }
    }
}

namespace {

// Plans the physical stages of one PhysicalOutputs: which nodes become stages, in what order, under which value ids.
// One planner plans once: construct it, then call plan().
class ExecutionPlanner {
   public:
    explicit ExecutionPlanner(const PhysicalOutputs& outputs) {
        if (!outputs.expr) {
            throw std::runtime_error("Cannot split null PhysicalOutputs expression.");
        }
        if (outputs.outputs.empty()) {
            throw std::runtime_error("Cannot split empty PhysicalOutputs.");
        }

        expr = *outputs.expr;
        requested_outputs = outputs.outputs;
        if (expr.nodes.empty()) {
            throw std::runtime_error("Cannot split empty PhysicalExpression.");
        }

        for (const NamedOutput& output : requested_outputs) {
            if (output.node_idx >= expr.nodes.size()) {
                throw std::runtime_error("PhysicalOutputs contains output node_idx out of range.");
            }
        }
        requireResolvedDTypes(expr);
        readConvolutionsAtTheirForwardValues(expr, requested_outputs);
        lowerFp8BlockQuantization(expr, requested_outputs);
        lowerOutputStorageDTypes(expr, requested_outputs);
        readPastRedundantInnerRaggedExtents(expr, requested_outputs);
        mergeIdenticalPlanValues(expr, requested_outputs);
        validateRaggedRuntimeExtentConsumers(expr);

        node_use_counts = computeNodeUseCounts(expr, requested_outputs);

        next_value_id = expr.numInputs();

        for (const NamedOutput& output : requested_outputs) {
            final_output_name_by_node.emplace(output.node_idx, output.name);
            if (output.materialization.require_distinct_storage) {
                distinct_storage_nodes.insert(output.node_idx);
            }
        }

        auto builderOf = [&](PhysicalExecutionStage (*build)(const PhysicalExpression&,
                                                             uint32_t,
                                                             uint32_t,
                                                             const std::string&,
                                                             const std::unordered_map<uint32_t, uint32_t>&)) {
            return [&, build](uint32_t node_idx, uint32_t stage_out_id, const std::string& output_name) {
                return build(expr, node_idx, stage_out_id, output_name, node_output_value_id);
            };
        };
        boundary_stage_builders = std::vector<BoundaryStageBuilder>{
            {isReduceMinMaxBackwardOp, builderOf(buildReduceMinMaxBackwardStage)},
            {isScanMinMaxBackwardOp, builderOf(buildScanMinMaxBackwardStage)},
            {isSegmentedReduceOp, builderOf(buildSegmentedReductionStage)},
            {isSegmentedBroadcastOp, builderOf(buildSegmentedBroadcastStage)},
            {isScanOp, builderOf(buildScanStage)},
            {isSoftmaxOp, builderOf(buildSoftmaxStage)},
            {isRmsNormOp, builderOf(buildRmsNormStage)},
            {isDirectConv1dForwardOp, builderOf(buildDirectConv1dStage)},
            {isDirectConv1dBackwardOp, builderOf(buildDirectConv1dBackwardStage)},
            {isDirectConvNdForwardOp, builderOf(buildDirectConvNdStage)},
            {isDirectConvNdBackwardOp, builderOf(buildDirectConvNdBackwardStage)},
            {isLayerNormOp, builderOf(buildLayerNormStage)},
            {isLayerNormBackwardOp, builderOf(buildLayerNormBackwardStage)},
            {isRmsNormBackwardOp, builderOf(buildRmsNormBackwardStage)},
            {isEmbeddingLookupOp, builderOf(buildEmbeddingLookupStage)},
            {isAnyEinsumOp, builderOf(buildEinsumStage)},
            {isTakeAlongAxisBackwardOp, builderOf(buildTakeAlongAxisBackwardStage)},
            {isAnyPoolOp, builderOf(buildPoolingStage)},
            {isAnyUpsampleOp, builderOf(buildUpsamplingStage)},
            {isFp8BlockRouteOp, builderOf(buildFp8BlockStoreStage)},
            {isMatmulOp, builderOf(buildMatmulStage)},
            {isAttentionForwardOp, builderOf(buildAttentionStage)},
            {isAttentionBackwardOp, builderOf(buildAttentionBackwardStage)},
            {isConvolutionBackwardOp, builderOf(buildConvolutionBackwardStage)},
            {isConvolutionForwardOp, builderOf(buildConvolutionStage)},
        };
    }

    ExecutionPlanner(const ExecutionPlanner&) = delete;
    ExecutionPlanner& operator=(const ExecutionPlanner&) = delete;

    PlannedExecution plan() {
        for (const NamedOutput& named_output : requested_outputs) {
            emitBoundaryStage(named_output.node_idx, &named_output);
        }

        for (size_t i = 0; i < terminal_groups.size(); ++i) {
            if (!terminal_groups[i].has_value()) {
                continue;
            }
            materializeTerminalGroup(i);
        }

        mergeRouteStages(planned.stages, PhysicalExecutionStage::Kind::LayerNormBackward, layerNormBackwardMergeKey);
        mergeRouteStages(planned.stages, PhysicalExecutionStage::Kind::DirectConv1dBackward, directConv1dBackwardMergeKey);
        mergeRouteStages(planned.stages, PhysicalExecutionStage::Kind::DirectConvNdBackward, directConvNdBackwardMergeKey);
        mergeRouteStages(planned.stages, PhysicalExecutionStage::Kind::RmsNormBackward, rmsNormBackwardMergeKey);
        mergeRouteStages(planned.stages, PhysicalExecutionStage::Kind::AttentionBackward, attentionBackwardMergeKey);
        mergeRouteStages(planned.stages, PhysicalExecutionStage::Kind::Fp8BlockStore, fp8BlockStoreMergeKey);
        fuseMixConv1dStages(planned, expr.numInputs());
        fuseFp8BlockStoreProducers(planned);
        fuseFp8BlockStoresIntoNorms(planned);

        // Planner invariant: every staged input must be either a root input, an
        // alias of an already-available value, or an output of an earlier stage.
        // Enforce this at compile/planning time so an ordering bug cannot escape as
        // the much less actionable runtime error "Missing input value for staged
        // execution plan."
        std::unordered_set<uint32_t> available_value_ids;
        available_value_ids.reserve(expr.numInputs() + planned.value_aliases.size() + planned.stages.size() * 2u);
        for (uint32_t input_slot = 0; input_slot < expr.numInputs(); ++input_slot) {
            available_value_ids.insert(input_slot);
        }

        auto makeAvailableAliases = [&]() {
            bool changed = true;
            while (changed) {
                changed = false;
                for (const CompiledValueAlias& alias : planned.value_aliases) {
                    if (available_value_ids.contains(alias.value_id) || !available_value_ids.contains(alias.source_value_id)) {
                        continue;
                    }
                    available_value_ids.insert(alias.value_id);
                    changed = true;
                }
            }
        };

        makeAvailableAliases();
        for (size_t stage_idx = 0; stage_idx < planned.stages.size(); ++stage_idx) {
            const PhysicalExecutionStage& stage = planned.stages[stage_idx];
            makeAvailableAliases();
            for (uint32_t input_value_id : stage.input_value_ids) {
                if (!available_value_ids.contains(input_value_id)) {
                    throw std::runtime_error(
                        "Internal error: staged execution plan is not topologically ordered. stage_idx=" +
                        std::to_string(stage_idx) + " stage_kind=" + std::to_string(static_cast<int>(stage.kind)) +
                        " missing_value_id=" + std::to_string(input_value_id));
                }
            }
            for (const CompiledStageOutput& output : stage.outputs) {
                available_value_ids.insert(output.value_id);
            }
        }
        makeAvailableAliases();
        for (const CompiledStageOutput& output : planned.final_outputs) {
            if (!available_value_ids.contains(output.value_id)) {
                throw std::runtime_error(
                    "Internal error: staged execution plan final output is unavailable. output=" + output.name +
                    " value_id=" + std::to_string(output.value_id));
            }
        }

        return std::move(planned);
    }

   private:
    struct TerminalRaggedExtentKey {
        uint32_t partition_input_slot = UINT32_MAX;
        RaggedRuntimeExtentSource source = RaggedRuntimeExtentSource::DEVICE_OFFSETS;
        uint64_t batch_size = 0;
        uint64_t max_active_values = 0;
        uint64_t elements_per_value = 0;

        [[nodiscard]] bool operator==(const TerminalRaggedExtentKey& other) const {
            return partition_input_slot == other.partition_input_slot && source == other.source &&
                   batch_size == other.batch_size && max_active_values == other.max_active_values &&
                   elements_per_value == other.elements_per_value;
        }

        [[nodiscard]] bool operator<(const TerminalRaggedExtentKey& other) const {
            if (partition_input_slot != other.partition_input_slot) return partition_input_slot < other.partition_input_slot;
            if (source != other.source) return source < other.source;
            if (batch_size != other.batch_size) return batch_size < other.batch_size;
            if (max_active_values != other.max_active_values) return max_active_values < other.max_active_values;
            return elements_per_value < other.elements_per_value;
        }
    };

    // This signature is launch-domain compatibility metadata only. It may decide
    // whether distinct outputs can share one fused execution stage, but it never
    // defines authored/runtime value identity.
    using TerminalRaggedExtentSignature = std::set<TerminalRaggedExtentKey>;

    struct TerminalFusedGroup {
        std::unordered_set<uint32_t> region_nodes;
        std::unordered_set<uint32_t> dependency_value_ids;
        std::vector<RequestedStageOutput> outputs;
        TerminalRaggedExtentSignature ragged_extent_signature;
        bool emitted = false;
    };

    // The stage builder of each stage-boundary op, tested in this order: the first whose op test holds builds the stage.
    // An op none of them takes is a transpose (an internal error: it should have been lowered to a fused tiled-transpose
    // materialization) or a reduction.
    struct BoundaryStageBuilder {
        bool (*takes)(ExprOp);
        std::function<PhysicalExecutionStage(uint32_t node_idx, uint32_t stage_out_id, const std::string& output_name)> build;
    };

    TerminalRaggedExtentSignature terminalRaggedExtentSignature(const std::unordered_set<uint32_t>& region) {
        TerminalRaggedExtentSignature signature;
        for (uint32_t node_idx : region) {
            if (node_idx >= expr.nodes.size()) {
                throw std::runtime_error("Terminal ragged-extent region contains an out-of-range node.");
            }
            const ExprNode& node = expr.nodes[node_idx];
            if (node.op != ExprOp::RAGGED_VALUEWISE_EXTENT) {
                continue;
            }
            if (node.rhs == UINT32_MAX || node.rhs >= expr.nodes.size()) {
                throw std::runtime_error("Terminal ragged runtime extent is missing its partition input.");
            }
            const ExprNode& partition = expr.nodes[node.rhs];
            if (partition.op != ExprOp::INPUT) {
                throw std::runtime_error("Terminal ragged runtime extent partition carrier must be a direct input.");
            }
            signature.insert(TerminalRaggedExtentKey{
                .partition_input_slot = partition.input_slot,
                .source = node.ragged_runtime_extent_source,
                .batch_size = node.ragged_runtime_batch_size,
                .max_active_values = node.ragged_runtime_max_active_values,
                .elements_per_value = node.ragged_runtime_elements_per_value,
            });
        }
        return signature;
    }

    static bool terminalRaggedExtentsCompatible(const TerminalRaggedExtentSignature& lhs,
                                                const TerminalRaggedExtentSignature& rhs) {
        // A terminal fused group has one launch domain.  Do not treat the absence
        // of a root-level ragged marker as a wildcard: pointwise wrappers around a
        // ragged value can hide the marker below the terminal root.  Merging such a
        // region with a different row width is exactly how two otherwise-valid
        // terminal gradients can become one invalid mixed-width fused kernel.
        return lhs == rhs;
    }

    // Merge compatible work into one pending execution group while retaining one
    // RequestedStageOutput/value id for every distinct physical root.
    std::optional<size_t> mergeIntoPendingTerminalGroup(const std::unordered_set<uint32_t>& region,
                                                        const std::unordered_set<uint32_t>& dependency_value_ids,
                                                        const RequestedStageOutput& requested_output,
                                                        const TerminalRaggedExtentSignature& requested_ragged_extent_signature) {
        std::vector<size_t> overlapping_groups;
        for (size_t i = 0; i < terminal_groups.size(); ++i) {
            if (!terminal_groups[i].has_value() || terminal_groups[i]->emitted) {
                continue;
            }
            if (setsOverlap(terminal_groups[i]->dependency_value_ids, dependency_value_ids)) {
                overlapping_groups.push_back(i);
            }
        }

        auto target_it = std::find_if(overlapping_groups.begin(), overlapping_groups.end(), [&](size_t group_idx) {
            return terminal_groups[group_idx].has_value() &&
                   terminalRaggedExtentsCompatible(terminal_groups[group_idx]->ragged_extent_signature, requested_ragged_extent_signature);
        });
        if (target_it == overlapping_groups.end()) {
            return std::nullopt;
        }

        const size_t target = *target_it;
        TerminalFusedGroup& target_group = *terminal_groups[target];
        target_group.region_nodes.insert(region.begin(), region.end());
        target_group.dependency_value_ids.insert(dependency_value_ids.begin(), dependency_value_ids.end());
        target_group.outputs.push_back(requested_output);
        pending_terminal_root_to_group[requested_output.old_root_idx] = target;

        for (size_t src_idx : overlapping_groups) {
            if (src_idx == target || !terminal_groups[src_idx].has_value()) {
                continue;
            }

            TerminalFusedGroup& src_group = *terminal_groups[src_idx];
            if (!terminalRaggedExtentsCompatible(target_group.ragged_extent_signature, src_group.ragged_extent_signature)) {
                continue;
            }
            target_group.region_nodes.insert(src_group.region_nodes.begin(), src_group.region_nodes.end());
            target_group.dependency_value_ids.insert(src_group.dependency_value_ids.begin(), src_group.dependency_value_ids.end());
            target_group.outputs.insert(target_group.outputs.end(), src_group.outputs.begin(), src_group.outputs.end());

            for (const RequestedStageOutput& output : src_group.outputs) {
                pending_terminal_root_to_group[output.old_root_idx] = target;
            }

            terminal_groups[src_idx].reset();
        }

        return target;
    }

    // A further output of the value a pending terminal group computes at node_idx: one more stage output of the same node,
    // under a value id of its own, which the launch stores alongside the first. nullopt where no pending group roots
    // node_idx (the value is written by a launch already planned, or by a stage of another kind).
    std::optional<uint32_t> addStoreToPendingTerminalGroup(uint32_t node_idx, const std::string& name) {
        auto pending_it = pending_terminal_root_to_group.find(node_idx);
        if (pending_it == pending_terminal_root_to_group.end() || pending_it->second >= terminal_groups.size() ||
            !terminal_groups[pending_it->second].has_value() || terminal_groups[pending_it->second]->emitted) {
            return std::nullopt;
        }
        TerminalFusedGroup& group = *terminal_groups[pending_it->second];
        auto first_it = std::find_if(group.outputs.begin(), group.outputs.end(), [&](const RequestedStageOutput& output) {
            return output.old_root_idx == node_idx;
        });
        if (first_it == group.outputs.end()) {
            return std::nullopt;
        }
        RequestedStageOutput store = *first_it;
        store.name = name;
        store.value_id = next_value_id++;
        group.outputs.push_back(store);
        return store.value_id;
    }

    void materializeTerminalGroup(size_t group_idx) {
        if (group_idx >= terminal_groups.size() || !terminal_groups[group_idx].has_value()) {
            throw std::runtime_error("materializeTerminalGroup group_idx out of range or inactive.");
        }

        TerminalFusedGroup& group = *terminal_groups[group_idx];
        if (group.emitted) {
            return;
        }

        if (group.outputs.empty()) {
            throw std::runtime_error("materializeTerminalGroup found empty terminal group.");
        }

        planned.stages.push_back(buildFusedStage(expr, group.region_nodes, group.outputs, node_output_value_id));
        group.emitted = true;
    }

    uint32_t emitHostExtentMetadataAlias(uint32_t marker_idx) {
        auto existing_it = node_output_value_id.find(marker_idx);
        if (existing_it != node_output_value_id.end()) {
            return existing_it->second;
        }
        if (marker_idx >= expr.nodes.size()) {
            throw std::runtime_error("HOST_EXTENT metadata alias node index out of range.");
        }
        const ExprNode& marker = expr.nodes[marker_idx];
        if (!isExtentMetadataAlias(expr, marker)) {
            throw std::runtime_error("emitHostExtentMetadataAlias called on a marker that needs a launch.");
        }
        if (marker.lhs == UINT32_MAX || marker.lhs >= expr.nodes.size()) {
            throw std::runtime_error("HOST_EXTENT metadata alias is missing its values source.");
        }

        const ExprNode& source = expr.nodes[marker.lhs];
        uint32_t source_value_id = UINT32_MAX;
        if (source.op == ExprOp::INPUT && !inputRequiresMaterialization(source)) {
            source_value_id = source.input_slot;
        } else {
            emitForDependency(marker.lhs);
            auto source_it = node_output_value_id.find(marker.lhs);
            if (source_it == node_output_value_id.end()) {
                throw std::runtime_error("HOST_EXTENT metadata alias source was not materialized.");
            }
            source_value_id = source_it->second;
        }

        // HOST_EXTENT carries authoritative host partition metadata for host-dispatched
        // consumers. It has no device launch semantics and does not transform storage.
        // Reuse the values producer directly instead of emitting a full-capacity CUDA
        // identity kernel merely to preserve the logical row-partition annotation.
        node_output_value_id[marker_idx] = source_value_id;
        return source_value_id;
    }

    uint32_t emitStorageAlias(uint32_t reshape_idx, std::optional<uint32_t> forced_value_id) {
        auto existing_it = node_output_value_id.find(reshape_idx);
        if (existing_it != node_output_value_id.end()) {
            return existing_it->second;
        }
        if (reshape_idx >= expr.nodes.size()) {
            throw std::runtime_error("Reshape alias node index out of range.");
        }
        const ExprNode& reshape_node = expr.nodes[reshape_idx];
        if (!isStorageAliasNode(expr, reshape_idx)) {
            throw std::runtime_error("emitStorageAlias called on a non-alias node.");
        }
        if (!reshapeAliasPreservesDType(expr, reshape_idx)) {
            throw std::runtime_error("emitStorageAlias called on a reshape that requires dtype conversion.");
        }
        if (reshape_node.lhs == UINT32_MAX || reshape_node.lhs >= expr.nodes.size()) {
            throw std::runtime_error("Reshape alias node is missing a valid source.");
        }
        // A squeeze or an unsqueeze names axes, not dimensions: the stamp resolves them against its source's.
        const bool squeezes = reshape_node.op == ExprOp::SQUEEZE;
        const bool unsqueezes = reshape_node.op == ExprOp::UNSQUEEZE;
        const std::vector<uint64_t> alias_dims =
            squeezes || unsqueezes ? std::vector<uint64_t>{}
            : reshape_node.op == ExprOp::STRIDED_VIEW ? reshape_node.view_dims
                                                      : reshape_node.reshape_dims;
        if (alias_dims.empty() && !squeezes && !unsqueezes) {
            throw std::runtime_error("Storage alias node is missing output dimensions.");
        }
        std::vector<uint64_t> alias_strides;
        uint64_t alias_offset = 0;
        if (reshape_node.op == ExprOp::STRIDED_VIEW) {
            alias_strides = reshape_node.view_strides;
            alias_offset = reshape_node.view_element_offset;
            if (alias_strides.size() != alias_dims.size()) {
                throw std::runtime_error("Strided-view alias dimensions and strides must have the same rank.");
            }
        }

        const uint32_t source_node_idx = reshape_node.lhs;
        const ExprNode& source_node = expr.nodes[source_node_idx];
        uint32_t source_value_id = UINT32_MAX;
        if (isStorageAliasNode(expr, source_node_idx) && reshapeAliasPreservesDType(expr, source_node_idx)) {
            source_value_id = emitStorageAlias(source_node_idx, std::nullopt);
        } else if (source_node.op == ExprOp::INPUT && !inputRequiresMaterialization(source_node)) {
            source_value_id = source_node.input_slot;
        } else {
            emitForDependency(source_node_idx);
            auto source_it = node_output_value_id.find(source_node_idx);
            if (source_it == node_output_value_id.end()) {
                throw std::runtime_error("Failed to materialize source value for reshape alias.");
            }
            source_value_id = source_it->second;
        }

        const uint32_t alias_value_id = forced_value_id.has_value() ? forced_value_id.value() : next_value_id++;
        node_output_value_id[reshape_idx] = alias_value_id;
        planned.value_aliases.push_back(CompiledValueAlias{
            .value_id = alias_value_id,
            .source_value_id = source_value_id,
            .dimensions = alias_dims,
            .strides = std::move(alias_strides),
            .element_offset = alias_offset,
            .kind = squeezes     ? CompiledValueAlias::Kind::Squeeze
                    : unsqueezes ? CompiledValueAlias::Kind::Unsqueeze
                                 : CompiledValueAlias::Kind::Reshape,
            .axes = squeezes     ? reshape_node.squeeze_axes
                    : unsqueezes ? reshape_node.unsqueeze_axes
                                 : std::vector<uint64_t>{},
        });
        return alias_value_id;
    }

    // A transpose as a stage's output: the tiled transposed materializer, which computes the transpose's operand fused
    // with its own work and stores it transposed. An operand that is a stage boundary's value, or whose region the
    // materializer cannot compute (a shape-only op or dropout in it), is computed first, as its own value, and that
    // value is transposed.
    void emitTiledTransposeMaterializedStage(uint32_t transpose_idx, uint32_t output_value_id, const std::string& output_name) {
        if (transpose_idx >= expr.nodes.size() || !isTransposeOp(expr.nodes[transpose_idx].op)) {
            throw std::runtime_error("Transpose node index out of range while planning fused transposed materialization.");
        }
        const ExprNode& transpose_node = expr.nodes[transpose_idx];
        if (transpose_node.lhs == UINT32_MAX || transpose_node.lhs >= expr.nodes.size()) {
            throw std::runtime_error("Transpose node missing lhs while planning fused transposed materialization.");
        }

        const uint32_t materialized_parent_idx = transpose_node.lhs;
        auto transposeMaterializedParent = [&]() {
            emitForDependency(materialized_parent_idx);
            if (node_output_value_id.find(materialized_parent_idx) == node_output_value_id.end()) {
                throw std::runtime_error("Failed to materialize transpose parent boundary stage.");
            }
            node_output_value_id[transpose_idx] = output_value_id;
            planned.stages.push_back(buildInputTransposedMaterializationStage(expr,
                                                                              materialized_parent_idx,
                                                                              output_value_id,
                                                                              output_name,
                                                                              node_output_value_id,
                                                                              transpose_node.transpose_vector_as_row));
        };
        if (isExpressionCompilerStageBoundaryOp(expr.nodes[materialized_parent_idx].op)) {
            transposeMaterializedParent();
            return;
        }

        std::unordered_set<uint32_t> forced_transpose_boundaries;
        for (uint32_t logical_transpose_idx : collectReachableLogicalTransposeNodes(expr, materialized_parent_idx)) {
            forced_transpose_boundaries.insert(logical_transpose_idx);
        }
        std::unordered_set<uint32_t> region;
        collectFusableRegionStoppingAt(expr, materialized_parent_idx, forced_transpose_boundaries, region);
        if (!regionSupportsTiledTransposeMaterialization(expr, region)) {
            transposeMaterializedParent();
            return;
        }

        for (uint32_t forced_transpose_idx : forced_transpose_boundaries) {
            emitForDependency(forced_transpose_idx);
        }
        std::unordered_set<uint32_t> boundary_nodes;
        collectBoundaryDependencies(expr, region, boundary_nodes);
        for (uint32_t boundary_root : boundary_nodes) {
            emitForDependency(boundary_root);
        }

        node_output_value_id[transpose_idx] = output_value_id;
        std::vector<RequestedStageOutput> requested_outputs{RequestedStageOutput{
            .name = output_name,
            .old_root_idx = materialized_parent_idx,
            .value_id = output_value_id,
            .materialized_layout = MaterializedTensorLayout::Transposed,
            .transposed_vector_as_row = transpose_node.transpose_vector_as_row,
        }};
        planned.stages.push_back(buildFusedStage(expr, region, requested_outputs, node_output_value_id));
    }

    std::unordered_set<uint32_t> tryEmitGroupedRopeMaterialization(const std::vector<uint32_t>& roots) {
        std::vector<uint32_t> rope_roots;
        rope_roots.reserve(roots.size());
        for (uint32_t root_candidate : roots) {
            if (root_candidate == UINT32_MAX || root_candidate >= expr.nodes.size()) {
                continue;
            }
            if (node_output_value_id.find(root_candidate) != node_output_value_id.end()) {
                continue;
            }
            // q and k may be the same RoPE node (self-attention on one rotated tensor): it is materialized once.
            if (expr.nodes[root_candidate].op == ExprOp::ROPE &&
                std::find(rope_roots.begin(), rope_roots.end(), root_candidate) == rope_roots.end()) {
                rope_roots.push_back(root_candidate);
            }
        }
        if (rope_roots.size() < 2) {
            return {};
        }

        std::vector<InPlaceRopeMaterializationCandidate> in_place_candidates;
        in_place_candidates.reserve(rope_roots.size());
        bool all_in_place_candidates = true;
        for (uint32_t rope_root : rope_roots) {
            std::optional<InPlaceRopeMaterializationCandidate> candidate =
                classifySplitProjectionInPlaceRopeCandidate(expr, rope_root, node_use_counts);
            if (!candidate.has_value()) {
                all_in_place_candidates = false;
                break;
            }
            in_place_candidates.push_back(std::move(candidate.value()));
        }
        if (all_in_place_candidates && sameRopeOptionsForInPlaceGrouping(expr, in_place_candidates)) {
            for (const InPlaceRopeMaterializationCandidate& candidate : in_place_candidates) {
                emitForDependency(candidate.source_node);
            }

            std::unordered_map<uint32_t, uint32_t> rope_output_value_ids;
            std::unordered_set<uint32_t> emitted_roots;
            for (uint32_t rope_root : rope_roots) {
                if (node_output_value_id.find(rope_root) != node_output_value_id.end()) {
                    return {};
                }
                const uint32_t value_id = next_value_id++;
                node_output_value_id[rope_root] = value_id;
                rope_output_value_ids.emplace(rope_root, value_id);
                emitted_roots.insert(rope_root);
            }

            planned.stages.push_back(buildInPlaceRopeStage(expr, in_place_candidates, node_output_value_id, rope_output_value_ids));
            return emitted_roots;
        }

        std::unordered_set<uint32_t> merged_region;
        std::unordered_set<uint32_t> boundary_nodes;

        for (uint32_t rope_root : rope_roots) {
            if (node_output_value_id.find(rope_root) != node_output_value_id.end()) {
                return {};
            }

            std::unordered_set<uint32_t> region;
            collectFusableRegion(expr, rope_root, region);
            std::unordered_set<uint32_t> deps;
            collectBoundaryDependencies(expr, region, deps);

            for (uint32_t dep : deps) {
                if (dep >= expr.nodes.size()) {
                    throw std::runtime_error("Grouped RoPE dependency node index out of range.");
                }
                // Grouped RoPE materialization only covers dense Q/K producers. A STRIDED_VIEW dependency
                // keeps the ordinary path (attention rejects non-dense operands at stamp time anyway).
                if (expr.nodes[dep].op == ExprOp::STRIDED_VIEW) {
                    return {};
                }
            }

            merged_region.insert(region.begin(), region.end());
            boundary_nodes.insert(deps.begin(), deps.end());
        }

        for (uint32_t boundary_root : boundary_nodes) {
            emitForDependency(boundary_root);
        }

        std::vector<RequestedStageOutput> requested_outputs;
        requested_outputs.reserve(rope_roots.size());
        std::unordered_set<uint32_t> emitted_roots;
        for (uint32_t rope_root : rope_roots) {
            if (node_output_value_id.find(rope_root) != node_output_value_id.end()) {
                return {};
            }
            const uint32_t value_id = next_value_id++;
            node_output_value_id[rope_root] = value_id;
            requested_outputs.push_back(RequestedStageOutput{
                .name = "",
                .old_root_idx = rope_root,
                .value_id = value_id,
            });
            emitted_roots.insert(rope_root);
        }

        planned.stages.push_back(buildFusedStage(expr, merged_region, requested_outputs, node_output_value_id));
        return emitted_roots;
    }

    void emitCudaKernelStage(uint32_t root_idx) {
        if (root_idx >= expr.nodes.size()) {
            throw std::runtime_error("emitCudaKernelStage root index out of range.");
        }
        const ExprNode& root = expr.nodes[root_idx];
        if (root.op != ExprOp::CUDA_KERNEL_OUTPUT) {
            throw std::runtime_error("emitCudaKernelStage called on non-CUDA-kernel output node.");
        }

        const uint32_t spec_idx = root.cuda_kernel_spec_index;
        if (spec_idx >= expr.cuda_kernel_expressions.size() || !expr.cuda_kernel_expressions[spec_idx]) {
            throw std::runtime_error("emitCudaKernelStage references missing CUDA kernel spec.");
        }

        bool already_emitted = true;
        std::vector<uint32_t> kernel_output_nodes;
        for (uint32_t node_idx = 0; node_idx < expr.nodes.size(); ++node_idx) {
            const ExprNode& candidate = expr.nodes[node_idx];
            if (candidate.op == ExprOp::CUDA_KERNEL_OUTPUT && candidate.cuda_kernel_spec_index == spec_idx &&
                candidate.operand_list_nodes == root.operand_list_nodes) {
                kernel_output_nodes.push_back(node_idx);
                if (node_output_value_id.find(node_idx) == node_output_value_id.end()) {
                    already_emitted = false;
                }
            }
        }
        if (already_emitted) {
            return;
        }

        for (uint32_t input_node_idx : root.operand_list_nodes) {
            if (input_node_idx >= expr.nodes.size()) {
                throw std::runtime_error("CudaKernelExpression input dependency node index out of range.");
            }
            const ExprNode& parent = expr.nodes[input_node_idx];
            if ((!isInputOp(parent.op)) ||
                inputRequiresMaterialization(parent)) {
                emitForDependency(input_node_idx);
            }
        }

        std::sort(kernel_output_nodes.begin(), kernel_output_nodes.end(), [&](uint32_t a, uint32_t b) {
            return expr.nodes[a].cuda_kernel_output_index < expr.nodes[b].cuda_kernel_output_index;
        });

        std::vector<RequestedStageOutput> requested_outputs;
        requested_outputs.reserve(kernel_output_nodes.size());
        for (uint32_t node_idx : kernel_output_nodes) {
            uint32_t value_id;
            auto existing_it = node_output_value_id.find(node_idx);
            if (existing_it != node_output_value_id.end()) {
                value_id = existing_it->second;
            } else {
                value_id = next_value_id++;
                node_output_value_id[node_idx] = value_id;
            }
            auto final_name_it = final_output_name_by_node.find(node_idx);
            requested_outputs.push_back(RequestedStageOutput{
                .name = final_name_it == final_output_name_by_node.end() ? std::string{} : final_name_it->second,
                .old_root_idx = node_idx,
                .value_id = value_id,
            });
        }

        planned.stages.push_back(buildCudaKernelStage(expr, requested_outputs, node_output_value_id));
    }

    void addOrMergeTerminalGroup(std::unordered_set<uint32_t> region,
                                 std::unordered_set<uint32_t> dependency_value_ids,
                                 RequestedStageOutput requested_output,
                                 TerminalRaggedExtentSignature requested_ragged_extent_signature) {
        if (mergeIntoPendingTerminalGroup(region, dependency_value_ids, requested_output, requested_ragged_extent_signature).has_value()) {
            return;
        }

        TerminalFusedGroup new_group;
        new_group.region_nodes = std::move(region);
        new_group.dependency_value_ids = std::move(dependency_value_ids);
        new_group.outputs.push_back(requested_output);
        new_group.ragged_extent_signature = std::move(requested_ragged_extent_signature);

        const size_t new_idx = terminal_groups.size();
        terminal_groups.push_back(std::move(new_group));
        pending_terminal_root_to_group[requested_output.old_root_idx] = new_idx;
    }

    void emitForDependency(uint32_t root_idx) { emitBoundaryStage(root_idx, nullptr); }

    // Plans the stage that produces node_idx, after the stages it reads. `requested` is the requested output the node
    // is, or null when another stage reads the node; a requested output also gets its final-output record. The two
    // callers differ where noted: a requested output can pass an input straight through, expose a matmul bias gradient,
    // pair a scan only with a requested partner, and defer a plain fused region into a terminal group; a read node
    // materializes a pending terminal group it is already in and merges a plain region into a pending group at once.
    void emitBoundaryStage(uint32_t node_idx, const NamedOutput* requested) {
        const ExprNode& root = expr.nodes[node_idx];
        const std::string output_name = requested != nullptr ? requested->name : std::string();
        auto recordFinalOutput = [&](uint32_t value_id) {
            if (requested == nullptr) {
                return;
            }
            planned.final_outputs.push_back(CompiledStageOutput{
                .name = requested->name,
                .local_node_idx = UINT32_MAX,
                .value_id = value_id,
            });
        };

        if (requested == nullptr) {
            auto existing_value_it = node_output_value_id.find(node_idx);
            if (existing_value_it != node_output_value_id.end()) {
                // A terminal fused output receives its value id as soon as it is
                // registered so that overlapping terminal regions can merge.  That
                // does not mean the producer stage has been emitted yet.  If a
                // later stage-boundary output consumes that exact node, materialize
                // the pending terminal group before returning; otherwise the
                // consumer can be scheduled ahead of its producer and stamping the
                // execution plan will fail because the input value does not exist.
                auto pending_it = pending_terminal_root_to_group.find(node_idx);
                if (pending_it != pending_terminal_root_to_group.end()) {
                    materializeTerminalGroup(pending_it->second);
                }
                return;
            }
        } else {
            // A terminal output that is already a directly-available tensor input
            // does not need a fused copy stage or a new value id.  Reuse the root
            // input slot.  This is also important for multi-output autodiff graphs:
            // an upstream seed can be both a passthrough gradient output and the
            // input to a reduction for another gradient.  Assigning a deferred copy
            // value here would shadow the available root slot and let the reduction
            // consume a value whose producer has not run yet.
            if (root.op == ExprOp::INPUT && !inputRequiresMaterialization(root)) {
                node_output_value_id[node_idx] = root.input_slot;
                recordFinalOutput(root.input_slot);
                return;
            }
        }

        if (isExtentMetadataAlias(expr, root)) {
            const uint32_t value_id = emitHostExtentMetadataAlias(node_idx);
            recordFinalOutput(value_id);
            return;
        }

        // A value another stage reads through a CAST that changes nothing (isIdentityStorageCast) is read as the
        // operand's value, under its id: one stage writes it. Otherwise a value read both itself and through such a cast
        // is computed and written twice, as a matmul's upstream gradient was: AutoDiff hands the matmul the gradient
        // through a cast to the operand dtype (materializeMatmulOperandCast) while a bias gradient reduces the gradient
        // itself. Like a HOST_EXTENT marker, the cast is a second node of one value, with no launch.
        if (requested == nullptr && isIdentityStorageCast(expr, root)) {
            emitForDependency(root.lhs);
            auto operand_it = node_output_value_id.find(root.lhs);
            if (operand_it == node_output_value_id.end()) {
                throw std::runtime_error("An identity cast's operand was not materialized.");
            }
            node_output_value_id[node_idx] = operand_it->second;
            return;
        }

        if (requested != nullptr) {
            auto existing_value_it = node_output_value_id.find(node_idx);
            if (existing_value_it != node_output_value_id.end()) {
                // One value that outputs need in distinct storage: where its fused launch is still pending, that launch
                // stores it once more, into this output's own value (one computation, one more store), instead of the
                // stamp copying it after the launch.
                if (distinct_storage_nodes.contains(node_idx)) {
                    if (const std::optional<uint32_t> own_value_id = addStoreToPendingTerminalGroup(node_idx, requested->name);
                        own_value_id.has_value()) {
                        recordFinalOutput(own_value_id.value());
                        return;
                    }
                }
                recordFinalOutput(existing_value_it->second);
                return;
            }
        }

        if (isStorageAliasNode(expr, node_idx) && reshapeAliasPreservesDType(expr, node_idx)) {
            const uint32_t alias_value_id = emitStorageAlias(node_idx, std::nullopt);
            recordFinalOutput(alias_value_id);
            return;
        }

        if (isTransposeOp(root.op)) {
            const uint32_t stage_out_id = next_value_id++;
            emitTiledTransposeMaterializedStage(node_idx, stage_out_id, output_name);
            recordFinalOutput(stage_out_id);
            return;
        }

        if (root.op == ExprOp::CUDA_KERNEL_OUTPUT) {
            emitCudaKernelStage(node_idx);
            if (requested != nullptr) {
                auto value_it = node_output_value_id.find(node_idx);
                if (value_it == node_output_value_id.end()) {
                    throw std::runtime_error("CudaKernelExpression final output missing value id after stage emission.");
                }
                recordFinalOutput(value_it->second);
            }
            return;
        }

        uint32_t embedding_root_idx = UINT32_MAX;
        if (canBuildEmbeddingRootFusedStage(expr, node_idx, embedding_root_idx)) {
            const uint32_t out_id = next_value_id++;
            node_output_value_id[node_idx] = out_id;
            planned.stages.push_back(buildEmbeddingRootFusedStage(expr, node_idx, out_id, output_name, node_output_value_id));
            recordFinalOutput(out_id);
            return;
        }

        if (isExpressionCompilerStageBoundaryOp(root.op)) {
            if (requested != nullptr) {
                auto already_emitted_it = node_output_value_id.find(node_idx);
                if (already_emitted_it != node_output_value_id.end()) {
                    recordFinalOutput(already_emitted_it->second);
                    return;
                }
            }

            auto ensureBoundaryParentEmitted = [&](uint32_t parent_idx, const char* label) {
                if (parent_idx >= expr.nodes.size()) {
                    throw std::runtime_error(std::string("Stage-boundary ") + label + " out of range.");
                }
                const ExprNode& parent = expr.nodes[parent_idx];
                // Attention binds a tensor runtime scalar (its dropout seed and offset) to the caller's buffer itself
                // (StageBuilders' bind_parent_to_local_tensor_input): a stage materializing it would write a tensor
                // nothing reads, twice per attention forward and backward.
                if (parent.op == ExprOp::TENSOR_RUNTIME_SCALAR && (isAttentionForwardOp(root.op) || isAttentionBackwardOp(root.op))) {
                    return;
                }
                if (parent.op != ExprOp::INPUT || inputRequiresMaterialization(parent)) {
                    emitForDependency(parent_idx);
                }
            };

            const bool attention_root = isAttentionForwardOp(root.op) || isAttentionBackwardOp(root.op);
            std::unordered_set<uint32_t> grouped_rope_roots;
            if (root.op == ExprOp::ATTENTION) {
                grouped_rope_roots = tryEmitGroupedRopeMaterialization({root.lhs, root.rhs});
            }

            // Every operand the stage reads is produced before it: the operands come from the walker, so none is left
            // out by a per-op list. What remains per op is where the stage reads an operand from (below) and which
            // operands live inside the stage as constants.
            anyNodeOperandOfKind(root, [&](uint32_t operand, LogicalDependencyKind kind) {
                if (operand == UINT32_MAX) {
                    return false;
                }
                if (operand >= expr.nodes.size()) {
                    throw std::runtime_error("Stage-boundary " + std::string(logicalDependencyKindName(kind)) + " out of range.");
                }
                // Constants the stage holds itself: a scalar operand (a constant bias, a GEMM scale), and a fold's filter.
                if (expr.nodes[operand].op == ExprOp::SCALAR_FP) {
                    return false;
                }
                if (kind == LogicalDependencyKind::Rhs && root.direct_conv1d_fold &&
                    (isDirectConv1dForwardOp(root.op) || isDirectConv1dBackwardOp(root.op))) {
                    return false;
                }
                // A matmul's dynamic scale is read directly from its tensor.
                if (isMatmulOp(root.op) && (kind == LogicalDependencyKind::Alpha || kind == LogicalDependencyKind::Beta)) {
                    if (!isInputOp(expr.nodes[operand].op)) {
                        emitForDependency(operand);
                    }
                    return false;
                }

                uint32_t source = operand;
                const bool matrix_operand = kind == LogicalDependencyKind::Lhs || kind == LogicalDependencyKind::Rhs;
                if (isMatmulOp(root.op) && matrix_operand) {
                    bool ignored = false;
                    source = peelExplicitTransposeChain(expr, operand, ignored);
                }
                // Attention reads q, k, v (and its backward's dO) through layout views.
                if (attention_root && (matrix_operand || kind == LogicalDependencyKind::Aux ||
                                       (isAttentionBackwardOp(root.op) && kind == LogicalDependencyKind::Alpha))) {
                    source = attentionOperandSourceNode(expr, operand);
                }
                if (stageReadsRaggedOperandThroughExtent(root.op, kind)) {
                    if (const auto extent = directRaggedRuntimeExtent(expr, source); extent.has_value()) {
                        source = extent->values_node;  // its partition is a direct input
                    }
                }
                if (grouped_rope_roots.contains(source)) {
                    return false;
                }
                ensureBoundaryParentEmitted(source, logicalDependencyKindName(kind));
                return false;
            });

            if (isScanOp(root.op)) {
                const uint32_t paired_node_idx = findPairedScanNode(expr, node_idx);
                if (requested == nullptr) {
                    if (paired_node_idx != UINT32_MAX && node_output_value_id.find(paired_node_idx) == node_output_value_id.end()) {
                        const uint32_t first_value_id = next_value_id++;
                        const uint32_t second_value_id = next_value_id++;
                        node_output_value_id[node_idx] = first_value_id;
                        node_output_value_id[paired_node_idx] = second_value_id;
                        planned.stages.push_back(buildScanStage(expr,
                                                                std::vector<RequestedStageOutput>{
                                                                    RequestedStageOutput{
                                                                        .name = "",
                                                                        .old_root_idx = node_idx,
                                                                        .value_id = first_value_id,
                                                                    },
                                                                    RequestedStageOutput{
                                                                        .name = "",
                                                                        .old_root_idx = paired_node_idx,
                                                                        .value_id = second_value_id,
                                                                    },
                                                                },
                                                                node_output_value_id));
                        return;
                    }
                } else {
                    // A requested scan pairs with its partner only when the partner is requested too, under its own name.
                    auto paired_final_name_it = paired_node_idx == UINT32_MAX ? final_output_name_by_node.end()
                                                                              : final_output_name_by_node.find(paired_node_idx);
                    if (paired_final_name_it != final_output_name_by_node.end() &&
                        node_output_value_id.find(paired_node_idx) == node_output_value_id.end()) {
                        const uint32_t first_value_id = next_value_id++;
                        const uint32_t second_value_id = next_value_id++;
                        node_output_value_id[node_idx] = first_value_id;
                        node_output_value_id[paired_node_idx] = second_value_id;
                        std::vector<RequestedStageOutput> requested_scan_outputs;
                        requested_scan_outputs.push_back(RequestedStageOutput{
                            .name = requested->name,
                            .old_root_idx = node_idx,
                            .value_id = first_value_id,
                        });
                        requested_scan_outputs.push_back(RequestedStageOutput{
                            .name = paired_final_name_it->second,
                            .old_root_idx = paired_node_idx,
                            .value_id = second_value_id,
                        });
                        planned.stages.push_back(buildScanStage(expr, requested_scan_outputs, node_output_value_id));
                        recordFinalOutput(first_value_id);
                        return;
                    }
                }
            }

            uint32_t stage_out_id = next_value_id++;
            node_output_value_id[node_idx] = stage_out_id;
            const auto builder_it = std::find_if(boundary_stage_builders.begin(),
                                                 boundary_stage_builders.end(),
                                                 [&](const BoundaryStageBuilder& builder) { return builder.takes(root.op); });
            if (builder_it != boundary_stage_builders.end()) {
                planned.stages.push_back(builder_it->build(node_idx, stage_out_id, output_name));
            } else if (isTransposeOp(root.op)) {
                throw std::runtime_error(requested == nullptr
                                             ? "Internal error: explicit transpose was not lowered to fused tiled-transpose materialization."
                                             : "Internal error: explicit transpose output was not lowered to fused tiled-transpose materialization.");
            } else {
                planned.stages.push_back(buildReductionStage(expr, node_idx, stage_out_id, output_name, node_output_value_id));
            }
            recordFinalOutput(stage_out_id);
            return;
        }

        std::unordered_set<uint32_t> forced_transpose_boundaries = collectUnsupportedLogicalTransposeBoundaries(expr, node_idx);
        for (uint32_t forced_transpose_idx : forced_transpose_boundaries) {
            emitForDependency(forced_transpose_idx);
        }

        std::unordered_set<uint32_t> region;
        // Only a requested ragged values extent may keep a strided view inside its region.
        const bool allow_internal_strided_view = requested != nullptr && root.op == ExprOp::RAGGED_VALUEWISE_EXTENT;
        collectFusableRegionStoppingAt(expr, node_idx, forced_transpose_boundaries, region, allow_internal_strided_view);

        std::unordered_set<uint32_t> boundary_nodes;
        collectBoundaryDependencies(expr, region, boundary_nodes);
        for (uint32_t boundary_root : boundary_nodes) {
            emitForDependency(boundary_root);
        }

        // A value inside the region that an emitted stage materializes (for a boundary read just above, say) is read
        // where recomputing it reads more: the region stops there. A value still waiting in a terminal group is left
        // alone: this region may join that group's launch, where computing it twice costs nothing.
        // Only values a planned stage writes under the node's own id (not a marker or an identity cast that shares
        // another value's id, which the region must keep).
        std::unordered_set<uint32_t> written_value_ids;
        for (const PhysicalExecutionStage& stage : planned.stages) {
            for (const CompiledStageOutput& output : stage.outputs) {
                written_value_ids.insert(output.value_id);
            }
        }
        std::unordered_set<uint32_t> reuse = materializedValuesCheaperToRead(expr, region, node_idx, node_output_value_id);
        for (auto it = reuse.begin(); it != reuse.end();) {
            auto pending_it = pending_terminal_root_to_group.find(*it);
            const bool waiting = pending_it != pending_terminal_root_to_group.end() &&
                                 terminal_groups[pending_it->second].has_value() && !terminal_groups[pending_it->second]->emitted;
            const bool written = written_value_ids.contains(node_output_value_id.at(*it)) && expr.nodes[*it].op != ExprOp::RAGGED_VALUEWISE_EXTENT &&
                                 expr.nodes[*it].op != ExprOp::CAST;
            it = waiting || !written ? reuse.erase(it) : std::next(it);
        }
        if (!reuse.empty()) {
            std::unordered_set<uint32_t> stops = forced_transpose_boundaries;
            stops.insert(reuse.begin(), reuse.end());
            region.clear();
            collectFusableRegionStoppingAt(expr, node_idx, stops, region, allow_internal_strided_view);
        }

        uint32_t out_id = next_value_id++;
        node_output_value_id[node_idx] = out_id;

        RequestedStageOutput requested_output{
            .name = output_name,
            .old_root_idx = node_idx,
            .value_id = out_id,
        };

        if (forced_transpose_boundaries.empty()) {
            std::unordered_set<uint32_t> dependency_value_ids;
            collectExternalValueIds(expr, region, node_output_value_id, dependency_value_ids);
            TerminalRaggedExtentSignature ragged_extent_signature = terminalRaggedExtentSignature(region);
            if (requested != nullptr) {
                // A requested output's region waits in a terminal group, so later requested outputs can join its launch.
                addOrMergeTerminalGroup(std::move(region),
                                        std::move(dependency_value_ids),
                                        requested_output,
                                        std::move(ragged_extent_signature));
                recordFinalOutput(out_id);
                return;
            }
            std::optional<size_t> pending_group = mergeIntoPendingTerminalGroup(
                region, dependency_value_ids, requested_output, ragged_extent_signature);
            if (pending_group.has_value()) {
                // Preserve authored runtime identity while retaining the old common-input
                // execution fusion: the dependency receives its own value id/output, but
                // shares the pending fused launch. Stage-local CSE may still reuse the
                // actual pure arithmetic inside that stage.
                materializeTerminalGroup(*pending_group);
                return;
            }
        }

        std::vector<RequestedStageOutput> requested_outputs{requested_output};
        planned.stages.push_back(buildFusedStage(expr, region, requested_outputs, node_output_value_id));
        recordFinalOutput(out_id);
    }

    PhysicalExpression expr;
    std::vector<NamedOutput> requested_outputs;
    std::vector<uint32_t> node_use_counts;

    // Authoritative planner runtime-value identity: one mapping per physical node.
    // Equal structure does not permit two different node ids to share a value id; a node that is another's value
    // with no launch (a HOST_EXTENT marker, an identity cast) shares its id.
    std::unordered_map<uint32_t, uint32_t> node_output_value_id;

    std::vector<std::optional<TerminalFusedGroup>> terminal_groups;
    // Exact pending-root scheduling is keyed only by physical node identity.
    // Group membership is an execution optimization and does not alias value ids.
    std::map<uint32_t, size_t> pending_terminal_root_to_group;

    PlannedExecution planned;
    uint32_t next_value_id = 0;

    std::unordered_map<uint32_t, std::string> final_output_name_by_node;
    // Nodes an output needs in storage of its own (OutputMaterializationContract::require_distinct_storage).
    std::unordered_set<uint32_t> distinct_storage_nodes;
    std::vector<BoundaryStageBuilder> boundary_stage_builders;
};

}  // namespace

PlannedExecution planExecution(const PhysicalOutputs& outputs) {
    ExecutionPlanner planner(outputs);
    return planner.plan();
}

}  // namespace ThorImplementation

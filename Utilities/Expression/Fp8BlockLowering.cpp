#include "Utilities/Expression/Fp8BlockLowering.h"

#include <map>
#include <tuple>
#include <stdexcept>
#include <string>
#include <utility>

#include "Utilities/Expression/LogicalExpression.h"

namespace ThorImplementation {

namespace {

bool isQuantized(const PhysicalExpression& expr, uint32_t node_idx) {
    return node_idx < expr.nodes.size() && isFp8QuantizeBlocksOp(expr.nodes[node_idx].op);
}

// Throws unless every reader of a quantized tensor is a MATMUL that reads it as lhs or rhs, with the other operand
// quantized too.
void requireSupportedReaders(const PhysicalExpression& expr, const std::vector<NamedOutput>& outputs) {
    for (const NamedOutput& output : outputs) {
        if (isQuantized(expr, output.node_idx)) {
            throw std::runtime_error("A tensor quantized by quantizeFp8Blocks is read by FP8 GEMMs only; it cannot be an output ('" +
                                     output.name + "').");
        }
    }
    for (uint32_t node_idx = 0; node_idx < expr.nodes.size(); ++node_idx) {
        const ExprNode& node = expr.nodes[node_idx];
        forEachNodeOperandOfKind(node, [&](uint32_t operand, LogicalDependencyKind kind) {
            if (!isQuantized(expr, operand)) {
                return;
            }
            if (node.op != ExprOp::MATMUL || (kind != LogicalDependencyKind::Lhs && kind != LogicalDependencyKind::Rhs)) {
                throw std::runtime_error("A tensor quantized by quantizeFp8Blocks is read only as a matmul's operand; " +
                                         std::string(opName(node.op)) + " reads it (as its " + logicalDependencyKindName(kind) +
                                         "). Transpose it with the matmul's transpose flags, not a transpose op.");
            }
        });
        if (node.op != ExprOp::MATMUL || (!isQuantized(expr, node.lhs) && !isQuantized(expr, node.rhs))) {
            continue;
        }
        if (!isQuantized(expr, node.lhs) || !isQuantized(expr, node.rhs)) {
            throw std::runtime_error("A block-scaled FP8 matmul quantizes both operands: quantizeFp8Blocks one and not the other.");
        }
        if (expr.nodes[node.lhs].output_dtype == DataType::FP8_E5M2 && expr.nodes[node.rhs].output_dtype == DataType::FP8_E5M2) {
            throw std::runtime_error("A block-scaled FP8 matmul takes at most one FP8_E5M2 operand (cuBLASLt runs no E5M2 x E5M2).");
        }
        if (node.matmul_packed_row_binding != MatmulPackedRowBinding::None || node.matmul_column_groups != 1) {
            throw std::runtime_error("A block-scaled FP8 matmul is not yet packed by rows or by column groups.");
        }
    }
}

}  // namespace

void lowerFp8BlockQuantization(PhysicalExpression& expr, std::vector<NamedOutput>& outputs) {
    bool any = false;
    for (const ExprNode& node : expr.nodes) {
        any = any || isFp8QuantizeBlocksOp(node.op) || isFp8BlockRouteOp(node.op);
    }
    if (!any) {
        return;
    }
    requireSupportedReaders(expr, outputs);

    std::vector<ExprNode> lowered;
    lowered.reserve(expr.nodes.size() + 4);
    std::vector<uint32_t> renumbered(expr.nodes.size(), UINT32_MAX);
    // (the lowered matrix, along rows, element dtype) -> the lowered nodes of its copy and of the copy's scales: one
    // copy however many quantizations of the matrix read it (a backward quantizes an upstream gradient for each of its
    // two GEMMs), so a store stage holds each route once.
    std::map<std::tuple<uint32_t, bool, DataType>, std::pair<uint32_t, uint32_t>> copies;

    const auto copyOf = [&](uint32_t quantized_idx, bool along_rows) {
        const ExprNode& quantized = expr.nodes[quantized_idx];
        const uint32_t matrix = renumbered.at(quantized.lhs);
        if (matrix == UINT32_MAX) {
            throw std::runtime_error("quantizeFp8Blocks' matrix was not lowered before its readers.");
        }
        const DataType element_dtype = quantized.output_dtype.value_or(DataType::FP8_E4M3);
        const auto key = std::make_tuple(matrix, along_rows, element_dtype);
        // A copy stored before this expression (StoredFp8Blocks) is read as it is: no store is made for that axis, and
        // another quantization of the matrix along it reads the stored copy too.
        const uint32_t stored_values = along_rows ? quantized.fp8_stored_rows_node : quantized.fp8_stored_columns_node;
        const uint32_t stored_scales = along_rows ? quantized.fp8_stored_rows_scales_node : quantized.fp8_stored_columns_scales_node;
        if (stored_values != UINT32_MAX) {
            if (expr.nodes[stored_values].output_dtype.value_or(element_dtype) != element_dtype) {
                throw std::runtime_error("A stored FP8 copy's element dtype differs from its quantization's.");
            }
            if (expr.nodes[stored_scales].output_dtype.value_or(DataType::UINT8) != DataType::UINT8) {
                throw std::runtime_error("A stored FP8 copy's scales are UINT8 (one UE8M0 byte a block).");
            }
            const std::pair<uint32_t, uint32_t> copy{renumbered.at(stored_values), renumbered.at(stored_scales)};
            if (copy.first == UINT32_MAX || copy.second == UINT32_MAX) {
                throw std::runtime_error("A stored FP8 copy was not lowered before its quantization's readers.");
            }
            copies.insert_or_assign(key, copy);
            return copy;
        }
        const auto found = copies.find(key);
        if (found != copies.end()) {
            return found->second;
        }
        ExprNode values{};
#ifdef THOR_DEBUG
        values.execution_provenance = quantized.execution_provenance;
#endif
        values.op = along_rows ? ExprOp::FP8_BLOCKS_ALONG_ROWS : ExprOp::FP8_BLOCKS_ALONG_COLUMNS;
        values.lhs = matrix;
        values.output_dtype = quantized.output_dtype;
        values.compute_dtype = quantized.compute_dtype;
        values.fp8_block_fuse_producer = quantized.fp8_block_fuse_producer;
        ExprNode scales = values;
        scales.op = along_rows ? ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS : ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS;
        scales.output_dtype = DataType::UINT8;
        scales.compute_dtype = DataType::UINT8;
        lowered.push_back(std::move(values));
        lowered.push_back(std::move(scales));
        const std::pair<uint32_t, uint32_t> copy{static_cast<uint32_t>(lowered.size() - 2), static_cast<uint32_t>(lowered.size() - 1)};
        copies.emplace(key, copy);
        return copy;
    };

    for (uint32_t node_idx = 0; node_idx < expr.nodes.size(); ++node_idx) {
        const ExprNode& source = expr.nodes[node_idx];
        if (isFp8QuantizeBlocksOp(source.op)) {
            continue;  // read only by the MATMULs below, which read its copies instead
        }
        ExprNode node = source;
        forEachNodeReference(node, [&](uint32_t& ref) {
            if (ref != UINT32_MAX) {
                ref = renumbered.at(ref);
            }
        });
        if (source.op == ExprOp::MATMUL && isQuantized(expr, source.lhs)) {
            // lhs: K runs along its stored columns unless it is transposed. rhs: K runs down its stored rows unless it
            // is transposed.
            const auto [lhs_values, lhs_scales] = copyOf(source.lhs, !source.transpose_lhs);
            const auto [rhs_values, rhs_scales] = copyOf(source.rhs, source.transpose_rhs);
            node.lhs = lhs_values;
            node.rhs = rhs_values;
            node.matmul_block_scales_lhs_node = lhs_scales;
            node.matmul_block_scales_rhs_node = rhs_scales;
        }
        lowered.push_back(std::move(node));
        renumbered[node_idx] = static_cast<uint32_t>(lowered.size() - 1);
    }

    expr.nodes = std::move(lowered);
    for (NamedOutput& output : outputs) {
        output.node_idx = renumbered.at(output.node_idx);
    }
    if (expr.output_node != UINT32_MAX) {
        expr.output_node = renumbered.at(expr.output_node);
    }
}

}  // namespace ThorImplementation

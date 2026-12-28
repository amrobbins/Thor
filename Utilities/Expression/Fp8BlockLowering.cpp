#include "Utilities/Expression/Fp8BlockLowering.h"

#include <map>
#include <optional>
#include <tuple>
#include <stdexcept>
#include <string>
#include <utility>

#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/Fp16TensorRoutes.h"
#include "Utilities/Expression/LogicalExpression.h"

namespace ThorImplementation {

namespace {

bool isQuantized(const PhysicalExpression& expr, uint32_t node_idx) {
    return node_idx < expr.nodes.size() && isFp8QuantizeBlocksOp(expr.nodes[node_idx].op);
}

bool isFp8DType(DataType dtype) { return dtype == DataType::FP8_E4M3 || dtype == DataType::FP8_E5M2; }
bool isWiderFloatDType(DataType dtype) { return dtype == DataType::FP16 || dtype == DataType::BF16 || dtype == DataType::FP32; }

// A tensor-scaled FP16 quantization (Expression::quantizeFp16TensorScaled; Fp16TensorRoutes.h).
bool isFp16Quantized(const PhysicalExpression& expr, uint32_t node_idx) {
    return node_idx < expr.nodes.size() && isFp16TensorQuantization(expr.nodes[node_idx]);
}

// The dtype a matmul operand is stored in (what cuBLASLt would read), nothing where it has none.
std::optional<DataType> storageOf(const PhysicalExpression& expr, uint32_t node_idx) {
    if (node_idx >= expr.nodes.size()) return std::nullopt;
    return materializedValueStorageDType(expr, node_idx);
}

// How one operand of a MATMUL enters an FP8 GEMM (the owner's rule, 27 Dec 2026): a tensor stored as FP8 is taken for
// what it is, its values the values it holds (Native: read as stored, every block scale 2^0); a wider float tensor
// (FP16, BF16, FP32) is block-scaled and quantized (Quantized, by quantizeFp8Blocks; Wider, by the rule itself when the
// other operand is FP8). quantizeFp8Blocks of a tensor already stored as FP8 is that tensor, Native.
enum class OperandKind { Native, Quantized, Wider, Other };
struct Operand {
    OperandKind kind = OperandKind::Other;
    uint32_t node = UINT32_MAX;  // Native, Wider: the tensor; Quantized: the quantization
};

Operand classify(const PhysicalExpression& expr, uint32_t operand) {
    if (isQuantized(expr, operand)) {
        const uint32_t matrix = expr.nodes[operand].lhs;
        const std::optional<DataType> stored = storageOf(expr, matrix);
        if (stored.has_value() && isFp8DType(stored.value())) return {OperandKind::Native, matrix};
        return {OperandKind::Quantized, operand};
    }
    const std::optional<DataType> stored = storageOf(expr, operand);
    if (stored.has_value() && isFp8DType(stored.value())) return {OperandKind::Native, operand};
    if (stored.has_value() && isWiderFloatDType(stored.value())) return {OperandKind::Wider, operand};
    return {OperandKind::Other, operand};
}

bool readsFp8(const Operand& operand) { return operand.kind == OperandKind::Native || operand.kind == OperandKind::Quantized; }

// A MATMUL on tensor-scaled FP16 copies (Fp16TensorScale.h): an operand of it is a tensor-scaled quantization. Its other
// operand is quantized alike where it is a wider tensor (FP32, BF16) or such a quantization, and read as it is, its values
// the values it holds, where it is stored as FP16 (with or without a quantization on it).
bool runsFp16Scaled(const PhysicalExpression& expr, const ExprNode& matmul) {
    return matmul.op == ExprOp::MATMUL && (isFp16Quantized(expr, matmul.lhs) || isFp16Quantized(expr, matmul.rhs));
}
// How one operand of such a MATMUL enters it. Scaled: `node` is the matrix to store a scaled copy of, and `quantization`
// the quantization on it where it has one. AsStored: `node` is a tensor stored as FP16. Other: not a float matrix.
enum class Fp16OperandKind { Scaled, AsStored, Other };
struct Fp16Operand {
    Fp16OperandKind kind = Fp16OperandKind::Other;
    uint32_t node = UINT32_MAX;
    uint32_t quantization = UINT32_MAX;
};
Fp16Operand classifyFp16(const PhysicalExpression& expr, uint32_t operand) {
    if (isQuantized(expr, operand) && !isFp16Quantized(expr, operand)) return {};  // an FP8 block quantization
    const uint32_t matrix = isQuantized(expr, operand) ? expr.nodes[operand].lhs : operand;
    const std::optional<DataType> stored = storageOf(expr, matrix);
    if (stored == DataType::FP16) return {Fp16OperandKind::AsStored, matrix, UINT32_MAX};
    if (stored == DataType::FP32 || stored == DataType::BF16) return {Fp16OperandKind::Scaled, matrix, isQuantized(expr, operand) ? operand : UINT32_MAX};
    return {};
}

// A MATMUL that runs block-scaled FP8: one operand at least is to be quantized, and FP8 is in it (an operand stored as
// FP8 or quantized). Two operands stored as FP8 are an unscaled FP8 GEMM; no FP8 at all, an ordinary one.
bool runsBlockScaled(const Operand& lhs, const Operand& rhs) {
    return (readsFp8(lhs) || readsFp8(rhs)) && !(lhs.kind == OperandKind::Native && rhs.kind == OperandKind::Native);
}

// The marker (RAGGED_VALUEWISE_EXTENT) a matmul operand is read behind: the operand itself, or, for a quantization, its
// matrix. UINT32_MAX where it has none.
uint32_t markerOf(const PhysicalExpression& expr, uint32_t operand) {
    if (operand >= expr.nodes.size()) return UINT32_MAX;
    if (isQuantized(expr, operand)) operand = expr.nodes[operand].lhs;
    return operand < expr.nodes.size() && expr.nodes[operand].op == ExprOp::RAGGED_VALUEWISE_EXTENT ? operand : UINT32_MAX;
}

bool rowsOfLhs(MatmulPackedRowBinding binding) {
    return binding == MatmulPackedRowBinding::RowsA || binding == MatmulPackedRowBinding::RowsAAndRowsB;
}
bool rowsOfRhs(MatmulPackedRowBinding binding) {
    return binding == MatmulPackedRowBinding::RowsB || binding == MatmulPackedRowBinding::RowsAAndRowsB;
}

// A packed-row MATMUL's row partition: the marker of one of its row-bound operands (a dW's dY is read without one, beside
// x's), and the root input slot of that marker's offsets.
struct PackedPartition {
    uint32_t marker = UINT32_MAX;
    uint32_t offsets_input_slot = UINT32_MAX;
    uint64_t batch_size = 0;
    uint64_t capacity = 0;
};

std::optional<PackedPartition> packedPartitionOf(const PhysicalExpression& expr, const ExprNode& matmul) {
    if (matmul.matmul_packed_row_binding == MatmulPackedRowBinding::None) return std::nullopt;
    for (const auto& [bound, operand] : {std::pair{rowsOfLhs(matmul.matmul_packed_row_binding), matmul.lhs},
                                         std::pair{rowsOfRhs(matmul.matmul_packed_row_binding), matmul.rhs}}) {
        const uint32_t marker = bound ? markerOf(expr, operand) : UINT32_MAX;
        if (marker == UINT32_MAX) continue;
        const ExprNode& node = expr.nodes[marker];
        if (node.rhs >= expr.nodes.size() || expr.nodes[node.rhs].op != ExprOp::INPUT || node.ragged_runtime_batch_size == 0 ||
            node.ragged_runtime_max_active_values != matmul.matmul_packed_row_capacity) {
            return std::nullopt;
        }
        return PackedPartition{marker, expr.nodes[node.rhs].input_slot, node.ragged_runtime_batch_size, node.ragged_runtime_max_active_values};
    }
    return std::nullopt;
}

// Throws unless every reader of a quantized tensor is a MATMUL that reads it as lhs or rhs, and every block-scaled
// MATMUL is one this lowering can give its operands' copies and scales.
void requireSupportedReaders(const PhysicalExpression& expr, const std::vector<NamedOutput>& outputs) {
    for (const NamedOutput& output : outputs) {
        if (isQuantized(expr, output.node_idx)) {
            throw std::runtime_error("A tensor quantized for a GEMM (quantizeFp8Blocks, quantizeFp16TensorScaled) is read by GEMMs only; it "
                                     "cannot be an output ('" + output.name + "').");
        }
    }
    for (uint32_t node_idx = 0; node_idx < expr.nodes.size(); ++node_idx) {
        const ExprNode& node = expr.nodes[node_idx];
        // A GEMM writes FP16, BF16 or FP32 (the owner, 27 Dec 2026): what cuBLASLt's FP8 GEMMs write, with no conversion
        // on Thor's side. A value wanted in FP8 is cast where it is stored, as any other value is.
        if (isMatmulOp(node.op) && node.output_dtype.has_value() && isFp8DType(node.output_dtype.value())) {
            throw std::runtime_error("A matmul's output is FP16, BF16 or FP32, not " + TensorDescriptor::getElementTypeName(node.output_dtype.value()) +
                                     ": Thor's GEMMs write no FP8.");
        }
        forEachNodeOperandOfKind(node, [&](uint32_t operand, LogicalDependencyKind kind) {
            if (!isQuantized(expr, operand)) {
                return;
            }
            if (node.op != ExprOp::MATMUL || (kind != LogicalDependencyKind::Lhs && kind != LogicalDependencyKind::Rhs)) {
                throw std::runtime_error("A tensor quantized for a GEMM (quantizeFp8Blocks, quantizeFp16TensorScaled) is read only as a matmul's operand; " +
                                         std::string(opName(node.op)) + " reads it (as its " + logicalDependencyKindName(kind) +
                                         "). Transpose it with the matmul's transpose flags, not a transpose op.");
            }
        });
        if (node.op != ExprOp::MATMUL) {
            continue;
        }
        if (runsFp16Scaled(expr, node)) {
            if (classifyFp16(expr, node.lhs).kind == Fp16OperandKind::Other || classifyFp16(expr, node.rhs).kind == Fp16OperandKind::Other) {
                throw std::runtime_error("A tensor-scaled FP16 matmul's other operand is an FP32, BF16 or FP16 tensor (quantized alike, or "
                                         "read as stored where it is FP16), not FP8 or a tensor quantized by FP8 blocks.");
            }
            if (node.matmul_column_groups != 1 || node.matmul_packed_row_binding != MatmulPackedRowBinding::None) {
                throw std::runtime_error("A tensor-scaled FP16 matmul is one dense GEMM: not packed by rows or by column groups.");
            }
            continue;
        }
        const Operand lhs = classify(expr, node.lhs);
        const Operand rhs = classify(expr, node.rhs);
        if (!runsBlockScaled(lhs, rhs)) {
            continue;
        }
        if (lhs.kind == OperandKind::Other || rhs.kind == OperandKind::Other) {
            throw std::runtime_error("An FP8 matmul's other operand is a float tensor (FP8, FP16, BF16 or FP32): the wider one is "
                                     "block-scaled and quantized.");
        }
        if (node.matmul_column_groups != 1) {
            throw std::runtime_error("A block-scaled FP8 matmul is not packed by column groups.");
        }
        if (node.matmul_packed_row_binding != MatmulPackedRowBinding::None && !packedPartitionOf(expr, node).has_value()) {
            throw std::runtime_error("A packed-row block-scaled FP8 matmul reads its rows behind a ragged extent marker.");
        }
    }
}

}  // namespace

bool expressionHasFp8MatmulWork(const PhysicalExpression& expr) {
    for (uint32_t node_idx = 0; node_idx < expr.nodes.size(); ++node_idx) {
        const ExprNode& node = expr.nodes[node_idx];
        if (isFp8QuantizeBlocksOp(node.op) || isFp8BlockRouteOp(node.op)) {
            return true;
        }
        if (isMatmulOp(node.op) && node.output_dtype.has_value() && isFp8DType(node.output_dtype.value())) {
            return true;
        }
        if (node.op != ExprOp::MATMUL) {
            continue;
        }
        // (A tensor-scaled FP16 MATMUL has a quantization, found above.)
        if (readsFp8(classify(expr, node.lhs)) || readsFp8(classify(expr, node.rhs))) {
            return true;
        }
    }
    return false;
}

void lowerFp8BlockQuantization(PhysicalExpression& expr, std::vector<NamedOutput>& outputs) {
    if (!expressionHasFp8MatmulWork(expr)) {
        return;
    }
    requireSupportedReaders(expr, outputs);

    std::vector<ExprNode> lowered;
    lowered.reserve(expr.nodes.size() + 4);
    std::vector<uint32_t> renumbered(expr.nodes.size(), UINT32_MAX);
    // (the lowered matrix, along rows, element dtype) -> the lowered nodes of its copy and of the copy's scales: one
    // copy however many quantizations of the matrix read it (a backward quantizes an upstream gradient for each of its
    // two GEMMs), so a store stage holds each route once.
    // A copy for a packed-row GEMM (stored over the rows of the GEMM's bucket) is not a dense GEMM's: the key's last part.
    std::map<std::tuple<uint32_t, bool, DataType, bool>, std::pair<uint32_t, uint32_t>> copies;

    const auto lowered_of = [&](uint32_t original, const char* what) {
        const uint32_t idx = renumbered.at(original);
        if (idx == UINT32_MAX) {
            throw std::runtime_error(std::string(what) + " was not lowered before its readers.");
        }
        return idx;
    };

    // The copy of `matrix` (an original node) whose blocks run along its rows or down its columns, in element_dtype,
    // made once; `like` gives it its compute dtype, its producer fusion mark and its provenance. For a packed-row GEMM's
    // row-bound operand, `packed`: the routes carry the row partition (its offsets' root input slot, the batch and the
    // capacity), so the store writes the copy over the rows of the GEMM's bucket (Fp8BlockStoreStage.h), and joins no
    // producer.
    const auto copyOfMatrix = [&](uint32_t matrix_original,
                                  bool along_rows,
                                  DataType element_dtype,
                                  const ExprNode& like,
                                  const std::optional<PackedPartition>& packed = std::nullopt) {
        const uint32_t matrix = lowered_of(matrix_original, "An FP8 matmul's operand");
        // A tensor-scaled FP16 copy has no direction: one copy, kept as the one along rows, with its scale (UINT32).
        const bool fp16_tensor = element_dtype == DataType::FP16;
        if (fp16_tensor) along_rows = true;
        const auto key = std::make_tuple(matrix, along_rows, element_dtype, packed.has_value());
        const auto found = copies.find(key);
        if (found != copies.end()) {
            return found->second;
        }
        ExprNode values{};
#ifdef THOR_DEBUG
        values.execution_provenance = like.execution_provenance;
#endif
        values.op = along_rows ? ExprOp::FP8_BLOCKS_ALONG_ROWS : ExprOp::FP8_BLOCKS_ALONG_COLUMNS;
        values.lhs = matrix;
        values.output_dtype = element_dtype;
        values.compute_dtype = isFp8QuantizeBlocksOp(like.op) ? like.compute_dtype : std::optional<DataType>(DataType::FP32);
        values.fp8_block_fuse_producer = isFp8QuantizeBlocksOp(like.op) && like.fp8_block_fuse_producer && !packed.has_value() && !fp16_tensor;
        if (packed.has_value()) {
            values.ragged_runtime_offsets_input_slot = packed->offsets_input_slot;
            values.ragged_runtime_batch_size = packed->batch_size;
            values.ragged_runtime_max_active_values = packed->capacity;
        }
        ExprNode scales = values;
        scales.op = along_rows ? ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS : ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS;
        scales.output_dtype = fp16_tensor ? DataType::UINT32 : DataType::UINT8;
        scales.compute_dtype = scales.output_dtype;
        lowered.push_back(std::move(values));
        lowered.push_back(std::move(scales));
        const std::pair<uint32_t, uint32_t> copy{static_cast<uint32_t>(lowered.size() - 2), static_cast<uint32_t>(lowered.size() - 1)};
        copies.emplace(key, copy);
        return copy;
    };

    // A quantization's copy along an axis: a copy stored before this expression (StoredFp8Blocks) is read as it is (no
    // store is made for that axis, and another quantization of the matrix along it reads the stored copy too); else the
    // matrix's copy, made once.
    const auto copyOfQuantization = [&](uint32_t quantized_idx, bool along_rows) {
        const ExprNode& quantized = expr.nodes[quantized_idx];
        const DataType element_dtype = quantized.output_dtype.value_or(DataType::FP8_E4M3);
        const bool fp16_tensor = element_dtype == DataType::FP16;
        if (fp16_tensor) along_rows = true;  // one copy, whichever way a GEMM's K runs
        const uint32_t stored_values = along_rows ? quantized.fp8_stored_rows_node : quantized.fp8_stored_columns_node;
        const uint32_t stored_scales = along_rows ? quantized.fp8_stored_rows_scales_node : quantized.fp8_stored_columns_scales_node;
        if (stored_values != UINT32_MAX) {
            if (expr.nodes[stored_values].output_dtype.value_or(element_dtype) != element_dtype) {
                throw std::runtime_error("A stored FP8 copy's element dtype differs from its quantization's.");
            }
            const DataType scales_dtype = fp16_tensor ? DataType::UINT32 : DataType::UINT8;
            if (expr.nodes[stored_scales].output_dtype.value_or(scales_dtype) != scales_dtype) {
                throw std::runtime_error("A stored FP8 copy's scales are UINT8 (one UE8M0 byte a block), a tensor-scaled FP16 copy's UINT32.");
            }
            const std::pair<uint32_t, uint32_t> copy{lowered_of(stored_values, "A stored FP8 copy"),
                                                     lowered_of(stored_scales, "A stored FP8 copy's scales")};
            copies.insert_or_assign(std::make_tuple(lowered_of(quantized.lhs, "quantizeFp8Blocks' matrix"), along_rows, element_dtype, false),
                                    copy);
            return copy;
        }
        return copyOfMatrix(quantized.lhs, along_rows, element_dtype, quantized);
    };

    // One operand of a block-scaled MATMUL: the FP8 tensor it reads and that tensor's scales, UINT32_MAX where its
    // blocks all scale by 2^0 (a tensor stored as FP8; the matmul stage gives it those scales). `along_rows`: its K runs
    // along its stored columns (lhs not transposed, rhs transposed), so it reads the copy whose blocks run along rows.
    // A packed-row GEMM's row-bound operand (`packed`) is stored over the rows of the GEMM's bucket, never read from a copy
    // stored before this expression (those are over all its rows).
    const auto operandOf = [&](const Operand& operand,
                               bool along_rows,
                               const ExprNode& matmul,
                               const std::optional<PackedPartition>& packed) -> std::pair<uint32_t, uint32_t> {
        switch (operand.kind) {
            case OperandKind::Native:
                return {lowered_of(operand.node, "An FP8 matmul's operand"), UINT32_MAX};
            case OperandKind::Quantized:
                if (packed.has_value()) {
                    const ExprNode& quantized = expr.nodes[operand.node];
                    return copyOfMatrix(quantized.lhs, along_rows, quantized.output_dtype.value_or(DataType::FP8_E4M3), quantized, packed);
                }
                return copyOfQuantization(operand.node, along_rows);
            case OperandKind::Wider:
                return copyOfMatrix(operand.node, along_rows, DataType::FP8_E4M3, matmul, packed);
            case OperandKind::Other:
                break;
        }
        throw std::runtime_error("An FP8 matmul's operand is not a float tensor.");
    };
    const auto elementOf = [&](const Operand& operand) {
        if (operand.kind == OperandKind::Native) return storageOf(expr, operand.node).value();
        if (operand.kind == OperandKind::Quantized) return expr.nodes[operand.node].output_dtype.value_or(DataType::FP8_E4M3);
        return DataType::FP8_E4M3;
    };

    for (uint32_t node_idx = 0; node_idx < expr.nodes.size(); ++node_idx) {
        const ExprNode& source = expr.nodes[node_idx];
        if (isFp8QuantizeBlocksOp(source.op)) {
            continue;  // read only by the MATMULs below, which read its copies (or its matrix, stored as FP8) instead
        }
        ExprNode node = source;
        forEachNodeReference(node, [&](uint32_t& ref) {
            if (ref != UINT32_MAX) {
                ref = renumbered.at(ref);
            }
        });
        if (source.op == ExprOp::MATMUL && runsFp16Scaled(expr, source)) {
            // Each operand's scaled copy and that copy's scale; a tensor stored as FP16 as it is, with no scale (2^0).
            const auto fp16OperandOf = [&](uint32_t operand) -> std::pair<uint32_t, uint32_t> {
                const Fp16Operand read = classifyFp16(expr, operand);
                if (read.kind == Fp16OperandKind::AsStored) return {lowered_of(read.node, "A tensor-scaled FP16 matmul's operand"), UINT32_MAX};
                if (read.quantization != UINT32_MAX) return copyOfQuantization(read.quantization, true);
                return copyOfMatrix(read.node, true, DataType::FP16, source);
            };
            const auto [lhs_values, lhs_scale] = fp16OperandOf(source.lhs);
            const auto [rhs_values, rhs_scale] = fp16OperandOf(source.rhs);
            node.lhs = lhs_values;
            node.rhs = rhs_values;
            node.matmul_block_scales_lhs_node = lhs_scale;
            node.matmul_block_scales_rhs_node = rhs_scale;
            node.compute_dtype = DataType::FP32;  // FP16 tensor cores, FP32 sums
        } else if (source.op == ExprOp::MATMUL) {
            const Operand lhs = classify(expr, source.lhs);
            const Operand rhs = classify(expr, source.rhs);
            if (runsBlockScaled(lhs, rhs)) {
                if (elementOf(lhs) == DataType::FP8_E5M2 && elementOf(rhs) == DataType::FP8_E5M2) {
                    throw std::runtime_error("A block-scaled FP8 matmul takes at most one FP8_E5M2 operand (cuBLASLt runs no E5M2 x E5M2).");
                }
                // lhs: K runs along its stored columns unless it is transposed. rhs: K runs down its stored rows unless
                // it is transposed. A packed-row GEMM's row-bound operands are stored over its bucket's rows, and one
                // read behind a marker reads its copy behind a marker of the same partition (the GEMM finds its row
                // partition on a direct marker of a row-bound operand).
                const std::optional<PackedPartition> partition = packedPartitionOf(expr, source);
                const bool lhs_rows = partition.has_value() && rowsOfLhs(source.matmul_packed_row_binding);
                const bool rhs_rows = partition.has_value() && rowsOfRhs(source.matmul_packed_row_binding);
                auto [lhs_values, lhs_scales] = operandOf(lhs, !source.transpose_lhs, source, lhs_rows ? partition : std::nullopt);
                auto [rhs_values, rhs_scales] = operandOf(rhs, source.transpose_rhs, source, rhs_rows ? partition : std::nullopt);
                const auto behindMarker = [&](uint32_t values, const Operand& operand, uint32_t original) {
                    const uint32_t marker = markerOf(expr, original);
                    if (operand.kind == OperandKind::Native || marker == UINT32_MAX) return values;
                    ExprNode wrapped = expr.nodes[marker];
                    forEachNodeReference(wrapped, [&](uint32_t& ref) {
                        if (ref != UINT32_MAX) ref = renumbered.at(ref);
                    });
                    wrapped.lhs = values;
                    wrapped.output_dtype = lowered[values].output_dtype;
                    wrapped.compute_dtype = lowered[values].compute_dtype;
                    lowered.push_back(std::move(wrapped));
                    return static_cast<uint32_t>(lowered.size() - 1);
                };
                if (lhs_rows) lhs_values = behindMarker(lhs_values, lhs, source.lhs);
                if (rhs_rows) rhs_values = behindMarker(rhs_values, rhs, source.rhs);
                node.lhs = lhs_values;
                node.rhs = rhs_values;
                node.matmul_block_scales_lhs_node = lhs_scales;
                node.matmul_block_scales_rhs_node = rhs_scales;
                node.compute_dtype = DataType::FP32;  // a block-scaled GEMM computes in FP32
            } else if (lhs.kind == OperandKind::Native && rhs.kind == OperandKind::Native) {
                // Two tensors stored as FP8 (a quantization of one is the tensor itself): the unscaled FP8 GEMM.
                node.lhs = lowered_of(lhs.node, "An FP8 matmul's operand");
                node.rhs = lowered_of(rhs.node, "An FP8 matmul's operand");
            }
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

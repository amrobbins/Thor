#include "Utilities/Expression/Fp8BlockCopies.h"

#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

namespace ThorImplementation {

namespace {

std::string elementSuffix(DataType element_dtype) {
    switch (element_dtype) {
        case DataType::FP8_E4M3:
            return "e4m3";
        case DataType::FP8_E5M2:
            return "e5m2";
        default:
            throw std::invalid_argument("An FP8 block copy is FP8_E4M3 or FP8_E5M2, not " + TensorDescriptor::getElementTypeName(element_dtype) +
                                        ".");
    }
}

std::set<uint32_t> inputNodesNamed(const PhysicalExpression& expr, const std::string& input_name) {
    std::set<uint32_t> nodes;
    for (const NamedInput& input : expr.inputs) {
        if (input.name != input_name || input.kind != NamedInput::Kind::Tensor) continue;
        for (uint32_t i = 0; i < expr.nodes.size(); ++i) {
            if (expr.nodes[i].op == ExprOp::INPUT && expr.nodes[i].input_slot == input.slot) nodes.insert(i);
        }
    }
    return nodes;
}

DataType elementDTypeOf(const ExprNode& quantize) { return quantize.output_dtype.value_or(DataType::FP8_E4M3); }

// The nodes whose value is the input's matrix (fp8BlockMatrixDimensions of its dims): the input's INPUT nodes, and each
// reshape of one to that matrix, as a layer flattens a [batch, tokens, features] input for its GEMM. Without the dims,
// the INPUT nodes alone.
std::set<uint32_t> matrixNodesOf(const PhysicalExpression& expr, const std::set<uint32_t>& inputs, const std::vector<uint64_t>& input_dims) {
    std::set<uint32_t> matrices = inputs;
    if (input_dims.size() < 2) return matrices;
    const std::vector<uint64_t> matrix = fp8BlockMatrixDimensions(input_dims);
    for (uint32_t i = 0; i < expr.nodes.size(); ++i) {
        const ExprNode& node = expr.nodes[i];
        if (node.op == ExprOp::RESHAPE && inputs.contains(node.lhs) && node.reshape_dims == matrix) matrices.insert(i);
    }
    return matrices;
}

}  // namespace

bool fp8BlockInputReadOnlyThroughCopies(const PhysicalOutputs& outputs,
                                        const std::string& input_name,
                                        const std::set<Fp8BlockCopyKey>& stored,
                                        bool training,
                                        const std::vector<uint64_t>& input_dims) {
    if (outputs.isConditional() || !outputs.expr) return false;
    const PhysicalExpression& expr = *outputs.expr;
    const std::set<uint32_t> inputs = inputNodesNamed(expr, input_name);
    if (inputs.empty()) return false;
    // The input is read as its matrix (itself, or flattened to it) and the matrix only by quantizations.
    const std::set<uint32_t> matrices = matrixNodesOf(expr, inputs, input_dims);
    std::set<uint32_t> quantizations;
    bool only_quantized = true;
    for (uint32_t i = 0; i < expr.nodes.size(); ++i) {
        const ExprNode& node = expr.nodes[i];
        forEachNodeOperandOfKind(node, [&](uint32_t operand, LogicalDependencyKind kind) {
            if (!matrices.contains(operand)) return;
            if (isFp8QuantizeBlocksOp(node.op) && kind == LogicalDependencyKind::Lhs) {
                quantizations.insert(i);
            } else if (!(matrices.contains(i) && inputs.contains(operand))) {
                only_quantized = false;
            }
        });
    }
    if (!only_quantized || quantizations.empty()) return false;
    for (const ExprNode& node : expr.nodes) {
        bool fine = true;
        forEachNodeOperandOfKind(node, [&](uint32_t operand, LogicalDependencyKind kind) {
            if (!quantizations.contains(operand)) return;
            if (node.op != ExprOp::MATMUL || (kind != LogicalDependencyKind::Lhs && kind != LogicalDependencyKind::Rhs)) {
                fine = false;
                return;
            }
            const bool as_lhs = kind == LogicalDependencyKind::Lhs;
            const DataType dtype = elementDTypeOf(expr.nodes[operand]);
            // The forward reads it along its K; the gradient GEMM that reads it, the other way.
            const bool forward_along_rows = as_lhs ? !node.transpose_lhs : node.transpose_rhs;
            const bool gradient_fp8 = as_lhs ? node.matmul_fp8_rhs_gradient : node.matmul_fp8_lhs_gradient;
            if (!stored.contains({forward_along_rows, dtype})) fine = false;
            if (training && (!gradient_fp8 || !stored.contains({!forward_along_rows, dtype}))) fine = false;
        });
        if (!fine) return false;
    }
    return true;
}

std::string fp8BlockCopyName(const std::string& tensor_name, Fp8BlockCopyKey key) {
    return "__thor_fp8_" + tensor_name + (key.along_rows ? "_rows_" : "_columns_") + elementSuffix(key.element_dtype);
}

std::string fp8BlockCopyScalesName(const std::string& tensor_name, Fp8BlockCopyKey key) {
    return fp8BlockCopyName(tensor_name, key) + "_scales";
}

std::optional<std::string> fp8BlockCopySourceName(const std::string& name) {
    const std::string prefix = "__thor_fp8_";
    if (!name.starts_with(prefix)) return std::nullopt;
    for (const char* suffix : {"_rows_e4m3", "_rows_e5m2", "_columns_e4m3", "_columns_e5m2"}) {
        const std::string tail(suffix);
        if (name.size() > prefix.size() + tail.size() && name.ends_with(tail)) {
            return name.substr(prefix.size(), name.size() - prefix.size() - tail.size());
        }
    }
    return std::nullopt;
}

std::set<Fp8BlockCopyKey> fp8BlockCopiesReadOfInput(const PhysicalOutputs& outputs,
                                                    const std::string& input_name,
                                                    bool training,
                                                    const std::vector<uint64_t>& input_dims) {
    std::set<Fp8BlockCopyKey> copies;
    if (outputs.isConditional() || !outputs.expr) return copies;
    const PhysicalExpression& expr = *outputs.expr;
    const std::set<uint32_t> matrices = matrixNodesOf(expr, inputNodesNamed(expr, input_name), input_dims);
    const auto quantizesInput = [&](uint32_t node) {
        return node < expr.nodes.size() && isFp8QuantizeBlocksOp(expr.nodes[node].op) && matrices.contains(expr.nodes[node].lhs);
    };
    for (const ExprNode& node : expr.nodes) {
        if (node.op != ExprOp::MATMUL) continue;
        // lhs: K runs along its rows unless it is transposed; rhs: down its columns unless it is transposed. The
        // gradient GEMM that reads an operand reads it the other way.
        if (quantizesInput(node.lhs)) {
            const DataType dtype = elementDTypeOf(expr.nodes[node.lhs]);
            copies.insert({!node.transpose_lhs, dtype});
            if (training && node.matmul_fp8_rhs_gradient) copies.insert({node.transpose_lhs, dtype});
        }
        if (quantizesInput(node.rhs)) {
            const DataType dtype = elementDTypeOf(expr.nodes[node.rhs]);
            copies.insert({node.transpose_rhs, dtype});
            if (training && node.matmul_fp8_lhs_gradient) copies.insert({!node.transpose_rhs, dtype});
        }
    }
    return copies;
}

PhysicalOutputs withFp8BlockCopyOutputs(const PhysicalOutputs& outputs, const std::string& output_name, const std::set<Fp8BlockCopyKey>& copies) {
    if (outputs.isConditional() || !outputs.expr) {
        throw std::invalid_argument("withFp8BlockCopyOutputs: a conditional expression stores no FP8 copies.");
    }
    uint32_t matrix = UINT32_MAX;
    for (const NamedOutput& output : outputs.outputs) {
        if (output.name == output_name) matrix = output.node_idx;
    }
    if (matrix == UINT32_MAX) {
        throw std::invalid_argument("withFp8BlockCopyOutputs: the expression has no output '" + output_name + "'.");
    }
    PhysicalOutputs result = outputs;
    result.expr = std::make_shared<PhysicalExpression>(*outputs.expr);
    PhysicalExpression& expr = *result.expr;
    for (const Fp8BlockCopyKey& key : copies) {
        // As Expression::fp8BlockCopy / fp8BlockScales make them.
        ExprNode values{};
        values.op = key.along_rows ? ExprOp::FP8_BLOCKS_ALONG_ROWS : ExprOp::FP8_BLOCKS_ALONG_COLUMNS;
        values.lhs = matrix;
        values.output_dtype = key.element_dtype;
        values.compute_dtype = DataType::FP32;
        ExprNode scales{};
        scales.op = key.along_rows ? ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS : ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS;
        scales.lhs = matrix;
        scales.output_dtype = DataType::UINT8;
        scales.compute_dtype = DataType::UINT8;
        expr.nodes.push_back(std::move(values));
        result.outputs.push_back(NamedOutput{fp8BlockCopyName(output_name, key), static_cast<uint32_t>(expr.nodes.size() - 1), {}});
        expr.nodes.push_back(std::move(scales));
        result.outputs.push_back(NamedOutput{fp8BlockCopyScalesName(output_name, key), static_cast<uint32_t>(expr.nodes.size() - 1), {}});
    }
    return result;
}

PhysicalOutputs withStoredFp8BlockInputs(const PhysicalOutputs& outputs,
                                         const std::string& input_name,
                                         const std::set<Fp8BlockCopyKey>& copies,
                                         const std::vector<uint64_t>& input_dims) {
    if (outputs.isConditional() || !outputs.expr) {
        throw std::invalid_argument("withStoredFp8BlockInputs: a conditional expression reads no stored FP8 copies.");
    }
    const PhysicalExpression& source = *outputs.expr;
    const std::set<uint32_t> matrices = matrixNodesOf(source, inputNodesNamed(source, input_name), input_dims);
    std::vector<uint32_t> quantizations;
    for (uint32_t i = 0; i < source.nodes.size(); ++i) {
        const ExprNode& node = source.nodes[i];
        if (!isFp8QuantizeBlocksOp(node.op) || !matrices.contains(node.lhs)) continue;
        if (copies.contains({true, elementDTypeOf(node)}) || copies.contains({false, elementDTypeOf(node)})) quantizations.push_back(i);
    }
    if (quantizations.empty()) return outputs;

    // The copies' input nodes go first (a node's operands come before it), and every reference moves past them.
    PhysicalOutputs result = outputs;
    result.expr = std::make_shared<PhysicalExpression>(source);
    PhysicalExpression& expr = *result.expr;
    expr.nodes.clear();
    std::map<std::string, uint32_t> node_of_input;
    const auto addInput = [&](const std::string& name, DataType dtype) {
        ExprNode input{};
        input.op = ExprOp::INPUT;
        input.input_slot = expr.getOrCreateInputSlot(name);
        input.output_dtype = dtype;
        expr.nodes.push_back(std::move(input));
        node_of_input[name] = static_cast<uint32_t>(expr.nodes.size() - 1);
    };
    for (const Fp8BlockCopyKey& key : copies) {
        addInput(fp8BlockCopyName(input_name, key), key.element_dtype);
        addInput(fp8BlockCopyScalesName(input_name, key), DataType::UINT8);
    }
    const uint32_t shift = static_cast<uint32_t>(expr.nodes.size());
    for (const ExprNode& source_node : source.nodes) {
        ExprNode node = source_node;
        forEachNodeReference(node, [&](uint32_t& ref) {
            if (ref != UINT32_MAX) ref += shift;
        });
        expr.nodes.push_back(std::move(node));
    }
    for (const uint32_t q : quantizations) {
        ExprNode& quantize = expr.nodes[q + shift];
        const DataType dtype = elementDTypeOf(quantize);
        for (const bool along_rows : {true, false}) {
            const Fp8BlockCopyKey key{along_rows, dtype};
            if (!copies.contains(key)) continue;
            (along_rows ? quantize.fp8_stored_rows_node : quantize.fp8_stored_columns_node) = node_of_input.at(fp8BlockCopyName(input_name, key));
            (along_rows ? quantize.fp8_stored_rows_scales_node : quantize.fp8_stored_columns_scales_node) =
                node_of_input.at(fp8BlockCopyScalesName(input_name, key));
        }
    }
    for (NamedOutput& output : result.outputs) output.node_idx += shift;
    if (source.output_node != UINT32_MAX) expr.output_node = source.output_node + shift;
    return result;
}

}  // namespace ThorImplementation

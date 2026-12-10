#include "Utilities/Expression/ReshapeSinking.h"

#include <array>
#include <exception>
#include <memory>
#include <optional>
#include <utility>

#include "Utilities/Expression/AutoDiffForwardDims.h"

namespace ThorImplementation {

namespace {

// A pointwise op with operands (isPointwiseOp, less the leaves): it means the same on any reshape of its operands.
bool isMovablePointwiseOp(ExprOp op) {
    return isPointwiseOp(op) && op != ExprOp::INPUT && op != ExprOp::RUNTIME_SCALAR && op != ExprOp::TENSOR_RUNTIME_SCALAR &&
           op != ExprOp::SCALAR_FP;
}

// A reshape with no dtype of its own: its value is its operand's, so an op may read the operand instead.
bool isPlainReshape(const ExprNode& node) {
    return node.op == ExprOp::RESHAPE && node.lhs != UINT32_MAX && !node.output_dtype.has_value() &&
           !node.compute_dtype.has_value() && !node.backward_output_dtype.has_value() && !node.backward_compute_dtype.has_value();
}

uint64_t numel(const std::vector<uint64_t>& dims) {
    uint64_t count = 1;
    for (uint64_t dim : dims) {
        count *= dim;
    }
    return count;
}

// The rebuilt expression and each of its nodes' dims.
struct Rebuild {
    PhysicalExpression expr;
    std::vector<std::vector<uint64_t>> dims;

    uint32_t push(ExprNode node, std::vector<uint64_t> node_dims) {
        expr.nodes.push_back(std::move(node));
        dims.push_back(std::move(node_dims));
        return static_cast<uint32_t>(expr.nodes.size() - 1);
    }

    uint32_t pushReshape(const ExprNode& like, uint32_t operand, const std::vector<uint64_t>& target_dims) {
        ExprNode reshape{};
#ifdef THOR_DEBUG
        reshape.execution_provenance = like.execution_provenance;
#else
        (void)like;
#endif
        reshape.op = ExprOp::RESHAPE;
        reshape.lhs = operand;
        reshape.reshape_dims = target_dims;
        return push(std::move(reshape), target_dims);
    }
};

// node (already renumbered into rebuild) computed on the fold instead, with a reshape back to its own dims on top; the
// index of that reshape, or nullopt when node does not qualify. It qualifies when one operand is a plain reshape to
// node's dims D from a different shape S, and every other operand is a scalar, a plain reshape to D from S, or has
// dims D.
std::optional<uint32_t> tryMoveBelow(Rebuild& rebuild, const ExprNode& node, const std::vector<uint64_t>& node_dims) {
    if (numel(node_dims) <= 1) {
        return std::nullopt;
    }
    const std::array<uint32_t, 3> operands = {node.lhs, node.rhs, node.aux};

    std::optional<std::vector<uint64_t>> fold_dims;
    for (uint32_t operand : operands) {
        if (operand == UINT32_MAX) {
            continue;
        }
        const ExprNode& candidate = rebuild.expr.nodes[operand];
        if (isPlainReshape(candidate) && rebuild.dims[operand] == node_dims && rebuild.dims[candidate.lhs] != node_dims) {
            fold_dims = rebuild.dims[candidate.lhs];
            break;
        }
    }
    if (!fold_dims.has_value()) {
        return std::nullopt;
    }

    enum class Use { Keep, Unfold, Refold };
    std::array<Use, 3> uses = {Use::Keep, Use::Keep, Use::Keep};
    for (size_t i = 0; i < operands.size(); ++i) {
        const uint32_t operand = operands[i];
        if (operand == UINT32_MAX || numel(rebuild.dims[operand]) == 1) {
            continue;
        }
        const ExprNode& candidate = rebuild.expr.nodes[operand];
        if (isPlainReshape(candidate) && rebuild.dims[operand] == node_dims && rebuild.dims[candidate.lhs] == fold_dims.value()) {
            uses[i] = Use::Unfold;
        } else if (rebuild.dims[operand] == node_dims) {
            uses[i] = Use::Refold;
        } else {
            return std::nullopt;  // an operand that broadcasts other than as a scalar
        }
    }

    ExprNode on_fold = node;
    std::array<uint32_t*, 3> fields = {&on_fold.lhs, &on_fold.rhs, &on_fold.aux};
    for (size_t i = 0; i < operands.size(); ++i) {
        if (uses[i] == Use::Unfold) {
            *fields[i] = rebuild.expr.nodes[operands[i]].lhs;
        } else if (uses[i] == Use::Refold) {
            *fields[i] = rebuild.pushReshape(node, operands[i], fold_dims.value());
        }
    }
    const uint32_t on_fold_idx = rebuild.push(std::move(on_fold), fold_dims.value());
    return rebuild.pushReshape(node, on_fold_idx, node_dims);
}

// rebuild's expression without the nodes outputs no longer reach, renumbered in order.
void pruneUnreachable(PhysicalExpression& expr, std::vector<NamedOutput>& outputs) {
    std::vector<uint8_t> reached(expr.nodes.size(), 0);
    std::vector<uint32_t> pending;
    auto reach = [&](uint32_t idx) {
        if (idx != UINT32_MAX && !reached[idx]) {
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
        forEachNodeReference(expr.nodes[idx], [&](uint32_t& ref) { reach(ref); });
    }

    std::vector<uint32_t> renumbered(expr.nodes.size(), UINT32_MAX);
    std::vector<ExprNode> kept;
    kept.reserve(expr.nodes.size());
    for (uint32_t idx = 0; idx < expr.nodes.size(); ++idx) {
        if (!reached[idx]) {
            continue;
        }
        ExprNode node = std::move(expr.nodes[idx]);
        forEachNodeReference(node, [&](uint32_t& ref) {
            if (ref != UINT32_MAX) ref = renumbered[ref];
        });
        renumbered[idx] = static_cast<uint32_t>(kept.size());
        kept.push_back(std::move(node));
    }
    expr.nodes = std::move(kept);
    for (NamedOutput& output : outputs) {
        output.node_idx = renumbered[output.node_idx];
    }
    if (expr.output_node != UINT32_MAX) {
        expr.output_node = renumbered[expr.output_node];
    }
}

// Each stamp input's dims.
std::unordered_map<std::string, std::vector<uint64_t>> dimsOf(const std::unordered_map<std::string, Tensor>& stamp_inputs) {
    std::unordered_map<std::string, std::vector<uint64_t>> input_dims;
    input_dims.reserve(stamp_inputs.size());
    for (const auto& [name, tensor] : stamp_inputs) {
        input_dims.emplace(name, tensor.getDimensions());
    }
    return input_dims;
}

}  // namespace

PhysicalOutputs sinkReshapesBelowPointwiseOps(const PhysicalOutputs& outputs,
                                              const std::unordered_map<std::string, std::vector<uint64_t>>& input_dims) {
    if (!outputs.expr || outputs.isConditional()) {
        return outputs;
    }
    const PhysicalExpression& source = *outputs.expr;
    for (const ExprNode& node : source.nodes) {
        if (node.direct_conv1d_fold_preactivation_node != UINT32_MAX) {
            return outputs;
        }
    }

    std::vector<std::vector<uint64_t>> source_dims;
    try {
        source_dims = autodiff_detail::inferForwardNodeDims(source, input_dims);
    } catch (const std::exception&) {
        return outputs;  // not every input's dims are known: leave the expression as written
    }

    Rebuild rebuild;
    rebuild.expr.inputs = source.inputs;
    rebuild.expr.cuda_kernel_expressions = source.cuda_kernel_expressions;
    std::vector<uint32_t> rebuilt_index(source.nodes.size(), UINT32_MAX);
    bool moved = false;
    bool ordered = true;
    for (uint32_t idx = 0; idx < source.nodes.size(); ++idx) {
        ExprNode node = source.nodes[idx];
        forEachNodeReference(node, [&](uint32_t& ref) {
            if (ref == UINT32_MAX) return;
            if (ref >= idx || rebuilt_index[ref] == UINT32_MAX) {
                ordered = false;
                return;
            }
            ref = rebuilt_index[ref];
        });
        if (!ordered) {
            return outputs;  // operands must come first; never expected
        }
        if (isMovablePointwiseOp(node.op)) {
            const std::optional<uint32_t> moved_idx = tryMoveBelow(rebuild, node, source_dims[idx]);
            if (moved_idx.has_value()) {
                rebuilt_index[idx] = moved_idx.value();
                moved = true;
                continue;
            }
        }
        rebuilt_index[idx] = rebuild.push(std::move(node), source_dims[idx]);
    }
    if (!moved) {
        return outputs;
    }

    PhysicalOutputs result = outputs;
    if (source.output_node != UINT32_MAX) {
        rebuild.expr.output_node = rebuilt_index[source.output_node];
    }
    for (NamedOutput& output : result.outputs) {
        output.node_idx = rebuilt_index[output.node_idx];
    }
    pruneUnreachable(rebuild.expr, result.outputs);
    result.expr = std::make_shared<PhysicalExpression>(std::move(rebuild.expr));
    return result;
}

PhysicalOutputs sinkReshapesBelowPointwiseOps(const PhysicalOutputs& outputs,
                                              const std::unordered_map<std::string, Tensor>& stamp_inputs) {
    return sinkReshapesBelowPointwiseOps(outputs, dimsOf(stamp_inputs));
}

PhysicalOutputs sinkReshapesInUserExpression(const PhysicalOutputs& outputs,
                                             const std::unordered_map<std::string, std::vector<uint64_t>>& input_dims) {
    if (!outputs.expr) {
        return outputs;
    }
    bool has_matmul = false;
    for (const ExprNode& node : outputs.expr->nodes) {
        if (node.op == ExprOp::RAGGED_VALUEWISE_EXTENT) {
            return outputs;
        }
        has_matmul = has_matmul || node.op == ExprOp::MATMUL || node.op == ExprOp::GEMM;
    }
    return has_matmul ? sinkReshapesBelowPointwiseOps(outputs, input_dims) : outputs;
}

PhysicalOutputs sinkReshapesInUserExpression(const PhysicalOutputs& outputs,
                                             const std::unordered_map<std::string, Tensor>& stamp_inputs) {
    return sinkReshapesInUserExpression(outputs, dimsOf(stamp_inputs));
}

}  // namespace ThorImplementation

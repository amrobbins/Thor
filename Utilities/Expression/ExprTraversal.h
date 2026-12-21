#pragma once

// Walks over an expression's graph, along its nodes' operands (anyNodeOperandOfKind, Expression.h). A walk that does not
// follow every operand says where it stops, through two predicates, rather than listing the fields it follows:
//   descend(uint32_t node_idx): whether to go on to the node's operands at all (a custom kernel's output, ...);
//   follow(const ExprNode& consumer, LogicalDependencyKind kind, uint32_t operand): whether to go to one operand, named
//       by its kind (a ragged marker's offsets, ...). The operand is in range when follow sees it.

#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "Utilities/Expression/Expression.h"

namespace ThorImplementation {

struct DescendEverywhere {
    bool operator()(uint32_t) const { return true; }
};

struct FollowEveryOperand {
    bool operator()(const ExprNode&, LogicalDependencyKind, uint32_t) const { return true; }
};

// The operands a fusable op can have. A fused stage, or a fusable region, holds no stage-boundary op, so beyond lhs / rhs
// / aux it can only hold RoPE's effective sequence length and position ids: matmul's alpha / beta / epilogue aux,
// attention's references and a custom kernel's inputs all belong to boundary ops. A walk over a fused stage's expression,
// or one that grows a fusable region, follows these.
inline bool isFusableOperandKind(LogicalDependencyKind kind) {
    switch (kind) {
        case LogicalDependencyKind::Lhs:
        case LogicalDependencyKind::Rhs:
        case LogicalDependencyKind::Aux:
        case LogicalDependencyKind::RopeEffectiveSequenceLength:
        case LogicalDependencyKind::RopePositionIds:
            return true;
        default:
            return false;
    }
}

// What the operand of kind `kind` is to op (ExprOperandRole, ExprOp.h). lhs / rhs / aux / alpha / beta: the op's
// kExprOpInfo row. The family references have one role each, on the ops of their family (ExprNodeFieldOwner): None on
// every other op, which never sets them (validate). Lists every kind and has no default, so a kind added to
// LogicalDependencyKind fails the build here until it has a role.
inline ExprOperandRole exprOperandRole(ExprOp op, LogicalDependencyKind kind) {
    const ExprOpInfo* info = findExprOpInfo(op);
    if (info == nullptr) {
        return ExprOperandRole::None;
    }
    const auto onFamily = [](bool takes_op, ExprOperandRole role) { return takes_op ? role : ExprOperandRole::None; };
    switch (kind) {
        case LogicalDependencyKind::Lhs:
            return info->operand_roles.lhs;
        case LogicalDependencyKind::Rhs:
            return info->operand_roles.rhs;
        case LogicalDependencyKind::Aux:
            return info->operand_roles.aux;
        case LogicalDependencyKind::Alpha:
            return info->operand_roles.alpha;
        case LogicalDependencyKind::Beta:
            return info->operand_roles.beta;
        case LogicalDependencyKind::RopeEffectiveSequenceLength:
            return onFamily(op == ExprOp::ROPE, ExprOperandRole::Structure);
        case LogicalDependencyKind::RopePositionIds:
            return onFamily(op == ExprOp::ROPE, ExprOperandRole::Index);
        case LogicalDependencyKind::AttentionSeqLenQ:
        case LogicalDependencyKind::AttentionSeqLenKv:
        case LogicalDependencyKind::AttentionRaggedOffsetQ:
        case LogicalDependencyKind::AttentionRaggedOffsetKv:
        case LogicalDependencyKind::AttentionPageTableK:
        case LogicalDependencyKind::AttentionPageTableV:
            return onFamily(isAnyAttentionOp(op), ExprOperandRole::Structure);
        case LogicalDependencyKind::AttentionDropoutSeed:
        case LogicalDependencyKind::AttentionDropoutOffset:
            return onFamily(isAnyAttentionOp(op), ExprOperandRole::Control);
        case LogicalDependencyKind::AttentionDescaleQ:
        case LogicalDependencyKind::AttentionDescaleK:
        case LogicalDependencyKind::AttentionDescaleV:
        case LogicalDependencyKind::AttentionDescaleS:
        case LogicalDependencyKind::AttentionScaleS:
        case LogicalDependencyKind::AttentionScaleO:
        case LogicalDependencyKind::AttentionAmaxS:
        case LogicalDependencyKind::AttentionAmaxO:
            return onFamily(isAnyAttentionOp(op), ExprOperandRole::Fp8Scaling);
        case LogicalDependencyKind::MatmulBlockScalesLhs:
        case LogicalDependencyKind::MatmulBlockScalesRhs:
            return onFamily(op == ExprOp::MATMUL, ExprOperandRole::Fp8Scaling);
        case LogicalDependencyKind::Fp8StoredRows:
        case LogicalDependencyKind::Fp8StoredRowsScales:
        case LogicalDependencyKind::Fp8StoredColumns:
        case LogicalDependencyKind::Fp8StoredColumnsScales:
            return onFamily(op == ExprOp::FP8_QUANTIZE_BLOCKS, ExprOperandRole::Fp8Scaling);
        case LogicalDependencyKind::Count:
            // An operand list: a custom kernel's inputs, an einsum's operands (an einsum backward's dOutput and the
            // forward's operands).
            return onFamily(op == ExprOp::CUDA_KERNEL_OUTPUT || isAnyEinsumOp(op), ExprOperandRole::Value);
    }
    return ExprOperandRole::None;
}

struct FollowFusableOperands {
    bool operator()(const ExprNode&, LogicalDependencyKind kind, uint32_t) const { return isFusableOperandKind(kind); }
};

// A ragged marker's rhs is its row partition: launch metadata, not a value a fused kernel computes from.
inline bool isRaggedMarkerPartition(const ExprNode& consumer, LogicalDependencyKind kind) {
    return consumer.op == ExprOp::RAGGED_VALUEWISE_EXTENT && kind == LogicalDependencyKind::Rhs;
}

// lhs / rhs / aux only. The logical-transpose walks (StageBuilders.cpp) follow just these, through stage boundaries too.
struct FollowValueOperands {
    bool operator()(const ExprNode&, LogicalDependencyKind kind, uint32_t) const {
        return kind == LogicalDependencyKind::Lhs || kind == LogicalDependencyKind::Rhs || kind == LogicalDependencyKind::Aux;
    }
};

namespace detail {

// Depth-first preorder from root: a node, then each followed operand's subgraph in operand order, which is the order a
// recursive walk gives. Returns true as soon as stop(node_idx) does.
template <typename Stop, typename Descend, typename Follow>
bool walkPreorder(const PhysicalExpression& expr,
                  uint32_t root,
                  std::unordered_set<uint32_t>& visited,
                  Stop&& stop,
                  Descend&& descend,
                  Follow&& follow) {
    std::vector<uint32_t> stack{root};
    std::vector<uint32_t> operands;
    while (!stack.empty()) {
        const uint32_t node_idx = stack.back();
        stack.pop_back();
        if (node_idx >= expr.nodes.size()) {
            throw std::runtime_error("Expression walk reached node index " + std::to_string(node_idx) + " of an expression with " +
                                     std::to_string(expr.nodes.size()) + " nodes.");
        }
        if (!visited.insert(node_idx).second) {
            continue;
        }
        if (stop(node_idx)) {
            return true;
        }
        if (!descend(node_idx)) {
            continue;
        }
        const ExprNode& node = expr.nodes[node_idx];
        operands.clear();
        forEachNodeOperandOfKind(node, [&](uint32_t operand, LogicalDependencyKind kind) {
            if (operand >= expr.nodes.size()) {
                throw std::runtime_error("Expression node " + std::to_string(node_idx) + " (" + opName(node.op) +
                                         ") has an operand out of range.");
            }
            if (follow(node, kind, operand)) {
                operands.push_back(operand);
            }
        });
        stack.insert(stack.end(), operands.rbegin(), operands.rend());
    }
    return false;
}

}  // namespace detail

// Visits each node reachable from root once, root included, in depth-first preorder. visited holds the nodes already
// visited (a caller that keeps it across calls visits each node once in all); visit(node_idx) runs as a node is first
// reached. Throws on an index out of range, an unset lhs / rhs / aux included.
template <typename Visit, typename Descend = DescendEverywhere, typename Follow = FollowEveryOperand>
void visitReachable(const PhysicalExpression& expr,
                    uint32_t root,
                    std::unordered_set<uint32_t>& visited,
                    Visit&& visit,
                    Descend&& descend = {},
                    Follow&& follow = {}) {
    detail::walkPreorder(
        expr,
        root,
        visited,
        [&](uint32_t node_idx) {
            visit(node_idx);
            return false;
        },
        descend,
        follow);
}

// Whether pred holds for a node reachable from root, root included; stops at the first, in visitReachable's order.
template <typename Pred, typename Descend = DescendEverywhere, typename Follow = FollowEveryOperand>
bool anyReachable(const PhysicalExpression& expr, uint32_t root, Pred&& pred, Descend&& descend = {}, Follow&& follow = {}) {
    std::unordered_set<uint32_t> visited;
    return detail::walkPreorder(expr, root, visited, pred, descend, follow);
}

}  // namespace ThorImplementation

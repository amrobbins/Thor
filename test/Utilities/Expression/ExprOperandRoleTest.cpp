// ExprOperandRole (ExprOp.h, exprOperandRole in ExprTraversal.h): what each operand is to the op that reads it, the one
// table the passes that treat operands differently are to read (plans/Thor_Expression_Review_Plan_2026-12-16.md, A0).
// These tests hold it against the other tables and lists that say the same thing today, so that a disagreement shows
// up here rather than as a pass that quietly does the wrong thing.

#include "Utilities/Expression/AutoDiff.h"
#include "Utilities/Expression/ExprNodeFields.h"
#include "Utilities/Expression/ExprTraversal.h"
#include "Utilities/Expression/Expression.h"

#include "gtest/gtest.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace ThorImplementation;

namespace {

constexpr size_t kReferenceKinds = static_cast<size_t>(LogicalDependencyKind::Count);

std::string kindName(size_t kind) { return kind < kReferenceKinds ? kExprNodeReferenceFieldNames[kind] : "operand_list_nodes"; }

// The owner (THOR_EXPR_NODE_FIELDS' last column) of each reference field, in LogicalDependencyKind order.
std::vector<ExprNodeFieldOwner> referenceFieldOwners() {
    std::unordered_map<std::string, ExprNodeFieldOwner> owner_by_name;
    ExprNode probe{};
    forEachExprNodeField(probe, [&](const ExprNodeFieldInfo& info, const auto&) { owner_by_name.emplace(info.name, info.owner); });
    std::vector<ExprNodeFieldOwner> owners;
    for (size_t kind = 0; kind < kReferenceKinds; ++kind) {
        owners.push_back(owner_by_name.at(kExprNodeReferenceFieldNames[kind]));
    }
    return owners;
}

}  // namespace

TEST(ExprOperandRole, FamilyReferencesHaveRolesExactlyOnTheirFamilysOps) {
    // A reference field owned by one family (matmul's epilogue aux, RoPE's and attention's references) is set on that
    // family's ops only (validate), so its role is not None there and None everywhere else.
    const std::vector<ExprNodeFieldOwner> owners = referenceFieldOwners();
    for (const ExprOpInfo& info : kExprOpInfo) {
        for (size_t kind = 0; kind < kReferenceKinds; ++kind) {
            if (owners[kind] == ExprNodeFieldOwner::Any) {
                continue;
            }
            const bool has_role = exprOperandRole(info.op, static_cast<LogicalDependencyKind>(kind)) != ExprOperandRole::None;
            EXPECT_EQ(has_role, exprNodeFieldOwnerTakesOp(owners[kind], info.op)) << info.name << " " << kindName(kind);
        }
        // The operand list: a custom kernel's inputs and an einsum's operands.
        EXPECT_EQ(exprOperandRole(info.op, LogicalDependencyKind::Count) != ExprOperandRole::None,
                  info.op == ExprOp::CUDA_KERNEL_OUTPUT || isAnyEinsumOp(info.op))
            << info.name;
    }
}

TEST(ExprOperandRole, OperandsTheWalkerVisitsHaveRoles) {
    // anyNodeOperandOfKind passes lhs / rhs / aux as far as the arity goes: each of those has a role.
    for (const ExprOpInfo& info : kExprOpInfo) {
        ExprNode node{};
        node.op = info.op;
        anyNodeOperandOfKind(node, [&](uint32_t, LogicalDependencyKind kind) {
            EXPECT_NE(exprOperandRole(info.op, kind), ExprOperandRole::None) << info.name << " " << kindName(static_cast<size_t>(kind));
            return false;
        });
    }
}

namespace {

// One op reading one INPUT per operand kind it has a role for (lhs / rhs / aux / alpha / beta always, so that a role of
// None is checked too), with the family attributes on that make attention read every reference.
struct ReachProbe {
    PhysicalExpression expr;
    uint32_t op_node = UINT32_MAX;
    std::vector<std::pair<size_t, std::string>> kinds;  // kind, the INPUT's name
};

ReachProbe makeReachProbe(ExprOp op) {
    ReachProbe probe;
    auto addInput = [&](size_t kind) {
        const std::string name = "operand_" + kindName(kind);
        const uint32_t slot = probe.expr.getOrCreateInputSlot(name);
        ExprNode input{};
        input.op = ExprOp::INPUT;
        input.input_slot = slot;
        probe.expr.nodes.push_back(input);
        probe.kinds.emplace_back(kind, name);
        return static_cast<uint32_t>(probe.expr.nodes.size() - 1);
    };

    ExprNode node{};
    node.op = op;
    if (isAnyAttentionOp(op)) {
        node.attention.emplace();
        node.attention->use_bias = true;
        node.attention->use_padding_mask = true;
        node.attention->use_ragged_offsets = true;
        node.attention->use_paged_kv_cache = true;
        node.attention->dropout_probability = 0.25f;
    }
    if (op == ExprOp::ROPE) {
        node.rope.emplace();
    }
    for (size_t kind = 0; kind < kReferenceKinds; ++kind) {
        const bool value_or_scale = kind <= static_cast<size_t>(LogicalDependencyKind::Beta);
        if (value_or_scale || exprOperandRole(op, static_cast<LogicalDependencyKind>(kind)) != ExprOperandRole::None) {
            node.*kExprNodeReferenceFields[kind] = addInput(kind);
        }
    }
    if (op == ExprOp::CUDA_KERNEL_OUTPUT || isAnyEinsumOp(op)) {
        node.operand_list_nodes.push_back(addInput(kReferenceKinds));
    }
    probe.expr.nodes.push_back(node);
    probe.op_node = static_cast<uint32_t>(probe.expr.nodes.size() - 1);
    probe.expr.output_node = probe.op_node;
    return probe;
}

}  // namespace

TEST(ExprOperandRole, AutodiffReachFollowsExactlyTheDifferentiableOperands) {
    // AutoDiff's reverse relevance (computeGradientReach) is read from the roles. Before A1 it was a hand-written switch
    // over ops that also followed attention's structural and dropout references and stochastic rounding's seed, and
    // not a backward-epilogue matmul's epilogue aux. This probe would catch either kind of drift coming back.
    for (const ExprOpInfo& info : kExprOpInfo) {
        if (info.operands == ExprOpOperands::Leaf) {
            continue;  // a leaf reaches by what it is (an input, a constant), not through operands
        }
        const ReachProbe probe = makeReachProbe(info.op);
        for (const auto& [kind, name] : probe.kinds) {
            const bool reached = computeGradientReach(probe.expr, {name}).at(probe.op_node);
            const bool differentiable = isDifferentiableOperandRole(exprOperandRole(info.op, static_cast<LogicalDependencyKind>(kind)));
            EXPECT_EQ(reached, differentiable) << info.name << " " << kindName(kind);
        }
    }
}

TEST(ExprOperandRole, DefaultGradientTargetsLeaveOutStructuralMetadata) {
    // A row partition and an effective sequence length describe the data's layout. Asking for every input's gradient
    // leaves them out; asking for one of them by name is refused.
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression offsets = Expression::input("offsets", DataType::UINT32, DataType::UINT32);
    const Expression lengths = Expression::input("lengths", DataType::UINT32, DataType::UINT32);
    RotaryPositionEmbeddingOptions rope;
    rope.sequence_axis = 1;
    rope.head_dim_axis = 3;
    const Expression rotated =
        x.rotaryPositionEmbeddingWithEffectiveSequenceLength(lengths.cast(DataType::FP32).reduce_max({0}, {}), rope);
    const PhysicalOutputs outputs =
        Expression::outputs({{"segment_sums", x.segmentedReduceSum(offsets)}, {"rotated", rotated}}).physicalOutputs();

    EXPECT_EQ(normalizeBackwardWrtNames(outputs, {}), std::vector<std::string>{"x"});
    EXPECT_EQ(normalizeBackwardWrtNames(outputs, {"x"}), std::vector<std::string>{"x"});
    EXPECT_THROW((void)normalizeBackwardWrtNames(outputs, {"offsets"}), std::runtime_error);
    EXPECT_THROW((void)normalizeBackwardWrtNames(outputs, {"x", "lengths"}), std::runtime_error);
}

TEST(ExprOperandRole, DefaultGradientTargetsLeaveOutInputsWithNoGradientPath) {
    // Indices and a WHERE's condition (and what the condition is computed from) are read, but no gradient flows
    // through them: a default request leaves them out. Asked for by name, each still gets its (zero) gradient.
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression indices = Expression::input("indices", DataType::UINT32, DataType::UINT32);
    const Expression gate = Expression::input("gate", DataType::FP32, DataType::FP32);
    const Expression w = Expression::input("w", DataType::FP32, DataType::FP32);
    const Expression selected = Expression::where(gate > Expression::constantScalar(0.0), w, w * Expression::constantScalar(2.0));
    const PhysicalOutputs outputs =
        Expression::outputs({{"gathered", x.takeAlongAxis(indices, -1)}, {"selected", selected}}).physicalOutputs();

    EXPECT_EQ(normalizeBackwardWrtNames(outputs, {}), (std::vector<std::string>{"x", "w"}));
    EXPECT_EQ(normalizeBackwardWrtNames(outputs, {"indices", "gate"}), (std::vector<std::string>{"indices", "gate"}));
}

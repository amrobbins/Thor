// Which forward values a backward needs kept, and the checks that a backward has them: the retained-output names,
// whether outputs need a linked forward, the conditional-branch retention maps. Split from FusedEquation.cpp.
#include "Utilities/Expression/AutoDiff.h"
#include "Utilities/Expression/ExprTraversal.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/FusedEquationParts.h"

#include <algorithm>
#include <cstdint>
#include <optional>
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

std::string fused_equation_parts::retainedForwardOutputName(uint32_t logical_node_index) {
    return "__thor_retained_forward_output_" + std::to_string(logical_node_index);
}

bool fused_equation_parts::isSavedForwardBackwardInputName(const std::string& name) {
    return name.rfind("__thor_saved_forward_value_", 0) == 0 ||
           name.rfind("__thor_saved_forward_preactivation_", 0) == 0 ||
           name.rfind("__thor_saved_forward_conditional_predicate_", 0) == 0;
}

// A backward that reads a computed forward value binds it as a saved-forward input, built from the real forward. (State
// a forward stage saves beside its output, such as normalization statistics, is found from the forward graph instead:
// forwardStatefulOpParticipatesInRequestedVjp.)
static bool physicalExpressionRequiresLinkedForwardExecution(const PhysicalExpression& expr) {
    for (const NamedInput& input : expr.inputs) {
        if (input.kind == NamedInput::Kind::Tensor && isSavedForwardBackwardInputName(input.name)) {
            return true;
        }
    }
    return false;
}

bool fused_equation_parts::physicalOutputsRequireLinkedForwardExecution(const PhysicalOutputs& outputs) {
    if (outputs.expr && physicalExpressionRequiresLinkedForwardExecution(*outputs.expr)) {
        return true;
    }
    if (!outputs.isConditional()) {
        return false;
    }
    return physicalOutputsRequireLinkedForwardExecution(outputs.conditional->predicate) ||
           physicalOutputsRequireLinkedForwardExecution(outputs.conditional->then_branch) ||
           physicalOutputsRequireLinkedForwardExecution(outputs.conditional->else_branch);
}

// Whether a backward through the forward reads state a forward stage saves beside its output (normalization and
// attention statistics; kExprOpInfo's backward_reads_forward_state), so it must be linked to the real forward. Found
// from the forward graph, not the backward template: the template's rules for those stages are shape-deferred
// placeholders that build no backward operator yet.
bool fused_equation_parts::forwardStatefulOpParticipatesInRequestedVjp(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names,
    const std::optional<std::unordered_map<std::string, std::string>>& upstream_input_names_by_output) {
    if (forward_outputs.isConditional()) {
        // The exact forward predicate is part of backward state. A graph-level
        // conditional backward therefore always belongs to the
        // linked-forward execution contract, even when its branch derivatives
        // otherwise use only roots.
        return true;
    }
    if (!forward_outputs.expr) {
        throw std::runtime_error("Backward execution-contract analysis requires non-null forward expression metadata.");
    }

    const PhysicalExpression& expr = *forward_outputs.expr;
    if (expr.nodes.empty()) {
        return false;
    }

    // The same targets and the same reach as the reverse sweep (AutoDiff.cpp): a gradient flows only through Value
    // operands (ExprOperandRole).
    const std::vector<bool> depends_on_requested_wrt = computeGradientReach(expr, normalizeBackwardWrtNames(forward_outputs, wrt_names));

    std::unordered_map<std::string, uint32_t> output_node_by_name;
    output_node_by_name.reserve(forward_outputs.outputs.size());
    for (const NamedOutput& output : forward_outputs.outputs) {
        if (output.node_idx >= expr.nodes.size()) {
            throw std::runtime_error("Backward execution-contract analysis found a forward output node out of range.");
        }
        output_node_by_name.emplace(output.name, output.node_idx);
    }

    std::vector<uint32_t> stack;
    std::vector<bool> reaches_seeded_output(expr.nodes.size(), false);
    if (upstream_input_names_by_output.has_value()) {
        stack.reserve(upstream_input_names_by_output->size());
        for (const auto& [output_name, upstream_input_name] : upstream_input_names_by_output.value()) {
            (void)upstream_input_name;
            auto output_it = output_node_by_name.find(output_name);
            if (output_it == output_node_by_name.end()) {
                throw std::runtime_error(
                    "Backward execution-contract analysis received an unknown seeded forward output: " + output_name);
            }
            stack.push_back(output_it->second);
        }
    } else {
        stack.reserve(forward_outputs.outputs.size());
        for (const NamedOutput& output : forward_outputs.outputs) {
            stack.push_back(output.node_idx);
        }
    }

    // Gradients flow from a node to its Value and Scale operands only.
    auto push_value_operands = [&](const ExprNode& node) {
        anyNodeOperandOfKind(node, [&](uint32_t parent, LogicalDependencyKind kind) {
            if (parent == UINT32_MAX || !isDifferentiableOperandRole(exprOperandRole(node.op, kind))) {
                return false;
            }
            if (parent >= expr.nodes.size()) {
                throw std::runtime_error("Backward execution-contract analysis found a parent node out of range.");
            }
            if (!reaches_seeded_output[parent]) {
                stack.push_back(parent);
            }
            return false;
        });
    };

    while (!stack.empty()) {
        const uint32_t node_idx = stack.back();
        stack.pop_back();
        if (reaches_seeded_output[node_idx]) {
            continue;
        }
        reaches_seeded_output[node_idx] = true;

        const ExprNode& node = expr.nodes[node_idx];
        // The reverse sweep runs this node's rule, which reads state its forward stage saved (kExprOpInfo).
        if (depends_on_requested_wrt[node_idx] && exprOpBackwardReadsForwardState(node.op)) {
            return true;
        }

        push_value_operands(node);
    }

    return false;
}

ConditionalForwardRetentionMap fused_equation_parts::normalizeConditionalForwardRetentionMap(
    ConditionalForwardRetentionMap requests) {
    for (auto& [path, nodes] : requests) {
        for (uint8_t branch : path) {
            if (branch > 1) {
                throw std::runtime_error("Conditional retained-forward path contains an invalid child selector.");
            }
        }
        std::sort(nodes.begin(), nodes.end());
        nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
    }
    return requests;
}

ConditionalForwardRetentionMap fused_equation_parts::conditionalRetentionChild(
    const ConditionalForwardRetentionMap& requests, uint8_t child) {
    ConditionalForwardRetentionMap result;
    for (const auto& [path, nodes] : requests) {
        if (path.empty()) {
            throw std::runtime_error(
                "Conditional retained-forward request is missing the branch path for a branch-local node.");
        }
        if (path.front() != child) {
            continue;
        }
        ConditionalBranchPath child_path(path.begin() + 1, path.end());
        result.emplace(std::move(child_path), nodes);
    }
    return result;
}

[[noreturn]] void fused_equation_parts::throwStandaloneBackwardRequiresForwardExecution() {
    throw std::runtime_error(
        "This FusedEquation backward requires retained values and/or backend state from its matching real forward "
        "execution and cannot be stamped, compiled for execution, or run standalone. Backward never reconstructs "
        "computed forward state. Use stampForwardBackwardPair() (Python: stamp_forward_backward_pair()) or a "
        "training path that binds retained-forward state.");
}

[[noreturn]] void fused_equation_parts::throwMissingBackwardSavedForwardInput(const std::string& name) {
    throw std::runtime_error(
        "Backward execution is missing retained state from the real forward execution for input '" + name +
        "'. Backward never reconstructs computed forward values. Use stampForwardBackwardPair() "
        "(Python: stamp_forward_backward_pair()) or a training path that binds retained-forward state.");
}

void fused_equation_parts::appendRetainedForwardOutputs(PhysicalOutputs& outputs, const std::vector<uint32_t>& logical_node_indices) {
    if (logical_node_indices.empty()) {
        return;
    }
    if (outputs.isConditional()) {
        throw std::runtime_error("Saved forward-value retention does not yet support conditional PhysicalOutputs.");
    }
    if (!outputs.expr) {
        throw std::runtime_error("Saved forward-value retention requires non-null PhysicalOutputs.expr.");
    }

    std::unordered_set<std::string> output_names;
    output_names.reserve(outputs.outputs.size() + logical_node_indices.size());
    for (const NamedOutput& output : outputs.outputs) {
        output_names.insert(output.name);
    }

    std::unordered_set<uint32_t> public_output_nodes;
    public_output_nodes.reserve(outputs.outputs.size());
    for (const NamedOutput& output : outputs.outputs) {
        public_output_nodes.insert(output.node_idx);
    }

    std::unordered_set<uint32_t> seen_nodes;
    seen_nodes.reserve(logical_node_indices.size());
    for (uint32_t logical_node_index : logical_node_indices) {
        if (logical_node_index >= outputs.expr->nodes.size()) {
            throw std::runtime_error("Saved forward-value retention node index is out of range: " +
                                     std::to_string(logical_node_index) + ".");
        }
        if (!seen_nodes.insert(logical_node_index).second || public_output_nodes.contains(logical_node_index)) {
            // A public output already keeps this logical value live through the end of
            // the forward. stampImpl captures its producer tensor directly, before any
            // caller-requested output copy/cast/materialization, so no hidden alias is
            // needed for that case.
            continue;
        }
        const std::string hidden_name = retainedForwardOutputName(logical_node_index);
        if (output_names.contains(hidden_name)) {
            throw std::runtime_error("Forward output name collides with Thor's retained-forward namespace: " + hidden_name + ".");
        }
        output_names.insert(hidden_name);
        outputs.outputs.push_back(NamedOutput{
            .name = hidden_name,
            .node_idx = logical_node_index,
            .materialization = {},
        });
    }
}

}  // namespace ThorImplementation

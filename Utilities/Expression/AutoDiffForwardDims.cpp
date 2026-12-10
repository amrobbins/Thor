#include "Utilities/Expression/AutoDiffForwardDims.h"

#include <stdexcept>
#include <string>

#include "Utilities/Expression/ExprShapeRules.h"
#define THOR_EXPRESSION_TEST_HOOKS_IMPLEMENTATION
#include "Utilities/Expression/ExpressionTestHooks.h"
#undef THOR_EXPRESSION_TEST_HOOKS_IMPLEMENTATION

namespace ThorImplementation {

namespace autodiff_detail {

std::vector<std::vector<uint64_t>> inferForwardNodeDims(
    const PhysicalExpression& forward_expr,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims) {
    if (!forward_input_dims.has_value()) {
        return {};
    }

    std::unordered_map<uint32_t, std::vector<uint64_t>> input_dims_by_slot;
    for (const NamedInput& input : forward_expr.inputs) {
        // Runtime scalars have no tensor shape to specialize. Callers provide
        // concrete dimensions only for ordinary tensor inputs; requiring a
        // dimension-map entry for a runtime scalar incorrectly rejects valid
        // differentiable graphs such as SDPA dropout seed/offset inputs.
        // A scalar is {1}, as in the other shape walkers and the runtime.
        if (input.kind == NamedInput::Kind::RuntimeScalarFp32 ||
            input.kind == NamedInput::Kind::TensorRuntimeScalar) {
            input_dims_by_slot[input.slot] = {1};
            continue;
        }

        auto it = forward_input_dims->find(input.name);
        if (it == forward_input_dims->end()) {
            throw std::runtime_error("Missing forward input dimensions for autodiff shape specialization input: " + input.name);
        }
        input_dims_by_slot[input.slot] = it->second;
    }

    std::vector<std::vector<uint64_t>> node_dims(forward_expr.nodes.size());
    for (size_t i = 0; i < forward_expr.nodes.size(); ++i) {
        const ExprNode& node = forward_expr.nodes[i];
        switch (node.op) {
            case ExprOp::INPUT: {
                auto it = input_dims_by_slot.find(node.input_slot);
                if (it == input_dims_by_slot.end()) {
                    throw std::runtime_error("Autodiff shape inference missing INPUT dims for slot " + std::to_string(node.input_slot) +
                                             ".");
                }
                node_dims[i] = it->second;
                break;
            }
            // Scalars are {1}, as in the other shape walkers and the runtime (Thor has no rank-0 tensors).
            case ExprOp::RUNTIME_SCALAR:
            case ExprOp::TENSOR_RUNTIME_SCALAR:
            case ExprOp::SCALAR_FP:
                node_dims[i] = {1};
                break;
            default:
                node_dims[i] = inferNodeOutputDims(forward_expr, static_cast<uint32_t>(i), node_dims);
                break;
        }
    }

    return node_dims;
}

}  // namespace autodiff_detail

std::vector<std::vector<uint64_t>> detail::autodiffForwardNodeDimsForTests(
    const PhysicalOutputs& forward, const std::unordered_map<std::string, std::vector<uint64_t>>& forward_input_dims) {
    if (!forward.expr || forward.isConditional()) {
        throw std::runtime_error("autodiffForwardNodeDimsForTests requires one unconditional expression.");
    }
    return autodiff_detail::inferForwardNodeDims(*forward.expr, forward_input_dims);
}

}  // namespace ThorImplementation

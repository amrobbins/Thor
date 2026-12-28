#pragma once

// Planning tests: the execution planner plans dtype-resolved expressions only (it throws otherwise), as FusedEquation
// resolves every node's dtypes from the bound tensors before it compiles. A test that plans an expression directly binds
// its inputs here, as FusedEquation would: each input slot takes the dtype its input node declares, and FP32 where the
// test declared none (the FP32 tensors such a test stands for). An expression the test already resolved is planned as
// it is.

#include <algorithm>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/ExprOp.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/ExpressionTestHooks.h"
#include "Utilities/Expression/GeneralFormLowering.h"

namespace ThorImplementation {

inline PhysicalOutputs resolvedForPlanningTest(const PhysicalOutputs& outputs) {
    if (!outputs.expr) {
        return outputs;  // the planner reports it
    }
    const PhysicalExpression& expr = *outputs.expr;
    bool resolved = true;
    size_t slots = expr.inputs.size();
    for (const ExprNode& node : expr.nodes) {
        resolved = resolved && node.output_dtype.has_value() && node.compute_dtype.has_value() &&
                   (!isInputOp(node.op) || node.input_tensor_dtype.has_value());
        if (isInputOp(node.op)) {
            slots = std::max<size_t>(slots, static_cast<size_t>(node.input_slot) + 1);
        }
    }
    if (resolved) {
        return outputs;
    }
    std::vector<DataType> root_input_dtypes(slots, DataType::FP32);
    for (const ExprNode& node : expr.nodes) {
        if (!isInputOp(node.op)) {
            continue;
        }
        if (node.input_tensor_dtype.has_value()) {
            root_input_dtypes[node.input_slot] = node.input_tensor_dtype.value();
        } else if (node.output_dtype.has_value()) {
            root_input_dtypes[node.input_slot] = node.output_dtype.value();
        }
    }
    PhysicalOutputs resolved_outputs = outputs;
    resolved_outputs.expr = std::make_shared<PhysicalExpression>(expr);
    resolveOutputsDTypesInPlace(resolved_outputs, root_input_dtypes);
    return resolved_outputs;
}

inline std::vector<PhysicalExecutionStage> planStagesForTest(const PhysicalOutputs& outputs) {
    return EquationCompiler::splitAtReductionBoundaries(resolvedForPlanningTest(outputs));
}

// The outputs as a compile that knows its inputs' dims has them: each op that is a broadcast or a reduction at these dims
// lowered to it (GeneralFormLowering.h). Inputs' dtypes as above. True when any was.
inline bool lowerToGeneralFormsForTest(PhysicalOutputs& outputs,
                                       const std::unordered_map<std::string, std::vector<uint64_t>>& input_dims,
                                       bool operands_are_dense = true) {
    const PhysicalOutputs resolved = resolvedForPlanningTest(outputs);
    std::vector<DataType> node_dtypes;
    for (const ExprNode& node : resolved.expr->nodes) {
        node_dtypes.push_back(node.output_dtype.value());
    }
    outputs.expr = std::make_shared<PhysicalExpression>(*outputs.expr);
    const std::vector<std::vector<uint64_t>> node_dims = detail::autodiffForwardNodeDimsForTests(outputs, input_dims);
    return lowerToGeneralForms(*outputs.expr, outputs.outputs, node_dims, node_dtypes, [&](uint32_t) { return !operands_are_dense; });
}

inline detail::EquationCompilerPlanForTests planForTest(const PhysicalOutputs& outputs) {
    return detail::planEquationCompilerForTests(resolvedForPlanningTest(outputs));
}

}  // namespace ThorImplementation

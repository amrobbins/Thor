#include "Utilities/Expression/StageFusion.h"

#include "Utilities/Expression/DirectConvSourceText.h"
#include "Utilities/Expression/FusableKernels.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/StampedStage.h"

#include <algorithm>
#include <cctype>
#include <map>
#include <memory>
#include <stdexcept>

namespace ThorImplementation {
namespace {

uint64_t elementsOf(const std::vector<uint64_t>& dims) {
    uint64_t elements = 1;
    for (const uint64_t dim : dims) elements *= dim;
    return elements;
}

// What a profiler shows of an expression: its first operations.
std::string labelOf(const PhysicalExpression& expr) {
    constexpr size_t kMostOperations = 4;
    std::string label = "expression";
    size_t operations = 0;
    for (const ExprNode& node : expr.nodes) {
        if (node.op == ExprOp::INPUT || node.op == ExprOp::SCALAR_FP || node.op == ExprOp::CAST || operations == kMostOperations) continue;
        ++operations;
        label += '_';
        for (const char c : opName(node.op))
            if (std::isalnum(static_cast<unsigned char>(c)) != 0) label += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return label;
}

}  // namespace

StageFusion CompiledStagePayload::stageFusion(const CompiledExecutionStage& stage,
                                              const std::vector<StageFusionTensor>& inputs,
                                              const std::vector<StageFusionTensor>& outputs) const {
    (void)inputs;
    (void)outputs;
    return StageFusion::no(executionStageKindName(stage.kind) + " stages have not opted in to fusing");
}

StageFusion StampedStage::stageFusion(const CompiledExecutionStage& stage,
                                      const std::vector<StageFusionTensor>& inputs,
                                      const std::vector<StageFusionTensor>& outputs) const {
    return stage.payload->stageFusion(stage, inputs, outputs);
}

// Any emitted expression that is one value an element of FP32, FP16 or BF16 tensors: its inputs of the outputs' dims, or
// a value a channel (the last dim).
StageFusion CompiledEquation::stageFusion(const CompiledExecutionStage& stage,
                                          const std::vector<StageFusionTensor>& inputs,
                                          const std::vector<StageFusionTensor>& outputs) const {
    if (inputs.size() != stage.expr.inputs.size() || outputs.size() != stage.outputs.size() || outputs.empty())
        throw std::invalid_argument("A fused stage's fusion takes a tensor for each of its inputs and outputs.");
    if (uses_device_runtime_extent) return StageFusion::no("its extent is the batch's (ragged rows)");
    for (const std::vector<StageFusionTensor>* tensors : {&inputs, &outputs})
        for (const StageFusionTensor& tensor : *tensors)
            if (!DirectConvText::isValueDType(tensor.dtype)) return StageFusion::no(tensor.tensor + " is not FP32, FP16 or BF16");
    const std::vector<uint64_t>& dims = outputs.front().dims;
    const uint64_t elements = elementsOf(dims);
    if (dims.empty() || elements == 0) return StageFusion::no("it writes no element");
    const uint64_t channels = dims.back();

    PhysicalOutputs expression;
    expression.expr = std::make_shared<PhysicalExpression>(stage.expr);
    std::map<std::string, FusableTensor> by_input, by_output;
    for (NamedInput& input : expression.expr->inputs) {
        if (input.slot >= inputs.size()) throw std::invalid_argument("A fused stage's input slot is out of range.");
        const StageFusionTensor& tensor = inputs[input.slot];
        const uint64_t count = elementsOf(tensor.dims);
        // Rows and columns of one size broadcast otherwise than their count says: a channel's value is of the last dim.
        const bool by_channel = count == channels && !tensor.dims.empty() && tensor.dims.back() == channels;
        if (count != elements && !by_channel) return StageFusion::no(tensor.tensor + " is neither of the outputs' elements nor a value a channel");
        input.name = "in" + std::to_string(input.slot);
        by_input[input.name] = {tensor.tensor, tensor.dtype, count};
    }
    for (size_t o = 0; o < outputs.size(); ++o) {
        if (outputs[o].dims != dims) return StageFusion::no("its outputs' dims differ");
        if (stage.outputs[o].materialized_layout != MaterializedTensorLayout::RowMajor) return StageFusion::no(outputs[o].tensor + " is stored transposed");
        const std::string name = "out" + std::to_string(o);
        expression.outputs.push_back({name, stage.outputs[o].local_node_idx, {}});
        by_output[name] = {outputs[o].tensor, outputs[o].dtype, elements};
    }
    try {
        return {{fusablePointwise(labelOf(stage.expr), expression, by_input, by_output, channels)}, {}};
    } catch (const std::invalid_argument& why) {
        return StageFusion::no(why.what());
    }
}

}  // namespace ThorImplementation

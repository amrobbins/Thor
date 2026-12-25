#include "Utilities/Expression/StageFusion.h"

#include "Utilities/Expression/DirectConvSourceText.h"
#include "Utilities/Expression/ExprShapeRules.h"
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

bool isAxesOnly(ExprOp op) { return op == ExprOp::RESHAPE || op == ExprOp::UNSQUEEZE || op == ExprOp::SQUEEZE; }

// Reads the inputs of a pointwise expression through what only gives them other axes (a convolution's bias, unsqueezed to
// [1, 1, 1, K]): such a node becomes the input itself, for the elements and their order are the input's. dims: the inputs',
// by slot. Returns the dims each input is read with, as the operations on it see them: the axes decide what it is spread over.
std::map<uint32_t, std::vector<std::vector<uint64_t>>> readThroughAxes(PhysicalExpression& expr, const std::vector<StageFusionTensor>& inputs,
                                                                       const std::vector<CompiledStageOutput>& outputs) {
    std::vector<std::vector<uint64_t>> dims(expr.nodes.size());  // of the inputs, and of what stands for one
    std::vector<bool> read(expr.nodes.size(), false);
    for (const CompiledStageOutput& output : outputs) read.at(output.local_node_idx) = true;
    for (uint32_t i = 0; i < expr.nodes.size(); ++i) {
        ExprNode& node = expr.nodes[i];
        if (node.op == ExprOp::INPUT) {
            if (node.input_slot < inputs.size()) dims[i] = inputs[node.input_slot].dims;
            continue;
        }
        if (isAxesOnly(node.op) && node.lhs < i && !dims[node.lhs].empty() && node.output_dtype == expr.nodes[node.lhs].output_dtype) {
            dims[i] = inferNodeOutputDims(expr, i, dims);
            node = expr.nodes[node.lhs];
            continue;
        }
        for (const uint32_t operand : {node.lhs, node.rhs, node.aux})
            if (operand < i) read[operand] = true;
    }
    std::map<uint32_t, std::vector<std::vector<uint64_t>>> as_read;
    for (uint32_t i = 0; i < expr.nodes.size(); ++i)
        if (read[i] && !dims[i].empty()) as_read[expr.nodes[i].input_slot].push_back(dims[i]);
    return as_read;
}

// Whether a tensor of `of` is read in `dims` a value a row: it has their first dims, one or more, and 1 for the rest.
bool isOneValueARow(const std::vector<uint64_t>& of, const std::vector<uint64_t>& dims) {
    if (of.size() != dims.size() || of.empty() || of.front() != dims.front()) return false;
    size_t same = 0;
    while (same < of.size() && of[same] == dims[same]) ++same;
    return std::all_of(of.begin() + static_cast<std::ptrdiff_t>(same), of.end(), [](uint64_t dim) { return dim == 1; });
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
// a value a channel (the last dim), which an unsqueeze may have made them, or a value a row: of the outputs' first dims, and 1
// for the others ([B, 1, 1] in [B, H, C]).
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
    // A tensor of one constant (AutoDiff seeds a loss's gradient with ones) is that constant at each element.
    for (ExprNode& node : expression.expr->nodes) {
        if (node.op != ExprOp::FILL) continue;
        node.op = ExprOp::SCALAR_FP;
        node.fill_dims.clear();
    }
    const std::map<uint32_t, std::vector<std::vector<uint64_t>>> as_read = readThroughAxes(*expression.expr, inputs, stage.outputs);
    std::map<std::string, FusableTensor> by_input, by_output;
    for (NamedInput& input : expression.expr->inputs) {
        if (input.slot >= inputs.size()) throw std::invalid_argument("A fused stage's input slot is out of range.");
        const StageFusionTensor& tensor = inputs[input.slot];
        const uint64_t count = elementsOf(tensor.dims);
        // Rows and columns of one size broadcast otherwise than their count says: a channel's value is of the last dim.
        const auto read = as_read.find(input.slot);
        const bool by_channel = count == channels && (read == as_read.end() || std::all_of(read->second.begin(), read->second.end(), [&](const std::vector<uint64_t>& of) {
                                                         return of.back() == channels;
                                                     }));
        const bool by_row = !by_channel && count != elements &&
                            (read == as_read.end() ? isOneValueARow(tensor.dims, dims)
                                                   : std::all_of(read->second.begin(), read->second.end(), [&](const std::vector<uint64_t>& of) { return isOneValueARow(of, dims); }));
        if (count != elements && !by_channel && !by_row) return StageFusion::no(tensor.tensor + " is neither of the outputs' elements nor a value a channel or a row");
        input.name = "in" + std::to_string(input.slot);
        by_input[input.name] = {tensor.tensor, tensor.dtype, count, by_row};
    }
    for (size_t o = 0; o < outputs.size(); ++o) {
        if (outputs[o].dims != dims) return StageFusion::no("its outputs' dims differ");
        if (stage.outputs[o].materialized_layout != MaterializedTensorLayout::RowMajor) return StageFusion::no(outputs[o].tensor + " is stored transposed");
        const std::string name = "out" + std::to_string(o);
        expression.outputs.push_back({name, stage.outputs[o].local_node_idx, {}});
        by_output[name] = {outputs[o].tensor, outputs[o].dtype, elements};
    }
    try {
        return {{fusablePointwise(labelOf(*expression.expr), expression, by_input, by_output, channels)}, {}};
    } catch (const std::invalid_argument& why) {
        return StageFusion::no(why.what());
    }
}

}  // namespace ThorImplementation

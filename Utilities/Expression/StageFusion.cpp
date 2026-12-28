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
#include <optional>
#include <stdexcept>

namespace ThorImplementation {
namespace {

uint64_t elementsOf(const std::vector<uint64_t>& dims) {
    uint64_t elements = 1;
    for (const uint64_t dim : dims) elements *= dim;
    return elements;
}

bool isAxesOnly(ExprOp op) { return op == ExprOp::RESHAPE || op == ExprOp::UNSQUEEZE || op == ExprOp::SQUEEZE; }

// How the elements of a stage's outputs are read in a tensor or a value on their way to one: their axes there.
using Axes = std::vector<KernelStitcher::IndexAxis>;

// The axes in an operand of an operation, of dims `dims`, from those in the operation: an operand's last dims are the
// operation's, or 1 where its elements are repeated. Nothing where an axis is no whole part of the operation's.
std::optional<Axes> axesInOperand(const Axes& axes, const std::vector<uint64_t>& dims, const std::vector<uint64_t>& of_operand) {
    if (of_operand.size() > dims.size()) return std::nullopt;
    Axes in_operand;
    for (auto axis = axes.rbegin(); axis != axes.rend(); ++axis) {
        uint64_t extent = axis->extent, stride = axis->stride;
        if (stride == 0) {
            in_operand.push_back(*axis);
            continue;
        }
        uint64_t inner = 1, inner_of_operand = 1;  // elements of the dims after this one
        for (size_t back = 1; back <= dims.size() && extent > 1; ++back) {
            const uint64_t dim = dims[dims.size() - back], own = back <= of_operand.size() ? of_operand[of_operand.size() - back] : 1;
            if (own != dim && own != 1) return std::nullopt;
            if (stride < inner * dim) {
                if (stride % inner != 0 || inner * dim % stride != 0) return std::nullopt;
                const uint64_t here = std::min(extent, inner * dim / stride);
                if (extent % here != 0) return std::nullopt;
                in_operand.push_back({here, own == 1 ? 0 : stride / inner * inner_of_operand});
                extent /= here;
                stride *= here;
            }
            inner *= dim;
            inner_of_operand *= own;
        }
        if (extent > 1) return std::nullopt;
    }
    std::reverse(in_operand.begin(), in_operand.end());
    return in_operand;
}

// How a pointwise expression reads its inputs: the place in each for an element of the outputs.
struct Reads {
    std::map<uint32_t, KernelStitcher::IndexMap> maps;  // by the input's slot; those it reads
    std::string why_not;
};

// Finds that, for outputs of `dims`, and takes out of the expression what only gives a value other axes or repeats it (a
// convolution's bias unsqueezed to [1, 1, 1, K], an upsampling's broadcast): the value for an element of the outputs is the
// same before it and after it, and only the place of what is read differs. outputs: their nodes, which are renumbered too.
Reads readThroughAxes(PhysicalExpression& expr, const std::vector<StageFusionTensor>& inputs, std::vector<uint32_t>& outputs, const std::vector<uint64_t>& dims) {
    const auto isPassed = [](const ExprNode& node) { return isAxesOnly(node.op) || node.op == ExprOp::BROADCAST_TO; };
    std::vector<std::vector<uint64_t>> dims_of(expr.nodes.size());
    for (uint32_t i = 0; i < expr.nodes.size(); ++i) {
        const ExprNode& node = expr.nodes[i];
        if (node.op == ExprOp::INPUT) {
            if (node.input_slot < inputs.size()) dims_of[i] = inputs[node.input_slot].dims;
        } else if (node.op != ExprOp::SCALAR_FP && node.op != ExprOp::TENSOR_RUNTIME_SCALAR) {
            if (node.op != ExprOp::FILL && node.op != ExprOp::DROPOUT && !isPassed(node) && !isDirectKernelEpilogueOp(node.op)) return {{}, "it holds " + opName(node.op) + ", which is not pointwise"};
            for (const uint32_t operand : {node.lhs, node.rhs, node.aux})
                if (operand != UINT32_MAX && operand >= i) return {{}, "its nodes are not in order"};
            dims_of[i] = inferNodeOutputDims(expr, i, dims_of);
        }
    }
    // A node has one value for an element of the outputs, and so is read at one place for it.
    std::vector<std::optional<Axes>> axes(expr.nodes.size());
    std::string why_not;
    const auto readAt = [&](uint32_t node, const Axes& at) {
        if (axes[node].has_value() && KernelStitcher::indexMapOf(*axes[node]) != KernelStitcher::indexMapOf(at)) why_not = "it reads a value in two ways";
        axes[node] = at;
    };
    Axes natural(dims.size());
    uint64_t inner = 1;
    for (size_t d = dims.size(); d-- > 0; inner *= dims[d]) natural[d] = {dims[d], inner};
    for (const uint32_t output : outputs) {
        if (elementsOf(dims_of.at(output)) != inner) return {{}, "an output is not of its tensor's elements"};
        readAt(output, natural);
    }
    Reads reads;
    for (uint32_t i = static_cast<uint32_t>(expr.nodes.size()); i-- > 0 && why_not.empty();) {
        const ExprNode& node = expr.nodes[i];
        if (!axes[i].has_value()) continue;
        if (node.op == ExprOp::INPUT) {
            const KernelStitcher::IndexMap map = KernelStitcher::indexMapOf(*axes[i]);
            if (const auto [read, is_new] = reads.maps.emplace(node.input_slot, map); !is_new && read->second != map) why_not = "it reads an input in two ways";
            continue;
        }
        if (node.op == ExprOp::DROPOUT) {
            // Its mask is by the element of the value it drops, which must be the kernel's.
            if (elementsOf(dims_of[i]) != inner || KernelStitcher::indexMapOf(*axes[i]) != KernelStitcher::indexMapOf(natural)) return {{}, "it drops elements of a value that it then repeats or moves"};
        }
        for (const uint32_t operand : {node.lhs, node.rhs, node.aux}) {
            if (operand == UINT32_MAX || expr.nodes[operand].op == ExprOp::TENSOR_RUNTIME_SCALAR || expr.nodes[operand].op == ExprOp::FILL || expr.nodes[operand].op == ExprOp::SCALAR_FP) continue;
            const std::optional<Axes> at = isAxesOnly(node.op) ? axes[i] : axesInOperand(*axes[i], dims_of[i], dims_of[operand]);
            if (!at.has_value()) return {{}, "it reads a value at places that are no steps of its elements"};
            readAt(operand, *at);
        }
    }
    if (!why_not.empty()) return {{}, why_not};

    std::vector<uint32_t> now(expr.nodes.size());
    for (uint32_t i = 0; i < expr.nodes.size(); ++i) {
        ExprNode& node = expr.nodes[i];
        now[i] = i;
        for (uint32_t* const operand : {&node.lhs, &node.rhs, &node.aux})
            if (*operand != UINT32_MAX) *operand = now[*operand];
        if (node.op == ExprOp::FILL) {
            // A tensor of one constant (AutoDiff seeds a loss's gradient with ones) is that constant at each element.
            node.op = ExprOp::SCALAR_FP;
            node.fill_dims.clear();
        } else if (isPassed(node)) {
            const uint32_t passed = node.lhs;
            const std::optional<DataType> dtype = node.output_dtype;
            if (!dtype.has_value() || dtype == expr.nodes[passed].output_dtype) {
                now[i] = passed;
                node = expr.nodes[passed];
            } else {  // a reshape to another dtype converts to it
                node = ExprNode{};
                node.op = ExprOp::CAST;
                node.lhs = passed;
                node.output_dtype = dtype;
            }
        }
    }
    for (uint32_t& output : outputs) output = now[output];
    return reads;
}

// What a profiler shows of an expression: its first operations.
std::string labelOf(const PhysicalExpression& expr) {
    constexpr size_t kMostOperations = 4;
    std::string label = "expression";
    size_t operations = 0;
    for (const ExprNode& node : expr.nodes) {
        if (isInputOp(node.op) || node.op == ExprOp::SCALAR_FP || node.op == ExprOp::FILL || node.op == ExprOp::CAST || isAxesOnly(node.op) || operations == kMostOperations) continue;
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

// Any emitted expression that is one value an element of FP32, FP16, BF16 or FP8 tensors, whose inputs it reads an element at a
// time, a value a channel (the last dim), or by a broadcast: a value a row, or what an upsampling by whole factors repeats.
StageFusion CompiledEquation::stageFusion(const CompiledExecutionStage& stage,
                                          const std::vector<StageFusionTensor>& inputs,
                                          const std::vector<StageFusionTensor>& outputs) const {
    if (inputs.size() != stage.expr.inputs.size() || outputs.size() != stage.outputs.size() || outputs.empty())
        throw std::invalid_argument("A fused stage's fusion takes a tensor for each of its inputs and outputs.");
    if (uses_device_runtime_extent) return StageFusion::no("its extent is the batch's (ragged rows)");
    for (const std::vector<StageFusionTensor>* tensors : {&inputs, &outputs})
        for (const StageFusionTensor& tensor : *tensors)
            if (!tensor.number_at.has_value() && !DirectConvText::isValueDType(tensor.dtype) && !DirectConvText::isFp8DType(tensor.dtype)) return StageFusion::no(tensor.tensor + " is not FP32, FP16, BF16 or FP8");
    const std::vector<uint64_t>& dims = outputs.front().dims;
    const uint64_t elements = elementsOf(dims);
    if (dims.empty() || elements == 0) return StageFusion::no("it writes no element");
    const uint64_t channels = dims.back();

    PhysicalOutputs expression;
    expression.expr = std::make_shared<PhysicalExpression>(stage.expr);
    const std::string label = labelOf(stage.expr);
    std::vector<uint32_t> output_nodes;
    for (const CompiledStageOutput& output : stage.outputs) output_nodes.push_back(output.local_node_idx);
    Reads reads;
    try {
        reads = readThroughAxes(*expression.expr, inputs, output_nodes, dims);
    } catch (const std::runtime_error& why) {  // of the shape rules: its tensors have other dims than the expression's
        return StageFusion::no(why.what());
    }
    if (!reads.why_not.empty()) return StageFusion::no(reads.why_not);
    const KernelStitcher::IndexMap by_element = KernelStitcher::indexMapOf({{elements, 1}}), by_channel = KernelStitcher::indexMapOf({{elements / channels, 0}, {channels, 1}});
    std::map<std::string, FusableTensor> by_input, by_output;
    for (NamedInput& input : expression.expr->inputs) {
        if (input.slot >= inputs.size()) throw std::invalid_argument("A fused stage's input slot is out of range.");
        const StageFusionTensor& tensor = inputs[input.slot];
        input.name = "in" + std::to_string(input.slot);
        FusableTensor& of_input = by_input[input.name] = {tensor.tensor, tensor.dtype, elementsOf(tensor.dims), {}};
        if (tensor.number_at.has_value() != (input.kind == NamedInput::Kind::TensorRuntimeScalar)) return StageFusion::no("it takes a runtime scalar that is no integer");
        if (tensor.number_at.has_value()) {
            of_input.map = KernelStitcher::IndexMap{*tensor.number_at, {}};
            continue;
        }
        const auto read = reads.maps.find(input.slot);
        const KernelStitcher::IndexMap map = read != reads.maps.end() ? read->second : KernelStitcher::IndexMap{};
        if (map != by_element && (map != by_channel || channels == 1)) of_input.map = map;
    }
    for (size_t o = 0; o < outputs.size(); ++o) {
        if (outputs[o].dims != dims) return StageFusion::no("its outputs' dims differ");
        if (stage.outputs[o].materialized_layout != MaterializedTensorLayout::RowMajor) return StageFusion::no(outputs[o].tensor + " is stored transposed");
        const std::string name = "out" + std::to_string(o);
        expression.outputs.push_back({name, output_nodes[o], {}});
        by_output[name] = {outputs[o].tensor, outputs[o].dtype, elements, {}};
    }
    try {
        return {{fusablePointwise(label, expression, by_input, by_output, channels)}, {}};
    } catch (const std::invalid_argument& why) {
        return StageFusion::no(why.what());
    }
}

}  // namespace ThorImplementation

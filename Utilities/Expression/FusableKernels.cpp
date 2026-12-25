#include "Utilities/Expression/FusableKernels.h"

#include "Utilities/Expression/CudaSourceEmitter.h"
#include "Utilities/Expression/DirectConv1dEpilogue.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"

#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ThorImplementation {

using KernelStitcher::KernelPort;
using KernelStitcher::KernelSource;
using KernelStitcher::PortAccess;

namespace {

// The dtypes whose values the kernel holds in FP32.
bool isHeldInFp32(DataType dtype) { return dtype == DataType::FP32 || dtype == DataType::FP16 || dtype == DataType::BF16; }

// The expression of one output, whether the planner has resolved its dtypes or not, with every value between its nodes in
// FP32: what Thor's own kernels hold them in by default (defaultFusedPointwiseComputeDType). The output is rounded once,
// at its store, to stored_dtype. Returns why not where the expression asks for something else.
std::string holdInFp32(PhysicalExpression& expr, uint32_t output_node, DataType stored_dtype) {
    std::vector<bool> reached(expr.nodes.size(), false);
    if (output_node >= expr.nodes.size()) return "its output node is out of range";
    reached[output_node] = true;
    for (size_t i = output_node + size_t{1}; i-- > 0;) {
        if (!reached[i]) continue;
        for (const uint32_t parent : {expr.nodes[i].lhs, expr.nodes[i].rhs, expr.nodes[i].aux}) {
            if (parent == UINT32_MAX) continue;
            if (parent >= i) return "its nodes are not in order";
            reached[parent] = true;
        }
    }
    for (size_t i = 0; i < expr.nodes.size(); ++i) {
        ExprNode& node = expr.nodes[i];
        const std::optional<DataType> output = node.output_dtype, compute = node.compute_dtype;
        if (reached[i]) {
            const bool narrows = output.has_value() && output.value() != DataType::FP32 && isHeldInFp32(output.value());
            if (output.has_value() && !isHeldInFp32(output.value()) && output.value() != DataType::BOOLEAN) return "it holds values that are not FP32, FP16 or BF16";
            if (node.op == ExprOp::INPUT) {
                if (narrows && node.input_tensor_dtype.has_value() && node.input_tensor_dtype.value() != output.value()) return "it rounds an input";
            } else if (node.op == ExprOp::CAST) {
                if (output == DataType::BOOLEAN) return "it casts to a boolean";
                if (narrows && (i != output_node || output.value() != stored_dtype)) return "it rounds a value between its operations";
            } else if (node.op != ExprOp::SCALAR_FP && compute.has_value() && compute.value() != DataType::FP32 && compute.value() != DataType::BOOLEAN) {
                return "it asks to compute in " + TensorDescriptor::getElementTypeName(compute.value());
            }
        }
        node.input_tensor_dtype.reset();
        node.output_dtype = node.op == ExprOp::CAST ? std::optional<DataType>(DataType::FP32) : std::nullopt;
        node.compute_dtype.reset();
        node.backward_output_dtype.reset();
        node.backward_compute_dtype.reset();
    }
    expr.output_node = output_node;
    return {};
}

}  // namespace

FusableKernel fusablePointwise(const std::string& label,
                               const PhysicalOutputs& expression,
                               const std::map<std::string, FusableTensor>& inputs,
                               const std::map<std::string, FusableTensor>& outputs,
                               uint64_t channels) {
    const auto refuse = [&](const std::string& why) { throw std::invalid_argument("Fusable pointwise kernel " + label + ": " + why + "."); };
    if (expression.isConditional() || !expression.expr || expression.outputs.empty()) refuse("it is one unconditional expression");
    if (!expression.expr->cuda_kernel_expressions.empty()) refuse("it holds a CUDA kernel expression");
    PhysicalExpression expr = *expression.expr;
    for (const ExprNode& node : expr.nodes)
        if (!isDirectKernelEpilogueOp(node.op)) refuse("it holds " + opName(node.op) + ", which is not pointwise");
    if (inputs.size() != expr.inputs.size() || outputs.size() != expression.outputs.size()) refuse("it has other inputs or outputs than its tensors");

    KernelSource kernel;
    kernel.label = label;
    const uint64_t elements = outputs.begin()->second.elements;
    std::vector<std::string> value_of_slot(expr.inputs.size());
    for (const NamedInput& input : expr.inputs) {
        const auto found = inputs.find(input.name);
        if (found == inputs.end() || input.kind != NamedInput::Kind::Tensor || input.slot >= value_of_slot.size()) refuse("no tensor for its input " + input.name);
        const FusableTensor& tensor = found->second;
        const bool by_row = tensor.by_row && tensor.elements != 0 && tensor.elements < elements && elements % tensor.elements == 0;
        const bool by_channel = !by_row && channels != 0 && tensor.elements == channels && elements != channels;
        if (!by_row && !by_channel && tensor.elements != elements) refuse("its input " + input.name + " is neither of its elements nor of its channels or rows");
        const std::string port = "in" + std::to_string(input.slot);
        value_of_slot[input.slot] = "{" + port + "}";
        kernel.inputs.push_back({port, tensor.tensor, tensor.dtype, by_row ? PortAccess::Row : by_channel ? PortAccess::Channel : PortAccess::Elementwise, tensor.elements});
        if (by_channel) kernel.channels = channels;
    }
    for (size_t o = 0; o < expression.outputs.size(); ++o) {
        const auto found = outputs.find(expression.outputs[o].name);
        if (found == outputs.end() || found->second.elements != elements) refuse("no tensor of its elements for its output " + expression.outputs[o].name);
        const std::string port = "out" + std::to_string(o);
        kernel.outputs.push_back({port, found->second.tensor, found->second.dtype, PortAccess::Elementwise, elements});
        PhysicalExpression of_output = expr;
        if (const std::string why = holdInFp32(of_output, expression.outputs[o].node_idx, found->second.dtype); !why.empty()) refuse(why);
        resolveExpressionDTypesInPlace(of_output, std::vector<DataType>(expr.inputs.size(), DataType::FP32));
        const CudaSourceEmitter::ScalarFragment fragment = CudaSourceEmitter::emitScalarFragment(
            of_output, of_output.output_node, [&](uint32_t slot) { return value_of_slot.at(slot); }, "_o" + std::to_string(o) + "{j}");
        for (const std::string& statement : fragment.statements) kernel.value += statement + " ";
        kernel.value += (o == 0 ? "{" : " {") + port + "} = " + fragment.result + ";";
    }
    // A backward keeps the forward's inputs, read or not: what no value reads is no operand of the kernel.
    std::erase_if(kernel.inputs, [&](const KernelStitcher::KernelPort& port) { return kernel.value.find("{" + port.name + "}") == std::string::npos; });
    return {std::move(kernel), {}};
}

}  // namespace ThorImplementation

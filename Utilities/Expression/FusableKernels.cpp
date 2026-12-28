#include "Utilities/Expression/FusableKernels.h"

#include "Utilities/Expression/CudaSourceEmitter.h"
#include "Utilities/Expression/CudaSourceEmitterInternal.h"
#include "Utilities/Expression/DirectConv1dEpilogue.h"
#include "Utilities/Expression/DirectConvSourceText.h"
#include "Utilities/Expression/DropOutMask.h"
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
bool isHeldInFp32(DataType dtype) { return DirectConvText::isValueDType(dtype) || DirectConvText::isFp8DType(dtype); }

// The expression of one output, whether the planner has resolved its dtypes or not, with every value between its nodes in
// FP32: what Thor's own kernels hold them in by default (defaultFusedPointwiseComputeDType). The output is rounded once,
// at its store, to stored_dtype. is_number: by input slot, whether it is an integer (a dropout's), which stays one. Returns
// why not where the expression asks for something else.
std::string holdInFp32(PhysicalExpression& expr, uint32_t output_node, DataType stored_dtype, const std::vector<bool>& is_number) {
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
        if (reached[i] && !(node.op == ExprOp::INPUT && is_number.at(node.input_slot))) {
            const bool narrows = output.has_value() && output.value() != DataType::FP32 && isHeldInFp32(output.value());
            if (output.has_value() && !isHeldInFp32(output.value()) && output.value() != DataType::BOOLEAN) return "it holds values that are not FP32, FP16, BF16 or FP8";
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
    // A dropout's seed and sequence are integers; nothing else of a fused expression is.
    std::vector<bool> is_number(expr.inputs.size(), false);
    for (const NamedInput& input : expr.inputs) is_number.at(input.slot) = input.kind == NamedInput::Kind::TensorRuntimeScalar;
    bool drops = false;
    for (ExprNode& node : expr.nodes) {
        const bool is_dropout = node.op == ExprOp::DROPOUT;
        drops = drops || is_dropout;
        const auto readsNumber = [&](uint32_t operand) { return operand != UINT32_MAX && expr.nodes.at(operand).op == ExprOp::INPUT && is_number.at(expr.nodes[operand].input_slot); };
        if (node.op == ExprOp::TENSOR_RUNTIME_SCALAR) node.op = ExprOp::INPUT;  // read as the others are
        if (!is_dropout && !isDirectKernelEpilogueOp(node.op)) refuse("it holds " + opName(node.op) + ", which is not pointwise");
        if (node.op != ExprOp::INPUT && (readsNumber(node.lhs) || readsNumber(node.rhs) != is_dropout || readsNumber(node.aux) != is_dropout)) refuse("it computes with an integer");
    }
    if (inputs.size() != expr.inputs.size() || outputs.size() != expression.outputs.size()) refuse("it has other inputs or outputs than its tensors");

    KernelSource kernel;
    kernel.label = label;
    const uint64_t elements = outputs.begin()->second.elements;
    std::vector<std::string> value_of_slot(expr.inputs.size());
    for (const NamedInput& input : expr.inputs) {
        const auto found = inputs.find(input.name);
        if (found == inputs.end() || input.kind == NamedInput::Kind::RuntimeScalarFp32 || input.slot >= value_of_slot.size()) refuse("no tensor for its input " + input.name);
        const FusableTensor& tensor = found->second;
        if (is_number[input.slot] != (tensor.dtype == DataType::INT64) || (is_number[input.slot] && !tensor.map.has_value())) refuse("its input " + input.name + " is no integer at a place, or is one and should not be");
        const bool by_channel = !tensor.map.has_value() && channels != 0 && tensor.elements == channels && elements != channels;
        if (!tensor.map.has_value() && !by_channel && tensor.elements != elements) refuse("its input " + input.name + " is neither of its elements nor of its channels, and has no map");
        const std::string port = "in" + std::to_string(input.slot);
        value_of_slot[input.slot] = "{" + port + "}";
        kernel.inputs.push_back({port, tensor.tensor, tensor.dtype, tensor.map.has_value() ? PortAccess::Mapped : by_channel ? PortAccess::Channel : PortAccess::Elementwise, tensor.elements});
        if (tensor.map.has_value()) kernel.inputs.back().map = *tensor.map;
        if (by_channel) kernel.channels = channels;
    }
    for (size_t o = 0; o < expression.outputs.size(); ++o) {
        const auto found = outputs.find(expression.outputs[o].name);
        if (found == outputs.end() || found->second.elements != elements) refuse("no tensor of its elements for its output " + expression.outputs[o].name);
        const std::string port = "out" + std::to_string(o);
        kernel.outputs.push_back({port, found->second.tensor, found->second.dtype, PortAccess::Elementwise, elements});
        PhysicalExpression of_output = expr;
        if (const std::string why = holdInFp32(of_output, expression.outputs[o].node_idx, found->second.dtype, is_number); !why.empty()) refuse(why);
        std::vector<DataType> input_dtypes(expr.inputs.size(), DataType::FP32);
        for (size_t slot = 0; slot < input_dtypes.size(); ++slot)
            if (is_number[slot]) input_dtypes[slot] = DataType::INT64;
        resolveExpressionDTypesInPlace(of_output, input_dtypes);
        const CudaSourceEmitter::ScalarFragment fragment = CudaSourceEmitter::emitScalarFragment(
            of_output, of_output.output_node, [&](uint32_t slot) { return value_of_slot.at(slot); }, "_o" + std::to_string(o) + "{j}", "{i}");
        for (const std::string& statement : fragment.statements) kernel.value += statement + " ";
        kernel.value += (o == 0 ? "{" : " {") + port + "} = " + fragment.result + ";";
    }
    if (drops) {
        kernel.prelude = dropOutMaskDeviceSource() + "\n";
        kernel.sensitive = true;  // as fusableDropOut's
    }
    auto values = std::make_shared<PointwiseValues>();
    values->expr = expr;
    for (const auto& output : expression.outputs) values->outputs.push_back(output.node_idx);
    // A backward keeps the forward's inputs, read or not: what no value reads is no operand of the kernel.
    std::erase_if(kernel.inputs, [&](const KernelStitcher::KernelPort& port) { return kernel.value.find("{" + port.name + "}") == std::string::npos; });
    return {std::move(kernel), {}, std::move(values)};
}

FusableKernel fusableSpanCopy(const std::string& from, DataType from_dtype, const std::string& to, DataType to_dtype, const ConcatenatedSpan& span, bool apart) {
    if (!isHeldInFp32(from_dtype) || !isHeldInFp32(to_dtype)) throw std::invalid_argument("Fusable span copy: it is of FP32, FP16, BF16 and FP8.");
    if (span.span == 0 || span.offset + span.span > span.slice) throw std::invalid_argument("Fusable span copy: the span is part of a slice.");
    KernelPort own{"own", apart ? to : from, apart ? to_dtype : from_dtype, PortAccess::Elementwise, span.slices * span.span};
    KernelPort packed{"packed", apart ? from : to, apart ? from_dtype : to_dtype, PortAccess::Mapped, span.slices * span.slice};
    packed.map = KernelStitcher::indexMapOf({{span.slices, span.slice}, {span.span, 1}}, span.offset);
    KernelSource kernel;
    kernel.label = apart ? "split" : "concatenate";
    kernel.value = apart ? "{own} = {packed};" : "{packed} = {own};";
    kernel.inputs = {apart ? packed : own};
    kernel.outputs = {apart ? own : packed};
    return {std::move(kernel), {}};
}

FusableKernel fusableSplit(const SplitTensor& split, bool join) {
    const uint64_t elements = split.slices * split.slice;
    KernelSource kernel;
    kernel.label = join ? "join_parts" : "split_parts";
    KernelPort whole{"whole", split.whole, split.dtype, PortAccess::Elementwise, elements};
    std::vector<KernelPort> parts;
    uint64_t offset = 0;
    std::string value;
    for (size_t p = 0; p < split.parts.size(); ++p) {
        const SplitTensor::Part& part = split.parts[p];
        if (part.offset != offset) throw std::invalid_argument("Fusable split: its parts are the whole slice, one after another.");
        if (!isHeldInFp32(part.dtype)) throw std::invalid_argument("Fusable split: it is of FP32, FP16, BF16 and FP8.");
        offset += part.span;
        const std::string name = "part" + std::to_string(p);
        KernelPort& port = parts.emplace_back(KernelPort{name, part.tensor, part.dtype, PortAccess::Part, split.slices * part.span});
        port.part = {split.slice, part.offset, part.span};
        if (!join)
            value += "{" + name + "} = {whole}; ";
        else
            value += (p + 1 < split.parts.size() ? "{" + name + "?} ? " : std::string()) + "{" + name + "}" + (p + 1 < split.parts.size() ? " : " : ";");
    }
    if (offset != split.slice || split.parts.empty() || !isHeldInFp32(split.dtype)) throw std::invalid_argument("Fusable split: its parts are the whole slice, of FP32, FP16, BF16 and FP8.");
    kernel.value = join ? "{whole} = " + value : value;
    kernel.inputs = join ? parts : std::vector<KernelPort>{whole};
    kernel.outputs = join ? std::vector<KernelPort>{whole} : parts;
    return {std::move(kernel), {}};
}

FusableKernel fusableCopy(const std::string& from, const std::string& to, DataType dtype, uint64_t elements) {
    if (!isHeldInFp32(dtype)) throw std::invalid_argument("Fusable copy: it is of FP32, FP16, BF16 and FP8.");
    KernelSource kernel;
    kernel.label = "copy";
    kernel.value = "{y} = {x};";
    kernel.inputs = {{"x", from, dtype, PortAccess::Elementwise, elements}};
    kernel.outputs = {{"y", to, dtype, PortAccess::Elementwise, elements}};
    return {std::move(kernel), {}};
}

FusableKernel fusableDropOut(const std::string& from, const std::string& to, DataType dtype, uint64_t elements, const std::string& numbers, float probability) {
    if (!isHeldInFp32(dtype)) throw std::invalid_argument("Fusable dropout: it is of FP32, FP16, BF16 and FP8.");
    const auto number = [&](const char* name, uint64_t place) {
        KernelPort port{name, numbers, DataType::INT64, PortAccess::Mapped, 2};
        port.map.offset = place;
        return port;
    };
    KernelSource kernel;
    kernel.label = "dropout";
    kernel.inputs = {{"x", from, dtype, PortAccess::Elementwise, elements}};
    kernel.outputs = {{"y", to, dtype, PortAccess::Elementwise, elements}};
    if (probability >= 1.0f) {
        kernel.value = "{y} = 0.0f;";
    } else {
        kernel.inputs.push_back(number("seed", 0));
        kernel.inputs.push_back(number("sequence", 1));
        kernel.prelude = dropOutMaskDeviceSource() + "\n";
        const auto literal = [](float value) { return emitScalarFpLiteral(static_cast<double>(value)); };
        kernel.value = "{y} = thor_dropout_keeps({i}, static_cast<unsigned long long>({seed}), static_cast<unsigned long long>({sequence}), " + literal(probability) + ") ? {x} * " +
                       literal(dropOutKeptScale(probability)) + " : 0.0f;";
    }
    // Ten rounds of multiplications for every four elements: worth a tensor's bytes nearly always, but not known of every loop.
    kernel.sensitive = true;
    return {std::move(kernel), {}};
}

}  // namespace ThorImplementation

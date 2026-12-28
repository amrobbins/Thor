#include "Utilities/Expression/CudnnConvolutionEpilogue.h"

#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusableKernels.h"

#include <algorithm>
#include <functional>
#include <map>
#include <sstream>
#include <utility>

namespace ThorImplementation {
namespace {

using Op = CudnnEpilogue::Op;
using Value = CudnnEpilogue::Value;
using Kind = Value::Kind;

struct Unsupported {
    std::string why;
};

bool isTaken(DataType dtype) { return dtype == DataType::FP32 || dtype == DataType::BF16 || dtype == DataType::FP16; }

std::optional<Op> opOf(ExprOp op) {
    switch (op) {
        case ExprOp::ADD: return Op::Add;
        case ExprOp::SUB: return Op::Subtract;
        case ExprOp::MUL: return Op::Multiply;
        case ExprOp::DIV: return Op::Divide;
        case ExprOp::MAX: return Op::Maximum;
        case ExprOp::MIN: return Op::Minimum;
        case ExprOp::NEG: return Op::Negate;
        case ExprOp::ABS: return Op::Absolute;
        case ExprOp::EXP: return Op::Exponential;
        case ExprOp::LN: return Op::Logarithm;
        case ExprOp::SQRT: return Op::SquareRoot;
        case ExprOp::SIN: return Op::Sine;
        case ExprOp::COS: return Op::Cosine;
        case ExprOp::TAN: return Op::Tangent;
        case ExprOp::FLOOR: return Op::Floor;
        case ExprOp::CEIL: return Op::Ceiling;
        case ExprOp::ERF: return Op::ErrorFunction;
        case ExprOp::SIGMOID: return Op::Sigmoid;
        case ExprOp::TANH: return Op::Tanh;
        default: return std::nullopt;
    }
}

// One kernel's expression written as steps of the epilogue.
class Lowering {
   public:
    Lowering(CudnnEpilogue& epilogue, const PhysicalExpression& expr, std::function<Value(uint32_t slot)> valueOfSlot) : epilogue_(epilogue), expr_(expr), value_of_slot_(std::move(valueOfSlot)) {}

    Value of(uint32_t node) {
        if (const auto found = known_.find(node); found != known_.end()) return found->second;
        const Value value = lowered(node);
        known_.emplace(node, value);
        return value;
    }

   private:
    // Past the conversions, which are none: every value of a fusable kernel is in FP32 (fusablePointwise).
    [[nodiscard]] uint32_t past(uint32_t node) const {
        while (at(node).op == ExprOp::CAST) node = at(node).lhs;
        return node;
    }
    [[nodiscard]] const ExprNode& at(uint32_t node) const {
        if (node >= expr_.nodes.size()) throw Unsupported{"a node is missing"};
        return expr_.nodes[node];
    }
    [[nodiscard]] std::optional<double> constant(uint32_t node) const {
        const ExprNode& found = at(past(node));
        return found.op == ExprOp::SCALAR_FP ? std::optional<double>(found.scalar_fp) : std::nullopt;
    }
    // Of an operation in either order: the other operand, where one is the constant.
    [[nodiscard]] std::optional<uint32_t> beside(const ExprNode& node, double value) const {
        if (constant(node.rhs) == value) return node.lhs;
        if (constant(node.lhs) == value) return node.rhs;
        return std::nullopt;
    }
    // Of x * f(x), in either order: x.
    [[nodiscard]] std::optional<uint32_t> timesItsOwn(const ExprNode& node, ExprOp f) const {
        for (const auto& [x, factor] : {std::pair{node.lhs, node.rhs}, std::pair{node.rhs, node.lhs}})
            if (at(past(factor)).op == f && past(at(past(factor)).lhs) == past(x)) return x;
        return std::nullopt;
    }

    Value step(CudnnEpilogue::Step step) {
        const auto found = std::find(epilogue_.steps.begin(), epilogue_.steps.end(), step);
        if (found != epilogue_.steps.end()) return {Kind::Step, static_cast<size_t>(found - epilogue_.steps.begin()), 0.0F};
        epilogue_.steps.push_back(std::move(step));
        return {Kind::Step, epilogue_.steps.size() - 1, 0.0F};
    }

    Value lowered(uint32_t index) {
        const ExprNode& node = at(index);
        if (node.op == ExprOp::INPUT) return value_of_slot_(node.input_slot);
        if (node.op == ExprOp::CAST) return of(node.lhs);
        if (node.op == ExprOp::SCALAR_FP) return {Kind::Constant, 0, static_cast<float>(node.scalar_fp)};
        if (node.op == ExprOp::MAX)
            if (const std::optional<uint32_t> x = beside(node, 0.0); x.has_value()) return step({Op::Relu, of(*x), {}, {}, 0.0F});
        if (node.op == ExprOp::MIN) {
            // min(max(x, 0), most)
            for (const auto& [bounded, bound] : {std::pair{node.lhs, node.rhs}, std::pair{node.rhs, node.lhs}}) {
                const std::optional<double> most = constant(bound);
                const ExprNode& inner = at(past(bounded));
                if (!most.has_value() || *most <= 0.0 || inner.op != ExprOp::MAX) continue;
                if (const std::optional<uint32_t> x = beside(inner, 0.0); x.has_value()) return step({Op::Relu, of(*x), {}, static_cast<float>(*most), 0.0F});
            }
        }
        if (node.op == ExprOp::MUL) {
            if (const std::optional<uint32_t> x = timesItsOwn(node, ExprOp::NORMCDF); x.has_value()) return step({Op::Gelu, of(*x), {}, {}, 0.0F});
            if (const std::optional<uint32_t> x = timesItsOwn(node, ExprOp::SIGMOID); x.has_value()) return step({Op::Swish, of(*x), {}, {}, 0.0F});
        }
        if (node.op == ExprOp::WHERE) {
            // where(x > 0, x, x * slope)
            const ExprNode &chosen = at(past(node.lhs)), &scaled = at(past(node.aux));
            if (chosen.op == ExprOp::GREATER && constant(chosen.rhs) == 0.0 && past(chosen.lhs) == past(node.rhs) && scaled.op == ExprOp::MUL) {
                for (const auto& [x, slope] : {std::pair{scaled.lhs, scaled.rhs}, std::pair{scaled.rhs, scaled.lhs}})
                    if (past(x) == past(node.rhs) && constant(slope).has_value()) return step({Op::Relu, of(x), {}, {}, static_cast<float>(*constant(slope))});
            }
        }
        const std::optional<Op> op = opOf(node.op);
        if (!op.has_value()) throw Unsupported{"cuDNN's graph has no " + opName(node.op)};
        CudnnEpilogue::Step made{*op, of(node.lhs), {}, {}, 0.0F};
        if (*op <= Op::Minimum) made.b = of(node.rhs);
        if (made.a.kind == Kind::Constant && (!made.b.has_value() || made.b->kind == Kind::Constant)) throw Unsupported{"an operation of constants alone"};
        return step(std::move(made));
    }

    CudnnEpilogue& epilogue_;
    const PhysicalExpression& expr_;
    std::function<Value(uint32_t)> value_of_slot_;
    std::map<uint32_t, Value> known_;
};

}  // namespace

std::string CudnnEpilogue::key() const {
    std::ostringstream key;
    key.precision(9);
    const auto write = [&](const Value& value) {
        key << "sixc"[static_cast<size_t>(value.kind)];
        if (value.kind == Kind::Constant) {
            key << value.constant;
        } else if (value.kind != Kind::Sums) {
            key << value.index;
        }
    };
    for (const Input& input : inputs) key << "in" << static_cast<int>(input.dtype) << (input.by_channel ? "c" : "e") << ';';
    for (const Step& step : steps) {
        key << "op" << static_cast<int>(step.op) << ' ';
        write(step.a);
        if (step.b.has_value()) {
            key << ' ';
            write(*step.b);
        }
        if (step.most.has_value()) key << " most" << *step.most;
        if (step.slope != 0.0F) key << " slope" << step.slope;
        key << ';';
    }
    for (const Output& output : outputs) {
        key << "out" << static_cast<int>(output.dtype) << ' ';
        write(output.value);
        key << ';';
    }
    return key.str();
}

CudnnEpilogueFound cudnnEpilogueOf(const std::vector<FusableKernel>& kernels, const std::string& sums, uint64_t elements, uint64_t channels, const std::set<std::string>& stored) {
    CudnnEpilogue epilogue;
    std::map<std::string, Value> made = {{sums, {Kind::Sums, 0, 0.0F}}};
    try {
        for (const FusableKernel& kernel : kernels) {
            const std::string& label = kernel.source.label;
            if (kernel.values == nullptr || kernel.source.opted_out) return {{}, label + " is no emitted pointwise kernel, or has opted out"};
            const PointwiseValues& values = *kernel.values;
            Lowering lowering(epilogue, values.expr, [&](uint32_t slot) -> Value {
                const std::string port = "in" + std::to_string(slot);
                const auto found = std::find_if(kernel.source.inputs.begin(), kernel.source.inputs.end(), [&](const KernelStitcher::KernelPort& input) { return input.name == port; });
                if (found == kernel.source.inputs.end()) throw Unsupported{label + " reads an input it has no tensor for"};
                if (const auto before = made.find(found->tensor); before != made.end()) {
                    if (found->access != KernelStitcher::PortAccess::Elementwise) throw Unsupported{label + " reads " + found->tensor + " at other places than it is made at"};
                    return before->second;
                }
                const bool by_channel = found->access == KernelStitcher::PortAccess::Channel && found->elements == channels;
                if (!by_channel && (found->access != KernelStitcher::PortAccess::Elementwise || found->elements != elements)) throw Unsupported{label + " reads " + found->tensor + " neither by element nor by channel"};
                if (!isTaken(found->dtype)) throw Unsupported{label + " reads a tensor that is not FP32, BF16 or FP16"};
                const Value input{Kind::Input, epilogue.inputs.size(), 0.0F};
                epilogue.inputs.push_back({found->tensor, found->dtype, by_channel});
                made.emplace(found->tensor, input);
                return input;
            });
            std::map<std::string, Value> results;
            for (size_t o = 0; o < kernel.source.outputs.size(); ++o) {
                const KernelStitcher::KernelPort& port = kernel.source.outputs[o];
                if (port.access != KernelStitcher::PortAccess::Elementwise || port.elements != elements) return {{}, label + " writes at other places than the convolution"};
                const Value value = lowering.of(values.outputs.at(o));
                if (value.kind == Kind::Constant || value.kind == Kind::Input) return {{}, label + " writes nothing of the convolution"};
                results[port.tensor] = value;
                if (!stored.contains(port.tensor)) continue;
                if (!isTaken(port.dtype)) return {{}, label + " writes a tensor that is not FP32, BF16 or FP16"};
                epilogue.outputs.push_back({port.tensor, port.dtype, value});
            }
            for (auto& [tensor, value] : results) made[tensor] = value;
        }
    } catch (const Unsupported& reason) {
        return {{}, reason.why};
    }
    if (epilogue.outputs.empty()) return {{}, "nothing it makes is stored"};
    // Each value written once: two outputs of one would be one tensor of the graph.
    for (size_t a = 0; a < epilogue.outputs.size(); ++a)
        for (size_t b = 0; b < a; ++b)
            if (epilogue.outputs[a].value == epilogue.outputs[b].value) return {{}, "it writes a value twice"};
    return {std::move(epilogue), {}};
}

}  // namespace ThorImplementation

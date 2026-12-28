#include "Utilities/Expression/DirectConv1dEpilogue.h"

#include <cmath>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "Utilities/Expression/AutoDiff.h"
#include "Utilities/Expression/CudaSourceEmitter.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"

namespace ThorImplementation {
namespace {

bool isPointwiseEpilogueOp(ExprOp op) {
    // Exhaustive over ExprOp (no default): a new op fails the build here until it is handled.
    switch (op) {
        case ExprOp::INPUT:
        case ExprOp::SCALAR_FP:
        case ExprOp::ADD:
        case ExprOp::SUB:
        case ExprOp::MUL:
        case ExprOp::DIV:
        case ExprOp::POW:
        case ExprOp::EQUAL:
        case ExprOp::NOT_EQUAL:
        case ExprOp::LESS:
        case ExprOp::LESS_EQUAL:
        case ExprOp::GREATER:
        case ExprOp::GREATER_EQUAL:
        case ExprOp::LOGICAL_AND:
        case ExprOp::LOGICAL_OR:
        case ExprOp::LOGICAL_NOT:
        case ExprOp::CAST:
        case ExprOp::WHERE:
        case ExprOp::NEG:
        case ExprOp::ABS:
        case ExprOp::CEIL:
        case ExprOp::FLOOR:
        case ExprOp::ROUND:
        case ExprOp::TRUNC:
        case ExprOp::SIN:
        case ExprOp::COS:
        case ExprOp::TAN:
        case ExprOp::ASIN:
        case ExprOp::ACOS:
        case ExprOp::ATAN:
        case ExprOp::SINH:
        case ExprOp::COSH:
        case ExprOp::ASINH:
        case ExprOp::ACOSH:
        case ExprOp::ATANH:
        case ExprOp::ERF:
        case ExprOp::ERFC:
        case ExprOp::ERFCX:
        case ExprOp::ERFINV:
        case ExprOp::ERFCINV:
        case ExprOp::TGAMMA:
        case ExprOp::LGAMMA:
        case ExprOp::EXP:
        case ExprOp::EXPM1:
        case ExprOp::EXP2:
        case ExprOp::EXP10:
        case ExprOp::LN:
        case ExprOp::LOG1P:
        case ExprOp::LOG2:
        case ExprOp::LOG10:
        case ExprOp::SQRT:
        case ExprOp::TANH:
        case ExprOp::NORMCDF:
        case ExprOp::SIGMOID:
        case ExprOp::MIN:
        case ExprOp::MAX:
        case ExprOp::MIN_GRAD_LEFT:
        case ExprOp::MIN_GRAD_RIGHT:
        case ExprOp::MAX_GRAD_LEFT:
        case ExprOp::MAX_GRAD_RIGHT:
            return true;
        case ExprOp::RUNTIME_SCALAR:
        case ExprOp::TENSOR_RUNTIME_SCALAR:
        case ExprOp::DIGAMMA:
        case ExprOp::ROPE:
        case ExprOp::SOFTMAX:
        case ExprOp::FILL:
        case ExprOp::RESHAPE:
        case ExprOp::STRIDED_VIEW:
        case ExprOp::STRIDED_VIEW_BACKWARD:
        case ExprOp::UNSQUEEZE:
        case ExprOp::SQUEEZE:
        case ExprOp::TRANSPOSE:
        case ExprOp::TAKE_ALONG_AXIS:
        case ExprOp::MATMUL:
        case ExprOp::GEMM:
        case ExprOp::CONV2D:
        case ExprOp::CONV2D_BACKWARD_DATA:
        case ExprOp::CONV2D_BACKWARD_FILTER:
        case ExprOp::CONV3D:
        case ExprOp::CONV3D_BACKWARD_DATA:
        case ExprOp::CONV3D_BACKWARD_FILTER:
        case ExprOp::REDUCE_SUM:
        case ExprOp::REDUCE_PROD:
        case ExprOp::REDUCE_MIN:
        case ExprOp::REDUCE_MAX:
        case ExprOp::REDUCE_ARGMIN:
        case ExprOp::REDUCE_ARGMAX:
        case ExprOp::REDUCE_MIN_BACKWARD:
        case ExprOp::REDUCE_MAX_BACKWARD:
        case ExprOp::SCAN_MIN_BACKWARD:
        case ExprOp::SCAN_MAX_BACKWARD:
        case ExprOp::SEGMENTED_SCAN_MIN_BACKWARD:
        case ExprOp::SEGMENTED_SCAN_MAX_BACKWARD:
        case ExprOp::REDUCE_AVG:
        case ExprOp::REDUCE_NORM1:
        case ExprOp::REDUCE_NORM2:
        case ExprOp::SCAN:
        case ExprOp::RMSNORM:
        case ExprOp::LAYERNORM:
        case ExprOp::RMSNORM_BACKWARD_X:
        case ExprOp::RMSNORM_BACKWARD_SCALE:
        case ExprOp::ATTENTION:
        case ExprOp::ATTENTION_BACKWARD_Q:
        case ExprOp::ATTENTION_BACKWARD_K:
        case ExprOp::ATTENTION_BACKWARD_V:
        case ExprOp::ATTENTION_BACKWARD_BIAS:
        case ExprOp::EMBEDDING_LOOKUP:
        case ExprOp::CUDA_KERNEL_OUTPUT:
        case ExprOp::EINSUM:
        case ExprOp::EINSUM_BACKWARD:
        case ExprOp::SEGMENTED_SCAN:
        case ExprOp::SEGMENTED_REDUCE_SUM:
        case ExprOp::SEGMENTED_REDUCE_MIN:
        case ExprOp::SEGMENTED_REDUCE_MAX:
        case ExprOp::RAGGED_VALUEWISE_EXTENT:
        case ExprOp::SEGMENTED_REDUCE_MEAN:
        case ExprOp::SEGMENTED_BROADCAST:
        case ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD:
        case ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD:
        case ExprOp::BROADCAST_TO:
        case ExprOp::REDUCE_SUM_SQUARES:
        case ExprOp::RAGGED_SOFTMAX_BACKWARD:
        case ExprOp::LAYERNORM_BACKWARD_X:
        case ExprOp::LAYERNORM_BACKWARD_SCALE:
        case ExprOp::LAYERNORM_BACKWARD_BIAS:
        case ExprOp::STOCHASTIC_ROUND_BF16:
        case ExprOp::STOCHASTIC_ROUND_FP16:
        case ExprOp::STOCHASTIC_ROUND_FP8_E4M3:
        case ExprOp::STOCHASTIC_ROUND_FP8_E5M2:
        case ExprOp::DIRECT_CONV1D:
        case ExprOp::DIRECT_CONV1D_BACKWARD_X:
        case ExprOp::DIRECT_CONV1D_BACKWARD_FILTER:
        case ExprOp::DIRECT_CONV1D_BACKWARD_BIAS:
        case ExprOp::DROPOUT:
        case ExprOp::SCALE_GRADIENT:
        case ExprOp::TAKE_ALONG_AXIS_BACKWARD:
        case ExprOp::POOL:
        case ExprOp::POOL_BACKWARD:
        case ExprOp::UPSAMPLE:
        case ExprOp::UPSAMPLE_BACKWARD:
        case ExprOp::DIRECT_CONVND:
        case ExprOp::DIRECT_CONVND_BACKWARD_X:
        case ExprOp::DIRECT_CONVND_BACKWARD_FILTER:
        case ExprOp::DIRECT_CONVND_BACKWARD_BIAS:
        case ExprOp::FP8_QUANTIZE_BLOCKS:
        case ExprOp::FP8_BLOCKS_ALONG_ROWS:
        case ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS:
        case ExprOp::FP8_BLOCKS_ALONG_COLUMNS:
        case ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS:
            return false;
    }
    throwExprOpOutsideEnum(op, "isPointwiseEpilogueOp");
}

// The derivative AutoDiff writes for a pointwise epilogue may also hold constants with a shape and shape-only aliases,
// all of which the emitter folds or passes through.
bool isPointwiseDerivativeOp(ExprOp op) {
    switch (op) {
        case ExprOp::FILL:
        case ExprOp::RESHAPE:
        case ExprOp::UNSQUEEZE:
        case ExprOp::SQUEEZE:
            return true;
        default:
            return isPointwiseEpilogueOp(op);
    }
}

// The epilogue's physical expression and output node, checked: one tensor input named z, pointwise ops only.
struct EpilogueExpression {
    std::shared_ptr<PhysicalExpression> expr;
    uint32_t output_node = UINT32_MAX;
};

EpilogueExpression checkedEpilogue(const PhysicalOutputs& outputs) {
    if (outputs.isConditional() || !outputs.expr || outputs.outputs.size() != 1) {
        throw std::invalid_argument("A direct Conv1D epilogue must be one unconditional expression with one output.");
    }
    const PhysicalExpression& expr = *outputs.expr;
    if (!expr.cuda_kernel_expressions.empty()) {
        throw std::invalid_argument("A direct Conv1D epilogue cannot contain CUDA kernel expressions.");
    }
    if (expr.inputs.size() != 1 || expr.inputs[0].name != kDirectConv1dEpilogueInput ||
        expr.inputs[0].kind != NamedInput::Kind::Tensor) {
        throw std::invalid_argument(std::string("A direct Conv1D epilogue must have exactly one input, the tensor \"") +
                                    kDirectConv1dEpilogueInput + "\".");
    }
    const uint32_t output_node = outputs.outputs[0].node_idx;
    if (output_node >= expr.nodes.size()) {
        throw std::invalid_argument("A direct Conv1D epilogue's output node is out of range.");
    }
    for (const ExprNode& node : expr.nodes) {
        if (!isPointwiseEpilogueOp(node.op)) {
            throw std::invalid_argument("A direct Conv1D epilogue must be pointwise; it contains " + opName(node.op) +
                                        ".");
        }
    }
    return {outputs.expr, output_node};
}

// The epilogue resolved for an FP32 z. Its values must stay FP32 (or boolean): the kernel's source includes the
// 16-bit headers only for its own dtypes.
PhysicalExpression resolvedEpilogue(const EpilogueExpression& epilogue) {
    PhysicalExpression expr = *epilogue.expr;
    // A deserialized definition names its outputs; the expression's own output node is not set.
    expr.output_node = epilogue.output_node;
    resolveExpressionDTypesInPlace(expr, {DataType::FP32});
    for (const ExprNode& node : expr.nodes) {
        for (const std::optional<DataType>& dtype : {node.output_dtype, node.compute_dtype}) {
            if (dtype.has_value() && dtype.value() != DataType::FP32 && dtype.value() != DataType::BOOLEAN) {
                throw std::invalid_argument("A direct Conv1D epilogue must compute in FP32; it contains a " +
                                            TensorDescriptor::getElementTypeName(dtype.value()) + " value.");
            }
        }
    }
    return expr;
}

bool isIdentityEpilogue(const EpilogueExpression& epilogue) {
    const ExprNode& node = epilogue.expr->nodes[epilogue.output_node];
    return node.op == ExprOp::INPUT && (!node.output_dtype.has_value() || node.output_dtype.value() == DataType::FP32);
}

std::string floatLiteral(double value) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument("A direct Conv1D constant bias must be finite.");
    }
    std::ostringstream ss;
    ss.precision(9);
    ss << std::scientific << static_cast<float>(value) << "f";
    return ss.str();
}

}  // namespace

bool isDirectKernelEpilogueOp(ExprOp op) { return isPointwiseEpilogueOp(op); }

std::string directConv1dEpilogueJson(const Expression& epilogue) {
    const ExpressionDefinition definition = ExpressionDefinition::fromOutputs(Expression::outputs({{"y", epilogue}}));
    const EpilogueExpression checked = checkedEpilogue(definition.outputs);
    (void)resolvedEpilogue(checked);
    if (isIdentityEpilogue(checked)) {
        return {};
    }
    return definition.architectureJson().dump();
}

namespace {

DirectConv1d::Epilogue kernelEpilogue(const std::optional<PhysicalOutputs>& epilogue, const DirectConv1dBias& bias) {
    DirectConv1d::Epilogue kernel_epilogue;
    std::string z = "{acc}";
    if (const DataType* bias_dtype = std::get_if<DataType>(&bias)) {
        kernel_epilogue.channel_operands = {*bias_dtype};
        kernel_epilogue.bias_operand = 0;
        z = "({acc} + {e0})";
    } else if (const double constant = std::get<double>(bias); constant != 0.0) {
        z = "({acc} + " + floatLiteral(constant) + ")";
    }
    if (!epilogue.has_value()) {
        kernel_epilogue.result = z;
        return kernel_epilogue;
    }

    const EpilogueExpression checked = checkedEpilogue(epilogue.value());
    const PhysicalExpression expr = resolvedEpilogue(checked);

    // z once per value, then the epilogue over it. Names carry the value's suffix ({j}) so the P values of a packet
    // do not collide.
    kernel_epilogue.statements.push_back("const float dc1z{j} = " + z + ";");
    const CudaSourceEmitter::ScalarFragment fragment =
        CudaSourceEmitter::emitScalarFragment(expr, checked.output_node, [](uint32_t) { return std::string("dc1z{j}"); }, "_dc1{j}");
    kernel_epilogue.statements.insert(kernel_epilogue.statements.end(), fragment.statements.begin(), fragment.statements.end());
    kernel_epilogue.result = fragment.result;

    // The backward's derivative d result / d z (= d result / d {acc}): AutoDiff of the epilogue with a seed of 1, z a
    // value of shape [1].
    PhysicalOutputs forward = epilogue.value();
    forward.expr = std::make_shared<PhysicalExpression>(expr);
    const std::string seed = "__direct_conv1d_epilogue_seed";
    const BackwardBuildResult built = buildBackwardOutputsWithForwardValueRequirements(
        forward, {kDirectConv1dEpilogueInput}, seed, std::unordered_map<std::string, std::vector<uint64_t>>{{kDirectConv1dEpilogueInput, {1}}});
    const PhysicalOutputs& backward = built.outputs;
    if (backward.isConditional() || !backward.expr || backward.outputs.size() != 1) {
        throw std::invalid_argument("A direct Conv1D epilogue's derivative must be one expression.");
    }
    PhysicalExpression derivative = *backward.expr;
    derivative.output_node = backward.outputs[0].node_idx;
    if (derivative.output_node >= derivative.nodes.size() || !derivative.cuda_kernel_expressions.empty()) {
        throw std::invalid_argument("A direct Conv1D epilogue's derivative is malformed.");
    }
    // Forward values the derivative reads (the epilogue's output, for tanh): the forward statements again, under names
    // of their own, at the backward's z.
    std::unordered_map<std::string, std::string> forward_value_by_input;
    for (const ForwardValueRequirement& requirement : built.forward_value_requirements) {
        if (requirement.kind != ForwardValueRequirementKind::NodeOutput || !requirement.conditional_branch_path.empty() ||
            requirement.forward_node_index >= expr.nodes.size()) {
            throw std::invalid_argument("A direct Conv1D epilogue's derivative needs a forward value the kernel cannot supply.");
        }
        forward_value_by_input.emplace(requirement.backward_input_name,
                                       "t" + std::to_string(requirement.forward_node_index) + "_dc1f{j}");
    }
    kernel_epilogue.derivative_statements.push_back("const float dc1dz{j} = " + z + ";");
    if (!forward_value_by_input.empty()) {
        const CudaSourceEmitter::ScalarFragment forward_fragment = CudaSourceEmitter::emitScalarFragment(
            expr, checked.output_node, [](uint32_t) { return std::string("dc1dz{j}"); }, "_dc1f{j}");
        kernel_epilogue.derivative_statements.insert(kernel_epilogue.derivative_statements.end(),
                                                     forward_fragment.statements.begin(),
                                                     forward_fragment.statements.end());
    }
    std::vector<std::string> slot_value(derivative.inputs.size());
    for (const NamedInput& input : derivative.inputs) {
        if (input.slot >= slot_value.size() || input.kind != NamedInput::Kind::Tensor) {
            throw std::invalid_argument("A direct Conv1D epilogue's derivative has an unexpected input.");
        }
        if (input.name == kDirectConv1dEpilogueInput) {
            slot_value[input.slot] = "dc1dz{j}";
        } else if (input.name == seed) {
            slot_value[input.slot] = "1.0f";
        } else if (const auto it = forward_value_by_input.find(input.name); it != forward_value_by_input.end()) {
            slot_value[input.slot] = it->second;
        } else {
            throw std::invalid_argument("A direct Conv1D epilogue's derivative reads " + input.name + ", which the kernel cannot supply.");
        }
    }
    for (const ExprNode& node : derivative.nodes) {
        if (!isPointwiseDerivativeOp(node.op)) {
            throw std::invalid_argument("A direct Conv1D epilogue's derivative must be pointwise; it contains " + opName(node.op) + ".");
        }
    }
    resolveExpressionDTypesInPlace(derivative, std::vector<DataType>(derivative.inputs.size(), DataType::FP32));
    const CudaSourceEmitter::ScalarFragment derivative_fragment = CudaSourceEmitter::emitScalarFragment(
        derivative, derivative.output_node, [&](uint32_t slot) { return slot_value.at(slot); }, "_dc1d{j}");
    kernel_epilogue.derivative_statements.insert(kernel_epilogue.derivative_statements.end(),
                                                 derivative_fragment.statements.begin(),
                                                 derivative_fragment.statements.end());
    kernel_epilogue.derivative = derivative_fragment.result;

    // The derivative from the result alone, for a backward that has y and not z (a fold's, DerivativeFrom::RESULT).
    // Where the derivative above reads the epilogue's result and not z (tanh; a constant), it is that expression at y.
    // z is always among the derivative's inputs, read or not: what is emitted says whether it is read.
    bool reads_only_the_result = true;
    for (const ForwardValueRequirement& requirement : built.forward_value_requirements) {
        reads_only_the_result = reads_only_the_result && requirement.forward_node_index == checked.output_node;
    }
    if (reads_only_the_result) {
        const std::string z_marker = "{z}";
        std::vector<std::string> result_slot_value(derivative.inputs.size());
        for (const NamedInput& input : derivative.inputs) {
            result_slot_value[input.slot] = input.name == seed ? "1.0f" : input.name == kDirectConv1dEpilogueInput ? z_marker : "{y}";
        }
        const CudaSourceEmitter::ScalarFragment result_fragment = CudaSourceEmitter::emitScalarFragment(
            derivative, derivative.output_node, [&](uint32_t slot) { return result_slot_value.at(slot); }, "_dc1r{j}");
        bool reads_z = result_fragment.result.find(z_marker) != std::string::npos;
        for (const std::string& statement : result_fragment.statements) {
            reads_z = reads_z || statement.find(z_marker) != std::string::npos;
        }
        if (!reads_z) {
            kernel_epilogue.result_derivative_statements = result_fragment.statements;
            kernel_epilogue.result_derivative = result_fragment.result;
            return kernel_epilogue;
        }
    }
    // max(z, 0): the result is positive exactly where z is (but for a positive z that rounds to zero when it is
    // stored). At z == 0 this is 0 where the derivative above is 0.5 (a tie of max): y does not tell z == 0 from z < 0.
    const ExprNode& output = expr.nodes[checked.output_node];
    if (output.op == ExprOp::MAX && output.lhs < expr.nodes.size() && output.rhs < expr.nodes.size()) {
        const ExprNode& a = expr.nodes[output.lhs];
        const ExprNode& b = expr.nodes[output.rhs];
        const auto isZero = [](const ExprNode& node) { return node.op == ExprOp::SCALAR_FP && node.scalar_fp == 0.0; };
        if ((a.op == ExprOp::INPUT && isZero(b)) || (b.op == ExprOp::INPUT && isZero(a))) {
            kernel_epilogue.result_derivative = "({y} > 0.0f ? 1.0f : 0.0f)";
            return kernel_epilogue;
        }
    }
    // Another activation whose result gives its derivative. The epilogue does not know the dtype y is stored in: only where
    // that makes no difference.
    const std::optional<GradientAtResult> at_result = gradientAtResult(expr, checked.output_node, DataType::FP32);
    if (at_result.has_value() && expr.nodes[at_result->operand].op == ExprOp::INPUT &&
        at_result == gradientAtResult(expr, checked.output_node, DataType::BF16) &&
        at_result == gradientAtResult(expr, checked.output_node, DataType::FP16)) {
        if (const auto* bounded = std::get_if<GradientAtResult::Bounded>(&at_result->derivative)) {
            std::string within;
            if (bounded->lower.has_value()) within += "{y} > " + floatLiteral(*bounded->lower);
            if (bounded->upper.has_value()) within += (within.empty() ? "" : " && ") + ("{y} < " + floatLiteral(*bounded->upper));
            kernel_epilogue.result_derivative = "(" + within + " ? 1.0f : 0.0f)";
        } else {
            const auto& exponential = std::get<GradientAtResult::Exponential>(at_result->derivative);
            kernel_epilogue.result_derivative =
                "({y} > 0.0f ? " + floatLiteral(exponential.slope) + " : {y} + " + floatLiteral(exponential.alpha) + ")";
        }
    }
    return kernel_epilogue;
}

}  // namespace

DirectConv1d::Epilogue directConv1dKernelEpilogue(const std::string& epilogue_json, const DirectConv1dBias& bias) {
    if (epilogue_json.empty()) {
        return kernelEpilogue(std::nullopt, bias);
    }
    return kernelEpilogue(ExpressionDefinition::deserialize(nlohmann::json::parse(epilogue_json)).outputs, bias);
}

bool directConv1dFoldBackwardNeedsPreactivation(const std::string& epilogue_json, const DirectConv1dBias& bias) {
    if (epilogue_json.empty()) {
        return false;
    }
    const DirectConv1d::Epilogue epilogue = directConv1dKernelEpilogue(epilogue_json, bias);
    return !epilogue.derivative.empty() && epilogue.result_derivative.empty();
}

DirectConv1d::Epilogue directConv1dKernelEpilogue(const Expression& epilogue, const DirectConv1dBias& bias) {
    PhysicalOutputs outputs = Expression::outputs({{"y", epilogue}}).physicalOutputs();
    if (outputs.expr && outputs.expr->nodes.size() == 1 && outputs.expr->nodes[0].op == ExprOp::INPUT) {
        return kernelEpilogue(std::nullopt, bias);  // z itself
    }
    return kernelEpilogue(outputs, bias);
}

}  // namespace ThorImplementation

#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Common/GpuMemoryDiagnostics.h"
#include "Utilities/Common/PlanTemporaryArena.h"
#include "Utilities/Common/RoundingSetting.h"
#include "Utilities/Common/ReusableEventPool.h"
#include <optional>
#include <array>
#include <algorithm>

#include "Utilities/Expression/AutoDiff.h"
#include "Utilities/Expression/BatchedMatmulPlan.h"
#include "Utilities/Expression/CudaSourceEmitter.h"
#include "Utilities/Expression/CudaKernelExpression.h"
#include "Utilities/Expression/EquationCompiler.h"
#define THOR_EXPRESSION_TEST_HOOKS_IMPLEMENTATION
#include "Utilities/Expression/ExpressionTestHooks.h"
#undef THOR_EXPRESSION_TEST_HOOKS_IMPLEMENTATION
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/StampedEquation.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasMatrixMultiply.h"
#include "Utilities/TensorOperations/Ragged/RowPartitionDTypePolicy.h"
#include "Utilities/TensorOperations/Ragged/PaddedRaggedSequence.h"
#include "Utilities/Exceptions.h"

#include <cuda_runtime.h>

#include <functional>
#include <limits>
#include <queue>
#include <stdexcept>
#include <sstream>
#include "DeepLearning/Implementation/ThorError.h"

using namespace std;
using DataType = ThorImplementation::DataType;

namespace ThorImplementation {

static std::string retainedForwardOutputName(uint32_t logical_node_index) {
    return "__thor_retained_forward_output_" + std::to_string(logical_node_index);
}

static bool isSavedForwardBackwardInputName(const std::string& name) {
    return name.rfind("__thor_saved_forward_value_", 0) == 0 ||
           name.rfind("__thor_saved_forward_matmul_epilogue_aux_", 0) == 0 ||
           name.rfind("__thor_saved_forward_conditional_predicate_", 0) == 0;
}

static bool physicalExpressionRequiresLinkedForwardExecution(const PhysicalExpression& expr) {
    for (const NamedInput& input : expr.inputs) {
        if (input.kind == NamedInput::Kind::Tensor && isSavedForwardBackwardInputName(input.name)) {
            return true;
        }
    }

    for (const ExprNode& node : expr.nodes) {
        switch (node.op) {
            case ExprOp::RMSNORM_BACKWARD_X:
            case ExprOp::RMSNORM_BACKWARD_SCALE:
            case ExprOp::LAYERNORM_BACKWARD_X:
            case ExprOp::LAYERNORM_BACKWARD_SCALE:
            case ExprOp::LAYERNORM_BACKWARD_BIAS:
            case ExprOp::ATTENTION_BACKWARD_Q:
            case ExprOp::ATTENTION_BACKWARD_K:
            case ExprOp::ATTENTION_BACKWARD_V:
            case ExprOp::ATTENTION_BACKWARD_BIAS:
                return true;
            default:
                break;
        }
    }
    return false;
}

static bool physicalOutputsRequireLinkedForwardExecution(const PhysicalOutputs& outputs) {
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

// Deferred-shape AutoDiff can intentionally postpone construction of backend
// backward operators such as RMSNormBackward until runtime shapes are known.
// Detect those real-forward-state dependencies from the original forward DAG so
// the linked-forward execution contract does not mistake a shape-deferred
// placeholder VJP for a genuinely standalone one.
static bool forwardStatefulOpParticipatesInRequestedVjp(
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

    std::unordered_set<std::string> requested_wrt_names;
    if (wrt_names.empty()) {
        for (const NamedInput& input : expr.inputs) {
            if (input.kind == NamedInput::Kind::Tensor) {
                requested_wrt_names.insert(input.name);
            }
        }
    } else {
        requested_wrt_names.insert(wrt_names.begin(), wrt_names.end());
    }

    std::unordered_map<uint32_t, std::string> tensor_input_name_by_slot;
    tensor_input_name_by_slot.reserve(expr.inputs.size());
    for (const NamedInput& input : expr.inputs) {
        if (input.kind == NamedInput::Kind::Tensor) {
            tensor_input_name_by_slot.emplace(input.slot, input.name);
        }
    }

    std::vector<bool> depends_on_requested_wrt(expr.nodes.size(), false);
    auto child_depends = [&](uint32_t child) {
        return child != UINT32_MAX && child < depends_on_requested_wrt.size() && depends_on_requested_wrt[child];
    };
    for (uint32_t node_idx = 0; node_idx < expr.nodes.size(); ++node_idx) {
        const ExprNode& node = expr.nodes[node_idx];
        if (node.op == ExprOp::INPUT) {
            auto name_it = tensor_input_name_by_slot.find(node.input_slot);
            depends_on_requested_wrt[node_idx] =
                name_it != tensor_input_name_by_slot.end() && requested_wrt_names.contains(name_it->second);
            continue;
        }

        bool depends = child_depends(node.lhs) || child_depends(node.rhs) || child_depends(node.aux) ||
                       child_depends(node.alpha_node) || child_depends(node.beta_node);
        if (node.op == ExprOp::CUDA_KERNEL_OUTPUT) {
            for (uint32_t input_node : node.cuda_kernel_input_nodes) {
                depends = depends || child_depends(input_node);
            }
        }
        depends_on_requested_wrt[node_idx] = depends;
    }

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

    auto push_parent = [&](uint32_t parent) {
        if (parent != UINT32_MAX) {
            if (parent >= expr.nodes.size()) {
                throw std::runtime_error("Backward execution-contract analysis found a parent node out of range.");
            }
            if (!reaches_seeded_output[parent]) {
                stack.push_back(parent);
            }
        }
    };

    while (!stack.empty()) {
        const uint32_t node_idx = stack.back();
        stack.pop_back();
        if (reaches_seeded_output[node_idx]) {
            continue;
        }
        reaches_seeded_output[node_idx] = true;

        const ExprNode& node = expr.nodes[node_idx];
        // A direct Conv1D fold's gradients take the epilogue's derivative at the fold's own output, and are built
        // only once shapes are known.
        if (depends_on_requested_wrt[node_idx] &&
            (node.op == ExprOp::RMSNORM || node.op == ExprOp::ATTENTION ||
             (node.op == ExprOp::DIRECT_CONV1D && node.direct_conv1d_fold))) {
            return true;
        }

        push_parent(node.lhs);
        push_parent(node.rhs);
        push_parent(node.aux);
        push_parent(node.alpha_node);
        push_parent(node.beta_node);
        if (node.op == ExprOp::CUDA_KERNEL_OUTPUT) {
            for (uint32_t input_node : node.cuda_kernel_input_nodes) {
                push_parent(input_node);
            }
        }
    }

    return false;
}

static ConditionalForwardRetentionMap normalizeConditionalForwardRetentionMap(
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

static ConditionalForwardRetentionMap conditionalRetentionChild(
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

[[noreturn]] static void throwStandaloneBackwardRequiresForwardExecution() {
    throw std::runtime_error(
        "This FusedEquation backward requires retained values and/or backend state from its matching real forward "
        "execution and cannot be stamped, compiled for execution, or run standalone. Backward never reconstructs "
        "computed forward state. Use stampForwardBackwardPair() (Python: stamp_forward_backward_pair()) or a "
        "training path that binds retained-forward state.");
}

[[noreturn]] static void throwMissingBackwardSavedForwardInput(const std::string& name) {
    throw std::runtime_error(
        "Backward execution is missing retained state from the real forward execution for input '" + name +
        "'. Backward never reconstructs computed forward values. Use stampForwardBackwardPair() "
        "(Python: stamp_forward_backward_pair()) or a training path that binds retained-forward state.");
}

static void appendRetainedForwardOutputs(PhysicalOutputs& outputs, const std::vector<uint32_t>& logical_node_indices) {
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

// A stage's private workspace. A StampedExecutionPlan swaps it for a lease on its stream's shared scratch when its
// schedule runs the stage on that stream (StageScratch::bindToStream).
static StageScratch allocateExpressionWorkspace(const TensorPlacement& placement,
                                                uint64_t workspace_bytes,
                                                std::string_view category,
                                                std::string_view detail) {
    return StageScratch::privateBuffer(placement, workspace_bytes, category, detail);
}

// A tensor value: a Tensor, or a StridedSpan (an expression strided view of another value).
static bool runtimeInputIsTensor(const RuntimeInputValue& value) {
    return std::holds_alternative<Tensor>(value) || std::holds_alternative<StridedSpan>(value);
}
static bool runtimeInputIsRuntimeScalar(const RuntimeInputValue& value) { return std::holds_alternative<float>(value); }
static bool runtimeInputIsTensorScalarBinding(const RuntimeInputValue& value) { return std::holds_alternative<TensorScalarBinding>(value); }

static const TensorScalarBinding& runtimeInputTensorScalarBinding(const RuntimeInputValue& value) {
    if (!std::holds_alternative<TensorScalarBinding>(value)) {
        throw std::runtime_error("Expected tensor scalar runtime input.");
    }
    return std::get<TensorScalarBinding>(value);
}

static bool optionalRuntimeInputIsTensorLike(const std::optional<RuntimeInputValue>& value) {
    return value.has_value() &&
           (runtimeInputIsTensor(value.value()) || std::holds_alternative<TensorScalarBinding>(value.value()));
}

static size_t dataTypeSizeBytes(DataType dtype) {
    switch (dtype) {
        case DataType::FP32:
            return 4;
        case DataType::FP16:
            return 2;
        case DataType::BF16:
            return 2;
        case DataType::FP8_E4M3:
            return 1;
        case DataType::FP8_E5M2:
            return 1;
        case DataType::BOOLEAN:
            return 1;
        case DataType::UINT8:
            return 1;
        case DataType::INT8:
            return 1;
        case DataType::UINT16:
            return 2;
        case DataType::INT16:
            return 2;
        case DataType::UINT32:
            return 4;
        case DataType::UINT64:
            return 8;
        case DataType::INT32:
            return 4;
        case DataType::INT64:
            return 8;
        default:
            throw std::runtime_error("Unsupported dtype in dataTypeSizeBytes.");
    }
}

// The value as a Tensor, for a consumer of dense storage. Such a consumer never receives a span: the stage-input gather
// hands it the span's dense copy (denseTensorForValue in stampEquation).
static Tensor runtimeInputTensor(const RuntimeInputValue& value) {
    if (std::holds_alternative<StridedSpan>(value)) {
        throw std::logic_error("A strided span reached a consumer of dense storage without its dense copy.");
    }
    if (!std::holds_alternative<Tensor>(value)) {
        throw std::runtime_error("Expected tensor runtime input.");
    }
    return std::get<Tensor>(value);
}

// The value as a StridedSpan, for the consumers that read strides in place (fused kernels, matmul operands): a whole
// Tensor converts with its own layout.
static StridedSpan runtimeInputStridedSpan(const RuntimeInputValue& value) {
    if (const StridedSpan* span = std::get_if<StridedSpan>(&value)) {
        return *span;
    }
    if (!std::holds_alternative<Tensor>(value)) {
        throw std::runtime_error("Expected tensor runtime input.");
    }
    return StridedSpan(std::get<Tensor>(value));
}

// The cuDNN [1,1,1,1] tensor for a tensor-or-tensor-runtime-scalar input. A scalar binding must be its own
// one-element allocation (byte offset 0): cuDNN gets a real Thor tensor, never a view into a larger buffer.
static Tensor runtimeInputCudnnScalarTensor(const RuntimeInputValue& value, const char* label) {
    if (runtimeInputIsTensor(value)) {
        return runtimeInputTensor(value);
    }
    if (!std::holds_alternative<TensorScalarBinding>(value)) {
        throw std::runtime_error(std::string("Expected tensor or tensor-runtime-scalar runtime input for ") + label + ".");
    }

    const TensorScalarBinding& binding = std::get<TensorScalarBinding>(value);
    if (!binding.buffer.isInitialized()) {
        throw std::runtime_error(std::string("Tensor-runtime-scalar buffer is not initialized for ") + label + ".");
    }
    if (binding.buffer.getDataType() != binding.sourceDType) {
        throw std::runtime_error(std::string("Tensor-runtime-scalar binding for ") + label +
                                 " must use a backing buffer with the same dtype as the scalar source dtype.");
    }
    if (binding.byteOffset != 0 || binding.buffer.getTotalNumElements() != 1) {
        throw std::runtime_error(std::string("Tensor-runtime-scalar binding for ") + label +
                                 " must be a one-element tensor of its own (byte offset 0): cuDNN takes it as a tensor.");
    }

    Tensor scalar = binding.buffer;
    scalar.reshape({1, 1, 1, 1});
    return scalar;
}

static std::vector<uint64_t> runtimeInputDims(const RuntimeInputValue& value) {
    if (std::holds_alternative<Tensor>(value)) {
        return std::get<Tensor>(value).getDimensions();
    }
    if (const StridedSpan* span = std::get_if<StridedSpan>(&value)) {
        return span->getDimensions();
    }
    if (std::holds_alternative<TensorScalarBinding>(value)) {
        return {1};
    }
    return {1};
}

static std::vector<uint64_t> runtimeInputStridesForShapeKey(const RuntimeInputValue& value) {
    if (std::holds_alternative<Tensor>(value)) {
        return std::get<Tensor>(value).getStridesElements();
    }
    if (const StridedSpan* span = std::get_if<StridedSpan>(&value)) {
        return span->getStridesElements();
    }
    if (std::holds_alternative<TensorScalarBinding>(value)) {
        return {1};
    }
    return {};
}

static bool runtimeInputIsNonDenseTensorView(const RuntimeInputValue& value) {
    if (const StridedSpan* span = std::get_if<StridedSpan>(&value)) {
        return !span->isDenseContiguous();
    }
    return std::holds_alternative<Tensor>(value) && !std::get<Tensor>(value).isDenseContiguous();
}

static bool anyRuntimeInputIsNonDenseTensorView(const std::vector<RuntimeInputValue>& values) {
    return std::any_of(values.begin(), values.end(), [](const RuntimeInputValue& value) {
        return runtimeInputIsNonDenseTensorView(value);
    });
}

static std::vector<uint32_t> narrowedReductionAxes(const std::vector<uint64_t>& axes) {
    std::vector<uint32_t> narrowed;
    narrowed.reserve(axes.size());
    for (uint64_t axis : axes) {
        if (axis > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("Reduction axis exceeds UINT32_MAX.");
        }
        narrowed.push_back(static_cast<uint32_t>(axis));
    }
    return narrowed;
}

// 1390 (plans/Thor_Tiled_View_Replacement_Plan_2026-11-12.md): how a value-reduction stage runs `span`. The reducer
// reads its input and writes its output in physical order, and refuses a view whose retained axes are permuted (F / G)
// or whose rows have gaps (H). A rotated view, and (1391, phase 7 A) a pitched view whose rows read at their pitch
// cost less than its packed copy, run in two parts: the reduction of the bytes, then the dense copy of its output
// (ViewSplit::copiesOutput). Any other view the reducer does not run reads its dense copy, in its own
// dtype (stageInputTakesStridedSpan).
static std::optional<ViewSplit> outputCopyReductionSplit(const CompiledReduction& reduction,
                                                         const StridedSpan& span) {
    if (span.isDenseContiguous()) {
        return std::nullopt;
    }
    std::optional<ViewSplit> split = Reducer::splitRefusedView(
        span, narrowedReductionAxes(reduction.reduction_axes), reduction.output_dtype);
    if (!split.has_value() || !split->copiesOutput()) {
        return std::nullopt;
    }
    return split;
}

static bool reductionReadsSpanInPlace(const CompiledExecutionStage& stage, const StridedSpan& span) {
    if (!stage.reduction || span.isDenseContiguous()) {
        return true;
    }
    // 1392: Reducer::readsSpanInPlace also takes a pitched view the reducer reads at its row and slab pitches.
    if (Reducer::readsSpanInPlace(
            span, narrowedReductionAxes(stage.reduction->reduction_axes), stage.reduction->output_dtype)) {
        return true;
    }
    return outputCopyReductionSplit(*stage.reduction, span).has_value();
}

// Whether an input reads `span` in place: every fused-kernel input (its index math reads the span's strides), the
// operands of a plain, unpacked MATMUL (the layout planner and cuBLASLt), the input of a value reduction that the
// reducer runs on it, alone or as the first of two parts (reductionReadsSpanInPlace), and the input of an
// arg-reduction or a dense reduce-min/max backward when the span is dense (those read dense input, which may start
// partway into its storage). Every other input reads dense storage and receives the span's dense copy.
static bool stageInputTakesStridedSpan(const CompiledExecutionStage& stage, size_t input_idx, const StridedSpan& span) {
    switch (stage.kind) {
        case CompiledExecutionStage::Kind::FusedKernel:
            return true;
        case CompiledExecutionStage::Kind::Reduction:
            return input_idx == 0 && reductionReadsSpanInPlace(stage, span);
        case CompiledExecutionStage::Kind::ArgMinMax:
            return input_idx == 0 && span.isDenseContiguous();
        case CompiledExecutionStage::Kind::ReduceMinMaxBackward:
            // [input, grad_output]; a third (offsets) input makes it segmented, which reads a dense tensor.
            return input_idx == 0 && stage.input_value_ids.size() == 2 && span.isDenseContiguous();
        case CompiledExecutionStage::Kind::Matmul:
            return input_idx < 2 && stage.matmul && stage.matmul->op == ExprOp::MATMUL &&
                   stage.matmul->epilogue == MatmulEpilogue::Default &&
                   stage.matmul->backward_epilogue == MatmulBackwardEpilogue::Default &&
                   !stage.matmul->bgrad_output_dtype.has_value() &&
                   stage.matmul->packed_row_binding == MatmulPackedRowBinding::None;
        default:
            return false;
    }
}

// A fused stage that only copies its one input in logical order: shape-only aliases (reshape, unsqueeze, squeeze),
// casts to the input's own dtype and at most one strided view, of a dense input tensor. Its output is then the source
// span's elements in row-major order, which Thor's dense copy (StridedCopy.h) writes with a tiled transpose or a row
// copy. The fused kernel's index-mapped gather took 1.9-3.5x as long on a view that moves the innermost axis
// (thor_einsum_benchmark, 1757-1759: einsum's permutations around a GEMM are such stages). Returns the source span,
// else nothing (the fused kernel runs). A reshape of the view itself stays with the fused path, which rejects it.
static std::optional<StridedSpan> denseCopySourceForFusedStage(const CompiledExecutionStage& stage,
                                                               const std::vector<RuntimeInputValue>& stage_inputs) {
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel || !stage.flat || stage.outputs.size() != 1 ||
        stage_inputs.size() != 1 || stage.input_value_ids.size() != 1 || !runtimeInputIsTensor(stage_inputs[0]) ||
        stage.outputs[0].materialized_layout != MaterializedTensorLayout::RowMajor) {
        return std::nullopt;
    }
    const StridedSpan input = runtimeInputStridedSpan(stage_inputs[0]);
    if (!input.isInitialized() || input.getTotalNumElements() == 0 || stage.outputDType(0) != input.getDataType()) {
        return std::nullopt;
    }

    const PhysicalExpression& expr = stage.expr;
    const ExprNode* view = nullptr;
    bool reshape_since_cast = false;
    uint32_t node_idx = stage.outputs[0].local_node_idx;
    for (size_t visited = 0;; ++visited) {
        if (node_idx >= expr.nodes.size() || visited > expr.nodes.size()) {
            return std::nullopt;
        }
        const ExprNode& node = expr.nodes[node_idx];
        if (node.rhs != UINT32_MAX || node.aux != UINT32_MAX) {
            return std::nullopt;
        }
        if (node.op == ExprOp::INPUT) {
            if (node.input_slot != 0) {
                return std::nullopt;
            }
            break;
        }
        switch (node.op) {
            case ExprOp::RESHAPE:
                reshape_since_cast = true;
                break;
            case ExprOp::UNSQUEEZE:
            case ExprOp::SQUEEZE:
                break;
            case ExprOp::CAST:
                if (!node.output_dtype.has_value() || node.output_dtype.value() != input.getDataType()) {
                    return std::nullopt;
                }
                reshape_since_cast = false;
                break;
            case ExprOp::STRIDED_VIEW:
                if (view != nullptr || reshape_since_cast) {
                    return std::nullopt;
                }
                view = &node;
                break;
            default:
                return std::nullopt;
        }
        node_idx = node.lhs;
    }

    if (view == nullptr) {
        // A span input is its own source; a reshape of a non-dense one is the fused path's to reject.
        if (reshape_since_cast && !input.isDenseContiguous()) {
            return std::nullopt;
        }
        return input;
    }
    // The view indexes its source's logical elements, which are a dense tensor's storage.
    const Tensor* tensor = std::get_if<Tensor>(&stage_inputs[0]);
    if (tensor == nullptr || !tensor->isDenseContiguous() || view->view_dims.empty() ||
        view->view_dims.size() != view->view_strides.size()) {
        return std::nullopt;
    }
    for (size_t axis = 0; axis < view->view_dims.size(); ++axis) {
        if (view->view_dims[axis] == 0 || view->view_strides[axis] == 0) {
            return std::nullopt;
        }
    }
    try {
        return StridedSpan(*tensor, view->view_element_offset, view->view_dims, view->view_strides);
    } catch (const std::invalid_argument&) {
        return std::nullopt;  // outside the tensor: the fused path reports it
    }
}

static constexpr uint64_t EXPRESSION_COPY_DIM = 0;
static constexpr uint64_t EXPRESSION_INFER_DIM = std::numeric_limits<uint64_t>::max();

static uint64_t dimsNumelForRuntimeAlias(const std::vector<uint64_t>& dims, const std::string& what) {
    uint64_t result = 1;
    for (uint64_t dim : dims) {
        if (dim == EXPRESSION_COPY_DIM || dim == EXPRESSION_INFER_DIM) {
            throw std::runtime_error(what + " contains unresolved dynamic dimensions.");
        }
        if (result > std::numeric_limits<uint64_t>::max() / dim) {
            throw std::runtime_error(what + " dimensions overflow uint64_t.");
        }
        result *= dim;
    }
    return result;
}

static std::vector<uint64_t> resolveDynamicAliasDims(const std::vector<uint64_t>& source_dims,
                                                    const std::vector<uint64_t>& requested_dims,
                                                    bool must_preserve_numel,
                                                    const std::string& what) {
    if (requested_dims.empty()) {
        throw std::runtime_error(what + " requires non-empty dimensions.");
    }

    std::vector<uint64_t> resolved = requested_dims;
    std::optional<size_t> infer_index;
    uint64_t known_product = 1;
    for (size_t i = 0; i < resolved.size(); ++i) {
        uint64_t dim = resolved[i];
        if (dim == EXPRESSION_COPY_DIM) {
            if (i >= source_dims.size()) {
                throw std::runtime_error(what + " copy-dimension marker is out of range for source rank.");
            }
            dim = source_dims[i];
            if (dim == 0) {
                throw std::runtime_error(what + " resolved copy dimension must be non-zero.");
            }
            resolved[i] = dim;
        } else if (dim == EXPRESSION_INFER_DIM) {
            if (!must_preserve_numel) {
                throw std::runtime_error(what + " does not support infer-dimension markers.");
            }
            if (infer_index.has_value()) {
                throw std::runtime_error(what + " supports at most one infer-dimension marker.");
            }
            infer_index = i;
            continue;
        } else if (dim == 0) {
            throw std::runtime_error(what + " dimensions must be non-zero after dynamic resolution.");
        }

        if (known_product > std::numeric_limits<uint64_t>::max() / dim) {
            throw std::runtime_error(what + " resolved dimensions overflow uint64_t.");
        }
        known_product *= dim;
    }

    if (must_preserve_numel) {
        const uint64_t source_numel = dimsNumelForRuntimeAlias(source_dims, what + " source");
        if (infer_index.has_value()) {
            if (known_product == 0 || source_numel % known_product != 0) {
                throw std::runtime_error(what + " cannot infer a dimension that preserves the number of elements.");
            }
            resolved[infer_index.value()] = source_numel / known_product;
        } else if (source_numel != known_product) {
            throw std::runtime_error(what + " must preserve the number of elements.");
        }
    }

    return resolved;
}

static std::vector<uint64_t> resolveRuntimeStorageAliasDims(const std::vector<uint64_t>& source_dims, const CompiledValueAlias& alias) {
    if (!alias.strides.empty() && alias.strides.size() != alias.dimensions.size()) {
        throw std::runtime_error("Runtime strided alias dimensions and strides must have the same rank.");
    }
    return resolveDynamicAliasDims(source_dims, alias.dimensions, alias.strides.empty(), "Runtime storage alias");
}

static void applyAvailableValueAliases(const std::vector<CompiledValueAlias>& aliases,
                                       std::unordered_map<uint32_t, std::vector<uint64_t>>& value_dims) {
    bool changed = true;
    while (changed) {
        changed = false;
        for (const CompiledValueAlias& alias : aliases) {
            if (value_dims.contains(alias.value_id)) {
                continue;
            }
            auto source_it = value_dims.find(alias.source_value_id);
            if (source_it == value_dims.end()) {
                continue;
            }
            std::vector<uint64_t> resolved_dims = resolveRuntimeStorageAliasDims(source_it->second, alias);
            value_dims.emplace(alias.value_id, std::move(resolved_dims));
            changed = true;
        }
    }
}

static void applyAvailableValueAliases(const std::vector<CompiledValueAlias>& aliases,
                                       std::unordered_map<uint32_t, DataType>& value_dtypes) {
    bool changed = true;
    while (changed) {
        changed = false;
        for (const CompiledValueAlias& alias : aliases) {
            if (value_dtypes.contains(alias.value_id)) {
                continue;
            }
            auto source_it = value_dtypes.find(alias.source_value_id);
            if (source_it == value_dtypes.end()) {
                continue;
            }
            value_dtypes.emplace(alias.value_id, source_it->second);
            changed = true;
        }
    }
}

// True when `strides` lay `dims` out densely row-major, apart from the stride of any extent-one axis: such an axis is
// never stepped, so its stride does not change which elements are read or where (einsum gives an absent matrix row or
// column group stride 0 or 1).
static bool stridesAreDenseApartFromUnitAxes(const std::vector<uint64_t>& dims, const std::vector<uint64_t>& strides) {
    if (dims.size() != strides.size()) {
        throw std::runtime_error("Tensor dimensions and strides must have the same rank.");
    }
    uint64_t dense_stride = 1;
    for (size_t axis = dims.size(); axis-- > 0;) {
        if (dims[axis] != 1 && strides[axis] != dense_stride) {
            return false;
        }
        dense_stride *= dims[axis];
    }
    return true;
}

static void applyAvailableValueAliases(const std::vector<CompiledValueAlias>& aliases,
                                       std::unordered_map<uint32_t, RuntimeInputValue>& values,
                                       std::unordered_map<uint32_t, uint32_t>* producer_stage_by_value_id = nullptr) {
    bool changed = true;
    while (changed) {
        changed = false;
        for (const CompiledValueAlias& alias : aliases) {
            if (values.contains(alias.value_id)) {
                continue;
            }
            auto source_it = values.find(alias.source_value_id);
            if (source_it == values.end()) {
                continue;
            }
            const RuntimeInputValue& source = source_it->second;
            if (!runtimeInputIsTensor(source)) {
                throw std::runtime_error("Runtime storage alias source must be a tensor value.");
            }
            std::vector<uint64_t> resolved_alias_dims = resolveRuntimeStorageAliasDims(runtimeInputDims(source), alias);
            const bool source_is_dense = !runtimeInputIsNonDenseTensorView(source);
            // A span of a span is a span of the same source: offsets add, and alias strides are in the source's
            // storage elements already.
            const StridedSpan* source_span = std::get_if<StridedSpan>(&source);
            const Tensor base = source_span != nullptr ? source_span->getSourceTensor() : std::get<Tensor>(source);
            const uint64_t base_offset = source_span != nullptr ? source_span->getStorage().offset : 0;
            RuntimeInputValue aliased;
            if (alias.strides.empty()) {
                if (!source_is_dense) {
                    throw std::runtime_error(
                        "Runtime dense reshape alias cannot be applied to a non-dense tensor view; "
                        "materialize the view or use an explicit strided/unsqueeze/squeeze alias.");
                }
                if (source_span != nullptr) {
                    aliased = StridedSpan(base, base_offset, resolved_alias_dims, StridedSpan::denseStrides(resolved_alias_dims));
                } else {
                    Tensor reshaped = base;
                    reshaped.reshape(resolved_alias_dims);
                    aliased = reshaped;
                }
            } else if (source_span == nullptr && alias.element_offset == 0 && source_is_dense &&
                       stridesAreDenseApartFromUnitAxes(resolved_alias_dims, alias.strides) &&
                       dimsNumelForRuntimeAlias(resolved_alias_dims, "Runtime strided alias") == base.getTotalNumElements()) {
                // The strided view is the source's own dense layout under new dimensions (extent-one axes may carry
                // any stride): a reshape of the handle, not a view, so no consumer (or caller) sees a view and
                // nothing is ever copied for it.
                Tensor reshaped = base;
                reshaped.reshape(resolved_alias_dims);
                aliased = reshaped;
            } else {
                // A strided view is a span of its source's storage, never a Tensor view.
                aliased = StridedSpan(base, base_offset + alias.element_offset, resolved_alias_dims, alias.strides);
            }
            values.emplace(alias.value_id, std::move(aliased));
            if (producer_stage_by_value_id != nullptr) {
                auto producer_it = producer_stage_by_value_id->find(alias.source_value_id);
                if (producer_it != producer_stage_by_value_id->end()) {
                    (*producer_stage_by_value_id)[alias.value_id] = producer_it->second;
                }
            }
            changed = true;
        }
    }
}

static DataType runtimeInputDType(const RuntimeInputValue& value) {
    if (std::holds_alternative<Tensor>(value)) {
        return std::get<Tensor>(value).getDataType();
    }
    if (const StridedSpan* span = std::get_if<StridedSpan>(&value)) {
        return span->getDataType();
    }
    if (std::holds_alternative<TensorScalarBinding>(value)) {
        return std::get<TensorScalarBinding>(value).sourceDType;
    }
    return DataType::FP32;
}

static bool resolveLayoutFromDims(const std::vector<std::vector<uint64_t>>& inputs, std::vector<uint64_t>& outputDimensions) {
    if (inputs.empty()) {
        throw std::runtime_error("resolveLayoutFromDims requires at least one input shape.");
    }

    uint64_t maxRank = 0;
    for (const auto& dims : inputs) {
        maxRank = std::max<uint64_t>(maxRank, dims.size());
    }

    outputDimensions.assign(maxRank, 1);

    for (uint64_t axis = 0; axis < maxRank; ++axis) {
        uint64_t resolvedDim = 1;

        for (const auto& dims : inputs) {
            const uint64_t pad = maxRank - dims.size();
            const uint64_t dim = (axis < pad) ? 1ULL : dims[axis - pad];

            if (dim == 1) {
                continue;
            }

            if (resolvedDim == 1) {
                resolvedDim = dim;
            } else if (resolvedDim != dim) {
                throw std::runtime_error("resolveLayoutFromDims found non-broadcast-compatible dimensions.");
            }
        }

        outputDimensions[axis] = resolvedDim;
    }

    bool requiresBroadcast = false;
    for (const auto& dims : inputs) {
        std::vector<uint64_t> padded(maxRank - dims.size(), 1ULL);
        padded.insert(padded.end(), dims.begin(), dims.end());
        if (padded != outputDimensions) {
            requiresBroadcast = true;
            break;
        }
    }

    return requiresBroadcast;
}

static std::vector<uint64_t> applyNormalizedSqueezeDims(const std::vector<uint64_t>& input_dims,
                                                        const std::vector<uint64_t>& squeeze_axes) {
    // Scalar literals are already rank-0. Any squeeze is shape-preserving for stage inference.
    if (input_dims.empty()) {
        return {};
    }

    const std::vector<uint64_t> actual_axes = normalizeSqueezeAxesForInputDims(input_dims, squeeze_axes);

    if (actual_axes.empty()) {
        return input_dims;
    }

    std::vector<uint64_t> output_dims;
    output_dims.reserve(input_dims.size() - actual_axes.size());

    size_t next_remove = 0;
    for (uint64_t axis = 0; axis < input_dims.size(); ++axis) {
        if (next_remove < actual_axes.size() && actual_axes[next_remove] == axis) {
            ++next_remove;
            continue;
        }
        output_dims.push_back(input_dims[axis]);
    }

    return output_dims;
}

static std::vector<uint64_t> applyNormalizedUnsqueezeDims(const std::vector<uint64_t>& input_dims,
                                                          const std::vector<uint64_t>& unsqueeze_axes) {
    // Scalar literals are rank-0 broadcastable leaves in the IR.
    // Unsqueezing a scalar produces an all-ones shape of the requested rank.
    if (input_dims.empty()) {
        std::vector<uint64_t> normalized = unsqueeze_axes;
        std::sort(normalized.begin(), normalized.end());
        normalized.erase(std::unique(normalized.begin(), normalized.end()), normalized.end());

        for (uint64_t i = 0; i < normalized.size(); ++i) {
            if (normalized[i] != i) {
                throw std::runtime_error("unsqueeze axes are invalid for scalar input.");
            }
        }

        return std::vector<uint64_t>(normalized.size(), 1ULL);
    }

    const std::vector<uint64_t> actual_axes = normalizeUnsqueezeAxesForInputDims(input_dims, unsqueeze_axes);

    std::vector<uint64_t> output_dims = input_dims;
    for (uint64_t axis : actual_axes) {
        output_dims.insert(output_dims.begin() + static_cast<std::ptrdiff_t>(axis), 1ULL);
    }
    return output_dims;
}

static const std::optional<TensorPlacement> runtimeInputPlacementOrNull(const RuntimeInputValue& value) {
    if (std::holds_alternative<Tensor>(value)) {
        return std::get<Tensor>(value).getPlacement();
    }
    if (const StridedSpan* span = std::get_if<StridedSpan>(&value)) {
        return span->getPlacement();
    }
    if (std::holds_alternative<TensorScalarBinding>(value)) {
        return std::get<TensorScalarBinding>(value).buffer.getPlacement();
    }
    return std::nullopt;
}

static bool tryGetLowerableScaleNode(const PhysicalExpression& expr, uint32_t node_idx, double& scale_fp, uint32_t& scale_node_idx) {
    if (node_idx >= expr.nodes.size()) {
        return false;
    }

    const ExprNode& node = expr.nodes[node_idx];
    if (node.op == ExprOp::SCALAR_FP) {
        scale_fp = node.scalar_fp;
        scale_node_idx = UINT32_MAX;
        return true;
    }
    if (node.op == ExprOp::RUNTIME_SCALAR || node.op == ExprOp::TENSOR_RUNTIME_SCALAR) {
        scale_fp = 1.0;
        scale_node_idx = node_idx;
        return true;
    }
    return false;
}

static bool expressionHasPotentialGemmLoweringPattern(const PhysicalExpression& expr) {
    bool saw_matmul = false;
    bool saw_gemm_or_add_sub = false;
    bool saw_activation_candidate = false;

    for (const ExprNode& node : expr.nodes) {
        switch (node.op) {
            case ExprOp::MATMUL:
                saw_matmul = true;
                break;

            case ExprOp::GEMM:
            case ExprOp::ADD:
            case ExprOp::SUB:
                saw_gemm_or_add_sub = true;
                break;

            case ExprOp::MAX:
            case ExprOp::MUL:
            case ExprOp::NORMCDF:
                saw_activation_candidate = true;
                break;

            default:
                break;
        }
    }

    return saw_matmul && (saw_gemm_or_add_sub || saw_activation_candidate);
}

static std::vector<uint64_t> inferExpressionMatmulOutputDims(const ExprNode& node,
                                                             const std::vector<uint64_t>& lhs_dims,
                                                             const std::vector<uint64_t>& rhs_dims,
                                                             const std::vector<uint64_t>* aux_dims = nullptr) {
    if (node.op == ExprOp::MATMUL) {
        if (aux_dims != nullptr) {
            throw std::runtime_error("MATMUL shape inference does not accept an auxiliary addend tensor.");
        }
        if (node.matmul_column_groups != 1) {
            return columnGroupMatmulOutputDims(node.matmul_column_groups,
                                               node.matmul_packed_row_binding == MatmulPackedRowBinding::RowsAAndRowsB,
                                               lhs_dims,
                                               rhs_dims,
                                               node.transpose_lhs,
                                               node.transpose_rhs);
        }
        return planBatchedMatmulShape(lhs_dims, rhs_dims, node.transpose_lhs, node.transpose_rhs).output_dimensions;
    }

    if (lhs_dims.size() != 2 || rhs_dims.size() != 2) {
        throw std::runtime_error("GEMM shape inference currently only supports rank-2 matrix operands.");
    }

    const uint64_t a_rows = node.transpose_lhs ? lhs_dims[1] : lhs_dims[0];
    const uint64_t a_cols = node.transpose_lhs ? lhs_dims[0] : lhs_dims[1];
    const uint64_t b_rows = node.transpose_rhs ? rhs_dims[1] : rhs_dims[0];
    const uint64_t b_cols = node.transpose_rhs ? rhs_dims[0] : rhs_dims[1];

    if (a_cols != b_rows) {
        throw std::runtime_error("GEMM shape inference found incompatible matrix dimensions.");
    }

    std::vector<uint64_t> out_dims{a_rows, b_cols};
    if (aux_dims) {
        if (aux_dims->size() == 1) {
            if (node.transpose_aux || aux_dims->at(0) != out_dims[1]) {
                throw std::runtime_error("GEMM bias epilogue addend must have shape [output_columns].");
            }
        } else if (aux_dims->size() == 2) {
            const std::vector<uint64_t> expected_aux = node.transpose_aux ? std::vector<uint64_t>{out_dims[1], out_dims[0]} : out_dims;
            if (*aux_dims != expected_aux) {
                throw std::runtime_error("GEMM addend shape inference found incompatible addend dimensions.");
            }
        } else {
            throw std::runtime_error("GEMM addend shape inference currently supports rank-2 addends or rank-1 bias epilogue vectors.");
        }
    }

    return out_dims;
}

static bool isConv3DOp(ExprOp op) {
    return op == ExprOp::CONV3D || op == ExprOp::CONV3D_BACKWARD_DATA || op == ExprOp::CONV3D_BACKWARD_FILTER;
}

static std::vector<uint64_t> inferExpressionConvolutionOutputDims(const ExprNode& node,
                                                                  const std::vector<uint64_t>& input_dims,
                                                                  const std::vector<uint64_t>& filter_dims) {
    const bool is_3d = isConv3DOp(node.op);
    const size_t rank = is_3d ? 5 : 4;
    if (input_dims.size() != rank || filter_dims.size() != rank) {
        throw std::runtime_error(is_3d ? "CONV3D shape inference requires rank-5 NCDHW input/filter tensors."
                                       : "CONV2D shape inference requires rank-4 NCHW input/filter tensors.");
    }

    const uint64_t groups = node.conv_groups;
    if (groups == 0 || input_dims[1] != filter_dims[1] * groups || filter_dims[0] % groups != 0) {
        throw std::runtime_error("Convolution shape inference found invalid grouped input/filter channels.");
    }

    std::vector<uint64_t> out_dims{input_dims[0], filter_dims[0]};
    const std::vector<int32_t> strides =
        is_3d ? std::vector<int32_t>{node.conv_spatial_3d.stride_d, node.conv_spatial_3d.stride_h, node.conv_spatial_3d.stride_w}
              : std::vector<int32_t>{node.conv_spatial_2d.stride_h, node.conv_spatial_2d.stride_w};
    const std::vector<int32_t> pre_pads =
        is_3d ? std::vector<int32_t>{node.conv_spatial_3d.pre_padding_d, node.conv_spatial_3d.pre_padding_h, node.conv_spatial_3d.pre_padding_w}
              : std::vector<int32_t>{node.conv_spatial_2d.pre_padding_h, node.conv_spatial_2d.pre_padding_w};
    const std::vector<int32_t> post_pads =
        is_3d ? std::vector<int32_t>{node.conv_spatial_3d.post_padding_d,
                                     node.conv_spatial_3d.post_padding_h,
                                     node.conv_spatial_3d.post_padding_w}
              : std::vector<int32_t>{node.conv_spatial_2d.post_padding_h, node.conv_spatial_2d.post_padding_w};
    const std::vector<int32_t> dilations =
        is_3d ? std::vector<int32_t>{node.conv_spatial_3d.dilation_d,
                                     node.conv_spatial_3d.dilation_h,
                                     node.conv_spatial_3d.dilation_w}
              : std::vector<int32_t>{node.conv_spatial_2d.dilation_h, node.conv_spatial_2d.dilation_w};

    for (size_t i = 0; i < strides.size(); ++i) {
        const size_t dim_idx = 2 + i;
        const int64_t effective_filter =
            static_cast<int64_t>(dilations[i]) * (static_cast<int64_t>(filter_dims[dim_idx]) - 1) + 1;
        const int64_t numer = static_cast<int64_t>(input_dims[dim_idx]) + pre_pads[i] + post_pads[i] - effective_filter;
        if (numer < 0) {
            throw std::runtime_error("Convolution shape inference produced negative output extent.");
        }
        out_dims.push_back(static_cast<uint64_t>(numer / strides[i] + 1));
    }

    return out_dims;
}

static std::vector<uint64_t> inferExpressionConvolutionBackwardDataOutputDims(const ExprNode& node,
                                                                              const std::vector<uint64_t>& filter_dims,
                                                                              const std::vector<uint64_t>& grad_output_dims) {
    const bool is_3d = isConv3DOp(node.op);
    const size_t rank = is_3d ? 5 : 4;
    if (filter_dims.size() != rank || grad_output_dims.size() != rank) {
        throw std::runtime_error(is_3d ? "CONV3D_BACKWARD_DATA shape inference requires rank-5 tensors."
                                       : "CONV2D_BACKWARD_DATA shape inference requires rank-4 tensors.");
    }

    const uint64_t k = filter_dims[0];
    const uint64_t groups = node.conv_groups;
    if (groups == 0 || k % groups != 0)
        throw std::runtime_error("Convolution backward-data shape inference found invalid groups.");
    const uint64_t c = filter_dims[1] * groups;
    const uint64_t n = grad_output_dims[0];
    const uint64_t grad_k = grad_output_dims[1];

    if (k != grad_k) {
        throw std::runtime_error("Convolution backward-data shape inference found mismatched filter/output channels.");
    }
    if (!node.fill_dims.empty()) {
        if (node.fill_dims.size() != rank) {
            throw std::runtime_error("Convolution backward-data explicit output shape rank mismatch.");
        }
        if (node.fill_dims[0] != n || node.fill_dims[1] != c) {
            throw std::runtime_error("Convolution backward-data explicit output shape is incompatible with batch/channels.");
        }
        return node.fill_dims;
    }

    std::vector<uint64_t> out_dims{n, c};
    const std::vector<int32_t> strides =
        is_3d ? std::vector<int32_t>{node.conv_spatial_3d.stride_d, node.conv_spatial_3d.stride_h, node.conv_spatial_3d.stride_w}
              : std::vector<int32_t>{node.conv_spatial_2d.stride_h, node.conv_spatial_2d.stride_w};
    const std::vector<int32_t> pre_pads =
        is_3d ? std::vector<int32_t>{node.conv_spatial_3d.pre_padding_d, node.conv_spatial_3d.pre_padding_h, node.conv_spatial_3d.pre_padding_w}
              : std::vector<int32_t>{node.conv_spatial_2d.pre_padding_h, node.conv_spatial_2d.pre_padding_w};
    const std::vector<int32_t> post_pads =
        is_3d ? std::vector<int32_t>{node.conv_spatial_3d.post_padding_d,
                                     node.conv_spatial_3d.post_padding_h,
                                     node.conv_spatial_3d.post_padding_w}
              : std::vector<int32_t>{node.conv_spatial_2d.post_padding_h, node.conv_spatial_2d.post_padding_w};
    const std::vector<int32_t> dilations =
        is_3d ? std::vector<int32_t>{node.conv_spatial_3d.dilation_d,
                                     node.conv_spatial_3d.dilation_h,
                                     node.conv_spatial_3d.dilation_w}
              : std::vector<int32_t>{node.conv_spatial_2d.dilation_h, node.conv_spatial_2d.dilation_w};
    for (size_t i = 0; i < strides.size(); ++i) {
        const size_t dim_idx = 2 + i;
        const int64_t effective_filter =
            static_cast<int64_t>(dilations[i]) * (static_cast<int64_t>(filter_dims[dim_idx]) - 1) + 1;
        const int64_t extent =
            static_cast<int64_t>(grad_output_dims[dim_idx] - 1) * strides[i] - pre_pads[i] - post_pads[i] + effective_filter;
        if (extent <= 0) {
            throw std::runtime_error("Convolution backward-data shape inference produced non-positive output extent.");
        }
        out_dims.push_back(static_cast<uint64_t>(extent));
    }

    return out_dims;
}

static std::vector<uint64_t> inferExpressionConvolutionBackwardFilterOutputDims(const ExprNode& node,
                                                                                const std::vector<uint64_t>& input_dims,
                                                                                const std::vector<uint64_t>& grad_output_dims) {
    const bool is_3d = isConv3DOp(node.op);
    const size_t rank = is_3d ? 5 : 4;
    if (input_dims.size() != rank || grad_output_dims.size() != rank) {
        throw std::runtime_error(is_3d ? "CONV3D_BACKWARD_FILTER shape inference requires rank-5 tensors."
                                       : "CONV2D_BACKWARD_FILTER shape inference requires rank-4 tensors.");
    }

    if (input_dims[0] != grad_output_dims[0]) {
        throw std::runtime_error("Convolution backward-filter shape inference found mismatched batch sizes.");
    }
    const uint64_t groups = node.conv_groups;
    const uint64_t c = input_dims[1];
    const uint64_t k = grad_output_dims[1];
    if (groups == 0 || c % groups != 0 || k % groups != 0)
        throw std::runtime_error("Convolution backward-filter shape inference found invalid groups/channels.");
    const uint64_t filter_c = c / groups;
    if (!node.fill_dims.empty()) {
        if (node.fill_dims.size() != rank) {
            throw std::runtime_error("Convolution backward-filter explicit output shape rank mismatch.");
        }
        if (node.fill_dims[0] != k || node.fill_dims[1] != filter_c) {
            throw std::runtime_error("Convolution backward-filter explicit output shape is incompatible with channels.");
        }
        return node.fill_dims;
    }

    std::vector<uint64_t> out_dims{k, filter_c};
    const std::vector<int32_t> strides =
        is_3d ? std::vector<int32_t>{node.conv_spatial_3d.stride_d, node.conv_spatial_3d.stride_h, node.conv_spatial_3d.stride_w}
              : std::vector<int32_t>{node.conv_spatial_2d.stride_h, node.conv_spatial_2d.stride_w};
    const std::vector<int32_t> pre_pads =
        is_3d ? std::vector<int32_t>{node.conv_spatial_3d.pre_padding_d, node.conv_spatial_3d.pre_padding_h, node.conv_spatial_3d.pre_padding_w}
              : std::vector<int32_t>{node.conv_spatial_2d.pre_padding_h, node.conv_spatial_2d.pre_padding_w};
    const std::vector<int32_t> post_pads =
        is_3d ? std::vector<int32_t>{node.conv_spatial_3d.post_padding_d,
                                     node.conv_spatial_3d.post_padding_h,
                                     node.conv_spatial_3d.post_padding_w}
              : std::vector<int32_t>{node.conv_spatial_2d.post_padding_h, node.conv_spatial_2d.post_padding_w};
    const std::vector<int32_t> dilations =
        is_3d ? std::vector<int32_t>{node.conv_spatial_3d.dilation_d,
                                     node.conv_spatial_3d.dilation_h,
                                     node.conv_spatial_3d.dilation_w}
              : std::vector<int32_t>{node.conv_spatial_2d.dilation_h, node.conv_spatial_2d.dilation_w};
    for (size_t i = 0; i < strides.size(); ++i) {
        const size_t dim_idx = 2 + i;
        const int64_t effective_extent = static_cast<int64_t>(input_dims[dim_idx]) + pre_pads[i] + post_pads[i] -
                                         static_cast<int64_t>(grad_output_dims[dim_idx] - 1) * strides[i];
        if (effective_extent <= 0) {
            throw std::runtime_error("Convolution backward-filter shape inference produced non-positive filter extent.");
        }
        if ((effective_extent - 1) % dilations[i] != 0) {
            throw std::runtime_error("Convolution backward-filter shape inference found geometry incompatible with dilation.");
        }
        const int64_t extent = (effective_extent - 1) / dilations[i] + 1;
        out_dims.push_back(static_cast<uint64_t>(extent));
    }

    return out_dims;
}

static std::vector<uint64_t> inferRmsNormOutputDims(const ExprNode& node,
                                                    const std::vector<uint64_t>& input_dims,
                                                    const std::vector<uint64_t>& scale_dims);
static std::vector<uint64_t> inferRmsNormOutputDims(uint64_t normalized_feature_count,
                                                    const std::vector<uint64_t>& input_dims,
                                                    const std::vector<uint64_t>& scale_dims);
static std::vector<uint64_t> inferLayerNormOutputDims(const ExprNode& node,
                                                      const std::vector<uint64_t>& input_dims,
                                                      const std::vector<uint64_t>& scale_dims,
                                                      const std::vector<uint64_t>& bias_dims);
static std::vector<uint64_t> inferLayerNormBackwardOutputDims(const ExprNode& node,
                                                              const std::vector<uint64_t>& x_dims,
                                                              const std::vector<uint64_t>& scale_dims,
                                                              const std::vector<uint64_t>& dy_dims);

static std::vector<uint64_t> inferEmbeddingLookupOutputDims(const std::vector<uint64_t>& index_dims,
                                                             const std::vector<uint64_t>& weights_dims) {
    if (weights_dims.size() != 2 || weights_dims[0] == 0 || weights_dims[1] == 0) {
        throw std::runtime_error("EmbeddingLookup shape inference requires weights shape [vocabulary_size, embedding_dim].");
    }
    std::vector<uint64_t> out = index_dims;
    out.push_back(weights_dims[1]);
    return out;
}

static std::vector<uint64_t> inferTransposeOutputDims(const std::vector<uint64_t>& input_dims) {
    if (input_dims.size() < 2) {
        throw std::runtime_error("Transpose shape inference requires rank >= 2 tensors.");
    }
    std::vector<uint64_t> out_dims = input_dims;
    std::swap(out_dims[out_dims.size() - 2], out_dims[out_dims.size() - 1]);
    return out_dims;
}

static std::vector<uint64_t> resolveReductionAxesForInputRank(const std::vector<uint64_t>& reduction_axes, size_t input_rank) {
    if (!reduction_axes.empty()) {
        return reduction_axes;
    }

    std::vector<uint64_t> axes(input_rank);
    for (size_t i = 0; i < input_rank; ++i) {
        axes[i] = static_cast<uint64_t>(i);
    }
    return axes;
}

static uint64_t normalizedTakeAlongAxis(const ExprNode& node, uint64_t rank) {
    if (rank == 0) {
        throw std::runtime_error("take_along_axis requires rank >= 1.");
    }
    if (node.reduction_axes.empty()) {
        return rank - 1;
    }
    const uint64_t encoded_axis = node.reduction_axes.front();
    if (encoded_axis == UINT64_MAX) {
        return rank - 1;
    }
    if (encoded_axis >= rank) {
        throw std::runtime_error("take_along_axis axis is out of range for the input rank.");
    }
    return encoded_axis;
}

static std::vector<uint64_t> inferTakeAlongAxisOutputDims(const ExprNode& node,
                                                          const std::vector<uint64_t>& input_dims,
                                                          const std::vector<uint64_t>& indices_dims) {
    if (input_dims.empty() || indices_dims.empty()) {
        throw std::runtime_error("take_along_axis requires non-scalar input and indices tensors.");
    }
    if (input_dims.size() != indices_dims.size()) {
        throw std::runtime_error("take_along_axis input and indices must have the same rank.");
    }
    const uint64_t axis = normalizedTakeAlongAxis(node, static_cast<uint64_t>(input_dims.size()));
    for (uint64_t dim = 0; dim < input_dims.size(); ++dim) {
        if (dim == axis) {
            continue;
        }
        if (input_dims[dim] != indices_dims[dim]) {
            throw std::runtime_error("take_along_axis input and indices dimensions must match except on the selected axis.");
        }
    }
    return indices_dims;
}

struct AttentionTensorLogicalDims {
    uint64_t batch = 0;
    uint64_t heads = 0;
    uint64_t sequence_length = 0;
    uint64_t head_dim = 0;
};

static AttentionTensorLogicalDims logicalAttentionDims(const std::vector<uint64_t>& dims,
                                                       AttentionTensorLayout layout,
                                                       const char* tensor_name) {
    if (dims.size() != 4) {
        throw std::runtime_error(std::string("Attention stage requires rank-4 tensor '") + tensor_name + "'.");
    }

    switch (layout) {
        case AttentionTensorLayout::BHSD:
            return {dims.at(0), dims.at(1), dims.at(2), dims.at(3)};
        case AttentionTensorLayout::BSHD:
            return {dims.at(0), dims.at(2), dims.at(1), dims.at(3)};
        default:
            throw std::runtime_error(std::string("Unsupported attention layout for tensor '") + tensor_name + "'.");
    }
}

static AttentionTensorLogicalDims packedRaggedAttentionDims(const std::vector<uint64_t>& dims,
                                                            uint64_t batch,
                                                            uint64_t maxSequenceLength,
                                                            AttentionTensorLayout layout,
                                                            const char* tensor_name) {
    if (layout != AttentionTensorLayout::BSHD) {
        throw std::runtime_error(std::string("Canonical ragged attention tensor '") + tensor_name +
                                 "' requires BSHD/token-major layout.");
    }
    if (dims.size() != 3 || batch == 0) {
        throw std::runtime_error(std::string("Canonical ragged attention tensor '") + tensor_name +
                                 "' must use packed [T,H,D] storage with a non-zero logical batch.");
    }
    // Canonical packed storage carries total packed capacity T in dims[0], but
    // attention's semantic sequence dimension is the per-row S_max. Legacy
    // low-level callers that do not publish S_max retain the old T fallback;
    // high-level RaggedTensor Attention always supplies max_values_per_row.
    const uint64_t semanticSequenceLength = maxSequenceLength != 0 ? maxSequenceLength : dims.at(0);
    if (semanticSequenceLength == 0 || semanticSequenceLength > dims.at(0)) {
        throw std::runtime_error(std::string("Canonical ragged attention tensor '") + tensor_name +
                                 "' has an invalid per-row max sequence length.");
    }
    return {batch, dims.at(1), semanticSequenceLength, dims.at(2)};
}

static bool isAllowedAttentionBiasDims(const std::vector<uint64_t>& dims,
                                           uint64_t batch,
                                           uint64_t heads,
                                           uint64_t query_len,
                                           uint64_t kv_len) {
    return dims.size() == 4 && (dims[0] == 1 || dims[0] == batch) && (dims[1] == 1 || dims[1] == heads) &&
           (dims[2] == query_len || dims[2] == 1) && (dims[3] == kv_len || dims[3] == 1);
}

static std::string attentionBiasShapeDescription(uint64_t batch, uint64_t heads, uint64_t query_len, uint64_t kv_len) {
    return "[1|B,1|Hq,1|Sq,1|Skv] for B/Hq/Sq/Skv=[" + std::to_string(batch) + "," + std::to_string(heads) +
           "," + std::to_string(query_len) + "," + std::to_string(kv_len) + "]";
}

static std::vector<uint64_t> thorAttentionDims(AttentionTensorLayout layout,
                                               uint64_t batch,
                                               uint64_t heads,
                                               uint64_t sequence_length,
                                               uint64_t head_dim) {
    switch (layout) {
        case AttentionTensorLayout::BHSD:
            return {batch, heads, sequence_length, head_dim};
        case AttentionTensorLayout::BSHD:
            return {batch, sequence_length, heads, head_dim};
        default:
            throw std::runtime_error("Unsupported attention output layout.");
    }
}

static uint64_t numelFromDims(const std::vector<uint64_t>& dims);

static void validateRopeEffectiveSequenceLengthDims(const ExprNode& node,
                                                    const std::vector<std::vector<uint64_t>>& node_dims) {
    if (node.rope_effective_sequence_length_node == UINT32_MAX) {
        return;
    }
    if (node.rope_effective_sequence_length_node >= node_dims.size()) {
        throw std::runtime_error("RoPE effective sequence length node index is out of range.");
    }
    if (numelFromDims(node_dims[node.rope_effective_sequence_length_node]) != 1) {
        throw std::runtime_error("RoPE effective sequence length metadata must contain exactly one value.");
    }
}

static void validateRopePositionIdsDims(const ExprNode& node,
                                        const std::vector<std::vector<uint64_t>>& node_dims) {
    if (node.rope_position_ids_node == UINT32_MAX) {
        return;
    }
    if (node.lhs >= node_dims.size() || node.rope_position_ids_node >= node_dims.size()) {
        throw std::runtime_error("RoPE position ids node index is out of range.");
    }
    const std::vector<uint64_t>& input_dims = node_dims[node.lhs];
    if (node.rope_sequence_axis >= input_dims.size()) {
        throw std::runtime_error("RoPE sequence axis is out of range while validating position ids.");
    }
    const std::vector<uint64_t>& position_dims = node_dims[node.rope_position_ids_node];
    if (position_dims != std::vector<uint64_t>{input_dims[node.rope_sequence_axis]}) {
        throw std::runtime_error("RoPE explicit position ids must have shape [sequence_axis_extent].");
    }
}

static void validateRaggedValuewiseExtentCarrierDims(const ExprNode& node,
                                                      const std::vector<uint64_t>& partition_carrier_dims) {
    // The row-partition carrier is structural metadata, but device consumers
    // still have an exact physical representation contract. Keep that contract
    // in ordinary shape validation rather than relying on optional FLOP
    // accounting to reject a mismatched carrier.
    switch (node.ragged_runtime_extent_source) {
        case RaggedRuntimeExtentSource::DEVICE_OFFSETS: {
            if (node.ragged_runtime_batch_size == std::numeric_limits<uint64_t>::max()) {
                throw std::runtime_error("ragged valuewise extent batch size overflows offsets carrier shape.");
            }
            const std::vector<uint64_t> expected_dims{node.ragged_runtime_batch_size + 1};
            if (partition_carrier_dims != expected_dims) {
                throw std::runtime_error(
                    "ragged valuewise extent DEVICE_OFFSETS carrier must have shape [batch+1].");
            }
            return;
        }
        case RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT:
            if (partition_carrier_dims != std::vector<uint64_t>{1}) {
                throw std::runtime_error(
                    "ragged valuewise extent DEVICE_ACTIVE_COUNT carrier must have shape [1].");
            }
            return;
        case RaggedRuntimeExtentSource::HOST_EXTENT:
            // HOST_EXTENT is metadata-only and may intentionally alias an
            // ordinary values tensor; it has no device-carrier shape contract.
            return;
    }
    throw std::runtime_error("ragged valuewise extent encountered an unknown physical source.");
}

static std::vector<uint64_t> inferRaggedValuewiseExtentDims(const ExprNode& node,
                                                               const std::vector<uint64_t>& values_dims,
                                                               const std::vector<uint64_t>& partition_carrier_dims) {
    if (node.ragged_runtime_max_active_values == 0 || node.ragged_runtime_elements_per_value == 0) {
        throw std::runtime_error("ragged valuewise extent metadata must be non-zero.");
    }
    (void)partition_carrier_dims;

    // RAGGED_VALUEWISE_EXTENT does not change the logical value shape. Shape
    // inference is also used while CustomLayer graph connections are being
    // constructed, before compile() owns the physical execution contract.
    // Validate DEVICE_OFFSETS / DEVICE_ACTIVE_COUNT carrier shapes at plan
    // stamp time instead, so malformed physical metadata is rejected by
    // compile() rather than by connectToNextLayer().
    uint64_t expected_numel = node.ragged_runtime_max_active_values;
    if (node.ragged_runtime_elements_per_value > std::numeric_limits<uint64_t>::max() / expected_numel) {
        throw std::runtime_error("ragged valuewise extent maximum element count overflows uint64_t.");
    }
    expected_numel *= node.ragged_runtime_elements_per_value;
    if (numelFromDims(values_dims) != expected_numel) {
        throw std::runtime_error("ragged valuewise extent metadata does not match values capacity.");
    }
    return values_dims;
}

static void validateRaggedValuewiseExtentCarriersForStamp(
    const CompiledExecutionStage& stage,
    const std::unordered_map<uint32_t, RuntimeInputValue>& values) {
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel) {
        return;
    }

    for (const ExprNode& node : stage.expr.nodes) {
        if (node.op != ExprOp::RAGGED_VALUEWISE_EXTENT) {
            continue;
        }
        if (node.rhs >= stage.expr.nodes.size()) {
            throw std::runtime_error(
                "ragged valuewise extent partition carrier node is out of range while stamping.");
        }

        const ExprNode& partition_node = stage.expr.nodes[node.rhs];
        if (partition_node.op != ExprOp::INPUT || partition_node.input_slot >= stage.input_value_ids.size()) {
            throw std::runtime_error(
                "ragged valuewise extent requires a direct partition input while stamping.");
        }

        const uint32_t partition_value_id = stage.input_value_ids[partition_node.input_slot];
        const auto value_it = values.find(partition_value_id);
        if (value_it == values.end()) {
            throw std::runtime_error(
                "ragged valuewise extent partition carrier is unavailable while stamping.");
        }

        validateRaggedValuewiseExtentCarrierDims(node, runtimeInputDims(value_it->second));
    }
}

static std::vector<std::vector<uint64_t>> inferExpressionNodeDimsForOptimization(
    const PhysicalExpression& expr, const std::unordered_map<uint32_t, RuntimeInputValue>& root_values) {
    std::vector<std::vector<uint64_t>> node_dims(expr.nodes.size());

    for (size_t i = 0; i < expr.nodes.size(); ++i) {
        const ExprNode& node = expr.nodes[i];

        switch (node.op) {
            case ExprOp::INPUT: {
                auto it = root_values.find(node.input_slot);
                if (it == root_values.end()) {
                    throw std::runtime_error("Missing bound runtime input while inferring expression node dims.");
                }
                node_dims[i] = runtimeInputDims(it->second);
                break;
            }
            case ExprOp::RUNTIME_SCALAR:
            case ExprOp::TENSOR_RUNTIME_SCALAR:
            case ExprOp::SCALAR_FP:
                node_dims[i] = {1};
                break;
            case ExprOp::FILL:
                node_dims[i] = node.fill_dims;
                break;
            case ExprOp::RAGGED_VALUEWISE_EXTENT:
                node_dims[i] = inferRaggedValuewiseExtentDims(node, node_dims.at(node.lhs), node_dims.at(node.rhs));
                break;
            case ExprOp::SEGMENTED_REDUCE_SUM:
            case ExprOp::SEGMENTED_REDUCE_MIN:
            case ExprOp::SEGMENTED_REDUCE_MAX:
            case ExprOp::SEGMENTED_REDUCE_MEAN: {
                const std::vector<uint64_t>& value_dims = node_dims.at(node.lhs);
                const std::vector<uint64_t>& offsets_dims = node_dims.at(node.rhs);
                if (value_dims.empty() || offsets_dims.size() != 1 || offsets_dims[0] == 0) {
                    throw std::runtime_error(
                        "Segmented reduction shape inference for GEMM optimization requires values [N,D...] and non-empty rank-1 offsets.");
                }
                if (node.ragged_runtime_elements_per_value == 0) {
                    throw std::runtime_error(
                        "Segmented reduction shape inference for GEMM optimization requires non-zero elements-per-value metadata.");
                }
                node_dims[i] = value_dims;
                node_dims[i][0] = offsets_dims[0] - 1;
                const uint64_t value_numel = numelFromDims(value_dims);
                if (value_dims[0] == 0 || value_numel % value_dims[0] != 0 ||
                    value_numel / value_dims[0] != node.ragged_runtime_elements_per_value) {
                    throw std::runtime_error(
                        "Segmented reduction shape inference for GEMM optimization found inconsistent elements-per-value metadata.");
                }
                break;
            }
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
            case ExprOp::MIN:
            case ExprOp::MAX:
            case ExprOp::MIN_GRAD_LEFT:
            case ExprOp::MIN_GRAD_RIGHT:
            case ExprOp::MAX_GRAD_LEFT:
            case ExprOp::STOCHASTIC_ROUND_BF16:
            case ExprOp::STOCHASTIC_ROUND_FP16:
            case ExprOp::STOCHASTIC_ROUND_FP8_E4M3:
            case ExprOp::STOCHASTIC_ROUND_FP8_E5M2:
            case ExprOp::MAX_GRAD_RIGHT: {
                std::vector<std::vector<uint64_t>> non_scalar_inputs;
                if (!node_dims[node.lhs].empty()) {
                    non_scalar_inputs.push_back(node_dims[node.lhs]);
                }
                if (!node_dims[node.rhs].empty()) {
                    non_scalar_inputs.push_back(node_dims[node.rhs]);
                }
                if (non_scalar_inputs.empty()) {
                    node_dims[i] = {};
                } else if (non_scalar_inputs.size() == 1) {
                    node_dims[i] = non_scalar_inputs[0];
                } else {
                    std::vector<uint64_t> out_dims;
                    resolveLayoutFromDims(non_scalar_inputs, out_dims);
                    node_dims[i] = std::move(out_dims);
                }
                break;
            }
            case ExprOp::DROPOUT:
                // The seed and the sequence are scalars: the value's dimensions.
                node_dims[i] = node_dims[node.lhs];
                break;
            case ExprOp::WHERE: {
                std::vector<std::vector<uint64_t>> non_scalar_inputs;
                if (!node_dims[node.lhs].empty()) {
                    non_scalar_inputs.push_back(node_dims[node.lhs]);
                }
                if (!node_dims[node.rhs].empty()) {
                    non_scalar_inputs.push_back(node_dims[node.rhs]);
                }
                if (!node_dims[node.aux].empty()) {
                    non_scalar_inputs.push_back(node_dims[node.aux]);
                }
                if (non_scalar_inputs.empty()) {
                    node_dims[i] = {};
                } else if (non_scalar_inputs.size() == 1) {
                    node_dims[i] = non_scalar_inputs[0];
                } else {
                    std::vector<uint64_t> out_dims;
                    resolveLayoutFromDims(non_scalar_inputs, out_dims);
                    node_dims[i] = std::move(out_dims);
                }
                break;
            }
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
            case ExprOp::DIGAMMA:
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
            case ExprOp::LOGICAL_NOT:
            case ExprOp::CAST:
                node_dims[i] = node_dims[node.lhs];
                break;
            case ExprOp::BROADCAST_TO:
                node_dims[i] = inferBroadcastToOutputDims(node_dims[node.lhs], node.broadcast_dims);
                break;
            case ExprOp::ROPE: {
                node_dims[i] = node_dims[node.lhs];
                validateRopeEffectiveSequenceLengthDims(node, node_dims);
                validateRopePositionIdsDims(node, node_dims);
                const std::vector<uint64_t>& dims = node_dims[i];
                if (dims.empty()) {
                    throw std::runtime_error("RoPE requires a tensor input.");
                }
                if (node.rope_sequence_axis >= dims.size() || node.rope_head_dim_axis >= dims.size()) {
                    throw std::runtime_error("RoPE sequence_axis/head_dim_axis are out of range for the input rank.");
                }
                if (node.rope_head_dim_axis + 1 != dims.size()) {
                    throw std::runtime_error(
                        "RoPE currently requires head_dim_axis to be the innermost dimension for coalesced pair rotation.");
                }
                const uint64_t head_dim = dims[node.rope_head_dim_axis];
                const uint64_t rotary_dim = node.rope_rotary_dim == 0 ? head_dim : node.rope_rotary_dim;
                if (rotary_dim == 0 || (rotary_dim & 1ULL) != 0ULL || rotary_dim > head_dim) {
                    throw std::runtime_error("RoPE rotary_dim must be even, non-zero, and <= the head dimension.");
                }
                if (node.rope_scaling_kind == RotaryScalingKind::LongRope) {
                    const uint64_t expected = rotary_dim / 2;
                    if (node.rope_long_rope_short_factors.size() != expected ||
                        node.rope_long_rope_long_factors.size() != expected) {
                        throw std::runtime_error("LongRoPE short/long factor lists must have length rotary_dim / 2.");
                    }
                }
                break;
            }
            case ExprOp::SOFTMAX:
                node_dims[i] = node_dims[node.lhs];
                break;
            case ExprOp::RAGGED_SOFTMAX_BACKWARD:
                if (node.rhs == UINT32_MAX || node.rhs >= node_dims.size() || node_dims[node.rhs] != node_dims[node.lhs]) {
                    throw std::runtime_error("Ragged Softmax backward requires Y and dY with identical shapes.");
                }
                node_dims[i] = node_dims[node.lhs];
                break;
            case ExprOp::RMSNORM:
                node_dims[i] = inferRmsNormOutputDims(node, node_dims[node.lhs], node_dims[node.rhs]);
                break;
            case ExprOp::LAYERNORM:
                node_dims[i] = inferLayerNormOutputDims(node, node_dims[node.lhs], node_dims[node.rhs], node_dims[node.aux]);
                break;
            case ExprOp::LAYERNORM_BACKWARD_X:
            case ExprOp::LAYERNORM_BACKWARD_SCALE:
            case ExprOp::LAYERNORM_BACKWARD_BIAS:
                node_dims[i] = inferLayerNormBackwardOutputDims(
                    node, node_dims[node.lhs], node_dims[node.rhs], node_dims[node.aux]);
                break;
            case ExprOp::RMSNORM_BACKWARD_X:
            case ExprOp::RMSNORM_BACKWARD_SCALE: {
                const std::vector<uint64_t> forward_dims = inferRmsNormOutputDims(node, node_dims[node.lhs], node_dims[node.rhs]);
                if (node.aux == UINT32_MAX || node.aux >= node_dims.size() || node_dims[node.aux] != forward_dims) {
                    throw std::runtime_error("RMSNorm backward dY dimensions must match RMSNorm output dimensions.");
                }
                node_dims[i] = node.op == ExprOp::RMSNORM_BACKWARD_X ? node_dims[node.lhs] : node_dims[node.rhs];
                break;
            }
            case ExprOp::EMBEDDING_LOOKUP:
                node_dims[i] = inferEmbeddingLookupOutputDims(node_dims[node.lhs], node_dims[node.rhs]);
                break;
            case ExprOp::TAKE_ALONG_AXIS:
                node_dims[i] = inferTakeAlongAxisOutputDims(node, node_dims[node.lhs], node_dims[node.rhs]);
                break;
            case ExprOp::TRANSPOSE:
                node_dims[i] = inferTransposeOutputDims(node_dims[node.lhs]);
                break;
            case ExprOp::RESHAPE:
                node_dims[i] = resolveDynamicAliasDims(node_dims[node.lhs], node.reshape_dims, true, "Expression reshape");
                break;
            case ExprOp::STRIDED_VIEW:
                if (node.view_dims.empty() || node.view_strides.size() != node.view_dims.size()) {
                    throw std::runtime_error("Expression strided_view requires dimensions and strides with the same non-zero rank.");
                }
                node_dims[i] = resolveDynamicAliasDims(node_dims[node.lhs], node.view_dims, false, "Expression strided_view");
                break;
            case ExprOp::STRIDED_VIEW_BACKWARD:
                if (node.fill_dims.empty() || node.view_dims.empty() || node.view_strides.size() != node.view_dims.size()) {
                    throw std::runtime_error(
                        "Expression strided_view_backward requires source dimensions and matching view dimensions/strides.");
                }
                node_dims[i] = node.fill_dims;
                break;
            case ExprOp::UNSQUEEZE:
                node_dims[i] = applyNormalizedUnsqueezeDims(node_dims[node.lhs], node.unsqueeze_axes);
                break;
            case ExprOp::SQUEEZE:
                node_dims[i] = applyNormalizedSqueezeDims(node_dims[node.lhs], node.squeeze_axes);
                break;
            case ExprOp::REDUCE_SUM:
            case ExprOp::REDUCE_PROD:
            case ExprOp::REDUCE_MIN:
            case ExprOp::REDUCE_MAX:
            case ExprOp::REDUCE_ARGMIN:
            case ExprOp::REDUCE_ARGMAX:
            case ExprOp::REDUCE_AVG:
            case ExprOp::REDUCE_NORM1:
            case ExprOp::REDUCE_NORM2:
            case ExprOp::REDUCE_SUM_SQUARES: {
                const std::vector<uint64_t>& lhs_dims = node_dims[node.lhs];
                const std::vector<uint64_t> reduction_axes = resolveReductionAxesForInputRank(node.reduction_axes, lhs_dims.size());
                node_dims[i] = StampedEquation::computeReductionOutputDims(lhs_dims, reduction_axes, node.squeeze_axes);
                break;
            }
            case ExprOp::MATMUL:
                node_dims[i] = inferExpressionMatmulOutputDims(node, node_dims[node.lhs], node_dims[node.rhs]);
                break;
            case ExprOp::GEMM:
                node_dims[i] = inferExpressionMatmulOutputDims(node, node_dims[node.lhs], node_dims[node.rhs], &node_dims[node.aux]);
                break;
            case ExprOp::CONV2D:
            case ExprOp::CONV3D:
                node_dims[i] = inferExpressionConvolutionOutputDims(node, node_dims[node.lhs], node_dims[node.rhs]);
                break;
            case ExprOp::CONV2D_BACKWARD_DATA:
            case ExprOp::CONV3D_BACKWARD_DATA:
                node_dims[i] = inferExpressionConvolutionBackwardDataOutputDims(node, node_dims[node.lhs], node_dims[node.rhs]);
                break;
            case ExprOp::CONV2D_BACKWARD_FILTER:
            case ExprOp::CONV3D_BACKWARD_FILTER:
                node_dims[i] = inferExpressionConvolutionBackwardFilterOutputDims(node, node_dims[node.lhs], node_dims[node.rhs]);
                break;
            case ExprOp::REDUCE_MIN_BACKWARD:
            case ExprOp::REDUCE_MAX_BACKWARD:
            case ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD:
            case ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD:
            case ExprOp::SCAN_MIN_BACKWARD:
            case ExprOp::SCAN_MAX_BACKWARD:
            case ExprOp::SEGMENTED_SCAN_MIN_BACKWARD:
            case ExprOp::SEGMENTED_SCAN_MAX_BACKWARD:
                node_dims[i] = node_dims[node.lhs];
                break;
            case ExprOp::ATTENTION: {
                if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX) {
                    throw std::runtime_error("Attention shape inference for GEMM optimization found a malformed ATTENTION node.");
                }
                const auto& q_raw_dims = node_dims[node.lhs];
                const auto& k_raw_dims = node_dims[node.rhs];
                const auto& v_raw_dims = node_dims[node.aux];
                if (node.attention_use_ragged_offsets) {
                    if (node.attention_q_layout != AttentionTensorLayout::BSHD ||
                        node.attention_k_layout != AttentionTensorLayout::BSHD ||
                        node.attention_v_layout != AttentionTensorLayout::BSHD ||
                        node.attention_o_layout != AttentionTensorLayout::BSHD) {
                        throw std::runtime_error("Ragged or mixed attention shape inference requires BSHD layouts.");
                    }
                    const bool queryRagged = q_raw_dims.size() == 3;
                    const bool keyValueRagged = k_raw_dims.size() == 3;
                    if ((q_raw_dims.size() != 3 && q_raw_dims.size() != 4) ||
                        (k_raw_dims.size() != 3 && k_raw_dims.size() != 4) ||
                        (v_raw_dims.size() == 3) != keyValueRagged ||
                        (v_raw_dims.size() != 3 && v_raw_dims.size() != 4)) {
                        throw std::runtime_error("Ragged or mixed attention shape inference found inconsistent q/k/v domains.");
                    }
                    const uint64_t queryHeads = queryRagged ? q_raw_dims.at(1)
                                                            : logicalAttentionDims(q_raw_dims, node.attention_q_layout, "q").heads;
                    const uint64_t qkDim = queryRagged ? q_raw_dims.at(2)
                                                       : logicalAttentionDims(q_raw_dims, node.attention_q_layout, "q").head_dim;
                    const uint64_t kvHeads = keyValueRagged ? k_raw_dims.at(1)
                                                            : logicalAttentionDims(k_raw_dims, node.attention_k_layout, "k").heads;
                    const uint64_t kDim = keyValueRagged ? k_raw_dims.at(2)
                                                         : logicalAttentionDims(k_raw_dims, node.attention_k_layout, "k").head_dim;
                    const uint64_t valueDim = keyValueRagged ? v_raw_dims.at(2)
                                                              : logicalAttentionDims(v_raw_dims, node.attention_v_layout, "v").head_dim;
                    if (queryHeads == 0 || kvHeads == 0 || queryHeads % kvHeads != 0 || qkDim != kDim) {
                        throw std::runtime_error("Ragged or mixed attention shape inference found incompatible q/k/v heads.");
                    }
                    if (queryRagged) {
                        node_dims[i] = {q_raw_dims.at(0), queryHeads, valueDim};
                    } else {
                        const AttentionTensorLogicalDims qLogical = logicalAttentionDims(q_raw_dims, node.attention_q_layout, "q");
                        node_dims[i] = thorAttentionDims(
                            node.attention_o_layout, qLogical.batch, queryHeads, qLogical.sequence_length, valueDim);
                    }
                    break;
                }

                const AttentionTensorLogicalDims q_dims = logicalAttentionDims(q_raw_dims, node.attention_q_layout, "q");
                const AttentionTensorLogicalDims k_dims = logicalAttentionDims(k_raw_dims, node.attention_k_layout, "k");
                const AttentionTensorLogicalDims v_dims = logicalAttentionDims(v_raw_dims, node.attention_v_layout, "v");
                if (q_dims.batch != k_dims.batch || q_dims.batch != v_dims.batch) {
                    throw std::runtime_error("Attention shape inference for GEMM optimization requires matching q/k/v batch dimensions.");
                }
                if (k_dims.heads != v_dims.heads || q_dims.heads % k_dims.heads != 0) {
                    throw std::runtime_error("Attention shape inference for GEMM optimization found incompatible q/k/v head counts.");
                }
                if (k_dims.sequence_length != v_dims.sequence_length || q_dims.head_dim != k_dims.head_dim) {
                    throw std::runtime_error("Attention shape inference for GEMM optimization found incompatible q/k/v sequence/head dimensions.");
                }
                node_dims[i] = thorAttentionDims(node.attention_o_layout, q_dims.batch, q_dims.heads, q_dims.sequence_length, v_dims.head_dim);
                break;
            }
            case ExprOp::DIRECT_CONV1D:
                node_dims[i] = inferDirectConv1dOutputDims(node, node_dims[node.lhs], node_dims[node.rhs]);
                break;
            case ExprOp::DIRECT_CONV1D_BACKWARD_X:
                node_dims[i] = directConv1dInputGradientDims(node, node_dims[node.lhs]);
                break;
            case ExprOp::DIRECT_CONV1D_BACKWARD_FILTER:
                node_dims[i] = node_dims[node.rhs];
                break;
            case ExprOp::DIRECT_CONV1D_BACKWARD_BIAS:
                node_dims[i] = node_dims[node.alpha_node];
                break;
            case ExprOp::ATTENTION_BACKWARD_Q:
                node_dims[i] = node_dims[node.lhs];
                break;
            case ExprOp::ATTENTION_BACKWARD_K:
                node_dims[i] = node_dims[node.rhs];
                break;
            case ExprOp::ATTENTION_BACKWARD_V:
                node_dims[i] = node_dims[node.aux];
                break;
            case ExprOp::ATTENTION_BACKWARD_BIAS:
                if (!node.attention_use_bias || node.alpha_node == UINT32_MAX) {
                    throw std::runtime_error("Attention dBias shape inference for GEMM optimization requires a bias input.");
                }
                node_dims[i] = node_dims[node.alpha_node];
                break;
            case ExprOp::CUDA_KERNEL_OUTPUT: {
                if (node.cuda_kernel_spec_index >= expr.cuda_kernel_expressions.size()) {
                    throw std::runtime_error("CUDA kernel shape inference for GEMM optimization found an invalid kernel spec index.");
                }
                const auto& kernel = expr.cuda_kernel_expressions[node.cuda_kernel_spec_index];
                if (!kernel) {
                    throw std::runtime_error("CUDA kernel shape inference for GEMM optimization found a null kernel definition.");
                }
                const auto& input_specs = kernel->inputs();
                if (input_specs.size() != node.cuda_kernel_input_nodes.size()) {
                    throw std::runtime_error("CUDA kernel shape inference for GEMM optimization found an input binding count mismatch.");
                }

                std::unordered_map<std::string, std::vector<uint64_t>> input_shapes;
                input_shapes.reserve(input_specs.size());
                for (size_t input_idx = 0; input_idx < input_specs.size(); ++input_idx) {
                    const uint32_t input_node_idx = node.cuda_kernel_input_nodes[input_idx];
                    if (input_node_idx >= node_dims.size() || input_node_idx >= i) {
                        throw std::runtime_error(
                            "CUDA kernel shape inference for GEMM optimization found an invalid or forward input node reference.");
                    }
                    input_shapes.emplace(input_specs[input_idx].name, node_dims[input_node_idx]);
                }

                const auto output_shapes = kernel->inferOutputShapesFromInputShapes(input_shapes);
                if (node.cuda_kernel_output_index >= output_shapes.size()) {
                    throw std::runtime_error("CUDA kernel shape inference for GEMM optimization found an invalid output index.");
                }
                node_dims[i] = output_shapes[node.cuda_kernel_output_index];
                break;
            }
            default:
                throw std::runtime_error("inferExpressionNodeDimsForOptimization encountered unsupported ExprOp " + opName(node.op) + ".");
        }
    }

    return node_dims;
}

struct ScaledMatmulPattern {
    uint32_t matmul_node_idx = UINT32_MAX;
    uint32_t lhs_idx = UINT32_MAX;
    uint32_t rhs_idx = UINT32_MAX;
    bool transpose_lhs = false;
    bool transpose_rhs = false;
    double alpha_scale = 1.0;
    uint32_t alpha_node = UINT32_MAX;
    std::optional<DataType> compute_dtype = std::nullopt;
    std::optional<DataType> backward_compute_dtype = std::nullopt;
};

struct ScaledAddendPattern {
    uint32_t node_idx = UINT32_MAX;
    double beta_scale = 1.0;
    uint32_t beta_node = UINT32_MAX;
    bool is_bias_vector = false;
};

struct GemmLoweringPattern {
    uint32_t lhs_idx = UINT32_MAX;
    uint32_t rhs_idx = UINT32_MAX;
    uint32_t addend_idx = UINT32_MAX;
    bool is_bias_epilogue = false;
    std::optional<DataType> matmul_output_dtype = std::nullopt;
    bool transpose_lhs = false;
    bool transpose_rhs = false;
    double alpha_scale = 1.0;
    double beta_scale = 1.0;
    uint32_t alpha_node = UINT32_MAX;
    uint32_t beta_node = UINT32_MAX;
    std::optional<DataType> inherited_compute_dtype = std::nullopt;
    std::optional<DataType> inherited_backward_compute_dtype = std::nullopt;
};

struct MatmulActivationEpiloguePattern {
    uint32_t source_idx = UINT32_MAX;
    MatmulEpilogue epilogue = MatmulEpilogue::Default;
};

static bool isMatmulOp(ExprOp op) {
    return op == ExprOp::MATMUL || op == ExprOp::GEMM;
}

static bool isZeroScalarNode(const PhysicalExpression& expr, uint32_t node_idx) {
    if (node_idx >= expr.nodes.size()) {
        return false;
    }
    const ExprNode& node = expr.nodes[node_idx];
    return node.op == ExprOp::SCALAR_FP && node.scalar_fp == 0.0;
}

static bool canFuseMatmulActivationEpilogue(const PhysicalExpression& expr,
                                            uint32_t node_idx,
                                            const std::vector<std::vector<uint64_t>>& node_dims) {
    if (node_idx >= expr.nodes.size() || node_idx >= node_dims.size()) {
        return false;
    }
    const ExprNode& node = expr.nodes[node_idx];
    if (!isMatmulOp(node.op) || node.matmul_epilogue != MatmulEpilogue::Default ||
        node.matmul_backward_epilogue != MatmulBackwardEpilogue::Default || node.matmul_epilogue_aux != UINT32_MAX ||
        node.matmul_forward_epilogue_aux || node.matmul_packed_row_binding != MatmulPackedRowBinding::None ||
        node_dims[node_idx].size() != 2) {
        return false;
    }

    // The current cuBLASLt epilogue wrapper presents Thor row-major matrices through
    // a column-major transposed view. Keep activation epilogue fusion on the same
    // well-tested non-transposed projection path as the existing bias epilogue.
    if (node.transpose_lhs || node.transpose_rhs || node.transpose_aux) {
        return false;
    }
    return true;
}

static bool tryBuildMatmulActivationEpiloguePattern(const PhysicalExpression& expr,
                                                    uint32_t node_idx,
                                                    const std::vector<std::vector<uint64_t>>& node_dims,
                                                    MatmulActivationEpiloguePattern& out) {
    if (node_idx >= expr.nodes.size() || node_idx >= node_dims.size()) {
        return false;
    }

    const ExprNode& node = expr.nodes[node_idx];
    if (node.op == ExprOp::MAX) {
        uint32_t source_idx = UINT32_MAX;
        if (isZeroScalarNode(expr, node.lhs)) {
            source_idx = node.rhs;
        } else if (isZeroScalarNode(expr, node.rhs)) {
            source_idx = node.lhs;
        } else {
            return false;
        }

        if (!canFuseMatmulActivationEpilogue(expr, source_idx, node_dims)) {
            return false;
        }
        out.source_idx = source_idx;
        out.epilogue = MatmulEpilogue::Relu;
        return true;
    }

    if (node.op != ExprOp::MUL) {
        return false;
    }

    auto attempt_gelu = [&](uint32_t source_idx, uint32_t normcdf_idx) -> bool {
        if (normcdf_idx >= expr.nodes.size() || expr.nodes[normcdf_idx].op != ExprOp::NORMCDF) {
            return false;
        }
        if (!canFuseMatmulActivationEpilogue(expr, source_idx, node_dims)) {
            return false;
        }
        if (source_idx != expr.nodes[normcdf_idx].lhs) {
            return false;
        }
        out.source_idx = source_idx;
        out.epilogue = MatmulEpilogue::Gelu;
        return true;
    };

    return attempt_gelu(node.lhs, node.rhs) || attempt_gelu(node.rhs, node.lhs);
}

static void rewriteAsMatmulActivationEpilogue(PhysicalExpression& expr,
                                              uint32_t node_idx,
                                              const MatmulActivationEpiloguePattern& pattern) {
    if (node_idx >= expr.nodes.size() || pattern.source_idx >= expr.nodes.size()) {
        throw std::runtime_error("Matmul activation epilogue rewrite received an out-of-range node index.");
    }

    const ExprNode activation_node = expr.nodes[node_idx];
    ExprNode replacement = expr.nodes[pattern.source_idx];
    replacement.matmul_epilogue = pattern.epilogue;

    if (activation_node.output_dtype.has_value()) {
        replacement.output_dtype = activation_node.output_dtype;
    }
    if (activation_node.compute_dtype.has_value()) {
        replacement.compute_dtype = activation_node.compute_dtype;
    }
    if (activation_node.backward_output_dtype.has_value()) {
        replacement.backward_output_dtype = activation_node.backward_output_dtype;
    }
    if (activation_node.backward_compute_dtype.has_value()) {
        replacement.backward_compute_dtype = activation_node.backward_compute_dtype;
    }

    expr.nodes[node_idx] = std::move(replacement);
}

static bool tryMatchScaledMatmulPattern(const PhysicalExpression& expr, uint32_t node_idx, ScaledMatmulPattern& out) {
    if (node_idx >= expr.nodes.size()) {
        return false;
    }

    const ExprNode& node = expr.nodes[node_idx];
    if (node.op == ExprOp::MATMUL) {
        if (node.matmul_packed_row_binding != MatmulPackedRowBinding::None || node.matmul_epilogue != MatmulEpilogue::Default) {
            return false;
        }
        out.matmul_node_idx = node_idx;
        out.lhs_idx = node.lhs;
        out.rhs_idx = node.rhs;
        out.transpose_lhs = node.transpose_lhs;
        out.transpose_rhs = node.transpose_rhs;
        out.alpha_scale = 1.0;
        out.alpha_node = UINT32_MAX;
        out.compute_dtype = node.compute_dtype;
        out.backward_compute_dtype = node.backward_compute_dtype;
        return true;
    }

    if (node.op != ExprOp::MUL) {
        return false;
    }

    double scale_fp = 0.0;
    uint32_t scale_node = UINT32_MAX;
    const ExprNode* matmul = nullptr;
    uint32_t matmul_idx = UINT32_MAX;

    if (tryGetLowerableScaleNode(expr, node.lhs, scale_fp, scale_node) && node.rhs < expr.nodes.size() &&
        expr.nodes[node.rhs].op == ExprOp::MATMUL) {
        matmul = &expr.nodes[node.rhs];
        if (matmul->matmul_packed_row_binding != MatmulPackedRowBinding::None || matmul->matmul_epilogue != MatmulEpilogue::Default) {
            return false;
        }
        matmul_idx = node.rhs;
    } else if (tryGetLowerableScaleNode(expr, node.rhs, scale_fp, scale_node) && node.lhs < expr.nodes.size() &&
               expr.nodes[node.lhs].op == ExprOp::MATMUL) {
        matmul = &expr.nodes[node.lhs];
        if (matmul->matmul_packed_row_binding != MatmulPackedRowBinding::None || matmul->matmul_epilogue != MatmulEpilogue::Default) {
            return false;
        }
        matmul_idx = node.lhs;
    } else {
        return false;
    }

    out.matmul_node_idx = matmul_idx;
    out.lhs_idx = matmul->lhs;
    out.rhs_idx = matmul->rhs;
    out.transpose_lhs = matmul->transpose_lhs;
    out.transpose_rhs = matmul->transpose_rhs;
    out.alpha_scale = scale_fp;
    out.alpha_node = scale_node;
    out.compute_dtype = matmul->compute_dtype;
    out.backward_compute_dtype = matmul->backward_compute_dtype;
    return true;
}

static bool tryMatchScaledAddendPattern(const PhysicalExpression& expr,
                                        uint32_t node_idx,
                                        const std::vector<std::vector<uint64_t>>& node_dims,
                                        const std::vector<uint64_t>& expected_dims,
                                        ScaledAddendPattern& out) {
    if (node_idx >= expr.nodes.size() || node_idx >= node_dims.size()) {
        return false;
    }

    const ExprNode& node = expr.nodes[node_idx];

    auto is_compatible_unscaled_addend = [&](uint32_t candidate_idx) -> bool {
        if (candidate_idx >= node_dims.size() || node_dims[candidate_idx].empty()) {
            return false;
        }
        const std::vector<uint64_t>& dims = node_dims[candidate_idx];
        if (dims == expected_dims) {
            out.is_bias_vector = false;
            return true;
        }
        if (expected_dims.size() == 2 && dims.size() == 1 && dims[0] == expected_dims[1]) {
            out.is_bias_vector = true;
            return true;
        }
        return false;
    };

    // First, prefer matching an explicitly scaled addend like beta * C or C * beta.
    // Otherwise a MUL node whose overall dims match would be incorrectly treated as
    // an unscaled addend with beta = 1.
    if (node.op == ExprOp::MUL) {
        double scale_fp = 0.0;
        uint32_t scale_node = UINT32_MAX;

        if (tryGetLowerableScaleNode(expr, node.lhs, scale_fp, scale_node)) {
            if (is_compatible_unscaled_addend(node.rhs)) {
                out.node_idx = node.rhs;
                out.beta_scale = scale_fp;
                out.beta_node = scale_node;
                return true;
            }
        }

        if (tryGetLowerableScaleNode(expr, node.rhs, scale_fp, scale_node)) {
            if (is_compatible_unscaled_addend(node.lhs)) {
                out.node_idx = node.lhs;
                out.beta_scale = scale_fp;
                out.beta_node = scale_node;
                return true;
            }
        }
    }

    // Fallback: plain unscaled matrix addend C or rank-1 bias vector.
    if (is_compatible_unscaled_addend(node_idx)) {
        out.node_idx = node_idx;
        out.beta_scale = 1.0;
        out.beta_node = UINT32_MAX;
        return true;
    }

    return false;
}

static std::optional<DataType> materializedDTypeForGemmOperand(const PhysicalExpression& expr, uint32_t node_idx) {
    if (node_idx >= expr.nodes.size()) {
        return std::nullopt;
    }

    const ExprNode& node = expr.nodes[node_idx];
    if (node.op == ExprOp::INPUT || node.op == ExprOp::RUNTIME_SCALAR || node.op == ExprOp::TENSOR_RUNTIME_SCALAR) {
        // INPUT nodes may intentionally expose a promoted logical output dtype while
        // remaining backed by lower-precision runtime storage.  Generic fused kernels
        // can perform that load conversion, but cuBLASLt consumes the materialized
        // tensor directly and therefore sees input_tensor_dtype.
        return node.input_tensor_dtype.has_value() ? node.input_tensor_dtype : node.output_dtype;
    }

    return node.output_dtype;
}

static bool gemmLoweringHasCompatibleRegularAddendDType(const PhysicalExpression& dtype_resolved_expr,
                                                        uint32_t add_or_sub_node_idx,
                                                        const ScaledMatmulPattern& matmul,
                                                        const ScaledAddendPattern& addend) {
    if (add_or_sub_node_idx >= dtype_resolved_expr.nodes.size()) {
        return false;
    }

    const ExprNode& add_or_sub_node = dtype_resolved_expr.nodes[add_or_sub_node_idx];
    const std::optional<DataType> lhs_dtype = materializedDTypeForGemmOperand(dtype_resolved_expr, matmul.lhs_idx);
    const std::optional<DataType> rhs_dtype = materializedDTypeForGemmOperand(dtype_resolved_expr, matmul.rhs_idx);
    const std::optional<DataType> addend_dtype = materializedDTypeForGemmOperand(dtype_resolved_expr, addend.node_idx);
    const ExprNode& addend_node = dtype_resolved_expr.nodes[addend.node_idx];
    if (!lhs_dtype.has_value() || !rhs_dtype.has_value() || !addend_dtype.has_value() ||
        !addend_node.output_dtype.has_value() || !add_or_sub_node.output_dtype.has_value()) {
        return false;
    }

    const bool fp8_operands = lhs_dtype.value() == DataType::FP8_E4M3 || lhs_dtype.value() == DataType::FP8_E5M2 ||
                              rhs_dtype.value() == DataType::FP8_E4M3 || rhs_dtype.value() == DataType::FP8_E5M2;
    if (fp8_operands) {
        // FP8 cuBLASLt plans intentionally support a broader C/D dtype surface.  The
        // existing compiler support-table validation remains authoritative for them.
        return true;
    }

    // Thor's regular FP32/FP16/BF16 cuBLASLt GEMM plans require C and D to share
    // one materialized dtype.  Also require the addend's logical value dtype to
    // match that storage dtype.  A direct optimizer weight input is commonly stored
    // as BF16/FP16 but intentionally exposed as FP32 for pointwise update arithmetic;
    // absorbing that promoted value into GEMM loses the explicit conversion boundary
    // and can make the staged compiler plan C as FP32 while stamping binds the original
    // low-precision tensor.  Leave such expressions as MATMUL plus a fused pointwise
    // stage, where the existing input load conversion is explicit and well-defined.
    return addend_dtype.value() == addend_node.output_dtype.value() &&
           addend_dtype.value() == add_or_sub_node.output_dtype.value();
}

static bool tryBuildGemmLoweringPattern(const PhysicalExpression& expr,
                                        const PhysicalExpression& dtype_resolved_expr,
                                        uint32_t node_idx,
                                        const std::vector<std::vector<uint64_t>>& node_dims,
                                        GemmLoweringPattern& out) {
    if (node_idx >= expr.nodes.size() || node_idx >= node_dims.size()) {
        return false;
    }

    const ExprNode& node = expr.nodes[node_idx];
    if (node.op != ExprOp::ADD && node.op != ExprOp::SUB) {
        return false;
    }

    auto attempt = [&](uint32_t matmul_candidate, uint32_t addend_candidate, double matmul_sign, double addend_sign) -> bool {
        ScaledMatmulPattern matmul;
        if (!tryMatchScaledMatmulPattern(expr, matmul_candidate, matmul)) {
            return false;
        }
        if (matmul.matmul_node_idx >= node_dims.size()) {
            return false;
        }
        const std::vector<uint64_t>& matmul_dims = node_dims[matmul.matmul_node_idx];
        if (matmul_dims.size() != 2) {
            return false;
        }

        ScaledAddendPattern addend;
        if (!tryMatchScaledAddendPattern(expr, addend_candidate, node_dims, matmul_dims, addend)) {
            return false;
        }
        if (!gemmLoweringHasCompatibleRegularAddendDType(dtype_resolved_expr, node_idx, matmul, addend)) {
            return false;
        }
        if (addend.is_bias_vector) {
            // cuBLASLt bias epilogues add the bias vector directly.  Do not lower scaled
            // or subtracted bias-vector expressions into this pattern until an explicit
            // pre-scaled-bias materialization policy exists.
            if (matmul_sign != 1.0 || addend_sign != 1.0 || addend.beta_scale != 1.0 || addend.beta_node != UINT32_MAX) {
                return false;
            }
            // The current cuBLASLt bias-epilogue wrapper handles the hot row-major projection
            // case.  Leave transposed matmul+bias expressions on the generic path until their
            // exact epilogue contract is added deliberately.
            if (matmul.transpose_lhs || matmul.transpose_rhs) {
                return false;
            }
            // Do not silently turn ``matmul(..., output_dtype=X) + bias_dtype=Y`` into a
            // different materialized output dtype through generic ADD promotion.  Projection
            // bias epilogues are a no-extra-kernel path only when the public add result keeps
            // the matmul output dtype.
            const ExprNode& matmul_node = expr.nodes[matmul.matmul_node_idx];
            if (matmul_node.output_dtype.has_value() && node.output_dtype.has_value() &&
                matmul_node.output_dtype.value() != node.output_dtype.value()) {
                throw std::runtime_error(
                    "GEMM bias epilogue requires the bias tensor dtype to match the matmul output dtype; Thor will not insert an implicit conversion for a cuBLASLt bias epilogue.");
            }
        }

        out.lhs_idx = matmul.lhs_idx;
        out.rhs_idx = matmul.rhs_idx;
        out.addend_idx = addend.node_idx;
        out.is_bias_epilogue = addend.is_bias_vector;
        out.matmul_output_dtype = expr.nodes[matmul.matmul_node_idx].output_dtype;
        out.transpose_lhs = matmul.transpose_lhs;
        out.transpose_rhs = matmul.transpose_rhs;
        out.alpha_scale = matmul_sign * matmul.alpha_scale;
        out.beta_scale = addend_sign * addend.beta_scale;
        out.alpha_node = matmul.alpha_node;
        out.beta_node = addend.beta_node;
        out.inherited_compute_dtype = matmul.compute_dtype;
        out.inherited_backward_compute_dtype = matmul.backward_compute_dtype;
        return true;
    };

    if (node.op == ExprOp::ADD) {
        if (attempt(node.lhs, node.rhs, 1.0, 1.0)) {
            return true;
        }
        if (attempt(node.rhs, node.lhs, 1.0, 1.0)) {
            return true;
        }
        return false;
    }

    if (attempt(node.lhs, node.rhs, 1.0, -1.0)) {
        return true;
    }
    if (attempt(node.rhs, node.lhs, -1.0, 1.0)) {
        return true;
    }
    return false;
}

static void collectGemmRewriteReachableNodes(const PhysicalExpression& expr,
                                               uint32_t node_idx,
                                               std::unordered_set<uint32_t>& reachable) {
    if (node_idx == UINT32_MAX) {
        return;
    }
    if (node_idx >= expr.nodes.size()) {
        throw std::runtime_error("GEMM rewrite reachability encountered an out-of-range node index.");
    }
    if (!reachable.insert(node_idx).second) {
        return;
    }

    const ExprNode& node = expr.nodes[node_idx];
    if (Expression::isLeafOp(node.op)) {
        return;
    }

    if (node.lhs != UINT32_MAX) {
        collectGemmRewriteReachableNodes(expr, node.lhs, reachable);
    }
    if ((Expression::isBinaryOp(node.op) || Expression::isTernaryOp(node.op)) && node.rhs != UINT32_MAX) {
        collectGemmRewriteReachableNodes(expr, node.rhs, reachable);
    }
    if (Expression::isTernaryOp(node.op) && node.aux != UINT32_MAX) {
        collectGemmRewriteReachableNodes(expr, node.aux, reachable);
    }

    // GEMM carries a few logical dependencies outside the ordinary lhs/rhs/aux
    // child convention. They are usually runtime scalars or an epilogue auxiliary
    // value, but include them so the retention rule remains correct as those
    // contracts evolve.
    if (isMatmulOp(node.op)) {
        if (node.op == ExprOp::GEMM && node.aux != UINT32_MAX) {
            collectGemmRewriteReachableNodes(expr, node.aux, reachable);
        }
        if (node.alpha_node != UINT32_MAX) {
            collectGemmRewriteReachableNodes(expr, node.alpha_node, reachable);
        }
        if (node.beta_node != UINT32_MAX) {
            collectGemmRewriteReachableNodes(expr, node.beta_node, reachable);
        }
        if (node.matmul_epilogue_aux != UINT32_MAX) {
            collectGemmRewriteReachableNodes(expr, node.matmul_epilogue_aux, reachable);
        }
    }
}

static bool gemmRewriteWouldBypassRetainedDescendant(
    const PhysicalExpression& expr,
    uint32_t rewrite_root_idx,
    const std::unordered_set<uint32_t>* retained_forward_nodes) {
    if (retained_forward_nodes == nullptr || retained_forward_nodes->empty()) {
        return false;
    }

    std::unordered_set<uint32_t> reachable;
    collectGemmRewriteReachableNodes(expr, rewrite_root_idx, reachable);
    reachable.erase(rewrite_root_idx);

    for (uint32_t retained_node_idx : *retained_forward_nodes) {
        if (reachable.contains(retained_node_idx)) {
            return true;
        }
    }
    return false;
}

static bool denseRowMajorTensorForGeluAuxProbe(const PhysicalExpression& expr,
                                                uint32_t node_idx,
                                                const std::unordered_map<uint32_t, RuntimeInputValue>& root_values,
                                                Tensor& out) {
    if (node_idx >= expr.nodes.size()) {
        return false;
    }
    const ExprNode& node = expr.nodes[node_idx];
    if (node.op != ExprOp::INPUT || node.input_slot == UINT32_MAX) {
        return false;
    }
    auto it = root_values.find(node.input_slot);
    if (it == root_values.end() || !std::holds_alternative<Tensor>(it->second)) {
        return false;
    }
    out = std::get<Tensor>(it->second);
    const std::vector<uint64_t> dims = out.getDimensions();
    const std::vector<uint64_t> strides = out.getStridesElements();
    return dims.size() == 2 && strides.size() == 2 && strides[1] == 1 && strides[0] == dims[1];
}

static bool canProvideForwardGeluAux(const PhysicalExpression& expr,
                                     const PhysicalExpression& dtype_view,
                                     uint32_t activation_root_idx,
                                     const MatmulActivationEpiloguePattern& pattern,
                                     const std::vector<std::vector<uint64_t>>& node_dims,
                                     const std::unordered_map<uint32_t, RuntimeInputValue>& root_values) {
    if (pattern.epilogue != MatmulEpilogue::Gelu || pattern.source_idx >= expr.nodes.size() ||
        activation_root_idx >= expr.nodes.size() || pattern.source_idx >= node_dims.size()) {
        return false;
    }
    const ExprNode& source = expr.nodes[pattern.source_idx];
    if (!isMatmulOp(source.op) || source.transpose_lhs || source.transpose_rhs || source.transpose_aux ||
        source.matmul_packed_row_binding != MatmulPackedRowBinding::None ||
        source.matmul_backward_epilogue != MatmulBackwardEpilogue::Default ||
        source.matmul_epilogue_aux != UINT32_MAX) {
        return false;
    }
    const std::vector<uint64_t>& output_dims = node_dims[pattern.source_idx];
    if (output_dims.size() != 2 || output_dims[1] == 0 || (output_dims[1] % 8U) != 0U) {
        // cuBLASLt documents GELU_AUX AUX_LD as a multiple-of-eight contract.
        // BR4 intentionally falls back to the BR3 unfused path rather than
        // allocating a second producer or replaying the affine operation.
        return false;
    }

    Tensor lhs;
    Tensor rhs;
    if (!denseRowMajorTensorForGeluAuxProbe(expr, source.lhs, root_values, lhs) ||
        !denseRowMajorTensorForGeluAuxProbe(expr, source.rhs, root_values, rhs)) {
        return false;
    }
    const std::vector<uint64_t> lhs_dims = lhs.getDimensions();
    const std::vector<uint64_t> rhs_dims = rhs.getDimensions();
    if (lhs_dims[1] != rhs_dims[0] || lhs_dims[0] != output_dims[0] || rhs_dims[1] != output_dims[1]) {
        return false;
    }

    bool has_addend = false;
    bool addend_is_bias = false;
    DataType c_dtype = dtype_view.nodes.at(pattern.source_idx).output_dtype.value_or(lhs.getDataType());
    if (source.op == ExprOp::GEMM) {
        if (source.aux >= expr.nodes.size()) {
            return false;
        }
        const ExprNode& aux_node = expr.nodes[source.aux];
        if (aux_node.op != ExprOp::INPUT || aux_node.input_slot == UINT32_MAX) {
            return false;
        }
        auto aux_it = root_values.find(aux_node.input_slot);
        if (aux_it == root_values.end() || !std::holds_alternative<Tensor>(aux_it->second)) {
            return false;
        }
        const Tensor& addend = std::get<Tensor>(aux_it->second);
        const std::vector<uint64_t> addend_dims = addend.getDimensions();
        has_addend = true;
        addend_is_bias = addend_dims.size() == 1 && addend_dims[0] == output_dims[1];
        if (!addend_is_bias) {
            // BR4's first provider contract deliberately targets the common FC
            // bias/no-bias epilogue. Matrix-C fusion can be enabled later after
            // its beta/layout cases receive the same qualification coverage.
            return false;
        }
        c_dtype = addend.getDataType();
    }

    const ExprNode& dtype_source = dtype_view.nodes.at(pattern.source_idx);
    const DataType output_dtype = dtype_source.output_dtype.value_or(lhs.getDataType());
    const DataType compute_dtype = source.compute_dtype.value_or(output_dtype);
    const CublasMatrixMultiply::MatmulDataTypes data_types{
        lhs.getDataType(), rhs.getDataType(), has_addend && !addend_is_bias ? c_dtype : output_dtype, output_dtype, compute_dtype};

    const int32_t a_rows = static_cast<int32_t>(lhs_dims[0]);
    const int32_t a_cols = static_cast<int32_t>(lhs_dims[1]);
    const int32_t b_rows = static_cast<int32_t>(rhs_dims[0]);
    const int32_t b_cols = static_cast<int32_t>(rhs_dims[1]);
    if (static_cast<uint64_t>(a_rows) != lhs_dims[0] || static_cast<uint64_t>(a_cols) != lhs_dims[1] ||
        static_cast<uint64_t>(b_rows) != rhs_dims[0] || static_cast<uint64_t>(b_cols) != rhs_dims[1]) {
        return false;
    }
    const int32_t ld_a = a_cols;
    const int32_t ld_b = b_cols;
    const int32_t ld_c = b_cols;
    const int32_t ld_d = b_cols;

    try {
        return CublasMatrixMultiply::instance()
            .selectGemmWithEpilogueAlgorithm(lhs.getPlacement().getDeviceNum(),
                                             a_rows,
                                             a_cols,
                                             b_rows,
                                             b_cols,
                                             ld_a,
                                             ld_b,
                                             ld_c,
                                             ld_d,
                                             false,
                                             false,
                                             data_types,
                                             CublasMatrixMultiply::EpilogueFusion::Gelu,
                                             has_addend,
                                             addend_is_bias,
                                             std::nullopt,
                                             true,
                                             b_cols)
            .has_value();
    } catch (const std::invalid_argument&) {
        // Unsupported dtype/scale combinations are a capability miss, not a
        // reason to make training fail. BR3 remains the qualified fallback.
        return false;
    } catch (const std::runtime_error& error) {
        // Some cuBLASLt versions report unsupported epilogue/dtype combinations
        // through descriptor setup rather than by returning zero heuristics.
        // Only swallow capability-style statuses; allocation/device failures
        // must remain visible to the caller.
        const std::string message = error.what();
        if (message.find("CUBLAS_STATUS_NOT_SUPPORTED") != std::string::npos ||
            message.find("CUBLAS_STATUS_INVALID_VALUE") != std::string::npos ||
            message.find("CUBLAS_STATUS_ARCH_MISMATCH") != std::string::npos) {
            return false;
        }
        throw;
    }
}

enum class GemmOptimizationPurpose : uint8_t {
    Ordinary = 0,
    TrainingBackwardPreview = 1,
    TrainingRetainedForward = 2,
};

static void optimizeExpressionGemmPatternsInPlace(
    PhysicalExpression& expr,
    const std::unordered_map<uint32_t, RuntimeInputValue>& root_values,
    const PhysicalExpression* dtype_resolved_expr = nullptr,
    const std::unordered_set<uint32_t>* retained_forward_nodes = nullptr,
    GemmOptimizationPurpose purpose = GemmOptimizationPurpose::Ordinary,
    const std::unordered_set<uint32_t>* retained_forward_epilogue_aux_nodes = nullptr,
    const std::unordered_set<uint32_t>* allowed_forward_epilogue_aux_nodes = nullptr) {
    if (expr.nodes.empty() || !expressionHasPotentialGemmLoweringPattern(expr)) {
        return;
    }

    const PhysicalExpression& dtype_view = dtype_resolved_expr != nullptr ? *dtype_resolved_expr : expr;
    if (dtype_view.nodes.size() != expr.nodes.size()) {
        throw std::runtime_error("GEMM lowering dtype view does not match the expression node topology.");
    }

    std::vector<std::vector<uint64_t>> node_dims = inferExpressionNodeDimsForOptimization(expr, root_values);

    for (uint32_t node_idx = 0; node_idx < expr.nodes.size(); ++node_idx) {
        GemmLoweringPattern pattern;
        if (!tryBuildGemmLoweringPattern(expr, dtype_view, node_idx, node_dims, pattern)) {
            continue;
        }
        if (gemmRewriteWouldBypassRetainedDescendant(expr, node_idx, retained_forward_nodes)) {
            // BR3: lowering an ADD/SUB into GEMM is allowed to replace the
            // requested value at node_idx itself, but it must not make a retained
            // descendant reachable only through a separate hidden-output branch.
            // Without a backend auxiliary provider that would turn retention into
            // duplicate forward compute (for example MATMUL plus a second GEMM).
            continue;
        }

        ExprNode& node = expr.nodes[node_idx];
        node.op = ExprOp::GEMM;
        node.lhs = pattern.lhs_idx;
        node.rhs = pattern.rhs_idx;
        node.aux = pattern.addend_idx;
        node.alpha_fp = pattern.alpha_scale;
        node.beta_fp = pattern.beta_scale;
        node.alpha_node = pattern.alpha_node;
        node.beta_node = pattern.beta_node;
        node.transpose_lhs = pattern.transpose_lhs;
        node.transpose_rhs = pattern.transpose_rhs;
        node.transpose_aux = false;
        if (pattern.is_bias_epilogue && pattern.matmul_output_dtype.has_value()) {
            // A rank-1 bias epilogue is a no-extra-kernel replacement for
            // ``matmul(..., output_dtype=X) + bias``.  Preserve the matmul's
            // explicit materialized dtype instead of letting generic ADD dtype
            // promotion turn the public result into the bias dtype.  Runtime
            // stamping will then fail loudly if the provided bias tensor does
            // not already match this dtype.
            node.output_dtype = pattern.matmul_output_dtype.value();
            if (!node.backward_output_dtype.has_value()) {
                node.backward_output_dtype = pattern.matmul_output_dtype.value();
            }
        }
        node.reduction_axes.clear();
        node.squeeze_axes.clear();
        node.unsqueeze_axes.clear();
        node.fill_dims.clear();
        if (!node.compute_dtype.has_value() && pattern.inherited_compute_dtype.has_value()) {
            node.compute_dtype = pattern.inherited_compute_dtype.value();
        }
        if (!node.backward_compute_dtype.has_value() && pattern.inherited_backward_compute_dtype.has_value()) {
            node.backward_compute_dtype = pattern.inherited_backward_compute_dtype.value();
        }
    }

    for (uint32_t node_idx = 0; node_idx < expr.nodes.size(); ++node_idx) {
        MatmulActivationEpiloguePattern pattern;
        if (!tryBuildMatmulActivationEpiloguePattern(expr, node_idx, node_dims, pattern)) {
            continue;
        }
        const bool bypasses_retained =
            gemmRewriteWouldBypassRetainedDescendant(expr, node_idx, retained_forward_nodes);
        const bool aux_requested = retained_forward_epilogue_aux_nodes != nullptr &&
                                   retained_forward_epilogue_aux_nodes->contains(node_idx);
        const bool training_preview = purpose == GemmOptimizationPurpose::TrainingBackwardPreview;
        const bool training_retained = purpose == GemmOptimizationPurpose::TrainingRetainedForward;

        bool provide_forward_aux = false;
        const bool aux_node_allowed = allowed_forward_epilogue_aux_nodes == nullptr ||
                                      allowed_forward_epilogue_aux_nodes->contains(node_idx);
        if (aux_node_allowed && pattern.epilogue == MatmulEpilogue::Gelu && (training_preview || aux_requested)) {
            provide_forward_aux = canProvideForwardGeluAux(
                expr, dtype_view, node_idx, pattern, node_dims, root_values);
        }

        if (training_preview) {
            // A training preview must only expose an activation epilogue to
            // AutoDiff if its backward prerequisite can be produced by the same
            // real forward operation. Otherwise keep the exact expression graph
            // so BR1/BR2 request ordinary retained values and BR3 preserves one
            // affine producer. ReLU has no forward-aux provider in BR4.
            if (!provide_forward_aux) {
                continue;
            }
        } else if (training_retained) {
            if (aux_requested) {
                if (!provide_forward_aux) {
                    continue;
                }
            } else if (bypasses_retained) {
                continue;
            }
        } else if (bypasses_retained) {
            continue;
        }

        rewriteAsMatmulActivationEpilogue(expr, node_idx, pattern);
        expr.nodes[node_idx].matmul_forward_epilogue_aux = provide_forward_aux;
        node_dims[node_idx] = node_dims[pattern.source_idx];
    }
}

std::unordered_map<std::string, std::vector<uint64_t>> FusedEquation::makeSingleOutputRequestedShapeMap(
    const std::vector<uint64_t>& requestedOutputShape) const {
    std::unordered_map<std::string, std::vector<uint64_t>> requested;

    if (requestedOutputShape.empty()) {
        return requested;
    }

    const auto outputNames = getOutputNames();
    if (outputNames.size() != 1) {
        throw std::runtime_error(
            "Single-output requested-shape stamp overload called on an equation that does not have exactly one output.");
    }

    requested.emplace(outputNames[0], requestedOutputShape);
    return requested;
}

static bool dimsResolveToSingleElement(const std::vector<uint64_t>& dims) {
    if (dims.empty()) {
        return true;
    }
    uint64_t numel = 1;
    for (uint64_t d : dims) {
        numel *= d;
    }
    return numel == 1;
}

static std::vector<uint64_t> resolveMatmulOutputDimsFromInputs(const CompiledMatmul& compiled_stage,
                                                               const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    const size_t min_expected_inputs = compiled_stage.op == ExprOp::MATMUL ? 2u : 3u;
    if (stage_input_dims.size() < min_expected_inputs) {
        throw std::runtime_error("Matmul/gemm stage expected at least " + std::to_string(min_expected_inputs) + " input shapes.");
    }

    const auto& a_dims = stage_input_dims[0];
    const auto& b_dims = stage_input_dims[1];

    std::vector<uint64_t> out_dims;
    if (compiled_stage.op == ExprOp::MATMUL && compiled_stage.column_groups != 1) {
        out_dims = columnGroupMatmulOutputDims(compiled_stage.column_groups,
                                               compiled_stage.packed_row_binding == MatmulPackedRowBinding::RowsAAndRowsB,
                                               a_dims,
                                               b_dims,
                                               compiled_stage.transpose_lhs,
                                               compiled_stage.transpose_rhs);
    } else if (compiled_stage.op == ExprOp::MATMUL) {
        out_dims = planBatchedMatmulShape(a_dims, b_dims, compiled_stage.transpose_lhs, compiled_stage.transpose_rhs).output_dimensions;
    } else {
        if (a_dims.size() != 2 || b_dims.size() != 2) {
            throw std::runtime_error("GEMM stage currently only supports rank-2 matrix operands.");
        }
        const uint64_t a_rows = compiled_stage.transpose_lhs ? a_dims[1] : a_dims[0];
        const uint64_t a_cols = compiled_stage.transpose_lhs ? a_dims[0] : a_dims[1];
        const uint64_t b_rows = compiled_stage.transpose_rhs ? b_dims[1] : b_dims[0];
        const uint64_t b_cols = compiled_stage.transpose_rhs ? b_dims[0] : b_dims[1];
        if (a_cols != b_rows) {
            throw std::runtime_error("GEMM stage has incompatible matrix dimensions.");
        }
        out_dims = {a_rows, b_cols};
    }

    if (compiled_stage.op == ExprOp::GEMM) {
        const auto& c_dims = stage_input_dims[2];
        if (c_dims.size() == 1) {
            if (compiled_stage.transpose_aux || c_dims[0] != out_dims[1]) {
                throw std::runtime_error("GEMM bias epilogue addend must have shape [output_columns].");
            }
        } else if (c_dims.size() == 2) {
            std::vector<uint64_t> expected_c = compiled_stage.transpose_aux ? std::vector<uint64_t>{out_dims[1], out_dims[0]} : out_dims;
            if (c_dims != expected_c) {
                throw std::runtime_error("GEMM addend tensor dimensions are incompatible with the matmul output.");
            }
        } else {
            throw std::runtime_error("GEMM addend currently must be rank-2 or a rank-1 bias epilogue vector.");
        }
    }

    auto validate_scalar_input_dims = [&](uint32_t input_slot, const char* label) {
        if (input_slot == UINT32_MAX) {
            return;
        }
        if (input_slot >= stage_input_dims.size()) {
            throw std::runtime_error(std::string("Matmul/gemm ") + label + " scale input slot is out of range.");
        }
        if (!dimsResolveToSingleElement(stage_input_dims[input_slot])) {
            throw std::runtime_error(std::string("Matmul/gemm ") + label + " scale expression must resolve to a single element.");
        }
    };

    validate_scalar_input_dims(compiled_stage.alpha_input_slot, "alpha");
    validate_scalar_input_dims(compiled_stage.beta_input_slot, "beta");
    if (compiled_stage.backward_epilogue != MatmulBackwardEpilogue::Default) {
        if (compiled_stage.epilogue_aux_input_slot == UINT32_MAX || compiled_stage.epilogue_aux_input_slot >= stage_input_dims.size()) {
            throw std::runtime_error("Matmul/gemm backward epilogue aux input slot is out of range.");
        }
        if (stage_input_dims[compiled_stage.epilogue_aux_input_slot] != out_dims) {
            throw std::runtime_error("Matmul/gemm backward epilogue aux dimensions must match the matrix output dimensions.");
        }
    }
    return out_dims;
}

static uint64_t ceilDivPositive(uint64_t numerator, uint64_t denominator) {
    if (numerator == 0 || denominator == 0) {
        throw std::runtime_error("ceilDivPositive requires positive operands.");
    }
    return (numerator + denominator - 1) / denominator;
}

static std::vector<uint64_t> resolveAttentionOutputDimsFromInputs(const CompiledAttention& compiled_stage,
                                                                  const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    if (stage_input_dims.size() < 3) {
        throw std::runtime_error("Attention stage expected q/k/v input shapes.");
    }

    if (compiled_stage.use_ragged_offsets) {
        if (compiled_stage.q_layout != AttentionTensorLayout::BSHD || compiled_stage.k_layout != AttentionTensorLayout::BSHD ||
            compiled_stage.v_layout != AttentionTensorLayout::BSHD || compiled_stage.o_layout != AttentionTensorLayout::BSHD) {
            throw std::runtime_error("Ragged or mixed attention requires token-major BSHD layouts.");
        }
        const auto& q = stage_input_dims.at(0);
        const auto& k = stage_input_dims.at(1);
        const auto& v = stage_input_dims.at(2);
        const bool queryRagged = q.size() == 3;
        const bool keyValueRagged = k.size() == 3;
        if ((q.size() != 3 && q.size() != 4) || (k.size() != 3 && k.size() != 4) ||
            (v.size() == 3) != keyValueRagged || (v.size() != 3 && v.size() != 4)) {
            throw std::runtime_error(
                "Ragged or mixed attention requires Q and O to share one sequence domain and K/V to share the other.");
        }

        size_t nextOptional = 3;
        if (compiled_stage.use_bias) ++nextOptional;
        if (compiled_stage.use_padding_mask) nextOptional += 2;
        if (stage_input_dims.size() <= nextOptional + 1) {
            throw std::runtime_error("Ragged or mixed attention expected query and key/value row partitions.");
        }
        const auto& qOffsets = stage_input_dims.at(nextOptional);
        const auto& kvOffsets = stage_input_dims.at(nextOptional + 1);
        if (qOffsets.size() != 1 || qOffsets.at(0) < 2) {
            throw std::runtime_error("Attention ragged q_offsets shape must be [B + 1].");
        }
        if (kvOffsets.size() != 1 || kvOffsets.at(0) < 2) {
            throw std::runtime_error("Attention ragged kv_offsets shape must be [B + 1].");
        }

        // A rank-4 sequence domain carries an explicit batch dimension even when the
        // direct Expression API uses ragged offsets to pack its valid tokens at the
        // front of BSHD storage.  Validate each row partition against that known batch
        // before comparing the two partitions with each other.  Otherwise a malformed
        // q_offsets tensor can be reported as a cross-domain batch mismatch instead of
        // the more useful q_offsets [B + 1] contract violation.
        std::optional<uint64_t> knownBatch;
        if (q.size() == 4) {
            knownBatch = logicalAttentionDims(q, compiled_stage.q_layout, "q").batch;
        }
        if (k.size() == 4) {
            const uint64_t keyValueBatch = logicalAttentionDims(k, compiled_stage.k_layout, "k").batch;
            if (knownBatch.has_value() && knownBatch.value() != keyValueBatch) {
                throw std::runtime_error(
                    "Ragged or mixed attention query and key/value row partitions must describe the same batch size.");
            }
            knownBatch = keyValueBatch;
        }
        if (knownBatch.has_value()) {
            if (qOffsets.at(0) != knownBatch.value() + 1) {
                throw std::runtime_error("Attention ragged q_offsets shape must be [B + 1].");
            }
            if (kvOffsets.at(0) != knownBatch.value() + 1) {
                throw std::runtime_error("Attention ragged kv_offsets shape must be [B + 1].");
            }
        }
        if (qOffsets.at(0) != kvOffsets.at(0)) {
            throw std::runtime_error("Ragged or mixed attention query and key/value row partitions must describe the same batch size.");
        }
        const uint64_t batch = qOffsets.at(0) - 1;

        uint64_t queryExtent = 0;
        uint64_t queryHeads = 0;
        uint64_t qkDim = 0;
        if (queryRagged) {
            queryExtent = q.at(0);
            queryHeads = q.at(1);
            qkDim = q.at(2);
        } else {
            const AttentionTensorLogicalDims qLogical = logicalAttentionDims(q, compiled_stage.q_layout, "q");
            if (qLogical.batch != batch) {
                throw std::runtime_error("Dense query batch must match the mixed-attention row-partition batch.");
            }
            queryExtent = qLogical.sequence_length;
            queryHeads = qLogical.heads;
            qkDim = qLogical.head_dim;
        }

        uint64_t kvExtent = 0;
        uint64_t kvHeads = 0;
        uint64_t kDim = 0;
        uint64_t valueDim = 0;
        if (keyValueRagged) {
            if (k.at(0) != v.at(0) || k.at(1) != v.at(1)) {
                throw std::runtime_error("Ragged K/V packed token capacities and head counts must match.");
            }
            kvExtent = k.at(0);
            kvHeads = k.at(1);
            kDim = k.at(2);
            valueDim = v.at(2);
        } else {
            const AttentionTensorLogicalDims kLogical = logicalAttentionDims(k, compiled_stage.k_layout, "k");
            const AttentionTensorLogicalDims vLogical = logicalAttentionDims(v, compiled_stage.v_layout, "v");
            if (kLogical.batch != batch || vLogical.batch != batch) {
                throw std::runtime_error("Dense K/V batch must match the mixed-attention row-partition batch.");
            }
            if (kLogical.sequence_length != vLogical.sequence_length || kLogical.heads != vLogical.heads) {
                throw std::runtime_error("Dense K/V sequence lengths and head counts must match.");
            }
            kvExtent = kLogical.sequence_length;
            kvHeads = kLogical.heads;
            kDim = kLogical.head_dim;
            valueDim = vLogical.head_dim;
        }

        if (queryExtent == 0 || kvExtent == 0 || queryHeads == 0 || kvHeads == 0 || qkDim == 0 || valueDim == 0) {
            throw std::runtime_error("Ragged or mixed attention q/k/v dimensions must be non-zero.");
        }
        if (queryHeads % kvHeads != 0) {
            throw std::runtime_error("Attention query heads must be an integer multiple of key/value heads for MHA/MQA/GQA.");
        }
        if (qkDim != kDim) {
            throw std::runtime_error("Attention q/k head dimensions must match.");
        }
        if (compiled_stage.use_bias) {
            const auto& biasDims = stage_input_dims.at(3);
            if (!isAllowedAttentionBiasDims(biasDims, batch, queryHeads, queryExtent, kvExtent)) {
                throw std::runtime_error("Attention additive bias has an incompatible mixed-attention shape.");
            }
        }
        if (compiled_stage.use_paged_kv_cache) {
            throw std::runtime_error("Ragged or mixed attention cannot use paged KV cache.");
        }
        return queryRagged ? std::vector<uint64_t>{queryExtent, queryHeads, valueDim}
                           : thorAttentionDims(compiled_stage.o_layout, batch, queryHeads, queryExtent, valueDim);
    }

    const AttentionTensorLogicalDims q_dims = logicalAttentionDims(stage_input_dims.at(0), compiled_stage.q_layout, "q");
    const AttentionTensorLogicalDims k_dims = logicalAttentionDims(stage_input_dims.at(1), compiled_stage.k_layout, "k");
    const AttentionTensorLogicalDims v_dims = logicalAttentionDims(stage_input_dims.at(2), compiled_stage.v_layout, "v");

    const uint64_t batch = q_dims.batch;
    const uint64_t query_heads = q_dims.heads;
    const uint64_t query_len = q_dims.sequence_length;
    const uint64_t qk_dim = q_dims.head_dim;
    const uint64_t kv_batch_or_blocks = k_dims.batch;
    const uint64_t kv_heads = k_dims.heads;
    const uint64_t kv_len_or_block = k_dims.sequence_length;
    const uint64_t k_dim = k_dims.head_dim;
    const uint64_t v_batch_or_blocks = v_dims.batch;
    const uint64_t v_heads = v_dims.heads;
    const uint64_t v_len_or_block = v_dims.sequence_length;
    const uint64_t v_dim = v_dims.head_dim;

    if (!compiled_stage.use_paged_kv_cache && (batch != kv_batch_or_blocks || batch != v_batch_or_blocks)) {
        throw std::runtime_error("Attention q/k/v batch dimensions must match.");
    }
    if (kv_heads != v_heads) {
        throw std::runtime_error("Attention k/v head counts must match.");
    }
    if (query_heads % kv_heads != 0) {
        throw std::runtime_error("Attention query heads must be an integer multiple of key/value heads for MHA/MQA/GQA.");
    }
    if (!compiled_stage.use_paged_kv_cache && kv_len_or_block != v_len_or_block) {
        throw std::runtime_error("Attention k/v sequence lengths must match.");
    }
    if (qk_dim != k_dim) {
        throw std::runtime_error("Attention q/k head dimensions must match.");
    }
    if (kv_len_or_block == 0 || v_len_or_block == 0 || query_len == 0 || qk_dim == 0 || v_dim == 0) {
        throw std::runtime_error("Attention q/k/v dimensions must be non-zero.");
    }
    if (compiled_stage.use_paged_kv_cache && compiled_stage.paged_kv_max_sequence_length <= 0) {
        throw std::runtime_error("Attention paged KV max sequence length must be positive.");
    }
    const uint64_t kv_len =
        compiled_stage.use_paged_kv_cache ? static_cast<uint64_t>(compiled_stage.paged_kv_max_sequence_length) : kv_len_or_block;
    size_t next_optional_idx = 3;
    if (compiled_stage.use_bias) {
        if (stage_input_dims.size() <= next_optional_idx) {
            throw std::runtime_error("Attention stage with additive bias expected a bias input shape.");
        }
        if (!isAllowedAttentionBiasDims(stage_input_dims.at(next_optional_idx), batch, query_heads, query_len, kv_len)) {
            throw std::runtime_error("Attention additive bias must have shape " +
                                     attentionBiasShapeDescription(batch, query_heads, query_len, kv_len) + ".");
        }
        ++next_optional_idx;
    }
    if (compiled_stage.use_padding_mask) {
        if (stage_input_dims.size() <= next_optional_idx + 1) {
            throw std::runtime_error("Attention stage with padding mask expected q_seq_len and kv_seq_len input shapes.");
        }
        const std::vector<uint64_t> expected_seq_dims{batch};
        if (stage_input_dims.at(next_optional_idx) != expected_seq_dims ||
            stage_input_dims.at(next_optional_idx + 1) != expected_seq_dims) {
            throw std::runtime_error("Attention padding-mask sequence lengths must have shape [B].");
        }
        next_optional_idx += 2;
    }
    if (compiled_stage.use_ragged_offsets) {
        if (stage_input_dims.size() <= next_optional_idx + 1) {
            throw std::runtime_error("Attention stage with ragged offsets expected q_ragged_offsets and kv_ragged_offsets input shapes.");
        }
        const std::vector<uint64_t> expected_offset_dims{batch + 1};
        if (stage_input_dims.at(next_optional_idx) != expected_offset_dims) {
            throw std::runtime_error("Attention ragged q_offsets shape must be [B + 1].");
        }
        if (stage_input_dims.at(next_optional_idx + 1) != expected_offset_dims) {
            throw std::runtime_error("Attention ragged kv_offsets shape must be [B + 1].");
        }
        next_optional_idx += 2;
    }
    if (compiled_stage.use_paged_kv_cache) {
        if (!compiled_stage.use_padding_mask) {
            throw std::runtime_error("Attention paged KV cache requires q_seq_len and kv_seq_len inputs.");
        }
        if (stage_input_dims.size() <= next_optional_idx + 1) {
            throw std::runtime_error("Attention stage with paged KV cache expected page_table_k and page_table_v input shapes.");
        }
        const std::vector<uint64_t> expected_page_table_k_dims{batch, 1, ceilDivPositive(kv_len, kv_len_or_block), 1};
        const std::vector<uint64_t> expected_page_table_v_dims{batch, 1, ceilDivPositive(kv_len, v_len_or_block), 1};
        if (stage_input_dims.at(next_optional_idx) != expected_page_table_k_dims) {
            throw std::runtime_error("Attention paged KV page_table_k shape must be [B,1,ceil(Skv/block_k),1].");
        }
        if (stage_input_dims.at(next_optional_idx + 1) != expected_page_table_v_dims) {
            throw std::runtime_error("Attention paged KV page_table_v shape must be [B,1,ceil(Skv/block_v),1].");
        }
        next_optional_idx += 2;
    }

    return thorAttentionDims(compiled_stage.o_layout, batch, query_heads, query_len, v_dim);
}


static CompiledAttention makeForwardAttentionView(const CompiledAttentionBackward& backward,
                                                  DataType output_dtype,
                                                  std::string debug_suffix = "") {
    CompiledAttention forward;
    forward.q_layout = backward.q_layout;
    forward.k_layout = backward.k_layout;
    forward.v_layout = backward.v_layout;
    forward.o_layout = backward.o_layout;
    forward.mask_kind = backward.mask_kind;
    forward.diagonal_left_bound = backward.diagonal_left_bound;
    forward.diagonal_right_bound = backward.diagonal_right_bound;
    forward.attention_scale = backward.attention_scale;
    forward.use_alibi_mask = backward.use_alibi_mask;
    forward.use_bias = backward.use_bias;
    forward.use_padding_mask = backward.use_padding_mask;
    forward.use_ragged_offsets = backward.use_ragged_offsets;
    forward.ragged_query_max_sequence_length = backward.ragged_query_max_sequence_length;
    forward.ragged_kv_max_sequence_length = backward.ragged_kv_max_sequence_length;
    forward.use_paged_kv_cache = backward.use_paged_kv_cache;
    forward.paged_kv_max_sequence_length = backward.paged_kv_max_sequence_length;
    forward.dropout_probability = backward.dropout_probability;
    forward.compute_dtype = backward.compute_dtype;
    forward.output_dtype = output_dtype;
    forward.debug_name = debug_suffix.empty() ? backward.debug_name : backward.debug_name + debug_suffix;
    return forward;
}

static std::vector<uint64_t> resolveAttentionBackwardOutputDimsFromInputs(const CompiledAttentionBackward& compiled_stage,
                                                                          const std::vector<std::vector<uint64_t>>& stage_input_dims,
                                                                          ExprOp output_op) {
    if (stage_input_dims.size() < 4) {
        throw std::runtime_error("Attention-backward stage expected q/k/v/dO input shapes.");
    }

    std::vector<std::vector<uint64_t>> forward_input_dims{stage_input_dims.at(0), stage_input_dims.at(1), stage_input_dims.at(2)};
    if (compiled_stage.use_bias && stage_input_dims.size() >= 5) {
        forward_input_dims.push_back(stage_input_dims.at(4));
    }
    size_t next_optional_idx = 4 + (compiled_stage.use_bias ? 1 : 0);
    if (compiled_stage.use_padding_mask) {
        if (stage_input_dims.size() <= next_optional_idx + 1) {
            throw std::runtime_error("Attention-backward stage with padding mask expected q_seq_len and kv_seq_len input shapes.");
        }
        forward_input_dims.push_back(stage_input_dims.at(next_optional_idx));
        forward_input_dims.push_back(stage_input_dims.at(next_optional_idx + 1));
        next_optional_idx += 2;
    }
    if (compiled_stage.use_ragged_offsets) {
        if (stage_input_dims.size() <= next_optional_idx + 1) {
            throw std::runtime_error(
                "Attention-backward stage with ragged offsets expected q_ragged_offsets and kv_ragged_offsets input shapes.");
        }
        forward_input_dims.push_back(stage_input_dims.at(next_optional_idx));
        forward_input_dims.push_back(stage_input_dims.at(next_optional_idx + 1));
        next_optional_idx += 2;
    }
    const std::vector<uint64_t> forward_out_dims =
        resolveAttentionOutputDimsFromInputs(makeForwardAttentionView(compiled_stage, compiled_stage.dQ_dtype), forward_input_dims);

    const auto& dO_dims = stage_input_dims.at(3);
    if (dO_dims != forward_out_dims) {
        throw std::runtime_error("Attention-backward dO shape must match the corresponding forward attention output shape.");
    }

    switch (output_op) {
        case ExprOp::ATTENTION_BACKWARD_Q:
            return stage_input_dims.at(0);
        case ExprOp::ATTENTION_BACKWARD_K:
            return stage_input_dims.at(1);
        case ExprOp::ATTENTION_BACKWARD_V:
            return stage_input_dims.at(2);
        case ExprOp::ATTENTION_BACKWARD_BIAS: {
            if (!compiled_stage.use_bias) {
                throw std::runtime_error("Attention-backward dBias output requested for an unbiased attention stage.");
            }
            const AttentionTensorLogicalDims qLogical = logicalAttentionDims(stage_input_dims.at(0), compiled_stage.q_layout, "q");
            const AttentionTensorLogicalDims kLogical = logicalAttentionDims(stage_input_dims.at(1), compiled_stage.k_layout, "k");
            return {qLogical.batch, qLogical.heads, qLogical.sequence_length, kLogical.sequence_length};
        }
        default:
            throw std::runtime_error("Attention-backward output shape requested for non-attention-backward op.");
    }
}

static std::vector<uint64_t> resolveConvolutionOutputDimsFromInputs(const CompiledConvolution& compiled_stage,
                                                                    const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    if (stage_input_dims.size() < 2) {
        throw std::runtime_error("Convolution stage expected at least two input shapes.");
    }

    ExprNode node{};
    node.op = compiled_stage.is_3d ? ExprOp::CONV3D : ExprOp::CONV2D;
    node.conv_groups = compiled_stage.groups;
    if (compiled_stage.is_3d) {
        node.conv_spatial_3d = compiled_stage.spatial_3d;
    } else {
        node.conv_spatial_2d = compiled_stage.spatial_2d;
    }
    return inferExpressionConvolutionOutputDims(node, stage_input_dims[0], stage_input_dims[1]);
}

static std::vector<uint64_t> resolveConvolutionBackwardOutputDimsFromInputs(const CompiledConvolutionBackward& compiled_stage,
                                                                            const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    if (stage_input_dims.size() < 2) {
        throw std::runtime_error("Convolution backward stage expected at least two input shapes.");
    }

    ExprNode node{};
    node.op = compiled_stage.op;
    node.conv_groups = compiled_stage.groups;
    if (compiled_stage.op == ExprOp::CONV2D_BACKWARD_DATA || compiled_stage.op == ExprOp::CONV2D_BACKWARD_FILTER) {
        node.conv_spatial_2d = compiled_stage.spatial_2d;
    } else {
        node.conv_spatial_3d = compiled_stage.spatial_3d;
    }
    node.fill_dims = compiled_stage.explicit_output_dims;
    if (compiled_stage.op == ExprOp::CONV2D_BACKWARD_DATA || compiled_stage.op == ExprOp::CONV3D_BACKWARD_DATA) {
        return inferExpressionConvolutionBackwardDataOutputDims(node, stage_input_dims[0], stage_input_dims[1]);
    }
    if (compiled_stage.op == ExprOp::CONV2D_BACKWARD_FILTER || compiled_stage.op == ExprOp::CONV3D_BACKWARD_FILTER) {
        return inferExpressionConvolutionBackwardFilterOutputDims(node, stage_input_dims[0], stage_input_dims[1]);
    }
    throw std::runtime_error("resolveConvolutionBackwardOutputDimsFromInputs received unsupported op.");
}

static void collectReachableLocalNodes(const PhysicalExpression& expr, uint32_t node_idx, std::unordered_set<uint32_t>& nodes);

static void mergeParameterFanOverride(FusedEquation::ParameterFanOverrideMap& result, const ParameterFanOverride& hint) {
    auto [it, inserted] = result.emplace(hint.input_name, hint);
    if (!inserted) {
        it->second.input_name = hint.input_name;
        it->second.fan_in = std::max(it->second.fan_in, hint.fan_in);
        it->second.fan_out = std::max(it->second.fan_out, hint.fan_out);
    }
}

static uint64_t computeDimsNumel(const std::vector<uint64_t>& dims) {
    uint64_t numel = 1;
    for (uint64_t dim : dims) {
        numel *= dim;
    }
    return numel;
}

static uint64_t computeNumelPerExample(const std::vector<uint64_t>& dims) {
    uint64_t numel = 1;
    for (size_t i = 1; i < dims.size(); ++i) {
        numel *= dims[i];
    }
    return numel;
}

static void addFusedKernelParameterFanOverrides(const CompiledExecutionStage& stage,
                                                const std::vector<std::vector<uint64_t>>& stage_input_dims,
                                                const std::vector<std::vector<uint64_t>>& stage_output_dims,
                                                const std::unordered_map<uint32_t, std::string>& root_input_name_by_slot,
                                                const std::unordered_set<std::string>& parameter_names,
                                                FusedEquation::ParameterFanOverrideMap& result) {
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel) {
        return;
    }
    if (stage_input_dims.size() != stage.input_value_ids.size()) {
        throw std::runtime_error("Fused-kernel parameter fan override inference stage input count mismatch.");
    }
    if (stage_output_dims.size() != stage.outputs.size()) {
        throw std::runtime_error("Fused-kernel parameter fan override inference stage output count mismatch.");
    }

    std::unordered_map<std::string, uint64_t> param_numel_by_name;
    for (uint32_t node_idx = 0; node_idx < stage.expr.nodes.size(); ++node_idx) {
        const ExprNode& node = stage.expr.nodes[node_idx];
        if (node.op != ExprOp::INPUT) {
            continue;
        }
        if (node.input_slot >= stage.input_value_ids.size()) {
            throw std::runtime_error("Fused-kernel parameter fan override inference input slot out of range.");
        }

        auto name_it = root_input_name_by_slot.find(stage.input_value_ids[node.input_slot]);
        if (name_it == root_input_name_by_slot.end()) {
            continue;
        }
        if (!parameter_names.contains(name_it->second)) {
            continue;
        }

        param_numel_by_name.emplace(name_it->second, computeDimsNumel(stage_input_dims[node.input_slot]));
    }

    std::unordered_map<std::string, uint64_t> max_output_numel_per_example_by_name;
    for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
        const uint64_t output_numel_per_example = computeNumelPerExample(stage_output_dims[output_idx]);

        std::unordered_set<uint32_t> reachable_nodes;
        collectReachableLocalNodes(stage.expr, stage.outputs[output_idx].local_node_idx, reachable_nodes);

        for (uint32_t node_idx : reachable_nodes) {
            if (node_idx >= stage.expr.nodes.size()) {
                throw std::runtime_error("Fused-kernel parameter fan override inference reachable node out of range.");
            }

            const ExprNode& node = stage.expr.nodes[node_idx];
            if (node.op != ExprOp::INPUT) {
                continue;
            }
            if (node.input_slot >= stage.input_value_ids.size()) {
                throw std::runtime_error("Fused-kernel parameter fan override inference reachable input slot out of range.");
            }

            auto name_it = root_input_name_by_slot.find(stage.input_value_ids[node.input_slot]);
            if (name_it == root_input_name_by_slot.end()) {
                continue;
            }
            if (!parameter_names.contains(name_it->second)) {
                continue;
            }

            uint64_t& tracked = max_output_numel_per_example_by_name[name_it->second];
            tracked = std::max(tracked, output_numel_per_example);
        }
    }

    for (const auto& [input_name, output_numel_per_example] : max_output_numel_per_example_by_name) {
        auto param_numel_it = param_numel_by_name.find(input_name);
        if (param_numel_it == param_numel_by_name.end()) {
            continue;
        }

        const uint64_t param_numel = param_numel_it->second;
        const uint64_t fan_out = (param_numel == 0) ? 1 : std::max<uint64_t>(1, output_numel_per_example / param_numel);

        mergeParameterFanOverride(result,
                                  ParameterFanOverride{
                                      .input_name = input_name,
                                      .fan_in = 1,
                                      .fan_out = fan_out,
                                  });
    }
}

static void addMatmulParameterFanOverrides(const CompiledExecutionStage& stage,
                                           const std::vector<std::vector<uint64_t>>& stage_input_dims,
                                           const std::unordered_map<uint32_t, std::string>& root_input_name_by_slot,
                                           const std::unordered_set<std::string>& parameter_names,
                                           FusedEquation::ParameterFanOverrideMap& result) {
    if (stage.kind != CompiledExecutionStage::Kind::Matmul || !stage.matmul) {
        return;
    }
    if (stage_input_dims.size() < 2 || stage.input_value_ids.size() < 2) {
        throw std::runtime_error("Matmul/gemm stage expected at least two inputs for parameter fan override inference.");
    }

    const CompiledMatmul& compiled = *stage.matmul;
    const std::vector<uint64_t>& lhs_dims = stage_input_dims[0];
    const std::vector<uint64_t>& rhs_dims = stage_input_dims[1];

    uint64_t lhs_rows = 0;
    uint64_t lhs_cols = 0;
    uint64_t rhs_rows = 0;
    uint64_t rhs_cols = 0;
    if (compiled.op == ExprOp::MATMUL && compiled.column_groups != 1) {
        // A MATMUL by column group: a group's matrix has the group's fans. Its gradients' forms hold no parameter.
        if (compiled.packed_row_binding != MatmulPackedRowBinding::RowsA || compiled.transpose_lhs || compiled.transpose_rhs) {
            return;
        }
        (void)columnGroupMatmulOutputDims(compiled.column_groups, false, lhs_dims, rhs_dims, false, false);
        lhs_rows = lhs_dims[0];
        lhs_cols = lhs_dims[1] / compiled.column_groups;
        rhs_rows = lhs_cols;
        rhs_cols = rhs_dims[1];
    } else if (compiled.op == ExprOp::MATMUL) {
        const BatchedMatmulShapePlan shape =
            planBatchedMatmulShape(lhs_dims, rhs_dims, compiled.transpose_lhs, compiled.transpose_rhs);
        lhs_rows = shape.m;
        lhs_cols = shape.k;
        rhs_rows = shape.k;
        rhs_cols = shape.n;
    } else {
        if (lhs_dims.size() != 2 || rhs_dims.size() != 2) {
            throw std::runtime_error("GEMM parameter fan override inference currently only supports rank-2 inputs.");
        }
        lhs_rows = compiled.transpose_lhs ? lhs_dims[1] : lhs_dims[0];
        lhs_cols = compiled.transpose_lhs ? lhs_dims[0] : lhs_dims[1];
        rhs_rows = compiled.transpose_rhs ? rhs_dims[1] : rhs_dims[0];
        rhs_cols = compiled.transpose_rhs ? rhs_dims[0] : rhs_dims[1];
        if (lhs_cols != rhs_rows) {
            throw std::runtime_error("GEMM parameter fan override inference found incompatible matrix dimensions.");
        }
    }

    auto maybe_add = [&](size_t operand_idx, uint64_t fan_in, uint64_t fan_out) {
        if (operand_idx >= stage.input_value_ids.size()) {
            return;
        }

        auto name_it = root_input_name_by_slot.find(stage.input_value_ids[operand_idx]);
        if (name_it == root_input_name_by_slot.end()) {
            return;
        }
        if (!parameter_names.contains(name_it->second)) {
            return;
        }

        mergeParameterFanOverride(result,
                                  ParameterFanOverride{
                                      .input_name = name_it->second,
                                      .fan_in = std::max<uint64_t>(1, fan_in),
                                      .fan_out = std::max<uint64_t>(1, fan_out),
                                  });
    };

    // For effective op(A)[m, k] @ op(B)[k, n], dense-initializer semantics are:
    //  - lhs parameter: fan_in = k, fan_out = m
    //  - rhs parameter: fan_in = k, fan_out = n
    maybe_add(0, lhs_cols, lhs_rows);
    maybe_add(1, rhs_rows, rhs_cols);
}

static void addConvolutionParameterFanOverrides(const CompiledExecutionStage& stage,
                                                const std::vector<std::vector<uint64_t>>& stage_input_dims,
                                                const std::unordered_map<uint32_t, std::string>& root_input_name_by_slot,
                                                const std::unordered_set<std::string>& parameter_names,
                                                FusedEquation::ParameterFanOverrideMap& result) {
    if (stage.kind != CompiledExecutionStage::Kind::Convolution || !stage.convolution) {
        return;
    }
    if (stage_input_dims.size() < 2 || stage.input_value_ids.size() < 2) {
        throw std::runtime_error("Convolution stage expected at least two inputs for parameter fan override inference.");
    }

    const std::vector<uint64_t>& input_dims = stage_input_dims[0];
    const std::vector<uint64_t>& filter_dims = stage_input_dims[1];
    if (input_dims.size() != filter_dims.size() || (input_dims.size() != 4 && input_dims.size() != 5)) {
        throw std::runtime_error(
            "Convolution parameter fan override inference currently only supports rank-4 NCHW/KCRS and rank-5 NCDHW/KCDHW "
            "input/filter tensors.");
    }

    const uint64_t input_channels = input_dims[1];
    const uint64_t filter_out_channels = filter_dims[0];
    const uint64_t filter_in_channels = filter_dims[1];

    uint64_t receptive_field = 1;
    for (size_t dim = 2; dim < filter_dims.size(); ++dim) {
        receptive_field *= filter_dims[dim];
    }

    const uint64_t groups = stage.convolution->groups;
    if (groups == 0 || input_channels != filter_in_channels * groups || filter_out_channels % groups != 0) {
        throw std::runtime_error("Convolution parameter fan override inference found invalid grouped channel geometry.");
    }

    auto maybe_add = [&](size_t operand_idx, uint64_t fan_in, uint64_t fan_out) {
        if (operand_idx >= stage.input_value_ids.size()) {
            return;
        }

        auto name_it = root_input_name_by_slot.find(stage.input_value_ids[operand_idx]);
        if (name_it == root_input_name_by_slot.end()) {
            return;
        }
        if (!parameter_names.contains(name_it->second)) {
            return;
        }

        mergeParameterFanOverride(result,
                                  ParameterFanOverride{
                                      .input_name = name_it->second,
                                      .fan_in = std::max<uint64_t>(1, fan_in),
                                      .fan_out = std::max<uint64_t>(1, fan_out),
                                  });
    };

    receptive_field = std::max<uint64_t>(1, receptive_field);

    // For filter[K, C, spatial...], convolution initializer semantics match standard conv kernels:
    //  - filter parameter: fan_in = C * product(spatial dims)
    //  - filter parameter: fan_out = K * product(spatial dims)
    // If someone intentionally makes the activation tensor itself a parameterized stage input,
    // give it the symmetric swapped interpretation.
    maybe_add(0, (filter_out_channels / groups) * receptive_field, filter_in_channels * receptive_field);
    maybe_add(1, filter_in_channels * receptive_field, (filter_out_channels / groups) * receptive_field);
}

// What a ragged fold's planes come from: the packed GEMM X [A, k] x W [k, n], by the GEMM's output value.
struct FoldPlanesGemm {
    uint32_t filter_value_id = UINT32_MAX;  // W, the GEMM's rhs
    uint64_t input_channels = 0;            // k
    uint64_t tap_columns = 0;               // n = R * C_out
};

// A direct Conv1D stage's filter and bias, with a convolution's fans (as addConvolutionParameterFanOverrides gives a
// cuDNN convolution's): filter [C_out, C_in / groups, R] has fan_in (C_in / groups) * R and fan_out (C_out / groups) *
// R. A fold has no filter: its convolution's filter is the rhs [C_in, R * C_out] of the GEMM that made its planes, to
// which that GEMM alone would give a dense layer's fans (C_in, R * C_out); a convolution's are C_in * R and C_out * R.
// The bias gets what a bias added by a fused kernel gets: fan_in 1 and the output elements per example over its own.
static void addDirectConv1dParameterFanOverrides(const CompiledExecutionStage& stage,
                                                 const std::vector<std::vector<uint64_t>>& stage_input_dims,
                                                 const std::unordered_map<uint32_t, std::string>& root_input_name_by_slot,
                                                 const std::unordered_set<std::string>& parameter_names,
                                                 const std::unordered_map<uint32_t, FoldPlanesGemm>& gemm_by_output_value,
                                                 FusedEquation::ParameterFanOverrideMap& result) {
    if (stage.kind != CompiledExecutionStage::Kind::DirectConv1d || !stage.direct_conv1d) {
        return;
    }
    const CompiledDirectConv1d& conv = *stage.direct_conv1d;
    const size_t filter_inputs = conv.fold ? 0u : 1u;
    const size_t expected_inputs = 1u + filter_inputs + (conv.hasBiasTensor() ? 1u : 0u) + (conv.ragged() ? 1u : 0u);
    if (stage_input_dims.size() != expected_inputs || stage.input_value_ids.size() != expected_inputs) {
        throw std::runtime_error("Direct Conv1D parameter fan override inference stage input count mismatch.");
    }
    auto maybe_add = [&](uint32_t value_id, uint64_t fan_in, uint64_t fan_out) {
        auto name_it = root_input_name_by_slot.find(value_id);
        if (name_it == root_input_name_by_slot.end() || !parameter_names.contains(name_it->second)) {
            return;
        }
        mergeParameterFanOverride(result,
                                  ParameterFanOverride{
                                      .input_name = name_it->second,
                                      .fan_in = std::max<uint64_t>(1, fan_in),
                                      .fan_out = std::max<uint64_t>(1, fan_out),
                                  });
    };

    const uint64_t taps = std::max<uint64_t>(1, conv.kernel_width);
    std::vector<uint64_t> filter_dims;
    if (conv.fold) {
        const auto gemm_it = gemm_by_output_value.find(stage.input_value_ids[0]);
        // With groups the GEMM is by column group: its filter [C_in, R * C_out / groups] has a group's fans.
        const uint64_t groups = std::max<uint64_t>(1, conv.groups);
        if (gemm_it != gemm_by_output_value.end() && gemm_it->second.tap_columns * groups == taps * conv.output_channels) {
            maybe_add(gemm_it->second.filter_value_id, gemm_it->second.input_channels / groups * taps, conv.output_channels / groups * taps);
        }
    } else {
        filter_dims = stage_input_dims[1];
        if (filter_dims.size() != 3 || conv.groups == 0) {
            throw std::runtime_error("Direct Conv1D parameter fan override inference expects a rank-3 filter.");
        }
        maybe_add(stage.input_value_ids[1], filter_dims[1] * filter_dims[2], (filter_dims[0] / conv.groups) * filter_dims[2]);
    }
    if (conv.hasBiasTensor()) {
        const size_t bias_input = 1u + filter_inputs;
        const uint64_t bias_numel = computeDimsNumel(stage_input_dims[bias_input]);
        const uint64_t output_numel_per_example = computeNumelPerExample(conv.outputDims(stage_input_dims[0], filter_dims));
        maybe_add(stage.input_value_ids[bias_input], 1, bias_numel == 0 ? 1 : output_numel_per_example / bias_numel);
    }
}

// The padded ragged convolution's filter [C_out, C_in / groups, R] (stage input 1), with a convolution's fans.
static void addRaggedConv1dCausalParameterFanOverrides(const CompiledExecutionStage& stage,
                                                       const std::vector<std::vector<uint64_t>>& stage_input_dims,
                                                       const std::unordered_map<uint32_t, std::string>& root_input_name_by_slot,
                                                       const std::unordered_set<std::string>& parameter_names,
                                                       FusedEquation::ParameterFanOverrideMap& result) {
    if (stage.kind != CompiledExecutionStage::Kind::RaggedConv1dCausal || !stage.ragged_conv1d_causal) {
        return;
    }
    if (stage_input_dims.size() < 2 || stage.input_value_ids.size() < 2) {
        throw std::runtime_error("Ragged Conv1D parameter fan override inference expects values and a filter.");
    }
    const std::vector<uint64_t>& filter_dims = stage_input_dims[1];
    const uint64_t groups = stage.ragged_conv1d_causal->groups;
    auto name_it = root_input_name_by_slot.find(stage.input_value_ids[1]);
    if (filter_dims.size() != 3 || groups == 0 || name_it == root_input_name_by_slot.end() ||
        !parameter_names.contains(name_it->second)) {
        return;
    }
    mergeParameterFanOverride(result,
                              ParameterFanOverride{
                                  .input_name = name_it->second,
                                  .fan_in = std::max<uint64_t>(1, filter_dims[1] * filter_dims[2]),
                                  .fan_out = std::max<uint64_t>(1, (filter_dims[0] / groups) * filter_dims[2]),
                              });
}

static RuntimeDTypeKey makeRuntimeDTypeKey(const std::vector<NamedInput>& root_inputs,
                                           const std::unordered_map<uint32_t, RuntimeInputValue>& root_values) {
    RuntimeDTypeKey key;
    key.root_input_dtypes.resize(root_inputs.size());

    for (const NamedInput& input : root_inputs) {
        auto it = root_values.find(input.slot);
        if (it == root_values.end()) {
            throw std::runtime_error("Missing bound runtime input for root input slot " + std::to_string(input.slot) + ".");
        }
        key.root_input_dtypes[input.slot] = runtimeInputDType(it->second);
    }

    return key;
}

static RuntimeShapeKey makeRuntimeShapeKey(const std::vector<NamedInput>& root_inputs,
                                           const std::unordered_map<uint32_t, RuntimeInputValue>& root_values) {
    RuntimeShapeKey key;
    key.dtype_key = makeRuntimeDTypeKey(root_inputs, root_values);
    key.root_input_dims.resize(root_inputs.size());
    key.root_input_strides.resize(root_inputs.size());

    for (const NamedInput& input : root_inputs) {
        auto it = root_values.find(input.slot);
        if (it == root_values.end()) {
            throw std::runtime_error("Missing bound runtime input for root input slot " + std::to_string(input.slot) + ".");
        }
        key.root_input_dims[input.slot] = runtimeInputDims(it->second);
        key.root_input_strides[input.slot] = runtimeInputStridesForShapeKey(it->second);
    }

    return key;
}

static bool accumulatesIntoGradOutputs(const std::optional<BackwardEquationConfig>& backward_config) {
    return backward_config.has_value() && backward_config->accumulate_grad_outputs;
}

static std::unordered_set<std::string> backwardGradOutputNames(const std::optional<BackwardEquationConfig>& backward_config) {
    std::unordered_set<std::string> names;
    if (!backward_config.has_value()) {
        return names;
    }

    names.reserve(backward_config->wrt_names.size());
    for (const std::string& wrt_name : backward_config->wrt_names) {
        names.insert(wrt_name + "_grad");
    }
    return names;
}

static std::unordered_set<std::string> backwardAccumulationOutputNames(const std::optional<BackwardEquationConfig>& backward_config) {
    if (!accumulatesIntoGradOutputs(backward_config)) {
        return {};
    }
    return backwardGradOutputNames(backward_config);
}

static size_t externalRootInputCount(const std::vector<NamedInput>& root_inputs,
                                     const std::optional<BackwardEquationConfig>& backward_config) {
    const size_t accumulation_count = backwardAccumulationOutputNames(backward_config).size();
    if (accumulation_count > root_inputs.size()) {
        throw std::runtime_error("Invalid backward accumulation input accounting.");
    }
    return root_inputs.size() - accumulation_count;
}

static std::vector<const NamedInput*> externalRootTensorInputs(const std::vector<NamedInput>& root_inputs,
                                                               const std::optional<BackwardEquationConfig>& backward_config) {
    std::vector<const NamedInput*> tensor_inputs;
    tensor_inputs.reserve(root_inputs.size());

    const auto accumulation_output_names = backwardAccumulationOutputNames(backward_config);
    for (const NamedInput& input : root_inputs) {
        if (accumulation_output_names.contains(input.name)) {
            continue;
        }
        if (input.kind == NamedInput::Kind::Tensor) {
            tensor_inputs.push_back(&input);
        }
    }

    return tensor_inputs;
}

static size_t externalRootTensorInputCount(const std::vector<NamedInput>& root_inputs,
                                           const std::optional<BackwardEquationConfig>& backward_config) {
    return externalRootTensorInputs(root_inputs, backward_config).size();
}

static std::vector<std::string> inferBackwardWrtNamesFromOutputs(const PhysicalOutputs& backward_outputs) {
    std::vector<std::string> wrt_names;
    wrt_names.reserve(backward_outputs.outputs.size());
    for (const NamedOutput& output : backward_outputs.outputs) {
        constexpr const char* suffix = "_grad";
        constexpr size_t suffix_len = 5;
        if (output.name.size() >= suffix_len && output.name.compare(output.name.size() - suffix_len, suffix_len, suffix) == 0) {
            wrt_names.push_back(output.name.substr(0, output.name.size() - suffix_len));
        } else {
            wrt_names.push_back(output.name);
        }
    }
    return wrt_names;
}

static std::vector<uint64_t> inferRmsNormBackwardOutputDims(const CompiledRmsNormBackward& compiled,
                                                            const std::vector<std::vector<uint64_t>>& input_dims,
                                                            ExprOp output_op) {
    const bool packed = compiled.packed_row_capacity != 0;
    const size_t expected_input_count = packed ? 4u : 3u;
    if (input_dims.size() != expected_input_count) {
        throw std::runtime_error(
            "RMSNorm backward stage input count does not match its compiled row-partition binding.");
    }
    const std::vector<uint64_t> y_dims = inferRmsNormOutputDims(compiled.normalized_feature_count, input_dims[0], input_dims[1]);
    if (input_dims[2] != y_dims) {
        throw std::runtime_error("RMSNorm backward dY shape must match the forward output shape.");
    }
    if (packed && compiled.ragged_batch_size == 0) {
        throw std::runtime_error("Packed RMSNorm backward is missing its logical ragged batch size.");
    }
    if (output_op == ExprOp::RMSNORM_BACKWARD_X) return input_dims[0];
    if (output_op == ExprOp::RMSNORM_BACKWARD_SCALE) return input_dims[1];
    throw std::runtime_error("RMSNorm backward stage output route has unsupported ExprOp.");
}

static std::string dimsToString(const std::vector<uint64_t>& dims);
static void verifyRequestedOutputLayout(const std::vector<uint64_t>& outputDimensions, const std::vector<uint64_t>& expectedDimensions);

static std::optional<DataType> preferredBackwardGradBufferDTypeInTree(const PhysicalOutputs& outputs,
                                                                      const std::string& wrt_name) {
    if (!outputs.expr) {
        throw std::runtime_error("Backward grad-buffer dtype lookup requires non-null forward expr.");
    }

    if (outputs.isConditional()) {
        std::optional<DataType> preferred;
        const PhysicalConditionalOutputs& conditional = *outputs.conditional;
        for (const PhysicalOutputs* child :
             {&conditional.predicate, &conditional.then_branch, &conditional.else_branch}) {
            const std::optional<DataType> child_preferred = preferredBackwardGradBufferDTypeInTree(*child, wrt_name);
            if (!child_preferred.has_value()) {
                continue;
            }
            if (preferred.has_value() && preferred.value() != child_preferred.value()) {
                throw std::runtime_error("Conditional branches disagree on the preferred backward dtype for input: " + wrt_name);
            }
            preferred = child_preferred;
        }
        return preferred;
    }

    uint32_t slot = UINT32_MAX;
    for (const NamedInput& input : outputs.expr->inputs) {
        if (input.name == wrt_name) {
            slot = input.slot;
            break;
        }
    }
    if (slot == UINT32_MAX) {
        return std::nullopt;
    }

    for (const ExprNode& node : outputs.expr->nodes) {
        if ((node.op == ExprOp::INPUT || node.op == ExprOp::RUNTIME_SCALAR || node.op == ExprOp::TENSOR_RUNTIME_SCALAR) &&
            node.input_slot == slot) {
            if (node.backward_output_dtype.has_value()) {
                return node.backward_output_dtype;
            }
            if (node.output_dtype.has_value()) {
                return node.output_dtype;
            }
            return std::nullopt;
        }
    }

    return std::nullopt;
}

static std::optional<DataType> preferredBackwardGradBufferDType(const BackwardEquationConfig& backward_config,
                                                                const std::string& wrt_name) {
    if (!backward_config.forward_outputs_template.expr) {
        throw std::runtime_error("Backward grad-buffer dtype lookup requires non-null forward expr.");
    }
    const bool is_known_root_input =
        std::any_of(backward_config.forward_outputs_template.expr->inputs.begin(),
                    backward_config.forward_outputs_template.expr->inputs.end(),
                    [&](const NamedInput& input) { return input.name == wrt_name; });
    if (!is_known_root_input) {
        throw std::runtime_error("Unknown backward grad-buffer input name: " + wrt_name);
    }
    return preferredBackwardGradBufferDTypeInTree(backward_config.forward_outputs_template, wrt_name);
}

static std::vector<uint64_t> stripSingletonDimensions(const std::vector<uint64_t>& dims) {
    std::vector<uint64_t> stripped;
    stripped.reserve(dims.size());

    for (uint64_t dim : dims) {
        if (dim != 1)
            stripped.push_back(dim);
    }

    return stripped;
}

static bool outputDimensionsMatchIgnoringSingletons(const std::vector<uint64_t>& actual, const std::vector<uint64_t>& expected) {
    return stripSingletonDimensions(actual) == stripSingletonDimensions(expected);
}

static void validateBackwardAccumulationOutputs(const std::optional<BackwardEquationConfig>& backward_config,
                                                const std::unordered_map<std::string, Tensor>& named_inputs,
                                                const std::unordered_map<std::string, Tensor>& named_outputs,
                                                const std::unordered_map<std::string, std::vector<uint64_t>>& expected_output_shapes) {
    if (!accumulatesIntoGradOutputs(backward_config)) {
        return;
    }

    std::unordered_set<std::string> expected_output_names;
    expected_output_names.reserve(backward_config->wrt_names.size());
    for (const std::string& wrt_name : backward_config->wrt_names) {
        expected_output_names.insert(wrt_name + "_grad");
    }

    if (named_outputs.size() != expected_output_names.size()) {
        throw std::runtime_error("Backward accumulation stamp requires exactly " + std::to_string(expected_output_names.size()) +
                                 " gradient output tensors, but received " + std::to_string(named_outputs.size()) + ".");
    }

    for (const auto& [name, _] : named_outputs) {
        if (!expected_output_names.contains(name)) {
            throw std::runtime_error("Unexpected output tensor supplied for backward accumulation stamp: " + name);
        }
    }

    for (const std::string& wrt_name : backward_config->wrt_names) {
        const std::string grad_output_name = wrt_name + "_grad";

        auto output_it = named_outputs.find(grad_output_name);
        if (output_it == named_outputs.end()) {
            throw std::runtime_error("Missing required gradient accumulator for backward stamp: " + grad_output_name);
        }

        auto input_it = named_inputs.find(wrt_name);
        if (input_it == named_inputs.end()) {
            throw std::runtime_error("Missing forward input required to validate backward accumulator: " + wrt_name);
        }

        const Tensor& accumulator = output_it->second;
        const Tensor& wrt_input = input_it->second;

        std::vector<uint64_t> expected_dims;

        auto expected_it = expected_output_shapes.find(grad_output_name);
        if (expected_it != expected_output_shapes.end() && !expected_it->second.empty()) {
            expected_dims = expected_it->second;
        } else {
            expected_dims = wrt_input.getDimensions();
        }

        if (!outputDimensionsMatchIgnoringSingletons(accumulator.getDimensions(), expected_dims)) {
            throw std::runtime_error("Gradient accumulator tensor dimensions are incompatible for output '" + grad_output_name +
                                     "'. Expected compatible with " + dimsToString(expected_dims) + ", got " +
                                     dimsToString(accumulator.getDimensions()) + ".");
        }

        const std::optional<DataType> preferred_dtype = preferredBackwardGradBufferDType(backward_config.value(), wrt_name);
        const DataType expected_dtype = preferred_dtype.has_value() ? preferred_dtype.value() : wrt_input.getDataType();
        if (accumulator.getDataType() != expected_dtype) {
            throw std::runtime_error("Gradient accumulator tensor dtype mismatch for output '" + grad_output_name + "'.");
        }

        if (accumulator.getPlacement().getMemDevice() != wrt_input.getPlacement().getMemDevice() ||
            accumulator.getPlacement().getDeviceNum() != wrt_input.getPlacement().getDeviceNum()) {
            throw std::runtime_error("Gradient accumulator tensor placement mismatch for output '" + grad_output_name + "'.");
        }
    }
}

static std::unordered_map<std::string, std::vector<uint64_t>> mergeRequestedOutputShapesWithProvidedOutputs(
    const std::unordered_map<std::string, Tensor>& provided_outputs,
    const std::unordered_map<std::string, std::vector<uint64_t>>& requested_output_shapes,
    const std::optional<BackwardEquationConfig>& backward_config = std::nullopt) {
    std::unordered_map<std::string, std::vector<uint64_t>> effective = requested_output_shapes;
    const std::unordered_set<std::string> backward_grad_output_names = backwardGradOutputNames(backward_config);

    for (const auto& [name, output] : provided_outputs) {
        auto requested_it = effective.find(name);
        if (requested_it != effective.end() && !requested_it->second.empty() && !backward_grad_output_names.contains(name)) {
            verifyRequestedOutputLayout(output.getDimensions(), requested_it->second);
        }
        effective[name] = output.getDimensions();
    }

    return effective;
}

static void verifyRequestedOutputLayout(const std::vector<uint64_t>& outputDimensions, const std::vector<uint64_t>& expectedDimensions) {
    if (!outputDimensionsMatchIgnoringSingletons(outputDimensions, expectedDimensions)) {
        throw std::runtime_error("Output tensor dimensions are incompatible with the fused equation result.");
    }
}

static uint64_t product(const std::vector<uint64_t>& dims) {
    uint64_t p = 1;
    for (uint64_t d : dims)
        p *= d;
    return p;
}

static uint64_t maxNumel(const std::vector<std::vector<uint64_t>>& dims_by_output) {
    uint64_t max_numel = 0;
    for (const std::vector<uint64_t>& dims : dims_by_output) {
        max_numel = std::max<uint64_t>(max_numel, product(dims));
    }
    return max_numel;
}

static PhysicalExecutionStage toPhysicalFusedStage(const CompiledExecutionStage& stage) {
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel) {
        throw std::runtime_error("toPhysicalFusedStage called on non-fused stage.");
    }

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::FusedKernel,
        .expr = stage.expr,
        .input_value_ids = stage.input_value_ids,
        .outputs = stage.outputs,
        .logical_node_multiplicities = stage.logical_node_multiplicities,
    };
}

static std::shared_ptr<CompiledEquation> selectFlatCompiledEquation(const CompiledExecutionStage& stage,
                                                                    const EquationSignature& sig,
                                                                    uint64_t max_numel) {
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel) {
        throw std::runtime_error("selectFlatCompiledEquation called on non-fused stage.");
    }
    if (max_numel <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        if (!stage.flat) {
            throw std::runtime_error("Missing default flat fused kernel.");
        }
        return stage.flat;
    }

    return EquationCompiler::compileFusedStage(toPhysicalFusedStage(stage), sig, /*use_uint32_index_math=*/false);
}

static std::vector<uint64_t> computePackedOutputStrides(const std::vector<uint64_t>& outputDimensions) {
    const uint32_t rank = static_cast<uint32_t>(outputDimensions.size());
    std::vector<uint64_t> strides(rank, 1);

    if (rank == 0)
        return strides;

    strides[rank - 1] = 1;
    for (int64_t i = static_cast<int64_t>(rank) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * outputDimensions[static_cast<size_t>(i) + 1];
    }

    return strides;
}

static void collectReferencedLocalInputSlots(const PhysicalExpression& expr, uint32_t node_idx, std::unordered_set<uint32_t>& slots) {
    if (node_idx >= expr.nodes.size()) {
        throw std::runtime_error("collectReferencedLocalInputSlots saw node index out of range.");
    }

    const ExprNode& node = expr.nodes[node_idx];

    if (node.op == ExprOp::INPUT || node.op == ExprOp::RUNTIME_SCALAR || node.op == ExprOp::TENSOR_RUNTIME_SCALAR) {
        slots.insert(node.input_slot);
        return;
    }

    if (Expression::isLeafOp(node.op)) {
        return;
    }

    if (node.op == ExprOp::RAGGED_VALUEWISE_EXTENT) {
        // rhs is row-partition launch metadata, not scalar value data. The offsets
        // tensor remains a stage input and is consumed by the ragged launch wrapper,
        // but it must not participate in the fused value/broadcast input set.
        collectReferencedLocalInputSlots(expr, node.lhs, slots);
        return;
    }

    collectReferencedLocalInputSlots(expr, node.lhs, slots);
    if (node.op == ExprOp::ROPE && node.rope_effective_sequence_length_node != UINT32_MAX) {
        collectReferencedLocalInputSlots(expr, node.rope_effective_sequence_length_node, slots);
    }
    if (node.op == ExprOp::ROPE && node.rope_position_ids_node != UINT32_MAX) {
        collectReferencedLocalInputSlots(expr, node.rope_position_ids_node, slots);
    }

    if (Expression::isBinaryOp(node.op) || Expression::isTernaryOp(node.op)) {
        collectReferencedLocalInputSlots(expr, node.rhs, slots);
    }
    if (Expression::isTernaryOp(node.op)) {
        collectReferencedLocalInputSlots(expr, node.aux, slots);
    }
}

static void collectBroadcastOffsetLocalInputSlots(const PhysicalExpression& expr, uint32_t node_idx, std::unordered_set<uint32_t>& slots) {
    if (node_idx >= expr.nodes.size()) {
        throw std::runtime_error("collectBroadcastOffsetLocalInputSlots saw node index out of range.");
    }

    const ExprNode& node = expr.nodes[node_idx];

    if (node.op == ExprOp::INPUT || node.op == ExprOp::RUNTIME_SCALAR || node.op == ExprOp::TENSOR_RUNTIME_SCALAR) {
        slots.insert(node.input_slot);
        return;
    }

    if (Expression::isLeafOp(node.op)) {
        return;
    }

    if (node.op == ExprOp::RAGGED_VALUEWISE_EXTENT) {
        // Offsets select the runtime launch extent and are never indexed in the
        // ordinary output/broadcast domain. Only the values child contributes
        // broadcast offsets.
        collectBroadcastOffsetLocalInputSlots(expr, node.lhs, slots);
        return;
    }

    if (node.op == ExprOp::STRIDED_VIEW_BACKWARD) {
        // The view-gradient source is evaluated with an explicit view-linear index
        // inside the strided_view_backward emitter. It does not consume ordinary
        // output-domain broadcast offsets, and may itself be a non-dense runtime
        // view alias whose logical rank differs from the source-gradient output.
        return;
    }

    collectBroadcastOffsetLocalInputSlots(expr, node.lhs, slots);
    if (node.op == ExprOp::ROPE && node.rope_effective_sequence_length_node != UINT32_MAX) {
        collectBroadcastOffsetLocalInputSlots(expr, node.rope_effective_sequence_length_node, slots);
    }

    if (Expression::isBinaryOp(node.op) || Expression::isTernaryOp(node.op)) {
        collectBroadcastOffsetLocalInputSlots(expr, node.rhs, slots);
    }
    if (Expression::isTernaryOp(node.op)) {
        collectBroadcastOffsetLocalInputSlots(expr, node.aux, slots);
    }
}

static void collectReachableLocalNodes(const PhysicalExpression& expr, uint32_t node_idx, std::unordered_set<uint32_t>& nodes) {
    if (node_idx >= expr.nodes.size()) {
        throw std::runtime_error("collectReachableLocalNodes saw node index out of range.");
    }

    if (!nodes.insert(node_idx).second) {
        return;
    }

    const ExprNode& node = expr.nodes[node_idx];
    if (Expression::isLeafOp(node.op)) {
        return;
    }

    collectReachableLocalNodes(expr, node.lhs, nodes);
    if (node.op == ExprOp::ROPE && node.rope_effective_sequence_length_node != UINT32_MAX) {
        collectReachableLocalNodes(expr, node.rope_effective_sequence_length_node, nodes);
    }
    if (node.op == ExprOp::ROPE && node.rope_position_ids_node != UINT32_MAX) {
        collectReachableLocalNodes(expr, node.rope_position_ids_node, nodes);
    }

    if (Expression::isBinaryOp(node.op) || Expression::isTernaryOp(node.op)) {
        collectReachableLocalNodes(expr, node.rhs, nodes);
    }
    if (Expression::isTernaryOp(node.op)) {
        collectReachableLocalNodes(expr, node.aux, nodes);
    }
}

// static bool resolveLayoutFromDims(const std::vector<std::vector<uint64_t>>& inputs, std::vector<uint64_t>& outputDimensions);

// static std::vector<uint64_t> applySqueezeDims(const std::vector<uint64_t>& input_dims, const std::vector<uint64_t>& squeeze_axes) {
//     if (squeeze_axes.empty()) {
//         return input_dims;
//     }
//
//     std::vector<uint64_t> normalized = squeeze_axes;
//     std::sort(normalized.begin(), normalized.end());
//     normalized.erase(std::unique(normalized.begin(), normalized.end()), normalized.end());
//
//     if (normalized.size() == 1 && normalized[0] == UINT64_MAX) {
//         std::vector<uint64_t> out_dims;
//         out_dims.reserve(input_dims.size());
//         for (uint64_t dim : input_dims) {
//             if (dim != 1) {
//                 out_dims.push_back(dim);
//             }
//         }
//         return out_dims;
//     }
//
//     std::vector<uint64_t> out_dims;
//     out_dims.reserve(input_dims.size());
//     size_t next_axis_i = 0;
//     uint64_t next_axis = normalized.empty() ? UINT64_MAX : normalized[0];
//     for (uint64_t axis = 0; axis < input_dims.size(); ++axis) {
//         if (next_axis_i < normalized.size() && axis == next_axis) {
//             if (input_dims[axis] != 1) {
//                 throw std::runtime_error("squeeze axes must refer to singleton dimensions.");
//             }
//             ++next_axis_i;
//             next_axis = next_axis_i < normalized.size() ? normalized[next_axis_i] : UINT64_MAX;
//             continue;
//         }
//         out_dims.push_back(input_dims[axis]);
//     }
//
//     if (next_axis_i != normalized.size()) {
//         throw std::runtime_error("squeeze axes are invalid for the input rank.");
//     }
//
//     return out_dims;
// }

static std::vector<uint64_t> inferRmsNormOutputDims(uint64_t normalized_feature_count,
                                                    const std::vector<uint64_t>& input_dims,
                                                    const std::vector<uint64_t>& scale_dims) {
    if (input_dims.size() != 2) {
        throw std::runtime_error("RMSNorm expression stage currently expects a rank-2 [outer, normalized_features] input.");
    }
    if (scale_dims.size() != 1) {
        throw std::runtime_error("RMSNorm expression stage expects a rank-1 scale tensor.");
    }
    if (normalized_feature_count == 0) {
        throw std::runtime_error("RMSNorm expression stage has zero normalized feature count.");
    }
    if (input_dims[1] != normalized_feature_count) {
        throw std::runtime_error("RMSNorm expression normalized feature count does not match the input tail dimension.");
    }
    if (scale_dims[0] != normalized_feature_count) {
        throw std::runtime_error("RMSNorm expression scale dimension does not match the normalized feature count.");
    }
    return input_dims;
}

static std::vector<uint64_t> inferRmsNormOutputDims(const ExprNode& node,
                                                    const std::vector<uint64_t>& input_dims,
                                                    const std::vector<uint64_t>& scale_dims) {
    return inferRmsNormOutputDims(node.rms_norm_normalized_feature_count, input_dims, scale_dims);
}

static std::vector<uint64_t> inferRmsNormOutputDims(const CompiledRmsNorm& compiled,
                                                    const std::vector<uint64_t>& input_dims,
                                                    const std::vector<uint64_t>& scale_dims) {
    return inferRmsNormOutputDims(compiled.normalized_feature_count, input_dims, scale_dims);
}

static std::vector<uint64_t> inferLayerNormOutputDims(uint64_t normalized_feature_count,
                                                      const std::vector<uint64_t>& input_dims,
                                                      const std::vector<uint64_t>& scale_dims,
                                                      const std::vector<uint64_t>& bias_dims) {
    const std::vector<uint64_t> output_dims =
        inferRmsNormOutputDims(normalized_feature_count, input_dims, scale_dims);
    if (bias_dims != std::vector<uint64_t>{normalized_feature_count}) {
        throw std::runtime_error("LayerNorm expression bias dimension does not match the normalized feature count.");
    }
    return output_dims;
}

static std::vector<uint64_t> inferLayerNormOutputDims(const ExprNode& node,
                                                      const std::vector<uint64_t>& input_dims,
                                                      const std::vector<uint64_t>& scale_dims,
                                                      const std::vector<uint64_t>& bias_dims) {
    return inferLayerNormOutputDims(node.layer_norm_normalized_feature_count, input_dims, scale_dims, bias_dims);
}

static std::vector<uint64_t> inferLayerNormBackwardOutputDims(const ExprNode& node,
                                                              const std::vector<uint64_t>& x_dims,
                                                              const std::vector<uint64_t>& scale_dims,
                                                              const std::vector<uint64_t>& dy_dims) {
    const std::vector<uint64_t> forward_dims = inferRmsNormOutputDims(
        node.layer_norm_normalized_feature_count, x_dims, scale_dims);
    if (dy_dims != forward_dims) {
        throw std::runtime_error("LayerNorm backward dY dimensions must match LayerNorm output dimensions.");
    }
    return node.op == ExprOp::LAYERNORM_BACKWARD_X ? x_dims : scale_dims;
}

static std::vector<uint64_t> inferLayerNormBackwardOutputDims(
    const CompiledLayerNormBackward& compiled,
    const std::vector<std::vector<uint64_t>>& input_dims,
    ExprOp route) {
    const size_t expected_inputs = compiled.packed_row_capacity != 0 ? 4u : 3u;
    if (input_dims.size() != expected_inputs) {
        throw std::runtime_error("LayerNorm backward stage input count disagrees with its packed-extent contract.");
    }
    ExprNode node;
    node.op = route;
    node.layer_norm_normalized_feature_count = compiled.normalized_feature_count;
    return inferLayerNormBackwardOutputDims(node, input_dims[0], input_dims[1], input_dims[2]);
}

static std::vector<uint64_t> inferLayerNormOutputDims(const CompiledLayerNorm& compiled,
                                                      const std::vector<uint64_t>& input_dims,
                                                      const std::vector<uint64_t>& scale_dims,
                                                      const std::vector<uint64_t>& bias_dims) {
    return inferLayerNormOutputDims(compiled.normalized_feature_count, input_dims, scale_dims, bias_dims);
}

static std::string dimsToString(const std::vector<uint64_t>& dims) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < dims.size(); ++i) {
        if (i) {
            oss << ", ";
        }
        oss << dims[i];
    }
    oss << "]";
    return oss.str();
}

static std::unordered_map<std::string, Tensor> filterTensorInputsForOutputs(
    const PhysicalOutputs& outputs,
    const std::unordered_map<std::string, Tensor>& inputs) {
    std::unordered_map<std::string, Tensor> filtered;
    if (!outputs.expr) {
        return filtered;
    }
    for (const NamedInput& input : outputs.expr->inputs) {
        if (input.kind != NamedInput::Kind::Tensor) {
            continue;
        }
        auto it = inputs.find(input.name);
        if (it != inputs.end()) {
            filtered.emplace(input.name, it->second);
        }
    }
    return filtered;
}

static std::unordered_map<std::string, TensorScalarBinding> filterTensorScalarInputsForOutputs(
    const PhysicalOutputs& outputs,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs) {
    std::unordered_map<std::string, TensorScalarBinding> filtered;
    if (!outputs.expr) {
        return filtered;
    }
    for (const NamedInput& input : outputs.expr->inputs) {
        if (input.kind != NamedInput::Kind::TensorRuntimeScalar) {
            continue;
        }
        auto it = tensor_scalar_inputs.find(input.name);
        if (it != tensor_scalar_inputs.end()) {
            filtered.emplace(input.name, it->second);
        }
    }
    return filtered;
}

static PhysicalOutputs clonePhysicalOutputsTree(const PhysicalOutputs& outputs) {
    PhysicalOutputs clone = outputs;
    if (outputs.expr) {
        clone.expr = std::make_shared<PhysicalExpression>(*outputs.expr);
    }
    if (outputs.conditional) {
        clone.conditional = std::make_shared<PhysicalConditionalOutputs>();
        clone.conditional->predicate = clonePhysicalOutputsTree(outputs.conditional->predicate);
        clone.conditional->then_branch = clonePhysicalOutputsTree(outputs.conditional->then_branch);
        clone.conditional->else_branch = clonePhysicalOutputsTree(outputs.conditional->else_branch);
    }
    return clone;
}

static std::unordered_map<std::string, RuntimeInputValue> runtimeInputValuesByName(
    const std::vector<NamedInput>& inputs,
    const std::unordered_map<uint32_t, RuntimeInputValue>& root_values) {
    std::unordered_map<std::string, RuntimeInputValue> values_by_name;
    values_by_name.reserve(inputs.size());
    for (const NamedInput& input : inputs) {
        auto it = root_values.find(input.slot);
        if (it == root_values.end()) {
            throw std::runtime_error("Missing runtime value for input while specializing conditional backward: " + input.name);
        }
        values_by_name.emplace(input.name, it->second);
    }
    return values_by_name;
}

static std::unordered_map<uint32_t, RuntimeInputValue> runtimeInputValuesForOutputs(
    const PhysicalOutputs& outputs,
    const std::unordered_map<std::string, RuntimeInputValue>& values_by_name) {
    std::unordered_map<uint32_t, RuntimeInputValue> values;
    if (!outputs.expr) {
        return values;
    }
    values.reserve(outputs.expr->inputs.size());
    for (const NamedInput& input : outputs.expr->inputs) {
        auto it = values_by_name.find(input.name);
        if (it == values_by_name.end()) {
            throw std::runtime_error("Missing runtime value for conditional child input: " + input.name);
        }
        values.emplace(input.slot, it->second);
    }
    return values;
}

static std::vector<DataType> runtimeInputDTypesForOutputs(
    const PhysicalOutputs& outputs,
    const std::unordered_map<std::string, RuntimeInputValue>& values_by_name) {
    if (!outputs.expr) {
        return {};
    }
    std::vector<DataType> dtypes(outputs.expr->numInputs(), DataType::FP32);
    std::vector<bool> have_dtype(outputs.expr->numInputs(), false);
    for (const NamedInput& input : outputs.expr->inputs) {
        auto it = values_by_name.find(input.name);
        if (it == values_by_name.end()) {
            throw std::runtime_error("Missing runtime dtype for conditional child input: " + input.name);
        }
        if (input.slot >= dtypes.size()) {
            throw std::runtime_error("Conditional child input slot out of range while resolving dtypes.");
        }
        dtypes[input.slot] = runtimeInputDType(it->second);
        have_dtype[input.slot] = true;
    }
    for (size_t slot = 0; slot < have_dtype.size(); ++slot) {
        if (!have_dtype[slot]) {
            throw std::runtime_error("Missing runtime dtype for conditional child input slot " + std::to_string(slot) + ".");
        }
    }
    return dtypes;
}

static void resolvePhysicalOutputsTreeDTypesInPlace(
    PhysicalOutputs& outputs,
    const std::unordered_map<std::string, RuntimeInputValue>& values_by_name) {
    if (!outputs.expr) {
        throw std::runtime_error("Conditional dtype specialization requires non-null PhysicalOutputs.expr.");
    }
    if (!outputs.isConditional()) {
        resolveOutputsDTypesInPlace(outputs, runtimeInputDTypesForOutputs(outputs, values_by_name));
        return;
    }

    resolvePhysicalOutputsTreeDTypesInPlace(outputs.conditional->predicate, values_by_name);
    resolvePhysicalOutputsTreeDTypesInPlace(outputs.conditional->then_branch, values_by_name);
    resolvePhysicalOutputsTreeDTypesInPlace(outputs.conditional->else_branch, values_by_name);
}

static void optimizePhysicalOutputsTreeGemmPatternsInPlace(
    PhysicalOutputs& outputs,
    const PhysicalOutputs& dtype_resolved_outputs,
    const std::unordered_map<std::string, RuntimeInputValue>& values_by_name) {
    if (outputs.isConditional() != dtype_resolved_outputs.isConditional()) {
        throw std::runtime_error("Conditional GEMM specialization topology mismatch.");
    }
    if (!outputs.isConditional()) {
        if (!outputs.expr || !dtype_resolved_outputs.expr) {
            throw std::runtime_error("Conditional GEMM specialization requires non-null branch expressions.");
        }
        optimizeExpressionGemmPatternsInPlace(*outputs.expr,
                                             runtimeInputValuesForOutputs(outputs, values_by_name),
                                             dtype_resolved_outputs.expr.get());
        return;
    }

    optimizePhysicalOutputsTreeGemmPatternsInPlace(
        outputs.conditional->predicate, dtype_resolved_outputs.conditional->predicate, values_by_name);
    optimizePhysicalOutputsTreeGemmPatternsInPlace(
        outputs.conditional->then_branch, dtype_resolved_outputs.conditional->then_branch, values_by_name);
    optimizePhysicalOutputsTreeGemmPatternsInPlace(
        outputs.conditional->else_branch, dtype_resolved_outputs.conditional->else_branch, values_by_name);
}

PhysicalOutputs detail::optimizeGemmPatternsForTests(
    const PhysicalOutputs& outputs,
    const std::unordered_map<std::string, Tensor>& named_inputs) {
    PhysicalOutputs optimized = clonePhysicalOutputsTree(outputs);
    PhysicalOutputs dtype_resolved = clonePhysicalOutputsTree(outputs);

    std::unordered_map<std::string, RuntimeInputValue> values_by_name;
    values_by_name.reserve(named_inputs.size());
    for (const auto& [name, tensor] : named_inputs) {
        values_by_name.emplace(name, tensor);
    }

    resolvePhysicalOutputsTreeDTypesInPlace(dtype_resolved, values_by_name);
    optimizePhysicalOutputsTreeGemmPatternsInPlace(optimized, dtype_resolved, values_by_name);
    return optimized;
}

static void optimizePhysicalOutputsTreeForTrainingBackwardInPlace(
    PhysicalOutputs& outputs,
    const PhysicalOutputs& dtype_resolved_outputs,
    const std::unordered_map<std::string, RuntimeInputValue>& values_by_name) {
    if (outputs.isConditional() != dtype_resolved_outputs.isConditional()) {
        throw std::runtime_error("Conditional training-preview topology mismatch.");
    }
    if (!outputs.isConditional()) {
        if (!outputs.expr || !dtype_resolved_outputs.expr) {
            throw std::runtime_error("Conditional training preview requires non-null branch expressions.");
        }
        std::unordered_set<uint32_t> public_output_nodes;
        public_output_nodes.reserve(outputs.outputs.size());
        for (const NamedOutput& output : outputs.outputs) {
            public_output_nodes.insert(output.node_idx);
        }
        optimizeExpressionGemmPatternsInPlace(*outputs.expr,
                                             runtimeInputValuesForOutputs(outputs, values_by_name),
                                             dtype_resolved_outputs.expr.get(),
                                             nullptr,
                                             GemmOptimizationPurpose::TrainingBackwardPreview,
                                             nullptr,
                                             &public_output_nodes);
        return;
    }

    // The predicate is control-flow metadata rather than a differentiated branch.
    // Keep its ordinary optimization policy and apply the training preview only to
    // then/else values that may participate in a VJP.
    optimizePhysicalOutputsTreeGemmPatternsInPlace(
        outputs.conditional->predicate, dtype_resolved_outputs.conditional->predicate, values_by_name);
    optimizePhysicalOutputsTreeForTrainingBackwardInPlace(
        outputs.conditional->then_branch, dtype_resolved_outputs.conditional->then_branch, values_by_name);
    optimizePhysicalOutputsTreeForTrainingBackwardInPlace(
        outputs.conditional->else_branch, dtype_resolved_outputs.conditional->else_branch, values_by_name);
}

// static std::vector<uint64_t> applyUnsqueezeDims(const std::vector<uint64_t>& input_dims, const std::vector<uint64_t>& unsqueeze_axes) {
//     std::vector<uint64_t> out_dims;
//     out_dims.reserve(input_dims.size() + unsqueeze_axes.size());
//
//     const uint64_t output_rank = static_cast<uint64_t>(input_dims.size() + unsqueeze_axes.size());
//     size_t input_i = 0;
//     size_t axis_i = 0;
//
//     for (uint64_t out_axis = 0; out_axis < output_rank; ++out_axis) {
//         if (axis_i < unsqueeze_axes.size() && unsqueeze_axes[axis_i] == out_axis) {
//             out_dims.push_back(1);
//             ++axis_i;
//         } else {
//             if (input_i >= input_dims.size()) {
//                 throw std::runtime_error("unsqueeze axes are invalid for the input rank.");
//             }
//             out_dims.push_back(input_dims[input_i++]);
//         }
//     }
//
//     if (input_i != input_dims.size() || axis_i != unsqueeze_axes.size()) {
//         throw std::runtime_error("unsqueeze axes are invalid for the input rank.");
//     }
//
//     return out_dims;
// }

static std::vector<std::vector<uint64_t>> inferFusedStageNodeDims(const PhysicalExpression& expr,
                                                                  const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    std::vector<std::vector<uint64_t>> node_dims(expr.nodes.size());

    for (size_t i = 0; i < expr.nodes.size(); ++i) {
        const ExprNode& node = expr.nodes[i];

        // std::cerr << "[FUSION] visiting node"
        //           << " local_node=" << i << " op=" << static_cast<int>(node.op) << " lhs=" << node.lhs << " rhs=" << node.rhs
        //           << " input_slot=" << node.input_slot << std::endl;

        switch (node.op) {
            case ExprOp::INPUT: {
                if (node.input_slot >= stage_input_dims.size()) {
                    throw std::runtime_error("Stage input slot out of range during fused-stage shape inference.");
                }
                node_dims[i] = stage_input_dims[node.input_slot];
                break;
            }
            case ExprOp::RUNTIME_SCALAR:
            case ExprOp::TENSOR_RUNTIME_SCALAR:
            case ExprOp::SCALAR_FP:
                node_dims[i] = {1};
                break;
            case ExprOp::FILL:
                node_dims[i] = node.fill_dims;
                break;
            case ExprOp::RAGGED_VALUEWISE_EXTENT:
                node_dims[i] = inferRaggedValuewiseExtentDims(node, node_dims.at(node.lhs), node_dims.at(node.rhs));
                break;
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
            case ExprOp::MIN:
            case ExprOp::MAX:
            case ExprOp::MIN_GRAD_LEFT:
            case ExprOp::MIN_GRAD_RIGHT:
            case ExprOp::MAX_GRAD_LEFT:
            case ExprOp::STOCHASTIC_ROUND_BF16:
            case ExprOp::STOCHASTIC_ROUND_FP16:
            case ExprOp::STOCHASTIC_ROUND_FP8_E4M3:
            case ExprOp::STOCHASTIC_ROUND_FP8_E5M2:
            case ExprOp::MAX_GRAD_RIGHT: {
                std::vector<std::vector<uint64_t>> non_scalar_inputs;
                if (!node_dims[node.lhs].empty())
                    non_scalar_inputs.push_back(node_dims[node.lhs]);
                if (!node_dims[node.rhs].empty())
                    non_scalar_inputs.push_back(node_dims[node.rhs]);
                if (non_scalar_inputs.empty()) {
                    node_dims[i] = {};
                } else if (non_scalar_inputs.size() == 1) {
                    node_dims[i] = non_scalar_inputs[0];
                } else {
                    std::vector<uint64_t> out_dims;
                    resolveLayoutFromDims(non_scalar_inputs, out_dims);
                    node_dims[i] = std::move(out_dims);
                }
                break;
            }
            case ExprOp::DROPOUT:
                // The seed and the sequence are scalars: the value's dimensions.
                node_dims[i] = node_dims[node.lhs];
                break;
            case ExprOp::WHERE: {
                std::vector<std::vector<uint64_t>> non_scalar_inputs;
                if (!node_dims[node.lhs].empty())
                    non_scalar_inputs.push_back(node_dims[node.lhs]);
                if (!node_dims[node.rhs].empty())
                    non_scalar_inputs.push_back(node_dims[node.rhs]);
                if (!node_dims[node.aux].empty())
                    non_scalar_inputs.push_back(node_dims[node.aux]);
                if (non_scalar_inputs.empty()) {
                    node_dims[i] = {};
                } else if (non_scalar_inputs.size() == 1) {
                    node_dims[i] = non_scalar_inputs[0];
                } else {
                    std::vector<uint64_t> out_dims;
                    resolveLayoutFromDims(non_scalar_inputs, out_dims);
                    node_dims[i] = std::move(out_dims);
                }
                break;
            }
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
            case ExprOp::DIGAMMA:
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
            case ExprOp::LOGICAL_NOT:
            case ExprOp::CAST:
                node_dims[i] = node_dims[node.lhs];
                break;
            case ExprOp::BROADCAST_TO:
                node_dims[i] = inferBroadcastToOutputDims(node_dims[node.lhs], node.broadcast_dims);
                break;
            case ExprOp::ROPE: {
                node_dims[i] = node_dims[node.lhs];
                validateRopeEffectiveSequenceLengthDims(node, node_dims);
                validateRopePositionIdsDims(node, node_dims);
                const std::vector<uint64_t>& dims = node_dims[i];
                if (dims.empty()) {
                    throw std::runtime_error("RoPE requires a tensor input.");
                }
                if (node.rope_sequence_axis >= dims.size() || node.rope_head_dim_axis >= dims.size()) {
                    throw std::runtime_error("RoPE sequence_axis/head_dim_axis are out of range for the input rank.");
                }
                if (node.rope_head_dim_axis + 1 != dims.size()) {
                    throw std::runtime_error(
                        "RoPE currently requires head_dim_axis to be the innermost dimension for coalesced pair rotation.");
                }
                const uint64_t head_dim = dims[node.rope_head_dim_axis];
                const uint64_t rotary_dim = node.rope_rotary_dim == 0 ? head_dim : node.rope_rotary_dim;
                if (rotary_dim == 0 || (rotary_dim & 1ULL) != 0ULL || rotary_dim > head_dim) {
                    throw std::runtime_error("RoPE rotary_dim must be even, non-zero, and <= the head dimension.");
                }
                break;
            }
            case ExprOp::TAKE_ALONG_AXIS:
                node_dims[i] = inferTakeAlongAxisOutputDims(node, node_dims[node.lhs], node_dims[node.rhs]);
                break;
            case ExprOp::TRANSPOSE:
                node_dims[i] = inferTransposeOutputDims(node_dims[node.lhs]);
                break;
            case ExprOp::RESHAPE:
                node_dims[i] = resolveDynamicAliasDims(node_dims[node.lhs], node.reshape_dims, true, "inferFusedStageNodeDims RESHAPE");
                break;
            case ExprOp::STRIDED_VIEW:
                if (node.view_dims.empty() || node.view_strides.size() != node.view_dims.size()) {
                    throw std::runtime_error("Expression strided_view requires dimensions and strides with the same non-zero rank.");
                }
                node_dims[i] = resolveDynamicAliasDims(node_dims[node.lhs], node.view_dims, false, "Expression strided_view");
                break;
            case ExprOp::STRIDED_VIEW_BACKWARD:
                if (node.fill_dims.empty() || node.view_dims.empty() || node.view_strides.size() != node.view_dims.size()) {
                    throw std::runtime_error(
                        "Expression strided_view_backward requires source dimensions and matching view dimensions/strides.");
                }
                node_dims[i] = node.fill_dims;
                break;
            case ExprOp::UNSQUEEZE: {
                const std::vector<uint64_t>& lhs_dims = node_dims[node.lhs];

                // std::cerr << "[FUSION] infer node UNSQUEEZE begin"
                //           << " local_node=" << i << " lhs=" << node.lhs << " lhs_dims=" << dimsToString(lhs_dims)
                //           << " unsqueeze_axes=" << dimsToString(node.unsqueeze_axes) << std::endl;

                try {
                    node_dims[i] = applyNormalizedUnsqueezeDims(lhs_dims, node.unsqueeze_axes);
                } catch (const std::exception& e) {
                    std::ostringstream oss;
                    oss << "inferFusedStageNodeDims UNSQUEEZE failed"
                        << " local_node=" << i << " lhs=" << node.lhs << " lhs_dims=" << dimsToString(lhs_dims)
                        << " unsqueeze_axes=" << dimsToString(node.unsqueeze_axes) << " error=" << e.what();
                    throw std::runtime_error(oss.str());
                }

                // std::cerr << "[FUSION] infer node UNSQUEEZE end"
                //           << " local_node=" << i << " out_dims=" << dimsToString(node_dims[i]) << std::endl;
                break;
            }

            case ExprOp::SQUEEZE: {
                const std::vector<uint64_t>& lhs_dims = node_dims[node.lhs];

                // std::cerr << "[FUSION] infer node SQUEEZE begin"
                //           << " local_node=" << i << " lhs=" << node.lhs << " lhs_dims=" << dimsToString(lhs_dims)
                //           << " squeeze_axes=" << dimsToString(node.squeeze_axes) << std::endl;

                try {
                    node_dims[i] = applyNormalizedSqueezeDims(lhs_dims, node.squeeze_axes);
                } catch (const std::exception& e) {
                    std::ostringstream oss;
                    oss << "inferFusedStageNodeDims SQUEEZE failed"
                        << " local_node=" << i << " lhs=" << node.lhs << " lhs_dims=" << dimsToString(lhs_dims)
                        << " squeeze_axes=" << dimsToString(node.squeeze_axes) << " error=" << e.what();
                    throw std::runtime_error(oss.str());
                }

                // std::cerr << "[FUSION] infer node SQUEEZE end"
                //           << " local_node=" << i << " out_dims=" << dimsToString(node_dims[i]) << std::endl;
                break;
            }
            case ExprOp::REDUCE_SUM:
            case ExprOp::REDUCE_PROD:
            case ExprOp::REDUCE_MIN:
            case ExprOp::REDUCE_MAX:
            case ExprOp::REDUCE_ARGMIN:
            case ExprOp::REDUCE_ARGMAX:
            case ExprOp::REDUCE_AVG:
            case ExprOp::REDUCE_NORM1:
            case ExprOp::REDUCE_NORM2:
            case ExprOp::REDUCE_SUM_SQUARES:
                node_dims[i] = StampedEquation::computeReductionOutputDims(node_dims[node.lhs], node.reduction_axes, node.squeeze_axes);
                break;
            default:
                throw std::runtime_error("inferFusedStageNodeDims encountered unknown ExprOp.");
        }
    }

    return node_dims;
}

static uint64_t checkedAddU64(uint64_t a, uint64_t b, const char* what) {
    unsigned __int128 s = static_cast<unsigned __int128>(a) + static_cast<unsigned __int128>(b);
    if (s > std::numeric_limits<uint64_t>::max()) {
        throw std::runtime_error(std::string("FLOP count overflow in ") + what + ".");
    }
    return static_cast<uint64_t>(s);
}

static uint64_t checkedMulU64(uint64_t a, uint64_t b, const char* what) {
    unsigned __int128 p = static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b);
    if (p > std::numeric_limits<uint64_t>::max()) {
        throw std::runtime_error(std::string("FLOP count overflow in ") + what + ".");
    }
    return static_cast<uint64_t>(p);
}

static uint64_t numelFromDims(const std::vector<uint64_t>& dims) {
    uint64_t n = 1;
    for (uint64_t d : dims) {
        n = checkedMulU64(n, d, "numelFromDims");
    }
    return n;
}

static uint64_t reductionExtent(const std::vector<uint64_t>& input_dims, const std::vector<uint64_t>& reduction_axes) {
    const std::vector<uint64_t> axes = resolveReductionAxesForInputRank(reduction_axes, input_dims.size());
    uint64_t n = 1;
    for (uint64_t axis : axes) {
        if (axis >= input_dims.size()) {
            throw std::runtime_error("Reduction axis out of range while computing FLOPs.");
        }
        n = checkedMulU64(n, input_dims[axis], "reductionExtent");
    }
    return n;
}

static uint64_t reductionSemanticFlops(ExprOp op, uint64_t output_numel, uint64_t reduce_extent) {
    if (output_numel == 0 || reduce_extent == 0) {
        return 0;
    }

    switch (op) {
        case ExprOp::REDUCE_SUM:
        case ExprOp::REDUCE_PROD:
        case ExprOp::REDUCE_MIN:
        case ExprOp::REDUCE_MAX:
        case ExprOp::REDUCE_ARGMIN:
        case ExprOp::REDUCE_ARGMAX:
            return checkedMulU64(output_numel, reduce_extent - 1, "reductionSemanticFlops");

        case ExprOp::REDUCE_AVG:
            return checkedMulU64(output_numel, reduce_extent, "reductionSemanticFlops");

        case ExprOp::REDUCE_NORM1: {
            const uint64_t per_output =
                checkedAddU64(checkedMulU64(2, reduce_extent, "reductionSemanticFlops"), 0, "reductionSemanticFlops") - 1;
            return checkedMulU64(output_numel, per_output, "reductionSemanticFlops");
        }

        case ExprOp::REDUCE_NORM2: {
            const uint64_t per_output = checkedMulU64(2, reduce_extent, "reductionSemanticFlops");
            return checkedMulU64(output_numel, per_output, "reductionSemanticFlops");
        }

        case ExprOp::REDUCE_SUM_SQUARES: {
            const uint64_t per_output = checkedMulU64(2, reduce_extent, "reductionSemanticFlops") - 1;
            return checkedMulU64(output_numel, per_output, "reductionSemanticFlops");
        }

        default:
            throw std::runtime_error("Unsupported reduction op while computing FLOPs.");
    }
}

static uint64_t perElementSemanticFlops(ExprOp op) {
    switch (op) {
        case ExprOp::ADD:
        case ExprOp::SUB:
        case ExprOp::MUL:
        case ExprOp::DIV:
        case ExprOp::NEG:
        case ExprOp::ABS:
        case ExprOp::CEIL:
        case ExprOp::FLOOR:
        case ExprOp::ROUND:
        case ExprOp::TRUNC:
        case ExprOp::SQRT:
        case ExprOp::MIN:
        case ExprOp::MAX:
        case ExprOp::MIN_GRAD_LEFT:
        case ExprOp::MIN_GRAD_RIGHT:
        case ExprOp::MAX_GRAD_LEFT:
        case ExprOp::STOCHASTIC_ROUND_BF16:
        case ExprOp::STOCHASTIC_ROUND_FP16:
        case ExprOp::STOCHASTIC_ROUND_FP8_E4M3:
        case ExprOp::STOCHASTIC_ROUND_FP8_E5M2:
        case ExprOp::MAX_GRAD_RIGHT:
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
            return 1;
        case ExprOp::DROPOUT:
            // The keep test and the scale (a quarter of a Philox call is integer work, not counted).
            return 2;
        case ExprOp::BROADCAST_TO:
            return 0;

        case ExprOp::POW:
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
        case ExprOp::DIGAMMA:
        case ExprOp::EXP:
        case ExprOp::EXPM1:
        case ExprOp::EXP2:
        case ExprOp::EXP10:
        case ExprOp::LN:
        case ExprOp::LOG1P:
        case ExprOp::LOG2:
        case ExprOp::LOG10:
        case ExprOp::TANH:
        case ExprOp::NORMCDF:
        case ExprOp::ROPE:
            return 10;

        case ExprOp::INPUT:
        case ExprOp::RUNTIME_SCALAR:
        case ExprOp::TENSOR_RUNTIME_SCALAR:
        case ExprOp::SCALAR_FP:
        case ExprOp::FILL:
        case ExprOp::RAGGED_VALUEWISE_EXTENT:
        case ExprOp::RESHAPE:
        case ExprOp::STRIDED_VIEW:
        case ExprOp::STRIDED_VIEW_BACKWARD:
        case ExprOp::UNSQUEEZE:
        case ExprOp::SQUEEZE:
            return 0;

        default:
            throw std::runtime_error("Unsupported per-element op while computing FLOPs.");
    }
}

static std::vector<std::vector<uint64_t>> inferFusedStageNodeDimsForReachable(const PhysicalExpression& expr,
                                                                              const std::vector<std::vector<uint64_t>>& stage_input_dims,
                                                                              const std::unordered_set<uint32_t>& reachable_nodes) {
    std::vector<std::vector<uint64_t>> node_dims(expr.nodes.size());

    for (size_t i = 0; i < expr.nodes.size(); ++i) {
        if (!reachable_nodes.contains(static_cast<uint32_t>(i))) {
            continue;
        }

        const ExprNode& node = expr.nodes[i];

        switch (node.op) {
            case ExprOp::INPUT: {
                if (node.input_slot >= stage_input_dims.size()) {
                    throw std::runtime_error("Stage input slot out of range during fused-stage shape inference.");
                }
                node_dims[i] = stage_input_dims[node.input_slot];
                break;
            }
            case ExprOp::RUNTIME_SCALAR:
            case ExprOp::TENSOR_RUNTIME_SCALAR:
            case ExprOp::SCALAR_FP:
                node_dims[i] = {1};
                break;
            case ExprOp::FILL:
                node_dims[i] = node.fill_dims;
                break;
            case ExprOp::RAGGED_VALUEWISE_EXTENT:
                node_dims[i] = inferRaggedValuewiseExtentDims(node, node_dims.at(node.lhs), node_dims.at(node.rhs));
                break;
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
            case ExprOp::MIN:
            case ExprOp::MAX:
            case ExprOp::MIN_GRAD_LEFT:
            case ExprOp::MIN_GRAD_RIGHT:
            case ExprOp::MAX_GRAD_LEFT:
            case ExprOp::STOCHASTIC_ROUND_BF16:
            case ExprOp::STOCHASTIC_ROUND_FP16:
            case ExprOp::STOCHASTIC_ROUND_FP8_E4M3:
            case ExprOp::STOCHASTIC_ROUND_FP8_E5M2:
            case ExprOp::MAX_GRAD_RIGHT: {
                std::vector<std::vector<uint64_t>> non_scalar_inputs;
                if (!node_dims[node.lhs].empty())
                    non_scalar_inputs.push_back(node_dims[node.lhs]);
                if (!node_dims[node.rhs].empty())
                    non_scalar_inputs.push_back(node_dims[node.rhs]);

                if (non_scalar_inputs.empty()) {
                    node_dims[i] = {};
                } else if (non_scalar_inputs.size() == 1) {
                    node_dims[i] = non_scalar_inputs[0];
                } else {
                    std::vector<uint64_t> out_dims;
                    try {
                        resolveLayoutFromDims(non_scalar_inputs, out_dims);
                    } catch (const std::exception& e) {
                        std::ostringstream oss;
                        oss << "inferFusedStageNodeDimsForReachable binary-op broadcast failure"
                            << " local_node=" << i << " op=" << static_cast<int>(node.op) << " lhs=" << node.lhs << " rhs=" << node.rhs
                            << " lhs_dims=" << dimsToString(node_dims[node.lhs]) << " rhs_dims=" << dimsToString(node_dims[node.rhs])
                            << " reachable=" << (reachable_nodes.contains(static_cast<uint32_t>(i)) ? "true" : "false")
                            << " error=" << e.what();
                        throw std::runtime_error(oss.str());
                    }
                    node_dims[i] = std::move(out_dims);
                }
                break;
            }
            case ExprOp::DROPOUT:
                // The seed and the sequence are scalars: the value's dimensions.
                node_dims[i] = node_dims[node.lhs];
                break;
            case ExprOp::WHERE: {
                std::vector<std::vector<uint64_t>> non_scalar_inputs;
                if (!node_dims[node.lhs].empty())
                    non_scalar_inputs.push_back(node_dims[node.lhs]);
                if (!node_dims[node.rhs].empty())
                    non_scalar_inputs.push_back(node_dims[node.rhs]);
                if (!node_dims[node.aux].empty())
                    non_scalar_inputs.push_back(node_dims[node.aux]);

                if (non_scalar_inputs.empty()) {
                    node_dims[i] = {};
                } else if (non_scalar_inputs.size() == 1) {
                    node_dims[i] = non_scalar_inputs[0];
                } else {
                    std::vector<uint64_t> out_dims;
                    try {
                        resolveLayoutFromDims(non_scalar_inputs, out_dims);
                    } catch (const std::exception& e) {
                        std::ostringstream oss;
                        oss << "inferFusedStageNodeDimsForReachable where broadcast failure"
                            << " local_node=" << i << " cond=" << node.lhs << " true=" << node.rhs << " false=" << node.aux
                            << " cond_dims=" << dimsToString(node_dims[node.lhs]) << " true_dims=" << dimsToString(node_dims[node.rhs])
                            << " false_dims=" << dimsToString(node_dims[node.aux])
                            << " reachable=" << (reachable_nodes.contains(static_cast<uint32_t>(i)) ? "true" : "false")
                            << " error=" << e.what();
                        throw std::runtime_error(oss.str());
                    }
                    node_dims[i] = std::move(out_dims);
                }
                break;
            }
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
            case ExprOp::DIGAMMA:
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
            case ExprOp::LOGICAL_NOT:
            case ExprOp::CAST:
                node_dims[i] = node_dims[node.lhs];
                break;
            case ExprOp::BROADCAST_TO:
                node_dims[i] = inferBroadcastToOutputDims(node_dims[node.lhs], node.broadcast_dims);
                break;
            case ExprOp::ROPE: {
                node_dims[i] = node_dims[node.lhs];
                validateRopeEffectiveSequenceLengthDims(node, node_dims);
                validateRopePositionIdsDims(node, node_dims);
                const std::vector<uint64_t>& dims = node_dims[i];
                if (dims.empty()) {
                    throw std::runtime_error("RoPE requires a tensor input.");
                }
                if (node.rope_sequence_axis >= dims.size() || node.rope_head_dim_axis >= dims.size()) {
                    throw std::runtime_error("RoPE sequence_axis/head_dim_axis are out of range for the input rank.");
                }
                if (node.rope_head_dim_axis + 1 != dims.size()) {
                    throw std::runtime_error(
                        "RoPE currently requires head_dim_axis to be the innermost dimension for coalesced pair rotation.");
                }
                const uint64_t head_dim = dims[node.rope_head_dim_axis];
                const uint64_t rotary_dim = node.rope_rotary_dim == 0 ? head_dim : node.rope_rotary_dim;
                if (rotary_dim == 0 || (rotary_dim & 1ULL) != 0ULL || rotary_dim > head_dim) {
                    throw std::runtime_error("RoPE rotary_dim must be even, non-zero, and <= the head dimension.");
                }
                break;
            }
            case ExprOp::SOFTMAX:
                node_dims[i] = node_dims[node.lhs];
                break;
            case ExprOp::RAGGED_SOFTMAX_BACKWARD:
                if (node.rhs == UINT32_MAX || node.rhs >= node_dims.size() || node_dims[node.rhs] != node_dims[node.lhs]) {
                    throw std::runtime_error("Ragged Softmax backward requires Y and dY with identical shapes.");
                }
                node_dims[i] = node_dims[node.lhs];
                break;
            case ExprOp::RMSNORM:
                node_dims[i] = inferRmsNormOutputDims(node, node_dims[node.lhs], node_dims[node.rhs]);
                break;
            case ExprOp::LAYERNORM:
                node_dims[i] = inferLayerNormOutputDims(node, node_dims[node.lhs], node_dims[node.rhs], node_dims[node.aux]);
                break;
            case ExprOp::LAYERNORM_BACKWARD_X:
            case ExprOp::LAYERNORM_BACKWARD_SCALE:
            case ExprOp::LAYERNORM_BACKWARD_BIAS:
                node_dims[i] = inferLayerNormBackwardOutputDims(
                    node, node_dims[node.lhs], node_dims[node.rhs], node_dims[node.aux]);
                break;
            case ExprOp::RMSNORM_BACKWARD_X:
            case ExprOp::RMSNORM_BACKWARD_SCALE: {
                const std::vector<uint64_t> forward_dims = inferRmsNormOutputDims(node, node_dims[node.lhs], node_dims[node.rhs]);
                if (node.aux == UINT32_MAX || node.aux >= node_dims.size() || node_dims[node.aux] != forward_dims) {
                    throw std::runtime_error("RMSNorm backward dY dimensions must match RMSNorm output dimensions.");
                }
                node_dims[i] = node.op == ExprOp::RMSNORM_BACKWARD_X ? node_dims[node.lhs] : node_dims[node.rhs];
                break;
            }
            case ExprOp::RESHAPE:
                node_dims[i] = resolveDynamicAliasDims(node_dims[node.lhs], node.reshape_dims, true, "Fused-stage reshape");
                break;
            case ExprOp::STRIDED_VIEW:
                if (node.view_dims.empty() || node.view_strides.size() != node.view_dims.size()) {
                    throw std::runtime_error("Expression strided_view requires dimensions and strides with the same non-zero rank.");
                }
                node_dims[i] = resolveDynamicAliasDims(node_dims[node.lhs], node.view_dims, false, "Expression strided_view");
                break;
            case ExprOp::STRIDED_VIEW_BACKWARD:
                if (node.fill_dims.empty() || node.view_dims.empty() || node.view_strides.size() != node.view_dims.size()) {
                    throw std::runtime_error(
                        "Expression strided_view_backward requires source dimensions and matching view dimensions/strides.");
                }
                node_dims[i] = node.fill_dims;
                break;
            case ExprOp::UNSQUEEZE: {
                const std::vector<uint64_t>& lhs_dims = node_dims[node.lhs];
                node_dims[i] = applyNormalizedUnsqueezeDims(lhs_dims, node.unsqueeze_axes);
                break;
            }
            case ExprOp::SQUEEZE: {
                const std::vector<uint64_t>& lhs_dims = node_dims[node.lhs];
                node_dims[i] = applyNormalizedSqueezeDims(lhs_dims, node.squeeze_axes);
                break;
            }
            case ExprOp::REDUCE_SUM:
            case ExprOp::REDUCE_PROD:
            case ExprOp::REDUCE_MIN:
            case ExprOp::REDUCE_MAX:
            case ExprOp::REDUCE_ARGMIN:
            case ExprOp::REDUCE_ARGMAX:
            case ExprOp::REDUCE_AVG:
            case ExprOp::REDUCE_NORM1:
            case ExprOp::REDUCE_NORM2:
            case ExprOp::REDUCE_SUM_SQUARES: {
                const std::vector<uint64_t>& lhs_dims = node_dims[node.lhs];
                const std::vector<uint64_t> reduction_axes = resolveReductionAxesForInputRank(node.reduction_axes, lhs_dims.size());
                node_dims[i] = StampedEquation::computeReductionOutputDims(lhs_dims, reduction_axes, node.squeeze_axes);
                break;
            }
            case ExprOp::TAKE_ALONG_AXIS:
                node_dims[i] = inferTakeAlongAxisOutputDims(node, node_dims[node.lhs], node_dims[node.rhs]);
                break;
            case ExprOp::TRANSPOSE:
                node_dims[i] = inferTransposeOutputDims(node_dims[node.lhs]);
                break;
            case ExprOp::MATMUL:
            case ExprOp::GEMM:
                throw std::runtime_error("inferFusedStageNodeDimsForReachable encountered unexpected matmul/gemm op in fused stage.");
            case ExprOp::CONV2D:
            case ExprOp::CONV2D_BACKWARD_DATA:
            case ExprOp::CONV2D_BACKWARD_FILTER:
            case ExprOp::CONV3D:
            case ExprOp::CONV3D_BACKWARD_DATA:
            case ExprOp::CONV3D_BACKWARD_FILTER:
                throw std::runtime_error("inferFusedStageNodeDimsForReachable encountered unexpected convolution op in fused stage.");
            default:
                throw std::runtime_error("inferFusedStageNodeDimsForReachable encountered unknown ExprOp.");
        }
    }

    return node_dims;
}

static uint64_t computeFusedStageNodeFlops(const PhysicalExpression& expr,
                                            const std::vector<std::vector<uint64_t>>& node_dims,
                                            size_t node_idx) {
    if (node_idx >= expr.nodes.size() || node_idx >= node_dims.size()) {
        throw std::runtime_error("Fused-stage FLOP accounting node index is out of range.");
    }

    const ExprNode& node = expr.nodes[node_idx];
    switch (node.op) {
        case ExprOp::INPUT:
        case ExprOp::RUNTIME_SCALAR:
        case ExprOp::TENSOR_RUNTIME_SCALAR:
        case ExprOp::SCALAR_FP:
        case ExprOp::FILL:
        case ExprOp::RAGGED_VALUEWISE_EXTENT:
        case ExprOp::RESHAPE:
        case ExprOp::STRIDED_VIEW:
        case ExprOp::STRIDED_VIEW_BACKWARD:
        case ExprOp::UNSQUEEZE:
        case ExprOp::SQUEEZE:
        case ExprOp::TRANSPOSE:
        case ExprOp::TAKE_ALONG_AXIS:
            return 0;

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
        case ExprOp::WHERE:
        case ExprOp::DROPOUT:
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
        case ExprOp::DIGAMMA:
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
        case ExprOp::LOGICAL_NOT:
        case ExprOp::CAST:
        case ExprOp::BROADCAST_TO:
        case ExprOp::ROPE:
        case ExprOp::MIN:
        case ExprOp::MAX:
        case ExprOp::MIN_GRAD_LEFT:
        case ExprOp::MIN_GRAD_RIGHT:
        case ExprOp::MAX_GRAD_LEFT:
        case ExprOp::STOCHASTIC_ROUND_BF16:
        case ExprOp::STOCHASTIC_ROUND_FP16:
        case ExprOp::STOCHASTIC_ROUND_FP8_E4M3:
        case ExprOp::STOCHASTIC_ROUND_FP8_E5M2:
        case ExprOp::MAX_GRAD_RIGHT:
            return checkedMulU64(
                numelFromDims(node_dims[node_idx]), perElementSemanticFlops(node.op), "computeFusedStageFlops");

        case ExprOp::REDUCE_SUM:
        case ExprOp::REDUCE_PROD:
        case ExprOp::REDUCE_MIN:
        case ExprOp::REDUCE_MAX:
        case ExprOp::REDUCE_ARGMIN:
        case ExprOp::REDUCE_ARGMAX:
        case ExprOp::REDUCE_AVG:
        case ExprOp::REDUCE_NORM1:
        case ExprOp::REDUCE_NORM2:
        case ExprOp::REDUCE_SUM_SQUARES: {
            const uint64_t out_numel = numelFromDims(node_dims[node_idx]);
            const uint64_t red_extent = reductionExtent(node_dims[node.lhs], node.reduction_axes);
            return reductionSemanticFlops(node.op, out_numel, red_extent);
        }

        case ExprOp::CUDA_KERNEL_OUTPUT:
        case ExprOp::SCAN:
        case ExprOp::SEGMENTED_SCAN:
        case ExprOp::SEGMENTED_REDUCE_SUM:
        case ExprOp::SEGMENTED_REDUCE_MIN:
        case ExprOp::SEGMENTED_REDUCE_MAX:
        case ExprOp::SEGMENTED_REDUCE_MEAN:
        case ExprOp::SEGMENTED_BROADCAST:
        case ExprOp::EMBEDDING_LOOKUP:
        case ExprOp::SOFTMAX:
        case ExprOp::RAGGED_SOFTMAX_BACKWARD:
        case ExprOp::ATTENTION:
        case ExprOp::ATTENTION_BACKWARD_Q:
        case ExprOp::ATTENTION_BACKWARD_K:
        case ExprOp::ATTENTION_BACKWARD_V:
        case ExprOp::ATTENTION_BACKWARD_BIAS:
        case ExprOp::MATMUL:
        case ExprOp::GEMM:
        case ExprOp::CONV2D:
        case ExprOp::CONV2D_BACKWARD_DATA:
        case ExprOp::CONV2D_BACKWARD_FILTER:
        case ExprOp::CONV3D:
        case ExprOp::CONV3D_BACKWARD_DATA:
        case ExprOp::CONV3D_BACKWARD_FILTER:
        case ExprOp::RAGGED_CONV1D_CAUSAL:
        case ExprOp::RAGGED_CONV1D_CAUSAL_BACKWARD_DATA:
        case ExprOp::RAGGED_CONV1D_CAUSAL_BACKWARD_FILTER:
        case ExprOp::DIRECT_CONV1D:
        case ExprOp::DIRECT_CONV1D_BACKWARD_X:
        case ExprOp::DIRECT_CONV1D_BACKWARD_FILTER:
        case ExprOp::DIRECT_CONV1D_BACKWARD_BIAS:
        case ExprOp::RMSNORM:
        case ExprOp::LAYERNORM:
        case ExprOp::RMSNORM_BACKWARD_X:
        case ExprOp::RMSNORM_BACKWARD_SCALE:
        case ExprOp::LAYERNORM_BACKWARD_X:
        case ExprOp::LAYERNORM_BACKWARD_SCALE:
        case ExprOp::LAYERNORM_BACKWARD_BIAS:
        case ExprOp::REDUCE_MIN_BACKWARD:
        case ExprOp::REDUCE_MAX_BACKWARD:
        case ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD:
        case ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD:
        case ExprOp::SCAN_MIN_BACKWARD:
        case ExprOp::SCAN_MAX_BACKWARD:
        case ExprOp::SEGMENTED_SCAN_MIN_BACKWARD:
        case ExprOp::SEGMENTED_SCAN_MAX_BACKWARD:
            throw std::runtime_error("Unexpected staged op inside fused kernel while computing FLOPs.");
    }
    throw std::runtime_error("Unknown fused expression op while computing FLOPs.");
}

static uint64_t computeFusedStageFlops(const PhysicalExpression& expr,
                                       const std::vector<std::vector<uint64_t>>& stage_input_dims,
                                       const std::vector<CompiledStageOutput>& outputs,
                                       const std::vector<uint32_t>& logical_node_multiplicities = {}) {
    if (!logical_node_multiplicities.empty() && logical_node_multiplicities.size() != expr.nodes.size()) {
        throw std::runtime_error("Fused-stage logical node multiplicity metadata does not match the physical node count.");
    }
    std::unordered_set<uint32_t> reachable_nodes;
    for (const CompiledStageOutput& out : outputs) {
        collectReachableLocalNodes(expr, out.local_node_idx, reachable_nodes);
    }

    const std::vector<std::vector<uint64_t>> node_dims =
        inferFusedStageNodeDimsForReachable(expr, stage_input_dims, reachable_nodes);

    uint64_t total = 0;
    for (size_t i = 0; i < expr.nodes.size(); ++i) {
        if (!reachable_nodes.contains(static_cast<uint32_t>(i))) {
            continue;
        }
        const uint64_t node_flops = computeFusedStageNodeFlops(expr, node_dims, i);
        const uint64_t multiplicity = logical_node_multiplicities.empty() ? 1u : logical_node_multiplicities[i];
        const uint64_t logical_node_flops = checkedMulU64(node_flops, multiplicity, "computeFusedStageFlops");
        total = checkedAddU64(total, logical_node_flops, "computeFusedStageFlops");
    }
    return total;
}

static bool fusedStageNodeIsPureStructuralAlias(ExprOp op) {
    switch (op) {
        case ExprOp::RAGGED_VALUEWISE_EXTENT:
        case ExprOp::RESHAPE:
        case ExprOp::STRIDED_VIEW:
        case ExprOp::UNSQUEEZE:
        case ExprOp::SQUEEZE:
        case ExprOp::TRANSPOSE:
        case ExprOp::BROADCAST_TO:
            return true;
        default:
            return false;
    }
}

static std::vector<bool> inferFusedStageTensorValueFlags(const PhysicalExpression& expr,
                                                         const std::unordered_set<uint32_t>& reachable_nodes) {
    std::vector<bool> is_tensor_value(expr.nodes.size(), false);
    for (size_t i = 0; i < expr.nodes.size(); ++i) {
        if (!reachable_nodes.contains(static_cast<uint32_t>(i))) {
            continue;
        }

        const ExprNode& node = expr.nodes[i];
        switch (node.op) {
            case ExprOp::INPUT:
            case ExprOp::TENSOR_RUNTIME_SCALAR:
            case ExprOp::FILL:
                is_tensor_value[i] = true;
                continue;
            case ExprOp::RUNTIME_SCALAR:
            case ExprOp::SCALAR_FP:
                is_tensor_value[i] = false;
                continue;
            default:
                break;
        }

        if (fusedStageNodeIsPureStructuralAlias(node.op)) {
            // These APIs define tensor-shaped logical values even when their
            // source is a scalar expression (for example scalar broadcast_to).
            // They remain zero-byte operations themselves; a downstream
            // consumer charges the logical tensor read.
            is_tensor_value[i] = true;
            continue;
        }

        auto inherits_tensor_value = [&](uint32_t parent_idx) {
            return parent_idx != UINT32_MAX && parent_idx < i && is_tensor_value[parent_idx];
        };
        bool tensor_result = inherits_tensor_value(node.lhs);
        if (Expression::isBinaryOp(node.op) || Expression::isTernaryOp(node.op)) {
            tensor_result = tensor_result || inherits_tensor_value(node.rhs);
        }
        if (Expression::isTernaryOp(node.op)) {
            tensor_result = tensor_result || inherits_tensor_value(node.aux);
        }
        is_tensor_value[i] = tensor_result;
    }
    return is_tensor_value;
}

static uint64_t fusedStageLogicalTensorValueBytes(const PhysicalExpression& expr,
                                                  const std::vector<std::vector<uint64_t>>& node_dims,
                                                  const std::vector<bool>& is_tensor_value,
                                                  uint32_t node_idx) {
    if (node_idx == UINT32_MAX || node_idx >= expr.nodes.size() || node_idx >= node_dims.size() ||
        node_idx >= is_tensor_value.size()) {
        throw std::runtime_error("Fused-stage logical-byte accounting node index is out of range.");
    }
    if (!is_tensor_value[node_idx]) {
        return 0;
    }

    const ExprNode& value_node = expr.nodes[node_idx];
    if (value_node.op == ExprOp::BROADCAST_TO) {
        if (value_node.lhs == UINT32_MAX) {
            throw std::runtime_error("Fused-stage logical-byte broadcast alias is missing its source.");
        }
        // BROADCAST_TO is a zero-copy logical alias. Charge a consumer for the
        // distinct source payload once, matching ordinary implicit broadcasting,
        // rather than pretending the expanded index domain was materialized.
        return fusedStageLogicalTensorValueBytes(expr, node_dims, is_tensor_value, value_node.lhs);
    }

    const std::optional<DataType> storage_dtype =
        value_node.op == ExprOp::TENSOR_RUNTIME_SCALAR && value_node.input_tensor_dtype.has_value()
            ? value_node.input_tensor_dtype
            : materializedValueStorageDType(expr, node_idx);
    if (!storage_dtype.has_value()) {
        throw std::runtime_error("Fused-stage logical-byte accounting could not resolve tensor storage dtype.");
    }
    const float element_size_float = TensorDescriptor::getElementSizeInBytes(storage_dtype.value());
    const uint64_t element_size_bytes = static_cast<uint64_t>(element_size_float);
    if (element_size_bytes == 0 || static_cast<float>(element_size_bytes) != element_size_float) {
        throw std::runtime_error("Fused-stage logical-byte accounting requires a whole-byte tensor storage dtype.");
    }
    return checkedMulU64(
        numelFromDims(node_dims[node_idx]), element_size_bytes, "fusedStageLogicalTensorValueBytes");
}

static uint64_t computeFusedStageNodeLogicalBytes(const PhysicalExpression& expr,
                                                  const std::vector<std::vector<uint64_t>>& node_dims,
                                                  const std::vector<bool>& is_tensor_value,
                                                  size_t node_idx) {
    if (node_idx >= expr.nodes.size() || node_idx >= node_dims.size() || node_idx >= is_tensor_value.size()) {
        throw std::runtime_error("Fused-stage logical-byte accounting node index is out of range.");
    }

    const ExprNode& node = expr.nodes[node_idx];
    switch (node.op) {
        case ExprOp::INPUT:
        case ExprOp::RUNTIME_SCALAR:
        case ExprOp::TENSOR_RUNTIME_SCALAR:
        case ExprOp::SCALAR_FP:
            // Source values are charged when a logical operation consumes them.
            return 0;
        case ExprOp::FILL:
            // FILL has no tensor operand but logically produces a tensor result.
            return fusedStageLogicalTensorValueBytes(
                expr, node_dims, is_tensor_value, static_cast<uint32_t>(node_idx));
        default:
            break;
    }

    // Reshape/transpose/view/broadcast operations describe logical aliases or
    // index-domain views. They do not themselves create a logical tensor read
    // or write. A downstream authored operation charges a read of the aliased
    // logical value using that value's resolved shape and storage dtype.
    if (fusedStageNodeIsPureStructuralAlias(node.op)) {
        return 0;
    }

    // Count each authored tensor operand once at its logical payload size and
    // count the authored result once. This models model-level tensor movement,
    // not repeated physical loads caused by indexing, tiling, cache misses, or
    // another implementation detail. Repeated operand positions remain repeated
    // logical reads (for example x + x).
    uint64_t total = 0;
    auto add_operand = [&](uint32_t operand_idx) {
        if (operand_idx == UINT32_MAX) {
            return;
        }
        total = checkedAddU64(
            total,
            fusedStageLogicalTensorValueBytes(expr, node_dims, is_tensor_value, operand_idx),
            "computeFusedStageNodeLogicalBytes");
    };

    add_operand(node.lhs);
    if (Expression::isBinaryOp(node.op) || Expression::isTernaryOp(node.op)) {
        add_operand(node.rhs);
    }
    if (Expression::isTernaryOp(node.op)) {
        add_operand(node.aux);
    }

    // RoPE has optional semantic tensor inputs that are not represented by the
    // ordinary lhs/rhs/aux arity. They affect the authored computation and are
    // therefore logical operand reads when tensor-backed.
    if (node.op == ExprOp::ROPE) {
        if (node.rope_effective_sequence_length_node != UINT32_MAX) {
            add_operand(node.rope_effective_sequence_length_node);
        }
        if (node.rope_position_ids_node != UINT32_MAX) {
            add_operand(node.rope_position_ids_node);
        }
    }

    total = checkedAddU64(
        total,
        fusedStageLogicalTensorValueBytes(
            expr, node_dims, is_tensor_value, static_cast<uint32_t>(node_idx)),
        "computeFusedStageNodeLogicalBytes");
    return total;
}

static uint64_t computeFusedStageLogicalBytes(
    const PhysicalExpression& expr,
    const std::vector<std::vector<uint64_t>>& stage_input_dims,
    const std::vector<CompiledStageOutput>& outputs,
    const std::vector<uint32_t>& logical_node_multiplicities = {}) {
    if (!logical_node_multiplicities.empty() && logical_node_multiplicities.size() != expr.nodes.size()) {
        throw std::runtime_error("Fused-stage logical node multiplicity metadata does not match the physical node count.");
    }

    std::unordered_set<uint32_t> reachable_nodes;
    for (const CompiledStageOutput& out : outputs) {
        collectReachableLocalNodes(expr, out.local_node_idx, reachable_nodes);
    }
    const std::vector<std::vector<uint64_t>> node_dims =
        inferFusedStageNodeDimsForReachable(expr, stage_input_dims, reachable_nodes);
    const std::vector<bool> is_tensor_value = inferFusedStageTensorValueFlags(expr, reachable_nodes);

    uint64_t total = 0;
    for (size_t i = 0; i < expr.nodes.size(); ++i) {
        if (!reachable_nodes.contains(static_cast<uint32_t>(i))) {
            continue;
        }
        const uint64_t node_bytes = computeFusedStageNodeLogicalBytes(expr, node_dims, is_tensor_value, i);
        const uint64_t multiplicity = logical_node_multiplicities.empty() ? 1u : logical_node_multiplicities[i];
        const uint64_t authored_node_bytes =
            checkedMulU64(node_bytes, multiplicity, "computeFusedStageLogicalBytes");
        total = checkedAddU64(total, authored_node_bytes, "computeFusedStageLogicalBytes");
    }
    return total;
}

struct RaggedFusedStageByteModelSpec {
    uint32_t offsets_input_slot = UINT32_MAX;
    uint64_t batch_size = 0;
    uint64_t max_active_values = 0;
    uint64_t bytes_per_active_value = 0;
    uint64_t fixed_bytes_when_nonempty = 0;
};

static std::optional<RaggedFusedStageByteModelSpec> computeActiveExtentFusedStageLogicalByteModel(
    const PhysicalExpression& expr,
    const std::vector<std::vector<uint64_t>>& stage_input_dims,
    const std::vector<CompiledStageOutput>& outputs,
    uint64_t max_active_values,
    const std::unordered_set<uint32_t>& active_extent_input_slots,
    const std::vector<uint32_t>& logical_node_multiplicities = {}) {
    if (!logical_node_multiplicities.empty() && logical_node_multiplicities.size() != expr.nodes.size()) {
        throw std::runtime_error(
            "Active-extent fused logical-byte node multiplicity metadata does not match the physical node count.");
    }
    if (max_active_values == 0 || active_extent_input_slots.empty()) {
        return std::nullopt;
    }

    std::unordered_set<uint32_t> reachable_nodes;
    for (const CompiledStageOutput& out : outputs) {
        collectReachableLocalNodes(expr, out.local_node_idx, reachable_nodes);
    }
    const std::vector<std::vector<uint64_t>> node_dims =
        inferFusedStageNodeDimsForReachable(expr, stage_input_dims, reachable_nodes);
    const std::vector<bool> is_tensor_value = inferFusedStageTensorValueFlags(expr, reachable_nodes);

    std::vector<bool> active_extent_node(expr.nodes.size(), false);
    for (size_t i = 0; i < expr.nodes.size(); ++i) {
        if (!reachable_nodes.contains(static_cast<uint32_t>(i))) {
            continue;
        }
        const ExprNode& node = expr.nodes[i];
        if (node.op == ExprOp::INPUT) {
            active_extent_node[i] = active_extent_input_slots.contains(node.input_slot);
            continue;
        }
        if (node.op == ExprOp::RAGGED_VALUEWISE_EXTENT) {
            // The marker preserves the active packed domain for downstream
            // fused operations. Canonical RaggedExpression value inputs are
            // seeded through active_extent_input_slots; the structural marker
            // itself contributes no logical tensor bytes.
            active_extent_node[i] = true;
            continue;
        }
        auto inherit = [&](uint32_t input_node) {
            return input_node != UINT32_MAX && input_node < i && active_extent_node[input_node];
        };
        active_extent_node[i] = inherit(node.lhs) || inherit(node.rhs) || inherit(node.aux);
    }

    uint64_t bytes_per_active_value = 0;
    uint64_t fixed_bytes_when_nonempty = 0;
    bool valid_model = true;

    auto add_value = [&](uint32_t value_idx, uint64_t multiplicity) {
        if (!valid_model || value_idx == UINT32_MAX) {
            return;
        }
        const uint64_t bytes = fusedStageLogicalTensorValueBytes(expr, node_dims, is_tensor_value, value_idx);
        if (bytes == 0) {
            return;
        }
        const uint64_t authored_bytes =
            checkedMulU64(bytes, multiplicity, "computeActiveExtentFusedStageLogicalByteModel");
        if (active_extent_node[value_idx]) {
            if (authored_bytes % max_active_values != 0) {
                valid_model = false;
                return;
            }
            bytes_per_active_value = checkedAddU64(
                bytes_per_active_value,
                authored_bytes / max_active_values,
                "computeActiveExtentFusedStageLogicalByteModel");
        } else {
            fixed_bytes_when_nonempty = checkedAddU64(
                fixed_bytes_when_nonempty,
                authored_bytes,
                "computeActiveExtentFusedStageLogicalByteModel");
        }
    };

    for (size_t i = 0; i < expr.nodes.size() && valid_model; ++i) {
        if (!reachable_nodes.contains(static_cast<uint32_t>(i))) {
            continue;
        }
        const ExprNode& node = expr.nodes[i];
        const uint64_t multiplicity = logical_node_multiplicities.empty() ? 1u : logical_node_multiplicities[i];
        switch (node.op) {
            case ExprOp::INPUT:
            case ExprOp::RUNTIME_SCALAR:
            case ExprOp::TENSOR_RUNTIME_SCALAR:
            case ExprOp::SCALAR_FP:
                continue;
            case ExprOp::FILL:
                add_value(static_cast<uint32_t>(i), multiplicity);
                continue;
            default:
                break;
        }
        if (fusedStageNodeIsPureStructuralAlias(node.op)) {
            continue;
        }

        add_value(node.lhs, multiplicity);
        if (Expression::isBinaryOp(node.op) || Expression::isTernaryOp(node.op)) {
            add_value(node.rhs, multiplicity);
        }
        if (Expression::isTernaryOp(node.op)) {
            add_value(node.aux, multiplicity);
        }
        if (node.op == ExprOp::ROPE) {
            add_value(node.rope_effective_sequence_length_node, multiplicity);
            add_value(node.rope_position_ids_node, multiplicity);
        }
        add_value(static_cast<uint32_t>(i), multiplicity);
    }

    if (!valid_model) {
        return std::nullopt;
    }
    return RaggedFusedStageByteModelSpec{
        .offsets_input_slot = UINT32_MAX,
        .batch_size = 0,
        .max_active_values = max_active_values,
        .bytes_per_active_value = bytes_per_active_value,
        .fixed_bytes_when_nonempty = fixed_bytes_when_nonempty,
    };
}

struct RaggedFusedStageFlopModelSpec {
    uint32_t offsets_input_slot = UINT32_MAX;
    uint64_t batch_size = 0;
    uint64_t max_active_values = 0;
    uint64_t flops_per_active_value = 0;
    uint64_t fixed_flops_when_nonempty = 0;
};

static std::optional<RaggedFusedStageFlopModelSpec> computeActiveExtentFusedStageFlopModel(
    const PhysicalExpression& expr,
    const std::vector<std::vector<uint64_t>>& stage_input_dims,
    const std::vector<CompiledStageOutput>& outputs,
    uint64_t max_active_values,
    const std::unordered_set<uint32_t>& active_extent_input_slots,
    const std::vector<uint32_t>& logical_node_multiplicities = {}) {
    if (!logical_node_multiplicities.empty() && logical_node_multiplicities.size() != expr.nodes.size()) {
        throw std::runtime_error("Active-extent fused logical node multiplicity metadata does not match the physical node count.");
    }
    if (max_active_values == 0 || active_extent_input_slots.empty()) {
        return std::nullopt;
    }

    std::unordered_set<uint32_t> reachable_nodes;
    for (const CompiledStageOutput& out : outputs) {
        collectReachableLocalNodes(expr, out.local_node_idx, reachable_nodes);
    }
    const std::vector<std::vector<uint64_t>> node_dims =
        inferFusedStageNodeDimsForReachable(expr, stage_input_dims, reachable_nodes);

    auto carries_active_extent = [&](const std::vector<uint64_t>& dims) {
        if (dims.empty()) {
            return false;
        }
        if (dims.size() >= 2) {
            return dims.front() == max_active_values;
        }
        return dims.front() >= max_active_values && dims.front() % max_active_values == 0;
    };

    // Track whether each fused node belongs to the packed-ragged value domain.
    // This is intentionally driven from the actual packed input slots, not by
    // inventing smaller synthetic tensor shapes.  Views, autodiff scatters and
    // row-local broadcasts can preserve the runtime active prefix while keeping
    // placement-time capacity shapes that are not mutually broadcastable after
    // an artificial capacity rewrite.
    std::vector<bool> active_extent_node(expr.nodes.size(), false);
    uint64_t flops_per_active_value = 0;
    uint64_t fixed_flops_when_nonempty = 0;

    for (size_t i = 0; i < expr.nodes.size(); ++i) {
        if (!reachable_nodes.contains(static_cast<uint32_t>(i))) {
            continue;
        }

        const ExprNode& node = expr.nodes[i];
        if (node.op == ExprOp::INPUT) {
            active_extent_node[i] = active_extent_input_slots.contains(node.input_slot);
        } else {
            auto inherit = [&](uint32_t input_node) {
                return input_node != UINT32_MAX && input_node < i && active_extent_node[input_node];
            };
            active_extent_node[i] = inherit(node.lhs) || inherit(node.rhs) || inherit(node.aux);
        }

        const uint64_t physical_node_flops = computeFusedStageNodeFlops(expr, node_dims, i);
        const uint64_t multiplicity = logical_node_multiplicities.empty() ? 1u : logical_node_multiplicities[i];
        const uint64_t node_flops =
            checkedMulU64(physical_node_flops, multiplicity, "computeActiveExtentFusedStageFlopModel");
        if (node_flops == 0) {
            continue;
        }

        if (active_extent_node[i]) {
            if (!carries_active_extent(node_dims[i])) {
                // A non-zero fused computation that consumes the active packed
                // domain but reduces it to a fixed-size result needs a different
                // runtime model.  Such reductions are normally split into their
                // own stages; preserve correctness by declining dynamic fused
                // accounting if one is ever encountered here.
                return std::nullopt;
            }
            if (node_flops % max_active_values != 0) {
                return std::nullopt;
            }
            flops_per_active_value = checkedAddU64(
                flops_per_active_value,
                node_flops / max_active_values,
                "computeActiveExtentFusedStageFlopModel");
        } else {
            fixed_flops_when_nonempty = checkedAddU64(
                fixed_flops_when_nonempty, node_flops, "computeActiveExtentFusedStageFlopModel");
        }
    }

    return RaggedFusedStageFlopModelSpec{
        .offsets_input_slot = UINT32_MAX,
        .batch_size = 0,
        .max_active_values = max_active_values,
        .flops_per_active_value = flops_per_active_value,
        .fixed_flops_when_nonempty = fixed_flops_when_nonempty,
    };
}

static std::optional<RaggedFusedStageFlopModelSpec> computeRaggedFusedStageFlopModel(
    const PhysicalExpression& expr,
    const std::vector<std::vector<uint64_t>>& stage_input_dims,
    const std::vector<CompiledStageOutput>& outputs,
    const std::vector<uint32_t>& logical_node_multiplicities = {}) {
    struct MarkerMetadata {
        uint32_t partition_input_slot = UINT32_MAX;
        RaggedRuntimeExtentSource source = RaggedRuntimeExtentSource::DEVICE_OFFSETS;
        uint64_t batch_size = 0;
        uint64_t max_active_values = 0;
        std::unordered_set<uint64_t> elements_per_value;
    };

    std::optional<MarkerMetadata> marker_metadata;
    for (const ExprNode& node : expr.nodes) {
        if (node.op != ExprOp::RAGGED_VALUEWISE_EXTENT) {
            continue;
        }
        if (node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
            throw std::runtime_error("Ragged fused FLOP accounting encountered an invalid runtime-extent marker.");
        }
        const ExprNode& partition_node = expr.nodes[node.rhs];
        if (partition_node.op != ExprOp::INPUT || partition_node.input_slot >= stage_input_dims.size()) {
            throw std::runtime_error("Ragged fused FLOP accounting requires a direct partition input.");
        }
        if (node.ragged_runtime_batch_size == 0 || node.ragged_runtime_max_active_values == 0 ||
            node.ragged_runtime_elements_per_value == 0) {
            throw std::runtime_error("Ragged fused FLOP accounting requires non-zero runtime-extent metadata.");
        }

        if (!marker_metadata.has_value()) {
            marker_metadata = MarkerMetadata{
                .partition_input_slot = partition_node.input_slot,
                .source = node.ragged_runtime_extent_source,
                .batch_size = node.ragged_runtime_batch_size,
                .max_active_values = node.ragged_runtime_max_active_values,
                .elements_per_value = {},
            };
        } else if (marker_metadata->partition_input_slot != partition_node.input_slot ||
                   marker_metadata->source != node.ragged_runtime_extent_source ||
                   marker_metadata->batch_size != node.ragged_runtime_batch_size ||
                   marker_metadata->max_active_values != node.ragged_runtime_max_active_values) {
            // Independent row partitions cannot share one runtime active-value
            // counter.  Keep the valid graph and use its existing static stage
            // estimate instead of attaching an incorrect dynamic model.
            return std::nullopt;
        }
        marker_metadata->elements_per_value.insert(node.ragged_runtime_elements_per_value);
    }

    if (!marker_metadata.has_value()) {
        return std::nullopt;
    }
    const MarkerMetadata& metadata = marker_metadata.value();
    if (metadata.source == RaggedRuntimeExtentSource::HOST_EXTENT) {
        // HOST_EXTENT is compile/runtime metadata for host-dispatched packed
        // stages, not a device launch bound. Keep the ordinary static FLOP
        // model for any fused stage that merely carries such a marker.
        return std::nullopt;
    }
    const std::vector<uint64_t> expected_partition_dims = [&]() -> std::vector<uint64_t> {
        switch (metadata.source) {
            case RaggedRuntimeExtentSource::DEVICE_OFFSETS:
                if (metadata.batch_size == std::numeric_limits<uint64_t>::max()) {
                    throw std::runtime_error("Ragged fused FLOP accounting batch size overflows offsets shape.");
                }
                return {metadata.batch_size + 1};
            case RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT:
                return {1};
            case RaggedRuntimeExtentSource::HOST_EXTENT:
                break;
        }
        throw std::runtime_error("Ragged fused FLOP accounting encountered an unknown device extent source.");
    }();
    if (stage_input_dims.at(metadata.partition_input_slot) != expected_partition_dims) {
        throw std::runtime_error("Ragged fused FLOP accounting partition input shape does not match its physical source.");
    }

    std::unordered_set<uint32_t> active_extent_input_slots;
    for (uint32_t input_slot = 0; input_slot < stage_input_dims.size(); ++input_slot) {
        if (input_slot == metadata.partition_input_slot) {
            continue;
        }
        const std::vector<uint64_t>& dims = stage_input_dims[input_slot];
        if (dims.empty()) {
            continue;
        }
        const uint64_t input_numel = numelFromDims(dims);
        for (uint64_t elements_per_value : metadata.elements_per_value) {
            const uint64_t packed_numel = checkedMulU64(
                metadata.max_active_values, elements_per_value, "computeRaggedFusedStageFlopModel");
            if (input_numel == packed_numel) {
                active_extent_input_slots.insert(input_slot);
                break;
            }
        }
    }

    std::optional<RaggedFusedStageFlopModelSpec> model = computeActiveExtentFusedStageFlopModel(
        expr,
        stage_input_dims,
        outputs,
        metadata.max_active_values,
        active_extent_input_slots,
        logical_node_multiplicities);
    if (!model.has_value()) {
        return std::nullopt;
    }
    model->offsets_input_slot = metadata.partition_input_slot;
    model->batch_size = metadata.batch_size;
    return model;
}

static std::optional<RaggedFusedStageByteModelSpec> computeRaggedFusedStageLogicalByteModel(
    const PhysicalExpression& expr,
    const std::vector<std::vector<uint64_t>>& stage_input_dims,
    const std::vector<CompiledStageOutput>& outputs,
    const std::vector<uint32_t>& logical_node_multiplicities = {}) {
    struct MarkerMetadata {
        uint32_t partition_input_slot = UINT32_MAX;
        RaggedRuntimeExtentSource source = RaggedRuntimeExtentSource::DEVICE_OFFSETS;
        uint64_t batch_size = 0;
        uint64_t max_active_values = 0;
        std::unordered_set<uint64_t> elements_per_value;
    };

    std::optional<MarkerMetadata> marker_metadata;
    for (const ExprNode& node : expr.nodes) {
        if (node.op != ExprOp::RAGGED_VALUEWISE_EXTENT) {
            continue;
        }
        if (node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
            throw std::runtime_error("Ragged fused logical-byte accounting encountered an invalid runtime-extent marker.");
        }
        const ExprNode& partition_node = expr.nodes[node.rhs];
        if (partition_node.op != ExprOp::INPUT || partition_node.input_slot >= stage_input_dims.size()) {
            throw std::runtime_error("Ragged fused logical-byte accounting requires a direct partition input.");
        }
        if (node.ragged_runtime_batch_size == 0 || node.ragged_runtime_max_active_values == 0 ||
            node.ragged_runtime_elements_per_value == 0) {
            throw std::runtime_error("Ragged fused logical-byte accounting requires non-zero runtime-extent metadata.");
        }

        if (!marker_metadata.has_value()) {
            marker_metadata = MarkerMetadata{
                .partition_input_slot = partition_node.input_slot,
                .source = node.ragged_runtime_extent_source,
                .batch_size = node.ragged_runtime_batch_size,
                .max_active_values = node.ragged_runtime_max_active_values,
                .elements_per_value = {},
            };
        } else if (marker_metadata->partition_input_slot != partition_node.input_slot ||
                   marker_metadata->source != node.ragged_runtime_extent_source ||
                   marker_metadata->batch_size != node.ragged_runtime_batch_size ||
                   marker_metadata->max_active_values != node.ragged_runtime_max_active_values) {
            return std::nullopt;
        }
        marker_metadata->elements_per_value.insert(node.ragged_runtime_elements_per_value);
    }

    if (!marker_metadata.has_value()) {
        return std::nullopt;
    }
    const MarkerMetadata& metadata = marker_metadata.value();
    if (metadata.source == RaggedRuntimeExtentSource::HOST_EXTENT) {
        // Generic fused HOST_EXTENT markers are metadata-only and can alias a
        // non-partition tensor. Retained padded-ragged pointwise stages have a
        // dedicated host-state carrier and are modeled separately below.
        return std::nullopt;
    }
    if (metadata.source == RaggedRuntimeExtentSource::DEVICE_OFFSETS) {
        if (metadata.batch_size == std::numeric_limits<uint64_t>::max() ||
            stage_input_dims.at(metadata.partition_input_slot) != std::vector<uint64_t>{metadata.batch_size + 1}) {
            throw std::runtime_error("Ragged fused logical-byte accounting DEVICE_OFFSETS carrier shape mismatch.");
        }
    } else if (metadata.source == RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT) {
        if (stage_input_dims.at(metadata.partition_input_slot) != std::vector<uint64_t>{1}) {
            throw std::runtime_error("Ragged fused logical-byte accounting DEVICE_ACTIVE_COUNT carrier shape mismatch.");
        }
    }

    std::unordered_set<uint32_t> active_extent_input_slots;
    for (uint32_t input_slot = 0; input_slot < stage_input_dims.size(); ++input_slot) {
        if (input_slot == metadata.partition_input_slot) {
            continue;
        }
        const std::vector<uint64_t>& dims = stage_input_dims[input_slot];
        if (dims.empty()) {
            continue;
        }
        const uint64_t input_numel = numelFromDims(dims);
        for (uint64_t elements_per_value : metadata.elements_per_value) {
            const uint64_t packed_numel = checkedMulU64(
                metadata.max_active_values,
                elements_per_value,
                "computeRaggedFusedStageLogicalByteModel");
            if (input_numel == packed_numel) {
                active_extent_input_slots.insert(input_slot);
                break;
            }
        }
    }

    std::optional<RaggedFusedStageByteModelSpec> model = computeActiveExtentFusedStageLogicalByteModel(
        expr,
        stage_input_dims,
        outputs,
        metadata.max_active_values,
        active_extent_input_slots,
        logical_node_multiplicities);
    if (!model.has_value()) {
        return std::nullopt;
    }
    model->offsets_input_slot = metadata.partition_input_slot;
    model->batch_size = metadata.batch_size;
    return model;
}

static uint64_t computeReductionStageFlops(const CompiledReduction& reduction, const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    if (stage_input_dims.empty()) {
        throw std::runtime_error("Reduction stage missing input dims while computing FLOPs.");
    }

    const std::vector<uint64_t> axes = resolveReductionAxesForInputRank(reduction.reduction_axes, stage_input_dims[0].size());
    const std::vector<uint64_t> out_dims = StampedEquation::computeReductionOutputDims(stage_input_dims[0], axes, reduction.squeeze_axes);

    return reductionSemanticFlops(reduction.op, numelFromDims(out_dims), reductionExtent(stage_input_dims[0], axes));
}

static uint64_t computeArgMinMaxStageFlops(const CompiledArgMinMax& argminmax, const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    if (stage_input_dims.empty()) {
        throw std::runtime_error("ArgMinMax stage missing input dims while computing FLOPs.");
    }

    const std::vector<uint64_t> axes = resolveReductionAxesForInputRank(argminmax.reduction_axes, stage_input_dims[0].size());
    const std::vector<uint64_t> out_dims = StampedEquation::computeReductionOutputDims(stage_input_dims[0], axes, argminmax.squeeze_axes);

    return reductionSemanticFlops(argminmax.op, numelFromDims(out_dims), reductionExtent(stage_input_dims[0], axes));
}

static uint64_t computeMatmulStageFlops(const CompiledMatmul& matmul, const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    const std::vector<uint64_t> out_dims = resolveMatmulOutputDimsFromInputs(matmul, stage_input_dims);
    const uint64_t out_numel = numelFromDims(out_dims);

    const auto& a_dims = stage_input_dims.at(0);
    if (a_dims.size() < 2) {
        throw std::runtime_error("Matmul/gemm FLOP accounting requires rank >= 2 matrix operands.");
    }
    uint64_t k = matmul.transpose_lhs ? a_dims.at(a_dims.size() - 2) : a_dims.back();
    // A group of a MATMUL by column group contracts its own block of lhs's columns.
    if (matmul.column_groups != 1 && !matmul.transpose_lhs) k /= matmul.column_groups;

    const bool alpha_dynamic = (matmul.alpha_input_slot != UINT32_MAX);
    const bool beta_dynamic = (matmul.beta_input_slot != UINT32_MAX);

    const bool has_matmul_term = alpha_dynamic || (matmul.alpha != 0.0);
    const bool has_beta_term = (matmul.op == ExprOp::GEMM) && (beta_dynamic || (matmul.beta != 0.0));

    uint64_t total = 0;

    if (has_matmul_term) {
        total = checkedAddU64(total,
                              checkedMulU64(checkedMulU64(out_numel, k, "computeMatmulStageFlops"), 2, "computeMatmulStageFlops"),
                              "computeMatmulStageFlops");

        if (alpha_dynamic || (matmul.alpha != 1.0)) {
            total = checkedAddU64(total, out_numel, "computeMatmulStageFlops");
        }
    }

    if (has_beta_term) {
        if (beta_dynamic || (matmul.beta != 1.0)) {
            total = checkedAddU64(total, out_numel, "computeMatmulStageFlops");
        }
        if (has_matmul_term) {
            total = checkedAddU64(total, out_numel, "computeMatmulStageFlops");
        }
    }

    return total;
}

static uint64_t computeAttentionStageFlops(const CompiledAttention& attention, const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    const std::vector<uint64_t> out_dims = resolveAttentionOutputDimsFromInputs(attention, stage_input_dims);
    const auto& q_dims = stage_input_dims.at(0);
    const auto& k_dims = stage_input_dims.at(1);
    const auto& v_dims = stage_input_dims.at(2);

    uint64_t scores = 0;
    uint64_t qk_dim = 0;
    uint64_t value_dim = 0;
    if (attention.use_ragged_offsets) {
        size_t nextOptional = 3;
        if (attention.use_bias) ++nextOptional;
        if (attention.use_padding_mask) nextOptional += 2;
        if (stage_input_dims.size() <= nextOptional + 1) {
            throw std::runtime_error("Attention FLOP accounting expected q/kv row-partition shapes for ragged attention.");
        }
        const auto& qOffsets = stage_input_dims.at(nextOptional);
        const auto& kvOffsets = stage_input_dims.at(nextOptional + 1);
        if (qOffsets.size() != 1 || qOffsets.at(0) < 2 || kvOffsets != qOffsets) {
            throw std::runtime_error("Attention FLOP accounting requires matching q/kv row partitions with shape [B+1].");
        }
        const uint64_t batch = qOffsets.at(0) - 1;
        const bool queryRagged = q_dims.size() == 3;
        const bool keyValueRagged = k_dims.size() == 3;
        const AttentionTensorLogicalDims qLogical = queryRagged
            ? packedRaggedAttentionDims(q_dims,
                                        batch,
                                        attention.ragged_query_max_sequence_length,
                                        attention.q_layout,
                                        "q")
            : logicalAttentionDims(q_dims, attention.q_layout, "q");
        const AttentionTensorLogicalDims kLogical = keyValueRagged
            ? packedRaggedAttentionDims(k_dims,
                                        batch,
                                        attention.ragged_kv_max_sequence_length,
                                        attention.k_layout,
                                        "k")
            : logicalAttentionDims(k_dims, attention.k_layout, "k");
        const AttentionTensorLogicalDims vLogical = keyValueRagged
            ? packedRaggedAttentionDims(v_dims,
                                        batch,
                                        attention.ragged_kv_max_sequence_length,
                                        attention.v_layout,
                                        "v")
            : logicalAttentionDims(v_dims, attention.v_layout, "v");

        scores = checkedMulU64(batch, qLogical.heads, "computeAttentionStageFlops");
        scores = checkedMulU64(scores, qLogical.sequence_length, "computeAttentionStageFlops");
        scores = checkedMulU64(scores, kLogical.sequence_length, "computeAttentionStageFlops");
        qk_dim = qLogical.head_dim;
        value_dim = vLogical.head_dim;
    } else {
        const uint64_t batch = out_dims.at(0);
        const uint64_t query_heads = out_dims.at(1);
        const uint64_t query_len = out_dims.at(2);
        value_dim = out_dims.at(3);
        const uint64_t key_len = k_dims.at(2);
        qk_dim = q_dims.at(3);

        scores = checkedMulU64(batch, query_heads, "computeAttentionStageFlops");
        scores = checkedMulU64(scores, query_len, "computeAttentionStageFlops");
        scores = checkedMulU64(scores, key_len, "computeAttentionStageFlops");
    }

    uint64_t qk_flops = checkedMulU64(scores, qk_dim, "computeAttentionStageFlops");
    qk_flops = checkedMulU64(qk_flops, 2, "computeAttentionStageFlops");

    uint64_t pv_flops = checkedMulU64(scores, value_dim, "computeAttentionStageFlops");
    pv_flops = checkedMulU64(pv_flops, 2, "computeAttentionStageFlops");

    // Approximate softmax/masking/scale work separately from the two dense attention products.
    const uint64_t softmax_flops = checkedMulU64(scores, 5, "computeAttentionStageFlops");
    return checkedAddU64(checkedAddU64(qk_flops, pv_flops, "computeAttentionStageFlops"), softmax_flops, "computeAttentionStageFlops");
}

static uint64_t multiplyDimsForFlops(uint64_t value, const std::vector<uint64_t>& dims, size_t begin, const char* where) {
    for (size_t i = begin; i < dims.size(); ++i) {
        value = checkedMulU64(value, dims.at(i), where);
    }
    return value;
}

static uint64_t computeAttentionBackwardStageFlops(const CompiledAttentionBackward& attention_backward,
                                                   const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    std::vector<std::vector<uint64_t>> forward_input_dims{stage_input_dims.at(0), stage_input_dims.at(1), stage_input_dims.at(2)};
    size_t next_optional_idx = 4;  // q, k, v, dO are always present in the backward stage input list.
    if (attention_backward.use_bias) {
        if (stage_input_dims.size() <= next_optional_idx) {
            throw std::runtime_error("AttentionBackward FLOP accounting expected q/k/v/dO/bias input dims for biased attention.");
        }
        forward_input_dims.push_back(stage_input_dims.at(next_optional_idx++));
    }
    if (attention_backward.use_padding_mask) {
        if (stage_input_dims.size() <= next_optional_idx + 1) {
            throw std::runtime_error(
                "AttentionBackward FLOP accounting expected q/k/v/dO plus q/kv sequence length input dims for padding-mask attention.");
        }
        forward_input_dims.push_back(stage_input_dims.at(next_optional_idx++));
        forward_input_dims.push_back(stage_input_dims.at(next_optional_idx++));
    }
    if (attention_backward.use_ragged_offsets) {
        if (stage_input_dims.size() <= next_optional_idx + 1) {
            throw std::runtime_error(
                "AttentionBackward FLOP accounting expected q/k/v/dO plus q/kv ragged offset input dims for ragged attention.");
        }
        forward_input_dims.push_back(stage_input_dims.at(next_optional_idx++));
        forward_input_dims.push_back(stage_input_dims.at(next_optional_idx++));
    }
    if (attention_backward.dropout_probability > 0.0f) {
        if (stage_input_dims.size() <= next_optional_idx + 1) {
            throw std::runtime_error(
                "AttentionBackward FLOP accounting expected q/k/v/dO plus dropout seed/offset input dims for dropout attention.");
        }
        next_optional_idx += 2;
    }
    const uint64_t forward =
        computeAttentionStageFlops(makeForwardAttentionView(attention_backward, attention_backward.dQ_dtype), forward_input_dims);
    // cuDNN backward internally does the reverse softmax path plus three dense-gradient products.
    return checkedMulU64(forward, 4, "computeAttentionBackwardStageFlops");
}

static uint64_t computeConvolutionStageFlops(const CompiledConvolution& convolution,
                                             const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    const std::vector<uint64_t> out_dims = resolveConvolutionOutputDimsFromInputs(convolution, stage_input_dims);
    const auto& filter_dims = stage_input_dims.at(1);

    uint64_t macs = 1;
    macs = multiplyDimsForFlops(macs, out_dims, 0, "computeConvolutionStageFlops");
    macs = checkedMulU64(macs, filter_dims.at(1), "computeConvolutionStageFlops");
    macs = multiplyDimsForFlops(macs, filter_dims, 2, "computeConvolutionStageFlops");

    return checkedMulU64(macs, 2, "computeConvolutionStageFlops");
}

static uint64_t computeConvolutionBackwardStageFlops(const CompiledConvolutionBackward& convolution_backward,
                                                     const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    if (convolution_backward.op == ExprOp::CONV2D_BACKWARD_DATA || convolution_backward.op == ExprOp::CONV3D_BACKWARD_DATA) {
        const auto& filter_dims = stage_input_dims.at(0);
        const auto& grad_dims = stage_input_dims.at(1);

        uint64_t macs = 1;
        macs = multiplyDimsForFlops(macs, grad_dims, 0, "computeConvolutionBackwardStageFlops");
        macs = checkedMulU64(macs, filter_dims.at(1), "computeConvolutionBackwardStageFlops");
        macs = multiplyDimsForFlops(macs, filter_dims, 2, "computeConvolutionBackwardStageFlops");

        return checkedMulU64(macs, 2, "computeConvolutionBackwardStageFlops");
    }

    if (convolution_backward.op == ExprOp::CONV2D_BACKWARD_FILTER || convolution_backward.op == ExprOp::CONV3D_BACKWARD_FILTER) {
        const auto& input_dims = stage_input_dims.at(0);
        const auto& grad_dims = stage_input_dims.at(1);
        const std::vector<uint64_t> filter_dims = resolveConvolutionBackwardOutputDimsFromInputs(convolution_backward, stage_input_dims);

        uint64_t macs = 1;
        macs = checkedMulU64(macs, input_dims.at(0), "computeConvolutionBackwardStageFlops");
        macs = checkedMulU64(macs, grad_dims.at(1), "computeConvolutionBackwardStageFlops");
        macs = multiplyDimsForFlops(macs, grad_dims, 2, "computeConvolutionBackwardStageFlops");
        macs = checkedMulU64(macs, input_dims.at(1), "computeConvolutionBackwardStageFlops");
        macs = multiplyDimsForFlops(macs, filter_dims, 2, "computeConvolutionBackwardStageFlops");

        return checkedMulU64(macs, 2, "computeConvolutionBackwardStageFlops");
    }

    throw std::runtime_error("Unsupported convolution backward op while computing FLOPs.");
}

static uint64_t computeReduceMinMaxBackwardStageFlops(const CompiledReduceMinMaxBackward& backward,
                                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    (void)backward;
    if (stage_input_dims.size() < 2) {
        throw std::runtime_error("ReduceMinMaxBackward stage missing input dims while computing FLOPs.");
    }

    // Min/max backward first finds one deterministic winner per logical reduction and then routes the
    // upstream gradient to that winner. Treat the arg-reduction comparison plus gradient routing as
    // approximately two operations per packed input element for the existing FLOP accounting model.
    return checkedMulU64(numelFromDims(stage_input_dims[0]), 2, "computeReduceMinMaxBackwardStageFlops");
}

static uint64_t computeStageFlops(const CompiledExecutionStage& stage, const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    switch (stage.kind) {
        case CompiledExecutionStage::Kind::FusedKernel:
            return computeFusedStageFlops(stage.expr, stage_input_dims, stage.outputs);

        case CompiledExecutionStage::Kind::CudaKernel:
            return 0;

        case CompiledExecutionStage::Kind::Reduction:
            if (!stage.reduction)
                throw std::runtime_error("Reduction stage missing payload while computing FLOPs.");
            return computeReductionStageFlops(*stage.reduction, stage_input_dims);

        case CompiledExecutionStage::Kind::ArgMinMax:
            if (!stage.arg_minmax)
                throw std::runtime_error("ArgMinMax stage missing payload while computing FLOPs.");
            return computeArgMinMaxStageFlops(*stage.arg_minmax, stage_input_dims);

        case CompiledExecutionStage::Kind::SegmentedReduction: {
            if (!stage.segmented_reduction) {
                throw std::runtime_error("SegmentedReduction stage missing payload while computing FLOPs.");
            }
            if (stage_input_dims.empty()) {
                throw std::runtime_error("SegmentedReduction stage missing input dims while computing FLOPs.");
            }
            uint64_t flops = numelFromDims(stage_input_dims[0]);
            if (stage.segmented_reduction->op == ExprOp::SEGMENTED_REDUCE_MEAN) {
                if (stage_input_dims.size() != 2 || stage_input_dims[1].size() != 1 || stage_input_dims[1][0] == 0) {
                    throw std::runtime_error("Segmented mean stage requires a non-empty rank-1 offsets shape while computing FLOPs.");
                }
                const uint64_t mean_divisions = checkedMulU64(stage_input_dims[1][0] - 1,
                                                               stage.segmented_reduction->elements_per_value,
                                                               "computeSegmentedMeanStageFlops");
                flops = checkedAddU64(flops, mean_divisions, "computeSegmentedMeanStageFlops");
            }
            return flops;
        }

        case CompiledExecutionStage::Kind::SegmentedBroadcast: {
            if (!stage.segmented_broadcast) {
                throw std::runtime_error("SegmentedBroadcast stage missing payload while computing FLOPs.");
            }
            uint64_t flops = checkedMulU64(stage.segmented_broadcast->max_output_values,
                                           stage.segmented_broadcast->elements_per_value,
                                           "computeSegmentedBroadcastStageFlops");
            if (stage.segmented_broadcast->normalize_by_segment_length) {
                flops = checkedAddU64(flops, flops, "computeSegmentedBroadcastStageFlops");
            }
            return flops;
        }

        case CompiledExecutionStage::Kind::RaggedConv1dCausal: {
            if (!stage.ragged_conv1d_causal) {
                throw std::runtime_error("RaggedConv1dCausal stage missing payload while computing FLOPs.");
            }
            const auto& conv = *stage.ragged_conv1d_causal;
            if (conv.groups == 0 || conv.input_channels % conv.groups != 0 || conv.output_channels % conv.groups != 0) {
                throw std::runtime_error(
                    "RaggedConv1dCausal stage has invalid grouped channel metadata while computing FLOPs.");
            }
            uint64_t macs = checkedMulU64(conv.max_active_values, conv.output_channels, "computeRaggedConv1dStageFlops");
            macs = checkedMulU64(macs, conv.input_channels / conv.groups, "computeRaggedConv1dStageFlops");
            macs = checkedMulU64(macs, conv.kernel_width, "computeRaggedConv1dStageFlops");
            return checkedMulU64(macs, 2, "computeRaggedConv1dStageFlops");
        }

        case CompiledExecutionStage::Kind::RaggedConv1dCausalBackwardData: {
            if (!stage.ragged_conv1d_causal_backward_data) {
                throw std::runtime_error("RaggedConv1dCausalBackwardData stage missing payload while computing FLOPs.");
            }
            const auto& conv = *stage.ragged_conv1d_causal_backward_data;
            if (conv.groups == 0 || conv.input_channels % conv.groups != 0 || conv.output_channels % conv.groups != 0) {
                throw std::runtime_error(
                    "RaggedConv1dCausalBackwardData stage has invalid grouped channel metadata while computing FLOPs.");
            }
            uint64_t macs = checkedMulU64(conv.max_active_values, conv.output_channels, "computeRaggedConv1dDgradStageFlops");
            macs = checkedMulU64(macs, conv.input_channels / conv.groups, "computeRaggedConv1dDgradStageFlops");
            macs = checkedMulU64(macs, conv.kernel_width, "computeRaggedConv1dDgradStageFlops");
            return checkedMulU64(macs, 2, "computeRaggedConv1dDgradStageFlops");
        }

        case CompiledExecutionStage::Kind::RaggedConv1dCausalBackwardFilter: {
            if (!stage.ragged_conv1d_causal_backward_filter) {
                throw std::runtime_error("RaggedConv1dCausalBackwardFilter stage missing payload while computing FLOPs.");
            }
            const auto& conv = *stage.ragged_conv1d_causal_backward_filter;
            if (conv.groups == 0 || conv.input_channels % conv.groups != 0 || conv.output_channels % conv.groups != 0) {
                throw std::runtime_error(
                    "RaggedConv1dCausalBackwardFilter stage has invalid grouped channel metadata while computing FLOPs.");
            }
            uint64_t macs = checkedMulU64(conv.max_active_values, conv.output_channels, "computeRaggedConv1dWgradStageFlops");
            macs = checkedMulU64(macs, conv.input_channels / conv.groups, "computeRaggedConv1dWgradStageFlops");
            macs = checkedMulU64(macs, conv.kernel_width, "computeRaggedConv1dWgradStageFlops");
            return checkedMulU64(macs, 2, "computeRaggedConv1dWgradStageFlops");
        }

        case CompiledExecutionStage::Kind::Scan:
            if (stage_input_dims.empty())
                throw std::runtime_error("Scan stage missing input dims while computing FLOPs.");
            return numelFromDims(stage_input_dims[0]);

        case CompiledExecutionStage::Kind::Softmax:
            if (stage_input_dims.empty())
                throw std::runtime_error("Softmax stage missing input dims while computing FLOPs.");
            return numelFromDims(stage_input_dims[0]) * 5;

        case CompiledExecutionStage::Kind::RmsNorm: {
            if (!stage.rms_norm) {
                throw std::runtime_error("RMSNorm stage missing payload while computing FLOPs.");
            }
            if (stage_input_dims.empty()) {
                throw std::runtime_error("RMSNorm stage missing input dims while computing FLOPs.");
            }
            const uint64_t base_flops = checkedMulU64(numelFromDims(stage_input_dims[0]), 6, "computeRmsNormStageFlops");
            if (stage.rms_norm->fused_activation == CudnnRmsNormFusedActivation::SWISH) {
                return checkedAddU64(base_flops, checkedMulU64(numelFromDims(stage_input_dims[0]), 5, "computeRmsNormStageFlops"), "computeRmsNormStageFlops");
            }
            return base_flops;
        }

        case CompiledExecutionStage::Kind::LayerNorm: {
            if (!stage.layer_norm || stage_input_dims.empty()) {
                throw std::runtime_error("LayerNorm stage missing payload/input dims while computing FLOPs.");
            }
            // mean + centered variance + affine transform; this is logical FLOP
            // accounting, not an assertion about cuDNN's exact instruction mix.
            return checkedMulU64(numelFromDims(stage_input_dims[0]), 8, "computeLayerNormStageFlops");
        }

        case CompiledExecutionStage::Kind::LayerNormBackward: {
            if (!stage.layer_norm_backward || stage_input_dims.empty()) {
                throw std::runtime_error("LayerNormBackward stage missing payload/input dims while computing FLOPs.");
            }
            return checkedMulU64(numelFromDims(stage_input_dims[0]), 16, "computeLayerNormBackwardStageFlops");
        }

        case CompiledExecutionStage::Kind::RmsNormBackward: {
            if (!stage.rms_norm_backward || stage_input_dims.empty()) {
                throw std::runtime_error("RMSNormBackward stage missing payload/input dims while computing FLOPs.");
            }
            return checkedMulU64(numelFromDims(stage_input_dims[0]), 12, "computeRmsNormBackwardStageFlops");
        }

        case CompiledExecutionStage::Kind::EmbeddingLookup:
            return 0;

        case CompiledExecutionStage::Kind::Matmul:
            if (!stage.matmul)
                throw std::runtime_error("Matmul stage missing payload while computing FLOPs.");
            return computeMatmulStageFlops(*stage.matmul, stage_input_dims);

        case CompiledExecutionStage::Kind::InPlaceRope:
            // RoPE FLOPs are intentionally approximate and are not part of the attention benchmark TFLOP estimate.
            return stage_input_dims.empty() ? 0 : checkedMulU64(numelFromDims(stage_input_dims[0]), 8, "computeInPlaceRopeStageFlops");

        case CompiledExecutionStage::Kind::Attention:
            if (!stage.attention)
                throw std::runtime_error("Attention stage missing payload while computing FLOPs.");
            return computeAttentionStageFlops(*stage.attention, stage_input_dims);

        case CompiledExecutionStage::Kind::AttentionBackward:
            if (!stage.attention_backward)
                throw std::runtime_error("AttentionBackward stage missing payload while computing FLOPs.");
            return computeAttentionBackwardStageFlops(*stage.attention_backward, stage_input_dims);

        case CompiledExecutionStage::Kind::Convolution:
            if (!stage.convolution)
                throw std::runtime_error("Convolution stage missing payload while computing FLOPs.");
            return computeConvolutionStageFlops(*stage.convolution, stage_input_dims);

        case CompiledExecutionStage::Kind::DirectConv1d: {
            // Full capacity; a ragged stage reports its active values' FLOPs at run time.
            if (!stage.direct_conv1d || stage_input_dims.size() < 2) {
                throw std::runtime_error("DirectConv1d stage missing payload/input dims while computing FLOPs.");
            }
            const std::vector<uint64_t> output_dims = stage.direct_conv1d->outputDims(stage_input_dims[0], stage_input_dims[1]);
            return checkedMulU64(numelFromDims(output_dims),
                                 stage.direct_conv1d->flopsPerOutputElement(stage_input_dims[1]),
                                 "computeDirectConv1dStageFlops");
        }

        case CompiledExecutionStage::Kind::DirectConv1dBackward:
            // Full capacity; a ragged stage reports its active values' FLOPs at run time.
            if (!stage.direct_conv1d_backward || stage_input_dims.size() < 3) {
                throw std::runtime_error("DirectConv1dBackward stage missing payload/input dims while computing FLOPs.");
            }
            return checkedMulU64(numelFromDims(stage_input_dims[stage.direct_conv1d_backward->gradOutputInput()]),
                                 stage.direct_conv1d_backward->flopsPerOutputElement(
                                     stage.direct_conv1d_backward->forward.fold ? std::vector<uint64_t>{} : stage_input_dims[1]),
                                 "computeDirectConv1dBackwardStageFlops");

        case CompiledExecutionStage::Kind::ConvolutionBackward:
            if (!stage.convolution_backward) {
                throw std::runtime_error("ConvolutionBackward stage missing payload while computing FLOPs.");
            }
            return computeConvolutionBackwardStageFlops(*stage.convolution_backward, stage_input_dims);

        case CompiledExecutionStage::Kind::ReduceMinMaxBackward:
            if (!stage.reduce_minmax_backward) {
                throw std::runtime_error("ReduceMinMaxBackward stage missing payload while computing FLOPs.");
            }
            return computeReduceMinMaxBackwardStageFlops(*stage.reduce_minmax_backward, stage_input_dims);

        case CompiledExecutionStage::Kind::ScanMinMaxBackward:
            if (stage_input_dims.empty()) {
                throw std::runtime_error("ScanMinMaxBackward stage missing input dims while computing FLOPs.");
            }
            return checkedMulU64(numelFromDims(stage_input_dims[0]), 4, "computeScanMinMaxBackwardStageFlops");
    }

    throw std::runtime_error("Unknown stage kind while computing FLOPs.");
}

static uint64_t computeLogicalStageFlops(
    const CompiledExecutionStage& stage,
    const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    if (stage.kind == CompiledExecutionStage::Kind::FusedKernel) {
        return computeFusedStageFlops(
            stage.expr, stage_input_dims, stage.outputs, stage.logical_node_multiplicities);
    }
    return computeStageFlops(stage, stage_input_dims);
}

static uint64_t bestEffortComputeLogicalStageFlops(
    const CompiledExecutionStage& stage,
    const std::vector<std::vector<uint64_t>>& stage_input_dims) noexcept {
    try {
        return computeLogicalStageFlops(stage, stage_input_dims);
    } catch (...) {
        // Logical-work telemetry is diagnostic only. Never make plan stamping
        // or execution fail because an accounting estimate cannot be derived.
        return 0;
    }
}


static std::vector<uint64_t> resolveOutputDimsForStageOutput(
    const CompiledExecutionStage& stage,
    size_t output_idx,
    const std::vector<std::vector<uint64_t>>& stage_input_dims);

static uint64_t logicalTensorBytesForShape(const std::vector<uint64_t>& dims, DataType dtype, const char* where) {
    return checkedMulU64(numelFromDims(dims), dataTypeSizeBytes(dtype), where);
}

static uint64_t computeDedicatedStageLogicalBytes(
    const CompiledExecutionStage& stage,
    const std::vector<std::vector<uint64_t>>& stage_input_dims,
    const std::vector<std::optional<DataType>>& stage_input_dtypes) {
    if (stage.kind == CompiledExecutionStage::Kind::FusedKernel) {
        throw std::runtime_error("Dedicated-stage logical byte accounting received a fused stage.");
    }
    if (stage_input_dims.size() != stage_input_dtypes.size()) {
        throw std::runtime_error("Dedicated-stage logical byte accounting input shape/dtype count mismatch.");
    }

    // This helper builds only the fixed-shape sidecar. Any stage whose
    // semantics depend on a runtime row partition remains deliberately zero
    // here; its stamped runtime sidecar uses authoritative host extent instead.
    // Returning a padded-capacity byte count here would violate the contract.
    if (stage.raggedPartitionRequirement() != RaggedPartitionRequirement::NONE) {
        return 0;
    }

    uint64_t total = 0;
    auto add_input = [&](size_t input_idx) {
        if (input_idx >= stage_input_dims.size()) {
            throw std::runtime_error("Dedicated-stage logical byte accounting input index is out of range.");
        }
        if (!stage_input_dtypes[input_idx].has_value()) {
            // Host runtime scalars are not tensor traffic.
            return;
        }
        total = checkedAddU64(
            total,
            logicalTensorBytesForShape(
                stage_input_dims[input_idx], stage_input_dtypes[input_idx].value(), "computeDedicatedStageLogicalBytes"),
            "computeDedicatedStageLogicalBytes");
    };
    auto add_all_outputs = [&]() {
        for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
            total = checkedAddU64(
                total,
                logicalTensorBytesForShape(
                    resolveOutputDimsForStageOutput(stage, output_idx, stage_input_dims),
                    stage.outputDType(output_idx),
                    "computeDedicatedStageLogicalBytes"),
                "computeDedicatedStageLogicalBytes");
        }
    };
    auto add_all_tensor_inputs = [&]() {
        for (size_t input_idx = 0; input_idx < stage_input_dims.size(); ++input_idx) {
            add_input(input_idx);
        }
    };

    switch (stage.kind) {
        case CompiledExecutionStage::Kind::CudaKernel:
            // A custom CUDA application is one authored logical operation.
            // Its tensor ABI is the semantic boundary: tensor/tensor-scalar
            // operands are reads and declared tensor outputs are writes.
            add_all_tensor_inputs();
            add_all_outputs();
            return total;

        case CompiledExecutionStage::Kind::Reduction:
        case CompiledExecutionStage::Kind::ArgMinMax:
        case CompiledExecutionStage::Kind::Scan:
        case CompiledExecutionStage::Kind::Softmax:
        case CompiledExecutionStage::Kind::Matmul:
        case CompiledExecutionStage::Kind::InPlaceRope:
        case CompiledExecutionStage::Kind::Convolution:
        case CompiledExecutionStage::Kind::ConvolutionBackward:
        case CompiledExecutionStage::Kind::ReduceMinMaxBackward:
        case CompiledExecutionStage::Kind::ScanMinMaxBackward:
            add_all_tensor_inputs();
            add_all_outputs();
            return total;

        case CompiledExecutionStage::Kind::EmbeddingLookup: {
            if (!stage.embedding_lookup || stage_input_dims.size() < 2 || !stage_input_dtypes[0].has_value() ||
                !stage_input_dtypes[1].has_value() || stage.outputs.size() != 1) {
                throw std::runtime_error("EmbeddingLookup logical byte accounting contract mismatch.");
            }
            // Embedding lookup does not logically read the entire parameter
            // table. It reads one index per lookup and one selected embedding
            // row per output row, then writes the result. Counting the full
            // weights operand would make logical bytes depend on vocabulary
            // capacity rather than submitted model work. Padding-index
            // short-circuiting is an execution optimization, so reference work
            // still charges one selected row per requested lookup.
            add_input(0);
            const std::vector<uint64_t> output_dims =
                resolveOutputDimsForStageOutput(stage, 0, stage_input_dims);
            const uint64_t output_elements = numelFromDims(output_dims);
            total = checkedAddU64(
                total,
                checkedMulU64(
                    output_elements,
                    dataTypeSizeBytes(stage_input_dtypes[1].value()),
                    "computeDedicatedStageLogicalBytes embedding selected-weight reads"),
                "computeDedicatedStageLogicalBytes embedding selected-weight reads");
            total = checkedAddU64(
                total,
                logicalTensorBytesForShape(
                    output_dims, stage.outputDType(0), "computeDedicatedStageLogicalBytes embedding output"),
                "computeDedicatedStageLogicalBytes embedding output");
            return total;
        }

        case CompiledExecutionStage::Kind::RmsNorm:
            // x + scale -> y. cuDNN workspace and retained inverse-variance
            // state are implementation details, not logical tensor traffic.
            add_input(0);
            add_input(1);
            add_all_outputs();
            return total;

        case CompiledExecutionStage::Kind::LayerNorm:
            // x + scale + bias -> y. Saved backend statistics/workspace are
            // excluded because equivalent implementations need not materialize
            // them.
            add_input(0);
            add_input(1);
            add_input(2);
            add_all_outputs();
            return total;

        case CompiledExecutionStage::Kind::DirectConv1d:
            if (!stage.direct_conv1d) {
                throw std::runtime_error("DirectConv1d stage missing payload while computing logical bytes.");
            }
            if (stage.direct_conv1d->ragged()) {
                // Runtime-active extent is supplied by the stamped stage's accounting.
                return 0;
            }
            // x + filter (+ bias) -> y.
            add_input(0);
            add_input(1);
            if (stage.direct_conv1d->hasBiasTensor()) {
                add_input(2);
            }
            add_all_outputs();
            return total;

        case CompiledExecutionStage::Kind::DirectConv1dBackward:
            if (!stage.direct_conv1d_backward) {
                throw std::runtime_error("DirectConv1dBackward stage missing payload while computing logical bytes.");
            }
            if (stage.direct_conv1d_backward->ragged()) {
                // Runtime-active extent is supplied by the stamped stage's accounting.
                return 0;
            }
            // x, filter, dY (and the bias) -> the gradients asked for.
            for (size_t input_idx = 0; input_idx < 3u + (stage.direct_conv1d_backward->forward.hasBiasTensor() ? 1u : 0u); ++input_idx) {
                add_input(input_idx);
            }
            add_all_outputs();
            return total;

        case CompiledExecutionStage::Kind::LayerNormBackward:
            // x + scale + dY -> requested gradients; saved statistics are runtime scratch.
            add_input(0);
            add_input(1);
            add_input(2);
            add_all_outputs();
            return total;

        case CompiledExecutionStage::Kind::RmsNormBackward:
            // x + scale + dY -> requested dX/dScale results. A retained
            // forward statistic is a backend optimization and is not charged.
            add_input(0);
            add_input(1);
            add_input(2);
            add_all_outputs();
            return total;

        case CompiledExecutionStage::Kind::Attention: {
            if (!stage.attention) {
                throw std::runtime_error("Attention stage missing payload while computing logical bytes.");
            }
            // q/k/v and optional bias are semantic tensor operands. Sequence
            // lengths, page tables, and dropout RNG carriers are structural
            // control metadata and intentionally excluded. FP8 scale/descale
            // and amax tensors are numerical operands/results, so each counts
            // one logical tensor movement.
            add_input(0);
            add_input(1);
            add_input(2);
            size_t next = 3;
            if (stage.attention->use_bias) {
                add_input(next++);
            }
            if (stage.attention->use_padding_mask) {
                next += 2;
            }
            if (stage.attention->use_paged_kv_cache) {
                next += 2;
            }
            if (stage.attention->dropout_probability > 0.0f) {
                next += 2;
            }
            if (stage.attention->use_fp8_forward_scaling) {
                for (size_t i = 0; i < 8; ++i) {
                    add_input(next++);
                }
            }
            if (next != stage_input_dims.size()) {
                throw std::runtime_error("Attention logical byte accounting input contract mismatch.");
            }
            add_all_outputs();
            return total;
        }

        case CompiledExecutionStage::Kind::AttentionBackward: {
            if (!stage.attention_backward) {
                throw std::runtime_error("Attention-backward stage missing payload while computing logical bytes.");
            }
            // q/k/v/dO and optional bias are the semantic data operands.
            // Sequence-length and dropout RNG carriers are structural metadata;
            // retained cuDNN forward statistics are implementation state.
            add_input(0);
            add_input(1);
            add_input(2);
            add_input(3);
            size_t next = 4;
            if (stage.attention_backward->use_bias) {
                add_input(next++);
            }
            if (stage.attention_backward->use_padding_mask) {
                next += 2;
            }
            if (stage.attention_backward->dropout_probability > 0.0f) {
                next += 2;
            }
            if (next != stage_input_dims.size()) {
                throw std::runtime_error("Attention-backward logical byte accounting input contract mismatch.");
            }
            add_all_outputs();
            return total;
        }

        case CompiledExecutionStage::Kind::SegmentedReduction:
        case CompiledExecutionStage::Kind::SegmentedBroadcast:
        case CompiledExecutionStage::Kind::RaggedConv1dCausal:
        case CompiledExecutionStage::Kind::RaggedConv1dCausalBackwardData:
        case CompiledExecutionStage::Kind::RaggedConv1dCausalBackwardFilter:
            // Runtime-active extent is supplied by their stamped stage accounting.
            return 0;

        case CompiledExecutionStage::Kind::FusedKernel:
            break;
    }
    throw std::runtime_error("Unknown dedicated stage kind while computing logical bytes.");
}

static uint64_t bestEffortComputeLogicalStageBytes(
    const CompiledExecutionStage& stage,
    const std::vector<std::vector<uint64_t>>& stage_input_dims,
    const std::vector<std::optional<DataType>>& stage_input_dtypes) noexcept {
    if (stage.kind == CompiledExecutionStage::Kind::FusedKernel) {
        if (std::any_of(stage.expr.nodes.begin(), stage.expr.nodes.end(), [](const ExprNode& node) {
                return node.op == ExprOp::RAGGED_VALUEWISE_EXTENT;
            })) {
            // Do not publish a padded-capacity byte count for runtime-active
            // ragged work. The stamped runtime sidecar provides exact extent.
            return 0;
        }
        try {
            return computeFusedStageLogicalBytes(
                stage.expr, stage_input_dims, stage.outputs, stage.logical_node_multiplicities);
        } catch (...) {
            return 0;
        }
    }

    try {
        return computeDedicatedStageLogicalBytes(stage, stage_input_dims, stage_input_dtypes);
    } catch (...) {
        // Logical-work telemetry is diagnostic only. Accounting must never make
        // plan stamping or execution fail.
        return 0;
    }
}

static uint64_t bestEffortComputeStageFlops(
    const CompiledExecutionStage& stage,
    const std::vector<std::vector<uint64_t>>& stage_input_dims) noexcept {
    try {
        return computeStageFlops(stage, stage_input_dims);
    } catch (...) {
        // FLOP estimation is telemetry only.  Plan stamping/execution must remain
        // usable even when a diagnostic count cannot be represented or derived.
        return 0;
    }
}

static std::optional<RaggedFusedStageFlopModelSpec> bestEffortComputeActiveExtentFusedStageFlopModel(
    const PhysicalExpression& expr,
    const std::vector<std::vector<uint64_t>>& stage_input_dims,
    const std::vector<CompiledStageOutput>& outputs,
    uint64_t max_active_values,
    const std::unordered_set<uint32_t>& active_extent_input_slots,
    const std::vector<uint32_t>& logical_node_multiplicities = {}) noexcept {
    try {
        return computeActiveExtentFusedStageFlopModel(
            expr,
            stage_input_dims,
            outputs,
            max_active_values,
            active_extent_input_slots,
            logical_node_multiplicities);
    } catch (...) {
        return std::nullopt;
    }
}

static std::optional<RaggedFusedStageFlopModelSpec> bestEffortComputeRaggedFusedStageFlopModel(
    const PhysicalExpression& expr,
    const std::vector<std::vector<uint64_t>>& stage_input_dims,
    const std::vector<CompiledStageOutput>& outputs,
    const std::vector<uint32_t>& logical_node_multiplicities = {}) noexcept {
    try {
        return computeRaggedFusedStageFlopModel(
            expr, stage_input_dims, outputs, logical_node_multiplicities);
    } catch (...) {
        return std::nullopt;
    }
}

static std::optional<RaggedFusedStageByteModelSpec> bestEffortComputeActiveExtentFusedStageLogicalByteModel(
    const PhysicalExpression& expr,
    const std::vector<std::vector<uint64_t>>& stage_input_dims,
    const std::vector<CompiledStageOutput>& outputs,
    uint64_t max_active_values,
    const std::unordered_set<uint32_t>& active_extent_input_slots,
    const std::vector<uint32_t>& logical_node_multiplicities = {}) noexcept {
    try {
        return computeActiveExtentFusedStageLogicalByteModel(
            expr,
            stage_input_dims,
            outputs,
            max_active_values,
            active_extent_input_slots,
            logical_node_multiplicities);
    } catch (...) {
        return std::nullopt;
    }
}

static std::optional<RaggedFusedStageByteModelSpec> bestEffortComputeRaggedFusedStageLogicalByteModel(
    const PhysicalExpression& expr,
    const std::vector<std::vector<uint64_t>>& stage_input_dims,
    const std::vector<CompiledStageOutput>& outputs,
    const std::vector<uint32_t>& logical_node_multiplicities = {}) noexcept {
    try {
        return computeRaggedFusedStageLogicalByteModel(
            expr, stage_input_dims, outputs, logical_node_multiplicities);
    } catch (...) {
        return std::nullopt;
    }
}

detail::FusedStageFlopCountsForTests detail::fusedStageFlopCountsForTests(
    const PhysicalExecutionStage& stage,
    const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    if (stage.kind != PhysicalExecutionStage::Kind::FusedKernel) {
        throw std::runtime_error("fusedStageFlopCountsForTests requires a fused physical stage.");
    }
    return detail::FusedStageFlopCountsForTests{
        .physical_flops = computeFusedStageFlops(stage.expr, stage_input_dims, stage.outputs),
        .logical_flops =
            computeFusedStageFlops(stage.expr, stage_input_dims, stage.outputs, stage.logical_node_multiplicities),
    };
}

LogicalWorkCount detail::fusedStageLogicalWorkForTests(
    const PhysicalExecutionStage& stage,
    const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    if (stage.kind != PhysicalExecutionStage::Kind::FusedKernel) {
        throw std::runtime_error("fusedStageLogicalWorkForTests requires a fused physical stage.");
    }
    return LogicalWorkCount{
        .floatingPointOperations =
            computeFusedStageFlops(stage.expr, stage_input_dims, stage.outputs, stage.logical_node_multiplicities),
        .bytes =
            computeFusedStageLogicalBytes(stage.expr, stage_input_dims, stage.outputs, stage.logical_node_multiplicities),
    };
}

LogicalWorkCount detail::dedicatedStageLogicalWorkForTests(
    const CompiledExecutionStage& stage,
    const std::vector<std::vector<uint64_t>>& stage_input_dims,
    const std::vector<std::optional<DataType>>& stage_input_dtypes) {
    if (stage.kind == CompiledExecutionStage::Kind::FusedKernel) {
        throw std::runtime_error("dedicatedStageLogicalWorkForTests requires a non-fused compiled stage.");
    }
    return LogicalWorkCount{
        .floatingPointOperations = computeLogicalStageFlops(stage, stage_input_dims),
        .bytes = computeDedicatedStageLogicalBytes(stage, stage_input_dims, stage_input_dtypes),
    };
}

static std::vector<uint64_t> resolveOutputDimsForStageOutput(const CompiledExecutionStage& stage,
                                                             size_t output_idx,
                                                             const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    if (output_idx >= stage.outputs.size()) {
        throw std::runtime_error("resolveOutputDimsForStageOutput output_idx out of range.");
    }

    switch (stage.kind) {
        case CompiledExecutionStage::Kind::Reduction: {
            if (!stage.reduction) {
                throw std::runtime_error("resolveOutputDimsForStageOutput reduction stage missing payload.");
            }
            if (stage_input_dims.empty()) {
                throw std::runtime_error("resolveOutputDimsForStageOutput reduction stage expected at least one input shape.");
            }

            const auto reduction_axes = resolveReductionAxesForInputRank(stage.reduction->reduction_axes, stage_input_dims[0].size());

            return StampedEquation::computeReductionOutputDims(stage_input_dims[0], reduction_axes, stage.reduction->squeeze_axes);
        }

        case CompiledExecutionStage::Kind::ArgMinMax: {
            if (!stage.arg_minmax) {
                throw std::runtime_error("resolveOutputDimsForStageOutput argmin/argmax stage missing payload.");
            }
            if (stage_input_dims.empty()) {
                throw std::runtime_error("resolveOutputDimsForStageOutput argmin/argmax stage expected at least one input shape.");
            }

            const auto reduction_axes = resolveReductionAxesForInputRank(stage.arg_minmax->reduction_axes, stage_input_dims[0].size());

            return StampedEquation::computeReductionOutputDims(stage_input_dims[0], reduction_axes, stage.arg_minmax->squeeze_axes);
        }

        case CompiledExecutionStage::Kind::SegmentedReduction: {
            if (!stage.segmented_reduction) {
                throw std::runtime_error("resolveOutputDimsForStageOutput segmented-reduction stage missing payload.");
            }
            if (stage_input_dims.size() != 2) {
                throw std::runtime_error("resolveOutputDimsForStageOutput segmented-reduction stage expected values and offsets shapes.");
            }
            if (stage_input_dims[0].empty() || stage_input_dims[1].size() != 1 || stage_input_dims[1][0] == 0) {
                throw std::runtime_error("resolveOutputDimsForStageOutput segmented-reduction requires values [N,D...] and non-empty rank-1 offsets.");
            }
            std::vector<uint64_t> output_dims = stage_input_dims[0];
            output_dims[0] = stage_input_dims[1][0] - 1;
            if (numelFromDims(stage_input_dims[0]) !=
                    checkedMulU64(stage_input_dims[0][0],
                                  stage.segmented_reduction->elements_per_value,
                                  "segmentedReductionInputNumel") ||
                numelFromDims(output_dims) !=
                    checkedMulU64(output_dims[0],
                                  stage.segmented_reduction->elements_per_value,
                                  "segmentedReductionOutputNumel")) {
                throw std::runtime_error("resolveOutputDimsForStageOutput segmented-reduction elements-per-value metadata mismatch.");
            }
            return output_dims;
        }

        case CompiledExecutionStage::Kind::SegmentedBroadcast: {
            if (!stage.segmented_broadcast) {
                throw std::runtime_error("resolveOutputDimsForStageOutput segmented-broadcast stage missing payload.");
            }
            if (stage_input_dims.size() != 2 || stage_input_dims[0].empty() || stage_input_dims[1].size() != 1) {
                throw std::runtime_error("resolveOutputDimsForStageOutput segmented-broadcast requires values [B,D...] and offsets [B+1].");
            }
            if (stage_input_dims[1][0] != stage_input_dims[0][0] + 1) {
                throw std::runtime_error("resolveOutputDimsForStageOutput segmented-broadcast offsets must have batch_size + 1 elements.");
            }
            std::vector<uint64_t> output_dims = stage_input_dims[0];
            output_dims[0] = stage.segmented_broadcast->max_output_values;
            if (numelFromDims(stage_input_dims[0]) !=
                    checkedMulU64(stage_input_dims[0][0],
                                  stage.segmented_broadcast->elements_per_value,
                                  "segmentedBroadcastInputNumel") ||
                numelFromDims(output_dims) !=
                    checkedMulU64(output_dims[0],
                                  stage.segmented_broadcast->elements_per_value,
                                  "segmentedBroadcastOutputNumel")) {
                throw std::runtime_error("resolveOutputDimsForStageOutput segmented-broadcast elements-per-value metadata mismatch.");
            }
            return output_dims;
        }

        case CompiledExecutionStage::Kind::RaggedConv1dCausal: {
            if (!stage.ragged_conv1d_causal) {
                throw std::runtime_error("resolveOutputDimsForStageOutput ragged Conv1D stage missing payload.");
            }
            if (stage_input_dims.size() != 3) {
                throw std::runtime_error("resolveOutputDimsForStageOutput ragged Conv1D requires values, filter, and offsets.");
            }
            const auto& conv = *stage.ragged_conv1d_causal;
            if (conv.groups == 0 || conv.input_channels % conv.groups != 0 || conv.output_channels % conv.groups != 0) {
                throw std::runtime_error(
                    "resolveOutputDimsForStageOutput ragged Conv1D has invalid grouped channel metadata.");
            }
            const uint64_t input_channels_per_group = conv.input_channels / conv.groups;
            if (stage_input_dims[0] != std::vector<uint64_t>({conv.max_active_values, conv.input_channels}) ||
                stage_input_dims[1] !=
                    std::vector<uint64_t>({conv.output_channels, input_channels_per_group, conv.kernel_width}) ||
                stage_input_dims[2] != std::vector<uint64_t>({conv.batch_size + 1})) {
                throw std::runtime_error("resolveOutputDimsForStageOutput ragged Conv1D input shapes do not match logical metadata.");
            }
            return {conv.max_active_values, conv.output_channels};
        }

        case CompiledExecutionStage::Kind::RaggedConv1dCausalBackwardData: {
            if (!stage.ragged_conv1d_causal_backward_data || stage_input_dims.size() != 3) {
                throw std::runtime_error(
                    "resolveOutputDimsForStageOutput ragged Conv1D backward-data requires filter, grad_output, and offsets.");
            }
            const auto& conv = *stage.ragged_conv1d_causal_backward_data;
            const uint64_t input_channels_per_group = conv.input_channels / conv.groups;
            if (stage_input_dims[0] !=
                    std::vector<uint64_t>({conv.output_channels, input_channels_per_group, conv.kernel_width}) ||
                stage_input_dims[1] != std::vector<uint64_t>({conv.max_active_values, conv.output_channels}) ||
                stage_input_dims[2] != std::vector<uint64_t>({conv.batch_size + 1})) {
                throw std::runtime_error(
                    "resolveOutputDimsForStageOutput ragged Conv1D backward-data input shapes do not match logical metadata.");
            }
            return {conv.max_active_values, conv.input_channels};
        }

        case CompiledExecutionStage::Kind::RaggedConv1dCausalBackwardFilter: {
            if (!stage.ragged_conv1d_causal_backward_filter || stage_input_dims.size() != 3) {
                throw std::runtime_error(
                    "resolveOutputDimsForStageOutput ragged Conv1D backward-filter requires input, grad_output, and offsets.");
            }
            const auto& conv = *stage.ragged_conv1d_causal_backward_filter;
            if (stage_input_dims[0] != std::vector<uint64_t>({conv.max_active_values, conv.input_channels}) ||
                stage_input_dims[1] != std::vector<uint64_t>({conv.max_active_values, conv.output_channels}) ||
                stage_input_dims[2] != std::vector<uint64_t>({conv.batch_size + 1})) {
                throw std::runtime_error(
                    "resolveOutputDimsForStageOutput ragged Conv1D backward-filter input shapes do not match logical metadata.");
            }
            return {conv.output_channels, conv.input_channels / conv.groups, conv.kernel_width};
        }

        case CompiledExecutionStage::Kind::Scan: {
            if (stage_input_dims.empty()) {
                throw std::runtime_error("resolveOutputDimsForStageOutput scan stage expected one input shape.");
            }
            return stage_input_dims[0];
        }

        case CompiledExecutionStage::Kind::Softmax: {
            if (stage_input_dims.empty()) {
                throw std::runtime_error("resolveOutputDimsForStageOutput softmax stage expected one input shape.");
            }
            return stage_input_dims[0];
        }

        case CompiledExecutionStage::Kind::RmsNorm: {
            if (!stage.rms_norm) {
                throw std::runtime_error("resolveOutputDimsForStageOutput RMSNorm stage missing payload.");
            }
            const size_t expected_rms_norm_inputs = stage.rms_norm->ragged_offsets_input_slot == UINT32_MAX ? 2u : 3u;
            if (stage_input_dims.size() != expected_rms_norm_inputs) {
                throw std::runtime_error("resolveOutputDimsForStageOutput RMSNorm stage input count does not match its compiled row-partition binding.");
            }
            return inferRmsNormOutputDims(*stage.rms_norm, stage_input_dims[0], stage_input_dims[1]);
        }

        case CompiledExecutionStage::Kind::DirectConv1d: {
            if (!stage.direct_conv1d || stage_input_dims.size() < 2) {
                throw std::runtime_error("resolveOutputDimsForStageOutput DirectConv1d stage missing payload or inputs.");
            }
            return stage.direct_conv1d->outputDims(stage_input_dims[0], stage_input_dims[1]);
        }

        case CompiledExecutionStage::Kind::DirectConv1dBackward: {
            if (!stage.direct_conv1d_backward || stage.outputs[output_idx].local_node_idx >= stage.expr.nodes.size()) {
                throw std::runtime_error("resolveOutputDimsForStageOutput DirectConv1dBackward route missing.");
            }
            return stage.direct_conv1d_backward->outputDimsFor(stage.expr.nodes[stage.outputs[output_idx].local_node_idx].op,
                                                               stage_input_dims);
        }

        case CompiledExecutionStage::Kind::LayerNorm: {
            if (!stage.layer_norm) {
                throw std::runtime_error("resolveOutputDimsForStageOutput LayerNorm stage missing payload.");
            }
            const size_t expected_layer_norm_inputs = stage.layer_norm->ragged_offsets_input_slot == UINT32_MAX ? 3u : 4u;
            if (stage_input_dims.size() != expected_layer_norm_inputs) {
                throw std::runtime_error(
                    "resolveOutputDimsForStageOutput LayerNorm stage input count does not match its compiled row-partition binding.");
            }
            return inferLayerNormOutputDims(
                *stage.layer_norm, stage_input_dims[0], stage_input_dims[1], stage_input_dims[2]);
        }

        case CompiledExecutionStage::Kind::LayerNormBackward: {
            if (!stage.layer_norm_backward || output_idx >= stage.outputs.size() ||
                stage.outputs[output_idx].local_node_idx >= stage.expr.nodes.size()) {
                throw std::runtime_error("resolveOutputDimsForStageOutput LayerNorm backward route missing.");
            }
            return inferLayerNormBackwardOutputDims(*stage.layer_norm_backward, stage_input_dims,
                stage.expr.nodes[stage.outputs[output_idx].local_node_idx].op);
        }

        case CompiledExecutionStage::Kind::RmsNormBackward: {
            if (!stage.rms_norm_backward) {
                throw std::runtime_error("resolveOutputDimsForStageOutput RMSNorm-backward stage missing payload.");
            }
            if (output_idx >= stage.outputs.size() || stage.outputs[output_idx].local_node_idx >= stage.expr.nodes.size()) {
                throw std::runtime_error("resolveOutputDimsForStageOutput RMSNorm-backward output node index out of range.");
            }
            return inferRmsNormBackwardOutputDims(
                *stage.rms_norm_backward, stage_input_dims, stage.expr.nodes[stage.outputs[output_idx].local_node_idx].op);
        }

        case CompiledExecutionStage::Kind::EmbeddingLookup: {
            if (!stage.embedding_lookup) {
                throw std::runtime_error("resolveOutputDimsForStageOutput EmbeddingLookup stage missing payload.");
            }
            if (stage_input_dims.size() < 2) {
                throw std::runtime_error("resolveOutputDimsForStageOutput EmbeddingLookup stage expected at least indices and weights shapes.");
            }
            return inferEmbeddingLookupOutputDims(stage_input_dims[0], stage_input_dims[1]);
        }

        case CompiledExecutionStage::Kind::ReduceMinMaxBackward: {
            if (stage_input_dims.empty()) {
                throw std::runtime_error(
                    "resolveOutputDimsForStageOutput reduce-min/max-backward stage expected at least one input shape.");
            }
            return stage_input_dims[0];
        }

        case CompiledExecutionStage::Kind::ScanMinMaxBackward: {
            if (stage_input_dims.empty()) {
                throw std::runtime_error(
                    "resolveOutputDimsForStageOutput scan-min/max-backward stage expected at least one input shape.");
            }
            return stage_input_dims[0];
        }

        case CompiledExecutionStage::Kind::Matmul: {
            if (!stage.matmul) {
                throw std::runtime_error("resolveOutputDimsForStageOutput matmul stage missing payload.");
            }
            const std::vector<uint64_t> matrix_dims = resolveMatmulOutputDimsFromInputs(*stage.matmul, stage_input_dims);
            if (output_idx == 0) {
                return matrix_dims;
            }
            if (stage.matmul->bgrad_output_dtype.has_value()) {
                if (matrix_dims.size() != 2) {
                    throw std::runtime_error("Matmul bias-gradient output requires a rank-2 matrix output.");
                }
                return std::vector<uint64_t>{matrix_dims[1]};
            }
            throw std::runtime_error("Matmul stage requested secondary output but has no bias-gradient epilogue.");
        }

        case CompiledExecutionStage::Kind::InPlaceRope: {
            if (!stage.in_place_rope) {
                throw std::runtime_error("resolveOutputDimsForStageOutput in-place RoPE stage missing payload.");
            }
            if (output_idx >= stage.in_place_rope->tensors.size()) {
                throw std::runtime_error("resolveOutputDimsForStageOutput in-place RoPE output index out of range.");
            }
            return stage.in_place_rope->tensors[output_idx].logical_dims;
        }

        case CompiledExecutionStage::Kind::Attention: {
            if (!stage.attention) {
                throw std::runtime_error("resolveOutputDimsForStageOutput attention stage missing payload.");
            }
            return resolveAttentionOutputDimsFromInputs(*stage.attention, stage_input_dims);
        }

        case CompiledExecutionStage::Kind::AttentionBackward: {
            if (!stage.attention_backward) {
                throw std::runtime_error("resolveOutputDimsForStageOutput attention-backward stage missing payload.");
            }
            if (stage.outputs[output_idx].local_node_idx >= stage.expr.nodes.size()) {
                throw std::runtime_error("resolveOutputDimsForStageOutput attention-backward output node index out of range.");
            }
            return resolveAttentionBackwardOutputDimsFromInputs(
                *stage.attention_backward, stage_input_dims, stage.expr.nodes[stage.outputs[output_idx].local_node_idx].op);
        }

        case CompiledExecutionStage::Kind::Convolution: {
            if (!stage.convolution) {
                throw std::runtime_error("resolveOutputDimsForStageOutput convolution stage missing payload.");
            }
            return resolveConvolutionOutputDimsFromInputs(*stage.convolution, stage_input_dims);
        }

        case CompiledExecutionStage::Kind::ConvolutionBackward: {
            if (!stage.convolution_backward) {
                throw std::runtime_error("resolveOutputDimsForStageOutput convolution-backward stage missing payload.");
            }
            return resolveConvolutionBackwardOutputDimsFromInputs(*stage.convolution_backward, stage_input_dims);
        }

        case CompiledExecutionStage::Kind::CudaKernel: {
            if (!stage.cuda_kernel_expression) {
                throw std::runtime_error("resolveOutputDimsForStageOutput CUDA kernel stage missing expression spec.");
            }
            std::unordered_map<std::string, std::vector<uint64_t>> input_shapes;
            const auto& input_specs = stage.cuda_kernel_expression->inputs();
            if (input_specs.size() != stage_input_dims.size()) {
                throw std::runtime_error("resolveOutputDimsForStageOutput CUDA kernel input shape count mismatch.");
            }
            for (size_t i = 0; i < input_specs.size(); ++i) {
                input_shapes.emplace(input_specs[i].name, stage_input_dims[i]);
            }
            const std::vector<std::vector<uint64_t>> output_shapes =
                stage.cuda_kernel_expression->inferOutputShapesFromInputShapes(input_shapes);
            if (stage.outputs[output_idx].local_node_idx >= stage.expr.nodes.size()) {
                throw std::runtime_error("resolveOutputDimsForStageOutput CUDA kernel output node index out of range.");
            }
            const ExprNode& output_node = stage.expr.nodes[stage.outputs[output_idx].local_node_idx];
            if (output_node.cuda_kernel_output_index >= output_shapes.size()) {
                throw std::runtime_error("resolveOutputDimsForStageOutput CUDA kernel output spec index out of range.");
            }
            return output_shapes[output_node.cuda_kernel_output_index];
        }

        case CompiledExecutionStage::Kind::FusedKernel:
            break;
    }

    const uint32_t local_node_idx = stage.outputs[output_idx].local_node_idx;
    std::unordered_set<uint32_t> reachable_nodes;
    collectReachableLocalNodes(stage.expr, local_node_idx, reachable_nodes);

    const auto safe_infer_node_dims = [&]() {
        try {
            return inferFusedStageNodeDimsForReachable(stage.expr, stage_input_dims, reachable_nodes);
        } catch (const std::exception& e) {
            std::ostringstream oss;
            oss << "resolveOutputDimsForStageOutput failed"
                << " stage_kind=" << static_cast<int>(stage.kind) << " output_idx=" << output_idx
                << " output_name=" << stage.outputs[output_idx].name << " local_node_idx=" << local_node_idx << " error=" << e.what();
            throw std::runtime_error(oss.str());
        }
    };

    const auto node_dims = safe_infer_node_dims();

    if (local_node_idx >= node_dims.size()) {
        throw std::runtime_error("resolveOutputDimsForStageOutput local_node_idx out of range.");
    }

    std::vector<uint64_t> output_dims = node_dims[local_node_idx];
    if (stage.kind == CompiledExecutionStage::Kind::FusedKernel &&
        stage.outputs[output_idx].materialized_layout == MaterializedTensorLayout::Transposed) {
        if (output_dims.size() < 2) {
            throw std::runtime_error("Transposed fused materialization requires a rank >= 2 logical output.");
        }
        std::swap(output_dims[output_dims.size() - 2], output_dims[output_dims.size() - 1]);
    }
    return output_dims;
}

static std::vector<uint64_t> resolveOutputDimsForStageOutput(const CompiledExecutionStage& stage,
                                                             size_t output_idx,
                                                             const std::vector<RuntimeInputValue>& stage_inputs) {
    std::vector<std::vector<uint64_t>> stage_input_dims;
    stage_input_dims.reserve(stage_inputs.size());
    for (const RuntimeInputValue& input : stage_inputs) {
        stage_input_dims.push_back(runtimeInputDims(input));
    }
    return resolveOutputDimsForStageOutput(stage, output_idx, stage_input_dims);
}

static std::vector<uint64_t> logicalDimsForBroadcastComparison(const CompiledExecutionStage& stage,
                                                               size_t output_idx,
                                                               std::vector<uint64_t> physical_output_dims) {
    if (stage.outputs[output_idx].materialized_layout == MaterializedTensorLayout::Transposed) {
        if (physical_output_dims.size() < 2) {
            throw std::runtime_error("Transposed fused materialization requires a rank >= 2 output.");
        }
        std::swap(physical_output_dims[physical_output_dims.size() - 2], physical_output_dims[physical_output_dims.size() - 1]);
    }
    return physical_output_dims;
}

struct ResolvedBroadcastGroup {
    SpecializedBroadcastGroup specialized;
};

static bool expressionHasIndexAwareOps(const PhysicalExpression& expr) {
    return std::any_of(expr.nodes.begin(), expr.nodes.end(), [](const ExprNode& node) {
        return node.op == ExprOp::ROPE || node.op == ExprOp::TRANSPOSE || node.op == ExprOp::TAKE_ALONG_AXIS;
    });
}

static bool stageHasShapeOnlyOps(const CompiledExecutionStage& stage) {
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel) {
        return false;
    }
    for (const ExprNode& node : stage.expr.nodes) {
        if (node.op == ExprOp::RESHAPE || node.op == ExprOp::STRIDED_VIEW || node.op == ExprOp::UNSQUEEZE || node.op == ExprOp::SQUEEZE) {
            return true;
        }
    }
    return false;
}
static TensorPlacement pickStageOutputPlacement(const std::vector<RuntimeInputValue>& stage_inputs,
                                                const std::unordered_map<uint32_t, RuntimeInputValue>& available_values) {
    for (const RuntimeInputValue& input : stage_inputs) {
        std::optional<TensorPlacement> placement = runtimeInputPlacementOrNull(input);
        if (placement.has_value()) {
            return placement.value();
        }
    }
    if (!available_values.empty()) {
        for (const auto& [value_id, value] : available_values) {
            (void)value_id;
            std::optional<TensorPlacement> placement = runtimeInputPlacementOrNull(value);
            if (placement.has_value()) {
                return placement.value();
            }
        }
    }
    throw std::runtime_error("Unable to infer output placement for fused stage with no available tensors.");
}

static void mergeEffectiveInputDimsMaps(std::unordered_map<uint32_t, std::set<std::vector<uint64_t>>>& dst,
                                        const std::unordered_map<uint32_t, std::set<std::vector<uint64_t>>>& src) {
    for (const auto& [slot, dims_set] : src) {
        auto& out = dst[slot];
        out.insert(dims_set.begin(), dims_set.end());
    }
}

static std::unordered_map<std::string, std::vector<uint64_t>> defaultBackwardRequestedOutputShapes(
    const std::optional<BackwardEquationConfig>& backward_config,
    const std::vector<NamedInput>& root_inputs,
    const std::unordered_map<uint32_t, RuntimeInputValue>& root_values,
    const std::unordered_map<std::string, std::vector<uint64_t>>& requested_output_shapes) {
    std::unordered_map<std::string, std::vector<uint64_t>> effective = requested_output_shapes;

    if (!backward_config.has_value()) {
        return effective;
    }

    std::unordered_map<std::string, uint32_t> root_slot_by_name;
    root_slot_by_name.reserve(root_inputs.size());
    for (const NamedInput& input : root_inputs) {
        root_slot_by_name.emplace(input.name, input.slot);
    }

    for (const std::string& wrt_name : backward_config->wrt_names) {
        const std::string output_name = wrt_name + "_grad";
        if (effective.contains(output_name)) {
            continue;
        }

        auto slot_it = root_slot_by_name.find(wrt_name);
        if (slot_it == root_slot_by_name.end()) {
            continue;
        }

        auto value_it = root_values.find(slot_it->second);
        if (value_it == root_values.end()) {
            continue;
        }

        effective.emplace(output_name, runtimeInputDims(value_it->second));
    }

    return effective;
}

static std::vector<uint64_t> mapEffectiveDimsThroughDenseReshapeAlias(const std::vector<uint64_t>& source_dims,
                                                                             const std::vector<uint64_t>& target_dims,
                                                                             const std::vector<uint64_t>& effective_source_dims) {
    if (effective_source_dims == source_dims) {
        return target_dims;
    }

    if (effective_source_dims.size() > source_dims.size()) {
        std::ostringstream oss;
        oss << "Cannot map broadcast shape through dense reshape alias: effective rank exceeds source rank. "
            << "source_dims=" << dimsToString(source_dims) << ", effective_dims=" << dimsToString(effective_source_dims)
            << ", target_dims=" << dimsToString(target_dims);
        throw std::runtime_error(oss.str());
    }

    std::vector<uint64_t> padded_effective_source_dims(source_dims.size(), 1ULL);
    std::copy(effective_source_dims.begin(),
              effective_source_dims.end(),
              padded_effective_source_dims.begin() +
                  static_cast<std::ptrdiff_t>(source_dims.size() - effective_source_dims.size()));
    for (size_t axis = 0; axis < source_dims.size(); ++axis) {
        const uint64_t effective_dim = padded_effective_source_dims[axis];
        if (effective_dim != 1ULL && effective_dim != source_dims[axis]) {
            std::ostringstream oss;
            oss << "Cannot map non-broadcast-compatible effective shape through dense reshape alias. "
                << "source_dims=" << dimsToString(source_dims) << ", effective_dims=" << dimsToString(effective_source_dims)
                << ", padded_effective_dims=" << dimsToString(padded_effective_source_dims)
                << ", target_dims=" << dimsToString(target_dims);
            throw std::runtime_error(oss.str());
        }
    }

    if (computeDimsNumel(source_dims) != computeDimsNumel(target_dims)) {
        std::ostringstream oss;
        oss << "Cannot map broadcast shape through dense reshape alias with mismatched element counts. "
            << "source_dims=" << dimsToString(source_dims) << ", target_dims=" << dimsToString(target_dims);
        throw std::runtime_error(oss.str());
    }

    std::vector<uint64_t> mapped;
    mapped.reserve(target_dims.size());

    size_t src_begin = 0;
    size_t dst_begin = 0;
    while (src_begin < source_dims.size() || dst_begin < target_dims.size()) {
        if (src_begin >= source_dims.size() || dst_begin >= target_dims.size()) {
            std::ostringstream oss;
            oss << "Cannot map broadcast shape through dense reshape alias with unmatched axes. "
                << "source_dims=" << dimsToString(source_dims) << ", effective_dims=" << dimsToString(effective_source_dims)
                << ", target_dims=" << dimsToString(target_dims);
            throw std::runtime_error(oss.str());
        }

        uint64_t src_product = source_dims[src_begin];
        uint64_t dst_product = target_dims[dst_begin];
        size_t src_end = src_begin + 1;
        size_t dst_end = dst_begin + 1;

        while (src_product != dst_product) {
            if (src_product < dst_product) {
                if (src_end >= source_dims.size()) {
                    break;
                }
                if (src_product > std::numeric_limits<uint64_t>::max() / source_dims[src_end]) {
                    throw std::runtime_error("Source reshape partition product overflows uint64_t.");
                }
                src_product *= source_dims[src_end++];
            } else {
                if (dst_end >= target_dims.size()) {
                    break;
                }
                if (dst_product > std::numeric_limits<uint64_t>::max() / target_dims[dst_end]) {
                    throw std::runtime_error("Target reshape partition product overflows uint64_t.");
                }
                dst_product *= target_dims[dst_end++];
            }
        }

        if (src_product != dst_product) {
            std::ostringstream oss;
            oss << "Cannot partition dense reshape alias axes. source_dims=" << dimsToString(source_dims)
                << ", effective_dims=" << dimsToString(effective_source_dims) << ", target_dims=" << dimsToString(target_dims);
            throw std::runtime_error(oss.str());
        }

        bool source_chunk_is_full = true;
        bool source_chunk_is_scalar_broadcast = true;
        for (size_t axis = src_begin; axis < src_end; ++axis) {
            if (padded_effective_source_dims[axis] != source_dims[axis]) {
                source_chunk_is_full = false;
            }
            if (padded_effective_source_dims[axis] != 1ULL) {
                source_chunk_is_scalar_broadcast = false;
            }
        }

        if (source_chunk_is_full) {
            mapped.insert(mapped.end(), target_dims.begin() + static_cast<std::ptrdiff_t>(dst_begin),
                          target_dims.begin() + static_cast<std::ptrdiff_t>(dst_end));
        } else if (source_chunk_is_scalar_broadcast) {
            mapped.insert(mapped.end(), dst_end - dst_begin, 1ULL);
        } else if ((src_end - src_begin) == (dst_end - dst_begin)) {
            bool axes_match = true;
            for (size_t src_axis = src_begin, dst_axis = dst_begin; src_axis < src_end; ++src_axis, ++dst_axis) {
                if (source_dims[src_axis] != target_dims[dst_axis]) {
                    axes_match = false;
                    break;
                }
            }
            if (axes_match) {
                mapped.insert(mapped.end(), padded_effective_source_dims.begin() + static_cast<std::ptrdiff_t>(src_begin),
                              padded_effective_source_dims.begin() + static_cast<std::ptrdiff_t>(src_end));
            } else {
                std::ostringstream oss;
                oss << "Cannot represent partial broadcast through dense reshape alias. source_dims=" << dimsToString(source_dims)
                    << ", effective_dims=" << dimsToString(effective_source_dims) << ", target_dims=" << dimsToString(target_dims);
                throw std::runtime_error(oss.str());
            }
        } else {
            std::ostringstream oss;
            oss << "Cannot represent partial broadcast through dense reshape alias. source_dims=" << dimsToString(source_dims)
                << ", effective_dims=" << dimsToString(effective_source_dims) << ", target_dims=" << dimsToString(target_dims);
            throw std::runtime_error(oss.str());
        }

        src_begin = src_end;
        dst_begin = dst_end;
    }

    if (mapped.size() != target_dims.size()) {
        throw std::runtime_error("Dense reshape broadcast mapping produced wrong rank.");
    }
    return mapped;
}

static std::unordered_map<uint32_t, std::set<std::vector<uint64_t>>> collectEffectiveInputDimsForNode(
    const PhysicalExpression& expr, const std::vector<std::vector<uint64_t>>& node_dims, uint32_t node_idx) {
    if (node_idx >= expr.nodes.size() || node_idx >= node_dims.size()) {
        throw std::runtime_error("collectEffectiveInputDimsForNode node index out of range.");
    }

    const ExprNode& node = expr.nodes[node_idx];
    switch (node.op) {
        case ExprOp::INPUT: {
            return {{node.input_slot, {node_dims[node_idx]}}};
        }
        case ExprOp::RUNTIME_SCALAR:
        case ExprOp::TENSOR_RUNTIME_SCALAR:
        case ExprOp::SCALAR_FP:
            return {};
        case ExprOp::FILL:
            return {};
        case ExprOp::RAGGED_VALUEWISE_EXTENT:
            // Offsets are launch metadata, not a broadcast operand.
            return collectEffectiveInputDimsForNode(expr, node_dims, node.lhs);
        case ExprOp::TRANSPOSE: {
            auto result = collectEffectiveInputDimsForNode(expr, node_dims, node.lhs);
            // A non-terminal transpose is evaluated by the index-aware fused emitter.
            // For broadcast grouping, treat the child tensor inputs as if they are
            // consumed in the transposed node's output domain. The emitter itself
            // remaps the final output index back to the pre-transpose source index
            // before loading those inputs.
            for (auto& [slot, dims_set] : result) {
                dims_set.clear();
                dims_set.insert(node_dims[node_idx]);
            }
            return result;
        }
        case ExprOp::STRIDED_VIEW_BACKWARD: {
            auto result = collectEffectiveInputDimsForNode(expr, node_dims, node.lhs);
            // strided_view_backward is an index-aware gather from the view-gradient input
            // into the source-gradient output domain. The input tensor's physical rank
            // (the view's rank) is not broadcast against the output tensor rank (the
            // source's rank, e.g. a [B,S,H,D] view of a [B*S,W] source). Treat the referenced input as
            // effectively consumed in the output domain so broadcast planning keeps this
            // as a flat fused kernel instead of trying to build invalid rank-4 -> rank-2
            // broadcast strides.
            for (auto& [slot, dims_set] : result) {
                dims_set.clear();
                dims_set.insert(node_dims[node_idx]);
            }
            return result;
        }
        case ExprOp::RESHAPE: {
            auto result = collectEffectiveInputDimsForNode(expr, node_dims, node.lhs);
            for (auto& [slot, dims_set] : result) {
                std::set<std::vector<uint64_t>> mapped_dims;
                for (const auto& dims : dims_set) {
                    mapped_dims.insert(mapEffectiveDimsThroughDenseReshapeAlias(node_dims[node.lhs], node_dims[node_idx], dims));
                }
                dims_set = std::move(mapped_dims);
            }
            return result;
        }
        case ExprOp::STRIDED_VIEW:
        case ExprOp::UNSQUEEZE:
        case ExprOp::SQUEEZE: {
            auto result = collectEffectiveInputDimsForNode(expr, node_dims, node.lhs);
            for (auto& [slot, dims_set] : result) {
                dims_set.clear();
                dims_set.insert(node_dims[node_idx]);
            }
            return result;
        }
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
        case ExprOp::DIGAMMA:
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
        case ExprOp::LOGICAL_NOT:
        case ExprOp::CAST:
        case ExprOp::BROADCAST_TO:
        case ExprOp::REDUCE_SUM:
        case ExprOp::REDUCE_PROD:
        case ExprOp::REDUCE_MIN:
        case ExprOp::REDUCE_MAX:
        case ExprOp::REDUCE_ARGMIN:
        case ExprOp::REDUCE_ARGMAX:
        case ExprOp::REDUCE_AVG:
        case ExprOp::REDUCE_NORM1:
        case ExprOp::REDUCE_NORM2:
        case ExprOp::REDUCE_SUM_SQUARES:
            return collectEffectiveInputDimsForNode(expr, node_dims, node.lhs);
        case ExprOp::ROPE: {
            auto result = collectEffectiveInputDimsForNode(expr, node_dims, node.lhs);
            if (node.rope_effective_sequence_length_node != UINT32_MAX) {
                auto metadata =
                    collectEffectiveInputDimsForNode(expr, node_dims, node.rope_effective_sequence_length_node);
                mergeEffectiveInputDimsMaps(result, metadata);
            }
            if (node.rope_position_ids_node != UINT32_MAX) {
                auto metadata = collectEffectiveInputDimsForNode(expr, node_dims, node.rope_position_ids_node);
                mergeEffectiveInputDimsMaps(result, metadata);
            }
            return result;
        }
        case ExprOp::TAKE_ALONG_AXIS: {
            auto lhs_map = collectEffectiveInputDimsForNode(expr, node_dims, node.lhs);
            auto rhs_map = collectEffectiveInputDimsForNode(expr, node_dims, node.rhs);
            // take_along_axis is an index-aware gather. Both the values tensor
            // and the indices tensor are consumed in the gathered output domain
            // rather than in the values input's physical shape; otherwise
            // broadcast grouping tries to compare the pre-gather values shape
            // against the output/indices shape and rejects valid gathers.
            for (auto& [slot, dims_set] : lhs_map) {
                dims_set.clear();
                dims_set.insert(node_dims[node_idx]);
            }
            for (auto& [slot, dims_set] : rhs_map) {
                dims_set.clear();
                dims_set.insert(node_dims[node_idx]);
            }
            mergeEffectiveInputDimsMaps(lhs_map, rhs_map);
            return lhs_map;
        }
        case ExprOp::ADD:
        case ExprOp::SUB:
        case ExprOp::MUL:
        case ExprOp::DIV:
        case ExprOp::POW:
        case ExprOp::MIN:
        case ExprOp::MAX:
        case ExprOp::MIN_GRAD_LEFT:
        case ExprOp::MIN_GRAD_RIGHT:
        case ExprOp::MAX_GRAD_LEFT:
        case ExprOp::STOCHASTIC_ROUND_BF16:
        case ExprOp::STOCHASTIC_ROUND_FP16:
        case ExprOp::STOCHASTIC_ROUND_FP8_E4M3:
        case ExprOp::STOCHASTIC_ROUND_FP8_E5M2:
        case ExprOp::MAX_GRAD_RIGHT:
        case ExprOp::EQUAL:
        case ExprOp::NOT_EQUAL:
        case ExprOp::LESS:
        case ExprOp::LESS_EQUAL:
        case ExprOp::GREATER:
        case ExprOp::GREATER_EQUAL:
        case ExprOp::LOGICAL_AND:
        case ExprOp::LOGICAL_OR: {
            auto lhs_map = collectEffectiveInputDimsForNode(expr, node_dims, node.lhs);
            auto rhs_map = collectEffectiveInputDimsForNode(expr, node_dims, node.rhs);
            mergeEffectiveInputDimsMaps(lhs_map, rhs_map);
            return lhs_map;
        }
        case ExprOp::DROPOUT:
        case ExprOp::WHERE: {
            auto cond_map = collectEffectiveInputDimsForNode(expr, node_dims, node.lhs);
            auto true_map = collectEffectiveInputDimsForNode(expr, node_dims, node.rhs);
            auto false_map = collectEffectiveInputDimsForNode(expr, node_dims, node.aux);
            mergeEffectiveInputDimsMaps(cond_map, true_map);
            mergeEffectiveInputDimsMaps(cond_map, false_map);
            return cond_map;
        }
        default:
            throw std::runtime_error("collectEffectiveInputDimsForNode encountered unknown ExprOp.");
    }
}

static bool fusedStageRequiresBroadcastLaunch(const CompiledExecutionStage& stage,
                                              const std::vector<RuntimeInputValue>& stage_inputs,
                                              const std::unordered_map<std::string, std::vector<uint64_t>>& requested_output_shapes,
                                              bool trust_requested_output_shapes,
                                              std::vector<uint64_t>& resolved_output_dims) {
    resolved_output_dims.clear();

    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel) {
        return false;
    }

    if (expressionHasIndexAwareOps(stage.expr)) {
        if (!stage.outputs.empty()) {
            resolved_output_dims = resolveOutputDimsForStageOutput(stage, 0, stage_inputs);
        }
        return true;
    }

    if (stageHasShapeOnlyOps(stage)) {
        if (!stage.outputs.empty()) {
            resolved_output_dims = resolveOutputDimsForStageOutput(stage, 0, stage_inputs);
        }
        return true;
    }

    if (stage_inputs.empty()) {
        if (!stage.outputs.empty()) {
            resolved_output_dims = resolveOutputDimsForStageOutput(stage, 0, stage_inputs);
            auto requested_it = requested_output_shapes.find(stage.outputs[0].name);
            if (requested_it != requested_output_shapes.end() && !requested_it->second.empty()) {
                resolved_output_dims = requested_it->second;
            }
        }
        return false;
    }

    const bool requires_strided_view_broadcast = anyRuntimeInputIsNonDenseTensorView(stage_inputs);

    bool have_common_output_dims = false;
    std::vector<uint64_t> common_output_dims;
    for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
        std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, output_idx, stage_inputs);
        auto requested_it = requested_output_shapes.find(stage.outputs[output_idx].name);
        if (requested_it != requested_output_shapes.end() && !requested_it->second.empty()) {
            if (!trust_requested_output_shapes) {
                verifyRequestedOutputLayout(requested_it->second, output_dims);
            }
            output_dims = requested_it->second;
        }

        output_dims = logicalDimsForBroadcastComparison(stage, output_idx, std::move(output_dims));

        if (!have_common_output_dims) {
            common_output_dims = output_dims;
            have_common_output_dims = true;
        } else if (output_dims != common_output_dims) {
            return true;
        }
    }

    std::vector<std::vector<uint64_t>> stage_input_dims;
    stage_input_dims.reserve(stage_inputs.size());
    for (const RuntimeInputValue& input : stage_inputs) {
        stage_input_dims.push_back(runtimeInputDims(input));
    }

    std::unordered_map<uint32_t, std::set<std::vector<uint64_t>>> effective_dims_by_slot;
    for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
        std::unordered_set<uint32_t> reachable_nodes;
        collectReachableLocalNodes(stage.expr, stage.outputs[output_idx].local_node_idx, reachable_nodes);

        const auto node_dims = inferFusedStageNodeDimsForReachable(stage.expr, stage_input_dims, reachable_nodes);

        auto per_output = collectEffectiveInputDimsForNode(stage.expr, node_dims, stage.outputs[output_idx].local_node_idx);
        mergeEffectiveInputDimsMaps(effective_dims_by_slot, per_output);
    }

    bool requires_broadcast = false;
    for (const auto& [slot, dims_set] : effective_dims_by_slot) {
        for (const auto& dims : dims_set) {
            if (dims.empty()) {
                continue;
            }
            if (dims != common_output_dims) {
                requires_broadcast = true;
                break;
            }
        }
        if (requires_broadcast) {
            break;
        }
    }

    if (have_common_output_dims) {
        resolved_output_dims = common_output_dims;
    }

    return requires_broadcast || requires_strided_view_broadcast;
}

static std::vector<uint64_t> computeInputPackedStridesForBroadcast(const std::vector<uint64_t>& input_dims,
                                                                   const std::vector<uint64_t>& output_dims) {
    if (input_dims.size() > output_dims.size()) {
        throw std::runtime_error("Input rank exceeds broadcast output rank.");
    }

    const size_t rank = output_dims.size();

    std::vector<uint64_t> padded_dims(rank, 1ULL);
    std::copy(input_dims.begin(), input_dims.end(), padded_dims.begin() + (rank - input_dims.size()));

    std::vector<uint64_t> packed_strides(rank, 1ULL);
    if (rank > 0) {
        packed_strides[rank - 1] = 1ULL;
        for (int64_t i = static_cast<int64_t>(rank) - 2; i >= 0; --i) {
            packed_strides[static_cast<size_t>(i)] = packed_strides[static_cast<size_t>(i) + 1] * padded_dims[static_cast<size_t>(i) + 1];
        }
    }

    std::vector<uint64_t> result(rank, 0ULL);
    for (size_t axis = 0; axis < rank; ++axis) {
        const uint64_t in_dim = padded_dims[axis];
        const uint64_t out_dim = output_dims[axis];

        if (in_dim == out_dim) {
            result[axis] = packed_strides[axis];
        } else if (in_dim == 1ULL) {
            result[axis] = 0ULL;
        } else {
            std::ostringstream oss;
            oss << "Input dimensions are not broadcast-compatible with output dimensions. "
                << "axis=" << axis << ", input_dims=" << dimsToString(input_dims) << ", padded_input_dims=" << dimsToString(padded_dims)
                << ", output_dims=" << dimsToString(output_dims) << ", conflicting_in_dim=" << in_dim
                << ", conflicting_out_dim=" << out_dim;
            throw std::runtime_error(oss.str());
        }
    }

    return result;
}

static std::vector<uint64_t> computeInputStridesForBroadcastFromVisibleLayout(
    const std::vector<uint64_t>& visible_dims,
    const std::vector<uint64_t>& visible_strides,
    const std::vector<uint64_t>& output_dims) {
    if (visible_dims.size() != visible_strides.size()) {
        throw std::runtime_error("Visible tensor dimensions and strides must have the same rank.");
    }
    if (visible_dims.size() > output_dims.size()) {
        throw std::runtime_error("Input rank exceeds broadcast output rank.");
    }

    const size_t rank = output_dims.size();

    std::vector<uint64_t> padded_dims(rank, 1ULL);
    std::vector<uint64_t> padded_strides(rank, 0ULL);
    const size_t axis_offset = rank - visible_dims.size();
    for (size_t i = 0; i < visible_dims.size(); ++i) {
        padded_dims[axis_offset + i] = visible_dims[i];
        padded_strides[axis_offset + i] = visible_strides[i];
    }

    std::vector<uint64_t> result(rank, 0ULL);
    for (size_t axis = 0; axis < rank; ++axis) {
        const uint64_t in_dim = padded_dims[axis];
        const uint64_t out_dim = output_dims[axis];

        if (in_dim == out_dim) {
            result[axis] = padded_strides[axis];
        } else if (in_dim == 1ULL) {
            result[axis] = 0ULL;
        } else {
            std::ostringstream oss;
            oss << "Input dimensions are not broadcast-compatible with output dimensions. "
                << "axis=" << axis << ", input_dims=" << dimsToString(visible_dims)
                << ", padded_input_dims=" << dimsToString(padded_dims) << ", output_dims=" << dimsToString(output_dims)
                << ", conflicting_in_dim=" << in_dim << ", conflicting_out_dim=" << out_dim;
            throw std::runtime_error(oss.str());
        }
    }

    return result;
}

static std::vector<uint64_t> mapNonDenseVisibleStridesThroughSingletonShapeChange(
    const std::vector<uint64_t>& visible_dims,
    const std::vector<uint64_t>& visible_strides,
    const std::vector<uint64_t>& effective_dims) {
    if (visible_dims.size() != visible_strides.size()) {
        throw std::runtime_error("Visible tensor dimensions and strides must have the same rank.");
    }
    if (visible_dims == effective_dims) {
        return visible_strides;
    }

    // UNSQUEEZE/SQUEEZE do not alter which storage element a non-singleton
    // logical coordinate names. Explicit RESHAPE retains Thor's stricter dense-alias
    // contract and is validated separately before fused broadcast planning.
    // Preserve the visible stride for every
    // non-singleton axis and give inserted singleton axes stride zero.
    //
    // More general reshapes of a non-dense view are intentionally rejected:
    // flattening/splitting non-singleton axes requires proving affine layout
    // compatibility, which is a different operation from singleton-axis
    // shape changes and must not silently assume packed storage.
    std::vector<uint64_t> visible_non_singleton_dims;
    std::vector<uint64_t> visible_non_singleton_strides;
    visible_non_singleton_dims.reserve(visible_dims.size());
    visible_non_singleton_strides.reserve(visible_dims.size());
    for (size_t axis = 0; axis < visible_dims.size(); ++axis) {
        if (visible_dims[axis] != 1ULL) {
            visible_non_singleton_dims.push_back(visible_dims[axis]);
            visible_non_singleton_strides.push_back(visible_strides[axis]);
        }
    }

    std::vector<uint64_t> effective_non_singleton_dims;
    effective_non_singleton_dims.reserve(effective_dims.size());
    for (uint64_t dim : effective_dims) {
        if (dim != 1ULL) {
            effective_non_singleton_dims.push_back(dim);
        }
    }

    if (visible_non_singleton_dims.size() != effective_non_singleton_dims.size()) {
        std::ostringstream oss;
        oss << "Fused kernels can only consume a non-dense tensor view through shape changes that insert or remove singleton axes. "
            << "visible_dims=" << dimsToString(visible_dims) << ", effective_dims=" << dimsToString(effective_dims);
        throw std::runtime_error(oss.str());
    }
    for (size_t axis = 0; axis < visible_non_singleton_dims.size(); ++axis) {
        if (visible_non_singleton_dims[axis] != effective_non_singleton_dims[axis]) {
            std::ostringstream oss;
            oss << "Fused kernels can only consume a non-dense tensor view through shape changes that insert or remove singleton axes. "
                << "visible_dims=" << dimsToString(visible_dims) << ", effective_dims=" << dimsToString(effective_dims);
            throw std::runtime_error(oss.str());
        }
    }

    std::vector<uint64_t> effective_strides(effective_dims.size(), 0ULL);
    size_t non_singleton_axis = 0;
    for (size_t axis = 0; axis < effective_dims.size(); ++axis) {
        if (effective_dims[axis] == 1ULL) {
            continue;
        }
        effective_strides[axis] = visible_non_singleton_strides[non_singleton_axis++];
    }
    return effective_strides;
}

enum class RuntimeAliasLayoutKind : uint8_t {
    ComputedValue,
    DenseStorageAlias,
    NonDenseStorageAlias,
};

static bool dimensionsAndStridesAreDenseContiguous(const std::vector<uint64_t>& dims,
                                                    const std::vector<uint64_t>& strides) {
    if (dims.size() != strides.size()) {
        throw std::runtime_error("Tensor dimensions and strides must have the same rank.");
    }
    std::vector<uint64_t> dense_strides(dims.size(), 1ULL);
    if (!dims.empty()) {
        for (size_t axis = dims.size() - 1; axis > 0; --axis) {
            dense_strides[axis - 1] = dense_strides[axis] * dims[axis];
        }
    }
    return strides == dense_strides;
}

static RuntimeAliasLayoutKind runtimeAliasLayoutKindForNode(
    const PhysicalExpression& expr,
    const std::vector<std::vector<uint64_t>>& node_dims,
    uint32_t node_idx,
    const std::vector<RuntimeInputValue>& stage_inputs) {
    if (node_idx >= expr.nodes.size() || node_idx >= node_dims.size()) {
        throw std::runtime_error("Runtime alias-layout node index out of range.");
    }

    const ExprNode& node = expr.nodes[node_idx];
    switch (node.op) {
        case ExprOp::INPUT: {
            if (node.input_slot >= stage_inputs.size()) {
                throw std::runtime_error("Runtime alias-layout input slot out of range.");
            }
            return runtimeInputIsNonDenseTensorView(stage_inputs[node.input_slot])
                       ? RuntimeAliasLayoutKind::NonDenseStorageAlias
                       : RuntimeAliasLayoutKind::DenseStorageAlias;
        }
        case ExprOp::STRIDED_VIEW:
            if (node.view_dims.size() != node.view_strides.size()) {
                throw std::runtime_error("Strided-view alias dimensions and strides must have the same rank.");
            }
            return dimensionsAndStridesAreDenseContiguous(node.view_dims, node.view_strides)
                       ? RuntimeAliasLayoutKind::DenseStorageAlias
                       : RuntimeAliasLayoutKind::NonDenseStorageAlias;
        case ExprOp::UNSQUEEZE:
        case ExprOp::SQUEEZE:
            return runtimeAliasLayoutKindForNode(expr, node_dims, node.lhs, stage_inputs);
        case ExprOp::RESHAPE: {
            const RuntimeAliasLayoutKind source_kind =
                runtimeAliasLayoutKindForNode(expr, node_dims, node.lhs, stage_inputs);
            if (source_kind == RuntimeAliasLayoutKind::NonDenseStorageAlias) {
                return RuntimeAliasLayoutKind::NonDenseStorageAlias;
            }
            return source_kind == RuntimeAliasLayoutKind::ComputedValue
                       ? RuntimeAliasLayoutKind::ComputedValue
                       : RuntimeAliasLayoutKind::DenseStorageAlias;
        }
        default:
            // A real computation defines a new dense logical value. A reshape applied
            // to that value is not a storage alias of any non-dense runtime input.
            return RuntimeAliasLayoutKind::ComputedValue;
    }
}

static void validateDenseReshapeAliasSources(
    const PhysicalExpression& expr,
    const std::vector<std::vector<uint64_t>>& node_dims,
    const std::unordered_set<uint32_t>& reachable_nodes,
    const std::vector<RuntimeInputValue>& stage_inputs) {
    for (uint32_t node_idx : reachable_nodes) {
        if (node_idx >= expr.nodes.size()) {
            throw std::runtime_error("Reachable fused node index out of range while validating reshape aliases.");
        }
        const ExprNode& node = expr.nodes[node_idx];
        if (node.op != ExprOp::RESHAPE) {
            continue;
        }
        if (node.lhs == UINT32_MAX) {
            throw std::runtime_error("Expression reshape is missing its source node.");
        }
        if (runtimeAliasLayoutKindForNode(expr, node_dims, node.lhs, stage_inputs) ==
            RuntimeAliasLayoutKind::NonDenseStorageAlias) {
            throw std::runtime_error(
                "Runtime dense reshape alias cannot be applied to a non-dense tensor view; "
                "materialize the view or use an explicit strided/unsqueeze/squeeze alias.");
        }
    }
}

static std::vector<uint64_t> computeRuntimeInputStridesForBroadcast(const RuntimeInputValue& input,
                                                                    const std::vector<uint64_t>& effective_dims,
                                                                    const std::vector<uint64_t>& output_dims) {
    if (!runtimeInputIsNonDenseTensorView(input)) {
        return computeInputPackedStridesForBroadcast(effective_dims, output_dims);
    }

    const std::vector<uint64_t> effective_strides = mapNonDenseVisibleStridesThroughSingletonShapeChange(
        runtimeInputDims(input), runtimeInputStridesForShapeKey(input), effective_dims);
    return computeInputStridesForBroadcastFromVisibleLayout(effective_dims, effective_strides, output_dims);
}

static std::vector<ResolvedBroadcastGroup> buildResolvedBroadcastGroups(const CompiledExecutionStage& stage,
                                                                        const std::vector<RuntimeInputValue>& stage_inputs) {
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel) {
        throw std::runtime_error("buildResolvedBroadcastGroups expects a fused-kernel stage.");
    }
    if (stage_inputs.size() != stage.input_value_ids.size()) {
        throw std::runtime_error("buildResolvedBroadcastGroups stage input count mismatch.");
    }

    std::vector<std::vector<uint64_t>> stage_input_dims;
    stage_input_dims.reserve(stage_inputs.size());
    for (const RuntimeInputValue& input : stage_inputs) {
        stage_input_dims.push_back(runtimeInputDims(input));
    }

    std::map<std::vector<uint64_t>, std::vector<uint32_t>> outputs_by_dims;
    for (uint32_t out_idx = 0; out_idx < stage.outputs.size(); ++out_idx) {
        std::vector<uint64_t> physical_output_dims = resolveOutputDimsForStageOutput(stage, out_idx, stage_input_dims);
        std::vector<uint64_t> logical_output_dims = logicalDimsForBroadcastComparison(stage, out_idx, std::move(physical_output_dims));
        outputs_by_dims[logical_output_dims].push_back(out_idx);
    }

    auto effective_dims_maps_equal = [](const std::unordered_map<uint32_t, std::set<std::vector<uint64_t>>>& a,
                                        const std::unordered_map<uint32_t, std::set<std::vector<uint64_t>>>& b) {
        if (a.size() != b.size()) {
            return false;
        }

        for (const auto& [slot, dims_set_a] : a) {
            auto it = b.find(slot);
            if (it == b.end()) {
                return false;
            }
            if (dims_set_a != it->second) {
                return false;
            }
        }

        return true;
    };

    std::vector<ResolvedBroadcastGroup> groups;

    for (const auto& [output_dims, output_indices] : outputs_by_dims) {
        struct OutputInfo {
            uint32_t out_idx;
            std::vector<std::vector<uint64_t>> node_dims;
            std::unordered_map<uint32_t, std::set<std::vector<uint64_t>>> effective_dims_by_slot;
            std::unordered_set<uint32_t> used_slots_set;
            std::unordered_set<uint32_t> broadcast_offset_slots_set;
        };

        std::vector<OutputInfo> infos;
        infos.reserve(output_indices.size());

        for (uint32_t out_idx : output_indices) {
            std::unordered_set<uint32_t> reachable_nodes;
            collectReachableLocalNodes(stage.expr, stage.outputs[out_idx].local_node_idx, reachable_nodes);
            const auto node_dims = inferFusedStageNodeDimsForReachable(stage.expr, stage_input_dims, reachable_nodes);
            validateDenseReshapeAliasSources(stage.expr, node_dims, reachable_nodes, stage_inputs);

            OutputInfo info;
            info.out_idx = out_idx;
            info.node_dims = node_dims;
            collectReferencedLocalInputSlots(stage.expr, stage.outputs[out_idx].local_node_idx, info.used_slots_set);
            collectBroadcastOffsetLocalInputSlots(stage.expr, stage.outputs[out_idx].local_node_idx, info.broadcast_offset_slots_set);
            info.effective_dims_by_slot = collectEffectiveInputDimsForNode(stage.expr, node_dims, stage.outputs[out_idx].local_node_idx);

            infos.push_back(std::move(info));
        }

        std::vector<std::vector<uint32_t>> compatible_subgroups;
        std::vector<std::unordered_map<uint32_t, std::set<std::vector<uint64_t>>>> subgroup_effective_dims;
        std::vector<std::unordered_set<uint32_t>> subgroup_used_slots;
        std::vector<std::unordered_set<uint32_t>> subgroup_broadcast_offset_slots;

        for (const auto& info : infos) {
            bool placed = false;
            for (size_t group_i = 0; group_i < compatible_subgroups.size(); ++group_i) {
                if (effective_dims_maps_equal(subgroup_effective_dims[group_i], info.effective_dims_by_slot)) {
                    compatible_subgroups[group_i].push_back(info.out_idx);
                    subgroup_used_slots[group_i].insert(info.used_slots_set.begin(), info.used_slots_set.end());
                    subgroup_broadcast_offset_slots[group_i].insert(info.broadcast_offset_slots_set.begin(), info.broadcast_offset_slots_set.end());
                    placed = true;
                    break;
                }
            }

            if (!placed) {
                compatible_subgroups.push_back({info.out_idx});
                subgroup_effective_dims.push_back(info.effective_dims_by_slot);
                subgroup_used_slots.push_back(info.used_slots_set);
                subgroup_broadcast_offset_slots.push_back(info.broadcast_offset_slots_set);
            }
        }

        for (size_t subgroup_i = 0; subgroup_i < compatible_subgroups.size(); ++subgroup_i) {
            const auto& subgroup_output_indices = compatible_subgroups[subgroup_i];
            const auto& effective_dims_by_slot = subgroup_effective_dims[subgroup_i];
            const auto& used_slots_set = subgroup_used_slots[subgroup_i];
            const auto& broadcast_offset_slots_set = subgroup_broadcast_offset_slots[subgroup_i];

            std::vector<uint32_t> used_input_slots(used_slots_set.begin(), used_slots_set.end());
            std::sort(used_input_slots.begin(), used_input_slots.end());

            SpecializedBroadcastGroup specialized;
            specialized.output_indices = subgroup_output_indices;
            specialized.output_dims = output_dims;
            specialized.numel = product(output_dims);
            specialized.used_input_slots = used_input_slots;
            specialized.node_dims.assign(stage.expr.nodes.size(), {});
            for (const OutputInfo& info : infos) {
                if (std::find(subgroup_output_indices.begin(), subgroup_output_indices.end(), info.out_idx) == subgroup_output_indices.end()) {
                    continue;
                }
                for (size_t node_i = 0; node_i < info.node_dims.size(); ++node_i) {
                    if (info.node_dims[node_i].empty()) {
                        continue;
                    }
                    if (!specialized.node_dims[node_i].empty() && specialized.node_dims[node_i] != info.node_dims[node_i]) {
                        throw std::runtime_error("Broadcast group resolved conflicting local node dimensions for subgroup.");
                    }
                    specialized.node_dims[node_i] = info.node_dims[node_i];
                }
            }

            const std::vector<uint64_t> output_strides = computePackedOutputStrides(output_dims);
            const bool force_all_output_axes = expressionHasIndexAwareOps(stage.expr);

            std::vector<std::vector<uint64_t>> input_strides_by_used;
            input_strides_by_used.reserve(used_input_slots.size());
            specialized.used_input_broadcast_offset_required.reserve(used_input_slots.size());
            specialized.used_input_visible_dims.reserve(used_input_slots.size());
            specialized.used_input_visible_strides.reserve(used_input_slots.size());
            for (uint32_t slot : used_input_slots) {
                if (slot >= stage_inputs.size()) {
                    throw std::runtime_error("Broadcast group input slot out of range.");
                }

                const bool offset_required = broadcast_offset_slots_set.contains(slot);
                specialized.used_input_broadcast_offset_required.push_back(offset_required);
                specialized.used_input_visible_dims.push_back(runtimeInputDims(stage_inputs[slot]));
                specialized.used_input_visible_strides.push_back(runtimeInputStridesForShapeKey(stage_inputs[slot]));

                std::vector<uint64_t> effective_dims = runtimeInputDims(stage_inputs[slot]);
                auto dims_it = effective_dims_by_slot.find(slot);
                if (dims_it != effective_dims_by_slot.end()) {
                    if (dims_it->second.size() > 1) {
                        std::ostringstream oss;
                        oss << "Broadcast group input slot " << slot << " is used with multiple logical shapes in one fused stage. shapes=";
                        bool first = true;
                        for (const auto& dims : dims_it->second) {
                            if (!first) {
                                oss << ", ";
                            }
                            first = false;
                            oss << dimsToString(dims);
                        }
                        throw std::runtime_error(oss.str());
                    }
                    if (!dims_it->second.empty()) {
                        effective_dims = *dims_it->second.begin();
                    }
                }

                if (offset_required) {
                    input_strides_by_used.push_back(
                        computeRuntimeInputStridesForBroadcast(stage_inputs[slot], effective_dims, output_dims));
                } else {
                    input_strides_by_used.emplace_back(output_dims.size(), 0ULL);
                }
            }

            specialized.used_input_load_kinds.assign(used_input_slots.size(), SpecializedInputLoadKind::ScalarPack);
            if (!output_dims.empty() && (output_dims.back() % 2ULL) == 0ULL) {
                const size_t innermost_axis = output_dims.size() - 1ULL;
                for (size_t used_i = 0; used_i < used_input_slots.size(); ++used_i) {
                    // Pair-vector loads are safe when two adjacent output lanes map to two
                    // adjacent input scalars along the innermost logical axis. Requiring an
                    // even innermost output extent avoids pairs crossing a row boundary.
                    if (input_strides_by_used[used_i][innermost_axis] == 1ULL) {
                        specialized.used_input_load_kinds[used_i] = SpecializedInputLoadKind::NativeVector;
                    }
                }
            }

            for (size_t axis = 0; axis < output_dims.size(); ++axis) {
                if (!force_all_output_axes && output_dims[axis] == 1ULL) {
                    continue;
                }

                SpecializedBroadcastAxis axis_desc;
                axis_desc.dim = output_dims[axis];
                axis_desc.output_stride = output_strides[axis];
                axis_desc.input_strides.resize(used_input_slots.size(), 0ULL);

                bool any_nonzero = false;
                for (size_t used_i = 0; used_i < used_input_slots.size(); ++used_i) {
                    axis_desc.input_strides[used_i] = input_strides_by_used[used_i][axis];
                    if (axis_desc.input_strides[used_i] != 0ULL) {
                        any_nonzero = true;
                    }
                }

                if (any_nonzero || force_all_output_axes) {
                    specialized.active_axes.push_back(std::move(axis_desc));
                }
            }

            groups.push_back(ResolvedBroadcastGroup{std::move(specialized)});
        }
    }

    std::sort(groups.begin(), groups.end(), [](const ResolvedBroadcastGroup& a, const ResolvedBroadcastGroup& b) {
        return a.specialized.numel > b.specialized.numel;
    });

    return groups;
}

std::vector<std::string> FusedEquation::getOutputNames() const {
    std::vector<std::string> output_names;
    output_names.reserve(outputs_template.outputs.size());
    for (const NamedOutput& output : outputs_template.outputs) {
        output_names.push_back(output.name);
    }
    return output_names;
}

std::vector<std::string> FusedEquation::filterTensorInputNamesReachableFromOutputs(
    const std::vector<std::string>& input_names, const std::unordered_set<std::string>& output_names) const {
    if (output_names.empty() || input_names.empty()) {
        return {};
    }

    if (outputs_template.isConditional()) {
        // Parameter/input reachability is only an optimization for reducing the wrt set. A
        // conditional may use an input in only one runtime branch, so conservatively keep every
        // requested tensor input and let conditional autodiff emit an exact zero on branches where
        // it is unreachable. This also avoids treating the predicate as a differentiable path.
        std::vector<std::string> filtered;
        filtered.reserve(input_names.size());
        std::unordered_set<std::string> seen;
        for (const std::string& input_name : input_names) {
            if (!seen.insert(input_name).second) {
                throw std::runtime_error("FusedEquation reachability query received duplicate input name: " + input_name);
            }
            filtered.push_back(input_name);
        }
        return filtered;
    }

    if (!outputs_template.expr) {
        throw std::runtime_error("FusedEquation reachability query requires non-null PhysicalOutputs.expr.");
    }

    const PhysicalExpression& expr = *outputs_template.expr;

    std::unordered_map<std::string, uint32_t> output_node_by_name;
    output_node_by_name.reserve(outputs_template.outputs.size());
    for (const NamedOutput& output : outputs_template.outputs) {
        if (output.node_idx >= expr.nodes.size()) {
            throw std::runtime_error("FusedEquation reachability query found output node out of range: " + output.name);
        }
        output_node_by_name.emplace(output.name, output.node_idx);
    }

    std::vector<uint32_t> stack;
    stack.reserve(output_names.size());
    std::vector<bool> scheduled(expr.nodes.size(), false);
    for (const std::string& output_name : output_names) {
        auto output_it = output_node_by_name.find(output_name);
        if (output_it == output_node_by_name.end()) {
            throw std::runtime_error("FusedEquation reachability query requested unknown output: " + output_name);
        }
        if (!scheduled[output_it->second]) {
            scheduled[output_it->second] = true;
            stack.push_back(output_it->second);
        }
    }

    std::vector<bool> reaches_selected_output(expr.nodes.size(), false);
    auto push_child = [&](uint32_t child) {
        if (child == UINT32_MAX) {
            return;
        }
        if (child >= expr.nodes.size()) {
            throw std::runtime_error("FusedEquation reachability query found child node out of range.");
        }
        if (!scheduled[child]) {
            scheduled[child] = true;
            stack.push_back(child);
        }
    };

    while (!stack.empty()) {
        const uint32_t node_idx = stack.back();
        stack.pop_back();

        if (reaches_selected_output[node_idx]) {
            continue;
        }
        reaches_selected_output[node_idx] = true;

        const ExprNode& node = expr.nodes[node_idx];
        if (node.op == ExprOp::CUDA_KERNEL_OUTPUT) {
            for (uint32_t input_node : node.cuda_kernel_input_nodes) {
                push_child(input_node);
            }
        }
        push_child(node.lhs);
        push_child(node.rhs);
        push_child(node.aux);
        push_child(node.alpha_node);
        push_child(node.beta_node);
    }

    std::unordered_map<std::string, uint32_t> tensor_input_slot_by_name;
    tensor_input_slot_by_name.reserve(expr.inputs.size());
    for (const NamedInput& input : expr.inputs) {
        if (input.kind == NamedInput::Kind::Tensor) {
            tensor_input_slot_by_name.emplace(input.name, input.slot);
        }
    }

    std::vector<std::string> filtered;
    filtered.reserve(input_names.size());
    std::unordered_set<std::string> seen_inputs;
    for (const std::string& input_name : input_names) {
        if (!seen_inputs.insert(input_name).second) {
            throw std::runtime_error("FusedEquation reachability query received duplicate input name: " + input_name);
        }

        auto slot_it = tensor_input_slot_by_name.find(input_name);
        if (slot_it == tensor_input_slot_by_name.end()) {
            throw std::runtime_error("FusedEquation reachability query requested unknown tensor input: " + input_name);
        }

        const uint32_t slot = slot_it->second;
        bool reaches = false;
        for (uint32_t node_idx = 0; node_idx < expr.nodes.size(); ++node_idx) {
            const ExprNode& node = expr.nodes[node_idx];
            if (node.op == ExprOp::INPUT && node.input_slot == slot && reaches_selected_output[node_idx]) {
                reaches = true;
                break;
            }
        }

        if (reaches) {
            filtered.push_back(input_name);
        }
    }

    return filtered;
}

std::vector<uint64_t> FusedEquation::getOutputShape(const Tensor& input) const {
    if (outputs_template.outputs.size() != 1) {
        throw std::runtime_error(
            "FusedEquation::getOutputShape was called for an equation with multiple final outputs. "
            "Use getOutputShapes(...) instead.");
    }

    const auto tensor_inputs = externalRootTensorInputs(root_inputs, backward_config);
    if (tensor_inputs.size() != 1) {
        throw std::runtime_error("FusedEquation::getOutputShape was passed a single tensor input, but this equation requires " +
                                 std::to_string(tensor_inputs.size()) +
                                 " tensor inputs. Pass a dict of name -> Tensor to getOutputShape(...).");
    }

    std::unordered_map<std::string, Tensor> input_map = {
        {tensor_inputs[0]->name, input},
    };

    return getOutputShape(input_map);
}

std::vector<uint64_t> FusedEquation::getOutputShape(const std::unordered_map<std::string, Tensor>& inputs) const {
    if (outputs_template.outputs.size() != 1) {
        throw std::runtime_error(
            "FusedEquation::getOutputShape was called for an equation with multiple final outputs. "
            "Use getOutputShapes(...) instead.");
    }

    if (externalRootTensorInputCount(root_inputs, backward_config) != inputs.size()) {
        throw std::runtime_error("FusedEquation::getOutputShape was passed " + to_string(inputs.size()) +
                                 " tensor inputs, but this equation requires " +
                                 std::to_string(externalRootTensorInputCount(root_inputs, backward_config)) +
                                 " tensor inputs. Pass a dict of name -> Tensor to getOutputShape(...).");
    }

    std::unordered_map<std::string, std::vector<uint64_t>> output_shapes = getOutputShapes(inputs);
    THOR_THROW_IF_FALSE(output_shapes.size() == 1);
    return output_shapes.begin()->second;
}

std::unordered_map<std::string, std::vector<uint64_t>> FusedEquation::getOutputShapes(const Tensor& input) const {
    const auto tensor_inputs = externalRootTensorInputs(root_inputs, backward_config);
    if (tensor_inputs.size() != 1) {
        throw std::runtime_error("FusedEquation::getOutputShapes was passed a single tensor input, but this equation requires " +
                                 std::to_string(tensor_inputs.size()) +
                                 " tensor inputs. Pass a dict of name -> Tensor to getOutputShapes(...).");
    }

    std::unordered_map<std::string, Tensor> input_map = {
        {tensor_inputs[0]->name, input},
    };

    return getOutputShapes(input_map);
}

std::unordered_map<std::string, std::vector<uint64_t>> FusedEquation::getOutputShapes(
    const std::unordered_map<std::string, Tensor>& inputs) const {
    return getOutputShapes(inputs, {});
}

std::unordered_map<std::string, std::vector<uint64_t>> FusedEquation::getOutputShapes(
    const std::unordered_map<std::string, Tensor>& inputs,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs) const {
    // A backward equation's public outputs are gradients with respect to original
    // forward tensor inputs. Their shapes are therefore fixed by those wrt tensors
    // and do not depend on any retained forward intermediates needed to execute the
    // VJP. In particular, shape inference must not specialize/stamp the backward
    // graph and thereby demand hidden __thor_saved_forward_value_* inputs.
    if (backward_config.has_value()) {
        std::unordered_map<std::string, std::vector<uint64_t>> output_shapes;
        output_shapes.reserve(backward_config->wrt_names.size());
        for (const std::string& wrt_name : backward_config->wrt_names) {
            auto input_it = inputs.find(wrt_name);
            if (input_it == inputs.end()) {
                throw std::runtime_error(
                    "Missing forward tensor input required for backward output shape inference: " + wrt_name);
            }
            output_shapes.emplace(wrt_name + "_grad", input_it->second.getDimensions());
        }
        return output_shapes;
    }

    std::unordered_map<uint32_t, RuntimeInputValue> root_values = bindRootInputsForCompilation(inputs, {}, tensor_scalar_inputs);
    if (root_values.empty()) {
        throw std::runtime_error("FusedEquation::getOutputShapes requires at least one bound root input.");
    }

    if (outputs_template.isConditional()) {
        const PhysicalConditionalOutputs& conditional = *outputs_template.conditional;
        FusedEquation predicate_equation = FusedEquation::compileWithOptions(conditional.predicate, device_num, use_fast_math);
        FusedEquation then_equation = FusedEquation::compileWithOptions(conditional.then_branch, device_num, use_fast_math);
        FusedEquation else_equation = FusedEquation::compileWithOptions(conditional.else_branch, device_num, use_fast_math);

        const auto predicate_shapes = predicate_equation.getOutputShapes(
            filterTensorInputsForOutputs(conditional.predicate, inputs),
            filterTensorScalarInputsForOutputs(conditional.predicate, tensor_scalar_inputs));
        if (predicate_shapes.size() != 1 || numelFromDims(predicate_shapes.begin()->second) != 1) {
            throw std::runtime_error("Conditional output shape inference requires a scalar predicate output.");
        }

        const auto then_shapes = then_equation.getOutputShapes(
            filterTensorInputsForOutputs(conditional.then_branch, inputs),
            filterTensorScalarInputsForOutputs(conditional.then_branch, tensor_scalar_inputs));
        const auto else_shapes = else_equation.getOutputShapes(
            filterTensorInputsForOutputs(conditional.else_branch, inputs),
            filterTensorScalarInputsForOutputs(conditional.else_branch, tensor_scalar_inputs));

        std::unordered_map<std::string, std::vector<uint64_t>> output_shapes;
        output_shapes.reserve(outputs_template.outputs.size());
        for (const NamedOutput& output : outputs_template.outputs) {
            auto then_it = then_shapes.find(output.name);
            auto else_it = else_shapes.find(output.name);
            if (then_it == then_shapes.end() || else_it == else_shapes.end()) {
                throw std::runtime_error("Conditional output shape inference did not produce named output '" + output.name + "' in both branches.");
            }
            if (then_it->second != else_it->second) {
                throw std::runtime_error("Conditional output shape mismatch for '" + output.name + "': then branch inferred " +
                                         dimsToString(then_it->second) + ", else branch inferred " + dimsToString(else_it->second) + ".");
            }
            output_shapes.emplace(output.name, then_it->second);
        }
        return output_shapes;
    }

    std::shared_ptr<CompiledOutputs> compiled_outputs = compileForRootValues(root_values);

    std::unordered_map<uint32_t, std::vector<uint64_t>> value_dims;
    value_dims.reserve(root_values.size() + compiled_outputs->stages.size());

    for (const auto& [value_id, value] : root_values) {
        value_dims.emplace(value_id, runtimeInputDims(value));
    }
    applyAvailableValueAliases(compiled_outputs->value_aliases, value_dims);

    for (const CompiledExecutionStage& stage : compiled_outputs->stages) {
        std::vector<std::vector<uint64_t>> stage_input_dims;
        stage_input_dims.reserve(stage.input_value_ids.size());

        for (uint32_t value_id : stage.input_value_ids) {
            auto it = value_dims.find(value_id);
            if (it == value_dims.end()) {
                throw std::runtime_error("Missing input shape for staged output-shape inference.");
            }
            stage_input_dims.push_back(it->second);
        }

        if (stage.kind == CompiledExecutionStage::Kind::FusedKernel) {
            for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
                value_dims[stage.outputs[output_idx].value_id] = resolveOutputDimsForStageOutput(stage, output_idx, stage_input_dims);
            }
        } else if (stage.kind == CompiledExecutionStage::Kind::CudaKernel) {
            if (!stage.cuda_kernel_expression) {
                throw std::runtime_error("Missing compiled CUDA kernel expression stage.");
            }
            std::unordered_map<std::string, std::vector<uint64_t>> input_shapes;
            const auto& input_specs = stage.cuda_kernel_expression->inputs();
            if (input_specs.size() != stage_input_dims.size()) {
                throw std::runtime_error("CUDA kernel stage input shape count mismatch.");
            }
            for (size_t i = 0; i < input_specs.size(); ++i) {
                input_shapes.emplace(input_specs[i].name, stage_input_dims[i]);
            }
            const std::vector<std::vector<uint64_t>> output_shapes =
                stage.cuda_kernel_expression->inferOutputShapesFromInputShapes(input_shapes);
            for (const CompiledStageOutput& output : stage.outputs) {
                if (output.local_node_idx >= stage.expr.nodes.size()) {
                    throw std::runtime_error("CUDA kernel stage output node index out of range.");
                }
                const ExprNode& output_node = stage.expr.nodes[output.local_node_idx];
                if (output_node.cuda_kernel_output_index >= output_shapes.size()) {
                    throw std::runtime_error("CUDA kernel stage output spec index out of range.");
                }
                value_dims[output.value_id] = output_shapes[output_node.cuda_kernel_output_index];
            }
        } else if (stage.kind == CompiledExecutionStage::Kind::Reduction) {
            if (!stage.reduction) {
                throw std::runtime_error("Missing compiled reduction stage.");
            }

            if (stage.input_value_ids.size() != 1 || stage.outputs.size() != 1) {
                throw std::runtime_error("Reduction stage expected exactly one input and one output.");
            }

            value_dims[stage.outputs[0].value_id] = resolveOutputDimsForStageOutput(stage, 0, stage_input_dims);
        } else if (stage.kind == CompiledExecutionStage::Kind::ArgMinMax) {
            if (!stage.arg_minmax) {
                throw std::runtime_error("Missing compiled arg-min/max stage.");
            }

            if (stage.input_value_ids.size() != 1 || stage.outputs.size() != 1) {
                throw std::runtime_error("Arg-min/max stage expected exactly one input and one output.");
            }

            value_dims[stage.outputs[0].value_id] = resolveOutputDimsForStageOutput(stage, 0, stage_input_dims);
        } else if (stage.kind == CompiledExecutionStage::Kind::SegmentedReduction) {
            if (!stage.segmented_reduction) {
                throw std::runtime_error("Missing compiled segmented-reduction stage.");
            }
            if (stage.input_value_ids.size() != 2 || stage.outputs.size() != 1) {
                throw std::runtime_error("Segmented-reduction stage expected values, offsets, and one output.");
            }
            if (stage_input_dims[0].empty() || stage_input_dims[1].size() != 1 || stage_input_dims[1][0] == 0) {
                throw std::runtime_error("Segmented-reduction stage requires values [N,D...] and non-empty rank-1 offsets.");
            }
            std::vector<uint64_t> output_dims = stage_input_dims[0];
            output_dims[0] = stage_input_dims[1][0] - 1;
            if (numelFromDims(stage_input_dims[0]) !=
                    checkedMulU64(stage_input_dims[0][0],
                                  stage.segmented_reduction->elements_per_value,
                                  "segmentedReductionInputNumel") ||
                numelFromDims(output_dims) !=
                    checkedMulU64(output_dims[0],
                                  stage.segmented_reduction->elements_per_value,
                                  "segmentedReductionOutputNumel")) {
                throw std::runtime_error("Segmented-reduction elements-per-value metadata does not match values trailing dimensions.");
            }
            value_dims[stage.outputs[0].value_id] = std::move(output_dims);
        } else if (stage.kind == CompiledExecutionStage::Kind::SegmentedBroadcast) {
            if (!stage.segmented_broadcast) {
                throw std::runtime_error("Missing compiled segmented-broadcast stage.");
            }
            if (stage.input_value_ids.size() != 2 || stage.outputs.size() != 1) {
                throw std::runtime_error("Segmented-broadcast stage expected per-segment values, offsets, and one output.");
            }
            if (stage_input_dims[0].empty() || stage_input_dims[1].size() != 1 ||
                stage_input_dims[1][0] != stage_input_dims[0][0] + 1) {
                throw std::runtime_error("Segmented-broadcast stage requires per-segment values [B,D...] and [B+1] offsets.");
            }
            std::vector<uint64_t> output_dims = stage_input_dims[0];
            output_dims[0] = stage.segmented_broadcast->max_output_values;
            if (numelFromDims(stage_input_dims[0]) !=
                    checkedMulU64(stage_input_dims[0][0],
                                  stage.segmented_broadcast->elements_per_value,
                                  "segmentedBroadcastInputNumel") ||
                numelFromDims(output_dims) !=
                    checkedMulU64(output_dims[0],
                                  stage.segmented_broadcast->elements_per_value,
                                  "segmentedBroadcastOutputNumel")) {
                throw std::runtime_error("Segmented-broadcast elements-per-value metadata does not match values trailing dimensions.");
            }
            value_dims[stage.outputs[0].value_id] = std::move(output_dims);
        } else if (stage.kind == CompiledExecutionStage::Kind::RaggedConv1dCausal) {
            if (!stage.ragged_conv1d_causal || stage.input_value_ids.size() != 3 || stage.outputs.size() != 1) {
                throw std::runtime_error("Ragged Conv1D stage expected values, filter, offsets, and one output.");
            }
            value_dims[stage.outputs[0].value_id] = resolveOutputDimsForStageOutput(stage, 0, stage_input_dims);
        } else if (stage.kind == CompiledExecutionStage::Kind::RaggedConv1dCausalBackwardData) {
            if (!stage.ragged_conv1d_causal_backward_data || stage.input_value_ids.size() != 3 || stage.outputs.size() != 1) {
                throw std::runtime_error(
                    "Ragged Conv1D backward-data stage expected filter, grad_output, offsets, and one output.");
            }
            value_dims[stage.outputs[0].value_id] = resolveOutputDimsForStageOutput(stage, 0, stage_input_dims);
        } else if (stage.kind == CompiledExecutionStage::Kind::RaggedConv1dCausalBackwardFilter) {
            if (!stage.ragged_conv1d_causal_backward_filter || stage.input_value_ids.size() != 3 || stage.outputs.size() != 1) {
                throw std::runtime_error(
                    "Ragged Conv1D backward-filter stage expected input, grad_output, offsets, and one output.");
            }
            value_dims[stage.outputs[0].value_id] = resolveOutputDimsForStageOutput(stage, 0, stage_input_dims);
        } else if (stage.kind == CompiledExecutionStage::Kind::Scan) {
            if (!stage.scan) {
                throw std::runtime_error("Missing compiled scan stage.");
            }
            const size_t expected_scan_inputs = stage.scan->segmented_by_offsets ? 2 : 1;
            if (stage.input_value_ids.size() != expected_scan_inputs || stage.outputs.empty() || stage.outputs.size() > 2) {
                throw std::runtime_error("Scan stage expected its compiled input count and one or two outputs.");
            }
            for (const CompiledStageOutput& output : stage.outputs) {
                value_dims[output.value_id] = stage_input_dims[0];
            }
        } else if (stage.kind == CompiledExecutionStage::Kind::Softmax) {
            if (!stage.softmax) {
                throw std::runtime_error("Missing compiled softmax stage.");
            }
            const size_t expected_softmax_inputs =
                stage.softmax->backward ? 3u : (stage.softmax->isRagged() ? 2u : 1u);
            if (stage.input_value_ids.size() != expected_softmax_inputs || stage.outputs.size() != 1) {
                throw std::runtime_error(
                    "Softmax stage input count does not match its compiled dense/ragged forward/backward contract.");
            }
            value_dims[stage.outputs[0].value_id] = stage_input_dims[0];
        } else if (stage.kind == CompiledExecutionStage::Kind::RmsNorm) {
            if (!stage.rms_norm) {
                throw std::runtime_error("Missing compiled RMSNorm stage.");
            }
            const size_t expected_rms_norm_inputs = stage.rms_norm->ragged_offsets_input_slot == UINT32_MAX ? 2u : 3u;
            if (stage.input_value_ids.size() != expected_rms_norm_inputs || stage.outputs.size() != 1) {
                throw std::runtime_error("RMSNorm stage input count does not match its compiled row-partition binding.");
            }
            value_dims[stage.outputs[0].value_id] = inferRmsNormOutputDims(*stage.rms_norm, stage_input_dims[0], stage_input_dims[1]);
        } else if (stage.kind == CompiledExecutionStage::Kind::DirectConv1d) {
            if (!stage.direct_conv1d || stage.input_value_ids.size() < 2 || stage.outputs.size() != 1) {
                throw std::runtime_error("DirectConv1d stage expected input, filter and one output.");
            }
            value_dims[stage.outputs[0].value_id] = stage.direct_conv1d->outputDims(stage_input_dims[0], stage_input_dims[1]);
        } else if (stage.kind == CompiledExecutionStage::Kind::DirectConv1dBackward) {
            if (!stage.direct_conv1d_backward || stage.outputs.empty()) {
                throw std::runtime_error("DirectConv1dBackward stage expected its inputs and at least one output.");
            }
            for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
                value_dims[stage.outputs[output_idx].value_id] = resolveOutputDimsForStageOutput(stage, output_idx, stage_input_dims);
            }
        } else if (stage.kind == CompiledExecutionStage::Kind::LayerNorm) {
            if (!stage.layer_norm) {
                throw std::runtime_error("Missing compiled LayerNorm stage.");
            }
            const size_t expected_layer_norm_inputs = stage.layer_norm->ragged_offsets_input_slot == UINT32_MAX ? 3u : 4u;
            if (stage.input_value_ids.size() != expected_layer_norm_inputs || stage.outputs.size() != 1) {
                throw std::runtime_error("LayerNorm stage input count does not match its compiled row-partition binding.");
            }
            value_dims[stage.outputs[0].value_id] =
                inferLayerNormOutputDims(*stage.layer_norm, stage_input_dims[0], stage_input_dims[1], stage_input_dims[2]);
        } else if (stage.kind == CompiledExecutionStage::Kind::LayerNormBackward) {
            const size_t expected_inputs = stage.layer_norm_backward && stage.layer_norm_backward->packed_row_capacity != 0 ? 4u : 3u;
            if (!stage.layer_norm_backward || stage.input_value_ids.size() != expected_inputs ||
                stage.outputs.empty() || stage.outputs.size() > 3) {
                throw std::runtime_error("LayerNorm-backward stage has incompatible input/output arity.");
            }
            for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
                value_dims[stage.outputs[output_idx].value_id] =
                    resolveOutputDimsForStageOutput(stage, output_idx, stage_input_dims);
            }
        } else if (stage.kind == CompiledExecutionStage::Kind::RmsNormBackward) {
            const size_t expected_rms_norm_backward_inputs =
                stage.rms_norm_backward && stage.rms_norm_backward->packed_row_capacity != 0 ? 4u : 3u;
            if (!stage.rms_norm_backward || stage.input_value_ids.size() != expected_rms_norm_backward_inputs ||
                stage.outputs.empty() || stage.outputs.size() > 2) {
                throw std::runtime_error(
                    "RMSNorm-backward stage input count does not match its compiled row-partition binding.");
            }
            for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
                if (stage.outputs[output_idx].local_node_idx >= stage.expr.nodes.size()) {
                    throw std::runtime_error("RMSNorm-backward stage output node index out of range.");
                }
                value_dims[stage.outputs[output_idx].value_id] = inferRmsNormBackwardOutputDims(
                    *stage.rms_norm_backward, stage_input_dims, stage.expr.nodes[stage.outputs[output_idx].local_node_idx].op);
            }
        } else if (stage.kind == CompiledExecutionStage::Kind::ReduceMinMaxBackward) {
            if (!stage.reduce_minmax_backward) {
                throw std::runtime_error("Missing compiled reduce-min/max-backward stage.");
            }

            const size_t expected_inputs = stage.reduce_minmax_backward->segmented_by_offsets ? 3 : 2;
            if (stage.input_value_ids.size() != expected_inputs || stage.outputs.size() != 1) {
                throw std::runtime_error("Reduce-min/max-backward stage expected input/grad[/offsets] and one output.");
            }

            value_dims[stage.outputs[0].value_id] = stage_input_dims[0];
        } else if (stage.kind == CompiledExecutionStage::Kind::Matmul) {
            if (!stage.matmul) {
                throw std::runtime_error("Missing compiled matmul stage.");
            }
            if (stage.outputs.empty() || stage.outputs.size() > 2) {
                throw std::runtime_error("Matmul/gemm stage expected one matrix output and at most one bias-gradient output.");
            }
            const std::vector<uint64_t> matrix_dims = resolveMatmulOutputDimsFromInputs(*stage.matmul, stage_input_dims);
            value_dims[stage.outputs[0].value_id] = matrix_dims;
            if (stage.outputs.size() > 1) {
                if (!stage.matmul->bgrad_output_dtype.has_value()) {
                    throw std::runtime_error("Matmul/gemm stage has a secondary output but no compiled bias-gradient output dtype.");
                }
                if (matrix_dims.size() != 2) {
                    throw std::runtime_error("Matmul/gemm bias-gradient output requires a rank-2 matrix output.");
                }
                value_dims[stage.outputs[1].value_id] = std::vector<uint64_t>{matrix_dims[1]};
            }
        } else if (stage.kind == CompiledExecutionStage::Kind::InPlaceRope) {
            if (!stage.in_place_rope) {
                throw std::runtime_error("Missing compiled in-place RoPE stage.");
            }
            if (stage.outputs.size() != stage.in_place_rope->tensors.size()) {
                throw std::runtime_error("In-place RoPE stage output count mismatch.");
            }
            for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
                value_dims[stage.outputs[output_idx].value_id] = stage.in_place_rope->tensors[output_idx].logical_dims;
            }
        } else if (stage.kind == CompiledExecutionStage::Kind::Attention) {
            if (!stage.attention) {
                throw std::runtime_error("Missing compiled attention stage.");
            }
            if (stage.outputs.size() != 1) {
                throw std::runtime_error("Attention stage expected exactly one output.");
            }
            value_dims[stage.outputs[0].value_id] = resolveAttentionOutputDimsFromInputs(*stage.attention, stage_input_dims);
        } else if (stage.kind == CompiledExecutionStage::Kind::AttentionBackward) {
            if (!stage.attention_backward) {
                throw std::runtime_error("Missing compiled attention-backward stage.");
            }
            for (size_t i = 0; i < stage.outputs.size(); ++i) {
                if (stage.outputs[i].local_node_idx >= stage.expr.nodes.size()) {
                    throw std::runtime_error("Attention-backward stage output node index out of range.");
                }
                value_dims[stage.outputs[i].value_id] = resolveAttentionBackwardOutputDimsFromInputs(
                    *stage.attention_backward, stage_input_dims, stage.expr.nodes[stage.outputs[i].local_node_idx].op);
            }
        } else if (stage.kind == CompiledExecutionStage::Kind::Convolution) {
            if (!stage.convolution) {
                throw std::runtime_error("Missing compiled convolution stage.");
            }
            if (stage.outputs.size() != 1) {
                throw std::runtime_error("Convolution stage expected exactly one output.");
            }
            value_dims[stage.outputs[0].value_id] = resolveConvolutionOutputDimsFromInputs(*stage.convolution, stage_input_dims);
        } else if (stage.kind == CompiledExecutionStage::Kind::ConvolutionBackward) {
            if (!stage.convolution_backward) {
                throw std::runtime_error("Missing compiled convolution-backward stage.");
            }
            if (stage.outputs.size() != 1) {
                throw std::runtime_error("Convolution-backward stage expected exactly one output.");
            }
            value_dims[stage.outputs[0].value_id] =
                resolveConvolutionBackwardOutputDimsFromInputs(*stage.convolution_backward, stage_input_dims);
        } else {
            throw std::runtime_error("Unknown execution stage kind in getOutputShapes.");
        }
        applyAvailableValueAliases(compiled_outputs->value_aliases, value_dims);
    }

    applyAvailableValueAliases(compiled_outputs->value_aliases, value_dims);

    std::unordered_map<std::string, std::vector<uint64_t>> final_output_shapes;
    final_output_shapes.reserve(compiled_outputs->final_outputs.size());

    for (const CompiledStageOutput& final_output : compiled_outputs->final_outputs) {
        auto it = value_dims.find(final_output.value_id);
        if (it == value_dims.end()) {
            throw std::runtime_error("Missing final output shape for output: " + final_output.name);
        }
        final_output_shapes.emplace(final_output.name, it->second);
    }

    return final_output_shapes;
}

std::unordered_map<std::string, DataType> FusedEquation::getOutputDataTypes(
    const std::unordered_map<std::string, Tensor>& inputs) const {
    return getOutputDataTypes(inputs, {});
}

std::unordered_map<std::string, DataType> FusedEquation::getOutputDataTypes(
    const std::unordered_map<std::string, Tensor>& inputs,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs) const {
    // As with getOutputShapes(), a backward equation's public outputs are gradients
    // with respect to original forward tensor inputs. Their public dtypes can be
    // determined from those wrt tensors (plus any explicit preferred gradient-buffer
    // dtype) without specializing the executable VJP or binding retained forward
    // intermediates. This is especially important for conditional backward, whose
    // predicate and branch-local primal values are supplied by the linked real forward.
    if (backward_config.has_value()) {
        std::unordered_map<std::string, DataType> output_dtypes;
        output_dtypes.reserve(backward_config->wrt_names.size());
        for (const std::string& wrt_name : backward_config->wrt_names) {
            auto input_it = inputs.find(wrt_name);
            if (input_it == inputs.end()) {
                throw std::runtime_error(
                    "Missing forward tensor input required for backward output dtype inference: " + wrt_name);
            }
            const std::optional<DataType> preferred_dtype =
                preferredBackwardGradBufferDType(backward_config.value(), wrt_name);
            output_dtypes.emplace(
                wrt_name + "_grad", preferred_dtype.has_value() ? preferred_dtype.value() : input_it->second.getDataType());
        }
        return output_dtypes;
    }

    std::unordered_map<uint32_t, RuntimeInputValue> root_values =
        bindRootInputsForCompilation(inputs, {}, tensor_scalar_inputs);
    if (root_values.empty()) {
        throw std::runtime_error("FusedEquation::getOutputDataTypes requires at least one bound root input.");
    }

    if (outputs_template.isConditional()) {
        const PhysicalConditionalOutputs& conditional = *outputs_template.conditional;
        FusedEquation predicate_equation = FusedEquation::compileWithOptions(conditional.predicate, device_num, use_fast_math);
        FusedEquation then_equation = FusedEquation::compileWithOptions(conditional.then_branch, device_num, use_fast_math);
        FusedEquation else_equation = FusedEquation::compileWithOptions(conditional.else_branch, device_num, use_fast_math);

        const auto predicate_dtypes = predicate_equation.getOutputDataTypes(
            filterTensorInputsForOutputs(conditional.predicate, inputs),
            filterTensorScalarInputsForOutputs(conditional.predicate, tensor_scalar_inputs));
        if (predicate_dtypes.size() != 1 || predicate_dtypes.begin()->second != DataType::BOOLEAN) {
            throw std::runtime_error("Conditional output dtype inference requires a BOOLEAN predicate output.");
        }

        const auto then_dtypes = then_equation.getOutputDataTypes(
            filterTensorInputsForOutputs(conditional.then_branch, inputs),
            filterTensorScalarInputsForOutputs(conditional.then_branch, tensor_scalar_inputs));
        const auto else_dtypes = else_equation.getOutputDataTypes(
            filterTensorInputsForOutputs(conditional.else_branch, inputs),
            filterTensorScalarInputsForOutputs(conditional.else_branch, tensor_scalar_inputs));

        std::unordered_map<std::string, DataType> output_dtypes;
        output_dtypes.reserve(outputs_template.outputs.size());
        for (const NamedOutput& output : outputs_template.outputs) {
            auto then_it = then_dtypes.find(output.name);
            auto else_it = else_dtypes.find(output.name);
            if (then_it == then_dtypes.end() || else_it == else_dtypes.end()) {
                throw std::runtime_error("Conditional output dtype inference did not produce named output '" + output.name + "' in both branches.");
            }
            if (then_it->second != else_it->second) {
                throw std::runtime_error(
                    "Conditional output dtype mismatch for '" + output.name + "': then branch inferred " +
                    TensorDescriptor::getElementTypeName(then_it->second) + ", else branch inferred " +
                    TensorDescriptor::getElementTypeName(else_it->second) + ".");
            }
            output_dtypes.emplace(output.name, then_it->second);
        }
        return output_dtypes;
    }

    std::shared_ptr<CompiledOutputs> compiled_outputs = compileForRootValues(root_values);

    std::unordered_map<uint32_t, DataType> value_dtypes;
    value_dtypes.reserve(root_values.size() + compiled_outputs->stages.size());

    for (const auto& [value_id, value] : root_values) {
        value_dtypes.emplace(value_id, runtimeInputDType(value));
    }
    applyAvailableValueAliases(compiled_outputs->value_aliases, value_dtypes);

    for (const CompiledExecutionStage& stage : compiled_outputs->stages) {
        for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
            value_dtypes[stage.outputs[output_idx].value_id] = stage.outputDType(output_idx);
        }
        applyAvailableValueAliases(compiled_outputs->value_aliases, value_dtypes);
    }

    applyAvailableValueAliases(compiled_outputs->value_aliases, value_dtypes);

    std::unordered_map<std::string, DataType> final_output_dtypes;
    final_output_dtypes.reserve(compiled_outputs->final_outputs.size());

    for (const CompiledStageOutput& final_output : compiled_outputs->final_outputs) {
        auto it = value_dtypes.find(final_output.value_id);
        if (it == value_dtypes.end()) {
            throw std::runtime_error("Missing final output dtype for output: " + final_output.name);
        }
        final_output_dtypes.emplace(final_output.name, it->second);
    }

    return final_output_dtypes;
}

EquationSignature FusedEquation::buildSignature(uint32_t num_inputs, int device_num, bool use_fast_math) {
    cudaDeviceProp prop{};
    cudaError_t cuda_status = cudaGetDeviceProperties(&prop, device_num);
    if (cuda_status != cudaSuccess) {
        throw std::runtime_error(std::string("cudaGetDeviceProperties failed: ") + cudaGetErrorString(cuda_status));
    }

    EquationSignature sig{};
    sig.num_inputs = num_inputs;
    sig.sm_major = prop.major;
    sig.sm_minor = prop.minor;
    sig.device_num = device_num;
    sig.use_fast_math = use_fast_math;
    sig.stochastic_rounding = thor::rounding::stochasticRoundingSetting();
    return sig;
}

PhysicalOutputs FusedEquation::buildShapeSpecializedOutputs(const std::unordered_map<uint32_t, RuntimeInputValue>& root_values) const {
    if (!backward_config.has_value()) {
        return outputs_template;
    }

    if (backward_config->forward_outputs_template.isConditional()) {
        const std::unordered_map<std::string, RuntimeInputValue> values_by_name =
            runtimeInputValuesByName(root_inputs, root_values);

        PhysicalOutputs resolved_forward_outputs = clonePhysicalOutputsTree(backward_config->forward_outputs_template);
        PhysicalOutputs dtype_resolved_forward_outputs = clonePhysicalOutputsTree(backward_config->forward_outputs_template);
        resolvePhysicalOutputsTreeDTypesInPlace(dtype_resolved_forward_outputs, values_by_name);
        optimizePhysicalOutputsTreeGemmPatternsInPlace(
            resolved_forward_outputs, dtype_resolved_forward_outputs, values_by_name);
        resolvePhysicalOutputsTreeDTypesInPlace(resolved_forward_outputs, values_by_name);

        std::unordered_map<std::string, std::vector<uint64_t>> forward_input_dims;
        forward_input_dims.reserve(backward_config->forward_outputs_template.expr->inputs.size());
        for (const NamedInput& input : backward_config->forward_outputs_template.expr->inputs) {
            auto value_it = values_by_name.find(input.name);
            if (value_it == values_by_name.end()) {
                throw std::runtime_error(
                    "Backward equation root inputs do not contain required conditional forward input: " + input.name);
            }
            forward_input_dims.emplace(input.name, runtimeInputDims(value_it->second));
        }

        if (backward_config->upstream_input_names_by_output.has_value()) {
            std::unordered_map<std::string, DataType> upstream_input_dtypes_by_output;
            upstream_input_dtypes_by_output.reserve(backward_config->upstream_input_names_by_output->size());
            for (const auto& [output_name, upstream_input_name] : backward_config->upstream_input_names_by_output.value()) {
                auto value_it = values_by_name.find(upstream_input_name);
                if (value_it == values_by_name.end()) {
                    throw std::runtime_error(
                        "Backward equation root inputs do not contain upstream gradient input: " + upstream_input_name);
                }
                upstream_input_dtypes_by_output.emplace(output_name, runtimeInputDType(value_it->second));
            }

            return buildBackwardOutputsWithForwardValueRequirements(
                       resolved_forward_outputs,
                       backward_config->wrt_names,
                       backward_config->upstream_input_names_by_output.value(),
                       upstream_input_dtypes_by_output,
                       forward_input_dims,
                       backward_config->accumulate_grad_outputs)
                .outputs;
        }

        return buildBackwardOutputsWithForwardValueRequirements(resolved_forward_outputs,
                                                                backward_config->wrt_names,
                                                                std::nullopt,
                                                                forward_input_dims,
                                                                backward_config->accumulate_grad_outputs)
            .outputs;
    }

    // Resolve the forward template dtypes against the actual runtime forward-input dtypes
    // before rebuilding the backward graph. Otherwise preferredGradValueDType(...) sees
    // unresolved INPUT nodes and returns empty, so terminal grad outputs can stay promoted.
    PhysicalOutputs resolved_forward_outputs = backward_config->forward_outputs_template;
    if (!resolved_forward_outputs.expr) {
        throw std::runtime_error("Backward shape specialization requires non-null forward expr.");
    }
    resolved_forward_outputs.expr = std::make_shared<PhysicalExpression>(*backward_config->forward_outputs_template.expr);

    std::vector<DataType> forward_root_input_dtypes(resolved_forward_outputs.expr->numInputs(), DataType::FP32);
    std::vector<bool> have_forward_root_input_dtype(resolved_forward_outputs.expr->numInputs(), false);

    std::unordered_map<std::string, std::vector<uint64_t>> forward_input_dims;
    forward_input_dims.reserve(resolved_forward_outputs.expr->inputs.size());

    for (const NamedInput& forward_input : resolved_forward_outputs.expr->inputs) {
        bool found_name = false;
        for (const NamedInput& root_input : root_inputs) {
            if (root_input.name != forward_input.name) {
                continue;
            }

            auto it = root_values.find(root_input.slot);
            if (it == root_values.end()) {
                throw std::runtime_error("Missing bound runtime input for backward forward-input shape specialization input: " +
                                         forward_input.name);
            }

            forward_input_dims.emplace(forward_input.name, runtimeInputDims(it->second));

            if (forward_input.slot >= forward_root_input_dtypes.size()) {
                throw std::runtime_error("Forward input slot out of range while resolving backward shape-specialized dtypes.");
            }
            forward_root_input_dtypes[forward_input.slot] = runtimeInputDType(it->second);
            have_forward_root_input_dtype[forward_input.slot] = true;

            found_name = true;
            break;
        }

        if (!found_name) {
            throw std::runtime_error("Backward equation root inputs do not contain required forward input: " + forward_input.name);
        }
    }

    for (size_t slot = 0; slot < have_forward_root_input_dtype.size(); ++slot) {
        if (!have_forward_root_input_dtype[slot]) {
            throw std::runtime_error("Missing runtime dtype for forward input slot " + std::to_string(slot) +
                                     " during backward shape specialization.");
        }
    }

    resolveOutputsDTypesInPlace(resolved_forward_outputs, forward_root_input_dtypes);

    // Lower any shape-valid matmul+add/sub patterns to GEMM before building backward.
    // This makes operator-lowered forward expressions follow the same backward path
    // as explicit GEMM expressions, preserving alpha/beta handling consistently.
    optimizeExpressionGemmPatternsInPlace(*resolved_forward_outputs.expr, root_values, resolved_forward_outputs.expr.get());

    if (backward_config->upstream_input_names_by_output.has_value()) {
        std::unordered_map<std::string, DataType> upstream_input_dtypes_by_output;
        upstream_input_dtypes_by_output.reserve(backward_config->upstream_input_names_by_output->size());
        for (const auto& [output_name, upstream_input_name] : backward_config->upstream_input_names_by_output.value()) {
            bool found_upstream_input = false;
            for (const NamedInput& root_input : root_inputs) {
                if (root_input.name != upstream_input_name) {
                    continue;
                }
                auto value_it = root_values.find(root_input.slot);
                if (value_it == root_values.end()) {
                    throw std::runtime_error("Missing bound upstream gradient input while rebuilding backward expression: " +
                                             upstream_input_name);
                }
                upstream_input_dtypes_by_output.emplace(output_name, runtimeInputDType(value_it->second));
                found_upstream_input = true;
                break;
            }
            if (!found_upstream_input) {
                throw std::runtime_error("Backward equation root inputs do not contain upstream gradient input: " +
                                         upstream_input_name);
            }
        }

        return buildBackwardOutputsWithForwardValueRequirements(
                   resolved_forward_outputs,
                   backward_config->wrt_names,
                   backward_config->upstream_input_names_by_output.value(),
                   upstream_input_dtypes_by_output,
                   forward_input_dims,
                   backward_config->accumulate_grad_outputs)
            .outputs;
    }

    return buildBackwardOutputsWithForwardValueRequirements(resolved_forward_outputs,
                                                            backward_config->wrt_names,
                                                            std::nullopt,
                                                            forward_input_dims,
                                                            backward_config->accumulate_grad_outputs)
        .outputs;
}

std::shared_ptr<CompiledOutputs> FusedEquation::compileForInputs(
    const std::unordered_map<std::string, Tensor>& namedInputs,
    const std::unordered_map<std::string, float>& scalarInputs,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs) const {
    if (requiresForwardExecutionForBackward()) {
        throwStandaloneBackwardRequiresForwardExecution();
    }
    std::unordered_map<uint32_t, RuntimeInputValue> root_values =
        bindRootInputsForCompilation(namedInputs, scalarInputs, tensor_scalar_inputs);

    if (root_values.empty()) {
        throw std::runtime_error("FusedEquation::compileForInputs requires at least one bound root input.");
    }

    return compileForRootValues(root_values);
}

std::shared_ptr<PreparedConvenienceRunPlan> FusedEquation::prepareConvenienceRunPlanForInputs(
    const std::unordered_map<std::string, Tensor>& namedInputs,
    const std::unordered_map<std::string, float>& scalarInputs,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs) const {
    if (requiresForwardExecutionForBackward()) {
        throwStandaloneBackwardRequiresForwardExecution();
    }
    std::unordered_map<uint32_t, RuntimeInputValue> root_values =
        bindRootInputsForCompilation(namedInputs, scalarInputs, tensor_scalar_inputs);

    if (root_values.empty()) {
        throw std::runtime_error("FusedEquation::prepareConvenienceRunPlanForInputs requires at least one bound root input.");
    }

    return prepareConvenienceRunPlan(root_values);
}

// A retained forward epilogue auxiliary value is a fused GELU matmul's pre-activation or a direct Conv1D fold's. The
// fold's is stored by its own stage, which names the node it is kept for, so the fold need not be a public output.
static bool isDirectConv1dFoldNode(const PhysicalExpression& expr, uint32_t node_idx) {
    return node_idx < expr.nodes.size() && expr.nodes[node_idx].op == ExprOp::DIRECT_CONV1D && expr.nodes[node_idx].direct_conv1d_fold;
}

std::shared_ptr<CompiledOutputs> FusedEquation::compileForRootValues(
    const std::unordered_map<uint32_t, RuntimeInputValue>& root_values) const {
    if (outputs_template.isConditional()) {
        throw std::runtime_error("Graph-level conditional Outputs are stamped through their branch plans and do not expose a flat CompiledOutputs plan.");
    }
    if (root_values.empty()) {
        throw std::runtime_error("FusedEquation::compileForRootValues requires at least one bound root input.");
    }

    const RuntimeDTypeKey dtype_cache_key = makeRuntimeDTypeKey(root_inputs, root_values);
    const bool has_shape_dependent_gemm_lowering =
        (outputs_template.expr && expressionHasPotentialGemmLoweringPattern(*outputs_template.expr)) ||
        !retained_forward_epilogue_aux_node_indices.empty();

    if (!backward_config.has_value() && !has_shape_dependent_gemm_lowering) {
        std::shared_ptr<CompiledOutputs> cached_compiled_outputs;
        if (compiled_outputs_runtime_cache->tryGet(dtype_cache_key, cached_compiled_outputs)) {
            return cached_compiled_outputs;
        }

        PhysicalOutputs resolved_outputs = outputs_template;
        resolved_outputs.expr = std::make_shared<PhysicalExpression>(*outputs_template.expr);
        appendRetainedForwardOutputs(resolved_outputs, retained_forward_value_node_indices);
        resolveOutputsDTypesInPlace(resolved_outputs, dtype_cache_key.root_input_dtypes);

        std::shared_ptr<CompiledOutputs> compiled_outputs = EquationCompiler::compile(resolved_outputs, base_signature, true);
        compiled_outputs_runtime_cache->put(dtype_cache_key, compiled_outputs);
        return compiled_outputs;
    }

    const RuntimeShapeKey shape_cache_key = makeRuntimeShapeKey(root_inputs, root_values);
    std::shared_ptr<CompiledOutputs> cached_compiled_outputs;
    if (compiled_outputs_shape_cache->tryGet(shape_cache_key, cached_compiled_outputs)) {
        return cached_compiled_outputs;
    }

    PhysicalOutputs resolved_outputs = backward_config.has_value() ? buildShapeSpecializedOutputs(root_values) : outputs_template;
    resolved_outputs.expr = std::make_shared<PhysicalExpression>(*resolved_outputs.expr);
    if (!backward_config.has_value()) {
        appendRetainedForwardOutputs(resolved_outputs, retained_forward_value_node_indices);
    }

    // For backward equations, buildShapeSpecializedOutputs() already rebuilt the backward graph
    // from a shape-specialized, GEMM-lowered forward expression. Running the generic whole-expression
    // GEMM optimization pass again on the full multi-output backward graph can force unrelated output
    // branches through one global shape-inference walk.
    if (!backward_config.has_value()) {
        // GEMM lowering must distinguish a node's logical value dtype from the
        // materialized dtype of a direct runtime input.  Resolve a parallel dtype
        // view rather than the expression being rewritten: resolving the original
        // first would populate pointwise compute dtypes on ADD/SUB nodes and hide an
        // explicitly requested MATMUL compute mode such as TF32 during lowering.
        PhysicalOutputs dtype_resolved_outputs = resolved_outputs;
        dtype_resolved_outputs.expr = std::make_shared<PhysicalExpression>(*resolved_outputs.expr);
        resolveOutputsDTypesInPlace(dtype_resolved_outputs, dtype_cache_key.root_input_dtypes);
        const std::unordered_set<uint32_t> retained_forward_nodes(retained_forward_value_node_indices.begin(),
                                                                  retained_forward_value_node_indices.end());
        const std::unordered_set<uint32_t> retained_forward_epilogue_aux_nodes(
            retained_forward_epilogue_aux_node_indices.begin(), retained_forward_epilogue_aux_node_indices.end());
        std::unordered_set<uint32_t> public_output_nodes;
        public_output_nodes.reserve(outputs_template.outputs.size());
        for (const NamedOutput& output : outputs_template.outputs) {
            public_output_nodes.insert(output.node_idx);
        }
        optimizeExpressionGemmPatternsInPlace(
            *resolved_outputs.expr,
            root_values,
            dtype_resolved_outputs.expr.get(),
            retained_forward_nodes.empty() ? nullptr : &retained_forward_nodes,
            retained_forward_epilogue_aux_nodes.empty() ? GemmOptimizationPurpose::Ordinary
                                                        : GemmOptimizationPurpose::TrainingRetainedForward,
            retained_forward_epilogue_aux_nodes.empty() ? nullptr : &retained_forward_epilogue_aux_nodes,
            retained_forward_epilogue_aux_nodes.empty() ? nullptr : &public_output_nodes);

        for (uint32_t node_idx : retained_forward_epilogue_aux_node_indices) {
            if (node_idx >= resolved_outputs.expr->nodes.size()) {
                throw std::runtime_error("Retained forward matmul epilogue auxiliary node index is out of range after optimization.");
            }
            if (isDirectConv1dFoldNode(*resolved_outputs.expr, node_idx)) {
                // The fold's stage stores its pre-activation beside its output, for this node.
                ExprNode& fold = resolved_outputs.expr->nodes[node_idx];
                fold.direct_conv1d_fold_preactivation = true;
                fold.direct_conv1d_fold_preactivation_node = node_idx;
                continue;
            }
            const ExprNode& node = resolved_outputs.expr->nodes[node_idx];
            if (!isMatmulOp(node.op) || node.matmul_epilogue != MatmulEpilogue::Gelu ||
                !node.matmul_forward_epilogue_aux) {
                throw std::runtime_error(
                    "Requested forward GELU epilogue auxiliary value could not be provided by the optimized real-forward matmul.");
            }
        }
    }

    resolveOutputsDTypesInPlace(resolved_outputs, dtype_cache_key.root_input_dtypes);

    std::shared_ptr<CompiledOutputs> compiled_outputs = EquationCompiler::compile(resolved_outputs, base_signature, true);
    compiled_outputs_shape_cache->put(shape_cache_key, compiled_outputs);
    return compiled_outputs;
}

std::shared_ptr<PreparedConvenienceRunPlan> FusedEquation::prepareConvenienceRunPlan(
    const std::unordered_map<uint32_t, RuntimeInputValue>& root_values) const {
    if (outputs_template.isConditional()) {
        throw std::runtime_error("FusedEquation::run convenience path does not support graph-level conditional Outputs; use stamp(...).run().");
    }
    if (root_values.empty()) {
        throw std::runtime_error("FusedEquation::prepareConvenienceRunPlan requires at least one bound root input.");
    }

    const RuntimeShapeKey cache_key = makeRuntimeShapeKey(root_inputs, root_values);

    std::shared_ptr<PreparedConvenienceRunPlan> cached_plan;
    if (convenience_run_plan_cache->tryGet(cache_key, cached_plan)) {
        return cached_plan;
    }

    const std::shared_ptr<CompiledOutputs> compiled_outputs = compileForRootValues(root_values);

    std::unordered_map<uint32_t, RuntimeInputValue> available_values = root_values;
    applyAvailableValueAliases(compiled_outputs->value_aliases, available_values);

    auto plan = std::make_shared<PreparedConvenienceRunPlan>();
    plan->compiled_outputs = compiled_outputs;
    plan->stages.reserve(compiled_outputs->stages.size());

    const auto effectiveRequestedOutputShapes = defaultBackwardRequestedOutputShapes(backward_config, root_inputs, root_values, {});

    std::unordered_set<std::string> expected_output_names;

    for (const CompiledExecutionStage& stage : compiled_outputs->stages) {
        if (stage.kind != CompiledExecutionStage::Kind::FusedKernel) {
            throw std::runtime_error("FusedEquation::run only supports fused-kernel stages, but found stage kind: " +
                                     stage.kindToString(stage.kind) + ". Use stamp(...).run() for staged expressions.");
        }

        applyAvailableValueAliases(compiled_outputs->value_aliases, available_values);

        std::vector<RuntimeInputValue> ordered_inputs;
        ordered_inputs.reserve(stage.input_value_ids.size());
        for (uint32_t value_id : stage.input_value_ids) {
            auto it = available_values.find(value_id);
            if (it == available_values.end()) {
                throw std::runtime_error(
                    "FusedEquation::run encountered a stage that depends on a non-root intermediate tensor. "
                    "Use stamp(...).run() for expressions requiring staged intermediates.");
            }
            ordered_inputs.push_back(it->second);
        }

        PreparedConvenienceRunStage prepared_stage;

        std::vector<uint64_t> resolved_output_dims;
        const bool requires_broadcast = fusedStageRequiresBroadcastLaunch(
            stage, ordered_inputs, effectiveRequestedOutputShapes, backward_config.has_value(), resolved_output_dims);

        if (!requires_broadcast) {
            if (!stage.flat) {
                throw std::runtime_error("FusedEquation::run found a flat fused stage with no compiled kernel.");
            }

            prepared_stage.expected_output_dims.resize(stage.outputs.size());
            for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
                std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, output_idx, ordered_inputs);
                auto requested_it = effectiveRequestedOutputShapes.find(stage.outputs[output_idx].name);
                if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
                    if (!(ordered_inputs.empty() && output_dims.empty())) {
                        verifyRequestedOutputLayout(requested_it->second, output_dims);
                    }
                    output_dims = requested_it->second;
                }
                prepared_stage.expected_output_dims[output_idx] = std::move(output_dims);
            }

            prepared_stage.compiled_equation =
                selectFlatCompiledEquation(stage, compiled_outputs->signature, maxNumel(prepared_stage.expected_output_dims));
        } else {
            std::vector<ResolvedBroadcastGroup> groups = buildResolvedBroadcastGroups(stage, ordered_inputs);
            if (groups.empty()) {
                throw std::runtime_error("FusedEquation::run expected at least one broadcast group.");
            }

            std::vector<SpecializedBroadcastGroup> specialized_groups;
            specialized_groups.reserve(groups.size());

            prepared_stage.expected_output_dims.resize(stage.outputs.size());

            for (const ResolvedBroadcastGroup& group : groups) {
                specialized_groups.push_back(group.specialized);

                for (uint32_t output_idx : group.specialized.output_indices) {
                    if (output_idx >= prepared_stage.expected_output_dims.size()) {
                        throw std::runtime_error("Broadcast group output index out of range.");
                    }
                    std::vector<uint64_t> output_dims =
                        stage.outputs[output_idx].materialized_layout == MaterializedTensorLayout::Transposed
                            ? resolveOutputDimsForStageOutput(stage, output_idx, ordered_inputs)
                            : group.specialized.output_dims;
                    auto requested_it = effectiveRequestedOutputShapes.find(stage.outputs[output_idx].name);
                    if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
                        if (!(ordered_inputs.empty() && output_dims.empty())) {
                            verifyRequestedOutputLayout(requested_it->second, output_dims);
                        }
                        output_dims = requested_it->second;
                    }
                    prepared_stage.expected_output_dims[output_idx] = std::move(output_dims);
                }
            }

            prepared_stage.compiled_equation =
                EquationCompiler::compileSpecializedBroadcastStage(stage, compiled_outputs->signature, specialized_groups);
        }

        for (const auto& stage_output : stage.outputs) {
            if (expected_output_names.insert(stage_output.name).second) {
                plan->expected_output_names_in_order.push_back(stage_output.name);
            }
        }

        plan->stages.push_back(std::move(prepared_stage));
    }

    convenience_run_plan_cache->put(cache_key, plan);
    return plan;
}

FusedEquation FusedEquation::compile(const PhysicalOutputs& outputs, int device_num) {
    return compileWithOptions(outputs, device_num, false);
}

FusedEquation FusedEquation::compileWithOptions(const PhysicalOutputs& outputs, int device_num, bool use_fast_math) {
    if (device_num < 0) {
        throw std::runtime_error("FusedEquation::compile requires device_num >= 0.");
    }

    if (!outputs.expr) {
        throw std::runtime_error("FusedEquation::compile requires non-null PhysicalOutputs.expr.");
    }

    if (outputs.outputs.empty()) {
        throw std::runtime_error("FusedEquation::compile requires at least one named output.");
    }

    int device_count = 0;
    cudaError_t cuda_status = cudaGetDeviceCount(&device_count);
    if (cuda_status != cudaSuccess) {
        throw std::runtime_error(std::string("cudaGetDeviceCount failed: ") + cudaGetErrorString(cuda_status));
    }

    if (device_num >= device_count) {
        throw std::runtime_error("FusedEquation::compile device_num is out of range.");
    }

    const EquationSignature base_signature = buildSignature(outputs.expr->numInputs(), device_num, use_fast_math);
    return FusedEquation(outputs, device_num, use_fast_math, base_signature);
}

FusedEquation FusedEquation::compileWithOptions(const PhysicalExpression& expr,
                                                     int device_num,
                                                     bool use_fast_math) {
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("FusedEquation::compile PhysicalExpression output_node is out of range.");
    }

    PhysicalOutputs outputs;
    outputs.expr = std::make_shared<PhysicalExpression>(expr);
    outputs.outputs.push_back(NamedOutput{
        .name = "output",
        .node_idx = expr.output_node,
    });

    return compileWithOptions(outputs, device_num, use_fast_math);
}

FusedEquation FusedEquation::compile(const PhysicalExpression& expr, int device_num) {
    return compileWithOptions(expr, device_num, false);
}

static void retainConditionalForwardInputsForBackwardSpecialization(PhysicalOutputs& backward_outputs,
                                                                    const PhysicalOutputs& forward_outputs) {
    if (!forward_outputs.isConditional()) {
        return;
    }
    if (!backward_outputs.expr || !forward_outputs.expr) {
        throw std::runtime_error(
            "Conditional deferred backward specialization requires non-null forward and backward expression metadata.");
    }

    for (const NamedInput& forward_input : forward_outputs.expr->inputs) {
        auto existing = std::find_if(backward_outputs.expr->inputs.begin(),
                                     backward_outputs.expr->inputs.end(),
                                     [&](const NamedInput& input) { return input.name == forward_input.name; });
        if (existing != backward_outputs.expr->inputs.end()) {
            if (existing->kind != forward_input.kind) {
                throw std::runtime_error(
                    "Conditional deferred backward input kind mismatch for forward input: " + forward_input.name);
            }
            continue;
        }

        backward_outputs.expr->inputs.push_back(
            NamedInput{forward_input.name, static_cast<uint32_t>(backward_outputs.expr->inputs.size()), forward_input.kind});
    }
}

FusedEquation FusedEquation::compileBackward(const std::vector<std::string>& wrt_names,
                                             const std::optional<std::string>& upstream_input_name,
                                             bool accumulate_grad_outputs) const {
    PhysicalOutputs backward_outputs =
        buildDeferredShapeBackwardOutputsTemplate(outputs_template, wrt_names, upstream_input_name, accumulate_grad_outputs);
    retainConditionalForwardInputsForBackwardSpecialization(backward_outputs, outputs_template);
    const std::optional<std::unordered_map<std::string, std::string>> upstream_input_names_by_output =
        upstream_input_name.has_value()
            ? std::optional<std::unordered_map<std::string, std::string>>(
                  std::unordered_map<std::string, std::string>{{outputs_template.outputs[0].name, upstream_input_name.value()}})
            : std::nullopt;
    const bool requires_real_forward_execution =
        physicalOutputsRequireLinkedForwardExecution(backward_outputs) ||
        forwardStatefulOpParticipatesInRequestedVjp(outputs_template, wrt_names, upstream_input_names_by_output);
    const EquationSignature backward_signature = buildSignature(backward_outputs.expr->numInputs(), device_num, use_fast_math);
    return FusedEquation(backward_outputs,
                         device_num,
                         use_fast_math,
                         backward_signature,
                         BackwardEquationConfig{
                             .forward_outputs_template = outputs_template,
                             .wrt_names = inferBackwardWrtNamesFromOutputs(backward_outputs),
                             .upstream_input_names_by_output = upstream_input_names_by_output,
                             .accumulate_grad_outputs = accumulate_grad_outputs,
                             .requires_real_forward_execution = requires_real_forward_execution,
                         });
}

FusedEquation FusedEquation::compileBackward(const std::vector<std::string>& wrt_names,
                                             const std::unordered_map<std::string, std::string>& upstream_input_names_by_output,
                                             bool accumulate_grad_outputs) const {
    PhysicalOutputs backward_outputs =
        buildDeferredShapeBackwardOutputsTemplate(outputs_template, wrt_names, upstream_input_names_by_output, accumulate_grad_outputs);
    retainConditionalForwardInputsForBackwardSpecialization(backward_outputs, outputs_template);
    const bool requires_real_forward_execution =
        physicalOutputsRequireLinkedForwardExecution(backward_outputs) ||
        forwardStatefulOpParticipatesInRequestedVjp(outputs_template, wrt_names, upstream_input_names_by_output);
    const EquationSignature backward_signature = buildSignature(backward_outputs.expr->numInputs(), device_num, use_fast_math);
    return FusedEquation(backward_outputs,
                         device_num,
                         use_fast_math,
                         backward_signature,
                         BackwardEquationConfig{
                             .forward_outputs_template = outputs_template,
                             .wrt_names = inferBackwardWrtNamesFromOutputs(backward_outputs),
                             .upstream_input_names_by_output = upstream_input_names_by_output,
                             .accumulate_grad_outputs = accumulate_grad_outputs,
                             .requires_real_forward_execution = requires_real_forward_execution,
                         });
}

bool FusedEquation::resolveLayout(std::vector<Tensor>& inputs, std::vector<uint64_t>& outputDimensions) {
    if (inputs.empty()) {
        outputDimensions.clear();
        return false;
    }

    std::vector<std::vector<uint64_t>> originalInputDimensions;
    originalInputDimensions.reserve(inputs.size());
    for (const Tensor& input : inputs) {
        originalInputDimensions.push_back(input.getDimensions());
    }

    uint64_t maxRank = 0;
    for (const Tensor& input : inputs) {
        const std::vector<uint64_t>& dims = input.getDimensions();
        if (dims.empty())
            throw std::runtime_error("Input tensor has 0 dimensions, which is not supported.");
        maxRank = std::max<uint64_t>(maxRank, dims.size());
    }

    for (Tensor& input : inputs) {
        const std::vector<uint64_t>& oldDims = input.getDimensions();
        if (oldDims.size() == maxRank)
            continue;

        std::vector<uint64_t> paddedDims(maxRank - oldDims.size(), 1);
        paddedDims.insert(paddedDims.end(), oldDims.begin(), oldDims.end());
        input.reshape(paddedDims);
    }

    outputDimensions.clear();
    outputDimensions.assign(maxRank, 1);

    for (uint64_t axis = 0; axis < maxRank; ++axis) {
        uint64_t resolvedDim = 1;

        for (const Tensor& input : inputs) {
            const std::vector<uint64_t>& dims = input.getDimensions();
            uint64_t dim = dims[axis];

            if (dim == 1) {
                continue;
            }

            if (resolvedDim == 1) {
                resolvedDim = dim;
            } else if (resolvedDim != dim) {
                std::ostringstream err;
                err << "Input tensors are not broadcast-compatible at axis " << axis << ". "
                    << "Encountered dimension " << resolvedDim << " and dimension " << dim << ". "
                    << "Input shapes: ";
                for (size_t i = 0; i < inputs.size(); ++i) {
                    const std::vector<uint64_t>& inDims = originalInputDimensions[i];
                    err << "[";
                    for (size_t j = 0; j < inDims.size(); ++j) {
                        err << inDims[j];
                        if (j + 1 < inDims.size())
                            err << ", ";
                    }
                    err << "]";
                    if (i + 1 < inputs.size())
                        err << ", ";
                }
                throw std::runtime_error(err.str());
            }
        }

        outputDimensions[axis] = resolvedDim;
    }

    bool requiresBroadcast = false;
    for (const Tensor& input : inputs) {
        if (input.getDimensions() != outputDimensions) {
            requiresBroadcast = true;
            break;
        }
    }

    return requiresBroadcast;
}

std::unordered_map<uint32_t, RuntimeInputValue> FusedEquation::bindRootInputs(
    const std::unordered_map<std::string, Tensor>& namedInputs,
    const std::unordered_map<std::string, float>& scalar_inputs,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
    const std::unordered_map<std::string, Tensor>* namedOutputs) const {
    std::unordered_map<uint32_t, RuntimeInputValue> values;
    values.reserve(root_inputs.size());

    const std::unordered_set<std::string> accumulation_output_names = backwardAccumulationOutputNames(backward_config);

    std::unordered_set<std::string> expected_input_set;
    expected_input_set.reserve(root_inputs.size());
    std::unordered_set<std::string> expected_scalar_input_set;
    expected_scalar_input_set.reserve(root_inputs.size());
    std::unordered_set<std::string> expected_tensor_scalar_input_set;
    expected_tensor_scalar_input_set.reserve(root_inputs.size());

    for (const NamedInput& input : root_inputs) {
        const bool bind_from_outputs = namedOutputs != nullptr && accumulation_output_names.contains(input.name);
        if (bind_from_outputs) {
            auto output_it = namedOutputs->find(input.name);
            if (output_it == namedOutputs->end()) {
                throw std::runtime_error("Missing required gradient output tensor for accumulation: " + input.name);
            }
            values.emplace(input.slot, output_it->second);
            continue;
        }

        if (input.kind == NamedInput::Kind::Tensor) {
            auto input_it = namedInputs.find(input.name);
            if (input_it == namedInputs.end()) {
                if (backward_config.has_value() && isSavedForwardBackwardInputName(input.name)) {
                    throwMissingBackwardSavedForwardInput(input.name);
                }
                throw std::runtime_error("Missing required fused equation input: " + input.name);
            }
            values.emplace(input.slot, input_it->second);
            expected_input_set.insert(input.name);
        } else if (input.kind == NamedInput::Kind::RuntimeScalarFp32) {
            auto scalar_it = scalar_inputs.find(input.name);
            const float scalar_value = scalar_it == scalar_inputs.end() ? 0.0f : scalar_it->second;
            values.emplace(input.slot, scalar_value);
            if (scalar_it != scalar_inputs.end()) {
                expected_scalar_input_set.insert(input.name);
            }
        } else {
            auto scalar_it = tensor_scalar_inputs.find(input.name);
            if (scalar_it == tensor_scalar_inputs.end()) {
                throw std::runtime_error("Missing required fused equation tensor runtime scalar input: " + input.name);
            }
            values.emplace(input.slot, scalar_it->second);
            expected_tensor_scalar_input_set.insert(input.name);
        }
    }

    for (const auto& [name, _] : namedInputs) {
        if (!expected_input_set.contains(name)) {
            throw std::runtime_error("Unexpected input sent to fused equation: " + name);
        }
    }
    for (const auto& [name, _] : scalar_inputs) {
        if (!expected_scalar_input_set.contains(name)) {
            throw std::runtime_error("Unexpected runtime scalar input sent to fused equation: " + name);
        }
    }
    for (const auto& [name, _] : tensor_scalar_inputs) {
        if (!expected_tensor_scalar_input_set.contains(name)) {
            throw std::runtime_error("Unexpected tensor runtime scalar input sent to fused equation: " + name);
        }
    }
    for (const auto& [name, _] : tensor_scalar_inputs) {
        if (!expected_tensor_scalar_input_set.contains(name)) {
            throw std::runtime_error("Unexpected tensor runtime scalar input sent to fused equation: " + name);
        }
    }

    return values;
}

std::unordered_map<uint32_t, RuntimeInputValue> FusedEquation::bindRootInputsForCompilation(
    const std::unordered_map<std::string, Tensor>& namedInputs,
    const std::unordered_map<std::string, float>& scalar_inputs,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
    const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes) const {
    if (!accumulatesIntoGradOutputs(backward_config)) {
        return bindRootInputs(namedInputs, scalar_inputs, tensor_scalar_inputs);
    }

    std::unordered_map<uint32_t, RuntimeInputValue> values;
    values.reserve(root_inputs.size());

    std::unordered_set<std::string> expected_input_set;
    expected_input_set.reserve(root_inputs.size());
    std::unordered_set<std::string> expected_scalar_input_set;
    expected_scalar_input_set.reserve(root_inputs.size());
    std::unordered_set<std::string> expected_tensor_scalar_input_set;
    expected_tensor_scalar_input_set.reserve(root_inputs.size());

    std::unordered_map<std::string, uint32_t> root_slot_by_name;
    root_slot_by_name.reserve(root_inputs.size());
    for (const NamedInput& input : root_inputs) {
        root_slot_by_name.emplace(input.name, input.slot);
    }

    const auto accumulation_output_names = backwardAccumulationOutputNames(backward_config);

    for (const NamedInput& input : root_inputs) {
        if (accumulation_output_names.contains(input.name)) {
            continue;
        }

        if (input.kind == NamedInput::Kind::Tensor) {
            auto it = namedInputs.find(input.name);
            if (it == namedInputs.end()) {
                if (backward_config.has_value() && isSavedForwardBackwardInputName(input.name)) {
                    throwMissingBackwardSavedForwardInput(input.name);
                }
                throw std::runtime_error("Missing required fused equation input: " + input.name);
            }
            values.emplace(input.slot, it->second);
            expected_input_set.insert(input.name);
        } else if (input.kind == NamedInput::Kind::RuntimeScalarFp32) {
            auto it = scalar_inputs.find(input.name);
            const float scalar_value = it == scalar_inputs.end() ? 0.0f : it->second;
            values.emplace(input.slot, scalar_value);
            if (it != scalar_inputs.end()) {
                expected_scalar_input_set.insert(input.name);
            }
        } else {
            auto it = tensor_scalar_inputs.find(input.name);
            if (it == tensor_scalar_inputs.end()) {
                throw std::runtime_error("Missing required fused equation tensor runtime scalar input: " + input.name);
            }
            values.emplace(input.slot, it->second);
            expected_tensor_scalar_input_set.insert(input.name);
        }
    }

    for (const auto& [name, _] : namedInputs) {
        if (!expected_input_set.contains(name)) {
            throw std::runtime_error("Unexpected input sent to fused equation: " + name);
        }
    }
    for (const auto& [name, _] : scalar_inputs) {
        if (!expected_scalar_input_set.contains(name)) {
            throw std::runtime_error("Unexpected runtime scalar input sent to fused equation: " + name);
        }
    }
    for (const auto& [name, _] : tensor_scalar_inputs) {
        if (!expected_tensor_scalar_input_set.contains(name)) {
            throw std::runtime_error("Unexpected tensor runtime scalar input sent to fused equation: " + name);
        }
    }

    for (const std::string& wrt_name : backward_config->wrt_names) {
        const std::string grad_output_name = wrt_name + "_grad";
        auto slot_it = root_slot_by_name.find(grad_output_name);
        if (slot_it == root_slot_by_name.end()) {
            throw std::runtime_error("Missing backward accumulation root input for output: " + grad_output_name);
        }

        auto forward_input_it = namedInputs.find(wrt_name);
        if (forward_input_it == namedInputs.end()) {
            throw std::runtime_error("Missing forward input required to infer backward accumulation output: " + wrt_name);
        }

        std::vector<uint64_t> dims = forward_input_it->second.getDimensions();
        auto requested_it = requestedOutputShapes.find(grad_output_name);
        if (requested_it != requestedOutputShapes.end() && !requested_it->second.empty()) {
            dims = requested_it->second;
        }

        const std::optional<DataType> preferred_dtype = preferredBackwardGradBufferDType(backward_config.value(), wrt_name);
        const DataType grad_buffer_dtype = preferred_dtype.has_value() ? preferred_dtype.value() : forward_input_it->second.getDataType();
        TensorDescriptor descriptor(grad_buffer_dtype, dims);
        values.emplace(slot_it->second, Tensor(forward_input_it->second.getPlacement(), descriptor));
    }

    return values;
}

std::shared_ptr<StampedEquation> FusedEquation::stampEquation(const std::shared_ptr<CompiledEquation>& compiledEquation,
                                                              const std::vector<std::string>& inputNames,
                                                              std::vector<RuntimeInputValue>& inputs,
                                                              std::vector<Tensor>& outputs,
                                                              const Stream& stream) const {
    if (!compiledEquation) {
        throw std::runtime_error("Cannot stamp an empty compiled equation.");
    }

    if (outputs.size() != compiledEquation->numOutputs()) {
        throw std::runtime_error("Wrong number of outputs passed to FusedEquation::stampEquation.");
    }

    if (inputs.size() != compiledEquation->numInputs()) {
        throw std::runtime_error("Wrong number of inputs passed to FusedEquation::stampEquation.");
    }
    if (inputNames.size() != inputs.size()) {
        throw std::runtime_error("Wrong number of input names passed to FusedEquation::stampEquation.");
    }

    if (outputs.empty()) {
        throw std::runtime_error("FusedEquation::stampEquation requires at least one output tensor.");
    }

    for (uint64_t i = 0; i < inputs.size(); ++i) {
        if (compiledEquation->input_kinds[i] == NamedInput::Kind::Tensor) {
            if (!runtimeInputIsTensor(inputs[i])) {
                throw std::runtime_error("FusedEquation::stampEquation expected tensor input at slot " + std::to_string(i) + ".");
            }
            const StridedSpan input = runtimeInputStridedSpan(inputs[i]);
            if (!input.isInitialized()) {
                throw std::runtime_error("Input tensor is not initialized.");
            }
            if (input.getDataType() != compiledEquation->input_dtypes[i]) {
                throw std::runtime_error("Input tensor data type mismatch.");
            }
            if (input.getPlacement().getDeviceNum() != compiledEquation->deviceNum) {
                throw std::runtime_error("Input tensor GPU mismatch.");
            }
        } else if (compiledEquation->input_kinds[i] == NamedInput::Kind::RuntimeScalarFp32) {
            if (!std::holds_alternative<float>(inputs[i])) {
                throw std::runtime_error("FusedEquation::stampEquation expected runtime scalar input at slot " + std::to_string(i) + ".");
            }
            if (compiledEquation->input_dtypes[i] != DataType::FP32) {
                throw std::runtime_error("Runtime scalar inputs currently require FP32 compiled input dtype.");
            }
        } else {
            if (!runtimeInputIsTensorScalarBinding(inputs[i])) {
                throw std::runtime_error("FusedEquation::stampEquation expected tensor runtime scalar input at slot " + std::to_string(i) +
                                         ".");
            }
            const TensorScalarBinding& binding = runtimeInputTensorScalarBinding(inputs[i]);
            if (!binding.buffer.isInitialized()) {
                throw std::runtime_error("Tensor runtime scalar buffer is not initialized.");
            }
            if (binding.buffer.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
                throw std::runtime_error("Tensor runtime scalar buffer must be on GPU.");
            }
            if (binding.buffer.getPlacement().getDeviceNum() != compiledEquation->deviceNum) {
                throw std::runtime_error("Tensor runtime scalar buffer GPU mismatch.");
            }
            if (binding.sourceDType != compiledEquation->input_dtypes[i]) {
                throw std::runtime_error("Tensor runtime scalar source dtype mismatch.");
            }
            const size_t bytes_needed = binding.byteOffset + dataTypeSizeBytes(binding.sourceDType);
            if (bytes_needed > binding.buffer.getArraySizeInBytes()) {
                throw std::runtime_error("Tensor runtime scalar binding exceeds backing buffer size.");
            }
        }
    }

    for (size_t i = 0; i < outputs.size(); ++i) {
        const Tensor& output = outputs[i];
        if (!output.isInitialized()) {
            throw std::runtime_error("Output tensor is not initialized.");
        }
        if (output.getDescriptor().getDataType() != compiledEquation->output_dtypes[i]) {
            throw std::runtime_error("Output tensor data type mismatch.");
        }
        if (output.getPlacement().getDeviceNum() != compiledEquation->deviceNum) {
            throw std::runtime_error("Output tensor GPU mismatch.");
        }
    }

    return make_shared<StampedEquation>(compiledEquation, inputNames, inputs, outputs, stream);
}

std::shared_ptr<StampedReduction> FusedEquation::stampReduction(const std::shared_ptr<CompiledReduction>& compiledReduction,
                                                                const StridedSpan& input,
                                                                const Stream& stream,
                                                                const std::vector<uint64_t>& requested_output_shape) const {
    return stampReduction(compiledReduction, input, std::nullopt, stream, requested_output_shape);
}

std::shared_ptr<StampedReduction> FusedEquation::stampReduction(const std::shared_ptr<CompiledReduction>& compiledReduction,
                                                                const StridedSpan& input,
                                                                const std::optional<Tensor>& preallocatedOutput,
                                                                const Stream& stream,
                                                                const std::vector<uint64_t>& requested_output_shape) const {
    if (!compiledReduction)
        throw std::runtime_error("Tried to stamp reduction on a non-reduction FusedEquation.");

    if (input.getDataType() != compiledReduction->input_dtype) {
        throw std::runtime_error("Runtime reduction input dtype does not match the compiled reduction input dtype.");
    }
    std::shared_ptr<BuiltReduction> built = StampedEquation::buildReduction(compiledReduction, input, stream.getGpuNum());
    if (built->key.result_kind != ReductionResultKind::Value) {
        throw std::runtime_error("Dense value reduction produced an unexpected reduction result kind.");
    }

    std::vector<uint64_t> resolved_output_dimensions =
        StampedEquation::computeReductionOutputDims(input.getDimensions(), built->key.reduction_axes, built->key.squeeze_axes);

    std::vector<uint64_t> output_dimensions = resolved_output_dimensions;
    if (!requested_output_shape.empty()) {
        verifyRequestedOutputLayout(requested_output_shape, resolved_output_dimensions);
        output_dimensions = requested_output_shape;
    }

    Tensor output;
    if (preallocatedOutput.has_value()) {
        output = preallocatedOutput.value();

        if (output.getPlacement() != input.getPlacement()) {
            throw std::runtime_error("Preallocated reduction output tensor placement does not match the reduction input placement.");
        }

        if (output.getDescriptor().getDataType() != compiledReduction->output_dtype) {
            throw std::runtime_error("Preallocated reduction output tensor dtype does not match the compiled reduction output dtype.");
        }

        verifyRequestedOutputLayout(output.getDimensions(), resolved_output_dimensions);

        if (!requested_output_shape.empty() && output.getDimensions() != output_dimensions) {
            throw std::runtime_error("Preallocated reduction output tensor shape does not match the requested output shape.");
        }
    } else {
        TensorDescriptor outputDescriptor(compiledReduction->output_dtype, output_dimensions);
        output = Tensor(input.getPlacement(), outputDescriptor);
    }

    return make_shared<StampedReduction>(std::move(built), input, output, stream);
}

std::shared_ptr<StampedArgMinMax> FusedEquation::stampArgMinMax(const std::shared_ptr<CompiledArgMinMax>& compiledStage,
                                                                const StridedSpan& input,
                                                                const Stream& stream,
                                                                const std::vector<uint64_t>& requested_output_shape) const {
    return stampArgMinMax(compiledStage, input, std::nullopt, stream, requested_output_shape);
}

std::shared_ptr<StampedArgMinMax> FusedEquation::stampArgMinMax(const std::shared_ptr<CompiledArgMinMax>& compiledStage,
                                                                const StridedSpan& input,
                                                                const std::optional<Tensor>& preallocatedOutput,
                                                                const Stream& stream,
                                                                const std::vector<uint64_t>& requested_output_shape) const {
    if (!compiledStage) {
        throw std::runtime_error("stampArgMinMax requires non-null compiled stage.");
    }
    if (input.getDataType() != compiledStage->input_dtype) {
        throw std::runtime_error("Runtime argmin/argmax input dtype does not match the compiled reduction input dtype.");
    }
    std::shared_ptr<BuiltReduction> built = StampedEquation::buildReduction(compiledStage->op,
                                                                            compiledStage->reduction_axes,
                                                                            compiledStage->squeeze_axes,
                                                                            compiledStage->input_dtype,
                                                                            DataType::FP32,
                                                                            compiledStage->compute_dtype,
                                                                            ReductionResultKind::Indices,
                                                                            input,
                                                                            stream.getGpuNum());
    if (built->key.result_kind != ReductionResultKind::Indices) {
        throw std::runtime_error("Dense argmin/argmax produced an unexpected reduction result kind.");
    }

    std::vector<uint64_t> resolved_output_dimensions =
        StampedEquation::computeReductionOutputDims(input.getDimensions(), built->key.reduction_axes, built->key.squeeze_axes);
    std::vector<uint64_t> output_dimensions = resolved_output_dimensions;
    if (!requested_output_shape.empty()) {
        verifyRequestedOutputLayout(requested_output_shape, resolved_output_dimensions);
        output_dimensions = requested_output_shape;
    }

    Tensor output;
    if (preallocatedOutput.has_value()) {
        output = preallocatedOutput.value();

        if (output.getPlacement() != input.getPlacement()) {
            throw std::runtime_error(
                "Preallocated argmin/argmax output tensor placement does not match the argmin/argmax input placement.");
        }

        if (output.getDescriptor().getDataType() != compiledStage->output_dtype) {
            throw std::runtime_error(
                "Preallocated argmin/argmax output tensor dtype does not match the compiled argmin/argmax output dtype.");
        }

        verifyRequestedOutputLayout(output.getDimensions(), resolved_output_dimensions);

        if (!requested_output_shape.empty() && output.getDimensions() != output_dimensions) {
            throw std::runtime_error("Preallocated argmin/argmax output tensor shape does not match the requested output shape.");
        }
    } else {
        TensorDescriptor outputDescriptor(compiledStage->output_dtype, output_dimensions);
        output = Tensor(input.getPlacement(), outputDescriptor);
    }

    return make_shared<StampedArgMinMax>(std::move(built), input, output, stream);
}

std::shared_ptr<StampedSoftmax> FusedEquation::stampSoftmax(const std::shared_ptr<CompiledSoftmax>& compiledStage,
                                                            const std::vector<Tensor>& inputs,
                                                            const std::optional<Tensor>& preallocatedOutput,
                                                            const Stream& stream,
                                                            const std::vector<uint64_t>& requested_output_shape) const {
    if (!compiledStage) {
        throw std::runtime_error("stampSoftmax requires non-null compiled stage.");
    }
    const size_t expected_inputs = compiledStage->backward ? 3u : (compiledStage->isRagged() ? 2u : 1u);
    if (inputs.size() != expected_inputs) {
        throw std::runtime_error("stampSoftmax input count does not match compiled dense/ragged forward/backward contract.");
    }

    Tensor primaryInput = inputs[0];
    if (primaryInput.getDataType() != compiledStage->input_dtype) {
        throw std::runtime_error(
            "Softmax input dtype does not match the compiled input dtype; implicit dtype adapters are not supported.");
    }

    const std::vector<uint64_t> resolved_output_dimensions = primaryInput.getDimensions();
    std::vector<uint64_t> output_dimensions = resolved_output_dimensions;
    if (!requested_output_shape.empty()) {
        verifyRequestedOutputLayout(requested_output_shape, resolved_output_dimensions);
        output_dimensions = requested_output_shape;
    }

    Tensor output;
    if (preallocatedOutput.has_value()) {
        output = preallocatedOutput.value();
        if (output.getPlacement() != primaryInput.getPlacement()) {
            throw std::runtime_error("Preallocated softmax output tensor placement does not match the softmax input placement.");
        }
        if (output.getDescriptor().getDataType() != compiledStage->output_dtype) {
            throw std::runtime_error("Preallocated softmax output tensor dtype does not match the compiled softmax output dtype.");
        }
        verifyRequestedOutputLayout(output.getDimensions(), resolved_output_dimensions);
        if (!requested_output_shape.empty() && output.getDimensions() != output_dimensions) {
            throw std::runtime_error("Preallocated softmax output tensor shape does not match the requested output shape.");
        }
    } else {
        TensorDescriptor outputDescriptor(compiledStage->output_dtype, output_dimensions);
        output = Tensor(primaryInput.getPlacement(), outputDescriptor);
    }

    if (!compiledStage->isRagged()) {
        std::unique_ptr<BuiltSoftmax> built = StampedEquation::buildSoftmax(compiledStage, primaryInput, output);
        return make_shared<StampedSoftmax>(compiledStage, std::move(built), primaryInput, output, stream);
    }

    const std::vector<uint64_t>& packed_dims = primaryInput.getDimensions();
    if (packed_dims.size() < 2 || packed_dims.front() != compiledStage->ragged_max_active_values) {
        throw std::runtime_error("Ragged Softmax packed input shape does not match max_active_values or lacks a trailing axis.");
    }
    std::vector<uint64_t> trailing_dims(packed_dims.begin() + 1, packed_dims.end());
    if (numelFromDims(trailing_dims) != compiledStage->ragged_elements_per_value) {
        throw std::runtime_error("Ragged Softmax packed trailing shape does not match the row-partition extent metadata.");
    }
    CudnnRaggedSoftmaxDescriptor descriptor;
    descriptor.maxTotalValues = compiledStage->ragged_max_active_values;
    descriptor.trailingDimensions = trailing_dims;
    descriptor.dataType = compiledStage->input_dtype;
    descriptor.kind = compiledStage->algorithm == CUDNN_SOFTMAX_LOG ? CudnnRaggedSoftmaxKind::LogSoftmax
                                                                    : CudnnRaggedSoftmaxKind::Softmax;
    descriptor.debugName = compiledStage->backward ? "expression_ragged_softmax_backward" : "expression_ragged_softmax_forward";
    CudnnRaggedSoftmaxExecutionState state = CudnnRaggedSoftmax::instance().prepare(descriptor, stream);

    if (compiledStage->backward) {
        const Tensor& dy = inputs[1];
        const Tensor& offsets = inputs[2];
        if (dy.getDimensions() != packed_dims || dy.getDataType() != compiledStage->input_dtype) {
            throw std::runtime_error("Ragged Softmax backward dY must match Y shape and dtype.");
        }
        return make_shared<StampedSoftmax>(compiledStage, std::move(state), primaryInput, dy, output, offsets, stream);
    }

    return make_shared<StampedSoftmax>(compiledStage, std::move(state), primaryInput, output, inputs[1], stream);
}

std::shared_ptr<StampedRmsNorm> FusedEquation::stampRmsNorm(const std::shared_ptr<CompiledRmsNorm>& compiledStage,
                                                               Tensor& input,
                                                               Tensor& scale,
                                                               const std::optional<Tensor>& preallocatedOutput,
                                                               const Stream& stream,
                                                               const std::optional<Tensor>& rowPartitionOffsets,
                                                               bool packedTailPreparedExternally) const {
    if (!compiledStage) {
        throw std::runtime_error("stampRmsNorm requires non-null compiled stage.");
    }

    if (input.getDataType() != compiledStage->input_dtype) {
        throw std::runtime_error(
            "RMSNorm input tensor dtype does not match the compiled RMSNorm input dtype. "
            "Thor will not implicitly convert RMSNorm activations during stamping.");
    }
    if (scale.getDataType() != compiledStage->scale_dtype) {
        throw std::runtime_error(
            "RMSNorm scale tensor dtype does not match the compiled RMSNorm scale dtype. "
            "Thor will not implicitly convert RMSNorm parameters during stamping.");
    }

    const Tensor& adaptedInput = input;
    const Tensor& adaptedScale = scale;
    ExprNode rmsNormNode{};
    rmsNormNode.op = ExprOp::RMSNORM;
    rmsNormNode.rms_norm_normalized_feature_count = compiledStage->normalized_feature_count;
    const std::vector<uint64_t> output_dims =
        inferRmsNormOutputDims(rmsNormNode, adaptedInput.getDimensions(), adaptedScale.getDimensions());

    Tensor output;
    if (preallocatedOutput.has_value()) {
        output = preallocatedOutput.value();
        if (output.getPlacement() != adaptedInput.getPlacement()) {
            throw std::runtime_error("Preallocated RMSNorm output tensor placement does not match input placement.");
        }
        if (output.getDescriptor().getDataType() != compiledStage->output_dtype) {
            throw std::runtime_error("Preallocated RMSNorm output tensor dtype does not match compiled output dtype.");
        }
        if (output.getDimensions() != output_dims) {
            throw std::runtime_error("Preallocated RMSNorm output tensor dimensions are incompatible with the RMSNorm output shape.");
        }
    } else {
        TensorDescriptor outputDescriptor(compiledStage->output_dtype, output_dims);
        output = Tensor(adaptedInput.getPlacement(), outputDescriptor);
    }

    return std::make_shared<StampedRmsNorm>(
        compiledStage, adaptedInput, adaptedScale, output, stream, rowPartitionOffsets, nullptr, packedTailPreparedExternally);
}

std::shared_ptr<StampedLayerNorm> FusedEquation::stampLayerNorm(
    const std::shared_ptr<CompiledLayerNorm>& compiledStage,
    Tensor& input,
    Tensor& scale,
    Tensor& bias,
    const std::optional<Tensor>& preallocatedOutput,
    const Stream& stream,
    const std::optional<Tensor>& rowPartitionOffsets) const {
    if (!compiledStage) {
        throw std::runtime_error("stampLayerNorm requires non-null compiled stage.");
    }
    if (input.getDataType() != compiledStage->input_dtype ||
        scale.getDataType() != compiledStage->scale_dtype || bias.getDataType() != compiledStage->bias_dtype) {
        throw std::runtime_error("LayerNorm input/parameter dtype does not match compiled metadata.");
    }
    const std::vector<uint64_t> output_dims =
        inferLayerNormOutputDims(*compiledStage, input.getDimensions(), scale.getDimensions(), bias.getDimensions());

    Tensor output;
    if (preallocatedOutput.has_value()) {
        output = preallocatedOutput.value();
        if (output.getPlacement() != input.getPlacement()) {
            throw std::runtime_error("Preallocated LayerNorm output placement does not match input placement.");
        }
        if (output.getDataType() != compiledStage->output_dtype || output.getDimensions() != output_dims) {
            throw std::runtime_error("Preallocated LayerNorm output does not match compiled dtype/shape.");
        }
    } else {
        output = Tensor(input.getPlacement(), TensorDescriptor(compiledStage->output_dtype, output_dims));
    }
    return std::make_shared<StampedLayerNorm>(compiledStage, input, scale, bias, output, stream, rowPartitionOffsets);
}

std::shared_ptr<StampedLayerNormBackward> FusedEquation::stampLayerNormBackward(
    const std::shared_ptr<CompiledLayerNormBackward>& compiledStage,
    const Tensor& input, const Tensor& scale, const Tensor& dY,
    const std::vector<std::optional<Tensor>>& preallocatedOutputs,
    const Stream& stream, const std::optional<Tensor>& rowPartitionOffsets) const {
    if (!compiledStage || preallocatedOutputs.size() != 3) {
        throw std::runtime_error("LayerNorm backward requires compiled metadata and three semantic output slots.");
    }
    if ((compiledStage->packed_row_capacity != 0) != rowPartitionOffsets.has_value()) {
        throw std::runtime_error("LayerNorm backward packed host-extent binding is incompatible.");
    }
    std::vector<std::vector<uint64_t>> input_dims{input.getDimensions(), scale.getDimensions(), dY.getDimensions()};
    if (rowPartitionOffsets.has_value()) input_dims.push_back(rowPartitionOffsets->getDimensions());
    const std::vector<ExprOp> routes{
        ExprOp::LAYERNORM_BACKWARD_X, ExprOp::LAYERNORM_BACKWARD_SCALE, ExprOp::LAYERNORM_BACKWARD_BIAS};
    std::vector<Tensor> gradients;
    gradients.reserve(3);
    for (size_t i = 0; i < 3; ++i) {
        const std::vector<uint64_t> dims = inferLayerNormBackwardOutputDims(*compiledStage, input_dims, routes[i]);
        const DataType dtype = compiledStage->outputDTypeFor(routes[i]);
        if (preallocatedOutputs[i].has_value()) {
            const Tensor& tensor = preallocatedOutputs[i].value();
            if (tensor.getPlacement() != input.getPlacement() || tensor.getDataType() != dtype ||
                tensor.getDimensions() != dims) {
                throw std::runtime_error("Preallocated LayerNorm backward gradient tensor is incompatible.");
            }
            gradients.push_back(tensor);
        } else {
            // The cuDNN backward ABI always writes all three gradients. Internal
            // scratch outputs are not exposed as requested logical gradients.
            gradients.emplace_back(input.getPlacement(), TensorDescriptor(dtype, dims));
        }
    }
    return std::make_shared<StampedLayerNormBackward>(compiledStage, input, scale, dY,
        gradients[0], gradients[1], gradients[2], stream, rowPartitionOffsets);
}

std::shared_ptr<StampedRmsNormBackward> FusedEquation::stampRmsNormBackward(
    const std::shared_ptr<CompiledRmsNormBackward>& compiledStage,
    const Tensor& input,
    const Tensor& scale,
    const Tensor& dY,
    const std::vector<std::optional<Tensor>>& preallocatedOutputs,
    const Stream& stream,
    const std::optional<Tensor>& rowPartitionOffsets,
    std::shared_ptr<RmsNormForwardState> saved_forward_state,
    bool packedTailsPreparedExternally) const {
    if (!compiledStage) {
        throw std::runtime_error("stampRmsNormBackward requires non-null compiled stage.");
    }
    if (preallocatedOutputs.size() != 2) {
        throw std::runtime_error("stampRmsNormBackward expects semantic dX/dScale preallocation slots.");
    }
    const bool packed = compiledStage->packed_row_capacity != 0;
    if (packed != rowPartitionOffsets.has_value()) {
        throw std::runtime_error(
            "RMSNorm backward row-partition binding does not match the compiled packed-row contract.");
    }
    std::vector<std::vector<uint64_t>> input_dims = {input.getDimensions(), scale.getDimensions(), dY.getDimensions()};
    if (rowPartitionOffsets.has_value()) {
        input_dims.push_back(rowPartitionOffsets->getDimensions());
    }
    const std::vector<uint64_t> dx_dims =
        inferRmsNormBackwardOutputDims(*compiledStage, input_dims, ExprOp::RMSNORM_BACKWARD_X);
    const std::vector<uint64_t> dscale_dims =
        inferRmsNormBackwardOutputDims(*compiledStage, input_dims, ExprOp::RMSNORM_BACKWARD_SCALE);

    auto allocate_or_validate = [&](const std::optional<Tensor>& preallocated,
                                    DataType dtype,
                                    const std::vector<uint64_t>& dims,
                                    const char* name) {
        if (preallocated.has_value()) {
            Tensor tensor = preallocated.value();
            if (tensor.getPlacement() != input.getPlacement() || tensor.getDataType() != dtype || tensor.getDimensions() != dims) {
                throw std::runtime_error(std::string("Preallocated RMSNorm backward ") + name + " tensor is incompatible.");
            }
            return tensor;
        }
        return Tensor(input.getPlacement(), TensorDescriptor(dtype, dims));
    };

    Tensor dX = allocate_or_validate(preallocatedOutputs[0], compiledStage->dx_dtype, dx_dims, "dX");
    Tensor dScale = allocate_or_validate(preallocatedOutputs[1], compiledStage->dscale_dtype, dscale_dims, "dScale");
    // Dense backward has one physical extent. Packed backward pre-warms its finite
    // bucket family in StampedRmsNormBackward instead of building the full-capacity graph.
    (void)compiledStage->descriptorFor(input, scale, dY, dX, dScale);
    if (compiledStage->packed_row_capacity == 0) {
        CudnnRmsNormDescriptor warm_descriptor = compiledStage->descriptorFor(input, scale, dY, dX, dScale);
        CudnnRmsNorm::instance().warmBackward(warm_descriptor, stream.getGpuNum());
    }
    return std::make_shared<StampedRmsNormBackward>(
        compiledStage,
        input,
        scale,
        dY,
        dX,
        dScale,
        stream,
        rowPartitionOffsets,
        std::move(saved_forward_state),
        packedTailsPreparedExternally);
}

std::shared_ptr<StampedConvolution> FusedEquation::stampConvolution(const std::shared_ptr<CompiledConvolution>& compiledStage,
                                                                    Tensor& input,
                                                                    Tensor& filter,
                                                                    const std::optional<Tensor>& preallocatedOutput,
                                                                    const Stream& stream) const {
    if (!compiledStage) {
        throw std::runtime_error("stampConvolution requires non-null compiled stage.");
    }
    if (input.getDataType() != compiledStage->input_dtype) {
        throw std::runtime_error(
            "Convolution input tensor dtype does not match the compiled convolution input dtype. "
            "Thor will not implicitly convert convolution operands during stamping.");
    }
    if (filter.getDataType() != compiledStage->filter_dtype) {
        throw std::runtime_error(
            "Convolution filter tensor dtype does not match the compiled convolution filter dtype. "
            "Thor will not implicitly convert convolution parameters during stamping.");
    }

    const std::vector<std::vector<uint64_t>> stage_input_dims = {input.getDimensions(), filter.getDimensions()};
    const std::vector<uint64_t> output_dims = resolveConvolutionOutputDimsFromInputs(*compiledStage, stage_input_dims);

    Tensor output;
    if (preallocatedOutput.has_value()) {
        output = preallocatedOutput.value();
        if (output.getPlacement() != input.getPlacement()) {
            throw std::runtime_error("Preallocated convolution output tensor placement does not match input placement.");
        }
        if (output.getDescriptor().getDataType() != compiledStage->output_dtype) {
            throw std::runtime_error("Preallocated convolution output tensor dtype does not match compiled output dtype.");
        }
        if (output.getDimensions() != output_dims) {
            throw std::runtime_error(
                "Preallocated convolution output tensor dimensions are incompatible with the convolution output shape.");
        }
    } else {
        TensorDescriptor outputDescriptor(compiledStage->output_dtype, output_dims);
        output = Tensor(input.getPlacement(), outputDescriptor);
    }

    std::shared_ptr<BuiltConvolution> built =
        StampedEquation::buildConvolution(compiledStage, input, filter, output, stream, input.getPlacement().getDeviceNum());

    // Convolution stages always run on their stamping stream, so they share its scratch buffer.
    StageScratch workspace = StageScratch::leased(
        stream, built->workspace_bytes, "convolution_forward", "input=" + input.getDescriptor().toString());

    return std::make_shared<StampedConvolution>(compiledStage, built, input, filter, output, stream, std::move(workspace));
}

std::shared_ptr<StampedConvolutionBackward> FusedEquation::stampConvolutionBackward(
    const std::shared_ptr<CompiledConvolutionBackward>& compiledStage,
    Tensor& input,
    Tensor& grad_output,
    const std::optional<Tensor>& preallocatedOutput,
    const Stream& stream) const {
    if (!compiledStage) {
        throw std::runtime_error("stampConvolutionBackward requires non-null compiled stage.");
    }
    if (input.getDataType() != compiledStage->input_dtype) {
        throw std::runtime_error(
            "Convolution-backward input tensor dtype does not match the compiled input dtype. "
            "Thor will not implicitly convert convolution operands during stamping.");
    }
    if (grad_output.getDataType() != compiledStage->grad_output_dtype) {
        throw std::runtime_error(
            "Convolution-backward gradient tensor dtype does not match the compiled gradient dtype. "
            "Thor will not implicitly convert convolution operands during stamping.");
    }

    const std::vector<std::vector<uint64_t>> stage_input_dims = {input.getDimensions(), grad_output.getDimensions()};
    const std::vector<uint64_t> output_dims = resolveConvolutionBackwardOutputDimsFromInputs(*compiledStage, stage_input_dims);

    Tensor output;
    if (preallocatedOutput.has_value()) {
        output = preallocatedOutput.value();
        if (output.getPlacement() != input.getPlacement()) {
            throw std::runtime_error("Preallocated convolution-backward output tensor placement does not match input placement.");
        }
        if (output.getDescriptor().getDataType() != compiledStage->output_dtype) {
            throw std::runtime_error("Preallocated convolution-backward output tensor dtype does not match compiled output dtype.");
        }
        if (output.getDimensions() != output_dims) {
            throw std::runtime_error(
                "Preallocated convolution-backward output tensor dimensions are incompatible with the convolution-backward output shape.");
        }
    } else {
        TensorDescriptor outputDescriptor(compiledStage->output_dtype, output_dims);
        output = Tensor(input.getPlacement(), outputDescriptor);
    }

    std::shared_ptr<BuiltConvolution> built = StampedEquation::buildConvolutionBackward(
        compiledStage, input, grad_output, output, stream, input.getPlacement().getDeviceNum());

    StageScratch workspace = StageScratch::leased(
        stream, built->workspace_bytes, "convolution_backward", "input=" + input.getDescriptor().toString());

    return std::make_shared<StampedConvolutionBackward>(
        compiledStage, built, input, grad_output, output, stream, std::move(workspace));
}

std::shared_ptr<StampedMatmul> FusedEquation::stampMatmul(const std::shared_ptr<CompiledMatmul>& compiledStage,
                                                          const StridedSpan& lhs,
                                                          const StridedSpan& rhs,
                                                          const std::optional<Tensor>& preallocatedOutput,
                                                          const Stream& stream,
                                                          const std::optional<RuntimeInputValue>& alpha_input,
                                                          const std::optional<RuntimeInputValue>& beta_input,
                                                          const std::optional<std::string>& alpha_runtime_name,
                                                          const std::optional<std::string>& beta_runtime_name,
                                                          const std::optional<Tensor>& epilogue_aux,
                                                          const std::optional<Tensor>& preallocatedBgradOutput,
                                                          const std::optional<Tensor>& rowPartitionOffsets,
                                                          bool packedTailsPreparedExternally,
                                                          const std::optional<MatmulOperands>& group) const {
    if (!compiledStage) {
        throw std::runtime_error("stampMatmul requires non-null compiled stage.");
    }
    if (compiledStage->op != ExprOp::MATMUL) {
        throw std::runtime_error("stampMatmul(lhs, rhs, ...) called for a non-matmul stage.");
    }
    if (group.has_value() && !preallocatedOutput.has_value()) {
        throw std::runtime_error("stampMatmul for one grouped MATMUL group requires the whole output tensor it writes into.");
    }

    if (lhs.getDataType() != compiledStage->lhs_dtype) {
        throw std::runtime_error(
            "Matmul lhs tensor dtype does not match the compiled lhs dtype. "
            "Thor will not implicitly convert matmul operands during stamping.");
    }
    if (rhs.getDataType() != compiledStage->rhs_dtype) {
        throw std::runtime_error(
            "Matmul rhs tensor dtype does not match the compiled rhs dtype. "
            "Thor will not implicitly convert matmul operands or parameter storage during stamping.");
    }

    std::vector<std::vector<uint64_t>> stage_input_dims(2);
    stage_input_dims[0] = lhs.getDimensions();
    stage_input_dims[1] = rhs.getDimensions();

    auto assign_scale_dims = [&](uint32_t slot, const std::optional<RuntimeInputValue>& input, const char* label) {
        if (slot == UINT32_MAX) {
            return;
        }
        if (!input.has_value()) {
            throw std::runtime_error(std::string("Matmul stage missing bound ") + label + " scale input.");
        }
        if (stage_input_dims.size() <= slot) {
            stage_input_dims.resize(slot + 1);
        }
        stage_input_dims[slot] = runtimeInputDims(input.value());
    };

    assign_scale_dims(compiledStage->alpha_input_slot, alpha_input, "alpha");
    assign_scale_dims(compiledStage->beta_input_slot, beta_input, "beta");
    if (compiledStage->epilogue_aux_input_slot != UINT32_MAX) {
        if (!epilogue_aux.has_value()) {
            throw std::runtime_error("Matmul stage missing backward epilogue aux tensor.");
        }
        if (stage_input_dims.size() <= compiledStage->epilogue_aux_input_slot) {
            stage_input_dims.resize(compiledStage->epilogue_aux_input_slot + 1);
        }
        stage_input_dims[compiledStage->epilogue_aux_input_slot] = epilogue_aux->getDimensions();
    }

    const std::vector<uint64_t> output_dims = resolveMatmulOutputDimsFromInputs(*compiledStage, stage_input_dims);

    Tensor output;
    if (preallocatedOutput.has_value()) {
        output = preallocatedOutput.value();
        if (output.getPlacement() != lhs.getPlacement()) {
            throw std::runtime_error("Preallocated matmul output tensor placement does not match the input placement.");
        }
        if (output.getDescriptor().getDataType() != compiledStage->output_dtype) {
            throw std::runtime_error("Preallocated matmul output tensor dtype does not match the compiled output dtype.");
        }
        if (output.getDimensions() != output_dims) {
            throw std::runtime_error("Preallocated matmul output tensor dimensions are incompatible with the matmul output shape.");
        }
    } else {
        TensorDescriptor outputDescriptor(compiledStage->output_dtype, output_dims);
        output = Tensor(lhs.getPlacement(), outputDescriptor);
    }

    std::optional<Tensor> effective_epilogue_aux = epilogue_aux;
    if (compiledStage->forward_epilogue_aux) {
        if (epilogue_aux.has_value()) {
            throw std::runtime_error("Forward MATMUL GELU auxiliary output cannot alias a backward epilogue auxiliary input.");
        }
        if (output_dims.size() != 2 || (output_dims[1] % 8U) != 0U) {
            throw std::runtime_error("Forward MATMUL GELU auxiliary output requires output columns divisible by 8.");
        }
        effective_epilogue_aux = Tensor(lhs.getPlacement(), TensorDescriptor(compiledStage->output_dtype, output_dims));
    }

    std::optional<Tensor> bgrad_output = std::nullopt;
    if (compiledStage->bgrad_output_dtype.has_value()) {
        if (output_dims.size() != 2) {
            throw std::runtime_error("Matmul bias-gradient epilogue requires a rank-2 output matrix.");
        }
        const std::vector<uint64_t> bgrad_dims{output_dims[1]};
        if (preallocatedBgradOutput.has_value()) {
            bgrad_output = preallocatedBgradOutput.value();
            if (bgrad_output->getPlacement() != lhs.getPlacement()) {
                throw std::runtime_error("Preallocated matmul bias-gradient output tensor placement does not match the input placement.");
            }
            if (bgrad_output->getDescriptor().getDataType() != compiledStage->bgrad_output_dtype.value()) {
                throw std::runtime_error("Preallocated matmul bias-gradient output tensor dtype does not match the compiled dtype.");
            }
            if (bgrad_output->getDimensions() != bgrad_dims) {
                throw std::runtime_error("Preallocated matmul bias-gradient output tensor dimensions are incompatible with the output shape.");
            }
        } else {
            bgrad_output = Tensor(lhs.getPlacement(), TensorDescriptor(compiledStage->bgrad_output_dtype.value(), bgrad_dims));
        }
    }

    std::unique_ptr<BuiltMatmul> built = StampedEquation::buildMatmul(compiledStage,
                                                                      lhs,
                                                                      rhs,
                                                                      std::nullopt,
                                                                      output,
                                                                      lhs.getPlacement().getDeviceNum(),
                                                                      effective_epilogue_aux,
                                                                      bgrad_output,
                                                                      group);

    StageScratch workspace = allocateExpressionWorkspace(
        lhs.getPlacement(),
        built->workspace_bytes,
        "matmul",
        "lhs=" + lhs.getDescriptor().toString() + " rhs=" + rhs.getDescriptor().toString() +
            " output=" + output.getDescriptor().toString());

    return make_shared<StampedMatmul>(compiledStage,
                                      std::move(built),
                                      lhs,
                                      rhs,
                                      std::nullopt,
                                      output,
                                      stream,
                                      workspace,
                                      alpha_input,
                                      beta_input,
                                      alpha_runtime_name,
                                      beta_runtime_name,
                                      std::nullopt,
                                      std::nullopt,
                                      std::nullopt,
                                      std::nullopt,
                                      effective_epilogue_aux,
                                      bgrad_output,
                                      rowPartitionOffsets,
                                      packedTailsPreparedExternally,
                                      group);
}

std::shared_ptr<StampedMatmul> FusedEquation::stampMatmul(const std::shared_ptr<CompiledMatmul>& compiledStage,
                                                          Tensor& lhs,
                                                          Tensor& rhs,
                                                          Tensor& addend,
                                                          const std::optional<Tensor>& preallocatedOutput,
                                                          const Stream& stream,
                                                          const std::optional<RuntimeInputValue>& alpha_input,
                                                          const std::optional<RuntimeInputValue>& beta_input,
                                                          const std::optional<std::string>& alpha_runtime_name,
                                                          const std::optional<std::string>& beta_runtime_name,
                                                          const std::optional<Tensor>& epilogue_aux,
                                                          const std::optional<Tensor>& preallocatedBgradOutput,
                                                          const std::optional<Tensor>& rowPartitionOffsets,
                                                          bool packedTailsPreparedExternally) const {
    if (!compiledStage) {
        throw std::runtime_error("stampMatmul requires non-null compiled stage.");
    }
    if (compiledStage->op != ExprOp::GEMM) {
        throw std::runtime_error("stampMatmul(lhs, rhs, addend, ...) called for a non-gemm stage.");
    }

    if (lhs.getDataType() != compiledStage->lhs_dtype) {
        throw std::runtime_error(
            "GEMM lhs tensor dtype does not match the compiled lhs dtype. "
            "Thor will not implicitly convert matmul operands during stamping.");
    }
    if (rhs.getDataType() != compiledStage->rhs_dtype) {
        throw std::runtime_error(
            "GEMM rhs tensor dtype does not match the compiled rhs dtype. "
            "Thor will not implicitly convert matmul operands or parameter storage during stamping.");
    }
    const bool use_bias_epilogue = addend.getDimensions().size() == 1;
    if (use_bias_epilogue && addend.getDataType() != compiledStage->output_dtype) {
        throw std::runtime_error(
            "GEMM bias epilogue requires the bias tensor dtype to match the matmul output dtype; Thor will not insert an implicit conversion for a cuBLASLt bias epilogue.");
    }
    if (!use_bias_epilogue && addend.getDataType() != compiledStage->aux_dtype) {
        throw std::runtime_error(
            "GEMM addend tensor dtype does not match the compiled auxiliary dtype. "
            "Thor will not implicitly convert GEMM operands during stamping.");
    }

    std::vector<std::vector<uint64_t>> stage_input_dims(3);
    stage_input_dims[0] = lhs.getDimensions();
    stage_input_dims[1] = rhs.getDimensions();
    stage_input_dims[2] = addend.getDimensions();

    auto assign_scale_dims = [&](uint32_t slot, const std::optional<RuntimeInputValue>& input, const char* label) {
        if (slot == UINT32_MAX) {
            return;
        }
        if (!input.has_value()) {
            throw std::runtime_error(std::string("Matmul stage missing bound ") + label + " scale input.");
        }
        if (stage_input_dims.size() <= slot) {
            stage_input_dims.resize(slot + 1);
        }
        stage_input_dims[slot] = runtimeInputDims(input.value());
    };

    assign_scale_dims(compiledStage->alpha_input_slot, alpha_input, "alpha");
    assign_scale_dims(compiledStage->beta_input_slot, beta_input, "beta");
    if (compiledStage->epilogue_aux_input_slot != UINT32_MAX) {
        if (!epilogue_aux.has_value()) {
            throw std::runtime_error("Matmul stage missing backward epilogue aux tensor.");
        }
        if (stage_input_dims.size() <= compiledStage->epilogue_aux_input_slot) {
            stage_input_dims.resize(compiledStage->epilogue_aux_input_slot + 1);
        }
        stage_input_dims[compiledStage->epilogue_aux_input_slot] = epilogue_aux->getDimensions();
    }

    const std::vector<uint64_t> output_dims = resolveMatmulOutputDimsFromInputs(*compiledStage, stage_input_dims);

    Tensor output;
    if (preallocatedOutput.has_value()) {
        output = preallocatedOutput.value();
        if (output.getPlacement() != lhs.getPlacement()) {
            throw std::runtime_error("Preallocated gemm output tensor placement does not match the input placement.");
        }
        if (output.getDescriptor().getDataType() != compiledStage->output_dtype) {
            throw std::runtime_error("Preallocated gemm output tensor dtype does not match the compiled output dtype.");
        }
        if (output.getDimensions() != output_dims) {
            throw std::runtime_error("Preallocated gemm output tensor dimensions are incompatible with the gemm output shape.");
        }
    } else {
        TensorDescriptor outputDescriptor(compiledStage->output_dtype, output_dims);
        output = Tensor(lhs.getPlacement(), outputDescriptor);
    }

    std::optional<Tensor> effective_epilogue_aux = epilogue_aux;
    if (compiledStage->forward_epilogue_aux) {
        if (epilogue_aux.has_value()) {
            throw std::runtime_error("Forward MATMUL GELU auxiliary output cannot alias a backward epilogue auxiliary input.");
        }
        if (output_dims.size() != 2 || (output_dims[1] % 8U) != 0U) {
            throw std::runtime_error("Forward MATMUL GELU auxiliary output requires output columns divisible by 8.");
        }
        effective_epilogue_aux = Tensor(lhs.getPlacement(), TensorDescriptor(compiledStage->output_dtype, output_dims));
    }

    std::optional<Tensor> bgrad_output = std::nullopt;
    if (compiledStage->bgrad_output_dtype.has_value()) {
        if (output_dims.size() != 2) {
            throw std::runtime_error("GEMM bias-gradient epilogue requires a rank-2 output matrix.");
        }
        const std::vector<uint64_t> bgrad_dims{output_dims[1]};
        if (preallocatedBgradOutput.has_value()) {
            bgrad_output = preallocatedBgradOutput.value();
            if (bgrad_output->getPlacement() != lhs.getPlacement()) {
                throw std::runtime_error("Preallocated GEMM bias-gradient output tensor placement does not match the input placement.");
            }
            if (bgrad_output->getDescriptor().getDataType() != compiledStage->bgrad_output_dtype.value()) {
                throw std::runtime_error("Preallocated GEMM bias-gradient output tensor dtype does not match the compiled dtype.");
            }
            if (bgrad_output->getDimensions() != bgrad_dims) {
                throw std::runtime_error("Preallocated GEMM bias-gradient output tensor dimensions are incompatible with the output shape.");
            }
        } else {
            bgrad_output = Tensor(lhs.getPlacement(), TensorDescriptor(compiledStage->bgrad_output_dtype.value(), bgrad_dims));
        }
    }

    std::unique_ptr<BuiltMatmul> built = StampedEquation::buildMatmul(compiledStage,
                                                                      lhs,
                                                                      rhs,
                                                                      std::optional<Tensor>(addend),
                                                                      output,
                                                                      lhs.getPlacement().getDeviceNum(),
                                                                      effective_epilogue_aux,
                                                                      bgrad_output);

    StageScratch workspace = allocateExpressionWorkspace(
        lhs.getPlacement(),
        built->workspace_bytes,
        "matmul",
        "lhs=" + lhs.getDescriptor().toString() + " rhs=" + rhs.getDescriptor().toString() +
            " output=" + output.getDescriptor().toString());

    std::optional<Tensor> alpha_device_scratch = std::nullopt;
    std::optional<Tensor> beta_device_scratch = std::nullopt;
    std::optional<Tensor> alpha_host_scratch = std::nullopt;
    std::optional<Tensor> beta_host_scratch = std::nullopt;
    const bool any_device_scale_scratch_required = optionalRuntimeInputIsTensorLike(alpha_input) ||
                                                  optionalRuntimeInputIsTensorLike(beta_input) ||
                                                  alpha_runtime_name.has_value() || beta_runtime_name.has_value();
    if (any_device_scale_scratch_required) {
        TensorDescriptor scalarDescriptor(DataType::FP32, {1});
        alpha_device_scratch = Tensor(lhs.getPlacement(), scalarDescriptor);
        beta_device_scratch = Tensor(lhs.getPlacement(), scalarDescriptor);
        const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU, 0);
        alpha_host_scratch = Tensor(cpuPlacement, scalarDescriptor);
        beta_host_scratch = Tensor(cpuPlacement, scalarDescriptor);
    }

    return make_shared<StampedMatmul>(compiledStage,
                                      std::move(built),
                                      lhs,
                                      rhs,
                                      std::optional<Tensor>(addend),
                                      output,
                                      stream,
                                      workspace,
                                      alpha_input,
                                      beta_input,
                                      alpha_runtime_name,
                                      beta_runtime_name,
                                      alpha_device_scratch,
                                      beta_device_scratch,
                                      alpha_host_scratch,
                                      beta_host_scratch,
                                      effective_epilogue_aux,
                                      bgrad_output,
                                      rowPartitionOffsets,
                                      packedTailsPreparedExternally);
}

static CudnnRaggedAttentionScratch makeRaggedAttentionScratch(const TensorPlacement& placement, uint64_t batchSize) {
    if (batchSize == 0) {
        throw std::runtime_error("Ragged attention scratch requires a non-zero batch size.");
    }
    return CudnnRaggedAttentionScratch{
        .seqLenQ = Tensor(placement, TensorDescriptor(DataType::INT32, {batchSize})),
        .seqLenKv = Tensor(placement, TensorDescriptor(DataType::INT32, {batchSize})),
        .qElementOffsets = Tensor(placement, TensorDescriptor(DataType::INT32, {batchSize + 1})),
        .kElementOffsets = Tensor(placement, TensorDescriptor(DataType::INT32, {batchSize + 1})),
        .vElementOffsets = Tensor(placement, TensorDescriptor(DataType::INT32, {batchSize + 1})),
        .oElementOffsets = Tensor(placement, TensorDescriptor(DataType::INT32, {batchSize + 1})),
    };
}

std::shared_ptr<StampedAttention> FusedEquation::stampAttention(const std::shared_ptr<CompiledAttention>& compiledStage,
                                                                const Tensor& q,
                                                                const Tensor& k,
                                                                const Tensor& v,
                                                                const std::optional<Tensor>& bias,
                                                                const std::optional<Tensor>& seq_len_q,
                                                                const std::optional<Tensor>& seq_len_kv,
                                                                const std::optional<Tensor>& q_ragged_offsets,
                                                                const std::optional<Tensor>& kv_ragged_offsets,
                                                                const std::optional<Tensor>& page_table_k,
                                                                const std::optional<Tensor>& page_table_v,
                                                                const std::optional<Tensor>& dropout_seed,
                                                                const std::optional<Tensor>& dropout_offset,
                                                                const std::optional<Tensor>& descale_q,
                                                                const std::optional<Tensor>& descale_k,
                                                                const std::optional<Tensor>& descale_v,
                                                                const std::optional<Tensor>& descale_s,
                                                                const std::optional<Tensor>& scale_s,
                                                                const std::optional<Tensor>& scale_o,
                                                                const std::optional<Tensor>& amax_s,
                                                                const std::optional<Tensor>& amax_o,
                                                                std::optional<Tensor> preallocatedOutput,
                                                                const Stream& stream,
                                                                std::shared_ptr<AttentionForwardState> forward_state) const {
    if (!compiledStage) {
        throw std::runtime_error("stampAttention requires non-null compiled stage.");
    }

    if (q.getDataType() != compiledStage->output_dtype || k.getDataType() != compiledStage->output_dtype ||
        v.getDataType() != compiledStage->output_dtype) {
        throw std::runtime_error(
            "Attention q/k/v tensor dtypes must match the compiled attention output dtype exactly. "
            "Thor will not implicitly convert attention operands during stamping.");
    }
    std::optional<Tensor> boundBias = std::nullopt;
    if (compiledStage->use_bias) {
        if (!bias.has_value()) {
            throw std::runtime_error("stampAttention requires an additive bias tensor for this compiled stage.");
        }
        boundBias = bias.value();
    }

    std::vector<std::vector<uint64_t>> stage_input_dims{q.getDimensions(), k.getDimensions(), v.getDimensions()};
    if (compiledStage->use_bias && boundBias.has_value()) {
        stage_input_dims.push_back(boundBias->getDimensions());
    }
    if (compiledStage->use_padding_mask) {
        if (!seq_len_q.has_value() || !seq_len_kv.has_value()) {
            throw std::runtime_error("stampAttention requires q/kv sequence length tensors for padding-mask attention.");
        }
        stage_input_dims.push_back(seq_len_q->getDimensions());
        stage_input_dims.push_back(seq_len_kv->getDimensions());
    }
    if (compiledStage->use_ragged_offsets) {
        if (!q_ragged_offsets.has_value() || !kv_ragged_offsets.has_value()) {
            throw std::runtime_error("stampAttention requires q/kv ragged offset tensors for ragged attention.");
        }
        stage_input_dims.push_back(q_ragged_offsets->getDimensions());
        stage_input_dims.push_back(kv_ragged_offsets->getDimensions());
    }
    if (compiledStage->use_paged_kv_cache) {
        if (!page_table_k.has_value() || !page_table_v.has_value()) {
            throw std::runtime_error("stampAttention requires K/V page-table tensors for paged KV attention.");
        }
        stage_input_dims.push_back(page_table_k->getDimensions());
        stage_input_dims.push_back(page_table_v->getDimensions());
    }
    if (compiledStage->dropout_probability > 0.0f) {
        if (!dropout_seed.has_value() || !dropout_offset.has_value()) {
            throw std::runtime_error("stampAttention requires dropout seed/offset tensors for attention dropout.");
        }
        stage_input_dims.push_back(dropout_seed->getDimensions());
        stage_input_dims.push_back(dropout_offset->getDimensions());
    }
    if (compiledStage->use_fp8_forward_scaling) {
        if (!descale_q.has_value() || !descale_k.has_value() || !descale_v.has_value() || !descale_s.has_value() || !scale_s.has_value() ||
            !scale_o.has_value() || !amax_s.has_value() || !amax_o.has_value()) {
            throw std::runtime_error("stampAttention requires FP8 descale/scale/amax tensors for this compiled stage.");
        }
        stage_input_dims.push_back(descale_q->getDimensions());
        stage_input_dims.push_back(descale_k->getDimensions());
        stage_input_dims.push_back(descale_v->getDimensions());
        stage_input_dims.push_back(descale_s->getDimensions());
        stage_input_dims.push_back(scale_s->getDimensions());
        stage_input_dims.push_back(scale_o->getDimensions());
        stage_input_dims.push_back(amax_s->getDimensions());
        stage_input_dims.push_back(amax_o->getDimensions());
    }
    const std::vector<uint64_t> output_dims = resolveAttentionOutputDimsFromInputs(*compiledStage, stage_input_dims);
    uint64_t raggedBatchSize = 0;
    if (compiledStage->use_ragged_offsets) {
        if (!q_ragged_offsets.has_value() || !kv_ragged_offsets.has_value()) {
            throw std::runtime_error("stampAttention requires q/kv ragged offset tensors for ragged attention.");
        }
        const auto& qOffsetDims = q_ragged_offsets->getDimensions();
        const auto& kvOffsetDims = kv_ragged_offsets->getDimensions();
        if (qOffsetDims.size() != 1 || qOffsetDims != kvOffsetDims || qOffsetDims.at(0) < 2) {
            throw std::runtime_error("Attention ragged q/kv row partitions must both have shape [B+1].");
        }
        raggedBatchSize = qOffsetDims.at(0) - 1;
    }
    const bool queryPackedRagged = compiledStage->use_ragged_offsets && q.getDimensions().size() == 3;
    const bool kvPackedRagged = compiledStage->use_ragged_offsets && k.getDimensions().size() == 3;
    const AttentionTensorLogicalDims qLogical = queryPackedRagged
                                                     ? packedRaggedAttentionDims(q.getDimensions(),
                                                                                 raggedBatchSize,
                                                                                 compiledStage->ragged_query_max_sequence_length,
                                                                                 compiledStage->q_layout,
                                                                                 "q")
                                                     : logicalAttentionDims(q.getDimensions(), compiledStage->q_layout, "q");
    const AttentionTensorLogicalDims kLogical = kvPackedRagged
                                                     ? packedRaggedAttentionDims(k.getDimensions(),
                                                                                 raggedBatchSize,
                                                                                 compiledStage->ragged_kv_max_sequence_length,
                                                                                 compiledStage->k_layout,
                                                                                 "k")
                                                     : logicalAttentionDims(k.getDimensions(), compiledStage->k_layout, "k");
    const AttentionTensorLogicalDims vLogical = kvPackedRagged
                                                     ? packedRaggedAttentionDims(v.getDimensions(),
                                                                                 raggedBatchSize,
                                                                                 compiledStage->ragged_kv_max_sequence_length,
                                                                                 compiledStage->v_layout,
                                                                                 "v")
                                                     : logicalAttentionDims(v.getDimensions(), compiledStage->v_layout, "v");
    std::optional<CudnnRaggedAttentionScratch> raggedScratch = std::nullopt;
    if (compiledStage->use_ragged_offsets) {
        raggedScratch = makeRaggedAttentionScratch(q.getPlacement(), raggedBatchSize);
    }

    Tensor output;
    if (preallocatedOutput.has_value()) {
        output = preallocatedOutput.value();
        if (output.getPlacement() != q.getPlacement()) {
            throw std::runtime_error("Preallocated attention output tensor placement does not match the input placement.");
        }
        if (output.getDescriptor().getDataType() != compiledStage->output_dtype) {
            throw std::runtime_error("Preallocated attention output tensor dtype does not match the compiled output dtype.");
        }
        if (output.getDimensions() != output_dims) {
            throw std::runtime_error("Preallocated attention output tensor dimensions are incompatible with the attention output shape.");
        }
    } else {
        TensorDescriptor outputDescriptor(compiledStage->output_dtype, output_dims);
        output = Tensor(q.getPlacement(), outputDescriptor);
    }

    if (compiledStage->use_padding_mask) {
        auto validate_seq_len = [&](const std::optional<Tensor>& tensor, const char* label) {
            if (!tensor.has_value()) {
                throw std::runtime_error(std::string("Attention padding-mask missing ") + label + " tensor.");
            }
            if (tensor->getPlacement() != q.getPlacement()) {
                throw std::runtime_error(std::string("Attention padding-mask ") + label + " placement must match q.");
            }
            if (tensor->getDataType() != DataType::INT32) {
                throw std::runtime_error(std::string("Attention padding-mask ") + label + " dtype must be INT32.");
            }
            if (tensor->getDimensions() != std::vector<uint64_t>{qLogical.batch}) {
                throw std::runtime_error(std::string("Attention padding-mask ") + label + " shape must be [B].");
            }
        };
        validate_seq_len(seq_len_q, "q_seq_len");
        validate_seq_len(seq_len_kv, "kv_seq_len");
    }
    if (compiledStage->use_ragged_offsets) {
        auto validate_ragged_offset = [&](const std::optional<Tensor>& tensor, const char* label) {
            if (!tensor.has_value()) {
                throw std::runtime_error(std::string("Attention ragged missing ") + label + " tensor.");
            }
            if (tensor->getPlacement() != q.getPlacement()) {
                throw std::runtime_error(std::string("Attention ragged ") + label + " placement must match q.");
            }
            if (!isCanonicalRowPartitionOffsetDataType(tensor->getDataType())) {
                throw std::runtime_error(std::string("Attention ragged ") + label +
                                         " must use canonical UINT32 or UINT64 row-partition offsets.");
            }
            if (tensor->getDimensions() != std::vector<uint64_t>{qLogical.batch + 1}) {
                throw std::runtime_error(std::string("Attention ragged ") + label + " shape must be [B + 1].");
            }
        };
        validate_ragged_offset(q_ragged_offsets, "q_offsets");
        validate_ragged_offset(kv_ragged_offsets, "kv_offsets");
    }
    if (compiledStage->use_paged_kv_cache) {
        auto validate_page_table = [&](const std::optional<Tensor>& tensor, const char* label) {
            if (!tensor.has_value()) {
                throw std::runtime_error(std::string("Attention paged KV missing ") + label + " tensor.");
            }
            if (tensor->getPlacement() != q.getPlacement()) {
                throw std::runtime_error(std::string("Attention paged KV ") + label + " placement must match q.");
            }
            if (tensor->getDataType() != DataType::INT32) {
                throw std::runtime_error(std::string("Attention paged KV ") + label + " dtype must be INT32.");
            }
            if (compiledStage->paged_kv_max_sequence_length <= 0) {
                throw std::runtime_error("Attention paged KV max sequence length must be positive.");
            }
            const uint64_t max_kv = static_cast<uint64_t>(compiledStage->paged_kv_max_sequence_length);
            const uint64_t block_size = std::string(label).find("page_table_v") != std::string::npos ? vLogical.sequence_length
                                                                                                     : kLogical.sequence_length;
            const std::vector<uint64_t> expected{qLogical.batch, 1, ceilDivPositive(max_kv, block_size), 1};
            if (tensor->getDimensions() != expected) {
                throw std::runtime_error(std::string("Attention paged KV ") + label + " shape must be [B,1,ceil(Skv/block),1].");
            }
        };
        validate_page_table(page_table_k, "page_table_k");
        validate_page_table(page_table_v, "page_table_v");
    }
    if (compiledStage->dropout_probability > 0.0f) {
        auto validate_dropout_scalar = [&](const std::optional<Tensor>& tensor, const char* label) {
            if (!tensor.has_value()) {
                throw std::runtime_error(std::string("Attention dropout missing ") + label + " tensor.");
            }
            if (tensor->getPlacement() != q.getPlacement()) {
                throw std::runtime_error(std::string("Attention dropout ") + label + " placement must match q.");
            }
            if (tensor->getDataType() != DataType::INT64) {
                throw std::runtime_error(std::string("Attention dropout ") + label + " dtype must be INT64.");
            }
            if (tensor->getDimensions() != std::vector<uint64_t>{1, 1, 1, 1}) {
                throw std::runtime_error(std::string("Attention dropout ") + label + " shape must be [1,1,1,1].");
            }
        };
        validate_dropout_scalar(dropout_seed, "seed");
        validate_dropout_scalar(dropout_offset, "offset");
    }
    if (compiledStage->use_fp8_forward_scaling) {
        auto validate_fp8_scalar = [&](const std::optional<Tensor>& tensor, const char* label) {
            if (!tensor.has_value()) {
                throw std::runtime_error(std::string("Attention FP8 missing ") + label + " tensor.");
            }
            if (tensor->getPlacement() != q.getPlacement()) {
                throw std::runtime_error(std::string("Attention FP8 ") + label + " placement must match q.");
            }
            if (tensor->getDataType() != DataType::FP32) {
                throw std::runtime_error(std::string("Attention FP8 ") + label + " dtype must be FP32.");
            }
            if (tensor->getDimensions() != std::vector<uint64_t>{1, 1, 1, 1}) {
                throw std::runtime_error(std::string("Attention FP8 ") + label + " shape must be [1,1,1,1].");
            }
        };
        validate_fp8_scalar(descale_q, "descale_q");
        validate_fp8_scalar(descale_k, "descale_k");
        validate_fp8_scalar(descale_v, "descale_v");
        validate_fp8_scalar(descale_s, "descale_s");
        validate_fp8_scalar(scale_s, "scale_s");
        validate_fp8_scalar(scale_o, "scale_o");
        validate_fp8_scalar(amax_s, "amax_s");
        validate_fp8_scalar(amax_o, "amax_o");
    }

    // Build and validate the cuDNN descriptor during stamping so shape/layout errors fail before execution.
    (void)compiledStage->descriptorFor(q, k, v, output, raggedBatchSize);
    if (compiledStage->use_bias && boundBias.has_value()) {
        if (!isAllowedAttentionBiasDims(boundBias->getDimensions(), qLogical.batch, qLogical.heads, qLogical.sequence_length, kLogical.sequence_length)) {
            throw std::runtime_error("Attention additive bias must have shape " +
                                     attentionBiasShapeDescription(qLogical.batch, qLogical.heads, qLogical.sequence_length, kLogical.sequence_length) + ".");
        }
        if (boundBias->getDataType() != compiledStage->compute_dtype) {
            throw std::runtime_error(
                "Attention additive bias dtype must match attention compute dtype; Thor does not insert hidden bias dtype conversions for "
                "cuDNN attention.");
        }
    }

    if (forward_state) {
        forward_state->output = output;
        forward_state->has_valid_stats = false;
    }

    return make_shared<StampedAttention>(compiledStage,
                                         q,
                                         k,
                                         v,
                                         boundBias,
                                         seq_len_q,
                                         seq_len_kv,
                                         q_ragged_offsets,
                                         kv_ragged_offsets,
                                         raggedScratch,
                                         page_table_k,
                                         page_table_v,
                                         dropout_seed,
                                         dropout_offset,
                                         descale_q,
                                         descale_k,
                                         descale_v,
                                         descale_s,
                                         scale_s,
                                         scale_o,
                                         amax_s,
                                         amax_o,
                                         output,
                                         stream,
                                         std::move(forward_state));
}

std::shared_ptr<StampedAttentionBackward> FusedEquation::stampAttentionBackward(
    const std::shared_ptr<CompiledAttentionBackward>& compiledStage,
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& seq_len_q,
    const std::optional<Tensor>& seq_len_kv,
    const std::optional<Tensor>& q_ragged_offsets,
    const std::optional<Tensor>& kv_ragged_offsets,
    const std::optional<Tensor>& dropout_seed,
    const std::optional<Tensor>& dropout_offset,
    const Tensor& dO,
    const std::vector<std::optional<Tensor>>& preallocatedOutputs,
    const Stream& stream,
    std::shared_ptr<AttentionForwardState> saved_forward_state) const {
    if (!compiledStage) {
        throw std::runtime_error("stampAttentionBackward requires non-null compiled stage.");
    }

    if (q.getDataType() != compiledStage->dQ_dtype || k.getDataType() != compiledStage->dK_dtype ||
        v.getDataType() != compiledStage->dV_dtype) {
        throw std::runtime_error(
            "Attention-backward q/k/v tensor dtypes must match the compiled gradient dtypes exactly. "
            "Thor will not implicitly convert attention operands during stamping.");
    }
    if (dO.getDataType() != q.getDataType()) {
        throw std::runtime_error(
            "Attention-backward dO dtype must match q/k/v for the current cuDNN path. "
            "Thor will not implicitly convert attention gradients during stamping.");
    }
    std::optional<Tensor> boundBias = std::nullopt;
    if (compiledStage->use_bias) {
        if (!bias.has_value()) {
            throw std::runtime_error("stampAttentionBackward requires an additive bias tensor for this compiled stage.");
        }
        boundBias = bias.value();
    }

    std::vector<std::vector<uint64_t>> stage_input_dims{
        q.getDimensions(), k.getDimensions(), v.getDimensions(), dO.getDimensions()};
    std::vector<std::vector<uint64_t>> forward_input_dims{stage_input_dims[0], stage_input_dims[1], stage_input_dims[2]};
    if (compiledStage->use_bias) {
        forward_input_dims.push_back(boundBias->getDimensions());
        stage_input_dims.push_back(boundBias->getDimensions());
    }
    if (compiledStage->use_padding_mask) {
        if (!seq_len_q.has_value() || !seq_len_kv.has_value()) {
            throw std::runtime_error("stampAttentionBackward requires q/kv sequence length tensors for padding-mask attention.");
        }
        forward_input_dims.push_back(seq_len_q->getDimensions());
        forward_input_dims.push_back(seq_len_kv->getDimensions());
        stage_input_dims.push_back(seq_len_q->getDimensions());
        stage_input_dims.push_back(seq_len_kv->getDimensions());
    }
    if (compiledStage->use_ragged_offsets) {
        if (!q_ragged_offsets.has_value() || !kv_ragged_offsets.has_value()) {
            throw std::runtime_error("stampAttentionBackward requires q/kv ragged offset tensors for ragged attention.");
        }
        forward_input_dims.push_back(q_ragged_offsets->getDimensions());
        forward_input_dims.push_back(kv_ragged_offsets->getDimensions());
        stage_input_dims.push_back(q_ragged_offsets->getDimensions());
        stage_input_dims.push_back(kv_ragged_offsets->getDimensions());
    }
    if (compiledStage->dropout_probability > 0.0f) {
        if (!dropout_seed.has_value() || !dropout_offset.has_value()) {
            throw std::runtime_error("stampAttentionBackward requires dropout seed/offset tensors for attention dropout.");
        }
        forward_input_dims.push_back(dropout_seed->getDimensions());
        forward_input_dims.push_back(dropout_offset->getDimensions());
        stage_input_dims.push_back(dropout_seed->getDimensions());
        stage_input_dims.push_back(dropout_offset->getDimensions());
    }
    const std::vector<uint64_t> o_dims = resolveAttentionOutputDimsFromInputs(
        makeForwardAttentionView(*compiledStage, dO.getDataType(), ".stats_forward"), forward_input_dims);
    uint64_t raggedBatchSize = 0;
    if (compiledStage->use_ragged_offsets) {
        if (!q_ragged_offsets.has_value() || !kv_ragged_offsets.has_value()) {
            throw std::runtime_error("stampAttentionBackward requires q/kv ragged offset tensors for ragged attention.");
        }
        const auto& qOffsetDims = q_ragged_offsets->getDimensions();
        const auto& kvOffsetDims = kv_ragged_offsets->getDimensions();
        if (qOffsetDims.size() != 1 || qOffsetDims != kvOffsetDims || qOffsetDims.at(0) < 2) {
            throw std::runtime_error("Attention-backward ragged q/kv row partitions must both have shape [B+1].");
        }
        raggedBatchSize = qOffsetDims.at(0) - 1;
    }
    const bool queryPackedRagged = compiledStage->use_ragged_offsets && q.getDimensions().size() == 3;
    const bool kvPackedRagged = compiledStage->use_ragged_offsets && k.getDimensions().size() == 3;
    const AttentionTensorLogicalDims qLogical = queryPackedRagged
                                                     ? packedRaggedAttentionDims(q.getDimensions(),
                                                                                 raggedBatchSize,
                                                                                 compiledStage->ragged_query_max_sequence_length,
                                                                                 compiledStage->q_layout,
                                                                                 "q")
                                                     : logicalAttentionDims(q.getDimensions(), compiledStage->q_layout, "q");
    const AttentionTensorLogicalDims kLogical = kvPackedRagged
                                                     ? packedRaggedAttentionDims(k.getDimensions(),
                                                                                 raggedBatchSize,
                                                                                 compiledStage->ragged_kv_max_sequence_length,
                                                                                 compiledStage->k_layout,
                                                                                 "k")
                                                     : logicalAttentionDims(k.getDimensions(), compiledStage->k_layout, "k");
    std::optional<CudnnRaggedAttentionScratch> raggedScratch = std::nullopt;
    if (compiledStage->use_ragged_offsets) {
        raggedScratch = makeRaggedAttentionScratch(q.getPlacement(), raggedBatchSize);
    }
    if (dO.getDimensions() != o_dims) {
        throw std::runtime_error("Attention-backward dO dimensions do not match the corresponding forward attention output shape.");
    }

    auto make_or_validate_output = [&](size_t idx, DataType dtype, const std::vector<uint64_t>& dims, const char* label) {
        if (idx < preallocatedOutputs.size() && preallocatedOutputs[idx].has_value()) {
            Tensor out = preallocatedOutputs[idx].value();
            if (out.getPlacement() != q.getPlacement()) {
                throw std::runtime_error(std::string("Preallocated attention-backward ") + label +
                                         " placement does not match q placement.");
            }
            if (out.getDescriptor().getDataType() != dtype) {
                throw std::runtime_error(std::string("Preallocated attention-backward ") + label + " dtype does not match compiled dtype.");
            }
            if (out.getDimensions() != dims) {
                throw std::runtime_error(std::string("Preallocated attention-backward ") + label + " dimensions are incompatible.");
            }
            return out;
        }
        return Tensor(q.getPlacement(), TensorDescriptor(dtype, dims));
    };

    Tensor dQ = make_or_validate_output(0, compiledStage->dQ_dtype, q.getDimensions(), "dQ");
    Tensor dK = make_or_validate_output(1, compiledStage->dK_dtype, k.getDimensions(), "dK");
    Tensor dV = make_or_validate_output(2, compiledStage->dV_dtype, v.getDimensions(), "dV");
    Tensor oScratch(q.getPlacement(), TensorDescriptor(dO.getDataType(), o_dims));
    Tensor stats(q.getPlacement(),
                 TensorDescriptor(DataType::FP32, {qLogical.batch, qLogical.heads, qLogical.sequence_length, 1}));
    const std::vector<uint64_t> denseBiasDims{qLogical.batch, qLogical.heads, qLogical.sequence_length, kLogical.sequence_length};
    std::optional<Tensor> dBiasScratch = std::nullopt;
    if (compiledStage->use_bias) {
        dBiasScratch = make_or_validate_output(3, q.getDataType(), denseBiasDims, "dBias");
    }

    if (compiledStage->use_padding_mask) {
        auto validate_seq_len = [&](const std::optional<Tensor>& tensor, const char* label) {
            if (!tensor.has_value()) {
                throw std::runtime_error(std::string("Attention-backward padding-mask missing ") + label + " tensor.");
            }
            if (tensor->getPlacement() != q.getPlacement()) {
                throw std::runtime_error(std::string("Attention-backward padding-mask ") + label + " placement must match q.");
            }
            if (tensor->getDataType() != DataType::INT32) {
                throw std::runtime_error(std::string("Attention-backward padding-mask ") + label + " dtype must be INT32.");
            }
            if (tensor->getDimensions() != std::vector<uint64_t>{qLogical.batch}) {
                throw std::runtime_error(std::string("Attention-backward padding-mask ") + label + " shape must be [B].");
            }
        };
        validate_seq_len(seq_len_q, "q_seq_len");
        validate_seq_len(seq_len_kv, "kv_seq_len");
    }
    if (compiledStage->use_ragged_offsets) {
        auto validate_ragged_offset = [&](const std::optional<Tensor>& tensor, const char* label) {
            if (!tensor.has_value()) {
                throw std::runtime_error(std::string("Attention-backward ragged missing ") + label + " tensor.");
            }
            if (tensor->getPlacement() != q.getPlacement()) {
                throw std::runtime_error(std::string("Attention-backward ragged ") + label + " placement must match q.");
            }
            if (!isCanonicalRowPartitionOffsetDataType(tensor->getDataType())) {
                throw std::runtime_error(std::string("Attention-backward ragged ") + label +
                                         " must use canonical UINT32 or UINT64 row-partition offsets.");
            }
            if (tensor->getDimensions() != std::vector<uint64_t>{qLogical.batch + 1}) {
                throw std::runtime_error(std::string("Attention-backward ragged ") + label + " shape must be [B + 1].");
            }
        };
        validate_ragged_offset(q_ragged_offsets, "q_offsets");
        validate_ragged_offset(kv_ragged_offsets, "kv_offsets");
    }
    if (compiledStage->dropout_probability > 0.0f) {
        auto validate_dropout_scalar = [&](const std::optional<Tensor>& tensor, const char* label) {
            if (!tensor.has_value()) {
                throw std::runtime_error(std::string("Attention-backward dropout missing ") + label + " tensor.");
            }
            if (tensor->getPlacement() != q.getPlacement()) {
                throw std::runtime_error(std::string("Attention-backward dropout ") + label + " placement must match q.");
            }
            if (tensor->getDataType() != DataType::INT64) {
                throw std::runtime_error(std::string("Attention-backward dropout ") + label + " dtype must be INT64.");
            }
            if (tensor->getDimensions() != std::vector<uint64_t>{1, 1, 1, 1}) {
                throw std::runtime_error(std::string("Attention-backward dropout ") + label + " shape must be [1,1,1,1].");
            }
        };
        validate_dropout_scalar(dropout_seed, "seed");
        validate_dropout_scalar(dropout_offset, "offset");
    }

    (void)compiledStage->descriptorFor(q, k, v, oScratch, raggedBatchSize);
    if (compiledStage->use_bias && boundBias.has_value()) {
        if (!isAllowedAttentionBiasDims(boundBias->getDimensions(),
                                        qLogical.batch,
                                        qLogical.heads,
                                        qLogical.sequence_length,
                                        kLogical.sequence_length)) {
            throw std::runtime_error(
                "Attention-backward additive bias must have shape " +
                attentionBiasShapeDescription(qLogical.batch, qLogical.heads, qLogical.sequence_length, kLogical.sequence_length) +
                "; sequence-broadcast bias is materialized to dense by production autodiff before cuDNN backward, and dense "
                "dBias is explicitly reduced afterward.");
        }
        if (boundBias->getDataType() != compiledStage->compute_dtype) {
            throw std::runtime_error(
                "Attention-backward additive bias dtype must match attention compute dtype; Thor does not insert hidden bias dtype "
                "conversions for cuDNN attention.");
        }
    }
    return make_shared<StampedAttentionBackward>(compiledStage,
                                                 q,
                                                 k,
                                                 v,
                                                 boundBias,
                                                 seq_len_q,
                                                 seq_len_kv,
                                                 q_ragged_offsets,
                                                 kv_ragged_offsets,
                                                 raggedScratch,
                                                 dropout_seed,
                                                 dropout_offset,
                                                 dO,
                                                 dQ,
                                                 dK,
                                                 dV,
                                                 oScratch,
                                                 stats,
                                                 dBiasScratch,
                                                 stream,
                                                 std::move(saved_forward_state));
}

std::shared_ptr<StampedReduceMinMaxBackward> FusedEquation::stampReduceMinMaxBackward(
    const std::shared_ptr<CompiledReduceMinMaxBackward>& compiledStage, const StridedSpan& input, Tensor& grad_output, const Stream& stream) const {
    return stampReduceMinMaxBackward(compiledStage, input, grad_output, std::nullopt, std::nullopt, stream);
}

std::shared_ptr<StampedReduceMinMaxBackward> FusedEquation::stampReduceMinMaxBackward(
    const std::shared_ptr<CompiledReduceMinMaxBackward>& compiledStage,
    const StridedSpan& input,
    Tensor& grad_output,
    const std::optional<Tensor>& preallocatedOutput,
    const Stream& stream) const {
    return stampReduceMinMaxBackward(compiledStage, input, grad_output, std::nullopt, preallocatedOutput, stream);
}

std::shared_ptr<StampedReduceMinMaxBackward> FusedEquation::stampReduceMinMaxBackward(
    const std::shared_ptr<CompiledReduceMinMaxBackward>& compiledStage,
    const StridedSpan& input,
    Tensor& grad_output,
    const std::optional<Tensor>& offsets,
    const std::optional<Tensor>& preallocatedOutput,
    const Stream& stream) const {
    if (!compiledStage) {
        throw std::runtime_error("stampReduceMinMaxBackward requires non-null compiled stage.");
    }

    if (input.getDataType() != compiledStage->input_dtype) {
        throw std::runtime_error("Runtime reduce-min/max-backward input dtype does not match the compiled reduction input dtype.");
    }
    if (grad_output.getDataType() != compiledStage->grad_output_dtype) {
        throw std::runtime_error("Grad-output dtype does not match compiled reduce-min/max-backward grad-output dtype.");
    }

    Tensor output;
    if (preallocatedOutput.has_value()) {
        output = preallocatedOutput.value();
        if (output.getPlacement() != input.getPlacement()) {
            throw std::runtime_error("Preallocated reduce-min/max-backward output tensor placement does not match the input placement.");
        }
        if (output.getDescriptor().getDataType() != compiledStage->output_dtype) {
            throw std::runtime_error("Preallocated reduce-min/max-backward output tensor dtype does not match the compiled output dtype.");
        }
        if (output.getDimensions() != input.getDimensions()) {
            throw std::runtime_error("Preallocated reduce-min/max-backward output tensor dimensions do not match the input dimensions.");
        }
    } else {
        output = Tensor(input.getPlacement(), TensorDescriptor(compiledStage->output_dtype, input.getDimensions()));
    }

    if (compiledStage->segmented_by_offsets) {
        if (!offsets.has_value() || !compiledStage->offset_dtype.has_value()) {
            throw std::runtime_error("Segmented reduce-min/max backward requires row-partition offsets.");
        }
        if (input.getDimensions().empty() || grad_output.getDimensions().empty() || offsets->getDimensions().size() != 1) {
            throw std::runtime_error(
                "Segmented reduce-min/max backward requires input [N,D...], grad [B,D...], and rank-1 offsets tensors.");
        }
        if (offsets->getDataType() != compiledStage->offset_dtype.value()) {
            throw std::runtime_error("Runtime segmented reduce-min/max-backward offsets dtype does not match compiled dtype.");
        }
        const uint64_t batch_size = offsets->getDimensions()[0] - 1;
        if (batch_size == 0 || input.getDimensions()[0] == 0 || grad_output.getDimensions()[0] != batch_size) {
            throw std::runtime_error("Segmented reduce-min/max backward received inconsistent batch dimensions.");
        }
        if (input.getTotalNumElements() % input.getDimensions()[0] != 0 ||
            grad_output.getTotalNumElements() % batch_size != 0 ||
            input.getTotalNumElements() / input.getDimensions()[0] != grad_output.getTotalNumElements() / batch_size) {
            throw std::runtime_error("Segmented reduce-min/max backward input and upstream gradient trailing extents must match.");
        }
        if (offsets->getPlacement() != input.getPlacement()) {
            throw std::runtime_error("Segmented reduce-min/max-backward offsets placement must match packed input placement.");
        }

        if (!SegmentedArgReducer::isInputDataTypeSupported(compiledStage->input_dtype)) {
            throw std::runtime_error(
                "Segmented reduce-min/max backward input dtype is not supported by the CUB arg-reduction backend.");
        }
        if (!SegmentedArgReducer::isOffsetDataTypeSupported(offsets->getDataType())) {
            throw std::runtime_error(
                "Segmented reduce-min/max backward offsets dtype is not supported by the CUB arg-reduction backend.");
        }
        const DataType winner_index_dtype =
            input.getTotalNumElements() <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())
                ? DataType::UINT32
                : DataType::UINT64;
        Tensor indices(input.getPlacement(), TensorDescriptor(winner_index_dtype, grad_output.getDimensions()));
        const ArgReductionOp arg_op =
            compiledStage->op == ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD ? ArgReductionOp::ArgMin : ArgReductionOp::ArgMax;
        // The segmented scatter reads dense storage: its input is a whole tensor (a span's dense copy).
        if (!input.isWholeTensor()) {
            throw std::invalid_argument("Segmented reduce-min/max backward requires a dense tensor input.");
        }
        return make_shared<StampedReduceMinMaxBackward>(
            arg_op, input.getSourceTensor(), grad_output, output, indices, offsets.value(), stream);
    }

    if (offsets.has_value()) {
        throw std::runtime_error("Dense reduce-min/max backward does not accept row-partition offsets.");
    }

    const std::vector<uint64_t> expected_grad_dims = StampedEquation::computeReductionOutputDims(
        input.getDimensions(), compiledStage->reduction_axes, compiledStage->squeeze_axes);
    if (!outputDimensionsMatchIgnoringSingletons(grad_output.getDimensions(), expected_grad_dims)) {
        throw std::runtime_error("Grad-output tensor dimensions are incompatible with reduce-min/max-backward stage.");
    }

    const ExprOp reduce_op = compiledStage->op == ExprOp::REDUCE_MIN_BACKWARD ? ExprOp::REDUCE_MIN : ExprOp::REDUCE_MAX;
    std::shared_ptr<BuiltReduction> built = StampedEquation::buildReduction(reduce_op,
                                                                            compiledStage->reduction_axes,
                                                                            compiledStage->squeeze_axes,
                                                                            compiledStage->input_dtype,
                                                                            DataType::FP32,
                                                                            compiledStage->compute_dtype,
                                                                            ReductionResultKind::Indices,
                                                                            input,
                                                                            stream.getGpuNum());

    if (built->key.result_kind != ReductionResultKind::Indices) {
        throw std::runtime_error("Dense reduce-min/max backward produced an unexpected reduction result kind.");
    }

    const std::vector<uint64_t> unsqueezed_output_dims =
        StampedEquation::computeReductionOutputDims(input.getDimensions(), built->key.reduction_axes, {});
    Tensor indices(input.getPlacement(), TensorDescriptor(DataType::UINT32, unsqueezed_output_dims));

    return make_shared<StampedReduceMinMaxBackward>(
        std::move(built), input, grad_output, output, indices, stream);
}

std::shared_ptr<StampedScanMinMaxBackward> FusedEquation::stampScanMinMaxBackward(
    const std::shared_ptr<CompiledScanMinMaxBackward>& compiledStage,
    Tensor& input,
    Tensor& grad_output,
    const std::optional<Tensor>& offsets,
    Tensor& output,
    const Stream& stream) const {
    if (!compiledStage) {
        throw std::runtime_error("stampScanMinMaxBackward requires non-null compiled stage.");
    }
    if (compiledStage->value_op != ScanOp::Min && compiledStage->value_op != ScanOp::Max) {
        throw std::runtime_error("stampScanMinMaxBackward supports only min/max scans.");
    }
    if (input.getDataType() != compiledStage->input_dtype) {
        throw std::runtime_error("Scan-min/max-backward input dtype does not match compiled dtype.");
    }
    if (grad_output.getDataType() != compiledStage->grad_output_dtype || output.getDataType() != compiledStage->output_dtype) {
        throw std::runtime_error("Scan-min/max-backward grad/output dtype does not match compiled dtype.");
    }
    if (grad_output.getDimensions() != input.getDimensions() || output.getDimensions() != input.getDimensions()) {
        throw std::runtime_error("Scan-min/max-backward grad/output dimensions must match input dimensions.");
    }
    if (input.getPlacement() != grad_output.getPlacement() || input.getPlacement() != output.getPlacement()) {
        throw std::runtime_error("Scan-min/max-backward tensors must be on the same placement.");
    }
    if (compiledStage->segmented_by_offsets != offsets.has_value()) {
        throw std::runtime_error("Scan-min/max-backward segmented-offset presence does not match compiled descriptor.");
    }
    if (offsets.has_value()) {
        if (!compiledStage->offset_dtype.has_value() || offsets->getDataType() != compiledStage->offset_dtype.value()) {
            throw std::runtime_error("Scan-min/max-backward offsets dtype does not match compiled descriptor.");
        }
        if (offsets->getPlacement() != input.getPlacement()) {
            throw std::runtime_error("Scan-min/max-backward offsets placement must match input placement.");
        }
    }

    return std::make_shared<StampedScanMinMaxBackward>(compiledStage, input, grad_output, output, stream, offsets);
}

StampedExecutionPlan FusedEquation::stampSingleOutput(const std::unordered_map<std::string, Tensor>& inputs,
                                                      const Stream& stream,
                                                      const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
                                                      const std::optional<Tensor>& preallocated_output,
                                                      const std::vector<uint64_t>& requestedOutputShape) const {
    if (requiresForwardExecutionForBackward()) {
        throwStandaloneBackwardRequiresForwardExecution();
    }
    std::unordered_map<std::string, Tensor> preallocated_outputs{};

    const auto outputNames = getOutputNames();
    if (outputNames.size() != 1) {
        throw std::runtime_error("Single-output stamp overload called on an equation that does not have exactly one output.");
    }
    if (outputNames.front() != "output") {
        throw std::runtime_error(
            "Single-output stamp overload requires the sole named output to be \"output\" when a preallocated "
            "output tensor is provided.");
    }

    if (preallocated_output.has_value()) {
        preallocated_outputs["output"] = preallocated_output.value();
    }

    return stamp(inputs, stream, tensor_scalar_inputs, preallocated_outputs, makeSingleOutputRequestedShapeMap(requestedOutputShape));
}

StampedExecutionPlan FusedEquation::stamp(const std::unordered_map<std::string, Tensor>& inputs,
                                          const Stream& stream,
                                          const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
                                          const std::unordered_map<std::string, Tensor>& preallocated_outputs,
                                          const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes) const {
    if (requiresForwardExecutionForBackward()) {
        throwStandaloneBackwardRequiresForwardExecution();
    }
    return stampImpl(inputs,
                     stream,
                     tensor_scalar_inputs,
                     preallocated_outputs,
                     requestedOutputShapes,
                     false);
}

StampedExecutionPlan FusedEquation::stampRetainingForwardValues(
    const std::vector<uint32_t>& logical_forward_node_indices,
    const std::unordered_map<std::string, Tensor>& inputs,
    const Stream& stream,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
    const std::unordered_map<std::string, Tensor>& preallocated_outputs,
    const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes) const {
    static const std::vector<uint32_t> no_epilogue_aux_nodes;
    return stampRetainingForwardValues(logical_forward_node_indices,
                                       no_epilogue_aux_nodes,
                                       inputs,
                                       stream,
                                       tensor_scalar_inputs,
                                       preallocated_outputs,
                                       requestedOutputShapes);
}

StampedExecutionPlan FusedEquation::stampRetainingForwardValues(
    const std::vector<uint32_t>& logical_forward_node_indices,
    const std::vector<uint32_t>& logical_forward_epilogue_aux_node_indices,
    const std::unordered_map<std::string, Tensor>& inputs,
    const Stream& stream,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
    const std::unordered_map<std::string, Tensor>& preallocated_outputs,
    const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes) const {
    if (logical_forward_node_indices.empty() && logical_forward_epilogue_aux_node_indices.empty()) {
        return stamp(inputs, stream, tensor_scalar_inputs, preallocated_outputs, requestedOutputShapes);
    }
    if (backward_config.has_value()) {
        throw std::runtime_error("stampRetainingForwardValues is only valid for a real forward equation.");
    }
    if (outputs_template.isConditional()) {
        throw std::runtime_error("stampRetainingForwardValues does not yet support conditional forward equations.");
    }

    std::vector<uint32_t> normalized_nodes = logical_forward_node_indices;
    std::sort(normalized_nodes.begin(), normalized_nodes.end());
    normalized_nodes.erase(std::unique(normalized_nodes.begin(), normalized_nodes.end()), normalized_nodes.end());

    std::vector<uint32_t> normalized_epilogue_aux_nodes = logical_forward_epilogue_aux_node_indices;
    std::sort(normalized_epilogue_aux_nodes.begin(), normalized_epilogue_aux_nodes.end());
    normalized_epilogue_aux_nodes.erase(
        std::unique(normalized_epilogue_aux_nodes.begin(), normalized_epilogue_aux_nodes.end()),
        normalized_epilogue_aux_nodes.end());

    std::unordered_set<uint32_t> public_output_nodes;
    public_output_nodes.reserve(outputs_template.outputs.size());
    for (const NamedOutput& output : outputs_template.outputs) {
        public_output_nodes.insert(output.node_idx);
    }
    for (uint32_t node_idx : normalized_epilogue_aux_nodes) {
        if (node_idx >= outputs_template.expr->nodes.size()) {
            throw std::runtime_error("Forward matmul epilogue auxiliary retention node index is out of range: " +
                                     std::to_string(node_idx) + ".");
        }
        if (!public_output_nodes.contains(node_idx) && !isDirectConv1dFoldNode(*outputs_template.expr, node_idx)) {
            throw std::runtime_error(
                "BR4 forward matmul epilogue auxiliary retention currently requires the fused GELU node to be a "
                "public forward output; node " +
                std::to_string(node_idx) + " is not one.");
        }
    }

    FusedEquation retained_equation(outputs_template,
                                    device_num,
                                    use_fast_math,
                                    base_signature,
                                    std::nullopt,
                                    std::move(normalized_nodes),
                                    std::move(normalized_epilogue_aux_nodes));
    return retained_equation.stampImpl(inputs,
                                       stream,
                                       tensor_scalar_inputs,
                                       preallocated_outputs,
                                       requestedOutputShapes,
                                       false);
}

StampedExecutionPlan FusedEquation::stampRetainingForwardValues(
    const ConditionalForwardRetentionMap& logical_forward_node_indices_by_branch_path,
    const ConditionalForwardRetentionMap& logical_forward_epilogue_aux_node_indices_by_branch_path,
    const std::unordered_map<std::string, Tensor>& inputs,
    const Stream& stream,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
    const std::unordered_map<std::string, Tensor>& preallocated_outputs,
    const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes) const {
    return stampRetainingForwardValuesImpl(logical_forward_node_indices_by_branch_path,
                                           logical_forward_epilogue_aux_node_indices_by_branch_path,
                                           inputs,
                                           stream,
                                           tensor_scalar_inputs,
                                           preallocated_outputs,
                                           requestedOutputShapes,
                                           false);
}

StampedExecutionPlan FusedEquation::stampRetainingForwardValuesImpl(
    const ConditionalForwardRetentionMap& logical_forward_node_indices_by_branch_path,
    const ConditionalForwardRetentionMap& logical_forward_epilogue_aux_node_indices_by_branch_path,
    const std::unordered_map<std::string, Tensor>& inputs,
    const Stream& stream,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
    const std::unordered_map<std::string, Tensor>& preallocated_outputs,
    const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes,
    bool allow_unlinked_backward_for_cross_plan_linking) const {
    if (logical_forward_node_indices_by_branch_path.empty() &&
        logical_forward_epilogue_aux_node_indices_by_branch_path.empty()) {
        return stampImpl(inputs,
                         stream,
                         tensor_scalar_inputs,
                         preallocated_outputs,
                         requestedOutputShapes,
                         allow_unlinked_backward_for_cross_plan_linking);
    }
    if (backward_config.has_value()) {
        throw std::runtime_error("stampRetainingForwardValues is only valid for a real forward equation.");
    }

    ConditionalForwardRetentionMap normalized_nodes =
        normalizeConditionalForwardRetentionMap(logical_forward_node_indices_by_branch_path);
    ConditionalForwardRetentionMap normalized_aux =
        normalizeConditionalForwardRetentionMap(logical_forward_epilogue_aux_node_indices_by_branch_path);

    if (!outputs_template.isConditional()) {
        const ConditionalBranchPath flat_path;
        auto flat_nodes_it = normalized_nodes.find(flat_path);
        auto flat_aux_it = normalized_aux.find(flat_path);
        if ((normalized_nodes.size() > (flat_nodes_it == normalized_nodes.end() ? 0U : 1U)) ||
            (normalized_aux.size() > (flat_aux_it == normalized_aux.end() ? 0U : 1U))) {
            throw std::runtime_error(
                "Flat forward retained-value stamping received a non-empty conditional branch path.");
        }
        const std::vector<uint32_t> flat_nodes =
            flat_nodes_it == normalized_nodes.end() ? std::vector<uint32_t>{} : flat_nodes_it->second;
        const std::vector<uint32_t> flat_aux =
            flat_aux_it == normalized_aux.end() ? std::vector<uint32_t>{} : flat_aux_it->second;

        std::unordered_set<uint32_t> public_output_nodes;
        public_output_nodes.reserve(outputs_template.outputs.size());
        for (const NamedOutput& output : outputs_template.outputs) {
            public_output_nodes.insert(output.node_idx);
        }
        for (uint32_t node_idx : flat_aux) {
            if (!outputs_template.expr || node_idx >= outputs_template.expr->nodes.size()) {
                throw std::runtime_error(
                    "Forward matmul epilogue auxiliary retention node index is out of range: " +
                    std::to_string(node_idx) + ".");
            }
            if (!public_output_nodes.contains(node_idx) && !isDirectConv1dFoldNode(*outputs_template.expr, node_idx)) {
                throw std::runtime_error(
                    "BR4 forward matmul epilogue auxiliary retention currently requires the fused GELU node to be a "
                    "public forward output; node " +
                    std::to_string(node_idx) + " is not one.");
            }
        }

        FusedEquation retained_equation(outputs_template,
                                        device_num,
                                        use_fast_math,
                                        base_signature,
                                        std::nullopt,
                                        flat_nodes,
                                        flat_aux);
        return retained_equation.stampImpl(inputs,
                                           stream,
                                           tensor_scalar_inputs,
                                           preallocated_outputs,
                                           requestedOutputShapes,
                                           allow_unlinked_backward_for_cross_plan_linking);
    }

    FusedEquation retained_equation(outputs_template,
                                    device_num,
                                    use_fast_math,
                                    base_signature,
                                    std::nullopt,
                                    {},
                                    {},
                                    std::move(normalized_nodes),
                                    std::move(normalized_aux));
    return retained_equation.stampImpl(inputs,
                                       stream,
                                       tensor_scalar_inputs,
                                       preallocated_outputs,
                                       requestedOutputShapes,
                                       allow_unlinked_backward_for_cross_plan_linking);
}

PhysicalOutputs FusedEquation::physicalOutputsForTrainingBackward(
    const std::unordered_map<std::string, Tensor>& inputs,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs) const {
    if (backward_config.has_value()) {
        throw std::runtime_error("physicalOutputsForTrainingBackward is only valid for a real forward equation.");
    }
    if (!outputs_template.expr) {
        throw std::runtime_error("physicalOutputsForTrainingBackward requires a non-null forward expression.");
    }

    const std::unordered_map<uint32_t, RuntimeInputValue> root_values =
        bindRootInputsForCompilation(inputs, {}, tensor_scalar_inputs, {});

    if (outputs_template.isConditional()) {
        const std::unordered_map<std::string, RuntimeInputValue> values_by_name =
            runtimeInputValuesByName(root_inputs, root_values);
        PhysicalOutputs resolved_outputs = clonePhysicalOutputsTree(outputs_template);
        PhysicalOutputs dtype_view = clonePhysicalOutputsTree(outputs_template);
        resolvePhysicalOutputsTreeDTypesInPlace(dtype_view, values_by_name);
        optimizePhysicalOutputsTreeForTrainingBackwardInPlace(resolved_outputs, dtype_view, values_by_name);
        resolvePhysicalOutputsTreeDTypesInPlace(resolved_outputs, values_by_name);
        return resolved_outputs;
    }

    const RuntimeDTypeKey dtype_key = makeRuntimeDTypeKey(root_inputs, root_values);

    PhysicalOutputs resolved_outputs = outputs_template;
    resolved_outputs.expr = std::make_shared<PhysicalExpression>(*outputs_template.expr);

    PhysicalOutputs dtype_view = resolved_outputs;
    dtype_view.expr = std::make_shared<PhysicalExpression>(*resolved_outputs.expr);
    resolveOutputsDTypesInPlace(dtype_view, dtype_key.root_input_dtypes);

    std::unordered_set<uint32_t> public_output_nodes;
    public_output_nodes.reserve(outputs_template.outputs.size());
    for (const NamedOutput& output : outputs_template.outputs) {
        public_output_nodes.insert(output.node_idx);
    }

    optimizeExpressionGemmPatternsInPlace(*resolved_outputs.expr,
                                          root_values,
                                          dtype_view.expr.get(),
                                          nullptr,
                                          GemmOptimizationPurpose::TrainingBackwardPreview,
                                          nullptr,
                                          &public_output_nodes);
    resolveOutputsDTypesInPlace(resolved_outputs, dtype_key.root_input_dtypes);
    return resolved_outputs;
}

StampedExecutionPlan FusedEquation::stampForImmediateCrossPlanBackwardLinking(
    const std::unordered_map<std::string, Tensor>& inputs,
    const Stream& stream,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
    const std::unordered_map<std::string, Tensor>& preallocated_outputs,
    const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes) const {
    return stampImpl(inputs,
                     stream,
                     tensor_scalar_inputs,
                     preallocated_outputs,
                     requestedOutputShapes,
                     true);
}

std::pair<StampedExecutionPlan, StampedExecutionPlan> FusedEquation::stampForwardBackwardPair(
    const std::unordered_map<std::string, Tensor>& inputs,
    const Stream& stream,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
    const std::unordered_map<std::string, Tensor>& preallocated_backward_outputs,
    const std::unordered_map<std::string, std::vector<uint64_t>>& requested_backward_output_shapes) const {
    if (!backward_config.has_value()) {
        throw std::runtime_error("stampForwardBackwardPair is only valid on an equation returned by compileBackward().");
    }
    if (!backward_config->forward_outputs_template.expr) {
        throw std::runtime_error("stampForwardBackwardPair requires non-null forward expression metadata.");
    }
    if (accumulatesIntoGradOutputs(backward_config) && preallocated_backward_outputs.empty()) {
        throw std::runtime_error(
            "stampForwardBackwardPair with accumulate_grad_outputs=true requires caller-provided gradient output tensors.");
    }

    FusedEquation forward_equation =
        FusedEquation::compileWithOptions(backward_config->forward_outputs_template, device_num, use_fast_math);
    const std::unordered_map<std::string, Tensor> forward_inputs =
        filterTensorInputsForOutputs(backward_config->forward_outputs_template, inputs);
    const std::unordered_map<std::string, TensorScalarBinding> forward_tensor_scalar_inputs =
        filterTensorScalarInputsForOutputs(backward_config->forward_outputs_template, tensor_scalar_inputs);

    // Differentiate the same retention-aware forward representation that the real
    // paired forward will stamp. This is the low-level analogue of CustomLayer's
    // training preview and prevents a fused GELU preview from asking backward for
    // state the real forward cannot provide.
    PhysicalOutputs forward_outputs =
        forward_equation.physicalOutputsForTrainingBackward(forward_inputs, forward_tensor_scalar_inputs);
    if (!forward_outputs.expr) {
        throw std::runtime_error("stampForwardBackwardPair training preview produced a null forward expression.");
    }

    std::unordered_map<std::string, std::vector<uint64_t>> forward_input_dims;
    forward_input_dims.reserve(forward_outputs.expr->inputs.size());
    for (const NamedInput& forward_input : forward_outputs.expr->inputs) {
        if (forward_input.kind != NamedInput::Kind::Tensor) {
            continue;
        }
        auto value_it = forward_inputs.find(forward_input.name);
        if (value_it == forward_inputs.end()) {
            throw std::runtime_error(
                "stampForwardBackwardPair is missing required real-forward tensor input: " + forward_input.name);
        }
        forward_input_dims.emplace(forward_input.name, value_it->second.getDimensions());
    }

    BackwardBuildResult backward_build;
    if (backward_config->upstream_input_names_by_output.has_value()) {
        std::unordered_map<std::string, DataType> upstream_input_dtypes_by_output;
        upstream_input_dtypes_by_output.reserve(backward_config->upstream_input_names_by_output->size());
        for (const auto& [output_name, upstream_input_name] : backward_config->upstream_input_names_by_output.value()) {
            auto upstream_it = inputs.find(upstream_input_name);
            if (upstream_it == inputs.end()) {
                throw std::runtime_error(
                    "stampForwardBackwardPair is missing upstream gradient input: " + upstream_input_name);
            }
            upstream_input_dtypes_by_output.emplace(output_name, upstream_it->second.getDataType());
        }
        backward_build = buildBackwardOutputsWithForwardValueRequirements(
            forward_outputs,
            backward_config->wrt_names,
            backward_config->upstream_input_names_by_output.value(),
            upstream_input_dtypes_by_output,
            forward_input_dims,
            backward_config->accumulate_grad_outputs);
    } else {
        backward_build = buildBackwardOutputsWithForwardValueRequirements(
            forward_outputs,
            backward_config->wrt_names,
            std::nullopt,
            forward_input_dims,
            backward_config->accumulate_grad_outputs);
    }

    ConditionalForwardRetentionMap retained_forward_nodes;
    ConditionalForwardRetentionMap retained_forward_epilogue_aux_nodes;
    for (const ForwardValueRequirement& requirement : backward_build.forward_value_requirements) {
        if (requirement.forward_node_index == UINT32_MAX || requirement.backward_input_name.empty()) {
            throw std::runtime_error("stampForwardBackwardPair received an incomplete retained-forward requirement.");
        }
        switch (requirement.kind) {
            case ForwardValueRequirementKind::NodeOutput:
                retained_forward_nodes[requirement.conditional_branch_path].push_back(requirement.forward_node_index);
                break;
            case ForwardValueRequirementKind::MatmulEpilogueAux:
                retained_forward_epilogue_aux_nodes[requirement.conditional_branch_path].push_back(
                    requirement.forward_node_index);
                break;
            case ForwardValueRequirementKind::ConditionalPredicate:
                // Conditional predicates are already materialized by the real
                // forward's predicate child plan; no hidden forward output is
                // needed. The branch path is sufficient to resolve the tensor.
                break;
            default:
                throw std::runtime_error("stampForwardBackwardPair received an unknown retained-forward requirement kind.");
        }
    }
    retained_forward_nodes = normalizeConditionalForwardRetentionMap(std::move(retained_forward_nodes));
    retained_forward_epilogue_aux_nodes =
        normalizeConditionalForwardRetentionMap(std::move(retained_forward_epilogue_aux_nodes));

    StampedExecutionPlan forward_plan = forward_equation.stampRetainingForwardValues(
        retained_forward_nodes,
        retained_forward_epilogue_aux_nodes,
        forward_inputs,
        stream,
        forward_tensor_scalar_inputs);

    std::unordered_map<std::string, Tensor> available_backward_inputs = inputs;
    if (accumulatesIntoGradOutputs(backward_config)) {
        for (const std::string& wrt_name : backward_config->wrt_names) {
            const std::string grad_name = wrt_name + "_grad";
            auto grad_it = preallocated_backward_outputs.find(grad_name);
            if (grad_it == preallocated_backward_outputs.end()) {
                throw std::runtime_error(
                    "stampForwardBackwardPair is missing caller-provided accumulation tensor: " + grad_name);
            }
            available_backward_inputs[grad_name] = grad_it->second;
        }
    }

    for (const ForwardValueRequirement& requirement : backward_build.forward_value_requirements) {
        Tensor retained;
        switch (requirement.kind) {
            case ForwardValueRequirementKind::NodeOutput:
                retained = forward_plan.retainedForwardValue(
                    requirement.conditional_branch_path, requirement.forward_node_index);
                break;
            case ForwardValueRequirementKind::MatmulEpilogueAux:
                retained = forward_plan.retainedForwardEpilogueAux(
                    requirement.conditional_branch_path, requirement.forward_node_index);
                break;
            case ForwardValueRequirementKind::ConditionalPredicate:
                retained = forward_plan.retainedConditionalPredicate(requirement.conditional_branch_path);
                break;
            default:
                throw std::runtime_error("stampForwardBackwardPair received an unknown retained-forward requirement kind.");
        }
        available_backward_inputs[requirement.backward_input_name] = retained;
    }

    const std::unordered_map<std::string, Tensor> backward_inputs =
        filterTensorInputsForOutputs(backward_build.outputs, available_backward_inputs);
    const std::unordered_map<std::string, TensorScalarBinding> backward_tensor_scalar_inputs =
        filterTensorScalarInputsForOutputs(backward_build.outputs, tensor_scalar_inputs);

    FusedEquation backward_equation =
        FusedEquation::compileWithOptions(backward_build.outputs, device_num, use_fast_math);
    StampedExecutionPlan backward_plan = backward_equation.stampForImmediateCrossPlanBackwardLinking(
        backward_inputs,
        stream,
        backward_tensor_scalar_inputs,
        preallocated_backward_outputs,
        requested_backward_output_shapes);
    backward_plan.linkRmsNormBackwardStatesFrom(forward_plan);
    backward_plan.linkLayerNormBackwardStatesFrom(forward_plan);
    backward_plan.linkAttentionBackwardStatesFrom(forward_plan);
    backward_plan.linkReduceMinMaxBackwardWinnersFrom(forward_plan);
    // Cross-plan state linking can change the tensor/state bindings captured by
    // conditional child operations. Re-capture both sides now, while still in
    // stamping, so runtime only launches finalized CUDA graphs.
    forward_plan.rebuildConditionalGraphsAfterCrossPlanLinking();
    backward_plan.rebuildConditionalGraphsAfterCrossPlanLinking();

    return {std::move(forward_plan), std::move(backward_plan)};
}

StampedExecutionPlan FusedEquation::stampImpl(
    const std::unordered_map<std::string, Tensor>& inputs,
    const Stream& stream,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
    const std::unordered_map<std::string, Tensor>& preallocated_outputs,
    const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes,
    bool allow_unlinked_backward_for_cross_plan_linking) const {
    if (outputs_template.isConditional()) {
        if (backward_config.has_value()) {
            if (accumulatesIntoGradOutputs(backward_config) && preallocated_outputs.empty()) {
                throw std::runtime_error(
                    "Backward equations compiled with accumulate_grad_outputs=true require caller-provided gradient output tensors when stamping.");
            }

            static const std::unordered_map<std::string, float> empty_scalar_inputs;
            const std::unordered_map<std::string, std::vector<uint64_t>> requested_output_shapes_with_outputs =
                mergeRequestedOutputShapesWithProvidedOutputs(preallocated_outputs, requestedOutputShapes, backward_config);
            std::unordered_map<uint32_t, RuntimeInputValue> compile_root_values =
                accumulatesIntoGradOutputs(backward_config)
                    ? bindRootInputs(inputs, empty_scalar_inputs, tensor_scalar_inputs, &preallocated_outputs)
                    : bindRootInputsForCompilation(
                          inputs, empty_scalar_inputs, tensor_scalar_inputs, requested_output_shapes_with_outputs);
            const auto effective_requested_output_shapes =
                defaultBackwardRequestedOutputShapes(
                    backward_config, root_inputs, compile_root_values, requested_output_shapes_with_outputs);

            if (accumulatesIntoGradOutputs(backward_config)) {
                validateBackwardAccumulationOutputs(
                    backward_config, inputs, preallocated_outputs, effective_requested_output_shapes);
            }

            PhysicalOutputs specialized_outputs = buildShapeSpecializedOutputs(compile_root_values);
            FusedEquation specialized_equation =
                FusedEquation::compileWithOptions(specialized_outputs, device_num, use_fast_math);

            std::unordered_map<std::string, Tensor> specialized_inputs =
                filterTensorInputsForOutputs(specialized_outputs, inputs);
            if (accumulatesIntoGradOutputs(backward_config)) {
                for (const auto& [name, tensor] : preallocated_outputs) {
                    if (std::any_of(specialized_outputs.expr->inputs.begin(),
                                    specialized_outputs.expr->inputs.end(),
                                    [&](const NamedInput& input) {
                                        return input.kind == NamedInput::Kind::Tensor && input.name == name;
                                    })) {
                        specialized_inputs[name] = tensor;
                    }
                }
            }

            return specialized_equation.stampImpl(
                specialized_inputs,
                stream,
                filterTensorScalarInputsForOutputs(specialized_outputs, tensor_scalar_inputs),
                preallocated_outputs,
                effective_requested_output_shapes,
                allow_unlinked_backward_for_cross_plan_linking);
        }
        const PhysicalConditionalOutputs& conditional = *outputs_template.conditional;

        FusedEquation predicate_equation = FusedEquation::compileWithOptions(conditional.predicate, device_num, use_fast_math);
        FusedEquation then_equation = FusedEquation::compileWithOptions(conditional.then_branch, device_num, use_fast_math);
        FusedEquation else_equation = FusedEquation::compileWithOptions(conditional.else_branch, device_num, use_fast_math);

        const ConditionalForwardRetentionMap then_retained_nodes =
            conditionalRetentionChild(conditional_retained_forward_value_node_indices, 0);
        const ConditionalForwardRetentionMap else_retained_nodes =
            conditionalRetentionChild(conditional_retained_forward_value_node_indices, 1);
        const ConditionalForwardRetentionMap then_retained_aux =
            conditionalRetentionChild(conditional_retained_forward_epilogue_aux_node_indices, 0);
        const ConditionalForwardRetentionMap else_retained_aux =
            conditionalRetentionChild(conditional_retained_forward_epilogue_aux_node_indices, 1);

        auto filter_tensor_inputs = [&](const FusedEquation& equation) {
            std::unordered_map<std::string, Tensor> filtered;
            for (const NamedInput& input : equation.root_inputs) {
                if (input.kind != NamedInput::Kind::Tensor) {
                    continue;
                }
                auto it = inputs.find(input.name);
                if (it != inputs.end()) {
                    filtered.emplace(input.name, it->second);
                }
            }
            return filtered;
        };
        auto filter_tensor_scalar_inputs = [&](const FusedEquation& equation) {
            std::unordered_map<std::string, TensorScalarBinding> filtered;
            for (const NamedInput& input : equation.root_inputs) {
                if (input.kind != NamedInput::Kind::TensorRuntimeScalar) {
                    continue;
                }
                auto it = tensor_scalar_inputs.find(input.name);
                if (it != tensor_scalar_inputs.end()) {
                    filtered.emplace(input.name, it->second);
                }
            }
            return filtered;
        };

        const auto predicate_inputs = filter_tensor_inputs(predicate_equation);
        const auto predicate_tensor_scalars = filter_tensor_scalar_inputs(predicate_equation);
        const auto then_inputs = filter_tensor_inputs(then_equation);
        const auto then_tensor_scalars = filter_tensor_scalar_inputs(then_equation);
        const auto else_inputs = filter_tensor_inputs(else_equation);
        const auto else_tensor_scalars = filter_tensor_scalar_inputs(else_equation);

        auto predicate_plan = std::make_shared<StampedExecutionPlan>(
            predicate_equation.stampImpl(
                predicate_inputs, stream, predicate_tensor_scalars, {}, {}, allow_unlinked_backward_for_cross_plan_linking));

        auto then_plan = std::make_shared<StampedExecutionPlan>(
            (then_retained_nodes.empty() && then_retained_aux.empty())
                ? then_equation.stampImpl(then_inputs,
                                          stream,
                                          then_tensor_scalars,
                                          preallocated_outputs,
                                          requestedOutputShapes,
                                          allow_unlinked_backward_for_cross_plan_linking)
                : then_equation.stampRetainingForwardValuesImpl(then_retained_nodes,
                                                                then_retained_aux,
                                                                then_inputs,
                                                                stream,
                                                                then_tensor_scalars,
                                                                preallocated_outputs,
                                                                requestedOutputShapes,
                                                                allow_unlinked_backward_for_cross_plan_linking));

        // Only the conditional's public outputs are shared between branches. A
        // retained value is branch-local backward state, not a conditional
        // output, so hidden retained outputs from the then plan must never be
        // passed as preallocated outputs to the else plan.
        const std::unordered_map<std::string, Tensor> then_final_outputs = then_plan->getFinalOutputs();
        std::unordered_map<std::string, Tensor> shared_outputs;
        shared_outputs.reserve(outputs_template.outputs.size());
        for (const NamedOutput& output : outputs_template.outputs) {
            auto then_output_it = then_final_outputs.find(output.name);
            if (then_output_it == then_final_outputs.end()) {
                throw std::runtime_error(
                    "Conditional then branch did not materialize public output: " + output.name);
            }
            shared_outputs.emplace(output.name, then_output_it->second);
        }
        for (const auto& [name, tensor] : preallocated_outputs) {
            (void)tensor;
            if (shared_outputs.find(name) == shared_outputs.end()) {
                throw std::runtime_error("Preallocated conditional output tensor was not consumed by the then branch: " + name);
            }
        }

        auto else_plan = std::make_shared<StampedExecutionPlan>(
            (else_retained_nodes.empty() && else_retained_aux.empty())
                ? else_equation.stampImpl(else_inputs,
                                          stream,
                                          else_tensor_scalars,
                                          shared_outputs,
                                          requestedOutputShapes,
                                          allow_unlinked_backward_for_cross_plan_linking)
                : else_equation.stampRetainingForwardValuesImpl(else_retained_nodes,
                                                                else_retained_aux,
                                                                else_inputs,
                                                                stream,
                                                                else_tensor_scalars,
                                                                shared_outputs,
                                                                requestedOutputShapes,
                                                                allow_unlinked_backward_for_cross_plan_linking));

        std::vector<std::string> output_names;
        output_names.reserve(outputs_template.outputs.size());
        for (const NamedOutput& output : outputs_template.outputs) {
            output_names.push_back(output.name);
        }

        auto stamped_conditional = std::make_shared<StampedConditional>(
            std::move(predicate_plan),
            std::move(then_plan),
            std::move(else_plan),
            std::move(output_names),
            stream,
            allow_unlinked_backward_for_cross_plan_linking);

        std::vector<StampedExecutionStage> stages;
        stages.emplace_back(stamped_conditional);
        return StampedExecutionPlan(std::move(stages), std::move(shared_outputs), stream);
    }

    if (accumulatesIntoGradOutputs(backward_config) && preallocated_outputs.empty()) {
        throw std::runtime_error(
            "Backward equations compiled with accumulate_grad_outputs=true require caller-provided gradient output tensors when stamping.");
    }

    static const std::unordered_map<std::string, float> empty_scalar_inputs;

    const std::unordered_map<std::string, std::vector<uint64_t>> requestedOutputShapesWithOutputs =
        mergeRequestedOutputShapesWithProvidedOutputs(preallocated_outputs, requestedOutputShapes, backward_config);

    std::unordered_map<uint32_t, RuntimeInputValue> compile_root_values =
        accumulatesIntoGradOutputs(backward_config)
            ? bindRootInputs(inputs, empty_scalar_inputs, tensor_scalar_inputs, &preallocated_outputs)
            : bindRootInputsForCompilation(inputs, empty_scalar_inputs, tensor_scalar_inputs, requestedOutputShapesWithOutputs);
    const auto effectiveRequestedOutputShapes =
        defaultBackwardRequestedOutputShapes(backward_config, root_inputs, compile_root_values, requestedOutputShapesWithOutputs);

    if (accumulatesIntoGradOutputs(backward_config)) {
        validateBackwardAccumulationOutputs(backward_config, inputs, preallocated_outputs, effectiveRequestedOutputShapes);
    }

    const std::shared_ptr<CompiledOutputs> compiled_outputs = compileForRootValues(compile_root_values);

    std::unordered_map<uint32_t, RuntimeInputValue> values = accumulatesIntoGradOutputs(backward_config)
                                                                 ? compile_root_values
                                                                 : bindRootInputs(inputs, empty_scalar_inputs, tensor_scalar_inputs, {});

    std::unordered_map<std::string, Tensor> preallocated_final_outputs_by_name = preallocated_outputs;

    std::unordered_map<uint32_t, CompiledValueAlias> alias_by_value_id;
    alias_by_value_id.reserve(compiled_outputs->value_aliases.size());
    for (const CompiledValueAlias& alias : compiled_outputs->value_aliases) {
        alias_by_value_id.emplace(alias.value_id, alias);
    }

    auto ultimateAliasSourceValueId = [&](uint32_t value_id) -> std::optional<uint32_t> {
        uint32_t current = value_id;
        bool traversed_alias = false;
        std::unordered_set<uint32_t> visited;
        while (true) {
            auto alias_it = alias_by_value_id.find(current);
            if (alias_it == alias_by_value_id.end()) {
                return traversed_alias ? std::optional<uint32_t>(current) : std::nullopt;
            }
            if (!visited.insert(current).second) {
                throw std::runtime_error("Cycle detected while resolving reshape alias source value.");
            }
            current = alias_it->second.source_value_id;
            traversed_alias = true;
        }
    };

    // BR4 maps each requested logical GELU output to the compiled value produced
    // by its fused MATMUL/GEMM stage. Capture the stamped operation's auxiliary
    // tensor at stage-construction time; producer indices can be reordered later.
    std::unordered_map<uint32_t, uint32_t> retained_forward_epilogue_aux_node_by_value_id;
    if (!retained_forward_epilogue_aux_node_indices.empty()) {
        std::unordered_map<std::string, uint32_t> requested_aux_node_by_output_name;
        requested_aux_node_by_output_name.reserve(retained_forward_epilogue_aux_node_indices.size());
        const std::unordered_set<uint32_t> requested_aux_nodes(retained_forward_epilogue_aux_node_indices.begin(),
                                                               retained_forward_epilogue_aux_node_indices.end());
        for (const NamedOutput& output : outputs_template.outputs) {
            if (requested_aux_nodes.contains(output.node_idx) && !isDirectConv1dFoldNode(*outputs_template.expr, output.node_idx)) {
                requested_aux_node_by_output_name.emplace(output.name, output.node_idx);
            }
        }
        for (const CompiledStageOutput& final_output : compiled_outputs->final_outputs) {
            auto requested_it = requested_aux_node_by_output_name.find(final_output.name);
            if (requested_it == requested_aux_node_by_output_name.end()) {
                continue;
            }
            const uint32_t producer_value_id =
                ultimateAliasSourceValueId(final_output.value_id).value_or(final_output.value_id);
            auto [existing_it, inserted] =
                retained_forward_epilogue_aux_node_by_value_id.emplace(producer_value_id, requested_it->second);
            if (!inserted && existing_it->second != requested_it->second) {
                throw std::runtime_error(
                    "Two retained forward GELU auxiliary requests unexpectedly resolve to one compiled producer value.");
            }
        }
        // A fold's request is not mapped here: its stage names the node it keeps its pre-activation for.
        size_t fold_requests = 0;
        for (uint32_t node_idx : retained_forward_epilogue_aux_node_indices) {
            if (isDirectConv1dFoldNode(*outputs_template.expr, node_idx)) ++fold_requests;
        }
        if (retained_forward_epilogue_aux_node_by_value_id.size() + fold_requests != retained_forward_epilogue_aux_node_indices.size()) {
            throw std::runtime_error(
                "Could not map every retained forward GELU epilogue auxiliary request to a compiled public-output producer.");
        }
    }
    std::unordered_map<uint32_t, Tensor> retained_forward_epilogue_aux_values;
    retained_forward_epilogue_aux_values.reserve(retained_forward_epilogue_aux_node_indices.size());

    // A specialized stage should write directly into a caller-preallocated final output
    // whenever that final logical value has a unique destination.  Stage-local output names
    // are not required to match public output names, so name-only routing can otherwise force
    // a temporary full-capacity tensor followed by an unnecessary materialization copy.  That
    // is especially costly for ragged bucketed stages: a GEMM/RMSNorm may execute only a small
    // selected row bucket while a fallback D2D materialization copies the entire allocation.
    //
    // Do not broaden in-place update semantics while doing this optimization.  Optimizer
    // outputs intentionally alias weights/state root inputs, and the Expression DAG still
    // refers to the old root value until all of its readers have completed.  Such aliased
    // outputs keep the historical name-based/materialization path unless a stage was already
    // explicitly named as that final output.  Otherwise routing by logical value id can make
    // an internal producer overwrite the root allocation too early and create an impossible
    // write-after-read/dataflow dependency cycle.
    std::unordered_set<uint64_t> root_input_tensor_ids;
    root_input_tensor_ids.reserve(inputs.size() + tensor_scalar_inputs.size());
    for (const auto& input : inputs) {
        root_input_tensor_ids.insert(input.second.getTensorId());
    }
    for (const auto& tensor_scalar_input : tensor_scalar_inputs) {
        root_input_tensor_ids.insert(tensor_scalar_input.second.buffer.getTensorId());
    }

    // Keep duplicate public outputs of the same mathematical value on the existing
    // materialization path unless they intentionally share the exact same destination.  One
    // producer cannot directly target two distinct caller-provided allocations.
    std::unordered_map<uint32_t, Tensor> direct_preallocated_final_by_value_id;
    std::unordered_set<uint32_t> ambiguous_direct_preallocated_value_ids;
    for (const CompiledStageOutput& final_output : compiled_outputs->final_outputs) {
        if (alias_by_value_id.contains(final_output.value_id)) {
            continue;
        }
        auto destination_it = preallocated_final_outputs_by_name.find(final_output.name);
        if (destination_it == preallocated_final_outputs_by_name.end()) {
            continue;
        }
        if (root_input_tensor_ids.contains(destination_it->second.getTensorId())) {
            continue;
        }

        if (ambiguous_direct_preallocated_value_ids.contains(final_output.value_id)) {
            continue;
        }
        auto [existing_it, inserted] =
            direct_preallocated_final_by_value_id.emplace(final_output.value_id, destination_it->second);
        if (!inserted && existing_it->second.getTensorId() != destination_it->second.getTensorId()) {
            direct_preallocated_final_by_value_id.erase(existing_it);
            ambiguous_direct_preallocated_value_ids.insert(final_output.value_id);
        }
    }

    std::unordered_map<uint32_t, Tensor> preallocated_outputs_by_source_value_id;
    for (const CompiledStageOutput& final_output : compiled_outputs->final_outputs) {
        auto preallocated_it = preallocated_final_outputs_by_name.find(final_output.name);
        if (preallocated_it == preallocated_final_outputs_by_name.end()) {
            continue;
        }
        std::optional<uint32_t> source_value_id = ultimateAliasSourceValueId(final_output.value_id);
        if (source_value_id.has_value()) {
            auto alias_meta_it = alias_by_value_id.find(final_output.value_id);
            if (alias_meta_it == alias_by_value_id.end() || alias_meta_it->second.strides.empty()) {
                preallocated_outputs_by_source_value_id[source_value_id.value()] = preallocated_it->second;
            }
        }
    }

    auto preallocatedDestinationForStageOutput = [&](const CompiledStageOutput& stage_output) -> std::optional<Tensor> {
        auto named_it = preallocated_final_outputs_by_name.find(stage_output.name);
        if (named_it != preallocated_final_outputs_by_name.end()) {
            return named_it->second;
        }
        auto direct_it = direct_preallocated_final_by_value_id.find(stage_output.value_id);
        if (direct_it != direct_preallocated_final_by_value_id.end()) {
            return direct_it->second;
        }
        auto value_it = preallocated_outputs_by_source_value_id.find(stage_output.value_id);
        if (value_it != preallocated_outputs_by_source_value_id.end()) {
            return value_it->second;
        }
        return std::nullopt;
    };

    auto preallocatedForStageOutput = [&](const CompiledStageOutput& stage_output,
                                          const std::vector<uint64_t>& output_dims) -> std::optional<Tensor> {
        std::optional<Tensor> destination = preallocatedDestinationForStageOutput(stage_output);
        if (!destination.has_value()) {
            return std::nullopt;
        }
        Tensor tensor = destination.value();
        std::vector<uint64_t> resolved_output_dims =
            resolveDynamicAliasDims(tensor.getDimensions(), output_dims, true, "Preallocated stage output alias");
        tensor.reshape(resolved_output_dims);
        return tensor;
    };

    // Plan temporaries (PlanTemporaryArena.h). Inside a ScopedPlanTemporaries, a value no output keeps (not a final
    // output, retained forward value or the source a final output aliases) and that a dense stage writes whole on every
    // run goes to a segment of the stamping stream's arena, which every plan on that stream reuses.
    ScopedPlanTemporaries* const plan_temporaries = ScopedPlanTemporaries::active();
    std::shared_ptr<PlanTemporaryArena> plan_temporary_arena;
    // A value is persistent when it shares storage with something the plan hands out. Storage is shared along
    // aliases (a view and its source) and in-place stages (InPlaceRope writes output i into input i's tensor), so a
    // retained RoPE'd projection keeps the projection out of the arena too. Every value in such a group is
    // persistent once any of them is a final output (outputs and retained forward values alike).
    std::unordered_set<uint32_t> persistent_value_ids;
    if (plan_temporaries != nullptr) {
        std::unordered_map<uint32_t, std::vector<uint32_t>> shares_storage_with;
        auto link = [&](uint32_t a, uint32_t b) {
            shares_storage_with[a].push_back(b);
            shares_storage_with[b].push_back(a);
        };
        for (const auto& [value_id, alias] : alias_by_value_id) {
            link(value_id, alias.source_value_id);
        }
        for (const CompiledExecutionStage& stage : compiled_outputs->stages) {
            if (stage.kind != CompiledExecutionStage::Kind::InPlaceRope) {
                continue;
            }
            for (size_t i = 0; i < stage.outputs.size() && i < stage.input_value_ids.size(); ++i) {
                link(stage.input_value_ids[i], stage.outputs[i].value_id);
            }
        }
        std::vector<uint32_t> pending;
        for (const CompiledStageOutput& final_output : compiled_outputs->final_outputs) {
            if (persistent_value_ids.insert(final_output.value_id).second) {
                pending.push_back(final_output.value_id);
            }
        }
        while (!pending.empty()) {
            const uint32_t current = pending.back();
            pending.pop_back();
            auto partners_it = shares_storage_with.find(current);
            if (partners_it == shares_storage_with.end()) {
                continue;
            }
            for (uint32_t partner : partners_it->second) {
                if (persistent_value_ids.insert(partner).second) {
                    pending.push_back(partner);
                }
            }
        }
    }
    auto planTemporaryForStageOutput = [&](const CompiledStageOutput& stage_output,
                                           DataType dtype,
                                           const std::vector<uint64_t>& output_dims,
                                           const TensorPlacement& output_placement) -> std::optional<Tensor> {
        if (plan_temporaries == nullptr || persistent_value_ids.contains(stage_output.value_id) || output_dims.empty()) {
            return std::nullopt;
        }
        if (output_placement.getMemDevice() != TensorPlacement::MemDevices::GPU ||
            output_placement.getDeviceNum() != stream.getGpuNum()) {
            return std::nullopt;
        }
        const TensorDescriptor descriptor(dtype, output_dims);
        if (descriptor.getTotalNumElements() == 0) {
            return std::nullopt;
        }
        uint64_t offset = 0;
        std::shared_ptr<PlanTemporaryArena> arena =
            plan_temporaries->reserve(stream, descriptor.getArraySizeInBytes(), offset);
        if (arena == nullptr) {
            return std::nullopt;
        }
        plan_temporary_arena = arena;
        return Tensor::onBorrowedMemory(output_placement, descriptor, static_cast<char*>(arena->base()) + offset, arena);
    };

    // A packed-row stage writes only the rows of its selected bucket, so its output is a plan temporary only when
    // everything that reads it reads the active rows alone: it is the values of ragged direct Conv1D stages (a fold
    // reads its tap planes so) and of nothing else, and no view of it exists.
    auto readByActiveRowsAlone = [&](uint32_t value_id) {
        for (const auto& [alias_value_id, alias] : alias_by_value_id) {
            if (alias_value_id == value_id || alias.source_value_id == value_id) {
                return false;
            }
        }
        bool read = false;
        for (const CompiledExecutionStage& consumer : compiled_outputs->stages) {
            const size_t uses = static_cast<size_t>(std::count(consumer.input_value_ids.begin(), consumer.input_value_ids.end(), value_id));
            if (uses == 0) {
                continue;
            }
            if (consumer.kind != CompiledExecutionStage::Kind::DirectConv1d || !consumer.direct_conv1d || !consumer.direct_conv1d->ragged() ||
                uses != 1 || consumer.input_value_ids.front() != value_id) {
                return false;
            }
            read = true;
        }
        return read;
    };

    // The other way round: a value whose producer writes its active rows and nothing past them (a fold's plane
    // gradient) is a plan temporary when everything that reads it, directly or through a view, is a matmul stage that
    // takes it as packed rows. Such a stage zeroes the rows between the active ones and its bucket (SanitizePackedTail)
    // and reads none past the bucket.
    auto readByPackedRowMatmulsAlone = [&](uint32_t value_id) {
        std::unordered_set<uint32_t> ids = {value_id};
        for (bool grew = true; grew;) {
            grew = false;
            for (const auto& [alias_value_id, alias] : alias_by_value_id) {
                if (ids.contains(alias.source_value_id) && ids.insert(alias_value_id).second) {
                    grew = true;
                }
            }
        }
        bool read = false;
        for (const CompiledExecutionStage& consumer : compiled_outputs->stages) {
            for (size_t i = 0; i < consumer.input_value_ids.size(); ++i) {
                if (!ids.contains(consumer.input_value_ids[i])) {
                    continue;
                }
                if (consumer.kind != CompiledExecutionStage::Kind::Matmul || !consumer.matmul ||
                    consumer.matmul->ragged_offsets_input_slot == UINT32_MAX) {
                    return false;
                }
                const MatmulPackedRowBinding binding = consumer.matmul->packed_row_binding;
                const bool packed = (i == 0 && (binding == MatmulPackedRowBinding::RowsA || binding == MatmulPackedRowBinding::RowsAAndRowsB)) ||
                                    (i == 1 && (binding == MatmulPackedRowBinding::RowsB || binding == MatmulPackedRowBinding::RowsAAndRowsB));
                if (!packed) {
                    return false;
                }
                read = true;
            }
        }
        return read;
    };

    std::vector<StampedExecutionStage> stampedStages;
    stampedStages.reserve(compiled_outputs->stages.size());

    std::unordered_map<uint32_t, uint32_t> producer_stage_by_value_id;
    producer_stage_by_value_id.reserve(compiled_outputs->stages.size() * 2);

    // Padded-ragged physical values are kept separate from the logical packed
    // tensor map. A logical value becomes authoritative in this map when a
    // compatible stage produces it; values[] is populated only if/when an
    // incompatible consumer or a public output requires a packed boundary.
    struct RuntimePaddedRaggedValue {
        std::shared_ptr<PaddedRaggedSequence> value;
        CompiledPaddedRaggedValueRepresentation representation;
    };
    std::unordered_map<uint64_t, RuntimePaddedRaggedValue> padded_ragged_values;
    std::unordered_map<uint64_t, uint32_t> padded_producer_stage_by_key;
    std::unordered_map<uint32_t, uint64_t> authoritative_padded_key_by_value_id;

    auto makePaddedRaggedValue = [&](const CompiledPaddedRaggedValueRepresentation& representation,
                                     const Tensor& offsets,
                                     const TensorPlacement& placement) -> std::shared_ptr<PaddedRaggedSequence> {
        if (representation.width_capacities.empty()) {
            throw std::runtime_error("Padded ragged representation has no placement-time width capacities.");
        }
        const CompiledPaddedRaggedSequenceLayout& layout = representation.layout;
        if (offsets.getDataType() != layout.offset_dtype ||
            offsets.getDimensions() != std::vector<uint64_t>({layout.batch_size + 1})) {
            throw std::runtime_error("Padded ragged representation offsets do not match its compiled layout.");
        }
        const uint64_t reserved_width = representation.width_capacities.back();
        PaddedRaggedSequencePlan plan;
        plan.valuesDataType = layout.values_dtype;
        plan.offsetsDataType = layout.offset_dtype;
        plan.batchSize = layout.batch_size;
        plan.maxTotalValues = layout.max_total_values;
        plan.maxValuesPerRow = layout.max_values_per_row;
        plan.channels = layout.channels;
        plan.activeValues = 0;
        plan.widthCapacity = reserved_width;
        plan.valueElements = checkedMulU64(
            checkedMulU64(layout.batch_size, layout.channels, "Padded-ragged reserved B*C"),
            reserved_width,
            "Padded-ragged reserved B*C*W");
        const float element_bytes = TensorDescriptor::getElementSizeInBytes(layout.values_dtype);
        const uint64_t whole_element_bytes = static_cast<uint64_t>(element_bytes);
        if (whole_element_bytes == 0 || static_cast<float>(whole_element_bytes) != element_bytes) {
            throw std::runtime_error("Padded ragged representation requires a whole-byte value dtype.");
        }
        plan.valueBytes = checkedMulU64(
            plan.valueElements, whole_element_bytes, "Padded-ragged reserved value bytes");
        return std::make_shared<PaddedRaggedSequence>(plan, offsets, placement, reserved_width);
    };

    // Caller-provided final outputs can intentionally alias root inputs. Optimizers rely on this for in-place
    // weights/state updates. The logical Expression DAG is SSA-like, so a root input remains the old value even when
    // another terminal branch writes the same physical allocation. Dataflow dependencies alone do not encode that
    // write-after-read lifetime. Record physical reads of unproduced/root values and direct writes into caller storage;
    // once all stages are stamped, add the missing anti-dependencies and stably topologically reorder the stages.
    // This keeps genuine branch parallelism while preventing an in-place optimizer-state output from racing a sibling
    // branch that still consumes the old state.
    std::vector<std::vector<uint64_t>> external_read_tensor_ids_by_stage;
    std::vector<std::vector<uint64_t>> preallocated_write_tensor_ids_by_stage;

    auto runtimeInputTensorId = [](const RuntimeInputValue& value) -> std::optional<uint64_t> {
        if (const Tensor* tensor = std::get_if<Tensor>(&value)) {
            return tensor->getTensorId();
        }
        if (const StridedSpan* span = std::get_if<StridedSpan>(&value)) {
            return span->getSourceTensor().getTensorId();  // reading a span reads its source
        }
        if (const TensorScalarBinding* binding = std::get_if<TensorScalarBinding>(&value)) {
            return binding->buffer.getTensorId();
        }
        return std::nullopt;
    };

    auto appendUniqueTensorId = [](std::vector<uint64_t>& tensor_ids, uint64_t tensor_id) {
        if (std::find(tensor_ids.begin(), tensor_ids.end(), tensor_id) == tensor_ids.end()) {
            tensor_ids.push_back(tensor_id);
        }
    };

    std::unordered_set<uint64_t> input_tensor_ids;
    input_tensor_ids.reserve(inputs.size() + tensor_scalar_inputs.size());
    for (const auto& input : inputs) {
        input_tensor_ids.insert(input.second.getTensorId());
    }
    for (const auto& tensor_scalar_input : tensor_scalar_inputs) {
        input_tensor_ids.insert(tensor_scalar_input.second.buffer.getTensorId());
    }

    std::unordered_set<uint64_t> aliased_preallocated_tensor_ids;
    aliased_preallocated_tensor_ids.reserve(preallocated_final_outputs_by_name.size());
    for (const auto& preallocated_output : preallocated_final_outputs_by_name) {
        const uint64_t tensor_id = preallocated_output.second.getTensorId();
        if (input_tensor_ids.contains(tensor_id)) {
            aliased_preallocated_tensor_ids.insert(tensor_id);
        }
    }

    // A span value that a consumer of dense storage reads (every consumer but fused kernels, plain MATMUL operands and
    // reductions) is copied once into a dense tensor of its own, which all such consumers then read; the layers are
    // not taught strides. A span that is its whole source in the source's dense layout is the source, reshaped: no copy.
    struct DenseValue {
        Tensor tensor;
        // The stage a consumer depends on for it: the copy, else the value's producer (none for a root input).
        std::optional<uint32_t> stage_index;
    };
    std::unordered_map<uint32_t, DenseValue> dense_copy_by_value_id;
    auto denseTensorForValue = [&](uint32_t value_id) -> DenseValue {
        auto value_it = values.find(value_id);
        if (value_it == values.end()) {
            throw std::runtime_error("Missing value for a dense-storage consumer.");
        }
        std::optional<uint32_t> producer_stage_idx;
        auto producer_it = producer_stage_by_value_id.find(value_id);
        if (producer_it != producer_stage_by_value_id.end()) {
            producer_stage_idx = producer_it->second;
        }
        if (const Tensor* tensor = std::get_if<Tensor>(&value_it->second)) {
            return DenseValue{*tensor, producer_stage_idx};
        }
        const StridedSpan* span = std::get_if<StridedSpan>(&value_it->second);
        if (span == nullptr) {
            throw std::runtime_error("A dense-storage consumer expected a tensor value.");
        }
        const Tensor& source = span->getSourceTensor();
        if (span->isDenseContiguous() && span->getStorage().offset == 0 &&
            span->getTotalNumElements() == source.getTotalNumElements()) {
            Tensor reshaped = source;
            reshaped.reshape(span->getDimensions());
            return DenseValue{reshaped, producer_stage_idx};
        }
        auto copy_it = dense_copy_by_value_id.find(value_id);
        if (copy_it != dense_copy_by_value_id.end()) {
            return copy_it->second;
        }

        Tensor dense(span->getPlacement(), span->getDescriptor());
        const uint32_t copy_stage_idx = static_cast<uint32_t>(stampedStages.size());
        std::vector<uint32_t> copy_dependencies;
        if (producer_stage_idx.has_value()) {
            copy_dependencies.push_back(producer_stage_idx.value());
        }
        stampedStages.emplace_back(std::make_shared<StampedDenseCopy>(*span, dense, stream), std::move(copy_dependencies));
        if (!aliased_preallocated_tensor_ids.empty()) {
            while (external_read_tensor_ids_by_stage.size() < stampedStages.size()) {
                external_read_tensor_ids_by_stage.emplace_back();
                preallocated_write_tensor_ids_by_stage.emplace_back();
            }
            if (!producer_stage_idx.has_value() && aliased_preallocated_tensor_ids.contains(source.getTensorId())) {
                appendUniqueTensorId(external_read_tensor_ids_by_stage[copy_stage_idx], source.getTensorId());
            }
        }
        DenseValue copied{dense, copy_stage_idx};
        dense_copy_by_value_id.emplace(value_id, copied);
        return copied;
    };

    std::unordered_map<uint32_t, std::shared_ptr<AttentionForwardState>> attention_forward_state_by_stage_idx;
    attention_forward_state_by_stage_idx.reserve(compiled_outputs->stages.size());


    auto stageDependsOn = [&](const std::vector<uint32_t>& direct_dependencies, uint32_t candidate_stage_idx) {
        std::unordered_set<uint32_t> visited;
        std::function<bool(uint32_t)> visit = [&](uint32_t stage_idx) -> bool {
            if (stage_idx == candidate_stage_idx) {
                return true;
            }
            if (stage_idx >= stampedStages.size() || !visited.insert(stage_idx).second) {
                return false;
            }
            for (uint32_t dep : stampedStages[stage_idx].dependency_stage_indices) {
                if (visit(dep)) {
                    return true;
                }
            }
            return false;
        };

        for (uint32_t dep : direct_dependencies) {
            if (visit(dep)) {
                return true;
            }
        }
        return false;
    };

    auto purePaddedRaggedExtentAlias = [&](const CompiledExecutionStage& stage)
        -> std::optional<std::pair<uint32_t, uint32_t>> {
        if (stage.kind != CompiledExecutionStage::Kind::FusedKernel || stage.outputs.size() != 1 ||
            stage.outputs[0].local_node_idx >= stage.expr.nodes.size()) {
            return std::nullopt;
        }
        const ExprNode& marker = stage.expr.nodes[stage.outputs[0].local_node_idx];
        if (marker.op != ExprOp::RAGGED_VALUEWISE_EXTENT || marker.lhs >= stage.expr.nodes.size() ||
            marker.rhs >= stage.expr.nodes.size()) {
            return std::nullopt;
        }
        size_t non_input_nodes = 0;
        for (const ExprNode& node : stage.expr.nodes) {
            if (node.op != ExprOp::INPUT) {
                ++non_input_nodes;
            }
        }
        if (non_input_nodes != 1) {
            return std::nullopt;
        }
        const ExprNode& values_input = stage.expr.nodes[marker.lhs];
        const ExprNode& offsets_input = stage.expr.nodes[marker.rhs];
        if (values_input.op != ExprOp::INPUT || offsets_input.op != ExprOp::INPUT ||
            values_input.input_slot >= stage.input_value_ids.size() || offsets_input.input_slot >= stage.input_value_ids.size()) {
            return std::nullopt;
        }
        return std::pair<uint32_t, uint32_t>{stage.input_value_ids[values_input.input_slot],
                                              stage.input_value_ids[offsets_input.input_slot]};
    };

    std::function<void(uint32_t)> ensurePackedValue;
    ensurePackedValue = [&](uint32_t value_id) {
        if (values.contains(value_id)) {
            return;
        }

        auto alias_it = alias_by_value_id.find(value_id);
        if (alias_it != alias_by_value_id.end()) {
            ensurePackedValue(alias_it->second.source_value_id);
            applyAvailableValueAliases(compiled_outputs->value_aliases, values, &producer_stage_by_value_id);
            if (values.contains(value_id)) {
                return;
            }
        }

        auto authoritative_it = authoritative_padded_key_by_value_id.find(value_id);
        if (authoritative_it == authoritative_padded_key_by_value_id.end()) {
            throw std::runtime_error("Missing logical packed value and no retained padded-ragged representation is available.");
        }
        const uint64_t key = authoritative_it->second;
        auto padded_it = padded_ragged_values.find(key);
        auto producer_it = padded_producer_stage_by_key.find(key);
        if (padded_it == padded_ragged_values.end() || producer_it == padded_producer_stage_by_key.end() ||
            !padded_it->second.value) {
            throw std::runtime_error("Retained padded-ragged value is missing its physical value or producer stage.");
        }

        const CompiledPaddedRaggedSequenceLayout& layout = padded_it->second.representation.layout;
        Tensor packed;
        auto preallocated_it = direct_preallocated_final_by_value_id.find(value_id);
        if (preallocated_it != direct_preallocated_final_by_value_id.end()) {
            packed = preallocated_it->second;
        } else {
            auto source_preallocated_it = preallocated_outputs_by_source_value_id.find(value_id);
            if (source_preallocated_it != preallocated_outputs_by_source_value_id.end()) {
                packed = source_preallocated_it->second;
                packed.reshape({layout.max_total_values, layout.channels});
            } else {
                Tensor storage = padded_it->second.value->getPaddedValuesStorage();
                packed = Tensor(storage.getPlacement(),
                                TensorDescriptor(layout.values_dtype, {layout.max_total_values, layout.channels}));
            }
        }
        if (packed.getDataType() != layout.values_dtype ||
            packed.getDimensions() != std::vector<uint64_t>({layout.max_total_values, layout.channels})) {
            throw std::runtime_error("Preallocated padded-ragged exit tensor does not match the logical packed layout.");
        }

        const uint32_t unpack_stage_idx = static_cast<uint32_t>(stampedStages.size());
        std::shared_ptr<StampedPaddedRaggedUnpack> unpack =
            std::make_shared<StampedPaddedRaggedUnpack>(layout,
                                                       padded_it->second.representation.width_capacities,
                                                       padded_it->second.value,
                                                       packed,
                                                       stream);
        stampedStages.emplace_back(unpack, std::vector<uint32_t>{producer_it->second}, 0);
        values[value_id] = packed;
        producer_stage_by_value_id[value_id] = unpack_stage_idx;

        if (!aliased_preallocated_tensor_ids.empty()) {
            while (external_read_tensor_ids_by_stage.size() < stampedStages.size()) {
                external_read_tensor_ids_by_stage.emplace_back();
                preallocated_write_tensor_ids_by_stage.emplace_back();
            }
            if (aliased_preallocated_tensor_ids.contains(packed.getTensorId())) {
                appendUniqueTensorId(preallocated_write_tensor_ids_by_stage[unpack_stage_idx], packed.getTensorId());
            }
        }
    };

    auto ensurePaddedValue = [&](uint32_t value_id,
                                 const CompiledPaddedRaggedValueRepresentation& representation,
                                 const Tensor& offsets_tensor) -> RuntimePaddedRaggedValue& {
        const uint64_t key = paddedRaggedRepresentationKey(value_id, representation.offsets_value_id);
        auto existing_it = padded_ragged_values.find(key);
        if (existing_it != padded_ragged_values.end()) {
            if (existing_it->second.representation != representation || !existing_it->second.value) {
                throw std::runtime_error("Retained padded value has a conflicting physical representation.");
            }
            return existing_it->second;
        }

        ensurePackedValue(value_id);
        auto packed_it = values.find(value_id);
        if (packed_it == values.end() || !runtimeInputIsTensor(packed_it->second)) {
            throw std::runtime_error("Padded-region entry requires a materialized packed tensor value.");
        }
        // The pack reads dense storage: a span value enters through its dense copy.
        const DenseValue packed_dense = denseTensorForValue(value_id);
        Tensor packed_values = packed_dense.tensor;
        const std::vector<uint64_t> expected_dims{representation.layout.max_total_values,
                                                  representation.layout.channels};
        if (packed_values.getDataType() != representation.layout.values_dtype ||
            packed_values.getDimensions() != expected_dims) {
            throw std::runtime_error("Packed-region entry tensor does not match its padded representation.");
        }
        std::shared_ptr<PaddedRaggedSequence> padded =
            makePaddedRaggedValue(representation, offsets_tensor, packed_values.getPlacement());

        std::vector<uint32_t> dependencies;
        if (packed_dense.stage_index.has_value()) {
            dependencies.push_back(packed_dense.stage_index.value());
        }
        auto offsets_producer_it = producer_stage_by_value_id.find(representation.offsets_value_id);
        if (offsets_producer_it != producer_stage_by_value_id.end() &&
            std::find(dependencies.begin(), dependencies.end(), offsets_producer_it->second) == dependencies.end()) {
            dependencies.push_back(offsets_producer_it->second);
        }
        std::sort(dependencies.begin(), dependencies.end());

        const uint32_t pack_stage_idx = static_cast<uint32_t>(stampedStages.size());
        std::shared_ptr<StampedPaddedRaggedPack> pack =
            std::make_shared<StampedPaddedRaggedPack>(representation.layout,
                                                     representation.width_capacities,
                                                     packed_values,
                                                     padded,
                                                     stream);
        stampedStages.emplace_back(pack, std::move(dependencies), 0);
        auto [it, inserted] = padded_ragged_values.emplace(
            key, RuntimePaddedRaggedValue{padded, representation});
        if (!inserted) {
            throw std::runtime_error("Padded-region entry was materialized more than once.");
        }
        padded_producer_stage_by_key[key] = pack_stage_idx;

        if (!aliased_preallocated_tensor_ids.empty() &&
            !packed_dense.stage_index.has_value() &&
            aliased_preallocated_tensor_ids.contains(packed_values.getTensorId())) {
            while (external_read_tensor_ids_by_stage.size() < stampedStages.size()) {
                external_read_tensor_ids_by_stage.emplace_back();
                preallocated_write_tensor_ids_by_stage.emplace_back();
            }
            appendUniqueTensorId(external_read_tensor_ids_by_stage[pack_stage_idx], packed_values.getTensorId());
        }
        return it->second;
    };

    applyAvailableValueAliases(compiled_outputs->value_aliases, values, &producer_stage_by_value_id);

    struct PackedTailSanitizationBinding {
        uint64_t tensor_id = 0;
        uint64_t total_num_elements = 0;
        uint64_t offsets_tensor_id = 0;
        uint64_t offsets_total_num_elements = 0;
        uint64_t producer_generation = 0;
        uint64_t ragged_batch_size = 0;
        uint64_t packed_row_capacity = 0;
        uint32_t stage_index = 0;
        std::shared_ptr<StampedSanitizePackedTail> stage;
    };
    std::vector<PackedTailSanitizationBinding> packed_tail_sanitizations;

    auto ensurePackedTailSanitized = [&](uint32_t value_id,
                                         uint32_t offsets_value_id,
                                         const Tensor& tensor,
                                         const Tensor& offsets,
                                         uint64_t ragged_batch_size,
                                         uint64_t packed_row_capacity,
                                         std::vector<uint32_t>& consumer_dependencies,
                                         uint64_t min_bucket_rows = 1) -> uint32_t {
        if (ragged_batch_size == 0 || packed_row_capacity == 0) {
            throw std::runtime_error("SANITIZE_PACKED_TAIL requires compiled packed-row metadata.");
        }

        auto producer_it = producer_stage_by_value_id.find(value_id);
        const uint64_t producer_generation =
            producer_it == producer_stage_by_value_id.end() ? 0 : static_cast<uint64_t>(producer_it->second) + 1;

        for (const PackedTailSanitizationBinding& binding : packed_tail_sanitizations) {
            const bool same_physical_generation =
                binding.tensor_id == tensor.getTensorId() &&
                binding.total_num_elements == tensor.getTotalNumElements() &&
                binding.producer_generation == producer_generation;
            if (!same_physical_generation) {
                continue;
            }
            if (binding.offsets_tensor_id != offsets.getTensorId() ||
                binding.offsets_total_num_elements != offsets.getTotalNumElements() ||
                binding.ragged_batch_size != ragged_batch_size ||
                binding.packed_row_capacity != packed_row_capacity) {
                throw std::runtime_error(
                    "One packed physical value cannot be sanitized against conflicting row-partition metadata.");
            }
            // A consumer that selects larger small buckets: the shared stage zeroes up to its buckets.
            binding.stage->requireMinBucketRows(min_bucket_rows);
            if (std::find(consumer_dependencies.begin(), consumer_dependencies.end(), binding.stage_index) ==
                consumer_dependencies.end()) {
                consumer_dependencies.push_back(binding.stage_index);
            }
            return binding.stage_index;
        }

        std::vector<uint32_t> sanitize_dependencies;
        if (producer_it != producer_stage_by_value_id.end()) {
            sanitize_dependencies.push_back(producer_it->second);
        }
        auto offsets_producer_it = producer_stage_by_value_id.find(offsets_value_id);
        if (offsets_producer_it != producer_stage_by_value_id.end() &&
            std::find(sanitize_dependencies.begin(), sanitize_dependencies.end(), offsets_producer_it->second) ==
                sanitize_dependencies.end()) {
            sanitize_dependencies.push_back(offsets_producer_it->second);
        }
        std::sort(sanitize_dependencies.begin(), sanitize_dependencies.end());

        const uint32_t sanitize_stage_idx = static_cast<uint32_t>(stampedStages.size());
        std::shared_ptr<StampedSanitizePackedTail> sanitize = std::make_shared<StampedSanitizePackedTail>(
            tensor, offsets, ragged_batch_size, packed_row_capacity, stream, min_bucket_rows);
        stampedStages.emplace_back(sanitize, std::move(sanitize_dependencies));
        packed_tail_sanitizations.push_back(PackedTailSanitizationBinding{
            .tensor_id = tensor.getTensorId(),
            .total_num_elements = tensor.getTotalNumElements(),
            .offsets_tensor_id = offsets.getTensorId(),
            .offsets_total_num_elements = offsets.getTotalNumElements(),
            .producer_generation = producer_generation,
            .ragged_batch_size = ragged_batch_size,
            .packed_row_capacity = packed_row_capacity,
            .stage_index = sanitize_stage_idx,
            .stage = sanitize,
        });
        if (std::find(consumer_dependencies.begin(), consumer_dependencies.end(), sanitize_stage_idx) ==
            consumer_dependencies.end()) {
            consumer_dependencies.push_back(sanitize_stage_idx);
        }
        return sanitize_stage_idx;
    };

    struct PaddedTailSanitizationBinding {
        uint64_t tensor_id = 0;
        uint64_t total_num_elements = 0;
        uint64_t offsets_tensor_id = 0;
        uint64_t offsets_total_num_elements = 0;
        uint32_t producer_stage_index = UINT32_MAX;
        CompiledPaddedRaggedSequenceLayout layout;
        std::vector<uint64_t> width_capacities;
        uint32_t stage_index = 0;
    };
    std::vector<PaddedTailSanitizationBinding> padded_tail_sanitizations;

    auto ensurePaddedTailSanitized = [&](const std::shared_ptr<PaddedRaggedSequence>& padded_value,
                                         const CompiledPaddedRaggedValueRepresentation& representation,
                                         uint32_t producer_stage_index,
                                         const Tensor& offsets,
                                         std::vector<uint32_t>& consumer_dependencies) -> uint32_t {
        if (!padded_value) {
            throw std::runtime_error("SANITIZE_PADDED_RAGGED_TAIL requires a physical padded value.");
        }
        if (producer_stage_index >= stampedStages.size()) {
            throw std::runtime_error("SANITIZE_PADDED_RAGGED_TAIL requires the padded producer to precede sanitation.");
        }
        if (representation.width_capacities.empty()) {
            throw std::runtime_error("SANITIZE_PADDED_RAGGED_TAIL requires a placement-time width family.");
        }

        const Tensor storage = padded_value->getPaddedValuesStorage();
        const Tensor canonical_offsets = padded_value->getRowOffsets();
        const PaddedRaggedSequencePlan& plan = padded_value->getPlan();
        const CompiledPaddedRaggedSequenceLayout& layout = representation.layout;
        if (canonical_offsets.getTensorId() != offsets.getTensorId() ||
            canonical_offsets.getTotalNumElements() != offsets.getTotalNumElements()) {
            throw std::runtime_error(
                "SANITIZE_PADDED_RAGGED_TAIL padded value does not use the requested canonical offsets slice.");
        }
        if (plan.valuesDataType != layout.values_dtype || plan.offsetsDataType != layout.offset_dtype ||
            plan.batchSize != layout.batch_size || plan.maxTotalValues != layout.max_total_values ||
            plan.maxValuesPerRow != layout.max_values_per_row || plan.channels != layout.channels) {
            throw std::runtime_error(
                "SANITIZE_PADDED_RAGGED_TAIL physical value does not match its compiler representation.");
        }

        // The producer stage is part of the identity intentionally. A later
        // producer may reuse the same allocation/slice, but that is a new
        // physical generation whose inactive tail is undefined again.
        for (const PaddedTailSanitizationBinding& binding : padded_tail_sanitizations) {
            const bool same_physical_generation =
                binding.tensor_id == storage.getTensorId() &&
                binding.total_num_elements == storage.getTotalNumElements() &&
                binding.producer_stage_index == producer_stage_index;
            if (!same_physical_generation) {
                continue;
            }
            if (binding.offsets_tensor_id != offsets.getTensorId() ||
                binding.offsets_total_num_elements != offsets.getTotalNumElements() || binding.layout != layout ||
                binding.width_capacities != representation.width_capacities) {
                throw std::runtime_error(
                    "One padded physical generation cannot be sanitized against conflicting ragged representation metadata.");
            }
            if (std::find(consumer_dependencies.begin(), consumer_dependencies.end(), binding.stage_index) ==
                consumer_dependencies.end()) {
                consumer_dependencies.push_back(binding.stage_index);
            }
            return binding.stage_index;
        }

        std::vector<uint32_t> sanitize_dependencies{producer_stage_index};
        auto offsets_producer_it = producer_stage_by_value_id.find(representation.offsets_value_id);
        if (offsets_producer_it != producer_stage_by_value_id.end() &&
            std::find(sanitize_dependencies.begin(), sanitize_dependencies.end(), offsets_producer_it->second) ==
                sanitize_dependencies.end()) {
            sanitize_dependencies.push_back(offsets_producer_it->second);
        }
        std::sort(sanitize_dependencies.begin(), sanitize_dependencies.end());

        const uint32_t sanitize_stage_idx = static_cast<uint32_t>(stampedStages.size());
        auto sanitize = std::make_shared<StampedSanitizePaddedRaggedTail>(
            padded_value, representation.width_capacities, stream);
        stampedStages.emplace_back(sanitize, std::move(sanitize_dependencies));
        padded_tail_sanitizations.push_back(PaddedTailSanitizationBinding{
            .tensor_id = storage.getTensorId(),
            .total_num_elements = storage.getTotalNumElements(),
            .offsets_tensor_id = offsets.getTensorId(),
            .offsets_total_num_elements = offsets.getTotalNumElements(),
            .producer_stage_index = producer_stage_index,
            .layout = layout,
            .width_capacities = representation.width_capacities,
            .stage_index = sanitize_stage_idx,
        });
        if (std::find(consumer_dependencies.begin(), consumer_dependencies.end(), sanitize_stage_idx) ==
            consumer_dependencies.end()) {
            consumer_dependencies.push_back(sanitize_stage_idx);
        }
        return sanitize_stage_idx;
    };

    for (size_t stage_idx = 0; stage_idx < compiled_outputs->stages.size(); ++stage_idx) {
        const CompiledExecutionStage& stage = compiled_outputs->stages.at(stage_idx);
        applyAvailableValueAliases(compiled_outputs->value_aliases, values, &producer_stage_by_value_id);

        // Row-partition carrier shape is a runtime physical contract, not
        // output-shape metadata or FLOP telemetry. Validate it at the real
        // execution-plan stamping boundary, before any ragged marker can be
        // elided as a retained padded alias.
        validateRaggedValuewiseExtentCarriersForStamp(stage, values);

        const std::optional<std::pair<uint32_t, uint32_t>> extent_alias = purePaddedRaggedExtentAlias(stage);
        if (extent_alias.has_value()) {
            const auto output_representation_it =
                compiled_outputs->padded_ragged_values.find(
                    paddedRaggedRepresentationKey(stage.outputs[0].value_id, extent_alias->second));
            if (output_representation_it != compiled_outputs->padded_ragged_values.end()) {
                const auto [source_value_id, offsets_value_id] = extent_alias.value();
                const uint64_t source_key = paddedRaggedRepresentationKey(source_value_id, offsets_value_id);
                auto source_it = padded_ragged_values.find(source_key);
                // Elide the metadata marker only when the source currently
                // exists solely in retained padded form. If packed storage is
                // already available (for example a root/output branch), keep
                // that packed branch packed instead of manufacturing a needless
                // padded exit later.
                if (source_it != padded_ragged_values.end() && !values.contains(source_value_id)) {
                    auto source_producer_it = padded_producer_stage_by_key.find(source_key);
                    if (source_producer_it == padded_producer_stage_by_key.end()) {
                        throw std::runtime_error(
                            "Retained padded extent-marker source is missing its producer stage.");
                    }
                    const uint64_t output_key = paddedRaggedRepresentationKey(stage.outputs[0].value_id, offsets_value_id);
                    if (padded_ragged_values.contains(output_key) ||
                        authoritative_padded_key_by_value_id.contains(stage.outputs[0].value_id)) {
                        throw std::runtime_error("Extent-marker padded output was produced more than once.");
                    }
                    padded_ragged_values.emplace(
                        output_key,
                        RuntimePaddedRaggedValue{source_it->second.value, output_representation_it->second});
                    padded_producer_stage_by_key[output_key] = source_producer_it->second;
                    authoritative_padded_key_by_value_id[stage.outputs[0].value_id] = output_key;
                    values.erase(stage.outputs[0].value_id);
                    producer_stage_by_value_id.erase(stage.outputs[0].value_id);
                    applyAvailableValueAliases(compiled_outputs->value_aliases, values, &producer_stage_by_value_id);
                    continue;
                }
                // The compiler records padded representation capability even
                // for a packed region entry. If that capability has not become
                // authoritative yet, execute the metadata marker normally on
                // the packed value; a later compatible consumer will insert
                // the single entry pack at its actual representation boundary.
            }
        }

        auto t8b_stage_it = compiled_outputs->padded_ragged_fused_stage_offsets.find(static_cast<uint32_t>(stage_idx));
        if (t8b_stage_it != compiled_outputs->padded_ragged_fused_stage_offsets.end()) {
            if (stage.kind != CompiledExecutionStage::Kind::FusedKernel || !stage.flat || stage.outputs.size() != 1 ||
                stage.input_value_ids.size() != stage.expr.inputs.size()) {
                throw std::runtime_error("Padded-ragged fused-stage metadata points at an invalid stage.");
            }
            const uint32_t offsets_value_id = t8b_stage_it->second;
            ensurePackedValue(offsets_value_id);
            auto offsets_it = values.find(offsets_value_id);
            if (offsets_it == values.end() || !std::holds_alternative<Tensor>(offsets_it->second)) {
                throw std::runtime_error(
                    "Padded-ragged pointwise stage is missing canonical row offsets (a tensor, not a strided view).");
            }
            Tensor offsets_tensor = std::get<Tensor>(offsets_it->second);

            const auto first_output_rep_it = compiled_outputs->padded_ragged_values.find(
                paddedRaggedRepresentationKey(stage.outputs.front().value_id, offsets_value_id));
            if (first_output_rep_it == compiled_outputs->padded_ragged_values.end()) {
                throw std::runtime_error("Padded-ragged pointwise output is missing its compiler representation.");
            }
            const CompiledPaddedRaggedValueRepresentation anchor_representation = first_output_rep_it->second;
            const CompiledPaddedRaggedSequenceLayout& anchor_layout = anchor_representation.layout;
            if (anchor_layout.channels == 0 || anchor_layout.batch_size == 0 || anchor_representation.width_capacities.empty()) {
                throw std::runtime_error("Padded-ragged pointwise representation is structurally incomplete.");
            }

            std::vector<PaddedRaggedPointwiseInputAccess> input_access(
                stage.input_value_ids.size(), PaddedRaggedPointwiseInputAccess::ScalarTensor);
            std::vector<RuntimeInputValue> static_inputs(stage.input_value_ids.size(), RuntimeInputValue{0.0F});
            std::vector<std::shared_ptr<PaddedRaggedSequence>> padded_inputs(stage.input_value_ids.size(), nullptr);
            std::vector<std::optional<CompiledPaddedRaggedValueRepresentation>> requested_padded_inputs(
                stage.input_value_ids.size());
            bool padded_compatible = true;

            auto structuralInputRepresentation = [&](DataType dtype) {
                CompiledPaddedRaggedValueRepresentation representation = anchor_representation;
                representation.layout.values_dtype = dtype;
                return representation;
            };

            for (size_t input_idx = 0; input_idx < stage.input_value_ids.size(); ++input_idx) {
                const uint32_t value_id = stage.input_value_ids[input_idx];
                const NamedInput::Kind input_kind = stage.expr.inputs[input_idx].kind;
                if (value_id == offsets_value_id && input_kind == NamedInput::Kind::Tensor) {
                    input_access[input_idx] = PaddedRaggedPointwiseInputAccess::MetadataTensor;
                    static_inputs[input_idx] = offsets_tensor;
                    continue;
                }
                if (input_kind != NamedInput::Kind::Tensor) {
                    ensurePackedValue(value_id);
                    auto value_it = values.find(value_id);
                    if (value_it == values.end()) {
                        throw std::runtime_error("Padded pointwise fused stage is missing a runtime scalar input.");
                    }
                    static_inputs[input_idx] = value_it->second;
                    input_access[input_idx] = PaddedRaggedPointwiseInputAccess::ScalarTensor;
                    continue;
                }

                const uint64_t key = paddedRaggedRepresentationKey(value_id, offsets_value_id);
                auto retained_it = padded_ragged_values.find(key);
                if (retained_it != padded_ragged_values.end()) {
                    const CompiledPaddedRaggedValueRepresentation& representation = retained_it->second.representation;
                    if (representation.offsets_value_id != offsets_value_id ||
                        representation.layout.values_dtype != stage.flat->input_dtypes[input_idx] ||
                        representation.layout.offset_dtype != anchor_layout.offset_dtype ||
                        representation.layout.batch_size != anchor_layout.batch_size ||
                        representation.layout.max_total_values != anchor_layout.max_total_values ||
                        representation.layout.max_values_per_row != anchor_layout.max_values_per_row ||
                        representation.layout.channels != anchor_layout.channels ||
                        representation.width_capacities != anchor_representation.width_capacities) {
                        padded_compatible = false;
                        break;
                    }
                    input_access[input_idx] = PaddedRaggedPointwiseInputAccess::PaddedValue;
                    padded_inputs[input_idx] = retained_it->second.value;
                    continue;
                }

                ensurePackedValue(value_id);
                auto value_it = values.find(value_id);
                // A strided span takes the ordinary fused path, which reads its strides in place.
                if (value_it == values.end() || !std::holds_alternative<Tensor>(value_it->second)) {
                    padded_compatible = false;
                    break;
                }
                Tensor tensor = std::get<Tensor>(value_it->second);
                if (tensor.getDataType() != stage.flat->input_dtypes[input_idx]) {
                    padded_compatible = false;
                    break;
                }
                const std::vector<uint64_t>& dims = tensor.getDimensions();
                if (dims == std::vector<uint64_t>({anchor_layout.max_total_values, anchor_layout.channels})) {
                    CompiledPaddedRaggedValueRepresentation representation = structuralInputRepresentation(tensor.getDataType());
                    requested_padded_inputs[input_idx] = std::move(representation);
                    input_access[input_idx] = PaddedRaggedPointwiseInputAccess::PaddedValue;
                } else if (dims == std::vector<uint64_t>({anchor_layout.channels}) ||
                           dims == std::vector<uint64_t>({1, anchor_layout.channels})) {
                    input_access[input_idx] = PaddedRaggedPointwiseInputAccess::ChannelBroadcast;
                    static_inputs[input_idx] = tensor;
                } else if (tensor.getTotalNumElements() == 1) {
                    input_access[input_idx] = PaddedRaggedPointwiseInputAccess::ScalarTensor;
                    static_inputs[input_idx] = tensor;
                } else {
                    padded_compatible = false;
                    break;
                }
            }

            bool has_padded_operand = false;
            for (size_t input_idx = 0; input_idx < padded_inputs.size(); ++input_idx) {
                if (padded_inputs[input_idx] || requested_padded_inputs[input_idx].has_value()) {
                    has_padded_operand = true;
                    break;
                }
            }
            if (!has_padded_operand) {
                // Backward compiler region discovery may conservatively reach a
                // bias/scalar producer. Without an actual full-shape ragged
                // operand there is no selected W to inherit, so keep that stage
                // on the ordinary packed/dense path.
                padded_compatible = false;
            }

            // An otherwise valuewise expression can contain a broadcast shape we
            // have not declared compatible yet (for example per-packed-row [M,1]).
            // In that case preserve correctness by taking the existing packed
            // boundary rather than guessing at padded semantics.
            if (padded_compatible) {
                std::vector<uint32_t> dependencies;
                std::vector<uint64_t> external_reads;
                for (size_t input_idx = 0; input_idx < stage.input_value_ids.size(); ++input_idx) {
                    const uint32_t value_id = stage.input_value_ids[input_idx];
                    if (requested_padded_inputs[input_idx].has_value()) {
                        RuntimePaddedRaggedValue& padded = ensurePaddedValue(
                            value_id, requested_padded_inputs[input_idx].value(), offsets_tensor);
                        padded_inputs[input_idx] = padded.value;
                    }
                    if (input_access[input_idx] == PaddedRaggedPointwiseInputAccess::PaddedValue) {
                        const uint64_t key = paddedRaggedRepresentationKey(value_id, offsets_value_id);
                        auto producer_it = padded_producer_stage_by_key.find(key);
                        if (producer_it == padded_producer_stage_by_key.end()) {
                            throw std::runtime_error("Retained padded input is missing its producer stage.");
                        }
                        if (std::find(dependencies.begin(), dependencies.end(), producer_it->second) == dependencies.end()) {
                            dependencies.push_back(producer_it->second);
                        }
                        continue;
                    }
                    auto producer_it = producer_stage_by_value_id.find(value_id);
                    if (producer_it != producer_stage_by_value_id.end()) {
                        if (std::find(dependencies.begin(), dependencies.end(), producer_it->second) == dependencies.end()) {
                            dependencies.push_back(producer_it->second);
                        }
                    } else if (std::holds_alternative<Tensor>(static_inputs[input_idx])) {
                        const uint64_t tensor_id = std::get<Tensor>(static_inputs[input_idx]).getTensorId();
                        if (aliased_preallocated_tensor_ids.contains(tensor_id)) {
                            appendUniqueTensorId(external_reads, tensor_id);
                        }
                    } else if (runtimeInputIsTensorScalarBinding(static_inputs[input_idx])) {
                        const uint64_t tensor_id = runtimeInputTensorScalarBinding(static_inputs[input_idx]).buffer.getTensorId();
                        if (aliased_preallocated_tensor_ids.contains(tensor_id)) {
                            appendUniqueTensorId(external_reads, tensor_id);
                        }
                    }
                }
                std::sort(dependencies.begin(), dependencies.end());

                std::shared_ptr<PaddedRaggedSequence> first_padded_input;
                for (const auto& input : padded_inputs) {
                    if (input) {
                        first_padded_input = input;
                        break;
                    }
                }
                if (!first_padded_input) {
                    throw std::runtime_error("Padded pointwise stage has no physical ragged operand after classification.");
                }

                std::vector<std::shared_ptr<PaddedRaggedSequence>> padded_outputs;
                padded_outputs.reserve(stage.outputs.size());
                for (const CompiledStageOutput& output : stage.outputs) {
                    auto representation_it = compiled_outputs->padded_ragged_values.find(
                        paddedRaggedRepresentationKey(output.value_id, offsets_value_id));
                    if (representation_it == compiled_outputs->padded_ragged_values.end()) {
                        throw std::runtime_error("Padded pointwise output is missing its retained representation.");
                    }
                    const CompiledPaddedRaggedValueRepresentation& representation = representation_it->second;
                    if (representation.layout.batch_size != anchor_layout.batch_size ||
                        representation.layout.max_total_values != anchor_layout.max_total_values ||
                        representation.layout.max_values_per_row != anchor_layout.max_values_per_row ||
                        representation.layout.channels != anchor_layout.channels ||
                        representation.width_capacities != anchor_representation.width_capacities) {
                        throw std::runtime_error("Padded pointwise outputs must preserve one padded row-partition layout.");
                    }
                    padded_outputs.push_back(makePaddedRaggedValue(
                        representation, offsets_tensor, first_padded_input->getPaddedValuesStorage().getPlacement()));
                }

                PhysicalExecutionStage physical_stage;
                physical_stage.kind = PhysicalExecutionStage::Kind::FusedKernel;
                physical_stage.expr = stage.expr;
                physical_stage.input_value_ids = stage.input_value_ids;
                physical_stage.outputs = stage.outputs;
                std::shared_ptr<CompiledEquation> padded_kernel = EquationCompiler::compilePaddedRaggedPointwiseStage(
                    physical_stage,
                    compiled_outputs->signature,
                    input_access,
                    anchor_layout.batch_size,
                    anchor_layout.channels);
                std::vector<std::string> input_names;
                input_names.reserve(stage.expr.inputs.size());
                for (const NamedInput& input : stage.expr.inputs) {
                    input_names.push_back(input.name);
                }

                std::vector<std::vector<uint64_t>> logical_input_dims;
                logical_input_dims.reserve(stage.input_value_ids.size());
                for (size_t input_idx = 0; input_idx < stage.input_value_ids.size(); ++input_idx) {
                    if (input_access[input_idx] == PaddedRaggedPointwiseInputAccess::PaddedValue) {
                        logical_input_dims.push_back({anchor_layout.max_total_values, anchor_layout.channels});
                    } else {
                        logical_input_dims.push_back(runtimeInputDims(static_inputs[input_idx]));
                    }
                }
                const uint64_t stage_flops = bestEffortComputeStageFlops(stage, logical_input_dims);
                const uint64_t logical_stage_flops = bestEffortComputeLogicalStageFlops(stage, logical_input_dims);
                std::unordered_set<uint32_t> padded_value_input_slots;
                for (uint32_t input_idx = 0; input_idx < input_access.size(); ++input_idx) {
                    if (input_access[input_idx] == PaddedRaggedPointwiseInputAccess::PaddedValue) {
                        padded_value_input_slots.insert(input_idx);
                    }
                }
                const std::optional<RaggedFusedStageFlopModelSpec> ragged_flop_model =
                    bestEffortComputeActiveExtentFusedStageFlopModel(stage.expr,
                                                                     logical_input_dims,
                                                                     stage.outputs,
                                                                     anchor_layout.max_total_values,
                                                                     padded_value_input_slots);
                const std::optional<RaggedFusedStageFlopModelSpec> logical_ragged_flop_model =
                    bestEffortComputeActiveExtentFusedStageFlopModel(stage.expr,
                                                                     logical_input_dims,
                                                                     stage.outputs,
                                                                     anchor_layout.max_total_values,
                                                                     padded_value_input_slots,
                                                                     stage.logical_node_multiplicities);
                const std::optional<RaggedFusedStageByteModelSpec> logical_ragged_byte_model =
                    bestEffortComputeActiveExtentFusedStageLogicalByteModel(stage.expr,
                                                                            logical_input_dims,
                                                                            stage.outputs,
                                                                            anchor_layout.max_total_values,
                                                                            padded_value_input_slots,
                                                                            stage.logical_node_multiplicities);
                std::optional<RuntimeRaggedFusedFlopAccounting> runtime_flop_accounting;
                if (ragged_flop_model.has_value()) {
                    runtime_flop_accounting = RuntimeRaggedFusedFlopAccounting{
                        .row_partition_offsets = offsets_tensor,
                        .batch_size = anchor_layout.batch_size,
                        .max_active_values = anchor_layout.max_total_values,
                        .flops_per_active_value = ragged_flop_model->flops_per_active_value,
                        .fixed_flops_when_nonempty = ragged_flop_model->fixed_flops_when_nonempty,
                    };
                }

                std::optional<RuntimeRaggedFusedFlopAccounting> logical_runtime_flop_accounting;
                if (logical_ragged_flop_model.has_value()) {
                    logical_runtime_flop_accounting = RuntimeRaggedFusedFlopAccounting{
                        .row_partition_offsets = offsets_tensor,
                        .batch_size = anchor_layout.batch_size,
                        .max_active_values = anchor_layout.max_total_values,
                        .flops_per_active_value = logical_ragged_flop_model->flops_per_active_value,
                        .fixed_flops_when_nonempty = logical_ragged_flop_model->fixed_flops_when_nonempty,
                    };
                }
                std::optional<RuntimeRaggedFusedByteAccounting> logical_runtime_byte_accounting;
                if (logical_ragged_byte_model.has_value()) {
                    logical_runtime_byte_accounting = RuntimeRaggedFusedByteAccounting{
                        .row_partition_offsets = offsets_tensor,
                        .batch_size = anchor_layout.batch_size,
                        .max_active_values = anchor_layout.max_total_values,
                        .bytes_per_active_value = logical_ragged_byte_model->bytes_per_active_value,
                        .fixed_bytes_when_nonempty = logical_ragged_byte_model->fixed_bytes_when_nonempty,
                    };
                }

                const uint32_t pointwise_stage_idx = static_cast<uint32_t>(stampedStages.size());
                std::shared_ptr<StampedPaddedRaggedPointwise> stamped_pointwise =
                    std::make_shared<StampedPaddedRaggedPointwise>(padded_kernel,
                                                                  std::move(input_names),
                                                                  input_access,
                                                                  static_inputs,
                                                                  padded_inputs,
                                                                  padded_outputs,
                                                                  anchor_representation.width_capacities,
                                                                  stream);
                stampedStages.emplace_back(stamped_pointwise,
                                             std::move(dependencies),
                                             stage_flops,
                                             std::move(runtime_flop_accounting),
                                             logical_stage_flops,
                                             std::move(logical_runtime_flop_accounting),
                                             std::move(logical_runtime_byte_accounting));
#ifdef THOR_DEBUG
                stampedStages.back().execution_provenance = stage.execution_provenance;
#endif

                for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
                    const CompiledStageOutput& output = stage.outputs[output_idx];
                    const auto representation_it = compiled_outputs->padded_ragged_values.find(
                        paddedRaggedRepresentationKey(output.value_id, offsets_value_id));
                    const uint64_t output_key = paddedRaggedRepresentationKey(output.value_id, offsets_value_id);
                    if (padded_ragged_values.contains(output_key) ||
                        authoritative_padded_key_by_value_id.contains(output.value_id)) {
                        throw std::runtime_error("Padded pointwise output was produced more than once.");
                    }
                    padded_ragged_values.emplace(
                        output_key,
                        RuntimePaddedRaggedValue{padded_outputs[output_idx], representation_it->second});
                    padded_producer_stage_by_key[output_key] = pointwise_stage_idx;
                    authoritative_padded_key_by_value_id[output.value_id] = output_key;
                    values.erase(output.value_id);
                    producer_stage_by_value_id.erase(output.value_id);
                }

                if (!aliased_preallocated_tensor_ids.empty()) {
                    while (external_read_tensor_ids_by_stage.size() < stampedStages.size()) {
                        external_read_tensor_ids_by_stage.emplace_back();
                        preallocated_write_tensor_ids_by_stage.emplace_back();
                    }
                    for (uint64_t tensor_id : external_reads) {
                        appendUniqueTensorId(external_read_tensor_ids_by_stage[pointwise_stage_idx], tensor_id);
                    }
                }
                applyAvailableValueAliases(compiled_outputs->value_aliases, values, &producer_stage_by_value_id);
                continue;
            }
        }

        const uint32_t stamped_stage_begin = static_cast<uint32_t>(stampedStages.size());
        const auto is_retained_ragged_input = [&](size_t input_idx) {
            if (stage.kind == CompiledExecutionStage::Kind::RaggedConv1dCausal) return input_idx == 0;
            if (stage.kind == CompiledExecutionStage::Kind::RaggedConv1dCausalBackwardData) return input_idx == 1;
            if (stage.kind == CompiledExecutionStage::Kind::RaggedConv1dCausalBackwardFilter) return input_idx == 0 || input_idx == 1;
            return false;
        };
        const bool is_logical_reduction_consumer =
            stage.kind == CompiledExecutionStage::Kind::Reduction ||
            stage.kind == CompiledExecutionStage::Kind::ArgMinMax ||
            stage.kind == CompiledExecutionStage::Kind::SegmentedReduction ||
            stage.kind == CompiledExecutionStage::Kind::ReduceMinMaxBackward;

        std::vector<RuntimeInputValue> stageInputs;
        stageInputs.reserve(stage.input_value_ids.size());

        std::vector<uint32_t> dependency_stage_indices;
        dependency_stage_indices.reserve(stage.input_value_ids.size());

        for (size_t input_idx = 0; input_idx < stage.input_value_ids.size(); ++input_idx) {
            const uint32_t value_id = stage.input_value_ids[input_idx];
            if (is_retained_ragged_input(input_idx)) {
                // The logical values input may be authoritative only in padded
                // form. Keep a placeholder in stageInputs; the ragged stage
                // handles its physical input explicitly below.
                stageInputs.emplace_back(0.0f);
                continue;
            }

            // Consumer-responsibility contract: reductions are logical-value
            // consumers, never padded-storage consumers. If an active-local producer
            // exists only in retained [B,C,1,W] form, materialize its packed logical
            // view here before the reduction sees it. ensurePackedValue() inserts the
            // unpack without invalidating the authoritative padded sibling, so a dX
            // branch may continue through retained backward stages while a parameter-
            // gradient fanout exits through this reduction boundary.
            //
            // Generic non-retained consumers use the same packed materialization path;
            // spelling the reduction case out here makes it an enforced ownership
            // boundary rather than relying on undefined padded tails being benign.
            ensurePackedValue(value_id);
            if (is_logical_reduction_consumer && authoritative_padded_key_by_value_id.contains(value_id) &&
                !values.contains(value_id)) {
                throw std::runtime_error(
                    "Logical reduction consumer failed to materialize its retained ragged input as packed values.");
            }
            auto it = values.find(value_id);
            if (it == values.end()) {
                throw std::runtime_error("Missing input value for staged execution plan.");
            }

            std::optional<uint32_t> dep_stage_idx;
            const StridedSpan* span_value = std::get_if<StridedSpan>(&it->second);
            if (span_value != nullptr && !stageInputTakesStridedSpan(stage, input_idx, *span_value)) {
                // A consumer of dense storage reads the span's dense copy (or its source, when that is the same
                // layout) and depends on the copy.
                DenseValue dense = denseTensorForValue(value_id);
                stageInputs.push_back(dense.tensor);
                dep_stage_idx = dense.stage_index;
            } else {
                stageInputs.push_back(it->second);
                auto producer_it = producer_stage_by_value_id.find(value_id);
                if (producer_it != producer_stage_by_value_id.end()) {
                    dep_stage_idx = producer_it->second;
                }
            }
            if (dep_stage_idx.has_value() &&
                std::find(dependency_stage_indices.begin(), dependency_stage_indices.end(), dep_stage_idx.value()) ==
                    dependency_stage_indices.end()) {
                dependency_stage_indices.push_back(dep_stage_idx.value());
            }
        }

        std::vector<std::vector<uint64_t>> stage_input_dims;
        stage_input_dims.reserve(stageInputs.size());
        std::vector<std::optional<DataType>> stage_input_dtypes;
        stage_input_dtypes.reserve(stageInputs.size());
        for (const RuntimeInputValue& input : stageInputs) {
            stage_input_dims.push_back(runtimeInputDims(input));
            if (runtimeInputIsTensor(input)) {
                stage_input_dtypes.push_back(runtimeInputDType(input));
            } else if (runtimeInputIsTensorScalarBinding(input)) {
                stage_input_dtypes.push_back(runtimeInputTensorScalarBinding(input).sourceDType);
            } else {
                stage_input_dtypes.push_back(std::nullopt);
            }
        }
        if (stage.kind == CompiledExecutionStage::Kind::RaggedConv1dCausal) {
            if (!stage.ragged_conv1d_causal || stage_input_dims.size() != 3) {
                throw std::runtime_error("Ragged Conv1D stage is missing its logical physical-representation metadata.");
            }
            stage_input_dims[0] = {stage.ragged_conv1d_causal->max_active_values,
                                   stage.ragged_conv1d_causal->input_channels};
        } else if (stage.kind == CompiledExecutionStage::Kind::RaggedConv1dCausalBackwardData) {
            if (!stage.ragged_conv1d_causal_backward_data || stage_input_dims.size() != 3) {
                throw std::runtime_error(
                    "Ragged Conv1D backward-data stage is missing its logical physical-representation metadata.");
            }
            stage_input_dims[1] = {stage.ragged_conv1d_causal_backward_data->max_active_values,
                                   stage.ragged_conv1d_causal_backward_data->output_channels};
        } else if (stage.kind == CompiledExecutionStage::Kind::RaggedConv1dCausalBackwardFilter) {
            if (!stage.ragged_conv1d_causal_backward_filter || stage_input_dims.size() != 3) {
                throw std::runtime_error(
                    "Ragged Conv1D backward-filter stage is missing its logical physical-representation metadata.");
            }
            stage_input_dims[0] = {stage.ragged_conv1d_causal_backward_filter->max_active_values,
                                   stage.ragged_conv1d_causal_backward_filter->input_channels};
            stage_input_dims[1] = {stage.ragged_conv1d_causal_backward_filter->max_active_values,
                                   stage.ragged_conv1d_causal_backward_filter->output_channels};
        }

        std::sort(dependency_stage_indices.begin(), dependency_stage_indices.end());

        std::vector<uint64_t> external_read_tensor_ids;
        for (size_t input_idx = 0; input_idx < stage.input_value_ids.size(); ++input_idx) {
            const uint32_t value_id = stage.input_value_ids[input_idx];
            if (producer_stage_by_value_id.contains(value_id)) {
                continue;
            }
            std::optional<uint64_t> tensor_id = runtimeInputTensorId(stageInputs[input_idx]);
            if (tensor_id.has_value() && aliased_preallocated_tensor_ids.contains(tensor_id.value())) {
                appendUniqueTensorId(external_read_tensor_ids, tensor_id.value());
            }
        }

        const uint64_t stage_flops = bestEffortComputeStageFlops(stage, stage_input_dims);
        const uint64_t logical_stage_flops = bestEffortComputeLogicalStageFlops(stage, stage_input_dims);
        const uint64_t logical_stage_bytes = bestEffortComputeLogicalStageBytes(stage, stage_input_dims, stage_input_dtypes);
        std::optional<RaggedFusedStageFlopModelSpec> ragged_fused_flop_model;
        std::optional<RaggedFusedStageFlopModelSpec> logical_ragged_fused_flop_model;
        std::optional<RaggedFusedStageByteModelSpec> logical_ragged_fused_byte_model;
        if (stage.kind == CompiledExecutionStage::Kind::FusedKernel) {
            ragged_fused_flop_model = bestEffortComputeRaggedFusedStageFlopModel(stage.expr, stage_input_dims, stage.outputs);
            logical_ragged_fused_flop_model = bestEffortComputeRaggedFusedStageFlopModel(
                stage.expr, stage_input_dims, stage.outputs, stage.logical_node_multiplicities);
            logical_ragged_fused_byte_model = bestEffortComputeRaggedFusedStageLogicalByteModel(
                stage.expr, stage_input_dims, stage.outputs, stage.logical_node_multiplicities);
        }

        switch (stage.kind) {
            case CompiledExecutionStage::Kind::FusedKernel: {
                if (stage.outputs.empty()) {
                    throw std::runtime_error("Fused stage requires at least one output.");
                }
                // A stage that only copies its input in logical order is Thor's dense copy instead
                // (denseCopySourceForFusedStage). The output is the same tensor the fused kernel would write.
                if (const std::optional<StridedSpan> copy_source = denseCopySourceForFusedStage(stage, stageInputs);
                    copy_source.has_value() && !ragged_fused_flop_model.has_value() &&
                    !logical_ragged_fused_flop_model.has_value() && !logical_ragged_fused_byte_model.has_value()) {
                    const CompiledStageOutput& stageOutput = stage.outputs[0];
                    std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
                    auto requested_it = effectiveRequestedOutputShapes.find(stageOutput.name);
                    if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
                        verifyRequestedOutputLayout(requested_it->second, output_dims);
                        output_dims = requested_it->second;
                    }
                    uint64_t output_elements = 1;
                    for (uint64_t dim : output_dims) {
                        output_elements *= dim;
                    }
                    const DataType output_dtype = stage.outputDType(0);
                    const TensorPlacement outputPlacement = pickStageOutputPlacement(stageInputs, values);
                    const std::optional<Tensor> preallocated = preallocatedForStageOutput(stageOutput, output_dims);
                    // A caller's output that the copy cannot write (another layout, or the source itself) goes to
                    // the fused path, which checks it as before.
                    const bool copies = !output_dims.empty() && output_elements == copy_source->getTotalNumElements() &&
                                        outputPlacement == copy_source->getPlacement() &&
                                        (!preallocated.has_value() ||
                                         (preallocated->isInitialized() && preallocated->isDenseContiguous() &&
                                          preallocated->getDataType() == output_dtype &&
                                          preallocated->getDimensions() == output_dims &&
                                          preallocated->getPlacement() == outputPlacement &&
                                          preallocated->getTensorId() != copy_source->getSourceTensor().getTensorId()));
                    if (copies) {
                        std::optional<Tensor> temporary =
                            preallocated.has_value()
                                ? std::nullopt
                                : planTemporaryForStageOutput(stageOutput, output_dtype, output_dims, outputPlacement);
                        const Tensor outputTensor =
                            preallocated.has_value()  ? preallocated.value()
                            : temporary.has_value() ? temporary.value()
                                                    : Tensor(outputPlacement, TensorDescriptor(output_dtype, output_dims));
                        Tensor destination = outputTensor;
                        destination.reshape(copy_source->getDimensions());
                        values[stageOutput.value_id] = outputTensor;
                        producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
                        stampedStages.emplace_back(std::make_shared<StampedDenseCopy>(*copy_source, destination, stream),
                                                   std::move(dependency_stage_indices),
                                                   stage_flops,
                                                   logical_stage_flops,
                                                   logical_stage_bytes);
                        break;
                    }
                }
                std::vector<std::vector<uint64_t>> expected_output_dims(stage.outputs.size());
                std::shared_ptr<CompiledEquation> compiledEq;

                std::vector<uint64_t> resolved_output_dims;
                const bool requires_broadcast = fusedStageRequiresBroadcastLaunch(
                    stage, stageInputs, effectiveRequestedOutputShapes, backward_config.has_value(), resolved_output_dims);

                if (!requires_broadcast) {
                    for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
                        std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, output_idx, stageInputs);
                        auto requested_it = effectiveRequestedOutputShapes.find(stage.outputs[output_idx].name);
                        if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
                            if (!(stageInputs.empty() && output_dims.empty())) {
                                verifyRequestedOutputLayout(requested_it->second, output_dims);
                            }
                            output_dims = requested_it->second;
                        }
                        expected_output_dims[output_idx] = std::move(output_dims);
                    }
                    compiledEq = selectFlatCompiledEquation(stage, compiled_outputs->signature, maxNumel(expected_output_dims));
                } else {
                    std::vector<ResolvedBroadcastGroup> groups = buildResolvedBroadcastGroups(stage, stageInputs);
                    if (groups.empty()) {
                        throw std::runtime_error("Fused stage expected at least one broadcast group.");
                    }

                    std::vector<SpecializedBroadcastGroup> specialized_groups;
                    specialized_groups.reserve(groups.size());
                    for (const ResolvedBroadcastGroup& group : groups) {
                        specialized_groups.push_back(group.specialized);
                        for (uint32_t output_idx : group.specialized.output_indices) {
                            if (output_idx >= expected_output_dims.size()) {
                                throw std::runtime_error("Broadcast group output index out of range.");
                            }
                            std::vector<uint64_t> output_dims =
                                stage.outputs[output_idx].materialized_layout == MaterializedTensorLayout::Transposed
                                    ? resolveOutputDimsForStageOutput(stage, output_idx, stageInputs)
                                    : group.specialized.output_dims;
                            auto requested_it = effectiveRequestedOutputShapes.find(stage.outputs[output_idx].name);
                            if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
                                if (!(stageInputs.empty() && output_dims.empty())) {
                                    verifyRequestedOutputLayout(requested_it->second, output_dims);
                                }
                                output_dims = requested_it->second;
                            }
                            expected_output_dims[output_idx] = std::move(output_dims);
                        }
                    }

                    compiledEq = EquationCompiler::compileSpecializedBroadcastStage(stage, compiled_outputs->signature, specialized_groups);
                }

                std::vector<Tensor> stageOutputs;
                stageOutputs.reserve(stage.outputs.size());
                const TensorPlacement outputPlacement = pickStageOutputPlacement(stageInputs, values);
                for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
                    const CompiledStageOutput& stageOutput = stage.outputs[output_idx];
                    // Stage-local names are an implementation detail and need not match the
                    // public output name. Route a unique caller-preallocated final value by
                    // logical value id as well, otherwise an active-aware ragged fused stage
                    // can write a temporary and the final full-capacity materialization copy
                    // defeats bucketed execution by touching the entire allocation.
                    std::optional<Tensor> preallocated =
                        preallocatedForStageOutput(stageOutput, expected_output_dims[output_idx]);
                    if (preallocated.has_value()) {
                        const Tensor& outputTensor = preallocated.value();

                        if (!outputTensor.isInitialized()) {
                            throw std::runtime_error("Preallocated fused-stage output tensor is not initialized.");
                        }
                        if (outputTensor.getPlacement() != outputPlacement) {
                            throw std::runtime_error(
                                "Preallocated fused-stage output tensor placement does not match the expected output placement.");
                        }
                        if (outputTensor.getDescriptor().getDataType() != compiledEq->output_dtypes.at(output_idx)) {
                            throw std::runtime_error(
                                "Preallocated fused-stage output tensor dtype does not match the compiled output dtype for output '" +
                                stageOutput.name + "': preallocated=" +
                                TensorDescriptor::getElementTypeName(outputTensor.getDescriptor().getDataType()) +
                                ", compiled=" + TensorDescriptor::getElementTypeName(compiledEq->output_dtypes.at(output_idx)) + ".");
                        }
                        if (outputTensor.getDimensions() != expected_output_dims[output_idx]) {
                            throw std::runtime_error(
                                "Preallocated fused-stage output tensor dimensions are incompatible with the staged output shape.");
                        }

                        stageOutputs.push_back(outputTensor);
                        values[stageOutput.value_id] = outputTensor;
                    } else {
                        // A ragged stage may leave rows unwritten, so only a dense one writes a plan temporary.
                        const bool dense_stage = !ragged_fused_flop_model.has_value() &&
                                                 !logical_ragged_fused_flop_model.has_value() &&
                                                 !logical_ragged_fused_byte_model.has_value();
                        std::optional<Tensor> temporary =
                            dense_stage ? planTemporaryForStageOutput(stageOutput,
                                                                      compiledEq->output_dtypes.at(output_idx),
                                                                      expected_output_dims[output_idx],
                                                                      outputPlacement)
                                        : std::nullopt;
                        Tensor outputTensor =
                            temporary.has_value()
                                ? temporary.value()
                                : Tensor(outputPlacement,
                                         TensorDescriptor(compiledEq->output_dtypes.at(output_idx),
                                                          expected_output_dims[output_idx]));
                        stageOutputs.push_back(outputTensor);
                        values[stageOutput.value_id] = outputTensor;
                    }
                    producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
                }

                std::vector<std::string> stageInputNames;
                stageInputNames.reserve(stage.expr.inputs.size());
                for (const NamedInput& input : stage.expr.inputs) {
                    stageInputNames.push_back(input.name);
                }
                std::shared_ptr<StampedEquation> stampedKernel =
                    stampEquation(compiledEq, stageInputNames, stageInputs, stageOutputs, stream);
                std::optional<RuntimeRaggedFusedFlopAccounting> runtime_flop_accounting;
                if (ragged_fused_flop_model.has_value()) {
                    const uint32_t offsets_slot = ragged_fused_flop_model->offsets_input_slot;
                    if (offsets_slot >= stageInputs.size() || !runtimeInputIsTensor(stageInputs[offsets_slot])) {
                        throw std::runtime_error("Ragged fused FLOP accounting could not bind the runtime offsets tensor.");
                    }
                    runtime_flop_accounting = RuntimeRaggedFusedFlopAccounting{
                        .row_partition_offsets = runtimeInputTensor(stageInputs[offsets_slot]),
                        .batch_size = ragged_fused_flop_model->batch_size,
                        .max_active_values = ragged_fused_flop_model->max_active_values,
                        .flops_per_active_value = ragged_fused_flop_model->flops_per_active_value,
                        .fixed_flops_when_nonempty = ragged_fused_flop_model->fixed_flops_when_nonempty,
                    };
                }
                std::optional<RuntimeRaggedFusedFlopAccounting> logical_runtime_flop_accounting;
                if (logical_ragged_fused_flop_model.has_value()) {
                    const uint32_t offsets_slot = logical_ragged_fused_flop_model->offsets_input_slot;
                    if (offsets_slot >= stageInputs.size() || !runtimeInputIsTensor(stageInputs[offsets_slot])) {
                        throw std::runtime_error("Logical ragged fused FLOP accounting could not bind the runtime offsets tensor.");
                    }
                    logical_runtime_flop_accounting = RuntimeRaggedFusedFlopAccounting{
                        .row_partition_offsets = runtimeInputTensor(stageInputs[offsets_slot]),
                        .batch_size = logical_ragged_fused_flop_model->batch_size,
                        .max_active_values = logical_ragged_fused_flop_model->max_active_values,
                        .flops_per_active_value = logical_ragged_fused_flop_model->flops_per_active_value,
                        .fixed_flops_when_nonempty = logical_ragged_fused_flop_model->fixed_flops_when_nonempty,
                    };
                }
                std::optional<RuntimeRaggedFusedByteAccounting> logical_runtime_byte_accounting;
                if (logical_ragged_fused_byte_model.has_value()) {
                    const uint32_t offsets_slot = logical_ragged_fused_byte_model->offsets_input_slot;
                    if (offsets_slot >= stageInputs.size() || !runtimeInputIsTensor(stageInputs[offsets_slot])) {
                        throw std::runtime_error("Logical ragged fused byte accounting could not bind the runtime partition carrier.");
                    }
                    logical_runtime_byte_accounting = RuntimeRaggedFusedByteAccounting{
                        .row_partition_offsets = runtimeInputTensor(stageInputs[offsets_slot]),
                        .batch_size = logical_ragged_fused_byte_model->batch_size,
                        .max_active_values = logical_ragged_fused_byte_model->max_active_values,
                        .bytes_per_active_value = logical_ragged_fused_byte_model->bytes_per_active_value,
                        .fixed_bytes_when_nonempty = logical_ragged_fused_byte_model->fixed_bytes_when_nonempty,
                    };
                }
                stampedStages.emplace_back(stampedKernel,
                                           std::move(dependency_stage_indices),
                                           stage_flops,
                                           std::move(runtime_flop_accounting),
                                           logical_stage_flops,
                                           std::move(logical_runtime_flop_accounting),
                                           logical_stage_bytes,
                                           std::move(logical_runtime_byte_accounting));
                break;
            }
            case CompiledExecutionStage::Kind::CudaKernel: {
                if (!stage.cuda_kernel_expression || !stage.cuda_kernel) {
                    throw std::runtime_error("CudaKernel compiled stage missing expression or compiled kernel.");
                }
                const auto& input_specs = stage.cuda_kernel_expression->inputs();
                if (input_specs.size() != stageInputs.size()) {
                    throw std::runtime_error("CudaKernel stage input count mismatch while stamping.");
                }

                std::unordered_map<std::string, Tensor> bound_inputs;
                std::unordered_map<std::string, TensorScalarBinding> bound_tensor_scalar_inputs;
                bound_inputs.reserve(input_specs.size());
                bound_tensor_scalar_inputs.reserve(input_specs.size());
                for (size_t i = 0; i < input_specs.size(); ++i) {
                    if (input_specs[i].kind == CudaKernelExpression::TensorParamSpec::Kind::TensorRuntimeScalar) {
                        if (!runtimeInputIsTensorScalarBinding(stageInputs[i])) {
                            throw std::runtime_error("CudaKernel stage expected tensor runtime scalar input: " + input_specs[i].name);
                        }
                        bound_tensor_scalar_inputs.emplace(input_specs[i].name, runtimeInputTensorScalarBinding(stageInputs[i]));
                    } else if (input_specs[i].kind == CudaKernelExpression::TensorParamSpec::Kind::HostRuntimeScalar) {
                        if (!runtimeInputIsRuntimeScalar(stageInputs[i])) {
                            throw std::runtime_error("CudaKernel stage expected host runtime scalar input: " + input_specs[i].name);
                        }
                    } else {
                        if (!runtimeInputIsTensor(stageInputs[i])) {
                            throw std::runtime_error("CudaKernel stage expected tensor input: " + input_specs[i].name);
                        }
                        bound_inputs.emplace(input_specs[i].name, runtimeInputTensor(stageInputs[i]));
                    }
                }

                std::unordered_map<std::string, Tensor> preallocated_outputs;
                std::unordered_map<std::string, std::vector<uint64_t>> requested_output_shapes;
                for (const CompiledStageOutput& stage_output : stage.outputs) {
                    if (stage_output.local_node_idx >= stage.expr.nodes.size()) {
                        throw std::runtime_error("CudaKernel stage output local node index out of range.");
                    }
                    const ExprNode& output_node = stage.expr.nodes[stage_output.local_node_idx];
                    if (output_node.cuda_kernel_output_index >= stage.cuda_kernel_expression->outputs().size()) {
                        throw std::runtime_error("CudaKernel stage output spec index out of range.");
                    }
                    const std::string& output_name = stage.cuda_kernel_expression->outputs()[output_node.cuda_kernel_output_index].name;
                    if (!stage_output.name.empty()) {
                        auto preallocated_it = preallocated_final_outputs_by_name.find(stage_output.name);
                        if (preallocated_it != preallocated_final_outputs_by_name.end()) {
                            preallocated_outputs.emplace(output_name, preallocated_it->second);
                        }
                        auto requested_it = effectiveRequestedOutputShapes.find(stage_output.name);
                        if (requested_it != effectiveRequestedOutputShapes.end()) {
                            requested_output_shapes.emplace(output_name, requested_it->second);
                        }
                    }
                }

                std::unordered_map<std::string, Tensor> resolved_outputs;
                std::shared_ptr<StampedCudaKernel> stampedCudaKernel = stage.cuda_kernel_expression->stampCompiled(
                    stage.cuda_kernel,
                    bound_inputs,
                    preallocated_outputs,
                    requested_output_shapes,
                    stream,
                    resolved_outputs,
                    bound_tensor_scalar_inputs);

                const uint32_t cuda_kernel_stage_idx = static_cast<uint32_t>(stampedStages.size());
                for (const CompiledStageOutput& stage_output : stage.outputs) {
                    const ExprNode& output_node = stage.expr.nodes.at(stage_output.local_node_idx);
                    const std::string& output_name = stage.cuda_kernel_expression->outputs()[output_node.cuda_kernel_output_index].name;
                    auto output_it = resolved_outputs.find(output_name);
                    if (output_it == resolved_outputs.end()) {
                        throw std::runtime_error("CudaKernel stage did not resolve requested output '" + output_name + "'.");
                    }
                    values[stage_output.value_id] = output_it->second;
                    producer_stage_by_value_id[stage_output.value_id] = cuda_kernel_stage_idx;
                }

                stampedStages.emplace_back(stampedCudaKernel, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
                break;
            }

            case CompiledExecutionStage::Kind::Reduction: {
                if (!stage.reduction) {
                    throw std::runtime_error("Reduction stage missing compiled reduction payload.");
                }
                if (stageInputs.size() != 1) {
                    throw std::runtime_error("Reduction stage expects exactly one input.");
                }
                const StridedSpan inputSpan = runtimeInputStridedSpan(stageInputs[0]);
                if (stage.outputs.size() != 1) {
                    throw std::runtime_error("Reduction stage expects exactly one output.");
                }
                const CompiledStageOutput& stageOutput = stage.outputs[0];

                std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
                auto requested_it = effectiveRequestedOutputShapes.find(stageOutput.name);
                if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
                    verifyRequestedOutputLayout(requested_it->second, output_dims);
                    output_dims = requested_it->second;
                }

                auto preallocated_it = preallocated_final_outputs_by_name.find(stageOutput.name);
                Tensor outputTensor;
                if (preallocated_it != preallocated_final_outputs_by_name.end()) {
                    outputTensor = preallocated_it->second;
                } else {
                    TensorDescriptor outputDescriptor(stage.reduction->output_dtype, output_dims);
                    outputTensor = Tensor(inputSpan.getPlacement(), outputDescriptor);
                }

                // 1390: a rotated view (F / G) in two parts: the reduction of its bytes in physical order into a
                // dense [a, b x p], then the dense copy of that read as the output's [b, a, p]. 1391: a sliced
                // pitched view (H) the same way: [O, R, Sr] into [O, Sr], then the copy of its [O, I] columns.
                if (const std::optional<ViewSplit> split =
                        outputCopyReductionSplit(*stage.reduction, inputSpan);
                    split.has_value()) {
                    std::vector<uint64_t> physical_axes(split->dense_axes.begin(), split->dense_axes.end());
                    auto physical = std::make_shared<CompiledReduction>(stage.reduction->op,
                                                                        physical_axes,
                                                                        physical_axes,
                                                                        stage.reduction->input_dtype,
                                                                        stage.reduction->output_dtype,
                                                                        stage.reduction->compute_dtype);
                    const std::vector<uint64_t>& physical_output_dims = split->buffer_dimensions;
                    Tensor physical_output(inputSpan.getPlacement(),
                                           TensorDescriptor(stage.reduction->output_dtype, physical_output_dims));
                    std::shared_ptr<StampedReduction> stampedReduction = stampReduction(
                        physical, split->reducedInput(inputSpan), physical_output, stream, physical_output_dims);
                    const uint32_t reduction_stage_idx = static_cast<uint32_t>(stampedStages.size());
                    stampedStages.emplace_back(
                        stampedReduction, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);

                    Tensor copied_output = outputTensor;
                    copied_output.reshape(split->copy_dimensions);
                    values[stageOutput.value_id] = outputTensor;
                    producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
                    stampedStages.emplace_back(
                        std::make_shared<StampedDenseCopy>(split->copySource(physical_output), copied_output, stream),
                        std::vector<uint32_t>{reduction_stage_idx});
                    break;
                }

                std::shared_ptr<StampedReduction> stampedReduction =
                    stampReduction(stage.reduction, inputSpan, outputTensor, stream, output_dims);

                values[stageOutput.value_id] = outputTensor;
                producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
                stampedStages.emplace_back(stampedReduction, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
                break;
            }
            case CompiledExecutionStage::Kind::ArgMinMax: {
                if (!stage.arg_minmax) {
                    throw std::runtime_error("Argmin/argmax stage missing compiled payload.");
                }
                if (stageInputs.size() != 1) {
                    throw std::runtime_error("Argmin/argmax stage expects exactly one input.");
                }
                const StridedSpan inputSpan = runtimeInputStridedSpan(stageInputs[0]);
                if (stage.outputs.size() != 1) {
                    throw std::runtime_error("Argmin/argmax stage expects exactly one output.");
                }
                const CompiledStageOutput& stageOutput = stage.outputs[0];

                std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
                auto requested_it = effectiveRequestedOutputShapes.find(stageOutput.name);
                if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
                    verifyRequestedOutputLayout(requested_it->second, output_dims);
                    output_dims = requested_it->second;
                }

                auto preallocated_it = preallocated_final_outputs_by_name.find(stageOutput.name);
                Tensor outputTensor;
                if (preallocated_it != preallocated_final_outputs_by_name.end()) {
                    outputTensor = preallocated_it->second;
                } else {
                    TensorDescriptor outputDescriptor(stage.arg_minmax->output_dtype, output_dims);
                    outputTensor = Tensor(inputSpan.getPlacement(), outputDescriptor);
                }

                std::shared_ptr<StampedArgMinMax> stampedArgMinMax =
                    stampArgMinMax(stage.arg_minmax, inputSpan, outputTensor, stream, output_dims);

                values[stageOutput.value_id] = outputTensor;
                producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
                stampedStages.emplace_back(stampedArgMinMax, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
                break;
            }
            case CompiledExecutionStage::Kind::SegmentedReduction: {
                if (!stage.segmented_reduction) {
                    throw std::runtime_error("Segmented-reduction stage missing compiled payload.");
                }
                if (stageInputs.size() != 2) {
                    throw std::runtime_error("Segmented-reduction stage expects values and offsets inputs.");
                }
                if (stage.outputs.size() != 1) {
                    throw std::runtime_error("Segmented-reduction stage expects exactly one output.");
                }

                Tensor inputTensor = runtimeInputTensor(stageInputs[0]);
                Tensor offsetsTensor = runtimeInputTensor(stageInputs[1]);
                const CompiledStageOutput& stageOutput = stage.outputs[0];

                std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
                auto requested_it = effectiveRequestedOutputShapes.find(stageOutput.name);
                if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
                    verifyRequestedOutputLayout(requested_it->second, output_dims);
                    output_dims = requested_it->second;
                }

                auto preallocated_it = preallocated_final_outputs_by_name.find(stageOutput.name);
                Tensor outputTensor;
                if (preallocated_it != preallocated_final_outputs_by_name.end()) {
                    outputTensor = preallocated_it->second;
                } else {
                    TensorDescriptor outputDescriptor(stage.segmented_reduction->output_dtype, output_dims);
                    outputTensor = Tensor(inputTensor.getPlacement(), outputDescriptor);
                }

                std::shared_ptr<StampedSegmentedReduction> stampedSegmentedReduction =
                    std::make_shared<StampedSegmentedReduction>(stage.segmented_reduction, inputTensor, outputTensor, offsetsTensor, stream);

                values[stageOutput.value_id] = outputTensor;
                producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
                stampedStages.emplace_back(stampedSegmentedReduction, std::move(dependency_stage_indices), stage_flops);
                break;
            }
            case CompiledExecutionStage::Kind::SegmentedBroadcast: {
                if (!stage.segmented_broadcast) {
                    throw std::runtime_error("Segmented-broadcast stage missing compiled payload.");
                }
                if (stageInputs.size() != 2 || stage.outputs.size() != 1) {
                    throw std::runtime_error("Segmented-broadcast stage expects per-segment values, offsets, and one output.");
                }

                Tensor perSegmentValues = runtimeInputTensor(stageInputs[0]);
                Tensor offsetsTensor = runtimeInputTensor(stageInputs[1]);
                const CompiledStageOutput& stageOutput = stage.outputs[0];

                std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
                auto requested_it = effectiveRequestedOutputShapes.find(stageOutput.name);
                if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
                    verifyRequestedOutputLayout(requested_it->second, output_dims);
                    output_dims = requested_it->second;
                }

                auto preallocated_it = preallocated_final_outputs_by_name.find(stageOutput.name);
                Tensor outputTensor;
                if (preallocated_it != preallocated_final_outputs_by_name.end()) {
                    outputTensor = preallocated_it->second;
                } else {
                    TensorDescriptor outputDescriptor(stage.segmented_broadcast->output_dtype, output_dims);
                    outputTensor = Tensor(perSegmentValues.getPlacement(), outputDescriptor);
                }

                std::shared_ptr<StampedSegmentedBroadcast> stampedSegmentedBroadcast =
                    std::make_shared<StampedSegmentedBroadcast>(stage.segmented_broadcast,
                                                               perSegmentValues,
                                                               offsetsTensor,
                                                               outputTensor,
                                                               stream);

                values[stageOutput.value_id] = outputTensor;
                producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
                stampedStages.emplace_back(stampedSegmentedBroadcast, std::move(dependency_stage_indices), stage_flops);
                break;
            }
            case CompiledExecutionStage::Kind::RaggedConv1dCausal: {
                if (!stage.ragged_conv1d_causal) {
                    throw std::runtime_error("Ragged Conv1D stage missing compiled payload.");
                }
                if (stageInputs.size() != 3 || stage.input_value_ids.size() != 3 || stage.outputs.size() != 1) {
                    throw std::runtime_error("Ragged Conv1D stage expects values, filter, offsets, and one output.");
                }

                const uint32_t input_value_id = stage.input_value_ids[0];
                const uint32_t offsets_value_id = stage.input_value_ids[2];
                Tensor filterTensor = runtimeInputTensor(stageInputs[1]);
                Tensor offsetsTensor = runtimeInputTensor(stageInputs[2]);
                const CompiledStageOutput& stageOutput = stage.outputs[0];

                const std::vector<uint64_t> output_dims{stage.ragged_conv1d_causal->max_active_values,
                                                        stage.ragged_conv1d_causal->output_channels};
                auto requested_it = effectiveRequestedOutputShapes.find(stageOutput.name);
                if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
                    verifyRequestedOutputLayout(requested_it->second, output_dims);
                }
                auto preallocated_it = preallocated_final_outputs_by_name.find(stageOutput.name);
                if (preallocated_it != preallocated_final_outputs_by_name.end()) {
                    if (preallocated_it->second.getDataType() != stage.ragged_conv1d_causal->output_dtype ||
                        preallocated_it->second.getDimensions() != output_dims) {
                        throw std::runtime_error("Preallocated ragged Conv1D output does not match its logical packed layout.");
                    }
                }

                auto input_representation_it = compiled_outputs->padded_ragged_values.find(
                    paddedRaggedRepresentationKey(input_value_id, offsets_value_id));
                if (input_representation_it == compiled_outputs->padded_ragged_values.end()) {
                    throw std::runtime_error("Ragged Conv1D input is missing its compiler padded-ragged representation.");
                }
                const CompiledPaddedRaggedValueRepresentation& input_representation = input_representation_it->second;
                if (input_representation.offsets_value_id != offsets_value_id ||
                    input_representation.layout != stage.ragged_conv1d_causal->padded_input_layout) {
                    throw std::runtime_error("Ragged Conv1D input padded representation does not match its compiled stage.");
                }
                const uint64_t input_key = paddedRaggedRepresentationKey(input_value_id, offsets_value_id);

                auto padded_input_it = padded_ragged_values.find(input_key);
                if (padded_input_it != padded_ragged_values.end() &&
                    padded_input_it->second.representation != input_representation) {
                    throw std::runtime_error("Retained ragged Conv1D input has a conflicting padded physical representation.");
                }
                if (padded_input_it == padded_ragged_values.end()) {
                    // This is an entry into a padded-compatible region. Materialize
                    // packed form only if the value currently exists solely under a
                    // different retained representation, then insert exactly one pack.
                    ensurePackedValue(input_value_id);
                    auto packed_it = values.find(input_value_id);
                    if (packed_it == values.end()) {
                        throw std::runtime_error("Ragged Conv1D could not materialize a packed value at a padded-region entry.");
                    }
                    // The pack reads dense storage: a span value enters through its dense copy.
                    const DenseValue packedValues_dense = denseTensorForValue(input_value_id);
                    Tensor packedValues = packedValues_dense.tensor;
                    std::shared_ptr<PaddedRaggedSequence> padded_input =
                        makePaddedRaggedValue(input_representation, offsetsTensor, packedValues.getPlacement());

                    std::vector<uint32_t> pack_dependencies;
                    if (packedValues_dense.stage_index.has_value()) {
                        pack_dependencies.push_back(packedValues_dense.stage_index.value());
                    } else if (aliased_preallocated_tensor_ids.contains(packedValues.getTensorId())) {
                        appendUniqueTensorId(external_read_tensor_ids, packedValues.getTensorId());
                    }
                    auto offsets_producer_it = producer_stage_by_value_id.find(offsets_value_id);
                    if (offsets_producer_it != producer_stage_by_value_id.end() &&
                        std::find(pack_dependencies.begin(), pack_dependencies.end(), offsets_producer_it->second) ==
                            pack_dependencies.end()) {
                        pack_dependencies.push_back(offsets_producer_it->second);
                    }
                    std::sort(pack_dependencies.begin(), pack_dependencies.end());

                    const uint32_t pack_stage_idx = static_cast<uint32_t>(stampedStages.size());
                    std::shared_ptr<StampedPaddedRaggedPack> pack =
                        std::make_shared<StampedPaddedRaggedPack>(input_representation.layout,
                                                                 input_representation.width_capacities,
                                                                 packedValues,
                                                                 padded_input,
                                                                 stream);
                    stampedStages.emplace_back(pack, std::move(pack_dependencies), 0);
                    padded_ragged_values.emplace(
                        input_key, RuntimePaddedRaggedValue{padded_input, input_representation});
                    padded_producer_stage_by_key[input_key] = pack_stage_idx;
                    padded_input_it = padded_ragged_values.find(input_key);
                }

                if (!padded_input_it->second.value) {
                    throw std::runtime_error("Retained ragged Conv1D input is missing its physical padded value.");
                }
                auto padded_input_producer_it = padded_producer_stage_by_key.find(input_key);
                if (padded_input_producer_it == padded_producer_stage_by_key.end()) {
                    throw std::runtime_error("Retained ragged Conv1D input is missing its producer stage.");
                }
                ensurePaddedTailSanitized(padded_input_it->second.value,
                                          input_representation,
                                          padded_input_producer_it->second,
                                          offsetsTensor,
                                          dependency_stage_indices);
                std::sort(dependency_stage_indices.begin(), dependency_stage_indices.end());

                auto representation_it = compiled_outputs->padded_ragged_values.find(
                    paddedRaggedRepresentationKey(stageOutput.value_id, offsets_value_id));
                if (representation_it == compiled_outputs->padded_ragged_values.end()) {
                    throw std::runtime_error("Ragged Conv1D output is missing its compiler padded-ragged representation.");
                }
                const CompiledPaddedRaggedValueRepresentation& output_representation = representation_it->second;
                if (output_representation.offsets_value_id != offsets_value_id) {
                    throw std::runtime_error("Ragged Conv1D output representation does not preserve its canonical offsets.");
                }
                const uint64_t output_key = paddedRaggedRepresentationKey(stageOutput.value_id, offsets_value_id);
                if (padded_ragged_values.contains(output_key) ||
                    authoritative_padded_key_by_value_id.contains(stageOutput.value_id)) {
                    throw std::runtime_error("Ragged Conv1D output physical value was produced more than once.");
                }
                std::shared_ptr<PaddedRaggedSequence> padded_output =
                    makePaddedRaggedValue(output_representation,
                                          offsetsTensor,
                                          padded_input_it->second.value->getPaddedValuesStorage().getPlacement());

                const uint32_t conv_stage_idx = static_cast<uint32_t>(stampedStages.size());
                std::shared_ptr<StampedRaggedConv1dCausal> stampedRaggedConv1d =
                    std::make_shared<StampedRaggedConv1dCausal>(stage.ragged_conv1d_causal,
                                                               padded_input_it->second.value,
                                                               filterTensor,
                                                               offsetsTensor,
                                                               padded_output,
                                                               stream);
                stampedStages.emplace_back(stampedRaggedConv1d, std::move(dependency_stage_indices), stage_flops);

                padded_ragged_values.emplace(
                    output_key, RuntimePaddedRaggedValue{padded_output, output_representation});
                padded_producer_stage_by_key[output_key] = conv_stage_idx;
                authoritative_padded_key_by_value_id[stageOutput.value_id] = output_key;
                // No packed output is allocated or written here. A later
                // incompatible consumer/public output inserts one exit adapter.
                values.erase(stageOutput.value_id);
                producer_stage_by_value_id.erase(stageOutput.value_id);
                break;
            }
            case CompiledExecutionStage::Kind::RaggedConv1dCausalBackwardData: {
                if (!stage.ragged_conv1d_causal_backward_data) {
                    throw std::runtime_error("Ragged Conv1D backward-data stage missing compiled payload.");
                }
                if (stageInputs.size() != 3 || stage.input_value_ids.size() != 3 || stage.outputs.size() != 1) {
                    throw std::runtime_error(
                        "Ragged Conv1D backward-data stage expects filter, grad_output, offsets, and one output.");
                }

                const uint32_t grad_output_value_id = stage.input_value_ids[1];
                const uint32_t offsets_value_id = stage.input_value_ids[2];
                Tensor filterTensor = runtimeInputTensor(stageInputs[0]);
                Tensor offsetsTensor = runtimeInputTensor(stageInputs[2]);
                const CompiledStageOutput& stageOutput = stage.outputs[0];
                const std::vector<uint64_t> output_dims{stage.ragged_conv1d_causal_backward_data->max_active_values,
                                                        stage.ragged_conv1d_causal_backward_data->input_channels};
                auto requested_it = effectiveRequestedOutputShapes.find(stageOutput.name);
                if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
                    verifyRequestedOutputLayout(requested_it->second, output_dims);
                }
                auto preallocated_it = preallocated_final_outputs_by_name.find(stageOutput.name);
                if (preallocated_it != preallocated_final_outputs_by_name.end()) {
                    if (preallocated_it->second.getDataType() != stage.ragged_conv1d_causal_backward_data->output_dtype ||
                        preallocated_it->second.getDimensions() != output_dims) {
                        throw std::runtime_error(
                            "Preallocated ragged Conv1D backward-data output does not match its logical packed layout.");
                    }
                }

                auto dy_representation_it = compiled_outputs->padded_ragged_values.find(
                    paddedRaggedRepresentationKey(grad_output_value_id, offsets_value_id));
                if (dy_representation_it == compiled_outputs->padded_ragged_values.end()) {
                    throw std::runtime_error("Ragged Conv1D backward-data dY is missing its compiler padded representation.");
                }
                const CompiledPaddedRaggedValueRepresentation& dy_representation = dy_representation_it->second;
                if (dy_representation.offsets_value_id != offsets_value_id ||
                    dy_representation.layout != stage.ragged_conv1d_causal_backward_data->padded_grad_output_layout) {
                    throw std::runtime_error("Ragged Conv1D backward-data dY representation does not match its compiled stage.");
                }
                const uint64_t dy_key = paddedRaggedRepresentationKey(grad_output_value_id, offsets_value_id);
                auto padded_dy_it = padded_ragged_values.find(dy_key);
                if (padded_dy_it != padded_ragged_values.end() &&
                    padded_dy_it->second.representation != dy_representation) {
                    throw std::runtime_error("Retained ragged Conv1D backward-data dY has a conflicting representation.");
                }
                if (padded_dy_it == padded_ragged_values.end()) {
                    ensurePackedValue(grad_output_value_id);
                    auto packed_it = values.find(grad_output_value_id);
                    if (packed_it == values.end()) {
                        throw std::runtime_error("Ragged Conv1D backward-data could not materialize packed dY at a padded-region entry.");
                    }
                    // The pack reads dense storage: a span value enters through its dense copy.
                    const DenseValue packed_dy_dense = denseTensorForValue(grad_output_value_id);
                    Tensor packed_dy = packed_dy_dense.tensor;
                    std::shared_ptr<PaddedRaggedSequence> padded_dy =
                        makePaddedRaggedValue(dy_representation, offsetsTensor, packed_dy.getPlacement());
                    std::vector<uint32_t> pack_dependencies;
                    if (packed_dy_dense.stage_index.has_value()) {
                        pack_dependencies.push_back(packed_dy_dense.stage_index.value());
                    } else if (aliased_preallocated_tensor_ids.contains(packed_dy.getTensorId())) {
                        appendUniqueTensorId(external_read_tensor_ids, packed_dy.getTensorId());
                    }
                    auto offsets_producer_it = producer_stage_by_value_id.find(offsets_value_id);
                    if (offsets_producer_it != producer_stage_by_value_id.end() &&
                        std::find(pack_dependencies.begin(), pack_dependencies.end(), offsets_producer_it->second) ==
                            pack_dependencies.end()) {
                        pack_dependencies.push_back(offsets_producer_it->second);
                    }
                    std::sort(pack_dependencies.begin(), pack_dependencies.end());
                    const uint32_t pack_stage_idx = static_cast<uint32_t>(stampedStages.size());
                    auto pack = std::make_shared<StampedPaddedRaggedPack>(dy_representation.layout,
                                                                         dy_representation.width_capacities,
                                                                         packed_dy,
                                                                         padded_dy,
                                                                         stream);
                    stampedStages.emplace_back(pack, std::move(pack_dependencies), 0);
                    padded_ragged_values.emplace(dy_key, RuntimePaddedRaggedValue{padded_dy, dy_representation});
                    padded_producer_stage_by_key[dy_key] = pack_stage_idx;
                    padded_dy_it = padded_ragged_values.find(dy_key);
                }
                if (!padded_dy_it->second.value) {
                    throw std::runtime_error("Retained ragged Conv1D backward-data dY is missing its physical value.");
                }
                auto dy_producer_it = padded_producer_stage_by_key.find(dy_key);
                if (dy_producer_it == padded_producer_stage_by_key.end()) {
                    throw std::runtime_error("Retained ragged Conv1D backward-data dY is missing its producer stage.");
                }
                ensurePaddedTailSanitized(padded_dy_it->second.value,
                                          dy_representation,
                                          dy_producer_it->second,
                                          offsetsTensor,
                                          dependency_stage_indices);
                std::sort(dependency_stage_indices.begin(), dependency_stage_indices.end());

                auto output_representation_it = compiled_outputs->padded_ragged_values.find(
                    paddedRaggedRepresentationKey(stageOutput.value_id, offsets_value_id));
                if (output_representation_it == compiled_outputs->padded_ragged_values.end()) {
                    throw std::runtime_error("Ragged Conv1D backward-data dX is missing its compiler padded representation.");
                }
                const CompiledPaddedRaggedValueRepresentation& output_representation = output_representation_it->second;
                if (output_representation.offsets_value_id != offsets_value_id ||
                    output_representation.layout != stage.ragged_conv1d_causal_backward_data->padded_output_layout) {
                    throw std::runtime_error("Ragged Conv1D backward-data dX representation does not match its compiled stage.");
                }
                const uint64_t output_key = paddedRaggedRepresentationKey(stageOutput.value_id, offsets_value_id);
                if (padded_ragged_values.contains(output_key) ||
                    authoritative_padded_key_by_value_id.contains(stageOutput.value_id)) {
                    throw std::runtime_error("Ragged Conv1D backward-data dX physical value was produced more than once.");
                }
                std::shared_ptr<PaddedRaggedSequence> padded_dx =
                    makePaddedRaggedValue(output_representation,
                                          offsetsTensor,
                                          padded_dy_it->second.value->getPaddedValuesStorage().getPlacement());

                const uint32_t dgrad_stage_idx = static_cast<uint32_t>(stampedStages.size());
                auto stamped_dgrad = std::make_shared<StampedRaggedConv1dCausalBackwardData>(
                    stage.ragged_conv1d_causal_backward_data,
                    filterTensor,
                    padded_dy_it->second.value,
                    offsetsTensor,
                    padded_dx,
                    stream);
                stampedStages.emplace_back(stamped_dgrad, std::move(dependency_stage_indices), stage_flops);
                padded_ragged_values.emplace(
                    output_key, RuntimePaddedRaggedValue{padded_dx, output_representation});
                padded_producer_stage_by_key[output_key] = dgrad_stage_idx;
                authoritative_padded_key_by_value_id[stageOutput.value_id] = output_key;
                values.erase(stageOutput.value_id);
                producer_stage_by_value_id.erase(stageOutput.value_id);
                break;
            }
            case CompiledExecutionStage::Kind::RaggedConv1dCausalBackwardFilter: {
                if (!stage.ragged_conv1d_causal_backward_filter) {
                    throw std::runtime_error("Ragged Conv1D backward-filter stage missing compiled payload.");
                }
                if (stageInputs.size() != 3 || stage.input_value_ids.size() != 3 || stage.outputs.size() != 1) {
                    throw std::runtime_error(
                        "Ragged Conv1D backward-filter stage expects input, grad_output, offsets, and one output.");
                }
                const uint32_t input_value_id = stage.input_value_ids[0];
                const uint32_t grad_output_value_id = stage.input_value_ids[1];
                const uint32_t offsets_value_id = stage.input_value_ids[2];
                Tensor offsetsTensor = runtimeInputTensor(stageInputs[2]);
                const auto& compiled_wgrad = *stage.ragged_conv1d_causal_backward_filter;

                auto ensure_padded_operand = [&](uint32_t value_id,
                                                const CompiledPaddedRaggedSequenceLayout& expected_layout,
                                                const char* label) -> std::shared_ptr<PaddedRaggedSequence> {
                    const uint64_t key = paddedRaggedRepresentationKey(value_id, offsets_value_id);
                    auto representation_it = compiled_outputs->padded_ragged_values.find(key);
                    if (representation_it == compiled_outputs->padded_ragged_values.end()) {
                        throw std::runtime_error(std::string("Ragged Conv1D backward-filter ") + label +
                                                 " is missing its compiler padded representation.");
                    }
                    const CompiledPaddedRaggedValueRepresentation& representation = representation_it->second;
                    if (representation.offsets_value_id != offsets_value_id || representation.layout != expected_layout) {
                        throw std::runtime_error(std::string("Ragged Conv1D backward-filter ") + label +
                                                 " representation does not match its compiled stage.");
                    }
                    auto padded_it = padded_ragged_values.find(key);
                    if (padded_it != padded_ragged_values.end() && padded_it->second.representation != representation) {
                        throw std::runtime_error(std::string("Retained ragged Conv1D backward-filter ") + label +
                                                 " has a conflicting representation.");
                    }
                    if (padded_it == padded_ragged_values.end()) {
                        ensurePackedValue(value_id);
                        auto packed_it = values.find(value_id);
                        if (packed_it == values.end()) {
                            throw std::runtime_error(std::string("Ragged Conv1D backward-filter could not materialize packed ") + label +
                                                     " at a padded-region entry.");
                        }
                        // The pack reads dense storage: a span value enters through its dense copy.
                        const DenseValue packed_dense = denseTensorForValue(value_id);
                        Tensor packed = packed_dense.tensor;
                        std::shared_ptr<PaddedRaggedSequence> padded =
                            makePaddedRaggedValue(representation, offsetsTensor, packed.getPlacement());
                        std::vector<uint32_t> pack_dependencies;
                        if (packed_dense.stage_index.has_value()) {
                            pack_dependencies.push_back(packed_dense.stage_index.value());
                        } else if (aliased_preallocated_tensor_ids.contains(packed.getTensorId())) {
                            appendUniqueTensorId(external_read_tensor_ids, packed.getTensorId());
                        }
                        auto offsets_producer_it = producer_stage_by_value_id.find(offsets_value_id);
                        if (offsets_producer_it != producer_stage_by_value_id.end() &&
                            std::find(pack_dependencies.begin(), pack_dependencies.end(), offsets_producer_it->second) ==
                                pack_dependencies.end()) {
                            pack_dependencies.push_back(offsets_producer_it->second);
                        }
                        std::sort(pack_dependencies.begin(), pack_dependencies.end());
                        const uint32_t pack_stage_idx = static_cast<uint32_t>(stampedStages.size());
                        auto pack = std::make_shared<StampedPaddedRaggedPack>(representation.layout,
                                                                             representation.width_capacities,
                                                                             packed,
                                                                             padded,
                                                                             stream);
                        stampedStages.emplace_back(pack, std::move(pack_dependencies), 0);
                        padded_ragged_values.emplace(key, RuntimePaddedRaggedValue{padded, representation});
                        padded_producer_stage_by_key[key] = pack_stage_idx;
                        padded_it = padded_ragged_values.find(key);
                    }
                    if (!padded_it->second.value) {
                        throw std::runtime_error(std::string("Retained ragged Conv1D backward-filter ") + label +
                                                 " is missing its physical value.");
                    }
                    auto producer_it = padded_producer_stage_by_key.find(key);
                    if (producer_it == padded_producer_stage_by_key.end()) {
                        throw std::runtime_error(std::string("Retained ragged Conv1D backward-filter ") + label +
                                                 " is missing its producer stage.");
                    }
                    ensurePaddedTailSanitized(padded_it->second.value,
                                              representation,
                                              producer_it->second,
                                              offsetsTensor,
                                              dependency_stage_indices);
                    return padded_it->second.value;
                };

                std::shared_ptr<PaddedRaggedSequence> padded_x =
                    ensure_padded_operand(input_value_id, compiled_wgrad.padded_input_layout, "X");
                std::shared_ptr<PaddedRaggedSequence> padded_dy =
                    ensure_padded_operand(grad_output_value_id, compiled_wgrad.padded_grad_output_layout, "dY");
                std::sort(dependency_stage_indices.begin(), dependency_stage_indices.end());

                const CompiledStageOutput& stageOutput = stage.outputs[0];
                const std::vector<uint64_t> output_dims{compiled_wgrad.output_channels,
                                                        compiled_wgrad.input_channels / compiled_wgrad.groups,
                                                        compiled_wgrad.kernel_width};
                auto requested_it = effectiveRequestedOutputShapes.find(stageOutput.name);
                if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
                    verifyRequestedOutputLayout(requested_it->second, output_dims);
                }
                Tensor outputTensor;
                auto preallocated_it = preallocated_final_outputs_by_name.find(stageOutput.name);
                if (preallocated_it != preallocated_final_outputs_by_name.end()) {
                    outputTensor = preallocated_it->second;
                    if (outputTensor.getDataType() != compiled_wgrad.output_dtype || outputTensor.getDimensions() != output_dims) {
                        throw std::runtime_error(
                            "Preallocated ragged Conv1D backward-filter output does not match dense dW layout.");
                    }
                } else {
                    outputTensor = Tensor(padded_x->getPaddedValuesStorage().getPlacement(),
                                          TensorDescriptor(compiled_wgrad.output_dtype, output_dims));
                }
                const uint32_t wgrad_stage_idx = static_cast<uint32_t>(stampedStages.size());
                auto stamped_wgrad = std::make_shared<StampedRaggedConv1dCausalBackwardFilter>(
                    stage.ragged_conv1d_causal_backward_filter,
                    padded_x,
                    padded_dy,
                    offsetsTensor,
                    outputTensor,
                    stream);
                stampedStages.emplace_back(stamped_wgrad, std::move(dependency_stage_indices), stage_flops);
                values[stageOutput.value_id] = outputTensor;
                producer_stage_by_value_id[stageOutput.value_id] = wgrad_stage_idx;
                break;
            }
            case CompiledExecutionStage::Kind::Scan: {
                if (!stage.scan) {
                    throw std::runtime_error("Scan stage missing compiled payload.");
                }
                const size_t expected_scan_inputs = stage.scan->segmented_by_offsets ? 2 : 1;
                if (stageInputs.size() != expected_scan_inputs) {
                    throw std::runtime_error("Scan stage expects its compiled input count.");
                }
                if (stage.outputs.empty() || stage.outputs.size() > 2) {
                    throw std::runtime_error("Scan stage expects one output, or paired value/index outputs.");
                }

                Tensor inputTensor = runtimeInputTensor(stageInputs[0]);
                auto allocateScanOutput = [&](size_t output_idx) -> Tensor {
                    const CompiledStageOutput& stageOutput = stage.outputs[output_idx];
                    std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, output_idx, stageInputs);
                    auto requested_it = effectiveRequestedOutputShapes.find(stageOutput.name);
                    if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
                        verifyRequestedOutputLayout(requested_it->second, output_dims);
                        output_dims = requested_it->second;
                    }

                    auto preallocated_it = preallocated_final_outputs_by_name.find(stageOutput.name);
                    if (preallocated_it != preallocated_final_outputs_by_name.end()) {
                        return preallocated_it->second;
                    }
                    TensorDescriptor outputDescriptor(stage.outputDType(output_idx), output_dims);
                    return Tensor(inputTensor.getPlacement(), outputDescriptor);
                };

                std::vector<Tensor> outputTensors;
                outputTensors.reserve(stage.outputs.size());
                for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
                    outputTensors.push_back(allocateScanOutput(output_idx));
                }

                size_t index_output_idx = 0;
                std::optional<size_t> value_output_idx = std::nullopt;
                if (stage.outputs.size() == 2) {
                    for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
                        const ExprNode& outputNode = stage.expr.nodes.at(stage.outputs[output_idx].local_node_idx);
                        if (outputNode.scan_op == ScanOp::ArgMin || outputNode.scan_op == ScanOp::ArgMax) {
                            index_output_idx = output_idx;
                        } else {
                            value_output_idx = output_idx;
                        }
                    }
                    if (!value_output_idx.has_value()) {
                        throw std::runtime_error("Paired scan stage is missing its value output.");
                    }
                }

                std::optional<Tensor> segmentOffsets = std::nullopt;
                if (stage.scan->segmented_by_offsets) {
                    segmentOffsets = runtimeInputTensor(stageInputs[1]);
                }
                std::optional<Tensor> valueOutput =
                    value_output_idx.has_value() ? std::optional<Tensor>(outputTensors[*value_output_idx]) : std::nullopt;
                std::shared_ptr<StampedScan> stampedScan = std::make_shared<StampedScan>(
                    stage.scan, inputTensor, outputTensors[index_output_idx], stream, segmentOffsets, valueOutput);

                const uint32_t producer_stage_idx = static_cast<uint32_t>(stampedStages.size());
                for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
                    const CompiledStageOutput& stageOutput = stage.outputs[output_idx];
                    values[stageOutput.value_id] = outputTensors[output_idx];
                    producer_stage_by_value_id[stageOutput.value_id] = producer_stage_idx;
                }
                stampedStages.emplace_back(stampedScan, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
                break;
            }
            case CompiledExecutionStage::Kind::Softmax: {
                if (!stage.softmax) {
                    throw std::runtime_error("Softmax stage missing compiled payload.");
                }
                const size_t expected_inputs = stage.softmax->backward ? 3u : (stage.softmax->isRagged() ? 2u : 1u);
                if (stageInputs.size() != expected_inputs) {
                    throw std::runtime_error("Softmax stage input count does not match compiled dense/ragged forward/backward contract.");
                }
                if (stage.outputs.size() != 1) {
                    throw std::runtime_error("Softmax stage expects exactly one output.");
                }

                std::vector<Tensor> softmaxInputs;
                softmaxInputs.reserve(stageInputs.size());
                for (const RuntimeInputValue& stageInput : stageInputs) {
                    softmaxInputs.push_back(runtimeInputTensor(stageInput));
                }
                const CompiledStageOutput& stageOutput = stage.outputs[0];
                std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
                auto requested_it = effectiveRequestedOutputShapes.find(stageOutput.name);
                if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
                    verifyRequestedOutputLayout(requested_it->second, output_dims);
                    output_dims = requested_it->second;
                }

                auto preallocated_it = preallocated_final_outputs_by_name.find(stageOutput.name);
                std::optional<Tensor> preallocated = std::nullopt;
                if (preallocated_it != preallocated_final_outputs_by_name.end()) {
                    preallocated = preallocated_it->second;
                }

                std::shared_ptr<StampedSoftmax> stampedSoftmax =
                    stampSoftmax(stage.softmax, softmaxInputs, preallocated, stream, output_dims);
                Tensor outputTensor = stampedSoftmax->getOutputTensor();

                values[stageOutput.value_id] = outputTensor;
                producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
                stampedStages.emplace_back(stampedSoftmax, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
                break;
            }
            case CompiledExecutionStage::Kind::RmsNorm: {
                if (!stage.rms_norm) {
                    throw std::runtime_error("RMSNorm stage missing compiled payload.");
                }
                const size_t expectedRmsNormInputs = stage.rms_norm->ragged_offsets_input_slot == UINT32_MAX ? 2u : 3u;
                if (stageInputs.size() != expectedRmsNormInputs) {
                    throw std::runtime_error("RMSNorm stage input count does not match its compiled row-partition binding.");
                }
                if (stage.outputs.size() != 1) {
                    throw std::runtime_error("RMSNorm stage expects exactly one output.");
                }

                Tensor inputTensor = runtimeInputTensor(stageInputs[0]);
                Tensor scaleTensor = runtimeInputTensor(stageInputs[1]);
                std::optional<Tensor> rowPartitionOffsets = std::nullopt;
                if (stage.rms_norm->ragged_offsets_input_slot != UINT32_MAX) {
                    if (stage.rms_norm->ragged_offsets_input_slot >= stageInputs.size()) {
                        throw std::runtime_error("RMSNorm row-partition runtime input slot is out of range.");
                    }
                    rowPartitionOffsets = runtimeInputTensor(stageInputs[stage.rms_norm->ragged_offsets_input_slot]);
                }
                bool packedTailPreparedExternally = false;
                if (rowPartitionOffsets.has_value()) {
                    const uint32_t offsets_value_id =
                        stage.input_value_ids.at(stage.rms_norm->ragged_offsets_input_slot);
                    ensurePackedTailSanitized(stage.input_value_ids.at(0),
                                              offsets_value_id,
                                              inputTensor,
                                              rowPartitionOffsets.value(),
                                              stage.rms_norm->ragged_batch_size,
                                              stage.rms_norm->packed_row_capacity,
                                              dependency_stage_indices);
                    packedTailPreparedExternally = true;
                    std::sort(dependency_stage_indices.begin(), dependency_stage_indices.end());
                }
                const CompiledStageOutput& stageOutput = stage.outputs[0];
                const std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
                std::optional<Tensor> preallocated = preallocatedForStageOutput(stageOutput, output_dims);

                std::shared_ptr<StampedRmsNorm> stampedRmsNorm =
                    stampRmsNorm(stage.rms_norm,
                                 inputTensor,
                                 scaleTensor,
                                 preallocated,
                                 stream,
                                 rowPartitionOffsets,
                                 packedTailPreparedExternally);
                Tensor outputTensor = stampedRmsNorm->getOutputTensor();

                values[stageOutput.value_id] = outputTensor;
                producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
                stampedStages.emplace_back(stampedRmsNorm, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
                break;
            }
            case CompiledExecutionStage::Kind::DirectConv1d: {
                if (!stage.direct_conv1d) {
                    throw std::runtime_error("DirectConv1d stage missing compiled payload.");
                }
                const CompiledDirectConv1d& conv = *stage.direct_conv1d;
                // A fold has no filter input: its bias, when a tensor, is local input 1.
                const size_t filterInputs = conv.fold ? 0u : 1u;
                const size_t expectedInputs = 1u + filterInputs + (conv.hasBiasTensor() ? 1u : 0u) + (conv.ragged() ? 1u : 0u);
                if (stageInputs.size() != expectedInputs || stage.outputs.size() != 1) {
                    throw std::runtime_error("DirectConv1d stage input count does not match its compiled binding.");
                }
                Tensor inputTensor = runtimeInputTensor(stageInputs[0]);
                Tensor filterTensor = conv.fold ? Tensor() : runtimeInputTensor(stageInputs[1]);
                std::optional<Tensor> biasTensor;
                if (conv.hasBiasTensor()) {
                    biasTensor = runtimeInputTensor(stageInputs[1 + filterInputs]);
                }
                std::optional<Tensor> rowPartitionOffsets;
                if (conv.ragged()) {
                    if (conv.ragged_offsets_input_slot >= stageInputs.size()) {
                        throw std::runtime_error("DirectConv1d row-partition runtime input slot is out of range.");
                    }
                    rowPartitionOffsets = runtimeInputTensor(stageInputs[conv.ragged_offsets_input_slot]);
                }
                const CompiledStageOutput& stageOutput = stage.outputs[0];
                const std::vector<uint64_t> output_dims =
                    conv.outputDims(inputTensor.getDimensions(), conv.fold ? std::vector<uint64_t>{} : filterTensor.getDimensions());
                std::optional<Tensor> preallocated = preallocatedForStageOutput(stageOutput, output_dims);
                Tensor outputTensor = preallocated.has_value()
                                          ? preallocated.value()
                                          : Tensor(inputTensor.getPlacement(), TensorDescriptor(conv.output_dtype, output_dims));
                std::shared_ptr<StampedDirectConv1d> stampedConv = std::make_shared<StampedDirectConv1d>(
                    stage.direct_conv1d, inputTensor, filterTensor, biasTensor, rowPartitionOffsets, outputTensor, stream);
                if (conv.keep_preactivation) {
                    // The fold's pre-activation, retained for its backward: the stage's own tensor, which the plan
                    // hands out for the node the forward was compiled to keep it for.
                    const std::optional<Tensor> preactivationTensor = stampedConv->getPreactivationTensor();
                    const bool requested =
                        std::find(retained_forward_epilogue_aux_node_indices.begin(),
                                  retained_forward_epilogue_aux_node_indices.end(),
                                  conv.preactivation_node) != retained_forward_epilogue_aux_node_indices.end();
                    if (!preactivationTensor.has_value() || !requested) {
                        throw std::runtime_error(
                            "A direct Conv1D fold keeps its pre-activation for a node this forward was not asked to retain it for.");
                    }
                    auto [existing_it, inserted] =
                        retained_forward_epilogue_aux_values.emplace(conv.preactivation_node, preactivationTensor.value());
                    if (!inserted && !(existing_it->second == preactivationTensor.value())) {
                        throw std::runtime_error("One retained direct Conv1D fold pre-activation resolved to multiple physical tensors.");
                    }
                }
                values[stageOutput.value_id] = outputTensor;
                producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
                stampedStages.emplace_back(stampedConv, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
                break;
            }
            case CompiledExecutionStage::Kind::DirectConv1dBackward: {
                if (!stage.direct_conv1d_backward) {
                    throw std::runtime_error("DirectConv1dBackward stage missing compiled payload.");
                }
                const CompiledDirectConv1dBackward& conv = *stage.direct_conv1d_backward;
                if (stageInputs.size() != conv.stageInputCount() || stage.outputs.empty() || stage.outputs.size() > 3) {
                    throw std::runtime_error("DirectConv1dBackward stage input or output count does not match its compiled binding.");
                }
                // A fold's routes have no filter input: y, dY, the bias.
                const bool fold = conv.forward.fold;
                const size_t gradOutputInput = conv.gradOutputInput();
                Tensor inputTensor = runtimeInputTensor(stageInputs[0]);
                Tensor filterTensor = fold ? Tensor() : runtimeInputTensor(stageInputs[1]);
                Tensor gradOutputTensor = runtimeInputTensor(stageInputs[gradOutputInput]);
                std::optional<Tensor> biasTensor;
                if (conv.forward.hasBiasTensor()) {
                    biasTensor = runtimeInputTensor(stageInputs[gradOutputInput + 1]);
                }
                std::optional<Tensor> rowPartitionOffsets;
                if (conv.ragged()) {
                    if (conv.forward.ragged_offsets_input_slot >= stageInputs.size()) {
                        throw std::runtime_error("DirectConv1dBackward row-partition runtime input slot is out of range.");
                    }
                    rowPartitionOffsets = runtimeInputTensor(stageInputs[conv.forward.ragged_offsets_input_slot]);
                }
                std::array<std::optional<Tensor>, 3> gradients;  // dX, dW, dBias
                for (size_t i = 0; i < stage.outputs.size(); ++i) {
                    const CompiledStageOutput& output = stage.outputs[i];
                    if (output.local_node_idx >= stage.expr.nodes.size()) {
                        throw std::runtime_error("DirectConv1dBackward output route index out of range.");
                    }
                    const ExprOp route = stage.expr.nodes[output.local_node_idx].op;
                    const size_t slot = route == ExprOp::DIRECT_CONV1D_BACKWARD_X        ? 0u
                                        : route == ExprOp::DIRECT_CONV1D_BACKWARD_FILTER ? 1u
                                        : route == ExprOp::DIRECT_CONV1D_BACKWARD_BIAS   ? 2u
                                                                                         : 3u;
                    if (slot == 3u || gradients[slot].has_value()) {
                        throw std::runtime_error("DirectConv1dBackward stage contains a duplicate or invalid output route.");
                    }
                    const std::vector<uint64_t> dims = resolveOutputDimsForStageOutput(stage, i, stageInputs);
                    std::optional<Tensor> preallocated = preallocatedForStageOutput(output, dims);
                    // A fold's plane gradient between the unfold and the GEMMs that read it: the unfold writes its
                    // active values, and those GEMMs take packed rows with their tails sanitized.
                    if (!preallocated.has_value() && fold && slot == 0u && readByPackedRowMatmulsAlone(output.value_id)) {
                        preallocated = planTemporaryForStageOutput(output, conv.outputDTypeFor(route), dims, gradOutputTensor.getPlacement());
                    }
                    gradients[slot] = preallocated.has_value()
                                          ? preallocated.value()
                                          : Tensor(gradOutputTensor.getPlacement(), TensorDescriptor(conv.outputDTypeFor(route), dims));
                }
                std::shared_ptr<StampedDirectConv1dBackward> stampedBackward =
                    std::make_shared<StampedDirectConv1dBackward>(stage.direct_conv1d_backward,
                                                                  inputTensor,
                                                                  filterTensor,
                                                                  gradOutputTensor,
                                                                  biasTensor,
                                                                  rowPartitionOffsets,
                                                                  gradients[0],
                                                                  gradients[1],
                                                                  gradients[2],
                                                                  stream);
                for (const CompiledStageOutput& output : stage.outputs) {
                    const ExprOp route = stage.expr.nodes[output.local_node_idx].op;
                    const size_t slot = route == ExprOp::DIRECT_CONV1D_BACKWARD_X ? 0u : route == ExprOp::DIRECT_CONV1D_BACKWARD_FILTER ? 1u : 2u;
                    values[output.value_id] = gradients[slot].value();
                    producer_stage_by_value_id[output.value_id] = static_cast<uint32_t>(stampedStages.size());
                }
                stampedStages.emplace_back(stampedBackward, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
                break;
            }
            case CompiledExecutionStage::Kind::LayerNorm: {
                if (!stage.layer_norm) {
                    throw std::runtime_error("LayerNorm stage missing compiled payload.");
                }
                const size_t expectedLayerNormInputs =
                    stage.layer_norm->ragged_offsets_input_slot == UINT32_MAX ? 3u : 4u;
                if (stageInputs.size() != expectedLayerNormInputs || stage.outputs.size() != 1) {
                    throw std::runtime_error(
                        "LayerNorm stage input count does not match its compiled row-partition binding.");
                }
                Tensor inputTensor = runtimeInputTensor(stageInputs[0]);
                Tensor scaleTensor = runtimeInputTensor(stageInputs[1]);
                Tensor biasTensor = runtimeInputTensor(stageInputs[2]);
                std::optional<Tensor> rowPartitionOffsets = std::nullopt;
                if (stage.layer_norm->ragged_offsets_input_slot != UINT32_MAX) {
                    if (stage.layer_norm->ragged_offsets_input_slot >= stageInputs.size()) {
                        throw std::runtime_error("LayerNorm row-partition runtime input slot is out of range.");
                    }
                    rowPartitionOffsets = runtimeInputTensor(stageInputs[stage.layer_norm->ragged_offsets_input_slot]);
                }
                const CompiledStageOutput& stageOutput = stage.outputs[0];
                const std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
                std::optional<Tensor> preallocated = preallocatedForStageOutput(stageOutput, output_dims);

                std::shared_ptr<StampedLayerNorm> stampedLayerNorm =
                    stampLayerNorm(stage.layer_norm, inputTensor, scaleTensor, biasTensor, preallocated, stream, rowPartitionOffsets);
                Tensor outputTensor = stampedLayerNorm->getOutputTensor();
                values[stageOutput.value_id] = outputTensor;
                producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
                stampedStages.emplace_back(stampedLayerNorm, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
                break;
            }
            case CompiledExecutionStage::Kind::LayerNormBackward: {
                const bool packed = stage.layer_norm_backward && stage.layer_norm_backward->packed_row_capacity != 0;
                if (!stage.layer_norm_backward || stageInputs.size() != (packed ? 4u : 3u) ||
                    stage.outputs.empty() || stage.outputs.size() > 3) {
                    throw std::runtime_error("LayerNorm-backward stage has incompatible input/output count.");
                }
                Tensor inputTensor = runtimeInputTensor(stageInputs[0]);
                Tensor scaleTensor = runtimeInputTensor(stageInputs[1]);
                Tensor dYTensor = runtimeInputTensor(stageInputs[2]);
                std::optional<Tensor> rowPartitionOffsets;
                if (packed) rowPartitionOffsets = runtimeInputTensor(stageInputs[3]);
                std::vector<std::optional<Tensor>> preallocated(3, std::nullopt);
                std::array<bool, 3> seen_routes{false, false, false};
                for (size_t i = 0; i < stage.outputs.size(); ++i) {
                    const CompiledStageOutput& output = stage.outputs[i];
                    if (output.local_node_idx >= stage.expr.nodes.size()) {
                        throw std::runtime_error("LayerNorm-backward output local route index out of range.");
                    }
                    const ExprOp route = stage.expr.nodes[output.local_node_idx].op;
                    size_t semantic = route == ExprOp::LAYERNORM_BACKWARD_X ? 0u :
                                      route == ExprOp::LAYERNORM_BACKWARD_SCALE ? 1u :
                                      route == ExprOp::LAYERNORM_BACKWARD_BIAS ? 2u : 3u;
                    if (semantic == 3u || seen_routes.at(semantic)) {
                        throw std::runtime_error("LayerNorm-backward stage contains duplicate/invalid output route.");
                    }
                    seen_routes[semantic] = true;
                    const auto dims = resolveOutputDimsForStageOutput(stage, i, stageInputs);
                    preallocated[semantic] = preallocatedForStageOutput(output, dims);
                }
                const auto stampedBackward = stampLayerNormBackward(
                    stage.layer_norm_backward, inputTensor, scaleTensor, dYTensor, preallocated, stream, rowPartitionOffsets);
                const auto& semanticOutputs = stampedBackward->getOutputTensors();
                const uint32_t producer = static_cast<uint32_t>(stampedStages.size());
                for (const auto& output : stage.outputs) {
                    const ExprOp route = stage.expr.nodes[output.local_node_idx].op;
                    const size_t semantic = route == ExprOp::LAYERNORM_BACKWARD_X ? 0u :
                                            route == ExprOp::LAYERNORM_BACKWARD_SCALE ? 1u : 2u;
                    values[output.value_id] = semanticOutputs.at(semantic);
                    producer_stage_by_value_id[output.value_id] = producer;
                }
                stampedStages.emplace_back(stampedBackward, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
                break;
            }
            case CompiledExecutionStage::Kind::RmsNormBackward: {
                const bool packedRmsNormBackward = stage.rms_norm_backward && stage.rms_norm_backward->packed_row_capacity != 0;
                const size_t expectedRmsNormBackwardInputs = packedRmsNormBackward ? 4u : 3u;
                if (!stage.rms_norm_backward || stageInputs.size() != expectedRmsNormBackwardInputs || stage.outputs.empty() ||
                    stage.outputs.size() > 2) {
                    throw std::runtime_error(
                        "RMSNorm-backward stage expects x/scale/dY, optional packed row-partition offsets, and one or two requested outputs.");
                }
                Tensor inputTensor = runtimeInputTensor(stageInputs[0]);
                Tensor scaleTensor = runtimeInputTensor(stageInputs[1]);
                Tensor dYTensor = runtimeInputTensor(stageInputs[2]);
                std::optional<Tensor> rowPartitionOffsets = std::nullopt;
                if (packedRmsNormBackward) {
                    rowPartitionOffsets = runtimeInputTensor(stageInputs[3]);
                }

                bool packedTailsPreparedExternally = false;
                if (packedRmsNormBackward) {
                    const uint32_t offsets_value_id = stage.input_value_ids.at(3);
                    ensurePackedTailSanitized(stage.input_value_ids.at(0),
                                              offsets_value_id,
                                              inputTensor,
                                              rowPartitionOffsets.value(),
                                              stage.rms_norm_backward->ragged_batch_size,
                                              stage.rms_norm_backward->packed_row_capacity,
                                              dependency_stage_indices);
                    ensurePackedTailSanitized(stage.input_value_ids.at(2),
                                              offsets_value_id,
                                              dYTensor,
                                              rowPartitionOffsets.value(),
                                              stage.rms_norm_backward->ragged_batch_size,
                                              stage.rms_norm_backward->packed_row_capacity,
                                              dependency_stage_indices);
                    packedTailsPreparedExternally = true;
                    std::sort(dependency_stage_indices.begin(), dependency_stage_indices.end());
                }

                std::vector<std::optional<Tensor>> semanticPreallocated(2, std::nullopt);
                for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
                    const CompiledStageOutput& stageOutput = stage.outputs[output_idx];
                    if (stageOutput.local_node_idx >= stage.expr.nodes.size()) {
                        throw std::runtime_error("RMSNorm-backward output node index out of range while stamping.");
                    }
                    const ExprOp output_op = stage.expr.nodes[stageOutput.local_node_idx].op;
                    const size_t semantic_idx = output_op == ExprOp::RMSNORM_BACKWARD_X
                                                    ? 0u
                                                    : output_op == ExprOp::RMSNORM_BACKWARD_SCALE ? 1u : 2u;
                    if (semantic_idx >= 2) {
                        throw std::runtime_error("RMSNorm-backward stage has unsupported output route while stamping.");
                    }
                    const std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, output_idx, stageInputs);
                    semanticPreallocated[semantic_idx] = preallocatedForStageOutput(stageOutput, output_dims);
                }

                std::shared_ptr<StampedRmsNormBackward> stampedRmsNormBackward = stampRmsNormBackward(
                    stage.rms_norm_backward,
                    inputTensor,
                    scaleTensor,
                    dYTensor,
                    semanticPreallocated,
                    stream,
                    rowPartitionOffsets,
                    nullptr,
                    packedTailsPreparedExternally);
                const std::vector<Tensor>& semanticOutputs = stampedRmsNormBackward->getOutputTensors();
                const uint32_t producer_stage_idx = static_cast<uint32_t>(stampedStages.size());
                for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
                    const CompiledStageOutput& stageOutput = stage.outputs[output_idx];
                    const ExprOp output_op = stage.expr.nodes[stageOutput.local_node_idx].op;
                    const size_t semantic_idx = output_op == ExprOp::RMSNORM_BACKWARD_X ? 0u : 1u;
                    values[stageOutput.value_id] = semanticOutputs.at(semantic_idx);
                    producer_stage_by_value_id[stageOutput.value_id] = producer_stage_idx;
                }
                stampedStages.emplace_back(stampedRmsNormBackward, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
                break;
            }
            case CompiledExecutionStage::Kind::EmbeddingLookup: {
                if (!stage.embedding_lookup) {
                    throw std::runtime_error("EmbeddingLookup stage missing compiled payload.");
                }
                if (stageInputs.size() < 2) {
                    throw std::runtime_error("EmbeddingLookup stage expects at least two inputs: indices and weights.");
                }
                if (stage.outputs.size() != 1) {
                    throw std::runtime_error("EmbeddingLookup stage expects exactly one output.");
                }
                Tensor indicesTensor = runtimeInputTensor(stageInputs[0]);
                Tensor weightsTensor = runtimeInputTensor(stageInputs[1]);
                std::vector<Tensor> epilogueInputs;
                epilogueInputs.reserve(stageInputs.size() > 2 ? stageInputs.size() - 2 : 0);
                for (size_t i = 2; i < stageInputs.size(); ++i) {
                    Tensor epilogueTensor = runtimeInputTensor(stageInputs[i]);
                    epilogueInputs.push_back(epilogueTensor);
                }
                const CompiledStageOutput& stageOutput = stage.outputs[0];
                const std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
                auto preallocated_it = preallocated_final_outputs_by_name.find(stageOutput.name);
                Tensor outputTensor;
                if (preallocated_it != preallocated_final_outputs_by_name.end()) {
                    outputTensor = preallocated_it->second;
                } else {
                    outputTensor = Tensor(weightsTensor.getPlacement(), TensorDescriptor(stage.embedding_lookup->output_dtype, output_dims));
                }
                for (const Tensor& epilogueTensor : epilogueInputs) {
                    if (epilogueTensor.getDimensions() != output_dims) {
                        throw std::runtime_error("EmbeddingLookup fused epilogue tensor inputs must have exactly the output dimensions.");
                    }
                    if (epilogueTensor.getDataType() != stage.embedding_lookup->output_dtype) {
                        throw std::runtime_error("EmbeddingLookup fused epilogue tensor inputs must match the output dtype.");
                    }
                }
                std::shared_ptr<StampedEmbeddingLookup> stampedEmbeddingLookup =
                    std::make_shared<StampedEmbeddingLookup>(stage.embedding_lookup,
                                                             indicesTensor,
                                                             weightsTensor,
                                                             outputTensor,
                                                             stream,
                                                             std::move(epilogueInputs));
                values[stageOutput.value_id] = outputTensor;
                producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
                stampedStages.emplace_back(stampedEmbeddingLookup, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
                break;
            }
            case CompiledExecutionStage::Kind::Matmul: {
                if (!stage.matmul) {
                    throw std::runtime_error("Matmul/gemm stage missing compiled payload.");
                }
                if (stage.outputs.empty() || stage.outputs.size() > 2) {
                    throw std::runtime_error("Matmul/gemm stage expects one matrix output and at most one bias-gradient output.");
                }
                const CompiledStageOutput& matrixStageOutput = stage.outputs[0];
                const std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
                std::optional<Tensor> preallocated = preallocatedForStageOutput(matrixStageOutput, output_dims);
                // A dense matmul writes its whole output on every run, unless it accumulates into it (beta on a MATMUL).
                // A packed-row one writes its bucket's rows: a temporary where only active rows are read (a
                // channel-mixing convolution's tap planes, between its GEMM and its fold).
                const bool dense_matmul = stage.matmul->ragged_offsets_input_slot == UINT32_MAX &&
                                          stage.matmul->packed_row_binding == MatmulPackedRowBinding::None;
                if (!preallocated.has_value() && (dense_matmul || readByActiveRowsAlone(matrixStageOutput.value_id)) &&
                    (stage.matmul->op != ExprOp::MATMUL ||
                     (stage.matmul->beta == 0.0 && stage.matmul->beta_input_slot == UINT32_MAX))) {
                    preallocated = planTemporaryForStageOutput(
                        matrixStageOutput, stage.matmul->output_dtype, output_dims, pickStageOutputPlacement(stageInputs, values));
                }
                std::optional<Tensor> preallocated_bgrad = std::nullopt;
                std::vector<uint64_t> bgrad_output_dims;
                if (stage.outputs.size() > 1) {
                    bgrad_output_dims = resolveOutputDimsForStageOutput(stage, 1, stageInputs);
                    preallocated_bgrad = preallocatedForStageOutput(stage.outputs[1], bgrad_output_dims);
                }

                std::shared_ptr<StampedMatmul> stampedMatmul;
                std::optional<RuntimeInputValue> alpha_input = std::nullopt;
                std::optional<RuntimeInputValue> beta_input = std::nullopt;
                std::optional<std::string> alpha_runtime_name = std::nullopt;
                std::optional<std::string> beta_runtime_name = std::nullopt;
                std::optional<Tensor> epilogue_aux = std::nullopt;
                std::optional<Tensor> rowPartitionOffsets = std::nullopt;
                bool packedTailsPreparedExternally = false;
                if (stage.matmul->ragged_offsets_input_slot != UINT32_MAX) {
                    if (stage.matmul->ragged_offsets_input_slot >= stageInputs.size()) {
                        throw std::runtime_error("Matmul row-partition runtime input slot is out of range.");
                    }
                    rowPartitionOffsets = runtimeInputTensor(stageInputs[stage.matmul->ragged_offsets_input_slot]);
                }

                auto preparePackedMatmulTails = [&](const Tensor& lhsTensor, const Tensor& rhsTensor) {
                    if (!rowPartitionOffsets.has_value() || stage.matmul->packed_row_binding == MatmulPackedRowBinding::None) {
                        return;
                    }
                    const uint32_t offsets_value_id =
                        stage.input_value_ids.at(stage.matmul->ragged_offsets_input_slot);
                    const bool binds_lhs = stage.matmul->packed_row_binding == MatmulPackedRowBinding::RowsA ||
                                           stage.matmul->packed_row_binding == MatmulPackedRowBinding::RowsAAndRowsB;
                    const bool binds_rhs = stage.matmul->packed_row_binding == MatmulPackedRowBinding::RowsB ||
                                           stage.matmul->packed_row_binding == MatmulPackedRowBinding::RowsAAndRowsB;
                    // A MATMUL by column groups is a strided batch, whose smallest bucket is
                    // BucketedCublasGemm::kMinStridedBatchRows rows: its operands are zeroed up to the bucket it runs.
                    const uint64_t min_bucket_rows =
                        stage.matmul->column_groups > 1 ? BucketedCublasGemm::kMinStridedBatchRows : uint64_t(1);
                    if (binds_lhs) {
                        ensurePackedTailSanitized(stage.input_value_ids.at(0),
                                                  offsets_value_id,
                                                  lhsTensor,
                                                  rowPartitionOffsets.value(),
                                                  stage.matmul->ragged_batch_size,
                                                  stage.matmul->packed_row_capacity,
                                                  dependency_stage_indices,
                                                  min_bucket_rows);
                    }
                    if (binds_rhs) {
                        ensurePackedTailSanitized(stage.input_value_ids.at(1),
                                                  offsets_value_id,
                                                  rhsTensor,
                                                  rowPartitionOffsets.value(),
                                                  stage.matmul->ragged_batch_size,
                                                  stage.matmul->packed_row_capacity,
                                                  dependency_stage_indices,
                                                  min_bucket_rows);
                    }
                    packedTailsPreparedExternally = true;
                    std::sort(dependency_stage_indices.begin(), dependency_stage_indices.end());
                };

                auto runtimeScalarNameForStageLocalSlot = [&](uint32_t local_slot) -> std::optional<std::string> {
                    if (local_slot == UINT32_MAX) {
                        return std::nullopt;
                    }
                    if (local_slot >= stage.input_value_ids.size()) {
                        throw std::runtime_error("Matmul stage runtime scalar local slot is out of range.");
                    }

                    const uint32_t root_value_id = stage.input_value_ids[local_slot];
                    if (root_value_id >= root_inputs.size()) {
                        return std::nullopt;
                    }

                    const NamedInput& root_input = root_inputs[root_value_id];
                    if (root_input.kind != NamedInput::Kind::RuntimeScalarFp32) {
                        return std::nullopt;
                    }

                    return root_input.name;
                };

                if (stage.matmul->alpha_input_slot != UINT32_MAX) {
                    if (stage.matmul->alpha_input_slot >= stageInputs.size()) {
                        throw std::runtime_error("Matmul stage alpha runtime scalar slot is out of range.");
                    }
                    alpha_input = stageInputs[stage.matmul->alpha_input_slot];
                    alpha_runtime_name = runtimeScalarNameForStageLocalSlot(stage.matmul->alpha_input_slot);
                }

                if (stage.matmul->beta_input_slot != UINT32_MAX) {
                    if (stage.matmul->beta_input_slot >= stageInputs.size()) {
                        throw std::runtime_error("Matmul stage beta runtime scalar slot is out of range.");
                    }
                    beta_input = stageInputs[stage.matmul->beta_input_slot];
                    beta_runtime_name = runtimeScalarNameForStageLocalSlot(stage.matmul->beta_input_slot);
                }

                if (stage.matmul->epilogue_aux_input_slot != UINT32_MAX) {
                    if (stage.matmul->epilogue_aux_input_slot >= stageInputs.size()) {
                        throw std::runtime_error("Matmul stage backward epilogue aux input slot is out of range.");
                    }
                    epilogue_aux = runtimeInputTensor(stageInputs[stage.matmul->epilogue_aux_input_slot]);
                }

                if (stage.matmul->op == ExprOp::MATMUL) {
                    if (stageInputs.size() < 2) {
                        throw std::runtime_error("Matmul stage expects at least two inputs.");
                    }
                    // A plain, unpacked MATMUL reads strided operands in place (spans of their sources); every other
                    // matmul receives dense tensors here (a span's dense copy; see stageInputTakesStridedSpan).
                    const StridedSpan lhsOperand = runtimeInputStridedSpan(stageInputs[0]);
                    const StridedSpan rhsOperand = runtimeInputStridedSpan(stageInputs[1]);
                    if (stage.matmul->packed_row_binding != MatmulPackedRowBinding::None) {
                        preparePackedMatmulTails(runtimeInputTensor(stageInputs[0]), runtimeInputTensor(stageInputs[1]));
                    }

                    // A MATMUL by column group is not a batched layout to plan: its operands are rank-2, and its one
                    // stage takes its shape and its batch from its groups (StampedEquation::buildMatmul).
                    const bool plain_groupable_matmul =
                        stage.matmul->epilogue == MatmulEpilogue::Default &&
                        stage.matmul->backward_epilogue == MatmulBackwardEpilogue::Default &&
                        !stage.matmul->bgrad_output_dtype.has_value() && stage.matmul->column_groups == 1;
                    if (plain_groupable_matmul) {
                        Tensor fullOutput;
                        if (preallocated.has_value()) {
                            fullOutput = preallocated.value();
                            if (fullOutput.getPlacement() != lhsOperand.getPlacement()) {
                                throw std::runtime_error(
                                    "Preallocated grouped matmul output tensor placement does not match the input placement.");
                            }
                            if (fullOutput.getDataType() != stage.matmul->output_dtype) {
                                throw std::runtime_error(
                                    "Preallocated grouped matmul output tensor dtype does not match the compiled output dtype.");
                            }
                            if (fullOutput.getDimensions() != output_dims) {
                                throw std::runtime_error(
                                    "Preallocated grouped matmul output tensor dimensions are incompatible with the matmul output shape.");
                            }
                        } else {
                            fullOutput =
                                Tensor(lhsOperand.getPlacement(), TensorDescriptor(stage.matmul->output_dtype, output_dims));
                        }

                        const BatchedMatmulLayoutPlan layoutPlan =
                            planBatchedMatmulLayout(lhsOperand,
                                                   rhsOperand,
                                                   fullOutput,
                                                   stage.matmul->transpose_lhs,
                                                   stage.matmul->transpose_rhs);
                        if (!layoutPlan.canLowerWithoutMaterialization()) {
                            throw std::runtime_error(
                                "Expression MATMUL layout cannot be consumed directly by cuBLASLt without "
                                "materialization/postprocessing. Grouped MATMUL lowering does not materialize operands.");
                        }

                        // A row by a column (M = N = 1) is one dot product per batch entry: Thor's kernel
                        // (BatchedDot.h) reads the operands at the device's rate, where cuBLASLt does not. Few dots stay
                        // on cuBLASLt, as do scaled-by-runtime-scalar, accumulating and packed-row matmuls.
                        if (!alpha_input.has_value() && !beta_input.has_value() && stage.matmul->beta == 0.0 &&
                            stage.matmul->packed_row_binding == MatmulPackedRowBinding::None &&
                            !rowPartitionOffsets.has_value() && stage.matmul->compute_dtype == DataType::FP32) {
                            if (const std::optional<BatchedDotPlan> dotPlan =
                                    planBatchedDot(layoutPlan, lhsOperand, rhsOperand, fullOutput, stage.matmul->alpha)) {
                                auto stampedDot = std::make_shared<StampedBatchedDot>(
                                    *dotPlan, lhsOperand, rhsOperand, fullOutput, stream);
                                values[matrixStageOutput.value_id] = fullOutput;
                                producer_stage_by_value_id[matrixStageOutput.value_id] =
                                    static_cast<uint32_t>(stampedStages.size());
                                stampedStages.emplace_back(
                                    stampedDot, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
                                break;
                            }
                        }

                        if (!layoutPlan.grouping.isSingleStridedBatch()) {
                            const std::vector<MatmulBatchGroup> groups = materializeBatchedMatmulGroups(layoutPlan);
                            if (groups.empty()) {
                                throw std::runtime_error("Grouped MATMUL planner returned no execution groups.");
                            }
                            if (stage_flops % groups.size() != 0) {
                                throw std::runtime_error("Grouped MATMUL FLOP accounting does not divide evenly across groups.");
                            }
                            const uint64_t group_flops = stage_flops / groups.size();

                            std::vector<uint32_t> group_stage_indices;
                            group_stage_indices.reserve(groups.size());
                            for (const MatmulBatchGroup& group : groups) {
                                // Each group reads and writes spans of the whole operands, addressed with the group's
                                // own [batch, rows, cols] layout: no view and no copy.
                                std::shared_ptr<StampedMatmul> groupMatmul =
                                    stampMatmul(stage.matmul,
                                                lhsOperand,
                                                rhsOperand,
                                                std::optional<Tensor>(fullOutput),
                                                stream,
                                                alpha_input,
                                                beta_input,
                                                alpha_runtime_name,
                                                beta_runtime_name,
                                                epilogue_aux,
                                                std::nullopt,
                                                rowPartitionOffsets,
                                                packedTailsPreparedExternally,
                                                matmulGroupOperands(lhsOperand, rhsOperand, fullOutput, group));
                                if (!(groupMatmul->getOutputTensor() == fullOutput)) {
                                    throw std::runtime_error("Grouped MATMUL group did not write into the planned output tensor.");
                                }

                                const uint32_t group_stage_idx = static_cast<uint32_t>(stampedStages.size());
                                group_stage_indices.push_back(group_stage_idx);
                                stampedStages.emplace_back(groupMatmul, dependency_stage_indices, group_flops);
                            }

                            const uint32_t barrier_stage_idx = static_cast<uint32_t>(stampedStages.size());
                            stampedStages.emplace_back(StampedExecutionStage::dependencyBarrier(
                                lhsOperand.getPlacement().getDeviceNum(),
                                std::move(group_stage_indices),
                                logical_stage_bytes));

                            values[matrixStageOutput.value_id] = fullOutput;
                            producer_stage_by_value_id[matrixStageOutput.value_id] = barrier_stage_idx;
                            break;
                        }
                    }

                    stampedMatmul = stampMatmul(stage.matmul,
                                                lhsOperand,
                                                rhsOperand,
                                                preallocated,
                                                stream,
                                                alpha_input,
                                                beta_input,
                                                alpha_runtime_name,
                                                beta_runtime_name,
                                                epilogue_aux,
                                                preallocated_bgrad,
                                                rowPartitionOffsets,
                                                packedTailsPreparedExternally);
                } else {
                    if (stageInputs.size() < 3) {
                        throw std::runtime_error("GEMM stage expects at least three inputs.");
                    }
                    Tensor lhsTensor = runtimeInputTensor(stageInputs[0]);
                    Tensor rhsTensor = runtimeInputTensor(stageInputs[1]);
                    Tensor addendTensor = runtimeInputTensor(stageInputs[2]);
                    preparePackedMatmulTails(lhsTensor, rhsTensor);
                    stampedMatmul = stampMatmul(stage.matmul,
                                                lhsTensor,
                                                rhsTensor,
                                                addendTensor,
                                                preallocated,
                                                stream,
                                                alpha_input,
                                                beta_input,
                                                alpha_runtime_name,
                                                beta_runtime_name,
                                                epilogue_aux,
                                                preallocated_bgrad,
                                                rowPartitionOffsets,
                                                packedTailsPreparedExternally);
                }
                Tensor outputTensor = stampedMatmul->getOutputTensor();
                if (outputTensor.getDimensions() != output_dims) {
                    throw std::runtime_error("Stamped matmul/gemm output tensor dimensions are incompatible with the staged output shape.");
                }
                values[matrixStageOutput.value_id] = outputTensor;
                producer_stage_by_value_id[matrixStageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());

                auto retained_aux_it = retained_forward_epilogue_aux_node_by_value_id.find(matrixStageOutput.value_id);
                if (retained_aux_it != retained_forward_epilogue_aux_node_by_value_id.end()) {
                    std::optional<Tensor> auxTensor = stampedMatmul->getEpilogueAuxTensor();
                    if (!auxTensor.has_value() || !stage.matmul->forward_epilogue_aux ||
                        stage.matmul->epilogue != MatmulEpilogue::Gelu) {
                        throw std::runtime_error(
                            "BR4 expected a fused forward GELU matmul auxiliary tensor, but the stamped producer did not provide one.");
                    }
                    auto [existing_it, inserted] =
                        retained_forward_epilogue_aux_values.emplace(retained_aux_it->second, auxTensor.value());
                    if (!inserted && !(existing_it->second == auxTensor.value())) {
                        throw std::runtime_error(
                            "One retained forward GELU auxiliary node resolved to multiple physical tensors.");
                    }
                }

                if (stage.outputs.size() > 1) {
                    std::optional<Tensor> bgradTensor = stampedMatmul->getBiasGradientTensor();
                    if (!bgradTensor.has_value()) {
                        throw std::runtime_error("Matmul stage expected a fused bias-gradient output but none was stamped.");
                    }
                    if (bgradTensor->getDimensions() != bgrad_output_dims) {
                        throw std::runtime_error("Stamped matmul/gemm bias-gradient tensor dimensions are incompatible with the staged output shape.");
                    }
                    values[stage.outputs[1].value_id] = bgradTensor.value();
                    producer_stage_by_value_id[stage.outputs[1].value_id] = static_cast<uint32_t>(stampedStages.size());
                }

                stampedStages.emplace_back(stampedMatmul, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
                break;
            }
            case CompiledExecutionStage::Kind::InPlaceRope: {
                if (!stage.in_place_rope) {
                    throw std::runtime_error("In-place RoPE stage missing compiled payload.");
                }
                if (stageInputs.size() != stage.in_place_rope->tensors.size() || stage.outputs.size() != stage.in_place_rope->tensors.size()) {
                    throw std::runtime_error("In-place RoPE stage input/output count mismatch.");
                }

                std::vector<Tensor> ropeTensors;
                ropeTensors.reserve(stageInputs.size());
                for (size_t i = 0; i < stageInputs.size(); ++i) {
                    Tensor tensor = runtimeInputTensor(stageInputs[i]);
                    if (tensor.getDimensions() != stage.in_place_rope->tensors[i].logical_dims) {
                        tensor.reshape(stage.in_place_rope->tensors[i].logical_dims);
                    }
                    if (tensor.getDataType() != stage.in_place_rope->tensors[i].dtype) {
                        throw std::runtime_error("In-place RoPE tensor dtype mismatch.");
                    }
                    ropeTensors.push_back(tensor);
                }

                auto stampedRope = std::make_shared<StampedInPlaceRope>(stage.in_place_rope, ropeTensors, stream);
                const uint32_t rope_stage_idx = static_cast<uint32_t>(stampedStages.size());
                for (size_t i = 0; i < stage.outputs.size(); ++i) {
                    values[stage.outputs[i].value_id] = stampedRope->outputTensor(i);
                    producer_stage_by_value_id[stage.outputs[i].value_id] = rope_stage_idx;
                }
                stampedStages.emplace_back(stampedRope, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
                break;
            }
            case CompiledExecutionStage::Kind::Attention: {
                if (!stage.attention) {
                    throw std::runtime_error("Attention stage missing compiled payload.");
                }
                const size_t expected_attention_stage_inputs =
                    3 + (stage.attention->use_bias ? 1 : 0) + (stage.attention->use_padding_mask ? 2 : 0) +
                    (stage.attention->use_ragged_offsets ? 2 : 0) + (stage.attention->use_paged_kv_cache ? 2 : 0) +
                    (stage.attention->dropout_probability > 0.0f ? 2 : 0) + (stage.attention->use_fp8_forward_scaling ? 8 : 0);
                if (stageInputs.size() != expected_attention_stage_inputs) {
                    throw std::runtime_error(
                        "Attention stage input count mismatch for q/k/v plus optional bias, optional q/kv sequence lengths, optional "
                        "ragged offsets, optional paged-KV page tables, optional dropout seed/offset, and optional FP8 scale/descale/amax tensors.");
                }
                if (stage.outputs.size() != 1) {
                    throw std::runtime_error("Attention stage expects exactly one output.");
                }
                Tensor qTensor = runtimeInputTensor(stageInputs[0]);
                Tensor kTensor = runtimeInputTensor(stageInputs[1]);
                Tensor vTensor = runtimeInputTensor(stageInputs[2]);
                size_t next_attention_input = 3;
                std::optional<Tensor> biasTensor = std::nullopt;
                if (stage.attention->use_bias) {
                    biasTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
                }
                std::optional<Tensor> seqLenQTensor = std::nullopt;
                std::optional<Tensor> seqLenKvTensor = std::nullopt;
                if (stage.attention->use_padding_mask) {
                    seqLenQTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
                    seqLenKvTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
                }
                std::optional<Tensor> qRaggedOffsetsTensor = std::nullopt;
                std::optional<Tensor> kvRaggedOffsetsTensor = std::nullopt;
                if (stage.attention->use_ragged_offsets) {
                    qRaggedOffsetsTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
                    kvRaggedOffsetsTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
                }
                std::optional<Tensor> pageTableKTensor = std::nullopt;
                std::optional<Tensor> pageTableVTensor = std::nullopt;
                if (stage.attention->use_paged_kv_cache) {
                    pageTableKTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
                    pageTableVTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
                }
                std::optional<Tensor> dropoutSeedTensor = std::nullopt;
                std::optional<Tensor> dropoutOffsetTensor = std::nullopt;
                if (stage.attention->dropout_probability > 0.0f) {
                    dropoutSeedTensor = runtimeInputCudnnScalarTensor(stageInputs[next_attention_input++], "attention dropout seed");
                    dropoutOffsetTensor = runtimeInputCudnnScalarTensor(stageInputs[next_attention_input++], "attention dropout offset");
                }
                std::optional<Tensor> descaleQTensor = std::nullopt;
                std::optional<Tensor> descaleKTensor = std::nullopt;
                std::optional<Tensor> descaleVTensor = std::nullopt;
                std::optional<Tensor> descaleSTensor = std::nullopt;
                std::optional<Tensor> scaleSTensor = std::nullopt;
                std::optional<Tensor> scaleOTensor = std::nullopt;
                std::optional<Tensor> amaxSTensor = std::nullopt;
                std::optional<Tensor> amaxOTensor = std::nullopt;
                if (stage.attention->use_fp8_forward_scaling) {
                    descaleQTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
                    descaleKTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
                    descaleVTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
                    descaleSTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
                    scaleSTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
                    scaleOTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
                    amaxSTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
                    amaxOTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
                }
                const CompiledStageOutput& stageOutput = stage.outputs[0];
                const std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
                auto preallocated_it = preallocated_final_outputs_by_name.find(stageOutput.name);
                std::optional<Tensor> preallocated = std::nullopt;
                if (preallocated_it != preallocated_final_outputs_by_name.end()) {
                    preallocated = preallocated_it->second;
                }
                std::shared_ptr<AttentionForwardState> forwardState = std::make_shared<AttentionForwardState>();
                std::shared_ptr<StampedAttention> stampedAttention = stampAttention(stage.attention,
                                                                                    qTensor,
                                                                                    kTensor,
                                                                                    vTensor,
                                                                                    biasTensor,
                                                                                    seqLenQTensor,
                                                                                    seqLenKvTensor,
                                                                                    qRaggedOffsetsTensor,
                                                                                    kvRaggedOffsetsTensor,
                                                                                    pageTableKTensor,
                                                                                    pageTableVTensor,
                                                                                    dropoutSeedTensor,
                                                                                    dropoutOffsetTensor,
                                                                                    descaleQTensor,
                                                                                    descaleKTensor,
                                                                                    descaleVTensor,
                                                                                    descaleSTensor,
                                                                                    scaleSTensor,
                                                                                    scaleOTensor,
                                                                                    amaxSTensor,
                                                                                    amaxOTensor,
                                                                                    preallocated,
                                                                                    stream,
                                                                                    forwardState);
                Tensor outputTensor = stampedAttention->getOutputTensor();
                if (outputTensor.getDimensions() != output_dims) {
                    throw std::runtime_error("Stamped attention output tensor dimensions are incompatible with the staged output shape.");
                }
                values[stageOutput.value_id] = outputTensor;
                const uint32_t attention_stage_idx = static_cast<uint32_t>(stampedStages.size());
                producer_stage_by_value_id[stageOutput.value_id] = attention_stage_idx;
                attention_forward_state_by_stage_idx[attention_stage_idx] = std::move(forwardState);
                stampedStages.emplace_back(stampedAttention, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
                break;
            }
            case CompiledExecutionStage::Kind::AttentionBackward: {
                if (!stage.attention_backward) {
                    throw std::runtime_error("Attention-backward stage missing compiled payload.");
                }
                const size_t expected_attention_backward_stage_inputs =
                    4 + (stage.attention_backward && stage.attention_backward->use_bias ? 1 : 0) +
                    (stage.attention_backward && stage.attention_backward->use_padding_mask ? 2 : 0) +
                    (stage.attention_backward && stage.attention_backward->use_ragged_offsets ? 2 : 0) +
                    (stage.attention_backward && stage.attention_backward->dropout_probability > 0.0f ? 2 : 0);
                if (stageInputs.size() != expected_attention_backward_stage_inputs) {
                    throw std::runtime_error(
                        "Attention-backward stage input count mismatch for q/k/v/dO plus optional bias, optional q/kv sequence lengths, "
                        "optional ragged offsets, and optional dropout seed/offset.");
                }
                Tensor qTensor = runtimeInputTensor(stageInputs[0]);
                Tensor kTensor = runtimeInputTensor(stageInputs[1]);
                Tensor vTensor = runtimeInputTensor(stageInputs[2]);
                Tensor dOTensor = runtimeInputTensor(stageInputs[3]);
                size_t next_attention_backward_input = 4;
                std::optional<Tensor> biasTensor = std::nullopt;
                if (stage.attention_backward && stage.attention_backward->use_bias) {
                    biasTensor = runtimeInputTensor(stageInputs[next_attention_backward_input++]);
                }
                std::optional<Tensor> seqLenQTensor = std::nullopt;
                std::optional<Tensor> seqLenKvTensor = std::nullopt;
                if (stage.attention_backward && stage.attention_backward->use_padding_mask) {
                    seqLenQTensor = runtimeInputTensor(stageInputs[next_attention_backward_input++]);
                    seqLenKvTensor = runtimeInputTensor(stageInputs[next_attention_backward_input++]);
                }
                std::optional<Tensor> qRaggedOffsetsTensor = std::nullopt;
                std::optional<Tensor> kvRaggedOffsetsTensor = std::nullopt;
                if (stage.attention_backward && stage.attention_backward->use_ragged_offsets) {
                    qRaggedOffsetsTensor = runtimeInputTensor(stageInputs[next_attention_backward_input++]);
                    kvRaggedOffsetsTensor = runtimeInputTensor(stageInputs[next_attention_backward_input++]);
                }
                std::optional<Tensor> dropoutSeedTensor = std::nullopt;
                std::optional<Tensor> dropoutOffsetTensor = std::nullopt;
                if (stage.attention_backward && stage.attention_backward->dropout_probability > 0.0f) {
                    dropoutSeedTensor =
                        runtimeInputCudnnScalarTensor(stageInputs[next_attention_backward_input++], "attention-backward dropout seed");
                    dropoutOffsetTensor =
                        runtimeInputCudnnScalarTensor(stageInputs[next_attention_backward_input++], "attention-backward dropout offset");
                }

                std::vector<std::optional<Tensor>> preallocated(4, std::nullopt);
                for (size_t i = 0; i < stage.outputs.size(); ++i) {
                    if (stage.outputs[i].local_node_idx >= stage.expr.nodes.size()) {
                        throw std::runtime_error("Attention-backward stage output node index out of range while stamping.");
                    }
                    const ExprOp out_op = stage.expr.nodes[stage.outputs[i].local_node_idx].op;
                    size_t slot = out_op == ExprOp::ATTENTION_BACKWARD_Q      ? 0
                                  : out_op == ExprOp::ATTENTION_BACKWARD_K    ? 1
                                  : out_op == ExprOp::ATTENTION_BACKWARD_V    ? 2
                                  : out_op == ExprOp::ATTENTION_BACKWARD_BIAS ? 3
                                                                              : 4;
                    if (slot >= 4) {
                        throw std::runtime_error("Attention-backward stage output op is invalid while stamping.");
                    }
                    auto preallocated_it = preallocated_final_outputs_by_name.find(stage.outputs[i].name);
                    if (preallocated_it != preallocated_final_outputs_by_name.end()) {
                        preallocated[slot] = preallocated_it->second;
                    }
                }

                std::shared_ptr<AttentionForwardState> savedForwardState = nullptr;
                for (const auto& [candidate_stage_idx, candidate_state] : attention_forward_state_by_stage_idx) {
                    if (!candidate_state || !stageDependsOn(dependency_stage_indices, candidate_stage_idx)) {
                        continue;
                    }
                    const StampedExecutionStage& candidate_stage = stampedStages.at(candidate_stage_idx);
                    if (candidate_stage.kind != StampedExecutionStage::Kind::Attention || !candidate_stage.attention) {
                        continue;
                    }
                    if (candidate_stage.attention->canProvideForwardStateFor(*stage.attention_backward,
                                                                             qTensor,
                                                                             kTensor,
                                                                             vTensor,
                                                                             biasTensor,
                                                                             seqLenQTensor,
                                                                             seqLenKvTensor,
                                                                             qRaggedOffsetsTensor,
                                                                             kvRaggedOffsetsTensor,
                                                                             dropoutSeedTensor,
                                                                             dropoutOffsetTensor,
                                                                             dOTensor)) {
                        candidate_stage.attention->retainForwardStateForBackward();
                        savedForwardState = candidate_stage.attention->getForwardState();
                        break;
                    }
                }

                if (savedForwardState == nullptr && !allow_unlinked_backward_for_cross_plan_linking) {
                    throw std::runtime_error(
                        "Standalone Attention backward stamping is unsupported. Attention backward must be stamped "
                        "with its matching forward in the same execution plan so it can consume the real forward's "
                        "retained output/statistics.");
                }

                std::shared_ptr<StampedAttentionBackward> stampedAttentionBackward = stampAttentionBackward(stage.attention_backward,
                                                                                                            qTensor,
                                                                                                            kTensor,
                                                                                                            vTensor,
                                                                                                            biasTensor,
                                                                                                            seqLenQTensor,
                                                                                                            seqLenKvTensor,
                                                                                                            qRaggedOffsetsTensor,
                                                                                                            kvRaggedOffsetsTensor,
                                                                                                            dropoutSeedTensor,
                                                                                                            dropoutOffsetTensor,
                                                                                                            dOTensor,
                                                                                                            preallocated,
                                                                                                            stream,
                                                                                                            savedForwardState);
                const std::vector<Tensor>& outputTensors = stampedAttentionBackward->getOutputTensors();
                const size_t expected_attention_backward_outputs = stage.attention_backward->use_bias ? 4 : 3;
                if (outputTensors.size() != expected_attention_backward_outputs) {
                    throw std::runtime_error("Stamped attention-backward exposed an unexpected number of output tensors.");
                }
                for (size_t i = 0; i < stage.outputs.size(); ++i) {
                    const ExprOp out_op = stage.expr.nodes[stage.outputs[i].local_node_idx].op;
                    size_t slot = out_op == ExprOp::ATTENTION_BACKWARD_Q      ? 0
                                  : out_op == ExprOp::ATTENTION_BACKWARD_K    ? 1
                                  : out_op == ExprOp::ATTENTION_BACKWARD_V    ? 2
                                  : out_op == ExprOp::ATTENTION_BACKWARD_BIAS ? 3
                                                                              : 4;
                    if (slot >= outputTensors.size()) {
                        throw std::runtime_error("Attention-backward stage output op is invalid while wiring outputs.");
                    }
                    const std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, i, stageInputs);
                    if (outputTensors.at(slot).getDimensions() != output_dims) {
                        throw std::runtime_error("Stamped attention-backward output tensor dimensions are incompatible with staged shape.");
                    }
                    values[stage.outputs[i].value_id] = outputTensors.at(slot);
                    producer_stage_by_value_id[stage.outputs[i].value_id] = static_cast<uint32_t>(stampedStages.size());
                }
                stampedStages.emplace_back(stampedAttentionBackward, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
                break;
            }
            case CompiledExecutionStage::Kind::Convolution: {
                if (!stage.convolution) {
                    throw std::runtime_error("Convolution stage missing compiled payload.");
                }
                if (stageInputs.size() != 2) {
                    throw std::runtime_error("Convolution stage expects exactly two inputs.");
                }
                if (stage.outputs.size() != 1) {
                    throw std::runtime_error("Convolution stage expects exactly one output.");
                }
                Tensor inputTensor = runtimeInputTensor(stageInputs[0]);
                Tensor filterTensor = runtimeInputTensor(stageInputs[1]);
                const CompiledStageOutput& stageOutput = stage.outputs[0];
                const std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
                auto preallocated_it = preallocated_final_outputs_by_name.find(stageOutput.name);
                std::optional<Tensor> preallocated = std::nullopt;
                if (preallocated_it != preallocated_final_outputs_by_name.end()) {
                    preallocated = preallocated_it->second;
                }
                std::shared_ptr<StampedConvolution> stampedConvolution =
                    stampConvolution(stage.convolution, inputTensor, filterTensor, preallocated, stream);
                Tensor outputTensor = stampedConvolution->getOutputTensor();
                if (outputTensor.getDimensions() != output_dims) {
                    throw std::runtime_error("Stamped convolution output tensor dimensions are incompatible with the staged output shape.");
                }
                values[stageOutput.value_id] = outputTensor;
                producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
                stampedStages.emplace_back(stampedConvolution, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
                break;
            }
            case CompiledExecutionStage::Kind::ConvolutionBackward: {
                if (!stage.convolution_backward) {
                    throw std::runtime_error("Convolution-backward stage missing compiled payload.");
                }
                if (stageInputs.size() != 2) {
                    throw std::runtime_error("Convolution-backward stage expects exactly two inputs.");
                }
                if (stage.outputs.size() != 1) {
                    throw std::runtime_error("Convolution-backward stage expects exactly one output.");
                }
                Tensor inputTensor = runtimeInputTensor(stageInputs[0]);
                Tensor gradOutputTensor = runtimeInputTensor(stageInputs[1]);
                const CompiledStageOutput& stageOutput = stage.outputs[0];
                const std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
                auto preallocated_it = preallocated_final_outputs_by_name.find(stageOutput.name);
                std::optional<Tensor> preallocated = std::nullopt;
                if (preallocated_it != preallocated_final_outputs_by_name.end()) {
                    preallocated = preallocated_it->second;
                }
                std::shared_ptr<StampedConvolutionBackward> stampedConvolutionBackward =
                    stampConvolutionBackward(stage.convolution_backward, inputTensor, gradOutputTensor, preallocated, stream);
                Tensor outputTensor = stampedConvolutionBackward->getOutputTensor();
                if (outputTensor.getDimensions() != output_dims) {
                    throw std::runtime_error(
                        "Stamped convolution-backward output tensor dimensions are incompatible with the staged output shape.");
                }
                values[stageOutput.value_id] = outputTensor;
                producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
                stampedStages.emplace_back(stampedConvolutionBackward, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
                break;
            }
            case CompiledExecutionStage::Kind::ReduceMinMaxBackward: {
                if (!stage.reduce_minmax_backward) {
                    throw std::runtime_error("Reduce-min/max-backward stage missing compiled payload.");
                }
                const size_t expected_inputs = stage.reduce_minmax_backward->segmented_by_offsets ? 3 : 2;
                if (stageInputs.size() != expected_inputs) {
                    throw std::runtime_error(
                        "Reduce-min/max-backward stage expects input, grad, and optional offsets inputs.");
                }
                const StridedSpan inputSpan = runtimeInputStridedSpan(stageInputs[0]);
                Tensor gradOutputTensor = runtimeInputTensor(stageInputs[1]);
                std::optional<Tensor> offsetsTensor = std::nullopt;
                if (stage.reduce_minmax_backward->segmented_by_offsets) {
                    offsetsTensor = runtimeInputTensor(stageInputs[2]);
                }
                if (stage.outputs.size() != 1) {
                    throw std::runtime_error("Reduce-min/max-backward stage expects exactly one output.");
                }
                const CompiledStageOutput& stageOutput = stage.outputs[0];
                const std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
                auto preallocated_it = preallocated_final_outputs_by_name.find(stageOutput.name);
                Tensor outputTensor;
                if (preallocated_it != preallocated_final_outputs_by_name.end()) {
                    outputTensor = preallocated_it->second;
                } else {
                    TensorDescriptor outputDescriptor(stage.reduce_minmax_backward->output_dtype, output_dims);
                    outputTensor = Tensor(inputSpan.getPlacement(), outputDescriptor);
                }
                std::shared_ptr<StampedReduceMinMaxBackward> stampedReduceMinMaxBackward =
                    stampReduceMinMaxBackward(
                        stage.reduce_minmax_backward, inputSpan, gradOutputTensor, offsetsTensor, outputTensor, stream);
                values[stageOutput.value_id] = outputTensor;
                producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
                stampedStages.emplace_back(stampedReduceMinMaxBackward, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
                break;
            }
            case CompiledExecutionStage::Kind::ScanMinMaxBackward: {
                if (!stage.scan_minmax_backward) {
                    throw std::runtime_error("Scan-min/max-backward stage missing compiled payload.");
                }
                const size_t expected_inputs = stage.scan_minmax_backward->segmented_by_offsets ? 3 : 2;
                if (stageInputs.size() != expected_inputs) {
                    throw std::runtime_error("Scan-min/max-backward stage expects input, grad, and optional offsets inputs.");
                }
                if (stage.outputs.size() != 1) {
                    throw std::runtime_error("Scan-min/max-backward stage expects exactly one output.");
                }
                Tensor inputTensor = runtimeInputTensor(stageInputs[0]);
                Tensor gradOutputTensor = runtimeInputTensor(stageInputs[1]);
                std::optional<Tensor> offsetsTensor = std::nullopt;
                if (stage.scan_minmax_backward->segmented_by_offsets) {
                    offsetsTensor = runtimeInputTensor(stageInputs[2]);
                }
                const CompiledStageOutput& stageOutput = stage.outputs[0];
                const std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
                auto preallocated_it = preallocated_final_outputs_by_name.find(stageOutput.name);
                Tensor outputTensor;
                if (preallocated_it != preallocated_final_outputs_by_name.end()) {
                    outputTensor = preallocated_it->second;
                } else {
                    TensorDescriptor outputDescriptor(stage.scan_minmax_backward->output_dtype, output_dims);
                    outputTensor = Tensor(inputTensor.getPlacement(), outputDescriptor);
                }
                std::shared_ptr<StampedScanMinMaxBackward> stampedScanMinMaxBackward =
                    stampScanMinMaxBackward(stage.scan_minmax_backward, inputTensor, gradOutputTensor, offsetsTensor, outputTensor, stream);
                values[stageOutput.value_id] = outputTensor;
                producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
                stampedStages.emplace_back(stampedScanMinMaxBackward, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
                break;
            }
        }

        const uint32_t stamped_stage_end = static_cast<uint32_t>(stampedStages.size());
#ifdef THOR_DEBUG
        for (uint32_t stamped_stage_idx = stamped_stage_begin; stamped_stage_idx < stamped_stage_end; ++stamped_stage_idx) {
            stampedStages[stamped_stage_idx].execution_provenance = stage.execution_provenance;
        }
#endif
        if (!aliased_preallocated_tensor_ids.empty()) {
            while (external_read_tensor_ids_by_stage.size() < stampedStages.size()) {
                external_read_tensor_ids_by_stage.emplace_back();
                preallocated_write_tensor_ids_by_stage.emplace_back();
            }
            for (uint32_t stamped_stage_idx = stamped_stage_begin; stamped_stage_idx < stamped_stage_end; ++stamped_stage_idx) {
                for (uint64_t tensor_id : external_read_tensor_ids) {
                    appendUniqueTensorId(external_read_tensor_ids_by_stage[stamped_stage_idx], tensor_id);
                }
            }

            for (const CompiledStageOutput& stage_output : stage.outputs) {
                std::optional<Tensor> destination = preallocatedDestinationForStageOutput(stage_output);
                if (!destination.has_value() || !aliased_preallocated_tensor_ids.contains(destination->getTensorId())) {
                    continue;
                }
                auto value_it = values.find(stage_output.value_id);
                auto producer_it = producer_stage_by_value_id.find(stage_output.value_id);
                if (value_it == values.end() || producer_it == producer_stage_by_value_id.end()) {
                    continue;
                }
                std::optional<uint64_t> produced_tensor_id = runtimeInputTensorId(value_it->second);
                if (!produced_tensor_id.has_value() || produced_tensor_id.value() != destination->getTensorId()) {
                    continue;
                }
                const uint32_t writer_stage_idx = producer_it->second;
                if (writer_stage_idx >= preallocated_write_tensor_ids_by_stage.size()) {
                    throw std::runtime_error("Preallocated Expression output writer stage index is out of range.");
                }
                appendUniqueTensorId(preallocated_write_tensor_ids_by_stage[writer_stage_idx], destination->getTensorId());
            }
        }

        applyAvailableValueAliases(compiled_outputs->value_aliases, values, &producer_stage_by_value_id);
    }

    // A retained padded region is exited only when a public logical output
    // requires packed storage. Alias outputs recursively materialize their
    // retained source once and then reuse the normal alias machinery.
    for (const CompiledStageOutput& final_output : compiled_outputs->final_outputs) {
        ensurePackedValue(final_output.value_id);
    }
    applyAvailableValueAliases(compiled_outputs->value_aliases, values, &producer_stage_by_value_id);

    bool added_storage_anti_dependency = false;
    if (!aliased_preallocated_tensor_ids.empty()) {
        if (external_read_tensor_ids_by_stage.size() != stampedStages.size() ||
            preallocated_write_tensor_ids_by_stage.size() != stampedStages.size()) {
            throw std::runtime_error("Expression storage-hazard metadata does not match the stamped stage count.");
        }

        std::unordered_map<uint64_t, std::vector<uint32_t>> external_readers_by_tensor_id;
        for (uint32_t stage_idx = 0; stage_idx < external_read_tensor_ids_by_stage.size(); ++stage_idx) {
            for (uint64_t tensor_id : external_read_tensor_ids_by_stage[stage_idx]) {
                external_readers_by_tensor_id[tensor_id].push_back(stage_idx);
            }
        }

        auto addUniqueDependency = [](std::vector<uint32_t>& dependencies, uint32_t stage_idx) {
            if (std::find(dependencies.begin(), dependencies.end(), stage_idx) != dependencies.end()) {
                return false;
            }
            dependencies.push_back(stage_idx);
            return true;
        };

        for (uint32_t writer_stage_idx = 0; writer_stage_idx < preallocated_write_tensor_ids_by_stage.size(); ++writer_stage_idx) {
            for (uint64_t tensor_id : preallocated_write_tensor_ids_by_stage[writer_stage_idx]) {
                auto readers_it = external_readers_by_tensor_id.find(tensor_id);
                if (readers_it == external_readers_by_tensor_id.end()) {
                    continue;
                }
                for (uint32_t reader_stage_idx : readers_it->second) {
                    if (reader_stage_idx != writer_stage_idx) {
                        added_storage_anti_dependency |=
                            addUniqueDependency(stampedStages[writer_stage_idx].dependency_stage_indices, reader_stage_idx);
                    }
                }
            }
        }
    }

    // Anti-dependencies can point from an earlier stamped writer to a later independent reader in the compiler's
    // original emission order. Re-establish a stable topological order after adding them so runOn() retains its simple
    // forward-submission invariant. Existing dataflow edges and the new storage-lifetime edges are both preserved.
    if (added_storage_anti_dependency) {
        const uint32_t stage_count = static_cast<uint32_t>(stampedStages.size());
        std::vector<std::vector<uint32_t>> children(stage_count);
        std::vector<uint32_t> indegree(stage_count, 0);
        for (uint32_t stage_idx = 0; stage_idx < stage_count; ++stage_idx) {
            std::vector<uint32_t>& dependencies = stampedStages[stage_idx].dependency_stage_indices;
            std::sort(dependencies.begin(), dependencies.end());
            dependencies.erase(std::unique(dependencies.begin(), dependencies.end()), dependencies.end());
            for (uint32_t dependency_stage_idx : dependencies) {
                if (dependency_stage_idx >= stage_count || dependency_stage_idx == stage_idx) {
                    throw std::runtime_error("Expression storage anti-dependency referenced an invalid stamped stage.");
                }
                children[dependency_stage_idx].push_back(stage_idx);
                ++indegree[stage_idx];
            }
        }

        std::priority_queue<uint32_t, std::vector<uint32_t>, std::greater<uint32_t>> ready;
        for (uint32_t stage_idx = 0; stage_idx < stage_count; ++stage_idx) {
            if (indegree[stage_idx] == 0) {
                ready.push(stage_idx);
            }
        }

        std::vector<uint32_t> topological_order;
        topological_order.reserve(stage_count);
        while (!ready.empty()) {
            const uint32_t stage_idx = ready.top();
            ready.pop();
            topological_order.push_back(stage_idx);
            for (uint32_t child_idx : children[stage_idx]) {
                if (--indegree[child_idx] == 0) {
                    ready.push(child_idx);
                }
            }
        }
        if (topological_order.size() != stage_count) {
            throw std::runtime_error(
                "A caller-provided Expression output aliases an input whose old value remains live across a dependent write; "
                "the requested in-place output cannot preserve Expression value semantics.");
        }

        bool already_topological = true;
        for (uint32_t new_idx = 0; new_idx < stage_count; ++new_idx) {
            if (topological_order[new_idx] != new_idx) {
                already_topological = false;
                break;
            }
        }
        if (!already_topological) {
            std::vector<uint32_t> new_index_by_old(stage_count);
            for (uint32_t new_idx = 0; new_idx < stage_count; ++new_idx) {
                new_index_by_old[topological_order[new_idx]] = new_idx;
            }

            std::vector<StampedExecutionStage> reordered_stages;
            reordered_stages.reserve(stage_count);
            for (uint32_t old_idx : topological_order) {
                reordered_stages.push_back(stampedStages[old_idx]);
            }
            for (StampedExecutionStage& reordered_stage : reordered_stages) {
                for (uint32_t& dependency_stage_idx : reordered_stage.dependency_stage_indices) {
                    dependency_stage_idx = new_index_by_old[dependency_stage_idx];
                }
                std::sort(reordered_stage.dependency_stage_indices.begin(), reordered_stage.dependency_stage_indices.end());
            }
            stampedStages = std::move(reordered_stages);
        }
    }

    struct ResolvedFinalOutput {
        std::string name;
        Tensor produced;
        Tensor result;
        bool caller_preallocated = false;
        bool require_distinct_storage = false;
    };

    std::unordered_map<std::string, OutputMaterializationContract> output_materialization_by_name;
    output_materialization_by_name.reserve(outputs_template.outputs.size());
    for (const NamedOutput& output : outputs_template.outputs) {
        output_materialization_by_name.emplace(output.name, output.materialization);
    }

    std::unordered_set<uint32_t> requested_retained_forward_nodes(retained_forward_value_node_indices.begin(),
                                                                 retained_forward_value_node_indices.end());
    std::unordered_map<std::string, uint32_t> retained_forward_node_by_hidden_output_name;
    retained_forward_node_by_hidden_output_name.reserve(retained_forward_value_node_indices.size());
    for (uint32_t logical_node_index : retained_forward_value_node_indices) {
        retained_forward_node_by_hidden_output_name.emplace(retainedForwardOutputName(logical_node_index), logical_node_index);
    }
    std::unordered_map<std::string, uint32_t> retained_forward_node_by_public_output_name;
    retained_forward_node_by_public_output_name.reserve(outputs_template.outputs.size());
    for (const NamedOutput& output : outputs_template.outputs) {
        if (requested_retained_forward_nodes.contains(output.node_idx)) {
            retained_forward_node_by_public_output_name.emplace(output.name, output.node_idx);
        }
    }
    std::unordered_map<uint32_t, Tensor> retained_forward_values;
    retained_forward_values.reserve(retained_forward_value_node_indices.size());

    std::vector<StampedOutputMaterialization> outputMaterializations;
    outputMaterializations.reserve(compiled_outputs->final_outputs.size() * 2);
    std::vector<ResolvedFinalOutput> resolvedFinalOutputs;
    resolvedFinalOutputs.reserve(compiled_outputs->final_outputs.size());

    for (const CompiledStageOutput& final_output : compiled_outputs->final_outputs) {
        auto it = values.find(final_output.value_id);
        if (it == values.end()) {
            throw std::runtime_error("Missing final output tensor for output: " + final_output.name);
        }

        // A span (a strided view of another value) is never handed out: its value is copied into a dense tensor, the
        // caller's preallocated destination when there is one, after the stages run.
        Tensor produced;
        bool produced_by_copy = false;
        if (const StridedSpan* span = std::get_if<StridedSpan>(&it->second)) {
            auto destinationIt = preallocated_outputs.find(final_output.name);
            const bool to_caller_destination = destinationIt != preallocated_outputs.end() &&
                                               !retained_forward_node_by_hidden_output_name.contains(final_output.name);
            if (to_caller_destination && (destinationIt->second.getDescriptor() != span->getDescriptor() ||
                                          destinationIt->second.getPlacement() != span->getPlacement())) {
                throw std::runtime_error("Preallocated final output descriptor or placement does not match expression output for '" +
                                         final_output.name + "'. Produced " + span->getDescriptor().toString() +
                                         ", destination " + destinationIt->second.getDescriptor().toString() + ".");
            }
            produced = to_caller_destination ? destinationIt->second : Tensor(span->getPlacement(), span->getDescriptor());
            outputMaterializations.push_back(StampedOutputMaterialization{*span, produced});
            produced_by_copy = true;
        } else {
            produced = runtimeInputTensor(it->second);
        }
        auto hidden_retained_it = retained_forward_node_by_hidden_output_name.find(final_output.name);
        if (hidden_retained_it != retained_forward_node_by_hidden_output_name.end()) {
            auto [existing_it, inserted] = retained_forward_values.emplace(hidden_retained_it->second, produced);
            if (!inserted && !(existing_it->second == produced)) {
                throw std::runtime_error("One retained forward node resolved to multiple physical tensors.");
            }
            continue;
        }

        auto public_retained_it = retained_forward_node_by_public_output_name.find(final_output.name);
        if (public_retained_it != retained_forward_node_by_public_output_name.end()) {
            // Two public aliases of one logical value may legitimately materialize to
            // distinct destinations. Keep the first logical producer rather than making
            // backward depend on a public storage/materialization choice.
            retained_forward_values.emplace(public_retained_it->second, produced);
        }

        auto contract_it = output_materialization_by_name.find(final_output.name);
        if (contract_it == output_materialization_by_name.end()) {
            throw std::runtime_error("Missing output materialization contract for output: " + final_output.name);
        }
        const OutputMaterializationContract& contract = contract_it->second;

        ResolvedFinalOutput resolved{
            .name = final_output.name,
            .produced = produced,
            .result = produced,
            .require_distinct_storage = contract.require_distinct_storage,
        };

        auto destinationIt = preallocated_outputs.find(final_output.name);
        if (destinationIt != preallocated_outputs.end()) {
            const Tensor& destination = destinationIt->second;
            resolved.caller_preallocated = true;
            if (produced != destination) {
                if (produced.getDescriptor() != destination.getDescriptor()) {
                    throw std::runtime_error("Preallocated final output descriptor does not match expression output for '" +
                                             final_output.name + "'. Produced " + produced.getDescriptor().toString() +
                                             ", destination " + destination.getDescriptor().toString() + ".");
                }
                if (produced.getPlacement() != destination.getPlacement()) {
                    throw std::runtime_error("Preallocated final output placement does not match expression output for '" +
                                             final_output.name + "'.");
                }
                const bool alreadyAliasesDestination =
                    produced.getMemPtr<void>() == destination.getMemPtr<void>() &&
                    produced.getStridesElements() == destination.getStridesElements();
                if (!alreadyAliasesDestination) {
                    outputMaterializations.push_back(StampedOutputMaterialization{produced, destination});
                }
                resolved.result = destination;
            }
        } else if (contract.require_distinct_storage && !produced_by_copy) {
            // Distinct output ownership is a stamping/materialization concern. Allocate the
            // public destination now and copy the logical value after execution; do not add
            // a fake mathematical node merely to obtain another tensor allocation. (A span's copy already has storage
            // of its own.)
            Tensor destination(produced.getPlacement(), produced.getDescriptor());
            outputMaterializations.push_back(StampedOutputMaterialization{produced, destination});
            resolved.result = destination;
        }

        resolvedFinalOutputs.push_back(std::move(resolved));
    }

    // A caller-preallocated distinct output may also have become the direct producer
    // destination for another, non-preallocated output of the same logical value. Move
    // those other public outputs to their own stamped destinations. If two caller-provided
    // outputs intentionally name the same allocation, however, the distinct-storage
    // contract cannot be satisfied and must fail loudly.
    for (size_t i = 0; i < resolvedFinalOutputs.size(); ++i) {
        ResolvedFinalOutput& distinct = resolvedFinalOutputs[i];
        if (!distinct.require_distinct_storage) {
            continue;
        }
        for (size_t j = 0; j < resolvedFinalOutputs.size(); ++j) {
            if (i == j) {
                continue;
            }
            ResolvedFinalOutput& other = resolvedFinalOutputs[j];
            if (distinct.result.getTensorId() != other.result.getTensorId()) {
                continue;
            }
            if (other.caller_preallocated) {
                throw std::runtime_error(
                    "Output '" + distinct.name +
                    "' requires distinct storage, but caller-preallocated output '" + other.name +
                    "' aliases the same tensor allocation.");
            }

            Tensor destination(other.produced.getPlacement(), other.produced.getDescriptor());
            outputMaterializations.push_back(StampedOutputMaterialization{other.produced, destination});
            other.result = destination;
        }
    }

    std::unordered_map<std::string, Tensor> finalOutputsByName;
    finalOutputsByName.reserve(resolvedFinalOutputs.size());
    for (ResolvedFinalOutput& resolved : resolvedFinalOutputs) {
        finalOutputsByName.emplace(std::move(resolved.name), std::move(resolved.result));
    }

    if (retained_forward_values.size() != retained_forward_value_node_indices.size()) {
        throw std::runtime_error("Forward stamping did not materialize every requested retained forward value.");
    }
    if (retained_forward_epilogue_aux_values.size() != retained_forward_epilogue_aux_node_indices.size()) {
        throw std::runtime_error(
            "Forward stamping did not capture every requested retained forward GELU epilogue auxiliary value.");
    }

    if (plan_temporary_arena != nullptr) {
        // A temporary is overwritten by the next plan on the stream, so nothing the plan hands out may live there.
        auto requireOutsideArena = [&](const Tensor& tensor, const std::string& what) {
            if (tensor.isInitialized() && plan_temporary_arena->contains(tensor.getMemPtr<void>())) {
                throw std::runtime_error("FusedEquation stamping placed " + what +
                                         " in its stream's plan-temporary arena, where the next plan overwrites it.");
            }
        };
        for (const auto& [name, tensor] : finalOutputsByName) {
            requireOutsideArena(tensor, "output '" + name + "'");
        }
        for (const auto& [node, tensor] : retained_forward_values) {
            requireOutsideArena(tensor, "retained forward value of node " + std::to_string(node));
        }
        for (const auto& [node, tensor] : retained_forward_epilogue_aux_values) {
            requireOutsideArena(tensor, "retained GELU epilogue auxiliary value of node " + std::to_string(node));
        }
    }

    return StampedExecutionPlan(std::move(stampedStages),
                                std::move(finalOutputsByName),
                                stream,
                                std::move(outputMaterializations),
                                std::move(retained_forward_values),
                                std::move(retained_forward_epilogue_aux_values),
                                plan_temporary_arena != nullptr);
}

void FusedEquation::run(const Tensor& input, Tensor& output, Stream& stream) const {
    if (requiresForwardExecutionForBackward()) {
        throwStandaloneBackwardRequiresForwardExecution();
    }
    if (externalRootInputCount(root_inputs, backward_config) != 1) {
        throw std::runtime_error("FusedEquation::run was only passed a single input, but this equation requires " +
                                 std::to_string(externalRootInputCount(root_inputs, backward_config)) +
                                 " inputs. "
                                 "Pass a dict of name -> PhysicalTensor of inputs to run it.");
    }

    const std::string& output_name = outputs_template.outputs[0].name;
    std::unordered_map<std::string, Tensor> input_map = {{root_inputs[0].name, input}};
    std::unordered_map<std::string, Tensor> output_map = {{output_name, output}};

    run(input_map, output_map, stream);
}

void FusedEquation::run(const std::unordered_map<std::string, Tensor>& inputs, Tensor& output, Stream& stream) const {
    if (requiresForwardExecutionForBackward()) {
        throwStandaloneBackwardRequiresForwardExecution();
    }
    static const std::unordered_map<std::string, float> empty_scalar_inputs;
    run(inputs, empty_scalar_inputs, output, stream);
}

void FusedEquation::run(const std::unordered_map<std::string, Tensor>& inputs,
                        const std::unordered_map<std::string, float>& scalar_inputs,
                        Tensor& output,
                        Stream& stream) const {
    if (requiresForwardExecutionForBackward()) {
        throwStandaloneBackwardRequiresForwardExecution();
    }
    if (outputs_template.outputs.size() != 1) {
        throw std::runtime_error(
            "FusedEquation::run was only passed a single output, but this equation has multiple named outputs. "
            "Pass a dict of name -> PhysicalTensor of outputs to run it.");
    }

    const std::string& output_name = outputs_template.outputs[0].name;
    std::unordered_map<std::string, Tensor> output_map = {{output_name, output}};
    run(inputs, scalar_inputs, output_map, stream);
}

void FusedEquation::run(const Tensor& input, std::unordered_map<std::string, Tensor>& outputs, Stream& stream) const {
    if (requiresForwardExecutionForBackward()) {
        throwStandaloneBackwardRequiresForwardExecution();
    }
    if (externalRootInputCount(root_inputs, backward_config) != 1) {
        throw std::runtime_error("FusedEquation::run was only passed a single input, but this equation requires " +
                                 std::to_string(externalRootInputCount(root_inputs, backward_config)) +
                                 " inputs. "
                                 "Pass a dict of name -> PhysicalTensor of inputs to run it.");
    }

    const std::string& input_name = root_inputs[0].name;
    std::unordered_map<std::string, Tensor> input_map = {{input_name, input}};

    run(input_map, outputs, stream);
}

void FusedEquation::run(const std::unordered_map<std::string, Tensor>& inputs,
                        std::unordered_map<std::string, Tensor>& outputs,
                        Stream& stream) const {
    if (requiresForwardExecutionForBackward()) {
        throwStandaloneBackwardRequiresForwardExecution();
    }
    static const std::unordered_map<std::string, float> empty_scalar_inputs;
    run(inputs, empty_scalar_inputs, outputs, stream);
}

void FusedEquation::run(const std::unordered_map<std::string, Tensor>& inputs,
                        const std::unordered_map<std::string, float>& scalar_inputs,
                        std::unordered_map<std::string, Tensor>& outputs,
                        Stream& stream) const {
    if (requiresForwardExecutionForBackward()) {
        throwStandaloneBackwardRequiresForwardExecution();
    }
    const std::unordered_map<uint32_t, RuntimeInputValue> root_values = bindRootInputs(inputs, scalar_inputs, {}, &outputs);
    const std::shared_ptr<PreparedConvenienceRunPlan> prepared_plan = prepareConvenienceRunPlan(root_values);
    const std::shared_ptr<CompiledOutputs>& compiled_outputs = prepared_plan->compiled_outputs;
    std::unordered_map<uint32_t, RuntimeInputValue> available_values = root_values;
    applyAvailableValueAliases(compiled_outputs->value_aliases, available_values);

    if (compiled_outputs->stages.empty()) {
        throw std::runtime_error("Expression has no execution stages.");
    }

    std::unordered_set<std::string> expected_output_names(prepared_plan->expected_output_names_in_order.begin(),
                                                          prepared_plan->expected_output_names_in_order.end());

    for (const std::string& name : prepared_plan->expected_output_names_in_order) {
        auto it = outputs.find(name);
        if (it == outputs.end()) {
            throw std::runtime_error("Missing output tensor '" + name + "' for fused equation run.");
        }
    }

    for (const auto& [name, tensor] : outputs) {
        (void)tensor;
        if (!expected_output_names.contains(name)) {
            std::string expected_names_str;
            for (size_t i = 0; i < prepared_plan->expected_output_names_in_order.size(); ++i) {
                if (i > 0) {
                    expected_names_str += ", ";
                }
                expected_names_str += "'" + prepared_plan->expected_output_names_in_order[i] + "'";
            }
            throw std::runtime_error("Unexpected output tensor '" + name +
                                     "' passed to fused equation run. "
                                     "Expected output names: [" +
                                     expected_names_str + "].");
        }
    }

    int32_t gpu_num = -1;
    for (const auto& [value_id, value] : root_values) {
        (void)value_id;
        std::optional<TensorPlacement> placement = runtimeInputPlacementOrNull(value);
        if (placement.has_value()) {
            gpu_num = placement.value().getDeviceNum();
            break;
        }
    }
    if (gpu_num < 0) {
        if (outputs.empty()) {
            throw std::runtime_error("FusedEquation::run requires at least one tensor input or output.");
        }
        gpu_num = outputs.begin()->second.getPlacement().getDeviceNum();
    }

    for (const auto& [value_id, value] : root_values) {
        (void)value_id;
        std::optional<TensorPlacement> placement = runtimeInputPlacementOrNull(value);
        if (placement.has_value()) {
            if (placement.value().getDeviceNum() != gpu_num) {
                throw std::runtime_error("FusedEquation::run requires all root tensor inputs to be on the same GPU.");
            }
        }
    }
    for (const auto& [name, tensor] : outputs) {
        if (tensor.getPlacement().getDeviceNum() != gpu_num) {
            throw std::runtime_error("FusedEquation::run requires all outputs to be on the same GPU.");
        }
    }

    auto runStageOnStream = [&](const CompiledExecutionStage& stage,
                                const PreparedConvenienceRunStage& prepared_stage,
                                const std::vector<RuntimeInputValue>& orderedInputs,
                                const std::vector<Tensor>& orderedOutputs,
                                Stream& launch_stream) {
        if (orderedOutputs.size() != prepared_stage.expected_output_dims.size()) {
            throw std::runtime_error("Prepared convenience run stage output count mismatch.");
        }

        for (size_t i = 0; i < orderedOutputs.size(); ++i) {
            verifyRequestedOutputLayout(orderedOutputs[i].getDimensions(), prepared_stage.expected_output_dims[i]);
        }

        EquationRunner::run(prepared_stage.compiled_equation, orderedInputs, orderedOutputs, launch_stream);
    };

    std::vector<Stream> helper_streams_used;
    helper_streams_used.reserve(compiled_outputs->stages.size());

    ReusableEventLeases synchronizationEvents(compiled_outputs->stages.size());
    std::optional<Event> callerStreamReady;
    if (compiled_outputs->stages.size() > 1) {
        callerStreamReady = synchronizationEvents.acquire(gpu_num);
        stream.putEvent(callerStreamReady.value());
    }

    auto prepareHelperStream = [&](Stream& helper_stream) {
        if (std::find(helper_streams_used.begin(), helper_streams_used.end(), helper_stream) != helper_streams_used.end()) {
            return;
        }
        THOR_THROW_IF_FALSE(callerStreamReady.has_value());
        helper_stream.waitEvent(callerStreamReady.value());
        helper_streams_used.push_back(helper_stream);
    };

    for (uint32_t stage_num = 0; stage_num < compiled_outputs->stages.size(); ++stage_num) {
        bool use_helper_streams = (stage_num != 0);
        const CompiledExecutionStage& stage = compiled_outputs->stages[stage_num];
        const PreparedConvenienceRunStage& prepared_stage = prepared_plan->stages[stage_num];

        applyAvailableValueAliases(compiled_outputs->value_aliases, available_values);

        std::vector<RuntimeInputValue> orderedInputs;
        orderedInputs.reserve(stage.input_value_ids.size());

        for (uint32_t value_id : stage.input_value_ids) {
            auto it = available_values.find(value_id);
            if (it == available_values.end()) {
                throw std::runtime_error("Missing input value for fused equation run.");
            }
            orderedInputs.push_back(it->second);
        }

        std::vector<Tensor> orderedOutputs;
        orderedOutputs.reserve(stage.outputs.size());

        for (const auto& stage_output : stage.outputs) {
            auto it = outputs.find(stage_output.name);
            if (it == outputs.end()) {
                throw std::runtime_error("Missing output tensor '" + stage_output.name + "' for fused equation run.");
            }
            orderedOutputs.push_back(it->second);
        }

        if (use_helper_streams) {
            Stream& helper_stream = Expression::getNextHelperStream(gpu_num);
            prepareHelperStream(helper_stream);
            runStageOnStream(stage, prepared_stage, orderedInputs, orderedOutputs, helper_stream);
        } else {
            runStageOnStream(stage, prepared_stage, orderedInputs, orderedOutputs, stream);
        }
    }

    for (Stream& helper_stream : helper_streams_used) {
        Event helperDoneEvent = synchronizationEvents.acquire(helper_stream.getGpuNum());
        helper_stream.putEvent(helperDoneEvent);
        stream.waitEvent(helperDoneEvent);
    }
}

FusedEquation::ParameterFanOverrideMap FusedEquation::getParameterFanOverrides(
    const std::unordered_map<std::string, Tensor>& named_inputs,
    const std::unordered_set<std::string>& parameter_names,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
    const std::unordered_map<std::string, std::vector<uint64_t>>& requested_output_shapes) const {
    ParameterFanOverrideMap result;
    if (parameter_names.empty()) {
        return result;
    }

    if (outputs_template.isConditional()) {
        if (backward_config.has_value()) {
            throw std::runtime_error("Parameter fan overrides are unavailable for deferred conditional backward equations.");
        }
        const PhysicalConditionalOutputs& conditional = *outputs_template.conditional;

        auto merge_equation_hints = [&](const PhysicalOutputs& outputs,
                                        const std::unordered_map<std::string, std::vector<uint64_t>>& output_shapes) {
            FusedEquation equation = FusedEquation::compileWithOptions(outputs, device_num, use_fast_math);
            ParameterFanOverrideMap hints = equation.getParameterFanOverrides(
                filterTensorInputsForOutputs(outputs, named_inputs),
                parameter_names,
                filterTensorScalarInputsForOutputs(outputs, tensor_scalar_inputs),
                output_shapes);
            for (const auto& [name, hint] : hints) {
                (void)name;
                mergeParameterFanOverride(result, hint);
            }
        };

        merge_equation_hints(conditional.predicate, {});
        merge_equation_hints(conditional.then_branch, requested_output_shapes);
        merge_equation_hints(conditional.else_branch, requested_output_shapes);
        return result;
    }

    const auto root_values = bindRootInputsForCompilation(named_inputs, {}, tensor_scalar_inputs, requested_output_shapes);
    const std::shared_ptr<CompiledOutputs> compiled_outputs = compileForRootValues(root_values);

    std::unordered_map<uint32_t, std::string> root_input_name_by_slot;
    root_input_name_by_slot.reserve(root_inputs.size());
    for (const NamedInput& input : root_inputs) {
        if (input.kind == NamedInput::Kind::Tensor) {
            root_input_name_by_slot.emplace(input.slot, input.name);
        }
    }

    // A cuDNN convolution may read its operands through dense reshapes of root inputs: conv1d views its input
    // [N, C, W] as [N, C, 1, W] and its filter [K, C, R] as [K, C, 1, R], which are storage aliases with value ids of
    // their own. The filter behind such a view is still the parameter. (A strided or offset view is not followed.)
    std::unordered_map<uint32_t, std::string> root_input_name_through_reshapes = root_input_name_by_slot;
    for (bool changed = true; changed;) {
        changed = false;
        for (const CompiledValueAlias& alias : compiled_outputs->value_aliases) {
            if (!alias.strides.empty() || alias.element_offset != 0 || root_input_name_through_reshapes.contains(alias.value_id)) {
                continue;
            }
            auto source_it = root_input_name_through_reshapes.find(alias.source_value_id);
            if (source_it == root_input_name_through_reshapes.end()) {
                continue;
            }
            const std::string name = source_it->second;
            root_input_name_through_reshapes.emplace(alias.value_id, name);
            changed = true;
        }
    }

    std::unordered_map<uint32_t, std::vector<uint64_t>> value_dims;
    value_dims.reserve(root_values.size() + compiled_outputs->stages.size());
    for (const auto& [value_id, value] : root_values) {
        value_dims.emplace(value_id, runtimeInputDims(value));
    }
    applyAvailableValueAliases(compiled_outputs->value_aliases, value_dims);

    // The packed GEMMs seen so far, for the folds that read their output as tap planes.
    std::unordered_map<uint32_t, FoldPlanesGemm> gemm_by_output_value;

    for (const CompiledExecutionStage& stage : compiled_outputs->stages) {
        std::vector<std::vector<uint64_t>> stage_input_dims;
        stage_input_dims.reserve(stage.input_value_ids.size());
        for (uint32_t value_id : stage.input_value_ids) {
            auto it = value_dims.find(value_id);
            if (it == value_dims.end()) {
                throw std::runtime_error("Missing input shape for parameter fan override inference.");
            }
            stage_input_dims.push_back(it->second);
        }

        std::vector<std::vector<uint64_t>> resolved_stage_output_dims;
        if (stage.kind == CompiledExecutionStage::Kind::FusedKernel) {
            resolved_stage_output_dims.reserve(stage.outputs.size());
            for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
                resolved_stage_output_dims.push_back(resolveOutputDimsForStageOutput(stage, output_idx, stage_input_dims));
            }
            addFusedKernelParameterFanOverrides(
                stage, stage_input_dims, resolved_stage_output_dims, root_input_name_by_slot, parameter_names, result);
        } else if (stage.kind == CompiledExecutionStage::Kind::CudaKernel) {
            // User-defined CUDA kernels do not currently infer initializer fan overrides.
        } else if (stage.kind == CompiledExecutionStage::Kind::Matmul) {
            addMatmulParameterFanOverrides(stage, stage_input_dims, root_input_name_by_slot, parameter_names, result);
            if (stage.matmul && stage.matmul->op == ExprOp::MATMUL && !stage.matmul->transpose_lhs && !stage.matmul->transpose_rhs &&
                stage_input_dims.size() >= 2 && stage_input_dims[0].size() == 2 && stage_input_dims[1].size() == 2 &&
                !stage.outputs.empty()) {
                gemm_by_output_value[stage.outputs[0].value_id] = FoldPlanesGemm{
                    .filter_value_id = stage.input_value_ids[1],
                    .input_channels = stage_input_dims[1][0],
                    .tap_columns = stage_input_dims[1][1],
                };
            }
        } else if (stage.kind == CompiledExecutionStage::Kind::DirectConv1d) {
            addDirectConv1dParameterFanOverrides(
                stage, stage_input_dims, root_input_name_by_slot, parameter_names, gemm_by_output_value, result);
        } else if (stage.kind == CompiledExecutionStage::Kind::RaggedConv1dCausal) {
            addRaggedConv1dCausalParameterFanOverrides(stage, stage_input_dims, root_input_name_by_slot, parameter_names, result);
        } else if (stage.kind == CompiledExecutionStage::Kind::InPlaceRope) {
            // In-place RoPE has no trainable parameters.
        } else if (stage.kind == CompiledExecutionStage::Kind::Attention) {
            // Attention stages do not currently infer initializer fan overrides for q/k/v inputs.
        } else if (stage.kind == CompiledExecutionStage::Kind::AttentionBackward) {
            // Attention-backward stages do not infer initializer fan overrides.
        } else if (stage.kind == CompiledExecutionStage::Kind::Convolution) {
            addConvolutionParameterFanOverrides(stage, stage_input_dims, root_input_name_through_reshapes, parameter_names, result);
        } else if (stage.kind == CompiledExecutionStage::Kind::ConvolutionBackward) {
            // No parameter fan overrides are inferred from backward convolution stages.
        }

        for (const ParameterFanOverride& hint : stage.parameter_fan_overrides) {
            if (!parameter_names.contains(hint.input_name)) {
                continue;
            }
            mergeParameterFanOverride(result, hint);
        }

        if (stage.kind == CompiledExecutionStage::Kind::FusedKernel) {
            for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
                value_dims[stage.outputs[output_idx].value_id] = resolved_stage_output_dims[output_idx];
            }
        } else if (stage.kind == CompiledExecutionStage::Kind::CudaKernel) {
            if (!stage.cuda_kernel_expression) {
                throw std::runtime_error("Missing compiled CUDA kernel expression stage.");
            }
            std::unordered_map<std::string, std::vector<uint64_t>> input_shapes;
            const auto& input_specs = stage.cuda_kernel_expression->inputs();
            if (input_specs.size() != stage_input_dims.size()) {
                throw std::runtime_error("CUDA kernel stage input shape count mismatch.");
            }
            for (size_t i = 0; i < input_specs.size(); ++i) {
                input_shapes.emplace(input_specs[i].name, stage_input_dims[i]);
            }
            const std::vector<std::vector<uint64_t>> output_shapes =
                stage.cuda_kernel_expression->inferOutputShapesFromInputShapes(input_shapes);
            for (const CompiledStageOutput& output : stage.outputs) {
                if (output.local_node_idx >= stage.expr.nodes.size()) {
                    throw std::runtime_error("CUDA kernel stage output node index out of range.");
                }
                const ExprNode& output_node = stage.expr.nodes[output.local_node_idx];
                if (output_node.cuda_kernel_output_index >= output_shapes.size()) {
                    throw std::runtime_error("CUDA kernel stage output spec index out of range.");
                }
                value_dims[output.value_id] = output_shapes[output_node.cuda_kernel_output_index];
            }
        } else if (stage.kind == CompiledExecutionStage::Kind::Reduction) {
            if (!stage.reduction) {
                throw std::runtime_error("Missing compiled reduction stage.");
            }
            if (stage.input_value_ids.size() != 1 || stage.outputs.size() != 1) {
                throw std::runtime_error("Reduction stage expected exactly one input and one output.");
            }
            value_dims[stage.outputs[0].value_id] = resolveOutputDimsForStageOutput(stage, 0, stage_input_dims);
        } else if (stage.kind == CompiledExecutionStage::Kind::ArgMinMax) {
            if (!stage.arg_minmax) {
                throw std::runtime_error("Missing compiled arg-min/max stage.");
            }
            if (stage.input_value_ids.size() != 1 || stage.outputs.size() != 1) {
                throw std::runtime_error("Arg-min/max stage expected exactly one input and one output.");
            }
            value_dims[stage.outputs[0].value_id] = resolveOutputDimsForStageOutput(stage, 0, stage_input_dims);
        } else if (stage.kind == CompiledExecutionStage::Kind::SegmentedReduction) {
            if (!stage.segmented_reduction) {
                throw std::runtime_error("Missing compiled segmented-reduction stage.");
            }
            if (stage.input_value_ids.size() != 2 || stage.outputs.size() != 1) {
                throw std::runtime_error("Segmented-reduction stage expected values, offsets, and one output.");
            }
            if (stage_input_dims[0].empty() || stage_input_dims[1].size() != 1 || stage_input_dims[1][0] == 0) {
                throw std::runtime_error("Segmented-reduction stage requires values [N,D...] and non-empty rank-1 offsets.");
            }
            std::vector<uint64_t> output_dims = stage_input_dims[0];
            output_dims[0] = stage_input_dims[1][0] - 1;
            if (numelFromDims(stage_input_dims[0]) !=
                    checkedMulU64(stage_input_dims[0][0],
                                  stage.segmented_reduction->elements_per_value,
                                  "segmentedReductionInputNumel") ||
                numelFromDims(output_dims) !=
                    checkedMulU64(output_dims[0],
                                  stage.segmented_reduction->elements_per_value,
                                  "segmentedReductionOutputNumel")) {
                throw std::runtime_error("Segmented-reduction elements-per-value metadata does not match values trailing dimensions.");
            }
            value_dims[stage.outputs[0].value_id] = std::move(output_dims);
        } else if (stage.kind == CompiledExecutionStage::Kind::SegmentedBroadcast) {
            if (!stage.segmented_broadcast) {
                throw std::runtime_error("Missing compiled segmented-broadcast stage.");
            }
            if (stage.input_value_ids.size() != 2 || stage.outputs.size() != 1) {
                throw std::runtime_error("Segmented-broadcast stage expected per-segment values, offsets, and one output.");
            }
            if (stage_input_dims[0].empty() || stage_input_dims[1].size() != 1 ||
                stage_input_dims[1][0] != stage_input_dims[0][0] + 1) {
                throw std::runtime_error("Segmented-broadcast stage requires per-segment values [B,D...] and [B+1] offsets.");
            }
            std::vector<uint64_t> output_dims = stage_input_dims[0];
            output_dims[0] = stage.segmented_broadcast->max_output_values;
            if (numelFromDims(stage_input_dims[0]) !=
                    checkedMulU64(stage_input_dims[0][0],
                                  stage.segmented_broadcast->elements_per_value,
                                  "segmentedBroadcastInputNumel") ||
                numelFromDims(output_dims) !=
                    checkedMulU64(output_dims[0],
                                  stage.segmented_broadcast->elements_per_value,
                                  "segmentedBroadcastOutputNumel")) {
                throw std::runtime_error("Segmented-broadcast elements-per-value metadata does not match values trailing dimensions.");
            }
            value_dims[stage.outputs[0].value_id] = std::move(output_dims);
        } else if (stage.kind == CompiledExecutionStage::Kind::RaggedConv1dCausal) {
            if (!stage.ragged_conv1d_causal || stage.input_value_ids.size() != 3 || stage.outputs.size() != 1) {
                throw std::runtime_error("Ragged Conv1D stage expected values, filter, offsets, and one output.");
            }
            value_dims[stage.outputs[0].value_id] = resolveOutputDimsForStageOutput(stage, 0, stage_input_dims);
        } else if (stage.kind == CompiledExecutionStage::Kind::RaggedConv1dCausalBackwardData) {
            if (!stage.ragged_conv1d_causal_backward_data || stage.input_value_ids.size() != 3 || stage.outputs.size() != 1) {
                throw std::runtime_error(
                    "Ragged Conv1D backward-data stage expected filter, grad_output, offsets, and one output.");
            }
            value_dims[stage.outputs[0].value_id] = resolveOutputDimsForStageOutput(stage, 0, stage_input_dims);
        } else if (stage.kind == CompiledExecutionStage::Kind::RaggedConv1dCausalBackwardFilter) {
            if (!stage.ragged_conv1d_causal_backward_filter || stage.input_value_ids.size() != 3 || stage.outputs.size() != 1) {
                throw std::runtime_error(
                    "Ragged Conv1D backward-filter stage expected input, grad_output, offsets, and one output.");
            }
            value_dims[stage.outputs[0].value_id] = resolveOutputDimsForStageOutput(stage, 0, stage_input_dims);
        } else if (stage.kind == CompiledExecutionStage::Kind::Scan) {
            if (!stage.scan) {
                throw std::runtime_error("Missing compiled scan stage.");
            }
            const size_t expected_scan_inputs = stage.scan->segmented_by_offsets ? 2 : 1;
            if (stage.input_value_ids.size() != expected_scan_inputs || stage.outputs.empty() || stage.outputs.size() > 2) {
                throw std::runtime_error("Scan stage expected its compiled input count and one or two outputs.");
            }
            for (const CompiledStageOutput& output : stage.outputs) {
                value_dims[output.value_id] = stage_input_dims[0];
            }
        } else if (stage.kind == CompiledExecutionStage::Kind::Softmax) {
            if (!stage.softmax) {
                throw std::runtime_error("Missing compiled softmax stage.");
            }
            const size_t expected_softmax_inputs =
                stage.softmax->backward ? 3u : (stage.softmax->isRagged() ? 2u : 1u);
            if (stage.input_value_ids.size() != expected_softmax_inputs || stage.outputs.size() != 1) {
                throw std::runtime_error(
                    "Softmax stage input count does not match its compiled dense/ragged forward/backward contract.");
            }
            value_dims[stage.outputs[0].value_id] = stage_input_dims[0];
        } else if (stage.kind == CompiledExecutionStage::Kind::RmsNorm) {
            if (!stage.rms_norm) {
                throw std::runtime_error("Missing compiled RMSNorm stage.");
            }
            const size_t expected_rms_norm_inputs = stage.rms_norm->ragged_offsets_input_slot == UINT32_MAX ? 2u : 3u;
            if (stage.input_value_ids.size() != expected_rms_norm_inputs || stage.outputs.size() != 1) {
                throw std::runtime_error("RMSNorm stage input count does not match its compiled row-partition binding.");
            }
            value_dims[stage.outputs[0].value_id] = inferRmsNormOutputDims(*stage.rms_norm, stage_input_dims[0], stage_input_dims[1]);
        } else if (stage.kind == CompiledExecutionStage::Kind::DirectConv1d) {
            if (!stage.direct_conv1d || stage.input_value_ids.size() < 2 || stage.outputs.size() != 1) {
                throw std::runtime_error("DirectConv1d stage expected input, filter and one output.");
            }
            value_dims[stage.outputs[0].value_id] = stage.direct_conv1d->outputDims(stage_input_dims[0], stage_input_dims[1]);
        } else if (stage.kind == CompiledExecutionStage::Kind::DirectConv1dBackward) {
            if (!stage.direct_conv1d_backward || stage.outputs.empty()) {
                throw std::runtime_error("DirectConv1dBackward stage expected its inputs and at least one output.");
            }
            for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
                value_dims[stage.outputs[output_idx].value_id] = resolveOutputDimsForStageOutput(stage, output_idx, stage_input_dims);
            }
        } else if (stage.kind == CompiledExecutionStage::Kind::LayerNorm) {
            if (!stage.layer_norm) {
                throw std::runtime_error("Missing compiled LayerNorm stage.");
            }
            const size_t expected_layer_norm_inputs = stage.layer_norm->ragged_offsets_input_slot == UINT32_MAX ? 3u : 4u;
            if (stage.input_value_ids.size() != expected_layer_norm_inputs || stage.outputs.size() != 1) {
                throw std::runtime_error("LayerNorm stage input count does not match its compiled row-partition binding.");
            }
            value_dims[stage.outputs[0].value_id] =
                inferLayerNormOutputDims(*stage.layer_norm, stage_input_dims[0], stage_input_dims[1], stage_input_dims[2]);
        } else if (stage.kind == CompiledExecutionStage::Kind::LayerNormBackward) {
            const size_t expected_inputs = stage.layer_norm_backward && stage.layer_norm_backward->packed_row_capacity != 0 ? 4u : 3u;
            if (!stage.layer_norm_backward || stage.input_value_ids.size() != expected_inputs ||
                stage.outputs.empty() || stage.outputs.size() > 3) {
                throw std::runtime_error("LayerNorm-backward stage has incompatible input/output arity.");
            }
            for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
                value_dims[stage.outputs[output_idx].value_id] =
                    resolveOutputDimsForStageOutput(stage, output_idx, stage_input_dims);
            }
        } else if (stage.kind == CompiledExecutionStage::Kind::RmsNormBackward) {
            const size_t expected_rms_norm_backward_inputs =
                stage.rms_norm_backward && stage.rms_norm_backward->packed_row_capacity != 0 ? 4u : 3u;
            if (!stage.rms_norm_backward || stage.input_value_ids.size() != expected_rms_norm_backward_inputs ||
                stage.outputs.empty() || stage.outputs.size() > 2) {
                throw std::runtime_error(
                    "RMSNorm-backward stage input count does not match its compiled row-partition binding.");
            }
            for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
                if (stage.outputs[output_idx].local_node_idx >= stage.expr.nodes.size()) {
                    throw std::runtime_error("RMSNorm-backward stage output node index out of range.");
                }
                value_dims[stage.outputs[output_idx].value_id] = inferRmsNormBackwardOutputDims(
                    *stage.rms_norm_backward, stage_input_dims, stage.expr.nodes[stage.outputs[output_idx].local_node_idx].op);
            }
        } else if (stage.kind == CompiledExecutionStage::Kind::ReduceMinMaxBackward) {
            if (!stage.reduce_minmax_backward) {
                throw std::runtime_error("Missing compiled reduce-min/max-backward stage.");
            }
            const size_t expected_inputs = stage.reduce_minmax_backward->segmented_by_offsets ? 3 : 2;
            if (stage.input_value_ids.size() != expected_inputs || stage.outputs.size() != 1) {
                throw std::runtime_error("Reduce-min/max-backward stage expected input/grad[/offsets] and one output.");
            }
            value_dims[stage.outputs[0].value_id] = stage_input_dims[0];
        } else if (stage.kind == CompiledExecutionStage::Kind::ScanMinMaxBackward) {
            if (!stage.scan_minmax_backward) {
                throw std::runtime_error("Missing compiled scan-min/max-backward stage.");
            }
            const size_t expected_inputs = stage.scan_minmax_backward->segmented_by_offsets ? 3 : 2;
            if (stage.input_value_ids.size() != expected_inputs || stage.outputs.size() != 1) {
                throw std::runtime_error("Scan-min/max-backward stage expected input/grad[/offsets] and one output.");
            }
            value_dims[stage.outputs[0].value_id] = stage_input_dims[0];
        } else if (stage.kind == CompiledExecutionStage::Kind::Matmul) {
            if (!stage.matmul) {
                throw std::runtime_error("Missing compiled matmul stage.");
            }
            if (stage.outputs.empty() || stage.outputs.size() > 2) {
                throw std::runtime_error("Matmul/gemm stage expected one matrix output and at most one bias-gradient output.");
            }
            const std::vector<uint64_t> matrix_dims = resolveMatmulOutputDimsFromInputs(*stage.matmul, stage_input_dims);
            value_dims[stage.outputs[0].value_id] = matrix_dims;
            if (stage.outputs.size() > 1) {
                if (!stage.matmul->bgrad_output_dtype.has_value()) {
                    throw std::runtime_error("Matmul/gemm stage has a secondary output but no compiled bias-gradient output dtype.");
                }
                if (matrix_dims.size() != 2) {
                    throw std::runtime_error("Matmul/gemm bias-gradient output requires a rank-2 matrix output.");
                }
                value_dims[stage.outputs[1].value_id] = std::vector<uint64_t>{matrix_dims[1]};
            }
        } else if (stage.kind == CompiledExecutionStage::Kind::InPlaceRope) {
            if (!stage.in_place_rope) {
                throw std::runtime_error("Missing compiled in-place RoPE stage.");
            }
            for (size_t i = 0; i < stage.outputs.size(); ++i) {
                value_dims[stage.outputs[i].value_id] = stage.in_place_rope->tensors[i].logical_dims;
            }
        } else if (stage.kind == CompiledExecutionStage::Kind::Attention) {
            if (!stage.attention) {
                throw std::runtime_error("Missing compiled attention stage.");
            }
            if (stage.outputs.size() != 1) {
                throw std::runtime_error("Attention stage expected exactly one output.");
            }
            value_dims[stage.outputs[0].value_id] = resolveAttentionOutputDimsFromInputs(*stage.attention, stage_input_dims);
        } else if (stage.kind == CompiledExecutionStage::Kind::AttentionBackward) {
            if (!stage.attention_backward) {
                throw std::runtime_error("Missing compiled attention-backward stage.");
            }
            for (size_t i = 0; i < stage.outputs.size(); ++i) {
                if (stage.outputs[i].local_node_idx >= stage.expr.nodes.size()) {
                    throw std::runtime_error("Attention-backward stage output node index out of range.");
                }
                value_dims[stage.outputs[i].value_id] = resolveAttentionBackwardOutputDimsFromInputs(
                    *stage.attention_backward, stage_input_dims, stage.expr.nodes[stage.outputs[i].local_node_idx].op);
            }
        } else if (stage.kind == CompiledExecutionStage::Kind::Convolution) {
            if (!stage.convolution) {
                throw std::runtime_error("Missing compiled convolution stage.");
            }
            if (stage.outputs.size() != 1) {
                throw std::runtime_error("Convolution stage expected exactly one output.");
            }
            value_dims[stage.outputs[0].value_id] = resolveConvolutionOutputDimsFromInputs(*stage.convolution, stage_input_dims);
        } else if (stage.kind == CompiledExecutionStage::Kind::ConvolutionBackward) {
            if (!stage.convolution_backward) {
                throw std::runtime_error("Missing compiled convolution-backward stage.");
            }
            if (stage.outputs.size() != 1) {
                throw std::runtime_error("Convolution-backward stage expected exactly one output.");
            }
            value_dims[stage.outputs[0].value_id] =
                resolveConvolutionBackwardOutputDimsFromInputs(*stage.convolution_backward, stage_input_dims);
        } else {
            throw std::runtime_error("Unknown execution stage kind in getParameterFanOverrides.");
        }
        applyAvailableValueAliases(compiled_outputs->value_aliases, value_dims);
    }

    applyAvailableValueAliases(compiled_outputs->value_aliases, value_dims);

    return result;
}

}  // namespace ThorImplementation

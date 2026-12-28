#include <optional>
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/NeuralNetwork/EmbeddingTableBackward.h"
#include "DeepLearning/Implementation/Layers/DistinctProducerStreamJoin.h"
#include "DeepLearning/Implementation/Layers/DistinctTargetStreamFanout.h"
#include "DeepLearning/Implementation/Layers/Utility/Flatten.h"
#include "DeepLearning/Implementation/Layers/Utility/Reshape.h"
#include "DeepLearning/Implementation/Layers/Utility/TensorFanout.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <set>
#include <stdexcept>
#include <unordered_set>

#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Implementation/Diagnostics/TrainingDiagnostics.h"
#include "DeepLearning/Implementation/Layers/LayerSubmitDiagnostics.h"
#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionDescriptor.h"
#include "Utilities/Common/PlanTemporaryArena.h"
#include "Utilities/Common/Rounding.h"
#include "Utilities/Common/GpuMemoryDiagnostics.h"
#include "Utilities/Expression/AutoDiff.h"
#include "Utilities/Expression/PlanAudit.h"
#include "Utilities/LogicalWork.h"
using namespace std;

namespace ThorImplementation {

namespace {
uint64_t bestEffortExecutionPlanFlopCount(const StampedExecutionPlan& plan) noexcept {
    try {
        return plan.flopCount();
    } catch (...) {
        // Layer-submit diagnostics are optional telemetry.  Never allow FLOP
        // accounting to fail an otherwise successful layer execution.
        return 0;
    }
}

std::set<std::string> toNameSet(const std::vector<std::string>& names) { return std::set<std::string>(names.begin(), names.end()); }

bool isInternalExpressionInputName(const std::string& name) { return name.rfind("__", 0) == 0; }

std::string joinNames(const std::set<std::string>& names) {
    std::string result;
    for (const auto& name : names) {
        result += name + " ";
    }
    return result;
}

std::string optimizerFusionNamePrefix(const std::string& parameterName) { return "__optimizer_fused_" + parameterName + "__"; }

std::string optimizerFusionOutputName(const std::string& parameterName, const std::string& outputName) {
    return optimizerFusionNamePrefix(parameterName) + outputName;
}

// Dense optimizer fusion physically appends optimizer/constraint math to the
// model's shared backward expression.  Logical model work deliberately excludes
// that appended work.  Build the same optimizer expression against a synthetic
// materialized gradient input, stamp it once during layer compilation, and keep
// only its logical FLOP/byte counts.  The accounting plan is never executed and
// does not survive this call, so this adds no per-batch work or telemetry-driven
// GPU synchronization.  Optimizer tensors are fixed-shape; aliasing the weights
// tensor as the synthetic gradient binding avoids a potentially large temporary
// allocation and cannot affect the authored expression's logical work count.
LogicalWorkCount logicalWorkForFusedDenseOptimizer(const std::shared_ptr<PhysicalParameter>& parameter,
                                                   const std::shared_ptr<Optimizer>& optimizer,
                                                   const Tensor& weights,
                                                   const std::string& namePrefix,
                                                   Stream& stream) {
    if (parameter == nullptr || optimizer == nullptr) {
        throw runtime_error("CustomLayer logical optimizer accounting requires a parameter and optimizer.");
    }

    const std::string gradientInputName = namePrefix + "logical_accounting_gradient";
    const Expression gradientInput = Expression::input(gradientInputName, DataType::FP32, DataType::FP32);
    DenseOptimizerExpression updateExpression =
        optimizer->toDenseUpdateExpression(weights, gradientInput, namePrefix);

    const Outputs logicalUpdateOutputs = Outputs::fromPhysicalOutputs(updateExpression.outputs);
    std::vector<std::pair<std::string, Expression>> accountingOutputs;
    accountingOutputs.reserve(updateExpression.outputs.outputs.size());
    for (const NamedOutput& output : updateExpression.outputs.outputs) {
        Expression outputExpression = logicalUpdateOutputs.outputExpression(output.name);
        if (output.name == "weights" && parameter->hasConstraints() &&
            parameter->supportsDenseExpressionConstraintFusion()) {
            outputExpression = parameter->applyDenseExpressionConstraints(outputExpression, namePrefix + "constraints__");
        }
        accountingOutputs.emplace_back(output.name, std::move(outputExpression));
    }

    if (accountingOutputs.empty()) {
        return {};
    }

    PhysicalOutputs physicalOutputs = Expression::outputs(accountingOutputs).physicalOutputs();
    PreparedDynamicExpression::TensorMap stampInputs = updateExpression.inputs;
    const auto [_, inserted] = stampInputs.emplace(gradientInputName, weights);
    if (!inserted) {
        throw runtime_error("CustomLayer logical optimizer FLOP accounting gradient input name collision.");
    }

    FusedEquation equation = FusedEquation::compile(physicalOutputs, weights.getPlacement().getDeviceNum());
    StampedExecutionPlan accountingPlan = equation.stamp(stampInputs, stream, {}, updateExpression.preallocatedOutputs);
    return LogicalWorkCount{
        .floatingPointOperations = accountingPlan.logicalFlopCount(),
        .bytes = accountingPlan.logicalByteCount(),
    };
}

#if THOR_ENABLE_TRAINING_UPDATE_DIAGNOSTICS
bool trainingUpdateDiagnosticsEnabled() {
    const char* value = std::getenv("THOR_TRAINING_UPDATE_DIAGNOSTICS");
    return value != nullptr && value[0] != '\0' && std::string(value) != "0";
}
#else
constexpr bool trainingUpdateDiagnosticsEnabled() { return false; }
#endif

// THOR_BACKWARD_POOL_POISON=1 (backward tensor pool, plan phase 2): once an application's backward completion event is
// recorded, its error inputs are overwritten with all-ones bytes (NaN in every float format) on the same stream. Any
// work that reads them later, unordered by that event, then sees NaN. A checking tool: costs a memset per error input.
bool backwardPoolPoisonEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("THOR_BACKWARD_POOL_POISON");
        return value != nullptr && value[0] != '\0' && std::string(value) != "0";
    }();
    return enabled;
}

std::string joinNames(const std::vector<std::string>& names) {
    std::string result;
    for (const auto& name : names) {
        if (!result.empty()) {
            result += ",";
        }
        result += name;
    }
    if (result.empty()) {
        return "<none>";
    }
    return result;
}

std::string joinNames(const std::unordered_set<std::string>& names) {
    std::vector<std::string> sorted(names.begin(), names.end());
    std::sort(sorted.begin(), sorted.end());
    return joinNames(sorted);
}

std::string joinNames(const std::unordered_map<std::string, uint64_t>& batchSizes) {
    std::vector<std::string> items;
    items.reserve(batchSizes.size());
    for (const auto& [name, batchSize] : batchSizes) {
        items.push_back(name + "=" + std::to_string(batchSize));
    }
    std::sort(items.begin(), items.end());
    return joinNames(items);
}

PreparedDynamicExpression::TensorMap filterTensorInputsForPhysicalOutputs(
    const PreparedDynamicExpression::TensorMap& availableInputs,
    const PhysicalOutputs& outputs) {
    PreparedDynamicExpression::TensorMap filteredInputs;
    if (outputs.expr == nullptr) {
        return filteredInputs;
    }

    for (const NamedInput& input : outputs.expr->inputs) {
        if (input.kind != NamedInput::Kind::Tensor) {
            continue;
        }

        auto it = availableInputs.find(input.name);
        if (it == availableInputs.end()) {
            throw runtime_error("CustomLayer backward plan missing required tensor input: " + input.name);
        }
        filteredInputs.emplace(input.name, it->second);
    }
    return filteredInputs;
}

void bindRetainedForwardValues(const BackwardBuildResult& backwardBuild,
                               const StampedExecutionPlan& forwardPlan,
                               PreparedDynamicExpression::TensorMap& inputs) {
    for (const ForwardValueRequirement& requirement : backwardBuild.forward_value_requirements) {
        if (requirement.forward_node_index == UINT32_MAX || requirement.backward_input_name.empty()) {
            throw runtime_error("CustomLayer backward contains an incomplete saved-forward requirement.");
        }
        Tensor retained;
        switch (requirement.kind) {
            case ForwardValueRequirementKind::NodeOutput:
                retained = forwardPlan.retainedForwardValue(
                    requirement.conditional_branch_path, requirement.forward_node_index);
                break;
            case ForwardValueRequirementKind::Preactivation:
                retained = forwardPlan.retainedForwardPreactivation(
                    requirement.conditional_branch_path, requirement.forward_node_index);
                break;
            case ForwardValueRequirementKind::ConditionalPredicate:
                retained = forwardPlan.retainedConditionalPredicate(requirement.conditional_branch_path);
                break;
            default:
                throw runtime_error("CustomLayer backward contains an unknown saved-forward requirement kind.");
        }
        auto [it, inserted] = inputs.emplace(requirement.backward_input_name, retained);
        if (!inserted && !(it->second == retained)) {
            throw runtime_error("CustomLayer saved-forward input name collides with a different tensor: " +
                                requirement.backward_input_name);
        }
    }
}

PreparedDynamicExpression::TensorScalarMap filterTensorScalarInputsForPhysicalOutputs(
    const PreparedDynamicExpression::TensorScalarMap& availableInputs,
    const PhysicalOutputs& outputs) {
    PreparedDynamicExpression::TensorScalarMap filteredInputs;
    if (outputs.expr == nullptr) {
        return filteredInputs;
    }

    for (const NamedInput& input : outputs.expr->inputs) {
        if (input.kind != NamedInput::Kind::TensorRuntimeScalar) {
            continue;
        }

        auto it = availableInputs.find(input.name);
        if (it == availableInputs.end()) {
            throw runtime_error("CustomLayer backward plan missing required tensor runtime scalar input: " + input.name);
        }
        filteredInputs.emplace(input.name, it->second);
    }
    return filteredInputs;
}

// The gradient dtypes an expression's inputs declare (Expression::input's gradient_dtype), by input name, read from the
// expression as written: before dtype resolution, which gives every input a backward dtype.
std::unordered_map<std::string, DataType> declaredInputGradientDataTypes(const PhysicalOutputs& unresolvedOutputs) {
    std::unordered_map<std::string, DataType> declared;
    if (unresolvedOutputs.isConditional() || !unresolvedOutputs.expr) {
        return declared;
    }
    for (const NamedInput& input : unresolvedOutputs.expr->inputs) {
        if (input.kind != NamedInput::Kind::Tensor) {
            continue;
        }
        for (const ExprNode& node : unresolvedOutputs.expr->nodes) {
            // As written, only a declared gradient dtype is set. In an expression handed over with its dtypes resolved,
            // every input has one, its output dtype unless it declared another.
            if (node.op == ExprOp::INPUT && node.input_slot == input.slot && node.backward_output_dtype.has_value() &&
                (!node.input_tensor_dtype.has_value() || node.backward_output_dtype != node.output_dtype)) {
                declared.emplace(input.name, node.backward_output_dtype.value());
                break;
            }
        }
    }
    return declared;
}

// Whether every read of the input `inputName` is as a MATMUL's or GEMM's lhs or rhs, directly or block-quantized
// (quantizeFp8Blocks): then its gradient is a GEMM's own output (the sum of several GEMMs' outputs where several read
// it), and the GEMM can write it in whichever dtype it is asked for.
bool inputIsReadOnlyAsMatmulOperand(const PhysicalOutputs& outputs, const std::string& inputName) {
    if (outputs.isConditional() || !outputs.expr) {
        return false;
    }
    const PhysicalExpression& expr = *outputs.expr;
    std::unordered_set<uint32_t> inputNodes;
    for (const NamedInput& input : expr.inputs) {
        if (input.name != inputName || input.kind != NamedInput::Kind::Tensor) {
            continue;
        }
        for (uint32_t i = 0; i < expr.nodes.size(); ++i) {
            if (expr.nodes[i].op == ExprOp::INPUT && expr.nodes[i].input_slot == input.slot) {
                inputNodes.insert(i);
            }
        }
    }
    std::unordered_set<uint32_t> quantized;
    for (uint32_t i = 0; i < expr.nodes.size(); ++i) {
        if (isFp8QuantizeBlocksOp(expr.nodes[i].op) && inputNodes.contains(expr.nodes[i].lhs)) {
            quantized.insert(i);
        }
    }
    bool readByMatmul = false;
    bool onlyMatmuls = true;
    for (uint32_t i = 0; i < expr.nodes.size(); ++i) {
        const ExprNode& node = expr.nodes[i];
        forEachNodeOperandOfKind(node, [&](uint32_t operand, LogicalDependencyKind kind) {
            const bool ofInput = inputNodes.contains(operand);
            if (!ofInput && !quantized.contains(operand)) {
                return;
            }
            const bool matrixOperand = kind == LogicalDependencyKind::Lhs || kind == LogicalDependencyKind::Rhs;
            if ((node.op == ExprOp::MATMUL || node.op == ExprOp::GEMM) && matrixOperand) {
                readByMatmul = true;
            } else if (!(ofInput && quantized.contains(i) && kind == LogicalDependencyKind::Lhs)) {
                onlyMatmuls = false;
            }
        });
    }
    for (const NamedOutput& output : outputs.outputs) {
        onlyMatmuls = onlyMatmuls && !inputNodes.contains(output.node_idx) && !quantized.contains(output.node_idx);
    }
    return readByMatmul && onlyMatmuls;
}

// The dtype each parameter's gradient is computed and stored in, where it is not the parameter's own, by name; the
// optimizer's dense gradient buffer is made in it and the backward writes `<parameter>_grad` in it.
//   - What the parameter's input declares (Expression::input's gradient_dtype).
//   - Else FP32 for an FP8 parameter, whatever reads it: its gradient holds a sum over the batch (the optimizer applies
//     1/batch), which FP8 would saturate at its largest value and lose below its smallest, and the update rounds into
//     the FP8 weights itself (stochastically, where that is on).
//   - Else FP32 for a BF16 or FP16 parameter whose gradient is a GEMM's output (inputIsReadOnlyAsMatmulOperand): the
//     weight-gradient GEMM writes FP32 itself for 16-bit and FP8 operands alike (within about 1% of a 16-bit output,
//     Log 131), and the optimizer's update reads the gradient at FP32 precision.
// `unresolvedOutputs` is the layer's expression as written (before dtype resolution).
std::unordered_map<std::string, DataType> parameterGradientDataTypesOf(const PhysicalOutputs& unresolvedOutputs,
                                                                      const std::vector<std::shared_ptr<PhysicalParameter>>& parameters) {
    std::unordered_map<std::string, DataType> dtypes;
    const std::unordered_map<std::string, DataType> declared = declaredInputGradientDataTypes(unresolvedOutputs);
    for (const std::shared_ptr<PhysicalParameter>& parameter : parameters) {
        const auto declaredIt = declared.find(parameter->getName());
        if (declaredIt != declared.end()) {
            dtypes.emplace(parameter->getName(), declaredIt->second);
            continue;
        }
        if (!parameter->getStorage().has_value()) {
            continue;
        }
        const DataType storageDataType = parameter->getStorage()->getDataType();
        if (storageDataType == DataType::FP8_E4M3 || storageDataType == DataType::FP8_E5M2) {
            dtypes.emplace(parameter->getName(), DataType::FP32);
            continue;
        }
        if ((storageDataType == DataType::BF16 || storageDataType == DataType::FP16) &&
            inputIsReadOnlyAsMatmulOperand(unresolvedOutputs, parameter->getName())) {
            dtypes.emplace(parameter->getName(), DataType::FP32);
        }
    }
    return dtypes;
}

// parameterGradientDataTypes: the parameters whose gradient is computed and stored in a dtype of its own (their
// optimizer's gradient buffer is made in it), by name; their inputs keep it.
void applyCustomLayerInputGradientStorageContractInPlace(PhysicalOutputs& outputs,
                                                         const std::unordered_map<std::string, DataType>& parameterGradientDataTypes) {
    if (outputs.expr == nullptr) {
        throw runtime_error("CustomLayer backward dtype specialization requires non-null PhysicalOutputs.expr.");
    }

    if (!outputs.isConditional()) {
        // A CustomLayer expression may intentionally promote a physical feature input
        // for forward compute, for example BF16 storage -> FP32 logical value via
        // context.input(..., output_dtype=FP32).  The gradient exposed back to the
        // surrounding graph is nevertheless the gradient of the *physical input
        // tensor* and must therefore materialize in that tensor's storage dtype.
        //
        // resolveOutputsDTypesInPlace() defaults INPUT.backward_output_dtype to the
        // logical forward output dtype.  Without correcting that default here, a
        // promoted BF16 input asks AutoDiff for an FP32 dInput even though the
        // already-connected upstream error buffer is BF16.  FusedEquation then
        // correctly rejects stamping that FP32 compiled output into the BF16
        // preallocated tensor.  Keep FP32 backward_compute_dtype when requested,
        // but restore the graph-boundary storage contract for every tensor INPUT.
        std::unordered_map<uint32_t, DataType> declaredBySlot;
        for (const NamedInput& input : outputs.expr->inputs) {
            const auto declared = parameterGradientDataTypes.find(input.name);
            if (declared != parameterGradientDataTypes.end()) {
                declaredBySlot.emplace(input.slot, declared->second);
            }
        }
        // A feature input's gradient is in its gradient dtype: BF16 for an FP8 input (gradientDataTypeOf, the owner's rule
        // of 27 Dec 2026), as its error output is made.
        for (ExprNode& node : outputs.expr->nodes) {
            if (node.op == ExprOp::INPUT && node.input_tensor_dtype.has_value()) {
                const auto declared = declaredBySlot.find(node.input_slot);
                node.backward_output_dtype = declared != declaredBySlot.end() ? declared->second : gradientDataTypeOf(node.input_tensor_dtype.value());
            }
        }
        return;
    }

    applyCustomLayerInputGradientStorageContractInPlace(outputs.conditional->predicate, parameterGradientDataTypes);
    applyCustomLayerInputGradientStorageContractInPlace(outputs.conditional->then_branch, parameterGradientDataTypes);
    applyCustomLayerInputGradientStorageContractInPlace(outputs.conditional->else_branch, parameterGradientDataTypes);
}

std::unordered_map<uint32_t, NamedInput> inputBySlot(const PhysicalExpression& expr) {
    std::unordered_map<uint32_t, NamedInput> bySlot;
    for (const NamedInput& input : expr.inputs) {
        bySlot.emplace(input.slot, input);
    }
    return bySlot;
}

uint32_t appendInputNode(PhysicalExpression& expr, const std::string& name, NamedInput::Kind kind) {
    ExprNode node{};
    switch (kind) {
        case NamedInput::Kind::Tensor:
            node.op = ExprOp::INPUT;
            break;
        case NamedInput::Kind::RuntimeScalarFp32:
            node.op = ExprOp::RUNTIME_SCALAR;
            break;
        case NamedInput::Kind::TensorRuntimeScalar:
            node.op = ExprOp::TENSOR_RUNTIME_SCALAR;
            break;
    }
    node.input_slot = expr.getOrCreateInputSlot(name, kind);
    const uint32_t nodeIndex = static_cast<uint32_t>(expr.nodes.size());
    expr.nodes.push_back(std::move(node));
    return nodeIndex;
}

uint32_t appendInputNode(PhysicalExpression& expr, const NamedInput& input) {
    return appendInputNode(expr, input.name, input.kind);
}

uint32_t appendTensorInputNode(PhysicalExpression& expr, const std::string& name) {
    return appendInputNode(expr, name, NamedInput::Kind::Tensor);
}

uint32_t cloneExpressionNodeWithInputReplacements(const PhysicalExpression& src,
                                                  uint32_t srcNodeIndex,
                                                  PhysicalExpression& dst,
                                                  const std::unordered_map<std::string, uint32_t>& inputReplacements,
                                                  const std::unordered_map<uint32_t, NamedInput>& srcInputBySlot,
                                                  uint32_t cudaKernelExpressionOffset,
                                                  std::unordered_map<uint32_t, uint32_t>& clonedNodes) {
    auto existing = clonedNodes.find(srcNodeIndex);
    if (existing != clonedNodes.end()) {
        return existing->second;
    }
    if (srcNodeIndex >= src.nodes.size()) {
        throw runtime_error("CustomLayer fused CustomLoss gradient expression has a node index out of range.");
    }

    const ExprNode& srcNode = src.nodes[srcNodeIndex];
    if (srcNode.op == ExprOp::INPUT || srcNode.op == ExprOp::RUNTIME_SCALAR || srcNode.op == ExprOp::TENSOR_RUNTIME_SCALAR) {
        auto inputIt = srcInputBySlot.find(srcNode.input_slot);
        if (inputIt == srcInputBySlot.end()) {
            throw runtime_error("CustomLayer fused CustomLoss gradient expression contains an input node with an unknown slot.");
        }

        auto replacementIt = inputReplacements.find(inputIt->second.name);
        if (replacementIt == inputReplacements.end()) {
            throw runtime_error("CustomLayer fused CustomLoss gradient expression contains unsupported input '" + inputIt->second.name +
                                "'. Only the predictions and labels inputs are supported for fused CustomLoss gradients.");
        }
        clonedNodes[srcNodeIndex] = replacementIt->second;
        return replacementIt->second;
    }

    auto cloneRef = [&](uint32_t maybeNodeIndex) -> uint32_t {
        if (maybeNodeIndex == UINT32_MAX) {
            return UINT32_MAX;
        }
        return cloneExpressionNodeWithInputReplacements(
            src, maybeNodeIndex, dst, inputReplacements, srcInputBySlot, cudaKernelExpressionOffset, clonedNodes);
    };

    // Every node reference is remapped (ROPE's and attention's auxiliary ones too): one left as a source index would
    // make the clone read an unrelated destination node.
    ExprNode cloned = srcNode;
    forEachNodeReference(cloned, [&](uint32_t& reference) { reference = cloneRef(reference); });
    if (cloned.cuda_kernel_spec_index != UINT32_MAX) {
        cloned.cuda_kernel_spec_index += cudaKernelExpressionOffset;
    }

    const uint32_t clonedIndex = static_cast<uint32_t>(dst.nodes.size());
    dst.nodes.push_back(std::move(cloned));
    clonedNodes[srcNodeIndex] = clonedIndex;
    return clonedIndex;
}

std::string customLossFusedLabelsInputName(uint32_t outputFlatIndex) {
    return "__custom_loss_fused_labels_" + std::to_string(outputFlatIndex);
}

std::string customLossFusedBatchValidityMaskInputName(uint32_t outputFlatIndex) {
    return "__custom_loss_fused_batch_validity_mask_" + std::to_string(outputFlatIndex);
}

std::string customLossFusedSeedInputName(const std::string& outputName) {
    return "__custom_loss_fused_seed_" + outputName;
}


}  // namespace

CustomLayer::CustomLayer(DynamicExpression expr,
                         const TensorPlacement& placement,
                         const std::vector<std::shared_ptr<PhysicalParameter>>& parameters,
                         bool inferenceOnly,
                         int64_t stampedId)
    : CustomLayer(std::move(expr),
                  std::vector<std::string>{"feature_input"},
                  std::vector<std::string>{"feature_output"},
                  placement,
                  parameters,
                  inferenceOnly,
                  stampedId) {}

CustomLayer::CustomLayer(DynamicExpression expr,
                         std::vector<std::string> inputNames,
                         std::vector<std::string> outputNames,
                         const TensorPlacement& placement,
                         const std::vector<std::shared_ptr<PhysicalParameter>>& parameters,
                         bool inferenceOnly,
                         int64_t stampedId)
    : CustomLayer(std::move(expr),
                  std::move(inputNames),
                  std::move(outputNames),
                  placement,
                  parameters,
                  inferenceOnly,
                  stampedId,
                  {}) {}

CustomLayer::CustomLayer(DynamicExpression expr,
                         std::vector<std::string> inputNames,
                         std::vector<std::string> outputNames,
                         const TensorPlacement& placement,
                         const std::vector<std::shared_ptr<PhysicalParameter>>& parameters,
                         bool inferenceOnly,
                         int64_t stampedId,
                         std::vector<DeclaredOutputDescriptor> declaredOutputDescriptors,
                         bool usesBatchValidity,
                         bool requiresFullBatch,
                         std::vector<bool> inputDimensionsIncludeBatch,
                         std::optional<uint32_t> fixedBatchCapacity)
    : CustomLayer(std::move(expr),
                  std::move(inputNames),
                  std::move(outputNames),
                  placement,
                  parameters,
                  inferenceOnly,
                  stampedId,
                  std::move(declaredOutputDescriptors),
                  usesBatchValidity,
                  requiresFullBatch,
                  std::move(inputDimensionsIncludeBatch),
                  fixedBatchCapacity,
                  {}) {}

CustomLayer::CustomLayer(DynamicExpression expr,
                         std::vector<std::string> inputNames,
                         std::vector<std::string> outputNames,
                         const TensorPlacement& placement,
                         const std::vector<std::shared_ptr<PhysicalParameter>>& parameters,
                         bool inferenceOnly,
                         int64_t stampedId,
                         std::vector<DeclaredOutputDescriptor> declaredOutputDescriptors,
                         bool usesBatchValidity,
                         bool requiresFullBatch,
                         std::vector<bool> inputDimensionsIncludeBatch,
                         std::optional<uint32_t> fixedBatchCapacity,
                         std::set<std::string> trustedReservedInputNames)
    : TrainableLayer(placement, inferenceOnly, stampedId),
      layerDefinitionExpression(std::move(expr)),
      batchValidityMaskEnabled(usesBatchValidity),
      fullBatchRequired(requiresFullBatch),
      inputNames(std::move(inputNames)),
      outputNames(std::move(outputNames)),
      declaredOutputDescriptors(std::move(declaredOutputDescriptors)),
      inputDimensionsIncludeBatch(std::move(inputDimensionsIncludeBatch)),
      fixedBatchCapacity(fixedBatchCapacity) {
    if (batchValidityMaskEnabled && fullBatchRequired)
        throw runtime_error("CustomLayer cannot both use batch validity and require a full batch.");
    validatePortNames(this->inputNames, "input", trustedReservedInputNames);
    validatePortNames(this->outputNames, "output");
    const std::vector<std::string>& expectedExpressionInputs = layerDefinitionExpression.getExpectedInputNames();
    if (!expectedExpressionInputs.empty()) {
        const bool expressionUsesValidityMask =
            std::find(expectedExpressionInputs.begin(), expectedExpressionInputs.end(), std::string(Thor::BATCH_VALIDITY_MASK_NAME)) !=
            expectedExpressionInputs.end();
        if (expressionUsesValidityMask != batchValidityMaskEnabled) {
            throw runtime_error(batchValidityMaskEnabled
                                    ? "CustomLayer validity-mask support requires the expression to consume Thor::BATCH_VALIDITY_MASK_NAME."
                                    : "CustomLayer expression consumes Thor::BATCH_VALIDITY_MASK_NAME without enabling validity-mask support.");
        }
    }

    if (!this->declaredOutputDescriptors.empty() && this->declaredOutputDescriptors.size() != this->outputNames.size()) {
        throw runtime_error("CustomLayer declared output descriptor count must match the number of output ports.");
    }
    if (this->inputDimensionsIncludeBatch.empty()) {
        this->inputDimensionsIncludeBatch.assign(this->inputNames.size(), false);
    } else if (this->inputDimensionsIncludeBatch.size() != this->inputNames.size()) {
        throw runtime_error("CustomLayer batch-included input flag count must match the number of input ports.");
    }
    if (this->fixedBatchCapacity.has_value() && this->fixedBatchCapacity.value() == 0) {
        throw runtime_error("CustomLayer fixed batch capacity must be non-zero.");
    }
    for (uint32_t outputPort = 0; outputPort < this->declaredOutputDescriptors.size(); ++outputPort) {
        const auto& descriptor = this->declaredOutputDescriptors[outputPort];
        for (uint64_t dimension : descriptor.featureDimensions) {
            if (dimension == 0) {
                throw runtime_error("CustomLayer declared output dimensions must be non-zero for output port '" +
                                    this->outputNames[outputPort] + "'.");
            }
        }
        if (descriptor.packedRaggedByPartition.has_value()) {
            const PackedRaggedOutputGeometry& packed = descriptor.packedRaggedByPartition.value();
            if (descriptor.dimensionsIncludeBatch || this->fixedBatchCapacity.has_value() ||
                descriptor.featureDimensions.empty() || packed.maxValuesPerRow == 0 ||
                descriptor.featureDimensions.front() != packed.maxValuesPerRow ||
                packed.offsetsPort >= this->inputNames.size() || packed.raggedInputs.empty()) {
                throw runtime_error("CustomLayer packed-ragged output declaration has invalid semantic geometry or offsets port.");
            }
            // The output must name the same physical partition as at least
            // one declared values input with its exact semantic M. This is
            // how Q's partition is distinguished from the independent KV one.
            bool outputPartitionIsBound = false;
            for (const PackedRaggedInputGeometry& input : packed.raggedInputs) {
                outputPartitionIsBound |= input.offsetsPort == packed.offsetsPort &&
                                          input.maxValuesPerRow == packed.maxValuesPerRow;
                if (input.valuesPort >= this->inputNames.size() || input.offsetsPort >= this->inputNames.size() ||
                    input.valuesPort == input.offsetsPort || input.maxValuesPerRow == 0 ||
                    !this->inputDimensionsIncludeBatch[input.valuesPort] ||
                    !this->inputDimensionsIncludeBatch[input.offsetsPort]) {
                    throw runtime_error("CustomLayer packed-ragged input declaration requires distinct physical values/offsets ports and M.");
                }
            }
            if (!outputPartitionIsBound) {
                throw runtime_error("CustomLayer packed-ragged output must inherit an explicitly bound values partition and semantic M.");
            }
            // Each declared values port is packed [B*M, ...] on the partition of its offsets port (checked again at
            // connection), which is what a fanout feeding it needs to sum only the active rows.
            std::vector<PackedRowsInputPort> ports;
            for (const PackedRaggedInputGeometry& input : packed.raggedInputs)
                ports.push_back(PackedRowsInputPort{input.valuesPort, input.offsetsPort, 0});
            declarePackedRowsInputs(ports);
        }
    }

    for (uint32_t i = 0; i < this->inputNames.size(); ++i) {
        const auto [it, inserted] = inputNameToPort.emplace(this->inputNames[i], i);
        if (!inserted) {
            throw runtime_error("Duplicate CustomLayer input name: " + this->inputNames[i]);
        }
    }

    for (uint32_t i = 0; i < this->outputNames.size(); ++i) {
        const auto [it, inserted] = outputNameToPort.emplace(this->outputNames[i], i);
        if (!inserted) {
            throw runtime_error("Duplicate CustomLayer output name: " + this->outputNames[i]);
        }
    }

    for (const auto& param : parameters) {
        const string& paramName = param->getName();
        if (paramName.empty())
            throw runtime_error("CustomLayer parameter name cannot be empty.");

        if (paramName.length() >= 2 && paramName[0] == '_' && paramName[1] == '_') {
            throw runtime_error("CustomLayer parameter names cannot start with __ that is reserved. Parameter name " + paramName +
                                " is illegal.");
        }

        if (inputNameToPort.contains(paramName)) {
            throw runtime_error("CustomLayer parameter name collides with an input port name: " + paramName);
        }

        if (outputNameToPort.contains(paramName)) {
            throw runtime_error("CustomLayer parameter name collides with an output port name: " + paramName);
        }

        param->informExpressionBased();
        addParameter(param);  // verifies parameter name uniqueness
    }
}

void CustomLayer::validatePortNames(const std::vector<std::string>& names,
                                    const std::string& what,
                                    const std::set<std::string>& trustedReservedNames) {
    if (names.empty()) {
        throw runtime_error("CustomLayer requires at least one " + what + " port.");
    }

    for (const std::string& trustedName : trustedReservedNames) {
        if (trustedName.length() < 2 || trustedName[0] != '_' || trustedName[1] != '_') {
            throw runtime_error("CustomLayer trusted internal port names must use the reserved __ prefix: " + trustedName);
        }
    }

    std::set<std::string> seen;
    for (const std::string& name : names) {
        if (name.empty()) {
            throw runtime_error("CustomLayer " + what + " port name cannot be empty.");
        }
        if (name.length() >= 2 && name[0] == '_' && name[1] == '_' && !trustedReservedNames.contains(name)) {
            throw runtime_error("CustomLayer " + what + " port names cannot start with __ that is reserved. Name " + name + " is illegal.");
        }
        if (!seen.insert(name).second) {
            throw runtime_error("Duplicate CustomLayer " + what + " port name: " + name);
        }
    }

    for (const std::string& trustedName : trustedReservedNames) {
        if (!seen.contains(trustedName)) {
            throw runtime_error("CustomLayer trusted internal port name is not present in the declared " + what + " ports: " + trustedName);
        }
    }
}

uint32_t CustomLayer::inputFlatIndex(uint32_t applicationIndex, uint32_t inputPortIndex) const {
    THOR_THROW_IF_FALSE(inputPortIndex < inputNames.size());
    return applicationIndex * inputNames.size() + inputPortIndex;
}

uint32_t CustomLayer::outputFlatIndex(uint32_t applicationIndex, uint32_t outputPortIndex) const {
    THOR_THROW_IF_FALSE(outputPortIndex < outputNames.size());
    return applicationIndex * outputNames.size() + outputPortIndex;
}

CustomLayer::DecodedConnection CustomLayer::decodeInputConnectionType(int connectionType) const {
    if (connectionType < 0) {
        throw runtime_error("CustomLayer input connection type out of range.");
    }
    const uint32_t encoded = static_cast<uint32_t>(connectionType);
    return DecodedConnection{encoded / static_cast<uint32_t>(inputNames.size()), encoded % static_cast<uint32_t>(inputNames.size())};
}

CustomLayer::DecodedConnection CustomLayer::decodeOutputConnectionType(int connectionType) const {
    if (connectionType < 0) {
        throw runtime_error("CustomLayer output connection type out of range.");
    }
    const uint32_t encoded = static_cast<uint32_t>(connectionType);
    return DecodedConnection{encoded / static_cast<uint32_t>(outputNames.size()), encoded % static_cast<uint32_t>(outputNames.size())};
}

uint32_t CustomLayer::primaryInputFlatIndex(uint32_t applicationIndex) const {
    if (applicationIndex >= applications.size()) {
        throw runtime_error("CustomLayer application index out of range.");
    }

    for (uint32_t inputPort = 0; inputPort < inputNames.size(); ++inputPort) {
        const uint32_t flat = inputFlatIndex(applicationIndex, inputPort);
        if (flat < featureInputs.size() && featureInputs[flat].has_value()) {
            return flat;
        }
    }
    throw runtime_error("CustomLayer requires at least one connected input port before execution.");
}

Stream& CustomLayer::computeStream(uint32_t applicationIndex) {
    const uint32_t flat = primaryInputFlatIndex(applicationIndex);
    THOR_THROW_IF_FALSE(flat < streams.size());
    return streams[flat];
}

const Stream& CustomLayer::computeStream(uint32_t applicationIndex) const {
    const uint32_t flat = primaryInputFlatIndex(applicationIndex);
    THOR_THROW_IF_FALSE(flat < streams.size());
    return streams[flat];
}

Stream& CustomLayer::computeStream() { return computeStream(0); }

const Stream& CustomLayer::computeStream() const { return computeStream(0); }

void CustomLayer::ensureApplicationStorageAllocated(uint32_t applicationIndex) {
    if (applications.size() <= applicationIndex) {
        applications.resize(applicationIndex + 1);
    }
    if (applications[applicationIndex].forwardInputReadyEvents.size() < inputNames.size()) {
        applications[applicationIndex].forwardInputReadyEvents.resize(inputNames.size());
    }

    const size_t requiredInputs = static_cast<size_t>(applicationIndex + 1) * inputNames.size();
    const size_t requiredOutputs = static_cast<size_t>(applicationIndex + 1) * outputNames.size();

    if (featureInputs.size() < requiredInputs)
        featureInputs.resize(requiredInputs, std::nullopt);
    if (errorOutputs.size() < requiredInputs)
        errorOutputs.resize(requiredInputs, std::nullopt);
    if (previousLayers.size() < requiredInputs)
        previousLayers.resize(requiredInputs, std::nullopt);
    if (streams.size() < requiredInputs)
        streams.resize(requiredInputs);
    if (featureInputsConnectedForPorts.size() < requiredInputs)
        featureInputsConnectedForPorts.resize(requiredInputs, std::nullopt);
    if (errorOutputsConnectedForPorts.size() < requiredInputs)
        errorOutputsConnectedForPorts.resize(requiredInputs, std::nullopt);

    if (featureOutputs.size() < requiredOutputs)
        featureOutputs.resize(requiredOutputs, std::nullopt);
    if (errorInputs.size() < requiredOutputs)
        errorInputs.resize(requiredOutputs, std::nullopt);
    if (nextLayers.size() < requiredOutputs)
        nextLayers.resize(requiredOutputs, std::nullopt);
    if (featureOutputsConnectedForPorts.size() < requiredOutputs)
        featureOutputsConnectedForPorts.resize(requiredOutputs, std::nullopt);
    if (errorInputsConnectedForPorts.size() < requiredOutputs)
        errorInputsConnectedForPorts.resize(requiredOutputs, std::nullopt);
}

void CustomLayer::ensurePortStorageAllocated() { ensureApplicationStorageAllocated(0); }

bool CustomLayer::applicationHasAllInputPortsConnected(uint32_t applicationIndex) const {
    if (applicationIndex >= applications.size()) {
        return false;
    }

    for (uint32_t inputPort = 0; inputPort < inputNames.size(); ++inputPort) {
        const uint32_t flat = inputFlatIndex(applicationIndex, inputPort);
        if (flat >= featureInputs.size() || !featureInputs[flat].has_value()) {
            return false;
        }
    }

    return true;
}

void CustomLayer::requireApplicationInputInterfaceConnected(uint32_t applicationIndex) const {
    if (applicationHasAllInputPortsConnected(applicationIndex)) {
        return;
    }

    std::string missingPorts;
    if (applicationIndex >= applications.size()) {
        missingPorts = "<entire interface>";
    } else {
        for (uint32_t inputPort = 0; inputPort < inputNames.size(); ++inputPort) {
            const uint32_t flat = inputFlatIndex(applicationIndex, inputPort);
            if (flat >= featureInputs.size() || !featureInputs[flat].has_value()) {
                if (!missingPorts.empty()) {
                    missingPorts += ", ";
                }
                missingPorts += inputNames[inputPort];
            }
        }
    }

    throw runtime_error("CustomLayer cannot construct an output tensor for application " + std::to_string(applicationIndex) +
                        " until every input port in that interface is connected. Missing input port(s): " + missingPorts + ".");
}

void CustomLayer::clearForwardArrivalBookkeeping(uint32_t applicationIndex) {
    THOR_THROW_IF_FALSE(applicationIndex < applications.size());
    ApplicationState& app = applications[applicationIndex];
    app.allForwardInputTensorIds.clear();
    app.stillWaitingForForwardInputTensorIds.clear();
    app.forwardRanThisPass = false;
    app.forwardVariantThisPass.reset();
    app.currentValidExampleCount = 0;
    app.batchCardinalitySet = false;

    for (uint32_t inputPort = 0; inputPort < inputNames.size(); ++inputPort) {
        const uint32_t flat = inputFlatIndex(applicationIndex, inputPort);
        if (flat < featureInputs.size() && featureInputs[flat].has_value()) {
            app.allForwardInputTensorIds.insert(featureInputs[flat].value().getTensorId());
        }
    }
    app.stillWaitingForForwardInputTensorIds = app.allForwardInputTensorIds;
}

void CustomLayer::clearForwardArrivalBookkeeping() {
    for (uint32_t app = 0; app < applications.size(); ++app) {
        clearForwardArrivalBookkeeping(app);
    }
}

void CustomLayer::clearBackwardArrivalBookkeeping(uint32_t applicationIndex) {
    THOR_THROW_IF_FALSE(applicationIndex < applications.size());
    ApplicationState& app = applications[applicationIndex];
    app.allBackwardErrorInputTensorIds.clear();
    app.stillWaitingForBackwardErrorInputTensorIds.clear();
    app.backwardRanThisPass = false;

    if (app.backwardGradientPatternCompiled) {
        // Once compileImpl() has run, the expected incoming-gradient set is fixed for each
        // application. Runtime backward() should only wait for that compile-time pattern;
        // missing output ports are known to never send gradients for this application.
        app.allBackwardErrorInputTensorIds = app.expectedBackwardErrorInputTensorIds;
    } else {
        // During connection/compile setup, derive the same pattern from currently connected
        // downstream error inputs. compileImpl() snapshots it into expectedBackwardErrorInputTensorIds.
        for (uint32_t outputPort = 0; outputPort < outputNames.size(); ++outputPort) {
            const uint32_t flat = outputFlatIndex(applicationIndex, outputPort);
            if (flat < errorInputs.size() && errorInputs[flat].has_value()) {
                app.allBackwardErrorInputTensorIds.insert(errorInputs[flat].value().getTensorId());
            }
        }
    }

    app.stillWaitingForBackwardErrorInputTensorIds = app.allBackwardErrorInputTensorIds;
}

void CustomLayer::clearBackwardArrivalBookkeeping() {
    for (uint32_t app = 0; app < applications.size(); ++app) {
        clearBackwardArrivalBookkeeping(app);
    }
    numBackwardApplicationsCompletedThisPass = 0;
    effectiveBatchSizeByParameterName.clear();
}

bool CustomLayer::applicationHasAnyDownstreamBackprop(uint32_t applicationIndex) const {
    if (applicationIndex >= applications.size()) {
        return false;
    }
    for (uint32_t outputPort = 0; outputPort < outputNames.size(); ++outputPort) {
        const uint32_t flat = outputFlatIndex(applicationIndex, outputPort);
        if (flat < errorInputs.size() && errorInputs[flat].has_value()) {
            return true;
        }
    }
    return false;
}

CustomLayer::StampedExecutionVariant& CustomLayer::stampedVariant(uint32_t applicationIndex,
                                                                  DynamicExpressionVariantId variantId) {
    if (applicationIndex >= applications.size()) {
        throw runtime_error("CustomLayer execution variant requested for an invalid application index.");
    }
    auto it = applications[applicationIndex].stampedVariants.find(variantId);
    if (it == applications[applicationIndex].stampedVariants.end()) {
        throw runtime_error("CustomLayer application " + std::to_string(applicationIndex) +
                            " has no stamped execution variant " + std::to_string(variantId) + ".");
    }
    return it->second;
}

CustomLayer::StampedPlansForDiagnostics CustomLayer::stampedPlansForDiagnostics(bool evaluation) const {
    StampedPlansForDiagnostics plans;
    if (applications.empty()) {
        return plans;
    }
    const ApplicationState& app = applications.front();
    DynamicExpressionVariantId wanted = activeTrainingVariantId;
    if (evaluation && app.evaluationVariantId.has_value()) {
        wanted = app.evaluationVariantId.value();
    }
    auto it = app.stampedVariants.find(wanted);
    if (it == app.stampedVariants.end()) {
        if (app.stampedVariants.size() != 1) {
            return plans;
        }
        it = app.stampedVariants.begin();
    }
    const StampedExecutionVariant& variant = it->second;
    plans.forward = variant.forward;
    plans.backward = variant.genericSharedBackwardClear != nullptr ? variant.genericSharedBackwardClear
                     : variant.nativeSharedBackward != nullptr     ? variant.nativeSharedBackward
                                                                   : variant.backwardError;
    plans.backward_runtime_scalars = variant.fusedOptimizerRuntimeScalars;
    const auto fusionIn = [&](Pass pass, const std::shared_ptr<StampedExecutionPlan>& plan) {
        const auto fused = fusions.find(pass);
        return fused != fusions.end() && fused->second.plan == plan ? fused->second.fusion : nullptr;
    };
    plans.forward_fusion = fusionIn(evaluation ? Pass::Evaluation : Pass::Training, plans.forward);
    plans.backward_fusion = fusionIn(Pass::Backward, plans.backward);
    if (fp8WeightCopies != nullptr)
        plans.fp8_weights = fp8WeightCopies->plan;
    return plans;
}

const CustomLayer::StampedExecutionVariant& CustomLayer::stampedVariant(uint32_t applicationIndex,
                                                                        DynamicExpressionVariantId variantId) const {
    if (applicationIndex >= applications.size()) {
        throw runtime_error("CustomLayer execution variant requested for an invalid application index.");
    }
    auto it = applications[applicationIndex].stampedVariants.find(variantId);
    if (it == applications[applicationIndex].stampedVariants.end()) {
        throw runtime_error("CustomLayer application " + std::to_string(applicationIndex) +
                            " has no stamped execution variant " + std::to_string(variantId) + ".");
    }
    return it->second;
}

CustomLayer::StampedExecutionVariant& CustomLayer::backwardVariantForApplication(uint32_t applicationIndex) {
    ApplicationState& app = applications.at(applicationIndex);
    if (!app.forwardVariantThisPass.has_value()) {
        throw runtime_error("CustomLayer backward requires a forward execution variant for the current pass.");
    }
    StampedExecutionVariant& variant = stampedVariant(applicationIndex, app.forwardVariantThisPass.value());
    if (!variant.supportsBackward) {
        throw runtime_error("CustomLayer execution variant " + std::to_string(app.forwardVariantThisPass.value()) +
                            " does not support backward execution.");
    }
    return variant;
}

const CustomLayer::StampedExecutionVariant& CustomLayer::backwardVariantForApplication(uint32_t applicationIndex) const {
    const ApplicationState& app = applications.at(applicationIndex);
    if (!app.forwardVariantThisPass.has_value()) {
        throw runtime_error("CustomLayer backward requires a forward execution variant for the current pass.");
    }
    const StampedExecutionVariant& variant = stampedVariant(applicationIndex, app.forwardVariantThisPass.value());
    if (!variant.supportsBackward) {
        throw runtime_error("CustomLayer execution variant " + std::to_string(app.forwardVariantThisPass.value()) +
                            " does not support backward execution.");
    }
    return variant;
}

void CustomLayer::setActiveTrainingExecutionVariant(DynamicExpressionVariantId variantId) {
    if (isCompiled() && !isStartOfForward) {
        // Forward-only validation/inference clears each application's recorded
        // variant without running backward. Permit a stage-boundary switch in
        // that drained state, but reject any training forward that still owns a
        // matching backward pass.
        const bool trainingForwardAwaitingBackward =
            std::any_of(applications.begin(), applications.end(), [](const ApplicationState& app) {
                return app.forwardVariantThisPass.has_value();
            });
        if (trainingForwardAwaitingBackward) {
            throw runtime_error("CustomLayer training execution variant may only change between drained execution passes.");
        }
    }

    if (isCompiled()) {
        for (uint32_t applicationIndex = 0; applicationIndex < applications.size(); ++applicationIndex) {
            const StampedExecutionVariant& variant = stampedVariant(applicationIndex, variantId);
            if (!variant.supportsBackward) {
                throw runtime_error("CustomLayer execution variant " + std::to_string(variantId) +
                                    " does not support training backward execution.");
            }
        }
    }

    if (activeTrainingVariantId != variantId) {
        activeTrainingVariantId = variantId;
        ++plansChanged;
    }
}

void CustomLayer::recordEffectiveParameterBatchSizeForApplication(uint32_t applicationIndex, uint32_t batchSize) {
    if (applicationIndex >= applications.size()) {
        return;
    }

    const StampedExecutionVariant& variant = backwardVariantForApplication(applicationIndex);
    if (trainingUpdateDiagnosticsEnabled()) {
        std::fprintf(stderr,
                     "THOR_TRAINING_UPDATE_DIAGNOSTIC layer=%s app=%u record_effective_batch batch=%u active_parameters=%s fused_parameters=%s before=%s\n",
                     diagnosticLabel().c_str(),
                     applicationIndex,
                     batchSize,
                     joinNames(variant.activeParameterTargetNames).c_str(),
                     joinNames(variant.optimizerUpdateFusedParameterNames).c_str(),
                     joinNames(effectiveBatchSizeByParameterName).c_str());
    }
    for (const std::string& parameterName : variant.activeParameterTargetNames) {
        if (variant.optimizerUpdateFusedParameterNames.contains(parameterName)) {
            continue;
        }
        effectiveBatchSizeByParameterName[parameterName] += batchSize;
    }
    if (trainingUpdateDiagnosticsEnabled()) {
        std::fprintf(stderr,
                     "THOR_TRAINING_UPDATE_DIAGNOSTIC layer=%s app=%u record_effective_batch after=%s\n",
                     diagnosticLabel().c_str(),
                     applicationIndex,
                     joinNames(effectiveBatchSizeByParameterName).c_str());
    }
}

bool CustomLayer::applicationHasConditionalBackwardVariant(uint32_t applicationIndex) const {
    if (applicationIndex >= applications.size()) {
        return false;
    }
    const ApplicationState& app = applications[applicationIndex];
    if (app.forwardPrepared == nullptr) {
        return false;
    }

    for (DynamicExpressionVariantId variantId : app.forwardPrepared->executionVariantIds()) {
        if (!app.forwardPrepared->executionVariantSupportsBackward(variantId)) {
            continue;
        }
        if (app.forwardPrepared->equationForVariant(variantId).physicalOutputs().isConditional()) {
            return true;
        }
    }
    return false;
}

void CustomLayer::findEmbeddingTableParameters(uint32_t applicationIndex) {
    if (isInferenceOnly() || applicationIndex >= applications.size()) {
        return;
    }
    const ApplicationState& app = applications[applicationIndex];
    if (app.forwardPrepared == nullptr) {
        return;
    }

    std::unordered_set<std::string> trainingParameterNames;
    for (const auto& parameter : parameters) {
        if (parameter != nullptr && parameter->isTrainingEnabled()) {
            trainingParameterNames.insert(parameter->getName());
        }
    }
    if (trainingParameterNames.empty()) {
        return;
    }

    // Every EMBEDDING_LOOKUP whose table is an input named for a training parameter, in each backward-capable variant
    // (a conditional's predicate and branches included).
    std::function<void(const PhysicalOutputs&)> scan = [&](const PhysicalOutputs& outputs) {
        if (outputs.conditional) {
            scan(outputs.conditional->predicate);
            scan(outputs.conditional->then_branch);
            scan(outputs.conditional->else_branch);
        }
        if (!outputs.expr) {
            return;
        }
        const PhysicalExpression& expr = *outputs.expr;
        for (const ExprNode& node : expr.nodes) {
            if (node.op != ExprOp::EMBEDDING_LOOKUP || node.rhs >= expr.nodes.size() ||
                expr.nodes[node.rhs].op != ExprOp::INPUT) {
                continue;
            }
            for (const NamedInput& input : expr.inputs) {
                if (input.slot == expr.nodes[node.rhs].input_slot && trainingParameterNames.contains(input.name)) {
                    embeddingTableParameterNames.insert(input.name);
                }
            }
        }
    };
    for (DynamicExpressionVariantId variantId : app.forwardPrepared->executionVariantIds()) {
        if (app.forwardPrepared->executionVariantSupportsBackward(variantId)) {
            scan(app.forwardPrepared->equationForVariant(variantId).physicalOutputs());
        }
    }
}

void CustomLayer::requireEmbeddingTableRouteSupport(uint32_t applicationIndex) {
    std::string tableNames;
    for (const auto& parameter : parameters) {
        if (parameter != nullptr && embeddingTableParameterNames.contains(parameter->getName())) {
            tableNames += (tableNames.empty() ? "'" : ", '") + parameter->getName() + "'";
        }
    }
    auto refuse = [&](const std::string& what) {
        throw runtime_error(getLayerType() + " trains the table of an EMBEDDING_LOOKUP (" + tableNames +
                            ") through Thor's embedding backward, which does not support " + what +
                            " yet. Use an Embedding layer for the table.");
    };

    if (applications.size() != 1) {
        refuse("a layer that is applied more than once");
    }
    if (wantsNativeSharedBackwardPlan() || executesNativeSharedBackwardPlan()) {
        refuse("a native shared backward plan");
    }
    if (applicationHasConditionalBackwardVariant(applicationIndex)) {
        refuse("a conditional expression");
    }
    uint32_t backwardVariants = 0;
    for (DynamicExpressionVariantId variantId : applications[applicationIndex].forwardPrepared->executionVariantIds()) {
        backwardVariants += applications[applicationIndex].forwardPrepared->executionVariantSupportsBackward(variantId) ? 1 : 0;
    }
    if (backwardVariants != 1) {
        refuse("more than one execution variant with a backward");
    }
    if (!packedRowsInputPorts.empty()) {
        refuse("ragged (packed-rows) inputs");
    }
    for (const auto& parameter : parameters) {
        if (parameter != nullptr && embeddingTableParameterNames.contains(parameter->getName()) && parameter->hasConstraints()) {
            refuse("a constraint on the table");
        }
    }
    if (!gradientUpdateStream.has_value()) {
        throw runtime_error(getLayerType() + " embedding table (" + tableNames + ") requires a gradient-update stream.");
    }
}

bool CustomLayer::canFuseOptimizerUpdatesForApplication(uint32_t applicationIndex) const {
    // Dense optimizer-update fusion is only correct for a single application with one
    // equation-bound feature input. Multi-application layers and expressions with multiple
    // mathematical feature inputs share materialized gradient buffers across applications/ports
    // and need the explicit overwrite-then-accumulate path below so effective batch-size
    // accounting and shared parameter accumulation stay well-defined.
    //
    // A declared input that is present only in preForwardOnlyInputs() is different: it is a
    // structural/runtime dependency, not an input to the differentiable equation. Ragged
    // specializations use such ports for row-partition offsets. Those ports must not disable
    // optimizer fusion merely because they make the physical layer interface multi-port.
    if (applicationIndex != 0 || applications.size() != 1 || applicationIndex >= applications.size()) {
        return false;
    }

    const ApplicationState& app = applications[applicationIndex];
    if (app.forwardPrepared == nullptr) {
        return false;
    }

    uint32_t equationBoundFeatureInputs = 0;
    for (const std::string& inputName : inputNames) {
        if (app.forwardPrepared->preForwardOnlyInputs().contains(inputName)) {
            continue;
        }
        if (!app.forwardPrepared->stampInputs().contains(inputName)) {
            // validatePreparedExpressionInputs() should already make this impossible, but
            // optimizer-fusion eligibility is deliberately conservative.
            return false;
        }
        ++equationBoundFeatureInputs;
    }
    if (equationBoundFeatureInputs != 1) {
        return false;
    }

    // The dense optimizer fusion surface consumes one flat gradient Expression. A graph-level
    // conditional backward is intentionally represented as a conditional PhysicalOutputs tree,
    // so keep the parameter gradient materialized and use the ordinary optimizer update path.
    // This is a correctness-preserving fallback; the conditional VJP itself remains fully fused
    // within each selected branch.
    return !applicationHasConditionalBackwardVariant(applicationIndex);
}

bool CustomLayer::applicationHasFusedCustomLossGradient(uint32_t applicationIndex) const {
    return applicationIndex < applications.size() && !applications[applicationIndex].fusedCustomLossGradientsByOutput.empty();
}

uint32_t CustomLayer::getNumFusedCustomLossGradients() const {
    return static_cast<uint32_t>(fusedCustomLossGradientByOutputFlatIndex.size());
}

#ifdef THOR_DEBUG
std::optional<CustomLayer::GenericSharedBackwardDebugDiagnostic>
CustomLayer::genericSharedBackwardDebugDiagnostic(uint32_t applicationIndex) const {
    if (applicationIndex >= applications.size()) {
        return std::nullopt;
    }
    const ApplicationState& app = applications[applicationIndex];
    if (!app.forwardVariantThisPass.has_value()) {
        return std::nullopt;
    }
    const auto variantIt = app.stampedVariants.find(app.forwardVariantThisPass.value());
    if (variantIt == app.stampedVariants.end()) {
        return std::nullopt;
    }
    const StampedExecutionVariant& variant = variantIt->second;
    if (variant.genericSharedBackwardClear == nullptr) {
        return std::nullopt;
    }

    return GenericSharedBackwardDebugDiagnostic{
        .clearStageKindNames = variant.genericSharedBackwardClear->stageKindNames(),
        .clearStageDependencyIndices = variant.genericSharedBackwardClear->stageDependencyIndices(),
        .clearExecutionCount = variant.genericSharedBackwardClearExecutionCount,
        .accumulateExecutionCount = variant.genericSharedBackwardAccumulateExecutionCount,
    };
}
#endif

bool CustomLayer::registerFusedCustomLossGradient(const Tensor& predictions,
                                                 const Tensor& labels,
                                                 DynamicExpression gradientExpression,
                                                 std::string predictionsName,
                                                 std::string labelsName,
                                                 std::string gradientName,
                                                 const Tensor& batchValidityMask,
                                                 std::string batchValidityMaskName,
                                                 Loss* ownerLoss) {
    if (isInferenceOnly()) {
        return false;
    }

    ensurePortStorageAllocated();

    std::optional<uint32_t> matchedFlatIndex;
    for (uint32_t flat = 0; flat < featureOutputs.size(); ++flat) {
        if (featureOutputs[flat].has_value() && featureOutputs[flat].value() == predictions) {
            if (matchedFlatIndex.has_value()) {
                return false;
            }
            matchedFlatIndex = flat;
        }
    }

    if (!matchedFlatIndex.has_value()) {
        return false;
    }
    if (fusedCustomLossGradientByOutputFlatIndex.contains(matchedFlatIndex.value())) {
        return false;
    }

    THOR_THROW_IF_FALSE(batchValidityMask.isInitialized());
    THOR_THROW_IF_FALSE(batchValidityMask.getDataType() == DataType::FP32);
    THOR_THROW_IF_FALSE(batchValidityMask.getPlacement() == predictions.getPlacement());
    const std::vector<uint64_t> maskDimensions = batchValidityMask.getDimensions();
    const std::vector<uint64_t> predictionDimensions = predictions.getDimensions();
    THOR_THROW_IF_FALSE(maskDimensions.size() == predictionDimensions.size());
    THOR_THROW_IF_FALSE(!predictionDimensions.empty());
    THOR_THROW_IF_FALSE(maskDimensions.front() == predictionDimensions.front());
    for (size_t axis = 1; axis < maskDimensions.size(); ++axis)
        THOR_THROW_IF_FALSE(maskDimensions[axis] == 1 || maskDimensions[axis] == predictionDimensions[axis]);

    FusedCustomLossGradient fused{predictions,
                                  labels,
                                  std::move(gradientExpression),
                                  std::move(predictionsName),
                                  std::move(labelsName),
                                  std::move(gradientName),
                                  batchValidityMask,
                                  std::move(batchValidityMaskName),
                                  customLossFusedLabelsInputName(matchedFlatIndex.value()),
                                  customLossFusedBatchValidityMaskInputName(matchedFlatIndex.value()),
                                  ownerLoss};
    fusedCustomLossGradientByOutputFlatIndex.emplace(matchedFlatIndex.value(), std::move(fused));
    if (isCompiled()) {
        // The compiled backward reads this output's error input; it must be rebuilt to take the loss's gradient inline.
        recompileBeforeNextForward = true;
    }
    return true;
}

bool CustomLayer::unregisterFusedCustomLossGradient(const Tensor& predictions) {
    if (isInferenceOnly() || isCompiled()) {
        return false;
    }

    ensurePortStorageAllocated();

    std::optional<uint32_t> matchedFlatIndex;
    for (uint32_t flat = 0; flat < featureOutputs.size(); ++flat) {
        if (featureOutputs[flat].has_value() && featureOutputs[flat].value() == predictions) {
            if (matchedFlatIndex.has_value()) {
                return false;
            }
            matchedFlatIndex = flat;
        }
    }

    if (!matchedFlatIndex.has_value()) {
        return false;
    }
    return fusedCustomLossGradientByOutputFlatIndex.erase(matchedFlatIndex.value()) != 0;
}

BackwardBuildResult CustomLayer::buildBackwardOutputsForApplication(
    uint32_t applicationIndex,
    DynamicExpressionVariantId variantId,
    const std::vector<std::string>& wrtNames,
    bool accumulateGradOutputs) {
    GradientAccumulationTargets accumulateWrtNames;
    if (accumulateGradOutputs) {
        accumulateWrtNames.insert(wrtNames.begin(), wrtNames.end());
    }
    return buildBackwardOutputsForApplication(applicationIndex, variantId, wrtNames, accumulateWrtNames);
}

BackwardBuildResult CustomLayer::buildBackwardOutputsForApplication(
    uint32_t applicationIndex,
    DynamicExpressionVariantId variantId,
    const std::vector<std::string>& wrtNames,
    const GradientAccumulationTargets& accumulateWrtNames) {
    BackwardBuildResult build = buildBackwardOutputsForApplicationImpl(applicationIndex, variantId, wrtNames, accumulateWrtNames);
    applyFp8BlockGradientCopies(build.outputs);  // shareFp8BlockGradientCopiesBeforeCompile
    releaseDistinctStorageOfSharedInputGradients(build.outputs, applicationIndex);
    return build;
}

void CustomLayer::releaseDistinctStorageOfSharedInputGradients(PhysicalOutputs& outputs, uint32_t applicationIndex) const {
    if (outputs.conditional) {
        releaseDistinctStorageOfSharedInputGradients(outputs.conditional->then_branch, applicationIndex);
        releaseDistinctStorageOfSharedInputGradients(outputs.conditional->else_branch, applicationIndex);
    }
    // Each input gradient output's tensor (the upstream layer's error input).
    std::unordered_map<std::string, uint64_t> tensorIdByOutputName;
    for (uint32_t inputPort = 0; inputPort < inputNames.size(); ++inputPort) {
        const uint32_t flat = inputFlatIndex(applicationIndex, inputPort);
        if (flat < errorOutputs.size() && errorOutputs[flat].has_value()) {
            tensorIdByOutputName.emplace(errorOutputNameForInput(inputPort), errorOutputs[flat].value().getTensorId());
        }
    }
    // Outputs of one node into one tensor.
    std::map<std::pair<uint32_t, uint64_t>, uint32_t> outputsByNodeAndTensor;
    for (const NamedOutput& output : outputs.outputs) {
        auto tensorIt = tensorIdByOutputName.find(output.name);
        if (tensorIt != tensorIdByOutputName.end()) {
            ++outputsByNodeAndTensor[{output.node_idx, tensorIt->second}];
        }
    }
    for (NamedOutput& output : outputs.outputs) {
        auto tensorIt = tensorIdByOutputName.find(output.name);
        if (tensorIt != tensorIdByOutputName.end() && outputsByNodeAndTensor[{output.node_idx, tensorIt->second}] > 1) {
            output.materialization.require_distinct_storage = false;
        }
    }
}

BackwardBuildResult CustomLayer::buildBackwardOutputsForApplicationImpl(
    uint32_t applicationIndex,
    DynamicExpressionVariantId variantId,
    const std::vector<std::string>& wrtNames,
    const GradientAccumulationTargets& accumulateWrtNames) {
    ApplicationState& app = applications[applicationIndex];

    PreparedDynamicExpression::ShapeMap forwardInputDims;
    for (const auto& [name, tensor] : app.forwardPrepared->stampInputs()) {
        forwardInputDims[name] = tensor.getDimensions();
    }

    std::unordered_map<std::string, DataType> upstreamInputDTypesByOutput;
    upstreamInputDTypesByOutput.reserve(app.upstreamInputNamesByOutput.size() + app.fusedCustomLossGradientsByOutput.size());
    for (const auto& [outputName, upstreamInputName] : app.upstreamInputNamesByOutput) {
        (void)upstreamInputName;
        auto outputPortIt = outputNameToPort.find(outputName);
        if (outputPortIt == outputNameToPort.end()) {
            throw runtime_error("CustomLayer backward dtype discovery found unknown output name: " + outputName);
        }
        const uint32_t flat = outputFlatIndex(applicationIndex, outputPortIt->second);
        if (flat >= errorInputs.size() || !errorInputs[flat].has_value()) {
            throw runtime_error("CustomLayer backward dtype discovery expected a connected incoming gradient for output: " + outputName);
        }
        upstreamInputDTypesByOutput.emplace(outputName, errorInputs[flat].value().getDataType());
    }
    for (const auto& [outputName, fused] : app.fusedCustomLossGradientsByOutput) {
        // CustomLoss validates that its gradient tensor is the predictions' (isGradientDescriptorOf), in their gradient
        // dtype (BF16 for FP8 predictions), so that is the exact synthetic seed dtype.
        upstreamInputDTypesByOutput.emplace(outputName, gradientDataTypeOf(fused.predictionsTensor.getDataType()));
    }

    // Every CustomLayer contribution differentiates the same retention-aware
    // physical forward graph that the real training forward stamps. There is no
    // alternate replay graph and no per-downstream-branch AutoDiff invocation.
    // An eligible fused GELU is therefore represented as a MATMUL/GEMM carrying
    // a forward epilogue-aux provider, and every computed primal dependency is
    // reported through ForwardValueRequirement.
    PhysicalOutputs forwardOutputs =
        app.forwardPrepared->equationForVariant(variantId).physicalOutputsForTrainingBackward(
            app.forwardPrepared->stampInputs(), app.forwardPrepared->tensorScalarInputsForVariant(variantId));

    // physicalOutputsForTrainingBackward() resolves and optimizes the training
    // preview inside FusedEquation. Re-apply the CustomLayer graph-boundary
    // contract: logical promotion is a forward/compute choice and must not widen
    // the storage dtype of the gradient handed back to the physical producer.
    // A parameter's gradient keeps the dtype it is computed and stored in (parameterGradientDataTypesOf): its
    // destination, the optimizer's buffer, is made in that dtype (compileImpl), unlike a feature input's, the upstream
    // layer's error tensor. From the primary variant, as the buffer is: one buffer serves every variant.
    applyCustomLayerInputGradientStorageContractInPlace(
        forwardOutputs,
        parameterGradientDataTypesOf(app.forwardPrepared->equationForVariant(kPrimaryDynamicExpressionVariant).physicalOutputs(), parameters));

    // The forward's outputs are kept until this backward has run: where one gives its activation's gradient (ReLU, ReLU6,
    // hard tanh, ELU, SELU), it is taken there.
    const SavedForwardValueInputNames gradientsAtResults = gradientAtResultInputNames(forwardOutputs);

    if (app.fusedCustomLossGradientsByOutput.empty()) {
        if (!embeddingTableParameterNames.empty()) {
            // A table's gradient comes back as the route to the embedding backward, not as a dense `<table>_grad`.
            return buildBackwardOutputsWithEmbeddingTableGradientRoutes(forwardOutputs,
                                                                        wrtNames,
                                                                        app.upstreamInputNamesByOutput,
                                                                        upstreamInputDTypesByOutput,
                                                                        forwardInputDims,
                                                                        accumulateWrtNames);
        }
        return buildBackwardOutputsWithForwardValueRequirements(forwardOutputs,
                                                                wrtNames,
                                                                app.upstreamInputNamesByOutput,
                                                                upstreamInputDTypesByOutput,
                                                                forwardInputDims,
                                                                accumulateWrtNames,
                                                                gradientsAtResults);
    }

    if (!forwardOutputs.expr) {
        throw runtime_error("CustomLayer fused CustomLoss backward requires non-null forward expression.");
    }

    // Keep AutoDiff focused on the driving layer only.  We first build the normal
    // layer-backward graph with a synthetic upstream-gradient input for each fused
    // loss output, then inline the CustomLoss gradient expression into the resulting
    // backward expression by replacing that synthetic seed input.  This makes the
    // loss gradient an adjoint seed without adding the loss-gradient graph to the
    // primal forward graph that AutoDiff differentiates through.
    std::unordered_map<std::string, std::string> upstreamInputNamesByOutput = app.upstreamInputNamesByOutput;
    std::unordered_map<std::string, std::string> fusedSeedInputNameByOutput;
    for (const auto& [outputName, fused] : app.fusedCustomLossGradientsByOutput) {
        (void)fused;
        const std::string seedName = customLossFusedSeedInputName(outputName);
        upstreamInputNamesByOutput.emplace(outputName, seedName);
        fusedSeedInputNameByOutput.emplace(outputName, seedName);
    }

    BackwardBuildResult seededBackwardBuild = buildBackwardOutputsWithForwardValueRequirements(
        forwardOutputs,
        wrtNames,
        upstreamInputNamesByOutput,
        upstreamInputDTypesByOutput,
        forwardInputDims,
        accumulateWrtNames,
        gradientsAtResults);
    PhysicalOutputs& seededBackwardOutputs = seededBackwardBuild.outputs;
    if (!seededBackwardOutputs.expr) {
        throw runtime_error("CustomLayer fused CustomLoss backward produced a null backward expression.");
    }

    PhysicalOutputs fusedBackwardOutputs;
    fusedBackwardOutputs.expr = std::make_shared<PhysicalExpression>();
    PhysicalExpression& fusedExpr = *fusedBackwardOutputs.expr;

    std::unordered_map<std::string, uint32_t> fusedExprInputNodeByName;
    auto ensureInputNode = [&](const NamedInput& input) -> uint32_t {
        auto existing = fusedExprInputNodeByName.find(input.name);
        if (existing != fusedExprInputNodeByName.end()) {
            return existing->second;
        }
        uint32_t node = appendInputNode(fusedExpr, input);
        fusedExprInputNodeByName.emplace(input.name, node);
        return node;
    };

    auto isFusedSeedInputName = [&](const std::string& name) -> bool {
        for (const auto& [_, seedName] : fusedSeedInputNameByOutput) {
            if (seedName == name) {
                return true;
            }
        }
        return false;
    };

    // Recreate every real backward input in the final expression.  Synthetic seed
    // inputs are intentionally omitted because they are replaced by the inlined
    // CustomLoss gradient expression below.
    for (const NamedInput& input : seededBackwardOutputs.expr->inputs) {
        if (!isFusedSeedInputName(input.name)) {
            ensureInputNode(input);
        }
    }
    // The inlined loss gradient may need forward inputs that the layer-gradient
    // expression itself did not otherwise need for the requested wrt set.
    for (const NamedInput& input : forwardOutputs.expr->inputs) {
        ensureInputNode(input);
    }

    std::unordered_map<std::string, uint32_t> seedReplacementNodeByName;
    for (const auto& [outputName, fused] : app.fusedCustomLossGradientsByOutput) {
        auto seedNameIt = fusedSeedInputNameByOutput.find(outputName);
        if (seedNameIt == fusedSeedInputNameByOutput.end()) {
            throw runtime_error("CustomLayer fused CustomLoss gradient lost synthetic seed for output: " + outputName);
        }

        std::optional<uint32_t> forwardOutputNode;
        for (const NamedOutput& output : forwardOutputs.outputs) {
            if (output.name == outputName) {
                forwardOutputNode = output.node_idx;
                break;
            }
        }
        if (!forwardOutputNode.has_value()) {
            throw runtime_error("CustomLayer fused CustomLoss gradient references unknown output: " + outputName);
        }

        PreparedDynamicExpression::TensorMap gradientInputs;
        gradientInputs.emplace(fused.predictionsName, fused.predictionsTensor);
        gradientInputs.emplace(fused.labelsName, fused.labelsTensor);
        gradientInputs.emplace(fused.batchValidityMaskName, fused.batchValidityMask);

        DynamicExpressionBuild gradientBuild = fused.gradientExpression.build(gradientInputs, {}, computeStream(applicationIndex));
        if (!gradientBuild.tensor_scalar_inputs.empty()) {
            throw runtime_error("CustomLayer fused CustomLoss gradients do not support tensor-scalar runtime inputs.");
        }
        if (!gradientBuild.preallocated_outputs.empty()) {
            throw runtime_error("CustomLayer fused CustomLoss gradients must not require preallocated outputs.");
        }

        const PhysicalOutputs gradientOutputs = gradientBuild.equation->physicalOutputs();
        if (!gradientOutputs.expr) {
            throw runtime_error("CustomLayer fused CustomLoss gradient expression produced a null physical expression.");
        }

        std::optional<uint32_t> gradientOutputNode;
        for (const NamedOutput& gradientOutput : gradientOutputs.outputs) {
            if (gradientOutput.name == fused.gradientName) {
                gradientOutputNode = gradientOutput.node_idx;
                break;
            }
        }
        if (!gradientOutputNode.has_value()) {
            throw runtime_error("CustomLayer fused CustomLoss gradient expression did not produce expected output: " + fused.gradientName);
        }

        // The fused loss seed consumes the actual prediction produced by the real
        // forward.  It must never clone the prediction subtree into backward.
        uint32_t predictionNode = UINT32_MAX;
        std::string savedPredictionInputName;
        auto existingRequirementIt = std::find_if(
            seededBackwardBuild.forward_value_requirements.begin(),
            seededBackwardBuild.forward_value_requirements.end(),
            [&](const ForwardValueRequirement& requirement) {
                // A fused CustomLoss needs the actual prediction value. A Preactivation requirement at this
                // same node (a direct Conv1D fold's) is the pre-activation and must never be substituted for the
                // prediction.
                return requirement.forward_node_index == forwardOutputNode.value() &&
                       requirement.kind == ForwardValueRequirementKind::NodeOutput;
            });
        if (existingRequirementIt != seededBackwardBuild.forward_value_requirements.end()) {
            savedPredictionInputName = existingRequirementIt->backward_input_name;
        } else {
            const std::string baseName = "__thor_saved_forward_value_" + std::to_string(forwardOutputNode.value());
            savedPredictionInputName = baseName;
            for (uint32_t suffix = 1; fusedExprInputNodeByName.contains(savedPredictionInputName); ++suffix) {
                savedPredictionInputName = baseName + "_" + std::to_string(suffix);
            }
            seededBackwardBuild.forward_value_requirements.push_back(ForwardValueRequirement{
                .forward_node_index = forwardOutputNode.value(),
                .backward_input_name = savedPredictionInputName,
                .kind = ForwardValueRequirementKind::NodeOutput,
            });
        }

        auto inputNodeIt = fusedExprInputNodeByName.find(savedPredictionInputName);
        if (inputNodeIt != fusedExprInputNodeByName.end()) {
            predictionNode = inputNodeIt->second;
        } else {
            NamedInput savedPredictionInput{
                savedPredictionInputName,
                static_cast<uint32_t>(fusedExpr.inputs.size()),
                NamedInput::Kind::Tensor,
            };
            predictionNode = ensureInputNode(savedPredictionInput);
        }

        const ExprNode& sourcePrediction = forwardOutputs.expr->nodes.at(forwardOutputNode.value());
        const std::optional<DataType> predictionDType = sourcePrediction.output_dtype.has_value()
                                                            ? sourcePrediction.output_dtype
                                                            : sourcePrediction.input_tensor_dtype;
        fusedExpr.nodes.at(predictionNode).input_tensor_dtype = predictionDType;
        fusedExpr.nodes.at(predictionNode).output_dtype = predictionDType;

        const uint32_t labelsInputNode = appendTensorInputNode(fusedExpr, fused.fusedLabelsInputName);
        const uint32_t batchValidityMaskInputNode =
            appendTensorInputNode(fusedExpr, fused.fusedBatchValidityMaskInputName);

        const uint32_t gradientCudaKernelExpressionOffset = static_cast<uint32_t>(fusedExpr.cuda_kernel_expressions.size());
        fusedExpr.cuda_kernel_expressions.insert(fusedExpr.cuda_kernel_expressions.end(),
                                                gradientOutputs.expr->cuda_kernel_expressions.begin(),
                                                gradientOutputs.expr->cuda_kernel_expressions.end());

        std::unordered_map<std::string, uint32_t> gradientInputReplacements{
            {fused.predictionsName, predictionNode},
            {fused.labelsName, labelsInputNode},
            {fused.batchValidityMaskName, batchValidityMaskInputNode},
        };
        std::unordered_map<uint32_t, uint32_t> clonedGradientNodes;
        const uint32_t fusedSeedNode = cloneExpressionNodeWithInputReplacements(*gradientOutputs.expr,
                                                                                gradientOutputNode.value(),
                                                                                fusedExpr,
                                                                                gradientInputReplacements,
                                                                                inputBySlot(*gradientOutputs.expr),
                                                                                gradientCudaKernelExpressionOffset,
                                                                                clonedGradientNodes);
        seedReplacementNodeByName.emplace(seedNameIt->second, fusedSeedNode);
    }

    const uint32_t backwardCudaKernelExpressionOffset = static_cast<uint32_t>(fusedExpr.cuda_kernel_expressions.size());
    fusedExpr.cuda_kernel_expressions.insert(fusedExpr.cuda_kernel_expressions.end(),
                                            seededBackwardOutputs.expr->cuda_kernel_expressions.begin(),
                                            seededBackwardOutputs.expr->cuda_kernel_expressions.end());

    std::unordered_map<std::string, uint32_t> backwardInputReplacements;
    for (const NamedInput& input : seededBackwardOutputs.expr->inputs) {
        auto seedIt = seedReplacementNodeByName.find(input.name);
        if (seedIt != seedReplacementNodeByName.end()) {
            backwardInputReplacements.emplace(input.name, seedIt->second);
            continue;
        }

        auto inputNodeIt = fusedExprInputNodeByName.find(input.name);
        if (inputNodeIt == fusedExprInputNodeByName.end()) {
            throw runtime_error("CustomLayer fused CustomLoss backward missing real input clone for: " + input.name);
        }
        backwardInputReplacements.emplace(input.name, inputNodeIt->second);
    }

    // Equal input gradients are one node here, as AutoDiff made them, with its distinct-storage contract on the later
    // ones. Where one tensor holds them, releaseDistinctStorageOfSharedInputGradients clears it and the stamp writes the
    // value once; where each has its own tensor, the planner has their launch store the value into each.
    std::unordered_map<uint32_t, uint32_t> clonedBackwardNodes;
    fusedBackwardOutputs.outputs.reserve(seededBackwardOutputs.outputs.size());
    for (const NamedOutput& output : seededBackwardOutputs.outputs) {
        const uint32_t clonedOutputNode = cloneExpressionNodeWithInputReplacements(*seededBackwardOutputs.expr,
                                                                                   output.node_idx,
                                                                                   fusedExpr,
                                                                                   backwardInputReplacements,
                                                                                   inputBySlot(*seededBackwardOutputs.expr),
                                                                                   backwardCudaKernelExpressionOffset,
                                                                                   clonedBackwardNodes);
        fusedBackwardOutputs.outputs.push_back(NamedOutput{
            .name = output.name,
            .node_idx = clonedOutputNode,
            .materialization = output.materialization,
        });
    }

    std::sort(seededBackwardBuild.forward_value_requirements.begin(),
              seededBackwardBuild.forward_value_requirements.end(),
              [](const ForwardValueRequirement& lhs, const ForwardValueRequirement& rhs) {
                  if (lhs.conditional_branch_path != rhs.conditional_branch_path) {
                      return lhs.conditional_branch_path < rhs.conditional_branch_path;
                  }
                  if (lhs.forward_node_index != rhs.forward_node_index) {
                      return lhs.forward_node_index < rhs.forward_node_index;
                  }
                  if (lhs.kind != rhs.kind) {
                      return static_cast<uint8_t>(lhs.kind) < static_cast<uint8_t>(rhs.kind);
                  }
                  return lhs.backward_input_name < rhs.backward_input_name;
              });
    seededBackwardBuild.forward_value_requirements.erase(
        std::unique(seededBackwardBuild.forward_value_requirements.begin(),
                    seededBackwardBuild.forward_value_requirements.end(),
                    [](const ForwardValueRequirement& lhs, const ForwardValueRequirement& rhs) {
                        return lhs.conditional_branch_path == rhs.conditional_branch_path &&
                               lhs.forward_node_index == rhs.forward_node_index &&
                               lhs.kind == rhs.kind &&
                               lhs.backward_input_name == rhs.backward_input_name;
                    }),
        seededBackwardBuild.forward_value_requirements.end());

    seededBackwardBuild.outputs = std::move(fusedBackwardOutputs);
    return seededBackwardBuild;
}

// The one plan of an application's backward, which reads its error inputs alone: not where an embedding table's training
// reads them too.
void CustomLayer::letBackwardWriteOverErrorInputs(uint32_t applicationIndex, const PhysicalOutputs& backwardOutputs, ScopedPlanTemporaries& planTemporaries) const {
    if (!embeddingTableParameterNames.empty() || backwardOutputs.isConditional()) return;
    for (const auto& [name, tensor] : applications[applicationIndex].backwardAdditionalInputsByName)
        if (errorInputIdsToWriteOver.contains(tensor.getTensorId())) planTemporaries.mayWriteOver(tensor.getTensorId());
}

std::shared_ptr<StampedExecutionPlan> CustomLayer::stampBackwardForApplication(
    uint32_t applicationIndex,
    DynamicExpressionVariantId variantId,
    const BackwardBuildResult& backwardBuild,
    bool accumulateGradOutputs,
    const PreparedDynamicExpression::TensorMap& preallocatedGradOutputs,
    Stream& runStream) {
    // Census label (THOR_MEMORY_DIAGNOSTICS): what a backward plan allocates for itself.
    ScopedGpuAllocationContext allocationLabel("backward_plan: " + getLayerType());
    // The plan runs only on runStream, so its temporaries share that stream's arena with the stream's other plans.
    ScopedPlanTemporaries planTemporaries;
    ApplicationState& app = applications[applicationIndex];
    if (!backwardBuild.outputs.expr || backwardBuild.outputs.outputs.empty()) {
        return nullptr;
    }

    FusedEquation backwardEquation = FusedEquation::compile(backwardBuild.outputs, placement.getDeviceNum());

    // Differentiate the prepared forward equation, not merely the layer's externally connected inputs.
    // DynamicExpression builders may add internal stamp-time tensors (for example ragged Attention
    // synthetic row partitions and RoPE position-id buffers) that are real inputs to the physical
    // expression and therefore remain dependencies of its backward graph.
    PreparedDynamicExpression::TensorMap stampInputs = app.forwardPrepared->stampInputs();
    for (const auto& [name, tensor] : app.backwardAdditionalInputsByName) {
        stampInputs[name] = tensor;
    }
    StampedExecutionVariant& variant = stampedVariant(applicationIndex, variantId);
    if (!backwardBuild.forward_value_requirements.empty()) {
        if (variant.forward == nullptr) {
            throw runtime_error("CustomLayer saved-forward backward requires the real forward execution plan.");
        }
        bindRetainedForwardValues(backwardBuild, *variant.forward, stampInputs);
    }
    if (accumulateGradOutputs) {
        // CustomLayer builds the backward graph directly so layer-specific shape-specialized
        // autodiff rules (for example RMSNorm) can see the concrete forward input dimensions.
        // AutoDiff still represents accumulation as `wrt_grad = wrt_grad + newly_computed_grad`,
        // which means the existing gradient buffer is a real tensor input as well as the
        // preallocated output. Bind those tensors explicitly.
        for (const auto& [name, tensor] : preallocatedGradOutputs) {
            stampInputs[name] = tensor;
        }
    }

    // Filter to the exact backward ABI before stamping. Standalone backward
    // equations preserve the original forward-root interface, while composed
    // optimizer/loss expressions may still eliminate inputs during expression
    // merging. Retained-forward tensors are added above and survive this filter
    // only when the differentiated graph actually consumes them.
    PreparedDynamicExpression::TensorMap filteredStampInputs =
        filterTensorInputsForPhysicalOutputs(stampInputs, backwardBuild.outputs);
    PreparedDynamicExpression::TensorScalarMap filteredTensorScalarInputs =
        filterTensorScalarInputsForPhysicalOutputs(
            app.forwardPrepared->tensorScalarInputsForVariant(variantId), backwardBuild.outputs);

    // This plan is linked immediately to the already-stamped real forward. For
    // graph-level conditionals, defer child CUDA-graph capture until those links
    // are installed so no unlinked RMSNorm/LayerNorm/Attention backward operation is ever
    // captured or executed.
    letBackwardWriteOverErrorInputs(applicationIndex, backwardBuild.outputs, planTemporaries);
    auto backwardPlan = std::make_shared<StampedExecutionPlan>(
        backwardEquation.stampForImmediateCrossPlanBackwardLinking(filteredStampInputs,
                                                                   runStream,
                                                                   filteredTensorScalarInputs,
                                                                   preallocatedGradOutputs));
    if (variant.forward != nullptr) {
        backwardPlan->linkRmsNormBackwardStatesFrom(*variant.forward);
        backwardPlan->linkLayerNormBackwardStatesFrom(*variant.forward);
        backwardPlan->linkAttentionBackwardStatesFrom(*variant.forward);
        backwardPlan->linkReduceMinMaxBackwardWinnersFrom(*variant.forward);
        backwardPlan->linkPackedTailSanitizationsFrom(*variant.forward);
        backwardPlan->linkDirectConv1dKeptPreactivationsFrom(*variant.forward);
        variant.forward->rebuildConditionalGraphsAfterCrossPlanLinking();
        backwardPlan->rebuildConditionalGraphsAfterCrossPlanLinking();
        detail::auditBackwardAgainstForwardIfEnabled(*variant.forward, *backwardPlan);  // THOR_EXPRESSION_PLAN_AUDIT
    }
    return backwardPlan;
}

std::shared_ptr<StampedExecutionPlan> CustomLayer::buildGenericSharedBackwardWithFusedOptimizerPlan(
    uint32_t applicationIndex,
    DynamicExpressionVariantId variantId,
    const BackwardBuildResult& sharedBackwardBuild,
    const std::vector<std::string>& fusedParameterTargets,
    const PreparedDynamicExpression::TensorMap& ordinaryPreallocatedOutputs,
    const std::unordered_map<std::string, Tensor>& optimizerUpdateInputs,
    Stream& runStream) {
    ScopedGpuAllocationContext allocationLabel("backward_plan: " + getLayerType());
    ScopedPlanTemporaries planTemporaries;
    ApplicationState& app = applications[applicationIndex];
    StampedExecutionVariant& variant = stampedVariant(applicationIndex, variantId);
    variant.fusedOptimizerLogicalFlopCount = 0;
    variant.fusedOptimizerLogicalByteCount = 0;

    const PhysicalOutputs& backwardOutputs = sharedBackwardBuild.outputs;
    if (!backwardOutputs.expr || backwardOutputs.isConditional()) {
        throw runtime_error("CustomLayer fused shared backward requires one flat backward expression.");
    }

    const std::unordered_set<std::string> fusedParameterSet(
        fusedParameterTargets.begin(), fusedParameterTargets.end());
    std::unordered_set<std::string> nonMaterializedParameterNames;
    for (const auto& parameter : parameters) {
        if (!parameter->isTrainingEnabled() || !parameter->hasOptimizer() || parameter->getOptimizer() == nullptr) {
            continue;
        }
        if (!parameter->getOptimizer()->getWeightsGradient().has_value()) {
            nonMaterializedParameterNames.insert(parameter->getName());
        }
    }

    // Import the shared physical backward graph once so every selected logical
    // output retains the source graph's shared ancestry, even when outputs are
    // routed to different fused/ordinary destinations below.
    const Outputs logicalBackwardOutputs = Outputs::fromPhysicalOutputs(backwardOutputs);

    std::unordered_map<std::string, Expression> gradientsByFusedParameter;
    std::vector<std::pair<std::string, Expression>> combinedOutputs;
    std::unordered_map<std::string, OutputMaterializationContract> originalMaterializationByOutput;
    PreparedDynamicExpression::TensorMap preallocatedOutputs;

    auto parameterNameFromGradientOutput = [](const std::string& outputName) -> std::optional<std::string> {
        constexpr const char* suffix = "_grad";
        constexpr size_t suffixLen = 5;
        if (outputName.size() < suffixLen ||
            outputName.compare(outputName.size() - suffixLen, suffixLen, suffix) != 0) {
            return std::nullopt;
        }
        return outputName.substr(0, outputName.size() - suffixLen);
    };

    for (const NamedOutput& output : backwardOutputs.outputs) {
        const std::optional<std::string> parameterName = parameterNameFromGradientOutput(output.name);
        if (parameterName.has_value() && nonMaterializedParameterNames.contains(parameterName.value())) {
            if (fusedParameterSet.contains(parameterName.value())) {
                gradientsByFusedParameter.emplace(
                    parameterName.value(), logicalBackwardOutputs.outputExpression(output.name));
            }
            // A non-materialized parameter that is inactive in this variant has
            // no optimizer action and therefore no public dParameter destination.
            continue;
        }

        auto destinationIt = ordinaryPreallocatedOutputs.find(output.name);
        if (destinationIt == ordinaryPreallocatedOutputs.end()) {
            throw runtime_error(
                "CustomLayer shared backward has no physical destination for retained output '" +
                output.name + "'.");
        }
        combinedOutputs.emplace_back(output.name, logicalBackwardOutputs.outputExpression(output.name));
        originalMaterializationByOutput.emplace(output.name, output.materialization);
        preallocatedOutputs.emplace(output.name, destinationIt->second);
    }

    std::unordered_map<std::string, Tensor> stampInputs = app.forwardPrepared->stampInputs();
    for (const auto& [name, tensor] : app.backwardAdditionalInputsByName) {
        stampInputs[name] = tensor;
    }
    if (!sharedBackwardBuild.forward_value_requirements.empty()) {
        if (variant.forward == nullptr) {
            throw runtime_error("CustomLayer fused shared backward requires the real forward execution plan.");
        }
        bindRetainedForwardValues(sharedBackwardBuild, *variant.forward, stampInputs);
    }

    variant.fusedOptimizerRuntimeScalarBindings.clear();
    variant.fusedOptimizerRuntimeScalars.clear();

    for (const std::string& parameterName : fusedParameterTargets) {
        auto gradIt = gradientsByFusedParameter.find(parameterName);
        if (gradIt == gradientsByFusedParameter.end()) {
            throw runtime_error(
                "CustomLayer could not find expression-local gradient for fused parameter '" + parameterName + "'.");
        }
        auto storageIt = optimizerUpdateInputs.find(parameterName);
        if (storageIt == optimizerUpdateInputs.end()) {
            throw runtime_error(
                "CustomLayer could not find storage for fused parameter '" + parameterName + "'.");
        }

        shared_ptr<PhysicalParameter> targetParameter;
        shared_ptr<Optimizer> optimizer;
        for (const auto& parameter : parameters) {
            if (parameter->getName() == parameterName) {
                targetParameter = parameter;
                optimizer = parameter->getOptimizer();
                break;
            }
        }
        if (targetParameter == nullptr || optimizer == nullptr || !optimizer->supportsDenseUpdateFusion()) {
            throw runtime_error(
                "CustomLayer optimizer fusion requested for unsupported parameter '" + parameterName + "'.");
        }
        if (optimizer->getWeightsGradient().has_value()) {
            throw runtime_error(
                "CustomLayer expression-fused parameter unexpectedly owns a materialized dense gradient: '" +
                parameterName + "'.");
        }

        const std::string prefix = optimizerFusionNamePrefix(parameterName);
        variant.fusedOptimizerRuntimeScalarBindings.push_back({parameterName, optimizer, prefix});
        DenseOptimizerExpression updateExpression =
            optimizer->toDenseUpdateExpression(storageIt->second, gradIt->second, prefix);

        const LogicalWorkCount optimizerLogicalWork = logicalWorkForFusedDenseOptimizer(
            targetParameter, optimizer, storageIt->second, prefix, runStream);
        if (optimizerLogicalWork.floatingPointOperations >
            std::numeric_limits<uint64_t>::max() - variant.fusedOptimizerLogicalFlopCount) {
            throw runtime_error("CustomLayer fused optimizer logical FLOP accounting overflow.");
        }
        if (optimizerLogicalWork.bytes >
            std::numeric_limits<uint64_t>::max() - variant.fusedOptimizerLogicalByteCount) {
            throw runtime_error("CustomLayer fused optimizer logical byte accounting overflow.");
        }
        variant.fusedOptimizerLogicalFlopCount += optimizerLogicalWork.floatingPointOperations;
        variant.fusedOptimizerLogicalByteCount += optimizerLogicalWork.bytes;

        for (const auto& [name, tensor] : updateExpression.inputs) {
            auto [_, inserted] = stampInputs.emplace(name, tensor);
            if (!inserted) {
                throw runtime_error("CustomLayer fused optimizer input name collision: " + name);
            }
        }

        // Optimizers may return several outputs that share internal update
        // ancestry. Import the complete physical update graph once before
        // selecting/transforming individual roots (including weights constraints).
        const Outputs logicalUpdateOutputs = Outputs::fromPhysicalOutputs(updateExpression.outputs);
        for (const NamedOutput& output : updateExpression.outputs.outputs) {
            const std::string uniqueOutputName = optimizerFusionOutputName(parameterName, output.name);
            auto preallocIt = updateExpression.preallocatedOutputs.find(output.name);
            if (preallocIt == updateExpression.preallocatedOutputs.end()) {
                throw runtime_error(
                    "CustomLayer fused optimizer missing preallocated output '" + output.name +
                    "' for parameter '" + parameterName + "'.");
            }
            Expression outputExpression = logicalUpdateOutputs.outputExpression(output.name);
            if (output.name == "weights" && targetParameter->hasConstraints() &&
                targetParameter->supportsDenseExpressionConstraintFusion()) {
                outputExpression = targetParameter->applyDenseExpressionConstraints(
                    outputExpression, prefix + "constraints__");
            }
            combinedOutputs.emplace_back(uniqueOutputName, outputExpression);
            preallocatedOutputs.emplace(uniqueOutputName, preallocIt->second);
        }
    }

    if (combinedOutputs.empty()) {
        throw runtime_error("CustomLayer fused shared backward produced no executable outputs.");
    }

    PhysicalOutputs physicalOutputs = Expression::outputs(combinedOutputs).physicalOutputs();
    for (NamedOutput& output : physicalOutputs.outputs) {
        auto materializationIt = originalMaterializationByOutput.find(output.name);
        if (materializationIt != originalMaterializationByOutput.end()) {
            output.materialization = materializationIt->second;
        }
    }

    PreparedDynamicExpression::TensorMap filteredStampInputs =
        filterTensorInputsForPhysicalOutputs(stampInputs, physicalOutputs);
    PreparedDynamicExpression::TensorScalarMap filteredTensorScalarInputs =
        filterTensorScalarInputsForPhysicalOutputs(
            app.forwardPrepared->tensorScalarInputsForVariant(variantId), physicalOutputs);
    FusedEquation equation = FusedEquation::compile(physicalOutputs, placement.getDeviceNum());
    letBackwardWriteOverErrorInputs(applicationIndex, physicalOutputs, planTemporaries);
    auto plan = std::make_shared<StampedExecutionPlan>(
        equation.stampForImmediateCrossPlanBackwardLinking(
            filteredStampInputs, runStream, filteredTensorScalarInputs, preallocatedOutputs));
    if (variant.forward != nullptr) {
        plan->linkRmsNormBackwardStatesFrom(*variant.forward);
        plan->linkLayerNormBackwardStatesFrom(*variant.forward);
        plan->linkAttentionBackwardStatesFrom(*variant.forward);
        plan->linkReduceMinMaxBackwardWinnersFrom(*variant.forward);
        plan->linkPackedTailSanitizationsFrom(*variant.forward);
        plan->linkDirectConv1dKeptPreactivationsFrom(*variant.forward);
        variant.forward->rebuildConditionalGraphsAfterCrossPlanLinking();
        plan->rebuildConditionalGraphsAfterCrossPlanLinking();
        detail::auditBackwardAgainstForwardIfEnabled(*variant.forward, *plan);  // THOR_EXPRESSION_PLAN_AUDIT
    }
    return plan;
}

const std::unordered_map<std::string, float>& CustomLayer::updateFusedOptimizerRuntimeScalars(
    uint32_t applicationIndex, DynamicExpressionVariantId variantId, uint32_t batchSize) {
    if (batchSize == 0) {
        throw runtime_error("CustomLayer fused optimizer update requires a non-zero batch size.");
    }
    if (applicationIndex >= applications.size()) {
        throw runtime_error("CustomLayer fused optimizer update requested for an invalid application index.");
    }

    StampedExecutionVariant& variant = stampedVariant(applicationIndex, variantId);
    for (const FusedOptimizerRuntimeScalarBinding& binding : variant.fusedOptimizerRuntimeScalarBindings) {
        if (binding.optimizer == nullptr) {
            throw runtime_error("CustomLayer fused optimizer update lost optimizer for parameter '" + binding.parameterName + "'.");
        }

        auto scalars = binding.optimizer->denseUpdateRuntimeScalars(batchSize, binding.namePrefix);
        variant.fusedOptimizerRuntimeScalars.reserve(variant.fusedOptimizerRuntimeScalars.size() + scalars.size());
        for (const auto& [name, value] : scalars) {
            auto [it, inserted] = variant.fusedOptimizerRuntimeScalars.emplace(name, value);
            if (!inserted) {
                it->second = value;
            }
        }
    }
    return variant.fusedOptimizerRuntimeScalars;
}

void CustomLayer::initialize() {
    TrainableLayer::initialize();
    clearForwardArrivalBookkeeping();
    clearBackwardArrivalBookkeeping();
}

PhysicalParameter::StorageContext CustomLayer::buildParameterStorageContext() const {
    if (applications.empty()) {
        throw runtime_error("CustomLayer requires at least one application before parameter storage can be built.");
    }

    std::vector<Tensor> connectedFeatureInputs;
    connectedFeatureInputs.reserve(featureInputs.size());
    for (const auto& featureInput : featureInputs) {
        if (featureInput.has_value()) {
            connectedFeatureInputs.push_back(featureInput.value());
        }
    }

    // Parameters are shared by every application, so any application whose inputs are all connected describes them.
    // Applications connect in the network's order, which need not be their own (a layer applied to a short branch and
    // a long one connects the short branch's application first).
    auto connectedApplication = [&](uint32_t applicationIndex) {
        for (uint32_t inputPort = 0; inputPort < inputNames.size(); ++inputPort) {
            const uint32_t flat = inputFlatIndex(applicationIndex, inputPort);
            if (flat >= featureInputs.size() || !featureInputs[flat].has_value())
                return false;
        }
        return true;
    };
    uint32_t applicationIndex = 0;
    while (applicationIndex < applications.size() && !connectedApplication(applicationIndex))
        ++applicationIndex;
    if (applicationIndex == applications.size())
        applicationIndex = 0;  // None is complete: report application 0's first missing port.

    std::unordered_map<std::string, Tensor> namedFeatureInputs;
    for (uint32_t inputPort = 0; inputPort < inputNames.size(); ++inputPort) {
        const uint32_t flat = inputFlatIndex(applicationIndex, inputPort);
        if (flat >= featureInputs.size() || !featureInputs[flat].has_value()) {
            throw runtime_error("CustomLayer missing connected feature input for port '" + inputNames[inputPort] + "'.");
        }
        namedFeatureInputs.emplace(inputNames[inputPort], featureInputs[flat].value());
    }

    return PhysicalParameter::StorageContext(std::move(namedFeatureInputs));
}

std::vector<uint64_t> CustomLayer::batchValidityMaskDimensionsForPrimaryInput(const Tensor& primaryInput) const {
    const std::vector<uint64_t> inputDimensions = primaryInput.getDimensions();
    THOR_THROW_IF_FALSE(!inputDimensions.empty());
    std::vector<uint64_t> maskDimensions(inputDimensions.size(), 1);
    maskDimensions.front() = inputDimensions.front();
    return maskDimensions;
}

PreparedDynamicExpression::TensorMap CustomLayer::buildForwardInputs(uint32_t applicationIndex) {
    // Output metadata inference can prepare parameter storage and compile optimizer
    // expressions while graph connections are still being formed, before compileImpl().
    // Network-owned layers already have their model pool installed before connection;
    // standalone implementation layers lazily create their own owner-scoped pool here.
    attachGradientUpdateStream();

    PreparedDynamicExpression::TensorMap inputs;

    for (uint32_t inputPort = 0; inputPort < inputNames.size(); ++inputPort) {
        const uint32_t flat = inputFlatIndex(applicationIndex, inputPort);
        if (flat >= featureInputs.size() || !featureInputs[flat].has_value()) {
            throw runtime_error("CustomLayer missing connected feature input for port '" + inputNames[inputPort] + "'.");
        }
        inputs[inputNames[inputPort]] = featureInputs[flat].value();
    }

    const PhysicalParameter::StorageContext parameterStorageContext = buildParameterStorageContext();
    for (const auto& param : parameters) {
        if (!param->isStorageInitialized()) {
            param->compileStorage(parameterStorageContext);
        }
        std::optional<Tensor> paramStorage = param->getStorage();
        THOR_THROW_IF_FALSE(paramStorage.has_value());
        inputs[param->getName()] = paramStorage.value();
    }
    // What is derived from parameters, in place of a parameter's storage or beside them.
    if (derivedInputs != nullptr) {
        for (const auto& [name, tensor] : derivedInputs->tensors()) {
            inputs[name] = tensor;
        }
    }

    if (batchValidityMaskEnabled) {
        const uint32_t primaryFlat = primaryInputFlatIndex(applicationIndex);
        THOR_THROW_IF_FALSE(primaryFlat < featureInputs.size());
        THOR_THROW_IF_FALSE(featureInputs[primaryFlat].has_value());
        const std::vector<uint64_t> maskDimensions =
            batchValidityMaskDimensionsForPrimaryInput(featureInputs[primaryFlat].value());
        THOR_THROW_IF_FALSE(!maskDimensions.empty());
        ApplicationState& app = applications.at(applicationIndex);
        app.batchValidityMask = Tensor(
            featureInputs[primaryFlat].value().getPlacement(), TensorDescriptor(DataType::FP32, maskDimensions));
        inputs[Thor::BATCH_VALIDITY_MASK_NAME] = app.batchValidityMask;
    }

    return inputs;
}

PreparedDynamicExpression::TensorMap CustomLayer::buildForwardOutputs(uint32_t applicationIndex) const {
    PreparedDynamicExpression::TensorMap outputs;
    for (uint32_t outputPort = 0; outputPort < outputNames.size(); ++outputPort) {
        const uint32_t flat = outputFlatIndex(applicationIndex, outputPort);
        if (flat < featureOutputs.size() && featureOutputs[flat].has_value()) {
            outputs[outputNames[outputPort]] = featureOutputs[flat].value();
        }
    }
    return outputs;
}

PreparedDynamicExpression::TensorMap CustomLayer::buildBackwardAdditionalInputs(uint32_t applicationIndex) const {
    PreparedDynamicExpression::TensorMap backwardAdditionalInputs;

    if (applicationIndex >= applications.size()) {
        return backwardAdditionalInputs;
    }

    const ApplicationState& app = applications[applicationIndex];

    if (app.backwardGradientPatternCompiled) {
        for (const auto& [outputName, upstreamGradientName] : app.upstreamInputNamesByOutput) {
            const auto outputPortIt = outputNameToPort.find(outputName);
            if (outputPortIt == outputNameToPort.end()) {
                throw runtime_error("CustomLayer compiled backward pattern contains unknown output name: " + outputName);
            }

            const uint32_t flat = outputFlatIndex(applicationIndex, outputPortIt->second);
            if (flat >= errorInputs.size() || !errorInputs[flat].has_value()) {
                throw runtime_error("CustomLayer compiled backward pattern expected an incoming gradient for output port '" + outputName +
                                    "', but that error input is no longer connected.");
            }
            backwardAdditionalInputs[upstreamGradientName] = errorInputs[flat].value();
        }
        for (const auto& [outputName, fusedLossGradient] : app.fusedCustomLossGradientsByOutput) {
            (void)outputName;
            backwardAdditionalInputs[fusedLossGradient.fusedLabelsInputName] = fusedLossGradient.labelsTensor;
            backwardAdditionalInputs[fusedLossGradient.fusedBatchValidityMaskInputName] = fusedLossGradient.batchValidityMask;
        }
        addFp8BlockGradientCopyInputs(backwardAdditionalInputs);
        return backwardAdditionalInputs;
    }

    if (!applicationHasAnyDownstreamBackprop(applicationIndex)) {
        return backwardAdditionalInputs;
    }

    for (uint32_t outputPort = 0; outputPort < outputNames.size(); ++outputPort) {
        const uint32_t flat = outputFlatIndex(applicationIndex, outputPort);
        if (flat < errorInputs.size() && errorInputs[flat].has_value()) {
            backwardAdditionalInputs[errorInputNameForOutput(outputPort)] = errorInputs[flat].value();
        }
    }
    addFp8BlockGradientCopyInputs(backwardAdditionalInputs);

    return backwardAdditionalInputs;
}

namespace {

// A tensor's copies, each with its scales, by the names an expression binds them under (fp8BlockCopyName and
// fp8BlockCopyScalesName of `name`).
void bindFp8BlockCopyTensors(const std::string& name,
                             const Tensor& tensor,
                             const std::set<Fp8BlockCopyKey>& copies,
                             PreparedDynamicExpression::TensorMap& into) {
    for (const Fp8BlockCopyKey& key : copies) {
        const std::optional<Tensor> copy = tensor.getFp8BlockCopy(key);
        if (!copy.has_value()) {
            throw runtime_error("CustomLayer: the tensor of '" + name + "' lost an FP8 block copy it was stamped with.");
        }
        into[fp8BlockCopyName(name, key)] = copy.value();
        into[fp8BlockCopyScalesName(name, key)] = copy->getFp8BlockScales();
    }
}

}  // namespace

void CustomLayer::addFp8BlockGradientCopyInputs(PreparedDynamicExpression::TensorMap& inputs) const {
    if (fp8BlockCopies == nullptr) {
        return;
    }
    for (const auto& [name, edge] : fp8BlockCopies->gradient_read) {
        bindFp8BlockCopyTensors(name, edge.tensor, edge.copies, inputs);
    }
}

PreparedDynamicExpression::TensorMap CustomLayer::buildBackwardInputGradOutputs(uint32_t applicationIndex) const {
    PreparedDynamicExpression::TensorMap outputs;
    if (applicationIndex >= applications.size()) {
        return outputs;
    }

    const ApplicationState& app = applications[applicationIndex];

    for (uint32_t inputPort = 0; inputPort < inputNames.size(); ++inputPort) {
        const uint32_t flat = inputFlatIndex(applicationIndex, inputPort);
        if (flat >= errorOutputs.size() || !errorOutputs[flat].has_value()) {
            continue;
        }

        Tensor gradOutput = errorOutputs[flat].value();

        // The public graph-level error output must keep the same shape as the connected feature input so that the
        // previous layer receives the gradient shape it expects. However, DynamicExpression may have intentionally
        // rebound this input to a different logical view, e.g. FullyConnected collapses [batch, C, H, W] to
        // [batch, C * H * W] before matmul. In that case, stamp the backward expression with a metadata-only view of
        // the same gradient storage that matches the logical input seen by the expression, while leaving
        // errorOutputs[flat] itself unchanged for upstream propagation.
        if (app.forwardPrepared != nullptr) {
            const auto& logicalInputs = app.forwardPrepared->stampInputs();
            const auto logicalIt = logicalInputs.find(inputNames[inputPort]);
            if (logicalIt != logicalInputs.end()) {
                const Tensor& logicalInput = logicalIt->second;

                if (gradOutput.getPlacement() != logicalInput.getPlacement()) {
                    throw runtime_error("CustomLayer backward gradient output placement does not match logical input placement for port '" +
                                        inputNames[inputPort] + "'.");
                }
                if (gradOutput.getDescriptor().getDataType() != gradientDataTypeOf(logicalInput.getDescriptor().getDataType())) {
                    throw runtime_error("CustomLayer backward gradient output dtype is not the logical input's gradient dtype for port '" +
                                        inputNames[inputPort] + "'.");
                }
                if (gradOutput.getDescriptor().getTotalNumElements() != logicalInput.getDescriptor().getTotalNumElements()) {
                    throw runtime_error(
                        "CustomLayer backward gradient output element count does not match logical input element count for port '" +
                        inputNames[inputPort] + "'.");
                }

                if (gradOutput.getDimensions() != logicalInput.getDimensions()) {
                    gradOutput.reshape(logicalInput.getDimensions());
                }
            }
        }

        // The copies its backward stores (shareFp8BlockGradientCopiesBeforeCompile), and nothing for a gradient it does
        // not write.
        const std::string name = errorOutputNameForInput(inputPort);
        if (fp8BlockCopies != nullptr) {
            if (const auto stored = fp8BlockCopies->gradient_stored.find(name); stored != fp8BlockCopies->gradient_stored.end()) {
                bindFp8BlockCopyTensors(name, stored->second.tensor, stored->second.copies, outputs);
            }
            if (fp8BlockCopies->gradient_unwritten.contains(name)) {
                continue;
            }
        }
        outputs[name] = gradOutput;
    }
    return outputs;
}

std::string CustomLayer::errorInputNameForOutput(uint32_t outputPortIndex) const {
    THOR_THROW_IF_FALSE(outputPortIndex < outputNames.size());
    return "__grad_" + outputNames[outputPortIndex];
}

std::string CustomLayer::errorOutputNameForInput(uint32_t inputPortIndex) const {
    THOR_THROW_IF_FALSE(inputPortIndex < inputNames.size());
    return inputNames[inputPortIndex] + "_grad";
}

void CustomLayer::validatePreparedExpressionInputs(const PreparedDynamicExpression& prepared,
                                                   const PreparedDynamicExpression::TensorMap& forwardInputs) {
    std::set<std::string> expectedInputNames;
    for (const auto& name : inputNames) {
        expectedInputNames.insert(name);
    }
    for (const auto& param : parameters) {
        expectedInputNames.insert(param->getName());
    }
    // What is derived from parameters is an input of the layer's too, under a parameter's name or one of its own (a
    // folded convolution's bias, where the convolution has none).
    if (derivedInputs != nullptr) {
        for (const auto& [name, tensor] : derivedInputs->tensors()) {
            (void)tensor;
            expectedInputNames.insert(name);
        }
    }

    std::set<std::string> actualInputNames;
    for (const auto& [name, _] : prepared.stampInputs()) {
        actualInputNames.insert(name);
    }
    // DynamicExpression may legitimately consume a declared CustomLayer input only
    // in its pre-forward hook (for example Attention's ragged RoPE row origins),
    // while the fused equation consumes a hook-generated internal tensor instead.
    // Such dependencies are still real layer inputs even though they must not be
    // forwarded to FusedEquation::stamp().
    for (const auto& [name, _] : prepared.preForwardOnlyInputs()) {
        actualInputNames.insert(name);
    }

    // A declared input bound to the same tensor as one the expression reads under another name is read too: the
    // expression reads one tensor through one input (Attention's query and key/value sequence lengths when
    // self-attention passes one tensor as both), so what it computes from it is computed once.
    std::set<uint64_t> readTensorIds;
    for (const auto& [_, tensor] : prepared.stampInputs()) {
        readTensorIds.insert(tensor.getTensorId());
    }
    for (const auto& [_, tensor] : prepared.preForwardOnlyInputs()) {
        readTensorIds.insert(tensor.getTensorId());
    }
    readTensorIds.erase(0);  // an uninitialized tensor names nothing

    std::set<std::string> missingInputNames;
    for (const auto& expectedName : expectedInputNames) {
        if (actualInputNames.contains(expectedName)) {
            continue;
        }
        const auto boundIt = forwardInputs.find(expectedName);
        if (boundIt != forwardInputs.end() && readTensorIds.contains(boundIt->second.getTensorId())) {
            continue;
        }
        missingInputNames.insert(expectedName);
    }

    std::set<std::string> unexpectedInputNames;
    for (const auto& actualName : actualInputNames) {
        if (!expectedInputNames.contains(actualName) && !isInternalExpressionInputName(actualName)) {
            unexpectedInputNames.insert(actualName);
        }
    }

    if (!missingInputNames.empty() || !unexpectedInputNames.empty()) {
        throw runtime_error("CustomLayer expression input mismatch. Expected inputs: " + joinNames(expectedInputNames) +
                            " Missing expected inputs: " + joinNames(missingInputNames) +
                            " Unexpected non-internal inputs: " + joinNames(unexpectedInputNames) +
                            " Actual inputs used by prepared expression: " + joinNames(actualInputNames));
    }
}

void CustomLayer::validateStampedOutputNames(const StampedExecutionPlan& stamped,
                                             const std::vector<std::string>& expectedNames,
                                             const char* phase) {
    const std::set<std::string> actualNames = toNameSet(stamped.outputNames());
    const std::set<std::string> expectedNameSet = toNameSet(expectedNames);
    if (actualNames != expectedNameSet) {
        std::string expected;
        for (const auto& name : expectedNameSet)
            expected += name + " ";

        std::string actual;
        for (const auto& name : actualNames)
            actual += name + " ";

        throw runtime_error(std::string("CustomLayer ") + phase + " output mismatch. Expected outputs: " + expected +
                            " Actual outputs: " + actual);
    }
}

std::optional<Tensor> CustomLayer::inferFeatureOutputTensor(uint32_t applicationIndex, uint32_t outputPortIndex) {
    if (outputPortIndex >= outputNames.size()) {
        throw runtime_error("CustomLayer output port index out of range.");
    }
    if (applicationIndex >= applications.size()) {
        throw runtime_error("CustomLayer application index out of range.");
    }
    requireApplicationInputInterfaceConnected(applicationIndex);

    if (!declaredOutputDescriptors.empty()) {
        const DeclaredOutputDescriptor& declared = declaredOutputDescriptors[outputPortIndex];
        if (declared.packedRaggedByPartition.has_value()) {
            const PackedRaggedOutputGeometry& geometry = declared.packedRaggedByPartition.value();
            auto portTensor = [&](uint32_t port) -> const Tensor& {
                return featureInputs[inputFlatIndex(applicationIndex, port)].value();
            };
            auto physicalBatchFromOffsets = [&](uint32_t port) -> uint64_t {
                const Tensor& offsets = portTensor(port);
                const std::vector<uint64_t>& dims = offsets.getDimensions();
                if (!RowPartitionDescriptor::isValidOffsetsDataType(offsets.getDataType()) ||
                    dims.size() != 1 || dims.front() < 2) {
                    throw runtime_error("CustomLayer packed-ragged offsets input '" + inputNames[port] +
                                        "' must be uint32/uint64 [B+1], B>0.");
                }
                return dims.front() - 1;
            };
            const uint64_t batch = physicalBatchFromOffsets(geometry.offsetsPort);
            if (batch > std::numeric_limits<uint32_t>::max()) {
                throw runtime_error("CustomLayer packed-ragged physical B exceeds uint32 runtime batch capacity.");
            }
            for (const PackedRaggedInputGeometry& input : geometry.raggedInputs) {
                if (physicalBatchFromOffsets(input.offsetsPort) != batch) {
                    throw runtime_error("CustomLayer packed-ragged Q/KV offsets disagree on physical B.");
                }
                const std::vector<uint64_t>& valueDims = portTensor(input.valuesPort).getDimensions();
                if (input.maxValuesPerRow > std::numeric_limits<uint64_t>::max() / batch ||
                    valueDims.empty() || valueDims.front() != batch * input.maxValuesPerRow) {
                    throw runtime_error("CustomLayer packed-ragged values port '" + inputNames[input.valuesPort] +
                                        "' has wrong B*M physical capacity.");
                }
            }
            // Ordinary batch-leading dense ports must agree with the same B in
            // mixed dense/ragged attention. Never infer B from packed values.
            for (uint32_t port = 0; port < inputNames.size(); ++port) {
                if (inputDimensionsIncludeBatch[port]) {
                    continue;
                }
                const std::vector<uint64_t>& dims = portTensor(port).getDimensions();
                if (dims.empty() || dims.front() != batch) {
                    throw runtime_error("CustomLayer mixed packed/dense inputs disagree on physical B at port '" +
                                        inputNames[port] + "'.");
                }
            }
            if (geometry.maxValuesPerRow > std::numeric_limits<uint64_t>::max() / batch) {
                throw runtime_error("CustomLayer packed-ragged output B*M overflows uint64.");
            }
            const uint32_t physicalBatch = static_cast<uint32_t>(batch);
            ApplicationState& app = applications[applicationIndex];
            if (app.packedRaggedPhysicalBatchCapacity.has_value() &&
                app.packedRaggedPhysicalBatchCapacity.value() != physicalBatch) {
                throw runtime_error("CustomLayer packed-ragged outputs disagree on physical B.");
            }
            app.packedRaggedPhysicalBatchCapacity = physicalBatch;
            std::vector<uint64_t> physicalDimensions = declared.featureDimensions;
            physicalDimensions.front() = batch * geometry.maxValuesPerRow;
            return Tensor(placement, TensorDescriptor(declared.dataType, physicalDimensions));
        }
        if (declared.dimensionsIncludeBatch) {
            return Tensor(placement, TensorDescriptor(declared.dataType, declared.featureDimensions));
        }

        std::optional<uint64_t> batchSize = fixedBatchCapacity.has_value()
                                                ? std::optional<uint64_t>(fixedBatchCapacity.value())
                                                : std::nullopt;
        for (uint32_t inputPort = 0; inputPort < inputNames.size(); ++inputPort) {
            const uint32_t flat = inputFlatIndex(applicationIndex, inputPort);
            if (flat >= featureInputs.size() || !featureInputs[flat].has_value()) {
                throw runtime_error("CustomLayer missing connected feature input for port '" + inputNames[inputPort] + "'.");
            }
            if (inputDimensionsIncludeBatch[inputPort]) {
                continue;
            }

            const std::vector<uint64_t>& inputDimensions = featureInputs[flat].value().getDescriptor().getDimensions();
            if (inputDimensions.empty()) {
                throw runtime_error("CustomLayer feature input port '" + inputNames[inputPort] +
                                    "' has no physical batch dimension.");
            }
            if (!batchSize.has_value()) {
                batchSize = inputDimensions.front();
            } else if (batchSize.value() != inputDimensions.front()) {
                throw runtime_error("CustomLayer feature inputs disagree on physical batch size for application " +
                                    std::to_string(applicationIndex) + ". Expected batch " + std::to_string(batchSize.value()) +
                                    ", while port '" + inputNames[inputPort] + "' has batch " +
                                    std::to_string(inputDimensions.front()) + ".");
            }
        }

        // Only packed ragged inputs: B is their row partition's, from its [B + 1] offsets.
        for (const PackedRowsInputPort& packed : packedRowsInputPorts) {
            if (batchSize.has_value()) break;
            const uint32_t flat = inputFlatIndex(applicationIndex, packed.rowPartitionPort);
            if (flat >= featureInputs.size() || !featureInputs[flat].has_value()) continue;
            const std::vector<uint64_t>& offsetsDimensions = featureInputs[flat].value().getDimensions();
            if (offsetsDimensions.size() == 1 && offsetsDimensions.front() >= 2) batchSize = offsetsDimensions.front() - 1;
        }
        if (!batchSize.has_value() || batchSize.value() == 0) {
            throw runtime_error("CustomLayer requires a non-zero physical batch size to construct output tensors.");
        }

        std::vector<uint64_t> physicalDimensions;
        physicalDimensions.reserve(declared.featureDimensions.size() + 1);
        physicalDimensions.push_back(batchSize.value());
        physicalDimensions.insert(
            physicalDimensions.end(), declared.featureDimensions.begin(), declared.featureDimensions.end());
        return Tensor(placement, TensorDescriptor(declared.dataType, physicalDimensions));
    }

    PreparedDynamicExpression::TensorMap discoveredOutputs;
    const PreparedDynamicExpression::TensorMap forwardInputs = buildForwardInputs(applicationIndex);
    PreparedDynamicExpression prepared =
        layerDefinitionExpression.prepare(forwardInputs, discoveredOutputs, computeStream(applicationIndex));
    validatePreparedExpressionInputs(prepared, forwardInputs);

    const std::string& outputName = outputNames[outputPortIndex];

    // Output construction during graph connection should discover only metadata.
    // Stamping a throwaway execution plan here is too early for CustomLayer expressions that
    // intentionally rebind inputs to logical views before a specialized stage, such as
    // RMSNorm flattening [outer..., hidden] to [outer, hidden] and then reshaping the
    // public output back to the original feature shape.  The real forward stamp below still
    // receives caller-owned output tensors and therefore preserves the fused CustomLayer path.
    if (prepared.tensorScalarInputs().empty() && prepared.preallocatedOutputs().empty() &&
        prepared.requestedOutputShapes().empty()) {
        const auto outputShapes = prepared.equation().getOutputShapes(prepared.stampInputs());
        const auto outputDataTypes = prepared.equation().getOutputDataTypes(prepared.stampInputs());

        const auto shapeIt = outputShapes.find(outputName);
        if (shapeIt == outputShapes.end()) {
            throw runtime_error("CustomLayer expression did not infer output shape for port '" + outputName + "'.");
        }
        const auto dtypeIt = outputDataTypes.find(outputName);
        if (dtypeIt == outputDataTypes.end()) {
            throw runtime_error("CustomLayer expression did not infer output dtype for port '" + outputName + "'.");
        }

        return Tensor(placement, TensorDescriptor(dtypeIt->second, shapeIt->second));
    }

    StampedExecutionPlan stamped = prepared.stamp();
    return stamped.output(outputName);
}

void CustomLayer::compileImpl() {
    // Census labels: allocations while compiling that no narrower label claims are "layer_compile".
    ScopedGpuAllocationContext allocationLabel("layer_compile: " + getLayerType());
    TrainableLayer::compileImpl();
    fusions.clear();
    ++plansChanged;

    THOR_THROW_IF_FALSE(placement.getMemDevice() == TensorPlacement::MemDevices::GPU);

    if (applications.empty()) {
        throw runtime_error("CustomLayer must have at least one connected input interface.");
    }

    clearForwardArrivalBookkeeping();
    clearBackwardArrivalBookkeeping();

    bool compiledParameterInitializers = false;
    bool compiledOptimizers = false;
    numBackwardApplications = 0;
    embeddingTableParameterNames.clear();

    for (uint32_t applicationIndex = 0; applicationIndex < applications.size(); ++applicationIndex) {
        ApplicationState& app = applications[applicationIndex];

        for (uint32_t inputPort = 0; inputPort < inputNames.size(); ++inputPort) {
            const uint32_t flat = inputFlatIndex(applicationIndex, inputPort);
            if (flat >= featureInputs.size() || !featureInputs[flat].has_value()) {
                throw runtime_error(getLayerType() + " missing connected input port '" + inputNames[inputPort] +
                                    "' for application " + std::to_string(applicationIndex) + ".");
            }
        }

        for (uint32_t outputPort = 0; outputPort < outputNames.size(); ++outputPort) {
            const uint32_t flat = outputFlatIndex(applicationIndex, outputPort);
            if (flat >= featureOutputs.size()) {
                ensureApplicationStorageAllocated(applicationIndex);
            }
            if (flat >= featureOutputs.size()) {
                throw runtime_error("CustomLayer internal error while allocating output port '" + outputNames[outputPort] +
                                    "' for application " + std::to_string(applicationIndex) + ".");
            }
            if (!featureOutputs[flat].has_value()) {
                throw runtime_error("CustomLayer missing connected output port '" + outputNames[outputPort] + "' for application " +
                                    std::to_string(applicationIndex) + ".");
            }
        }

        app.forwardInputsByName = buildForwardInputs(applicationIndex);
        app.forwardOutputsByName = buildForwardOutputs(applicationIndex);

        // shareIdentityGradientsBeforeCompile prepared this forward already when its tensors are still these.
        auto sameTensors = [](const PreparedDynamicExpression::TensorMap& a, const PreparedDynamicExpression::TensorMap& b) {
            if (a.size() != b.size()) {
                return false;
            }
            for (const auto& [name, tensor] : a) {
                const auto other = b.find(name);
                if (other == b.end() || !tensor.isInitialized() || !other->second.isInitialized() || tensor != other->second ||
                    tensor.getDescriptor() != other->second.getDescriptor() || tensor.valuesReleased() != other->second.valuesReleased() ||
                    (!tensor.valuesReleased() && tensor.getMemPtr<void>() != other->second.getMemPtr<void>())) {
                    return false;
                }
            }
            return true;
        };
        if (applicationIndex == 0 && preparedBeforeCompile != nullptr && sameTensors(preparedBeforeCompileInputs, app.forwardInputsByName) &&
            sameTensors(preparedBeforeCompileOutputs, app.forwardOutputsByName)) {
            app.forwardPrepared = preparedBeforeCompile;
        } else {
            app.forwardPrepared = std::make_shared<PreparedDynamicExpression>(
                layerDefinitionExpression.prepare(app.forwardInputsByName, app.forwardOutputsByName, computeStream(applicationIndex)));
        }
        if (applicationIndex == 0) {
            preparedBeforeCompile.reset();
            preparedBeforeCompileInputs.clear();
            preparedBeforeCompileOutputs.clear();
        }
        validatePreparedExpressionInputs(*app.forwardPrepared, app.forwardInputsByName);

        // Before any optimizer is compiled: an embedding table's optimizer gets no dense gradient buffer.
        findEmbeddingTableParameters(applicationIndex);

        // A parameter whose gradient is computed in a dtype of its own (parameterGradientDataTypesOf: FP32 for the 16-bit
        // weights a GEMM computes the gradient of) gets its optimizer's dense gradient buffer in that dtype: the
        // backward's `<parameter>_grad` is computed and stored in it.
        const auto declareDenseGradientDataType = [&](const std::shared_ptr<PhysicalParameter>& parameter) {
            if (!parameter->isTrainingEnabled() || !parameter->hasOptimizer() || parameter->getOptimizer() == nullptr ||
                parameter->getOptimizer()->isCompiled()) {
                return;
            }
            const std::unordered_map<std::string, DataType> dtypes = parameterGradientDataTypesOf(
                app.forwardPrepared->equationForVariant(kPrimaryDynamicExpressionVariant).physicalOutputs(), {parameter});
            const auto dtype = dtypes.find(parameter->getName());
            if (dtype != dtypes.end()) {
                parameter->getOptimizer()->setDenseGradientDataType(dtype->second);
            }
        };

        // Expression-local optimizer-fusion policy for this application. A name
        // appears here only when every backward-capable execution variant that can
        // update it produces the parameter gradient entirely inside an ordinary
        // fused Expression region.
        // Stage-boundary gradients and all multi-application cases remain materialized.
        std::unordered_set<std::string> expressionFusedOptimizerParameterNames;

        for (DynamicExpressionVariantId variantId : app.forwardPrepared->executionVariantIds()) {
            const auto inferredOutputShapes = app.forwardPrepared->equationForVariant(variantId).getOutputShapes(
                app.forwardPrepared->stampInputs(), app.forwardPrepared->tensorScalarInputsForVariant(variantId));
            const auto inferredOutputDataTypes = app.forwardPrepared->equationForVariant(variantId).getOutputDataTypes(
                app.forwardPrepared->stampInputs(), app.forwardPrepared->tensorScalarInputsForVariant(variantId));
            for (const std::string& outputName : outputNames) {
                // An output the forward does not write (no layer reads its values; its FP8 copies are written in its
                // place) is not among the plan's outputs: its tensor was made from this expression when the layer was
                // connected, and nothing writes it.
                if (fp8BlockCopies != nullptr && fp8BlockCopies->unwritten.contains(outputName)) {
                    continue;
                }
                const auto actualOutputIt = app.forwardOutputsByName.find(outputName);
                const auto shapeIt = inferredOutputShapes.find(outputName);
                const auto dataTypeIt = inferredOutputDataTypes.find(outputName);
                if (actualOutputIt == app.forwardOutputsByName.end() || shapeIt == inferredOutputShapes.end() ||
                    dataTypeIt == inferredOutputDataTypes.end()) {
                    throw runtime_error("CustomLayer execution variant " + std::to_string(variantId) +
                                        " failed to validate the declared physical output for port '" + outputName + "'.");
                }

                const TensorDescriptor inferredDescriptor(dataTypeIt->second, shapeIt->second);
                const TensorDescriptor& declaredDescriptor = actualOutputIt->second.getDescriptor();
                if (inferredDescriptor != declaredDescriptor) {
                    throw runtime_error("CustomLayer execution variant " + std::to_string(variantId) +
                                        " output descriptor does not match the API-declared output for port '" + outputName +
                                        "' in application " + std::to_string(applicationIndex) + ". Variant inferred " +
                                        inferredDescriptor.toString() + ", but the runtime output tensor is " +
                                        declaredDescriptor.toString() +
                                        ". Python CustomLayer build(context) implementations must derive batch-dependent shapes from the "
                                        "placement-time context rather than retaining the batch-1 tensor used for API shape inference.");
                }
            }
        }

        // Decide dense-gradient materialization per parameter from the *actual
        // backward gradient expression*. For the one flat single-application
        // case where optimizer fusion is even possible, defer optimizer compilation
        // until the downstream-gradient pattern has been captured below. All other
        // cases keep the ordinary materialized-gradient contract immediately.
        const bool deferOptimizerCompilationForExpressionFusion =
            !compiledOptimizers && !isInferenceOnly() && !executesNativeSharedBackwardPlan() &&
            applicationHasAnyDownstreamBackprop(applicationIndex) &&
            canFuseOptimizerUpdatesForApplication(applicationIndex);
        if (!compiledOptimizers && !deferOptimizerCompilationForExpressionFusion) {
            for (const auto& parameter : parameters) {
                if (!parameter->isTrainable() || embeddingTableParameterNames.contains(parameter->getName())) {
                    continue;
                }
                declareDenseGradientDataType(parameter);
                parameter->compileOptimizer(gradientUpdateStream, isInferenceOnly(), true);
            }
            compiledOptimizers = true;
        }

        if (!compiledParameterInitializers) {
            std::unordered_set<std::string> parameterNames;
            for (const auto& parameter : parameters) {
                parameterNames.insert(parameter->getName());
            }
            const auto parameterFanOverrides = app.forwardPrepared->getParameterFanOverrides(parameterNames);
            for (const auto& parameter : parameters) {
                auto it = parameterFanOverrides.find(parameter->getName());
                if (it != parameterFanOverrides.end()) {
                    parameter->compileInitializer(it->second.fan_in, it->second.fan_out);
                } else {
                    parameter->compileInitializer();
                }
            }
            compiledParameterInitializers = true;
        }

        app.stampedVariants.clear();
        app.evaluationVariantId = app.forwardPrepared->evaluationVariantId();
        app.forwardVariantThisPass.reset();
        app.lastForwardOnlyVariantForLogicalWorkAccounting.reset();
        const std::vector<DynamicExpressionVariantId> executionVariantIds = app.forwardPrepared->executionVariantIds();
        for (DynamicExpressionVariantId variantId : executionVariantIds) {
            StampedExecutionVariant variant;
            variant.preForwardHook = app.forwardPrepared->preForwardHookForVariant(variantId);
            variant.supportsBackward = app.forwardPrepared->executionVariantSupportsBackward(variantId);
            app.stampedVariants.emplace(variantId, std::move(variant));
        }

        // Every saved-forward dependency must be discovered before stamping the real
        // forward.  A backward plan stores Tensor handles from that one forward plan,
        // so replacing a previously stamped plan after binding a backward would leave
        // the backward attached to tensors that are never produced.  Centralize forward
        // stamping here and require exactly one stamp per execution variant.
        auto stampForwardVariant = [&](DynamicExpressionVariantId variantId,
                                       const ConditionalForwardRetentionMap& retainedForwardNodes,
                                       const ConditionalForwardRetentionMap& retainedForwardPreactivationNodes) {
            StampedExecutionVariant& variant = stampedVariant(applicationIndex, variantId);
            if (variant.forward != nullptr) {
                throw runtime_error("CustomLayer attempted to stamp one forward execution variant more than once.");
            }

            const bool retainAnything = !retainedForwardNodes.empty() || !retainedForwardPreactivationNodes.empty();
            ScopedGpuAllocationContext forwardLabel("forward_plan: " + getLayerType());
            // The forward plan runs only on its stamping stream: its temporaries share that stream's arena.
            ScopedPlanTemporaries planTemporaries;
            if (!retainAnything) {
                variant.forward = std::make_shared<StampedExecutionPlan>(
                    app.forwardPrepared->stampExecutionVariant(variantId, writtenForwardOutputs(app.forwardOutputsByName)));
            } else {
                variant.forward = std::make_shared<StampedExecutionPlan>(
                    app.forwardPrepared->stampExecutionVariantRetainingForwardValues(variantId,
                                                                                      retainedForwardNodes,
                                                                                      retainedForwardPreactivationNodes,
                                                                                      writtenForwardOutputs(app.forwardOutputsByName)));
            }
            // Census: what backward reads from this forward is held for backward, not by the forward plan itself. A
            // retained layer output keeps its feature_output label.
            auto labelRetained = [&](const Tensor& tensor) {
                for (const auto& [name, output] : app.forwardOutputsByName) {
                    (void)name;
                    if (!output.valuesReleased() && output.getMemPtr() == tensor.getMemPtr())
                        return;
                }
                relabelGpuTensor(tensor.getMemPtr(), "retained_forward");
            };
            for (const auto& [node, tensor] : variant.forward->retainedForwardValues()) {
                (void)node;
                labelRetained(tensor);
            }
            for (const auto& [node, tensor] : variant.forward->retainedForwardPreactivationValues()) {
                (void)node;
                labelRetained(tensor);
            }
            validateStampedOutputNames(*variant.forward,
                                       forwardPlanOutputNames(),
                                       retainAnything ? "forward execution variant with retained backward values"
                                                      : "forward execution variant");
            onForwardExecutionVariantStamped(applicationIndex, variantId, variant.forward, variant.supportsBackward);
        };
        auto stampAllForwardVariantsWithoutRetention = [&]() {
            static const ConditionalForwardRetentionMap noRetainedForwardNodes;
            static const ConditionalForwardRetentionMap noRetainedForwardPreactivationNodes;
            for (DynamicExpressionVariantId variantId : executionVariantIds) {
                stampForwardVariant(variantId, noRetainedForwardNodes, noRetainedForwardPreactivationNodes);
            }
        };

        const StampedExecutionVariant& activeTrainingVariant = stampedVariant(applicationIndex, activeTrainingVariantId);
        if (!activeTrainingVariant.supportsBackward && !isInferenceOnly()) {
            throw runtime_error("CustomLayer active training execution variant " +
                                std::to_string(activeTrainingVariantId) + " does not support backward execution.");
        }

        app.backwardAdditionalInputsByName.clear();
        app.backwardInputGradOutputsByName.clear();
        app.expectedBackwardErrorInputTensorIds.clear();
        app.upstreamInputNamesByOutput.clear();
        app.fusedCustomLossGradientsByOutput.clear();
        app.upstreamOutputNames.clear();
        app.backwardGradientPatternCompiled = false;

        if (isInferenceOnly() || isBackPropStub()) {
            stampAllForwardVariantsWithoutRetention();
            app.backwardGradientPatternCompiled = true;
            continue;
        }

        if (!applicationHasAnyDownstreamBackprop(applicationIndex)) {
            stampAllForwardVariantsWithoutRetention();
            pruneUpstreamErrorOutputsForApplication(applicationIndex);
            app.backwardAdditionalInputsByName.clear();
            app.backwardInputGradOutputsByName.clear();
            app.backwardGradientPatternCompiled = true;
            continue;
        }

        // Fused CustomLoss seeding currently inlines the loss-gradient expression into one flat
        // backward expression. A conditional backward is a PhysicalOutputs tree, and a conditional
        // CustomLoss gradient likewise cannot be cloned into that flat expression. Keep either case
        // on the ordinary materialized gradient path; notifying the owning loss before it compiles
        // makes it stamp its normal gradient expression into the error tensor.
        // The native shared backward consumes the ordinary materialized downstream
        // gradient tensor.  Do not inline a CustomLoss gradient into a second backward
        // construction path; the loss will stamp its normal gradient producer instead.
        // An embedding table's route may name an error input as the lookup's gradient, so a layer that trains one
        // keeps its real error inputs.
        const bool allowFusedCustomLossGradient =
            !executesNativeSharedBackwardPlan() && !applicationHasConditionalBackwardVariant(applicationIndex) &&
            embeddingTableParameterNames.empty();
        auto fusedCustomLossGradientCanInline = [&](const FusedCustomLossGradient& fused) {
            PreparedDynamicExpression::TensorMap gradientInputs;
            gradientInputs.emplace(fused.predictionsName, fused.predictionsTensor);
            gradientInputs.emplace(fused.labelsName, fused.labelsTensor);
            gradientInputs.emplace(fused.batchValidityMaskName, fused.batchValidityMask);

            DynamicExpressionBuild gradientBuild =
                fused.gradientExpression.build(gradientInputs, {}, computeStream(applicationIndex));
            return !gradientBuild.equation->physicalOutputs().isConditional();
        };

        // Snapshot the per-application downstream-gradient pattern at compile time. For a
        // given application, each output gradient either exists every backward pass or never
        // exists, based on the downstream topology observed during compileImpl(). Runtime
        // backward() only waits for this fixed set and the backward stamps are specialized
        // to this fixed partial upstream map.
        for (uint32_t outputPort = 0; outputPort < outputNames.size(); ++outputPort) {
            const uint32_t flat = outputFlatIndex(applicationIndex, outputPort);
            if (flat < errorInputs.size() && errorInputs[flat].has_value()) {
                app.expectedBackwardErrorInputTensorIds.insert(errorInputs[flat].value().getTensorId());
                auto fusedLossIt = fusedCustomLossGradientByOutputFlatIndex.find(flat);
                const bool canInlineFusedLoss =
                    fusedLossIt != fusedCustomLossGradientByOutputFlatIndex.end() && allowFusedCustomLossGradient &&
                    fusedCustomLossGradientCanInline(fusedLossIt->second);
                if (canInlineFusedLoss) {
                    app.fusedCustomLossGradientsByOutput.emplace(outputNames[outputPort], fusedLossIt->second);
                } else {
                    if (fusedLossIt != fusedCustomLossGradientByOutputFlatIndex.end() && fusedLossIt->second.ownerLoss != nullptr) {
                        fusedLossIt->second.ownerLoss->notifyFusedGradientUnregisteredFromDrivingLayer(
                            fusedLossIt->second.predictionsTensor);
                    }
                    app.upstreamInputNamesByOutput[outputNames[outputPort]] = errorInputNameForOutput(outputPort);
                }
                app.upstreamOutputNames.insert(outputNames[outputPort]);
            }
        }
        app.backwardGradientPatternCompiled = true;

        app.backwardAdditionalInputsByName = buildBackwardAdditionalInputs(applicationIndex);
        if (!app.backwardAdditionalInputsByName.empty()) {
            numBackwardApplications += 1;
        }

        // Keep every connected upstream error-output target for this application, even when a target is not
        // reachable from the subset of forward outputs that received incoming gradients. In that case AutoDiff
        // emits a zero gradient for the requested wrt input without requiring a synthetic upstream zero tensor.
        // This preserves graph-level backprop bookkeeping: upstream layers connected to the full input interface
        // still receive exactly one backward() call carrying a zero tensor for inactive input ports.
        std::vector<std::string> inputTargets;
        for (uint32_t inputPort = 0; inputPort < inputNames.size(); ++inputPort) {
            const uint32_t flat = inputFlatIndex(applicationIndex, inputPort);
            if (flat < errorOutputs.size() && errorOutputs[flat].has_value()) {
                inputTargets.push_back(inputNames[inputPort]);
            }
        }
        app.backwardInputGradOutputsByName = buildBackwardInputGradOutputs(applicationIndex);

        if (!embeddingTableParameterNames.empty()) {
            requireEmbeddingTableRouteSupport(applicationIndex);
        }

        std::vector<std::string> allTrainableParameterTargets;
        for (auto& parameter : parameters) {
            if (parameter->isTrainingEnabled()) {
                allTrainableParameterTargets.push_back(parameter->getName());
            }
        }

        auto combinedBackwardTargets = [](const std::vector<std::string>& inputs,
                                          const std::vector<std::string>& parameterTargets) {
            std::vector<std::string> targets = inputs;
            for (const std::string& parameterName : parameterTargets) {
                if (std::find(targets.begin(), targets.end(), parameterName) == targets.end()) {
                    targets.push_back(parameterName);
                }
            }
            return targets;
        };

        // Build the one generic clear VJP before deciding optimizer storage so each
        // flat dParameter can be classified directly from the exact combined VJP
        // that becomes the runtime owner; no second AutoDiff invocation is needed
        // merely to decide whether an optimizer can be grafted onto it. Graph-level
        // conditionals are included here as well. They remain ineligible for
        // optimizer fusion, but their one conditional VJP owns dInput and every
        // materialized dParameter together.
        if (!wantsNativeSharedBackwardPlan() &&
            !app.backwardAdditionalInputsByName.empty() &&
            !allTrainableParameterTargets.empty()) {
            for (DynamicExpressionVariantId buildVariantId : executionVariantIds) {
                StampedExecutionVariant& buildVariant = stampedVariant(applicationIndex, buildVariantId);
                if (!buildVariant.supportsBackward) {
                    continue;
                }

                std::vector<std::string> activeParameterTargets =
                    app.forwardPrepared->equationForVariant(buildVariantId).filterTensorInputNamesReachableFromOutputs(
                        allTrainableParameterTargets, app.upstreamOutputNames);
                if (activeParameterTargets.empty() && !allTrainableParameterTargets.empty() &&
                    !app.upstreamOutputNames.empty()) {
                    activeParameterTargets = allTrainableParameterTargets;
                }
                buildVariant.activeParameterTargetNames =
                    std::unordered_set<std::string>(activeParameterTargets.begin(), activeParameterTargets.end());

                // An embedding table is a target only where it is active: it has no dense gradient to clear to zero.
                std::vector<std::string> clearParameterTargets;
                clearParameterTargets.reserve(allTrainableParameterTargets.size());
                for (const std::string& parameterName : allTrainableParameterTargets) {
                    if (!embeddingTableParameterNames.contains(parameterName) ||
                        buildVariant.activeParameterTargetNames.contains(parameterName)) {
                        clearParameterTargets.push_back(parameterName);
                    }
                }
                const std::vector<std::string> clearTargets =
                    combinedBackwardTargets(inputTargets, clearParameterTargets);
                buildVariant.genericSharedBackwardClearBuild = buildBackwardOutputsForApplication(
                    applicationIndex, buildVariantId, clearTargets, GradientAccumulationTargets{});
                for (const std::string& tableName : embeddingTableParameterNames) {
                    if (!buildVariant.activeParameterTargetNames.contains(tableName)) {
                        continue;
                    }
                    bool routed = false;
                    for (const EmbeddingTableGradientRoute& route :
                         buildVariant.genericSharedBackwardClearBuild->embedding_table_gradient_routes) {
                        routed = routed || route.table_input_name == tableName;
                    }
                    if (!routed) {
                        throw runtime_error("CustomLayer embedding table parameter '" + tableName +
                                            "' gets no gradient from the outputs this application trains.");
                    }
                }
                onGenericSharedBackwardBuildCreated(
                    applicationIndex,
                    buildVariantId,
                    buildVariant.genericSharedBackwardClearBuild.value(),
                    GradientAccumulationTargets{});
            }
        }

        if (!compiledOptimizers) {
            // Restore optimizer fusion only when one application owns the complete
            // parameter gradient and that dParameter is expression-local.
            // A GEMM/conv/reduction/RMSNorm/custom-CUDA/etc. anywhere in the dParameter
            // dependency subgraph is a physical stage boundary, so that parameter keeps
            // a materialized dW and the optimizer remains downstream of backward.
            if (canFuseOptimizerUpdatesForApplication(applicationIndex) &&
                !wantsNativeSharedBackwardPlan() &&
                !applicationHasConditionalBackwardVariant(applicationIndex)) {
                for (const auto& parameter : parameters) {
                    if (parameter->isTrainingEnabled() && parameter->hasOptimizer() &&
                        parameter->getOptimizer() != nullptr &&
                        parameter->getOptimizer()->supportsDenseUpdateFusion() &&
                        !embeddingTableParameterNames.contains(parameter->getName())) {
                        expressionFusedOptimizerParameterNames.insert(parameter->getName());
                    }
                }

                for (DynamicExpressionVariantId candidateVariantId : executionVariantIds) {
                    const StampedExecutionVariant& candidateVariant = stampedVariant(applicationIndex, candidateVariantId);
                    if (!candidateVariant.supportsBackward || expressionFusedOptimizerParameterNames.empty()) {
                        continue;
                    }
                    if (!candidateVariant.genericSharedBackwardClearBuild.has_value() ||
                        !candidateVariant.genericSharedBackwardClearBuild->outputs.expr ||
                        candidateVariant.genericSharedBackwardClearBuild->outputs.isConditional()) {
                        // Optimizer storage is chosen once for the parameter, not per
                        // execution variant. If any backward-capable variant cannot be
                        // classified from the one shared clear VJP, none of the remaining
                        // candidates may safely omit their materialized gradient buffer.
                        expressionFusedOptimizerParameterNames.clear();
                        break;
                    }

                    std::unordered_map<std::string, uint32_t> gradientNodeByParameter;
                    for (const NamedOutput& output : candidateVariant.genericSharedBackwardClearBuild->outputs.outputs) {
                        constexpr const char* suffix = "_grad";
                        constexpr size_t suffixLen = 5;
                        if (output.name.size() >= suffixLen &&
                            output.name.compare(output.name.size() - suffixLen, suffixLen, suffix) == 0) {
                            gradientNodeByParameter.emplace(
                                output.name.substr(0, output.name.size() - suffixLen), output.node_idx);
                        }
                    }

                    // Dense-gradient allocation is global to the optimizer. A parameter
                    // may be optimizer-fused only if it is active in *every* backward-
                    // capable variant. If a clear contribution selects a branch/output
                    // where the parameter is inactive, Thor still needs to establish a
                    // real zero gradient and run the ordinary optimizer semantics (which
                    // can matter for momentum/weight decay even when dW == 0). Therefore
                    // an inactive variant forces that parameter back to materialized dW.
                    std::vector<std::string> candidates(
                        expressionFusedOptimizerParameterNames.begin(),
                        expressionFusedOptimizerParameterNames.end());
                    for (const std::string& parameterName : candidates) {
                        if (!candidateVariant.activeParameterTargetNames.contains(parameterName)) {
                            expressionFusedOptimizerParameterNames.erase(parameterName);
                            continue;
                        }
                        const auto gradIt = gradientNodeByParameter.find(parameterName);
                        if (gradIt == gradientNodeByParameter.end() ||
                            expressionSubgraphContainsStageBoundary(
                                *candidateVariant.genericSharedBackwardClearBuild->outputs.expr, gradIt->second)) {
                            expressionFusedOptimizerParameterNames.erase(parameterName);
                        }
                    }
                }
            }

            for (const auto& parameter : parameters) {
                if (!parameter->isTrainable() || embeddingTableParameterNames.contains(parameter->getName())) {
                    continue;
                }
                const bool materializeDenseGradient =
                    !expressionFusedOptimizerParameterNames.contains(parameter->getName());
                declareDenseGradientDataType(parameter);
                parameter->compileOptimizer(gradientUpdateStream, isInferenceOnly(), materializeDenseGradient);
            }
            compiledOptimizers = true;
        }

        if (executesNativeSharedBackwardPlan() && applications.size() != 1) {
            throw runtime_error(
                "Native shared-backward execution currently requires exactly one physical application; "
                "Attention's public layer contract provides one application.");
        }
        if (executesNativeSharedBackwardPlan() && !wantsNativeSharedBackwardPlan()) {
            throw runtime_error("Native shared-backward execution requires native shared-backward stamping.");
        }

        for (DynamicExpressionVariantId variantId : executionVariantIds) {
            StampedExecutionVariant& variant = stampedVariant(applicationIndex, variantId);
            if (!variant.supportsBackward) {
                static const ConditionalForwardRetentionMap noRetainedForwardNodes;
                static const ConditionalForwardRetentionMap noRetainedForwardPreactivationNodes;
                stampForwardVariant(variantId, noRetainedForwardNodes, noRetainedForwardPreactivationNodes);
                continue;
            }

            std::vector<std::string> activeParameterTargets;
            if (variant.genericSharedBackwardClearBuild.has_value()) {
                for (const std::string& parameterName : allTrainableParameterTargets) {
                    if (variant.activeParameterTargetNames.contains(parameterName)) {
                        activeParameterTargets.push_back(parameterName);
                    }
                }
            } else {
                activeParameterTargets =
                    app.forwardPrepared->equationForVariant(variantId).filterTensorInputNamesReachableFromOutputs(
                        allTrainableParameterTargets, app.upstreamOutputNames);
                if (activeParameterTargets.empty() && !allTrainableParameterTargets.empty() &&
                    !app.upstreamOutputNames.empty()) {
                    // The reachability filter is an optimization for reducing the set of
                    // parameter-gradient targets. It must not be allowed to turn a live
                    // backward path into a silent no-op optimizer update.
                    activeParameterTargets = allTrainableParameterTargets;
                }
                variant.activeParameterTargetNames =
                    std::unordered_set<std::string>(activeParameterTargets.begin(), activeParameterTargets.end());
            }

            // Construct the production generic shared-VJP builds. Each build is
            // one complete VJP for one application contribution; clear versus
            // accumulate changes gradient-commit semantics, not VJP cardinality
            // within that contribution. The clear build must establish every
            // trainable parameter gradient (including an explicit zero for an
            // unreachable/inactive parameter), while the accumulate build only
            // contributes parameters reachable from this execution variant. dInput
            // always overwrites; only parameter targets accumulate.
            //
            // Native shared-backward specializations already own a one-VJP path.
            // For conditionals, FusedEquation's reachability query conservatively
            // keeps every requested parameter target because branch selection is a
            // runtime decision; conditional AutoDiff then emits zero-on-clear or
            // preserve-on-accumulate behavior for a parameter absent from the
            // selected branch.
            if (!wantsNativeSharedBackwardPlan() &&
                !app.backwardAdditionalInputsByName.empty() &&
                !allTrainableParameterTargets.empty()) {
                std::vector<std::string> accumulateParameterTargets;
                accumulateParameterTargets.reserve(activeParameterTargets.size());
                for (const std::string& parameterName : activeParameterTargets) {
                    if (!expressionFusedOptimizerParameterNames.contains(parameterName)) {
                        accumulateParameterTargets.push_back(parameterName);
                    }
                }
                const std::vector<std::string> accumulateTargets =
                    combinedBackwardTargets(inputTargets, accumulateParameterTargets);
                // With exactly one physical application, this application is always
                // the first and only contribution in a backward pass, so an
                // accumulate variant is unreachable regardless of how many materialized
                // parameter gradients it owns. Multi-application layers retain the
                // clear/accumulate pair.
                const bool accumulatePlanCanEverRun = applications.size() > 1;
                if (accumulatePlanCanEverRun && !accumulateTargets.empty()) {
                    const GradientAccumulationTargets accumulateWrtNames(
                        accumulateParameterTargets.begin(), accumulateParameterTargets.end());
                    variant.genericSharedBackwardAccumulateWrtNames = accumulateWrtNames;
                    variant.genericSharedBackwardAccumulateBuild = buildBackwardOutputsForApplication(
                        applicationIndex, variantId, accumulateTargets, accumulateWrtNames);
                    onGenericSharedBackwardBuildCreated(
                        applicationIndex,
                        variantId,
                        variant.genericSharedBackwardAccumulateBuild.value(),
                        accumulateWrtNames);
                }
            }

            if (wantsNativeSharedBackwardPlan() && !app.backwardAdditionalInputsByName.empty() &&
                app.fusedCustomLossGradientsByOutput.empty()) {
                std::vector<std::string> combinedTargets = inputTargets;
                for (const std::string& parameterName : activeParameterTargets) {
                    if (std::find(combinedTargets.begin(), combinedTargets.end(), parameterName) == combinedTargets.end()) {
                        combinedTargets.push_back(parameterName);
                    }
                }

                if (!combinedTargets.empty()) {
                    // The native shared VJP participates in the same generic
                    // retained-forward contract as every other flat backward graph.
                    // Preflight the VJP before stamping the real forward, retain the
                    // exact computed primals it declares, then bind those tensors into
                    // the one shared backward. This replaces the old Attention-only
                    // Q/K/V/O saved-input enumeration and also covers projection/post-op
                    // intermediates without replay or ad-hoc special cases.
                    BackwardBuildResult sharedBackwardBuild = buildBackwardOutputsForApplication(
                        applicationIndex, variantId, combinedTargets, false);

                    ConditionalForwardRetentionMap retainedForwardNodes;
                    ConditionalForwardRetentionMap retainedForwardPreactivationNodes;
                    for (const ForwardValueRequirement& requirement : sharedBackwardBuild.forward_value_requirements) {
                        if (requirement.forward_node_index == UINT32_MAX || requirement.backward_input_name.empty()) {
                            throw runtime_error("Native shared backward produced an incomplete saved-forward requirement.");
                        }
                        switch (requirement.kind) {
                            case ForwardValueRequirementKind::NodeOutput:
                                retainedForwardNodes[requirement.conditional_branch_path].push_back(
                                    requirement.forward_node_index);
                                break;
                            case ForwardValueRequirementKind::Preactivation:
                                retainedForwardPreactivationNodes[requirement.conditional_branch_path].push_back(
                                    requirement.forward_node_index);
                                break;
                            case ForwardValueRequirementKind::ConditionalPredicate:
                                // The forward conditional already materializes its
                                // predicate tensor; no hidden retained output is
                                // needed for the branch decision.
                                break;
                            default:
                                throw runtime_error("Native shared backward produced an unknown saved-forward requirement kind.");
                        }
                    }
                    for (auto& [path, nodes] : retainedForwardNodes) {
                        (void)path;
                        std::sort(nodes.begin(), nodes.end());
                        nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
                    }
                    for (auto& [path, nodes] : retainedForwardPreactivationNodes) {
                        (void)path;
                        std::sort(nodes.begin(), nodes.end());
                        nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
                    }

                    stampForwardVariant(variantId, retainedForwardNodes, retainedForwardPreactivationNodes);

                    PhysicalOutputs& sharedBackwardOutputs = sharedBackwardBuild.outputs;
                    FusedEquation sharedBackwardEquation =
                        FusedEquation::compile(sharedBackwardOutputs, placement.getDeviceNum());
                    PreparedDynamicExpression::TensorMap availableSharedBackwardInputs =
                        app.forwardPrepared->stampInputs();
                    for (const auto& [name, tensor] : app.backwardAdditionalInputsByName) {
                        availableSharedBackwardInputs[name] = tensor;
                    }
                    if (variant.forward == nullptr) {
                        throw runtime_error("Native shared backward requires the real forward execution plan.");
                    }
                    bindRetainedForwardValues(sharedBackwardBuild, *variant.forward, availableSharedBackwardInputs);

                    // Retained-forward bindings are a superset of the inputs used by
                    // any particular differentiated target set. Stamp only the ABI
                    // actually declared by this shared backward equation.
                    PreparedDynamicExpression::TensorMap sharedBackwardInputs =
                        filterTensorInputsForPhysicalOutputs(availableSharedBackwardInputs, sharedBackwardOutputs);
                    PreparedDynamicExpression::TensorScalarMap sharedBackwardTensorScalarInputs =
                        filterTensorScalarInputsForPhysicalOutputs(
                            app.forwardPrepared->tensorScalarInputsForVariant(variantId), sharedBackwardOutputs);

                    PreparedDynamicExpression::TensorMap sharedBackwardPreallocatedOutputs;
                    if (executesNativeSharedBackwardPlan()) {
                        // One native backward owns every requested gradient destination. Input
                        // gradients go directly to their graph-connected error tensors and parameter
                        // gradients go directly to the optimizer-owned materialized buffers. No
                        // second VJP, temporary gradient, or D2D save/copy is introduced.
                        PreparedDynamicExpression::TensorMap candidateOutputs = app.backwardInputGradOutputsByName;
                        for (const std::string& parameterName : activeParameterTargets) {
                            shared_ptr<PhysicalParameter> targetParameter;
                            for (const auto& parameter : parameters) {
                                if (parameter->getName() == parameterName) {
                                    targetParameter = parameter;
                                    break;
                                }
                            }
                            if (targetParameter == nullptr || !targetParameter->hasOptimizer() ||
                                targetParameter->getOptimizer() == nullptr ||
                                !targetParameter->getOptimizer()->getWeightsGradient().has_value()) {
                                throw runtime_error(
                                    "Native shared backward requires an optimizer-owned materialized gradient buffer for parameter '" +
                                    parameterName + "'.");
                            }
                            candidateOutputs.emplace(
                                parameterName + "_grad", targetParameter->getOptimizer()->getWeightsGradient().value());
                        }

                        for (const NamedOutput& output : sharedBackwardOutputs.outputs) {
                            auto outputIt = candidateOutputs.find(output.name);
                            if (outputIt == candidateOutputs.end()) {
                                throw runtime_error(
                                    "Native shared backward has no preallocated physical destination for output '" +
                                    output.name + "'.");
                            }
                            sharedBackwardPreallocatedOutputs.emplace(output.name, outputIt->second);
                        }
                    }

                    auto sharedBackwardPlan = std::make_shared<StampedExecutionPlan>(
                        sharedBackwardEquation.stampForImmediateCrossPlanBackwardLinking(
                            sharedBackwardInputs,
                            computeStream(applicationIndex),
                            sharedBackwardTensorScalarInputs,
                            sharedBackwardPreallocatedOutputs));
                    sharedBackwardPlan->linkRmsNormBackwardStatesFrom(*variant.forward);
                    sharedBackwardPlan->linkLayerNormBackwardStatesFrom(*variant.forward);
                    sharedBackwardPlan->linkAttentionBackwardStatesFrom(*variant.forward);
                    sharedBackwardPlan->linkReduceMinMaxBackwardWinnersFrom(*variant.forward);
                    sharedBackwardPlan->linkPackedTailSanitizationsFrom(*variant.forward);
                    sharedBackwardPlan->linkDirectConv1dKeptPreactivationsFrom(*variant.forward);
                    variant.forward->rebuildConditionalGraphsAfterCrossPlanLinking();
                    sharedBackwardPlan->rebuildConditionalGraphsAfterCrossPlanLinking();
                    detail::auditBackwardAgainstForwardIfEnabled(*variant.forward, *sharedBackwardPlan);  // THOR_EXPRESSION_PLAN_AUDIT
                    variant.nativeSharedBackward = sharedBackwardPlan;
                    onNativeSharedBackwardExecutionVariantStamped(applicationIndex, variantId, sharedBackwardPlan);
                }
            }

            if (wantsNativeSharedBackwardPlan() && variant.forward == nullptr) {
                static const ConditionalForwardRetentionMap noRetainedForwardNodes;
                static const ConditionalForwardRetentionMap noRetainedForwardPreactivationNodes;
                stampForwardVariant(variantId, noRetainedForwardNodes, noRetainedForwardPreactivationNodes);
            }

            if (executesNativeSharedBackwardPlan()) {
                if (!app.backwardAdditionalInputsByName.empty() && variant.nativeSharedBackward == nullptr) {
                    throw runtime_error("Native shared backward execution requires a stamped shared backward plan.");
                }
                // Attention's parameter gradients are already outputs of the one shared VJP.
                // Do not stamp backwardWeights{Clear,Accumulate} or a fused optimizer plan,
                // any of which would independently differentiate the forward expression again.
                continue;
            }

            if (trainingUpdateDiagnosticsEnabled()) {
                std::fprintf(stderr,
                             "THOR_TRAINING_UPDATE_DIAGNOSTIC layer=%s app=%u variant=%u compile_backward downstream=%d fused_loss=%d backward_additional_inputs=%zu upstream_outputs=%s all_trainable=%s active_trainable=%s gradient_update_stream=%d\n",
                             diagnosticLabel().c_str(),
                             applicationIndex,
                             variantId,
                             applicationHasAnyDownstreamBackprop(applicationIndex) ? 1 : 0,
                             applicationHasFusedCustomLossGradient(applicationIndex) ? 1 : 0,
                             app.backwardAdditionalInputsByName.size(),
                             joinNames(app.upstreamOutputNames).c_str(),
                             joinNames(allTrainableParameterTargets).c_str(),
                             joinNames(variant.activeParameterTargetNames).c_str(),
                             gradientUpdateStream.has_value() ? 1 : 0);
            }

            std::vector<std::string> fusedParameterTargets;
            // Optimizer fusion is restored only for active parameters whose complete
            // dParameter subgraph was proven expression-local above. The
            // optimizer is grafted onto the one shared VJP below; this list must not
            // cause a second differentiated parameter-gradient graph.
            for (const std::string& parameterName : activeParameterTargets) {
                if (expressionFusedOptimizerParameterNames.contains(parameterName)) {
                    fusedParameterTargets.push_back(parameterName);
                    variant.optimizerUpdateFusedParameterNames.insert(parameterName);
                }
            }

            std::vector<std::string> allMaterializedParameterTargets;
            std::vector<std::string> activeMaterializedParameterTargets;
            PreparedDynamicExpression::TensorMap allMaterializedParameterPreallocatedOutputs;
            PreparedDynamicExpression::TensorMap activeMaterializedParameterPreallocatedOutputs;
            std::unordered_map<std::string, Tensor> parameterStorageByName;

            for (auto& parameter : parameters) {
                if (!parameter->isTrainingEnabled()) {
                    continue;
                }

                THOR_THROW_IF_FALSE(parameter->hasOptimizer());
                const shared_ptr<Optimizer>& parameterOptimizer = parameter->getOptimizer();
                THOR_THROW_IF_FALSE(parameterOptimizer != nullptr);
                THOR_THROW_IF_FALSE(parameter->getStorage().has_value());
                parameterStorageByName[parameter->getName()] = parameter->getStorage().value();

                if (variant.optimizerUpdateFusedParameterNames.contains(parameter->getName())) {
                    continue;
                }
                if (embeddingTableParameterNames.contains(parameter->getName())) {
                    // Trained by the embedding backward: it has no dense gradient buffer.
                    continue;
                }

                const std::optional<Tensor> gradientTensor = parameterOptimizer->getWeightsGradient();
                if (!gradientTensor.has_value()) {
                    // Dense optimizer fusion intentionally compiles fusion-capable parameters without an
                    // optimizer-owned gradient buffer. A parameter can nevertheless be inactive for this
                    // execution variant/application (for example, when only one of several CustomLayer
                    // outputs participates in backprop). Such a parameter is neither fused nor materialized
                    // for this variant and needs no gradient clear/update at runtime.
                    //
                    // An *active* non-fused parameter without a dense buffer would be a real ownership bug:
                    // its gradient has nowhere to go. Keep that case as a hard failure instead of silently
                    // dropping a contribution.
                    if (variant.activeParameterTargetNames.contains(parameter->getName())) {
                        throw runtime_error(
                            "CustomLayer active non-fused parameter '" + parameter->getName() +
                            "' has no optimizer-owned materialized gradient buffer.");
                    }
                    continue;
                }

                const std::string gradName = parameter->getName() + "_grad";
                allMaterializedParameterTargets.push_back(parameter->getName());
                allMaterializedParameterPreallocatedOutputs[gradName] = gradientTensor.value();
                if (variant.activeParameterTargetNames.contains(parameter->getName())) {
                    activeMaterializedParameterTargets.push_back(parameter->getName());
                    activeMaterializedParameterPreallocatedOutputs[gradName] = gradientTensor.value();
                }
            }

            const bool useGenericSharedBackwardOwnership =
                variant.genericSharedBackwardClearBuild.has_value();

            // Generic trainable CustomLayer variants have exactly one derivative
            // owner: the combined shared VJP. The only remaining split
            // backward build is the parameterless/non-trainable dInput-only path.
            // Preflight it before stamping the real forward so retained primals bind
            // to the one forward plan that will actually execute.
            std::optional<BackwardBuildResult> backwardErrorBuild;
            if (!app.backwardAdditionalInputsByName.empty() &&
                !useGenericSharedBackwardOwnership &&
                !inputTargets.empty()) {
                backwardErrorBuild = buildBackwardOutputsForApplication(
                    applicationIndex, variantId, inputTargets, false);
            }

            ConditionalForwardRetentionMap retainedForwardNodes;
            ConditionalForwardRetentionMap retainedForwardPreactivationNodes;
            auto appendRequirements = [&](const std::optional<BackwardBuildResult>& build) {
                if (!build.has_value()) {
                    return;
                }
                for (const ForwardValueRequirement& requirement : build->forward_value_requirements) {
                    if (requirement.forward_node_index == UINT32_MAX || requirement.backward_input_name.empty()) {
                        throw runtime_error("CustomLayer saved-forward preflight produced an incomplete saved-forward requirement.");
                    }
                    switch (requirement.kind) {
                        case ForwardValueRequirementKind::NodeOutput:
                            retainedForwardNodes[requirement.conditional_branch_path].push_back(
                                requirement.forward_node_index);
                            break;
                        case ForwardValueRequirementKind::Preactivation:
                            retainedForwardPreactivationNodes[requirement.conditional_branch_path].push_back(
                                requirement.forward_node_index);
                            break;
                        case ForwardValueRequirementKind::ConditionalPredicate:
                            // The predicate is already a durable output of the
                            // forward conditional's predicate child plan.
                            break;
                        default:
                            throw runtime_error("CustomLayer saved-forward preflight produced an unknown saved-forward requirement kind.");
                    }
                }
            };
            appendRequirements(backwardErrorBuild);
            // the shared plans are linked to this same real forward,
            // so its retention set includes the combined VJPs. Under generic
            // shared ownership (flat or conditional) the legacy split builds
            // above are intentionally absent.
            appendRequirements(variant.genericSharedBackwardClearBuild);
            appendRequirements(variant.genericSharedBackwardAccumulateBuild);
            for (auto& [path, nodes] : retainedForwardNodes) {
                (void)path;
                std::sort(nodes.begin(), nodes.end());
                nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
            }
            for (auto& [path, nodes] : retainedForwardPreactivationNodes) {
                (void)path;
                std::sort(nodes.begin(), nodes.end());
                nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
            }

            if (variant.forward == nullptr) {
                stampForwardVariant(variantId, retainedForwardNodes, retainedForwardPreactivationNodes);
            } else if (!retainedForwardNodes.empty() || !retainedForwardPreactivationNodes.empty()) {
                // A specialization that asks for the legacy native shared plan but does
                // not execute it would have stamped the forward before the generic saved-forward
                // requirements were known. No current layer has that contract; reject it
                // rather than silently replacing the plan and invalidating native state.
                throw runtime_error(
                    "CustomLayer cannot add generic saved-forward retention after a native-shared forward plan was stamped.");
            }

            // stamp the combined generic VJPs against their physical
            // destinations. These plans are the sole runtime owner for generic
            // trainable variants, including conditionals. dInput is graph-connected
            // directly and dParameter writes optimizer-owned materialized buffers.
            auto exactPreallocatedOutputsForBuild = [](const BackwardBuildResult& build,
                                                       const PreparedDynamicExpression::TensorMap& candidates,
                                                       const char* planKind) {
                PreparedDynamicExpression::TensorMap exactOutputs;
                for (const NamedOutput& output : build.outputs.outputs) {
                    const auto candidateIt = candidates.find(output.name);
                    if (candidateIt == candidates.end()) {
                        throw runtime_error(
                            std::string("CustomLayer ") + planKind +
                            " shared backward has no preallocated destination for output '" + output.name + "'.");
                    }
                    exactOutputs.emplace(output.name, candidateIt->second);
                }
                return exactOutputs;
            };

            if (variant.genericSharedBackwardClearBuild.has_value()) {
                PreparedDynamicExpression::TensorMap clearCandidates = app.backwardInputGradOutputsByName;
                clearCandidates.insert(allMaterializedParameterPreallocatedOutputs.begin(),
                                       allMaterializedParameterPreallocatedOutputs.end());

                // The embedding tables this backward trains (AutoDiff's routes). A table's lookup gradient is either
                // one of this application's error inputs, or one more output of the backward plan, written to a
                // tensor allocated here: the lookup's output dims, [indices..., embedding_dim], in the dtype the route
                // output is stored in.
                const std::vector<EmbeddingTableGradientRoute>& tableRoutes =
                    variant.genericSharedBackwardClearBuild->embedding_table_gradient_routes;
                variant.embeddingTableTrainings.clear();
                for (const EmbeddingTableGradientRoute& route : tableRoutes) {
                    EmbeddingTableTraining training;
                    training.parameterName = route.table_input_name;
                    training.readsErrorInput = route.lookup_grad_is_backward_input;
                    if (!route.lookup_grad_is_backward_input) {
                        const auto tableIt = parameterStorageByName.find(route.table_input_name);
                        const auto indicesIt = app.forwardPrepared->stampInputs().find(route.indices_input_name);
                        std::optional<DataType> lookupGradientDType;
                        for (const NamedOutput& output : variant.genericSharedBackwardClearBuild->outputs.outputs) {
                            if (output.name == route.lookup_grad_name) {
                                lookupGradientDType = output.materialization.storage_dtype;
                            }
                        }
                        if (tableIt == parameterStorageByName.end() || tableIt->second.getDimensions().size() != 2 ||
                            indicesIt == app.forwardPrepared->stampInputs().end() || !lookupGradientDType.has_value()) {
                            throw runtime_error("CustomLayer embedding table route for parameter '" + route.table_input_name +
                                                "' does not resolve to a table, an indices input and a lookup-gradient dtype.");
                        }
                        std::vector<uint64_t> lookupGradientDims = indicesIt->second.getDimensions();
                        lookupGradientDims.push_back(tableIt->second.getDimensions()[1]);
                        ScopedGpuAllocationContext lookupGradientLabel("backward_plan: " + getLayerType());
                        training.lookupGradient =
                            Tensor(placement, TensorDescriptor(lookupGradientDType.value(), lookupGradientDims));
                        clearCandidates[route.lookup_grad_name] = training.lookupGradient.value();
                    }
                    variant.embeddingTableTrainings.push_back(std::move(training));
                }

                // With no outputs there is nothing to compute: every target is an embedding table whose lookup gradient
                // is an error input, and the embedding backward is this variant's whole backward.
                const bool embeddingTablesAreTheWholeBackward =
                    !tableRoutes.empty() && variant.genericSharedBackwardClearBuild->outputs.outputs.empty();
                if (!embeddingTablesAreTheWholeBackward) {
                    if (!fusedParameterTargets.empty()) {
                        variant.genericSharedBackwardClear = buildGenericSharedBackwardWithFusedOptimizerPlan(
                            applicationIndex,
                            variantId,
                            variant.genericSharedBackwardClearBuild.value(),
                            fusedParameterTargets,
                            clearCandidates,
                            parameterStorageByName,
                            computeStream(applicationIndex));
                    } else {
                        PreparedDynamicExpression::TensorMap clearPreallocatedOutputs =
                            exactPreallocatedOutputsForBuild(
                                variant.genericSharedBackwardClearBuild.value(), clearCandidates, "clear");
                        variant.genericSharedBackwardClear = stampBackwardForApplication(
                            applicationIndex,
                            variantId,
                            variant.genericSharedBackwardClearBuild.value(),
                            false,
                            clearPreallocatedOutputs,
                            computeStream(applicationIndex));
                    }

                    if (variant.genericSharedBackwardClear == nullptr) {
                        throw runtime_error("CustomLayer failed to stamp the generic shared clear backward plan.");
                    }
                    onGenericSharedBackwardExecutionVariantStamped(
                        applicationIndex,
                        variantId,
                        variant.genericSharedBackwardClear,
                        GradientAccumulationTargets{});
                }

                // Compile each table's embedding backward against the tensors it reads.
                for (size_t routeIndex = 0; routeIndex < tableRoutes.size(); ++routeIndex) {
                    const EmbeddingTableGradientRoute& route = tableRoutes[routeIndex];
                    EmbeddingTableTraining& training = variant.embeddingTableTrainings[routeIndex];
                    shared_ptr<PhysicalParameter> tableParameter;
                    for (const auto& parameter : parameters) {
                        if (parameter->getName() == route.table_input_name) {
                            tableParameter = parameter;
                        }
                    }
                    const auto tableIt = parameterStorageByName.find(route.table_input_name);
                    const auto indicesIt = app.forwardPrepared->stampInputs().find(route.indices_input_name);
                    std::optional<Tensor> lookupGradient = training.lookupGradient;
                    if (route.lookup_grad_is_backward_input) {
                        const auto errorInputIt = app.backwardAdditionalInputsByName.find(route.lookup_grad_name);
                        if (errorInputIt != app.backwardAdditionalInputsByName.end()) {
                            lookupGradient = errorInputIt->second;
                            training.errorInputTensorId = errorInputIt->second.getTensorId();
                        }
                    }
                    if (tableParameter == nullptr || tableIt == parameterStorageByName.end() ||
                        tableIt->second.getDimensions().size() != 2 ||
                        indicesIt == app.forwardPrepared->stampInputs().end() || !lookupGradient.has_value()) {
                        throw runtime_error("CustomLayer embedding table route for parameter '" + route.table_input_name +
                                            "' does not resolve to a table, an indices input and a lookup gradient.");
                    }
                    training.backward = std::make_shared<EmbeddingTableBackward>(indicesIt->second,
                                                                                 lookupGradient.value(),
                                                                                 tableIt->second,
                                                                                 tableParameter->getOptimizer(),
                                                                                 tableIt->second.getDimensions()[0],
                                                                                 tableIt->second.getDimensions()[1],
                                                                                 route.padding_index,
                                                                                 gradientUpdateStream.value());
                    training.logicalByteCount = embeddingTableBackwardLogicalBytes(
                        indicesIt->second, lookupGradient.value(), tableIt->second.getDataType(), tableIt->second.getDimensions()[1]);
                    training.logicalBatchExtent = logicalBatchCapacityFromTensor(indicesIt->second);
                }
            }

            if (variant.genericSharedBackwardAccumulateBuild.has_value()) {
                PreparedDynamicExpression::TensorMap accumulateCandidates = app.backwardInputGradOutputsByName;
                accumulateCandidates.insert(activeMaterializedParameterPreallocatedOutputs.begin(),
                                            activeMaterializedParameterPreallocatedOutputs.end());
                PreparedDynamicExpression::TensorMap accumulatePreallocatedOutputs =
                    exactPreallocatedOutputsForBuild(
                        variant.genericSharedBackwardAccumulateBuild.value(), accumulateCandidates, "accumulate");
                const GradientAccumulationTargets& accumulateWrtNames =
                    variant.genericSharedBackwardAccumulateWrtNames;

                variant.genericSharedBackwardAccumulate = stampBackwardForApplication(
                    applicationIndex,
                    variantId,
                    variant.genericSharedBackwardAccumulateBuild.value(),
                    true,
                    accumulatePreallocatedOutputs,
                    computeStream(applicationIndex));
                if (variant.genericSharedBackwardAccumulate == nullptr) {
                    throw runtime_error("CustomLayer failed to stamp the generic shared accumulate backward plan.");
                }
                onGenericSharedBackwardExecutionVariantStamped(
                    applicationIndex,
                    variantId,
                    variant.genericSharedBackwardAccumulate,
                    accumulateWrtNames);
            }

            if (backwardErrorBuild.has_value()) {
                variant.backwardError = stampBackwardForApplication(applicationIndex,
                                                                    variantId,
                                                                    backwardErrorBuild.value(),
                                                                    false,
                                                                    app.backwardInputGradOutputsByName,
                                                                    computeStream(applicationIndex));
            }

            if (trainingUpdateDiagnosticsEnabled()) {
                std::fprintf(stderr,
                             "THOR_TRAINING_UPDATE_DIAGNOSTIC layer=%s app=%u variant=%u compile_parameter_targets fused=%s all_materialized=%s active_materialized=%s materialized_preallocated_outputs=%zu active_preallocated_outputs=%zu\n",
                             diagnosticLabel().c_str(),
                             applicationIndex,
                             variantId,
                             joinNames(fusedParameterTargets).c_str(),
                             joinNames(allMaterializedParameterTargets).c_str(),
                             joinNames(activeMaterializedParameterTargets).c_str(),
                             allMaterializedParameterPreallocatedOutputs.size(),
                             activeMaterializedParameterPreallocatedOutputs.size());
            }

            if (useGenericSharedBackwardOwnership && variant.backwardError != nullptr) {
                throw runtime_error(
                    "CustomLayer generic shared backward cannot coexist with a split dInput backward owner.");
            }
        }
    }

    if (trainingUpdateDiagnosticsEnabled()) {
        for (uint32_t applicationIndex = 0; applicationIndex < applications.size(); ++applicationIndex) {
            const ApplicationState& app = applications[applicationIndex];
            for (const auto& [variantId, variant] : app.stampedVariants) {
                std::fprintf(stderr,
                             "THOR_TRAINING_UPDATE_DIAGNOSTIC layer=%s app=%u variant=%u compiled_stamps backward_supported=%d shared_clear=%d shared_accumulate=%d backward_error=%d expected_backward_errors=%zu num_backward_applications=%u\n",
                             diagnosticLabel().c_str(),
                             applicationIndex,
                             variantId,
                             variant.supportsBackward ? 1 : 0,
                             variant.genericSharedBackwardClear != nullptr ? 1 : 0,
                             variant.genericSharedBackwardAccumulate != nullptr ? 1 : 0,
                             variant.backwardError != nullptr ? 1 : 0,
                             app.expectedBackwardErrorInputTensorIds.size(),
                             numBackwardApplications);
            }
        }
    }

    // Now that every application has a compiled backward-gradient pattern, reset
    // the arrival bookkeeping from those fixed per-application expectations.
    clearBackwardArrivalBookkeeping();

    // This compile is against every parameter's current training state and the layer's current error inputs, so
    // nothing is waiting for a recompile. (The constructor's informExpressionBased() marks each parameter as needing
    // one; left set, it made the first forward compile the whole layer a second time.)
    for (const auto& parameter : parameters) {
        parameter->informExpressionRecompiled();
    }
    recompileBeforeNextForward = false;

    // Where the network's gradient work is on its data streams (Network::setGradientStreamsEnabled(false)), the
    // backward plans run their stages in order on their stream: no helper streams for the weights' gradients either.
    if (gradientsOnDataStreams()) {
        for (ApplicationState& app : applications) {
            for (auto& [variantId, variant] : app.stampedVariants) {
                (void)variantId;
                for (const std::shared_ptr<StampedExecutionPlan>& plan : {variant.backwardError,
                                                                          variant.nativeSharedBackward,
                                                                          variant.genericSharedBackwardClear,
                                                                          variant.genericSharedBackwardAccumulate}) {
                    if (plan != nullptr) {
                        plan->runStagesInOrder();
                    }
                }
            }
        }
    }

    // The plan that writes the weights' FP8 copies, where this layer quantizes them once (once a step in training).
    if (applications.size() == 1) {
        stampFp8WeightQuantization();
    }
    keepFp8ConvolutionFilters();
    // What is derived from parameters is written on the forward's stream.
    if (derivedInputs != nullptr) {
        if (applications.size() != 1) {
            throw runtime_error("CustomLayer: derived inputs are a layer of one application's.");
        }
        derivedInputs->compile(computeStream(0));
    }

    // An output no layer reads the values of (its FP8 copies are written in its place, on the tensor) is no part of the
    // network: no plan writes or reads it, so its memory goes back. The tensor stays the edge's handle, with its copies.
    if (fp8BlockCopies != nullptr && applications.size() == 1) {
        for (const std::string& outputName : fp8BlockCopies->unwritten) {
            const uint32_t outputFlat = outputFlatIndex(0, outputNameToPort.at(outputName));
            if (outputFlat < featureOutputs.size() && featureOutputs[outputFlat].has_value() && featureOutputs[outputFlat]->isInitialized()) {
                featureOutputs[outputFlat]->releaseValues();
            }
        }
    }
}

std::optional<Tensor> CustomLayer::createFeatureOutputTensor() {
    if (outputNames.size() != 1) {
        throw runtime_error("CustomLayer::createFeatureOutputTensor() without a connection type is only valid for single-output layers.");
    }
    std::optional<Tensor> featureOutput = inferFeatureOutputTensor(0, 0);
    THOR_THROW_IF_FALSE(featureOutput.has_value());
    return featureOutput;
}

std::optional<Tensor> CustomLayer::createErrorOutputTensor(bool backPropagateError, uint32_t connectionNumber) {
    if (!backPropagateError || isInferenceOnly()) {
        return std::nullopt;
    }

    DecodedConnection decoded = decodeInputConnectionType(static_cast<int>(connectionNumber));
    const uint32_t flat = inputFlatIndex(decoded.applicationIndex, decoded.portIndex);
    THOR_THROW_IF_FALSE(flat < featureInputs.size());
    THOR_THROW_IF_FALSE(featureInputs[flat].has_value());
    ScopedGpuAllocationContext allocationLabel("error_output: " + getLayerType());
    // In the input's gradient dtype: BF16 for an FP8 input (gradientDataTypeOf).
    return gradientTensorLike(featureInputs[flat].value());
}

std::optional<Tensor> CustomLayer::connectToPreviousLayer(
    Layer* previousLayer, std::optional<Tensor> featureInput, Stream stream, bool backPropagateError, int connectionType) {
    THOR_THROW_IF_FALSE(!compiled);

    const DecodedConnection decoded = decodeInputConnectionType(connectionType);
    ensureApplicationStorageAllocated(decoded.applicationIndex);
    const uint32_t flat = inputFlatIndex(decoded.applicationIndex, decoded.portIndex);

    THOR_THROW_IF_FALSE(featureInput.has_value());
    THOR_THROW_IF_FALSE(!previousLayers[flat].has_value());
    THOR_THROW_IF_FALSE(!featureInputs[flat].has_value());
    THOR_THROW_IF_FALSE(!errorOutputs[flat].has_value());

    previousLayers[flat] = previousLayer;
    featureInputs[flat] = featureInput;
    featureInputsConnectedForPorts[flat] = featureInput;
    streams[flat] = stream;
    errorOutputs[flat] = createErrorOutputTensor(backPropagateError, connectionType);
    errorOutputsConnectedForPorts[flat] = errorOutputs[flat];

    ensureNoDeviceCrossing(placement);
    return errorOutputs[flat];
}

bool CustomLayer::givesInputGradient(uint32_t inputPort) const {
    THOR_THROW_IF_FALSE(inputPort < inputNames.size());
    for (size_t flat = inputPort; flat < errorOutputs.size(); flat += inputNames.size()) {
        if (errorOutputs[flat].has_value()) return true;
    }
    return false;
}

void CustomLayer::connectToNextLayer(Layer* nextLayer, int driverConnectionType, int loaderConnectionType) {
    THOR_THROW_IF_FALSE(!compiled);

    const DecodedConnection decoded = decodeOutputConnectionType(driverConnectionType);
    ensureApplicationStorageAllocated(decoded.applicationIndex);
    const uint32_t flat = outputFlatIndex(decoded.applicationIndex, decoded.portIndex);

    if (!featureOutputs[flat].has_value()) {
        ScopedGpuAllocationContext allocationLabel("feature_output: " + getLayerType());
        std::optional<Tensor> outputTensor = inferFeatureOutputTensor(decoded.applicationIndex, decoded.portIndex);
        THOR_THROW_IF_FALSE(outputTensor.has_value());
        featureOutputs[flat] = outputTensor;
        featureOutputsConnectedForPorts[flat] = outputTensor;
    }

    nextLayers[flat] = nextLayer;

    errorInputs[flat] = nextLayer->connectToPreviousLayer(this,
                                                          featureOutputs[flat],
                                                          computeStream(decoded.applicationIndex),
                                                          shouldConnectToBackPropErrorIn() && !isBackPropStub(),
                                                          loaderConnectionType);
    errorInputsConnectedForPorts[flat] = errorInputs[flat];

    ensureNoDeviceCrossing(placement);
}

void CustomLayer::pruneUpstreamErrorOutputsForApplication(uint32_t applicationIndex) {
    for (uint32_t inputPort = 0; inputPort < inputNames.size(); ++inputPort) {
        const uint32_t inputFlat = inputFlatIndex(applicationIndex, inputPort);
        if (inputFlat >= errorOutputs.size() || !errorOutputs[inputFlat].has_value()) {
            continue;
        }

        if (previousLayers[inputFlat].has_value()) {
            previousLayers[inputFlat].value()->replaceErrorInput(errorOutputs[inputFlat], std::nullopt);
        }

        errorOutputs[inputFlat].reset();
        errorOutputsConnectedForPorts[inputFlat].reset();
        identityGradientOutputFlatByInputFlat.erase(inputFlat);
    }
}

void CustomLayer::replaceErrorInput(std::optional<Tensor> oldErrorInput, std::optional<Tensor> newErrorInput) {
    THOR_THROW_IF_FALSE(oldErrorInput.has_value());

    bool replacementHappened = false;
    std::set<uint32_t> affectedApplications;
    for (uint32_t flat = 0; flat < errorInputs.size(); ++flat) {
        if (!errorInputs[flat].has_value() || errorInputs[flat].value() != oldErrorInput.value()) {
            continue;
        }
        errorInputs[flat] = newErrorInput;
        errorInputsConnectedForPorts[flat] = newErrorInput;
        affectedApplications.insert(flat / outputNames.size());
        replacementHappened = true;
    }
    THOR_THROW_IF_FALSE(replacementHappened);

    // An input that shares this error input as its error output (an identity gradient) follows it: the upstream layer
    // reads the new tensor. With no new tensor the input gets one of its own again.
    std::vector<uint32_t> sharingInputs;
    for (const auto& [inputFlat, outputFlat] : identityGradientOutputFlatByInputFlat) {
        if (inputFlat < errorOutputs.size() && errorOutputs[inputFlat].has_value() &&
            errorOutputs[inputFlat].value() == oldErrorInput.value()) {
            sharingInputs.push_back(inputFlat);
        }
    }
    for (uint32_t inputFlat : sharingInputs) {
        if (!newErrorInput.has_value()) {
            stopSharingIdentityGradientOfInput(inputFlat);
            continue;
        }
        if (previousLayers[inputFlat].has_value()) {
            previousLayers[inputFlat].value()->replaceErrorInput(errorOutputs[inputFlat], newErrorInput);
        }
        errorOutputs[inputFlat] = newErrorInput;
        errorOutputsConnectedForPorts[inputFlat] = newErrorInput;
    }

    if (isCompiled()) {
        // The compiled backward was built for the old error inputs: the gradients it waits for, the error tensors its
        // plans read, what it sends upstream and how many applications have a backward. An error input replaced or
        // pruned after compile (a loss that is inactive for training prunes its path when the batch is submitted)
        // needs that rebuilt, whether or not the layer has parameters: left as it was, an application that lost one
        // of several gradients waits for it forever and never runs its backward.
        recompileBeforeNextForward = true;
    }

    for (uint32_t applicationIndex : affectedApplications) {
        if (applicationHasAnyDownstreamBackprop(applicationIndex)) {
            continue;
        }
        for (uint32_t inputPort = 0; inputPort < inputNames.size(); ++inputPort) {
            const uint32_t inputFlat = inputFlatIndex(applicationIndex, inputPort);
            if (inputFlat >= errorOutputs.size() || !errorOutputs[inputFlat].has_value()) {
                continue;
            }
            if (previousLayers[inputFlat].has_value()) {
                previousLayers[inputFlat].value()->replaceErrorInput(errorOutputs[inputFlat], std::nullopt);
            }
            errorOutputs[inputFlat].reset();
            errorOutputsConnectedForPorts[inputFlat].reset();
            identityGradientOutputFlatByInputFlat.erase(inputFlat);
        }
        clearBackwardArrivalBookkeeping(applicationIndex);
    }
}


bool CustomLayer::passesErrorTensorThrough(const Tensor& errorTensor) const {
    for (const auto& [inputFlat, outputFlat] : identityGradientOutputFlatByInputFlat) {
        if (inputFlat < errorOutputs.size() && outputFlat < errorInputs.size() && errorOutputs[inputFlat].has_value() &&
            errorInputs[outputFlat].has_value() && errorOutputs[inputFlat].value() == errorTensor &&
            errorInputs[outputFlat].value() == errorTensor) {
            return true;
        }
    }
    return false;
}

void CustomLayer::errorInputIsReadByOtherLayers(const Tensor& errorInput) {
    for (uint32_t flat = 0; flat < errorInputs.size(); ++flat) {
        if (errorInputs[flat].has_value() && errorInputs[flat].value() == errorInput) {
            errorInputFlatsReadByOtherLayers.insert(flat);
        }
    }
}

void CustomLayer::stopSharingIdentityGradientOfInput(uint32_t inputFlat) {
    if (identityGradientOutputFlatByInputFlat.erase(inputFlat) == 0 || inputFlat >= errorOutputs.size() ||
        !errorOutputs[inputFlat].has_value()) {
        return;
    }
    const Tensor shared = errorOutputs[inputFlat].value();
    const Tensor own(shared.getPlacement(), shared.getDescriptor());
    if (previousLayers[inputFlat].has_value()) {
        previousLayers[inputFlat].value()->replaceErrorInput(shared, own);
    }
    errorOutputs[inputFlat] = own;
    errorOutputsConnectedForPorts[inputFlat] = own;
    if (isCompiled()) {
        recompileBeforeNextForward = true;
    }
}

CustomLayer::Fp8BlockCopyState& CustomLayer::fp8BlockCopyState() {
    if (fp8BlockCopies != nullptr) {
        return *fp8BlockCopies;
    }
    fp8BlockCopies = std::make_shared<Fp8BlockCopyState>();
    std::shared_ptr<const Fp8BlockCopyState> state = fp8BlockCopies;
    layerDefinitionExpression = layerDefinitionExpression.withBuildTransform([state](DynamicExpressionBuild& build) {
        if (state->stored.empty() && state->read.empty() && state->unwritten.empty()) {
            return;
        }
        const auto rewrite = [&](std::shared_ptr<FusedEquation>& equation) {
            PhysicalOutputs outputs = equation->physicalOutputs();
            for (const auto& [name, edge] : state->stored) {
                outputs = withFp8BlockCopyOutputs(outputs, name, edge.copies);
            }
            for (const auto& [name, edge] : state->read) {
                outputs = withStoredFp8BlockInputs(outputs, name, edge.copies, edge.tensor.getDimensions());
            }
            outputs.forward_unwritten_outputs.insert(state->unwritten.begin(), state->unwritten.end());
            equation = std::make_shared<FusedEquation>(equation->compiledLike(outputs));
        };
        rewrite(build.equation);
        for (auto& [variantId, variant] : build.execution_variants) {
            (void)variantId;
            rewrite(variant.equation);
        }
        // The copies are the edge tensor's own, each carrying its scales; the expression binds the two by name.
        const auto bind = [](const std::string& name, const Fp8BlockCopyState::Edge& edge, std::unordered_map<std::string, Tensor>& tensors) {
            for (const Fp8BlockCopyKey& key : edge.copies) {
                const std::optional<Tensor> copy = edge.tensor.getFp8BlockCopy(key);
                if (!copy.has_value()) {
                    throw runtime_error("CustomLayer: the tensor of '" + name + "' lost an FP8 block copy it was stamped with.");
                }
                tensors[fp8BlockCopyName(name, key)] = copy.value();
                tensors[fp8BlockCopyScalesName(name, key)] = copy->getFp8BlockScales();
            }
        };
        for (const auto& [name, edge] : state->stored) {
            bind(name, edge, build.preallocated_outputs);
        }
        for (const std::string& name : state->unwritten) {
            build.preallocated_outputs.erase(name);
            build.requested_output_shapes.erase(name);
        }
        for (const auto& [name, edge] : state->read) {
            bind(name, edge, build.stamp_inputs);
        }
    });
    return *fp8BlockCopies;
}

std::vector<std::string> CustomLayer::forwardPlanOutputNames() const {
    std::vector<std::string> names = outputNames;
    if (fp8BlockCopies != nullptr) {
        std::erase_if(names, [&](const std::string& name) { return fp8BlockCopies->unwritten.contains(name); });
        for (const auto& [name, edge] : fp8BlockCopies->stored) {
            for (const Fp8BlockCopyKey& key : edge.copies) {
                names.push_back(fp8BlockCopyName(name, key));
                names.push_back(fp8BlockCopyScalesName(name, key));
            }
        }
    }
    return names;
}

std::map<uint32_t, std::set<Fp8BlockCopyKey>> CustomLayer::fp8BlockCopyRequestsBeforeCompile(std::string& refusal) {
    constexpr uint32_t applicationIndex = 0;
    std::map<uint32_t, std::set<Fp8BlockCopyKey>> requests;
    if (isCompiled()) {
        refusal = "the layer is compiled";
        return requests;
    }
    if (applications.size() != 1) {
        refusal = std::to_string(applications.size()) + " applications";
        return requests;
    }
    if (!applicationHasAllInputPortsConnected(applicationIndex)) {
        refusal = "an input is not connected";
        return requests;
    }
    if (preparedBeforeCompile == nullptr) {
        preparedBeforeCompileInputs = buildForwardInputs(applicationIndex);
        preparedBeforeCompileOutputs = buildForwardOutputs(applicationIndex);
        preparedBeforeCompile = std::make_shared<PreparedDynamicExpression>(layerDefinitionExpression.prepare(
            preparedBeforeCompileInputs, preparedBeforeCompileOutputs, computeStream(applicationIndex)));
    }
    const PreparedDynamicExpression& prepared = *preparedBeforeCompile;
    for (DynamicExpressionVariantId variantId : prepared.executionVariantIds()) {
        if (prepared.equationForVariant(variantId).physicalOutputs().isConditional()) {
            refusal = "a conditional expression";
            return requests;
        }
    }
    for (uint32_t inputPort = 0; inputPort < inputNames.size(); ++inputPort) {
        const uint32_t inputFlat = inputFlatIndex(applicationIndex, inputPort);
        if (inputFlat >= featureInputs.size() || !featureInputs[inputFlat].has_value()) {
            continue;
        }
        const std::string& inputName = inputNames[inputPort];
        // The expression reads the connected tensor itself, of rank 2 or more: its matrix is quantized as it is, or
        // flattened to [rows, columns] (fp8BlockMatrixDimensions), as a FullyConnected flattens [batch, tokens, features].
        const auto stampInput = prepared.stampInputs().find(inputName);
        const Tensor& input = featureInputs[inputFlat].value();
        if (stampInput == prepared.stampInputs().end() || stampInput->second.getDescriptor() != input.getDescriptor() ||
            input.getDimensions().size() < 2) {
            continue;
        }
        std::set<Fp8BlockCopyKey> copies;
        for (DynamicExpressionVariantId variantId : prepared.executionVariantIds()) {
            const std::set<Fp8BlockCopyKey> read = fp8BlockCopiesReadOfInput(
                prepared.equationForVariant(variantId).physicalOutputs(), inputName, !isInferenceOnly(), input.getDimensions());
            copies.insert(read.begin(), read.end());
        }
        // A tensor stored as FP16 is what a tensor-scaled FP16 GEMM reads: it has no FP16 copy.
        if (input.getDataType() == DataType::FP16) {
            std::erase_if(copies, isFp16TensorCopy);
        }
        if (!copies.empty()) {
            requests[inputPort] = std::move(copies);
        }
    }
    return requests;
}

std::string CustomLayer::grantFp8BlockCopiesBeforeCompile(uint32_t outputPort, const std::set<Fp8BlockCopyKey>& copies) {
    constexpr uint32_t applicationIndex = 0;
    if (isCompiled()) {
        return "it is compiled";
    }
    if (applications.size() != 1) {
        return "it has " + std::to_string(applications.size()) + " applications";
    }
    if (!declaredOutputDescriptors.empty() && outputPort < declaredOutputDescriptors.size() &&
        declaredOutputDescriptors[outputPort].packedRaggedByPartition.has_value()) {
        return "its output is packed ragged";
    }
    const uint32_t outputFlat = outputFlatIndex(applicationIndex, outputPort);
    Tensor output = featureOutputs.at(outputFlat).value();
    const DataType dtype = output.getDataType();
    if (output.getDimensions().size() < 2 || !output.isDenseContiguous() ||
        (dtype != DataType::FP32 && dtype != DataType::BF16 && dtype != DataType::FP16) ||
        output.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
        return "its output is not a dense FP32, BF16 or FP16 tensor of rank 2 or more on the GPU";
    }
    if (preparedBeforeCompile == nullptr && applicationHasAllInputPortsConnected(applicationIndex)) {
        preparedBeforeCompileInputs = buildForwardInputs(applicationIndex);
        preparedBeforeCompileOutputs = buildForwardOutputs(applicationIndex);
        preparedBeforeCompile = std::make_shared<PreparedDynamicExpression>(layerDefinitionExpression.prepare(
            preparedBeforeCompileInputs, preparedBeforeCompileOutputs, computeStream(applicationIndex)));
    }
    if (preparedBeforeCompile == nullptr) {
        return "an input is not connected";
    }
    for (DynamicExpressionVariantId variantId : preparedBeforeCompile->executionVariantIds()) {
        const PhysicalOutputs& outputs = preparedBeforeCompile->equationForVariant(variantId).physicalOutputs();
        bool hasOutput = false;
        for (const NamedOutput& named : outputs.outputs) {
            hasOutput = hasOutput || named.name == outputNames[outputPort];
        }
        if (outputs.isConditional() || !hasOutput) {
            return "its expression is conditional";
        }
    }

    // The copies go on the output's tensor, each with its scales: once, however many layers read them. They are of its
    // matrix: its leading dimensions together, by its last.
    const std::vector<uint64_t> matrix = fp8BlockMatrixDimensions(output.getDimensions());
    const uint64_t rows = matrix[0];
    const uint64_t columns = matrix[1];
    for (const Fp8BlockCopyKey& key : copies) {
        if (output.getFp8BlockCopy(key).has_value()) {
            continue;
        }
        ScopedGpuAllocationContext label("fp8_block_copies: " + getLayerType());
        output.setFp8BlockCopy(newFp8BlockCopyTensor(output.getPlacement(), key, rows, columns));
    }
    Fp8BlockCopyState::Edge& stored = fp8BlockCopyState().stored[outputNames[outputPort]];
    stored.tensor = output;
    stored.copies.insert(copies.begin(), copies.end());
    // The expression changed: compile prepares it again.
    preparedBeforeCompile.reset();
    preparedBeforeCompileInputs.clear();
    preparedBeforeCompileOutputs.clear();
    return "";
}

void CustomLayer::grantRequestedFp8BlockCopiesBeforeCompile(const Fp8BlockCopyNote& note) {
    if (outputNames.empty()) {
        return;
    }
    // Flat output connections: applicationIndex * outputNames.size() + outputPort.
    for (uint32_t outputFlat = 0; outputFlat < featureOutputs.size(); ++outputFlat) {
        if (!featureOutputs[outputFlat].has_value() || !featureOutputs[outputFlat]->isInitialized()) {
            continue;
        }
        const std::set<Fp8BlockCopyKey> requested = featureOutputs[outputFlat]->getFp8BlockCopyRequests();
        if (requested.empty()) {
            continue;
        }
        const uint32_t outputPort = outputFlat % static_cast<uint32_t>(outputNames.size());
        std::string refusal;
        try {
            refusal = applications.size() == 1 ? grantFp8BlockCopiesBeforeCompile(outputPort, requested)
                                               : "it has " + std::to_string(applications.size()) + " applications";
        } catch (const std::exception& e) {
            preparedBeforeCompile.reset();
            refusal = std::string("its expression did not prepare (") + e.what() + ")";
        }
        note(this, outputNames[outputPort] + (refusal.empty() ? ": stores " + fp8BlockCopiesText(requested) + " on its tensor"
                                                               : ": stores no FP8 copies: " + refusal));
    }
}

void CustomLayer::readFp8BlockCopiesBeforeCompile(uint32_t inputPort, const std::set<Fp8BlockCopyKey>& copies) {
    Fp8BlockCopyState::Edge& read = fp8BlockCopyState().read[inputNames.at(inputPort)];
    read.tensor = featureInputs.at(inputFlatIndex(0, inputPort)).value();
    read.copies.insert(copies.begin(), copies.end());
    preparedBeforeCompile.reset();
    preparedBeforeCompileInputs.clear();
    preparedBeforeCompileOutputs.clear();
}

PreparedDynamicExpression::TensorMap CustomLayer::writtenForwardOutputs(const PreparedDynamicExpression::TensorMap& outputs) const {
    if (fp8BlockCopies == nullptr || fp8BlockCopies->unwritten.empty()) {
        return outputs;
    }
    PreparedDynamicExpression::TensorMap written = outputs;
    for (const std::string& name : fp8BlockCopies->unwritten) {
        written.erase(name);
    }
    return written;
}

bool CustomLayer::readsFp8BlockInputOnlyThroughCopiesBeforeCompile(uint32_t inputPort) {
    constexpr uint32_t applicationIndex = 0;
    if (fp8BlockCopies == nullptr || isCompiled() || applications.size() != 1) {
        return false;
    }
    const std::string& inputName = inputNames.at(inputPort);
    const auto read = fp8BlockCopies->read.find(inputName);
    if (read == fp8BlockCopies->read.end()) {
        return false;
    }
    if (preparedBeforeCompile == nullptr) {
        preparedBeforeCompileInputs = buildForwardInputs(applicationIndex);
        preparedBeforeCompileOutputs = buildForwardOutputs(applicationIndex);
        preparedBeforeCompile = std::make_shared<PreparedDynamicExpression>(layerDefinitionExpression.prepare(
            preparedBeforeCompileInputs, preparedBeforeCompileOutputs, computeStream(applicationIndex)));
    }
    for (DynamicExpressionVariantId variantId : preparedBeforeCompile->executionVariantIds()) {
        if (!fp8BlockInputReadOnlyThroughCopies(preparedBeforeCompile->equationForVariant(variantId).physicalOutputs(),
                                                inputName,
                                                read->second.copies,
                                                !isInferenceOnly(),
                                                read->second.tensor.getDimensions())) {
            return false;
        }
    }
    return true;
}

bool CustomLayer::readsTensorOnlyThroughFp8BlockCopiesBeforeCompile(const Tensor& tensor) {
    if (fp8BlockCopies == nullptr || isCompiled() || applications.size() != 1) {
        return false;
    }
    bool reads = false;
    for (uint32_t inputPort = 0; inputPort < inputNames.size(); ++inputPort) {
        const uint32_t inputFlat = inputFlatIndex(0, inputPort);
        if (inputFlat >= featureInputs.size() || !featureInputs[inputFlat].has_value() || !featureInputs[inputFlat]->isInitialized() ||
            featureInputs[inputFlat].value() != tensor) {
            continue;
        }
        if (!readsFp8BlockInputOnlyThroughCopiesBeforeCompile(inputPort)) {
            return false;
        }
        reads = true;
    }
    return reads;
}

namespace {

// The layers a tensor reaches from `next`, the layer after the one computing it: `next` itself, or the layers a fanout
// passes the tensor on to.
void collectLayersReadingTensor(Layer* next, std::vector<Layer*>& readers) {
    if (auto* fanout = dynamic_cast<TensorFanout*>(next)) {
        for (const std::optional<Layer*>& after : fanout->getNextLayers()) {
            if (after.has_value() && after.value() != nullptr) {
                collectLayersReadingTensor(after.value(), readers);
            }
        }
        return;
    }
    // A layer that only hands the tensor on (a folded batch normalization) reads nothing: the layers after it do.
    if (next->handsFeatureInputOn()) {
        if (auto* multi = dynamic_cast<MultiConnectionLayer*>(next)) {
            for (const std::optional<Layer*>& after : multi->getNextLayers()) {
                if (after.has_value() && after.value() != nullptr) {
                    collectLayersReadingTensor(after.value(), readers);
                }
            }
        } else if (const std::optional<Layer*> after = next->getNextLayer(); after.has_value() && after.value() != nullptr) {
            collectLayersReadingTensor(after.value(), readers);
        }
        return;
    }
    readers.push_back(next);
}

}  // namespace

std::vector<Layer*> CustomLayer::layersReadingFeature(Layer* next) {
    std::vector<Layer*> readers;
    collectLayersReadingTensor(next, readers);
    return readers;
}

std::shared_ptr<StampedExecutionPlan> CustomLayer::planIn(Pass pass) const {
    if (applications.size() != 1) {
        return nullptr;
    }
    const ApplicationState& app = applications.front();
    const DynamicExpressionVariantId wanted =
        pass == Pass::Evaluation ? app.evaluationVariantId.value_or(activeTrainingVariantId) : activeTrainingVariantId;
    const auto found = app.stampedVariants.find(wanted);
    if (found == app.stampedVariants.end()) {
        return nullptr;
    }
    const StampedExecutionVariant& variant = found->second;
    if (pass != Pass::Backward) {
        return variant.forward;
    }
    // What backward() runs for the one application.
    if (!variant.supportsBackward || !variant.embeddingTableTrainings.empty()) {
        return nullptr;
    }
    if (executesNativeSharedBackwardPlan()) {
        return variant.nativeSharedBackward;
    }
    return variant.genericSharedBackwardClear != nullptr ? variant.genericSharedBackwardClear : variant.backwardError;
}

std::vector<Layer*> CustomLayer::layersReadingGradient(Layer* previous, const Tensor& gradient) {
    if (auto* const fanout = dynamic_cast<TensorFanout*>(previous); fanout != nullptr) {
        const std::vector<std::optional<Tensor>> handedOn = fanout->getErrorOutputs();
        const std::optional<Layer*> before = fanout->getPreviousLayers().at(0);
        if (handedOn.at(0).has_value() && handedOn.at(0).value() == gradient && before.has_value() && before.value() != nullptr) {
            return layersReadingGradient(before.value(), gradient);
        }
    }
    std::vector<Layer*> readers = {previous};
    const auto* const custom = dynamic_cast<const CustomLayer*>(previous);
    if (custom != nullptr && custom->passesErrorTensorThrough(gradient)) {
        const std::vector<Layer*> further = custom->layersReadingErrorOutput(gradient);
        readers.insert(readers.end(), further.begin(), further.end());
    }
    return readers;
}

std::vector<Layer*> CustomLayer::layersReadingErrorOutput(const Tensor& tensor) const {
    std::vector<Layer*> readers;
    for (uint32_t flat = 0; flat < errorOutputs.size() && flat < previousLayers.size(); ++flat) {
        if (errorOutputs[flat].has_value() && errorOutputs[flat]->isInitialized() && errorOutputs[flat]->getMemPtr<void>() == tensor.getMemPtr<void>() &&
            previousLayers[flat].has_value() && previousLayers[flat].value() != nullptr) {
            const std::vector<Layer*> some = layersReadingGradient(previousLayers[flat].value(), errorOutputs[flat].value());
            readers.insert(readers.end(), some.begin(), some.end());
        }
    }
    return readers;
}

bool CustomLayer::poisonsErrorInputs() { return backwardPoolPoisonEnabled(); }

std::vector<std::shared_ptr<const PhysicalExpression>> CustomLayer::forwardExpressionsBeforeCompile() {
    constexpr uint32_t applicationIndex = 0;
    std::vector<std::shared_ptr<const PhysicalExpression>> expressions;
    if (isCompiled() || applications.size() != 1 || !applicationHasAllInputPortsConnected(applicationIndex)) {
        return expressions;
    }
    try {
        if (preparedBeforeCompile == nullptr) {
            preparedBeforeCompileInputs = buildForwardInputs(applicationIndex);
            preparedBeforeCompileOutputs = buildForwardOutputs(applicationIndex);
            preparedBeforeCompile = std::make_shared<PreparedDynamicExpression>(layerDefinitionExpression.prepare(
                preparedBeforeCompileInputs, preparedBeforeCompileOutputs, computeStream(applicationIndex)));
        }
        for (DynamicExpressionVariantId variantId : preparedBeforeCompile->executionVariantIds()) {
            const PhysicalOutputs& outputs = preparedBeforeCompile->equationForVariant(variantId).physicalOutputs();
            if (outputs.isConditional() || outputs.expr == nullptr) {
                return {};
            }
            expressions.push_back(outputs.expr);
        }
    } catch (const std::exception&) {
        preparedBeforeCompile.reset();  // compile prepares it again, and reports what is wrong
        return {};
    }
    return expressions;
}

bool CustomLayer::hasForwardNodeBeforeCompile(const std::function<bool(const ExprNode&)>& test) {
    const std::vector<std::shared_ptr<const PhysicalExpression>> expressions = forwardExpressionsBeforeCompile();
    return std::any_of(expressions.begin(), expressions.end(),
                       [&](const auto& expression) { return std::any_of(expression->nodes.begin(), expression->nodes.end(), test); });
}

bool CustomLayer::isDirectConvolutionBeforeCompile() {
    return hasForwardNodeBeforeCompile([](const ExprNode& node) { return isDirectConvNdForwardOp(node.op); });
}

bool CustomLayer::isResamplingBeforeCompile() {
    return hasForwardNodeBeforeCompile([](const ExprNode& node) { return isUpsampleOp(node.op) || isPoolOp(node.op); });
}

bool CustomLayer::makesGradientsInLibraryKernelsBeforeCompile() {
    return hasForwardNodeBeforeCompile([](const ExprNode& node) { return isMatmulOp(node.op) || isEinsumOp(node.op) || isConvolutionForwardOp(node.op) || isAttentionForwardOp(node.op); });
}

bool CustomLayer::isPointwiseBeforeCompile() {
    const std::vector<std::shared_ptr<const PhysicalExpression>> expressions = forwardExpressionsBeforeCompile();
    return !expressions.empty() && std::all_of(expressions.begin(), expressions.end(), [](const auto& expression) {
        return std::all_of(expression->nodes.begin(), expression->nodes.end(), [](const auto& node) { return isPointwiseOp(node.op); });
    });
}

std::vector<Layer*> CustomLayer::layersReadingFeatureOutput(const Tensor& tensor) const {
    std::vector<Layer*> readers;
    for (uint32_t flat = 0; flat < featureOutputs.size() && flat < nextLayers.size(); ++flat) {
        if (featureOutputs[flat].has_value() && featureOutputs[flat]->isInitialized() && !featureOutputs[flat]->valuesReleased() &&
            featureOutputs[flat]->getMemPtr<void>() == tensor.getMemPtr<void>() && nextLayers[flat].has_value() && nextLayers[flat].value() != nullptr) {
            collectLayersReadingTensor(nextLayers[flat].value(), readers);
        }
    }
    return readers;
}

bool CustomLayer::backwardMayRead(const Tensor& tensor) const {
    for (const ApplicationState& app : applications) {
        for (const auto& [variantId, variant] : app.stampedVariants) {
            (void)variantId;
            // An embedding table's backward runs kernels of its own, beside the plans.
            if (!variant.embeddingTableTrainings.empty()) {
                return true;
            }
            for (const std::shared_ptr<StampedExecutionPlan>& backward :
                 {variant.backwardError, variant.nativeSharedBackward, variant.genericSharedBackwardClear, variant.genericSharedBackwardAccumulate}) {
                if (backward != nullptr && backward->mayRead(tensor)) {
                    return true;
                }
            }
        }
    }
    return false;
}

void CustomLayer::setFusion(Pass pass, const std::shared_ptr<StampedExecutionPlan>& plan, std::shared_ptr<const PlanFusion> fusion) {
    THOR_THROW_IF_FALSE(plan != nullptr && plan == planIn(pass));
    if (fusion == nullptr) {
        fusions.erase(pass);
    } else {
        fusions[pass] = Fusion{plan, std::move(fusion)};
    }
}

void CustomLayer::runInPass(Pass pass, const std::shared_ptr<StampedExecutionPlan>& plan, const std::unordered_map<std::string, float>& runtimeScalars) {
    const auto fused = fusions.find(pass);
    if (fused != fusions.end() && fused->second.plan == plan) {
        plan->runFused(*fused->second.fusion, runtimeScalars);
    } else {
        plan->run(runtimeScalars);
    }
}

void CustomLayer::leaveOutputsOnlyReadAsFp8CopiesUnwrittenBeforeCompile(const Fp8BlockCopyNote& note) {
    if (fp8BlockCopies == nullptr || isCompiled() || applications.size() != 1) {
        return;
    }
    std::set<std::string> unwritten;
    for (const auto& [outputName, edge] : fp8BlockCopies->stored) {
        const uint32_t outputFlat = outputFlatIndex(0, outputNameToPort.at(outputName));
        std::vector<Layer*> readers;
        if (outputFlat < nextLayers.size() && nextLayers[outputFlat].has_value() && nextLayers[outputFlat].value() != nullptr) {
            collectLayersReadingTensor(nextLayers[outputFlat].value(), readers);
        }
        // Every layer the tensor reaches reads its values, but an expression layer that reads it only through its copies.
        size_t valueReaders = 0;
        for (Layer* reader : readers) {
            bool onlyCopies = false;
            if (auto* custom = dynamic_cast<CustomLayer*>(reader)) {
                try {
                    onlyCopies = custom->readsTensorOnlyThroughFp8BlockCopiesBeforeCompile(edge.tensor);
                } catch (const std::exception&) {
                    custom->preparedBeforeCompile.reset();  // compile prepares it again, and reports what is wrong
                }
            }
            valueReaders += onlyCopies ? 0 : 1;
        }
        if (readers.empty() || valueReaders != 0) {
            note(this, outputName + ": written (" + std::to_string(valueReaders) + " of the " + std::to_string(readers.size()) +
                           " layers reading it read its values)");
            continue;
        }
        unwritten.insert(outputName);
        note(this, outputName + ": not written (the " + std::to_string(readers.size()) + " layers reading it read only its FP8 copies)");
    }
    if (!unwritten.empty()) {
        fp8BlockCopyState().unwritten.insert(unwritten.begin(), unwritten.end());
        preparedBeforeCompile.reset();
        preparedBeforeCompileInputs.clear();
        preparedBeforeCompileOutputs.clear();
    }
}

uint32_t CustomLayer::shareFp8BlockCopiesBeforeCompile(const std::vector<CustomLayer*>& layers) {
    const bool report = detail::planAuditEnabled();
    const Fp8BlockCopyNote note = [&](CustomLayer* layer, const std::string& what) {
        if (report) {
            detail::emitPlanAuditNote("fp8-block-copies", layer->diagnosticLabel() + " " + what);
        }
    };

    // 1. Each reader asks, on its input's tensor.
    struct Asked {
        CustomLayer* layer;
        uint32_t inputPort;
        std::set<Fp8BlockCopyKey> copies;
    };
    std::vector<Asked> asked;
    for (CustomLayer* reader : layers) {
        if (reader == nullptr) {
            continue;
        }
        std::map<uint32_t, std::set<Fp8BlockCopyKey>> requests;
        std::string refusal;
        try {
            requests = reader->fp8BlockCopyRequestsBeforeCompile(refusal);
        } catch (const std::exception& e) {
            // Compile prepares it again, and reports what is wrong.
            reader->preparedBeforeCompile.reset();
            note(reader, std::string("asks for no copies: its expression did not prepare (") + e.what() + ")");
            continue;
        }
        for (const auto& [inputPort, copies] : requests) {
            reader->featureInputs[reader->inputFlatIndex(0, inputPort)]->requestFp8BlockCopies(copies);
            asked.push_back(Asked{reader, inputPort, copies});
        }
    }
    if (asked.empty()) {
        return 0;
    }

    // 2. Each layer stores what was asked of its outputs, on their tensors.
    for (CustomLayer* producer : layers) {
        if (producer != nullptr) {
            producer->grantRequestedFp8BlockCopiesBeforeCompile(note);
        }
    }

    // 3. Each reader reads what it asked for and its input's tensor now has.
    uint32_t reading = 0;
    for (const Asked& request : asked) {
        const Tensor& input = request.layer->featureInputs[request.layer->inputFlatIndex(0, request.inputPort)].value();
        std::set<Fp8BlockCopyKey> stored;
        for (const Fp8BlockCopyKey& key : request.copies) {
            if (input.getFp8BlockCopy(key).has_value()) {
                stored.insert(key);
            }
        }
        const std::string& inputName = request.layer->inputNames[request.inputPort];
        if (stored.empty()) {
            note(request.layer, inputName + ": quantizes it itself (the layer computing it stores no copies)");
            continue;
        }
        request.layer->readFp8BlockCopiesBeforeCompile(request.inputPort, stored);
        note(request.layer, inputName + ": reads " + fp8BlockCopiesText(stored) + " off its tensor");
        ++reading;
    }

    // 4. A tensor whose values no layer reads is not written.
    for (CustomLayer* producer : layers) {
        if (producer != nullptr) {
            producer->leaveOutputsOnlyReadAsFp8CopiesUnwrittenBeforeCompile(note);
        }
    }
    return reading;
}

namespace {

// A gradient's tensor its copies can be stored beside: dense FP32, BF16 or FP16 of rank 2 or more on the GPU.
bool takesFp8BlockCopies(const Tensor& tensor) {
    const DataType dtype = tensor.getDataType();
    return tensor.isInitialized() && tensor.getDimensions().size() >= 2 && tensor.isDenseContiguous() &&
           (dtype == DataType::FP32 || dtype == DataType::BF16 || dtype == DataType::FP16) &&
           tensor.getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU;
}

}  // namespace

std::string CustomLayer::whyNoFp8BlockGradientCopiesBeforeCompile() {
    constexpr uint32_t applicationIndex = 0;
    if (isCompiled()) {
        return "it is compiled";
    }
    if (isInferenceOnly()) {
        return "it does not train";
    }
    if (applications.size() != 1) {
        return std::to_string(applications.size()) + " applications";
    }
    if (!applicationHasAllInputPortsConnected(applicationIndex)) {
        return "an input is not connected";
    }
    if (wantsNativeSharedBackwardPlan()) {
        return "its backward is a plan of its own";
    }
    if (!embeddingTableParameterNames.empty()) {
        return "it trains an embedding table";
    }
    if (!fusedCustomLossGradientByOutputFlatIndex.empty()) {
        return "a loss's gradient is fused into its backward";
    }
    if (preparedBeforeCompile == nullptr) {
        preparedBeforeCompileInputs = buildForwardInputs(applicationIndex);
        preparedBeforeCompileOutputs = buildForwardOutputs(applicationIndex);
        preparedBeforeCompile = std::make_shared<PreparedDynamicExpression>(layerDefinitionExpression.prepare(
            preparedBeforeCompileInputs, preparedBeforeCompileOutputs, computeStream(applicationIndex)));
    }
    for (DynamicExpressionVariantId variantId : preparedBeforeCompile->executionVariantIds()) {
        if (preparedBeforeCompile->equationForVariant(variantId).physicalOutputs().isConditional()) {
            return "a conditional expression";
        }
    }
    return "";
}

std::vector<PhysicalOutputs> CustomLayer::backwardsBeforeCompile() {
    constexpr uint32_t applicationIndex = 0;
    if (backwardsBeforeCompileKept.has_value()) {
        return backwardsBeforeCompileKept.value();
    }
    std::vector<PhysicalOutputs> backwards;
    if (preparedBeforeCompile == nullptr) {
        return backwards;
    }
    const PreparedDynamicExpression& prepared = *preparedBeforeCompile;
    // What compile differentiates for: the inputs that pass a gradient upstream and the parameters that train, from the
    // outputs whose gradients arrive (compileImpl's targets, buildBackwardOutputsForApplicationImpl's seeds).
    std::vector<std::string> wrt;
    for (uint32_t inputPort = 0; inputPort < inputNames.size(); ++inputPort) {
        const uint32_t flat = inputFlatIndex(applicationIndex, inputPort);
        if (flat < errorOutputs.size() && errorOutputs[flat].has_value()) {
            wrt.push_back(inputNames[inputPort]);
        }
    }
    for (const auto& parameter : parameters) {
        if (parameter->isTrainingEnabled()) {
            wrt.push_back(parameter->getName());
        }
    }
    std::unordered_map<std::string, std::string> upstream;
    std::unordered_map<std::string, DataType> upstreamDTypes;
    for (uint32_t outputPort = 0; outputPort < outputNames.size(); ++outputPort) {
        const uint32_t flat = outputFlatIndex(applicationIndex, outputPort);
        if (flat < errorInputs.size() && errorInputs[flat].has_value()) {
            upstream.emplace(outputNames[outputPort], errorInputNameForOutput(outputPort));
            upstreamDTypes.emplace(outputNames[outputPort], errorInputs[flat]->getDataType());
        }
    }
    if (!wrt.empty() && !upstream.empty()) {
        PreparedDynamicExpression::ShapeMap forwardInputDims;
        for (const auto& [name, tensor] : prepared.stampInputs()) {
            forwardInputDims[name] = tensor.getDimensions();
        }
        for (DynamicExpressionVariantId variantId : prepared.executionVariantIds()) {
            PhysicalOutputs forward = prepared.equationForVariant(variantId).physicalOutputsForTrainingBackward(
                prepared.stampInputs(), prepared.tensorScalarInputsForVariant(variantId));
            applyCustomLayerInputGradientStorageContractInPlace(
                forward, parameterGradientDataTypesOf(prepared.equationForVariant(kPrimaryDynamicExpressionVariant).physicalOutputs(), parameters));
            backwards.push_back(buildBackwardOutputsWithForwardValueRequirements(forward,
                                                                                 wrt,
                                                                                 upstream,
                                                                                 upstreamDTypes,
                                                                                 forwardInputDims,
                                                                                 GradientAccumulationTargets{},
                                                                                 gradientAtResultInputNames(forward))
                                    .outputs);
        }
    }
    backwardsBeforeCompileKept = backwards;
    return backwards;
}

std::map<uint32_t, std::set<Fp8BlockCopyKey>> CustomLayer::fp8BlockGradientCopyRequestsBeforeCompile(std::string& refusal) {
    constexpr uint32_t applicationIndex = 0;
    std::map<uint32_t, std::set<Fp8BlockCopyKey>> requests;
    refusal = whyNoFp8BlockGradientCopiesBeforeCompile();
    if (!refusal.empty()) {
        return requests;
    }
    const std::vector<PhysicalOutputs> backwards = backwardsBeforeCompile();
    for (uint32_t outputPort = 0; outputPort < outputNames.size(); ++outputPort) {
        const uint32_t flat = outputFlatIndex(applicationIndex, outputPort);
        if (flat >= errorInputs.size() || !errorInputs[flat].has_value() || !takesFp8BlockCopies(errorInputs[flat].value())) {
            continue;
        }
        std::set<Fp8BlockCopyKey> copies;
        for (const PhysicalOutputs& backward : backwards) {
            const std::set<Fp8BlockCopyKey> read =
                fp8BlockCopiesReadOfInput(backward, errorInputNameForOutput(outputPort), /*training=*/false, errorInputs[flat]->getDimensions());
            copies.insert(read.begin(), read.end());
        }
        if (errorInputs[flat]->getDataType() == DataType::FP16) {
            std::erase_if(copies, isFp16TensorCopy);  // read as it is
        }
        if (!copies.empty()) {
            requests[outputPort] = std::move(copies);
        }
    }
    return requests;
}

void CustomLayer::grantRequestedFp8BlockGradientCopiesBeforeCompile(const Fp8BlockCopyNote& note) {
    constexpr uint32_t applicationIndex = 0;
    for (uint32_t inputPort = 0; inputPort < inputNames.size() && applications.size() == 1; ++inputPort) {
        const uint32_t flat = inputFlatIndex(applicationIndex, inputPort);
        if (flat >= errorOutputs.size() || !errorOutputs[flat].has_value() || !errorOutputs[flat]->isInitialized()) {
            continue;
        }
        Tensor gradient = errorOutputs[flat].value();
        const std::set<Fp8BlockCopyKey> requested = gradient.getFp8BlockCopyRequests();
        if (requested.empty()) {
            continue;
        }
        const std::string name = errorOutputNameForInput(inputPort);
        std::string refusal;
        try {
            refusal = whyNoFp8BlockGradientCopiesBeforeCompile();
            for (const std::optional<Tensor>& incoming : errorInputs) {
                if (refusal.empty() && incoming.has_value() && incoming.value() == gradient) {
                    refusal = "it hands the gradient upstream as it arrived";
                }
            }
            if (refusal.empty() && !takesFp8BlockCopies(gradient)) {
                refusal = "the gradient is not a dense FP32, BF16 or FP16 tensor of rank 2 or more on the GPU";
            }
            // The backward computes the gradient of the input as its expression reads it: of the tensor's dims, so
            // that its matrix is the copies'.
            if (refusal.empty()) {
                const auto logical = preparedBeforeCompile->stampInputs().find(inputNames[inputPort]);
                if (logical == preparedBeforeCompile->stampInputs().end() || logical->second.getDimensions() != gradient.getDimensions()) {
                    refusal = "its expression reads the input in other dims";
                }
            }
            if (refusal.empty()) {
                const std::vector<PhysicalOutputs> backwards = backwardsBeforeCompile();
                for (const PhysicalOutputs& backward : backwards) {
                    const bool computes = std::any_of(
                        backward.outputs.begin(), backward.outputs.end(), [&](const NamedOutput& output) { return output.name == name; });
                    if (!computes || backward.isConditional()) {
                        refusal = "its backward does not compute it";
                    }
                }
                if (backwards.empty()) {
                    refusal = "its backward does not compute it";
                }
            }
        } catch (const std::exception& e) {
            refusal = std::string("its backward did not build (") + e.what() + ")";
        }
        if (!refusal.empty()) {
            note(this, name + ": stores no FP8 copies: " + refusal);
            continue;
        }
        // On the gradient's tensor, each with its scales: of its matrix, as a forward's.
        const std::vector<uint64_t> matrix = fp8BlockMatrixDimensions(gradient.getDimensions());
        for (const Fp8BlockCopyKey& key : requested) {
            if (gradient.getFp8BlockCopy(key).has_value()) {
                continue;
            }
            ScopedGpuAllocationContext label("fp8_block_gradient_copies: " + getLayerType());
            gradient.setFp8BlockCopy(newFp8BlockCopyTensor(gradient.getPlacement(), key, matrix[0], matrix[1]));
        }
        Fp8BlockCopyState::Edge& stored = fp8BlockCopyState().gradient_stored[name];
        stored.tensor = gradient;
        stored.copies.insert(requested.begin(), requested.end());
        note(this, name + ": its backward stores " + fp8BlockCopiesText(requested) + " on its tensor");
    }
}

void CustomLayer::readFp8BlockGradientCopiesBeforeCompile(uint32_t outputPort, const std::set<Fp8BlockCopyKey>& copies) {
    Fp8BlockCopyState::Edge& read = fp8BlockCopyState().gradient_read[errorInputNameForOutput(outputPort)];
    read.tensor = errorInputs.at(outputFlatIndex(0, outputPort)).value();
    read.copies.insert(copies.begin(), copies.end());
}

bool CustomLayer::readsGradientOnlyThroughFp8BlockCopiesBeforeCompile(const Tensor& gradient) {
    if (fp8BlockCopies == nullptr || isCompiled() || applications.size() != 1) {
        return false;
    }
    bool reads = false;
    for (uint32_t outputPort = 0; outputPort < outputNames.size(); ++outputPort) {
        const uint32_t flat = outputFlatIndex(0, outputPort);
        if (flat >= errorInputs.size() || !errorInputs[flat].has_value() || errorInputs[flat].value() != gradient) {
            continue;
        }
        const std::string name = errorInputNameForOutput(outputPort);
        const auto read = fp8BlockCopies->gradient_read.find(name);
        if (read == fp8BlockCopies->gradient_read.end()) {
            return false;
        }
        const std::vector<PhysicalOutputs> backwards = backwardsBeforeCompile();
        if (backwards.empty()) {
            return false;
        }
        for (const PhysicalOutputs& backward : backwards) {
            if (!fp8BlockInputReadOnlyThroughCopies(backward, name, read->second.copies, /*training=*/false, gradient.getDimensions())) {
                return false;
            }
        }
        reads = true;
    }
    return reads;
}

void CustomLayer::leaveGradientsOnlyReadAsFp8CopiesUnwrittenBeforeCompile(const Fp8BlockCopyNote& note) {
    if (fp8BlockCopies == nullptr || isCompiled() || applications.size() != 1) {
        return;
    }
    for (const auto& [name, edge] : fp8BlockCopies->gradient_stored) {
        const std::vector<Layer*> readers = layersReadingErrorOutput(edge.tensor);
        // Every layer the gradient reaches reads its values, but an expression layer whose backward reads it only
        // through its copies.
        size_t valueReaders = 0;
        std::vector<CustomLayer*> copyReaders;
        for (Layer* reader : readers) {
            auto* const custom = dynamic_cast<CustomLayer*>(reader);
            bool onlyCopies = false;
            if (custom != nullptr) {
                try {
                    onlyCopies = custom->readsGradientOnlyThroughFp8BlockCopiesBeforeCompile(edge.tensor);
                } catch (const std::exception&) {
                    onlyCopies = false;
                }
            }
            valueReaders += onlyCopies ? 0 : 1;
            if (onlyCopies) {
                copyReaders.push_back(custom);
            }
        }
        if (readers.empty() || valueReaders != 0) {
            note(this, name + ": written (" + std::to_string(valueReaders) + " of the " + std::to_string(readers.size()) +
                           " layers reading it read its values)");
            continue;
        }
        fp8BlockCopies->gradient_unwritten.insert(name);
        // Each reader's backward must then read it only through the copies, as compile checks.
        for (CustomLayer* reader : copyReaders) {
            for (uint32_t outputPort = 0; outputPort < reader->outputNames.size(); ++outputPort) {
                const uint32_t flat = reader->outputFlatIndex(0, outputPort);
                if (flat < reader->errorInputs.size() && reader->errorInputs[flat].has_value() && reader->errorInputs[flat].value() == edge.tensor) {
                    reader->fp8BlockCopyState().gradient_read_only_through_copies.insert(reader->errorInputNameForOutput(outputPort));
                }
            }
        }
        note(this, name + ": not written (the " + std::to_string(readers.size()) + " layers reading it read only its FP8 copies)");
    }
}

uint32_t CustomLayer::shareFp8BlockGradientCopiesBeforeCompile(const std::vector<CustomLayer*>& layers) {
    const bool report = detail::planAuditEnabled();
    const Fp8BlockCopyNote note = [&](CustomLayer* layer, const std::string& what) {
        if (report) {
            detail::emitPlanAuditNote("fp8-block-gradient-copies", layer->diagnosticLabel() + " " + what);
        }
    };
    struct Asked {
        CustomLayer* layer;
        uint32_t outputPort;
        std::set<Fp8BlockCopyKey> copies;
    };
    std::vector<Asked> asked;
    // 1. Each reader asks, on its incoming gradient's tensor.
    for (CustomLayer* reader : layers) {
        if (reader == nullptr) {
            continue;
        }
        std::map<uint32_t, std::set<Fp8BlockCopyKey>> requests;
        std::string refusal;
        try {
            requests = reader->fp8BlockGradientCopyRequestsBeforeCompile(refusal);
        } catch (const std::exception& e) {
            note(reader, std::string("asks for no gradient copies: its backward did not build (") + e.what() + ")");
            continue;
        }
        for (const auto& [outputPort, copies] : requests) {
            reader->errorInputs[reader->outputFlatIndex(0, outputPort)]->requestFp8BlockCopies(copies);
            asked.push_back(Asked{reader, outputPort, copies});
        }
    }
    uint32_t reading = 0;
    if (!asked.empty()) {
        // 2. Each layer's backward stores what was asked of its input gradients, on their tensors.
        for (CustomLayer* producer : layers) {
            if (producer != nullptr) {
                producer->grantRequestedFp8BlockGradientCopiesBeforeCompile(note);
            }
        }
        // 3. Each reader reads what it asked for and its gradient's tensor now has.
        for (const Asked& request : asked) {
            const Tensor& gradient = request.layer->errorInputs[request.layer->outputFlatIndex(0, request.outputPort)].value();
            std::set<Fp8BlockCopyKey> stored;
            for (const Fp8BlockCopyKey& key : request.copies) {
                if (gradient.getFp8BlockCopy(key).has_value()) {
                    stored.insert(key);
                }
            }
            const std::string name = request.layer->errorInputNameForOutput(request.outputPort);
            if (stored.empty()) {
                note(request.layer, name + ": quantizes it itself (the layer computing it stores no copies)");
                continue;
            }
            request.layer->readFp8BlockGradientCopiesBeforeCompile(request.outputPort, stored);
            note(request.layer, name + ": reads " + fp8BlockCopiesText(stored) + " off its tensor");
            ++reading;
        }
        // 4. A gradient whose values no layer reads is not written.
        for (CustomLayer* producer : layers) {
            if (producer != nullptr) {
                producer->leaveGradientsOnlyReadAsFp8CopiesUnwrittenBeforeCompile(note);
            }
        }
    }
    for (CustomLayer* layer : layers) {
        if (layer != nullptr) {
            layer->backwardsBeforeCompileKept.reset();
        }
    }
    return reading;
}

void CustomLayer::applyFp8BlockGradientCopies(PhysicalOutputs& backward) const {
    if (fp8BlockCopies == nullptr || (fp8BlockCopies->gradient_read.empty() && fp8BlockCopies->gradient_stored.empty())) {
        return;
    }
    const Fp8BlockCopyState& state = *fp8BlockCopies;
    if (backward.isConditional()) {
        throw runtime_error("CustomLayer: a conditional backward takes no FP8 copies of gradients.");
    }
    for (const auto& [name, edge] : state.gradient_read) {
        // The layer computing this gradient does not write it where this backward reads it only through its copies.
        if (state.gradient_read_only_through_copies.contains(name) &&
            !fp8BlockInputReadOnlyThroughCopies(backward, name, edge.copies, /*training=*/false, edge.tensor.getDimensions())) {
            throw runtime_error("CustomLayer<" + customLayerName + ">: its backward reads the gradient '" + name +
                                "' other than through the FP8 copies it was given, and its layer does not write it.");
        }
        backward = withStoredFp8BlockInputs(backward, name, edge.copies, edge.tensor.getDimensions());
    }
    for (const auto& [name, edge] : state.gradient_stored) {
        const bool computes =
            std::any_of(backward.outputs.begin(), backward.outputs.end(), [&](const NamedOutput& output) { return output.name == name; });
        if (!computes) {
            continue;
        }
        backward = withFp8BlockCopyOutputs(backward, name, edge.copies);
        if (state.gradient_unwritten.contains(name)) {
            std::erase_if(backward.outputs, [&](const NamedOutput& output) { return output.name == name; });
        }
    }
}

uint32_t CustomLayer::quantizeFp8WeightsOnceBeforeCompile(const std::vector<CustomLayer*>& layers) {
    const bool report = detail::planAuditEnabled();
    const Fp8BlockCopyNote note = [&](CustomLayer* layer, const std::string& what) {
        if (report) {
            detail::emitPlanAuditNote("fp8-weight-copies", layer->diagnosticLabel() + " " + what);
        }
    };
    uint32_t quantized = 0;
    for (CustomLayer* layer : layers) {
        if (layer == nullptr) {
            continue;
        }
        try {
            quantized += layer->quantizeFp8WeightsOnceBeforeCompile(note);
        } catch (const std::exception& e) {
            // Compile prepares it again, and reports what is wrong.
            layer->preparedBeforeCompile.reset();
            note(layer, std::string("quantizes its weights every batch: its expression did not prepare (") + e.what() + ")");
        }
    }
    return quantized;
}

uint32_t CustomLayer::quantizeFp8WeightsOnceBeforeCompile(const Fp8BlockCopyNote& note) {
    constexpr uint32_t applicationIndex = 0;
    if (isCompiled() || parameters.empty() || applications.size() != 1 ||
        !applicationHasAllInputPortsConnected(applicationIndex)) {
        return 0;
    }
    if (preparedBeforeCompile == nullptr) {
        preparedBeforeCompileInputs = buildForwardInputs(applicationIndex);
        preparedBeforeCompileOutputs = buildForwardOutputs(applicationIndex);
        preparedBeforeCompile = std::make_shared<PreparedDynamicExpression>(layerDefinitionExpression.prepare(
            preparedBeforeCompileInputs, preparedBeforeCompileOutputs, computeStream(applicationIndex)));
    }
    const PreparedDynamicExpression& prepared = *preparedBeforeCompile;
    for (DynamicExpressionVariantId variantId : prepared.executionVariantIds()) {
        if (prepared.equationForVariant(variantId).physicalOutputs().isConditional()) {
            return 0;
        }
    }

    // A parameter read only as a quantized matmul operand: a dense FP32, BF16 or FP16 matrix on the GPU, bound as it is
    // (not one the forward reads through a derived input: the copies would be the parameter's, not what is read).
    // Training too (the owner, 27 Dec 2026): the copies are then the forward's and those the recipe's gradient GEMM reads
    // (dX = dY W^T reads W along its other axis), written by one store before the forward, and the backward quantizes W
    // no more: quantizeFp8BlocksLike reads the forward's stored copies. Training or not, W is quantized once a step at
    // most: again only after its values changed (quantizeFp8WeightsIfChanged).
    // The same for a parameter read only as a tensor-scaled FP16 matmul operand (Expression::fp16ScaledMatmul): its one
    // FP16 copy, which the forward and the gradient GEMM both read, is stored once a step with its scale.
    const bool training = !isInferenceOnly();
    const PreparedDynamicExpression::TensorMap derived =
        derivedInputs != nullptr ? derivedInputs->tensors() : PreparedDynamicExpression::TensorMap{};
    std::vector<std::pair<std::shared_ptr<PhysicalParameter>, std::set<Fp8BlockCopyKey>>> found;
    for (const std::shared_ptr<PhysicalParameter>& parameter : parameters) {
        const std::optional<Tensor> storage = parameter->getStorage();
        if (!storage.has_value() || derived.contains(parameter->getName())) {
            continue;
        }
        const Tensor& weights = storage.value();
        const DataType dtype = weights.getDataType();
        const auto bound = prepared.stampInputs().find(parameter->getName());
        if (bound == prepared.stampInputs().end() || bound->second.getDescriptor() != weights.getDescriptor() ||
            weights.getDimensions().size() != 2 || !weights.isDenseContiguous() ||
            weights.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU ||
            (dtype != DataType::FP32 && dtype != DataType::BF16 && dtype != DataType::FP16)) {
            continue;
        }
        std::set<Fp8BlockCopyKey> copies;
        for (DynamicExpressionVariantId variantId : prepared.executionVariantIds()) {
            const std::set<Fp8BlockCopyKey> read =
                fp8BlockCopiesReadOfInput(prepared.equationForVariant(variantId).physicalOutputs(), parameter->getName(), training);
            copies.insert(read.begin(), read.end());
        }
        if (dtype == DataType::FP16) {
            std::erase_if(copies, isFp16TensorCopy);  // FP16 weights are read as they are
        }
        if (!copies.empty()) {
            found.emplace_back(parameter, std::move(copies));
        }
    }
    if (found.empty()) {
        return 0;
    }

    for (auto& [parameter, copies] : found) {
        Tensor weights = parameter->getStorage().value();
        const uint64_t rows = weights.getDimensions()[0];
        const uint64_t columns = weights.getDimensions()[1];
        for (const Fp8BlockCopyKey& key : copies) {
            if (weights.getFp8BlockCopy(key).has_value()) {
                continue;
            }
            ScopedGpuAllocationContext label("fp8_weight_copies: " + getLayerType());
            weights.setFp8BlockCopy(newFp8BlockCopyTensor(weights.getPlacement(), key, rows, columns));
        }
        Fp8BlockCopyState::Edge& read = fp8BlockCopyState().read[parameter->getName()];
        read.tensor = weights;
        read.copies.insert(copies.begin(), copies.end());
        if (fp8WeightCopies == nullptr) {
            fp8WeightCopies = std::make_shared<Fp8WeightCopies>();
        }
        Fp8WeightCopies::Parameter& kept = fp8WeightCopies->parameters[parameter->getName()];
        kept.parameter = parameter;
        kept.copies.insert(copies.begin(), copies.end());
        note(this, parameter->getName() + ": quantized once (" + fp8BlockCopiesText(copies) + " on its tensor)");
    }
    // The expression changed: compile prepares it again.
    preparedBeforeCompile.reset();
    preparedBeforeCompileInputs.clear();
    preparedBeforeCompileOutputs.clear();
    return static_cast<uint32_t>(found.size());
}

void CustomLayer::stampFp8WeightQuantization() {
    if (fp8WeightCopies == nullptr || fp8WeightCopies->parameters.empty()) {
        return;
    }
    // weights -> their copies and scales, written into the copies the forward reads (one store kernel a parameter).
    std::vector<std::pair<std::string, Expression>> outputs;
    std::unordered_map<std::string, Tensor> inputs;
    std::unordered_map<std::string, Tensor> written;
    int gpuNum = 0;
    for (auto& [name, kept] : fp8WeightCopies->parameters) {
        const Tensor weights = kept.parameter->getStorage().value();
        gpuNum = weights.getPlacement().getDeviceNum();
        const Expression values = Expression::input(name, weights.getDataType(), weights.getDataType());
        inputs.emplace(name, weights);
        for (const Fp8BlockCopyKey& key : kept.copies) {
            const std::optional<Tensor> copy = weights.getFp8BlockCopy(key);
            if (!copy.has_value()) {
                throw runtime_error("CustomLayer: the parameter '" + name + "' lost an FP8 block copy it was compiled with.");
            }
            outputs.emplace_back(fp8BlockCopyName(name, key), values.fp8BlockCopy(key.along_rows, key.element_dtype));
            outputs.emplace_back(fp8BlockCopyScalesName(name, key), values.fp8BlockScales(key.along_rows, key.element_dtype));
            written.emplace(fp8BlockCopyName(name, key), copy.value());
            written.emplace(fp8BlockCopyScalesName(name, key), copy->getFp8BlockScales());
        }
        kept.quantizedGeneration.reset();
    }
    fp8WeightCopies->quantizedAtUpdate.reset();
    const FusedEquation equation = FusedEquation::compile(Expression::outputs(outputs).physicalOutputs(), gpuNum);
    fp8WeightCopies->plan = std::make_shared<StampedExecutionPlan>(equation.stamp(inputs, computeStream(0), {}, written));
}

void CustomLayer::keepFp8ConvolutionFilters() {
    keptFp8Filters.clear();
    const char* const setting = std::getenv("THOR_FP8_WEIGHT_COPIES");
    if (!isInferenceOnly() || (setting != nullptr && std::string(setting) == "0")) {
        return;
    }
    for (const ApplicationState& application : applications) {
        for (const auto& [variantId, variant] : application.stampedVariants) {
            (void)variantId;
            if (variant.forward == nullptr) {
                continue;
            }
            for (const StampedFp8Convolution* convolution : variant.forward->fp8Convolutions()) {
                if (!convolution->spec().forward()) {
                    continue;
                }
                bool kept = false;
                for (const std::shared_ptr<PhysicalParameter>& parameter : parameters) {
                    const std::optional<Tensor> storage = parameter->getStorage();
                    if (storage.has_value() && storage->getMemPtr<void>() == convolution->filterTensor().getMemPtr<void>()) {
                        convolution->keepFilter();
                        keptFp8Filters.push_back({parameter, variant.forward, convolution, std::nullopt});
                        kept = true;
                        break;
                    }
                }
                if (kept || derivedInputs == nullptr) {
                    continue;
                }
                // A filter derived from parameters: quantized again after each time it is written.
                for (const auto& [name, tensor] : derivedInputs->tensors()) {
                    (void)name;
                    if (tensor.getMemPtr<void>() == convolution->filterTensor().getMemPtr<void>()) {
                        convolution->keepFilter();
                        keptFp8Filters.push_back({nullptr, variant.forward, convolution, std::nullopt});
                        break;
                    }
                }
            }
        }
    }
}

void CustomLayer::setDerivedInputs(std::shared_ptr<DerivedInputs> derived) {
    if (derived != nullptr && !isInferenceOnly()) {
        throw runtime_error("CustomLayer: derived inputs are an inference-only layer's (a layer that trains reads its parameters).");
    }
    if (isCompiled() || preparedBeforeCompile != nullptr || !applications.empty()) {
        throw runtime_error("CustomLayer: derived inputs are set before the layer connects.");
    }
    derivedInputs = std::move(derived);
}

void CustomLayer::quantizeFp8WeightsIfChanged() {
    // Changed: written from outside (the values generation), or, for a parameter that trains, updated by this layer's
    // optimizer since the copies were written (fp8WeightUpdates). A frozen parameter is quantized once.
    bool replaced = false;
    bool trains = false;
    for (const auto& [name, kept] : fp8WeightCopies->parameters) {
        replaced = replaced || kept.quantizedGeneration != kept.parameter->getValuesGeneration();
        trains = trains || kept.parameter->isTrainingEnabled();
    }
    if (!replaced && !(trains && fp8WeightCopies->quantizedAtUpdate != fp8WeightUpdates)) {
        return;
    }
    // A tensor-scaled FP16 copy is stored under the exponent its store's last write found (Fp16TensorScale.h): right for
    // weights an optimizer's step moved, not for weights written from outside (loaded, or initialized again), which the
    // store then stores under their own exponent, in two passes, as it does its first.
    if (replaced) {
        for (const StampedFp16TensorStore* store : fp8WeightCopies->plan->fp16TensorStores()) {
            store->valuesReplaced();
        }
    }
    fp8WeightCopies->plan->run();
    for (auto& [name, kept] : fp8WeightCopies->parameters) {
        kept.quantizedGeneration = kept.parameter->getValuesGeneration();
    }
    fp8WeightCopies->quantizedAtUpdate = fp8WeightUpdates;
    ++fp8WeightQuantizations;
}

uint32_t CustomLayer::shareIdentityGradientsBeforeCompile() {
    constexpr uint32_t applicationIndex = 0;
    // With THOR_EXPRESSION_PLAN_AUDIT set, every port pair that could share (two gradient tensors of one descriptor)
    // is reported: shared, or why not.
    const bool report = detail::planAuditEnabled();
    auto note = [&](const std::string& inputName, const std::string& outputName, const std::string& outcome) {
        if (report) {
            detail::emitPlanAuditNote("identity-gradient", diagnosticLabel() + " " + inputName + "_grad <- " + outputName + " grad: " + outcome);
        }
    };

    // Ports whose gradient tensors could be one: the input's error output and the output's error input share a
    // descriptor and placement.
    struct Candidate {
        uint32_t inputPort;
        uint32_t outputPort;
    };
    std::vector<Candidate> candidates;
    if (applications.size() >= 1) {
        for (uint32_t inputPort = 0; inputPort < inputNames.size(); ++inputPort) {
            const uint32_t inputFlat = inputFlatIndex(applicationIndex, inputPort);
            if (inputFlat >= errorOutputs.size() || !errorOutputs[inputFlat].has_value() ||
                identityGradientOutputFlatByInputFlat.contains(inputFlat)) {
                continue;
            }
            const Tensor& errorOutput = errorOutputs[inputFlat].value();
            for (uint32_t outputPort = 0; outputPort < outputNames.size(); ++outputPort) {
                const uint32_t outputFlat = outputFlatIndex(applicationIndex, outputPort);
                if (outputFlat >= errorInputs.size() || !errorInputs[outputFlat].has_value()) {
                    continue;
                }
                const Tensor& errorInput = errorInputs[outputFlat].value();
                if (errorInput.getDescriptor() == errorOutput.getDescriptor() && errorInput.getPlacement() == errorOutput.getPlacement()) {
                    candidates.push_back(Candidate{inputPort, outputPort});
                }
            }
        }
    }
    if (candidates.empty()) {
        return 0;
    }
    auto noteAll = [&](const std::string& outcome) {
        for (const Candidate& candidate : candidates) {
            note(inputNames[candidate.inputPort], outputNames[candidate.outputPort], outcome);
        }
    };

    if (isCompiled()) {
        noteAll("not shared: the layer is compiled");
        return 0;
    }
    if (isInferenceOnly()) {
        noteAll("not shared: inference only");
        return 0;
    }
    if (applications.size() != 1) {
        noteAll("not shared: " + std::to_string(applications.size()) + " applications");
        return 0;
    }
    if (batchValidityMaskEnabled) {
        noteAll("not shared: batch-validity mask");
        return 0;
    }
    // The shared tensor would be the incoming gradient, and a fused loss computes that inside this layer's backward
    // without writing it (shareEqualGradientsBeforeCompile still lets such inputs share one tensor).
    if (!fusedCustomLossGradientByOutputFlatIndex.empty()) {
        noteAll("not shared: a fused loss gradient");
        return 0;
    }

    // An upstream layer that can take a new error input now: one not yet compiled, or one whose replaceErrorInput keeps
    // working after compile (TensorFanout; Reshape and Flatten, which only pass it on).
    auto upstreamTakesNewErrorInput = [](Layer* upstream) {
        return !upstream->isCompiled() || dynamic_cast<TensorFanout*>(upstream) != nullptr ||
               dynamic_cast<Reshape*>(upstream) != nullptr || dynamic_cast<Flatten*>(upstream) != nullptr;
    };
    std::vector<Candidate> eligible;
    for (const Candidate& candidate : candidates) {
        const std::string& inputName = inputNames[candidate.inputPort];
        const std::string& outputName = outputNames[candidate.outputPort];
        const uint32_t inputFlat = inputFlatIndex(applicationIndex, candidate.inputPort);
        const uint32_t outputFlat = outputFlatIndex(applicationIndex, candidate.outputPort);
        if (inputFlat >= previousLayers.size() || !previousLayers[inputFlat].has_value()) {
            note(inputName, outputName, "not shared: no upstream layer");
            continue;
        }
        Layer* upstream = previousLayers[inputFlat].value();
        if (!upstreamTakesNewErrorInput(upstream)) {
            note(inputName, outputName, "not shared: the upstream " + upstream->getType() + " is compiled");
            continue;
        }
        if (!errorInputs[outputFlat].value().isDenseContiguous() || !errorOutputs[inputFlat].value().isDenseContiguous()) {
            note(inputName, outputName, "not shared: a gradient tensor is not dense");
            continue;
        }
        eligible.push_back(candidate);
    }
    if (eligible.empty()) {
        return 0;
    }

    // The forward, prepared as compile will (and kept for it), in every execution variant.
    preparedBeforeCompileInputs = buildForwardInputs(applicationIndex);
    preparedBeforeCompileOutputs = buildForwardOutputs(applicationIndex);
    preparedBeforeCompile = std::make_shared<PreparedDynamicExpression>(layerDefinitionExpression.prepare(
        preparedBeforeCompileInputs, preparedBeforeCompileOutputs, computeStream(applicationIndex)));
    const PreparedDynamicExpression& prepared = *preparedBeforeCompile;

    // Per pair: empty when the gradient passes through unchanged in every variant, else the first variant's refusal.
    std::map<std::pair<std::string, std::string>, std::string> refusalByPair;
    std::set<std::pair<std::string, std::string>> seenInEveryVariant;
    bool firstVariant = true;
    for (DynamicExpressionVariantId variantId : prepared.executionVariantIds()) {
        const PhysicalOutputs forward = prepared.equationForVariant(variantId).physicalOutputsForTrainingBackward(
            prepared.stampInputs(), prepared.tensorScalarInputsForVariant(variantId));
        const std::map<std::pair<std::string, std::string>, std::string> verdicts = identityGradientPathRefusals(forward);
        std::set<std::pair<std::string, std::string>> seen;
        for (const auto& [pair, refusal] : verdicts) {
            seen.insert(pair);
            auto [it, inserted] = refusalByPair.emplace(pair, refusal);
            if (!inserted && it->second.empty() && !refusal.empty()) {
                it->second = "variant " + std::to_string(variantId) + ": " + refusal;
            }
        }
        if (firstVariant) {
            seenInEveryVariant = seen;
            firstVariant = false;
        } else {
            std::set<std::pair<std::string, std::string>> common;
            for (const auto& pair : seenInEveryVariant) {
                if (seen.contains(pair)) {
                    common.insert(pair);
                }
            }
            seenInEveryVariant = std::move(common);
        }
    }

    uint32_t shared = 0;
    std::set<std::pair<Layer*, uint32_t>> upstreamTakingOutput;
    for (const Candidate& candidate : eligible) {
        const std::string& inputName = inputNames[candidate.inputPort];
        const std::string& outputName = outputNames[candidate.outputPort];
        const auto verdict = refusalByPair.find({inputName, outputName});
        if (verdict == refusalByPair.end() || !seenInEveryVariant.contains({inputName, outputName})) {
            note(inputName, outputName, "not shared: the output does not read the input in every variant");
            continue;
        }
        if (!verdict->second.empty()) {
            note(inputName, outputName, "not shared: " + verdict->second);
            continue;
        }
        const uint32_t inputFlat = inputFlatIndex(applicationIndex, candidate.inputPort);
        const uint32_t outputFlat = outputFlatIndex(applicationIndex, candidate.outputPort);
        if (identityGradientOutputFlatByInputFlat.contains(inputFlat)) {
            continue;
        }
        // The expression reads the input as the connected tensor (not a rebound view), so the backward's gradient for
        // it is the output's incoming gradient in that same descriptor.
        const auto stampInput = prepared.stampInputs().find(inputName);
        if (stampInput == prepared.stampInputs().end() || !featureInputs[inputFlat].has_value() ||
            stampInput->second.getDescriptor() != featureInputs[inputFlat].value().getDescriptor()) {
            note(inputName, outputName, "not shared: the expression reads the input as a view");
            continue;
        }
        // One upstream layer gets one output's gradient once: two of its inputs each sending it the same tensor would
        // reach it as one error input twice.
        Layer* upstream = previousLayers[inputFlat].value();
        if (!upstreamTakingOutput.insert({upstream, outputFlat}).second) {
            note(inputName, outputName, "not shared: the upstream layer already takes this gradient through another input");
            continue;
        }

        const Tensor sharedTensor = errorInputs[outputFlat].value();
        const Tensor ownTensor = errorOutputs[inputFlat].value();
        upstream->replaceErrorInput(ownTensor, sharedTensor);
        errorOutputs[inputFlat] = sharedTensor;
        errorOutputsConnectedForPorts[inputFlat] = sharedTensor;
        identityGradientOutputFlatByInputFlat[inputFlat] = outputFlat;
        note(inputName, outputName, "shared");
        shared += 1;
    }
    return shared;
}

uint32_t CustomLayer::shareEqualGradientsBeforeCompile() {
    constexpr uint32_t applicationIndex = 0;
    const bool report = detail::planAuditEnabled();
    auto note = [&](const std::string& firstName, const std::string& secondName, const std::string& outcome) {
        if (report) {
            detail::emitPlanAuditNote("equal-gradient",
                                      diagnosticLabel() + " " + secondName + "_grad = " + firstName + "_grad: " + outcome);
        }
    };

    // Input ports whose gradient tensors could be one: two error outputs of one descriptor and placement, each its own
    // (not an identity gradient's shared tensor).
    std::vector<std::pair<uint32_t, uint32_t>> candidates;
    if (applications.size() >= 1) {
        for (uint32_t first = 0; first < inputNames.size(); ++first) {
            const uint32_t firstFlat = inputFlatIndex(applicationIndex, first);
            if (firstFlat >= errorOutputs.size() || !errorOutputs[firstFlat].has_value() ||
                identityGradientOutputFlatByInputFlat.contains(firstFlat)) {
                continue;
            }
            for (uint32_t second = first + 1; second < inputNames.size(); ++second) {
                const uint32_t secondFlat = inputFlatIndex(applicationIndex, second);
                if (secondFlat >= errorOutputs.size() || !errorOutputs[secondFlat].has_value() ||
                    identityGradientOutputFlatByInputFlat.contains(secondFlat)) {
                    continue;
                }
                const Tensor& a = errorOutputs[firstFlat].value();
                const Tensor& b = errorOutputs[secondFlat].value();
                if (a != b && a.getDescriptor() == b.getDescriptor() && a.getPlacement() == b.getPlacement()) {
                    candidates.emplace_back(first, second);
                }
            }
        }
    }
    // A compiled layer is past sharing, and an inference-only one has no error tensors: nothing to report either.
    if (candidates.empty() || isCompiled() || isInferenceOnly()) {
        return 0;
    }

    // The forward as compile prepares it (shareIdentityGradientsBeforeCompile's prepare when it made one; kept for
    // compile either way), in every execution variant.
    if (preparedBeforeCompile == nullptr) {
        preparedBeforeCompileInputs = buildForwardInputs(applicationIndex);
        preparedBeforeCompileOutputs = buildForwardOutputs(applicationIndex);
        preparedBeforeCompile = std::make_shared<PreparedDynamicExpression>(layerDefinitionExpression.prepare(
            preparedBeforeCompileInputs, preparedBeforeCompileOutputs, computeStream(applicationIndex)));
    }
    const PreparedDynamicExpression& prepared = *preparedBeforeCompile;
    std::optional<std::set<std::pair<std::string, std::string>>> equalInEveryVariant;
    for (DynamicExpressionVariantId variantId : prepared.executionVariantIds()) {
        const PhysicalOutputs forward = prepared.equationForVariant(variantId).physicalOutputsForTrainingBackward(
            prepared.stampInputs(), prepared.tensorScalarInputsForVariant(variantId));
        std::set<std::pair<std::string, std::string>> equal;
        for (const auto& [x, y] : equalGradientInputPairs(forward)) {
            equal.insert({x, y});
            equal.insert({y, x});
        }
        if (!equalInEveryVariant.has_value()) {
            equalInEveryVariant = std::move(equal);
        } else {
            std::set<std::pair<std::string, std::string>> common;
            for (const auto& pair : equalInEveryVariant.value()) {
                if (equal.contains(pair)) {
                    common.insert(pair);
                }
            }
            equalInEveryVariant = std::move(common);
        }
    }
    // Only pairs whose gradients are one value are reported and considered; most same-descriptor pairs (attention's
    // query, key and value) simply are not.
    std::erase_if(candidates, [&](const std::pair<uint32_t, uint32_t>& candidate) {
        return !equalInEveryVariant.has_value() ||
               !equalInEveryVariant->contains({inputNames[candidate.first], inputNames[candidate.second]});
    });
    if (candidates.empty()) {
        return 0;
    }
    auto noteAll = [&](const std::string& outcome) {
        for (const auto& [first, second] : candidates) {
            note(inputNames[first], inputNames[second], outcome);
        }
    };
    if (applications.size() != 1) {
        noteAll("not shared: " + std::to_string(applications.size()) + " applications");
        return 0;
    }
    if (batchValidityMaskEnabled) {
        noteAll("not shared: batch-validity mask");
        return 0;
    }
    // A fused loss gradient does not stop it (unlike identity gradients, whose shared tensor is the incoming gradient,
    // which a fused loss never writes). Two inputs have one gradient whatever seeds the output's: the backward computes
    // the loss's gradient inline and writes the one value once, into the first input's tensor. Without this a residual
    // add feeding a loss wrote the loss's gradient twice.

    auto upstreamTakesNewErrorInput = [](Layer* upstream) {
        return !upstream->isCompiled() || dynamic_cast<TensorFanout*>(upstream) != nullptr ||
               dynamic_cast<Reshape*>(upstream) != nullptr || dynamic_cast<Flatten*>(upstream) != nullptr;
    };
    // An upstream layer that hands the tensor further up (Reshape, Flatten, a TensorFanout fused to one consumer, an
    // identity gradient) could bring it to a layer that already reads it through the other input: that layer would take
    // one tensor as two error inputs. Both readers must use the tensor themselves.
    auto passesTensorUpstream = [](Layer* upstream, const Tensor& tensor) {
        if (dynamic_cast<Reshape*>(upstream) != nullptr || dynamic_cast<Flatten*>(upstream) != nullptr) {
            return true;
        }
        if (auto* fanout = dynamic_cast<TensorFanout*>(upstream)) {
            for (const std::optional<Tensor>& errorOutput : fanout->getErrorOutputs()) {
                if (errorOutput.has_value() && errorOutput.value() == tensor) {
                    return true;
                }
            }
            return false;
        }
        return upstream->passesErrorTensorThrough(tensor);
    };
    uint32_t shared = 0;
    std::set<uint32_t> sharingFlats;
    std::map<uint64_t, std::set<Layer*>> upstreamReadersBySharedTensorId;
    for (const auto& [first, second] : candidates) {
        const std::string& firstName = inputNames[first];
        const std::string& secondName = inputNames[second];
        const uint32_t firstFlat = inputFlatIndex(applicationIndex, first);
        const uint32_t secondFlat = inputFlatIndex(applicationIndex, second);
        if (sharingFlats.contains(firstFlat) || sharingFlats.contains(secondFlat)) {
            continue;  // already takes another input's tensor; the pair with that input decides
        }
        if (!previousLayers[firstFlat].has_value() || !previousLayers[secondFlat].has_value()) {
            note(firstName, secondName, "not shared: no upstream layer");
            continue;
        }
        Layer* firstUpstream = previousLayers[firstFlat].value();
        Layer* secondUpstream = previousLayers[secondFlat].value();
        // One layer receiving one tensor as two of its error inputs would take it as one error input twice.
        std::set<Layer*>& readers = upstreamReadersBySharedTensorId[errorOutputs[firstFlat].value().getTensorId()];
        readers.insert(firstUpstream);
        if (readers.contains(secondUpstream)) {
            note(firstName, secondName, "not shared: one upstream layer feeds both inputs");
            continue;
        }
        if (!upstreamTakesNewErrorInput(secondUpstream)) {
            note(firstName, secondName, "not shared: the upstream " + secondUpstream->getType() + " is compiled");
            continue;
        }
        if (passesTensorUpstream(firstUpstream, errorOutputs[firstFlat].value()) ||
            passesTensorUpstream(secondUpstream, errorOutputs[secondFlat].value())) {
            note(firstName, secondName, "not shared: an upstream layer passes the gradient further up");
            continue;
        }
        if (!errorOutputs[firstFlat].value().isDenseContiguous() || !errorOutputs[secondFlat].value().isDenseContiguous()) {
            note(firstName, secondName, "not shared: a gradient tensor is not dense");
            continue;
        }
        // The expression reads both as the connected tensors (not rebound views), so the backward writes each
        // gradient in that descriptor.
        bool readAsConnected = true;
        for (const auto& [port, flat] : {std::pair<uint32_t, uint32_t>{first, firstFlat}, std::pair<uint32_t, uint32_t>{second, secondFlat}}) {
            const auto stampInput = prepared.stampInputs().find(inputNames[port]);
            readAsConnected = readAsConnected && stampInput != prepared.stampInputs().end() && featureInputs[flat].has_value() &&
                              stampInput->second.getDescriptor() == featureInputs[flat].value().getDescriptor();
        }
        if (!readAsConnected) {
            note(firstName, secondName, "not shared: the expression reads an input as a view");
            continue;
        }

        // The second input's upstream layer reads the first's tensor; the backward writes the one value once.
        const Tensor sharedTensor = errorOutputs[firstFlat].value();
        const Tensor ownTensor = errorOutputs[secondFlat].value();
        secondUpstream->replaceErrorInput(ownTensor, sharedTensor);
        errorOutputs[secondFlat] = sharedTensor;
        errorOutputsConnectedForPorts[secondFlat] = sharedTensor;
        sharingFlats.insert(secondFlat);
        readers.insert(secondUpstream);
        note(firstName, secondName, "shared");
        shared += 1;
    }
    return shared;
}

bool CustomLayer::replaceErrorOutput(const Tensor& oldErrorOutput, const Tensor& newErrorOutput) {
    THOR_THROW_IF_FALSE(!compiled);
    THOR_THROW_IF_FALSE(oldErrorOutput.getDescriptor() == newErrorOutput.getDescriptor());
    THOR_THROW_IF_FALSE(oldErrorOutput.getPlacement() == newErrorOutput.getPlacement());
    // Every port holding the tensor: inputs with equal gradients share one (shareEqualGradientsBeforeCompile).
    bool replaced = false;
    for (uint32_t flat = 0; flat < errorOutputs.size(); ++flat) {
        if (!errorOutputs[flat].has_value() || errorOutputs[flat].value() != oldErrorOutput) {
            continue;
        }
        if (previousLayers[flat].has_value()) {
            previousLayers[flat].value()->replaceErrorInput(oldErrorOutput, newErrorOutput);
        }
        errorOutputs[flat] = newErrorOutput;
        if (flat < errorOutputsConnectedForPorts.size() && errorOutputsConnectedForPorts[flat].has_value()) {
            errorOutputsConnectedForPorts[flat] = newErrorOutput;
        }
        identityGradientOutputFlatByInputFlat.erase(flat);
        replaced = true;
    }
    return replaced;
}

std::string CustomLayer::diagnosticLabel() {
    std::string label = getLayerType() + "#" + std::to_string(getId());
    std::string layerName = getName();
    if (!layerName.empty()) {
        label += "(" + layerName + ")";
    }
    return label;
}

void CustomLayer::synchronizeComputeStreamForForwardInputs(uint32_t applicationIndex) {
    Stream& runStream = computeStream(applicationIndex);
    const uint32_t runFlat = primaryInputFlatIndex(applicationIndex);
    ApplicationState& app = applications[applicationIndex];
    THOR_THROW_IF_FALSE(app.forwardInputReadyEvents.size() >= inputNames.size());

    detail::waitForDistinctProducerStreams(
        runStream,
        inputNames.size(),
        [&](std::size_t inputPort) {
            const uint32_t flat = inputFlatIndex(applicationIndex, static_cast<uint32_t>(inputPort));
            return flat != runFlat && flat < streams.size() && featureInputs[flat].has_value();
        },
        [&](std::size_t inputPort) -> const Stream& {
            return streams[inputFlatIndex(applicationIndex, static_cast<uint32_t>(inputPort))];
        },
        [&](std::size_t inputPort) -> Event& { return app.forwardInputReadyEvents[inputPort]; });
}

void CustomLayer::propagateApplicationRowPartitionHostState(uint32_t applicationIndex, uint32_t sourceInputPort) {
    THOR_THROW_IF_FALSE(applicationIndex < applications.size());
    THOR_THROW_IF_FALSE(sourceInputPort < inputNames.size());
    const uint32_t sourceFlat = inputFlatIndex(applicationIndex, sourceInputPort);
    THOR_THROW_IF_FALSE(sourceFlat < featureInputs.size());
    THOR_THROW_IF_FALSE(featureInputs[sourceFlat].has_value());
    const Tensor sourceCarrier = featureInputs[sourceFlat].value();

    for (uint32_t outputPort = 0; outputPort < outputNames.size(); ++outputPort) {
        const uint32_t outputFlat = outputFlatIndex(applicationIndex, outputPort);
        THOR_THROW_IF_FALSE(outputFlat < featureOutputs.size());
        if (!featureOutputs[outputFlat].has_value())
            continue;
        RowPartitionRuntime::propagateHostState(sourceCarrier, featureOutputs[outputFlat].value());
    }
}

void CustomLayer::declarePackedRowsInputs(const std::vector<PackedRowsInputPort>& ports) {
    THOR_THROW_IF_FALSE(!compiled);
    for (const PackedRowsInputPort& port : ports) {
        THOR_THROW_IF_FALSE(port.valuesPort < inputNames.size());
        THOR_THROW_IF_FALSE(port.rowPartitionPort < inputNames.size());
        THOR_THROW_IF_FALSE(port.valuesPort != port.rowPartitionPort);
        bool known = false;
        for (const PackedRowsInputPort& existing : packedRowsInputPorts) {
            if (existing.valuesPort != port.valuesPort) continue;
            THOR_THROW_IF_FALSE(existing.rowPartitionPort == port.rowPartitionPort);  // one partition a values port
            known = true;
        }
        if (!known) packedRowsInputPorts.push_back(port);
    }
}

void CustomLayer::declarePackedRowsInputs(const std::vector<uint32_t>& valuesInputPorts,
                                          uint32_t rowPartitionInputPort,
                                          std::optional<uint64_t> capacityRows) {
    THOR_THROW_IF_FALSE(!valuesInputPorts.empty());
    THOR_THROW_IF_FALSE(!capacityRows.has_value() || capacityRows.value() > 0);
    std::vector<PackedRowsInputPort> ports;
    for (uint32_t valuesPort : valuesInputPorts)
        ports.push_back(PackedRowsInputPort{valuesPort, rowPartitionInputPort, capacityRows.value_or(0)});
    declarePackedRowsInputs(ports);
}

std::vector<PackedRowsLayout> CustomLayer::getPackedRowsLayoutsOfInput(const Tensor& input) const {
    if (inputNames.empty()) return {};
    return packedRowsLayoutsOfPorts(featureInputs, static_cast<uint32_t>(inputNames.size()), packedRowsInputPorts, input);
}

void CustomLayer::compileAgainIfPending() {
    // If training was enabled or disabled, expression will need to be recompiled
    // because the set of gradients changed. So will it if an error input was replaced after the last compile
    // (replaceErrorInput()).
    bool needsRecompile = recompileBeforeNextForward;
    for (const auto& param : parameters) {
        if (param->needsExpressionRecompile()) {
            needsRecompile = true;
            param->informExpressionRecompiled();
        }
    }
    if (needsRecompile)
        compileImpl();
}

void CustomLayer::forward(std::optional<Tensor> featureInput, bool validationPass, uint32_t batchSize) {
    THOR_THROW_IF_FALSE(running);
    THOR_THROW_IF_FALSE(featureInput.has_value());

    compileAgainIfPending();

    const bool singleApplicationSingleInputFastPath =
        applications.size() == 1 && inputNames.size() == 1 && featureInputs.size() == 1 && featureInputs[0].has_value() &&
        featureInputs[0].value() == featureInput.value();

    std::vector<uint32_t> candidateApplications;
    if (singleApplicationSingleInputFastPath) {
        candidateApplications.push_back(0);
    } else {
        std::set<uint32_t> deduplicatedCandidateApplications;
        for (uint32_t flat = 0; flat < featureInputs.size(); ++flat) {
            if (featureInputs[flat].has_value() && featureInputs[flat].value() == featureInput.value()) {
                deduplicatedCandidateApplications.insert(flat / inputNames.size());
            }
        }
        candidateApplications.assign(deduplicatedCandidateApplications.begin(), deduplicatedCandidateApplications.end());
    }
    THOR_THROW_IF_FALSE(!candidateApplications.empty());

    if (isStartOfForward) {
        if (weightsAreUpToDateEventValid) {
            THOR_THROW_IF_FALSE(gradientUpdateStream.has_value());
            for (const Stream& dataStream : uniqueDataStreams) {
                if (dataStream != gradientUpdateStream.value())
                    dataStream.waitEvent(weightsAreUpToDateEvent);
            }
        }
        weightsAreUpToDateEventValid = false;
        isStartOfForward = false;
        isStartOfBackward = true;
        clearGradientFirstThisBackwardPass = false;
        clearForwardArrivalBookkeeping();
    }

    const unsigned long tensorId = featureInput.value().getTensorId();
    for (uint32_t applicationIndex : candidateApplications) {
        ApplicationState& app = applications[applicationIndex];
        if (app.forwardRanThisPass) {
            if (trainingUpdateDiagnosticsEnabled()) {
                std::fprintf(stderr,
                             "THOR_TRAINING_UPDATE_DIAGNOSTIC layer=%s app=%u forward_skip reason=already_ran tensor=%lu batch=%u validation=%d is_start_forward=%d is_start_backward=%d downstream_backprop=%d expected_backward_errors=%zu waiting_forward=%zu num_backward_applications=%u completed_backward_applications=%u\n",
                             diagnosticLabel().c_str(),
                             applicationIndex,
                             tensorId,
                             batchSize,
                             validationPass ? 1 : 0,
                             isStartOfForward ? 1 : 0,
                             isStartOfBackward ? 1 : 0,
                             applicationHasAnyDownstreamBackprop(applicationIndex) ? 1 : 0,
                             app.expectedBackwardErrorInputTensorIds.size(),
                             app.stillWaitingForForwardInputTensorIds.size(),
                             numBackwardApplications,
                             numBackwardApplicationsCompletedThisPass);
            }
            continue;
        }
        std::optional<uint32_t> physicalBatchCapacity = app.packedRaggedPhysicalBatchCapacity.has_value()
                                                             ? app.packedRaggedPhysicalBatchCapacity
                                                             : fixedBatchCapacity;
        if (!physicalBatchCapacity.has_value()) {
            bool currentInputHasImplicitBatchDimension = false;
            for (uint32_t inputPort = 0; inputPort < inputNames.size(); ++inputPort) {
                const uint32_t flat = inputFlatIndex(applicationIndex, inputPort);
                if (flat < featureInputs.size() && featureInputs[flat].has_value() &&
                    featureInputs[flat].value() == featureInput.value() && !inputDimensionsIncludeBatch[inputPort]) {
                    currentInputHasImplicitBatchDimension = true;
                    break;
                }
            }
            if (currentInputHasImplicitBatchDimension) {
                const std::vector<uint64_t> inputDimensions = featureInput.value().getDimensions();
                THOR_THROW_IF_FALSE(!inputDimensions.empty());
                THOR_THROW_IF_FALSE(inputDimensions.front() >= 1);
                THOR_THROW_IF_FALSE(inputDimensions.front() <= std::numeric_limits<uint32_t>::max());
                physicalBatchCapacity = static_cast<uint32_t>(inputDimensions.front());
            }
        }

        // Inputs whose dimensions already include the complete physical shape (for example a scalar produced by a
        // batch reduction) do not expose an implicit leading batch-capacity dimension.  In that case batchSize is
        // runtime cardinality metadata and must not be bounded by the tensor's first logical dimension.
        const uint32_t resolvedValidExampleCount =
            batchSize == 0 ? physicalBatchCapacity.value_or(1U) : batchSize;
        THOR_THROW_IF_FALSE(resolvedValidExampleCount >= 1);
        if (physicalBatchCapacity.has_value()) {
            THOR_THROW_IF_FALSE(resolvedValidExampleCount <= physicalBatchCapacity.value());
        }
        if (app.batchCardinalitySet) {
            THOR_THROW_IF_FALSE(app.currentValidExampleCount == resolvedValidExampleCount);
        } else {
            app.currentValidExampleCount = resolvedValidExampleCount;
            app.batchCardinalitySet = true;
        }

        if (!singleApplicationSingleInputFastPath && app.stillWaitingForForwardInputTensorIds.count(tensorId) == 0) {
            if (trainingUpdateDiagnosticsEnabled()) {
                std::fprintf(stderr,
                             "THOR_TRAINING_UPDATE_DIAGNOSTIC layer=%s app=%u forward_skip reason=unexpected_input tensor=%lu batch=%u validation=%d is_start_forward=%d waiting_forward=%zu all_forward=%zu num_backward_applications=%u completed_backward_applications=%u\n",
                             diagnosticLabel().c_str(),
                             applicationIndex,
                             tensorId,
                             batchSize,
                             validationPass ? 1 : 0,
                             isStartOfForward ? 1 : 0,
                             app.stillWaitingForForwardInputTensorIds.size(),
                             app.allForwardInputTensorIds.size(),
                             numBackwardApplications,
                             numBackwardApplicationsCompletedThisPass);
            }
            continue;
        }
        if (!singleApplicationSingleInputFastPath) {
            app.stillWaitingForForwardInputTensorIds.erase(tensorId);
        }

        if (!singleApplicationSingleInputFastPath && !app.stillWaitingForForwardInputTensorIds.empty()) {
            if (trainingUpdateDiagnosticsEnabled()) {
                std::fprintf(stderr,
                             "THOR_TRAINING_UPDATE_DIAGNOSTIC layer=%s app=%u forward_waiting tensor=%lu batch=%u validation=%d remaining=%zu all_forward=%zu\n",
                             diagnosticLabel().c_str(),
                             applicationIndex,
                             tensorId,
                             batchSize,
                             validationPass ? 1 : 0,
                             app.stillWaitingForForwardInputTensorIds.size(),
                             app.allForwardInputTensorIds.size());
            }
            continue;
        }

        if (trainingUpdateDiagnosticsEnabled()) {
            std::fprintf(stderr,
                         "THOR_TRAINING_UPDATE_DIAGNOSTIC layer=%s app=%u forward_run tensor=%lu batch=%u validation=%d downstream_backprop=%d expected_backward_errors=%zu num_backward_applications=%u completed_backward_applications=%u\n",
                         diagnosticLabel().c_str(),
                         applicationIndex,
                         tensorId,
                         batchSize,
                         validationPass ? 1 : 0,
                         applicationHasAnyDownstreamBackprop(applicationIndex) ? 1 : 0,
                         app.expectedBackwardErrorInputTensorIds.size(),
                         numBackwardApplications,
                         numBackwardApplicationsCompletedThisPass);
        }

        const bool emitLayerDiagnostics = layerSubmitDiagnosticsActive();
        const auto appForwardStart = emitLayerDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
        uint64_t syncMicros = 0;
        uint64_t computeMicros = 0;
        uint64_t downstreamMicros = 0;
        uint64_t resetMicros = 0;

        app.forwardRanThisPass = true;
        if (!singleApplicationSingleInputFastPath) {
            const auto syncStart = emitLayerDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
            synchronizeComputeStreamForForwardInputs(applicationIndex);
            if (emitLayerDiagnostics) {
                syncMicros = layerSubmitDiagnosticElapsedMicros(syncStart, layerSubmitDiagnosticNow());
            }
        }
        const auto computeStart = emitLayerDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
        if (batchValidityMaskEnabled) {
            THOR_THROW_IF_FALSE(app.batchValidityMask.isInitialized());
            writeBatchValidityMaskIfChanged(app.batchValidityMask,
                                            app.currentValidExampleCount,
                                            computeStream(applicationIndex),
                                            app.batchValidityMaskWritten);
        }
        computeFeatureOutForPass(inputFlatIndex(applicationIndex, 0), validationPass, /*inNetwork=*/true);
        prepareApplicationOutputsForDownstream(applicationIndex);
        if (emitLayerDiagnostics) {
            computeMicros = layerSubmitDiagnosticElapsedMicros(computeStart, layerSubmitDiagnosticNow());
        }

        const auto downstreamStart = emitLayerDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
        uint64_t downstreamCount = 0;
        for (uint32_t outputPort = 0; outputPort < outputNames.size(); ++outputPort) {
            const uint32_t flat = outputFlatIndex(applicationIndex, outputPort);
            if (!nextLayers[flat].has_value())
                continue;
            downstreamCount += 1;
            nextLayers[flat].value()->forward(featureOutputs[flat], validationPass, app.currentValidExampleCount);
        }
        if (emitLayerDiagnostics) {
            downstreamMicros = layerSubmitDiagnosticElapsedMicros(downstreamStart, layerSubmitDiagnosticNow());
        }

        // In inference-only / forward-only topologies there is no backward pass to mark the end of an execution
        // cycle. Reset this application as soon as its forward has been emitted so the next call can wait for a
        // fresh set of input arrivals and re-run the stamped expression. Training applications keep the existing
        // forward/backward cycle reset so gradients and parameter updates stay pass-scoped.
        // Validation/inference runs do not invoke backward(), even when the topology has
        // downstream backprop connections for training.  A validation pass therefore
        // must reset this application's forward-arrival state here; otherwise the next
        // train/validation batch sees app.forwardRanThisPass from the validation pass,
        // skips the forward computation, and downstream multi-input layers can receive
        // a second labels tensor for a stale feature tensor.
        const auto resetStart = emitLayerDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
        const bool resetForwardState = validationPass || !applicationHasAnyDownstreamBackprop(applicationIndex);
        if (resetForwardState) {
            // forwardVariantThisPass is intentionally cleared below so this
            // application can accept the next forward without a backward drain.
            // Preserve only the just-submitted variant for post-submit logical-work
            // accounting.  This is host-only bookkeeping and adds no GPU work or
            // synchronization.
            app.lastForwardOnlyVariantForLogicalWorkAccounting = app.forwardVariantThisPass;
            clearForwardArrivalBookkeeping(applicationIndex);
        }
        if (emitLayerDiagnostics) {
            resetMicros = layerSubmitDiagnosticElapsedMicros(resetStart, layerSubmitDiagnosticNow());
            emitLayerSubmitDiagnostic("custom_forward_application",
                                      diagnosticLabel(),
                                      getId(),
                                      layerSubmitDiagnosticElapsedMicros(appForwardStart, layerSubmitDiagnosticNow()),
                                      {{"app", applicationIndex},
                                       {"sync_us", syncMicros},
                                       {"compute_us", computeMicros},
                                       {"downstream_us", downstreamMicros},
                                       {"reset_us", resetMicros},
                                       {"downstream_count", downstreamCount},
                                       {"reset_forward_state", resetForwardState ? 1UL : 0UL}});
        }
    }
}

void CustomLayer::backward(std::optional<Tensor> errorInput, uint32_t batchSize) {
    THOR_THROW_IF_FALSE(running);

    if (!errorInput.has_value()) {
        if (trainingUpdateDiagnosticsEnabled()) {
            std::fprintf(stderr,
                         "THOR_TRAINING_UPDATE_DIAGNOSTIC layer=%s backward_skip reason=no_error_input batch=%u is_start_forward=%d is_start_backward=%d num_backward_applications=%u completed_backward_applications=%u\n",
                         diagnosticLabel().c_str(),
                         batchSize,
                         isStartOfForward ? 1 : 0,
                         isStartOfBackward ? 1 : 0,
                         numBackwardApplications,
                         numBackwardApplicationsCompletedThisPass);
        }
        return;
    }

    const bool singleApplicationSingleInputOutputFastPath =
        applications.size() == 1 && inputNames.size() == 1 && outputNames.size() == 1 && errorInputs.size() == 1 &&
        errorInputs[0].has_value() && errorInputs[0].value() == errorInput.value() &&
        applications[0].expectedBackwardErrorInputTensorIds.size() == 1;

    std::vector<uint32_t> candidateApplications;
    if (singleApplicationSingleInputOutputFastPath) {
        candidateApplications.push_back(0);
    } else {
        std::set<uint32_t> deduplicatedCandidateApplications;
        for (uint32_t flat = 0; flat < errorInputs.size(); ++flat) {
            if (errorInputs[flat].has_value() && errorInputs[flat].value() == errorInput.value()) {
                deduplicatedCandidateApplications.insert(flat / outputNames.size());
            }
        }
        candidateApplications.assign(deduplicatedCandidateApplications.begin(), deduplicatedCandidateApplications.end());
    }
    THOR_THROW_IF_FALSE(!candidateApplications.empty());

    if (trainingUpdateDiagnosticsEnabled()) {
        std::fprintf(stderr,
                     "THOR_TRAINING_UPDATE_DIAGNOSTIC layer=%s backward_entry batch=%u candidate_applications=%zu is_start_of_backward=%d num_backward_applications=%u completed_this_pass=%u\n",
                     diagnosticLabel().c_str(),
                     batchSize,
                     candidateApplications.size(),
                     isStartOfBackward ? 1 : 0,
                     numBackwardApplications,
                     numBackwardApplicationsCompletedThisPass);
    }

    if (isStartOfBackward) {
        clearBackwardArrivalBookkeeping();
        isStartOfBackward = false;
        clearGradientFirstThisBackwardPass = true;
        lastParameterGradientContributionApplicationThisPass.reset();
    }

    const unsigned long tensorId = errorInput.value().getTensorId();
    for (uint32_t applicationIndex : candidateApplications) {
        ApplicationState& app = applications[applicationIndex];
        if (app.backwardRanThisPass) {
            continue;
        }
        if (!singleApplicationSingleInputOutputFastPath && app.stillWaitingForBackwardErrorInputTensorIds.count(tensorId) == 0) {
            continue;
        }
        if (!singleApplicationSingleInputOutputFastPath) {
            app.stillWaitingForBackwardErrorInputTensorIds.erase(tensorId);
        }

        if (!singleApplicationSingleInputOutputFastPath && !app.stillWaitingForBackwardErrorInputTensorIds.empty()) {
            if (trainingUpdateDiagnosticsEnabled()) {
                std::fprintf(stderr,
                             "THOR_TRAINING_UPDATE_DIAGNOSTIC layer=%s app=%u backward_waiting remaining_errors=%zu\n",
                             diagnosticLabel().c_str(),
                             applicationIndex,
                             app.stillWaitingForBackwardErrorInputTensorIds.size());
            }
            continue;
        }

        StampedExecutionVariant& variant = backwardVariantForApplication(applicationIndex);
        const DynamicExpressionVariantId variantId = app.forwardVariantThisPass.value();
        const bool useNativeSharedBackward = executesNativeSharedBackwardPlan();
        const bool useGenericSharedBackward = variant.genericSharedBackwardClear != nullptr;
        if (useNativeSharedBackward && variant.nativeSharedBackward == nullptr) {
            throw runtime_error("Native shared backward execution requested without a stamped shared backward plan.");
        }
        if (useNativeSharedBackward && useGenericSharedBackward) {
            throw runtime_error("CustomLayer cannot execute native and generic shared backward ownership simultaneously.");
        }
        if (useGenericSharedBackward && variant.backwardError != nullptr) {
            throw runtime_error("CustomLayer generic shared backward found a duplicate split dInput runtime owner.");
        }

        if (trainingUpdateDiagnosticsEnabled()) {
            std::fprintf(stderr,
                         "THOR_TRAINING_UPDATE_DIAGNOSTIC layer=%s app=%u variant=%u backward_ready batch=%u active_parameters=%s generic_shared=%d backward_error_stamp=%d fused_parameters=%s\n",
                         diagnosticLabel().c_str(),
                         applicationIndex,
                         variantId,
                         batchSize,
                         joinNames(variant.activeParameterTargetNames).c_str(),
                         useGenericSharedBackward ? 1 : 0,
                         variant.backwardError != nullptr ? 1 : 0,
                         joinNames(variant.optimizerUpdateFusedParameterNames).c_str());
        }

        const bool emitLayerDiagnostics = layerSubmitDiagnosticsActive();
        const auto appBackwardStart = emitLayerDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
        uint64_t errorComputeMicros = 0;
        uint64_t recordBatchMicros = 0;
        uint64_t upstreamMicros = 0;
        uint64_t upstreamCount = 0;

        app.backwardRanThisPass = true;

        // An embedding table whose lookup gradient is one of this application's error inputs: its backward reads that
        // error input on the gradient-update stream, as soon as it is ready on the compute stream.
        //
        // CustomLayer promises the backward tensor pool that it reads its error inputs only before its completion
        // event (readsErrorInputOnlyBeforeUpstreamBackward). So where the pool shares that error input with another
        // edge (errorInputIsPooled), the compute stream waits for the read before it goes on to the completion event,
        // as TrainableLayer's backward does for its parameter-gradient work. An error input the pool left private needs
        // no wait: nothing else writes it before the next forward, which waits for the table's update.
        bool embeddingTableReadPooledErrorInput = false;
        for (EmbeddingTableTraining& table : variant.embeddingTableTrainings) {
            if (!table.readsErrorInput) {
                continue;
            }
            THOR_THROW_IF_FALSE(gradientUpdateStream.has_value() && table.backward != nullptr);
            Stream& tableComputeStream = computeStream(applicationIndex);
            tableComputeStream.putEvent(table.lookupGradientReadyEvent);
            gradientUpdateStream.value().waitEvent(table.lookupGradientReadyEvent);
            table.backward->launch(batchSize, gradientUpdateStream.value());
            table.launchedThisPass = true;
            if (pooledErrorInputIds.contains(table.errorInputTensorId) || backwardPoolPoisonEnabled()) {
                gradientUpdateStream.value().putEvent(table.doneEvent);
                tableComputeStream.waitEvent(table.doneEvent);
                embeddingTableReadPooledErrorInput = true;
            }
        }

        std::optional<detail::ProducerCompletionEvent> errorOutHasBeenComputedEvent = std::nullopt;
        bool genericSharedWroteParameterGradient = false;
        if (useNativeSharedBackward) {
            const auto errorComputeStart = emitLayerDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
            runInPass(Pass::Backward, variant.nativeSharedBackward);
            Stream& backwardProducerStream = computeStream(applicationIndex);
            backwardProducerStream.putEvent(app.backwardErrorReadyEvent);
            errorOutHasBeenComputedEvent = detail::ProducerCompletionEvent{
                backwardProducerStream.getId(), app.backwardErrorReadyEvent};
            if (emitLayerDiagnostics) {
                errorComputeMicros = layerSubmitDiagnosticElapsedMicros(errorComputeStart, layerSubmitDiagnosticNow());
            }
        } else if (useGenericSharedBackward) {
            const bool runClearSharedPlan = clearGradientFirstThisBackwardPass;
            std::shared_ptr<StampedExecutionPlan> sharedPlan =
                runClearSharedPlan ? variant.genericSharedBackwardClear
                                   : variant.genericSharedBackwardAccumulate;

            // The first contribution must establish every materialized parameter
            // gradient, including explicit zeros for inactive parameters. Later
            // contributions may legitimately be dInput-only when this application
            // has no active parameter target.
            if (runClearSharedPlan && sharedPlan == nullptr) {
                throw runtime_error("CustomLayer first generic shared backward contribution has no clear plan.");
            }

            genericSharedWroteParameterGradient =
                runClearSharedPlan || !variant.genericSharedBackwardAccumulateWrtNames.empty();

            if (sharedPlan != nullptr) {
                Stream& sharedStream = computeStream(applicationIndex);

                // Parameter-gradient buffers are shared by every application of
                // this layer. Serialize only plans that write those buffers.
                // This is an explicit stream/event dependency; no fake arithmetic
                // edge is introduced into the VJP.
                if (genericSharedWroteParameterGradient &&
                    lastParameterGradientContributionApplicationThisPass.has_value()) {
                    const uint32_t previousApplication =
                        lastParameterGradientContributionApplicationThisPass.value();
                    THOR_THROW_IF_FALSE(previousApplication < applications.size());
                    const Stream& previousProducerStream = computeStream(previousApplication);
                    if (sharedStream != previousProducerStream)
                        sharedStream.waitEvent(applications[previousApplication].backwardErrorReadyEvent);
                }

                const auto errorComputeStart =
                    emitLayerDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
                if (!runClearSharedPlan && !variant.optimizerUpdateFusedParameterNames.empty()) {
                    throw runtime_error(
                        "CustomLayer expression-fused optimizer update cannot execute on an accumulate contribution.");
                }
#ifdef THOR_DEBUG
                if (runClearSharedPlan) {
                    ++variant.genericSharedBackwardClearExecutionCount;
                } else {
                    ++variant.genericSharedBackwardAccumulateExecutionCount;
                }
#endif
                if (runClearSharedPlan && !variant.optimizerUpdateFusedParameterNames.empty()) {
                    runInPass(Pass::Backward, sharedPlan, updateFusedOptimizerRuntimeScalars(applicationIndex, variantId, batchSize));
                } else {
                    runInPass(Pass::Backward, sharedPlan);
                }
                // One recurring completion event is sufficient for both consumers:
                // upstream dInput readers and the next application's serialized dW
                // contribution. StampedExecutionPlan::run() has already joined any
                // internal helper lanes back to this stream before the event is recorded.
                sharedStream.putEvent(app.backwardErrorReadyEvent);
                errorOutHasBeenComputedEvent = detail::ProducerCompletionEvent{
                    sharedStream.getId(), app.backwardErrorReadyEvent};

                if (genericSharedWroteParameterGradient) {
                    lastParameterGradientContributionApplicationThisPass = applicationIndex;
                }

                if (emitLayerDiagnostics) {
                    errorComputeMicros =
                        layerSubmitDiagnosticElapsedMicros(errorComputeStart, layerSubmitDiagnosticNow());
                }
            }
        } else if (variant.backwardError != nullptr) {
            const auto errorComputeStart = emitLayerDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
            errorOutHasBeenComputedEvent = computeErrorOut(inputFlatIndex(applicationIndex, 0));
            if (emitLayerDiagnostics) {
                errorComputeMicros = layerSubmitDiagnosticElapsedMicros(errorComputeStart, layerSubmitDiagnosticNow());
            }
        }

        if (embeddingTableReadPooledErrorInput && !errorOutHasBeenComputedEvent.has_value()) {
            // No backward plan ran (the embedding backward was this application's whole backward). The completion
            // event still marks the end of this application's reads of a pooled error input.
            Stream& tableComputeStream = computeStream(applicationIndex);
            tableComputeStream.putEvent(app.backwardErrorReadyEvent);
            errorOutHasBeenComputedEvent =
                detail::ProducerCompletionEvent{tableComputeStream.getId(), app.backwardErrorReadyEvent};
        }

        if (errorOutHasBeenComputedEvent.has_value()) {
            const detail::ProducerCompletionEvent& completion = errorOutHasBeenComputedEvent.value();
            errorOutHasBeenComputedEvents.push_back(completion);

            // The backward expression can publish its completion from either the application's
            // compute stream or another execution stream. Use the explicit producer provenance
            // rather than assuming the primary compute stream when fanning dInput readiness out.
            Stream& backwardComputeStream = computeStream(applicationIndex);
            THOR_THROW_IF_FALSE(backwardComputeStream.getId() == completion.producerStreamId);
            ThorImplementation::detail::waitOnDistinctTargetStreams(
                backwardComputeStream,
                completion.completionEvent,
                inputNames.size(),
                [this, applicationIndex](std::size_t inputPort) {
                    const uint32_t inputFlat =
                        inputFlatIndex(applicationIndex, static_cast<uint32_t>(inputPort));
                    return inputFlat < streams.size() && previousLayers[inputFlat].has_value() &&
                           errorOutputs[inputFlat].has_value();
                },
                [this, applicationIndex](std::size_t inputPort) -> const Stream& {
                    const uint32_t inputFlat =
                        inputFlatIndex(applicationIndex, static_cast<uint32_t>(inputPort));
                    return streams[inputFlat];
                });
        }

        if (backwardPoolPoisonEnabled() && errorOutHasBeenComputedEvent.has_value()) {
            // The backward pool's liveness claim: this application read its error inputs before the completion event.
            Stream& poisonStream = computeStream(applicationIndex);
            for (uint32_t outputPort = 0; outputPort < outputNames.size(); ++outputPort) {
                const uint32_t outputFlat = outputFlatIndex(applicationIndex, outputPort);
                if (outputFlat < errorInputs.size() && errorInputs[outputFlat].has_value() &&
                    !errorInputFlatsReadByOtherLayers.contains(outputFlat) &&
                    !passesErrorTensorThrough(errorInputs[outputFlat].value())) {
                    errorInputs[outputFlat].value().memsetAsync(poisonStream, static_cast<int8_t>(-1));
                }
            }
        }

        const auto recordBatchStart = emitLayerDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
        recordEffectiveParameterBatchSizeForApplication(applicationIndex, batchSize);
        if (emitLayerDiagnostics) {
            recordBatchMicros = layerSubmitDiagnosticElapsedMicros(recordBatchStart, layerSubmitDiagnosticNow());
        }
        clearGradientFirstThisBackwardPass = false;

        const auto upstreamStart = emitLayerDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
        for (uint32_t inputPort = 0; inputPort < inputNames.size(); ++inputPort) {
            const uint32_t inputFlat = inputFlatIndex(applicationIndex, inputPort);
            if (!previousLayers[inputFlat].has_value() || !errorOutputs[inputFlat].has_value()) {
                continue;
            }
            upstreamCount += 1;
            previousLayers[inputFlat].value()->backward(errorOutputs[inputFlat], batchSize);
        }
        if (emitLayerDiagnostics) {
            upstreamMicros = layerSubmitDiagnosticElapsedMicros(upstreamStart, layerSubmitDiagnosticNow());
        }

        numBackwardApplicationsCompletedThisPass += 1;
        if (emitLayerDiagnostics) {
            emitLayerSubmitDiagnostic("custom_backward_application",
                                      diagnosticLabel(),
                                      getId(),
                                      layerSubmitDiagnosticElapsedMicros(appBackwardStart, layerSubmitDiagnosticNow()),
                                      {{"app", applicationIndex},
                                       {"error_compute_us", errorComputeMicros},
                                       {"record_batch_us", recordBatchMicros},
                                       {"upstream_us", upstreamMicros},
                                       {"upstream_count", upstreamCount}});
        }
    }

    if (numBackwardApplications > 0 && numBackwardApplicationsCompletedThisPass == numBackwardApplications) {
        if (trainingUpdateDiagnosticsEnabled()) {
            std::fprintf(stderr,
                         "THOR_TRAINING_UPDATE_DIAGNOSTIC layer=%s backward_pass_complete effective_batches=%s gradient_update_stream=%d\n",
                         diagnosticLabel().c_str(),
                         joinNames(effectiveBatchSizeByParameterName).c_str(),
                         gradientUpdateStream.has_value() ? 1 : 0);
        }
        numBackwardApplicationsCompletedThisPass = 0;
        weightsAreUpToDateEventValid = false;

        std::unordered_set<Loss*> fusedCustomLossOwners;
        for (const ApplicationState& app : applications) {
            if (!app.backwardRanThisPass) {
                continue;
            }
            for (const auto& [outputName, fusedLossGradient] : app.fusedCustomLossGradientsByOutput) {
                (void)outputName;
                if (fusedLossGradient.ownerLoss != nullptr) {
                    fusedCustomLossOwners.insert(fusedLossGradient.ownerLoss);
                }
            }
        }
        auto notifyFusedCustomLossOwners = [&](const Event& consumersDone) {
            for (Loss* ownerLoss : fusedCustomLossOwners) {
                ownerLoss->notifyFusedGradientConsumptionComplete(consumersDone);
            }
        };

        if (gradientUpdateStream.has_value()) {
            const bool emitApplyDiagnostics = layerSubmitDiagnosticsActive();
            const auto waitErrorOutputsStart = emitApplyDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
            detail::waitForLatestCompletionPerProducerStream(
                gradientUpdateStream.value(), errorOutHasBeenComputedEvents);
            const uint64_t waitErrorOutputsMicros =
                emitApplyDiagnostics ? layerSubmitDiagnosticElapsedMicros(waitErrorOutputsStart, layerSubmitDiagnosticNow()) : 0;

            // Native and generic shared backward may produce dX and dW together
            // on application compute streams. The optimizer stream joins the latest
            // completion from each distinct external producer stream; completions
            // already recorded on the optimizer stream need no wait. This stream has
            // therefore ordered every local backward completion before updates, so
            // an event recorded here is the local last-use point for any labels or
            // batch-validity-mask tensors captured by a fused CustomLoss gradient.
            // Return that dependency to the owning loss before the next batch can
            // enqueue reuse of those tensors on its labels/loss streams.
            if (!fusedCustomLossOwners.empty()) {
                gradientUpdateStream.value().putEvent(fusedLossConsumersDoneEvent);
                notifyFusedCustomLossOwners(fusedLossConsumersDoneEvent);
            }


            const auto applyTotalStart = emitApplyDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
            uint64_t fusedParameterScanMicros = 0;
            uint64_t parameterApplyMicros = 0;
            uint64_t constraintApplyMicros = 0;
            uint64_t skippedParameters = 0;
            uint64_t appliedParameters = 0;
            uint64_t constrainedParameters = 0;
            uint64_t fusedSkippedParameters = 0;
            bool anyWeightsUpdated = false;
            std::set<std::string> fusedUpdateParameterNames;
            const auto fusedParameterScanStart = emitApplyDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
            for (const ApplicationState& app : applications) {
                if (!app.backwardRanThisPass || !app.forwardVariantThisPass.has_value()) {
                    continue;
                }
                const StampedExecutionVariant& variant =
                    app.stampedVariants.at(app.forwardVariantThisPass.value());
                if (!variant.optimizerUpdateFusedParameterNames.empty()) {
                    anyWeightsUpdated = true;
                    fusedUpdateParameterNames.insert(variant.optimizerUpdateFusedParameterNames.begin(),
                                                     variant.optimizerUpdateFusedParameterNames.end());
                }
            }
            if (emitApplyDiagnostics) {
                fusedParameterScanMicros = layerSubmitDiagnosticElapsedMicros(fusedParameterScanStart, layerSubmitDiagnosticNow());
            }
            for (const auto& parameter : parameters) {
                if (!parameter->isTrainingEnabled()) {
                    if (trainingUpdateDiagnosticsEnabled()) {
                        std::fprintf(stderr,
                                     "THOR_TRAINING_UPDATE_DIAGNOSTIC layer=%s parameter=%s apply_skip reason=training_disabled\n",
                                     diagnosticLabel().c_str(),
                                     parameter->getName().c_str());
                    }
                    skippedParameters += 1;
                    continue;
                }

                if (embeddingTableParameterNames.contains(parameter->getName())) {
                    // An embedding table has no dense gradient to apply: its embedding backward reduces the lookup's
                    // gradient rows and updates the rows hit. One whose lookup gradient is a backward-plan output
                    // launches here, now that this stream has joined the plans; one that reads an error input launched
                    // before its application's plan (above).
                    const auto tableBatchSizeIt = effectiveBatchSizeByParameterName.find(parameter->getName());
                    bool tableUpdated = false;
                    for (ApplicationState& tableApp : applications) {
                        if (!tableApp.backwardRanThisPass || !tableApp.forwardVariantThisPass.has_value()) {
                            continue;
                        }
                        StampedExecutionVariant& tableVariant = tableApp.stampedVariants.at(tableApp.forwardVariantThisPass.value());
                        for (EmbeddingTableTraining& table : tableVariant.embeddingTableTrainings) {
                            if (table.parameterName != parameter->getName()) {
                                continue;
                            }
                            if (!table.readsErrorInput) {
                                THOR_THROW_IF_FALSE(table.backward != nullptr);
                                THOR_THROW_IF_FALSE(tableBatchSizeIt != effectiveBatchSizeByParameterName.end() &&
                                                    tableBatchSizeIt->second != 0 &&
                                                    tableBatchSizeIt->second <= std::numeric_limits<uint32_t>::max());
                                table.backward->launch(static_cast<uint32_t>(tableBatchSizeIt->second), gradientUpdateStream.value());
                                table.launchedThisPass = true;
                            }
                            tableUpdated = tableUpdated || table.launchedThisPass;
                            table.launchedThisPass = false;
                        }
                    }
                    anyWeightsUpdated |= tableUpdated;
                    if (tableUpdated) {
                        appliedParameters += 1;
                    } else {
                        skippedParameters += 1;
                    }
                    continue;
                }

                if (fusedUpdateParameterNames.contains(parameter->getName())) {
                    if (!parameter->hasConstraints() || parameter->supportsDenseExpressionConstraintFusion()) {
                        if (trainingUpdateDiagnosticsEnabled()) {
                            std::fprintf(stderr,
                                         "THOR_TRAINING_UPDATE_DIAGNOSTIC layer=%s parameter=%s apply_skip reason=fused_optimizer_update_constraints_fused\n",
                                         diagnosticLabel().c_str(),
                                         parameter->getName().c_str());
                        }
                        fusedSkippedParameters += 1;
                        continue;
                    }

                    if (trainingUpdateDiagnosticsEnabled()) {
                        std::fprintf(stderr,
                                     "THOR_TRAINING_UPDATE_DIAGNOSTIC layer=%s parameter=%s apply_post_update_constraints reason=fused_optimizer_update_unfused_constraint\n",
                                     diagnosticLabel().c_str(),
                                     parameter->getName().c_str());
                    }
                    const auto constraintStart = emitApplyDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
                    parameter->applyConstraintsAfterExternalUpdate();
                    if (emitApplyDiagnostics) {
                        constraintApplyMicros += layerSubmitDiagnosticElapsedMicros(constraintStart, layerSubmitDiagnosticNow());
                    }
                    constrainedParameters += 1;
                    continue;
                }

                const auto effectiveBatchSizeIt = effectiveBatchSizeByParameterName.find(parameter->getName());
                if (effectiveBatchSizeIt == effectiveBatchSizeByParameterName.end() || effectiveBatchSizeIt->second == 0) {
                    if (trainingUpdateDiagnosticsEnabled()) {
                        std::fprintf(stderr,
                                     "THOR_TRAINING_UPDATE_DIAGNOSTIC layer=%s parameter=%s apply_skip reason=no_effective_batch effective_batches=%s\n",
                                     diagnosticLabel().c_str(),
                                     parameter->getName().c_str(),
                                     joinNames(effectiveBatchSizeByParameterName).c_str());
                    }
                    skippedParameters += 1;
                    continue;
                }

                if (effectiveBatchSizeIt->second > std::numeric_limits<uint32_t>::max()) {
                    throw runtime_error("CustomLayer effective parameter batch size exceeds uint32_t range for parameter " +
                                        parameter->getName() + ".");
                }

                if (trainingUpdateDiagnosticsEnabled()) {
                    std::fprintf(stderr,
                                 "THOR_TRAINING_UPDATE_DIAGNOSTIC layer=%s parameter=%s apply_gradient batch=%llu\n",
                                 diagnosticLabel().c_str(),
                                 parameter->getName().c_str(),
                                 static_cast<unsigned long long>(effectiveBatchSizeIt->second));
                }
                const auto parameterApplyStart = emitApplyDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
                anyWeightsUpdated |= parameter->applyGradient(static_cast<uint32_t>(effectiveBatchSizeIt->second));
                if (emitApplyDiagnostics) {
                    parameterApplyMicros += layerSubmitDiagnosticElapsedMicros(parameterApplyStart, layerSubmitDiagnosticNow());
                }
                appliedParameters += 1;
            }
            if (emitApplyDiagnostics) {
                emitLayerSubmitDiagnostic("custom_apply_gradients",
                                          diagnosticLabel(),
                                          getId(),
                                          layerSubmitDiagnosticElapsedMicros(applyTotalStart, layerSubmitDiagnosticNow()),
                                          {{"wait_error_outputs_us", waitErrorOutputsMicros},
                                           {"fused_scan_us", fusedParameterScanMicros},
                                           {"parameter_apply_us", parameterApplyMicros},
                                           {"constraint_apply_us", constraintApplyMicros},
                                           {"parameters", parameters.size()},
                                           {"applied", appliedParameters},
                                           {"skipped", skippedParameters},
                                           {"fused_skipped", fusedSkippedParameters},
                                           {"constrained", constrainedParameters},
                                           {"any_updated", anyWeightsUpdated ? 1UL : 0UL}});
            }
            effectiveBatchSizeByParameterName.clear();
            if (trainingUpdateDiagnosticsEnabled()) {
                std::fprintf(stderr,
                             "THOR_TRAINING_UPDATE_DIAGNOSTIC layer=%s update_result any_weights_updated=%d\n",
                             diagnosticLabel().c_str(),
                             anyWeightsUpdated ? 1 : 0);
            }
            if (anyWeightsUpdated) {
                gradientUpdateStream.value().putEvent(weightsAreUpToDateEvent);
                weightsAreUpToDateEventValid = true;
                // The weights' FP8 copies, where kept, are written again before the next forward.
                ++fp8WeightUpdates;
            }
        } else {
            // A parameterless CustomLayer has no gradient-update stream to serve
            // as the join point.  In that case the only fused-gradient readers are
            // the backward-error plans themselves, so make the owning loss wait
            // on each of their completion events directly.
            if (!fusedCustomLossOwners.empty()) {
                for (const detail::ProducerCompletionEvent& completion : errorOutHasBeenComputedEvents) {
                    notifyFusedCustomLossOwners(completion.completionEvent);
                }
            }
        }
        errorOutHasBeenComputedEvents.clear();
        lastParameterGradientContributionApplicationThisPass.reset();
        isStartOfForward = true;
    }
}

void CustomLayer::computeFeatureOut(uint32_t connectionNumber) {
    computeFeatureOutForPass(connectionNumber, /*validationPass=*/false, /*inNetwork=*/false);
}

void CustomLayer::computeFeatureOutForPass(uint32_t connectionNumber, bool validationPass, bool inNetwork) {
    const bool emitDiagnostics = layerSubmitDiagnosticsActive();
    const auto totalStart = emitDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
    uint64_t preRunHookMicros = 0;
    uint64_t runMicros = 0;
    DecodedConnection decoded = decodeInputConnectionType(static_cast<int>(connectionNumber));
    if (decoded.applicationIndex >= applications.size()) {
        throw runtime_error("CustomLayer::computeFeatureOut requires a stamped forward plan.");
    }

    ApplicationState& application = applications[decoded.applicationIndex];
    DynamicExpressionVariantId variantId = activeTrainingVariantId;
    const bool useEvaluationVariant =
        (validationPass || isInferenceOnly()) && application.evaluationVariantId.has_value();
    if (useEvaluationVariant) {
        variantId = application.evaluationVariantId.value();
    }
    StampedExecutionVariant& variant = stampedVariant(decoded.applicationIndex, variantId);
    if (variant.forward == nullptr) {
        throw runtime_error("CustomLayer::computeFeatureOut requires a stamped forward plan for execution variant " +
                            std::to_string(variantId) + ".");
    }
    application.forwardVariantThisPass = variantId;
    const std::function<void(Stream&)>& preRunHook = variant.preForwardHook;
    StampedExecutionPlan& executionPlan = *variant.forward;
    // What is derived from parameters, written again first if a value it derives from changed.
    if (derivedInputs != nullptr && derivedInputs->refresh()) {
        ++derivedInputRefreshes;
    }
    // The weights' FP8 copies, where they are quantized once: written again first if the weights changed.
    if (fp8WeightCopies != nullptr && fp8WeightCopies->plan != nullptr) {
        quantizeFp8WeightsIfChanged();
    }
    // And its FP8 convolutions' filters, which each quantizes for itself at its next run.
    bool filterChanged = false;
    for (KeptFp8Filter& kept : keptFp8Filters) {
        const uint64_t generation = kept.parameter != nullptr ? kept.parameter->getValuesGeneration() : derivedInputRefreshes;
        if (kept.plan == variant.forward && kept.quantizedGeneration != generation) {
            kept.convolution->filterChanged();
            kept.quantizedGeneration = generation;
            filterChanged = true;
        }
    }
    if (filterChanged) {
        ++fp8WeightQuantizations;
    }

    if (preRunHook) {
        const auto preRunStart = emitDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
        preRunHook(computeStream(decoded.applicationIndex));
        if (emitDiagnostics) {
            preRunHookMicros = layerSubmitDiagnosticElapsedMicros(preRunStart, layerSubmitDiagnosticNow());
        }
    }
    const auto runStart = emitDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
    if (inNetwork) {
        runInPass(validationPass || isInferenceOnly() ? Pass::Evaluation : Pass::Training, variant.forward);
    } else {
        executionPlan.run();
    }
    if (emitDiagnostics) {
        runMicros = layerSubmitDiagnosticElapsedMicros(runStart, layerSubmitDiagnosticNow());
        emitLayerSubmitDiagnostic("custom_forward_compute",
                                  diagnosticLabel(),
                                  getId(),
                                  layerSubmitDiagnosticElapsedMicros(totalStart, layerSubmitDiagnosticNow()),
                                  {{"app", decoded.applicationIndex},
                                   {"connection", connectionNumber},
                                   {"variant", variantId},
                                   {"evaluation_variant", useEvaluationVariant ? 1UL : 0UL},
                                   {"prerun_us", preRunHookMicros},
                                   {"run_us", runMicros},
                                   {"has_prerun", preRunHook ? 1UL : 0UL},
                                   {"flops", bestEffortExecutionPlanFlopCount(executionPlan)}});
    }
}

std::optional<detail::ProducerCompletionEvent> CustomLayer::computeErrorOut(uint32_t connectionNumber) {
    const bool emitDiagnostics = layerSubmitDiagnosticsActive();
    const auto totalStart = emitDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
    uint64_t runMicros = 0;
    uint64_t eventMicros = 0;
    DecodedConnection decoded = decodeInputConnectionType(static_cast<int>(connectionNumber));
    if (decoded.applicationIndex >= applications.size()) {
        return std::nullopt;
    }
    StampedExecutionVariant& variant = backwardVariantForApplication(decoded.applicationIndex);
    if (variant.backwardError == nullptr) {
        if (emitDiagnostics) {
            emitLayerSubmitDiagnostic("custom_backward_error_skip",
                                      diagnosticLabel(),
                                      getId(),
                                      layerSubmitDiagnosticElapsedMicros(totalStart, layerSubmitDiagnosticNow()),
                                      {{"app", decoded.applicationIndex}, {"connection", connectionNumber}, {"reason_no_stamp", 1}});
        }
        return std::nullopt;
    }
    const auto runStart = emitDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
    runInPass(Pass::Backward, variant.backwardError);
    if (emitDiagnostics) {
        runMicros = layerSubmitDiagnosticElapsedMicros(runStart, layerSubmitDiagnosticNow());
    }
    const auto eventStart = emitDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
    ApplicationState& app = applications[decoded.applicationIndex];
    computeStream(decoded.applicationIndex).putEvent(app.backwardErrorReadyEvent);
    if (emitDiagnostics) {
        eventMicros = layerSubmitDiagnosticElapsedMicros(eventStart, layerSubmitDiagnosticNow());
        emitLayerSubmitDiagnostic("custom_backward_error_compute",
                                  diagnosticLabel(),
                                  getId(),
                                  layerSubmitDiagnosticElapsedMicros(totalStart, layerSubmitDiagnosticNow()),
                                  {{"app", decoded.applicationIndex},
                                   {"connection", connectionNumber},
                                   {"run_us", runMicros},
                                   {"put_event_us", eventMicros},
                                   {"flops", bestEffortExecutionPlanFlopCount(*variant.backwardError)}});
    }
    return detail::ProducerCompletionEvent{
        computeStream(decoded.applicationIndex).getId(), app.backwardErrorReadyEvent};
}

void CustomLayer::cleanup() {
    for (ApplicationState& app : applications) {
        for (Event& event : app.forwardInputReadyEvents) {
            event = Event();
        }
        app.backwardErrorReadyEvent = Event();
        for (auto& [variantId, variant] : app.stampedVariants) {
            (void)variantId;
            for (EmbeddingTableTraining& table : variant.embeddingTableTrainings) {
                table.lookupGradientReadyEvent = Event();
                table.doneEvent = Event();
            }
        }
    }
    fusedLossConsumersDoneEvent = Event();
    lastParameterGradientContributionApplicationThisPass.reset();
    TrainableLayer::cleanup();
}

uint64_t CustomLayer::flopCountForward() {
    return flopCountForward(0);
}

uint64_t CustomLayer::flopCountForward(uint64_t validExampleCount) {
    uint64_t flops = 0;
    for (const ApplicationState& app : applications) {
        DynamicExpressionVariantId variantId = activeTrainingVariantId;
        if (app.forwardVariantThisPass.has_value()) {
            // Training keeps the exact submitted variant alive until the pass is
            // drained by backward.
            variantId = app.forwardVariantThisPass.value();
        } else if (app.lastForwardOnlyVariantForLogicalWorkAccounting.has_value()) {
            // Validation/inference and forward-only execution reset their pass
            // state immediately after submission, so use the retained id of the
            // forward that actually ran.
            variantId = app.lastForwardOnlyVariantForLogicalWorkAccounting.value();
        }

        auto it = app.stampedVariants.find(variantId);
        if (it != app.stampedVariants.end() && it->second.forward != nullptr) {
            flops += it->second.forward->logicalFlopCount(validExampleCount);
        }
    }
    return flops;
}

uint64_t CustomLayer::flopCountBackward() {
    return flopCountBackward(0);
}

uint64_t CustomLayer::flopCountBackward(uint64_t validExampleCount) {
    uint64_t flops = 0;
    bool genericClearContributionAccounted = false;

    auto modelLogicalFlopsForGenericClear = [validExampleCount](const StampedExecutionVariant& variant) -> uint64_t {
        THOR_THROW_IF_FALSE(variant.genericSharedBackwardClear != nullptr);
        const uint64_t combinedLogicalFlops = variant.genericSharedBackwardClear->logicalFlopCount(validExampleCount);
        if (variant.fusedOptimizerLogicalFlopCount > combinedLogicalFlops) {
            throw runtime_error(
                "CustomLayer fused optimizer logical FLOPs exceed the combined shared-backward logical FLOPs.");
        }
        return combinedLogicalFlops - variant.fusedOptimizerLogicalFlopCount;
    };

    // Report the logical cost of one whole layer backward pass. Generic shared
    // ownership executes exactly one clear contribution and then accumulate
    // contributions for later applications. Optimizer/constraint work grafted
    // onto a clear plan is deliberately excluded from the model logical-work
    // boundary, so optimizer fusion cannot change the reported backward FLOPs.
    // The static estimate uses application-index order to choose which primary-
    // variant plan is the clear contribution; runtime arrival order can differ,
    // but we no longer count an accumulate plan for every app or report an
    // unreachable single-application accumulate plan.
    for (const ApplicationState& app : applications) {
        // Backward logical work must match the training variant whose forward
        // produced the retained state consumed by this pass.  A completed
        // validation/inference forward is deliberately ignored here because it
        // has no corresponding backward; before a training pass has run, the
        // currently selected training variant is the best static estimate.
        const DynamicExpressionVariantId variantId =
            app.forwardVariantThisPass.value_or(activeTrainingVariantId);
        auto it = app.stampedVariants.find(variantId);
        if (it == app.stampedVariants.end()) {
            continue;
        }
        const StampedExecutionVariant& variant = it->second;
        if (variant.nativeSharedBackward != nullptr) {
            flops += variant.nativeSharedBackward->logicalFlopCount(validExampleCount);
            continue;
        }
        if (variant.genericSharedBackwardClear != nullptr) {
            if (!genericClearContributionAccounted) {
                flops += modelLogicalFlopsForGenericClear(variant);
                genericClearContributionAccounted = true;
            } else if (variant.genericSharedBackwardAccumulate != nullptr) {
                flops += variant.genericSharedBackwardAccumulate->logicalFlopCount(validExampleCount);
            } else {
                // A second generic shared contribution without an accumulate plan
                // would also be invalid at runtime. Keep the estimator conservative
                // rather than silently dropping all of that application's work.
                flops += modelLogicalFlopsForGenericClear(variant);
            }
            continue;
        }
        if (variant.backwardError != nullptr) {
            flops += variant.backwardError->logicalFlopCount(validExampleCount);
        }
    }
    return flops;
}

uint64_t CustomLayer::logicalByteCountForward() {
    return logicalByteCountForward(0);
}

uint64_t CustomLayer::logicalByteCountForward(uint64_t validExampleCount) {
    uint64_t bytes = 0;
    for (const ApplicationState& app : applications) {
        DynamicExpressionVariantId variantId = activeTrainingVariantId;
        if (app.forwardVariantThisPass.has_value()) {
            variantId = app.forwardVariantThisPass.value();
        } else if (app.lastForwardOnlyVariantForLogicalWorkAccounting.has_value()) {
            variantId = app.lastForwardOnlyVariantForLogicalWorkAccounting.value();
        }

        auto it = app.stampedVariants.find(variantId);
        if (it == app.stampedVariants.end() || it->second.forward == nullptr) {
            continue;
        }
        const uint64_t contribution = it->second.forward->logicalByteCount(validExampleCount);
        if (contribution > std::numeric_limits<uint64_t>::max() - bytes) {
            throw runtime_error("CustomLayer forward logical byte accounting overflow.");
        }
        bytes += contribution;
    }
    return bytes;
}

uint64_t CustomLayer::logicalByteCountBackward() {
    return logicalByteCountBackward(0);
}

uint64_t CustomLayer::logicalByteCountBackward(uint64_t validExampleCount) {
    uint64_t bytes = 0;
    bool genericClearContributionAccounted = false;

    auto addBytes = [&](uint64_t contribution) {
        if (contribution > std::numeric_limits<uint64_t>::max() - bytes) {
            throw runtime_error("CustomLayer backward logical byte accounting overflow.");
        }
        bytes += contribution;
    };

    // A table's embedding backward, counted as the Embedding layer counts its own, for the valid examples' share of the
    // batch. Every term goes with the indices' leading extent, so the whole batch's count divides by it exactly.
    auto embeddingTableBytes = [validExampleCount](const EmbeddingTableTraining& training) -> uint64_t {
        const uint64_t batch = training.logicalBatchExtent;
        if (validExampleCount == 0 || batch == 0 || validExampleCount == batch) {
            return training.logicalByteCount;
        }
        if (validExampleCount > batch) {
            throw runtime_error("Logical byte accounting valid-example count exceeds stamped batch capacity.");
        }
        return training.logicalByteCount / batch * validExampleCount;
    };

    auto modelLogicalBytesForGenericClear = [validExampleCount](const StampedExecutionVariant& variant) -> uint64_t {
        THOR_THROW_IF_FALSE(variant.genericSharedBackwardClear != nullptr);
        const uint64_t combinedLogicalBytes = variant.genericSharedBackwardClear->logicalByteCount(validExampleCount);
        if (variant.fusedOptimizerLogicalByteCount > combinedLogicalBytes) {
            throw runtime_error(
                "CustomLayer fused optimizer logical bytes exceed the combined shared-backward logical bytes.");
        }
        return combinedLogicalBytes - variant.fusedOptimizerLogicalByteCount;
    };

    // Mirror flopCountBackward(): report model backward tensor movement only.
    // Optimizer/constraint reads and writes physically grafted onto the shared
    // clear plan are subtracted so enabling dense optimizer fusion cannot change
    // the logical model-work boundary.  Variant choice follows the forward that
    // owns the retained state for this pass.
    for (const ApplicationState& app : applications) {
        const DynamicExpressionVariantId variantId =
            app.forwardVariantThisPass.value_or(activeTrainingVariantId);
        auto it = app.stampedVariants.find(variantId);
        if (it == app.stampedVariants.end()) {
            continue;
        }
        const StampedExecutionVariant& variant = it->second;
        // The tables this variant trains run their embedding backward beside its plans (and alone when a table is the
        // whole backward, where no plan is stamped).
        for (const EmbeddingTableTraining& training : variant.embeddingTableTrainings) {
            addBytes(embeddingTableBytes(training));
        }
        if (variant.nativeSharedBackward != nullptr) {
            addBytes(variant.nativeSharedBackward->logicalByteCount(validExampleCount));
            continue;
        }
        if (variant.genericSharedBackwardClear != nullptr) {
            if (!genericClearContributionAccounted) {
                addBytes(modelLogicalBytesForGenericClear(variant));
                genericClearContributionAccounted = true;
            } else if (variant.genericSharedBackwardAccumulate != nullptr) {
                addBytes(variant.genericSharedBackwardAccumulate->logicalByteCount(validExampleCount));
            } else {
                addBytes(modelLogicalBytesForGenericClear(variant));
            }
            continue;
        }
        if (variant.backwardError != nullptr) {
            addBytes(variant.backwardError->logicalByteCount(validExampleCount));
        }
    }
    return bytes;
}

uint64_t CustomLayer::batchSizeForFlopEstimate() const {
    if (fixedBatchCapacity.has_value()) {
        return fixedBatchCapacity.value();
    }
    auto batchFromTensor = [](const Tensor& tensor) -> uint64_t {
        std::vector<uint64_t> dimensions = tensor.getDescriptor().getDimensions();
        if (!dimensions.empty() && dimensions[0] > 0) {
            return dimensions[0];
        }
        return 0;
    };

    for (const ApplicationState& app : applications) {
        if (app.packedRaggedPhysicalBatchCapacity.has_value()) {
            return app.packedRaggedPhysicalBatchCapacity.value();
        }
        for (const auto& nameAndTensor : app.forwardOutputsByName) {
            const uint64_t batchSize = batchFromTensor(nameAndTensor.second);
            if (batchSize > 0) {
                return batchSize;
            }
        }
        for (const auto& nameAndTensor : app.forwardInputsByName) {
            const uint64_t batchSize = batchFromTensor(nameAndTensor.second);
            if (batchSize > 0) {
                return batchSize;
            }
        }
    }
    return 1;
}

uint64_t CustomLayer::floatingPointOperationsPerExampleForward() {
    const uint64_t batchSize = batchSizeForFlopEstimate();
    return batchSize == 0 ? 0 : flopCountForward() / batchSize;
}

uint64_t CustomLayer::floatingPointOperationsPerExampleBackward() {
    const uint64_t batchSize = batchSizeForFlopEstimate();
    return batchSize == 0 ? 0 : flopCountBackward() / batchSize;
}

bool CustomLayer::hasTrainableParameterRequiringDownstreamError() {
    if (isInferenceOnly()) {
        return false;
    }

    for (const auto& parameter : parameters) {
        if (parameter != nullptr && parameter->isTrainingEnabled()) {
            return true;
        }
    }
    return false;
}

bool CustomLayer::hasConnectedUpstreamErrorOutput() const {
    for (const auto& errorOutput : errorOutputs) {
        if (errorOutput.has_value()) {
            return true;
        }
    }
    return false;
}

bool CustomLayer::isBackPropStub() {
    // isBackPropStub() answers the connection-level question: should the next
    // layer send this layer a downstream error tensor?  A first trainable layer
    // may not send an input-gradient tensor farther upstream, but it still needs
    // the downstream error tensor to compute parameter gradients.
    if (hasTrainableParameterRequiringDownstreamError()) {
        return false;
    }

    return !hasConnectedUpstreamErrorOutput();
}

}  // namespace ThorImplementation

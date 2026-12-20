#pragma once

// The helpers FusedEquation.cpp and the five files split from it share (ForwardRetention, GemmPatternRewrite,
// StageCostAccounting, LayoutResolution, FusedEquationStamp). Only those five files include this; the stage families' sources use
// FusedEquationInternal.h. The names live in fused_equation_parts so that generic ones (product, dimsToString) are not
// library-wide functions; each of the five files has `using namespace fused_equation_parts`.

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/FusedEquationInternal.h"

namespace ThorImplementation::fused_equation_parts {

// ForwardRetention.cpp: retained forward values.
std::string retainedForwardOutputName(uint32_t logical_node_index);
bool isSavedForwardBackwardInputName(const std::string& name);
bool physicalOutputsRequireLinkedForwardExecution(const PhysicalOutputs& outputs);
bool forwardStatefulOpParticipatesInRequestedVjp(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names,
    const std::optional<std::unordered_map<std::string, std::string>>& upstream_input_names_by_output);
ConditionalForwardRetentionMap normalizeConditionalForwardRetentionMap(
    ConditionalForwardRetentionMap requests);
ConditionalForwardRetentionMap conditionalRetentionChild(
    const ConditionalForwardRetentionMap& requests, uint8_t child);
[[noreturn]] void throwStandaloneBackwardRequiresForwardExecution();
[[noreturn]] void throwMissingBackwardSavedForwardInput(const std::string& name);
void appendRetainedForwardOutputs(PhysicalOutputs& outputs, const std::vector<uint32_t>& logical_node_indices);

// GemmPatternRewrite.cpp: the GEMM pattern rewrite.
bool expressionHasPotentialGemmLoweringPattern(const PhysicalExpression& expr);
void optimizeExpressionGemmPatternsInPlace(PhysicalExpression& expr,
                                           const std::unordered_map<uint32_t, RuntimeInputValue>& root_values,
                                           const PhysicalExpression* dtype_resolved_expr = nullptr,
                                           const std::unordered_set<uint32_t>* retained_forward_nodes = nullptr);
void optimizePhysicalOutputsTreeGemmPatternsInPlace(
    PhysicalOutputs& outputs,
    const PhysicalOutputs& dtype_resolved_outputs,
    const std::unordered_map<std::string, RuntimeInputValue>& values_by_name);
void optimizePhysicalOutputsTreeForTrainingBackwardInPlace(
    PhysicalOutputs& outputs,
    const PhysicalOutputs& dtype_resolved_outputs,
    const std::unordered_map<std::string, RuntimeInputValue>& values_by_name);

// StageCostAccounting.cpp: FLOPs and logical bytes.
std::vector<std::vector<uint64_t>> inferFusedStageNodeDimsForReachable(const PhysicalExpression& expr,
                                                                       const std::vector<std::vector<uint64_t>>& stage_input_dims,
                                                                       const std::unordered_set<uint32_t>& reachable_nodes);
uint64_t computeFusedStageFlops(const PhysicalExpression& expr,
                                const std::vector<std::vector<uint64_t>>& stage_input_dims,
                                const std::vector<CompiledStageOutput>& outputs,
                                const std::vector<uint32_t>& logical_node_multiplicities = {});
uint64_t bestEffortComputeLogicalStageFlops(
    const CompiledExecutionStage& stage,
    const std::vector<std::vector<uint64_t>>& stage_input_dims) noexcept;
uint64_t bestEffortComputeLogicalStageBytes(
    const CompiledExecutionStage& stage,
    const std::vector<std::vector<uint64_t>>& stage_input_dims,
    const std::vector<std::optional<DataType>>& stage_input_dtypes) noexcept;
uint64_t bestEffortComputeStageFlops(
    const CompiledExecutionStage& stage,
    const std::vector<std::vector<uint64_t>>& stage_input_dims) noexcept;
std::optional<RaggedFusedStageFlopModelSpec> bestEffortComputeRaggedFusedStageFlopModel(
    const PhysicalExpression& expr,
    const std::vector<std::vector<uint64_t>>& stage_input_dims,
    const std::vector<CompiledStageOutput>& outputs,
    const std::vector<uint32_t>& logical_node_multiplicities = {}) noexcept;
std::optional<RaggedFusedStageByteModelSpec> bestEffortComputeRaggedFusedStageLogicalByteModel(
    const PhysicalExpression& expr,
    const std::vector<std::vector<uint64_t>>& stage_input_dims,
    const std::vector<CompiledStageOutput>& outputs,
    const std::vector<uint32_t>& logical_node_multiplicities = {}) noexcept;

// LayoutResolution.cpp: broadcast, layout and aliases.
struct ResolvedBroadcastGroup {
    SpecializedBroadcastGroup specialized;
};

std::unordered_map<std::string, std::vector<uint64_t>> defaultBackwardRequestedOutputShapes(
    const std::optional<BackwardEquationConfig>& backward_config,
    const std::vector<NamedInput>& root_inputs,
    const std::unordered_map<uint32_t, RuntimeInputValue>& root_values,
    const std::unordered_map<std::string, std::vector<uint64_t>>& requested_output_shapes);
bool fusedStageRequiresBroadcastLaunch(const CompiledExecutionStage& stage,
                                       const std::vector<RuntimeInputValue>& stage_inputs,
                                       const std::unordered_map<std::string, std::vector<uint64_t>>& requested_output_shapes,
                                       bool trust_requested_output_shapes,
                                       std::vector<uint64_t>& resolved_output_dims);
std::vector<ResolvedBroadcastGroup> buildResolvedBroadcastGroups(const CompiledExecutionStage& stage,
                                                                 const std::vector<RuntimeInputValue>& stage_inputs);

// FusedEquation.cpp: runtime-input, dtype and outputs-tree helpers the other parts use.
std::vector<uint64_t> runtimeInputStridesForShapeKey(const RuntimeInputValue& value);
bool runtimeInputIsNonDenseTensorView(const RuntimeInputValue& value);
const std::optional<TensorPlacement> runtimeInputPlacementOrNull(const RuntimeInputValue& value);
void collectReachableLocalNodes(const PhysicalExpression& expr, uint32_t node_idx, std::unordered_set<uint32_t>& nodes);
std::string dimsToString(const std::vector<uint64_t>& dims);
uint64_t product(const std::vector<uint64_t>& dims);
PhysicalOutputs clonePhysicalOutputsTree(const PhysicalOutputs& outputs);
void resolvePhysicalOutputsTreeDTypesInPlace(
    PhysicalOutputs& outputs,
    const std::unordered_map<std::string, RuntimeInputValue>& values_by_name);

// FusedEquation.cpp: value aliases, runtime-input and backward-output helpers that FusedEquationStamp.cpp also uses.
bool stageInputTakesStridedSpan(const CompiledExecutionStage& stage, size_t input_idx, const StridedSpan& span);
void applyAvailableValueAliases(const std::vector<CompiledValueAlias>& aliases,
                                std::unordered_map<uint32_t, std::vector<uint64_t>>& value_dims);
void applyAvailableValueAliases(const std::vector<CompiledValueAlias>& aliases,
                                std::unordered_map<uint32_t, DataType>& value_dtypes);
void applyAvailableValueAliases(const std::vector<CompiledValueAlias>& aliases,
                                std::unordered_map<uint32_t, RuntimeInputValue>& values,
                                std::unordered_map<uint32_t, uint32_t>* producer_stage_by_value_id = nullptr);
DataType runtimeInputDType(const RuntimeInputValue& value);
RuntimeDTypeKey makeRuntimeDTypeKey(const std::vector<NamedInput>& root_inputs,
                                    const std::unordered_map<uint32_t, RuntimeInputValue>& root_values);
bool accumulatesIntoGradOutputs(const std::optional<BackwardEquationConfig>& backward_config);
std::unordered_set<std::string> backwardGradOutputNames(const std::optional<BackwardEquationConfig>& backward_config);
std::optional<DataType> preferredBackwardGradBufferDType(const BackwardEquationConfig& backward_config,
                                                         const std::string& wrt_name);
uint64_t maxNumel(const std::vector<std::vector<uint64_t>>& dims_by_output);
std::shared_ptr<CompiledEquation> selectFlatCompiledEquation(const CompiledExecutionStage& stage,
                                                             const EquationSignature& sig,
                                                             uint64_t max_numel);
std::unordered_map<std::string, Tensor> filterTensorInputsForOutputs(
    const PhysicalOutputs& outputs,
    const std::unordered_map<std::string, Tensor>& inputs);
std::unordered_map<std::string, TensorScalarBinding> filterTensorScalarInputsForOutputs(
    const PhysicalOutputs& outputs,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs);
std::unordered_map<std::string, RuntimeInputValue> runtimeInputValuesByName(
    const std::vector<NamedInput>& inputs,
    const std::unordered_map<uint32_t, RuntimeInputValue>& root_values);
// Whether a forward can retain node_idx's pre-activation: a direct Conv1D fold, or a DIRECT_CONVND whose own stage runs.
bool keepsPreactivationNode(const PhysicalExpression& expr, uint32_t node_idx);

}  // namespace ThorImplementation::fused_equation_parts

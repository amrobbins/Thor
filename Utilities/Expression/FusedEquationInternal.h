#pragma once

// FusedEquation's internal types and helpers: what its own files and the stage families' sources share. Not part of
// the library's interface.

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "Utilities/Common/PlanTemporaryArena.h"
#include "Utilities/Expression/Fp8Convolution.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/TensorOperations/Reduction/Layout/ViewSplit.h"

namespace ThorImplementation {

// FusedEquation's helpers that the stage families' sources call. The checked arithmetic, numelFromDims and
// logicalTensorBytesForShape are in StageCostAccounting.cpp, pickStageOutputPlacement in LayoutResolution.cpp, the
// rest in FusedEquation.cpp.
[[nodiscard]] uint64_t checkedMulU64(uint64_t a, uint64_t b, const char* what);
[[nodiscard]] uint64_t numelFromDims(const std::vector<uint64_t>& dims);
[[nodiscard]] Tensor runtimeInputTensor(const RuntimeInputValue& value);
[[nodiscard]] bool runtimeInputIsTensor(const RuntimeInputValue& value);
[[nodiscard]] bool runtimeInputIsTensorScalarBinding(const RuntimeInputValue& value);
[[nodiscard]] const TensorScalarBinding& runtimeInputTensorScalarBinding(const RuntimeInputValue& value);
[[nodiscard]] StridedSpan runtimeInputStridedSpan(const RuntimeInputValue& value);
[[nodiscard]] std::vector<uint64_t> runtimeInputDims(const RuntimeInputValue& value);
[[nodiscard]] TensorPlacement pickStageOutputPlacement(const std::vector<RuntimeInputValue>& stage_inputs,
                                                       const std::unordered_map<uint32_t, RuntimeInputValue>& available_values);
[[nodiscard]] uint64_t checkedAddU64(uint64_t a, uint64_t b, const char* what);
[[nodiscard]] size_t dataTypeSizeBytes(DataType dtype);
[[nodiscard]] uint64_t logicalTensorBytesForShape(const std::vector<uint64_t>& dims, DataType dtype, const char* where);
// The dims of stage.outputs[output_idx], from its input dims or its input values.
[[nodiscard]] std::vector<uint64_t> resolveOutputDimsForStageOutput(const CompiledExecutionStage& stage,
                                                                    size_t output_idx,
                                                                    const std::vector<std::vector<uint64_t>>& stage_input_dims);
[[nodiscard]] std::vector<uint64_t> resolveOutputDimsForStageOutput(const CompiledExecutionStage& stage,
                                                                    size_t output_idx,
                                                                    const std::vector<RuntimeInputValue>& stage_inputs);
void verifyRequestedOutputLayout(const std::vector<uint64_t>& outputDimensions, const std::vector<uint64_t>& expectedDimensions);
// The convolution shape rules from an expression node (FusedEquation.cpp; the node-dims inference and the
// convolution payloads both use them).
[[nodiscard]] std::vector<uint64_t> inferExpressionConvolutionOutputDims(const ExprNode& node,
                                                                         const std::vector<uint64_t>& input_dims,
                                                                         const std::vector<uint64_t>& filter_dims);
[[nodiscard]] std::vector<uint64_t> inferExpressionConvolutionBackwardDataOutputDims(const ExprNode& node,
                                                                                     const std::vector<uint64_t>& filter_dims,
                                                                                     const std::vector<uint64_t>& grad_output_dims);
[[nodiscard]] std::vector<uint64_t> inferExpressionConvolutionBackwardFilterOutputDims(const ExprNode& node,
                                                                                       const std::vector<uint64_t>& input_dims,
                                                                                       const std::vector<uint64_t>& grad_output_dims);
// Folds one parameter-fan hint into the per-parameter map (FusedEquation.cpp).
void mergeParameterFanOverride(FusedEquation::ParameterFanOverrideMap& result, const ParameterFanOverride& hint);
// The product of dims past the first: one example's elements, for a parameter's fan.
[[nodiscard]] uint64_t computeNumelPerExample(const std::vector<uint64_t>& dims);
// The reduction shape and FLOP rules, which the fused-kernel and output-copy paths also use: the axes, extent and
// FLOPs in StageCostAccounting.cpp, the rest in FusedEquation.cpp.
[[nodiscard]] std::vector<uint64_t> resolveReductionAxesForInputRank(const std::vector<uint64_t>& reduction_axes, size_t input_rank);
[[nodiscard]] bool outputDimensionsMatchIgnoringSingletons(const std::vector<uint64_t>& actual, const std::vector<uint64_t>& expected);
[[nodiscard]] uint64_t reductionExtent(const std::vector<uint64_t>& input_dims, const std::vector<uint64_t>& reduction_axes);
[[nodiscard]] uint64_t reductionSemanticFlops(ExprOp op, uint64_t output_numel, uint64_t reduce_extent);
[[nodiscard]] std::optional<ViewSplit> outputCopyReductionSplit(const CompiledReduction& reduction,
                                                                const StridedSpan& span);
// Whether the reducer runs a value-reduction stage on `span` in place, alone or as the first of two parts
// (FusedEquation.cpp; CompiledReduction::stageInputTakesStridedSpan).
[[nodiscard]] bool reductionReadsSpanInPlace(const CompiledExecutionStage& stage, const StridedSpan& span);
// The RMSNorm / LayerNorm shape rules (FusedEquation.cpp): from the feature count, an expression node, or a payload.
[[nodiscard]] std::vector<uint64_t> inferRmsNormBackwardOutputDims(const CompiledRmsNormBackward& compiled,
                                                                   const std::vector<std::vector<uint64_t>>& input_dims,
                                                                   ExprOp output_op);
[[nodiscard]] std::vector<uint64_t> inferRmsNormOutputDims(uint64_t normalized_feature_count,
                                                           const std::vector<uint64_t>& input_dims,
                                                           const std::vector<uint64_t>& scale_dims);
[[nodiscard]] std::vector<uint64_t> inferRmsNormOutputDims(const ExprNode& node,
                                                           const std::vector<uint64_t>& input_dims,
                                                           const std::vector<uint64_t>& scale_dims);
[[nodiscard]] std::vector<uint64_t> inferRmsNormOutputDims(const CompiledRmsNorm& compiled,
                                                           const std::vector<uint64_t>& input_dims,
                                                           const std::vector<uint64_t>& scale_dims);
[[nodiscard]] std::vector<uint64_t> inferLayerNormOutputDims(uint64_t normalized_feature_count,
                                                             const std::vector<uint64_t>& input_dims,
                                                             const std::vector<uint64_t>& scale_dims,
                                                             const std::vector<uint64_t>& bias_dims);
[[nodiscard]] std::vector<uint64_t> inferLayerNormOutputDims(const ExprNode& node,
                                                             const std::vector<uint64_t>& input_dims,
                                                             const std::vector<uint64_t>& scale_dims,
                                                             const std::vector<uint64_t>& bias_dims);
[[nodiscard]] std::vector<uint64_t> inferLayerNormBackwardOutputDims(const ExprNode& node,
                                                                     const std::vector<uint64_t>& x_dims,
                                                                     const std::vector<uint64_t>& scale_dims,
                                                                     const std::vector<uint64_t>& dy_dims);
[[nodiscard]] std::vector<uint64_t> inferLayerNormBackwardOutputDims(
    const CompiledLayerNormBackward& compiled,
    const std::vector<std::vector<uint64_t>>& input_dims,
    ExprOp route);
[[nodiscard]] std::vector<uint64_t> inferLayerNormOutputDims(const CompiledLayerNorm& compiled,
                                                             const std::vector<uint64_t>& input_dims,
                                                             const std::vector<uint64_t>& scale_dims,
                                                             const std::vector<uint64_t>& bias_dims);

struct RaggedFusedStageByteModelSpec {
    uint32_t offsets_input_slot = UINT32_MAX;
    uint64_t batch_size = 0;
    uint64_t max_active_values = 0;
    uint64_t bytes_per_active_value = 0;
    uint64_t fixed_bytes_when_nonempty = 0;
};

struct RaggedFusedStageFlopModelSpec {
    uint32_t offsets_input_slot = UINT32_MAX;
    uint64_t batch_size = 0;
    uint64_t max_active_values = 0;
    uint64_t flops_per_active_value = 0;
    uint64_t fixed_flops_when_nonempty = 0;
};

// What a ragged fold's planes come from: the packed GEMM X [A, k] x W [k, n], by the GEMM's output value.
struct FoldPlanesGemm {
    uint32_t filter_value_id = UINT32_MAX;  // W, the GEMM's rhs
    uint64_t input_channels = 0;            // k
    uint64_t tap_columns = 0;               // n = R * C_out
};

// What CompiledStagePayload::stageLogicalBytes counts into: one dedicated stage's logical tensor bytes.
struct StageLogicalByteTally {
    const CompiledExecutionStage& stage;
    const std::vector<std::vector<uint64_t>>& stage_input_dims;
    const std::vector<std::optional<DataType>>& stage_input_dtypes;
    uint64_t total = 0;

    void addInput(size_t input_idx);
    void addAllOutputs();
    void addAllTensorInputs();
};

// What CompiledStagePayload::addStageParameterFans reads and adds to: one stage's view of
// FusedEquation::getParameterFanOverrides.
struct StageParameterFanContext {
    const CompiledExecutionStage& stage;
    const std::vector<std::vector<uint64_t>>& stage_input_dims;
    const std::vector<std::vector<uint64_t>>& stage_output_dims;
    const std::unordered_map<uint32_t, std::string>& root_input_name_by_slot;
    // The root inputs again, also under the value ids of their dense reshapes (a cuDNN convolution reads its operands
    // through such views).
    const std::unordered_map<uint32_t, std::string>& root_input_name_through_reshapes;
    const std::unordered_set<std::string>& parameter_names;
    // The packed GEMMs seen so far, for the folds that read their output as tap planes.
    std::unordered_map<uint32_t, FoldPlanesGemm>& gemm_by_output_value;
    FusedEquation::ParameterFanOverrideMap& result;
};

// The state that stampImpl's stages share, and the helpers that read and extend it. stamp() fills it in, then stamps
// the stages; one context stamps one plan.
struct FusedEquation::StampContext {
    StampContext(const FusedEquation& equation,
                 const std::unordered_map<std::string, Tensor>& inputs,
                 const Stream& stream,
                 const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
                 const std::unordered_map<std::string, Tensor>& preallocated_outputs,
                 const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes,
                 bool allow_unlinked_backward_for_cross_plan_linking)
        : equation(equation),
          inputs(inputs),
          stream(stream),
          tensor_scalar_inputs(tensor_scalar_inputs),
          preallocated_outputs(preallocated_outputs),
          requestedOutputShapes(requestedOutputShapes),
          allow_unlinked_backward_for_cross_plan_linking(allow_unlinked_backward_for_cross_plan_linking) {}

    [[nodiscard]] StampedExecutionPlan stamp();

    // stamp()'s phases, in order. The setup: compile for the bound root values and record the value aliases; check
    // each retained pre-activation request names a direct Conv1D fold; send final outputs straight into caller storage where
    // that is safe; mark the values that share storage with anything the plan hands out (never plan temporaries).
    void compileAndBindRootValues();
    void checkRetainedForwardPreactivationRequests();
    void routeFinalOutputsToPreallocatedStorage();
    void markPersistentValues();
    // The stage loop: each compiled stage's inputs, costs and payload stamp, and the reads and writes of caller storage
    // that aliases a root input, for the anti-dependencies.
    void stampStages();
    void stampCompiledStage(const CompiledExecutionStage& stage);
    void recordStorageHazards(const CompiledExecutionStage& stage,
                              uint32_t stamped_stage_begin,
                              uint32_t stamped_stage_end,
                              const std::vector<uint64_t>& external_read_tensor_ids);
    // Whether a write into such storage had to wait for a reader; if so the stages are put back in a stable
    // topological order.
    [[nodiscard]] bool addStorageAntiDependencies();
    void reorderStagesTopologically();
    // The public outputs (copies to caller or distinct destinations, the retained forward values among them), into
    // the members below. A copy of a root input that a stage overwrites in place becomes a stage of its own, read
    // before that write (the hazard pass orders it); every other copy runs after the stages.
    void resolveFinalOutputs();
    // The retained-value checks and the plan.
    [[nodiscard]] StampedExecutionPlan finishPlan();

    // One compiled stage of each kind, from stamp()'s loop. Each takes the loop's per-stage values it uses.
    void stampFusedKernelStage(const CompiledExecutionStage& stage,
                               std::vector<RuntimeInputValue>& stageInputs,
                               std::vector<uint32_t>& dependency_stage_indices,
                               uint64_t stage_flops,
                               uint64_t logical_stage_flops,
                               uint64_t logical_stage_bytes,
                               std::optional<RaggedFusedStageFlopModelSpec>& ragged_fused_flop_model,
                               std::optional<RaggedFusedStageFlopModelSpec>& logical_ragged_fused_flop_model,
                               std::optional<RaggedFusedStageByteModelSpec>& logical_ragged_fused_byte_model);
    void stampCudaKernelStage(const CompiledExecutionStage& stage,
                              std::vector<RuntimeInputValue>& stageInputs,
                              std::vector<uint32_t>& dependency_stage_indices,
                              uint64_t stage_flops,
                              uint64_t logical_stage_bytes);
    void stampReductionStage(const CompiledExecutionStage& stage,
                             std::vector<RuntimeInputValue>& stageInputs,
                             std::vector<uint32_t>& dependency_stage_indices,
                             uint64_t stage_flops,
                             uint64_t logical_stage_bytes);
    void stampArgMinMaxStage(const CompiledExecutionStage& stage,
                             std::vector<RuntimeInputValue>& stageInputs,
                             std::vector<uint32_t>& dependency_stage_indices,
                             uint64_t stage_flops,
                             uint64_t logical_stage_bytes);
    void stampSegmentedReductionStage(const CompiledExecutionStage& stage,
                                      std::vector<RuntimeInputValue>& stageInputs,
                                      std::vector<uint32_t>& dependency_stage_indices,
                                      uint64_t stage_flops);
    void stampSegmentedBroadcastStage(const CompiledExecutionStage& stage,
                                      std::vector<RuntimeInputValue>& stageInputs,
                                      std::vector<uint32_t>& dependency_stage_indices,
                                      uint64_t stage_flops);
    void stampScanStage(const CompiledExecutionStage& stage,
                        std::vector<RuntimeInputValue>& stageInputs,
                        std::vector<uint32_t>& dependency_stage_indices,
                        uint64_t stage_flops,
                        uint64_t logical_stage_bytes);
    void stampSoftmaxStage(const CompiledExecutionStage& stage,
                           std::vector<RuntimeInputValue>& stageInputs,
                           std::vector<uint32_t>& dependency_stage_indices,
                           uint64_t stage_flops,
                           uint64_t logical_stage_bytes);
    void stampRmsNormStage(const CompiledExecutionStage& stage,
                           std::vector<RuntimeInputValue>& stageInputs,
                           std::vector<uint32_t>& dependency_stage_indices,
                           uint64_t stage_flops,
                           uint64_t logical_stage_bytes);
    void stampDirectConv1dStage(const CompiledExecutionStage& stage,
                                std::vector<RuntimeInputValue>& stageInputs,
                                std::vector<uint32_t>& dependency_stage_indices,
                                uint64_t stage_flops,
                                uint64_t logical_stage_bytes);
    void stampDirectConvNdStage(const CompiledExecutionStage& stage,
                                std::vector<RuntimeInputValue>& stageInputs,
                                std::vector<uint32_t>& dependency_stage_indices,
                                uint64_t stage_flops,
                                uint64_t logical_stage_bytes);
    void stampDirectConvNdBackwardStage(const CompiledExecutionStage& stage,
                                        std::vector<RuntimeInputValue>& stageInputs,
                                        std::vector<uint32_t>& dependency_stage_indices,
                                        uint64_t stage_flops,
                                        uint64_t logical_stage_bytes);
    void stampDirectConv1dBackwardStage(const CompiledExecutionStage& stage,
                                        std::vector<RuntimeInputValue>& stageInputs,
                                        std::vector<uint32_t>& dependency_stage_indices,
                                        uint64_t stage_flops,
                                        uint64_t logical_stage_bytes);
    void stampLayerNormStage(const CompiledExecutionStage& stage,
                             std::vector<RuntimeInputValue>& stageInputs,
                             std::vector<uint32_t>& dependency_stage_indices,
                             uint64_t stage_flops,
                             uint64_t logical_stage_bytes);
    void stampLayerNormBackwardStage(const CompiledExecutionStage& stage,
                                     std::vector<RuntimeInputValue>& stageInputs,
                                     std::vector<uint32_t>& dependency_stage_indices,
                                     uint64_t stage_flops,
                                     uint64_t logical_stage_bytes);
    void stampRmsNormBackwardStage(const CompiledExecutionStage& stage,
                                   std::vector<RuntimeInputValue>& stageInputs,
                                   std::vector<uint32_t>& dependency_stage_indices,
                                   uint64_t stage_flops,
                                   uint64_t logical_stage_bytes);
    void stampEmbeddingLookupStage(const CompiledExecutionStage& stage,
                                   std::vector<RuntimeInputValue>& stageInputs,
                                   std::vector<uint32_t>& dependency_stage_indices,
                                   uint64_t stage_flops,
                                   uint64_t logical_stage_bytes);
    void stampMatmulStage(const CompiledExecutionStage& stage,
                          std::vector<RuntimeInputValue>& stageInputs,
                          std::vector<uint32_t>& dependency_stage_indices,
                          uint64_t stage_flops,
                          uint64_t logical_stage_bytes);
    void stampInPlaceRopeStage(const CompiledExecutionStage& stage,
                               std::vector<RuntimeInputValue>& stageInputs,
                               std::vector<uint32_t>& dependency_stage_indices,
                               uint64_t stage_flops,
                               uint64_t logical_stage_bytes);
    void stampAttentionStage(const CompiledExecutionStage& stage,
                             std::vector<RuntimeInputValue>& stageInputs,
                             std::vector<uint32_t>& dependency_stage_indices,
                             uint64_t stage_flops,
                             uint64_t logical_stage_bytes);
    void stampAttentionBackwardStage(const CompiledExecutionStage& stage,
                                     std::vector<RuntimeInputValue>& stageInputs,
                                     std::vector<uint32_t>& dependency_stage_indices,
                                     uint64_t stage_flops,
                                     uint64_t logical_stage_bytes);
    void stampConvolutionStage(const CompiledExecutionStage& stage,
                               std::vector<RuntimeInputValue>& stageInputs,
                               std::vector<uint32_t>& dependency_stage_indices,
                               uint64_t stage_flops,
                               uint64_t logical_stage_bytes);
    void stampConvolutionBackwardStage(const CompiledExecutionStage& stage,
                                       std::vector<RuntimeInputValue>& stageInputs,
                                       std::vector<uint32_t>& dependency_stage_indices,
                                       uint64_t stage_flops,
                                       uint64_t logical_stage_bytes);
    // A gradient of a CONV2D that Thor's FP8 GEMMs cover (Fp8Convolution.h), as it is stamped: on whichever engine.
    struct Fp8GradientStage {
        uint32_t stage_index = 0;
        std::shared_ptr<CompiledConvolutionBackward> compiled;
        Fp8ConvolutionSpec spec;
        Fp8ConvolutionTensors tensors;
        uint32_t output_value_id = 0;
    };
    bool joinFp8Gradients(const Fp8GradientStage& gradient,
                          const std::vector<uint32_t>& dependency_stage_indices,
                          uint64_t stage_flops,
                          uint64_t logical_stage_bytes);
    void stampReduceMinMaxBackwardStage(const CompiledExecutionStage& stage,
                                        std::vector<RuntimeInputValue>& stageInputs,
                                        std::vector<uint32_t>& dependency_stage_indices,
                                        uint64_t stage_flops,
                                        uint64_t logical_stage_bytes);
    void stampScanMinMaxBackwardStage(const CompiledExecutionStage& stage,
                                      std::vector<RuntimeInputValue>& stageInputs,
                                      std::vector<uint32_t>& dependency_stage_indices,
                                      uint64_t stage_flops,
                                      uint64_t logical_stage_bytes);
    void stampTakeAlongAxisBackwardStage(const CompiledExecutionStage& stage,
                                         std::vector<RuntimeInputValue>& stageInputs,
                                         std::vector<uint32_t>& dependency_stage_indices,
                                         uint64_t stage_flops,
                                         uint64_t logical_stage_bytes);
    void stampPoolingStage(const CompiledExecutionStage& stage,
                           std::vector<RuntimeInputValue>& stageInputs,
                           std::vector<uint32_t>& dependency_stage_indices,
                           uint64_t stage_flops,
                           uint64_t logical_stage_bytes);
    void stampUpsamplingStage(const CompiledExecutionStage& stage,
                              std::vector<RuntimeInputValue>& stageInputs,
                              std::vector<uint32_t>& dependency_stage_indices,
                              uint64_t stage_flops,
                              uint64_t logical_stage_bytes);
    void stampFp8BlockStoreStage(const CompiledExecutionStage& stage,
                                 std::vector<RuntimeInputValue>& stageInputs,
                                 std::vector<uint32_t>& dependency_stage_indices,
                                 uint64_t stage_flops,
                                 uint64_t logical_stage_bytes);
    // An einsum stage, forward or backward (EinsumStage.cpp).
    void stampEinsumStage(const CompiledExecutionStage& stage,
                          std::vector<RuntimeInputValue>& stageInputs,
                          std::vector<uint32_t>& dependency_stage_indices,
                          uint64_t stage_flops,
                          uint64_t logical_stage_bytes);

    // What fusing the stage's kernels with other stages' takes (PlanFusion.h), from its inputs, taken before it is stamped,
    // and its outputs, once it is. Null where one is not a dense tensor of the GPU.
    std::shared_ptr<const StageFusionOffer> fusionOfferOf(const CompiledExecutionStage& stage,
                                                          const std::vector<Tensor>& stage_inputs,  // whole tensors
                                                          std::vector<StageFusionOffer::Number> numbers,
                                                          std::shared_ptr<const StampedStage> stamped) const;
    // StageFusionOffer::only_reader.
    const CompiledExecutionStage* onlyReaderOf(const CompiledExecutionStage& stage) const;

    // stampImpl's arguments.
    const FusedEquation& equation;
    const std::unordered_map<std::string, Tensor>& inputs;
    const Stream& stream;
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs;
    const std::unordered_map<std::string, Tensor>& preallocated_outputs;
    const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes;
    const bool allow_unlinked_backward_for_cross_plan_linking;

    // What the stages share. stamp() sets it up before the first stage.
    std::unordered_map<std::string, std::vector<uint64_t>> effectiveRequestedOutputShapes;
    std::shared_ptr<CompiledOutputs> compiled_outputs;
    std::unordered_map<uint32_t, RuntimeInputValue> values;
    std::unordered_map<std::string, Tensor> preallocated_final_outputs_by_name;
    std::unordered_map<uint32_t, CompiledValueAlias> alias_by_value_id;
    std::unordered_map<uint32_t, Tensor> retained_forward_preactivation_values;
    std::unordered_map<uint32_t, Tensor> direct_preallocated_final_by_value_id;
    std::unordered_map<uint32_t, Tensor> preallocated_outputs_by_source_value_id;
    ScopedPlanTemporaries* plan_temporaries = nullptr;
    std::shared_ptr<PlanTemporaryArena> plan_temporary_arena;
    std::vector<uint64_t> may_write_over;  // ids of inputs (ScopedPlanTemporaries::mayWriteOver)
    // THOR_RAGGED_POISON_TAILS (RaggedTailPoison.h): what the plan fills before each run (setPoisonedBeforeRun).
    std::vector<Tensor> poisoned_before_run;
    std::vector<PoisonedRaggedTail> poisoned_tails_before_run;  // THOR_RAGGED_POISON_TAILS=2
    std::unordered_set<uint32_t> persistent_value_ids;
    std::vector<StampedExecutionStage> stampedStages;
    std::unordered_map<uint32_t, uint32_t> producer_stage_by_value_id;
    // resolveFinalOutputs' results, for finishPlan.
    std::vector<StampedOutputMaterialization> output_materializations;
    std::unordered_map<uint32_t, Tensor> resolved_retained_forward_values;
    std::unordered_map<std::string, Tensor> final_outputs_by_name;
    std::vector<std::vector<uint64_t>> external_read_tensor_ids_by_stage;
    std::vector<std::vector<uint64_t>> preallocated_write_tensor_ids_by_stage;
    std::unordered_set<uint64_t> aliased_preallocated_tensor_ids;

    std::optional<Fp8GradientStage> last_fp8_gradient;  // the last one stamped (joinFp8Gradients)

    // The plain quantizations stamped so far (stampFp8BlockStoreStage: a store of a matrix as it is, computing nothing):
    // the matrix read and the routes written. A later store of the same value, or of the same storage where both read
    // inputs of the plan (two of an expression's inputs bound to one tensor: self-attention's query, key and value),
    // takes the earlier one's routes and runs no kernel.
    struct StampedFp8BlockQuantization {
        uint32_t value_id = 0;
        bool reads_plan_input = false;
        Tensor matrix;
        std::optional<DataType> along_rows;
        std::optional<DataType> along_columns;
        std::map<ExprOp, Tensor> routes;
        uint32_t stage_index = 0;
    };
    std::vector<StampedFp8BlockQuantization> stamped_fp8_block_quantizations;

    // A span value that a consumer of dense storage reads (every consumer but fused kernels, plain MATMUL operands and
    // reductions) is copied once into a dense tensor of its own, which all such consumers then read; the layers are
    // not taught strides. A span that is its whole source in the source's dense layout is the source, reshaped: no copy.
    struct DenseValue {
        Tensor tensor;
        // The stage a consumer depends on for it: the copy, else the value's producer (none for a root input).
        std::optional<uint32_t> stage_index;
    };
    std::unordered_map<uint32_t, DenseValue> dense_copy_by_value_id;
    std::unordered_map<uint32_t, std::shared_ptr<AttentionForwardState>> attention_forward_state_by_stage_idx;

    // A ragged attention's dense side has no row partition input; its stage builds the uniform one, [0, S, 2S, ... B*S],
    // on the dense tensor's device, with host state published. One per device, dtype, B and S, so an attention backward
    // reads the very partition its forward did, as it must to use the forward's retained state.
    std::map<std::tuple<int32_t, DataType, uint64_t, uint64_t>, Tensor> stage_built_attention_row_partitions;
    Tensor stageBuiltAttentionRowPartition(const Tensor& dense_side, AttentionTensorLayout layout, DataType offsets_dtype);
    // A ragged attention stage's q and kv row partitions: its partition inputs, read from stage_inputs at `next`, and
    // stage-built ones for a dense side.
    std::pair<Tensor, Tensor> attentionRowPartitions(const std::vector<RuntimeInputValue>& stage_inputs,
                                                     size_t& next,
                                                     bool query_partition_is_input,
                                                     bool key_value_partition_is_input,
                                                     const Tensor& q,
                                                     const Tensor& k,
                                                     AttentionTensorLayout q_layout,
                                                     AttentionTensorLayout k_layout);

    struct PackedTailSanitizationBinding {
        uint64_t tensor_id = 0;
        uint64_t total_num_elements = 0;
        uint64_t offsets_tensor_id = 0;
        uint64_t offsets_total_num_elements = 0;
        uint64_t producer_generation = 0;
        uint64_t ragged_batch_size = 0;
        uint64_t packed_row_capacity = 0;
        uint32_t stage_index = 0;
    };
    std::vector<PackedTailSanitizationBinding> packed_tail_sanitizations;

    [[nodiscard]] std::optional<uint32_t> ultimateAliasSourceValueId(uint32_t value_id) const;

    [[nodiscard]] std::optional<Tensor> preallocatedDestinationForStageOutput(const CompiledStageOutput& stage_output) const;
    [[nodiscard]] bool valueIsHandedOut(uint32_t value_id) const;

    [[nodiscard]] std::optional<Tensor> preallocatedForStageOutput(const CompiledStageOutput& stage_output,
                                                                   const std::vector<uint64_t>& output_dims) const;

    [[nodiscard]] std::optional<Tensor> planTemporaryForStageOutput(const CompiledStageOutput& stage_output,
                                                                    DataType dtype,
                                                                    const std::vector<uint64_t>& output_dims,
                                                                    const TensorPlacement& output_placement);

    // The input of a pointwise stage in whose memory its output, a temporary, can be: one that the plan may write over
    // (ScopedPlanTemporaries::mayWriteOver) and that this stage alone reads, each element where it writes the same one. Only
    // where kernels are fused: such a stage can join kernels that run before the plan (StageFusionOffer::writes_plan_temporary).
    [[nodiscard]] std::optional<Tensor> inputToWriteOver(const CompiledExecutionStage& stage,
                                                         const CompiledEquation& compiled,
                                                         size_t output_idx,
                                                         const std::vector<RuntimeInputValue>& stage_inputs,
                                                         const std::vector<std::vector<uint64_t>>& output_dims,
                                                         const TensorPlacement& output_placement) const;

    // A packed-row stage writes only the rows of its selected bucket, so its output is a plan temporary only when
    // everything that reads it reads the active rows alone: it is the values of ragged direct Conv1D stages (a fold
    // reads its tap planes so) and of nothing else, and no view of it exists.
    [[nodiscard]] bool readByActiveRowsAlone(uint32_t value_id) const;

    // The other way round: a value whose producer writes its active rows and nothing past them (a fold's plane
    // gradient) is a plan temporary when everything that reads it, directly or through a view, is a matmul stage that
    // takes it as packed rows. Such a stage zeroes the rows between the active ones and its bucket (SanitizePackedTail)
    // and reads none past the bucket.
    [[nodiscard]] bool readByPackedRowMatmulsAlone(uint32_t value_id) const;

    [[nodiscard]] static std::optional<uint64_t> runtimeInputTensorId(const RuntimeInputValue& value);

    // Whether value_id's producer may write it straight into `destination`, caller storage that is also a root input
    // (an optimizer's state: the new momentum into the momentum tensor). Only where nothing can see the old contents
    // overwritten too early: the producer is a flat fused kernel of pointwise ops alone (each element it writes is
    // computed from the elements at the same position, read by the same thread first); no alias or output reads the
    // root input the destination holds, and a stage that reads it does not wait for the producer (the storage-hazard
    // pass orders the write after it).
    [[nodiscard]] bool producerMayUpdateRootInputInPlace(uint32_t value_id, const Tensor& destination) const;

    static void appendUniqueTensorId(std::vector<uint64_t>& tensor_ids, uint64_t tensor_id);

    DenseValue denseTensorForValue(uint32_t value_id);

    [[nodiscard]] bool stageDependsOn(const std::vector<uint32_t>& direct_dependencies, uint32_t candidate_stage_idx) const;

    void ensurePackedValue(uint32_t value_id);

    uint32_t ensurePackedTailSanitized(uint32_t value_id,
                                       uint32_t offsets_value_id,
                                       const Tensor& tensor,
                                       const Tensor& offsets,
                                       uint64_t ragged_batch_size,
                                       uint64_t packed_row_capacity,
                                       std::vector<uint32_t>& consumer_dependencies);
};

// One compiled stage's turn in StampContext::stamp()'s loop: the context and the loop's per-stage values. The stage's
// payload stamps it (CompiledStagePayload::stampStage), passing the values its kind uses to its family's
// StampContext::stamp…Stage; only the fused kernel uses the input dims and the logical FLOPs.
struct StageStampRequest {
    FusedEquation::StampContext& context;
    const CompiledExecutionStage& stage;
    std::vector<RuntimeInputValue>& stage_inputs;
    std::vector<uint32_t>& dependency_stage_indices;
    const std::vector<std::vector<uint64_t>>& stage_input_dims;
    uint64_t stage_flops;
    uint64_t logical_stage_flops;
    uint64_t logical_stage_bytes;
};

}  // namespace ThorImplementation

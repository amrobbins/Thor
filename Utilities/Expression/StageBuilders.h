#pragma once

// The stage builders: each turns a stage-boundary node, or a fusable region, into one PhysicalExecutionStage with its
// local expression, input value ids and outputs. ExecutionPlanner.cpp decides which builder runs for which node, and in
// what order; StageBuilders.cpp holds the builders, the fusable-region and transpose-boundary walks, and stage-local
// common-subexpression elimination.

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "Utilities/Expression/EquationCompiler.h"

namespace ThorImplementation {

struct DirectRaggedRuntimeExtent {
    uint32_t values_node = UINT32_MAX;
    uint32_t offsets_node = UINT32_MAX;
    uint32_t offsets_input_slot = UINT32_MAX;
    RaggedRuntimeExtentSource source = RaggedRuntimeExtentSource::DEVICE_OFFSETS;
    uint64_t batch_size = 0;
    uint64_t max_active_values = 0;
    uint64_t elements_per_value = 0;
};

struct RequestedStageOutput {
    std::string name;
    uint32_t old_root_idx;
    uint32_t value_id;
    MaterializedTensorLayout materialized_layout = MaterializedTensorLayout::RowMajor;
    bool transposed_vector_as_row = false;  // CompiledStageOutput::transposed_vector_as_row
};

std::optional<uint32_t> directInputSlot(const PhysicalExpression& expr, uint32_t node_idx);

std::optional<DirectRaggedRuntimeExtent> directRaggedRuntimeExtent(const PhysicalExpression& expr, uint32_t node_idx);

// Whether the boundary stage of `op` reads its operand of kind `kind`, when that operand is a ragged runtime extent
// marker, through the marker (its values, at the marker's partition: directRaggedRuntimeExtent) rather than as a value
// of its own. The stage builders below that call directRaggedRuntimeExtent on an operand are the ones listed; the
// planner asks this to emit the values the stage will read.
inline bool stageReadsRaggedOperandThroughExtent(ExprOp op, LogicalDependencyKind kind) {
    switch (kind) {
        case LogicalDependencyKind::Lhs:
            // x of a packed RMSNorm / LayerNorm backward (buildRmsNormBackwardStage, buildLayerNormBackwardStage bind
            // the marker's values and offsets; emitting the marker itself made a kernel nothing reads).
            // The matrix of a packed-row GEMM's FP8 copy (buildFp8BlockStoreStage binds its values and offsets).
            return isMatmulOp(op) || isRmsNormOp(op) || isLayerNormOp(op) || isRmsNormBackwardOp(op) ||
                   isLayerNormBackwardOp(op) || isDirectConv1dForwardOp(op) || isDirectConv1dBackwardOp(op) ||
                   op == ExprOp::SOFTMAX || isFp8BlockRouteOp(op);
        case LogicalDependencyKind::Rhs:
            return isMatmulOp(op);
        case LogicalDependencyKind::Aux:
            // dY of a direct convolution's backward.
            return isDirectConv1dBackwardOp(op) || isDirectConvNdBackwardOp(op);
        default:
            return false;
    }
}

// The node an attention stage reads for q, k, v or dO: through a direct extent marker (of the same dtype) to its values.
// cuDNN reads a ragged side's active tokens through its row partition, so the marker would only bound the launch of the
// stage computing the values, and a fused stage can't carry a marker beside index-aware work such as a q/k RoPE.
uint32_t attentionOperandSourceNode(const PhysicalExpression& expr, uint32_t node_idx);

uint32_t peelExplicitTransposeChain(const PhysicalExpression& expr, uint32_t node_idx, bool& transpose_toggled);

bool inputRequiresMaterialization(const ExprNode& node);

// The strided view a reshape reads (through squeezes and unsqueezes) where the view is not dense: a permutation of its source, say.
// UINT32_MAX for any other reshape. No strides describe such a reshape, so it is no storage alias: the kernel that computes it
// reads the view's source through the view's index, and the view is part of that kernel.
uint32_t viewReadByReshape(const PhysicalExpression& expr, uint32_t reshape_idx);

void collectFusableRegionStoppingAt(const PhysicalExpression& expr,
                                    uint32_t root_idx,
                                    const std::unordered_set<uint32_t>& forced_boundary_nodes,
                                    std::unordered_set<uint32_t>& region_nodes,
                                    bool allow_internal_strided_view = false);

void collectFusableRegion(const PhysicalExpression& expr, uint32_t root_idx, std::unordered_set<uint32_t>& region_nodes);

// The logical TRANSPOSE nodes reachable from root_idx through lhs / rhs / aux, in depth-first preorder.
std::vector<uint32_t> collectReachableLogicalTransposeNodes(const PhysicalExpression& expr, uint32_t root_idx);

// Whether a logical TRANSPOSE is reachable from root_idx through lhs / rhs / aux. Like the collector above, it does not
// descend through a custom kernel's outputs (CUDA_KERNEL_OUTPUT); a fused stage's local expression holds none.
bool subgraphContainsLogicalTranspose(const PhysicalExpression& expr, uint32_t root_idx);

std::unordered_set<uint32_t> collectUnsupportedLogicalTransposeBoundaries(const PhysicalExpression& expr, uint32_t root_idx);

// A fused region grows along fusable operands (isFusableOperandKind) and a fused kernel reads only those. A node of a
// region that carries another operand (only stage-boundary ops have them) throws, naming it: a copy that kept such a
// reference would keep the whole expression's node index inside the stage.
void requireFusedStageOperandKind(const ExprNode& node, LogicalDependencyKind kind);

void collectBoundaryDependencies(const PhysicalExpression& expr,
                                 const std::unordered_set<uint32_t>& region_nodes,
                                 std::unordered_set<uint32_t>& boundary_nodes);

PhysicalExecutionStage buildFusedStage(const PhysicalExpression& expr,
                                       const std::unordered_set<uint32_t>& region_nodes,
                                       const std::vector<RequestedStageOutput>& requested_outputs,
                                       const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

PhysicalExecutionStage buildCudaKernelStage(const PhysicalExpression& expr,
                                            const std::vector<RequestedStageOutput>& requested_outputs,
                                            const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

PhysicalExecutionStage buildReductionStage(const PhysicalExpression& expr,
                                           uint32_t node_idx,
                                           uint32_t output_value_id,
                                           const std::string& output_name,
                                           const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

uint32_t findPairedScanNode(const PhysicalExpression& expr, uint32_t node_idx);

PhysicalExecutionStage buildSegmentedReductionStage(const PhysicalExpression& expr,
                                                              uint32_t node_idx,
                                                              uint32_t output_value_id,
                                                              const std::string& output_name,
                                                              const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

PhysicalExecutionStage buildSegmentedBroadcastStage(const PhysicalExpression& expr,
                                                            uint32_t node_idx,
                                                            uint32_t output_value_id,
                                                            const std::string& output_name,
                                                            const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

PhysicalExecutionStage buildScanStage(const PhysicalExpression& expr,
                                            const std::vector<RequestedStageOutput>& requested_outputs,
                                            const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

PhysicalExecutionStage buildScanStage(const PhysicalExpression& expr,
                                            uint32_t node_idx,
                                            uint32_t output_value_id,
                                            const std::string& output_name,
                                            const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

PhysicalExecutionStage buildSoftmaxStage(const PhysicalExpression& expr,
                                         uint32_t node_idx,
                                         uint32_t output_value_id,
                                         const std::string& output_name,
                                         const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

PhysicalExecutionStage buildRmsNormStage(const PhysicalExpression& expr,
                                         uint32_t node_idx,
                                         uint32_t output_value_id,
                                         const std::string& output_name,
                                         const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

PhysicalExecutionStage buildLayerNormStage(
    const PhysicalExpression& expr,
    uint32_t node_idx,
    uint32_t output_value_id,
    const std::string& output_name,
    const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

// One DIRECT_CONVND node as a stage. Local inputs: x (0), the filter (1), and the bias when it is a tensor (2); a
// constant bias stays a local SCALAR_FP.
PhysicalExecutionStage buildDirectConvNdStage(const PhysicalExpression& expr,
                                              uint32_t node_idx,
                                              uint32_t output_value_id,
                                              const std::string& output_name,
                                              const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);
// One DIRECT_CONVND_BACKWARD_* route as a stage. Local inputs: x (0), the filter (1), dY (2), the bias when it is a
// tensor (3), and last the forward's result where the route has it (its beta_node); a constant bias stays a local
// SCALAR_FP.
PhysicalExecutionStage buildDirectConvNdBackwardStage(const PhysicalExpression& expr,
                                                      uint32_t node_idx,
                                                      uint32_t output_value_id,
                                                      const std::string& output_name,
                                                      const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);
PhysicalExecutionStage buildDirectConv1dStage(const PhysicalExpression& expr,
                                              uint32_t node_idx,
                                              uint32_t output_value_id,
                                              const std::string& output_name,
                                              const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

PhysicalExecutionStage buildDirectConv1dBackwardStage(const PhysicalExpression& expr,
                                                      uint32_t node_idx,
                                                      uint32_t output_value_id,
                                                      const std::string& output_name,
                                                      const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

bool canBuildEmbeddingRootFusedStage(const PhysicalExpression& expr, uint32_t root_idx, uint32_t& embedding_node_idx);

PhysicalExecutionStage buildEmbeddingRootFusedStage(const PhysicalExpression& expr,
                                                          uint32_t root_idx,
                                                          uint32_t output_value_id,
                                                          const std::string& output_name,
                                                          const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

// An EINSUM or EINSUM_BACKWARD node's stage: an INPUT per operand of its operand list, in order, and the node.
PhysicalExecutionStage buildEinsumStage(const PhysicalExpression& expr,
                                        uint32_t node_idx,
                                        uint32_t output_value_id,
                                        const std::string& output_name,
                                        const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

PhysicalExecutionStage buildEmbeddingLookupStage(const PhysicalExpression& expr,
                                                 uint32_t node_idx,
                                                 uint32_t output_value_id,
                                                 const std::string& output_name,
                                                 const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

PhysicalExecutionStage buildTakeAlongAxisBackwardStage(const PhysicalExpression& expr,
                                                       uint32_t node_idx,
                                                       uint32_t output_value_id,
                                                       const std::string& output_name,
                                                       const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

// A POOL's stage, or a POOL_BACKWARD's: its input, and for a maximum's backward what locates its maxima (its alpha).
PhysicalExecutionStage buildPoolingStage(const PhysicalExpression& expr,
                                         uint32_t node_idx,
                                         uint32_t output_value_id,
                                         const std::string& output_name,
                                         const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

// An UPSAMPLE's stage, or an UPSAMPLE_BACKWARD's: its input.
PhysicalExecutionStage buildUpsamplingStage(const PhysicalExpression& expr,
                                            uint32_t node_idx,
                                            uint32_t output_value_id,
                                            const std::string& output_name,
                                            const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

PhysicalExecutionStage buildFp8BlockStoreStage(const PhysicalExpression& expr,
                                               uint32_t node_idx,
                                               uint32_t output_value_id,
                                               const std::string& output_name,
                                               const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

// A stage that stores parent's value (an input or an already materialized value) transposed: the tiled transposed
// materializer over a lone input. transposed_vector_as_row: CompiledStageOutput's.
PhysicalExecutionStage buildInputTransposedMaterializationStage(const PhysicalExpression& expr,
                                                                uint32_t parent_idx,
                                                                uint32_t output_value_id,
                                                                const std::string& output_name,
                                                                const std::unordered_map<uint32_t, uint32_t>& node_output_value_id,
                                                                bool transposed_vector_as_row);

PhysicalExecutionStage buildMatmulStage(const PhysicalExpression& expr,
                                        uint32_t node_idx,
                                        uint32_t output_value_id,
                                        const std::string& output_name,
                                        const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

PhysicalExecutionStage buildAttentionStage(const PhysicalExpression& expr,
                                           uint32_t node_idx,
                                           uint32_t output_value_id,
                                           const std::string& output_name,
                                           const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

PhysicalExecutionStage buildRmsNormBackwardStage(
    const PhysicalExpression& expr,
    uint32_t node_idx,
    uint32_t output_value_id,
    const std::string& output_name,
    const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

PhysicalExecutionStage buildLayerNormBackwardStage(
    const PhysicalExpression& expr,
    uint32_t node_idx,
    uint32_t output_value_id,
    const std::string& output_name,
    const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

PhysicalExecutionStage buildAttentionBackwardStage(const PhysicalExpression& expr,
                                                   uint32_t node_idx,
                                                   uint32_t output_value_id,
                                                   const std::string& output_name,
                                                   const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

PhysicalExecutionStage buildConvolutionStage(const PhysicalExpression& expr,
                                             uint32_t node_idx,
                                             uint32_t output_value_id,
                                             const std::string& output_name,
                                             const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

PhysicalExecutionStage buildConvolutionBackwardStage(const PhysicalExpression& expr,
                                                     uint32_t node_idx,
                                                     uint32_t output_value_id,
                                                     const std::string& output_name,
                                                     const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

PhysicalExecutionStage buildReduceMinMaxBackwardStage(const PhysicalExpression& expr,
                                                      uint32_t node_idx,
                                                      uint32_t output_value_id,
                                                      const std::string& output_name,
                                                      const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

PhysicalExecutionStage buildScanMinMaxBackwardStage(const PhysicalExpression& expr,
                                                    uint32_t node_idx,
                                                    uint32_t output_value_id,
                                                    const std::string& output_name,
                                                    const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

}  // namespace ThorImplementation

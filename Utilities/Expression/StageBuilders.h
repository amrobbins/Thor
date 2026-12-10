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
};

struct PendingMatmulBgradOutput {
    uint32_t reduce_node_idx = UINT32_MAX;
    uint32_t value_id = UINT32_MAX;
    std::string name;
};

std::optional<uint32_t> directInputSlot(const PhysicalExpression& expr, uint32_t node_idx);

std::optional<DirectRaggedRuntimeExtent> directRaggedRuntimeExtent(const PhysicalExpression& expr, uint32_t node_idx);

uint32_t peelExplicitTransposeChain(const PhysicalExpression& expr, uint32_t node_idx, bool& transpose_toggled);

bool inputRequiresMaterialization(const ExprNode& node);

void collectFusableRegionStoppingAt(const PhysicalExpression& expr,
                                    uint32_t root_idx,
                                    const std::unordered_set<uint32_t>& forced_boundary_nodes,
                                    std::unordered_set<uint32_t>& region_nodes,
                                    bool allow_internal_strided_view = false);

void collectFusableRegion(const PhysicalExpression& expr, uint32_t root_idx, std::unordered_set<uint32_t>& region_nodes);

void collectReachableLogicalTransposeNodes(const PhysicalExpression& expr,
                                           uint32_t root_idx,
                                           std::unordered_set<uint32_t>& visited,
                                           std::vector<uint32_t>& transpose_nodes);

std::vector<uint32_t> collectReachableLogicalTransposeNodes(const PhysicalExpression& expr, uint32_t root_idx);

std::unordered_set<uint32_t> collectUnsupportedLogicalTransposeBoundaries(const PhysicalExpression& expr, uint32_t root_idx);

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

PhysicalExecutionStage buildInputTransposedMaterializationStage(const PhysicalExpression& expr,
                                                                uint32_t parent_idx,
                                                                uint32_t output_value_id,
                                                                const std::string& output_name,
                                                                const std::unordered_map<uint32_t, uint32_t>& node_output_value_id);

PhysicalExecutionStage buildMatmulStage(const PhysicalExpression& expr,
                                        uint32_t node_idx,
                                        uint32_t output_value_id,
                                        const std::string& output_name,
                                        const std::unordered_map<uint32_t, uint32_t>& node_output_value_id,
                                        const std::vector<PendingMatmulBgradOutput>& bgrad_outputs = {});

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

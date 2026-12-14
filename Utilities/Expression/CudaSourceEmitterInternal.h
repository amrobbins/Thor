#pragma once

// What the CUDA source emitter's files share. CudaSourceEmitter.cpp holds the kernel skeletons and the public entry
// points; CudaSourceEmitterCommon.cpp the utilities; CudaSourceEmitterSelection.cpp which kernel form a stage gets (the
// fast-path gate side); CudaSourceEmitterNodes.cpp node emission (scalar and index-aware); CudaSourceEmitterLanes.cpp the
// vector2, float2 and FP8 lane forms. A function used by one file only stays static there.

#include "Utilities/Expression/CudaSourceEmitter.h"
#include "Utilities/Expression/EquationCompiler.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ThorImplementation {

// ---------------------------------------------------------------------------
// Packet load/store stages shared by the wide (multi-scalar-per-thread) emitters.
//
// A packet kernel owns `lanes` consecutive scalars per tensor per thread. The
// fast path moves each tensor's packet with one naturally aligned vector access.
// Runtime tensors can be storage aliases whose base address is element aligned
// but not packet aligned, and a packet can extend past the end of a view (the
// allocation's terminal padding covers the end of an allocation, not the end of
// a view). So every packet kernel emits:
//
//   load stage:    vector load when (full packet && aligned), otherwise masked
//                  scalar loads into the same packet register
//   compute stage: emitted exactly once, reading lanes from the packet registers
//   store stage:   vector store when (full packet && aligned), otherwise masked
//                  scalar stores
//
// `packets_aligned` is grid-uniform (it depends only on the base pointers), and
// `full_packet` is false only for the final packet, so the fallback never
// diverges a warp on the ordinary dense path and the expression body is never
// duplicated.
//
// Fused elementwise / broadcast kernel pointers are deliberately NOT __restrict__.
// Caller-provided outputs may alias root inputs: optimizers update weights and
// state in place (see the write-after-read handling in FusedEquation stamping).
// With __restrict__ the compiler may re-load a const input after the store to the
// aliased output (or keep it in the read-only path), reading the updated value.
// Same-index aliasing is otherwise race free because each element is read and
// written by one thread, loads first.
struct PacketTensorAccess {
    std::string chunk_var;     // e.g. in0_chunk
    std::string chunk_type;    // float4 / unsigned long long / unsigned int
    std::string scalar_type;   // storage scalar type of one lane
    std::string pointer_expr;  // e.g. in0 (scalar-typed kernel argument)
    std::string base_expr;     // scalar index of lane 0, e.g. scalar_base or in0_offset_base
};

struct RaggedValuewiseExtentEmissionSpec {
    uint32_t partition_input_slot = UINT32_MAX;
    uint32_t partition_node_idx = UINT32_MAX;
    DataType partition_dtype = DataType::UINT32;
    RaggedRuntimeExtentSource source = RaggedRuntimeExtentSource::DEVICE_OFFSETS;
    uint64_t batch_size = 0;
    uint64_t max_active_values = 0;
    uint64_t elements_per_value = 1;
};

struct TiledLogicalTransposeFrontierValue {
    std::string value_expr;
    DataType dtype;
};

struct TiledLogicalTransposeFrontierVectorValue {
    std::string value_expr;
    DataType scalar_dtype;
};

struct TiledLogicalTransposeDenseInputLoad {
    uint32_t input_slot = UINT32_MAX;
    DataType input_dtype = DataType::FP32;
};

// FP8 lanes in the wide-scalar packet kernels convert two lanes per instruction.
// On sm89+ cvt.rn.f16x2.e4m3x2 / e5m2x2 decodes and cvt.rn.satfinite.e4m3x2.f32 /
// e5m2x2 encodes a pair; the per-lane form spends a full conversion on each value
// plus a byte extract/insert. Decoded inputs are exact FP32 values, so the
// per-lane body reads them as FP32 (INPUT nodes retyped in a copy of the
// expression) and every consumer cast produces the same value as before.
// Encoding a pair is the same rounding as encoding each lane (sm80 emulates both
// the same way).
struct Fp8LanePairing {
    PhysicalExpression lane_expr;
    std::unordered_set<uint32_t> decoded_slots;
    std::unordered_set<uint32_t> half_decoded_slots;  // decoded to half2: every consumer computes in FP16
    std::vector<bool> paired_outputs;          // indexed by stage output index
    std::vector<uint32_t> paired_value_nodes;  // node whose FP32 value is encoded, per paired output

    [[nodiscard]] bool active() const {
        return !decoded_slots.empty() || std::find(paired_outputs.begin(), paired_outputs.end(), true) != paired_outputs.end();
    }
};

// CudaSourceEmitterCommon.cpp
std::string emitScalarFpLiteral(double x);
bool isPowerOfTwo(uint64_t x);
uint32_t log2Exact(uint64_t x);
bool fitsInUInt32(uint64_t x);
std::string emittedIndexType(bool use_uint32_index_math);
std::string emitFlatThreadIndexExpr(bool use_uint32_index_math);
std::string emitChunkLaneSelectExpr(const std::string& chunk_data_expr, const std::string& lane_var, uint32_t lane_count);
std::string emitChunkLaneReadExpr(const std::string& chunk_expr,
                                  const std::string& chunk_type,
                                  DataType scalar_dtype,
                                  const std::string& lane_expr,
                                  const std::string& chunk_data_expr = "",
                                  uint32_t lane_count = 0);
std::string emitChunkLaneWriteStmt(const std::string& chunk_expr,
                                   const std::string& chunk_type,
                                   DataType scalar_dtype,
                                   uint32_t lane,
                                   const std::string& value_expr,
                                   const std::string& indent,
                                   const std::string& chunk_data_expr = "");
void emitPackedTransposeTileLaneGather(std::ostringstream& ss, const std::string& output_type);
std::string emitUnsignedLiteral(uint64_t value, bool use_uint32_index_math);
std::string emitPacketAlignmentPredicate(const std::vector<std::pair<std::string, uint64_t>>& pointers_and_bytes);
void emitPacketLoadStage(std::ostringstream& ss,
                         const std::string& indent,
                         const std::vector<PacketTensorAccess>& inputs,
                         uint32_t lanes,
                         const std::string& vector_predicate,
                         const std::function<std::string(uint32_t)>& lane_valid_expr);
void emitPacketStoreStage(std::ostringstream& ss,
                          const std::string& indent,
                          const std::vector<PacketTensorAccess>& outputs,
                          uint32_t lanes,
                          const std::string& vector_predicate,
                          const std::function<std::string(uint32_t)>& lane_valid_expr);
bool groupSupportsUInt32IndexMath(const SpecializedBroadcastGroup& group);
bool groupsSupportUInt32IndexMath(const std::vector<SpecializedBroadcastGroup>& groups);
void emitSpecializedBroadcastOffsetMath(std::ostringstream& ss,
                                        const SpecializedBroadcastGroup& group,
                                        const std::vector<size_t>& used_input_indices,
                                        const std::string& idx_expr,
                                        const std::string& offset_suffix,
                                        const std::string& indent,
                                        bool use_uint32_index_math);
void collectRequiredNodes(const PhysicalExpression& expr, uint32_t node_idx, std::unordered_set<uint32_t>& required);
void collectRequiredNodesExcludingIndexAwareChildren(const PhysicalExpression& expr,
                                                     uint32_t node_idx,
                                                     std::unordered_set<uint32_t>& required);
std::vector<uint32_t> orderedRequiredNodesForGroup(const CompiledExecutionStage& stage,
                                                   const std::vector<uint32_t>& output_indices);
DataType requireNodeOutputDType(const ExprNode& node);
DataType requireNodeInputTensorDType(const ExprNode& node);
DataType requireNodeComputeDType(const ExprNode& node);
std::string scalarStorageType(DataType dtype);
uint32_t scalarStorageTypeSizeBytes(DataType dtype);
uint32_t transposePackScalars(DataType dtype);
void emitSharedTransposeWordHelpers(std::ostringstream& ss);
void emitSharedTransposeTileDeclaration(std::ostringstream& ss, const std::string& columns_expr = "TILE_DIM + 1");
std::string transposePackType(DataType dtype);
std::string transposeVector2StorageType(DataType dtype);
bool isTwoByteFloatDType(DataType dtype);
bool isFp8DType(DataType dtype);
std::string emitFp8PackLaneMemberExpr(const std::string& pack_expr, uint32_t lane, const DataType input_dtype);
bool isHalf2ComputeStorageDType(DataType dtype);
void emitCudaFp16Header(std::ostringstream& ss);
void emitCudaBf16Header(std::ostringstream& ss);
void emitCudaFp8Header(std::ostringstream& ss);
void emitFp8E4M3SatfiniteHelpers(std::ostringstream& ss);
void emitFp8E5M2SatfiniteHelpers(std::ostringstream& ss);
void emitRequiredHeaders(const PhysicalExpression& expr, std::ostringstream& ss);
void requireNoDropOut(const PhysicalExpression& expr, const char* emitter);
std::vector<DataType> collectInputSlotDTypes(const PhysicalExpression& expr);
std::vector<DataType> collectOutputDTypes(const PhysicalExecutionStage& stage);
std::vector<DataType> collectOutputDTypes(const CompiledExecutionStage& stage);
bool stageHasTransposedMaterializedOutput(const std::vector<CompiledStageOutput>& outputs);
const CompiledStageOutput& requireSingleTransposedMaterializedOutput(const PhysicalExecutionStage& stage);
const CompiledStageOutput& requireSingleTransposedMaterializedOutput(const CompiledExecutionStage& stage);
std::string chunkScalarTypeForBytes(uint32_t bytes);

// CudaSourceEmitterSelection.cpp
bool expressionHasIndexAwareOps(const PhysicalExpression& expr);
bool supportsVectorizedComputeDTypeForStorage(DataType storage_dtype, DataType compute_dtype);
std::optional<DataType> getVectorizedStageComputeDTypeImpl(const PhysicalExpression& expr, DataType storage_dtype);
bool nodeDependsOnRaggedExtent(const PhysicalExpression& expr,
                               uint32_t node_idx,
                               std::vector<int8_t>& memo);
std::string raggedActiveValueCountLoadIndex(const RaggedValuewiseExtentEmissionSpec& extent);
std::unordered_set<uint32_t> raggedValuewiseExtentPartitionInputSlots(const PhysicalExpression& expr);
std::optional<RaggedValuewiseExtentEmissionSpec> findRaggedValuewiseExtentSpec(const PhysicalExpression& expr);
uint64_t specializedRaggedGroupElementsPerValue(const RaggedValuewiseExtentEmissionSpec& extent,
                                                const SpecializedBroadcastGroup& group);
std::optional<DataType> getRaggedFlatVectorizedStageStorageDType(const PhysicalExecutionStage& stage);
uint64_t specializedBroadcastInnermostInputStride(const SpecializedBroadcastGroup& group, size_t used_input_index);
std::optional<DataType> getWideSpecializedBroadcastVectorizedStageStorageDType(
    const CompiledExecutionStage& stage,
    const std::vector<SpecializedBroadcastGroup>& groups);
uint32_t wideScalarSpecializedBroadcastElementsPerThread(
    const CompiledExecutionStage& stage,
    const std::vector<SpecializedBroadcastGroup>& groups);
std::optional<DataType> getSingleTensorInputStorageDType(const PhysicalExpression& expr, const std::vector<DataType>& input_dtypes);
bool expressionUsesOnlyFloat2PathOps(const PhysicalExpression& expr);
bool supportsMixedTwoByteFloat2TransposedVectorization(const PhysicalExpression& expr, DataType input_dtype, DataType output_dtype);
std::optional<DataType> mixedFp8TransposedVectorComputeDType(const PhysicalExpression& expr,
                                                             DataType input_dtype,
                                                             DataType output_dtype);
bool supportsFloat2TransposedVectorization(const PhysicalExpression& expr, DataType input_dtype, DataType output_dtype);
bool supportsHalf2TransposedVectorization(const PhysicalExpression& expr, DataType input_dtype, DataType output_dtype);
bool shouldUseDecoupledLineVectorizedTranspose(const std::optional<DataType>& maybe_tensor_input_dtype, DataType output_dtype);
uint32_t dataTypeStorageBytes(DataType dtype);
uint32_t dispatchedWideScalarSpecializedBroadcastElementsPerThread(const CompiledExecutionStage& stage,
                                                                   const std::vector<SpecializedBroadcastGroup>& groups);

// CudaSourceEmitterNodes.cpp
std::string castScalarExpr(const std::string& expr, DataType src_dtype, DataType dst_dtype);
bool tryGetEmitterConstantValue(const PhysicalExpression& expr, uint32_t node_idx, double& value);
bool tryGetEmitterAliasSource(const PhysicalExpression& expr, uint32_t node_idx, uint32_t& source_idx);
DataType emittedScalarNodeValueDType(const ExprNode& node);
DataType tiledLogicalTransposeFrontierStorageDType(const PhysicalExpression& expr, uint32_t frontier_idx);
std::string emitResolvedScalarValueExpr(const PhysicalExpression& expr, uint32_t node_idx, DataType target_dtype);
bool shouldEmitScalarNodeDefinition(const PhysicalExpression& expr, uint32_t node_idx);
std::unordered_set<uint32_t> collectIndexAwareInputNodesToSkipForFlatOutput(const PhysicalExpression& expr,
                                                                            const std::vector<CompiledStageOutput>& outputs);
bool expressionHasRopeOp(const PhysicalExpression& expr);
bool expressionHasLogicalTransposeOp(const PhysicalExpression& expr);
bool expressionHasTakeAlongAxisOp(const PhysicalExpression& expr);
bool expressionHasStridedViewOp(const PhysicalExpression& expr);
// Whether a specialized-broadcast stage is emitted by emitIndexMappedSpecializedBroadcast, one element per thread: it
// has take_along_axis or a strided view, or a group's reshape hides a partial broadcast
// (SpecializedBroadcastGroup::index_mapped_reshape).
bool specializedBroadcastUsesIndexMappedEmission(const CompiledExecutionStage& stage,
                                                 const std::vector<SpecializedBroadcastGroup>& groups);
std::string nextIndexMappedSuffix(uint32_t node_idx, const std::string& emission_scope, uint32_t& counter);
std::string nextIndexMappedSuffix(uint32_t node_idx, uint32_t& counter);
std::string emitIndexMappedScalarValue(std::ostringstream& ss,
                                       const PhysicalExpression& expr,
                                       const SpecializedBroadcastGroup& group,
                                       uint32_t node_idx,
                                       const std::string& idx_expr,
                                       const std::vector<uint64_t>& domain_dims,
                                       const std::string& indent,
                                       bool use_uint32_index_math,
                                       const std::string& emission_scope,
                                       uint32_t& counter);
std::optional<std::vector<uint32_t>> tryFindTiledLogicalTransposeConsumerFrontiers(
    const CompiledExecutionStage& stage, const std::vector<SpecializedBroadcastGroup>& groups);
uint32_t tiledLogicalTransposeConsumerSlotBytes(const CompiledExecutionStage& stage,
                                                const std::vector<SpecializedBroadcastGroup>& groups);
bool isLogicalTransposeVectorComputeDType(DataType dtype);
std::string logicalTransposeVectorComputeType(DataType dtype);
std::string emitLogicalTransposeVector2PackScalarsAsCompute(const std::string& value0,
                                                            const std::string& value1,
                                                            DataType value_dtype,
                                                            DataType vector_compute_dtype);
std::string emitLogicalTransposeVector2Lane(const std::string& vector_value, unsigned int lane);
std::optional<TiledLogicalTransposeDenseInputLoad> tryResolveTiledLogicalTransposeDenseInputLoad(
    const PhysicalExpression& expr,
    const SpecializedBroadcastGroup& group,
    uint32_t source_idx,
    const std::vector<uint64_t>& source_domain_dims,
    DataType frontier_dtype);
std::string emitTiledLogicalTransposeConsumerScalarValue(
    std::ostringstream& ss,
    const PhysicalExpression& expr,
    const SpecializedBroadcastGroup& group,
    uint32_t node_idx,
    const std::string& idx_expr,
    const std::vector<uint64_t>& domain_dims,
    const std::unordered_map<uint32_t, TiledLogicalTransposeFrontierValue>& frontier_values,
    const std::string& indent,
    bool use_uint32_index_math,
    uint32_t& counter);
std::string refWithSuffix(uint32_t idx, const std::string& suffix);
void emitRopeSinCos(std::ostringstream& ss,
                    const PhysicalExpression& expr,
                    uint32_t node_idx,
                    const std::string& seq_coord,
                    const std::string& effective_seq_len_expr,
                    const std::string& indent,
                    const SpecializedBroadcastGroup* group,
                    std::optional<uint64_t> static_sequence_length = std::nullopt);
std::string emitResolvedScalarValueExprSuffixed(const PhysicalExpression& expr,
                                                uint32_t node_idx,
                                                DataType target_dtype,
                                                const std::string& suffix);
void emitScalarNode(std::ostringstream& ss,
                    const PhysicalExpression& expr,
                    uint32_t node_idx,
                    bool broadcast_support,
                    const std::string& indent,
                    const SpecializedBroadcastGroup* group = nullptr);
void emitScalarNodeSuffixed(std::ostringstream& ss,
                            const PhysicalExpression& expr,
                            uint32_t node_idx,
                            const std::string& idx_expr,
                            const std::string& suffix,
                            const std::string& indent,
                            const std::string& flat_chunk_lane_expr = "",
                            uint32_t flat_elements_per_thread = 0,
                            const std::function<std::string(uint32_t)>& input_slot_value = {},
                            const SpecializedBroadcastGroup* group = nullptr);

// CudaSourceEmitterLanes.cpp
std::string vector_compute_conversion(const std::string& storage_dtype_vector,
                                      const std::string& variable,
                                      DataType compute_dtype);
std::string vector_storage_conversion(const std::string& storage_dtype_vector,
                                      const std::string& variable,
                                      DataType compute_dtype);
std::string emitVector2ScalarLiteral(double x, DataType dtype);
std::string float2_storage_conversion(const std::string& storage_dtype_vector, const std::string& variable);
std::string emitFloat2ScalarLiteral(double x);
std::string emitVector2RuntimeScalarValue(const PhysicalExpression& expr, const ExprNode& node, DataType compute_scalar_dtype);
std::string fp8TransposePairRawExpr(DataType fp8_dtype,
                                    const std::string& pair_type,
                                    const std::string& base,
                                    const std::string& offset0);
std::string emitVector2BroadcastNativeLoad(const std::string& storage_dtype_vector,
                                           const std::string& base_ptr,
                                           const std::string& scalar_offset0,
                                           DataType compute_dtype);
std::string emitVector2BroadcastPackLoad(const std::string& storage_dtype,
                                         const std::string& variable0,
                                         const std::string& variable1,
                                         DataType compute_dtype);
std::optional<std::string> emitVector2ElementwiseExpr(ExprOp op,
                                                      const std::string& lhs,
                                                      const std::string& rhs,
                                                      DataType compute_dtype);
void emitVector2NodeDefinitionsForSuffix(std::ostringstream& ss,
                                         const PhysicalExpression& expr,
                                         DataType compute_dtype,
                                         const std::string& storage_dtype_vector,
                                         const std::string& suffix,
                                         const std::string& indent,
                                         const std::function<std::string(uint32_t)>& input_slot_value,
                                         const std::function<std::string(uint32_t)>& scalar_const_value = {},
                                         bool input_slot_value_is_compute = false,
                                         const std::function<bool(uint32_t)>& should_emit_node = {});
std::optional<DataType> tiledLogicalTransposeConsumerVectorComputeDType(const PhysicalExpression& expr,
                                                                        uint32_t output_node_idx,
                                                                        const std::vector<uint32_t>& frontier_indices,
                                                                        uint32_t logical_transpose_pack_scalars);
std::string emitTiledLogicalTransposeConsumerVectorValue(
    std::ostringstream& ss,
    const PhysicalExpression& expr,
    uint32_t node_idx,
    const std::unordered_map<uint32_t, TiledLogicalTransposeFrontierVectorValue>& frontier_values,
    const std::string& indent,
    DataType vector_compute_dtype,
    uint32_t& counter);
std::optional<std::string> emitFloat2ElementwiseExpr(ExprOp op, const std::string& lhs, const std::string& rhs);
void emitFloat2NodeDefinitionsForSuffix(std::ostringstream& ss,
                                        const PhysicalExpression& expr,
                                        const std::string& input_storage_dtype_vector,
                                        const std::string& suffix,
                                        const std::string& indent,
                                        const std::function<std::string(uint32_t)>& input_slot_value,
                                        const std::function<std::string(uint32_t)>& scalar_const_value = {},
                                        bool input_slot_value_is_compute = false);
std::string emitVector2Flat(const PhysicalExecutionStage& stage,
                            DataType storage_dtype,
                            DataType vector_compute_dtype,
                            const std::string& kernel_name,
                            bool use_uint32_index_math);
std::optional<uint32_t> passthroughInputSlotForOutput(const PhysicalExpression& expr, uint32_t output_node_idx);
Fp8LanePairing planFp8LanePairing(const PhysicalExpression& expr,
                                  const std::vector<CompiledStageOutput>& outputs,
                                  const std::vector<uint32_t>& output_indices,
                                  const std::vector<uint32_t>& candidate_slots,
                                  uint32_t lanes);
std::string fp8DecodedLaneExpr(const Fp8LanePairing& plan, uint32_t slot, uint32_t lane);
void emitFp8PairedInputDecode(std::ostringstream& ss,
                              const std::string& indent,
                              const Fp8LanePairing& plan,
                              const std::vector<DataType>& input_dtypes,
                              const std::function<std::string(uint32_t)>& chunk_var_for_slot,
                              uint32_t lanes);
void emitFp8PairedOutputStore(std::ostringstream& ss,
                              const std::string& indent,
                              const Fp8LanePairing& plan,
                              const CompiledStageOutput& output,
                              DataType output_dtype,
                              const std::string& chunk_var,
                              uint32_t odd_lane,
                              const std::string& even_suffix,
                              const std::string& odd_suffix,
                              uint32_t out_idx);

// CudaSourceEmitter.cpp
std::optional<uint32_t> ropePairPerThreadNode(const CompiledExecutionStage& stage,
                                             const std::vector<SpecializedBroadcastGroup>& groups);

}  // namespace ThorImplementation

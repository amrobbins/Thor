#pragma once

#include <tuple>

#include <map>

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
// The pointer qualifier on a kernel's tensor parameters. MayAlias (plain pointers) for every elementwise, broadcast,
// index-mapped and logical-transpose-consumer kernel, per the rule above. Restrict only for the materialized tiled
// transposes: each thread writes elements other threads read, so an output aliasing an input is wrong with or without
// the qualifier, and the planner gives a transposed output storage of its own.
enum class KernelPointerAliasing { MayAlias, Restrict };

// A kernel's opening: `extern "C" __global__ void <kernel_name>(` with in<i> for every input slot (a runtime scalar by
// value in its storage type, any other input as a const pointer to its storage type), out<i> of output_types[i], then
// trailing_params, and `) {`. Every fused-kernel emitter opens its kernel here.
void emitKernelSignature(std::ostringstream& ss,
                         const PhysicalExpression& expr,
                         const std::vector<DataType>& input_dtypes,
                         const std::vector<std::string>& output_types,
                         const std::string& kernel_name,
                         KernelPointerAliasing aliasing,
                         const std::string& trailing_params = "");
std::vector<std::string> scalarStorageTypes(const std::vector<DataType>& dtypes);

struct PacketTensorAccess {
    std::string chunk_var;     // e.g. in0_chunk
    std::string chunk_type;    // float4 / unsigned long long / unsigned int
    std::string scalar_type;   // storage scalar type of one lane
    std::string pointer_expr;  // e.g. in0 (scalar-typed kernel argument)
    std::string base_expr;     // scalar index of lane 0, e.g. scalar_base or in0_offset_base
};

// A packet kernel's vector accesses: what emitPacketLoadStage / emitPacketStoreStage move, the addresses whose alignment
// gates the vector path, and each tensor's chunk type (empty for an input slot that is not read as a packet).
struct PacketAccesses {
    std::vector<PacketTensorAccess> inputs;
    std::vector<PacketTensorAccess> outputs;
    std::vector<std::pair<std::string, uint64_t>> addresses;
    std::vector<std::string> input_chunk_types;
    std::vector<std::string> output_chunk_types;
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
void emitDeviceMathIncludeIfUsed(const PhysicalExpression& expr, std::ostringstream& ss);
void requireNoDropOut(const PhysicalExpression& expr, const char* emitter);
std::vector<DataType> collectInputSlotDTypes(const PhysicalExpression& expr);
std::vector<DataType> collectOutputDTypes(const PhysicalExecutionStage& stage);
std::vector<DataType> collectOutputDTypes(const CompiledExecutionStage& stage);
bool stageHasTransposedMaterializedOutput(const std::vector<CompiledStageOutput>& outputs);
const CompiledStageOutput& requireSingleTransposedMaterializedOutput(const PhysicalExecutionStage& stage);
const CompiledStageOutput& requireSingleTransposedMaterializedOutput(const CompiledExecutionStage& stage);
std::string chunkScalarTypeForBytes(uint32_t bytes);
// A flat packet kernel: in<i> for every tensor input slot outside skipped_slots and out<i> for every output, each
// `packet_scalars` consecutive scalars from scalar_base. scalar_base is a packet multiple, so the alignment addresses are
// the base pointers.
PacketAccesses buildFlatPacketAccesses(const PhysicalExpression& expr,
                                       const std::vector<DataType>& input_dtypes,
                                       const std::vector<DataType>& output_dtypes,
                                       const std::unordered_set<uint32_t>& skipped_slots,
                                       uint32_t packet_scalars);
// A broadcast group's packet: each native-vector input at in<slot>_offset_base (it must have unit inner stride) and each
// output at scalar_base; the alignment addresses are this packet's own. A scalar-broadcast input (inner stride 0) is
// read once into in<slot>_packet_scalar, written to ss.
PacketAccesses buildBroadcastGroupPacketAccesses(std::ostringstream& ss,
                                                 const SpecializedBroadcastGroup& group,
                                                 const std::vector<DataType>& input_dtypes,
                                                 const std::vector<DataType>& output_dtypes,
                                                 uint32_t packet_scalars,
                                                 const std::string& indent);

// CudaSourceEmitterSelection.cpp
// expressionNeedsOutputCoordinates (Expression.h) plus STRIDED_VIEW_BACKWARD: a stage that has one of these ops is kept
// at one element per thread with scalar lanes, and can't write a transposed materialized output.
bool expressionHasIndexAwareOps(const PhysicalExpression& expr);
bool supportsVectorizedComputeDTypeForStorage(DataType storage_dtype, DataType compute_dtype);
std::optional<DataType> getVectorizedStageComputeDTypeImpl(const PhysicalExpression& expr, DataType storage_dtype);
bool nodeDependsOnRaggedExtent(const PhysicalExpression& expr,
                               uint32_t node_idx,
                               std::vector<int8_t>& memo);
std::string raggedActiveValueCountLoadIndex(const RaggedValuewiseExtentEmissionSpec& extent);
// A ragged kernel's prologue: `active_values_raw`, the active-value count the kernel reads from its partition input, and
// `active_values`, that count clamped to the extent's capacity. Every ragged fused kernel starts with these two lines.
void emitRaggedActiveValues(std::ostringstream& ss, const RaggedValuewiseExtentEmissionSpec& extent);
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
// Whether a specialized-broadcast stage is emitted by emitIndexMappedSpecializedBroadcast, one element per thread: it
// has take_along_axis or a strided view, or a group's reshape hides a partial broadcast
// (SpecializedBroadcastGroup::index_mapped_reshape).
bool specializedBroadcastUsesIndexMappedEmission(const CompiledExecutionStage& stage,
                                                 const std::vector<SpecializedBroadcastGroup>& groups);
// One C++ scope of the per-index value emitters (index-mapped, tiled logical-transpose consumer scalar and vector):
// the counter that keeps their temporaries' names unique, and the values already written in that scope. A value is
// keyed by node, index expression, evaluation domain and indent, so a subexpression shared by several consumers or
// several outputs is written once instead of once per path to it (which grows exponentially with sharing). Callers
// make one scope per C++ block they emit into; a value written in a nested block is never reused outside it.
class PerIndexValueScope {
   public:
    uint32_t counter = 0;

    [[nodiscard]] const std::string* find(uint32_t node_idx,
                                          const std::string& idx_expr,
                                          const std::vector<uint64_t>& domain_dims,
                                          const std::string& indent) const {
        const auto it = values_.find(Key{node_idx, idx_expr, domain_dims, indent});
        return it == values_.end() ? nullptr : &it->second;
    }
    void remember(uint32_t node_idx,
                  const std::string& idx_expr,
                  const std::vector<uint64_t>& domain_dims,
                  const std::string& indent,
                  std::string value) {
        values_.emplace(Key{node_idx, idx_expr, domain_dims, indent}, std::move(value));
    }

   private:
    using Key = std::tuple<uint32_t, std::string, std::vector<uint64_t>, std::string>;
    std::map<Key, std::string> values_;
};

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
                                       PerIndexValueScope& scope);
// A transpose whose operand has a size-1 axis among its last two, or is a vector taken as a row, moves no data: the
// row-major order is the same before and after, so it is emitted as an alias (a reshape).
bool transposeMovesNoData(const SpecializedBroadcastGroup& group, const ExprNode& transpose);
// Whether a group's stage holds a transpose that moves data (the tiled forms' business).
bool stageHasDataMovingTranspose(const CompiledExecutionStage& stage, const std::vector<SpecializedBroadcastGroup>& groups);
// The data-moving transposes the logical-transpose consumer reads through shared-memory tiles, or null when the stage
// is not one it can emit: one broadcast group of rank >= 2; each frontier's last two axes the output's and its leading
// axes broadcast to the output's; no other data-moving transpose under a frontier; and only ops that keep the output's
// index between a frontier and the outputs (elementwise, and reshapes that add or drop leading size-1 axes).
std::optional<std::vector<uint32_t>> tryFindTiledLogicalTransposeConsumerFrontiers(
    const CompiledExecutionStage& stage, const std::vector<SpecializedBroadcastGroup>& groups);
// Emits `frontierMatrixOffset_<frontier_idx>`, where the block's matrix starts in the frontier's source: its batch is
// the output's batch (batchIdx) collapsed onto the frontier's own leading axes. Returns the variable's name.
std::string emitTiledLogicalTransposeFrontierMatrixOffset(std::ostringstream& ss,
                                                          const SpecializedBroadcastGroup& group,
                                                          uint32_t frontier_idx,
                                                          const std::string& indent,
                                                          bool use_uint32_index_math);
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
    PerIndexValueScope& scope);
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
// The vector2 lane form's node definitions, one `<compute vec> t<i><suffix> = ...;` per node that should_emit_node
// accepts (every node when it is empty), in node order. Every vector2 emitter writes its nodes through this one
// function, so constant folding and alias resolution (x * 1, x + 0, ...) match the scalar emitters on every path. An
// INPUT node reads input_slot_value(slot) (converted from storage unless input_slot_value_is_compute), or, when
// emit_input_node is set, emit_input_node writes its whole definition (for loads that need statements of their own).
void emitVector2NodeDefinitionsForSuffix(std::ostringstream& ss,
                                         const PhysicalExpression& expr,
                                         DataType compute_dtype,
                                         const std::string& storage_dtype_vector,
                                         const std::string& suffix,
                                         const std::string& indent,
                                         const std::function<std::string(uint32_t)>& input_slot_value,
                                         const std::function<std::string(uint32_t)>& scalar_const_value = {},
                                         bool input_slot_value_is_compute = false,
                                         const std::function<bool(uint32_t)>& should_emit_node = {},
                                         const std::function<void(uint32_t)>& emit_input_node = {});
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
    PerIndexValueScope& scope);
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
                            uint32_t packet_scalars,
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

// A stage whose strided-view gradients tile their source: every STRIDED_VIEW_BACKWARD in it has the same source dims S,
// view dims V and strides, and their offsets 0, d, 2d, ... place the K views so that each source element is in exactly
// one (BoxIoU's four box coordinates, K = 4, d = 1; a GLU's two halves, K = 2, d = H). The BroadcastViewTilingRows form
// runs one thread per view element: it evaluates each view's gradient there once (they share the derivative chain) and
// writes the K source elements, and writes the stage's outputs of dims V at the same index. Every group's outputs are of
// dims S or V, and at least one group's are S.
struct ViewTilingRows {
    std::vector<uint64_t> source_dims;
    std::vector<uint64_t> view_dims;
    std::vector<uint64_t> view_strides;
    // The STRIDED_VIEW_BACKWARD nodes, by offset, and their offsets.
    std::vector<uint32_t> scatter_nodes;
    std::vector<uint64_t> offsets;
};
std::optional<ViewTilingRows> viewTilingRowsPlan(const CompiledExecutionStage& stage,
                                                 const std::vector<SpecializedBroadcastGroup>& groups);

}  // namespace ThorImplementation

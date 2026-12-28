#include "Utilities/Expression/CudaSourceEmitter.h"
#include "Utilities/Expression/CudaSourceEmitterInternal.h"
#include <optional>
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/DropOutMask.h"
#include "Utilities/Expression/StochasticRound.h"
#include "Utilities/TensorOperations/Ragged/RowPartitionDTypePolicy.h"

#include <algorithm>
#include <cmath>
#include <array>
#include <cctype>
#include <functional>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace std;

using DataType = ThorImplementation::DataType;

namespace ThorImplementation {

static std::string emitFlatImpl(const PhysicalExecutionStage& stage,
                                const FusedKernelFormSelection& selection,
                                const std::string& kernel_name);
static std::string emitSpecializedBroadcastImpl(const CompiledExecutionStage& stage,
                                                const std::vector<SpecializedBroadcastGroup>& groups,
                                                const FusedKernelFormSelection& selection,
                                                const std::string& kernel_name);

template <typename StageT>
static void validateRaggedExtentStageIsolation(const StageT& stage,
                                               const RaggedValuewiseExtentEmissionSpec& spec) {
    std::vector<int8_t> memo(stage.expr.nodes.size(), -1);
    for (const CompiledStageOutput& output : stage.outputs) {
        if (!nodeDependsOnRaggedExtent(stage.expr, output.local_node_idx, memo)) {
            throw runtime_error(
                "one fused kernel cannot mix ragged-runtime-extent outputs with ordinary dense outputs; materialize them in separate stages.");
        }
    }

    auto is_offsets_input_node = [&](uint32_t node_idx) {
        if (node_idx == UINT32_MAX || node_idx >= stage.expr.nodes.size()) {
            return false;
        }
        const ExprNode& candidate = stage.expr.nodes[node_idx];
        return candidate.op == ExprOp::INPUT && candidate.input_slot == spec.partition_input_slot;
    };

    for (uint32_t node_idx = 0; node_idx < stage.expr.nodes.size(); ++node_idx) {
        if (is_offsets_input_node(node_idx)) {
            continue;
        }
        const ExprNode& node = stage.expr.nodes[node_idx];
        const bool marker_uses_offsets = node.op == ExprOp::RAGGED_VALUEWISE_EXTENT && is_offsets_input_node(node.rhs);
        if (marker_uses_offsets) {
            continue;
        }
        const bool offsets_are_value_data = anyNodeOperand(node, is_offsets_input_node);
        if (offsets_are_value_data) {
            throw runtime_error(
                "ragged runtime extent offsets are launch metadata and cannot also participate in fused value computation.");
        }
    }
}

static std::string emitWideScalarFlat(const PhysicalExecutionStage& stage,
                                      const std::string& kernel_name,
                                      bool use_uint32_index_math,
                                      uint32_t elements_per_thread) {
    const std::vector<DataType> input_dtypes = collectInputSlotDTypes(stage.expr);
    const std::vector<DataType> output_dtypes = collectOutputDTypes(stage);
    const std::optional<RaggedValuewiseExtentEmissionSpec> ragged_extent = findRaggedValuewiseExtentSpec(stage.expr);
    const std::unordered_set<uint32_t> structural_slots =
        raggedValuewiseExtentPartitionInputSlots(stage.expr);
    const std::string index_type = emittedIndexType(use_uint32_index_math);

    // Packet layout per tensor: each thread owns `elements_per_thread` consecutive
    // scalars of every tensor, moved with one chunk-sized access on the fast path.
    const PacketAccesses packets = buildFlatPacketAccesses(stage.expr, input_dtypes, output_dtypes, structural_slots, elements_per_thread);
    const std::vector<PacketTensorAccess>& packet_inputs = packets.inputs;
    const std::vector<PacketTensorAccess>& packet_outputs = packets.outputs;
    const std::vector<std::string>& input_chunk_types = packets.input_chunk_types;
    const std::vector<std::string>& output_chunk_types = packets.output_chunk_types;
    const std::vector<std::pair<std::string, uint64_t>>& aligned_pointers = packets.addresses;
    const auto is_fp32_float4 = [](const PacketTensorAccess& t) { return t.chunk_type == "float4" && t.scalar_type == "float"; };

    std::ostringstream ss;
    emitRequiredHeaders(stage.expr, ss);

    // The kernel ABI is scalar-typed: runtime tensors may be storage aliases whose
    // element offset does not preserve chunk alignment. See emitPacketLoadStage.
    emitKernelSignature(ss, stage.expr, input_dtypes, scalarStorageTypes(output_dtypes), kernel_name, KernelPointerAliasing::MayAlias, index_type + " numel");

    std::string indent = "  ";
    ss << "  const bool packets_aligned = " << emitPacketAlignmentPredicate(aligned_pointers) << ";\n";
    if (ragged_extent.has_value()) {
        const RaggedValuewiseExtentEmissionSpec& extent = ragged_extent.value();
        emitRaggedActiveValues(ss, extent);
        ss << "  const unsigned long long runtime_numel_u64 = active_values * " << extent.elements_per_value << "ULL;\n";
        ss << "  const " << index_type << " active_numel = static_cast<" << index_type
           << ">(runtime_numel_u64 < static_cast<unsigned long long>(numel) ? runtime_numel_u64 : static_cast<unsigned long long>(numel));\n";
        ss << "  const " << index_type << " packet_count = (active_numel + "
           << emitUnsignedLiteral(static_cast<uint64_t>(elements_per_thread - 1u), use_uint32_index_math) << ") / "
           << emitUnsignedLiteral(static_cast<uint64_t>(elements_per_thread), use_uint32_index_math) << ";\n";
        ss << "  const " << index_type << " grid_stride = static_cast<" << index_type
           << ">(blockDim.x) * static_cast<" << index_type << ">(gridDim.x);\n";
        ss << "  for (" << index_type << " idx = " << emitFlatThreadIndexExpr(use_uint32_index_math)
           << "; idx < packet_count; idx += grid_stride) {\n";
        indent = "    ";
    } else {
        ss << "  const " << index_type << " active_numel = numel;\n";
        ss << "  const " << index_type << " idx = " << emitFlatThreadIndexExpr(use_uint32_index_math) << ";\n";
    }
    ss << indent << "const " << index_type << " scalar_base = idx * "
       << emitUnsignedLiteral(static_cast<uint64_t>(elements_per_thread), use_uint32_index_math) << ";\n";
    if (!ragged_extent.has_value()) {
        ss << indent << "if (scalar_base >= active_numel) return;\n";
    }
    ss << indent << "const bool vector_packet = packets_aligned && scalar_base + "
       << emitUnsignedLiteral(static_cast<uint64_t>(elements_per_thread), use_uint32_index_math) << " <= active_numel;\n";
    const auto lane_valid = [&](uint32_t lane) {
        return "scalar_base + " + emitUnsignedLiteral(lane, use_uint32_index_math) + " < active_numel";
    };

    emitPacketLoadStage(ss, indent, packet_inputs, elements_per_thread, "vector_packet", lane_valid);
    for (const PacketTensorAccess& in : packet_inputs) {
        if (!is_fp32_float4(in)) {
            ss << indent << "const " << in.scalar_type << "* " << in.chunk_var << "_data = reinterpret_cast<const " << in.scalar_type
               << "*>(&" << in.chunk_var << ");\n";
        }
    }
    for (const PacketTensorAccess& out : packet_outputs) {
        ss << indent << out.chunk_type << " " << out.chunk_var << ";\n";
        if (!is_fp32_float4(out)) {
            ss << indent << out.scalar_type << "* " << out.chunk_var << "_data = reinterpret_cast<" << out.scalar_type << "*>(&"
               << out.chunk_var << ");\n";
        }
    }
    ss << "\n";

    std::vector<uint32_t> fp8_chunk_slots;
    for (uint32_t i = 0; i < input_dtypes.size(); ++i) {
        if (!input_chunk_types[i].empty() && isFp8DType(input_dtypes[i])) {
            fp8_chunk_slots.push_back(i);
        }
    }
    std::vector<uint32_t> all_output_indices(stage.outputs.size());
    std::iota(all_output_indices.begin(), all_output_indices.end(), 0u);
    const Fp8LanePairing fp8_pairing =
        planFp8LanePairing(stage.expr, stage.outputs, all_output_indices, fp8_chunk_slots, elements_per_thread);
    emitFp8PairedInputDecode(
        ss, indent, fp8_pairing, input_dtypes, [](uint32_t slot) { return "in" + std::to_string(slot) + "_chunk"; }, elements_per_thread);
    if (!fp8_pairing.decoded_slots.empty()) {
        ss << "\n";
    }

    // Compute stage: emitted once. Lanes past the active extent compute on zeroed
    // packet registers and are discarded by the masked store.
    for (uint32_t lane = 0; lane < elements_per_thread; ++lane) {
        const std::string suffix = "_l" + std::to_string(lane);
        const std::string lane_idx_expr = "scalar_base + " + emitUnsignedLiteral(static_cast<uint64_t>(lane), use_uint32_index_math);
        const auto input_value = [&](uint32_t slot) -> std::string {
            if (fp8_pairing.decoded_slots.contains(slot)) {
                return fp8DecodedLaneExpr(fp8_pairing, slot, lane);
            }
            return emitChunkLaneReadExpr("in" + std::to_string(slot) + "_chunk",
                                         input_chunk_types.at(slot),
                                         input_dtypes.at(slot),
                                         std::to_string(lane),
                                         "in" + std::to_string(slot) + "_chunk_data",
                                         elements_per_thread);
        };

        for (uint32_t node_idx = 0; node_idx < fp8_pairing.lane_expr.nodes.size(); ++node_idx) {
            const ExprNode& node = fp8_pairing.lane_expr.nodes[node_idx];
            if ((node.op == ExprOp::INPUT && structural_slots.contains(node.input_slot)) ||
                !shouldEmitScalarNodeDefinition(fp8_pairing.lane_expr, node_idx)) {
                continue;
            }
            if (fp8_pairing.decoded_slots.empty()) {
                emitScalarNodeSuffixed(ss,
                                       fp8_pairing.lane_expr,
                                       node_idx,
                                       lane_idx_expr,
                                       suffix,
                                       indent,
                                       std::to_string(lane),
                                       elements_per_thread);
            } else {
                emitScalarNodeSuffixed(ss, fp8_pairing.lane_expr, node_idx, lane_idx_expr, suffix, indent, "", 0, input_value);
            }
        }

        for (uint32_t out_idx = 0; out_idx < stage.outputs.size(); ++out_idx) {
            const CompiledStageOutput& output = stage.outputs[out_idx];
            const DataType output_dtype = requireNodeOutputDType(stage.expr.nodes[output.local_node_idx]);
            if (fp8_pairing.paired_outputs[out_idx]) {
                if (lane % 2 == 1) {
                    emitFp8PairedOutputStore(ss,
                                             indent,
                                             fp8_pairing,
                                             output,
                                             output_dtype,
                                             "out" + std::to_string(out_idx) + "_chunk",
                                             lane,
                                             "_l" + std::to_string(lane - 1),
                                             suffix,
                                             out_idx);
                }
                continue;
            }
            ss << emitChunkLaneWriteStmt("out" + std::to_string(out_idx) + "_chunk",
                                         output_chunk_types[out_idx],
                                         output_dtype,
                                         lane,
                                         emitResolvedScalarValueExprSuffixed(fp8_pairing.lane_expr, output.local_node_idx, output_dtype, suffix),
                                         indent,
                                         "out" + std::to_string(out_idx) + "_chunk_data");
        }
        ss << "\n";
    }

    emitPacketStoreStage(ss, indent, packet_outputs, elements_per_thread, "vector_packet", lane_valid);
    if (ragged_extent.has_value()) {
        ss << "  }\n";
    }
    ss << "}\n";
    return ss.str();
}

// Shared prologue / per-group loop header for the wide (16-byte packet)
// specialized-broadcast emitters. A dense stage is a ragged stage whose active
// extent is the group capacity: its packet count is a compile-time constant and
// the launch covers every packet, so the grid-stride loop runs at most once per
// thread. A device-ragged stage reads its active extent on device and launches
// an occupancy-sized grid.
static void emitWideBroadcastActiveValuesPrologue(std::ostringstream& ss,
                                                  const std::optional<RaggedValuewiseExtentEmissionSpec>& ragged_extent,
                                                  const std::string& index_type,
                                                  bool use_uint32_index_math) {
    if (ragged_extent.has_value()) {
        const RaggedValuewiseExtentEmissionSpec& extent = ragged_extent.value();
        emitRaggedActiveValues(ss, extent);
    }
    ss << "  const " << index_type << " thread_packet = " << emitFlatThreadIndexExpr(use_uint32_index_math) << ";\n";
    ss << "  const " << index_type << " packet_grid_stride = static_cast<" << index_type
       << ">(blockDim.x) * static_cast<" << index_type << ">(gridDim.x);\n\n";
}

static void emitWideBroadcastGroupPacketLoopHeader(std::ostringstream& ss,
                                                   const std::optional<RaggedValuewiseExtentEmissionSpec>& ragged_extent,
                                                   const SpecializedBroadcastGroup& group,
                                                   uint32_t g,
                                                   uint32_t packet_scalars,
                                                   const std::string& index_type,
                                                   bool use_uint32_index_math) {
    if (ragged_extent.has_value()) {
        const uint64_t group_elements_per_value = specializedRaggedGroupElementsPerValue(ragged_extent.value(), group);
        ss << "  const unsigned long long runtime_numel_g" << g << "_u64 = active_values * " << group_elements_per_value << "ULL;\n";
        ss << "  const " << index_type << " runtime_numel_g" << g << " = static_cast<" << index_type
           << ">(runtime_numel_g" << g << "_u64 < " << emitUnsignedLiteral(group.numel, false)
           << " ? runtime_numel_g" << g << "_u64 : " << emitUnsignedLiteral(group.numel, false) << ");\n";
        ss << "  const " << index_type << " packet_count_g" << g << " = runtime_numel_g" << g << " / "
           << emitUnsignedLiteral(packet_scalars, use_uint32_index_math) << ";\n";
    } else {
        ss << "  const " << index_type << " packet_count_g" << g << " = "
           << emitUnsignedLiteral(group.numel / packet_scalars, use_uint32_index_math) << ";\n";
    }
    ss << "  for (" << index_type << " packet_idx = thread_packet; packet_idx < packet_count_g" << g
       << "; packet_idx += packet_grid_stride) {\n";
    ss << "    const " << index_type << " scalar_base = packet_idx * "
       << emitUnsignedLiteral(packet_scalars, use_uint32_index_math) << ";\n";
}

static std::string emitWideSpecializedBroadcast(const CompiledExecutionStage& stage,
                                                       const std::vector<SpecializedBroadcastGroup>& groups,
                                                       DataType storage_dtype_kind,
                                                       DataType vector_compute_dtype,
                                                       uint32_t packet_scalars,
                                                       const std::string& kernel_name) {
    // One 16-byte BF16 / FP16 packet per thread (selectBroadcastForm).
    if (packet_scalars != 8U) {
        throw runtime_error("emitWideSpecializedBroadcast takes one 16-byte packet (8 scalars) per thread.");
    }
    const uint32_t packs_per_thread = packet_scalars / 2U;

    if (storage_dtype_kind != DataType::BF16 && storage_dtype_kind != DataType::FP16) {
        throw runtime_error("emitWideSpecializedBroadcast requires BF16 or FP16 storage.");
    }
    if (!supportsVectorizedComputeDTypeForStorage(storage_dtype_kind, vector_compute_dtype)) {
        throw runtime_error("emitWideSpecializedBroadcast called with unsupported storage/compute dtype combination.");
    }

    // Serves dense stages (active extent = group capacity) and device-ragged
    // stages (active extent read from the row partition on device).
    const std::optional<RaggedValuewiseExtentEmissionSpec> ragged_extent = findRaggedValuewiseExtentSpec(stage.expr);
    const std::unordered_set<uint32_t> structural_slots = raggedValuewiseExtentPartitionInputSlots(stage.expr);
    const bool use_uint32_index_math = groupsSupportUInt32IndexMath(groups);
    const std::string index_type = emittedIndexType(use_uint32_index_math);
    const std::vector<DataType> input_dtypes = collectInputSlotDTypes(stage.expr);
    const std::vector<DataType> output_dtypes = collectOutputDTypes(stage);

    std::string storage_dtype;
    std::string storage_dtype_vector;
    if (storage_dtype_kind == DataType::BF16) {
        storage_dtype = "__nv_bfloat16";
        storage_dtype_vector = "__nv_bfloat162";
    } else {
        storage_dtype = "half";
        storage_dtype_vector = "half2";
    }

    std::ostringstream ss;
    emitCudaFp16Header(ss);
    if (storage_dtype_kind == DataType::BF16 || vector_compute_dtype == DataType::BF16) {
        emitCudaBf16Header(ss);
    }
    emitDeviceMathIncludeIfUsed(stage.expr, ss);

    emitKernelSignature(ss, stage.expr, input_dtypes, std::vector<std::string>(stage.outputs.size(), storage_dtype), kernel_name, KernelPointerAliasing::MayAlias);

    emitWideBroadcastActiveValuesPrologue(ss, ragged_extent, index_type, use_uint32_index_math);

    for (uint32_t g = 0; g < groups.size(); ++g) {
        const SpecializedBroadcastGroup& group = groups[g];
        if ((group.numel % packet_scalars) != 0ULL || (group.output_dims.back() % packet_scalars) != 0ULL ||
            (ragged_extent.has_value() &&
             (specializedRaggedGroupElementsPerValue(ragged_extent.value(), group) % packet_scalars) != 0ULL)) {
            throw runtime_error("wide specialized broadcast requires an eight-scalar aligned row width.");
        }

        const std::vector<uint32_t> required_nodes = orderedRequiredNodesForGroup(stage, group.output_indices);
        const std::unordered_set<uint32_t> required_node_set(required_nodes.begin(), required_nodes.end());
        std::unordered_map<uint32_t, size_t> used_index_by_slot;
        used_index_by_slot.reserve(group.used_input_slots.size());
        for (size_t used_i = 0; used_i < group.used_input_slots.size(); ++used_i) {
            used_index_by_slot.emplace(group.used_input_slots[used_i], used_i);
        }
        std::vector<size_t> all_used_indices(group.used_input_slots.size());
        std::iota(all_used_indices.begin(), all_used_indices.end(), 0);

        emitWideBroadcastGroupPacketLoopHeader(ss, ragged_extent, group, g, packet_scalars, index_type, use_uint32_index_math);

        for (uint32_t input_slot : group.used_input_slots) {
            ss << "    " << index_type << " in" << input_slot << "_offset_base = "
               << emitUnsignedLiteral(0, use_uint32_index_math) << ";\n";
        }
        if (!group.active_axes.empty()) {
            emitSpecializedBroadcastOffsetMath(
                ss, group, all_used_indices, "scalar_base", "_base", "    ", use_uint32_index_math);
        }
        ss << "\n";

        // Packets never straddle the active extent here (row widths are packet
        // multiples), but a native-vector operand or the output can be a storage
        // alias whose packet address is not 16-byte aligned, so the vector access
        // is predicated on the actual addresses of this packet.
        const PacketAccesses packets =
            buildBroadcastGroupPacketAccesses(ss, group, input_dtypes, output_dtypes, packet_scalars, "    ");
        const std::vector<PacketTensorAccess>& packet_inputs = packets.inputs;
        const std::vector<PacketTensorAccess>& packet_outputs = packets.outputs;
        const std::vector<std::pair<std::string, uint64_t>>& packet_addresses = packets.addresses;
        const auto all_lanes_valid = [](uint32_t) { return std::string{}; };
        ss << "    const bool vector_packet = " << emitPacketAlignmentPredicate(packet_addresses) << ";\n";
        emitPacketLoadStage(ss, "    ", packet_inputs, packet_scalars, "vector_packet", all_lanes_valid);
        for (const PacketTensorAccess& in : packet_inputs) {
            ss << "    const " << storage_dtype_vector << "* " << in.chunk_var << "_data = reinterpret_cast<const " << storage_dtype_vector
               << "*>(&" << in.chunk_var << ");\n";
        }
        for (const PacketTensorAccess& out : packet_outputs) {
            ss << "    float4 " << out.chunk_var << ";\n";
            ss << "    " << storage_dtype_vector << "* " << out.chunk_var << "_data = reinterpret_cast<" << storage_dtype_vector << "*>(&"
               << out.chunk_var << ");\n";
        }
        ss << "\n";

        for (uint32_t pack = 0; pack < packs_per_thread; ++pack) {
            const std::string suffix = "_rbp" + std::to_string(pack);
            emitVector2NodeDefinitionsForSuffix(
                ss,
                stage.expr,
                vector_compute_dtype,
                storage_dtype_vector,
                suffix,
                "    ",
                [&](uint32_t input_slot) {
                    const auto used_it = used_index_by_slot.find(input_slot);
                    if (used_it == used_index_by_slot.end()) {
                        throw runtime_error("wide ragged broadcast node references an input outside its broadcast group.");
                    }
                    const size_t used_i = used_it->second;
                    const uint64_t inner_stride = specializedBroadcastInnermostInputStride(group, used_i);
                    if (group.used_input_load_kinds[used_i] == SpecializedInputLoadKind::NativeVector) {
                        return vector_compute_conversion(storage_dtype_vector,
                                                         "in" + std::to_string(input_slot) + "_packet_data[" + std::to_string(pack) + "]",
                                                         vector_compute_dtype);
                    }
                    if (inner_stride == 0ULL) {
                        const std::string scalar = "in" + std::to_string(input_slot) + "_packet_scalar";
                        return emitVector2BroadcastPackLoad(storage_dtype, scalar, scalar, vector_compute_dtype);
                    }
                    const uint64_t lane0 = static_cast<uint64_t>(pack) * 2ULL;
                    const uint64_t lane1 = lane0 + 1ULL;
                    const std::string base = "in" + std::to_string(input_slot) + "_offset_base";
                    const std::string offset0 = base + " + " + emitUnsignedLiteral(lane0 * inner_stride, use_uint32_index_math);
                    const std::string offset1 = base + " + " + emitUnsignedLiteral(lane1 * inner_stride, use_uint32_index_math);
                    const std::string var0 = "in" + std::to_string(input_slot) + "[" + offset0 + "]";
                    const std::string var1 = "in" + std::to_string(input_slot) + "[" + offset1 + "]";
                    return emitVector2BroadcastPackLoad(storage_dtype, var0, var1, vector_compute_dtype);
                },
                {},
                true,
                [&](uint32_t node_idx) {
                    if (!required_node_set.contains(node_idx)) return false;
                    const ExprNode& node = stage.expr.nodes[node_idx];
                    return !(node.op == ExprOp::INPUT && structural_slots.contains(node.input_slot));
                });

            for (uint32_t out_idx : group.output_indices) {
                const CompiledStageOutput& output = stage.outputs[out_idx];
                ss << "    out" << out_idx << "_packet_data[" << pack << "] = "
                   << vector_storage_conversion(storage_dtype_vector,
                                                refWithSuffix(output.local_node_idx, suffix),
                                                vector_compute_dtype)
                   << ";\n";
            }
            ss << "\n";
        }

        emitPacketStoreStage(ss, "    ", packet_outputs, packet_scalars, "vector_packet", all_lanes_valid);
        ss << "  }\n\n";
    }

    ss << "}\n";
    return ss.str();
}

static std::string emitWideScalarSpecializedBroadcast(const CompiledExecutionStage& stage,
                                                            const std::vector<SpecializedBroadcastGroup>& groups,
                                                            const std::string& kernel_name,
                                                            uint32_t packet_scalars) {
    const uint32_t selected_packet_scalars = wideScalarSpecializedBroadcastElementsPerThread(stage, groups);
    if (selected_packet_scalars <= 1u || selected_packet_scalars != packet_scalars) {
        throw runtime_error("emitWideScalarSpecializedBroadcast called with an ineligible packet width.");
    }

    // Serves dense stages (active extent = group capacity) and device-ragged stages.
    const std::optional<RaggedValuewiseExtentEmissionSpec> ragged_extent = findRaggedValuewiseExtentSpec(stage.expr);

    const std::unordered_set<uint32_t> structural_slots = raggedValuewiseExtentPartitionInputSlots(stage.expr);
    const std::vector<DataType> input_dtypes = collectInputSlotDTypes(stage.expr);
    const std::vector<DataType> output_dtypes = collectOutputDTypes(stage);
    const bool use_uint32_index_math = groupsSupportUInt32IndexMath(groups);
    const std::string index_type = emittedIndexType(use_uint32_index_math);

    std::ostringstream ss;
    emitRequiredHeaders(stage.expr, ss);
    emitKernelSignature(ss, stage.expr, input_dtypes, scalarStorageTypes(output_dtypes), kernel_name, KernelPointerAliasing::MayAlias);

    emitWideBroadcastActiveValuesPrologue(ss, ragged_extent, index_type, use_uint32_index_math);

    for (uint32_t g = 0; g < groups.size(); ++g) {
        const SpecializedBroadcastGroup& group = groups[g];
        const std::vector<uint32_t> required_nodes = orderedRequiredNodesForGroup(stage, group.output_indices);
        std::unordered_map<uint32_t, size_t> used_index_by_slot;
        used_index_by_slot.reserve(group.used_input_slots.size());
        for (size_t used_i = 0; used_i < group.used_input_slots.size(); ++used_i) {
            used_index_by_slot.emplace(group.used_input_slots[used_i], used_i);
        }
        std::vector<size_t> all_used_indices(group.used_input_slots.size());
        std::iota(all_used_indices.begin(), all_used_indices.end(), 0);

        emitWideBroadcastGroupPacketLoopHeader(ss, ragged_extent, group, g, packet_scalars, index_type, use_uint32_index_math);

        for (uint32_t input_slot : group.used_input_slots) {
            ss << "    " << index_type << " in" << input_slot << "_offset_base = "
               << emitUnsignedLiteral(0, use_uint32_index_math) << ";\n";
        }
        if (!group.active_axes.empty()) {
            emitSpecializedBroadcastOffsetMath(
                ss, group, all_used_indices, "scalar_base", "_base", "    ", use_uint32_index_math);
        }
        ss << "\n";

        // Packets never straddle the active extent (row widths are packet
        // multiples), but a native-vector operand or the output can be a storage
        // alias whose packet address is not chunk aligned; predicate the vector
        // access on this packet's actual addresses.
        const PacketAccesses packets =
            buildBroadcastGroupPacketAccesses(ss, group, input_dtypes, output_dtypes, packet_scalars, "    ");
        const std::vector<PacketTensorAccess>& packet_inputs = packets.inputs;
        const std::vector<PacketTensorAccess>& packet_outputs = packets.outputs;
        const std::vector<std::pair<std::string, uint64_t>>& packet_addresses = packets.addresses;
        const std::vector<std::string>& input_chunk_types = packets.input_chunk_types;
        const std::vector<std::string>& output_chunk_types = packets.output_chunk_types;
        const auto all_lanes_valid = [](uint32_t) { return std::string{}; };
        ss << "    const bool vector_packet = " << emitPacketAlignmentPredicate(packet_addresses) << ";\n";
        emitPacketLoadStage(ss, "    ", packet_inputs, packet_scalars, "vector_packet", all_lanes_valid);
        for (size_t i = 0; i < packet_inputs.size(); ++i) {
            const PacketTensorAccess& in = packet_inputs[i];
            if (!(in.chunk_type == "float4" && in.scalar_type == "float")) {
                ss << "    const " << in.scalar_type << "* " << in.chunk_var << "_data = reinterpret_cast<const " << in.scalar_type << "*>(&"
                   << in.chunk_var << ");\n";
            }
        }
        for (const PacketTensorAccess& out : packet_outputs) {
            ss << "    " << out.chunk_type << " " << out.chunk_var << ";\n";
            if (!(out.chunk_type == "float4" && out.scalar_type == "float")) {
                ss << "    " << out.scalar_type << "* " << out.chunk_var << "_data = reinterpret_cast<" << out.scalar_type << "*>(&"
                   << out.chunk_var << ");\n";
            }
        }
        ss << "\n";

        std::vector<uint32_t> fp8_chunk_slots;
        for (size_t used_i = 0; used_i < group.used_input_slots.size(); ++used_i) {
            const uint32_t slot = group.used_input_slots[used_i];
            if (group.used_input_load_kinds[used_i] == SpecializedInputLoadKind::NativeVector && isFp8DType(input_dtypes.at(slot))) {
                fp8_chunk_slots.push_back(slot);
            }
        }
        const Fp8LanePairing fp8_pairing =
            planFp8LanePairing(stage.expr, stage.outputs, group.output_indices, fp8_chunk_slots, packet_scalars);
        emitFp8PairedInputDecode(
            ss, "    ", fp8_pairing, input_dtypes, [](uint32_t slot) { return "in" + std::to_string(slot) + "_packet"; }, packet_scalars);
        if (!fp8_pairing.decoded_slots.empty()) {
            ss << "\n";
        }

        for (uint32_t lane = 0; lane < packet_scalars; ++lane) {
            const std::string suffix = "_rmp_l" + std::to_string(lane);
            const std::string lane_idx = "scalar_base + " + emitUnsignedLiteral(lane, use_uint32_index_math);

            auto input_value = [&](uint32_t input_slot) -> std::string {
                if (fp8_pairing.decoded_slots.contains(input_slot)) {
                    return fp8DecodedLaneExpr(fp8_pairing, input_slot, lane);
                }
                const auto used_it = used_index_by_slot.find(input_slot);
                if (used_it == used_index_by_slot.end()) {
                    throw runtime_error("wide-scalar ragged broadcast node references an input outside its broadcast group.");
                }
                const size_t used_i = used_it->second;
                const DataType input_dtype = input_dtypes.at(input_slot);
                const uint64_t inner_stride = specializedBroadcastInnermostInputStride(group, used_i);
                if (group.used_input_load_kinds[used_i] == SpecializedInputLoadKind::NativeVector) {
                    const std::string& chunk_type = input_chunk_types.at(input_slot);
                    const std::string chunk_data = (chunk_type == "float4" && input_dtype == DataType::FP32)
                                                       ? std::string{}
                                                       : "in" + std::to_string(input_slot) + "_packet_data";
                    return emitChunkLaneReadExpr("in" + std::to_string(input_slot) + "_packet",
                                                 chunk_type,
                                                 input_dtype,
                                                 std::to_string(lane),
                                                 chunk_data);
                }
                if (inner_stride == 0ULL) {
                    return "in" + std::to_string(input_slot) + "_packet_scalar";
                }
                return "in" + std::to_string(input_slot) + "[in" + std::to_string(input_slot) + "_offset_base + " +
                       emitUnsignedLiteral(static_cast<uint64_t>(lane) * inner_stride, use_uint32_index_math) + "]";
            };

            for (uint32_t node_idx : required_nodes) {
                const ExprNode& node = fp8_pairing.lane_expr.nodes[node_idx];
                if ((node.op == ExprOp::INPUT && structural_slots.contains(node.input_slot)) ||
                    !shouldEmitScalarNodeDefinition(fp8_pairing.lane_expr, node_idx)) {
                    continue;
                }
                emitScalarNodeSuffixed(ss, fp8_pairing.lane_expr, node_idx, lane_idx, suffix, "    ", "", 0, input_value, &group);
            }

            for (uint32_t out_idx : group.output_indices) {
                const CompiledStageOutput& output = stage.outputs[out_idx];
                const DataType output_dtype = output_dtypes.at(out_idx);
                if (fp8_pairing.paired_outputs[out_idx]) {
                    if (lane % 2 == 1) {
                        emitFp8PairedOutputStore(ss,
                                                 "    ",
                                                 fp8_pairing,
                                                 output,
                                                 output_dtype,
                                                 "out" + std::to_string(out_idx) + "_packet",
                                                 lane,
                                                 "_rmp_l" + std::to_string(lane - 1),
                                                 suffix,
                                                 out_idx);
                    }
                    continue;
                }
                const std::string& chunk_type = output_chunk_types[out_idx];
                const std::string chunk_data = (chunk_type == "float4" && output_dtype == DataType::FP32)
                                                   ? std::string{}
                                                   : "out" + std::to_string(out_idx) + "_packet_data";
                ss << emitChunkLaneWriteStmt("out" + std::to_string(out_idx) + "_packet",
                                             chunk_type,
                                             output_dtype,
                                             lane,
                                             emitResolvedScalarValueExprSuffixed(fp8_pairing.lane_expr, output.local_node_idx, output_dtype, suffix),
                                             "    ",
                                             chunk_data);
            }
            ss << "\n";
        }

        emitPacketStoreStage(ss, "    ", packet_outputs, packet_scalars, "vector_packet", all_lanes_valid);
        ss << "  }\n\n";
    }

    ss << "}\n";
    return ss.str();
}

static std::string emitVector2SpecializedBroadcast(const CompiledExecutionStage& stage,
                                                   const std::vector<SpecializedBroadcastGroup>& groups,
                                                   DataType storage_dtype_kind,
                                                   DataType vector_compute_dtype,
                                                   const std::string& kernel_name) {
    std::ostringstream ss;

    std::string compute_dtype_vector;
    std::string storage_dtype;
    std::string storage_dtype_vector;

    if (!supportsVectorizedComputeDTypeForStorage(storage_dtype_kind, vector_compute_dtype)) {
        throw runtime_error("emitVector2SpecializedBroadcast called with unsupported storage/compute dtype combination.");
    }

    if (vector_compute_dtype == DataType::BF16) {
        compute_dtype_vector = "__nv_bfloat162";
    } else if (vector_compute_dtype == DataType::FP16) {
        compute_dtype_vector = "half2";
    } else {
        throw runtime_error("emitVector2SpecializedBroadcast called with non-vectorizable compute dtype.");
    }

    if (storage_dtype_kind == DataType::BF16) {
        storage_dtype = "__nv_bfloat16";
        storage_dtype_vector = "__nv_bfloat162";
        emitCudaFp16Header(ss);
        emitCudaBf16Header(ss);
    } else if (storage_dtype_kind == DataType::FP16) {
        storage_dtype = "half";
        storage_dtype_vector = "half2";
        emitCudaFp16Header(ss);
    } else if (storage_dtype_kind == DataType::FP8_E4M3) {
        storage_dtype = "__nv_fp8_e4m3";
        storage_dtype_vector = "__nv_fp8x2_e4m3";
        emitCudaFp16Header(ss);
        if (vector_compute_dtype == DataType::BF16) {
            emitCudaBf16Header(ss);
        }
        emitCudaFp8Header(ss);
        emitFp8E4M3SatfiniteHelpers(ss);
    } else if (storage_dtype_kind == DataType::FP8_E5M2) {
        storage_dtype = "__nv_fp8_e5m2";
        storage_dtype_vector = "__nv_fp8x2_e5m2";
        emitCudaFp16Header(ss);
        if (vector_compute_dtype == DataType::BF16) {
            emitCudaBf16Header(ss);
        }
        emitCudaFp8Header(ss);
        emitFp8E5M2SatfiniteHelpers(ss);
    } else {
        throw runtime_error("emitVector2SpecializedBroadcast called with non-vectorizable storage dtype.");
    }

    const bool use_uint32_index_math = groupsSupportUInt32IndexMath(groups);
    const std::string index_type = emittedIndexType(use_uint32_index_math);
    const std::vector<DataType> input_dtypes = collectInputSlotDTypes(stage.expr);
    emitDeviceMathIncludeIfUsed(stage.expr, ss);

    emitKernelSignature(ss, stage.expr, input_dtypes, std::vector<std::string>(stage.outputs.size(), storage_dtype), kernel_name, KernelPointerAliasing::MayAlias);

    const uint32_t storage_vector_alignment = scalarStorageTypeSizeBytes(storage_dtype_kind) * 2u;
    ss << "  " << index_type << " idx = " << emitFlatThreadIndexExpr(use_uint32_index_math) << ";\n\n";

    for (uint32_t g = 0; g < groups.size(); ++g) {
        const SpecializedBroadcastGroup& group = groups[g];
        const std::vector<uint32_t> required_nodes = orderedRequiredNodesForGroup(stage, group.output_indices);
        const uint64_t packed_numel = (group.numel + 1ULL) >> 1;

        std::vector<size_t> all_used_indices;
        std::vector<size_t> scalar_pack_indices;
        std::unordered_map<uint32_t, SpecializedInputLoadKind> input_load_kind_by_slot;

        all_used_indices.reserve(group.used_input_slots.size());
        scalar_pack_indices.reserve(group.used_input_slots.size());

        for (size_t used_i = 0; used_i < group.used_input_slots.size(); ++used_i) {
            all_used_indices.push_back(used_i);
            input_load_kind_by_slot.emplace(group.used_input_slots[used_i], group.used_input_load_kinds[used_i]);

            if (group.used_input_load_kinds[used_i] == SpecializedInputLoadKind::ScalarPack) {
                scalar_pack_indices.push_back(used_i);
            }
        }

        const bool any_scalar_pack = !scalar_pack_indices.empty();

        ss << "  if (idx < " << emitUnsignedLiteral(packed_numel, use_uint32_index_math) << ") {\n";
        ss << "    const " << index_type << " idx0 = idx << 1;\n";

        if (any_scalar_pack) {
            ss << "    const " << index_type << " idx1 = idx0 + " << emitUnsignedLiteral(1, use_uint32_index_math) << ";\n";
        }

        for (uint32_t input_slot : group.used_input_slots) {
            ss << "    " << index_type << " in" << input_slot << "_offset0 = " << emitUnsignedLiteral(0, use_uint32_index_math) << ";\n";
        }
        for (size_t used_i : scalar_pack_indices) {
            const uint32_t input_slot = group.used_input_slots[used_i];
            ss << "    " << index_type << " in" << input_slot << "_offset1 = " << emitUnsignedLiteral(0, use_uint32_index_math) << ";\n";
        }

        ss << "\n";
        if (!group.active_axes.empty()) {
            emitSpecializedBroadcastOffsetMath(ss, group, all_used_indices, "idx0", "0", "    ", use_uint32_index_math);
            ss << "\n";

            if (any_scalar_pack) {
                emitSpecializedBroadcastOffsetMath(ss, group, scalar_pack_indices, "idx1", "1", "    ", use_uint32_index_math);
                ss << "\n";
            }
        }

        const std::unordered_set<uint32_t> required_node_set(required_nodes.begin(), required_nodes.end());
        emitVector2NodeDefinitionsForSuffix(
            ss,
            stage.expr,
            vector_compute_dtype,
            storage_dtype_vector,
            "",
            "    ",
            {},
            {},
            /*input_slot_value_is_compute=*/false,
            [&](uint32_t node_idx) { return required_node_set.contains(node_idx); },
            [&](uint32_t node_idx) {
                const ExprNode& n = stage.expr.nodes[node_idx];
                const uint32_t slot = n.input_slot;
                const auto kind_it = input_load_kind_by_slot.find(slot);
                if (kind_it == input_load_kind_by_slot.end()) {
                    throw std::runtime_error("Missing input load kind for specialized vector broadcast input.");
                }

                if (kind_it->second == SpecializedInputLoadKind::NativeVector) {
                    const std::string base = "in" + std::to_string(slot);
                    const std::string offset0 = "in" + std::to_string(slot) + "_offset0";
                    // A strided storage alias can preserve unit inner stride while
                    // shifting the visible base by one scalar. Such an address is
                    // valid for scalar access but can be misaligned for half2 /
                    // bfloat162 / fp8x2. Preserve the native vector load for the
                    // ordinary aligned case and fall back to two adjacent scalar
                    // loads when the runtime address does not meet vector alignment.
                    ss << "    const bool in" << slot << "_native_aligned = "
                       << "((reinterpret_cast<unsigned long long>(" << base << " + " << offset0 << ") & "
                       << (storage_vector_alignment - 1u) << "ULL) == 0ULL);\n";
                    ss << "    " << compute_dtype_vector << " t" << node_idx << " = in" << slot << "_native_aligned ? "
                       << emitVector2BroadcastNativeLoad(storage_dtype_vector, base, offset0, vector_compute_dtype) << " : "
                       << emitVector2BroadcastPackLoad(storage_dtype,
                                                       base + "[" + offset0 + "]",
                                                       base + "[" + offset0 + " + 1]",
                                                       vector_compute_dtype)
                       << ";\n";
                } else {
                    const std::string var0 = "in" + std::to_string(slot) + "[in" + std::to_string(slot) + "_offset0]";
                    const std::string var1 = "in" + std::to_string(slot) + "[in" + std::to_string(slot) + "_offset1]";
                    ss << "    " << compute_dtype_vector << " t" << node_idx << " = "
                       << emitVector2BroadcastPackLoad(storage_dtype, var0, var1, vector_compute_dtype) << ";\n";
                }
            });
        ss << "\n";
        for (uint32_t out_idx : group.output_indices) {
            const CompiledStageOutput& output = stage.outputs[out_idx];
            const std::string packed_value = "out" + std::to_string(out_idx) + "_packed";
            ss << "    const " << storage_dtype_vector << " " << packed_value << " = "
               << vector_storage_conversion(storage_dtype_vector, CudaSourceEmitter::ref(output.local_node_idx), vector_compute_dtype) << ";\n";
            // With an odd element count the final pair owns one valid lane. The
            // packed store would write one element past the output, which is live
            // storage when the output is a view, so that pair takes the masked path.
            const std::string odd_tail_guard =
                (group.numel % 2ULL) != 0ULL
                    ? " && (idx0 + " + emitUnsignedLiteral(1, use_uint32_index_math) + " < " +
                          emitUnsignedLiteral(group.numel, use_uint32_index_math) + ")"
                    : std::string{};
            ss << "    const bool out" << out_idx << "_native_aligned = "
               << "((reinterpret_cast<unsigned long long>(out" << out_idx << " + idx0) & "
               << (storage_vector_alignment - 1u) << "ULL) == 0ULL)" << odd_tail_guard << ";\n";
            ss << "    if (out" << out_idx << "_native_aligned) {\n";
            ss << "      *reinterpret_cast<" << storage_dtype_vector << "*>(out" << out_idx << " + idx0) = "
               << packed_value << ";\n";
            ss << "    } else {\n";
            ss << "      const " << storage_dtype << "* out" << out_idx
               << "_packed_scalars = reinterpret_cast<const " << storage_dtype << "*>(&" << packed_value << ");\n";
            ss << "      out" << out_idx << "[idx0] = out" << out_idx << "_packed_scalars[0];\n";
            ss << "      if (idx0 + " << emitUnsignedLiteral(1, use_uint32_index_math) << " < "
               << emitUnsignedLiteral(group.numel, use_uint32_index_math) << ") {\n";
            ss << "        out" << out_idx << "[idx0 + " << emitUnsignedLiteral(1, use_uint32_index_math)
               << "] = out" << out_idx << "_packed_scalars[1];\n";
            ss << "      }\n";
            ss << "    }\n";
        }

        ss << "  }\n\n";
    }

    ss << "}\n";
    return ss.str();
}


// Address-alignment conjunction for a packed access of `pack_type` at
// in<slot> + <index_expr> for every listed input. The element index being a pack
// multiple is not enough: runtime tensors can be storage aliases whose base is
// only element aligned.
static std::string emitInputsPackAddressAligned(const std::vector<uint32_t>& input_slots,
                                                const std::string& index_expr,
                                                const std::string& pack_type) {
    std::string predicate;
    for (uint32_t slot : input_slots) {
        predicate += " && ((reinterpret_cast<unsigned long long>(in" + std::to_string(slot) + " + " + index_expr + ") % sizeof(" +
                     pack_type + ")) == 0ULL)";
    }
    return predicate;
}

static std::vector<uint32_t> tensorInputSlots(const PhysicalExpression& expr) {
    std::vector<uint32_t> slots;
    for (uint32_t i = 0; i < expr.inputs.size(); ++i) {
        if (expr.inputs[i].kind == NamedInput::Kind::Tensor) slots.push_back(i);
    }
    return slots;
}

static bool isStrengthReduciblePow(const PhysicalExpression& expr, const ExprNode& node) {
    if (node.op != ExprOp::POW || node.rhs >= expr.nodes.size()) {
        return false;
    }
    double exponent = 0.0;
    return tryGetEmitterConstantValue(expr, node.rhs, exponent) && (exponent == 2.0 || exponent == 1.0);
}

static bool expressionHasStrengthReductions(const PhysicalExpression& expr) {
    return std::any_of(expr.nodes.begin(), expr.nodes.end(), [&](const ExprNode& node) { return isStrengthReduciblePow(expr, node); });
}

static void applyStrengthReductions(PhysicalExpression& expr) {
    for (ExprNode& node : expr.nodes) {
        if (!isStrengthReduciblePow(expr, node)) {
            continue;
        }
        double exponent = 0.0;
        tryGetEmitterConstantValue(expr, node.rhs, exponent);
        node.op = ExprOp::MUL;
        if (exponent == 2.0) {
            node.rhs = node.lhs;
        }
        // exponent == 1.0 keeps rhs: the constant-one operand.
    }
}

// The tiled-transpose kernels' headers, signature (inputs, out0, numRows, numCols, batchCount) and the batch and row tile
// of this block.
static void emitTiledTransposeKernelPrologue(std::ostringstream& ss,
                                             const PhysicalExpression& expr,
                                             const std::vector<DataType>& input_dtypes,
                                             const std::string& kernel_name,
                                             const std::string& output_type,
                                             const std::string& index_type) {
    emitRequiredHeaders(expr, ss);
    emitSharedTransposeWordHelpers(ss);
    ss << "#define TILE_DIM 32\n";
    ss << "#define BLOCK_ROWS 8\n\n";
    emitKernelSignature(ss, expr, input_dtypes, {output_type}, kernel_name, KernelPointerAliasing::Restrict, index_type + " numRows, " + index_type + " numCols, " + index_type + " batchCount");
    ss << "  const " << index_type << " rowTiles = (numRows + static_cast<" << index_type << ">(TILE_DIM) - 1) / static_cast<" << index_type
       << ">(TILE_DIM);\n";
    ss << "  const " << index_type << " flatBlockY = static_cast<" << index_type << ">(blockIdx.y)"
       << " + static_cast<" << index_type << ">(blockIdx.z) * static_cast<" << index_type << ">(gridDim.y);\n";
    ss << "  const " << index_type << " batchIdx = flatBlockY / rowTiles;\n";
    ss << "  if (batchIdx >= batchCount) return;\n";
    ss << "  const " << index_type << " rowTile = flatBlockY - batchIdx * rowTiles;\n";
    ss << "  const " << index_type << " matrixOffset = batchIdx * numRows * numCols;\n\n";
}

// The decoupled-line path: pack sizes, the shared tile, and the head of the read loop up to the logical column of a read
// pack. The caller writes the pack's source index and loads.
static void emitTiledTransposeDecoupledReadHeader(std::ostringstream& ss,
                                                  DataType input_dtype,
                                                  DataType output_dtype,
                                                  uint32_t read_pack_scalars,
                                                  uint32_t write_pack_scalars,
                                                  const std::string& index_type) {
    ss << "  constexpr unsigned int READ_PACK_SCALARS = " << read_pack_scalars << "U;\n";
    ss << "  constexpr unsigned int WRITE_PACK_SCALARS = " << write_pack_scalars << "U;\n";
    ss << "  constexpr unsigned int TILE_COL_SCALARS = TILE_DIM;\n";
    if (read_pack_scalars > 1) {
        ss << "  using InputPack = " << (isFp8DType(input_dtype) ? std::string("uchar4") : transposePackType(input_dtype)) << ";\n";
    }
    if (write_pack_scalars > 1) {
        ss << "  using OutputPack = " << transposePackType(output_dtype) << ";\n";
    }
    emitSharedTransposeTileDeclaration(ss, "TILE_COL_SCALARS + 1");
    ss << "  const " << index_type << " rowStart = rowTile * TILE_DIM;\n";
    ss << "  const " << index_type << " colStart = static_cast<" << index_type << ">(blockIdx.x) * TILE_COL_SCALARS;\n";
    ss << "  const unsigned int threadLinear = threadIdx.y * TILE_DIM + threadIdx.x;\n\n";

    ss << "  constexpr unsigned int READ_PACKS_PER_ROW = TILE_COL_SCALARS / READ_PACK_SCALARS;\n";
    ss << "  constexpr unsigned int READ_TASKS_PER_TILE = TILE_DIM * READ_PACKS_PER_ROW;\n";
    ss << "  for (unsigned int readTask = threadLinear; readTask < READ_TASKS_PER_TILE; readTask += TILE_DIM * BLOCK_ROWS) {\n";
    ss << "    const unsigned int localRow = readTask / READ_PACKS_PER_ROW;\n";
    ss << "    const unsigned int localReadPackCol = readTask - localRow * READ_PACKS_PER_ROW;\n";
    ss << "    const " << index_type << " logicalRow = rowStart + static_cast<" << index_type << ">(localRow);\n";
    ss << "    const " << index_type << " logicalColBase = colStart + static_cast<" << index_type
       << ">(localReadPackCol) * READ_PACK_SCALARS;\n";
}

// The decoupled-line path from the end of the read loop to the end of the kernel: the barrier, then the transposed
// writes from the tile, packed where aligned.
static void emitTiledTransposeDecoupledWritePhase(std::ostringstream& ss,
                                                  const std::string& output_type,
                                                  uint32_t write_pack_scalars,
                                                  const std::string& index_type,
                                                  bool use_uint32_index_math) {
    ss << "  }\n\n";
    ss << "  __syncthreads();\n\n";

    ss << "  constexpr unsigned int WRITE_PACKS_PER_ROW = TILE_DIM / WRITE_PACK_SCALARS;\n";
    ss << "  constexpr unsigned int WRITE_TASKS_PER_TILE = TILE_COL_SCALARS * WRITE_PACKS_PER_ROW;\n";
    ss << "  for (unsigned int writeTask = threadLinear; writeTask < WRITE_TASKS_PER_TILE; writeTask += TILE_DIM * BLOCK_ROWS) {\n";
    ss << "    const unsigned int localOutRow = writeTask / WRITE_PACKS_PER_ROW;\n";
    ss << "    const unsigned int localOutPackCol = writeTask - localOutRow * WRITE_PACKS_PER_ROW;\n";
    ss << "    const " << index_type << " outputRow = colStart + static_cast<" << index_type << ">(localOutRow);\n";
    ss << "    const " << index_type << " outputColBase = rowStart + static_cast<" << index_type
       << ">(localOutPackCol) * WRITE_PACK_SCALARS;\n";
    if (write_pack_scalars > 1) {
        ss << "    OutputPack output_pack{};\n";
        ss << "    " << output_type << "* output_pack_data = reinterpret_cast<" << output_type << "*>(&output_pack);\n";
        ss << "    for (unsigned int lane = 0; lane < WRITE_PACK_SCALARS; ++lane) {\n";
        ss << "      const " << index_type << " outputCol = outputColBase + static_cast<" << index_type << ">(lane);\n";
        ss << "      if (outputRow < numCols && outputCol < numRows) {\n";
        ss << "        output_pack_data[lane] = thor_unpack_transpose_word<" << output_type
           << ">(tile[localOutPackCol * WRITE_PACK_SCALARS + lane][localOutRow]);\n";
        ss << "      }\n";
        ss << "    }\n";
        ss << "    const " << index_type << " out_base_idx = matrixOffset + outputRow * numRows + outputColBase;\n";
        ss << "    const bool outputPackedStoreOk = (outputRow < numCols) && (outputColBase + WRITE_PACK_SCALARS <= numRows) &&\n";
        ss << "                                     ((out_base_idx % WRITE_PACK_SCALARS) == "
           << emitUnsignedLiteral(0, use_uint32_index_math)
           << ") && ((reinterpret_cast<unsigned long long>(out0 + out_base_idx) % sizeof(OutputPack)) == 0ULL);\n";
        ss << "    if (outputPackedStoreOk) {\n";
        ss << "      OutputPack* out_ptr = reinterpret_cast<OutputPack*>(out0 + out_base_idx);\n";
        ss << "      *out_ptr = output_pack;\n";
        ss << "    } else if (outputRow < numCols) {\n";
        ss << "      for (unsigned int lane = 0; lane < WRITE_PACK_SCALARS; ++lane) {\n";
        ss << "        const " << index_type << " outputCol = outputColBase + static_cast<" << index_type << ">(lane);\n";
        ss << "        if (outputCol < numRows) {\n";
        ss << "          out0[matrixOffset + outputRow * numRows + outputCol] = output_pack_data[lane];\n";
        ss << "        }\n";
        ss << "      }\n";
        ss << "    }\n";
    } else {
        ss << "    if (outputRow < numCols && outputColBase < numRows) {\n";
        ss << "      out0[matrixOffset + outputRow * numRows + outputColBase] = thor_unpack_transpose_word<" << output_type
           << ">(tile[localOutPackCol][localOutRow]);\n";
        ss << "    }\n";
    }
    ss << "  }\n";
    ss << "}\n";
}

// The packed low-precision path's store phase, up to the gathered output pack. The caller writes out_base_idx.
static void emitTiledTransposePackedStoreHead(std::ostringstream& ss,
                                              const std::string& output_type,
                                              const std::string& index_type) {
    ss << "  __syncthreads();\n\n";
    ss << "  constexpr unsigned int PACKED_OUTPUT_COLS_PER_TILE = TILE_DIM / PACK_SCALARS;\n";
    ss << "  constexpr unsigned int PACKED_STORES_PER_TILE = TILE_COL_SCALARS * PACKED_OUTPUT_COLS_PER_TILE;\n";
    ss << "  const unsigned int threadLinear = threadIdx.y * TILE_DIM + threadIdx.x;\n";
    ss << "  for (unsigned int packedStore = threadLinear; packedStore < PACKED_STORES_PER_TILE; packedStore += TILE_DIM * BLOCK_ROWS) "
          "{\n";
    ss << "    const unsigned int localOutRow = packedStore / PACKED_OUTPUT_COLS_PER_TILE;\n";
    ss << "    const unsigned int localOutPackCol = packedStore - localOutRow * PACKED_OUTPUT_COLS_PER_TILE;\n";
    ss << "    const unsigned int inputPackCol = localOutRow / PACK_SCALARS;\n";
    ss << "    const unsigned int inputColLane = localOutRow - inputPackCol * PACK_SCALARS;\n";
    ss << "    const " << index_type << " outputRow = colStart + localOutRow;\n";
    ss << "    const " << index_type << " outputColBase = rowStart + static_cast<" << index_type
       << ">(localOutPackCol) * PACK_SCALARS;\n";
    emitPackedTransposeTileLaneGather(ss, output_type);
}

// The packed low-precision path's store of the output pack at out_base_idx (one packed store where aligned, else per lane),
// to the end of the kernel.
static void emitTiledTransposePackedStoreTail(std::ostringstream& ss,
                                              const std::string& index_type,
                                              bool use_uint32_index_math) {
    ss << "    const bool outputPackedStoreOk = (outputRow < numCols) && (outputColBase + PACK_SCALARS <= numRows) &&\n";
    ss << "                                     ((out_base_idx % PACK_SCALARS) == " << emitUnsignedLiteral(0, use_uint32_index_math)
       << ") && ((reinterpret_cast<unsigned long long>(out0 + out_base_idx) % sizeof(Pack)) == 0ULL);\n";
    ss << "    if (outputPackedStoreOk) {\n";
    ss << "      Pack* out_ptr = reinterpret_cast<Pack*>(out0 + out_base_idx);\n";
    ss << "      *out_ptr = output_pack;\n";
    ss << "    } else if (outputRow < numCols) {\n";
    ss << "      for (unsigned int lane = 0; lane < PACK_SCALARS; ++lane) {\n";
    ss << "        const " << index_type << " outputCol = outputColBase + lane;\n";
    ss << "        if (outputCol < numRows) {\n";
    ss << "          out0[matrixOffset + outputRow * numRows + outputCol] = output_scalar[lane];\n";
    ss << "        }\n";
    ss << "      }\n";
    ss << "    }\n";
    ss << "  }\n";
    ss << "}\n";
}

static std::string emitTiledTransposeMaterializedFused(const PhysicalExecutionStage& stage,
                                                       const std::string& kernel_name,
                                                       bool use_uint32_index_math) {
    requireNoDropOut(stage.expr, "a fused transposed materialization");
    if (stage.kind != PhysicalExecutionStage::Kind::FusedKernel) {
        throw runtime_error("emitTiledTransposeMaterializedFused called on non-fused stage.");
    }
    const CompiledStageOutput& output = requireSingleTransposedMaterializedOutput(stage);

    const std::vector<DataType> input_dtypes = collectInputSlotDTypes(stage.expr);
    const DataType output_dtype = requireNodeOutputDType(stage.expr.nodes[output.local_node_idx]);
    if (scalarStorageTypeSizeBytes(output_dtype) > sizeof(unsigned int)) {
        throw runtime_error("Tiled transpose shared-memory swizzle currently supports output scalar storage types up to 32 bits.");
    }
    const std::string output_type = scalarStorageType(output_dtype);
    const std::optional<DataType> maybe_vectorized_dtype = CudaSourceEmitter::getVectorizedStageStorageDType(stage);
    const std::optional<DataType> maybe_vectorized_compute_dtype =
        maybe_vectorized_dtype.has_value() ? getVectorizedStageComputeDTypeImpl(stage.expr, maybe_vectorized_dtype.value()) : std::nullopt;
    const std::optional<DataType> maybe_tensor_input_dtype = getSingleTensorInputStorageDType(stage.expr, input_dtypes);
    const bool emit_packed_low_precision_path = transposePackScalars(output_dtype) > 1;
    const bool emit_homogeneous_packed_vectorized_path =
        maybe_vectorized_dtype.has_value() && maybe_vectorized_dtype.value() == output_dtype && transposePackScalars(output_dtype) > 1;
    const bool emit_mixed_two_byte_float2_path =
        maybe_tensor_input_dtype.has_value() &&
        supportsMixedTwoByteFloat2TransposedVectorization(stage.expr, maybe_tensor_input_dtype.value(), output_dtype);
    const std::optional<DataType> maybe_mixed_fp8_vector_compute_dtype =
        maybe_tensor_input_dtype.has_value()
            ? mixedFp8TransposedVectorComputeDType(stage.expr, maybe_tensor_input_dtype.value(), output_dtype)
            : std::nullopt;
    const bool emit_mixed_fp8_vectorized_path = maybe_mixed_fp8_vector_compute_dtype.has_value();
    const bool emit_cross_width_float2_path =
        maybe_tensor_input_dtype.has_value() &&
        supportsFloat2TransposedVectorization(stage.expr, maybe_tensor_input_dtype.value(), output_dtype);
    const bool emit_cross_width_half2_path =
        maybe_tensor_input_dtype.has_value() &&
        supportsHalf2TransposedVectorization(stage.expr, maybe_tensor_input_dtype.value(), output_dtype);
    const bool emit_packed_vectorized_path = emit_homogeneous_packed_vectorized_path || emit_mixed_two_byte_float2_path ||
                                             emit_mixed_fp8_vectorized_path || emit_cross_width_float2_path ||
                                             emit_cross_width_half2_path;
    const bool emit_decoupled_line_vectorized_path = shouldUseDecoupledLineVectorizedTranspose(maybe_tensor_input_dtype, output_dtype);
    const std::string index_type = emittedIndexType(use_uint32_index_math);
    std::ostringstream ss;
    emitTiledTransposeKernelPrologue(ss, stage.expr, input_dtypes, kernel_name, output_type, index_type);

    if (emit_decoupled_line_vectorized_path) {
        const DataType input_dtype = maybe_tensor_input_dtype.value();
        const uint32_t read_pack_scalars = transposePackScalars(input_dtype);
        const uint32_t write_pack_scalars = transposePackScalars(output_dtype);
        const std::string input_type = scalarStorageType(input_dtype);

        emitTiledTransposeDecoupledReadHeader(ss, input_dtype, output_dtype, read_pack_scalars, write_pack_scalars, index_type);
        ss << "    const " << index_type << " idx_base = matrixOffset + logicalRow * numCols + logicalColBase;\n";

        auto emit_flat_scalar_lanes = [&](const std::string& base_indent, const std::string& idx_expr_base, bool use_loaded_chunks) {
            if (use_loaded_chunks && isFp8DType(input_dtype)) {
                // Decode each loaded FP8 chunk as two fp8x2 pairs (one conversion per pair) and
                // run the lanes on the exact FP32 values. Lanes are unrolled with constant indices,
                // so neither the chunk nor the decoded pairs are ever indexed by a runtime lane.
                const Fp8LanePairing fp8_pairing =
                    planFp8LanePairing(stage.expr, stage.outputs, {0u}, tensorInputSlots(stage.expr), read_pack_scalars);
                emitFp8PairedInputDecode(
                    ss, base_indent, fp8_pairing, input_dtypes, [](uint32_t slot) { return "in" + std::to_string(slot) + "_chunk"; },
                    read_pack_scalars);
                for (uint32_t lane = 0; lane < read_pack_scalars; ++lane) {
                    const std::string suffix = "_dl" + std::to_string(lane);
                    const std::string lane_literal = emitUnsignedLiteral(lane, use_uint32_index_math);
                    ss << base_indent << "{\n";
                    ss << base_indent << "  const unsigned int LANE = " << lane << "U;\n";
                    ss << base_indent << "  const unsigned int LOCAL_COL = localReadPackCol * READ_PACK_SCALARS + LANE;\n";
                    const std::string lane_idx_expr = idx_expr_base + " + " + lane_literal;
                    auto input_value = [&](uint32_t input_slot) -> std::string {
                        if (fp8_pairing.decoded_slots.contains(input_slot)) {
                            return fp8DecodedLaneExpr(fp8_pairing, input_slot, lane);
                        }
                        return emitFp8PackLaneMemberExpr("in" + std::to_string(input_slot) + "_chunk", lane, input_dtype);
                    };
                    for (uint32_t node_idx = 0; node_idx < fp8_pairing.lane_expr.nodes.size(); ++node_idx) {
                        if (!shouldEmitScalarNodeDefinition(fp8_pairing.lane_expr, node_idx)) {
                            continue;
                        }
                        emitScalarNodeSuffixed(
                            ss, fp8_pairing.lane_expr, node_idx, lane_idx_expr, suffix, base_indent + "  ", "", 0, input_value);
                    }
                    ss << base_indent << "  tile[localRow][LOCAL_COL] = thor_pack_transpose_word<" << output_type << ">("
                       << emitResolvedScalarValueExprSuffixed(fp8_pairing.lane_expr, output.local_node_idx, output_dtype, suffix)
                       << ");\n";
                    ss << base_indent << "}\n";
                }
                return;
            }

            if (!use_loaded_chunks && isFp8DType(input_dtype)) {
                for (uint32_t lane = 0; lane < read_pack_scalars; ++lane) {
                    const std::string suffix = "_dls" + std::to_string(lane);
                    const std::string lane_literal = emitUnsignedLiteral(lane, use_uint32_index_math);
                    ss << base_indent << "{\n";
                    ss << base_indent << "  const unsigned int LANE = " << lane << "U;\n";
                    ss << base_indent << "  const unsigned int LOCAL_COL = localReadPackCol * READ_PACK_SCALARS + LANE;\n";
                    ss << base_indent << "  const " << index_type << " logicalCol = logicalColBase + " << lane_literal << ";\n";
                    ss << base_indent << "  if (logicalCol < numCols) {\n";
                    ss << base_indent << "    const " << index_type << " idx = matrixOffset + logicalRow * numCols + logicalCol;\n";
                    for (uint32_t node_idx = 0; node_idx < stage.expr.nodes.size(); ++node_idx) {
                        if (!shouldEmitScalarNodeDefinition(stage.expr, node_idx)) {
                            continue;
                        }
                        emitScalarNodeSuffixed(ss, stage.expr, node_idx, "idx", suffix, base_indent + "    ");
                    }
                    ss << base_indent << "    tile[localRow][LOCAL_COL] = thor_pack_transpose_word<" << output_type << ">("
                       << emitResolvedScalarValueExprSuffixed(stage.expr, output.local_node_idx, output_dtype, suffix) << ");\n";
                    ss << base_indent << "  }\n";
                    ss << base_indent << "}\n";
                }
                return;
            }

            const std::string suffix = use_loaded_chunks ? "_dl" : "_dls";
            ss << base_indent << "for (unsigned int laneIter = 0; laneIter < READ_PACK_SCALARS; ++laneIter) {\n";
            ss << base_indent << "  const unsigned int LANE = ((localReadPackCol + laneIter) & (READ_PACK_SCALARS - 1U));\n";
            ss << base_indent << "  const unsigned int LOCAL_COL = localReadPackCol * READ_PACK_SCALARS + LANE;\n";
            if (!use_loaded_chunks) {
                ss << base_indent << "  const " << index_type << " logicalCol = logicalColBase + static_cast<" << index_type
                   << ">(LANE);\n";
                ss << base_indent << "  if (logicalCol < numCols) {\n";
                ss << base_indent << "    const " << index_type << " idx = matrixOffset + logicalRow * numCols + logicalCol;\n";
                for (uint32_t node_idx = 0; node_idx < stage.expr.nodes.size(); ++node_idx) {
                    if (!shouldEmitScalarNodeDefinition(stage.expr, node_idx)) {
                        continue;
                    }
                    emitScalarNodeSuffixed(ss, stage.expr, node_idx, "idx", suffix, base_indent + "    ");
                }
                ss << base_indent << "    tile[localRow][LOCAL_COL] = thor_pack_transpose_word<" << output_type << ">("
                   << emitResolvedScalarValueExprSuffixed(stage.expr, output.local_node_idx, output_dtype, suffix) << ");\n";
                ss << base_indent << "  }\n";
            } else {
                const std::string lane_idx_expr = idx_expr_base + " + static_cast<" + index_type + ">(LANE)";
                for (uint32_t node_idx = 0; node_idx < stage.expr.nodes.size(); ++node_idx) {
                    if (!shouldEmitScalarNodeDefinition(stage.expr, node_idx)) {
                        continue;
                    }
                    emitScalarNodeSuffixed(ss, stage.expr, node_idx, lane_idx_expr, suffix, base_indent + "  ", "LANE", read_pack_scalars);
                }

                ss << base_indent << "  tile[localRow][LOCAL_COL] = thor_pack_transpose_word<" << output_type << ">("
                   << emitResolvedScalarValueExprSuffixed(stage.expr, output.local_node_idx, output_dtype, suffix) << ");\n";
            }
            ss << base_indent << "}\n";
        };

        if (read_pack_scalars > 1) {
            ss << "    const bool inputPackedLoadOk = (logicalRow < numRows) && (logicalColBase + READ_PACK_SCALARS <= numCols) &&\n";
            ss << "                                   ((idx_base % READ_PACK_SCALARS) == " << emitUnsignedLiteral(0, use_uint32_index_math)
               << ")" << emitInputsPackAddressAligned(tensorInputSlots(stage.expr), "idx_base", "InputPack") << ";\n";
            ss << "    if (inputPackedLoadOk) {\n";
            for (uint32_t i = 0; i < input_dtypes.size(); ++i) {
                if (stage.expr.inputs[i].kind != NamedInput::Kind::Tensor) {
                    continue;
                }
                ss << "      const InputPack in" << i << "_chunk = reinterpret_cast<const InputPack*>(in" << i << " + idx_base)[0];\n";
                if (!isFp8DType(input_dtype)) {
                    ss << "      const " << input_type << "* in" << i << "_chunk_data = reinterpret_cast<const " << input_type << "*>(&in"
                       << i << "_chunk);\n";
                }
            }
            emit_flat_scalar_lanes("      ", "idx_base", true);
            ss << "    } else if (logicalRow < numRows) {\n";
            emit_flat_scalar_lanes("      ", "idx_base", false);
            ss << "    }\n";
        } else {
            ss << "    if (logicalRow < numRows) {\n";
            emit_flat_scalar_lanes("      ", "idx_base", false);
            ss << "    }\n";
        }
        emitTiledTransposeDecoupledWritePhase(ss, output_type, write_pack_scalars, index_type, use_uint32_index_math);
        return ss.str();
    }

    if (emit_packed_low_precision_path) {
        const DataType dtype = output_dtype;
        const bool needs_input_vector_type = emit_homogeneous_packed_vectorized_path || emit_mixed_two_byte_float2_path ||
                                             emit_mixed_fp8_vectorized_path || emit_cross_width_float2_path ||
                                             emit_cross_width_half2_path;
        const DataType vector_input_dtype = needs_input_vector_type
                                                ? (maybe_tensor_input_dtype.has_value() ? maybe_tensor_input_dtype.value() : output_dtype)
                                                : output_dtype;
        const DataType vector_compute_dtype =
            emit_homogeneous_packed_vectorized_path
                ? maybe_vectorized_compute_dtype.value()
                : (emit_mixed_fp8_vectorized_path ? maybe_mixed_fp8_vector_compute_dtype.value()
                                                  : (vector_input_dtype == DataType::BF16 ? DataType::BF16 : DataType::FP16));
        const uint32_t pack_scalars = transposePackScalars(dtype);
        const uint32_t pairs_per_pack = pack_scalars / 2;
        const std::string pack_type = transposePackType(dtype);
        const std::string output_storage_dtype_vector = transposeVector2StorageType(output_dtype);
        const std::string input_storage_dtype_vector =
            needs_input_vector_type ? transposeVector2StorageType(vector_input_dtype) : output_storage_dtype_vector;

        // FP8 inputs: the thread's 4-lane input chunk is one 4-byte load (two pairs) when its actual
        // address is 4-byte aligned; runtime tensors can be element-offset views, so the address is checked.
        const bool load_fp8_input_chunk = emit_packed_vectorized_path && maybe_tensor_input_dtype.has_value() &&
                                          isFp8DType(maybe_tensor_input_dtype.value()) && pack_scalars == 4U;
        ss << "  constexpr unsigned int PACK_SCALARS = " << pack_scalars << "U;\n";
        ss << "  constexpr unsigned int TILE_COL_SCALARS = TILE_DIM * PACK_SCALARS;\n";
        ss << "  using Pack = " << pack_type << ";\n";
        if (emit_packed_vectorized_path) {
            ss << "  using OutputVec2 = " << output_storage_dtype_vector << ";\n";
            ss << "  using InputVec2 = " << input_storage_dtype_vector << ";\n";
        }
        if (load_fp8_input_chunk) {
            ss << "  using InputPack = unsigned int;\n";
        }
        // Pair PAIR of input slot `slot` on the vectorized path.
        const auto input_pair_expr = [&](uint32_t slot, const std::string& vec2_type) -> std::string {
            if (load_fp8_input_chunk) {
                return "reinterpret_cast<const " + vec2_type + "*>(&in" + std::to_string(slot) + "_chunk)[PAIR]";
            }
            return "reinterpret_cast<const " + vec2_type + "*>(in" + std::to_string(slot) + " + idx_base)[PAIR]";
        };
        ss << "  union PackRaw { unsigned int raw; Pack pack; };\n";
        emitSharedTransposeTileDeclaration(ss);
        ss << "  const " << index_type << " rowStart = rowTile * TILE_DIM;\n";
        ss << "  const " << index_type << " colStart = static_cast<" << index_type << ">(blockIdx.x) * TILE_COL_SCALARS;\n";
        ss << "  const unsigned int packedCol = threadIdx.x;\n";
        ss << "  const " << index_type << " logicalColBase = colStart + static_cast<" << index_type << ">(packedCol) * PACK_SCALARS;\n";
        if (emit_packed_vectorized_path) {
            for (uint32_t node_idx = 0; node_idx < stage.expr.nodes.size(); ++node_idx) {
                const ExprNode& node = stage.expr.nodes[node_idx];
                if (node.op != ExprOp::SCALAR_FP && node.op != ExprOp::FILL) {
                    continue;
                }
                if (emit_mixed_two_byte_float2_path || emit_cross_width_float2_path) {
                    ss << "  const float2 c" << node_idx << " = " << emitFloat2ScalarLiteral(node.scalar_fp) << ";\n";
                } else {
                    ss << "  const " << (vector_compute_dtype == DataType::BF16 ? "__nv_bfloat162" : "half2") << " c" << node_idx << " = "
                       << emitVector2ScalarLiteral(node.scalar_fp, vector_compute_dtype) << ";\n";
                }
            }
        }
        ss << "\n";

        ss << "  for (unsigned int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {\n";
        ss << "    const " << index_type << " logicalRow = rowStart + threadIdx.y + j;\n";
        ss << "    const " << index_type << " idx_base = matrixOffset + logicalRow * numCols + logicalColBase;\n";
        ss << "    const bool inputPackedLoadOk = (logicalRow < numRows) && (logicalColBase + PACK_SCALARS <= numCols) &&\n";
        ss << "                                   ((idx_base % PACK_SCALARS) == " << emitUnsignedLiteral(0, use_uint32_index_math) << ")"
           << (emit_packed_vectorized_path
                   ? emitInputsPackAddressAligned(tensorInputSlots(stage.expr), "idx_base", load_fp8_input_chunk ? "InputPack" : "InputVec2")
                   : std::string{})
           << ";\n";
        ss << "    Pack output_pack{};\n";
        if (emit_packed_vectorized_path) {
            const std::optional<uint32_t> passthrough_slot = passthroughInputSlotForOutput(stage.expr, output.local_node_idx);
            ss << "    if (inputPackedLoadOk) {\n";
            if (load_fp8_input_chunk) {
                for (uint32_t slot : tensorInputSlots(stage.expr)) {
                    ss << "      const InputPack in" << slot << "_chunk = *reinterpret_cast<const InputPack*>(in" << slot << " + idx_base);\n";
                }
            }
            ss << "      OutputVec2* output_vec2 = reinterpret_cast<OutputVec2*>(&output_pack);\n";
            for (uint32_t pair = 0; pair < pairs_per_pack; ++pair) {
                const std::string suffix = "_tp" + std::to_string(pair);
                ss << "      {\n";
                ss << "        constexpr unsigned int PAIR = " << pair << "U;\n";
                if (passthrough_slot.has_value()) {
                    ss << "        output_vec2[PAIR] = " << input_pair_expr(passthrough_slot.value(), "OutputVec2") << ";\n";
                } else if (emit_mixed_two_byte_float2_path || emit_cross_width_float2_path) {
                    emitFloat2NodeDefinitionsForSuffix(
                        ss,
                        stage.expr,
                        input_storage_dtype_vector,
                        suffix,
                        "        ",
                        [&](uint32_t input_slot) { return input_pair_expr(input_slot, "InputVec2"); },
                        [&](uint32_t scalar_node_idx) { return "c" + std::to_string(scalar_node_idx); });
                    ss << "        output_vec2[PAIR] = "
                       << float2_storage_conversion(output_storage_dtype_vector, refWithSuffix(output.local_node_idx, suffix)) << ";\n";
                } else {
                    emitVector2NodeDefinitionsForSuffix(
                        ss,
                        stage.expr,
                        vector_compute_dtype,
                        input_storage_dtype_vector,
                        suffix,
                        "        ",
                        [&](uint32_t input_slot) { return input_pair_expr(input_slot, "InputVec2"); },
                        [&](uint32_t scalar_node_idx) { return "c" + std::to_string(scalar_node_idx); });
                    ss << "        output_vec2[PAIR] = "
                       << vector_storage_conversion(output_storage_dtype_vector, refWithSuffix(output.local_node_idx, suffix), vector_compute_dtype)
                       << ";\n";
                }
                ss << "      }\n";
            }
            ss << "    } else if (logicalRow < numRows) {\n";
        } else {
            ss << "    if (logicalRow < numRows) {\n";
        }
        ss << "      " << output_type << "* output_scalar = reinterpret_cast<" << output_type << "*>(&output_pack);\n";
        ss << "      for (unsigned int lane = 0; lane < PACK_SCALARS; ++lane) {\n";
        ss << "        const " << index_type << " logicalCol = logicalColBase + lane;\n";
        ss << "        if (logicalCol < numCols) {\n";
        ss << "          const " << index_type << " idx = matrixOffset + logicalRow * numCols + logicalCol;\n";
        ss << "          {\n";
        for (uint32_t node_idx = 0; node_idx < stage.expr.nodes.size(); ++node_idx) {
            if (!shouldEmitScalarNodeDefinition(stage.expr, node_idx)) {
                continue;
            }
            emitScalarNode(ss, stage.expr, node_idx, /*broadcast_support=*/false, "            ");
        }
        ss << "            output_scalar[lane] = " << emitResolvedScalarValueExpr(stage.expr, output.local_node_idx, output_dtype) << ";\n";
        ss << "          }\n";
        ss << "        }\n";
        ss << "      }\n";
        ss << "    }\n";
        ss << "    PackRaw raw{};\n";
        ss << "    raw.pack = output_pack;\n";
        ss << "    tile[threadIdx.y + j][packedCol] = raw.raw;\n";
        ss << "  }\n\n";
        emitTiledTransposePackedStoreHead(ss, output_type, index_type);
        ss << "    const " << index_type << " out_base_idx = matrixOffset + outputRow * numRows + outputColBase;\n";
        emitTiledTransposePackedStoreTail(ss, index_type, use_uint32_index_math);
        return ss.str();
    }

    emitSharedTransposeTileDeclaration(ss);
    ss << "  const " << index_type << " x = static_cast<" << index_type << ">(blockIdx.x) * TILE_DIM + threadIdx.x;\n";
    ss << "  const " << index_type << " y = rowTile * TILE_DIM + threadIdx.y;\n";
    ss << "  for (unsigned int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {\n";
    ss << "    const " << index_type << " logical_row = y + j;\n";
    ss << "    const " << index_type << " logical_col = x;\n";
    ss << "    if (logical_col < numCols && logical_row < numRows) {\n";
    ss << "      const " << index_type << " idx = matrixOffset + logical_row * numCols + logical_col;\n";

    for (uint32_t node_idx = 0; node_idx < stage.expr.nodes.size(); ++node_idx) {
        if (!shouldEmitScalarNodeDefinition(stage.expr, node_idx)) {
            continue;
        }
        emitScalarNode(ss, stage.expr, node_idx, /*broadcast_support=*/false, "      ");
    }

    ss << "      tile[threadIdx.y + j][threadIdx.x] = thor_pack_transpose_word<" << output_type << ">("
       << emitResolvedScalarValueExpr(stage.expr, output.local_node_idx, output_dtype) << ");\n";
    ss << "    }\n";
    ss << "  }\n\n";
    ss << "  __syncthreads();\n\n";
    ss << "  const " << index_type << " tx = rowTile * TILE_DIM + threadIdx.x;\n";
    ss << "  const " << index_type << " ty = static_cast<" << index_type << ">(blockIdx.x) * TILE_DIM + threadIdx.y;\n";
    ss << "  for (unsigned int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {\n";
    ss << "    if (tx < numRows && (ty + j) < numCols) {\n";
    ss << "      const " << index_type << " out_idx = matrixOffset + (ty + j) * numRows + tx;\n";
    ss << "      out0[out_idx] = thor_unpack_transpose_word<" << output_type << ">(tile[threadIdx.x][threadIdx.y + j]);\n";
    ss << "    }\n";
    ss << "  }\n";
    ss << "}\n";
    return ss.str();
}




std::string CudaSourceEmitter::emitFlat(const PhysicalExpression& expr, const std::string& kernel_name, bool use_uint32_index_math) {
    if (expr.output_node >= expr.nodes.size()) {
        throw runtime_error("CudaSourceEmitter::emitFlat(expr, ...) output_node out of range.");
    }

    PhysicalExecutionStage stage{
        .kind = PhysicalExecutionStage::Kind::FusedKernel,
        .expr = expr,
        .input_value_ids = {},
        .outputs =
            {
                CompiledStageOutput{
                    .name = "output",
                    .local_node_idx = expr.output_node,
                    .value_id = 0,
                },
            },
    };

    return emitFlat(stage, kernel_name, use_uint32_index_math);
}


std::string CudaSourceEmitter::emitFlat(const PhysicalExecutionStage& stage, const std::string& kernel_name, bool use_uint32_index_math) {
    return emitFlat(stage, selectFlatForm(stage, use_uint32_index_math), kernel_name);
}

// selection must be selectFlatForm(stage, ...). The strength reductions below rewrite pow nodes as multiplies of the
// same dtypes, so they leave every input of the selection unchanged.
std::string CudaSourceEmitter::emitFlat(const PhysicalExecutionStage& stage,
                                        const FusedKernelFormSelection& selection,
                                        const std::string& kernel_name) {
    std::string src;
    if (expressionHasStrengthReductions(stage.expr)) {
        PhysicalExecutionStage reduced = stage;
        applyStrengthReductions(reduced.expr);
        src = emitFlatImpl(reduced, selection, kernel_name);
    } else {
        src = emitFlatImpl(stage, selection, kernel_name);
    }
    return src;
}

static std::string emitFlatImpl(const PhysicalExecutionStage& stage,
                                const FusedKernelFormSelection& selection,
                                const std::string& kernel_name) {
    const bool use_uint32_index_math = selection.use_uint32_index_math;
    if (stage.kind != PhysicalExecutionStage::Kind::FusedKernel) {
        throw runtime_error("CudaSourceEmitter::emitFlat(stage, ...) called on non-fused stage.");
    }

    if (stage.outputs.empty()) {
        throw runtime_error("Fused stage has no outputs.");
    }

    const std::optional<RaggedValuewiseExtentEmissionSpec> ragged_extent = findRaggedValuewiseExtentSpec(stage.expr);
    if (ragged_extent.has_value()) {
        validateRaggedExtentStageIsolation(stage, ragged_extent.value());
    }
    if (ragged_extent.has_value() && stageHasTransposedMaterializedOutput(stage.outputs)) {
        throw runtime_error("ragged runtime extent is not supported with transposed materialized outputs.");
    }

    switch (selection.form) {
        case FusedKernelForm::FlatTiledTranspose:
            return emitTiledTransposeMaterializedFused(stage, kernel_name, use_uint32_index_math);
        case FusedKernelForm::FlatVector2:
            return emitVector2Flat(stage,
                                   selection.vector_storage_dtype,
                                   selection.vector_compute_dtype,
                                   selection.elements_per_thread,
                                   kernel_name,
                                   use_uint32_index_math);
        case FusedKernelForm::FlatWideScalar:
            return emitWideScalarFlat(stage, kernel_name, use_uint32_index_math, selection.elements_per_thread);
        case FusedKernelForm::FlatScalar:
            break;
        case FusedKernelForm::BroadcastScalar:
        case FusedKernelForm::BroadcastVector2:
        case FusedKernelForm::BroadcastWideScalar:
        case FusedKernelForm::BroadcastWideVector:
        case FusedKernelForm::BroadcastRopePair:
        case FusedKernelForm::BroadcastViewTilingRows:
        case FusedKernelForm::BroadcastIndexMapped:
        case FusedKernelForm::BroadcastTiledTranspose:
        case FusedKernelForm::BroadcastTiledLogicalTransposeConsumer:
        case FusedKernelForm::BroadcastUnsupportedLogicalTranspose:
            throw runtime_error("CudaSourceEmitter::emitFlat was given a specialized-broadcast kernel form.");
    }

    const std::vector<DataType> input_dtypes = collectInputSlotDTypes(stage.expr);
    const std::vector<DataType> output_dtypes = collectOutputDTypes(stage);

    std::ostringstream ss;
    emitRequiredHeaders(stage.expr, ss);

    const std::string index_type = emittedIndexType(use_uint32_index_math);
    emitKernelSignature(ss, stage.expr, input_dtypes, scalarStorageTypes(output_dtypes), kernel_name, KernelPointerAliasing::MayAlias, index_type + " numel");

    std::string scalar_indent = "  ";
    if (ragged_extent.has_value()) {
        const auto& extent = ragged_extent.value();
        emitRaggedActiveValues(ss, extent);
        ss << "  const unsigned long long runtime_numel_u64 = active_values * " << extent.elements_per_value << "ULL;\n";
        ss << "  const " << index_type << " runtime_numel = static_cast<" << index_type
           << ">(runtime_numel_u64 < static_cast<unsigned long long>(numel) ? runtime_numel_u64 : static_cast<unsigned long long>(numel));\n";
        ss << "  " << index_type << " idx = " << emitFlatThreadIndexExpr(use_uint32_index_math) << ";\n";
        ss << "  const " << index_type << " grid_stride = static_cast<" << index_type
           << ">(blockDim.x) * static_cast<" << index_type << ">(gridDim.x);\n";
        ss << "  for (; idx < runtime_numel; idx += grid_stride) {\n";
        scalar_indent = "    ";
    } else {
        ss << "  " << index_type << " idx = " << emitFlatThreadIndexExpr(use_uint32_index_math) << ";";
        ss << "  if (idx >= numel) return;";
    }

    const std::unordered_set<uint32_t> structuralPartitionInputSlots =
        raggedValuewiseExtentPartitionInputSlots(stage.expr);
    const std::unordered_set<uint32_t> index_aware_skip_nodes =
        collectIndexAwareInputNodesToSkipForFlatOutput(stage.expr, stage.outputs);
    for (uint32_t node_idx = 0; node_idx < stage.expr.nodes.size(); ++node_idx) {
        const ExprNode& node = stage.expr.nodes[node_idx];
        const bool isStructuralPartitionInput =
            node.op == ExprOp::INPUT && structuralPartitionInputSlots.contains(node.input_slot);
        if (isStructuralPartitionInput || index_aware_skip_nodes.contains(node_idx) ||
            !shouldEmitScalarNodeDefinition(stage.expr, node_idx)) {
            continue;
        }
        emitScalarNode(ss, stage.expr, node_idx, /*broadcast_support=*/false, scalar_indent);
    }

    for (uint32_t out_idx = 0; out_idx < stage.outputs.size(); ++out_idx) {
        const CompiledStageOutput& output = stage.outputs[out_idx];
        const DataType output_dtype = requireNodeOutputDType(stage.expr.nodes[output.local_node_idx]);
        ss << scalar_indent << "out" << out_idx << "[idx] = "
           << emitResolvedScalarValueExpr(stage.expr, output.local_node_idx, output_dtype) << ";";
    }
    if (ragged_extent.has_value()) {
        ss << "  }\n";
    }

    ss << "}";
    return ss.str();
}

std::string CudaSourceEmitter::ref(uint32_t idx) { return "t" + to_string(idx); }

CudaSourceEmitter::ScalarFragment CudaSourceEmitter::emitScalarFragment(const PhysicalExpression& expr,
                                                                        uint32_t output_node,
                                                                        const std::function<std::string(uint32_t)>& input_slot_value,
                                                                        const std::string& suffix,
                                                                        const std::string& index) {
    if (index.empty()) requireNoDropOut(expr, "a scalar fragment (an epilogue evaluated inside another kernel)");
    if (output_node >= expr.nodes.size()) {
        throw runtime_error("emitScalarFragment output node is out of range.");
    }
    if (!input_slot_value) {
        throw runtime_error("emitScalarFragment needs the value of each input slot.");
    }
    // The nodes the output reads (a pointwise node's parents are among lhs, rhs and aux, all earlier nodes).
    std::vector<bool> needed(expr.nodes.size(), false);
    needed[output_node] = true;
    for (int64_t i = output_node; i >= 0; --i) {
        if (!needed[static_cast<size_t>(i)]) {
            continue;
        }
        const ExprNode& node = expr.nodes[static_cast<size_t>(i)];
        for (const uint32_t parent : {node.lhs, node.rhs, node.aux}) {
            if (parent == UINT32_MAX) {
                continue;
            }
            if (parent >= static_cast<uint32_t>(i)) {
                throw runtime_error("emitScalarFragment expression is not in topological order.");
            }
            needed[parent] = true;
        }
    }

    ScalarFragment fragment;
    for (uint32_t i = 0; i <= output_node; ++i) {
        if (!needed[i]) {
            continue;
        }
        std::ostringstream ss;
        emitScalarNodeSuffixed(ss, expr, i, index.empty() ? "0" : index, suffix, "", "", 0, input_slot_value);
        std::istringstream lines(ss.str());
        for (std::string line; std::getline(lines, line);) {
            if (line.find_first_not_of(" \t") != std::string::npos) {
                fragment.statements.push_back(line);
            }
        }
    }
    const ExprNode& output = expr.nodes[output_node];
    const DataType value_dtype = emittedScalarNodeValueDType(output);
    const DataType output_dtype = output.output_dtype.value_or(value_dtype);
    fragment.result = castScalarExpr(castScalarExpr(refWithSuffix(output_node, suffix), value_dtype, output_dtype), output_dtype, DataType::FP32);
    return fragment;
}

static std::string emitTiledTransposeMaterializedSpecializedBroadcast(const CompiledExecutionStage& stage,
                                                                      const std::vector<SpecializedBroadcastGroup>& groups,
                                                                      const std::string& kernel_name) {
    requireNoDropOut(stage.expr, "a fused transposed materialization");
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel) {
        throw runtime_error("emitTiledTransposeMaterializedSpecializedBroadcast called on non-fused stage.");
    }
    const CompiledStageOutput& output = requireSingleTransposedMaterializedOutput(stage);
    if (groups.size() != 1) {
        throw runtime_error("Transposed broadcast fused materialization expects exactly one broadcast group.");
    }

    const SpecializedBroadcastGroup& group = groups[0];
    if (group.output_indices.size() != 1 || group.output_indices[0] != 0) {
        throw runtime_error("Transposed broadcast fused materialization expects the single stage output in its broadcast group.");
    }
    if (group.output_dims.size() < 2) {
        throw runtime_error("Transposed broadcast fused materialization requires a rank >= 2 logical output.");
    }

    const std::vector<DataType> input_dtypes = collectInputSlotDTypes(stage.expr);
    const DataType output_dtype = requireNodeOutputDType(stage.expr.nodes[output.local_node_idx]);
    if (scalarStorageTypeSizeBytes(output_dtype) > sizeof(unsigned int)) {
        throw runtime_error("Tiled transpose shared-memory swizzle currently supports output scalar storage types up to 32 bits.");
    }
    const std::string output_type = scalarStorageType(output_dtype);
    const bool emit_packed_low_precision_path = transposePackScalars(output_dtype) > 1;
    const std::optional<DataType> maybe_tensor_input_dtype = getSingleTensorInputStorageDType(stage.expr, input_dtypes);
    const bool emit_decoupled_line_vectorized_path = shouldUseDecoupledLineVectorizedTranspose(maybe_tensor_input_dtype, output_dtype);
    const std::optional<DataType> maybe_vectorized_dtype = CudaSourceEmitter::getVectorizedStageStorageDType(stage);
    const std::optional<DataType> maybe_vectorized_compute_dtype =
        maybe_vectorized_dtype.has_value() ? getVectorizedStageComputeDTypeImpl(stage.expr, maybe_vectorized_dtype.value()) : std::nullopt;
    const bool emit_fp8_vector_compute_pair_path = emit_packed_low_precision_path && isFp8DType(output_dtype) &&
                                                   maybe_vectorized_dtype.has_value() && maybe_vectorized_dtype.value() == output_dtype &&
                                                   maybe_vectorized_compute_dtype.has_value();
    // FP8 storage computing in FP32 (the default policy): same paired loads/stores,
    // float2 arithmetic.
    const bool emit_fp8_float2_pair_path = [&] {
        if (!emit_packed_low_precision_path || !isFp8DType(output_dtype) || emit_fp8_vector_compute_pair_path ||
            !expressionUsesOnlyFloat2PathOps(stage.expr)) {
            return false;
        }
        for (const ExprNode& node : stage.expr.nodes) {
            if (node.op == ExprOp::INPUT) {
                if (requireNodeInputTensorDType(node) != output_dtype) return false;
            } else if (node.op != ExprOp::SCALAR_FP && node.op != ExprOp::FILL && node.op != ExprOp::RUNTIME_SCALAR &&
                       node.op != ExprOp::TENSOR_RUNTIME_SCALAR) {
                if (requireNodeComputeDType(node) != DataType::FP32 || requireNodeOutputDType(node) != output_dtype) return false;
            }
        }
        return true;
    }();
    const bool emit_fp8_vectorized_pair_path = emit_fp8_vector_compute_pair_path || emit_fp8_float2_pair_path;
    const bool use_uint32_index_math = groupSupportsUInt32IndexMath(group);
    const std::string index_type = emittedIndexType(use_uint32_index_math);

    std::vector<size_t> all_used_indices(group.used_input_slots.size());
    std::iota(all_used_indices.begin(), all_used_indices.end(), 0);

    std::vector<size_t> scalar_pack_indices;
    std::unordered_map<uint32_t, SpecializedInputLoadKind> input_load_kind_by_slot;
    scalar_pack_indices.reserve(group.used_input_slots.size());
    for (size_t used_i = 0; used_i < group.used_input_slots.size(); ++used_i) {
        const SpecializedInputLoadKind kind = group.used_input_load_kinds.at(used_i);
        input_load_kind_by_slot.emplace(group.used_input_slots[used_i], kind);
        if (kind == SpecializedInputLoadKind::ScalarPack) {
            scalar_pack_indices.push_back(used_i);
        }
    }

    std::ostringstream ss;
    emitTiledTransposeKernelPrologue(ss, stage.expr, input_dtypes, kernel_name, output_type, index_type);

    if (emit_decoupled_line_vectorized_path) {
        const DataType input_dtype = maybe_tensor_input_dtype.value();
        const uint32_t read_pack_scalars = transposePackScalars(input_dtype);
        const uint32_t write_pack_scalars = transposePackScalars(output_dtype);
        const std::string input_type = scalarStorageType(input_dtype);

        emitTiledTransposeDecoupledReadHeader(ss, input_dtype, output_dtype, read_pack_scalars, write_pack_scalars, index_type);
        ss << "    const " << index_type << " logical_idx_base = matrixOffset + static_cast<" << index_type
           << ">(logicalRow) * static_cast<" << index_type << ">(numCols) + static_cast<" << index_type << ">(logicalColBase);\n";

        auto emit_broadcast_offsets = [&](const std::vector<size_t>& used_indices,
                                          const std::string& logical_idx_expr,
                                          const std::string& suffix,
                                          const std::string& indent) {
            for (size_t used_i : used_indices) {
                const uint32_t input_slot = group.used_input_slots[used_i];
                ss << indent << index_type << " in" << input_slot << "_offset" << suffix << " = "
                   << emitUnsignedLiteral(0, use_uint32_index_math) << ";\n";
            }
            if (!group.active_axes.empty()) {
                ss << "\n";
                emitSpecializedBroadcastOffsetMath(ss, group, used_indices, logical_idx_expr, suffix, indent, use_uint32_index_math);
                ss << "\n";
            }
        };

        std::vector<size_t> native_vector_indices;
        native_vector_indices.reserve(group.used_input_slots.size());
        for (size_t used_i = 0; used_i < group.used_input_slots.size(); ++used_i) {
            if (group.used_input_load_kinds.at(used_i) == SpecializedInputLoadKind::NativeVector) {
                native_vector_indices.push_back(used_i);
            }
        }

        if (read_pack_scalars > 1) {
            emit_broadcast_offsets(all_used_indices, "logical_idx_base", "_base", "    ");
            ss << "    bool inputPackedLoadOk = (logicalRow < numRows) && (logicalColBase + READ_PACK_SCALARS <= numCols);\n";
            for (size_t used_i : native_vector_indices) {
                const uint32_t input_slot = group.used_input_slots[used_i];
                ss << "    inputPackedLoadOk = inputPackedLoadOk && ((in" << input_slot
                   << "_offset_base % READ_PACK_SCALARS) == " << emitUnsignedLiteral(0, use_uint32_index_math)
                   << ") && ((reinterpret_cast<unsigned long long>(in" << input_slot << " + in" << input_slot
                   << "_offset_base) % sizeof(InputPack)) == 0ULL);\n";
            }
            ss << "    if (inputPackedLoadOk) {\n";
            for (size_t used_i : native_vector_indices) {
                const uint32_t input_slot = group.used_input_slots[used_i];
                ss << "      const InputPack in" << input_slot << "_chunk = reinterpret_cast<const InputPack*>(in" << input_slot << " + in"
                   << input_slot << "_offset_base)[0];\n";
                if (!isFp8DType(input_dtype)) {
                    ss << "      const " << input_type << "* in" << input_slot << "_chunk_data = reinterpret_cast<const " << input_type
                       << "*>(&in" << input_slot << "_chunk);\n";
                }
            }
            if (isFp8DType(input_dtype)) {
                // Native-vector FP8 chunks decode as two fp8x2 pairs; constant lane indices only.
                std::vector<uint32_t> native_fp8_slots;
                for (size_t used_i : native_vector_indices) {
                    native_fp8_slots.push_back(group.used_input_slots[used_i]);
                }
                const Fp8LanePairing fp8_pairing =
                    planFp8LanePairing(stage.expr, stage.outputs, {0u}, native_fp8_slots, read_pack_scalars);
                emitFp8PairedInputDecode(
                    ss, "      ", fp8_pairing, input_dtypes, [](uint32_t slot) { return "in" + std::to_string(slot) + "_chunk"; },
                    read_pack_scalars);
                for (uint32_t lane = 0; lane < read_pack_scalars; ++lane) {
                    const std::string suffix = "_dbl" + std::to_string(lane);
                    const std::string lane_literal = emitUnsignedLiteral(lane, use_uint32_index_math);
                    ss << "      {\n";
                    ss << "        const unsigned int LANE = " << lane << "U;\n";
                    ss << "        const unsigned int LOCAL_COL = localReadPackCol * READ_PACK_SCALARS + LANE;\n";
                    ss << "        const " << index_type << " logical_idx = logical_idx_base + " << lane_literal << ";\n";
                    emit_broadcast_offsets(scalar_pack_indices, "logical_idx", "", "        ");
                    auto input_value = [&](uint32_t input_slot) -> std::string {
                        const auto kind_it = input_load_kind_by_slot.find(input_slot);
                        if (kind_it == input_load_kind_by_slot.end()) {
                            throw std::runtime_error("Missing input load kind for decoupled transposed broadcast input.");
                        }
                        if (fp8_pairing.decoded_slots.contains(input_slot)) {
                            return fp8DecodedLaneExpr(fp8_pairing, input_slot, lane);
                        }
                        if (kind_it->second == SpecializedInputLoadKind::NativeVector) {
                            return emitFp8PackLaneMemberExpr("in" + std::to_string(input_slot) + "_chunk", lane, input_dtype);
                        }
                        return "in" + std::to_string(input_slot) + "[in" + std::to_string(input_slot) + "_offset]";
                    };
                    for (uint32_t node_idx = 0; node_idx < fp8_pairing.lane_expr.nodes.size(); ++node_idx) {
                        if (!shouldEmitScalarNodeDefinition(fp8_pairing.lane_expr, node_idx)) {
                            continue;
                        }
                        emitScalarNodeSuffixed(ss, fp8_pairing.lane_expr, node_idx, "logical_idx", suffix, "        ", "", 0, input_value);
                    }
                    ss << "        tile[localRow][LOCAL_COL] = thor_pack_transpose_word<" << output_type << ">("
                       << emitResolvedScalarValueExprSuffixed(fp8_pairing.lane_expr, output.local_node_idx, output_dtype, suffix)
                       << ");\n";
                    ss << "      }\n";
                }
            } else {
                ss << "      for (unsigned int laneIter = 0; laneIter < READ_PACK_SCALARS; ++laneIter) {\n";
                ss << "        const unsigned int LANE = ((localReadPackCol + laneIter) & (READ_PACK_SCALARS - 1U));\n";
                ss << "        const unsigned int LOCAL_COL = localReadPackCol * READ_PACK_SCALARS + LANE;\n";
                ss << "        const " << index_type << " logical_idx = logical_idx_base + static_cast<" << index_type << ">(LANE);\n";
                emit_broadcast_offsets(scalar_pack_indices, "logical_idx", "", "        ");
                auto input_value = [&](uint32_t input_slot) -> std::string {
                    const auto kind_it = input_load_kind_by_slot.find(input_slot);
                    if (kind_it == input_load_kind_by_slot.end()) {
                        throw std::runtime_error("Missing input load kind for decoupled transposed broadcast input.");
                    }
                    if (kind_it->second == SpecializedInputLoadKind::NativeVector) {
                        return emitChunkLaneSelectExpr("in" + std::to_string(input_slot) + "_chunk_data", "LANE", read_pack_scalars);
                    }
                    return "in" + std::to_string(input_slot) + "[in" + std::to_string(input_slot) + "_offset]";
                };
                for (uint32_t node_idx = 0; node_idx < stage.expr.nodes.size(); ++node_idx) {
                    if (!shouldEmitScalarNodeDefinition(stage.expr, node_idx)) {
                        continue;
                    }
                    emitScalarNodeSuffixed(ss, stage.expr, node_idx, "logical_idx", "_dbl", "        ", "", 0, input_value);
                }
                ss << "        tile[localRow][LOCAL_COL] = thor_pack_transpose_word<" << output_type << ">("
                   << emitResolvedScalarValueExprSuffixed(stage.expr, output.local_node_idx, output_dtype, "_dbl") << ");\n";
                ss << "      }\n";
            }
            ss << "    } else if (logicalRow < numRows) {\n";
        } else {
            ss << "    if (logicalRow < numRows) {\n";
        }

        ss << "      for (unsigned int laneIter = 0; laneIter < READ_PACK_SCALARS; ++laneIter) {\n";
        ss << "        const unsigned int LANE = ((localReadPackCol + laneIter) & (READ_PACK_SCALARS - 1U));\n";
        ss << "        const unsigned int LOCAL_COL = localReadPackCol * READ_PACK_SCALARS + LANE;\n";
        ss << "        const " << index_type << " logicalCol = logicalColBase + static_cast<" << index_type << ">(LANE);\n";
        ss << "        if (logicalCol < numCols) {\n";
        ss << "          const " << index_type << " logical_idx = matrixOffset + static_cast<" << index_type
           << ">(logicalRow) * static_cast<" << index_type << ">(numCols) + static_cast<" << index_type << ">(logicalCol);\n";
        emit_broadcast_offsets(all_used_indices, "logical_idx", "", "          ");
        auto input_value = [&](uint32_t input_slot) -> std::string {
            return "in" + std::to_string(input_slot) + "[in" + std::to_string(input_slot) + "_offset]";
        };
        for (uint32_t node_idx = 0; node_idx < stage.expr.nodes.size(); ++node_idx) {
            if (!shouldEmitScalarNodeDefinition(stage.expr, node_idx)) {
                continue;
            }
            emitScalarNodeSuffixed(ss, stage.expr, node_idx, "logical_idx", "_dbs", "          ", "", 0, input_value);
        }
        ss << "          tile[localRow][LOCAL_COL] = thor_pack_transpose_word<" << output_type << ">("
           << emitResolvedScalarValueExprSuffixed(stage.expr, output.local_node_idx, output_dtype, "_dbs") << ");\n";
        ss << "        }\n";
        ss << "      }\n";
        ss << "    }\n";
        emitTiledTransposeDecoupledWritePhase(ss, output_type, write_pack_scalars, index_type, use_uint32_index_math);
        return ss.str();
    }

    if (emit_packed_low_precision_path) {
        const uint32_t pack_scalars = transposePackScalars(output_dtype);
        const std::string pack_type = transposePackType(output_dtype);

        ss << "  constexpr unsigned int PACK_SCALARS = " << pack_scalars << "U;\n";
        ss << "  constexpr unsigned int TILE_COL_SCALARS = TILE_DIM * PACK_SCALARS;\n";
        ss << "  using Pack = " << pack_type << ";\n";
        if (emit_fp8_vectorized_pair_path) {
            ss << "  using Vec2 = " << transposeVector2StorageType(output_dtype) << ";\n";
        }
        ss << "  union PackRaw { unsigned int raw; Pack pack; };\n";
        emitSharedTransposeTileDeclaration(ss);
        ss << "  const " << index_type << " rowStart = rowTile * TILE_DIM;\n";
        ss << "  const " << index_type << " colStart = static_cast<" << index_type << ">(blockIdx.x) * TILE_COL_SCALARS;\n";
        ss << "  const unsigned int packedCol = threadIdx.x;\n";
        ss << "  const " << index_type << " logicalColBase = colStart + static_cast<" << index_type << ">(packedCol) * PACK_SCALARS;\n";
        if (emit_fp8_vector_compute_pair_path) {
            for (uint32_t node_idx = 0; node_idx < stage.expr.nodes.size(); ++node_idx) {
                const ExprNode& node = stage.expr.nodes[node_idx];
                if (node.op != ExprOp::SCALAR_FP && node.op != ExprOp::FILL) {
                    continue;
                }
                const DataType vector_compute_dtype = maybe_vectorized_compute_dtype.value();
                ss << "  const " << (vector_compute_dtype == DataType::BF16 ? "__nv_bfloat162" : "half2") << " c" << node_idx << " = "
                   << emitVector2ScalarLiteral(node.scalar_fp, vector_compute_dtype) << ";\n";
            }
        }
        ss << "\n";

        ss << "  for (unsigned int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {\n";
        ss << "    const " << index_type << " logicalRow = rowStart + threadIdx.y + j;\n";
        ss << "    Pack output_pack{};\n";
        ss << "    if (logicalRow < numRows) {\n";
        if (emit_fp8_vectorized_pair_path) {
            const uint32_t pairs_per_pack = pack_scalars / 2U;
            const std::optional<uint32_t> passthrough_slot = passthroughInputSlotForOutput(stage.expr, output.local_node_idx);
            ss << "      Vec2* output_vec2 = reinterpret_cast<Vec2*>(&output_pack);\n";
            ss << "      bool pair_done[PACK_SCALARS / 2U] = {};\n";
            for (uint32_t pair = 0; pair < pairs_per_pack; ++pair) {
                const std::string suffix = "_btp" + std::to_string(pair);
                const std::string suffix0 = suffix + "_0";
                const std::string suffix1 = suffix + "_1";
                ss << "      {\n";
                ss << "        constexpr unsigned int PAIR = " << pair << "U;\n";
                ss << "        constexpr unsigned int PAIR_BASE_LANE = PAIR * 2U;\n";
                ss << "        const " << index_type << " logicalColPairBase = logicalColBase + PAIR_BASE_LANE;\n";
                ss << "        if (logicalColPairBase + 1U < numCols) {\n";
                ss << "          const " << index_type << " logical_idx" << suffix0 << " = matrixOffset + static_cast<" << index_type
                   << ">(logicalRow) * static_cast<" << index_type << ">(numCols) + static_cast<" << index_type
                   << ">(logicalColPairBase);\n";
                for (uint32_t input_slot : group.used_input_slots) {
                    ss << "          " << index_type << " in" << input_slot << "_offset" << suffix0 << " = "
                       << emitUnsignedLiteral(0, use_uint32_index_math) << ";\n";
                }
                for (size_t used_i : scalar_pack_indices) {
                    const uint32_t input_slot = group.used_input_slots[used_i];
                    ss << "          " << index_type << " in" << input_slot << "_offset" << suffix1 << " = "
                       << emitUnsignedLiteral(0, use_uint32_index_math) << ";\n";
                }
                if (!group.active_axes.empty()) {
                    ss << "\n";
                    emitSpecializedBroadcastOffsetMath(
                        ss, group, all_used_indices, "logical_idx" + suffix0, suffix0, "          ", use_uint32_index_math);
                    if (!scalar_pack_indices.empty()) {
                        ss << "          const " << index_type << " logical_idx" << suffix1 << " = logical_idx" << suffix0 << " + "
                           << emitUnsignedLiteral(1, use_uint32_index_math) << ";\n";
                        emitSpecializedBroadcastOffsetMath(
                            ss, group, scalar_pack_indices, "logical_idx" + suffix1, suffix1, "          ", use_uint32_index_math);
                    }
                    ss << "\n";
                }
                const std::string vec2_type = transposeVector2StorageType(output_dtype);
                if (passthrough_slot.has_value()) {
                    const uint32_t input_slot = passthrough_slot.value();
                    const auto kind_it = input_load_kind_by_slot.find(input_slot);
                    if (kind_it == input_load_kind_by_slot.end()) {
                        throw std::runtime_error("Missing input load kind for transposed broadcast passthrough input.");
                    }
                    const std::string base = "in" + std::to_string(input_slot);
                    const std::string from_lanes =
                        output_dtype == DataType::FP8_E4M3 ? "thor_fp8x2_e4m3_from_lanes" : "thor_fp8x2_e5m2_from_lanes";
                    ss << "          output_vec2[PAIR] = "
                       << (kind_it->second == SpecializedInputLoadKind::NativeVector
                               ? fp8TransposePairRawExpr(output_dtype, vec2_type, base, base + "_offset" + suffix0)
                               : from_lanes + "(" + base + "[" + base + "_offset" + suffix0 + "], " + base + "[" + base + "_offset" +
                                     suffix1 + "])")
                       << ";\n";
                } else if (emit_fp8_float2_pair_path) {
                    emitFloat2NodeDefinitionsForSuffix(
                        ss,
                        stage.expr,
                        vec2_type,
                        suffix,
                        "          ",
                        [&](uint32_t input_slot) {
                            const auto kind_it = input_load_kind_by_slot.find(input_slot);
                            if (kind_it == input_load_kind_by_slot.end()) {
                                throw std::runtime_error("Missing input load kind for transposed float2 broadcast input.");
                            }
                            const std::string base = "in" + std::to_string(input_slot);
                            if (kind_it->second == SpecializedInputLoadKind::NativeVector) {
                                // Element-aligned storage aliases may not be pair aligned.
                                const std::string offset0 = base + "_offset" + suffix0;
                                return "static_cast<float2>(" + fp8TransposePairRawExpr(output_dtype, vec2_type, base, offset0) + ")";
                            }
                            return "make_float2(float(" + base + "[" + base + "_offset" + suffix0 + "]), float(" + base + "[" + base +
                                   "_offset" + suffix1 + "]))";
                        },
                        {},
                        /*input_slot_value_is_compute=*/true);
                    ss << "          output_vec2[PAIR] = "
                       << float2_storage_conversion(vec2_type, refWithSuffix(output.local_node_idx, suffix)) << ";\n";
                } else {
                    const DataType vector_compute_dtype = maybe_vectorized_compute_dtype.value();
                    emitVector2NodeDefinitionsForSuffix(
                        ss,
                        stage.expr,
                        vector_compute_dtype,
                        transposeVector2StorageType(output_dtype),
                        suffix,
                        "          ",
                        [&](uint32_t input_slot) {
                            const auto kind_it = input_load_kind_by_slot.find(input_slot);
                            if (kind_it == input_load_kind_by_slot.end()) {
                                throw std::runtime_error("Missing input load kind for transposed vector broadcast input.");
                            }
                            if (kind_it->second == SpecializedInputLoadKind::NativeVector) {
                                // Element-aligned storage aliases may not be pair aligned.
                                const std::string base = "in" + std::to_string(input_slot);
                                const std::string offset0 = base + "_offset" + suffix0;
                                const std::string pair_type = transposeVector2StorageType(output_dtype);
                                return vector_compute_conversion(
                                    pair_type, fp8TransposePairRawExpr(output_dtype, pair_type, base, offset0), vector_compute_dtype);
                            }
                            const std::string var0 =
                                "in" + std::to_string(input_slot) + "[in" + std::to_string(input_slot) + "_offset" + suffix0 + "]";
                            const std::string var1 =
                                "in" + std::to_string(input_slot) + "[in" + std::to_string(input_slot) + "_offset" + suffix1 + "]";
                            return emitVector2BroadcastPackLoad(output_type, var0, var1, vector_compute_dtype);
                        },
                        [&](uint32_t scalar_node_idx) { return "c" + std::to_string(scalar_node_idx); },
                        true);
                    ss << "          output_vec2[PAIR] = "
                       << vector_storage_conversion(
                              transposeVector2StorageType(output_dtype), refWithSuffix(output.local_node_idx, suffix), vector_compute_dtype)
                       << ";\n";
                }
                ss << "          pair_done[PAIR] = true;\n";
                ss << "        }\n";
                ss << "      }\n";
            }
        }
        ss << "      " << output_type << "* output_scalar = reinterpret_cast<" << output_type << "*>(&output_pack);\n";
        ss << "      for (unsigned int lane = 0; lane < PACK_SCALARS; ++lane) {\n";
        if (emit_fp8_vectorized_pair_path) {
            ss << "        if (pair_done[lane / 2U]) continue;\n";
        }
        ss << "        const " << index_type << " logicalCol = logicalColBase + lane;\n";
        ss << "        if (logicalCol < numCols) {\n";
        ss << "          const " << index_type << " logical_idx = matrixOffset + static_cast<" << index_type
           << ">(logicalRow) * static_cast<" << index_type << ">(numCols) + static_cast<" << index_type << ">(logicalCol);\n";
        for (uint32_t input_slot : group.used_input_slots) {
            ss << "          " << index_type << " in" << input_slot << "_offset = " << emitUnsignedLiteral(0, use_uint32_index_math)
               << ";\n";
        }
        if (!group.active_axes.empty()) {
            ss << "\n";
            emitSpecializedBroadcastOffsetMath(ss, group, all_used_indices, "logical_idx", "", "          ", use_uint32_index_math);
            ss << "\n";
        }
        ss << "          {\n";
        for (uint32_t node_idx = 0; node_idx < stage.expr.nodes.size(); ++node_idx) {
            if (!shouldEmitScalarNodeDefinition(stage.expr, node_idx)) {
                continue;
            }
            emitScalarNode(ss, stage.expr, node_idx, /*broadcast_support=*/true, "            ", &group);
        }
        ss << "            output_scalar[lane] = " << emitResolvedScalarValueExpr(stage.expr, output.local_node_idx, output_dtype) << ";\n";
        ss << "          }\n";
        ss << "        }\n";
        ss << "      }\n";
        ss << "    }\n";
        ss << "    PackRaw raw{};\n";
        ss << "    raw.pack = output_pack;\n";
        ss << "    tile[threadIdx.y + j][packedCol] = raw.raw;\n";
        ss << "  }\n\n";
        emitTiledTransposePackedStoreHead(ss, output_type, index_type);
        ss << "    const " << index_type << " out_base_idx = matrixOffset + static_cast<" << index_type << ">(outputRow) * static_cast<"
           << index_type << ">(numRows) +\n";
        ss << "                                     static_cast<" << index_type << ">(outputColBase);\n";
        emitTiledTransposePackedStoreTail(ss, index_type, use_uint32_index_math);
        return ss.str();
    }

    emitSharedTransposeTileDeclaration(ss);
    ss << "  const " << index_type << " x = static_cast<" << index_type << ">(blockIdx.x) * TILE_DIM + threadIdx.x;\n";
    ss << "  const " << index_type << " y = rowTile * TILE_DIM + threadIdx.y;\n";
    ss << "  for (unsigned int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {\n";
    ss << "    const " << index_type << " logical_row = y + j;\n";
    ss << "    const " << index_type << " logical_col = x;\n";
    ss << "    if (logical_col < numCols && logical_row < numRows) {\n";
    ss << "      const " << index_type << " logical_idx = matrixOffset + static_cast<" << index_type << ">(logical_row) * static_cast<"
       << index_type << ">(numCols) + static_cast<" << index_type << ">(logical_col);\n";
    for (uint32_t input_slot : group.used_input_slots) {
        ss << "      " << index_type << " in" << input_slot << "_offset = " << emitUnsignedLiteral(0, use_uint32_index_math) << ";\n";
    }
    if (!group.active_axes.empty()) {
        ss << "\n";
        emitSpecializedBroadcastOffsetMath(ss, group, all_used_indices, "logical_idx", "", "      ", use_uint32_index_math);
        ss << "\n";
    }
    for (uint32_t node_idx = 0; node_idx < stage.expr.nodes.size(); ++node_idx) {
        if (!shouldEmitScalarNodeDefinition(stage.expr, node_idx)) {
            continue;
        }
        emitScalarNode(ss, stage.expr, node_idx, /*broadcast_support=*/true, "      ", &group);
    }
    ss << "      tile[threadIdx.y + j][threadIdx.x] = thor_pack_transpose_word<" << output_type << ">("
       << emitResolvedScalarValueExpr(stage.expr, output.local_node_idx, output_dtype) << ");\n";
    ss << "    }\n";
    ss << "  }\n\n";
    ss << "  __syncthreads();\n\n";
    ss << "  const " << index_type << " tx = rowTile * TILE_DIM + threadIdx.x;\n";
    ss << "  const " << index_type << " ty = static_cast<" << index_type << ">(blockIdx.x) * TILE_DIM + threadIdx.y;\n";
    ss << "  for (unsigned int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {\n";
    ss << "    if (tx < numRows && (ty + j) < numCols) {\n";
    ss << "      const " << index_type << " out_idx = matrixOffset + static_cast<" << index_type << ">(ty + j) * static_cast<" << index_type
       << ">(numRows) +\n";
    ss << "                                   static_cast<" << index_type << ">(tx);\n";
    ss << "      out0[out_idx] = thor_unpack_transpose_word<" << output_type << ">(tile[threadIdx.x][threadIdx.y + j]);\n";
    ss << "    }\n";
    ss << "  }\n";
    ss << "}\n";
    return ss.str();
}

static std::string emitTiledLogicalTransposeConsumerSpecializedBroadcast(const CompiledExecutionStage& stage,
                                                                         const std::vector<SpecializedBroadcastGroup>& groups,
                                                                         const std::string& kernel_name) {
    requireNoDropOut(stage.expr, "a stage with a logical transpose");
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel) {
        throw runtime_error("emitTiledLogicalTransposeConsumerSpecializedBroadcast called on non-fused stage.");
    }
    const std::optional<std::vector<uint32_t>> maybe_frontiers = tryFindTiledLogicalTransposeConsumerFrontiers(stage, groups);
    if (!maybe_frontiers.has_value() || maybe_frontiers->empty()) {
        throw runtime_error("Tiled logical-transpose consumer emitter was selected without supported auto-swizzle frontiers.");
    }

    const std::vector<uint32_t>& frontier_indices = maybe_frontiers.value();
    const SpecializedBroadcastGroup& group = groups[0];

    const std::vector<DataType> input_dtypes = collectInputSlotDTypes(stage.expr);
    const std::vector<DataType> output_dtypes = collectOutputDTypes(stage);
    const bool use_uint32_index_math = groupSupportsUInt32IndexMath(group);
    const std::string index_type = emittedIndexType(use_uint32_index_math);
    const uint32_t logical_transpose_slot_bytes = tiledLogicalTransposeConsumerSlotBytes(stage, groups);
    const uint32_t logical_transpose_pack_scalars = CudaSourceEmitter::tiledLogicalTransposeConsumerPackScalars(stage, groups);

    std::ostringstream ss;
    emitRequiredHeaders(stage.expr, ss);
    emitSharedTransposeWordHelpers(ss);
    ss << "#define TILE_DIM 32\n";
    ss << "#define BLOCK_ROWS 8\n\n";
    emitKernelSignature(ss, stage.expr, input_dtypes, scalarStorageTypes(output_dtypes), kernel_name, KernelPointerAliasing::MayAlias, index_type + " numRows, " + index_type + " numCols, " + index_type + " batchCount");
    ss << "  static constexpr unsigned int LOGICAL_TRANSPOSE_SLOT_BYTES = " << logical_transpose_slot_bytes << "U;\n";
    ss << "  static constexpr unsigned int LOGICAL_TRANSPOSE_PACK_SCALARS = " << logical_transpose_pack_scalars << "U;\n";
    ss << "  static constexpr unsigned int LOGICAL_TRANSPOSE_TILE_COL_SCALARS = TILE_DIM * LOGICAL_TRANSPOSE_PACK_SCALARS;\n";
    ss << "  const " << index_type << " rowTiles = (numRows + static_cast<" << index_type << ">(TILE_DIM) - 1) / static_cast<" << index_type
       << ">(TILE_DIM);\n";
    ss << "  const " << index_type << " flatBlockY = static_cast<" << index_type << ">(blockIdx.y)"
       << " + static_cast<" << index_type << ">(blockIdx.z) * static_cast<" << index_type << ">(gridDim.y);\n";
    ss << "  const " << index_type << " batchIdx = flatBlockY / rowTiles;\n";
    ss << "  if (batchIdx >= batchCount) return;\n";
    ss << "  const " << index_type << " rowTile = flatBlockY - batchIdx * rowTiles;\n";
    ss << "  const " << index_type << " matrixOffset = batchIdx * numRows * numCols;\n";

    for (uint32_t frontier_idx : frontier_indices) {
        const DataType frontier_dtype = tiledLogicalTransposeFrontierStorageDType(stage.expr, frontier_idx);
        const uint32_t frontier_bytes = scalarStorageTypeSizeBytes(frontier_dtype);
        if (frontier_bytes > sizeof(unsigned int)) {
            throw runtime_error("Tiled logical-transpose auto-swizzle currently supports frontier scalar storage types up to 32 bits.");
        }
        if (frontier_bytes > logical_transpose_slot_bytes) {
            throw runtime_error("Tiled logical-transpose auto-swizzle selected a slot size smaller than a frontier scalar.");
        }
    }
    emitSharedTransposeTileDeclaration(ss);
    ss << "  static constexpr unsigned int FRONTIER_VALUE_SLOTS = TILE_DIM / BLOCK_ROWS;\n";
    for (uint32_t frontier_idx : frontier_indices) {
        const DataType frontier_dtype = tiledLogicalTransposeFrontierStorageDType(stage.expr, frontier_idx);
        ss << "  " << scalarStorageType(frontier_dtype) << " transposed_value_" << frontier_idx
           << "[FRONTIER_VALUE_SLOTS][LOGICAL_TRANSPOSE_PACK_SCALARS];\n";
    }
    ss << "\n";

    ss << "  const " << index_type << " rowStart = rowTile * TILE_DIM;\n";
    ss << "  const " << index_type << " colStart = static_cast<" << index_type << ">(blockIdx.x) * static_cast<" << index_type
       << ">(LOGICAL_TRANSPOSE_TILE_COL_SCALARS);\n";
    ss << "  const " << index_type << " y = rowStart + threadIdx.y;\n";
    ss << "  const " << index_type << " tx = rowStart + threadIdx.x;\n\n";

    for (size_t frontier_position = 0; frontier_position < frontier_indices.size(); ++frontier_position) {
        const uint32_t frontier_idx = frontier_indices[frontier_position];
        const ExprNode& frontier = stage.expr.nodes[frontier_idx];
        const uint32_t frontier_source_idx = frontier.lhs;
        const DataType frontier_dtype = requireNodeOutputDType(frontier);
        const std::string frontier_type = scalarStorageType(frontier_dtype);

        const std::optional<TiledLogicalTransposeDenseInputLoad> dense_input_load = tryResolveTiledLogicalTransposeDenseInputLoad(
            stage.expr, group, frontier_source_idx, group.node_dims[frontier_source_idx], frontier_dtype);
        const bool can_emit_dense_packed_input_load =
            dense_input_load.has_value() && logical_transpose_pack_scalars > 1U &&
            scalarStorageTypeSizeBytes(dense_input_load->input_dtype) <= logical_transpose_slot_bytes;

        // Where this block's matrix starts in the frontier's source: a frontier with fewer batches than the output
        // (broadcast across them) reads its own.
        std::ostringstream matrix_offset_code;
        const std::string frontier_matrix_offset =
            emitTiledLogicalTransposeFrontierMatrixOffset(matrix_offset_code, group, frontier_idx, "    ", use_uint32_index_math);

        auto emit_scalar_lane_loads = [&](const std::string& indent) {
            ss << indent << "for (unsigned int lane = 0; lane < LOGICAL_TRANSPOSE_PACK_SCALARS; ++lane) {\n";
            ss << indent << "  const " << index_type << " logical_col = logical_col_base + static_cast<" << index_type << ">(lane);\n";
            ss << indent << "  if (logical_col < numCols) {\n";
            ss << indent << "    const " << index_type << " source_idx = " << frontier_matrix_offset
               << " + logical_row * numCols + logical_col;\n";
            PerIndexValueScope scope;
            const std::string source_value = emitIndexMappedScalarValue(ss,
                                                                        stage.expr,
                                                                        group,
                                                                        frontier_source_idx,
                                                                        "source_idx",
                                                                        group.node_dims[frontier_source_idx],
                                                                        indent + "    ",
                                                                        use_uint32_index_math,
                                                                        "_ltf" + std::to_string(frontier_idx),
                                                                        scope);
            ss << indent << "    packed_word = thor_set_transpose_pack_lane<LOGICAL_TRANSPOSE_SLOT_BYTES, " << frontier_type << ">"
               << "(packed_word, lane, "
               << castScalarExpr(source_value, emittedScalarNodeValueDType(stage.expr.nodes[frontier_source_idx]), frontier_dtype)
               << ");\n";
            ss << indent << "  }\n";
            ss << indent << "}\n";
        };

        ss << "  {\n";
        ss << matrix_offset_code.str();
        ss << "    for (unsigned int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {\n";
        ss << "      const " << index_type << " logical_row = y + j;\n";
        ss << "      const " << index_type << " logical_col_base = colStart + static_cast<" << index_type
           << ">(threadIdx.x * LOGICAL_TRANSPOSE_PACK_SCALARS);\n";
        ss << "      if (logical_row < numRows) {\n";
        ss << "        unsigned int packed_word = 0u;\n";
        if (can_emit_dense_packed_input_load) {
            const uint32_t input_bytes = scalarStorageTypeSizeBytes(dense_input_load->input_dtype);
            const uint32_t raw_load_bytes = input_bytes * logical_transpose_pack_scalars;
            if (raw_load_bytes != 2U && raw_load_bytes != 4U) {
                throw runtime_error("Tiled logical-transpose dense packed input load expected a 16-bit or 32-bit raw load.");
            }

            ss << "        const " << index_type << " source_idx_base = " << frontier_matrix_offset
               << " + logical_row * numCols + logical_col_base;\n";
            ss << "        const bool inputPackedLoadOk = (logical_col_base + static_cast<" << index_type
               << ">(LOGICAL_TRANSPOSE_PACK_SCALARS) <= numCols) &&\n";
            ss << "                                       ((source_idx_base % static_cast<" << index_type
               << ">(LOGICAL_TRANSPOSE_PACK_SCALARS)) == static_cast<" << index_type << ">(0)) &&\n";
            ss << "                                       ((reinterpret_cast<unsigned long long>(in" << dense_input_load->input_slot
               << " + source_idx_base) % " << raw_load_bytes << "ULL) == 0ULL);\n";
            ss << "        if (inputPackedLoadOk) {\n";
            ss << "          // Direct dense frontier: one owner thread performs one packed global load, then expands\n";
            ss << "          // it into the uint32_t shared-memory bank word used by the logical transpose tile.\n";
            if (raw_load_bytes == 4U) {
                ss << "          const unsigned int raw_input_word = reinterpret_cast<const unsigned int*>(in"
                   << dense_input_load->input_slot << " + source_idx_base)[0];\n";
            } else {
                ss << "          const unsigned int raw_input_word = static_cast<unsigned int>(reinterpret_cast<const unsigned short*>(in"
                   << dense_input_load->input_slot << " + source_idx_base)[0]);\n";
            }
            ss << "          packed_word = thor_expand_transpose_dense_input_word<" << input_bytes << "U, LOGICAL_TRANSPOSE_SLOT_BYTES>"
               << "(raw_input_word);\n";
            ss << "        } else {\n";
            emit_scalar_lane_loads("          ");
            ss << "        }\n";
        } else {
            emit_scalar_lane_loads("        ");
        }
        ss << "        tile[threadIdx.y + j][threadIdx.x] = packed_word;\n";
        ss << "      }\n";
        ss << "    }\n";
        ss << "  }\n";
        ss << "  __syncthreads();\n";
        ss << "  {\n";
        ss << "    for (unsigned int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {\n";
        ss << "      const unsigned int localPackedOutputRow = threadIdx.y + j;\n";
        ss << "      const " << index_type << " output_row_base = colStart + static_cast<" << index_type
           << ">(localPackedOutputRow * LOGICAL_TRANSPOSE_PACK_SCALARS);\n";
        ss << "      if (tx < numRows) {\n";
        ss << "        const unsigned int packed_word = tile[threadIdx.x][localPackedOutputRow];\n";
        ss << "        for (unsigned int lane = 0; lane < LOGICAL_TRANSPOSE_PACK_SCALARS; ++lane) {\n";
        ss << "          const " << index_type << " output_row = output_row_base + static_cast<" << index_type << ">(lane);\n";
        ss << "          if (output_row < numCols) {\n";
        ss << "            transposed_value_" << frontier_idx << "[j / BLOCK_ROWS][lane] = thor_unpack_transpose_pack_lane<"
           << "LOGICAL_TRANSPOSE_SLOT_BYTES, " << frontier_type << ">(packed_word, lane);\n";
        ss << "          }\n";
        ss << "        }\n";
        ss << "      }\n";
        ss << "    }\n";
        ss << "  }\n";
        if (frontier_position + 1 < frontier_indices.size()) {
            ss << "  __syncthreads();\n";
        }
        ss << "\n";
    }

    ss << "  for (unsigned int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {\n";
    ss << "    const unsigned int localPackedOutputRow = threadIdx.y + j;\n";
    ss << "    const " << index_type << " output_row_base = colStart + static_cast<" << index_type
       << ">(localPackedOutputRow * LOGICAL_TRANSPOSE_PACK_SCALARS);\n";
    ss << "    if (tx < numRows) {\n";

    for (uint32_t stage_output_idx : group.output_indices) {
        if (stage_output_idx >= stage.outputs.size()) {
            throw runtime_error("Tiled logical-transpose consumer output index out of range while emitting stores.");
        }
        const CompiledStageOutput& output = stage.outputs[stage_output_idx];
        if (output.local_node_idx >= stage.expr.nodes.size()) {
            throw runtime_error("Tiled logical-transpose consumer output local node out of range while emitting stores.");
        }
        const DataType output_dtype = requireNodeOutputDType(stage.expr.nodes[output.local_node_idx]);
        const std::optional<DataType> logical_transpose_vector_compute_dtype = tiledLogicalTransposeConsumerVectorComputeDType(
            stage.expr, output.local_node_idx, frontier_indices, logical_transpose_pack_scalars);

        ss << "      {\n";
        ss << "        // Stage output " << stage_output_idx << ": evaluate from the shared logical-transpose frontiers.\n";
        if (logical_transpose_vector_compute_dtype.has_value()) {
            const DataType vector_compute_dtype = logical_transpose_vector_compute_dtype.value();
            ss << "        // Vectorized downstream lane math: each owner thread evaluates two logical lanes\n";
            ss << "        // with half2/bfloat162 once the packed transpose frontier has been unloaded.\n";
            ss << "        for (unsigned int lane_pair = 0; lane_pair < LOGICAL_TRANSPOSE_PACK_SCALARS; lane_pair += 2U) {\n";
            ss << "          const " << index_type << " output_row0 = output_row_base + static_cast<" << index_type << ">(lane_pair);\n";
            ss << "          if (output_row0 + static_cast<" << index_type << ">(1) < numCols) {\n";
            ss << "            const " << index_type << " out_idx0 = matrixOffset + output_row0 * numRows + tx;\n";
            ss << "            const " << index_type << " out_idx1 = out_idx0 + numRows;\n";

            std::unordered_map<uint32_t, TiledLogicalTransposeFrontierVectorValue> frontier_vector_values;
            for (uint32_t frontier_idx : frontier_indices) {
                const DataType frontier_dtype = tiledLogicalTransposeFrontierStorageDType(stage.expr, frontier_idx);
                const std::string value0 = "transposed_value_" + std::to_string(frontier_idx) + "[j / BLOCK_ROWS][lane_pair]";
                const std::string value1 = "transposed_value_" + std::to_string(frontier_idx) + "[j / BLOCK_ROWS][lane_pair + 1U]";
                const std::string vector_value =
                    emitLogicalTransposeVector2PackScalarsAsCompute(value0, value1, frontier_dtype, vector_compute_dtype);
                frontier_vector_values.emplace(frontier_idx, TiledLogicalTransposeFrontierVectorValue{vector_value, vector_compute_dtype});
            }

            {
                PerIndexValueScope scope;
                const std::string vector_value = emitTiledLogicalTransposeConsumerVectorValue(
                    ss, stage.expr, output.local_node_idx, frontier_vector_values, "            ", vector_compute_dtype, scope);
                ss << "            out" << stage_output_idx << "[out_idx0] = "
                   << castScalarExpr(emitLogicalTransposeVector2Lane(vector_value, 0U), vector_compute_dtype, output_dtype) << ";\n";
                ss << "            out" << stage_output_idx << "[out_idx1] = "
                   << castScalarExpr(emitLogicalTransposeVector2Lane(vector_value, 1U), vector_compute_dtype, output_dtype) << ";\n";
            }
            ss << "          } else if (output_row0 < numCols) {\n";
            ss << "            const unsigned int lane = lane_pair;\n";
            ss << "            const " << index_type << " out_idx = matrixOffset + output_row0 * numRows + tx;\n";

            std::unordered_map<uint32_t, TiledLogicalTransposeFrontierValue> scalar_tail_frontier_values;
            for (uint32_t frontier_idx : frontier_indices) {
                const DataType frontier_dtype = tiledLogicalTransposeFrontierStorageDType(stage.expr, frontier_idx);
                const std::string value_name = "transposed_value_" + std::to_string(frontier_idx) + "[j / BLOCK_ROWS][lane]";
                scalar_tail_frontier_values.emplace(frontier_idx, TiledLogicalTransposeFrontierValue{value_name, frontier_dtype});
            }

            {
                PerIndexValueScope scope;
                const std::string value = emitTiledLogicalTransposeConsumerScalarValue(ss,
                                                                                       stage.expr,
                                                                                       group,
                                                                                       output.local_node_idx,
                                                                                       "out_idx",
                                                                                       group.output_dims,
                                                                                       scalar_tail_frontier_values,
                                                                                       "            ",
                                                                                       use_uint32_index_math,
                                                                                       scope);
                ss << "            out" << stage_output_idx << "[out_idx] = "
                   << castScalarExpr(value, emittedScalarNodeValueDType(stage.expr.nodes[output.local_node_idx]), output_dtype) << ";\n";
            }
            ss << "          }\n";
            ss << "        }\n";
        } else {
            ss << "        for (unsigned int lane = 0; lane < LOGICAL_TRANSPOSE_PACK_SCALARS; ++lane) {\n";
            ss << "          const " << index_type << " output_row = output_row_base + static_cast<" << index_type << ">(lane);\n";
            ss << "          if (output_row < numCols) {\n";
            ss << "            const " << index_type << " out_idx = matrixOffset + output_row * numRows + tx;\n";

            std::unordered_map<uint32_t, TiledLogicalTransposeFrontierValue> frontier_values;
            for (uint32_t frontier_idx : frontier_indices) {
                const DataType frontier_dtype = tiledLogicalTransposeFrontierStorageDType(stage.expr, frontier_idx);
                const std::string value_name = "transposed_value_" + std::to_string(frontier_idx) + "[j / BLOCK_ROWS][lane]";
                frontier_values.emplace(frontier_idx, TiledLogicalTransposeFrontierValue{value_name, frontier_dtype});
            }

            {
                PerIndexValueScope scope;
                const std::string value = emitTiledLogicalTransposeConsumerScalarValue(ss,
                                                                                       stage.expr,
                                                                                       group,
                                                                                       output.local_node_idx,
                                                                                       "out_idx",
                                                                                       group.output_dims,
                                                                                       frontier_values,
                                                                                       "            ",
                                                                                       use_uint32_index_math,
                                                                                       scope);
                ss << "            out" << stage_output_idx << "[out_idx] = "
                   << castScalarExpr(value, emittedScalarNodeValueDType(stage.expr.nodes[output.local_node_idx]), output_dtype) << ";\n";
            }
            ss << "          }\n";
            ss << "        }\n";
        }
        ss << "      }\n";
    }

    ss << "    }\n";
    ss << "  }\n";
    ss << "}\n";
    return ss.str();
}

[[maybe_unused]] static std::string emitIndexMappedSpecializedBroadcast(const CompiledExecutionStage& stage,
                                                                        const std::vector<SpecializedBroadcastGroup>& groups,
                                                                        const std::string& kernel_name) {
    requireNoDropOut(stage.expr, "a stage with take_along_axis, a strided view or a reshape over a partial broadcast");
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel) {
        throw runtime_error("emitIndexMappedSpecializedBroadcast called on non-fused stage.");
    }
    if (expressionHasAnyOp(stage.expr, {ExprOp::ROPE})) {
        throw runtime_error("Index-mapped fused transpose emission does not support RoPE in the same fused stage yet.");
    }

    const std::optional<RaggedValuewiseExtentEmissionSpec> ragged_extent = findRaggedValuewiseExtentSpec(stage.expr);
    if (ragged_extent.has_value()) {
        validateRaggedExtentStageIsolation(stage, ragged_extent.value());
    }

    const std::vector<DataType> input_dtypes = collectInputSlotDTypes(stage.expr);
    const std::vector<DataType> output_dtypes = collectOutputDTypes(stage);
    const bool use_uint32_index_math = groupsSupportUInt32IndexMath(groups);
    const std::string index_type = emittedIndexType(use_uint32_index_math);

    std::ostringstream ss;
    emitRequiredHeaders(stage.expr, ss);

    emitKernelSignature(ss, stage.expr, input_dtypes, scalarStorageTypes(output_dtypes), kernel_name, KernelPointerAliasing::MayAlias);
    if (ragged_extent.has_value()) {
        const RaggedValuewiseExtentEmissionSpec& extent = ragged_extent.value();
        emitRaggedActiveValues(ss, extent);
        ss << "  const " << index_type << " thread_idx = " << emitFlatThreadIndexExpr(use_uint32_index_math) << ";\n";
        ss << "  const " << index_type << " grid_stride = static_cast<" << index_type
           << ">(blockDim.x) * static_cast<" << index_type << ">(gridDim.x);\n\n";
    } else {
        ss << "  " << index_type << " idx = " << emitFlatThreadIndexExpr(use_uint32_index_math) << ";\n\n";
    }

    for (uint32_t g = 0; g < groups.size(); ++g) {
        const SpecializedBroadcastGroup& group = groups[g];
        if (group.node_dims.size() != stage.expr.nodes.size()) {
            throw runtime_error("Index-mapped specialized broadcast group is missing per-node dimensions.");
        }

        std::string indent = "    ";
        if (ragged_extent.has_value()) {
            const uint64_t group_elements_per_value = specializedRaggedGroupElementsPerValue(ragged_extent.value(), group);
            ss << "  const unsigned long long runtime_numel_g" << g << "_u64 = active_values * " << group_elements_per_value << "ULL;\n";
            ss << "  const " << index_type << " runtime_numel_g" << g << " = static_cast<" << index_type
               << ">(runtime_numel_g" << g << "_u64 < " << emitUnsignedLiteral(group.numel, false)
               << " ? runtime_numel_g" << g << "_u64 : " << emitUnsignedLiteral(group.numel, false) << ");\n";
            ss << "  for (" << index_type << " idx = thread_idx; idx < runtime_numel_g" << g << "; idx += grid_stride) {\n";
        } else {
            ss << "  if (idx < " << emitUnsignedLiteral(group.numel, use_uint32_index_math) << ") {\n";
        }

        // Every output is evaluated before any is stored: an output may share storage with a root input (in-place
        // updates), and a later output read after an earlier store would see the new value. One scope per group
        // also writes a subexpression the outputs share once.
        PerIndexValueScope scope;
        std::vector<std::pair<uint32_t, std::string>> stores;
        for (uint32_t out_idx : group.output_indices) {
            if (out_idx >= stage.outputs.size()) {
                throw runtime_error("Index-mapped specialized broadcast output index out of range.");
            }
            const CompiledStageOutput& output = stage.outputs[out_idx];
            if (output.local_node_idx >= stage.expr.nodes.size()) {
                throw runtime_error("Index-mapped specialized broadcast output local node out of range.");
            }
            const DataType output_dtype = requireNodeOutputDType(stage.expr.nodes[output.local_node_idx]);
            const std::string value = emitIndexMappedScalarValue(ss,
                                                                  stage.expr,
                                                                  group,
                                                                  output.local_node_idx,
                                                                  "idx",
                                                                  group.output_dims,
                                                                  indent,
                                                                  use_uint32_index_math,
                                                                  "_g" + std::to_string(g),
                                                                  scope);
            stores.emplace_back(
                out_idx, castScalarExpr(value, emittedScalarNodeValueDType(stage.expr.nodes[output.local_node_idx]), output_dtype));
        }
        for (const auto& [out_idx, value] : stores) {
            ss << indent << "out" << out_idx << "[idx] = " << value << ";\n";
        }
        ss << "  }\n\n";
    }

    ss << "}\n";
    return ss.str();
}

// ---------------------------------------------------------------------------
// Strided-view gradients that tile their source, one thread per view element.
//
// AutoDiff through K views of one tensor that split it (a box's four coordinates, a GLU's two halves) gives the tensor's
// gradient as the sum of K STRIDED_VIEW_BACKWARD scatters. The index-mapped form runs a thread per source element, and
// each thread evaluates every scatter: K views' gradient chains, each at its own view index (and all but one thrown
// away), so a view element's chain is computed K * K times (BoxIoU, zip 2332: CIOU training 4.5x the kernel it
// replaces). Here a thread owns one view element: it evaluates each view's gradient there once, sharing what the K
// chains have in common, and evaluates every output of dims S at the K source elements of that view element. At
// source element s_k (in view k only), scatter j is view k's gradient when j == k and 0 otherwise, which the thread
// knows without decoding anything; those values are seeded into the per-index scope, so an output evaluated at s_k
// reads them instead of evaluating the scatters. Outputs of dims V (a loss computed from the same views) are evaluated
// at the view element itself, in the same scope.

static uint64_t viewTilingNumel(const std::vector<uint64_t>& dims) {
    uint64_t numel = 1;
    for (uint64_t d : dims) numel *= d;
    return numel;
}

// Whether K views of dims V and strides T at offsets 0, d, ..., (K - 1) d place every element of a packed source of
// numel_s elements exactly once: the views' axes plus the offsets as an axis (K, d), ordered by stride, are a packed
// layout of numel_s elements.
static bool viewsTileTheirSource(uint64_t numel_s,
                                 const std::vector<uint64_t>& view_dims,
                                 const std::vector<uint64_t>& view_strides,
                                 const std::vector<uint64_t>& offsets) {
    const uint64_t k = offsets.size();
    if (k < 2 || offsets.front() != 0 || viewTilingNumel(view_dims) * k != numel_s) return false;
    const uint64_t d = offsets[1];
    if (d == 0) return false;
    for (uint64_t i = 0; i < k; ++i) {
        if (offsets[i] != i * d) return false;
    }
    std::vector<std::pair<uint64_t, uint64_t>> axes;  // (stride, dim)
    for (size_t axis = 0; axis < view_dims.size(); ++axis) {
        if (view_dims[axis] > 1) axes.emplace_back(view_strides[axis], view_dims[axis]);
    }
    axes.emplace_back(d, k);
    std::sort(axes.begin(), axes.end());
    uint64_t expected_stride = 1;
    for (const auto& [stride, dim] : axes) {
        if (stride != expected_stride) return false;
        expected_stride *= dim;
    }
    return expected_stride == numel_s;
}

std::optional<ViewTilingRows> viewTilingRowsPlan(const CompiledExecutionStage& stage,
                                                 const std::vector<SpecializedBroadcastGroup>& groups) {
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel || groups.empty() ||
        stageHasTransposedMaterializedOutput(stage.outputs) || findRaggedValuewiseExtentSpec(stage.expr).has_value() ||
        expressionHasAnyOp(stage.expr, {ExprOp::ROPE, ExprOp::DROPOUT})) {
        return std::nullopt;
    }
    ViewTilingRows plan;
    std::vector<std::pair<uint64_t, uint32_t>> by_offset;
    for (uint32_t i = 0; i < stage.expr.nodes.size(); ++i) {
        const ExprNode& n = stage.expr.nodes[i];
        if (n.op != ExprOp::STRIDED_VIEW_BACKWARD) continue;
        if (n.view_dims.empty() || n.view_dims.size() != n.view_strides.size() || n.fill_dims.empty() || n.lhs == UINT32_MAX) {
            return std::nullopt;
        }
        if (by_offset.empty()) {
            plan.source_dims = n.fill_dims;
            plan.view_dims = n.view_dims;
            plan.view_strides = n.view_strides;
        } else if (n.fill_dims != plan.source_dims || n.view_dims != plan.view_dims || n.view_strides != plan.view_strides) {
            return std::nullopt;
        }
        by_offset.emplace_back(n.view_element_offset, i);
    }
    if (by_offset.size() < 2) return std::nullopt;
    std::sort(by_offset.begin(), by_offset.end());
    for (const auto& [offset, node] : by_offset) {
        plan.offsets.push_back(offset);
        plan.scatter_nodes.push_back(node);
    }
    const uint64_t numel_s = viewTilingNumel(plan.source_dims);
    if (!viewsTileTheirSource(numel_s, plan.view_dims, plan.view_strides, plan.offsets)) return std::nullopt;

    const uint64_t numel_v = viewTilingNumel(plan.view_dims);
    bool has_source_group = false;
    for (const SpecializedBroadcastGroup& group : groups) {
        if (group.node_dims.size() != stage.expr.nodes.size()) return std::nullopt;
        const bool source_group = group.output_dims == plan.source_dims && group.numel == numel_s;
        if (!source_group && !(group.output_dims == plan.view_dims && group.numel == numel_v)) {
            return std::nullopt;
        }
        has_source_group = has_source_group || source_group;
        // A group's node dims cover the nodes its outputs reach: the scatters and their operands are the S groups'.
        for (uint32_t scatter : plan.scatter_nodes) {
            const std::vector<uint64_t>& scatter_dims = group.node_dims[scatter];
            if (scatter_dims.empty() && !source_group) continue;
            if (scatter_dims != plan.source_dims || group.node_dims[stage.expr.nodes[scatter].lhs] != plan.view_dims) {
                return std::nullopt;
            }
        }
    }
    if (!has_source_group) return std::nullopt;
    return plan;
}

static std::string emitViewTilingRowsSpecializedBroadcast(const CompiledExecutionStage& stage,
                                                          const std::vector<SpecializedBroadcastGroup>& groups,
                                                          const std::string& kernel_name) {
    requireNoDropOut(stage.expr, "a stage whose strided-view gradients tile their source");
    const std::optional<ViewTilingRows> plan_opt = viewTilingRowsPlan(stage, groups);
    if (!plan_opt.has_value()) {
        throw runtime_error("emitViewTilingRowsSpecializedBroadcast called on a stage viewTilingRowsPlan does not accept.");
    }
    const ViewTilingRows& plan = plan_opt.value();

    const std::vector<DataType> input_dtypes = collectInputSlotDTypes(stage.expr);
    const std::vector<DataType> output_dtypes = collectOutputDTypes(stage);
    const bool use_uint32_index_math = groupsSupportUInt32IndexMath(groups);
    const std::string index_type = emittedIndexType(use_uint32_index_math);
    const uint64_t numel_v = viewTilingNumel(plan.view_dims);

    std::ostringstream ss;
    emitRequiredHeaders(stage.expr, ss);
    emitKernelSignature(ss, stage.expr, input_dtypes, scalarStorageTypes(output_dtypes), kernel_name, KernelPointerAliasing::MayAlias);
    ss << "  const " << index_type << " row = " << emitFlatThreadIndexExpr(use_uint32_index_math) << ";\n";
    ss << "  if (row < " << emitUnsignedLiteral(numel_v, use_uint32_index_math) << ") {\n";
    const std::string indent = "    ";

    // The view element's source offset: its row-major coordinates in V through the views' strides.
    ss << indent << index_type << " view_rest = row;\n";
    ss << indent << index_type << " view_source = 0;\n";
    for (size_t axis = plan.view_dims.size(); axis-- > 0;) {
        const uint64_t dim = plan.view_dims[axis];
        if (dim == 1) continue;
        ss << indent << "view_source += (view_rest % " << emitUnsignedLiteral(dim, use_uint32_index_math) << ") * "
           << emitUnsignedLiteral(plan.view_strides[axis], use_uint32_index_math) << ";\n";
        ss << indent << "view_rest /= " << emitUnsignedLiteral(dim, use_uint32_index_math) << ";\n";
    }
    std::vector<std::string> source_idx(plan.offsets.size());
    for (size_t k = 0; k < plan.offsets.size(); ++k) {
        source_idx[k] = "source_idx_" + std::to_string(k);
        ss << indent << "const " << index_type << " " << source_idx[k] << " = view_source + "
           << emitUnsignedLiteral(plan.offsets[k], use_uint32_index_math) << ";\n";
    }

    // The group whose outputs are of dims S evaluates the scatters' operands (its input layouts cover what they read).
    const SpecializedBroadcastGroup* source_group = nullptr;
    for (const SpecializedBroadcastGroup& group : groups) {
        if (group.output_dims == plan.source_dims) {
            source_group = &group;
            break;
        }
    }

    // Every output is evaluated before any is stored (an output may share storage with a root input), all in one scope.
    PerIndexValueScope scope;
    const std::string emission_scope = "_vt";
    std::vector<std::pair<std::string, std::string>> stores;  // (target, value)

    // Outputs of dims V first, then each view's gradient at the view element: the loss's forward values are the ones
    // the gradient chains read.
    for (const SpecializedBroadcastGroup& group : groups) {
        if (group.output_dims == plan.source_dims) continue;
        for (uint32_t out_idx : group.output_indices) {
            const CompiledStageOutput& output = stage.outputs.at(out_idx);
            const DataType output_dtype = requireNodeOutputDType(stage.expr.nodes.at(output.local_node_idx));
            const std::string value = emitIndexMappedScalarValue(
                ss, stage.expr, group, output.local_node_idx, "row", plan.view_dims, indent, use_uint32_index_math, emission_scope, scope);
            stores.emplace_back("out" + std::to_string(out_idx) + "[row]",
                                castScalarExpr(value, emittedScalarNodeValueDType(stage.expr.nodes[output.local_node_idx]), output_dtype));
        }
    }

    std::vector<std::string> view_gradient(plan.scatter_nodes.size());
    for (size_t k = 0; k < plan.scatter_nodes.size(); ++k) {
        const ExprNode& scatter = stage.expr.nodes[plan.scatter_nodes[k]];
        const std::string value = emitIndexMappedScalarValue(
            ss, stage.expr, *source_group, scatter.lhs, "row", plan.view_dims, indent, use_uint32_index_math, emission_scope, scope);
        view_gradient[k] = castScalarExpr(value, emittedScalarNodeValueDType(stage.expr.nodes[scatter.lhs]), emittedScalarNodeValueDType(scatter));
    }
    for (size_t k = 0; k < plan.scatter_nodes.size(); ++k) {
        for (size_t j = 0; j < plan.scatter_nodes.size(); ++j) {
            const ExprNode& scatter = stage.expr.nodes[plan.scatter_nodes[j]];
            const std::string zero = castScalarExpr("0.0f", DataType::FP32, emittedScalarNodeValueDType(scatter));
            scope.remember(plan.scatter_nodes[j], source_idx[k], plan.source_dims, indent, j == k ? view_gradient[k] : zero);
        }
    }

    // Each output of dims S: its K values, by view.
    std::vector<std::pair<uint32_t, std::vector<std::string>>> source_outputs;
    for (const SpecializedBroadcastGroup& group : groups) {
        if (group.output_dims != plan.source_dims) continue;
        for (uint32_t out_idx : group.output_indices) {
            source_outputs.emplace_back(out_idx, std::vector<std::string>(plan.offsets.size()));
        }
    }
    auto source_values_of = [&](uint32_t out_idx) -> std::vector<std::string>& {
        for (auto& [idx, values] : source_outputs) {
            if (idx == out_idx) return values;
        }
        throw runtime_error("emitViewTilingRowsSpecializedBroadcast lost an output of the source's dims.");
    };
    for (const SpecializedBroadcastGroup& group : groups) {
        if (group.output_dims != plan.source_dims) continue;
        for (size_t k = 0; k < plan.offsets.size(); ++k) {
            for (uint32_t out_idx : group.output_indices) {
                const CompiledStageOutput& output = stage.outputs.at(out_idx);
                const DataType output_dtype = requireNodeOutputDType(stage.expr.nodes.at(output.local_node_idx));
                const std::string value = emitIndexMappedScalarValue(ss,
                                                                      stage.expr,
                                                                      group,
                                                                      output.local_node_idx,
                                                                      source_idx[k],
                                                                      plan.source_dims,
                                                                      indent,
                                                                      use_uint32_index_math,
                                                                      emission_scope,
                                                                      scope);
                source_values_of(out_idx)[k] =
                    castScalarExpr(value, emittedScalarNodeValueDType(stage.expr.nodes[output.local_node_idx]), output_dtype);
            }
        }
    }

    for (const auto& [target, value] : stores) {
        ss << indent << target << " = " << value << ";\n";
    }
    // The K values of an output of dims S. Adjacent (d = 1) in 4, 8 or 16 bytes (four FP32 or 16-bit coordinates, two
    // 16-bit halves): one vector store where the address is aligned to it, which the thread checks; else one store
    // each.
    const uint64_t k_values = plan.offsets.size();
    for (const auto& [out_idx, values] : source_outputs) {
        const CompiledStageOutput& output = stage.outputs.at(out_idx);
        const DataType output_dtype = requireNodeOutputDType(stage.expr.nodes.at(output.local_node_idx));
        const uint64_t bytes = k_values * static_cast<uint64_t>(TensorDescriptor::getElementSizeInBytes(output_dtype));
        const std::string out = "out" + std::to_string(out_idx);
        const bool vector = plan.offsets[1] == 1 && (bytes == 4 || bytes == 8 || bytes == 16);
        if (!vector) {
            for (uint64_t k = 0; k < k_values; ++k) {
                ss << indent << out << "[" << source_idx[k] << "] = " << values[k] << ";\n";
            }
            continue;
        }
        const std::string storage = scalarStorageType(output_dtype);
        const std::string word = bytes == 4 ? "unsigned int" : bytes == 8 ? "uint2" : "uint4";
        const std::string packed = "packed_out" + std::to_string(out_idx);
        ss << indent << "{\n";
        ss << indent << "  alignas(" << bytes << ") " << storage << " " << packed << "[" << k_values << "] = {";
        for (uint64_t k = 0; k < k_values; ++k) {
            ss << (k == 0 ? "" : ", ") << values[k];
        }
        ss << "};\n";
        ss << indent << "  " << storage << "* const dst = " << out << " + " << source_idx[0] << ";\n";
        ss << indent << "  if ((reinterpret_cast<unsigned long long>(dst) & " << (bytes - 1) << "ULL) == 0ULL) {\n";
        ss << indent << "    *reinterpret_cast<" << word << "*>(dst) = *reinterpret_cast<const " << word << "*>(" << packed << ");\n";
        ss << indent << "  } else {\n";
        for (uint64_t k = 0; k < k_values; ++k) {
            ss << indent << "    dst[" << k << "] = " << packed << "[" << k << "];\n";
        }
        ss << indent << "  }\n";
        ss << indent << "}\n";
    }
    ss << "  }\n";
    ss << "}\n";
    return ss.str();
}

// ---------------------------------------------------------------------------
// RoPE, one thread per rotation pair.
//
// The per-element RoPE path makes every output element compute its own frequency (powf) and
// sincos and evaluate its input subgraph twice (own value and partner). Both lanes of a pair share
// the pair index and the position, so a thread that owns the pair computes the angle once, reads
// each input element once, and writes both lanes. The per-lane formulas are the per-element ones,
// so results are unchanged.
//
// Eligible: one broadcast group, no ragged extent, exactly one ROPE node whose result spans the
// group domain (head dim innermost, stride-1 output axis), no other index-aware ops, and no dynamic
// effective-sequence-length input. Everything else keeps the per-element path.
std::optional<uint32_t> ropePairPerThreadNode(const CompiledExecutionStage& stage,
                                             const std::vector<SpecializedBroadcastGroup>& groups) {
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel || groups.size() != 1 ||
        stageHasTransposedMaterializedOutput(stage.outputs) || findRaggedValuewiseExtentSpec(stage.expr).has_value()) {
        return std::nullopt;
    }
    std::optional<uint32_t> rope_node;
    for (uint32_t i = 0; i < stage.expr.nodes.size(); ++i) {
        const ExprOp op = stage.expr.nodes[i].op;
        if (op == ExprOp::STRIDED_VIEW || op == ExprOp::STRIDED_VIEW_BACKWARD || op == ExprOp::TRANSPOSE ||
            op == ExprOp::TAKE_ALONG_AXIS) {
            return std::nullopt;
        }
        if (op == ExprOp::ROPE) {
            if (rope_node.has_value()) {
                return std::nullopt;
            }
            rope_node = i;
        }
    }
    if (!rope_node.has_value()) {
        return std::nullopt;
    }
    const ExprNode& n = stage.expr.nodes[rope_node.value()];
    const SpecializedBroadcastGroup& group = groups.front();
    const size_t rank = group.output_dims.size();
    if (n.rope_effective_sequence_length_node != UINT32_MAX || rank < 2 || n.rope->head_dim_axis + 1 != rank ||
        n.rope->sequence_axis >= rank || group.node_dims.size() != stage.expr.nodes.size() ||
        group.node_dims[rope_node.value()] != group.output_dims || group.active_axes.size() != rank ||
        group.active_axes.back().output_stride != 1ULL || group.active_axes.back().dim != group.output_dims.back()) {
        return std::nullopt;
    }
    const uint64_t head_dim = group.output_dims.back();
    const uint64_t rotary_dim = n.rope->rotary_dim == 0 ? head_dim : n.rope->rotary_dim;
    if (head_dim < 2 || head_dim % 2 != 0 || rotary_dim < 2 || rotary_dim % 2 != 0 || rotary_dim > head_dim) {
        return std::nullopt;
    }
    return rope_node;
}

static std::string emitRopePairSpecializedBroadcast(const CompiledExecutionStage& stage,
                                                    const SpecializedBroadcastGroup& group,
                                                    uint32_t rope_idx,
                                                    const std::string& kernel_name) {
    requireNoDropOut(stage.expr, "a stage with RoPE");
    const PhysicalExpression& expr = stage.expr;
    const ExprNode& rope = expr.nodes.at(rope_idx);
    const std::vector<DataType> input_dtypes = collectInputSlotDTypes(expr);
    const std::vector<DataType> output_dtypes = collectOutputDTypes(stage);
    const bool u32 = groupSupportsUInt32IndexMath(group);
    const std::string index_type = emittedIndexType(u32);
    const size_t rank = group.output_dims.size();
    const uint64_t head_dim = group.output_dims.back();
    const uint64_t rotary_dim = rope.rope->rotary_dim == 0 ? head_dim : rope.rope->rotary_dim;
    const uint64_t pairs_per_row = head_dim / 2;
    const auto lit = [&](uint64_t v) { return emitUnsignedLiteral(v, u32); };

    std::ostringstream ss;
    emitRequiredHeaders(expr, ss);
    emitKernelSignature(ss, expr, input_dtypes, scalarStorageTypes(output_dtypes), kernel_name, KernelPointerAliasing::MayAlias);
    const std::string indent = "    ";
    ss << "  const " << index_type << " pair_idx = " << emitFlatThreadIndexExpr(u32) << ";\n";
    ss << "  if (pair_idx < " << lit(group.numel / 2) << ") {\n";
    for (size_t axis = 0; axis < rank; ++axis) {
        ss << indent << "const " << index_type << " out_dim_" << axis << " = " << lit(group.output_dims[axis]) << ";\n";
    }
    const std::string row_expr = isPowerOfTwo(pairs_per_row)
                                     ? "(pair_idx >> " + std::to_string(log2Exact(pairs_per_row)) + ")"
                                     : "(pair_idx / " + lit(pairs_per_row) + ")";
    ss << indent << "const " << index_type << " rope_row = " << row_expr << ";\n";
    ss << indent << "const " << index_type << " rope_slot = pair_idx - rope_row * " << lit(pairs_per_row) << ";\n";
    ss << indent << "const unsigned long long rope_rotary_dim = " << rotary_dim << "ULL;\n";
    ss << indent << "const unsigned long long rope_pair_index = static_cast<unsigned long long>(rope_slot);\n";
    // Lane 0 is the pair's first lane (rotate-half: d, interleaved: 2p); lane 1 its partner.
    const std::string rotated_d0 = rope.rope->interleaved ? "(rope_slot << 1)" : "rope_slot";
    const std::string rotated_d1 =
        rope.rope->interleaved ? "((rope_slot << 1) + " + lit(1) + ")" : "(rope_slot + " + lit(rotary_dim / 2) + ")";
    if (rotary_dim == head_dim) {
        ss << indent << "const bool rope_rotated = true;\n";
        ss << indent << "const " << index_type << " rope_d0 = " << rotated_d0 << ";\n";
        ss << indent << "const " << index_type << " rope_d1 = " << rotated_d1 << ";\n";
    } else {
        // Partial rotary: the trailing head_dim - rotary_dim elements pass through, two per slot.
        ss << indent << "const bool rope_rotated = rope_slot < " << lit(rotary_dim / 2) << ";\n";
        ss << indent << "const " << index_type << " rope_d0 = rope_rotated ? " << rotated_d0 << " : (" << lit(rotary_dim)
           << " + ((rope_slot - " << lit(rotary_dim / 2) << ") << 1));\n";
        ss << indent << "const " << index_type << " rope_d1 = rope_rotated ? " << rotated_d1 << " : (rope_d0 + " << lit(1) << ");\n";
    }
    ss << indent << "const " << index_type << " e0 = rope_row * " << lit(head_dim) << " + rope_d0;\n";
    ss << indent << "const " << index_type << " e1 = rope_row * " << lit(head_dim) << " + rope_d1;\n";

    // Offsets: full decode for lane 0; lane 1 differs only along the innermost axis.
    std::vector<size_t> all_used(group.used_input_slots.size());
    std::iota(all_used.begin(), all_used.end(), 0);
    for (uint32_t slot : group.used_input_slots) {
        ss << indent << index_type << " in" << slot << "_offset_e0 = " << lit(0) << ";\n";
    }
    emitSpecializedBroadcastOffsetMath(ss, group, all_used, "e0", "_e0", indent, u32);
    for (size_t used_i = 0; used_i < group.used_input_slots.size(); ++used_i) {
        const uint32_t slot = group.used_input_slots[used_i];
        const uint64_t inner = specializedBroadcastInnermostInputStride(group, used_i);
        ss << indent << "const " << index_type << " in" << slot << "_offset_e1 = in" << slot << "_offset_e0";
        if (inner == 1ULL) {
            ss << " + (rope_d1 - rope_d0)";
        } else if (inner != 0ULL) {
            ss << " + (rope_d1 - rope_d0) * " << lit(inner);
        }
        ss << ";\n";
    }

    // Nodes reachable only through RoPE position ids are evaluated by the angle emitter.
    std::vector<CompiledStageOutput> group_outputs;
    for (uint32_t out_idx : group.output_indices) group_outputs.push_back(stage.outputs.at(out_idx));
    const std::unordered_set<uint32_t> skip = collectIndexAwareInputNodesToSkipForFlatOutput(expr, group_outputs);
    const std::vector<uint32_t> required_nodes = orderedRequiredNodesForGroup(stage, group.output_indices);
    const std::array<std::string, 2> lanes{"_e0", "_e1"};
    for (uint32_t node_idx : required_nodes) {
        if (skip.contains(node_idx) || !shouldEmitScalarNodeDefinition(expr, node_idx)) {
            continue;
        }
        if (node_idx != rope_idx) {
            for (size_t k = 0; k < 2; ++k) {
                const std::string& suffix = lanes[k];
                emitScalarNodeSuffixed(ss, expr, node_idx, "e" + std::to_string(k), suffix, indent, "", 0, [&](uint32_t slot) {
                    return "in" + std::to_string(slot) + "[in" + std::to_string(slot) + "_offset" + suffix + "]";
                });
            }
            continue;
        }
        const DataType emitted_dtype = emittedScalarNodeValueDType(rope);
        const std::string output_type = scalarStorageType(emitted_dtype);
        ss << indent << "const float rope_v0 = " << emitResolvedScalarValueExprSuffixed(expr, rope.lhs, DataType::FP32, "_e0") << ";\n";
        ss << indent << "const float rope_v1 = " << emitResolvedScalarValueExprSuffixed(expr, rope.lhs, DataType::FP32, "_e1") << ";\n";
        ss << indent << "float rope_out0 = rope_v0;\n";
        ss << indent << "float rope_out1 = rope_v1;\n";
        ss << indent << "if (rope_rotated) {\n";
        // emitRopeSinCos writes its lines at indent + 4.
        emitRopeSinCos(ss, expr, rope_idx, "c_e0_" + std::to_string(rope.rope->sequence_axis),
                       "static_cast<float>(out_dim_" + std::to_string(rope.rope->sequence_axis) + ")", indent, &group,
                       group.output_dims.at(rope.rope->sequence_axis));
        // Same per-lane formulas as the per-element path (first lane: cur*c - peer*s; second: peer*s + cur*c).
        ss << indent << "    rope_out0 = rope_v0 * rope_c - rope_v1 * rope_s;\n";
        ss << indent << "    rope_out1 = rope_v0 * rope_s + rope_v1 * rope_c;\n";
        ss << indent << "}\n";
        ss << indent << "const " << output_type << " t" << rope_idx << "_e0 = " << castScalarExpr("rope_out0", DataType::FP32, emitted_dtype)
           << ";\n";
        ss << indent << "const " << output_type << " t" << rope_idx << "_e1 = " << castScalarExpr("rope_out1", DataType::FP32, emitted_dtype)
           << ";\n";
    }
    for (uint32_t out_idx : group.output_indices) {
        const CompiledStageOutput& output = stage.outputs[out_idx];
        const DataType output_dtype = requireNodeOutputDType(expr.nodes[output.local_node_idx]);
        for (size_t k = 0; k < 2; ++k) {
            ss << indent << "out" << out_idx << "[e" << k << "] = "
               << emitResolvedScalarValueExprSuffixed(expr, output.local_node_idx, output_dtype, lanes[k]) << ";\n";
        }
    }
    ss << "  }\n";
    ss << "}\n";
    return ss.str();
}

std::string CudaSourceEmitter::emitSpecializedBroadcast(const CompiledExecutionStage& stage,
                                                        const std::vector<SpecializedBroadcastGroup>& groups,
                                                        const std::string& kernel_name) {
    return emitSpecializedBroadcast(stage, groups, selectBroadcastForm(stage, groups), kernel_name);
}

// selection must be selectBroadcastForm(stage, groups); the strength reductions leave its inputs unchanged (emitFlat).
std::string CudaSourceEmitter::emitSpecializedBroadcast(const CompiledExecutionStage& stage,
                                                        const std::vector<SpecializedBroadcastGroup>& groups,
                                                        const FusedKernelFormSelection& selection,
                                                        const std::string& kernel_name) {
    std::string src;
    if (stage.kind == CompiledExecutionStage::Kind::FusedKernel && expressionHasStrengthReductions(stage.expr)) {
        CompiledExecutionStage reduced = stage;
        applyStrengthReductions(reduced.expr);
        src = emitSpecializedBroadcastImpl(reduced, groups, selection, kernel_name);
    } else {
        src = emitSpecializedBroadcastImpl(stage, groups, selection, kernel_name);
    }
    return src;
}

static std::string emitSpecializedBroadcastImpl(const CompiledExecutionStage& stage,
                                                const std::vector<SpecializedBroadcastGroup>& groups,
                                                const FusedKernelFormSelection& selection,
                                                const std::string& kernel_name) {
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel) {
        throw std::runtime_error("emitSpecializedBroadcast called on non-fused stage.");
    }
    if (groups.empty()) {
        throw std::runtime_error("emitSpecializedBroadcast requires at least one group.");
    }

    const std::optional<RaggedValuewiseExtentEmissionSpec> ragged_extent = findRaggedValuewiseExtentSpec(stage.expr);
    if (ragged_extent.has_value()) {
        validateRaggedExtentStageIsolation(stage, ragged_extent.value());
    }

    switch (selection.form) {
        case FusedKernelForm::BroadcastTiledTranspose:
            if (ragged_extent.has_value()) {
                throw std::runtime_error("ragged runtime extent is not supported with transposed materialized specialized broadcast outputs.");
            }
            if (expressionHasIndexAwareOps(stage.expr)) {
                throw std::runtime_error("RoPE/index-aware fused stages do not currently support transposed materialized outputs.");
            }
            return emitTiledTransposeMaterializedSpecializedBroadcast(stage, groups, kernel_name);
        case FusedKernelForm::BroadcastTiledLogicalTransposeConsumer:
            if (ragged_extent.has_value()) {
                throw std::runtime_error("ragged runtime extent is not supported with logical-transpose specialized broadcast stages.");
            }
            return emitTiledLogicalTransposeConsumerSpecializedBroadcast(stage, groups, kernel_name);
        case FusedKernelForm::BroadcastUnsupportedLogicalTranspose:
            if (ragged_extent.has_value()) {
                throw std::runtime_error("ragged runtime extent is not supported with logical-transpose specialized broadcast stages.");
            }
            // The planner makes a stage boundary of every transpose the consumer cannot read (ExecutionPlanner), and a
            // stage with outputs of several shapes is launched a group at a time; what is left would need dense
            // column-strided global reads, which Thor does not emit.
            throw std::runtime_error(
                "Internal error: a transpose that moves data in a fused stage is not one the tiled logical-transpose "
                "consumer can read, and the planner did not make it a stage boundary.");
        case FusedKernelForm::BroadcastIndexMapped:
            return emitIndexMappedSpecializedBroadcast(stage, groups, kernel_name);
        case FusedKernelForm::BroadcastViewTilingRows:
            return emitViewTilingRowsSpecializedBroadcast(stage, groups, kernel_name);
        case FusedKernelForm::BroadcastRopePair:
            return emitRopePairSpecializedBroadcast(stage, groups.front(), selection.rope_node, kernel_name);
        case FusedKernelForm::BroadcastWideVector:
            return emitWideSpecializedBroadcast(stage,
                                                groups,
                                                selection.vector_storage_dtype,
                                                selection.vector_compute_dtype,
                                                selection.elements_per_thread,
                                                kernel_name);
        case FusedKernelForm::BroadcastWideScalar:
            return emitWideScalarSpecializedBroadcast(stage, groups, kernel_name, selection.elements_per_thread);
        case FusedKernelForm::BroadcastVector2:
            return emitVector2SpecializedBroadcast(
                stage, groups, selection.vector_storage_dtype, selection.vector_compute_dtype, kernel_name);
        case FusedKernelForm::BroadcastScalar:
            break;
        case FusedKernelForm::FlatScalar:
        case FusedKernelForm::FlatWideScalar:
        case FusedKernelForm::FlatVector2:
        case FusedKernelForm::FlatTiledTranspose:
            throw std::runtime_error("emitSpecializedBroadcast was given a flat kernel form.");
    }

    const std::vector<DataType> input_dtypes = collectInputSlotDTypes(stage.expr);
    const std::vector<DataType> output_dtypes = collectOutputDTypes(stage);

    std::ostringstream ss;
    emitRequiredHeaders(stage.expr, ss);

    const bool use_uint32_index_math = groupsSupportUInt32IndexMath(groups);
    const std::string index_type = emittedIndexType(use_uint32_index_math);
    emitKernelSignature(ss, stage.expr, input_dtypes, scalarStorageTypes(output_dtypes), kernel_name, KernelPointerAliasing::MayAlias);
    if (ragged_extent.has_value()) {
        const RaggedValuewiseExtentEmissionSpec& extent = ragged_extent.value();
        emitRaggedActiveValues(ss, extent);
        ss << "  const " << index_type << " thread_idx = " << emitFlatThreadIndexExpr(use_uint32_index_math) << ";\n";
        ss << "  const " << index_type << " grid_stride = static_cast<" << index_type
           << ">(blockDim.x) * static_cast<" << index_type << ">(gridDim.x);\n\n";
    } else {
        ss << "  " << index_type << " idx = " << emitFlatThreadIndexExpr(use_uint32_index_math) << ";\n\n";
    }

    for (uint32_t g = 0; g < groups.size(); ++g) {
        const SpecializedBroadcastGroup& group = groups[g];
        const std::vector<uint32_t> required_nodes = orderedRequiredNodesForGroup(stage, group.output_indices);

        std::vector<size_t> all_used_indices(group.used_input_slots.size());
        std::iota(all_used_indices.begin(), all_used_indices.end(), 0);

        const std::string indent = "    ";
        if (ragged_extent.has_value()) {
            const uint64_t group_elements_per_value = specializedRaggedGroupElementsPerValue(ragged_extent.value(), group);
            ss << "  const unsigned long long runtime_numel_g" << g << "_u64 = active_values * " << group_elements_per_value << "ULL;\n";
            ss << "  const " << index_type << " runtime_numel_g" << g << " = static_cast<" << index_type
               << ">(runtime_numel_g" << g << "_u64 < " << emitUnsignedLiteral(group.numel, false)
               << " ? runtime_numel_g" << g << "_u64 : " << emitUnsignedLiteral(group.numel, false) << ");\n";
            ss << "  for (" << index_type << " idx = thread_idx; idx < runtime_numel_g" << g << "; idx += grid_stride) {\n";
        } else {
            ss << "  if (idx < " << emitUnsignedLiteral(group.numel, use_uint32_index_math) << ") {\n";
        }

        for (size_t axis = 0; axis < group.output_dims.size(); ++axis) {
            ss << indent << "const " << index_type << " out_dim_" << axis << " = "
               << emitUnsignedLiteral(group.output_dims[axis], use_uint32_index_math) << ";\n";
        }

        for (uint32_t input_slot : group.used_input_slots) {
            ss << indent << index_type << " in" << input_slot << "_offset = " << emitUnsignedLiteral(0, use_uint32_index_math) << ";\n";
        }

        if (!group.active_axes.empty()) {
            ss << "\n";
            emitSpecializedBroadcastOffsetMath(ss, group, all_used_indices, "idx", "", indent, use_uint32_index_math);
            ss << "\n";
        }

        for (uint32_t node_idx : required_nodes) {
            const ExprNode& node = stage.expr.nodes.at(node_idx);
            const bool is_extent_offsets_input = ragged_extent.has_value() && node.op == ExprOp::INPUT &&
                                                 node.input_slot == ragged_extent->partition_input_slot;
            if (is_extent_offsets_input || !shouldEmitScalarNodeDefinition(stage.expr, node_idx)) {
                continue;
            }
            emitScalarNode(ss, stage.expr, node_idx, /*broadcast_support=*/true, indent, &group);
        }

        ss << "\n";
        for (uint32_t out_idx : group.output_indices) {
            const CompiledStageOutput& output = stage.outputs[out_idx];
            const DataType output_dtype = requireNodeOutputDType(stage.expr.nodes[output.local_node_idx]);
            ss << indent << "out" << out_idx << "[idx] = "
               << emitResolvedScalarValueExpr(stage.expr, output.local_node_idx, output_dtype) << ";\n";
        }

        ss << "  }\n\n";
    }

    ss << "}\n";
    return ss.str();
}

}  // namespace ThorImplementation

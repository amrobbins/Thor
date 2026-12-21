// Which kernel form a fused stage gets (the fast-path gate side of the CUDA source emitter): vectorized storage and compute
// dtypes, ragged value-wise extents, wide and flat elements per thread, the transposed vector paths, and the fused gate's
// requirements. The emitter's files are listed in CudaSourceEmitterInternal.h.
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
bool expressionHasIndexAwareOps(const PhysicalExpression& expr) {
    return expressionNeedsOutputCoordinates(expr) || expressionHasAnyOp(expr, {ExprOp::STRIDED_VIEW_BACKWARD});
}

bool supportsVectorizedComputeDTypeForStorage(DataType storage_dtype, DataType compute_dtype) {
    switch (storage_dtype) {
        case DataType::FP16:
            return compute_dtype == DataType::FP16;
        case DataType::BF16:
            return compute_dtype == DataType::BF16;
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
            // FP8 storage supports BF16 intermediates by default while retaining
            // the explicit FP16 compute path for callers that request it.
            return compute_dtype == DataType::FP16 || compute_dtype == DataType::BF16;
        default:
            return false;
    }
}

std::optional<DataType> getVectorizedStageComputeDTypeImpl(const PhysicalExpression& expr, DataType storage_dtype) {
    std::optional<DataType> maybe_compute_dtype = std::nullopt;

    for (const ExprNode& node : expr.nodes) {
        if (node.op == ExprOp::INPUT || node.op == ExprOp::SCALAR_FP || node.op == ExprOp::RUNTIME_SCALAR ||
            node.op == ExprOp::TENSOR_RUNTIME_SCALAR) {
            continue;
        }

        const DataType compute_dtype = requireNodeComputeDType(node);
        if (!supportsVectorizedComputeDTypeForStorage(storage_dtype, compute_dtype)) {
            return std::nullopt;
        }
        if (!maybe_compute_dtype.has_value()) {
            maybe_compute_dtype = compute_dtype;
        } else if (maybe_compute_dtype.value() != compute_dtype) {
            return std::nullopt;
        }
    }

    if (!maybe_compute_dtype.has_value()) {
        const DataType default_compute_dtype = defaultComputeDType(storage_dtype);
        if (!supportsVectorizedComputeDTypeForStorage(storage_dtype, default_compute_dtype)) {
            return std::nullopt;
        }
        return default_compute_dtype;
    }

    return maybe_compute_dtype;
}

static std::optional<DataType> getVectorizedStageStorageDTypeImpl(
    const PhysicalExpression& expr,
    const std::vector<DataType>& input_dtypes,
    const std::vector<DataType>& output_dtypes,
    const std::unordered_set<uint32_t>* ignored_tensor_input_slots = nullptr) {
    if (input_dtypes.empty() || output_dtypes.empty()) {
        return std::nullopt;
    }
    if (expressionHasIndexAwareOps(expr)) {
        return std::nullopt;
    }

    std::optional<DataType> maybe_stage_dtype = std::nullopt;
    for (uint32_t slot = 0; slot < expr.inputs.size(); ++slot) {
        if (expr.inputs[slot].kind != NamedInput::Kind::Tensor ||
            (ignored_tensor_input_slots != nullptr && ignored_tensor_input_slots->contains(slot))) {
            continue;
        }

        const DataType dtype = input_dtypes.at(slot);
        if (!maybe_stage_dtype.has_value()) {
            maybe_stage_dtype = dtype;
        } else if (maybe_stage_dtype.value() != dtype) {
            return std::nullopt;
        }
    }

    if (!maybe_stage_dtype.has_value()) {
        return std::nullopt;
    }

    const DataType stage_dtype = maybe_stage_dtype.value();
    if (stage_dtype != DataType::FP16 && stage_dtype != DataType::BF16 && stage_dtype != DataType::FP8_E4M3 &&
        stage_dtype != DataType::FP8_E5M2) {
        return std::nullopt;
    }

    for (DataType dtype : output_dtypes) {
        if (dtype != stage_dtype) {
            return std::nullopt;
        }
    }

    if (!getVectorizedStageComputeDTypeImpl(expr, stage_dtype).has_value()) {
        return std::nullopt;
    }

    for (const ExprNode& node : expr.nodes) {
        if (node.op == ExprOp::SCALAR_FP || node.op == ExprOp::RUNTIME_SCALAR || node.op == ExprOp::TENSOR_RUNTIME_SCALAR) {
            continue;
        }

        if (node.op == ExprOp::INPUT) {
            if (ignored_tensor_input_slots != nullptr && ignored_tensor_input_slots->contains(node.input_slot)) {
                continue;
            }
            if (requireNodeInputTensorDType(node) != stage_dtype) {
                return std::nullopt;
            }
        }

        if (requireNodeOutputDType(node) != stage_dtype) {
            return std::nullopt;
        }

    }

    return stage_dtype;
}

bool nodeDependsOnRaggedExtent(const PhysicalExpression& expr,
                               uint32_t node_idx,
                               std::vector<int8_t>& memo) {
    if (node_idx >= expr.nodes.size()) {
        throw runtime_error("ragged valuewise extent dependency walk encountered an invalid node index.");
    }
    if (memo[node_idx] >= 0) {
        return memo[node_idx] != 0;
    }

    const ExprNode& node = expr.nodes[node_idx];
    if (node.op == ExprOp::RAGGED_VALUEWISE_EXTENT) {
        memo[node_idx] = 1;
        return true;
    }

    const bool depends =
        anyNodeOperand(node, [&](uint32_t parent_idx) { return nodeDependsOnRaggedExtent(expr, parent_idx, memo); });
    memo[node_idx] = depends ? 1 : 0;
    return depends;
}

std::string raggedActiveValueCountLoadIndex(const RaggedValuewiseExtentEmissionSpec& extent) {
    switch (extent.source) {
        case RaggedRuntimeExtentSource::DEVICE_OFFSETS:
            return std::to_string(extent.batch_size) + "ULL";
        case RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT:
            return "0ULL";
        case RaggedRuntimeExtentSource::HOST_EXTENT:
            break;
    }
    throw runtime_error("ragged valuewise extent has no device active-count source.");
}

void emitRaggedActiveValues(std::ostringstream& ss, const RaggedValuewiseExtentEmissionSpec& extent) {
    ss << "  const unsigned long long active_values_raw = static_cast<unsigned long long>(in" << extent.partition_input_slot << "["
       << raggedActiveValueCountLoadIndex(extent) << "]);\n";
    ss << "  const unsigned long long active_values = active_values_raw < " << extent.max_active_values
       << "ULL ? active_values_raw : " << extent.max_active_values << "ULL;\n";
}

static bool hasAnyRaggedValuewiseExtentMarker(const PhysicalExpression& expr) {
    return std::any_of(expr.nodes.begin(), expr.nodes.end(), [](const ExprNode& node) {
        return node.op == ExprOp::RAGGED_VALUEWISE_EXTENT;
    });
}

std::unordered_set<uint32_t> raggedValuewiseExtentPartitionInputSlots(const PhysicalExpression& expr) {
    std::unordered_set<uint32_t> slots;
    for (const ExprNode& node : expr.nodes) {
        if (node.op != ExprOp::RAGGED_VALUEWISE_EXTENT || node.rhs >= expr.nodes.size()) {
            continue;
        }
        const ExprNode& partition = expr.nodes[node.rhs];
        if (partition.op == ExprOp::INPUT && partition.input_slot < expr.inputs.size()) {
            slots.insert(partition.input_slot);
        }
    }
    return slots;
}

std::optional<RaggedValuewiseExtentEmissionSpec> findRaggedValuewiseExtentSpec(const PhysicalExpression& expr) {
    struct MarkerSpec {
        uint32_t node_idx = UINT32_MAX;
        RaggedValuewiseExtentEmissionSpec spec;
    };

    std::vector<MarkerSpec> markers;
    for (uint32_t node_idx = 0; node_idx < expr.nodes.size(); ++node_idx) {
        const ExprNode& node = expr.nodes[node_idx];
        if (node.op != ExprOp::RAGGED_VALUEWISE_EXTENT ||
            node.ragged_runtime_extent_source == RaggedRuntimeExtentSource::HOST_EXTENT) {
            continue;
        }
        if (node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
            throw runtime_error("ragged valuewise extent node has invalid values or offsets input.");
        }
        const ExprNode& partition_node = expr.nodes[node.rhs];
        if (partition_node.op != ExprOp::INPUT || partition_node.input_slot >= expr.inputs.size() ||
            expr.inputs[partition_node.input_slot].kind != NamedInput::Kind::Tensor) {
            throw runtime_error("ragged valuewise extent partition source must be a direct tensor input.");
        }
        const DataType partition_dtype = requireNodeInputTensorDType(partition_node);
        if (!isCanonicalRowPartitionOffsetDataType(partition_dtype)) {
            throw runtime_error(
                "device ragged valuewise extent source must use the canonical UINT32 or UINT64 row-partition dtype.");
        }
        if (node.ragged_runtime_batch_size == 0 || node.ragged_runtime_max_active_values == 0 ||
            node.ragged_runtime_elements_per_value == 0) {
            throw runtime_error("ragged valuewise extent metadata must be non-zero.");
        }

        RaggedValuewiseExtentEmissionSpec candidate;
        candidate.partition_input_slot = partition_node.input_slot;
        candidate.partition_node_idx = node.rhs;
        candidate.partition_dtype = partition_dtype;
        candidate.source = node.ragged_runtime_extent_source;
        candidate.batch_size = node.ragged_runtime_batch_size;
        candidate.max_active_values = node.ragged_runtime_max_active_values;
        candidate.elements_per_value = node.ragged_runtime_elements_per_value;
        markers.push_back(MarkerSpec{node_idx, candidate});
    }

    if (markers.empty()) {
        return std::nullopt;
    }

    const RaggedValuewiseExtentEmissionSpec partition = markers.front().spec;
    uint64_t launch_elements_per_value = partition.elements_per_value;
    for (const MarkerSpec& marker : markers) {
        const RaggedValuewiseExtentEmissionSpec& candidate = marker.spec;
        if (partition.partition_input_slot != candidate.partition_input_slot || partition.partition_dtype != candidate.partition_dtype ||
            partition.source != candidate.source || partition.batch_size != candidate.batch_size ||
            partition.max_active_values != candidate.max_active_values) {
            throw runtime_error("one fused kernel cannot combine different ragged row partitions.");
        }
        launch_elements_per_value = std::max(launch_elements_per_value, candidate.elements_per_value);
    }

    const bool mixed_widths = std::any_of(markers.begin(), markers.end(), [&](const MarkerSpec& marker) {
        return marker.spec.elements_per_value != launch_elements_per_value;
    });
    if (mixed_widths) {
        // Shape-changing ragged views are represented by ordinary STRIDED_VIEW nodes.
        // Their backward scatter expands a narrow per-row gradient back into the wider
        // source-row domain, then RAGGED_VALUEWISE_EXTENT re-wraps the scatter with that
        // source width.  Permit different widths only for that nested backward pattern.
        // Every consumer path from a narrower marker must pass through a scatter and then
        // through a controlling widest marker before reaching a terminal node.  This keeps
        // the historical rejection for unrelated mixed ragged extents.
        std::vector<std::vector<uint32_t>> consumers(expr.nodes.size());
        auto add_consumer = [&](uint32_t parent, uint32_t consumer) {
            if (parent != UINT32_MAX) {
                if (parent >= expr.nodes.size()) {
                    throw runtime_error("ragged extent consumer graph references an out-of-range parent node.");
                }
                consumers[parent].push_back(consumer);
            }
        };
        for (uint32_t node_idx = 0; node_idx < expr.nodes.size(); ++node_idx) {
            forEachNodeOperand(expr.nodes[node_idx], [&](uint32_t parent) { add_consumer(parent, node_idx); });
        }

        auto marker_width = [&](uint32_t node_idx) -> std::optional<uint64_t> {
            const ExprNode& node = expr.nodes.at(node_idx);
            if (node.op != ExprOp::RAGGED_VALUEWISE_EXTENT) return std::nullopt;
            return node.ragged_runtime_elements_per_value;
        };

        for (const MarkerSpec& marker : markers) {
            if (marker.spec.elements_per_value == launch_elements_per_value) {
                continue;
            }

            std::unordered_map<uint64_t, bool> memo;
            std::function<bool(uint32_t, bool, bool)> all_paths_are_shape_expansion =
                [&](uint32_t node_idx, bool saw_scatter, bool saw_controlling_marker) -> bool {
                const uint64_t state_key = (static_cast<uint64_t>(node_idx) << 2U) |
                                           (static_cast<uint64_t>(saw_scatter) << 1U) |
                                           static_cast<uint64_t>(saw_controlling_marker);
                auto memo_it = memo.find(state_key);
                if (memo_it != memo.end()) return memo_it->second;

                const ExprNode& node = expr.nodes.at(node_idx);
                saw_scatter = saw_scatter || node.op == ExprOp::STRIDED_VIEW_BACKWARD;
                const std::optional<uint64_t> width = marker_width(node_idx);
                saw_controlling_marker = saw_controlling_marker ||
                                         (saw_scatter && width.has_value() && width.value() == launch_elements_per_value);

                if (consumers[node_idx].empty()) {
                    const bool valid_terminal = saw_scatter && saw_controlling_marker;
                    memo.emplace(state_key, valid_terminal);
                    return valid_terminal;
                }
                for (uint32_t consumer : consumers[node_idx]) {
                    if (!all_paths_are_shape_expansion(consumer, saw_scatter, saw_controlling_marker)) {
                        memo.emplace(state_key, false);
                        return false;
                    }
                }
                memo.emplace(state_key, true);
                return true;
            };

            if (!all_paths_are_shape_expansion(marker.node_idx, false, false)) {
                throw runtime_error("one fused kernel cannot combine unrelated ragged runtime widths.");
            }
        }
    }

    RaggedValuewiseExtentEmissionSpec result = partition;
    result.elements_per_value = launch_elements_per_value;
    return result;
}

uint64_t specializedRaggedGroupElementsPerValue(const RaggedValuewiseExtentEmissionSpec& extent,
                                                const SpecializedBroadcastGroup& group) {
    if (extent.max_active_values == 0) {
        throw runtime_error("ragged specialized broadcast requires non-zero max_active_values.");
    }
    if ((group.numel % extent.max_active_values) != 0ULL) {
        throw runtime_error(
            "ragged specialized broadcast output capacity must be an integer number of elements per packed value.");
    }
    const uint64_t elements_per_value = group.numel / extent.max_active_values;
    if (elements_per_value == 0) {
        throw runtime_error("ragged specialized broadcast output elements per packed value must be non-zero.");
    }
    return elements_per_value;
}

std::optional<DataType> CudaSourceEmitter::getVectorizedStageStorageDType(const PhysicalExecutionStage& stage) {
    if (stage.kind != PhysicalExecutionStage::Kind::FusedKernel) {
        return std::nullopt;
    }
    // Device-ragged stages use dedicated packet eligibility.  The ordinary
    // homogeneous check cannot treat the structural partition tensor as value
    // data, and specialized broadcast must additionally prove packet-aligned
    // row boundaries before widening.
    if (hasAnyRaggedValuewiseExtentMarker(stage.expr)) {
        return std::nullopt;
    }
    return getVectorizedStageStorageDTypeImpl(stage.expr, collectInputSlotDTypes(stage.expr), collectOutputDTypes(stage));
}

std::optional<DataType> CudaSourceEmitter::getVectorizedStageStorageDType(const CompiledExecutionStage& stage) {
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel) {
        return std::nullopt;
    }
    if (hasAnyRaggedValuewiseExtentMarker(stage.expr)) {
        return std::nullopt;
    }
    return getVectorizedStageStorageDTypeImpl(stage.expr, collectInputSlotDTypes(stage.expr), collectOutputDTypes(stage));
}

std::optional<DataType> getRaggedFlatVectorizedStageStorageDType(const PhysicalExecutionStage& stage) {
    if (stage.kind != PhysicalExecutionStage::Kind::FusedKernel ||
        !findRaggedValuewiseExtentSpec(stage.expr).has_value() ||
        stageHasTransposedMaterializedOutput(stage.outputs) || expressionHasIndexAwareOps(stage.expr)) {
        return std::nullopt;
    }
    const std::unordered_set<uint32_t> structural_slots =
        raggedValuewiseExtentPartitionInputSlots(stage.expr);
    return getVectorizedStageStorageDTypeImpl(
        stage.expr, collectInputSlotDTypes(stage.expr), collectOutputDTypes(stage), &structural_slots);
}


uint64_t specializedBroadcastInnermostInputStride(const SpecializedBroadcastGroup& group, size_t used_input_index) {
    if (used_input_index >= group.used_input_slots.size()) {
        throw runtime_error("specialized broadcast used-input index out of range.");
    }
    for (const SpecializedBroadcastAxis& axis : group.active_axes) {
        if (axis.output_stride == 1ULL) {
            if (used_input_index >= axis.input_strides.size()) {
                throw runtime_error("specialized broadcast input stride metadata is incomplete.");
            }
            return axis.input_strides[used_input_index];
        }
    }
    return 0ULL;
}

// Packet ownership for the per-lane ("wide-scalar") packet kernels follows physical
// storage, not arithmetic precision: every tensor moves at most one 16-byte packet
// per thread. Any FP32 storage participant -> 4 scalars; BF16 or FP16 storage -> 8;
// FP8-only storage -> 16. Mixed BF16+FP16 without FP32 remains uncensused (1).
struct WideScalarStorageFamily {
    bool fp8 = false;
    bool bf16 = false;
    bool fp16 = false;
    bool fp32 = false;

    bool accept(DataType dtype) {
        switch (dtype) {
            case DataType::FP8_E4M3:
            case DataType::FP8_E5M2:
                fp8 = true;
                return true;
            case DataType::BF16:
                bf16 = true;
                return true;
            case DataType::FP16:
                fp16 = true;
                return true;
            case DataType::FP32:
                fp32 = true;
                return true;
            default:
                return false;
        }
    }

    uint32_t packetScalars() const {
        if (fp32) return 4u;
        if (bf16 && fp16) return 1u;
        if (bf16 || fp16) return 8u;
        if (fp8) return 16u;
        return 1u;
    }
};

std::optional<DataType> getWideSpecializedBroadcastVectorizedStageStorageDType(
    const CompiledExecutionStage& stage,
    const std::vector<SpecializedBroadcastGroup>& groups) {
    const bool has_index_mapped_ops = specializedBroadcastUsesIndexMappedEmission(stage, groups);
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel || groups.empty() ||
        stageHasTransposedMaterializedOutput(stage.outputs) || expressionHasIndexAwareOps(stage.expr) || has_index_mapped_ops) {
        return std::nullopt;
    }

    // Dense stages use the same packet family: a dense group is a ragged group
    // whose active extent is its full capacity.
    const std::optional<RaggedValuewiseExtentEmissionSpec> ragged_extent = findRaggedValuewiseExtentSpec(stage.expr);

    const std::unordered_set<uint32_t> structural_slots = raggedValuewiseExtentPartitionInputSlots(stage.expr);
    const std::optional<DataType> storage_dtype = getVectorizedStageStorageDTypeImpl(
        stage.expr, collectInputSlotDTypes(stage.expr), collectOutputDTypes(stage), &structural_slots);
    if (!storage_dtype.has_value() ||
        (storage_dtype.value() != DataType::BF16 && storage_dtype.value() != DataType::FP16)) {
        return std::nullopt;
    }

    constexpr uint64_t packet_scalars = 8ULL;
    for (const SpecializedBroadcastGroup& group : groups) {
        if (group.output_dims.empty() || group.used_input_slots.size() != group.used_input_load_kinds.size()) {
            return std::nullopt;
        }
        if ((group.output_dims.back() % packet_scalars) != 0ULL || (group.numel % packet_scalars) != 0ULL) {
            return std::nullopt;
        }
        if (ragged_extent.has_value() &&
            (specializedRaggedGroupElementsPerValue(ragged_extent.value(), group) % packet_scalars) != 0ULL) {
            return std::nullopt;
        }

        for (size_t used_i = 0; used_i < group.used_input_slots.size(); ++used_i) {
            if (structural_slots.contains(group.used_input_slots[used_i])) {
                return std::nullopt;
            }
            if (group.used_input_load_kinds[used_i] == SpecializedInputLoadKind::NativeVector &&
                specializedBroadcastInnermostInputStride(group, used_i) != 1ULL) {
                return std::nullopt;
            }
        }
    }

    return storage_dtype;
}

uint32_t wideScalarSpecializedBroadcastElementsPerThread(
    const CompiledExecutionStage& stage,
    const std::vector<SpecializedBroadcastGroup>& groups) {
    const bool has_index_mapped_ops = specializedBroadcastUsesIndexMappedEmission(stage, groups);
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel || groups.empty() ||
        stageHasTransposedMaterializedOutput(stage.outputs) || expressionHasIndexAwareOps(stage.expr) || has_index_mapped_ops) {
        return 1u;
    }

    // Dense stages use the same packet family as ragged ones (active extent =
    // full capacity).
    const std::optional<RaggedValuewiseExtentEmissionSpec> ragged_extent = findRaggedValuewiseExtentSpec(stage.expr);

    const std::unordered_set<uint32_t> structural_slots = raggedValuewiseExtentPartitionInputSlots(stage.expr);
    const std::vector<DataType> input_dtypes = collectInputSlotDTypes(stage.expr);
    const std::vector<DataType> output_dtypes = collectOutputDTypes(stage);
    WideScalarStorageFamily family;

    // First classify the physical value-storage family.  Compute dtype is
    // deliberately absent from this decision: the scalar-per-lane wide emitter
    // performs any low-precision -> FP32 promotion after the coalesced packet load.
    for (const SpecializedBroadcastGroup& group : groups) {
        if (group.output_dims.empty() || group.used_input_slots.size() != group.used_input_load_kinds.size()) {
            return 1u;
        }

        for (uint32_t slot : group.used_input_slots) {
            if (slot >= stage.expr.inputs.size() || structural_slots.contains(slot) ||
                stage.expr.inputs[slot].kind != NamedInput::Kind::Tensor || !family.accept(input_dtypes.at(slot))) {
                return 1u;
            }
        }
        for (uint32_t out_idx : group.output_indices) {
            if (out_idx >= output_dtypes.size() || !family.accept(output_dtypes[out_idx])) {
                return 1u;
            }
        }
    }

    const uint32_t full_packet_scalars = family.packetScalars();
    if (full_packet_scalars <= 1u) {
        return 1u;
    }

    // Then prove the broadcast mapping can preserve that packet ownership: the
    // packet may not cross a row/cycle boundary, native operands must be
    // contiguous, and scalar broadcasts must truly be invariant across it.
    // Row widths that are not a full-packet multiple take the widest smaller
    // packet that divides them (the fast-path gate only ordains full packets).
    const auto packet_fits = [&](uint32_t packet_scalars) {
        for (const SpecializedBroadcastGroup& group : groups) {
            if ((group.output_dims.back() % packet_scalars) != 0ULL || (group.numel % packet_scalars) != 0ULL ||
                (ragged_extent.has_value() &&
                 (specializedRaggedGroupElementsPerValue(ragged_extent.value(), group) % packet_scalars) != 0ULL)) {
                return false;
            }

            for (size_t used_i = 0; used_i < group.used_input_slots.size(); ++used_i) {
                const uint64_t inner_stride = specializedBroadcastInnermostInputStride(group, used_i);
                if (group.used_input_load_kinds[used_i] == SpecializedInputLoadKind::NativeVector) {
                    if (inner_stride != 1ULL) {
                        return false;
                    }
                } else if (inner_stride != 0ULL) {
                    return false;
                }
            }
        }
        return true;
    };
    for (uint32_t packet_scalars = full_packet_scalars; packet_scalars > 1u; packet_scalars /= 2u) {
        if (packet_fits(packet_scalars)) {
            return packet_scalars;
        }
    }
    return 1u;
}

std::optional<DataType> getSingleTensorInputStorageDType(const PhysicalExpression& expr, const std::vector<DataType>& input_dtypes) {
    std::optional<DataType> maybe_tensor_dtype = std::nullopt;

    for (uint32_t slot = 0; slot < expr.inputs.size(); ++slot) {
        if (expr.inputs[slot].kind != NamedInput::Kind::Tensor) {
            continue;
        }

        const DataType dtype = input_dtypes.at(slot);
        if (!maybe_tensor_dtype.has_value()) {
            maybe_tensor_dtype = dtype;
        } else if (maybe_tensor_dtype.value() != dtype) {
            return std::nullopt;
        }
    }

    return maybe_tensor_dtype;
}

// The ops the float2 lane form writes: its leaves and shape aliases, and the elementwise ops emitFloat2ElementwiseExpr
// gives a value for (the operand names are placeholders; only whether there is a value is read).
static bool isFloat2PathOp(ExprOp op) {
    switch (op) {
        case ExprOp::INPUT:
        case ExprOp::RUNTIME_SCALAR:
        case ExprOp::TENSOR_RUNTIME_SCALAR:
        case ExprOp::SCALAR_FP:
        case ExprOp::FILL:
        case ExprOp::RESHAPE:
        case ExprOp::UNSQUEEZE:
        case ExprOp::SQUEEZE:
            return true;
        default:
            return emitFloat2ElementwiseExpr(op, "lhs", "rhs").has_value();
    }
}

bool expressionUsesOnlyFloat2PathOps(const PhysicalExpression& expr) {
    return std::all_of(expr.nodes.begin(), expr.nodes.end(), [](const ExprNode& node) { return isFloat2PathOp(node.op); });
}

bool supportsMixedTwoByteFloat2TransposedVectorization(const PhysicalExpression& expr, DataType input_dtype, DataType output_dtype) {
    if (expressionHasIndexAwareOps(expr) || !expressionUsesOnlyFloat2PathOps(expr)) {
        return false;
    }

    if (input_dtype == output_dtype || !isTwoByteFloatDType(input_dtype) || !isTwoByteFloatDType(output_dtype)) {
        return false;
    }

    for (const ExprNode& node : expr.nodes) {
        switch (node.op) {
            case ExprOp::INPUT:
                if (requireNodeInputTensorDType(node) != input_dtype) {
                    return false;
                }
                break;
            case ExprOp::SCALAR_FP:
            case ExprOp::FILL:
            case ExprOp::RUNTIME_SCALAR:
            case ExprOp::TENSOR_RUNTIME_SCALAR:
                break;
            default:
                if (requireNodeComputeDType(node) != DataType::FP32) {
                    return false;
                }
                break;
        }
    }

    return true;
}

std::optional<DataType> mixedFp8TransposedVectorComputeDType(const PhysicalExpression& expr,
                                                             DataType input_dtype,
                                                             DataType output_dtype) {
    if (expressionHasIndexAwareOps(expr)) {
        return std::nullopt;
    }

    if (input_dtype == output_dtype || !isFp8DType(input_dtype) || !isFp8DType(output_dtype)) {
        return std::nullopt;
    }

    std::optional<DataType> maybe_compute_dtype = std::nullopt;
    for (const ExprNode& node : expr.nodes) {
        switch (node.op) {
            case ExprOp::INPUT:
                if (requireNodeInputTensorDType(node) != input_dtype) {
                    return std::nullopt;
                }
                break;
            case ExprOp::SCALAR_FP:
            case ExprOp::FILL:
            case ExprOp::RUNTIME_SCALAR:
            case ExprOp::TENSOR_RUNTIME_SCALAR:
                break;
            default: {
                const DataType compute_dtype = requireNodeComputeDType(node);
                if (compute_dtype != DataType::FP16 && compute_dtype != DataType::BF16) {
                    return std::nullopt;
                }
                if (!maybe_compute_dtype.has_value()) {
                    maybe_compute_dtype = compute_dtype;
                } else if (maybe_compute_dtype.value() != compute_dtype) {
                    return std::nullopt;
                }
                break;
            }
        }
    }

    return maybe_compute_dtype.value_or(defaultComputeDType(output_dtype));
}

bool supportsFloat2TransposedVectorization(const PhysicalExpression& expr, DataType input_dtype, DataType output_dtype) {
    if (expressionHasIndexAwareOps(expr) || !expressionUsesOnlyFloat2PathOps(expr)) {
        return false;
    }

    if (transposePackScalars(output_dtype) <= 1) {
        return false;
    }

    // This path computes the fused producer in fp32 pairs before packing the
    // low-precision transposed output: cross-width/cross-family storage, and
    // homogeneous low-precision storage computing in FP32 (the default policy).
    // Homogeneous storage with explicit BF16/FP16 compute uses the packed
    // half2/bfloat162 path instead.
    if (output_dtype == DataType::FP32) {
        return false;
    }

    for (const ExprNode& node : expr.nodes) {
        switch (node.op) {
            case ExprOp::INPUT:
                if (requireNodeInputTensorDType(node) != input_dtype) {
                    return false;
                }
                break;
            case ExprOp::SCALAR_FP:
            case ExprOp::FILL:
            case ExprOp::RUNTIME_SCALAR:
            case ExprOp::TENSOR_RUNTIME_SCALAR:
                break;
            default:
                if (requireNodeComputeDType(node) != DataType::FP32) {
                    return false;
                }
                break;
        }
    }

    return true;
}

bool supportsHalf2TransposedVectorization(const PhysicalExpression& expr, DataType input_dtype, DataType output_dtype) {
    if (expressionHasIndexAwareOps(expr)) {
        return false;
    }

    if (input_dtype == output_dtype || !isHalf2ComputeStorageDType(input_dtype) || !isHalf2ComputeStorageDType(output_dtype)) {
        return false;
    }
    if (transposePackScalars(output_dtype) <= 1) {
        return false;
    }

    for (const ExprNode& node : expr.nodes) {
        switch (node.op) {
            case ExprOp::INPUT:
                if (requireNodeInputTensorDType(node) != input_dtype) {
                    return false;
                }
                break;
            case ExprOp::SCALAR_FP:
            case ExprOp::FILL:
            case ExprOp::RUNTIME_SCALAR:
            case ExprOp::TENSOR_RUNTIME_SCALAR:
                break;
            default:
                if (requireNodeComputeDType(node) != DataType::FP16) {
                    return false;
                }
                break;
        }
    }

    return true;
}

bool shouldUseDecoupledLineVectorizedTranspose(const std::optional<DataType>& maybe_tensor_input_dtype, DataType output_dtype) {
    if (!maybe_tensor_input_dtype.has_value()) {
        return false;
    }

    const uint32_t input_pack_scalars = transposePackScalars(maybe_tensor_input_dtype.value());
    const uint32_t output_pack_scalars = transposePackScalars(output_dtype);
    return (input_pack_scalars != output_pack_scalars) && (std::max(input_pack_scalars, output_pack_scalars) > 1U);
}

uint32_t dataTypeStorageBytes(DataType dtype) {
    switch (dtype) {
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
            return 1;
        case DataType::FP16:
        case DataType::BF16:
            return 2;
        case DataType::FP32:
        case DataType::INT32:
        case DataType::UINT32:
            return 4;
        case DataType::INT64:
        case DataType::UINT64:
            return 8;
        case DataType::BOOLEAN:
        case DataType::UINT8:
        case DataType::INT8:
            return 1;
        case DataType::UINT16:
        case DataType::INT16:
            return 2;
        default:
            throw runtime_error("Unsupported dtype in dataTypeStorageBytes: " + TensorDescriptor::getElementTypeName(dtype));
    }
}

static uint32_t flatScalarElementsPerThreadImpl(const std::vector<DataType>& input_dtypes, const std::vector<DataType>& output_dtypes) {
    uint32_t max_storage_bytes = 1;

    for (DataType dtype : input_dtypes) {
        max_storage_bytes = std::max(max_storage_bytes, dataTypeStorageBytes(dtype));
    }
    for (DataType dtype : output_dtypes) {
        max_storage_bytes = std::max(max_storage_bytes, dataTypeStorageBytes(dtype));
    }

    return std::max<uint32_t>(1, 16u / max_storage_bytes);
}

static uint32_t raggedWideScalarFlatElementsPerThread(const PhysicalExecutionStage& stage) {
    if (stage.kind != PhysicalExecutionStage::Kind::FusedKernel ||
        !findRaggedValuewiseExtentSpec(stage.expr).has_value() ||
        stageHasTransposedMaterializedOutput(stage.outputs) || expressionHasIndexAwareOps(stage.expr)) {
        return 1u;
    }

    const std::unordered_set<uint32_t> structural_slots =
        raggedValuewiseExtentPartitionInputSlots(stage.expr);
    const std::vector<DataType> input_dtypes = collectInputSlotDTypes(stage.expr);
    const std::vector<DataType> output_dtypes = collectOutputDTypes(stage);

    WideScalarStorageFamily family;
    for (uint32_t slot = 0; slot < stage.expr.inputs.size(); ++slot) {
        if (structural_slots.contains(slot)) {
            continue;
        }
        // Runtime scalars are read once per thread and never packetized, so they do
        // not take part in packet ownership.
        if (stage.expr.inputs[slot].kind != NamedInput::Kind::Tensor) {
            continue;
        }
        if (!family.accept(input_dtypes.at(slot))) {
            return 1u;
        }
    }
    for (DataType dtype : output_dtypes) {
        if (!family.accept(dtype)) {
            return 1u;
        }
    }

    // Homogeneous BF16/FP16 storage keeps the proven eight-scalar / 16-byte packet
    // even when the expression computes in FP32 (the default for low-precision
    // storage): the emitter unpacks each lane after the coalesced load, evaluates it
    // in the resolved compute dtype, then repacks. FP8-only storage owns sixteen
    // scalars; any FP32 storage keeps one float4 per FP32 tensor per thread.
    return family.packetScalars();
}

static bool fusedGateOrdinaryFloatDType(DataType dtype) {
    return dtype == DataType::BF16 || dtype == DataType::FP16 || dtype == DataType::FP32;
}

static bool fusedGateAllSameDType(const std::vector<DataType>& dtypes, DataType dtype) {
    return !dtypes.empty() && std::all_of(dtypes.begin(), dtypes.end(), [dtype](DataType candidate) {
        return candidate == dtype;
    });
}

std::optional<uint32_t> CudaSourceEmitter::fusedGateRequiredFlatElementsPerThread(
    const PhysicalExecutionStage& stage) {
    if (stage.kind != PhysicalExecutionStage::Kind::FusedKernel ||
        stageHasTransposedMaterializedOutput(stage.outputs) || expressionHasIndexAwareOps(stage.expr) ||
        expressionHasAnyOp(stage.expr, {ExprOp::STRIDED_VIEW})) {
        return std::nullopt;
    }

    const bool is_ragged = hasAnyRaggedValuewiseExtentMarker(stage.expr);
    const std::unordered_set<uint32_t> structural_slots =
        is_ragged ? raggedValuewiseExtentPartitionInputSlots(stage.expr) : std::unordered_set<uint32_t>{};
    const std::vector<DataType> input_dtypes = collectInputSlotDTypes(stage.expr);
    const std::vector<DataType> output_dtypes = collectOutputDTypes(stage);

    std::vector<DataType> value_dtypes;
    value_dtypes.reserve(stage.expr.inputs.size() + output_dtypes.size());
    for (uint32_t slot = 0; slot < stage.expr.inputs.size(); ++slot) {
        if (structural_slots.contains(slot)) {
            continue;
        }
        // The fast-path gate intentionally covers the ordinary tensor-streaming families
        // established by the census. Runtime scalar and other non-tensor inputs are
        // left outside the invariant until separately benchmarked.
        if (stage.expr.inputs[slot].kind != NamedInput::Kind::Tensor) {
            return std::nullopt;
        }
        const DataType dtype = input_dtypes.at(slot);
        if (!fusedGateOrdinaryFloatDType(dtype)) {
            return std::nullopt;
        }
        value_dtypes.push_back(dtype);
    }
    for (DataType dtype : output_dtypes) {
        if (!fusedGateOrdinaryFloatDType(dtype)) {
            return std::nullopt;
        }
        value_dtypes.push_back(dtype);
    }
    if (value_dtypes.empty()) {
        return std::nullopt;
    }

    // Homogeneous BF16/FP16 flat streaming is ordained at one 16-byte packet
    // (eight logical scalars) per thread for both dense and packed-ragged stages.
    if (fusedGateAllSameDType(value_dtypes, DataType::BF16) ||
        fusedGateAllSameDType(value_dtypes, DataType::FP16)) {
        return 8u;
    }

    // Homogeneous FP32 and every benchmarked BF16/FP16<->FP32 mixed flat family
    // use the proven dense-mixed ownership rule: four logical values per thread,
    // preserving one coalesced float4 transaction for every FP32 tensor.
    if (std::any_of(value_dtypes.begin(), value_dtypes.end(), [](DataType dtype) {
            return dtype == DataType::FP32;
        })) {
        return 4u;
    }

    // Mixed BF16/FP16 without FP32 is intentionally not gated yet; it was not part
    // of the benchmark-supported sequence and should not be constrained by inference.
    return std::nullopt;
}

// The packet width of the flat wide-scalar and scalar forms (selectFlatForm). It classifies a stage as ragged by any
// RAGGED_VALUEWISE_EXTENT marker, and so may return a packed width for a stage the vector form does not take.
static uint32_t flatPacketElementsPerThread(const PhysicalExecutionStage& stage) {
    if (stage.kind != PhysicalExecutionStage::Kind::FusedKernel) {
        return 1;
    }
    if (stageHasTransposedMaterializedOutput(stage.outputs)) {
        return 1;
    }
    if (expressionHasIndexAwareOps(stage.expr)) {
        return 1;
    }

    const std::optional<DataType> vectorized_dtype = hasAnyRaggedValuewiseExtentMarker(stage.expr)
                                                        ? getRaggedFlatVectorizedStageStorageDType(stage)
                                                        : CudaSourceEmitter::getVectorizedStageStorageDType(stage);
    if (vectorized_dtype.has_value()) {
        switch (vectorized_dtype.value()) {
            case DataType::FP16:
            case DataType::BF16:
                return 8;
            case DataType::FP8_E4M3:
            case DataType::FP8_E5M2:
                return 16;
            default:
                break;
        }
    }

    // The flat ragged path above handles packed low-precision arithmetic. The
    // wide-scalar fallback is storage-driven: homogeneous BF16/FP16 storage uses
    // eight logical values/thread even when compute is FP32, while any FP32
    // storage uses the proven four-value mixed geometry.
    if (hasAnyRaggedValuewiseExtentMarker(stage.expr)) {
        return raggedWideScalarFlatElementsPerThread(stage);
    }

    // Only packetized tensors decide the packet width; runtime scalars (for example
    // an FP32 learning rate) are read once per thread.
    const std::vector<DataType> all_input_dtypes = collectInputSlotDTypes(stage.expr);
    std::vector<DataType> tensor_input_dtypes;
    for (uint32_t slot = 0; slot < stage.expr.inputs.size(); ++slot) {
        if (stage.expr.inputs[slot].kind == NamedInput::Kind::Tensor) {
            tensor_input_dtypes.push_back(all_input_dtypes.at(slot));
        }
    }
    return flatScalarElementsPerThreadImpl(tensor_input_dtypes, collectOutputDTypes(stage));
}

// Scalars per thread of the packed vector2 flat form: four packed pairs (one 16-byte packet) of BF16 / FP16, eight
// pairs of FP8 (one 16-byte packet).
static uint32_t vector2FlatPacketScalars(DataType storage_dtype) {
    switch (storage_dtype) {
        case DataType::FP16:
        case DataType::BF16:
            return 8;
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
            return 16;
        default:
            throw runtime_error("vector2 flat form selected for a non-vectorizable storage dtype.");
    }
}

FusedKernelFormSelection CudaSourceEmitter::selectFlatForm(const PhysicalExecutionStage& stage, bool use_uint32_index_math) {
    FusedKernelFormSelection selection;
    selection.use_uint32_index_math = use_uint32_index_math;
    selection.compiled_at_stamp =
        expressionNeedsOutputCoordinates(stage.expr) || expressionHasAnyOp(stage.expr, {ExprOp::STRIDED_VIEW});

    if (stage.kind == PhysicalExecutionStage::Kind::FusedKernel && stageHasTransposedMaterializedOutput(stage.outputs)) {
        selection.form = FusedKernelForm::FlatTiledTranspose;
        selection.elements_per_thread = 1;
        selection.launch_kind = CompiledEquation::LaunchKind::FusedTiledTranspose;
        selection.tiled_transpose_pack_scalars = tiledTransposePackScalars(stage);
        selection.uses_uint32_numel_arg = false;
        selection.uses_uint32_tiled_transpose_index_math = use_uint32_index_math;
        return selection;
    }

    selection.launch_kind = CompiledEquation::LaunchKind::Flat;
    selection.uses_uint32_numel_arg = use_uint32_index_math;
    if (stage.kind == PhysicalExecutionStage::Kind::FusedKernel) {
        // The vector form classifies a stage as ragged by a device runtime extent (the kernel's grid-stride loop).
        const std::optional<DataType> vectorized_dtype = findRaggedValuewiseExtentSpec(stage.expr).has_value()
                                                             ? getRaggedFlatVectorizedStageStorageDType(stage)
                                                             : getVectorizedStageStorageDType(stage);
        if (vectorized_dtype.has_value()) {
            const std::optional<DataType> compute_dtype = getVectorizedStageComputeDTypeImpl(stage.expr, vectorized_dtype.value());
            if (!compute_dtype.has_value()) {
                throw runtime_error("Vectorized fused stage lost its compute dtype after eligibility selection.");
            }
            selection.form = FusedKernelForm::FlatVector2;
            selection.vector_storage_dtype = vectorized_dtype.value();
            selection.vector_compute_dtype = compute_dtype.value();
            selection.elements_per_thread = vector2FlatPacketScalars(vectorized_dtype.value());
            return selection;
        }
    }

    selection.elements_per_thread = flatPacketElementsPerThread(stage);
    selection.form = selection.elements_per_thread > 1 ? FusedKernelForm::FlatWideScalar : FusedKernelForm::FlatScalar;
    return selection;
}

uint32_t CudaSourceEmitter::flatElementsPerThread(const PhysicalExecutionStage& stage) {
    return selectFlatForm(stage).elements_per_thread;
}

uint32_t CudaSourceEmitter::tiledTransposePackScalars(const PhysicalExecutionStage& stage) {
    if (stage.kind != PhysicalExecutionStage::Kind::FusedKernel || !stageHasTransposedMaterializedOutput(stage.outputs)) {
        return 1;
    }

    const CompiledStageOutput& output = requireSingleTransposedMaterializedOutput(stage);
    const std::vector<DataType> input_dtypes = collectInputSlotDTypes(stage.expr);
    const DataType output_dtype = requireNodeOutputDType(stage.expr.nodes[output.local_node_idx]);
    const std::optional<DataType> maybe_tensor_input_dtype = getSingleTensorInputStorageDType(stage.expr, input_dtypes);
    if (shouldUseDecoupledLineVectorizedTranspose(maybe_tensor_input_dtype, output_dtype)) {
        return 1;
    }
    return transposePackScalars(output_dtype);
}

uint32_t CudaSourceEmitter::tiledTransposePackScalars(const CompiledExecutionStage& stage) {
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel || !stageHasTransposedMaterializedOutput(stage.outputs)) {
        return 1;
    }

    const CompiledStageOutput& output = requireSingleTransposedMaterializedOutput(stage);
    const std::vector<DataType> input_dtypes = collectInputSlotDTypes(stage.expr);
    const DataType output_dtype = requireNodeOutputDType(stage.expr.nodes[output.local_node_idx]);
    const std::optional<DataType> maybe_tensor_input_dtype = getSingleTensorInputStorageDType(stage.expr, input_dtypes);
    if (shouldUseDecoupledLineVectorizedTranspose(maybe_tensor_input_dtype, output_dtype)) {
        return 1;
    }
    return transposePackScalars(output_dtype);
}

bool CudaSourceEmitter::specializedBroadcastUsesTiledLogicalTransposeConsumerLaunch(const CompiledExecutionStage& stage,
                                                                                    const std::vector<SpecializedBroadcastGroup>& groups) {
    return tryFindTiledLogicalTransposeConsumerFrontiers(stage, groups).has_value();
}

bool CudaSourceEmitter::broadcastGroupsNeedSeparateLaunches(const CompiledExecutionStage& stage,
                                                           const std::vector<SpecializedBroadcastGroup>& groups) {
    return stage.kind == CompiledExecutionStage::Kind::FusedKernel && groups.size() > 1 &&
           !stageHasTransposedMaterializedOutput(stage.outputs) && !findRaggedValuewiseExtentSpec(stage.expr).has_value() &&
           stageHasDataMovingTranspose(stage, groups);
}


std::optional<uint32_t> CudaSourceEmitter::fusedGateRequiredSpecializedBroadcastElementsPerThread(
    const CompiledExecutionStage& stage,
    const std::vector<SpecializedBroadcastGroup>& groups) {
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel || groups.empty() ||
        stageHasTransposedMaterializedOutput(stage.outputs) || expressionHasAnyOp(stage.expr, {ExprOp::TRANSPOSE}) ||
        expressionHasIndexAwareOps(stage.expr) || specializedBroadcastUsesIndexMappedEmission(stage, groups)) {
        return std::nullopt;
    }

    const std::optional<RaggedValuewiseExtentEmissionSpec> ragged_extent = findRaggedValuewiseExtentSpec(stage.expr);
    const bool is_ragged = ragged_extent.has_value();
    const std::unordered_set<uint32_t> structural_slots =
        is_ragged ? raggedValuewiseExtentPartitionInputSlots(stage.expr) : std::unordered_set<uint32_t>{};
    const std::vector<DataType> input_dtypes = collectInputSlotDTypes(stage.expr);
    const std::vector<DataType> output_dtypes = collectOutputDTypes(stage);

    std::vector<DataType> value_dtypes;
    for (const SpecializedBroadcastGroup& group : groups) {
        if (group.output_dims.empty() || group.used_input_slots.size() != group.used_input_load_kinds.size()) {
            return std::nullopt;
        }
        for (uint32_t slot : group.used_input_slots) {
            if (slot >= stage.expr.inputs.size() || structural_slots.contains(slot) ||
                stage.expr.inputs[slot].kind != NamedInput::Kind::Tensor) {
                return std::nullopt;
            }
            const DataType dtype = input_dtypes.at(slot);
            if (!fusedGateOrdinaryFloatDType(dtype)) {
                return std::nullopt;
            }
            value_dtypes.push_back(dtype);
        }
        for (uint32_t out_idx : group.output_indices) {
            if (out_idx >= output_dtypes.size() || !fusedGateOrdinaryFloatDType(output_dtypes[out_idx])) {
                return std::nullopt;
            }
            value_dtypes.push_back(output_dtypes[out_idx]);
        }
    }
    if (value_dtypes.empty()) {
        return std::nullopt;
    }

    // Dense and device-ragged specialized broadcast share one packet family:
    // homogeneous BF16/FP16 storage owns one 16-byte packet (eight scalars) per
    // tensor per thread, and any FP32 storage participant uses four scalars so
    // each FP32 tensor still moves one float4 per thread.
    uint32_t required_elements_per_thread = 0u;
    if (fusedGateAllSameDType(value_dtypes, DataType::BF16) || fusedGateAllSameDType(value_dtypes, DataType::FP16)) {
        required_elements_per_thread = 8u;
    } else if (std::any_of(value_dtypes.begin(), value_dtypes.end(), [](DataType dtype) { return dtype == DataType::FP32; })) {
        required_elements_per_thread = 4u;
    } else {
        // As with the flat fast-path gate, mixed BF16/FP16 without FP32 remains
        // intentionally outside the benchmark-backed invariant.
        return std::nullopt;
    }

    for (const SpecializedBroadcastGroup& group : groups) {
        const uint64_t packet_scalars = required_elements_per_thread;
        if ((group.output_dims.back() % packet_scalars) != 0ULL ||
            (group.numel % packet_scalars) != 0ULL) {
            return std::nullopt;
        }
        if (is_ragged &&
            (specializedRaggedGroupElementsPerValue(ragged_extent.value(), group) % packet_scalars) != 0ULL) {
            return std::nullopt;
        }

        for (size_t used_i = 0; used_i < group.used_input_slots.size(); ++used_i) {
            const uint64_t inner_stride = specializedBroadcastInnermostInputStride(group, used_i);
            if (group.used_input_load_kinds[used_i] == SpecializedInputLoadKind::NativeVector) {
                if (inner_stride != 1ULL) {
                    return std::nullopt;
                }
            } else if (inner_stride != 0ULL) {
                // Gate only the packet mappings proven by the census: contiguous
                // native-vector operands and true scalar broadcasts reused across
                // the packet. Row/column/outer forms that lower to these patterns
                // are included; exotic scalar-pack coordinate mappings are not.
                return std::nullopt;
            }
        }
    }

    return required_elements_per_thread;
}

// The wide-scalar packet width that dispatch actually uses. When only a two-lane
// packet fits and the stage already computes in packed BF16/FP16 (explicit
// request), the vector2 broadcast emitter owns the same two lanes with paired
// arithmetic, so it is preferred.
uint32_t dispatchedWideScalarSpecializedBroadcastElementsPerThread(const CompiledExecutionStage& stage,
                                                                   const std::vector<SpecializedBroadcastGroup>& groups) {
    const uint32_t packet_scalars = wideScalarSpecializedBroadcastElementsPerThread(stage, groups);
    if (packet_scalars <= 2u && CudaSourceEmitter::getVectorizedStageStorageDType(stage).has_value()) {
        return 1u;
    }
    return packet_scalars;
}

bool specializedBroadcastUsesIndexMappedEmission(const CompiledExecutionStage& stage,
                                                 const std::vector<SpecializedBroadcastGroup>& groups) {
    // A transpose here moves no data (a data-moving one takes a tiled form): an alias the index-mapped form follows.
    return expressionHasAnyOp(stage.expr,
                              {ExprOp::TAKE_ALONG_AXIS, ExprOp::STRIDED_VIEW, ExprOp::STRIDED_VIEW_BACKWARD, ExprOp::TRANSPOSE}) ||
           std::any_of(groups.begin(), groups.end(), [](const SpecializedBroadcastGroup& group) { return group.index_mapped_reshape; });
}

FusedKernelFormSelection CudaSourceEmitter::selectBroadcastForm(const CompiledExecutionStage& stage,
                                                                const std::vector<SpecializedBroadcastGroup>& groups) {
    FusedKernelFormSelection selection;
    selection.uses_uint32_numel_arg = false;
    selection.use_uint32_index_math = specializedBroadcastUsesUInt32IndexMath(groups);

    // The tiled forms: a transposed materialized output, or a logical transpose inside the stage that moves data.
    const bool transposed_output = stageHasTransposedMaterializedOutput(stage.outputs);
    if (transposed_output || stageHasDataMovingTranspose(stage, groups)) {
        selection.elements_per_thread = 1;
        selection.launch_kind = CompiledEquation::LaunchKind::FusedTiledTranspose;
        selection.uses_uint32_tiled_transpose_index_math = specializedBroadcastUsesUInt32IndexMath(groups);
        if (transposed_output) {
            selection.form = FusedKernelForm::BroadcastTiledTranspose;
            selection.tiled_transpose_pack_scalars = tiledTransposePackScalars(stage);
        } else if (specializedBroadcastUsesTiledLogicalTransposeConsumerLaunch(stage, groups)) {
            selection.form = FusedKernelForm::BroadcastTiledLogicalTransposeConsumer;
            selection.tiled_transpose_pack_scalars = tiledLogicalTransposeConsumerPackScalars(stage, groups);
        } else {
            selection.form = FusedKernelForm::BroadcastUnsupportedLogicalTranspose;
        }
        return selection;
    }

    if (groups.size() > 1) {
        selection.launch_kind = CompiledEquation::LaunchKind::BroadcastGrouped;
        selection.num_broadcast_groups = static_cast<uint32_t>(groups.size());
    } else {
        selection.launch_kind = CompiledEquation::LaunchKind::Flat;
    }

    if (const std::optional<ViewTilingRows> tiling = viewTilingRowsPlan(stage, groups); tiling.has_value()) {
        // One thread per view element, writing its K source elements: the launch counts the largest group (dims S) in
        // K-element packets.
        selection.form = FusedKernelForm::BroadcastViewTilingRows;
        selection.elements_per_thread = static_cast<uint32_t>(tiling->offsets.size());
        return selection;
    }
    if (specializedBroadcastUsesIndexMappedEmission(stage, groups)) {
        selection.form = FusedKernelForm::BroadcastIndexMapped;  // one element per thread
        selection.elements_per_thread = 1;
        return selection;
    }
    if (const std::optional<uint32_t> rope_node = ropePairPerThreadNode(stage, groups); rope_node.has_value()) {
        selection.form = FusedKernelForm::BroadcastRopePair;  // one thread per RoPE pair
        selection.elements_per_thread = 2;
        selection.rope_node = rope_node.value();
        return selection;
    }
    if (const std::optional<DataType> wide_dtype = getWideSpecializedBroadcastVectorizedStageStorageDType(stage, groups);
        wide_dtype.has_value()) {
        const std::optional<DataType> compute_dtype = getVectorizedStageComputeDTypeImpl(stage.expr, wide_dtype.value());
        if (!compute_dtype.has_value()) {
            throw runtime_error("Wide ragged specialized-broadcast stage lost its compute dtype after eligibility selection.");
        }
        selection.form = FusedKernelForm::BroadcastWideVector;  // one 16-byte BF16 / FP16 packet
        selection.elements_per_thread = 8;
        selection.vector_storage_dtype = wide_dtype.value();
        selection.vector_compute_dtype = compute_dtype.value();
        return selection;
    }
    if (const uint32_t wide_scalar = dispatchedWideScalarSpecializedBroadcastElementsPerThread(stage, groups); wide_scalar > 1u) {
        selection.form = FusedKernelForm::BroadcastWideScalar;
        selection.elements_per_thread = wide_scalar;
        return selection;
    }
    // Shapes the 16-byte packet family cannot own (row width not a packet multiple, strided broadcast operands, FP8
    // storage) keep the vector2 / scalar broadcast forms.
    if (const std::optional<DataType> vector_dtype = getVectorizedStageStorageDType(stage); vector_dtype.has_value()) {
        const std::optional<DataType> compute_dtype = getVectorizedStageComputeDTypeImpl(stage.expr, vector_dtype.value());
        if (!compute_dtype.has_value()) {
            throw runtime_error("Vectorized specialized-broadcast stage lost its compute dtype after eligibility selection.");
        }
        selection.form = FusedKernelForm::BroadcastVector2;  // one packed pair per thread
        selection.elements_per_thread = 2;
        selection.vector_storage_dtype = vector_dtype.value();
        selection.vector_compute_dtype = compute_dtype.value();
        return selection;
    }
    selection.form = FusedKernelForm::BroadcastScalar;
    selection.elements_per_thread = 1;
    return selection;
}

uint32_t CudaSourceEmitter::specializedBroadcastElementsPerThread(const CompiledExecutionStage& stage,
                                                                  const std::vector<SpecializedBroadcastGroup>& groups) {
    return selectBroadcastForm(stage, groups).elements_per_thread;
}

}  // namespace ThorImplementation

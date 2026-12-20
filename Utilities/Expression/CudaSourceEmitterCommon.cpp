// The CUDA source emitter's shared utilities: literals, index types, chunk and packet helpers, broadcast offset math,
// required-node walks, dtype checks, storage types, transpose word helpers, FP8 lane helpers, and the headers emitted
// into kernels. The emitter's files are listed in CudaSourceEmitterInternal.h.
#include "Utilities/Common/DeviceMathSource.h"
#include "Utilities/Expression/CudaSourceEmitter.h"
#include "Utilities/Expression/CudaSourceEmitterInternal.h"
#include "Utilities/Expression/ExprTraversal.h"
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

std::string emitScalarFpLiteral(double x) {
    // Non-finite values have no literal spelling (the stream prints "inf" / "nan"), and a finite double past the
    // float range would be an out-of-range float literal: both are written as their bit patterns through the device
    // intrinsic __int_as_float, which NVRTC always has. That is not a constant expression, which is fine: the only
    // static tables emitted (RoPE frequencies) are finite. Parenthesized so a caller's leading '-' or operator binds
    // to the whole value.
    if (std::isnan(x)) {
        return "(__int_as_float(0x7fffffff))";
    }
    if (std::isinf(static_cast<float>(x))) {
        return x > 0.0 ? "(__int_as_float(0x7f800000))" : "(-__int_as_float(0x7f800000))";
    }
    auto formatFloating = [](double v, int precision) -> std::string {
        std::ostringstream oss;
        oss << std::setprecision(precision) << std::defaultfloat << v;
        std::string s = oss.str();

        if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
            s += ".0";
        }

        return s;
    };

    return formatFloating(x, 9) + "f";
}

static std::string emitFloatArrayLiteral(const std::vector<double>& values) {
    std::ostringstream ss;
    ss << "{";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            ss << ", ";
        }
        ss << emitScalarFpLiteral(values[i]);
    }
    ss << "}";
    return ss.str();
}

bool isPowerOfTwo(uint64_t x) { return x != 0 && (x & (x - 1)) == 0; }

uint32_t log2Exact(uint64_t x) {
    uint32_t s = 0;
    while (x > 1) {
        x >>= 1;
        ++s;
    }
    return s;
}

bool fitsInUInt32(uint64_t x) { return x <= std::numeric_limits<uint32_t>::max(); }

std::string emittedIndexType(bool use_uint32_index_math) { return use_uint32_index_math ? "unsigned int" : "unsigned long long"; }

std::string emitFlatThreadIndexExpr(bool use_uint32_index_math) {
    if (use_uint32_index_math) {
        return "blockIdx.x * blockDim.x + threadIdx.x";
    }
    return "static_cast<unsigned long long>(blockIdx.x) * static_cast<unsigned long long>(blockDim.x) + "
           "static_cast<unsigned long long>(threadIdx.x)";
}

static std::string float4LaneComponent(uint32_t lane) {
    switch (lane) {
        case 0:
            return "x";
        case 1:
            return "y";
        case 2:
            return "z";
        case 3:
            return "w";
        default:
            throw runtime_error("float4 lane out of range.");
    }
}

// Reads lane `lane_var` (a runtime value in [0, lane_count)) of a register chunk through constant-index
// reads and selects. Indexing chunk_data[lane_var] directly makes the chunk addressable at a runtime offset,
// which forces nvcc to place it in local memory (local_bytes_per_thread > 0 in the census).
std::string emitChunkLaneSelectExpr(const std::string& chunk_data_expr, const std::string& lane_var, uint32_t lane_count) {
    if (lane_count == 0) {
        throw std::runtime_error("emitChunkLaneSelectExpr requires a non-zero lane count.");
    }
    std::string expr = chunk_data_expr + "[" + std::to_string(lane_count - 1) + "]";
    for (uint32_t lane = lane_count - 1; lane-- > 0;) {
        expr = "(" + lane_var + " == " + std::to_string(lane) + "U ? " + chunk_data_expr + "[" + std::to_string(lane) + "] : " + expr + ")";
    }
    return expr;
}

static bool isUnsignedDecimalLiteral(const std::string& text) {
    return !text.empty() && std::all_of(text.begin(), text.end(), [](unsigned char c) { return std::isdigit(c) != 0; });
}

std::string emitChunkLaneReadExpr(const std::string& chunk_expr,
                                  const std::string& chunk_type,
                                  DataType scalar_dtype,
                                  const std::string& lane_expr,
                                  const std::string& chunk_data_expr,
                                  uint32_t lane_count) {
    if (chunk_type == "float4" && scalar_dtype == DataType::FP32) {
        const uint32_t lane = static_cast<uint32_t>(std::stoul(lane_expr));
        return chunk_expr + "." + float4LaneComponent(lane);
    }
    if (!chunk_data_expr.empty() && lane_count > 1 && !isUnsignedDecimalLiteral(lane_expr)) {
        return emitChunkLaneSelectExpr(chunk_data_expr, lane_expr, lane_count);
    }
    if (!chunk_data_expr.empty()) {
        return chunk_data_expr + "[" + lane_expr + "]";
    }
    return "reinterpret_cast<const " + scalarStorageType(scalar_dtype) + "*>(&" + chunk_expr + ")[" + lane_expr + "]";
}

std::string emitChunkLaneWriteStmt(const std::string& chunk_expr,
                                   const std::string& chunk_type,
                                   DataType scalar_dtype,
                                   uint32_t lane,
                                   const std::string& value_expr,
                                   const std::string& indent,
                                   const std::string& chunk_data_expr) {
    if (chunk_type == "float4" && scalar_dtype == DataType::FP32) {
        return indent + chunk_expr + "." + float4LaneComponent(lane) + " = " + value_expr + ";\n";
    }
    if (!chunk_data_expr.empty()) {
        return indent + chunk_data_expr + "[" + std::to_string(lane) + "] = " + value_expr + ";\n";
    }
    return indent + "reinterpret_cast<" + scalarStorageType(scalar_dtype) + "*>(&" + chunk_expr + ")[" + std::to_string(lane) +
           "] = " + value_expr + ";\n";
}

// Gathers one output pack from PACK_SCALARS transposed tile words. Each 32-bit word holds PACK_SCALARS
// scalars; inputColLane (runtime, thread dependent) picks which one. The lane is extracted with shifts on the
// word: indexing the word's bytes as an array at a runtime lane would force it into local memory.
void emitPackedTransposeTileLaneGather(std::ostringstream& ss, const std::string& output_type) {
    ss << "    constexpr unsigned int SCALAR_BITS = 32U / PACK_SCALARS;\n";
    ss << "    constexpr unsigned int SCALAR_MASK = (PACK_SCALARS == 1U) ? 0xFFFFFFFFU : ((1U << (SCALAR_BITS % 32U)) - 1U);\n";
    ss << "    const unsigned int inputLaneShift = inputColLane * SCALAR_BITS;\n";
    ss << "    unsigned int output_word = 0U;\n";
    ss << "#pragma unroll\n";
    ss << "    for (unsigned int lane = 0; lane < PACK_SCALARS; ++lane) {\n";
    ss << "      const unsigned int tile_word = tile[localOutPackCol * PACK_SCALARS + lane][inputPackCol];\n";
    ss << "      output_word |= ((tile_word >> inputLaneShift) & SCALAR_MASK) << (lane * SCALAR_BITS);\n";
    ss << "    }\n";
    ss << "    PackRaw output_raw{};\n";
    ss << "    output_raw.raw = output_word;\n";
    ss << "    Pack output_pack = output_raw.pack;\n";
    ss << "    const " << output_type << "* output_scalar = reinterpret_cast<const " << output_type << "*>(&output_pack);\n";
}

std::string emitUnsignedLiteral(uint64_t value, bool use_uint32_index_math) {
    if (use_uint32_index_math && fitsInUInt32(value)) {
        return std::to_string(static_cast<uint32_t>(value)) + "U";
    }
    return std::to_string(value) + "ULL";
}

std::string emitPacketAlignmentPredicate(const std::vector<std::pair<std::string, uint64_t>>& pointers_and_bytes) {
    if (pointers_and_bytes.empty()) {
        return "true";
    }
    std::string predicate;
    for (const auto& [pointer, bytes] : pointers_and_bytes) {
        if (!predicate.empty()) {
            predicate += " && ";
        }
        predicate += "((reinterpret_cast<unsigned long long>(" + pointer + ") & " + std::to_string(bytes - 1ULL) + "ULL) == 0ULL)";
    }
    return predicate;
}

void emitPacketLoadStage(std::ostringstream& ss,
                         const std::string& indent,
                         const std::vector<PacketTensorAccess>& inputs,
                         uint32_t lanes,
                         const std::string& vector_predicate,
                         const std::function<std::string(uint32_t)>& lane_valid_expr) {
    if (inputs.empty()) {
        return;
    }
    for (const PacketTensorAccess& in : inputs) {
        ss << indent << in.chunk_type << " " << in.chunk_var << "{};\n";
    }
    ss << indent << "if (" << vector_predicate << ") {\n";
    for (const PacketTensorAccess& in : inputs) {
        ss << indent << "  " << in.chunk_var << " = *reinterpret_cast<const " << in.chunk_type << "*>(" << in.pointer_expr << " + "
           << in.base_expr << ");\n";
    }
    ss << indent << "} else {\n";
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        // An empty lane predicate means every lane of the packet is in range
        // (only the base alignment failed).
        const std::string valid = lane_valid_expr(lane);
        const std::string lane_indent = valid.empty() ? indent + "  " : indent + "    ";
        if (!valid.empty()) ss << indent << "  if (" << valid << ") {\n";
        for (const PacketTensorAccess& in : inputs) {
            ss << lane_indent << "reinterpret_cast<" << in.scalar_type << "*>(&" << in.chunk_var << ")[" << lane << "] = " << in.pointer_expr
               << "[" << in.base_expr << " + " << lane << "];\n";
        }
        if (!valid.empty()) ss << indent << "  }\n";
    }
    ss << indent << "}\n";
}

void emitPacketStoreStage(std::ostringstream& ss,
                          const std::string& indent,
                          const std::vector<PacketTensorAccess>& outputs,
                          uint32_t lanes,
                          const std::string& vector_predicate,
                          const std::function<std::string(uint32_t)>& lane_valid_expr) {
    if (outputs.empty()) {
        return;
    }
    ss << indent << "if (" << vector_predicate << ") {\n";
    for (const PacketTensorAccess& out : outputs) {
        ss << indent << "  *reinterpret_cast<" << out.chunk_type << "*>(" << out.pointer_expr << " + " << out.base_expr
           << ") = " << out.chunk_var << ";\n";
    }
    ss << indent << "} else {\n";
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        const std::string valid = lane_valid_expr(lane);
        const std::string lane_indent = valid.empty() ? indent + "  " : indent + "    ";
        if (!valid.empty()) ss << indent << "  if (" << valid << ") {\n";
        for (const PacketTensorAccess& out : outputs) {
            ss << lane_indent << out.pointer_expr << "[" << out.base_expr << " + " << lane << "] = reinterpret_cast<const "
               << out.scalar_type << "*>(&" << out.chunk_var << ")[" << lane << "];\n";
        }
        if (!valid.empty()) ss << indent << "  }\n";
    }
    ss << indent << "}\n";
}

bool groupSupportsUInt32IndexMath(const SpecializedBroadcastGroup& group) {
    if (!fitsInUInt32(group.numel) || !fitsInUInt32((group.numel + 1ULL) >> 1)) {
        return false;
    }

    for (const SpecializedBroadcastAxis& axis : group.active_axes) {
        if (!fitsInUInt32(axis.dim) || !fitsInUInt32(axis.output_stride)) {
            return false;
        }
        for (uint64_t stride : axis.input_strides) {
            if (!fitsInUInt32(stride)) {
                return false;
            }
        }
    }

    // Output-side sizes are not enough: offsets are computed on the source side. A non-dense
    // input view (large row pitch), the source of a strided view, or a gathered tensor can be
    // addressed past 2^32 while the output is small (e.g. a target gather from [32768, 152064]
    // logits into [32768, 1]). Every index the kernel forms must fit.
    const auto span_fits = [](const std::vector<uint64_t>& dims, const std::vector<uint64_t>& strides) {
        if (dims.size() != strides.size()) {
            return false;
        }
        unsigned __int128 max_index = 0;
        for (size_t i = 0; i < dims.size(); ++i) {
            if (dims[i] == 0) {
                return true;
            }
            max_index += static_cast<unsigned __int128>(dims[i] - 1ULL) * strides[i];
        }
        return max_index <= static_cast<unsigned __int128>(std::numeric_limits<uint32_t>::max());
    };
    for (size_t used_i = 0; used_i < group.used_input_slots.size(); ++used_i) {
        unsigned __int128 max_offset = 0;
        for (const SpecializedBroadcastAxis& axis : group.active_axes) {
            if (used_i < axis.input_strides.size() && axis.dim > 0) {
                max_offset += static_cast<unsigned __int128>(axis.dim - 1ULL) * axis.input_strides[used_i];
            }
        }
        if (max_offset > static_cast<unsigned __int128>(std::numeric_limits<uint32_t>::max())) {
            return false;
        }
        if (used_i < group.used_input_visible_dims.size() && used_i < group.used_input_visible_strides.size() &&
            !span_fits(group.used_input_visible_dims[used_i], group.used_input_visible_strides[used_i])) {
            return false;
        }
    }
    for (const std::vector<uint64_t>& dims : group.node_dims) {
        unsigned __int128 numel = 1;
        for (uint64_t dim : dims) {
            numel *= dim;
            if (numel > static_cast<unsigned __int128>(std::numeric_limits<uint32_t>::max())) {
                return false;
            }
        }
    }

    return true;
}

bool groupsSupportUInt32IndexMath(const std::vector<SpecializedBroadcastGroup>& groups) {
    return std::all_of(
        groups.begin(), groups.end(), [](const SpecializedBroadcastGroup& group) { return groupSupportsUInt32IndexMath(group); });
}

void emitKernelSignature(std::ostringstream& ss,
                         const PhysicalExpression& expr,
                         const std::vector<DataType>& input_dtypes,
                         const std::vector<std::string>& output_types,
                         const std::string& kernel_name,
                         KernelPointerAliasing aliasing,
                         const std::string& trailing_params) {
    if (input_dtypes.size() != expr.inputs.size()) {
        throw runtime_error("emitKernelSignature: one dtype per input slot is required.");
    }
    const char* pointer = aliasing == KernelPointerAliasing::Restrict ? "* __restrict__ " : "* ";
    std::vector<std::string> params;
    params.reserve(input_dtypes.size() + output_types.size() + 1);
    for (uint32_t i = 0; i < input_dtypes.size(); ++i) {
        const std::string type = scalarStorageType(input_dtypes[i]);
        params.push_back(expr.inputs[i].kind == NamedInput::Kind::RuntimeScalarFp32 ? type + " in" + std::to_string(i)
                                                                                    : "const " + type + pointer + "in" + std::to_string(i));
    }
    for (uint32_t i = 0; i < output_types.size(); ++i) {
        params.push_back(output_types[i] + pointer + "out" + std::to_string(i));
    }
    if (!trailing_params.empty()) {
        params.push_back(trailing_params);
    }
    ss << "extern \"C\" __global__\n";
    ss << "void " << kernel_name << "(";
    for (size_t i = 0; i < params.size(); ++i) {
        ss << (i == 0 ? "" : ", ") << params[i];
    }
    ss << ") {\n";
}

std::vector<std::string> scalarStorageTypes(const std::vector<DataType>& dtypes) {
    std::vector<std::string> types;
    types.reserve(dtypes.size());
    for (DataType dtype : dtypes) {
        types.push_back(scalarStorageType(dtype));
    }
    return types;
}

bool CudaSourceEmitter::specializedBroadcastUsesUInt32IndexMath(const std::vector<SpecializedBroadcastGroup>& groups) {
    return groupsSupportUInt32IndexMath(groups);
}

void emitSpecializedBroadcastOffsetMath(std::ostringstream& ss,
                                        const SpecializedBroadcastGroup& group,
                                        const std::vector<size_t>& used_input_indices,
                                        const std::string& idx_expr,
                                        const std::string& offset_suffix,
                                        const std::string& indent,
                                        bool use_uint32_index_math) {
    if (used_input_indices.empty()) {
        return;
    }

    for (size_t axis_i = 0; axis_i < group.active_axes.size(); ++axis_i) {
        const SpecializedBroadcastAxis& axis = group.active_axes[axis_i];

        const std::string coord = "c" + (offset_suffix.empty() ? std::string() : offset_suffix) + "_" + std::to_string(axis_i);

        std::string base_expr;
        if (axis.output_stride == 1) {
            base_expr = idx_expr;
        } else if (isPowerOfTwo(axis.output_stride)) {
            base_expr = "(" + idx_expr + " >> " + std::to_string(log2Exact(axis.output_stride)) + ")";
        } else {
            base_expr = "(" + idx_expr + " / " + emitUnsignedLiteral(axis.output_stride, use_uint32_index_math) + ")";
        }

        std::string coord_expr;
        if (axis.dim == 1) {
            coord_expr = emitUnsignedLiteral(0, use_uint32_index_math);
        } else if (isPowerOfTwo(axis.dim)) {
            coord_expr = "(" + base_expr + " & " + emitUnsignedLiteral(axis.dim - 1, use_uint32_index_math) + ")";
        } else {
            coord_expr = "(" + base_expr + " % " + emitUnsignedLiteral(axis.dim, use_uint32_index_math) + ")";
        }

        ss << indent << "const " << emittedIndexType(use_uint32_index_math) << " " << coord << " = " << coord_expr << ";\n";

        for (size_t used_i : used_input_indices) {
            const uint64_t stride = axis.input_strides[used_i];
            if (stride == 0) {
                continue;
            }

            const uint32_t input_slot = group.used_input_slots[used_i];

            if (stride == 1) {
                ss << indent << "in" << input_slot << "_offset" << offset_suffix << " += " << coord << ";\n";
            } else if (isPowerOfTwo(stride)) {
                ss << indent << "in" << input_slot << "_offset" << offset_suffix << " += (" << coord << " << "
                   << std::to_string(log2Exact(stride)) << ");\n";
            } else {
                ss << indent << "in" << input_slot << "_offset" << offset_suffix << " += " << coord << " * "
                   << emitUnsignedLiteral(stride, use_uint32_index_math) << ";\n";
            }
        }
    }
}

void collectRequiredNodes(const PhysicalExpression& expr, uint32_t node_idx, std::unordered_set<uint32_t>& required) {
    visitReachable(
        expr, node_idx, required, [](uint32_t) {}, DescendEverywhere{}, [](const ExprNode& consumer, LogicalDependencyKind kind, uint32_t) {
            return isFusableOperandKind(kind) && !isRaggedMarkerPartition(consumer, kind);
        });
}

// Leaves out what only a STRIDED_VIEW_BACKWARD's source or a RoPE's position ids reach: their emitters evaluate those in
// their own index domain.
void collectRequiredNodesExcludingIndexAwareChildren(const PhysicalExpression& expr,
                                                     uint32_t node_idx,
                                                     std::unordered_set<uint32_t>& required) {
    visitReachable(
        expr,
        node_idx,
        required,
        [](uint32_t) {},
        [&](uint32_t idx) { return expr.nodes[idx].op != ExprOp::STRIDED_VIEW_BACKWARD; },
        [](const ExprNode& consumer, LogicalDependencyKind kind, uint32_t) {
            return isFusableOperandKind(kind) && !isRaggedMarkerPartition(consumer, kind) &&
                   kind != LogicalDependencyKind::RopePositionIds;
        });
}

std::vector<uint32_t> orderedRequiredNodesForGroup(const CompiledExecutionStage& stage,
                                                   const std::vector<uint32_t>& output_indices) {
    std::unordered_set<uint32_t> required;
    for (uint32_t out_idx : output_indices) {
        if (out_idx >= stage.outputs.size()) {
            throw std::runtime_error("orderedRequiredNodesForGroup output index out of range.");
        }
        collectRequiredNodes(stage.expr, stage.outputs[out_idx].local_node_idx, required);
    }

    std::vector<uint32_t> ordered;
    ordered.reserve(required.size());
    for (uint32_t i = 0; i < stage.expr.nodes.size(); ++i) {
        if (required.contains(i)) {
            ordered.push_back(i);
        }
    }
    return ordered;
}

DataType requireNodeOutputDType(const ExprNode& node) {
    if (!node.output_dtype.has_value()) {
        throw runtime_error("Fused stage node is missing resolved output_dtype.");
    }
    return node.output_dtype.value();
}

DataType requireNodeInputTensorDType(const ExprNode& node) {
    if (!node.input_tensor_dtype.has_value()) {
        throw runtime_error("Fused stage INPUT node is missing resolved input_tensor_dtype.");
    }
    return node.input_tensor_dtype.value();
}

DataType requireNodeComputeDType(const ExprNode& node) {
    if (!node.compute_dtype.has_value()) {
        throw runtime_error("Fused stage node is missing resolved compute_dtype.");
    }
    return node.compute_dtype.value();
}

std::string scalarStorageType(DataType dtype) {
    switch (dtype) {
        case DataType::FP32:
            return "float";
        case DataType::FP16:
            return "half";
        case DataType::BF16:
            return "__nv_bfloat16";
        case DataType::FP8_E4M3:
            return "__nv_fp8_e4m3";
        case DataType::FP8_E5M2:
            return "__nv_fp8_e5m2";
        case DataType::INT32:
            return "int";
        case DataType::UINT32:
            return "unsigned int";
        case DataType::INT64:
            return "long long";
        case DataType::UINT64:
            return "unsigned long long";
        case DataType::BOOLEAN:
            return "unsigned char";
        case DataType::UINT8:
            return "unsigned char";
        case DataType::INT8:
            return "signed char";
        case DataType::UINT16:
            return "unsigned short";
        case DataType::INT16:
            return "short";
        default:
            throw runtime_error("Unsupported scalar storage dtype in fused stage emitter: " + TensorDescriptor::getElementTypeName(dtype));
    }
}

uint32_t scalarStorageTypeSizeBytes(DataType dtype) {
    switch (dtype) {
        case DataType::FP32:
        case DataType::INT32:
        case DataType::UINT32:
            return 4;
        case DataType::FP16:
        case DataType::BF16:
            return 2;
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
            return 1;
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
            throw runtime_error("Unsupported scalar storage dtype size in transpose emitter: " +
                                TensorDescriptor::getElementTypeName(dtype));
    }
}

uint32_t transposePackScalars(DataType dtype) {
    switch (dtype) {
        case DataType::FP16:
        case DataType::BF16:
            return 2;
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
            return 4;
        default:
            return 1;
    }
}

void emitSharedTransposeWordHelpers(std::ostringstream& ss) {
    // NVRTC bundled headers in CUDA 13.3 do not ship a top-level vector_types.h.
    // NVRTC still provides CUDA vector builtins such as float4, uchar4, and ushort2
    // without an explicit include, so do not emit the legacy header include here.
    ss << R"(template <unsigned int Bytes>
struct thor_transpose_storage_for_bytes;

template <>
struct thor_transpose_storage_for_bytes<1U> {
    using type = unsigned char;
};

template <>
struct thor_transpose_storage_for_bytes<2U> {
    using type = unsigned short;
};

template <>
struct thor_transpose_storage_for_bytes<4U> {
    using type = unsigned int;
};

template <unsigned int SlotBytes>
struct thor_transpose_word_vector_for_slot_bytes;

template <>
struct thor_transpose_word_vector_for_slot_bytes<1U> {
    using type = uchar4;
};

template <>
struct thor_transpose_word_vector_for_slot_bytes<2U> {
    using type = ushort2;
};

template <>
struct thor_transpose_word_vector_for_slot_bytes<4U> {
    using type = unsigned int;
};

template <typename T>
__device__ __forceinline__ typename thor_transpose_storage_for_bytes<sizeof(T)>::type thor_transpose_scalar_bits(T value) {
    static_assert(sizeof(T) == 1U || sizeof(T) == 2U || sizeof(T) == 4U,
                  "transpose shared-memory swizzle supports scalar storage types of 1, 2, or 4 bytes");
    union ScalarCaster {
        T value;
        typename thor_transpose_storage_for_bytes<sizeof(T)>::type bits;
    };
    ScalarCaster caster;
    caster.bits = 0;
    caster.value = value;
    return caster.bits;
}

template <typename T>
__device__ __forceinline__ T thor_transpose_scalar_from_bits(typename thor_transpose_storage_for_bytes<sizeof(T)>::type bits) {
    static_assert(sizeof(T) == 1U || sizeof(T) == 2U || sizeof(T) == 4U,
                  "transpose shared-memory swizzle supports scalar storage types of 1, 2, or 4 bytes");
    union ScalarCaster {
        typename thor_transpose_storage_for_bytes<sizeof(T)>::type bits;
        T value;
    };
    ScalarCaster caster;
    caster.bits = bits;
    return caster.value;
}

template <typename T>
__device__ __forceinline__ unsigned int thor_pack_transpose_word(T value) {
    static_assert(sizeof(T) <= sizeof(unsigned int), "transpose shared-memory swizzle supports scalar storage types up to 32 bits");
    return static_cast<unsigned int>(thor_transpose_scalar_bits(value));
}

template <typename T>
__device__ __forceinline__ T thor_unpack_transpose_word(unsigned int word) {
    static_assert(sizeof(T) <= sizeof(unsigned int), "transpose shared-memory swizzle supports scalar storage types up to 32 bits");
    return thor_transpose_scalar_from_bits<T>(static_cast<typename thor_transpose_storage_for_bytes<sizeof(T)>::type>(word));
}

template <unsigned int SlotBytes>
__device__ __forceinline__ typename thor_transpose_storage_for_bytes<SlotBytes>::type thor_get_transpose_pack_lane_bits(unsigned int word,
                                                                                                                       unsigned int lane) {
    static_assert(SlotBytes == 1U || SlotBytes == 2U || SlotBytes == 4U,
                  "transpose logical swizzle slots must be 1, 2, or 4 bytes");
    union WordCaster {
        unsigned int raw;
        typename thor_transpose_word_vector_for_slot_bytes<SlotBytes>::type lanes;
    };
    WordCaster caster;
    caster.raw = word;
    if constexpr (SlotBytes == 1U) {
        if (lane == 0U) return caster.lanes.x;
        if (lane == 1U) return caster.lanes.y;
        if (lane == 2U) return caster.lanes.z;
        return caster.lanes.w;
    } else if constexpr (SlotBytes == 2U) {
        return lane == 0U ? caster.lanes.x : caster.lanes.y;
    } else {
        return caster.raw;
    }
}

template <unsigned int SlotBytes>
__device__ __forceinline__ unsigned int thor_set_transpose_pack_lane_bits(
    unsigned int word, unsigned int lane, typename thor_transpose_storage_for_bytes<SlotBytes>::type value) {
    static_assert(SlotBytes == 1U || SlotBytes == 2U || SlotBytes == 4U,
                  "transpose logical swizzle slots must be 1, 2, or 4 bytes");
    union WordCaster {
        unsigned int raw;
        typename thor_transpose_word_vector_for_slot_bytes<SlotBytes>::type lanes;
    };
    WordCaster caster;
    caster.raw = word;
    if constexpr (SlotBytes == 1U) {
        if (lane == 0U) {
            caster.lanes.x = value;
        } else if (lane == 1U) {
            caster.lanes.y = value;
        } else if (lane == 2U) {
            caster.lanes.z = value;
        } else {
            caster.lanes.w = value;
        }
    } else if constexpr (SlotBytes == 2U) {
        if (lane == 0U) {
            caster.lanes.x = value;
        } else {
            caster.lanes.y = value;
        }
    } else {
        caster.raw = value;
    }
    return caster.raw;
}

template <unsigned int SlotBytes, typename T>
__device__ __forceinline__ unsigned int thor_set_transpose_pack_lane(unsigned int word, unsigned int lane, T value) {
    static_assert(SlotBytes == 1U || SlotBytes == 2U || SlotBytes == 4U,
                  "transpose logical swizzle slots must be 1, 2, or 4 bytes");
    static_assert(sizeof(T) <= SlotBytes, "transpose logical swizzle lane value must fit in its selected bank slot");
    using SlotStorage = typename thor_transpose_storage_for_bytes<SlotBytes>::type;
    return thor_set_transpose_pack_lane_bits<SlotBytes>(word, lane, static_cast<SlotStorage>(thor_transpose_scalar_bits(value)));
}

template <unsigned int SlotBytes, typename T>
__device__ __forceinline__ T thor_unpack_transpose_pack_lane(unsigned int word, unsigned int lane) {
    static_assert(SlotBytes == 1U || SlotBytes == 2U || SlotBytes == 4U,
                  "transpose logical swizzle slots must be 1, 2, or 4 bytes");
    static_assert(sizeof(T) <= SlotBytes, "transpose logical swizzle lane value must fit in its selected bank slot");
    using ValueStorage = typename thor_transpose_storage_for_bytes<sizeof(T)>::type;
    const auto lane_bits = thor_get_transpose_pack_lane_bits<SlotBytes>(word, lane);
    return thor_transpose_scalar_from_bits<T>(static_cast<ValueStorage>(lane_bits));
}

template <unsigned int InputBytes, unsigned int SlotBytes>
__device__ __forceinline__ unsigned int thor_expand_transpose_dense_input_word(unsigned int raw) {
    static_assert(InputBytes == 1U || InputBytes == 2U || InputBytes == 4U,
                  "transpose packed dense-input loads support 1, 2, or 4 byte inputs");
    static_assert(SlotBytes == 1U || SlotBytes == 2U || SlotBytes == 4U,
                  "transpose packed dense-input slots must be 1, 2, or 4 bytes");
    static_assert(InputBytes <= SlotBytes, "dense-input packed word cannot narrow values while staging the transpose tile");

    if constexpr (InputBytes == SlotBytes) {
        return raw;
    } else if constexpr (InputBytes == 1U && SlotBytes == 2U) {
        union InputCaster {
            unsigned int raw;
            uchar4 lanes;
        } input;
        union OutputCaster {
            unsigned int raw;
            ushort2 lanes;
        } output;
        input.raw = raw;
        output.raw = 0u;
        output.lanes.x = static_cast<unsigned short>(input.lanes.x);
        output.lanes.y = static_cast<unsigned short>(input.lanes.y);
        return output.raw;
    } else if constexpr (InputBytes == 1U && SlotBytes == 4U) {
        union InputCaster {
            unsigned int raw;
            uchar4 lanes;
        } input;
        input.raw = raw;
        return static_cast<unsigned int>(input.lanes.x);
    } else if constexpr (InputBytes == 2U && SlotBytes == 4U) {
        union InputCaster {
            unsigned int raw;
            ushort2 lanes;
        } input;
        input.raw = raw;
        return static_cast<unsigned int>(input.lanes.x);
    } else {
        static_assert(InputBytes == SlotBytes, "Unhandled dense-input packed transpose expansion case");
        return raw;
    }
}

)";
}

void emitSharedTransposeTileDeclaration(std::ostringstream& ss, const std::string& columns_expr) {
    ss << "  // Shared-memory transpose tiles are always 32-bit bank words. The +1 column\n";
    ss << "  // padding is therefore really +1 4-byte bank slot, not +1 scalar element.\n";
    ss << "  // Narrow scalar values occupy/pack into these words so transposed shared-memory\n";
    ss << "  // reads/writes keep the same bank-friendly layout as the classic 32x33 tile.\n";
    ss << "  __shared__ unsigned int tile[TILE_DIM][" << columns_expr << "];\n";
}

std::string transposePackType(DataType dtype) {
    switch (dtype) {
        case DataType::FP16:
            return "half2";
        case DataType::BF16:
            return "__nv_bfloat162";
        case DataType::FP8_E4M3:
            return "__nv_fp8x4_e4m3";
        case DataType::FP8_E5M2:
            return "__nv_fp8x4_e5m2";
        default:
            throw runtime_error("Unsupported transpose pack dtype: " + TensorDescriptor::getElementTypeName(dtype));
    }
}

std::string transposeVector2StorageType(DataType dtype) {
    switch (dtype) {
        case DataType::FP32:
            return "float2";
        case DataType::FP16:
            return "half2";
        case DataType::BF16:
            return "__nv_bfloat162";
        case DataType::FP8_E4M3:
            return "__nv_fp8x2_e4m3";
        case DataType::FP8_E5M2:
            return "__nv_fp8x2_e5m2";
        default:
            throw runtime_error("Unsupported transpose vector2 dtype: " + TensorDescriptor::getElementTypeName(dtype));
    }
}

bool isTwoByteFloatDType(DataType dtype) { return dtype == DataType::FP16 || dtype == DataType::BF16; }

bool isFp8DType(DataType dtype) { return dtype == DataType::FP8_E4M3 || dtype == DataType::FP8_E5M2; }

static std::string uint8Vector4LaneMember(uint32_t lane) {
    switch (lane) {
        case 0:
            return "x";
        case 1:
            return "y";
        case 2:
            return "z";
        case 3:
            return "w";
        default:
            throw runtime_error("Unsupported uint8 vector4 lane: " + std::to_string(lane));
    }
}

std::string emitFp8PackLaneMemberExpr(const std::string& pack_expr, uint32_t lane, const DataType input_dtype) {
    std::string dtypeString;
    switch (input_dtype) {
        case DataType::FP8_E5M2:
            dtypeString = "__nv_fp8_e5m2";
            break;
        case DataType::FP8_E4M3:
            dtypeString = "__nv_fp8_e4m3";
            break;
        default:
            throw runtime_error("Unsupported fp8 pack lane dtype: " + TensorDescriptor::getElementTypeName(input_dtype));
    }

    switch (lane) {
        case 0:
        case 1:
        case 2:
        case 3:
            return "([](unsigned char raw) { " + dtypeString +
                   " v; "
                   "v.__x = static_cast<__nv_fp8_storage_t>(raw); "
                   "return v; "
                   "})((" +
                   pack_expr + ")." + uint8Vector4LaneMember(lane) + ")";
        default:
            throw runtime_error("Unsupported fp8 pack lane: " + std::to_string(lane));
    }
}

bool isHalf2ComputeStorageDType(DataType dtype) { return dtype == DataType::FP16 || isFp8DType(dtype); }

static bool expressionUsesOp(const PhysicalExpression& expr, ExprOp op) {
    return std::any_of(expr.nodes.begin(), expr.nodes.end(), [&](const ExprNode& node) { return node.op == op; });
}

static bool expressionUsesStochasticRound(const PhysicalExpression& expr) {
    return std::any_of(expr.nodes.begin(), expr.nodes.end(), [](const ExprNode& node) { return Expression::isStochasticRoundOp(node.op); });
}

// The targets of the expression's stochastic-round ops, as thor::rounding::kStochasticRounding* bits.
static unsigned int stochasticRoundTargets(const PhysicalExpression& expr) {
    unsigned int targets = 0;
    for (const ExprNode& node : expr.nodes) {
        if (Expression::isStochasticRoundOp(node.op))
            targets |= stochasticRoundTargetBit(Expression::stochasticRoundTarget(node.op));
    }
    return targets;
}

void emitCudaFp16Header(std::ostringstream& ss) {
    // Runtime JIT uses NVRTC's CUDA 13.3 bundled headers, passed via
    // --use-bundled-headers by EquationCompiler.  Use the public CUDA Math API
    // header normally and rely on its official half/half2 aliases.
    ss << "#include <cuda_fp16.h>\n";
    // Thor's conversions (EquationCompiler supplies thor/Rounding.h), the FP16 section only: each format's section is
    // included where its CUDA header is, so a kernel parses only the formats it uses.
    ss << thor::rounding::jitInclude(/*fp16=*/true, /*bf16=*/false, /*fp8=*/false);
}

void emitCudaBf16Header(std::ostringstream& ss) {
    ss << "#include <cuda_bf16.h>\n";
    ss << thor::rounding::jitInclude(/*fp16=*/false, /*bf16=*/true, /*fp8=*/false);
}

void emitCudaFp8Header(std::ostringstream& ss) {
    ss << "#include <cuda_fp8.h>\n";
    ss << thor::rounding::jitInclude(/*fp16=*/false, /*bf16=*/false, /*fp8=*/true);
}

// FP8 kernels' lane packing (two FP8 values into an x2). The conversions into FP8 are thor/Rounding.h's
// (thor::rounding::toE4m3 / toE4m3x2, ...: satfinite; FP16 sources convert directly).
void emitFp8E4M3SatfiniteHelpers(std::ostringstream& ss) {
    ss << R"(
__device__ __forceinline__ __nv_fp8x2_e4m3 thor_fp8x2_e4m3_from_lanes(__nv_fp8_e4m3 lo, __nv_fp8_e4m3 hi) {
  __nv_fp8x2_e4m3 result;
  result.__x = static_cast<__nv_fp8x2_storage_t>(static_cast<unsigned int>(lo.__x) | (static_cast<unsigned int>(hi.__x) << 8));
  return result;
}

)";
}

void emitFp8E5M2SatfiniteHelpers(std::ostringstream& ss) {
    ss << R"(
__device__ __forceinline__ __nv_fp8x2_e5m2 thor_fp8x2_e5m2_from_lanes(__nv_fp8_e5m2 lo, __nv_fp8_e5m2 hi) {
  __nv_fp8x2_e5m2 result;
  result.__x = static_cast<__nv_fp8x2_storage_t>(static_cast<unsigned int>(lo.__x) | (static_cast<unsigned int>(hi.__x) << 8));
  return result;
}

)";
}

// "thor/Math.h" (Utilities/Common/DeviceMath.h), for a source whose expression calls Thor's device math functions:
// NORMCDF, SIGMOID and DIGAMMA. The packed-pair writers, which write their own headers, call it too.
void emitDeviceMathIncludeIfUsed(const PhysicalExpression& expr, std::ostringstream& ss) {
    if (expressionUsesOp(expr, ExprOp::NORMCDF) || expressionUsesOp(expr, ExprOp::SIGMOID) ||
        expressionUsesOp(expr, ExprOp::DIGAMMA)) {
        ss << thor::math::jitInclude();
    }
}

void emitRequiredHeaders(const PhysicalExpression& expr, std::ostringstream& ss) {
    bool need_fp16 = false;
    bool need_bf16 = false;
    bool need_fp8 = false;
    bool need_fp8_e4m3 = false;
    bool need_fp8_e5m2 = false;

    auto note_dtype = [&](DataType dtype) {
        switch (dtype) {
            case DataType::FP16:
                need_fp16 = true;
                break;
            case DataType::BF16:
                need_bf16 = true;
                break;
            case DataType::FP8_E4M3:
                need_fp16 = true;
                need_fp8 = true;
                need_fp8_e4m3 = true;
                break;
            case DataType::FP8_E5M2:
                need_fp16 = true;
                need_fp8 = true;
                need_fp8_e5m2 = true;
                break;
            default:
                break;
        }
    };

    for (const ExprNode& node : expr.nodes) {
        if (node.input_tensor_dtype.has_value()) {
            note_dtype(node.input_tensor_dtype.value());
        }
        if (node.output_dtype.has_value()) {
            note_dtype(node.output_dtype.value());
        }
        if (node.compute_dtype.has_value()) {
            note_dtype(node.compute_dtype.value());
        }
    }

    if (need_fp16) {
        emitCudaFp16Header(ss);
    }
    if (need_bf16) {
        emitCudaBf16Header(ss);
    }
    if (need_fp8) {
        emitCudaFp8Header(ss);
        if (need_fp8_e4m3) {
            emitFp8E4M3SatfiniteHelpers(ss);
        }
        if (need_fp8_e5m2) {
            emitFp8E5M2SatfiniteHelpers(ss);
        }
    }
    // CUDA 13.3 NVRTC bundled headers do not expose the legacy top-level <math_functions.h> header. NVRTC/libdevice
    // still provide the device math builtins (tgammaf, lgammaf, floorf, tanf, logf, nanf, isnan, isinf), so do not
    // emit that legacy include for JIT sources.
    emitDeviceMathIncludeIfUsed(expr, ss);
    if (expressionUsesStochasticRound(expr)) {
        ss << stochasticRoundDeviceSource(stochasticRoundTargets(expr));
    }
    if (expressionUsesOp(expr, ExprOp::DROPOUT)) {
        ss << dropOutMaskDeviceSource();
    }
}

// Dropout's mask is a function of each element's flat index (DropOutMask.h). The flat and specialized-broadcast
// emitters know that index; the others (index-mapped, transposed and RoPE-pair launches, nested
// index-aware sources, scalar fragments) do not, and refuse a stage holding one. The planner keeps dropout out of
// fused transposed materializations.
void requireNoDropOut(const PhysicalExpression& expr, const char* emitter) {
    if (expressionUsesOp(expr, ExprOp::DROPOUT)) {
        throw runtime_error(std::string("Dropout is not supported in ") + emitter +
                            "; it fuses into flat and broadcast pointwise stages. Materialize the dropout's result first.");
    }
}

std::vector<DataType> collectInputSlotDTypes(const PhysicalExpression& expr) {
    std::vector<DataType> input_dtypes(expr.numInputs(), DataType::FP32);
    std::vector<uint8_t> seen(expr.numInputs(), 0);

    for (const ExprNode& node : expr.nodes) {
        if (!isInputOp(node.op)) {
            continue;
        }

        if (node.input_slot >= input_dtypes.size()) {
            throw runtime_error("Input slot out of range while collecting fused stage input dtypes.");
        }

        const DataType dtype = requireNodeInputTensorDType(node);
        if (seen[node.input_slot]) {
            if (input_dtypes[node.input_slot] != dtype) {
                throw runtime_error("Inconsistent resolved input_tensor_dtype for fused stage input slot.");
            }
        } else {
            input_dtypes[node.input_slot] = dtype;
            seen[node.input_slot] = 1;
        }
    }

    for (uint32_t slot = 0; slot < input_dtypes.size(); ++slot) {
        if (!seen[slot]) {
            std::ostringstream ss;
            ss << "Unused or unresolved input slot encountered in fused stage: slot=" << slot;
            if (slot < expr.inputs.size()) {
                ss << ", name='" << expr.inputs[slot].name << "'";
                ss << ", kind=";
                switch (expr.inputs[slot].kind) {
                    case NamedInput::Kind::Tensor:
                        ss << "Tensor";
                        break;
                    case NamedInput::Kind::RuntimeScalarFp32:
                        ss << "RuntimeScalar";
                        break;
                    case NamedInput::Kind::TensorRuntimeScalar:
                        ss << "TensorRuntimeScalar";
                        break;
                }
            }
            ss << ". This usually means the fused stage declared an input in expr.inputs "
                  "that no INPUT/RUNTIME_SCALAR/TENSOR_RUNTIME_SCALAR node actually referenced.";
            throw runtime_error(ss.str());
        }
    }

    return input_dtypes;
}

std::vector<DataType> collectOutputDTypes(const PhysicalExecutionStage& stage) {
    std::vector<DataType> output_dtypes;
    output_dtypes.reserve(stage.outputs.size());

    for (const CompiledStageOutput& output : stage.outputs) {
        if (output.local_node_idx >= stage.expr.nodes.size()) {
            throw runtime_error("Stage output local_node_idx out of range.");
        }
        output_dtypes.push_back(requireNodeOutputDType(stage.expr.nodes[output.local_node_idx]));
    }

    return output_dtypes;
}

std::vector<DataType> collectOutputDTypes(const CompiledExecutionStage& stage) {
    std::vector<DataType> output_dtypes;
    output_dtypes.reserve(stage.outputs.size());

    for (const CompiledStageOutput& output : stage.outputs) {
        if (output.local_node_idx >= stage.expr.nodes.size()) {
            throw runtime_error("Stage output local_node_idx out of range.");
        }
        output_dtypes.push_back(requireNodeOutputDType(stage.expr.nodes[output.local_node_idx]));
    }

    return output_dtypes;
}

bool stageHasTransposedMaterializedOutput(const std::vector<CompiledStageOutput>& outputs) {
    return std::any_of(outputs.begin(), outputs.end(), [](const CompiledStageOutput& output) {
        return output.materialized_layout == MaterializedTensorLayout::Transposed;
    });
}

const CompiledStageOutput& requireSingleTransposedMaterializedOutput(const PhysicalExecutionStage& stage) {
    if (stage.outputs.size() != 1) {
        throw runtime_error("Transposed fused materialization currently supports exactly one output.");
    }
    const CompiledStageOutput& output = stage.outputs[0];
    if (output.materialized_layout != MaterializedTensorLayout::Transposed) {
        throw runtime_error("Expected a transposed materialized fused output.");
    }
    if (output.local_node_idx >= stage.expr.nodes.size()) {
        throw runtime_error("Transposed fused output local_node_idx out of range.");
    }
    return output;
}

const CompiledStageOutput& requireSingleTransposedMaterializedOutput(const CompiledExecutionStage& stage) {
    if (stage.outputs.size() != 1) {
        throw runtime_error("Transposed fused materialization currently supports exactly one output.");
    }
    const CompiledStageOutput& output = stage.outputs[0];
    if (output.materialized_layout != MaterializedTensorLayout::Transposed) {
        throw runtime_error("Expected a transposed materialized fused output.");
    }
    if (output.local_node_idx >= stage.expr.nodes.size()) {
        throw runtime_error("Transposed fused output local_node_idx out of range.");
    }
    return output;
}

std::string chunkScalarTypeForBytes(uint32_t bytes) {
    switch (bytes) {
        case 2:
            return "unsigned short";
        case 4:
            return "unsigned int";
        case 8:
            return "unsigned long long";
        case 16:
            return "float4";
        default:
            throw runtime_error("Unsupported wide flat chunk size: " + to_string(bytes));
    }
}

PacketAccesses buildFlatPacketAccesses(const PhysicalExpression& expr,
                                       const std::vector<DataType>& input_dtypes,
                                       const std::vector<DataType>& output_dtypes,
                                       const std::unordered_set<uint32_t>& skipped_slots,
                                       uint32_t packet_scalars) {
    PacketAccesses accesses;
    accesses.input_chunk_types.resize(input_dtypes.size());
    accesses.output_chunk_types.resize(output_dtypes.size());
    for (uint32_t i = 0; i < input_dtypes.size(); ++i) {
        if (expr.inputs[i].kind != NamedInput::Kind::Tensor || skipped_slots.contains(i)) {
            continue;
        }
        const uint32_t chunk_bytes = dataTypeStorageBytes(input_dtypes[i]) * packet_scalars;
        accesses.input_chunk_types[i] = chunkScalarTypeForBytes(chunk_bytes);
        accesses.inputs.push_back(PacketTensorAccess{.chunk_var = "in" + std::to_string(i) + "_chunk",
                                                     .chunk_type = accesses.input_chunk_types[i],
                                                     .scalar_type = scalarStorageType(input_dtypes[i]),
                                                     .pointer_expr = "in" + std::to_string(i),
                                                     .base_expr = "scalar_base"});
        accesses.addresses.emplace_back("in" + std::to_string(i), chunk_bytes);
    }
    for (uint32_t i = 0; i < output_dtypes.size(); ++i) {
        const uint32_t chunk_bytes = dataTypeStorageBytes(output_dtypes[i]) * packet_scalars;
        accesses.output_chunk_types[i] = chunkScalarTypeForBytes(chunk_bytes);
        accesses.outputs.push_back(PacketTensorAccess{.chunk_var = "out" + std::to_string(i) + "_chunk",
                                                      .chunk_type = accesses.output_chunk_types[i],
                                                      .scalar_type = scalarStorageType(output_dtypes[i]),
                                                      .pointer_expr = "out" + std::to_string(i),
                                                      .base_expr = "scalar_base"});
        accesses.addresses.emplace_back("out" + std::to_string(i), chunk_bytes);
    }
    return accesses;
}

PacketAccesses buildBroadcastGroupPacketAccesses(std::ostringstream& ss,
                                                 const SpecializedBroadcastGroup& group,
                                                 const std::vector<DataType>& input_dtypes,
                                                 const std::vector<DataType>& output_dtypes,
                                                 uint32_t packet_scalars,
                                                 const std::string& indent) {
    PacketAccesses accesses;
    accesses.input_chunk_types.resize(input_dtypes.size());
    accesses.output_chunk_types.resize(output_dtypes.size());
    for (size_t used_i = 0; used_i < group.used_input_slots.size(); ++used_i) {
        const uint32_t input_slot = group.used_input_slots[used_i];
        const DataType input_dtype = input_dtypes.at(input_slot);
        const uint64_t inner_stride = specializedBroadcastInnermostInputStride(group, used_i);
        if (group.used_input_load_kinds[used_i] == SpecializedInputLoadKind::NativeVector) {
            if (inner_stride != 1ULL) {
                throw runtime_error("native-vector broadcast packet input lost unit innermost stride.");
            }
            const uint32_t chunk_bytes = dataTypeStorageBytes(input_dtype) * packet_scalars;
            const std::string slot = std::to_string(input_slot);
            accesses.input_chunk_types[input_slot] = chunkScalarTypeForBytes(chunk_bytes);
            accesses.inputs.push_back(PacketTensorAccess{.chunk_var = "in" + slot + "_packet",
                                                         .chunk_type = accesses.input_chunk_types[input_slot],
                                                         .scalar_type = scalarStorageType(input_dtype),
                                                         .pointer_expr = "in" + slot,
                                                         .base_expr = "in" + slot + "_offset_base"});
            accesses.addresses.emplace_back("in" + slot + " + in" + slot + "_offset_base", chunk_bytes);
        } else if (inner_stride == 0ULL) {
            ss << indent << "const " << scalarStorageType(input_dtype) << " in" << input_slot << "_packet_scalar = in" << input_slot
               << "[in" << input_slot << "_offset_base];\n";
        }
    }
    for (uint32_t out_idx : group.output_indices) {
        const uint32_t chunk_bytes = dataTypeStorageBytes(output_dtypes.at(out_idx)) * packet_scalars;
        accesses.output_chunk_types[out_idx] = chunkScalarTypeForBytes(chunk_bytes);
        accesses.outputs.push_back(PacketTensorAccess{.chunk_var = "out" + std::to_string(out_idx) + "_packet",
                                                      .chunk_type = accesses.output_chunk_types[out_idx],
                                                      .scalar_type = scalarStorageType(output_dtypes.at(out_idx)),
                                                      .pointer_expr = "out" + std::to_string(out_idx),
                                                      .base_expr = "scalar_base"});
        accesses.addresses.emplace_back("out" + std::to_string(out_idx) + " + scalar_base", chunk_bytes);
    }
    return accesses;
}

}  // namespace ThorImplementation

#pragma once

// Generic handling of ExprNode's fields, from THOR_EXPR_NODE_FIELDS (Expression.h): the one list of them.
//
// forEachExprNodeField and forEachExprNodeFieldPair visit every field with its name and kind. On top of them:
//   - writeExprNodeFieldsJson / readExprNodeFieldsJson: a node's fields as JSON, every field under its name. The reader
//     requires every field and refuses any key it does not know, so a saved node is all of one node or an error.
//   - appendExprNodeFieldsCanonical: the fields that differ from a default node, for the canonical form that keys
//     compiled kernels and plans. Values are exact (a double by its shortest round-trip text), so two nodes have the
//     same canonical text only if they have the same fields.
//   - exprNodeFieldsEqual / exprNodeFieldsHash: equality and hash over every field, a double by its bits (the fused
//     stage's deduplication key).
//   - An attribute struct (AttentionAttributes, RopeAttributes) is a field of the node as a std::optional: JSON writes
//     null or an object of all its fields (forEachExprAttributeField), the canonical form {its non-default fields},
//     and equality and the hash take every field.
//   - requireExprNodeFieldsOwnedByOp: a field whose owner (the list's last column) does not take the node's op keeps
//     its default; validate() refuses any node where it does not.
// A field of a type no field had before needs that type handled in ExprNodeFields.cpp (a static_assert there names it).

#include "Utilities/Expression/Expression.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace ThorImplementation {

enum class ExprNodeFieldKind : uint8_t {
    // A value of the node itself.
    Value,
    // Another node of the same expression (UINT32_MAX when unset).
    NodeReference,
    // Other nodes of the same expression, in order.
    NodeReferenceList,
};

// The ops that may set a field (THOR_EXPR_NODE_FIELDS' last column). Any: every op. Otherwise one op family, whose ops
// exprNodeFieldOwnerTakesOp lists (ExprNodeFields.cpp); on every other op the field keeps its default.
enum class ExprNodeFieldOwner : uint8_t {
    Any,
    Input,
    MinMax,
    Matmul,
    Gemm,
    Convolution,
    DirectConvolution,
    DirectConv1d,
    Softmax,
    Attention,
    Rope,
    RmsNorm,
    LayerNorm,
    Embedding,
    Scan,
    SegmentedBroadcast,
    StridedView,
    Reshape,
    Squeeze,
    Unsqueeze,
    TargetDims,
    BroadcastTo,
    TakeAlongAxisBackward,
    CudaKernel,
    // EINSUM and EINSUM_BACKWARD.
    Einsum,
    // The ops that take a list of operands: CUDA_KERNEL_OUTPUT, EINSUM, EINSUM_BACKWARD.
    OperandList,
    Transpose,
    // A plain MATMUL, not a GEMM: the block-scaled FP8 operand scales (Fp8BlockLowering.h).
    BlockScaledMatmul,
    // FP8_QUANTIZE_BLOCKS and its routes (FP8_BLOCKS_ALONG_*, FP8_BLOCK_SCALES_ALONG_*).
    Fp8BlockQuantize,
    // FP8_QUANTIZE_BLOCKS alone: its stored copies (Expression::StoredFp8Blocks).
    Fp8StoredBlocks,
};

struct ExprNodeFieldInfo {
    const char* name;
    ExprNodeFieldKind kind;
    ExprNodeFieldOwner owner;
};

// fn(ExprNodeFieldInfo, field) for every field of node, in THOR_EXPR_NODE_FIELDS' order. node may be const.
template <typename Node, typename Fn>
    requires std::is_same_v<std::remove_const_t<Node>, ExprNode>
void forEachExprNodeField(Node& node, Fn&& fn) {
#define THOR_EXPR_NODE_VISIT_FIELD(type, name, default_value, kind, owner) \
    fn(ExprNodeFieldInfo{#name, ExprNodeFieldKind::kind, ExprNodeFieldOwner::owner}, node.name);
    THOR_EXPR_NODE_FIELDS(THOR_EXPR_NODE_VISIT_FIELD)
#undef THOR_EXPR_NODE_VISIT_FIELD
}

// fn(ExprNodeFieldInfo, a's field, b's field) for every field, in the same order.
template <typename Fn>
void forEachExprNodeFieldPair(const ExprNode& a, const ExprNode& b, Fn&& fn) {
#define THOR_EXPR_NODE_VISIT_FIELD_PAIR(type, name, default_value, kind, owner) \
    fn(ExprNodeFieldInfo{#name, ExprNodeFieldKind::kind, ExprNodeFieldOwner::owner}, a.name, b.name);
    THOR_EXPR_NODE_FIELDS(THOR_EXPR_NODE_VISIT_FIELD_PAIR)
#undef THOR_EXPR_NODE_VISIT_FIELD_PAIR
}

// fn(name, field) for every field of an attribute struct (AttentionAttributes, RopeAttributes), in its list's order.
template <typename A, typename Fn>
    requires std::is_same_v<std::remove_const_t<A>, AttentionAttributes>
void forEachExprAttributeField(A& attributes, Fn&& fn) {
#define THOR_EXPR_VISIT_ATTRIBUTE_FIELD(type, name, default_value) fn(#name, attributes.name);
    THOR_ATTENTION_ATTRIBUTE_FIELDS(THOR_EXPR_VISIT_ATTRIBUTE_FIELD)
#undef THOR_EXPR_VISIT_ATTRIBUTE_FIELD
}

template <typename A, typename Fn>
    requires std::is_same_v<std::remove_const_t<A>, RopeAttributes>
void forEachExprAttributeField(A& attributes, Fn&& fn) {
#define THOR_EXPR_VISIT_ATTRIBUTE_FIELD(type, name, default_value) fn(#name, attributes.name);
    THOR_ROPE_ATTRIBUTE_FIELDS(THOR_EXPR_VISIT_ATTRIBUTE_FIELD)
#undef THOR_EXPR_VISIT_ATTRIBUTE_FIELD
}

// fn(name, a's field, b's field) for every field of two attribute structs of one type.
template <typename Fn>
void forEachExprAttributeFieldPair(const AttentionAttributes& a, const AttentionAttributes& b, Fn&& fn) {
#define THOR_EXPR_VISIT_ATTRIBUTE_FIELD_PAIR(type, name, default_value) fn(#name, a.name, b.name);
    THOR_ATTENTION_ATTRIBUTE_FIELDS(THOR_EXPR_VISIT_ATTRIBUTE_FIELD_PAIR)
#undef THOR_EXPR_VISIT_ATTRIBUTE_FIELD_PAIR
}

template <typename Fn>
void forEachExprAttributeFieldPair(const RopeAttributes& a, const RopeAttributes& b, Fn&& fn) {
#define THOR_EXPR_VISIT_ATTRIBUTE_FIELD_PAIR(type, name, default_value) fn(#name, a.name, b.name);
    THOR_ROPE_ATTRIBUTE_FIELDS(THOR_EXPR_VISIT_ATTRIBUTE_FIELD_PAIR)
#undef THOR_EXPR_VISIT_ATTRIBUTE_FIELD_PAIR
}

template <typename T>
inline constexpr bool kIsExprAttributes = std::is_same_v<T, AttentionAttributes> || std::is_same_v<T, RopeAttributes>;

#define THOR_EXPR_NODE_COUNT_FIELD(type, name, default_value, kind, owner) +1
inline constexpr size_t kExprNodeFieldCount = 0 THOR_EXPR_NODE_FIELDS(THOR_EXPR_NODE_COUNT_FIELD);
#undef THOR_EXPR_NODE_COUNT_FIELD

// The names of the enums a node's fields hold: one table per enum, the only one. JSON and the canonical form write an
// enum by its name.
template <typename E>
struct ExprEnumNames;

template <>
struct ExprEnumNames<MatmulPackedRowBinding> {
    static constexpr std::array kNames = {
        std::pair{MatmulPackedRowBinding::None, "none"},
        std::pair{MatmulPackedRowBinding::RowsA, "rows_a"},
        std::pair{MatmulPackedRowBinding::RowsB, "rows_b"},
        std::pair{MatmulPackedRowBinding::RowsAAndRowsB, "rows_a_and_rows_b"},
    };
};

template <>
struct ExprEnumNames<RaggedRuntimeExtentSource> {
    static constexpr std::array kNames = {
        std::pair{RaggedRuntimeExtentSource::DEVICE_OFFSETS, "device_offsets"},
        std::pair{RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT, "device_active_count"},
        std::pair{RaggedRuntimeExtentSource::HOST_EXTENT, "host_extent"},
    };
};

template <>
struct ExprEnumNames<RotaryScalingKind> {
    static constexpr std::array kNames = {
        std::pair{RotaryScalingKind::None, "none"},
        std::pair{RotaryScalingKind::Linear, "linear"},
        std::pair{RotaryScalingKind::DynamicNTK, "dynamic_ntk"},
        std::pair{RotaryScalingKind::Yarn, "yarn"},
        std::pair{RotaryScalingKind::LongRope, "long_rope"},
        std::pair{RotaryScalingKind::Llama3, "llama3"},
    };
};

template <>
struct ExprEnumNames<ScanOp> {
    static constexpr std::array kNames = {
        std::pair{ScanOp::Sum, "sum"},
        std::pair{ScanOp::Min, "min"},
        std::pair{ScanOp::Max, "max"},
        std::pair{ScanOp::Product, "product"},
        std::pair{ScanOp::ArgMin, "arg_min"},
        std::pair{ScanOp::ArgMax, "arg_max"},
    };
};

template <>
struct ExprEnumNames<ScanMode> {
    static constexpr std::array kNames = {
        std::pair{ScanMode::Exclusive, "exclusive"},
        std::pair{ScanMode::Inclusive, "inclusive"},
    };
};

template <>
struct ExprEnumNames<AttentionTensorLayout> {
    static constexpr std::array kNames = {
        std::pair{AttentionTensorLayout::BHSD, "bhsd"},
        std::pair{AttentionTensorLayout::BSHD, "bshd"},
    };
};

template <>
struct ExprEnumNames<AttentionMaskKind> {
    static constexpr std::array kNames = {
        std::pair{AttentionMaskKind::None, "none"},
        std::pair{AttentionMaskKind::CausalTopLeft, "causal_top_left"},
        std::pair{AttentionMaskKind::CausalBottomRight, "causal_bottom_right"},
        std::pair{AttentionMaskKind::SlidingWindowTopLeft, "sliding_window_top_left"},
        std::pair{AttentionMaskKind::SlidingWindowBottomRight, "sliding_window_bottom_right"},
    };
};

template <>
struct ExprEnumNames<CudnnRmsNormFusedActivation> {
    static constexpr std::array kNames = {
        std::pair{CudnnRmsNormFusedActivation::NONE, "none"},
        std::pair{CudnnRmsNormFusedActivation::SWISH, "swish"},
    };
};

template <>
struct ExprEnumNames<cudnnSoftmaxAlgorithm_t> {
    static constexpr std::array kNames = {
        std::pair{CUDNN_SOFTMAX_FAST, "fast"},
        std::pair{CUDNN_SOFTMAX_ACCURATE, "accurate"},
        std::pair{CUDNN_SOFTMAX_LOG, "log"},
    };
};

template <>
struct ExprEnumNames<cudnnSoftmaxMode_t> {
    static constexpr std::array kNames = {
        std::pair{CUDNN_SOFTMAX_MODE_INSTANCE, "instance"},
        std::pair{CUDNN_SOFTMAX_MODE_CHANNEL, "channel"},
    };
};

template <typename E>
concept NamedExprEnum = requires { ExprEnumNames<E>::kNames; };

template <NamedExprEnum E>
[[nodiscard]] std::string_view exprEnumName(E value) {
    for (const auto& [candidate, name] : ExprEnumNames<E>::kNames) {
        if (candidate == value) {
            return name;
        }
    }
    throw std::runtime_error("An expression enum has a value with no name: " + std::to_string(static_cast<long long>(value)) + ".");
}

template <NamedExprEnum E>
[[nodiscard]] E exprEnumFromName(std::string_view name, std::string_view what) {
    for (const auto& [candidate, candidate_name] : ExprEnumNames<E>::kNames) {
        if (candidate_name == name) {
            return candidate;
        }
    }
    throw std::runtime_error("Unknown " + std::string(what) + " '" + std::string(name) + "'.");
}

// Writes every field of node into j (an object), each under its name. "op" is not a field: the caller writes it.
void writeExprNodeFieldsJson(const ExprNode& node, nlohmann::json& j);

// Reads every field of node from j. Every field must be present; a key that is neither a field nor in extra_keys is an
// error. Errors name the field.
void readExprNodeFieldsJson(const nlohmann::json& j, ExprNode& node, std::initializer_list<std::string_view> extra_keys);

// Appends "name=value;" for every field of node that differs from a default node (a double by its bits), in
// THOR_EXPR_NODE_FIELDS' order. A reference is written as canonical(index); a commutative binary op's lhs and rhs
// are written in sorted order, so operand order does not change the text.
void appendExprNodeFieldsCanonical(const ExprNode& node, std::string& out, const std::function<std::string(uint32_t)>& canonical);

// The canonical text of a double: its shortest round-trip form, so equal text means equal bits (but for NaN payloads).
[[nodiscard]] std::string exactDoubleText(double value);

// Whether op may set a field that owner owns, and the owner's name for messages.
[[nodiscard]] bool exprNodeFieldOwnerTakesOp(ExprNodeFieldOwner owner, ExprOp op);
[[nodiscard]] const char* exprNodeFieldOwnerName(ExprNodeFieldOwner owner);

// Throws, naming the field and its owner, when node sets a field its op does not own (one that differs from a default
// node's), and when an attention or RoPE op lacks its attribute struct. validate() runs it on every node.
void requireExprNodeFieldsOwnedByOp(const ExprNode& node);

// Every field and the op, a double by its bits.
[[nodiscard]] bool exprNodeFieldsEqual(const ExprNode& a, const ExprNode& b);
[[nodiscard]] size_t exprNodeFieldsHash(const ExprNode& node);

}  // namespace ThorImplementation

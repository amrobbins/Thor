#include "Utilities/Expression/ExprNodeFields.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace ThorImplementation {

namespace {

using json = nlohmann::json;

template <typename T>
struct IsStdVector : std::false_type {};
template <typename T>
struct IsStdVector<std::vector<T>> : std::true_type {};

template <typename T>
inline constexpr bool kIsConvolutionSpatial = std::is_same_v<T, ConvolutionSpatial1d> || std::is_same_v<T, ConvolutionSpatial2d> ||
                                              std::is_same_v<T, ConvolutionSpatial3d>;

// The convolution geometry structs' members. All are int32_t, so a member added to one of them changes its size:
// these asserts make that a compile error here, where the new member must be listed.
static_assert(sizeof(ConvolutionSpatial1d) == 4 * sizeof(int32_t), "ConvolutionSpatial1d changed: list its members below.");
static_assert(sizeof(ConvolutionSpatial2d) == 8 * sizeof(int32_t), "ConvolutionSpatial2d changed: list its members below.");
static_assert(sizeof(ConvolutionSpatial3d) == 12 * sizeof(int32_t), "ConvolutionSpatial3d changed: list its members below.");

template <typename S, typename Fn>
    requires std::is_same_v<std::remove_const_t<S>, ConvolutionSpatial1d>
void forEachSpatialMember(S& s, Fn&& fn) {
    fn("stride", s.stride);
    fn("dilation", s.dilation);
    fn("pre_padding", s.pre_padding);
    fn("post_padding", s.post_padding);
}

template <typename S, typename Fn>
    requires std::is_same_v<std::remove_const_t<S>, ConvolutionSpatial2d>
void forEachSpatialMember(S& s, Fn&& fn) {
    fn("stride_h", s.stride_h);
    fn("stride_w", s.stride_w);
    fn("dilation_h", s.dilation_h);
    fn("dilation_w", s.dilation_w);
    fn("pre_padding_h", s.pre_padding_h);
    fn("post_padding_h", s.post_padding_h);
    fn("pre_padding_w", s.pre_padding_w);
    fn("post_padding_w", s.post_padding_w);
}

template <typename S, typename Fn>
    requires std::is_same_v<std::remove_const_t<S>, ConvolutionSpatial3d>
void forEachSpatialMember(S& s, Fn&& fn) {
    fn("stride_d", s.stride_d);
    fn("stride_h", s.stride_h);
    fn("stride_w", s.stride_w);
    fn("dilation_d", s.dilation_d);
    fn("dilation_h", s.dilation_h);
    fn("dilation_w", s.dilation_w);
    fn("pre_padding_d", s.pre_padding_d);
    fn("post_padding_d", s.post_padding_d);
    fn("pre_padding_h", s.pre_padding_h);
    fn("post_padding_h", s.post_padding_h);
    fn("pre_padding_w", s.pre_padding_w);
    fn("post_padding_w", s.post_padding_w);
}

template <typename T>
inline constexpr bool kDependentFalse = false;

template <typename T>
struct IsOptionalAttributes : std::false_type {};
template <typename A>
struct IsOptionalAttributes<std::optional<A>> : std::bool_constant<kIsExprAttributes<A>> {};


uint64_t doubleBits(double value) {
    uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

// ---- Equality and hash: a floating value by its bits.

template <typename T>
bool valueEqual(const T& a, const T& b) {
    if constexpr (std::is_floating_point_v<T>) {
        return doubleBits(static_cast<double>(a)) == doubleBits(static_cast<double>(b));
    } else if constexpr (IsStdVector<T>::value) {
        if (a.size() != b.size()) {
            return false;
        }
        for (size_t i = 0; i < a.size(); ++i) {
            if (!valueEqual(a[i], b[i])) {
                return false;
            }
        }
        return true;
    } else if constexpr (kIsExprAttributes<T>) {
        bool equal = true;
        forEachExprAttributeFieldPair(a, b, [&](const char*, const auto& x, const auto& y) { equal = equal && valueEqual(x, y); });
        return equal;
    } else if constexpr (IsOptionalAttributes<T>::value) {
        return a.has_value() == b.has_value() && (!a.has_value() || valueEqual(a.value(), b.value()));
    } else {
        return a == b;
    }
}

void hashCombineValue(size_t& seed, size_t value) { seed ^= value + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2); }

template <typename T>
void hashValue(size_t& seed, const T& value) {
    if constexpr (std::is_floating_point_v<T>) {
        hashCombineValue(seed, std::hash<uint64_t>{}(doubleBits(static_cast<double>(value))));
    } else if constexpr (std::is_enum_v<T>) {
        hashCombineValue(seed, std::hash<long long>{}(static_cast<long long>(value)));
    } else if constexpr (std::is_integral_v<T> || std::is_same_v<T, std::string>) {
        hashCombineValue(seed, std::hash<T>{}(value));
    } else if constexpr (std::is_same_v<T, std::optional<DataType>>) {
        hashCombineValue(seed, value.has_value() ? 1u + static_cast<size_t>(value.value()) : 0u);
    } else if constexpr (IsStdVector<T>::value) {
        hashCombineValue(seed, value.size());
        for (const auto& element : value) {
            hashValue(seed, element);
        }
    } else if constexpr (kIsConvolutionSpatial<T>) {
        forEachSpatialMember(value, [&](const char*, int32_t member) { hashCombineValue(seed, std::hash<int32_t>{}(member)); });
    } else if constexpr (kIsExprAttributes<T>) {
        forEachExprAttributeField(value, [&](const char*, const auto& field) { hashValue(seed, field); });
    } else if constexpr (IsOptionalAttributes<T>::value) {
        hashCombineValue(seed, value.has_value() ? 1u : 0u);
        if (value.has_value()) {
            hashValue(seed, value.value());
        }
    } else {
        static_assert(kDependentFalse<T>, "An ExprNode field of a type ExprNodeFields.cpp does not handle.");
    }
}

// ---- JSON. A double that JSON cannot hold (inf, nan) is written as a string.

json valueToJson(double value) {
    if (std::isnan(value)) {
        return std::signbit(value) ? "-nan" : "nan";
    }
    if (std::isinf(value)) {
        return value < 0 ? "-inf" : "inf";
    }
    return value;
}

template <typename T>
json valueToJson(const T& value) {
    if constexpr (std::is_same_v<T, float>) {
        return valueToJson(static_cast<double>(value));
    } else if constexpr (std::is_same_v<T, bool> || std::is_integral_v<T> || std::is_same_v<T, std::string>) {
        return value;
    } else if constexpr (std::is_enum_v<T>) {
        return std::string(exprEnumName(value));
    } else if constexpr (std::is_same_v<T, std::optional<DataType>>) {
        return value.has_value() ? json(value.value()) : json(nullptr);
    } else if constexpr (IsStdVector<T>::value) {
        json array = json::array();
        for (const auto& element : value) {
            array.push_back(valueToJson(element));
        }
        return array;
    } else if constexpr (kIsConvolutionSpatial<T>) {
        json object = json::object();
        forEachSpatialMember(value, [&](const char* name, int32_t member) { object[name] = member; });
        return object;
    } else if constexpr (kIsExprAttributes<T>) {
        json object = json::object();
        forEachExprAttributeField(value, [&](const char* name, const auto& field) { object[name] = valueToJson(field); });
        return object;
    } else if constexpr (IsOptionalAttributes<T>::value) {
        return value.has_value() ? valueToJson(value.value()) : json(nullptr);
    } else {
        static_assert(kDependentFalse<T>, "An ExprNode field of a type ExprNodeFields.cpp does not handle.");
    }
}

[[noreturn]] void throwFieldError(std::string_view field, const std::string& message) {
    throw std::runtime_error("Serialized expression node field '" + std::string(field) + "' " + message);
}

double doubleFromJson(const json& j, std::string_view field) {
    if (j.is_number()) {
        return j.get<double>();
    }
    if (j.is_string()) {
        const std::string& text = j.get_ref<const std::string&>();
        if (text == "inf") return std::numeric_limits<double>::infinity();
        if (text == "-inf") return -std::numeric_limits<double>::infinity();
        if (text == "nan") return std::numeric_limits<double>::quiet_NaN();
        if (text == "-nan") return -std::numeric_limits<double>::quiet_NaN();
    }
    throwFieldError(field, "must be a number, or one of \"inf\", \"-inf\", \"nan\", \"-nan\".");
}

template <typename T>
void valueFromJson(const json& j, T& value, std::string_view field) {
    if constexpr (std::is_same_v<T, bool>) {
        if (!j.is_boolean()) throwFieldError(field, "must be a boolean.");
        value = j.get<bool>();
    } else if constexpr (std::is_integral_v<T> && std::is_unsigned_v<T>) {
        // A non-negative integer, however it was written (nlohmann keeps 0 assigned from an int as a signed number).
        if (!j.is_number_integer() || (!j.is_number_unsigned() && j.get<int64_t>() < 0)) {
            throwFieldError(field, "must be a non-negative integer.");
        }
        const uint64_t read = j.get<uint64_t>();
        if (read > std::numeric_limits<T>::max()) throwFieldError(field, "is out of range.");
        value = static_cast<T>(read);
    } else if constexpr (std::is_integral_v<T>) {
        if (!j.is_number_integer()) throwFieldError(field, "must be an integer.");
        const int64_t read = j.get<int64_t>();
        if (j.is_number_unsigned() && j.get<uint64_t>() > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            throwFieldError(field, "is out of range.");
        }
        if (read < std::numeric_limits<T>::min() || read > std::numeric_limits<T>::max()) throwFieldError(field, "is out of range.");
        value = static_cast<T>(read);
    } else if constexpr (std::is_floating_point_v<T>) {
        value = static_cast<T>(doubleFromJson(j, field));
    } else if constexpr (std::is_enum_v<T>) {
        if (!j.is_string()) throwFieldError(field, "must be a name.");
        value = exprEnumFromName<T>(j.get_ref<const std::string&>(), std::string("value of expression node field '") + std::string(field) + "'");
    } else if constexpr (std::is_same_v<T, std::string>) {
        if (!j.is_string()) throwFieldError(field, "must be a string.");
        value = j.get<std::string>();
    } else if constexpr (std::is_same_v<T, std::optional<DataType>>) {
        if (j.is_null()) {
            value = std::nullopt;
            return;
        }
        // DataType's JSON mapping reads an unknown name as its first entry: refuse what does not write back the same.
        const DataType read = j.get<DataType>();
        if (!j.is_string() || json(read) != j) throwFieldError(field, "must be null or a data type name.");
        value = read;
    } else if constexpr (IsStdVector<T>::value) {
        if (!j.is_array()) throwFieldError(field, "must be an array.");
        value.clear();
        value.reserve(j.size());
        for (const json& element : j) {
            typename T::value_type read{};
            valueFromJson(element, read, field);
            value.push_back(std::move(read));
        }
    } else if constexpr (kIsConvolutionSpatial<T>) {
        if (!j.is_object()) throwFieldError(field, "must be an object.");
        size_t members = 0;
        forEachSpatialMember(value, [&](const char* name, int32_t& member) {
            const auto it = j.find(name);
            if (it == j.end()) throwFieldError(field, std::string("requires member '") + name + "'.");
            valueFromJson(*it, member, std::string(field) + "." + name);
            ++members;
        });
        if (j.size() != members) throwFieldError(field, "has a member it does not know.");
    } else if constexpr (kIsExprAttributes<T>) {
        if (!j.is_object()) throwFieldError(field, "must be an object.");
        size_t members = 0;
        forEachExprAttributeField(value, [&](const char* name, auto& member) {
            const auto it = j.find(name);
            if (it == j.end()) throwFieldError(field, std::string("requires member '") + name + "'.");
            valueFromJson(*it, member, std::string(field) + "." + name);
            ++members;
        });
        if (j.size() != members) throwFieldError(field, "has a member it does not know.");
    } else if constexpr (IsOptionalAttributes<T>::value) {
        if (j.is_null()) {
            value = std::nullopt;
            return;
        }
        typename T::value_type read{};
        valueFromJson(j, read, field);
        value = std::move(read);
    } else {
        static_assert(kDependentFalse<T>, "An ExprNode field of a type ExprNodeFields.cpp does not handle.");
    }
}

// ---- Canonical text.

void appendCanonical(std::string& out, double value) { out += exactDoubleText(value); }

template <typename T>
void appendCanonical(std::string& out, const T& value) {
    if constexpr (std::is_same_v<T, bool>) {
        out += value ? "1" : "0";
    } else if constexpr (std::is_same_v<T, float>) {
        appendCanonical(out, static_cast<double>(value));
    } else if constexpr (std::is_integral_v<T>) {
        out += std::to_string(value);
    } else if constexpr (std::is_enum_v<T>) {
        out += exprEnumName(value);
    } else if constexpr (std::is_same_v<T, std::string>) {
        // Length-prefixed, so any text (an epilogue's JSON) cannot run into what follows.
        out += std::to_string(value.size());
        out += ':';
        out += value;
    } else if constexpr (std::is_same_v<T, std::optional<DataType>>) {
        out += value.has_value() ? json(value.value()).get<std::string>() : std::string("none");
    } else if constexpr (IsStdVector<T>::value) {
        out += '[';
        for (size_t i = 0; i < value.size(); ++i) {
            if (i > 0) out += ',';
            appendCanonical(out, value[i]);
        }
        out += ']';
    } else if constexpr (kIsConvolutionSpatial<T>) {
        out += '(';
        bool first = true;
        forEachSpatialMember(value, [&](const char*, int32_t member) {
            if (!first) out += ',';
            first = false;
            out += std::to_string(member);
        });
        out += ')';
    } else if constexpr (kIsExprAttributes<T>) {
        // Its fields that differ from a default struct's, as a node's fields are written.
        static const T kDefault{};
        out += '{';
        forEachExprAttributeFieldPair(value, kDefault, [&](const char* name, const auto& field, const auto& default_field) {
            if (valueEqual(field, default_field)) {
                return;
            }
            out += name;
            out += '=';
            appendCanonical(out, field);
            out += ';';
        });
        out += '}';
    } else if constexpr (IsOptionalAttributes<T>::value) {
        if (value.has_value()) {
            appendCanonical(out, value.value());
        } else {
            out += "none";
        }
    } else {
        static_assert(kDependentFalse<T>, "An ExprNode field of a type ExprNodeFields.cpp does not handle.");
    }
}

const ExprNode& defaultExprNode() {
    static const ExprNode node{};
    return node;
}

}  // namespace

std::string exactDoubleText(double value) {
    std::array<char, 64> buffer{};
    const auto result = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
    if (result.ec != std::errc{}) {
        throw std::runtime_error("exactDoubleText could not format a double.");
    }
    return std::string(buffer.data(), result.ptr);
}

void writeExprNodeFieldsJson(const ExprNode& node, json& j) {
    forEachExprNodeField(node, [&](const ExprNodeFieldInfo& info, const auto& value) { j[info.name] = valueToJson(value); });
}

void readExprNodeFieldsJson(const json& j, ExprNode& node, std::initializer_list<std::string_view> extra_keys) {
    if (!j.is_object()) {
        throw std::runtime_error("Serialized expression node must be an object.");
    }
    size_t read = 0;
    forEachExprNodeField(node, [&](const ExprNodeFieldInfo& info, auto& value) {
        const auto it = j.find(info.name);
        if (it == j.end()) {
            throw std::runtime_error(std::string("Serialized expression node requires field '") + info.name + "'.");
        }
        valueFromJson(*it, value, info.name);
        ++read;
    });
    size_t extra = 0;
    for (const std::string_view key : extra_keys) {
        extra += j.contains(key) ? 1 : 0;
    }
    if (j.size() != read + extra) {
        for (auto it = j.begin(); it != j.end(); ++it) {
            bool known = false;
            for (const std::string_view key : extra_keys) {
                known = known || it.key() == key;
            }
            forEachExprNodeField(node, [&](const ExprNodeFieldInfo& info, const auto&) { known = known || it.key() == info.name; });
            if (!known) {
                throw std::runtime_error("Serialized expression node has an unknown field '" + it.key() + "'.");
            }
        }
    }
}

void appendExprNodeFieldsCanonical(const ExprNode& node, std::string& out, const std::function<std::string(uint32_t)>& canonical) {
    const ExprOpInfo* info = findExprOpInfo(node.op);
    const bool commutative_binary = info != nullptr && info->operands == ExprOpOperands::Binary && isCommutativeOp(node.op);
    std::string lhs;
    std::string rhs;
    if (commutative_binary && node.lhs != UINT32_MAX && node.rhs != UINT32_MAX) {
        lhs = canonical(node.lhs);
        rhs = canonical(node.rhs);
        if (rhs < lhs) {
            std::swap(lhs, rhs);
        }
    }
    forEachExprNodeFieldPair(node, defaultExprNode(), [&](const ExprNodeFieldInfo& field, const auto& value, const auto& default_value) {
        if (valueEqual(value, default_value)) {
            return;
        }
        out += field.name;
        out += '=';
        if constexpr (std::is_same_v<std::remove_cvref_t<decltype(value)>, uint32_t>) {
            if (field.kind == ExprNodeFieldKind::NodeReference) {
                if (!lhs.empty() && &value == &node.lhs) {
                    out += lhs;
                } else if (!rhs.empty() && &value == &node.rhs) {
                    out += rhs;
                } else {
                    out += canonical(value);
                }
                out += ';';
                return;
            }
        }
        if constexpr (std::is_same_v<std::remove_cvref_t<decltype(value)>, std::vector<uint32_t>>) {
            if (field.kind == ExprNodeFieldKind::NodeReferenceList) {
                out += '[';
                for (size_t i = 0; i < value.size(); ++i) {
                    if (i > 0) out += ',';
                    out += canonical(value[i]);
                }
                out += "];";
                return;
            }
        }
        appendCanonical(out, value);
        out += ';';
    });
}

bool exprNodeFieldOwnerTakesOp(ExprNodeFieldOwner owner, ExprOp op) {
    auto among = [op](std::initializer_list<ExprOp> ops) { return std::find(ops.begin(), ops.end(), op) != ops.end(); };
    switch (owner) {
        case ExprNodeFieldOwner::Any:
            return true;
        case ExprNodeFieldOwner::Input:
            return isInputOp(op);
        case ExprNodeFieldOwner::MinMax:
            return among({ExprOp::MIN, ExprOp::MAX});
        case ExprNodeFieldOwner::Matmul:
            return isMatmulOp(op);
        case ExprNodeFieldOwner::Gemm:
            return op == ExprOp::GEMM;
        case ExprNodeFieldOwner::Convolution:
            return isConvolutionOp(op) || isAnyDirectConvNdOp(op);
        case ExprNodeFieldOwner::DirectConvolution:
            return isAnyDirectConv1dOp(op) || isAnyDirectConvNdOp(op);
        case ExprNodeFieldOwner::DirectConv1d:
            return isAnyDirectConv1dOp(op);
        case ExprNodeFieldOwner::Softmax:
            return isSoftmaxOp(op);
        case ExprNodeFieldOwner::Attention:
            return isAnyAttentionOp(op);
        case ExprNodeFieldOwner::Rope:
            return op == ExprOp::ROPE;
        case ExprNodeFieldOwner::RmsNorm:
            return isRmsNormOp(op) || isRmsNormBackwardOp(op);
        case ExprNodeFieldOwner::LayerNorm:
            return isLayerNormOp(op) || isLayerNormBackwardOp(op);
        case ExprNodeFieldOwner::Embedding:
            return op == ExprOp::EMBEDDING_LOOKUP;
        case ExprNodeFieldOwner::Scan:
            return isScanOp(op) || isScanMinMaxBackwardOp(op);
        case ExprNodeFieldOwner::SegmentedBroadcast:
            return op == ExprOp::SEGMENTED_BROADCAST;
        case ExprNodeFieldOwner::StridedView:
            return among({ExprOp::STRIDED_VIEW, ExprOp::STRIDED_VIEW_BACKWARD});
        case ExprNodeFieldOwner::Reshape:
            return op == ExprOp::RESHAPE;
        case ExprNodeFieldOwner::Squeeze:
            // A reduction's squeeze_axes are the reduced axes it drops.
            return op == ExprOp::SQUEEZE || isReductionOp(op) || op == ExprOp::REDUCE_MIN_BACKWARD || op == ExprOp::REDUCE_MAX_BACKWARD;
        case ExprNodeFieldOwner::Unsqueeze:
            return op == ExprOp::UNSQUEEZE;
        case ExprNodeFieldOwner::TargetDims:
            // FILL's dims, and the dims a strided view's, a cuDNN convolution's, a pooling's or an upsampling's
            // gradient writes.
            return among({ExprOp::FILL,
                          ExprOp::POOL_BACKWARD,
                          ExprOp::UPSAMPLE_BACKWARD,
                          ExprOp::STRIDED_VIEW_BACKWARD,
                          ExprOp::CONV2D_BACKWARD_DATA,
                          ExprOp::CONV2D_BACKWARD_FILTER,
                          ExprOp::CONV3D_BACKWARD_DATA,
                          ExprOp::CONV3D_BACKWARD_FILTER});
        case ExprNodeFieldOwner::BroadcastTo:
            return op == ExprOp::BROADCAST_TO;
        case ExprNodeFieldOwner::TakeAlongAxisBackward:
            return op == ExprOp::TAKE_ALONG_AXIS_BACKWARD;
        case ExprNodeFieldOwner::Pooling:
            return isAnyPoolOp(op);
        case ExprNodeFieldOwner::Upsampling:
            return isAnyUpsampleOp(op);
        case ExprNodeFieldOwner::CudaKernel:
            return op == ExprOp::CUDA_KERNEL_OUTPUT;
        case ExprNodeFieldOwner::Einsum:
            return isAnyEinsumOp(op);
        case ExprNodeFieldOwner::OperandList:
            return op == ExprOp::CUDA_KERNEL_OUTPUT || isAnyEinsumOp(op);
        case ExprNodeFieldOwner::Transpose:
            return isTransposeOp(op);
        case ExprNodeFieldOwner::BlockScaledMatmul:
            return op == ExprOp::MATMUL;
        case ExprNodeFieldOwner::Fp8BlockQuantize:
            return isFp8QuantizeBlocksOp(op) || isFp8BlockRouteOp(op);
        case ExprNodeFieldOwner::Fp8StoredBlocks:
            return isFp8QuantizeBlocksOp(op);
    }
    return false;
}

const char* exprNodeFieldOwnerName(ExprNodeFieldOwner owner) {
    switch (owner) {
        case ExprNodeFieldOwner::Any: return "any";
        case ExprNodeFieldOwner::Input: return "input";
        case ExprNodeFieldOwner::MinMax: return "min / max";
        case ExprNodeFieldOwner::Matmul: return "matmul";
        case ExprNodeFieldOwner::Gemm: return "gemm";
        case ExprNodeFieldOwner::Convolution: return "convolution";
        case ExprNodeFieldOwner::DirectConvolution: return "direct convolution";
        case ExprNodeFieldOwner::DirectConv1d: return "direct Conv1d";
        case ExprNodeFieldOwner::Softmax: return "softmax";
        case ExprNodeFieldOwner::Attention: return "attention";
        case ExprNodeFieldOwner::Rope: return "RoPE";
        case ExprNodeFieldOwner::RmsNorm: return "RMSNorm";
        case ExprNodeFieldOwner::LayerNorm: return "LayerNorm";
        case ExprNodeFieldOwner::Embedding: return "embedding";
        case ExprNodeFieldOwner::Scan: return "scan";
        case ExprNodeFieldOwner::SegmentedBroadcast: return "segmented broadcast";
        case ExprNodeFieldOwner::StridedView: return "strided view";
        case ExprNodeFieldOwner::Reshape: return "reshape";
        case ExprNodeFieldOwner::Squeeze: return "squeeze";
        case ExprNodeFieldOwner::Unsqueeze: return "unsqueeze";
        case ExprNodeFieldOwner::TargetDims: return "fill / target-dims";
        case ExprNodeFieldOwner::BroadcastTo: return "broadcast_to";
        case ExprNodeFieldOwner::TakeAlongAxisBackward: return "take_along_axis backward";
        case ExprNodeFieldOwner::Pooling: return "pooling";
        case ExprNodeFieldOwner::Upsampling: return "upsampling";
        case ExprNodeFieldOwner::CudaKernel: return "custom CUDA kernel";
        case ExprNodeFieldOwner::Einsum: return "einsum";
        case ExprNodeFieldOwner::OperandList: return "operand list";
        case ExprNodeFieldOwner::Transpose: return "transpose";
        case ExprNodeFieldOwner::BlockScaledMatmul: return "block-scaled matmul";
        case ExprNodeFieldOwner::Fp8BlockQuantize: return "FP8 block quantization";
        case ExprNodeFieldOwner::Fp8StoredBlocks: return "FP8 block quantization's stored copies";
    }
    return "unknown";
}

void requireExprNodeFieldsOwnedByOp(const ExprNode& node) {
    // An attribute struct is present on its family's ops, always: their readers take it as there.
    if (exprNodeFieldOwnerTakesOp(ExprNodeFieldOwner::Attention, node.op) && !node.attention.has_value()) {
        throw std::runtime_error(std::string("A ") + opName(node.op) + " node has no attention attributes.");
    }
    if (exprNodeFieldOwnerTakesOp(ExprNodeFieldOwner::Rope, node.op) && !node.rope.has_value()) {
        throw std::runtime_error(std::string("A ") + opName(node.op) + " node has no RoPE attributes.");
    }
    forEachExprNodeFieldPair(node, defaultExprNode(), [&](const ExprNodeFieldInfo& field, const auto& value, const auto& default_value) {
        if (exprNodeFieldOwnerTakesOp(field.owner, node.op) || valueEqual(value, default_value)) {
            return;
        }
        throw std::runtime_error(std::string("A ") + opName(node.op) + " node sets '" + field.name + "', a field only " +
                                 exprNodeFieldOwnerName(field.owner) + " ops carry.");
    });
}

bool exprNodeFieldsEqual(const ExprNode& a, const ExprNode& b) {
    if (a.op != b.op) {
        return false;
    }
    bool equal = true;
    forEachExprNodeFieldPair(a, b, [&](const ExprNodeFieldInfo&, const auto& x, const auto& y) { equal = equal && valueEqual(x, y); });
    return equal;
}

size_t exprNodeFieldsHash(const ExprNode& node) {
    size_t seed = std::hash<int>{}(static_cast<int>(node.op));
    forEachExprNodeField(node, [&](const ExprNodeFieldInfo&, const auto& value) { hashValue(seed, value); });
    return seed;
}

}  // namespace ThorImplementation

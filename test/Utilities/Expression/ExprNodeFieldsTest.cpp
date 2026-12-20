// ExprNode's field list (THOR_EXPR_NODE_FIELDS) drives a node's JSON, its canonical text and the fused stage's
// deduplication key. These check, field by field, what every field must get from them: it survives a save and load,
// and changing it alone changes the canonical text and the key. A field added to the list is covered with no change
// here.
#include "Utilities/Expression/ExprNodeFields.h"
#include "Utilities/Expression/LogicalExpression.h"
#include "Utilities/Expression/StageBuilders.h"

#include "gtest/gtest.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using namespace ThorImplementation;
using json = nlohmann::json;

namespace {

template <typename T>
struct IsVector : std::false_type {};
template <typename T>
struct IsVector<std::vector<T>> : std::true_type {};

// A value other than `current`, for a field of type T.
template <typename T>
T otherValue(const T& current) {
    if constexpr (std::is_same_v<T, bool>) {
        return !current;
    } else if constexpr (std::is_integral_v<T>) {
        return static_cast<T>(current + 1);
    } else if constexpr (std::is_floating_point_v<T>) {
        return static_cast<T>(current + 0.5);
    } else if constexpr (std::is_enum_v<T>) {
        for (const auto& [candidate, name] : ExprEnumNames<T>::kNames) {
            if (candidate != current) {
                return candidate;
            }
        }
        throw std::logic_error("an enum with one value");
    } else if constexpr (std::is_same_v<T, std::string>) {
        return current + "x";
    } else if constexpr (std::is_same_v<T, std::optional<DataType>>) {
        return current.has_value() ? std::optional<DataType>{} : std::optional<DataType>{DataType::FP16};
    } else if constexpr (IsVector<T>::value) {
        T other = current;
        other.push_back(typename T::value_type{2});
        return other;
    } else if constexpr (std::is_same_v<T, std::optional<AttentionAttributes>> || std::is_same_v<T, std::optional<RopeAttributes>>) {
        return current.has_value() ? T{} : T{typename T::value_type{}};
    } else if constexpr (std::is_same_v<T, ConvolutionSpatial1d>) {
        return ConvolutionSpatial1d{current.stride + 1, current.dilation + 1, current.pre_padding + 1, current.post_padding + 1};
    } else if constexpr (std::is_same_v<T, ConvolutionSpatial2d>) {
        ConvolutionSpatial2d other = current;
        other.stride_h += 1;
        other.stride_w += 2;
        other.dilation_h += 1;
        other.dilation_w += 2;
        other.pre_padding_h += 1;
        other.post_padding_h += 2;
        other.pre_padding_w += 3;
        other.post_padding_w += 4;
        return other;
    } else if constexpr (std::is_same_v<T, ConvolutionSpatial3d>) {
        ConvolutionSpatial3d other = current;
        other.stride_d += 1;
        other.stride_h += 2;
        other.stride_w += 3;
        other.dilation_d += 1;
        other.dilation_h += 2;
        other.dilation_w += 3;
        other.pre_padding_d += 1;
        other.post_padding_d += 2;
        other.pre_padding_h += 3;
        other.post_padding_h += 4;
        other.pre_padding_w += 5;
        other.post_padding_w += 6;
        return other;
    } else {
        static_assert(sizeof(T) == 0, "a field type this test does not know");
    }
}

// The base node: SUB of inputs 0 and 1 (not commutative, so its operand order shows), in an expression whose first
// two nodes are those inputs.
constexpr uint32_t kNodeIndex = 2;

PhysicalExpression expressionWith(const ExprNode& node) {
    PhysicalExpression expr;
    expr.inputs = {NamedInput{.name = "a", .slot = 0}, NamedInput{.name = "b", .slot = 1}};
    ExprNode a{};
    a.op = ExprOp::INPUT;
    a.input_slot = 0;
    ExprNode b{};
    b.op = ExprOp::INPUT;
    b.input_slot = 1;
    expr.nodes = {a, b, node};
    expr.output_node = kNodeIndex;
    return expr;
}

ExprNode baseNode() {
    ExprNode node{};
    node.op = ExprOp::SUB;
    node.lhs = 0;
    node.rhs = 1;
    return node;
}

// node with only its field number `field` changed. A reference changes to another existing node.
ExprNode withFieldChanged(const ExprNode& node, size_t field, std::string& name) {
    ExprNode changed = node;
    size_t index = 0;
    forEachExprNodeField(changed, [&](const ExprNodeFieldInfo& info, auto& value) {
        if (index++ != field) {
            return;
        }
        name = info.name;
        using T = std::remove_cvref_t<decltype(value)>;
        if constexpr (std::is_same_v<T, uint32_t>) {
            if (info.kind == ExprNodeFieldKind::NodeReference) {
                value = value == 0 ? 1 : 0;
                return;
            }
        }
        if constexpr (std::is_same_v<T, std::vector<uint32_t>>) {
            if (info.kind == ExprNodeFieldKind::NodeReferenceList) {
                value.push_back(value.empty() ? 0 : 1);
                return;
            }
        }
        value = otherValue(value);
    });
    return changed;
}

ExprNode roundTrip(const ExprNode& node) {
    json j = json::object();
    writeExprNodeFieldsJson(node, j);
    ExprNode read{};
    read.op = node.op;
    readExprNodeFieldsJson(json::parse(j.dump()), read, {});
    return read;
}

}  // namespace

TEST(ExprNodeFields, TheListIsTheStruct) {
    size_t visited = 0;
    ExprNode node{};
    forEachExprNodeField(node, [&](const ExprNodeFieldInfo&, auto&) { ++visited; });
    EXPECT_EQ(visited, kExprNodeFieldCount);

    size_t references = 0;
    forEachExprNodeField(node, [&](const ExprNodeFieldInfo& info, auto&) {
        references += info.kind == ExprNodeFieldKind::NodeReference ? 1 : 0;
    });
    EXPECT_EQ(references, kExprNodeReferenceFields.size());
}

TEST(ExprNodeFields, EveryFieldSurvivesJsonAlone) {
    for (size_t field = 0; field < kExprNodeFieldCount; ++field) {
        std::string name;
        const ExprNode changed = withFieldChanged(baseNode(), field, name);
        SCOPED_TRACE(name);
        ASSERT_FALSE(exprNodeFieldsEqual(changed, baseNode()));
        const ExprNode read = roundTrip(changed);
        EXPECT_TRUE(exprNodeFieldsEqual(read, changed));
        EXPECT_EQ(exprNodeFieldsHash(read), exprNodeFieldsHash(changed));
    }
}

TEST(ExprNodeFields, EveryFieldChangesTheCanonicalTextAndTheKeyAlone) {
    const std::string base = canonicalize(expressionWith(baseNode()));
    for (size_t field = 0; field < kExprNodeFieldCount; ++field) {
        std::string name;
        const ExprNode changed = withFieldChanged(baseNode(), field, name);
        SCOPED_TRACE(name);
        EXPECT_NE(canonicalize(expressionWith(changed)), base);
        EXPECT_FALSE(exprNodeFieldsEqual(changed, baseNode()));
    }
}

TEST(ExprNodeFields, ANodeWithEveryFieldChangedSurvivesJson) {
    ExprNode node = baseNode();
    for (size_t field = 0; field < kExprNodeFieldCount; ++field) {
        std::string name;
        node = withFieldChanged(node, field, name);
    }
    EXPECT_TRUE(exprNodeFieldsEqual(roundTrip(node), node));
}

TEST(ExprNodeFields, JsonHasEveryFieldAndNothingElse) {
    json j = json::object();
    writeExprNodeFieldsJson(baseNode(), j);
    EXPECT_EQ(j.size(), kExprNodeFieldCount);

    ExprNode read{};
    for (auto it = j.begin(); it != j.end(); ++it) {
        json missing = j;
        missing.erase(it.key());
        EXPECT_THROW(readExprNodeFieldsJson(missing, read, {}), std::runtime_error) << it.key();
    }

    json unknown = j;
    unknown["not_a_field"] = 1;
    EXPECT_THROW(readExprNodeFieldsJson(unknown, read, {}), std::runtime_error);
    unknown.erase("not_a_field");
    unknown["op"] = "add";
    EXPECT_THROW(readExprNodeFieldsJson(unknown, read, {}), std::runtime_error);
    EXPECT_NO_THROW(readExprNodeFieldsJson(unknown, read, {"op"}));
}

TEST(ExprNodeFields, JsonRefusesValuesOfTheWrongKind) {
    json j = json::object();
    writeExprNodeFieldsJson(baseNode(), j);
    ExprNode read{};

    auto refused = [&](const char* field, json value) {
        json bad = j;
        bad[field] = std::move(value);
        EXPECT_THROW(readExprNodeFieldsJson(bad, read, {}), std::runtime_error) << field;
    };
    refused("lhs", -1);
    refused("lhs", uint64_t{1} << 32);
    refused("lhs", 1.5);
    refused("transpose_lhs", 1);
    refused("scalar_fp", "one");
    refused("matmul_packed_row_binding", "not_a_binding");
    refused("matmul_packed_row_binding", 0);
    refused("output_dtype", "not_a_dtype");
    refused("reduction_axes", json::array({-1}));
    refused("conv_spatial_2d", json::object({{"stride_h", 1}}));
    json extra_member = j.at("ragged_conv_spatial_1d");
    extra_member["stride_h"] = 1;
    refused("ragged_conv_spatial_1d", extra_member);
}

TEST(ExprNodeFields, NonFiniteDoublesSurviveJson) {
    for (const double value : {std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::quiet_NaN(), -0.0}) {
        ExprNode node = baseNode();
        node.scalar_fp = value;
        json j = json::object();
        writeExprNodeFieldsJson(node, j);
        ExprNode read{};
        readExprNodeFieldsJson(json::parse(j.dump()), read, {});
        EXPECT_EQ(std::isnan(read.scalar_fp), std::isnan(value));
        if (!std::isnan(value)) {
            EXPECT_EQ(read.scalar_fp, value);
            EXPECT_EQ(std::signbit(read.scalar_fp), std::signbit(value));
        }
    }
}

TEST(ExprNodeFields, CanonicalTextIsExactAndIgnoresCommutativeOperandOrder) {
    ExprNode a = baseNode();
    a.scalar_fp = 0.1;
    ExprNode b = baseNode();
    b.scalar_fp = std::nextafter(0.1, 1.0);
    EXPECT_NE(canonicalize(expressionWith(a)), canonicalize(expressionWith(b)));

    ExprNode add = baseNode();
    add.op = ExprOp::ADD;
    ExprNode swapped = add;
    std::swap(swapped.lhs, swapped.rhs);
    EXPECT_EQ(canonicalize(expressionWith(add)), canonicalize(expressionWith(swapped)));
    EXPECT_NE(canonicalize(expressionWith(baseNode())), canonicalize(expressionWith([] {
                  ExprNode sub = baseNode();
                  std::swap(sub.lhs, sub.rhs);
                  return sub;
              }())));
}

// kExprNodeReferenceFieldNames[i] is the name THOR_EXPR_NODE_FIELDS gives kExprNodeReferenceFields[i], and a dependency
// kind is named by its field.
TEST(ExprNodeFields, ReferenceFieldNamesComeFromTheFieldList) {
    ExprNode node;
    for (size_t i = 0; i < kExprNodeReferenceFields.size(); ++i) {
        const void* address = &(node.*kExprNodeReferenceFields[i]);
        size_t matches = 0;
        forEachExprNodeField(node, [&](ExprNodeFieldInfo info, auto& field) {
            if (static_cast<const void*>(&field) == address) {
                ++matches;
                EXPECT_EQ(info.kind, ExprNodeFieldKind::NodeReference) << info.name;
                EXPECT_EQ(std::string(info.name), kExprNodeReferenceFieldNames[i]);
            }
        });
        EXPECT_EQ(matches, 1u) << kExprNodeReferenceFieldNames[i];
        EXPECT_EQ(std::string(logicalDependencyKindName(static_cast<LogicalDependencyKind>(i))), kExprNodeReferenceFieldNames[i]);
    }
}

// The renumbering walk visits the operands the reading walk passes, in its order and with its kinds, and changes only
// them.
TEST(ExprNodeFields, OperandSlotWalkMatchesTheOperandWalk) {
    ExprNode rope;
    rope.op = ExprOp::ROPE;
    rope.lhs = 1;
    rope.rhs = 7;  // not an operand of a unary op
    rope.rope_effective_sequence_length_node = 2;
    rope.rope_position_ids_node = 3;
    ExprNode where;
    where.op = ExprOp::WHERE;
    where.lhs = 1;
    where.rhs = 2;
    where.aux = 3;
    ExprNode gemm;
    gemm.op = ExprOp::GEMM;
    gemm.lhs = 1;
    gemm.rhs = 2;
    gemm.aux = 3;
    gemm.alpha_node = 4;
    gemm.beta_node = 5;
    ExprNode kernel;
    kernel.op = ExprOp::CUDA_KERNEL_OUTPUT;
    kernel.cuda_kernel_input_nodes = {4, 2};

    for (const ExprNode& node : {rope, where, gemm, kernel}) {
        std::vector<std::pair<uint32_t, LogicalDependencyKind>> read;
        forEachNodeOperandOfKind(node, [&](uint32_t operand, LogicalDependencyKind kind) { read.emplace_back(operand, kind); });
        ExprNode renumbered = node;
        std::vector<std::pair<uint32_t, LogicalDependencyKind>> written;
        forEachNodeOperandSlotOfKind(renumbered, [&](uint32_t& operand, LogicalDependencyKind kind) {
            written.emplace_back(operand, kind);
            operand += 100;
        });
        EXPECT_EQ(read, written) << opName(node.op);

        ExprNode expected = node;
        for (size_t i = 0; i < kExprNodeReferenceFields.size(); ++i) {
            for (const auto& [operand, kind] : read) {
                if (kind == static_cast<LogicalDependencyKind>(i)) {
                    expected.*kExprNodeReferenceFields[i] = operand + 100;
                }
            }
        }
        for (uint32_t& input : expected.cuda_kernel_input_nodes) {
            input += 100;
        }
        EXPECT_TRUE(exprNodeFieldsEqual(renumbered, expected)) << opName(node.op);
    }
    EXPECT_EQ(rope.rhs, 7u);
}

// A fused stage reads lhs / rhs / aux and ROPE's two references; any other reference on a region's node is refused
// with its field's name, instead of being copied into the stage as the whole expression's index.
TEST(ExprNodeFields, FusedStageRefusesANonFusableOperand) {
    ExprNode add;
    add.op = ExprOp::ADD;
    for (LogicalDependencyKind kind : {LogicalDependencyKind::Lhs,
                                       LogicalDependencyKind::Rhs,
                                       LogicalDependencyKind::Aux,
                                       LogicalDependencyKind::RopeEffectiveSequenceLength,
                                       LogicalDependencyKind::RopePositionIds}) {
        EXPECT_NO_THROW(requireFusedStageOperandKind(add, kind));
    }
    try {
        requireFusedStageOperandKind(add, LogicalDependencyKind::Alpha);
        FAIL() << "alpha_node accepted";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("alpha_node"), std::string::npos) << e.what();
    }
    EXPECT_THROW(requireFusedStageOperandKind(add, LogicalDependencyKind::Count), std::runtime_error);
}

// THOR_EXPR_NODE_FIELDS' owner column. SUB is in no family, so every field with an owner is refused on it, by name; on
// an op its owner takes, the same field is accepted. A field owned by Any is accepted on SUB.
TEST(ExprNodeFields, AFieldIsRefusedOnAnOpItsOwnerDoesNotTake) {
    for (size_t field = 0; field < kExprNodeFieldCount; ++field) {
        std::string name;
        ExprNode changed = withFieldChanged(baseNode(), field, name);
        SCOPED_TRACE(name);
        ExprNodeFieldOwner owner = ExprNodeFieldOwner::Any;
        forEachExprNodeField(changed, [&](const ExprNodeFieldInfo& info, const auto&) {
            if (info.name == name) {
                owner = info.owner;
            }
        });
        if (owner == ExprNodeFieldOwner::Any) {
            EXPECT_NO_THROW(requireExprNodeFieldsOwnedByOp(changed));
            continue;
        }
        try {
            requireExprNodeFieldsOwnedByOp(changed);
            ADD_FAILURE() << "accepted on SUB";
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("'" + name + "'"), std::string::npos) << e.what();
            EXPECT_NE(std::string(e.what()).find(exprNodeFieldOwnerName(owner)), std::string::npos) << e.what();
        }

        std::optional<ExprOp> owning_op;
        for (const ExprOpInfo& info : kExprOpInfo) {
            if (exprNodeFieldOwnerTakesOp(owner, info.op)) {
                owning_op = info.op;
                break;
            }
        }
        ASSERT_TRUE(owning_op.has_value()) << "an owner that takes no op";
        ASSERT_FALSE(exprNodeFieldOwnerTakesOp(owner, ExprOp::SUB));
        changed.op = owning_op.value();
        // The family's ops carry their attribute struct.
        if (exprNodeFieldOwnerTakesOp(ExprNodeFieldOwner::Attention, changed.op) && !changed.attention.has_value()) {
            changed.attention.emplace();
        }
        if (exprNodeFieldOwnerTakesOp(ExprNodeFieldOwner::Rope, changed.op) && !changed.rope.has_value()) {
            changed.rope.emplace();
        }
        EXPECT_NO_THROW(requireExprNodeFieldsOwnedByOp(changed)) << opName(changed.op);
    }
}

// An attribute struct's fields, each alone: it survives JSON, changes the canonical text and the key, and an attention or
// RoPE op without its struct is refused.
template <typename A>
void expectEveryAttributeFieldCounts(std::optional<A> ExprNode::*member, ExprOp op) {
    ExprNode base = baseNode();
    base.op = op;
    (base.*member).emplace();
    const std::string base_text = canonicalize(expressionWith(base));
    size_t count = 0;
    forEachExprAttributeField(*(base.*member), [&](const char*, const auto&) { ++count; });
    ASSERT_GT(count, 0u);
    for (size_t field = 0; field < count; ++field) {
        ExprNode changed = base;
        std::string name;
        size_t index = 0;
        forEachExprAttributeField(*(changed.*member), [&](const char* field_name, auto& value) {
            if (index++ == field) {
                name = field_name;
                value = otherValue(value);
            }
        });
        SCOPED_TRACE(name);
        EXPECT_FALSE(exprNodeFieldsEqual(changed, base));
        EXPECT_NE(canonicalize(expressionWith(changed)), base_text);
        const ExprNode read = roundTrip(changed);
        EXPECT_TRUE(exprNodeFieldsEqual(read, changed));
        EXPECT_EQ(exprNodeFieldsHash(read), exprNodeFieldsHash(changed));
    }
    ExprNode missing = base;
    (missing.*member).reset();
    EXPECT_THROW(requireExprNodeFieldsOwnedByOp(missing), std::runtime_error);
    EXPECT_NO_THROW(requireExprNodeFieldsOwnedByOp(base));
}

TEST(ExprNodeFields, EveryAttentionAndRopeAttributeCountsAlone) {
    {
        SCOPED_TRACE("attention");
        expectEveryAttributeFieldCounts(&ExprNode::attention, ExprOp::ATTENTION);
    }
    {
        SCOPED_TRACE("rope");
        expectEveryAttributeFieldCounts(&ExprNode::rope, ExprOp::ROPE);
    }
}

// A saved attribute struct must hold every field and nothing else; null is an absent struct.
TEST(ExprNodeFields, AttributeJsonIsStrict) {
    ExprNode node = baseNode();
    node.op = ExprOp::ROPE;
    node.rope.emplace();
    json j = json::object();
    writeExprNodeFieldsJson(node, j);
    ASSERT_TRUE(j.at("rope").is_object());
    EXPECT_TRUE(j.at("attention").is_null());

    json missing = j;
    missing.at("rope").erase("base");
    ExprNode read{};
    EXPECT_THROW(readExprNodeFieldsJson(missing, read, {}), std::runtime_error);

    json unknown = j;
    unknown.at("rope")["not_a_field"] = 1;
    EXPECT_THROW(readExprNodeFieldsJson(unknown, read, {}), std::runtime_error);

    json not_object = j;
    not_object["rope"] = 3;
    EXPECT_THROW(readExprNodeFieldsJson(not_object, read, {}), std::runtime_error);
}

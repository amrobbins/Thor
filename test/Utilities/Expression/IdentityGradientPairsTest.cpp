#include "Utilities/Expression/AutoDiff.h"
#include "Utilities/Expression/Expression.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

using namespace ThorImplementation;

namespace {

Expression input(const std::string& name) { return Expression::input(name, DataType::FP32, DataType::FP32); }

std::vector<std::pair<std::string, std::string>> pairsOf(const std::vector<std::pair<std::string, Expression>>& outputs) {
    std::vector<std::pair<std::string, std::string>> pairs = identityGradientInputOutputPairs(Expression::outputs(outputs).physicalOutputs());
    std::sort(pairs.begin(), pairs.end());
    return pairs;
}

using Pairs = std::vector<std::pair<std::string, std::string>>;

}  // namespace

// The residual of y = residual + x * w gets y's gradient unchanged; x and w do not.
TEST(IdentityGradientPairs, ResidualAddPassesTheOutputsGradient) {
    EXPECT_EQ(pairsOf({{"y", input("residual") + input("x") * input("w")}}), (Pairs{{"residual", "y"}}));
    EXPECT_EQ(pairsOf({{"y", input("x") * input("w") + input("residual")}}), (Pairs{{"residual", "y"}}));
}

// Both operands of a plain add.
TEST(IdentityGradientPairs, BothOperandsOfAnAdd) {
    EXPECT_EQ(pairsOf({{"y", input("lhs") + input("rhs")}}), (Pairs{{"lhs", "y"}, {"rhs", "y"}}));
}

// Through a chain of adds and the left side of a subtraction; the right side of a subtraction is negated.
TEST(IdentityGradientPairs, ChainsOfAddsAndTheLeftOfASubtraction) {
    EXPECT_EQ(pairsOf({{"y", (input("a") - input("b")) + input("c") * input("d")}}), (Pairs{{"a", "y"}}));
}

// An input read twice, scaled, or read by another output too has a gradient of its own.
TEST(IdentityGradientPairs, NotWhenTheInputIsReadElsewhereOrScaled) {
    const Expression r = input("r");
    EXPECT_EQ(pairsOf({{"y", r + r}}), Pairs{});
    EXPECT_EQ(pairsOf({{"y", r * Expression::constantScalar(2.0)}}), Pairs{});
    EXPECT_EQ(pairsOf({{"y", r + input("x")}, {"z", r * input("w")}}), (Pairs{{"x", "y"}}));
    EXPECT_EQ(pairsOf({{"y", r}, {"z", r + input("x")}}), (Pairs{{"x", "z"}}));
}

// A node on the path that another node or output reads too: the input's gradient gets that reader's share as well.
TEST(IdentityGradientPairs, NotThroughANodeReadElsewhere) {
    const Expression y = input("r") + input("x") * input("w");
    EXPECT_EQ(pairsOf({{"y", y}, {"z", y * input("v")}}), Pairs{});
    EXPECT_EQ(pairsOf({{"y", y}, {"z", y}}), Pairs{});
    EXPECT_EQ(pairsOf({{"z", y * y}}), Pairs{});
}

// An input that is itself an output passes that output's gradient.
TEST(IdentityGradientPairs, AnInputReturnedAsIs) {
    EXPECT_EQ(pairsOf({{"y", input("x")}}), (Pairs{{"x", "y"}}));
}

// 2283: steps that pass the gradient on unchanged: a GEMM's added operand (beta 1), RESHAPE, CAST to FP32 and back,
// a ragged extent marker's values.
TEST(IdentityGradientPairs, ThroughGemmAddendReshapeCastAndRaggedMarker) {
    const Expression x = input("x");
    const Expression w = input("w");
    EXPECT_EQ(pairsOf({{"y", Expression::gemm(x, w, input("residual"))}}), (Pairs{{"residual", "y"}}));
    EXPECT_EQ(pairsOf({{"y", Expression::gemm(x, w, input("residual"), 1.0, 0.5)}}), Pairs{});
    EXPECT_EQ(pairsOf({{"y", (input("r").reshape({2, 6}) + input("x").reshape({2, 6})).reshape({12})}}),
              (Pairs{{"r", "y"}, {"x", "y"}}));
    const Expression bf16 = Expression::input("r", DataType::BF16, DataType::BF16);
    // r widens to FP32 and comes back to its own dtype: exact. x (FP32) is narrowed to BF16 on the way out: not.
    EXPECT_EQ(pairsOf({{"y", (bf16.cast(DataType::FP32) + input("x")).cast(DataType::BF16)}}), (Pairs{{"r", "y"}}));
    const Expression fp32 = input("r");
    EXPECT_EQ(pairsOf({{"y", fp32.cast(DataType::BF16).cast(DataType::FP32) + input("x")}}), (Pairs{{"x", "y"}}));
    const Expression offsets = Expression::input("offsets", DataType::UINT32, DataType::UINT32);
    EXPECT_EQ(pairsOf({{"y", (input("l") + input("r")).withRaggedRuntimeExtent(offsets, 2, 8, 4)}}),
              (Pairs{{"l", "y"}, {"r", "y"}}));
}

// The refusals say where the walk stopped.
TEST(IdentityGradientPairs, RefusalsNameWhereThePathStops) {
    const auto refusals =
        identityGradientPathRefusals(Expression::outputs({{"y", input("r") * input("x")}}).physicalOutputs());
    ASSERT_TRUE(refusals.contains({"r", "y"}));
    EXPECT_NE(refusals.at({"r", "y"}).find("MUL"), std::string::npos) << refusals.at({"r", "y"});
}

namespace {

std::vector<std::pair<std::string, std::string>> equalPairsOf(const std::vector<std::pair<std::string, Expression>>& outputs) {
    std::vector<std::pair<std::string, std::string>> pairs = equalGradientInputPairs(Expression::outputs(outputs).physicalOutputs());
    std::sort(pairs.begin(), pairs.end());
    return pairs;
}

}  // namespace

// Two operands of an add that a nonlinearity reads receive one gradient: the add's.
TEST(EqualGradientPairs, OperandsOfAnAddUnderANonlinearity) {
    EXPECT_EQ(equalPairsOf({{"y", (input("main") + input("shortcut")).relu()}}), (Pairs{{"main", "shortcut"}}));
    EXPECT_EQ(equalPairsOf({{"y", (input("a") + input("b")).max(input("c"))}}), (Pairs{{"a", "b"}}));
    // Through further adds and the left side of a subtraction, on either side.
    EXPECT_EQ(equalPairsOf({{"y", ((input("a") - input("x") * input("w")) + (input("b") + input("v") * input("u"))).relu()}}),
              (Pairs{{"a", "b"}}));
    // Three operands of one add chain: every pair.
    EXPECT_EQ(equalPairsOf({{"y", (input("a") + input("b") + input("c")).relu()}}), (Pairs{{"a", "b"}, {"a", "c"}, {"b", "c"}}));
    // The meeting node may be read more than once: both still receive its gradient.
    const Expression s = input("a") + input("b");
    EXPECT_EQ(equalPairsOf({{"y", s * s}}), (Pairs{{"a", "b"}}));
}

// A negated, scaled, reshaped or twice-read operand has a gradient of its own.
TEST(EqualGradientPairs, NotWhenAnOperandsGradientDiffers) {
    EXPECT_EQ(equalPairsOf({{"y", (input("a") - input("b")).relu()}}), Pairs{});
    EXPECT_EQ(equalPairsOf({{"y", (input("a") + input("b") * Expression::constantScalar(2.0)).relu()}}), Pairs{});
    EXPECT_EQ(equalPairsOf({{"y", (input("a").reshape({2, 3}) + input("b")).relu()}}), Pairs{});
    const Expression a = input("a");
    EXPECT_EQ(equalPairsOf({{"y", (a + input("b")).relu()}, {"z", a * input("w")}}), Pairs{});
    // Separate adds that meet only at a product: each add's operands pair, never across the product.
    EXPECT_EQ(equalPairsOf({{"y", (input("a") + input("x")) * (input("b") + input("z"))}}), (Pairs{{"a", "x"}, {"b", "z"}}));
}

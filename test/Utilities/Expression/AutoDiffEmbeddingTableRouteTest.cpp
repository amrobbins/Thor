// AutoDiff through EMBEDDING_LOOKUP to its table (log 65). The table's gradient is row-sparse, so AutoDiff builds no
// dense [vocabulary_size, embedding_dim] tensor for it: buildBackwardOutputsWithEmbeddingTableGradientRoutes() reports
// the route to Thor's embedding backward (the lookup's indices and the lookup output's gradient), and every other entry
// point refuses the table by name. Before, the VJP dispatch threw "encountered unknown ExprOp" for any lookup that had
// a gradient.

#include "Utilities/Expression/AutoDiff.h"
#include "test/Utilities/Expression/AutoDiffTestSupport.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/Expression.h"

#include "gtest/gtest.h"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

namespace {

using Dims = std::unordered_map<std::string, std::vector<uint64_t>>;
using Names = std::unordered_map<std::string, std::string>;
using DTypes = std::unordered_map<std::string, DataType>;

// The forward's dtypes: FP32, and UINT32 for the index inputs (those whose name starts with "indices").
PhysicalOutputs resolved(PhysicalOutputs forward) {
    std::vector<DataType> dtypes(forward.expr->numInputs(), DataType::FP32);
    for (const NamedInput& input : forward.expr->inputs) {
        if (input.name.rfind("indices", 0) == 0) {
            dtypes.at(input.slot) = DataType::UINT32;
        }
    }
    resolveOutputsDTypesInPlace(forward, dtypes);
    return forward;
}

Expression fp32Input(const std::string& name) { return Expression::input(name, DataType::FP32, DataType::FP32); }

// The backward of a forward whose one output "y" has the upstream gradient "dy", taking the table gradient routes.
BackwardBuildResult routedBackward(const PhysicalOutputs& forward, const std::vector<std::string>& wrt, const Dims& dims) {
    return buildBackwardOutputsWithEmbeddingTableGradientRoutes(
        forward, wrt, Names{{"y", "dy"}}, DTypes{{"y", DataType::FP32}}, dims, GradientAccumulationTargets{});
}

bool hasOutput(const PhysicalOutputs& outputs, const std::string& name) {
    for (const NamedOutput& output : outputs.outputs) {
        if (output.name == name) return true;
    }
    return false;
}

std::string routedBackwardError(const PhysicalOutputs& forward, const std::vector<std::string>& wrt, const Dims& dims) {
    try {
        (void)routedBackward(forward, wrt, dims);
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return "";
}

// indices [4] into a [10, 8] table, so the lookup's output is [4, 8].
const Dims kLookupDims = {{"indices", {4}}, {"weights", {10, 8}}};
const Dims kLookupAndXDims = {{"indices", {4}}, {"weights", {10, 8}}, {"x", {4, 8}}};

}  // namespace

// y = lookup(indices, weights): the lookup output's gradient is the upstream gradient itself, so the route names that
// backward input and the backward has no output for the table.
TEST(AutoDiffEmbeddingTableRoute, ALookupThatIsTheOutputRoutesTheUpstreamGradient) {
    const Expression lookup = Expression::embeddingLookup(Expression::input("indices"), fp32Input("weights"));
    const PhysicalOutputs forward = resolved(Expression::outputs({{"y", lookup}}).physicalOutputs());

    const BackwardBuildResult backward = routedBackward(forward, {"weights"}, kLookupDims);
    ASSERT_EQ(backward.embedding_table_gradient_routes.size(), 1u);
    const EmbeddingTableGradientRoute& route = backward.embedding_table_gradient_routes.front();
    EXPECT_EQ(route.table_input_name, "weights");
    EXPECT_EQ(route.indices_input_name, "indices");
    EXPECT_EQ(route.lookup_grad_name, "dy");
    EXPECT_TRUE(route.lookup_grad_is_backward_input);
    EXPECT_FALSE(route.padding_index.has_value());
    EXPECT_FALSE(hasOutput(backward.outputs, "weights_grad"));
    EXPECT_TRUE(backward.outputs.outputs.empty());
}

// y = lookup(indices, weights) * x: the lookup output's gradient, dy * x, is computed, so it is one more backward
// output, beside x's own gradient. The route carries the lookup's padding index.
TEST(AutoDiffEmbeddingTableRoute, AComputedLookupGradientIsABackwardOutput) {
    const Expression lookup = Expression::embeddingLookup(Expression::input("indices"), fp32Input("weights"), uint64_t{3});
    const PhysicalOutputs forward = resolved(Expression::outputs({{"y", lookup * fp32Input("x")}}).physicalOutputs());

    const BackwardBuildResult backward = routedBackward(forward, {"weights", "x"}, kLookupAndXDims);
    ASSERT_EQ(backward.embedding_table_gradient_routes.size(), 1u);
    const EmbeddingTableGradientRoute& route = backward.embedding_table_gradient_routes.front();
    EXPECT_EQ(route.table_input_name, "weights");
    EXPECT_EQ(route.indices_input_name, "indices");
    EXPECT_EQ(route.lookup_grad_name, "weights_lookup_grad");
    EXPECT_FALSE(route.lookup_grad_is_backward_input);
    EXPECT_EQ(route.padding_index, std::optional<uint64_t>{3});
    EXPECT_TRUE(hasOutput(backward.outputs, "weights_lookup_grad"));
    // Stored in the lookup output's dtype, so a caller can allocate it.
    for (const NamedOutput& output : backward.outputs.outputs) {
        if (output.name == "weights_lookup_grad") {
            EXPECT_EQ(output.materialization.storage_dtype, std::optional<DataType>{DataType::FP32});
        }
    }
    EXPECT_TRUE(hasOutput(backward.outputs, "x_grad"));
    EXPECT_FALSE(hasOutput(backward.outputs, "weights_grad"));
}

// A lookup whose table isn't asked for has no gradient to give: only x's gradient is built. The dispatch threw
// "encountered unknown ExprOp" here before, the lookup being the forward output.
TEST(AutoDiffEmbeddingTableRoute, ALookupWhoseTableIsNotRequestedGetsNoGradient) {
    const Expression lookup = Expression::embeddingLookup(Expression::input("indices"), fp32Input("weights"));
    const PhysicalOutputs forward =
        resolved(Expression::outputs({{"y", lookup}, {"z", fp32Input("x") * Expression::constantScalar(2.0)}}).physicalOutputs());

    const PhysicalOutputs backward =
        buildSelfContainedBackwardOutputs(forward, {"x"}, Names{{"y", "dy"}, {"z", "dz"}}, std::optional<Dims>{kLookupAndXDims});
    EXPECT_TRUE(hasOutput(backward, "x_grad"));
    EXPECT_EQ(backward.outputs.size(), 1u);
}

// An entry point that takes no route refuses the table by name.
TEST(AutoDiffEmbeddingTableRoute, WithoutTheRouteTheTableIsRefusedByName) {
    const Expression lookup = Expression::embeddingLookup(Expression::input("indices"), fp32Input("weights"));
    const PhysicalOutputs forward = resolved(Expression::outputs({{"y", lookup}}).physicalOutputs());
    try {
        (void)buildSelfContainedBackwardOutputs(forward, {"weights"}, std::optional<std::string>{"dy"}, kLookupDims);
        FAIL() << "a dense table gradient should be refused";
    } catch (const std::runtime_error& e) {
        const std::string error = e.what();
        EXPECT_NE(error.find("does not build a dense gradient for an EMBEDDING_LOOKUP's table ('weights')"), std::string::npos) << error;
    }
}

// What the route does not cover yet is refused by name.
TEST(AutoDiffEmbeddingTableRoute, WhatTheRouteDoesNotCoverIsRefusedByName) {
    const Expression indices = Expression::input("indices");
    const Expression weights = fp32Input("weights");

    // The table is also read outside the lookup: its gradient there is dense.
    const PhysicalOutputs also_dense = resolved(
        Expression::outputs({{"y", Expression::embeddingLookup(indices, weights) + weights.reduce_sum({0})}}).physicalOutputs());
    EXPECT_NE(routedBackwardError(also_dense, {"weights"}, kLookupDims).find("also uses outside the lookup"), std::string::npos);

    // Two lookups of one table.
    const PhysicalOutputs twice = resolved(Expression::outputs({{"y",
                                                                 Expression::embeddingLookup(indices, weights) +
                                                                     Expression::embeddingLookup(Expression::input("indices2"), weights)}})
                                               .physicalOutputs());
    const Dims twice_dims = {{"indices", {4}}, {"indices2", {4}}, {"weights", {10, 8}}};
    EXPECT_NE(routedBackwardError(twice, {"weights"}, twice_dims).find("more than one EMBEDDING_LOOKUP reads"), std::string::npos);

    // A table the expression computes.
    const PhysicalOutputs computed_table = resolved(
        Expression::outputs({{"y", Expression::embeddingLookup(indices, weights * Expression::constantScalar(2.0))}}).physicalOutputs());
    EXPECT_NE(routedBackwardError(computed_table, {"weights"}, kLookupDims).find("whose table is computed by the expression"),
              std::string::npos);
}

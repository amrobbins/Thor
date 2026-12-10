#include "Utilities/Expression/AutoDiff.h"
#include "Utilities/Expression/CudaSourceEmitter.h"
#include "Utilities/Expression/EquationCompiler.h"

#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/RaggedExpression.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

TEST(EquationCompiler, MatmulExplicitTf32ComputeSurvivesStageSplitAndCompile) {
    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto w = Expression::input("w", DataType::FP32, DataType::FP32);
    auto y = Expression::matmul(x, w, false, false, DataType::TF32, DataType::FP32);

    auto physical = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::FP32, DataType::FP32});

    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);
    ASSERT_EQ(stages.size(), 1);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::Matmul);

    auto compiled = EquationCompiler::compileMatmul(stages[0].expr, stages[0].outputs);
    ASSERT_NE(compiled, nullptr);
    EXPECT_EQ(compiled->lhs_dtype, DataType::FP32);
    EXPECT_EQ(compiled->rhs_dtype, DataType::FP32);
    EXPECT_EQ(compiled->aux_dtype, DataType::FP32);
    EXPECT_EQ(compiled->output_dtype, DataType::FP32);
    EXPECT_EQ(compiled->compute_dtype, DataType::TF32);
}

TEST(EquationCompiler, MatmulRejectsImplicitMixedOperandDtypeFallback) {
    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto w = Expression::input("w", DataType::BF16, DataType::BF16);
    auto y = Expression::matmul(x, w, false, false, DataType::BF16, DataType::FP32);

    auto physical = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::FP32, DataType::BF16});

    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);
    ASSERT_EQ(stages.size(), 1);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::Matmul);

    EXPECT_THROW((void)EquationCompiler::compileMatmul(stages[0].expr, stages[0].outputs), std::runtime_error);
}

TEST(EquationCompiler, SharedInputsBecomeOneFusedStage) {
    auto x = Expression::input("x");
    auto y = Expression::input("y");

    auto outs = Expression::outputs({
        {"sum", x + y},
        {"prod", x * y},
    });

    auto stages = EquationCompiler::splitAtReductionBoundaries(outs.physicalOutputs());

    ASSERT_EQ(stages.size(), 1);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    ASSERT_EQ(stages[0].outputs.size(), 2);
}

TEST(EquationCompiler, DisjointInputsStaySeparateStages) {
    auto a = Expression::input("a");
    auto b = Expression::input("b");
    auto x = Expression::input("x");
    auto y = Expression::input("y");

    auto outs = Expression::outputs({
        {"left", a + b},
        {"right", x * y},
    });

    auto stages = EquationCompiler::splitAtReductionBoundaries(outs.physicalOutputs());

    ASSERT_EQ(stages.size(), 2);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    ASSERT_EQ(stages[1].kind, PhysicalExecutionStage::Kind::FusedKernel);
}

TEST(EquationCompiler, TransitiveSharedInputsBecomeOneFusedStage) {
    auto x = Expression::input("x");
    auto y = Expression::input("y");
    auto z = Expression::input("z");

    auto outs = Expression::outputs({
        {"xy", x + y},
        {"xz", x * z},
        {"y_shift", y - 1.0},
    });

    auto stages = EquationCompiler::splitAtReductionBoundaries(outs.physicalOutputs());

    ASSERT_EQ(stages.size(), 1);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    ASSERT_EQ(stages[0].outputs.size(), 3);
}

TEST(EquationCompiler, OutputStorageContractMatchingDTypeAddsNoCompilerLocalCast) {
    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto y = x.tanh();
    auto physical = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::FP32});
    physical.outputs[0].materialization.storage_dtype = DataType::FP32;

    const std::string before = canonicalize(physical);
    const size_t original_node_count = physical.expr->nodes.size();
    const auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    size_t cast_count = 0;
    for (const PhysicalExecutionStage& stage : stages) {
        for (const ExprNode& node : stage.expr.nodes) {
            if (node.op == ExprOp::CAST) ++cast_count;
        }
    }
    EXPECT_EQ(cast_count, 0u);
    EXPECT_EQ(physical.expr->nodes.size(), original_node_count);
    EXPECT_EQ(canonicalize(physical), before);
}

TEST(EquationCompiler, OutputStorageContractMismatchAddsCompilerLocalCastWithoutMutatingExpression) {
    auto x = Expression::input("x", DataType::BF16, DataType::BF16);
    auto y = x.tanh();
    auto physical = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::BF16});
    physical.outputs[0].materialization.storage_dtype = DataType::FP32;

    const std::string before = canonicalize(physical);
    const size_t original_node_count = physical.expr->nodes.size();

    auto count_casts = [](const std::vector<PhysicalExecutionStage>& stages) {
        size_t count = 0;
        for (const PhysicalExecutionStage& stage : stages) {
            for (const ExprNode& node : stage.expr.nodes) {
                if (node.op == ExprOp::CAST) ++count;
            }
        }
        return count;
    };

    const auto first_stages = EquationCompiler::splitAtReductionBoundaries(physical);
    EXPECT_EQ(count_casts(first_stages), 1u);
    EXPECT_EQ(physical.expr->nodes.size(), original_node_count);
    EXPECT_EQ(canonicalize(physical), before);

    const auto second_stages = EquationCompiler::splitAtReductionBoundaries(physical);
    EXPECT_EQ(count_casts(second_stages), 1u);
    EXPECT_EQ(physical.expr->nodes.size(), original_node_count);
    EXPECT_EQ(canonicalize(physical), before);
}

TEST(EquationCompiler, OutputStorageContractFollowsBackingStorageDTypeThroughAlias) {
    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto y = x.reshape({4});
    auto physical = Expression::outputs({{"y", y}}).physicalOutputs();

    // The graph exposes FP32 logically, but the runtime tensor backing x is BF16.
    // M3 must inspect physical storage through the alias instead of concluding
    // that y is already materialized as FP32 from output_dtype alone.
    resolveOutputsDTypesInPlace(physical, {DataType::BF16});
    ASSERT_TRUE(physical.expr->nodes.at(physical.outputs[0].node_idx).output_dtype.has_value());
    ASSERT_EQ(physical.expr->nodes.at(physical.outputs[0].node_idx).output_dtype.value(), DataType::FP32);
    physical.outputs[0].materialization.storage_dtype = DataType::FP32;

    const auto stages = EquationCompiler::splitAtReductionBoundaries(physical);
    size_t cast_count = 0;
    for (const PhysicalExecutionStage& stage : stages) {
        for (const ExprNode& node : stage.expr.nodes) {
            if (node.op == ExprOp::CAST) ++cast_count;
        }
    }
    EXPECT_EQ(cast_count, 1u);
}

TEST(AutoDiff, TerminalDTypeMaterializationUsesCompilerLocalCastInsteadOfZeroAdd) {
    const Expression x = Expression::input("x", DataType::BF16, DataType::BF16);
    const Expression scale = Expression::input("scale", DataType::FP32, DataType::FP32);
    const Expression y = x * scale;

    PhysicalOutputs forward = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(forward, {DataType::BF16, DataType::FP32});

    PhysicalOutputs backward = buildBackwardOutputs(
        forward,
        {"x"},
        std::unordered_map<std::string, std::string>{{"y", "dy"}},
        std::unordered_map<std::string, DataType>{{"y", DataType::FP32}},
        std::unordered_map<std::string, std::vector<uint64_t>>{
            {"x", {2, 3}},
            {"scale", {2, 3}},
        });

    ASSERT_EQ(backward.outputs.size(), 1u);
    const NamedOutput& x_grad = backward.outputs.front();
    ASSERT_EQ(x_grad.name, "x_grad");
    ASSERT_TRUE(x_grad.materialization.storage_dtype.has_value());
    EXPECT_EQ(x_grad.materialization.storage_dtype.value(), DataType::BF16);
    ASSERT_LT(x_grad.node_idx, backward.expr->nodes.size());

    // The mathematical derivative is dy * scale.  Storage conversion belongs to
    // output lowering, so AutoDiff must not append ADD(raw_grad, FILL(0)).
    const ExprNode& terminal = backward.expr->nodes.at(x_grad.node_idx);
    EXPECT_EQ(terminal.op, ExprOp::MUL);
    for (const ExprNode& node : backward.expr->nodes) {
        EXPECT_NE(node.op, ExprOp::FILL);
    }

    std::vector<DataType> backward_input_dtypes(backward.expr->inputs.size(), DataType::FP32);
    for (const NamedInput& input : backward.expr->inputs) {
        if (input.name == "x") {
            backward_input_dtypes.at(input.slot) = DataType::BF16;
        } else if (input.name == "scale" || input.name == "dy") {
            backward_input_dtypes.at(input.slot) = DataType::FP32;
        } else {
            FAIL() << "Unexpected M4 backward input: " << input.name;
        }
    }
    resolveOutputsDTypesInPlace(backward, backward_input_dtypes);
    ASSERT_TRUE(backward.expr->nodes.at(x_grad.node_idx).output_dtype.has_value());
    EXPECT_EQ(backward.expr->nodes.at(x_grad.node_idx).output_dtype.value(), DataType::FP32);

    const auto stages = EquationCompiler::splitAtReductionBoundaries(backward);
    size_t cast_count = 0;
    for (const PhysicalExecutionStage& stage : stages) {
        for (const ExprNode& node : stage.expr.nodes) {
            if (node.op == ExprOp::CAST) {
                ++cast_count;
                ASSERT_TRUE(node.output_dtype.has_value());
                EXPECT_EQ(node.output_dtype.value(), DataType::BF16);
            }
        }
    }
    EXPECT_EQ(cast_count, 1u);

    // Planning is compile-local: the persistent backward graph remains pure math.
    ASSERT_EQ(backward.expr->nodes.at(x_grad.node_idx).op, ExprOp::MUL);
    for (const ExprNode& node : backward.expr->nodes) {
        EXPECT_NE(node.op, ExprOp::CAST);
    }
}

TEST(AutoDiff, MatchingTerminalDTypeNeedsNeitherZeroAddNorCompilerLocalCast) {
    const Expression x = Expression::input("x", DataType::BF16, DataType::BF16);
    const Expression scale = Expression::input("scale", DataType::BF16, DataType::BF16);
    const Expression y = x * scale;

    PhysicalOutputs forward = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(forward, {DataType::BF16, DataType::BF16});

    PhysicalOutputs backward = buildBackwardOutputs(
        forward,
        {"x"},
        std::unordered_map<std::string, std::string>{{"y", "dy"}},
        std::unordered_map<std::string, DataType>{{"y", DataType::BF16}},
        std::unordered_map<std::string, std::vector<uint64_t>>{
            {"x", {2, 3}},
            {"scale", {2, 3}},
        });

    ASSERT_EQ(backward.outputs.size(), 1u);
    const NamedOutput& x_grad = backward.outputs.front();
    ASSERT_LT(x_grad.node_idx, backward.expr->nodes.size());
    EXPECT_EQ(backward.expr->nodes.at(x_grad.node_idx).op, ExprOp::MUL);
    ASSERT_TRUE(x_grad.materialization.storage_dtype.has_value());
    EXPECT_EQ(x_grad.materialization.storage_dtype.value(), DataType::BF16);

    std::vector<DataType> backward_input_dtypes(backward.expr->inputs.size(), DataType::BF16);
    resolveOutputsDTypesInPlace(backward, backward_input_dtypes);

    const auto stages = EquationCompiler::splitAtReductionBoundaries(backward);
    size_t cast_count = 0;
    for (const PhysicalExecutionStage& stage : stages) {
        for (const ExprNode& node : stage.expr.nodes) {
            if (node.op == ExprOp::CAST) ++cast_count;
        }
    }
    EXPECT_EQ(cast_count, 0u);

    for (const ExprNode& node : backward.expr->nodes) {
        EXPECT_NE(node.op, ExprOp::FILL);
        EXPECT_NE(node.op, ExprOp::CAST);
    }
}

TEST(AutoDiff, DuplicateNamedGradientsShareMathematicalNodeAndRequestDistinctStorage) {
    const Expression lhs = Expression::input("lhs", DataType::FP32, DataType::FP32);
    const Expression rhs = Expression::input("rhs", DataType::FP32, DataType::FP32);
    const Expression y = lhs + rhs;

    PhysicalOutputs forward = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(forward, {DataType::FP32, DataType::FP32});

    PhysicalOutputs backward = buildBackwardOutputs(
        forward,
        {"lhs", "rhs"},
        std::optional<std::string>{"dy"},
        std::unordered_map<std::string, std::vector<uint64_t>>{
            {"lhs", {4}},
            {"rhs", {4}},
        });

    ASSERT_EQ(backward.outputs.size(), 2u);
    const NamedOutput& lhs_grad = backward.outputs[0];
    const NamedOutput& rhs_grad = backward.outputs[1];
    EXPECT_EQ(lhs_grad.name, "lhs_grad");
    EXPECT_EQ(rhs_grad.name, "rhs_grad");

    // d(lhs + rhs)/d lhs and d(lhs + rhs)/d rhs are exactly the same upstream
    // value. M6 must keep that mathematical sharing instead of manufacturing a
    // WHERE(g, g) node merely to obtain another terminal node id.
    EXPECT_EQ(lhs_grad.node_idx, rhs_grad.node_idx);
    EXPECT_FALSE(lhs_grad.materialization.require_distinct_storage);
    EXPECT_TRUE(rhs_grad.materialization.require_distinct_storage);
    ASSERT_TRUE(lhs_grad.materialization.storage_dtype.has_value());
    ASSERT_TRUE(rhs_grad.materialization.storage_dtype.has_value());
    EXPECT_EQ(lhs_grad.materialization.storage_dtype.value(), DataType::FP32);
    EXPECT_EQ(rhs_grad.materialization.storage_dtype.value(), DataType::FP32);

    for (const ExprNode& node : backward.expr->nodes) {
        EXPECT_NE(node.op, ExprOp::WHERE);
        EXPECT_NE(node.op, ExprOp::EQUAL);
    }
}

TEST(AutoDiff, ConditionalDuplicateGradientOwnershipIsPromotedAcrossBranches) {
    const Expression lhs = Expression::input("lhs", DataType::FP32, DataType::FP32);
    const Expression rhs = Expression::input("rhs", DataType::FP32, DataType::FP32);
    const Expression predicate_value = Expression::input("predicate_value", DataType::FP32, DataType::FP32);

    Outputs forward = Outputs::conditional(
        predicate_value.greaterThan(Expression::constantScalar(0.0)),
        Expression::outputs({{"y", lhs + rhs}}),
        Expression::outputs({{"y", lhs * rhs}}));

    BackwardBuildResult backward_build = buildBackwardOutputsWithForwardValueRequirements(
        forward.physicalOutputs(),
        {"lhs", "rhs"},
        std::optional<std::string>{"dy"},
        std::unordered_map<std::string, std::vector<uint64_t>>{
            {"lhs", {4}},
            {"rhs", {4}},
            {"predicate_value", {1}},
        });
    PhysicalOutputs& backward = backward_build.outputs;
    ASSERT_EQ(backward_build.forward_value_requirements.size(), 1u);
    EXPECT_EQ(backward_build.forward_value_requirements[0].kind, ForwardValueRequirementKind::ConditionalPredicate);
    EXPECT_TRUE(backward_build.forward_value_requirements[0].conditional_branch_path.empty());

    ASSERT_TRUE(backward.isConditional());
    ASSERT_NE(backward.conditional, nullptr);
    ASSERT_EQ(backward.outputs.size(), 2u);
    ASSERT_EQ(backward.conditional->then_branch.outputs.size(), 2u);
    ASSERT_EQ(backward.conditional->else_branch.outputs.size(), 2u);

    // Only the add branch has a duplicated raw gradient, but the public output
    // ownership contract must be stable regardless of which branch executes.
    EXPECT_FALSE(backward.outputs[0].materialization.require_distinct_storage);
    EXPECT_TRUE(backward.outputs[1].materialization.require_distinct_storage);
    EXPECT_FALSE(backward.conditional->then_branch.outputs[0].materialization.require_distinct_storage);
    EXPECT_TRUE(backward.conditional->then_branch.outputs[1].materialization.require_distinct_storage);
    EXPECT_FALSE(backward.conditional->else_branch.outputs[0].materialization.require_distinct_storage);
    EXPECT_TRUE(backward.conditional->else_branch.outputs[1].materialization.require_distinct_storage);

    const PhysicalOutputs& then_backward = backward.conditional->then_branch;
    EXPECT_EQ(then_backward.outputs[0].node_idx, then_backward.outputs[1].node_idx);
    for (const ExprNode& node : then_backward.expr->nodes) {
        EXPECT_NE(node.op, ExprOp::WHERE);
        EXPECT_NE(node.op, ExprOp::EQUAL);
    }
}

TEST(AutoDiff, MaterializationPolicyKeepsPhysicalRequirementsOutOfMathematicalGraph) {
    const Expression lhs = Expression::input("lhs", DataType::BF16, DataType::BF16);
    const Expression rhs = Expression::input("rhs", DataType::BF16, DataType::BF16);
    const Expression scale = Expression::input("scale", DataType::FP32, DataType::FP32);
    const Expression y = (lhs + rhs) * scale;

    PhysicalOutputs forward = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(forward, {DataType::BF16, DataType::BF16, DataType::FP32});

    PhysicalOutputs backward = buildBackwardOutputs(
        forward,
        {"lhs", "rhs"},
        std::optional<std::string>{"dy"},
        std::unordered_map<std::string, std::vector<uint64_t>>{
            {"lhs", {4}},
            {"rhs", {4}},
            {"scale", {4}},
        });

    ASSERT_EQ(backward.outputs.size(), 2u);
    const NamedOutput& lhs_grad = backward.outputs[0];
    const NamedOutput& rhs_grad = backward.outputs[1];

    // The two gradients are the same FP32 mathematical value (dy * scale), but
    // their public storage contract is BF16 and the second output requires its
    // own allocation. None of those physical facts may create algebraic nodes.
    EXPECT_EQ(lhs_grad.node_idx, rhs_grad.node_idx);
    ASSERT_TRUE(lhs_grad.materialization.storage_dtype.has_value());
    ASSERT_TRUE(rhs_grad.materialization.storage_dtype.has_value());
    EXPECT_EQ(lhs_grad.materialization.storage_dtype.value(), DataType::BF16);
    EXPECT_EQ(rhs_grad.materialization.storage_dtype.value(), DataType::BF16);
    EXPECT_FALSE(lhs_grad.materialization.require_distinct_storage);
    EXPECT_TRUE(rhs_grad.materialization.require_distinct_storage);
    ASSERT_LT(lhs_grad.node_idx, backward.expr->nodes.size());
    EXPECT_EQ(backward.expr->nodes.at(lhs_grad.node_idx).op, ExprOp::MUL);

    for (const ExprNode& node : backward.expr->nodes) {
        EXPECT_NE(node.op, ExprOp::FILL) << "output dtype coercion must not reappear as grad + fill(0)";
        EXPECT_NE(node.op, ExprOp::WHERE) << "output ownership must not reappear as where(cond, grad, grad)";
        EXPECT_NE(node.op, ExprOp::EQUAL) << "output ownership must not manufacture a fake equality predicate";
    }

    std::vector<DataType> backward_input_dtypes(backward.expr->inputs.size(), DataType::FP32);
    for (const NamedInput& input : backward.expr->inputs) {
        if (input.name == "lhs" || input.name == "rhs") {
            backward_input_dtypes.at(input.slot) = DataType::BF16;
        } else if (input.name == "scale" || input.name == "dy") {
            backward_input_dtypes.at(input.slot) = DataType::FP32;
        } else {
            FAIL() << "Unexpected M7 backward input: " << input.name;
        }
    }
    resolveOutputsDTypesInPlace(backward, backward_input_dtypes);

    // M3 lowers the shared storage requirement once, compiler-locally. Both
    // named outputs can reference that physical CAST while M5 handles distinct
    // returned storage during stamping.
    const auto stages = EquationCompiler::splitAtReductionBoundaries(backward);
    size_t cast_count = 0;
    for (const PhysicalExecutionStage& stage : stages) {
        for (const ExprNode& node : stage.expr.nodes) {
            if (node.op == ExprOp::CAST) {
                ++cast_count;
                ASSERT_TRUE(node.output_dtype.has_value());
                EXPECT_EQ(node.output_dtype.value(), DataType::BF16);
            }
        }
    }
    EXPECT_EQ(cast_count, 1u);

    // Planning must not contaminate the persistent mathematical DAG.
    EXPECT_EQ(backward.expr->nodes.at(lhs_grad.node_idx).op, ExprOp::MUL);
    for (const ExprNode& node : backward.expr->nodes) {
        EXPECT_NE(node.op, ExprOp::CAST);
    }
}

TEST(AutoDiff, MaterializationPolicyPreservesLegitimateZeroGradient) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression z = Expression::input("z", DataType::FP32, DataType::FP32);
    PhysicalOutputs forward = Expression::outputs({
        {"uses_x", x * Expression::constantScalar(2.0)},
        {"seeded", z},
    }).physicalOutputs();
    resolveOutputsDTypesInPlace(forward, {DataType::FP32, DataType::FP32});

    // A partial explicit upstream map intentionally supplies no gradient for the
    // output that depends on x. The requested dOutput/dx therefore has no
    // contribution at all, and an explicit zero is the mathematical value.
    PhysicalOutputs backward = buildBackwardOutputs(
        forward,
        {"x"},
        std::unordered_map<std::string, std::string>{{"seeded", "dseeded"}},
        std::unordered_map<std::string, std::vector<uint64_t>>{
            {"x", {4}},
            {"z", {4}},
        });

    ASSERT_EQ(backward.outputs.size(), 1u);
    const NamedOutput& x_grad = backward.outputs.front();
    ASSERT_LT(x_grad.node_idx, backward.expr->nodes.size());
    const ExprNode& zero = backward.expr->nodes.at(x_grad.node_idx);
    EXPECT_EQ(zero.op, ExprOp::FILL);
    EXPECT_DOUBLE_EQ(zero.scalar_fp, 0.0);
    EXPECT_EQ(zero.fill_dims, std::vector<uint64_t>({4}));
    ASSERT_TRUE(x_grad.materialization.storage_dtype.has_value());
    EXPECT_EQ(x_grad.materialization.storage_dtype.value(), DataType::FP32);
    EXPECT_FALSE(x_grad.materialization.require_distinct_storage);
}

TEST(EquationCompiler, DeferredTerminalProducerIsMaterializedBeforeExactNodeMatmulConsumer) {
    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto w = Expression::input("w", DataType::FP32, DataType::FP32);
    auto trunk = x + Expression::constantScalar(1.0);
    auto y = Expression::matmul(trunk, w, false, false, DataType::FP32, DataType::FP32);

    // Start from one physical graph and expose the matmul's exact lhs node as
    // an earlier named output.  AutoDiff produces multi-output backward graphs
    // with this topology: one requested gradient can be a fusable terminal
    // value while a later requested gradient consumes that same node through a
    // stage-boundary operation.
    auto physical = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::FP32, DataType::FP32});

    ASSERT_EQ(physical.outputs.size(), 1U);
    const uint32_t matmul_idx = physical.outputs.front().node_idx;
    ASSERT_LT(matmul_idx, physical.expr->nodes.size());
    ASSERT_EQ(physical.expr->nodes[matmul_idx].op, ExprOp::MATMUL);
    const uint32_t trunk_idx = physical.expr->nodes[matmul_idx].lhs;
    ASSERT_LT(trunk_idx, physical.expr->nodes.size());
    ASSERT_EQ(physical.expr->nodes[trunk_idx].op, ExprOp::ADD);

    physical.outputs.insert(physical.outputs.begin(), NamedOutput{"trunk", trunk_idx});

    const auto stages = EquationCompiler::splitAtReductionBoundaries(physical);
    ASSERT_EQ(stages.size(), 2U);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    ASSERT_EQ(stages[1].kind, PhysicalExecutionStage::Kind::Matmul);
    ASSERT_FALSE(stages[0].outputs.empty());
    ASSERT_FALSE(stages[1].input_value_ids.empty());

    const uint32_t trunk_value_id = stages[0].outputs.front().value_id;
    EXPECT_EQ(stages[1].input_value_ids.front(), trunk_value_id);
}

TEST(EquationCompiler, DirectInputTerminalOutputReusesRootValueBeforeReductionConsumer) {
    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto sum = x.reduce_sum({0}, {});

    // A direct input is both a requested terminal output and the input to a
    // later reduction.  The passthrough output must reuse the already-available
    // root input value rather than allocating a deferred copy value that would
    // shadow the reduction dependency.
    auto physical = Expression::outputs({
        {"passthrough", x},
        {"sum", sum},
    }).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::FP32});

    const auto stages = EquationCompiler::splitAtReductionBoundaries(physical);
    ASSERT_EQ(stages.size(), 1U);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::Reduction);
    ASSERT_EQ(stages[0].input_value_ids.size(), 1U);
    EXPECT_EQ(stages[0].input_value_ids.front(), 0U);
}

TEST(EquationCompiler, PromotedDirectInputTerminalOutputStillMaterializesBeforeReductionConsumer) {
    auto x = Expression::input("x", DataType::BF16, DataType::FP32);
    auto sum = x.reduce_sum({0}, {});

    auto physical = Expression::outputs({
        {"passthrough", x},
        {"sum", sum},
    }).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::BF16});

    const auto stages = EquationCompiler::splitAtReductionBoundaries(physical);
    ASSERT_EQ(stages.size(), 2U);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    ASSERT_EQ(stages[1].kind, PhysicalExecutionStage::Kind::Reduction);
    ASSERT_EQ(stages[0].outputs.size(), 1U);
    ASSERT_EQ(stages[1].input_value_ids.size(), 1U);
    EXPECT_EQ(stages[1].input_value_ids.front(), stages[0].outputs.front().value_id);
}

TEST(EquationCompiler, BroadcastAddBackwardPassthroughSeedDoesNotShadowBiasReduction) {
    auto temporal_scores = Expression::input("temporal_scores", DataType::FP32, DataType::FP32);
    auto series_level_bias = Expression::input("series_level_bias", DataType::FP32, DataType::FP32);
    auto y = temporal_scores + series_level_bias.unsqueeze({1});

    auto forward = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(forward, {DataType::FP32, DataType::FP32});

    // This matches the ProductTransformerForecaster broadcast-add CustomLayer.
    // dY passes through unchanged to temporal_scores_grad while the same dY is
    // reduced over the forecast axis to produce series_level_bias_grad.
    auto backward = buildBackwardOutputs(
        forward,
        {"temporal_scores", "series_level_bias"},
        std::optional<std::string>{"dy"},
        std::unordered_map<std::string, std::vector<uint64_t>>{
            {"temporal_scores", {2, 100, 1}},
            {"series_level_bias", {2, 1}},
        });
    resolveOutputsDTypesInPlace(backward, std::vector<DataType>(backward.expr->inputs.size(), DataType::FP32));

    const auto stages = EquationCompiler::splitAtReductionBoundaries(backward);
    ASSERT_FALSE(stages.empty());
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::Reduction);
    ASSERT_EQ(stages[0].input_value_ids.size(), 1U);

    uint32_t dy_slot = UINT32_MAX;
    for (const NamedInput& input : backward.expr->inputs) {
        if (input.name == "dy") {
            dy_slot = input.slot;
            break;
        }
    }
    ASSERT_NE(dy_slot, UINT32_MAX);

    // The reduction must consume the already-present upstream seed slot, never
    // a newly allocated deferred value id that merely copies that same input.
    EXPECT_EQ(stages[0].input_value_ids.front(), dy_slot);
}

TEST(EquationCompiler, LowPrecisionBroadcastBackwardReducesDirectlyIntoRequestedGradientDtype) {
    auto temporal_scores = Expression::input("temporal_scores", DataType::BF16, DataType::BF16);
    auto series_level_bias = Expression::input("series_level_bias", DataType::BF16, DataType::BF16);
    auto y = temporal_scores + series_level_bias.unsqueeze({1});

    auto forward = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(forward, {DataType::BF16, DataType::BF16});

    auto backward = buildBackwardOutputs(
        forward,
        {"temporal_scores", "series_level_bias"},
        std::optional<std::string>{"dy"},
        std::unordered_map<std::string, std::vector<uint64_t>>{
            {"temporal_scores", {2, 100, 64}},
            {"series_level_bias", {2, 64}},
        });
    resolveOutputsDTypesInPlace(backward, std::vector<DataType>(backward.expr->inputs.size(), DataType::BF16));

    const auto stages = EquationCompiler::splitAtReductionBoundaries(backward);
    ASSERT_FALSE(stages.empty());

    const PhysicalExecutionStage* reduction_stage = nullptr;
    for (const auto& stage : stages) {
        if (stage.kind == PhysicalExecutionStage::Kind::Reduction) {
            reduction_stage = &stage;
            break;
        }
    }
    ASSERT_NE(reduction_stage, nullptr);

    auto compiled = EquationCompiler::compileReduction(reduction_stage->expr);
    ASSERT_NE(compiled, nullptr);
    EXPECT_EQ(compiled->input_dtype, DataType::BF16);
    EXPECT_EQ(compiled->compute_dtype, DataType::FP32);
    EXPECT_EQ(compiled->output_dtype, DataType::BF16);

    const NamedOutput* bias_grad_output = nullptr;
    for (const NamedOutput& output : backward.outputs) {
        if (output.name == "series_level_bias_grad") {
            bias_grad_output = &output;
            break;
        }
    }
    ASSERT_NE(bias_grad_output, nullptr);
    const ExprNode& bias_grad_terminal = backward.expr->nodes.at(bias_grad_output->node_idx);
    EXPECT_EQ(bias_grad_terminal.op, ExprOp::REDUCE_SUM);
    ASSERT_TRUE(bias_grad_terminal.output_dtype.has_value());
    EXPECT_EQ(bias_grad_terminal.output_dtype.value(), DataType::BF16);

    // The reduction itself must materialize the requested BF16 gradient. No
    // explicit post-reduction cast stage should be necessary.
    for (const auto& stage : stages) {
        if (stage.kind != PhysicalExecutionStage::Kind::FusedKernel) {
            continue;
        }
        for (const auto& node : stage.expr.nodes) {
            EXPECT_NE(node.op, ExprOp::CAST);
        }
    }
}

TEST(EquationCompiler, ReductionBoundaryStillSplitsStages) {
    auto x = Expression::input("x");
    auto y = Expression::input("y");

    auto trunk = x + y;
    auto outs = Expression::outputs({
        {"trunk", trunk},
        {"sum_last", trunk.reduce_sum({1}, {})},
    });

    auto physical = outs.physicalOutputs();
    resolveOutputsDTypesInPlace(physical,
                                {
                                    DataType::FP32,
                                    DataType::FP32,
                                });

    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    ASSERT_EQ(stages.size(), 2);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    ASSERT_EQ(stages[1].kind, PhysicalExecutionStage::Kind::Reduction);
}

TEST(EquationCompiler, ReductionBoundaryCommonSubexpressionDoesNotCreateExtraKernels) {
    auto x = Expression::input("x");
    auto y = Expression::input("y");

    auto trunk = x + y;
    auto outs = Expression::outputs({
        {"trunk", trunk},
        {"sum_last", (x + y).reduce_sum({1}, {})},
    });

    auto physical = outs.physicalOutputs();
    resolveOutputsDTypesInPlace(physical,
                                {
                                    DataType::FP32,
                                    DataType::FP32,
                                });

    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    ASSERT_EQ(stages.size(), 2);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    ASSERT_EQ(stages[1].kind, PhysicalExecutionStage::Kind::Reduction);

    // The two separately authored (x + y) roots remain different runtime values,
    // but common-input execution grouping keeps them in one fused launch. Stage-local
    // CSE is then free to represent the identical pure ADD implementation once.
    ASSERT_EQ(stages[0].outputs.size(), 2u);
    ASSERT_EQ(stages[1].input_value_ids.size(), 1u);

    const auto trunk_output = std::find_if(stages[0].outputs.begin(), stages[0].outputs.end(), [](const CompiledStageOutput& output) {
        return output.name == "trunk";
    });
    ASSERT_NE(trunk_output, stages[0].outputs.end());

    const uint32_t reduction_input_value_id = stages[1].input_value_ids.front();
    const auto reduction_source_output =
        std::find_if(stages[0].outputs.begin(), stages[0].outputs.end(), [&](const CompiledStageOutput& output) {
            return output.value_id == reduction_input_value_id;
        });
    ASSERT_NE(reduction_source_output, stages[0].outputs.end());
    EXPECT_NE(trunk_output->value_id, reduction_source_output->value_id)
        << "Distinct authored roots must not recover the old structural runtime-value aliasing.";
    EXPECT_EQ(trunk_output->local_node_idx, reduction_source_output->local_node_idx)
        << "Stage-local implementation CSE may share the identical pure ADD while runtime values stay distinct.";

    size_t add_count = 0;
    for (const ExprNode& node : stages[0].expr.nodes) {
        add_count += node.op == ExprOp::ADD ? 1u : 0u;
    }
    EXPECT_EQ(add_count, 1u);
}

TEST(EquationCompiler, RmsNormIsOwnBoundaryStageAndCompilesDescriptor) {

    auto x = Expression::input("x", DataType::FP16, DataType::FP16);
    auto scale = Expression::input("scale", DataType::FP32, DataType::FP32);
    auto y = Expression::rmsNorm(x, scale, 32, 1.0e-5, DataType::FP32, DataType::FP16);
    auto physical = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::FP16, DataType::FP32});

    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    ASSERT_EQ(stages.size(), 1);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::RmsNorm);
    ASSERT_EQ(stages[0].outputs.size(), 1);

    const ExprNode& node = stages[0].expr.nodes.at(stages[0].outputs[0].local_node_idx);
    EXPECT_EQ(node.op, ExprOp::RMSNORM);
    EXPECT_EQ(node.rms_norm_fused_activation, CudnnRmsNormFusedActivation::NONE);

    auto compiled = EquationCompiler::compileRmsNorm(stages[0].expr);
    ASSERT_NE(compiled, nullptr);
    EXPECT_EQ(compiled->normalized_feature_count, 32);
    EXPECT_EQ(compiled->input_dtype, DataType::FP16);
    EXPECT_EQ(compiled->scale_dtype, DataType::FP32);
    EXPECT_EQ(compiled->output_dtype, DataType::FP16);
    EXPECT_EQ(compiled->compute_dtype, DataType::FP32);
    EXPECT_EQ(compiled->fused_activation, CudnnRmsNormFusedActivation::NONE);
}

TEST(EquationCompiler, LayerNormIsOwnBoundaryStageAndCompilesDescriptor) {
    auto x = Expression::input("x", DataType::FP16, DataType::FP16);
    auto scale = Expression::input("scale", DataType::FP32, DataType::FP32);
    auto bias = Expression::input("bias", DataType::FP32, DataType::FP32);
    auto y = Expression::layerNorm(x, scale, bias, 32, 1.0e-5, DataType::FP32, DataType::FP16);
    auto physical = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::FP16, DataType::FP32, DataType::FP32});

    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    ASSERT_EQ(stages.size(), 1);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::LayerNorm);
    ASSERT_EQ(stages[0].outputs.size(), 1);

    const ExprNode& node = stages[0].expr.nodes.at(stages[0].outputs[0].local_node_idx);
    EXPECT_EQ(node.op, ExprOp::LAYERNORM);
    EXPECT_EQ(node.layer_norm_normalized_feature_count, 32U);

    auto compiled = EquationCompiler::compileLayerNorm(stages[0].expr);
    ASSERT_NE(compiled, nullptr);
    EXPECT_EQ(compiled->normalized_feature_count, 32U);
    EXPECT_EQ(compiled->input_dtype, DataType::FP16);
    EXPECT_EQ(compiled->scale_dtype, DataType::FP32);
    EXPECT_EQ(compiled->bias_dtype, DataType::FP32);
    EXPECT_EQ(compiled->output_dtype, DataType::FP16);
    EXPECT_EQ(compiled->compute_dtype, DataType::FP32);
}

TEST(EquationCompiler, DenseRmsNormAutodiffCompilesOneCudnnBackwardStageForDxAndDscale) {
    for (DataType io_dtype : {DataType::FP16, DataType::BF16, DataType::FP32}) {
        auto x = Expression::input("x", io_dtype, io_dtype);
        auto scale = Expression::input("scale", DataType::FP32, DataType::FP32);
        auto y = Expression::rmsNorm(x, scale, 8, 1.0e-5, DataType::FP32, io_dtype);
        auto forward = Expression::outputs({{"y", y}}).physicalOutputs();
        resolveOutputsDTypesInPlace(forward, {io_dtype, DataType::FP32});

        // Match the production CustomLayer backward path: its connected upstream
        // gradient tensor has a concrete runtime dtype before autodiff is built.
        // Leaving "dy" untyped here would legitimately insert a pointwise CAST
        // materialization before the cuDNN stage and make this a two-stage plan
        // even though dX/dscale still coalesce into one RMSNorm backward.
        auto backward = buildBackwardOutputs(
            forward,
            {"x", "scale"},
            std::unordered_map<std::string, std::string>{{"y", "dy"}},
            std::unordered_map<std::string, DataType>{{"y", io_dtype}},
            std::unordered_map<std::string, std::vector<uint64_t>>{
                {"x", {4, 8}},
                {"scale", {8}},
            });

        std::vector<DataType> backward_input_dtypes;
        backward_input_dtypes.reserve(backward.expr->inputs.size());
        for (const NamedInput& input : backward.expr->inputs) {
            backward_input_dtypes.push_back(input.name == "scale" ? DataType::FP32 : io_dtype);
        }
        resolveOutputsDTypesInPlace(backward, backward_input_dtypes);

        size_t dx_routes = 0;
        size_t dscale_routes = 0;
        for (const ExprNode& node : backward.expr->nodes) {
            dx_routes += node.op == ExprOp::RMSNORM_BACKWARD_X ? 1u : 0u;
            dscale_routes += node.op == ExprOp::RMSNORM_BACKWARD_SCALE ? 1u : 0u;
            EXPECT_NE(node.op, ExprOp::SQRT);
            EXPECT_NE(node.op, ExprOp::REDUCE_AVG);
            EXPECT_NE(node.op, ExprOp::REDUCE_SUM);
        }
        EXPECT_EQ(dx_routes, 1u);
        EXPECT_EQ(dscale_routes, 1u);

        const auto stages = EquationCompiler::splitAtReductionBoundaries(backward);
        ASSERT_EQ(stages.size(), 1u);
        ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::RmsNormBackward);
        ASSERT_EQ(stages[0].outputs.size(), 2u);

        auto compiled = EquationCompiler::compileRmsNormBackward(stages[0].expr);
        ASSERT_NE(compiled, nullptr);
        EXPECT_EQ(compiled->input_dtype, io_dtype);
        EXPECT_EQ(compiled->scale_dtype, DataType::FP32);
        EXPECT_EQ(compiled->dy_dtype, io_dtype);
        EXPECT_EQ(compiled->dx_dtype, io_dtype);
        EXPECT_EQ(compiled->dscale_dtype, DataType::FP32);
        EXPECT_EQ(compiled->compute_dtype, DataType::FP32);
    }
}

TEST(EquationCompiler, SwishHelperDoesNotImplicitlyTurnRmsNormIntoCudnnFusion) {

    auto x = Expression::input("x", DataType::BF16, DataType::BF16);
    auto scale = Expression::input("scale", DataType::FP32, DataType::FP32);
    auto y = Expression::rmsNorm(x, scale, 32, 1.0e-5, DataType::FP32, DataType::BF16).swish();
    auto physical = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::BF16, DataType::FP32});

    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    ASSERT_EQ(stages.size(), 2);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::RmsNorm);
    ASSERT_EQ(stages[1].kind, PhysicalExecutionStage::Kind::FusedKernel);
    const ExprNode& node = stages[0].expr.nodes.at(stages[0].outputs[0].local_node_idx);
    EXPECT_EQ(node.op, ExprOp::RMSNORM);
    EXPECT_EQ(node.rms_norm_fused_activation, CudnnRmsNormFusedActivation::NONE);
}

TEST(EquationCompiler, RmsNormConsumesPrecedingPointwiseStageWithoutAbsorbingIt) {

    auto x = Expression::input("x", DataType::FP16, DataType::FP16);
    auto scale = Expression::input("scale", DataType::FP32, DataType::FP32);
    auto y = (x + 1.0).rmsNorm(scale, 32, 1.0e-5, DataType::FP32, DataType::FP16);
    auto physical = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::FP16, DataType::FP32});

    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    ASSERT_EQ(stages.size(), 2);
    EXPECT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    EXPECT_EQ(stages[1].kind, PhysicalExecutionStage::Kind::RmsNorm);
    EXPECT_EQ(stages[1].input_value_ids.size(), 2);
    auto compiled = EquationCompiler::compileRmsNorm(stages[1].expr);
    ASSERT_NE(compiled, nullptr);
    EXPECT_EQ(compiled->fused_activation, CudnnRmsNormFusedActivation::NONE);
}

TEST(ExpressionDTypeResolution, DenseValueReductionHonorsRequestedStorageDtypeWhileComputingFp32) {
    for (DataType output_dtype : {DataType::FP16, DataType::BF16, DataType::FP32}) {
        auto x = Expression::input("x", DataType::FP16, DataType::FP16);
        auto sum = x.reduce_sum({1}, {}).withOutputDType(output_dtype);

        auto physical = Expression::outputs({{"sum", sum}}).physicalOutputs();
        resolveOutputsDTypesInPlace(physical, {DataType::FP16});

        const ExprNode& reduction = physical.expr->nodes.at(physical.outputs.at(0).node_idx);
        ASSERT_EQ(reduction.op, ExprOp::REDUCE_SUM);
        ASSERT_TRUE(reduction.output_dtype.has_value());
        EXPECT_EQ(reduction.output_dtype.value(), output_dtype);
        ASSERT_TRUE(reduction.compute_dtype.has_value());
        EXPECT_EQ(reduction.compute_dtype.value(), DataType::FP32);

        auto stages = EquationCompiler::splitAtReductionBoundaries(physical);
        ASSERT_EQ(stages.size(), 1);
        ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::Reduction);

        auto compiled = EquationCompiler::compileReduction(stages[0].expr);
        ASSERT_NE(compiled, nullptr);
        EXPECT_EQ(compiled->input_dtype, DataType::FP16);
        EXPECT_EQ(compiled->output_dtype, output_dtype);
        EXPECT_EQ(compiled->compute_dtype, DataType::FP32);
    }
}

TEST(ExpressionDTypeResolution, DenseValueReductionDefaultsToFp32Storage) {
    auto x = Expression::input("x", DataType::BF16, DataType::BF16);
    auto sum = x.reduce_sum({1}, {});

    auto physical = Expression::outputs({{"sum", sum}}).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::BF16});

    const ExprNode& reduction = physical.expr->nodes.at(physical.outputs.at(0).node_idx);
    ASSERT_TRUE(reduction.output_dtype.has_value());
    EXPECT_EQ(reduction.output_dtype.value(), DataType::FP32);
    ASSERT_TRUE(reduction.compute_dtype.has_value());
    EXPECT_EQ(reduction.compute_dtype.value(), DataType::FP32);
}

TEST(EquationCompiler, LowPrecisionReductionStorageDoesNotRequireExplicitCastStage) {
    auto x = Expression::input("x", DataType::BF16, DataType::BF16);
    auto y = x.reduce_sum({1}, {}).withOutputDType(DataType::BF16);

    auto physical = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::BF16});
    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    ASSERT_EQ(stages.size(), 1);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::Reduction);

    auto compiled_reduction = EquationCompiler::compileReduction(stages[0].expr);
    ASSERT_NE(compiled_reduction, nullptr);
    EXPECT_EQ(compiled_reduction->input_dtype, DataType::BF16);
    EXPECT_EQ(compiled_reduction->compute_dtype, DataType::FP32);
    EXPECT_EQ(compiled_reduction->output_dtype, DataType::BF16);
}

TEST(ExpressionDTypeResolution, CanonicalUnsignedMetadataSubtractionPreservesIntegerDType) {
    EXPECT_EQ(toSupportedInputDType(ExprOp::SUB, DataType::UINT32), DataType::UINT32);
    EXPECT_EQ(toSupportedInputDType(ExprOp::SUB, DataType::UINT64), DataType::UINT64);
    EXPECT_EQ(toSupportedComputeDType(ExprOp::SUB, DataType::UINT32), DataType::UINT32);
    EXPECT_EQ(toSupportedComputeDType(ExprOp::SUB, DataType::UINT64), DataType::UINT64);
}

TEST(ExpressionDTypeResolution, Tf32IsComputeOnlyForMatmulAndConvolution) {
    EXPECT_EQ(toSupportedComputeDType(ExprOp::MATMUL, DataType::TF32), DataType::TF32);
    EXPECT_EQ(toSupportedComputeDType(ExprOp::CONV2D, DataType::TF32), DataType::TF32);
    EXPECT_EQ(toSupportedComputeDType(ExprOp::CONV2D_BACKWARD_DATA, DataType::TF32), DataType::TF32);
    EXPECT_EQ(toSupportedComputeDType(ExprOp::CONV2D_BACKWARD_FILTER, DataType::TF32), DataType::TF32);
    EXPECT_THROW((void)toSupportedComputeDType(ExprOp::ADD, DataType::TF32), std::runtime_error);
}

TEST(ExpressionDTypeResolution, MixedFp8PromotesToBf16InCanonicalExpressionPolicy) {
    EXPECT_EQ(promoteTensorValueDTypes(DataType::FP8_E4M3, DataType::FP8_E5M2), DataType::BF16);
    EXPECT_EQ(promoteTensorValueDTypes(DataType::FP8_E5M2, DataType::FP8_E4M3), DataType::BF16);
    // D4 is intentionally specific to the two FP8 formats meeting. Existing
    // FP8 + FP16/BF16 and FP16 + BF16 promotion rules remain unchanged.
    EXPECT_EQ(promoteTensorValueDTypes(DataType::FP8_E4M3, DataType::FP16), DataType::FP16);
    EXPECT_EQ(promoteTensorValueDTypes(DataType::FP8_E5M2, DataType::FP16), DataType::FP16);
    EXPECT_EQ(promoteTensorValueDTypes(DataType::FP8_E4M3, DataType::BF16), DataType::BF16);
    EXPECT_EQ(promoteTensorValueDTypes(DataType::FP8_E5M2, DataType::BF16), DataType::BF16);
    EXPECT_EQ(promoteTensorValueDTypes(DataType::FP16, DataType::BF16), DataType::FP32);
}

TEST(ExpressionDTypeResolution, Fp8MixedWithFp16PreservesFp16StorageAndComputePrecision) {
    // FP16 is the intentional common type when an FP16 tensor participates:
    // every finite E4M3/E5M2 value is exactly representable in FP16, while
    // BF16 has only 7 fraction bits versus FP16's 10.  Promoting this case to
    // BF16 would therefore throw away low-magnitude precision the caller
    // explicitly selected by using FP16.  BF16 is the preferred 16-bit common
    // type only when the two FP8 formats meet without an FP16 operand.
    for (const DataType fp8_dtype : {DataType::FP8_E4M3, DataType::FP8_E5M2}) {
        for (const bool fp8_is_lhs : {false, true}) {
            const Expression fp8 = Expression::input("fp8", fp8_dtype, fp8_dtype);
            const Expression fp16 = Expression::input("fp16", DataType::FP16, DataType::FP16);
            const Expression lhs = fp8_is_lhs ? fp8 : fp16;
            const Expression rhs = fp8_is_lhs ? fp16 : fp8;

            PhysicalOutputs outputs = Expression::outputs({
                {"sum", lhs + rhs},
                {"product", lhs * rhs},
            }).physicalOutputs();
            // Root dtypes follow input creation order (fp8, fp16), independently
            // of which input is the lhs of the binary operation.
            resolveOutputsDTypesInPlace(outputs, {fp8_dtype, DataType::FP16});

            for (const NamedOutput& output : outputs.outputs) {
                const ExprNode& node = outputs.expr->nodes.at(output.node_idx);
                ASSERT_TRUE(node.output_dtype.has_value()) << output.name;
                ASSERT_TRUE(node.compute_dtype.has_value()) << output.name;
                ASSERT_TRUE(node.backward_compute_dtype.has_value()) << output.name;
                EXPECT_EQ(node.output_dtype.value(), DataType::FP16) << output.name;
                // Fused pointwise math on low-precision storage computes in FP32 by default.
                EXPECT_EQ(node.compute_dtype.value(), DataType::FP32) << output.name;
                EXPECT_EQ(node.backward_compute_dtype.value(), DataType::FP32) << output.name;
            }
        }
    }

    // Contrast the rule above with the mixed-FP8-only case.
    const Expression e4 = Expression::input("e4", DataType::FP8_E4M3, DataType::FP8_E4M3);
    const Expression e5 = Expression::input("e5", DataType::FP8_E5M2, DataType::FP8_E5M2);
    PhysicalOutputs mixed_fp8 = Expression::outputs({{"sum", e4 + e5}}).physicalOutputs();
    resolveOutputsDTypesInPlace(mixed_fp8, {DataType::FP8_E4M3, DataType::FP8_E5M2});

    const ExprNode& mixed_node = mixed_fp8.expr->nodes.at(mixed_fp8.outputs.front().node_idx);
    ASSERT_TRUE(mixed_node.output_dtype.has_value());
    ASSERT_TRUE(mixed_node.compute_dtype.has_value());
    EXPECT_EQ(mixed_node.output_dtype.value(), DataType::BF16);
    EXPECT_EQ(mixed_node.compute_dtype.value(), DataType::FP32);
}

TEST(ExpressionDTypeResolution, HomogeneousExactTensorPromotionPreservesPassthroughDType) {
    EXPECT_EQ(promoteTensorValueDTypes({DataType::UINT32, DataType::UINT32}), DataType::UINT32);
    EXPECT_EQ(promoteTensorValueDTypes({DataType::UINT64, DataType::UINT64}), DataType::UINT64);
    EXPECT_EQ(promoteTensorValueDTypes({DataType::INT64, DataType::INT64}), DataType::INT64);
    EXPECT_EQ(promoteTensorValueDTypes({DataType::BOOLEAN, DataType::BOOLEAN}), DataType::BOOLEAN);
}

TEST(ExpressionDTypeResolution, MixedFp8MultiInputPromotionIsOrderIndependent) {
    EXPECT_EQ(promoteTensorValueDTypes({DataType::FP8_E4M3, DataType::FP8_E5M2}), DataType::BF16);
    EXPECT_EQ(promoteTensorValueDTypes({DataType::FP8_E5M2, DataType::FP8_E4M3}), DataType::BF16);

    // A naive left fold becomes order-dependent after mixed FP8 promotes to
    // BF16. Resolve the complete set so an explicitly present FP16 remains the
    // common supertype unless an actual BF16 tensor is also present.
    EXPECT_EQ(promoteTensorValueDTypes({DataType::FP8_E4M3, DataType::FP8_E5M2, DataType::FP16}), DataType::FP16);
    EXPECT_EQ(promoteTensorValueDTypes({DataType::FP16, DataType::FP8_E4M3, DataType::FP8_E5M2}), DataType::FP16);
    EXPECT_EQ(promoteTensorValueDTypes({DataType::FP8_E5M2, DataType::FP16, DataType::FP8_E4M3}), DataType::FP16);

    EXPECT_EQ(promoteTensorValueDTypes({DataType::FP8_E4M3, DataType::FP8_E5M2, DataType::BF16}), DataType::BF16);
    EXPECT_EQ(promoteTensorValueDTypes({DataType::BF16, DataType::FP8_E5M2, DataType::FP8_E4M3}), DataType::BF16);

    EXPECT_EQ(promoteTensorValueDTypes({DataType::FP8_E4M3, DataType::FP8_E5M2, DataType::FP16, DataType::BF16}),
              DataType::FP32);
    EXPECT_EQ(promoteTensorValueDTypes({DataType::BF16, DataType::FP8_E4M3, DataType::FP16, DataType::FP8_E5M2}),
              DataType::FP32);
}

TEST(ExpressionDTypeResolution, MixedFp8PointwiseAndWhereDefaultToBf16StorageAndFp32Compute) {
    const Expression x = Expression::input("x", DataType::FP8_E4M3, DataType::FP8_E4M3);
    const Expression y = Expression::input("y", DataType::FP8_E5M2, DataType::FP8_E5M2);
    const Expression condition = x.greaterThan(Expression::constantScalar(0.0));

    PhysicalOutputs outputs = Expression::outputs({
        {"sum", x + y},
        {"product", x * y},
        {"selected", Expression::where(condition, x, y)},
    }).physicalOutputs();
    resolveOutputsDTypesInPlace(outputs, {DataType::FP8_E4M3, DataType::FP8_E5M2});

    for (const NamedOutput& output : outputs.outputs) {
        const ExprNode& node = outputs.expr->nodes.at(output.node_idx);
        ASSERT_TRUE(node.output_dtype.has_value()) << output.name;
        ASSERT_TRUE(node.compute_dtype.has_value()) << output.name;
        EXPECT_EQ(node.output_dtype.value(), DataType::BF16) << output.name;
        EXPECT_EQ(node.compute_dtype.value(), DataType::FP32) << output.name;
    }
}

TEST(ExpressionDTypeResolution, Fp8PointwiseDefaultsToFp32ComputeAndBackwardCompute) {
    for (const DataType dtype : {DataType::FP8_E4M3, DataType::FP8_E5M2}) {
        // The storage-level default and an explicit FP8 compute request still map
        // to BF16; only the fused pointwise default is FP32.
        EXPECT_EQ(defaultComputeDType(dtype), DataType::BF16);
        EXPECT_EQ(toSupportedComputeDType(ExprOp::ADD, dtype), DataType::BF16);
        EXPECT_EQ(toSupportedComputeDType(ExprOp::MUL, dtype), DataType::BF16);
        EXPECT_THROW(toSupportedComputeDType(ExprOp::SOFTMAX, dtype), std::invalid_argument);

        const Expression x = Expression::input("x", dtype, dtype);
        PhysicalOutputs forward = Expression::outputs({{"y", x * x}}).physicalOutputs();
        resolveOutputsDTypesInPlace(forward, {dtype});

        bool found_mul = false;
        for (const ExprNode& node : forward.expr->nodes) {
            if (node.op != ExprOp::MUL) {
                continue;
            }
            found_mul = true;
            ASSERT_TRUE(node.compute_dtype.has_value());
            ASSERT_TRUE(node.backward_compute_dtype.has_value());
            EXPECT_EQ(node.compute_dtype.value(), DataType::FP32);
            EXPECT_EQ(node.backward_compute_dtype.value(), DataType::FP32);
        }
        EXPECT_TRUE(found_mul);
    }
}

TEST(ExpressionDTypeResolution, LowPrecisionPointwiseDefaultsToFp32ComputeButHonoursExplicitRequests) {
    for (const DataType dtype : {DataType::BF16, DataType::FP16, DataType::FP8_E4M3}) {
        const Expression x = Expression::input("x", dtype, dtype);
        const Expression y = Expression::input("y", dtype, dtype);
        const Expression condition = x.greaterThan(y);
        PhysicalOutputs outputs = Expression::outputs({
            {"chain", ((x * y + x).exp() / y).withOutputDType(dtype)},
            {"selected", Expression::where(condition, x * y, x + y).withOutputDType(dtype)},
            {"explicit", (x * y).withComputeDType(dtype == DataType::FP16 ? DataType::FP16 : DataType::BF16)},
        }).physicalOutputs();
        resolveOutputsDTypesInPlace(outputs, {dtype, dtype});

        for (const ExprNode& node : outputs.expr->nodes) {
            if (node.op == ExprOp::INPUT || node.op == ExprOp::SCALAR_FP) {
                continue;
            }
            ASSERT_TRUE(node.compute_dtype.has_value());
            if (node.op == ExprOp::GREATER) {
                // Comparisons see FP32 intermediates without rounding them first.
                EXPECT_EQ(node.compute_dtype.value(), DataType::FP32) << TensorDescriptor::getElementTypeName(dtype);
            }
        }
        for (const NamedOutput& output : outputs.outputs) {
            const ExprNode& node = outputs.expr->nodes.at(output.node_idx);
            ASSERT_TRUE(node.output_dtype.has_value() && node.compute_dtype.has_value()) << output.name;
            if (output.name == "explicit") {
                EXPECT_EQ(node.compute_dtype.value(), dtype == DataType::FP16 ? DataType::FP16 : DataType::BF16) << output.name;
            } else {
                EXPECT_EQ(node.output_dtype.value(), dtype) << output.name;
                EXPECT_EQ(node.compute_dtype.value(), DataType::FP32) << output.name;
            }
        }
    }
}

TEST(ExpressionDTypeResolution, Fp8MatmulAndGemmDefaultToFp32Compute) {
    for (const DataType dtype : {DataType::FP8_E4M3, DataType::FP8_E5M2}) {
        EXPECT_EQ(toSupportedComputeDType(ExprOp::MATMUL, dtype), DataType::FP32);
        EXPECT_EQ(toSupportedComputeDType(ExprOp::GEMM, dtype), DataType::FP32);

        const Expression lhs = Expression::input("lhs", dtype, dtype);
        const Expression rhs = Expression::input("rhs", dtype, dtype);

        // Deliberately request FP16 result storage. The ordinary two-dtype
        // default would otherwise choose FP16, so this proves the FP8 matrix
        // storage rule overrides that and selects FP32 compute.
        PhysicalOutputs matmul =
            Expression::outputs({{"y", Expression::matmul(lhs, rhs, false, false, std::nullopt, DataType::FP16)}})
                .physicalOutputs();
        resolveOutputsDTypesInPlace(matmul, {dtype, dtype});
        const ExprNode& matmul_node = matmul.expr->nodes.at(matmul.outputs.front().node_idx);
        ASSERT_EQ(matmul_node.op, ExprOp::MATMUL);
        ASSERT_TRUE(matmul_node.compute_dtype.has_value());
        ASSERT_TRUE(matmul_node.backward_compute_dtype.has_value());
        EXPECT_EQ(matmul_node.compute_dtype.value(), DataType::FP32);
        EXPECT_EQ(matmul_node.backward_compute_dtype.value(), DataType::FP32);
        ASSERT_TRUE(matmul_node.output_dtype.has_value());
        EXPECT_EQ(matmul_node.output_dtype.value(), DataType::FP16);

        if (dtype == DataType::FP8_E4M3) {
            const auto stages = EquationCompiler::splitAtReductionBoundaries(matmul);
            ASSERT_EQ(stages.size(), 1u);
            ASSERT_EQ(stages.front().kind, PhysicalExecutionStage::Kind::Matmul);
            const auto compiled = EquationCompiler::compileMatmul(stages.front().expr, stages.front().outputs);
            ASSERT_NE(compiled, nullptr);
            EXPECT_EQ(compiled->lhs_dtype, DataType::FP8_E4M3);
            EXPECT_EQ(compiled->rhs_dtype, DataType::FP8_E4M3);
            EXPECT_EQ(compiled->output_dtype, DataType::FP16);
            EXPECT_EQ(compiled->compute_dtype, DataType::FP32);
        }

        const Expression addend = Expression::input("addend", DataType::FP16, DataType::FP16);
        PhysicalOutputs gemm =
            Expression::outputs({{"y", Expression::gemm(lhs,
                                                          rhs,
                                                          addend,
                                                          1.0,
                                                          1.0,
                                                          false,
                                                          false,
                                                          false,
                                                          std::nullopt,
                                                          DataType::FP16)}})
                .physicalOutputs();
        resolveOutputsDTypesInPlace(gemm, {dtype, dtype, DataType::FP16});
        const ExprNode& gemm_node = gemm.expr->nodes.at(gemm.outputs.front().node_idx);
        ASSERT_EQ(gemm_node.op, ExprOp::GEMM);
        ASSERT_TRUE(gemm_node.compute_dtype.has_value());
        ASSERT_TRUE(gemm_node.backward_compute_dtype.has_value());
        EXPECT_EQ(gemm_node.compute_dtype.value(), DataType::FP32);
        EXPECT_EQ(gemm_node.backward_compute_dtype.value(), DataType::FP32);
    }
}

TEST(ExpressionDTypeResolution, Fp8MatmulUsesActualRootStorageWhenInputLogicalDtypeIsWider) {
    const Expression lhs = Expression::input("lhs", DataType::BF16, DataType::BF16);
    const Expression rhs = Expression::input("rhs", DataType::BF16, DataType::BF16);
    PhysicalOutputs outputs =
        Expression::outputs({{"y", Expression::matmul(lhs, rhs, false, false, std::nullopt, DataType::BF16)}})
            .physicalOutputs();

    resolveOutputsDTypesInPlace(outputs, {DataType::FP8_E4M3, DataType::FP8_E4M3});
    const ExprNode& matmul_node = outputs.expr->nodes.at(outputs.outputs.front().node_idx);
    ASSERT_EQ(matmul_node.op, ExprOp::MATMUL);
    ASSERT_TRUE(matmul_node.compute_dtype.has_value());
    EXPECT_EQ(matmul_node.compute_dtype.value(), DataType::FP32);
}

TEST(ExpressionDTypeResolution, Fp8MatmulRejectsExplicitNonFp32Compute) {
    for (const DataType storage_dtype : {DataType::FP8_E4M3, DataType::FP8_E5M2}) {
        for (const DataType compute_dtype : {DataType::FP16, DataType::BF16, DataType::TF32}) {
            const Expression lhs = Expression::input("lhs", storage_dtype, storage_dtype);
            const Expression rhs = Expression::input("rhs", storage_dtype, storage_dtype);
            PhysicalOutputs outputs =
                Expression::outputs({{"y", Expression::matmul(lhs,
                                                                 rhs,
                                                                 false,
                                                                 false,
                                                                 compute_dtype,
                                                                 DataType::FP16)}})
                    .physicalOutputs();

            try {
                resolveOutputsDTypesInPlace(outputs, {storage_dtype, storage_dtype});
                FAIL() << "Expected FP8 MATMUL with non-FP32 compute to be rejected.";
            } catch (const std::runtime_error& error) {
                const std::string message = error.what();
                EXPECT_NE(message.find("FP8 MATMUL/GEMM storage requires FP32 compute"), std::string::npos) << message;
            }
        }
    }
}

TEST(ExpressionDTypeResolution, Fp8PointwiseExplicitFp16ComputeOverrideRemainsAvailable) {
    for (const DataType dtype : {DataType::FP8_E4M3, DataType::FP8_E5M2}) {
        const Expression x = Expression::input("x", dtype, dtype);
        const Expression y = (x * x).withComputeDType(DataType::FP16);
        PhysicalOutputs forward = Expression::outputs({{"y", y}}).physicalOutputs();
        resolveOutputsDTypesInPlace(forward, {dtype});

        bool found_mul = false;
        for (const ExprNode& node : forward.expr->nodes) {
            if (node.op != ExprOp::MUL) {
                continue;
            }
            found_mul = true;
            ASSERT_TRUE(node.compute_dtype.has_value());
            ASSERT_TRUE(node.backward_compute_dtype.has_value());
            EXPECT_EQ(node.compute_dtype.value(), DataType::FP16);
            EXPECT_EQ(node.backward_compute_dtype.value(), DataType::FP16);
        }
        EXPECT_TRUE(found_mul);
    }
}

TEST(ExpressionDTypeResolution, Fp8PointwiseAutodiffDefaultsToFp32Compute) {
    for (const DataType dtype : {DataType::FP8_E4M3, DataType::FP8_E5M2}) {
        const Expression x = Expression::input("x", dtype, dtype);
        PhysicalOutputs forward = Expression::outputs({{"y", x * x}}).physicalOutputs();
        resolveOutputsDTypesInPlace(forward, {dtype});

        PhysicalOutputs backward = buildBackwardOutputs(
            forward,
            {"x"},
            std::optional<std::string>{"dy"},
            std::unordered_map<std::string, std::vector<uint64_t>>{{"x", {33}}});

        std::vector<DataType> backward_input_dtypes(backward.expr->inputs.size(), dtype);
        for (const NamedInput& input : backward.expr->inputs) {
            ASSERT_TRUE(input.name == "x" || input.name == "dy") << input.name;
            backward_input_dtypes.at(input.slot) = dtype;
        }
        resolveOutputsDTypesInPlace(backward, backward_input_dtypes);

        size_t multiply_count = 0;
        for (const ExprNode& node : backward.expr->nodes) {
            if (node.op != ExprOp::MUL) {
                continue;
            }
            ++multiply_count;
            ASSERT_TRUE(node.compute_dtype.has_value());
            EXPECT_EQ(node.compute_dtype.value(), DataType::FP32);
        }
        EXPECT_GT(multiply_count, 0u);
    }
}

TEST(ExpressionDTypeResolution, DenseValueAndArgReductionsPreserveInputStorageDtypes) {
    EXPECT_EQ(toSupportedInputDType(ExprOp::REDUCE_SUM, DataType::BF16), DataType::BF16);
    EXPECT_EQ(toSupportedInputDType(ExprOp::REDUCE_MAX, DataType::BF16), DataType::BF16);
    EXPECT_EQ(toSupportedInputDType(ExprOp::REDUCE_SUM, DataType::FP8_E4M3), DataType::FP8_E4M3);
    EXPECT_EQ(toSupportedInputDType(ExprOp::REDUCE_SUM, DataType::FP8_E5M2), DataType::FP8_E5M2);

    EXPECT_EQ(toSupportedInputDType(ExprOp::REDUCE_ARGMAX, DataType::BF16), DataType::BF16);
    EXPECT_EQ(toSupportedInputDType(ExprOp::REDUCE_ARGMIN, DataType::FP8_E4M3), DataType::FP8_E4M3);
    EXPECT_EQ(toSupportedInputDType(ExprOp::REDUCE_ARGMAX, DataType::FP8_E5M2), DataType::FP8_E5M2);
}

TEST(EquationCompiler, Bf16AndFp8ArgReductionsPreserveCompiledInputStorageDtype) {
    for (const DataType dtype : {DataType::BF16, DataType::FP8_E4M3, DataType::FP8_E5M2}) {
        auto x = Expression::input("x", dtype, dtype);
        auto y = x.argmin({1}, {1});

        auto physical = Expression::outputs({{"y", y}}).physicalOutputs();
        resolveOutputsDTypesInPlace(physical, {dtype});
        auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

        ASSERT_EQ(stages.size(), 1);
        ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::ArgMinMax);
        auto compiled = EquationCompiler::compileArgMinMax(stages[0].expr);
        ASSERT_NE(compiled, nullptr);
        EXPECT_EQ(compiled->input_dtype, dtype);
        EXPECT_EQ(compiled->output_dtype, DataType::UINT32);
        EXPECT_EQ(compiled->compute_dtype, DataType::FP32);
    }
}

TEST(ExpressionDTypeResolution, SoftmaxAcceptsQualifiedStorageDtypesAndRejectsFp8InsteadOfAdapting) {
    EXPECT_EQ(toSupportedInputDType(ExprOp::SOFTMAX, DataType::BF16), DataType::BF16);
    EXPECT_EQ(toSupportedInputDType(ExprOp::SOFTMAX, DataType::FP16), DataType::FP16);
    EXPECT_EQ(toSupportedInputDType(ExprOp::SOFTMAX, DataType::FP32), DataType::FP32);
    EXPECT_THROW(toSupportedInputDType(ExprOp::SOFTMAX, DataType::FP8_E4M3), std::invalid_argument);
    EXPECT_THROW(toSupportedInputDType(ExprOp::SOFTMAX, DataType::FP8_E5M2), std::invalid_argument);
}

TEST(ExpressionDTypeResolution, SoftmaxRejectsFp8InputEvenWhenCallerRequestsWiderOutputStorage) {
    for (const DataType dtype : {DataType::FP8_E4M3, DataType::FP8_E5M2}) {
        const Expression x = Expression::input("x", dtype, dtype);
        const Expression y = x.softmax().withOutputDType(DataType::BF16);
        PhysicalOutputs outputs = Expression::outputs({{"y", y}}).physicalOutputs();
        EXPECT_THROW(resolveOutputsDTypesInPlace(outputs, {dtype}), std::invalid_argument);
    }
}

TEST(EquationCompiler, Bf16ReductionPreservesProducerAndReductionInputStorageDtype) {
    auto x = Expression::input("x", DataType::BF16, DataType::BF16);
    auto trunk = x + 1.0;
    auto outputs = Expression::outputs({
        {"trunk", trunk},
        {"sum", trunk.reduce_sum({1}, {})},
    });

    auto physical = outputs.physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::BF16});
    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    ASSERT_EQ(stages.size(), 2);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    ASSERT_EQ(stages[1].kind, PhysicalExecutionStage::Kind::Reduction);

    bool found_bf16_trunk = false;
    for (const CompiledStageOutput& output : stages[0].outputs) {
        if (output.local_node_idx == UINT32_MAX) {
            continue;
        }
        const ExprNode& output_node = stages[0].expr.nodes.at(output.local_node_idx);
        ASSERT_TRUE(output_node.output_dtype.has_value());
        if (output.name == "trunk") {
            EXPECT_EQ(output_node.output_dtype.value(), DataType::BF16);
            ASSERT_TRUE(output_node.compute_dtype.has_value());
            EXPECT_EQ(output_node.compute_dtype.value(), DataType::FP32);
            found_bf16_trunk = true;
        }
    }
    EXPECT_TRUE(found_bf16_trunk);

    auto compiled_reduction = EquationCompiler::compileReduction(stages[1].expr);
    ASSERT_NE(compiled_reduction, nullptr);
    EXPECT_EQ(compiled_reduction->input_dtype, DataType::BF16);
    EXPECT_EQ(compiled_reduction->output_dtype, DataType::FP32);
}

TEST(EquationCompiler, ReductionBoundaryPropagatesProducerComputePolicyWithoutLeakingReductionPolicy) {
    auto x = Expression::input("x");
    auto y = Expression::input("y");

    auto trunk = (x + 1.0) * (y - 0.5);
    // Fused pointwise math defaults to FP32 compute; request FP16 explicitly so the
    // test can observe that reduction-side widening does not leak into it.
    auto outputs = Expression::outputs({
        {"sum", trunk.reduce_sum({2}, {})},
        {"pointwise", (x + 2.0).withComputeDType(DataType::FP16)},
    });

    auto physical = outputs.physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::FP16, DataType::FP32});

    bool found_widened_fp16_branch = false;
    bool found_fp16_pointwise_output = false;
    for (const ExprNode& node : physical.expr->nodes) {
        if (node.op != ExprOp::ADD || !node.output_dtype.has_value() || !node.compute_dtype.has_value()) {
            continue;
        }

        if (node.output_dtype.value() == DataType::FP16 && node.compute_dtype.value() == DataType::FP32) {
            found_widened_fp16_branch = true;
        }
        if (node.output_dtype.value() == DataType::FP16 && node.compute_dtype.value() == DataType::FP16) {
            found_fp16_pointwise_output = true;
        }
    }

    EXPECT_TRUE(found_widened_fp16_branch);
    EXPECT_TRUE(found_fp16_pointwise_output);
}

TEST(EquationCompiler, Bf16SoftmaxCompilesWithBf16InputAndOutput) {
    auto x = Expression::input("x", DataType::BF16, DataType::BF16);
    auto y = x.softmax();

    auto physical = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::BF16});
    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    ASSERT_EQ(stages.size(), 1);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::Softmax);

    auto compiled_softmax = EquationCompiler::compileSoftmax(stages[0].expr);
    ASSERT_NE(compiled_softmax, nullptr);
    EXPECT_EQ(compiled_softmax->input_dtype, DataType::BF16);
    EXPECT_EQ(compiled_softmax->output_dtype, DataType::BF16);
}

TEST(CudaSourceEmitter, Bf16SpecialFunctionsNeverNarrowThroughFp16) {
    auto x = Expression::input("x", DataType::BF16, DataType::BF16);
    auto y = x.expm1() + x.log1p() + x.tanh() + x.normcdf();

    auto physical = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::BF16});
    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    ASSERT_EQ(stages.size(), 1);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    const std::string source = CudaSourceEmitter::emitFlat(stages[0], "bf16_special_functions");

    EXPECT_NE(source.find("expm1f(float("), std::string::npos);
    EXPECT_NE(source.find("log1pf(float("), std::string::npos);
    EXPECT_NE(source.find("tanhf(float("), std::string::npos);
    EXPECT_NE(source.find("normcdff(float("), std::string::npos);
    EXPECT_EQ(source.find("float(half(float("), std::string::npos);
    EXPECT_EQ(source.find("thor::rounding::toFp16x2(__bfloat1622float2"), std::string::npos);
}

TEST(CudaSourceEmitter, Fp8E4M3CastsUseExplicitSatfiniteIntrinsics) {
    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto y = x.cast(DataType::FP8_E4M3);

    auto physical = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::FP32});
    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    ASSERT_EQ(stages.size(), 1);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    const std::string source = CudaSourceEmitter::emitFlat(stages[0], "fp8_e4m3_satfinite_cast");

    EXPECT_NE(source.find("#include \"thor/Rounding.h\""), std::string::npos);  // its toE4m3 / toE5m2 are satfinite
    EXPECT_NE(source.find("thor::rounding::toE4m3("), std::string::npos);
}

TEST(CudaSourceEmitter, Fp8E5M2CastsUseExplicitSatfiniteIntrinsicsWithoutFp16Staging) {
    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto y = x.cast(DataType::FP8_E5M2);

    auto physical = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::FP32});
    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    ASSERT_EQ(stages.size(), 1);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    const std::string source = CudaSourceEmitter::emitFlat(stages[0], "fp8_e5m2_satfinite_cast");

    EXPECT_NE(source.find("#include \"thor/Rounding.h\""), std::string::npos);  // its toE4m3 / toE5m2 are satfinite
    EXPECT_NE(source.find("thor::rounding::toE5m2("), std::string::npos);
    EXPECT_EQ(source.find("__NV_NOSAT"), std::string::npos);
    EXPECT_EQ(source.find("__nv_fp8_e5m2("), std::string::npos);
}


TEST(CudaSourceEmitter, DenseValuewiseKernelDoesNotUseRaggedRuntimeExtentPath) {
    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto y = x.abs() + Expression::constantScalar(1.0);

    auto physical = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::FP32});
    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    ASSERT_EQ(stages.size(), 1U);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    const std::optional<DataType> vectorized_dtype = CudaSourceEmitter::getVectorizedStageStorageDType(stages[0]);
    EXPECT_FALSE(vectorized_dtype.has_value());
    EXPECT_EQ(CudaSourceEmitter::flatElementsPerThread(stages[0]), 4U);

    const std::string source = CudaSourceEmitter::emitFlat(stages[0], "dense_valuewise_regression");
    EXPECT_EQ(source.find("active_values_raw"), std::string::npos);
    EXPECT_EQ(source.find("runtime_numel_u64"), std::string::npos);
    EXPECT_EQ(source.find("grid_stride"), std::string::npos);
}

TEST(CudaSourceEmitter, WideScalarFlatPreservesAlignedFastPathAndHandlesUnalignedAliasesAndTailsScalarly) {
    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto y = x.abs() + Expression::constantScalar(1.0);

    auto physical = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::FP32});
    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    ASSERT_EQ(stages.size(), 1U);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    ASSERT_EQ(CudaSourceEmitter::flatElementsPerThread(stages[0]), 4U);

    const std::string source = CudaSourceEmitter::emitFlat(stages[0], "wide_scalar_alignment_guard");
    EXPECT_NE(source.find("const float* in0"), std::string::npos);
    EXPECT_NE(source.find("float* out0"), std::string::npos);
    EXPECT_NE(source.find("const bool vector_packet = packets_aligned && scalar_base + 4U <= active_numel"), std::string::npos);
    EXPECT_NE(source.find("in0_chunk = *reinterpret_cast<const float4*>(in0 + scalar_base)"), std::string::npos);
    EXPECT_NE(source.find("*reinterpret_cast<float4*>(out0 + scalar_base) = out0_chunk"), std::string::npos);
    EXPECT_NE(source.find("reinterpret_cast<float*>(&in0_chunk)[0] = in0[scalar_base + 0]"), std::string::npos);
    EXPECT_NE(source.find("out0[scalar_base + 0] = reinterpret_cast<const float*>(&out0_chunk)[0]"), std::string::npos);
    // The expression body is emitted once per lane, not once for the vector path
    // and again for the unaligned/tail path.
    size_t abs_calls = 0;
    for (size_t pos = source.find("fabsf("); pos != std::string::npos; pos = source.find("fabsf(", pos + 1)) ++abs_calls;
    EXPECT_EQ(abs_calls, 4U);
}

TEST(CudaSourceEmitter, RaggedValuewiseKernelReadsOffsetsBatchElementOnDevice) {
    const RaggedTensorDescriptor descriptor(DataType::FP32, {}, 4, 12, DataType::UINT32);
    const RaggedExpression ragged = RaggedExpression::input("x", descriptor);
    auto physical = Expression::outputs({{"y", ragged.relu().getValues()}}).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::FP32, DataType::UINT32});
    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    ASSERT_EQ(stages.size(), 1U);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    EXPECT_FALSE(CudaSourceEmitter::getVectorizedStageStorageDType(stages[0]).has_value());
    EXPECT_EQ(CudaSourceEmitter::flatElementsPerThread(stages[0]), 4U);

    uint32_t offsets_input_slot = UINT32_MAX;
    for (uint32_t slot = 0; slot < stages[0].expr.inputs.size(); ++slot) {
        if (stages[0].expr.inputs[slot].name == "x.offsets") {
            offsets_input_slot = slot;
            break;
        }
    }
    ASSERT_NE(offsets_input_slot, UINT32_MAX);

    const std::string source = CudaSourceEmitter::emitFlat(stages[0], "ragged_valuewise_extent");
    const std::string active_count_load =
        "active_values_raw = static_cast<unsigned long long>(in" + std::to_string(offsets_input_slot) + "[4ULL])";
    EXPECT_NE(source.find(active_count_load), std::string::npos);
    EXPECT_NE(source.find("runtime_numel_u64 = active_values * 1ULL"), std::string::npos);
    EXPECT_NE(source.find("packet_count = (active_numel + 3U) / 4U"), std::string::npos);
    EXPECT_NE(source.find("float4 in"), std::string::npos);
    EXPECT_NE(source.find("float4 out0_chunk"), std::string::npos);
    EXPECT_NE(source.find("idx += grid_stride"), std::string::npos);
}

TEST(CudaSourceEmitter, RaggedBf16ValuewiseUsesSixteenBytePacketsAndKeepsPartitionMetadataScalar) {
    const RaggedTensorDescriptor descriptor(DataType::BF16, {}, 4, 12, DataType::UINT32);
    const RaggedExpression ragged = RaggedExpression::input("x", descriptor);
    auto physical = Expression::outputs({{"y", ragged.relu().getValues()}}).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::BF16, DataType::UINT32});
    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    ASSERT_EQ(stages.size(), 1U);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    // Public vector eligibility intentionally remains false for ragged because
    // specialized-broadcast compilation uses that query. The flat emitter has a
    // narrower FUSED-RAGGED-FLAT opt-in.
    EXPECT_FALSE(CudaSourceEmitter::getVectorizedStageStorageDType(stages[0]).has_value());
    EXPECT_EQ(CudaSourceEmitter::flatElementsPerThread(stages[0]), 8U);

    uint32_t values_input_slot = UINT32_MAX;
    uint32_t offsets_input_slot = UINT32_MAX;
    for (uint32_t slot = 0; slot < stages[0].expr.inputs.size(); ++slot) {
        if (stages[0].expr.inputs[slot].name == "x.values") values_input_slot = slot;
        if (stages[0].expr.inputs[slot].name == "x.offsets") offsets_input_slot = slot;
    }
    ASSERT_NE(values_input_slot, UINT32_MAX);
    ASSERT_NE(offsets_input_slot, UINT32_MAX);

    const std::string source = CudaSourceEmitter::emitFlat(stages[0], "ragged_bf16_vectorized");
    const std::string values = "in" + std::to_string(values_input_slot);
    // Scalar-typed ABI: a value tensor may be a storage alias that is element
    // aligned but not packet aligned.
    EXPECT_NE(source.find("const __nv_bfloat16* " + values), std::string::npos);
    EXPECT_EQ(source.find("const float4* in"), std::string::npos);
    EXPECT_NE(source.find("const unsigned int* in" + std::to_string(offsets_input_slot)), std::string::npos);
    EXPECT_NE(source.find("packet_count = (active_numel + 7U) / 8U"), std::string::npos);
    EXPECT_NE(source.find("idx < packet_count; idx += grid_stride"), std::string::npos);
    EXPECT_NE(source.find("const bool packets_aligned = "), std::string::npos);
    EXPECT_NE(source.find("const bool vector_packet = packets_aligned && scalar_base + 8U <= active_numel"), std::string::npos);
    EXPECT_NE(source.find(values + "_chunk = *reinterpret_cast<const float4*>(" + values + " + scalar_base)"), std::string::npos);
    EXPECT_NE(source.find("*reinterpret_cast<float4*>(out0 + scalar_base) = out0_chunk"), std::string::npos);
    // Partial / misaligned packets use masked scalar loads and stores; the
    // expression body itself is emitted once.
    EXPECT_NE(source.find("out0[scalar_base + 7] = reinterpret_cast<const __nv_bfloat16*>(&out0_chunk)[7]"), std::string::npos);
}

TEST(CudaSourceEmitter, RaggedLowPrecisionStorageWithFp32ComputeUsesWideScalarPackets) {
    for (DataType storage_dtype : {DataType::BF16, DataType::FP16}) {
        const Expression x = Expression::input("x", DataType::FP32, storage_dtype);
        const Expression active_count = Expression::input("active_count", DataType::UINT32, DataType::UINT32);
        const Expression out = (x * x)
                                   .withComputeDType(DataType::FP32)
                                   .withOutputDType(storage_dtype)
                                   .withRaggedRuntimeExtent(
                                       active_count, 4, 12, 5, RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT);

        auto physical = Expression::outputs({{"out", out}}).physicalOutputs();
        resolveOutputsDTypesInPlace(physical, {storage_dtype, DataType::UINT32});
        auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

        ASSERT_EQ(stages.size(), 1U);
        ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
        EXPECT_EQ(CudaSourceEmitter::flatElementsPerThread(stages[0]), 8U);

        const std::string source = CudaSourceEmitter::emitFlat(stages[0], "ragged_lowp_fp32_compute_vectorized");
        EXPECT_NE(source.find("packet_count = (active_numel + 7U) / 8U"), std::string::npos);
        EXPECT_NE(source.find("in0_chunk = *reinterpret_cast<const float4*>(in0 + scalar_base)"), std::string::npos);
        EXPECT_NE(source.find("float4 out0_chunk"), std::string::npos);
        EXPECT_NE(source.find("const float t"), std::string::npos);
        EXPECT_NE(source.find("idx += grid_stride"), std::string::npos);
    }
}

TEST(CudaSourceEmitter, RaggedPhysicalBf16InputPromotedToFp32StillUsesWidePhysicalLoad) {
    // Mirrors context.input(output_dtype=fp32, compute_dtype=fp32) connected to a
    // BF16 producer: the expression input is logically FP32, but the stage ABI
    // must load the physical BF16 tensor in a coalesced packet before promotion.
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression active_count = Expression::input("active_count", DataType::UINT32, DataType::UINT32);
    const Expression out = (x * x)
                               .withComputeDType(DataType::FP32)
                               .withOutputDType(DataType::FP32)
                               .withRaggedRuntimeExtent(
                                   active_count, 4, 12, 5, RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT);

    auto physical = Expression::outputs({{"out", out}}).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::BF16, DataType::UINT32});
    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    ASSERT_EQ(stages.size(), 1U);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    EXPECT_EQ(CudaSourceEmitter::flatElementsPerThread(stages[0]), 4U);

    const std::string source = CudaSourceEmitter::emitFlat(stages[0], "ragged_physical_bf16_logical_fp32");
    EXPECT_NE(source.find("const __nv_bfloat16* in0"), std::string::npos);
    EXPECT_NE(source.find("unsigned long long in0_chunk{}"), std::string::npos);
    EXPECT_NE(source.find("float4 out0_chunk"), std::string::npos);
    EXPECT_NE(source.find("const float t"), std::string::npos);
    EXPECT_NE(source.find("packet_count = (active_numel + 3U) / 4U"), std::string::npos);
}

TEST(CudaSourceEmitter, RaggedLowPrecisionFp32StorageBoundaryUsesFourScalarPackets) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::BF16);
    const Expression active_count = Expression::input("active_count", DataType::UINT32, DataType::UINT32);
    const Expression out = (x * x)
                               .withComputeDType(DataType::FP32)
                               .withOutputDType(DataType::FP32)
                               .withRaggedRuntimeExtent(
                                   active_count, 4, 12, 5, RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT);

    auto physical = Expression::outputs({{"out", out}}).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::BF16, DataType::UINT32});
    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    ASSERT_EQ(stages.size(), 1U);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    EXPECT_EQ(CudaSourceEmitter::flatElementsPerThread(stages[0]), 4U);

    const std::string source = CudaSourceEmitter::emitFlat(stages[0], "ragged_lowp_to_fp32_vectorized");
    EXPECT_NE(source.find("unsigned long long in0_chunk{}"), std::string::npos);
    EXPECT_NE(source.find("float4 out0_chunk"), std::string::npos);
    EXPECT_NE(source.find("packet_count = (active_numel + 3U) / 4U"), std::string::npos);
}

TEST(CudaSourceEmitter, RaggedMixedValuewiseUsesProvenFourScalarDenseMixedPackets) {
    const Expression x = Expression::input("x", DataType::BF16, DataType::BF16);
    const Expression y = Expression::input("y", DataType::FP32, DataType::FP32);
    const Expression active_count = Expression::input("active_count", DataType::UINT32, DataType::UINT32);
    const Expression out = (x + y).withOutputDType(DataType::FP32).withRaggedRuntimeExtent(
        active_count, 4, 12, 5, RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT);

    auto physical = Expression::outputs({{"out", out}}).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::BF16, DataType::FP32, DataType::UINT32});
    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    ASSERT_EQ(stages.size(), 1U);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    EXPECT_FALSE(CudaSourceEmitter::getVectorizedStageStorageDType(stages[0]).has_value());
    EXPECT_EQ(CudaSourceEmitter::flatElementsPerThread(stages[0]), 4U);

    const std::string source = CudaSourceEmitter::emitFlat(stages[0], "ragged_mixed_vectorized");
    EXPECT_NE(source.find("unsigned long long in0_chunk{}"), std::string::npos);
    EXPECT_NE(source.find("float4 in1_chunk{}"), std::string::npos);
    EXPECT_NE(source.find("float4 out0_chunk"), std::string::npos);
    EXPECT_NE(source.find("packet_count = (active_numel + 3U) / 4U"), std::string::npos);
    EXPECT_NE(source.find("idx += grid_stride"), std::string::npos);
}

TEST(CudaSourceEmitter, RaggedValuewiseKernelReadsManagedActiveCountScalarAndSeparatesCacheIdentity) {
    auto values = Expression::input("values", DataType::FP32, DataType::FP32);
    auto partition = Expression::input("partition", DataType::UINT32, DataType::UINT32);

    auto activeCountOutput = values.relu().withRaggedRuntimeExtent(
        partition, 4, 12, 1, RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT);
    auto offsetsOutput = values.relu().withRaggedRuntimeExtent(
        partition, 4, 12, 1, RaggedRuntimeExtentSource::DEVICE_OFFSETS);

    auto activePhysical = Expression::outputs({{"y", activeCountOutput}}).physicalOutputs();
    auto offsetsPhysical = Expression::outputs({{"y", offsetsOutput}}).physicalOutputs();
    EXPECT_NE(canonicalize(activePhysical), canonicalize(offsetsPhysical));

    std::vector<DataType> inputDTypes(activePhysical.expr->inputs.size(), DataType::FP32);
    for (const NamedInput& input : activePhysical.expr->inputs) {
        if (input.name == "values") {
            inputDTypes.at(input.slot) = DataType::FP32;
        } else if (input.name == "partition") {
            inputDTypes.at(input.slot) = DataType::UINT32;
        } else {
            FAIL() << "Unexpected ragged active-count test input: " << input.name;
        }
    }
    resolveOutputsDTypesInPlace(activePhysical, inputDTypes);
    auto stages = EquationCompiler::splitAtReductionBoundaries(activePhysical);
    ASSERT_EQ(stages.size(), 1U);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);

    uint32_t partitionInputSlot = UINT32_MAX;
    for (uint32_t slot = 0; slot < stages[0].expr.inputs.size(); ++slot) {
        if (stages[0].expr.inputs[slot].name == "partition") {
            partitionInputSlot = slot;
            break;
        }
    }
    ASSERT_NE(partitionInputSlot, UINT32_MAX);

    const std::string source = CudaSourceEmitter::emitFlat(stages[0], "ragged_active_count_extent");
    const std::string scalarLoad =
        "active_values_raw = static_cast<unsigned long long>(in" + std::to_string(partitionInputSlot) + "[0ULL])";
    const std::string legacyOffsetsLoad =
        "active_values_raw = static_cast<unsigned long long>(in" + std::to_string(partitionInputSlot) + "[4ULL])";
    EXPECT_NE(source.find(scalarLoad), std::string::npos);
    EXPECT_EQ(source.find(legacyOffsetsLoad), std::string::npos);
    EXPECT_NE(source.find("runtime_numel_u64 = active_values * 1ULL"), std::string::npos);
}


TEST(CudaSourceEmitter, RaggedHostExtentMarkerNeverReadsCarrierPayloadAsDeviceMetadata) {
    auto values = Expression::input("values", DataType::FP32, DataType::FP32);
    auto hostCarrier = Expression::input("partition_host_carrier", DataType::FP32, DataType::FP32);
    auto output = values.relu().withRaggedRuntimeExtent(
        hostCarrier, 4, 12, 1, RaggedRuntimeExtentSource::HOST_EXTENT);

    auto physical = Expression::outputs({{"y", output}}).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::FP32, DataType::FP32});
    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);
    ASSERT_EQ(stages.size(), 1U);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);

    uint32_t hostCarrierSlot = UINT32_MAX;
    for (uint32_t slot = 0; slot < stages[0].expr.inputs.size(); ++slot) {
        if (stages[0].expr.inputs[slot].name == "partition_host_carrier") {
            hostCarrierSlot = slot;
            break;
        }
    }
    EXPECT_EQ(hostCarrierSlot, UINT32_MAX)
        << "HOST_EXTENT is metadata-only; after alias lowering its carrier must not be a fused CUDA input";

    const std::string source = CudaSourceEmitter::emitFlat(stages[0], "ragged_host_extent");
    EXPECT_EQ(source.find("active_values_raw"), std::string::npos);
    EXPECT_EQ(source.find("runtime_numel"), std::string::npos);
}

TEST(AutoDiff, RaggedActiveCountExtentSourceSurvivesBackward) {
    auto values = Expression::input("values", DataType::FP32, DataType::FP32);
    auto partition = Expression::input("partition", DataType::UINT32, DataType::UINT32);
    auto output = values.relu().withRaggedRuntimeExtent(
        partition, 4, 12, 1, RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT);

    auto forward = Expression::outputs({{"y", output}}).physicalOutputs();
    std::vector<DataType> inputDTypes(forward.expr->inputs.size(), DataType::FP32);
    for (const NamedInput& input : forward.expr->inputs) {
        inputDTypes.at(input.slot) = input.name == "partition" ? DataType::UINT32 : DataType::FP32;
    }
    resolveOutputsDTypesInPlace(forward, inputDTypes);

    PhysicalOutputs backward = buildBackwardOutputs(
        forward,
        {"values"},
        std::optional<std::string>{"dy"},
        std::unordered_map<std::string, std::vector<uint64_t>>{
            {"values", {12}},
            {"partition", {1}},
        });

    bool sawActiveCountExtent = false;
    for (const ExprNode& node : backward.expr->nodes) {
        if (node.op != ExprOp::RAGGED_VALUEWISE_EXTENT) continue;
        sawActiveCountExtent = true;
        EXPECT_EQ(node.ragged_runtime_extent_source, RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT);
    }
    EXPECT_TRUE(sawActiveCountExtent);
}

TEST(CudaSourceEmitter, RaggedExtentRejectsMixedDenseOutputInOneFusedKernel) {
    const RaggedTensorDescriptor descriptor(DataType::FP32, {}, 4, 12, DataType::UINT32);
    const RaggedExpression ragged = RaggedExpression::input("x", descriptor);
    auto physical = Expression::outputs({
        {"ragged", ragged.relu().getValues()},
        {"dense", Expression::input("x.values", DataType::FP32, DataType::FP32) + Expression::constantScalar(1.0)},
    }).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::FP32, DataType::UINT32});

    // Exercise the emitter guard directly.  The planner now correctly keeps
    // these two launch domains in separate stages, so asking the planner for
    // stages and expecting one invalid stage would test obsolete behavior.
    // Construct the invalid fused stage explicitly instead: one output uses
    // the ragged active prefix while the other is dense over full capacity.
    ASSERT_TRUE(physical.expr);
    ASSERT_EQ(physical.outputs.size(), 2U);
    PhysicalExecutionStage mixed_stage{
        .kind = PhysicalExecutionStage::Kind::FusedKernel,
        .expr = *physical.expr,
        .input_value_ids = {},
        .outputs = {
            CompiledStageOutput{
                .name = physical.outputs[0].name,
                .local_node_idx = physical.outputs[0].node_idx,
                .value_id = 0U,
            },
            CompiledStageOutput{
                .name = physical.outputs[1].name,
                .local_node_idx = physical.outputs[1].node_idx,
                .value_id = 1U,
            },
        },
    };

    EXPECT_THROW((void)CudaSourceEmitter::emitFlat(mixed_stage, "mixed_ragged_dense_extent"), std::runtime_error);
}

TEST(EquationCompiler, RaggedExtentSeparatesMixedDenseAndRaggedTerminalOutputs) {
    const RaggedTensorDescriptor descriptor(DataType::FP32, {}, 4, 12, DataType::UINT32);
    const RaggedExpression ragged = RaggedExpression::input("x", descriptor);
    auto physical = Expression::outputs({
        {"ragged", ragged.relu().getValues()},
        {"dense", Expression::input("x.values", DataType::FP32, DataType::FP32) + Expression::constantScalar(1.0)},
    }).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::FP32, DataType::UINT32});
    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    size_t ragged_output_stage = stages.size();
    size_t dense_output_stage = stages.size();
    for (size_t stage_idx = 0; stage_idx < stages.size(); ++stage_idx) {
        const PhysicalExecutionStage& stage = stages[stage_idx];
        ASSERT_EQ(stage.kind, PhysicalExecutionStage::Kind::FusedKernel);
        EXPECT_NO_THROW((void)CudaSourceEmitter::emitFlat(stage, "separated_mixed_ragged_dense_extent"));
        for (const CompiledStageOutput& output : stage.outputs) {
            if (output.name == "ragged") ragged_output_stage = stage_idx;
            if (output.name == "dense") dense_output_stage = stage_idx;
        }
    }

    ASSERT_LT(ragged_output_stage, stages.size());
    ASSERT_LT(dense_output_stage, stages.size());
    EXPECT_NE(ragged_output_stage, dense_output_stage);
}

TEST(EquationCompiler, RaggedExtentRejectsImplicitDenseReductionFallback) {
    const RaggedTensorDescriptor descriptor(DataType::FP32, {}, 4, 12, DataType::UINT32);
    const RaggedExpression ragged = RaggedExpression::input("x", descriptor);
    const PhysicalOutputs outputs =
        Expression::outputs({{"invalid", ragged.getValues().reduce_sum({0}, {}, DataType::FP32)}}).physicalOutputs();

    EXPECT_THROW((void)EquationCompiler::splitAtReductionBoundaries(outputs), std::runtime_error);
}

TEST(CudaSourceEmitter, MultipleRaggedOutputsSharingOffsetsCanFuseTogether) {
    const RaggedTensorDescriptor descriptor(DataType::FP32, {}, 4, 12, DataType::UINT32);
    const RaggedExpression ragged = RaggedExpression::input("x", descriptor);
    auto physical = Expression::outputs({
        {"relu", ragged.relu().getValues()},
        {"abs", ragged.abs().getValues()},
    }).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::FP32, DataType::UINT32});
    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    ASSERT_EQ(stages.size(), 1U);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    EXPECT_NO_THROW({
        const std::string source = CudaSourceEmitter::emitFlat(stages[0], "shared_ragged_extent_outputs");
        EXPECT_NE(source.find("active_values_raw"), std::string::npos);
    });
}

TEST(EquationCompiler, RaggedCompositePointwiseCustomLayerMathStaysInOneFusedStage) {
    const RaggedTensorDescriptor descriptor(DataType::FP32, {4}, 3, 8, DataType::UINT32);
    const RaggedExpression ragged = RaggedExpression::input("x", descriptor);
    const RaggedExpression activity = ragged.mapValues([](const Expression& values) {
        const Expression logged = values.log1p();
        return -((-logged).expm1());
    });

    auto physical = Expression::outputs({{"activity", activity.getValues()}}).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::FP32, DataType::UINT32});
    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    ASSERT_EQ(stages.size(), 1U);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    ASSERT_EQ(stages[0].outputs.size(), 1U);

    size_t raggedExtentNodes = 0;
    for (const ExprNode& node : stages[0].expr.nodes) {
        if (node.op == ExprOp::RAGGED_VALUEWISE_EXTENT) {
            ++raggedExtentNodes;
            EXPECT_EQ(node.ragged_runtime_elements_per_value, 4U);
        }
    }
    EXPECT_EQ(raggedExtentNodes, 1U);

    const std::string source = CudaSourceEmitter::emitFlat(stages[0], "ragged_composite_pointwise_custom_layer_math");
    EXPECT_NE(source.find("log1pf("), std::string::npos);
    EXPECT_NE(source.find("expm1f("), std::string::npos);
    EXPECT_NE(source.find("active_values_raw"), std::string::npos);
}

TEST(EquationCompiler, TerminalStridedViewRemainsAStorageAliasWithoutKernelStage) {
    auto x = Expression::input("x");
    const Expression view = x.stridedView({2}, {4}, 1);
    auto physical = Expression::outputs({{"y", view}}).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::FP32});

    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    EXPECT_TRUE(stages.empty());
}

TEST(EquationCompiler, RaggedTerminalSliceOverRootInputExternalizesStorageAlias) {
    const RaggedTensorDescriptor descriptor(DataType::BF16, {256}, 128, 104832, DataType::UINT32);
    const RaggedExpression ragged = RaggedExpression::input("x", descriptor);
    const RaggedExpression half = ragged.sliceLastDimension(128, 128);
    auto physical = Expression::outputs({{"half", half.getValues()}}).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::BF16, DataType::UINT32});

    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    ASSERT_EQ(stages.size(), 1U);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    ASSERT_EQ(stages[0].outputs.size(), 1U);

    bool has_strided_view = false;
    std::optional<uint64_t> runtime_width;
    for (const ExprNode& node : stages[0].expr.nodes) {
        has_strided_view = has_strided_view || node.op == ExprOp::STRIDED_VIEW;
        if (node.op == ExprOp::RAGGED_VALUEWISE_EXTENT) {
            ASSERT_FALSE(runtime_width.has_value());
            runtime_width = node.ragged_runtime_elements_per_value;
        }
    }
    EXPECT_FALSE(has_strided_view);
    ASSERT_TRUE(runtime_width.has_value());
    EXPECT_EQ(runtime_width.value(), 128U);
}

TEST(EquationCompiler, RaggedTerminalOutputsWithDifferentRowWidthsUseSeparateFusedStages) {
    const RaggedTensorDescriptor descriptor(DataType::FP32, {4}, 3, 8, DataType::UINT32);
    const RaggedExpression ragged = RaggedExpression::input("x", descriptor);
    const RaggedExpression wide = ragged.relu();
    const RaggedExpression narrow = wide.sliceLastDimension(1, 2);
    auto physical = Expression::outputs({
        {"wide", wide.getValues()},
        {"narrow", narrow.getValues()},
    }).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::FP32, DataType::UINT32});
    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    ASSERT_EQ(stages.size(), 2U);
    size_t width_four_stages = 0;
    size_t width_two_stages = 0;
    size_t strided_view_stages = 0;
    for (const PhysicalExecutionStage& stage : stages) {
        ASSERT_EQ(stage.kind, PhysicalExecutionStage::Kind::FusedKernel);
        ASSERT_EQ(stage.outputs.size(), 1U);

        bool has_strided_view = false;
        std::optional<uint64_t> runtime_width;
        for (const ExprNode& node : stage.expr.nodes) {
            has_strided_view = has_strided_view || node.op == ExprOp::STRIDED_VIEW;
            if (node.op == ExprOp::RAGGED_VALUEWISE_EXTENT) {
                ASSERT_FALSE(runtime_width.has_value());
                runtime_width = node.ragged_runtime_elements_per_value;
            }
        }
        ASSERT_TRUE(runtime_width.has_value());
        if (runtime_width.value() == 4U) {
            ++width_four_stages;
            EXPECT_FALSE(has_strided_view);
        } else if (runtime_width.value() == 2U) {
            ++width_two_stages;
            EXPECT_TRUE(has_strided_view);
        } else {
            ADD_FAILURE() << "unexpected ragged runtime width " << runtime_width.value();
        }
        if (has_strided_view) {
            ++strided_view_stages;
        }
    }
    EXPECT_EQ(width_four_stages, 1U);
    EXPECT_EQ(width_two_stages, 1U);
    EXPECT_EQ(strided_view_stages, 1U);
}

TEST(EquationCompiler, RaggedTerminalPointwiseWrappersWithDifferentRowWidthsUseSeparateFusedStages) {
    const RaggedTensorDescriptor descriptor(DataType::FP32, {4}, 3, 8, DataType::UINT32);
    const RaggedExpression ragged = RaggedExpression::input("x", descriptor);
    const RaggedExpression wide = ragged.relu();
    const RaggedExpression narrow = wide.sliceLastDimension(1, 2);

    // The pointwise wrappers deliberately hide RAGGED_VALUEWISE_EXTENT below
    // the terminal root.  Terminal fusion must still see the two distinct row
    // widths; treating a non-marker root as "no ragged constraint" can merge
    // these outputs because they share the same values/offsets dependencies.
    const Expression wide_wrapped = wide.getValues() + Expression::constantScalar(1.0);
    const Expression narrow_wrapped = narrow.getValues() + Expression::constantScalar(1.0);
    auto physical = Expression::outputs({
        {"wide", wide_wrapped},
        {"narrow", narrow_wrapped},
    }).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::FP32, DataType::UINT32});

    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    // The planner is free to materialize the shared producer once before the
    // two incompatible terminal launch domains.  What matters is that the
    // named width-4 and width-2 outputs never land in the same fused stage and
    // every resulting stage is independently emittable.
    size_t wide_output_stage = stages.size();
    size_t narrow_output_stage = stages.size();
    for (size_t stage_idx = 0; stage_idx < stages.size(); ++stage_idx) {
        const PhysicalExecutionStage& stage = stages[stage_idx];
        ASSERT_EQ(stage.kind, PhysicalExecutionStage::Kind::FusedKernel);
        EXPECT_NO_THROW((void)CudaSourceEmitter::emitFlat(stage, "ragged_terminal_pointwise_wrapper"));
        for (const CompiledStageOutput& output : stage.outputs) {
            if (output.name == "wide") wide_output_stage = stage_idx;
            if (output.name == "narrow") narrow_output_stage = stage_idx;
        }
    }

    ASSERT_LT(wide_output_stage, stages.size());
    ASSERT_LT(narrow_output_stage, stages.size());
    EXPECT_NE(wide_output_stage, narrow_output_stage);
}

TEST(EquationCompiler, RaggedTerminalPointwiseWrappersWithSameRowWidthStillShareFusedStage) {
    const RaggedTensorDescriptor descriptor(DataType::FP32, {4}, 3, 8, DataType::UINT32);
    const RaggedExpression ragged = RaggedExpression::input("x", descriptor).relu();
    const Expression values = ragged.getValues();
    auto physical = Expression::outputs({
        {"plus_one", values + Expression::constantScalar(1.0)},
        {"times_two", values * Expression::constantScalar(2.0)},
    }).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, {DataType::FP32, DataType::UINT32});

    auto stages = EquationCompiler::splitAtReductionBoundaries(physical);

    ASSERT_EQ(stages.size(), 1U);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    ASSERT_EQ(stages[0].outputs.size(), 2U);
    EXPECT_NO_THROW((void)CudaSourceEmitter::emitFlat(stages[0], "ragged_terminal_same_width_pointwise_wrappers"));
}

// An embedding lookup another stage reads is its own EmbeddingLookup stage, as a requested one is. Until patch 1949 the
// planner's dependency path had no embedding branch and sent the node to buildReductionStage, which threw.
TEST(EquationCompiler, EmbeddingLookupReadByAnotherStageGetsItsOwnStage) {
    auto indices = Expression::input("indices");
    auto weights = Expression::input("weights", DataType::FP32, DataType::FP32);
    auto y = Expression::embeddingLookup(indices, weights).reduce_sum({1});

    auto physical = Expression::outputs({{"y", y}}).physicalOutputs();
    std::vector<DataType> input_dtypes(physical.expr->numInputs(), DataType::FP32);
    for (const NamedInput& input : physical.expr->inputs) {
        if (input.name == "indices") {
            input_dtypes.at(input.slot) = DataType::UINT32;
        }
    }
    resolveOutputsDTypesInPlace(physical, input_dtypes);

    std::vector<PhysicalExecutionStage> stages;
    ASSERT_NO_THROW(stages = EquationCompiler::splitAtReductionBoundaries(physical));
    ASSERT_EQ(stages.size(), 2U);
    EXPECT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::EmbeddingLookup);
    EXPECT_EQ(stages[1].kind, PhysicalExecutionStage::Kind::Reduction);
    ASSERT_EQ(stages[0].outputs.size(), 1U);
    ASSERT_EQ(stages[1].input_value_ids.size(), 1U);
    EXPECT_EQ(stages[1].input_value_ids[0], stages[0].outputs[0].value_id);
}

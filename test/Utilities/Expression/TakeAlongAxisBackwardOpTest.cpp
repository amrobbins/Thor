// TAKE_ALONG_AXIS_BACKWARD, the op: its dims, its dtypes, its JSON and canonical forms, its refusals, and how it plans
// and compiles as a stage (the stage running is TakeAlongAxisBackwardStageTest.cpp). AutoDiff builds it as
// TAKE_ALONG_AXIS's gradient (AutoDiffTakeAlongAxisGradientTest.cpp); to reach the op alone, each test here lowers a
// forward take_along_axis of (grad, indices) and turns its node into the backward.
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/ExprShapeRules.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"

#include "gtest/gtest.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

void expectRuntimeErrorContaining(const std::function<void()>& fn, const std::string& expected) {
    try {
        fn();
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find(expected), std::string::npos) << e.what();
        return;
    }
    ADD_FAILURE() << "Expected a runtime_error containing: " << expected;
}

uint32_t outputNodeIndex(const PhysicalOutputs& outputs) { return outputs.outputs.at(0).node_idx; }

// grad.takeAlongAxis(indices, axis) lowered, its node turned into TAKE_ALONG_AXIS_BACKWARD with the given source length.
// axis -1 is the last axis. Inputs: grad (slot 0), indices (slot 1).
PhysicalOutputs takeAlongAxisBackward(int64_t axis, uint64_t source_length) {
    const Expression grad = Expression::input("grad");
    const Expression indices = Expression::input("indices");
    PhysicalOutputs outputs = Expression::outputs({{"dx", grad.takeAlongAxis(indices, axis)}}).physicalOutputs();
    ExprNode& node = outputs.expr->nodes.at(outputNodeIndex(outputs));
    EXPECT_EQ(node.op, ExprOp::TAKE_ALONG_AXIS);
    node.op = ExprOp::TAKE_ALONG_AXIS_BACKWARD;
    node.take_along_axis_source_length = source_length;
    return outputs;
}

uint32_t inputSlot(const PhysicalOutputs& outputs, const std::string& name) {
    for (const NamedInput& input : outputs.expr->inputs) {
        if (input.name == name) {
            return input.slot;
        }
    }
    ADD_FAILURE() << "No input named " << name;
    return 0;
}

// The root input dtypes by slot.
std::vector<DataType> inputDTypes(const PhysicalOutputs& outputs, DataType grad_dtype, DataType indices_dtype) {
    std::vector<DataType> dtypes(2);
    dtypes.at(inputSlot(outputs, "grad")) = grad_dtype;
    dtypes.at(inputSlot(outputs, "indices")) = indices_dtype;
    return dtypes;
}

// The backward node's dims, with grad and indices of the given dims.
std::vector<uint64_t> outputDims(const PhysicalOutputs& outputs,
                                 const std::vector<uint64_t>& grad_dims,
                                 const std::vector<uint64_t>& indices_dims) {
    const PhysicalExpression& expr = *outputs.expr;
    const uint32_t node_idx = outputNodeIndex(outputs);
    std::vector<std::vector<uint64_t>> node_dims(expr.nodes.size());
    node_dims.at(expr.nodes.at(node_idx).lhs) = grad_dims;
    node_dims.at(expr.nodes.at(node_idx).rhs) = indices_dims;
    return inferNodeOutputDims(expr, node_idx, node_dims);
}

}  // namespace

TEST(TakeAlongAxisBackwardOp, HasTheIndicesDimsWithTheGatherAxisReplacedByTheSourceLength) {
    // The forward gathered [2, 3, 4] from [2, 5, 4] on axis 1; its gradient is [2, 5, 4].
    EXPECT_EQ(outputDims(takeAlongAxisBackward(1, 5), {2, 3, 4}, {2, 3, 4}), (std::vector<uint64_t>{2, 5, 4}));
    // Axis -1 is the last axis.
    EXPECT_EQ(outputDims(takeAlongAxisBackward(-1, 7), {2, 3, 4}, {2, 3, 4}), (std::vector<uint64_t>{2, 3, 7}));
    // Axis 0, rank 1.
    EXPECT_EQ(outputDims(takeAlongAxisBackward(0, 9), {3}, {3}), (std::vector<uint64_t>{9}));
}

TEST(TakeAlongAxisBackwardOp, RefusesMismatchedDimsAMissingSourceLengthAndAnAxisOutOfRange) {
    expectRuntimeErrorContaining([] { (void)outputDims(takeAlongAxisBackward(1, 5), {2, 3, 4}, {2, 2, 4}); },
                                 "take_along_axis_backward gradient dimensions must match the indices dimensions");
    expectRuntimeErrorContaining([] { (void)outputDims(takeAlongAxisBackward(1, 0), {2, 3, 4}, {2, 3, 4}); },
                                 "take_along_axis_backward requires the input's non-zero length on the gather axis");
    expectRuntimeErrorContaining([] { (void)outputDims(takeAlongAxisBackward(3, 5), {2, 3, 4}, {2, 3, 4}); },
                                 "take_along_axis axis is out of range");
}

TEST(TakeAlongAxisBackwardOp, HasTheGradientsDTypeAndTakesOnlyUnsignedIndices) {
    for (const DataType indices_dtype : {DataType::UINT32, DataType::UINT64}) {
        PhysicalOutputs outputs = takeAlongAxisBackward(1, 5);
        resolveOutputsDTypesInPlace(outputs, inputDTypes(outputs, DataType::BF16, indices_dtype));
        const ExprNode& node = outputs.expr->nodes.at(outputNodeIndex(outputs));
        ASSERT_TRUE(node.output_dtype.has_value());
        EXPECT_EQ(node.output_dtype.value(), DataType::BF16);
    }

    PhysicalOutputs outputs = takeAlongAxisBackward(1, 5);
    expectRuntimeErrorContaining(
        [&] { resolveOutputsDTypesInPlace(outputs, inputDTypes(outputs, DataType::FP32, DataType::INT32)); },
        "take_along_axis_backward indices must have UINT32 or UINT64 dtype");
}

TEST(TakeAlongAxisBackwardOp, SourceLengthIsPartOfTheCanonicalForm) {
    EXPECT_NE(canonicalize(takeAlongAxisBackward(1, 5)), canonicalize(takeAlongAxisBackward(1, 6)));
    EXPECT_NE(canonicalize(takeAlongAxisBackward(1, 5)), canonicalize(takeAlongAxisBackward(2, 5)));
    EXPECT_EQ(canonicalize(takeAlongAxisBackward(1, 5)), canonicalize(takeAlongAxisBackward(1, 5)));
}

TEST(TakeAlongAxisBackwardOp, RoundTripsThroughJsonWithItsSourceLength) {
    ExpressionDefinition definition;
    definition.outputs = takeAlongAxisBackward(1, 5);
    const nlohmann::json json = definition.architectureJson();

    bool found = false;
    for (const auto& node : json.at("nodes")) {
        if (node.at("op").get<std::string>() == "take_along_axis_backward") {
            found = true;
            EXPECT_EQ(node.at("take_along_axis_source_length").get<uint64_t>(), 5u);
        } else {
            EXPECT_FALSE(node.contains("take_along_axis_source_length"));
        }
    }
    EXPECT_TRUE(found);

    const ExpressionDefinition round_trip = ExpressionDefinition::deserialize(json);
    const ExprNode& node = round_trip.outputs.expr->nodes.at(outputNodeIndex(round_trip.outputs));
    EXPECT_EQ(node.op, ExprOp::TAKE_ALONG_AXIS_BACKWARD);
    EXPECT_EQ(node.take_along_axis_source_length, 5u);
    EXPECT_EQ(node.reduction_axes, (std::vector<uint64_t>{1}));
    EXPECT_EQ(canonicalize(round_trip.outputs), canonicalize(definition.outputs));
}

TEST(TakeAlongAxisBackwardOp, JsonRefusesTheSourceLengthElsewhereAndItsAbsenceOnTheOp) {
    ExpressionDefinition definition;
    definition.outputs = takeAlongAxisBackward(1, 5);
    const nlohmann::json json = definition.architectureJson();

    {
        // Without its source length.
        nlohmann::json mutated = json;
        mutated.erase("canonical_hash");
        for (auto& node : mutated["nodes"]) {
            node.erase("take_along_axis_source_length");
        }
        expectRuntimeErrorContaining([&] { (void)ExpressionDefinition::deserialize(mutated); },
                                     "take_along_axis_backward requires a non-zero take_along_axis_source_length");
    }
    {
        // On the forward op.
        nlohmann::json mutated = json;
        mutated.erase("canonical_hash");
        for (auto& node : mutated["nodes"]) {
            if (node.at("op").get<std::string>() == "take_along_axis_backward") {
                node["op"] = "take_along_axis";
            }
        }
        expectRuntimeErrorContaining([&] { (void)ExpressionDefinition::deserialize(mutated); },
                                     "take_along_axis_source_length is valid only on take_along_axis_backward nodes");
    }
}

TEST(TakeAlongAxisBackwardOp, PlansAsItsOwnStage) {
    EXPECT_TRUE(isExpressionCompilerStageBoundaryOp(ExprOp::TAKE_ALONG_AXIS_BACKWARD));
    PhysicalOutputs outputs = takeAlongAxisBackward(1, 5);
    resolveOutputsDTypesInPlace(outputs, inputDTypes(outputs, DataType::BF16, DataType::UINT64));

    const std::vector<PhysicalExecutionStage> stages = EquationCompiler::splitAtReductionBoundaries(outputs);
    ASSERT_EQ(stages.size(), 1U);
    EXPECT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::TakeAlongAxisBackward);
    EXPECT_EQ(stages[0].input_value_ids, (std::vector<uint32_t>{inputSlot(outputs, "grad"), inputSlot(outputs, "indices")}));
    ASSERT_EQ(stages[0].outputs.size(), 1U);
    EXPECT_EQ(stages[0].outputs[0].name, "dx");

    const std::shared_ptr<CompiledTakeAlongAxisBackward> compiled = EquationCompiler::compileTakeAlongAxisBackward(stages[0].expr);
    ASSERT_NE(compiled, nullptr);
    EXPECT_EQ(compiled->source_length, 5U);
    EXPECT_EQ(compiled->grad_dtype, DataType::BF16);
    EXPECT_EQ(compiled->index_dtype, DataType::UINT64);
    EXPECT_EQ(compiled->output_dtype, DataType::BF16);
    const TakeAlongAxisBackwardGeometry geometry = compiled->geometryFor({2, 3, 4});
    EXPECT_EQ(geometry.outer, 2U);
    EXPECT_EQ(geometry.index_count, 3U);
    EXPECT_EQ(geometry.source_length, 5U);
    EXPECT_EQ(geometry.inner, 4U);

    // The last axis, written as -1.
    PhysicalOutputs last = takeAlongAxisBackward(-1, 7);
    resolveOutputsDTypesInPlace(last, inputDTypes(last, DataType::FP32, DataType::UINT32));
    const std::vector<PhysicalExecutionStage> last_stages = EquationCompiler::splitAtReductionBoundaries(last);
    ASSERT_EQ(last_stages.size(), 1U);
    const TakeAlongAxisBackwardGeometry last_geometry =
        EquationCompiler::compileTakeAlongAxisBackward(last_stages[0].expr)->geometryFor({2, 3, 4});
    EXPECT_EQ(last_geometry.outer, 6U);
    EXPECT_EQ(last_geometry.index_count, 4U);
    EXPECT_EQ(last_geometry.source_length, 7U);
    EXPECT_EQ(last_geometry.inner, 1U);
}

TEST(TakeAlongAxisBackwardOp, TheStageRefusesDTypesItsKernelDoesNotTake) {
    PhysicalOutputs outputs = takeAlongAxisBackward(1, 5);
    resolveOutputsDTypesInPlace(outputs, inputDTypes(outputs, DataType::FP32, DataType::UINT32));
    const std::vector<PhysicalExecutionStage> stages = EquationCompiler::splitAtReductionBoundaries(outputs);
    ASSERT_EQ(stages.size(), 1U);
    // The stage's expression is the gradient input (node 0), the indices input (node 1) and the op (node 2).
    ASSERT_EQ(stages[0].expr.nodes.size(), 3U);

    PhysicalExpression signed_indices = stages[0].expr;
    signed_indices.nodes[1].input_tensor_dtype = DataType::INT32;
    expectRuntimeErrorContaining([&] { (void)EquationCompiler::compileTakeAlongAxisBackward(signed_indices); },
                                 "take_along_axis_backward indices must have UINT32 or UINT64 dtype");

    PhysicalExpression integer_gradient = stages[0].expr;
    integer_gradient.nodes[0].input_tensor_dtype = DataType::INT32;
    expectRuntimeErrorContaining([&] { (void)EquationCompiler::compileTakeAlongAxisBackward(integer_gradient); },
                                 "take_along_axis_backward takes an FP32, FP16, BF16 or FP8 gradient and result");

    PhysicalExpression integer_result = stages[0].expr;
    integer_result.nodes[2].output_dtype = DataType::UINT32;
    expectRuntimeErrorContaining([&] { (void)EquationCompiler::compileTakeAlongAxisBackward(integer_result); },
                                 "take_along_axis_backward takes an FP32, FP16, BF16 or FP8 gradient and result");

    PhysicalExpression no_length = stages[0].expr;
    no_length.nodes[2].take_along_axis_source_length = 0;
    expectRuntimeErrorContaining([&] { (void)EquationCompiler::compileTakeAlongAxisBackward(no_length); },
                                 "take_along_axis_backward node is missing the input's length on the gather axis");
}

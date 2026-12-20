// Node-dims rules of the expression shape walkers.
// Each test pins a rule where one walker disagreed with the others.

#include "Utilities/Expression/AutoDiff.h"
#include "test/Utilities/Expression/AutoDiffTestSupport.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/ExpressionTestHooks.h"

#include "gtest/gtest.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

namespace {

TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);

// One INPUT node per call; returns its node index.
uint32_t addInputNode(PhysicalExpression& expr, const std::string& name) {
    ExprNode node{};
    node.op = ExprOp::INPUT;
    node.input_slot = expr.getOrCreateInputSlot(name);
    expr.nodes.push_back(node);
    return static_cast<uint32_t>(expr.nodes.size() - 1);
}

std::unordered_map<std::string, Tensor> cpuInputs(const std::unordered_map<std::string, std::vector<uint64_t>>& dims_by_name) {
    std::unordered_map<std::string, Tensor> inputs;
    for (const auto& [name, dims] : dims_by_name) {
        inputs.emplace(name, Tensor(cpuPlacement, TensorDescriptor(DataType::FP32, dims)));
    }
    return inputs;
}

}  // namespace

// An attention-backward node's alpha_node is dO and its beta_node the bias. The GEMM-lowering walker took
// alpha_node for the bias and gave dBias dO's dims; dBias is the dense score-bias gradient [B, H, Sq, Sk], as the
// attention-backward stage and AutoDiff's dims pass compute it.
TEST(ShapeWalker, GemmOptimizationDimsOfAttentionBackwardBiasAreTheDenseScoreBiasDims) {
    auto expr = std::make_shared<PhysicalExpression>();
    const uint32_t q = addInputNode(*expr, "q");
    const uint32_t k = addInputNode(*expr, "k");
    const uint32_t v = addInputNode(*expr, "v");
    const uint32_t d_o = addInputNode(*expr, "dO");
    const uint32_t bias = addInputNode(*expr, "bias");

    ExprNode d_bias{};
    d_bias.op = ExprOp::ATTENTION_BACKWARD_BIAS;
    d_bias.attention.emplace();
    d_bias.lhs = q;
    d_bias.rhs = k;
    d_bias.aux = v;
    d_bias.alpha_node = d_o;
    d_bias.beta_node = bias;
    d_bias.attention->q_layout = AttentionTensorLayout::BHSD;
    d_bias.attention->k_layout = AttentionTensorLayout::BHSD;
    d_bias.attention->v_layout = AttentionTensorLayout::BHSD;
    d_bias.attention->o_layout = AttentionTensorLayout::BHSD;
    d_bias.attention->use_bias = true;
    expr->nodes.push_back(d_bias);
    const uint32_t d_bias_idx = static_cast<uint32_t>(expr->nodes.size() - 1);
    expr->output_node = d_bias_idx;

    PhysicalOutputs outputs;
    outputs.expr = expr;

    // B = 2, H = 4, Sq = 3, Sk = 5, D = 8, Dv = 6; the bias broadcasts over batch and query.
    const std::vector<std::vector<uint64_t>> node_dims = detail::gemmOptimizationNodeDimsForTests(
        outputs,
        cpuInputs({{"q", {2, 4, 3, 8}}, {"k", {2, 4, 5, 8}}, {"v", {2, 4, 5, 6}}, {"dO", {2, 4, 3, 6}}, {"bias", {1, 4, 1, 5}}}));

    ASSERT_EQ(node_dims.size(), expr->nodes.size());
    EXPECT_EQ(node_dims[d_bias_idx], (std::vector<uint64_t>{2, 4, 3, 5}));
}

// The GEMM-lowering walker had no rule for SCAN, SEGMENTED_SCAN or SEGMENTED_BROADCAST, so an expression with one
// of them (and a matmul + add pattern, which is what runs the walker) failed to compile. Their dims: a scan keeps its
// input's; a segmented broadcast turns [B, D...] per-segment values into [max active values, D...].
TEST(ShapeWalker, GemmOptimizationDimsCoverScansAndSegmentedBroadcast) {
    auto expr = std::make_shared<PhysicalExpression>();
    const uint32_t x = addInputNode(*expr, "x");
    const uint32_t values = addInputNode(*expr, "values");
    const uint32_t offsets = addInputNode(*expr, "offsets");
    const uint32_t per_segment = addInputNode(*expr, "per_segment");

    ExprNode scan{};
    scan.op = ExprOp::SCAN;
    scan.lhs = x;
    expr->nodes.push_back(scan);
    const uint32_t scan_idx = static_cast<uint32_t>(expr->nodes.size() - 1);

    ExprNode segmented_scan{};
    segmented_scan.op = ExprOp::SEGMENTED_SCAN;
    segmented_scan.lhs = values;
    segmented_scan.rhs = offsets;
    expr->nodes.push_back(segmented_scan);
    const uint32_t segmented_scan_idx = static_cast<uint32_t>(expr->nodes.size() - 1);

    ExprNode broadcast{};
    broadcast.op = ExprOp::SEGMENTED_BROADCAST;
    broadcast.lhs = per_segment;
    broadcast.rhs = offsets;
    broadcast.ragged_runtime_max_active_values = 10;
    broadcast.ragged_runtime_elements_per_value = 3;
    expr->nodes.push_back(broadcast);
    const uint32_t broadcast_idx = static_cast<uint32_t>(expr->nodes.size() - 1);
    expr->output_node = broadcast_idx;

    PhysicalOutputs outputs;
    outputs.expr = expr;

    // Four segments over ten packed values of three elements each.
    std::vector<std::vector<uint64_t>> node_dims;
    ASSERT_NO_THROW(node_dims = detail::gemmOptimizationNodeDimsForTests(
                        outputs, cpuInputs({{"x", {4, 6}}, {"values", {10, 3}}, {"offsets", {5}}, {"per_segment", {4, 3}}})));

    ASSERT_EQ(node_dims.size(), expr->nodes.size());
    EXPECT_EQ(node_dims[scan_idx], (std::vector<uint64_t>{4, 6}));
    EXPECT_EQ(node_dims[segmented_scan_idx], (std::vector<uint64_t>{10, 3}));
    EXPECT_EQ(node_dims[broadcast_idx], (std::vector<uint64_t>{10, 3}));
}

// For dense attention the GEMM-lowering walker tested q heads % k heads before checking k heads, so zero K/V heads
// divided by zero (a crash, not an error). Tensors cannot have a zero dim, so the zero comes from a FILL node, whose
// dims the walker takes as written.
TEST(ShapeWalker, GemmOptimizationDimsRejectZeroAttentionHeadsWithoutDividingByZero) {
    auto expr = std::make_shared<PhysicalExpression>();
    const uint32_t q = addInputNode(*expr, "q");

    ExprNode k{};
    k.op = ExprOp::FILL;
    k.fill_dims = {2, 0, 5, 8};
    expr->nodes.push_back(k);
    const uint32_t k_idx = static_cast<uint32_t>(expr->nodes.size() - 1);

    ExprNode v{};
    v.op = ExprOp::FILL;
    v.fill_dims = {2, 0, 5, 6};
    expr->nodes.push_back(v);
    const uint32_t v_idx = static_cast<uint32_t>(expr->nodes.size() - 1);

    ExprNode attention{};
    attention.op = ExprOp::ATTENTION;
    attention.attention.emplace();
    attention.lhs = q;
    attention.rhs = k_idx;
    attention.aux = v_idx;
    attention.attention->q_layout = AttentionTensorLayout::BHSD;
    attention.attention->k_layout = AttentionTensorLayout::BHSD;
    attention.attention->v_layout = AttentionTensorLayout::BHSD;
    attention.attention->o_layout = AttentionTensorLayout::BHSD;
    expr->nodes.push_back(attention);
    expr->output_node = static_cast<uint32_t>(expr->nodes.size() - 1);

    PhysicalOutputs outputs;
    outputs.expr = expr;

    EXPECT_THROW((void)detail::gemmOptimizationNodeDimsForTests(outputs, cpuInputs({{"q", {2, 4, 3, 8}}})), std::runtime_error);
}

namespace {

// forward: an unused input x, and y = reshape(source, reshape_dims), source a FILL of fill_dims (or x when fill_dims
// is empty). AutoDiff with x's dims runs its forward dims pass over every node.
PhysicalOutputs forwardReshape(const std::vector<uint64_t>& fill_dims, const std::vector<uint64_t>& reshape_dims) {
    auto expr = std::make_shared<PhysicalExpression>();
    uint32_t source = addInputNode(*expr, "x");
    if (!fill_dims.empty()) {
        ExprNode fill{};
        fill.op = ExprOp::FILL;
        fill.fill_dims = fill_dims;
        expr->nodes.push_back(fill);
        source = static_cast<uint32_t>(expr->nodes.size() - 1);
    }
    ExprNode reshape{};
    reshape.op = ExprOp::RESHAPE;
    reshape.lhs = source;
    reshape.reshape_dims = reshape_dims;
    expr->nodes.push_back(reshape);
    const uint32_t y = static_cast<uint32_t>(expr->nodes.size() - 1);
    expr->output_node = y;

    PhysicalOutputs outputs;
    outputs.expr = expr;
    outputs.outputs.push_back(NamedOutput{"y", y, {}});
    return outputs;
}

}  // namespace

// Both element-count helpers tested `max / dim` for overflow, so a zero dim divided by zero (SIGFPE). Tensors cannot
// have a zero dim, but a FILL can; a reshape of one now fails the reshape's element-count check instead.

// The GEMM-lowering walker's element count of a reshape's source (dimsNumelForRuntimeAlias) divided by a zero dim.
TEST(ShapeWalker, GemmOptimizationReshapeOfAZeroSizedSourceIsAnErrorNotADivisionByZero) {
    PhysicalOutputs outputs = forwardReshape({2, 0}, {3, 4});
    EXPECT_THROW((void)detail::gemmOptimizationNodeDimsForTests(outputs, cpuInputs({{"x", {2, 3}}})), std::runtime_error);
}

// AutoDiff's element count (dynamicDimsNumel) of a zero-sized reshape source divided by the zero dim.
TEST(ShapeWalker, AutoDiffReshapeOfAZeroSizedSourceIsAnErrorNotADivisionByZero) {
    PhysicalOutputs forward = forwardReshape({2, 0}, {3, 4});
    EXPECT_THROW((void)buildSelfContainedBackwardOutputs(forward,
                                            {"x"},
                                            std::optional<std::string>{"dy"},
                                            std::unordered_map<std::string, std::vector<uint64_t>>{{"x", {2, 3}}}),
                 std::runtime_error);
}

namespace {

// The forward's dtypes: FP32, and UINT32 for the named index inputs.
void resolveForwardDTypes(PhysicalOutputs& forward, const std::vector<std::string>& index_inputs) {
    std::vector<DataType> dtypes(forward.expr->numInputs(), DataType::FP32);
    for (const NamedInput& input : forward.expr->inputs) {
        for (const std::string& name : index_inputs) {
            if (input.name == name) {
                dtypes.at(input.slot) = DataType::UINT32;
            }
        }
    }
    resolveOutputsDTypesInPlace(forward, dtypes);
}

}  // namespace

// AutoDiff's forward dims pass had no rule for EMBEDDING_LOOKUP or TAKE_ALONG_AXIS (nor STRIDED_VIEW_BACKWARD), and
// it visits every forward node, so a backward with input dims failed on any graph that held one, even off the
// gradient's path. It now takes the rules the GEMM-lowering walker and the stages use (ExprShapeRules.h). AutoDiff's
// reverse-relevance pass, which also visits every node, had no EMBEDDING_LOOKUP case either.
TEST(ShapeWalker, AutoDiffDimsCoverEmbeddingLookup) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression indices = Expression::input("indices");
    const Expression weights = Expression::input("weights", DataType::FP32, DataType::FP32);
    PhysicalOutputs forward = Expression::outputs({{"y", x + Expression::embeddingLookup(indices, weights)}}).physicalOutputs();
    resolveForwardDTypes(forward, {"indices"});

    EXPECT_NO_THROW((void)buildSelfContainedBackwardOutputs(
        forward,
        {"x"},
        std::optional<std::string>{"dy"},
        std::unordered_map<std::string, std::vector<uint64_t>>{{"x", {4, 8}}, {"indices", {4}}, {"weights", {10, 8}}}));
}

TEST(ShapeWalker, AutoDiffDimsCoverTakeAlongAxis) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression source = Expression::input("source", DataType::FP32, DataType::FP32);
    const Expression indices = Expression::input("indices");
    PhysicalOutputs forward = Expression::outputs({{"y", x + source.takeAlongAxis(indices)}}).physicalOutputs();
    resolveForwardDTypes(forward, {"indices"});

    EXPECT_NO_THROW((void)buildSelfContainedBackwardOutputs(
        forward,
        {"x"},
        std::optional<std::string>{"dy"},
        std::unordered_map<std::string, std::vector<uint64_t>>{{"x", {4, 3}}, {"source", {4, 8}}, {"indices", {4, 3}}}));
}

// The shared rule (inferNodeOutputDims, ExprShapeRules.h): the GEMM-lowering and fused-stage walkers apply it to every
// op but the leaves, with the strictest of the walkers' checks. Attention backward, for one, now requires dO to have the
// forward output's dims, as AutoDiff's rule did; the GEMM-lowering walker used to copy Q's, K's or V's dims unchecked.
TEST(ShapeWalker, GemmOptimizationDimsOfAttentionBackwardRequireDOToMatchTheForwardOutput) {
    auto expr = std::make_shared<PhysicalExpression>();
    const uint32_t q = addInputNode(*expr, "q");
    const uint32_t k = addInputNode(*expr, "k");
    const uint32_t v = addInputNode(*expr, "v");
    const uint32_t d_o = addInputNode(*expr, "dO");

    ExprNode d_q{};
    d_q.op = ExprOp::ATTENTION_BACKWARD_Q;
    d_q.attention.emplace();
    d_q.lhs = q;
    d_q.rhs = k;
    d_q.aux = v;
    d_q.alpha_node = d_o;
    expr->nodes.push_back(d_q);
    const uint32_t d_q_idx = static_cast<uint32_t>(expr->nodes.size() - 1);
    expr->output_node = d_q_idx;

    PhysicalOutputs outputs;
    outputs.expr = expr;

    // BHSD: B = 2, H = 4, Sq = 3, Sk = 5, D = 8, Dv = 6; the forward output is [2, 4, 3, 6].
    const std::unordered_map<std::string, std::vector<uint64_t>> qkv = {{"q", {2, 4, 3, 8}}, {"k", {2, 4, 5, 8}}, {"v", {2, 4, 5, 6}}};
    auto with_d_o = [&](const std::vector<uint64_t>& d_o_dims) {
        std::unordered_map<std::string, std::vector<uint64_t>> dims = qkv;
        dims.emplace("dO", d_o_dims);
        return cpuInputs(dims);
    };

    std::vector<std::vector<uint64_t>> node_dims;
    ASSERT_NO_THROW(node_dims = detail::gemmOptimizationNodeDimsForTests(outputs, with_d_o({2, 4, 3, 6})));
    EXPECT_EQ(node_dims[d_q_idx], (std::vector<uint64_t>{2, 4, 3, 8}));

    EXPECT_THROW((void)detail::gemmOptimizationNodeDimsForTests(outputs, with_d_o({2, 4, 3, 7})), std::runtime_error);
}

// AutoDiff's forward dims pass now applies the shared rule too, so its unsqueeze is the normalizing one the other
// walkers and the stage use: axes are taken sorted and deduplicated. Expression::unsqueeze sorts its axes, but
// hand-built IR can carry them in any order; AutoDiff walked them as written and rejected {1, 0}.
TEST(ShapeWalker, AutoDiffDimsTakeUnsqueezeAxesInAnyOrder) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    PhysicalOutputs forward = Expression::outputs({{"y", x.unsqueeze({0, 1})}}).physicalOutputs();
    bool found_unsqueeze = false;
    for (ExprNode& node : forward.expr->nodes) {
        if (node.op == ExprOp::UNSQUEEZE) {
            node.unsqueeze_axes = {1, 0};
            found_unsqueeze = true;
        }
    }
    ASSERT_TRUE(found_unsqueeze);
    resolveForwardDTypes(forward, {});

    EXPECT_NO_THROW((void)buildSelfContainedBackwardOutputs(forward,
                                               {"x"},
                                               std::optional<std::string>{"dy"},
                                               std::unordered_map<std::string, std::vector<uint64_t>>{{"x", {2, 3}}}));
}

// Scalars are {1} in every shape walker (owner decision, log 44). AutoDiff's forward dims pass gave scalar leaves
// rank 0 ({}), where the GEMM-lowering and fused-stage walkers and the runtime use {1}. The two agree on most ops, but
// not on an unsqueezed scalar: x [3] + unsqueeze(2.0, {0}) is [3] + [1, 1] = [1, 3] in the stage, and AutoDiff took
// it as [3] + [1] = [3], so it built y's gradient at the wrong rank.
TEST(ShapeWalker, AutoDiffDimsOfAnUnsqueezedScalarMatchTheGemmLoweringWalker) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    PhysicalOutputs forward = Expression::outputs({{"y", x + Expression(2.0).unsqueeze({0})}}).physicalOutputs();
    resolveForwardDTypes(forward, {});

    const std::vector<std::vector<uint64_t>> autodiff_dims =
        detail::autodiffForwardNodeDimsForTests(forward, {{"x", {3}}});
    const std::vector<std::vector<uint64_t>> gemm_dims =
        detail::gemmOptimizationNodeDimsForTests(forward, cpuInputs({{"x", {3}}}));

    ASSERT_EQ(autodiff_dims.size(), forward.expr->nodes.size());
    EXPECT_EQ(autodiff_dims, gemm_dims);
    EXPECT_EQ(autodiff_dims.at(forward.outputs.at(0).node_idx), (std::vector<uint64_t>{1, 3}));

    EXPECT_NO_THROW((void)buildSelfContainedBackwardOutputs(forward,
                                               {"x"},
                                               std::optional<std::string>{"dy"},
                                               std::unordered_map<std::string, std::vector<uint64_t>>{{"x", {3}}}));
}

// Squeezing every dim leaves [1], not rank 0 (owner decision, logs 46 to 48): Thor has no rank-0 tensors, and a full
// reduction with squeeze already gives [1]. The shared rule gave {} for x [1, 1] squeezed on {0, 1}.
TEST(ShapeWalker, SqueezeOfEveryDimKeepsOneElementDim) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    PhysicalOutputs forward = Expression::outputs({{"y", x.squeeze({0, 1})}}).physicalOutputs();
    resolveForwardDTypes(forward, {});
    const uint32_t y = forward.outputs.at(0).node_idx;

    const std::vector<std::vector<uint64_t>> gemm_dims =
        detail::gemmOptimizationNodeDimsForTests(forward, cpuInputs({{"x", {1, 1}}}));
    EXPECT_EQ(gemm_dims.at(y), (std::vector<uint64_t>{1}));
    EXPECT_EQ(detail::autodiffForwardNodeDimsForTests(forward, {{"x", {1, 1}}}), gemm_dims);
}

// AutoDiff's squeeze rule unsqueezes the gradient back by the squeezed axes. When every dim was squeezed, the gradient
// is [1] and already holds one of them, so it takes one axis fewer (as the reductions' rule already did): dx is [1, 1],
// not [1, 1, 1].
TEST(ShapeWalker, AutoDiffGradientOfAFullSqueezeHasTheInputDims) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    PhysicalOutputs forward = Expression::outputs({{"y", x.squeeze({0, 1})}}).physicalOutputs();
    resolveForwardDTypes(forward, {});

    PhysicalOutputs backward;
    const std::unordered_map<std::string, std::vector<uint64_t>> input_dims = {{"x", {1, 1}}};
    ASSERT_NO_THROW(backward = buildSelfContainedBackwardOutputs(forward, {"x"}, std::optional<std::string>{"dy"}, input_dims));
    std::optional<uint32_t> dx;
    for (const NamedOutput& output : backward.outputs) {
        if (output.name == "x_grad") {
            dx = output.node_idx;
        }
    }
    ASSERT_TRUE(dx.has_value());

    const std::vector<std::vector<uint64_t>> backward_dims =
        detail::gemmOptimizationNodeDimsForTests(backward, cpuInputs({{"x", {1, 1}}, {"dy", {1}}}));
    EXPECT_EQ(backward_dims.at(dx.value()), (std::vector<uint64_t>{1, 1}));
}

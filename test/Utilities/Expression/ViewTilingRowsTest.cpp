// Strided views and their gradients in fused stages:
// - a view straight over an input stored in another dtype than its node's (an FP16 tensor read as an FP32 input) is an
//   index mapping inside its consumer's stage, not a storage alias over a converted copy made by a stage of its own;
// - strided-view gradients that tile their source (BroadcastViewTilingRows) are emitted one thread per view element,
//   which evaluates the views' gradients once and writes every source element of the view element.
#include "test/Utilities/Expression/PlanningTestSupport.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CudaSourceEmitter.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusedEquation.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "gtest/gtest.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

bool haveGpu() {
    int deviceCount = 0;
    return cudaGetDeviceCount(&deviceCount) == cudaSuccess && deviceCount > 0;
}

size_t countOf(const std::string& text, const std::string& needle) {
    size_t count = 0;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++count;
    return count;
}

// x [n, 4] stored in `storage`, declared FP32: column c * 3 plus column d.
PhysicalOutputs columnsOfAPromotedInput(DataType storage, uint64_t n) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression c1 = x.stridedView({n, 1}, {4, 4}, 1);
    const Expression c3 = x.stridedView({n, 1}, {4, 4}, 3);
    PhysicalOutputs outputs = Expression::outputs({{"y", (c1 * Expression(3.0) + c3).withOutputDType(DataType::FP32)}}).physicalOutputs();
    resolveOutputsDTypesInPlace(outputs, {storage});
    return outputs;
}

}  // namespace

TEST(ViewTilingRows, AViewOverAPromotedInputStaysInItsConsumersStage) {
    for (DataType storage : {DataType::FP16, DataType::BF16, DataType::FP32}) {
        SCOPED_TRACE(TensorDescriptor::getElementTypeName(storage));
        const PhysicalOutputs outputs = columnsOfAPromotedInput(storage, 1031);
        const std::vector<PhysicalExecutionStage> stages = planStagesForTest(outputs);
        ASSERT_EQ(stages.size(), 1U);
        EXPECT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    }
}

TEST(ViewTilingRows, AViewOverAPromotedInputReadsAndConvertsTheStoredValues) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device is required.";
    constexpr uint64_t n = 1031;
    Stream stream(0);
    const TensorPlacement cpu(TensorPlacement::MemDevices::CPU);
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    Tensor host(cpu, TensorDescriptor(DataType::FP16, {n, 4}));
    std::vector<float> values(4 * n);
    for (uint64_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(static_cast<int>((i * 37) % 101) - 50) * 0.25f;
        host.getMemPtr<half>()[i] = __float2half_rn(values[i]);
    }
    Tensor x(gpu, host.getDescriptor());
    x.copyFromAsync(host, stream);

    const Expression xe = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression y = (xe.stridedView({n, 1}, {4, 4}, 1) * Expression(3.0) + xe.stridedView({n, 1}, {4, 4}, 3)).withOutputDType(DataType::FP32);
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"x", x}}, stream);
    EXPECT_EQ(plan.stageCountForDiagnostics(), 1U);
    plan.run();
    Tensor out = plan.output("y").clone(cpu);
    out.copyFromAsync(plan.output("y"), stream);
    stream.synchronize();
    for (uint64_t b = 0; b < n; ++b) {
        ASSERT_EQ(out.getMemPtr<float>()[b], values[4 * b + 1] * 3.0f + values[4 * b + 3]) << "box " << b;
    }
}

namespace {

struct TilingStage {
    PhysicalExpression expr;
    uint32_t push(ExprNode node) {
        expr.nodes.push_back(std::move(node));
        return static_cast<uint32_t>(expr.nodes.size() - 1);
    }
    uint32_t op(ExprOp o, uint32_t lhs, uint32_t rhs = UINT32_MAX) {
        ExprNode n{};
        n.op = o;
        n.lhs = lhs;
        n.rhs = rhs;
        n.compute_dtype = DataType::FP32;
        n.output_dtype = DataType::FP32;
        return push(n);
    }
};

// The gradient of a [n, 4] input x through its four columns: column k's gradient is e * x_k, with e = exp(x_0 + x_1 +
// x_2 + x_3) shared by all four; the outputs are the gradient [n, 4] and the loss e [n, 1].
struct TilingCase {
    CompiledExecutionStage stage;
    std::vector<SpecializedBroadcastGroup> groups;
    uint32_t e_node;
};

TilingCase tilingCase(uint64_t n) {
    TilingStage b;
    b.expr.inputs.push_back(NamedInput{.name = "x", .slot = 0, .kind = NamedInput::Kind::Tensor});
    ExprNode in{};
    in.op = ExprOp::INPUT;
    in.input_slot = 0;
    in.input_tensor_dtype = DataType::FP32;
    in.output_dtype = DataType::FP32;
    in.compute_dtype = DataType::FP32;
    const uint32_t x = b.push(in);
    std::vector<uint32_t> column(4);
    for (uint32_t k = 0; k < 4; ++k) {
        ExprNode view{};
        view.op = ExprOp::STRIDED_VIEW;
        view.lhs = x;
        view.compute_dtype = DataType::FP32;
        view.output_dtype = DataType::FP32;
        view.view_dims = {n, 1};
        view.view_strides = {4, 4};
        view.view_element_offset = k;
        column[k] = b.push(view);
    }
    const uint32_t sum01 = b.op(ExprOp::ADD, column[0], column[1]);
    const uint32_t sum23 = b.op(ExprOp::ADD, column[2], column[3]);
    const uint32_t sum = b.op(ExprOp::ADD, sum01, sum23);
    const uint32_t e = b.op(ExprOp::EXP, sum);
    std::vector<uint32_t> scatter(4);
    for (uint32_t k = 0; k < 4; ++k) {
        ExprNode svb{};
        svb.op = ExprOp::STRIDED_VIEW_BACKWARD;
        const uint32_t column_gradient = b.op(ExprOp::MUL, e, column[k]);
        svb.lhs = column_gradient;
        svb.compute_dtype = DataType::FP32;
        svb.output_dtype = DataType::FP32;
        svb.fill_dims = {n, 4};
        svb.view_dims = {n, 1};
        svb.view_strides = {4, 4};
        svb.view_element_offset = k;
        scatter[k] = b.push(svb);
    }
    const uint32_t gradient01 = b.op(ExprOp::ADD, scatter[0], scatter[1]);
    const uint32_t gradient23 = b.op(ExprOp::ADD, scatter[2], scatter[3]);
    const uint32_t gradient = b.op(ExprOp::ADD, gradient01, gradient23);

    PhysicalExpression e_expr = b.expr;
    e_expr.output_node = gradient;
    CompiledExecutionStage stage(e_expr,
                                 std::shared_ptr<CompiledEquation>{},
                                 {0u},
                                 {CompiledStageOutput{.name = "grad", .local_node_idx = gradient, .value_id = 100u},
                                  CompiledStageOutput{.name = "loss", .local_node_idx = e, .value_id = 101u}});

    // Every node's dims: x, the scatters and the sums of scatters are [n, 4]; the columns and their chains [n, 1].
    std::vector<std::vector<uint64_t>> node_dims(b.expr.nodes.size());
    for (uint32_t i = 0; i < b.expr.nodes.size(); ++i) {
        const ExprNode& node = b.expr.nodes[i];
        const bool source_domain = node.op == ExprOp::INPUT || node.op == ExprOp::STRIDED_VIEW_BACKWARD ||
                                   (node.op == ExprOp::ADD && node_dims[node.lhs] == std::vector<uint64_t>{n, 4});
        node_dims[i] = source_domain ? std::vector<uint64_t>{n, 4} : std::vector<uint64_t>{n, 1};
    }
    auto group = [&](std::vector<uint64_t> dims, uint32_t out_idx) {
        SpecializedBroadcastGroup g;
        g.output_dims = dims;
        g.numel = dims[0] * dims[1];
        g.output_indices = {out_idx};
        g.used_input_slots = {0u};
        g.used_input_broadcast_offset_required = {false};
        g.used_input_visible_dims = {{n, 4}};
        g.used_input_visible_strides = {{4, 1}};
        g.used_input_load_kinds = {SpecializedInputLoadKind::ScalarPack};
        g.node_dims = node_dims;
        return g;
    };
    return TilingCase{stage, {group({n, 4}, 0u), group({n, 1}, 1u)}, e};
}

}  // namespace

TEST(ViewTilingRows, ColumnGradientsAreEmittedOneThreadPerRowWithTheSharedChainOnce) {
    const TilingCase c = tilingCase(1031);
    const FusedKernelFormSelection selection = CudaSourceEmitter::selectBroadcastForm(c.stage, c.groups);
    ASSERT_EQ(selection.form, FusedKernelForm::BroadcastViewTilingRows);
    EXPECT_EQ(selection.elements_per_thread, 4U);
    const std::string source = CudaSourceEmitter::emitSpecializedBroadcast(c.stage, c.groups, selection, "k");
    // exp(x_0 + x_1 + x_2 + x_3) once a thread, shared by the loss and the four column gradients; each column read
    // once.
    EXPECT_EQ(countOf(source, "expf("), 1U) << source;
    EXPECT_EQ(countOf(source, "in0["), 4U) << source;
    // The loss at the row; the gradient's four adjacent FP32 values at the row's source elements, as one 16-byte store
    // where the address is aligned, one store each where not.
    EXPECT_NE(source.find("out1[row]"), std::string::npos) << source;
    EXPECT_NE(source.find("alignas(16) float packed_out0[4]"), std::string::npos) << source;
    EXPECT_NE(source.find("out0 + source_idx_0"), std::string::npos) << source;
    EXPECT_NE(source.find("*reinterpret_cast<uint4*>(dst)"), std::string::npos) << source;
    EXPECT_NE(source.find("dst[3] = packed_out0[3]"), std::string::npos) << source;
    // The scatters' own index decode (svbw_*) is not emitted.
    EXPECT_EQ(source.find("svbw_"), std::string::npos) << source;
}

TEST(ViewTilingRows, ViewsThatDoNotTileTheirSourceKeepTheIndexMappedForm) {
    TilingCase c = tilingCase(1031);
    // Drop column 3's scatter from the tiling: offsets 0, 1, 2 cover three quarters of the source.
    PhysicalExpression expr = c.stage.expr;
    for (ExprNode& node : expr.nodes) {
        if (node.op == ExprOp::STRIDED_VIEW_BACKWARD && node.view_element_offset == 3) node.view_element_offset = 2;
    }
    const CompiledExecutionStage stage(expr, std::shared_ptr<CompiledEquation>{}, c.stage.input_value_ids, c.stage.outputs);
    EXPECT_EQ(CudaSourceEmitter::selectBroadcastForm(stage, c.groups).form, FusedKernelForm::BroadcastIndexMapped);
}

// Emitter-level regression tests for index mapping in index-aware fused kernels: RoPE partner
// loads, strided views broadcast by their parent, shape aliases under the tiled logical-transpose
// consumer, 32-bit index eligibility for source-side spans, the batched FP8 transposed broadcast
// pair path, gather addressing from a single coordinate decode, and out-of-range gather indices. Stages and broadcast groups
// are built directly, as the runtime planner would resolve them for the shapes in each comment.
#include "Utilities/Expression/CudaSourceEmitter.h"
#include "Utilities/Expression/EquationCompiler.h"

#include <gtest/gtest.h>

#include <cmath>
#include <iomanip>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

struct StageBuilder {
    PhysicalExpression expr;

    uint32_t push(const ExprNode& node) {
        expr.nodes.push_back(node);
        return static_cast<uint32_t>(expr.nodes.size() - 1);
    }
    uint32_t input(const std::string& name, DataType dtype) {
        const uint32_t slot = static_cast<uint32_t>(expr.inputs.size());
        expr.inputs.push_back(NamedInput{.name = name, .slot = slot, .kind = NamedInput::Kind::Tensor});
        ExprNode n{};
        n.op = ExprOp::INPUT;
        n.input_slot = slot;
        n.input_tensor_dtype = dtype;
        n.output_dtype = dtype;
        n.compute_dtype = dtype;
        return push(n);
    }
    uint32_t binary(ExprOp op, uint32_t lhs, uint32_t rhs, DataType compute, DataType output) {
        ExprNode n{};
        n.op = op;
        n.lhs = lhs;
        n.rhs = rhs;
        n.compute_dtype = compute;
        n.output_dtype = output;
        return push(n);
    }
    uint32_t unary(ExprOp op, uint32_t lhs, DataType compute, DataType output) {
        ExprNode n{};
        n.op = op;
        n.lhs = lhs;
        n.compute_dtype = compute;
        n.output_dtype = output;
        return push(n);
    }
    CompiledExecutionStage compiled(uint32_t output_node,
                                    MaterializedTensorLayout layout = MaterializedTensorLayout::RowMajor) const {
        PhysicalExpression e = expr;
        e.output_node = output_node;
        std::vector<uint32_t> ids;
        for (uint32_t i = 0; i < expr.inputs.size(); ++i) ids.push_back(i);
        return CompiledExecutionStage(
            e,
            std::shared_ptr<CompiledEquation>{},
            ids,
            {CompiledStageOutput{.name = "out0", .local_node_idx = output_node, .value_id = 100u, .materialized_layout = layout}});
    }
};

struct GroupInput {
    uint32_t slot;
    std::vector<uint64_t> broadcast_strides;  // per output axis, 0 = broadcast
    std::vector<uint64_t> visible_dims;
    std::vector<uint64_t> visible_strides;
};

SpecializedBroadcastGroup makeGroup(const std::vector<uint64_t>& output_dims,
                                    const std::vector<GroupInput>& inputs,
                                    const std::vector<std::vector<uint64_t>>& node_dims) {
    SpecializedBroadcastGroup g;
    g.numel = 1;
    for (uint64_t d : output_dims) g.numel *= d;
    g.output_dims = output_dims;
    g.output_indices = {0u};
    std::vector<uint64_t> output_strides(output_dims.size(), 1);
    for (size_t i = output_dims.size(); i-- > 1;) output_strides[i - 1] = output_strides[i] * output_dims[i];
    for (size_t axis = 0; axis < output_dims.size(); ++axis) {
        g.active_axes.push_back(SpecializedBroadcastAxis{.dim = output_dims[axis], .output_stride = output_strides[axis], .input_strides = {}});
    }
    for (const GroupInput& in : inputs) {
        g.used_input_slots.push_back(in.slot);
        g.used_input_broadcast_offset_required.push_back(true);
        g.used_input_visible_dims.push_back(in.visible_dims);
        g.used_input_visible_strides.push_back(in.visible_strides);
        g.used_input_load_kinds.push_back(SpecializedInputLoadKind::ScalarPack);
        for (size_t axis = 0; axis < output_dims.size(); ++axis) g.active_axes[axis].input_strides.push_back(in.broadcast_strides[axis]);
    }
    g.node_dims = node_dims;
    return g;
}

uint32_t ropeOf(StageBuilder& b, uint32_t lhs, bool interleaved) {
    ExprNode n{};
    n.op = ExprOp::ROPE;
    n.rope.emplace();
    n.lhs = lhs;
    n.compute_dtype = DataType::FP32;
    n.output_dtype = DataType::BF16;
    n.rope->interleaved = interleaved;
    return b.push(n);
}

}  // namespace

TEST(FusedIndexMappingEmitter, RopePartnerReadsEachInputAtItsOwnOffset) {
    // rope(x + bias): x [2,4,16,64], bias [64] broadcast along every axis but the head dim.
    StageBuilder b;
    const uint32_t x = b.input("x", DataType::BF16);
    const uint32_t bias = b.input("bias", DataType::BF16);
    const uint32_t sum = b.binary(ExprOp::ADD, x, bias, DataType::FP32, DataType::FP32);
    const uint32_t rope = ropeOf(b, sum, false);
    const CompiledExecutionStage stage = b.compiled(rope);
    const std::vector<uint64_t> dims{2, 4, 16, 64};
    const SpecializedBroadcastGroup group =
        makeGroup(dims,
                  {{0, {4096, 1024, 64, 1}, dims, {4096, 1024, 64, 1}}, {1, {0, 0, 0, 1}, {64}, {1}}},
                  {dims, {64}, dims, dims});
    const std::string source = CudaSourceEmitter::emitSpecializedBroadcast(stage, {group}, "rope_kernel");

    // The partner differs only in the head-dim coordinate: each input moves from its own offset
    // (bias moves along its only axis). Reading at a flat output index runs past the 64-element bias.
    EXPECT_EQ(CudaSourceEmitter::specializedBroadcastElementsPerThread(stage, {group}), 2u);
    EXPECT_NE(source.find("const unsigned int in1_offset_e1 = in1_offset_e0 + (rope_d1 - rope_d0);"), std::string::npos) << source;
    EXPECT_NE(source.find("const unsigned int in0_offset_e1 = in0_offset_e0 + (rope_d1 - rope_d0);"), std::string::npos) << source;
    EXPECT_EQ(source.find("[rope_peer_idx]"), std::string::npos) << source;
}

TEST(FusedIndexMappingEmitter, RopePairPerThreadComputesTheAngleOncePerPair) {
    StageBuilder b;
    const uint32_t x = b.input("x", DataType::BF16);
    const uint32_t rope = ropeOf(b, x, false);
    const CompiledExecutionStage stage = b.compiled(rope);
    const std::vector<uint64_t> dims{2, 4, 16, 64};
    const SpecializedBroadcastGroup group = makeGroup(dims, {{0, {4096, 1024, 64, 1}, dims, {4096, 1024, 64, 1}}}, {dims, dims});
    ASSERT_EQ(CudaSourceEmitter::specializedBroadcastElementsPerThread(stage, {group}), 2u);
    const std::string source = CudaSourceEmitter::emitSpecializedBroadcast(stage, {group}, "rope_kernel");
    size_t count = 0;
    for (size_t pos = source.find("sincospif("); pos != std::string::npos; pos = source.find("sincospif(", pos + 1)) ++count;
    EXPECT_EQ(count, 1u) << source;
    // Both lanes use the per-element formulas: first lane cur*c - peer*s, second lane peer*s + cur*c.
    EXPECT_NE(source.find("rope_out0 = rope_v0 * rope_c - rope_v1 * rope_s;"), std::string::npos) << source;
    EXPECT_NE(source.find("rope_out1 = rope_v0 * rope_s + rope_v1 * rope_c;"), std::string::npos) << source;
    EXPECT_NE(source.find("out0[e0] = "), std::string::npos);
    EXPECT_NE(source.find("out0[e1] = "), std::string::npos);
    // Unscaled frequencies come from an emit-time table of turns per position (freq / 2pi, as a
    // two-float hi + lo pair computed in double), not a powf per pair.
    EXPECT_NE(source.find("static const float2 rope_turns_table[] = {{0.159154937f, 6.42063824e-09f}, "), std::string::npos)
        << source;
    EXPECT_EQ(source.find("powf("), std::string::npos) << source;
    // Exact angle reduction: the rounded product is pinned (no FMA contraction), its rounding error is
    // recovered with an FMA, whole turns are dropped exactly, and sincospif evaluates the remainder.
    EXPECT_NE(source.find("const float rope_t_hi = __fmul_rn(rope_position, rope_turns.x);"), std::string::npos) << source;
    EXPECT_NE(source.find("const float rope_t_lo = fmaf(rope_position, rope_turns.y, fmaf(rope_position, rope_turns.x, -rope_t_hi));"),
              std::string::npos)
        << source;
    EXPECT_NE(source.find("const float rope_r = (rope_t_hi - rintf(rope_t_hi)) + rope_t_lo;"), std::string::npos) << source;
    EXPECT_EQ(source.find("sincosf("), std::string::npos) << source;
}

namespace {
uint32_t dynamicNtkRopeOf(StageBuilder& b, uint32_t lhs) {
    ExprNode n{};
    n.op = ExprOp::ROPE;
    n.rope.emplace();
    n.lhs = lhs;
    n.compute_dtype = DataType::FP32;
    n.output_dtype = DataType::BF16;
    n.rope->scaling_kind = RotaryScalingKind::DynamicNTK;
    n.rope->scaling_factor = 2.0;
    n.rope->original_max_position_embeddings = 8;  // the sequence extent (16) exceeds it, so the base is scaled
    return b.push(n);
}
}  // namespace

TEST(FusedIndexMappingEmitter, DynamicNtkRopeWithStaticSequenceLengthUsesAnEmitTimeTable) {
    // The pair-per-thread kernel has no dynamic effective-length input, so the sequence length (16)
    // is an emit-time constant and so is DynamicNTK's scaled base: base' = 1e4 * (2*16/8 - 1)^(64/62).
    StageBuilder b;
    const uint32_t x = b.input("x", DataType::BF16);
    const CompiledExecutionStage stage = b.compiled(dynamicNtkRopeOf(b, x));
    const std::vector<uint64_t> dims{2, 4, 16, 64};
    const SpecializedBroadcastGroup group = makeGroup(dims, {{0, {4096, 1024, 64, 1}, dims, {4096, 1024, 64, 1}}}, {dims, dims});
    ASSERT_EQ(CudaSourceEmitter::specializedBroadcastElementsPerThread(stage, {group}), 2u);
    const std::string source = CudaSourceEmitter::emitSpecializedBroadcast(stage, {group}, "rope_kernel");
    EXPECT_EQ(source.find("powf("), std::string::npos) << source;
    EXPECT_EQ(source.find("rope_log2_table"), std::string::npos) << source;
    // Pair 1: (1e4 * 3^(64/62))^(-2/64) / 2pi, split into float hi + lo.
    const long double base = 10000.0L * std::pow(3.0L, 64.0L / 62.0L);
    const float pair1 = static_cast<float>(std::pow(base, -2.0L / 64.0L) / 6.283185307179586476925286766559L);
    std::ostringstream expected;
    expected << std::setprecision(9) << "{0.159154937f, 6.42063824e-09f}, {" << pair1 << "f, ";
    EXPECT_NE(source.find("static const float2 rope_turns_table[] = {" + expected.str()), std::string::npos) << expected.str() << "\n"
                                                                                                             << source;
    EXPECT_NE(source.find("sincospif(2.0f * rope_r, &rope_s, &rope_c);"), std::string::npos) << source;
}

TEST(FusedIndexMappingEmitter, DynamicNtkRopeOnThePerElementPathBuildsItsFrequencyInFloatFloat) {
    // rope(x[1,4,16,64]) + y[2,4,16,64] keeps the per-element RoPE path, whose sequence length can be
    // a runtime value, so the kernel builds turns = [base^(-2i/R) / 2pi] * ratio^(-2i/(R-2)) in
    // float-float with table-driven log2/exp2 (no powf), then uses the same exact angle reduction.
    StageBuilder b;
    const uint32_t x = b.input("x", DataType::BF16);
    const uint32_t y = b.input("y", DataType::BF16);
    const uint32_t sum = b.binary(ExprOp::ADD, dynamicNtkRopeOf(b, x), y, DataType::FP32, DataType::BF16);
    const CompiledExecutionStage stage = b.compiled(sum);
    const std::vector<uint64_t> dims{2, 4, 16, 64};
    const std::vector<uint64_t> x_dims{1, 4, 16, 64};
    const SpecializedBroadcastGroup group = makeGroup(
        dims, {{0, {0, 1024, 64, 1}, x_dims, {4096, 1024, 64, 1}}, {1, {4096, 1024, 64, 1}, dims, {4096, 1024, 64, 1}}}, {x_dims, dims, x_dims, dims});
    ASSERT_EQ(CudaSourceEmitter::specializedBroadcastElementsPerThread(stage, {group}), 1u);
    const std::string source = CudaSourceEmitter::emitSpecializedBroadcast(stage, {group}, "rope_kernel");
    EXPECT_EQ(source.find("powf("), std::string::npos) << source;
    EXPECT_NE(source.find("static const float4 rope_log2_table[] = "), std::string::npos) << source;
    EXPECT_NE(source.find("static const float2 rope_exp2_table[] = "), std::string::npos) << source;
    EXPECT_NE(source.find("static const float2 rope_ntk_exponent[] = "), std::string::npos) << source;
    EXPECT_NE(source.find("if (rope_seq_len > 8.0f) {"), std::string::npos) << source;
    // The series arguments are renormalized before their higher-order terms use the hi part alone.
    EXPECT_NE(source.find("const float rope_u_lo = rope_u0_lo - (rope_u_hi - rope_u0);"), std::string::npos) << source;
    EXPECT_NE(source.find("const float rope_v_lo = rope_v0_lo - (rope_v_hi - rope_v0);"), std::string::npos) << source;
    EXPECT_NE(source.find("rope_turns = make_float2(rope_tn_hi, rope_tn_lo);"), std::string::npos) << source;
    EXPECT_NE(source.find("sincospif(2.0f * rope_r, &rope_s, &rope_c);"), std::string::npos) << source;
}

TEST(FusedIndexMappingEmitter, BroadcastRopeResultKeepsPerElementPartnerAtInputOffset) {
    // rope(x[1,4,16,64]) + y[2,4,16,64]: the RoPE result is broadcast over the batch, so the stage
    // keeps the per-element RoPE path; its partner read must still use x's own offset.
    StageBuilder b;
    const uint32_t x = b.input("x", DataType::BF16);
    const uint32_t y = b.input("y", DataType::BF16);
    const uint32_t rope = ropeOf(b, x, false);
    const uint32_t sum = b.binary(ExprOp::ADD, rope, y, DataType::FP32, DataType::BF16);
    const CompiledExecutionStage stage = b.compiled(sum);
    const std::vector<uint64_t> dims{2, 4, 16, 64};
    const std::vector<uint64_t> x_dims{1, 4, 16, 64};
    const SpecializedBroadcastGroup group = makeGroup(
        dims, {{0, {0, 1024, 64, 1}, x_dims, {4096, 1024, 64, 1}}, {1, {4096, 1024, 64, 1}, dims, {4096, 1024, 64, 1}}}, {x_dims, dims, x_dims, dims});
    EXPECT_EQ(CudaSourceEmitter::specializedBroadcastElementsPerThread(stage, {group}), 1u);
    const std::string source = CudaSourceEmitter::emitSpecializedBroadcast(stage, {group}, "rope_kernel");
    EXPECT_NE(source.find("in0[(rope_first_lane ? (static_cast<unsigned long long>(in0_offset) + rope_peer_abs_delta)"), std::string::npos)
        << source;
    EXPECT_EQ(source.find("[rope_peer_idx]"), std::string::npos) << source;
}

TEST(FusedIndexMappingEmitter, RopePartnerOnStridedInputScalesDeltaByInnerStride) {
    // Interleaved RoPE on a [2,4,16,64] input whose head dim has stride 2 (every other column).
    StageBuilder b;
    const uint32_t x = b.input("x", DataType::BF16);
    const uint32_t rope = ropeOf(b, x, true);
    const CompiledExecutionStage stage = b.compiled(rope);
    const std::vector<uint64_t> dims{2, 4, 16, 64};
    const SpecializedBroadcastGroup group = makeGroup(dims, {{0, {8192, 2048, 128, 2}, dims, {8192, 2048, 128, 2}}}, {dims, dims});
    const std::string source = CudaSourceEmitter::emitSpecializedBroadcast(stage, {group}, "rope_kernel");
    EXPECT_NE(source.find("const unsigned int in0_offset_e1 = in0_offset_e0 + (rope_d1 - rope_d0) * 2U;"), std::string::npos) << source;
}

TEST(FusedIndexMappingEmitter, StridedViewBroadcastByParentCollapsesBeforeDecodingCoordinates) {
    // view(x, dims [3,1], strides [4,1], offset 1) + y[3,4]: the view broadcasts along the last axis.
    StageBuilder b;
    const uint32_t x = b.input("x", DataType::FP32);
    const uint32_t y = b.input("y", DataType::FP32);
    ExprNode view{};
    view.op = ExprOp::STRIDED_VIEW;
    view.lhs = x;
    view.compute_dtype = DataType::FP32;
    view.output_dtype = DataType::FP32;
    view.view_dims = {3, 1};
    view.view_strides = {4, 1};
    view.view_element_offset = 1;
    const uint32_t sv = b.push(view);
    const uint32_t sum = b.binary(ExprOp::ADD, sv, y, DataType::FP32, DataType::FP32);
    const CompiledExecutionStage stage = b.compiled(sum);
    SpecializedBroadcastGroup group = makeGroup({3, 4}, {{0, {0, 0}, {3, 4}, {4, 1}}, {1, {4, 1}, {3, 4}, {4, 1}}}, {{3, 4}, {3, 4}, {3, 1}, {3, 4}});
    group.used_input_broadcast_offset_required = {false, true};
    const std::string source = CudaSourceEmitter::emitSpecializedBroadcast(stage, {group}, "sv_kernel");

    // The view's own index is the row: idx / 4. Decoding view coordinates straight from idx
    // would take row = idx % 3.
    EXPECT_NE(source.find("view_idx"), std::string::npos) << source;
    EXPECT_NE(source.find("((idx >> 2) % 3U)"), std::string::npos) << source;
}

namespace {

// reshape(x - m, [6, 2]) with x [2, 3, 2]; m is [2, 3, 2] or, broadcast along axis 1, [2, 1, 2].
CompiledExecutionStage reshapeOfDifferenceStage() {
    StageBuilder b;
    const uint32_t x = b.input("x", DataType::FP32);
    const uint32_t m = b.input("m", DataType::FP32);
    const uint32_t difference = b.binary(ExprOp::SUB, x, m, DataType::FP32, DataType::FP32);
    ExprNode reshape{};
    reshape.op = ExprOp::RESHAPE;
    reshape.lhs = difference;
    reshape.compute_dtype = DataType::FP32;
    reshape.output_dtype = DataType::FP32;
    reshape.reshape_dims = {6, 2};
    return b.compiled(b.push(reshape));
}

}  // namespace

TEST(FusedIndexMappingEmitter, ReshapeOverAPartialBroadcastEvaluatesTheOperandInTheReshapeSourceDims) {
    // m [2, 1, 2] broadcasts along an axis the reshape merges: in [6, 2] coordinates no broadcast strides reach it
    // (FusedEquation flags the group index_mapped_reshape). Its element for output idx is m[idx / 6, 0, idx % 2].
    const CompiledExecutionStage stage = reshapeOfDifferenceStage();
    SpecializedBroadcastGroup group = makeGroup({6, 2},
                                                {{0, {2, 1}, {2, 3, 2}, {6, 2, 1}}, {1, {2, 1}, {2, 1, 2}, {2, 2, 1}}},
                                                {{2, 3, 2}, {2, 1, 2}, {2, 3, 2}, {6, 2}});
    group.index_mapped_reshape = true;

    EXPECT_EQ(CudaSourceEmitter::specializedBroadcastElementsPerThread(stage, {group}), 1u);
    const std::string source = CudaSourceEmitter::emitSpecializedBroadcast(stage, {group}, "reshape_kernel");
    EXPECT_NE(source.find("logical_offset"), std::string::npos) << source;
    EXPECT_NE(source.find("((idx / 6U) & 1U)"), std::string::npos) << source;
    EXPECT_NE(source.find("(idx & 1U)"), std::string::npos) << source;
}

TEST(FusedIndexMappingEmitter, ReshapeWithoutAHiddenBroadcastKeepsTheBroadcastPath) {
    // The same stage with m [2, 3, 2]: nothing broadcasts, so the reshape is a plain alias.
    const CompiledExecutionStage stage = reshapeOfDifferenceStage();
    const SpecializedBroadcastGroup group = makeGroup({6, 2},
                                                      {{0, {2, 1}, {2, 3, 2}, {6, 2, 1}}, {1, {2, 1}, {2, 3, 2}, {6, 2, 1}}},
                                                      {{2, 3, 2}, {2, 3, 2}, {2, 3, 2}, {6, 2}});
    const std::string source = CudaSourceEmitter::emitSpecializedBroadcast(stage, {group}, "reshape_kernel");
    EXPECT_EQ(source.find("logical_offset"), std::string::npos) << source;
}

TEST(FusedIndexMappingEmitter, IndexMappedStagesLaunchOneElementPerThread) {
    // view(x) + y, all BF16 with BF16 compute: the vector2 storage check accepts it, but the index-mapped emitter
    // writes one element per thread, so the launch must not count two.
    StageBuilder b;
    const uint32_t x = b.input("x", DataType::BF16);
    const uint32_t y = b.input("y", DataType::BF16);
    ExprNode view{};
    view.op = ExprOp::STRIDED_VIEW;
    view.lhs = x;
    view.compute_dtype = DataType::BF16;
    view.output_dtype = DataType::BF16;
    view.view_dims = {3, 4};
    view.view_strides = {4, 1};
    const uint32_t sv = b.push(view);
    const uint32_t sum = b.binary(ExprOp::ADD, sv, y, DataType::BF16, DataType::BF16);
    const CompiledExecutionStage stage = b.compiled(sum);
    const SpecializedBroadcastGroup group =
        makeGroup({3, 4}, {{0, {4, 1}, {3, 4}, {4, 1}}, {1, {4, 1}, {3, 4}, {4, 1}}}, {{3, 4}, {3, 4}, {3, 4}, {3, 4}});
    EXPECT_EQ(CudaSourceEmitter::specializedBroadcastElementsPerThread(stage, {group}), 1u);
}

TEST(FusedIndexMappingEmitter, LogicalTransposeConsumerCollapsesUnsqueezedOperand) {
    // x[4,6]^T + b[6].unsqueeze(1): b is [6,1], broadcast across the 4 output columns.
    StageBuilder b;
    const uint32_t x = b.input("x", DataType::FP32);
    const uint32_t bias = b.input("b", DataType::FP32);
    const uint32_t t = b.unary(ExprOp::TRANSPOSE, x, DataType::FP32, DataType::FP32);
    ExprNode unsq{};
    unsq.op = ExprOp::UNSQUEEZE;
    unsq.lhs = bias;
    unsq.compute_dtype = DataType::FP32;
    unsq.output_dtype = DataType::FP32;
    unsq.unsqueeze_axes = {1};
    const uint32_t u = b.push(unsq);
    const uint32_t sum = b.binary(ExprOp::ADD, t, u, DataType::FP32, DataType::FP32);
    const CompiledExecutionStage stage = b.compiled(sum);
    const SpecializedBroadcastGroup group =
        makeGroup({6, 4}, {{0, {0, 0}, {4, 6}, {6, 1}}, {1, {1, 0}, {6}, {1}}}, {{4, 6}, {6}, {6, 4}, {6, 1}, {6, 4}});
    ASSERT_TRUE(CudaSourceEmitter::specializedBroadcastUsesTiledLogicalTransposeConsumerLaunch(stage, {group}));
    const std::string source = CudaSourceEmitter::emitSpecializedBroadcast(stage, {group}, "tu_kernel");

    // b is read at the output row (out_idx / 4), never at the [6,4] output index itself.
    EXPECT_NE(source.find("alias_idx"), std::string::npos) << source;
    EXPECT_NE(source.find("((out_idx >> 2) % 6U)"), std::string::npos) << source;
    // A broadcast kernel's output may alias an input (in-place updates), so its pointers are never __restrict__.
    EXPECT_EQ(source.find("__restrict__"), std::string::npos) << source;
}

TEST(FusedIndexMappingEmitter, LogicalTransposeConsumerReadsAFrontierSharedByEveryBatch) {
    // a[3,70,45] * w[45,70]^T: w^T [70,45] broadcasts across a's batches. Every block reads its tile from w's one
    // matrix: the frontier's batch is the output's collapsed onto its own (none), not batchIdx.
    StageBuilder b;
    const uint32_t a = b.input("a", DataType::FP32);
    const uint32_t w = b.input("w", DataType::FP32);
    const uint32_t t = b.unary(ExprOp::TRANSPOSE, w, DataType::FP32, DataType::FP32);
    const uint32_t product = b.binary(ExprOp::MUL, a, t, DataType::FP32, DataType::FP32);
    const CompiledExecutionStage stage = b.compiled(product);
    const SpecializedBroadcastGroup group = makeGroup(
        {3, 70, 45}, {{0, {3150, 45, 1}, {3, 70, 45}, {3150, 45, 1}}, {1, {0, 0, 0}, {45, 70}, {70, 1}}},
        {{3, 70, 45}, {45, 70}, {70, 45}, {3, 70, 45}});
    ASSERT_TRUE(CudaSourceEmitter::specializedBroadcastUsesTiledLogicalTransposeConsumerLaunch(stage, {group}));
    const std::string source = CudaSourceEmitter::emitSpecializedBroadcast(stage, {group}, "shared_frontier_kernel");
    EXPECT_NE(source.find("frontierMatrixOffset_" + std::to_string(t)), std::string::npos) << source;
    EXPECT_EQ(source.find("frontierBatch_" + std::to_string(t) + " = batchIdx;"), std::string::npos) << source;
}

TEST(FusedIndexMappingEmitter, TransposeOfAUnitAxisIsAnAliasNotATile) {
    // x[5,7] + b[5]^T with b taken as a row: b^T is [5,1], which moves no data. No tile; the index-mapped form reads b
    // at the output row.
    StageBuilder b;
    const uint32_t x = b.input("x", DataType::FP32);
    const uint32_t bias = b.input("b", DataType::FP32);
    ExprNode transpose{};
    transpose.op = ExprOp::TRANSPOSE;
    transpose.lhs = bias;
    transpose.compute_dtype = DataType::FP32;
    transpose.output_dtype = DataType::FP32;
    transpose.transpose_vector_as_row = true;
    const uint32_t t = b.push(transpose);
    const uint32_t sum = b.binary(ExprOp::ADD, x, t, DataType::FP32, DataType::FP32);
    const CompiledExecutionStage stage = b.compiled(sum);
    const SpecializedBroadcastGroup group =
        makeGroup({5, 7}, {{0, {7, 1}, {5, 7}, {7, 1}}, {1, {1, 0}, {5}, {1}}}, {{5, 7}, {5}, {5, 1}, {5, 7}});
    EXPECT_FALSE(CudaSourceEmitter::specializedBroadcastUsesTiledLogicalTransposeConsumerLaunch(stage, {group}));
    EXPECT_EQ(CudaSourceEmitter::selectBroadcastForm(stage, {group}).form, FusedKernelForm::BroadcastIndexMapped);
    const std::string source = CudaSourceEmitter::emitSpecializedBroadcast(stage, {group}, "unit_transpose_kernel");
    EXPECT_EQ(source.find("TILE_DIM"), std::string::npos) << source;
}

TEST(FusedIndexMappingEmitter, SourceSideSpansBeyond32BitsDisableUInt32IndexMath) {
    // Small output, large source: a [1024, 64] slice whose rows are 5e6 elements apart.
    SpecializedBroadcastGroup group = makeGroup({1024, 64}, {{0, {5000000, 1}, {1024, 64}, {5000000, 1}}}, {{1024, 64}, {1024, 64}});
    EXPECT_FALSE(CudaSourceEmitter::specializedBroadcastUsesUInt32IndexMath({group}));

    // A gathered tensor larger than 2^32 elements, e.g. [32768, 152064] logits, in node_dims.
    SpecializedBroadcastGroup gather = makeGroup({32768, 1}, {{0, {1, 0}, {32768, 1}, {1, 1}}}, {{32768, 1}, {32768, 152064}});
    EXPECT_FALSE(CudaSourceEmitter::specializedBroadcastUsesUInt32IndexMath({gather}));

    // The ordinary case stays on 32-bit index math.
    SpecializedBroadcastGroup dense = makeGroup({1024, 64}, {{0, {64, 1}, {1024, 64}, {64, 1}}}, {{1024, 64}, {1024, 64}});
    EXPECT_TRUE(CudaSourceEmitter::specializedBroadcastUsesUInt32IndexMath({dense}));
}

TEST(FusedIndexMappingEmitter, BatchedFp8TransposedBroadcastPairLanesIncludeBatchOffset) {
    // [2,8,8] FP8 x + bias[8], transposed output: every batch after the first must read its own matrix.
    for (const DataType compute : {DataType::FP32, DataType::BF16}) {
        StageBuilder b;
        const uint32_t x = b.input("x", DataType::FP8_E4M3);
        const uint32_t bias = b.input("b", DataType::FP8_E4M3);
        const uint32_t sum = b.binary(ExprOp::ADD, x, bias, compute, DataType::FP8_E4M3);
        const CompiledExecutionStage stage = b.compiled(sum, MaterializedTensorLayout::Transposed);
        SpecializedBroadcastGroup group;
        group.numel = 128;
        group.output_dims = {2, 8, 8};
        group.output_indices = {0u};
        group.used_input_slots = {0u, 1u};
        group.used_input_broadcast_offset_required = {true, true};
        group.used_input_visible_dims = {{2, 8, 8}, {8}};
        group.used_input_visible_strides = {{64, 8, 1}, {1}};
        group.used_input_load_kinds = {SpecializedInputLoadKind::NativeVector, SpecializedInputLoadKind::NativeVector};
        group.active_axes = {SpecializedBroadcastAxis{.dim = 2, .output_stride = 64, .input_strides = {64, 0}},
                             SpecializedBroadcastAxis{.dim = 8, .output_stride = 8, .input_strides = {8, 0}},
                             SpecializedBroadcastAxis{.dim = 8, .output_stride = 1, .input_strides = {1, 1}}};
        const std::string source = CudaSourceEmitter::emitSpecializedBroadcast(stage, {group}, "fp8_transposed_broadcast");
        EXPECT_NE(source.find("logical_idx_btp0_0 = matrixOffset + "), std::string::npos) << source;
    }
}

namespace {
size_t countOccurrences(const std::string& haystack, const std::string& needle) {
    size_t count = 0;
    for (size_t pos = haystack.find(needle); pos != std::string::npos; pos = haystack.find(needle, pos + needle.size())) ++count;
    return count;
}
}  // namespace

TEST(FusedIndexMappingEmitter, RankThreeGatherDecodesOutputCoordinatesOnce) {
    // take_along_axis(values, idx, axis=1): values [6,10,7] with storage strides {160,16,2}, idx
    // [6,3,7] with permuted strides {1,6,18}. Both addresses are built from one decode of the
    // output index: two divisions (by 7, then by 3), no modulo. Composing a logical source index
    // and decoding it again through the visible strides of each tensor took 8 modulos and 9
    // divisions, all 64-bit.
    StageBuilder b;
    const uint32_t values = b.input("values", DataType::FP32);
    const uint32_t idx = b.input("idx", DataType::INT32);
    ExprNode take{};
    take.op = ExprOp::TAKE_ALONG_AXIS;
    take.lhs = values;
    take.rhs = idx;
    take.compute_dtype = DataType::FP32;
    take.output_dtype = DataType::FP32;
    take.reduction_axes = {1};
    const uint32_t t = b.push(take);
    const CompiledExecutionStage stage = b.compiled(t);
    SpecializedBroadcastGroup group = makeGroup({6, 3, 7},
                                                {{0, {0, 0, 0}, {6, 10, 7}, {160, 16, 2}}, {1, {0, 0, 0}, {6, 3, 7}, {1, 6, 18}}},
                                                {{6, 10, 7}, {6, 3, 7}, {6, 3, 7}});
    group.used_input_broadcast_offset_required = {false, false};
    ASSERT_TRUE(CudaSourceEmitter::specializedBroadcastUsesUInt32IndexMath({group}));
    const std::string source = CudaSourceEmitter::emitSpecializedBroadcast(stage, {group}, "take_kernel");

    EXPECT_EQ(countOccurrences(source, " % "), 0u) << source;
    EXPECT_EQ(countOccurrences(source, " / "), 2u) << source;
    EXPECT_EQ(source.find("unsigned long long"), std::string::npos) << source;
    EXPECT_EQ(source.find("input_residual"), std::string::npos) << source;
    EXPECT_NE(source.find("in1[take_g0_im2_0_q1 + take_g0_im2_0_c1 * 6U + take_g0_im2_0_c2 * 18U]"), std::string::npos) << source;
    EXPECT_NE(source.find("take_g0_im2_0_q1 * 160U + (take_gather_idx_g0_im2_0 << 4) + (take_g0_im2_0_c2 << 1)"),
              std::string::npos)
        << source;
}

namespace {
// take_along_axis(values[6,10], idx[6,4], axis=1) with the given index dtype; FP32 values.
CompiledExecutionStage gatherStage(DataType index_dtype) {
    StageBuilder b;
    const uint32_t values = b.input("values", DataType::FP32);
    const uint32_t idx = b.input("idx", index_dtype);
    ExprNode take{};
    take.op = ExprOp::TAKE_ALONG_AXIS;
    take.lhs = values;
    take.rhs = idx;
    take.compute_dtype = DataType::FP32;
    take.output_dtype = DataType::FP32;
    take.reduction_axes = {1};
    return b.compiled(b.push(take));
}

SpecializedBroadcastGroup gatherGroup() {
    SpecializedBroadcastGroup group =
        makeGroup({6, 4}, {{0, {0, 0}, {6, 10}, {16, 1}}, {1, {0, 0}, {6, 4}, {4, 1}}}, {{6, 10}, {6, 4}, {6, 4}});
    group.used_input_broadcast_offset_required = {false, false};
    return group;
}
}  // namespace

TEST(FusedIndexMappingEmitter, OutOfRangeGatherIndexReadsZeroAndStaysInsideTheSource) {
    // An index at or past the gather-axis length (10) yields 0, as an out-of-vocabulary
    // embedding row does. Its gather coordinate is 0, so the load stays inside the source. With
    // UINT32 indices and 32-bit index math the bound check is one 32-bit compare.
    const std::string source = CudaSourceEmitter::emitSpecializedBroadcast(gatherStage(DataType::UINT32), {gatherGroup()}, "take_kernel");
    EXPECT_NE(source.find("const bool take_in_range_g0_im2_0 = take_gather_idx_g0_im2_0_raw < 10U;"), std::string::npos)
        << source;
    EXPECT_NE(source.find("take_gather_idx_g0_im2_0 = take_in_range_g0_im2_0 ? take_gather_idx_g0_im2_0_raw : 0U;"),
              std::string::npos)
        << source;
    EXPECT_NE(source.find("= take_in_range_g0_im2_0 ? t0_"), std::string::npos) << source;
    EXPECT_NE(source.find(" : 0.0f;"), std::string::npos) << source;
    EXPECT_EQ(source.find("unsigned long long"), std::string::npos) << source;
    // Index-mapped kernels follow the broadcast rule: no __restrict__ pointers.
    EXPECT_EQ(source.find("__restrict__"), std::string::npos) << source;
}

TEST(FusedIndexMappingEmitter, Uint64GatherIndexIsBoundsCheckedBeforeNarrowing) {
    // 32-bit index math narrows the gathered index to unsigned int. A UINT64 index of 2^32 + 3
    // would wrap to 3, an in-range element, so the bound is checked on the full 64-bit value.
    const std::string source = CudaSourceEmitter::emitSpecializedBroadcast(gatherStage(DataType::UINT64), {gatherGroup()}, "take_kernel");
    ASSERT_TRUE(CudaSourceEmitter::specializedBroadcastUsesUInt32IndexMath({gatherGroup()}));
    EXPECT_NE(source.find("const unsigned long long take_gather_idx_g0_im2_0_raw = "), std::string::npos) << source;
    EXPECT_NE(source.find("take_gather_idx_g0_im2_0_raw < 10ULL;"), std::string::npos) << source;
    EXPECT_NE(source.find("? static_cast<unsigned int>(take_gather_idx_g0_im2_0_raw) : 0U;"), std::string::npos) << source;
}

TEST(FusedIndexMappingEmitter, LogicalTransposeConsumerVectorizesLaneMathOnlyForHalfPrecisionCompute) {
    // x[35,67]^T + y[35,67]^T. The consumer's "vectorized" path evaluates two output lanes (rows
    // out_idx and out_idx + numRows, stored separately) with half2/bfloat162 arithmetic. FP32
    // compute (the default) has no packed arithmetic to gain and stays per lane.
    struct Case {
        DataType storage;
        DataType compute;
        uint32_t expected_vectorized;
    };
    const std::vector<Case> cases = {{DataType::FP16, DataType::FP32, 0u},
                                     {DataType::FP16, DataType::FP16, 1u},
                                     {DataType::BF16, DataType::FP32, 0u},
                                     {DataType::BF16, DataType::BF16, 1u},
                                     {DataType::FP8_E4M3, DataType::FP32, 0u},
                                     {DataType::FP8_E4M3, DataType::BF16, 1u}};
    for (const Case& c : cases) {
        StageBuilder b;
        const uint32_t x = b.input("x", c.storage);
        const uint32_t y = b.input("y", c.storage);
        const uint32_t xt = b.unary(ExprOp::TRANSPOSE, x, c.storage, c.storage);
        const uint32_t yt = b.unary(ExprOp::TRANSPOSE, y, c.storage, c.storage);
        const uint32_t sum = b.binary(ExprOp::ADD, xt, yt, c.compute, c.storage);
        const CompiledExecutionStage stage = b.compiled(sum);
        const SpecializedBroadcastGroup group = makeGroup(
            {67, 35}, {{0, {0, 0}, {35, 67}, {67, 1}}, {1, {0, 0}, {35, 67}, {67, 1}}}, {{35, 67}, {35, 67}, {67, 35}, {67, 35}, {67, 35}});
        ASSERT_TRUE(CudaSourceEmitter::specializedBroadcastUsesTiledLogicalTransposeConsumerLaunch(stage, {group}));
        EXPECT_EQ(CudaSourceEmitter::tiledLogicalTransposeConsumerVectorizedOutputCount(stage, {group}), c.expected_vectorized)
            << "storage " << static_cast<int>(c.storage) << " compute " << static_cast<int>(c.compute);
    }
}

TEST(FusedIndexMappingEmitter, LogicalTransposeConsumerMixedAndComputedFrontiersVectorizeWithFp16Compute) {
    const SpecializedBroadcastGroup dense_group = makeGroup(
        {65, 37}, {{0, {0, 0}, {37, 65}, {65, 1}}, {1, {0, 0}, {37, 65}, {65, 1}}}, {{37, 65}, {37, 65}, {65, 37}, {65, 37}, {65, 37}});
    for (const DataType compute : {DataType::FP32, DataType::FP16}) {
        // FP8 x and FP16 y frontiers, FP16 output.
        StageBuilder b;
        const uint32_t x = b.input("x", DataType::FP8_E4M3);
        const uint32_t y = b.input("y", DataType::FP16);
        const uint32_t xt = b.unary(ExprOp::TRANSPOSE, x, DataType::FP8_E4M3, DataType::FP8_E4M3);
        const uint32_t yt = b.unary(ExprOp::TRANSPOSE, y, DataType::FP16, DataType::FP16);
        const uint32_t sum = b.binary(ExprOp::ADD, xt, yt, compute, DataType::FP16);
        const CompiledExecutionStage stage = b.compiled(sum);
        ASSERT_TRUE(CudaSourceEmitter::specializedBroadcastUsesTiledLogicalTransposeConsumerLaunch(stage, {dense_group}));
        EXPECT_EQ(CudaSourceEmitter::tiledLogicalTransposeConsumerVectorizedOutputCount(stage, {dense_group}),
                  compute == DataType::FP16 ? 1u : 0u);
    }
    for (const DataType compute : {DataType::FP32, DataType::FP16}) {
        // Computed frontier: f = (x + pre_bias[67])^T, out = f + f.
        StageBuilder b;
        const uint32_t x = b.input("x", DataType::FP16);
        const uint32_t bias = b.input("pre_bias", DataType::FP16);
        const uint32_t pre = b.binary(ExprOp::ADD, x, bias, DataType::FP32, DataType::FP16);
        const uint32_t f = b.unary(ExprOp::TRANSPOSE, pre, DataType::FP16, DataType::FP16);
        const uint32_t out = b.binary(ExprOp::ADD, f, f, compute, DataType::FP16);
        const CompiledExecutionStage stage = b.compiled(out);
        const SpecializedBroadcastGroup group = makeGroup(
            {67, 35}, {{0, {0, 0}, {35, 67}, {67, 1}}, {1, {0, 0}, {67}, {1}}}, {{35, 67}, {67}, {35, 67}, {67, 35}, {67, 35}});
        ASSERT_TRUE(CudaSourceEmitter::specializedBroadcastUsesTiledLogicalTransposeConsumerLaunch(stage, {group}));
        EXPECT_EQ(CudaSourceEmitter::tiledLogicalTransposeConsumerVectorizedOutputCount(stage, {group}), compute == DataType::FP16 ? 1u : 0u);
    }
}

namespace {
// Where `name`'s first occurrence (its declaration) starts in the source; npos if absent.
size_t declarationOf(const std::string& source, const std::string& name) { return source.find(" " + name); }

// Where the first name for node `node`'s value whose suffix ends in `tail` starts (its declaration); npos if absent.
// The suffix may carry a lane's part before `tail`.
size_t suffixedDeclarationOf(const std::string& source, uint32_t node, const std::string& tail) {
    std::smatch match;
    const std::regex name("\\bt" + std::to_string(node) + "(_\\w*)?" + tail + "\\b");
    return std::regex_search(source, match, name) ? static_cast<size_t>(match.position(0)) : std::string::npos;
}
}  // namespace

TEST(FusedIndexMappingEmitter, OperandsAreEmittedLastOperandFirst) {
    // Emitting an operand writes its declarations into the kernel. C++ leaves the order of two calls in one argument list
    // to the compiler: GCC ran the last operand first and clang the first, so the two builds wrote different kernel text.
    // The order is now stated as the last operand first, which GCC builds have always emitted.

    {
        // Tiled logical-transpose consumer, scalar lanes (FP32): out = neg(x^T) + abs(y^T), x and y [4,6].
        StageBuilder b;
        const uint32_t x = b.input("x", DataType::FP32);
        const uint32_t y = b.input("y", DataType::FP32);
        const uint32_t xt = b.unary(ExprOp::TRANSPOSE, x, DataType::FP32, DataType::FP32);
        const uint32_t yt = b.unary(ExprOp::TRANSPOSE, y, DataType::FP32, DataType::FP32);
        const uint32_t neg = b.unary(ExprOp::NEG, xt, DataType::FP32, DataType::FP32);
        const uint32_t abs = b.unary(ExprOp::ABS, yt, DataType::FP32, DataType::FP32);
        const uint32_t sum = b.binary(ExprOp::ADD, neg, abs, DataType::FP32, DataType::FP32);
        const CompiledExecutionStage stage = b.compiled(sum);
        const SpecializedBroadcastGroup group = makeGroup({6, 4},
                                                          {{0, {0, 0}, {4, 6}, {6, 1}}, {1, {0, 0}, {4, 6}, {6, 1}}},
                                                          {{4, 6}, {4, 6}, {6, 4}, {6, 4}, {6, 4}, {6, 4}, {6, 4}});
        ASSERT_TRUE(CudaSourceEmitter::specializedBroadcastUsesTiledLogicalTransposeConsumerLaunch(stage, {group}));
        ASSERT_EQ(CudaSourceEmitter::tiledLogicalTransposeConsumerVectorizedOutputCount(stage, {group}), 0u);
        const std::string source = CudaSourceEmitter::emitSpecializedBroadcast(stage, {group}, "order_kernel");
        const size_t lhs = declarationOf(source, "t" + std::to_string(neg) + "_im" + std::to_string(neg) + "_");
        const size_t rhs = declarationOf(source, "t" + std::to_string(abs) + "_im" + std::to_string(abs) + "_");
        ASSERT_NE(lhs, std::string::npos) << source;
        ASSERT_NE(rhs, std::string::npos) << source;
        EXPECT_LT(rhs, lhs) << source;
    }

    {
        // The same consumer's WHERE: where(x^T < y^T, neg(x^T), abs(y^T)). Its operands come false value, true value,
        // condition.
        StageBuilder b;
        const uint32_t x = b.input("x", DataType::FP32);
        const uint32_t y = b.input("y", DataType::FP32);
        const uint32_t xt = b.unary(ExprOp::TRANSPOSE, x, DataType::FP32, DataType::FP32);
        const uint32_t yt = b.unary(ExprOp::TRANSPOSE, y, DataType::FP32, DataType::FP32);
        const uint32_t less = b.binary(ExprOp::LESS, xt, yt, DataType::FP32, DataType::BOOLEAN);
        const uint32_t neg = b.unary(ExprOp::NEG, xt, DataType::FP32, DataType::FP32);
        const uint32_t abs = b.unary(ExprOp::ABS, yt, DataType::FP32, DataType::FP32);
        ExprNode where{};
        where.op = ExprOp::WHERE;
        where.lhs = less;
        where.rhs = neg;
        where.aux = abs;
        where.compute_dtype = DataType::FP32;
        where.output_dtype = DataType::FP32;
        const uint32_t selected = b.push(where);
        const CompiledExecutionStage stage = b.compiled(selected);
        const SpecializedBroadcastGroup group = makeGroup({6, 4},
                                                          {{0, {0, 0}, {4, 6}, {6, 1}}, {1, {0, 0}, {4, 6}, {6, 1}}},
                                                          {{4, 6}, {4, 6}, {6, 4}, {6, 4}, {6, 4}, {6, 4}, {6, 4}, {6, 4}});
        ASSERT_TRUE(CudaSourceEmitter::specializedBroadcastUsesTiledLogicalTransposeConsumerLaunch(stage, {group}));
        const std::string source = CudaSourceEmitter::emitSpecializedBroadcast(stage, {group}, "order_kernel");
        const size_t condition = declarationOf(source, "t" + std::to_string(less) + "_im" + std::to_string(less) + "_");
        const size_t true_value = declarationOf(source, "t" + std::to_string(neg) + "_im" + std::to_string(neg) + "_");
        const size_t false_value = declarationOf(source, "t" + std::to_string(abs) + "_im" + std::to_string(abs) + "_");
        ASSERT_NE(condition, std::string::npos) << source;
        ASSERT_NE(true_value, std::string::npos) << source;
        ASSERT_NE(false_value, std::string::npos) << source;
        EXPECT_LT(false_value, true_value) << source;
        EXPECT_LT(true_value, condition) << source;
    }

    {
        // The consumer's half2 lanes (FP16 storage and compute), same expression as the first case.
        StageBuilder b;
        const uint32_t x = b.input("x", DataType::FP16);
        const uint32_t y = b.input("y", DataType::FP16);
        const uint32_t xt = b.unary(ExprOp::TRANSPOSE, x, DataType::FP16, DataType::FP16);
        const uint32_t yt = b.unary(ExprOp::TRANSPOSE, y, DataType::FP16, DataType::FP16);
        const uint32_t neg = b.unary(ExprOp::NEG, xt, DataType::FP16, DataType::FP16);
        const uint32_t abs = b.unary(ExprOp::ABS, yt, DataType::FP16, DataType::FP16);
        const uint32_t sum = b.binary(ExprOp::ADD, neg, abs, DataType::FP16, DataType::FP16);
        const CompiledExecutionStage stage = b.compiled(sum);
        const SpecializedBroadcastGroup group = makeGroup({67, 35},
                                                          {{0, {0, 0}, {35, 67}, {67, 1}}, {1, {0, 0}, {35, 67}, {67, 1}}},
                                                          {{35, 67}, {35, 67}, {67, 35}, {67, 35}, {67, 35}, {67, 35}, {67, 35}});
        ASSERT_TRUE(CudaSourceEmitter::specializedBroadcastUsesTiledLogicalTransposeConsumerLaunch(stage, {group}));
        ASSERT_EQ(CudaSourceEmitter::tiledLogicalTransposeConsumerVectorizedOutputCount(stage, {group}), 1u);
        const std::string source = CudaSourceEmitter::emitSpecializedBroadcast(stage, {group}, "order_kernel");
        const size_t lhs = declarationOf(source, "tv" + std::to_string(neg) + "_im" + std::to_string(neg) + "_");
        const size_t rhs = declarationOf(source, "tv" + std::to_string(abs) + "_im" + std::to_string(abs) + "_");
        ASSERT_NE(lhs, std::string::npos) << source;
        ASSERT_NE(rhs, std::string::npos) << source;
        EXPECT_LT(rhs, lhs) << source;
    }

    {
        // Index-mapped values: take_along_axis(neg(x) + abs(y), idx, axis=1), x and y [6,10], idx [6,4].
        StageBuilder b;
        const uint32_t x = b.input("x", DataType::FP32);
        const uint32_t y = b.input("y", DataType::FP32);
        const uint32_t idx = b.input("idx", DataType::UINT32);
        const uint32_t neg = b.unary(ExprOp::NEG, x, DataType::FP32, DataType::FP32);
        const uint32_t abs = b.unary(ExprOp::ABS, y, DataType::FP32, DataType::FP32);
        const uint32_t sum = b.binary(ExprOp::ADD, neg, abs, DataType::FP32, DataType::FP32);
        ExprNode take{};
        take.op = ExprOp::TAKE_ALONG_AXIS;
        take.lhs = sum;
        take.rhs = idx;
        take.compute_dtype = DataType::FP32;
        take.output_dtype = DataType::FP32;
        take.reduction_axes = {1};
        const CompiledExecutionStage stage = b.compiled(b.push(take));
        SpecializedBroadcastGroup group =
            makeGroup({6, 4},
                      {{0, {0, 0}, {6, 10}, {10, 1}}, {1, {0, 0}, {6, 10}, {10, 1}}, {2, {0, 0}, {6, 4}, {4, 1}}},
                      {{6, 10}, {6, 10}, {6, 4}, {6, 10}, {6, 10}, {6, 10}, {6, 4}});
        group.used_input_broadcast_offset_required = {false, false, false};
        const std::string source = CudaSourceEmitter::emitSpecializedBroadcast(stage, {group}, "order_kernel");
        const size_t lhs = declarationOf(source, "t" + std::to_string(neg) + "_g0_im" + std::to_string(neg) + "_");
        const size_t rhs = declarationOf(source, "t" + std::to_string(abs) + "_g0_im" + std::to_string(abs) + "_");
        ASSERT_NE(lhs, std::string::npos) << source;
        ASSERT_NE(rhs, std::string::npos) << source;
        EXPECT_LT(rhs, lhs) << source;
    }

    {
        // The flat path's index-aware values (emitScalarValueAtIndex): view(neg(x) + abs(y), dims [4,3], strides
        // [1,4]), x and y [3,4]. The view reads its source at its own index, so the source and its operands are
        // emitted under the view's suffix. abs is declared before neg.
        StageBuilder b;
        const uint32_t x = b.input("x", DataType::FP32);
        const uint32_t y = b.input("y", DataType::FP32);
        const uint32_t neg = b.unary(ExprOp::NEG, x, DataType::FP32, DataType::FP32);
        const uint32_t abs = b.unary(ExprOp::ABS, y, DataType::FP32, DataType::FP32);
        const uint32_t sum = b.binary(ExprOp::ADD, neg, abs, DataType::FP32, DataType::FP32);
        ExprNode view{};
        view.op = ExprOp::STRIDED_VIEW;
        view.lhs = sum;
        view.compute_dtype = DataType::FP32;
        view.output_dtype = DataType::FP32;
        view.view_dims = {4, 3};
        view.view_strides = {1, 4};
        const uint32_t sv = b.push(view);
        PhysicalExpression expr = b.expr;
        expr.output_node = sv;
        const std::string source = CudaSourceEmitter::emitFlat(expr, "order_kernel");
        ASSERT_NE(source.find("sv_residual_" + std::to_string(sv)), std::string::npos) << source;
        const std::string tail = "_svnode" + std::to_string(sv) + "_sv" + std::to_string(sv);
        const size_t lhs = suffixedDeclarationOf(source, neg, tail);
        const size_t rhs = suffixedDeclarationOf(source, abs, tail);
        ASSERT_NE(lhs, std::string::npos) << source;
        ASSERT_NE(rhs, std::string::npos) << source;
        EXPECT_LT(rhs, lhs) << source;
    }
}

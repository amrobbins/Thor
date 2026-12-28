// Tests for the first batch of fixes from the December 2026 Expression review (plans/Thor_Expression_Review_2026-12-16.md):
// non-finite constants in emitted CUDA, the vectorized transpose's passthrough copy, the in-place RoPE kernel's angles
// and indexing and the planner's gate for it, attention over one RoPE node used as both q and k, dynamic GEMM scale
// gradients, and the reverse sweep skipping outputs that reach no requested input.

#include "Utilities/Common/ScopedGpu.h"
#include "test/Utilities/Expression/PlanningTestSupport.h"
#include "Utilities/Expression/AutoDiff.h"
#include "Utilities/Expression/CudaKernelExpression.h"
#include "Utilities/Expression/CudaSourceEmitter.h"
#include "Utilities/Expression/CudaSourceEmitterInternal.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/ExpressionTestHooks.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/FusedEquationParts.h"
#include "Utilities/Expression/InPlaceRopeKernel.h"
#include "Utilities/Expression/InPlaceRopeStage.h"
#include "Utilities/Expression/RaggedExpression.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

namespace {

#define REQUIRE_CUDA_DEVICE_FOR_REVIEW_FIXES()                                                \
    do {                                                                                     \
        int device_count = 0;                                                                \
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {          \
            GTEST_SKIP() << "A CUDA device is required.";                                     \
        }                                                                                    \
    } while (false)

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

Tensor makeGpuTensor(const std::vector<uint64_t>& dims, const std::vector<float>& values, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(DataType::FP32, dims));
    if (cpu.getTotalNumElements() != values.size()) {
        throw std::runtime_error("makeGpuTensor value count mismatch.");
    }
    std::copy(values.begin(), values.end(), cpu.getMemPtr<float>());
    Tensor gpu(gpuPlacement, TensorDescriptor(DataType::FP32, dims));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

std::vector<float> copyToCpuValues(const Tensor& gpu, Stream& stream) {
    Tensor cpu = gpu.clone(cpuPlacement);
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    const float* ptr = cpu.getMemPtr<float>();
    return std::vector<float>(ptr, ptr + cpu.getTotalNumElements());
}

std::vector<float> runOutput(const Outputs& outputs,
                             const std::unordered_map<std::string, Tensor>& inputs,
                             const std::string& name,
                             Stream& stream) {
    FusedEquation equation = FusedEquation::compile(outputs.physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp(inputs, stream);
    plan.run();
    return copyToCpuValues(plan.output(name), stream);
}

std::vector<float> runGradient(const Outputs& outputs,
                               const std::unordered_map<std::string, Tensor>& inputs,
                               const std::string& wrt,
                               Stream& stream) {
    FusedEquation forward = FusedEquation::compile(outputs.physicalOutputs(), 0);
    FusedEquation backward = forward.compileBackward({wrt}, "dy");
    auto [forward_plan, backward_plan] = backward.stampForwardBackwardPair(inputs, stream);
    forward_plan.run();
    backward_plan.run();
    return copyToCpuValues(backward_plan.output(wrt + "_grad"), stream);
}

std::vector<float> rampValues(size_t count, float scale, float shift) {
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) {
        values[i] = scale * static_cast<float>((i * 7) % 11) + shift;
    }
    return values;
}

// Row-major [m, k] x [k, n].
std::vector<double> hostMatmul(const std::vector<float>& a, const std::vector<float>& b, size_t m, size_t k, size_t n) {
    std::vector<double> c(m * n, 0.0);
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            for (size_t p = 0; p < k; ++p) {
                c[i * n + j] += static_cast<double>(a[i * k + p]) * static_cast<double>(b[p * n + j]);
            }
        }
    }
    return c;
}

PhysicalExecutionStage singleOutputStage(const PhysicalOutputs& outputs, MaterializedTensorLayout layout, uint32_t num_inputs) {
    std::vector<uint32_t> input_value_ids;
    for (uint32_t i = 0; i < num_inputs; ++i) {
        input_value_ids.push_back(i);
    }
    const NamedOutput& output = outputs.outputs.front();
    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::FusedKernel,
        .expr = *outputs.expr,
        .input_value_ids = input_value_ids,
        .outputs = {CompiledStageOutput{
            .name = output.name,
            .local_node_idx = output.node_idx,
            .value_id = num_inputs,
            .materialized_layout = layout,
        }},
    };
}

size_t countStages(const std::vector<PhysicalExecutionStage>& stages, PhysicalExecutionStage::Kind kind) {
    size_t count = 0;
    for (const PhysicalExecutionStage& stage : stages) {
        count += stage.kind == kind ? 1 : 0;
    }
    return count;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Non-finite constants
// ---------------------------------------------------------------------------------------------------------------------

TEST(ExpressionReviewFixes, NonFiniteConstantsEmitBuiltinsNotInfLiterals) {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression y = (x.max(Expression::constantScalar(-inf)) + Expression::constantScalar(inf)) * Expression::constantScalar(nan) +
                         Expression::constantScalar(1.0e300);
    PhysicalOutputs outputs = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(outputs, {DataType::FP32});

    const std::string source = CudaSourceEmitter::emitFlat(singleOutputStage(outputs, MaterializedTensorLayout::RowMajor, 1), "nonfinite");
    EXPECT_EQ(source.find("inf.0f"), std::string::npos) << source;
    EXPECT_EQ(source.find("nan.0f"), std::string::npos) << source;
    EXPECT_EQ(source.find("1e+300f"), std::string::npos) << "A double past the float range is a float infinity.\n" << source;
    EXPECT_NE(source.find("(-__int_as_float(0x7f800000))"), std::string::npos) << source;
    EXPECT_NE(source.find("(__int_as_float(0x7f800000))"), std::string::npos) << source;
    EXPECT_NE(source.find("(__int_as_float(0x7fffffff))"), std::string::npos) << source;
}

TEST(ExpressionReviewFixes, NonFiniteConstantsCompileAndRun) {
    REQUIRE_CUDA_DEVICE_FOR_REVIEW_FIXES();
    Stream stream(0);
    const double inf = std::numeric_limits<double>::infinity();
    const std::vector<float> values = {-3.0f, -0.5f, 0.0f, 0.25f, 2.0f, -7.0f, 1.5f, 4.0f};
    Tensor x = makeGpuTensor({8}, values, stream);

    const Expression input = Expression::input("x");
    const Expression masked = Expression::where(input > Expression::constantScalar(0.0), input, Expression::constantScalar(-inf));
    const Expression clamped = input.max(Expression::constantScalar(-inf));
    const Outputs outputs = Expression::outputs({{"masked", masked}, {"clamped", clamped}});

    FusedEquation equation = FusedEquation::compile(outputs.physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"x", x}}, stream);
    plan.run();
    const std::vector<float> masked_values = copyToCpuValues(plan.output("masked"), stream);
    const std::vector<float> clamped_values = copyToCpuValues(plan.output("clamped"), stream);
    for (size_t i = 0; i < values.size(); ++i) {
        if (values[i] > 0.0f) {
            EXPECT_EQ(masked_values[i], values[i]) << i;
        } else {
            EXPECT_TRUE(std::isinf(masked_values[i]) && masked_values[i] < 0.0f) << i << ": " << masked_values[i];
        }
        EXPECT_EQ(clamped_values[i], values[i]) << i;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Vectorized transpose passthrough
// ---------------------------------------------------------------------------------------------------------------------

namespace {

std::string emitTransposedCopy(DataType declared_dtype, DataType bound_dtype) {
    const Expression x = Expression::input("x", declared_dtype, declared_dtype);
    PhysicalOutputs outputs = Expression::outputs({{"y", x}}).physicalOutputs();
    resolveOutputsDTypesInPlace(outputs, {bound_dtype});
    return CudaSourceEmitter::emitFlat(singleOutputStage(outputs, MaterializedTensorLayout::Transposed, 1), "transposed_copy");
}

}  // namespace

TEST(ExpressionReviewFixes, TransposedPassthroughCopiesOnlyWhenTheBoundTensorHasTheOutputDType) {
    const std::string pair_copy = "output_vec2[PAIR] = reinterpret_cast<const";

    // Stored in the output's dtype: the pairs are copied as they are.
    const std::string same = emitTransposedCopy(DataType::FP16, DataType::FP16);
    EXPECT_NE(same.find(pair_copy), std::string::npos) << same;

    // Declared FP16 but bound to a BF16 tensor: the bytes are BF16 and must be converted, not copied.
    const std::string converted = emitTransposedCopy(DataType::FP16, DataType::BF16);
    EXPECT_EQ(converted.find(pair_copy), std::string::npos) << converted;
}

// ---------------------------------------------------------------------------------------------------------------------
// In-place RoPE
// ---------------------------------------------------------------------------------------------------------------------

namespace {

RotaryPositionEmbeddingOptions bshdRopeOptions(uint64_t rotary_dim) {
    RotaryPositionEmbeddingOptions options;
    options.sequence_axis = 1;
    options.head_dim_axis = 3;
    options.rotary_dim = rotary_dim;
    options.output_dtype = DataType::FP32;
    options.compute_dtype = DataType::FP32;
    return options;
}

const ExprNode& onlyRopeNode(const PhysicalOutputs& outputs) {
    for (const ExprNode& node : outputs.expr->nodes) {
        if (node.op == ExprOp::ROPE) {
            return node;
        }
    }
    throw std::runtime_error("No ROPE node.");
}

// The in-place kernel's result on a copy of x, with the turns table the in-place stage would upload.
std::vector<float> runInPlaceRope(const std::vector<uint64_t>& dims,
                                  const std::vector<float>& x_values,
                                  const RotaryPositionEmbeddingOptions& options,
                                  Stream& stream) {
    const PhysicalOutputs physical =
        Expression::outputs({{"y", Expression::input("x").rotaryPositionEmbedding(options)}}).physicalOutputs();
    const RopeAttributes& rope = *onlyRopeNode(physical).rope;
    if (!inPlaceRopeSupports(rope, dims)) {
        throw std::runtime_error("The in-place stage does not support these RoPE options.");
    }
    const std::vector<float> turns = inPlaceRopeTurnsTable(rope, dims);

    // The node's attributes, as the in-place stage passes them: attention_factor is derived there when the options
    // leave it unset (YaRN, LongRoPE).
    std::vector<Tensor> tensors = {makeGpuTensor(dims, x_values, stream)};
    const std::vector<Tensor> tables = {makeGpuTensor({turns.size() / 2, 2}, turns, stream)};
    runGroupedInPlaceRotaryPositionEmbedding(tensors, rope, tables, stream);
    return copyToCpuValues(tensors.front(), stream);
}

}  // namespace

TEST(ExpressionReviewFixes, InPlaceRopeMatchesAnExactReferenceAtLargePositions) {
    REQUIRE_CUDA_DEVICE_FOR_REVIEW_FIXES();
    Stream stream(0);
    // Positions near 2^20: a float product position * freq is off by up to ~0.06 rad there; the turns-based angle is
    // accurate to ~1e-7 rad.
    const uint64_t B = 1, S = 4, H = 2, D = 8;
    const std::vector<uint64_t> dims = {B, S, H, D};
    const std::vector<float> x_values = rampValues(B * S * H * D, 0.125f, -0.5f);
    RotaryPositionEmbeddingOptions options = bshdRopeOptions(D);
    options.position_offset = (1 << 20) + 12345;

    const std::vector<float> actual = runInPlaceRope(dims, x_values, options, stream);

    const long double two_pi = 6.283185307179586476925286766559L;
    for (uint64_t s = 0; s < S; ++s) {
        for (uint64_t h = 0; h < H; ++h) {
            const uint64_t base = (s * H + h) * D;
            for (uint64_t i = 0; i < D / 2; ++i) {
                const long double freq = std::pow(10000.0L, -2.0L * static_cast<long double>(i) / static_cast<long double>(D));
                const long double position = static_cast<long double>(s) + static_cast<long double>(options.position_offset);
                const long double theta = std::fmod(position * freq, two_pi);
                const long double x0 = x_values[base + i];
                const long double x1 = x_values[base + i + D / 2];
                const double y0 = static_cast<double>(x0 * std::cos(theta) - x1 * std::sin(theta));
                const double y1 = static_cast<double>(x1 * std::cos(theta) + x0 * std::sin(theta));
                EXPECT_NEAR(actual[base + i], y0, 5.0e-6) << "s " << s << " h " << h << " pair " << i;
                EXPECT_NEAR(actual[base + i + D / 2], y1, 5.0e-6) << "s " << s << " h " << h << " pair " << i;
            }
        }
    }
}

TEST(ExpressionReviewFixes, InPlaceRopeMatchesTheEmittedRopeForEveryScalingKind) {
    REQUIRE_CUDA_DEVICE_FOR_REVIEW_FIXES();
    Stream stream(0);
    const uint64_t B = 2, S = 24, H = 2, D = 16;
    const std::vector<uint64_t> dims = {B, S, H, D};
    const std::vector<float> x_values = rampValues(B * S * H * D, 0.0625f, -0.3f);
    Tensor x = makeGpuTensor(dims, x_values, stream);

    struct Case {
        std::string name;
        RotaryPositionEmbeddingOptions options;
    };
    std::vector<Case> cases;
    {
        RotaryPositionEmbeddingOptions o = bshdRopeOptions(12);
        o.position_offset = 70000;
        cases.push_back({"none, partial rotary, offset", o});
    }
    {
        RotaryPositionEmbeddingOptions o = bshdRopeOptions(D);
        o.interleaved = true;
        o.attention_factor = 1.25;
        cases.push_back({"none, interleaved, attention factor", o});
    }
    {
        RotaryPositionEmbeddingOptions o = bshdRopeOptions(D);
        o.scaling_kind = RotaryScalingKind::Linear;
        o.scaling_factor = 4.0;
        cases.push_back({"linear", o});
    }
    {
        RotaryPositionEmbeddingOptions o = bshdRopeOptions(D);
        o.scaling_kind = RotaryScalingKind::DynamicNTK;
        o.scaling_factor = 2.0;
        o.original_max_position_embeddings = 8;  // S = 24 > 8: the scaled base applies
        cases.push_back({"dynamic ntk", o});
    }
    {
        // No attention_factor given: YaRN's is derived (0.1 ln(factor) + 1) when the node is built.
        RotaryPositionEmbeddingOptions o = bshdRopeOptions(D);
        o.scaling_kind = RotaryScalingKind::Yarn;
        o.scaling_factor = 4.0;
        o.original_max_position_embeddings = 16;
        cases.push_back({"yarn, derived attention factor", o});
    }
    {
        // Likewise LongRoPE's, from the factor and the original length.
        RotaryPositionEmbeddingOptions o = bshdRopeOptions(D);
        o.scaling_kind = RotaryScalingKind::LongRope;
        o.scaling_factor = 2.0;
        o.original_max_position_embeddings = 8;
        o.long_rope_short_factors = {1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7};
        o.long_rope_long_factors = {2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5};
        cases.push_back({"longrope, derived attention factor", o});
    }
    {
        RotaryPositionEmbeddingOptions o = bshdRopeOptions(D);
        o.scaling_kind = RotaryScalingKind::Llama3;
        o.scaling_factor = 8.0;
        o.original_max_position_embeddings = 16;
        cases.push_back({"llama3", o});
    }
    for (const uint64_t original_max : {uint64_t{8}, uint64_t{64}}) {
        RotaryPositionEmbeddingOptions o = bshdRopeOptions(D);
        o.scaling_kind = RotaryScalingKind::LongRope;
        o.scaling_factor = 2.0;
        o.original_max_position_embeddings = original_max;  // 8: long factors (S = 24 > 8); 64: short ones
        o.attention_factor = 1.0;
        o.long_rope_short_factors = {1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7};
        o.long_rope_long_factors = {2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5};
        cases.push_back({"longrope, original max " + std::to_string(original_max), o});
    }

    for (const Case& c : cases) {
        SCOPED_TRACE(c.name);
        const std::vector<float> emitted =
            runOutput(Expression::outputs({{"y", Expression::input("x").rotaryPositionEmbedding(c.options)}}), {{"x", x}}, "y", stream);
        const std::vector<float> in_place = runInPlaceRope(dims, x_values, c.options, stream);
        ASSERT_EQ(emitted.size(), in_place.size());
        for (size_t i = 0; i < emitted.size(); ++i) {
            EXPECT_NEAR(in_place[i], emitted[i], 2.0e-6f) << "element " << i;
        }
    }
}

namespace {

// q/k projections reshaped to BSHD, rotated with allow_in_place_materialization, then attention. Returns the plan.
detail::EquationCompilerPlanForTests planProjectedRopeAttention(const RotaryPositionEmbeddingOptions& rope_options,
                                                                 bool k_projection_is_an_output,
                                                                 bool same_rope_for_q_and_k) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression wq = Expression::input("wq", DataType::FP32, DataType::FP32);
    const Expression wk = Expression::input("wk", DataType::FP32, DataType::FP32);
    const Expression v = Expression::input("v", DataType::FP32, DataType::FP32);
    const Expression q_projection = Expression::matmul(x, wq, false, false, DataType::FP32, DataType::FP32);
    const Expression k_projection = Expression::matmul(x, wk, false, false, DataType::FP32, DataType::FP32);
    const Expression q = q_projection.reshape({2, 3, 4, 8}).rotaryPositionEmbedding(rope_options);
    const Expression k = same_rope_for_q_and_k ? q : k_projection.reshape({2, 3, 4, 8}).rotaryPositionEmbedding(rope_options);

    AttentionOptions attention_options;
    attention_options.compute_dtype = DataType::FP32;
    attention_options.output_dtype = DataType::FP32;
    std::vector<std::pair<std::string, Expression>> named = {{"y", Expression::attention(q, k, v, attention_options)}};
    if (k_projection_is_an_output) {
        named.emplace_back("k_projection", k_projection);
    }
    PhysicalOutputs physical = Expression::outputs(named).physicalOutputs();
    resolveOutputsDTypesInPlace(physical, std::vector<DataType>(physical.expr->inputs.size(), DataType::FP32));
    return planForTest(physical);
}

RotaryPositionEmbeddingOptions inPlaceRopeOptions() {
    RotaryPositionEmbeddingOptions options = bshdRopeOptions(8);
    options.allow_in_place_materialization = true;
    return options;
}

}  // namespace

TEST(ExpressionReviewFixes, InPlaceRopePlannerAdmitsOnlyWhatTheKernelRuns) {
    constexpr auto kInPlace = PhysicalExecutionStage::Kind::InPlaceRope;
    EXPECT_EQ(countStages(planProjectedRopeAttention(inPlaceRopeOptions(), false, false).stages, kInPlace), 1u);

    RotaryPositionEmbeddingOptions bhsd = inPlaceRopeOptions();
    bhsd.sequence_axis = 2;
    EXPECT_EQ(countStages(planProjectedRopeAttention(bhsd, false, false).stages, kInPlace), 0u)
        << "The kernel rotates dense BSHD only; another sequence axis stays out of place.";

    RotaryPositionEmbeddingOptions long_rope = inPlaceRopeOptions();
    long_rope.scaling_kind = RotaryScalingKind::LongRope;
    long_rope.original_max_position_embeddings = 2;
    long_rope.attention_factor = 1.0;
    long_rope.long_rope_short_factors = {1.0, 1.0, 1.0, 1.0};
    long_rope.long_rope_long_factors = {2.0, 2.0, 2.0, 2.0};
    EXPECT_EQ(countStages(planProjectedRopeAttention(long_rope, false, false).stages, kInPlace), 1u)
        << "LongRoPE's factors are resolved into the turns table, so it runs in place.";

    EXPECT_EQ(countStages(planProjectedRopeAttention(inPlaceRopeOptions(), true, false).stages, kInPlace), 0u)
        << "A requested output reads the K projection, so RoPE must not rotate it in place.";
}

TEST(ExpressionReviewFixes, AttentionPlansOneRopeNodeUsedAsBothQueryAndKey) {
    for (const bool in_place : {false, true}) {
        RotaryPositionEmbeddingOptions options = bshdRopeOptions(8);
        options.allow_in_place_materialization = in_place;
        detail::EquationCompilerPlanForTests plan;
        ASSERT_NO_THROW(plan = planProjectedRopeAttention(options, false, true)) << "in_place " << in_place;
        EXPECT_EQ(countStages(plan.stages, PhysicalExecutionStage::Kind::InPlaceRope), 0u);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// GEMM dynamic scale gradients
// ---------------------------------------------------------------------------------------------------------------------

TEST(ExpressionReviewFixes, GemmScaleOnlyPathReachesTheScale) {
    // y = exp(gemm(A, B, C, s, 1)), gradient wrt s only: the GEMM must count s as an operand that reaches s.
    const Expression a = Expression::input("a", DataType::FP32, DataType::FP32);
    const Expression b = Expression::input("b", DataType::FP32, DataType::FP32);
    const Expression c = Expression::input("c", DataType::FP32, DataType::FP32);
    const Expression s = Expression::input("s", DataType::FP32, DataType::FP32);
    const Expression y = Expression::gemm(a, b, c, s, Expression::constantScalar(1.0)).exp();
    PhysicalOutputs forward = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(forward, std::vector<DataType>(forward.expr->inputs.size(), DataType::FP32));

    const BackwardBuildResult build = buildBackwardOutputsWithForwardValueRequirements(
        forward,
        {"s"},
        std::unordered_map<std::string, std::string>{{"y", "dy"}},
        std::unordered_map<std::string, DataType>{{"y", DataType::FP32}},
        std::unordered_map<std::string, std::vector<uint64_t>>{{"a", {2, 3}}, {"b", {3, 2}}, {"c", {2, 2}}, {"s", {1}}});
    ASSERT_EQ(build.outputs.outputs.size(), 1u);
    const ExprNode& s_grad = build.outputs.expr->nodes.at(build.outputs.outputs.front().node_idx);
    EXPECT_NE(s_grad.op, ExprOp::FILL) << "s's gradient must not be a constant zero.";
}

TEST(ExpressionReviewFixes, GemmDynamicScaleGradientsIncludeTheConstantFactors) {
    REQUIRE_CUDA_DEVICE_FOR_REVIEW_FIXES();
    Stream stream(0);
    const size_t M = 2, K = 3, N = 2;
    const std::vector<float> a_values = {0.5f, -1.0f, 0.25f, 1.5f, 0.75f, -0.5f};
    const std::vector<float> b_values = {1.0f, 0.5f, -0.25f, 2.0f, 0.5f, -1.0f};
    const std::vector<float> c_values = {0.1f, -0.2f, 0.3f, 0.4f};
    const std::vector<float> dy_values = {1.0f, -0.5f, 0.25f, 2.0f};
    const std::unordered_map<std::string, Tensor> inputs = {
        {"a", makeGpuTensor({M, K}, a_values, stream)},
        {"b", makeGpuTensor({K, N}, b_values, stream)},
        {"c", makeGpuTensor({M, N}, c_values, stream)},
        {"s", makeGpuTensor({1}, {0.8f}, stream)},
        {"dy", makeGpuTensor({M, N}, dy_values, stream)},
    };
    const std::vector<double> ab = hostMatmul(a_values, b_values, M, K, N);

    const Expression a = Expression::input("a");
    const Expression b = Expression::input("b");
    const Expression c = Expression::input("c");
    const Expression s = Expression::input("s");

    // alpha = 2.5 * s: dL/ds = 2.5 * sum(dy * AB).
    {
        const Outputs outputs = Expression::outputs(
            {{"y", Expression::gemm(a, b, c, Expression::constantScalar(2.5) * s, Expression::constantScalar(1.0))}});
        double expected = 0.0;
        for (size_t i = 0; i < M * N; ++i) {
            expected += 2.5 * dy_values[i] * ab[i];
        }
        const std::vector<float> grad = runGradient(outputs, inputs, "s", stream);
        ASSERT_EQ(grad.size(), 1u);
        EXPECT_NEAR(grad[0], expected, 1.0e-4) << "alpha";
    }
    // beta = 3 * s: dL/ds = 3 * sum(dy * C).
    {
        const Outputs outputs = Expression::outputs(
            {{"y", Expression::gemm(a, b, c, Expression::constantScalar(1.0), Expression::constantScalar(3.0) * s)}});
        double expected = 0.0;
        for (size_t i = 0; i < M * N; ++i) {
            expected += 3.0 * dy_values[i] * c_values[i];
        }
        const std::vector<float> grad = runGradient(outputs, inputs, "s", stream);
        ASSERT_EQ(grad.size(), 1u);
        EXPECT_NEAR(grad[0], expected, 1.0e-4) << "beta";
    }
    // exp(gemm(A, B, C, s, 1)): the only path to s is the scale. dL/ds = sum(dy * exp(z) * AB), z = s * AB + C.
    {
        const Outputs outputs =
            Expression::outputs({{"y", Expression::gemm(a, b, c, s, Expression::constantScalar(1.0)).exp()}});
        double expected = 0.0;
        for (size_t i = 0; i < M * N; ++i) {
            const double z = 0.8 * ab[i] + c_values[i];
            expected += dy_values[i] * std::exp(z) * ab[i];
        }
        const std::vector<float> grad = runGradient(outputs, inputs, "s", stream);
        ASSERT_EQ(grad.size(), 1u);
        EXPECT_NEAR(grad[0], expected, 1.0e-3 * std::fabs(expected) + 1.0e-4) << "scale-only path";
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Reverse sweep reach guard
// ---------------------------------------------------------------------------------------------------------------------

TEST(ExpressionReviewFixes, ReverseSweepSkipsOutputsThatReachNoRequestedInput) {
    // y1 depends only on x/w/g/b, y2 on v/z. Both get an upstream gradient, but only z's gradient is asked for: the
    // LayerNorm rule must not run, so nothing of y1's forward (the matmul) is retained.
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression w = Expression::input("w", DataType::FP32, DataType::FP32);
    const Expression g = Expression::input("g", DataType::FP32, DataType::FP32);
    const Expression bias = Expression::input("bias", DataType::FP32, DataType::FP32);
    const Expression v = Expression::input("v", DataType::FP32, DataType::FP32);
    const Expression z = Expression::input("z", DataType::FP32, DataType::FP32);
    const Expression y1 = Expression::layerNorm(Expression::matmul(x, w, false, false, DataType::FP32, DataType::FP32),
                                                g,
                                                bias,
                                                4,
                                                1.0e-5,
                                                DataType::FP32,
                                                DataType::FP32);
    const Expression y2 = v * z;
    PhysicalOutputs forward = Expression::outputs({{"y1", y1}, {"y2", y2}}).physicalOutputs();
    resolveOutputsDTypesInPlace(forward, std::vector<DataType>(forward.expr->inputs.size(), DataType::FP32));

    const BackwardBuildResult build = buildBackwardOutputsWithForwardValueRequirements(
        forward,
        {"z"},
        std::unordered_map<std::string, std::string>{{"y1", "dy1"}, {"y2", "dy2"}},
        std::unordered_map<std::string, DataType>{{"y1", DataType::FP32}, {"y2", DataType::FP32}},
        std::unordered_map<std::string, std::vector<uint64_t>>{
            {"x", {2, 3}}, {"w", {3, 4}}, {"g", {4}}, {"bias", {4}}, {"v", {2, 4}}, {"z", {2, 4}}});
    for (const ForwardValueRequirement& requirement : build.forward_value_requirements) {
        ASSERT_LT(requirement.forward_node_index, forward.expr->nodes.size());
        const ExprOp op = forward.expr->nodes.at(requirement.forward_node_index).op;
        EXPECT_NE(op, ExprOp::MATMUL) << "y1's matmul was retained although y1 reaches no requested input.";
        EXPECT_NE(op, ExprOp::LAYERNORM);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// A2: the backward's link to the forward, FILL constants, conditional zero gradients
// ---------------------------------------------------------------------------------------------------------------------

TEST(ExpressionReviewFixes, ForwardFillIsAConstantNotARetainedValue) {
    // y = x * fill(2): backward rebuilds the constant rather than having the forward materialize and keep it.
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    PhysicalOutputs forward = Expression::outputs({{"y", x * Expression::fill(2.0, {2, 3}, DataType::FP32)}}).physicalOutputs();
    resolveOutputsDTypesInPlace(forward, std::vector<DataType>(forward.expr->inputs.size(), DataType::FP32));
    const BackwardBuildResult build = buildBackwardOutputsWithForwardValueRequirements(
        forward,
        {"x"},
        std::unordered_map<std::string, std::string>{{"y", "dy"}},
        std::unordered_map<std::string, DataType>{{"y", DataType::FP32}},
        std::unordered_map<std::string, std::vector<uint64_t>>{{"x", {2, 3}}});
    EXPECT_TRUE(build.forward_value_requirements.empty());
}

TEST(ExpressionReviewFixes, ConditionalZeroGradientIsAFillThatDoesNotReadTheInput) {
    // The else branch does not read x. x's gradient there is a FILL of x's shape: it neither reads x (an infinite x
    // would make x * 0 a NaN) nor adds x to the branch's inputs.
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression w = Expression::input("w", DataType::FP32, DataType::FP32);
    const Expression p = Expression::input("p", DataType::FP32, DataType::FP32);
    const Outputs conditional = Outputs::conditional(p.greaterThan(Expression::constantScalar(0.0)),
                                                     Expression::outputs({{"y", x * Expression::constantScalar(2.0) + w}}),
                                                     Expression::outputs({{"y", w}}));
    const PhysicalOutputs forward = conditional.physicalOutputs();
    const BackwardBuildResult build = buildBackwardOutputsWithForwardValueRequirements(
        forward,
        {"x", "w"},
        std::unordered_map<std::string, std::string>{{"y", "dy"}},
        std::unordered_map<std::string, DataType>{{"y", DataType::FP32}},
        std::unordered_map<std::string, std::vector<uint64_t>>{{"x", {2, 3}}, {"w", {2, 3}}, {"p", {1}}});
    ASSERT_TRUE(build.outputs.isConditional());
    const PhysicalOutputs& else_branch = build.outputs.conditional->else_branch;
    bool found = false;
    for (const NamedOutput& output : else_branch.outputs) {
        if (output.name != "x_grad") {
            continue;
        }
        found = true;
        const ExprNode& zero = else_branch.expr->nodes.at(output.node_idx);
        EXPECT_EQ(zero.op, ExprOp::FILL);
        EXPECT_EQ(zero.fill_dims, (std::vector<uint64_t>{2, 3}));
    }
    EXPECT_TRUE(found);
    for (const NamedInput& input : else_branch.expr->inputs) {
        EXPECT_NE(input.name, "x");
    }
}

TEST(ExpressionReviewFixes, BackwardLinksToTheForwardExactlyWhenItReadsForwardState) {
    REQUIRE_CUDA_DEVICE_FOR_REVIEW_FIXES();
    const Expression x = Expression::input("x");
    const Expression y = Expression::input("y");
    const Expression g = Expression::input("g");
    const Expression b = Expression::input("b");
    const Expression offsets = Expression::input("offsets", DataType::UINT32, DataType::UINT32);
    auto requiresForward = [](const Expression& out, const std::vector<std::string>& wrt) {
        const FusedEquation forward = FusedEquation::compile(Expression::outputs({{"out", out}}).physicalOutputs(), 0);
        return forward.compileBackward(wrt, "dy").requiresForwardExecutionForBackward();
    };

    // Statistics the forward norm stage saves: linked, LayerNorm included (it was missing from the old op list).
    EXPECT_TRUE(requiresForward(Expression::layerNorm(x, g, b, 8, 1.0e-5, DataType::FP32, DataType::FP32), {"x"}));
    EXPECT_TRUE(requiresForward(Expression::rmsNorm(x, g, 8, 1.0e-5, DataType::FP32, DataType::FP32), {"x"}));
    // A computed value the shape-deferred rule reads (the reduction's input, for its winners): linked.
    EXPECT_TRUE(requiresForward((x * Expression::constantScalar(2.0)).segmentedReduceMax(offsets), {"x"}));
    // Only roots and constants: not linked (a FILL used to be retained from the forward).
    EXPECT_FALSE(requiresForward(x * y, {"x"}));
    EXPECT_FALSE(requiresForward(x * Expression::fill(2.0, {4, 8}, DataType::FP32), {"x"}));
}

// ---------------------------------------------------------------------------------------------------------------------
// A3: boundary stages get every operand they read; output copies of overwritten inputs
// ---------------------------------------------------------------------------------------------------------------------

TEST(ExpressionReviewFixes, BoundaryStagesGetComputedOperandsTheOldListMissed) {
    // RMSNorm's scale (rhs) was missing from the planner's hand-written operand list, and a ragged softmax's values
    // were emitted as the extent marker instead of the values the stage reads. With either operand computed in a fused
    // region, planning threw a missing-value error.
    {
        const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
        const Expression w = Expression::input("w", DataType::FP32, DataType::FP32);
        PhysicalOutputs physical =
            Expression::outputs({{"y", Expression::rmsNorm(x, w * Expression::constantScalar(2.0), 8, 1.0e-5, DataType::FP32, DataType::FP32)}})
                .physicalOutputs();
        resolveOutputsDTypesInPlace(physical, std::vector<DataType>(physical.expr->inputs.size(), DataType::FP32));
        EXPECT_NO_THROW((void)planForTest(physical)) << "RMSNorm with a computed scale";
    }
    {
        const RaggedExpression x =
            RaggedExpression::input("x", RaggedTensorDescriptor(DataType::FP32, {4}, 3, 9, 9, DataType::UINT32));
        PhysicalOutputs physical = Expression::outputs({{"y", x.exp().softmax().getValues()}}).physicalOutputs();
        std::vector<DataType> dtypes(physical.expr->inputs.size(), DataType::FP32);
        for (const NamedInput& input : physical.expr->inputs) {
            if (input.name.find("offsets") != std::string::npos) {
                dtypes.at(input.slot) = DataType::UINT32;
            }
        }
        resolveOutputsDTypesInPlace(physical, dtypes);
        detail::EquationCompilerPlanForTests plan;
        ASSERT_NO_THROW(plan = planForTest(physical)) << "ragged softmax of computed values";
        EXPECT_EQ(countStages(plan.stages, PhysicalExecutionStage::Kind::Softmax), 1u);
    }
}

TEST(ExpressionReviewFixes, OutputCopyOfAnInputReadsItBeforeAStageOverwritesIt) {
    REQUIRE_CUDA_DEVICE_FOR_REVIEW_FIXES();
    Stream stream(0);
    // w_new is written in place into w (w is passed as both an input and w_new's output); w_old is the input w itself,
    // copied to its own destination. The copy must see w before the write.
    const std::vector<float> original = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    Tensor w = makeGpuTensor({6}, original, stream);
    Tensor w_old_destination = makeGpuTensor({6}, std::vector<float>(6, 0.0f), stream);

    const Expression input = Expression::input("w");
    const Outputs outputs = Expression::outputs({{"w_new", input * Expression::constantScalar(10.0)}, {"w_old", input}});
    FusedEquation equation = FusedEquation::compile(outputs.physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"w", w}}, stream, {}, {{"w_new", w}, {"w_old", w_old_destination}});
    plan.run();

    const std::vector<float> new_values = copyToCpuValues(w, stream);
    const std::vector<float> old_values = copyToCpuValues(w_old_destination, stream);
    for (size_t i = 0; i < original.size(); ++i) {
        EXPECT_EQ(new_values[i], original[i] * 10.0f) << i;
        EXPECT_EQ(old_values[i], original[i]) << i;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// C1: dtype resolution takes its dtypes from Value operands
// ---------------------------------------------------------------------------------------------------------------------

namespace {

const ExprNode& onlyNodeOf(const PhysicalOutputs& outputs, ExprOp op) {
    for (const ExprNode& node : outputs.expr->nodes) {
        if (node.op == op) {
            return node;
        }
    }
    throw std::runtime_error("No node of the op.");
}

}  // namespace

TEST(ExpressionReviewFixes, ComputedIntegerIndicesKeepTheirDTypes) {
    // An index computed from other values (a scan's arg indices, a - b) used to be handed the gathered value's FP32
    // compute requirement, and resolution threw trying to promote UINT32 to FP32.
    {
        const Expression x = Expression::input("x");
        const Expression y = x.takeAlongAxis(x.scanWithIndices(ScanOp::Max).second);
        PhysicalOutputs outputs = Expression::outputs({{"y", y}}).physicalOutputs();
        ASSERT_NO_THROW(resolveOutputsDTypesInPlace(outputs, {DataType::FP32})) << "take_along_axis of scan indices";
        EXPECT_EQ(onlyNodeOf(outputs, ExprOp::TAKE_ALONG_AXIS).output_dtype, DataType::FP32);
    }
    {
        const Expression y = Expression::embeddingLookup(Expression::input("a") - Expression::input("b"), Expression::input("w"));
        PhysicalOutputs outputs = Expression::outputs({{"y", y}}).physicalOutputs();
        std::vector<DataType> dtypes(outputs.expr->inputs.size(), DataType::UINT32);
        for (const NamedInput& input : outputs.expr->inputs) {
            if (input.name == "w") {
                dtypes.at(input.slot) = DataType::FP32;
            }
        }
        ASSERT_NO_THROW(resolveOutputsDTypesInPlace(outputs, dtypes)) << "embedding lookup of a - b";
        const ExprNode& index = onlyNodeOf(outputs, ExprOp::SUB);
        EXPECT_EQ(index.output_dtype, DataType::UINT32);
        EXPECT_EQ(index.compute_dtype, DataType::UINT32);
    }
}

TEST(ExpressionReviewFixes, ArgReductionsRefuseANonUint32OutputDType) {
    // argmin / argmax write UINT32 indices; a requested UINT64 was silently ignored before.
    PhysicalOutputs outputs = Expression::outputs({{"i", Expression::input("x").argmax({0})}}).physicalOutputs();
    for (ExprNode& node : outputs.expr->nodes) {
        if (node.op == ExprOp::REDUCE_ARGMAX) {
            node.output_dtype = DataType::UINT64;
        }
    }
    EXPECT_THROW(resolveOutputsDTypesInPlace(outputs, {DataType::FP32}), std::runtime_error);
}

TEST(ExpressionReviewFixes, EmbeddingLookupOfComputedIndicesRuns) {
    REQUIRE_CUDA_DEVICE_FOR_REVIEW_FIXES();
    Stream stream(0);
    auto makeUint32 = [&](const std::vector<uint64_t>& dims, const std::vector<uint32_t>& values) {
        Tensor cpu(cpuPlacement, TensorDescriptor(DataType::UINT32, dims));
        std::copy(values.begin(), values.end(), cpu.getMemPtr<uint32_t>());
        Tensor gpu(gpuPlacement, TensorDescriptor(DataType::UINT32, dims));
        gpu.copyFromAsync(cpu, stream);
        stream.synchronize();
        return gpu;
    };
    const std::vector<float> table = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f};  // 4 rows of 2
    const std::unordered_map<std::string, Tensor> inputs = {
        {"a", makeUint32({3}, {3, 1, 2})},
        {"b", makeUint32({3}, {1, 0, 1})},
        {"w", makeGpuTensor({4, 2}, table, stream)},
    };
    const Outputs outputs = Expression::outputs(
        {{"y", Expression::embeddingLookup(Expression::input("a") - Expression::input("b"), Expression::input("w"))}});
    const std::vector<float> y = runOutput(outputs, inputs, "y", stream);
    const std::vector<uint32_t> rows = {2, 1, 1};
    ASSERT_EQ(y.size(), 6u);
    for (size_t i = 0; i < rows.size(); ++i) {
        EXPECT_EQ(y[2 * i], table[2 * rows[i]]) << i;
        EXPECT_EQ(y[2 * i + 1], table[2 * rows[i] + 1]) << i;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// C2: validate() refuses operands an op does not read; a custom kernel's identity covers its scalars and backward
// ---------------------------------------------------------------------------------------------------------------------

namespace {

void expectDefinitionRefused(const nlohmann::json& json, const std::string& message_part) {
    try {
        (void)ExpressionDefinition::deserialize(json);
        ADD_FAILURE() << "Expected a refusal containing: " << message_part;
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find(message_part), std::string::npos) << e.what();
    }
}

}  // namespace

TEST(ExpressionReviewFixes, ValidateRefusesOperandsTheOpDoesNotRead) {
    // y = exp(x) + w: the EXP node may reference only its lhs.
    ExpressionDefinition definition;
    definition.outputs =
        Expression::outputs({{"y", Expression::input("x").exp() + Expression::input("w")}}).physicalOutputs();
    nlohmann::json json = definition.architectureJson();
    ASSERT_NO_THROW((void)ExpressionDefinition::deserialize(json));
    json.erase("content_hash");  // the mutated definitions are refused before their hash is checked

    uint32_t input_node = UINT32_MAX;
    for (uint32_t i = 0; i < json.at("nodes").size(); ++i) {
        if (json.at("nodes")[i].at("op").get<std::string>() == "input") {
            input_node = i;
            break;
        }
    }
    ASSERT_NE(input_node, UINT32_MAX);
    for (const std::string field : {"rhs", "alpha_node", "rope_position_ids_node"}) {
        nlohmann::json mutated = json;
        for (auto& node : mutated["nodes"]) {
            if (node.at("op").get<std::string>() == "exp") {
                node[field] = input_node;
            }
        }
        expectDefinitionRefused(mutated, "sets '" + field + "'");
    }
}

TEST(ExpressionReviewFixes, CustomKernelIdentityCoversScalarsAndBackward) {
    auto kernel = [](double scale, bool with_backward) {
        CudaKernelExpression::Builder builder = CudaKernelExpression::builder("scaled_copy");
        builder.source(R"cuda(
extern "C" __global__ void scaled_copy_kernel(const float* x, float* y, float scale) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    y[i] = x[i] * scale;
}
)cuda")
            .entry("scaled_copy_kernel")
            .input("x", DataType::FP32)
            .outputLike("y", DataType::FP32, "x")
            .scalar("scale", DataType::FP32, static_cast<float>(scale))
            .launchGrid1D(CudaKernelExpression::DimExpr::numel("x"));
        if (with_backward) {
            const CudaKernelExpression backward = CudaKernelExpression::builder("scaled_copy_backward")
                                                      .source(R"cuda(
extern "C" __global__ void scaled_copy_backward_kernel(const float* dy, float* dx) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    dx[i] = dy[i];
}
)cuda")
                                                      .entry("scaled_copy_backward_kernel")
                                                      .input("dy", DataType::FP32)
                                                      .outputLike("dx", DataType::FP32, "dy")
                                                      .launchGrid1D(CudaKernelExpression::DimExpr::numel("dy"))
                                                      .build();
            builder.backward("y", backward, "dy", {{"dx", "x"}});
        }
        return builder.build();
    };
    EXPECT_EQ(kernel(2.0, false).cacheSignature(), kernel(2.0, false).cacheSignature());
    EXPECT_NE(kernel(2.0, false).cacheSignature(), kernel(3.0, false).cacheSignature()) << "a different scalar constant";
    EXPECT_NE(kernel(2.0, false).cacheSignature(), kernel(2.0, true).cacheSignature()) << "a backward kernel";
}

// The canonical form writes each distinct subgraph once: a chain where every level uses the previous level three
// times has 3^48 paths but only about 100 distinct nodes, so its text stays small (before, each reference repeated the
// referenced node's whole text). Equal graphs still give equal text, a commutative op's operands in either order.
TEST(ExpressionReviewFixes, CanonicalFormWritesEachSharedSubgraphOnce) {
    const auto canonical = [](const Expression& y) { return canonicalize(Expression::outputs({{"y", y}}).physicalOutputs()); };
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    Expression deep = x;
    for (int level = 0; level < 48; ++level) {
        deep = deep * deep + deep;
    }
    const std::string deep_text = canonical(deep);
    EXPECT_LT(deep_text.size(), 48U * 2U * 400U);

    Expression deep_swapped = x;
    for (int level = 0; level < 48; ++level) {
        deep_swapped = deep_swapped + deep_swapped * deep_swapped;
    }
    EXPECT_EQ(canonical(deep_swapped), deep_text);

    const Expression a = Expression::input("a", DataType::FP32, DataType::FP32);
    const Expression b = Expression::input("b", DataType::FP32, DataType::FP32);
    EXPECT_EQ(canonical((a * b).exp() + a), canonical(a + (a * b).exp()));
    EXPECT_NE(canonical((a * b).exp() + a), canonical((a * b).exp() + b));
    EXPECT_NE(canonical(a - b), canonical(b - a));
    EXPECT_NE(canonical(a * a + a), canonical(a * a + a * a));
}

namespace {
PhysicalExecutionStage onlyFusedStage(PhysicalOutputs outputs) {
    resolveOutputsDTypesInPlace(outputs, std::vector<DataType>(outputs.expr->numInputs(), DataType::FP32));
    std::vector<PhysicalExecutionStage> stages = planStagesForTest(outputs);
    if (stages.size() != 1 || stages[0].kind != PhysicalExecutionStage::Kind::FusedKernel) {
        throw std::runtime_error("expected one fused stage");
    }
    return std::move(stages[0]);
}
}  // namespace

// Fused kernels are cached by their emitted source, arch, flags and device. The same stage taken from two graphs (other
// input names, other value ids, as in two layers) shares one loaded kernel; another body, fast math or another device
// gets its own. Before, the key held the stage's value ids (one compile per layer) and dropped the device (a second
// GPU was handed the first GPU's module).
TEST(ExpressionReviewFixes, FusedKernelCacheIsKeyedByEmittedSourceAndDevice) {
    const Expression a = Expression::input("a", DataType::FP32, DataType::FP32);
    const Expression b = Expression::input("b", DataType::FP32, DataType::FP32);
    const Expression p = Expression::input("p", DataType::FP32, DataType::FP32);
    const Expression q = Expression::input("q", DataType::FP32, DataType::FP32);
    const PhysicalExecutionStage first = onlyFusedStage(Expression::outputs({{"y", (a * b).exp()}}).physicalOutputs());
    PhysicalExecutionStage later_layer = onlyFusedStage(Expression::outputs({{"z", (p * q).exp()}}).physicalOutputs());
    for (uint32_t& id : later_layer.input_value_ids) {
        id += 1000;
    }
    for (CompiledStageOutput& output : later_layer.outputs) {
        output.value_id += 1000;
    }
    const PhysicalExecutionStage other_body = onlyFusedStage(Expression::outputs({{"y", (a + b).exp()}}).physicalOutputs());

    const EquationSignature sig = FusedEquation::buildSignature(first.expr.numInputs(), 0, false);
    const std::shared_ptr<CompiledEquation> compiled = EquationCompiler::compileFusedStage(first, sig);
    const std::shared_ptr<CompiledEquation> compiled_later = EquationCompiler::compileFusedStage(later_layer, sig);
    ASSERT_NE(compiled->binary, nullptr);
    EXPECT_EQ(compiled->binary.get(), compiled_later->binary.get());
    EXPECT_EQ(compiled->kernel, compiled_later->kernel);
    EXPECT_NE(compiled->binary.get(), EquationCompiler::compileFusedStage(other_body, sig)->binary.get());
    const EquationSignature fast = FusedEquation::buildSignature(first.expr.numInputs(), 0, true);
    EXPECT_NE(compiled->binary.get(), EquationCompiler::compileFusedStage(first, fast)->binary.get());

    int device_count = 0;
    ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
    if (device_count >= 2) {
        ScopedGpu on_second_device(1);
        const EquationSignature second_device = FusedEquation::buildSignature(first.expr.numInputs(), 1, false);
        const std::shared_ptr<CompiledEquation> on_second = EquationCompiler::compileFusedStage(first, second_device);
        EXPECT_NE(compiled->binary.get(), on_second->binary.get());
        EXPECT_EQ(on_second->deviceNum, 1);
    }
}

namespace {
PhysicalExecutionStage fusedStageOf(const Expression& y, DataType input_dtype) {
    PhysicalOutputs outputs = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(outputs, std::vector<DataType>(outputs.expr->numInputs(), input_dtype));
    std::vector<PhysicalExecutionStage> stages = planStagesForTest(outputs);
    if (stages.size() != 1 || stages[0].kind != PhysicalExecutionStage::Kind::FusedKernel) {
        throw std::runtime_error("expected one fused stage");
    }
    return std::move(stages[0]);
}
}  // namespace

// One kernel-form choice drives both the emitted kernel and its launch: emitFlat with the selection emits what emitFlat
// chooses on its own, flatElementsPerThread is the selection's width, the form agrees with the width, and an emitter
// refuses a selection of the other family.
TEST(ExpressionReviewFixes, KernelFormSelectionDrivesEmissionAndLaunch) {
    struct Case {
        const char* name;
        DataType dtype;
        std::optional<DataType> compute;
        FusedKernelForm form;
        uint32_t elements_per_thread;
    };
    const std::vector<Case> cases = {
        {"fp32", DataType::FP32, std::nullopt, FusedKernelForm::FlatWideScalar, 4},
        {"fp16 computed in fp32", DataType::FP16, std::nullopt, FusedKernelForm::FlatWideScalar, 8},
        {"fp16 computed in fp16", DataType::FP16, DataType::FP16, FusedKernelForm::FlatVector2, 8},
        {"bf16 computed in bf16", DataType::BF16, DataType::BF16, FusedKernelForm::FlatVector2, 8},
        {"fp8 computed in fp16", DataType::FP8_E4M3, DataType::FP16, FusedKernelForm::FlatVector2, 16},
    };
    for (const Case& c : cases) {
        SCOPED_TRACE(c.name);
        const Expression a = Expression::input("a", c.dtype, c.dtype);
        const Expression b = Expression::input("b", c.dtype, c.dtype);
        Expression y = a * b + a;
        if (c.compute.has_value()) {
            y = ((a * b).withComputeDType(c.compute.value()) + a).withComputeDType(c.compute.value());
        }
        const PhysicalExecutionStage stage = fusedStageOf(y, c.dtype);
        const FusedKernelFormSelection selection = CudaSourceEmitter::selectFlatForm(stage);
        EXPECT_EQ(selection.form, c.form);
        EXPECT_EQ(selection.elements_per_thread, c.elements_per_thread);
        EXPECT_EQ(CudaSourceEmitter::flatElementsPerThread(stage), selection.elements_per_thread);
        EXPECT_EQ(selection.launch_kind, CompiledEquation::LaunchKind::Flat);
        EXPECT_TRUE(selection.uses_uint32_numel_arg);
        EXPECT_FALSE(selection.compiled_at_stamp);
        EXPECT_EQ(CudaSourceEmitter::emitFlat(stage, selection, "k"), CudaSourceEmitter::emitFlat(stage, "k"));
        if (selection.form == FusedKernelForm::FlatVector2) {
            EXPECT_EQ(selection.vector_storage_dtype, c.dtype);
            EXPECT_EQ(selection.vector_compute_dtype, c.compute.value());
        }

        FusedKernelFormSelection wrong_family = selection;
        wrong_family.form = FusedKernelForm::BroadcastScalar;
        EXPECT_THROW((void)CudaSourceEmitter::emitFlat(stage, wrong_family, "k"), std::runtime_error);
    }

    // A transposed output: the tiled form, launched as a tiled transpose with the emitter's packing.
    PhysicalExecutionStage transposed = fusedStageOf(Expression::input("x", DataType::BF16, DataType::BF16) +
                                                         Expression::input("z", DataType::BF16, DataType::BF16),
                                                     DataType::BF16);
    transposed.outputs[0].materialized_layout = MaterializedTensorLayout::Transposed;
    const FusedKernelFormSelection tiled = CudaSourceEmitter::selectFlatForm(transposed, /*use_uint32_index_math=*/false);
    EXPECT_EQ(tiled.form, FusedKernelForm::FlatTiledTranspose);
    EXPECT_EQ(tiled.launch_kind, CompiledEquation::LaunchKind::FusedTiledTranspose);
    EXPECT_EQ(tiled.elements_per_thread, 1U);
    EXPECT_EQ(tiled.tiled_transpose_pack_scalars, CudaSourceEmitter::tiledTransposePackScalars(transposed));
    EXPECT_FALSE(tiled.uses_uint32_numel_arg);
    EXPECT_FALSE(tiled.uses_uint32_tiled_transpose_index_math);
    EXPECT_EQ(CudaSourceEmitter::emitFlat(transposed, tiled, "k"), CudaSourceEmitter::emitFlat(transposed, "k", false));
}

namespace {
SpecializedBroadcastGroup rowBroadcastGroup(uint64_t rows, uint64_t width) {
    SpecializedBroadcastGroup group;
    group.numel = rows * width;
    group.output_dims = {rows, width};
    group.output_indices = {0u};
    group.used_input_slots = {0u, 1u};
    group.used_input_broadcast_offset_required = {true, true};
    group.used_input_visible_dims = {{rows, width}, {1u, width}};
    group.used_input_visible_strides = {{width, 1u}, {width, 1u}};
    group.used_input_load_kinds = {SpecializedInputLoadKind::NativeVector, SpecializedInputLoadKind::NativeVector};
    group.active_axes = {SpecializedBroadcastAxis{.dim = rows, .output_stride = width, .input_strides = {width, 0u}},
                         SpecializedBroadcastAxis{.dim = width, .output_stride = 1u, .input_strides = {1u, 1u}}};
    return group;
}
}  // namespace

// Every vector2 kernel writes its nodes through emitVector2NodeDefinitionsForSuffix, so an alias node (x + 0, x * 1)
// takes its source's value as the scalar emitters do; packed arithmetic would turn -0 + 0 into +0. Before, the flat and
// broadcast vector2 emitters had switches of their own that computed these nodes.
TEST(ExpressionReviewFixes, Vector2EmittersResolveAliasNodesLikeTheScalarPath) {
    struct Case {
        const char* name;
        std::function<Expression(const Expression&, const Expression&)> build;
        const char* absent;
        const char* present;
    };
    const auto fp16 = [](const Expression& e) { return e.withComputeDType(DataType::FP16); };
    const std::vector<Case> cases = {
        {"(a + 0) * b", [&](const Expression& a, const Expression& b) { return fp16(fp16(a + 0.0) * b); }, "__hadd2", "__hmul2"},
        {"(a * 1) + b", [&](const Expression& a, const Expression& b) { return fp16(fp16(a * 1.0) + b); }, "__hmul2", "__hadd2"},
    };
    for (const Case& c : cases) {
        SCOPED_TRACE(c.name);
        const Expression a = Expression::input("a", DataType::FP16, DataType::FP16);
        const Expression b = Expression::input("b", DataType::FP16, DataType::FP16);
        const PhysicalExecutionStage flat = fusedStageOf(c.build(a, b), DataType::FP16);
        ASSERT_EQ(CudaSourceEmitter::selectFlatForm(flat).form, FusedKernelForm::FlatVector2);
        const std::string flat_source = CudaSourceEmitter::emitFlat(flat, "k");
        EXPECT_EQ(flat_source.find(c.absent), std::string::npos) << flat_source;
        EXPECT_NE(flat_source.find(c.present), std::string::npos) << flat_source;

        const CompiledExecutionStage broadcast(flat.expr, std::shared_ptr<CompiledEquation>{}, {0u, 1u}, flat.outputs);
        const std::vector<SpecializedBroadcastGroup> groups = {rowBroadcastGroup(4, 7)};  // odd width: the vector2 form
        ASSERT_EQ(CudaSourceEmitter::selectBroadcastForm(broadcast, groups).form, FusedKernelForm::BroadcastVector2);
        const std::string broadcast_source = CudaSourceEmitter::emitSpecializedBroadcast(broadcast, groups, "k");
        EXPECT_EQ(broadcast_source.find(c.absent), std::string::npos) << broadcast_source;
        EXPECT_NE(broadcast_source.find(c.present), std::string::npos) << broadcast_source;
        EXPECT_EQ(broadcast_source.find("__restrict__"), std::string::npos) << broadcast_source;
    }

    // A materialized transpose keeps __restrict__: its threads read elements other threads write, so its output never
    // aliases an input.
    PhysicalExecutionStage transposed = fusedStageOf(Expression::input("x", DataType::BF16, DataType::BF16) +
                                                         Expression::input("z", DataType::BF16, DataType::BF16),
                                                     DataType::BF16);
    transposed.outputs[0].materialized_layout = MaterializedTensorLayout::Transposed;
    EXPECT_NE(CudaSourceEmitter::emitFlat(transposed, "k").find("__restrict__"), std::string::npos);
}

namespace {
// Hand-built index-aware stages, as the planner resolves them (see FusedIndexMappingEmitterTest).
struct IndexStageBuilder {
    PhysicalExpression expr;

    uint32_t push(ExprNode node) {
        node.compute_dtype = DataType::FP32;
        node.output_dtype = DataType::FP32;
        expr.nodes.push_back(node);
        return static_cast<uint32_t>(expr.nodes.size() - 1);
    }
    uint32_t input(const std::string& name) {
        const uint32_t slot = static_cast<uint32_t>(expr.inputs.size());
        expr.inputs.push_back(NamedInput{.name = name, .slot = slot, .kind = NamedInput::Kind::Tensor});
        ExprNode n{};
        n.op = ExprOp::INPUT;
        n.input_slot = slot;
        n.input_tensor_dtype = DataType::FP32;
        return push(n);
    }
    uint32_t op(ExprOp op, uint32_t lhs, uint32_t rhs = UINT32_MAX) {
        ExprNode n{};
        n.op = op;
        n.lhs = lhs;
        n.rhs = rhs;
        return push(n);
    }
    // s = s * s + s, `levels` times: 3^levels paths to `base`, 2 * levels distinct nodes.
    uint32_t sharedChain(uint32_t base, int levels) {
        for (int level = 0; level < levels; ++level) {
            base = op(ExprOp::ADD, op(ExprOp::MUL, base, base), base);
        }
        return base;
    }
    CompiledExecutionStage stage(const std::vector<uint32_t>& outputs) const {
        std::vector<CompiledStageOutput> stage_outputs;
        for (uint32_t i = 0; i < outputs.size(); ++i) {
            stage_outputs.push_back(CompiledStageOutput{.name = "out" + std::to_string(i), .local_node_idx = outputs[i], .value_id = 100u + i});
        }
        PhysicalExpression e = expr;
        e.output_node = outputs.front();
        std::vector<uint32_t> ids(expr.inputs.size());
        for (uint32_t i = 0; i < ids.size(); ++i) ids[i] = i;
        return CompiledExecutionStage(e, std::shared_ptr<CompiledEquation>{}, ids, stage_outputs);
    }
};

// One group over output dims {rows, cols}; every input is dense [rows, cols] unless given, node_dims per node.
SpecializedBroadcastGroup indexGroup(const std::vector<uint64_t>& output_dims,
                                     const std::vector<std::vector<uint64_t>>& input_dims,
                                     const std::vector<std::vector<uint64_t>>& node_dims,
                                     const std::vector<uint32_t>& output_indices) {
    SpecializedBroadcastGroup g;
    g.numel = output_dims[0] * output_dims[1];
    g.output_dims = output_dims;
    g.output_indices = output_indices;
    g.active_axes = {SpecializedBroadcastAxis{.dim = output_dims[0], .output_stride = output_dims[1], .input_strides = {}},
                     SpecializedBroadcastAxis{.dim = output_dims[1], .output_stride = 1, .input_strides = {}}};
    for (uint32_t slot = 0; slot < input_dims.size(); ++slot) {
        const std::vector<uint64_t>& dims = input_dims[slot];
        const std::vector<uint64_t> strides = dims.size() == 2 ? std::vector<uint64_t>{dims[1], 1} : std::vector<uint64_t>{1};
        g.used_input_slots.push_back(slot);
        g.used_input_broadcast_offset_required.push_back(true);
        g.used_input_visible_dims.push_back(dims);
        g.used_input_visible_strides.push_back(strides);
        g.used_input_load_kinds.push_back(SpecializedInputLoadKind::ScalarPack);
        if (dims.size() == 2 && dims == output_dims) {
            g.active_axes[0].input_strides.push_back(output_dims[1]);
            g.active_axes[1].input_strides.push_back(1);
        } else {  // a column vector [rows] broadcast along the columns
            g.active_axes[0].input_strides.push_back(1);
            g.active_axes[1].input_strides.push_back(0);
        }
    }
    g.node_dims = node_dims;
    return g;
}

size_t countOf(const std::string& text, const std::string& needle) {
    size_t count = 0;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++count;
    return count;
}
}  // namespace

// The per-index emitters (index-mapped, tiled logical-transpose consumer) write each node once per index in a scope.
// Before, every path through a shared node wrote it again: a 10-level s = s * s + s chain wrote its base 3^10 times.
TEST(ExpressionReviewFixes, PerIndexEmittersWriteASharedSubexpressionOnce) {
    constexpr int kLevels = 10;
    {
        // Index-mapped: a strided view of x[4,8] (every other column) feeds the chain.
        IndexStageBuilder b;
        const uint32_t x = b.input("x");
        ExprNode view{};
        view.op = ExprOp::STRIDED_VIEW;
        view.lhs = x;
        view.view_dims = {4, 4};
        view.view_strides = {8, 2};
        const uint32_t sv = b.push(view);
        const uint32_t root = b.sharedChain(sv, kLevels);
        std::vector<std::vector<uint64_t>> node_dims(b.expr.nodes.size(), {4, 4});
        node_dims[x] = {4, 8};
        const CompiledExecutionStage stage = b.stage({root});
        const std::vector<SpecializedBroadcastGroup> groups = {indexGroup({4, 4}, {{4, 8}}, node_dims, {0})};
        ASSERT_EQ(CudaSourceEmitter::selectBroadcastForm(stage, groups).form, FusedKernelForm::BroadcastIndexMapped);
        const std::string source = CudaSourceEmitter::emitSpecializedBroadcast(stage, groups, "k");
        EXPECT_EQ(countOf(source, "in0["), 1U) << "the view's one load";
        EXPECT_LT(source.size(), 20000U);
    }
    {
        // Logical-transpose consumer: transpose(x[4,6]) + b[6] (as a column), then the chain.
        IndexStageBuilder b;
        const uint32_t x = b.input("x");
        const uint32_t bias = b.input("b");
        const uint32_t t = b.op(ExprOp::TRANSPOSE, x);
        ExprNode unsq{};
        unsq.op = ExprOp::UNSQUEEZE;
        unsq.lhs = bias;
        unsq.unsqueeze_axes = {1};
        const uint32_t u = b.push(unsq);
        const uint32_t root = b.sharedChain(b.op(ExprOp::ADD, t, u), kLevels);
        std::vector<std::vector<uint64_t>> node_dims(b.expr.nodes.size(), {6, 4});
        node_dims[x] = {4, 6};
        node_dims[bias] = {6};
        node_dims[u] = {6, 1};
        const CompiledExecutionStage stage = b.stage({root});
        const std::vector<SpecializedBroadcastGroup> groups = {indexGroup({6, 4}, {{4, 6}, {6}}, node_dims, {0})};
        ASSERT_EQ(CudaSourceEmitter::selectBroadcastForm(stage, groups).form, FusedKernelForm::BroadcastTiledLogicalTransposeConsumer);
        const std::string source = CudaSourceEmitter::emitSpecializedBroadcast(stage, groups, "k");
        EXPECT_LT(source.size(), 60000U);
    }
}

// An index-mapped stage with two outputs evaluates both before storing either (an output can share storage with an
// input that a later output reads), and writes what they share once.
TEST(ExpressionReviewFixes, IndexMappedOutputsAreAllEvaluatedBeforeAnyStore) {
    IndexStageBuilder b;
    const uint32_t x = b.input("x");
    ExprNode view{};
    view.op = ExprOp::STRIDED_VIEW;
    view.lhs = x;
    view.view_dims = {4, 4};
    view.view_strides = {8, 2};
    const uint32_t sv = b.push(view);
    const uint32_t first = b.op(ExprOp::MUL, sv, sv);
    const uint32_t second = b.op(ExprOp::ADD, sv, first);
    std::vector<std::vector<uint64_t>> node_dims(b.expr.nodes.size(), {4, 4});
    node_dims[x] = {4, 8};
    const CompiledExecutionStage stage = b.stage({first, second});
    const std::vector<SpecializedBroadcastGroup> groups = {indexGroup({4, 4}, {{4, 8}}, node_dims, {0, 1})};
    ASSERT_EQ(CudaSourceEmitter::selectBroadcastForm(stage, groups).form, FusedKernelForm::BroadcastIndexMapped);
    const std::string source = CudaSourceEmitter::emitSpecializedBroadcast(stage, groups, "k");
    const size_t first_store = std::min(source.find("out0[idx] ="), source.find("out1[idx] ="));
    ASSERT_NE(first_store, std::string::npos) << source;
    EXPECT_EQ(source.find("in0[", first_store), std::string::npos) << "no input read after a store\n" << source;
    EXPECT_EQ(countOf(source, "in0["), 1U) << source;
}

namespace {
uint32_t pushNode(PhysicalExpression& expr, ExprOp op, std::optional<DataType> output, std::optional<DataType> compute,
                  uint32_t lhs = UINT32_MAX, uint32_t rhs = UINT32_MAX, double scalar = 0.0) {
    ExprNode n{};
    n.op = op;
    n.lhs = lhs;
    n.rhs = rhs;
    n.scalar_fp = scalar;
    n.output_dtype = output;
    n.compute_dtype = compute;
    expr.nodes.push_back(n);
    return static_cast<uint32_t>(expr.nodes.size() - 1);
}
}  // namespace

// Constant folding holds every value in the dtype the device holds it in: a constant in its output dtype, an op's
// operands and result in its compute dtype. Before, it computed in double: BF16 0.1 + 0.2 folded to 0.3 (the device
// computes 0.30029296875), and an INT32 constant of 2.7 reached an FP32 consumer as 2.7. Integer and boolean values are
// left to the device.
TEST(ExpressionReviewFixes, ConstantFoldingRoundsThroughEachValuesDType) {
    PhysicalExpression expr;
    const uint32_t a = pushNode(expr, ExprOp::SCALAR_FP, DataType::BF16, DataType::BF16, UINT32_MAX, UINT32_MAX, 0.1);
    const uint32_t b = pushNode(expr, ExprOp::SCALAR_FP, DataType::BF16, DataType::BF16, UINT32_MAX, UINT32_MAX, 0.2);
    const uint32_t sum32 = pushNode(expr, ExprOp::ADD, DataType::FP32, DataType::FP32, a, b);
    const uint32_t third = pushNode(expr, ExprOp::SCALAR_FP, DataType::FP32, DataType::FP32, UINT32_MAX, UINT32_MAX, 1.0 / 3.0);
    const uint32_t sum16 = pushNode(expr, ExprOp::ADD, DataType::FP16, DataType::FP16, third, third);
    const uint32_t int_leaf = pushNode(expr, ExprOp::SCALAR_FP, DataType::INT32, DataType::INT32, UINT32_MAX, UINT32_MAX, 2.7);
    const uint32_t int_sum = pushNode(expr, ExprOp::ADD, DataType::FP32, DataType::FP32, int_leaf, third);
    const uint32_t unresolved = pushNode(expr, ExprOp::SCALAR_FP, std::nullopt, std::nullopt, UINT32_MAX, UINT32_MAX, 1.0);

    double value = 0.0;
    ASSERT_TRUE(tryGetEmitterConstantValue(expr, a, value));
    EXPECT_EQ(value, 0.10009765625);  // BF16 nearest to 0.1
    ASSERT_TRUE(tryGetEmitterConstantValue(expr, sum32, value));
    EXPECT_EQ(value, 0.30029296875);  // bf16(0.1) + bf16(0.2), exact in FP32
    ASSERT_TRUE(tryGetEmitterConstantValue(expr, sum16, value));
    // fp16(float(1/3)) doubled in FP16.
    EXPECT_EQ(value, 2.0 * static_cast<double>(__half2float(__float2half_rn(static_cast<float>(1.0 / 3.0)))));
    EXPECT_FALSE(tryGetEmitterConstantValue(expr, int_leaf, value)) << "an integer constant is left to the device's cast";
    EXPECT_FALSE(tryGetEmitterConstantValue(expr, int_sum, value));
    EXPECT_FALSE(tryGetEmitterConstantValue(expr, unresolved, value));
}

// A per-element RoPE result broadcast along its sequence axis has one position (0) and a sequence length of 1; the
// output's sequence coordinate would rotate each broadcast copy differently. Along the head-dim axis it is refused.
TEST(ExpressionReviewFixes, PerElementRopeBroadcastAlongTheSequenceUsesPositionZero) {
    const auto build = [](const std::vector<uint64_t>& rope_dims) {
        // rope(x) + y with y [2,4,16,64] (sequence axis 2, head-dim axis 3), x and the RoPE result rope_dims.
        PhysicalExpression expr;
        expr.inputs.push_back(NamedInput{.name = "x", .slot = 0, .kind = NamedInput::Kind::Tensor});
        expr.inputs.push_back(NamedInput{.name = "y", .slot = 1, .kind = NamedInput::Kind::Tensor});
        const auto input = [&](uint32_t slot) {
            ExprNode n{};
            n.op = ExprOp::INPUT;
            n.input_slot = slot;
            n.input_tensor_dtype = DataType::FP32;
            n.output_dtype = DataType::FP32;
            n.compute_dtype = DataType::FP32;
            expr.nodes.push_back(n);
            return static_cast<uint32_t>(expr.nodes.size() - 1);
        };
        const uint32_t x = input(0);
        const uint32_t y = input(1);
        ExprNode rope{};
        rope.op = ExprOp::ROPE;
        rope.rope.emplace();
        rope.lhs = x;
        rope.compute_dtype = DataType::FP32;
        rope.output_dtype = DataType::FP32;
        expr.nodes.push_back(rope);
        const uint32_t r = static_cast<uint32_t>(expr.nodes.size() - 1);
        const uint32_t sum = pushNode(expr, ExprOp::ADD, DataType::FP32, DataType::FP32, r, y);
        expr.output_node = sum;
        const CompiledExecutionStage stage(
            expr, std::shared_ptr<CompiledEquation>{}, {0u, 1u}, {CompiledStageOutput{.name = "out0", .local_node_idx = sum, .value_id = 100u}});

        const std::vector<uint64_t> dims{2, 4, 16, 64};
        SpecializedBroadcastGroup g;
        g.numel = 2 * 4 * 16 * 64;
        g.output_dims = dims;
        g.output_indices = {0u};
        const std::vector<uint64_t> out_strides{4096, 1024, 64, 1};
        std::vector<uint64_t> x_strides(4, 0);
        uint64_t stride = 1;
        for (size_t axis = 4; axis-- > 0;) {
            x_strides[axis] = rope_dims[axis] == 1 ? 0 : stride;
            stride *= rope_dims[axis];
        }
        for (size_t axis = 0; axis < 4; ++axis) {
            g.active_axes.push_back(SpecializedBroadcastAxis{.dim = dims[axis], .output_stride = out_strides[axis], .input_strides = {x_strides[axis], out_strides[axis]}});
        }
        g.used_input_slots = {0u, 1u};
        g.used_input_broadcast_offset_required = {true, true};
        g.used_input_visible_dims = {rope_dims, dims};
        std::vector<uint64_t> x_visible_strides(4, 1);
        for (size_t axis = 3; axis-- > 0;) x_visible_strides[axis] = x_visible_strides[axis + 1] * rope_dims[axis + 1];
        g.used_input_visible_strides = {x_visible_strides, out_strides};
        g.used_input_load_kinds = {SpecializedInputLoadKind::ScalarPack, SpecializedInputLoadKind::ScalarPack};
        g.node_dims = {rope_dims, dims, rope_dims, dims};
        return std::make_pair(stage, g);
    };

    {
        const auto [stage, group] = build({2, 4, 1, 64});
        ASSERT_EQ(CudaSourceEmitter::selectBroadcastForm(stage, {group}).form, FusedKernelForm::BroadcastScalar);
        const std::string source = CudaSourceEmitter::emitSpecializedBroadcast(stage, {group}, "k");
        EXPECT_NE(source.find("float rope_position = static_cast<float>(0ULL)"), std::string::npos) << source;
        EXPECT_EQ(source.find("static_cast<float>(c_2)"), std::string::npos) << source;
    }
    {
        // Not broadcast: the one-thread-per-pair form, which takes its row from the pair index.
        const auto [stage, group] = build({2, 4, 16, 64});
        EXPECT_EQ(CudaSourceEmitter::selectBroadcastForm(stage, {group}).form, FusedKernelForm::BroadcastRopePair);
    }
    {
        const auto [stage, group] = build({2, 4, 16, 1});
        EXPECT_THROW((void)CudaSourceEmitter::emitSpecializedBroadcast(stage, {group}, "k"), std::runtime_error);
    }
}

// A flat kernel with 32-bit index math runs only where its packet arithmetic cannot wrap: its threads run past the end
// by one block and one packet (dense) or one grid stride (ragged), and those packet bases must stay below 2^32.
TEST(ExpressionReviewFixes, FlatUInt32IndexMathLeavesRoomForTheLaunchOvershoot) {
    constexpr uint64_t kMax = std::numeric_limits<uint32_t>::max();
    CompiledEquation dense;
    dense.uses_uint32_numel_arg = true;
    dense.elements_per_thread = 16;
    EXPECT_TRUE(dense.fitsUInt32IndexMath(1000));
    EXPECT_TRUE(dense.fitsUInt32IndexMath(kMax - 257 * 16));
    EXPECT_FALSE(dense.fitsUInt32IndexMath(kMax - 257 * 16 + 1));
    EXPECT_FALSE(dense.fitsUInt32IndexMath(kMax));
    EXPECT_FALSE(dense.fitsUInt32IndexMath(kMax + 1));

    CompiledEquation ragged;
    ragged.uses_uint32_numel_arg = true;
    ragged.elements_per_thread = 8;
    ragged.uses_device_runtime_extent = true;
    ragged.device_runtime_extent_occupancy_grid_blocks = 1000;
    EXPECT_TRUE(ragged.fitsUInt32IndexMath(kMax - (257 + 1000 * 256) * 8));
    EXPECT_FALSE(ragged.fitsUInt32IndexMath(kMax - (257 + 1000 * 256) * 8 + 1));
}

// Transcendentals at FP16 / BF16 compute are computed in FP32 and rounded once on every path: the packed (vector2) lane
// form used CUDA's half2 approximations (h2exp, h2log, h2sqrt, h2tanh, ...) and the scalar FP16 path htanh, so the same
// expression could round differently depending on whether its stage was vectorized.
TEST(ExpressionReviewFixes, PackedTranscendentalsComputeInFp32LikeTheScalarPath) {
    const std::vector<std::string> half_functions = {"h2exp", "h2log", "h2sqrt", "h2tanh", "htanh"};
    for (DataType dtype : {DataType::FP16, DataType::BF16}) {
        SCOPED_TRACE(TensorDescriptor::getElementTypeName(dtype));
        const auto packed = [dtype](const Expression& e) { return e.withComputeDType(dtype); };
        const Expression x = Expression::input("x", dtype, dtype);
        Expression v = packed(packed(packed(x * Expression(0.25)).exp()) + Expression(1.0));
        v = packed(packed(v.ln()).sqrt());
        v = packed(packed(packed(v.exp2()).log2()) * Expression(0.5));
        v = packed(packed(packed(v.exp10()).log10()).tanh());
        const PhysicalExecutionStage stage = fusedStageOf(v.withOutputDType(dtype), dtype);
        ASSERT_EQ(CudaSourceEmitter::selectFlatForm(stage).form, FusedKernelForm::FlatVector2);
        ASSERT_EQ(CudaSourceEmitter::selectFlatForm(stage).elements_per_thread, 8U);
        const std::string source = CudaSourceEmitter::emitFlat(stage, "k");
        for (const std::string& function : half_functions) {
            EXPECT_EQ(source.find(function + "("), std::string::npos) << function << "\n" << source;
        }
        for (const char* function : {"expf(", "logf(", "sqrtf(", "exp2f(", "log2f(", "exp10f(", "log10f(", "tanhf("}) {
            EXPECT_NE(source.find(function), std::string::npos) << function;
        }
    }

    // The scalar path at FP16 compute (an FP32 output keeps the stage off the packed form).
    const Expression x = Expression::input("x", DataType::FP16, DataType::FP16);
    const PhysicalExecutionStage scalar =
        fusedStageOf(x.tanh().withComputeDType(DataType::FP16).withOutputDType(DataType::FP32), DataType::FP16);
    ASSERT_NE(CudaSourceEmitter::selectFlatForm(scalar).form, FusedKernelForm::FlatVector2);
    const std::string source = CudaSourceEmitter::emitFlat(scalar, "k");
    EXPECT_EQ(source.find("htanh("), std::string::npos) << source;
    EXPECT_NE(source.find("tanhf("), std::string::npos) << source;
}

// ---------------------------------------------------------------------------------------------------------------------
// V1: one matmul operand-gradient rule for MATMUL and GEMM; a scalar alpha's gradient reuses dA
// ---------------------------------------------------------------------------------------------------------------------

namespace {
size_t countMatmuls(const PhysicalOutputs& outputs) {
    size_t count = 0;
    for (const ExprNode& node : outputs.expr->nodes) {
        count += node.op == ExprOp::MATMUL ? 1 : 0;
    }
    return count;
}
}  // namespace

TEST(ExpressionReviewFixes, ScalarGemmAlphaGradientReusesTheOperandGradientMatmul) {
    // sum(dy * op(A) op(B)) = sum(A * dA_unscaled) = sum(B * dB_unscaled): with dA or dB built, the alpha gradient
    // needs no further matmul. Only alpha alone replays the forward product.
    const Expression a = Expression::input("a", DataType::FP32, DataType::FP32);
    const Expression b = Expression::input("b", DataType::FP32, DataType::FP32);
    const Expression c = Expression::input("c", DataType::FP32, DataType::FP32);
    const Expression s = Expression::input("s", DataType::FP32, DataType::FP32);
    PhysicalOutputs forward =
        Expression::outputs({{"y", Expression::gemm(a, b, c, Expression::constantScalar(2.5) * s, Expression::constantScalar(1.0))}})
            .physicalOutputs();
    resolveOutputsDTypesInPlace(forward, std::vector<DataType>(forward.expr->inputs.size(), DataType::FP32));
    const std::unordered_map<std::string, std::vector<uint64_t>> dims = {{"a", {2, 3}}, {"b", {3, 4}}, {"c", {2, 4}}, {"s", {1}}};
    auto matmulsFor = [&](const std::vector<std::string>& wrt) {
        return countMatmuls(buildBackwardOutputsWithForwardValueRequirements(forward, wrt, std::string("dy"), dims).outputs);
    };
    EXPECT_EQ(matmulsFor({"a", "b", "s"}), 2u) << "dA and dB; alpha from dA";
    EXPECT_EQ(matmulsFor({"a", "s"}), 1u) << "dA; alpha from dA";
    EXPECT_EQ(matmulsFor({"b", "s"}), 1u) << "dB; alpha from dB";
    EXPECT_EQ(matmulsFor({"s"}), 1u) << "the replayed product";

    // The matmul stage takes a single-element alpha only; its gradient refuses any other by name.
    const std::unordered_map<std::string, std::vector<uint64_t>> per_element_alpha = {
        {"a", {2, 3}}, {"b", {3, 4}}, {"c", {2, 4}}, {"s", {2, 4}}};
    try {
        (void)buildBackwardOutputsWithForwardValueRequirements(forward, {"a", "s"}, std::string("dy"), per_element_alpha);
        ADD_FAILURE() << "a per-element alpha's gradient was built";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("alpha of a single element"), std::string::npos) << e.what();
    }
}

TEST(ExpressionReviewFixes, GemmOperandAndAlphaGradientsAgreeWithTheHostInEveryTransposeCombination) {
    // dA with alpha (alpha from dA) and dB with alpha (alpha from dB), in each transpose combination.
    REQUIRE_CUDA_DEVICE_FOR_REVIEW_FIXES();
    Stream stream(0);
    const size_t M = 2, K = 3, N = 4;
    const std::vector<float> a_values = rampValues(M * K, 0.25f, -0.5f);
    const std::vector<float> b_values = rampValues(K * N, 0.125f, -0.25f);
    const std::vector<float> c_values = rampValues(M * N, 0.1f, 0.0f);
    const std::vector<float> dy_values = rampValues(M * N, -0.2f, 0.5f);
    const double alpha = 2.5 * 0.8;
    for (const bool transpose_a : {false, true}) {
        for (const bool transpose_b : {false, true}) {
            SCOPED_TRACE(std::string("transpose_a ") + (transpose_a ? "1" : "0") + ", transpose_b " + (transpose_b ? "1" : "0"));
            // op(A)[i][p] and op(B)[p][j] from the stored layouts.
            auto opA = [&](size_t i, size_t p) { return static_cast<double>(transpose_a ? a_values[p * M + i] : a_values[i * K + p]); };
            auto opB = [&](size_t p, size_t j) { return static_cast<double>(transpose_b ? b_values[j * K + p] : b_values[p * N + j]); };
            double expected_s = 0.0;
            std::vector<double> expected_a(M * K, 0.0);  // in A's stored layout
            std::vector<double> expected_b(K * N, 0.0);  // in B's stored layout
            for (size_t i = 0; i < M; ++i) {
                for (size_t j = 0; j < N; ++j) {
                    double ab = 0.0;
                    for (size_t p = 0; p < K; ++p) {
                        ab += opA(i, p) * opB(p, j);
                        const size_t a_index = transpose_a ? p * M + i : i * K + p;
                        expected_a[a_index] += alpha * dy_values[i * N + j] * opB(p, j);
                        const size_t b_index = transpose_b ? j * K + p : p * N + j;
                        expected_b[b_index] += alpha * dy_values[i * N + j] * opA(i, p);
                    }
                    expected_s += 2.5 * dy_values[i * N + j] * ab;
                }
            }

            const std::unordered_map<std::string, Tensor> inputs = {
                {"a", makeGpuTensor(transpose_a ? std::vector<uint64_t>{K, M} : std::vector<uint64_t>{M, K}, a_values, stream)},
                {"b", makeGpuTensor(transpose_b ? std::vector<uint64_t>{N, K} : std::vector<uint64_t>{K, N}, b_values, stream)},
                {"c", makeGpuTensor({M, N}, c_values, stream)},
                {"s", makeGpuTensor({1}, {0.8f}, stream)},
                {"dy", makeGpuTensor({M, N}, dy_values, stream)},
            };
            const Expression y = Expression::gemm(Expression::input("a"),
                                                  Expression::input("b"),
                                                  Expression::input("c"),
                                                  Expression::constantScalar(2.5) * Expression::input("s"),
                                                  Expression::constantScalar(1.0),
                                                  transpose_a,
                                                  transpose_b);
            FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
            // alpha from dA, then from dB.
            for (const std::string& operand : {std::string("a"), std::string("b")}) {
                SCOPED_TRACE("wrt " + operand + ", s");
                FusedEquation backward = forward.compileBackward({operand, "s"}, "dy");
                auto [forward_plan, backward_plan] = backward.stampForwardBackwardPair(inputs, stream);
                forward_plan.run();
                backward_plan.run();
                const std::vector<float> s_grad = copyToCpuValues(backward_plan.output("s_grad"), stream);
                const std::vector<float> operand_grad = copyToCpuValues(backward_plan.output(operand + "_grad"), stream);
                ASSERT_EQ(s_grad.size(), 1u);
                EXPECT_NEAR(s_grad[0], expected_s, 1.0e-3 * std::fabs(expected_s) + 1.0e-4) << "alpha";
                const std::vector<double>& expected = operand == "a" ? expected_a : expected_b;
                ASSERT_EQ(operand_grad.size(), expected.size());
                for (size_t index = 0; index < operand_grad.size(); ++index) {
                    EXPECT_NEAR(operand_grad[index], expected[index], 1.0e-4) << "d" << operand << "[" << index << "]";
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// V3: ReLU'(0) = 0 (ReLU's max marks its tie as passing no gradient, as ReLU6's and hard tanh's bounds do; any other max /
// min splits a tie)
// ---------------------------------------------------------------------------------------------------------------------

namespace {
size_t countOpsInBackward(const Expression& y, ExprOp op) {
    PhysicalOutputs forward = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(forward, std::vector<DataType>(forward.expr->inputs.size(), DataType::FP32));
    std::unordered_map<std::string, std::vector<uint64_t>> dims;
    for (const NamedInput& input : forward.expr->inputs) {
        dims.emplace(input.name, std::vector<uint64_t>{2, 3});
    }
    const BackwardBuildResult build = buildBackwardOutputsWithForwardValueRequirements(forward, {}, std::string("dy"), dims);
    size_t count = 0;
    for (const ExprNode& node : build.outputs.expr->nodes) {
        count += node.op == op ? 1 : 0;
    }
    return count;
}
}  // namespace

TEST(ExpressionReviewFixes, OnlyActivationBoundsTakeNoGradientAtTheTie) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    // relu, and relu6 and hardTanh at both bounds, floor the tie-split mask; an explicit max(x, 0) does not.
    EXPECT_EQ(countOpsInBackward(x.relu(), ExprOp::FLOOR), 1u);
    EXPECT_EQ(countOpsInBackward(x.relu6(), ExprOp::FLOOR), 2u);
    EXPECT_EQ(countOpsInBackward(x.hardTanh(), ExprOp::FLOOR), 2u);
    EXPECT_EQ(countOpsInBackward(x.max(Expression(0.0)), ExprOp::FLOOR), 0u);
    EXPECT_EQ(countOpsInBackward(x.softplus(), ExprOp::FLOOR), 0u);
    // The mark is part of the node: relu and max(x, 0) are different graphs.
    EXPECT_NE(canonicalize(Expression::outputs({{"y", x.relu()}}).physicalOutputs()),
              canonicalize(Expression::outputs({{"y", x.max(Expression(0.0))}}).physicalOutputs()));
}

// Where the caller has the forward's outputs (a layer's backward), the gradient of ReLU, ReLU6, hard tanh, ELU and SELU reads
// the result and not the operand; a backward that has only the forward's inputs reads those, as before.
TEST(ExpressionReviewFixes, GradientsAreTakenAtTheResultWhereItGivesThem) {
    const Expression x = Expression::input("x"), b = Expression::input("b");
    const auto resolved = [](const Expression& y, DataType dtype = DataType::FP32) {
        PhysicalOutputs forward = Expression::outputs({{"y", y}}).physicalOutputs();
        resolveOutputsDTypesInPlace(forward, std::vector<DataType>(forward.expr->inputs.size(), dtype));
        return forward;
    };
    const std::unordered_map<std::string, std::vector<uint64_t>> dims = {{"x", {2, 3}}, {"b", {2, 3}}};
    // The inputs that what computes the outputs reads.
    const auto reads = [](const PhysicalOutputs& backward) {
        std::set<std::string> names;
        std::vector<uint32_t> stack;
        for (const NamedOutput& output : backward.outputs) stack.push_back(output.node_idx);
        while (!stack.empty()) {
            const ExprNode& node = backward.expr->nodes.at(stack.back());
            stack.pop_back();
            if (node.op == ExprOp::INPUT) names.insert(backward.expr->inputs.at(node.input_slot).name);
            for (const uint32_t operand : {node.lhs, node.rhs, node.aux})
                if (operand != UINT32_MAX) stack.push_back(operand);
        }
        return names;
    };
    for (const Expression& y : {x.relu(), (x + b).relu(), (x + b).relu6(), (x + b).hardTanh(), (x + b).elu(), (x + b).elu(0.25), (x + b).selu()}) {
        PhysicalOutputs forward = resolved(y);
        const SavedForwardValueInputNames names = gradientAtResultInputNames(forward);
        ASSERT_EQ(names.size(), 1u);
        const std::string kept = names.at(forward.outputs.front().node_idx);
        const BackwardBuildResult at_result = buildBackwardOutputsWithForwardValueRequirements(forward, {"x"}, std::string("dy"), dims, false, names);
        ASSERT_EQ(at_result.forward_value_requirements.size(), 1u);
        EXPECT_EQ(at_result.forward_value_requirements.front().forward_node_index, forward.outputs.front().node_idx);
        EXPECT_EQ(reads(at_result.outputs), (std::set<std::string>{"dy", kept}));
        const BackwardBuildResult alone = buildBackwardOutputsWithForwardValueRequirements(forward, {"x"}, std::string("dy"), dims);
        EXPECT_TRUE(alone.forward_value_requirements.empty());
        EXPECT_TRUE(reads(alone.outputs).contains("x"));
        // An output the forward does not write is not there to read.
        forward.forward_unwritten_outputs = {"y"};
        EXPECT_TRUE(gradientAtResultInputNames(forward).empty());
    }
    // An explicit max(x, 0) splits its tie, which its result does not show; the others' results do not give their derivative.
    for (const Expression& y : {x.max(Expression(0.0)), x.gelu(), x.swish(), x.softplus(), x.hardSwish(), x.elu(-1.0),
                                x.max(Expression(0.0)) + b.min(Expression(0.0)).expm1()})
        EXPECT_TRUE(gradientAtResultInputNames(resolved(y)).empty());

    // The constants are as the result's dtype stores them: a value that is at a bound compares equal to it.
    const auto ruleOf = [&](const Expression& y, DataType dtype) {
        const PhysicalOutputs forward = resolved(y, dtype);
        return gradientAtResult(*forward.expr, forward.outputs.front().node_idx, dtype);
    };
    for (const DataType dtype : {DataType::FP32, DataType::BF16, DataType::FP16}) {
        const auto held = [&](double value) {
            const float single = static_cast<float>(value);
            return static_cast<double>(dtype == DataType::FP32   ? single
                                       : dtype == DataType::BF16 ? __bfloat162float(__float2bfloat16(single))
                                                                 : __half2float(__float2half(single)));
        };
        const std::optional<GradientAtResult> bounded = ruleOf(x.hardTanh(-0.3, 0.7), dtype), exponential = ruleOf(x.elu(0.7), dtype);
        ASSERT_TRUE(bounded.has_value() && exponential.has_value());
        EXPECT_EQ(std::get<GradientAtResult::Bounded>(bounded->derivative), (GradientAtResult::Bounded{held(-0.3), held(0.7)}));
        EXPECT_EQ(std::get<GradientAtResult::Exponential>(exponential->derivative), (GradientAtResult::Exponential{1.0, held(0.7)}));
        EXPECT_FALSE(ruleOf(x.hardTanh(0.5, 0.5), dtype).has_value());  // no value is between
    }
    EXPECT_TRUE(ruleOf(x.hardTanh(1.0, 1.0 + 1e-5), DataType::FP32).has_value());
    EXPECT_FALSE(ruleOf(x.hardTanh(1.0, 1.0 + 1e-5), DataType::BF16).has_value());  // BF16 stores the two bounds alike
}

// The numbers: a stamped forward and its backward at the result, against the derivative at the operand.
TEST(ExpressionReviewFixes, GradientsAtTheResultAreTheOperands) {
    REQUIRE_CUDA_DEVICE_FOR_REVIEW_FIXES();
    Stream stream(0);
    const std::vector<float> x_values = {-9.0f, -1.0f, -0.75f, -0.0f, 0.0f, 0.5f, 1.0f, 3.0f, 5.75f, 6.0f, 6.5f, 100.0f};
    const std::vector<float> dy_values = {1.0f, 2.0f, -1.0f, 1.0f, 3.0f, 1.0f, 4.0f, -2.0f, 1.0f, 5.0f, 1.0f, 1.0f};
    struct Activation {
        const char* name;
        std::function<Expression(const Expression&)> apply;
        std::function<double(double)> derivative;
    };
    const auto elu = [](double alpha) { return [alpha](double v) { return v > 0.0 ? 1.0 : alpha * std::exp(v); }; };
    const std::vector<Activation> activations = {
        {"relu", [](const Expression& v) { return v.relu(); }, [](double v) { return v > 0.0 ? 1.0 : 0.0; }},
        {"relu6", [](const Expression& v) { return v.relu6(); }, [](double v) { return v > 0.0 && v < 6.0 ? 1.0 : 0.0; }},
        {"hardTanh", [](const Expression& v) { return v.hardTanh(); }, [](double v) { return v > -1.0 && v < 1.0 ? 1.0 : 0.0; }},
        {"hardTanh(-0.3, 0.7)", [](const Expression& v) { return v.hardTanh(-0.3, 0.7); }, [](double v) { return v > -0.3 && v < 0.7 ? 1.0 : 0.0; }},
        {"elu", [](const Expression& v) { return v.elu(); }, elu(1.0)},
        {"elu(0.25)", [](const Expression& v) { return v.elu(0.25); }, elu(0.25)},
        {"selu", [](const Expression& v) { return v.selu(); }, [](double v) { return v > 0.0 ? 1.05070098 : 1.758099326 * std::exp(v); }},
    };
    const Tensor dy = makeGpuTensor({2, 6}, dy_values, stream);
    for (const Activation& activation : activations) {
        SCOPED_TRACE(activation.name);
        const Tensor x = makeGpuTensor({2, 6}, x_values, stream);
        FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", activation.apply(Expression::input("x"))}}).physicalOutputs(), 0);
        StampedExecutionPlan forward = equation.stamp({{"x", x}}, stream);
        forward.run();
        PhysicalOutputs outputs = Expression::outputs({{"y", activation.apply(Expression::input("x"))}}).physicalOutputs();
        resolveOutputsDTypesInPlace(outputs, {DataType::FP32});
        SavedForwardValueInputNames names = gradientAtResultInputNames(outputs);
        ASSERT_EQ(names.size(), 1u);
        names.begin()->second = "kept";
        const PhysicalOutputs gradient = buildBackwardOutputsWithForwardValueRequirements(
            outputs, {"x"}, std::string("dy"), std::unordered_map<std::string, std::vector<uint64_t>>{{"x", {2, 6}}}, false, names).outputs;
        StampedExecutionPlan backward =
            FusedEquation::compile(gradient, 0).stamp({{"x", x}, {"dy", dy}, {"kept", forward.output("y")}}, stream);
        backward.run();
        const std::vector<float> got = copyToCpuValues(backward.output("x_grad"), stream);
        ASSERT_EQ(got.size(), x_values.size());
        for (size_t i = 0; i < got.size(); ++i) EXPECT_NEAR(got[i], dy_values[i] * activation.derivative(x_values[i]), 3.0e-6) << "at " << x_values[i];
    }
}

// Leaky ReLU: x above 0 and the slope times x at and below it, so its gradient at exactly 0 is the slope. With a slope of 0
// it is ReLU, whose gradient at 0 is 0.
TEST(ExpressionReviewFixes, LeakyReluIsItsSlopeAtAndBelowZero) {
    REQUIRE_CUDA_DEVICE_FOR_REVIEW_FIXES();
    Stream stream(0);
    const std::vector<float> x_values = {-1.0f, 0.0f, 2.0f, 0.0f, -0.0f, 1.0f, -8.0f, 0.5f};
    const std::vector<float> dy_values = {1.0f, 1.0f, 1.0f, 2.0f, 3.0f, 4.0f, -2.0f, -1.0f};
    const std::unordered_map<std::string, Tensor> inputs = {
        {"x", makeGpuTensor({2, 4}, x_values, stream)},
        {"dy", makeGpuTensor({2, 4}, dy_values, stream)},
    };
    const Expression x = Expression::input("x");
    // Values: every one of these is exact in FP32.
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", x.leakyRelu(0.25)}}).physicalOutputs(), 0);
    StampedExecutionPlan forward = equation.stamp({{"x", inputs.at("x")}}, stream);
    forward.run();
    EXPECT_EQ(copyToCpuValues(forward.output("y"), stream), (std::vector<float>{-0.25f, 0.0f, 2.0f, 0.0f, -0.0f, 1.0f, -2.0f, 0.5f}));
    // Gradients: dy above 0, the slope times dy at and below it.
    EXPECT_EQ(runGradient(Expression::outputs({{"y", x.leakyRelu(0.25)}}), inputs, "x", stream),
              (std::vector<float>{0.25f, 0.25f, 1.0f, 0.5f, 0.75f, 4.0f, -0.5f, -1.0f}));
    // A negative slope is taken as given.
    EXPECT_EQ(runGradient(Expression::outputs({{"y", x.leakyRelu(-0.5)}}), inputs, "x", stream),
              (std::vector<float>{-0.5f, -0.5f, 1.0f, -1.0f, -1.5f, 4.0f, 1.0f, -1.0f}));
    // A slope of 0 is ReLU, at 0 too.
    EXPECT_EQ(runGradient(Expression::outputs({{"y", x.leakyRelu(0.0)}}), inputs, "x", stream),
              runGradient(Expression::outputs({{"y", x.relu()}}), inputs, "x", stream));
    EXPECT_THROW((void)x.leakyRelu(std::numeric_limits<double>::infinity()), std::invalid_argument);
}

TEST(ExpressionReviewFixes, ReluGradientIsZeroAtZeroAndSoftplusStaysExact) {
    REQUIRE_CUDA_DEVICE_FOR_REVIEW_FIXES();
    Stream stream(0);
    const std::vector<float> x_values = {-1.0f, 0.0f, 2.0f, 0.0f, -0.0f, 1.0f};
    const std::vector<float> dy_values = {1.0f, 1.0f, 1.0f, 2.0f, 3.0f, 4.0f};
    const std::unordered_map<std::string, Tensor> inputs = {
        {"x", makeGpuTensor({2, 3}, x_values, stream)},
        {"w", makeGpuTensor({2, 3}, x_values, stream)},
        {"dy", makeGpuTensor({2, 3}, dy_values, stream)},
    };
    const Expression x = Expression::input("x");
    EXPECT_EQ(runGradient(Expression::outputs({{"y", x.relu()}}), inputs, "x", stream),
              (std::vector<float>{0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 4.0f}));
    // softplus'(0) = 1/2: its max(x, 0) and |x| kinks cancel only if the max's tie splits.
    const std::vector<float> softplus = runGradient(Expression::outputs({{"y", x.softplus()}}), inputs, "x", stream);
    ASSERT_EQ(softplus.size(), x_values.size());
    for (size_t i = 0; i < x_values.size(); ++i) {
        const double sigmoid = 1.0 / (1.0 + std::exp(-static_cast<double>(x_values[i])));
        EXPECT_NEAR(softplus[i], dy_values[i] * sigmoid, 1.0e-5) << "softplus' at " << x_values[i];
    }
    // max(x, w) with x == w everywhere: each side takes half.
    const std::vector<float> split = runGradient(Expression::outputs({{"y", x.max(Expression::input("w"))}}), inputs, "x", stream);
    EXPECT_EQ(split, (std::vector<float>{0.5f, 0.5f, 0.5f, 1.0f, 1.5f, 2.0f}));
}

// ---------------------------------------------------------------------------------------------------------------------
// S1: one StampedMatmul launch for runs and conditional capture; no pinned host scratch; no self-pointing scale
// ---------------------------------------------------------------------------------------------------------------------

namespace {
TensorScalarBinding deviceFp32Scalar(float value, Stream& stream) {
    return TensorScalarBinding{.buffer = makeGpuTensor({1}, {value}, stream), .byteOffset = 0, .sourceDType = DataType::FP32};
}
}  // namespace

// The rewrite the GPU test below relies on: a matmul scaled by a device scalar plus a bias row is one GEMM whose alpha
// is that device scalar and whose addend is the rank-1 bias (cuBLASLt's bias epilogue).
TEST(ExpressionReviewFixes, ScaledMatmulPlusABiasRowIsABiasEpilogueGemmWithADeviceAlpha) {
    const Expression a = Expression::input("a", DataType::FP32, DataType::FP32);
    const Expression b = Expression::input("b", DataType::FP32, DataType::FP32);
    const Expression bias = Expression::input("bias", DataType::FP32, DataType::FP32);
    const Expression s = Expression::tensorRuntimeScalar("s", DataType::FP32, DataType::FP32);
    PhysicalOutputs outputs = Expression::outputs({{"y", Expression::matmul(a, b) * s + bias}}).physicalOutputs();
    resolveOutputsDTypesInPlace(outputs, std::vector<DataType>(outputs.expr->inputs.size(), DataType::FP32));
    const std::unordered_map<std::string, std::vector<uint64_t>> dims = {{"a", {8, 16}}, {"b", {16, 12}}, {"bias", {12}}};
    std::unordered_map<uint32_t, RuntimeInputValue> roots;
    for (const NamedInput& input : outputs.expr->inputs) {
        if (dims.contains(input.name)) {
            roots.emplace(input.slot, Tensor(cpuPlacement, TensorDescriptor(DataType::FP32, dims.at(input.name))));
        }
    }
    fused_equation_parts::optimizeExpressionGemmPatternsInPlace(*outputs.expr, roots);
    const ExprNode& root = outputs.expr->nodes.at(outputs.outputs.front().node_idx);
    ASSERT_EQ(root.op, ExprOp::GEMM);
    ASSERT_NE(root.alpha_node, UINT32_MAX);
    EXPECT_EQ(outputs.expr->nodes.at(root.alpha_node).op, ExprOp::TENSOR_RUNTIME_SCALAR);
    EXPECT_EQ(root.beta_node, UINT32_MAX);
    EXPECT_DOUBLE_EQ(root.beta_fp, 1.0);
    const ExprNode& addend = outputs.expr->nodes.at(root.aux);
    ASSERT_EQ(addend.op, ExprOp::INPUT);
    EXPECT_EQ(outputs.expr->inputs.at(addend.input_slot).name, "bias");
}

// A device alpha moves beta (1) to the device too. The bias epilogue asks only that beta is 1; it used to read the
// moved beta as a device scale and throw.
TEST(ExpressionReviewFixes, BiasEpilogueGemmTakesADeviceAlpha) {
    REQUIRE_CUDA_DEVICE_FOR_REVIEW_FIXES();
    Stream stream(0);
    constexpr size_t M = 8, K = 16, N = 12;
    const std::vector<float> a_values = rampValues(M * K, 0.25f, -1.0f);
    const std::vector<float> b_values = rampValues(K * N, 0.125f, -0.5f);
    const std::vector<float> bias_values = rampValues(N, 0.5f, 1.0f);
    const Expression a = Expression::input("a", DataType::FP32, DataType::FP32);
    const Expression b = Expression::input("b", DataType::FP32, DataType::FP32);
    const Expression bias = Expression::input("bias", DataType::FP32, DataType::FP32);
    const Expression s = Expression::tensorRuntimeScalar("s", DataType::FP32, DataType::FP32);
    FusedEquation equation =
        FusedEquation::compile(Expression::outputs({{"y", Expression::matmul(a, b) * s + bias}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"a", makeGpuTensor({M, K}, a_values, stream)},
                                                {"b", makeGpuTensor({K, N}, b_values, stream)},
                                                {"bias", makeGpuTensor({N}, bias_values, stream)}},
                                               stream,
                                               {{"s", deviceFp32Scalar(-1.5f, stream)}});
    ASSERT_NO_THROW(plan.run());
    const std::vector<float> y = copyToCpuValues(plan.output("y"), stream);
    const std::vector<double> ab = hostMatmul(a_values, b_values, M, K, N);
    ASSERT_EQ(y.size(), M * N);
    for (size_t i = 0; i < M * N; ++i) {
        EXPECT_NEAR(y[i], -1.5 * ab[i] + bias_values[i % N], 1.0e-3) << "at " << i;
    }
}

// A host alpha joining a device beta is written to the device at each launch from a kernel argument. It used to be
// written into one pinned host buffer that a pending copy from the run before could still be reading: runs queued
// faster than the GPU drains them took a later run's alpha.
TEST(ExpressionReviewFixes, HostAlphaJoiningADeviceBetaIsTheValueOfItsOwnRun) {
    REQUIRE_CUDA_DEVICE_FOR_REVIEW_FIXES();
    Stream stream(0);
    constexpr size_t M = 256, K = 256, N = 256;
    const std::vector<float> a_values = rampValues(M * K, 0.0625f, -0.25f);
    const std::vector<float> b_values = rampValues(K * N, 0.0625f, -0.25f);
    const std::vector<float> c_values = rampValues(M * N, 1.0f, -5.0f);
    const Expression a = Expression::input("a", DataType::FP32, DataType::FP32);
    const Expression b = Expression::input("b", DataType::FP32, DataType::FP32);
    const Expression c = Expression::input("c", DataType::FP32, DataType::FP32);
    const Expression alpha = Expression::runtimeScalar("alpha", DataType::FP32, DataType::FP32);
    const Expression beta = Expression::tensorRuntimeScalar("beta", DataType::FP32, DataType::FP32);
    FusedEquation equation = FusedEquation::compile(
        Expression::outputs({{"y", Expression::gemm(a, b, c, alpha, beta, false, false, false, DataType::FP32, DataType::FP32)}})
            .physicalOutputs(),
        0);
    StampedExecutionPlan plan = equation.stamp({{"a", makeGpuTensor({M, K}, a_values, stream)},
                                                {"b", makeGpuTensor({K, N}, b_values, stream)},
                                                {"c", makeGpuTensor({M, N}, c_values, stream)}},
                                               stream,
                                               {{"beta", deviceFp32Scalar(0.5f, stream)}});

    constexpr int kRuns = 16;
    std::vector<Tensor> snapshots;
    for (int run = 0; run < kRuns; ++run) {
        plan.run({{"alpha", static_cast<float>(run + 1)}});
        snapshots.push_back(plan.output("y").clone());
        snapshots.back().copyFromAsync(plan.output("y"), stream);
    }
    const std::vector<double> ab = hostMatmul(a_values, b_values, M, K, N);
    for (int run = 0; run < kRuns; ++run) {
        const std::vector<float> y = copyToCpuValues(snapshots[run], stream);
        size_t wrong = 0;
        for (size_t i = 0; i < M * N; ++i) {
            const double expected = (run + 1) * ab[i] + 0.5 * c_values[i];
            wrong += std::abs(y[i] - expected) > 1.0e-2 * (1.0 + std::abs(expected)) ? 1 : 0;
        }
        EXPECT_EQ(wrong, 0u) << "run " << run << " (alpha " << run + 1 << ")";
    }
}

// A MATMUL is the unscaled product: alpha_fp, beta_fp and the alpha / beta references belong to GEMM. A stamped
// MATMUL launches with alpha 1 and beta 0, so a MATMUL carrying a scale would have it silently dropped; it is refused.
TEST(ExpressionReviewFixes, AMatmulCarriesNoScale) {
    const Expression a = Expression::input("a");
    const Expression s = Expression::input("s");
    ExpressionDefinition definition;
    definition.outputs = Expression::outputs({{"y", Expression::matmul(a, Expression::input("b")) + s}}).physicalOutputs();
    nlohmann::json json = definition.architectureJson();
    ASSERT_NO_THROW((void)ExpressionDefinition::deserialize(json));
    json.erase("content_hash");

    uint32_t s_node = UINT32_MAX;
    for (uint32_t i = 0; i < json.at("nodes").size(); ++i) {
        const nlohmann::json& node = json.at("nodes")[i];
        if (node.at("op").get<std::string>() == "input" && node.contains("input_slot") &&
            definition.outputs.expr->inputs.at(node.at("input_slot").get<uint32_t>()).name == "s") {
            s_node = i;
        }
    }
    ASSERT_NE(s_node, UINT32_MAX);
    const std::vector<std::pair<std::string, nlohmann::json>> mutations = {
        {"alpha_fp", 2.0}, {"beta_fp", 1.0}, {"alpha_node", s_node}, {"beta_node", s_node}};
    for (const auto& [field, value] : mutations) {
        nlohmann::json mutated = json;
        for (auto& node : mutated["nodes"]) {
            if (node.at("op").get<std::string>() == "matmul") {
                node[field] = value;
            }
        }
        expectDefinitionRefused(mutated, "sets '" + field + "'");
    }
    // GEMM keeps them.
    const PhysicalOutputs gemm =
        Expression::outputs({{"y", Expression::gemm(a, Expression::input("b"), Expression::input("c"), s * Expression(2.0), 0.5)}})
            .physicalOutputs();
    const ExprNode& root = gemm.expr->nodes.at(gemm.outputs.front().node_idx);
    EXPECT_EQ(root.op, ExprOp::GEMM);
    EXPECT_DOUBLE_EQ(root.alpha_fp, 2.0);
    EXPECT_NE(root.alpha_node, UINT32_MAX);
    EXPECT_DOUBLE_EQ(root.beta_fp, 0.5);
}

// ---------------------------------------------------------------------------------------------------------------------
// S2: the embedding epilogue computes in FP32 (W9); planning fuses only what the stage runs (T10)
// ---------------------------------------------------------------------------------------------------------------------

namespace {
// The planned stages of y, inputs resolved to the given dtypes (as FusedEquation plans them).
std::vector<PhysicalExecutionStage> plannedEmbeddingStages(const Expression& y, const std::unordered_map<std::string, DataType>& dtypes) {
    PhysicalOutputs outputs = Expression::outputs({{"y", y}}).physicalOutputs();
    std::vector<DataType> input_dtypes;
    for (const NamedInput& input : outputs.expr->inputs) {
        input_dtypes.push_back(dtypes.at(input.name));
    }
    resolveOutputsDTypesInPlace(outputs, input_dtypes);
    return planStagesForTest(outputs);
}

// Whether the plan runs y's epilogue inside its embedding stage.
bool embeddingEpilogueIsFused(const std::vector<PhysicalExecutionStage>& stages) {
    for (const PhysicalExecutionStage& stage : stages) {
        if (stage.kind == PhysicalExecutionStage::Kind::EmbeddingLookup) {
            return stage.expr.nodes.at(stage.expr.output_node).op != ExprOp::EMBEDDING_LOOKUP;
        }
    }
    ADD_FAILURE() << "No embedding stage was planned.";
    return false;
}
}  // namespace

TEST(ExpressionReviewFixes, EmbeddingRootFusionPlansOnlyWhatItsStageRuns) {
    const Expression indices = Expression::input("i");
    const Expression table = Expression::input("w");
    const Expression lookup = Expression::embeddingLookup(indices, table);
    const Expression x = Expression::input("x");

    // Same-dtype inputs, broadcast or not (their dims are the stamp's): fused.
    EXPECT_TRUE(embeddingEpilogueIsFused(
        plannedEmbeddingStages(lookup * x + Expression(1.0), {{"i", DataType::UINT32}, {"w", DataType::BF16}, {"x", DataType::BF16}})));
    // A constant epilogue in the table's dtype: fused (the FP32-arithmetic test below relies on it).
    EXPECT_TRUE(embeddingEpilogueIsFused(plannedEmbeddingStages((lookup + Expression(2048.0)) - Expression(2048.0),
                                                                {{"i", DataType::UINT32}, {"w", DataType::FP16}})));
    // An input that promotes the result past the table's dtype: the stage writes the table's dtype, so not fused (it
    // used to plan fused and throw at compile).
    EXPECT_FALSE(embeddingEpilogueIsFused(
        plannedEmbeddingStages(lookup + x, {{"i", DataType::UINT32}, {"w", DataType::BF16}, {"x", DataType::FP32}})));
    // Computed indices: the fused stage binds the indices as an input, so not fused (it used to throw while building).
    const Expression computed = Expression::embeddingLookup(indices - Expression::input("j"), table);
    EXPECT_FALSE(embeddingEpilogueIsFused(
        plannedEmbeddingStages(computed * Expression(2.0), {{"i", DataType::UINT32}, {"j", DataType::UINT32}, {"w", DataType::FP32}})));
    // The epilogue reading the table itself: not fused.
    EXPECT_FALSE(embeddingEpilogueIsFused(
        plannedEmbeddingStages(lookup + table, {{"i", DataType::UINT32}, {"w", DataType::FP32}})));
}

namespace {
Tensor makeGpuTensorOfDType(const std::vector<uint64_t>& dims, const std::vector<float>& values, DataType dtype, Stream& stream) {
    Tensor fp32 = makeGpuTensor(dims, values, stream);
    if (dtype == DataType::FP32) {
        return fp32;
    }
    Tensor typed(gpuPlacement, TensorDescriptor(dtype, dims));
    typed.copyFromAsync(fp32, stream);
    stream.synchronize();
    return typed;
}

std::vector<float> copyToCpuFloatValues(const Tensor& gpu, Stream& stream) {
    Tensor fp32(gpuPlacement, TensorDescriptor(DataType::FP32, gpu.getDimensions()));
    fp32.copyFromAsync(gpu, stream);
    return copyToCpuValues(fp32, stream);
}

Tensor makeGpuUint32(const std::vector<uint64_t>& dims, const std::vector<uint32_t>& values, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(DataType::UINT32, dims));
    std::copy(values.begin(), values.end(), cpu.getMemPtr<uint32_t>());
    Tensor gpu(gpuPlacement, TensorDescriptor(DataType::UINT32, dims));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

// The value a dtype stores for x (round to nearest even, through a device round trip).
std::vector<float> roundedThrough(const std::vector<float>& values, DataType dtype, Stream& stream) {
    return copyToCpuFloatValues(makeGpuTensorOfDType({values.size()}, values, dtype, stream), stream);
}
}  // namespace

// A row width that is not a whole number of warp chunks (100) with an epilogue input broadcast along the batch: it used
// to be planned fused and then refused when stamped ("requires an exact generated embedding row width").
TEST(ExpressionReviewFixes, FusedEmbeddingEpilogueTakesAnyWidthAndBroadcastInputs) {
    REQUIRE_CUDA_DEVICE_FOR_REVIEW_FIXES();
    Stream stream(0);
    constexpr uint64_t V = 10, D = 100, B = 2, S = 4;
    const std::vector<float> table = roundedThrough(rampValues(V * D, 0.25f, -1.0f), DataType::BF16, stream);
    const std::vector<float> positions = roundedThrough(rampValues(S * D, 0.125f, 0.5f), DataType::BF16, stream);
    const std::vector<uint32_t> ids = {3, 0, 9, 4, 4, 7, 1, 2};
    const Expression lookup = Expression::embeddingLookup(Expression::input("i"), Expression::input("w"));
    const Outputs outputs = Expression::outputs({{"y", (lookup + Expression::input("p")) * Expression(0.5)}});
    ASSERT_TRUE(embeddingEpilogueIsFused(
        plannedEmbeddingStages((lookup + Expression::input("p")) * Expression(0.5),
                               {{"i", DataType::UINT32}, {"w", DataType::BF16}, {"p", DataType::BF16}})));

    FusedEquation equation = FusedEquation::compile(outputs.physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"i", makeGpuUint32({B, S}, ids, stream)},
                                                {"w", makeGpuTensorOfDType({V, D}, table, DataType::BF16, stream)},
                                                {"p", makeGpuTensorOfDType({S, D}, positions, DataType::BF16, stream)}},
                                               stream);
    plan.run();
    const std::vector<float> y = copyToCpuFloatValues(plan.output("y"), stream);
    ASSERT_EQ(y.size(), B * S * D);
    std::vector<float> expected(B * S * D);
    for (uint64_t t = 0; t < B * S; ++t) {
        for (uint64_t d = 0; d < D; ++d) {
            expected[t * D + d] = (table[ids[t] * D + d] + positions[(t % S) * D + d]) * 0.5f;
        }
    }
    EXPECT_EQ(y, roundedThrough(expected, DataType::BF16, stream));
}

// An epilogue input with an axis the lookup repeats along: the output is larger than the lookup.
TEST(ExpressionReviewFixes, FusedEmbeddingEpilogueOutputMayBeLargerThanTheLookup) {
    REQUIRE_CUDA_DEVICE_FOR_REVIEW_FIXES();
    Stream stream(0);
    constexpr uint64_t V = 5, D = 64, R = 3, T = 4;
    const std::vector<float> table = rampValues(V * D, 0.5f, -2.0f);
    const std::vector<float> x_values = rampValues(R * T * D, 0.25f, 1.0f);
    const std::vector<uint32_t> ids = {4, 0, 2, 2};
    const Expression lookup = Expression::embeddingLookup(Expression::input("i"), Expression::input("w"));
    ASSERT_TRUE(embeddingEpilogueIsFused(
        plannedEmbeddingStages(lookup - Expression::input("x"), {{"i", DataType::UINT32}, {"w", DataType::FP32}, {"x", DataType::FP32}})));
    const std::vector<float> y = runOutput(Expression::outputs({{"y", lookup - Expression::input("x")}}),
                                           {{"i", makeGpuUint32({T}, ids, stream)},
                                            {"w", makeGpuTensor({V, D}, table, stream)},
                                            {"x", makeGpuTensor({R, T, D}, x_values, stream)}},
                                           "y",
                                           stream);
    ASSERT_EQ(y.size(), R * T * D);
    for (uint64_t r = 0; r < R; ++r) {
        for (uint64_t t = 0; t < T; ++t) {
            for (uint64_t d = 0; d < D; ++d) {
                const uint64_t i = (r * T + t) * D + d;
                EXPECT_EQ(y[i], table[ids[t] * D + d] - x_values[i]) << i;
            }
        }
    }
}

// W9: the epilogue computes in FP32 and rounds once. In FP16 arithmetic (v + 2048) - 2048 is a multiple of 2 for these
// values (0 for most); in FP32 it is v.
TEST(ExpressionReviewFixes, FusedEmbeddingEpilogueComputesInFp32) {
    REQUIRE_CUDA_DEVICE_FOR_REVIEW_FIXES();
    Stream stream(0);
    // Values whose FP16 form is a multiple of 2^-12, so v + 2048 is exact in FP32 (FP32's step at 2048).
    const std::vector<float> table = roundedThrough({0.3f, -0.7f, 0.125f, 1.1f, -0.375f, 0.9f}, DataType::FP16, stream);  // 3 x 2
    const std::vector<uint32_t> ids = {2, 0, 1};
    const Expression lookup = Expression::embeddingLookup(Expression::input("i"), Expression::input("w"));
    const Outputs outputs = Expression::outputs({{"y", (lookup + Expression(2048.0)) - Expression(2048.0)}});
    FusedEquation equation = FusedEquation::compile(outputs.physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp(
        {{"i", makeGpuUint32({3}, ids, stream)}, {"w", makeGpuTensorOfDType({3, 2}, table, DataType::FP16, stream)}}, stream);
    plan.run();
    const std::vector<float> y = copyToCpuFloatValues(plan.output("y"), stream);
    ASSERT_EQ(y.size(), 6u);
    for (size_t t = 0; t < ids.size(); ++t) {
        EXPECT_EQ(y[2 * t], table[2 * ids[t]]) << t;
        EXPECT_EQ(y[2 * t + 1], table[2 * ids[t] + 1]) << t;
    }
}

// Each kernel family carries the epilogue for an output larger than the lookup (an input repeats it along a leading
// axis): tiny (width 20), exact (64) and row packets (100) each map output rows back to lookup rows; a width-1 table
// broadcast along the last axis runs one thread an element.
TEST(ExpressionReviewFixes, FusedEmbeddingEpilogueRunsInEachRowKernel) {
    REQUIRE_CUDA_DEVICE_FOR_REVIEW_FIXES();
    Stream stream(0);
    constexpr uint64_t V = 7, R = 3, T = 5;
    const std::vector<uint32_t> ids = {6, 0, 3, 3, 1};
    struct Case {
        uint64_t width;
        uint64_t x_width;
        const char* path_prefix;
    };
    for (const Case& k : {Case{20, 20, "tiny_g"}, Case{64, 64, "exact_e"}, Case{100, 100, "row_packets_epilogue_p"},
                          Case{1, 8, "elementwise_epilogue"}}) {
        const std::vector<float> table = rampValues(V * k.width, 0.5f, -1.5f);
        const std::vector<float> x_values = rampValues(R * T * k.x_width, 0.25f, 0.75f);
        const Expression lookup = Expression::embeddingLookup(Expression::input("i"), Expression::input("w"));
        const Outputs outputs = Expression::outputs({{"y", lookup * Expression::input("x") + Expression(1.0)}});
        FusedEquation equation = FusedEquation::compile(outputs.physicalOutputs(), 0);
        StampedExecutionPlan plan = equation.stamp({{"i", makeGpuUint32({T}, ids, stream)},
                                                    {"w", makeGpuTensor({V, k.width}, table, stream)},
                                                    {"x", makeGpuTensor({R, T, k.x_width}, x_values, stream)}},
                                                   stream);
        const std::vector<EmbeddingForwardLaunchReport> reports = plan.embeddingLookupLaunchReportsForDiagnostics();
        ASSERT_EQ(reports.size(), 1u) << k.width;
        EXPECT_EQ(reports.front().path.rfind(k.path_prefix, 0), 0u) << k.width << ": " << reports.front().path;
        plan.run();
        const std::vector<float> y = copyToCpuValues(plan.output("y"), stream);
        ASSERT_EQ(y.size(), R * T * k.x_width) << k.width;
        for (uint64_t r = 0; r < R; ++r) {
            for (uint64_t t = 0; t < T; ++t) {
                for (uint64_t d = 0; d < k.x_width; ++d) {
                    const uint64_t i = (r * T + t) * k.x_width + d;
                    const float v = table[ids[t] * k.width + (k.width == 1 ? 0 : d)];
                    const float expected = v * x_values[i] + 1.0f;  // the kernel may fuse the multiply-add
                    EXPECT_NEAR(y[i], expected, 1.0e-6f * (1.0f + std::abs(expected))) << k.width << " at " << i;
                }
            }
        }
    }
}

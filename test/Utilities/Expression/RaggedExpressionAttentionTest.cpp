#include "test/Utilities/Expression/AutoDiffTestSupport.h"
#include "test/Utilities/Expression/PlanningTestSupport.h"
#include "test/Utilities/TensorOperations/CopyConvertingAcrossPlacements.h"

#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/RaggedExpression.h"

#include "cuda_fp16.h"
#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

// RaggedExpression::scaledDotProductAttention: the plan it builds (each side's partition and per-row maximum, a dense
// side with none), what it rejects, and its results against a reference and against dense attention.

namespace {

#define REQUIRE_CUDA_DEVICE()                                                                          \
    do {                                                                                                \
        int cuda_device_count_for_test = 0;                                                             \
        if (cudaGetDeviceCount(&cuda_device_count_for_test) != cudaSuccess || cuda_device_count_for_test <= 0) { \
            GTEST_SKIP() << "Ragged attention needs a CUDA device.";                                    \
        }                                                                                               \
    } while (false)

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

RaggedTensorDescriptor attentionDescriptor(uint64_t batch,
                                           uint64_t capacity,
                                           uint64_t heads,
                                           uint64_t head_dim,
                                           std::optional<uint64_t> max_per_row = std::nullopt) {
    if (max_per_row.has_value()) {
        return RaggedTensorDescriptor(DataType::FP16, {heads, head_dim}, batch, capacity, max_per_row.value(), DataType::UINT32);
    }
    return RaggedTensorDescriptor(DataType::FP16, {heads, head_dim}, batch, capacity, DataType::UINT32);
}

// k and v on one partition object, as attention requires.
struct KeyValue {
    RaggedExpression k;
    RaggedExpression v;
};
KeyValue raggedKeyValue(const std::string& offsets_name, const RaggedTensorDescriptor& descriptor) {
    RaggedExpression k = RaggedExpression::input("k", offsets_name, descriptor);
    RaggedExpression v = k.withValues(Expression::input("v", std::nullopt, DataType::FP16), descriptor);
    return {k, v};
}

AttentionOptions fp16Options(uint64_t head_dim) {
    AttentionOptions options;
    options.attention_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)));
    options.compute_dtype = DataType::FP32;
    options.output_dtype = DataType::FP16;
    return options;
}

const ExprNode& onlyAttentionNode(const PhysicalOutputs& outputs) {
    const ExprNode* found = nullptr;
    for (const ExprNode& node : outputs.expr->nodes) {
        if (node.op == ExprOp::ATTENTION) {
            EXPECT_EQ(found, nullptr) << "expected one ATTENTION node";
            found = &node;
        }
    }
    if (found == nullptr) {
        throw std::runtime_error("no ATTENTION node");
    }
    return *found;
}

std::string inputNameOf(const PhysicalOutputs& outputs, uint32_t node_idx) {
    const ExprNode& node = outputs.expr->nodes.at(node_idx);
    EXPECT_EQ(node.op, ExprOp::INPUT);
    for (const NamedInput& input : outputs.expr->inputs) {
        if (input.slot == node.input_slot) {
            return input.name;
        }
    }
    return "";
}

// The plan's stages, with input dtypes resolved: UINT32 partitions (inputs named *offsets) and FP16 values.
std::vector<PhysicalExecutionStage> planStages(PhysicalOutputs outputs) {
    std::vector<DataType> input_dtypes(outputs.expr->inputs.size(), DataType::FP16);
    for (const NamedInput& input : outputs.expr->inputs) {
        if (input.name.ends_with("offsets")) {
            input_dtypes.at(input.slot) = DataType::UINT32;
        }
    }
    resolveOutputsDTypesInPlace(outputs, input_dtypes);
    return planStagesForTest(outputs);
}
std::vector<PhysicalExecutionStage> planStages(const Expression& y) {
    return planStages(Expression::outputs({{"y", y}}).physicalOutputs());
}

// ---- GPU helpers and a reference.

float roundToHalf(float value) { return __half2float(__float2half(value)); }

std::vector<float> patternValues(size_t count, float seed) {
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) {
        values[i] = roundToHalf(0.5F * std::sin(seed + 0.37F * static_cast<float>(i)));
    }
    return values;
}

Tensor gpuHalf(const std::vector<uint64_t>& dims, const std::vector<float>& values, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(DataType::FP16, dims));
    if (cpu.getTotalNumElements() != values.size()) {
        throw std::runtime_error("gpuHalf value count mismatch.");
    }
    auto* ptr = cpu.getMemPtr<__half>();
    for (size_t i = 0; i < values.size(); ++i) {
        ptr[i] = __float2half(values[i]);
    }
    Tensor gpu(gpuPlacement, TensorDescriptor(DataType::FP16, dims));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

// Device offsets with their host partition published.
Tensor gpuOffsets(const std::vector<uint64_t>& offsets, uint64_t capacity, Stream& stream) {
    const uint64_t batch = offsets.size() - 1;
    Tensor cpu(cpuPlacement, TensorDescriptor(DataType::UINT32, {offsets.size()}));
    for (size_t i = 0; i < offsets.size(); ++i) {
        cpu.getMemPtr<uint32_t>()[i] = static_cast<uint32_t>(offsets[i]);
    }
    Tensor gpu(gpuPlacement, TensorDescriptor(DataType::UINT32, {offsets.size()}));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    RowPartitionRuntime(gpu, RowPartitionDescriptor(batch, capacity, DataType::UINT32)).setHostOffsets(offsets);
    return gpu;
}

std::vector<float> toFloats(const Tensor& gpu, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(DataType::FP32, gpu.getDimensions()));
    copyConvertingAcrossPlacements(cpu, gpu, stream);
    const float* ptr = cpu.getMemPtr<float>();
    return std::vector<float>(ptr, ptr + cpu.getTotalNumElements());
}

std::vector<uint64_t> uniformOffsets(uint64_t batch, uint64_t length) {
    std::vector<uint64_t> offsets(batch + 1);
    for (uint64_t b = 0; b <= batch; ++b) {
        offsets[b] = b * length;
    }
    return offsets;
}

// Token-major attention by row, no mask: row b's queries (tokens q_offsets[b] ... q_offsets[b + 1]) attend to its keys
// and values (kv_offsets[b] ...). q [Tq, Hq, D], k [Tkv, Hkv, D], v [Tkv, Hkv, Dv]; the result is [Tq, Hq, Dv], zero
// past the active queries. A dense [B, S, H, D] side is token-major with offsets 0, S, 2S, ...
std::vector<float> referenceAttention(const std::vector<float>& q,
                                      const std::vector<float>& k,
                                      const std::vector<float>& v,
                                      const std::vector<uint64_t>& q_offsets,
                                      const std::vector<uint64_t>& kv_offsets,
                                      uint64_t q_capacity,
                                      uint64_t q_heads,
                                      uint64_t kv_heads,
                                      uint64_t head_dim,
                                      uint64_t value_dim) {
    std::vector<float> out(q_capacity * q_heads * value_dim, 0.0F);
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    for (size_t b = 0; b + 1 < q_offsets.size(); ++b) {
        for (uint64_t t = q_offsets[b]; t < q_offsets[b + 1]; ++t) {
            for (uint64_t h = 0; h < q_heads; ++h) {
                const uint64_t kh = h / (q_heads / kv_heads);
                std::vector<double> scores;
                double max_score = -1.0e300;
                for (uint64_t j = kv_offsets[b]; j < kv_offsets[b + 1]; ++j) {
                    double dot = 0.0;
                    for (uint64_t d = 0; d < head_dim; ++d) {
                        dot += static_cast<double>(q[(t * q_heads + h) * head_dim + d]) * k[(j * kv_heads + kh) * head_dim + d];
                    }
                    scores.push_back(dot * scale);
                    max_score = std::max(max_score, scores.back());
                }
                double total = 0.0;
                for (double& score : scores) {
                    score = std::exp(score - max_score);
                    total += score;
                }
                for (uint64_t d = 0; d < value_dim; ++d) {
                    double acc = 0.0;
                    for (uint64_t j = kv_offsets[b]; j < kv_offsets[b + 1]; ++j) {
                        acc += scores[j - kv_offsets[b]] / total * v[(j * kv_heads + kh) * value_dim + d];
                    }
                    out[(t * q_heads + h) * value_dim + d] = static_cast<float>(acc);
                }
            }
        }
    }
    return out;
}

// Compare the first `active_tokens` tokens (each `token_width` values); what lies past them is undefined.
void expectActiveTokensNear(const std::vector<float>& actual,
                            const std::vector<float>& expected,
                            uint64_t active_tokens,
                            uint64_t token_width,
                            float tolerance) {
    ASSERT_GE(actual.size(), active_tokens * token_width);
    ASSERT_GE(expected.size(), active_tokens * token_width);
    for (uint64_t i = 0; i < active_tokens * token_width; ++i) {
        EXPECT_NEAR(actual[i], expected[i], tolerance) << "token " << i / token_width << " element " << i % token_width;
    }
}

Tensor runForward(const Expression& y, const std::unordered_map<std::string, Tensor>& inputs, Stream& stream) {
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp(inputs, stream);
    plan.run();
    stream.synchronize();
    return plan.output("y");
}

std::unordered_map<std::string, std::vector<float>> runGradients(const Expression& y,
                                                                 const std::vector<std::string>& wrt,
                                                                 const std::unordered_map<std::string, Tensor>& inputs,
                                                                 Stream& stream) {
    FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
    FusedEquation backward = forward.compileBackward(wrt, "dy");
    auto [forward_plan, backward_plan] = backward.stampForwardBackwardPair(inputs, stream);
    forward_plan.run();
    backward_plan.run();
    stream.synchronize();
    std::unordered_map<std::string, std::vector<float>> gradients;
    for (const std::string& name : wrt) {
        gradients[name] = toFloats(backward_plan.output(name + "_grad"), stream);
    }
    return gradients;
}

}  // namespace

// ---- The plan.

TEST(RaggedExpressionAttention, SelfAttentionReadsOnePartitionWithItsPerRowMaximum) {
    const RaggedTensorDescriptor descriptor = attentionDescriptor(3, 12, 2, 8, 5);
    const RaggedExpression q = RaggedExpression::input("q", "offsets", descriptor);
    const RaggedExpression k = q.withValues(Expression::input("k", std::nullopt, DataType::FP16), descriptor);
    const RaggedExpression v = q.withValues(Expression::input("v", std::nullopt, DataType::FP16), descriptor);

    const RaggedExpression y = RaggedExpression::scaledDotProductAttention(q, k, v, fp16Options(8));
    EXPECT_EQ(y.getDescriptor().getRowPartition(), descriptor.getRowPartition());
    EXPECT_EQ(y.getValuesDimensions(), (std::vector<uint64_t>{12, 2, 8}));
    EXPECT_EQ(y.getValuesDataType(), DataType::FP16);

    const PhysicalOutputs outputs = Expression::outputs({{"y", y.getValues()}}).physicalOutputs();
    const ExprNode& attention = onlyAttentionNode(outputs);
    EXPECT_TRUE(attention.attention->use_ragged_offsets);
    EXPECT_EQ(inputNameOf(outputs, attention.attention_ragged_offset_q_node), "offsets");
    EXPECT_EQ(inputNameOf(outputs, attention.attention_ragged_offset_kv_node), "offsets");
    EXPECT_EQ(attention.attention->ragged_query_max_sequence_length, 5u);
    EXPECT_EQ(attention.attention->ragged_kv_max_sequence_length, 5u);
    EXPECT_EQ(attention.attention->q_layout, AttentionTensorLayout::BSHD);
    EXPECT_EQ(attention.attention->o_layout, AttentionTensorLayout::BSHD);
}

TEST(RaggedExpressionAttention, CrossAttentionReadsEachSidesPartition) {
    // q gives its per-row maximum; kv gives none, so its capacity stands in.
    const RaggedExpression q = RaggedExpression::input("q", "q_offsets", attentionDescriptor(2, 6, 4, 8, 4));
    const KeyValue kv = raggedKeyValue("kv_offsets", attentionDescriptor(2, 9, 2, 8));

    const RaggedExpression y = RaggedExpression::scaledDotProductAttention(q, kv.k, kv.v, fp16Options(8));
    EXPECT_EQ(y.getValuesDimensions(), (std::vector<uint64_t>{6, 4, 8}));

    const PhysicalOutputs outputs = Expression::outputs({{"y", y.getValues()}}).physicalOutputs();
    const ExprNode& attention = onlyAttentionNode(outputs);
    EXPECT_EQ(inputNameOf(outputs, attention.attention_ragged_offset_q_node), "q_offsets");
    EXPECT_EQ(inputNameOf(outputs, attention.attention_ragged_offset_kv_node), "kv_offsets");
    EXPECT_EQ(attention.attention->ragged_query_max_sequence_length, 4u);
    EXPECT_EQ(attention.attention->ragged_kv_max_sequence_length, 9u);
}

TEST(RaggedExpressionAttention, ADenseSideHasNoPartitionAndNoMaximum) {
    const RaggedExpression q = RaggedExpression::input("q", "q_offsets", attentionDescriptor(2, 6, 2, 8, 4));
    const Expression dense_k = Expression::input("k", std::nullopt, DataType::FP16);
    const Expression dense_v = Expression::input("v", std::nullopt, DataType::FP16);
    const RaggedExpression ragged_query = RaggedExpression::scaledDotProductAttention(q, dense_k, dense_v, 16, fp16Options(8));
    EXPECT_EQ(ragged_query.getValuesDimensions(), (std::vector<uint64_t>{6, 2, 16}));
    {
        const PhysicalOutputs outputs = Expression::outputs({{"y", ragged_query.getValues()}}).physicalOutputs();
        const ExprNode& attention = onlyAttentionNode(outputs);
        EXPECT_EQ(inputNameOf(outputs, attention.attention_ragged_offset_q_node), "q_offsets");
        EXPECT_EQ(attention.attention_ragged_offset_kv_node, UINT32_MAX);
        EXPECT_EQ(attention.attention->ragged_query_max_sequence_length, 4u);
        EXPECT_EQ(attention.attention->ragged_kv_max_sequence_length, 0u);
    }

    const KeyValue kv = raggedKeyValue("kv_offsets", attentionDescriptor(2, 9, 2, 8, 7));
    const Expression dense_query = RaggedExpression::scaledDotProductAttention(
        Expression::input("q", std::nullopt, DataType::FP16), kv.k, kv.v, fp16Options(8));
    {
        const PhysicalOutputs outputs = Expression::outputs({{"y", dense_query}}).physicalOutputs();
        const ExprNode& attention = onlyAttentionNode(outputs);
        EXPECT_EQ(attention.attention_ragged_offset_q_node, UINT32_MAX);
        EXPECT_EQ(inputNameOf(outputs, attention.attention_ragged_offset_kv_node), "kv_offsets");
        EXPECT_EQ(attention.attention->ragged_query_max_sequence_length, 0u);
        EXPECT_EQ(attention.attention->ragged_kv_max_sequence_length, 7u);
    }
}

TEST(RaggedExpressionAttention, RejectsOperandsThatDoNotFit) {
    const RaggedTensorDescriptor descriptor = attentionDescriptor(2, 6, 2, 8, 4);
    const RaggedExpression q = RaggedExpression::input("q", "q_offsets", descriptor);
    const KeyValue kv = raggedKeyValue("kv_offsets", descriptor);

    // k and v on different partition objects.
    const RaggedExpression other_v = RaggedExpression::input("v2", "other_offsets", descriptor);
    EXPECT_THROW((void)RaggedExpression::scaledDotProductAttention(q, kv.k, other_v, fp16Options(8)), std::invalid_argument);

    // The partitions give the maxima and lengths, not the options.
    AttentionOptions with_maximum = fp16Options(8);
    with_maximum.ragged_query_max_sequence_length = 4;
    EXPECT_THROW((void)RaggedExpression::scaledDotProductAttention(q, kv.k, kv.v, with_maximum), std::invalid_argument);
    AttentionOptions with_padding = fp16Options(8);
    with_padding.use_padding_mask = true;
    EXPECT_THROW((void)RaggedExpression::scaledDotProductAttention(q, kv.k, kv.v, with_padding), std::invalid_argument);

    // Heads: q's must be a multiple of k's.
    const RaggedExpression three_heads = RaggedExpression::input("q3", "q_offsets", attentionDescriptor(2, 6, 3, 8, 4));
    EXPECT_THROW((void)RaggedExpression::scaledDotProductAttention(three_heads, kv.k, kv.v, fp16Options(8)), std::invalid_argument);

    // Values must be [T, H, D].
    const RaggedExpression flat = RaggedExpression::input(
        "flat", "q_offsets", RaggedTensorDescriptor(DataType::FP16, {16}, 2, 6, 4, DataType::UINT32));
    EXPECT_THROW((void)RaggedExpression::scaledDotProductAttention(flat, kv.k, kv.v, fp16Options(8)), std::invalid_argument);

    // Different batch sizes.
    const KeyValue three_rows = raggedKeyValue("kv3_offsets", attentionDescriptor(3, 6, 2, 8, 4));
    EXPECT_THROW((void)RaggedExpression::scaledDotProductAttention(q, three_rows.k, three_rows.v, fp16Options(8)),
                 std::invalid_argument);

    EXPECT_THROW((void)RaggedExpression::scaledDotProductAttention(
                     q, Expression::input("k"), Expression::input("v"), 0, fp16Options(8)),
                 std::invalid_argument);
}

TEST(RaggedExpressionAttention, OneStageReadsTheOperandsAndAliasesTheResult) {
    // Markers over inputs are read through, and the result's marker is the attention's output: one stage.
    const RaggedExpression q = RaggedExpression::input("q", "q_offsets", attentionDescriptor(2, 6, 2, 8, 4));
    const KeyValue kv = raggedKeyValue("kv_offsets", attentionDescriptor(2, 9, 2, 8, 5));
    const RaggedExpression y = RaggedExpression::scaledDotProductAttention(q, kv.k, kv.v, fp16Options(8));

    const std::vector<PhysicalExecutionStage> stages = planStages(y.getValues());
    ASSERT_EQ(stages.size(), 1u);
    EXPECT_EQ(stages.front().kind, PhysicalExecutionStage::Kind::Attention);
}

TEST(RaggedExpressionAttention, OperandsMadeByRopeTrain) {
    // A layer's q and k are RoPE'd projections. Attention takes the operands' values unmarked, so no stage has an extent
    // marker beside the RoPE, which a fused kernel can't run, and their gradients reach the RoPE backward unmarked.
    RotaryPositionEmbeddingOptions rope;
    rope.sequence_axis = 0;
    rope.head_dim_axis = 2;
    rope.compute_dtype = DataType::FP32;
    rope.output_dtype = DataType::FP16;
    const auto roped = [&](const char* name) {
        return Expression::input(name, std::nullopt, DataType::FP16)
            .rotaryPositionEmbeddingWithPositionIds(Expression::input(std::string(name) + "_positions", std::nullopt, DataType::FP32),
                                                    rope);
    };
    const Expression q_offsets = Expression::input("q_offsets", std::nullopt, DataType::UINT32);
    const Expression kv_offsets = Expression::input("kv_offsets", std::nullopt, DataType::UINT32);
    const RaggedTensorDescriptor descriptor = attentionDescriptor(2, 8, 2, 8, 4);
    const RaggedExpression q(roped("q"), q_offsets, descriptor);
    const RaggedExpression k(roped("k"), kv_offsets, descriptor);
    const RaggedExpression v(Expression::input("v", std::nullopt, DataType::FP16), kv_offsets, descriptor);
    const RaggedExpression y = RaggedExpression::scaledDotProductAttention(q, k, v, fp16Options(8));

    const auto expectNoMarkerBesideIndexAwareWork = [](const std::vector<PhysicalExecutionStage>& stages) {
        for (const PhysicalExecutionStage& stage : stages) {
            bool marker = false;
            for (const ExprNode& node : stage.expr.nodes) {
                marker |= node.op == ExprOp::RAGGED_VALUEWISE_EXTENT;
            }
            EXPECT_FALSE(marker && expressionNeedsOutputCoordinates(stage.expr));
        }
    };
    const PhysicalOutputs forward = Expression::outputs({{"y", y.getValues()}}).physicalOutputs();
    expectNoMarkerBesideIndexAwareWork(planStages(forward));
    const BackwardBuildResult backward =
        buildBackwardOutputsWithForwardValueRequirements(forward, {"q", "k", "v"}, std::string("dy"));
    expectNoMarkerBesideIndexAwareWork(planStages(backward.outputs));
}

TEST(RaggedExpressionAttention, ScoreBiasAndDropoutAreExtraOperands) {
    const RaggedExpression q = RaggedExpression::input("q", "q_offsets", attentionDescriptor(2, 6, 2, 8, 4));
    const KeyValue kv = raggedKeyValue("kv_offsets", attentionDescriptor(2, 9, 2, 8, 5));
    AttentionExtraOperands extra;
    extra.score_bias = Expression::input("bias", std::nullopt, DataType::FP32);
    extra.dropout_seed = Expression::tensorRuntimeScalar("seed", DataType::INT64, DataType::INT64);
    extra.dropout_offset = Expression::tensorRuntimeScalar("offset", DataType::INT64, DataType::INT64);
    AttentionOptions options = fp16Options(8);
    options.dropout_probability = 0.1F;
    const RaggedExpression y = RaggedExpression::scaledDotProductAttention(q, kv.k, kv.v, options, extra);
    const PhysicalOutputs outputs = Expression::outputs({{"y", y.getValues()}}).physicalOutputs();
    const ExprNode& attention = onlyAttentionNode(outputs);
    EXPECT_TRUE(attention.attention->use_bias);
    EXPECT_TRUE(attention.attention->use_ragged_offsets);
    EXPECT_EQ(inputNameOf(outputs, attention.alpha_node), "bias");

    AttentionExtraOperands seed_only;
    seed_only.dropout_seed = extra.dropout_seed;
    EXPECT_THROW((void)RaggedExpression::scaledDotProductAttention(q, kv.k, kv.v, options, seed_only), std::invalid_argument);
}

// Attention reads its dropout seed and offset from the caller's buffers itself: the forward and the backward are one
// stage each, with no kernel copying the seed or the offset into a tensor nothing reads (plan audit, 2258).
TEST(RaggedExpressionAttention, TheDropoutSeedAndOffsetAreReadWhereTheyAre) {
    const RaggedExpression q = RaggedExpression::input("q", "q_offsets", attentionDescriptor(2, 6, 2, 8, 4));
    const KeyValue kv = raggedKeyValue("kv_offsets", attentionDescriptor(2, 9, 2, 8, 5));
    AttentionExtraOperands extra;
    extra.dropout_seed = Expression::tensorRuntimeScalar("seed", DataType::INT64, DataType::INT64);
    extra.dropout_offset = Expression::tensorRuntimeScalar("offset", DataType::INT64, DataType::INT64);
    AttentionOptions options = fp16Options(8);
    options.dropout_probability = 0.1F;
    const RaggedExpression y = RaggedExpression::scaledDotProductAttention(q, kv.k, kv.v, options, extra);
    const PhysicalOutputs forward = Expression::outputs({{"y", y.getValues()}}).physicalOutputs();

    const auto stagesOf = [](PhysicalOutputs outputs) {
        std::vector<DataType> input_dtypes(outputs.expr->inputs.size(), DataType::FP16);
        for (const NamedInput& input : outputs.expr->inputs) {
            if (input.name.ends_with("offsets"))
                input_dtypes.at(input.slot) = DataType::UINT32;
            if (input.name == "seed" || input.name == "offset")
                input_dtypes.at(input.slot) = DataType::INT64;
        }
        resolveOutputsDTypesInPlace(outputs, input_dtypes);
        return planStagesForTest(outputs);
    };
    const std::vector<PhysicalExecutionStage> forward_stages = stagesOf(forward);
    ASSERT_EQ(forward_stages.size(), 1u);
    EXPECT_EQ(forward_stages.front().kind, PhysicalExecutionStage::Kind::Attention);

    const PhysicalOutputs backward = buildSelfContainedBackwardOutputs(forward, {"q", "k", "v"}, "dy");
    for (const PhysicalExecutionStage& stage : stagesOf(backward)) {
        EXPECT_NE(stage.kind, PhysicalExecutionStage::Kind::FusedKernel) << "a kernel copies the seed or the offset";
    }
}

TEST(RaggedExpressionAttention, TheBackwardIsOneStageOnTheSamePartitions) {
    // The gradients' markers are the backward's outputs too, and a dense side's backward has no partition either.
    const RaggedExpression q = RaggedExpression::input("q", "q_offsets", attentionDescriptor(2, 6, 2, 8, 4));
    const KeyValue kv = raggedKeyValue("kv_offsets", attentionDescriptor(2, 9, 2, 8, 5));
    const RaggedExpression cross = RaggedExpression::scaledDotProductAttention(q, kv.k, kv.v, fp16Options(8));
    const RaggedExpression mixed = RaggedExpression::scaledDotProductAttention(
        q, Expression::input("k", std::nullopt, DataType::FP16), Expression::input("v", std::nullopt, DataType::FP16), 8,
        fp16Options(8));

    for (const bool kv_ragged : {true, false}) {
        const RaggedExpression& y = kv_ragged ? cross : mixed;
        const PhysicalOutputs backward = buildSelfContainedBackwardOutputs(
            Expression::outputs({{"y", y.getValues()}}).physicalOutputs(), {"q", "k", "v"}, "dy");
        bool saw_backward = false;
        for (const ExprNode& node : backward.expr->nodes) {
            if (node.op == ExprOp::ATTENTION_BACKWARD_K) {
                saw_backward = true;
                EXPECT_NE(node.attention_ragged_offset_q_node, UINT32_MAX);
                EXPECT_EQ(node.attention_ragged_offset_kv_node != UINT32_MAX, kv_ragged);
            }
        }
        EXPECT_TRUE(saw_backward);
        const std::vector<PhysicalExecutionStage> stages = planStages(backward);
        ASSERT_EQ(stages.size(), 1u);
        EXPECT_EQ(stages.front().kind, PhysicalExecutionStage::Kind::AttentionBackward);
    }
}

TEST(RaggedExpressionAttention, AnOperandCarryingTheOtherSidesPartitionIsRejected) {
    // k's values are q's (marked on q's partition) but k is declared on kv's partition.
    const RaggedExpression q = RaggedExpression::input("q", "q_offsets", attentionDescriptor(2, 6, 2, 8, 4));
    const RaggedTensorDescriptor kvDescriptor = attentionDescriptor(2, 6, 2, 8, 4);
    const RaggedExpression kvOffsetsCarrier = RaggedExpression::input("kv_values", "kv_offsets", kvDescriptor);
    const RaggedExpression k(q.getValues(), kvOffsetsCarrier.getOffsets(), kvDescriptor);
    const RaggedExpression v = k.withValues(Expression::input("v", std::nullopt, DataType::FP16), kvDescriptor);
    const RaggedExpression y = RaggedExpression::scaledDotProductAttention(q, k, v, fp16Options(8));
    try {
        (void)planStages(y.getValues());
        FAIL() << "expected k carrying q's partition to be rejected";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("k carries a row partition other than its own side's"), std::string::npos)
            << error.what();
    }
}

// ---- Results.

TEST(RaggedExpressionAttention, SelfAttentionMatchesTheReference) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    constexpr uint64_t batch = 3, capacity = 12, heads = 2, head_dim = 8;
    const std::vector<uint64_t> offsets{0, 3, 4, 9};  // lengths 3, 1, 5; tokens 9 ... 11 are slack

    const RaggedTensorDescriptor descriptor = attentionDescriptor(batch, capacity, heads, head_dim, 5);
    const RaggedExpression q = RaggedExpression::input("q", "offsets", descriptor);
    const RaggedExpression k = q.withValues(Expression::input("k", std::nullopt, DataType::FP16), descriptor);
    const RaggedExpression v = q.withValues(Expression::input("v", std::nullopt, DataType::FP16), descriptor);
    const RaggedExpression y = RaggedExpression::scaledDotProductAttention(q, k, v, fp16Options(head_dim));

    const size_t count = capacity * heads * head_dim;
    std::vector<float> q_host = patternValues(count, 0.1F), k_host = patternValues(count, 1.3F), v_host = patternValues(count, 2.7F);
    // Slack tokens hold values that would show if read.
    for (size_t i = 9 * heads * head_dim; i < count; ++i) {
        q_host[i] = k_host[i] = v_host[i] = 60.0F;
    }
    const Tensor out = runForward(y.getValues(),
                                  {{"q", gpuHalf({capacity, heads, head_dim}, q_host, stream)},
                                   {"k", gpuHalf({capacity, heads, head_dim}, k_host, stream)},
                                   {"v", gpuHalf({capacity, heads, head_dim}, v_host, stream)},
                                   {"offsets", gpuOffsets(offsets, capacity, stream)}},
                                  stream);
    EXPECT_EQ(out.getDimensions(), (std::vector<uint64_t>{capacity, heads, head_dim}));
    expectActiveTokensNear(toFloats(out, stream),
                           referenceAttention(q_host, k_host, v_host, offsets, offsets, capacity, heads, heads, head_dim, head_dim),
                           9,
                           heads * head_dim,
                           2.0e-2F);
}

TEST(RaggedExpressionAttention, GroupedQueryCrossAttentionMatchesTheReference) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    constexpr uint64_t batch = 2, q_capacity = 8, kv_capacity = 7, q_heads = 4, kv_heads = 2, head_dim = 8;
    const std::vector<uint64_t> q_offsets{0, 2, 6};    // lengths 2, 4
    const std::vector<uint64_t> kv_offsets{0, 5, 6};   // lengths 5, 1

    const RaggedExpression q = RaggedExpression::input("q", "q_offsets", attentionDescriptor(batch, q_capacity, q_heads, head_dim, 4));
    const KeyValue kv = raggedKeyValue("kv_offsets", attentionDescriptor(batch, kv_capacity, kv_heads, head_dim, 5));
    const RaggedExpression y = RaggedExpression::scaledDotProductAttention(q, kv.k, kv.v, fp16Options(head_dim));

    const std::vector<float> q_host = patternValues(q_capacity * q_heads * head_dim, 0.4F);
    const std::vector<float> k_host = patternValues(kv_capacity * kv_heads * head_dim, 1.9F);
    const std::vector<float> v_host = patternValues(kv_capacity * kv_heads * head_dim, 3.1F);
    const Tensor out = runForward(y.getValues(),
                                  {{"q", gpuHalf({q_capacity, q_heads, head_dim}, q_host, stream)},
                                   {"k", gpuHalf({kv_capacity, kv_heads, head_dim}, k_host, stream)},
                                   {"v", gpuHalf({kv_capacity, kv_heads, head_dim}, v_host, stream)},
                                   {"q_offsets", gpuOffsets(q_offsets, q_capacity, stream)},
                                   {"kv_offsets", gpuOffsets(kv_offsets, kv_capacity, stream)}},
                                  stream);
    expectActiveTokensNear(
        toFloats(out, stream),
        referenceAttention(q_host, k_host, v_host, q_offsets, kv_offsets, q_capacity, q_heads, kv_heads, head_dim, head_dim),
        6,
        q_heads * head_dim,
        2.0e-2F);
}

TEST(RaggedExpressionAttention, RaggedQueriesAgainstDenseKeysAndValuesMatchTheReference) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    constexpr uint64_t batch = 2, q_capacity = 8, kv_length = 3, heads = 2, head_dim = 8;
    const std::vector<uint64_t> q_offsets{0, 2, 6};

    const RaggedExpression q = RaggedExpression::input("q", "q_offsets", attentionDescriptor(batch, q_capacity, heads, head_dim, 4));
    const RaggedExpression y = RaggedExpression::scaledDotProductAttention(
        q, Expression::input("k", std::nullopt, DataType::FP16), Expression::input("v", std::nullopt, DataType::FP16),
        head_dim, fp16Options(head_dim));

    const std::vector<float> q_host = patternValues(q_capacity * heads * head_dim, 0.8F);
    const std::vector<float> k_host = patternValues(batch * kv_length * heads * head_dim, 2.2F);
    const std::vector<float> v_host = patternValues(batch * kv_length * heads * head_dim, 0.6F);
    const Tensor out = runForward(y.getValues(),
                                  {{"q", gpuHalf({q_capacity, heads, head_dim}, q_host, stream)},
                                   {"k", gpuHalf({batch, kv_length, heads, head_dim}, k_host, stream)},
                                   {"v", gpuHalf({batch, kv_length, heads, head_dim}, v_host, stream)},
                                   {"q_offsets", gpuOffsets(q_offsets, q_capacity, stream)}},
                                  stream);
    expectActiveTokensNear(toFloats(out, stream),
                           referenceAttention(q_host,
                                              k_host,
                                              v_host,
                                              q_offsets,
                                              uniformOffsets(batch, kv_length),
                                              q_capacity,
                                              heads,
                                              heads,
                                              head_dim,
                                              head_dim),
                           6,
                           heads * head_dim,
                           2.0e-2F);
}

TEST(RaggedExpressionAttention, DenseQueriesAgainstRaggedKeysAndValuesMatchTheReference) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    constexpr uint64_t batch = 2, q_length = 3, kv_capacity = 7, heads = 2, head_dim = 8;
    const std::vector<uint64_t> kv_offsets{0, 5, 6};

    const KeyValue kv = raggedKeyValue("kv_offsets", attentionDescriptor(batch, kv_capacity, heads, head_dim, 5));
    const Expression y = RaggedExpression::scaledDotProductAttention(
        Expression::input("q", std::nullopt, DataType::FP16), kv.k, kv.v, fp16Options(head_dim));

    const std::vector<float> q_host = patternValues(batch * q_length * heads * head_dim, 1.1F);
    const std::vector<float> k_host = patternValues(kv_capacity * heads * head_dim, 0.2F);
    const std::vector<float> v_host = patternValues(kv_capacity * heads * head_dim, 2.9F);
    const Tensor out = runForward(y,
                                  {{"q", gpuHalf({batch, q_length, heads, head_dim}, q_host, stream)},
                                   {"k", gpuHalf({kv_capacity, heads, head_dim}, k_host, stream)},
                                   {"v", gpuHalf({kv_capacity, heads, head_dim}, v_host, stream)},
                                   {"kv_offsets", gpuOffsets(kv_offsets, kv_capacity, stream)}},
                                  stream);
    EXPECT_EQ(out.getDimensions(), (std::vector<uint64_t>{batch, q_length, heads, head_dim}));
    expectActiveTokensNear(toFloats(out, stream),
                           referenceAttention(q_host,
                                              k_host,
                                              v_host,
                                              uniformOffsets(batch, q_length),
                                              kv_offsets,
                                              batch * q_length,
                                              heads,
                                              heads,
                                              head_dim,
                                              head_dim),
                           batch * q_length,
                           heads * head_dim,
                           2.0e-2F);
}

// With every row the same length, ragged attention is dense attention, gradients and all. Here q is ragged and k, v
// dense, so the backward reads the partition the forward's stage built for k and v.
TEST(RaggedExpressionAttention, MixedAttentionGradientsMatchDenseAttention) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    constexpr uint64_t batch = 2, q_length = 4, kv_length = 3, heads = 2, head_dim = 8;
    constexpr uint64_t q_tokens = batch * q_length;

    const std::vector<float> q_host = patternValues(q_tokens * heads * head_dim, 0.3F);
    const std::vector<float> k_host = patternValues(batch * kv_length * heads * head_dim, 1.7F);
    const std::vector<float> v_host = patternValues(batch * kv_length * heads * head_dim, 2.4F);
    const std::vector<float> dy_host = patternValues(q_tokens * heads * head_dim, 0.9F);
    const Tensor k = gpuHalf({batch, kv_length, heads, head_dim}, k_host, stream);
    const Tensor v = gpuHalf({batch, kv_length, heads, head_dim}, v_host, stream);

    const RaggedExpression ragged_q =
        RaggedExpression::input("q", "q_offsets", attentionDescriptor(batch, q_tokens, heads, head_dim, q_length));
    const RaggedExpression ragged = RaggedExpression::scaledDotProductAttention(
        ragged_q, Expression::input("k", std::nullopt, DataType::FP16), Expression::input("v", std::nullopt, DataType::FP16),
        head_dim, fp16Options(head_dim));
    const auto ragged_gradients = runGradients(ragged.getValues(),
                                               {"q", "k", "v"},
                                               {{"q", gpuHalf({q_tokens, heads, head_dim}, q_host, stream)},
                                                {"k", k},
                                                {"v", v},
                                                {"q_offsets", gpuOffsets(uniformOffsets(batch, q_length), q_tokens, stream)},
                                                {"dy", gpuHalf({q_tokens, heads, head_dim}, dy_host, stream)}},
                                               stream);

    AttentionOptions dense_options = fp16Options(head_dim);
    dense_options.q_layout = dense_options.k_layout = dense_options.v_layout = dense_options.o_layout =
        AttentionTensorLayout::BSHD;
    const Expression dense = Expression::scaledDotProductAttention(Expression::input("q", std::nullopt, DataType::FP16),
                                                                   Expression::input("k", std::nullopt, DataType::FP16),
                                                                   Expression::input("v", std::nullopt, DataType::FP16),
                                                                   dense_options);
    const auto dense_gradients = runGradients(dense,
                                              {"q", "k", "v"},
                                              {{"q", gpuHalf({batch, q_length, heads, head_dim}, q_host, stream)},
                                               {"k", k},
                                               {"v", v},
                                               {"dy", gpuHalf({batch, q_length, heads, head_dim}, dy_host, stream)}},
                                              stream);
    for (const char* name : {"q", "k", "v"}) {
        SCOPED_TRACE(name);
        const std::vector<float>& expected = dense_gradients.at(name);
        expectActiveTokensNear(ragged_gradients.at(name), expected, expected.size() / (heads * head_dim), heads * head_dim, 2.0e-2F);
    }
}

TEST(RaggedExpressionAttention, SelfAttentionGradientsMatchDenseAttention) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    constexpr uint64_t batch = 2, length = 4, heads = 2, head_dim = 8;
    constexpr uint64_t tokens = batch * length;

    const std::vector<float> q_host = patternValues(tokens * heads * head_dim, 0.5F);
    const std::vector<float> k_host = patternValues(tokens * heads * head_dim, 1.2F);
    const std::vector<float> v_host = patternValues(tokens * heads * head_dim, 2.6F);
    const std::vector<float> dy_host = patternValues(tokens * heads * head_dim, 3.3F);

    const RaggedTensorDescriptor descriptor = attentionDescriptor(batch, tokens, heads, head_dim, length);
    const RaggedExpression q = RaggedExpression::input("q", "offsets", descriptor);
    const RaggedExpression k = q.withValues(Expression::input("k", std::nullopt, DataType::FP16), descriptor);
    const RaggedExpression v = q.withValues(Expression::input("v", std::nullopt, DataType::FP16), descriptor);
    const RaggedExpression ragged = RaggedExpression::scaledDotProductAttention(q, k, v, fp16Options(head_dim));
    const auto ragged_gradients = runGradients(ragged.getValues(),
                                               {"q", "k", "v"},
                                               {{"q", gpuHalf({tokens, heads, head_dim}, q_host, stream)},
                                                {"k", gpuHalf({tokens, heads, head_dim}, k_host, stream)},
                                                {"v", gpuHalf({tokens, heads, head_dim}, v_host, stream)},
                                                {"offsets", gpuOffsets(uniformOffsets(batch, length), tokens, stream)},
                                                {"dy", gpuHalf({tokens, heads, head_dim}, dy_host, stream)}},
                                               stream);

    AttentionOptions dense_options = fp16Options(head_dim);
    dense_options.q_layout = dense_options.k_layout = dense_options.v_layout = dense_options.o_layout =
        AttentionTensorLayout::BSHD;
    const Expression dense = Expression::scaledDotProductAttention(Expression::input("q", std::nullopt, DataType::FP16),
                                                                   Expression::input("k", std::nullopt, DataType::FP16),
                                                                   Expression::input("v", std::nullopt, DataType::FP16),
                                                                   dense_options);
    const std::vector<uint64_t> dense_dims{batch, length, heads, head_dim};
    const auto dense_gradients = runGradients(dense,
                                              {"q", "k", "v"},
                                              {{"q", gpuHalf(dense_dims, q_host, stream)},
                                               {"k", gpuHalf(dense_dims, k_host, stream)},
                                               {"v", gpuHalf(dense_dims, v_host, stream)},
                                               {"dy", gpuHalf(dense_dims, dy_host, stream)}},
                                              stream);
    for (const char* name : {"q", "k", "v"}) {
        SCOPED_TRACE(name);
        expectActiveTokensNear(ragged_gradients.at(name), dense_gradients.at(name), tokens, heads * head_dim, 2.0e-2F);
    }
}

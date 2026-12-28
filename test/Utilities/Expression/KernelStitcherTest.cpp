// The kernel stitcher (Utilities/Expression/KernelStitcher.h, StitchedKernels.h): which kernels of a sequence become
// one, what the one's text holds, and, on a device, that it computes what its kernels compute one after another, and
// that a fused kernel with a sensitive one in it is timed against the other ways to run the same kernels.

#include "Utilities/Expression/AnnotatedKernels.h"
#include "Utilities/Expression/AutoDiff.h"
#include "Utilities/Expression/DirectConvNd.h"
#include "Utilities/Expression/DropOutMask.h"
#include "Utilities/Expression/EmbeddingLookupStage.h"
#include "Utilities/Expression/FusableKernels.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/KernelStitcher.h"
#include "Utilities/Expression/NormStage.h"
#include "Utilities/Expression/StageFusion.h"
#include "Utilities/Expression/StitchedKernels.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/TensorOperations/DeepLearning/BatchNormKernels.h"
#include "Utilities/TensorOperations/DeepLearning/LayerNormForward.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "gtest/gtest.h"
#include "test/Utilities/Expression/PlanningTestSupport.h"

#include <algorithm>
#include <cstdlib>
#include <optional>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace ThorImplementation;
using KernelStitcher::Grouping;
using KernelStitcher::Groups;
using KernelStitcher::KernelSource;
using KernelStitcher::PortAccess;
using KernelStitcher::StitchedKernel;

namespace {

#define REQUIRE_CUDA_DEVICE()                                                               \
    do {                                                                                    \
        int cuda_device_count_for_test = 0;                                                 \
        if (cudaGetDeviceCount(&cuda_device_count_for_test) != cudaSuccess ||               \
            cuda_device_count_for_test <= 0) {                                              \
            GTEST_SKIP() << "A CUDA device is required for the kernel stitcher's launches."; \
        }                                                                                   \
    } while (false)

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

// Sequences over [2, 13, 14, 8] tensors (channels last): each operation reads the tensor before it.
struct Sequence {
    explicit Sequence(DataType dtype) : dtype(dtype) {}

    static constexpr uint64_t kBatch = 2, kChannels = 8, kRows = kBatch * 13 * 14, kElements = kRows * kChannels;
    DataType dtype;
    std::vector<FusableKernel> kernels;
    std::string last = "x";
    int made = 0;

    std::string next() { return "t" + std::to_string(made++); }
    FusableTensor rows(const std::string& name) const { return {name, dtype, kElements}; }

    void convolution() {
        DirectConvNd::ForwardSpec spec;
        spec.input_dtype = spec.filter_dtype = spec.output_dtype = dtype;
        spec.channels = kChannels;
        spec.input_size = spec.output_size = {13, 14};
        spec.kernel = {3, 3};
        spec.stride = spec.dilation = {1, 1};
        spec.pre_padding = {1, 1};
        const std::string to = next();
        kernels.push_back(DirectConvNdForward::fusable(spec, kBatch, {{"x", last}, {"filter", "filter"}, {"y", to}}));
        last = to;
    }
    void pointwise(const std::string& label, const Expression& value, std::map<std::string, FusableTensor> inputs) {
        const std::string to = next();
        inputs.emplace("a", rows(last));
        kernels.push_back(fusablePointwise(label, Expression::outputs({{"y", value}}).physicalOutputs(), inputs, {{"y", rows(to)}}, kChannels));
        last = to;
    }
    void add() { pointwise("add", Expression::input("a") + Expression::input("b"), {{"b", rows("skip")}}); }
    void relu() { pointwise("relu", Expression::input("a").relu(), {}); }
    void scale() {
        pointwise("scale", Expression::input("a") * Expression::input("s") + Expression::input("t"),
                  {{"s", {"scale", DataType::FP32, kChannels}}, {"t", {"shift", DataType::FP32, kChannels}}});
    }

    // The gradient of the convolution's x from "x" as its dZ: a forward kernel on the filter reversed.
    void convolutionGradient() {
        DirectConvNd::ForwardSpec spec;
        spec.input_dtype = spec.filter_dtype = spec.output_dtype = dtype;
        spec.channels = kChannels;
        spec.input_size = spec.output_size = {13, 14};
        spec.kernel = {3, 3};
        spec.stride = spec.dilation = {1, 1};
        spec.pre_padding = {1, 1};
        const std::string to = next();
        kernels.push_back(DirectConvNdForward::fusable(DirectConvNd::inputGradientSpecs(spec).front(), kBatch, {{"x", last}, {"filter", "filter"}, {"y", to}}));
        last = to;
    }
    // The gradient of a ReLU whose result is "result", as a layer's backward has it (gradientAtResultInputNames).
    void reluGradient() {
        PhysicalOutputs forward = Expression::outputs({{"y", Expression::input("operand").relu()}}).physicalOutputs();
        resolveOutputsDTypesInPlace(forward, {dtype});
        const SavedForwardValueInputNames names = gradientAtResultInputNames(forward);
        const PhysicalOutputs backward =
            buildBackwardOutputsWithForwardValueRequirements(forward, {"operand"}, std::string("dy"), std::unordered_map<std::string, std::vector<uint64_t>>{{"operand", {kElements}}}, false, names).outputs;
        const std::string to = next();
        kernels.push_back(fusablePointwise("relu_gradient", backward, {{"operand", rows("operand")}, {"dy", rows(last)}, {names.begin()->second, rows("result")}},
                                           {{backward.outputs.front().name, rows(to)}}, kChannels));
        last = to;
    }

    [[nodiscard]] std::vector<KernelSource> sources() const {
        std::vector<KernelSource> out;
        for (const FusableKernel& kernel : kernels) out.push_back(kernel.source);
        return out;
    }
};

// x = p + q, y = LayerNorm(x) or RMSNorm(x), z = relu(y) on [rows, features]. samples: LayerNorm with as many rows of scale and
// bias.
std::vector<FusableKernel> normSequence(DataType dtype, uint64_t rows, uint64_t features, bool centered = true, uint64_t samples = 1) {
    const auto tensor = [&](const std::string& name) { return FusableTensor{name, dtype, rows * features}; };
    const auto pointwise = [&](const std::string& label, const Expression& value, const std::map<std::string, FusableTensor>& inputs, const std::string& to) {
        return fusablePointwise(label, Expression::outputs({{"y", value}}).physicalOutputs(), inputs, {{"y", tensor(to)}}, features);
    };
    NormForwardFusion norm;
    norm.input_dtype = norm.output_dtype = dtype;
    norm.rows = rows;
    norm.features = features;
    norm.rows_per_scale = rows / samples;
    norm.input = "x";
    norm.scale = "scale";
    norm.output = "y";
    norm.centered = centered;
    if (centered) {
        norm.bias = "bias";
        norm.mean = "mean";
    }
    norm.inv_std = "inv_std";
    return {pointwise("add", Expression::input("a") + Expression::input("b"), {{"a", tensor("p")}, {"b", tensor("q")}}, "x"), fusableNormForward(norm),
            pointwise("relu", Expression::input("a").relu(), {{"a", tensor("y")}}, "z")};
}

// m = p * scale[channel] + of_pair[row], s = the sum of m's pairs of rows, z = s * of_row[row] + q, in FP32: m is [rows, 2, 8]
// and s and z are [rows, 8]. The sum has a loop of its own (a thread a slot of four), its input twice the size of its output.
std::vector<FusableKernel> pairSumSequence(uint64_t rows) {
    constexpr uint64_t kChannels = 8;
    const uint64_t out = rows * kChannels, in = 2 * out;
    const std::string text =
        "struct Four {\n    float values[4];\n};\n\n"
        "__global__ void __launch_bounds__(64) pairSum(const float* __restrict__ x, float* __restrict__ y, unsigned int slots) {\n"
        "    const unsigned int id = blockIdx.x * 64 + threadIdx.x;\n"
        "    if (id >= slots) return;\n"
        "    const unsigned int row = id / 2, first = row * 4 + id % 2;\n"
        "    //@stitch early ;; id * 4 ;; id % 2 * 4\n"
        "    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
        "    //@stitch hold ;; x ;; 2\n"
        "    Four held[2];\n"
        "    //@stitch end\n"
        "#pragma unroll\n"
        "    for (int u = 0; u < 2; ++u) {\n"
        "        const unsigned int slot = first + u * 2;\n"
        "        //@stitch fetch ;; x ;; u ;; true ;; slot * 4\n"
        "        held[u] = reinterpret_cast<const Four*>(x)[slot];\n"
        "        //@stitch end\n"
        "    }\n"
        "#pragma unroll\n"
        "    for (int u = 0; u < 2; ++u) {\n"
        "        const unsigned int slot = first + u * 2;\n"
        "        float values[4];\n"
        "        //@stitch use ;; x ;; u ;; slot * 4 ;; values[*]\n"
        "        for (int e = 0; e < 4; ++e) values[e] = held[u].values[e];\n"
        "        //@stitch end\n"
        "        for (int e = 0; e < 4; ++e) sums[e] += values[e];\n"
        "    }\n"
        "    //@stitch store ;; y ;; id * 4 ;; sums[*]\n"
        "    for (int e = 0; e < 4; ++e) y[id * 4 + e] = sums[e];\n"
        "    //@stitch end\n"
        "}\n";
    FusableKernel before, sum, after;
    before.source.label = "scale";
    before.source.channels = kChannels;
    before.source.value = "{y} = {a} * {s} + {r};";
    before.source.inputs = {{"a", "p", DataType::FP32, PortAccess::Elementwise, in},
                            {"s", "scale", DataType::FP32, PortAccess::Channel, kChannels},
                            {"r", "of_pair", DataType::FP32, PortAccess::Mapped, rows, 0, KernelStitcher::indexMapOf({{rows, 1}, {in / rows, 0}})}};
    before.source.outputs = {{"y", "m", DataType::FP32, PortAccess::Elementwise, in}};
    sum.source = annotatedKernel(text, "pairSum", {});
    sum.source.label = "pair_sum";
    sum.source.block_threads = 64;
    sum.source.elements_per_slot = 4;
    sum.source.inputs = {{"x", "m", DataType::FP32, PortAccess::Elementwise, in}};
    sum.source.outputs = {{"y", "s", DataType::FP32, PortAccess::Elementwise, out}};
    sum.source.scalars = {{"unsigned int", "slots"}};
    const unsigned int slots = static_cast<unsigned int>(out / 4);
    sum.launch = [slots](const DirectConv1dKernel&) {
        FusableLaunch launch;
        launch.blocks = (slots + 63) / 64;
        launch.scalars = {slots};
        return launch;
    };
    after.source.label = "weigh";
    after.source.value = "{y} = {a} * {w} + {b};";
    after.source.inputs = {{"a", "s", DataType::FP32, PortAccess::Elementwise, out},
                           {"w", "of_row", DataType::FP32, PortAccess::Mapped, rows, 0, KernelStitcher::indexMapOf({{rows, 1}, {out / rows, 0}})},
                           {"b", "q", DataType::FP32, PortAccess::Elementwise, out}};
    after.source.outputs = {{"y", "z", DataType::FP32, PortAccess::Elementwise, out}};
    return {before, sum, after};
}

size_t count(const std::string& text, const std::string& what) {
    size_t found = 0;
    for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + what.size())) ++found;
    return found;
}

bool takes(const StitchedKernel& kernel, const std::string& tensor) {
    for (const StitchedKernel::Argument& argument : kernel.arguments)
        if (!argument.is_scalar && argument.name == tensor) return true;
    return false;
}

float valueOf(uint64_t i) { return static_cast<float>(static_cast<int>((i * 2654435761ULL >> 7) % 2001) - 1000) / 997.0f; }

// A dropout's seed and its sequence, of more than 32 bits each.
int64_t numberOf(uint64_t i) { return i == 0 ? 0x1234567890abcdefLL : 0x500000007LL; }

// The tensors of every kernel form of a sequence: inputs of fixed values, the rest NaN.
std::unordered_map<std::string, Tensor> tensorsFor(const StitchedKernels& kernels, Stream& stream) {
    std::unordered_map<std::string, Tensor> tensors;
    for (const auto& [name, need] : kernels.tensors()) {
        Tensor cpu(cpuPlacement, TensorDescriptor(need.dtype, {need.elements}));
        uint64_t seed = 0;
        for (const char c : name) seed = seed * 131 + static_cast<unsigned char>(c);
        for (uint64_t i = 0; i < need.elements; ++i) {
            const float value = need.written ? std::nanf("") : valueOf(seed + i);
            if (need.dtype == DataType::FP32) {
                cpu.getMemPtr<float>()[i] = value;
            } else if (need.dtype == DataType::INT64) {
                cpu.getMemPtr<int64_t>()[i] = numberOf(i);
            } else {
                cpu.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16(value);
            }
        }
        Tensor gpu(gpuPlacement, TensorDescriptor(need.dtype, {need.elements}));
        gpu.copyFromAsync(cpu, stream);
        stream.synchronize();
        tensors.emplace(name, gpu);
    }
    return tensors;
}

std::vector<float> valuesOf(const Tensor& gpu, Stream& stream) {
    Tensor cpu = gpu.clone(cpuPlacement);
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    std::vector<float> values(cpu.getTotalNumElements());
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = gpu.getDataType() == DataType::FP32 ? cpu.getMemPtr<float>()[i] : __bfloat162float(cpu.getMemPtr<__nv_bfloat16>()[i]);
    return values;
}

// The planner's stage for a pointwise expression of BF16 inputs, resolved, and what it answers for [rows, 8] tensors but for
// the inputs of these names, which are [8].
// A stage's own answer says nothing of an opt out: that is the expression's, and is put on the stage's kernels where it is
// stamped (NetworkKernelFusion's tests).
StageFusion fusionOf(const Expression& y, DataType stored = DataType::BF16, const std::set<std::string>& by_channel = {}, uint64_t rows = 32) {
    PhysicalOutputs outputs = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(outputs, std::vector<DataType>(outputs.expr->numInputs(), DataType::BF16));
    const std::vector<PhysicalExecutionStage> stages = planStagesForTest(outputs);
    EXPECT_EQ(stages.size(), 1u);
    const auto payload = std::make_shared<CompiledEquation>();
    const CompiledExecutionStage stage(stages.front().expr, payload, stages.front().input_value_ids, stages.front().outputs);
    std::vector<StageFusionTensor> inputs(stage.expr.inputs.size());
    for (const NamedInput& input : stage.expr.inputs) {
        const std::string name = outputs.expr->inputs.at(stage.input_value_ids.at(input.slot)).name;  // a root value's id is its slot
        inputs[input.slot] = {name, DataType::BF16, by_channel.contains(name) ? std::vector<uint64_t>{8} : std::vector<uint64_t>{rows, 8}};
    }
    return payload->stageFusion(stage, inputs, {{"y", stored, {rows, 8}}});
}

}  // namespace

// Fusing is opt in: a kind of stage that says nothing is not fused.
TEST(StageFusion, AStageThatHasNotOptedInIsNotFused) {
    const auto lookup = std::make_shared<CompiledEmbeddingLookup>();
    const CompiledExecutionStage stage(lookup, std::vector<uint32_t>{0}, std::vector<CompiledStageOutput>{{.name = "y", .local_node_idx = 0, .value_id = 1}});
    const StageFusion fusion = lookup->stageFusion(stage, {{"x", DataType::BF16, {32, 8}}}, {{"y", DataType::BF16, {32, 8}}});
    EXPECT_FALSE(fusion.fusable());
    EXPECT_NE(fusion.why_not.find("EmbeddingLookup stages have not opted in"), std::string::npos) << fusion.why_not;
}

// A kernel its author wrote has opted in by its stage: a dense LayerNorm's, with the statistics where the stage keeps them.
TEST(StageFusion, ADenseLayerNormIsFusable) {
    const auto norm = std::make_shared<CompiledLayerNorm>();
    norm->normalized_feature_count = 8;
    const CompiledExecutionStage stage(norm, std::vector<uint32_t>{0, 1, 2}, std::vector<CompiledStageOutput>{{.name = "y", .local_node_idx = 0, .value_id = 3}});
    const DataType bf16 = DataType::BF16, fp32 = DataType::FP32;
    const std::vector<StageFusionTensor> inputs = {{"x", bf16, {32, 8}}, {"scale", fp32, {8}}, {"bias", fp32, {8}}};
    const StageFusion inference = norm->stageFusion(stage, inputs, {{"y", bf16, {32, 8}}});
    ASSERT_EQ(inference.kernels.size(), 1u) << inference.why_not;
    EXPECT_TRUE(inference.kernels.front().source.sensitive);
    EXPECT_EQ(inference.kernels.front().source.outputs.size(), 1u);
    const StageFusion training = norm->stageFusion(stage, inputs, {{"y", bf16, {32, 8}}, {"mean", fp32, {32}}, {"inv_std", fp32, {32}}});
    ASSERT_EQ(training.kernels.size(), 1u) << training.why_not;
    EXPECT_EQ(training.kernels.front().source.outputs.size(), 3u);
    // A row of scale and bias for each of 4 samples.
    const std::vector<StageFusionTensor> of_samples = {{"x", bf16, {32, 8}}, {"scale", fp32, {4, 8}}, {"bias", fp32, {4, 8}}};
    const StageFusion adaptive = norm->stageFusion(stage, of_samples, {{"y", bf16, {32, 8}}});
    ASSERT_EQ(adaptive.kernels.size(), 1u) << adaptive.why_not;
    EXPECT_EQ(inference.kernels.front().source.inputs.at(1).elements, 8u);
    EXPECT_EQ(adaptive.kernels.front().source.inputs.at(1).elements, 32u);
    EXPECT_EQ(adaptive.kernels.front().source.inputs.at(2).elements, 32u);
    norm->packed_row_capacity = 32;
    EXPECT_FALSE(norm->stageFusion(stage, inputs, {{"y", bf16, {32, 8}}}).fusable());
}

TEST(StageFusion, ADenseRmsNormIsFusable) {
    const auto norm = std::make_shared<CompiledRmsNorm>();
    norm->normalized_feature_count = 8;
    const CompiledExecutionStage stage(norm, std::vector<uint32_t>{0, 1}, std::vector<CompiledStageOutput>{{.name = "y", .local_node_idx = 0, .value_id = 2}});
    const DataType bf16 = DataType::BF16, fp32 = DataType::FP32;
    const std::vector<StageFusionTensor> inputs = {{"x", bf16, {32, 8}}, {"scale", fp32, {8}}};
    const StageFusion inference = norm->stageFusion(stage, inputs, {{"y", bf16, {32, 8}}});
    ASSERT_EQ(inference.kernels.size(), 1u) << inference.why_not;
    EXPECT_EQ(inference.kernels.front().source.inputs.size(), 2u);  // no bias
    EXPECT_EQ(inference.kernels.front().source.outputs.size(), 1u);
    const StageFusion training = norm->stageFusion(stage, inputs, {{"y", bf16, {32, 8}}, {"inv_rms", fp32, {32}}});
    ASSERT_EQ(training.kernels.size(), 1u) << training.why_not;
    ASSERT_EQ(training.kernels.front().source.outputs.size(), 2u);  // no mean
    EXPECT_EQ(training.kernels.front().source.outputs.back().tensor, "inv_rms");
    EXPECT_NO_THROW(KernelStitcher::validateSequence({training.kernels.front().source}));
    norm->packed_row_capacity = 32;
    EXPECT_FALSE(norm->stageFusion(stage, inputs, {{"y", bf16, {32, 8}}}).fusable());
}

// Every emitted pointwise expression has opted in, as the planner leaves it: its dtypes resolved, its result cast.
TEST(StageFusion, PointwiseExpressionsAreFusable) {
    const Expression a = Expression::input("a"), b = Expression::input("b");
    for (const Expression& y : {a.relu(), (a + b).relu(), (a * b).tanh().cast(DataType::BF16), a.sigmoid() * a}) {
        const StageFusion fusion = fusionOf(y);
        ASSERT_TRUE(fusion.fusable()) << fusion.why_not;
        ASSERT_EQ(fusion.kernels.size(), 1u);
        const KernelSource& kernel = fusion.kernels[0].source;
        EXPECT_FALSE(kernel.ownsLoop());
        EXPECT_FALSE(kernel.sensitive);
        for (const KernelStitcher::KernelPort& port : kernel.inputs) EXPECT_EQ(port.access, KernelStitcher::PortAccess::Elementwise);
        // Values are in FP32 between the operations, and rounded once, at the store.
        EXPECT_EQ(count(kernel.value, "toBf16"), 0u) << kernel.value;
        EXPECT_NO_THROW(KernelStitcher::validateSequence({kernel}));
    }
    const StageFusion scaled = fusionOf(a * b, DataType::BF16, {"b"});
    ASSERT_TRUE(scaled.fusable()) << scaled.why_not;
    EXPECT_EQ(scaled.kernels[0].source.channels, 8u);
}

// An expression's opt out is kept wherever its outputs go: saved and loaded, imported again, joined with others'.
TEST(StageFusion, AnExpressionsOptOutIsKept) {
    const Expression a = Expression::input("a", DataType::FP32, DataType::FP32);
    const Outputs in = Expression::outputs({{"y", a.relu()}}), out = in.withoutKernelFusion(), other = Expression::outputs({{"z", a.tanh()}});
    EXPECT_FALSE(in.physicalOutputs().kernel_fusion_opted_out);
    EXPECT_TRUE(out.physicalOutputs().kernel_fusion_opted_out);
    EXPECT_TRUE(Outputs::fromPhysicalOutputs(out.physicalOutputs()).physicalOutputs().kernel_fusion_opted_out);
    EXPECT_TRUE(Outputs::combine({other, out}).physicalOutputs().kernel_fusion_opted_out);
    EXPECT_FALSE(Outputs::combine({other, in}).physicalOutputs().kernel_fusion_opted_out);
    const ExpressionDefinition definition = ExpressionDefinition::fromOutputs(out);
    EXPECT_TRUE(ExpressionDefinition::deserialize(definition.architectureJson()).outputs.kernel_fusion_opted_out);
    // It changes no value: the graph's hash is the same, and an expression that says nothing saves nothing.
    EXPECT_EQ(definition.content_hash, ExpressionDefinition::fromOutputs(in).content_hash);
    EXPECT_FALSE(ExpressionDefinition::fromOutputs(in).architectureJson().contains("kernel_fusion_opted_out"));
}

TEST(StageFusion, AnExpressionThatRoundsWithinItselfIsNotFused) {
    const Expression a = Expression::input("a"), b = Expression::input("b");
    const StageFusion rounds = fusionOf((a + b).cast(DataType::FP16) * a);
    EXPECT_FALSE(rounds.fusable());
    EXPECT_NE(rounds.why_not, "");
}

TEST(KernelStitcher, FusesUpToTheNextWindow) {
    Sequence sequence(DataType::BF16);
    sequence.convolution();
    sequence.relu();
    sequence.convolution();
    sequence.add();
    sequence.scale();
    const std::vector<KernelSource> sources = sequence.sources();
    EXPECT_EQ(KernelStitcher::groupSequence(sources, Grouping::Fused), (Groups{{0, 1}, {2, 3, 4}}));
    EXPECT_EQ(KernelStitcher::groupSequence(sources, Grouping::SensitiveAlone), (Groups{{0}, {1}, {2}, {3, 4}}));
    EXPECT_EQ(KernelStitcher::groupSequence(sources, Grouping::Separate), (Groups{{0}, {1}, {2}, {3}, {4}}));
    EXPECT_NE(KernelStitcher::whyNotFused({sources[1]}, sources[2]).find("element by element"), std::string::npos);
    EXPECT_NE(KernelStitcher::whyNotFused({sources[0]}, sources[3]), "");  // it reads nothing of the first
}

// Opting out wins over whatever fits: the kernel is run by itself, and what is on its two sides is fused without it.
TEST(KernelStitcher, AKernelThatHasOptedOutIsByItself) {
    Sequence sequence(DataType::BF16);
    sequence.convolution();
    sequence.add();
    sequence.relu();
    sequence.scale();
    sequence.relu();
    std::vector<KernelSource> sources = sequence.sources();
    EXPECT_EQ(KernelStitcher::groupSequence(sources, Grouping::Fused), (Groups{{0, 1, 2, 3, 4}}));
    sources[2].opted_out = true;
    EXPECT_EQ(KernelStitcher::groupSequence(sources, Grouping::Fused), (Groups{{0, 1}, {2}, {3, 4}}));
    EXPECT_NE(KernelStitcher::whyNotFused({sources[1]}, sources[2]).find("relu has opted out"), std::string::npos);
    EXPECT_NE(KernelStitcher::whyNotFused({sources[2]}, sources[3]).find("relu has opted out"), std::string::npos);
    EXPECT_THROW((void)KernelStitcher::stitch({sources[2], sources[3]}, {}), std::invalid_argument);
    EXPECT_NO_THROW((void)KernelStitcher::stitch({sources[2]}, {}));
    sources[2].opted_out = false;
    sources[0].opted_out = true;  // a kernel with its own loop
    EXPECT_EQ(KernelStitcher::groupSequence(sources, Grouping::Fused), (Groups{{0}, {1, 2, 3, 4}}));
}

// A backward's pair: the convolution's gradient of x runs the forward's kernels, so the ReLU before it joins them as an
// activation joins a forward, and reads its result alone.
TEST(KernelStitcher, AReluGradientJoinsTheConvolutionsGradient) {
    Sequence sequence(DataType::BF16);
    sequence.convolutionGradient();
    sequence.reluGradient();
    const std::vector<KernelSource> sources = sequence.sources();
    EXPECT_EQ(KernelStitcher::groupSequence(sources, Grouping::Fused), (Groups{{0, 1}}));
    ASSERT_EQ(sources[1].inputs.size(), 2u);
    const StitchedKernel fused = KernelStitcher::stitch(sources, {});
    EXPECT_TRUE(takes(fused, "result"));
    EXPECT_FALSE(takes(fused, "operand"));
    EXPECT_FALSE(takes(fused, "t0"));
}

TEST(KernelStitcher, ValuesBetweenFusedKernelsAreStoredOnlyWhereReadElsewhere) {
    Sequence sequence(DataType::BF16);
    sequence.convolution();
    sequence.add();
    sequence.relu();
    const std::vector<KernelSource> sources = sequence.sources();
    const StitchedKernel fused = KernelStitcher::stitch(sources, {});
    EXPECT_FALSE(takes(fused, "t0"));
    EXPECT_FALSE(takes(fused, "t1"));
    EXPECT_TRUE(takes(fused, "t2"));
    EXPECT_TRUE(takes(fused, "skip"));
    EXPECT_EQ(fused.name, "thor_convnd_forward_add_relu");
    EXPECT_EQ(count(fused.source, "@stitch"), 0u);
    const StitchedKernel storing = KernelStitcher::stitch(sources, {"t0"});
    EXPECT_TRUE(takes(storing, "t0"));
    EXPECT_FALSE(takes(storing, "t1"));
}

// What one pointwise kernel makes for the next is rounded to the tensor's dtype where that is FP8, two elements at a time, and
// stays FP32 otherwise.
// Where the network asks for it (Network::setFp8PromotedBetweenFusedKernels(false)); by default an FP8 tensor's values keep
// FP32 between kernels, as others' do.
TEST(KernelStitcher, AValueOfAnFp8TensorIsRoundedAsItWouldBeStored) {
    const uint64_t elements = 64 * 48;
    for (const auto& [dtype, rounding] : std::vector<std::pair<DataType, std::string>>{
             {DataType::FP8_E4M3, "toE4m3"}, {DataType::FP8_E5M2, "toE5m2"}, {DataType::BF16, ""}, {DataType::FP32, ""}}) {
        SCOPED_TRACE(TensorDescriptor::getElementTypeName(dtype));
        const auto pointwise = [&](const std::string& label, const Expression& value, const std::string& in, const std::string& out) {
            return fusablePointwise(label, Expression::outputs({{"y", value}}).physicalOutputs(), {{"a", {in, dtype, elements}}}, {{"y", {out, dtype, elements}}}).source;
        };
        const Expression a = Expression::input("a", DataType::FP32, DataType::FP32);
        const std::vector<KernelSource> sources = {pointwise("tanh", a.tanh(), "x", "h"), pointwise("relu", a.max(Expression(0.0)), "h", "y")};
        for (const bool stored : {false, true}) {
            const std::set<std::string> kept = stored ? std::set<std::string>{"h"} : std::set<std::string>{};
            const StitchedKernel promoted = KernelStitcher::stitch(sources, kept);
            EXPECT_EQ(count(promoted.source, "_as_stored"), 0u) << "promoted";
            if (!rounding.empty()) {
                EXPECT_EQ(count(promoted.source, "thor::rounding::" + rounding + "x2("), (stored ? 2 : 1) * (promoted.elements_per_slot / 2)) << promoted.source;  // y's (and h's store)
            }
            const KernelStitcher::ScopedFp8RoundedBetweenKernels as_stored(true);
            const StitchedKernel kernel = KernelStitcher::stitch(sources, kept);
            EXPECT_EQ(takes(kernel, "h"), stored);
            if (rounding.empty()) {
                EXPECT_EQ(count(kernel.source, "_as_stored"), 0u);
                continue;
            }
            // Of h, the one tensor between them: a pair conversion into FP8 and one out for every two elements of a slot (16
            // bytes of FP8).
            const size_t pairs = kernel.elements_per_slot / 2;
            EXPECT_EQ(kernel.elements_per_slot, 16u);
            EXPECT_EQ(count(kernel.source, "_as_stored"), (stored ? 5 : 3) * pairs) << kernel.source;  // declared; read by relu, and by h's store
            EXPECT_EQ(count(kernel.source, "thor::rounding::" + rounding + "x2("), (stored ? 3 : 2) * pairs) << kernel.source;  // h's, y's (and h's store)
        }
    }
}

TEST(KernelStitcher, OperandsAreLoadedBeforeTheStepsSums) {
    Sequence sequence(DataType::BF16);
    sequence.convolution();
    sequence.add();
    const StitchedKernel fused = KernelStitcher::stitch(sequence.sources(), {});
    // Every load of the skip tensor is ahead of the sums of its step; the first of them, of the first sums.
    const size_t load = fused.source.find("*>(fused1_"), sums = fused.source.find("float a0_0 = "), store = fused.source.find("stored_packet;");
    ASSERT_NE(load, std::string::npos);
    ASSERT_NE(sums, std::string::npos);
    ASSERT_NE(store, std::string::npos);
    EXPECT_LT(load, sums);
    EXPECT_LT(sums, store);
}

// A kernel its author wrote (AnnotatedKernels.h) is, alone, its text: the author's function, and of the body all but the
// annotations, line for line.
TEST(KernelStitcher, AnAnnotatedKernelAloneIsItsAuthorsText) {
    for (const uint64_t features : {8u, 768u, 4096u, 40000u, 100u, 3001u}) {
        SCOPED_TRACE(features);
        const KernelSource norm = normSequence(DataType::BF16, 5, features)[1].source;
        EXPECT_GE(count(norm.body, KernelStitcher::kAnnotation), 3u);
        std::string written;
        size_t at = 0;
        while (at < norm.body.size()) {
            const size_t end = norm.body.find('\n', at) + 1;
            const std::string line = norm.body.substr(at, end - at);
            if (line.find(KernelStitcher::kAnnotation) == std::string::npos) written += line;
            at = end;
        }
        const StitchedKernel alone = KernelStitcher::stitch({norm}, {});
        EXPECT_EQ(count(alone.source, KernelStitcher::kAnnotation), 0u);
        EXPECT_NE(alone.source.find(") {\n" + written + "}\n"), std::string::npos);
        EXPECT_EQ(count(alone.source, "void __launch_bounds__(256) thor_row_norm_forward("), 1u);
        EXPECT_EQ(count(alone.source, "* __restrict__ "), 6u);
        ASSERT_EQ(alone.arguments.size(), norm.parameters.size());
        const std::vector<std::string> pointers = {"x", "y", "scale", "bias", "mean", "inv_std"};
        for (size_t p = 0; p < pointers.size(); ++p) EXPECT_EQ(alone.arguments[p].name, pointers[p]);
    }
}

TEST(KernelStitcher, AnAnnotatedKernelTakesTheKernelsAroundIt) {
    // A row read once: the add runs at its load, the ReLU before its store.
    std::vector<KernelSource> sources;
    for (const FusableKernel& kernel : normSequence(DataType::BF16, 5, 768)) sources.push_back(kernel.source);
    EXPECT_EQ(KernelStitcher::groupSequence(sources, Grouping::Fused), (Groups{{0, 1, 2}}));
    EXPECT_EQ(KernelStitcher::groupSequence(sources, Grouping::SensitiveAlone), (Groups{{0}, {1}, {2}}));
    const StitchedKernel fused = KernelStitcher::stitch(sources, {});
    for (const char* const read_or_made : {"x", "y"}) EXPECT_FALSE(takes(fused, read_or_made)) << read_or_made;
    for (const char* const kept : {"p", "q", "z", "scale", "bias", "mean", "inv_std"}) EXPECT_TRUE(takes(fused, kept)) << kept;
    EXPECT_EQ(count(fused.source, "= xRow[p];"), 0u);
    EXPECT_EQ(count(fused.source, "yRow[p] ="), 0u);
    const StitchedKernel stored = KernelStitcher::stitch(sources, {"x", "y"});
    EXPECT_TRUE(takes(stored, "x"));
    EXPECT_EQ(count(stored.source, "= xRow[p];"), 0u);  // written there, not read
    EXPECT_EQ(count(stored.source, "yRow[p] ="), 1u);

    // A row read three times: nothing before it can be its load.
    std::vector<KernelSource> wide;
    for (const FusableKernel& kernel : normSequence(DataType::BF16, 5, 40000)) wide.push_back(kernel.source);
    EXPECT_EQ(KernelStitcher::groupSequence(wide, Grouping::Fused), (Groups{{0}, {1, 2}}));
}

TEST(KernelStitcher, AnnotatedKernelsAreTakenByNameAndArguments) {
    const std::string text = "constexpr int kTwo = 2;\n\ntemplate <typename T, int N>\n__global__ void __launch_bounds__(64) first(const T* __restrict__ x,  // (\n"
                             "                                               T* __restrict__ y) {\n    if (N > kTwo) {  // }\n        y[0] = x[N];\n    }\n}\n\n"
                             "// of both\nint helper() { return 1; }\n\n__global__ void second(float* y, unsigned int n) {\n    y[n] = helper();\n}\n";
    const KernelSource first = annotatedKernel(text, "first", {"float", "7"});
    EXPECT_EQ(first.attributes, "__launch_bounds__(64)");
    EXPECT_EQ(first.body, "    if (N > kTwo) {  // }\n        y[0] = x[N];\n    }\n");
    EXPECT_EQ(first.prelude, "constexpr int kTwo = 2;\n\n\n\nint helper() { return 1; }\n\n\n\nusing T = float;\nconstexpr int N = 7;\n\n");
    EXPECT_TRUE(first.separate_memory);
    const KernelSource second = annotatedKernel(text, "second", {});
    EXPECT_EQ(second.parameters, (std::vector<KernelStitcher::KernelParameter>{{"float*", "y"}, {"unsigned int", "n"}}));
    EXPECT_FALSE(second.separate_memory);
    EXPECT_THROW((void)annotatedKernel(text, "first", {"float"}), std::invalid_argument);
    EXPECT_THROW((void)annotatedKernel(text, "third", {}), std::invalid_argument);
}

// A struct the author's function takes by value stays its parameter; its members are the ports and the scalars.
TEST(KernelStitcher, AStructParameterIsItsMembers) {
    const std::string text =
        "struct Params {\n    const float* x;  // rows; of values\n    void* y;\n    unsigned int n;\n};\n\n"
        "__global__ void __launch_bounds__(64) copy(const Params p) {\n"
        "    const unsigned int i = blockIdx.x * 64 + threadIdx.x;\n"
        "    if (i >= p.n) return;\n"
        "    float value;\n"
        "    //@stitch load ;; x ;; i ;; i ;; value\n"
        "    value = p.x[i];\n"
        "    //@stitch end\n"
        "    //@stitch early ;; i ;; i\n"
        "    //@stitch store ;; y ;; i ;; value\n"
        "    static_cast<float*>(p.y)[i] = value;\n"
        "    //@stitch end\n"
        "}\n";
    const auto kernelOf = [&](KernelStitcher::PortAccess reads) {
        KernelSource copy = annotatedKernel(text, "copy", {});
        copy.label = "copy";
        copy.block_threads = 64;
        copy.inputs = {{"x", "a", DataType::FP32, reads, 128}};
        copy.outputs = {{"y", "b", DataType::FP32, KernelStitcher::PortAccess::Elementwise, 128}};
        copy.scalars = {{"unsigned int", "n"}};
        return copy;
    };
    const KernelSource copy = kernelOf(KernelStitcher::PortAccess::Elementwise);
    ASSERT_EQ(copy.parameters.size(), 1u);
    EXPECT_EQ(copy.parameters.front().type, "const Params");
    EXPECT_EQ(copy.parameters.front().members, (std::vector<KernelStitcher::KernelParameter>{{"const float*", "x"}, {"void*", "y"}, {"unsigned int", "n"}}));

    const StitchedKernel alone = KernelStitcher::stitch({copy}, {});
    EXPECT_NE(alone.source.find("thor_copy(const Params p) {"), std::string::npos) << alone.source;
    EXPECT_EQ(count(alone.source, "setPacket"), 0u);
    ASSERT_EQ(alone.arguments.size(), 3u);
    for (const StitchedKernel::Argument& argument : alone.arguments) EXPECT_EQ(argument.of_struct, 0);
    EXPECT_FALSE(alone.arguments[1].absent);
    EXPECT_TRUE(alone.arguments[1].written);
    EXPECT_TRUE(alone.arguments[2].is_scalar);

    KernelSource before, after;
    before.label = after.label = "half";
    before.value = after.value = "{y} = 0.5f * {x};";
    before.inputs = {{"x", "in", DataType::FP32, KernelStitcher::PortAccess::Elementwise, 128}};
    before.outputs = {{"y", "a", DataType::FP32, KernelStitcher::PortAccess::Elementwise, 128}};
    after.inputs = {{"x", "b", DataType::FP32, KernelStitcher::PortAccess::Elementwise, 128}};
    after.outputs = {{"y", "out", DataType::FP32, KernelStitcher::PortAccess::Elementwise, 128}};
    const StitchedKernel fused = KernelStitcher::stitch({before, copy, after}, {});
    EXPECT_NE(fused.source.find("(const Params p, const float* fused0_x, float* fused2_y) {"), std::string::npos) << fused.source;
    ASSERT_EQ(fused.arguments.size(), 5u);
    EXPECT_TRUE(fused.arguments[0].absent);  // x and y are made and read inside: null in the struct
    EXPECT_TRUE(fused.arguments[1].absent);
    EXPECT_EQ(fused.arguments[3].of_struct, -1);
    EXPECT_EQ(count(fused.source, "value = p.x[i];"), 0u);
    EXPECT_EQ(count(fused.source, "[i] = value;"), 0u);

    // In a form that reads x several times the annotated lines stay, and nothing is fused before it.
    const KernelSource twice = kernelOf(KernelStitcher::PortAccess::Other);
    EXPECT_EQ(count(KernelStitcher::stitch({twice, after}, {}).source, "value = p.x[i];"), 1u);
    EXPECT_FALSE(KernelStitcher::whyNotFused({before}, twice).empty());
}

// A loop's input and output may differ in size: the kernels before it are of the one and those after it of the other, each
// with its own rows.
TEST(KernelStitcher, ALoopTakesKernelsOfItsInputsSizeAndOfItsOutputs) {
    std::vector<KernelSource> sources;
    for (const FusableKernel& kernel : pairSumSequence(37)) sources.push_back(kernel.source);
    EXPECT_EQ(KernelStitcher::groupSequence(sources, Grouping::Fused), (Groups{{0, 1, 2}}));
    const StitchedKernel both = KernelStitcher::stitch(sources, {});
    EXPECT_EQ(both.elements, 37u * 8);
    for (const char* const made : {"m", "s"}) EXPECT_FALSE(takes(both, made)) << made;
    for (const char* const kept : {"p", "scale", "of_pair", "of_row", "q", "z"}) EXPECT_TRUE(takes(both, kept)) << kept;
    EXPECT_EQ(count(both.source, "fused0_r[static_cast<unsigned int>(slot * 4) / 16u]"), 1u) << both.source;
    EXPECT_EQ(count(both.source, "fused2_w[static_cast<unsigned int>(id * 4) / 8u]"), 1u) << both.source;
    // On either side alone the rows are the same.
    EXPECT_EQ(count(KernelStitcher::stitch({sources[0], sources[1]}, {}).source, "/ 16u]"), 1u);
    EXPECT_EQ(count(KernelStitcher::stitch({sources[1], sources[2]}, {}).source, "/ 8u]"), 1u);

    // On one side they are of one size still.
    for (const size_t side : {0u, 2u}) {
        std::vector<KernelSource> other = sources;
        other[side].inputs.push_back({"c", "other", DataType::FP32, KernelStitcher::PortAccess::Elementwise, 8});
        EXPECT_THROW((void)KernelStitcher::stitch(other, {}), std::invalid_argument) << side;
    }
}

// Where a kernel's elements are in a tensor it does not go through in turn.
// A loop that reads some element of its input beside the ones it has: what makes the input is run for it there too, and stores
// nothing.
TEST(KernelStitcher, APeekMakesTheInputAndStoresNothing) {
    const std::string text =
        "// Each value from the first.\n"
        "__global__ void __launch_bounds__(64) fromTheFirst(const float* __restrict__ x, float* __restrict__ y) {\n"
        "    const unsigned int id = blockIdx.x * 64 + threadIdx.x;\n"
        "    float first;\n"
        "    //@stitch peek ;; x ;; 0 ;; first\n"
        "    first = x[0];\n"
        "    //@stitch end\n"
        "    float value;\n"
        "    //@stitch hold ;; x ;; 1\n"
        "    float held[1];\n"
        "    //@stitch end\n"
        "    //@stitch fetch ;; x ;; 0 ;; true ;; id\n"
        "    held[0] = x[id];\n"
        "    //@stitch end\n"
        "    //@stitch use ;; x ;; 0 ;; id ;; value\n"
        "    value = held[0];\n"
        "    //@stitch end\n"
        "    y[id] = value - first;\n"
        "}\n";
    KernelSource before, own = annotatedKernel(text, "fromTheFirst", {});
    before.label = "scale";
    before.value = "{y} = {a} * {s};";
    before.channels = 8;
    before.inputs = {{"a", "a", DataType::FP32, PortAccess::Elementwise, 128}, {"s", "s", DataType::FP32, PortAccess::Channel, 8}};
    before.outputs = {{"y", "m", DataType::FP32, PortAccess::Elementwise, 128}};
    own.label = "from_the_first";
    own.block_threads = 64;
    own.inputs = {{"x", "m", DataType::FP32, PortAccess::Elementwise, 128}};
    own.outputs = {{"y", "z", DataType::FP32, PortAccess::Other, 128}};
    const std::string alone = KernelStitcher::stitch({own}, {}).source;
    EXPECT_EQ(count(alone, "first = x[0];"), 1u);
    const std::string fused = KernelStitcher::stitch({before, own}, {"m"}).source;
    EXPECT_EQ(count(fused, "x[0]"), 0u);
    EXPECT_EQ(count(fused, "// scale"), 2u);        // for the first element, and for the thread's
    EXPECT_EQ(count(fused, "= stored_packet"), 1u);  // for the thread's alone
    EXPECT_EQ(count(fused, "@stitch"), 0u);
}

TEST(KernelStitcher, AMapIsTheStepsOfItsAxes) {
    using KernelStitcher::IndexMap;
    using KernelStitcher::indexMapOf;
    using Steps = std::vector<IndexMap::Step>;
    EXPECT_EQ(indexMapOf({{6, 40}, {4, 10}, {10, 1}}).steps, (Steps{{1, 240, 1}}));                     // all of a tensor: one step
    EXPECT_EQ(indexMapOf({{6, 1}, {40, 0}}).steps, (Steps{{40, 6, 1}}));                               // a value a row
    EXPECT_EQ(indexMapOf({{3, 80}, {2, 0}, {5, 16}, {2, 0}, {16, 1}}).steps, (Steps{{1, 16, 1}, {32, 5, 16}, {320, 3, 80}}));  // repeated 2 x 2
    EXPECT_EQ(indexMapOf({{6, 40}, {16, 1}}, 8), (IndexMap{8, {{1, 16, 1}, {16, 6, 40}}}));           // a part of each slice
    EXPECT_TRUE(indexMapOf({{4, 0}, {1, 7}}).steps.empty());
    EXPECT_TRUE(KernelStitcher::isOnePlaceEach(indexMapOf({{6, 40}, {16, 1}}, 8), 96));
    EXPECT_FALSE(KernelStitcher::isOnePlaceEach(indexMapOf({{6, 1}, {16, 0}}), 96));
}

// The copy of an input into a concatenation is a kernel in any loop: it goes into the loop of what makes the input, at a slot
// that is whole there too, and nothing that reads the whole concatenation joins it.
TEST(KernelStitcher, ASpansCopyIsWrittenByWhatMakesIt) {
    KernelSource scale, after;
    scale.label = "scale";
    scale.value = "{y} = 2.0f * {x};";
    scale.inputs = {{"x", "a", DataType::BF16, PortAccess::Elementwise, 6 * 24}};
    scale.outputs = {{"y", "m", DataType::BF16, PortAccess::Elementwise, 6 * 24}};
    for (const auto& [offset, slot] : {std::pair<uint64_t, uint32_t>{8, 8}, {4, 4}, {3, 1}}) {
        SCOPED_TRACE(offset);
        const KernelSource copy = fusableSpanCopy("m", DataType::BF16, "whole", DataType::BF16, {.slices = 6, .slice = 40, .offset = offset, .span = 24}, /*apart=*/false).source;
        const StitchedKernel one = KernelStitcher::stitch({scale, copy}, {});
        EXPECT_EQ(one.elements, 6u * 24);
        EXPECT_EQ(one.elements_per_slot, slot);
        EXPECT_FALSE(takes(one, "m"));
        EXPECT_EQ(count(one.source, "(static_cast<unsigned int>(at) % 24u) + ((static_cast<unsigned int>(at) / 24u) * 40u) + " + std::to_string(offset) + "u"), 1u) << one.source;
        for (const StitchedKernel::Argument& argument : one.arguments)
            if (argument.name == "whole") {
                EXPECT_TRUE(argument.written);
                EXPECT_EQ(argument.elements, 6u * 40);
                EXPECT_EQ(argument.alignment_bytes, 2 * slot);
            }
        after.label = "after";
        after.value = "{y} = {x};";
        after.inputs = {{"x", "whole", DataType::BF16, PortAccess::Elementwise, 6 * 40}};
        after.outputs = {{"y", "z", DataType::BF16, PortAccess::Elementwise, 6 * 40}};
        EXPECT_NE(KernelStitcher::whyNotFused({scale, copy}, after), "");
    }
    // In the backward it is the first: what reads the input's gradient reads it in its place.
    KernelSource gate = scale;
    gate.inputs = {{"x", "dm", DataType::BF16, PortAccess::Elementwise, 6 * 24}};
    gate.outputs = {{"y", "da", DataType::BF16, PortAccess::Elementwise, 6 * 24}};
    const StitchedKernel backward = KernelStitcher::stitch({fusableSpanCopy("whole", DataType::BF16, "dm", DataType::BF16, {6, 40, 8, 24}, /*apart=*/true).source, gate}, {});
    EXPECT_FALSE(takes(backward, "dm"));
    EXPECT_EQ(backward.elements_per_slot, 8u);

    const auto withMap = [&](const KernelStitcher::IndexMap& map, uint64_t of_tensor) {
        KernelSource copy = fusableSpanCopy("m", DataType::BF16, "whole", DataType::BF16, {6, 40, 8, 24}, false).source;
        copy.outputs.front().map = map;
        copy.outputs.front().elements = of_tensor;
        return std::vector<KernelSource>{copy};
    };
    EXPECT_NO_THROW(KernelStitcher::validateSequence(withMap(KernelStitcher::indexMapOf({{6, 40}, {24, 1}}, 16), 240)));
    EXPECT_THROW(KernelStitcher::validateSequence(withMap(KernelStitcher::indexMapOf({{6, 40}, {24, 1}}, 17), 240)), std::invalid_argument);  // past the end
    EXPECT_THROW(KernelStitcher::validateSequence(withMap(KernelStitcher::indexMapOf({{6, 0}, {24, 1}}), 240)), std::invalid_argument);       // twice
    EXPECT_THROW(KernelStitcher::validateSequence(withMap(KernelStitcher::indexMapOf({{6, 20}, {24, 1}}), 240)), std::invalid_argument);      // over each other
    EXPECT_THROW((void)fusableSpanCopy("m", DataType::BF16, "whole", DataType::BF16, {6, 40, 20, 24}, false), std::invalid_argument);
    EXPECT_THROW((void)fusableSpanCopy("m", DataType::INT32, "whole", DataType::BF16, {6, 40, 8, 24}, false), std::invalid_argument);
}

// A dropout's text has the element's index and the layer's two numbers as they are, and its functions are at file scope once,
// however many dropouts there are.
TEST(KernelStitcher, ADropoutHasItsElementsIndexAndNumbers) {
    constexpr uint64_t kElements = 6 * 24;
    const KernelSource first = fusableDropOut("a", "m", DataType::BF16, kElements, "numbers", 0.25f).source;
    const KernelSource second = fusableDropOut("m", "z", DataType::BF16, kElements, "others", 0.5f).source;
    const StitchedKernel one = KernelStitcher::stitch({first, second}, {});
    EXPECT_EQ(one.elements_per_slot, 8u);
    EXPECT_FALSE(takes(one, "m"));
    EXPECT_EQ(count(one.source, "bool thor_dropout_keeps("), 1u) << one.source;
    EXPECT_EQ(count(one.source, "thor_dropout_keeps((static_cast<unsigned long long>(at) / 4ull * 4ull + 4ull | 3ull), "), 2u) << one.source;
    EXPECT_EQ(count(one.source, "const long long* "), 4u) << one.source;
    size_t numbers = 0;
    for (const StitchedKernel::Argument& argument : one.arguments) {
        if (argument.dtype != DataType::INT64) continue;
        ++numbers;
        EXPECT_EQ(argument.elements, 2u);
        EXPECT_EQ(argument.alignment_bytes, 8u);
    }
    EXPECT_EQ(numbers, 4u);

    // Everything is dropped: it needs no numbers.
    EXPECT_FALSE(takes(KernelStitcher::stitch({fusableDropOut("a", "m", DataType::BF16, kElements, "numbers", 1.0f).source}, {}), "numbers"));

    // An integer is one value for all elements, and read.
    KernelSource by_element = first;
    by_element.inputs[1].access = PortAccess::Elementwise;
    by_element.inputs[1].map = {};
    by_element.inputs[1].elements = kElements;
    EXPECT_THROW(KernelStitcher::validateSequence({by_element}), std::invalid_argument);
    KernelSource steps = first;
    steps.inputs[1].map = KernelStitcher::indexMapOf({{2, 1}, {kElements / 2, 0}});
    EXPECT_THROW(KernelStitcher::validateSequence({steps}), std::invalid_argument);
    EXPECT_THROW((void)fusableDropOut("a", "m", DataType::INT32, kElements, "numbers", 0.25f), std::invalid_argument);
    // Nothing but a dropout reads an integer.
    EXPECT_THROW((void)fusablePointwise("counts", Expression::outputs({{"y", Expression::input("x") * Expression::tensorRuntimeScalar("n", DataType::INT64, DataType::INT64)}}).physicalOutputs(),
                                        {{"x", {"a", DataType::FP32, kElements, {}}}, {"n", {"numbers", DataType::INT64, 2, KernelStitcher::IndexMap{}}}}, {{"y", {"b", DataType::FP32, kElements, {}}}}),
                 std::invalid_argument);
}

// A split's text stores each slot in the part it is of, and what joins the parts loads it from there. The whole is no tensor of
// either kernel. A slot is in one part, and in none half.
TEST(KernelStitcher, ASplitHasEachSlotInOnePart) {
    KernelSource scale;
    scale.label = "scale";
    scale.value = "{y} = 2.0f * {x};";
    scale.inputs = {{"x", "a", DataType::BF16, PortAccess::Elementwise, 6 * 40}};
    scale.outputs = {{"y", "whole", DataType::BF16, PortAccess::Elementwise, 6 * 40}};
    const auto splitAt = [](uint64_t at) {
        return SplitTensor{"whole", DataType::BF16, 6, 40, {{"first", DataType::BF16, 0, at}, {"second", DataType::BF16, at, 40 - at}}};
    };
    for (const auto& [at, slot] : {std::pair<uint64_t, uint32_t>{16, 8}, {12, 4}, {7, 1}}) {
        SCOPED_TRACE(at);
        const StitchedKernel split = KernelStitcher::stitch({scale, fusableSplit(splitAt(at), /*join=*/false).source}, {});
        EXPECT_EQ(split.elements_per_slot, slot);
        EXPECT_FALSE(takes(split, "whole"));
        EXPECT_EQ(count(split.source, "if (fused1_part0_has)"), 1u) << split.source;
        EXPECT_EQ(count(split.source, "if (fused1_part1_has)"), 1u) << split.source;
        for (const StitchedKernel::Argument& argument : split.arguments)
            if (argument.name == "second") {
                EXPECT_TRUE(argument.written);
                EXPECT_EQ(argument.elements, 6 * (40 - at));
                EXPECT_EQ(argument.alignment_bytes, 2 * slot);
            }
    }
    KernelSource gate = scale;
    gate.inputs.front().tensor = "whole";
    gate.outputs.front().tensor = "z";
    const StitchedKernel joined = KernelStitcher::stitch({fusableSplit(splitAt(16), /*join=*/true).source, gate}, {});
    EXPECT_FALSE(takes(joined, "whole"));
    EXPECT_TRUE(takes(joined, "first") && takes(joined, "second"));
    EXPECT_EQ(joined.elements_per_slot, 8u);
    // What reads one part alone has other elements than the split.
    KernelSource after = scale;
    after.inputs = {{"x", "first", DataType::BF16, PortAccess::Elementwise, 6 * 16}};
    after.outputs = {{"y", "z", DataType::BF16, PortAccess::Elementwise, 6 * 16}};
    EXPECT_NE(KernelStitcher::whyNotFused({scale, fusableSplit(splitAt(16), false).source}, after), "");

    KernelSource wrong = fusableSplit(splitAt(16), false).source;
    wrong.outputs[1].part.span = 25;  // past the slice
    EXPECT_THROW(KernelStitcher::validateSequence({wrong}), std::invalid_argument);
    SplitTensor gap = splitAt(16);
    gap.parts[1].offset = 17;
    EXPECT_THROW((void)fusableSplit(gap, false), std::invalid_argument);
    gap.parts.pop_back();
    EXPECT_THROW((void)fusableSplit(gap, false), std::invalid_argument);
}

// Where the channels keep a slot under 16 bytes, a thread of a large launch takes as many slots as make 16, each of them loaded
// before the first is stored. A small launch, or one of whole packets, has a thread a slot.
TEST(KernelStitcher, AThreadTakesSeveralNarrowSlotsOfALargeLaunch) {
    const auto scaled = [](uint64_t rows, uint64_t channels, DataType dtype) {
        KernelSource scale;
        scale.label = "scale";
        scale.value = "{y} = {x} * {s};";
        scale.channels = channels;
        scale.inputs = {{"x", "a", dtype, PortAccess::Elementwise, rows * channels}, {"s", "s", DataType::FP32, PortAccess::Channel, channels}};
        scale.outputs = {{"y", "b", dtype, PortAccess::Elementwise, rows * channels}};
        return KernelStitcher::stitch({scale}, {});
    };
    struct Case {
        uint64_t rows, channels;
        DataType dtype;
        uint32_t slot, slots_per_thread;
    };
    for (const Case& c : std::vector<Case>{{200000, 20, DataType::BF16, 4, 2}, {200000, 6, DataType::BF16, 2, 4}, {200000, 5, DataType::FP32, 1, 4}, {200000, 7, DataType::FP8_E4M3, 1, 8},
                                           {1000000, 7, DataType::FP8_E4M3, 1, 16}, {1000, 6, DataType::BF16, 2, 1}, {1000000, 16, DataType::BF16, 8, 1}}) {
        SCOPED_TRACE(std::to_string(c.rows) + " x " + std::to_string(c.channels) + " " + TensorDescriptor::getElementTypeName(c.dtype));
        const StitchedKernel kernel = scaled(c.rows, c.channels, c.dtype);
        EXPECT_EQ(kernel.elements_per_slot, c.slot);
        EXPECT_EQ(kernel.slots_per_thread, c.slots_per_thread);
        EXPECT_EQ(count(kernel.source, "      // scale\n"), c.slots_per_thread);
        EXPECT_LT(kernel.source.rfind(" = *reinterpret_cast<const "), kernel.source.find("stored_packet;"));  // the last load, the first store
    }
}

TEST(KernelStitcher, RefusesWhatIsNoSequence) {
    Sequence sequence(DataType::BF16);
    sequence.convolution();
    sequence.add();
    std::vector<KernelSource> sources = sequence.sources();
    EXPECT_NO_THROW(KernelStitcher::validateSequence(sources));
    std::vector<KernelSource> reversed = {sources[1], sources[0]};
    EXPECT_THROW(KernelStitcher::validateSequence(reversed), std::invalid_argument);  // t0 read before it is made
    std::vector<KernelSource> twice = {sources[0], sources[0]};
    EXPECT_THROW(KernelStitcher::validateSequence(twice), std::invalid_argument);
    std::vector<KernelSource> other_dtype = sources;
    other_dtype[1].inputs[0].dtype = DataType::FP32;
    EXPECT_THROW(KernelStitcher::validateSequence(other_dtype), std::invalid_argument);
    EXPECT_THROW((void)KernelStitcher::stitch({sources[1], sources[0]}, {}), std::invalid_argument);
    EXPECT_THROW((void)fusablePointwise("softmax", Expression::outputs({{"y", Expression::input("a").softmax()}}).physicalOutputs(), {{"a", sequence.rows("x")}},
                                        {{"y", sequence.rows("y")}}),
                 std::invalid_argument);
}

// In FP32 nothing is rounded between the kernels, so fused or not the bits are the same.
TEST(StitchedKernels, FusedIsWhatItsKernelsComputeInTurn) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
        Sequence sequence(dtype);
        sequence.convolution();
        sequence.relu();
        sequence.convolution();
        sequence.add();
        sequence.scale();
        sequence.relu();
        const std::set<std::string> stored = {"t2", sequence.last};
        std::map<std::string, std::vector<float>> want;
        for (const Grouping grouping : {Grouping::Separate, Grouping::SensitiveAlone, Grouping::Fused}) {
            const StitchedKernels kernels(sequence.kernels, stored, grouping, /*at_limit=*/false, stream);
            EXPECT_EQ(kernels.kernels().size(), grouping == Grouping::Separate ? 6u : grouping == Grouping::SensitiveAlone ? 4u : 2u);
            const std::unordered_map<std::string, Tensor> tensors = tensorsFor(kernels, stream);
            kernels.run(tensors, stream);
            for (const std::string& name : stored) {
                const std::vector<float> got = valuesOf(tensors.at(name), stream);
                if (grouping == Grouping::Separate) {
                    want[name] = got;
                    continue;
                }
                size_t differ = 0;
                for (size_t i = 0; i < got.size(); ++i) {
                    const float allowed = dtype == DataType::FP32 ? 0.0f : 0.05f * (1.0f + std::fabs(want[name][i]));
                    if (!(std::fabs(got[i] - want[name][i]) <= allowed)) ++differ;
                }
                EXPECT_EQ(differ, 0u) << name << ", grouping " << static_cast<int>(grouping);
            }
        }
    }
}

// In every form of the kernel, and to the bit: x is rounded where the norm reads it, and a ReLU of a value rounded is the
// value's ReLU rounded.
TEST(StitchedKernels, AFusedNormIsWhatItsKernelsComputeInTurn) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    for (const auto& [norm, centered, samples] : {std::tuple<const char*, bool, uint64_t>{"LayerNorm", true, 1}, {"RMSNorm", false, 1}, {"AdaptiveLayerNorm", true, 3}}) {
        const std::set<std::string> read_after = centered ? std::set<std::string>{"z", "mean", "inv_std"} : std::set<std::string>{"z", "inv_std"};
        for (const DataType dtype : {DataType::BF16, DataType::FP32}) {
            for (const uint64_t features : {8u, 48u, 768u, 2048u, 8192u, 40000u, 100u, 3001u}) {
                for (const std::set<std::string>& between : {std::set<std::string>{}, std::set<std::string>{"x", "y"}}) {
                    SCOPED_TRACE(std::string(norm) + ", " + TensorDescriptor::getElementTypeName(dtype) + ", " + std::to_string(features) + " features, " +
                                 std::to_string(between.size()) + " kept between");
                    std::set<std::string> stored = read_after;
                    stored.insert(between.begin(), between.end());
                    const std::vector<FusableKernel> sequence = normSequence(dtype, 21, features, centered, samples);
                    std::map<std::string, std::vector<float>> want;
                    for (const Grouping grouping : {Grouping::Separate, Grouping::Fused}) {
                        const StitchedKernels kernels(sequence, stored, grouping, /*at_limit=*/false, stream);
                        const bool fused = grouping == Grouping::Fused;
                        const bool reads_once = sequence[1].source.inputs[0].access == KernelStitcher::PortAccess::Elementwise;
                        EXPECT_EQ(kernels.kernels().size(), !fused ? 3u : reads_once ? 1u : 2u);
                        const std::unordered_map<std::string, Tensor> tensors = tensorsFor(kernels, stream);
                        kernels.run(tensors, stream);
                        for (const std::string& name : stored) {
                            const std::vector<float> got = valuesOf(tensors.at(name), stream);
                            if (!fused) want[name] = got;
                            size_t differ = 0;
                            for (size_t i = 0; i < got.size(); ++i) differ += got[i] == want.at(name)[i] ? 0 : 1;  // NaN: not written
                            EXPECT_EQ(differ, 0u) << name << (fused ? ", fused" : ", apart");
                        }
                    }
                }
            }
        }
    }
}

// The passes that sum a normalization's rows, with what makes the rows, which is stored too: the partials are those of the rows as
// they were made, in FP32.
TEST(StitchedKernels, ANormsSumsAreOfWhatIsMadeInTheirKernel) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    struct Shape {
        uint64_t samples, rows, channels, groups;  // groups 0: a channel's own statistics
    };
    for (const Shape& shape : {Shape{1, 40000, 64, 0}, Shape{1, 3001, 24, 0}, Shape{1, 500, 7, 0}, Shape{3, 1025, 32, 0}, Shape{2, 4096, 256, 32}}) {
        for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
            SCOPED_TRACE(TensorDescriptor::getElementTypeName(dtype) + ", " + std::to_string(shape.samples) + " x " + std::to_string(shape.rows) + " x " + std::to_string(shape.channels) + ", groups " +
                         std::to_string(shape.groups));
            const BatchNormKernelPlan plan = shape.groups != 0    ? planGroupNormKernels(dtype, shape.samples, shape.rows, shape.channels, shape.groups, 0)
                                             : shape.samples != 1 ? planInstanceNormKernels(dtype, shape.samples, shape.rows, shape.channels, 0)
                                                                  : planBatchNormKernels(dtype, shape.rows, shape.channels, 0);
            const uint64_t elements = shape.samples * shape.rows * shape.channels;
            FusableKernel scale;
            scale.source.label = "scale";
            scale.source.channels = shape.channels;
            scale.source.value = "{m} = {a} * {s} + {b};";
            scale.source.inputs = {{"a", "a", dtype, PortAccess::Elementwise, elements}, {"s", "s", DataType::FP32, PortAccess::Channel, shape.channels}, {"b", "b", dtype, PortAccess::Elementwise, elements}};
            scale.source.outputs = {{"m", "m", dtype, PortAccess::Elementwise, elements}};
            const FusableKernel statistics = fusableBatchNormStatistics(plan, {.x = "m", .partial_mean = "first", .partial_m2 = "second"});
            const FusableKernel backward = fusableBatchNormBackwardSums(
                plan, {.x = "x", .dy = "m", .gamma = "gamma", .beta = "beta", .mean = "mean", .inv_std = "inv_std", .partial_g = "first", .partial_gx = "second"});
            for (const FusableKernel* const sums : {&statistics, &backward}) {
                std::map<std::string, std::vector<float>> want;
                for (const Grouping grouping : {Grouping::Separate, Grouping::Fused}) {
                    const bool fused = grouping == Grouping::Fused;
                    const StitchedKernels kernels({scale, *sums}, {"m"}, grouping, /*at_limit=*/false, stream);
                    EXPECT_EQ(kernels.kernels().size(), fused ? 1u : 2u);
                    const std::unordered_map<std::string, Tensor> tensors = tensorsFor(kernels, stream);
                    kernels.run(tensors, stream);
                    for (const std::string name : {"m", "first", "second"}) {
                        const std::vector<float> got = valuesOf(tensors.at(name), stream);
                        if (!fused) want[name] = got;
                        double difference = 0.0, size = 0.0;
                        for (size_t i = 0; i < got.size(); ++i) {
                            difference += std::pow(static_cast<double>(got[i]) - want.at(name)[i], 2);  // NaN: not written
                            size += std::pow(static_cast<double>(want.at(name)[i]), 2);
                        }
                        EXPECT_GT(size, 0.0) << name;
                        EXPECT_LE(std::sqrt(difference / size), name == "m" ? 0.0 : dtype == DataType::FP32 ? 1e-4 : 1e-2) << sums->source.label << ", " << name << (fused ? ", fused" : ", apart");
                    }
                }
            }
        }
    }
}

// Tensors written in their places in a concatenation, and read there, by the kernels beside them: with one launch each and as
// one, in packets and in single elements. What is not of the span is not touched.
TEST(StitchedKernels, ASpanIsWrittenAndReadInItsPlace) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    struct Case {
        DataType input, whole;
        ConcatenatedSpan span;
    };
    for (const Case& c : std::vector<Case>{{DataType::FP32, DataType::FP32, {37, 40, 16, 24}},
                                           {DataType::BF16, DataType::BF16, {37, 40, 16, 24}},
                                           {DataType::FP32, DataType::BF16, {37, 40, 0, 8}},
                                           {DataType::FP32, DataType::FP32, {1, 5000, 1000, 4000}},
                                           {DataType::BF16, DataType::FP32, {500, 28, 12, 4}},
                                           {DataType::FP32, DataType::BF16, {500, 33, 3, 7}},
                                           {DataType::BF16, DataType::BF16, {100001, 24, 6, 6}},
                                           {DataType::FP32, DataType::FP32, {70001, 9, 2, 5}}}) {
        SCOPED_TRACE(std::to_string(c.span.slices) + " slices of " + std::to_string(c.span.slice) + ", " + std::to_string(c.span.span) + " from " + std::to_string(c.span.offset) + ", " +
                     TensorDescriptor::getElementTypeName(c.input) + " in " + TensorDescriptor::getElementTypeName(c.whole));
        const uint64_t elements = c.span.slices * c.span.span;
        const auto halved = [&](const std::string& from, const std::string& to) {
            FusableKernel half;
            half.source.label = "half";
            half.source.value = "{y} = 0.5f * {x};";
            half.source.inputs = {{"x", from, c.input, PortAccess::Elementwise, elements}};
            half.source.outputs = {{"y", to, c.input, PortAccess::Elementwise, elements}};
            return half;
        };
        for (const bool apart : {false, true}) {
            const std::vector<FusableKernel> sequence = apart ? std::vector<FusableKernel>{fusableSpanCopy("whole", c.whole, "m", c.input, c.span, true), halved("m", "z")}
                                                              : std::vector<FusableKernel>{halved("a", "m"), fusableSpanCopy("m", c.input, "whole", c.whole, c.span, false)};
            for (const Grouping grouping : {Grouping::Separate, Grouping::Fused}) {
                const StitchedKernels kernels(sequence, {apart ? "z" : "whole"}, grouping, /*at_limit=*/false, stream);
                EXPECT_EQ(kernels.kernels().size(), grouping == Grouping::Separate ? 2u : 1u);
                const std::unordered_map<std::string, Tensor> tensors = tensorsFor(kernels, stream);
                kernels.run(tensors, stream);
                const std::vector<float> from = valuesOf(tensors.at(apart ? "whole" : "a"), stream), got = valuesOf(tensors.at(apart ? "z" : "whole"), stream);
                size_t differ = 0;
                for (uint64_t i = 0; i < elements; ++i) {
                    const uint64_t place = i / c.span.span * c.span.slice + c.span.offset + i % c.span.span;
                    const float want = 0.5f * from[apart ? place : i], is = got[apart ? i : place];
                    differ += std::fabs(is - want) <= 0.01f * std::fabs(want) ? 0 : 1;  // NaN: not written
                }
                EXPECT_EQ(differ, 0u) << (apart ? "read" : "written") << ", grouping " << static_cast<int>(grouping);
                if (apart) continue;
                size_t touched = 0;
                for (uint64_t i = 0; i < got.size(); ++i)
                    if (const uint64_t in_slice = i % c.span.slice; in_slice < c.span.offset || in_slice >= c.span.offset + c.span.span) touched += std::isnan(got[i]) ? 0 : 1;
                EXPECT_EQ(touched, 0u);
            }
        }
    }
}

// A tensor split and put together again, with what makes the whole and what reads it in the split's kernels: every part's
// elements are in their places, converted to its dtype.
TEST(StitchedKernels, PartsAreWrittenAndReadInTheirPlaces) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    struct Case {
        DataType whole;
        uint64_t slices;
        std::vector<std::pair<DataType, uint64_t>> parts;  // and their spans
    };
    const DataType fp32 = DataType::FP32, bf16 = DataType::BF16;
    for (const Case& c : std::vector<Case>{{bf16, 6400, {{bf16, 64}, {bf16, 64}}}, {fp32, 37, {{fp32, 8}, {fp32, 40}, {fp32, 16}}}, {bf16, 501, {{fp32, 16}, {bf16, 48}}},
                                           {fp32, 1, {{fp32, 4000}, {fp32, 1096}}}, {bf16, 300, {{bf16, 3}, {bf16, 7}, {bf16, 1}, {bf16, 2}}}, {bf16, 100001, {{bf16, 12}, {bf16, 4}}}}) {
        SplitTensor split{"whole", c.whole, c.slices, 0, {}};
        for (const auto& [dtype, span] : c.parts) {
            split.parts.push_back({"p" + std::to_string(split.parts.size()), dtype, split.slice, span});
            split.slice += span;
        }
        SCOPED_TRACE(std::to_string(c.slices) + " slices of " + std::to_string(split.slice) + " in " + std::to_string(c.parts.size()) + ", " + TensorDescriptor::getElementTypeName(c.whole));
        const auto halved = [&](const std::string& from, const std::string& to) {
            FusableKernel half;
            half.source.label = "half";
            half.source.value = "{y} = 0.5f * {x};";
            half.source.inputs = {{"x", from, c.whole, PortAccess::Elementwise, c.slices * split.slice}};
            half.source.outputs = {{"y", to, c.whole, PortAccess::Elementwise, c.slices * split.slice}};
            return half;
        };
        std::set<std::string> stored;
        for (const SplitTensor::Part& part : split.parts) stored.insert(part.tensor);
        for (const Grouping grouping : {Grouping::Separate, Grouping::Fused}) {
            for (const bool join : {false, true}) {
                SCOPED_TRACE(std::string(join ? "joined" : "split") + (grouping == Grouping::Fused ? ", fused" : ", apart"));
                const StitchedKernels kernels(join ? std::vector<FusableKernel>{fusableSplit(split, true), halved("whole", "z")} : std::vector<FusableKernel>{halved("a", "whole"), fusableSplit(split, false)},
                                              join ? std::set<std::string>{"z"} : stored, grouping, /*at_limit=*/false, stream);
                EXPECT_EQ(kernels.kernels().size(), grouping == Grouping::Separate ? 2u : 1u);
                const std::unordered_map<std::string, Tensor> tensors = tensorsFor(kernels, stream);
                kernels.run(tensors, stream);
                const std::vector<float> all = valuesOf(tensors.at(join ? "z" : "a"), stream);
                size_t differ = 0;
                for (const SplitTensor::Part& part : split.parts) {
                    const std::vector<float> own = valuesOf(tensors.at(part.tensor), stream);
                    ASSERT_EQ(own.size(), c.slices * part.span);
                    for (uint64_t i = 0; i < own.size(); ++i) {
                        const float of_all = all[i / part.span * split.slice + part.offset + i % part.span], from = join ? own[i] : of_all, to = join ? of_all : own[i];
                        differ += std::fabs(to - 0.5f * from) <= 0.01f * std::fabs(from) ? 0 : 1;  // NaN: not written
                    }
                }
                EXPECT_EQ(differ, 0u);
            }
        }
    }
    // On each side of a loop: its input is of two parts, and so is its output.
    for (const uint64_t rows : {1u, 37u, 5000u}) {
        SCOPED_TRACE(rows);
        std::vector<FusableKernel> sequence = pairSumSequence(rows);
        sequence.front() = fusableSplit({"m", fp32, rows, 16, {{"p0", fp32, 0, 4}, {"p1", bf16, 4, 12}}}, /*join=*/true);
        sequence.back() = fusableSplit({"s", fp32, rows, 8, {{"s0", fp32, 0, 4}, {"s1", fp32, 4, 4}}}, /*join=*/false);
        const StitchedKernels kernels(sequence, {"s0", "s1"}, Grouping::Fused, /*at_limit=*/false, stream);
        EXPECT_EQ(kernels.kernels().size(), 1u);
        const std::unordered_map<std::string, Tensor> tensors = tensorsFor(kernels, stream);
        kernels.run(tensors, stream);
        const std::vector<float> p0 = valuesOf(tensors.at("p0"), stream), p1 = valuesOf(tensors.at("p1"), stream), s0 = valuesOf(tensors.at("s0"), stream), s1 = valuesOf(tensors.at("s1"), stream);
        const auto of = [&](uint64_t row, uint64_t e) { return e < 4 ? p0[row * 4 + e] : p1[row * 12 + e - 4]; };
        size_t differ = 0;
        for (uint64_t row = 0; row < rows; ++row)
            for (uint64_t e = 0; e < 8; ++e) differ += std::fabs((e < 4 ? s0[row * 4 + e] : s1[row * 4 + e - 4]) - (of(row, e) + of(row, e + 8))) <= 1e-5f ? 0 : 1;
        EXPECT_EQ(differ, 0u);
    }
}

// Dropout keeps the elements that DropOutMask.h's host reference keeps: by itself, with a kernel on each side of it, and on
// each side of a loop that has another number of elements there. Odd tensors too, of a slot of one element.
TEST(StitchedKernels, ADropoutKeepsTheSameElementsWhereverItIsFused) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const auto dropped = [](const std::vector<float>& x, float probability) {
        std::vector<float> y(x.size());
        for (uint64_t i = 0; i < x.size(); ++i)
            y[i] = dropOutKeeps(i, static_cast<uint64_t>(numberOf(0)), static_cast<uint64_t>(numberOf(1)), probability) ? x[i] * dropOutKeptScale(probability) : 0.0f;
        return y;
    };
    const auto expectValues = [](const std::vector<float>& got, const std::vector<float>& want) {
        ASSERT_EQ(got.size(), want.size());
        size_t differ = 0, kept = 0;
        for (size_t i = 0; i < want.size(); ++i) {
            differ += (got[i] == 0.0f) == (want[i] == 0.0f) && std::fabs(got[i] - want[i]) <= 0.01f * std::fabs(want[i]) + 1e-5f ? 0 : 1;  // NaN: not written
            kept += want[i] != 0.0f ? 1 : 0;
        }
        EXPECT_EQ(differ, 0u);
        EXPECT_GT(kept, 0u);
        EXPECT_LT(kept, want.size());
    };
    for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
        for (const uint64_t elements : {4096u, 1037u, 6000002u}) {
            SCOPED_TRACE(TensorDescriptor::getElementTypeName(dtype) + ", " + std::to_string(elements));
            const auto halved = [&](const std::string& from, const std::string& to) {
                FusableKernel half;
                half.source.label = "half";
                half.source.value = "{y} = 0.5f * {x};";
                half.source.inputs = {{"x", from, dtype, PortAccess::Elementwise, elements}};
                half.source.outputs = {{"y", to, dtype, PortAccess::Elementwise, elements}};
                return half;
            };
            const std::vector<FusableKernel> sequence = {halved("a", "m"), fusableDropOut("m", "d", dtype, elements, "numbers", 0.3f), halved("d", "z")};
            for (const Grouping grouping : {Grouping::Separate, Grouping::Fused}) {
                const StitchedKernels kernels(sequence, {"z"}, grouping, /*at_limit=*/false, stream);
                EXPECT_EQ(kernels.kernels().size(), grouping == Grouping::Separate ? 3u : 1u);
                const std::unordered_map<std::string, Tensor> tensors = tensorsFor(kernels, stream);
                kernels.run(tensors, stream);
                std::vector<float> want = valuesOf(tensors.at("a"), stream);
                for (float& value : want) value *= 0.25f;
                expectValues(valuesOf(tensors.at("z"), stream), dropped(want, 0.3f));
            }
            // A dropout within an expression, as FullyConnected has its own.
            const Expression y = (Expression::input("x") * Expression(0.5)).dropout(Expression::tensorRuntimeScalar("seed", DataType::INT64, DataType::INT64),
                                                                                  Expression::tensorRuntimeScalar("sequence", DataType::INT64, DataType::INT64), 0.3) * Expression(0.5);
            const auto number = [](uint64_t place) { return FusableTensor{"numbers", DataType::INT64, 2, KernelStitcher::IndexMap{place, {}}}; };
            const FusableKernel own = fusablePointwise("own", Expression::outputs({{"y", y}}).physicalOutputs(),
                                                       {{"x", {"m", dtype, elements, {}}}, {"seed", number(0)}, {"sequence", number(1)}}, {{"y", {"z", dtype, elements, {}}}});
            EXPECT_TRUE(own.source.sensitive);
            for (const std::vector<FusableKernel>& kernels_of : {std::vector<FusableKernel>{own}, std::vector<FusableKernel>{halved("a", "m"), own}}) {
                const StitchedKernels kernels(kernels_of, {"z"}, Grouping::Fused, /*at_limit=*/false, stream);
                ASSERT_EQ(kernels.kernels().size(), 1u);
                const std::unordered_map<std::string, Tensor> tensors = tensorsFor(kernels, stream);
                kernels.run(tensors, stream);
                std::vector<float> want = valuesOf(tensors.at(kernels_of.size() == 1 ? "m" : "a"), stream);
                for (float& value : want) value *= kernels_of.size() == 1 ? 0.25f : 0.125f;
                expectValues(valuesOf(tensors.at("z"), stream), dropped(want, 0.3f));
            }
        }
    }
    for (const uint64_t rows : {1u, 37u, 5000u}) {
        SCOPED_TRACE(rows);
        constexpr uint64_t kChannels = 8;
        std::vector<FusableKernel> sequence = pairSumSequence(rows);
        sequence.front() = fusableDropOut("p", "m", DataType::FP32, 2 * rows * kChannels, "numbers", 0.3f);
        sequence.back() = fusableDropOut("s", "z", DataType::FP32, rows * kChannels, "numbers", 0.3f);
        const StitchedKernels kernels(sequence, {"z"}, Grouping::Fused, /*at_limit=*/false, stream);
        EXPECT_EQ(kernels.kernels().size(), 1u);
        const std::unordered_map<std::string, Tensor> tensors = tensorsFor(kernels, stream);
        kernels.run(tensors, stream);
        const std::vector<float> kept = dropped(valuesOf(tensors.at("p"), stream), 0.3f);
        std::vector<float> sums(rows * kChannels);
        for (uint64_t i = 0; i < kept.size(); ++i) sums[i / (2 * kChannels) * kChannels + i % kChannels] += kept[i];
        expectValues(valuesOf(tensors.at("z"), stream), dropped(sums, 0.3f));
    }
}

// A loop whose input is twice its output, with a kernel on each side of it.
TEST(StitchedKernels, KernelsOnBothSidesOfASumAreWhatTheyComputeInTurn) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    for (const uint64_t rows : {1u, 37u, 5000u}) {
        SCOPED_TRACE(rows);
        const std::vector<FusableKernel> sequence = pairSumSequence(rows);
        std::vector<float> want;
        for (const Grouping grouping : {Grouping::Separate, Grouping::Fused}) {
            const StitchedKernels kernels(sequence, {"z"}, grouping, /*at_limit=*/false, stream);
            EXPECT_EQ(kernels.kernels().size(), grouping == Grouping::Separate ? 3u : 1u);
            const std::unordered_map<std::string, Tensor> tensors = tensorsFor(kernels, stream);
            kernels.run(tensors, stream);
            const std::vector<float> got = valuesOf(tensors.at("z"), stream);
            if (grouping == Grouping::Separate) want = got;
            // The compiler may contract the multiplies and adds of one kernel that it cannot across two.
            size_t differ = 0;
            for (size_t i = 0; i < got.size(); ++i) differ += std::fabs(got[i] - want[i]) <= 1e-5f ? 0 : 1;  // NaN: not written
            EXPECT_EQ(differ, 0u) << "grouping " << static_cast<int>(grouping);
        }
    }
}

TEST(StitchedKernels, AFusedGradientIsWhatItsKernelsComputeInTurn) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Sequence sequence(DataType::FP32);
    sequence.convolutionGradient();
    sequence.reluGradient();
    std::vector<float> want;
    for (const Grouping grouping : {Grouping::Separate, Grouping::Fused}) {
        const StitchedKernels kernels(sequence.kernels, {sequence.last}, grouping, /*at_limit=*/false, stream);
        const std::unordered_map<std::string, Tensor> tensors = tensorsFor(kernels, stream);
        kernels.run(tensors, stream);
        const std::vector<float> got = valuesOf(tensors.at(sequence.last), stream);
        if (grouping == Grouping::Separate) want = got;
        EXPECT_EQ(got, want);
        const std::vector<float> result = valuesOf(tensors.at("result"), stream);
        for (size_t i = 0; i < got.size(); ++i)
            ASSERT_TRUE(result[i] > 0.0f || got[i] == 0.0f) << i;
    }
}

// A convolution's layer adds its bias unsqueezed to the sums' rank. Read as a value a row it is not one a channel.
TEST(StageFusion, AnInputIsReadThroughItsAxes) {
    const Expression x = Expression::input("x"), b = Expression::input("b");
    const StageFusion bias = fusionOf((x + b.unsqueeze({0})).relu(), DataType::BF16, {"b"});
    ASSERT_TRUE(bias.fusable()) << bias.why_not;
    const std::vector<KernelStitcher::KernelPort>& ports = bias.kernels[0].source.inputs;
    EXPECT_EQ(std::count_if(ports.begin(), ports.end(), [](const auto& port) { return port.access == KernelStitcher::PortAccess::Channel; }), 1);
    const StageFusion by_row = fusionOf(x + b.unsqueeze({1}), DataType::BF16, {"b"}, 8);
    ASSERT_TRUE(by_row.fusable()) << by_row.why_not;
    const std::vector<KernelStitcher::KernelPort>& row_ports = by_row.kernels[0].source.inputs;
    EXPECT_EQ(std::count_if(row_ports.begin(), row_ports.end(), [](const auto& port) { return port.access == KernelStitcher::PortAccess::Mapped; }), 1);
}

// An upsampling by whole factors is a broadcast between two reshapes: its kernel reads x where the broadcast repeats it.
TEST(StageFusion, ABroadcastIsReadWhereItRepeats) {
    const std::vector<uint64_t> small = {2, 5, 7, 16}, large = {2, 10, 21, 16};
    PhysicalOutputs outputs = Expression::outputs({{"y", (Expression::input("x").upsample({2, 3}) + Expression::input("lateral")).relu()}}).physicalOutputs();
    ASSERT_TRUE(lowerToGeneralFormsForTest(outputs, {{"x", small}, {"lateral", large}}));
    resolveOutputsDTypesInPlace(outputs, std::vector<DataType>(outputs.expr->numInputs(), DataType::BF16));
    const std::vector<PhysicalExecutionStage> stages = planStagesForTest(outputs);
    ASSERT_EQ(stages.size(), 1u);
    const auto payload = std::make_shared<CompiledEquation>();
    const CompiledExecutionStage stage(stages.front().expr, payload, stages.front().input_value_ids, stages.front().outputs);
    std::vector<StageFusionTensor> inputs(stage.expr.inputs.size());
    for (const NamedInput& input : stage.expr.inputs) {
        const std::string name = outputs.expr->inputs.at(stage.input_value_ids.at(input.slot)).name;
        inputs[input.slot] = {name, DataType::BF16, name == "x" ? small : large};
    }
    const StageFusion fusion = payload->stageFusion(stage, inputs, {{"y", DataType::BF16, large}});
    ASSERT_TRUE(fusion.fusable()) << fusion.why_not;
    size_t mapped = 0;
    for (const KernelStitcher::KernelPort& port : fusion.kernels[0].source.inputs) {
        if (port.tensor != "x") {
            EXPECT_EQ(port.access, KernelStitcher::PortAccess::Elementwise);
            continue;
        }
        ++mapped;
        EXPECT_EQ(port.access, KernelStitcher::PortAccess::Mapped);
        EXPECT_EQ(port.elements, 2u * 5 * 7 * 16);
        for (uint64_t i = 0; i < 2u * 10 * 21 * 16; ++i) {
            uint64_t at = port.map.offset;
            for (const KernelStitcher::IndexMap::Step& step : port.map.steps) at += i / step.inner % step.extent * step.stride;
            const uint64_t c = i % 16, column = i / 16 % 21, row = i / 16 / 21 % 10, n = i / 16 / 21 / 10;
            ASSERT_EQ(at, ((n * 5 + row / 2) * 7 + column / 3) * 16 + c) << i;
        }
    }
    EXPECT_EQ(mapped, 1u);
}

// A plan's own stages, asked for their kernels and joined, compute what the plan computes.
TEST(StageFusion, ThePlansStagesFused) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    ConvolutionSpatial2d spatial;
    spatial.pre_padding_h = spatial.post_padding_h = spatial.pre_padding_w = spatial.post_padding_w = 1;
    const Expression convolved = Expression::directConv2d(Expression::input("x"), Expression::input("filter"), Expression::input("bias"), spatial, 8);
    const Expression y = ((convolved + Expression::input("skip")) * Expression::input("scale")).relu();
    const FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);

    std::unordered_map<std::string, Tensor> inputs;
    uint64_t seed = 1;
    for (const auto& [name, dims] : std::map<std::string, std::vector<uint64_t>>{
             {"x", {2, 13, 14, 8}}, {"skip", {2, 13, 14, 8}}, {"filter", {8, 3, 3, 1}}, {"bias", {8}}, {"scale", {8}}}) {
        Tensor cpu(cpuPlacement, TensorDescriptor(DataType::FP32, dims));
        for (uint64_t i = 0; i < cpu.getTotalNumElements(); ++i) cpu.getMemPtr<float>()[i] = valueOf(1000 * seed + i);
        ++seed;
        Tensor gpu(gpuPlacement, TensorDescriptor(DataType::FP32, dims));
        gpu.copyFromAsync(cpu, stream);
        stream.synchronize();
        inputs.emplace(name, gpu);
    }
    const StampedExecutionPlan plan = equation.stamp(inputs, stream);
    plan.runOn(stream);
    const std::vector<float> want = valuesOf(plan.output("y"), stream);

    // The stages' values by their ids: the roots' tensors by name, the rest as they are made.
    const std::shared_ptr<CompiledOutputs> compiled = equation.compileForInputs(inputs);
    ASSERT_EQ(compiled->stages.size(), 2u);
    const PhysicalOutputs root = Expression::outputs({{"y", y}}).physicalOutputs();
    std::unordered_map<std::string, Tensor> tensors;
    std::map<uint32_t, std::vector<uint64_t>> dims_of;
    for (const NamedInput& input : root.expr->inputs) {
        tensors.emplace("v" + std::to_string(input.slot), inputs.at(input.name));
        dims_of[input.slot] = inputs.at(input.name).getDimensions();
    }
    std::vector<FusableKernel> sequence;
    std::string last;
    for (const CompiledExecutionStage& stage : compiled->stages) {
        std::vector<StageFusionTensor> stage_inputs, stage_outputs;
        std::vector<std::vector<uint64_t>> input_dims;
        for (const uint32_t id : stage.input_value_ids) {
            input_dims.push_back(dims_of.at(id));
            stage_inputs.push_back({"v" + std::to_string(id), DataType::FP32, dims_of.at(id)});
        }
        for (size_t o = 0; o < stage.outputs.size(); ++o) {
            const uint32_t id = stage.outputs[o].value_id;
            dims_of[id] = stage.payload->stageOutputDims(stage, o, input_dims);
            last = "v" + std::to_string(id);
            stage_outputs.push_back({last, stage.outputDType(o), dims_of[id]});
        }
        StageFusion fusion = stage.payload->stageFusion(stage, stage_inputs, stage_outputs);
        ASSERT_TRUE(fusion.fusable()) << fusion.why_not;
        for (FusableKernel& kernel : fusion.kernels) sequence.push_back(std::move(kernel));
    }
    const StitchedKernels fused(sequence, {last}, Grouping::Fused, /*at_limit=*/false, stream);
    ASSERT_EQ(fused.kernels().size(), 1u);
    tensors.emplace(last, Tensor(gpuPlacement, TensorDescriptor(DataType::FP32, {fused.tensors().at(last).elements})));
    fused.run(tensors, stream);
    EXPECT_EQ(valuesOf(tensors.at(last), stream), want);
}

TEST(StitchedKernels, AFusedSensitiveKernelIsTimedAndTheFastestTaken) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    clearStitchedKernelContestsForTests();
    Sequence sequence(DataType::BF16);
    sequence.convolution();
    sequence.add();
    sequence.relu();
    const std::set<std::string> stored = {sequence.last};
    const uint64_t before = stitchedKernelContestsTimed();
    const StitchedKernels kernels(sequence.kernels, stored, StitchedKernels::LastUses{{"x", 0}}, stream);
    EXPECT_EQ(stitchedKernelContestsTimed(), before + 1);
    ASSERT_EQ(kernels.units().size(), 1u);
    const std::vector<StitchedKernels::Timed>& timed = kernels.units()[0].timed;
    // The three groupings, and the fused one once more at the limit (where the register model knows the device).
    ASSERT_GE(timed.size(), 3u);
    EXPECT_LE(timed.size(), 4u);
    EXPECT_EQ(std::count_if(timed.begin(), timed.end(), [](const StitchedKernels::Timed& way) { return way.at_limit; }), static_cast<std::ptrdiff_t>(timed.size()) - 3);
    size_t chosen = 0;
    double least = std::numeric_limits<double>::infinity(), taken = 0.0;
    for (const StitchedKernels::Timed& way : timed) {
        EXPECT_EQ(way.failure, "");
        EXPECT_GT(way.microseconds, 0.0);
        least = std::min(least, way.microseconds);
        if (!way.chosen) continue;
        ++chosen;
        taken = way.microseconds;
        EXPECT_EQ(kernels.kernels().size(), way.grouping == Grouping::Fused ? 1u : way.grouping == Grouping::SensitiveAlone ? 2u : 3u);
    }
    EXPECT_EQ(chosen, 1u);
    EXPECT_LE(taken, least * (1.0 + StitchedKernels::kFewerKernelsTolerance) * 1.001);
    // Nothing with fewer kernels was as near, and nothing with as many was faster (the contests' own tie apart).
    const auto kernelsOf = [](const StitchedKernels::Timed& way) { return way.grouping == Grouping::Fused ? 1 : way.grouping == Grouping::SensitiveAlone ? 2 : 3; };
    const auto way_taken = std::find_if(timed.begin(), timed.end(), [](const StitchedKernels::Timed& way) { return way.chosen; });
    for (const StitchedKernels::Timed& way : timed) {
        if (kernelsOf(way) < kernelsOf(*way_taken)) {
            EXPECT_GT(way.microseconds, least * (1.0 + StitchedKernels::kFewerKernelsTolerance) * 0.999);
        } else if (kernelsOf(way) == kernelsOf(*way_taken)) {
            EXPECT_GE(way.microseconds, taken * 0.998);
        }
    }
    kernels.run(tensorsFor(kernels, stream), stream);
    stream.synchronize();

    // The same kernels again: the result is kept, and nothing but the chosen kernels is compiled, which these still hold.
    const uint64_t compiled = directConv1dModulesCompiled();
    const StitchedKernels again(sequence.kernels, stored, StitchedKernels::LastUses{{"x", 0}}, stream);
    EXPECT_EQ(stitchedKernelContestsTimed(), before + 1);
    EXPECT_EQ(directConv1dModulesCompiled(), compiled);
    EXPECT_TRUE(again.units()[0].cached);
    EXPECT_EQ(again.kernels().size(), kernels.kernels().size());
}

// Kernels compiled ahead on threads are the module cache's while they are held: compiling one of them then compiles
// nothing. Equal requests are one, and one that does not compile is left to its own compile, which throws. One after
// another (THOR_JIT_COMPILE_THREADS=1) the same.
TEST(DirectKernelsCompiledAhead, ACompileOfOneIsTheCachesAndAFailureIsItsOwn) {
    REQUIRE_CUDA_DEVICE();
    for (const char* threads : {"", "1"}) {
        SCOPED_TRACE(std::string("THOR_JIT_COMPILE_THREADS=") + threads);
        if (threads[0] == '\0') unsetenv("THOR_JIT_COMPILE_THREADS"); else setenv("THOR_JIT_COMPILE_THREADS", threads, 1);
        // Sources this process has not compiled.
        const std::string tag = "// " + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + threads + "\n";
        std::vector<DirectKernelsCompiledAhead::Request> requests;
        for (int k = 0; k < 6; ++k) {
            const std::string name = "compiled_ahead_" + std::to_string(k);
            requests.push_back({tag + "extern \"C\" __global__ void " + name + "(float* y) { y[threadIdx.x] = " + std::to_string(k) + ".0f; }\n", name, 0, 0, 128, 0});
        }
        requests.push_back(requests.front());
        requests.push_back({tag + "extern \"C\" __global__ void compiled_ahead_broken(float* y) { y[0] = undeclared; }\n", "compiled_ahead_broken", 0, 0, 128, 0});
        const uint64_t before = directConv1dModulesCompiled();
        {
            const DirectKernelsCompiledAhead ahead(requests);
            EXPECT_EQ(ahead.held(), 6u);
            EXPECT_EQ(ahead.compiled(), 6u);
            EXPECT_EQ(ahead.failed(), 1u);
            EXPECT_EQ(directConv1dModulesCompiled(), before + 6);
            for (int k = 0; k < 6; ++k) {
                const DirectKernelsCompiledAhead::Request& request = requests[k];
                DirectConv1dKernel kernel = compileDirectKernel(request.source, request.kernel_name, request.tensor_inputs, request.device_num, request.threads_per_block);
                EXPECT_FALSE(kernel.compiled) << request.kernel_name;
                releaseDirectKernel(kernel);
            }
            EXPECT_EQ(directConv1dModulesCompiled(), before + 6);
            const DirectKernelsCompiledAhead::Request& broken = requests.back();
            EXPECT_ANY_THROW((void)compileDirectKernel(broken.source, broken.kernel_name, broken.tensor_inputs, broken.device_num, broken.threads_per_block));
        }
        // Held no longer: compiled again.
        const DirectKernelsCompiledAhead::Request& first = requests.front();
        DirectConv1dKernel kernel = compileDirectKernel(first.source, first.kernel_name, first.tensor_inputs, first.device_num, first.threads_per_block);
        EXPECT_TRUE(kernel.compiled);
        releaseDirectKernel(kernel);
    }
    unsetenv("THOR_JIT_COMPILE_THREADS");
}

// A pass's kernels compiled ahead (StitchedKernels::CompiledAhead): the contest then compiles nothing more, and gives
// what it gives without. A contest decided before compiles its chosen way alone.
TEST(StitchedKernels, AContestOfKernelsCompiledAheadCompilesNothingMore) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    clearStitchedKernelContestsForTests();
    Sequence sequence(DataType::BF16);
    sequence.convolution();
    sequence.add();
    sequence.relu();
    const std::set<std::string> stored = {sequence.last};
    const StitchedKernels::LastUses last_uses{{"x", 0}};
    const uint64_t before = directConv1dModulesCompiled();
    std::optional<StitchedKernels::CompiledAhead> ahead;
    ahead.emplace(std::vector<StitchedKernels::CompiledAhead::Of>{{&sequence.kernels, &stored, &last_uses}}, 0);
    EXPECT_GE(ahead->compiled(), 3u);  // the three groupings' kernels at the least
    const uint64_t ahead_compiled = directConv1dModulesCompiled();
    EXPECT_EQ(ahead_compiled - before, ahead->compiled());
    const StitchedKernels kernels(sequence.kernels, stored, last_uses, stream);
    EXPECT_EQ(directConv1dModulesCompiled(), ahead_compiled);
    ASSERT_EQ(kernels.units().size(), 1u);
    EXPECT_FALSE(kernels.units()[0].cached);
    EXPECT_GE(kernels.units()[0].timed.size(), 3u);
    kernels.run(tensorsFor(kernels, stream), stream);
    stream.synchronize();
    ahead.reset();

    // Decided: what is compiled ahead is the chosen way's kernels, which `kernels` holds.
    const StitchedKernels::CompiledAhead again(std::vector<StitchedKernels::CompiledAhead::Of>{{&sequence.kernels, &stored, &last_uses}}, 0);
    EXPECT_EQ(again.compiled(), 0u);
}

// Of candidates, the index of the fastest: timed once a process, the second time from what was kept. One candidate is
// the answer without a contest; none is refused.
TEST(StitchedKernels, TheFastestOfCandidatesIsTimedOnceAProcess) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    clearStitchedKernelContestsForTests();
    Sequence one(DataType::BF16);
    one.relu();
    Sequence two(DataType::BF16);
    two.relu();
    two.add();
    const std::vector<std::vector<FusableKernel>> candidates = {one.kernels, two.kernels};
    const uint64_t before = stitchedKernelContestsTimed();
    const size_t fastest = StitchedKernels::fastestOf(candidates, {}, {}, stream);
    EXPECT_LT(fastest, candidates.size());
    EXPECT_EQ(stitchedKernelContestsTimed(), before + 1);
    EXPECT_EQ(StitchedKernels::fastestOf(candidates, {}, {}, stream), fastest);
    EXPECT_EQ(stitchedKernelContestsTimed(), before + 1);
    EXPECT_EQ(StitchedKernels::fastestOf({two.kernels}, {}, {}, stream), 0u);
    EXPECT_EQ(stitchedKernelContestsTimed(), before + 1);
    EXPECT_THROW((void)StitchedKernels::fastestOf({}, {}, {}, stream), std::invalid_argument);
}

// What the contest compiled, held by its caller (fastestOf's `keeps`): the chosen sequence made next, as one kernel, compiles
// nothing more. Without it the compile cache, which keeps a kernel only while something uses it, would compile it again.
TEST(StitchedKernels, TheFastestOfCandidatesKeepsWhatItCompiledForTheChosenOne) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    clearStitchedKernelContestsForTests();
    Sequence one(DataType::BF16);
    one.scale();
    one.relu();
    Sequence two(DataType::BF16);
    two.scale();
    two.relu();
    two.scale();
    const std::vector<std::vector<FusableKernel>> candidates = {one.kernels, two.kernels};
    DirectKernelsCompiledAhead keeps;
    const size_t fastest = StitchedKernels::fastestOf(candidates, {}, {}, stream, &keeps);
    ASSERT_LT(fastest, candidates.size());
    EXPECT_GE(keeps.held(), candidates.size());
    const uint64_t before = directConv1dModulesCompiled();
    const StitchedKernels chosen(candidates[fastest], {}, Grouping::Fused, /*at_limit=*/false, stream);
    EXPECT_EQ(chosen.kernels().size(), 1u);
    EXPECT_EQ(directConv1dModulesCompiled(), before);
}

TEST(StitchedKernels, KernelsWithNoSensitiveOneAreFusedUntimed) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Sequence sequence(DataType::BF16);
    sequence.add();
    sequence.scale();
    sequence.relu();
    const uint64_t before = stitchedKernelContestsTimed();
    const StitchedKernels kernels(sequence.kernels, {sequence.last}, StitchedKernels::LastUses{{"x", 0}}, stream);
    EXPECT_EQ(stitchedKernelContestsTimed(), before);
    EXPECT_EQ(kernels.kernels().size(), 1u);
    std::unordered_map<std::string, Tensor> tensors = tensorsFor(kernels, stream);
    tensors.erase("skip");
    EXPECT_THROW(kernels.run(tensors, stream), std::invalid_argument);
}

TEST(StitchedKernels, AFusedKernelKeepsTheBlocksOfItsSensitiveOne) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Sequence sequence(DataType::BF16);
    sequence.convolution();
    sequence.add();
    sequence.scale();
    const StitchedKernels alone(sequence.kernels, {sequence.last}, Grouping::Separate, /*at_limit=*/true, stream);
    const StitchedKernels fused(sequence.kernels, {sequence.last}, Grouping::Fused, /*at_limit=*/true, stream);
    const StitchedKernels::Kernel& kernel = fused.kernels().front();
    EXPECT_EQ(alone.kernels().front().register_limit, 0u);  // the limit is a fused kernel's
    if (kernel.register_limit == 0) GTEST_SKIP() << "The register model does not know this device.";
    EXPECT_LE(kernel.compiled.registers_per_thread, kernel.register_limit);
    EXPECT_GE(kernel.compiled.blocks_per_sm, alone.kernels().front().compiled.blocks_per_sm);
}

// The standard loop over fewer elements than a block has threads, a last block with fewer, and channels no slot holds whole.
TEST(StitchedKernels, StandardLoopOverOddTensors) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    for (const auto& [rows, channels] : {std::pair<uint64_t, uint64_t>{20011, 600}, {301, 7}, {5, 264}, {200003, 24}}) {
        const uint64_t elements = rows * channels;
        const std::vector<FusableKernel> sequence = {
            fusablePointwise("scale", Expression::outputs({{"y", Expression::input("a") * Expression::input("s")}}).physicalOutputs(),
                             {{"a", {"x", DataType::FP32, elements}}, {"s", {"scale", DataType::FP32, channels}}}, {{"y", {"t0", DataType::FP32, elements}}}, channels),
            fusablePointwise("shift", Expression::outputs({{"y", Expression::input("a") + Expression::input("s")}}).physicalOutputs(),
                             {{"a", {"t0", DataType::FP32, elements}}, {"s", {"shift", DataType::FP32, channels}}}, {{"y", {"y", DataType::FP32, elements}}}, channels)};
        const StitchedKernels kernels(sequence, {"y"}, StitchedKernels::LastUses{{"x", 0}}, stream);
        ASSERT_EQ(kernels.kernels().size(), 1u);
        const std::unordered_map<std::string, Tensor> values = tensorsFor(kernels, stream);
        kernels.run(values, stream);
        const std::vector<float> x = valuesOf(values.at("x"), stream), y = valuesOf(values.at("y"), stream);
        const std::vector<float> scale = valuesOf(values.at("scale"), stream), shift = valuesOf(values.at("shift"), stream);
        for (uint64_t i = 0; i < elements; ++i) ASSERT_NEAR(y[i], x[i] * scale[i % channels] + shift[i % channels], 1e-6) << rows << " x " << channels << ", element " << i;
    }
}

// The most registers with the same blocks an SM, by the model of an RTX 5090's register file.
TEST(StitchedKernels, RegistersOfTheSameBlocks) {
    constexpr DirectConvRegisterFile file{65536, 32};
    EXPECT_EQ(directConvRegistersOfSameBlocks(file, 72, 32, 24, 24), 80u);
    EXPECT_EQ(directConvRegistersOfSameBlocks(file, 127, 32, 16, 24), 128u);
    EXPECT_EQ(directConvRegistersOfSameBlocks(file, 151, 32, 12, 24), 168u);
    EXPECT_EQ(directConvRegistersOfSameBlocks(file, 151, 32, 11, 24), 0u);  // the device says otherwise
}

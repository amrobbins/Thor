// The kernel stitcher (Utilities/Expression/KernelStitcher.h, StitchedKernels.h): which kernels of a sequence become
// one, what the one's text holds, and, on a device, that it computes what its kernels compute one after another, and
// that a fused kernel with a sensitive one in it is timed against the other ways to run the same kernels.

#include "Utilities/Expression/AnnotatedKernels.h"
#include "Utilities/Expression/AutoDiff.h"
#include "Utilities/Expression/DirectConvNd.h"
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
#include "Utilities/TensorOperations/DeepLearning/LayerNormForward.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "gtest/gtest.h"
#include "test/Utilities/Expression/PlanningTestSupport.h"

#include <algorithm>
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
    EXPECT_EQ(std::count_if(row_ports.begin(), row_ports.end(), [](const auto& port) { return port.access == KernelStitcher::PortAccess::Row; }), 1);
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

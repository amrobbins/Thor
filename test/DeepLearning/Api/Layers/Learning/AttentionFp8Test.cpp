// Attention with block-scaled FP8 projections (Attention::Builder::fp8BlockScaling): the query, key, value and output
// projections' GEMMs run FP8 by the recipe, the scaled dot-product attention between them in the layer's dtype. Held
// against the same layer with no FP8, from the same seed: the first loss, each weight's gradient after one step, and
// the parameters after two. An inference-only placement quantizes the four weight matrices once.

#include "DeepLearning/Api/Data/Batch.h"
#include "DeepLearning/Api/Layers/Learning/Attention.h"
#include "DeepLearning/Api/Layers/Learning/FullyConnected.h"
#include "DeepLearning/Api/Layers/Loss/MeanSquaredError.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Network/StampedNetwork.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Parameter/PhysicalParameter.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/Stream.h"

#include "cuda_bf16.h"
#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace Impl = ThorImplementation;

namespace {

using Recipe = Impl::Expression::Fp8MatmulRecipe;

// Blackwell's 32-element UE8M0 block scales: compute capability 10 and up.
bool gpuRunsFp8BlockScales() {
    int count = 0;
    cudaDeviceProp prop;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0 && cudaGetDeviceProperties(&prop, 0) == cudaSuccess &&
           prop.major >= 10;
}

constexpr uint32_t kBatch = 8;
constexpr uint64_t kSequence = 24;  // B x T = 192 rows: not a multiple of the 128-row scale tile
constexpr uint64_t kFeatures = 64;
constexpr uint32_t kHeads = 4;
constexpr uint64_t kOut = 32;
const std::vector<std::string> kWeights = {"query_weights", "key_weights", "value_weights", "output_weights"};

std::vector<float> values(uint64_t count, uint64_t salt, float scale) {
    std::vector<float> v(count);
    for (uint64_t i = 0; i < count; ++i)
        v[i] = scale * std::sin(0.37f * static_cast<float>(i % 9973) + 1.3f * static_cast<float>(salt)) *
               (0.25f + static_cast<float>((i * 5 + salt) % 7) / 4.0f);
    return v;
}

Impl::Tensor hostBf16(const std::vector<uint64_t>& dimensions, uint64_t salt, float scale) {
    Impl::Tensor host(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU), Impl::TensorDescriptor(Impl::DataType::BF16, dimensions));
    const std::vector<float> v = values(host.getTotalNumElements(), salt, scale);
    for (size_t i = 0; i < v.size(); ++i)
        host.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16(v[i]);
    return host;
}

// A device tensor's elements (BF16 or FP32) as floats.
std::vector<float> read(const Impl::Tensor& device, Stream& stream) {
    Impl::Tensor host = device.clone(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU));
    host.copyFromAsync(device, stream);
    stream.synchronize();
    std::vector<float> v(host.getTotalNumElements());
    const bool bf16 = host.getDataType() == Impl::DataType::BF16;
    for (size_t i = 0; i < v.size(); ++i) {
        if (bf16)
            v[i] = __bfloat162float(host.getMemPtr<__nv_bfloat16>()[i]);
        else
            v[i] = host.getMemPtr<float>()[i];
    }
    return v;
}

double norm(const std::vector<float>& a) {
    double sum = 0.0;
    for (float v : a)
        sum += static_cast<double>(v) * v;
    return std::sqrt(sum);
}

// |a - b| / |b|, Frobenius; 1e30 where the sizes differ or a value is not finite.
double normalizedDifference(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size())
        return 1e30;
    double difference = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
            return 1e30;
        difference += (static_cast<double>(a[i]) - b[i]) * (static_cast<double>(a[i]) - b[i]);
    }
    return std::sqrt(difference) / std::max(norm(b), 1e-30);
}

long stores(const std::shared_ptr<Impl::StampedExecutionPlan>& plan) {
    if (plan == nullptr)
        return -1;
    const std::vector<std::string> kinds = plan->stageKindNames();
    return std::count(kinds.begin(), kinds.end(), std::string("Fp8BlockStore"));
}

std::string stagesOf(const std::shared_ptr<Impl::StampedExecutionPlan>& plan) {
    std::string all;
    if (plan != nullptr) {
        for (const std::string& kind : plan->stageKindNames())
            all += (all.empty() ? "" : " ") + kind;
    }
    return all;
}

// tokens [T, F] (BF16) -> self-attention (4 heads, biases; the recipe's projection GEMMs FP8) -> FullyConnected over the
// flattened [T x F] (plain BF16) -> "y" [kOut] (FP32); with a loss, MSE against labels and SGD.
struct Built {
    std::shared_ptr<Thor::Network> network;
    uint64_t attentionId = 0;
};

Built build(const std::string& name, const std::optional<Recipe>& recipe, bool withLoss) {
    const Impl::DataType bf16 = Impl::DataType::BF16;
    Built built;
    built.network = std::make_shared<Thor::Network>(name);
    Thor::Network& network = *built.network;
    network.setSeed(20261220);
    Thor::NetworkInput tokens = Thor::NetworkInput::Builder().network(network).name("tokens").dimensions({kSequence, kFeatures}).dataType(bf16).build();
    Thor::Attention::Builder attentionBuilder;
    attentionBuilder.network(network)
        .queryInput(tokens.getFeatureOutput().value())
        .keyInput(tokens.getFeatureOutput().value())
        .valueInput(tokens.getFeatureOutput().value())
        .numHeads(kHeads)
        .hasBias(true);
    if (recipe.has_value())
        attentionBuilder.fp8BlockScaling(recipe.value());
    Thor::Attention attention = attentionBuilder.build();
    built.attentionId = attention.getId();
    Thor::FullyConnected head = Thor::FullyConnected::Builder()
                                    .network(network)
                                    .featureInput(attention.getFeatureOutput().value())
                                    .numOutputFeatures(kOut)
                                    .hasBias(true)
                                    .noActivation()
                                    .build();
    Thor::NetworkOutput::Builder().network(network).name("y").inputTensor(head.getFeatureOutput().value()).dataType(Impl::DataType::FP32).build();
    if (withLoss) {
        Thor::NetworkInput labels = Thor::NetworkInput::Builder().network(network).name("labels").dimensions({kOut}).dataType(bf16).build();
        Thor::MSE loss = Thor::MSE::Builder()
                             .network(network)
                             .predictions(head.getFeatureOutput().value())
                             .labels(labels.getFeatureOutput().value())
                             .build();
        Thor::NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(Impl::DataType::FP32).build();
        (void)Thor::Sgd::Builder().network(network).initialLearningRate(1.0e-2f).decay(0.0f).momentum(0.0f).build();
    }
    return built;
}

std::shared_ptr<Impl::CustomLayer> attentionOf(const std::shared_ptr<Thor::PlacedNetwork>& placed, const Built& built) {
    return std::dynamic_pointer_cast<Impl::CustomLayer>(placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(built.attentionId));
}

struct TrainingRun {
    bool ran = false;
    double firstLoss = 0.0;
    std::map<std::string, std::vector<float>> initialParameters;  // the attention's, as its initializers left them
    std::map<std::string, std::vector<float>> gradients;          // each weight matrix's, after the first step
    std::map<std::string, Impl::DataType> gradientDataTypes;
    std::map<std::string, std::vector<float>> parameters;         // after two steps
    long forwardStores = -1;
    long backwardStores = -1;
    uint64_t weightQuantizations = 0;  // the weights' copies written before a forward
    std::string forwardStages, backwardStages;
};

TrainingRun train(const std::string& name, const std::optional<Recipe>& recipe) {
    TrainingRun run;
    const Built built = build(name, recipe, /*withLoss=*/true);
    std::shared_ptr<Thor::PlacedNetwork> placed = built.network->place(kBatch, false, std::vector<int32_t>{0}, 1);
    const std::shared_ptr<Impl::CustomLayer> attention = attentionOf(placed, built);
    EXPECT_NE(attention, nullptr);
    if (attention == nullptr)
        return run;
    Stream stream(0);
    for (const std::string& parameterName : attention->listParameters())
        run.initialParameters[parameterName] = read(attention->getParameter(parameterName)->getStorage().value(), stream);

    for (uint64_t batchIndex = 0; batchIndex < 2; ++batchIndex) {
        const Batch inputs(std::map<std::string, Impl::Tensor>{{"tokens", hostBf16({kBatch, kSequence, kFeatures}, 100 + batchIndex, 1.0f)},
                                                               {"labels", hostBf16({kBatch, kOut}, 200 + batchIndex, 0.5f)}});
        std::map<std::string, Impl::Tensor> outputs;
        std::map<std::string, Event> ready;
        Event done = placed->submitBatch(0, inputs, outputs, ready, /*isInferenceOnly=*/false);
        done.synchronize();
        placed->synchronize();
        if (batchIndex != 0)
            continue;
        const std::vector<float> loss = read(outputs.at("loss"), stream);
        for (float v : loss)
            run.firstLoss += v / static_cast<double>(loss.size());
        for (const std::string& weightsName : kWeights) {
            const std::shared_ptr<Impl::PhysicalParameter> weights = attention->getParameter(weightsName);
            if (weights == nullptr || !weights->hasOptimizer() || !weights->getOptimizer()->getWeightsGradient().has_value())
                continue;
            const Impl::Tensor gradient = weights->getOptimizer()->getWeightsGradient().value();
            run.gradientDataTypes[weightsName] = gradient.getDataType();
            run.gradients[weightsName] = read(gradient, stream);
        }
    }
    for (const std::string& parameterName : attention->listParameters())
        run.parameters[parameterName] = read(attention->getParameter(parameterName)->getStorage().value(), stream);
    const Impl::CustomLayer::StampedPlansForDiagnostics plans = attention->stampedPlansForDiagnostics();
    run.forwardStores = stores(plans.forward);
    run.backwardStores = stores(plans.backward);
    run.weightQuantizations = attention->fp8WeightQuantizationsForDiagnostics();
    run.forwardStages = stagesOf(plans.forward);
    run.backwardStages = stagesOf(plans.backward);
    run.ran = true;
    return run;
}

std::vector<float> infer(const std::shared_ptr<Thor::PlacedNetwork>& placed, uint64_t salt) {
    const Batch inputs(std::map<std::string, Impl::Tensor>{{"tokens", hostBf16({kBatch, kSequence, kFeatures}, salt, 1.0f)}});
    std::map<std::string, Impl::Tensor> outputs;
    std::map<std::string, Event> ready;
    Event done = placed->submitBatch(0, inputs, outputs, ready, /*isInferenceOnly=*/true);
    done.synchronize();
    placed->synchronize();
    Stream stream = Stream::getNextDownloadStream(0);
    return read(outputs.at("y"), stream);
}

}  // namespace

// The setting is kept, saved and restored; the builder refuses a width that is not a multiple of 16.
TEST(AttentionFp8, TheRecipeIsKeptSavedAndRestoredAndTheWidthsAreChecked) {
    const Recipe forwardOnly{.forward = true, .lhs_gradient = false, .rhs_gradient = false};
    const Built built = build("attention_fp8_settings", forwardOnly, /*withLoss=*/false);
    auto attention = std::dynamic_pointer_cast<Thor::Attention>(built.network->getTrainableLayer(0));
    ASSERT_NE(attention, nullptr);
    ASSERT_TRUE(attention->getFp8BlockScaling().has_value());
    EXPECT_TRUE(attention->getFp8BlockScaling()->forward);
    EXPECT_TRUE(!attention->getFp8BlockScaling()->lhs_gradient);
    EXPECT_TRUE(!attention->getFp8BlockScaling()->rhs_gradient);
    const nlohmann::json j = attention->architectureJson();
    ASSERT_TRUE(j.contains("fp8_block_scaling"));
    EXPECT_EQ(j.at("fp8_block_scaling"), (nlohmann::json{{"forward", true}, {"input_gradient", false}, {"weights_gradient", false}}));

    const uint32_t before = built.network->getNumTrainableLayers();
    std::shared_ptr<thor_file::TarReader> archiveReader;
    Thor::Attention::deserialize(archiveReader, j, built.network.get());
    ASSERT_EQ(built.network->getNumTrainableLayers(), before + 1);
    auto restored = std::dynamic_pointer_cast<Thor::Attention>(built.network->getTrainableLayer(before));
    ASSERT_NE(restored, nullptr);
    ASSERT_TRUE(restored->getFp8BlockScaling().has_value());
    EXPECT_TRUE(restored->getFp8BlockScaling()->forward);
    EXPECT_TRUE(!restored->getFp8BlockScaling()->lhs_gradient);
    EXPECT_TRUE(!restored->getFp8BlockScaling()->rhs_gradient);

    const Built plain = build("attention_fp8_settings_plain", std::nullopt, /*withLoss=*/false);
    auto plainAttention = std::dynamic_pointer_cast<Thor::Attention>(plain.network->getTrainableLayer(0));
    ASSERT_NE(plainAttention, nullptr);
    EXPECT_TRUE(!plainAttention->getFp8BlockScaling().has_value());
    EXPECT_TRUE(!plainAttention->architectureJson().contains("fp8_block_scaling"));

    // 40 features over 4 heads: a head dim of 10, a projection width of 40.
    Thor::Network network("attention_fp8_bad_width");
    Thor::NetworkInput tokens =
        Thor::NetworkInput::Builder().network(network).name("tokens").dimensions({kSequence, 40}).dataType(Impl::DataType::BF16).build();
    EXPECT_THROW(Thor::Attention::Builder()
                     .network(network)
                     .queryInput(tokens.getFeatureOutput().value())
                     .keyInput(tokens.getFeatureOutput().value())
                     .valueInput(tokens.getFeatureOutput().value())
                     .numHeads(kHeads)
                     .fp8BlockScaling(Recipe{})
                     .build(),
                 std::invalid_argument);
}

// The same attention with its projections' GEMMs FP8 and plain, from the same seed and batches: the first loss agrees to
// FP8's precision; each weight matrix's gradient is FP32 and agrees with the plain one's to FP8's precision (the FP8
// gradient GEMMs, and the FP8 forward they follow); the weights after two steps agree. With an FP8 forward only, the
// backward's GEMMs are the plain ones.
TEST(AttentionFp8, AnFp8AttentionTrainsAsThePlainOneDoes) {
    if (!gpuRunsFp8BlockScales())
        GTEST_SKIP() << "32-element UE8M0 block scales need compute capability 10 or later.";
    const TrainingRun plain = train("attention_fp8_plain", std::nullopt);
    ASSERT_TRUE(plain.ran);
    EXPECT_EQ(plain.forwardStores, 0);
    EXPECT_EQ(plain.backwardStores, 0);
    EXPECT_GT(plain.firstLoss, 0.0);
    std::printf("  plain: forward [%s]\n         backward [%s]\n", plain.forwardStages.c_str(), plain.backwardStages.c_str());

    const std::vector<std::pair<const char*, Recipe>> cases = {
        {"all three GEMMs FP8", Recipe{.forward = true, .lhs_gradient = true, .rhs_gradient = true}},
        {"FP8 forward only", Recipe{.forward = true, .lhs_gradient = false, .rhs_gradient = false}},
    };
    for (const auto& [name, recipe] : cases) {
        SCOPED_TRACE(name);
        const TrainingRun fp8 = train(std::string("attention_fp8_") + (recipe.lhs_gradient ? "all" : "forward"), recipe);
        ASSERT_TRUE(fp8.ran);
        std::printf("  %s: forward [%s]\n         backward [%s]\n", name, fp8.forwardStages.c_str(), fp8.backwardStages.c_str());
        // The forward quantizes the tokens once for the query, key and value projections (one tensor on three inputs), and
        // the attention's output for the output projection. The four weight matrices are quantized before the forward,
        // once a step (after the update before it), each in the copies the forward and the recipe's backward read.
        EXPECT_EQ(fp8.forwardStores, 2) << fp8.forwardStages;
        EXPECT_EQ(fp8.weightQuantizations, 2u);
        if (recipe.lhs_gradient)
            EXPECT_GE(fp8.backwardStores, 1) << fp8.backwardStages;
        else
            EXPECT_EQ(fp8.backwardStores, 0) << fp8.backwardStages;

        // The same weights to start from: the initializers' fans come through the FP8 copies.
        for (const auto& [parameterName, initial] : plain.initialParameters) {
            ASSERT_TRUE(fp8.initialParameters.contains(parameterName));
            EXPECT_EQ(fp8.initialParameters.at(parameterName), initial) << parameterName;
        }
        std::printf("  %s: first loss %.6g, plain %.6g\n", name, fp8.firstLoss, plain.firstLoss);
        EXPECT_NEAR(fp8.firstLoss, plain.firstLoss, 0.05 * plain.firstLoss);

        for (const std::string& weightsName : kWeights) {
            SCOPED_TRACE(weightsName);
            ASSERT_TRUE(plain.gradients.contains(weightsName));
            ASSERT_TRUE(fp8.gradients.contains(weightsName));
            EXPECT_EQ(fp8.gradientDataTypes.at(weightsName), Impl::DataType::FP32);
            EXPECT_GT(norm(plain.gradients.at(weightsName)), 0.0);
            const double difference = normalizedDifference(fp8.gradients.at(weightsName), plain.gradients.at(weightsName));
            std::printf("  %s: %s gradient against plain: %.3g\n", name, weightsName.c_str(), difference);
            EXPECT_LE(difference, 0.25);
        }
        // The weight matrices (the biases start at zero, so after two steps they are their two small updates).
        double worst = 0.0;
        for (const std::string& weightsName : kWeights) {
            ASSERT_TRUE(plain.parameters.contains(weightsName));
            ASSERT_TRUE(fp8.parameters.contains(weightsName));
            worst = std::max(worst, normalizedDifference(fp8.parameters.at(weightsName), plain.parameters.at(weightsName)));
        }
        std::printf("  %s: weights after two steps against plain: worst difference %.3g\n", name, worst);
        EXPECT_LE(worst, 2e-2);
    }
}

// Placed for inference only, the four weight matrices are quantized once: the forward stores four fewer copies than
// when they are quantized every batch (THOR_FP8_WEIGHT_COPIES=0), and gives the same output.
TEST(AttentionFp8, AnInferenceOnlyAttentionQuantizesItsWeightsOnce) {
    if (!gpuRunsFp8BlockScales())
        GTEST_SKIP() << "32-element UE8M0 block scales need compute capability 10 or later.";
    const Built built = build("attention_fp8_inference", Recipe{}, /*withLoss=*/false);
    std::shared_ptr<Thor::PlacedNetwork> once = built.network->place(kBatch, /*inferenceOnly=*/true, std::vector<int32_t>{0}, 1);
    setenv("THOR_FP8_WEIGHT_COPIES", "0", 1);
    std::shared_ptr<Thor::PlacedNetwork> everyBatch = built.network->place(kBatch, /*inferenceOnly=*/true, std::vector<int32_t>{0}, 1);
    unsetenv("THOR_FP8_WEIGHT_COPIES");
    const std::shared_ptr<Impl::CustomLayer> onceAttention = attentionOf(once, built);
    const std::shared_ptr<Impl::CustomLayer> everyBatchAttention = attentionOf(everyBatch, built);
    ASSERT_NE(onceAttention, nullptr);
    ASSERT_NE(everyBatchAttention, nullptr);
    const long onceStores = stores(onceAttention->stampedPlansForDiagnostics(/*evaluation=*/true).forward);
    const long everyBatchStores = stores(everyBatchAttention->stampedPlansForDiagnostics(/*evaluation=*/true).forward);
    EXPECT_EQ(everyBatchStores - onceStores, 4) << "every batch " << everyBatchStores << ", once " << onceStores;

    const std::vector<float> first = infer(once, 1);
    const std::vector<float> reference = infer(everyBatch, 1);
    std::printf("  attention weights quantized once against every batch: %.3g\n", normalizedDifference(first, reference));
    EXPECT_LE(normalizedDifference(first, reference), 1e-6);
    (void)infer(once, 2);
    EXPECT_EQ(onceAttention->fp8WeightQuantizationsForDiagnostics(), 1u);
    EXPECT_EQ(everyBatchAttention->fp8WeightQuantizationsForDiagnostics(), 0u);
}

// Where the recipe runs the forward and the input gradient FP8, only FP8 GEMMs read the projection weights: they are
// BF16 by default (FP16 activations included), and FP32, FP16 or BF16 when asked; the biases are in the layer's dtype.
// A plain GEMM reading them (an FP8 forward only, or no recipe) keeps them in the layer's dtype, and refuses another.
TEST(AttentionFp8, TheWeightsOfFp8ProjectionsAreBf16ByDefaultAndFp32OrFp16WhenAsked) {
    const Recipe all{.forward = true, .lhs_gradient = true, .rhs_gradient = true};
    const Recipe forwardOnly{.forward = true, .lhs_gradient = false, .rhs_gradient = false};
    struct Case {
        Impl::DataType input;
        std::optional<Recipe> recipe;
        std::optional<Impl::DataType> weights;
        std::optional<Impl::DataType> expected;  // none: refused
    };
    const Impl::DataType fp16 = Impl::DataType::FP16, bf16 = Impl::DataType::BF16, fp32 = Impl::DataType::FP32;
    for (const Case& c : {
             Case{fp16, all, std::nullopt, bf16},
             Case{bf16, all, std::nullopt, bf16},
             Case{fp16, all, fp32, fp32},
             Case{bf16, all, fp16, fp16},
             Case{fp16, forwardOnly, std::nullopt, fp16},
             Case{fp16, forwardOnly, bf16, std::nullopt},
             Case{fp16, std::nullopt, std::nullopt, fp16},
             Case{bf16, std::nullopt, fp32, std::nullopt},
         }) {
        SCOPED_TRACE(Impl::TensorDescriptor::getElementTypeName(c.input) + (c.recipe.has_value() ? (c.recipe->lhs_gradient ? ", all FP8" : ", FP8 forward") : ", no recipe") +
                     (c.weights.has_value() ? ", weights " + Impl::TensorDescriptor::getElementTypeName(c.weights.value()) : ""));
        Thor::Network network("attention_fp8_weights_dtype");
        Thor::NetworkInput tokens =
            Thor::NetworkInput::Builder().network(network).name("tokens").dimensions({kSequence, kFeatures}).dataType(c.input).build();
        Thor::Attention::Builder builder;
        builder.network(network)
            .queryInput(tokens.getFeatureOutput().value())
            .keyInput(tokens.getFeatureOutput().value())
            .valueInput(tokens.getFeatureOutput().value())
            .numHeads(kHeads)
            .hasBias(true);
        if (c.recipe.has_value()) builder.fp8BlockScaling(c.recipe.value());
        if (c.weights.has_value()) builder.weightsDataType(c.weights.value());
        if (!c.expected.has_value()) {
            EXPECT_THROW((void)builder.build(), std::invalid_argument);
            continue;
        }
        const Thor::Attention attention = builder.build();
        EXPECT_EQ(attention.getWeightsDataType(), c.expected.value());
        EXPECT_EQ(attention.architectureJson().at("weights_data_type").get<Impl::DataType>(), c.expected.value());
    }
}

// FP8 block copies between layers (CustomLayer::shareFp8BlockCopiesBeforeCompile): a FullyConnected whose GEMMs run
// block-scaled FP8 (FullyConnected::Builder::fp8BlockScaling) reads the copies of its input that the FullyConnected
// computing that input stores beside its output, and quantizes nothing itself. Against the same network built with the
// copies turned off (THOR_FP8_INPUT_COPIES=0), where the reading layer quantizes its input itself: same weights, same
// batches, so both train to the same weights (the copies are the same bytes; the GEMMs may pick other algorithms).

#include "DeepLearning/Api/Layers/Activations/Gelu.h"
#include "DeepLearning/Api/Layers/Activations/Relu.h"
#include "DeepLearning/Api/Layers/Activations/Swiglu.h"
#include "DeepLearning/Api/Layers/Learning/FullyConnected.h"
#include "DeepLearning/Api/Layers/Loss/MeanSquaredError.h"
#include "DeepLearning/Api/Layers/Utility/Add.h"
#include "DeepLearning/Api/Layers/Utility/LayerNorm.h"
#include "DeepLearning/Api/Layers/Utility/RMSNorm.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Network/StampedNetwork.h"
#include "DeepLearning/Api/Optimizers/Adafactor.h"
#include "DeepLearning/Api/Optimizers/Muon.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Adafactor.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Muon.h"
#include "DeepLearning/Implementation/Parameter/Parameterizable.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Event.h"

#include "cuda_bf16.h"
#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace Impl = ThorImplementation;

namespace {

// Blackwell's 32-element UE8M0 block scales: compute capability 10 and up.
bool gpuRunsFp8BlockScales() {
    int count = 0;
    cudaDeviceProp prop;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0 && cudaGetDeviceProperties(&prop, 0) == cudaSuccess &&
           prop.major >= 10;
}

constexpr uint32_t kBatch = 256;
constexpr uint64_t kInFeatures = 64;
constexpr uint64_t kHidden = 128;
constexpr uint64_t kOutFeatures = 64;

// Values whose magnitudes change along both axes of a matrix, so blocks either way take scales of their own.
std::vector<float> values(uint64_t count, uint64_t salt, float scale) {
    std::vector<float> v(count);
    for (uint64_t i = 0; i < count; ++i)
        v[i] = scale * std::sin(0.37f * static_cast<float>(i) + 1.3f * static_cast<float>(salt)) *
               (0.25f + static_cast<float>((i * 5 + salt) % 7) / 4.0f);
    return v;
}

std::shared_ptr<Impl::CustomLayer> physical(const std::shared_ptr<Thor::PlacedNetwork>& placed, uint64_t apiId) {
    return std::dynamic_pointer_cast<Impl::CustomLayer>(placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(apiId));
}

long stores(const std::shared_ptr<Impl::StampedExecutionPlan>& plan) {
    if (plan == nullptr)
        return -1;
    const std::vector<std::string> kinds = plan->stageKindNames();
    return std::count(kinds.begin(), kinds.end(), std::string("Fp8BlockStore"));
}

// A second layer reading h beside FC2 (through a fanout), its output added to FC2's: none, one whose three GEMMs run
// FP8 too, or a BF16 one.
enum class SecondReader { None, Fp8, Bf16 };

struct TrainingRun {
    std::vector<std::vector<float>> weightsAfter;  // FC1's weights and biases, then FC2's, then the second reader's
    long producerForwardStores = -1;
    long readerForwardStores = -1;
    long readerBackwardStores = -1;
    bool producerWritesH = true;  // FC1's forward plan has its output feature_output
    int copiesOnHandle = 0;       // the block-scaled FP8 copies h's tensor carries, as FC2's input handle has them
    bool hReleased = false;       // h's memory was given back (FC2's input handle says so)
    double firstLoss = 0.0;       // the loss of the first batch, from the weights as written
    uint64_t readerWeightQuantizations = 0;  // FC2's weights' copies written before a forward
};

// features -> FC1 (ReLU) -> h -> FC2 (FP8, all three GEMMs) [+ a second reader of h] -> MSE; FP32 throughout. Two SGD
// steps.
// fc2Fp8 false: FC2's GEMMs are plain (the same network with no FP8 in it).
TrainingRun train(bool copies, SecondReader second = SecondReader::None, bool fc2Fp8 = true) {
    const Impl::DataType fp32 = Impl::DataType::FP32;
    if (!copies) {
        setenv("THOR_FP8_INPUT_COPIES", "0", 1);
        setenv("THOR_FP8_WEIGHT_COPIES", "0", 1);
    }
    TrainingRun run;
    Thor::Network network(copies ? "fp8_copies" : "fp8_copies_reference");
    Thor::NetworkInput features =
        Thor::NetworkInput::Builder().network(network).name("features").dimensions({kInFeatures}).dataType(fp32).build();
    Thor::NetworkInput labels =
        Thor::NetworkInput::Builder().network(network).name("labels").dimensions({kOutFeatures}).dataType(fp32).build();
    Thor::FullyConnected fc1 = Thor::FullyConnected::Builder()
                                   .network(network)
                                   .featureInput(features.getFeatureOutput().value())
                                   .numOutputFeatures(kHidden)
                                   .hasBias(true)
                                   .activation(Thor::Relu::Builder().build())
                                   .build();
    Thor::FullyConnected::Builder fc2Builder;
    fc2Builder.network(network).featureInput(fc1.getFeatureOutput().value()).numOutputFeatures(kOutFeatures).hasBias(true).noActivation();
    if (fc2Fp8)
        fc2Builder.fp8BlockScaling({.forward = true, .lhs_gradient = true, .rhs_gradient = true}).weightsDataType(fp32);
    Thor::FullyConnected fc2 = fc2Builder.build();
    Thor::Tensor predictions = fc2.getFeatureOutput().value();
    std::vector<uint64_t> fcIds = {fc1.getId(), fc2.getId()};
    if (second != SecondReader::None) {
        Thor::FullyConnected::Builder fc3Builder;
        fc3Builder.network(network).featureInput(fc1.getFeatureOutput().value()).numOutputFeatures(kOutFeatures).hasBias(true).noActivation();
        if (second == SecondReader::Fp8)
            fc3Builder.fp8BlockScaling({.forward = true, .lhs_gradient = true, .rhs_gradient = true}).weightsDataType(fp32);
        Thor::FullyConnected fc3 = fc3Builder.build();
        fcIds.push_back(fc3.getId());
        predictions = Thor::Add::Builder().network(network).left(predictions).right(fc3.getFeatureOutput().value()).build().getFeatureOutput().value();
    }
    Thor::MSE loss = Thor::MSE::Builder()
                         .network(network)
                         .predictions(predictions)
                         .labels(labels.getFeatureOutput().value())
                         .build();
    Thor::NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(fp32).build();
    (void)Thor::Sgd::Builder().network(network).initialLearningRate(1.0e-2f).decay(0.0f).momentum(0.0f).build();

    std::shared_ptr<Thor::PlacedNetwork> placed = network.place(kBatch, false, std::vector<int32_t>{0}, 1);
    unsetenv("THOR_FP8_INPUT_COPIES");
    unsetenv("THOR_FP8_WEIGHT_COPIES");
    Stream stream(0);
    uint64_t salt = 0;
    std::vector<std::shared_ptr<Impl::PhysicalParameter>> parameters;
    for (uint64_t id : fcIds) {
        std::shared_ptr<Impl::Parameterizable> layer =
            std::dynamic_pointer_cast<Impl::Parameterizable>(placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(id));
        EXPECT_NE(layer, nullptr);
        if (layer == nullptr)
            return run;
        for (const std::string& name : layer->listParameters()) {
            std::shared_ptr<Impl::PhysicalParameter> parameter = layer->getParameter(name);
            Impl::Tensor device = parameter->getStorage().value();
            Impl::Tensor host = device.clone(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU));
            const std::vector<float> v = values(device.getTotalNumElements(), salt++, 0.12f);
            std::copy(v.begin(), v.end(), host.getMemPtr<float>());
            device.copyFromAsync(host, stream);
            parameters.push_back(parameter);
        }
    }
    stream.synchronize();

    for (uint64_t batchIndex = 0; batchIndex < 2; ++batchIndex) {
        Impl::Tensor featuresHost(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU),
                                  Impl::TensorDescriptor(fp32, {kBatch, kInFeatures}));
        Impl::Tensor labelsHost(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU),
                                Impl::TensorDescriptor(fp32, {kBatch, kOutFeatures}));
        const std::vector<float> x = values(kBatch * kInFeatures, 100 + batchIndex, 1.0f);
        const std::vector<float> y = values(kBatch * kOutFeatures, 200 + batchIndex, 0.5f);
        std::copy(x.begin(), x.end(), featuresHost.getMemPtr<float>());
        std::copy(y.begin(), y.end(), labelsHost.getMemPtr<float>());
        const Batch inputs(std::map<std::string, Impl::Tensor>{{"features", featuresHost}, {"labels", labelsHost}});
        std::map<std::string, Impl::Tensor> outputs;
        std::map<std::string, Event> ready;
        Event done = placed->submitBatch(0, inputs, outputs, ready, /*isInferenceOnly=*/false);
        done.synchronize();
        placed->synchronize();
        if (batchIndex == 0) {
            const Impl::Tensor loss = outputs.at("loss");
            Impl::Tensor host = loss.clone(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU));
            host.copyFromAsync(loss, stream);
            stream.synchronize();
            for (uint64_t i = 0; i < host.getTotalNumElements(); ++i)
                run.firstLoss += host.getMemPtr<float>()[i] / static_cast<double>(host.getTotalNumElements());
        }
    }

    for (const std::shared_ptr<Impl::PhysicalParameter>& parameter : parameters) {
        Impl::Tensor device = parameter->getStorage().value();
        Impl::Tensor host = device.clone(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU));
        host.copyFromAsync(device, stream);
        stream.synchronize();
        run.weightsAfter.emplace_back(host.getMemPtr<float>(), host.getMemPtr<float>() + host.getTotalNumElements());
    }
    const Impl::CustomLayer::StampedPlansForDiagnostics producer = physical(placed, fc1.getId())->stampedPlansForDiagnostics();
    const Impl::CustomLayer::StampedPlansForDiagnostics reader = physical(placed, fc2.getId())->stampedPlansForDiagnostics();
    run.producerForwardStores = stores(producer.forward);
    run.readerForwardStores = stores(reader.forward);
    run.readerBackwardStores = stores(reader.backward);
    run.readerWeightQuantizations = physical(placed, fc2.getId())->fp8WeightQuantizationsForDiagnostics();
    {
        // The copies travel on h's tensor: FC2's input handle has them, each with its scales.
        const std::vector<std::optional<Impl::Tensor>> readerInputs = physical(placed, fc2.getId())->getFeatureInputs();
        if (!readerInputs.empty() && readerInputs[0].has_value()) {
            run.hReleased = readerInputs[0]->valuesReleased();
            for (const bool alongRows : {true, false}) {
                const std::optional<Impl::Tensor> copy = readerInputs[0]->getFp8BlockCopy({alongRows, Impl::DataType::FP8_E4M3});
                if (copy.has_value() && copy->hasFp8BlockScales() && copy->fp8BlocksRunAlongRows() == alongRows &&
                    copy->getFp8BlockScales().getDataType() == Impl::DataType::UINT8)
                    ++run.copiesOnHandle;
            }
        }
    }
    if (producer.forward != nullptr) {
        const std::vector<std::string> names = producer.forward->outputNames();
        run.producerWritesH = std::find(names.begin(), names.end(), std::string("feature_output")) != names.end();
    }
    return run;
}

double normalizedDifference(const std::vector<float>& a, const std::vector<float>& b) {
    double difference = 0.0, magnitude = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        difference += (static_cast<double>(a[i]) - b[i]) * (static_cast<double>(a[i]) - b[i]);
        magnitude += static_cast<double>(b[i]) * b[i];
    }
    return std::sqrt(difference / std::max(magnitude, 1e-30));
}

}  // namespace

// The reading FullyConnected's forward stores nothing (h along its rows is FC1's, W's copies are written by its weights'
// plan before the forward), its backward only dY both ways (h down its columns is FC1's, W along its rows is the weights'
// plan's); FC1's forward writes both copies of h, and not h itself: FC2, its one reader, reads only the copies (FC1's
// backward retains what it needs of its forward). W is quantized once a step, both ways in one store. Without the
// copies, FC1 stores nothing, writes h, and FC2 quantizes h and W itself, W twice a step. Both train to the same weights.
TEST(Fp8BlockCopies, AFullyConnectedReadsTheCopiesOfItsInputThatTheLayerComputingItStores) {
    if (!gpuRunsFp8BlockScales())
        GTEST_SKIP() << "32-element UE8M0 block scales need compute capability 10 or later.";
    const TrainingRun given = train(true);
    const TrainingRun itself = train(false);
    ASSERT_EQ(given.weightsAfter.size(), 4u);
    ASSERT_EQ(itself.weightsAfter.size(), 4u);

    EXPECT_EQ(given.producerForwardStores, 1);  // h, both ways
    EXPECT_EQ(itself.producerForwardStores, 0);
    EXPECT_EQ(given.readerForwardStores, 0);
    EXPECT_EQ(itself.readerForwardStores, 2);
    EXPECT_EQ(given.readerBackwardStores, 1);  // dY both ways
    EXPECT_EQ(itself.readerBackwardStores, 3);
    EXPECT_EQ(given.readerWeightQuantizations, 2u) << "W, once each step, after the update before it";
    EXPECT_EQ(itself.readerWeightQuantizations, 0u);
    EXPECT_FALSE(given.producerWritesH) << "FC1's forward writes h, which only FC2 reads, and only through its copies";
    EXPECT_TRUE(itself.producerWritesH);
    EXPECT_EQ(given.copiesOnHandle, 2);  // h's tensor carries both copies, each with its scales
    EXPECT_EQ(itself.copiesOnHandle, 0);
    EXPECT_TRUE(given.hReleased) << "h is no part of the network: nothing writes or reads it, and its memory is given back";
    EXPECT_FALSE(itself.hReleased);

    const char* names[] = {"FC1 weights", "FC1 biases", "FC2 weights", "FC2 biases"};
    for (size_t i = 0; i < 4; ++i) {
        const double difference = normalizedDifference(given.weightsAfter[i], itself.weightsAfter[i]);
        std::printf("  fp8 copies given against quantized in place, after two steps: %s %.3g\n", names[i], difference);
        EXPECT_LE(difference, 1e-4) << names[i];
    }
}

// The layers reading h's values are counted through the fanout: with a second FP8 layer reading h beside FC2, no layer
// reads h's values and FC1 does not write it; with a BF16 layer reading it, FC1 writes it, and FC2 still reads the
// copies. Either way the network trains as it does with the copies turned off.
TEST(Fp8BlockCopies, ATensorIsWrittenOnlyWhenSomeLayerReadsItsValues) {
    if (!gpuRunsFp8BlockScales())
        GTEST_SKIP() << "32-element UE8M0 block scales need compute capability 10 or later.";
    for (const SecondReader second : {SecondReader::Fp8, SecondReader::Bf16}) {
        SCOPED_TRACE(second == SecondReader::Fp8 ? "a second FP8 reader" : "a second BF16 reader");
        const TrainingRun given = train(true, second);
        const TrainingRun itself = train(false, second);
        ASSERT_EQ(given.weightsAfter.size(), 6u);
        ASSERT_EQ(itself.weightsAfter.size(), 6u);
        EXPECT_EQ(given.producerWritesH, second == SecondReader::Bf16);
        EXPECT_TRUE(itself.producerWritesH);
        EXPECT_EQ(given.hReleased, second == SecondReader::Fp8);
        EXPECT_FALSE(itself.hReleased);
        EXPECT_EQ(given.producerForwardStores, 1);
        EXPECT_EQ(given.readerForwardStores, 0);
        EXPECT_EQ(given.readerBackwardStores, 1);
        EXPECT_EQ(given.copiesOnHandle, 2);
        double worst = 0.0;
        for (size_t i = 0; i < 6; ++i)
            worst = std::max(worst, normalizedDifference(given.weightsAfter[i], itself.weightsAfter[i]));
        std::printf("  fp8 copies given against quantized in place, %s: worst parameter difference %.3g\n",
                    second == SecondReader::Fp8 ? "two FP8 readers" : "an FP8 and a BF16 reader", worst);
        EXPECT_LE(worst, 1e-4);
    }
}

namespace {

// features -> FC (BF16 weights; the given FP8 recipe, or BF16 GEMMs) -> MSE, BF16 storage, two steps of the given
// optimizer. The dtype of the optimizer's weight-gradient buffer, and whether the weights moved and stayed finite.
enum class WeightsOptimizer { Sgd, Muon, Adafactor };

struct Bf16Run {
    double initialWeightsRms = 0.0;  // of the weights as the layer's initializer left them
    Impl::DataType gradientDataType = Impl::DataType::BF16;
    bool weightsMoved = false;
    bool weightsFinite = false;
    bool matrixUpdate = false;  // Muon's matrix update or Adafactor's factored one is what updates the weights
};

Bf16Run trainBf16(const std::optional<Impl::Expression::Fp8MatmulRecipe>& recipe, WeightsOptimizer optimizer = WeightsOptimizer::Sgd) {
    const Impl::DataType bf16 = Impl::DataType::BF16;
    Bf16Run run;
    Thor::Network network("fp8_weight_gradient");
    Thor::NetworkInput features =
        Thor::NetworkInput::Builder().network(network).name("features").dimensions({kInFeatures}).dataType(bf16).build();
    Thor::NetworkInput labels =
        Thor::NetworkInput::Builder().network(network).name("labels").dimensions({kOutFeatures}).dataType(bf16).build();
    Thor::FullyConnected::Builder fcBuilder;
    fcBuilder.network(network).featureInput(features.getFeatureOutput().value()).numOutputFeatures(kOutFeatures).hasBias(true).noActivation();
    if (recipe.has_value())
        fcBuilder.fp8BlockScaling(recipe.value());
    Thor::FullyConnected fc = fcBuilder.build();
    Thor::MSE loss = Thor::MSE::Builder()
                         .network(network)
                         .predictions(fc.getFeatureOutput().value())
                         .labels(labels.getFeatureOutput().value())
                         .build();
    Thor::NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(Impl::DataType::FP32).build();
    if (optimizer == WeightsOptimizer::Muon)
        (void)Thor::Muon::Builder().network(network).build();
    else if (optimizer == WeightsOptimizer::Adafactor)
        (void)Thor::Adafactor::Builder().network(network).build();
    else
        (void)Thor::Sgd::Builder().network(network).initialLearningRate(1.0e-1f).decay(0.0f).momentum(0.0f).build();
    std::shared_ptr<Thor::PlacedNetwork> placed = network.place(kBatch, false, std::vector<int32_t>{0}, 1);

    std::shared_ptr<Impl::Parameterizable> layer =
        std::dynamic_pointer_cast<Impl::Parameterizable>(placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(fc.getId()));
    EXPECT_NE(layer, nullptr);
    if (layer == nullptr)
        return run;
    const std::shared_ptr<Impl::PhysicalParameter> weights = layer->getParameter("weights");
    if (weights->hasOptimizer() && weights->getOptimizer()->getWeightsGradient().has_value())
        run.gradientDataType = weights->getOptimizer()->getWeightsGradient()->getDataType();
    if (weights->hasOptimizer()) {
        if (const auto muon = std::dynamic_pointer_cast<Impl::Muon>(weights->getOptimizer()))
            run.matrixUpdate = muon->isUsingMuonMatrixPath();
        if (const auto adafactor = std::dynamic_pointer_cast<Impl::Adafactor>(weights->getOptimizer()))
            run.matrixUpdate = adafactor->isUsingFactoredPath();
    }

    Stream stream(0);
    const auto readWeights = [&]() {
        Impl::Tensor device = weights->getStorage().value();
        Impl::Tensor host = device.clone(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU));
        host.copyFromAsync(device, stream);
        stream.synchronize();
        std::vector<float> v(host.getTotalNumElements());
        for (size_t i = 0; i < v.size(); ++i)
            v[i] = __bfloat162float(host.getMemPtr<__nv_bfloat16>()[i]);
        return v;
    };
    const std::vector<float> before = readWeights();
    for (const float v : before)
        run.initialWeightsRms += static_cast<double>(v) * v / static_cast<double>(before.size());
    run.initialWeightsRms = std::sqrt(run.initialWeightsRms);
    const auto hostBf16 = [&](uint64_t columns, uint64_t salt, float scale) {
        Impl::Tensor host(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU), Impl::TensorDescriptor(bf16, {kBatch, columns}));
        const std::vector<float> v = values(kBatch * columns, salt, scale);
        for (size_t i = 0; i < v.size(); ++i)
            host.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16(v[i]);
        return host;
    };
    for (uint64_t batchIndex = 0; batchIndex < 2; ++batchIndex) {
        const Batch inputs(std::map<std::string, Impl::Tensor>{{"features", hostBf16(kInFeatures, 300 + batchIndex, 1.0f)},
                                                               {"labels", hostBf16(kOutFeatures, 400 + batchIndex, 0.5f)}});
        std::map<std::string, Impl::Tensor> outputs;
        std::map<std::string, Event> ready;
        Event done = placed->submitBatch(0, inputs, outputs, ready, /*isInferenceOnly=*/false);
        done.synchronize();
        placed->synchronize();
    }
    const std::vector<float> after = readWeights();
    run.weightsFinite = std::all_of(after.begin(), after.end(), [](float v) { return std::isfinite(v); });
    run.weightsMoved = after != before;
    return run;
}

}  // namespace

// The GEMM that computes BF16 weights' gradient writes dW in FP32, into an FP32 gradient buffer the optimizer's update
// reads: a BF16 GEMM, a block-scaled FP8 one, and the BF16 weight gradient of an FP8 forward alike. Each layer trains.
TEST(Fp8BlockCopies, AWeightGradientGemmWritesFp32ForBf16Weights) {
    if (!gpuRunsFp8BlockScales())
        GTEST_SKIP() << "32-element UE8M0 block scales need compute capability 10 or later.";
    const std::vector<std::pair<const char*, std::optional<Impl::Expression::Fp8MatmulRecipe>>> cases = {
        {"BF16 GEMMs", std::nullopt},
        {"FP8 GEMMs", Impl::Expression::Fp8MatmulRecipe{.forward = true, .lhs_gradient = true, .rhs_gradient = true}},
        {"FP8 forward, BF16 weight gradient", Impl::Expression::Fp8MatmulRecipe{.forward = true, .lhs_gradient = true, .rhs_gradient = false}},
    };
    double plainRms = 0.0;
    for (const auto& [name, recipe] : cases) {
        SCOPED_TRACE(name);
        const Bf16Run run = trainBf16(recipe);
        EXPECT_EQ(run.gradientDataType, Impl::DataType::FP32);
        EXPECT_TRUE(run.weightsMoved);
        EXPECT_TRUE(run.weightsFinite);
        // The initializer's fans are the GEMM's whether the GEMM reads the weights or their FP8 copy: an FP8 layer's
        // weights start at the scale a BF16 layer's do (zip 2357: fans of 1, weights about 20 times too large).
        if (!recipe.has_value())
            plainRms = run.initialWeightsRms;
        std::printf("  initial weights rms, %s: %.4g\n", name, run.initialWeightsRms);
        EXPECT_GT(run.initialWeightsRms, 0.75 * plainRms);
        EXPECT_LT(run.initialWeightsRms, 1.25 * plainRms);
    }
}

// Muon's matrix update and Adafactor's factored one read the gradient buffer in update expressions of their own. Since
// every 16-bit weight's gradient GEMM writes FP32, they too take an FP32 gradient for BF16 weights, from a BF16 GEMM and
// from a block-scaled FP8 one. (Before this, no test trained 16-bit weights with either.)
TEST(Fp8BlockCopies, MuonAndAdafactorUpdateBf16WeightsFromAnFp32Gradient) {
    const std::vector<std::pair<const char*, WeightsOptimizer>> optimizers = {{"Muon", WeightsOptimizer::Muon},
                                                                              {"Adafactor", WeightsOptimizer::Adafactor}};
    std::vector<std::pair<const char*, std::optional<Impl::Expression::Fp8MatmulRecipe>>> gemms = {{"BF16 GEMMs", std::nullopt}};
    if (gpuRunsFp8BlockScales())
        gemms.emplace_back("FP8 GEMMs", Impl::Expression::Fp8MatmulRecipe{.forward = true, .lhs_gradient = true, .rhs_gradient = true});
    for (const auto& [optimizerName, optimizer] : optimizers) {
        for (const auto& [gemmName, recipe] : gemms) {
            SCOPED_TRACE(std::string(optimizerName) + ", " + gemmName);
            const Bf16Run run = trainBf16(recipe, optimizer);
            EXPECT_TRUE(run.matrixUpdate);
            EXPECT_EQ(run.gradientDataType, Impl::DataType::FP32);
            EXPECT_TRUE(run.weightsMoved);
            EXPECT_TRUE(run.weightsFinite);
        }
    }
}

// The same network with FC2's GEMMs in FP8 and plain, from the same weights and batches: the first batch's loss agrees to
// FP8's precision, and so do the weights after two steps. (No other test holds an FP8 layer against one with no FP8.)
TEST(Fp8BlockCopies, AnFp8FullyConnectedTrainsAsThePlainOneDoes) {
    if (!gpuRunsFp8BlockScales())
        GTEST_SKIP() << "32-element UE8M0 block scales need compute capability 10 or later.";
    const TrainingRun fp8 = train(true, SecondReader::None, true);
    const TrainingRun plain = train(true, SecondReader::None, false);
    ASSERT_EQ(fp8.weightsAfter.size(), 4u);
    ASSERT_EQ(plain.weightsAfter.size(), 4u);
    EXPECT_EQ(plain.producerForwardStores, 0);
    std::printf("  first loss: fp8 %.6g, plain %.6g\n", fp8.firstLoss, plain.firstLoss);
    EXPECT_GT(plain.firstLoss, 0.0);
    EXPECT_NEAR(fp8.firstLoss, plain.firstLoss, 0.05 * plain.firstLoss);
    double worst = 0.0;
    for (size_t i = 0; i < 4; ++i)
        worst = std::max(worst, normalizedDifference(fp8.weightsAfter[i], plain.weightsAfter[i]));
    std::printf("  fp8 against plain, weights after two steps: worst parameter difference %.3g\n", worst);
    EXPECT_LE(worst, 2e-2);
}

namespace {

struct FrozenRun {
    std::vector<std::vector<float>> before, after;  // FC1's weights and biases, then FC2's
    uint64_t fc2WeightQuantizations = 0;
    long fc2BackwardStores = -1;
};

// features -> FC1 (ReLU, plain, trains) -> FC2 (FP8, all three GEMMs, frozen: its weights train no more) -> MSE; FP32
// throughout, three SGD steps. FC2's backward still computes dX = dY W^T in FP8 for FC1, reading W along its rows.
// copies false: both kinds of copies off (each layer quantizes in its own plans, every batch).
FrozenRun trainWithFrozenFp8Layer(bool copies) {
    const Impl::DataType fp32 = Impl::DataType::FP32;
    if (!copies) {
        setenv("THOR_FP8_INPUT_COPIES", "0", 1);
        setenv("THOR_FP8_WEIGHT_COPIES", "0", 1);
    }
    FrozenRun run;
    Thor::Network network(copies ? "fp8_frozen" : "fp8_frozen_reference");
    Thor::NetworkInput features =
        Thor::NetworkInput::Builder().network(network).name("features").dimensions({kInFeatures}).dataType(fp32).build();
    Thor::NetworkInput labels =
        Thor::NetworkInput::Builder().network(network).name("labels").dimensions({kOutFeatures}).dataType(fp32).build();
    Thor::FullyConnected fc1 = Thor::FullyConnected::Builder()
                                   .network(network)
                                   .featureInput(features.getFeatureOutput().value())
                                   .numOutputFeatures(kHidden)
                                   .hasBias(true)
                                   .activation(Thor::Relu::Builder().build())
                                   .build();
    Thor::FullyConnected fc2 = Thor::FullyConnected::Builder()
                                   .network(network)
                                   .featureInput(fc1.getFeatureOutput().value())
                                   .numOutputFeatures(kOutFeatures)
                                   .hasBias(false)
                                   .noActivation()
                                   .fp8BlockScaling({.forward = true, .lhs_gradient = true, .rhs_gradient = true})
                                   .weightsDataType(fp32)
                                   .build();
    fc2.freezeTraining();
    Thor::MSE loss = Thor::MSE::Builder()
                         .network(network)
                         .predictions(fc2.getFeatureOutput().value())
                         .labels(labels.getFeatureOutput().value())
                         .build();
    Thor::NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(fp32).build();
    (void)Thor::Sgd::Builder().network(network).initialLearningRate(1.0e-2f).decay(0.0f).momentum(0.0f).build();

    std::shared_ptr<Thor::PlacedNetwork> placed = network.place(kBatch, false, std::vector<int32_t>{0}, 1);
    unsetenv("THOR_FP8_INPUT_COPIES");
    unsetenv("THOR_FP8_WEIGHT_COPIES");
    Stream stream(0);
    uint64_t salt = 0;
    std::vector<std::shared_ptr<Impl::PhysicalParameter>> parameters;
    for (uint64_t id : {fc1.getId(), fc2.getId()}) {
        std::shared_ptr<Impl::Parameterizable> layer =
            std::dynamic_pointer_cast<Impl::Parameterizable>(placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(id));
        EXPECT_NE(layer, nullptr);
        if (layer == nullptr)
            return run;
        for (const std::string& name : layer->listParameters()) {
            std::shared_ptr<Impl::PhysicalParameter> parameter = layer->getParameter(name);
            Impl::Tensor device = parameter->getStorage().value();
            Impl::Tensor host = device.clone(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU));
            const std::vector<float> v = values(device.getTotalNumElements(), salt++, 0.12f);
            std::copy(v.begin(), v.end(), host.getMemPtr<float>());
            device.copyFromAsync(host, stream);
            parameters.push_back(parameter);
            run.before.push_back(v);
        }
    }
    stream.synchronize();
    for (uint64_t batchIndex = 0; batchIndex < 3; ++batchIndex) {
        Impl::Tensor featuresHost(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU),
                                  Impl::TensorDescriptor(fp32, {kBatch, kInFeatures}));
        Impl::Tensor labelsHost(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU),
                                Impl::TensorDescriptor(fp32, {kBatch, kOutFeatures}));
        const std::vector<float> x = values(kBatch * kInFeatures, 100 + batchIndex, 1.0f);
        const std::vector<float> y = values(kBatch * kOutFeatures, 200 + batchIndex, 0.5f);
        std::copy(x.begin(), x.end(), featuresHost.getMemPtr<float>());
        std::copy(y.begin(), y.end(), labelsHost.getMemPtr<float>());
        const Batch inputs(std::map<std::string, Impl::Tensor>{{"features", featuresHost}, {"labels", labelsHost}});
        std::map<std::string, Impl::Tensor> outputs;
        std::map<std::string, Event> ready;
        Event done = placed->submitBatch(0, inputs, outputs, ready, /*isInferenceOnly=*/false);
        done.synchronize();
        placed->synchronize();
    }
    for (const std::shared_ptr<Impl::PhysicalParameter>& parameter : parameters) {
        Impl::Tensor device = parameter->getStorage().value();
        Impl::Tensor host = device.clone(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU));
        host.copyFromAsync(device, stream);
        stream.synchronize();
        run.after.emplace_back(host.getMemPtr<float>(), host.getMemPtr<float>() + host.getTotalNumElements());
    }
    run.fc2WeightQuantizations = physical(placed, fc2.getId())->fp8WeightQuantizationsForDiagnostics();
    run.fc2BackwardStores = stores(physical(placed, fc2.getId())->stampedPlansForDiagnostics().backward);
    return run;
}

}  // namespace

// A frozen FP8 layer in a training placement quantizes its weights once, both ways in one store: the forward reads them
// down their columns, the FP8 dX GEMM along their rows, and neither quantizes W again in three steps. The layer before
// it trains as it does with every layer quantizing W itself every batch.
TEST(Fp8BlockCopies, AFrozenLayersWeightsAreQuantizedOnceInTraining) {
    if (!gpuRunsFp8BlockScales())
        GTEST_SKIP() << "32-element UE8M0 block scales need compute capability 10 or later.";
    const FrozenRun once = trainWithFrozenFp8Layer(true);
    const FrozenRun everyBatch = trainWithFrozenFp8Layer(false);
    ASSERT_EQ(once.after.size(), 3u);
    ASSERT_EQ(everyBatch.after.size(), 3u);
    EXPECT_EQ(once.fc2WeightQuantizations, 1u);
    EXPECT_EQ(everyBatch.fc2WeightQuantizations, 0u);
    EXPECT_EQ(once.fc2BackwardStores, 1) << "dY both ways; W's copies are the weights' plan's";
    EXPECT_EQ(once.after[2], once.before[2]) << "FC2's weights are frozen";
    EXPECT_GT(normalizedDifference(once.after[0], once.before[0]), 1e-4) << "FC1's weights train";
    const char* names[] = {"FC1 weights", "FC1 biases", "FC2 weights"};
    for (size_t i = 0; i < 3; ++i) {
        const double difference = normalizedDifference(once.after[i], everyBatch.after[i]);
        std::printf("  frozen FP8 weights quantized once against every batch, after three steps: %s %.3g\n", names[i], difference);
        EXPECT_LE(difference, 1e-4) << names[i];
    }
}

namespace {

// features (BF16) -> FC (block-scaled FP8 GEMMs, BF16 weights) -> "y" (FP32), placed for inference only.
struct InferenceNetwork {
    std::shared_ptr<Thor::Network> network;
    uint64_t fcId = 0;
};

InferenceNetwork buildInferenceNetwork() {
    const Impl::DataType bf16 = Impl::DataType::BF16;
    InferenceNetwork built;
    built.network = std::make_shared<Thor::Network>("fp8_weights_quantized_once");
    Thor::NetworkInput features =
        Thor::NetworkInput::Builder().network(*built.network).name("features").dimensions({kInFeatures}).dataType(bf16).build();
    Thor::FullyConnected fc = Thor::FullyConnected::Builder()
                                  .network(*built.network)
                                  .featureInput(features.getFeatureOutput().value())
                                  .numOutputFeatures(kOutFeatures)
                                  .hasBias(true)
                                  .noActivation()
                                  .fp8BlockScaling({.forward = true, .lhs_gradient = true, .rhs_gradient = true})
                                  .build();
    Thor::NetworkOutput::Builder().network(*built.network).name("y").inputTensor(fc.getFeatureOutput().value()).dataType(Impl::DataType::FP32).build();
    built.fcId = fc.getId();
    return built;
}

// Placed for inference with the given seed; quantizeOnce false places it with THOR_FP8_WEIGHT_COPIES=0 (the weights
// quantized every batch, as a training placement does).
std::shared_ptr<Thor::PlacedNetwork> placeForInference(const InferenceNetwork& built, uint64_t seed, bool quantizeOnce) {
    if (!quantizeOnce)
        setenv("THOR_FP8_WEIGHT_COPIES", "0", 1);
    built.network->setSeed(seed);
    std::shared_ptr<Thor::PlacedNetwork> placed = built.network->place(kBatch, /*inferenceOnly=*/true, std::vector<int32_t>{0}, 1);
    unsetenv("THOR_FP8_WEIGHT_COPIES");
    return placed;
}

std::shared_ptr<Impl::CustomLayer> fcOf(const std::shared_ptr<Thor::PlacedNetwork>& placed, const InferenceNetwork& built) {
    return std::dynamic_pointer_cast<Impl::CustomLayer>(placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(built.fcId));
}

std::vector<float> infer(const std::shared_ptr<Thor::PlacedNetwork>& placed, uint64_t salt) {
    Impl::Tensor host(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU), Impl::TensorDescriptor(Impl::DataType::BF16, {kBatch, kInFeatures}));
    const std::vector<float> v = values(kBatch * kInFeatures, salt, 1.0f);
    for (size_t i = 0; i < v.size(); ++i)
        host.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16(v[i]);
    const Batch inputs(std::map<std::string, Impl::Tensor>{{"features", host}});
    std::map<std::string, Impl::Tensor> outputs;
    std::map<std::string, Event> ready;
    Event done = placed->submitBatch(0, inputs, outputs, ready, /*isInferenceOnly=*/true);
    done.synchronize();
    placed->synchronize();
    const Impl::Tensor device = outputs.at("y");
    Impl::Tensor y = device.clone(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU));
    Stream stream = Stream::getNextDownloadStream(0);
    y.copyFromAsync(device, stream);
    stream.synchronize();
    return std::vector<float>(y.getMemPtr<float>(), y.getMemPtr<float>() + y.getTotalNumElements());
}

long storesIn(const std::shared_ptr<Impl::CustomLayer>& layer) {
    const Impl::CustomLayer::StampedPlansForDiagnostics plans = layer->stampedPlansForDiagnostics(/*evaluation=*/true);
    if (plans.forward == nullptr)
        return -1;
    const std::vector<std::string> kinds = plans.forward->stageKindNames();
    return std::count(kinds.begin(), kinds.end(), std::string("Fp8BlockStore"));
}

}  // namespace

// An inference-only FP8 layer quantizes its weights once: its forward stores X's copy only (W's copy is on the weights'
// tensor), and its output is the one quantizing W every batch gives. It quantizes them again when they change, here by
// PlacedNetwork::copyTrainingStateFrom, and then gives the new weights' output. Its default weights start at the scale
// a quantize-every-batch layer's do (the fans come through the copy, as through a store).
TEST(Fp8BlockCopies, AnInferenceOnlyLayerQuantizesItsWeightsOnceAndAgainWhenTheyChange) {
    if (!gpuRunsFp8BlockScales())
        GTEST_SKIP() << "32-element UE8M0 block scales need compute capability 10 or later.";
    const InferenceNetwork built = buildInferenceNetwork();
    std::shared_ptr<Thor::PlacedNetwork> once = placeForInference(built, 11, true);
    std::shared_ptr<Thor::PlacedNetwork> everyBatch = placeForInference(built, 11, false);
    const std::shared_ptr<Impl::CustomLayer> onceFc = fcOf(once, built);
    const std::shared_ptr<Impl::CustomLayer> everyBatchFc = fcOf(everyBatch, built);
    ASSERT_NE(onceFc, nullptr);
    ASSERT_NE(everyBatchFc, nullptr);
    EXPECT_EQ(storesIn(onceFc), 1) << "X only";
    EXPECT_EQ(storesIn(everyBatchFc), 2) << "X and W";
    EXPECT_EQ(onceFc->fp8WeightQuantizationsForDiagnostics(), 0u) << "nothing runs before the first batch";

    const std::vector<float> first = infer(once, 1);
    const std::vector<float> reference = infer(everyBatch, 1);
    ASSERT_EQ(first.size(), reference.size());
    std::printf("  weights quantized once against every batch: %.3g\n", normalizedDifference(first, reference));
    EXPECT_LE(normalizedDifference(first, reference), 1e-6);
    (void)infer(once, 2);
    (void)infer(once, 3);
    EXPECT_EQ(onceFc->fp8WeightQuantizationsForDiagnostics(), 1u);
    EXPECT_EQ(everyBatchFc->fp8WeightQuantizationsForDiagnostics(), 0u);

    // New weights, copied in from a placement with another seed.
    std::shared_ptr<Thor::PlacedNetwork> other = placeForInference(built, 12, false);
    const std::vector<float> otherOutput = infer(other, 4);
    once->copyTrainingStateFrom(*other);
    const std::vector<float> afterCopy = infer(once, 4);
    std::printf("  after the copy, against the source of the weights: %.3g (against the old weights: %.3g)\n",
                normalizedDifference(afterCopy, otherOutput), normalizedDifference(afterCopy, infer(everyBatch, 4)));
    EXPECT_LE(normalizedDifference(afterCopy, otherOutput), 1e-6);
    EXPECT_GT(normalizedDifference(afterCopy, infer(everyBatch, 4)), 1e-3) << "the copy changed the weights";
    EXPECT_EQ(onceFc->fp8WeightQuantizationsForDiagnostics(), 2u);
}

namespace {

// [batch, tokens, features] tensors, as in a transformer's feed-forward block: features [T, H] -> FC up (FP8, H -> 2F)
// -> SwiGLU -> h [T, F] -> FC down (FP8, F -> H) -> MSE; or, with gelu, FC up (FP8, H -> F, GELU) -> h -> FC down.
// FP32 throughout, two SGD steps.
constexpr uint32_t kTokenBatch = 8;
constexpr uint64_t kTokens = 32;
constexpr uint64_t kModel = 64;
constexpr uint64_t kFfn = 96;

struct TokenRun {
    std::vector<std::vector<float>> weightsAfter;  // FC up's weights (and biases), then FC down's
    long producerForwardStores = -1;               // the layer computing h: the SwiGLU, or FC up with its GELU
    long readerForwardStores = -1;
    long readerBackwardStores = -1;
    bool producerWritesH = true;
    int copiesOnHandle = 0;
    bool hReleased = false;
    // With a layer before FC up (trainTokens' gradientUpstream), so that FC up's backward computes dX too.
    long upBackwardStores = -1;
    long gluBackwardStores = -1;
    bool gluWritesGradient = true;
    int gradientCopiesOnHandle = 0;  // of dY of FC up: the SwiGLU's input gradient
};

TokenRun trainTokens(bool copies, bool gelu, bool gradientUpstream = false) {
    const Impl::DataType fp32 = Impl::DataType::FP32;
    if (!copies) {
        setenv("THOR_FP8_INPUT_COPIES", "0", 1);
        setenv("THOR_FP8_WEIGHT_COPIES", "0", 1);
    }
    TokenRun run;
    Thor::Network network(copies ? "fp8_token_copies" : "fp8_token_copies_reference");
    Thor::NetworkInput features =
        Thor::NetworkInput::Builder().network(network).name("features").dimensions({kTokens, kModel}).dataType(fp32).build();
    Thor::NetworkInput labels =
        Thor::NetworkInput::Builder().network(network).name("labels").dimensions({kTokens, kModel}).dataType(fp32).build();
    const Impl::Expression::Fp8MatmulRecipe fp8{.forward = true, .lhs_gradient = true, .rhs_gradient = true};
    Thor::Tensor x = features.getFeatureOutput().value();
    std::vector<uint64_t> trained;
    if (gradientUpstream) {
        Thor::FullyConnected in = Thor::FullyConnected::Builder()
                                      .network(network)
                                      .featureInput(x)
                                      .numOutputFeatures(kModel)
                                      .preserveInputPrefixDimensions(true)
                                      .hasBias(false)
                                      .noActivation()
                                      .build();
        x = in.getFeatureOutput().value();
        trained.push_back(in.getId());
    }
    Thor::FullyConnected::Builder upBuilder;
    upBuilder.network(network)
        .featureInput(x)
        .numOutputFeatures(gelu ? kFfn : 2 * kFfn)
        .preserveInputPrefixDimensions(true)
        .hasBias(gelu)
        .fp8BlockScaling(fp8)
        .weightsDataType(fp32);
    if (gelu)
        upBuilder.activation(Thor::Gelu::Builder().build());
    else
        upBuilder.noActivation();
    Thor::FullyConnected up = upBuilder.build();
    Thor::Tensor h = up.getFeatureOutput().value();
    uint64_t producerId = up.getId();
    if (!gelu) {
        std::shared_ptr<Thor::Activation> swiglu = Thor::Swiglu::Builder().network(network).featureInput(h).build();
        h = swiglu->getFeatureOutput().value();
        producerId = swiglu->getId();
    }
    Thor::FullyConnected down = Thor::FullyConnected::Builder()
                                    .network(network)
                                    .featureInput(h)
                                    .numOutputFeatures(kModel)
                                    .preserveInputPrefixDimensions(true)
                                    .hasBias(false)
                                    .noActivation()
                                    .fp8BlockScaling(fp8)
                                    .weightsDataType(fp32)
                                    .build();
    Thor::MSE loss =
        Thor::MSE::Builder().network(network).predictions(down.getFeatureOutput().value()).labels(labels.getFeatureOutput().value()).build();
    Thor::NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(fp32).build();
    (void)Thor::Sgd::Builder().network(network).initialLearningRate(1.0e-2f).decay(0.0f).momentum(0.0f).build();

    std::shared_ptr<Thor::PlacedNetwork> placed = network.place(kTokenBatch, false, std::vector<int32_t>{0}, 1);
    unsetenv("THOR_FP8_INPUT_COPIES");
    unsetenv("THOR_FP8_WEIGHT_COPIES");
    Stream stream(0);
    uint64_t salt = 0;
    std::vector<std::shared_ptr<Impl::PhysicalParameter>> parameters;
    trained.push_back(up.getId());
    trained.push_back(down.getId());
    for (uint64_t id : trained) {
        std::shared_ptr<Impl::Parameterizable> layer =
            std::dynamic_pointer_cast<Impl::Parameterizable>(placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(id));
        EXPECT_NE(layer, nullptr);
        if (layer == nullptr)
            return run;
        for (const std::string& name : layer->listParameters()) {
            std::shared_ptr<Impl::PhysicalParameter> parameter = layer->getParameter(name);
            Impl::Tensor device = parameter->getStorage().value();
            Impl::Tensor host = device.clone(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU));
            const std::vector<float> v = values(device.getTotalNumElements(), salt++, 0.12f);
            std::copy(v.begin(), v.end(), host.getMemPtr<float>());
            device.copyFromAsync(host, stream);
            parameters.push_back(parameter);
        }
    }
    stream.synchronize();
    for (uint64_t batchIndex = 0; batchIndex < 2; ++batchIndex) {
        const Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
        Impl::Tensor featuresHost(cpu, Impl::TensorDescriptor(fp32, {kTokenBatch, kTokens, kModel}));
        Impl::Tensor labelsHost(cpu, Impl::TensorDescriptor(fp32, {kTokenBatch, kTokens, kModel}));
        const std::vector<float> x = values(kTokenBatch * kTokens * kModel, 100 + batchIndex, 1.0f);
        const std::vector<float> y = values(kTokenBatch * kTokens * kModel, 200 + batchIndex, 0.5f);
        std::copy(x.begin(), x.end(), featuresHost.getMemPtr<float>());
        std::copy(y.begin(), y.end(), labelsHost.getMemPtr<float>());
        const Batch inputs(std::map<std::string, Impl::Tensor>{{"features", featuresHost}, {"labels", labelsHost}});
        std::map<std::string, Impl::Tensor> outputs;
        std::map<std::string, Event> ready;
        Event done = placed->submitBatch(0, inputs, outputs, ready, /*isInferenceOnly=*/false);
        done.synchronize();
        placed->synchronize();
    }
    for (const std::shared_ptr<Impl::PhysicalParameter>& parameter : parameters) {
        Impl::Tensor device = parameter->getStorage().value();
        Impl::Tensor host = device.clone(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU));
        host.copyFromAsync(device, stream);
        stream.synchronize();
        run.weightsAfter.emplace_back(host.getMemPtr<float>(), host.getMemPtr<float>() + host.getTotalNumElements());
    }
    const Impl::CustomLayer::StampedPlansForDiagnostics producer = physical(placed, producerId)->stampedPlansForDiagnostics();
    const Impl::CustomLayer::StampedPlansForDiagnostics reader = physical(placed, down.getId())->stampedPlansForDiagnostics();
    run.producerForwardStores = stores(producer.forward);
    run.readerForwardStores = stores(reader.forward);
    run.readerBackwardStores = stores(reader.backward);
    const std::vector<std::optional<Impl::Tensor>> readerInputs = physical(placed, down.getId())->getFeatureInputs();
    if (!readerInputs.empty() && readerInputs[0].has_value()) {
        run.hReleased = readerInputs[0]->valuesReleased();
        for (const bool alongRows : {true, false}) {
            const std::optional<Impl::Tensor> copy = readerInputs[0]->getFp8BlockCopy({alongRows, Impl::DataType::FP8_E4M3});
            // A copy of [batch, tokens, F] is its matrix [batch * tokens, F].
            if (copy.has_value() && copy->hasFp8BlockScales() &&
                copy->getDimensions() == std::vector<uint64_t>{kTokenBatch * kTokens, kFfn})
                ++run.copiesOnHandle;
        }
    }
    if (producer.forward != nullptr) {
        const std::vector<std::string> names = producer.forward->outputNames();
        run.producerWritesH = std::find(names.begin(), names.end(), std::string("feature_output")) != names.end();
    }
    run.upBackwardStores = stores(physical(placed, up.getId())->stampedPlansForDiagnostics().backward);
    if (!gelu) {
        const Impl::CustomLayer::StampedPlansForDiagnostics glu = physical(placed, producerId)->stampedPlansForDiagnostics();
        run.gluBackwardStores = stores(glu.backward);
        if (glu.backward != nullptr) {
            const std::vector<std::string> names = glu.backward->outputNames();
            run.gluWritesGradient = std::find(names.begin(), names.end(), std::string("feature_input_grad")) != names.end();
        }
        const std::vector<std::optional<Impl::Tensor>> incoming = physical(placed, up.getId())->getErrorInputs();
        if (!incoming.empty() && incoming[0].has_value()) {
            for (const bool alongRows : {true, false}) {
                const std::optional<Impl::Tensor> copy = incoming[0]->getFp8BlockCopy({alongRows, Impl::DataType::FP8_E4M3});
                if (copy.has_value() && copy->hasFp8BlockScales() &&
                    copy->getDimensions() == std::vector<uint64_t>{kTokenBatch * kTokens, 2 * kFfn})
                    ++run.gradientCopiesOnHandle;
            }
        }
    }
    return run;
}

}  // namespace

// A [batch, tokens, features] tensor's copies are of its matrix [batch * tokens, features], as the FullyConnected
// reading it flattens it. The SwiGLU computing h stores both copies and does not write h: its one store kernel computes
// the SwiGLU from the two halves of its input where they are. So does FC up with its GELU. FC down stores only its own
// weights, before its forward, both ways in one store, and dY both ways backward. Both train to the same weights as with
// the copies turned off.
TEST(Fp8BlockCopies, ATokensTensorsCopiesAreOfItsRowsAndAGatedUnitStoresThem) {
    if (!gpuRunsFp8BlockScales())
        GTEST_SKIP() << "32-element UE8M0 block scales need compute capability 10 or later.";
    for (const bool gelu : {false, true}) {
        SCOPED_TRACE(gelu ? "FC up with GELU" : "SwiGLU");
        const TokenRun given = trainTokens(true, gelu);
        const TokenRun itself = trainTokens(false, gelu);
        ASSERT_EQ(given.weightsAfter.size(), itself.weightsAfter.size());
        ASSERT_FALSE(given.weightsAfter.empty());
        // h both ways; FC up also quantizes its own input (a NetworkInput's, which stores no copies); its weights are its
        // weights' plan's.
        EXPECT_EQ(given.producerForwardStores, gelu ? 2 : 1);
        EXPECT_EQ(itself.producerForwardStores, gelu ? 2 : 0);
        EXPECT_EQ(given.readerForwardStores, 0);
        EXPECT_EQ(itself.readerForwardStores, 2);
        EXPECT_EQ(given.readerBackwardStores, 1);
        EXPECT_EQ(itself.readerBackwardStores, 3);
        EXPECT_FALSE(given.producerWritesH);
        EXPECT_TRUE(itself.producerWritesH);
        EXPECT_EQ(given.copiesOnHandle, 2);
        EXPECT_EQ(itself.copiesOnHandle, 0);
        EXPECT_TRUE(given.hReleased);
        EXPECT_FALSE(itself.hReleased);
        double worst = 0.0;
        for (size_t i = 0; i < given.weightsAfter.size(); ++i)
            worst = std::max(worst, normalizedDifference(given.weightsAfter[i], itself.weightsAfter[i]));
        std::printf("  [batch, tokens, features] copies given against quantized in place, %s: worst parameter difference %.3g\n",
                    gelu ? "GELU" : "SwiGLU", worst);
        EXPECT_LE(worst, 1e-4);
    }
}

// The backward too: FC up's dX and dW GEMMs read dY, the SwiGLU's input gradient [batch, tokens, 2F], as its matrix,
// along its rows and down its columns. The SwiGLU's backward stores both copies and does not write dY: its one store
// kernel computes the two halves' gradients, each in its column window. FC up's backward then quantizes nothing: its
// input's copies are the first layer's, its weights' its weights' plan's. Both train to the same weights as with the
// copies turned off.
TEST(Fp8BlockCopies, AGatedUnitsBackwardStoresTheCopiesOfItsGradient) {
    if (!gpuRunsFp8BlockScales())
        GTEST_SKIP() << "32-element UE8M0 block scales need compute capability 10 or later.";
    const TokenRun given = trainTokens(true, false, true);
    const TokenRun itself = trainTokens(false, false, true);
    ASSERT_EQ(given.weightsAfter.size(), itself.weightsAfter.size());
    ASSERT_EQ(given.weightsAfter.size(), 3u);
    EXPECT_EQ(given.gluBackwardStores, 1);
    EXPECT_EQ(itself.gluBackwardStores, 0);
    EXPECT_FALSE(given.gluWritesGradient);
    EXPECT_TRUE(itself.gluWritesGradient);
    EXPECT_EQ(given.gradientCopiesOnHandle, 2);
    EXPECT_EQ(itself.gradientCopiesOnHandle, 0);
    EXPECT_EQ(given.upBackwardStores, 0);
    EXPECT_EQ(itself.upBackwardStores, 3);  // dY both ways, W, x down its columns
    double worst = 0.0;
    for (size_t i = 0; i < given.weightsAfter.size(); ++i)
        worst = std::max(worst, normalizedDifference(given.weightsAfter[i], itself.weightsAfter[i]));
    std::printf("  a gradient's copies stored by the SwiGLU's backward against quantized by FC up: worst parameter difference %.3g\n", worst);
    EXPECT_LE(worst, 1e-4);
}

// An inference norm in front of an FP8 layer writes that layer's copy of its rows itself, and not the rows: its plan is one
// norm stage, with no store (THOR_NORM_FP8_ROWS=0 puts the store back). The layer's output is the same to the bit.
TEST(Fp8BlockCopies, AnInferenceNormWritesTheCopyOfItsRowsItself) {
    if (!gpuRunsFp8BlockScales())
        GTEST_SKIP() << "32-element UE8M0 block scales need compute capability 10 or later.";
    const Impl::DataType bf16 = Impl::DataType::BF16;
    for (const bool layerNorm : {false, true}) {
        SCOPED_TRACE(layerNorm ? "LayerNorm" : "RMSNorm");
        InferenceNetwork built;
        built.network = std::make_shared<Thor::Network>(layerNorm ? "fp8_rows_layer_norm" : "fp8_rows_rms_norm");
        Thor::Network& network = *built.network;
        Thor::NetworkInput features = Thor::NetworkInput::Builder().network(network).name("features").dimensions({kInFeatures}).dataType(bf16).build();
        uint64_t normId = 0;
        std::optional<Thor::Tensor> normalized;
        if (layerNorm) {
            Thor::LayerNorm norm = Thor::LayerNorm::Builder().network(network).featureInput(features.getFeatureOutput().value()).normalizedShape({kInFeatures}).build();
            normId = norm.getId();
            normalized = norm.getFeatureOutput().value();
        } else {
            Thor::RMSNorm norm = Thor::RMSNorm::Builder().network(network).featureInput(features.getFeatureOutput().value()).normalizedShape({kInFeatures}).build();
            normId = norm.getId();
            normalized = norm.getFeatureOutput().value();
        }
        Thor::FullyConnected fc = Thor::FullyConnected::Builder()
                                      .network(network)
                                      .featureInput(normalized.value())
                                      .numOutputFeatures(kOutFeatures)
                                      .hasBias(true)
                                      .noActivation()
                                      .fp8BlockScaling({.forward = true, .lhs_gradient = true, .rhs_gradient = true})
                                      .build();
        Thor::NetworkOutput::Builder().network(network).name("y").inputTensor(fc.getFeatureOutput().value()).dataType(Impl::DataType::FP32).build();
        built.fcId = fc.getId();
        std::vector<std::string> kinds[2];
        std::vector<float> outputs[2];
        for (const bool joined : {true, false}) {
            if (!joined) setenv("THOR_NORM_FP8_ROWS", "0", 1);
            std::shared_ptr<Thor::PlacedNetwork> placed = placeForInference(built, 21, true);
            unsetenv("THOR_NORM_FP8_ROWS");
            const std::shared_ptr<Impl::CustomLayer> norm =
                std::dynamic_pointer_cast<Impl::CustomLayer>(placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(normId));
            ASSERT_NE(norm, nullptr);
            const Impl::CustomLayer::StampedPlansForDiagnostics plans = norm->stampedPlansForDiagnostics(/*evaluation=*/true);
            ASSERT_NE(plans.forward, nullptr);
            kinds[joined] = plans.forward->stageKindNames();
            outputs[joined] = infer(placed, 5);
        }
        const std::string kind = layerNorm ? "LayerNorm" : "RmsNorm";
        EXPECT_EQ(kinds[true], (std::vector<std::string>{kind}));
        EXPECT_EQ(kinds[false], (std::vector<std::string>{kind, "Fp8BlockStore"}));
        ASSERT_EQ(outputs[true].size(), outputs[false].size());
        ASSERT_FALSE(outputs[true].empty());
        EXPECT_EQ(std::memcmp(outputs[true].data(), outputs[false].data(), outputs[true].size() * sizeof(float)), 0)
            << "the norm's copy against the store's: " << normalizedDifference(outputs[true], outputs[false]);
    }
}

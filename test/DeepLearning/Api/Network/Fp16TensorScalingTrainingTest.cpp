// Training with GEMMs on tensor-scaled FP16 copies (FullyConnected::Builder::fp16TensorScaling, Fp16TensorScale.h): an FP32
// network of two layers, features -> FC1 (ReLU) -> FC2 -> MSE, every GEMM of it reading FP16 copies of its FP32 operands
// under one power-of-2 scale each, against the same network on the FP32 tensors (TF32), from the same weights and batches.
// The network has no biases, so it is positively homogeneous: with the features and the labels both times a (1e-4 here) and
// the learning rate over a^2, its weights follow the path they follow at a = 1, on values plain FP16 holds poorly (features
// about 1e-4, most under FP16's least normal value, 6.1e-5, and gradients smaller still).
//
// The copies are shared as the FP8 block copies are (CustomLayer::shareFp8BlockCopiesBeforeCompile,
// quantizeFp8WeightsOnceBeforeCompile): FC1 stores h's copy beside h for FC2, whose forward and backward both read it, and
// each layer's weights are stored once a step by its weights' plan. With that turned off (THOR_FP8_INPUT_COPIES=0,
// THOR_FP8_WEIGHT_COPIES=0) each plan stores what its own GEMMs read, and the network trains to the same weights.

#include "DeepLearning/Api/Layers/Activations/Relu.h"
#include "DeepLearning/Api/Layers/Learning/FullyConnected.h"
#include "DeepLearning/Api/Layers/Loss/MeanSquaredError.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Network/StampedNetwork.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Parameter/Parameterizable.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Event.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace Impl = ThorImplementation;

namespace {

constexpr uint32_t kBatch = 256;
constexpr uint64_t kInFeatures = 64;
constexpr uint64_t kHidden = 128;
constexpr uint64_t kOutFeatures = 64;
constexpr int kSteps = 8;
// The features' and labels' size, and the learning rate that goes with it: 2e-3 at a size of 1 (stable for this network).
constexpr float kSize = 1.0e-4f;
constexpr float kLearningRate = 2.0e-3f / (kSize * kSize);

const Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);

// Values whose magnitudes change along both axes of a matrix.
std::vector<float> values(uint64_t count, uint64_t salt, float scale) {
    std::vector<float> v(count);
    for (uint64_t i = 0; i < count; ++i) {
        v[i] = scale * std::sin(0.37f * static_cast<float>(i) + 1.3f * static_cast<float>(salt)) *
               (0.25f + static_cast<float>((i * 5 + salt) % 7) / 4.0f);
    }
    return v;
}

std::vector<float> readFp32(const Impl::Tensor& device, Stream& stream) {
    Impl::Tensor host = device.clone(cpu);
    host.copyFromAsync(device, stream);
    stream.synchronize();
    return std::vector<float>(host.getMemPtr<float>(), host.getMemPtr<float>() + host.getTotalNumElements());
}

long storesOf(const std::shared_ptr<Impl::StampedExecutionPlan>& plan) {
    if (plan == nullptr)
        return -1;
    const std::vector<std::string> kinds = plan->stageKindNames();
    return std::count(kinds.begin(), kinds.end(), std::string("Fp16TensorStore"));
}

struct ScaledRun {
    std::vector<double> losses;  // each step's loss, from its forward
    std::vector<float> fc1Weights, fc2Weights;  // after the steps
    Impl::DataType fc2GradientDataType = Impl::DataType::FP16;
    bool weightsFinite = true;
    long fc1ForwardStores = -1, fc1BackwardStores = -1, fc2ForwardStores = -1, fc2BackwardStores = -1;
    long fc1WeightStores = -1, fc2WeightStores = -1;                 // in each layer's weights' plan (-1: it has none)
    uint64_t fc1WeightQuantizations = 0, fc2WeightQuantizations = 0;  // runs of that plan
    int copiesOnH = 0;        // h's tensor, as FC2 holds it, carries its FP16 copy with the copy's scale
    bool hReleased = false;   // h's values are written: the FP16 store reads them
};

using Recipe = Impl::Expression::Fp16MatmulRecipe;

// features [kIn] -> FC1 (ReLU) -> h [kHidden] -> FC2 -> MSE against labels; FP32 throughout. kSteps SGD steps on one batch.
// recipe: both layers' GEMMs on tensor-scaled FP16 copies; none: the FP32 tensors themselves (TF32). shareCopies: the
// copies travel between the layers and the weights are stored once a step; else every plan stores its own.
ScaledRun train(const std::optional<Recipe>& recipe, bool shareCopies = true) {
    const Impl::DataType fp32 = Impl::DataType::FP32;
    ScaledRun run;
    if (!shareCopies) {
        setenv("THOR_FP8_INPUT_COPIES", "0", 1);
        setenv("THOR_FP8_WEIGHT_COPIES", "0", 1);
    }
    Thor::Network network(recipe.has_value() ? "fp16_tensor_scaling_training" : "fp16_tensor_scaling_training_reference");
    Thor::NetworkInput features = Thor::NetworkInput::Builder().network(network).name("features").dimensions({kInFeatures}).dataType(fp32).build();
    Thor::NetworkInput labels = Thor::NetworkInput::Builder().network(network).name("labels").dimensions({kOutFeatures}).dataType(fp32).build();
    Thor::FullyConnected::Builder fc1Builder;
    fc1Builder.network(network)
        .featureInput(features.getFeatureOutput().value())
        .numOutputFeatures(kHidden)
        .hasBias(false)
        .activation(Thor::Relu::Builder().build());
    if (recipe.has_value())
        fc1Builder.fp16TensorScaling(recipe.value());
    Thor::FullyConnected fc1 = fc1Builder.build();
    Thor::FullyConnected::Builder fc2Builder;
    fc2Builder.network(network).featureInput(fc1.getFeatureOutput().value()).numOutputFeatures(kOutFeatures).hasBias(false).noActivation();
    if (recipe.has_value())
        fc2Builder.fp16TensorScaling(recipe.value());
    Thor::FullyConnected fc2 = fc2Builder.build();
    Thor::MSE loss =
        Thor::MSE::Builder().network(network).predictions(fc2.getFeatureOutput().value()).labels(labels.getFeatureOutput().value()).build();
    Thor::NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(fp32).build();
    (void)Thor::Sgd::Builder().network(network).initialLearningRate(kLearningRate).decay(0.0f).momentum(0.0f).build();

    std::shared_ptr<Thor::PlacedNetwork> placed = network.place(kBatch, false, std::vector<int32_t>{0}, 1);
    unsetenv("THOR_FP8_INPUT_COPIES");
    unsetenv("THOR_FP8_WEIGHT_COPIES");
    Stream stream(0);
    uint64_t salt = 0;
    std::map<std::string, std::shared_ptr<Impl::PhysicalParameter>> weights;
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
            EXPECT_EQ(device.getDataType(), fp32);
            Impl::Tensor host = device.clone(cpu);
            const std::vector<float> initial = values(device.getTotalNumElements(), salt++, 0.12f);
            std::copy(initial.begin(), initial.end(), host.getMemPtr<float>());
            device.copyFromAsync(host, stream);
            stream.synchronize();
            parameter->noteValuesChanged();  // written from outside the layer's plans
            parameters.push_back(parameter);
            if (name == "weights")
                weights[id == fc1.getId() ? "fc1" : "fc2"] = parameter;
        }
    }
    EXPECT_EQ(weights.size(), 2u);
    if (weights.size() != 2)
        return run;
    const std::shared_ptr<Impl::PhysicalParameter>& fc2Weights = weights.at("fc2");
    if (fc2Weights->hasOptimizer() && fc2Weights->getOptimizer()->getWeightsGradient().has_value())
        run.fc2GradientDataType = fc2Weights->getOptimizer()->getWeightsGradient()->getDataType();

    Impl::Tensor featuresHost(cpu, Impl::TensorDescriptor(fp32, {kBatch, kInFeatures}));
    Impl::Tensor labelsHost(cpu, Impl::TensorDescriptor(fp32, {kBatch, kOutFeatures}));
    const std::vector<float> featureValues = values(kBatch * kInFeatures, 100, kSize);
    const std::vector<float> labelValues = values(kBatch * kOutFeatures, 200, 0.5f * kSize);
    std::copy(featureValues.begin(), featureValues.end(), featuresHost.getMemPtr<float>());
    std::copy(labelValues.begin(), labelValues.end(), labelsHost.getMemPtr<float>());
    for (int step = 0; step < kSteps; ++step) {
        const Batch inputs(std::map<std::string, Impl::Tensor>{{"features", featuresHost}, {"labels", labelsHost}});
        std::map<std::string, Impl::Tensor> outputs;
        std::map<std::string, Event> ready;
        Event done = placed->submitBatch(0, inputs, outputs, ready, /*isInferenceOnly=*/false);
        done.synchronize();
        placed->synchronize();
        double mean = 0.0;
        const std::vector<float> lossValues = readFp32(outputs.at("loss"), stream);
        for (const float v : lossValues)
            mean += v / static_cast<double>(lossValues.size());
        run.losses.push_back(mean);
    }

    run.fc1Weights = readFp32(weights.at("fc1")->getStorage().value(), stream);
    run.fc2Weights = readFp32(fc2Weights->getStorage().value(), stream);
    for (const std::shared_ptr<Impl::PhysicalParameter>& parameter : parameters) {
        for (const float v : readFp32(parameter->getStorage().value(), stream))
            run.weightsFinite = run.weightsFinite && std::isfinite(v);
    }
    const auto physical = [&](uint64_t id) {
        return std::dynamic_pointer_cast<Impl::CustomLayer>(placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(id));
    };
    const Impl::CustomLayer::StampedPlansForDiagnostics p1 = physical(fc1.getId())->stampedPlansForDiagnostics();
    const Impl::CustomLayer::StampedPlansForDiagnostics p2 = physical(fc2.getId())->stampedPlansForDiagnostics();
    run.fc1ForwardStores = storesOf(p1.forward);
    run.fc1BackwardStores = storesOf(p1.backward);
    run.fc2ForwardStores = storesOf(p2.forward);
    run.fc2BackwardStores = storesOf(p2.backward);
    run.fc1WeightStores = storesOf(p1.fp8_weights);
    run.fc2WeightStores = storesOf(p2.fp8_weights);
    run.fc1WeightQuantizations = physical(fc1.getId())->fp8WeightQuantizationsForDiagnostics();
    run.fc2WeightQuantizations = physical(fc2.getId())->fp8WeightQuantizationsForDiagnostics();
    const std::vector<std::optional<Impl::Tensor>> readerInputs = physical(fc2.getId())->getFeatureInputs();
    if (!readerInputs.empty() && readerInputs[0].has_value()) {
        run.hReleased = readerInputs[0]->valuesReleased();
        const std::optional<Impl::Tensor> copy = readerInputs[0]->getFp8BlockCopy({true, Impl::DataType::FP16});
        if (copy.has_value() && copy->getDataType() == Impl::DataType::FP16 && copy->hasFp8BlockScales() &&
            copy->getFp8BlockScales().getDataType() == Impl::DataType::UINT32 && copy->getFp8BlockScales().getTotalNumElements() == 4)
            ++run.copiesOnH;
    }
    return run;
}

// ||a - b|| / ||b||.
double relativeDifference(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || b.empty())
        return 1e30;
    double difference = 0.0, norm = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        difference += (static_cast<double>(a[i]) - b[i]) * (static_cast<double>(a[i]) - b[i]);
        norm += static_cast<double>(b[i]) * b[i];
    }
    return std::sqrt(difference / std::max(norm, 1e-300));
}

}  // namespace

TEST(Fp16TensorScalingTraining, ANetworkOnScaledFp16CopiesTrainsAsItsFp32TwinDoes) {
    const Recipe all{.forward = true, .lhs_gradient = true, .rhs_gradient = true};
    const ScaledRun scaled = train(all);
    const ScaledRun itself = train(all, /*shareCopies=*/false);
    const ScaledRun fp32 = train(std::nullopt);
    ASSERT_EQ(scaled.losses.size(), static_cast<size_t>(kSteps));
    ASSERT_EQ(itself.losses.size(), static_cast<size_t>(kSteps));
    ASSERT_EQ(fp32.losses.size(), static_cast<size_t>(kSteps));
    for (int step = 0; step < kSteps; ++step)
        std::printf("  step %d loss: fp16 tensor-scaled %.8g (every plan storing its own %.8g), fp32 %.8g\n", step, scaled.losses[step],
                    itself.losses[step], fp32.losses[step]);

    // With the copies shared, a step stores each tensor once where a layer computes it. FC1's forward stores the features
    // (the network's input: no layer stores a copy for it) and h's copy for FC2; FC2's forward stores nothing. Each layer's
    // weights are stored by its weights' plan, once a step. FC2's backward stores only the loss's gradient (h's copy is
    // FC1's and W's its weights' plan's); FC1's backward the gradient behind its ReLU and the features again (a layer's
    // backward keeps no copy from its own forward's store), and no weights.
    // With every plan storing its own: each forward its input and its weights; FC2's backward the upstream gradient, the
    // weights and the input; FC1's backward two or three (no weights where its input takes no gradient). The FP32 twin
    // stores none.
    std::printf("  stores, copies shared: fc1 forward %ld backward %ld weights %ld, fc2 forward %ld backward %ld weights %ld; weights stored "
                "%llu and %llu times in %d steps\n",
                scaled.fc1ForwardStores, scaled.fc1BackwardStores, scaled.fc1WeightStores, scaled.fc2ForwardStores, scaled.fc2BackwardStores,
                scaled.fc2WeightStores, static_cast<unsigned long long>(scaled.fc1WeightQuantizations),
                static_cast<unsigned long long>(scaled.fc2WeightQuantizations), kSteps);
    std::printf("  stores, every plan its own: fc1 forward %ld backward %ld, fc2 forward %ld backward %ld\n", itself.fc1ForwardStores,
                itself.fc1BackwardStores, itself.fc2ForwardStores, itself.fc2BackwardStores);
    EXPECT_EQ(scaled.fc1ForwardStores, 2);
    EXPECT_EQ(scaled.fc2ForwardStores, 0);
    EXPECT_EQ(scaled.fc2BackwardStores, 1);
    EXPECT_GE(scaled.fc1BackwardStores, 1);
    EXPECT_LE(scaled.fc1BackwardStores, 2);
    EXPECT_EQ(scaled.fc1WeightStores, 1);
    EXPECT_EQ(scaled.fc2WeightStores, 1);
    EXPECT_EQ(scaled.fc1WeightQuantizations, static_cast<uint64_t>(kSteps)) << "W, once each step";
    EXPECT_EQ(scaled.fc2WeightQuantizations, static_cast<uint64_t>(kSteps)) << "W, once each step";
    EXPECT_EQ(scaled.copiesOnH, 1) << "h's tensor carries its FP16 copy and the copy's scale";
    EXPECT_FALSE(scaled.hReleased) << "h is written: the FP16 store reads it";

    EXPECT_EQ(itself.fc1ForwardStores, 2);
    EXPECT_EQ(itself.fc2ForwardStores, 2);
    EXPECT_GE(itself.fc1BackwardStores, 2);
    EXPECT_LE(itself.fc1BackwardStores, 3);
    EXPECT_EQ(itself.fc2BackwardStores, 3);
    EXPECT_EQ(itself.fc1WeightQuantizations + itself.fc2WeightQuantizations, 0u);
    EXPECT_EQ(itself.copiesOnH, 0);
    EXPECT_EQ(fp32.fc1ForwardStores + fp32.fc1BackwardStores + fp32.fc2ForwardStores + fp32.fc2BackwardStores, 0);
    EXPECT_EQ(fp32.fc1WeightQuantizations + fp32.fc2WeightQuantizations, 0u);

    EXPECT_EQ(scaled.fc2GradientDataType, Impl::DataType::FP32);
    EXPECT_TRUE(scaled.weightsFinite);
    EXPECT_TRUE(itself.weightsFinite);
    EXPECT_TRUE(fp32.weightsFinite);

    // Shared or not, the copies are the same bytes under the same exponents (each store sees the same writes), so the
    // network trains to the same weights, to the GEMMs' own rounding.
    const double fc1Shared = relativeDifference(scaled.fc1Weights, itself.fc1Weights);
    const double fc2Shared = relativeDifference(scaled.fc2Weights, itself.fc2Weights);
    std::printf("  weights, copies shared against every plan storing its own: fc1 %.3g, fc2 %.3g\n", fc1Shared, fc2Shared);
    EXPECT_LE(fc1Shared, 1e-4);
    EXPECT_LE(fc2Shared, 1e-4);

    // Both learn, and the scaled network follows the FP32 one: its losses within a percent, its weights within FP16's
    // rounding of the twin's after the steps, both layers' having moved.
    EXPECT_LT(scaled.losses.back(), scaled.losses.front());
    EXPECT_LT(fp32.losses.back(), fp32.losses.front());
    for (int step = 0; step < kSteps; ++step)
        EXPECT_NEAR(scaled.losses[step], fp32.losses[step], 0.01 * fp32.losses[step]) << "step " << step;
    EXPECT_LT(relativeDifference(scaled.fc1Weights, fp32.fc1Weights), 2e-3);
    EXPECT_LT(relativeDifference(scaled.fc2Weights, fp32.fc2Weights), 2e-3);
}

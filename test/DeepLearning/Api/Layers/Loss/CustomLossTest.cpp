#include "DeepLearning/Api/BatchValidity.h"
#include "DeepLearning/Api/Data/Batch.h"
#include "DeepLearning/Api/Layers/Learning/FullyConnected.h"
#include "DeepLearning/Api/Layers/Loss/BinaryCrossEntropy.h"
#include "DeepLearning/Api/Layers/Loss/CustomLoss.h"
#include "DeepLearning/Api/Layers/Loss/LossShaper.h"
#include "DeepLearning/Api/Layers/Loss/MeanAbsoluteError.h"
#include "DeepLearning/Api/Layers/Loss/MeanSquaredError.h"
#include "DeepLearning/Api/Layers/Loss/MultiInputCustomLoss.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/Loss/CustomLoss.h"
#include "DeepLearning/Implementation/Layers/Loss/MultiInputCustomLoss.h"
#include "Utilities/ComputeTopology/MachineEvaluator.h"
#include "Utilities/Expression/CudaKernelExpression.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
using namespace Thor;
namespace Impl = ThorImplementation;
using json = nlohmann::json;

namespace {

std::filesystem::path makeUniqueCustomLossArchiveDir(const std::string& testName) {
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    std::filesystem::path dir = std::filesystem::temp_directory_path() / (testName + "_" + std::to_string(now));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    return dir;
}

Impl::DynamicExpression makeSerializableSquaredErrorLossExpression(const std::string& predictionsName = "predictions",
                                                                   const std::string& labelsName = "labels",
                                                                   const std::string& lossName = "loss",
                                                                   DataType lossDataType = DataType::FP32) {
    Impl::Expression predictions = Impl::Expression::input(predictionsName, DataType::FP32, DataType::FP32);
    Impl::Expression labels = Impl::Expression::input(labelsName, DataType::FP32, DataType::FP32);
    Impl::Expression diff = predictions - labels;
    Impl::Expression loss = (diff * diff).withOutputDType(lossDataType);
    Impl::ExpressionDefinition definition = Impl::ExpressionDefinition::fromOutputs(Impl::Expression::outputs({{lossName, loss}}));
    return Impl::DynamicExpression::fromExpressionDefinition(definition);
}

// A supplied gradient (d loss / d predictions, without the loss weight or loss scaling, which Thor applies).
Impl::DynamicExpression makeSerializableSquaredErrorGradientExpression(const std::string& predictionsName = "predictions",
                                                                       const std::string& labelsName = "labels",
                                                                       DataType predictionsDataType = DataType::FP32) {
    Impl::Expression predictions = Impl::Expression::input(predictionsName, DataType::FP32, DataType::FP32);
    Impl::Expression labels = Impl::Expression::input(labelsName, DataType::FP32, DataType::FP32);
    Impl::Expression gradient = ((predictions - labels) * Impl::Expression(2.0f)).withOutputDType(predictionsDataType);
    Impl::ExpressionDefinition definition =
        Impl::ExpressionDefinition::fromOutputs(Impl::Expression::outputs({{predictionsName + "_grad", gradient}}));
    return Impl::DynamicExpression::fromExpressionDefinition(definition);
}

Impl::DynamicExpression makeSerializableValidityAwareLossExpression() {
    Impl::Expression predictions = Impl::Expression::input("predictions", DataType::FP32, DataType::FP32);
    Impl::Expression labels = Impl::Expression::input("labels", DataType::FP32, DataType::FP32);
    Impl::Expression validity = Impl::Expression::input(Thor::BATCH_VALIDITY_MASK_NAME, DataType::FP32, DataType::FP32);
    Impl::Expression validCount = validity.reduce_sum({0, 1}, {0}, DataType::FP32);
    Impl::Expression diff = predictions - labels;
    Impl::ExpressionDefinition definition =
        Impl::ExpressionDefinition::fromOutputs(Impl::Expression::outputs({{"loss", diff * diff + validCount}}));
    return Impl::DynamicExpression::fromExpressionDefinition(definition);
}

// Deliberately not the loss's derivative: it reads the validity mask, which a supplied gradient may do.
Impl::DynamicExpression makeSerializableValidityAwareGradientExpression() {
    Impl::Expression predictions = Impl::Expression::input("predictions", DataType::FP32, DataType::FP32);
    Impl::Expression labels = Impl::Expression::input("labels", DataType::FP32, DataType::FP32);
    Impl::Expression validity = Impl::Expression::input(Thor::BATCH_VALIDITY_MASK_NAME, DataType::FP32, DataType::FP32);
    Impl::Expression validCount = validity.reduce_sum({0, 1}, {0}, DataType::FP32);
    Impl::Expression gradient =
        ((predictions - labels) * validCount).withOutputDType(DataType::FP32);
    Impl::ExpressionDefinition definition =
        Impl::ExpressionDefinition::fromOutputs(Impl::Expression::outputs({{"predictions_grad", gradient}}));
    return Impl::DynamicExpression::fromExpressionDefinition(definition);
}

vector<float> runValidityAwareRawLoss(bool multiInput) {
    constexpr uint32_t batchCapacity = 4;
    constexpr uint32_t validExampleCount = 2;
    Network network(multiInput ? "multi_input_validity_aware_loss" : "validity_aware_loss");
    NetworkInput predictions =
        NetworkInput::Builder().network(network).name("predictions").dimensions({1}).dataType(DataType::FP32).build();
    NetworkInput labels = NetworkInput::Builder().network(network).name("labels").dimensions({1}).dataType(DataType::FP32).build();

    Tensor rawLoss;
    if (multiInput) {
        MultiInputCustomLoss loss = MultiInputCustomLoss::Builder()
                                        .network(network)
                                        .lossExpression(makeSerializableValidityAwareLossExpression())
                                        .gradientExpression(makeSerializableValidityAwareGradientExpression())
                                        .input("predictions", predictions.getFeatureOutput().value())
                                        .auxiliaryInput("labels", labels.getFeatureOutput().value())
                                        .usesBatchValidity()
                                        .reportsRawLoss()
                                        .build();
        EXPECT_TRUE(loss.usesBatchValidity());
        EXPECT_TRUE(loss.architectureJson().at("uses_batch_validity").get<bool>());
        EXPECT_FALSE(loss.architectureJson().contains("uses_batch_validity_mask"));
        rawLoss = loss.getRawLoss();
    } else {
        CustomLoss loss = CustomLoss::Builder()
                              .network(network)
                              .lossExpression(makeSerializableValidityAwareLossExpression())
                              .gradientExpression(makeSerializableValidityAwareGradientExpression())
                              .predictions(predictions.getFeatureOutput().value())
                              .labels(labels.getFeatureOutput().value())
                              .usesBatchValidity()
                              .reportsRawLoss()
                              .build();
        EXPECT_TRUE(loss.usesBatchValidity());
        EXPECT_EQ(loss.getPredictionsName(), "predictions");
        EXPECT_EQ(loss.getLabelsName(), "labels");
        EXPECT_TRUE(loss.architectureJson().at("uses_batch_validity").get<bool>());
        EXPECT_FALSE(loss.architectureJson().contains("uses_batch_validity_mask"));
        rawLoss = loss.getRawLoss();
    }
    NetworkOutput::Builder().network(network).name("raw_loss").inputTensor(rawLoss).dataType(DataType::FP32).build();

    shared_ptr<PlacedNetwork> placed = network.place(batchCapacity, /*inferenceOnly=*/true);
    EXPECT_NE(placed, nullptr);

    Impl::TensorPlacement cpuPlacement(Impl::TensorPlacement::MemDevices::CPU);
    Impl::Tensor predictionsCpu(cpuPlacement, Impl::TensorDescriptor(DataType::FP32, {batchCapacity, 1}));
    Impl::Tensor labelsCpu(cpuPlacement, Impl::TensorDescriptor(DataType::FP32, {batchCapacity, 1}));
    const vector<float> predictionValues{1.0f, 3.0f, 100.0f, 200.0f};
    std::copy(predictionValues.begin(), predictionValues.end(), predictionsCpu.getMemPtr<float>());
    std::fill(labelsCpu.getMemPtr<float>(), labelsCpu.getMemPtr<float>() + batchCapacity, 0.0f);

    Batch batch;
    batch.insert("predictions", predictionsCpu);
    batch.insert("labels", labelsCpu);
    batch.setValidExampleCount(validExampleCount);

    map<string, Impl::Tensor> outputs;
    map<string, Event> outputReadyEvents;
    Event done = placed->submitBatch(0, batch, outputs, outputReadyEvents, /*isInferenceOnly=*/true);
    done.synchronize();
    outputReadyEvents.at("raw_loss").synchronize();
    placed->synchronize();

    Impl::Tensor outputCpu = outputs.at("raw_loss").clone(cpuPlacement);
    Stream downloadStream = Stream::getNextDownloadStream(0);
    outputCpu.copyFromAsync(outputs.at("raw_loss"), downloadStream);
    downloadStream.synchronize();
    const float* outputValues = outputCpu.getMemPtr<float>();
    return vector<float>(outputValues, outputValues + batchCapacity);
}

float runValidityAwareGradientUpdate(bool multiInput) {
    constexpr uint32_t batchCapacity = 4;
    constexpr uint32_t validExampleCount = 2;
    constexpr float learningRate = 0.1f;

    Network network(multiInput ? "multi_input_validity_aware_gradient" : "validity_aware_gradient");
    NetworkInput features = NetworkInput::Builder().network(network).name("features").dimensions({1}).dataType(DataType::FP32).build();
    shared_ptr<Sgd> optimizer = Sgd::Builder().initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();
    FullyConnected prediction = FullyConnected::Builder()
                                    .network(network)
                                    .featureInput(features.getFeatureOutput().value())
                                    .numOutputFeatures(1)
                                    .hasBias(false)
                                    .weightsDataType(DataType::FP32)
                                    .computeDataType(DataType::FP32)
                                    .outputDataType(DataType::FP32)
                                    .weightsOptimizer(optimizer)
                                    .noActivation()
                                    .build();
    NetworkInput labels = NetworkInput::Builder().network(network).name("labels").dimensions({1}).dataType(DataType::FP32).build();

    Tensor reportedLoss;
    if (multiInput) {
        MultiInputCustomLoss loss = MultiInputCustomLoss::Builder()
                                        .network(network)
                                        .lossExpression(makeSerializableValidityAwareLossExpression())
                                        .gradientExpression(makeSerializableValidityAwareGradientExpression())
                                        .input("predictions", prediction.getFeatureOutput().value())
                                        .auxiliaryInput("labels", labels.getFeatureOutput().value())
                                        .usesBatchValidity()
                                        .reportsBatchLoss()
                                        .build();
        reportedLoss = loss.getLoss();
    } else {
        CustomLoss loss = CustomLoss::Builder()
                              .network(network)
                              .lossExpression(makeSerializableValidityAwareLossExpression())
                              .gradientExpression(makeSerializableValidityAwareGradientExpression())
                              .predictions(prediction.getFeatureOutput().value())
                              .labels(labels.getFeatureOutput().value())
                              .usesBatchValidity()
                              .reportsBatchLoss()
                              .build();
        reportedLoss = loss.getLoss();
    }
    NetworkOutput::Builder().network(network).name("loss").inputTensor(reportedLoss).dataType(DataType::FP32).build();

    shared_ptr<PlacedNetwork> placed = network.place(batchCapacity, /*inferenceOnly=*/false);
    if (placed == nullptr)
        throw runtime_error("Validity-aware gradient test failed to place the network.");

    Impl::StampedNetwork& stampedNetwork = placed->getStampedNetwork(0);
    auto physicalPrediction = dynamic_pointer_cast<Impl::CustomLayer>(stampedNetwork.getPhysicalLayerFromApiLayer(prediction.getId()));
    if (physicalPrediction == nullptr)
        throw runtime_error("Validity-aware gradient test could not find the physical prediction layer.");
    shared_ptr<Impl::PhysicalParameter> weightsParameter = physicalPrediction->getParameter("weights");
    if (weightsParameter == nullptr || !weightsParameter->getStorage().has_value())
        throw runtime_error("Validity-aware gradient test could not access prediction weights.");

    Impl::Tensor weights = weightsParameter->getStorage().value();
    Impl::TensorPlacement cpuPlacement(Impl::TensorPlacement::MemDevices::CPU);
    Impl::Tensor weightsCpu = weights.clone(cpuPlacement);
    weightsCpu.getMemPtr<float>()[0] = 1.0f;
    Stream parameterStream = physicalPrediction->getStreams().front();
    weights.copyFromAsync(weightsCpu, parameterStream);
    parameterStream.synchronize();

    Impl::Tensor featuresCpu(cpuPlacement, Impl::TensorDescriptor(DataType::FP32, {batchCapacity, 1}));
    Impl::Tensor labelsCpu(cpuPlacement, Impl::TensorDescriptor(DataType::FP32, {batchCapacity, 1}));
    std::fill(featuresCpu.getMemPtr<float>(), featuresCpu.getMemPtr<float>() + batchCapacity, 1.0f);
    std::fill(labelsCpu.getMemPtr<float>(), labelsCpu.getMemPtr<float>() + batchCapacity, 0.0f);

    Batch batch;
    batch.insert("features", featuresCpu);
    batch.insert("labels", labelsCpu);
    batch.setValidExampleCount(validExampleCount);

    map<string, Impl::Tensor> outputs;
    map<string, Event> outputReadyEvents;
    Event done = placed->submitBatch(0, batch, outputs, outputReadyEvents, /*isInferenceOnly=*/false);
    done.synchronize();
    outputReadyEvents.at("loss").synchronize();
    placed->synchronize();

    Stream downloadStream = Stream::getNextDownloadStream(0);
    weightsCpu.copyFromAsync(weights, downloadStream);
    downloadStream.synchronize();
    return weightsCpu.getMemPtr<float>()[0];
}

Impl::DynamicExpression makeCudaSquaredErrorLossExpression() {
    auto kernel = Impl::CudaKernelExpression::builder("custom_loss_cuda_squared_error")
                      .source(R"cuda(
extern "C" __global__
void custom_loss_cuda_squared_error_kernel(const float* predictions,
                                           const float* labels,
                                           float* loss,
                                           int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float diff = predictions[i] - labels[i];
        loss[i] = diff * diff;
    }
}
)cuda")
                      .entry("custom_loss_cuda_squared_error_kernel")
                      .input("predictions", DataType::FP32)
                      .input("labels", DataType::FP32)
                      .outputLike("loss", DataType::FP32, "predictions")
                      .scalar("n", DataType::INT64, Impl::CudaKernelExpression::DimExpr::numel("loss"))
                      .launchGrid1D(Impl::CudaKernelExpression::DimExpr::numel("loss"), 128)
                      .build();
    return kernel.asDynamicExpression();
}

Impl::DynamicExpression makeCudaSquaredErrorGradientExpression() {
    auto kernel = Impl::CudaKernelExpression::builder("custom_loss_cuda_squared_error_gradient")
                      .source(R"cuda(
extern "C" __global__
void custom_loss_cuda_squared_error_gradient_kernel(const float* predictions,
                                                    const float* labels,
                                                    float* predictions_grad,
                                                    float scale,
                                                    int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        predictions_grad[i] = scale * (predictions[i] - labels[i]);
    }
}
)cuda")
                      .entry("custom_loss_cuda_squared_error_gradient_kernel")
                      .input("predictions", DataType::FP32)
                      .input("labels", DataType::FP32)
                      .outputLike("predictions_grad", DataType::FP32, "predictions")
                      .scalar("scale", DataType::FP32, 2.0f)
                      .scalar("n", DataType::INT64, Impl::CudaKernelExpression::DimExpr::numel("predictions_grad"))
                      .launchGrid1D(Impl::CudaKernelExpression::DimExpr::numel("predictions_grad"), 128)
                      .build();
    return kernel.asDynamicExpression();
}

float runCudaCustomLossGradientUpdate() {
    constexpr uint32_t batchCapacity = 4;
    constexpr float learningRate = 0.1f;

    const std::filesystem::path keyCaptureDir = makeUniqueCustomLossArchiveDir("cuda_custom_loss_gradient_update_keys");
    const std::filesystem::path keyCapturePath = keyCaptureDir / "cuda_keys.json";

    Network network("cuda_custom_loss_gradient_update");
    NetworkInput features = NetworkInput::Builder().network(network).name("features").dimensions({1}).dataType(DataType::FP32).build();
    shared_ptr<Sgd> optimizer = Sgd::Builder().initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();
    FullyConnected prediction = FullyConnected::Builder()
                                    .network(network)
                                    .featureInput(features.getFeatureOutput().value())
                                    .numOutputFeatures(1)
                                    .hasBias(false)
                                    .weightsDataType(DataType::FP32)
                                    .computeDataType(DataType::FP32)
                                    .outputDataType(DataType::FP32)
                                    .weightsOptimizer(optimizer)
                                    .noActivation()
                                    .build();
    NetworkInput labels = NetworkInput::Builder().network(network).name("labels").dimensions({1}).dataType(DataType::FP32).build();
    CustomLoss loss = CustomLoss::Builder()
                          .network(network)
                          .lossExpression(makeCudaSquaredErrorLossExpression())
                          .gradientExpression(makeCudaSquaredErrorGradientExpression())
                          .predictions(prediction.getFeatureOutput().value())
                          .labels(labels.getFeatureOutput().value())
                          .reportsBatchLoss()
                          .build();
    NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(DataType::FP32).build();

    // Training networks containing user CUDA must configure out-of-band key capture before placement.
    // This test does not need to save the model; configuring the capture target is enough to exercise
    // the same release-safety contract as a real training run.
    network.captureCudaKernelSaveKeysToFile(keyCapturePath.string());

    shared_ptr<PlacedNetwork> placed = network.place(batchCapacity, /*inferenceOnly=*/false);
    if (placed == nullptr)
        throw runtime_error("CUDA CustomLoss gradient test failed to place the network.");

    Impl::StampedNetwork& stampedNetwork = placed->getStampedNetwork(0);
    auto physicalPrediction = dynamic_pointer_cast<Impl::CustomLayer>(stampedNetwork.getPhysicalLayerFromApiLayer(prediction.getId()));
    if (physicalPrediction == nullptr)
        throw runtime_error("CUDA CustomLoss gradient test could not find the physical prediction layer.");
    shared_ptr<Impl::PhysicalParameter> weightsParameter = physicalPrediction->getParameter("weights");
    if (weightsParameter == nullptr || !weightsParameter->getStorage().has_value())
        throw runtime_error("CUDA CustomLoss gradient test could not access prediction weights.");

    Impl::Tensor weights = weightsParameter->getStorage().value();
    Impl::TensorPlacement cpuPlacement(Impl::TensorPlacement::MemDevices::CPU);
    Impl::Tensor weightsCpu = weights.clone(cpuPlacement);
    weightsCpu.getMemPtr<float>()[0] = 1.0f;
    Stream parameterStream = physicalPrediction->getStreams().front();
    weights.copyFromAsync(weightsCpu, parameterStream);
    parameterStream.synchronize();

    Impl::Tensor featuresCpu(cpuPlacement, Impl::TensorDescriptor(DataType::FP32, {batchCapacity, 1}));
    Impl::Tensor labelsCpu(cpuPlacement, Impl::TensorDescriptor(DataType::FP32, {batchCapacity, 1}));
    std::fill(featuresCpu.getMemPtr<float>(), featuresCpu.getMemPtr<float>() + batchCapacity, 1.0f);
    std::fill(labelsCpu.getMemPtr<float>(), labelsCpu.getMemPtr<float>() + batchCapacity, 0.0f);

    Batch batch;
    batch.insert("features", featuresCpu);
    batch.insert("labels", labelsCpu);

    map<string, Impl::Tensor> outputs;
    map<string, Event> outputReadyEvents;
    Event done = placed->submitBatch(0, batch, outputs, outputReadyEvents, /*isInferenceOnly=*/false);
    done.synchronize();
    outputReadyEvents.at("loss").synchronize();
    placed->synchronize();

    Stream downloadStream = Stream::getNextDownloadStream(0);
    weightsCpu.copyFromAsync(weights, downloadStream);
    downloadStream.synchronize();
    const float updatedWeight = weightsCpu.getMemPtr<float>()[0];
    std::filesystem::remove_all(keyCaptureDir);
    return updatedWeight;
}

Impl::DynamicExpression makeSerializableConditionalSquaredErrorLossExpression() {
    Impl::Expression predictions = Impl::Expression::input("predictions", DataType::FP32, DataType::FP32);
    Impl::Expression labels = Impl::Expression::input("labels", DataType::FP32, DataType::FP32);
    Impl::Expression diff = predictions - labels;
    Impl::Expression rawLoss = (diff * diff).withOutputDType(DataType::FP32);
    Impl::Expression predicate = labels.reduce_sum().greaterThan(Impl::Expression::constantScalar(0.0));
    Impl::Outputs thenBranch = Impl::Expression::outputs({{"loss", rawLoss}});
    Impl::Outputs elseBranch = Impl::Expression::outputs(
        {{"loss", (rawLoss * Impl::Expression::constantScalar(3.0)).withOutputDType(DataType::FP32)}});
    Impl::ExpressionDefinition definition =
        Impl::ExpressionDefinition::fromOutputs(Impl::Outputs::conditional(predicate, thenBranch, elseBranch));
    return Impl::DynamicExpression::fromExpressionDefinition(definition);
}

Impl::DynamicExpression makeSerializableConditionalSquaredErrorGradientExpression() {
    Impl::Expression predictions = Impl::Expression::input("predictions", DataType::FP32, DataType::FP32);
    Impl::Expression labels = Impl::Expression::input("labels", DataType::FP32, DataType::FP32);
    Impl::Expression baseGradient = ((predictions - labels) * Impl::Expression(2.0f)).withOutputDType(DataType::FP32);
    Impl::Expression predicate = labels.reduce_sum().greaterThan(Impl::Expression::constantScalar(0.0));
    Impl::Outputs thenBranch = Impl::Expression::outputs({{"predictions_grad", baseGradient}});
    Impl::Outputs elseBranch = Impl::Expression::outputs(
        {{"predictions_grad",
          (baseGradient * Impl::Expression::constantScalar(3.0)).withOutputDType(DataType::FP32)}});
    Impl::ExpressionDefinition definition =
        Impl::ExpressionDefinition::fromOutputs(Impl::Outputs::conditional(predicate, thenBranch, elseBranch));
    return Impl::DynamicExpression::fromExpressionDefinition(definition);
}

struct ConditionalCustomLossResult {
    float rawLoss = 0.0f;
    float updatedWeight = 0.0f;
};

// suppliedGradient: the hand-written conditional gradient; otherwise autodiff derives it from the conditional loss.
ConditionalCustomLossResult runConditionalCustomLossTraining(bool multiInput,
                                                             bool suppliedGradient,
                                                             float labelValue,
                                                             uint32_t batchCapacity = 1,
                                                             uint32_t validExampleCount = 0,
                                                             bool largeInvalidTail = false) {
    constexpr float learningRate = 0.1f;
    constexpr float initialWeight = 2.0f;

    Network network(multiInput ? "multi_input_conditional_custom_loss_training" : "conditional_custom_loss_training");
    NetworkInput features =
        NetworkInput::Builder().network(network).name("features").dimensions({1}).dataType(DataType::FP32).build();
    shared_ptr<Sgd> optimizer = Sgd::Builder().initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();
    FullyConnected prediction = FullyConnected::Builder()
                                    .network(network)
                                    .featureInput(features.getFeatureOutput().value())
                                    .numOutputFeatures(1)
                                    .hasBias(false)
                                    .weightsDataType(DataType::FP32)
                                    .computeDataType(DataType::FP32)
                                    .outputDataType(DataType::FP32)
                                    .weightsOptimizer(optimizer)
                                    .noActivation()
                                    .build();
    NetworkInput labels =
        NetworkInput::Builder().network(network).name("labels").dimensions({1}).dataType(DataType::FP32).build();

    Tensor rawLoss;
    if (multiInput) {
        MultiInputCustomLoss::Builder builder;
        builder.network(network)
            .lossExpression(makeSerializableConditionalSquaredErrorLossExpression())
            .input("predictions", prediction.getFeatureOutput().value())
            .auxiliaryInput("labels", labels.getFeatureOutput().value())
            .lossWeight(0.5f)
            .reportsRawLoss();
        if (suppliedGradient)
            builder.gradientExpression(makeSerializableConditionalSquaredErrorGradientExpression());
        rawLoss = builder.build().getRawLoss();
    } else {
        CustomLoss::Builder builder;
        builder.network(network)
            .lossExpression(makeSerializableConditionalSquaredErrorLossExpression())
            .predictions(prediction.getFeatureOutput().value())
            .labels(labels.getFeatureOutput().value())
            .lossWeight(0.5f)
            .reportsRawLoss();
        if (suppliedGradient)
            builder.gradientExpression(makeSerializableConditionalSquaredErrorGradientExpression());
        rawLoss = builder.build().getRawLoss();
    }
    NetworkOutput::Builder().network(network).name("raw_loss").inputTensor(rawLoss).dataType(DataType::FP32).build();

    shared_ptr<PlacedNetwork> placed = network.place(batchCapacity, /*inferenceOnly=*/false);
    if (placed == nullptr)
        throw runtime_error("Conditional CustomLoss training test failed to place the network.");

    Impl::StampedNetwork& stampedNetwork = placed->getStampedNetwork(0);
    auto physicalPrediction = dynamic_pointer_cast<Impl::CustomLayer>(stampedNetwork.getPhysicalLayerFromApiLayer(prediction.getId()));
    if (physicalPrediction == nullptr)
        throw runtime_error("Conditional CustomLoss training test could not find the physical prediction layer.");
    shared_ptr<Impl::PhysicalParameter> weightsParameter = physicalPrediction->getParameter("weights");
    if (weightsParameter == nullptr || !weightsParameter->getStorage().has_value())
        throw runtime_error("Conditional CustomLoss training test could not access prediction weights.");

    Impl::Tensor weights = weightsParameter->getStorage().value();
    Impl::TensorPlacement cpuPlacement(Impl::TensorPlacement::MemDevices::CPU);
    Impl::Tensor weightsCpu = weights.clone(cpuPlacement);
    weightsCpu.getMemPtr<float>()[0] = initialWeight;
    Stream parameterStream = physicalPrediction->getStreams().front();
    weights.copyFromAsync(weightsCpu, parameterStream);
    parameterStream.synchronize();

    Impl::Tensor featuresCpu(cpuPlacement, Impl::TensorDescriptor(DataType::FP32, {batchCapacity, 1}));
    Impl::Tensor labelsCpu(cpuPlacement, Impl::TensorDescriptor(DataType::FP32, {batchCapacity, 1}));
    for (uint32_t i = 0; i < batchCapacity; ++i) {
        featuresCpu.getMemPtr<float>()[i] =
            largeInvalidTail && validExampleCount != 0 && i >= validExampleCount ? static_cast<float>(100 * (i + 1)) : 1.0f;
        labelsCpu.getMemPtr<float>()[i] = labelValue;
    }

    Batch batch;
    batch.insert("features", featuresCpu);
    batch.insert("labels", labelsCpu);
    if (validExampleCount != 0)
        batch.setValidExampleCount(validExampleCount);

    map<string, Impl::Tensor> outputs;
    map<string, Event> outputReadyEvents;
    Event done = placed->submitBatch(0, batch, outputs, outputReadyEvents, /*isInferenceOnly=*/false);
    done.synchronize();
    outputReadyEvents.at("raw_loss").synchronize();
    placed->synchronize();

    Impl::Tensor lossCpu = outputs.at("raw_loss").clone(cpuPlacement);
    Stream downloadStream = Stream::getNextDownloadStream(0);
    lossCpu.copyFromAsync(outputs.at("raw_loss"), downloadStream);
    weightsCpu.copyFromAsync(weights, downloadStream);
    downloadStream.synchronize();

    return ConditionalCustomLossResult{
        .rawLoss = lossCpu.getMemPtr<float>()[0],
        .updatedWeight = weightsCpu.getMemPtr<float>()[0],
    };
}

Impl::DynamicExpression makeNonSerializableSquaredErrorLossExpression() {
    return Impl::DynamicExpression({"predictions", "labels"},
                                   {"loss"},
                                   [](const Impl::DynamicExpression::TensorMap& inputs,
                                      const Impl::DynamicExpression::TensorMap& outputs,
                                      Stream& stream) -> Impl::DynamicExpressionBuild {
                                       auto predictions = Impl::Expression::input("predictions");
                                       auto labels = Impl::Expression::input("labels");
                                       auto diff = predictions - labels;
                                       auto expressionOutputs = Impl::Expression::outputs({{"loss", diff * diff}});
                                       return Impl::DynamicExpressionBuild{
                                           std::make_shared<Impl::FusedEquation>(
                                               Impl::FusedEquation::compile(expressionOutputs.physicalOutputs(), stream.getGpuNum())),
                                           inputs,
                                           {},
                                           outputs,
                                           {}};
                                   });
}

}  // namespace

TEST(CustomLossApi, CudaBackedLossAndGradientExecuteNumerically) {
    if (MachineEvaluator::instance().getNumGpus() == 0)
        GTEST_SKIP() << "CUDA CustomLoss numerical test requires a GPU";

    constexpr uint32_t batchCapacity = 4;
    Network network("cuda_custom_loss_raw_numerical");
    NetworkInput predictions =
        NetworkInput::Builder().network(network).name("predictions").dimensions({1}).dataType(DataType::FP32).build();
    NetworkInput labels = NetworkInput::Builder().network(network).name("labels").dimensions({1}).dataType(DataType::FP32).build();
    CustomLoss loss = CustomLoss::Builder()
                          .network(network)
                          .lossExpression(makeCudaSquaredErrorLossExpression())
                          .gradientExpression(makeCudaSquaredErrorGradientExpression())
                          .predictions(predictions.getFeatureOutput().value())
                          .labels(labels.getFeatureOutput().value())
                          .reportsRawLoss()
                          .build();
    NetworkOutput::Builder().network(network).name("raw_loss").inputTensor(loss.getRawLoss()).dataType(DataType::FP32).build();

    shared_ptr<PlacedNetwork> placed = network.place(batchCapacity, /*inferenceOnly=*/true);
    ASSERT_NE(placed, nullptr);

    Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    Impl::Tensor predictionsCpu(cpu, Impl::TensorDescriptor(DataType::FP32, {batchCapacity, 1}));
    Impl::Tensor labelsCpu(cpu, Impl::TensorDescriptor(DataType::FP32, {batchCapacity, 1}));
    const vector<float> predictionValues{1.0f, -2.0f, 3.5f, -4.0f};
    const vector<float> labelValues{0.5f, 1.0f, -0.5f, -2.0f};
    std::copy(predictionValues.begin(), predictionValues.end(), predictionsCpu.getMemPtr<float>());
    std::copy(labelValues.begin(), labelValues.end(), labelsCpu.getMemPtr<float>());

    Batch batch;
    batch.insert("predictions", predictionsCpu);
    batch.insert("labels", labelsCpu);
    map<string, Impl::Tensor> outputs;
    map<string, Event> outputReadyEvents;
    Event done = placed->submitBatch(0, batch, outputs, outputReadyEvents, /*isInferenceOnly=*/true);
    done.synchronize();
    outputReadyEvents.at("raw_loss").synchronize();
    placed->synchronize();

    Impl::Tensor outputCpu = outputs.at("raw_loss").clone(cpu);
    Stream downloadStream = Stream::getNextDownloadStream(0);
    outputCpu.copyFromAsync(outputs.at("raw_loss"), downloadStream);
    downloadStream.synchronize();
    const float* actual = outputCpu.getMemPtr<float>();
    const vector<float> expected{0.25f, 9.0f, 16.0f, 4.0f};
    for (size_t i = 0; i < expected.size(); ++i)
        EXPECT_NEAR(actual[i], expected[i], 1.0e-5f) << "index " << i;

    EXPECT_NEAR(runCudaCustomLossGradientUpdate(), 0.8f, 1.0e-5f);
}

TEST(CustomLossApi, ConditionalLossAndGradientAreWeightedAndTrainBothBranches) {
    if (MachineEvaluator::instance().getNumGpus() == 0)
        GTEST_SKIP() << "Conditional CustomLoss training test requires a GPU";

    for (bool suppliedGradient : {false, true}) {
        SCOPED_TRACE(suppliedGradient ? "supplied gradient" : "derived gradient");
        const ConditionalCustomLossResult thenResult =
            runConditionalCustomLossTraining(/*multiInput=*/false, suppliedGradient, /*labelValue=*/1.0f);
        EXPECT_NEAR(thenResult.rawLoss, 0.5f, 1.0e-5f);
        EXPECT_NEAR(thenResult.updatedWeight, 1.9f, 1.0e-5f);

        const ConditionalCustomLossResult elseResult =
            runConditionalCustomLossTraining(/*multiInput=*/false, suppliedGradient, /*labelValue=*/-1.0f);
        EXPECT_NEAR(elseResult.rawLoss, 13.5f, 1.0e-5f);
        EXPECT_NEAR(elseResult.updatedWeight, 1.1f, 1.0e-5f);
    }
}

TEST(MultiInputCustomLossApi, ConditionalLossAndGradientAreWeightedAndTrainBothBranches) {
    if (MachineEvaluator::instance().getNumGpus() == 0)
        GTEST_SKIP() << "Conditional MultiInputCustomLoss training test requires a GPU";

    for (bool suppliedGradient : {false, true}) {
        SCOPED_TRACE(suppliedGradient ? "supplied gradient" : "derived gradient");
        const ConditionalCustomLossResult thenResult =
            runConditionalCustomLossTraining(/*multiInput=*/true, suppliedGradient, /*labelValue=*/1.0f);
        EXPECT_NEAR(thenResult.rawLoss, 0.5f, 1.0e-5f);
        EXPECT_NEAR(thenResult.updatedWeight, 1.9f, 1.0e-5f);

        const ConditionalCustomLossResult elseResult =
            runConditionalCustomLossTraining(/*multiInput=*/true, suppliedGradient, /*labelValue=*/-1.0f);
        EXPECT_NEAR(elseResult.rawLoss, 13.5f, 1.0e-5f);
        EXPECT_NEAR(elseResult.updatedWeight, 1.1f, 1.0e-5f);
    }
}

TEST(CustomLossApi, ConditionalGradientFallbackMasksInvalidPartialBatchTail) {
    if (MachineEvaluator::instance().getNumGpus() == 0)
        GTEST_SKIP() << "Conditional CustomLoss partial-batch training test requires a GPU";

    for (bool suppliedGradient : {false, true}) {
        SCOPED_TRACE(suppliedGradient ? "supplied gradient" : "derived gradient");
        const ConditionalCustomLossResult result = runConditionalCustomLossTraining(
            /*multiInput=*/false,
            suppliedGradient,
            /*labelValue=*/1.0f,
            /*batchCapacity=*/4,
            /*validExampleCount=*/2,
            /*largeInvalidTail=*/true);
        EXPECT_NEAR(result.rawLoss, 0.5f, 1.0e-5f);
        EXPECT_NEAR(result.updatedWeight, 1.9f, 1.0e-5f);
    }
}

TEST(CustomLossApi, BuildsAndSerializesExpressionBackedRawLoss) {
    Network network("custom_loss_builds");
    Tensor predictions(DataType::FP32, {3});
    Tensor labels(DataType::FP32, {3});

    CustomLoss customLoss = CustomLoss::Builder()
                                .network(network)
                                .lossExpression(makeSerializableSquaredErrorLossExpression())
                                .predictions(predictions)
                                .labels(labels)
                                .reportsRawLoss()
                                .build();

    ASSERT_TRUE(customLoss.isInitialized());
    ASSERT_EQ(customLoss.getPredictions(), predictions);
    ASSERT_EQ(customLoss.getLabels(), labels);
    ASSERT_EQ(customLoss.getLoss().getDataType(), DataType::FP32);
    ASSERT_EQ(customLoss.getLoss().getDimensions(), vector<uint64_t>({3}));
    ASSERT_EQ(customLoss.getPredictionsName(), string("predictions"));
    ASSERT_EQ(customLoss.getLabelsName(), string("labels"));
    ASSERT_EQ(customLoss.getLossName(), string("loss"));
    ASSERT_FALSE(customLoss.getGradientExpression().has_value());

    shared_ptr<Layer> cloneLayer = customLoss.clone();
    CustomLoss* clone = dynamic_cast<CustomLoss*>(cloneLayer.get());
    ASSERT_NE(clone, nullptr);
    ASSERT_TRUE(clone->isInitialized());
    ASSERT_EQ(clone->getLoss().getDataType(), DataType::FP32);
    ASSERT_EQ(clone->getLoss().getDimensions(), vector<uint64_t>({3}));

    json lossJson = customLoss.architectureJson();
    ASSERT_EQ(lossJson.at("factory").get<string>(), Layer::Factory::Loss.value());
    ASSERT_EQ(lossJson.at("layer_type").get<string>(), string("custom_loss"));
    ASSERT_EQ(lossJson.at("predictions_name").get<string>(), string("predictions"));
    ASSERT_EQ(lossJson.at("labels_name").get<string>(), string("labels"));
    ASSERT_EQ(lossJson.at("loss_name").get<string>(), string("loss"));
    ASSERT_FALSE(lossJson.contains("gradient_name"));
    ASSERT_TRUE(lossJson.contains("loss_expression"));
    // The gradient is derived by autodiff, so nothing of it is saved.
    ASSERT_FALSE(lossJson.contains("gradient_expression"));
}

TEST(CustomLossApi, SuppliedGradientExpressionIsSerialized) {
    Network network("custom_loss_supplied_gradient");
    Tensor predictions(DataType::FP32, {3});
    Tensor labels(DataType::FP32, {3});

    CustomLoss customLoss = CustomLoss::Builder()
                                .network(network)
                                .lossExpression(makeSerializableSquaredErrorLossExpression())
                                .gradientExpression(makeSerializableSquaredErrorGradientExpression())
                                .predictions(predictions)
                                .labels(labels)
                                .reportsRawLoss()
                                .build();

    ASSERT_TRUE(customLoss.getGradientExpression().has_value());
    json lossJson = customLoss.architectureJson();
    ASSERT_TRUE(lossJson.contains("gradient_expression"));
    ASSERT_FALSE(lossJson.contains("gradient_name"));
}

TEST(CustomLossApi, SuppliedGradientMustBeNamedForThePredictions) {
    Network network("custom_loss_supplied_gradient_name");
    Tensor predictions(DataType::FP32, {3});
    Tensor labels(DataType::FP32, {3});

    // A gradient output named anything but "predictions_grad" is not the gradient of "predictions".
    Impl::Expression predictionsInput = Impl::Expression::input("predictions", DataType::FP32, DataType::FP32);
    Impl::Expression labelsInput = Impl::Expression::input("labels", DataType::FP32, DataType::FP32);
    Impl::Expression gradient = (predictionsInput - labelsInput) * Impl::Expression(2.0f);
    Impl::DynamicExpression misnamedGradient = Impl::DynamicExpression::fromExpressionDefinition(
        Impl::ExpressionDefinition::fromOutputs(Impl::Expression::outputs({{"loss_grad", gradient}})));
    EXPECT_THROW((void)CustomLoss::Builder()
                     .network(network)
                     .lossExpression(makeSerializableSquaredErrorLossExpression())
                     .gradientExpression(misnamedGradient)
                     .predictions(predictions)
                     .labels(labels)
                     .reportsRawLoss()
                     .build(),
                 std::runtime_error);
}

TEST(CustomLossApi, CudaKernelLossWithoutABackwardKernelNeedsASuppliedGradient) {
    if (MachineEvaluator::instance().getNumGpus() == 0)
        GTEST_SKIP() << "CUDA CustomLoss construction test requires a GPU";

    Network network("cuda_custom_loss_without_backward");
    Tensor predictions(DataType::FP32, {4});
    Tensor labels(DataType::FP32, {4});

    // Autodiff cannot differentiate a CUDA kernel that declares no backward kernel; building the loss says so.
    EXPECT_THROW((void)CustomLoss::Builder()
                     .network(network)
                     .lossExpression(makeCudaSquaredErrorLossExpression())
                     .predictions(predictions)
                     .labels(labels)
                     .reportsRawLoss()
                     .build(),
                 std::runtime_error);
}

TEST(CustomLossApi, NoReportingKeepsRawLossButGetLossThrows) {
    Network network("custom_loss_no_report");
    Tensor predictions(DataType::FP32, {3});
    Tensor labels(DataType::FP32, {3});

    CustomLoss customLoss = CustomLoss::Builder()
                                .network(network)
                                .lossExpression(makeSerializableSquaredErrorLossExpression())
                                .predictions(predictions)
                                .labels(labels)
                                .reportsNoLoss()
                                .build();

    EXPECT_FALSE(customLoss.reportsLoss());
    EXPECT_EQ(customLoss.getRawLoss().getDimensions(), vector<uint64_t>({3}));
    EXPECT_THROW((void)customLoss.getLoss(), std::runtime_error);
}

TEST(MultiInputCustomLossApi, NoReportingSerializesPhysicalLossAsRaw) {
    Network network("multi_input_custom_loss_no_report");
    Tensor predictions(DataType::FP32, {3});
    Tensor labels(DataType::FP32, {3});

    MultiInputCustomLoss customLoss = MultiInputCustomLoss::Builder()
                                          .network(network)
                                          .lossExpression(makeSerializableSquaredErrorLossExpression())
                                          .input("predictions", predictions)
                                          .auxiliaryInput("labels", labels)
                                          .reportsNoLoss()
                                          .build();

    EXPECT_FALSE(customLoss.reportsLoss());
    EXPECT_THROW((void)customLoss.getLoss(), std::runtime_error);
    EXPECT_EQ(customLoss.architectureJson().at("loss_shape").get<Loss::LossShape>(), Loss::LossShape::RAW);
}

TEST(CustomLossApi, BuilderInfersNonDefaultExpressionNames) {
    Network network("custom_loss_infers_names");
    Tensor predictions(DataType::FP32, {5});
    Tensor labels(DataType::FP32, {5});

    CustomLoss customLoss = CustomLoss::Builder()
                                .network(network)
                                .lossExpression(makeSerializableSquaredErrorLossExpression("y_hat", "target", "mse"))
                                .predictions(predictions)
                                .labels(labels)
                                .reportsRawLoss()
                                .build();

    ASSERT_EQ(customLoss.getPredictionsName(), string("y_hat"));
    ASSERT_EQ(customLoss.getLabelsName(), string("target"));
    ASSERT_EQ(customLoss.getLossName(), string("mse"));
    ASSERT_EQ(customLoss.getLoss().getDimensions(), vector<uint64_t>({5}));
}

TEST(CustomLossApi, RejectsGradientDescriptorMismatch) {
    Network network("custom_loss_rejects_gradient_mismatch");
    Tensor predictions(DataType::FP16, {3});
    Tensor labels(DataType::FP32, {3});

    EXPECT_THROW(CustomLoss::Builder()
                     .network(network)
                     .lossExpression(makeSerializableSquaredErrorLossExpression())
                     .gradientExpression(makeSerializableSquaredErrorGradientExpression())
                     .predictions(predictions)
                     .labels(labels)
                     .reportsRawLoss()
                     .build(),
                 std::runtime_error);
}

TEST(CustomLossApi, RejectsSavingNonSerializableLossExpression) {
    Network network("custom_loss_rejects_nonserializable_expression");
    Tensor predictions(DataType::FP32, {3});
    Tensor labels(DataType::FP32, {3});

    CustomLoss customLoss = CustomLoss::Builder()
                                .network(network)
                                .lossExpression(makeNonSerializableSquaredErrorLossExpression())
                                .predictions(predictions)
                                .labels(labels)
                                .reportsRawLoss()
                                .build();

    EXPECT_THROW(customLoss.architectureJson(), std::runtime_error);
}

TEST(BinaryCrossEntropyApi, PublicBuilderBacksRawLossWithCustomLoss) {
    Network network("bce_backed_by_custom_loss");
    Tensor predictions(DataType::FP32, {100});
    Tensor labels(DataType::FP32, {100});

    BinaryCrossEntropy bce = BinaryCrossEntropy::Builder()
                                 .network(network)
                                 .predictions(predictions)
                                 .labels(labels)
                                 .reportsRawLoss()
                                 .lossDataType(DataType::FP32)
                                 .build();

    ASSERT_TRUE(bce.isInitialized());
    ASSERT_EQ(bce.getLoss().getDataType(), DataType::FP32);
    ASSERT_EQ(bce.getLoss().getDimensions(), vector<uint64_t>({100}));

    bool foundCustomLoss = false;
    bool foundRawBinaryCrossEntropy = false;
    for (uint32_t i = 0; i < network.getNumLayers(); ++i) {
        shared_ptr<Layer> layer = network.getLayer(i);
        foundCustomLoss = foundCustomLoss || static_cast<bool>(dynamic_pointer_cast<CustomLoss>(layer));
        foundRawBinaryCrossEntropy = foundRawBinaryCrossEntropy || static_cast<bool>(dynamic_pointer_cast<BinaryCrossEntropy>(layer));
    }
    ASSERT_TRUE(foundCustomLoss);
    ASSERT_FALSE(foundRawBinaryCrossEntropy);
}

TEST(MAEApi, PublicBuilderBacksRawLossWithCustomLoss) {
    Network network("mae_backed_by_custom_loss");
    Tensor predictions(DataType::FP32, {100});
    Tensor labels(DataType::FP32, {100});

    MAE mae = MAE::Builder().network(network).predictions(predictions).labels(labels).reportsRawLoss().lossDataType(DataType::FP32).build();

    ASSERT_TRUE(mae.isInitialized());
    ASSERT_EQ(mae.getLoss().getDataType(), DataType::FP32);
    ASSERT_EQ(mae.getLoss().getDimensions(), vector<uint64_t>({100}));

    bool foundCustomLoss = false;
    bool foundRawMAE = false;
    for (uint32_t i = 0; i < network.getNumLayers(); ++i) {
        shared_ptr<Layer> layer = network.getLayer(i);
        foundCustomLoss = foundCustomLoss || static_cast<bool>(dynamic_pointer_cast<CustomLoss>(layer));
        foundRawMAE = foundRawMAE || static_cast<bool>(dynamic_pointer_cast<MAE>(layer));
    }
    ASSERT_TRUE(foundCustomLoss);
    ASSERT_FALSE(foundRawMAE);
}

TEST(MSEApi, PublicBuilderBacksRawLossWithCustomLoss) {
    Network network("mse_backed_by_custom_loss");
    Tensor predictions(DataType::FP32, {100});
    Tensor labels(DataType::FP32, {100});

    MSE mse = MSE::Builder().network(network).predictions(predictions).labels(labels).reportsRawLoss().lossDataType(DataType::FP32).build();

    ASSERT_TRUE(mse.isInitialized());
    ASSERT_EQ(mse.getLoss().getDataType(), DataType::FP32);
    ASSERT_EQ(mse.getLoss().getDimensions(), vector<uint64_t>({100}));

    bool foundCustomLoss = false;
    bool foundRawMSE = false;
    for (uint32_t i = 0; i < network.getNumLayers(); ++i) {
        shared_ptr<Layer> layer = network.getLayer(i);
        foundCustomLoss = foundCustomLoss || static_cast<bool>(dynamic_pointer_cast<CustomLoss>(layer));
        foundRawMSE = foundRawMSE || static_cast<bool>(dynamic_pointer_cast<MSE>(layer));
    }
    ASSERT_TRUE(foundCustomLoss);
    ASSERT_FALSE(foundRawMSE);
}

TEST(MultiInputCustomLossApi, WeightedMseKeepsTrainingGradientWhenPredictionIsReportedFirst) {
    if (MachineEvaluator::instance().getNumGpus() == 0)
        GTEST_SKIP() << "Weighted MSE gradient-origin regression requires a GPU";

    shared_ptr<Sgd> sgd = Sgd::Builder().initialLearningRate(0.01f).decay(0.0f).momentum(0.0f).build();

    Network network("weighted_mse_reported_prediction_gradient_origin");
    NetworkInput features =
        NetworkInput::Builder().network(network).name("features").dimensions({1}).dataType(DataType::FP32).build();
    FullyConnected prediction = FullyConnected::Builder()
                                    .network(network)
                                    .featureInput(features.getFeatureOutput().value())
                                    .numOutputFeatures(1)
                                    .hasBias(false)
                                    .weightsDataType(DataType::FP32)
                                    .computeDataType(DataType::FP32)
                                    .outputDataType(DataType::FP32)
                                    .weightsOptimizer(sgd)
                                    .noActivation()
                                    .build();

    // Connect a reporting-only consumer before the weighted loss. The physical
    // producer may consequently report backPropagateError=false when the loss
    // later connects, but the loss is itself the training gradient origin.
    NetworkOutput::Builder()
        .network(network)
        .name("prediction")
        .inputTensor(prediction.getFeatureOutput().value())
        .dataType(DataType::FP32)
        .build();

    NetworkInput labels =
        NetworkInput::Builder().network(network).name("labels").dimensions({1}).dataType(DataType::FP32).build();
    NetworkInput weights =
        NetworkInput::Builder().network(network).name("weights").dimensions({1}).dataType(DataType::FP32).build();
    MSE mse = MSE::Builder()
                  .network(network)
                  .predictions(prediction.getFeatureOutput().value())
                  .labels(labels.getFeatureOutput().value())
                  .exampleWeights(weights.getFeatureOutput().value())
                  .lossDataType(DataType::FP32)
                  .reportsRawLoss()
                  .build();
    NetworkOutput::Builder().network(network).name("loss").inputTensor(mse.getLoss()).dataType(DataType::FP32).build();

    shared_ptr<PlacedNetwork> placed = network.place(/*batchSize=*/2, /*inferenceOnly=*/false);
    ASSERT_NE(placed, nullptr);

    shared_ptr<MultiInputCustomLoss> rawLoss;
    for (uint32_t i = 0; i < network.getNumLayers(); ++i) {
        rawLoss = dynamic_pointer_cast<MultiInputCustomLoss>(network.getLayer(i));
        if (rawLoss != nullptr)
            break;
    }
    ASSERT_NE(rawLoss, nullptr);

    Impl::StampedNetwork& stampedNetwork = placed->getStampedNetwork(0);
    auto physicalRawLoss =
        dynamic_pointer_cast<Impl::MultiInputCustomLoss>(stampedNetwork.getPhysicalLayerFromApiLayer(rawLoss->getId()));
    ASSERT_NE(physicalRawLoss, nullptr);
    ASSERT_TRUE(physicalRawLoss->getErrorOutput(0).has_value());
}

TEST(CustomLossApi, PartialBatchMasksFusedGradientAndNormalizesUpdateByValidExamples) {
    if (MachineEvaluator::instance().getNumGpus() == 0)
        GTEST_SKIP() << "CustomLoss partial-batch execution test requires a GPU";

    constexpr uint32_t batchCapacity = 4;
    constexpr uint32_t validExampleCount = 2;
    constexpr float learningRate = 0.1f;

    shared_ptr<Sgd> sgd = Sgd::Builder().initialLearningRate(learningRate).decay(0.0f).momentum(0.0f).build();

    Network network("custom_loss_partial_batch_fused_gradient");
    NetworkInput features = NetworkInput::Builder().network(network).name("features").dimensions({1}).dataType(DataType::FP32).build();
    FullyConnected fc = FullyConnected::Builder()
                            .network(network)
                            .featureInput(features.getFeatureOutput().value())
                            .numOutputFeatures(2)
                            .hasBias(false)
                            .weightsDataType(DataType::FP32)
                            .computeDataType(DataType::FP32)
                            .outputDataType(DataType::FP32)
                            .weightsOptimizer(sgd)
                            .noActivation()
                            .build();
    NetworkInput labels = NetworkInput::Builder().network(network).name("labels").dimensions({2}).dataType(DataType::FP32).build();
    MSE mse = MSE::Builder()
                  .network(network)
                  .predictions(fc.getFeatureOutput().value())
                  .labels(labels.getFeatureOutput().value())
                  .lossDataType(DataType::FP32)
                  .reportsBatchLoss()
                  .build();
    NetworkOutput lossOutput =
        NetworkOutput::Builder().network(network).name("loss").inputTensor(mse.getLoss()).dataType(DataType::FP32).build();

    shared_ptr<PlacedNetwork> placed = network.place(batchCapacity, /*inferenceOnly=*/false);
    ASSERT_NE(placed, nullptr);

    Impl::StampedNetwork& stampedNetwork = placed->getStampedNetwork(0);
    auto physicalFc = dynamic_pointer_cast<Impl::CustomLayer>(stampedNetwork.getPhysicalLayerFromApiLayer(fc.getId()));
    ASSERT_NE(physicalFc, nullptr);
    ASSERT_EQ(physicalFc->getNumFusedCustomLossGradients(), 1u);

    shared_ptr<Impl::PhysicalParameter> weightsParameter = physicalFc->getParameter("weights");
    ASSERT_NE(weightsParameter, nullptr);
    ASSERT_TRUE(weightsParameter->getStorage().has_value());
    Impl::Tensor weights = weightsParameter->getStorage().value();
    Impl::TensorPlacement cpuPlacement(Impl::TensorPlacement::MemDevices::CPU);
    Impl::Tensor weightsCpu = weights.clone(cpuPlacement);
    weightsCpu.getMemPtr<float>()[0] = 1.0f;
    weightsCpu.getMemPtr<float>()[1] = 2.0f;
    Stream parameterStream = physicalFc->getStreams().front();
    weights.copyFromAsync(weightsCpu, parameterStream);
    parameterStream.synchronize();

    Impl::Tensor featuresCpu(cpuPlacement, Impl::TensorDescriptor(DataType::FP32, {batchCapacity, 1}));
    Impl::Tensor labelsCpu(cpuPlacement, Impl::TensorDescriptor(DataType::FP32, {batchCapacity, 2}));
    const float featureValues[] = {1.0f, 2.0f, 100.0f, 200.0f};
    for (uint32_t i = 0; i < batchCapacity; ++i) {
        featuresCpu.getMemPtr<float>()[i] = featureValues[i];
        labelsCpu.getMemPtr<float>()[2 * i] = 0.0f;
        labelsCpu.getMemPtr<float>()[2 * i + 1] = 0.0f;
    }

    Batch batch;
    batch.insert("features", featuresCpu);
    batch.insert("labels", labelsCpu);
    batch.setValidExampleCount(validExampleCount);

    map<string, Impl::Tensor> outputs;
    map<string, Event> outputReadyEvents;
    Event done = placed->submitBatch(0, batch, outputs, outputReadyEvents, /*isInferenceOnly=*/false);
    done.synchronize();
    outputReadyEvents.at("loss").synchronize();
    placed->synchronize();

    Impl::Tensor lossCpu = outputs.at("loss").clone(cpuPlacement);
    Stream downloadStream = Stream::getNextDownloadStream(0);
    lossCpu.copyFromAsync(outputs.at("loss"), downloadStream);
    weightsCpu.copyFromAsync(weights, downloadStream);
    downloadStream.synchronize();

    EXPECT_FLOAT_EQ(lossCpu.getMemPtr<float>()[0], 12.5f);
    EXPECT_NEAR(weightsCpu.getMemPtr<float>()[0], 0.5f, 1.0e-5f);
    EXPECT_NEAR(weightsCpu.getMemPtr<float>()[1], 1.0f, 1.0e-5f);
}

TEST(CustomLossApi, Rank3PrefixPreservingFusedGradientUsesReshapeCompatibleValidityMask) {
    if (MachineEvaluator::instance().getNumGpus() == 0)
        GTEST_SKIP() << "Rank-3 fused CustomLoss validity-mask placement regression requires a GPU";

    constexpr uint32_t batchCapacity = 3;
    constexpr uint32_t sequenceLength = 7;
    constexpr uint32_t inputFeatures = 5;
    constexpr uint32_t outputFeatures = 4;

    shared_ptr<Sgd> sgd = Sgd::Builder().initialLearningRate(0.01f).decay(0.0f).momentum(0.0f).build();

    Network network("custom_loss_rank3_prefix_fused_gradient_validity");
    NetworkInput features = NetworkInput::Builder()
                                .network(network)
                                .name("features")
                                .dimensions({sequenceLength, inputFeatures})
                                .dataType(DataType::FP32)
                                .build();
    FullyConnected fc = FullyConnected::Builder()
                            .network(network)
                            .featureInput(features.getFeatureOutput().value())
                            .numOutputFeatures(outputFeatures)
                            .preserveInputPrefixDimensions(true)
                            .hasBias(false)
                            .weightsDataType(DataType::FP32)
                            .computeDataType(DataType::FP32)
                            .outputDataType(DataType::FP32)
                            .weightsOptimizer(sgd)
                            .noActivation()
                            .build();
    NetworkInput labels = NetworkInput::Builder()
                              .network(network)
                              .name("labels")
                              .dimensions({sequenceLength, outputFeatures})
                              .dataType(DataType::FP32)
                              .build();
    MSE mse = MSE::Builder()
                  .network(network)
                  .predictions(fc.getFeatureOutput().value())
                  .labels(labels.getFeatureOutput().value())
                  .lossDataType(DataType::FP32)
                  .reportsBatchLoss()
                  .build();
    NetworkOutput::Builder()
        .network(network)
        .name("loss")
        .inputTensor(mse.getLoss())
        .dataType(DataType::FP32)
        .build();

    shared_ptr<PlacedNetwork> placed;
    ASSERT_NO_THROW(placed = network.place(batchCapacity, /*inferenceOnly=*/false));
    ASSERT_NE(placed, nullptr);

    Impl::StampedNetwork& stampedNetwork = placed->getStampedNetwork(0);
    auto physicalFc = dynamic_pointer_cast<Impl::CustomLayer>(stampedNetwork.getPhysicalLayerFromApiLayer(fc.getId()));
    ASSERT_NE(physicalFc, nullptr);
    EXPECT_EQ(physicalFc->getNumFusedCustomLossGradients(), 1u);
}

TEST(CustomLossApi, OptionalValidityMaskIsAvailableInsideLossExpression) {
    if (MachineEvaluator::instance().getNumGpus() == 0)
        GTEST_SKIP() << "CustomLoss validity-mask execution test requires a GPU";
    EXPECT_EQ(runValidityAwareRawLoss(/*multiInput=*/false), (vector<float>{3.0f, 11.0f, 0.0f, 0.0f}));
}

TEST(MultiInputCustomLossApi, OptionalValidityMaskIsAvailableInsideLossExpression) {
    if (MachineEvaluator::instance().getNumGpus() == 0)
        GTEST_SKIP() << "MultiInputCustomLoss validity-mask execution test requires a GPU";
    EXPECT_EQ(runValidityAwareRawLoss(/*multiInput=*/true), (vector<float>{3.0f, 11.0f, 0.0f, 0.0f}));
}

TEST(CustomLossApi, OptionalValidityMaskIsAvailableInsideFusedGradientExpression) {
    if (MachineEvaluator::instance().getNumGpus() == 0)
        GTEST_SKIP() << "CustomLoss validity-mask gradient test requires a GPU";
    EXPECT_NEAR(runValidityAwareGradientUpdate(/*multiInput=*/false), 0.8f, 1.0e-5f);
}

TEST(MultiInputCustomLossApi, OptionalValidityMaskIsAvailableInsideGradientExpression) {
    if (MachineEvaluator::instance().getNumGpus() == 0)
        GTEST_SKIP() << "MultiInputCustomLoss validity-mask gradient test requires a GPU";
    EXPECT_NEAR(runValidityAwareGradientUpdate(/*multiInput=*/true), 0.8f, 1.0e-5f);
}

TEST(CustomLossApi, BatchValidityDeclarationMustMatchBothExpressionContracts) {
    Network network("custom_loss_validity_mask_contract");
    Tensor predictions(DataType::FP32, {1});
    Tensor labels(DataType::FP32, {1});

    EXPECT_THROW((void)CustomLoss::Builder()
                     .network(network)
                     .lossExpression(makeSerializableValidityAwareLossExpression())
                     .gradientExpression(makeSerializableValidityAwareGradientExpression())
                     .predictions(predictions)
                     .labels(labels)
                     .reportsRawLoss()
                     .build(),
                 std::runtime_error);
    EXPECT_THROW((void)CustomLoss::Builder()
                     .network(network)
                     .lossExpression(makeSerializableSquaredErrorLossExpression())
                     .predictions(predictions)
                     .labels(labels)
                     .usesBatchValidity()
                     .reportsRawLoss()
                     .build(),
                 std::runtime_error);
}

TEST(MultiInputCustomLossApi, BatchValidityDeclarationMustMatchBothExpressionContracts) {
    Network network("multi_input_custom_loss_validity_mask_contract");
    Tensor predictions(DataType::FP32, {1});
    Tensor labels(DataType::FP32, {1});

    EXPECT_THROW((void)MultiInputCustomLoss::Builder()
                     .network(network)
                     .lossExpression(makeSerializableValidityAwareLossExpression())
                     .gradientExpression(makeSerializableValidityAwareGradientExpression())
                     .input("predictions", predictions)
                     .auxiliaryInput("labels", labels)
                     .reportsRawLoss()
                     .build(),
                 std::runtime_error);
    EXPECT_THROW((void)MultiInputCustomLoss::Builder()
                     .network(network)
                     .lossExpression(makeSerializableSquaredErrorLossExpression())
                     .input("predictions", predictions)
                     .auxiliaryInput("labels", labels)
                     .usesBatchValidity()
                     .reportsRawLoss()
                     .build(),
                 std::runtime_error);
}

TEST(CustomLossApi, FullBatchRequirementIsSerializedAndPropagatedToPhysicalLoss) {
    Network network("custom_loss_full_batch_requirement");
    Tensor predictions(DataType::FP32, {1});
    Tensor labels(DataType::FP32, {1});
    CustomLoss loss = CustomLoss::Builder()
                          .network(network)
                          .lossExpression(makeSerializableSquaredErrorLossExpression())
                          .predictions(predictions)
                          .labels(labels)
                          .requiresFullBatch()
                          .reportsRawLoss()
                          .build();
    EXPECT_TRUE(loss.requiresFullBatch());
    EXPECT_TRUE(loss.architectureJson().at("requires_full_batch").get<bool>());

    Impl::CustomLoss physical(makeSerializableSquaredErrorLossExpression(),
                              std::nullopt,
                              "predictions",
                              "labels",
                              "loss",
                              DataType::FP32,
                              std::nullopt,
                              /*usesBatchValidity=*/false,
                              /*requiresFullBatch=*/true);
    EXPECT_FALSE(physical.supportsPartialBatches());
}

TEST(MultiInputCustomLossApi, FullBatchRequirementIsSerializedAndPropagatedToPhysicalLoss) {
    Network network("multi_input_custom_loss_full_batch_requirement");
    Tensor predictions(DataType::FP32, {1});
    Tensor labels(DataType::FP32, {1});
    MultiInputCustomLoss loss = MultiInputCustomLoss::Builder()
                                    .network(network)
                                    .lossExpression(makeSerializableSquaredErrorLossExpression())
                                    .input("predictions", predictions)
                                    .auxiliaryInput("labels", labels)
                                    .requiresFullBatch()
                                    .reportsRawLoss()
                                    .build();
    EXPECT_TRUE(loss.requiresFullBatch());
    EXPECT_TRUE(loss.architectureJson().at("requires_full_batch").get<bool>());

    Impl::MultiInputCustomLoss physical(makeSerializableSquaredErrorLossExpression(),
                                        std::nullopt,
                                        {"predictions", "labels"},
                                        {true, false},
                                        "loss",
                                        DataType::FP32,
                                        std::nullopt,
                                        /*usesBatchValidity=*/false,
                                        /*requiresFullBatch=*/true);
    EXPECT_FALSE(physical.supportsPartialBatches());
}

TEST(CustomLossApi, BatchValidityAndFullBatchRequirementAreMutuallyExclusive) {
    Network network("custom_loss_conflicting_partial_batch_contract");
    Tensor predictions(DataType::FP32, {1});
    Tensor labels(DataType::FP32, {1});

    EXPECT_ANY_THROW((void)CustomLoss::Builder()
                         .network(network)
                         .lossExpression(makeSerializableValidityAwareLossExpression())
                         .gradientExpression(makeSerializableValidityAwareGradientExpression())
                         .predictions(predictions)
                         .labels(labels)
                         .usesBatchValidity()
                         .requiresFullBatch());
    EXPECT_ANY_THROW((void)MultiInputCustomLoss::Builder()
                         .network(network)
                         .lossExpression(makeSerializableSquaredErrorLossExpression())
                         .input("predictions", predictions)
                         .auxiliaryInput("labels", labels)
                         .requiresFullBatch()
                         .usesBatchValidity());
}

TEST(CustomLossApi, FullBatchRequirementsSurviveNetworkSaveLoad) {
    const std::string networkName = "custom_loss_full_batch_round_trip";
    const std::filesystem::path archiveDir = makeUniqueCustomLossArchiveDir(networkName);

    try {
        Network network(networkName);
        NetworkInput predictions =
            NetworkInput::Builder().network(network).name("predictions").dimensions({1}).dataType(DataType::FP32).build();
        NetworkInput labels = NetworkInput::Builder().network(network).name("labels").dimensions({1}).dataType(DataType::FP32).build();

        // The CustomLoss derives its gradient; the MultiInputCustomLoss supplies one. Both survive the round trip.
        CustomLoss customLoss = CustomLoss::Builder()
                                    .network(network)
                                    .lossExpression(makeSerializableSquaredErrorLossExpression())
                                    .predictions(predictions.getFeatureOutput().value())
                                    .labels(labels.getFeatureOutput().value())
                                    .requiresFullBatch()
                                    .reportsRawLoss()
                                    .build();
        NetworkOutput::Builder()
            .network(network)
            .name("custom_raw_loss")
            .inputTensor(customLoss.getRawLoss())
            .dataType(DataType::FP32)
            .build();

        MultiInputCustomLoss multiInputLoss = MultiInputCustomLoss::Builder()
                                                  .network(network)
                                                  .lossExpression(makeSerializableSquaredErrorLossExpression())
                                                  .gradientExpression(makeSerializableSquaredErrorGradientExpression())
                                                  .input("predictions", predictions.getFeatureOutput().value())
                                                  .auxiliaryInput("labels", labels.getFeatureOutput().value())
                                                  .requiresFullBatch()
                                                  .reportsRawLoss()
                                                  .build();
        NetworkOutput::Builder()
            .network(network)
            .name("multi_input_raw_loss")
            .inputTensor(multiInputLoss.getRawLoss())
            .dataType(DataType::FP32)
            .build();

        network.save(archiveDir.string(), true);

        Network loadedNetwork(networkName);
        loadedNetwork.load(archiveDir.string());

        std::shared_ptr<CustomLoss> loadedCustomLoss;
        std::shared_ptr<MultiInputCustomLoss> loadedMultiInputCustomLoss;
        for (uint32_t i = 0; i < loadedNetwork.getNumLayers(); ++i) {
            if (auto layer = std::dynamic_pointer_cast<CustomLoss>(loadedNetwork.getLayer(i)); layer != nullptr) {
                ASSERT_EQ(loadedCustomLoss, nullptr);
                loadedCustomLoss = std::move(layer);
            }
            if (auto layer = std::dynamic_pointer_cast<MultiInputCustomLoss>(loadedNetwork.getLayer(i)); layer != nullptr) {
                ASSERT_EQ(loadedMultiInputCustomLoss, nullptr);
                loadedMultiInputCustomLoss = std::move(layer);
            }
        }

        ASSERT_NE(loadedCustomLoss, nullptr);
        ASSERT_NE(loadedMultiInputCustomLoss, nullptr);
        EXPECT_TRUE(loadedCustomLoss->requiresFullBatch());
        EXPECT_TRUE(loadedMultiInputCustomLoss->requiresFullBatch());
        EXPECT_TRUE(loadedCustomLoss->architectureJson().at("requires_full_batch").get<bool>());
        EXPECT_TRUE(loadedMultiInputCustomLoss->architectureJson().at("requires_full_batch").get<bool>());
        EXPECT_FALSE(loadedCustomLoss->getGradientExpression().has_value());
        EXPECT_TRUE(loadedMultiInputCustomLoss->getGradientExpression().has_value());
    } catch (...) {
        std::filesystem::remove_all(archiveDir);
        throw;
    }
    std::filesystem::remove_all(archiveDir);
}

#include "DeepLearning/Api/Layers/Loss/AsymmetricPowerLoss.h"
#include "DeepLearning/Api/Layers/Loss/BinaryCrossEntropy.h"
#include "DeepLearning/Api/Layers/Loss/CustomLoss.h"
#include "DeepLearning/Api/Layers/Loss/ExpectileLoss.h"
#include "DeepLearning/Api/Layers/Loss/MeanAbsoluteError.h"
#include "DeepLearning/Api/Layers/Loss/MeanAbsolutePercentageError.h"
#include "DeepLearning/Api/Layers/Loss/MeanSquaredError.h"
#include "DeepLearning/Api/Layers/Loss/QuantileLoss.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Layers/Loss/CustomLoss.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/Stream.h"
#include "test/DeepLearning/Api/Helpers/GradientRivet.h"

#include "gtest/gtest.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

using namespace std;

namespace Api = Thor;
namespace Impl = ThorImplementation;

namespace {

constexpr uint32_t kBatchSize = 2;
constexpr uint32_t kWidth = 100;
constexpr double kFiniteDifferenceEpsilon = 1.0e-3;

// FP32, FP16 and BOOLEAN host tensors (the dtypes these tests feed and read back).
Impl::Tensor makeCpuTensor(const vector<float>& values, Api::DataType dataType = Api::DataType::FP32) {
    THOR_THROW_IF_FALSE(values.size() == static_cast<size_t>(kBatchSize * kWidth));
    Impl::TensorPlacement cpuPlacement(Impl::TensorPlacement::MemDevices::CPU);
    Impl::TensorDescriptor descriptor(dataType,
                                      {static_cast<unsigned long>(kBatchSize), static_cast<unsigned long>(kWidth)});
    Impl::Tensor tensor(cpuPlacement, descriptor);
    for (size_t i = 0; i < values.size(); ++i) {
        switch (dataType) {
            case Api::DataType::FP32:
                tensor.getMemPtr<float>()[i] = values[i];
                break;
            case Api::DataType::FP16:
                tensor.getMemPtr<half>()[i] = __float2half(values[i]);
                break;
            case Api::DataType::BOOLEAN:
                tensor.getMemPtr<bool>()[i] = values[i] != 0.0f;
                break;
            default:
                THOR_THROW_IF_FALSE(false);
        }
    }
    return tensor;
}

vector<float> tensorToVector(const Impl::Tensor& tensor) {
    vector<float> values(tensor.getTotalNumElements());
    for (size_t i = 0; i < values.size(); ++i) {
        switch (tensor.getDataType()) {
            case Api::DataType::FP32:
                values[i] = tensor.getMemPtr<float>()[i];
                break;
            case Api::DataType::FP16:
                values[i] = __half2float(tensor.getMemPtr<half>()[i]);
                break;
            default:
                THOR_THROW_IF_FALSE(false);
        }
    }
    return values;
}

vector<float> copyGpuTensorToVector(const Impl::Tensor& tensor, Stream stream) {
    Impl::TensorPlacement cpuPlacement(Impl::TensorPlacement::MemDevices::CPU);
    Impl::Tensor cpu(cpuPlacement, tensor.getDescriptor());
    cpu.copyFromAsync(tensor, stream);
    stream.synchronize();
    return tensorToVector(cpu);
}

shared_ptr<Api::CustomLoss> findRawCustomLoss(Api::Network& network) {
    for (uint32_t i = 0; i < network.getNumLayers(); ++i) {
        shared_ptr<Api::Layer> layer = network.getLayer(i);
        shared_ptr<Api::CustomLoss> customLoss = dynamic_pointer_cast<Api::CustomLoss>(layer);
        if (customLoss != nullptr)
            return customLoss;
    }
    return nullptr;
}

struct RawLossRunResult {
    vector<float> loss;  // what the network outputs (as FP32)
    vector<float> predictionGradient;
    vector<float> rawLoss;  // the raw loss layer's own output, in its dtype
};

struct InputDTypes {
    Api::DataType predictions = Api::DataType::FP32;
    Api::DataType labels = Api::DataType::FP32;
};

struct PlacedRawLossNetwork {
    Api::Network network;
    Api::NetworkInput predictionsInput;
    Api::NetworkInput labelsInput;
    Api::GradientRivet predictionsRivet;
    Api::NetworkOutput lossOutput;
    shared_ptr<Api::PlacedNetwork> placedNetwork;

    PlacedRawLossNetwork(const string& name,
                         const function<Api::Tensor(Api::Network&, Api::Tensor, Api::Tensor)>& buildLoss,
                         InputDTypes inputDTypes = {})
        : network(name),
          predictionsInput(Api::NetworkInput::Builder()
                               .network(network)
                               .name("predictions")
                               .dimensions({kWidth})
                               .dataType(inputDTypes.predictions)
                               .build()),
          labelsInput(Api::NetworkInput::Builder()
                          .network(network)
                          .name("labels")
                          .dimensions({kWidth})
                          .dataType(inputDTypes.labels)
                          .build()),
          predictionsRivet(Api::GradientRivet::Builder()
                               .network(network)
                               .tensor(predictionsInput.getFeatureOutput().value())
                               .build()),
          lossOutput([this, &buildLoss]() {
              Api::Tensor lossTensor = buildLoss(network, predictionsRivet.getFeatureOutput().value(), labelsInput.getFeatureOutput().value());
              return Api::NetworkOutput::Builder()
                  .network(network)
                  .name("loss")
                  .inputTensor(lossTensor)
                  .dataType(Api::DataType::FP32)
                  .build();
          }()) {
        placedNetwork = network.place(kBatchSize, false, {0}, 1);
        THOR_THROW_IF_FALSE(placedNetwork != nullptr);
        Stream stream(0);
        stream.synchronize();
    }
};

RawLossRunResult runPlacedRawLossNetwork(PlacedRawLossNetwork& rawLossNetwork,
                                         uint64_t rawLossApiLayerId,
                                         const vector<float>& predictions,
                                         const vector<float>& labels,
                                         InputDTypes inputDTypes = {},
                                         uint32_t validExampleCount = kBatchSize) {
    THOR_THROW_IF_FALSE(predictions.size() == static_cast<size_t>(kBatchSize * kWidth));
    THOR_THROW_IF_FALSE(labels.size() == predictions.size());

    Impl::StampedNetwork& stampedNetwork = rawLossNetwork.placedNetwork->getStampedNetwork(0);
    shared_ptr<Impl::NetworkInput> physicalPredictionsInput =
        dynamic_pointer_cast<Impl::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(rawLossNetwork.predictionsInput.getId()));
    shared_ptr<Impl::NetworkInput> physicalLabelsInput =
        dynamic_pointer_cast<Impl::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(rawLossNetwork.labelsInput.getId()));
    // By name: where the loss dtype differs from the output's FP32, the API NetworkOutput is a compound layer (a
    // TypeConverter, then the NetworkOutput it adds), and the compound itself is never stamped.
    shared_ptr<Impl::NetworkOutput> physicalLossOutput = stampedNetwork.getNamedOutput("loss");
    shared_ptr<Impl::Layer> physicalRawLoss = stampedNetwork.getPhysicalLayerFromApiLayer(rawLossApiLayerId);
    THOR_THROW_IF_FALSE(physicalPredictionsInput != nullptr);
    THOR_THROW_IF_FALSE(physicalLabelsInput != nullptr);
    THOR_THROW_IF_FALSE(physicalLossOutput != nullptr);
    THOR_THROW_IF_FALSE(physicalRawLoss != nullptr);

    Impl::Tensor predictionsCpu = makeCpuTensor(predictions, inputDTypes.predictions);
    Impl::Tensor labelsCpu = makeCpuTensor(labels, inputDTypes.labels);
    physicalPredictionsInput->forward(predictionsCpu, false, validExampleCount);
    physicalLabelsInput->forward(labelsCpu, false, validExampleCount);

    Stream lossStream = physicalLossOutput->getStream();
    lossStream.waitEvent(physicalLossOutput->getOutputReadyEvent());
    lossStream.synchronize();

    Impl::Tensor outputLossCpu = physicalLossOutput->getFeatureOutput().value();
    THOR_THROW_IF_FALSE(outputLossCpu.getPlacement().getMemDevice() == Impl::TensorPlacement::MemDevices::CPU);
    vector<float> outputLoss = tensorToVector(outputLossCpu);

    optional<Impl::Tensor> errorOutputGpu = physicalRawLoss->getErrorOutput();
    THOR_THROW_IF_FALSE(errorOutputGpu.has_value());
    vector<float> outputGradient = copyGpuTensorToVector(errorOutputGpu.value(), physicalRawLoss->getStream());
    shared_ptr<Impl::Loss> physicalLoss = dynamic_pointer_cast<Impl::Loss>(physicalRawLoss);
    THOR_THROW_IF_FALSE(physicalLoss != nullptr && physicalLoss->getLossOutput().has_value());
    vector<float> rawLoss = copyGpuTensorToVector(physicalLoss->getLossOutput().value(), physicalRawLoss->getStream());
    return {outputLoss, outputGradient, rawLoss};
}

RawLossRunResult runCustomBackedRawLossNetwork(const string& networkName,
                                               const vector<float>& predictions,
                                               const vector<float>& labels,
                                               const function<Api::Tensor(Api::Network&, Api::Tensor, Api::Tensor)>& buildLoss,
                                               InputDTypes inputDTypes = {}) {
    PlacedRawLossNetwork rawLossNetwork(networkName, buildLoss, inputDTypes);
    shared_ptr<Api::CustomLoss> rawCustomLoss = findRawCustomLoss(rawLossNetwork.network);
    THOR_THROW_IF_FALSE(rawCustomLoss != nullptr);
    return runPlacedRawLossNetwork(rawLossNetwork, rawCustomLoss->getId(), predictions, labels, inputDTypes);
}

RawLossRunResult runMapeRawLossNetwork(const vector<float>& predictions, const vector<float>& labels) {
    // MAPE is a compound loss: its raw loss is a CustomLoss over the MAPE expressions.
    return runCustomBackedRawLossNetwork(
        "mape_width_100_gradient_numerical", predictions, labels, [](Api::Network& network, Api::Tensor predictionsTensor, Api::Tensor labelsTensor) {
            Api::MAPE loss = Api::MAPE::Builder()
                                 .network(network)
                                 .predictions(predictionsTensor)
                                 .labels(labelsTensor)
                                 .reportsRawLoss()
                                 .build();
            return loss.getLoss();
        });
}


struct SharedPredictionDualLossRunResult {
    vector<float> maeLoss;
    vector<float> quantileLoss;
    vector<float> predictionGradient;
};

SharedPredictionDualLossRunResult runSharedPredictionMaeAndQuantileLossNetwork(const vector<float>& predictions,
                                                                               const vector<float>& labels,
                                                                               float maeWeight,
                                                                               float quantileWeight,
                                                                               float quantile) {
    THOR_THROW_IF_FALSE(predictions.size() == static_cast<size_t>(kBatchSize * kWidth));
    THOR_THROW_IF_FALSE(labels.size() == predictions.size());

    Api::Network network("shared_prediction_dual_loss_gradient_numerical");
    Api::NetworkInput predictionsInput = Api::NetworkInput::Builder()
                                             .network(network)
                                             .name("predictions")
                                             .dimensions({kWidth})
                                             .dataType(Api::DataType::FP32)
                                             .build();
    Api::NetworkInput labelsInput = Api::NetworkInput::Builder()
                                        .network(network)
                                        .name("labels")
                                        .dimensions({kWidth})
                                        .dataType(Api::DataType::FP32)
                                        .build();
    Api::GradientRivet predictionsRivet = Api::GradientRivet::Builder()
                                             .network(network)
                                             .tensor(predictionsInput.getFeatureOutput().value())
                                             .build();

    Api::Tensor sharedPredictions = predictionsRivet.getFeatureOutput().value();
    Api::Tensor sharedLabels = labelsInput.getFeatureOutput().value();
    Api::MAE maeLoss = Api::MAE::Builder()
                           .network(network)
                           .predictions(sharedPredictions)
                           .labels(sharedLabels)
                           .lossWeight(maeWeight)
                           .reportsRawLoss()
                           .build();
    Api::QuantileLoss quantileLoss = Api::QuantileLoss::Builder()
                                         .network(network)
                                         .predictions(sharedPredictions)
                                         .labels(sharedLabels)
                                         .quantile(quantile)
                                         .lossWeight(quantileWeight)
                                         .reportsRawLoss()
                                         .build();

    Api::NetworkOutput maeOutput = Api::NetworkOutput::Builder()
                                       .network(network)
                                       .name("mae_loss")
                                       .inputTensor(maeLoss.getLoss())
                                       .dataType(Api::DataType::FP32)
                                       .build();
    Api::NetworkOutput quantileOutput = Api::NetworkOutput::Builder()
                                            .network(network)
                                            .name("quantile_loss")
                                            .inputTensor(quantileLoss.getLoss())
                                            .dataType(Api::DataType::FP32)
                                            .build();

    shared_ptr<Api::PlacedNetwork> placedNetwork = network.place(kBatchSize, false, {0}, 1);
    THOR_THROW_IF_FALSE(placedNetwork != nullptr);
    Stream stream(0);
    stream.synchronize();

    Impl::StampedNetwork& stampedNetwork = placedNetwork->getStampedNetwork(0);
    shared_ptr<Impl::NetworkInput> physicalPredictionsInput =
        dynamic_pointer_cast<Impl::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(predictionsInput.getId()));
    shared_ptr<Impl::NetworkInput> physicalLabelsInput =
        dynamic_pointer_cast<Impl::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(labelsInput.getId()));
    shared_ptr<Impl::GradientRivet> physicalPredictionsRivet =
        dynamic_pointer_cast<Impl::GradientRivet>(stampedNetwork.getPhysicalLayerFromApiLayer(predictionsRivet.getId()));
    shared_ptr<Impl::NetworkOutput> physicalMaeOutput =
        dynamic_pointer_cast<Impl::NetworkOutput>(stampedNetwork.getPhysicalLayerFromApiLayer(maeOutput.getId()));
    shared_ptr<Impl::NetworkOutput> physicalQuantileOutput =
        dynamic_pointer_cast<Impl::NetworkOutput>(stampedNetwork.getPhysicalLayerFromApiLayer(quantileOutput.getId()));
    THOR_THROW_IF_FALSE(physicalPredictionsInput != nullptr);
    THOR_THROW_IF_FALSE(physicalLabelsInput != nullptr);
    THOR_THROW_IF_FALSE(physicalPredictionsRivet != nullptr);
    THOR_THROW_IF_FALSE(physicalMaeOutput != nullptr);
    THOR_THROW_IF_FALSE(physicalQuantileOutput != nullptr);

    Impl::Tensor predictionsCpu = makeCpuTensor(predictions);
    Impl::Tensor labelsCpu = makeCpuTensor(labels);
    physicalPredictionsInput->forward(predictionsCpu, false, kBatchSize);
    physicalLabelsInput->forward(labelsCpu, false, kBatchSize);

    Stream maeStream = physicalMaeOutput->getStream();
    Stream quantileStream = physicalQuantileOutput->getStream();
    maeStream.waitEvent(physicalMaeOutput->getOutputReadyEvent());
    quantileStream.waitEvent(physicalQuantileOutput->getOutputReadyEvent());
    maeStream.synchronize();
    quantileStream.synchronize();
    physicalPredictionsRivet->getStream().synchronize();

    Impl::Tensor maeLossCpu = physicalMaeOutput->getFeatureOutput().value();
    Impl::Tensor quantileLossCpu = physicalQuantileOutput->getFeatureOutput().value();
    THOR_THROW_IF_FALSE(maeLossCpu.getPlacement().getMemDevice() == Impl::TensorPlacement::MemDevices::CPU);
    THOR_THROW_IF_FALSE(quantileLossCpu.getPlacement().getMemDevice() == Impl::TensorPlacement::MemDevices::CPU);

    optional<Impl::Tensor> summedPredictionGradientGpu = physicalPredictionsRivet->getErrorInput();
    THOR_THROW_IF_FALSE(summedPredictionGradientGpu.has_value());
    vector<float> summedPredictionGradient = copyGpuTensorToVector(summedPredictionGradientGpu.value(), physicalPredictionsRivet->getStream());
    return {tensorToVector(maeLossCpu), tensorToVector(quantileLossCpu), summedPredictionGradient};
}

vector<float> makePredictions() {
    vector<float> values(kBatchSize * kWidth, 0.0f);
    for (size_t i = 0; i < values.size(); ++i) {
        const float base = 0.25f + static_cast<float>(i % 17) * 0.07f;
        const float signOffset = (i % 2 == 0) ? 0.19f : -0.23f;
        values[i] = base + signOffset;
    }
    return values;
}

vector<float> makeLabels() {
    vector<float> values(kBatchSize * kWidth, 0.0f);
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = 1.5f + static_cast<float>(i % 19) * 0.11f;
    return values;
}

vector<float> makeBinaryLabels() {
    vector<float> values(kBatchSize * kWidth, 0.0f);
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = (i % 3 == 0) ? 1.0f : 0.0f;
    return values;
}

vector<float> referenceMaeRawLoss(const vector<float>& predictions, const vector<float>& labels) {
    THOR_THROW_IF_FALSE(predictions.size() == labels.size());
    vector<float> loss(predictions.size(), 0.0f);
    for (size_t i = 0; i < predictions.size(); ++i)
        loss[i] = std::fabs(predictions[i] - labels[i]);
    return loss;
}

vector<float> referenceMseRawLoss(const vector<float>& predictions, const vector<float>& labels) {
    THOR_THROW_IF_FALSE(predictions.size() == labels.size());
    vector<float> loss(predictions.size(), 0.0f);
    for (size_t i = 0; i < predictions.size(); ++i) {
        const float diff = predictions[i] - labels[i];
        loss[i] = diff * diff;
    }
    return loss;
}

vector<float> referenceExpectileRawLoss(const vector<float>& predictions, const vector<float>& labels, float expectile) {
    THOR_THROW_IF_FALSE(predictions.size() == labels.size());
    vector<float> loss(predictions.size(), 0.0f);
    for (size_t i = 0; i < predictions.size(); ++i) {
        const float error = labels[i] - predictions[i];
        const float weight = error > 0.0f ? 2.0f * expectile : 2.0f * (1.0f - expectile);
        loss[i] = weight * error * error;
    }
    return loss;
}

vector<float> referenceAsymmetricPowerRawLoss(const vector<float>& predictions,
                                               const vector<float>& labels,
                                               float level,
                                               float exponent) {
    THOR_THROW_IF_FALSE(predictions.size() == labels.size());
    vector<float> loss(predictions.size(), 0.0f);
    for (size_t i = 0; i < predictions.size(); ++i) {
        const float error = labels[i] - predictions[i];
        const float weight = error > 0.0f ? 2.0f * level : 2.0f * (1.0f - level);
        if (exponent == 1.0f)
            loss[i] = weight * std::fabs(error);
        else if (exponent == 2.0f)
            loss[i] = weight * error * error;
        else
            loss[i] = weight * std::pow(std::fabs(error), exponent);
    }
    return loss;
}

vector<float> referenceBceRawLoss(const vector<float>& logits, const vector<float>& labels) {
    THOR_THROW_IF_FALSE(logits.size() == labels.size());
    vector<float> loss(logits.size(), 0.0f);
    for (size_t i = 0; i < logits.size(); ++i) {
        const double logit = logits[i];
        const double label = labels[i];
        loss[i] = static_cast<float>(std::max(logit, 0.0) - (logit * label) + std::log1p(std::exp(-std::fabs(logit))));
    }
    return loss;
}

vector<float> referenceMapeRawLoss(const vector<float>& predictions, const vector<float>& labels) {
    THOR_THROW_IF_FALSE(predictions.size() == labels.size());
    vector<float> loss(predictions.size(), 0.0f);
    for (size_t i = 0; i < predictions.size(); ++i)
        loss[i] = std::fabs((labels[i] - predictions[i]) / labels[i]) * 100.0f;
    return loss;
}

vector<float> makeQuantilePredictions() {
    vector<float> values(kBatchSize * kWidth, 0.0f);
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = -1.25f + static_cast<float>(i % 23) * 0.13f;
    return values;
}

vector<float> makeQuantileLabels() {
    vector<float> values(kBatchSize * kWidth, 0.0f);
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = -0.783f + static_cast<float>((i * 7) % 29) * 0.09f;
    return values;
}

vector<float> referenceQuantileRawLoss(const vector<float>& predictions, const vector<float>& labels, float quantile) {
    THOR_THROW_IF_FALSE(predictions.size() == labels.size());
    vector<float> loss(predictions.size(), 0.0f);
    for (size_t i = 0; i < predictions.size(); ++i) {
        const float error = labels[i] - predictions[i];
        loss[i] = (error > 0.0f) ? quantile * error : (quantile - 1.0f) * error;
    }
    return loss;
}


vector<float> scaleValues(const vector<float>& values, float scale) {
    vector<float> scaled = values;
    for (float& value : scaled)
        value *= scale;
    return scaled;
}


double sumAsDouble(const vector<float>& values) {
    return std::accumulate(values.begin(), values.end(), 0.0, [](double total, float value) { return total + static_cast<double>(value); });
}

vector<float> finiteDifferenceGradient(const vector<float>& predictions, const function<double(const vector<float>&)>& totalLoss) {
    vector<float> gradient(predictions.size(), 0.0f);
    vector<float> perturbed = predictions;
    for (size_t i = 0; i < predictions.size(); ++i) {
        perturbed[i] = predictions[i] + static_cast<float>(kFiniteDifferenceEpsilon);
        const double lossPlus = totalLoss(perturbed);
        perturbed[i] = predictions[i] - static_cast<float>(kFiniteDifferenceEpsilon);
        const double lossMinus = totalLoss(perturbed);
        perturbed[i] = predictions[i];
        gradient[i] = static_cast<float>((lossPlus - lossMinus) / (2.0 * kFiniteDifferenceEpsilon));
    }
    return gradient;
}

vector<float> referenceCombinedMaeQuantilePredictionGradient(const vector<float>& predictions,
                                                             const vector<float>& labels,
                                                             float maeWeight,
                                                             float quantileWeight,
                                                             float quantile) {
    vector<float> gradient = finiteDifferenceGradient(predictions, [&](const vector<float>& perturbed) {
        const double mae = sumAsDouble(referenceMaeRawLoss(perturbed, labels));
        const double quantileLoss = sumAsDouble(referenceQuantileRawLoss(perturbed, labels, quantile));
        return static_cast<double>(maeWeight) * mae + static_cast<double>(quantileWeight) * quantileLoss;
    });
    return gradient;
}

void expectClose(const vector<float>& actual, const vector<float>& expected, float tolerance) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
        const float diff = std::fabs(actual[i] - expected[i]);
        EXPECT_LE(diff, tolerance) << "Mismatch at index " << i << ": actual=" << actual[i] << ", expected=" << expected[i];
    }
}

}  // namespace

TEST(RegressionVectorLossApi, Width100RawMAEForwardAndBackwardMatchNumericalReference) {
    const vector<float> predictions = makePredictions();
    const vector<float> labels = makeLabels();

    RawLossRunResult actual = runCustomBackedRawLossNetwork(
        "mae_width_100_gradient_numerical", predictions, labels, [](Api::Network& network, Api::Tensor predictionsTensor, Api::Tensor labelsTensor) {
            Api::MAE loss = Api::MAE::Builder()
                                .network(network)
                                .predictions(predictionsTensor)
                                .labels(labelsTensor)
                                .reportsRawLoss()
                                .build();
            return loss.getLoss();
        });

    vector<float> expectedLoss = referenceMaeRawLoss(predictions, labels);
    vector<float> expectedGradient = finiteDifferenceGradient(
        predictions, [&](const vector<float>& perturbed) { return sumAsDouble(referenceMaeRawLoss(perturbed, labels)); });

    expectClose(actual.loss, expectedLoss, 1.0e-5f);
    expectClose(actual.predictionGradient, expectedGradient, 1.0e-2f);
}

TEST(RegressionVectorLossApi, Width100RawMSEForwardAndBackwardMatchNumericalReference) {
    const vector<float> predictions = makePredictions();
    const vector<float> labels = makeLabels();

    RawLossRunResult actual = runCustomBackedRawLossNetwork(
        "mse_width_100_gradient_numerical", predictions, labels, [](Api::Network& network, Api::Tensor predictionsTensor, Api::Tensor labelsTensor) {
            Api::MSE loss = Api::MSE::Builder()
                                .network(network)
                                .predictions(predictionsTensor)
                                .labels(labelsTensor)
                                .reportsRawLoss()
                                .build();
            return loss.getLoss();
        });

    vector<float> expectedLoss = referenceMseRawLoss(predictions, labels);
    vector<float> expectedGradient = finiteDifferenceGradient(
        predictions, [&](const vector<float>& perturbed) { return sumAsDouble(referenceMseRawLoss(perturbed, labels)); });

    expectClose(actual.loss, expectedLoss, 1.0e-5f);
    expectClose(actual.predictionGradient, expectedGradient, 1.0e-2f);
}

TEST(RegressionVectorLossApi, Width100RawExpectileForwardAndBackwardMatchNumericalReference) {
    constexpr float expectile = 0.9f;
    const vector<float> predictions = makeQuantilePredictions();
    const vector<float> labels = makeQuantileLabels();

    RawLossRunResult actual = runCustomBackedRawLossNetwork(
        "expectile_width_100_gradient_numerical",
        predictions,
        labels,
        [expectile](Api::Network& network, Api::Tensor predictionsTensor, Api::Tensor labelsTensor) {
            Api::ExpectileLoss loss = Api::ExpectileLoss::Builder()
                                           .network(network)
                                           .predictions(predictionsTensor)
                                           .labels(labelsTensor)
                                           .expectile(expectile)
                                           .reportsRawLoss()
                                           .build();
            return loss.getLoss();
        });

    vector<float> expectedLoss = referenceExpectileRawLoss(predictions, labels, expectile);
    vector<float> expectedGradient = finiteDifferenceGradient(
        predictions,
        [&](const vector<float>& perturbed) { return sumAsDouble(referenceExpectileRawLoss(perturbed, labels, expectile)); });

    expectClose(actual.loss, expectedLoss, 1.0e-5f);
    expectClose(actual.predictionGradient, expectedGradient, 2.0e-2f);
}

TEST(RegressionVectorLossApi, Width100CenterExpectileExactlyMatchesMse) {
    const vector<float> predictions = makePredictions();
    const vector<float> labels = makeLabels();

    const vector<float> expectileLoss = referenceExpectileRawLoss(predictions, labels, 0.5f);
    const vector<float> mseLoss = referenceMseRawLoss(predictions, labels);
    expectClose(expectileLoss, mseLoss, 0.0f);
}

TEST(RegressionVectorLossApi, Width100RawAsymmetricPowerForwardAndBackwardMatchNumericalReference) {
    constexpr float level = 0.9f;
    constexpr float exponent = 1.5f;
    const vector<float> predictions = makeQuantilePredictions();
    const vector<float> labels = makeQuantileLabels();

    RawLossRunResult actual = runCustomBackedRawLossNetwork(
        "asymmetric_power_width_100_gradient_numerical",
        predictions,
        labels,
        [level, exponent](Api::Network& network, Api::Tensor predictionsTensor, Api::Tensor labelsTensor) {
            Api::AsymmetricPowerLoss loss = Api::AsymmetricPowerLoss::Builder()
                                                .network(network)
                                                .predictions(predictionsTensor)
                                                .labels(labelsTensor)
                                                .level(level)
                                                .exponent(exponent)
                                                .reportsRawLoss()
                                                .build();
            return loss.getLoss();
        });

    vector<float> expectedLoss = referenceAsymmetricPowerRawLoss(predictions, labels, level, exponent);
    vector<float> expectedGradient = finiteDifferenceGradient(
        predictions,
        [&](const vector<float>& perturbed) {
            return sumAsDouble(referenceAsymmetricPowerRawLoss(perturbed, labels, level, exponent));
        });

    expectClose(actual.loss, expectedLoss, 1.0e-5f);
    expectClose(actual.predictionGradient, expectedGradient, 3.0e-2f);
}

TEST(RegressionVectorLossApi, Width100CenterAsymmetricPowerExactlyMatchesMeanPowerReference) {
    constexpr float exponent = 1.5f;
    const vector<float> predictions = makePredictions();
    const vector<float> labels = makeLabels();

    const vector<float> asymmetricLoss = referenceAsymmetricPowerRawLoss(predictions, labels, 0.5f, exponent);
    vector<float> meanPowerLoss(predictions.size(), 0.0f);
    for (size_t i = 0; i < predictions.size(); ++i)
        meanPowerLoss[i] = std::pow(std::fabs(predictions[i] - labels[i]), exponent);
    expectClose(asymmetricLoss, meanPowerLoss, 0.0f);
}

TEST(RegressionVectorLossApi, Width100ExponentTwoAsymmetricPowerExactlyMatchesExpectileReference) {
    constexpr float level = 0.1f;
    const vector<float> predictions = makePredictions();
    const vector<float> labels = makeLabels();

    const vector<float> asymmetricLoss = referenceAsymmetricPowerRawLoss(predictions, labels, level, 2.0f);
    const vector<float> expectileLoss = referenceExpectileRawLoss(predictions, labels, level);
    expectClose(asymmetricLoss, expectileLoss, 0.0f);
}

TEST(RegressionVectorLossApi, Width100RawBCEForwardAndBackwardMatchNumericalReference) {
    const vector<float> predictions = makePredictions();
    const vector<float> labels = makeBinaryLabels();

    RawLossRunResult actual = runCustomBackedRawLossNetwork(
        "bce_width_100_gradient_numerical", predictions, labels, [](Api::Network& network, Api::Tensor predictionsTensor, Api::Tensor labelsTensor) {
            Api::BinaryCrossEntropy loss = Api::BinaryCrossEntropy::Builder()
                                               .network(network)
                                               .predictions(predictionsTensor)
                                               .labels(labelsTensor)
                                               .reportsRawLoss()
                                               .build();
            return loss.getLoss();
        });

    vector<float> expectedLoss = referenceBceRawLoss(predictions, labels);
    vector<float> expectedGradient = finiteDifferenceGradient(
        predictions, [&](const vector<float>& perturbed) { return sumAsDouble(referenceBceRawLoss(perturbed, labels)); });

    expectClose(actual.loss, expectedLoss, 1.0e-5f);
    expectClose(actual.predictionGradient, expectedGradient, 1.0e-2f);
}

// BCE's loss and gradient element by element against double precision, over logits from -80 to 80 (exp(-|x|) from 1 down to
// 2e-35, where its log1p is a polynomial of it) and labels 0, 1 and in between. The loss to a few FP32 ulp of its value, the
// gradient, sigmoid(x) - y, to a few of the larger of sigmoid(x) and y.
TEST(RegressionVectorLossApi, Width100RawBCEIsWithinUlpsOfDoublePrecision) {
    const vector<float> magnitudes = {0.0f, 1.0e-3f, 0.125f, 0.5f, 1.0f, 1.7f, 3.0f, 6.5f, 12.0f, 16.5f, 24.0f, 40.0f, 63.0f, 80.0f};
    const vector<float> labelValues = {0.0f, 1.0f, 0.3f, 0.9f};
    vector<float> predictions(kBatchSize * kWidth), labels(kBatchSize * kWidth);
    for (size_t i = 0; i < predictions.size(); ++i) {
        const float magnitude = magnitudes[(i / 2) % magnitudes.size()] * (1.0f + 0.01f * static_cast<float>(i % 7));
        predictions[i] = (i % 2 == 0 ? 1.0f : -1.0f) * magnitude;
        labels[i] = labelValues[(i / 3) % labelValues.size()];
    }

    RawLossRunResult actual = runCustomBackedRawLossNetwork(
        "bce_width_100_ulps", predictions, labels, [](Api::Network& network, Api::Tensor predictionsTensor, Api::Tensor labelsTensor) {
            return Api::BinaryCrossEntropy::Builder().network(network).predictions(predictionsTensor).labels(labelsTensor).reportsRawLoss().build().getLoss();
        });

    const double ulp = std::ldexp(1.0, -23);
    ASSERT_EQ(actual.loss.size(), predictions.size());
    ASSERT_EQ(actual.predictionGradient.size(), predictions.size());
    for (size_t i = 0; i < predictions.size(); ++i) {
        const double x = predictions[i], y = labels[i];
        const double loss = std::max(x, 0.0) - x * y + std::log1p(std::exp(-std::fabs(x)));
        const double sigmoid = x >= 0.0 ? 1.0 / (1.0 + std::exp(-x)) : std::exp(x) / (1.0 + std::exp(x));
        // The loss: its log1p term to 1.6 ulp, exp's to 2, and the rounding of its three sums.
        EXPECT_LE(std::fabs(actual.loss[i] - loss), 8.0 * ulp * std::fabs(loss) + 1.0e-37) << "loss at x = " << x << ", y = " << y;
        EXPECT_LE(std::fabs(actual.predictionGradient[i] - (sigmoid - y)), 6.0 * ulp * std::max(sigmoid, std::fabs(y)) + 1.0e-37)
            << "gradient at x = " << x << ", y = " << y;
    }
}

TEST(RegressionVectorLossApi, Width100RawMAPEForwardAndBackwardMatchNumericalReference) {
    const vector<float> predictions = makePredictions();
    const vector<float> labels = makeLabels();

    RawLossRunResult actual = runMapeRawLossNetwork(predictions, labels);

    vector<float> expectedLoss = referenceMapeRawLoss(predictions, labels);
    vector<float> expectedGradient = finiteDifferenceGradient(
        predictions, [&](const vector<float>& perturbed) { return sumAsDouble(referenceMapeRawLoss(perturbed, labels)); });

    expectClose(actual.loss, expectedLoss, 1.0e-4f);
    expectClose(actual.predictionGradient, expectedGradient, 5.0e-2f);
}


// MAPE's stabilizers on the dense path: a label inside (-1e-4, 1e-4) moves to the nearer of +-1e-4 (zero and -0 to
// +1e-4), the loss is capped at 1000 and the gradient clamped to +-1000, and both are exactly zero where the prediction
// equals the label.
TEST(RegressionVectorLossApi, Width100RawMAPEStabilizesSmallLabelsCapsAndZeroesEqualPairs) {
    constexpr float epsilon = 1.0e-4f;
    constexpr float maxMagnitude = 1000.0f;
    vector<float> predictions = makePredictions();
    vector<float> labels = makeLabels();
    const vector<pair<float, float>> edgeCases = {
        {0.5f, 0.0f},      // zero label: +epsilon, capped loss, clamped gradient
        {0.0f, 0.0f},      // equal: zero loss and gradient
        {1.0f, -5.0e-5f},  // small negative label: -epsilon
        {-1.0f, 5.0e-5f},  // small positive label: +epsilon, negative clamped gradient
        {2.0f, 2.0f},      // equal
        {0.3f, 0.05f},     // loss 500 under the cap, gradient 2000 clamped
        {-3.0f, -4.0f},    // loss 25, gradient +25
        {6.0f, 8.0f},      // loss 25, gradient -12.5
        {1.0f, -0.0f},     // -0 is not below zero: +epsilon
        {0.25f, epsilon},  // a label exactly at epsilon
    };
    for (size_t i = 0; i < edgeCases.size(); ++i) {
        predictions[i] = edgeCases[i].first;
        labels[i] = edgeCases[i].second;
        predictions[kWidth + 2 * i] = edgeCases[i].first;  // the second example too, at other positions
        labels[kWidth + 2 * i] = edgeCases[i].second;
    }

    RawLossRunResult actual = runMapeRawLossNetwork(predictions, labels);

    ASSERT_EQ(actual.loss.size(), predictions.size());
    ASSERT_EQ(actual.predictionGradient.size(), predictions.size());
    for (size_t i = 0; i < predictions.size(); ++i) {
        const float x = predictions[i];
        const float y = labels[i];
        double expectedLoss = 0.0;
        double expectedGradient = 0.0;
        if (x != y) {
            float stabilized = y;
            if (y < 0.0f) {
                if (y > -epsilon)
                    stabilized = -epsilon;
            } else if (!(y > epsilon)) {
                stabilized = epsilon;
            }
            const double difference = static_cast<double>(x) - static_cast<double>(stabilized);
            const double magnitude = std::fabs(static_cast<double>(stabilized));
            expectedLoss = std::min(100.0 * std::fabs(difference) / magnitude, static_cast<double>(maxMagnitude));
            const double sign = difference > 0.0 ? 1.0 : (difference < 0.0 ? -1.0 : 0.0);
            expectedGradient = std::clamp(sign * 100.0 / magnitude, -static_cast<double>(maxMagnitude), static_cast<double>(maxMagnitude));
            EXPECT_NEAR(actual.loss[i], expectedLoss, 1.0e-4 * std::fabs(expectedLoss) + 1.0e-5) << "loss " << i << ": x=" << x << " y=" << y;
            EXPECT_NEAR(actual.predictionGradient[i], expectedGradient,
                        1.0e-4 * std::fabs(expectedGradient) + 1.0e-6)
                << "gradient " << i << ": x=" << x << " y=" << y;
        } else {
            EXPECT_EQ(actual.loss[i], 0.0f) << "loss " << i;
            EXPECT_EQ(actual.predictionGradient[i], 0.0f) << "gradient " << i;
        }
    }
}

// The dense MAPE keeps the label and prediction types the deleted kernel took; the raw loss defaults to the predictions' type.
TEST(RegressionVectorLossApi, DenseMAPEBuildsForEveryLabelAndPredictionType) {
    for (Api::DataType labelType : {Api::DataType::BOOLEAN, Api::DataType::UINT8, Api::DataType::UINT16, Api::DataType::UINT32,
                                    Api::DataType::FP16, Api::DataType::FP32}) {
        for (Api::DataType predictionType : {Api::DataType::FP16, Api::DataType::FP32}) {
            Api::Network network("dense_mape_types");
            Api::Tensor predictionsTensor(predictionType, {kWidth});
            Api::Tensor labelsTensor(labelType, {kWidth});
            Api::MAPE loss = Api::MAPE::Builder().network(network).predictions(predictionsTensor).labels(labelsTensor).reportsRawLoss().build();
            EXPECT_EQ(loss.getLoss().getDataType(), Api::DataType::FP32);
            EXPECT_EQ(loss.getLoss().getDimensions(), vector<uint64_t>({kWidth}));
        }
    }
}

TEST(RegressionVectorLossApi, Width100RawQuantileForwardAndBackwardMatchNumericalReference) {
    constexpr float quantile = 0.9f;
    const vector<float> predictions = makeQuantilePredictions();
    const vector<float> labels = makeQuantileLabels();

    RawLossRunResult actual = runCustomBackedRawLossNetwork(
        "quantile_width_100_gradient_numerical", predictions, labels, [quantile](Api::Network& network, Api::Tensor predictionsTensor, Api::Tensor labelsTensor) {
            Api::QuantileLoss loss = Api::QuantileLoss::Builder()
                                         .network(network)
                                         .predictions(predictionsTensor)
                                         .labels(labelsTensor)
                                         .quantile(quantile)
                                         .reportsRawLoss()
                                         .build();
            return loss.getLoss();
        });

    vector<float> expectedLoss = referenceQuantileRawLoss(predictions, labels, quantile);
    vector<float> expectedGradient = finiteDifferenceGradient(
        predictions, [&](const vector<float>& perturbed) { return sumAsDouble(referenceQuantileRawLoss(perturbed, labels, quantile)); });

    expectClose(actual.loss, expectedLoss, 1.0e-5f);
    expectClose(actual.predictionGradient, expectedGradient, 1.0e-2f);
}

TEST(RegressionVectorLossApi, SharedPredictionTensorAccumulatesMultipleLossGradientsNumerically) {
    constexpr float maeWeight = 10.0f;
    constexpr float quantileWeight = 2.6667f;
    constexpr float quantile = 0.9f;
    const vector<float> predictions = makeQuantilePredictions();
    const vector<float> labels = makeQuantileLabels();

    SharedPredictionDualLossRunResult actual =
        runSharedPredictionMaeAndQuantileLossNetwork(predictions, labels, maeWeight, quantileWeight, quantile);

    const vector<float> expectedMaeLoss = scaleValues(referenceMaeRawLoss(predictions, labels), maeWeight);
    const vector<float> expectedQuantileLoss = scaleValues(referenceQuantileRawLoss(predictions, labels, quantile), quantileWeight);
    const vector<float> expectedGradient =
        referenceCombinedMaeQuantilePredictionGradient(predictions, labels, maeWeight, quantileWeight, quantile);

    expectClose(actual.maeLoss, expectedMaeLoss, 1.0e-5f);
    expectClose(actual.quantileLoss, expectedQuantileLoss, 1.0e-5f);
    expectClose(actual.predictionGradient, expectedGradient, 5.0e-2f);
}


// Mixed-precision and partial-batch coverage for MSE, MAE and BCE, moved here from the retired physical-layer tests
// (MeanSquaredErrorTest, MeanAbsoluteErrorTest, BinaryCrossEntropyTest), now driven through the public losses.
namespace {

float roundTo(Api::DataType dataType, float value) {
    return dataType == Api::DataType::FP16 ? __half2float(__float2half(value)) : value;
}

vector<float> roundAllTo(Api::DataType dataType, vector<float> values) {
    for (float& value : values)
        value = roundTo(dataType, value);
    return values;
}

// |actual - expected| within a relative bound for the dtype the value was stored in, plus a small absolute floor.
void expectCloseInDType(const vector<float>& actual, const vector<float>& expected, Api::DataType dataType, const string& what) {
    const float relative = dataType == Api::DataType::FP16 ? 4.0e-3f : 1.0e-5f;
    const float absolute = dataType == Api::DataType::FP16 ? 1.0e-3f : 1.0e-6f;
    ASSERT_EQ(actual.size(), expected.size()) << what;
    for (size_t i = 0; i < actual.size(); ++i) {
        EXPECT_LE(std::fabs(actual[i] - expected[i]), relative * std::fabs(expected[i]) + absolute)
            << what << " at index " << i << ": actual=" << actual[i] << ", expected=" << expected[i];
    }
}

struct MixedRegressionDTypes {
    Api::DataType predictions;
    Api::DataType labels;
    Api::DataType loss;
};

string dtypeName(Api::DataType dataType) { return Impl::TensorDescriptor::getElementTypeName(dataType); }

enum class PointwiseRegression { MSE, MAE };

RawLossRunResult runMixedRegression(PointwiseRegression kind,
                                    const MixedRegressionDTypes& dtypes,
                                    const vector<float>& predictions,
                                    const vector<float>& labels) {
    const string name = string(kind == PointwiseRegression::MSE ? "mse" : "mae") + "_mixed_" + dtypeName(dtypes.predictions) +
                        "_" + dtypeName(dtypes.labels) + "_" + dtypeName(dtypes.loss);
    return runCustomBackedRawLossNetwork(
        name,
        predictions,
        labels,
        [kind, dtypes](Api::Network& network, Api::Tensor predictionsTensor, Api::Tensor labelsTensor) {
            if (kind == PointwiseRegression::MSE) {
                return Api::MSE::Builder()
                    .network(network)
                    .predictions(predictionsTensor)
                    .labels(labelsTensor)
                    .reportsRawLoss()
                    .build()
                    .getLoss();
            }
            return Api::MAE::Builder()
                .network(network)
                .predictions(predictionsTensor)
                .labels(labelsTensor)
                .reportsRawLoss()
                .build()
                .getLoss();
        },
        InputDTypes{dtypes.predictions, dtypes.labels});
}

}  // namespace

TEST(RegressionVectorLossApi, MSEAndMAEMatchReferenceAcrossMixedPrecisionDTypes) {
    const Api::DataType FP16 = Api::DataType::FP16;
    const Api::DataType FP32 = Api::DataType::FP32;
    // Predictions, labels and loss storage dtypes. All-FP32 is covered by the Width100Raw tests above.
    const vector<MixedRegressionDTypes> cases = {
        {FP16, FP16, FP16},
        {FP16, FP32, FP16},
        {FP16, FP32, FP32},
        {FP32, FP16, FP32},
    };
    for (PointwiseRegression kind : {PointwiseRegression::MSE, PointwiseRegression::MAE}) {
        for (const MixedRegressionDTypes& dtypes : cases) {
            const string what = string(kind == PointwiseRegression::MSE ? "MSE" : "MAE") + " " + dtypeName(dtypes.predictions) +
                                " predictions, " + dtypeName(dtypes.labels) + " labels, " + dtypeName(dtypes.loss) + " loss";
            // The values as the network stores them: computing in FP32 from those gives the reference.
            const vector<float> predictions = roundAllTo(dtypes.predictions, makePredictions());
            const vector<float> labels = roundAllTo(dtypes.labels, makeLabels());
            const RawLossRunResult actual = runMixedRegression(kind, dtypes, predictions, labels);

            vector<float> expectedLoss(predictions.size());
            vector<float> expectedGradient(predictions.size());
            for (size_t i = 0; i < predictions.size(); ++i) {
                const float diff = predictions[i] - labels[i];
                ASSERT_NE(diff, 0.0f) << what << ": the reference needs |x| differentiable at every point";
                expectedLoss[i] = roundTo(dtypes.loss, kind == PointwiseRegression::MSE ? diff * diff : std::fabs(diff));
                const float derivative = kind == PointwiseRegression::MSE ? 2.0f * diff : (diff > 0.0f ? 1.0f : -1.0f);
                expectedGradient[i] = roundTo(dtypes.predictions, derivative);
            }
            expectCloseInDType(actual.rawLoss, expectedLoss, dtypes.loss, what + " loss");
            expectCloseInDType(actual.predictionGradient, expectedGradient, dtypes.predictions, what + " gradient");
        }
    }
}

TEST(RegressionVectorLossApi, BCEWithFp16LogitsAndBooleanLabelsMatchesReference) {
    const InputDTypes dtypes{Api::DataType::FP16, Api::DataType::BOOLEAN};
    const vector<float> logits = roundAllTo(Api::DataType::FP16, makePredictions());
    const vector<float> labels = makeBinaryLabels();

    const RawLossRunResult actual = runCustomBackedRawLossNetwork(
        "bce_fp16_logits_boolean_labels",
        logits,
        labels,
        [](Api::Network& network, Api::Tensor predictionsTensor, Api::Tensor labelsTensor) {
            return Api::BinaryCrossEntropy::Builder()
                .network(network)
                .predictions(predictionsTensor)
                .labels(labelsTensor)
                .reportsRawLoss()
                .build()
                .getLoss();
        },
        dtypes);

    // Gradient of BCE with logits: sigmoid(logit) - label, in the logits' dtype.
    vector<float> expectedGradient(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        const float probability = 1.0f / (1.0f + std::exp(-logits[i]));
        expectedGradient[i] = roundTo(Api::DataType::FP16, probability - labels[i]);
    }
    expectCloseInDType(actual.rawLoss, referenceBceRawLoss(logits, labels), Api::DataType::FP32, "BCE loss");
    expectCloseInDType(actual.predictionGradient, expectedGradient, Api::DataType::FP16, "BCE gradient");
}

namespace {

// Example 0 small, example 1 large, labels zero: a masked example 1 would be obvious in every output.
vector<float> makePartialBatchPredictions() {
    vector<float> values(kBatchSize * kWidth);
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = i < kWidth ? 0.1f * static_cast<float>(i % 10 + 1) : 50.0f + static_cast<float>(i % 7);
    return values;
}

// The batch loss reports the mean over valid examples of each example's summed loss.
float referenceBatchLoss(const vector<float>& rawLoss, uint32_t validExamples) {
    double total = 0.0;
    for (size_t i = 0; i < static_cast<size_t>(validExamples) * kWidth; ++i)
        total += rawLoss[i];
    return static_cast<float>(total / validExamples);
}

Api::Tensor buildBatchReportedMse(Api::Network& network, Api::Tensor predictionsTensor, Api::Tensor labelsTensor) {
    return Api::MSE::Builder()
        .network(network)
        .predictions(predictionsTensor)
        .labels(labelsTensor)
        .reportsBatchLoss()
        .build()
        .getLoss();
}

}  // namespace

TEST(RegressionVectorLossApi, PartialBatchMasksRawLossAndPredictionGradient) {
    const vector<float> predictions = makePartialBatchPredictions();
    const vector<float> labels(predictions.size(), 0.0f);
    PlacedRawLossNetwork network("mse_partial_batch", buildBatchReportedMse);
    shared_ptr<Api::CustomLoss> rawLoss = findRawCustomLoss(network.network);
    ASSERT_NE(rawLoss, nullptr);

    const RawLossRunResult actual =
        runPlacedRawLossNetwork(network, rawLoss->getId(), predictions, labels, InputDTypes{}, /*validExampleCount=*/1);

    vector<float> expectedRawLoss(predictions.size(), 0.0f);
    vector<float> expectedGradient(predictions.size(), 0.0f);
    for (size_t i = 0; i < kWidth; ++i) {
        expectedRawLoss[i] = predictions[i] * predictions[i];
        expectedGradient[i] = 2.0f * predictions[i];
    }
    expectClose(actual.rawLoss, expectedRawLoss, 1.0e-5f);
    expectClose(actual.predictionGradient, expectedGradient, 1.0e-5f);
    ASSERT_EQ(actual.loss.size(), 1u);
    const float expectedBatchLoss = referenceBatchLoss(expectedRawLoss, 1);
    EXPECT_NEAR(actual.loss[0], expectedBatchLoss, 1.0e-5f * expectedBatchLoss);
}

TEST(RegressionVectorLossApi, FullBatchAfterPartialBatchDoesNotReusePriorCardinality) {
    const vector<float> predictions = makePartialBatchPredictions();
    const vector<float> labels(predictions.size(), 0.0f);
    PlacedRawLossNetwork network("mse_full_after_partial_batch", buildBatchReportedMse);
    shared_ptr<Api::CustomLoss> rawLoss = findRawCustomLoss(network.network);
    ASSERT_NE(rawLoss, nullptr);

    (void)runPlacedRawLossNetwork(network, rawLoss->getId(), predictions, labels, InputDTypes{}, /*validExampleCount=*/1);
    const RawLossRunResult full = runPlacedRawLossNetwork(network, rawLoss->getId(), predictions, labels);

    ASSERT_EQ(full.loss.size(), 1u);
    const float expected = referenceBatchLoss(referenceMseRawLoss(predictions, labels), kBatchSize);
    EXPECT_NEAR(full.loss[0], expected, 1.0e-5f * expected);
}

#include "DeepLearning/Api/Data/Batch.h"
#include "DeepLearning/Api/Layers/Metrics/BinaryAccuracy.h"
#include "DeepLearning/Api/Layers/Metrics/CategoricalAccuracy.h"
#include "DeepLearning/Api/Layers/Metrics/ReductionMetrics.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkInput.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Implementation/Tensor/RaggedTensor.h"
#include "Utilities/ComputeTopology/MachineEvaluator.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace std;
using namespace Thor;
using json = nlohmann::json;

namespace {

void writeOffsets(ThorImplementation::Tensor& offsets, DataType dtype, const vector<uint64_t>& values) {
    if (dtype == DataType::UINT32) {
        uint32_t* dst = offsets.getMemPtr<uint32_t>();
        for (size_t i = 0; i < values.size(); ++i) dst[i] = static_cast<uint32_t>(values[i]);
        return;
    }
    THOR_THROW_IF_FALSE(dtype == DataType::UINT64);
    copy(values.begin(), values.end(), offsets.getMemPtr<uint64_t>());
}

float copyScalarToHost(const ThorImplementation::Tensor& tensor) {
    ThorImplementation::TensorPlacement cpu(ThorImplementation::TensorPlacement::MemDevices::CPU);
    ThorImplementation::Tensor host = tensor.clone(cpu);
    Stream stream = Stream::getNextDownloadStream(tensor.getPlacement().getDeviceNum());
    host.copyFromAsync(tensor, stream);
    stream.synchronize();
    return *host.getMemPtr<float>();
}

RaggedTensor buildPredictions(Network& network,
                              const string& name,
                              DataType offsetsDType,
                              vector<uint64_t> trailing) {
    return RaggedNetworkInput::Builder()
        .network(network)
        .name(name)
        .valuesDataType(DataType::FP32)
        .offsetsDataType(offsetsDType)
        .trailingDimensions(std::move(trailing))
        .maxValuesPerRow(4)
        .build();
}

}  // namespace

TEST(RaggedAccuracyApi, BinaryBuildsAsTokenRatioAndSerializesPartition) {
    for (DataType offsetsDType : {DataType::UINT32, DataType::UINT64}) {
        Network network("accuracy_binary_build_" + ThorImplementation::TensorDescriptor::getElementTypeName(offsetsDType));
        RaggedTensor predictions = buildPredictions(network, "predictions", offsetsDType, {1});
        RaggedTensor labels = RaggedNetworkInput::Builder()
                                  .network(network)
                                  .name("labels")
                                  .valuesDataType(DataType::UINT8)
                                  .trailingDimensions({1})
                                  .partition(predictions)
                                  .build();
        BinaryAccuracy metric = BinaryAccuracy::Builder().network(network).predictions(predictions).labels(labels).build();

        EXPECT_TRUE(metric.getUseRagged());
        EXPECT_EQ(metric.getAggregation(), MetricAggregation::RATIO);
        ASSERT_EQ(metric.getAllInputTensors().size(), 3U);
        EXPECT_EQ(metric.getConnectionType(predictions.getRowPartitionToken()),
                  static_cast<int>(ThorImplementation::Metric::ConnectionType::STRUCTURAL));
        ASSERT_TRUE(metric.getRaggedPredictions().has_value());
        ASSERT_TRUE(metric.getRaggedLabels().has_value());
        EXPECT_EQ(metric.getRaggedPredictions()->getRowPartitionToken(), metric.getRaggedLabels()->getRowPartitionToken());

        const json j = metric.architectureJson();
        EXPECT_EQ(j.at("aggregation").get<MetricAggregation>(), MetricAggregation::RATIO);
        // The predictions and the labels once each, in their slots; their one row partition once.
        EXPECT_FALSE(j.contains("ragged_predictions"));
        EXPECT_FALSE(j.contains("ragged_labels"));
        EXPECT_TRUE(j.at("use_ragged").get<bool>());
        EXPECT_EQ(j.at("predictions"), metric.getRaggedPredictions()->getValues().architectureJson());
        EXPECT_EQ(j.at("labels"), metric.getRaggedLabels()->getValues().architectureJson());
        EXPECT_EQ(j.at("row_partition"), metric.getRaggedPredictions()->getRowPartitionToken().architectureJson());

        shared_ptr<Layer> cloneLayer = metric.clone();
        BinaryAccuracy* clone = dynamic_cast<BinaryAccuracy*>(cloneLayer.get());
        ASSERT_NE(clone, nullptr);
        ASSERT_TRUE(clone->getRaggedPredictions().has_value());
        ASSERT_TRUE(clone->getRaggedLabels().has_value());
        EXPECT_EQ(clone->getRaggedPredictions()->getRowPartitionToken(), clone->getRaggedLabels()->getRowPartitionToken());
    }
}

TEST(RaggedAccuracyApi, CategoricalBuildsIndexAndPerClassContracts) {
    for (bool indexLabels : {false, true}) {
        Network network(indexLabels ? "accuracy_cat_index_build" : "accuracy_cat_per_class_build");
        RaggedTensor predictions = buildPredictions(network, "predictions", DataType::UINT32, {3});
        RaggedTensor labels = RaggedNetworkInput::Builder()
                                  .network(network)
                                  .name("labels")
                                  .valuesDataType(indexLabels ? DataType::UINT32 : DataType::FP32)
                                  .trailingDimensions(indexLabels ? vector<uint64_t>{1} : vector<uint64_t>{3})
                                  .partition(predictions)
                                  .build();
        CategoricalAccuracy::Builder builder =
            CategoricalAccuracy::Builder().network(network).predictions(predictions).labels(labels);
        if (indexLabels)
            builder.receivesClassIndexLabels(3);
        else
            builder.receivesOneHotLabels();
        CategoricalAccuracy metric = builder.build();

        EXPECT_TRUE(metric.getUseRagged());
        EXPECT_EQ(metric.getAggregation(), MetricAggregation::RATIO);
        EXPECT_EQ(metric.getConnectionType(predictions.getRowPartitionToken()),
                  static_cast<int>(ThorImplementation::Metric::ConnectionType::STRUCTURAL));
        const json j = metric.architectureJson();
        EXPECT_EQ(j.at("aggregation").get<MetricAggregation>(), MetricAggregation::RATIO);
        EXPECT_EQ(j.at("label_type").get<CategoricalAccuracy::LabelType>(),
                  indexLabels ? CategoricalAccuracy::LabelType::INDEX : CategoricalAccuracy::LabelType::ONE_HOT);
        EXPECT_FALSE(j.contains("ragged_predictions"));
        EXPECT_TRUE(j.at("use_ragged").get<bool>());
        EXPECT_EQ(j.at("predictions"), metric.getRaggedPredictions()->getValues().architectureJson());
        EXPECT_EQ(j.at("row_partition"), metric.getRaggedPredictions()->getRowPartitionToken().architectureJson());
    }
}

TEST(RaggedAccuracyApi, RejectsDifferentPartitionsAndConfusedClassAxis) {
    Network network("accuracy_reject");
    RaggedTensor binaryPredictions = buildPredictions(network, "binary_predictions", DataType::UINT32, {1});
    RaggedTensor separateBinaryLabels = RaggedNetworkInput::Builder()
                                            .network(network)
                                            .name("separate_binary_labels")
                                            .valuesDataType(DataType::UINT8)
                                            .trailingDimensions({1})
                                            .maxValuesPerRow(4)
                                            .build();
    EXPECT_THROW(BinaryAccuracy::Builder()
                     .network(network)
                     .predictions(binaryPredictions)
                     .labels(separateBinaryLabels)
                     .build(),
                 std::invalid_argument);

    RaggedTensor categoricalPredictions = buildPredictions(network, "cat_predictions", DataType::UINT32, {3});
    RaggedTensor wrongIndexLabels = RaggedNetworkInput::Builder()
                                        .network(network)
                                        .name("wrong_index_labels")
                                        .valuesDataType(DataType::UINT32)
                                        .trailingDimensions({3})
                                        .partition(categoricalPredictions)
                                        .build();
    EXPECT_THROW(CategoricalAccuracy::Builder()
                     .network(network)
                     .predictions(categoricalPredictions)
                     .labels(wrongIndexLabels)
                     .receivesClassIndexLabels(3)
                     .build(),
                 std::invalid_argument);
}


TEST(RaggedAccuracyApi, HostExtentOnlyDoesNotMaterializeDevicePartitionRepresentations) {
    if (MachineEvaluator::instance().getNumGpus() == 0)
        GTEST_SKIP() << "Ragged accuracy physicalization inspection requires a GPU";

    constexpr uint32_t batchSize = 4;
    Network network("ragged_accuracy_host_extent_only");
    RaggedTensor predictions = buildPredictions(network, "predictions", DataType::UINT32, {1});
    RaggedTensor labels = RaggedNetworkInput::Builder()
                              .network(network)
                              .name("labels")
                              .valuesDataType(DataType::UINT8)
                              .trailingDimensions({1})
                              .partition(predictions)
                              .build();
    BinaryAccuracy metric = BinaryAccuracy::Builder().network(network).predictions(predictions).labels(labels).build();
    NetworkOutput::Builder()
        .network(network)
        .name("accuracy")
        .inputTensor(metric.getMetric())
        .dataType(DataType::FP32)
        .build();

    std::shared_ptr<PlacedNetwork> placed = network.place(
        batchSize, /*inferenceOnly=*/true, std::vector<int32_t>{0}, /*forcedNumStampsPerGpu=*/1);
    ASSERT_NE(placed, nullptr);

    const auto& stamp = placed->getStampedNetwork(0);
    const auto requirements = stamp.getExternalRowPartitionRequirementsForTest(predictions.getRowPartitionId());
    ASSERT_TRUE(requirements.has_value());
    EXPECT_EQ(requirements.value(), ThorImplementation::RaggedPartitionRequirement::HOST_EXTENT);
    EXPECT_EQ(stamp.getManagedPartitionActiveCountInputForTest(predictions.getRowPartitionId()), nullptr);
    EXPECT_EQ(stamp.getManagedPartitionOffsetsInputForTest(predictions.getRowPartitionId()), nullptr);
}

TEST(RaggedAccuracyApi, BinaryPartialTailUsesAuthoritativeHostBoundaryAtValidLogicalRowCount) {
    if (MachineEvaluator::instance().getNumGpus() == 0)
        GTEST_SKIP() << "Ragged BinaryAccuracy execution requires a GPU";

    constexpr uint32_t batchSize = 4;
    constexpr uint64_t maxValuesPerRow = 4;
    constexpr uint64_t maxTotalValues = batchSize * maxValuesPerRow;
    for (DataType offsetsDType : {DataType::UINT32, DataType::UINT64}) {
        Network network("accuracy_binary_partial_" + ThorImplementation::TensorDescriptor::getElementTypeName(offsetsDType));
        RaggedTensor predictions = buildPredictions(network, "predictions", offsetsDType, {1});
        RaggedTensor labels = RaggedNetworkInput::Builder()
                                  .network(network)
                                  .name("labels")
                                  .valuesDataType(DataType::UINT8)
                                  .trailingDimensions({1})
                                  .partition(predictions)
                                  .build();
        BinaryAccuracy metric = BinaryAccuracy::Builder().network(network).predictions(predictions).labels(labels).build();
        NetworkOutput::Builder().network(network).name("accuracy").inputTensor(metric.getMetric()).dataType(DataType::FP32).build();

        shared_ptr<PlacedNetwork> placed = network.place(
            batchSize, /*inferenceOnly=*/true, vector<int32_t>{0}, /*forcedNumStampsPerGpu=*/1);
        ASSERT_NE(placed, nullptr);
        placed->preallocateInputSlots(1);
        placed->preallocateOutputSlots(1);
        placed->synchronize();

        ThorImplementation::TensorPlacement cpu(ThorImplementation::TensorPlacement::MemDevices::CPU);
        ThorImplementation::Tensor packedPredictions(
            cpu, ThorImplementation::TensorDescriptor(DataType::FP32, {maxTotalValues, 1}));
        ThorImplementation::Tensor packedLabels(
            cpu, ThorImplementation::TensorDescriptor(DataType::UINT8, {maxTotalValues, 1}));
        float* predictionData = packedPredictions.getMemPtr<float>();
        uint8_t* labelData = packedLabels.getMemPtr<uint8_t>();
        fill(predictionData, predictionData + maxTotalValues, numeric_limits<float>::quiet_NaN());
        fill(labelData, labelData + maxTotalValues, static_cast<uint8_t>(255));
        // Valid rows 0-1 stop at authoritative host boundary 2: one correct, one wrong.
        predictionData[0] = 0.9f; labelData[0] = 1;
        predictionData[1] = 0.1f; labelData[1] = 1;
        // Populated invalid rows would make the answer very different if read.
        predictionData[2] = 0.9f; labelData[2] = 1;
        predictionData[3] = 0.9f; labelData[3] = 1;
        predictionData[4] = 0.9f; labelData[4] = 1;
        predictionData[5] = 0.9f; labelData[5] = 1;
        predictionData[6] = 0.9f; labelData[6] = 1;

        ThorImplementation::Tensor offsets(
            cpu, ThorImplementation::TensorDescriptor(offsetsDType, {batchSize + 1}));
        writeOffsets(offsets, offsetsDType, {0, 2, 2, 5, 7});

        Batch batch;
        batch.insert("predictions", ThorImplementation::RaggedTensor(packedPredictions, offsets, maxValuesPerRow));
        batch.insert("labels", packedLabels);
        batch.setValidExampleCount(2);

        map<string, ThorImplementation::Tensor> outputs;
        map<string, Event> outputReadyEvents;
        Event done = placed->submitBatch(0, batch, outputs, outputReadyEvents, /*isInferenceOnly=*/true);
        done.synchronize();
        outputReadyEvents.at("accuracy").synchronize();
        EXPECT_NEAR(copyScalarToHost(outputs.at("accuracy")), 0.5f, 1.0e-6f);

        map<string, ThorImplementation::MetricBatchStatisticTensors> statistics =
            placed->getMetricBatchStatisticTensorsForSlot(0, 0);
        ASSERT_TRUE(statistics.count("accuracy"));
        auto& stat = statistics.at("accuracy");
        EXPECT_EQ(stat.aggregation, MetricAggregation::RATIO);
        ASSERT_TRUE(stat.numerator.has_value());
        ASSERT_TRUE(stat.denominator.has_value());
        stat.readyEvent.synchronize();
        EXPECT_FLOAT_EQ(*stat.numerator->getMemPtr<float>(), 1.0f);
        EXPECT_FLOAT_EQ(*stat.denominator->getMemPtr<float>(), 2.0f);
        placed->synchronize();
    }
}

// One real archive exercises the shared metric stamping contract without
// duplicating the existing tokenwise numerical and partial-batch tests.
TEST(RaggedAccuracyApi, MetricsRecoverLogicalPartitionsAndPlaceAtTwoBatchSizes) {
    if (MachineEvaluator::instance().getNumGpus() == 0)
        GTEST_SKIP() << "Metric placement regression requires a GPU";

    const string name = "logical_metric_geometry";
    const auto archive = std::filesystem::temp_directory_path() /
        (name + "_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::remove_all(archive);
    {
        Network network(name);
        auto makeInput = [&](const string& inputName, DataType dtype, vector<uint64_t> trailing) {
            return RaggedNetworkInput::Builder()
                .network(network).name(inputName).valuesDataType(dtype)
                .offsetsDataType(DataType::UINT32).trailingDimensions(trailing)
                .maxValuesPerRow(3).build();
        };
        auto makeSibling = [&](const string& inputName, DataType dtype, vector<uint64_t> trailing,
                               const RaggedTensor& partition) {
            return RaggedNetworkInput::Builder().network(network).name(inputName)
                .valuesDataType(dtype).trailingDimensions(trailing).partition(partition).build();
        };
        auto exportMetric = [&](const string& metricName, Tensor metric) {
            NetworkOutput::Builder().network(network).name(metricName)
                .inputTensor(metric).dataType(DataType::FP32).build();
        };

        const RaggedTensor binary = makeInput("binary", DataType::FP32, {1});
        const RaggedTensor binaryLabels = makeSibling("binary_labels", DataType::UINT8, {1}, binary);
        exportMetric("binary_accuracy", BinaryAccuracy::Builder().network(network)
            .predictions(binary).labels(binaryLabels).build().getMetric());

        const RaggedTensor category = makeInput("category", DataType::FP32, {3});
        const RaggedTensor categoryLabels = makeSibling("category_labels", DataType::UINT32, {1}, category);
        exportMetric("categorical_accuracy", CategoricalAccuracy::Builder().network(network)
            .predictions(category).labels(categoryLabels).receivesClassIndexLabels(3).build().getMetric());

        const RaggedTensor values = makeInput("values", DataType::FP32, {2});
        const RaggedTensor weights = makeSibling("weights", DataType::FP32, {2}, values);
        exportMetric("mean", Mean::Builder().network(network).values(values).build().getMetric());
        exportMetric("sum", Sum::Builder().network(network).values(values).build().getMetric());
        exportMetric("min", Min::Builder().network(network).values(values).build().getMetric());
        exportMetric("max", Max::Builder().network(network).values(values).build().getMetric());
        exportMetric("weighted_mean", WeightedMean::Builder().network(network)
            .values(values).weights(weights).build().getMetric());
        network.save(archive.string(), true);
    }

    for (uint32_t batchSize : {2U, 7U}) {
        Network loaded(name);
        ASSERT_NO_THROW(loaded.load(archive.string()));
        const auto inputs = loaded.getExternalRaggedNetworkInputs();
        ASSERT_EQ(inputs.size(), 6U);
        for (const auto& input : inputs) {
            EXPECT_EQ(input.raggedTensor.getOffsetsDimensions(), (vector<uint64_t>{1}));
            EXPECT_EQ(input.raggedTensor.getValuesDimensions().front(), 3U);
            EXPECT_EQ(input.raggedTensor.getDescriptorForPlacement(batchSize).getMaxTotalValues(), batchSize * 3U);
        }
        shared_ptr<PlacedNetwork> placed;
        ASSERT_NO_THROW(placed = loaded.place(
            batchSize, /*inferenceOnly=*/true, vector<int32_t>{0},
            /*forcedNumStampsPerGpu=*/1));
        ASSERT_NE(placed, nullptr);
        placed->synchronize();
    }
    std::filesystem::remove_all(archive);
}

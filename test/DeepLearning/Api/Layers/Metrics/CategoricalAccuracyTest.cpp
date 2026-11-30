#include <optional>
#include "DeepLearning/Api/Layers/Metrics/CategoricalAccuracy.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "test/DeepLearning/Implementation/Layers/LayerTestHelper.h"

#include "gtest/gtest.h"

#include <stdio.h>
#include <memory>
#include <nlohmann/json.hpp>
#include "test/TestTempDirectory.h"

using namespace std;
using namespace Thor;
using json = nlohmann::json;

TEST(CategoricalAccuracy, ClassIndexLabelBuilds) {
    srand(time(nullptr));

    for (uint32_t t = 0; t < 10; ++t) {
        Network network("testNetwork");

        vector<uint64_t> labelDimensions = {1};
        vector<uint64_t> dimensions;
        uint64_t numClasses = 2UL + (rand() % 1000);
        dimensions = {numClasses};
        DataType predictionsDataType = rand() % 2 ? DataType::FP32 : DataType::FP16;
        DataType accuracyDataType = DataType::FP32;

        DataType labelsDataType;
        uint32_t r = rand() % 3;
        if (r == 0)
            labelsDataType = DataType::UINT8;
        else if (r == 1)
            labelsDataType = DataType::UINT16;
        else
            labelsDataType = DataType::UINT32;

        Tensor predictions(predictionsDataType, dimensions);
        Tensor labels(labelsDataType, labelDimensions);

        CategoricalAccuracy::Builder categoricalAccuracyBuilder =
            CategoricalAccuracy::Builder().network(network).predictions(predictions).labels(labels).receivesClassIndexLabels(numClasses);
        CategoricalAccuracy categoricalAccuracy = categoricalAccuracyBuilder.build();

        ASSERT_TRUE(categoricalAccuracy.isInitialized());
        ASSERT_EQ(categoricalAccuracy.getAggregation(), MetricAggregation::MEAN_BY_EXAMPLE);

        std::optional<Tensor> actualInput = categoricalAccuracy.getFeatureInput();
        ASSERT_TRUE(actualInput.has_value());
        ASSERT_EQ(actualInput.value().getDataType(), predictionsDataType);
        ASSERT_EQ(actualInput.value().getDimensions(), dimensions);

        std::optional<Tensor> actualLabels = categoricalAccuracy.getLabels();
        ASSERT_TRUE(actualLabels.has_value());
        ASSERT_EQ(actualLabels.value().getDataType(), labelsDataType);
        ASSERT_EQ(actualLabels.value().getDimensions(), labelDimensions);

        std::optional<Tensor> actualAccuracy = categoricalAccuracy.getFeatureOutput();
        ASSERT_TRUE(actualAccuracy.has_value());
        ASSERT_EQ(actualAccuracy.value().getDataType(), accuracyDataType);
        ASSERT_EQ(actualAccuracy.value().getDimensions(), vector<uint64_t>({1}));

        shared_ptr<Layer> cloneLayer = categoricalAccuracy.clone();
        CategoricalAccuracy *clone = dynamic_cast<CategoricalAccuracy *>(cloneLayer.get());
        assert(clone != nullptr);

        ASSERT_TRUE(clone->isInitialized());

        std::optional<Tensor> cloneInput = clone->getFeatureInput();
        ASSERT_TRUE(cloneInput.has_value());
        ASSERT_EQ(cloneInput.value().getDataType(), predictionsDataType);
        ASSERT_EQ(cloneInput.value().getDimensions(), dimensions);

        std::optional<Tensor> cloneLabels = clone->getLabels();
        ASSERT_TRUE(cloneLabels.has_value());
        ASSERT_EQ(cloneLabels.value().getDataType(), labelsDataType);
        ASSERT_EQ(cloneLabels.value().getDimensions(), labelDimensions);

        std::optional<Tensor> cloneAccuracy = clone->getFeatureOutput();
        ASSERT_TRUE(cloneAccuracy.has_value());
        ASSERT_EQ(cloneAccuracy.value().getDataType(), accuracyDataType);
        ASSERT_EQ(cloneAccuracy.value().getDimensions(), vector<uint64_t>({1}));

        ASSERT_EQ(categoricalAccuracy.getId(), clone->getId());
        ASSERT_GT(categoricalAccuracy.getId(), 1u);

        ASSERT_TRUE(categoricalAccuracy == *clone);
        ASSERT_FALSE(categoricalAccuracy != *clone);
        ASSERT_FALSE(categoricalAccuracy > *clone);
        ASSERT_FALSE(categoricalAccuracy < *clone);
    }
}

TEST(Activations, CategoricalAccuracySerializeDeserialize) {
    srand(time(nullptr));

    Network initialNetwork("initialNetwork");

    DataType predictionsDataType = rand() % 2 ? DataType::FP16 : DataType::FP32;
    uint64_t numClasses = 2U + (rand() % 20);
    vector<uint64_t> predictionsDimensions = {numClasses};
    NetworkInput predictionsNetworkInput = NetworkInput::Builder()
                                               .network(initialNetwork)
                                               .name("predictionsInput")
                                               .dimensions(predictionsDimensions)
                                               .dataType(predictionsDataType)
                                               .build();

    DataType labelsDataType = rand() % 2 ? DataType::UINT16 : DataType::UINT32;
    bool oneHotLabels = rand() % 2;
    vector<uint64_t> labelsDimensions;
    if (oneHotLabels)
        labelsDimensions.push_back(numClasses);
    else
        labelsDimensions.push_back(1);
    NetworkInput labelsNetworkInput =
        NetworkInput::Builder().network(initialNetwork).name("labelsInput").dimensions(labelsDimensions).dataType(labelsDataType).build();

    CategoricalAccuracy::Builder builder = CategoricalAccuracy::Builder()
                                               .network(initialNetwork)
                                               .predictions(predictionsNetworkInput.getFeatureOutput().value())
                                               .labels(labelsNetworkInput.getFeatureOutput().value());

    if (oneHotLabels)
        builder.receivesOneHotLabels();
    else
        builder.receivesClassIndexLabels(numClasses);

    CategoricalAccuracy categoricalAccuracy = builder.build();

    NetworkOutput networkOutput = NetworkOutput::Builder()
                                      .network(initialNetwork)
                                      .name("testOutput")
                                      .inputTensor(categoricalAccuracy.getMetric())
                                      .dataType(labelsDataType)
                                      .build();

    ASSERT_TRUE(categoricalAccuracy.isInitialized());

    Tensor predictionsInput = categoricalAccuracy.getPredictions();
    Tensor labelsInput = categoricalAccuracy.getLabels();
    Tensor metricTensor = categoricalAccuracy.getMetric();
    assert(predictionsInput == predictionsNetworkInput.getFeatureOutput().value());
    assert(labelsInput == labelsNetworkInput.getFeatureOutput().value());
    assert(metricTensor == networkOutput.getFeatureInput());

    // Now stamp the network and test serialization
    Stream stream(0);
    uint32_t batchSize = 1 + (rand() % 16);
    vector<Event> initDoneEvents;
    shared_ptr<PlacedNetwork> initialPlacedNetwork = initialNetwork.place(batchSize, initDoneEvents);
    ASSERT_TRUE(initialPlacedNetwork != nullptr);
    for (uint32_t i = 0; i < initDoneEvents.size(); ++i) {
        stream.waitEvent(initDoneEvents[i]);
    }
    initDoneEvents.clear();

    // Fetch the layer from the network
    ASSERT_EQ(initialPlacedNetwork->getNumStamps(), 1UL);
    ThorImplementation::StampedNetwork &stampedNetwork = initialPlacedNetwork->getStampedNetwork(0);

    thor_file::TarWriter archiveWriter("testModel");

    json categoricalAccuracyJ = categoricalAccuracy.serialize(archiveWriter, stream);
    json predictionsNetworkInputJ = predictionsNetworkInput.serialize(archiveWriter, stream);
    json labelsNetworkInputJ = labelsNetworkInput.serialize(archiveWriter, stream);
    json networkOutputJ = networkOutput.serialize(archiveWriter, stream);

    // printf("%s\n", predictionsNetworkInputJ.dump(4).c_str());
    // printf("%s\n", labelsNetworkInputJ.dump(4).c_str());
    // printf("%s\n", categoricalAccuracyJ.dump(4).c_str());
    // printf("%s\n", networkOutputJ.dump(4).c_str());

    ASSERT_EQ(categoricalAccuracyJ["factory"], "metric");
    ASSERT_EQ(categoricalAccuracyJ["version"], "1.0.0");
    ASSERT_EQ(categoricalAccuracyJ["layer_type"], "categorical_accuracy");
    ASSERT_EQ(categoricalAccuracyJ["aggregation"].get<MetricAggregation>(), MetricAggregation::MEAN_BY_EXAMPLE);

    // Ensure polymorphism is properly wired and that we get the same result when serializing from the base class
    Layer *layer = &categoricalAccuracy;
    json fromLayerJ = layer->serialize(archiveWriter, stream);
    ASSERT_EQ(categoricalAccuracyJ, fromLayerJ);

    EXPECT_TRUE(categoricalAccuracyJ.contains("predictions"));
    EXPECT_TRUE(categoricalAccuracyJ.contains("labels"));
    EXPECT_TRUE(categoricalAccuracyJ.contains("metric"));
    EXPECT_TRUE(categoricalAccuracyJ.contains("label_type"));

    CategoricalAccuracy::LabelType jsonLabelType = categoricalAccuracyJ.at("label_type").get<CategoricalAccuracy::LabelType>();
    CategoricalAccuracy::LabelType labelType =
        oneHotLabels ? CategoricalAccuracy::LabelType::ONE_HOT : CategoricalAccuracy::LabelType::INDEX;
    ASSERT_EQ(jsonLabelType, labelType);

    const auto &predictions = categoricalAccuracyJ.at("predictions");
    ASSERT_TRUE(predictions.is_object());
    ASSERT_TRUE(predictions.at("data_type").is_string());
    string predictionsDataTypeString = predictionsDataType == DataType::FP16 ? "fp16" : "fp32";
    EXPECT_EQ(predictions.at("data_type").get<string>(), predictionsDataTypeString);
    ASSERT_TRUE(predictions.at("dimensions").is_array());
    ASSERT_EQ(predictions.at("dimensions").get<vector<uint64_t>>(), predictionsDimensions);
    ASSERT_TRUE(predictions.at("id").is_number_integer());

    const auto &labels = categoricalAccuracyJ.at("labels");
    ASSERT_TRUE(labels.is_object());
    ASSERT_TRUE(labels.at("data_type").is_string());
    EXPECT_EQ(labels.at("data_type").get<DataType>(), labelsDataType);
    ASSERT_TRUE(labels.at("dimensions").is_array());
    ASSERT_EQ(labels.at("dimensions").get<vector<uint64_t>>(), labelsDimensions);
    ASSERT_TRUE(labels.at("id").is_number_integer());

    vector<uint64_t> metricDimensions = {1U};
    const auto &metric = categoricalAccuracyJ.at("metric");
    ASSERT_TRUE(metric.is_object());
    ASSERT_TRUE(metric.at("data_type").is_string());
    EXPECT_EQ(metric.at("data_type").get<string>(), "fp32");
    ASSERT_TRUE(metric.at("dimensions").is_array());
    ASSERT_EQ(metric.at("dimensions").get<vector<uint64_t>>(), metricDimensions);
    ASSERT_TRUE(metric.at("id").is_number_integer());

    ////////////////////////////
    // Deserialize
    ////////////////////////////
    // Verify that the layer gets added to the network and that its weights are set to the correct values
    Network newNetwork("newNetwork");

    // Write a dummy file with data into the archive since none of the layers wrote anything into it (no weights)
    ThorImplementation::TensorPlacement cpuPlacement(ThorImplementation::TensorPlacement::MemDevices::CPU);
    ThorImplementation::TensorDescriptor descriptor(ThorImplementation::DataType::UINT8, {4});
    ThorImplementation::Tensor dummyData(cpuPlacement, descriptor);
    archiveWriter.addArchiveFile("dummy", dummyData);

    archiveWriter.createArchive(ThorTest::tempDirectory(), true);
    shared_ptr<thor_file::TarReader> archiveReader = make_shared<thor_file::TarReader>("testModel", ThorTest::tempDirectory());

    Layer::deserialize(archiveReader, predictionsNetworkInputJ, &newNetwork);
    Layer::deserialize(archiveReader, labelsNetworkInputJ, &newNetwork);
    Layer::deserialize(archiveReader, categoricalAccuracyJ, &newNetwork);
    Layer::deserialize(archiveReader, networkOutputJ, &newNetwork);

    batchSize = 1 + (rand() % 16);
    shared_ptr<PlacedNetwork> newPlacedNetwork = newNetwork.place(batchSize, initDoneEvents);
    ASSERT_TRUE(newPlacedNetwork != nullptr);
    for (uint32_t i = 0; i < initDoneEvents.size(); ++i) {
        stream.waitEvent(initDoneEvents[i]);
    }
    initDoneEvents.clear();

    ASSERT_EQ(newPlacedNetwork->getNumStamps(), 1UL);
    stampedNetwork = newPlacedNetwork->getStampedNetwork(0);

    vector<shared_ptr<ThorImplementation::Layer>> otherLayers = stampedNetwork.getOtherLayers();
    ASSERT_EQ(otherLayers.size(), 1U);
    shared_ptr<ThorImplementation::CategoricalAccuracy> stampedCategoricalAccuracy =
        dynamic_pointer_cast<ThorImplementation::CategoricalAccuracy>(otherLayers[0]);
    ASSERT_NE(stampedCategoricalAccuracy, nullptr);

    vector<shared_ptr<ThorImplementation::NetworkInput>> inputLayers = stampedNetwork.getInputs();
    ASSERT_EQ(inputLayers.size(), 2U);
    shared_ptr<ThorImplementation::NetworkInput> stampedInput0 = dynamic_pointer_cast<ThorImplementation::NetworkInput>(inputLayers[0]);
    ASSERT_NE(inputLayers[0], nullptr);
    shared_ptr<ThorImplementation::NetworkInput> stampedInput1 = dynamic_pointer_cast<ThorImplementation::NetworkInput>(inputLayers[1]);
    ASSERT_NE(inputLayers[1], nullptr);

    vector<shared_ptr<ThorImplementation::NetworkOutput>> outputLayers = stampedNetwork.getOutputs();
    ASSERT_EQ(outputLayers.size(), 1U);
    shared_ptr<ThorImplementation::NetworkOutput> stampedOutput = dynamic_pointer_cast<ThorImplementation::NetworkOutput>(outputLayers[0]);
    ASSERT_NE(outputLayers[0], nullptr);

    ASSERT_TRUE(stampedInput0->getFeatureOutput().has_value());
    ASSERT_TRUE(stampedInput1->getFeatureOutput().has_value());
    ASSERT_TRUE(stampedOutput->getFeatureInput().has_value());

    if (stampedInput0->getFeatureOutput().value() == stampedCategoricalAccuracy->getFeatureInput().value()) {
        ASSERT_EQ(stampedInput1->getFeatureOutput().value(), stampedCategoricalAccuracy->getLabelsInput().value());
    } else {
        ASSERT_EQ(stampedInput0->getFeatureOutput().value(), stampedCategoricalAccuracy->getLabelsInput().value());
        ASSERT_EQ(stampedInput1->getFeatureOutput().value(), stampedCategoricalAccuracy->getFeatureInput().value());
    }
    ASSERT_EQ(stampedCategoricalAccuracy->getFeatureOutput().value(), stampedOutput->getFeatureInput().value());

    filesystem::remove(ThorTest::tempDirectory() + "testModel.thor.tar");
}

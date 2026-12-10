#include <optional>
#include "DeepLearning/Api/Layers/Utility/Pooling.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"

#include "gtest/gtest.h"

#include <stdio.h>
#include <memory>
#include "test/TestTempDirectory.h"

using namespace Thor;
using namespace std;
using json = nlohmann::json;

TEST(UtilityApiLayers, PoolingNoPaddingBuilds) {
    srand(time(nullptr));

    Network network("testNetwork");

    vector<uint64_t> dimensions;
    int numDimensions = 3;
    for (int i = 0; i < numDimensions; ++i)
        dimensions.push_back(10 + (rand() % 1000));
    DataType dataType = rand() % 2 ? DataType::FP32 : DataType::FP16;

    uint32_t windowHeight = 1 + (rand() % dimensions[0]);
    uint32_t windowWidth = 1 + (rand() % dimensions[1]);
    uint32_t verticalStride = 1 + (rand() % 10);
    uint32_t horizontalStride = 1 + (rand() % 10);

    Tensor featureInput(dataType, dimensions);
    Pooling pooling = Pooling::Builder()
                          .network(network)
                          .featureInput(featureInput)
                          .type(Pooling::Type::AVERAGE)
                          .windowHeight(windowHeight)
                          .windowWidth(windowWidth)
                          .verticalStride(verticalStride)
                          .horizontalStride(horizontalStride)
                          .noPadding()
                          .build();

    ASSERT_TRUE(pooling.isInitialized());

    std::optional<Tensor> actualInput = pooling.getFeatureInput();
    ASSERT_TRUE(actualInput.has_value());
    ASSERT_EQ(actualInput.value().getDataType(), dataType);
    ASSERT_EQ(actualInput.value().getDimensions(), dimensions);

    vector<uint64_t> outputDimensions;
    uint32_t outputHeight = Pooling::Builder::computeOutputDimension(dimensions[0], verticalStride, windowHeight, 0);
    uint32_t outputWidth = Pooling::Builder::computeOutputDimension(dimensions[1], horizontalStride, windowWidth, 0);
    // Channels-last: [H, W, C].
    outputDimensions.push_back(outputHeight);
    outputDimensions.push_back(outputWidth);
    outputDimensions.push_back(dimensions[2]);

    std::optional<Tensor> actualOutput = pooling.getFeatureOutput();
    ASSERT_TRUE(actualOutput.has_value());
    ASSERT_EQ(actualOutput.value().getDataType(), dataType);
    ASSERT_EQ(actualOutput.value().getDimensions(), outputDimensions);

    ASSERT_EQ(pooling.getWindowHeight(), windowHeight);
    ASSERT_EQ(pooling.getWindowWidth(), windowWidth);
    ASSERT_EQ(pooling.getVerticalStride(), verticalStride);
    ASSERT_EQ(pooling.getHorizontalStride(), horizontalStride);
    ASSERT_EQ(pooling.getVerticalPadding(), 0u);
    ASSERT_EQ(pooling.getHorizontalPadding(), 0u);

    shared_ptr<Layer> cloneLayer = pooling.clone();
    Pooling *clone = dynamic_cast<Pooling *>(cloneLayer.get());
    assert(clone != nullptr);

    ASSERT_TRUE(clone->isInitialized());

    std::optional<Tensor> cloneInput = clone->getFeatureInput();
    ASSERT_TRUE(cloneInput.has_value());
    ASSERT_EQ(cloneInput.value().getDataType(), dataType);
    ASSERT_EQ(cloneInput.value().getDimensions(), dimensions);

    std::optional<Tensor> cloneOutput = clone->getFeatureOutput();
    ASSERT_TRUE(cloneOutput.has_value());
    ASSERT_EQ(cloneOutput.value().getDataType(), dataType);
    ASSERT_EQ(cloneOutput.value().getDimensions(), outputDimensions);

    ASSERT_EQ(clone->getWindowHeight(), windowHeight);
    ASSERT_EQ(clone->getWindowWidth(), windowWidth);
    ASSERT_EQ(clone->getVerticalStride(), verticalStride);
    ASSERT_EQ(clone->getHorizontalStride(), horizontalStride);
    ASSERT_EQ(clone->getVerticalPadding(), 0u);
    ASSERT_EQ(clone->getHorizontalPadding(), 0u);

    ASSERT_EQ(pooling.getId(), clone->getId());
    ASSERT_GT(pooling.getId(), 1u);

    ASSERT_TRUE(pooling == *clone);
    ASSERT_FALSE(pooling != *clone);
    ASSERT_FALSE(pooling > *clone);
    ASSERT_FALSE(pooling < *clone);
}

TEST(UtilityApiLayers, PoolingDefaultPaddingBuilds) {
    srand(time(nullptr));

    Network network("testNetwork");

    vector<uint64_t> dimensions;
    int numDimensions = 3;
    for (int i = 0; i < numDimensions; ++i)
        dimensions.push_back(10 + (rand() % 1000));
    DataType dataType = rand() % 2 ? DataType::FP32 : DataType::FP16;

    uint32_t windowHeight = 1 + (rand() % dimensions[0]);
    uint32_t windowWidth = 1 + (rand() % dimensions[1]);
    uint32_t verticalStride = 1 + (rand() % 10);
    uint32_t horizontalStride = 1 + (rand() % 10);

    Tensor featureInput(dataType, dimensions);
    Pooling pooling = Pooling::Builder()
                          .network(network)
                          .featureInput(featureInput)
                          .type(Pooling::Type::AVERAGE)
                          .windowHeight(windowHeight)
                          .windowWidth(windowWidth)
                          .verticalStride(verticalStride)
                          .horizontalStride(horizontalStride)
                          .build();

    ASSERT_TRUE(pooling.isInitialized());

    std::optional<Tensor> actualInput = pooling.getFeatureInput();
    ASSERT_TRUE(actualInput.has_value());
    ASSERT_EQ(actualInput.value().getDataType(), dataType);
    ASSERT_EQ(actualInput.value().getDimensions(), dimensions);

    vector<uint64_t> outputDimensions;
    uint32_t outputHeight = Pooling::Builder::computeOutputDimension(dimensions[0], verticalStride, windowHeight, 0);
    uint32_t outputWidth = Pooling::Builder::computeOutputDimension(dimensions[1], horizontalStride, windowWidth, 0);
    // Channels-last: [H, W, C].
    outputDimensions.push_back(outputHeight);
    outputDimensions.push_back(outputWidth);
    outputDimensions.push_back(dimensions[2]);

    std::optional<Tensor> actualOutput = pooling.getFeatureOutput();
    ASSERT_TRUE(actualOutput.has_value());
    ASSERT_EQ(actualOutput.value().getDataType(), dataType);
    ASSERT_EQ(actualOutput.value().getDimensions(), outputDimensions);

    ASSERT_EQ(pooling.getWindowHeight(), windowHeight);
    ASSERT_EQ(pooling.getWindowWidth(), windowWidth);
    ASSERT_EQ(pooling.getVerticalStride(), verticalStride);
    ASSERT_EQ(pooling.getHorizontalStride(), horizontalStride);
    ASSERT_EQ(pooling.getVerticalPadding(), 0u);
    ASSERT_EQ(pooling.getHorizontalPadding(), 0u);

    shared_ptr<Layer> cloneLayer = pooling.clone();
    Pooling *clone = dynamic_cast<Pooling *>(cloneLayer.get());
    assert(clone != nullptr);

    ASSERT_TRUE(clone->isInitialized());

    std::optional<Tensor> cloneInput = clone->getFeatureInput();
    ASSERT_TRUE(cloneInput.has_value());
    ASSERT_EQ(cloneInput.value().getDataType(), dataType);
    ASSERT_EQ(cloneInput.value().getDimensions(), dimensions);

    std::optional<Tensor> cloneOutput = clone->getFeatureOutput();
    ASSERT_TRUE(cloneOutput.has_value());
    ASSERT_EQ(cloneOutput.value().getDataType(), dataType);
    ASSERT_EQ(cloneOutput.value().getDimensions(), outputDimensions);

    ASSERT_EQ(clone->getWindowHeight(), windowHeight);
    ASSERT_EQ(clone->getWindowWidth(), windowWidth);
    ASSERT_EQ(clone->getVerticalStride(), verticalStride);
    ASSERT_EQ(clone->getHorizontalStride(), horizontalStride);
    ASSERT_EQ(clone->getVerticalPadding(), 0u);
    ASSERT_EQ(clone->getHorizontalPadding(), 0u);

    ASSERT_EQ(pooling.getId(), clone->getId());
    ASSERT_GT(pooling.getId(), 1u);

    ASSERT_TRUE(pooling == *clone);
    ASSERT_FALSE(pooling != *clone);
    ASSERT_FALSE(pooling > *clone);
    ASSERT_FALSE(pooling < *clone);
}

TEST(UtilityApiLayers, PoolingSpecifiedPaddingBuilds) {
    srand(time(nullptr));

    Network network("testNetwork");

    vector<uint64_t> dimensions;
    int numDimensions = 3;
    for (int i = 0; i < numDimensions; ++i)
        dimensions.push_back(10 + (rand() % 1000));
    DataType dataType = rand() % 2 ? DataType::FP32 : DataType::FP16;

    uint32_t windowHeight = 1 + (rand() % dimensions[0]);
    uint32_t windowWidth = 1 + (rand() % dimensions[1]);
    uint32_t verticalStride = 1 + (rand() % 10);
    uint32_t horizontalStride = 1 + (rand() % 10);
    uint32_t verticalPadding = rand() % windowHeight;
    uint32_t horizontalPadding = rand() % windowWidth;

    Tensor featureInput(dataType, dimensions);
    Pooling pooling = Pooling::Builder()
                          .network(network)
                          .featureInput(featureInput)
                          .type(Pooling::Type::MAX)
                          .windowHeight(windowHeight)
                          .windowWidth(windowWidth)
                          .verticalStride(verticalStride)
                          .horizontalStride(horizontalStride)
                          .verticalPadding(verticalPadding)
                          .horizontalPadding(horizontalPadding)
                          .build();

    ASSERT_TRUE(pooling.isInitialized());

    std::optional<Tensor> actualInput = pooling.getFeatureInput();
    ASSERT_TRUE(actualInput.has_value());
    ASSERT_EQ(actualInput.value().getDataType(), dataType);
    ASSERT_EQ(actualInput.value().getDimensions(), dimensions);

    vector<uint64_t> outputDimensions;
    uint32_t outputHeight = Pooling::Builder::computeOutputDimension(dimensions[0], verticalStride, windowHeight, verticalPadding);
    uint32_t outputWidth = Pooling::Builder::computeOutputDimension(dimensions[1], horizontalStride, windowWidth, horizontalPadding);
    // Channels-last: [H, W, C].
    outputDimensions.push_back(outputHeight);
    outputDimensions.push_back(outputWidth);
    outputDimensions.push_back(dimensions[2]);

    std::optional<Tensor> actualOutput = pooling.getFeatureOutput();
    ASSERT_TRUE(actualOutput.has_value());
    ASSERT_EQ(actualOutput.value().getDataType(), dataType);
    ASSERT_EQ(actualOutput.value().getDimensions(), outputDimensions);

    ASSERT_EQ(pooling.getWindowHeight(), windowHeight);
    ASSERT_EQ(pooling.getWindowWidth(), windowWidth);
    ASSERT_EQ(pooling.getVerticalStride(), verticalStride);
    ASSERT_EQ(pooling.getHorizontalStride(), horizontalStride);
    ASSERT_EQ(pooling.getVerticalPadding(), verticalPadding);
    ASSERT_EQ(pooling.getHorizontalPadding(), horizontalPadding);

    shared_ptr<Layer> cloneLayer = pooling.clone();
    Pooling *clone = dynamic_cast<Pooling *>(cloneLayer.get());
    assert(clone != nullptr);

    ASSERT_TRUE(clone->isInitialized());

    std::optional<Tensor> cloneInput = clone->getFeatureInput();
    ASSERT_TRUE(cloneInput.has_value());
    ASSERT_EQ(cloneInput.value().getDataType(), dataType);
    ASSERT_EQ(cloneInput.value().getDimensions(), dimensions);

    std::optional<Tensor> cloneOutput = clone->getFeatureOutput();
    ASSERT_TRUE(cloneOutput.has_value());
    ASSERT_EQ(cloneOutput.value().getDataType(), dataType);
    ASSERT_EQ(cloneOutput.value().getDimensions(), outputDimensions);

    ASSERT_EQ(clone->getWindowHeight(), windowHeight);
    ASSERT_EQ(clone->getWindowWidth(), windowWidth);
    ASSERT_EQ(clone->getVerticalStride(), verticalStride);
    ASSERT_EQ(clone->getHorizontalStride(), horizontalStride);
    ASSERT_EQ(clone->getVerticalPadding(), verticalPadding);
    ASSERT_EQ(clone->getHorizontalPadding(), horizontalPadding);

    ASSERT_EQ(pooling.getId(), clone->getId());
    ASSERT_GT(pooling.getId(), 1u);

    ASSERT_TRUE(pooling == *clone);
    ASSERT_FALSE(pooling != *clone);
    ASSERT_FALSE(pooling > *clone);
    ASSERT_FALSE(pooling < *clone);
}

TEST(UtilityApiLayers, PoolingSerializeDeserialize) {
    srand(time(nullptr));

    Network initialNetwork("initialNetwork");
    Stream stream(0);

    vector<uint64_t> dimensions;
    int numDimensions = 3;
    for (int i = 0; i < numDimensions; ++i)
        dimensions.push_back(10 + (rand() % 100));
    DataType dataType = rand() % 2 ? DataType::FP32 : DataType::FP16;
    string dataTypeString = dataType == DataType::FP32 ? "fp32" : "fp16";
    Pooling::Type poolingType = rand() % 2 ? Pooling::Type::AVERAGE : Pooling::Type::MAX;

    uint32_t windowHeight = 1 + (rand() % dimensions[0]);
    uint32_t windowWidth = 1 + (rand() % dimensions[1]);
    uint32_t verticalStride = 1 + (rand() % 10);
    uint32_t horizontalStride = 1 + (rand() % 10);
    uint32_t verticalPadding = rand() % windowHeight;
    uint32_t horizontalPadding = rand() % windowWidth;

    NetworkInput networkInput =
        NetworkInput::Builder().network(initialNetwork).name("testInput").dimensions(dimensions).dataType(dataType).build();

    Pooling pooling = Pooling::Builder()
                          .network(initialNetwork)
                          .type(poolingType)
                          .windowHeight(windowHeight)
                          .windowWidth(windowWidth)
                          .verticalStride(verticalStride)
                          .horizontalStride(horizontalStride)
                          .verticalPadding(verticalPadding)
                          .horizontalPadding(horizontalPadding)
                          .featureInput(networkInput.getFeatureOutput().value())
                          .build();
    ASSERT_TRUE(pooling.isInitialized());

    NetworkOutput networkOutput = NetworkOutput::Builder()
                                      .network(initialNetwork)
                                      .name("testOutput")
                                      .inputTensor(pooling.getFeatureOutput().value())
                                      .dataType(dataType)
                                      .build();

    thor_file::TarWriter archiveWriter("testModel");

    json poolingJ = pooling.serialize(archiveWriter, stream);

    // printf("%s\n", poolingJ.dump(4).c_str());

    // Ensure polymorphism is properly wired and that we get the same result when serializing from the base class
    Layer *layer = &pooling;
    json fromLayerJ = layer->serialize(archiveWriter, stream);
    ASSERT_EQ(poolingJ, fromLayerJ);

    json networkInputJ = networkInput.serialize(archiveWriter, stream);
    json networkOutputJ = networkOutput.serialize(archiveWriter, stream);

    ASSERT_EQ(poolingJ["factory"], Layer::Factory::Layer.value());
    ASSERT_EQ(poolingJ["version"], "1.0.0");
    ASSERT_EQ(poolingJ["layer_type"], "pooling");
    ASSERT_EQ(poolingJ.at("window_height").get<uint32_t>(), windowHeight);
    ASSERT_EQ(poolingJ.at("window_width").get<uint32_t>(), windowWidth);
    ASSERT_EQ(poolingJ.at("vertical_stride").get<uint32_t>(), verticalStride);
    ASSERT_EQ(poolingJ.at("horizontal_stride").get<uint32_t>(), horizontalStride);
    ASSERT_EQ(poolingJ.at("vertical_padding").get<uint32_t>(), verticalPadding);
    ASSERT_EQ(poolingJ.at("horizontal_padding").get<uint32_t>(), horizontalPadding);

    const auto &input = poolingJ.at("feature_input");
    ASSERT_TRUE(input.is_object());
    EXPECT_EQ(input.at("data_type").get<string>(), dataTypeString);
    ASSERT_EQ(input.at("dimensions").get<vector<uint64_t>>(), dimensions);
    ASSERT_TRUE(input.at("id").is_number_integer());

    vector<uint64_t> outputDimensions;
    uint32_t outputHeight = Pooling::Builder::computeOutputDimension(dimensions[0], verticalStride, windowHeight, verticalPadding);
    uint32_t outputWidth = Pooling::Builder::computeOutputDimension(dimensions[1], horizontalStride, windowWidth, horizontalPadding);
    // Channels-last: [H, W, C].
    outputDimensions.push_back(outputHeight);
    outputDimensions.push_back(outputWidth);
    outputDimensions.push_back(dimensions[2]);

    const auto &output = poolingJ.at("feature_output");
    ASSERT_TRUE(output.is_object());
    EXPECT_EQ(output.at("data_type").get<string>(), dataTypeString);
    ASSERT_EQ(output.at("dimensions").get<vector<uint64_t>>(), outputDimensions);
    ASSERT_TRUE(output.at("id").is_number_integer());

    ////////////////////////////
    // Deserialize
    ////////////////////////////
    Network newNetwork("newNetwork");

    // Write a dummy file with data into the archive since none of the layers wrote anything into it (no weights)
    ThorImplementation::TensorPlacement cpuPlacement(ThorImplementation::TensorPlacement::MemDevices::CPU);
    ThorImplementation::TensorDescriptor descriptor(ThorImplementation::DataType::UINT8, {4});
    ThorImplementation::Tensor dummyData(cpuPlacement, descriptor);
    archiveWriter.addArchiveFile("dummy", dummyData);

    archiveWriter.createArchive(ThorTest::tempDirectory(), true);
    shared_ptr<thor_file::TarReader> archiveReader = make_shared<thor_file::TarReader>("testModel", ThorTest::tempDirectory());

    Layer::deserialize(archiveReader, networkInputJ, &newNetwork);
    Layer::deserialize(archiveReader, poolingJ, &newNetwork);
    Layer::deserialize(archiveReader, networkOutputJ, &newNetwork);

    uint32_t batchSize = 1 + (rand() % 16);
    vector<Event> initDoneEvents;
    shared_ptr<PlacedNetwork> newPlacedNetwork = newNetwork.place(batchSize, initDoneEvents);
    ASSERT_TRUE(newPlacedNetwork != nullptr);
    for (uint32_t i = 0; i < initDoneEvents.size(); ++i) {
        stream.waitEvent(initDoneEvents[i]);
    }
    initDoneEvents.clear();

    ASSERT_EQ(newPlacedNetwork->getNumStamps(), 1UL);
    ThorImplementation::StampedNetwork stampedNetwork = newPlacedNetwork->getStampedNetwork(0);
    vector<shared_ptr<ThorImplementation::Layer>> otherLayers = stampedNetwork.getOtherLayers();
    ASSERT_EQ(otherLayers.size(), 1U);
    shared_ptr<ThorImplementation::Pooling> stampedPooling = dynamic_pointer_cast<ThorImplementation::Pooling>(otherLayers[0]);
    ASSERT_NE(stampedPooling, nullptr);

    vector<uint64_t> stampedInputDimensions = {batchSize};
    for (uint32_t d = 0; d < numDimensions; ++d)
        stampedInputDimensions.push_back(dimensions[d]);

    vector<uint64_t> stampedOutputDimensions = {batchSize};
    for (uint32_t d = 0; d < numDimensions; ++d)
        stampedOutputDimensions.push_back(outputDimensions[d]);

    vector<shared_ptr<ThorImplementation::NetworkInput>> inputLayers = stampedNetwork.getInputs();
    ASSERT_EQ(inputLayers.size(), 1U);
    shared_ptr<ThorImplementation::NetworkInput> stampedInput = dynamic_pointer_cast<ThorImplementation::NetworkInput>(inputLayers[0]);
    ASSERT_NE(stampedInput, nullptr);
    ASSERT_TRUE(stampedInput->getFeatureOutput().has_value());
    ASSERT_EQ(stampedInput->getFeatureOutput().value().getDimensions(), stampedInputDimensions);

    vector<shared_ptr<ThorImplementation::NetworkOutput>> outputLayers = stampedNetwork.getOutputs();
    ASSERT_EQ(outputLayers.size(), 1U);
    shared_ptr<ThorImplementation::NetworkOutput> stampedOutput = dynamic_pointer_cast<ThorImplementation::NetworkOutput>(outputLayers[0]);
    ASSERT_NE(outputLayers[0], nullptr);
    ASSERT_TRUE(stampedOutput->getFeatureInput().has_value());
    ASSERT_EQ(stampedOutput->getFeatureOutput().value().getDimensions(), stampedOutputDimensions);

    // Ensure that they are all connected
    EXPECT_EQ(stampedInput->getFeatureOutput().value(), stampedPooling->getFeatureInput().value());
    ASSERT_EQ(stampedPooling->getFeatureOutput().value(), stampedOutput->getFeatureInput().value());

    ASSERT_EQ(stampedPooling->getFeatureInput().value().getDataType(), dataType);
    ASSERT_EQ(stampedPooling->getFeatureOutput().value().getDataType(), dataType);

    ASSERT_EQ(stampedPooling->getWindowHeight(), windowHeight);
    ASSERT_EQ(stampedPooling->getWindowWidth(), windowWidth);
    ASSERT_EQ(stampedPooling->getVerticalStride(), verticalStride);
    ASSERT_EQ(stampedPooling->getHorizontalStride(), horizontalStride);
    ASSERT_EQ(stampedPooling->getVerticalPadding(), verticalPadding);
    ASSERT_EQ(stampedPooling->getHorizontalPadding(), horizontalPadding);
    ASSERT_EQ(stampedPooling->getOutputHeight(), stampedOutputDimensions[1]);  // [N, H, W, C]
    ASSERT_EQ(stampedPooling->getOutputWidth(), stampedOutputDimensions[2]);
}

#include <optional>
#include "DeepLearning/Api/Layers/Utility/Flatten.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"

#include "gtest/gtest.h"
#include "test/TestTempDirectory.h"

using namespace Thor;
using namespace std;
using json = nlohmann::json;

TEST(UtilityApiLayers, FlattenBuilds) {
    srand(time(nullptr));

    Network network("testNetwork");

    vector<uint64_t> inputDimensions;
    int numInputDimensions = 2 + rand() % 6;
    for (int i = 0; i < numInputDimensions; ++i)
        inputDimensions.push_back(1 + (rand() % 1000));

    DataType dataType = rand() % 2 ? DataType::FP32 : DataType::FP16;

    Tensor featureInput(dataType, inputDimensions);
    uint32_t numOutputDimensions = (rand() % (numInputDimensions - 1)) + 1;
    Flatten flatten = Flatten::Builder().network(network).featureInput(featureInput).numOutputDimensions(numOutputDimensions).build();

    ASSERT_TRUE(flatten.isInitialized());

    std::optional<Tensor> actualInput = flatten.getFeatureInput();
    ASSERT_TRUE(actualInput.has_value());
    ASSERT_EQ(actualInput.value().getDataType(), dataType);
    ASSERT_EQ(actualInput.value().getDimensions(), inputDimensions);

    std::optional<Tensor> actualOutput = flatten.getFeatureOutput();
    ASSERT_TRUE(actualOutput.has_value());
    ASSERT_EQ(actualOutput.value().getDataType(), dataType);
    vector<uint64_t> outputDimensions = actualOutput.value().getDimensions();
    ASSERT_EQ(outputDimensions.size(), numOutputDimensions);
    uint64_t totalInputElements = 1;
    for (uint32_t i = 0; i < inputDimensions.size(); ++i)
        totalInputElements *= inputDimensions[i];
    uint64_t totalOutputElements = 1;
    for (uint32_t i = 0; i < outputDimensions.size(); ++i)
        totalOutputElements *= outputDimensions[i];
    ASSERT_EQ(totalInputElements, totalOutputElements);

    shared_ptr<Layer> cloneLayer = flatten.clone();
    Flatten *clone = dynamic_cast<Flatten *>(cloneLayer.get());
    assert(clone != nullptr);

    ASSERT_TRUE(clone->isInitialized());

    std::optional<Tensor> cloneInput = clone->getFeatureInput();
    ASSERT_TRUE(cloneInput.has_value());
    ASSERT_EQ(cloneInput.value().getDataType(), dataType);
    ASSERT_EQ(cloneInput.value().getDimensions(), inputDimensions);

    ASSERT_EQ(flatten.getId(), clone->getId());
    ASSERT_GT(flatten.getId(), 1u);

    actualOutput = clone->getFeatureOutput();
    ASSERT_TRUE(actualOutput.has_value());
    ASSERT_EQ(actualOutput.value().getDataType(), dataType);
    outputDimensions = actualOutput.value().getDimensions();
    ASSERT_EQ(outputDimensions.size(), numOutputDimensions);
    totalInputElements = 1;
    for (uint32_t i = 0; i < inputDimensions.size(); ++i)
        totalInputElements *= inputDimensions[i];
    totalOutputElements = 1;
    for (uint32_t i = 0; i < outputDimensions.size(); ++i)
        totalOutputElements *= outputDimensions[i];
    ASSERT_EQ(totalInputElements, totalOutputElements);

    ASSERT_TRUE(flatten == *clone);
    ASSERT_FALSE(flatten != *clone);
    ASSERT_FALSE(flatten > *clone);
    ASSERT_FALSE(flatten < *clone);
}

TEST(UtilityApiLayers, FlattenSerializeDeserialize) {
    srand(time(nullptr));

    Network initialNetwork("initialNetwork");
    Stream stream(0);

    DataType dataType = rand() % 2 ? DataType::FP32 : DataType::FP16;
    string dataTypeString = dataType == DataType::FP32 ? "fp32" : "fp16";

    uint32_t numDimensions = 2 + (rand() % 3);
    uint32_t numFlattenedDimensions = 1 + (rand() % (numDimensions - 1));

    vector<uint64_t> dimensions;
    vector<uint64_t> flattenedDimensions;
    uint64_t flattenedDimensionSize = 1;
    for (uint32_t d = 0; d < numDimensions; ++d) {
        dimensions.push_back(1 + (rand() % 5));
        if ((d + 1) >= numFlattenedDimensions)
            flattenedDimensionSize *= dimensions.back();
        else
            flattenedDimensions.push_back(dimensions.back());
    }
    flattenedDimensions.push_back(flattenedDimensionSize);

    NetworkInput networkInput =
        NetworkInput::Builder().network(initialNetwork).name("testInput").dimensions(dimensions).dataType(dataType).build();

    Flatten flatten = Flatten::Builder()
                          .network(initialNetwork)
                          .featureInput(networkInput.getFeatureOutput().value())
                          .numOutputDimensions(numFlattenedDimensions)
                          .build();
    ASSERT_TRUE(flatten.isInitialized());

    NetworkOutput networkOutput = NetworkOutput::Builder()
                                      .network(initialNetwork)
                                      .name("testOutput")
                                      .inputTensor(flatten.getFeatureOutput().value())
                                      .dataType(dataType)
                                      .build();

    thor_file::TarWriter archiveWriter("testModel");

    json flattenJ = flatten.serialize(archiveWriter, stream);

    // printf("%s\n", flattenJ.dump(4).c_str());

    // Ensure polymorphism is properly wired and that we get the same result when serializing from the base class
    Layer *layer = &flatten;
    json fromLayerJ = layer->serialize(archiveWriter, stream);
    ASSERT_EQ(flattenJ, fromLayerJ);

    json networkInputJ = networkInput.serialize(archiveWriter, stream);
    json networkOutputJ = networkOutput.serialize(archiveWriter, stream);

    ASSERT_EQ(flattenJ["factory"], Layer::Factory::Layer.value());
    ASSERT_EQ(flattenJ["version"], "1.0.0");
    ASSERT_EQ(flattenJ["layer_type"], "flatten");

    const auto &input = flattenJ.at("feature_input");
    ASSERT_TRUE(input.is_object());
    EXPECT_EQ(input.at("data_type").get<string>(), dataTypeString);
    ASSERT_EQ(input.at("dimensions").get<vector<uint64_t>>(), dimensions);
    ASSERT_TRUE(input.at("id").is_number_integer());

    const auto &output = flattenJ.at("feature_output");
    ASSERT_TRUE(output.is_object());
    EXPECT_EQ(output.at("data_type").get<string>(), dataTypeString);
    ASSERT_EQ(output.at("dimensions").get<vector<uint64_t>>(), flattenedDimensions);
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
    Layer::deserialize(archiveReader, flattenJ, &newNetwork);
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
    shared_ptr<ThorImplementation::Flatten> stampedFlatten = dynamic_pointer_cast<ThorImplementation::Flatten>(otherLayers[0]);
    ASSERT_NE(stampedFlatten, nullptr);

    vector<shared_ptr<ThorImplementation::NetworkInput>> inputLayers = stampedNetwork.getInputs();
    ASSERT_EQ(inputLayers.size(), 1U);
    vector<uint64_t> stampedDimensions = {batchSize};
    vector<uint64_t> flattenedStampedDimensions = {batchSize};
    for (uint32_t d = 0; d < numDimensions; ++d)
        stampedDimensions.push_back(dimensions[d]);
    for (uint32_t d = 0; d < flattenedDimensions.size(); ++d)
        flattenedStampedDimensions.push_back(flattenedDimensions[d]);

    shared_ptr<ThorImplementation::NetworkInput> stampedInput = dynamic_pointer_cast<ThorImplementation::NetworkInput>(inputLayers[0]);
    ASSERT_NE(stampedInput, nullptr);
    ASSERT_TRUE(stampedInput->getFeatureOutput().has_value());
    ASSERT_EQ(stampedInput->getFeatureOutput().value().getDimensions(), stampedDimensions);

    vector<shared_ptr<ThorImplementation::NetworkOutput>> outputLayers = stampedNetwork.getOutputs();
    ASSERT_EQ(outputLayers.size(), 1U);
    shared_ptr<ThorImplementation::NetworkOutput> stampedOutput = dynamic_pointer_cast<ThorImplementation::NetworkOutput>(outputLayers[0]);
    ASSERT_NE(outputLayers[0], nullptr);
    ASSERT_EQ(stampedOutput->getFeatureOutput().value().getDimensions(), flattenedStampedDimensions);

    // Ensure that they are all connected
    EXPECT_EQ(stampedInput->getFeatureOutput().value(), stampedFlatten->getFeatureInput().value());
    ASSERT_EQ(stampedFlatten->getFeatureOutput().value(), stampedOutput->getFeatureInput().value());

    ASSERT_EQ(stampedFlatten->getFeatureInput().value().getDataType(), dataType);
    ASSERT_EQ(stampedFlatten->getFeatureOutput().value().getDataType(), dataType);
}

TEST(UtilityApiLayers, RaggedFlattenPreservesPartitionAndFlattensOnlyTrailingValues) {
    Network network("raggedFlatten");
    RaggedTensor input = RaggedTensor::logical(
        Tensor(DataType::FP16, {8, 2, 3, 4}), Tensor(DataType::UINT64, {1}), 8);

    Flatten flatten = Flatten::Builder().network(network).featureInput(input).numOutputDimensions(2).build();

    ASSERT_TRUE(flatten.getUseRagged());
    ASSERT_TRUE(flatten.getRaggedFeatureInput().has_value());
    ASSERT_TRUE(flatten.getRaggedFeatureOutput().has_value());
    const RaggedTensor output = flatten.getRaggedFeatureOutput().value();
    EXPECT_EQ(output.getValuesDimensions(), std::vector<uint64_t>({8, 2, 12}));
    EXPECT_EQ(output.getTrailingDimensions(), std::vector<uint64_t>({2, 12}));
    EXPECT_EQ(output.getOffsets(), input.getOffsets());
    EXPECT_EQ(output.getDescriptorForPlacement(3).getMaxTotalValues(), 24u);
    EXPECT_EQ(output.getMaxValuesPerRow(), 8u);
    EXPECT_EQ(output.getOffsetsDataType(), DataType::UINT64);
    ASSERT_TRUE(flatten.getFeatureOutput().has_value());
    EXPECT_FALSE(flatten.outputTensorDimensionsIncludeBatch(flatten.getFeatureOutput().value()));
    // Logical M is architecture; bytes are physicalized at placement B.
    EXPECT_EQ(flatten.getOutputTensorBytes(3), 3 * output.getValues().getTotalSizeInBytes());

    const json architecture = flatten.architectureJson();
    EXPECT_TRUE(architecture.at("use_ragged").get<bool>());
    EXPECT_EQ(architecture.at("ragged_feature_output").at("offsets").at("id").get<uint64_t>(), input.getOffsets().getId());
}

TEST(UtilityApiLayers, RaggedFlattenRejectsOutputRankNotSmallerThanTrailingRank) {
    Network network("raggedFlattenRejectsRank");
    RaggedTensor input = RaggedTensor::logical(
        Tensor(DataType::FP32, {8, 2, 3}), Tensor(DataType::UINT32, {1}), 8);

    EXPECT_THROW((void)Flatten::Builder().network(network).featureInput(input).numOutputDimensions(2).build(),
                 std::invalid_argument);
}

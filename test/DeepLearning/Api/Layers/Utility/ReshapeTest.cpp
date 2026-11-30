#include <optional>
#include "DeepLearning/Api/Layers/Utility/Reshape.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"

#include "gtest/gtest.h"
#include "test/TestTempDirectory.h"

using namespace Thor;
using namespace std;
using json = nlohmann::json;

TEST(UtilityApiLayers, ReshapeBuilds) {
    srand(time(nullptr));

    Network network("testNetwork");

    vector<uint64_t> inputDimensions = {2, 6, 4, 1};
    vector<uint64_t> outputDimensions = {8, 1, 6};

    DataType dataType = rand() % 2 ? DataType::FP32 : DataType::FP16;

    Tensor featureInput(dataType, inputDimensions);
    Reshape reshape = Reshape::Builder().network(network).featureInput(featureInput).newDimensions(outputDimensions).build();

    ASSERT_TRUE(reshape.isInitialized());

    std::optional<Tensor> actualInput = reshape.getFeatureInput();
    ASSERT_TRUE(actualInput.has_value());
    ASSERT_EQ(actualInput.value().getDataType(), dataType);
    ASSERT_EQ(actualInput.value().getDimensions(), inputDimensions);

    std::optional<Tensor> actualOutput = reshape.getFeatureOutput();
    ASSERT_TRUE(actualOutput.has_value());
    ASSERT_EQ(actualOutput.value().getDataType(), dataType);
    ASSERT_EQ(outputDimensions, actualOutput.value().getDimensions());

    shared_ptr<Layer> cloneLayer = reshape.clone();
    Reshape *clone = dynamic_cast<Reshape *>(cloneLayer.get());
    assert(clone != nullptr);

    ASSERT_TRUE(clone->isInitialized());

    std::optional<Tensor> cloneInput = clone->getFeatureInput();
    ASSERT_TRUE(cloneInput.has_value());
    ASSERT_EQ(cloneInput.value().getDataType(), dataType);
    ASSERT_EQ(cloneInput.value().getDimensions(), inputDimensions);

    ASSERT_EQ(reshape.getId(), clone->getId());
    ASSERT_GT(reshape.getId(), 1u);

    actualOutput = clone->getFeatureOutput();
    ASSERT_TRUE(actualOutput.has_value());
    ASSERT_EQ(actualOutput.value().getDataType(), dataType);
    ASSERT_EQ(outputDimensions, actualOutput.value().getDimensions());

    ASSERT_TRUE(reshape == *clone);
    ASSERT_FALSE(reshape != *clone);
    ASSERT_FALSE(reshape > *clone);
    ASSERT_FALSE(reshape < *clone);
}

TEST(UtilityApiLayers, ReshapeSerializeDeserialize) {
    srand(time(nullptr));

    Network initialNetwork("initialNetwork");
    Stream stream(0);

    DataType dataType = rand() % 2 ? DataType::FP32 : DataType::FP16;
    string dataTypeString = dataType == DataType::FP32 ? "fp32" : "fp16";

    uint32_t numDimensions = 2 + (rand() % 3);
    uint32_t numReshapedDimensions = 1 + (rand() % (numDimensions - 1));

    vector<uint64_t> dimensions;
    vector<uint64_t> reshapedDimensions;
    uint64_t reshapedDimensionSize = 1;
    for (uint32_t d = 0; d < numDimensions; ++d) {
        dimensions.push_back(1 + (rand() % 5));
        if ((d + 1) >= numReshapedDimensions)
            reshapedDimensionSize *= dimensions.back();
        else
            reshapedDimensions.push_back(dimensions.back());
    }
    reshapedDimensions.push_back(reshapedDimensionSize);

    NetworkInput networkInput =
        NetworkInput::Builder().network(initialNetwork).name("testInput").dimensions(dimensions).dataType(dataType).build();

    Reshape reshape = Reshape::Builder()
                          .network(initialNetwork)
                          .featureInput(networkInput.getFeatureOutput().value())
                          .newDimensions(reshapedDimensions)
                          .build();
    ASSERT_TRUE(reshape.isInitialized());

    NetworkOutput networkOutput = NetworkOutput::Builder()
                                      .network(initialNetwork)
                                      .name("testOutput")
                                      .inputTensor(reshape.getFeatureOutput().value())
                                      .dataType(dataType)
                                      .build();

    thor_file::TarWriter archiveWriter("testModel");

    json reshapeJ = reshape.serialize(archiveWriter, stream);

    // printf("%s\n", reshapeJ.dump(4).c_str());

    // Ensure polymorphism is properly wired and that we get the same result when serializing from the base class
    Layer *layer = &reshape;
    json fromLayerJ = layer->serialize(archiveWriter, stream);
    ASSERT_EQ(reshapeJ, fromLayerJ);

    json networkInputJ = networkInput.serialize(archiveWriter, stream);
    json networkOutputJ = networkOutput.serialize(archiveWriter, stream);

    ASSERT_EQ(reshapeJ["factory"], Layer::Factory::Layer.value());
    ASSERT_EQ(reshapeJ["version"], "1.0.0");
    ASSERT_EQ(reshapeJ["layer_type"], "reshape");

    const auto &input = reshapeJ.at("feature_input");
    ASSERT_TRUE(input.is_object());
    EXPECT_EQ(input.at("data_type").get<string>(), dataTypeString);
    ASSERT_EQ(input.at("dimensions").get<vector<uint64_t>>(), dimensions);
    ASSERT_TRUE(input.at("id").is_number_integer());

    const auto &output = reshapeJ.at("feature_output");
    ASSERT_TRUE(output.is_object());
    EXPECT_EQ(output.at("data_type").get<string>(), dataTypeString);
    ASSERT_EQ(output.at("dimensions").get<vector<uint64_t>>(), reshapedDimensions);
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
    Layer::deserialize(archiveReader, reshapeJ, &newNetwork);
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
    shared_ptr<ThorImplementation::Reshape> stampedReshape = dynamic_pointer_cast<ThorImplementation::Reshape>(otherLayers[0]);
    ASSERT_NE(stampedReshape, nullptr);

    vector<shared_ptr<ThorImplementation::NetworkInput>> inputLayers = stampedNetwork.getInputs();
    ASSERT_EQ(inputLayers.size(), 1U);
    vector<uint64_t> stampedDimensions = {batchSize};
    vector<uint64_t> reshapedStampedDimensions = {batchSize};
    for (uint32_t d = 0; d < numDimensions; ++d)
        stampedDimensions.push_back(dimensions[d]);
    for (uint32_t d = 0; d < reshapedDimensions.size(); ++d)
        reshapedStampedDimensions.push_back(reshapedDimensions[d]);

    shared_ptr<ThorImplementation::NetworkInput> stampedInput = dynamic_pointer_cast<ThorImplementation::NetworkInput>(inputLayers[0]);
    ASSERT_NE(stampedInput, nullptr);
    ASSERT_TRUE(stampedInput->getFeatureOutput().has_value());
    ASSERT_EQ(stampedInput->getFeatureOutput().value().getDimensions(), stampedDimensions);

    vector<shared_ptr<ThorImplementation::NetworkOutput>> outputLayers = stampedNetwork.getOutputs();
    ASSERT_EQ(outputLayers.size(), 1U);
    shared_ptr<ThorImplementation::NetworkOutput> stampedOutput = dynamic_pointer_cast<ThorImplementation::NetworkOutput>(outputLayers[0]);
    ASSERT_NE(outputLayers[0], nullptr);
    ASSERT_EQ(stampedOutput->getFeatureOutput().value().getDimensions(), reshapedStampedDimensions);

    // Ensure that they are all connected
    EXPECT_EQ(stampedInput->getFeatureOutput().value(), stampedReshape->getFeatureInput().value());
    ASSERT_EQ(stampedReshape->getFeatureOutput().value(), stampedOutput->getFeatureInput().value());

    ASSERT_EQ(stampedReshape->getFeatureInput().value().getDataType(), dataType);
    ASSERT_EQ(stampedReshape->getFeatureOutput().value().getDataType(), dataType);
}

TEST(UtilityApiLayers, RaggedReshapePreservesPartitionAndReshapesOnlyTrailingValues) {
    Network network("raggedReshape");
    RaggedTensor input = RaggedTensor::logical(
        Tensor(DataType::FP32, {8, 2, 3, 4}), Tensor(DataType::UINT64, {1}), 8);

    Reshape reshape = Reshape::Builder().network(network).featureInput(input).newDimensions({4, 6}).build();

    ASSERT_TRUE(reshape.getUseRagged());
    ASSERT_TRUE(reshape.getRaggedFeatureInput().has_value());
    ASSERT_TRUE(reshape.getRaggedFeatureOutput().has_value());
    const RaggedTensor output = reshape.getRaggedFeatureOutput().value();
    EXPECT_EQ(output.getValuesDimensions(), std::vector<uint64_t>({8, 4, 6}));
    EXPECT_EQ(output.getTrailingDimensions(), std::vector<uint64_t>({4, 6}));
    EXPECT_EQ(output.getOffsets(), input.getOffsets());
    EXPECT_EQ(output.getDescriptorForPlacement(3).getMaxTotalValues(), 24u);
    EXPECT_EQ(output.getMaxValuesPerRow(), 8u);
    EXPECT_EQ(output.getOffsetsDataType(), DataType::UINT64);
    ASSERT_TRUE(reshape.getFeatureOutput().has_value());
    EXPECT_FALSE(reshape.outputTensorDimensionsIncludeBatch(reshape.getFeatureOutput().value()));

    const json architecture = reshape.architectureJson();
    EXPECT_TRUE(architecture.at("use_ragged").get<bool>());
    EXPECT_EQ(architecture.at("ragged_feature_output").at("offsets").at("id").get<uint64_t>(), input.getOffsets().getId());
}

TEST(UtilityApiLayers, RaggedReshapeRejectsChangingElementsPerPackedValue) {
    Network network("raggedReshapeRejectsChangingWidth");
    RaggedTensor input = RaggedTensor::logical(
        Tensor(DataType::FP32, {8, 2, 3, 4}), Tensor(DataType::UINT32, {1}), 8);

    EXPECT_THROW((void)Reshape::Builder().network(network).featureInput(input).newDimensions({4, 5}).build(),
                 std::invalid_argument);
}

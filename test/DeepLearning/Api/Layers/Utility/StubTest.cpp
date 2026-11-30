#include <optional>
#include "DeepLearning/Api/Layers/Utility/Stub.h"
#include "DeepLearning/Api/Layers/Utility/TypeConverter.h"
#include "DeepLearning/Implementation/Layers/Utility/Stub.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"

#include "gtest/gtest.h"
#include "test/TestTempDirectory.h"

using namespace Thor;
using namespace std;
using json = nlohmann::json;

TEST(UtilityApiLayers, StubBuilds) {
    srand(time(nullptr));

    Network network("testNetwork");

    vector<uint64_t> dimensions;
    int numDimensions = 1 + rand() % 6;
    for (int i = 0; i < numDimensions; ++i)
        dimensions.push_back(1 + (rand() % 1000));

    DataType dataType = rand() % 2 ? DataType::FP32 : DataType::FP16;

    Tensor featureInput(dataType, dimensions);
    Stub stub = Stub::Builder().network(network).inputTensor(featureInput).build();

    ASSERT_TRUE(stub.isInitialized());

    std::optional<Tensor> actualInput = stub.getFeatureInput();
    ASSERT_TRUE(actualInput.has_value());
    ASSERT_EQ(actualInput.value().getDataType(), dataType);
    ASSERT_EQ(actualInput.value().getDimensions(), dimensions);

    shared_ptr<Layer> cloneLayer = stub.clone();
    Stub *clone = dynamic_cast<Stub *>(cloneLayer.get());
    assert(clone != nullptr);

    ASSERT_TRUE(clone->isInitialized());

    std::optional<Tensor> cloneInput = clone->getFeatureInput();
    ASSERT_TRUE(cloneInput.has_value());
    ASSERT_EQ(cloneInput.value().getDataType(), dataType);
    ASSERT_EQ(cloneInput.value().getDimensions(), dimensions);

    ASSERT_EQ(stub.getId(), clone->getId());
    ASSERT_GT(stub.getId(), 1u);

    ASSERT_TRUE(stub == *clone);
    ASSERT_FALSE(stub != *clone);
    ASSERT_FALSE(stub > *clone);
    ASSERT_FALSE(stub < *clone);
}

TEST(UtilityApiLayers, StubSerializeDeserialize) {
    srand(time(nullptr));

    Network initialNetwork("initialNetwork");
    Stream stream(0);

    DataType dataType = rand() % 2 ? DataType::FP32 : DataType::FP16;
    string dataTypeString = dataType == DataType::FP32 ? "fp32" : "fp16";

    uint32_t numDimensions = 1 + (rand() % 4);

    vector<uint64_t> dimensions;
    for (uint32_t d = 0; d < numDimensions; ++d) {
        dimensions.push_back(1 + (rand() % 5));
    }

    NetworkInput networkInput =
        NetworkInput::Builder().network(initialNetwork).name("testInput").dimensions(dimensions).dataType(dataType).build();

    Stub stub = Stub::Builder().network(initialNetwork).inputTensor(networkInput.getFeatureOutput().value()).build();
    ASSERT_TRUE(stub.isInitialized());

    thor_file::TarWriter archiveWriter("testModel");

    json stubJ = stub.serialize(archiveWriter, stream);

    // printf("%s\n", stubJ.dump(4).c_str());

    // Ensure polymorphism is properly wired and that we get the same result when serializing from the base class
    Layer *layer = &stub;
    json fromLayerJ = layer->serialize(archiveWriter, stream);
    ASSERT_EQ(stubJ, fromLayerJ);

    json networkInputJ = networkInput.serialize(archiveWriter, stream);

    ASSERT_EQ(stubJ["factory"], Layer::Factory::Layer.value());
    ASSERT_EQ(stubJ["version"], "1.0.0");
    ASSERT_EQ(stubJ["layer_type"], "stub");

    const auto &input = stubJ.at("input_tensor");
    ASSERT_TRUE(input.is_object());
    EXPECT_EQ(input.at("data_type").get<string>(), dataTypeString);
    ASSERT_EQ(input.at("dimensions").get<vector<uint64_t>>(), dimensions);
    ASSERT_TRUE(input.at("id").is_number_integer());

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
    Layer::deserialize(archiveReader, stubJ, &newNetwork);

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
    shared_ptr<ThorImplementation::Stub> physicalStub =
        dynamic_pointer_cast<ThorImplementation::Stub>(otherLayers.front());
    ASSERT_NE(physicalStub, nullptr);
    ASSERT_TRUE(physicalStub->getFeatureInput().has_value());
    ASSERT_FALSE(physicalStub->getFeatureOutput().has_value());
    ASSERT_FALSE(physicalStub->getErrorOutput().has_value());

    vector<shared_ptr<ThorImplementation::NetworkInput>> inputLayers = stampedNetwork.getInputs();
    ASSERT_EQ(inputLayers.size(), 1U);
    vector<uint64_t> stampedDimensions = {batchSize};
    for (uint32_t d = 0; d < numDimensions; ++d)
        stampedDimensions.push_back(dimensions[d]);

    vector<shared_ptr<ThorImplementation::NetworkOutput>> outputLayers = stampedNetwork.getOutputs();
    ASSERT_EQ(outputLayers.size(), 0U);

    shared_ptr<ThorImplementation::NetworkInput> stampedInput = dynamic_pointer_cast<ThorImplementation::NetworkInput>(inputLayers[0]);
    ASSERT_NE(stampedInput, nullptr);
    ASSERT_TRUE(stampedInput->getFeatureOutput().has_value());
}


TEST(UtilityApiLayers, StubExecutesAsPhysicalSinkAfterComputeLayer) {
    constexpr uint32_t batchSize = 4;
    constexpr uint64_t numFeatures = 5;

    Network network("stubExecutionNetwork");
    NetworkInput networkInput =
        NetworkInput::Builder().network(network).name("input").dimensions({numFeatures}).dataType(DataType::FP32).build();
    TypeConverter typeConverter = TypeConverter::Builder()
                                      .network(network)
                                      .featureInput(networkInput.getFeatureOutput().value())
                                      .newDataType(DataType::FP16)
                                      .build();
    Stub stub = Stub::Builder().network(network).inputTensor(typeConverter.getFeatureOutput().value()).build();

    vector<Event> initDoneEvents;
    shared_ptr<PlacedNetwork> placedNetwork = network.place(batchSize, initDoneEvents, true);
    ASSERT_NE(placedNetwork, nullptr);
    for (Event &event : initDoneEvents) {
        event.synchronize();
    }

    ThorImplementation::StampedNetwork &stampedNetwork = placedNetwork->getStampedNetwork(0);
    shared_ptr<ThorImplementation::NetworkInput> physicalInput =
        dynamic_pointer_cast<ThorImplementation::NetworkInput>(stampedNetwork.getPhysicalLayerFromApiLayer(networkInput.getId()));
    shared_ptr<ThorImplementation::Layer> physicalTypeConverter =
        stampedNetwork.getPhysicalLayerFromApiLayer(typeConverter.getId());
    shared_ptr<ThorImplementation::Stub> physicalStub =
        dynamic_pointer_cast<ThorImplementation::Stub>(stampedNetwork.getPhysicalLayerFromApiLayer(stub.getId()));

    ASSERT_NE(physicalInput, nullptr);
    ASSERT_NE(physicalTypeConverter, nullptr);
    ASSERT_NE(physicalStub, nullptr);

    // Stub is a real terminal physical consumer.  That connection forces the
    // compute layer immediately upstream to own a valid feature-output tensor,
    // while Stub itself deliberately exposes no output and no backward path.
    ASSERT_TRUE(physicalTypeConverter->getFeatureOutput().has_value());
    ASSERT_TRUE(physicalStub->getFeatureInput().has_value());
    ASSERT_FALSE(physicalStub->getFeatureOutput().has_value());
    ASSERT_FALSE(physicalStub->getErrorOutput().has_value());

    ThorImplementation::TensorPlacement cpuPlacement(ThorImplementation::TensorPlacement::MemDevices::CPU);
    ThorImplementation::TensorDescriptor inputDescriptor(ThorImplementation::DataType::FP32, {batchSize, numFeatures});
    ThorImplementation::Tensor inputHost(cpuPlacement, inputDescriptor);
    float *inputValues = static_cast<float *>(inputHost.getMemPtr());
    for (uint64_t i = 0; i < batchSize * numFeatures; ++i) {
        inputValues[i] = static_cast<float>(i) * 0.125f - 0.75f;
    }

    // Before Stub had a physical sink, this path left the compute layer's
    // featureOutput empty and execution could fail when its infer() required an
    // output tensor.  Execute the complete chain and wait for the sink stream.
    physicalInput->forward(inputHost, false, batchSize);
    vector<Event> completionEvents = physicalStub->getSynchronizeEvents();
    ASSERT_FALSE(completionEvents.empty());
    for (Event &event : completionEvents) {
        event.synchronize();
    }
}

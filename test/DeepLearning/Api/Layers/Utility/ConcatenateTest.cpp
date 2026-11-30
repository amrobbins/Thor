#include "DeepLearning/Api/Layers/Utility/Concatenate.h"
#include "DeepLearning/Api/Layers/Learning/FullyConnected.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/Slice.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"

#include "gtest/gtest.h"

#include <stdio.h>
#include <memory>
#include "test/TestTempDirectory.h"

using namespace Thor;
using namespace std;
using json = nlohmann::json;

TEST(UtilityApiLayers, ConcatenateBuilds) {
    srand(time(nullptr));

    Network network("testNetwork");

    uint32_t numDimensions = 1 + (rand() % 4);
    uint32_t concatenationAxis = rand() % numDimensions;
    uint32_t concatenationAxisSize = 1 + (rand() % 50);
    vector<uint64_t> concatenatedDimensions(numDimensions, 0U);
    uint32_t numTensors = 2 + (rand() % 4);

    DataType dataType = rand() % 2 ? DataType::FP32 : DataType::FP16;

    vector<uint64_t> fixedDimensionSize;
    for (uint32_t d = 0; d < numDimensions; ++d) {
        fixedDimensionSize.push_back(1 + (rand() % 5));
    }
    concatenatedDimensions = fixedDimensionSize;
    concatenatedDimensions[concatenationAxis] = 0;

    vector<vector<uint64_t>> tensorDimensions;
    for (uint32_t t = 0; t < numTensors; ++t) {
        tensorDimensions.emplace_back();
        for (uint32_t d = 0; d < numDimensions; ++d) {
            uint64_t size;
            if (d == concatenationAxis) {
                size = 1 + (rand() % 5);
                concatenatedDimensions[concatenationAxis] += size;
            } else {
                size = fixedDimensionSize[d];
            }
            tensorDimensions[t].push_back(size);
        }
    }

    vector<Tensor> tensors;
    for (uint32_t t = 0; t < numTensors; ++t) {
        tensors.push_back(Tensor(dataType, tensorDimensions[t]));
    }

    Concatenate::Builder concatenateBuilder = Concatenate::Builder().network(network).concatenationAxis(concatenationAxis);
    for (uint32_t t = 0; t < numTensors; ++t) {
        concatenateBuilder.featureInput(tensors[t]);
    }
    Concatenate concatenate = concatenateBuilder.build();

    ASSERT_TRUE(concatenate.isInitialized());

    vector<Tensor> actualInputs = concatenate.getFeatureInputs();
    ASSERT_EQ(actualInputs.size(), numTensors);
    for (uint32_t t = 0; t < numTensors; ++t) {
        ASSERT_EQ(actualInputs[t].getDataType(), dataType);
        ASSERT_EQ(actualInputs[t].getDimensions(), tensorDimensions[t]);
    }

    vector<Tensor> actualOutputs = concatenate.getFeatureOutputs();
    ASSERT_EQ(actualOutputs.size(), 1U);
    ASSERT_EQ(actualOutputs[0].getDataType(), dataType);
    vector<uint64_t> outputDimensions = actualOutputs[0].getDimensions();
    ASSERT_EQ(outputDimensions.size(), numDimensions);
    ASSERT_EQ(actualOutputs[0].getDimensions(), concatenatedDimensions);

    shared_ptr<Layer> cloneLayer = concatenate.clone();
    Concatenate *clone = dynamic_cast<Concatenate *>(cloneLayer.get());
    assert(clone != nullptr);

    ASSERT_TRUE(clone->isInitialized());

    vector<Tensor> cloneInputs = clone->getFeatureInputs();
    ASSERT_EQ(cloneInputs.size(), numTensors);
    for (uint32_t t = 0; t < numTensors; ++t) {
        ASSERT_EQ(cloneInputs[t].getDataType(), dataType);
        ASSERT_EQ(cloneInputs[t].getDimensions(), tensorDimensions[t]);
    }

    ASSERT_EQ(concatenate.getId(), clone->getId());
    ASSERT_GT(concatenate.getId(), 1u);

    vector<Tensor> cloneOutputs = clone->getFeatureOutputs();
    ASSERT_EQ(cloneOutputs.size(), 1U);
    ASSERT_EQ(cloneOutputs[0].getDataType(), dataType);
    outputDimensions.clear();
    outputDimensions = cloneOutputs[0].getDimensions();
    ASSERT_EQ(outputDimensions.size(), numDimensions);
    ASSERT_EQ(cloneOutputs[0].getDimensions(), concatenatedDimensions);

    ASSERT_TRUE(concatenate == *clone);
    ASSERT_FALSE(concatenate != *clone);
    ASSERT_FALSE(concatenate > *clone);
    ASSERT_FALSE(concatenate < *clone);
}

TEST(UtilityApiLayers, ConcatenateConnectionTypesPreserveBuilderInputOrder) {
    Network network("concatenate_connection_types");
    Tensor first(DataType::FP32, {3, 2});
    Tensor second(DataType::FP32, {3, 1});
    Tensor third(DataType::FP32, {3, 4});

    Concatenate concatenate = Concatenate::Builder()
                                  .network(network)
                                  .featureInput(first)
                                  .featureInput(second)
                                  .featureInput(third)
                                  .concatenationAxis(1)
                                  .build();

    EXPECT_EQ(concatenate.getConnectionType(first), 0);
    EXPECT_EQ(concatenate.getConnectionType(second), 1);
    EXPECT_EQ(concatenate.getConnectionType(third), 2);
    EXPECT_EQ(concatenate.getConnectionType(concatenate.getFeatureOutput().value()), 0);
}

TEST(UtilityApiLayers, ConcatenateOfDifferentDataTypesTakesARequiredOutputType) {
    Network network("concatenate_output_type");
    NetworkInput wide = NetworkInput::Builder().network(network).name("wide").dimensions({3, 2}).dataType(DataType::FP32).build();
    NetworkInput narrow = NetworkInput::Builder().network(network).name("narrow").dimensions({3, 5}).dataType(DataType::FP8_E5M2).build();
    NetworkInput counts = NetworkInput::Builder().network(network).name("counts").dimensions({3, 1}).dataType(DataType::INT32).build();

    try {
        (void)Concatenate::Builder()
            .network(network)
            .featureInput(wide.getFeatureOutput().value())
            .featureInput(narrow.getFeatureOutput().value())
            .concatenationAxis(1)
            .build();
        FAIL() << "Expected Concatenate to require an output data type.";
    } catch (const std::logic_error &error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("different data types"), std::string::npos);
        EXPECT_NE(message.find("input[1]=fp8_e5m2"), std::string::npos) << message;
        EXPECT_NE(message.find("outputDataType"), std::string::npos);
    }

    Concatenate concatenate = Concatenate::Builder()
                                  .network(network)
                                  .featureInput(wide.getFeatureOutput().value())
                                  .featureInput(narrow.getFeatureOutput().value())
                                  .featureInput(counts.getFeatureOutput().value())
                                  .concatenationAxis(1)
                                  .outputDataType(DataType::BF16)
                                  .build();
    ASSERT_EQ(concatenate.getFeatureOutputs().size(), 1U);
    EXPECT_EQ(concatenate.getFeatureOutputs()[0].getDataType(), DataType::BF16);
    EXPECT_EQ(concatenate.getFeatureOutputs()[0].getDimensions(), (vector<uint64_t>{3, 8}));
    const json j = concatenate.architectureJson();
    EXPECT_EQ(j.at("outputs").at(0).at("data_type").get<DataType>(), DataType::BF16);
    EXPECT_EQ(j.at("inputs").at(1).at("data_type").get<DataType>(), DataType::FP8_E5M2);

    // One input type: the output keeps it unless another is set.
    {
        Network defaults("concatenate_output_type_defaults");
        Tensor first(DataType::FP16, {4});
        Tensor second(DataType::FP16, {2});
        EXPECT_EQ(Concatenate::Builder().network(defaults).featureInput(first).featureInput(second).concatenationAxis(0)
                      .build().getFeatureOutputs()[0].getDataType(),
                  DataType::FP16);
        Tensor third(DataType::FP16, {4});
        Tensor fourth(DataType::FP16, {2});
        EXPECT_EQ(Concatenate::Builder().network(defaults).featureInput(third).featureInput(fourth).concatenationAxis(0)
                      .outputDataType(DataType::FP32).build().getFeatureOutputs()[0].getDataType(),
                  DataType::FP32);
    }

    NetworkOutput output = NetworkOutput::Builder()
                               .network(network)
                               .name("output")
                               .inputTensor(concatenate.getFeatureOutputs()[0])
                               .dataType(DataType::BF16)
                               .build();
    (void)output;

    // Placed, the stamped layer converts each input to the output's type.
    Stream stream(0);
    vector<Event> initDoneEvents;
    shared_ptr<PlacedNetwork> placed = network.place(4, initDoneEvents);
    ASSERT_NE(placed, nullptr);
    for (Event &event : initDoneEvents) stream.waitEvent(event);
    ThorImplementation::StampedNetwork stamped = placed->getStampedNetwork(0);
    shared_ptr<ThorImplementation::Concatenate> physical;
    for (const auto &layer : stamped.getOtherLayers()) {
        if (auto candidate = dynamic_pointer_cast<ThorImplementation::Concatenate>(layer)) physical = candidate;
    }
    ASSERT_NE(physical, nullptr);
    ASSERT_TRUE(physical->getFeatureOutputs()[0].has_value());
    EXPECT_EQ(physical->getFeatureOutputs()[0].value().getDescriptor().getDataType(), DataType::BF16);
    EXPECT_EQ(physical->getFeatureOutputs()[0].value().getDimensions(), (vector<uint64_t>{4, 3, 8}));
    EXPECT_EQ(physical->getFeatureInputs()[2].value().getDescriptor().getDataType(), DataType::INT32);
    stream.synchronize();
}

TEST(UtilityApiLayers, ConcatenateSerializeDeserialize) {
    srand(time(nullptr));

    Network initialNetwork("initialNetwork");
    Stream stream(0);

    uint32_t numDimensions = 1 + (rand() % 4);
    uint32_t concatenationAxis = rand() % numDimensions;
    vector<uint64_t> concatenatedDimensions(numDimensions, 0U);
    uint64_t numTensors = 2 + (rand() % 4);

    DataType dataType = rand() % 2 ? DataType::FP32 : DataType::FP16;
    string dataTypeString = dataType == DataType::FP32 ? "fp32" : "fp16";

    vector<uint64_t> fixedDimensionSize;
    for (uint32_t d = 0; d < numDimensions; ++d) {
        fixedDimensionSize.push_back(1 + (rand() % 5));
    }
    concatenatedDimensions = fixedDimensionSize;
    concatenatedDimensions[concatenationAxis] = 0;

    vector<vector<uint64_t>> tensorDimensions;
    for (uint32_t t = 0; t < numTensors; ++t) {
        tensorDimensions.emplace_back();
        for (uint32_t d = 0; d < numDimensions; ++d) {
            uint64_t size;
            if (d == concatenationAxis) {
                size = 1 + (rand() % 5);
                concatenatedDimensions[concatenationAxis] += size;
            } else {
                size = fixedDimensionSize[d];
            }
            tensorDimensions[t].push_back(size);
        }
    }

    vector<NetworkInput> networkInputs;
    for (uint32_t t = 0; t < numTensors; ++t) {
        NetworkInput networkInput = NetworkInput::Builder()
                                        .network(initialNetwork)
                                        .name("testInput" + t)
                                        .dimensions(tensorDimensions[t])
                                        .dataType(dataType)
                                        .build();
        networkInputs.push_back(networkInput);
    }

    Concatenate::Builder concatenateBuilder = Concatenate::Builder().network(initialNetwork).concatenationAxis(concatenationAxis);
    for (uint32_t t = 0; t < numTensors; ++t) {
        concatenateBuilder.featureInput(networkInputs[t].getFeatureOutput().value());
    }
    Concatenate concatenate = concatenateBuilder.build();
    ASSERT_TRUE(concatenate.isInitialized());

    NetworkOutput networkOutput = NetworkOutput::Builder()
                                      .network(initialNetwork)
                                      .name("testOutput")
                                      .inputTensor(concatenate.getFeatureOutputs()[0])
                                      .dataType(dataType)
                                      .build();

    thor_file::TarWriter archiveWriter("testModel");

    json concatenateJ = concatenate.serialize(archiveWriter, stream);

    // Ensure polymorphism is properly wired and that we get the same result when serializing from the base class
    Layer *layer = &concatenate;
    json fromLayerJ = layer->serialize(archiveWriter, stream);
    ASSERT_EQ(concatenateJ, fromLayerJ);

    vector<json> networkInputJs;
    for (uint32_t t = 0; t < numTensors; ++t) {
        json networkInputJ = networkInputs[t].serialize(archiveWriter, stream);
        networkInputJs.push_back(networkInputJ);
    }
    json networkOutputJ = networkOutput.serialize(archiveWriter, stream);

    ASSERT_EQ(concatenateJ["factory"], Layer::Factory::Layer.value());
    ASSERT_EQ(concatenateJ["version"], "1.0.0");
    ASSERT_EQ(concatenateJ["layer_type"], "concatenate");

    ASSERT_EQ(concatenateJ["concatenation_axis"], concatenationAxis);
    EXPECT_TRUE(concatenateJ.contains("inputs"));
    EXPECT_TRUE(concatenateJ.contains("outputs"));
    ASSERT_TRUE(concatenateJ.at("inputs").is_array());
    ASSERT_TRUE(concatenateJ.at("outputs").is_array());

    // printf("%s\n", concatenateJ.dump(4).c_str());

    const auto &inputs = concatenateJ.at("inputs");
    ASSERT_EQ(inputs.size(), numTensors);
    for (uint32_t t = 0; t < numTensors; ++t) {
        const auto &input = inputs.at(t);
        ASSERT_TRUE(input.is_object());
        ASSERT_TRUE(input.at("data_type").is_string());
        EXPECT_EQ(input.at("data_type").get<string>(), dataTypeString);
        ASSERT_TRUE(input.at("id").is_number_integer());

        ASSERT_TRUE(input.at("dimensions").is_array());
        ASSERT_EQ(input.at("dimensions").size(), numDimensions);
        EXPECT_EQ(input.at("dimensions").get<vector<uint64_t>>(), tensorDimensions[t]);
    }

    const auto &outputs = concatenateJ.at("outputs");
    ASSERT_EQ(outputs.size(), 1U) << "Expect exactly one output";
    const auto &out0 = outputs.at(0);
    ASSERT_TRUE(out0.is_object());
    ASSERT_TRUE(out0.at("data_type").is_string());
    EXPECT_EQ(out0.at("data_type").get<string>(), dataTypeString);
    ASSERT_TRUE(out0.at("id").is_number_integer());

    ASSERT_TRUE(out0.at("dimensions").is_array());
    ASSERT_EQ(out0.at("dimensions").size(), numDimensions);
    EXPECT_TRUE(out0.at("dimensions").at(0).is_number_integer());
    EXPECT_EQ(out0.at("dimensions").get<vector<uint64_t>>(), concatenatedDimensions);

    ////////////////////////////
    // Deserialize
    ////////////////////////////
    Network newNetwork("newNetwork");

    for (uint32_t t = 0; t < numTensors; ++t)
        NetworkInput::deserialize(networkInputJs[t], &newNetwork);

    // Write a dummy file with data into the archive since none of the layers wrote anything into it (no weights)
    ThorImplementation::TensorPlacement cpuPlacement(ThorImplementation::TensorPlacement::MemDevices::CPU);
    ThorImplementation::TensorDescriptor descriptor(ThorImplementation::DataType::UINT8, {4});
    ThorImplementation::Tensor dummyData(cpuPlacement, descriptor);
    archiveWriter.addArchiveFile("dummy", dummyData);
    archiveWriter.createArchive(ThorTest::tempDirectory(), true);
    shared_ptr<thor_file::TarReader> archiveReader = make_shared<thor_file::TarReader>("testModel", ThorTest::tempDirectory());

    Layer::deserialize(archiveReader, concatenateJ, &newNetwork);
    NetworkOutput::deserialize(networkOutputJ, &newNetwork);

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
    shared_ptr<ThorImplementation::Concatenate> stampedConcatenate = dynamic_pointer_cast<ThorImplementation::Concatenate>(otherLayers[0]);
    ASSERT_NE(stampedConcatenate, nullptr);

    vector<shared_ptr<ThorImplementation::NetworkInput>> inputLayers = stampedNetwork.getInputs();
    ASSERT_EQ(inputLayers.size(), numTensors);
    for (uint32_t t = 0; t < numTensors; ++t) {
        vector<uint64_t> stampedDimensions = {batchSize};
        for (uint32_t d = 0; d < numDimensions; ++d)
            stampedDimensions.push_back(tensorDimensions[t][d]);

        shared_ptr<ThorImplementation::NetworkInput> stampedInput = dynamic_pointer_cast<ThorImplementation::NetworkInput>(inputLayers[t]);
        ASSERT_NE(stampedInput, nullptr);
        ASSERT_TRUE(stampedInput->getFeatureOutput().has_value());
        ASSERT_EQ(stampedInput->getFeatureOutput().value().getDimensions(), stampedDimensions);
    }

    vector<shared_ptr<ThorImplementation::NetworkOutput>> outputLayers = stampedNetwork.getOutputs();
    ASSERT_EQ(outputLayers.size(), 1U);
    shared_ptr<ThorImplementation::NetworkOutput> stampedOutput = dynamic_pointer_cast<ThorImplementation::NetworkOutput>(outputLayers[0]);
    ASSERT_NE(outputLayers[0], nullptr);
    vector<uint64_t> stampedDimensions = {batchSize};
    for (uint32_t d = 0; d < numDimensions; ++d) {
        stampedDimensions.push_back(concatenatedDimensions[d]);
    }
    ASSERT_EQ(stampedOutput->getFeatureOutput().value().getDimensions(), stampedDimensions);

    for (uint32_t t = 0; t < numTensors; ++t) {
        ASSERT_TRUE(inputLayers[t]->getFeatureOutput().has_value());
    }
    ASSERT_EQ(stampedConcatenate->getFeatureOutputs().size(), 1U);
    ASSERT_TRUE(stampedOutput->getFeatureOutput().has_value());

    // Ensure 1. that they are all connected and 2. that they are in the same order as pre-serialization
    for (uint32_t t = 0; t < numTensors; ++t) {
        ASSERT_TRUE(inputLayers[t]->getFeatureOutput().has_value());
        ASSERT_TRUE(stampedConcatenate->getFeatureInputs()[t].has_value());
        EXPECT_EQ(inputLayers[t]->getFeatureOutput().value().getTensorId(), stampedConcatenate->getFeatureInputs()[t].value().getTensorId());
        EXPECT_EQ(inputLayers[t]->getFeatureOutput().value(), stampedConcatenate->getFeatureInputs()[t].value());
    }
    ASSERT_EQ(stampedConcatenate->getFeatureOutputs()[0].value(), stampedOutput->getFeatureInput().value());
}

TEST(UtilityApiLayers, ConcatenateRejectsMismatchedLogicalShapesWithActionableError) {
    Network network("concatenateShapeValidation");

    Tensor first(DataType::FP32, {100, 16});
    Tensor second(DataType::FP32, {99, 8});

    try {
        (void)Concatenate::Builder()
            .network(network)
            .featureInput(first)
            .featureInput(second)
            .concatenationAxis(1)
            .build();
        FAIL() << "Expected Concatenate shape validation to fail.";
    } catch (const std::logic_error &error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("Concatenate API input shape mismatch"), std::string::npos);
        EXPECT_NE(message.find("input[1]"), std::string::npos);
        EXPECT_NE(message.find("logical dimension 0"), std::string::npos);
        EXPECT_NE(message.find("concatenation_axis=1"), std::string::npos);
        EXPECT_NE(message.find("expected_dimension=100"), std::string::npos);
        EXPECT_NE(message.find("actual_dimension=99"), std::string::npos);
        EXPECT_NE(message.find("input_shapes={input[0]=[100,16], input[1]=[99,8]}"), std::string::npos);
        EXPECT_NE(message.find("Check sequence/window lengths"), std::string::npos);
    }
}

namespace {

class TestableImplementationConcatenate : public ThorImplementation::Concatenate {
   public:
    TestableImplementationConcatenate(unsigned int axis, uint32_t expectedNumInputs)
        : ThorImplementation::Concatenate(axis, expectedNumInputs, ThorImplementation::DataType::FP32) {}

    void setFeatureInputsForTest(const std::vector<ThorImplementation::Tensor> &inputs) {
        featureInputs.clear();
        for (const ThorImplementation::Tensor &input : inputs)
            featureInputs.emplace_back(input);
    }
};

class NoOpImplementationLayer : public ThorImplementation::Layer {
   protected:
    void infer(std::optional<ThorImplementation::Tensor> inputTensor,
               std::optional<ThorImplementation::Tensor> outputTensor,
               Stream stream) override {
        (void)inputTensor;
        (void)outputTensor;
        (void)stream;
    }

    void backProp(std::optional<ThorImplementation::Tensor> dataIn,
                  std::optional<ThorImplementation::Tensor> errorIn,
                  std::optional<ThorImplementation::Tensor> errorOut,
                  Stream stream) override {
        (void)dataIn;
        (void)errorIn;
        (void)errorOut;
        (void)stream;
    }
};

}  // namespace

TEST(UtilityImplementationLayers, ConcatenateRejectsMissingDistinctPortMetadata) {
    ThorImplementation::TensorPlacement placement(ThorImplementation::TensorPlacement::MemDevices::CPU);
    ThorImplementation::Tensor first(
        placement, ThorImplementation::TensorDescriptor(ThorImplementation::DataType::FP32, {4, 3, 2}));
    ThorImplementation::Tensor second(
        placement, ThorImplementation::TensorDescriptor(ThorImplementation::DataType::FP32, {4, 3, 1}));
    NoOpImplementationLayer firstDriver;
    NoOpImplementationLayer secondDriver;
    Stream stream;

    TestableImplementationConcatenate concatenate(2, 2);
    concatenate.connectToPreviousLayer(&firstDriver, first, stream, false, 0);
    EXPECT_THROW(concatenate.connectToPreviousLayer(&secondDriver, second, stream, false, 0), std::logic_error);
}

TEST(UtilityImplementationLayers, ConcatenateStoresInputsByDeclaredPortInsteadOfConnectionArrivalOrder) {
    ThorImplementation::TensorPlacement placement(ThorImplementation::TensorPlacement::MemDevices::CPU);
    ThorImplementation::Tensor first(
        placement, ThorImplementation::TensorDescriptor(ThorImplementation::DataType::FP32, {4, 3, 2}));
    ThorImplementation::Tensor second(
        placement, ThorImplementation::TensorDescriptor(ThorImplementation::DataType::FP32, {4, 3, 1}));
    NoOpImplementationLayer firstDriver;
    NoOpImplementationLayer secondDriver;
    Stream stream;

    TestableImplementationConcatenate concatenate(2, 2);
    concatenate.connectToPreviousLayer(&secondDriver, second, stream, false, 1);
    concatenate.connectToPreviousLayer(&firstDriver, first, stream, false, 0);

    const std::vector<std::optional<ThorImplementation::Tensor>> connectedInputs = concatenate.getFeatureInputs();
    ASSERT_EQ(connectedInputs.size(), 2u);
    ASSERT_TRUE(connectedInputs[0].has_value());
    ASSERT_TRUE(connectedInputs[1].has_value());
    EXPECT_EQ(connectedInputs[0].value(), first);
    EXPECT_EQ(connectedInputs[1].value(), second);

    const std::optional<ThorImplementation::Tensor> output = concatenate.createFeatureOutputTensor();
    ASSERT_TRUE(output.has_value());
    EXPECT_EQ(output->getDimensions(), (std::vector<uint64_t>{4, 3, 3}));
}

TEST(UtilityImplementationLayers, ConcatenateReportsAllPhysicalShapesAndMismatchedDimension) {
    ThorImplementation::TensorPlacement placement(ThorImplementation::TensorPlacement::MemDevices::CPU);
    ThorImplementation::Tensor first(
        placement, ThorImplementation::TensorDescriptor(ThorImplementation::DataType::FP32, {1024, 100, 32}));
    ThorImplementation::Tensor second(
        placement, ThorImplementation::TensorDescriptor(ThorImplementation::DataType::FP32, {1024, 99, 16}));

    TestableImplementationConcatenate concatenate(2, 2);
    concatenate.setName("tide_temporal_decoder_concat");
    concatenate.setFeatureInputsForTest({first, second});

    try {
        (void)concatenate.createFeatureOutputTensor();
        FAIL() << "Expected Concatenate physical shape validation to fail.";
    } catch (const std::logic_error &error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("Concatenate input shape mismatch"), std::string::npos);
        EXPECT_NE(message.find("input[1]"), std::string::npos);
        EXPECT_NE(message.find("physical dimension 1"), std::string::npos);
        EXPECT_NE(message.find("physical_concatenation_axis=2"), std::string::npos);
        EXPECT_NE(message.find("expected_dimension=100"), std::string::npos);
        EXPECT_NE(message.find("actual_dimension=99"), std::string::npos);
        EXPECT_NE(message.find("input_shapes={input[0]=[1024,100,32], input[1]=[1024,99,16]}"), std::string::npos);
        EXPECT_NE(message.find("name='tide_temporal_decoder_concat'"), std::string::npos);
        EXPECT_NE(message.find("implementation axis includes the batch dimension"), std::string::npos);
    }
}


TEST(UtilityApiLayers, RaggedConcatenateBuildsPreservesPartitionAndStampsDedicatedImplementation) {
    constexpr uint64_t batchSize = 3;
    constexpr uint64_t maxValuesPerRow = 4;
    constexpr uint64_t physicalCapacity = batchSize * maxValuesPerRow;

    Network network("ragged_concatenate_build_stamp");
    RaggedTensor input = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("history")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT32)
                             .trailingDimensions({2, 5})
                             .maxValuesPerRow(maxValuesPerRow)
                             .build();
    Slice first = Slice::Builder().network(network).featureInput(input).axis(1).start(0).length(2).build();
    Slice second = Slice::Builder().network(network).featureInput(input).axis(1).start(2).length(3).build();
    ASSERT_TRUE(first.getRaggedFeatureOutput().has_value());
    ASSERT_TRUE(second.getRaggedFeatureOutput().has_value());

    Concatenate concatenate = Concatenate::Builder()
                                  .network(network)
                                  .featureInput(first.getRaggedFeatureOutput().value())
                                  .featureInput(second.getRaggedFeatureOutput().value())
                                  .concatenationAxis(1)
                                  .build();
    ASSERT_TRUE(concatenate.getUseRagged());
    EXPECT_EQ(concatenate.getRaggedPartitionRequirementForInput(input.getOffsets()),
              ThorImplementation::RaggedPartitionRequirement::DEVICE_ACTIVE_COUNT);
    ASSERT_TRUE(concatenate.getRaggedFeatureOutput().has_value());
    const RaggedTensor output = concatenate.getRaggedFeatureOutput().value();
    EXPECT_EQ(output.getValuesDimensions(), (vector<uint64_t>{maxValuesPerRow, 2, 5}));
    EXPECT_EQ(output.getOffsets(), input.getOffsets());
    EXPECT_EQ(output.getMaxValuesPerRow(), maxValuesPerRow);
    EXPECT_TRUE(output.sharesPartitionWith(input));
    ASSERT_TRUE(output.hasMaxValuesPerRow());
    EXPECT_EQ(output.getMaxValuesPerRow(), maxValuesPerRow);

    const json architecture = concatenate.architectureJson();
    EXPECT_TRUE(architecture.at("use_ragged").get<bool>());
    ASSERT_EQ(architecture.at("ragged_inputs").size(), 2u);
    EXPECT_EQ(architecture.at("ragged_output").at("offsets").at("id").get<uint64_t>(),
              architecture.at("ragged_inputs").at(0).at("offsets").at("id").get<uint64_t>());

    (void)RaggedNetworkOutput::Builder().network(network).name("joined").inputTensor(output).build();
    vector<Event> initDoneEvents;
    shared_ptr<PlacedNetwork> placed = network.place(static_cast<uint32_t>(batchSize), initDoneEvents, /*inferenceOnly=*/true);
    ASSERT_NE(placed, nullptr);
    for (Event &event : initDoneEvents) event.synchronize();

    auto physical = dynamic_pointer_cast<ThorImplementation::RaggedConcatenate>(
        placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(concatenate.getId()));
    ASSERT_NE(physical, nullptr);
    EXPECT_EQ(physical->getType(), "RaggedConcatenate");
    ASSERT_EQ(physical->getFeatureInputs().size(), 3u);
    ASSERT_TRUE(physical->getFeatureInputs()[2].has_value());
    EXPECT_EQ(physical->getFeatureInputs()[2]->getDimensions(), (vector<uint64_t>{1}));
    EXPECT_EQ(physical->getFeatureInputs()[2]->getDataType(), DataType::UINT32);
    ASSERT_EQ(physical->getFeatureOutputs().size(), 1u);
    ASSERT_TRUE(physical->getFeatureOutputs()[0].has_value());
    EXPECT_EQ(physical->getFeatureOutputs()[0]->getDimensions(), (vector<uint64_t>{physicalCapacity, 2, 5}));
}


TEST(UtilityApiLayers, RaggedConcatenateMaterializesManagedActiveCountWithoutFullOffsets) {
    constexpr uint32_t batchSize = 2;
    constexpr uint64_t maxTotalValues = 5;

    Network network("ragged_concatenate_active_count_physicalization");
    RaggedTensor input = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("tokens")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT32)
                             .trailingDimensions({4})
                             .maxValuesPerRow(3)
                             .build();

    FullyConnected left = FullyConnected::Builder()
                              .network(network)
                              .featureInput(input)
                              .numOutputFeatures(2)
                              .hasBias(false)
                              .weightsDataType(DataType::FP32)
                              .computeDataType(DataType::FP32)
                              .outputDataType(DataType::FP32)
                              .noActivation()
                              .build();
    FullyConnected right = FullyConnected::Builder()
                               .network(network)
                               .featureInput(input)
                               .numOutputFeatures(3)
                               .hasBias(false)
                               .weightsDataType(DataType::FP32)
                               .computeDataType(DataType::FP32)
                               .outputDataType(DataType::FP32)
                               .noActivation()
                               .build();
    ASSERT_TRUE(left.getRaggedFeatureOutput().has_value());
    ASSERT_TRUE(right.getRaggedFeatureOutput().has_value());

    Concatenate concatenate = Concatenate::Builder()
                                  .network(network)
                                  .featureInput(left.getRaggedFeatureOutput().value())
                                  .featureInput(right.getRaggedFeatureOutput().value())
                                  .concatenationAxis(0)
                                  .build();
    ASSERT_TRUE(concatenate.getRaggedFeatureOutput().has_value());
    NetworkOutput::Builder()
        .network(network)
        .name("joined_values")
        .inputTensor(concatenate.getRaggedFeatureOutput()->getValues())
        .dataType(DataType::FP32)
        .build();

    vector<Event> initDoneEvents;
    shared_ptr<PlacedNetwork> placed =
        network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    ASSERT_NE(placed, nullptr);
    for (Event &event : initDoneEvents) event.synchronize();

    auto& stamp = placed->getStampedNetwork(0);
    EXPECT_EQ(stamp.getManagedPartitionOffsetsInputForTest(input.getRowPartitionId()), nullptr);
    auto activeCount = stamp.getManagedPartitionActiveCountInputForTest(input.getRowPartitionId());
    ASSERT_NE(activeCount, nullptr);
    ASSERT_TRUE(activeCount->getFeatureOutput().has_value());
    EXPECT_EQ(activeCount->getFeatureOutput()->getDimensions(), (vector<uint64_t>{1}));
    EXPECT_EQ(activeCount->getFeatureOutput()->getDataType(), DataType::UINT32);

    auto physical = dynamic_pointer_cast<ThorImplementation::RaggedConcatenate>(
        stamp.getPhysicalLayerFromApiLayer(concatenate.getId()));
    ASSERT_NE(physical, nullptr);
    ASSERT_EQ(physical->getFeatureInputs().size(), 3u);
    ASSERT_TRUE(physical->getFeatureInputs()[2].has_value());
    EXPECT_EQ(physical->getFeatureInputs()[2]->getDimensions(), (vector<uint64_t>{1}));
}

TEST(UtilityApiLayers, RaggedConcatenateRejectsDifferentPartitionsAndDuplicateValuePorts) {
    constexpr uint64_t batchSize = 3;
    constexpr uint64_t maxTotalValues = 9;

    Network network("ragged_concatenate_validation");
    RaggedTensor left = RaggedNetworkInput::Builder()
                            .network(network)
                            .name("left")
                            .valuesDataType(DataType::FP32)
                            .offsetsDataType(DataType::UINT32)
                            .trailingDimensions({2})
                            .maxValuesPerRow(4)
                            .build();
    RaggedTensor right = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("right")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT32)
                             .trailingDimensions({3})
                             .maxValuesPerRow(4)
                             .build();

    EXPECT_THROW((void)Concatenate::Builder()
                     .network(network)
                     .featureInput(left)
                     .featureInput(right)
                     .concatenationAxis(0)
                     .build(),
                 std::logic_error);

    Network duplicateNetwork("ragged_concatenate_duplicate_values");
    RaggedTensor duplicate = RaggedNetworkInput::Builder()
                                 .network(duplicateNetwork)
                                 .name("duplicate")
                                 .valuesDataType(DataType::FP32)
                                 .offsetsDataType(DataType::UINT32)
                                 .trailingDimensions({2})
                                 .maxValuesPerRow(4)
                                 .build();
    EXPECT_THROW((void)Concatenate::Builder()
                     .network(duplicateNetwork)
                     .featureInput(duplicate)
                     .featureInput(duplicate)
                     .concatenationAxis(0)
                     .build(),
                 std::logic_error);
}

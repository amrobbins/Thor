#include "DeepLearning/Api/Layers/Utility/RaggedNetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/RaggedSequenceConcatenate.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/Slice.h"
#include "DeepLearning/Api/Network/Network.h"

#include "gtest/gtest.h"

#include <memory>
#include <stdexcept>
#include <vector>

using namespace Thor;
using namespace std;
using json = nlohmann::json;

TEST(UtilityApiLayers, RaggedSequenceConcatenateBuildsNewCanonicalPartitionDescriptor) {
    Network network("ragged_sequence_concatenate_build");
    RaggedTensor left = RaggedNetworkInput::Builder()
                            .network(network)
                            .name("left")
                            .valuesDataType(DataType::FP32)
                            .offsetsDataType(DataType::UINT64)
                            .trailingDimensions({2, 3})
                            
                            .maxValuesPerRow(3)
                            
                            .build();
    RaggedTensor right = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("right")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT64)
                             .trailingDimensions({2, 3})
                             
                             .maxValuesPerRow(4)
                             
                             .build();

    RaggedSequenceConcatenate concatenate = RaggedSequenceConcatenate::Builder()
                                                  .network(network)
                                                  .featureInput(left)
                                                  .featureInput(right)
                                                  .build();

    ASSERT_TRUE(concatenate.isInitialized());
    const RaggedTensor output = concatenate.getRaggedFeatureOutput();
    EXPECT_EQ(output.getValuesDimensions(), (vector<uint64_t>{7, 2, 3}));
    EXPECT_EQ(output.getOffsetsDimensions(), (vector<uint64_t>{1}));
    EXPECT_EQ(output.getValuesDataType(), DataType::FP32);
    EXPECT_EQ(output.getOffsetsDataType(), DataType::UINT64);
    EXPECT_EQ(output.getMaxValuesPerRow(), 7u);
    EXPECT_EQ(output.getOffsetsDimensions(), (vector<uint64_t>{1}));
    ASSERT_TRUE(output.hasMaxValuesPerRow());
    EXPECT_EQ(output.getMaxValuesPerRow(), 7u);
    EXPECT_NE(output.getRowPartitionToken(), left.getRowPartitionToken());
    EXPECT_NE(output.getRowPartitionToken(), right.getRowPartitionToken());

    const vector<Tensor> graphInputs = concatenate.getFeatureInputs();
    ASSERT_EQ(graphInputs.size(), 4u);
    EXPECT_EQ(graphInputs[0], left.getValues());
    EXPECT_EQ(graphInputs[1], right.getValues());
    EXPECT_EQ(graphInputs[2], left.getRowPartitionToken());
    EXPECT_EQ(graphInputs[3], right.getRowPartitionToken());

    const vector<Tensor> graphOutputs = concatenate.getFeatureOutputs();
    ASSERT_EQ(graphOutputs.size(), 2u);
    EXPECT_EQ(graphOutputs[0], output.getValues());
    EXPECT_EQ(graphOutputs[1], output.getRowPartitionToken());

    const json architecture = concatenate.architectureJson();
    EXPECT_EQ(architecture.at("layer_type").get<string>(), "ragged_sequence_concatenate");
    ASSERT_EQ(architecture.at("inputs").size(), 2u);
    ASSERT_EQ(architecture.at("row_partitions").size(), 2u);
    const uint64_t outputOffsetsId = architecture.at("output_row_partition").at("id").get<uint64_t>();
    EXPECT_EQ(outputOffsetsId, output.getRowPartitionToken().getId());
    EXPECT_NE(outputOffsetsId, architecture.at("row_partitions").at(0).at("id").get<uint64_t>());
    EXPECT_NE(outputOffsetsId, architecture.at("row_partitions").at(1).at("id").get<uint64_t>());

    shared_ptr<Layer> cloneBase = concatenate.clone();
    auto *clone = dynamic_cast<RaggedSequenceConcatenate *>(cloneBase.get());
    ASSERT_NE(clone, nullptr);
    EXPECT_EQ(clone->getId(), concatenate.getId());
    EXPECT_EQ(clone->getRaggedFeatureOutput().getRowPartitionToken(), output.getRowPartitionToken());
}

TEST(UtilityApiLayers, RaggedSequenceConcatenateDeduplicatesSharedStructuralPartitionPorts) {
    Network network("ragged_sequence_concatenate_shared_partition");
    RaggedTensor source = RaggedNetworkInput::Builder()
                              .network(network)
                              .name("source")
                              .valuesDataType(DataType::FP32)
                              .offsetsDataType(DataType::UINT32)
                              .trailingDimensions({4})
                              
                              .maxValuesPerRow(3)
                              
                              .build();
    Slice left = Slice::Builder().network(network).featureInput(source).axis(0).start(0).length(2).build();
    Slice right = Slice::Builder().network(network).featureInput(source).axis(0).start(2).length(2).build();
    ASSERT_TRUE(left.getRaggedFeatureOutput().has_value());
    ASSERT_TRUE(right.getRaggedFeatureOutput().has_value());
    ASSERT_EQ(left.getRaggedFeatureOutput()->getRowPartitionToken(), right.getRaggedFeatureOutput()->getRowPartitionToken());

    RaggedSequenceConcatenate concatenate = RaggedSequenceConcatenate::Builder()
                                                  .network(network)
                                                  .featureInput(left.getRaggedFeatureOutput().value())
                                                  .featureInput(right.getRaggedFeatureOutput().value())
                                                  .build();

    // Two distinct value ports plus one shared structural offsets port.
    const vector<Tensor> graphInputs = concatenate.getFeatureInputs();
    ASSERT_EQ(graphInputs.size(), 3u);
    EXPECT_EQ(graphInputs[2], source.getRowPartitionToken());

    const RaggedTensor output = concatenate.getRaggedFeatureOutput();
    EXPECT_EQ(output.getValuesDimensions(), (vector<uint64_t>{6, 2}));
    EXPECT_EQ(output.getDescriptorForPlacement(2).getValuesDimensions(), (vector<uint64_t>{12, 2}));
    EXPECT_EQ(output.getDescriptorForPlacement(7).getValuesDimensions(), (vector<uint64_t>{42, 2}));
    EXPECT_EQ(output.getMaxValuesPerRow(), 6u);
    EXPECT_NE(output.getRowPartitionToken(), source.getRowPartitionToken());
}


TEST(UtilityApiLayers, RaggedSequenceConcatenateSubgraphCloneRemapsInputsAndAllocatesNewOutputPartition) {
    Network source("ragged_sequence_concatenate_clone_source");
    RaggedTensor sourceLeft = RaggedNetworkInput::Builder()
                                  .network(source)
                                  .name("left")
                                  .valuesDataType(DataType::FP32)
                                  .offsetsDataType(DataType::UINT32)
                                  .trailingDimensions({2})
                                  
                                  .maxValuesPerRow(3)
                                  
                                  .build();
    RaggedTensor sourceRight = RaggedNetworkInput::Builder()
                                   .network(source)
                                   .name("right")
                                   .valuesDataType(DataType::FP32)
                                   .offsetsDataType(DataType::UINT32)
                                   .trailingDimensions({2})
                                   
                                   .maxValuesPerRow(4)
                                   
                                   .build();
    RaggedSequenceConcatenate sourceConcatenate = RaggedSequenceConcatenate::Builder()
                                                           .network(source)
                                                           .featureInput(sourceLeft)
                                                           .featureInput(sourceRight)
                                                           .build();
    (void)RaggedNetworkOutput::Builder()
        .network(source)
        .name("joined")
        .inputTensor(sourceConcatenate.getRaggedFeatureOutput())
        .build();

    Network destination("ragged_sequence_concatenate_clone_destination");
    RaggedTensor destinationLeft = RaggedNetworkInput::Builder()
                                       .network(destination)
                                       .name("left")
                                       .valuesDataType(DataType::FP32)
                                       .offsetsDataType(DataType::UINT32)
                                       .trailingDimensions({2})
                                       
                                       .maxValuesPerRow(3)
                                       
                                       .build();
    RaggedTensor destinationRight = RaggedNetworkInput::Builder()
                                        .network(destination)
                                        .name("right")
                                        .valuesDataType(DataType::FP32)
                                        .offsetsDataType(DataType::UINT32)
                                        .trailingDimensions({2})
                                        
                                        .maxValuesPerRow(4)
                                        
                                        .build();

    ApiTensorRemap remap;
    remap.map(sourceLeft.getValues(), destinationLeft.getValues());
    remap.map(sourceLeft.getRowPartitionToken(), destinationLeft.getRowPartitionToken());
    remap.map(sourceRight.getValues(), destinationRight.getValues());
    remap.map(sourceRight.getRowPartitionToken(), destinationRight.getRowPartitionToken());

    ApiSubgraphCloneOptions options;
    options.inferenceOnly = true;
    ApiSubgraphCloneResult clone = destination.cloneSubgraphInto(
        source,
        {"__thor_ragged_output.joined.values"},
        remap,
        options);

    ASSERT_EQ(clone.outputTensorsByName.size(), 1u);
    Tensor clonedValues = clone.outputTensorsByName.at("__thor_ragged_output.joined.values");
    Tensor clonedPartitionToken = clone.clonedTensorBySourceOriginalId.at(
        sourceConcatenate.getRaggedFeatureOutput().getRowPartitionToken().getOriginalId());
    EXPECT_EQ(clonedValues.getDimensions(), (vector<uint64_t>{7, 2}));
    EXPECT_EQ(clonedPartitionToken.getDimensions(), (vector<uint64_t>{1}));
    EXPECT_NE(clonedPartitionToken, destinationLeft.getRowPartitionToken());
    EXPECT_NE(clonedPartitionToken, destinationRight.getRowPartitionToken());
}

TEST(UtilityApiLayers, RaggedSequenceConcatenateRejectsIncompatibleDescriptorsAndDuplicateValues) {
    Network network("ragged_sequence_concatenate_validation");
    RaggedTensor reference = RaggedNetworkInput::Builder()
                                 .network(network)
                                 .name("reference")
                                 .valuesDataType(DataType::FP32)
                                 .offsetsDataType(DataType::UINT32)
                                 .trailingDimensions({2})
                                 .maxValuesPerRow(3).build();
    RaggedTensor differentTrailing = RaggedNetworkInput::Builder()
                                         .network(network)
                                         .name("different_trailing")
                                         .valuesDataType(DataType::FP32)
                                         .offsetsDataType(DataType::UINT32)
                                         .trailingDimensions({3})
                                         .maxValuesPerRow(3).build();
    RaggedTensor differentOffsetsDtype = RaggedNetworkInput::Builder()
                                             .network(network)
                                             .name("different_offsets_dtype")
                                             .valuesDataType(DataType::FP32)
                                             .offsetsDataType(DataType::UINT64)
                                             .trailingDimensions({2})
                                             .maxValuesPerRow(3).build();
    RaggedTensor differentValuesDtype = RaggedNetworkInput::Builder()
                                      .network(network)
                                      .name("different_values_dtype")
                                      .valuesDataType(DataType::FP16)
                                      .offsetsDataType(DataType::UINT32)
                                      .trailingDimensions({2})
                                      .maxValuesPerRow(3).build();

    EXPECT_THROW((void)RaggedSequenceConcatenate::Builder()
                     .network(network)
                     .featureInput(reference)
                     .featureInput(differentTrailing)
                     .build(),
                 std::invalid_argument);
    EXPECT_THROW((void)RaggedSequenceConcatenate::Builder()
                     .network(network)
                     .featureInput(reference)
                     .featureInput(differentOffsetsDtype)
                     .build(),
                 std::invalid_argument);
    EXPECT_THROW((void)RaggedSequenceConcatenate::Builder()
                     .network(network)
                     .featureInput(reference)
                     .featureInput(differentValuesDtype)
                     .build(),
                 std::invalid_argument);
    EXPECT_THROW((void)RaggedSequenceConcatenate::Builder()
                     .network(network)
                     .featureInput(reference)
                     .featureInput(reference)
                     .build(),
                 std::invalid_argument);
}

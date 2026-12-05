#include "DeepLearning/Api/Layers/Utility/RaggedNetworkInput.h"

#include "DeepLearning/Api/Layers/Utility/RaggedNetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/FiniteCheck.h"
#include "DeepLearning/Api/Layers/Utility/RMSNorm.h"
#include "DeepLearning/Api/Layers/Utility/Add.h"
#include "DeepLearning/Api/Layers/Utility/Slice.h"
#include "DeepLearning/Api/Layers/Utility/Transpose.h"
#include "DeepLearning/Api/Layers/Utility/TypeConverter.h"
#include "DeepLearning/Api/Layers/Utility/Reshape.h"
#include "DeepLearning/Api/Layers/Utility/Flatten.h"
#include "DeepLearning/Api/Layers/Utility/StopGradient.h"
#include "DeepLearning/Api/Layers/Utility/ScaleGradient.h"
#include "DeepLearning/Api/Layers/Utility/RaggedSequenceConcatenate.h"
#include "DeepLearning/Api/Layers/Utility/RaggedSequenceSlice.h"
#include "DeepLearning/Api/Layers/Utility/SegmentedSoftmax.h"
#include "DeepLearning/Api/Layers/Learning/FullyConnected.h"
#include "DeepLearning/Api/Layers/Loss/MeanAbsoluteError.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Data/Batch.h"
#include "DeepLearning/Implementation/Tensor/RaggedTensor.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "DeepLearning/Implementation/Tensor/TensorDescriptor.h"
#include "DeepLearning/Implementation/Tensor/TensorPlacement.h"
#include "DeepLearning/Implementation/Layers/RaggedCustomLayer.h"
#include "DeepLearning/Implementation/Layers/Utility/RaggedSequenceConcatenate.h"
#include "DeepLearning/Implementation/Layers/Utility/RaggedSequenceSlice.h"
#include "Utilities/Common/Event.h"

#include "gtest/gtest.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <cmath>
#include <tuple>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace Thor;
using json = nlohmann::json;

namespace {

Batch makeFp32RaggedBatch(const std::string& inputName,
                          const RaggedTensor& apiTensor,
                          const std::vector<uint64_t>& hostOffsets) {
    THOR_THROW_IF_FALSE(hostOffsets.size() >= 2);
    const uint64_t batchSize = hostOffsets.size() - 1;
    const ThorImplementation::RaggedTensorDescriptor descriptor =
        apiTensor.getDescriptorForPlacement(batchSize);
    const ThorImplementation::TensorPlacement cpuPlacement(
        ThorImplementation::TensorPlacement::MemDevices::CPU);
    ThorImplementation::Tensor values(
        cpuPlacement,
        descriptor.getValuesDescriptor());
    float* valuesPtr = values.getMemPtr<float>();
    for (uint64_t i = 0; i < values.getTotalNumElements(); ++i) {
        valuesPtr[i] = static_cast<float>(i + 1) * 0.03125f;
    }

    const DataType offsetsDataType = apiTensor.getOffsetsDataType();
    ThorImplementation::Tensor offsets(
        cpuPlacement,
        descriptor.getOffsetsDescriptor());
    if (offsetsDataType == DataType::UINT32) {
        uint32_t* offsetsPtr = offsets.getMemPtr<uint32_t>();
        for (size_t i = 0; i < hostOffsets.size(); ++i) {
            offsetsPtr[i] = static_cast<uint32_t>(hostOffsets[i]);
        }
    } else {
        THOR_THROW_IF_FALSE(offsetsDataType == DataType::UINT64);
        uint64_t* offsetsPtr = offsets.getMemPtr<uint64_t>();
        for (size_t i = 0; i < hostOffsets.size(); ++i) {
            offsetsPtr[i] = hostOffsets[i];
        }
    }

    ThorImplementation::RowPartitionRuntime partition(offsets, descriptor.getRowPartition());
    partition.setHostOffsets(hostOffsets);
    Batch batch;
    batch.insert(inputName, ThorImplementation::RaggedTensor(values, partition));
    return batch;
}

}  // namespace

TEST(RaggedNetworkInputApi, BuildsLogicalRaggedInputWithPublicValuesAndHiddenPartitionToken) {
    Network network("ragged_network_input_api");

    RaggedTensor labels = RaggedNetworkInput::Builder()
                              .network(network)
                              .name("labels")
                              .valuesDataType(DataType::INT32)
                              .offsetsDataType(DataType::UINT32)
                              .trailingDimensions({})
                              .maxValuesPerRow(4)
                              .build();

    ASSERT_TRUE(labels.isInitialized());
    EXPECT_EQ(labels.getValuesDimensions(), (std::vector<uint64_t>{4}));
    EXPECT_EQ(labels.getOffsetsDimensions(), (std::vector<uint64_t>{1}));
    EXPECT_EQ(labels.getDescriptorForPlacement(2).getMaxTotalValues(), 8u);
    EXPECT_EQ(labels.getDescriptorForPlacement(7).getMaxTotalValues(), 28u);
    EXPECT_EQ(labels.getOffsetsDimensions(), (std::vector<uint64_t>{1}));
    ASSERT_TRUE(labels.hasMaxValuesPerRow());
    EXPECT_EQ(labels.getMaxValuesPerRow(), 4u);

    const json architecture = network.architectureJson();
    ASSERT_TRUE(architecture.contains("ragged_network_inputs"));
    ASSERT_EQ(architecture.at("ragged_network_inputs").size(), 1u);
    const json& raggedInput = architecture.at("ragged_network_inputs").at(0);
    EXPECT_EQ(raggedInput.at("name").get<std::string>(), "labels");
    EXPECT_EQ(raggedInput.at("values_input_name").get<std::string>(), "labels.values");
    EXPECT_EQ(raggedInput.at("version").get<std::string>(), "1.3.0");
    EXPECT_FALSE(raggedInput.contains("batch_size"));
    EXPECT_FALSE(raggedInput.contains("max_total_values"));
    EXPECT_FALSE(raggedInput.contains("offsets_input_name"));
    EXPECT_EQ(raggedInput.at("values_tensor_id").get<uint64_t>(), labels.getValues().getId());
    EXPECT_EQ(raggedInput.at("row_partition_token_tensor_id").get<uint64_t>(),
              labels.getRowPartitionToken().getId());
    EXPECT_FALSE(raggedInput.contains("offsets_tensor_id"));
    EXPECT_EQ(raggedInput.at("max_values_per_row").get<uint64_t>(), 4u);
    EXPECT_FALSE(raggedInput.contains("ragged_tensor"));

    ASSERT_TRUE(architecture.contains("layers"));
    ASSERT_EQ(architecture.at("layers").size(), 2u);
    std::set<std::string> physicalInputNames;
    for (const json& layer : architecture.at("layers")) {
        ASSERT_EQ(layer.at("layer_type").get<std::string>(), "network_input");
        EXPECT_TRUE(layer.at("dimensions_include_batch").get<bool>());
        const std::string layerName = layer.at("name").get<std::string>();
        physicalInputNames.insert(layerName);
        if (layerName == "labels.values") EXPECT_TRUE(layer.at("external").get<bool>());
        if (layerName == "__thor_row_partition.labels") EXPECT_FALSE(layer.at("external").get<bool>());
    }
    EXPECT_EQ(physicalInputNames,
              (std::set<std::string>{"labels.values", "__thor_row_partition.labels"}));
}

TEST(RaggedNetworkInputApi, IndependentBoundaryRequiresSemanticMAndPlacesAtIndependentBatchSizes) {
    Network absentM("ragged_missing_semantic_m");
    EXPECT_THROW((void)RaggedNetworkInput::Builder()
        .network(absentM).name("tokens").valuesDataType(DataType::FP32)
        .trailingDimensions({2}).build(), std::logic_error);
    EXPECT_TRUE(absentM.getExternalRaggedNetworkInputs().empty());

    Network network("ragged_old_builder_hints_are_not_model_state");
    // Logical input geometry is independent of B; descriptors are physicalized at placement.
    RaggedTensor tokens = RaggedNetworkInput::Builder()
        .network(network).name("tokens").valuesDataType(DataType::FP32)
        .trailingDimensions({2})
        .maxValuesPerRow(4).build();
    EXPECT_EQ(tokens.getValuesDimensions(), (std::vector<uint64_t>{4, 2}));
    EXPECT_EQ(tokens.getOffsetsDimensions(), (std::vector<uint64_t>{1}));
    EXPECT_EQ(tokens.getDescriptorForPlacement(2).getValuesDimensions(),
              (std::vector<uint64_t>{8, 2}));
    EXPECT_EQ(tokens.getDescriptorForPlacement(7).getValuesDimensions(),
              (std::vector<uint64_t>{28, 2}));
    const auto artifact = network.architectureJson().at("ragged_network_inputs").at(0);
    EXPECT_EQ(artifact.at("max_values_per_row").get<uint64_t>(), 4u);
    EXPECT_FALSE(artifact.contains("batch_size"));
    EXPECT_FALSE(artifact.contains("max_total_values"));

    RaggedTensor mask = RaggedNetworkInput::Builder()
        .network(network).name("mask").valuesDataType(DataType::BOOLEAN)
        .partition(tokens).build();
    EXPECT_TRUE(mask.sharesPartitionWith(tokens));
    EXPECT_EQ(mask.getValuesDimensions(), (std::vector<uint64_t>{4}));
    EXPECT_EQ(mask.getDescriptorForPlacement(7).getMaxTotalValues(), 28u);

    // A manually constructed [M, features] values tensor with a [1] structural
    // token is a valid logical boundary. The old fixed/neutral model distinction
    // does not exist, so the token's [1] dimension must not be interpreted as
    // physical offsets or as evidence of any particular batch size.
    Network manual("ragged_manual_logical_boundary");
    const auto manualValues = NetworkInput::Builder()
        .network(manual).name("manual.values").dataType(DataType::FP32)
        .dimensions({4, 2}).dimensionsIncludeBatch(true).build();
    const auto manualToken = NetworkInput::Builder()
        .network(manual).name("manual.token").dataType(DataType::UINT32)
        .dimensions({1}).dimensionsIncludeBatch(true).external(false).build();
    const Tensor values = manualValues.getFeatureOutput().value();
    const Tensor token = manualToken.getFeatureOutput().value();
    // An incorrect semantic M is rejected at logical tensor construction.
    EXPECT_THROW((void)RaggedTensor::logical(values, token, 3), std::logic_error);
    EXPECT_TRUE(manual.getExternalRaggedNetworkInputs().empty());

    RaggedTensor manualInput = RaggedTensor::logical(values, token, 4);
    ASSERT_NO_THROW(manual.registerRaggedNetworkInput("manual", manualInput, "manual.values"));
    const auto manualInputs = manual.getExternalRaggedNetworkInputs();
    ASSERT_EQ(manualInputs.size(), 1u);
    EXPECT_EQ(manualInputs.front().raggedTensor.getValuesDimensions(),
              (std::vector<uint64_t>{4, 2}));
    EXPECT_EQ(manualInputs.front().raggedTensor.getOffsetsDimensions(),
              (std::vector<uint64_t>{1}));
    EXPECT_EQ(manualInputs.front().raggedTensor.getDescriptorForPlacement(2).getMaxTotalValues(), 8u);
    EXPECT_EQ(manualInputs.front().raggedTensor.getDescriptorForPlacement(7).getMaxTotalValues(), 28u);
    const json manualArchitecture = manual.architectureJson();
    ASSERT_EQ(manualArchitecture.at("ragged_network_inputs").size(), 1u);
    const json& manualBoundary = manualArchitecture.at("ragged_network_inputs").at(0);
    EXPECT_EQ(manualBoundary.at("max_values_per_row").get<uint64_t>(), 4u);
    EXPECT_FALSE(manualBoundary.contains("batch_size"));
    EXPECT_FALSE(manualBoundary.contains("max_total_values"));
    EXPECT_FALSE(manualBoundary.contains("geometry_mode"));
}

TEST(RaggedNetworkInputApi, ArchitectureOnlySaveLoadRoundTripUsesCanonicalTensorReferences) {
    const std::string networkName = "ragged_network_input_architecture_round_trip";
    Network network(networkName);
    RaggedTensor labels = RaggedNetworkInput::Builder()
                              .network(network)
                              .name("labels")
                              .valuesDataType(DataType::INT32)
                              .offsetsDataType(DataType::UINT32)
                              .trailingDimensions({2})
                              .maxValuesPerRow(4)
                              .build();

    const json architecture = network.architectureJson();
    const json& logicalInput = architecture.at("ragged_network_inputs").at(0);
    EXPECT_FALSE(logicalInput.contains("ragged_tensor"));
    EXPECT_FALSE(logicalInput.contains("batch_size"));
    EXPECT_FALSE(logicalInput.contains("max_total_values"));
    EXPECT_EQ(logicalInput.at("values_tensor_id").get<uint64_t>(), labels.getValues().getId());
    EXPECT_EQ(logicalInput.at("row_partition_token_tensor_id").get<uint64_t>(), labels.getRowPartitionToken().getId());
    EXPECT_EQ(logicalInput.at("max_values_per_row").get<uint64_t>(), 4u);

    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path archiveDir =
        std::filesystem::temp_directory_path() /
        (std::string("thor_ragged_network_input_architecture_round_trip_") + std::to_string(now));
    std::filesystem::remove_all(archiveDir);

    network.save(archiveDir.string(), /*overwrite=*/true);

    Network loaded(networkName);
    ASSERT_NO_THROW(loaded.load(archiveDir.string()));
    const std::vector<RaggedNetworkInputReference> loadedInputs = loaded.getExternalRaggedNetworkInputs();
    ASSERT_EQ(loadedInputs.size(), 1u);
    EXPECT_EQ(loadedInputs[0].name, "labels");
    EXPECT_EQ(loadedInputs[0].valuesInputName, "labels.values");
    EXPECT_EQ(loadedInputs[0].raggedTensor.getValues().getDimensions(), (std::vector<uint64_t>{4, 2}));
    EXPECT_EQ(loadedInputs[0].raggedTensor.getOffsets().getDimensions(), (std::vector<uint64_t>{1}));
    ASSERT_TRUE(loadedInputs[0].raggedTensor.hasMaxValuesPerRow());
    EXPECT_EQ(loadedInputs[0].raggedTensor.getMaxValuesPerRow(), 4u);

    const json loadedArchitecture = loaded.architectureJson();
    const json& loadedLogicalInput = loadedArchitecture.at("ragged_network_inputs").at(0);
    EXPECT_FALSE(loadedLogicalInput.contains("ragged_tensor"));
    EXPECT_FALSE(loadedLogicalInput.contains("batch_size"));
    EXPECT_FALSE(loadedLogicalInput.contains("max_total_values"));
    EXPECT_EQ(loadedLogicalInput.at("values_tensor_id").get<uint64_t>(), loadedInputs[0].raggedTensor.getValues().getId());
    EXPECT_EQ(loadedLogicalInput.at("row_partition_token_tensor_id").get<uint64_t>(),
              loadedInputs[0].raggedTensor.getRowPartitionToken().getId());
    EXPECT_EQ(loadedLogicalInput.at("max_values_per_row").get<uint64_t>(), 4u);

    std::filesystem::remove_all(archiveDir);
}

TEST(RaggedNetworkInputApi, LogicalBoundarySaveLoadAndReplacesPlacementGeometryPerBatch) {
    constexpr uint64_t maxValuesPerRow = 4;
    const std::string networkName = "ragged_network_input_placement_neutral_round_trip";
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path archiveDir =
        std::filesystem::temp_directory_path() /
        (std::string("thor_ragged_network_input_placement_neutral_") + std::to_string(now));
    std::filesystem::remove_all(archiveDir);

    // Save in a separate scope so the placement proof cannot depend on the
    // original API/runtime object instance.
    {
        Network network(networkName);
        RaggedTensor input = RaggedNetworkInput::Builder()
                                 .network(network)
                                 .name("tokens")
                                 .valuesDataType(DataType::FP32)
                                 .offsetsDataType(DataType::UINT32)
                                 .trailingDimensions({3})
                                 .maxValuesPerRow(maxValuesPerRow)
                                 .build();
        EXPECT_EQ(input.getValuesDimensions(), (std::vector<uint64_t>{maxValuesPerRow, 3}));
        EXPECT_EQ(input.getOffsetsDimensions(), (std::vector<uint64_t>{1}));
        EXPECT_EQ(input.getMaxValuesPerRow(), maxValuesPerRow);

        (void)RaggedNetworkOutput::Builder()
            .network(network)
            .name("tokens_out")
            .inputTensor(input)
            .build();

        const json architecture = network.architectureJson();
        ASSERT_EQ(architecture.at("ragged_network_inputs").size(), 1u);
        const json& inputBoundary = architecture.at("ragged_network_inputs").at(0);
        EXPECT_EQ(inputBoundary.at("version").get<std::string>(), "1.3.0");
        EXPECT_FALSE(inputBoundary.contains("geometry_mode"));
        EXPECT_EQ(inputBoundary.at("max_values_per_row").get<uint64_t>(), maxValuesPerRow);
        EXPECT_FALSE(inputBoundary.contains("batch_size"));
        EXPECT_FALSE(inputBoundary.contains("max_total_values"));

        ASSERT_EQ(architecture.at("ragged_network_outputs").size(), 1u);
        const json& outputBoundary = architecture.at("ragged_network_outputs").at(0);
        EXPECT_EQ(outputBoundary.at("version").get<std::string>(), "1.2.0");
        EXPECT_FALSE(outputBoundary.contains("geometry_mode"));
        EXPECT_EQ(outputBoundary.at("max_values_per_row").get<uint64_t>(), maxValuesPerRow);

        for (const json& layer : architecture.at("layers")) {
            if (layer.at("layer_type").get<std::string>() != "network_input") continue;
            const std::string layerName = layer.at("name").get<std::string>();
            if (layerName == "tokens.values") {
                EXPECT_EQ(layer.at("dimensions").get<std::vector<uint64_t>>(),
                          (std::vector<uint64_t>{maxValuesPerRow, 3}));
            } else if (layerName == "__thor_row_partition.tokens") {
                EXPECT_EQ(layer.at("dimensions").get<std::vector<uint64_t>>(),
                          (std::vector<uint64_t>{1}));
            }
        }

        network.save(archiveDir.string(), /*overwrite=*/true);
    }

    auto loadPlaceAndInfer = [&](uint32_t placementBatchSize) {
        Network loaded(networkName);
        ASSERT_NO_THROW(loaded.load(archiveDir.string()));
        const std::vector<RaggedNetworkInputReference> loadedInputs = loaded.getExternalRaggedNetworkInputs();
        ASSERT_EQ(loadedInputs.size(), 1u);
        const RaggedTensor loadedInput = loadedInputs.front().raggedTensor;
        EXPECT_EQ(loadedInput.getValuesDimensions(), (std::vector<uint64_t>{maxValuesPerRow, 3}));
        EXPECT_EQ(loadedInput.getOffsetsDimensions(), (std::vector<uint64_t>{1}));

        const json logicalArchitectureBeforePlacement = loaded.architectureJson();
        std::vector<Event> initDoneEvents;
        std::shared_ptr<PlacedNetwork> placed =
            loaded.place(placementBatchSize, initDoneEvents, /*inferenceOnly=*/true);
        ASSERT_NE(placed, nullptr);
        for (Event& event : initDoneEvents) event.synchronize();

        const uint64_t expectedCapacity = placementBatchSize * maxValuesPerRow;
        std::shared_ptr<ThorImplementation::NetworkInput> valuesInput =
            placed->getStampedNetwork(0).getNamedInput("tokens.values");
        ASSERT_NE(valuesInput, nullptr);
        ASSERT_TRUE(valuesInput->getFeatureOutput().has_value());
        EXPECT_EQ(valuesInput->getFeatureOutput()->getDimensions(),
                  (std::vector<uint64_t>{expectedCapacity, 3}));

        EXPECT_EQ(loaded.architectureJson(), logicalArchitectureBeforePlacement);

        std::vector<uint64_t> hostOffsets(placementBatchSize + 1, 0);
        for (uint64_t row = 0; row <= placementBatchSize; ++row) {
            hostOffsets[row] = row * maxValuesPerRow;
        }
        Batch batch = makeFp32RaggedBatch("tokens", loadedInput, hostOffsets);
        const std::map<std::string, InferenceOutputValue> outputs = placed->inferLogical(batch);
        ASSERT_TRUE(outputs.contains("tokens_out"));
        ASSERT_TRUE(std::holds_alternative<ThorImplementation::RaggedTensor>(outputs.at("tokens_out")));
        const ThorImplementation::RaggedTensor output =
            std::get<ThorImplementation::RaggedTensor>(outputs.at("tokens_out"));
        EXPECT_EQ(output.getValues().getDimensions(), (std::vector<uint64_t>{expectedCapacity, 3}));
        EXPECT_EQ(output.getOffsets().getDimensions(),
                  (std::vector<uint64_t>{static_cast<uint64_t>(placementBatchSize) + 1}));
        EXPECT_EQ(output.getHostOffsetsIfAvailable(), std::optional<std::vector<uint64_t>>(hostOffsets));
    };

    loadPlaceAndInfer(2);
    loadPlaceAndInfer(7);
    std::filesystem::remove_all(archiveDir);
}

TEST(RaggedNetworkInputApi, LogicalSharedPartitionKeepsCanonicalOwnerSemantics) {
    Network network("ragged_network_input_neutral_shared_partition");
    RaggedTensor owner = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("feature")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT64)
                             .trailingDimensions({2})
                             .maxValuesPerRow(6)
                             .build();
    RaggedTensor shared = RaggedNetworkInput::Builder()
                              .network(network)
                              .name("mask")
                              .valuesDataType(DataType::BOOLEAN)
                              .trailingDimensions({})
                              .partition(owner)
                              .build();

    EXPECT_TRUE(owner.sharesPartitionWith(shared));
    EXPECT_EQ(shared.getRowPartitionToken(), owner.getRowPartitionToken());
    EXPECT_EQ(shared.getValuesDimensions(), (std::vector<uint64_t>{6}));

    const json architecture = network.architectureJson();
    ASSERT_EQ(architecture.at("ragged_network_inputs").size(), 2u);
    const json* ownerBoundary = nullptr;
    const json* sharedBoundary = nullptr;
    for (const json& boundary : architecture.at("ragged_network_inputs")) {
        if (boundary.at("name").get<std::string>() == "feature") ownerBoundary = &boundary;
        if (boundary.at("name").get<std::string>() == "mask") sharedBoundary = &boundary;
    }
    ASSERT_NE(ownerBoundary, nullptr);
    ASSERT_NE(sharedBoundary, nullptr);
    EXPECT_EQ(ownerBoundary->at("version").get<std::string>(), "1.3.0");
    EXPECT_FALSE(ownerBoundary->contains("geometry_mode"));
    EXPECT_EQ(ownerBoundary->at("max_values_per_row").get<uint64_t>(), 6u);
    EXPECT_FALSE(ownerBoundary->contains("batch_size"));
    EXPECT_FALSE(ownerBoundary->contains("max_total_values"));

    EXPECT_EQ(sharedBoundary->at("version").get<std::string>(), "1.3.0");
    EXPECT_FALSE(sharedBoundary->contains("geometry_mode"));
    EXPECT_EQ(sharedBoundary->at("partition_input_name").get<std::string>(), "feature");
    EXPECT_FALSE(sharedBoundary->contains("row_partition_token_tensor_id"));
    EXPECT_FALSE(sharedBoundary->contains("max_values_per_row"));
    EXPECT_FALSE(sharedBoundary->contains("batch_size"));
    EXPECT_FALSE(sharedBoundary->contains("max_total_values"));

    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path archiveDir =
        std::filesystem::temp_directory_path() /
        (std::string("thor_ragged_network_input_neutral_shared_") + std::to_string(now));
    std::filesystem::remove_all(archiveDir);
    network.save(archiveDir.string(), /*overwrite=*/true);

    Network loaded("ragged_network_input_neutral_shared_partition");
    ASSERT_NO_THROW(loaded.load(archiveDir.string()));
    const auto loadedInputs = loaded.getExternalRaggedNetworkInputs();
    ASSERT_EQ(loadedInputs.size(), 2u);
    auto loadedOwner = std::find_if(loadedInputs.begin(), loadedInputs.end(), [](const RaggedNetworkInputReference& input) {
        return input.name == "feature";
    });
    auto loadedShared = std::find_if(loadedInputs.begin(), loadedInputs.end(), [](const RaggedNetworkInputReference& input) {
        return input.name == "mask";
    });
    ASSERT_NE(loadedOwner, loadedInputs.end());
    ASSERT_NE(loadedShared, loadedInputs.end());
    EXPECT_TRUE(loadedOwner->raggedTensor.sharesPartitionWith(loadedShared->raggedTensor));
    ASSERT_TRUE(loadedShared->partitionInputName.has_value());
    EXPECT_EQ(loadedShared->partitionInputName.value(), "feature");
    std::filesystem::remove_all(archiveDir);
}

TEST(RaggedNetworkInputApi, PlacedNetworkExposesLogicalInputName) {
    constexpr uint32_t batchSize = 2;
    Network network("ragged_network_input_placement");

    RaggedTensor labels = RaggedNetworkInput::Builder()
                              .network(network)
                              .name("labels")
                              .valuesDataType(DataType::INT32)
                              .offsetsDataType(DataType::UINT32)
                              .maxValuesPerRow(3)
                              .build();

    NetworkOutput::Builder().network(network).name("label_values").inputTensor(labels.getValues()).dataType(DataType::INT32).build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    for (Event& event : initDoneEvents) {
        event.synchronize();
    }

    EXPECT_TRUE(placed->hasNetworkInput("labels"));
    EXPECT_FALSE(placed->hasNetworkInput("labels.values"));
    EXPECT_FALSE(placed->hasNetworkInput("labels.offsets"));

    std::vector<std::string> networkInputNames = placed->getNetworkInputNames();
    EXPECT_EQ(std::set<std::string>(networkInputNames.begin(), networkInputNames.end()), (std::set<std::string>{"labels"}));
}

TEST(RaggedNetworkInputApi, FlattenedTensorMapSubmissionIsRejectedButLogicalBatchPublishesRuntimeCache) {
    constexpr uint32_t batchSize = 2;
    constexpr uint64_t maxValuesPerRow = 3;
    constexpr uint64_t maxTotalValues = batchSize * maxValuesPerRow;
    constexpr uint64_t inputWidth = 3;
    constexpr uint64_t outputWidth = 2;
    Network network("ragged_network_input_flattened_submission_rejected");

    RaggedTensor labels = RaggedNetworkInput::Builder()
                              .network(network)
                              .name("labels")
                              .valuesDataType(DataType::FP32)
                              .offsetsDataType(DataType::UINT32)
                              .trailingDimensions({inputWidth})
                              .maxValuesPerRow(maxValuesPerRow)
                              .build();
    FullyConnected projection = FullyConnected::Builder()
                                    .network(network)
                                    .featureInput(labels)
                                    .numOutputFeatures(outputWidth)
                                    .weightsDataType(DataType::FP32)
                                    .computeDataType(DataType::FP32)
                                    .outputDataType(DataType::FP32)
                                    .noActivation()
                                    .build();
    ASSERT_TRUE(projection.getRaggedFeatureOutput().has_value());

    NetworkOutput::Builder()
        .network(network)
        .name("projected_values")
        .inputTensor(projection.getRaggedFeatureOutput()->getValues())
        .dataType(DataType::FP32)
        .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    ASSERT_NE(placed, nullptr);
    for (Event& event : initDoneEvents) event.synchronize();

    const ThorImplementation::TensorPlacement cpuPlacement(
        ThorImplementation::TensorPlacement::MemDevices::CPU);
    ThorImplementation::Tensor values(
        cpuPlacement,
        ThorImplementation::TensorDescriptor(DataType::FP32, {maxTotalValues, inputWidth}));
    ThorImplementation::Tensor offsets(
        cpuPlacement, ThorImplementation::TensorDescriptor(DataType::UINT32, {batchSize + 1}));
    float* valuesPtr = values.getMemPtr<float>();
    for (uint64_t i = 0; i < maxTotalValues * inputWidth; ++i) {
        valuesPtr[i] = static_cast<float>(i + 1) * 0.1f;
    }
    uint32_t* offsetsPtr = offsets.getMemPtr<uint32_t>();
    offsetsPtr[0] = 0;
    offsetsPtr[1] = 1;
    offsetsPtr[2] = 3;

    // The ragged input's physical values NetworkInput cannot be fed directly, bypassing its row partition.
    const Batch flattened(std::map<std::string, ThorImplementation::Tensor>{
        {"labels.values", values},
        {"labels.offsets", offsets},
    });
    EXPECT_THROW((void)placed->infer(flattened), std::logic_error);

    // FullyConnected requires the host-known active count to choose its packed-row
    // capacity bucket. Successful logical inference therefore proves that offsets
    // materialization republished the cache before downstream host dispatch.
    Batch logicalBatch;
    ThorImplementation::RowPartitionRuntime logicalPartition(
        offsets,
        ThorImplementation::RowPartitionDescriptor(batchSize, maxTotalValues, DataType::UINT32, 3));
    logicalBatch.insert("labels", ThorImplementation::RaggedTensor(values, logicalPartition));
    std::map<std::string, ThorImplementation::Tensor> logicalOutputs;
    ASSERT_NO_THROW(logicalOutputs = placed->infer(logicalBatch));
    ASSERT_TRUE(logicalOutputs.contains("projected_values"));
    EXPECT_EQ(logicalOutputs.at("projected_values").getDescriptor().getDimensions(),
              (std::vector<uint64_t>{maxTotalValues, outputWidth}));

    // RP7: this host-extent-only graph has no physical partition tensor at all.
    EXPECT_EQ(placed->getStampedNetwork(0).getNamedInput("labels.offsets"), nullptr);
    EXPECT_EQ(placed->getStampedNetwork(0).getManagedPartitionOffsetsInputForTest(
                  labels.getRowPartitionId()),
              nullptr);
    EXPECT_EQ(placed->getStampedNetwork(0).getManagedPartitionActiveCountInputForTest(
                  labels.getRowPartitionId()),
              nullptr);

    // Deliberately poison the caller's device offsets payload while retaining the
    // authoritative host partition. A HOST_EXTENT-only graph must not read those
    // device bytes or manufacture a hidden [B+1] input.
    const ThorImplementation::TensorPlacement gpuPlacement(
        ThorImplementation::TensorPlacement::MemDevices::GPU, 0);
    Stream uploadStream(0);
    ThorImplementation::Tensor gpuValues(gpuPlacement, values.getDescriptor());
    gpuValues.copyFromAsync(values, uploadStream);
    ThorImplementation::Tensor poisonOffsetsCpu(
        cpuPlacement, ThorImplementation::TensorDescriptor(DataType::UINT32, {batchSize + 1}));
    uint32_t* poisonPtr = poisonOffsetsCpu.getMemPtr<uint32_t>();
    poisonPtr[0] = 0;
    poisonPtr[1] = 5;
    poisonPtr[2] = 5;
    ThorImplementation::Tensor gpuOffsets(gpuPlacement, poisonOffsetsCpu.getDescriptor());
    gpuOffsets.copyFromAsync(poisonOffsetsCpu, uploadStream);
    uploadStream.synchronize();

    ThorImplementation::RowPartitionRuntime gpuPartition(
        gpuOffsets, labels.getDescriptorForPlacement(batchSize).getRowPartition());
    gpuPartition.setHostOffsets({0, 1, 3});
    Batch poisonedDeviceOffsetsBatch;
    poisonedDeviceOffsetsBatch.insert(
        "labels", ThorImplementation::RaggedTensor(gpuValues, gpuPartition));
    std::map<std::string, ThorImplementation::Tensor> managedOutputs;
    ASSERT_NO_THROW(managedOutputs = placed->infer(poisonedDeviceOffsetsBatch));
    ASSERT_TRUE(managedOutputs.contains("projected_values"));
}


TEST(RaggedNetworkInputApi, HostExtentOnlyChainDoesNotMaterializeDevicePartitionInputs) {
    constexpr uint32_t batchSize = 2;
    constexpr uint64_t maxTotalValues = batchSize * 3;
    constexpr uint64_t inputWidth = 3;
    constexpr uint64_t hiddenWidth = 4;
    constexpr uint64_t outputWidth = 2;

    Network network("ragged_network_input_host_extent_only_chain");
    RaggedTensor input = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("tokens")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT32)
                             .trailingDimensions({inputWidth})
                             .maxValuesPerRow(3)
                             .build();

    FullyConnected first = FullyConnected::Builder()
                               .network(network)
                               .featureInput(input)
                               .numOutputFeatures(hiddenWidth)
                               .weightsDataType(DataType::FP32)
                               .computeDataType(DataType::FP32)
                               .outputDataType(DataType::FP32)
                               .noActivation()
                               .build();
    ASSERT_TRUE(first.getRaggedFeatureOutput().has_value());

    FullyConnected second = FullyConnected::Builder()
                                .network(network)
                                .featureInput(first.getRaggedFeatureOutput().value())
                                .numOutputFeatures(outputWidth)
                                .weightsDataType(DataType::FP32)
                                .computeDataType(DataType::FP32)
                                .outputDataType(DataType::FP32)
                                .noActivation()
                                .build();
    ASSERT_TRUE(second.getRaggedFeatureOutput().has_value());

    NetworkOutput::Builder()
        .network(network)
        .name("projected_values")
        .inputTensor(second.getRaggedFeatureOutput()->getValues())
        .dataType(DataType::FP32)
        .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    ASSERT_NE(placed, nullptr);
    for (Event& event : initDoneEvents) event.synchronize();

    // RP6B HOST_EXTENT is host metadata carried by the packed values input. A
    // graph whose only partition consumers are packed GEMM stages must not
    // allocate either GPU representation of the partition.
    const auto& stamp = placed->getStampedNetwork(0);
    EXPECT_EQ(stamp.getManagedPartitionOffsetsInputForTest(input.getRowPartitionId()), nullptr);
    EXPECT_EQ(stamp.getManagedPartitionActiveCountInputForTest(input.getRowPartitionId()), nullptr);

    const ThorImplementation::TensorPlacement cpuPlacement(
        ThorImplementation::TensorPlacement::MemDevices::CPU);
    ThorImplementation::Tensor values(
        cpuPlacement,
        ThorImplementation::TensorDescriptor(DataType::FP32, {maxTotalValues, inputWidth}));
    ThorImplementation::Tensor offsets(
        cpuPlacement, ThorImplementation::TensorDescriptor(DataType::UINT32, {batchSize + 1}));
    float* valuesPtr = values.getMemPtr<float>();
    for (uint64_t i = 0; i < maxTotalValues * inputWidth; ++i)
        valuesPtr[i] = static_cast<float>(i + 1) * 0.1f;
    uint32_t* offsetsPtr = offsets.getMemPtr<uint32_t>();
    offsetsPtr[0] = 0;
    offsetsPtr[1] = 1;
    offsetsPtr[2] = 3;

    ThorImplementation::RowPartitionRuntime partition(
        offsets,
        ThorImplementation::RowPartitionDescriptor(batchSize, maxTotalValues, DataType::UINT32, 3));
    Batch batch;
    batch.insert("tokens", ThorImplementation::RaggedTensor(values, partition));

    std::map<std::string, ThorImplementation::Tensor> outputs;
    ASSERT_NO_THROW(outputs = placed->infer(batch));
    ASSERT_TRUE(outputs.contains("projected_values"));
    EXPECT_EQ(outputs.at("projected_values").getDescriptor().getDimensions(),
              (std::vector<uint64_t>{maxTotalValues, outputWidth}));

    // The second FullyConnected can select its packed-row bucket only if the
    // first partition-preserving output republished the authoritative host
    // partition before notifying downstream execution.
    EXPECT_EQ(stamp.getManagedPartitionOffsetsInputForTest(input.getRowPartitionId()), nullptr);
    EXPECT_EQ(stamp.getManagedPartitionActiveCountInputForTest(input.getRowPartitionId()), nullptr);
}


TEST(RaggedNetworkInputApi, DeviceActiveCountConsumerMaterializesOnlyManagedScalar) {
    constexpr uint32_t batchSize = 2;
    constexpr uint64_t maxTotalValues = 5;
    Network network("ragged_network_input_active_count_only");

    RaggedTensor input = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("tokens")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT32)
                             .trailingDimensions({3})
                             .maxValuesPerRow(3)
                             .build();
    FiniteCheck checked = FiniteCheck::Builder()
                              .network(network)
                              .featureInput(input)
                              .tensorLabel("tokens")
                              .enabled(false)
                              .build();
    ASSERT_TRUE(checked.getRaggedFeatureOutput().has_value());
    NetworkOutput::Builder()
        .network(network)
        .name("checked_values")
        .inputTensor(checked.getRaggedFeatureOutput()->getValues())
        .dataType(DataType::FP32)
        .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    ASSERT_NE(placed, nullptr);
    for (Event& event : initDoneEvents) event.synchronize();

    const auto& stamp = placed->getStampedNetwork(0);
    EXPECT_EQ(stamp.getManagedPartitionOffsetsInputForTest(input.getRowPartitionId()), nullptr);
    auto activeCount = stamp.getManagedPartitionActiveCountInputForTest(input.getRowPartitionId());
    ASSERT_NE(activeCount, nullptr);
    ASSERT_TRUE(activeCount->getFeatureOutput().has_value());
    EXPECT_EQ(activeCount->getFeatureOutput()->getDimensions(), (std::vector<uint64_t>{1}));
    EXPECT_EQ(activeCount->getFeatureOutput()->getDataType(), DataType::UINT32);
}

TEST(RaggedNetworkInputApi, FusedFullyConnectedMaterializesManagedActiveCountWithoutFullOffsets) {
    constexpr uint32_t batchSize = 2;
    constexpr uint64_t maxTotalValues = batchSize * 3;
    Network network("ragged_network_input_fused_fc_active_count");

    RaggedTensor input = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("tokens")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT32)
                             .trailingDimensions({3})
                             .maxValuesPerRow(3)
                             .build();
    // Bias fusion requires the managed active count while preserving the
    // established ragged FullyConnected supported-feature contract.
    FullyConnected projection = FullyConnected::Builder()
                                    .network(network)
                                    .featureInput(input)
                                    .numOutputFeatures(4)
                                    .hasBias(true)
                                    .weightsDataType(DataType::FP32)
                                    .computeDataType(DataType::FP32)
                                    .outputDataType(DataType::FP32)
                                    .noActivation()
                                    .build();
    ASSERT_TRUE(projection.getRaggedFeatureOutput().has_value());
    NetworkOutput::Builder()
        .network(network)
        .name("projected_values")
        .inputTensor(projection.getRaggedFeatureOutput()->getValues())
        .dataType(DataType::FP32)
        .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    ASSERT_NE(placed, nullptr);
    for (Event& event : initDoneEvents) event.synchronize();

    const auto& stamp = placed->getStampedNetwork(0);
    EXPECT_EQ(stamp.getManagedPartitionOffsetsInputForTest(input.getRowPartitionId()), nullptr);
    auto activeCount = stamp.getManagedPartitionActiveCountInputForTest(input.getRowPartitionId());
    ASSERT_NE(activeCount, nullptr);
    ASSERT_TRUE(activeCount->getFeatureOutput().has_value());
    EXPECT_EQ(activeCount->getFeatureOutput()->getDimensions(), (std::vector<uint64_t>{1}));
    EXPECT_EQ(activeCount->getFeatureOutput()->getDataType(), DataType::UINT32);

    const ThorImplementation::TensorPlacement cpuPlacement(
        ThorImplementation::TensorPlacement::MemDevices::CPU);
    ThorImplementation::Tensor values(
        cpuPlacement, ThorImplementation::TensorDescriptor(DataType::FP32, {maxTotalValues, 3}));
    ThorImplementation::Tensor offsets(
        cpuPlacement, ThorImplementation::TensorDescriptor(DataType::UINT32, {batchSize + 1}));
    float* valuesPtr = values.getMemPtr<float>();
    for (uint64_t i = 0; i < maxTotalValues * 3; ++i) valuesPtr[i] = static_cast<float>(i + 1) * 0.1f;
    uint32_t* offsetsPtr = offsets.getMemPtr<uint32_t>();
    offsetsPtr[0] = 0;
    offsetsPtr[1] = 1;
    offsetsPtr[2] = 3;

    ThorImplementation::RowPartitionRuntime partition(
        offsets, ThorImplementation::RowPartitionDescriptor(batchSize, maxTotalValues, DataType::UINT32, 3));
    Batch batch;
    batch.insert("tokens", ThorImplementation::RaggedTensor(values, partition));
    std::map<std::string, ThorImplementation::Tensor> outputs;
    ASSERT_NO_THROW(outputs = placed->infer(batch));
    ASSERT_TRUE(outputs.contains("projected_values"));
}


TEST(RaggedNetworkInputApi, RaggedCustomLossForwardAndBackwardUseManagedActiveCountWithoutFullOffsets) {
    constexpr uint32_t batchSize = 3;
    constexpr uint64_t maxTotalValues = 8;
    Network network("ragged_custom_loss_active_count_only");

    RaggedTensor predictions = RaggedNetworkInput::Builder()
                                   .network(network)
                                   .name("predictions")
                                   .valuesDataType(DataType::FP32)
                                   .offsetsDataType(DataType::UINT64)
                                   .trailingDimensions({2})
                                   .maxValuesPerRow(4)
                                   .build();
    RaggedTensor labels = RaggedNetworkInput::Builder()
                              .network(network)
                              .name("labels")
                              .valuesDataType(DataType::FP32)
                              .trailingDimensions({2})
                              .partition(predictions)
                              .build();
    MAE loss = MAE::Builder()
                   .network(network)
                   .predictions(predictions)
                   .labels(labels)
                   .reportsRawLoss()
                   .build();
    const RaggedTensor rawLoss = loss.getRaggedLoss();
    NetworkOutput::Builder()
        .network(network)
        .name("raw_loss_values")
        .inputTensor(rawLoss.getValues())
        .dataType(DataType::FP32)
        .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/false);
    ASSERT_NE(placed, nullptr);
    for (Event& event : initDoneEvents) event.synchronize();

    const auto& stamp = placed->getStampedNetwork(0);
    const auto requirements = stamp.getExternalRowPartitionRequirementsForTest(predictions.getRowPartitionId());
    ASSERT_TRUE(requirements.has_value());
    EXPECT_EQ(requirements.value(), ThorImplementation::RaggedPartitionRequirement::DEVICE_ACTIVE_COUNT);
    EXPECT_EQ(stamp.getManagedPartitionOffsetsInputForTest(predictions.getRowPartitionId()), nullptr);
    auto activeCount = stamp.getManagedPartitionActiveCountInputForTest(predictions.getRowPartitionId());
    ASSERT_NE(activeCount, nullptr);
    ASSERT_TRUE(activeCount->getFeatureOutput().has_value());
    EXPECT_EQ(activeCount->getFeatureOutput()->getDimensions(), (std::vector<uint64_t>{1}));
    EXPECT_EQ(activeCount->getFeatureOutput()->getDataType(), DataType::UINT64);
}

TEST(RaggedNetworkInputApi, BiasedFullyConnectedTrainingKeepsBackwardFullOffsetsRequirement) {
    constexpr uint32_t batchSize = 2;
    Network network("ragged_biased_fc_training_full_offsets");

    RaggedTensor input = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("tokens")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT32)
                             .trailingDimensions({3})
                             .maxValuesPerRow(4)
                             .build();
    auto optimizer = Sgd::Builder().initialLearningRate(0.01f).decay(0.0f).momentum(0.0f).build();
    FullyConnected projection = FullyConnected::Builder()
                                    .network(network)
                                    .featureInput(input)
                                    .numOutputFeatures(4)
                                    .hasBias(true)
                                    .weightsDataType(DataType::FP32)
                                    .computeDataType(DataType::FP32)
                                    .outputDataType(DataType::FP32)
                                    .weightsOptimizer(optimizer)
                                    .biasesOptimizer(optimizer)
                                    .noActivation()
                                    .build();
    ASSERT_TRUE(projection.getRaggedFeatureOutput().has_value());
    EXPECT_EQ(projection.getRaggedPartitionRequirementForPlacement(input.getOffsets(), /*inferenceOnly=*/false),
              ThorImplementation::RaggedPartitionRequirement::HOST_EXTENT |
                  ThorImplementation::RaggedPartitionRequirement::DEVICE_OFFSETS);
    NetworkOutput::Builder()
        .network(network)
        .name("projected_values")
        .inputTensor(projection.getRaggedFeatureOutput()->getValues())
        .dataType(DataType::FP32)
        .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/false);
    ASSERT_NE(placed, nullptr);
    for (Event& event : initDoneEvents) event.synchronize();

    const auto& stamp = placed->getStampedNetwork(0);
    const auto requirements = stamp.getExternalRowPartitionRequirementsForTest(input.getRowPartitionId());
    ASSERT_TRUE(requirements.has_value());
    EXPECT_EQ(requirements.value(),
              ThorImplementation::RaggedPartitionRequirement::HOST_EXTENT |
                  ThorImplementation::RaggedPartitionRequirement::DEVICE_OFFSETS);
    EXPECT_EQ(stamp.getManagedPartitionActiveCountInputForTest(input.getRowPartitionId()), nullptr);
    auto offsets = stamp.getManagedPartitionOffsetsInputForTest(input.getRowPartitionId());
    ASSERT_NE(offsets, nullptr);
    ASSERT_TRUE(offsets->getFeatureOutput().has_value());
    EXPECT_EQ(offsets->getFeatureOutput()->getDimensions(), (std::vector<uint64_t>{batchSize + 1}));
}

TEST(RaggedNetworkInputApi, FullyConnectedOutputDropoutMaterializesManagedActiveCountWithoutFullOffsets) {
    constexpr uint32_t batchSize = 2;
    constexpr uint64_t maxTotalValues = batchSize * 3;
    Network network("ragged_network_input_fc_output_dropout_active_count");

    RaggedTensor input = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("tokens")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT32)
                             .trailingDimensions({3})
                             .maxValuesPerRow(3)
                             .build();
    FullyConnected projection = FullyConnected::Builder()
                                    .network(network)
                                    .featureInput(input)
                                    .numOutputFeatures(4)
                                    .hasBias(false)
                                    .weightsDataType(DataType::FP32)
                                    .computeDataType(DataType::FP32)
                                    .outputDataType(DataType::FP32)
                                    .noActivation()
                                    .outputDropoutProbability(0.25f)
                                    .outputDropoutSeed(12345)
                                    .build();
    ASSERT_TRUE(projection.getRaggedFeatureOutput().has_value());
    NetworkOutput::Builder()
        .network(network)
        .name("projected_values")
        .inputTensor(projection.getRaggedFeatureOutput()->getValues())
        .dataType(DataType::FP32)
        .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    ASSERT_NE(placed, nullptr);
    for (Event& event : initDoneEvents) event.synchronize();

    const auto& stamp = placed->getStampedNetwork(0);
    EXPECT_EQ(stamp.getManagedPartitionOffsetsInputForTest(input.getRowPartitionId()), nullptr);
    auto activeCount = stamp.getManagedPartitionActiveCountInputForTest(input.getRowPartitionId());
    ASSERT_NE(activeCount, nullptr);
    ASSERT_TRUE(activeCount->getFeatureOutput().has_value());
    EXPECT_EQ(activeCount->getFeatureOutput()->getDimensions(), (std::vector<uint64_t>{1}));
    EXPECT_EQ(activeCount->getFeatureOutput()->getDataType(), DataType::UINT32);
}

TEST(RaggedNetworkInputApi, RMSNormEpilogueMaterializesManagedActiveCountWithoutFullOffsets) {
    constexpr uint32_t batchSize = 2;
    constexpr uint64_t maxTotalValues = batchSize * 3;
    Network network("ragged_network_input_rmsnorm_epilogue_active_count");

    RaggedTensor input = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("tokens")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT32)
                             .trailingDimensions({3})
                             .maxValuesPerRow(3)
                             .build();
    ThorImplementation::Expression normalized = RMSNorm::epilogueInput(DataType::FP32, DataType::FP32);
    RMSNorm rmsNorm = RMSNorm::Builder()
                          .network(network)
                          .featureInput(input)
                          .normalizedShape({3})
                          .parameterDataType(DataType::FP32)
                          .epilogue(normalized + ThorImplementation::Expression(0.25))
                          .build();
    ASSERT_TRUE(rmsNorm.getRaggedFeatureOutput().has_value());
    NetworkOutput::Builder()
        .network(network)
        .name("normalized_values")
        .inputTensor(rmsNorm.getRaggedFeatureOutput()->getValues())
        .dataType(DataType::FP32)
        .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    ASSERT_NE(placed, nullptr);
    for (Event& event : initDoneEvents) event.synchronize();

    const auto& stamp = placed->getStampedNetwork(0);
    EXPECT_EQ(stamp.getManagedPartitionOffsetsInputForTest(input.getRowPartitionId()), nullptr);
    auto activeCount = stamp.getManagedPartitionActiveCountInputForTest(input.getRowPartitionId());
    ASSERT_NE(activeCount, nullptr);
    ASSERT_TRUE(activeCount->getFeatureOutput().has_value());
    EXPECT_EQ(activeCount->getFeatureOutput()->getDimensions(), (std::vector<uint64_t>{1}));
    EXPECT_EQ(activeCount->getFeatureOutput()->getDataType(), DataType::UINT32);
}


TEST(RaggedNetworkInputApi, PartitionPreservingValuewiseUtilitiesShareManagedActiveCountWithoutFullOffsets) {
    constexpr uint32_t batchSize = 2;
    constexpr uint64_t maxTotalValues = 6;
    Network network("ragged_valuewise_utility_active_count_physicalization");

    RaggedTensor input = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("tokens")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT32)
                             .trailingDimensions({2, 4})
                             .maxValuesPerRow(4)
                             .build();
    TypeConverter converted = TypeConverter::Builder()
                                  .network(network)
                                  .featureInput(input)
                                  .newDataType(DataType::BF16)
                                  .build();
    ASSERT_TRUE(converted.getRaggedFeatureOutput().has_value());
    Slice sliced = Slice::Builder()
                       .network(network)
                       .featureInput(converted.getRaggedFeatureOutput().value())
                       .axis(1)
                       .start(1)
                       .length(2)
                       .build();
    ASSERT_TRUE(sliced.getRaggedFeatureOutput().has_value());
    Transpose left = Transpose::Builder()
                         .network(network)
                         .featureInput(sliced.getRaggedFeatureOutput().value())
                         .outputDataType(DataType::BF16)
                         .build();
    Transpose right = Transpose::Builder()
                          .network(network)
                          .featureInput(sliced.getRaggedFeatureOutput().value())
                          .outputDataType(DataType::BF16)
                          .build();
    ASSERT_TRUE(left.getRaggedFeatureOutput().has_value());
    ASSERT_TRUE(right.getRaggedFeatureOutput().has_value());
    Add sum = Add::Builder()
                  .network(network)
                  .left(left.getRaggedFeatureOutput().value())
                  .right(right.getRaggedFeatureOutput().value())
                  .build();
    ASSERT_TRUE(sum.getRaggedFeatureOutput().has_value());
    NetworkOutput::Builder()
        .network(network)
        .name("sum_values")
        .inputTensor(sum.getRaggedFeatureOutput()->getValues())
        .dataType(DataType::BF16)
        .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    ASSERT_NE(placed, nullptr);
    for (Event& event : initDoneEvents) event.synchronize();

    const auto& stamp = placed->getStampedNetwork(0);
    EXPECT_EQ(stamp.getManagedPartitionOffsetsInputForTest(input.getRowPartitionId()), nullptr);
    auto activeCount = stamp.getManagedPartitionActiveCountInputForTest(input.getRowPartitionId());
    ASSERT_NE(activeCount, nullptr);
    ASSERT_TRUE(activeCount->getFeatureOutput().has_value());
    EXPECT_EQ(activeCount->getFeatureOutput()->getDimensions(), (std::vector<uint64_t>{1}));
    EXPECT_EQ(activeCount->getFeatureOutput()->getDataType(), DataType::UINT32);
}

TEST(RaggedNetworkInputApi, LogicalRaggedOutputDoesNotPromotePartitionToHostExtent) {
    constexpr uint32_t batchSize = 2;
    constexpr uint64_t maxTotalValues = 6;
    Network network("ragged_logical_output_no_partition_promotion");

    RaggedTensor input = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("tokens")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT32)
                             .trailingDimensions({3})
                             .maxValuesPerRow(4)
                             .build();
    (void)RaggedNetworkOutput::Builder()
        .network(network)
        .name("tokens_out")
        .inputTensor(input)
        .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    ASSERT_NE(placed, nullptr);
    for (Event& event : initDoneEvents) event.synchronize();

    const auto& stamp = placed->getStampedNetwork(0);
    const auto requirements = stamp.getExternalRowPartitionRequirementsForTest(input.getRowPartitionId());
    ASSERT_TRUE(requirements.has_value());
    EXPECT_EQ(requirements.value(), ThorImplementation::RaggedPartitionRequirement::NONE);
    EXPECT_EQ(stamp.getManagedPartitionActiveCountInputForTest(input.getRowPartitionId()), nullptr);
    EXPECT_EQ(stamp.getManagedPartitionOffsetsInputForTest(input.getRowPartitionId()), nullptr);

    const std::vector<uint64_t> expectedOffsets{0, 2, 5};
    std::map<std::string, InferenceOutputValue> outputs;
    ASSERT_NO_THROW(outputs = placed->inferLogical(makeFp32RaggedBatch("tokens", input, expectedOffsets)));
    ASSERT_TRUE(outputs.contains("tokens_out"));
    ASSERT_TRUE(std::holds_alternative<ThorImplementation::RaggedTensor>(outputs.at("tokens_out")));
    const ThorImplementation::RaggedTensor& output =
        std::get<ThorImplementation::RaggedTensor>(outputs.at("tokens_out"));
    EXPECT_EQ(output.getHostOffsetsIfAvailable(), std::optional<std::vector<uint64_t>>(expectedOffsets));
}

TEST(RaggedNetworkInputApi, ValuesOnlyGraphDoesNotMaterializeAnyPartitionRepresentation) {
    constexpr uint32_t batchSize = 2;
    constexpr uint64_t maxTotalValues = 6;
    Network network("ragged_values_only_no_partition_physicalization");

    RaggedTensor input = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("tokens")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT32)
                             .trailingDimensions({3})
                             .maxValuesPerRow(4)
                             .build();
    NetworkOutput::Builder()
        .network(network)
        .name("values")
        .inputTensor(input.getValues())
        .dataType(DataType::FP32)
        .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    ASSERT_NE(placed, nullptr);
    for (Event& event : initDoneEvents) event.synchronize();

    const auto& stamp = placed->getStampedNetwork(0);
    const auto requirements = stamp.getExternalRowPartitionRequirementsForTest(input.getRowPartitionId());
    ASSERT_TRUE(requirements.has_value());
    EXPECT_EQ(requirements.value(), ThorImplementation::RaggedPartitionRequirement::NONE);
    EXPECT_EQ(stamp.getManagedPartitionActiveCountInputForTest(input.getRowPartitionId()), nullptr);
    EXPECT_EQ(stamp.getManagedPartitionOffsetsInputForTest(input.getRowPartitionId()), nullptr);

    std::map<std::string, ThorImplementation::Tensor> outputs;
    ASSERT_NO_THROW(outputs = placed->infer(makeFp32RaggedBatch("tokens", input, {0, 2, 5})));
    EXPECT_TRUE(outputs.contains("values"));
}

TEST(RaggedNetworkInputApi, MetadataOnlyPartitionPreservingChainCarriesHostExtentWithoutDevicePartitionInputs) {
    constexpr uint32_t batchSize = 2;
    constexpr uint64_t maxTotalValues = batchSize * 4;
    Network network("ragged_metadata_alias_host_extent_closure");

    RaggedTensor input = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("tokens")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT32)
                             .trailingDimensions({2, 2, 2})
                             .maxValuesPerRow(4)
                             .build();
    Reshape reshaped = Reshape::Builder()
                           .network(network)
                           .featureInput(input)
                           .newDimensions({4, 2})
                           .build();
    ASSERT_TRUE(reshaped.getRaggedFeatureOutput().has_value());
    Flatten flattened = Flatten::Builder()
                            .network(network)
                            .featureInput(reshaped.getRaggedFeatureOutput().value())
                            .numOutputDimensions(1)
                            .build();
    ASSERT_TRUE(flattened.getRaggedFeatureOutput().has_value());
    StopGradient stopped = StopGradient::Builder()
                               .network(network)
                               .featureInput(flattened.getRaggedFeatureOutput().value())
                               .build();
    ASSERT_TRUE(stopped.getRaggedFeatureOutput().has_value());
    ScaleGradient scaled = ScaleGradient::Builder()
                               .network(network)
                               .featureInput(stopped.getRaggedFeatureOutput().value())
                               .scale(0.5f)
                               .build();
    ASSERT_TRUE(scaled.getRaggedFeatureOutput().has_value());
    FullyConnected projected = FullyConnected::Builder()
                                   .network(network)
                                   .featureInput(scaled.getRaggedFeatureOutput().value())
                                   .numOutputFeatures(3)
                                   .hasBias(false)
                                   .weightsDataType(DataType::FP32)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(DataType::FP32)
                                   .noActivation()
                                   .build();
    ASSERT_TRUE(projected.getRaggedFeatureOutput().has_value());
    NetworkOutput::Builder()
        .network(network)
        .name("projected_values")
        .inputTensor(projected.getRaggedFeatureOutput()->getValues())
        .dataType(DataType::FP32)
        .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    ASSERT_NE(placed, nullptr);
    for (Event& event : initDoneEvents) event.synchronize();

    const auto& stamp = placed->getStampedNetwork(0);
    const auto requirements = stamp.getExternalRowPartitionRequirementsForTest(input.getRowPartitionId());
    ASSERT_TRUE(requirements.has_value());
    EXPECT_EQ(requirements.value(), ThorImplementation::RaggedPartitionRequirement::HOST_EXTENT);
    EXPECT_EQ(stamp.getManagedPartitionActiveCountInputForTest(input.getRowPartitionId()), nullptr);
    EXPECT_EQ(stamp.getManagedPartitionOffsetsInputForTest(input.getRowPartitionId()), nullptr);

    std::map<std::string, ThorImplementation::Tensor> outputs;
    ASSERT_NO_THROW(outputs = placed->infer(makeFp32RaggedBatch("tokens", input, {0, 2, 5})));
    EXPECT_TRUE(outputs.contains("projected_values"));
}

TEST(RaggedNetworkInputApi, HostExtentAndActiveCountCompositionMaterializesOnlyManagedScalar) {
    constexpr uint32_t batchSize = 2;
    constexpr uint64_t maxTotalValues = batchSize * 5;
    Network network("ragged_host_and_active_count_closure");

    RaggedTensor input = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("tokens")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT32)
                             .trailingDimensions({4})
                             .maxValuesPerRow(5)
                             .build();
    FullyConnected projected = FullyConnected::Builder()
                                   .network(network)
                                   .featureInput(input)
                                   .numOutputFeatures(4)
                                   .hasBias(false)
                                   .weightsDataType(DataType::FP32)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(DataType::FP32)
                                   .noActivation()
                                   .build();
    ASSERT_TRUE(projected.getRaggedFeatureOutput().has_value());
    RMSNorm normalized = RMSNorm::Builder()
                             .network(network)
                             .featureInput(projected.getRaggedFeatureOutput().value())
                             .normalizedShape({4})
                             .parameterDataType(DataType::FP32)
                             .build();
    ASSERT_TRUE(normalized.getRaggedFeatureOutput().has_value());
    FiniteCheck checked = FiniteCheck::Builder()
                              .network(network)
                              .featureInput(normalized.getRaggedFeatureOutput().value())
                              .tensorLabel("normalized")
                              .enabled(false)
                              .build();
    ASSERT_TRUE(checked.getRaggedFeatureOutput().has_value());
    NetworkOutput::Builder()
        .network(network)
        .name("checked_values")
        .inputTensor(checked.getRaggedFeatureOutput()->getValues())
        .dataType(DataType::FP32)
        .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    ASSERT_NE(placed, nullptr);
    for (Event& event : initDoneEvents) event.synchronize();

    const auto& stamp = placed->getStampedNetwork(0);
    const auto requirements = stamp.getExternalRowPartitionRequirementsForTest(input.getRowPartitionId());
    ASSERT_TRUE(requirements.has_value());
    EXPECT_EQ(requirements.value(),
              ThorImplementation::RaggedPartitionRequirement::HOST_EXTENT |
                  ThorImplementation::RaggedPartitionRequirement::DEVICE_ACTIVE_COUNT);
    auto activeCount = stamp.getManagedPartitionActiveCountInputForTest(input.getRowPartitionId());
    ASSERT_NE(activeCount, nullptr);
    EXPECT_EQ(stamp.getManagedPartitionOffsetsInputForTest(input.getRowPartitionId()), nullptr);
    ASSERT_TRUE(activeCount->getFeatureOutput().has_value());
    EXPECT_EQ(activeCount->getFeatureOutput()->getDimensions(), (std::vector<uint64_t>{1}));

    std::map<std::string, ThorImplementation::Tensor> outputs;
    ASSERT_NO_THROW(outputs = placed->infer(makeFp32RaggedBatch("tokens", input, {0, 2, 5})));
    EXPECT_TRUE(outputs.contains("checked_values"));
}

TEST(RaggedNetworkInputApi, FullOffsetsOnlyConsumerDoesNotMaterializeRedundantActiveCount) {
    constexpr uint32_t batchSize = 2;
    constexpr uint64_t maxTotalValues = 7;
    Network network("ragged_offsets_only_closure");

    RaggedTensor input = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("tokens")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT32)
                             .trailingDimensions({4})
                             .maxValuesPerRow(5)
                             .build();
    SegmentedSoftmax segmented = SegmentedSoftmax::Builder()
                                     .network(network)
                                     .featureInput(input)
                                     .build();
    NetworkOutput::Builder()
        .network(network)
        .name("segmented_values")
        .inputTensor(segmented.getRaggedFeatureOutput().getValues())
        .dataType(DataType::FP32)
        .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    ASSERT_NE(placed, nullptr);
    for (Event& event : initDoneEvents) event.synchronize();

    auto& stamp = placed->getStampedNetwork(0);
    const auto requirements = stamp.getExternalRowPartitionRequirementsForTest(input.getRowPartitionId());
    ASSERT_TRUE(requirements.has_value());
    EXPECT_EQ(requirements.value(), ThorImplementation::RaggedPartitionRequirement::DEVICE_OFFSETS);
    EXPECT_EQ(stamp.getManagedPartitionActiveCountInputForTest(input.getRowPartitionId()), nullptr);
    auto offsets = stamp.getManagedPartitionOffsetsInputForTest(input.getRowPartitionId());
    ASSERT_NE(offsets, nullptr);
    ASSERT_TRUE(offsets->getFeatureOutput().has_value());
    EXPECT_EQ(offsets->getFeatureOutput()->getDimensions(), (std::vector<uint64_t>{batchSize + 1}));

    auto physicalSegmented = std::dynamic_pointer_cast<ThorImplementation::RaggedCustomLayer>(
        stamp.getPhysicalLayerFromApiLayer(segmented.getId()));
    ASSERT_NE(physicalSegmented, nullptr);
    ASSERT_EQ(physicalSegmented->getFeatureInputs().size(), 2u);
    ASSERT_TRUE(physicalSegmented->getFeatureInputs()[1].has_value());
    EXPECT_EQ(physicalSegmented->getFeatureInputs()[1]->getDimensions(),
              (std::vector<uint64_t>{batchSize + 1}));

    std::map<std::string, ThorImplementation::Tensor> outputs;
    ASSERT_NO_THROW(outputs = placed->infer(makeFp32RaggedBatch("tokens", input, {0, 2, 5})));
    EXPECT_TRUE(outputs.contains("segmented_values"));
}

TEST(RaggedNetworkInputApi, MixedPartitionConsumersMaterializeAndRouteScalarAndOffsetsIndependently) {
    constexpr uint32_t batchSize = 2;
    constexpr uint64_t maxTotalValues = batchSize * 5;
    Network network("ragged_mixed_partition_physicalization_closure");

    RaggedTensor input = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("tokens")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT32)
                             .trailingDimensions({4})
                             .maxValuesPerRow(5)
                             .build();

    FullyConnected hostConsumer = FullyConnected::Builder()
                                      .network(network)
                                      .featureInput(input)
                                      .numOutputFeatures(3)
                                      .hasBias(false)
                                      .weightsDataType(DataType::FP32)
                                      .computeDataType(DataType::FP32)
                                      .outputDataType(DataType::FP32)
                                      .noActivation()
                                      .build();
    ASSERT_TRUE(hostConsumer.getRaggedFeatureOutput().has_value());
    FiniteCheck scalarConsumer = FiniteCheck::Builder()
                                     .network(network)
                                     .featureInput(input)
                                     .tensorLabel("tokens")
                                     .enabled(false)
                                     .build();
    ASSERT_TRUE(scalarConsumer.getRaggedFeatureOutput().has_value());
    SegmentedSoftmax offsetsConsumer = SegmentedSoftmax::Builder()
                                           .network(network)
                                           .featureInput(input)
                                           .build();

    NetworkOutput::Builder()
        .network(network)
        .name("host_values")
        .inputTensor(hostConsumer.getRaggedFeatureOutput()->getValues())
        .dataType(DataType::FP32)
        .build();
    NetworkOutput::Builder()
        .network(network)
        .name("scalar_values")
        .inputTensor(scalarConsumer.getRaggedFeatureOutput()->getValues())
        .dataType(DataType::FP32)
        .build();
    NetworkOutput::Builder()
        .network(network)
        .name("offset_values")
        .inputTensor(offsetsConsumer.getRaggedFeatureOutput().getValues())
        .dataType(DataType::FP32)
        .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    ASSERT_NE(placed, nullptr);
    for (Event& event : initDoneEvents) event.synchronize();

    auto& stamp = placed->getStampedNetwork(0);
    const auto requirements = stamp.getExternalRowPartitionRequirementsForTest(input.getRowPartitionId());
    ASSERT_TRUE(requirements.has_value());
    EXPECT_EQ(requirements.value(),
              ThorImplementation::RaggedPartitionRequirement::HOST_EXTENT |
                  ThorImplementation::RaggedPartitionRequirement::DEVICE_ACTIVE_COUNT |
                  ThorImplementation::RaggedPartitionRequirement::DEVICE_OFFSETS);

    auto activeCount = stamp.getManagedPartitionActiveCountInputForTest(input.getRowPartitionId());
    auto offsets = stamp.getManagedPartitionOffsetsInputForTest(input.getRowPartitionId());
    ASSERT_NE(activeCount, nullptr);
    ASSERT_NE(offsets, nullptr);
    ASSERT_TRUE(activeCount->getFeatureOutput().has_value());
    ASSERT_TRUE(offsets->getFeatureOutput().has_value());
    EXPECT_EQ(activeCount->getFeatureOutput()->getDimensions(), (std::vector<uint64_t>{1}));
    EXPECT_EQ(offsets->getFeatureOutput()->getDimensions(), (std::vector<uint64_t>{batchSize + 1}));

    auto physicalOffsetsConsumer = std::dynamic_pointer_cast<ThorImplementation::RaggedCustomLayer>(
        stamp.getPhysicalLayerFromApiLayer(offsetsConsumer.getId()));
    ASSERT_NE(physicalOffsetsConsumer, nullptr);
    ASSERT_EQ(physicalOffsetsConsumer->getFeatureInputs().size(), 2u);
    ASSERT_TRUE(physicalOffsetsConsumer->getFeatureInputs()[1].has_value());
    EXPECT_EQ(physicalOffsetsConsumer->getFeatureInputs()[1]->getDimensions(),
              (std::vector<uint64_t>{batchSize + 1}));

    std::map<std::string, ThorImplementation::Tensor> outputs;
    ASSERT_NO_THROW(outputs = placed->infer(makeFp32RaggedBatch("tokens", input, {0, 2, 5})));
    EXPECT_TRUE(outputs.contains("host_values"));
    EXPECT_TRUE(outputs.contains("scalar_values"));
    EXPECT_TRUE(outputs.contains("offset_values"));
}


TEST(RaggedNetworkInputApi, InternallyCreatedConcatenateValuesOnlyDoesNotMaterializeOutputPartition) {
    constexpr uint32_t batchSize = 3;
    Network network("ragged_internal_concat_values_only");

    RaggedTensor left = RaggedNetworkInput::Builder()
                            .network(network)
                            .name("left")
                            .valuesDataType(DataType::FP32)
                            .offsetsDataType(DataType::UINT32)
                            .trailingDimensions({3})
                            .maxValuesPerRow(3)
                            .build();
    RaggedTensor right = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("right")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT32)
                             .trailingDimensions({3})
                             .maxValuesPerRow(4)
                             .build();
    RaggedSequenceConcatenate concatenate = RaggedSequenceConcatenate::Builder()
                                                  .network(network)
                                                  .featureInput(left)
                                                  .featureInput(right)
                                                  .build();
    const RaggedTensor joined = concatenate.getRaggedFeatureOutput();
    (void)RaggedNetworkOutput::Builder()
        .network(network)
        .name("joined")
        .inputTensor(joined)
        .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    ASSERT_NE(placed, nullptr);
    for (Event& event : initDoneEvents) event.synchronize();

    auto& stamp = placed->getStampedNetwork(0);
    for (const ThorImplementation::RowPartitionId sourcePartition : {left.getRowPartitionId(), right.getRowPartitionId()}) {
        const auto sourceRequirements = stamp.getExternalRowPartitionRequirementsForTest(sourcePartition);
        ASSERT_TRUE(sourceRequirements.has_value());
        EXPECT_EQ(sourceRequirements.value(), ThorImplementation::RaggedPartitionRequirement::HOST_EXTENT);
        EXPECT_EQ(stamp.getManagedPartitionActiveCountInputForTest(sourcePartition), nullptr);
        EXPECT_EQ(stamp.getManagedPartitionOffsetsInputForTest(sourcePartition), nullptr);
    }

    const auto requirements = stamp.getInternalRowPartitionRequirementsForTest(joined.getRowPartitionId());
    ASSERT_TRUE(requirements.has_value());
    EXPECT_EQ(requirements.value(), ThorImplementation::RaggedPartitionRequirement::NONE);
    EXPECT_EQ(stamp.getManagedPartitionActiveCountInputForTest(joined.getRowPartitionId()), nullptr);
    EXPECT_EQ(stamp.getManagedPartitionOffsetsInputForTest(joined.getRowPartitionId()), nullptr);

    auto physicalConcatenate = std::dynamic_pointer_cast<ThorImplementation::RaggedSequenceConcatenate>(
        stamp.getPhysicalLayerFromApiLayer(concatenate.getId()));
    ASSERT_NE(physicalConcatenate, nullptr);
    EXPECT_EQ(physicalConcatenate->getFeatureOutputs().size(), 1u);

    Batch batch = makeFp32RaggedBatch("left", left, {0, 2, 4, 5});
    Batch rightBatch = makeFp32RaggedBatch("right", right, {0, 1, 5, 6});
    batch.insert("right", rightBatch.getRaggedTensor("right"));
    batch.setValidExampleCount(2);
    std::map<std::string, InferenceOutputValue> outputs;
    ASSERT_NO_THROW(outputs = placed->inferLogical(batch));
    EXPECT_EQ(physicalConcatenate->getStagedCopySpanCountForTest(), 4u);
    ASSERT_TRUE(outputs.contains("joined"));
    ASSERT_TRUE(std::holds_alternative<ThorImplementation::RaggedTensor>(outputs.at("joined")));
    const ThorImplementation::RaggedTensor& output =
        std::get<ThorImplementation::RaggedTensor>(outputs.at("joined"));
    EXPECT_EQ(output.getHostOffsetsIfAvailable(),
              std::optional<std::vector<uint64_t>>(std::vector<uint64_t>{0, 3, 9, 11}));
}

TEST(RaggedNetworkInputApi, InternallyCreatedConcatenateCutsARowFarLongerThanTheMeanIntoSeveralSpans) {
    constexpr uint32_t batchSize = 4;
    Network network("ragged_internal_concat_long_row");

    RaggedTensor left = RaggedNetworkInput::Builder()
                            .network(network)
                            .name("left")
                            .valuesDataType(DataType::FP32)
                            .offsetsDataType(DataType::UINT32)
                            .trailingDimensions({3})
                            .maxValuesPerRow(40)
                            .build();
    RaggedTensor right = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("right")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT32)
                             .trailingDimensions({3})
                             .maxValuesPerRow(2)
                             .build();
    RaggedSequenceConcatenate concatenate = RaggedSequenceConcatenate::Builder()
                                                  .network(network)
                                                  .featureInput(left)
                                                  .featureInput(right)
                                                  .build();
    const RaggedTensor joined = concatenate.getRaggedFeatureOutput();
    (void)RaggedNetworkOutput::Builder()
        .network(network)
        .name("joined")
        .inputTensor(joined)
        .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    ASSERT_NE(placed, nullptr);
    for (Event& event : initDoneEvents) event.synchronize();

    auto& stamp = placed->getStampedNetwork(0);
    auto physicalConcatenate = std::dynamic_pointer_cast<ThorImplementation::RaggedSequenceConcatenate>(
        stamp.getPhysicalLayerFromApiLayer(concatenate.getId()));
    ASSERT_NE(physicalConcatenate, nullptr);

    // Row 2 of the left input holds 36 of its 39 values; every other row of either input holds one.
    const std::vector<std::vector<uint64_t>> offsets{{0, 1, 2, 38, 39}, {0, 1, 2, 3, 4}};
    Batch batch = makeFp32RaggedBatch("left", left, offsets[0]);
    Batch rightBatch = makeFp32RaggedBatch("right", right, offsets[1]);
    // Tell the two inputs' values apart.
    constexpr float rightBias = 1000.0f;
    ThorImplementation::Tensor rightValues = rightBatch.getRaggedTensor("right").getValues();
    for (uint64_t i = 0; i < rightValues.getTotalNumElements(); ++i) rightValues.getMemPtr<float>()[i] += rightBias;
    batch.insert("right", rightBatch.getRaggedTensor("right"));
    std::map<std::string, InferenceOutputValue> outputs;
    ASSERT_NO_THROW(outputs = placed->inferLogical(batch));
    // 8 runs of 43 values: a span of the plan holds at most 12 (twice the mean run of 6), so the 36-value row is 3.
    EXPECT_EQ(physicalConcatenate->getStagedCopySpanCountForTest(), 10u);
    ASSERT_TRUE(outputs.contains("joined"));
    ASSERT_TRUE(std::holds_alternative<ThorImplementation::RaggedTensor>(outputs.at("joined")));
    const ThorImplementation::RaggedTensor& output =
        std::get<ThorImplementation::RaggedTensor>(outputs.at("joined"));
    EXPECT_EQ(output.getHostOffsetsIfAvailable(),
              std::optional<std::vector<uint64_t>>(std::vector<uint64_t>{0, 2, 4, 41, 43}));

    // Every row of the output is its left values, then its right values.
    const ThorImplementation::Tensor outputValues = output.getValues();
    const float* joinedValues = outputValues.getMemPtr<float>();
    uint64_t joinedValue = 0;
    uint64_t wrong = 0;
    for (uint32_t row = 0; row < batchSize; ++row) {
        for (uint32_t input = 0; input < 2; ++input) {
            for (uint64_t value = offsets[input][row]; value < offsets[input][row + 1]; ++value, ++joinedValue) {
                for (uint64_t f = 0; f < 3; ++f) {
                    const float expected = static_cast<float>(value * 3 + f + 1) * 0.03125f + (input == 1 ? rightBias : 0.0f);
                    wrong += joinedValues[joinedValue * 3 + f] != expected;
                }
            }
        }
    }
    EXPECT_EQ(joinedValue, 43u);
    EXPECT_EQ(wrong, 0u);
}

TEST(RaggedNetworkInputApi, InternallyCreatedConcatenateKeepsEachQueuedBatchsCopyPlanInItsOwnSlot) {
    constexpr uint32_t batchSize = 4;
    constexpr uint32_t queueDepth = 3;
    Network network("ragged_internal_concat_queued_plans");

    RaggedTensor left = RaggedNetworkInput::Builder()
                            .network(network)
                            .name("left")
                            .valuesDataType(DataType::FP32)
                            .offsetsDataType(DataType::UINT32)
                            .trailingDimensions({3})
                            .maxValuesPerRow(40)
                            .build();
    RaggedTensor right = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("right")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT32)
                             .trailingDimensions({3})
                             .maxValuesPerRow(2)
                             .build();
    RaggedSequenceConcatenate concatenate = RaggedSequenceConcatenate::Builder()
                                                  .network(network)
                                                  .featureInput(left)
                                                  .featureInput(right)
                                                  .build();
    (void)RaggedNetworkOutput::Builder()
        .network(network)
        .name("joined")
        .inputTensor(concatenate.getRaggedFeatureOutput())
        .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    ASSERT_NE(placed, nullptr);
    for (Event& event : initDoneEvents) event.synchronize();
    placed->preallocateInputSlots(queueDepth);
    placed->preallocateOutputSlots(queueDepth);
    placed->synchronize();

    // Three batches of different row lengths (the first with a row the plan cuts), each in its own queue slot, all
    // submitted before any is waited on: each must be concatenated by its own copy plan.
    const std::vector<std::vector<std::vector<uint64_t>>> offsets{
        {{0, 1, 2, 38, 39}, {0, 1, 2, 3, 4}},
        {{0, 5, 5, 6, 10}, {0, 0, 2, 2, 4}},
        {{0, 0, 0, 0, 40}, {0, 2, 4, 6, 8}},
    };
    const std::string valuesOutputName = "__thor_ragged_output.joined.values";
    std::vector<std::map<std::string, ThorImplementation::Tensor>> outputs(offsets.size());
    std::vector<std::map<std::string, Event>> outputReadyEvents(offsets.size());
    std::vector<Event> done;
    for (uint32_t b = 0; b < offsets.size(); ++b) {
        Batch batch = makeFp32RaggedBatch("left", left, offsets[b][0]);
        Batch rightBatch = makeFp32RaggedBatch("right", right, offsets[b][1]);
        ThorImplementation::Tensor leftValues = batch.getRaggedTensor("left").getValues();
        for (uint64_t i = 0; i < leftValues.getTotalNumElements(); ++i) leftValues.getMemPtr<float>()[i] += 100.0f * b;
        ThorImplementation::Tensor rightValues = rightBatch.getRaggedTensor("right").getValues();
        for (uint64_t i = 0; i < rightValues.getTotalNumElements(); ++i)
            rightValues.getMemPtr<float>()[i] += 1000.0f + 100.0f * b;
        batch.insert("right", rightBatch.getRaggedTensor("right"));
        ASSERT_NO_THROW(done.push_back(placed->submitBatch(0,
                                                           batch,
                                                           outputs[b],
                                                           outputReadyEvents[b],
                                                           /*isInferenceOnly=*/true,
                                                           /*reusableProcessingFinishedEvent=*/nullptr,
                                                           /*waitForOutputsOnProcessingStream=*/true,
                                                           /*submitTiming=*/nullptr,
                                                           /*outputSlotIndex=*/b)));
    }

    const ThorImplementation::TensorPlacement cpuPlacement(ThorImplementation::TensorPlacement::MemDevices::CPU);
    for (uint32_t b = 0; b < offsets.size(); ++b) {
        SCOPED_TRACE(::testing::Message() << "batch " << b);
        done[b].synchronize();
        ASSERT_TRUE(outputs[b].contains(valuesOutputName));
        outputReadyEvents[b].at(valuesOutputName).synchronize();
        ThorImplementation::Tensor values = outputs[b].at(valuesOutputName);
        if (values.getPlacement().getMemDevice() != ThorImplementation::TensorPlacement::MemDevices::CPU) {
            ThorImplementation::Tensor host = values.clone(cpuPlacement);
            Stream stream(values.getPlacement().getDeviceNum());
            host.copyFromAsync(values, stream);
            stream.synchronize();
            values = host;
        }
        const float* joined = values.getMemPtr<float>();
        uint64_t joinedValue = 0;
        uint64_t wrong = 0;
        for (uint32_t row = 0; row < batchSize; ++row) {
            for (uint32_t input = 0; input < 2; ++input) {
                for (uint64_t value = offsets[b][input][row]; value < offsets[b][input][row + 1]; ++value, ++joinedValue) {
                    for (uint64_t f = 0; f < 3; ++f) {
                        const float expected = static_cast<float>(value * 3 + f + 1) * 0.03125f + 100.0f * b +
                                               (input == 1 ? 1000.0f : 0.0f);
                        wrong += joined[joinedValue * 3 + f] != expected;
                    }
                }
            }
        }
        EXPECT_EQ(joinedValue, offsets[b][0].back() + offsets[b][1].back());
        EXPECT_EQ(wrong, 0u);
    }
}

// The managed row-partition carriers' bytes ride the batch metadata ring and reach the carriers in one launch at the
// start of their batch. Three batches of different partitions, each in its own queue slot, all submitted before any
// is waited on: every one is normalized by its own offsets, on two partitions (UINT32 and UINT64 offsets) and with an
// active-count carrier beside the offsets one; the carrier inputs own no staging slots.
TEST(RaggedNetworkInputApi, ManagedPartitionCarriersTakeEachQueuedBatchsBytesFromItsRingSlot) {
    constexpr uint32_t batchSize = 4;
    constexpr uint32_t queueDepth = 3;
    Network network("ragged_managed_carriers_queued");

    RaggedTensor tokens = RaggedNetworkInput::Builder()
                              .network(network)
                              .name("tokens")
                              .valuesDataType(DataType::FP32)
                              .offsetsDataType(DataType::UINT32)
                              .trailingDimensions({2})
                              .maxValuesPerRow(5)
                              .build();
    RaggedTensor other = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("other")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT64)
                             .trailingDimensions({3})
                             .maxValuesPerRow(3)
                             .build();
    SegmentedSoftmax tokensSoftmax = SegmentedSoftmax::Builder().network(network).featureInput(tokens).build();
    SegmentedSoftmax otherSoftmax = SegmentedSoftmax::Builder().network(network).featureInput(other).build();
    FiniteCheck checked =
        FiniteCheck::Builder().network(network).featureInput(tokens).tensorLabel("tokens").enabled(false).build();
    ASSERT_TRUE(checked.getRaggedFeatureOutput().has_value());
    NetworkOutput::Builder()
        .network(network)
        .name("tokens_softmax")
        .inputTensor(tokensSoftmax.getRaggedFeatureOutput().getValues())
        .dataType(DataType::FP32)
        .build();
    NetworkOutput::Builder()
        .network(network)
        .name("other_softmax")
        .inputTensor(otherSoftmax.getRaggedFeatureOutput().getValues())
        .dataType(DataType::FP32)
        .build();
    NetworkOutput::Builder()
        .network(network)
        .name("tokens_checked")
        .inputTensor(checked.getRaggedFeatureOutput()->getValues())
        .dataType(DataType::FP32)
        .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    ASSERT_NE(placed, nullptr);
    for (Event& event : initDoneEvents) event.synchronize();
    placed->preallocateInputSlots(queueDepth);
    placed->preallocateOutputSlots(queueDepth);
    placed->synchronize();

    auto& stamp = placed->getStampedNetwork(0);
    const auto tokensOffsets = stamp.getManagedPartitionOffsetsInputForTest(tokens.getRowPartitionId());
    const auto tokensActiveCount = stamp.getManagedPartitionActiveCountInputForTest(tokens.getRowPartitionId());
    const auto otherOffsets = stamp.getManagedPartitionOffsetsInputForTest(other.getRowPartitionId());
    ASSERT_NE(tokensOffsets, nullptr);
    ASSERT_NE(tokensActiveCount, nullptr);
    ASSERT_NE(otherOffsets, nullptr);
    for (const auto& carrier : {tokensOffsets, tokensActiveCount, otherOffsets})
        EXPECT_EQ(carrier->getNumInputSlots(), 0u) << "a managed carrier has no staging";

    // Per batch: the tokens' offsets (active 12, 7, 20 of 20) and the other input's (8, 1, 12 of 12).
    const std::vector<std::vector<std::vector<uint64_t>>> offsets{
        {{0, 5, 5, 10, 12}, {0, 3, 3, 5, 8}},
        {{0, 1, 3, 3, 7}, {0, 0, 0, 1, 1}},
        {{0, 5, 10, 15, 20}, {0, 3, 6, 9, 12}},
    };
    std::vector<std::map<std::string, ThorImplementation::Tensor>> outputs(offsets.size());
    std::vector<std::map<std::string, Event>> outputReadyEvents(offsets.size());
    std::vector<Event> done;
    for (uint32_t b = 0; b < offsets.size(); ++b) {
        Batch batch = makeFp32RaggedBatch("tokens", tokens, offsets[b][0]);
        Batch otherBatch = makeFp32RaggedBatch("other", other, offsets[b][1]);
        batch.insert("other", otherBatch.getRaggedTensor("other"));
        ASSERT_NO_THROW(done.push_back(placed->submitBatch(0,
                                                           batch,
                                                           outputs[b],
                                                           outputReadyEvents[b],
                                                           /*isInferenceOnly=*/true,
                                                           /*reusableProcessingFinishedEvent=*/nullptr,
                                                           /*waitForOutputsOnProcessingStream=*/true,
                                                           /*submitTiming=*/nullptr,
                                                           /*outputSlotIndex=*/b)));
    }

    const ThorImplementation::TensorPlacement cpuPlacement(ThorImplementation::TensorPlacement::MemDevices::CPU);
    auto hostCopy = [&](ThorImplementation::Tensor tensor) {
        if (tensor.getPlacement().getMemDevice() == ThorImplementation::TensorPlacement::MemDevices::CPU) return tensor;
        ThorImplementation::Tensor host = tensor.clone(cpuPlacement);
        Stream stream(tensor.getPlacement().getDeviceNum());
        host.copyFromAsync(tensor, stream);
        stream.synchronize();
        return host;
    };
    // makeFp32RaggedBatch's values: element i of the packed values is (i + 1) / 32.
    auto input = [](uint64_t value, uint64_t features, uint64_t f) {
        return static_cast<float>(value * features + f + 1) * 0.03125f;
    };
    for (uint32_t b = 0; b < offsets.size(); ++b) {
        SCOPED_TRACE(::testing::Message() << "batch " << b);
        done[b].synchronize();
        for (const auto& [name, partition, features] :
             std::vector<std::tuple<std::string, uint32_t, uint64_t>>{{"tokens_softmax", 0, 2}, {"other_softmax", 1, 3}}) {
            ASSERT_TRUE(outputs[b].contains(name));
            outputReadyEvents[b].at(name).synchronize();
            const ThorImplementation::Tensor values = hostCopy(outputs[b].at(name));
            const float* softmax = values.getMemPtr<float>();
            const std::vector<uint64_t>& rows = offsets[b][partition];
            uint64_t wrong = 0;
            for (uint32_t row = 0; row < batchSize; ++row) {
                for (uint64_t f = 0; f < features; ++f) {
                    double denominator = 0.0;
                    for (uint64_t v = rows[row]; v < rows[row + 1]; ++v) denominator += std::exp(input(v, features, f));
                    for (uint64_t v = rows[row]; v < rows[row + 1]; ++v) {
                        const double expected = std::exp(input(v, features, f)) / denominator;
                        wrong += std::abs(softmax[v * features + f] - expected) > 1e-5;
                    }
                }
            }
            EXPECT_EQ(wrong, 0u) << name;
        }
        ASSERT_TRUE(outputs[b].contains("tokens_checked"));
        outputReadyEvents[b].at("tokens_checked").synchronize();
        const ThorImplementation::Tensor checkedValues = hostCopy(outputs[b].at("tokens_checked"));
        uint64_t wrong = 0;
        for (uint64_t i = 0; i < offsets[b][0].back() * 2; ++i)
            wrong += checkedValues.getMemPtr<float>()[i] != static_cast<float>(i + 1) * 0.03125f;
        EXPECT_EQ(wrong, 0u) << "tokens_checked";
    }

    // The carriers hold the last batch's bytes.
    placed->synchronize();
    const ThorImplementation::Tensor lastTokens = hostCopy(tokensOffsets->getFeatureOutput().value());
    const ThorImplementation::Tensor lastCount = hostCopy(tokensActiveCount->getFeatureOutput().value());
    const ThorImplementation::Tensor lastOther = hostCopy(otherOffsets->getFeatureOutput().value());
    for (uint32_t i = 0; i <= batchSize; ++i) {
        EXPECT_EQ(lastTokens.getMemPtr<uint32_t>()[i], offsets[2][0][i]);
        EXPECT_EQ(lastOther.getMemPtr<uint64_t>()[i], offsets[2][1][i]);
    }
    EXPECT_EQ(lastCount.getMemPtr<uint32_t>()[0], offsets[2][0].back());
}

TEST(RaggedNetworkInputApi, InternallyCreatedConcatenateReusesSharedAuthoritativeInputPartition) {
    constexpr uint32_t batchSize = 2;
    Network network("ragged_internal_concat_shared_input_partition");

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
    ASSERT_EQ(left.getRaggedFeatureOutput()->getRowPartitionId(), right.getRaggedFeatureOutput()->getRowPartitionId());

    RaggedSequenceConcatenate concatenate = RaggedSequenceConcatenate::Builder()
                                                  .network(network)
                                                  .featureInput(left.getRaggedFeatureOutput().value())
                                                  .featureInput(right.getRaggedFeatureOutput().value())
                                                  .build();
    const RaggedTensor joined = concatenate.getRaggedFeatureOutput();
    (void)RaggedNetworkOutput::Builder()
        .network(network)
        .name("joined")
        .inputTensor(joined)
        .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    ASSERT_NE(placed, nullptr);
    for (Event& event : initDoneEvents) event.synchronize();

    auto& stamp = placed->getStampedNetwork(0);
    auto physicalConcatenate = std::dynamic_pointer_cast<ThorImplementation::RaggedSequenceConcatenate>(
        stamp.getPhysicalLayerFromApiLayer(concatenate.getId()));
    ASSERT_NE(physicalConcatenate, nullptr);
    // Two values inputs plus one deduplicated HOST_EXTENT carrier for their
    // shared RowPartitionId. The span plan still contains separate inputIndex
    // entries so each sequence input is copied in order.
    EXPECT_EQ(physicalConcatenate->getFeatureInputs().size(), 3u);

    std::map<std::string, InferenceOutputValue> outputs;
    ASSERT_NO_THROW(outputs = placed->inferLogical(makeFp32RaggedBatch("source", source, {0, 2, 5})));
    EXPECT_EQ(physicalConcatenate->getStagedCopySpanCountForTest(), 4u);
    ASSERT_TRUE(outputs.contains("joined"));
    ASSERT_TRUE(std::holds_alternative<ThorImplementation::RaggedTensor>(outputs.at("joined")));
    const ThorImplementation::RaggedTensor& output =
        std::get<ThorImplementation::RaggedTensor>(outputs.at("joined"));
    EXPECT_EQ(output.getHostOffsetsIfAvailable(),
              std::optional<std::vector<uint64_t>>(std::vector<uint64_t>{0, 4, 10}));
}

TEST(RaggedNetworkInputApi, InternallyCreatedConcatenateActiveCountMaterializesOnlyManagedScalar) {
    constexpr uint32_t batchSize = 2;
    Network network("ragged_internal_concat_active_count");

    RaggedTensor left = RaggedNetworkInput::Builder()
                            .network(network)
                            .name("left")
                            .valuesDataType(DataType::FP32)
                            .offsetsDataType(DataType::UINT64)
                            .trailingDimensions({2})
                            .maxValuesPerRow(3)
                            .build();
    RaggedTensor right = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("right")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT64)
                             .trailingDimensions({2})
                             .maxValuesPerRow(4)
                             .build();
    RaggedSequenceConcatenate concatenate = RaggedSequenceConcatenate::Builder()
                                                  .network(network)
                                                  .featureInput(left)
                                                  .featureInput(right)
                                                  .build();
    const RaggedTensor joined = concatenate.getRaggedFeatureOutput();
    FiniteCheck checked = FiniteCheck::Builder()
                              .network(network)
                              .featureInput(joined)
                              .tensorLabel("joined")
                              .enabled(false)
                              .build();
    ASSERT_TRUE(checked.getRaggedFeatureOutput().has_value());
    NetworkOutput::Builder()
        .network(network)
        .name("checked_values")
        .inputTensor(checked.getRaggedFeatureOutput()->getValues())
        .dataType(DataType::FP32)
        .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    ASSERT_NE(placed, nullptr);
    for (Event& event : initDoneEvents) event.synchronize();

    auto& stamp = placed->getStampedNetwork(0);
    const auto requirements = stamp.getInternalRowPartitionRequirementsForTest(joined.getRowPartitionId());
    ASSERT_TRUE(requirements.has_value());
    EXPECT_EQ(requirements.value(), ThorImplementation::RaggedPartitionRequirement::DEVICE_ACTIVE_COUNT);
    auto activeCount = stamp.getManagedPartitionActiveCountInputForTest(joined.getRowPartitionId());
    ASSERT_NE(activeCount, nullptr);
    ASSERT_TRUE(activeCount->getFeatureOutput().has_value());
    EXPECT_EQ(activeCount->getFeatureOutput()->getDimensions(), (std::vector<uint64_t>{1}));
    EXPECT_EQ(stamp.getManagedPartitionOffsetsInputForTest(joined.getRowPartitionId()), nullptr);

    Batch batch = makeFp32RaggedBatch("left", left, {0, 2, 4});
    Batch rightBatch = makeFp32RaggedBatch("right", right, {0, 1, 5});
    batch.insert("right", rightBatch.getRaggedTensor("right"));
    std::map<std::string, ThorImplementation::Tensor> outputs;
    ASSERT_NO_THROW(outputs = placed->infer(batch));
    EXPECT_TRUE(outputs.contains("checked_values"));
}

TEST(RaggedNetworkInputApi, InternallyCreatedConcatenateHostExtentUsesValuesCarrierWithoutDevicePartition) {
    constexpr uint32_t batchSize = 2;
    Network network("ragged_internal_concat_host_extent");

    RaggedTensor left = RaggedNetworkInput::Builder()
                            .network(network)
                            .name("left")
                            .valuesDataType(DataType::FP32)
                            .offsetsDataType(DataType::UINT32)
                            .trailingDimensions({4})
                            .maxValuesPerRow(3)
                            .build();
    RaggedTensor right = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("right")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT32)
                             .trailingDimensions({4})
                             .maxValuesPerRow(4)
                             .build();
    RaggedSequenceConcatenate concatenate = RaggedSequenceConcatenate::Builder()
                                                  .network(network)
                                                  .featureInput(left)
                                                  .featureInput(right)
                                                  .build();
    const RaggedTensor joined = concatenate.getRaggedFeatureOutput();
    FullyConnected projected = FullyConnected::Builder()
                                   .network(network)
                                   .featureInput(joined)
                                   .numOutputFeatures(3)
                                   .hasBias(false)
                                   .weightsDataType(DataType::FP32)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(DataType::FP32)
                                   .noActivation()
                                   .build();
    ASSERT_TRUE(projected.getRaggedFeatureOutput().has_value());
    NetworkOutput::Builder()
        .network(network)
        .name("projected_values")
        .inputTensor(projected.getRaggedFeatureOutput()->getValues())
        .dataType(DataType::FP32)
        .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    ASSERT_NE(placed, nullptr);
    for (Event& event : initDoneEvents) event.synchronize();

    auto& stamp = placed->getStampedNetwork(0);
    const auto requirements = stamp.getInternalRowPartitionRequirementsForTest(joined.getRowPartitionId());
    ASSERT_TRUE(requirements.has_value());
    EXPECT_EQ(requirements.value(), ThorImplementation::RaggedPartitionRequirement::HOST_EXTENT);
    EXPECT_EQ(stamp.getManagedPartitionActiveCountInputForTest(joined.getRowPartitionId()), nullptr);
    EXPECT_EQ(stamp.getManagedPartitionOffsetsInputForTest(joined.getRowPartitionId()), nullptr);

    Batch batch = makeFp32RaggedBatch("left", left, {0, 2, 4});
    Batch rightBatch = makeFp32RaggedBatch("right", right, {0, 1, 5});
    batch.insert("right", rightBatch.getRaggedTensor("right"));
    std::map<std::string, ThorImplementation::Tensor> outputs;
    ASSERT_NO_THROW(outputs = placed->infer(batch));
    EXPECT_TRUE(outputs.contains("projected_values"));
}

TEST(RaggedNetworkInputApi, InternallyCreatedSliceConsumesManagedOutputOffsetsAndCarriesHostExtent) {
    constexpr uint32_t batchSize = 3;
    Network network("ragged_internal_slice_host_extent");

    RaggedTensor input = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("tokens")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT64)
                             .trailingDimensions({4})
                             .maxValuesPerRow(5)
                             .build();
    RaggedSequenceSlice slice = RaggedSequenceSlice::Builder()
                                    .network(network)
                                    .featureInput(input)
                                    .start(1)
                                    .length(2)
                                    .build();
    const RaggedTensor sliced = slice.getRaggedFeatureOutput();
    FullyConnected projected = FullyConnected::Builder()
                                   .network(network)
                                   .featureInput(sliced)
                                   .numOutputFeatures(3)
                                   .hasBias(false)
                                   .weightsDataType(DataType::FP32)
                                   .computeDataType(DataType::FP32)
                                   .outputDataType(DataType::FP32)
                                   .noActivation()
                                   .build();
    ASSERT_TRUE(projected.getRaggedFeatureOutput().has_value());
    NetworkOutput::Builder()
        .network(network)
        .name("projected_values")
        .inputTensor(projected.getRaggedFeatureOutput()->getValues())
        .dataType(DataType::FP32)
        .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    ASSERT_NE(placed, nullptr);
    for (Event& event : initDoneEvents) event.synchronize();

    auto& stamp = placed->getStampedNetwork(0);
    const auto requirements = stamp.getInternalRowPartitionRequirementsForTest(sliced.getRowPartitionId());
    ASSERT_TRUE(requirements.has_value());
    EXPECT_EQ(requirements.value(),
              ThorImplementation::RaggedPartitionRequirement::HOST_EXTENT |
                  ThorImplementation::RaggedPartitionRequirement::DEVICE_OFFSETS);
    EXPECT_EQ(stamp.getManagedPartitionActiveCountInputForTest(sliced.getRowPartitionId()), nullptr);
    auto offsets = stamp.getManagedPartitionOffsetsInputForTest(sliced.getRowPartitionId());
    ASSERT_NE(offsets, nullptr);
    ASSERT_TRUE(offsets->getFeatureOutput().has_value());
    EXPECT_EQ(offsets->getFeatureOutput()->getDimensions(), (std::vector<uint64_t>{batchSize + 1}));

    auto physicalSlice = std::dynamic_pointer_cast<ThorImplementation::RaggedSequenceSlice>(
        stamp.getPhysicalLayerFromApiLayer(slice.getId()));
    ASSERT_NE(physicalSlice, nullptr);
    EXPECT_EQ(physicalSlice->getFeatureOutputs().size(), 1u);
    ASSERT_EQ(physicalSlice->getFeatureInputs().size(), 3u);
    ASSERT_TRUE(physicalSlice->getFeatureInputs()[2].has_value());
    EXPECT_EQ(physicalSlice->getFeatureInputs()[2]->getDimensions(), (std::vector<uint64_t>{batchSize + 1}));

    std::map<std::string, ThorImplementation::Tensor> outputs;
    ASSERT_NO_THROW(outputs = placed->infer(makeFp32RaggedBatch("tokens", input, {0, 4, 5, 9})));
    EXPECT_TRUE(outputs.contains("projected_values"));
}

TEST(RaggedNetworkInputApi, InternallyCreatedPartitionDerivationRecursesAcrossConcatenateThenSlice) {
    constexpr uint32_t batchSize = 2;
    Network network("ragged_internal_partition_recursive_derivation");

    RaggedTensor left = RaggedNetworkInput::Builder()
                            .network(network)
                            .name("left")
                            .valuesDataType(DataType::FP32)
                            .offsetsDataType(DataType::UINT32)
                            .trailingDimensions({2})
                            .maxValuesPerRow(3)
                            .build();
    RaggedTensor right = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("right")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT32)
                             .trailingDimensions({2})
                             .maxValuesPerRow(4)
                             .build();
    RaggedSequenceConcatenate concatenate = RaggedSequenceConcatenate::Builder()
                                                  .network(network)
                                                  .featureInput(left)
                                                  .featureInput(right)
                                                  .build();
    const RaggedTensor joined = concatenate.getRaggedFeatureOutput();
    RaggedSequenceSlice slice = RaggedSequenceSlice::Builder()
                                    .network(network)
                                    .featureInput(joined)
                                    .start(1)
                                    .length(3)
                                    .build();
    const RaggedTensor sliced = slice.getRaggedFeatureOutput();
    FiniteCheck checked = FiniteCheck::Builder()
                              .network(network)
                              .featureInput(sliced)
                              .tensorLabel("sliced")
                              .enabled(false)
                              .build();
    ASSERT_TRUE(checked.getRaggedFeatureOutput().has_value());
    NetworkOutput::Builder()
        .network(network)
        .name("checked_values")
        .inputTensor(checked.getRaggedFeatureOutput()->getValues())
        .dataType(DataType::FP32)
        .build();

    std::vector<Event> initDoneEvents;
    std::shared_ptr<PlacedNetwork> placed = network.place(batchSize, initDoneEvents, /*inferenceOnly=*/true);
    ASSERT_NE(placed, nullptr);
    for (Event& event : initDoneEvents) event.synchronize();

    auto& stamp = placed->getStampedNetwork(0);
    const auto joinedRequirements = stamp.getInternalRowPartitionRequirementsForTest(joined.getRowPartitionId());
    ASSERT_TRUE(joinedRequirements.has_value());
    EXPECT_EQ(joinedRequirements.value(), ThorImplementation::RaggedPartitionRequirement::DEVICE_OFFSETS);
    ASSERT_NE(stamp.getManagedPartitionOffsetsInputForTest(joined.getRowPartitionId()), nullptr);
    EXPECT_EQ(stamp.getManagedPartitionActiveCountInputForTest(joined.getRowPartitionId()), nullptr);

    const auto slicedRequirements = stamp.getInternalRowPartitionRequirementsForTest(sliced.getRowPartitionId());
    ASSERT_TRUE(slicedRequirements.has_value());
    EXPECT_EQ(slicedRequirements.value(),
              ThorImplementation::RaggedPartitionRequirement::DEVICE_ACTIVE_COUNT |
                  ThorImplementation::RaggedPartitionRequirement::DEVICE_OFFSETS);
    ASSERT_NE(stamp.getManagedPartitionActiveCountInputForTest(sliced.getRowPartitionId()), nullptr);
    ASSERT_NE(stamp.getManagedPartitionOffsetsInputForTest(sliced.getRowPartitionId()), nullptr);

    Batch batch = makeFp32RaggedBatch("left", left, {0, 2, 4});
    Batch rightBatch = makeFp32RaggedBatch("right", right, {0, 1, 5});
    batch.insert("right", rightBatch.getRaggedTensor("right"));
    std::map<std::string, ThorImplementation::Tensor> outputs;
    ASSERT_NO_THROW(outputs = placed->infer(batch));
    EXPECT_TRUE(outputs.contains("checked_values"));
}

TEST(RaggedNetworkInputApi, RejectsInvalidOffsetDType) {
    Network network("ragged_network_input_invalid_offsets");

    EXPECT_THROW((RaggedNetworkInput::Builder()
                      .network(network)
                      .name("labels")
                      .valuesDataType(DataType::INT32)
                      .offsetsDataType(DataType::INT32)
                      .build()),
                 std::logic_error);

    // An independent boundary without semantic M must fail clearly.
    EXPECT_THROW((RaggedNetworkInput::Builder()
                      .network(network)
                      .name("missing_m")
                      .valuesDataType(DataType::FP32)
                      .build()),
                 std::logic_error);
}

TEST(RaggedNetworkInputApi, NetworkInputDiscoveryReportsOnlyLogicalRaggedBoundary) {
    Network network("ragged_network_input_discovery");

    RaggedTensor labels = RaggedNetworkInput::Builder()
                              .network(network)
                              .name("labels")
                              .valuesDataType(DataType::INT32)
                              .offsetsDataType(DataType::UINT64)
                              .maxValuesPerRow(3)
                              .build();

    NetworkOutput::Builder().network(network).name("label_values").inputTensor(labels.getValues()).dataType(DataType::INT32).build();

    EXPECT_EQ(network.getExternalNetworkInputNames(), (std::vector<std::string>{"labels"}));
    EXPECT_EQ(network.getInferenceNetworkInputNames(), (std::vector<std::string>{"labels"}));
    EXPECT_EQ(network.getRequiredNetworkInputNamesForOutputs({"label_values"}, /*inferenceOnly=*/true),
              (std::vector<std::string>{"labels"}));
}

TEST(RaggedNetworkInputApi, SharedPartitionDeclaresOnlyValuesBoundaryAndReusesCanonicalOffsets) {
    Network network("ragged_network_input_shared_partition");
    RaggedTensor feature = RaggedNetworkInput::Builder()
                               .network(network)
                               .name("feature")
                               .valuesDataType(DataType::FP32)
                               .offsetsDataType(DataType::UINT64)
                               .trailingDimensions({3})
                               .maxValuesPerRow(6)
                               .build();
    RaggedTensor mask = RaggedNetworkInput::Builder()
                            .network(network)
                            .name("mask")
                            .valuesDataType(DataType::BOOLEAN)
                            .trailingDimensions({})
                            .partition(feature)
                            .build();

    EXPECT_EQ(mask.getOffsets(), feature.getOffsets());
    EXPECT_EQ(mask.getValuesDimensions().front(), feature.getMaxValuesPerRow());
    EXPECT_TRUE(mask.sharesPartitionWith(feature));
    ASSERT_TRUE(mask.hasMaxValuesPerRow());
    EXPECT_EQ(mask.getMaxValuesPerRow(), 6u);

    const json architecture = network.architectureJson();
    ASSERT_EQ(architecture.at("layers").size(), 3u);
    std::set<std::string> names;
    for (const json& layer : architecture.at("layers")) names.insert(layer.at("name").get<std::string>());
    EXPECT_EQ(names, (std::set<std::string>{"feature.values", "__thor_row_partition.feature", "mask.values"}));
    EXPECT_EQ(network.getExternalNetworkInputNames(), (std::vector<std::string>{"feature", "mask"}));

    ASSERT_EQ(architecture.at("ragged_network_inputs").size(), 2u);
    const json* featureBoundary = nullptr;
    const json* maskBoundary = nullptr;
    for (const json& boundary : architecture.at("ragged_network_inputs")) {
        EXPECT_FALSE(boundary.contains("batch_size"));
        EXPECT_FALSE(boundary.contains("max_total_values"));
        if (boundary.at("name").get<std::string>() == "feature") featureBoundary = &boundary;
        if (boundary.at("name").get<std::string>() == "mask") maskBoundary = &boundary;
    }
    ASSERT_NE(featureBoundary, nullptr);
    ASSERT_NE(maskBoundary, nullptr);
    EXPECT_EQ(featureBoundary->at("values_tensor_id").get<uint64_t>(), feature.getValues().getId());
    EXPECT_EQ(featureBoundary->at("row_partition_token_tensor_id").get<uint64_t>(),
              feature.getRowPartitionToken().getId());
    EXPECT_EQ(featureBoundary->at("max_values_per_row").get<uint64_t>(), 6u);
    EXPECT_FALSE(featureBoundary->contains("partition_input_name"));
    EXPECT_EQ(maskBoundary->at("values_tensor_id").get<uint64_t>(), mask.getValues().getId());
    EXPECT_EQ(maskBoundary->at("partition_input_name").get<std::string>(), "feature");
    EXPECT_FALSE(maskBoundary->contains("row_partition_token_tensor_id"));
    EXPECT_FALSE(maskBoundary->contains("max_values_per_row"));

    const auto inputs = network.getExternalRaggedNetworkInputs();
    ASSERT_EQ(inputs.size(), 2u);
    auto maskIt = std::find_if(inputs.begin(), inputs.end(), [](const RaggedNetworkInputReference& input) {
        return input.name == "mask";
    });
    ASSERT_NE(maskIt, inputs.end());
    ASSERT_TRUE(maskIt->partitionInputName.has_value());
    EXPECT_EQ(maskIt->partitionInputName.value(), "feature");
    EXPECT_EQ(maskIt->raggedTensor.getRowPartitionToken(), feature.getRowPartitionToken());
}

TEST(RaggedNetworkInputApi, SharedPartitionSaveLoadResolvesOwnerIndependentlyOfSerializedNameOrder) {
    const std::string networkName = "ragged_network_input_shared_partition_round_trip";
    Network network(networkName);
    RaggedTensor owner = RaggedNetworkInput::Builder()
                             .network(network)
                             .name("z_feature")
                             .valuesDataType(DataType::FP32)
                             .offsetsDataType(DataType::UINT64)
                             .trailingDimensions({2})
                             .maxValuesPerRow(4)
                             .build();
    RaggedTensor shared = RaggedNetworkInput::Builder()
                              .network(network)
                              .name("a_mask")
                              .valuesDataType(DataType::BOOLEAN)
                              .trailingDimensions({})
                              .partition(owner)
                              .build();
    ASSERT_EQ(shared.getOffsets(), owner.getOffsets());

    const json architecture = network.architectureJson();
    ASSERT_EQ(architecture.at("ragged_network_inputs").size(), 2u);
    // std::map order deliberately puts the shared input before its owner. The
    // shared schema therefore cannot depend on one-pass JSON reconstruction.
    EXPECT_EQ(architecture.at("ragged_network_inputs").at(0).at("name").get<std::string>(), "a_mask");
    EXPECT_EQ(architecture.at("ragged_network_inputs").at(0).at("partition_input_name").get<std::string>(),
              "z_feature");
    EXPECT_FALSE(architecture.at("ragged_network_inputs").at(0).contains("offsets_input_name"));
    EXPECT_FALSE(architecture.at("ragged_network_inputs").at(0).contains("offsets_tensor_id"));
    EXPECT_FALSE(architecture.at("ragged_network_inputs").at(0).contains("max_values_per_row"));

    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path archiveDir =
        std::filesystem::temp_directory_path() /
        (std::string("thor_ragged_network_input_shared_partition_round_trip_") + std::to_string(now));
    std::filesystem::remove_all(archiveDir);
    network.save(archiveDir.string(), /*overwrite=*/true);

    Network loaded(networkName);
    ASSERT_NO_THROW(loaded.load(archiveDir.string()));
    const std::vector<RaggedNetworkInputReference> loadedInputs = loaded.getExternalRaggedNetworkInputs();
    ASSERT_EQ(loadedInputs.size(), 2u);
    auto ownerIt = std::find_if(loadedInputs.begin(), loadedInputs.end(), [](const RaggedNetworkInputReference& input) {
        return input.name == "z_feature";
    });
    auto sharedIt = std::find_if(loadedInputs.begin(), loadedInputs.end(), [](const RaggedNetworkInputReference& input) {
        return input.name == "a_mask";
    });
    ASSERT_NE(ownerIt, loadedInputs.end());
    ASSERT_NE(sharedIt, loadedInputs.end());
    ASSERT_TRUE(sharedIt->partitionInputName.has_value());
    EXPECT_EQ(sharedIt->partitionInputName.value(), "z_feature");
    EXPECT_EQ(sharedIt->raggedTensor.getRowPartitionToken(), ownerIt->raggedTensor.getRowPartitionToken());
    EXPECT_EQ(sharedIt->raggedTensor.getOffsets(), ownerIt->raggedTensor.getOffsets());
    EXPECT_EQ(sharedIt->raggedTensor.getMaxValuesPerRow(), ownerIt->raggedTensor.getMaxValuesPerRow());

    std::filesystem::remove_all(archiveDir);
}

TEST(RaggedNetworkInputApi, SharedPartitionRejectsRedundantStructuralBuilderArguments) {
    Network network("ragged_network_input_shared_partition_redundant");
    RaggedTensor feature = RaggedNetworkInput::Builder()
                               .network(network)
                               .name("feature")
                               .valuesDataType(DataType::FP32)
                               .maxValuesPerRow(3)
                               .build();

    EXPECT_THROW((void)(RaggedNetworkInput::Builder()
                            .network(network)
                            .name("mask")
                            .valuesDataType(DataType::BOOLEAN)
                            .trailingDimensions({})
                            .partition(feature)
                            .maxValuesPerRow(3)
                            .build()),
                 std::logic_error);
}

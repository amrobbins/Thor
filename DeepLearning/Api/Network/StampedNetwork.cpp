#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Api/Network/StampedNetwork.h"
#include "DeepLearning/Api/Layers/Loss/Loss.h"

#include <tuple>
#include "DeepLearning/Implementation/Layers/TrainableLayer.h"
#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Layers/Loss/LossShaper.h"
#include "DeepLearning/Implementation/Layers/TrainingDropoutControllable.h"
#include "DeepLearning/Implementation/Diagnostics/TrainingDiagnostics.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "DeepLearning/Implementation/Layers/Utility/RaggedSequenceConcatenate.h"
#include "Utilities/TensorOperations/Misc/Split.h"
#include "Utilities/Common/GpuMemoryDiagnostics.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/NetworkKernelFusion.h"
#include "DeepLearning/Implementation/Layers/NeuralNetwork/FusableNormApply.h"
#include "DeepLearning/Implementation/Layers/MultiConnectionLayer.h"
#include "DeepLearning/Implementation/Layers/Utility/Flatten.h"
#include "DeepLearning/Implementation/Layers/Utility/Reshape.h"
#include "DeepLearning/Implementation/Layers/Utility/TensorFanout.h"

#include <exception>
#include <functional>
#include <limits>
#include <iterator>
#include <stdexcept>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cxxabi.h>
#include <typeinfo>
#include <cstring>
#include <optional>
#include <set>
#include <initializer_list>
#include <unordered_map>
#include <unordered_set>
#if THOR_ENABLE_BATCH_SUBMISSION_TIMING
#include <chrono>
#endif

namespace ThorImplementation {

namespace {

#if THOR_ENABLE_BATCH_SUBMISSION_TIMING
using BatchTimingClock = std::chrono::high_resolution_clock;
using BatchTimingTimePoint = BatchTimingClock::time_point;

BatchTimingTimePoint timingNow(const BatchSubmissionTiming* submitTiming) {
    return submitTiming == nullptr ? BatchTimingTimePoint{} : BatchTimingClock::now();
}

uint64_t elapsedMicros(BatchTimingTimePoint start, BatchTimingTimePoint finish) {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(finish - start).count());
}
#else
struct BatchTimingTimePoint {};

constexpr BatchTimingTimePoint timingNow(const BatchSubmissionTiming*) {
    return {};
}

constexpr uint64_t elapsedMicros(BatchTimingTimePoint, BatchTimingTimePoint) {
    return 0;
}
#endif

uint64_t checkedFlopAdd(uint64_t lhs, uint64_t rhs, const char* where) {
    if (rhs > std::numeric_limits<uint64_t>::max() - lhs) {
        throw std::runtime_error(std::string(where) + " FLOP count overflow.");
    }
    return lhs + rhs;
}

uint64_t checkedFlopMul(uint64_t lhs, uint64_t rhs, const char* where) {
    if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs) {
        throw std::runtime_error(std::string(where) + " FLOP count overflow.");
    }
    return lhs * rhs;
}

uint64_t checkedLogicalByteAdd(uint64_t lhs, uint64_t rhs, const char* where) {
    if (rhs > std::numeric_limits<uint64_t>::max() - lhs) {
        throw std::runtime_error(std::string(where) + " logical byte count overflow.");
    }
    return lhs + rhs;
}

}  // namespace

std::shared_ptr<Layer> StampedNetwork::selectRowPartitionDrivingLayer(
    RowPartitionId rowPartitionId,
    RaggedPartitionRequirement requirement) const {
    const RowPartitionPhysicalization* physicalization = nullptr;
    auto externalIt = externalRowPartitions.find(rowPartitionId);
    if (externalIt != externalRowPartitions.end()) physicalization = &externalIt->second;
    auto internalIt = internalRowPartitions.find(rowPartitionId);
    if (internalIt != internalRowPartitions.end()) {
        THOR_THROW_IF_FALSE(physicalization == nullptr);
        physicalization = &internalIt->second;
    }
    if (physicalization == nullptr) {
        throw std::logic_error("Row-partition physicalization is missing for the requested logical partition.");
    }
    if (!consumesAnyRaggedPartitionInformation(requirement)) {
        throw std::logic_error(
            "Logical row-partition token reached a physical consumer that declares no partition requirement.");
    }
    if (hasRaggedPartitionRequirement(requirement, RaggedPartitionRequirement::DEVICE_ACTIVE_COUNT) &&
        hasRaggedPartitionRequirement(requirement, RaggedPartitionRequirement::DEVICE_OFFSETS)) {
        throw std::logic_error(
            "One logical row-partition input port cannot simultaneously consume DEVICE_ACTIVE_COUNT and DEVICE_OFFSETS; "
            "the physical operator must expose distinct structural inputs if it needs both representations.");
    }
    auto requireAggregated = [&](RaggedPartitionRequirement requested, const char* representation) {
        if (!hasRaggedPartitionRequirement(physicalization->requirements, requested)) {
            throw std::logic_error(
                std::string("Row-partition consumer requested ") + representation +
                " after placement aggregation omitted that representation.");
        }
    };

    if (hasRaggedPartitionRequirement(requirement, RaggedPartitionRequirement::DEVICE_OFFSETS)) {
        requireAggregated(RaggedPartitionRequirement::DEVICE_OFFSETS, "DEVICE_OFFSETS");
        if (physicalization->offsetsDrivingLayer == nullptr) {
            throw std::logic_error("Row-partition DEVICE_OFFSETS representation was not materialized.");
        }
        return physicalization->offsetsDrivingLayer;
    }
    if (hasRaggedPartitionRequirement(requirement, RaggedPartitionRequirement::DEVICE_ACTIVE_COUNT)) {
        requireAggregated(RaggedPartitionRequirement::DEVICE_ACTIVE_COUNT, "DEVICE_ACTIVE_COUNT");
        if (physicalization->activeCountDrivingLayer == nullptr) {
            throw std::logic_error("Row-partition DEVICE_ACTIVE_COUNT representation was not materialized.");
        }
        return physicalization->activeCountDrivingLayer;
    }
    if (hasRaggedPartitionRequirement(requirement, RaggedPartitionRequirement::HOST_EXTENT)) {
        requireAggregated(RaggedPartitionRequirement::HOST_EXTENT, "HOST_EXTENT");
        if (physicalization->hostCarrierDrivingLayer == nullptr) {
            throw std::logic_error("Row-partition HOST_EXTENT carrier was not materialized.");
        }
        return physicalization->hostCarrierDrivingLayer;
    }

    throw std::logic_error("Row-partition consumer declared an unsupported partition requirement.");
}

void StampedNetwork::auditRowPartitionPhysicalizations() const {
    std::set<const NetworkInput*> expectedManagedInputs;

    auto auditManagedRepresentations = [&](const RowPartitionPhysicalization& physicalization) {
        const bool needsHostExtent = hasRaggedPartitionRequirement(
            physicalization.requirements, RaggedPartitionRequirement::HOST_EXTENT);
        const bool needsActiveCount = hasRaggedPartitionRequirement(
            physicalization.requirements, RaggedPartitionRequirement::DEVICE_ACTIVE_COUNT);
        const bool needsOffsets = hasRaggedPartitionRequirement(
            physicalization.requirements, RaggedPartitionRequirement::DEVICE_OFFSETS);

        THOR_THROW_IF_FALSE((physicalization.hostCarrierDrivingLayer != nullptr) == needsHostExtent);
        THOR_THROW_IF_FALSE((physicalization.activeCountInput != nullptr) == needsActiveCount);
        THOR_THROW_IF_FALSE((physicalization.activeCountDrivingLayer != nullptr) == needsActiveCount);
        THOR_THROW_IF_FALSE((physicalization.offsetsInput != nullptr) == needsOffsets);
        THOR_THROW_IF_FALSE((physicalization.offsetsDrivingLayer != nullptr) == needsOffsets);

        auto auditManagedInput = [&](const std::shared_ptr<NetworkInput>& input,
                                     const std::vector<uint64_t>& expectedDimensions) {
            THOR_THROW_IF_FALSE(input != nullptr);
            THOR_THROW_IF_FALSE(expectedManagedInputs.insert(input.get()).second);
            THOR_THROW_IF_FALSE(input->getFeatureOutput().has_value());
            THOR_THROW_IF_FALSE(input->getFeatureOutput()->getDimensions() == expectedDimensions);
            THOR_THROW_IF_FALSE(input->getFeatureOutput()->getDataType() == physicalization.descriptor.getOffsetsDataType());
            THOR_THROW_IF_FALSE(std::find(inputsShared.begin(), inputsShared.end(), input) == inputsShared.end());
            for (const auto& [name, publicInput] : inputNamedShared) {
                (void)name;
                THOR_THROW_IF_FALSE(publicInput != input);
            }
        };

        if (needsActiveCount) auditManagedInput(physicalization.activeCountInput, {1});
        if (needsOffsets) {
            auditManagedInput(physicalization.offsetsInput,
                              physicalization.descriptor.getOffsetsDescriptor().getDimensions());
        }
    };

    for (const auto& [rowPartitionId, physicalization] : externalRowPartitions) {
        THOR_THROW_IF_FALSE(rowPartitionId != 0);
        THOR_THROW_IF_FALSE(physicalization.rowPartitionId == rowPartitionId);
        THOR_THROW_IF_FALSE(physicalization.logicalPartitionToken.isInitialized());
        THOR_THROW_IF_FALSE(!physicalization.valuesInputName.empty());
        THOR_THROW_IF_FALSE(physicalization.ownerValuesInput != nullptr);
        auto logicalIt = externalRowPartitionByLogicalPartitionToken.find(physicalization.logicalPartitionToken);
        THOR_THROW_IF_FALSE(logicalIt != externalRowPartitionByLogicalPartitionToken.end());
        THOR_THROW_IF_FALSE(logicalIt->second == rowPartitionId);
        auto valuesIt = externalRowPartitionByValuesInputName.find(physicalization.valuesInputName);
        THOR_THROW_IF_FALSE(valuesIt != externalRowPartitionByValuesInputName.end());
        THOR_THROW_IF_FALSE(valuesIt->second == rowPartitionId);
        auditManagedRepresentations(physicalization);
    }

    for (const auto& [rowPartitionId, physicalization] : internalRowPartitions) {
        THOR_THROW_IF_FALSE(rowPartitionId != 0);
        THOR_THROW_IF_FALSE(physicalization.rowPartitionId == rowPartitionId);
        THOR_THROW_IF_FALSE(physicalization.logicalPartitionToken.isInitialized());
        THOR_THROW_IF_FALSE(physicalization.logicalValuesTensor.isInitialized());
        THOR_THROW_IF_FALSE(physicalization.producerPhysicalLayer != nullptr);
        THOR_THROW_IF_FALSE(!physicalization.sourceRowPartitionIds.empty());
        auto logicalIt = internalRowPartitionByLogicalPartitionToken.find(physicalization.logicalPartitionToken);
        THOR_THROW_IF_FALSE(logicalIt != internalRowPartitionByLogicalPartitionToken.end());
        THOR_THROW_IF_FALSE(logicalIt->second == rowPartitionId);
        for (RowPartitionId sourceId : physicalization.sourceRowPartitionIds) THOR_THROW_IF_FALSE(sourceId != 0);
        if (physicalization.derivationKind == InternalRowPartitionPhysicalization::DerivationKind::SEQUENCE_SLICE) {
            THOR_THROW_IF_FALSE(physicalization.sourceRowPartitionIds.size() == 1);
            THOR_THROW_IF_FALSE(physicalization.sliceLength > 0);
            THOR_THROW_IF_FALSE(hasRaggedPartitionRequirement(
                physicalization.requirements, RaggedPartitionRequirement::DEVICE_OFFSETS));
        }
        auditManagedRepresentations(physicalization);
    }

    for (const auto& [valuesOutputName, binding] : raggedOutputByValuesOutputName) {
        THOR_THROW_IF_FALSE(!valuesOutputName.empty());
        THOR_THROW_IF_FALSE(binding.rowPartitionId != 0);
        const RowPartitionPhysicalization* physicalization = nullptr;
        auto externalIt = externalRowPartitions.find(binding.rowPartitionId);
        if (externalIt != externalRowPartitions.end()) physicalization = &externalIt->second;
        auto internalIt = internalRowPartitions.find(binding.rowPartitionId);
        if (internalIt != internalRowPartitions.end()) {
            THOR_THROW_IF_FALSE(physicalization == nullptr);
            physicalization = &internalIt->second;
        }
        THOR_THROW_IF_FALSE(physicalization != nullptr);
        THOR_THROW_IF_FALSE(physicalization->descriptor == binding.descriptor);
    }

    THOR_THROW_IF_FALSE(expectedManagedInputs.size() == managedPartitionInputsShared.size());
    THOR_THROW_IF_FALSE(managedPartitionInputsShared.size() == managedPartitionInputs.size());
    for (size_t i = 0; i < managedPartitionInputsShared.size(); ++i) {
        THOR_THROW_IF_FALSE(managedPartitionInputsShared[i] != nullptr);
        THOR_THROW_IF_FALSE(managedPartitionInputs[i] == managedPartitionInputsShared[i].get());
        THOR_THROW_IF_FALSE(expectedManagedInputs.count(managedPartitionInputs[i]) == 1);
    }
}

uint64_t StampedNetwork::getFloatingPointOperationsCurrentBatchForward(uint64_t validExampleCount) {
    uint64_t total = 0;
    for (ThorImplementation::TrainableLayer* layer : trainableLayers) {
        THOR_THROW_IF_FALSE(layer != nullptr);
        total = checkedFlopAdd(total, layer->flopCountForward(validExampleCount), "StampedNetwork forward");
    }
    for (ThorImplementation::Layer* layer : otherLayers) {
        THOR_THROW_IF_FALSE(layer != nullptr);
        total = checkedFlopAdd(
            total,
            checkedFlopMul(
                layer->floatingPointOperationsPerExampleForward(), validExampleCount, "StampedNetwork forward"),
            "StampedNetwork forward");
    }
    return total;
}

uint64_t StampedNetwork::getFloatingPointOperationsCurrentBatchBackward(uint64_t validExampleCount) {
    uint64_t total = 0;
    for (ThorImplementation::TrainableLayer* layer : trainableLayers) {
        THOR_THROW_IF_FALSE(layer != nullptr);
        total = checkedFlopAdd(total, layer->flopCountBackward(validExampleCount), "StampedNetwork backward");
    }
    for (ThorImplementation::Layer* layer : otherLayers) {
        THOR_THROW_IF_FALSE(layer != nullptr);
        total = checkedFlopAdd(
            total,
            checkedFlopMul(
                layer->floatingPointOperationsPerExampleBackward(), validExampleCount, "StampedNetwork backward"),
            "StampedNetwork backward");
    }
    return total;
}

uint64_t StampedNetwork::getFloatingPointOperationsCurrentBatchTraining(uint64_t validExampleCount) {
    return checkedFlopAdd(getFloatingPointOperationsCurrentBatchForward(validExampleCount),
                          getFloatingPointOperationsCurrentBatchBackward(validExampleCount),
                          "StampedNetwork training");
}

LogicalWorkCount StampedNetwork::getLogicalWorkCurrentBatch(
    uint64_t validExampleCount,
    bool includeForward,
    bool includeBackward) {
    THOR_THROW_IF_FALSE(includeForward || includeBackward);

    LogicalWorkCount total;
    const char* where = includeForward && includeBackward
        ? "StampedNetwork training"
        : (includeForward ? "StampedNetwork forward" : "StampedNetwork backward");

    auto addFlops = [&](uint64_t contribution) {
        total.floatingPointOperations =
            checkedFlopAdd(total.floatingPointOperations, contribution, where);
    };
    auto addBytes = [&](uint64_t contribution) {
        total.bytes = checkedLogicalByteAdd(total.bytes, contribution, where);
    };

    for (ThorImplementation::TrainableLayer* layer : trainableLayers) {
        THOR_THROW_IF_FALSE(layer != nullptr);
        if (includeForward) {
            addFlops(layer->flopCountForward(validExampleCount));
            addBytes(layer->logicalByteCountForward(validExampleCount));
        }
        if (includeBackward) {
            addFlops(layer->flopCountBackward(validExampleCount));
            addBytes(layer->logicalByteCountBackward(validExampleCount));
        }
    }
    for (ThorImplementation::Layer* layer : otherLayers) {
        THOR_THROW_IF_FALSE(layer != nullptr);
        if (includeForward) {
            addFlops(checkedFlopMul(
                layer->floatingPointOperationsPerExampleForward(),
                validExampleCount,
                where));
            addBytes(layer->logicalByteCountForward(validExampleCount));
        }
        if (includeBackward) {
            addFlops(checkedFlopMul(
                layer->floatingPointOperationsPerExampleBackward(),
                validExampleCount,
                where));
            addBytes(layer->logicalByteCountBackward(validExampleCount));
        }
    }

    return total;
}

LogicalWorkCount StampedNetwork::getLogicalWorkCurrentBatchForward(uint64_t validExampleCount) {
    return getLogicalWorkCurrentBatch(validExampleCount, /*includeForward=*/true, /*includeBackward=*/false);
}

LogicalWorkCount StampedNetwork::getLogicalWorkCurrentBatchBackward(uint64_t validExampleCount) {
    return getLogicalWorkCurrentBatch(validExampleCount, /*includeForward=*/false, /*includeBackward=*/true);
}

LogicalWorkCount StampedNetwork::getLogicalWorkCurrentBatchTraining(uint64_t validExampleCount) {
    return getLogicalWorkCurrentBatch(validExampleCount, /*includeForward=*/true, /*includeBackward=*/true);
}

uint64_t StampedNetwork::getLogicalBytesCurrentBatchForward(uint64_t validExampleCount) {
    uint64_t total = 0;
    for (ThorImplementation::TrainableLayer* layer : trainableLayers) {
        THOR_THROW_IF_FALSE(layer != nullptr);
        total = checkedLogicalByteAdd(
            total, layer->logicalByteCountForward(validExampleCount), "StampedNetwork forward");
    }
    for (ThorImplementation::Layer* layer : otherLayers) {
        THOR_THROW_IF_FALSE(layer != nullptr);
        total = checkedLogicalByteAdd(
            total, layer->logicalByteCountForward(validExampleCount), "StampedNetwork forward");
    }
    return total;
}

uint64_t StampedNetwork::getLogicalBytesCurrentBatchBackward(uint64_t validExampleCount) {
    uint64_t total = 0;
    for (ThorImplementation::TrainableLayer* layer : trainableLayers) {
        THOR_THROW_IF_FALSE(layer != nullptr);
        total = checkedLogicalByteAdd(
            total, layer->logicalByteCountBackward(validExampleCount), "StampedNetwork backward");
    }
    for (ThorImplementation::Layer* layer : otherLayers) {
        THOR_THROW_IF_FALSE(layer != nullptr);
        total = checkedLogicalByteAdd(
            total, layer->logicalByteCountBackward(validExampleCount), "StampedNetwork backward");
    }
    return total;
}

uint64_t StampedNetwork::getLogicalBytesCurrentBatchTraining(uint64_t validExampleCount) {
    return checkedLogicalByteAdd(getLogicalBytesCurrentBatchForward(validExampleCount),
                                 getLogicalBytesCurrentBatchBackward(validExampleCount),
                                 "StampedNetwork training");
}


void StampedNetwork::reportStreamScratch(const std::string& context) {
    if (!ThorImplementation::gpuMemoryDiagnosticsEnabled())
        return;

    // The streams the stamp's layers process on (as initializeProcessingDataStreamJoin), deduplicated by id. Helper
    // streams are left out: Expression stages on helper lanes keep private workspaces.
    std::vector<Stream> streams;
    std::set<uint64_t> streamIds;
    auto appendLayerStreams = [&](Layer* layer) {
        if (layer == nullptr)
            return;
        for (const Stream& stream : layer->getProcessingStreams()) {
            if (stream.isInitialized() && streamIds.insert(stream.getId()).second)
                streams.push_back(stream);
        }
    };
    for (NetworkInput* input : inputs)
        appendLayerStreams(input);
    for (NetworkInput* input : managedPartitionInputs)
        appendLayerStreams(input);
    for (NetworkOutput* output : outputs)
        appendLayerStreams(output);
    for (TrainableLayer* trainableLayer : trainableLayers)
        appendLayerStreams(trainableLayer);
    for (Layer* layer : otherLayers)
        appendLayerStreams(layer);

    uint64_t totalBytes = 0;
    size_t streamsWithScratch = 0;
    for (const Stream& stream : streams) {
        const uint64_t capacity = stream.scratchCapacityBytes();
        if (capacity == 0)
            continue;
        streamsWithScratch += 1;
        totalBytes += capacity;
        std::printf("INFO Thor stream scratch: context=\"%s\" gpu=%u stream=%llu capacity=%s largest_lease=%s leases=%u "
                    "allocations=%llu\n",
                    context.c_str(),
                    gpuNum,
                    static_cast<unsigned long long>(stream.getId()),
                    ThorImplementation::formatGpuMemoryBytes(capacity).c_str(),
                    ThorImplementation::formatGpuMemoryBytes(stream.scratchRequiredBytes()).c_str(),
                    stream.scratchLeaseCount(),
                    static_cast<unsigned long long>(stream.scratchAllocationCount()));
    }
    std::printf("INFO Thor stream scratch summary: context=\"%s\" gpu=%u processing_streams=%zu with_scratch=%zu total=%s\n",
                context.c_str(),
                gpuNum,
                streams.size(),
                streamsWithScratch,
                ThorImplementation::formatGpuMemoryBytes(totalBytes).c_str());
    std::fflush(stdout);
}

namespace {

// A layer's tensors and the layers after it.
struct LayerView {
    std::vector<Tensor> featureInputs;
    std::vector<Tensor> errorInputs;
    std::vector<Tensor> errorOutputs;
    std::vector<Tensor> featureOutputs;
    std::vector<Layer*> nextLayers;
};

LayerView layerView(Layer* layer) {
    LayerView view;
    auto keep = [](std::vector<Tensor>& out, const std::optional<Tensor>& tensor) {
        if (tensor.has_value() && tensor->isInitialized())
            out.push_back(tensor.value());
    };
    if (auto* multi = dynamic_cast<MultiConnectionLayer*>(layer)) {
        for (const std::optional<Tensor>& tensor : multi->getFeatureInputs())
            keep(view.featureInputs, tensor);
        for (const std::optional<Tensor>& tensor : multi->getErrorInputs())
            keep(view.errorInputs, tensor);
        for (const std::optional<Tensor>& tensor : multi->getErrorOutputs())
            keep(view.errorOutputs, tensor);
        for (const std::optional<Tensor>& tensor : multi->getFeatureOutputs())
            keep(view.featureOutputs, tensor);
        for (const std::optional<Layer*>& next : multi->getNextLayers())
            if (next.has_value() && next.value() != nullptr)
                view.nextLayers.push_back(next.value());
    } else {
        keep(view.featureInputs, layer->getFeatureInput());
        keep(view.errorInputs, layer->getErrorInput());
        keep(view.errorOutputs, layer->getErrorOutput());
        keep(view.featureOutputs, layer->getFeatureOutput());
        const std::optional<Layer*> next = layer->getNextLayer();
        if (next.has_value() && next.value() != nullptr)
            view.nextLayers.push_back(next.value());
    }
    return view;
}

// The layer's dynamic type, demangled, without the namespace.
std::string layerTypeName(Layer* layer) {
    const char* mangled = typeid(*layer).name();
    int status = 0;
    char* demangled = abi::__cxa_demangle(mangled, nullptr, nullptr, &status);
    std::string name = status == 0 && demangled != nullptr ? std::string(demangled) : std::string(mangled);
    std::free(demangled);
    const size_t colon = name.rfind("::");
    return colon == std::string::npos ? name : name.substr(colon + 2);
}

struct ViewedLayers {
    std::vector<Layer*> layers;
    std::vector<LayerView> views;
};

// The layers and every layer reached from them, each once. A layer reached only as a successor still counts.
ViewedLayers withLayersAfter(const std::vector<Layer*>& from) {
    ViewedLayers all;
    std::unordered_set<Layer*> seen;
    const auto addLayer = [&](Layer* layer) {
        if (layer != nullptr && seen.insert(layer).second)
            all.layers.push_back(layer);
    };
    for (Layer* layer : from)
        addLayer(layer);
    for (size_t i = 0; i < all.layers.size(); ++i) {
        all.views.push_back(layerView(all.layers[i]));
        for (Layer* next : all.views.back().nextLayers)
            addLayer(next);
    }
    return all;
}

// Indexes of the layers in the order a forward runs them: each hands its outputs on, and one runs once its last input has
// arrived. Any it does not reach that way (a layer applied to its own output) are last.
std::vector<size_t> forwardOrder(const ViewedLayers& all) {
    std::unordered_map<Layer*, size_t> indexOf;
    for (size_t i = 0; i < all.layers.size(); ++i)
        indexOf.emplace(all.layers[i], i);
    std::vector<size_t> waitsFor(all.layers.size(), 0);
    for (const LayerView& view : all.views)
        for (Layer* next : view.nextLayers)
            waitsFor[indexOf.at(next)] += 1;
    std::vector<size_t> order;
    std::vector<bool> ran(all.layers.size(), false);
    const auto run = [&](size_t first) {
        std::vector<size_t> ready = {first};
        while (!ready.empty()) {
            // The arrival of an output: the last one that was handed on is the first to be followed.
            const size_t layer = ready.back();
            ready.pop_back();
            if (waitsFor[layer] > 0 && --waitsFor[layer] > 0)
                continue;
            if (ran[layer])
                continue;
            ran[layer] = true;
            order.push_back(layer);
            const std::vector<Layer*>& next = all.views[layer].nextLayers;
            for (auto it = next.rbegin(); it != next.rend(); ++it)
                ready.push_back(indexOf.at(*it));
        }
    };
    for (size_t i = 0; i < all.layers.size(); ++i)
        if (waitsFor[i] == 0 && !ran[i])
            run(i);
    for (size_t i = 0; i < all.layers.size(); ++i)
        if (!ran[i])
            order.push_back(i);
    return order;
}

// The GPU memory of a layer's tensors, each once. Where that is one tensor the layer only hands it on (Reshape, a
// TensorFanout's forward) and uses none, unless it `loads` it.
std::vector<ThorImplementation::MemoryTimeline::Use> memoryOf(std::initializer_list<const std::vector<Tensor>*> tensors, bool loads) {
    std::vector<ThorImplementation::MemoryTimeline::Use> uses;
    for (const std::vector<Tensor>* some : tensors) {
        for (const Tensor& tensor : *some) {
            if (tensor.valuesReleased() || tensor.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU)
                continue;
            const uintptr_t address = reinterpret_cast<uintptr_t>(tensor.getMemPtr<void>());
            if (std::none_of(uses.begin(), uses.end(), [&](const auto& use) { return use.address == address; }))
                uses.push_back({address, tensor.getArraySizeInBytes()});
        }
    }
    if (uses.size() < 2 && !loads)
        uses.clear();
    return uses;
}

// The network as NetworkKernelFusion takes it.
std::vector<NetworkKernelFusion::NetworkLayer> networkOf(const std::vector<Layer*>& owned) {
    const ViewedLayers all = withLayersAfter(owned);
    const std::vector<size_t> order = forwardOrder(all);
    // What layers wait for: the tensors `read` of a layer, with those that have each among their `written`.
    const auto awaited = [&](std::vector<Tensor> LayerView::* read, std::vector<Tensor> LayerView::* written) {
        std::unordered_map<uint64_t, std::vector<size_t>> writersOf;  // by tensor id
        for (size_t place = 0; place < order.size(); ++place)
            for (const Tensor& tensor : all.views[order[place]].*written)
                writersOf[tensor.getTensorId()].push_back(place);
        std::vector<std::vector<NetworkKernelFusion::Awaited>> ofLayers;
        for (size_t place = 0; place < order.size(); ++place) {
            std::vector<NetworkKernelFusion::Awaited>& ofLayer = ofLayers.emplace_back();
            for (const Tensor& tensor : all.views[order[place]].*read) {
                NetworkKernelFusion::Awaited& one = ofLayer.emplace_back(NetworkKernelFusion::Awaited{tensor, {}});
                for (size_t writer : writersOf[tensor.getTensorId()])
                    if (writer != place)
                        one.written_by.push_back(writer);
            }
        }
        return ofLayers;
    };
    std::vector<std::vector<NetworkKernelFusion::Awaited>> features = awaited(&LayerView::featureInputs, &LayerView::featureOutputs);
    std::vector<std::vector<NetworkKernelFusion::Awaited>> gradients = awaited(&LayerView::errorInputs, &LayerView::errorOutputs);
    std::vector<NetworkKernelFusion::NetworkLayer> network;
    for (size_t place = 0; place < order.size(); ++place) {
        const LayerView& view = all.views[order[place]];
        NetworkKernelFusion::NetworkLayer& layer = network.emplace_back();
        layer.layer = all.layers[order[place]];
        layer.name = layerTypeName(layer.layer);
        const auto* input = dynamic_cast<const NetworkInput*>(layer.layer);
        layer.loads = input != nullptr && !input->isPassThrough();
        layer.forward = memoryOf({&view.featureInputs, &view.featureOutputs}, layer.loads);
        if (const auto* shaper = dynamic_cast<const ThorImplementation::LossShaper*>(layer.layer); shaper != nullptr && shaper->isSummedWithLoss())
            layer.forward.clear();  // the loss's kernel does its work
        layer.backward = memoryOf({&view.errorInputs, &view.errorOutputs}, false);
        layer.features = std::move(features[place]);
        layer.gradients = std::move(gradients[place]);
    }
    return network;
}

}  // namespace

std::vector<Layer*> StampedNetwork::ownedLayers() const {
    std::vector<Layer*> layers;
    layers.insert(layers.end(), inputs.begin(), inputs.end());
    layers.insert(layers.end(), managedPartitionInputs.begin(), managedPartitionInputs.end());
    layers.insert(layers.end(), outputs.begin(), outputs.end());
    layers.insert(layers.end(), trainableLayers.begin(), trainableLayers.end());
    layers.insert(layers.end(), otherLayers.begin(), otherLayers.end());
    return layers;
}

void StampedNetwork::poolBackwardTensors(const std::string& context) {
    // Every physical layer of the stamp, once.
    const auto [layers, views] = withLayersAfter(ownedLayers());
    const size_t n = layers.size();

    std::set<uint64_t> activationIds;
    uint64_t activationBytes = 0;
    for (const LayerView& view : views)
        for (const Tensor& tensor : view.featureOutputs)
            if (activationIds.insert(tensor.getTensorId()).second)
                activationBytes += tensor.getArraySizeInBytes();

    // Backward units: the part of a layer's backward that runs once its own error inputs have arrived
    // (Layer::backwardUnitOfErrorInput). A layer applied more than once runs one backward per application, each
    // ordered only after its own downstream layers, so ordering is between units, not layers.
    std::map<std::pair<size_t, uint32_t>, size_t> unitIndex;
    std::vector<size_t> unitLayer;
    auto unitOf = [&](size_t layer, uint32_t unit) {
        const auto [it, inserted] = unitIndex.emplace(std::make_pair(layer, unit), unitLayer.size());
        if (inserted)
            unitLayer.push_back(layer);
        return it->second;
    };

    // Error tensors, by tensor id: which units write them (the backward of a downstream layer) and which read them.
    // Pass-through layers (Reshape, Flatten) hold the same tensor as error input and error output.
    struct ErrorTensor {
        Tensor tensor;  // the writer's handle
        uint64_t bytes = 0;
        std::set<size_t> writers;  // units
        std::set<size_t> readers;  // units
    };
    std::map<uint64_t, ErrorTensor> errorTensors;
    for (size_t i = 0; i < n; ++i) {
        for (const Tensor& tensor : views[i].errorOutputs) {
            ErrorTensor& entry = errorTensors[tensor.getTensorId()];
            entry.bytes = tensor.getArraySizeInBytes();
            entry.writers.insert(unitOf(i, layers[i]->backwardUnitOfErrorOutput(tensor)));
        }
        for (const Tensor& tensor : views[i].errorInputs) {
            ErrorTensor& entry = errorTensors[tensor.getTensorId()];
            entry.bytes = tensor.getArraySizeInBytes();
            entry.readers.insert(unitOf(i, layers[i]->backwardUnitOfErrorInput(tensor)));
        }
    }

    // An error tensor that more than one layer reads (an identity gradient a CustomLayer hands upstream in the tensor it
    // arrived in): each of them must leave it intact. Reshape and Flatten only pass it on.
    for (const auto& [id, entry] : errorTensors) {
        std::set<size_t> readerLayers;
        for (size_t readerUnit : entry.readers)
            if (dynamic_cast<Reshape*>(layers[unitLayer[readerUnit]]) == nullptr && dynamic_cast<Flatten*>(layers[unitLayer[readerUnit]]) == nullptr)
                readerLayers.insert(unitLayer[readerUnit]);
        if (readerLayers.size() < 2)
            continue;
        for (size_t reader : readerLayers)
            for (const Tensor& tensor : views[reader].errorInputs)
                if (tensor.getTensorId() == id)
                    layers[reader]->errorInputIsReadByOtherLayers(tensor);
    }

    // Backward ordering between units: a unit's backward starts after the backward of every unit that wrote one of
    // its error inputs has finished reading its own, and that chains. reaches[a][b] when b's backward is ordered
    // before a's (b downstream of a along error edges). Only error edges order backward work: a forward edge that
    // carries no gradient back does not, and neither does a path through a different application of a layer.
    const size_t units = unitLayer.size();
    std::vector<std::vector<size_t>> downstreamUnits(units);
    for (const auto& [id, entry] : errorTensors)
        for (size_t reader : entry.readers)
            for (size_t writer : entry.writers)
                if (reader != writer)
                    downstreamUnits[reader].push_back(writer);
    std::vector<std::vector<bool>> reaches(units, std::vector<bool>(units, false));
    for (size_t start = 0; start < units; ++start) {
        std::vector<size_t> stack(downstreamUnits[start].begin(), downstreamUnits[start].end());
        while (!stack.empty()) {
            const size_t at = stack.back();
            stack.pop_back();
            if (reaches[start][at])
                continue;
            reaches[start][at] = true;
            stack.insert(stack.end(), downstreamUnits[at].begin(), downstreamUnits[at].end());
        }
    }
    // A layer one of whose units is ordered after another of its units (a layer applied to its own output) is on a
    // cycle at the layer level, where it is set up and swapped as one; its edges stay private.
    std::vector<bool> layerOnCycle(n, false);
    for (size_t a = 0; a < units; ++a)
        for (size_t b = 0; b < units; ++b)
            if (unitLayer[a] == unitLayer[b] && reaches[a][b])
                layerOnCycle[unitLayer[a]] = true;
    uint64_t errorBytes = 0;
    for (const auto& [id, entry] : errorTensors)
        errorBytes += entry.bytes;

    // Reshape and Flatten pass every error tensor on; a layer that hands an error input upstream as its error output
    // (Layer::passesErrorTensorThrough) passes that one.
    auto isPassThrough = [&](size_t i, uint64_t id) {
        if (dynamic_cast<Reshape*>(layers[i]) != nullptr || dynamic_cast<Flatten*>(layers[i]) != nullptr)
            return true;
        for (const Tensor& tensor : views[i].errorInputs)
            if (tensor.getTensorId() == id)
                return layers[i]->passesErrorTensorThrough(tensor);
        return false;
    };
    // A reader whose last read of an error input comes before the point its upstream layers' backward is ordered
    // after (Layer::readsErrorInputOnlyBeforeUpstreamBackward): CustomLayer, and the TrainableLayer norms (GroupNorm
    // with InstanceNorm on it, BatchNormalization) where they pass a gradient upstream. Reshape and Flatten only pass the
    // tensor on. The rest stay private.
    auto checkedReader = [&](size_t i, const Tensor& errorInput) {
        return isPassThrough(i, errorInput.getTensorId()) || layers[i]->readsErrorInputOnlyBeforeUpstreamBackward(errorInput);
    };

    // Why each edge stays private, for the report.
    struct PrivateStats {
        uint64_t edges = 0;
        uint64_t bytes = 0;
    };
    std::map<std::string, PrivateStats> privateReasons;
    std::vector<std::pair<size_t, uint64_t>> order;  // (writer's upstream count: larger is earlier in backward, id)
    std::map<uint64_t, size_t> rootWriterOf;
    std::vector<std::pair<uint64_t, size_t>> writerOfOne;  // the tensors that could be pooled, but for a writer that cannot move them, and the layer that is it
    for (auto& [id, entry] : errorTensors) {
        std::set<std::string> reasons;
        if (entry.readers.empty())
            reasons.insert("(no reader)");
        for (size_t readerUnit : entry.readers) {
            const size_t reader = unitLayer[readerUnit];
            for (const Tensor& tensor : views[reader].errorInputs) {
                if (tensor.getTensorId() == id && !checkedReader(reader, tensor))
                    reasons.insert(layerTypeName(layers[reader]));
            }
        }
        // The writer that computes the tensor: the one that does not also read it. It must be able to move its error
        // output (Layer::canReplaceErrorOutput); other writers may only be pass-through layers.
        std::optional<size_t> rootWriter;
        for (size_t writerUnit : entry.writers) {
            const size_t writer = unitLayer[writerUnit];
            if (entry.readers.count(writerUnit) != 0) {
                if (!isPassThrough(writer, id))
                    reasons.insert("(read and written by " + layerTypeName(layers[writer]) + ")");
                continue;
            }
            if (rootWriter.has_value())
                reasons.insert("(two writers)");
            rootWriter = writerUnit;
        }
        if (!rootWriter.has_value())
            reasons.insert("(no writer)");
        const bool staysWhereItIs = rootWriter.has_value() && !layers[unitLayer[rootWriter.value()]]->canReplaceErrorOutput();
        if (staysWhereItIs)
            reasons.insert("written by " + layerTypeName(layers[unitLayer[rootWriter.value()]]));
        // A layer on a cycle is left out, and the swap must happen before any of the layers holding the tensor has
        // compiled against it.
        std::set<size_t> holders;
        for (size_t unit : entry.readers)
            holders.insert(unitLayer[unit]);
        for (size_t unit : entry.writers)
            holders.insert(unitLayer[unit]);
        for (size_t holder : holders) {
            if (layerOnCycle[holder])
                reasons.insert("(on a cycle)");
            if (layers[holder]->isCompiled())
                reasons.insert("(compiled before pooling: " + layerTypeName(layers[holder]) + ")");
        }
        if (reasons.empty() || (staysWhereItIs && reasons.size() == 1))
            writerOfOne.emplace_back(id, unitLayer[rootWriter.value()]);
        if (!reasons.empty()) {
            for (const std::string& reason : reasons) {
                privateReasons[reason].edges += 1;
                privateReasons[reason].bytes += entry.bytes;
            }
            continue;
        }
        for (const Tensor& tensor : views[unitLayer[rootWriter.value()]].errorOutputs)
            if (tensor.getTensorId() == id)
                entry.tensor = tensor;
        THOR_THROW_IF_FALSE(entry.tensor.isInitialized());
        rootWriterOf[id] = rootWriter.value();
        size_t upstreamCount = 0;
        for (size_t other = 0; other < units; ++other)
            upstreamCount += reaches[other][rootWriter.value()] ? 1 : 0;
        order.emplace_back(upstreamCount, id);
    }
    std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });

    // Where kernels are fused (NetworkKernelFusion), the gradient of x of a convolution, or of a normalization that runs
    // its own kernels, its sum with a skip's gradient (a TensorFanout's) and the gradient of the pointwise layer before them
    // can be one kernel, which reads the first layer's error input while it writes the pointwise layer's error output: the
    // pointwise unit counts as a reader of the former, so the two never share a buffer. A chain of convolutions with
    // activations between them takes one buffer more for it.
    // So can the gradient of an upsampling or a pooling, and there the backward of the pointwise layer after it
    // too, which makes what it reads: that one's error input is read, by other elements, while the kernel writes the
    // resampling's error output, or that of the pointwise layer before it.
    std::map<uint64_t, std::set<size_t>> fusedReadersOf;
    if (ThorImplementation::ScopedKernelFusion::active()) {
        // The one unit that reads the tensor, a fanout that only hands it on aside.
        const auto onlyReader = [&](uint64_t id) -> std::optional<size_t> {
            std::vector<size_t> readers;
            for (size_t unit : errorTensors.at(id).readers) {
                const std::vector<Tensor>& handedOn = views[unitLayer[unit]].errorOutputs;
                const bool handsOn = dynamic_cast<TensorFanout*>(layers[unitLayer[unit]]) != nullptr &&
                                     std::any_of(handedOn.begin(), handedOn.end(), [&](const Tensor& tensor) { return tensor.getTensorId() == id; });
                if (!handsOn)
                    readers.push_back(unit);
            }
            return readers.size() == 1 ? std::optional<size_t>(readers.front()) : std::nullopt;
        };
        const auto isPointwise = [&](size_t unit) {
            auto* expression = dynamic_cast<CustomLayer*>(layers[unitLayer[unit]]);
            return expression != nullptr && expression->isPointwiseBeforeCompile();
        };
        for (const auto& [id, entry] : errorTensors) {
            for (size_t writer : entry.writers) {
                Layer* const layer = layers[unitLayer[writer]];
                auto* expression = dynamic_cast<CustomLayer*>(layer);
                const bool isNorm = dynamic_cast<ThorImplementation::FusableNormApply*>(layer) != nullptr;
                const bool resamples = !isNorm && expression != nullptr && expression->isResamplingBeforeCompile();
                if (!isNorm && !resamples && (expression == nullptr || !expression->isDirectConvolutionBeforeCompile()))
                    continue;
                std::optional<size_t> reader = onlyReader(id);
                if (reader.has_value() && dynamic_cast<TensorFanout*>(layers[unitLayer[*reader]]) != nullptr) {
                    const std::vector<Tensor>& sum = views[unitLayer[*reader]].errorOutputs;
                    reader = sum.size() == 1 ? onlyReader(sum.front().getTensorId()) : std::nullopt;
                }
                if (reader.has_value() && !isPointwise(*reader))
                    reader.reset();
                for (const Tensor& tensor : views[unitLayer[writer]].errorInputs) {
                    if (reader.has_value())
                        fusedReadersOf[tensor.getTensorId()].insert(*reader);
                    // What makes a resampling's error input, where it alone reads that.
                    if (!resamples || onlyReader(tensor.getTensorId()) != writer)
                        continue;
                    for (size_t maker : errorTensors.at(tensor.getTensorId()).writers) {
                        if (!isPointwise(maker))
                            continue;
                        for (const Tensor& made : views[unitLayer[maker]].errorInputs) {
                            fusedReadersOf[made.getTensorId()].insert(writer);
                            if (reader.has_value())
                                fusedReadersOf[made.getTensorId()].insert(*reader);
                        }
                    }
                }
            }
        }
    }

    // Greedy byte pool, in backward order. A tensor takes a buffer when its writing unit is upstream of every reading
    // unit of everything already in it: the backward completion events that already order the units then put each
    // earlier tensor's last read before this tensor's first write. A buffer is as large as its largest tensor.
    struct Buffer {
        uint64_t bytes = 0;
        TensorPlacement placement;
        std::vector<uint64_t> occupants;
    };
    std::vector<Buffer> buffers;
    for (const auto& [rank, id] : order) {
        (void)rank;
        const ErrorTensor& tensor = errorTensors.at(id);
        const size_t writer = rootWriterOf.at(id);
        std::optional<size_t> best;
        for (size_t b = 0; b < buffers.size(); ++b) {
            if (buffers[b].placement != tensor.tensor.getPlacement())
                continue;
            bool free = true;
            for (uint64_t occupantId : buffers[b].occupants) {
                for (size_t reader : errorTensors.at(occupantId).readers)
                    free = free && reaches[writer][reader];
                for (size_t reader : fusedReadersOf[occupantId])
                    free = free && reaches[writer][reader];
            }
            if (!free)
                continue;
            // The smallest buffer that already fits; else the largest, which grows least.
            if (!best.has_value()) {
                best = b;
            } else {
                const bool fits = buffers[b].bytes >= tensor.bytes;
                const bool bestFits = buffers[best.value()].bytes >= tensor.bytes;
                if ((fits && (!bestFits || buffers[b].bytes < buffers[best.value()].bytes)) ||
                    (!fits && !bestFits && buffers[b].bytes > buffers[best.value()].bytes))
                    best = b;
            }
        }
        if (!best.has_value()) {
            buffers.push_back(Buffer{.bytes = 0, .placement = tensor.tensor.getPlacement(), .occupants = {}});
            best = buffers.size() - 1;
        }
        buffers[best.value()].bytes = std::max(buffers[best.value()].bytes, tensor.bytes);
        buffers[best.value()].occupants.push_back(id);
    }

    // Allocate the buffers and move each pooled edge onto the start of its buffer. A buffer with one occupant saves
    // nothing, so its tensor keeps its own allocation.
    uint64_t pooledBytes = 0;
    uint64_t pooledEdges = 0;
    uint64_t sharedBuffers = 0;
    uint64_t soloBytes = 0;
    backwardPoolBuffers.clear();
    std::map<uint64_t, uint64_t> idInPool;  // by the id before
    for (const Buffer& buffer : buffers) {
        if (buffer.occupants.size() < 2) {
            for (uint64_t id : buffer.occupants)
                soloBytes += errorTensors.at(id).bytes;
            continue;
        }
        ThorImplementation::ScopedGpuAllocationContext allocationContext("backward_tensor_pool");
        Tensor allocation(buffer.placement, TensorDescriptor(DataType::UINT8, {buffer.bytes}));
        for (uint64_t id : buffer.occupants) {
            const ErrorTensor& entry = errorTensors.at(id);
            const Tensor pooled = Tensor::startOfAllocation(allocation, entry.tensor.getDescriptor());
            THOR_THROW_IF_FALSE(layers[unitLayer[rootWriterOf.at(id)]]->replaceErrorOutput(entry.tensor, pooled));
            for (size_t reader : entry.readers)
                layers[unitLayer[reader]]->errorInputIsPooled(pooled);
            idInPool.emplace(id, pooled.getTensorId());
            pooledEdges += 1;
        }
        backwardPoolBuffers.push_back(allocation);
        pooledBytes += buffer.bytes;
        sharedBuffers += 1;
    }

    // Where kernels are fused, a layer may write the gradient before its own activation over the one that arrives, which it
    // alone reads. The kernel that makes that one can then be one with this, launched before the layer's own plan runs: in the
    // arena of the plan's stream, other plans could write there in between (PlanTemporaryArena). (By the pool's rules nobody
    // looks at such a tensor once its reader's backward has run.)
    if (ThorImplementation::ScopedKernelFusion::active()) {
        for (const auto& [id, writer] : writerOfOne) {
            auto* const expression = dynamic_cast<CustomLayer*>(layers[writer]);
            if (expression != nullptr ? expression->makesGradientsInLibraryKernelsBeforeCompile() : dynamic_cast<ThorImplementation::OwnKernels*>(layers[writer]) == nullptr)
                continue;
            std::set<size_t> readers;
            for (const size_t unit : errorTensors.at(id).readers)
                if (Layer* const reader = layers[unitLayer[unit]]; dynamic_cast<Reshape*>(reader) == nullptr && dynamic_cast<Flatten*>(reader) == nullptr)
                    readers.insert(unitLayer[unit]);
            if (readers.size() != 1)
                continue;
            const auto pooled = idInPool.find(id);
            if (auto* const reader = dynamic_cast<CustomLayer*>(layers[*readers.begin()]); reader != nullptr)
                reader->errorInputMayBeWrittenOver(pooled != idInPool.end() ? pooled->second : id);
        }
    }

    if (!ThorImplementation::gpuMemoryDiagnosticsEnabled())
        return;
    uint64_t privateBytes = soloBytes;
    for (const auto& [id, entry] : errorTensors)
        if (rootWriterOf.count(id) == 0)
            privateBytes += entry.bytes;
    std::printf("INFO Thor backward tensor pool: context=\"%s\" gpu=%u layers=%zu activations=%s error_tensors=%zu "
                "error_bytes=%s pooled_edges=%llu buffers=%llu pool_bytes=%s private_bytes=%s held=%s\n",
                context.c_str(),
                gpuNum,
                n,
                ThorImplementation::formatGpuMemoryBytes(activationBytes).c_str(),
                errorTensors.size(),
                ThorImplementation::formatGpuMemoryBytes(errorBytes).c_str(),
                static_cast<unsigned long long>(pooledEdges),
                static_cast<unsigned long long>(sharedBuffers),
                ThorImplementation::formatGpuMemoryBytes(pooledBytes).c_str(),
                ThorImplementation::formatGpuMemoryBytes(privateBytes).c_str(),
                ThorImplementation::formatGpuMemoryBytes(pooledBytes + privateBytes).c_str());
    for (const auto& [reason, stats] : privateReasons) {
        std::printf("INFO Thor backward tensor pool private edges: context=\"%s\" gpu=%u reason=%s edges=%llu bytes=%s\n",
                    context.c_str(),
                    gpuNum,
                    reason.c_str(),
                    static_cast<unsigned long long>(stats.edges),
                    ThorImplementation::formatGpuMemoryBytes(stats.bytes).c_str());
    }
    std::fflush(stdout);
}

void StampedNetwork::fuseKernels(bool inferenceOnly) {
    for (Layer* const layer : ownedLayers())
        if (auto* const shaper = dynamic_cast<ThorImplementation::LossShaper*>(layer); shaper != nullptr) shaper->sumWithLoss();
    kernelFusion = std::make_shared<NetworkKernelFusion>([owned = ownedLayers()]() { return networkOf(owned); }, inferenceOnly);
}

void StampedNetwork::initializeProcessingDataStreamJoin() {
    THOR_THROW_IF_FALSE(!inputs.empty());

    processingDataStreams.clear();
    processingDataStreamEvents.clear();

    const Stream processingStream = inputs[0]->getStream();
    std::set<uint64_t> streamIds;
    streamIds.insert(processingStream.getId());

    auto appendStream = [&](const Stream& stream) {
        // getProcessingStreams() may omit unused handles entirely, but tolerate
        // an uninitialized handle defensively. Distinct layers commonly share
        // fanout/data/gradient-pool streams, so deduplicate by CUDA stream id.
        if (!stream.isInitialized())
            return;
        THOR_THROW_IF_FALSE(stream.getGpuNum() == processingStream.getGpuNum());
        if (!streamIds.insert(stream.getId()).second)
            return;
        processingDataStreams.push_back(stream);
        processingDataStreamEvents.emplace_back(stream.getGpuNum(), false, false);
    };

    auto appendLayerStreams = [&](Layer* layer) {
        THOR_THROW_IF_FALSE(layer != nullptr);
        for (const Stream& stream : layer->getProcessingStreams())
            appendStream(stream);
    };

    for (NetworkInput* input : inputs)
        appendLayerStreams(input);
    for (NetworkInput* input : managedPartitionInputs)
        appendLayerStreams(input);
    for (NetworkOutput* output : outputs)
        appendLayerStreams(output);
    for (TrainableLayer* trainableLayer : trainableLayers)
        appendLayerStreams(trainableLayer);
    for (Layer* layer : otherLayers)
        appendLayerStreams(layer);
}

void StampedNetwork::joinProcessingDataStreams(const Stream& processingStream) {
    THOR_THROW_IF_FALSE(processingDataStreams.size() == processingDataStreamEvents.size());
    for (size_t i = 0; i < processingDataStreams.size(); ++i) {
        processingDataStreams[i].putEvent(processingDataStreamEvents[i], false, false);
        processingStream.waitEvent(processingDataStreamEvents[i]);
    }
}

void StampedNetwork::setActiveTrainingLossRoots(const std::vector<Thor::Tensor>& activeRawLossRoots) {
    appliedTrainingLossRoots.valid = false;
    for (const Thor::Tensor& rawLossRoot : activeRawLossRoots) {
        THOR_THROW_IF_FALSE(rawLossRoot.isInitialized());
    }

    std::set<ThorImplementation::Loss*> activePhysicalLosses;
    for (const Thor::Tensor& rawLossRoot : activeRawLossRoots) {
        // Training roots are owned by the logical Loss, not by the last
        // physical layer routing its output. In particular, a multi-consumer
        // RAW loss is routed through TensorFanout, which is not a Loss.
        auto apiOwnerIt = apiTensorToApiDrivingLayerShared.find(rawLossRoot);
        if (apiOwnerIt == apiTensorToApiDrivingLayerShared.end()) {
            throw std::runtime_error("Active raw loss tensor with original id " + std::to_string(rawLossRoot.getOriginalId()) +
                                     " has no semantic producer in the stamped network.");
        }
        auto apiLoss = std::dynamic_pointer_cast<Thor::Loss>(apiOwnerIt->second);
        if (apiLoss == nullptr || apiLoss->getRawLoss().getOriginalId() != rawLossRoot.getOriginalId()) {
            throw std::runtime_error("Active raw loss tensor with original id " + std::to_string(rawLossRoot.getOriginalId()) +
                                     " is not produced by an API loss layer.");
        }
        auto physicalOwnerIt = apiLayerToPhysicalLayerShared.find(apiLoss->getId());
        if (physicalOwnerIt == apiLayerToPhysicalLayerShared.end()) {
            throw std::runtime_error("Active raw loss tensor with original id " + std::to_string(rawLossRoot.getOriginalId()) +
                                     " has no physical loss implementation.");
        }
        auto physicalLoss = std::dynamic_pointer_cast<ThorImplementation::Loss>(physicalOwnerIt->second);
        if (physicalLoss == nullptr) {
            throw std::runtime_error("Active raw loss tensor with original id " + std::to_string(rawLossRoot.getOriginalId()) +
                                     " maps to a non-loss physical implementation.");
        }
        activePhysicalLosses.insert(physicalLoss.get());
    }

    for (const auto& [apiLayerId, physicalLayer] : apiLayerToPhysicalLayerShared) {
        (void)apiLayerId;
        std::shared_ptr<ThorImplementation::Loss> physicalLoss = std::dynamic_pointer_cast<ThorImplementation::Loss>(physicalLayer);
        if (physicalLoss == nullptr) {
            continue;
        }

        const bool active = activePhysicalLosses.count(physicalLoss.get()) != 0;
        physicalLoss->setTrainingActive(active);
        if (!active) {
            physicalLoss->pruneTrainingBackpropPathIfInactive();
        }
    }
}

void StampedNetwork::setTrainingDropoutEnabled(bool enabled) {
    for (const auto& [apiLayerId, physicalLayer] : apiLayerToPhysicalLayerShared) {
        (void)apiLayerId;
        std::shared_ptr<TrainingDropoutControllable> controllable =
            std::dynamic_pointer_cast<TrainingDropoutControllable>(physicalLayer);
        if (controllable != nullptr) {
            controllable->setTrainingDropoutEnabled(enabled);
        }
    }
}

bool StampedNetwork::isTrainingDropoutEnabled() const {
    for (const auto& [apiLayerId, physicalLayer] : apiLayerToPhysicalLayerShared) {
        (void)apiLayerId;
        std::shared_ptr<TrainingDropoutControllable> controllable =
            std::dynamic_pointer_cast<TrainingDropoutControllable>(physicalLayer);
        if (controllable != nullptr && !controllable->isTrainingDropoutEnabled()) {
            return false;
        }
    }
    return true;
}

std::vector<PartialBatchIncompatibility>
StampedNetwork::getPartialBatchIncompatibilities() const {
    std::vector<PartialBatchIncompatibility> incompatibilities;
    std::set<Layer*> seen;
    auto inspect = [&](Layer* layer) {
        THOR_THROW_IF_FALSE(layer != nullptr);
        if (!seen.insert(layer).second || layer->supportsPartialBatches()) {
            return;
        }
        uint64_t reportedLayerId = layer->getId();
        const auto apiLayerIt = physicalLayerToApiLayer.find(layer);
        if (apiLayerIt != physicalLayerToApiLayer.end()) {
            reportedLayerId = apiLayerIt->second;
        }
        incompatibilities.push_back(PartialBatchIncompatibility{
            reportedLayerId, layer->getName(), layer->getType()});
    };
    for (TrainableLayer* layer : trainableLayers) {
        inspect(layer);
    }
    for (Layer* layer : otherLayers) {
        inspect(layer);
    }
    std::sort(
        incompatibilities.begin(),
        incompatibilities.end(),
        [](const PartialBatchIncompatibility& lhs,
           const PartialBatchIncompatibility& rhs) {
            return std::tie(lhs.layerId, lhs.layerType, lhs.layerName) <
                   std::tie(rhs.layerId, rhs.layerType, rhs.layerName);
        });
    return incompatibilities;
}

uint32_t StampedNetwork::getNumTrainingDropoutControllableLayers() const {
    uint32_t count = 0;
    for (const auto& [apiLayerId, physicalLayer] : apiLayerToPhysicalLayerShared) {
        (void)apiLayerId;
        if (std::dynamic_pointer_cast<TrainingDropoutControllable>(physicalLayer) != nullptr) {
            ++count;
        }
    }
    return count;
}

std::vector<uint64_t> StampedNetwork::getActiveTrainingRawLossOriginalIdsForDebug() const {
    std::vector<uint64_t> result;
    for (const auto& [apiTensor, physicalLayer] : apiTensorToPhysicalDrivingLayerShared) {
        std::shared_ptr<ThorImplementation::Loss> physicalLoss = std::dynamic_pointer_cast<ThorImplementation::Loss>(physicalLayer);
        if (physicalLoss != nullptr && physicalLoss->isTrainingActive()) {
            result.push_back(apiTensor.getOriginalId());
        }
    }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

std::vector<Event> StampedNetwork::getSynchronizeEvents() const {
    std::vector<Event> events;
    std::set<const Layer*> visitedLayers;

    auto appendLayerEvents = [&](const auto& layers) {
        for (const auto& layer : layers) {
            if (layer == nullptr || !visitedLayers.insert(layer.get()).second)
                continue;
            std::vector<Event> layerEvents = layer->getSynchronizeEvents();
            events.insert(events.end(),
                          std::make_move_iterator(layerEvents.begin()),
                          std::make_move_iterator(layerEvents.end()));
        }
    };

    appendLayerEvents(inputsShared);
    appendLayerEvents(managedPartitionInputsShared);
    appendLayerEvents(outputsShared);
    appendLayerEvents(trainableLayersShared);
    appendLayerEvents(otherLayersShared);
    if (std::optional<Event> metadataUploaded = batchMetadataRing->synchronizeEvent(); metadataUploaded.has_value())
        events.push_back(std::move(metadataUploaded.value()));
    return events;
}


void StampedNetwork::initialize(bool initializeWeights, bool copyWeightsFromOtherStamp, StampedNetwork *otherStamp) {
    // First, ensure the shared pointers and raw pointers match
    for (auto it = inputsShared.begin(); it != inputsShared.end(); ++it)
        THOR_THROW_IF_FALSE(count(inputs, it->get()) == 1);
    for (auto it = managedPartitionInputsShared.begin(); it != managedPartitionInputsShared.end(); ++it)
        THOR_THROW_IF_FALSE(count(managedPartitionInputs, it->get()) == 1);
    for (auto it = outputsShared.begin(); it != outputsShared.end(); ++it)
        THOR_THROW_IF_FALSE(count(outputs, it->get()) == 1);
    for (auto it = trainableLayersShared.begin(); it != trainableLayersShared.end(); ++it)
        THOR_THROW_IF_FALSE(count(trainableLayers, it->get()) == 1);
    for (auto it = otherLayersShared.begin(); it != otherLayersShared.end(); ++it)
        THOR_THROW_IF_FALSE(count(otherLayers, it->get()) == 1);
    for (auto it = apiTensorToPhysicalDrivingLayerShared.begin(); it != apiTensorToPhysicalDrivingLayerShared.end(); ++it) {
        THOR_THROW_IF_FALSE(apiTensorToPhysicalDrivingLayer.count(it->first) == 1);
        THOR_THROW_IF_FALSE(apiTensorToPhysicalDrivingLayer[it->first] == it->second.get());
    }
    for (auto it = apiLayerToPhysicalLayerShared.begin(); it != apiLayerToPhysicalLayerShared.end(); ++it) {
        THOR_THROW_IF_FALSE(apiLayerToPhysicalLayer.count(it->first) == 1);
        THOR_THROW_IF_FALSE(apiLayerToPhysicalLayer[it->first] == it->second.get());
    }
    for (auto it = physicalLayerToApiLayerShared.begin(); it != physicalLayerToApiLayerShared.end(); ++it) {
        THOR_THROW_IF_FALSE(physicalLayerToApiLayer.count(it->first.get()) == 1);
        THOR_THROW_IF_FALSE(physicalLayerToApiLayer[it->first.get()] == it->second);
    }
    for (auto it = apiTensorToApiDrivingLayerShared.begin(); it != apiTensorToApiDrivingLayerShared.end(); ++it) {
        THOR_THROW_IF_FALSE(apiTensorToApiDrivingLayer.count(it->first) == 1);
        THOR_THROW_IF_FALSE(apiTensorToApiDrivingLayer[it->first] == it->second.get());
    }
    for (auto it = inputNamedShared.begin(); it != inputNamedShared.end(); ++it) {
        THOR_THROW_IF_FALSE(inputNamed.count(it->first) == 1);
        THOR_THROW_IF_FALSE(inputNamed[it->first] == it->second.get());
    }
    for (auto it = raggedInputNamedShared.begin(); it != raggedInputNamedShared.end(); ++it) {
        THOR_THROW_IF_FALSE(raggedInputNamed.count(it->first) == 1);
        THOR_THROW_IF_FALSE(raggedInputNamed[it->first].valuesInputName == it->second.valuesInputName);
        THOR_THROW_IF_FALSE(raggedInputNamed[it->first].partitionInputName == it->second.partitionInputName);
        THOR_THROW_IF_FALSE(raggedInputNamed[it->first].descriptor == it->second.descriptor);
        THOR_THROW_IF_FALSE(raggedInputNamed[it->first].rowPartitionId == it->second.rowPartitionId);
    }
    for (auto it = outputNamedShared.begin(); it != outputNamedShared.end(); ++it) {
        THOR_THROW_IF_FALSE(outputNamed.count(it->first) == 1);
        THOR_THROW_IF_FALSE(outputNamed[it->first] == it->second.get());
    }
}

// Note that all processing is finished at the end of any input stream of the stamp.
// Note *input* stream - this is not the case for the batch-source streams
Event StampedNetwork::sendBatch(const Batch& batchInputs,
                                std::map<std::string, Tensor> &batchOutputs,
                                std::map<std::string, Event> &outputReadyEvents,
                                bool isInferenceOnly,
                                Event* reusableProcessingFinishedEvent,
                                bool waitForOutputsOnProcessingStream,
                                BatchSubmissionTiming* submitTiming,
                                std::optional<uint32_t> outputSlotIndex) {
    std::map<std::string, PhysicalBatchInput> physicalBatchInputs;
    std::optional<uint32_t> physicalBatchCapacity;
    const auto unwrapStart = timingNow(submitTiming);

    auto requireConsistentBatchCapacity = [&physicalBatchCapacity](uint64_t candidate) {
        THOR_THROW_IF_FALSE(candidate <= std::numeric_limits<uint32_t>::max());
        if (!physicalBatchCapacity.has_value()) {
            physicalBatchCapacity = static_cast<uint32_t>(candidate);
        } else {
            THOR_THROW_IF_FALSE(physicalBatchCapacity.value() == candidate);
        }
    };

    std::map<RowPartitionId, std::vector<uint64_t>> submittedHostOffsetsByPartition;
    // One ragged input's packed values, with its batch's authoritative host partition. Inputs that share a partition must
    // agree on it; the owning input's values also carry it, and feed the Thor-managed device representations.
    auto submitRaggedInput = [&](const std::string& name,
                                 const RaggedInputBinding& binding,
                                 const std::vector<uint64_t>& hostOffsets,
                                 PhysicalBatchInput valuesInput) {
        const RowPartitionDescriptor partitionDescriptor = binding.descriptor.getRowPartition();
        THOR_THROW_IF_FALSE(binding.rowPartitionId != 0);
        auto [it, inserted] = submittedHostOffsetsByPartition.emplace(binding.rowPartitionId, hostOffsets);
        if (!inserted && it->second != hostOffsets) {
            throw std::runtime_error(
                "StampedNetwork::sendBatch ragged inputs sharing logical partition " +
                std::to_string(binding.rowPartitionId) +
                " were submitted with different authoritative host offsets.");
        }
        if (binding.ownsPartition()) {
            // The owning packed-values input is also the host-state carrier.
            // Publishing metadata here costs no device partition allocation and
            // lets HOST_EXTENT consumers route to an ordinary values tensor.
            valuesInput.rowPartitionHostState = RowPartitionHostState{
                partitionDescriptor, binding.rowPartitionId, hostOffsets};
        }
        THOR_THROW_IF_FALSE(
            physicalBatchInputs.emplace(binding.valuesInputName, std::move(valuesInput)).second);
        if (binding.ownsPartition()) {
            // The physical offsets input is hidden from the user-visible input
            // map. Thor populates it from the authoritative host partition
            // using the same managed NetworkInput ring as the other managed partition inputs.
            auto physicalizationIt = externalRowPartitions.find(binding.rowPartitionId);
            THOR_THROW_IF_FALSE(physicalizationIt != externalRowPartitions.end());
            if (physicalizationIt->second.activeCountInput != nullptr) {
                const std::string& physicalInputName =
                    physicalizationIt->second.activeCountInput->getName();
                THOR_THROW_IF_FALSE(
                    physicalBatchInputs.emplace(
                        physicalInputName,
                        PhysicalBatchInput{ManagedRowPartitionOffsetsInput{
                            partitionDescriptor,
                            hostOffsets,
                            binding.rowPartitionId,
                            /*activeCountOnly=*/true}}).second);
            }
            if (physicalizationIt->second.offsetsInput != nullptr) {
                const std::string& physicalInputName = physicalizationIt->second.offsetsInput->getName();
                THOR_THROW_IF_FALSE(
                    physicalBatchInputs.emplace(
                        physicalInputName,
                        PhysicalBatchInput{ManagedRowPartitionOffsetsInput{
                            partitionDescriptor,
                            hostOffsets,
                            binding.rowPartitionId,
                            /*activeCountOnly=*/false}}).second);
            }
        }
    };

    for (const auto& [name, value] : batchInputs.values()) {
        const std::optional<Thor::BatchSourceReference> sourceReference =
            batchInputs.getSourceReference(name);
        if (std::holds_alternative<Tensor>(value)) {
            Tensor inputTensor = std::get<Tensor>(value);
            auto raggedIt = raggedInputNamed.find(name);
            if (raggedIt != raggedInputNamed.end()) {
                const RaggedInputBinding& binding = raggedIt->second;
                if (binding.ownsPartition()) {
                    throw std::runtime_error(
                        "StampedNetwork::sendBatch partition-owning ragged input '" + name +
                        "' requires a PhysicalRaggedTensor; only shared-partition ragged inputs may be supplied as packed PhysicalTensor values.");
                }
                if (inputTensor.getDescriptor() != binding.descriptor.getValuesDescriptor()) {
                    throw std::runtime_error(
                        "StampedNetwork::sendBatch shared-partition ragged input '" + name +
                        "' values descriptor mismatch: received=" + inputTensor.getDescriptor().toString() +
                        " expected=" + binding.descriptor.getValuesDescriptor().toString() + ".");
                }
                requireConsistentBatchCapacity(binding.descriptor.getBatchSize());
                THOR_THROW_IF_FALSE(
                    physicalBatchInputs.emplace(
                        binding.valuesInputName,
                        PhysicalBatchInput{inputTensor, sourceReference}).second);
            } else {
                // A ragged input's physical NetworkInputs (its packed values and any Thor-managed partition carrier)
                // are fed by Thor from the logical RaggedTensor; a Batch may not name them directly.
                for (const auto& [logicalName, binding] : raggedInputNamed) {
                    if (binding.valuesInputName == name) {
                        throw std::logic_error("StampedNetwork::sendBatch input '" + name +
                                               "' is the physical values input of RaggedNetworkInput '" + logicalName +
                                               "'; submit '" + logicalName + "' as a RaggedTensor instead.");
                    }
                }
                for (const NetworkInput* managedInput : managedPartitionInputs) {
                    if (managedInput->getName() == name) {
                        throw std::logic_error("StampedNetwork::sendBatch input '" + name +
                                               "' is a Thor-managed row-partition input; it cannot be submitted.");
                    }
                }
                const std::vector<uint64_t> dimensions = inputTensor.getDescriptor().getDimensions();
                THOR_THROW_IF_FALSE(!dimensions.empty());
                requireConsistentBatchCapacity(dimensions[0]);
                THOR_THROW_IF_FALSE(
                    physicalBatchInputs.emplace(
                        name,
                        PhysicalBatchInput{inputTensor, sourceReference}).second);
            }
        } else if (std::holds_alternative<RaggedTensor>(value)) {
            auto raggedIt = raggedInputNamed.find(name);
            THOR_THROW_IF_FALSE(raggedIt != raggedInputNamed.end());
            const RaggedInputBinding& binding = raggedIt->second;
            RaggedTensor raggedTensor = std::get<RaggedTensor>(value);
            if (raggedTensor.getDescriptor() != binding.descriptor) {
                throw std::runtime_error(
                    "StampedNetwork::sendBatch ragged input '" + name +
                    "' descriptor mismatch: received=" + raggedTensor.getDescriptor().toString() +
                    " expected=" + binding.descriptor.toString() + ".");
            }
            requireConsistentBatchCapacity(raggedTensor.getBatchSize());
            std::optional<std::vector<uint64_t>> maybeHostOffsets =
                raggedTensor.getHostOffsetsIfAvailable();
            Tensor submittedOffsets = raggedTensor.getOffsets();
            if (submittedOffsets.getPlacement().getMemDevice() == TensorPlacement::MemDevices::CPU) {
                std::vector<uint64_t> cpuOffsets(raggedTensor.getBatchSize() + 1, 0);
                if (submittedOffsets.getDataType() == DataType::UINT32) {
                    const uint32_t* raw = submittedOffsets.getMemPtr<uint32_t>();
                    for (uint64_t i = 0; i <= raggedTensor.getBatchSize(); ++i) cpuOffsets[i] = raw[i];
                } else {
                    THOR_THROW_IF_FALSE(submittedOffsets.getDataType() == DataType::UINT64);
                    const uint64_t* raw = submittedOffsets.getMemPtr<uint64_t>();
                    for (uint64_t i = 0; i <= raggedTensor.getBatchSize(); ++i) cpuOffsets[i] = raw[i];
                }
                if (maybeHostOffsets.has_value() && maybeHostOffsets.value() != cpuOffsets) {
                    throw std::runtime_error(
                        "StampedNetwork::sendBatch ragged input '" + name +
                        "' has CPU offsets that disagree with its authoritative host row partition.");
                }
                if (!maybeHostOffsets.has_value()) {
                    raggedTensor.getRowPartitionRuntime().setHostOffsets(cpuOffsets);
                    maybeHostOffsets = cpuOffsets;
                }
            }
            if (!maybeHostOffsets.has_value()) {
                throw std::runtime_error(
                    "StampedNetwork::sendBatch ragged input '" + name +
                    "' has no authoritative host row partition. GPU-only offsets cannot establish ragged semantics without an implicit device-to-host synchronization.");
            }
            submitRaggedInput(name,
                              binding,
                              maybeHostOffsets.value(),
                              PhysicalBatchInput{raggedTensor.getValues(), sourceReference});
        } else if (std::holds_alternative<Thor::DeviceBatchReference>(value)) {
            Thor::DeviceBatchReference reference = std::get<Thor::DeviceBatchReference>(value);
            auto raggedIt = raggedInputNamed.find(name);
            if (raggedIt != raggedInputNamed.end()) {
                const RaggedInputBinding& binding = raggedIt->second;
                if (reference.isRagged()) {
                    if (reference.getRaggedDescriptor() != binding.descriptor) {
                        throw std::runtime_error(
                            "StampedNetwork::sendBatch ragged input '" + name +
                            "' device-reference descriptor mismatch: received=" + reference.getRaggedDescriptor().toString() +
                            " expected=" + binding.descriptor.toString() + ".");
                    }
                    requireConsistentBatchCapacity(binding.descriptor.getBatchSize());
                    submitRaggedInput(name, binding, reference.getHostOffsets(), PhysicalBatchInput{reference, sourceReference});
                    continue;
                }
                if (binding.ownsPartition()) {
                    throw std::runtime_error(
                        "StampedNetwork::sendBatch partition-owning ragged input '" + name +
                        "' requires a PhysicalRaggedTensor or a ragged DeviceBatchReference; only shared-partition ragged inputs may be supplied as packed DeviceBatchReference values.");
                }
                if (reference.getOutputDescriptor() != binding.descriptor.getValuesDescriptor()) {
                    throw std::runtime_error(
                        "StampedNetwork::sendBatch shared-partition ragged input '" + name +
                        "' device-reference descriptor mismatch: received=" + reference.getOutputDescriptor().toString() +
                        " expected=" + binding.descriptor.getValuesDescriptor().toString() + ".");
                }
                requireConsistentBatchCapacity(binding.descriptor.getBatchSize());
                THOR_THROW_IF_FALSE(
                    physicalBatchInputs.emplace(
                        binding.valuesInputName,
                        PhysicalBatchInput{std::move(reference), sourceReference}).second);
            } else {
                if (reference.isRagged()) {
                    throw std::runtime_error(
                        "StampedNetwork::sendBatch dense input '" + name + "' was given a ragged DeviceBatchReference.");
                }
                requireConsistentBatchCapacity(reference.getBatchCapacity());
                THOR_THROW_IF_FALSE(
                    physicalBatchInputs.emplace(
                        name,
                        PhysicalBatchInput{std::move(reference), sourceReference}).second);
            }
        } else {
            THOR_UNREACHABLE();
        }
    }

    THOR_THROW_IF_FALSE(physicalBatchCapacity.has_value());
    const uint32_t validExampleCount =
        batchInputs.getValidExampleCount().value_or(physicalBatchCapacity.value());
    THOR_THROW_IF_FALSE(validExampleCount <= physicalBatchCapacity.value());

    // Derive every internally-created partition from authoritative source host
    // state before any physical NetworkInput is forwarded. This makes the new
    // RowPartitionId semantic state independent of GPU-produced metadata and
    // supports recursive creator chains without a device-to-host readback.
    std::set<RowPartitionId> resolvingInternalPartitions;
    std::function<const std::vector<uint64_t>&(RowPartitionId)> resolveHostOffsets =
        [&](RowPartitionId rowPartitionId) -> const std::vector<uint64_t>& {
        auto published = submittedHostOffsetsByPartition.find(rowPartitionId);
        if (published != submittedHostOffsetsByPartition.end()) return published->second;

        auto internalIt = internalRowPartitions.find(rowPartitionId);
        if (internalIt == internalRowPartitions.end()) {
            throw std::runtime_error(
                "StampedNetwork::sendBatch cannot resolve authoritative host offsets for logical partition " +
                std::to_string(rowPartitionId) + ".");
        }
        if (!resolvingInternalPartitions.insert(rowPartitionId).second) {
            throw std::logic_error("Internal ragged row-partition derivations contain a cycle.");
        }

        const InternalRowPartitionPhysicalization& physicalization = internalIt->second;
        std::vector<uint64_t> derived(physicalization.descriptor.getBatchSize() + 1, 0);
        if (physicalization.derivationKind == InternalRowPartitionPhysicalization::DerivationKind::SEQUENCE_SLICE) {
            THOR_THROW_IF_FALSE(physicalization.sourceRowPartitionIds.size() == 1);
            const std::vector<uint64_t>& source = resolveHostOffsets(physicalization.sourceRowPartitionIds.front());
            THOR_THROW_IF_FALSE(source.size() == derived.size());
            for (uint64_t row = 0; row < physicalization.descriptor.getBatchSize(); ++row) {
                THOR_THROW_IF_FALSE(source[row] <= source[row + 1]);
                const uint64_t rowLength = source[row + 1] - source[row];
                const uint64_t slicedLength = rowLength <= physicalization.sliceStart
                    ? 0
                    : std::min<uint64_t>(physicalization.sliceLength, rowLength - physicalization.sliceStart);
                THOR_THROW_IF_FALSE(derived[row] <= std::numeric_limits<uint64_t>::max() - slicedLength);
                derived[row + 1] = derived[row] + slicedLength;
            }
        } else {
            THOR_THROW_IF_FALSE(
                physicalization.derivationKind == InternalRowPartitionPhysicalization::DerivationKind::SEQUENCE_CONCATENATE);
            THOR_THROW_IF_FALSE(!physicalization.sourceRowPartitionIds.empty());
            THOR_THROW_IF_FALSE(
                physicalization.sourceRowPartitionIds.size() <= std::numeric_limits<uint32_t>::max());

            std::vector<const std::vector<uint64_t>*> sources;
            sources.reserve(physicalization.sourceRowPartitionIds.size());
            for (RowPartitionId sourceId : physicalization.sourceRowPartitionIds) {
                const std::vector<uint64_t>& source = resolveHostOffsets(sourceId);
                THOR_THROW_IF_FALSE(source.size() == derived.size());
                sources.push_back(&source);
            }

            auto physicalConcatenate =
                std::dynamic_pointer_cast<RaggedSequenceConcatenate>(physicalization.producerPhysicalLayer);
            THOR_THROW_IF_FALSE(physicalConcatenate != nullptr);

            // Derive the output partition, then the copy plan. A run is one
            // input's non-empty row inside the valid example prefix; rows
            // outside it contribute only to semantic output offsets, never to
            // CUDA work.
            uint64_t activeRuns = 0;
            for (uint64_t row = 0; row < physicalization.descriptor.getBatchSize(); ++row) {
                uint64_t destination = derived[row];
                for (uint32_t input = 0; input < sources.size(); ++input) {
                    const std::vector<uint64_t>& source = *sources[input];
                    THOR_THROW_IF_FALSE(source[row] <= source[row + 1]);
                    const uint64_t length = source[row + 1] - source[row];
                    if (row < validExampleCount && length != 0) ++activeRuns;
                    THOR_THROW_IF_FALSE(destination <= std::numeric_limits<uint64_t>::max() - length);
                    destination += length;
                }
                derived[row + 1] = destination;
            }
            THOR_THROW_IF_FALSE(derived.back() <= physicalization.descriptor.getMaxTotalValues());

            // The plan holds every run, a run longer than the plan's span limit
            // (twice the mean run) as several spans, so that the value kernel
            // spreads a long row over as many lanes as its length calls for.
            const uint64_t activeValues = derived[validExampleCount];
            const uint64_t valueLimit = raggedSequenceCopySpanValueLimit(activeValues, activeRuns);
            const uint64_t spanCapacity = raggedSequenceCopySpanCapacity(activeRuns);
            const uint32_t inputBits = raggedSequenceCopySpanInputBits(sources.size());
            const auto buildCopyPlan = [&](auto* spans) {
                uint64_t spanCount = 0;
                for (uint64_t row = 0; row < validExampleCount; ++row) {
                    uint64_t destination = derived[row];
                    for (uint32_t input = 0; input < sources.size(); ++input) {
                        const std::vector<uint64_t>& source = *sources[input];
                        const uint64_t begin = source[row];
                        const uint64_t length = source[row + 1] - begin;
                        if (length != 0) {
                            spanCount = appendRaggedSequenceCopyRun(
                                spans, spanCount, spanCapacity, input, begin, destination, length, valueLimit, inputBits);
                        }
                        destination += length;
                    }
                }
                return spanCount;
            };
            // The plan goes to this concatenate's table in the stamp's batch metadata ring, which uploads every
            // table of the batch in one copy once they are all built (below, before the physical batch runs).
            THOR_THROW_IF_FALSE(physicalization.copyPlanTable.has_value());
            THOR_THROW_IF_FALSE(spanCapacity <= physicalConcatenate->getCopyPlanCapacitySpans());
            const ThorImplementation::BatchMetadataRing::TableId table = physicalization.copyPlanTable.value();
            uint8_t* planBytes = batchMetadataRing->openTable(table);
            uint64_t spanCount = 0;
            if (physicalConcatenate->getCopySpanFormat() == RaggedSequenceCopySpanFormat::PACKED) {
                spanCount = buildCopyPlan(reinterpret_cast<RaggedSequenceCopySpanPacked*>(planBytes));
            } else {
                spanCount = buildCopyPlan(reinterpret_cast<RaggedSequenceCopySpan64*>(planBytes));
            }
            batchMetadataRing->closeTable(table, spanCount * physicalConcatenate->getCopySpanBytes());
            physicalConcatenate->stageBatchCopyPlan(batchMetadataRing->deviceTable(table),
                                                    spanCount,
                                                    batchMetadataRing->uploadedEvent(),
                                                    validExampleCount,
                                                    activeValues);
        }
        THOR_THROW_IF_FALSE(!derived.empty() && derived.front() == 0);
        THOR_THROW_IF_FALSE(derived.back() <= physicalization.descriptor.getMaxTotalValues());
        resolvingInternalPartitions.erase(rowPartitionId);
        return submittedHostOffsetsByPartition.emplace(rowPartitionId, std::move(derived)).first->second;
    };

    // This batch's metadata (the sequence-concatenate copy plans built while the internal partitions resolve) takes the
    // ring slot of its queue slot and is uploaded in one copy before any physical input runs.
    reserveBatchMetadataSlots(1);
    batchMetadataRing->beginBatch(outputSlotIndex.value_or(0));
    for (auto& [rowPartitionId, physicalization] : internalRowPartitions) {
        const std::vector<uint64_t>& hostOffsets = resolveHostOffsets(rowPartitionId);
        THOR_THROW_IF_FALSE(physicalization.producerPhysicalLayer != nullptr);
        const std::optional<Tensor> producerValues = physicalization.producerPhysicalLayer->getFeatureOutput();
        THOR_THROW_IF_FALSE(producerValues.has_value());
        RowPartitionRuntime::publishHostState(
            producerValues.value(), physicalization.descriptor, rowPartitionId, hostOffsets);

        auto addManagedInput = [&](const std::shared_ptr<NetworkInput>& input, bool activeCountOnly) {
            if (input == nullptr) return;
            THOR_THROW_IF_FALSE(physicalBatchInputs.emplace(
                input->getName(),
                PhysicalBatchInput{ManagedRowPartitionOffsetsInput{
                    physicalization.descriptor,
                    hostOffsets,
                    rowPartitionId,
                    activeCountOnly}}).second);
        };
        addManagedInput(physicalization.activeCountInput, /*activeCountOnly=*/true);
        addManagedInput(physicalization.offsetsInput, /*activeCountOnly=*/false);
    }
    writeManagedPartitionCarriers(physicalBatchInputs);

    batchMetadataRing->commitBatch();

    const auto unwrapFinish = timingNow(submitTiming);
    BatchSubmissionTiming localTiming;
    Event processingFinishedEvent = sendPhysicalBatch(std::move(physicalBatchInputs),
                                                       batchOutputs,
                                                       outputReadyEvents,
                                                       isInferenceOnly,
                                                       physicalBatchCapacity.value(),
                                                       validExampleCount,
                                                       reusableProcessingFinishedEvent,
                                                       waitForOutputsOnProcessingStream,
                                                       submitTiming == nullptr ? nullptr : &localTiming,
                                                       outputSlotIndex);

    // A logical ragged output does not consume a physical partition representation.
    // The authoritative host partition is already known for this submission, so
    // attach it directly to the output slot's values tensor. This keeps output
    // semantics batch-local without inserting HOST_EXTENT fanouts into otherwise
    // values-only producer graphs. Metadata publication is host-only and does not
    // wait for, inspect, or copy device structural bytes.
    for (const auto& [valuesOutputName, binding] : raggedOutputByValuesOutputName) {
        auto outputIt = batchOutputs.find(valuesOutputName);
        if (outputIt == batchOutputs.end()) {
            // Inference placement may prune training-only outputs.
            continue;
        }
        const std::vector<uint64_t>& hostOffsets = resolveHostOffsets(binding.rowPartitionId);
        RowPartitionRuntime::publishHostState(
            outputIt->second, binding.descriptor, binding.rowPartitionId, hostOffsets);
    }

    if (submitTiming != nullptr) {
        localTiming.batchUnwrapMicros += elapsedMicros(unwrapStart, unwrapFinish);
        accumulateBatchSubmissionTiming(*submitTiming, localTiming);
    }
    return processingFinishedEvent;
}

Event StampedNetwork::sendPhysicalBatch(std::map<std::string, PhysicalBatchInput> batchInputs,
                                        std::map<std::string, Tensor> &batchOutputs,
                                        std::map<std::string, Event> &outputReadyEvents,
                                        bool isInferenceOnly,
                                        uint32_t physicalBatchCapacity,
                                        uint32_t validExampleCount,
                                        Event* reusableProcessingFinishedEvent,
                                        bool waitForOutputsOnProcessingStream,
                                        BatchSubmissionTiming* submitTiming,
                                        std::optional<uint32_t> outputSlotIndex) {
    const auto physicalStart = timingNow(submitTiming);
    THOR_THROW_IF_FALSE(batchInputs.size() == inputs.size() + managedPartitionInputs.size());
    if (kernelFusion != nullptr)
        kernelFusion->beforeForward();
    THOR_THROW_IF_FALSE(physicalBatchCapacity >= 1);
    THOR_THROW_IF_FALSE(validExampleCount >= 1);
    THOR_THROW_IF_FALSE(validExampleCount <= physicalBatchCapacity);

    for (const auto& [inputName, input] : batchInputs) {
        if (std::holds_alternative<ManagedRowPartitionOffsetsInput>(input.value)) {
            THOR_THROW_IF_FALSE(!input.sourceReference.has_value());
            THOR_THROW_IF_FALSE(!input.rowPartitionHostState.has_value());
            const auto& managed = std::get<ManagedRowPartitionOffsetsInput>(input.value);
            THOR_THROW_IF_FALSE(managed.descriptor.getBatchSize() == physicalBatchCapacity);
            THOR_THROW_IF_FALSE(managed.hostOffsets.size() == managed.descriptor.getBatchSize() + 1);
            if (managed.logicalRowPartitionId.has_value())
                THOR_THROW_IF_FALSE(managed.logicalRowPartitionId.value() != 0);
            continue;
        }
        if (input.rowPartitionHostState.has_value()) {
            THOR_THROW_IF_FALSE(input.rowPartitionHostState->logicalRowPartitionId != 0);
        }
    }

    if (validExampleCount < physicalBatchCapacity) {
        auto requirePartialBatchSupport = [](ThorImplementation::Layer* layer) {
            THOR_THROW_IF_FALSE(layer != nullptr);
            if (!layer->supportsPartialBatches()) {
                const std::string layerName = layer->getName().empty() ? std::string("<unnamed>") : layer->getName();
                throw std::logic_error("Layer '" + layerName + "' of type " + layer->getType() +
                                       " does not define exact partial-batch semantics.");
            }
        };
        for (ThorImplementation::TrainableLayer* layer : trainableLayers)
            requirePartialBatchSupport(layer);
        for (ThorImplementation::Layer* layer : otherLayers)
            requirePartialBatchSupport(layer);
    }

    const uint32_t queueSlot = outputSlotIndex.value_or(0);
    const uint32_t outputSlot = queueSlot;
    for (NetworkInput* input : inputs) {
        input->setActiveInputSlot(queueSlot);
    }
    for (uint32_t i = 0; i < outputs.size(); ++i) {
        outputs[i]->setActiveOutputSlot(outputSlot);
    }
    {
        std::set<Metric*> configuredMetrics;
        for (const auto& [outputName, metric] : metricStatisticsByOutputNameShared) {
            (void)outputName;
            if (metric != nullptr && configuredMetrics.insert(metric.get()).second)
                metric->setActiveMetricStatisticSlot(outputSlot);
        }
    }

    const auto inputForwardStart = timingNow(submitTiming);

    // The managed row-partition carriers take this batch's bytes from its ring slot in one launch, before any input
    // runs, on the first carrier's stream: that stream waited for the previous batch to finish (end of the previous
    // sendPhysicalBatch), so no reader of the carriers' previous bytes is left. Each carrier waits on `filled`.
    std::optional<Event> carriersFilled;
    if (!managedPartitionInputs.empty()) {
        ManagedPartitionCarrierTable &carriers = *managedPartitionCarrierTable;
        THOR_THROW_IF_FALSE(carriers.table.has_value());
        const Stream fillStream = managedPartitionInputs[0]->getStream();
        fillStream.waitEvent(batchMetadataRing->uploadedEvent());
        launchSplit(carriers.splitDestinations,
                    carriers.splitDataTypes,
                    batchMetadataRing->deviceTable(carriers.table.value()),
                    DataType::UINT8,
                    /*outerSlices=*/1,
                    carriers.splitSpanBytes,
                    fillStream);
        fillStream.putEvent(carriers.filled);
        carriersFilled = carriers.filled;
    }

    // A partition-owning logical RaggedNetworkInput always materializes values.
    // The values input carries authoritative host partition metadata, while hidden
    // active-count/full-offset inputs exist only when placement requested them.
    // Packed storage beyond the active prefix remains undefined.

    auto forwardPhysicalInput = [&](NetworkInput* input) {
        THOR_THROW_IF_FALSE(input != nullptr);
        auto it = batchInputs.find(input->getName());
        THOR_THROW_IF_FALSE(it != batchInputs.end());
        if (std::holds_alternative<Tensor>(it->second.value)) {
            Tensor inputTensor = std::get<Tensor>(it->second.value);
            if (it->second.rowPartitionHostState.has_value()) {
                RowPartitionHostState& hostState = it->second.rowPartitionHostState.value();
                // Publish authoritative host state on the ordinary values NetworkInput before downstream notification.
                input->forwardWithRowPartitionHostState(
                    inputTensor,
                    isInferenceOnly,
                    validExampleCount,
                    hostState.descriptor,
                    hostState.logicalRowPartitionId,
                    std::move(hostState.hostOffsets),
                    it->second.sourceReference);
            } else {
                input->forward(
                    inputTensor,
                    isInferenceOnly,
                    validExampleCount,
                    it->second.sourceReference);
            }
        } else if (std::holds_alternative<Thor::DeviceBatchReference>(it->second.value)) {
            const Thor::DeviceBatchReference& reference = std::get<Thor::DeviceBatchReference>(it->second.value);
            if (it->second.rowPartitionHostState.has_value()) {
                RowPartitionHostState& hostState = it->second.rowPartitionHostState.value();
                input->forwardWithRowPartitionHostState(
                    reference,
                    isInferenceOnly,
                    validExampleCount,
                    hostState.descriptor,
                    hostState.logicalRowPartitionId,
                    std::move(hostState.hostOffsets),
                    it->second.sourceReference);
            } else {
                input->forward(
                    reference,
                    isInferenceOnly,
                    validExampleCount,
                    it->second.sourceReference);
            }
        } else if (std::holds_alternative<ManagedRowPartitionOffsetsInput>(it->second.value)) {
            THOR_THROW_IF_FALSE(!it->second.sourceReference.has_value());
            ManagedRowPartitionOffsetsInput managed =
                std::get<ManagedRowPartitionOffsetsInput>(std::move(it->second.value));
            if (managed.activeCountOnly) THOR_THROW_IF_FALSE(managed.logicalRowPartitionId.has_value());
            THOR_THROW_IF_FALSE(carriersFilled.has_value());
            input->forwardManagedRowPartitionCarrier(isInferenceOnly,
                                                     managed.descriptor,
                                                     validExampleCount,
                                                     std::move(managed.hostOffsets),
                                                     managed.logicalRowPartitionId,
                                                     carriersFilled);
        } else {
            THOR_UNREACHABLE();
        }
    };

    for (NetworkInput* input : inputs)
        forwardPhysicalInput(input);
    for (NetworkInput* input : managedPartitionInputs)
        forwardPhysicalInput(input);
    const auto inputForwardFinish = timingNow(submitTiming);

    // Capture each NetworkOutput-owned ready event.  NetworkOutput may offload its
    // value through a dedicated download stream when the requested output placement
    // differs from the producing layer placement (for example GPU loss -> CPU stats
    // tensor).  In that case getStream() is the producing/compute stream, not the
    // stream that owns the final D2H copy.  Consumers that need materialized outputs
    // must wait on the NetworkOutput ready event, not on the producer stream.
    const auto outputCollectStart = timingNow(submitTiming);
    for (uint32_t i = 0; i < outputs.size(); ++i) {
        batchOutputs[outputs[i]->getName()] = outputs[i]->getFeatureOutputForSlot(outputSlot).value();
        Event outputReadyEvent = outputs[i]->getOutputReadyEventForSlot(outputSlot);
        outputReadyEvents[outputs[i]->getName()] = outputReadyEvent;
    }
    const auto outputCollectFinish = timingNow(submitTiming);

    const auto outputWaitStart = timingNow(submitTiming);
    if (waitForOutputsOnProcessingStream) {
        const Stream processingStream = inputs[0]->getStream();
        for (NetworkOutput* output : outputs) {
            THOR_THROW_IF_FALSE(output != nullptr);
            const std::optional<Stream> independentReadyProducer =
                output->getIndependentOutputReadyEventStream();

            // Same-placement output readiness is recorded on an ordinary graph-processing
            // stream. The processing-stream join immediately below already orders that
            // producer tail before processingFinishedEvent, so waiting its outputReadyEvent
            // here would duplicate the same dependency. Auxiliary offload/download streams
            // remain outside the processing barrier and still require this explicit wait.
            if (!independentReadyProducer.has_value() || independentReadyProducer.value() == processingStream)
                continue;

            const auto readyIt = outputReadyEvents.find(output->getName());
            THOR_THROW_IF_FALSE(readyIt != outputReadyEvents.end());
            processingStream.waitEvent(readyIt->second);
        }
    }
    const auto outputWaitFinish = timingNow(submitTiming);

    // A stamp uses statically connected activation tensors. Before advertising that
    // the batch's GPU processing is complete, join every stream declared by the
    // layers' getProcessingStreams() contract back onto input 0's stream. This
    // includes secondary fanout consumers and trainable gradient/update streams,
    // both of which may still read current-batch graph tensors after the primary
    // data stream has advanced. This is especially important for fanout branches whose
    // consumer cannot enqueue work until another NetworkInput arrives (for example a
    // weighted metric waiting for its weights): the fanout's producer stream alone
    // does not cover that deferred branch. Auxiliary output/download streams remain
    // outside this barrier and are waited independently through outputReadyEvents.
    Event processingFinishedEvent;
    const auto processingEventStart = timingNow(submitTiming);
    joinProcessingDataStreams(inputs[0]->getStream());
    // Every reader of this batch's metadata is joined here: its ring slot may take its next batch.
    batchMetadataRing->releaseBatch(inputs[0]->getStream());
    if (reusableProcessingFinishedEvent != nullptr) {
        inputs[0]->getStream().putEvent(*reusableProcessingFinishedEvent, false, true);
        processingFinishedEvent = *reusableProcessingFinishedEvent;
    } else {
        processingFinishedEvent = inputs[0]->getStream().putEvent(false, true);
    }
    const auto processingEventFinish = timingNow(submitTiming);

    // The streams from all other inputs wait for the stream from input 0 to be ready
    const auto inputFanoutStart = timingNow(submitTiming);
    for (uint i = 1; i < inputs.size(); ++i) {
        inputs[i]->getStream().waitEvent(processingFinishedEvent);
    }
    for (NetworkInput* input : managedPartitionInputs) {
        input->getStream().waitEvent(processingFinishedEvent);
    }
    const auto inputFanoutFinish = timingNow(submitTiming);

    if (submitTiming != nullptr) {
        submitTiming->physicalTotalMicros += elapsedMicros(physicalStart, inputFanoutFinish);
        submitTiming->inputForwardMicros += elapsedMicros(inputForwardStart, inputForwardFinish);
        submitTiming->outputCollectMicros += elapsedMicros(outputCollectStart, outputCollectFinish);
        submitTiming->outputWaitOnProcessingMicros += elapsedMicros(outputWaitStart, outputWaitFinish);
        submitTiming->processingEventMicros += elapsedMicros(processingEventStart, processingEventFinish);
        submitTiming->inputFanoutMicros += elapsedMicros(inputFanoutStart, inputFanoutFinish);
        submitTiming->numInputs += inputs.size() + managedPartitionInputs.size();
        submitTiming->numOutputs += outputs.size();
    }

    return processingFinishedEvent;
}

void StampedNetwork::clearImpl(bool propagateCleanupFailure) {
    processingDataStreamEvents.clear();
    processingDataStreams.clear();
    kernelFusion.reset();

    std::exception_ptr firstCleanupFailure;
    auto cleanupLayers = [&](auto& layers) {
        for (auto* layer : layers) {
            if (layer == nullptr) {
                continue;
            }
            try {
                layer->cleanup();
            } catch (...) {
                if (firstCleanupFailure == nullptr) {
                    firstCleanupFailure = std::current_exception();
                }
            }
        }
        layers.clear();
    };

    // Continue through every layer even when CUDA is already reporting an
    // error. A partial model stamp may own independent raw CUDA allocations in
    // many cleanup() implementations; stopping at the first exception leaks the
    // rest of the physical graph.
    cleanupLayers(inputs);
    cleanupLayers(managedPartitionInputs);
    cleanupLayers(outputs);
    cleanupLayers(trainableLayers);
    cleanupLayers(otherLayers);
    try {
        batchMetadataRing->clear();
    } catch (...) {
        if (firstCleanupFailure == nullptr) {
            firstCleanupFailure = std::current_exception();
        }
    }
    // Its table and destinations went with the ring and the carriers.
    *managedPartitionCarrierTable = ManagedPartitionCarrierTable{};

    apiTensorToPhysicalDrivingLayer.clear();
    apiLayerToPhysicalLayer.clear();
    physicalLayerToApiLayer.clear();
    apiTensorToApiDrivingLayer.clear();
    inputNamed.clear();
    raggedInputNamed.clear();
    outputNamed.clear();

    inputsShared.clear();
    managedPartitionInputsShared.clear();
    externalRowPartitions.clear();
    internalRowPartitions.clear();
    externalRowPartitionByLogicalPartitionToken.clear();
    internalRowPartitionByLogicalPartitionToken.clear();
    externalRowPartitionByValuesInputName.clear();
    raggedOutputByValuesOutputName.clear();
    outputsShared.clear();
    trainableLayersShared.clear();
    gradientUpdateStreamPool.reset();
    otherLayersShared.clear();
    apiTensorToPhysicalDrivingLayerShared.clear();
    apiLayerToPhysicalLayerShared.clear();
    physicalLayerToApiLayerShared.clear();
    apiTensorToApiDrivingLayerShared.clear();
    inputNamedShared.clear();
    raggedInputNamedShared.clear();
    outputNamedShared.clear();
    metricStatisticsByOutputNameShared.clear();

    if (propagateCleanupFailure && firstCleanupFailure != nullptr) {
        std::rethrow_exception(firstCleanupFailure);
    }
}

void StampedNetwork::clear() { clearImpl(/*propagateCleanupFailure=*/true); }

void StampedNetwork::clearNoThrow() noexcept {
    try {
        clearImpl(/*propagateCleanupFailure=*/false);
    } catch (...) {
        // clearImpl(false) is designed not to throw, but destruction and failed
        // startup cleanup must never terminate if a future container/member
        // cleanup path becomes exceptional.
    }
}

void StampedNetwork::preallocateInputSlots(uint32_t numSlots) {
    THOR_THROW_IF_FALSE(numSlots >= 1);
    for (NetworkInput* input : inputs) {
        input->preallocateInputSlots(numSlots);
    }
    // The managed row-partition carriers have no staging: their bytes are in the batch metadata ring.
    reserveBatchMetadataSlots(numSlots);
}

void StampedNetwork::reserveBatchMetadataSlots(uint32_t slotCount) {
    THOR_THROW_IF_FALSE(slotCount >= 1);
    // The tables are declared with the first slots, from the compiled operations that read them.
    std::optional<int32_t> gpuNum;
    if (batchMetadataRing->getDepth() != 0) {
        gpuNum = batchMetadataRing->getGpu();
    } else {
        for (auto& [rowPartitionId, physicalization] : internalRowPartitions) {
            (void)rowPartitionId;
            if (physicalization.derivationKind != InternalRowPartitionPhysicalization::DerivationKind::SEQUENCE_CONCATENATE)
                continue;
            auto physicalConcatenate =
                std::dynamic_pointer_cast<RaggedSequenceConcatenate>(physicalization.producerPhysicalLayer);
            THOR_THROW_IF_FALSE(physicalConcatenate != nullptr);
            THOR_THROW_IF_FALSE(!physicalization.copyPlanTable.has_value());
            physicalization.copyPlanTable = batchMetadataRing->declareTable(physicalConcatenate->getCopyPlanCapacityBytes());
            const auto values = physicalConcatenate->getFeatureOutput();
            THOR_THROW_IF_FALSE(values.has_value());
            const int32_t deviceNum = static_cast<int32_t>(values->getPlacement().getDeviceNum());
            THOR_THROW_IF_FALSE(!gpuNum.has_value() || gpuNum.value() == deviceNum);
            gpuNum = deviceNum;
        }

        // The managed carriers, one after another on 16-byte boundaries; the split skips the padding (null
        // destinations), so every carrier is copied in the widest packets its size allows.
        ManagedPartitionCarrierTable &carriers = *managedPartitionCarrierTable;
        THOR_THROW_IF_FALSE(!carriers.table.has_value());
        uint64_t cursor = 0;
        for (NetworkInput *input : managedPartitionInputs) {
            THOR_THROW_IF_FALSE(input != nullptr);
            std::optional<Tensor> carrier = input->getFeatureOutput();
            THOR_THROW_IF_FALSE(carrier.has_value());
            THOR_THROW_IF_FALSE(carrier->getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU);
            const int32_t deviceNum = static_cast<int32_t>(carrier->getPlacement().getDeviceNum());
            THOR_THROW_IF_FALSE(!gpuNum.has_value() || gpuNum.value() == deviceNum);
            gpuNum = deviceNum;
            const uint64_t offset = (cursor + BatchMetadataRing::kTableAlignmentBytes - 1) /
                                    BatchMetadataRing::kTableAlignmentBytes * BatchMetadataRing::kTableAlignmentBytes;
            if (offset != cursor) {
                carriers.splitDestinations.push_back(nullptr);
                carriers.splitDataTypes.push_back(DataType::UINT8);
                carriers.splitSpanBytes.push_back(offset - cursor);
            }
            const uint64_t bytes = carrier->getArraySizeInBytes();
            THOR_THROW_IF_FALSE(bytes != 0);
            carriers.carrierOffsetBytes.push_back(offset);
            carriers.splitDestinations.push_back(carrier->getMemPtr());
            carriers.splitDataTypes.push_back(DataType::UINT8);
            carriers.splitSpanBytes.push_back(bytes);
            cursor = offset + bytes;
        }
        if (cursor != 0) {
            carriers.tableBytes = cursor;
            carriers.table = batchMetadataRing->declareTable(cursor);
        }
    }
    batchMetadataRing->reserveSlots(gpuNum.value_or(0), slotCount);
}

void StampedNetwork::writeManagedPartitionCarriers(const std::map<std::string, PhysicalBatchInput> &physicalBatchInputs) {
    const ManagedPartitionCarrierTable &carriers = *managedPartitionCarrierTable;
    if (!carriers.table.has_value()) {
        THOR_THROW_IF_FALSE(managedPartitionInputs.empty());
        return;
    }
    THOR_THROW_IF_FALSE(carriers.carrierOffsetBytes.size() == managedPartitionInputs.size());
    uint8_t *table = batchMetadataRing->openTable(carriers.table.value());
    for (size_t i = 0; i < managedPartitionInputs.size(); ++i) {
        NetworkInput *input = managedPartitionInputs[i];
        auto it = physicalBatchInputs.find(input->getName());
        THOR_THROW_IF_FALSE(it != physicalBatchInputs.end());
        THOR_THROW_IF_FALSE(std::holds_alternative<ManagedRowPartitionOffsetsInput>(it->second.value));
        const ManagedRowPartitionOffsetsInput &managed = std::get<ManagedRowPartitionOffsetsInput>(it->second.value);
        THOR_THROW_IF_FALSE(!managed.hostOffsets.empty());
        // The active count is the partition's last offset; the offsets carrier holds every offset.
        const uint64_t first = managed.activeCountOnly ? managed.hostOffsets.size() - 1 : 0;
        const uint64_t count = managed.hostOffsets.size() - first;
        const TensorDescriptor carrier = input->getFeatureOutput().value().getDescriptor();
        const DataType offsetsDataType = managed.descriptor.getOffsetsDataType();
        THOR_THROW_IF_FALSE(carrier.getDataType() == offsetsDataType && carrier.getTotalNumElements() == count);
        uint8_t *destination = table + carriers.carrierOffsetBytes[i];
        for (uint64_t j = 0; j < count; ++j) {
            const uint64_t offset = managed.hostOffsets[first + j];
            if (offsetsDataType == DataType::UINT32) {
                THOR_THROW_IF_FALSE(offset <= std::numeric_limits<uint32_t>::max());
                const uint32_t narrow = static_cast<uint32_t>(offset);
                std::memcpy(destination + j * sizeof(uint32_t), &narrow, sizeof(uint32_t));
            } else {
                THOR_THROW_IF_FALSE(offsetsDataType == DataType::UINT64);
                std::memcpy(destination + j * sizeof(uint64_t), &offset, sizeof(uint64_t));
            }
        }
    }
    batchMetadataRing->closeTable(carriers.table.value(), carriers.tableBytes);
}

void StampedNetwork::preallocateOutputSlots(uint32_t numSlots) {
    THOR_THROW_IF_FALSE(numSlots >= 1);
    for (NetworkOutput* output : outputs) {
        output->preallocateOutputSlots(numSlots);
    }
    std::set<Metric*> configuredMetrics;
    for (const auto& [outputName, metric] : metricStatisticsByOutputNameShared) {
        (void)outputName;
        if (metric != nullptr && configuredMetrics.insert(metric.get()).second)
            metric->preallocateMetricStatisticSlots(numSlots);
    }
}

std::map<std::string, MetricBatchStatisticTensors> StampedNetwork::getMetricBatchStatisticTensorsForSlot(
    uint32_t slotIndex) const {
    std::map<std::string, MetricBatchStatisticTensors> statistics;
    for (const auto& [outputName, metric] : metricStatisticsByOutputNameShared) {
        THOR_THROW_IF_FALSE(metric != nullptr);
        std::optional<MetricBatchStatisticTensors> metricStatistics =
            metric->getMetricBatchStatisticTensorsForSlot(slotIndex);
        if (metricStatistics.has_value())
            statistics.emplace(outputName, std::move(metricStatistics.value()));
    }
    return statistics;
}

void StampedNetwork::extendMetricStatisticWritableEvents(Event event, std::optional<uint32_t> outputSlotIndex) {
    const uint32_t slotIndex = outputSlotIndex.value_or(0);
    std::set<Metric*> extendedMetrics;
    for (const auto& [outputName, metric] : metricStatisticsByOutputNameShared) {
        (void)outputName;
        if (metric != nullptr && extendedMetrics.insert(metric.get()).second)
            metric->extendMetricStatisticWritableEventForSlot(slotIndex, event);
    }
}

void StampedNetwork::extendOutputWritableEvents(Event event, std::optional<uint32_t> outputSlotIndex) {
    if (outputSlotIndex.has_value()) {
        const uint32_t outputSlot = outputSlotIndex.value();
        for (NetworkOutput* output : outputs) {
            output->extendOutputWritableEventForSlot(outputSlot, event);
        }
    } else {
        for (NetworkOutput* output : outputs) {
            output->extendOutputWritableEvent(event);
        }
    }
}

}  // namespace ThorImplementation

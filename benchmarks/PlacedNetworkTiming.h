#pragma once

// How the block benchmarks time a placed network (thor_transformer_block_benchmark; thor_conv_block_benchmark has the same
// pieces in its own file until its open patches are in): the GPU's time a batch behind a gate kernel, and a layer's
// stamped plans or one of their stages by themselves. The target links SmallNetworkStepBenchmarkKernels.cu (the gate).

#include "DeepLearning/Api/Data/BatchFieldSource.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Network/StampedNetwork.h"
#include "DeepLearning/Api/Optimizers/Optimizer.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/Stream.h"

#include "cuda_bf16.h"
#include "cuda_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// The gate kernel of SmallNetworkStepBenchmarkKernels.cu.
cudaError_t launchSmallNetworkGateKernel(cudaStream_t stream, uint64_t holdNs);

namespace PlacedNetworkTiming {

namespace Impl = ThorImplementation;

inline constexpr uint32_t kQueueDepth = 4;

inline void checkCuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

inline double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

// A device BF16 tensor of the given dimensions (the batch dimension first), filled with a smooth pattern.
inline Impl::Tensor deviceBf16(const std::vector<uint64_t>& dimensions, uint64_t salt, float scale) {
    Impl::Tensor host(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU), Impl::TensorDescriptor(Impl::DataType::BF16, dimensions));
    __nv_bfloat16* p = host.getMemPtr<__nv_bfloat16>();
    for (uint64_t i = 0; i < host.getTotalNumElements(); ++i)
        p[i] = __float2bfloat16(scale * std::sin(0.37f * static_cast<float>(i % 100003) + 1.3f * static_cast<float>(salt)));
    Impl::Tensor device(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::GPU, 0), host.getDescriptor());
    Stream stream(0);
    device.copyFromAsync(host, stream);
    stream.synchronize();
    return device;
}

// A plan's time a run, us: `runs` back-to-back runs between two events on its stamping stream, median of `samples`.
// stage >= 0: that stage by itself (StampedExecutionPlan::runStageForDiagnostics).
inline double timePlan(const std::shared_ptr<Impl::StampedExecutionPlan>& plan,
                const std::unordered_map<std::string, float>& scalars,
                int runs,
                int samples,
                int stage = -1) {
    if (plan == nullptr)
        return std::nan("");
    Stream stream = plan->stampingStream();
    const auto runOnce = [&]() {
        if (stage >= 0)
            plan->runStageForDiagnostics(static_cast<size_t>(stage), stream, scalars);
        else if (scalars.empty())
            plan->runOn(stream);
        else
            plan->runOn(stream, scalars);
    };
    runOnce();
    stream.synchronize();
    std::vector<double> perRun;
    for (int s = 0; s < samples; ++s) {
        Event start = stream.putEvent(true);
        for (int r = 0; r < runs; ++r)
            runOnce();
        Event stop = stream.putEvent(true, true);
        perRun.push_back(1000.0 * stop.synchronizeAndReportElapsedTimeInMilliseconds(start) / runs);
    }
    return median(perRun);
}

inline std::string stagesOf(const std::shared_ptr<Impl::StampedExecutionPlan>& plan) {
    if (plan == nullptr)
        return "-";
    std::string out;
    for (const std::string& kind : plan->stageKindNames()) out += (out.empty() ? "" : ",") + kind;
    return out.empty() ? "(none)" : out;
}

inline std::string fmt(double us) {
    if (!std::isfinite(us))
        return "-";
    char text[32];
    std::snprintf(text, sizeof(text), "%.1f", us);
    return text;
}

// A placed network driven as the native queued runner drives it (PlacedNetwork::submitBatch into queue slots, inputs
// resident on the GPU), and its GPU time a batch behind a gate (SmallNetworkStepBenchmark's "gated").
class Runner {
   public:
    Runner(std::shared_ptr<Thor::PlacedNetwork> placed, std::map<std::string, Impl::Tensor> inputs, bool inference)
        : placed(std::move(placed)), inputs(std::move(inputs)), inference(inference) {
        const Impl::TensorPlacement gpu(Impl::TensorPlacement::MemDevices::GPU, 0);
        this->placed->preallocateOutputSlots(kQueueDepth);
        std::map<std::string, Thor::BatchFieldSourceDescription> sources;
        for (const auto& [name, tensor] : this->inputs) {
            (void)tensor;
            sources.emplace(name, Thor::BatchFieldSourceDescription::materialized(gpu));
        }
        this->placed->configureBatchInputSources(sources);
        this->placed->preallocateInputSlots(kQueueDepth);
        this->placed->synchronize();
        processingFinished.resize(kQueueDepth);
        outputReady.resize(kQueueDepth);
        busy.assign(kQueueDepth, false);
    }

    ~Runner() {
        try {
            drain();
        } catch (...) {
        }
    }

    void warm(uint32_t batches) {
        for (uint32_t i = 0; i < batches; ++i) {
            const uint32_t slot = static_cast<uint32_t>(next % kQueueDepth);
            waitSlot(slot);
            submit(slot);
        }
        drain();
    }

    // The GPU's time a batch, us; nullopt when the gate opened before the host had queued the batches (four tries,
    // each with a longer hold or fewer batches).
    std::optional<double> gated(uint32_t batches) {
        lastGatedBatches = 0;
        double holdUs = 20000.0 + 400.0 * batches;
        for (int attempt = 0; attempt < 4; ++attempt) {
            drain();
            Impl::StampedNetwork& stamp = placed->getStampedNetwork(0);
            std::vector<std::shared_ptr<Impl::NetworkInput>> networkInputs = stamp.getInputs();
            if (networkInputs.empty())
                throw std::runtime_error("the stamp has no inputs");
            Stream gateStream(0);
            Event start(0, /*enableTiming=*/true);
            Event end(0, /*enableTiming=*/true);
            checkCuda(launchSmallNetworkGateKernel(gateStream, static_cast<uint64_t>(holdUs * 1000.0)), "gate");
            start.record(gateStream);
            for (const std::shared_ptr<Impl::NetworkInput>& input : networkInputs) input->getStream().waitEvent(start);
            uint32_t lastSlot = 0;
            for (uint32_t i = 0; i < batches; ++i) {
                lastSlot = static_cast<uint32_t>(next % kQueueDepth);
                submit(lastSlot);
            }
            const bool gateStillHeld = cudaEventQuery(static_cast<cudaEvent_t>(start)) == cudaErrorNotReady;
            // The last batch's end: its processing and its outputs.
            gateStream.waitEvent(processingFinished[lastSlot]);
            for (auto& [name, event] : outputReady[lastSlot]) {
                (void)name;
                gateStream.waitEvent(event);
            }
            end.record(gateStream);
            const float ms = end.synchronizeAndReportElapsedTimeInMilliseconds(start);
            drain();
            if (gateStillHeld) {
                lastGatedBatches = batches;
                return 1000.0 * ms / batches;
            }
            holdUs = std::min(holdUs * 4.0, 4.0e6);
            batches = std::max<uint32_t>(4, batches / 2);
        }
        return std::nullopt;
    }

   private:
    void submit(uint32_t slot) {
        if (!inference)
            Thor::Optimizer::updateHyperParameters(placed.get(), /*epoch=*/0, next, /*batchesPerEpoch=*/1ULL << 40);
        ::Batch batch;
        for (const auto& [name, tensor] : inputs) batch.insert(name, tensor);
        std::map<std::string, Impl::Tensor> outputs;
        outputReady[slot].clear();
        (void)placed->submitBatch(0,
                                  batch,
                                  outputs,
                                  outputReady[slot],
                                  inference,
                                  &processingFinished[slot],
                                  /*waitForOutputsOnProcessingStream=*/false,
                                  /*submitTiming=*/nullptr,
                                  slot);
        busy[slot] = true;
        ++next;
    }

    void waitSlot(uint32_t slot) {
        if (!busy[slot])
            return;
        processingFinished[slot].synchronize();
        for (auto& [name, event] : outputReady[slot]) {
            (void)name;
            event.synchronize();
        }
        busy[slot] = false;
    }

    void drain() {
        for (uint32_t slot = 0; slot < busy.size(); ++slot) waitSlot(slot);
    }

    std::shared_ptr<Thor::PlacedNetwork> placed;
    std::map<std::string, Impl::Tensor> inputs;
    bool inference;
    std::vector<Event> processingFinished;
    std::vector<std::map<std::string, Event>> outputReady;
    std::vector<bool> busy;
    uint64_t next = 0;

   public:
    uint32_t lastGatedBatches = 0;  // the batches the last successful gated() timed
};

// The stamped physical layer of an API layer id; nullptr when the network stamped none for it.
inline std::shared_ptr<Impl::Layer> physicalOf(const std::shared_ptr<Thor::PlacedNetwork>& placed, uint64_t id) {
    try {
        return placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(id);
    } catch (const std::exception&) {
        return nullptr;
    }
}

inline std::shared_ptr<Impl::CustomLayer> customLayerOf(const std::shared_ptr<Thor::PlacedNetwork>& placed, uint64_t id) {
    return std::dynamic_pointer_cast<Impl::CustomLayer>(physicalOf(placed, id));
}

}  // namespace PlacedNetworkTiming

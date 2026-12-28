#pragma once

// A layer's stamped plans timed as production runs them, cold, for the benchmarks whose rows are layers:
// thor_conv_production_benchmark (whose head says how the timing works) and thor_model_gap_benchmark. The rotation of
// instances behind a hold, the GEMM and copy rates that give the roof, and the small network a layer is placed in.

#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Network/StampedNetwork.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/CudnnFrontendPlanContest.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Common/TimingContestHold.h"
#include "Utilities/Expression/PlanFusion.h"
#include "Utilities/Expression/StampedEquation.h"
#include "benchmarks/ColdTiming.h"
#include "test/DeepLearning/Api/Helpers/GradientRivet.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace PlanRotation {

namespace Impl = ThorImplementation;
namespace Cold = ThorImplementation::ReductionBenchmarking::ColdTiming;
using DataType = ThorImplementation::DataType;
using ThorImplementation::Tensor;
using ThorImplementation::TensorDescriptor;
using ThorImplementation::TensorPlacement;

inline const char* dtypeName(DataType dtype) {
    switch (dtype) {
        case DataType::FP32:
            return "fp32";
        case DataType::BF16:
            return "bf16";
        case DataType::FP16:
            return "fp16";
        default:
            return "?";
    }
}

inline uint64_t elementBytes(DataType dtype) { return dtype == DataType::FP32 ? 4 : 2; }

inline std::vector<std::string> splitList(const std::string& text) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= text.size()) {
        const size_t comma = text.find(',', start);
        const std::string item = text.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if (!item.empty()) out.push_back(item);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

inline Tensor randomGpuTensor(DataType dtype, const std::vector<uint64_t>& dims, Stream& stream) {
    Tensor tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, stream.getGpuNum()), TensorDescriptor(dtype, dims));
    tensor.fillRandom(-1.0, 1.0, stream);
    return tensor;
}

inline std::string joinStages(const Impl::StampedExecutionPlan& plan) {
    std::string out;
    for (const std::string& name : plan.stageKindNames()) {
        if (!out.empty()) out += '|';
        out += name;
    }
    // An output the plan copies into its destination after its stages (no stage could write it there).
    for (size_t copy = 0; copy < plan.outputCopyCountForDiagnostics(); ++copy) out += "|OutputCopy";
    return out;
}

inline std::string format(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
inline std::string format(const char* fmt, ...) {
    char buffer[8192];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buffer, sizeof(buffer), fmt, args);
    va_end(args);
    return buffer;
}

// A name that says the shape: rank, batch, channels, size, filter, stride, dilation, groups, padding.
// The roof for a dtype: one large cuBLAS GEMM (8192^3), FP32 accumulation, TF32 compute for FP32 storage, the best of
// twenty single runs with the device idle for 10 ms before each. Measured rather than taken from a spec sheet, as the copy
// curve is. (Twenty runs back to back gave 206 to 209 TFLOPS in BF16 in some sessions and 230 in others whose rows were
// within 1 %: a row is short work between pauses, and the reference should be what the device does then.)
inline double gemmTflops(DataType dtype, Stream& stream) {
    constexpr int64_t n = 8192;
    const Tensor a = randomGpuTensor(dtype, {static_cast<uint64_t>(n), static_cast<uint64_t>(n)}, stream);
    const Tensor b = randomGpuTensor(dtype, {static_cast<uint64_t>(n), static_cast<uint64_t>(n)}, stream);
    Tensor c(TensorPlacement(TensorPlacement::MemDevices::GPU, stream.getGpuNum()),
             TensorDescriptor(dtype, {static_cast<uint64_t>(n), static_cast<uint64_t>(n)}));
    stream.synchronize();
    const cudaDataType_t type = dtype == DataType::FP32 ? CUDA_R_32F : dtype == DataType::BF16 ? CUDA_R_16BF : CUDA_R_16F;
    const cublasComputeType_t compute = dtype == DataType::FP32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    cublasHandle_t handle = nullptr;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasCreate failed");
    cublasSetStream(handle, stream.getStream());
    const float alpha = 1.0f, beta = 0.0f;
    const auto gemm = [&]() {
        const cublasStatus_t status = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, a.getMemPtr(), type, n,
                                                   b.getMemPtr(), type, n, &beta, c.getMemPtr(), type, n, compute,
                                                   CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasGemmEx failed");
    };
    for (int i = 0; i < 3; ++i) gemm();
    double best_us = 1e30;
    for (int sample = 0; sample < 20; ++sample) {
        stream.synchronize();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        Event start = stream.putEvent(true);
        gemm();
        Event stop = stream.putEvent(true, true);
        best_us = std::min(best_us, 1000.0 * stop.synchronizeAndReportElapsedTimeInMilliseconds(start));
    }
    cublasDestroy(handle);
    return 2.0 * n * n * n / (best_us * 1e6);
}

// One instance of what is timed: a stamped plan, with its runtime scalars, or kernels that a layer launches itself.
struct InstancePlan {
    std::shared_ptr<Impl::StampedExecutionPlan> plan;
    std::unordered_map<std::string, float> runtime_scalars = {};
    int stage = -1;  // 0 or more: that stage alone, as stamped (StampedExecutionPlan::runStageForDiagnostics)
    // How the placed network runs the plan, where it fused some of it (CustomLayer::StampedPlansForDiagnostics).
    std::shared_ptr<const Impl::PlanFusion> fusion = nullptr;
    std::function<void(Stream&)> launch = {};  // in place of a plan

    [[nodiscard]] bool isStamped() const { return plan != nullptr || launch; }
    [[nodiscard]] bool isFused() const { return fusion != nullptr && stage < 0; }
    // Whether it has to run on the plan's stamping stream.
    [[nodiscard]] bool isBound() const { return plan != nullptr && (isFused() || plan->runsOnlyOnStampingStream()); }
    void runOn(Stream& stream) const {
        if (launch) {
            launch(stream);
        } else if (stage >= 0) {
            plan->runStageForDiagnostics(static_cast<size_t>(stage), stream, runtime_scalars);
        } else if (isFused()) {
            plan->runFused(*fusion, runtime_scalars);
        } else if (runtime_scalars.empty()) {
            plan->runOn(stream);
        } else {
            plan->runOn(stream, runtime_scalars);
        }
    }
};

struct Timing {
    double cold_us = 0.0;
    double warm_us = 0.0;
    double hop_us = 0.0;   // per run, subtracted from cold_us (chained only)
    uint64_t launches = 0; // runs per sample
    bool chained = false;
    double host_us = 0.0;        // the host's queueing of one run: the median over the cold samples
    uint64_t hold_overruns = 0;  // cold samples whose queueing outlasted the hold in front of them
};

// Rotating runs of one plan per instance (see the file comment).
class RotationTimer {
   public:
    RotationTimer(int samples, double interval_us, Stream& bench) : samples_(samples), interval_us_(interval_us), bench_(bench) {}

    Timing time(const std::vector<InstancePlan>& instances) {
        Timing timing;
        if (instances.empty()) throw std::runtime_error("no instances to time");
        std::vector<Stream> streams;
        for (const InstancePlan& instance : instances) {
            if (!instance.isStamped()) throw std::runtime_error("an instance has no stamped plan");
            timing.chained = timing.chained || instance.isBound();
            streams.push_back(instance.plan != nullptr ? instance.plan->stampingStream() : bench_);
        }
        const size_t count = instances.size();

        // One run of instance i. Chained: on its stamping stream, after the run before it (prev).
        std::optional<Event> prev;
        const auto run = [&](size_t i) {
            const InstancePlan& instance = instances[i];
            if (!timing.chained) {
                instance.runOn(bench_);
                return;
            }
            Stream& stream = streams[i];
            if (prev.has_value()) stream.waitEvent(prev.value());
            instance.runOn(stream);
            prev = stream.putEvent();
        };
        const auto hop = [&](size_t i) {
            Stream& stream = streams[i];
            if (prev.has_value()) stream.waitEvent(prev.value());
            prev = stream.putEvent();
        };
        const auto finish = [&]() {
            if (timing.chained && prev.has_value()) bench_.waitEvent(prev.value());
        };
        const auto syncAll = [&]() {
            bench_.synchronize();
            for (Stream& stream : streams) stream.synchronize();
        };

        // Load every instance once; then a probe of one round, behind a hold, for the per-run time and the host's
        // queueing time.
        for (size_t i = 0; i < count; ++i) run(i);
        finish();
        syncAll();
        prev.reset();
        Impl::holdStreamForTimingContest(bench_, 2000);
        Event probe_start = bench_.putEvent(true);
        if (timing.chained) prev = probe_start;
        const auto queue_start = std::chrono::steady_clock::now();
        for (size_t i = 0; i < count; ++i) run(i);
        finish();
        const double host_per_run_us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - queue_start).count() / count;
        Event probe_stop = bench_.putEvent(true, true);
        const double probe_us = 1000.0 * probe_stop.synchronizeAndReportElapsedTimeInMilliseconds(probe_start) / count;
        syncAll();
        prev.reset();

        // Runs per sample: about interval_us of GPU time, at least one round, and few enough that the host queues them
        // within the hold's reach.
        uint64_t launches = Cold::launchesPerSample(probe_us, interval_us_, 16384);
        launches = std::max<uint64_t>(launches, count);
        const double host_cap = 15000.0 / std::max(host_per_run_us, 0.1);
        launches = std::max<uint64_t>(1, std::min<uint64_t>(launches, static_cast<uint64_t>(host_cap)));
        timing.launches = launches;
        const uint32_t hold_us = static_cast<uint32_t>(std::clamp(1.3 * host_per_run_us * launches + 100.0, 100.0, 20000.0));

        // Samples: hold, start, `launches` runs round robin, stop. queued_us: the host's time from the hold's launch to
        // the last run's, which the hold has to outlast for the GPU not to wait on the host inside the timed span.
        const auto sample = [&](const std::function<void(size_t)>& step, double* queued_us) {
            prev.reset();
            const auto queue_start = std::chrono::steady_clock::now();
            Impl::holdStreamForTimingContest(bench_, hold_us);
            Event start = bench_.putEvent(true);
            if (timing.chained) prev = start;
            size_t next = 0;
            for (uint64_t l = 0; l < launches; ++l) {
                step(next);
                next = next + 1 == count ? 0 : next + 1;
            }
            finish();
            if (queued_us != nullptr) {
                *queued_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - queue_start).count();
            }
            Event stop = bench_.putEvent(true, true);
            const double us = 1000.0 * stop.synchronizeAndReportElapsedTimeInMilliseconds(start) / static_cast<double>(launches);
            syncAll();
            return us;
        };
        std::vector<double> cold, hops, host;
        for (int s = 0; s < samples_; ++s) {
            double queued_us = 0.0;
            cold.push_back(sample(run, &queued_us));
            host.push_back(queued_us / static_cast<double>(launches));
            if (queued_us > static_cast<double>(hold_us)) ++timing.hold_overruns;
            if (timing.chained) hops.push_back(sample(hop, nullptr));
        }
        timing.cold_us = Cold::median(cold);
        timing.host_us = Cold::median(host);
        if (timing.chained) {
            timing.hop_us = Cold::median(hops);
            timing.cold_us = std::max(timing.cold_us - timing.hop_us, 0.0);
        }

        // Warm: the first instance back to back on its own stream (or the benchmark's).
        Stream warm_stream = timing.chained ? streams[0] : bench_;
        const InstancePlan& first = instances[0];
        for (int i = 0; i < 3; ++i) first.runOn(warm_stream);
        warm_stream.synchronize();
        std::vector<double> warm;
        for (int s = 0; s < samples_; ++s) {
            Impl::holdStreamForTimingContest(warm_stream, hold_us);
            Event start = warm_stream.putEvent(true);
            for (uint64_t l = 0; l < launches; ++l) first.runOn(warm_stream);
            Event stop = warm_stream.putEvent(true, true);
            warm.push_back(1000.0 * stop.synchronizeAndReportElapsedTimeInMilliseconds(start) / static_cast<double>(launches));
        }
        timing.warm_us = Cold::median(warm);
        return timing;
    }

    // What the stream runs in front of the one timed run of timeAlone (--clear-timing).
    enum class Lead {
        CLEAR_HOLD,        // the cache emptied, then the hold: the layers' contest's sample through patch 2230
        HOLD_CLEAR,        // the hold, then the cache emptied: the contest's sample now
        HOLD_CLEAR_PRIME,  // the hold, the cache emptied, then another instance's run: the same kernels just ran
        HOLD_CLEAR_FEED,   // the hold, the cache emptied, then the run's upstream operand written
    };

    // One instance's plan timed by itself: one run between the events; the median of the samples, us. `clear` queues
    // what empties the cache on the stream; `primer` (HOLD_CLEAR_PRIME) is another instance of the same layer; `feed`
    // (HOLD_CLEAR_FEED) queues the write of the operand the layer before would have written. On the plan's own stream
    // where it has to run there; a primer that has to run on its own stream is handed to and from before the start
    // event, so the hand-over is not timed.
    double timeAlone(const InstancePlan& instance,
                     Lead lead,
                     const std::function<void(Stream&)>& clear,
                     const InstancePlan* primer = nullptr,
                     const std::function<void(Stream&)>& feed = {}) {
        if (!instance.isStamped()) throw std::runtime_error("an instance has no stamped plan");
        const bool prime = lead == Lead::HOLD_CLEAR_PRIME;
        if (prime && (primer == nullptr || !primer->isStamped())) throw std::runtime_error("no other instance to run first");
        if (lead == Lead::HOLD_CLEAR_FEED && !feed) throw std::runtime_error("nothing writes the upstream operand");
        Stream stream = instance.isBound() ? instance.plan->stampingStream() : bench_;
        const bool primer_bound = prime && primer->isBound();
        Stream primer_stream = primer_bound ? primer->plan->stampingStream() : stream;
        instance.runOn(stream);
        stream.synchronize();
        const auto queue_start = std::chrono::steady_clock::now();
        instance.runOn(stream);
        const double host_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - queue_start).count();
        stream.synchronize();
        // The hold outlasts the queueing of all that follows it: what empties the cache, the primer's run, the run.
        const uint32_t hold_us = static_cast<uint32_t>(std::clamp((prime ? 4.0 : 2.0) * host_us + 100.0, 100.0, 20000.0));
        std::vector<double> samples;
        for (int s = 0; s < std::max(samples_, 15); ++s) {
            if (lead == Lead::CLEAR_HOLD) clear(stream);
            Impl::holdStreamForTimingContest(stream, hold_us);
            if (lead != Lead::CLEAR_HOLD) clear(stream);
            if (lead == Lead::HOLD_CLEAR_FEED) feed(stream);
            if (prime && primer_bound) {
                Event cleared = stream.putEvent();
                primer_stream.waitEvent(cleared);
                primer->runOn(primer_stream);
                Event primed = primer_stream.putEvent();
                stream.waitEvent(primed);
            } else if (prime) {
                primer->runOn(stream);
            }
            Event start = stream.putEvent(true);
            instance.runOn(stream);
            Event stop = stream.putEvent(true, true);
            samples.push_back(1000.0 * stop.synchronizeAndReportElapsedTimeInMilliseconds(start));
            stream.synchronize();
            if (primer_bound) primer_stream.synchronize();
        }
        return Cold::median(samples);
    }

    // The plan timed by the timed contest the layers' contest runs (Impl::runTimedContest): two candidates that are
    // both this plan, one execution a sample; its prepare is `clear` and then `feed`, which writes the plan's upstream
    // operand as the contest writes its slots'. The first candidate's score, us: what the layers' contest would read
    // of the layer's own plan on the layer's own tensors.
    double timeAsContest(const InstancePlan& instance,
                         const std::function<void(Stream&)>& clear,
                         const std::function<void(Stream&)>& feed) {
        if (!instance.isStamped()) throw std::runtime_error("an instance has no stamped plan");
        Stream stream = instance.isBound() ? instance.plan->stampingStream() : bench_;
        std::array<Impl::CudnnFrontendContestCandidate, 2> candidates;
        candidates[0].plan_index = 0;
        candidates[1].plan_index = 1;
        Impl::runTimedContest(
            stream,
            {&candidates[0], &candidates[1]},
            [](const Impl::CudnnFrontendContestCandidate&) {},
            [&](int) { instance.runOn(stream); },
            "The layer benchmark's",
            /*max_launches_per_sample=*/1,
            [&]() {
                clear(stream);
                feed(stream);
            });
        stream.synchronize();
        if (candidates[0].failed || !std::isfinite(candidates[0].score_ms)) {
            throw std::runtime_error("the timed contest did not time the plan: " + candidates[0].rejection_reason);
        }
        return 1000.0 * static_cast<double>(candidates[0].score_ms);
    }

   private:
    int samples_;
    double interval_us_;
    Stream& bench_;
};

// A placed network around one layer, after one pass through the layer's own forward (and backward when training), so its
// plans are stamped and hold this pass's state.
struct PlacedLayer {
    std::unique_ptr<Thor::Network> network;
    std::shared_ptr<Thor::PlacedNetwork> placed;
    std::shared_ptr<Impl::CustomLayer> layer;
};

// The layer that `build` makes of the riveted input: its id and its output.
using BuildLayer = std::function<std::pair<uint64_t, Thor::Tensor>(Thor::Network&, const Thor::Tensor&)>;

// Places it in place.network: a rivet behind the layer, an output, and SGD at a learning rate that leaves the weights as they
// were. `values`: what the layer's input comes from. A rivet between makes the layer compute dX, as a layer inside a
// model does; without one (input_gradient false) it reads the network's input, as a stem does.
inline void placeAround(PlacedLayer& place, const Thor::Tensor& values, DataType dtype, uint32_t batch, bool inference, bool input_gradient, const BuildLayer& build) {
    Thor::Network& network = *place.network;
    std::optional<Thor::GradientRivet> input_rivet;
    if (input_gradient) input_rivet = Thor::GradientRivet::Builder().network(network).tensor(values).build();
    const auto [layer_id, layer_output] = build(network, input_gradient ? input_rivet->getFeatureOutput().value() : values);
    Thor::GradientRivet output_rivet = Thor::GradientRivet::Builder().network(network).tensor(layer_output).build();
    Thor::NetworkOutput output =
        Thor::NetworkOutput::Builder().network(network).name("output").inputTensor(output_rivet.getFeatureOutput().value()).dataType(dtype).build();
    (void)Thor::Sgd::Builder().network(network).initialLearningRate(1e-20f).decay(0.0f).momentum(0.0f).build();

    place.placed = network.place(batch, inference);
    if (place.placed == nullptr) throw std::runtime_error("placement failed");
    place.layer = std::dynamic_pointer_cast<Impl::CustomLayer>(place.placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(layer_id));
    if (place.layer == nullptr) throw std::runtime_error("the physical layer is not a CustomLayer");
}

// One pass through the layer's own code. feed: puts a batch in the network's inputs.
inline void passThrough(PlacedLayer& place, uint32_t batch, bool inference, const std::function<void(Impl::StampedNetwork&)>& feed) {
    Impl::StampedNetwork& stamped = place.placed->getStampedNetwork(0);
    feed(stamped);
    stamped.getOutputs().at(0)->getOutputReadyEvent().synchronize();
    if (inference) return;
    Tensor error_input = place.layer->getErrorInputs()[0].value();
    Stream layer_stream = place.layer->getStreams()[0];
    error_input.fillRandom(-1.0, 1.0, layer_stream);
    place.layer->backward(error_input, batch);
    if (place.layer->getGradientUpdateStream().has_value()) {
        Stream gradient_stream = place.layer->getGradientUpdateStream().value();
        gradient_stream.synchronize();
    }
    layer_stream.synchronize();
}

// Both for a layer on a dense input [batch, dims...].
inline PlacedLayer placeOnDenseInput(const std::string& name,
                                     const std::vector<uint64_t>& dims,
                                     DataType dtype,
                                     uint32_t batch,
                                     bool inference,
                                     bool input_gradient,
                                     const BuildLayer& build,
                                     Stream& stream) {
    PlacedLayer place;
    place.network = std::make_unique<Thor::Network>(name);
    Thor::NetworkInput input = Thor::NetworkInput::Builder().network(*place.network).name("input").dimensions(dims).dataType(dtype).build();
    placeAround(place, input.getFeatureOutput().value(), dtype, batch, inference, input_gradient, build);
    passThrough(place, batch, inference, [&](Impl::StampedNetwork& stamped) {
        std::vector<uint64_t> batched = {batch};
        batched.insert(batched.end(), dims.begin(), dims.end());
        const Tensor x = randomGpuTensor(dtype, batched, stream);
        stream.synchronize();
        stamped.getNamedInput("input")->forward(x, false, batch);
    });
    return place;
}

// The layer's plans, as its network runs them.
inline InstancePlan forwardOf(const PlacedLayer& place, bool inference) {
    const Impl::CustomLayer::StampedPlansForDiagnostics plans = place.layer->stampedPlansForDiagnostics(inference);
    if (plans.forward == nullptr) throw std::runtime_error("the forward plan is not stamped");
    return {.plan = plans.forward, .fusion = plans.forward_fusion};
}
inline InstancePlan backwardOf(const PlacedLayer& place) {
    const Impl::CustomLayer::StampedPlansForDiagnostics plans = place.layer->stampedPlansForDiagnostics();
    if (plans.backward == nullptr) throw std::runtime_error("the backward plan is not stamped");
    return {.plan = plans.backward, .runtime_scalars = plans.backward_runtime_scalars, .fusion = plans.backward_fusion};
}

}  // namespace PlanRotation

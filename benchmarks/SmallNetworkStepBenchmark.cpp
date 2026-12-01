// How many training batches a second Thor can run on a very small network, and what stops it going faster.
//
// A tiny network does almost no arithmetic, so a training step costs what it costs to issue it: the host's work to
// enqueue every operation, and the GPU's floor for each launch and each cross-stream dependency. This benchmark
// measures those separately, below the Trainer, so the limit can be named:
//
//   floor      Plain CUDA, no Thor: an empty kernel's host launch cost and its GPU cost back to back, and one
//              cross-stream hop (kernel, record, wait on the other stream, kernel, record, wait back).
//   pipelined  The real stamp, driven the way the native queued runner drives it (PlacedNetwork::submitBatch with a
//              queue slot, a reusable processing-finished event per slot, waitForOutputsOnProcessingStream = false,
//              Optimizer::updateHyperParameters before each batch), queue depth --queue-depth, for --seconds. Reports
//              the host time inside the submit (Batch build + hyper-parameters + submitBatch), the host time waiting
//              for a slot, and the wall time per batch.
//   gated      The GPU's own time per batch: a gate kernel holds every NetworkInput stream while the host queues
//              --gated-batches batches with no waits, then the GPU runs them back to back. Timed from the gate's
//              release to the last batch's end, so the host's speed is out of it. If the gate opens before the host
//              has queued everything (a submit blocked: CUDA's launch queue was full, or the submit waited on GPU
//              work), the case is retried with fewer batches and a longer hold, and the note says so.
//
// From the three: host ceiling = 1 / submit time, GPU ceiling = 1 / gated time, measured = 1 / wall time. The limit
// column names the lower ceiling; "neither" means the measured rate is well below both (the host and the GPU are not
// overlapping: something serializes them).
//
// The Trainer adds the data loader, the submit coordinator thread, the completion callbacks and the stats on top; see
// benchmarks/small_network_training_throughput.py for that level, which is meant to be read against this one.
//
// Network: NetworkInput "features" [--in-features] -> --hidden FullyConnected layers of --width (default activation,
// GELU, fused) -> FullyConnected [--out-features] no activation -> MSE (batch loss, FP32) -> NetworkOutput "loss"
// (to the host, as the Trainer reports it). Labels come in as NetworkInput "labels". FP32 throughout.
//
// Options: --batch a,b (default 1,32,256,1024), --hidden a,b (default 0,2), --width n (32), --in-features n (16),
// --out-features n (1), --optimizer sgd,adam (default both; SGD with momentum 0.9), --inputs cpu,gpu (default both:
// host tensors staged through the input ring, or same-GPU tensors loaded directly, as with device dataset storage),
// --queue-depth n (4, the Trainer's default), --seconds s (1.0), --repeats n (3: the pipelined window is run n times
// and the median by wall time reported, with the spread), --warmup n (64), --gated-batches n (16: more fill CUDA's
// launch queue while the GPU is held),
// --no-floor, --profile (cudaProfilerStart/Stop around each case's pipelined window, for nsys
// --capture-range=cudaProfilerApi; run one case with it), --csv path.
//
// Every submit is an NVTX range ("submit"), and each case is one ("case ..."), so an nsys capture of this binary
// lines the host's submits up against the GPU's kernels.

#include "DeepLearning/Api/Data/Batch.h"
#include "DeepLearning/Api/Data/BatchFieldSource.h"
#include "DeepLearning/Api/Layers/Learning/FullyConnected.h"
#include "DeepLearning/Api/Layers/Loss/MeanSquaredError.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Network/StampedNetwork.h"
#include "DeepLearning/Api/Optimizers/Adam.h"
#include "DeepLearning/Api/Optimizers/Optimizer.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/Stream.h"

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define THOR_SMALL_NETWORK_NVTX 1
#else
#define THOR_SMALL_NETWORK_NVTX 0
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

cudaError_t launchSmallNetworkGateKernel(cudaStream_t stream, uint64_t holdNs);
cudaError_t launchSmallNetworkEmptyKernel(cudaStream_t stream);

namespace {

namespace Impl = ThorImplementation;
using Clock = std::chrono::steady_clock;

double microsBetween(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

void checkCuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

struct NvtxRange {
    explicit NvtxRange(const char* name) {
#if THOR_SMALL_NETWORK_NVTX
        nvtxRangePushA(name);
#else
        (void)name;
#endif
    }
    explicit NvtxRange(const std::string& name) : NvtxRange(name.c_str()) {}
    ~NvtxRange() {
#if THOR_SMALL_NETWORK_NVTX
        nvtxRangePop();
#endif
    }
    NvtxRange(const NvtxRange&) = delete;
    NvtxRange& operator=(const NvtxRange&) = delete;
};

struct Options {
    std::vector<uint32_t> batches{1, 32, 256, 1024};
    std::vector<uint32_t> hidden{0, 2};
    uint32_t width = 32;
    uint32_t inFeatures = 16;
    uint32_t outFeatures = 1;
    std::vector<std::string> optimizers{"sgd", "adam"};
    std::vector<std::string> inputs{"cpu", "gpu"};
    uint32_t queueDepth = 4;
    double seconds = 1.0;
    uint32_t warmup = 64;
    uint32_t gatedBatches = 16;
    uint32_t repeats = 3;
    bool floor = true;
    bool profile = false;
    std::string csv;
};

std::vector<std::string> splitList(const std::string& text) {
    std::vector<std::string> parts;
    std::stringstream stream(text);
    std::string part;
    while (std::getline(stream, part, ',')) {
        if (!part.empty()) parts.push_back(part);
    }
    if (parts.empty()) throw std::invalid_argument("empty list: '" + text + "'");
    return parts;
}

std::vector<uint32_t> splitUints(const std::string& text) {
    std::vector<uint32_t> values;
    for (const std::string& part : splitList(text)) values.push_back(static_cast<uint32_t>(std::stoul(part)));
    return values;
}

Options parseOptions(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(arg + " needs a value");
            return argv[++i];
        };
        if (arg == "--batch") o.batches = splitUints(value());
        else if (arg == "--hidden") o.hidden = splitUints(value());
        else if (arg == "--width") o.width = static_cast<uint32_t>(std::stoul(value()));
        else if (arg == "--in-features") o.inFeatures = static_cast<uint32_t>(std::stoul(value()));
        else if (arg == "--out-features") o.outFeatures = static_cast<uint32_t>(std::stoul(value()));
        else if (arg == "--optimizer") o.optimizers = splitList(value());
        else if (arg == "--inputs") o.inputs = splitList(value());
        else if (arg == "--queue-depth") o.queueDepth = static_cast<uint32_t>(std::stoul(value()));
        else if (arg == "--seconds") o.seconds = std::stod(value());
        else if (arg == "--warmup") o.warmup = static_cast<uint32_t>(std::stoul(value()));
        else if (arg == "--gated-batches") o.gatedBatches = static_cast<uint32_t>(std::stoul(value()));
        else if (arg == "--repeats") o.repeats = static_cast<uint32_t>(std::stoul(value()));
        else if (arg == "--no-floor") o.floor = false;
        else if (arg == "--profile") o.profile = true;
        else if (arg == "--csv") o.csv = value();
        else throw std::invalid_argument("unknown option " + arg);
    }
    for (const std::string& optimizer : o.optimizers) {
        if (optimizer != "sgd" && optimizer != "adam") throw std::invalid_argument("--optimizer takes sgd,adam");
    }
    for (const std::string& inputs : o.inputs) {
        if (inputs != "cpu" && inputs != "gpu") throw std::invalid_argument("--inputs takes cpu,gpu");
    }
    if (o.queueDepth == 0 || o.gatedBatches == 0 || o.repeats == 0 || o.width == 0 || o.inFeatures == 0 || o.outFeatures == 0)
        throw std::invalid_argument("--queue-depth, --gated-batches and the feature counts must be positive");
    return o;
}

// ---------------------------------------------------------------------------------------------------------------
// Launch floor: plain CUDA.

struct FloorResult {
    double hostLaunchUs = 0.0;
    double gpuLaunchUs = 0.0;
    double hostHopUs = 0.0;
    double gpuHopUs = 0.0;
    bool gpuLaunchValid = false;
    bool gpuHopValid = false;
};

FloorResult measureFloor() {
    NvtxRange range("floor");
    FloorResult r;
    cudaStream_t a = nullptr;
    cudaStream_t b = nullptr;
    checkCuda(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking), "stream");
    checkCuda(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking), "stream");
    cudaEvent_t start = nullptr;
    cudaEvent_t end = nullptr;
    cudaEvent_t onA = nullptr;
    cudaEvent_t onB = nullptr;
    checkCuda(cudaEventCreate(&start), "event");
    checkCuda(cudaEventCreate(&end), "event");
    checkCuda(cudaEventCreateWithFlags(&onA, cudaEventDisableTiming), "event");
    checkCuda(cudaEventCreateWithFlags(&onB, cudaEventDisableTiming), "event");

    for (int i = 0; i < 1000; ++i) checkCuda(launchSmallNetworkEmptyKernel(a), "empty kernel");
    checkCuda(cudaStreamSynchronize(a), "sync");

    // Host cost of a launch: the GPU keeps up with empty kernels, so this is the API call.
    constexpr int hostLaunches = 20000;
    auto t0 = Clock::now();
    for (int i = 0; i < hostLaunches; ++i) checkCuda(launchSmallNetworkEmptyKernel(a), "empty kernel");
    auto t1 = Clock::now();
    checkCuda(cudaStreamSynchronize(a), "sync");
    r.hostLaunchUs = microsBetween(t0, t1) / hostLaunches;

    // GPU cost of a launch, back to back behind a gate.
    // Few enough not to fill CUDA's launch queue while the gate holds the stream.
    constexpr int gatedLaunches = 512;
    checkCuda(launchSmallNetworkGateKernel(a, 50'000'000ULL), "gate");
    checkCuda(cudaEventRecord(start, a), "record");
    for (int i = 0; i < gatedLaunches; ++i) checkCuda(launchSmallNetworkEmptyKernel(a), "empty kernel");
    r.gpuLaunchValid = cudaEventQuery(start) == cudaErrorNotReady;
    checkCuda(cudaEventRecord(end, a), "record");
    checkCuda(cudaEventSynchronize(end), "sync");
    float ms = 0.0f;
    checkCuda(cudaEventElapsedTime(&ms, start, end), "elapsed");
    r.gpuLaunchUs = 1000.0 * ms / gatedLaunches;

    // One hop: a kernel on A, B waits for it, a kernel on B, A waits for that.
    constexpr int hops = 200;
    auto hop = [&]() {
        checkCuda(launchSmallNetworkEmptyKernel(a), "empty kernel");
        checkCuda(cudaEventRecord(onA, a), "record");
        checkCuda(cudaStreamWaitEvent(b, onA, 0), "wait");
        checkCuda(launchSmallNetworkEmptyKernel(b), "empty kernel");
        checkCuda(cudaEventRecord(onB, b), "record");
        checkCuda(cudaStreamWaitEvent(a, onB, 0), "wait");
    };
    for (int i = 0; i < 100; ++i) hop();
    checkCuda(cudaStreamSynchronize(a), "sync");
    t0 = Clock::now();
    for (int i = 0; i < hops; ++i) hop();
    t1 = Clock::now();
    checkCuda(cudaStreamSynchronize(a), "sync");
    r.hostHopUs = microsBetween(t0, t1) / hops;

    checkCuda(launchSmallNetworkGateKernel(a, 50'000'000ULL), "gate");
    checkCuda(cudaEventRecord(start, a), "record");
    for (int i = 0; i < hops; ++i) hop();
    r.gpuHopValid = cudaEventQuery(start) == cudaErrorNotReady;
    checkCuda(cudaEventRecord(end, a), "record");
    checkCuda(cudaEventSynchronize(end), "sync");
    checkCuda(cudaEventElapsedTime(&ms, start, end), "elapsed");
    r.gpuHopUs = 1000.0 * ms / hops;

    cudaEventDestroy(start);
    cudaEventDestroy(end);
    cudaEventDestroy(onA);
    cudaEventDestroy(onB);
    cudaStreamDestroy(a);
    cudaStreamDestroy(b);
    return r;
}

// ---------------------------------------------------------------------------------------------------------------
// The small network, placed and driven like the native queued runner drives it.

struct CaseConfig {
    std::string optimizer;
    std::string inputs;
    uint32_t hidden = 0;
    uint32_t width = 0;
    uint32_t batch = 0;
};

std::string caseName(const CaseConfig& c) {
    std::ostringstream s;
    s << c.optimizer << " inputs=" << c.inputs << " hidden=" << c.hidden << "x" << c.width << " batch=" << c.batch;
    return s.str();
}

struct CaseResult {
    CaseConfig config;
    uint32_t trainableLayers = 0;
    uint64_t pipelinedBatches = 0;
    double submitMeanUs = 0.0;
    double submitP50Us = 0.0;
    double submitP90Us = 0.0;
    double waitMeanUs = 0.0;
    double wallUs = 0.0;
    double minBatchesPerSecond = 0.0;
    double maxBatchesPerSecond = 0.0;
    std::optional<double> gatedGpuUs;
    uint32_t gatedBatches = 0;
    std::string gatedNote;
};

class SmallNetworkRun {
   public:
    SmallNetworkRun(const Options& opts, const CaseConfig& config) : opts(opts), config(config) {
        network = std::make_unique<Thor::Network>("small_network_step_benchmark");
        const Impl::DataType fp32 = Impl::DataType::FP32;
        Thor::NetworkInput features = Thor::NetworkInput::Builder()
                                          .network(*network)
                                          .name("features")
                                          .dimensions({opts.inFeatures})
                                          .dataType(fp32)
                                          .build();
        Thor::NetworkInput labels = Thor::NetworkInput::Builder()
                                        .network(*network)
                                        .name("labels")
                                        .dimensions({opts.outFeatures})
                                        .dataType(fp32)
                                        .build();
        Thor::Tensor activations = features.getFeatureOutput().value();
        for (uint32_t layer = 0; layer < config.hidden; ++layer) {
            activations = Thor::FullyConnected::Builder()
                              .network(*network)
                              .featureInput(activations)
                              .numOutputFeatures(config.width)
                              .hasBias(true)
                              .build()
                              .getFeatureOutput()
                              .value();
        }
        Thor::Tensor predictions = Thor::FullyConnected::Builder()
                                       .network(*network)
                                       .featureInput(activations)
                                       .numOutputFeatures(opts.outFeatures)
                                       .hasBias(true)
                                       .noActivation()
                                       .build()
                                       .getFeatureOutput()
                                       .value();
        Thor::MSE loss = Thor::MSE::Builder()
                             .network(*network)
                             .predictions(predictions)
                             .labels(labels.getFeatureOutput().value())
                             .lossDataType(fp32)
                             .build();
        Thor::NetworkOutput::Builder().network(*network).name("loss").inputTensor(loss.getLoss()).dataType(fp32).build();
        if (config.optimizer == "sgd") {
            (void)Thor::Sgd::Builder().network(*network).initialLearningRate(1.0e-3f).decay(0.0f).momentum(0.9f).build();
        } else {
            (void)Thor::Adam::Builder().network(*network).alpha(1.0e-3f).build();
        }

        std::vector<Event> initDone;
        placed = network->place(config.batch, initDone, /*inferenceOnly=*/false, std::vector<int32_t>{0}, /*forcedNumStampsPerGpu=*/1);
        for (Event& event : initDone) event.synchronize();

        const uint32_t depth = opts.queueDepth;
        placed->preallocateOutputSlots(depth);
        const Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
        const Impl::TensorPlacement gpu(Impl::TensorPlacement::MemDevices::GPU, 0);
        const Impl::TensorPlacement sourcePlacement = config.inputs == "gpu" ? gpu : cpu;
        placed->configureBatchInputSources({
            {"features", Thor::BatchFieldSourceDescription::materialized(sourcePlacement)},
            {"labels", Thor::BatchFieldSourceDescription::materialized(sourcePlacement)},
        });
        placed->preallocateInputSlots(depth);
        placed->synchronize();

        // The batch's tensors: written once and resubmitted every batch, as an in-memory dataset's would be.
        featuresTensor = makeInput({config.batch, opts.inFeatures}, sourcePlacement, 0.25f);
        labelsTensor = makeInput({config.batch, opts.outFeatures}, sourcePlacement, -0.5f);

        processingFinished.resize(depth);
        outputReady.resize(depth);
        busy.assign(depth, false);
    }

    ~SmallNetworkRun() {
        try {
            drain();
        } catch (...) {
        }
        placed.reset();
        network.reset();
    }

    uint32_t trainableLayers() { return static_cast<uint32_t>(placed->getStampedNetwork(0).getNumTrainableLayers()); }

    void runPipelined(uint64_t minBatches, double seconds, CaseResult& result) {
        NvtxRange range("pipelined");
        std::vector<double> submitUs;
        submitUs.reserve(1 << 16);
        double waitUs = 0.0;
        const auto t0 = Clock::now();
        uint64_t count = 0;
        while (true) {
            const uint32_t slot = static_cast<uint32_t>(nextBatch % opts.queueDepth);
            const auto w0 = Clock::now();
            waitSlot(slot);
            const auto w1 = Clock::now();
            submit(slot);
            const auto s1 = Clock::now();
            waitUs += microsBetween(w0, w1);
            submitUs.push_back(microsBetween(w1, s1));
            ++count;
            if (count >= minBatches && microsBetween(t0, s1) >= seconds * 1.0e6) break;
        }
        drain();
        const auto t1 = Clock::now();
        if (minBatches == 0) return;
        result.pipelinedBatches = count;
        result.wallUs = microsBetween(t0, t1) / static_cast<double>(count);
        result.waitMeanUs = waitUs / static_cast<double>(count);
        double total = 0.0;
        for (double us : submitUs) total += us;
        result.submitMeanUs = total / static_cast<double>(submitUs.size());
        std::sort(submitUs.begin(), submitUs.end());
        result.submitP50Us = submitUs[submitUs.size() / 2];
        result.submitP90Us = submitUs[(submitUs.size() * 9) / 10];
    }

    void runGated(CaseResult& result) {
        NvtxRange range("gated");
        uint32_t batches = opts.gatedBatches;
        const double submitEstimateUs = std::max(result.submitMeanUs, 20.0);
        double holdUs = std::clamp(4.0 * batches * submitEstimateUs + 5000.0, 10000.0, 1.0e6);
        std::string note;
        for (int attempt = 0; attempt < 4; ++attempt) {
            drain();
            Impl::StampedNetwork& stamp = placed->getStampedNetwork(0);
            std::vector<std::shared_ptr<Impl::NetworkInput>> inputs = stamp.getInputs();
            if (inputs.empty()) throw std::runtime_error("the stamp has no inputs");

            Stream gateStream(0);
            Event start(0, /*enableTiming=*/true);
            Event end(0, /*enableTiming=*/true);
            checkCuda(launchSmallNetworkGateKernel(gateStream, static_cast<uint64_t>(holdUs * 1000.0)), "gate");
            start.record(gateStream);
            for (const std::shared_ptr<Impl::NetworkInput>& input : inputs) input->getStream().waitEvent(start);

            double longestSubmitUs = 0.0;
            const auto h0 = Clock::now();
            for (uint32_t i = 0; i < batches; ++i) {
                const uint32_t slot = static_cast<uint32_t>(nextBatch % opts.queueDepth);
                const auto s0 = Clock::now();
                submit(slot);
                longestSubmitUs = std::max(longestSubmitUs, microsBetween(s0, Clock::now()));
            }
            const double enqueueUs = microsBetween(h0, Clock::now());
            const bool gateStillHeld = cudaEventQuery(static_cast<cudaEvent_t>(start)) == cudaErrorNotReady;
            end.record(inputs[0]->getStream());
            const float ms = end.synchronizeAndReportElapsedTimeInMilliseconds(start);
            drain();

            if (gateStillHeld) {
                result.gatedGpuUs = 1000.0 * ms / batches;
                result.gatedBatches = batches;
                result.gatedNote = note;
                return;
            }
            std::ostringstream why;
            if (longestSubmitUs > 0.25 * holdUs) {
                why << "a submit blocked " << static_cast<uint64_t>(longestSubmitUs) << " us while the GPU was held"
                    << " (launch queue full, or a host wait on GPU work) at " << batches << " batches; ";
                batches = std::max<uint32_t>(4, batches / 4);
                holdUs = std::min(holdUs * 2.0, 4.0e6);
            } else {
                why << "the host took " << static_cast<uint64_t>(enqueueUs) << " us to queue " << batches
                    << " batches, past a " << static_cast<uint64_t>(holdUs) << " us hold; ";
                holdUs = std::min(holdUs * 4.0, 4.0e6);
            }
            note += why.str();
        }
        result.gatedNote = note + "gave up";
    }

   private:
    Impl::Tensor makeInput(const std::vector<uint64_t>& dimensions, const Impl::TensorPlacement& placement, float base) {
        const Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
        Impl::Tensor host(cpu, Impl::TensorDescriptor(Impl::DataType::FP32, dimensions));
        float* values = host.getMemPtr<float>();
        const uint64_t n = host.getTotalNumElements();
        for (uint64_t i = 0; i < n; ++i) values[i] = base + 0.01f * static_cast<float>(static_cast<int64_t>(i % 37) - 18);
        if (placement.getMemDevice() == Impl::TensorPlacement::MemDevices::CPU) return host;
        Impl::Tensor device(placement, host.getDescriptor());
        Stream stream(0);
        device.copyFromAsync(host, stream);
        stream.synchronize();
        return device;
    }

    void submit(uint32_t slot) {
        NvtxRange range("submit");
        // What the runner does per batch on its submitting thread: advance the optimizers' hyper-parameters, bind a
        // fresh Batch, submit into the slot with outputs left to the completion side.
        Thor::Optimizer::updateHyperParameters(placed.get(), /*epoch=*/0, nextBatch, /*batchesPerEpoch=*/1ULL << 40);
        ::Batch batch;
        batch.insert("features", featuresTensor);
        batch.insert("labels", labelsTensor);
        std::map<std::string, Impl::Tensor> outputs;
        outputReady[slot].clear();
        (void)placed->submitBatch(0,
                                  batch,
                                  outputs,
                                  outputReady[slot],
                                  /*isInferenceOnly=*/false,
                                  &processingFinished[slot],
                                  /*waitForOutputsOnProcessingStream=*/false,
                                  /*submitTiming=*/nullptr,
                                  slot);
        busy[slot] = true;
        ++nextBatch;
    }

    void waitSlot(uint32_t slot) {
        if (!busy[slot]) return;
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

    const Options& opts;
    CaseConfig config;
    std::unique_ptr<Thor::Network> network;
    std::shared_ptr<Thor::PlacedNetwork> placed;
    Impl::Tensor featuresTensor;
    Impl::Tensor labelsTensor;
    std::vector<Event> processingFinished;
    std::vector<std::map<std::string, Event>> outputReady;
    std::vector<bool> busy;
    uint64_t nextBatch = 0;
};

CaseResult runCase(const Options& opts, const CaseConfig& config) {
    NvtxRange range("case " + caseName(config));
    CaseResult result;
    result.config = config;
    SmallNetworkRun run(opts, config);
    result.trainableLayers = run.trainableLayers();
    CaseResult warmup;
    run.runPipelined(opts.warmup, 0.0, warmup);
    // --profile: the pipelined window alone is the profiler's capture range (nsys --capture-range=cudaProfilerApi).
    if (opts.profile) checkCuda(cudaProfilerStart(), "cudaProfilerStart");
    std::vector<CaseResult> repeats;
    for (uint32_t r = 0; r < opts.repeats; ++r) {
        CaseResult one = result;
        run.runPipelined(200, opts.seconds, one);
        repeats.push_back(one);
    }
    if (opts.profile) checkCuda(cudaProfilerStop(), "cudaProfilerStop");
    std::sort(repeats.begin(), repeats.end(), [](const CaseResult& a, const CaseResult& b) { return a.wallUs < b.wallUs; });
    result = repeats[repeats.size() / 2];
    result.maxBatchesPerSecond = 1.0e6 / repeats.front().wallUs;
    result.minBatchesPerSecond = 1.0e6 / repeats.back().wallUs;
    run.runGated(result);
    return result;
}

std::string limitOf(const CaseResult& r) {
    const double hostCeiling = 1.0e6 / r.submitMeanUs;
    const double measured = 1.0e6 / r.wallUs;
    if (!r.gatedGpuUs.has_value()) return measured > 0.85 * hostCeiling ? "host" : "?";
    const double gpuCeiling = 1.0e6 / r.gatedGpuUs.value();
    const double lower = std::min(hostCeiling, gpuCeiling);
    if (measured < 0.8 * lower) return "neither";
    return hostCeiling <= gpuCeiling ? "host" : "gpu";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options opts = parseOptions(argc, argv);
        ScopedGpu scopedGpu(0);
        cudaDeviceProp prop{};
        checkCuda(cudaGetDeviceProperties(&prop, 0), "device properties");
        std::printf("GPU 0: %s, %d SMs; queue depth %u; nvtx %s\n",
                    prop.name,
                    prop.multiProcessorCount,
                    opts.queueDepth,
                    THOR_SMALL_NETWORK_NVTX ? "on" : "off");

        if (opts.floor) {
            const FloorResult f = measureFloor();
            std::printf("floor: empty kernel host %.2f us, GPU %.2f us back to back%s; cross-stream hop (2 kernels, 2 "
                        "dependencies) host %.2f us, GPU %.2f us%s; so one dependency costs the GPU about %.2f us\n",
                        f.hostLaunchUs,
                        f.gpuLaunchUs,
                        f.gpuLaunchValid ? "" : " (gate opened early: not a GPU number)",
                        f.hostHopUs,
                        f.gpuHopUs,
                        f.gpuHopValid ? "" : " (gate opened early: not a GPU number)",
                        std::max(0.0, (f.gpuHopUs - 2.0 * f.gpuLaunchUs) / 2.0));
        }

        std::printf("\n%-5s %-4s %-7s %6s %3s | %9s %9s %9s %8s | %9s %10s | %9s %10s | %-7s %s\n",
                    "opt", "in", "hidden", "batch", "TL", "submit_us", "p50_us", "p90_us", "wait_us", "wall_us",
                    "batches/s", "gpu_us", "gpu_bat/s", "limit", "note");
        std::vector<CaseResult> results;
        for (const std::string& optimizer : opts.optimizers) {
            for (const std::string& inputs : opts.inputs) {
                for (uint32_t hidden : opts.hidden) {
                    for (uint32_t batch : opts.batches) {
                        const CaseConfig config{optimizer, inputs, hidden, opts.width, batch};
                        CaseResult r;
                        try {
                            r = runCase(opts, config);
                        } catch (const std::exception& e) {
                            std::printf("%s: failed: %s\n", caseName(config).c_str(), e.what());
                            continue;
                        }
                        const std::string hiddenText = std::to_string(hidden) + "x" + std::to_string(opts.width);
                        std::printf("%-5s %-4s %-7s %6u %3u | %9.2f %9.2f %9.2f %8.2f | %9.2f %10.0f | ",
                                    optimizer.c_str(),
                                    inputs.c_str(),
                                    hiddenText.c_str(),
                                    batch,
                                    r.trainableLayers,
                                    r.submitMeanUs,
                                    r.submitP50Us,
                                    r.submitP90Us,
                                    r.waitMeanUs,
                                    r.wallUs,
                                    1.0e6 / r.wallUs);
                        if (r.gatedGpuUs.has_value())
                            std::printf("%9.2f %10.0f | ", r.gatedGpuUs.value(), 1.0e6 / r.gatedGpuUs.value());
                        else
                            std::printf("%9s %10s | ", "n/a", "n/a");
                        std::printf("%-7s spread %.0f-%.0f %s\n",
                                    limitOf(r).c_str(),
                                    r.minBatchesPerSecond,
                                    r.maxBatchesPerSecond,
                                    r.gatedNote.c_str());
                        std::fflush(stdout);
                        results.push_back(r);
                    }
                }
            }
        }

        if (!opts.csv.empty()) {
            std::ofstream out(opts.csv);
            out << "optimizer,inputs,hidden,width,batch,trainable_layers,queue_depth,pipelined_batches,submit_mean_us,"
                   "submit_p50_us,submit_p90_us,wait_mean_us,wall_us,batches_per_s,min_batches_per_s,max_batches_per_s,"
                   "gated_gpu_us,gated_batches_per_s,"
                   "gated_batches,limit,note\n";
            for (const CaseResult& r : results) {
                out << r.config.optimizer << ',' << r.config.inputs << ',' << r.config.hidden << ',' << r.config.width << ','
                    << r.config.batch << ',' << r.trainableLayers << ',' << opts.queueDepth << ',' << r.pipelinedBatches << ','
                    << r.submitMeanUs << ',' << r.submitP50Us << ',' << r.submitP90Us << ',' << r.waitMeanUs << ','
                    << r.wallUs << ',' << 1.0e6 / r.wallUs << ',' << r.minBatchesPerSecond << ','
                    << r.maxBatchesPerSecond << ',';
                if (r.gatedGpuUs.has_value())
                    out << r.gatedGpuUs.value() << ',' << 1.0e6 / r.gatedGpuUs.value() << ',';
                else
                    out << ",,";
                out << r.gatedBatches << ',' << limitOf(r) << ",\"" << r.gatedNote << "\"\n";
            }
            std::printf("\nwrote %s\n", opts.csv.c_str());
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}

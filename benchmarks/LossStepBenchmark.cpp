// A loss's training step by itself, as a placed network: the GPU's time a batch for the loss, its gradient and its
// reported loss (the shaper's reduction). Item 7 of plans/Thor_Follow_Up_Open_Items_Plan_2026-12-18.md (FP32 loss
// outputs, lossDataType removed, the shaper's reduction fused into the loss stage): this is its before / after
// measurement, so the benchmark uses only what both sides have (no lossDataType: each loss's default).
//
// Network: NetworkInput "predictions" [F] -> a gradient rivet (so the loss's gradient is kept, as in a model) -> the
// loss, against NetworkInput "labels" -> NetworkOutput "loss" (FP32) for the reported shapes. No trainable layers, no
// optimizer: a batch is the loss's forward and its gradient.
//   mse, huber  predictions and labels in --dtypes, values in [-1, 1]
//   bce         predictions (probabilities) in [0.05, 0.95], labels 0 / 1, in --dtypes
//   cce         logits [F classes] in --dtypes, dense one-hot labels in the same dtype (the fused loss)
//   scce        logits [F classes] in --dtypes, labels UINT32 [1] (the fused loss)
// Shapes: batch (one value), per_example (one an example), none (no report: the gradient alone).
//
// No copies (patch 2462): the loss runs at memory speed, so a copy in front of it is a whole operation of its own. The
// inputs' values are written once, before the runs, into the network's own input tensors, and each batch hands the
// inputs a device reference that writes nothing (as a layer before the loss, or a data pipeline gathering into place,
// would have written them); the rivet passes the predictions tensor itself on (GradientRivet::Builder::passThrough).
// Through zip 2461 each batch also copied both inputs into the network's tensors and the rivet copied the predictions:
// three copies of a [B, F] tensor (two for scce): 1.5 of the 2.5 GB that mse FP32 8192^2 none moved. Numbers from 2462 on
// are not comparable with 2449 / 2451 / 2461. Inputs that fit in L2 (1024^2) are read from it every batch, as a
// producer's output just written would be.
//
// train_us: the GPU's time a batch, the host out of it (ConvBlockBenchmark's and SmallNetworkStepBenchmark's gate): a
// gate kernel holds the input streams while the host queues --batches batches (the inputs in place, queue depth 4),
// then the GPU runs them back to back, from the gate's release to the last batch's end. TB/s: the bytes a fused loss step needs
// at the least (predictions and labels read, the gradient written in the predictions' dtype) over train_us. The end is
// timed on the streams the last batch ends on (GatedBatchEnd.h): from patch 2497 on, no longer some 150 us late in about
// half the runs, which showed as 8 us a batch in reported losses at small sizes. The gate keeps the whole GPU at work
// through its hold (SmallNetworkStepBenchmarkKernels.cu): from patch 2520 on, a measurement that lasts past 250 us no
// longer holds, one time in three, a pause of 130 to 600 us (8 to 40 us a batch in such a repeat, and in the median
// where three of five had one). Numbers from before are comparable where no repeat was hit; samples_us shows them.
//
// Options: --losses mse,huber,bce,cce,scce  --dtypes fp32,bf16,fp16 (also fp8_e4m3, fp8_e5m2)  --shapes batch,per_example,none
//          --sizes BxF,... (default 1024x1024,4096x4096,8192x8192)  --batches n (16)  --warmup n (8)  --repeats n (5,
//          median)  --fresh-predictions (each batch writes the predictions first, as the layer before a loss does; train_us
//          then holds that copy, copy_us is it alone)
//          --csv path (samples_us holds every repeat's time in the order they ran; batch_ends_us each repeat's
//          batches' ends in whole microseconds from its gate's end, repeats apart by " | ").

#include "DeepLearning/Api/Data/Batch.h"
#include "DeepLearning/Api/Data/BatchFieldSource.h"
#include "DeepLearning/Api/Data/DeviceBatchReference.h"
#include "DeepLearning/Api/Layers/Loss/BinaryCrossEntropy.h"
#include "DeepLearning/Api/Layers/Loss/CategoricalCrossEntropy.h"
#include "DeepLearning/Api/Layers/Loss/HuberLoss.h"
#include "DeepLearning/Api/Layers/Loss/MeanSquaredError.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Network/StampedNetwork.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "GatedBatchEnd.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/Stream.h"
#include "test/DeepLearning/Api/Helpers/GradientRivet.h"

#include "cuda_bf16.h"
#include "cuda_fp16.h"
#include "cuda_fp8.h"
#include "cuda_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// The gate kernel of SmallNetworkStepBenchmarkKernels.cu (linked into this target too).
cudaError_t launchSmallNetworkGateKernel(cudaStream_t stream, uint64_t holdNs);

namespace {

namespace Impl = ThorImplementation;
using Impl::DataType;

constexpr uint32_t kQueueDepth = 4;

void checkCuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

std::vector<std::string> splitList(const std::string& text) {
    std::vector<std::string> out;
    std::stringstream in(text);
    std::string item;
    while (std::getline(in, item, ','))
        if (!item.empty())
            out.push_back(item);
    return out;
}

struct Size {
    uint64_t batch;
    uint64_t features;
};

struct Options {
    std::vector<std::string> losses{"mse", "huber", "bce", "cce", "scce"};
    std::vector<std::string> dtypes{"fp32", "bf16", "fp16"};
    std::vector<std::string> shapes{"batch", "per_example", "none"};
    std::vector<Size> sizes{{1024, 1024}, {4096, 4096}, {8192, 8192}};
    uint32_t batches = 16;
    uint32_t warmup = 8;
    uint32_t repeats = 5;
    bool freshPredictions = false;
    std::string csv;
};

Options parseOptions(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc)
                throw std::invalid_argument(arg + " needs a value");
            return argv[++i];
        };
        if (arg == "--losses") {
            o.losses = splitList(value());
        } else if (arg == "--dtypes") {
            o.dtypes = splitList(value());
        } else if (arg == "--shapes") {
            o.shapes = splitList(value());
        } else if (arg == "--sizes") {
            o.sizes.clear();
            for (const std::string& s : splitList(value())) {
                const size_t x = s.find('x');
                if (x == std::string::npos)
                    throw std::invalid_argument("--sizes takes BxF items");
                o.sizes.push_back({std::stoull(s.substr(0, x)), std::stoull(s.substr(x + 1))});
            }
        } else if (arg == "--batches") {
            o.batches = static_cast<uint32_t>(std::stoul(value()));
        } else if (arg == "--warmup") {
            o.warmup = static_cast<uint32_t>(std::stoul(value()));
        } else if (arg == "--repeats") {
            o.repeats = static_cast<uint32_t>(std::stoul(value()));
        } else if (arg == "--fresh-predictions") {
            o.freshPredictions = true;
        } else if (arg == "--csv") {
            o.csv = value();
        } else {
            std::fprintf(stderr,
                         "usage: %s [--losses mse,huber,bce,cce,scce] [--dtypes fp32,bf16,fp16,fp8_e4m3,fp8_e5m2] [--shapes batch,per_example,none]"
                         " [--sizes BxF,...] [--batches N] [--warmup N] [--repeats N] [--fresh-predictions] [--csv path]\n",
                         argv[0]);
            throw std::invalid_argument("unknown option " + arg);
        }
    }
    if (o.batches == 0 || o.repeats == 0)
        throw std::invalid_argument("--batches and --repeats must be positive");
    return o;
}

DataType dtypeOf(const std::string& name) {
    if (name == "fp32") return DataType::FP32;
    if (name == "bf16") return DataType::BF16;
    if (name == "fp16") return DataType::FP16;
    if (name == "fp8_e4m3") return DataType::FP8_E4M3;
    if (name == "fp8_e5m2") return DataType::FP8_E5M2;
    throw std::invalid_argument("unknown dtype " + name);
}

uint64_t bytesOf(DataType dtype) {
    switch (dtype) {
        case DataType::FP32:
        case DataType::UINT32:
            return 4;
        case DataType::BF16:
        case DataType::FP16:
            return 2;
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
            return 1;
        default:
            throw std::invalid_argument("unexpected dtype");
    }
}

// A device tensor [batch, features] (or [batch, 1]) of `dtype`, the value of element i from `value`.
Impl::Tensor deviceTensor(DataType dtype, const std::vector<uint64_t>& dims, const std::function<float(uint64_t)>& value) {
    Impl::Tensor host(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU), Impl::TensorDescriptor(dtype, dims));
    const uint64_t n = host.getTotalNumElements();
    if (dtype == DataType::FP32) {
        float* p = host.getMemPtr<float>();
        for (uint64_t i = 0; i < n; ++i) p[i] = value(i);
    } else if (dtype == DataType::BF16) {
        __nv_bfloat16* p = host.getMemPtr<__nv_bfloat16>();
        for (uint64_t i = 0; i < n; ++i) p[i] = __float2bfloat16(value(i));
    } else if (dtype == DataType::FP16) {
        __half* p = host.getMemPtr<__half>();
        for (uint64_t i = 0; i < n; ++i) p[i] = __float2half(value(i));
    } else if (dtype == DataType::FP8_E4M3) {
        __nv_fp8_e4m3* p = host.getMemPtr<__nv_fp8_e4m3>();
        for (uint64_t i = 0; i < n; ++i) p[i] = __nv_fp8_e4m3(value(i));
    } else if (dtype == DataType::FP8_E5M2) {
        __nv_fp8_e5m2* p = host.getMemPtr<__nv_fp8_e5m2>();
        for (uint64_t i = 0; i < n; ++i) p[i] = __nv_fp8_e5m2(value(i));
    } else if (dtype == DataType::UINT32) {
        uint32_t* p = host.getMemPtr<uint32_t>();
        for (uint64_t i = 0; i < n; ++i) p[i] = static_cast<uint32_t>(value(i));
    } else {
        throw std::invalid_argument("unexpected dtype");
    }
    Impl::Tensor device(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::GPU, 0), host.getDescriptor());
    Stream stream(0);
    device.copyFromAsync(host, stream);
    stream.synchronize();
    return device;
}

float smooth(uint64_t i, float salt) { return std::sin(0.37f * static_cast<float>(i % 100003) + salt); }

// An input whose values are already in the network's own input tensor: its materialization writes nothing. The values
// are put there once (Runner), so every batch reads them where a producer would have written them.
class InPlaceInputMaterializer final : public Thor::DeviceBatchMaterializer {
   public:
    explicit InPlaceInputMaterializer(Impl::Tensor destination) : destination(std::move(destination)) {}

    Impl::TensorDescriptor getOutputDescriptor() const override { return destination.getDescriptor(); }
    Impl::TensorPlacement getOutputPlacement() const override { return destination.getPlacement(); }

    void enqueueMaterialization(Impl::Tensor& to, Stream& stream) const override {
        (void)stream;
        if (to != destination)
            throw std::logic_error("InPlaceInputMaterializer: the values were placed in another input tensor");
    }

   private:
    Impl::Tensor destination;
};

// The same, and each batch writes the values into it first, from a copy of its own, on the input's stream: as a layer in front
// of the loss writes its predictions just before the loss reads them (as far as they fit, from the L2).
class FreshInputMaterializer final : public Thor::DeviceBatchMaterializer {
   public:
    FreshInputMaterializer(Impl::Tensor destination, Impl::Tensor source) : destination(std::move(destination)), source(std::move(source)) {}

    Impl::TensorDescriptor getOutputDescriptor() const override { return destination.getDescriptor(); }
    Impl::TensorPlacement getOutputPlacement() const override { return destination.getPlacement(); }

    void enqueueMaterialization(Impl::Tensor& to, Stream& stream) const override {
        if (to != destination)
            throw std::logic_error("FreshInputMaterializer: the values were placed in another input tensor");
        to.copyFromAsync(source, stream);
    }

   private:
    Impl::Tensor destination;
    Impl::Tensor source;
};

// A placed network driven as the native queued runner drives it, and its GPU time a batch behind a gate
// (ConvBlockBenchmark's Runner). Each input's values are copied once into its NetworkInput's tensor; batches hand it an
// InPlaceInputMaterializer reference, so no batch copies an input.
class Runner {
   public:
    // `fresh`: the inputs each batch writes anew (FreshInputMaterializer); the others are copied in once.
    Runner(std::shared_ptr<Thor::PlacedNetwork> placed, const std::map<std::string, Impl::Tensor>& values, const std::set<std::string>& fresh = {})
        : placed(std::move(placed)) {
        const Impl::TensorPlacement gpu(Impl::TensorPlacement::MemDevices::GPU, 0);
        this->placed->preallocateOutputSlots(kQueueDepth);
        std::map<std::string, Thor::BatchFieldSourceDescription> sources;
        for (const auto& [name, tensor] : values) {
            (void)tensor;
            sources.emplace(name, Thor::BatchFieldSourceDescription::deviceReference(gpu));
        }
        this->placed->configureBatchInputSources(sources);
        this->placed->preallocateInputSlots(kQueueDepth);
        this->placed->synchronize();
        Impl::StampedNetwork& stamp = this->placed->getStampedNetwork(0);
        Stream setup(0);
        for (const auto& [name, tensor] : values) {
            const std::shared_ptr<Impl::NetworkInput> input = stamp.getNamedInput(name);
            if (input == nullptr || !input->isDeviceReferenceLoad() || !input->getFeatureOutput().has_value())
                throw std::runtime_error("input '" + name + "' is not a device-reference NetworkInput");
            Impl::Tensor destination = input->getFeatureOutput().value();
            if (destination.getDescriptor() != tensor.getDescriptor())
                throw std::runtime_error("input '" + name + "' has another descriptor than its values");
            destination.copyFromAsync(tensor, setup);
            std::shared_ptr<Thor::DeviceBatchMaterializer> materializer;
            if (fresh.count(name) != 0) {
                materializer = std::make_shared<FreshInputMaterializer>(destination, tensor);
                freshCopies.emplace_back(destination, tensor);
            } else {
                materializer = std::make_shared<InPlaceInputMaterializer>(destination);
            }
            references.emplace(name, Thor::DeviceBatchReference(materializer, static_cast<uint32_t>(destination.getDimensions().front())));
        }
        setup.synchronize();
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

    // The fresh inputs' copies alone, as a batch makes them, behind a gate on a stream of their own: microseconds a batch, the
    // median of `repeats`. Zero where there are none. A batch's time less this is its loss step's.
    double freshCopiesUs(uint32_t batches, uint32_t repeats) {
        if (freshCopies.empty()) return 0.0;
        drain();
        std::vector<double> samples;
        for (uint32_t r = 0; r < repeats; ++r) {
            Stream stream(0);
            Event start(0, /*enableTiming=*/true), end(0, /*enableTiming=*/true);
            checkCuda(launchSmallNetworkGateKernel(stream, static_cast<uint64_t>((20000.0 + 400.0 * batches) * 1000.0)), "gate");
            start.record(stream);
            for (uint32_t i = 0; i < batches; ++i)
                for (auto& [destination, source] : freshCopies) destination.copyFromAsync(source, stream);
            const bool held = cudaEventQuery(static_cast<cudaEvent_t>(start)) == cudaErrorNotReady;
            end.record(stream);
            const float ms = end.synchronizeAndReportElapsedTimeInMilliseconds(start);
            if (held) samples.push_back(1000.0 * ms / batches);
        }
        return samples.empty() ? 0.0 : median(samples);
    }

    // Of the last gated run that returned a time: microseconds from the gate's end event to each batch's end.
    std::vector<double> lastBatchEndsUs;

    std::optional<double> gated(uint32_t batches) {
        double holdUs = 20000.0 + 400.0 * batches;
        for (int attempt = 0; attempt < 4; ++attempt) {
            drain();
            Impl::StampedNetwork& stamp = placed->getStampedNetwork(0);
            std::vector<std::shared_ptr<Impl::NetworkInput>> networkInputs = stamp.getInputs();
            if (networkInputs.empty())
                throw std::runtime_error("the stamp has no inputs");
            Stream gateStream(0);
            Event start(0, /*enableTiming=*/true);
            checkCuda(launchSmallNetworkGateKernel(gateStream, static_cast<uint64_t>(holdUs * 1000.0)), "gate");
            start.record(gateStream);
            for (const std::shared_ptr<Impl::NetworkInput>& input : networkInputs) input->getStream().waitEvent(start);
            // Each batch's end too: a timed event behind it on the first input's stream, where its processing's finish is
            // recorded (GatedBatchEnd.h). A measurement that takes longer than the others shows where in it the time went.
            std::vector<Event> batchEnds;
            for (uint32_t i = 0; i < batches; ++i) {
                submit(static_cast<uint32_t>(next % kQueueDepth));
                batchEnds.emplace_back(0, /*enableTiming=*/true);
                batchEnds.back().record(networkInputs.front()->getStream());
            }
            const bool gateStillHeld = cudaEventQuery(static_cast<cudaEvent_t>(start)) == cudaErrorNotReady;
            // The last batch's end: its processing and its outputs, on their own streams (GatedBatchEnd.h).
            std::vector<Event> ends = GatedBatchEnd::record(stamp);
            const float ms = GatedBatchEnd::elapsedToLast(start, ends);
            drain();
            if (gateStillHeld) {
                lastBatchEndsUs.clear();
                for (Event& end : batchEnds) lastBatchEndsUs.push_back(1000.0 * end.synchronizeAndReportElapsedTimeInMilliseconds(start));
                return 1000.0 * ms / batches;
            }
            holdUs = std::min(holdUs * 4.0, 4.0e6);
            batches = std::max<uint32_t>(4, batches / 2);
        }
        return std::nullopt;
    }

   private:
    void submit(uint32_t slot) {
        ::Batch batch;
        for (const auto& [name, reference] : references) batch.insert(name, reference);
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
    std::map<std::string, Thor::DeviceBatchReference> references;
    std::vector<std::pair<Impl::Tensor, Impl::Tensor>> freshCopies;  // destination, source
    std::vector<Event> processingFinished;
    std::vector<std::map<std::string, Event>> outputReady;
    std::vector<bool> busy;
    uint64_t next = 0;
};

struct CaseConfig {
    std::string loss;
    std::string dtype;
    std::string shape;
    Size size;
};

// Sets the builder's reported shape.
template <typename Builder>
void setShape(Builder& builder, const std::string& shape) {
    if (shape == "batch")
        builder.reportsBatchLoss();
    else if (shape == "per_example")
        builder.reportsPerExampleLoss();
    else if (shape == "none")
        builder.reportsNoLoss();
    else
        throw std::invalid_argument("unknown shape " + shape);
}

struct CaseResult {
    std::optional<double> trainUs;
    std::vector<double> samplesUs;  // each repeat's, in the order they ran; trainUs is their median
    std::vector<std::vector<double>> batchEndsUs;  // each repeat's batches' ends, from its gate's end
    double copyUs = 0.0;  // --fresh-predictions: the predictions' copy a batch, which train_us holds (Runner::freshCopiesUs)
    double minBytes = 0.0;
    std::string error;
};

CaseResult runCase(const Options& opts, const CaseConfig& c) {
    CaseResult result;
    // A plan's audit (THOR_EXPRESSION_PLAN_AUDIT) names the case each of its notes is of.
    setenv("THOR_CURRENT_TEST", (c.loss + " " + c.dtype + " " + c.shape + " " + std::to_string(c.size.batch) + "x" + std::to_string(c.size.features)).c_str(), 1);
    const DataType dtype = dtypeOf(c.dtype);
    const bool sparse = c.loss == "scce";
    const DataType labelsDType = sparse ? DataType::UINT32 : dtype;
    const std::vector<uint64_t> labelDims = sparse ? std::vector<uint64_t>{1} : std::vector<uint64_t>{c.size.features};
    const uint64_t elements = c.size.batch * c.size.features;
    result.minBytes = static_cast<double>(elements * bytesOf(dtype) * 2 + c.size.batch * labelDims[0] * bytesOf(labelsDType));

    Thor::Network network("loss_step_benchmark");
    const Thor::Tensor predictionsIn = Thor::NetworkInput::Builder()
                                           .network(network)
                                           .name("predictions")
                                           .dimensions({c.size.features})
                                           .dataType(dtype)
                                           .build()
                                           .getFeatureOutput()
                                           .value();
    const Thor::Tensor labels =
        Thor::NetworkInput::Builder().network(network).name("labels").dimensions(labelDims).dataType(labelsDType).build().getFeatureOutput().value();
    const Thor::Tensor predictions = Thor::GradientRivet::Builder().network(network).tensor(predictionsIn).passThrough().build().getFeatureOutput().value();

    std::optional<Thor::Tensor> reported;
    if (c.loss == "mse") {
        Thor::MSE::Builder b;
        b.network(network).predictions(predictions).labels(labels);
        setShape(b, c.shape);
        Thor::MSE loss = b.build();
        if (c.shape != "none") reported = loss.getLoss();
    } else if (c.loss == "huber") {
        Thor::HuberLoss::Builder b;
        b.network(network).predictions(predictions).labels(labels);
        setShape(b, c.shape);
        Thor::HuberLoss loss = b.build();
        if (c.shape != "none") reported = loss.getLoss();
    } else if (c.loss == "bce") {
        Thor::BinaryCrossEntropy::Builder b;
        b.network(network).predictions(predictions).labels(labels);
        setShape(b, c.shape);
        Thor::BinaryCrossEntropy loss = b.build();
        if (c.shape != "none") reported = loss.getLoss();
    } else if (c.loss == "cce") {
        Thor::CategoricalCrossEntropy::Builder b;
        b.network(network).predictions(predictions).labels(labels);
        setShape(b, c.shape);
        Thor::CategoricalCrossEntropy loss = b.build();
        if (c.shape != "none") reported = loss.getLoss();
    } else if (c.loss == "scce") {
        Thor::SparseCategoricalCrossEntropy::Builder b;
        b.network(network).predictions(predictions).labels(labels).numClasses(static_cast<uint32_t>(c.size.features));
        setShape(b, c.shape);
        Thor::SparseCategoricalCrossEntropy loss = b.build();
        if (c.shape != "none") reported = loss.getLoss();
    } else {
        throw std::invalid_argument("unknown loss " + c.loss);
    }
    if (reported.has_value())
        Thor::NetworkOutput::Builder().network(network).name("loss").inputTensor(reported.value()).dataType(DataType::FP32).build();

    std::shared_ptr<Thor::PlacedNetwork> placed =
        network.place(static_cast<uint32_t>(c.size.batch), /*inferenceOnly=*/false, std::vector<int32_t>{0}, /*forcedNumStampsPerGpu=*/1);

    const uint64_t f = c.size.features;
    std::map<std::string, Impl::Tensor> inputs;
    if (c.loss == "mse" || c.loss == "huber") {
        inputs.emplace("predictions", deviceTensor(dtype, {c.size.batch, f}, [](uint64_t i) { return smooth(i, 0.1f); }));
        inputs.emplace("labels", deviceTensor(dtype, {c.size.batch, f}, [](uint64_t i) { return smooth(i, 1.7f); }));
    } else if (c.loss == "bce") {
        inputs.emplace("predictions", deviceTensor(dtype, {c.size.batch, f}, [](uint64_t i) { return 0.5f + 0.45f * smooth(i, 0.1f); }));
        inputs.emplace("labels", deviceTensor(dtype, {c.size.batch, f}, [](uint64_t i) { return smooth(i, 1.7f) > 0.0f ? 1.0f : 0.0f; }));
    } else if (c.loss == "cce") {
        inputs.emplace("predictions", deviceTensor(dtype, {c.size.batch, f}, [](uint64_t i) { return 4.0f * smooth(i, 0.1f); }));
        inputs.emplace("labels", deviceTensor(dtype, {c.size.batch, f}, [f](uint64_t i) { return (i % f) == ((i / f) * 7919) % f ? 1.0f : 0.0f; }));
    } else {
        inputs.emplace("predictions", deviceTensor(dtype, {c.size.batch, f}, [](uint64_t i) { return 4.0f * smooth(i, 0.1f); }));
        inputs.emplace("labels", deviceTensor(DataType::UINT32, {c.size.batch, 1}, [f](uint64_t i) { return static_cast<float>((i * 7919) % f); }));
    }

    Runner runner(placed, inputs, opts.freshPredictions ? std::set<std::string>{"predictions"} : std::set<std::string>{});
    runner.warm(opts.warmup);
    std::vector<double> samples;
    for (uint32_t r = 0; r < opts.repeats; ++r) {
        const std::optional<double> us = runner.gated(opts.batches);
        if (us.has_value()) {
            samples.push_back(us.value());
            result.batchEndsUs.push_back(runner.lastBatchEndsUs);
        }
    }
    if (samples.empty())
        result.error = "the gate opened early every time";
    else
        result.trainUs = median(samples);
    result.samplesUs = samples;
    result.copyUs = runner.freshCopiesUs(opts.batches, opts.repeats);
    return result;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options opts = parseOptions(argc, argv);
        std::ofstream csv;
        if (!opts.csv.empty()) {
            csv.open(opts.csv);
            csv << "loss,dtype,shape,batch,features,train_us,min_TBps,error,samples_us,batch_ends_us,copy_us\n";
        }
        std::printf("%-6s %-5s %-12s %7s %7s %10s %8s\n", "loss", "dtype", "shape", "batch", "feat", "train_us", "TB/s");
        for (const Size& size : opts.sizes) {
            for (const std::string& loss : opts.losses) {
                for (const std::string& dtype : opts.dtypes) {
                    for (const std::string& shape : opts.shapes) {
                        const CaseConfig config{loss, dtype, shape, size};
                        CaseResult r;
                        try {
                            r = runCase(opts, config);
                        } catch (const std::exception& e) {
                            r.error = e.what();
                        }
                        if (r.trainUs.has_value()) {
                            const double tbps = r.minBytes / (r.trainUs.value() * 1.0e6);
                            std::printf("%-6s %-5s %-12s %7llu %7llu %10.2f %8.3f\n", loss.c_str(), dtype.c_str(), shape.c_str(),
                                        static_cast<unsigned long long>(size.batch), static_cast<unsigned long long>(size.features),
                                        r.trainUs.value(), tbps);
                        } else {
                            std::printf("%-6s %-5s %-12s %7llu %7llu %10s %8s  %s\n", loss.c_str(), dtype.c_str(), shape.c_str(),
                                        static_cast<unsigned long long>(size.batch), static_cast<unsigned long long>(size.features), "-",
                                        "-", r.error.c_str());
                        }
                        std::fflush(stdout);
                        if (csv.is_open()) {
                            csv << loss << ',' << dtype << ',' << shape << ',' << size.batch << ',' << size.features << ',';
                            if (r.trainUs.has_value())
                                csv << r.trainUs.value() << ',' << r.minBytes / (r.trainUs.value() * 1.0e6);
                            else
                                csv << ',';
                            csv << ",\"" << r.error << "\",\"";
                            for (size_t i = 0; i < r.samplesUs.size(); ++i) csv << (i == 0 ? "" : " ") << r.samplesUs[i];
                            csv << "\",\"";
                            for (size_t i = 0; i < r.batchEndsUs.size(); ++i) {
                                csv << (i == 0 ? "" : " | ");
                                for (size_t b = 0; b < r.batchEndsUs[i].size(); ++b) csv << (b == 0 ? "" : " ") << std::lround(r.batchEndsUs[i][b]);
                            }
                            csv << "\"," << r.copyUs << "\n";
                        }
                    }
                }
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}

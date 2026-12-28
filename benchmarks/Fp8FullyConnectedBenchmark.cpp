// Two FullyConnected layers as production stamps them, FP32, TF32 and BF16 against block-scaled FP8 (Blackwell's
// 32-element UE8M0 blocks; compute capability 10 or later). features -> FC1 (bias, ReLU) -> h -> FC2 (bias) -> MSE,
// SGD. All BF16 storage, except:
//
//   fp32        the whole network FP32 (inputs, weights, activations, gradients), both layers' GEMMs strict FP32
//               (CublasMatrixMultiply::setStrictFp32, set while the network is built and placed)
//   tf32        as fp32, both layers' GEMMs TF32 (Thor's default for FP32; asked for explicitly here too:
//               FullyConnected::Builder::computeDataType(TF32))
//
// In the BF16 variants FC1 is BF16 except in fp8_all; FC2 is the layer under test:
//
//   bf16        FC2's three GEMMs in BF16
//   fp8_self    FC2's three GEMMs FP8 (FullyConnected::Builder::fp8BlockScaling), FC2 quantizing h itself
//               (THOR_FP8_INPUT_COPIES=0)
//   fp8_copies  as fp8_self, with FC1 storing h's FP8 copies beside h and FC2 reading them
//               (CustomLayer::shareFp8BlockCopiesBeforeCompile)
//   fp8_fwd     FP8 forward, BF16 backward (input and weight gradients), with the copies
//   fp8_all     FC1 and FC2 both all FP8: FC1 quantizes the network's input itself, and stores h's copies for FC2
//
// Tensor-scaled FP16 (FullyConnected::Builder::fp16TensorScaling, Fp16TensorScale.h): the whole network FP32, as in fp32
// and tf32, the GEMMs the recipe names on FP16 copies of their FP32 operands, each copy under one power-of-2 scale:
//
//   fp16_self   both layers' three GEMMs, every plan storing the copies its own GEMMs read (THOR_FP8_INPUT_COPIES=0,
//               THOR_FP8_WEIGHT_COPIES=0)
//   fp16_all    as fp16_self with the copies shared: FC1 stores h's copy for FC2, each layer's weights are stored once a
//               step
//   fp16_fwd    both forwards on FP16 copies, both backwards on the FP32 tensors (TF32)
//
// These are the rows to hold against tf32 (the same accuracy, on the FP32 tensors themselves) and bf16 (the same
// speed of GEMM, 8 bits): tf32/x is the tf32 row's plans_ms over this row's.
//
// --attention instead times a self-attention layer's forward and backward plans with its four projections in BF16, with
// an FP8 forward, and all FP8 (Attention::Builder::fp8BlockScaling); --attention-shapes batch,sequence,features,heads[;...]
// (default 32,256,1024,16;32,256,2048,32;8,1024,2048,32). The layer is the second of two attention layers, so its backward
// has the three input-gradient GEMMs, and has no biases (the layer's default); --attention-first measures it reading the
// network's input (no input gradients), --attention-bias gives its projections biases. --plans prints each plan's stages.
// --attention --inference instead times an inference-only self-attention layer's forward plan at each --attention-shapes
// entry: BF16 projections, FP8 projections with the weights quantized every batch, and with them quantized once.
// --attention-core instead times cuDNN's scaled dot-product attention alone, forward, at each --attention-shapes entry:
// BF16 against FP8 E4M3 with one scale per tensor (what an FP8 attention layer would call at inference), and prints how
// far the FP8 output is from the BF16 one on the same values, with the scores stored at scale 256 and at scale 1.
// --inference instead times an inference-only FullyConnected's forward plan (each --shapes entry's in and out; rows from
// --inference-rows, default 16,64,256,1024,8192): BF16, FP8 with the weights quantized every batch, and FP8 with the
// weights quantized once (CustomLayer::quantizeFp8WeightsOnceBeforeCompile).
// --train N instead trains N steps on a teacher's labels (--train-shape, default 1024,256,512,64; --lr 0.001,
// --momentum 0.9) and prints the loss along the way for fp32, tf32, bf16, fp8_fc1 (only FC1 in FP8), fp8_copies (only FC2
// in FP8), fp8_fwd_all (both layers' forwards FP8, BF16 backwards), fp8_all, fp16_fwd and fp16_all (both layers, as
// above). The fp32, tf32 and fp16 networks train on the
// same values as the others (the features and labels are BF16 values, held in FP32). The loss is summed over a row's outputs, so the stable learning rate falls as the layers widen. Then the
// trained weights' mean loss over the pool, by the variant's own forward and by an all-BF16 forward of the same
// weights (an FP8 forward's loss carries its quantization error whatever the weights learned). --seeds N repeats the
// training from N initializations and prints those two lines for each. --bias-limit L starts the biases uniform in
// [-L, L] instead of by FullyConnected's default initializer; the first network's initial parameter rms is printed.
//
// step_ms is the whole submitted batch: it includes the upload of the batch's features and labels from the host (twice
// the bytes in fp32 and tf32). plans_ms is the four plans' sum, the layers' own work. A layer that quantizes its weights
// once a step (CustomLayer::quantizeFp8WeightsOnceBeforeCompile) runs that plan before its forward: its time is counted
// in the layer's forward, and its stores in the forward's (the plans list names it `w`). bf16/x is the bf16 row's plans_ms
// over this row's: above 1, this variant's layers are faster than BF16's.
//
// Per row: three training steps first (kernel selection, warm-up); then the layers' own plans
// (CustomLayer::stampedPlansForDiagnostics), each timed as `--runs` back-to-back runs on its stamping stream between two
// events, the median of `--samples` samples, per run; and the whole training step (submitBatch to done), the median of
// `--samples` steps. Running FC2's backward plan applies its SGD update; the weights drift, the times do not care.
//
// With --plans, each row is followed by the stages of the four plans and the dtype of FC2's weight-gradient buffer.
//
//   thor_fp8_fc_benchmark [--shapes rows,in,hidden,out[;...]] [--runs N] [--samples N] [--csv path] [--plans]

#include "DeepLearning/Api/Initializers/UniformRandom.h"
#include "DeepLearning/Api/Layers/Activations/Relu.h"
#include "DeepLearning/Api/Layers/Learning/Attention.h"
#include "DeepLearning/Api/Layers/Learning/FullyConnected.h"
#include "DeepLearning/Api/Layers/Loss/MeanSquaredError.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Network/StampedNetwork.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Parameter/Parameterizable.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/TensorOperations/GpuAttention/CudnnAttention.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasMatrixMultiply.h"

#include "cuda_bf16.h"
#include "cuda_runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace Impl = ThorImplementation;

namespace {

struct Shape {
    uint64_t rows, in, hidden, out;
};

enum class Variant { Fp32, Tf32, Bf16, Fp8Self, Fp8Copies, Fp8Forward, Fp8All, Fp8ForwardAll, Fp8First, Fp16Self, Fp16All, Fp16Forward };

// GEMMs on tensor-scaled FP16 copies of FP32 tensors (FullyConnected::Builder::fp16TensorScaling).
bool isFp16Scaled(Variant v) { return v == Variant::Fp16Self || v == Variant::Fp16All || v == Variant::Fp16Forward; }

bool isFp32Storage(Variant v) { return v == Variant::Fp32 || v == Variant::Tf32 || isFp16Scaled(v); }

const char* variantName(Variant v) {
    switch (v) {
        case Variant::Fp32:
            return "fp32";
        case Variant::Tf32:
            return "tf32";
        case Variant::Bf16:
            return "bf16";
        case Variant::Fp8Self:
            return "fp8_self";
        case Variant::Fp8Copies:
            return "fp8_copies";
        case Variant::Fp8Forward:
            return "fp8_fwd";
        case Variant::Fp8All:
            return "fp8_all";
        case Variant::Fp8ForwardAll:
            return "fp8_fwd_all";
        case Variant::Fp8First:
            return "fp8_fc1";
        case Variant::Fp16Self:
            return "fp16_self";
        case Variant::Fp16All:
            return "fp16_all";
        case Variant::Fp16Forward:
            return "fp16_fwd";
    }
    return "?";
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : (v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]));
}

Impl::Tensor hostBf16(uint64_t rows, uint64_t columns, uint64_t salt, float scale) {
    Impl::Tensor host(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU),
                      Impl::TensorDescriptor(Impl::DataType::BF16, {rows, columns}));
    __nv_bfloat16* p = host.getMemPtr<__nv_bfloat16>();
    for (uint64_t i = 0; i < rows * columns; ++i)
        p[i] = __float2bfloat16(scale * std::sin(0.37f * static_cast<float>(i % 100003) + 1.3f * static_cast<float>(salt)));
    return host;
}

// A host BF16 tensor's values in FP32 (exact): the same batch for an FP32 network.
Impl::Tensor toHostFp32(const Impl::Tensor& bf16) {
    Impl::Tensor host(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU),
                      Impl::TensorDescriptor(Impl::DataType::FP32, bf16.getDimensions()));
    const __nv_bfloat16* from = bf16.getMemPtr<__nv_bfloat16>();
    float* to = host.getMemPtr<float>();
    for (uint64_t i = 0; i < bf16.getTotalNumElements(); ++i) {
        const float value = __bfloat162float(from[i]);
        to[i] = value;
    }
    return host;
}

// The batch as `variant` reads it: FP32 for fp32 and tf32, the BF16 tensors as they are otherwise.
std::map<std::string, Impl::Tensor> batchFor(Variant variant, const std::map<std::string, Impl::Tensor>& bf16) {
    if (!isFp32Storage(variant))
        return bf16;
    std::map<std::string, Impl::Tensor> fp32;
    for (const auto& [name, tensor] : bf16) fp32.emplace(name, toHostFp32(tensor));
    return fp32;
}

// A plan's time per run, us: `runs` back-to-back runs between two events on its stamping stream, median of `samples`.
double timePlan(const std::shared_ptr<Impl::StampedExecutionPlan>& plan,
                const std::unordered_map<std::string, float>& scalars,
                int runs,
                int samples) {
    if (plan == nullptr)
        return std::nan("");
    Stream stream = plan->stampingStream();
    const auto runOnce = [&]() {
        if (scalars.empty())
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

long countStores(const std::shared_ptr<Impl::StampedExecutionPlan>& plan) {
    if (plan == nullptr)
        return -1;
    const std::vector<std::string> kinds = plan->stageKindNames();
    // FP8 block stores, and the stores of tensor-scaled FP16 copies.
    return std::count(kinds.begin(), kinds.end(), std::string("Fp8BlockStore")) +
           std::count(kinds.begin(), kinds.end(), std::string("Fp16TensorStore"));
}

struct Row {
    double fc1Forward = 0, fc1Backward = 0, fc2Forward = 0, fc2Backward = 0, step = 0;
    long fc1Stores = 0, fc2ForwardStores = 0, fc2BackwardStores = 0;
    std::string plans;
};

std::string stagesOf(const char* name, const std::shared_ptr<Impl::StampedExecutionPlan>& plan) {
    std::string text = std::string(name) + "[";
    if (plan != nullptr) {
        bool first = true;
        for (const std::string& kind : plan->stageKindNames()) {
            text += (first ? "" : " ") + kind;
            first = false;
        }
    }
    return text + "]";
}

// The network of one variant, placed: features -> FC1 (bias, ReLU) -> FC2 (bias) -> MSE, BF16 storage, SGD.
struct Built {
    std::shared_ptr<Thor::PlacedNetwork> placed;
    uint64_t fc1Id = 0, fc2Id = 0;
};

// biasLimit: the biases start uniform in [-biasLimit, biasLimit] instead of by the layer's default initializer.
Built build(const Shape& shape,
            Variant variant,
            float learningRate,
            float momentum,
            std::optional<uint64_t> seed,
            std::optional<float> biasLimit = std::nullopt) {
    const Impl::DataType storage = isFp32Storage(variant) ? Impl::DataType::FP32 : Impl::DataType::BF16;
    const Impl::Expression::Fp8MatmulRecipe all{.forward = true, .lhs_gradient = true, .rhs_gradient = true};
    const Impl::Expression::Fp8MatmulRecipe forwardOnly{.forward = true, .lhs_gradient = false, .rhs_gradient = false};
    if (variant == Variant::Fp8Self || variant == Variant::Fp16Self)
        setenv("THOR_FP8_INPUT_COPIES", "0", 1);
    if (variant == Variant::Fp16Self)
        setenv("THOR_FP8_WEIGHT_COPIES", "0", 1);
    // FP32 GEMMs run TF32 unless strict FP32 is set; the switch is read when the network is placed (below), so each
    // variant's network keeps its own mode: strict for fp32, TF32 (the default) for everything else.
    Impl::CublasMatrixMultiply::setStrictFp32(variant == Variant::Fp32);
    Thor::Network network(std::string("fp8_fc_") + variantName(variant));
    if (seed.has_value())
        network.setSeed(seed);
    Thor::NetworkInput features =
        Thor::NetworkInput::Builder().network(network).name("features").dimensions({shape.in}).dataType(storage).build();
    Thor::NetworkInput labels =
        Thor::NetworkInput::Builder().network(network).name("labels").dimensions({shape.out}).dataType(storage).build();
    Thor::FullyConnected::Builder fc1Builder;
    fc1Builder.network(network)
        .featureInput(features.getFeatureOutput().value())
        .numOutputFeatures(shape.hidden)
        .hasBias(true)
        .activation(Thor::Relu::Builder().build());
    if (biasLimit.has_value())
        fc1Builder.biasInitializer(Thor::UniformRandom::Builder().minValue(-biasLimit.value()).maxValue(biasLimit.value()).build());
    if (variant == Variant::Tf32)
        fc1Builder.computeDataType(Impl::DataType::TF32);
    if (variant == Variant::Fp8All || variant == Variant::Fp8First)
        fc1Builder.fp8BlockScaling(all);
    if (variant == Variant::Fp8ForwardAll)
        fc1Builder.fp8BlockScaling(forwardOnly);
    if (variant == Variant::Fp16Self || variant == Variant::Fp16All)
        fc1Builder.fp16TensorScaling(all);
    if (variant == Variant::Fp16Forward)
        fc1Builder.fp16TensorScaling(forwardOnly);
    Thor::FullyConnected fc1 = fc1Builder.build();
    Thor::FullyConnected::Builder fc2Builder;
    fc2Builder.network(network)
        .featureInput(fc1.getFeatureOutput().value())
        .numOutputFeatures(shape.out)
        .hasBias(true)
        .noActivation();
    if (biasLimit.has_value())
        fc2Builder.biasInitializer(Thor::UniformRandom::Builder().minValue(-biasLimit.value()).maxValue(biasLimit.value()).build());
    if (variant == Variant::Tf32)
        fc2Builder.computeDataType(Impl::DataType::TF32);
    if (variant == Variant::Fp8Self || variant == Variant::Fp8Copies || variant == Variant::Fp8All)
        fc2Builder.fp8BlockScaling(all);
    if (variant == Variant::Fp8Forward || variant == Variant::Fp8ForwardAll)
        fc2Builder.fp8BlockScaling(forwardOnly);
    if (variant == Variant::Fp16Self || variant == Variant::Fp16All)
        fc2Builder.fp16TensorScaling(all);
    if (variant == Variant::Fp16Forward)
        fc2Builder.fp16TensorScaling(forwardOnly);
    Thor::FullyConnected fc2 = fc2Builder.build();
    Thor::MSE loss = Thor::MSE::Builder()
                         .network(network)
                         .predictions(fc2.getFeatureOutput().value())
                         .labels(labels.getFeatureOutput().value())
                         .build();
    Thor::NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(Impl::DataType::FP32).build();
    (void)Thor::Sgd::Builder().network(network).initialLearningRate(learningRate).decay(0.0f).momentum(momentum).build();

    Built built;
    built.placed = network.place(static_cast<uint32_t>(shape.rows), false, std::vector<int32_t>{0}, 1);
    built.fc1Id = fc1.getId();
    built.fc2Id = fc2.getId();
    unsetenv("THOR_FP8_INPUT_COPIES");
    unsetenv("THOR_FP8_WEIGHT_COPIES");
    return built;
}

// --train: a student (the network) learns a fixed teacher, labels = tanh(features T1) T2 with a 64-wide hidden layer,
// from a pool of 16 batches visited in turn, each variant from the same seed. The loss (the network's MSE output, the
// mean over the batch) at 1, 2, 5, 10, ... steps and at the last.
// The mean of a batch's "loss" output.
double lossOf(const std::map<std::string, Impl::Tensor>& outputs) {
    const Impl::Tensor device = outputs.at("loss");
    Impl::Tensor host = device.clone(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU));
    Stream stream = Stream::getNextDownloadStream(0);
    host.copyFromAsync(device, stream);
    stream.synchronize();
    double sum = 0.0;
    for (uint64_t i = 0; i < host.getTotalNumElements(); ++i) sum += host.getMemPtr<float>()[i];
    return sum / static_cast<double>(host.getTotalNumElements());
}

// The mean loss of the network's current weights over `batches`, forward only.
double evaluate(const Built& built, const std::vector<std::map<std::string, Impl::Tensor>>& batches) {
    double sum = 0.0;
    for (const std::map<std::string, Impl::Tensor>& batch : batches) {
        std::map<std::string, Impl::Tensor> outputs;
        std::map<std::string, Event> ready;
        const Batch inputs(batch);
        Event done = built.placed->submitBatch(0, inputs, outputs, ready, /*isInferenceOnly=*/true);
        done.synchronize();
        built.placed->synchronize();
        sum += lossOf(outputs);
    }
    return sum / static_cast<double>(batches.size());
}

// The rms of a device tensor's elements (BF16 or FP32).
double rmsOf(const Impl::Tensor& device) {
    Impl::Tensor host = device.clone(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU));
    Stream stream = Stream::getNextDownloadStream(0);
    host.copyFromAsync(device, stream);
    stream.synchronize();
    const uint64_t count = host.getTotalNumElements();
    double sum = 0.0;
    if (host.getDataType() == Impl::DataType::BF16) {
        for (uint64_t i = 0; i < count; ++i) {
            const double v = __bfloat162float(host.getMemPtr<__nv_bfloat16>()[i]);
            sum += v * v;
        }
    } else if (host.getDataType() == Impl::DataType::FP32) {
        for (uint64_t i = 0; i < count; ++i) {
            const double v = host.getMemPtr<float>()[i];
            sum += v * v;
        }
    } else {
        throw std::runtime_error("rmsOf: a BF16 or FP32 tensor expected");
    }
    return count == 0 ? 0.0 : std::sqrt(sum / static_cast<double>(count));
}

// Prints the rms of each parameter of both layers: what the initializers gave them.
void printParameterRms(const Built& built) {
    built.placed->synchronize();
    const std::vector<std::pair<const char*, uint64_t>> layers = {{"fc1", built.fc1Id}, {"fc2", built.fc2Id}};
    std::printf("Initial parameter rms:");
    for (const auto& [layerName, id] : layers) {
        auto layer = std::dynamic_pointer_cast<Impl::Parameterizable>(built.placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(id));
        if (layer == nullptr)
            throw std::runtime_error("a FullyConnected has no parameters to read");
        for (const std::string& name : layer->listParameters())
            std::printf("  %s %s %.4g", layerName, name.c_str(), rmsOf(layer->getParameter(name)->getStorage().value()));
    }
    std::printf("\n");
}

struct Trained {
    std::vector<std::pair<int, double>> losses;  // (step, that batch's training loss)
    double ownForward = 0.0;                      // the trained weights' mean loss over the pool, the variant's own forward
    double bf16Forward = 0.0;                     // the same weights in the all-BF16 network: what the weights learned
};

Trained train(const Shape& shape,
              Variant variant,
              int steps,
              float learningRate,
              float momentum,
              uint64_t seed,
              std::optional<float> biasLimit,
              bool printInitialRms) {
    const uint64_t teacherHidden = 64, pool = 16;
    const auto uniform = [](uint64_t& state) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<float>((state >> 40) & 0xFFFFFF) / 8388608.0f - 1.0f;  // [-1, 1)
    };
    uint64_t state = 0x9E3779B97F4A7C15ULL;
    std::vector<float> t1(shape.in * teacherHidden), t2(teacherHidden * shape.out);
    for (float& v : t1) v = uniform(state) / std::sqrt(static_cast<float>(shape.in));
    for (float& v : t2) v = uniform(state) / std::sqrt(static_cast<float>(teacherHidden));
    std::vector<std::map<std::string, Impl::Tensor>> batches;
    for (uint64_t p = 0; p < pool; ++p) {
        Impl::Tensor x(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU),
                       Impl::TensorDescriptor(Impl::DataType::BF16, {shape.rows, shape.in}));
        Impl::Tensor y(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU),
                       Impl::TensorDescriptor(Impl::DataType::BF16, {shape.rows, shape.out}));
        std::vector<float> row(shape.in), hidden(teacherHidden);
        for (uint64_t r = 0; r < shape.rows; ++r) {
            for (uint64_t i = 0; i < shape.in; ++i) {
                row[i] = __bfloat162float(__float2bfloat16(uniform(state)));
                x.getMemPtr<__nv_bfloat16>()[r * shape.in + i] = __float2bfloat16(row[i]);
            }
            for (uint64_t h = 0; h < teacherHidden; ++h) {
                float sum = 0.0f;
                for (uint64_t i = 0; i < shape.in; ++i) sum += row[i] * t1[i * teacherHidden + h];
                hidden[h] = std::tanh(4.0f * sum);
            }
            for (uint64_t o = 0; o < shape.out; ++o) {
                float sum = 0.0f;
                for (uint64_t h = 0; h < teacherHidden; ++h) sum += hidden[h] * t2[h * shape.out + o];
                y.getMemPtr<__nv_bfloat16>()[r * shape.out + o] = __float2bfloat16(sum);
            }
        }
        batches.push_back(std::map<std::string, Impl::Tensor>{{"features", x}, {"labels", y}});
    }

    std::vector<std::map<std::string, Impl::Tensor>> ownBatches;
    for (const std::map<std::string, Impl::Tensor>& batch : batches) ownBatches.push_back(batchFor(variant, batch));

    const Built built = build(shape, variant, learningRate, momentum, seed, biasLimit);
    if (printInitialRms)
        printParameterRms(built);
    Trained trained;
    int next = 1;
    for (int step = 1; step <= steps; ++step) {
        std::map<std::string, Impl::Tensor> outputs;
        std::map<std::string, Event> ready;
        const Batch inputs(ownBatches[static_cast<size_t>(step - 1) % pool]);
        Event done = built.placed->submitBatch(0, inputs, outputs, ready, /*isInferenceOnly=*/false);
        done.synchronize();
        if (step != next && step != steps)
            continue;
        built.placed->synchronize();
        trained.losses.emplace_back(step, lossOf(outputs));
        if (step == next) {
            const int decade = static_cast<int>(std::pow(10.0, std::floor(std::log10(static_cast<double>(next)) + 1e-9)));
            next = next == decade ? 2 * decade : next == 2 * decade ? 5 * decade : 10 * decade;
        }
    }
    built.placed->synchronize();

    trained.ownForward = evaluate(built, ownBatches);
    trained.bf16Forward = trained.ownForward;
    if (variant != Variant::Bf16) {
        // The trained weights and biases, copied into the all-BF16 network and evaluated there: an FP8 forward's own
        // loss includes its quantization error on every evaluation, whatever the weights learned. FP32 weights are
        // rounded to BF16 by the copy (a conversion on the device).
        const Built reference = build(shape, Variant::Bf16, learningRate, momentum, seed, biasLimit);
        Stream stream(0);
        const std::vector<std::pair<uint64_t, uint64_t>> layers = {{built.fc1Id, reference.fc1Id}, {built.fc2Id, reference.fc2Id}};
        for (const auto& [from, to] : layers) {
            auto source = std::dynamic_pointer_cast<Impl::Parameterizable>(built.placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(from));
            auto destination =
                std::dynamic_pointer_cast<Impl::Parameterizable>(reference.placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(to));
            if (source == nullptr || destination == nullptr)
                throw std::runtime_error("a FullyConnected has no parameters to copy");
            for (const std::string& name : source->listParameters()) {
                Impl::Tensor target = destination->getParameter(name)->getStorage().value();
                target.copyFromAsync(source->getParameter(name)->getStorage().value(), stream);
            }
        }
        stream.synchronize();
        trained.bf16Forward = evaluate(reference, batches);
    }
    return trained;
}

// --inference: one FullyConnected, in -> out, BF16, placed for inference only, at several row counts. Its forward plan's
// time, as a batch after the first runs it: BF16 GEMMs; FP8 with the weights quantized every batch
// (THOR_FP8_WEIGHT_COPIES=0, as before quantizing once); FP8 with the weights quantized once. Also the stores in each
// plan, and how many times the quantize-once layer quantized its weights over the batches run.
enum class InferenceVariant { Bf16, Fp8EveryBatch, Fp8Once };

struct InferenceRow {
    double forwardUs = 0.0;
    long stores = 0;
    uint64_t quantizations = 0;
};

InferenceRow measureInference(uint64_t rows, uint64_t in, uint64_t out, InferenceVariant variant, int runs, int samples) {
    const Impl::DataType bf16 = Impl::DataType::BF16;
    Thor::Network network("fp8_fc_inference");
    Thor::NetworkInput features = Thor::NetworkInput::Builder().network(network).name("features").dimensions({in}).dataType(bf16).build();
    Thor::FullyConnected::Builder fcBuilder;
    fcBuilder.network(network).featureInput(features.getFeatureOutput().value()).numOutputFeatures(out).hasBias(true).noActivation();
    if (variant != InferenceVariant::Bf16)
        fcBuilder.fp8BlockScaling({.forward = true, .lhs_gradient = true, .rhs_gradient = true});
    Thor::FullyConnected fc = fcBuilder.build();
    Thor::NetworkOutput::Builder().network(network).name("y").inputTensor(fc.getFeatureOutput().value()).dataType(bf16).build();
    if (variant == InferenceVariant::Fp8EveryBatch)
        setenv("THOR_FP8_WEIGHT_COPIES", "0", 1);
    std::shared_ptr<Thor::PlacedNetwork> placed = network.place(static_cast<uint32_t>(rows), /*inferenceOnly=*/true, std::vector<int32_t>{0}, 1);
    unsetenv("THOR_FP8_WEIGHT_COPIES");

    const Batch inputs(std::map<std::string, Impl::Tensor>{{"features", hostBf16(rows, in, 1, 1.0f)}});
    for (int i = 0; i < 3; ++i) {
        std::map<std::string, Impl::Tensor> outputs;
        std::map<std::string, Event> ready;
        Event done = placed->submitBatch(0, inputs, outputs, ready, /*isInferenceOnly=*/true);
        done.synchronize();
        placed->synchronize();
    }
    auto layer = std::dynamic_pointer_cast<Impl::CustomLayer>(placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(fc.getId()));
    if (layer == nullptr)
        throw std::runtime_error("the FullyConnected did not stamp as a CustomLayer");
    const Impl::CustomLayer::StampedPlansForDiagnostics plans = layer->stampedPlansForDiagnostics(/*evaluation=*/true);
    InferenceRow row;
    row.stores = countStores(plans.forward);
    row.quantizations = layer->fp8WeightQuantizationsForDiagnostics();
    row.forwardUs = timePlan(plans.forward, {}, runs, samples);
    return row;
}

// --attention: one self-attention layer (tokens [T, F], BF16), placed for training under a small FullyConnected head and
// an MSE loss; behind a BF16 self-attention layer of the same shape unless `first` (then it reads the network's input, and
// its backward computes no input gradient). Its forward and backward plans' times, replayed: BF16 projections; an FP8
// forward with a BF16 backward; all three GEMMs of each projection FP8. The scaled dot-product attention itself is BF16
// in all three.
enum class AttentionVariant { Bf16, Fp8Forward, Fp8All };

struct AttentionShape {
    uint64_t batch, sequence, features;
    uint32_t heads;
};

struct AttentionRow {
    double forwardUs = 0.0, backwardUs = 0.0;
    long forwardStores = 0, backwardStores = 0;
    std::string plans;
};

AttentionRow measureAttention(const AttentionShape& shape, AttentionVariant variant, bool first, bool bias, int runs, int samples) {
    const Impl::DataType bf16 = Impl::DataType::BF16;
    Thor::Network network("fp8_attention");
    Thor::NetworkInput tokens =
        Thor::NetworkInput::Builder().network(network).name("tokens").dimensions({shape.sequence, shape.features}).dataType(bf16).build();
    Thor::NetworkInput labels = Thor::NetworkInput::Builder().network(network).name("labels").dimensions({16}).dataType(bf16).build();
    Thor::Tensor read = tokens.getFeatureOutput().value();
    if (!first) {
        Thor::Attention producer =
            Thor::Attention::Builder().network(network).queryInput(read).keyInput(read).valueInput(read).numHeads(shape.heads).build();
        read = producer.getFeatureOutput().value();
    }
    Thor::Attention::Builder attentionBuilder;
    attentionBuilder.network(network).queryInput(read).keyInput(read).valueInput(read).numHeads(shape.heads);
    if (bias)
        attentionBuilder.hasBias(true);
    if (variant == AttentionVariant::Fp8Forward)
        attentionBuilder.fp8BlockScaling({.forward = true, .lhs_gradient = false, .rhs_gradient = false});
    if (variant == AttentionVariant::Fp8All)
        attentionBuilder.fp8BlockScaling({.forward = true, .lhs_gradient = true, .rhs_gradient = true});
    Thor::Attention attention = attentionBuilder.build();
    Thor::FullyConnected head = Thor::FullyConnected::Builder()
                                    .network(network)
                                    .featureInput(attention.getFeatureOutput().value())
                                    .numOutputFeatures(16)
                                    .hasBias(true)
                                    .noActivation()
                                    .build();
    Thor::MSE loss = Thor::MSE::Builder()
                         .network(network)
                         .predictions(head.getFeatureOutput().value())
                         .labels(labels.getFeatureOutput().value())
                         .build();
    Thor::NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(Impl::DataType::FP32).build();
    (void)Thor::Sgd::Builder().network(network).initialLearningRate(1.0e-5f).decay(0.0f).momentum(0.0f).build();
    std::shared_ptr<Thor::PlacedNetwork> placed = network.place(static_cast<uint32_t>(shape.batch), false, std::vector<int32_t>{0}, 1);

    Impl::Tensor tokensHost(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU),
                            Impl::TensorDescriptor(bf16, {shape.batch, shape.sequence, shape.features}));
    for (uint64_t i = 0; i < tokensHost.getTotalNumElements(); ++i)
        tokensHost.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16(std::sin(0.37f * static_cast<float>(i % 100003) + 1.3f));
    const Batch inputs(std::map<std::string, Impl::Tensor>{{"tokens", tokensHost}, {"labels", hostBf16(shape.batch, 16, 2, 0.5f)}});
    for (int i = 0; i < 3; ++i) {
        std::map<std::string, Impl::Tensor> outputs;
        std::map<std::string, Event> ready;
        Event done = placed->submitBatch(0, inputs, outputs, ready, /*isInferenceOnly=*/false);
        done.synchronize();
        placed->synchronize();
    }
    auto layer = std::dynamic_pointer_cast<Impl::CustomLayer>(placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(attention.getId()));
    if (layer == nullptr)
        throw std::runtime_error("the Attention did not stamp as a CustomLayer");
    const Impl::CustomLayer::StampedPlansForDiagnostics plans = layer->stampedPlansForDiagnostics();
    AttentionRow row;
    // The weights' plan, where the layer has one, runs once a step before its forward: counted in the forward.
    row.forwardStores = countStores(plans.forward) + (plans.fp8_weights != nullptr ? countStores(plans.fp8_weights) : 0);
    row.backwardStores = countStores(plans.backward);
    row.plans = stagesOf("fwd", plans.forward) + " " + stagesOf("bwd", plans.backward) +
                (plans.fp8_weights != nullptr ? " " + stagesOf("w", plans.fp8_weights) : std::string());
    row.forwardUs = timePlan(plans.forward, {}, runs, samples) +
                    (plans.fp8_weights != nullptr ? timePlan(plans.fp8_weights, {}, runs, samples) : 0.0);
    // The backward follows a forward of its own: it reads what that forward kept.
    Stream forwardStream = plans.forward->stampingStream();
    plans.forward->runOn(forwardStream);
    forwardStream.synchronize();
    try {
        row.backwardUs = timePlan(plans.backward, plans.backward_runtime_scalars, runs, samples);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "the attention backward plan did not replay: %s\n", e.what());
        row.backwardUs = std::nan("");
    }
    return row;
}

// --attention --inference: one self-attention layer reading the network's input, placed for inference only. The forward
// plan's time with BF16 projections, with FP8 projections quantizing the four weight matrices every batch
// (THOR_FP8_WEIGHT_COPIES=0), and with the weights quantized once (the default). The attention core is BF16 in all three.
struct AttentionInferenceRow {
    double forwardUs = 0.0;
    long stores = 0;
    uint64_t quantizations = 0;
    std::string plan;
};

AttentionInferenceRow measureAttentionInference(const AttentionShape& shape, InferenceVariant variant, bool bias, int runs, int samples) {
    const Impl::DataType bf16 = Impl::DataType::BF16;
    Thor::Network network("fp8_attention_inference");
    Thor::NetworkInput tokens =
        Thor::NetworkInput::Builder().network(network).name("tokens").dimensions({shape.sequence, shape.features}).dataType(bf16).build();
    const Thor::Tensor read = tokens.getFeatureOutput().value();
    Thor::Attention::Builder attentionBuilder;
    attentionBuilder.network(network).queryInput(read).keyInput(read).valueInput(read).numHeads(shape.heads);
    if (bias)
        attentionBuilder.hasBias(true);
    if (variant != InferenceVariant::Bf16)
        attentionBuilder.fp8BlockScaling({.forward = true, .lhs_gradient = true, .rhs_gradient = true});
    Thor::Attention attention = attentionBuilder.build();
    Thor::NetworkOutput::Builder().network(network).name("y").inputTensor(attention.getFeatureOutput().value()).dataType(bf16).build();
    if (variant == InferenceVariant::Fp8EveryBatch)
        setenv("THOR_FP8_WEIGHT_COPIES", "0", 1);
    std::shared_ptr<Thor::PlacedNetwork> placed =
        network.place(static_cast<uint32_t>(shape.batch), /*inferenceOnly=*/true, std::vector<int32_t>{0}, 1);
    unsetenv("THOR_FP8_WEIGHT_COPIES");

    Impl::Tensor tokensHost(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU),
                            Impl::TensorDescriptor(bf16, {shape.batch, shape.sequence, shape.features}));
    for (uint64_t i = 0; i < tokensHost.getTotalNumElements(); ++i)
        tokensHost.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16(std::sin(0.37f * static_cast<float>(i % 100003) + 1.3f));
    const Batch inputs(std::map<std::string, Impl::Tensor>{{"tokens", tokensHost}});
    for (int i = 0; i < 3; ++i) {
        std::map<std::string, Impl::Tensor> outputs;
        std::map<std::string, Event> ready;
        Event done = placed->submitBatch(0, inputs, outputs, ready, /*isInferenceOnly=*/true);
        done.synchronize();
        placed->synchronize();
    }
    auto layer = std::dynamic_pointer_cast<Impl::CustomLayer>(placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(attention.getId()));
    if (layer == nullptr)
        throw std::runtime_error("the Attention did not stamp as a CustomLayer");
    const Impl::CustomLayer::StampedPlansForDiagnostics plans = layer->stampedPlansForDiagnostics(/*evaluation=*/true);
    AttentionInferenceRow row;
    row.stores = countStores(plans.forward);
    row.quantizations = layer->fp8WeightQuantizationsForDiagnostics();
    row.plan = stagesOf("fwd", plans.forward);
    row.forwardUs = timePlan(plans.forward, {}, runs, samples);
    return row;
}

// --attention-core: cuDNN's scaled dot-product attention by itself, forward, no mask, [batch, sequence, heads, head width]
// tensors. The FP8 run holds Q, K and V as E4M3 of 256 times the value (descale 1/256) and writes O at scale 256; the
// BF16 run reads the same values, which BF16 holds exactly, so the difference between the two outputs is what the FP8
// core's own rounding (the scores after the softmax, and O) costs.
struct AttentionCoreRow {
    double bf16Us = 0.0, fp8Us = 0.0;
    double differenceAtScale256 = 0.0, differenceAtScale1 = 0.0;
    float amaxS = 0.0f, amaxO = 0.0f;
};

// The E4M3 byte nearest `x` (|x| <= 448), and the value a byte holds.
uint8_t e4m3Of(float x) {
    const uint8_t sign = x < 0.0f ? 0x80 : 0x00;
    const float a = std::fabs(x);
    if (a < 0x1p-7f)
        return sign;
    int e = static_cast<int>(std::floor(std::log2(a)));
    e = std::max(e, -6);
    int m = static_cast<int>(std::lround((a / std::ldexp(1.0f, e) - 1.0f) * 8.0f));
    if (m < 0)
        m = 0;
    if (m == 8) {
        m = 0;
        ++e;
    }
    if (e > 8 || (e == 8 && m > 6)) {
        e = 8;
        m = 6;
    }
    return static_cast<uint8_t>(sign | ((e + 7) << 3) | m);
}

float valueOfE4m3(uint8_t byte) {
    const int exponent = (byte >> 3) & 0xF, mantissa = byte & 0x7;
    const float magnitude = exponent == 0 ? std::ldexp(static_cast<float>(mantissa) / 8.0f, -6)
                                          : std::ldexp(1.0f + static_cast<float>(mantissa) / 8.0f, exponent - 7);
    return (byte & 0x80) != 0 ? -magnitude : magnitude;
}

AttentionCoreRow measureAttentionCore(const AttentionShape& shape, int runs, int samples) {
    using Impl::DataType;
    const int gpuNum = 0;
    Stream stream(gpuNum);
    const Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    const Impl::TensorPlacement gpu(Impl::TensorPlacement::MemDevices::GPU, gpuNum);
    const int64_t batch = static_cast<int64_t>(shape.batch), sequence = static_cast<int64_t>(shape.sequence), heads = shape.heads;
    const int64_t width = static_cast<int64_t>(shape.features / shape.heads);
    const std::vector<uint64_t> dims = {shape.batch, shape.sequence, shape.heads, shape.features / shape.heads};
    const float scale = 256.0f;

    // The same values both ways: E4M3 bytes of 256 x, and BF16 of what those bytes hold over 256.
    const auto operands = [&](uint64_t salt, Impl::Tensor& fp8Device, Impl::Tensor& bf16Device) {
        Impl::Tensor fp8Host(cpu, Impl::TensorDescriptor(DataType::FP8_E4M3, dims));
        Impl::Tensor bf16Host(cpu, Impl::TensorDescriptor(DataType::BF16, dims));
        // An FP8 tensor's typed pointer is __nv_fp8_e4m3's; the bytes are read through the untyped one.
        uint8_t* bytes = static_cast<uint8_t*>(fp8Host.getMemPtr<void>());
        __nv_bfloat16* values = bf16Host.getMemPtr<__nv_bfloat16>();
        for (uint64_t i = 0; i < fp8Host.getTotalNumElements(); ++i) {
            const float x = std::sin(0.37f * static_cast<float>(i % 100003) + 1.3f * static_cast<float>(salt));
            bytes[i] = e4m3Of(scale * x);
            values[i] = __float2bfloat16(valueOfE4m3(bytes[i]) / scale);
        }
        fp8Device = fp8Host.clone(gpu);
        fp8Device.copyFromAsync(fp8Host, stream);
        bf16Device = bf16Host.clone(gpu);
        bf16Device.copyFromAsync(bf16Host, stream);
        stream.synchronize();
    };
    Impl::Tensor q8, k8, v8, q16, k16, v16;
    operands(1, q8, q16);
    operands(2, k8, k16);
    operands(3, v8, v16);
    Impl::Tensor o8(gpu, Impl::TensorDescriptor(DataType::FP8_E4M3, dims));
    Impl::Tensor o16(gpu, Impl::TensorDescriptor(DataType::BF16, dims));

    const auto descriptorOf = [&](DataType dtype) {
        Impl::CudnnAttentionDescriptor descriptor;
        descriptor.q = Impl::AttentionTensorSpec::bshd(batch, heads, sequence, width, dtype);
        descriptor.k = Impl::AttentionTensorSpec::bshd(batch, heads, sequence, width, dtype);
        descriptor.v = Impl::AttentionTensorSpec::bshd(batch, heads, sequence, width, dtype);
        descriptor.o = Impl::AttentionTensorSpec::bshd(batch, heads, sequence, width, dtype);
        descriptor.computeDataType = DataType::FP32;
        descriptor.intermediateDataType = DataType::FP32;
        descriptor.useFp8 = dtype == DataType::FP8_E4M3;
        descriptor.debugName = dtype == DataType::FP8_E4M3 ? "thor_fp8_attention_core_benchmark" : "thor_bf16_attention_core_benchmark";
        return descriptor;
    };
    const auto scalar = [&](double value) {
        return Impl::Tensor::values(gpu, Impl::TensorDescriptor(DataType::FP32, {1, 1, 1, 1}), stream, value);
    };
    const auto hostScalar = [&](const Impl::Tensor& device) {
        Impl::Tensor host = device.clone(cpu);
        host.copyFromAsync(device, stream);
        stream.synchronize();
        return host.getMemPtr<float>()[0];
    };
    Impl::CudnnScaledDotProductAttention& attention = Impl::CudnnScaledDotProductAttention::instance();
    const auto workspaceOf = [&](const Impl::CudnnAttentionDescriptor& descriptor) -> std::optional<Impl::Tensor> {
        const uint64_t bytes = attention.forwardWorkspaceSizeInBytes(descriptor, gpuNum);
        if (bytes == 0)
            return std::nullopt;
        return Impl::Tensor(gpu, Impl::TensorDescriptor(DataType::UINT8, {bytes}), 256);
    };
    const auto timeOf = [&](const Impl::CudnnAttentionExecutablePlan& plan, const Impl::CudnnAttentionForwardArgs& args,
                            std::optional<Impl::Tensor>& workspace) {
        attention.forward(plan, args, workspace, stream);
        stream.synchronize();
        std::vector<double> perRun;
        for (int s = 0; s < samples; ++s) {
            Event start = stream.putEvent(true);
            for (int r = 0; r < runs; ++r)
                attention.forward(plan, args, workspace, stream);
            Event stop = stream.putEvent(true, true);
            perRun.push_back(1000.0 * stop.synchronizeAndReportElapsedTimeInMilliseconds(start) / runs);
        }
        return median(perRun);
    };

    AttentionCoreRow row;
    const Impl::CudnnAttentionDescriptor bf16Descriptor = descriptorOf(DataType::BF16);
    Impl::CudnnAttentionForwardArgs bf16Args{.q = q16, .k = k16, .v = v16, .o = o16};
    const Impl::CudnnAttentionExecutablePlan bf16Plan = attention.prepareForward(bf16Descriptor, bf16Args, stream);
    std::optional<Impl::Tensor> bf16Workspace = workspaceOf(bf16Descriptor);
    row.bf16Us = timeOf(bf16Plan, bf16Args, bf16Workspace);
    Impl::Tensor reference = o16.clone(cpu);
    reference.copyFromAsync(o16, stream);
    stream.synchronize();

    const Impl::CudnnAttentionDescriptor fp8Descriptor = descriptorOf(DataType::FP8_E4M3);
    std::optional<Impl::Tensor> fp8Workspace = workspaceOf(fp8Descriptor);
    // The FP8 output against the BF16 one: ||o8 / 256 - o16|| / ||o16||.
    const auto differenceAt = [&](float scoreScale, bool timed) {
        Impl::Tensor amaxS = scalar(0.0), amaxO = scalar(0.0);
        Impl::CudnnAttentionForwardArgs args{.q = q8,
                                             .k = k8,
                                             .v = v8,
                                             .o = o8,
                                             .descaleQ = scalar(1.0 / scale),
                                             .descaleK = scalar(1.0 / scale),
                                             .descaleV = scalar(1.0 / scale),
                                             .descaleS = scalar(1.0 / scoreScale),
                                             .scaleS = scalar(scoreScale),
                                             .scaleO = scalar(scale),
                                             .amaxS = amaxS,
                                             .amaxO = amaxO};
        const Impl::CudnnAttentionExecutablePlan plan = attention.prepareForward(fp8Descriptor, args, stream);
        if (timed)
            row.fp8Us = timeOf(plan, args, fp8Workspace);
        else
            attention.forward(plan, args, fp8Workspace, stream);
        Impl::Tensor host = o8.clone(cpu);
        host.copyFromAsync(o8, stream);
        stream.synchronize();
        if (timed) {
            row.amaxS = hostScalar(amaxS);
            row.amaxO = hostScalar(amaxO);
        }
        double difference = 0.0, norm = 0.0;
        const uint8_t* bytes = static_cast<const uint8_t*>(host.getMemPtr<void>());
        for (uint64_t i = 0; i < host.getTotalNumElements(); ++i) {
            const double want = __bfloat162float(reference.getMemPtr<__nv_bfloat16>()[i]);
            const double got = valueOfE4m3(bytes[i]) / scale;
            difference += (got - want) * (got - want);
            norm += want * want;
        }
        return std::sqrt(difference / std::max(norm, 1e-300));
    };
    row.differenceAtScale256 = differenceAt(256.0f, /*timed=*/true);
    row.differenceAtScale1 = differenceAt(1.0f, /*timed=*/false);
    return row;
}

Row measure(const Shape& shape, Variant variant, int runs, int samples) {
    const Built built = build(shape, variant, 1.0e-4f, 0.0f, std::nullopt);
    const std::shared_ptr<Thor::PlacedNetwork>& placed = built.placed;

    const Batch inputs(batchFor(variant, std::map<std::string, Impl::Tensor>{{"features", hostBf16(shape.rows, shape.in, 1, 1.0f)},
                                                                             {"labels", hostBf16(shape.rows, shape.out, 2, 0.5f)}}));
    const auto step = [&]() {
        std::map<std::string, Impl::Tensor> outputs;
        std::map<std::string, Event> ready;
        Event done = placed->submitBatch(0, inputs, outputs, ready, /*isInferenceOnly=*/false);
        done.synchronize();
        placed->synchronize();
    };
    for (int i = 0; i < 3; ++i)
        step();

    Row row;
    std::vector<double> steps;
    for (int s = 0; s < samples; ++s) {
        const auto start = std::chrono::steady_clock::now();
        step();
        steps.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    row.step = median(steps);

    const uint64_t fc1Id = built.fc1Id, fc2Id = built.fc2Id;
    const auto layer = [&](uint64_t id) {
        auto physical = std::dynamic_pointer_cast<Impl::CustomLayer>(placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(id));
        if (physical == nullptr)
            throw std::runtime_error("a FullyConnected did not stamp as a CustomLayer");
        return physical->stampedPlansForDiagnostics();
    };
    const Impl::CustomLayer::StampedPlansForDiagnostics p1 = layer(fc1Id);
    const Impl::CustomLayer::StampedPlansForDiagnostics p2 = layer(fc2Id);
    row.plans = stagesOf("fc1_fwd", p1.forward) + " " + stagesOf("fc2_fwd", p2.forward) + " " + stagesOf("fc2_bwd", p2.backward) + " " +
                stagesOf("fc1_bwd", p1.backward);
    for (const auto& [name, plan] : {std::pair{"fc1_w", p1.fp8_weights}, std::pair{"fc2_w", p2.fp8_weights}})
        if (plan != nullptr)
            row.plans += " " + stagesOf(name, plan);
    if (auto parameters = std::dynamic_pointer_cast<Impl::Parameterizable>(placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(fc2Id))) {
        const std::shared_ptr<Impl::PhysicalParameter> weights = parameters->getParameter("weights");
        if (weights != nullptr && weights->hasOptimizer() && weights->getOptimizer() != nullptr &&
            weights->getOptimizer()->getWeightsGradient().has_value()) {
            row.plans += " fc2_dW:" + Impl::TensorDescriptor::getElementTypeName(weights->getOptimizer()->getWeightsGradient()->getDataType());
        }
    }
    // The weights' plan, where a layer has one, runs once a step before its forward.
    const auto weightsStores = [](const Impl::CustomLayer::StampedPlansForDiagnostics& p) {
        return p.fp8_weights != nullptr ? countStores(p.fp8_weights) : 0;
    };
    const auto weightsTime = [&](const Impl::CustomLayer::StampedPlansForDiagnostics& p) {
        return p.fp8_weights != nullptr ? timePlan(p.fp8_weights, {}, runs, samples) : 0.0;
    };
    row.fc1Stores = countStores(p1.forward) + weightsStores(p1);
    row.fc2ForwardStores = countStores(p2.forward) + weightsStores(p2);
    row.fc2BackwardStores = countStores(p2.backward);
    row.fc1Forward = timePlan(p1.forward, {}, runs, samples) + weightsTime(p1);
    row.fc2Forward = timePlan(p2.forward, {}, runs, samples) + weightsTime(p2);
    row.fc2Backward = timePlan(p2.backward, p2.backward_runtime_scalars, runs, samples);
    row.fc1Backward = timePlan(p1.backward, p1.backward_runtime_scalars, runs, samples);
    return row;
}

std::vector<Shape> parseShapes(const std::string& text) {
    std::vector<Shape> shapes;
    std::stringstream all(text);
    std::string one;
    while (std::getline(all, one, ';')) {
        Shape s{};
        if (std::sscanf(one.c_str(), "%lu,%lu,%lu,%lu", &s.rows, &s.in, &s.hidden, &s.out) != 4)
            throw std::invalid_argument("--shapes takes rows,in,hidden,out[;...], not '" + one + "'");
        shapes.push_back(s);
    }
    return shapes;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<Shape> shapes = {{8192, 4096, 4096, 4096}, {8192, 4096, 16384, 4096}, {8192, 16384, 4096, 4096}};
    int runs = 20;
    int samples = 7;
    std::string csvPath;
    bool plans = false;
    int trainSteps = 0;
    Shape trainShape{1024, 256, 512, 64};
    float learningRate = 0.001f, momentum = 0.9f;
    int seeds = 1;
    std::optional<float> biasLimit;
    bool inference = false;
    bool attentionMode = false;
    bool attentionFirst = false, attentionBias = false, attentionCore = false;
    std::vector<AttentionShape> attentionShapes = {{32, 256, 1024, 16}, {32, 256, 2048, 32}, {8, 1024, 2048, 32}};
    std::vector<uint64_t> inferenceRows = {16, 64, 256, 1024, 8192};
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto next = [&]() -> std::string {
            if (i + 1 >= argc)
                throw std::invalid_argument(arg + " takes a value");
            return argv[++i];
        };
        if (arg == "--shapes")
            shapes = parseShapes(next());
        else if (arg == "--runs")
            runs = std::stoi(next());
        else if (arg == "--samples")
            samples = std::stoi(next());
        else if (arg == "--csv")
            csvPath = next();
        else if (arg == "--plans")
            plans = true;
        else if (arg == "--train")
            trainSteps = std::stoi(next());
        else if (arg == "--train-shape")
            trainShape = parseShapes(next()).at(0);
        else if (arg == "--lr")
            learningRate = std::stof(next());
        else if (arg == "--momentum")
            momentum = std::stof(next());
        else if (arg == "--seeds")
            seeds = std::stoi(next());
        else if (arg == "--bias-limit")
            biasLimit = std::stof(next());
        else if (arg == "--inference")
            inference = true;
        else if (arg == "--attention")
            attentionMode = true;
        else if (arg == "--attention-core")
            attentionCore = true;
        else if (arg == "--attention-first")
            attentionFirst = true;
        else if (arg == "--attention-bias")
            attentionBias = true;
        else if (arg == "--attention-shapes") {
            attentionShapes.clear();
            std::stringstream list(next());
            for (std::string one; std::getline(list, one, ';');) {
                AttentionShape shape{};
                if (std::sscanf(one.c_str(), "%lu,%lu,%lu,%u", &shape.batch, &shape.sequence, &shape.features, &shape.heads) != 4)
                    throw std::invalid_argument("--attention-shapes takes batch,sequence,features,heads[;...], not '" + one + "'");
                attentionShapes.push_back(shape);
            }
        }
        else if (arg == "--inference-rows") {
            inferenceRows.clear();
            std::stringstream list(next());
            for (std::string item; std::getline(list, item, ',');)
                inferenceRows.push_back(std::stoull(item));
        }
        else
            throw std::invalid_argument("unknown argument " + arg);
    }
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major < 10) {
        std::fprintf(stderr, "block-scaled FP8 needs compute capability 10 or later\n");
        return 1;
    }
    if (attentionMode && inference) {
        std::printf("%s, runs %d, samples %d. Inference-only self-attention, BF16 in and out, %s: forward plan, us per batch.\n", prop.name, runs,
                    samples, attentionBias ? "biases" : "no biases");
        std::printf("%-24s %10s %16s %13s %12s %12s  %s\n", "batch,seq,features,heads", "bf16", "fp8_every_batch", "fp8_once", "once/every",
                    "once/bf16", "stores (bf16 every once), quantizations once");
        for (const AttentionShape& shape : attentionShapes) {
            const AttentionInferenceRow plain = measureAttentionInference(shape, InferenceVariant::Bf16, attentionBias, runs, samples);
            const AttentionInferenceRow every = measureAttentionInference(shape, InferenceVariant::Fp8EveryBatch, attentionBias, runs, samples);
            const AttentionInferenceRow once = measureAttentionInference(shape, InferenceVariant::Fp8Once, attentionBias, runs, samples);
            const std::string name = std::to_string(shape.batch) + "," + std::to_string(shape.sequence) + "," + std::to_string(shape.features) +
                                     "," + std::to_string(shape.heads);
            std::printf("%-24s %10.1f %16.1f %13.1f %11.2fx %11.2fx  %ld %ld %ld, %lu\n", name.c_str(), plain.forwardUs, every.forwardUs,
                        once.forwardUs, every.forwardUs / once.forwardUs, plain.forwardUs / once.forwardUs, plain.stores, every.stores,
                        once.stores, once.quantizations);
            if (plans)
                std::printf("    bf16 %s\n    every %s\n    once %s\n", plain.plan.c_str(), every.plan.c_str(), once.plan.c_str());
            std::fflush(stdout);
        }
        return 0;
    }
    if (attentionCore) {
        std::printf("%s, runs %d, samples %d. cuDNN scaled dot-product attention alone, forward, no mask: us per run.\n", prop.name, runs,
                    samples);
        std::printf("%-24s %10s %10s %9s %16s %14s %10s %10s\n", "batch,seq,features,heads", "bf16", "fp8", "bf16/fp8", "fp8-bf16 (S x256)",
                    "(S x1)", "amax S", "amax O");
        for (const AttentionShape& shape : attentionShapes) {
            const std::string name = std::to_string(shape.batch) + "," + std::to_string(shape.sequence) + "," + std::to_string(shape.features) +
                                     "," + std::to_string(shape.heads);
            try {
                const AttentionCoreRow row = measureAttentionCore(shape, runs, samples);
                std::printf("%-24s %10.1f %10.1f %8.2fx %15.3f%% %13.3f%% %10.4g %10.4g\n", name.c_str(), row.bf16Us, row.fp8Us,
                            row.bf16Us / row.fp8Us, 100.0 * row.differenceAtScale256, 100.0 * row.differenceAtScale1, row.amaxS, row.amaxO);
            } catch (const std::exception& e) {
                std::printf("%-24s did not run: %s\n", name.c_str(), e.what());
            }
            std::fflush(stdout);
        }
        return 0;
    }
    if (attentionMode) {
        std::printf("%s, runs %d, samples %d. Self-attention, BF16, training placement, %s, %s: the layer's plans, us per run.\n", prop.name,
                    runs, samples, attentionFirst ? "reading the network's input (no input gradients)" : "behind an attention layer",
                    attentionBias ? "biases" : "no biases");
        std::printf("%-24s %-9s %10s %10s %10s %9s %9s  %s\n", "batch,seq,features,heads", "variant", "fwd", "bwd", "fwd+bwd", "vs bf16",
                    "stores", "plans (with --plans)");
        for (const AttentionShape& shape : attentionShapes) {
            const std::string name = std::to_string(shape.batch) + "," + std::to_string(shape.sequence) + "," + std::to_string(shape.features) +
                                     "," + std::to_string(shape.heads);
            double plainTotal = 0.0;
            const std::vector<std::pair<const char*, AttentionVariant>> variants = {
                {"bf16", AttentionVariant::Bf16}, {"fp8_fwd", AttentionVariant::Fp8Forward}, {"fp8_all", AttentionVariant::Fp8All}};
            for (const auto& [variantLabel, variant] : variants) {
                const AttentionRow row = measureAttention(shape, variant, attentionFirst, attentionBias, runs, samples);
                const double total = row.forwardUs + row.backwardUs;
                if (variant == AttentionVariant::Bf16)
                    plainTotal = total;
                std::printf("%-24s %-9s %10.1f %10.1f %10.1f %8.2fx %4ld %4ld  %s\n", name.c_str(), variantLabel, row.forwardUs, row.backwardUs,
                            total, plainTotal / total, row.forwardStores, row.backwardStores, plans ? row.plans.c_str() : "");
                std::fflush(stdout);
            }
        }
        return 0;
    }
    if (inference) {
        std::printf("%s, runs %d, samples %d. Inference-only FullyConnected, BF16 in and out: forward plan, us per batch.\n", prop.name, runs,
                    samples);
        std::printf("%-22s %10s %16s %13s %14s %14s  %s\n", "rows,in,out", "bf16", "fp8_every_batch", "fp8_once", "once/every", "once/bf16",
                    "stores (bf16 every once), quantizations once");
        for (const Shape& shape : shapes) {
            for (uint64_t rows : inferenceRows) {
                const InferenceRow plain = measureInference(rows, shape.in, shape.out, InferenceVariant::Bf16, runs, samples);
                const InferenceRow every = measureInference(rows, shape.in, shape.out, InferenceVariant::Fp8EveryBatch, runs, samples);
                const InferenceRow once = measureInference(rows, shape.in, shape.out, InferenceVariant::Fp8Once, runs, samples);
                const std::string name = std::to_string(rows) + "," + std::to_string(shape.in) + "," + std::to_string(shape.out);
                std::printf("%-22s %10.1f %16.1f %13.1f %13.2fx %13.2fx  %ld %ld %ld, %lu\n", name.c_str(), plain.forwardUs, every.forwardUs,
                            once.forwardUs, every.forwardUs / once.forwardUs, plain.forwardUs / once.forwardUs, plain.stores, every.stores,
                            once.stores, once.quantizations);
                std::fflush(stdout);
            }
        }
        return 0;
    }
    if (trainSteps > 0) {
        // fp8_fc1: only the hidden layer in FP8; fp8_copies: only the output layer; then both.
        const std::vector<Variant> variants = {Variant::Fp32,          Variant::Tf32,   Variant::Bf16,        Variant::Fp8First, Variant::Fp8Copies,
                                               Variant::Fp8ForwardAll, Variant::Fp8All, Variant::Fp16Forward, Variant::Fp16All};
        std::printf("%s. Training loss (MSE), %d steps, rows,in,hidden,out = %lu,%lu,%lu,%lu, SGD lr %g momentum %g.\n", prop.name, trainSteps,
                    trainShape.rows, trainShape.in, trainShape.hidden, trainShape.out, learningRate, momentum);
        if (biasLimit.has_value())
            std::printf("Biases start uniform in [-%g, %g].\n", biasLimit.value(), biasLimit.value());
        else
            std::printf("Biases start by FullyConnected's default initializer.\n");
        std::printf("fp32: all FP32, strict FP32 GEMMs. tf32: all FP32, TF32 GEMMs. "
                    "fp8_fc1: FC1 (hidden layer) all FP8, FC2 BF16. fp8_copies: FC2 (output layer) all FP8, FC1 BF16. "
                    "fp8_fwd_all: both forwards FP8, backwards BF16. fp8_all: everything FP8. "
                    "fp16_fwd: all FP32, both forwards on tensor-scaled FP16 copies, backwards TF32. "
                    "fp16_all: all FP32, every GEMM on tensor-scaled FP16 copies.\n");
        const auto header = [&](const char* first, const char* second) {
            std::printf("%8s", first);
            if (second != nullptr)
                std::printf(" %-10s", second);
            for (Variant variant : variants) std::printf(" %12s", variantName(variant));
            std::printf("\n");
        };
        for (int seedIndex = 0; seedIndex < seeds; ++seedIndex) {
            const uint64_t seed = 20261220 + static_cast<uint64_t>(seedIndex);
            std::vector<Trained> trained;
            for (Variant variant : variants)
                trained.push_back(train(trainShape, variant, trainSteps, learningRate, momentum, seed, biasLimit,
                                        seedIndex == 0 && variant == Variant::Bf16));
            if (seedIndex == 0) {
                header("step", nullptr);
                for (size_t i = 0; i < trained[0].losses.size(); ++i) {
                    std::printf("%8d", trained[0].losses[i].first);
                    for (const Trained& t : trained) std::printf(" %12.6g", t.losses[i].second);
                    std::printf("\n");
                }
                std::printf("The trained weights' mean loss over the pool of batches, forward only:\n");
                header("seed", "forward");
            }
            std::printf("%8lu %-10s", seed, "its own");
            for (const Trained& t : trained) std::printf(" %12.6g", t.ownForward);
            std::printf("\n%8lu %-10s", seed, "all BF16");
            for (const Trained& t : trained) std::printf(" %12.6g", t.bf16Forward);
            std::printf("\n");
            std::fflush(stdout);
        }
        return 0;
    }
    std::printf("%s, runs %d, samples %d. Times in us per run (plans) and ms (training step).\n", prop.name, runs, samples);
    std::printf("%-26s %-11s %9s %9s %9s %9s %9s %8s %8s %9s  %s\n", "rows,in,hidden,out", "variant", "fc1_fwd", "fc2_fwd", "fc2_bwd",
                "fc1_bwd", "plans_ms", "bf16/x", "tf32/x", "step_ms", "stores fc1/fc2f/fc2b");
    FILE* csv = csvPath.empty() ? nullptr : std::fopen(csvPath.c_str(), "w");
    if (csv)
        std::fprintf(csv, "rows,in,hidden,out,variant,fc1_fwd_us,fc2_fwd_us,fc2_bwd_us,fc1_bwd_us,plans_ms,step_ms,fc1_stores,fc2_fwd_stores,"
                          "fc2_bwd_stores,bf16_plans_over_this,tf32_plans_over_this\n");
    const std::vector<Variant> timed = {Variant::Fp32,       Variant::Tf32,   Variant::Bf16,     Variant::Fp8Self, Variant::Fp8Copies,
                                        Variant::Fp8Forward, Variant::Fp8All, Variant::Fp16Self, Variant::Fp16All, Variant::Fp16Forward};
    for (const Shape& shape : shapes) {
        // Every variant of the shape first, then the rows: each row's bf16/x needs the bf16 row.
        std::vector<Row> rows;
        for (Variant variant : timed) rows.push_back(measure(shape, variant, runs, samples));
        const auto plansMsOf = [](const Row& row) { return (row.fc1Forward + row.fc2Forward + row.fc2Backward + row.fc1Backward) / 1000.0; };
        double bf16PlansMs = 0.0, tf32PlansMs = 0.0;
        for (size_t i = 0; i < timed.size(); ++i) {
            if (timed[i] == Variant::Bf16)
                bf16PlansMs = plansMsOf(rows[i]);
            if (timed[i] == Variant::Tf32)
                tf32PlansMs = plansMsOf(rows[i]);
        }
        for (size_t i = 0; i < timed.size(); ++i) {
            const Variant variant = timed[i];
            const Row& row = rows[i];
            char label[64];
            std::snprintf(label, sizeof(label), "%lu,%lu,%lu,%lu", shape.rows, shape.in, shape.hidden, shape.out);
            const double plansMs = plansMsOf(row);
            const double vsBf16 = bf16PlansMs / plansMs;
            const double vsTf32 = tf32PlansMs / plansMs;
            std::printf("%-26s %-11s %9.1f %9.1f %9.1f %9.1f %9.3f %7.2fx %7.2fx %9.3f  %ld/%ld/%ld\n", label, variantName(variant),
                        row.fc1Forward, row.fc2Forward, row.fc2Backward, row.fc1Backward, plansMs, vsBf16, vsTf32, row.step, row.fc1Stores,
                        row.fc2ForwardStores, row.fc2BackwardStores);
            if (plans)
                std::printf("    %s\n", row.plans.c_str());
            if (csv) {
                std::fprintf(csv, "%lu,%lu,%lu,%lu,%s,%.2f,%.2f,%.2f,%.2f,%.4f,%.4f,%ld,%ld,%ld,%.4f,%.4f\n", shape.rows, shape.in, shape.hidden,
                             shape.out, variantName(variant), row.fc1Forward, row.fc2Forward, row.fc2Backward, row.fc1Backward, plansMs, row.step,
                             row.fc1Stores, row.fc2ForwardStores, row.fc2BackwardStores, vsBf16, vsTf32);
                std::fflush(csv);
            }
        }
        std::fflush(stdout);
    }
    if (csv)
        std::fclose(csv);
    return 0;
}

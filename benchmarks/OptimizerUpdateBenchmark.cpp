// The dense optimizer update (Optimizer::updateWeights: one fused pointwise kernel reading the weights, the gradient
// and the state, writing the weights and the state) for 16-bit weights.
//
// Written for 1684, which stores BF16 weights rounded stochastically (a hash and an add per element) where they were
// rounded to nearest. FP16 weights are still rounded to nearest and move the same bytes (2-byte weights and gradient,
// BF16 state by default for both), so in one build the BF16 / FP16 ratio is the rounding's cost. Before 1684 the two
// were the same kernel but for the conversion instruction.
//
// Reported per case: the median us per update and TB/s of the bytes the update has to move: the weights read and
// written, the gradient read, every state tensor read and written. A sample is `sets` updates back to back between two
// events, each set its own optimizer, weights, gradient and state, so that the sets together are at least
// --pool-bytes (default 1 GiB, over 10x a 96 MiB L2) and no update finds its tensors in L2; the time reported is the
// sample over the sets, the median of the samples. The weights are checked to be finite afterwards.
//
// Since 1746 the rounding of every narrow weight dtype follows Thor's stochastic-rounding setting (BF16 and both FP8
// on by default, FP16 off). --stochastic-rounding both runs each case with the setting on for every dtype and then off,
// in one build, and reports their ratio: what stochastic rounding costs that update.
//
// Options: --elements a,b (default 4194304,16777216,67108864,268435456), --optimizers sgd,momentum,adam,adamw
// (default all four), --dtypes fp16,bf16,fp8_e4m3,fp8_e5m2,fp32 (default fp16,bf16), --stochastic-rounding
// default|on|off|both (default: the setting's defaults), --samples n (default 20), --warmup n (default 3),
// --pool-bytes n, --max-sets n (default 64), --csv path.

#include "DeepLearning/Implementation/Layers/Optimizers/Adam.h"
#include "DeepLearning/Implementation/Layers/Optimizers/AdamW.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/RoundingSetting.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/Stream.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using namespace ThorImplementation;

namespace {

uint64_t dataTypeSize(DataType dtype) { return static_cast<uint64_t>(TensorDescriptor::getElementSizeInBytes(dtype)); }

struct Options {
    std::vector<uint64_t> elements{4194304, 16777216, 67108864, 268435456};
    std::vector<std::string> optimizers{"sgd", "momentum", "adam", "adamw"};
    std::vector<std::string> dtypes{"fp16", "bf16"};
    int samples = 20;
    int warmup = 3;
    uint64_t poolBytes = 1ULL << 30;
    int maxSets = 64;
    std::string rounding = "default";
    std::string csv;
};

void checkCuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

std::vector<std::string> splitList(const std::string& text) {
    std::vector<std::string> out;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

std::vector<uint64_t> splitU64List(const std::string& text) {
    std::vector<uint64_t> out;
    for (const std::string& item : splitList(text)) out.push_back(std::stoull(item));
    return out;
}

Options parseOptions(int argc, char** argv) {
    Options opts;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + arg);
            return argv[++i];
        };
        if (arg == "--elements") opts.elements = splitU64List(value());
        else if (arg == "--optimizers") opts.optimizers = splitList(value());
        else if (arg == "--dtypes") opts.dtypes = splitList(value());
        else if (arg == "--samples") opts.samples = std::stoi(value());
        else if (arg == "--warmup") opts.warmup = std::stoi(value());
        else if (arg == "--pool-bytes") opts.poolBytes = std::stoull(value());
        else if (arg == "--max-sets") opts.maxSets = std::stoi(value());
        else if (arg == "--stochastic-rounding") opts.rounding = value();
        else if (arg == "--csv") opts.csv = value();
        else if (arg == "--help" || arg == "-h") {
            std::cout << "thor_optimizer_update_benchmark [--elements a,b] [--optimizers sgd,momentum,adam,adamw] "
                         "[--dtypes fp16,bf16,fp8_e4m3,fp8_e5m2,fp32] [--stochastic-rounding default|on|off|both] [--samples n] [--warmup n] "
                         "[--pool-bytes n] [--max-sets n] [--csv path]\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown option " + arg);
        }
    }
    if (opts.rounding != "default" && opts.rounding != "on" && opts.rounding != "off" && opts.rounding != "both") {
        throw std::invalid_argument("--stochastic-rounding takes default, on, off or both");
    }
    return opts;
}

DataType parseDType(const std::string& name) {
    if (name == "fp16") return DataType::FP16;
    if (name == "bf16") return DataType::BF16;
    if (name == "fp32") return DataType::FP32;
    if (name == "fp8_e4m3") return DataType::FP8_E4M3;
    if (name == "fp8_e5m2") return DataType::FP8_E5M2;
    throw std::invalid_argument("unsupported dtype " + name + " (fp16, bf16, fp8_e4m3, fp8_e5m2, fp32)");
}

std::shared_ptr<Optimizer> makeOptimizer(const std::string& name, uint64_t id) {
    // The state dtype is left to the weights: BF16 for 16-bit weights, FP32 for FP32 weights.
    if (name == "sgd") return std::make_shared<Sgd>(id, 0.01f, 0.0f, 0.0f, false);
    if (name == "momentum") return std::make_shared<Sgd>(id, 0.01f, 0.0f, 0.9f, false);
    if (name == "adam") return std::make_shared<Adam>(id, 0.001f, 0.9f, 0.999f, 1e-8f);
    if (name == "adamw") return std::make_shared<AdamW>(id, 0.001f, 0.9f, 0.999f, 1e-8f, 0.01f);
    throw std::invalid_argument("unsupported optimizer " + name + " (sgd, momentum, adam, adamw)");
}

// Values in [-scale, scale), written as the tensor's dtype.
void fillHost(Tensor& host, uint32_t seed, float scale) {
    const uint64_t n = host.getTotalNumElements();
    uint32_t x = seed * 2654435761U + 12345U;
    auto next = [&]() {
        x = x * 1664525U + 1013904223U;
        return scale * (static_cast<float>(x >> 8) / 8388608.0f - 1.0f);
    };
    switch (host.getDataType()) {
        case DataType::FP32: {
            float* p = host.getMemPtr<float>();
            for (uint64_t i = 0; i < n; ++i) p[i] = next();
            break;
        }
        case DataType::FP16: {
            half* p = host.getMemPtr<half>();
            for (uint64_t i = 0; i < n; ++i) p[i] = __float2half(next());
            break;
        }
        case DataType::BF16: {
            __nv_bfloat16* p = host.getMemPtr<__nv_bfloat16>();
            for (uint64_t i = 0; i < n; ++i) p[i] = __float2bfloat16(next());
            break;
        }
        case DataType::FP8_E4M3: {
            __nv_fp8_e4m3* p = host.getMemPtr<__nv_fp8_e4m3>();
            for (uint64_t i = 0; i < n; ++i) p[i] = __nv_fp8_e4m3(next());
            break;
        }
        case DataType::FP8_E5M2: {
            __nv_fp8_e5m2* p = host.getMemPtr<__nv_fp8_e5m2>();
            for (uint64_t i = 0; i < n; ++i) p[i] = __nv_fp8_e5m2(next());
            break;
        }
        default:
            throw std::logic_error("fillHost: unsupported dtype");
    }
}

uint64_t nonFiniteCount(const Tensor& host) {
    const uint64_t n = host.getTotalNumElements();
    uint64_t bad = 0;
    for (uint64_t i = 0; i < n; ++i) {
        float v = 0.0f;
        switch (host.getDataType()) {
            case DataType::FP32: v = host.getMemPtr<float>()[i]; break;
            case DataType::FP16: v = __half2float(host.getMemPtr<half>()[i]); break;
            case DataType::BF16: v = __bfloat162float(host.getMemPtr<__nv_bfloat16>()[i]); break;
            case DataType::FP8_E4M3: v = static_cast<float>(host.getMemPtr<__nv_fp8_e4m3>()[i]); break;
            case DataType::FP8_E5M2: v = static_cast<float>(host.getMemPtr<__nv_fp8_e5m2>()[i]); break;
            default: throw std::logic_error("nonFiniteCount: unsupported dtype");
        }
        bad += std::isfinite(v) ? 0U : 1U;
    }
    return bad;
}

struct Set {
    Tensor weights;
    std::shared_ptr<Optimizer> optimizer;
};

struct Result {
    std::string optimizer;
    std::string dtype;
    std::string rounding;  // default, stochastic or nearest
    uint64_t elements = 0;
    int sets = 0;
    uint64_t bytes = 0;
    double us = 0.0;
    std::string states;  // name:dtype of each state tensor
};

Result runCase(const Options& opts, const std::string& optimizerName, const std::string& dtypeName, uint64_t elements, Stream& stream) {
    const DataType dtype = parseDType(dtypeName);
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    const TensorPlacement cpu(TensorPlacement::MemDevices::CPU);
    const TensorDescriptor descriptor(dtype, {elements});

    Tensor hostWeights(cpu, descriptor);
    Tensor hostGradient(cpu, descriptor);
    fillHost(hostWeights, 1, 1.0f);
    fillHost(hostGradient, 2, 0.5f);

    // The first set gives the bytes per update; the pool sets the number of sets.
    std::vector<Set> sets;
    uint64_t bytesPerUpdate = 0;
    uint64_t setCount = 1;
    std::string states;
    static uint64_t nextId = 1;
    for (uint64_t s = 0; s < setCount; ++s) {
        Set set{Tensor(gpu, descriptor), makeOptimizer(optimizerName, nextId++)};
        set.weights.copyFromAsync(hostWeights, stream);
        set.optimizer->compile(set.weights, stream);
        std::optional<Tensor> gradient = set.optimizer->getWeightsGradient();
        if (!gradient.has_value()) throw std::runtime_error("the optimizer has no dense gradient tensor");
        gradient.value().copyFromAsync(hostGradient, stream);
        if (s == 0) {
            const uint64_t elementBytes = dataTypeSize(dtype);
            bytesPerUpdate = 2 * elements * elementBytes + elements * dataTypeSize(gradient.value().getDataType());
            for (const std::string& name : set.optimizer->getOptimizerParameterNames()) {
                if (name == "weights") continue;
                const Tensor state = set.optimizer->getOptimizerParameterTensor(name);
                bytesPerUpdate += 2 * state.getTotalNumElements() * dataTypeSize(state.getDataType());
                const DataType stateDType = state.getDataType();
                states += (states.empty() ? "" : " ") + name + ":" +
                          (stateDType == DataType::BF16       ? "bf16"
                           : stateDType == DataType::FP16     ? "fp16"
                           : stateDType == DataType::FP32     ? "fp32"
                           : stateDType == DataType::FP8_E4M3 ? "fp8_e4m3"
                           : stateDType == DataType::FP8_E5M2 ? "fp8_e5m2"
                                                              : "other");
            }
            setCount = std::clamp<uint64_t>((opts.poolBytes + bytesPerUpdate - 1) / bytesPerUpdate, 1, static_cast<uint64_t>(opts.maxSets));
        }
        sets.push_back(std::move(set));
    }
    stream.synchronize();

    auto updateEverySet = [&]() {
        for (Set& set : sets) set.optimizer->updateWeights(/*batchSize=*/32);
    };
    for (int w = 0; w < opts.warmup; ++w) updateEverySet();
    stream.synchronize();

    cudaEvent_t start;
    cudaEvent_t stop;
    checkCuda(cudaEventCreate(&start), "create event");
    checkCuda(cudaEventCreate(&stop), "create event");
    std::vector<double> sampleUs;
    for (int s = 0; s < opts.samples; ++s) {
        checkCuda(cudaEventRecord(start, stream.getStream()), "record start");
        updateEverySet();
        checkCuda(cudaEventRecord(stop, stream.getStream()), "record stop");
        checkCuda(cudaEventSynchronize(stop), "synchronize stop");
        float ms = 0.0f;
        checkCuda(cudaEventElapsedTime(&ms, start, stop), "elapsed time");
        sampleUs.push_back(1000.0 * static_cast<double>(ms) / static_cast<double>(sets.size()));
    }
    checkCuda(cudaEventDestroy(start), "destroy event");
    checkCuda(cudaEventDestroy(stop), "destroy event");
    std::sort(sampleUs.begin(), sampleUs.end());

    Tensor check(cpu, descriptor);
    check.copyFromAsync(sets.front().weights, stream);
    stream.synchronize();
    if (const uint64_t bad = nonFiniteCount(check); bad != 0) {
        throw std::runtime_error(optimizerName + " " + dtypeName + ": " + std::to_string(bad) + " weights are not finite");
    }

    return Result{optimizerName, dtypeName, "default", elements, static_cast<int>(sets.size()), bytesPerUpdate, sampleUs[sampleUs.size() / 2], states.empty() ? "-" : states};
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options opts = parseOptions(argc, argv);
        ScopedGpu scopedGpu(0);
        cudaDeviceProp prop{};
        checkCuda(cudaGetDeviceProperties(&prop, 0), "device properties");
        std::cerr << "GPU 0: " << prop.name << " l2_bytes=" << prop.l2CacheSize << '\n';

        Stream stream(TensorPlacement(TensorPlacement::MemDevices::GPU, 0));
        std::vector<Result> results;
        // The setting is read when an optimizer is compiled, so each case sets it before compiling its sets.
        std::vector<std::string> roundings;
        if (opts.rounding == "both") roundings = {"stochastic", "nearest"};
        else if (opts.rounding == "on") roundings = {"stochastic"};
        else if (opts.rounding == "off") roundings = {"nearest"};
        else roundings = {"default"};
        auto applyRounding = [](const std::string& rounding) {
            thor::rounding::resetStochasticRounding();
            if (rounding == "default") return;
            for (DataType d : {DataType::BF16, DataType::FP16, DataType::FP8_E4M3, DataType::FP8_E5M2}) {
                thor::rounding::setStochasticRounding(d, rounding == "stochastic");
            }
        };

        std::printf("%-9s %-8s %-10s %11s %5s %12s %8s  %s\n", "optimizer", "dtype", "rounding", "elements", "sets", "us/update", "TB/s", "state");
        for (const std::string& optimizer : opts.optimizers) {
            for (uint64_t elements : opts.elements) {
                for (const std::string& dtype : opts.dtypes) {
                    for (const std::string& rounding : roundings) {
                        applyRounding(rounding);
                        Result r = runCase(opts, optimizer, dtype, elements, stream);
                        r.rounding = rounding;
                        std::printf("%-9s %-8s %-10s %11llu %5d %12.2f %8.3f  %s\n",
                                    r.optimizer.c_str(),
                                    r.dtype.c_str(),
                                    r.rounding.c_str(),
                                    static_cast<unsigned long long>(r.elements),
                                    r.sets,
                                    r.us,
                                    static_cast<double>(r.bytes) / (r.us * 1e6),
                                    r.states.c_str());
                        std::fflush(stdout);
                        results.push_back(r);
                    }
                }
            }
        }
        thor::rounding::resetStochasticRounding();

        // Stochastic against nearest, the same case in this build: what stochastic rounding costs the update.
        if (opts.rounding == "both") {
            std::map<std::tuple<std::string, std::string, uint64_t>, std::map<std::string, double>> byRounding;
            for (const Result& r : results) byRounding[{r.optimizer, r.dtype, r.elements}][r.rounding] = r.us;
            std::printf("\n%-9s %-8s %11s %20s\n", "optimizer", "dtype", "elements", "stochastic/nearest");
            for (const auto& [key, times] : byRounding) {
                std::printf("%-9s %-8s %11llu %20.3f\n",
                            std::get<0>(key).c_str(),
                            std::get<1>(key).c_str(),
                            static_cast<unsigned long long>(std::get<2>(key)),
                            times.at("stochastic") / times.at("nearest"));
            }
        }

        // BF16 (stochastic rounding by default) against FP16 (rounding to nearest by default), the same bytes.
        std::map<std::pair<std::string, uint64_t>, std::map<std::string, double>> byCase;
        for (const Result& r : results)
            if (r.rounding == "default") byCase[{r.optimizer, r.elements}][r.dtype] = r.us;
        bool header = false;
        for (const auto& [key, times] : byCase) {
            if (!times.contains("bf16") || !times.contains("fp16")) continue;
            if (!header) {
                std::printf("\n%-9s %11s %12s\n", "optimizer", "elements", "bf16/fp16");
                header = true;
            }
            std::printf("%-9s %11llu %12.3f\n", key.first.c_str(), static_cast<unsigned long long>(key.second), times.at("bf16") / times.at("fp16"));
        }

        if (!opts.csv.empty()) {
            std::ofstream out(opts.csv);
            out << "optimizer,dtype,elements,sets,bytes_per_update,us_per_update,tb_per_s,states,rounding\n";
            for (const Result& r : results) {
                out << r.optimizer << ',' << r.dtype << ',' << r.elements << ',' << r.sets << ',' << r.bytes << ',' << r.us << ','
                    << static_cast<double>(r.bytes) / (r.us * 1e6) << ',' << r.states << ',' << r.rounding << '\n';
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "thor_optimizer_update_benchmark: " << e.what() << '\n';
        return 1;
    }
}

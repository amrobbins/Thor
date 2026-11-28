// Categorical cross-entropy with dense labels: the fused loss on the logits (launchCategoricalCrossEntropyWithLogits),
// which the CategoricalCrossEntropy layer runs, against cuDNN's softmax and a device copy. (The loss on probabilities,
// cuDNN softmax then the one-hot kernel, was the baseline until 1705, which deleted it: 1686's log has its numbers.)
//
// Variants, each the median us per launch and TB/s on the bytes that variant moves as it stands:
//   softmax  cudnnSoftmaxForward (accurate, channel mode) logits -> probabilities: 2 x rows x classes x P.
//   copy     a device copy of the logits: 2 x rows x classes x P.
//   fused-train  launchCategoricalCrossEntropyWithLogits with the gradient: logits and labels read, the gradient and one
//            loss a row written: rows x classes x (P + L + P) + rows x Lo. Labels in the logits' type or FP32 (other
//            --labels: not run).
//   fused-eval   the same launch without the gradient: rows x classes x (P + L) + rows x Lo.
//   fused-train-p, fused-eval-p  the same two launches also storing softmax(logits) into the probabilities tensor (the
//            kernels of their own that a launch given one runs): rows x classes x P more written. What the loss costs
//            when its predictions output is used.
// P, L and Lo are the sizes of the probability, label and loss types (--dtypes, --labels, --loss).
// The fused launch's kernel form is printed after its time (1p / 2p: single / two-pass, sr: the short-row form, v:
// vectors a thread (sr: elements a lane), w: threads a row, x: rows a block, g: blocks, r: blocks of that kernel
// resident); --vecs, --threads-per-row, --block-threads, --grid, --two-pass and --short-rows 0|1|2 (the launch's
// choice, forced, never) override it. With --short-rows 1, --threads-per-row sets the short-row form's lanes a row.
//
// A sample is `sets` launches back to back between two events, each on its own tensors; the reported time is the
// sample over the sets, the median of the samples. Labels are one-hot of a pseudo-random class a row. The fused
// variants are checked against a host softmax in double of the stored logits: the gradient within 2e-5 of its two
// terms plus its storage's rounding, the row's loss within 2e-5 plus its storage's rounding.
//
// Options: --rows a,b (default 256,2048,16384), --classes a,b (default 10,100,1000,4096,32768), --dtypes fp16,bf16,fp32
// (default fp16,fp32; no cuDNN softmax for bf16), --labels same|fp16|fp32|uint8 (default same: the probability type), --loss fp32|fp16 (default
// fp32, the layer's default), --loss-scaling n (default 1: the kernel without scales), --variants
// softmax,copy,fused-train,fused-eval,fused-train-p,fused-eval-p, --vecs 1|2|4, --threads-per-row n, --block-threads n, --grid n,
// --two-pass, --short-rows n, --samples n, --warmup n, --pool-bytes n, --max-sets n, --max-bytes n (default 20 GiB), --no-verify,
// --csv path (--csv-append), --label text.

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/LowPrecisionFloat.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/TensorOperations/Loss/CategoricalCrossEntropyWithLogitsLoss.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cudnn.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using namespace ThorImplementation;

namespace {

struct Options {
    std::vector<uint64_t> rows{256, 2048, 16384};
    std::vector<uint64_t> classes{10, 100, 1000, 4096, 32768};
    std::vector<std::string> dtypes{"fp16", "fp32"};
    std::string labels = "same";
    std::string loss = "fp32";
    uint32_t lossScaling = 1;
    std::vector<std::string> variants{"softmax", "copy", "fused-train", "fused-eval", "fused-train-p", "fused-eval-p"};
    CategoricalCrossEntropyWithLogitsTuning tuning;
    int samples = 20;
    int warmup = 3;
    uint64_t poolBytes = 1ULL << 30;
    int maxSets = 64;
    uint64_t maxBytes = 20ULL << 30;
    bool verify = true;
    std::string csv;
    bool csvAppend = false;
    std::string label = "default";
};

std::vector<std::string> split(const std::string& raw) {
    std::vector<std::string> out;
    std::stringstream ss(raw);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(arg + " takes a value");
            return argv[++i];
        };
        auto numbers = [&]() {
            std::vector<uint64_t> out;
            for (const std::string& s : split(value())) out.push_back(std::stoull(s));
            return out;
        };
        if (arg == "--rows") {
            o.rows = numbers();
        } else if (arg == "--classes") {
            o.classes = numbers();
        } else if (arg == "--dtypes") {
            o.dtypes = split(value());
            for (const std::string& d : o.dtypes) {
                if (d != "fp16" && d != "bf16" && d != "fp32") throw std::invalid_argument("--dtypes takes fp16, bf16, fp32");
            }
        } else if (arg == "--labels") {
            o.labels = value();
            if (o.labels != "same" && o.labels != "fp16" && o.labels != "fp32" && o.labels != "uint8") {
                throw std::invalid_argument("--labels takes same, fp16, fp32, uint8");
            }
        } else if (arg == "--loss") {
            o.loss = value();
            if (o.loss != "fp32" && o.loss != "fp16") throw std::invalid_argument("--loss takes fp32, fp16");
        } else if (arg == "--loss-scaling") {
            o.lossScaling = static_cast<uint32_t>(std::stoul(value()));
        } else if (arg == "--variants") {
            o.variants = split(value());
            for (const std::string& v : o.variants) {
                if (v != "softmax" && v != "copy" && v != "fused-train" && v != "fused-eval" &&
                    v != "fused-train-p" && v != "fused-eval-p") {
                    throw std::invalid_argument("--variants takes softmax, copy, fused-train, fused-eval, fused-train-p, fused-eval-p");
                }
            }
        } else if (arg == "--vecs") {
            o.tuning.vecs = static_cast<uint32_t>(std::stoul(value()));
        } else if (arg == "--threads-per-row") {
            o.tuning.threadsPerRow = static_cast<uint32_t>(std::stoul(value()));
        } else if (arg == "--block-threads") {
            o.tuning.blockThreads = static_cast<uint32_t>(std::stoul(value()));
        } else if (arg == "--grid") {
            o.tuning.gridBlocks = static_cast<uint32_t>(std::stoul(value()));
        } else if (arg == "--two-pass") {
            o.tuning.twoPass = true;
        } else if (arg == "--short-rows") {
            o.tuning.shortRows = static_cast<uint32_t>(std::stoul(value()));
            if (o.tuning.shortRows > 2) throw std::invalid_argument("--short-rows takes 0 (the launch's choice), 1 (forced), 2 (never)");
        } else if (arg == "--samples") {
            o.samples = std::stoi(value());
        } else if (arg == "--warmup") {
            o.warmup = std::stoi(value());
        } else if (arg == "--pool-bytes") {
            o.poolBytes = std::stoull(value());
        } else if (arg == "--max-sets") {
            o.maxSets = std::stoi(value());
        } else if (arg == "--max-bytes") {
            o.maxBytes = std::stoull(value());
        } else if (arg == "--no-verify") {
            o.verify = false;
        } else if (arg == "--csv") {
            o.csv = value();
        } else if (arg == "--csv-append") {
            o.csvAppend = true;
        } else if (arg == "--label") {
            o.label = value();
        } else {
            throw std::invalid_argument(
                "usage: thor_cross_entropy_benchmark [--rows a,b] [--classes a,b] [--dtypes fp16,bf16,fp32] "
                "[--labels same|fp16|fp32|uint8] [--loss fp32|fp16] [--loss-scaling n] "
                "[--variants softmax,copy,fused-train,fused-eval,fused-train-p,fused-eval-p] [--vecs 1|2|4] [--threads-per-row n] "
                "[--block-threads n] [--grid n] [--two-pass] [--short-rows 0|1|2] [--samples n] [--warmup n] [--pool-bytes n] [--max-sets n] "
                "[--max-bytes n] [--no-verify] [--csv path] [--csv-append] [--label text]");
        }
    }
    if (o.samples < 1 || o.warmup < 0 || o.maxSets < 1 || o.lossScaling < 1) {
        throw std::invalid_argument("bad --samples, --warmup, --max-sets or --loss-scaling");
    }
    return o;
}

// Storage types: a name, the conversion to and from float, and the rounding of a stored value: `relative` x its
// magnitude (half a unit in the last place), never less than `floor`.
template <typename T>
struct Element;
template <>
struct Element<float> {
    static constexpr DataType dtype = DataType::FP32;
    static constexpr const char* name = "fp32";
    static constexpr double relative = 0x1p-24;
    static constexpr double floor = 1e-44;
    static float toFloat(float v) { return v; }
    static float fromFloat(float v) { return v; }
};
template <>
struct Element<half> {
    static constexpr DataType dtype = DataType::FP16;
    static constexpr const char* name = "fp16";
    static constexpr double relative = 0x1p-11;
    static constexpr double floor = 0x1p-25;
    static float toFloat(half v) { return __half2float(v); }
    static half fromFloat(float v) { return __float2half_rn(v); }
};
template <>
struct Element<__nv_bfloat16> {
    static constexpr DataType dtype = DataType::BF16;
    static constexpr const char* name = "bf16";
    static constexpr double relative = 0x1p-8;
    static constexpr double floor = 0x1p-134;
    static float toFloat(__nv_bfloat16 v) { return __bfloat162float(v); }
    static __nv_bfloat16 fromFloat(float v) { return __float2bfloat16_rn(v); }
};
template <>
struct Element<uint8_t> {
    static constexpr DataType dtype = DataType::UINT8;
    static constexpr const char* name = "uint8";
    static constexpr double relative = 0.0;
    static constexpr double floor = 0.0;
    static float toFloat(uint8_t v) { return static_cast<float>(v); }
    static uint8_t fromFloat(float v) { return static_cast<uint8_t>(v); }
};

uint64_t splitmix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
float noise(uint64_t seed, uint64_t i) {
    const uint64_t h = splitmix(seed * 0x2545F4914F6CDD1DULL + i);
    const float a = static_cast<float>(h >> 40) * 0x1p-24f;
    const float b = static_cast<float>((h >> 16) & 0xFFFFFF) * 0x1p-24f;
    return (a + b - 1.0f) * 1.7320508f;
}
// Logit (row, class): in [-5.2, 5.2].
float logitValue(uint64_t element) { return 3.0f * noise(7, element); }
uint32_t labelValue(uint64_t row, uint64_t classes) { return static_cast<uint32_t>(splitmix(row * 0x9FB21C651E98DF25ULL + 5) % classes); }

TensorPlacement gpuPlacement() { return TensorPlacement(TensorPlacement::MemDevices::GPU, 0); }

struct Set {
    Tensor logits;
    Tensor probabilities;
    Tensor labels;       // one-hot, L
    Tensor gradient;     // [rows, classes], P
    Tensor rowLoss;      // [rows], Lo (the fused variants)
};

struct Result {
    std::string variant;
    bool ran = false;
    double median = 0, p10 = 0, p90 = 0, bytes = 0, tbps = 0;
    uint64_t gradientMismatches = 0;
    uint64_t lossMismatches = 0;
    std::string check = "-";
    std::string kernel = "-";  // the fused variants' kernel form
};

struct CudnnSoftmax {
    cudnnTensorDescriptor_t descriptor = nullptr;
    CudnnSoftmax(uint64_t rows, uint64_t classes, cudnnDataType_t dataType) {
        CUDNN_CHECK(cudnnCreateTensorDescriptor(&descriptor));
        CUDNN_CHECK(cudnnSetTensor4dDescriptor(descriptor, CUDNN_TENSOR_NCHW, dataType, static_cast<int>(rows),
                                               static_cast<int>(classes), 1, 1));
    }
    CudnnSoftmax(const CudnnSoftmax&) = delete;
    CudnnSoftmax& operator=(const CudnnSoftmax&) = delete;
    ~CudnnSoftmax() {
        if (descriptor != nullptr) (void)cudnnDestroyTensorDescriptor(descriptor);
    }
    void run(Set& set, Stream& stream) const {
        static constexpr float alpha = 1.0f;
        static constexpr float beta = 0.0f;
        CUDNN_CHECK(cudnnSoftmaxForward(stream.getCudnnHandle(), CUDNN_SOFTMAX_ACCURATE, CUDNN_SOFTMAX_MODE_CHANNEL, &alpha,
                                        descriptor, set.logits.getMemPtr(), &beta, descriptor, set.probabilities.getMemPtr()));
    }
};

// Checks the fused launch's loss a row, (withGradient) its gradient and (withProbabilities) its probabilities of set 0
// against a host softmax in double of the stored logits. Before the launch the outputs were filled with 0xFF bytes, so
// an element the kernel skipped fails. A wrong probability counts with the gradient mismatches.
template <typename P, typename Lo>
void checkFused(const Set& set, const std::vector<P>& logits, uint64_t rows, uint64_t classes, bool withGradient, bool withProbabilities,
                float lossScale, float gradientScale, Stream& stream, Result& r) {
    stream.synchronize();
    const uint64_t elements = rows * classes;
    std::vector<Lo> loss(rows);
    std::vector<P> gradient(withGradient ? elements : 0);
    CUDA_CHECK(cudaMemcpy(loss.data(), set.rowLoss.getMemPtr(), rows * sizeof(Lo), cudaMemcpyDeviceToHost));
    if (withGradient) CUDA_CHECK(cudaMemcpy(gradient.data(), set.gradient.getMemPtr(), elements * sizeof(P), cudaMemcpyDeviceToHost));
    std::vector<P> stored(withProbabilities ? elements : 0);
    if (withProbabilities) CUDA_CHECK(cudaMemcpy(stored.data(), set.probabilities.getMemPtr(), elements * sizeof(P), cudaMemcpyDeviceToHost));
    uint64_t gradientMismatches = 0, lossMismatches = 0;
    int64_t firstRow = -1;
#pragma omp parallel for schedule(static) reduction(+ : gradientMismatches, lossMismatches)
    for (int64_t row = 0; row < static_cast<int64_t>(rows); ++row) {
        const uint64_t base = static_cast<uint64_t>(row) * classes;
        const uint32_t label = labelValue(static_cast<uint64_t>(row), classes);
        double rowMax = -std::numeric_limits<double>::infinity();
        for (uint64_t c = 0; c < classes; ++c) rowMax = std::max(rowMax, static_cast<double>(Element<P>::toFloat(logits[base + c])));
        double sum = 0.0;
        for (uint64_t c = 0; c < classes; ++c) sum += std::exp(static_cast<double>(Element<P>::toFloat(logits[base + c])) - rowMax);
        const double wantLoss = (std::log(sum) + rowMax - static_cast<double>(Element<P>::toFloat(logits[base + label]))) * lossScale;
        const double gotLoss = static_cast<double>(Element<Lo>::toFloat(loss[row]));
        uint64_t bad = 0;
        if (!(std::abs(gotLoss - wantLoss) <= std::abs(wantLoss) * (Element<Lo>::relative * 1.05 + 2e-5) + 2e-5)) {
            ++lossMismatches;
            ++bad;
        }
        if (withGradient) {
            for (uint64_t c = 0; c < classes; ++c) {
                const double p = std::exp(static_cast<double>(Element<P>::toFloat(logits[base + c])) - rowMax) / sum;
                const double y = c == label ? 1.0 : 0.0;
                const double want = (p - y) * gradientScale;
                const double got = static_cast<double>(Element<P>::toFloat(gradient[base + c]));
                const double tolerance = (p + y) * std::abs(gradientScale) * (Element<P>::relative * 1.05 + 2e-5) + Element<P>::floor * 1.05;
                if (!(std::abs(got - want) <= tolerance)) {
                    ++gradientMismatches;
                    ++bad;
                }
            }
        }
        if (withProbabilities) {
            for (uint64_t c = 0; c < classes; ++c) {
                const double p = std::exp(static_cast<double>(Element<P>::toFloat(logits[base + c])) - rowMax) / sum;
                const double got = static_cast<double>(Element<P>::toFloat(stored[base + c]));
                if (!(std::abs(got - p) <= p * (Element<P>::relative * 1.05 + 2e-5) + Element<P>::floor * 1.05)) {
                    ++gradientMismatches;
                    ++bad;
                }
            }
        }
        if (bad != 0) {
#pragma omp critical
            if (firstRow < 0 || row < firstRow) firstRow = row;
        }
    }
    if (firstRow >= 0) {
        std::fprintf(stderr, "%s rows %llu classes %llu: first mismatch in row %lld\n", r.variant.c_str(), static_cast<unsigned long long>(rows),
                     static_cast<unsigned long long>(classes), static_cast<long long>(firstRow));
    }
    r.gradientMismatches = gradientMismatches;
    r.lossMismatches = lossMismatches;
    r.check = gradientMismatches == 0 && lossMismatches == 0 ? "ok" : "FAIL";
}

template <typename P, typename L, typename Lo>
void runCase(const Options& o, uint64_t rows, uint64_t classes, Stream& stream, std::ostream* csv) {
    const uint64_t elements = rows * classes;
    const uint64_t pBytes = elements * sizeof(P);
    const uint64_t setBytes = elements * (3 * sizeof(P) + sizeof(L)) + rows * sizeof(Lo);
    const int sets = static_cast<int>(std::clamp<uint64_t>(o.poolBytes / setBytes + 1, 1, static_cast<uint64_t>(o.maxSets)));
    cudaStream_t s = stream.getStream();

    std::printf("%-4s labels %-5s loss %-4s rows %-6llu classes %-6llu sets %-2d:", Element<P>::name, Element<L>::name, Element<Lo>::name,
                static_cast<unsigned long long>(rows), static_cast<unsigned long long>(classes), sets);
    size_t freeBytes = 0, totalBytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&freeBytes, &totalBytes));
    const uint64_t neededBytes = static_cast<uint64_t>(sets) * setBytes;
    if (neededBytes > o.maxBytes || neededBytes + (512ULL << 20) > freeBytes) {
        std::printf("  skipped (%.1f GiB needed, %.1f GiB free, --max-bytes %.1f GiB)\n", static_cast<double>(neededBytes) / (1ULL << 30),
                    static_cast<double>(freeBytes) / (1ULL << 30), static_cast<double>(o.maxBytes) / (1ULL << 30));
        std::fflush(stdout);
        return;
    }

    std::vector<Set> pool(sets);
    const std::vector<uint64_t> dims{rows, classes};
    for (Set& set : pool) {
        set.logits = Tensor(gpuPlacement(), TensorDescriptor(Element<P>::dtype, dims));
        set.probabilities = Tensor(gpuPlacement(), TensorDescriptor(Element<P>::dtype, dims));
        set.labels = Tensor(gpuPlacement(), TensorDescriptor(Element<L>::dtype, dims));
        set.gradient = Tensor(gpuPlacement(), TensorDescriptor(Element<P>::dtype, dims));
        set.rowLoss = Tensor(gpuPlacement(), TensorDescriptor(Element<Lo>::dtype, std::vector<uint64_t>{rows}));
    }
    // Set 0 from the host; the other sets are device copies of it. The probabilities and the logits are kept for the checks.
    std::vector<P> probabilities(elements);
    std::vector<P> logits(elements);
    {
        std::vector<L> labels(elements);
#pragma omp parallel for schedule(static)
        for (int64_t row = 0; row < static_cast<int64_t>(rows); ++row) {
            const uint64_t base = static_cast<uint64_t>(row) * classes;
            double rowMax = -std::numeric_limits<double>::infinity();
            for (uint64_t c = 0; c < classes; ++c) {
                const float z = Element<P>::toFloat(ThorLowPrecision::castToStorage<P>(logitValue(base + c)));
                logits[base + c] = ThorLowPrecision::castToStorage<P>(z);
                rowMax = std::max(rowMax, static_cast<double>(z));
            }
            double sum = 0.0;
            for (uint64_t c = 0; c < classes; ++c) sum += std::exp(static_cast<double>(Element<P>::toFloat(logits[base + c])) - rowMax);
            const uint32_t label = labelValue(static_cast<uint64_t>(row), classes);
            for (uint64_t c = 0; c < classes; ++c) {
                const double p = std::exp(static_cast<double>(Element<P>::toFloat(logits[base + c])) - rowMax) / sum;
                probabilities[base + c] = ThorLowPrecision::castToStorage<P>(static_cast<float>(p));
                labels[base + c] = Element<L>::fromFloat(c == label ? 1.0f : 0.0f);
            }
        }
        // On the benchmark's stream, so the device copies below (and the launches) are ordered behind them: a host copy
        // on the default stream may still be landing when it returns, and this stream does not wait for that one.
        CUDA_CHECK(cudaMemcpyAsync(pool[0].logits.getMemPtr(), logits.data(), pBytes, cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(pool[0].probabilities.getMemPtr(), probabilities.data(), pBytes, cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(pool[0].labels.getMemPtr(), labels.data(), elements * sizeof(L), cudaMemcpyHostToDevice, s));
        stream.synchronize();
    }
    for (int i = 1; i < sets; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(pool[i].logits.getMemPtr(), pool[0].logits.getMemPtr(), pBytes, cudaMemcpyDeviceToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(pool[i].probabilities.getMemPtr(), pool[0].probabilities.getMemPtr(), pBytes, cudaMemcpyDeviceToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(pool[i].labels.getMemPtr(), pool[0].labels.getMemPtr(), elements * sizeof(L), cudaMemcpyDeviceToDevice, s));
    }
    stream.synchronize();

    const float lossScale = 1.0f;
    const float gradientScale = static_cast<float>(o.lossScaling);
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    auto timeLaunches = [&](Result& r, const auto& launch) {
        std::vector<double> times;
        for (int sample = 0; sample < o.warmup + o.samples; ++sample) {
            CUDA_CHECK(cudaEventRecord(start, s));
            for (Set& set : pool) launch(set);
            CUDA_CHECK(cudaEventRecord(stop, s));
            CUDA_CHECK(cudaEventSynchronize(stop));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            if (sample >= o.warmup) times.push_back(static_cast<double>(ms) * 1000.0 / sets);
        }
        std::sort(times.begin(), times.end());
        r.median = times[times.size() / 2];
        r.p10 = times[times.size() / 10];
        r.p90 = times[times.size() * 9 / 10];
        r.ran = true;
        r.tbps = r.bytes / (r.median * 1e6);
    };
    // The fused launch: logits and labels in, the gradient and one loss a row out.
    auto fusedArgs = [&](Set& set, bool gradient, bool writeProbabilities) {
        CategoricalCrossEntropyWithLogitsArgs args;
        args.logits = set.logits.getMemPtr();
        args.logitsDataType = Element<P>::dtype;
        args.labels = set.labels.getMemPtr();
        args.labelsDataType = Element<L>::dtype;
        args.gradient = gradient ? set.gradient.getMemPtr() : nullptr;
        args.probabilities = writeProbabilities ? set.probabilities.getMemPtr() : nullptr;
        args.loss = set.rowLoss.getMemPtr();
        args.lossDataType = Element<Lo>::dtype;
        args.rows = rows;
        args.classes = classes;
        args.gradientScale = gradientScale;
        args.lossScale = lossScale;
        return args;
    };
    auto fused = [&](Set& set, bool gradient, bool writeProbabilities) {
        launchCategoricalCrossEntropyWithLogits(fusedArgs(set, gradient, writeProbabilities), stream, o.tuning);
    };
    auto fusedForm = [&](bool gradient, bool writeProbabilities) {
        const CategoricalCrossEntropyWithLogitsLaunchShape shape =
            categoricalCrossEntropyWithLogitsLaunchShape(fusedArgs(pool[0], gradient, writeProbabilities), 0, o.tuning);
        return std::string(shape.shortRows ? "sr" : (shape.singlePass ? "1p" : "2p")) + " v" + std::to_string(shape.vecs) + " w" + std::to_string(shape.threadsPerRow) + " x" +
               std::to_string(shape.rowsPerBlock) + " g" + std::to_string(shape.gridBlocks) + " r" + std::to_string(shape.residentBlocks);
    };
    auto checkFirstFused = [&](Result& r, bool gradient, bool writeProbabilities) {
        if (!o.verify) return;
        CUDA_CHECK(cudaMemsetAsync(pool[0].rowLoss.getMemPtr(), 0xFF, rows * sizeof(Lo), s));
        CUDA_CHECK(cudaMemsetAsync(pool[0].gradient.getMemPtr(), 0xFF, pBytes, s));
        if (writeProbabilities) {
            CUDA_CHECK(cudaMemsetAsync(pool[0].probabilities.getMemPtr(), 0xFF, pBytes, s));
        }
        fused(pool[0], gradient, writeProbabilities);
        checkFused<P, Lo>(pool[0], logits, rows, classes, gradient, writeProbabilities, lossScale, gradientScale, stream, r);
    };
    const bool fusedRuns = std::is_same_v<P, L> || std::is_same_v<L, float>;  // labels in the logits' type or FP32

    const auto wanted = [&](const char* v) { return std::find(o.variants.begin(), o.variants.end(), v) != o.variants.end(); };
    const double n = static_cast<double>(elements);
    std::vector<Result> results;
    std::optional<CudnnSoftmax> softmax;
    try {
        if (elements > static_cast<uint64_t>(std::numeric_limits<int>::max())) throw std::runtime_error("more than 2^31 - 1 elements");
        if (std::is_same_v<P, __nv_bfloat16>) throw std::runtime_error("no BF16 softmax asked of cuDNN");
        softmax.emplace(rows, classes, std::is_same_v<P, half> ? CUDNN_DATA_HALF : CUDNN_DATA_FLOAT);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rows %llu classes %llu: cuDNN softmax not run: %s\n", static_cast<unsigned long long>(rows),
                     static_cast<unsigned long long>(classes), e.what());
    }
    if (wanted("softmax") && softmax.has_value()) {
        Result r;
        r.variant = "softmax";
        r.bytes = 2.0 * n * sizeof(P);
        timeLaunches(r, [&](Set& set) { softmax->run(set, stream); });
        results.push_back(r);
    }
    if (wanted("copy")) {
        Result r;
        r.variant = "copy";
        r.bytes = 2.0 * n * sizeof(P);
        timeLaunches(r, [&](Set& set) {
            CUDA_CHECK(cudaMemcpyAsync(set.gradient.getMemPtr(), set.logits.getMemPtr(), pBytes, cudaMemcpyDeviceToDevice, s));
        });
        results.push_back(r);
    }
    if (wanted("fused-train") && fusedRuns) {
        Result r;
        r.variant = "fused-train";
        r.bytes = n * (2.0 * sizeof(P) + sizeof(L)) + static_cast<double>(rows) * sizeof(Lo);
        r.kernel = fusedForm(true, false);
        checkFirstFused(r, true, false);
        timeLaunches(r, [&](Set& set) { fused(set, true, false); });
        results.push_back(r);
    }
    if (wanted("fused-eval") && fusedRuns) {
        Result r;
        r.variant = "fused-eval";
        r.bytes = n * (sizeof(P) + sizeof(L)) + static_cast<double>(rows) * sizeof(Lo);
        r.kernel = fusedForm(false, false);
        checkFirstFused(r, false, false);
        timeLaunches(r, [&](Set& set) { fused(set, false, false); });
        results.push_back(r);
    }
    // Last: these overwrite every set's probabilities.
    if (wanted("fused-train-p") && fusedRuns) {
        Result r;
        r.variant = "fused-train-p";
        r.bytes = n * (3.0 * sizeof(P) + sizeof(L)) + static_cast<double>(rows) * sizeof(Lo);
        r.kernel = fusedForm(true, true);
        checkFirstFused(r, true, true);
        timeLaunches(r, [&](Set& set) { fused(set, true, true); });
        results.push_back(r);
    }
    if (wanted("fused-eval-p") && fusedRuns) {
        Result r;
        r.variant = "fused-eval-p";
        r.bytes = n * (2.0 * sizeof(P) + sizeof(L)) + static_cast<double>(rows) * sizeof(Lo);
        r.kernel = fusedForm(false, true);
        checkFirstFused(r, false, true);
        timeLaunches(r, [&](Set& set) { fused(set, false, true); });
        results.push_back(r);
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    for (const Result& r : results) {
        if (r.check == "-") {
            std::printf("  %s %.1f us %.3f TB/s", r.variant.c_str(), r.median, r.tbps);
        } else {
            std::printf("  %s %.1f us %.3f TB/s [%s]", r.variant.c_str(), r.median, r.tbps, r.check.c_str());
        }
        if (r.kernel != "-") std::printf(" (%s)", r.kernel.c_str());
    }
    std::printf("\n");
    std::fflush(stdout);
    if (csv != nullptr) {
        for (const Result& r : results) {
            *csv << o.label << ',' << r.variant << ',' << Element<P>::name << ',' << Element<L>::name << ',' << Element<Lo>::name << ','
                 << o.lossScaling << ',' << rows << ',' << classes << ',' << sets << ',' << r.median << ',' << r.p10 << ',' << r.p90 << ','
                 << static_cast<uint64_t>(r.bytes) << ',' << r.tbps << ',' << r.gradientMismatches << ',' << r.lossMismatches << ','
                 << r.check << ',' << r.kernel << '\n';
        }
        csv->flush();
    }
}

template <typename P, typename L>
void runWithLoss(const Options& o, uint64_t rows, uint64_t classes, Stream& stream, std::ostream* csv) {
    if (o.loss == "fp16") {
        runCase<P, L, half>(o, rows, classes, stream, csv);
    } else {
        runCase<P, L, float>(o, rows, classes, stream, csv);
    }
}

template <typename P>
void runWithLabels(const Options& o, uint64_t rows, uint64_t classes, Stream& stream, std::ostream* csv) {
    if (o.labels == "same") {
        runWithLoss<P, P>(o, rows, classes, stream, csv);
    } else if (o.labels == "fp16") {
        runWithLoss<P, half>(o, rows, classes, stream, csv);
    } else if (o.labels == "fp32") {
        runWithLoss<P, float>(o, rows, classes, stream, csv);
    } else {
        runWithLoss<P, uint8_t>(o, rows, classes, stream, csv);
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options o = parse(argc, argv);
        ScopedGpu scopedGpu(0);
        Stream stream(0);
        std::ofstream csvFile;
        if (!o.csv.empty()) {
            bool header = true;
            if (o.csvAppend) {
                std::ifstream existing(o.csv);
                header = !existing.good() || existing.peek() == std::ifstream::traits_type::eof();
            }
            csvFile.open(o.csv, o.csvAppend ? std::ios::app : std::ios::trunc);
            if (header) {
                csvFile << "label,variant,probabilities,labels,loss,loss_scaling,rows,classes,sets,median_us,p10_us,p90_us,bytes,tbps,"
                           "gradient_mismatches,loss_mismatches,check,kernel\n";
            }
        }
        std::printf("# %s\n", o.label.c_str());
        std::ostream* csv = o.csv.empty() ? nullptr : &csvFile;
        for (const std::string& dtype : o.dtypes) {
            for (const uint64_t classes : o.classes) {
                for (const uint64_t rows : o.rows) {
                    // The kernels take uint32 rows and classes and index the elements in uint32.
                    if (rows == 0 || classes < 2 || rows * classes > 0xFFFFFFFFull) {
                        throw std::invalid_argument("rows x classes must be 2 to 2^32 - 1 (the kernels index in uint32)");
                    }
                    if (dtype == "fp16") {
                        runWithLabels<half>(o, rows, classes, stream, csv);
                    } else if (dtype == "bf16") {
                        runWithLabels<__nv_bfloat16>(o, rows, classes, stream, csv);
                    } else {
                        runWithLabels<float>(o, rows, classes, stream, csv);
                    }
                }
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "cross-entropy benchmark failed: " << e.what() << '\n';
        return 1;
    }
}

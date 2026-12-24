// Sparse categorical cross-entropy with logits (launchSparseCategoricalCrossEntropyWithLogits: the loss of
// SparseCategoricalCrossEntropy, dense and ragged; for a language model rows = tokens and classes = the vocabulary)
// against a device copy of the logits and against cuDNN's softmax.
//
// Variants, each the median us per launch and TB/s:
//   train  loss [rows] and gradient [rows, classes] = (softmax(logits) - one_hot(label)) x scale. TB/s on the bytes an
//          ideal kernel moves: the logits read once and the gradient written once, 2 x rows x classes x element size.
//   eval   the loss alone (no gradient): TB/s on the logits read once.
//   train-p, eval-p  the same launches also storing softmax(logits) into a probabilities tensor (the kernels of their
//          own that a launch given one runs): one more tensor written, so TB/s on 3 x and 2 x rows x classes x element
//          size. Not in the default variants: asking for either adds a third tensor to every set.
//   copy   a device copy of the logits into the gradient tensor: the same 2 x rows x classes x element size.
//   softmax  launchSoftmaxOfLogits (the probabilities alone, the kernel an inference placement runs for a
//          cross-entropy loss's predictions) from the logits into the gradient tensor: the same bytes; checked like the
//          probabilities of train-p, its form printed like train's.
//   cudnn  cudnnSoftmaxForward (accurate, channel mode) from the logits into the gradient tensor: softmax only, no loss,
//          no label, no scale. The same bytes. "n/a" when cuDNN refuses the shape or dtype; not asked for tensors of
//          more than 2^31 - 1 elements.
// With --active-percent below 100 the ragged entry runs (a device active count; rows past it are neither read nor
// written) and train / eval TB/s count the active rows only. With --ignore-percent above 0 that share of the rows has
// the ignore label (loss 0, gradient 0); TB/s still counts every row. --label-smoothing x (0 .. 1, default 0) runs the
// labeled variants with that epsilon (the softmax variant has no label, so none).
//
// train and eval print the kernel form the launch chose: "1p" (rows held in registers: one exp an element) or "2p" (wide
// rows read twice), vN (16-byte vectors a thread holds / reads a step), tN (threads a row), xN (rows a block), gN (blocks;
// rN: blocks of this kernel the GPU runs at once). The tuning options override those choices for every case
// (--vecs 1|2|4, --threads-per-row n, --block-threads n, --grid n, --two-pass; the form ends in "cap" where the
// 40-register FP32 one-vector kernel runs); a case the tuning does not fit prints n/a. "sr" is the short-row form
// (--short-rows 0|1|2: the launch's choice, forced, never; vN there is the elements a lane holds, and with
// --short-rows 1 --threads-per-row n sets its lanes a row).
//
// A sample is `sets` launches back to back between two events, each on its own tensors (so a launch does not find its
// logits in L2 when the sets together are larger than L2); the reported time is the sample over the sets, the median
// of the samples. train and eval are checked once per case against a host reference in double precision (every row;
// --verify-rows n checks n evenly spaced rows): the loss within 1e-4, a gradient element within the rounding of its
// storage type plus 2e-4 relative, and nothing written past the active rows. train-p and eval-p also have every
// probability checked the same way (ignored rows included: they get their softmax too).
//
// Cases needing more device memory than --max-bytes, or than is free, are skipped. The default grid includes
// 32768 x 151936 FP16 (18.6 GiB), which has more than 2^32 logits.
//
// Options: --rows a,b (default 2048,8192,32768), --classes a,b (default 256,4096,32768,151936), --dtypes fp16,bf16,fp32
// (default fp16,fp32), --variants train,eval,copy,softmax,cudnn,train-p,eval-p (default the first five), --active-percent a,b (default 100), --ignore-percent n
// (default 0), --label-smoothing x (default 0), --samples n, --warmup n, --pool-bytes n (the sets together are at least this, default 1 GiB),
// --max-sets n, --max-bytes n (default 20 GiB), --verify-rows n (default 0: all), --no-verify, --csv path
// (--csv-append: add to it), --label text (a column of the csv), and the tuning options above.

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/LowPrecisionFloat.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/TensorOperations/Loss/SparseCategoricalCrossEntropyWithLogitsLoss.h"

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
#include <vector>

using namespace ThorImplementation;

namespace {

struct Options {
    std::vector<uint64_t> rows{2048, 8192, 32768};
    std::vector<uint64_t> classes{256, 4096, 32768, 151936};
    std::vector<std::string> dtypes{"fp16", "fp32"};
    std::vector<std::string> variants{"train", "eval", "copy", "softmax", "cudnn"};
    std::vector<uint64_t> activePercent{100};
    uint64_t ignorePercent = 0;
    float labelSmoothing = 0.0f;
    int samples = 20;
    int warmup = 3;
    uint64_t poolBytes = 1ULL << 30;
    int maxSets = 64;
    uint64_t maxBytes = 20ULL << 30;
    uint64_t verifyRows = 0;
    bool verify = true;
    std::string csv;
    bool csvAppend = false;
    std::string label = "default";
    SparseCategoricalCrossEntropyWithLogitsTuning tuning;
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
        } else if (arg == "--variants") {
            o.variants = split(value());
            for (const std::string& v : o.variants) {
                if (v != "train" && v != "eval" && v != "copy" && v != "softmax" && v != "cudnn" && v != "train-p" && v != "eval-p") {
                    throw std::invalid_argument("--variants takes train, eval, copy, softmax, cudnn, train-p, eval-p");
                }
            }
        } else if (arg == "--active-percent") {
            o.activePercent = numbers();
            for (const uint64_t p : o.activePercent) {
                if (p < 1 || p > 100) throw std::invalid_argument("--active-percent takes 1 to 100");
            }
        } else if (arg == "--ignore-percent") {
            o.ignorePercent = std::stoull(value());
            if (o.ignorePercent > 100) throw std::invalid_argument("--ignore-percent takes 0 to 100");
        } else if (arg == "--label-smoothing") {
            o.labelSmoothing = std::stof(value());
            if (!(o.labelSmoothing >= 0.0f && o.labelSmoothing <= 1.0f)) throw std::invalid_argument("--label-smoothing takes 0 to 1");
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
        } else if (arg == "--verify-rows") {
            o.verifyRows = std::stoull(value());
        } else if (arg == "--no-verify") {
            o.verify = false;
        } else if (arg == "--csv") {
            o.csv = value();
        } else if (arg == "--csv-append") {
            o.csvAppend = true;
        } else if (arg == "--label") {
            o.label = value();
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
        } else {
            throw std::invalid_argument(
                "usage: thor_sparse_cross_entropy_benchmark [--rows a,b] [--classes a,b] [--dtypes fp16,bf16,fp32] "
"[--variants train,eval,copy,softmax,cudnn,train-p,eval-p] [--active-percent a,b] [--ignore-percent n] [--label-smoothing x] [--samples n] [--warmup n] "
                "[--pool-bytes n] [--max-sets n] [--max-bytes n] [--verify-rows n] [--no-verify] [--csv path] [--csv-append] "
                "[--label text] [--vecs 1|2|4] [--threads-per-row n] [--block-threads n] [--grid n] [--two-pass] [--short-rows 0|1|2]");
        }
    }
    if (o.samples < 1 || o.warmup < 0 || o.maxSets < 1) throw std::invalid_argument("bad --samples, --warmup or --max-sets");
    return o;
}

// Logit types: the Thor dtype, a name, the conversion to float, and how far a stored gradient may be from the exact
// one: `relative` x its magnitude (half a unit in the last place) and never less than `floor` (half the spacing of the
// smallest values the type holds: FP16 gradients below 6.1e-5 are subnormal).
template <typename T>
struct Element;
template <>
struct Element<float> {
    static constexpr DataType dtype = DataType::FP32;
    static constexpr const char* name = "fp32";
    static constexpr double relative = 0.0;
    static constexpr double floor = 1e-30;
    static float toFloat(float v) { return v; }
};
template <>
struct Element<half> {
    static constexpr DataType dtype = DataType::FP16;
    static constexpr const char* name = "fp16";
    static constexpr double relative = 0x1p-11;
    static constexpr double floor = 0x1p-25;
    static float toFloat(half v) { return __half2float(v); }
};

template <>
struct Element<__nv_bfloat16> {
    static constexpr DataType dtype = DataType::BF16;
    static constexpr const char* name = "bf16";
    static constexpr double relative = 0x1p-8;
    static constexpr double floor = 1e-30;
    static float toFloat(__nv_bfloat16 v) { return __bfloat162float(v); }
};

// Deterministic pseudo-random values: a hash of (seed, index), two uniforms summed, in [-1.73, 1.73].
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

// Logit (row, class) as stored: in [-5.2, 5.2], standard deviation 2.1. Regenerated for the check, so no host copy of
// the logits is kept.
template <typename T>
T logitValue(uint64_t element) {
    return ThorLowPrecision::castToStorage<T>(3.0f * noise(7, element));
}

// A row's label; the ignore label (the class count, which is not a class) for ignorePercent of the rows.
uint32_t labelValue(uint64_t row, uint64_t classes, uint64_t ignorePercent) {
    if (splitmix(row * 0xD1B54A32D192ED03ULL + 11) % 100 < ignorePercent) return static_cast<uint32_t>(classes);
    return static_cast<uint32_t>(splitmix(row * 0x9FB21C651E98DF25ULL + 5) % classes);
}

TensorPlacement gpuPlacement() { return TensorPlacement(TensorPlacement::MemDevices::GPU, 0); }

struct Set {
    Tensor logits;
    Tensor gradient;
    Tensor labels;
    Tensor loss;
    std::optional<Tensor> probabilities;  // only when a variant that writes them is asked for
};

struct Result {
    std::string variant;
    std::string form;  // the kernel form a loss launch chose
    SparseCategoricalCrossEntropyWithLogitsLaunchShape shape;
    bool ran = false;
    double median = 0, p10 = 0, p90 = 0, tbps = 0;
    uint64_t gradientMismatches = 0;
    uint64_t lossMismatches = 0;
    uint64_t probabilityMismatches = 0;
    std::string check = "-";
};

// Checks set's loss (with checkLoss) and, with checkGradient, its gradient and, with checkProbabilities, its
// probabilities against the host reference, a chunk of rows at a time. Before the launch the outputs were filled with
// 0xFF bytes: rows past activeRows must still hold them.
template <typename T>
void checkResult(const Options& o,
                 const Set& set,
                 uint64_t rows,
                 uint64_t classes,
                 uint64_t activeRows,
                 bool checkGradient,
                 bool checkProbabilities,
                 Stream& stream,
                 Result& r,
                 bool checkLoss = true) {
    const double epsilon = checkLoss ? static_cast<double>(o.labelSmoothing) : 0.0;  // the softmax variant has no label
    stream.synchronize();
    std::vector<float> loss(rows);
    CUDA_CHECK(cudaMemcpy(loss.data(), set.loss.getMemPtr(), rows * sizeof(float), cudaMemcpyDeviceToHost));

    const uint64_t rowBytes = classes * sizeof(T);
    const uint64_t chunkRows = std::max<uint64_t>(1, (256ULL << 20) / rowBytes);
    const uint64_t step = (o.verifyRows == 0 || o.verifyRows >= rows) ? 1 : rows / o.verifyRows;
    std::vector<T> gradient(checkGradient ? chunkRows * classes : 0);
    const uint8_t* deviceGradient = static_cast<const uint8_t*>(set.gradient.getMemPtr());
    std::vector<T> probabilities(checkProbabilities ? chunkRows * classes : 0);
    const uint8_t* deviceProbabilities = checkProbabilities ? static_cast<const uint8_t*>(set.probabilities.value().getMemPtr()) : nullptr;

    uint64_t gradientMismatches = 0;
    uint64_t lossMismatches = 0;
    uint64_t probabilityMismatches = 0;
    int64_t firstRow = -1;
    int64_t firstClass = -1;
    double firstGot = 0, firstWant = 0;
    for (uint64_t chunkStart = 0; chunkStart < rows; chunkStart += chunkRows) {
        const uint64_t chunkEnd = std::min(rows, chunkStart + chunkRows);
        if (checkGradient) {
            CUDA_CHECK(cudaMemcpy(gradient.data(), deviceGradient + chunkStart * rowBytes, (chunkEnd - chunkStart) * rowBytes,
                                  cudaMemcpyDeviceToHost));
        }
        if (checkProbabilities) {
            CUDA_CHECK(cudaMemcpy(probabilities.data(), deviceProbabilities + chunkStart * rowBytes, (chunkEnd - chunkStart) * rowBytes,
                                  cudaMemcpyDeviceToHost));
        }
#pragma omp parallel reduction(+ : gradientMismatches, lossMismatches, probabilityMismatches)
        {
            std::vector<double> z(classes);
#pragma omp for schedule(dynamic, 4)
            for (int64_t row = static_cast<int64_t>(chunkStart); row < static_cast<int64_t>(chunkEnd); ++row) {
                if (static_cast<uint64_t>(row) % step != 0 && static_cast<uint64_t>(row) + 1 != rows) continue;
                const T* got = checkGradient ? gradient.data() + (static_cast<uint64_t>(row) - chunkStart) * classes : nullptr;
                const T* gotProbabilities =
                    checkProbabilities ? probabilities.data() + (static_cast<uint64_t>(row) - chunkStart) * classes : nullptr;
                auto report = [&](int64_t column, double gotValue, double wantValue) {
#pragma omp critical
                    if (firstRow < 0 || row < firstRow) {
                        firstRow = row;
                        firstClass = column;
                        firstGot = gotValue;
                        firstWant = wantValue;
                    }
                };
                if (static_cast<uint64_t>(row) >= activeRows) {
                    uint32_t lossBits;
                    std::memcpy(&lossBits, &loss[row], sizeof(lossBits));
                    if (checkLoss && lossBits != 0xFFFFFFFFu) {
                        ++lossMismatches;
                        report(-1, loss[row], std::numeric_limits<double>::quiet_NaN());
                    }
                    if (checkGradient) {
                        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(got);
                        for (uint64_t b = 0; b < rowBytes; ++b) {
                            if (bytes[b] != 0xFF) {
                                ++gradientMismatches;
                                report(static_cast<int64_t>(b / sizeof(T)), Element<T>::toFloat(got[b / sizeof(T)]),
                                       std::numeric_limits<double>::quiet_NaN());
                                break;
                            }
                        }
                    }
                    if (checkProbabilities) {
                        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(gotProbabilities);
                        for (uint64_t b = 0; b < rowBytes; ++b) {
                            if (bytes[b] != 0xFF) {
                                ++probabilityMismatches;
                                report(static_cast<int64_t>(b / sizeof(T)), Element<T>::toFloat(gotProbabilities[b / sizeof(T)]),
                                       std::numeric_limits<double>::quiet_NaN());
                                break;
                            }
                        }
                    }
                    continue;
                }
                const uint32_t label = labelValue(static_cast<uint64_t>(row), classes, o.ignorePercent);
                const bool valid = label < classes;
                double wantLoss = 0.0;
                double rowMax = -std::numeric_limits<double>::infinity();
                double sum = 0.0;
                double sumLogits = 0.0;  // label smoothing: the row's sum of logits
                if (valid || checkProbabilities) {  // an ignored row has its softmax stored too
                    const uint64_t base = static_cast<uint64_t>(row) * classes;
                    for (uint64_t c = 0; c < classes; ++c) {
                        z[c] = static_cast<double>(Element<T>::toFloat(logitValue<T>(base + c)));
                        rowMax = std::max(rowMax, z[c]);
                        sumLogits += z[c];
                    }
                    for (uint64_t c = 0; c < classes; ++c) {
                        z[c] = std::exp(z[c] - rowMax);
                        sum += z[c];
                    }
                    // Smoothed: (1 - epsilon)(log S + M - z_label) + epsilon mean_c (log S + M - z_c).
                    const double labelTerm = std::log(sum) + rowMax - static_cast<double>(Element<T>::toFloat(logitValue<T>(base + label)));
                    const double meanTerm = std::log(sum) + rowMax - sumLogits / static_cast<double>(classes);
                    if (valid) wantLoss = (1.0 - epsilon) * labelTerm + epsilon * meanTerm;
                }
                if (checkProbabilities) {
                    for (uint64_t c = 0; c < classes; ++c) {
                        const double want = z[c] / sum;
                        const double gotValue = static_cast<double>(Element<T>::toFloat(gotProbabilities[c]));
                        if (!(std::abs(gotValue - want) <= want * (Element<T>::relative * 1.05 + 2e-4) + Element<T>::floor * 1.05)) {
                            ++probabilityMismatches;
                            report(static_cast<int64_t>(c), gotValue, want);
                        }
                    }
                }
                if (checkLoss && !(std::abs(static_cast<double>(loss[row]) - wantLoss) <= 1e-4 * std::abs(wantLoss) + 1e-5)) {
                    ++lossMismatches;
                    report(-1, loss[row], wantLoss);
                }
                if (!checkGradient) continue;
                for (uint64_t c = 0; c < classes; ++c) {
                    const double offTarget = epsilon / static_cast<double>(classes);
                    const double want = valid ? z[c] / sum - (c == label ? 1.0 - epsilon + offTarget : offTarget) : 0.0;
                    const double gotValue = static_cast<double>(Element<T>::toFloat(got[c]));
                    // At the label the gradient is softmax - target: its error is the softmax's, relative to 1; elsewhere
                    // relative to the softmax and the target.
                    const double magnitude = c == label ? 1.0 : z[c] / sum + offTarget;
                    const double tolerance = magnitude * (Element<T>::relative * 1.05 + 2e-4) + Element<T>::floor * 1.05;
                    if (!(std::abs(gotValue - want) <= tolerance)) {
                        ++gradientMismatches;
                        report(static_cast<int64_t>(c), gotValue, want);
                    }
                }
            }
        }
    }
    if (firstRow >= 0) {
        if (firstClass >= 0) {
            std::fprintf(stderr, "%s %s rows %llu classes %llu: first mismatch at row %lld class %lld: got %g, want %g\n",
                         Element<T>::name, r.variant.c_str(), static_cast<unsigned long long>(rows),
                         static_cast<unsigned long long>(classes), static_cast<long long>(firstRow),
                         static_cast<long long>(firstClass), firstGot, firstWant);
        } else {
            std::fprintf(stderr, "%s %s rows %llu classes %llu: first mismatch at row %lld: loss %g, want %g\n", Element<T>::name,
                         r.variant.c_str(), static_cast<unsigned long long>(rows), static_cast<unsigned long long>(classes),
                         static_cast<long long>(firstRow), firstGot, firstWant);
        }
    }
    r.gradientMismatches = gradientMismatches;
    r.lossMismatches = lossMismatches;
    r.probabilityMismatches = probabilityMismatches;
    r.check = gradientMismatches == 0 && lossMismatches == 0 && probabilityMismatches == 0 ? "ok" : "FAIL";
}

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
                                        descriptor, set.logits.getMemPtr(), &beta, descriptor, set.gradient.getMemPtr()));
    }
};

template <typename T>
void runCase(const Options& o, uint64_t rows, uint64_t classes, uint64_t activePercent, Stream& stream, std::ostream* csv) {
    const DataType dtype = Element<T>::dtype;
    const uint64_t elements = rows * classes;
    const uint64_t tensorBytes = elements * sizeof(T);
    const auto wanted = [&](const char* v) { return std::find(o.variants.begin(), o.variants.end(), v) != o.variants.end(); };
    const bool probabilitiesWanted = wanted("train-p") || wanted("eval-p");
    const uint64_t setBytes = (probabilitiesWanted ? 3 : 2) * tensorBytes + rows * (sizeof(uint32_t) + sizeof(float));
    const int sets = static_cast<int>(std::clamp<uint64_t>(o.poolBytes / setBytes + 1, 1, static_cast<uint64_t>(o.maxSets)));
    const uint64_t activeRows = std::max<uint64_t>(1, rows * activePercent / 100);
    const bool ragged = activePercent != 100;
    cudaStream_t s = stream.getStream();

    std::printf("%-5s rows %-6llu classes %-6llu active %3llu%% sets %-2d:", Element<T>::name, static_cast<unsigned long long>(rows),
                static_cast<unsigned long long>(classes), static_cast<unsigned long long>(activePercent), sets);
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
    for (Set& set : pool) {
        set.logits = Tensor(gpuPlacement(), TensorDescriptor(dtype, std::vector<uint64_t>{rows, classes}));
        set.gradient = Tensor(gpuPlacement(), TensorDescriptor(dtype, std::vector<uint64_t>{rows, classes}));
        set.labels = Tensor(gpuPlacement(), TensorDescriptor(DataType::UINT32, std::vector<uint64_t>{rows}));
        set.loss = Tensor(gpuPlacement(), TensorDescriptor(DataType::FP32, std::vector<uint64_t>{rows}));
        if (probabilitiesWanted) set.probabilities = Tensor(gpuPlacement(), TensorDescriptor(dtype, std::vector<uint64_t>{rows, classes}));
    }
    // Set 0 from the host, a chunk of rows at a time; the other sets are device copies of it.
    {
        const uint64_t chunkRows = std::max<uint64_t>(1, (256ULL << 20) / (classes * sizeof(T)));
        std::vector<T> chunk(chunkRows * classes);
        uint8_t* deviceLogits = static_cast<uint8_t*>(pool[0].logits.getMemPtr());
        for (uint64_t chunkStart = 0; chunkStart < rows; chunkStart += chunkRows) {
            const uint64_t chunkElements = (std::min(rows, chunkStart + chunkRows) - chunkStart) * classes;
            const uint64_t base = chunkStart * classes;
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < static_cast<int64_t>(chunkElements); ++i) chunk[i] = logitValue<T>(base + static_cast<uint64_t>(i));
            // On the benchmark's stream (as the label and count copies below), so the device copies and launches that
            // follow are ordered behind them: a host copy on the default stream may still be landing when it returns.
            CUDA_CHECK(cudaMemcpyAsync(deviceLogits + base * sizeof(T), chunk.data(), chunkElements * sizeof(T), cudaMemcpyHostToDevice, s));
            stream.synchronize();
        }
        std::vector<uint32_t> labels(rows);
        for (uint64_t row = 0; row < rows; ++row) labels[row] = labelValue(row, classes, o.ignorePercent);
        CUDA_CHECK(cudaMemcpyAsync(pool[0].labels.getMemPtr(), labels.data(), rows * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
        stream.synchronize();
    }
    for (int i = 1; i < sets; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(pool[i].logits.getMemPtr(), pool[0].logits.getMemPtr(), tensorBytes, cudaMemcpyDeviceToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(pool[i].labels.getMemPtr(), pool[0].labels.getMemPtr(), rows * sizeof(uint32_t),
                                   cudaMemcpyDeviceToDevice, s));
    }
    Tensor activeCount(gpuPlacement(), TensorDescriptor(DataType::UINT32, std::vector<uint64_t>{1}));
    {
        const uint32_t count = static_cast<uint32_t>(activeRows);
        CUDA_CHECK(cudaMemcpyAsync(activeCount.getMemPtr(), &count, sizeof(count), cudaMemcpyHostToDevice, s));
        stream.synchronize();
    }
    stream.synchronize();

    auto argsOf = [&](Set& set, bool gradient, bool probabilities) {
        SparseCategoricalCrossEntropyWithLogitsArgs args;
        args.logits = set.logits.getMemPtr();
        args.logitsDataType = dtype;
        args.gradient = gradient ? set.gradient.getMemPtr() : nullptr;
        args.probabilities = probabilities ? set.probabilities.value().getMemPtr() : nullptr;
        args.labels = set.labels.getMemPtr();
        args.loss = set.loss.getMemPtr<float>();
        if (ragged) args.activeRowCount = activeCount.getMemPtr();
        args.rows = rows;
        args.classes = classes;
        if (o.ignorePercent > 0) args.ignoreIndex = static_cast<uint32_t>(classes);
        args.labelSmoothing = o.labelSmoothing;
        return args;
    };
    auto launchLoss = [&](Set& set, bool gradient, bool probabilities) {
        launchSparseCategoricalCrossEntropyWithLogits(argsOf(set, gradient, probabilities), stream, o.tuning);
    };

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
    };
    auto formOf = [](const SparseCategoricalCrossEntropyWithLogitsLaunchShape& shape) {
        char form[96];
        std::snprintf(form, sizeof(form), "%s v%u t%u x%u g%u r%u%s", shape.shortRows ? "sr" : (shape.singlePass ? "1p" : "2p"), shape.vecs,
                      shape.threadsPerRow,
                      shape.rowsPerBlock, shape.gridBlocks, shape.residentBlocks, shape.registerCapped ? " cap" : "");
        return std::string(form);
    };
    // The loss variants: fill the outputs with 0xFF bytes, run once on set 0 and check, then time. A tuning that does
    // not fit the case (the launch refuses it) leaves the variant not run.
    auto measureLoss = [&](Result& r, bool gradient, bool probabilities = false) {
        try {
            r.shape = sparseCategoricalCrossEntropyWithLogitsLaunchShape(argsOf(pool[0], gradient, probabilities), 0, o.tuning);
        } catch (const std::invalid_argument& e) {
            std::fprintf(stderr, "%s %s rows %llu classes %llu: not run: %s\n", Element<T>::name, r.variant.c_str(),
                         static_cast<unsigned long long>(rows), static_cast<unsigned long long>(classes), e.what());
            return;
        }
        r.form = formOf(r.shape);
        if (o.verify) {
            CUDA_CHECK(cudaMemsetAsync(pool[0].gradient.getMemPtr(), 0xFF, tensorBytes, s));
            CUDA_CHECK(cudaMemsetAsync(pool[0].loss.getMemPtr(), 0xFF, rows * sizeof(float), s));
            if (probabilities) {
                CUDA_CHECK(cudaMemsetAsync(pool[0].probabilities.value().getMemPtr(), 0xFF, tensorBytes, s));
            }
            launchLoss(pool[0], gradient, probabilities);
            checkResult<T>(o, pool[0], rows, classes, ragged ? activeRows : rows, gradient, probabilities, stream, r);
        }
        timeLaunches(r, [&](Set& set) { launchLoss(set, gradient, probabilities); });
    };

    const double activeBytes = static_cast<double>((ragged ? activeRows : rows) * classes * sizeof(T));
    std::vector<Result> results;
    if (wanted("train")) {
        Result r;
        r.variant = "train";
        measureLoss(r, true);
        if (r.ran) r.tbps = 2.0 * activeBytes / (r.median * 1e6);
        results.push_back(r);
    }
    if (wanted("eval")) {
        Result r;
        r.variant = "eval";
        measureLoss(r, false);
        if (r.ran) r.tbps = activeBytes / (r.median * 1e6);
        results.push_back(r);
    }
    if (wanted("train-p")) {
        Result r;
        r.variant = "train-p";
        measureLoss(r, true, true);
        if (r.ran) r.tbps = 3.0 * activeBytes / (r.median * 1e6);
        results.push_back(r);
    }
    if (wanted("eval-p")) {
        Result r;
        r.variant = "eval-p";
        measureLoss(r, false, true);
        if (r.ran) r.tbps = 2.0 * activeBytes / (r.median * 1e6);
        results.push_back(r);
    }
    if (wanted("copy")) {
        Result r;
        r.variant = "copy";
        timeLaunches(r, [&](Set& set) {
            CUDA_CHECK(cudaMemcpyAsync(set.gradient.getMemPtr(), set.logits.getMemPtr(), tensorBytes, cudaMemcpyDeviceToDevice, s));
        });
        r.tbps = 2.0 * static_cast<double>(tensorBytes) / (r.median * 1e6);
        results.push_back(r);
    }
    if (wanted("softmax")) {
        Result r;
        r.variant = "softmax";
        auto softmaxArgsOf = [&](Set& set) {
            SoftmaxOfLogitsArgs args;
            args.logits = set.logits.getMemPtr();
            args.logitsDataType = dtype;
            args.probabilities = set.gradient.getMemPtr();
            if (ragged) args.activeRowCount = activeCount.getMemPtr();
            args.rows = rows;
            args.classes = classes;
            return args;
        };
        bool fits = true;
        try {
            r.shape = softmaxOfLogitsLaunchShape(softmaxArgsOf(pool[0]), 0, o.tuning);
        } catch (const std::invalid_argument& e) {
            std::fprintf(stderr, "%s softmax rows %llu classes %llu: not run: %s\n", Element<T>::name, static_cast<unsigned long long>(rows),
                         static_cast<unsigned long long>(classes), e.what());
            fits = false;
        }
        if (fits) {
            r.form = formOf(r.shape);
            if (o.verify) {
                CUDA_CHECK(cudaMemsetAsync(pool[0].gradient.getMemPtr(), 0xFF, tensorBytes, s));
                launchSoftmaxOfLogits(softmaxArgsOf(pool[0]), stream, o.tuning);
                Set view = pool[0];
                view.probabilities = pool[0].gradient;  // where the softmax was stored
                checkResult<T>(o, view, rows, classes, ragged ? activeRows : rows, false, true, stream, r, false);
            }
            timeLaunches(r, [&](Set& set) { launchSoftmaxOfLogits(softmaxArgsOf(set), stream, o.tuning); });
            r.tbps = 2.0 * activeBytes / (r.median * 1e6);
        }
        results.push_back(r);
    }
    if (wanted("cudnn")) {
        Result r;
        r.variant = "cudnn";
        try {
            // cuDNN is not asked for tensors its int dimensions or (to be safe) an int element count cannot hold.
            if (elements > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
                throw std::runtime_error("more than 2^31 - 1 elements");
            }
            if (dtype == DataType::BF16) throw std::runtime_error("no BF16 softmax asked of cuDNN");
            const CudnnSoftmax softmax(rows, classes, dtype == DataType::FP16 ? CUDNN_DATA_HALF : CUDNN_DATA_FLOAT);
            softmax.run(pool[0], stream);
            stream.synchronize();
            timeLaunches(r, [&](Set& set) { softmax.run(set, stream); });
            r.tbps = 2.0 * static_cast<double>(tensorBytes) / (r.median * 1e6);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s rows %llu classes %llu: cuDNN softmax not run: %s\n", Element<T>::name,
                         static_cast<unsigned long long>(rows), static_cast<unsigned long long>(classes), e.what());
            (void)cudaGetLastError();
        }
        results.push_back(r);
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    for (const Result& r : results) {
        if (r.ran) {
            if (r.form.empty()) {
                std::printf("  %s %.1f us %.3f TB/s", r.variant.c_str(), r.median, r.tbps);
            } else {
                std::printf("  %s (%s) %.1f us %.3f TB/s [%s]", r.variant.c_str(), r.form.c_str(), r.median, r.tbps, r.check.c_str());
            }
        } else {
            std::printf("  %s n/a", r.variant.c_str());
        }
    }
    std::printf("\n");
    std::fflush(stdout);
    if (csv != nullptr) {
        for (const Result& r : results) {
            if (!r.ran) continue;
            *csv << o.label << ',' << r.variant << ',' << Element<T>::name << ',' << rows << ',' << classes << ',' << activePercent << ','
                 << o.ignorePercent << ',' << sets << ',' << r.median << ',' << r.p10 << ',' << r.p90 << ',' << r.tbps << ','
                 << r.gradientMismatches << ',' << r.lossMismatches << ',' << r.check << ',';
            if (r.form.empty()) {
                *csv << ",,,,,,";
            } else {
                *csv << (r.shape.shortRows ? "sr" : (r.shape.singlePass ? "1p" : "2p")) << ',' << r.shape.vecs << ',' << r.shape.threadsPerRow << ',' << r.shape.rowsPerBlock
                     << ',' << r.shape.blockThreads << ',' << r.shape.gridBlocks << ',' << r.shape.residentBlocks;
            }
            *csv << ',' << r.probabilityMismatches << ',' << (r.ran && !r.form.empty() ? (r.shape.registerCapped ? "1" : "0") : "") << ','
                 << o.labelSmoothing << '\n';
        }
        csv->flush();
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
                csvFile << "label,variant,dtype,rows,classes,active_percent,ignore_percent,sets,median_us,p10_us,p90_us,tbps,"
                           "gradient_mismatches,loss_mismatches,check,passes,vecs,threads_per_row,rows_per_block,block_threads,"
                           "grid_blocks,resident_blocks,probability_mismatches,register_capped,label_smoothing\n";
            }
        }
        std::printf("# %s\n", o.label.c_str());
        std::ostream* csv = o.csv.empty() ? nullptr : &csvFile;
        for (const std::string& dtype : o.dtypes) {
            for (const uint64_t classes : o.classes) {
                for (const uint64_t rows : o.rows) {
                    if (rows == 0 || classes < 2 || rows > std::numeric_limits<uint32_t>::max() || classes > 0x7FFFFFFEull) {
                        throw std::invalid_argument("--rows takes 1 to 2^32 - 1 and --classes 2 to 2^31 - 2");
                    }
                    for (const uint64_t activePercent : o.activePercent) {
                        if (dtype == "fp16") {
                            runCase<half>(o, rows, classes, activePercent, stream, csv);
                        } else if (dtype == "bf16") {
                            runCase<__nv_bfloat16>(o, rows, classes, activePercent, stream, csv);
                        } else {
                            runCase<float>(o, rows, classes, activePercent, stream, csv);
                        }
                    }
                }
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "sparse cross-entropy benchmark failed: " << e.what() << '\n';
        return 1;
    }
}

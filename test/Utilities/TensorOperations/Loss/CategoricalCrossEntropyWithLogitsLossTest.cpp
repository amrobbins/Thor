// The dense-label categorical cross-entropy kernel against a CPU reference in double: logit dtypes, row lengths (rows
// narrower than a warp, one warp, several warps, 512- and 1024-thread rows, lengths that are not a multiple of 16
// bytes, bases off a 16-byte boundary), every kernel form through the tuning, label rows (one-hot, smoothed, soft,
// several-hot, not summing to 1, all zero) in the logits' type and in FP32, loss dtypes, non-finite logits (-inf is a probability of 0; NaN, +inf or no
// finite logit make the row NaN), rows past the launch's count left alone, the loss alone, the probabilities output
// (with and without a gradient, and bit for bit the softmax alone, launchSoftmaxOfLogits, stores), bit-for-bit repeats,
// and one-hot rows against the sparse-label kernel. FP8 logits (E4M3, E5M2) with labels in their type or FP32: the
// gradient in FP8, the probabilities in FP16.

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/LowPrecisionFloat.h"
#include "Utilities/TensorOperations/Loss/CategoricalCrossEntropyWithLogitsLoss.h"
#include "Utilities/TensorOperations/Loss/SparseCategoricalCrossEntropyWithLogitsLoss.h"

#include "cuda_bf16.h"
#include "cuda_fp16.h"
#include "cuda_fp8.h"
#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

using DenseArgs = CategoricalCrossEntropyWithLogitsArgs;
using DenseTuning = CategoricalCrossEntropyWithLogitsTuning;
using DenseShape = CategoricalCrossEntropyWithLogitsLaunchShape;

constexpr uint8_t kDenseUntouched = 0xA5;

bool denseIsFp8(DataType t) { return t == DataType::FP8_E4M3 || t == DataType::FP8_E5M2; }
uint32_t denseBytesOf(DataType t) { return t == DataType::FP32 ? 4 : (denseIsFp8(t) ? 1 : 2); }
// Half a unit in the last place of a stored value, relative; and half the spacing of the smallest stored values.
double denseStorageRelative(DataType t) {
    if (t == DataType::FP8_E4M3) return 0x1p-4;
    if (t == DataType::FP8_E5M2) return 0x1p-3;
    return t == DataType::FP32 ? 0.0 : (t == DataType::FP16 ? 0x1p-11 : 0x1p-8);
}
double denseStorageFloor(DataType t) {
    if (t == DataType::FP8_E4M3) return 0x1p-10;
    if (t == DataType::FP8_E5M2) return 0x1p-17;
    return t == DataType::FP16 ? 0x1p-25 : 1e-37;
}
// The probabilities' type: the logits', FP16 for FP8 logits.
DataType denseProbabilityTypeOf(DataType logits) { return denseIsFp8(logits) ? DataType::FP16 : logits; }

void denseStore(DataType t, void* out, size_t i, float v) {
    if (t == DataType::FP32) {
        static_cast<float*>(out)[i] = v;
    } else if (t == DataType::FP16) {
        static_cast<__half*>(out)[i] = __float2half_rn(v);
    } else if (t == DataType::FP8_E4M3) {
        static_cast<__nv_fp8_e4m3*>(out)[i] = ThorLowPrecision::castToStorage<__nv_fp8_e4m3>(v);  // +-inf saturates to +-448
    } else if (t == DataType::FP8_E5M2) {
        static_cast<__nv_fp8_e5m2*>(out)[i] = ThorLowPrecision::castToStorage<__nv_fp8_e5m2>(v);
    } else {
        static_cast<__nv_bfloat16*>(out)[i] = __float2bfloat16_rn(v);
    }
}
float denseLoad(DataType t, const void* in, size_t i) {
    if (t == DataType::FP32) return static_cast<const float*>(in)[i];
    if (t == DataType::FP16) return __half2float(static_cast<const __half*>(in)[i]);
    if (t == DataType::FP8_E4M3) return static_cast<float>(static_cast<const __nv_fp8_e4m3*>(in)[i]);
    if (t == DataType::FP8_E5M2) return static_cast<float>(static_cast<const __nv_fp8_e5m2*>(in)[i]);
    return __bfloat162float(static_cast<const __nv_bfloat16*>(in)[i]);
}

uint64_t denseMix(uint64_t a, uint64_t b) {
    uint64_t h = (a + 1) * 0x9E3779B97F4A7C15ULL + b * 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 31;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 29;
    return h;
}
float denseUnit(uint64_t a, uint64_t b) { return static_cast<float>(denseMix(a, b) >> 40) * 0x1p-23f - 1.0f; }  // [-1, 1)

struct DenseSpec {
    DataType type = DataType::FP32;  // logits and gradient (and the probabilities)
    std::optional<DataType> labelsType;  // default: type; else FP32
    uint64_t rows = 1;
    uint64_t extraRows = 2;  // rows of the tensors past the launch's count: poisoned logits, nothing written
    uint32_t classes = 2;
    bool gradient = true;
    bool probabilities = false;  // the launch also stores softmax(logits)
    float gradientScale = 1.0f;
    float lossScale = 1.0f;
    uint32_t baseOffsetElements = 0;  // logits, labels and gradient all start this many elements into their tensors
    bool specialRows = true;          // rows with -inf, NaN, +inf, no finite logit, a wide spread
    bool oneHotOnly = false;
    DenseTuning tuning;
    uint64_t seed = 1;
    // Set: the launch is told every row of the tensors (rows + extraRows) and caps them at a device count of `rows` of
    // this type (UINT32 / UINT64), as packed ragged values with no host count launch.
    std::optional<DataType> deviceActiveRowsType;
};

struct DenseOutcome {
    DenseShape shape;
    std::vector<uint8_t> gradientBytes;
    std::vector<uint8_t> lossBytes;
    std::vector<uint8_t> probabilityBytes;
    uint64_t nanRows = 0;       // rows with a NaN or +inf logit or no finite logit
    uint64_t infiniteRows = 0;  // rows with a -inf logit under a label
    uint64_t zeroRows = 0;      // rows without label mass
};

const char* denseNameOf(DataType t) {
    switch (t) {
        case DataType::FP32:
            return "fp32";
        case DataType::FP16:
            return "fp16";
        case DataType::BF16:
            return "bf16";
        case DataType::FP8_E4M3:
            return "fp8_e4m3";
        case DataType::FP8_E5M2:
            return "fp8_e5m2";
        default:
            return "?";
    }
}

std::string describe(const DenseSpec& s, const DenseShape& shape) {
    std::ostringstream text;
    text << denseNameOf(s.type) << " labels " << denseNameOf(s.labelsType.value_or(s.type)) << " rows " << s.rows << " classes " << s.classes << " gradient " << s.gradient << " probabilities " << s.probabilities
        
         << " offset " << s.baseOffsetElements << " | " << (shape.singlePass ? "single-pass" : "two-pass") << " vecs " << shape.vecs << " threads/row "
         << shape.threadsPerRow << " rows/block " << shape.rowsPerBlock << " block " << shape.blockThreads << " grid " << shape.gridBlocks << " seed "
         << s.seed;
    return text.str();
}

// Builds the case, launches it and checks every output byte. Returns the outputs for repeat comparisons.
DenseOutcome runAndCheck(const DenseSpec& s) {
    DenseOutcome outcome;
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    Stream stream(0);
    const uint64_t rows = s.rows;
    const uint64_t allRows = rows + s.extraRows;
    const uint32_t C = s.classes;
    const uint32_t bytes = denseBytesOf(s.type);
    const DataType probabilityType = denseProbabilityTypeOf(s.type);
    const uint32_t probabilityBytes = denseBytesOf(probabilityType);
    const size_t probabilityOffsetBytes = static_cast<size_t>(s.baseOffsetElements) * probabilityBytes;  // the same element offset
    const DataType labelsType = s.labelsType.value_or(s.type);
    const uint32_t labelBytes = denseBytesOf(labelsType);
    const size_t labelOffsetBytes = static_cast<size_t>(s.baseOffsetElements) * labelBytes;  // the same element offset
    const uint32_t lossBytes = sizeof(float);  // the loss is FP32
    const size_t offsetBytes = static_cast<size_t>(s.baseOffsetElements) * bytes;

    // Host data, kept as the floats the stored bits decode to.
    std::vector<float> logits(allRows * C);
    std::vector<float> labels(allRows * C);
    std::vector<uint8_t> logitStorage((allRows * C + s.baseOffsetElements) * bytes, 0xFF);
    std::vector<uint8_t> labelStorage((allRows * C + s.baseOffsetElements) * labelBytes, 0xFF);
    void* const logitBase = logitStorage.data() + offsetBytes;
    void* const labelBase = labelStorage.data() + labelOffsetBytes;
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (uint64_t r = 0; r < allRows; ++r) {
        const uint64_t h = denseMix(s.seed * 1000 + 3, r);
        // Logit rows: 0 ordinary, 1 a few -inf, 2 a NaN, 3 a +inf, 4 no finite logit, 5 a wide spread, 6 all equal,
        // 7 NaN and +inf and -inf, 8 one finite logit.
        uint32_t kind = 0;
        if (s.specialRows && (h & 3u) == 0) kind = 1 + static_cast<uint32_t>((h >> 8) % 8);
        float* const z = logits.data() + r * C;
        for (uint32_t c = 0; c < C; ++c) {
            z[c] = 6.0f * denseUnit(s.seed * 7919 + r, c);
            if (kind == 5 && (denseMix(s.seed * 7919 + r + 9, c) & 7u) == 0) z[c] = 200.0f * denseUnit(s.seed * 7919 + r + 5, c);
            if (kind == 6) z[c] = 1.25f;
            if (kind == 4 || kind == 8) z[c] = -inf;
        }
        auto at = [&](uint64_t salt) { return static_cast<uint32_t>(denseMix(s.seed * 7919 + r + salt, 77) % C); };
        if (kind == 1) z[at(1)] = z[at(2)] = z[C - 1] = -inf;
        if (kind == 2) z[at(3)] = nan;
        if (kind == 3) z[at(4)] = inf;
        if (kind == 7) {
            z[at(5)] = nan;
            z[at(6)] = inf;
            z[0] = -inf;
        }
        if (kind == 8) z[at(7)] = 0.75f;
        if (r >= rows) {
            for (uint32_t c = 0; c < C; ++c) z[c] = nan;  // poison past the launch's rows
        }

        // Label rows: 0-5 one-hot (first / last / the -inf class of kind 1 / any), 6 smoothed, 7 soft, 8 two-hot,
        // 9 weights that do not sum to 1, 10 all zero, 11 one-hot of weight 3.
        float* const y = labels.data() + r * C;
        uint32_t labelKind = s.oneHotOnly ? static_cast<uint32_t>((h >> 12) % 6) : static_cast<uint32_t>((h >> 12) % 12);
        const uint32_t hot = labelKind == 0 ? 0 : (labelKind == 1 ? C - 1 : (labelKind == 2 ? at(1) : static_cast<uint32_t>((h >> 20) % C)));
        for (uint32_t c = 0; c < C; ++c) y[c] = 0.0f;
        if (labelKind <= 5) {
            y[hot] = 1.0f;
        } else if (labelKind == 6) {
            for (uint32_t c = 0; c < C; ++c) y[c] = 0.1f / static_cast<float>(C);
            y[hot] += 0.9f;
        } else if (labelKind == 7) {
            double sum = 0.0;
            for (uint32_t c = 0; c < C; ++c) sum += 1.0 + denseUnit(s.seed * 31 + r, c);
            for (uint32_t c = 0; c < C; ++c) y[c] = static_cast<float>((1.0 + denseUnit(s.seed * 31 + r, c)) / sum);
        } else if (labelKind == 8) {
            y[hot] = 0.5f;
            y[at(11)] += 0.5f;
        } else if (labelKind == 9) {
            for (uint32_t c = 0; c < C; ++c) y[c] = (denseMix(s.seed * 53 + r, c) & 3u) == 0 ? 0.75f : 0.0f;
        } else if (labelKind == 11) {
            y[hot] = 3.0f;
        }
        for (uint32_t c = 0; c < C; ++c) {
            denseStore(s.type, logitBase, r * C + c, z[c]);
            z[c] = denseLoad(s.type, logitBase, r * C + c);
            denseStore(labelsType, labelBase, r * C + c, y[c]);
            y[c] = denseLoad(labelsType, labelBase, r * C + c);
        }
    }

    // Device tensors (cudaMalloc-aligned); logits, labels and gradient may start baseOffsetElements in.
    const uint64_t elements = allRows * C + s.baseOffsetElements;
    Tensor logitsD(gpu, TensorDescriptor(s.type, std::vector<uint64_t>{elements}));
    Tensor labelsD(gpu, TensorDescriptor(labelsType, std::vector<uint64_t>{elements}));
    Tensor gradientD(gpu, TensorDescriptor(s.type, std::vector<uint64_t>{elements}));
    Tensor probabilitiesD(gpu, TensorDescriptor(probabilityType, std::vector<uint64_t>{elements}));
    Tensor lossD(gpu, TensorDescriptor(DataType::UINT8, std::vector<uint64_t>{allRows * lossBytes}));
    cudaStream_t cs = stream.getStream();
    EXPECT_EQ(cudaMemcpyAsync(logitsD.getMemPtr(), logitStorage.data(), logitStorage.size(), cudaMemcpyHostToDevice, cs), cudaSuccess);
    EXPECT_EQ(cudaMemcpyAsync(labelsD.getMemPtr(), labelStorage.data(), labelStorage.size(), cudaMemcpyHostToDevice, cs), cudaSuccess);
    EXPECT_EQ(cudaMemsetAsync(gradientD.getMemPtr(), kDenseUntouched, elements * bytes, cs), cudaSuccess);
    EXPECT_EQ(cudaMemsetAsync(probabilitiesD.getMemPtr(), kDenseUntouched, elements * probabilityBytes, cs), cudaSuccess);
    EXPECT_EQ(cudaMemsetAsync(lossD.getMemPtr(), kDenseUntouched, allRows * lossBytes, cs), cudaSuccess);

    DenseArgs args;
    args.logits = static_cast<const uint8_t*>(logitsD.getMemPtr()) + offsetBytes;
    args.logitsDataType = s.type;
    args.labels = static_cast<const uint8_t*>(labelsD.getMemPtr()) + labelOffsetBytes;
    args.labelsDataType = labelsType;
    args.gradient = s.gradient ? static_cast<uint8_t*>(gradientD.getMemPtr()) + offsetBytes : nullptr;
    args.probabilities = s.probabilities ? static_cast<uint8_t*>(probabilitiesD.getMemPtr()) + probabilityOffsetBytes : nullptr;
    args.loss = static_cast<float*>(lossD.getMemPtr());
    args.rows = rows;
    args.classes = C;
    args.gradientScale = s.gradientScale;
    args.lossScale = s.lossScale;
    Tensor activeRowsD(gpu, TensorDescriptor(DataType::UINT64, std::vector<uint64_t>{1}));
    if (s.deviceActiveRowsType.has_value()) {
        const uint64_t count64 = rows;
        const uint32_t count32 = static_cast<uint32_t>(rows);
        const bool is64 = s.deviceActiveRowsType.value() == DataType::UINT64;
        EXPECT_EQ(cudaMemcpyAsync(activeRowsD.getMemPtr(), is64 ? static_cast<const void*>(&count64) : static_cast<const void*>(&count32),
                                  is64 ? sizeof(count64) : sizeof(count32), cudaMemcpyHostToDevice, cs),
                  cudaSuccess);
        stream.synchronize();  // the host counts above go out of scope
        args.rows = allRows;
        args.activeRowCount = activeRowsD.getMemPtr();
        args.activeRowCountDataType = s.deviceActiveRowsType.value();
    }

    outcome.shape = categoricalCrossEntropyWithLogitsLaunchShape(args, 0, s.tuning);
    const std::string what = describe(s, outcome.shape);
    launchCategoricalCrossEntropyWithLogits(args, stream, s.tuning);
    stream.synchronize();

    outcome.gradientBytes.resize(elements * bytes);
    outcome.lossBytes.resize(allRows * lossBytes);
    outcome.probabilityBytes.resize(elements * probabilityBytes);
    EXPECT_EQ(cudaMemcpyAsync(outcome.probabilityBytes.data(), probabilitiesD.getMemPtr(), outcome.probabilityBytes.size(), cudaMemcpyDeviceToHost, stream.getStream()),
              cudaSuccess);
    EXPECT_EQ(cudaMemcpyAsync(outcome.gradientBytes.data(), gradientD.getMemPtr(), outcome.gradientBytes.size(), cudaMemcpyDeviceToHost, stream.getStream()), cudaSuccess);
    EXPECT_EQ(cudaMemcpyAsync(outcome.lossBytes.data(), lossD.getMemPtr(), outcome.lossBytes.size(), cudaMemcpyDeviceToHost, stream.getStream()), cudaSuccess);

    if (s.probabilities) {
        // The softmax alone, on the same logits with the same tuning: the same bits at every element of a row that is
        // not NaN (the dense-label kernel and the label-less one differ only in how a NaN row comes out NaN), nothing
        // past the rows.
        Tensor softmaxD(gpu, TensorDescriptor(probabilityType, std::vector<uint64_t>{elements}));
        EXPECT_EQ(cudaMemsetAsync(softmaxD.getMemPtr(), kDenseUntouched, elements * probabilityBytes, cs), cudaSuccess);
        SoftmaxOfLogitsArgs softmax;
        softmax.logits = args.logits;
        softmax.logitsDataType = s.type;
        softmax.probabilities = static_cast<uint8_t*>(softmaxD.getMemPtr()) + probabilityOffsetBytes;
        softmax.rows = rows;
        softmax.classes = C;
        SparseCategoricalCrossEntropyWithLogitsTuning tuning;
        tuning.vecs = s.tuning.vecs;
        tuning.threadsPerRow = s.tuning.threadsPerRow;
        tuning.blockThreads = s.tuning.blockThreads;
        tuning.gridBlocks = s.tuning.gridBlocks;
        tuning.twoPass = s.tuning.twoPass;
        tuning.shortRows = s.tuning.shortRows;
        launchSoftmaxOfLogits(softmax, stream, tuning);
        stream.synchronize();
        std::vector<uint8_t> softmaxBytes(elements * probabilityBytes);
        EXPECT_EQ(cudaMemcpyAsync(softmaxBytes.data(), softmaxD.getMemPtr(), softmaxBytes.size(), cudaMemcpyDeviceToHost, stream.getStream()), cudaSuccess);
        uint64_t differing = 0;
        uint64_t firstDiffering = 0;
        for (uint64_t e = 0; e < allRows * C; ++e) {
            const size_t at = probabilityOffsetBytes + e * probabilityBytes;
            bool same = std::memcmp(softmaxBytes.data() + at, outcome.probabilityBytes.data() + at, probabilityBytes) == 0;
            if (!same && e < rows * C) {
                same = std::isnan(denseLoad(probabilityType, outcome.probabilityBytes.data() + probabilityOffsetBytes, e)) &&
                       std::isnan(denseLoad(probabilityType, softmaxBytes.data() + probabilityOffsetBytes, e));
            }
            if (!same && differing++ == 0) firstDiffering = e;
        }
        EXPECT_TRUE(std::all_of(softmaxBytes.begin(), softmaxBytes.begin() + probabilityOffsetBytes, [](uint8_t b) { return b == kDenseUntouched; }));
        EXPECT_EQ(differing, 0u) << "softmax alone differs from the probabilities first at row " << firstDiffering / C << " class "
                                 << firstDiffering % C << "\n  " << describe(s, outcome.shape);
    }

    auto untouched = [](const uint8_t* b, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            if (b[i] != kDenseUntouched) return false;
        }
        return true;
    };
    const uint8_t* const gradientBase = outcome.gradientBytes.data() + offsetBytes;
    const uint8_t* const probabilityBase = outcome.probabilityBytes.data() + probabilityOffsetBytes;
    // Tolerances: the kernel's float arithmetic (expf within 2 ulp, sums of up to a few thousand terms) plus the
    // storage rounding.
    const double arithmetic = 2e-5;
    uint64_t failures = 0;
    auto fail = [&](const char* kind, uint64_t r, uint32_t c, double got, double want) {
        if (failures++ < 5) ADD_FAILURE() << kind << " at row " << r << " class " << c << ": got " << got << ", want " << want << "\n  " << what;
    };
    EXPECT_TRUE(untouched(outcome.gradientBytes.data(), offsetBytes)) << "bytes before the gradient written\n  " << what;
    EXPECT_TRUE(untouched(outcome.probabilityBytes.data(), probabilityOffsetBytes)) << "bytes before the probabilities written\n  " << what;
    if (!s.probabilities) EXPECT_TRUE(untouched(outcome.probabilityBytes.data(), outcome.probabilityBytes.size())) << "probabilities written unasked\n  " << what;
    for (uint64_t r = 0; r < allRows; ++r) {
        const uint8_t* const g = gradientBase + r * C * bytes;
        const uint8_t* const l = outcome.lossBytes.data() + r * lossBytes;
        const uint8_t* const q = probabilityBase + r * C * probabilityBytes;
        if (r >= rows) {
            if (!untouched(g, static_cast<size_t>(C) * bytes)) fail("gradient row past the launch's rows written", r, 0, 0, 0);
            if (!untouched(l, lossBytes)) fail("loss past the launch's rows written", r, 0, 0, 0);
            if (!untouched(q, static_cast<size_t>(C) * probabilityBytes)) fail("probability row past the launch's rows written", r, 0, 0, 0);
            continue;
        }
        if (!s.gradient && !untouched(g, static_cast<size_t>(C) * bytes)) fail("gradient written by a loss-only launch", r, 0, 0, 0);
        const float gotLoss = denseLoad(DataType::FP32, outcome.lossBytes.data(), r);
        const float* const z = logits.data() + r * C;
        const float* const y = labels.data() + r * C;
        // Reference. A NaN or +inf logit, or no finite logit, makes the row's loss and whole gradient row NaN.
        double M = -std::numeric_limits<double>::infinity();
        bool poisoned = false;
        for (uint32_t c = 0; c < C; ++c) {
            if (std::isnan(z[c]) || z[c] == inf) poisoned = true;
            if (std::isfinite(z[c])) M = std::max(M, static_cast<double>(z[c]));
        }
        if (poisoned || !(M > -std::numeric_limits<double>::infinity())) {
            ++outcome.nanRows;
            if (!std::isnan(gotLoss)) fail("row with a NaN / +inf / no finite logit: loss not NaN", r, 0, gotLoss, nan);
            if (s.gradient) {
                for (uint32_t c = 0; c < C; ++c) {
                    if (!std::isnan(denseLoad(s.type, g, c))) {
                        fail("row with a NaN / +inf / no finite logit: gradient not NaN", r, c, denseLoad(s.type, g, c), nan);
                        break;
                    }
                }
            }
            if (s.probabilities) {
                for (uint32_t c = 0; c < C; ++c) {
                    if (!std::isnan(denseLoad(probabilityType, q, c))) {
                        fail("row with a NaN / +inf / no finite logit: probability not NaN", r, c, denseLoad(probabilityType, q, c), nan);
                        break;
                    }
                }
            }
            continue;
        }
        double S = 0.0, Y = 0.0, D = 0.0, absD = 0.0;
        for (uint32_t c = 0; c < C; ++c) {
            S += std::exp(static_cast<double>(z[c]) - M);  // -inf adds 0
            Y += y[c];
            if (y[c] != 0.0f) {
                D += static_cast<double>(y[c]) * (static_cast<double>(z[c]) - M);  // -inf under a label: loss +inf
                absD += std::abs(static_cast<double>(y[c]) * (static_cast<double>(z[c]) - M));
            }
        }
        if (Y == 0.0) ++outcome.zeroRows;
        if (s.probabilities) {  // softmax of the logits, whatever the labels (a row without label mass included)
            for (uint32_t c = 0; c < C; ++c) {
                const double want = std::exp(static_cast<double>(z[c]) - M) / S;
                const double got = denseLoad(probabilityType, q, c);
                if (!(std::abs(got - want) <= want * (denseStorageRelative(probabilityType) * 1.05 + arithmetic) + denseStorageFloor(probabilityType) * 1.05)) {
                    fail("probability", r, c, got, want);
                }
            }
        }
        const double wantLoss = (Y * std::log(S) - D) * static_cast<double>(s.lossScale);
        if (!std::isfinite(wantLoss)) {
            ++outcome.infiniteRows;
            if (!(gotLoss == static_cast<float>(wantLoss))) fail("non-finite loss", r, 0, gotLoss, wantLoss);
        } else {
            const double terms = (std::abs(Y * std::log(S)) + absD) * std::abs(static_cast<double>(s.lossScale));
            const double tolerance = terms * arithmetic + arithmetic;
            if (!(std::abs(static_cast<double>(gotLoss) - wantLoss) <= tolerance)) fail("loss", r, 0, gotLoss, wantLoss);
        }
        if (!s.gradient) continue;
        for (uint32_t c = 0; c < C; ++c) {
            const double soft = std::exp(static_cast<double>(z[c]) - M) / S * Y;
            double want = (soft - static_cast<double>(y[c])) * static_cast<double>(s.gradientScale);
            // FP8 stores saturate (satfinite): label rows of a large mass (weights that do not sum to 1) can exceed
            // E4M3's 448.
            const double largest = s.type == DataType::FP8_E4M3 ? 448.0 : (s.type == DataType::FP8_E5M2 ? 57344.0 : HUGE_VAL);
            want = std::max(-largest, std::min(largest, want));
            // softmax x Y - y: its error is that of its two terms.
            const double magnitude = (soft + std::abs(static_cast<double>(y[c]))) * std::abs(static_cast<double>(s.gradientScale));
            const double tolerance = magnitude * (denseStorageRelative(s.type) * 1.05 + arithmetic) + denseStorageFloor(s.type) * 1.05;
            const double got = denseLoad(s.type, g, c);
            if (!(std::abs(got - want) <= tolerance)) fail("gradient", r, c, got, want);
        }
    }
    EXPECT_EQ(failures, 0u) << what;
    return outcome;
}

const DataType kDenseTypes[] = {DataType::FP32, DataType::FP16, DataType::BF16};
const DataType kDenseFp8Types[] = {DataType::FP8_E4M3, DataType::FP8_E5M2};

}  // namespace

TEST(CategoricalCrossEntropyWithLogitsLoss, SmallHandComputedCase) {
    // softmax of (0, ln 2, ln 5) is (1, 2, 5) / 8. Row 0 one-hot at class 1; row 1 (1/4, 1/4, 1/2) on equal logits;
    // row 2 weights (2, 0, 2) on the first row's logits (they sum to 4).
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    Stream stream(0);
    const float logitsHost[9] = {0.0f, std::log(2.0f), std::log(5.0f), 1.0f, 1.0f, 1.0f, 0.0f, std::log(2.0f), std::log(5.0f)};
    const float labelsHost[9] = {0.0f, 1.0f, 0.0f, 0.25f, 0.25f, 0.5f, 2.0f, 0.0f, 2.0f};
    Tensor logits(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{3, 3}));
    Tensor labels(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{3, 3}));
    Tensor gradient(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{3, 3}));
    Tensor loss(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{3}));
    cudaStream_t cs = stream.getStream();
    ASSERT_EQ(cudaMemcpyAsync(logits.getMemPtr(), logitsHost, sizeof(logitsHost), cudaMemcpyHostToDevice, cs), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(labels.getMemPtr(), labelsHost, sizeof(labelsHost), cudaMemcpyHostToDevice, cs), cudaSuccess);
    DenseArgs args;
    args.logits = logits.getMemPtr();
    args.labels = labels.getMemPtr();
    args.gradient = gradient.getMemPtr();
    args.loss = static_cast<float*>(loss.getMemPtr());
    args.rows = 3;
    args.classes = 3;
    args.gradientScale = 3.0f * 0.25f;  // lossScalingFactor 3, lossWeight 0.25
    args.lossScale = 0.25f;
    launchCategoricalCrossEntropyWithLogits(args, stream);
    stream.synchronize();
    float gotLoss[3], gotGradient[9];
    ASSERT_EQ(cudaMemcpyAsync(gotLoss, loss.getMemPtr(), sizeof(gotLoss), cudaMemcpyDeviceToHost, stream.getStream()), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(gotGradient, gradient.getMemPtr(), sizeof(gotGradient), cudaMemcpyDeviceToHost, stream.getStream()), cudaSuccess);
    EXPECT_NEAR(gotLoss[0], std::log(4.0f) * 0.25f, 1e-6f);
    EXPECT_NEAR(gotLoss[1], std::log(3.0f) * 0.25f, 1e-6f);
    EXPECT_NEAR(gotLoss[2], (2.0f * std::log(8.0f) + 2.0f * std::log(8.0f / 5.0f)) * 0.25f, 2e-6f);
    const float third = 1.0f / 3.0f;
    const float want[9] = {0.125f * 0.75f,          (0.25f - 1.0f) * 0.75f,  0.625f * 0.75f,          (third - 0.25f) * 0.75f, (third - 0.25f) * 0.75f,
                           (third - 0.5f) * 0.75f, (0.5f - 2.0f) * 0.75f, (1.0f - 0.0f) * 0.75f, (2.5f - 2.0f) * 0.75f};
    for (int i = 0; i < 9; ++i) EXPECT_NEAR(gotGradient[i], want[i], 2e-6f) << i;
}

TEST(CategoricalCrossEntropyWithLogitsLoss, MatchesReferenceAcrossTypesAndShapes) {
    uint64_t i = 0;
    uint64_t nanRows = 0, infiniteRows = 0, zeroRows = 0;
    for (const DataType type : kDenseTypes) {
        for (const uint32_t classes : {2u, 3u, 5u, 8u, 9u, 31u, 33u, 64u, 100u, 129u, 256u, 257u, 1000u, 1025u, 4096u, 4097u, 5001u}) {
            for (const uint64_t rows : {1ull, 7ull, 41ull}) {
                DenseSpec s;
                s.type = type;
                s.classes = classes;
                s.rows = rows;
                s.seed = ++i;
                s.gradient = i % 4 != 0;
                s.probabilities = i % 7 < 3;  // with and without a gradient
                if (i % 5 == 0) {
                    s.gradientScale = 32.0f;
                    s.lossScale = 0.5f;
                }
                s.baseOffsetElements = static_cast<uint32_t>(i % 3 == 1 ? 1 + i % 7 : 0);
                s.labelsType = i % 2 == 0 ? type : DataType::FP32;
                const DenseOutcome o = runAndCheck(s);
                nanRows += o.nanRows;
                infiniteRows += o.infiniteRows;
                zeroRows += o.zeroRows;
            }
        }
    }
    EXPECT_GT(nanRows, 50u);  // rows with NaN / +inf / no finite logit took part
    EXPECT_GT(infiniteRows, 5u);
    EXPECT_GT(zeroRows, 50u);
}

TEST(CategoricalCrossEntropyWithLogitsLoss, EveryKernelFormMatchesReference) {
    struct Form {
        DenseTuning tuning;
        bool gradient;
    };
    std::vector<Form> forms;
    auto add = [&](uint32_t vecs, uint32_t threadsPerRow, uint32_t blockThreads, uint32_t grid, bool twoPass, bool gradient = true) {
        DenseTuning t;
        t.vecs = vecs;
        t.threadsPerRow = threadsPerRow;
        t.blockThreads = blockThreads;
        t.gridBlocks = grid;
        t.twoPass = twoPass;
        forms.push_back({t, gradient});
    };
    add(1, 0, 0, 0, false);
    add(2, 0, 0, 1, false);
    add(4, 0, 64, 3, false);
    add(4, 0, 512, 0, false, false);
    add(0, 0, 0, 0, true);
    add(2, 8, 0, 0, true);
    add(2, 64, 128, 2, true);
    add(0, 96, 0, 7, true, false);
    add(2, 1024, 1024, 0, true);
    uint64_t i = 100;
    uint32_t singleRan = 0, twoPassRan = 0, wideRows = 0;
    for (const DataType type : kDenseTypes) {
        for (const uint32_t classes : {5u, 130u, 257u, 1025u, 2049u}) {
            for (const Form& form : forms) {
                DenseSpec s;
                s.type = type;
                s.classes = classes;
                s.rows = 29;
                s.seed = ++i;
                s.tuning = form.tuning;
                s.gradient = form.gradient;
                s.labelsType = (i / 3) % 2 == 0 ? type : DataType::FP32;
                // A tuning that does not hold this row in one pass is refused; that is tested in RejectsBadArguments.
                DenseArgs probe;
                probe.logitsDataType = type;
                probe.labelsDataType = type;
                probe.rows = s.rows;
                probe.classes = classes;
                DenseShape shape;
                try {
                    shape = categoricalCrossEntropyWithLogitsLaunchShape(probe, 0, s.tuning);
                } catch (const std::invalid_argument&) {
                    continue;
                }
                if (form.tuning.twoPass) EXPECT_FALSE(shape.singlePass);
                if (form.tuning.vecs != 0) EXPECT_EQ(shape.vecs, form.tuning.vecs);
                if (form.tuning.threadsPerRow != 0) EXPECT_LE(shape.threadsPerRow, form.tuning.threadsPerRow);
                EXPECT_EQ(shape.blockThreads, shape.rowsPerBlock * shape.threadsPerRow);
                (shape.singlePass ? singleRan : twoPassRan) += 1;
                if (shape.threadsPerRow > 32) ++wideRows;
                runAndCheck(s);
                s.probabilities = true;  // the same form's kernel that also stores the probabilities
                runAndCheck(s);
            }
        }
    }
    EXPECT_GT(singleRan, 20u);
    EXPECT_GT(twoPassRan, 40u);
    EXPECT_GT(wideRows, 20u);
}

TEST(CategoricalCrossEntropyWithLogitsLoss, WideRows) {
    // 512-thread single-pass rows and 1024-thread two-pass rows of several steps.
    struct Wide {
        DataType type;
        uint32_t classes;
        bool single;
        uint32_t expectThreads;
    };
    const Wide cases[] = {
        {DataType::FP32, 8100, true, 512},    {DataType::FP16, 16001, true, 512},   {DataType::BF16, 20011, false, 1024},
        {DataType::FP32, 16400, false, 1024}, {DataType::FP16, 50257, false, 1024}, {DataType::BF16, 32768, false, 1024},
    };
    uint64_t i = 300;
    for (const Wide& w : cases) {
        for (const bool gradient : {true, false}) {
            DenseSpec s;
            s.type = w.type;
            s.classes = w.classes;
            s.rows = 5;
            s.extraRows = 1;
            s.seed = ++i;
            s.gradient = gradient;
            s.probabilities = i % 3 == 0;
            const DenseOutcome o = runAndCheck(s);
            EXPECT_EQ(o.shape.singlePass, w.single) << w.classes;
            EXPECT_EQ(o.shape.threadsPerRow, w.expectThreads) << w.classes;
        }
    }
}

TEST(CategoricalCrossEntropyWithLogitsLoss, ManyRoundsABlock) {
    // More rows than one wave of blocks holds: blocks take several rounds (the exchange slots alternate by round).
    uint64_t i = 400;
    for (const DataType type : kDenseTypes) {
        for (const bool twoPass : {false, true}) {
            DenseSpec s;
            s.type = type;
            s.classes = 777;
            s.rows = 613;
            s.seed = ++i;
            s.tuning.twoPass = twoPass;
            s.tuning.vecs = twoPass ? 2 : 1;  // rows wider than a warp
            s.tuning.gridBlocks = 3;
            for (const bool probabilities : {false, true}) {
                s.probabilities = probabilities;
                const DenseOutcome o = runAndCheck(s);
                EXPECT_GT(o.shape.threadsPerRow, 32u);
                EXPECT_EQ(o.shape.gridBlocks, 3u);
            }
        }
    }
    DenseSpec narrow;
    narrow.type = DataType::FP16;
    narrow.classes = 64;
    narrow.rows = 50003;
    narrow.seed = ++i;
    narrow.specialRows = false;
    narrow.tuning.gridBlocks = 50;
    EXPECT_EQ(runAndCheck(narrow).shape.gridBlocks, 50u);
    narrow.tuning.gridBlocks = 0;  // the launch's own: a block a round
    narrow.seed = ++i;
    const DenseOutcome own = runAndCheck(narrow);
    EXPECT_EQ(own.shape.gridBlocks, (narrow.rows + own.shape.rowsPerBlock - 1) / own.shape.rowsPerBlock);
}

TEST(CategoricalCrossEntropyWithLogitsLoss, NonFiniteLogitsMakeTheirRowNaNAndNoOther) {
    // Rows: 0 ordinary; 1 one NaN; 2 one +inf; 3 every logit -inf; 4 -inf at its label; 5 -inf at classes without a
    // label; 6 no label mass; 7 no label mass and a NaN; 8 ordinary. In the single-pass kernel, the two-pass kernel, and
    // rows wider than a warp and than a block's registers.
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    Stream stream(0);
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr uint64_t rows = 9;
    for (const uint32_t classes : {6u, 1000u, 20011u}) {
        for (const bool twoPass : {false, true}) {
            std::vector<float> logitsHost(rows * classes);
            std::vector<float> labelsHost(rows * classes, 0.0f);
            for (uint64_t i = 0; i < logitsHost.size(); ++i) logitsHost[i] = 4.0f * denseUnit(900 + classes, i);
            const uint32_t hot[rows] = {1, 2, 3, 4, classes - 2, 0, 0, 0, classes - 1};
            for (uint64_t r = 0; r < rows; ++r) {
                if (r != 6 && r != 7) labelsHost[r * classes + hot[r]] = 1.0f;
            }
            logitsHost[1 * classes + classes - 1] = nan;
            logitsHost[2 * classes + 0] = inf;
            for (uint32_t c = 0; c < classes; ++c) logitsHost[3 * classes + c] = -inf;
            logitsHost[4 * classes + hot[4]] = -inf;
            logitsHost[5 * classes + 1] = logitsHost[5 * classes + classes - 1] = -inf;
            logitsHost[7 * classes + 2] = nan;

            Tensor logits(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{rows, classes}));
            Tensor labels(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{rows, classes}));
            Tensor gradient(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{rows, classes}));
            Tensor loss(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{rows}));
            cudaStream_t cs = stream.getStream();
            ASSERT_EQ(cudaMemcpyAsync(logits.getMemPtr(), logitsHost.data(), logitsHost.size() * sizeof(float), cudaMemcpyHostToDevice, cs), cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(labels.getMemPtr(), labelsHost.data(), labelsHost.size() * sizeof(float), cudaMemcpyHostToDevice, cs), cudaSuccess);
            DenseArgs args;
            args.logits = logits.getMemPtr();
            args.labels = labels.getMemPtr();
            args.gradient = gradient.getMemPtr();
            args.loss = static_cast<float*>(loss.getMemPtr());
            args.rows = rows;
            args.classes = classes;
            DenseTuning tuning;
            tuning.twoPass = twoPass;
            launchCategoricalCrossEntropyWithLogits(args, stream, tuning);
            stream.synchronize();
            std::vector<float> gotLoss(rows), got(rows * classes);
            ASSERT_EQ(cudaMemcpyAsync(gotLoss.data(), loss.getMemPtr(), rows * sizeof(float), cudaMemcpyDeviceToHost, stream.getStream()), cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(got.data(), gradient.getMemPtr(), got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream.getStream()), cudaSuccess);

            auto count = [&](uint64_t row, const auto& predicate) {
                uint64_t n = 0;
                for (uint32_t c = 0; c < classes; ++c) n += predicate(got[row * classes + c]) ? 1 : 0;
                return n;
            };
            const auto isNaN = [](float v) { return std::isnan(v); };
            const auto isFinite = [](float v) { return std::isfinite(v); };
            const auto isZero = [](float v) { return v == 0.0f; };
            const std::string what = "classes " + std::to_string(classes) + (twoPass ? " two-pass" : " default");
            for (const uint64_t row : {0ull, 5ull, 8ull}) {  // ordinary rows beside the others; -inf away from the label is a probability of 0
                EXPECT_TRUE(std::isfinite(gotLoss[row])) << what << " row " << row;
                EXPECT_GT(gotLoss[row], 0.0f) << what << " row " << row;
                EXPECT_EQ(count(row, isFinite), classes) << what << " row " << row;
                double sum = 0.0;
                for (uint32_t c = 0; c < classes; ++c) sum += got[row * classes + c];
                EXPECT_NEAR(sum, 0.0, 1e-4) << what << " row " << row;  // softmax sums to 1, less the label's 1
            }
            EXPECT_EQ(got[5 * classes + 1], 0.0f) << what;
            for (const uint64_t row : {1ull, 2ull, 3ull, 7ull}) {
                EXPECT_TRUE(std::isnan(gotLoss[row])) << what << " row " << row;
                EXPECT_EQ(count(row, isNaN), classes) << what << " row " << row;
            }
            EXPECT_EQ(gotLoss[4], inf) << what;  // the label has probability 0
            EXPECT_EQ(count(4, isFinite), classes) << what;
            EXPECT_EQ(got[4 * classes + hot[4]], -1.0f) << what;
            EXPECT_EQ(gotLoss[6], 0.0f) << what;  // no label mass: no loss, no gradient
            EXPECT_EQ(count(6, isZero), classes) << what;
        }
    }
}

TEST(CategoricalCrossEntropyWithLogitsLoss, LargeLogitsKeepASmallLoss) {
    // Logits near 3000 with the label on the largest: the loss is log(1 + (C - 1) e^-8), far below the logits' size. The
    // label-weighted sum is held relative to the row's max, so none of it is lost; in rising order the two-pass kernel
    // moves that sum every step.
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    Stream stream(0);
    for (const uint32_t classes : {1000u, 20011u}) {
        for (const bool twoPass : {false, true}) {
            std::vector<float> logitsHost(2 * classes), labelsHost(2 * classes, 0.0f);
            for (uint32_t c = 0; c < classes; ++c) {
                logitsHost[c] = 2992.0f;                                                    // row 0: flat, the last one 8 above
                logitsHost[classes + c] = 2000.0f + 0.03125f * static_cast<float>(c);      // row 1: rising; the label on the last
            }
            logitsHost[classes - 1] = 3000.0f;
            labelsHost[classes - 1] = 1.0f;
            labelsHost[2 * classes - 1] = 1.0f;
            Tensor logits(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{2, classes}));
            Tensor labels(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{2, classes}));
            Tensor loss(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{2}));
            cudaStream_t cs = stream.getStream();
            ASSERT_EQ(cudaMemcpyAsync(logits.getMemPtr(), logitsHost.data(), logitsHost.size() * sizeof(float), cudaMemcpyHostToDevice, cs), cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(labels.getMemPtr(), labelsHost.data(), labelsHost.size() * sizeof(float), cudaMemcpyHostToDevice, cs), cudaSuccess);
            DenseArgs args;
            args.logits = logits.getMemPtr();
            args.labels = labels.getMemPtr();
            args.loss = static_cast<float*>(loss.getMemPtr());
            args.rows = 2;
            args.classes = classes;
            DenseTuning tuning;
            tuning.twoPass = twoPass;
            launchCategoricalCrossEntropyWithLogits(args, stream, tuning);
            stream.synchronize();
            float got[2];
            ASSERT_EQ(cudaMemcpyAsync(got, loss.getMemPtr(), sizeof(got), cudaMemcpyDeviceToHost, stream.getStream()), cudaSuccess);
            const double flat = std::log1p((classes - 1.0) * std::exp(-8.0));
            double sum = 0.0;
            for (uint32_t c = 0; c < classes; ++c) sum += std::exp(-0.03125 * c);
            const double rising = std::log(sum);
            EXPECT_NEAR(got[0], flat, flat * 1e-5) << classes << " " << twoPass;
            EXPECT_NEAR(got[1], rising, rising * 1e-5) << classes << " " << twoPass;
        }
    }
}

TEST(CategoricalCrossEntropyWithLogitsLoss, OneHotRowsMatchTheSparseLabelKernel) {
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    Stream stream(0);
    constexpr uint64_t rows = 37;
    for (const uint32_t classes : {10u, 1000u, 20011u}) {
        std::vector<float> logitsHost(rows * classes), labelsHost(rows * classes, 0.0f);
        std::vector<uint32_t> indexHost(rows);
        for (uint64_t i = 0; i < logitsHost.size(); ++i) logitsHost[i] = 5.0f * denseUnit(1700 + classes, i);
        for (uint64_t r = 0; r < rows; ++r) {
            indexHost[r] = static_cast<uint32_t>(denseMix(1701, r) % classes);
            labelsHost[r * classes + indexHost[r]] = 1.0f;
        }
        Tensor logits(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{rows, classes}));
        Tensor labels(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{rows, classes}));
        Tensor index(gpu, TensorDescriptor(DataType::UINT32, std::vector<uint64_t>{rows}));
        Tensor denseGradient(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{rows, classes}));
        Tensor sparseGradient(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{rows, classes}));
        Tensor denseLoss(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{rows}));
        Tensor sparseLoss(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{rows}));
        cudaStream_t cs = stream.getStream();
        ASSERT_EQ(cudaMemcpyAsync(logits.getMemPtr(), logitsHost.data(), logitsHost.size() * sizeof(float), cudaMemcpyHostToDevice, cs), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(labels.getMemPtr(), labelsHost.data(), labelsHost.size() * sizeof(float), cudaMemcpyHostToDevice, cs), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(index.getMemPtr(), indexHost.data(), rows * sizeof(uint32_t), cudaMemcpyHostToDevice, cs), cudaSuccess);
        DenseArgs dense;
        dense.logits = logits.getMemPtr();
        dense.labels = labels.getMemPtr();
        dense.gradient = denseGradient.getMemPtr();
        dense.loss = static_cast<float*>(denseLoss.getMemPtr());
        dense.rows = rows;
        dense.classes = classes;
        dense.gradientScale = 2.0f;
        launchCategoricalCrossEntropyWithLogits(dense, stream);
        SparseCategoricalCrossEntropyWithLogitsArgs sparse;
        sparse.logits = logits.getMemPtr();
        sparse.labels = index.getMemPtr();
        sparse.gradient = sparseGradient.getMemPtr();
        sparse.loss = static_cast<float*>(sparseLoss.getMemPtr());
        sparse.rows = rows;
        sparse.classes = classes;
        sparse.gradientScale = 2.0f;
        launchSparseCategoricalCrossEntropyWithLogits(sparse, stream);
        stream.synchronize();
        std::vector<float> a(rows * classes), b(rows * classes), la(rows), lb(rows);
        ASSERT_EQ(cudaMemcpyAsync(a.data(), denseGradient.getMemPtr(), a.size() * sizeof(float), cudaMemcpyDeviceToHost, stream.getStream()), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(b.data(), sparseGradient.getMemPtr(), b.size() * sizeof(float), cudaMemcpyDeviceToHost, stream.getStream()), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(la.data(), denseLoss.getMemPtr(), rows * sizeof(float), cudaMemcpyDeviceToHost, stream.getStream()), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(lb.data(), sparseLoss.getMemPtr(), rows * sizeof(float), cudaMemcpyDeviceToHost, stream.getStream()), cudaSuccess);
        uint64_t far = 0;
        for (uint64_t i = 0; i < a.size(); ++i) far += std::abs(a[i] - b[i]) <= 1e-6f + 1e-5f * std::abs(b[i]) ? 0 : 1;
        EXPECT_EQ(far, 0u) << classes;
        for (uint64_t r = 0; r < rows; ++r) EXPECT_NEAR(la[r], lb[r], 1e-5f * (1.0f + std::abs(lb[r]))) << classes << " row " << r;
    }
}

TEST(CategoricalCrossEntropyWithLogitsLoss, SameBitsRunToRun) {
    uint64_t i = 600;
    for (const DataType type : kDenseTypes) {
        for (const uint32_t classes : {100u, 1000u, 20011u}) {
            DenseSpec s;
            s.type = type;
            s.classes = classes;
            s.rows = classes > 10000 ? 9 : 301;
            s.seed = ++i;
            s.probabilities = i % 2 == 0;
            const DenseOutcome first = runAndCheck(s);
            const DenseOutcome second = runAndCheck(s);
            EXPECT_EQ(first.gradientBytes, second.gradientBytes) << classes;
            EXPECT_EQ(first.lossBytes, second.lossBytes) << classes;
            EXPECT_EQ(first.probabilityBytes, second.probabilityBytes) << classes;
        }
    }
}

// Ragged values with no host count: the launch covers every row of the tensors, a device count caps them. The rows from
// the count on are poisoned and must be neither read into a result nor written.
TEST(CategoricalCrossEntropyWithLogitsLoss, DeviceActiveRowCountCapsTheRows) {
    uint64_t i = 0;
    for (const DataType type : kDenseTypes) {
        for (const uint32_t classes : {3u, 100u, 1000u, 5001u}) {
            for (const uint64_t rows : {0ull, 1ull, 7ull, 41ull}) {
                for (const DataType countType : {DataType::UINT32, DataType::UINT64}) {
                    DenseSpec s;
                    s.type = type;
                    s.classes = classes;
                    s.rows = rows;
                    s.extraRows = 9;
                    s.seed = 500 + ++i;
                    s.gradient = i % 3 != 0;
                    s.probabilities = i % 2 == 0;
                    s.labelsType = i % 4 < 2 ? type : DataType::FP32;
                    s.deviceActiveRowsType = countType;
                    const DenseOutcome o = runAndCheck(s);
                    // The grid is at most the blocks the GPU holds (the rows are not known when it is chosen).
                    EXPECT_LE(o.shape.gridBlocks, o.shape.residentBlocks);
                }
            }
        }
    }
}

TEST(CategoricalCrossEntropyWithLogitsLoss, LaunchShapes) {
    auto shapeOf = [](DataType type, uint64_t rows, uint64_t classes) {
        DenseArgs args;
        args.logitsDataType = type;
        args.labelsDataType = type;
        args.rows = rows;
        args.classes = classes;
        return categoricalCrossEntropyWithLogitsLaunchShape(args, 0);
    };
    // Rows within a warp where four vectors a thread reach; then up to 256 threads; then four vectors up to 512.
    DenseShape s = shapeOf(DataType::FP16, 2048, 256);
    EXPECT_TRUE(s.singlePass);
    EXPECT_EQ(s.vecs, 1u);
    EXPECT_EQ(s.threadsPerRow, 32u);
    EXPECT_EQ(s.rowsPerBlock, 8u);
    s = shapeOf(DataType::BF16, 2048, 1000);
    EXPECT_EQ(s.vecs, 4u);
    EXPECT_EQ(s.threadsPerRow, 32u);
    s = shapeOf(DataType::FP32, 8192, 4096);
    EXPECT_TRUE(s.singlePass);
    EXPECT_EQ(s.vecs, 4u);
    EXPECT_EQ(s.threadsPerRow, 256u);
    EXPECT_EQ(s.rowsPerBlock, 1u);
    s = shapeOf(DataType::FP16, 8192, 16384);
    EXPECT_TRUE(s.singlePass);
    EXPECT_EQ(s.threadsPerRow, 512u);
    // A block a round; a tuned grid is taken as given.
    for (const uint64_t rows : {20ull, 5000ull, 100003ull, 4000000ull}) {
        s = shapeOf(DataType::FP16, rows, 256);
        const uint64_t rounds = (rows + s.rowsPerBlock - 1) / s.rowsPerBlock;
        EXPECT_EQ(s.gridBlocks, rounds) << rows;
        EXPECT_GE(s.residentBlocks, 1u);
        DenseArgs args;
        args.logitsDataType = DataType::FP16;
        args.labelsDataType = DataType::FP16;
        args.rows = rows;
        args.classes = 256;
        DenseTuning t;
        t.gridBlocks = 77;
        EXPECT_EQ(categoricalCrossEntropyWithLogitsLaunchShape(args, 0, t).gridBlocks, std::min<uint64_t>(rounds, 77)) << rows;
    }
    // Two passes with a gradient: the blocks in flight are cut to keep the rows in flight, logits and labels, to a
    // quarter of L2, but to no fewer than 3/8 of the blocks the GPU holds; those blocks loop. The loss alone has no bound.
    int marker = 0;  // a gradient pointer for shape queries (never dereferenced)
    cudaDeviceProp properties;
    ASSERT_EQ(cudaGetDeviceProperties(&properties, 0), cudaSuccess);
    const uint64_t quarterOfL2 = static_cast<uint64_t>(properties.l2CacheSize) / 4;
    for (const DataType type : {DataType::FP16, DataType::FP32}) {
        for (const uint64_t classes : {32768ull, 151936ull, 1000003ull}) {
            DenseArgs args;
            args.logitsDataType = type;
            args.labelsDataType = type;
            args.rows = 8192;
            args.classes = classes;
            const DenseShape eval = categoricalCrossEntropyWithLogitsLaunchShape(args, 0);
            args.gradient = &marker;
            const DenseShape train = categoricalCrossEntropyWithLogitsLaunchShape(args, 0);
            EXPECT_FALSE(train.singlePass);
            EXPECT_EQ(train.threadsPerRow, 1024u);
            EXPECT_EQ(eval.gridBlocks, args.rows) << classes;
            EXPECT_EQ(train.residentBlocks, eval.residentBlocks) << classes;
            const uint64_t resident = train.residentBlocks;
            const uint64_t rowBytes = classes * (type == DataType::FP32 ? 4 : 2) * 2;
            const uint64_t fewest = (resident * 3 + 7) / 8;
            const uint64_t wave = quarterOfL2 == 0 ? resident : std::min(resident, std::max(fewest, quarterOfL2 / rowBytes));
            EXPECT_EQ(train.gridBlocks, wave < resident ? std::min<uint64_t>(args.rows, wave) : args.rows) << classes;
            // The probabilities are stored by the second pass: the bound holds without a gradient too, over the logits
            // alone (the labels are not read again). Blocks of the kernel that stores them: its own resident count.
            args.gradient = nullptr;
            args.probabilities = &marker;
            const DenseShape predicting = categoricalCrossEntropyWithLogitsLaunchShape(args, 0);
            const uint64_t predictingResident = predicting.residentBlocks;
            const uint64_t predictingFewest = (predictingResident * 3 + 7) / 8;
            const uint64_t predictingWave =
                quarterOfL2 == 0 ? predictingResident : std::min(predictingResident, std::max(predictingFewest, quarterOfL2 / (rowBytes / 2)));
            EXPECT_EQ(predicting.gridBlocks, predictingWave < predictingResident ? std::min<uint64_t>(args.rows, predictingWave) : args.rows) << classes;
        }
    }
}

// The short-row form, forced on for any row it holds (16-bit logits, with the probabilities; otherwise the row kernel),
// at the launch's G and at given G: labels in the logits' type and FP32, smoothed / soft / zero / weighted label rows and
// every logit row kind against the reference, the probabilities the bits of the softmax alone at the same G (runAndCheck
// compares them), rows of whole vectors too, logits and labels off a 16-byte boundary too, small grids, device active
// counts.
TEST(CategoricalCrossEntropyWithLogitsLoss, ShortRowsFormMatchesReference) {
    const uint32_t laneChoices[] = {0, 1, 2, 4, 8, 16, 32};
    uint64_t i = 3000;
    uint32_t shortRan = 0, offBoundary = 0, declined = 0, withoutProbabilities = 0;
    for (const DataType type : kDenseTypes) {
        const uint32_t VW = 16 / denseBytesOf(type);
        for (const uint32_t classes : {2u, 3u, 5u, 10u, 17u, 32u, 33u, 100u, 127u, 256u, 300u, 512u, 513u, 1000u}) {
            for (const uint64_t rows : {1ull, 37ull, 1001ull}) {
                DenseSpec s;
                s.type = type;
                s.classes = classes;
                s.rows = rows;
                s.seed = ++i;
                s.tuning.shortRows = 1;
                s.tuning.threadsPerRow = laneChoices[i % 7];
                if (i % 4 == 2) s.tuning.gridBlocks = 2;  // blocks looping over several rounds
                s.gradient = i % 4 != 0;
                s.probabilities = i % 3 != 1;
                s.labelsType = i % 2 == 0 ? type : DataType::FP32;
                if (i % 5 == 0) {
                    s.gradientScale = 16.0f;
                    s.lossScale = 0.25f;
                }
                if (i % 6 == 0) s.deviceActiveRowsType = i % 4 == 0 ? DataType::UINT64 : DataType::UINT32;
                if (i % 3 == 2) {
                    s.baseOffsetElements = 1 + static_cast<uint32_t>(i % (VW - 1));
                    ++offBoundary;
                }
                const DenseOutcome o = runAndCheck(s);
                const uint32_t lanes = s.tuning.threadsPerRow;
                const bool layoutHolds = classes <= 512 && (lanes == 0 || (classes + lanes - 1) / lanes <= 16);
                const bool holds = layoutHolds && denseBytesOf(type) == 2 && s.probabilities;
                EXPECT_EQ(o.shape.shortRows, holds) << "classes " << classes << " lanes " << lanes;
                if (!o.shape.shortRows) {
                    ++declined;
                    if (layoutHolds && denseBytesOf(type) == 2) ++withoutProbabilities;
                    continue;
                }
                ++shortRan;
                EXPECT_EQ(o.shape.blockThreads, 256u);
                if (lanes != 0) EXPECT_EQ(o.shape.threadsPerRow, lanes);
            }
        }
    }
    EXPECT_GE(shortRan, 30u);
    EXPECT_GT(offBoundary, 40u);
    EXPECT_GT(declined, 20u);
    EXPECT_GT(withoutProbabilities, 10u);
}

TEST(CategoricalCrossEntropyWithLogitsLoss, ShortRowsLaunchShapes) {
    int marker = 0;
    auto shapeOf = [&](DataType type, DataType labelsType, uint64_t classes, DenseTuning tuning = {}, bool probabilities = true, bool gradient = true,
                       uint64_t rows = 16384) {
        DenseArgs args;
        args.logitsDataType = type;
        args.labelsDataType = labelsType;
        args.gradient = gradient ? &marker : nullptr;
        args.probabilities = probabilities ? &marker : nullptr;
        args.rows = rows;
        args.classes = classes;
        return categoricalCrossEntropyWithLogitsLaunchShape(args, 0, tuning);
    };
    // The sparse-label launch's rule and layout, with the probabilities only (the softmax alone's bits): FP16 x 10 two
    // lanes (5 each), 128 rows a block; without the probabilities the row kernel.
    DenseShape s = shapeOf(DataType::FP16, DataType::FP16, 10);
    EXPECT_TRUE(s.shortRows);
    EXPECT_EQ(s.threadsPerRow, 2u);
    EXPECT_EQ(s.rowsPerBlock, 128u);
    EXPECT_EQ(s.vecs, 5u);
    EXPECT_TRUE(shapeOf(DataType::FP16, DataType::FP16, 10, {}, true, false).shortRows);  // the probabilities alone
    EXPECT_TRUE(shapeOf(DataType::BF16, DataType::FP32, 50).shortRows);
    EXPECT_FALSE(shapeOf(DataType::FP16, DataType::FP16, 10, {}, false).shortRows);         // training without them
    EXPECT_FALSE(shapeOf(DataType::FP16, DataType::FP16, 10, {}, false, false).shortRows);  // the loss alone
    EXPECT_FALSE(shapeOf(DataType::FP16, DataType::FP16, 12).shortRows);                    // on 8 bytes
    EXPECT_FALSE(shapeOf(DataType::FP16, DataType::FP16, 20).shortRows);
    EXPECT_FALSE(shapeOf(DataType::FP16, DataType::FP16, 66).shortRows);                    // past 128 bytes
    EXPECT_FALSE(shapeOf(DataType::FP32, DataType::FP32, 5).shortRows);                     // 16-bit only
    // The sparse-label launch's softmax alone takes the same rows and G.
    {
        SoftmaxOfLogitsArgs softmax;
        softmax.logitsDataType = DataType::FP16;
        softmax.rows = 16384;
        softmax.classes = 10;
        const SparseCategoricalCrossEntropyWithLogitsLaunchShape alone = softmaxOfLogitsLaunchShape(softmax, 0);
        EXPECT_TRUE(alone.shortRows);
        EXPECT_EQ(alone.threadsPerRow, s.threadsPerRow);
    }
    // Forced: with the probabilities and 16-bit logits only.
    DenseTuning forced;
    forced.shortRows = 1;
    s = shapeOf(DataType::FP16, DataType::FP32, 100, forced);
    EXPECT_TRUE(s.shortRows);
    EXPECT_EQ(s.threadsPerRow, 16u);
    EXPECT_EQ(s.rowsPerBlock, 16u);
    s = shapeOf(DataType::FP16, DataType::FP32, 100, forced, true, false);
    EXPECT_EQ(s.threadsPerRow, 16u);
    EXPECT_FALSE(shapeOf(DataType::FP16, DataType::FP16, 10, forced, false).shortRows);
    EXPECT_FALSE(shapeOf(DataType::FP32, DataType::FP32, 10, forced).shortRows);
    EXPECT_FALSE(shapeOf(DataType::BF16, DataType::BF16, 1000, forced).shortRows);
    DenseTuning never;
    never.shortRows = 2;
    EXPECT_FALSE(shapeOf(DataType::FP16, DataType::FP16, 10, never).shortRows);
    // The row kernel's lanes where the launch stores, rows not a whole number of vectors: two vectors a lane (the
    // sparse-label launch's), with 32768 threads or more; the loss alone: a lane a vector.
    s = shapeOf(DataType::FP16, DataType::FP16, 100, {}, true, true, 65536);  // 13 vectors: 8 lanes
    EXPECT_FALSE(s.shortRows);
    EXPECT_TRUE(s.singlePass);
    EXPECT_EQ(s.vecs, 2u);
    EXPECT_EQ(s.threadsPerRow, 8u);
    s = shapeOf(DataType::FP16, DataType::FP16, 100, {}, false, true, 65536);
    EXPECT_EQ(s.vecs, 2u);
    EXPECT_EQ(s.threadsPerRow, 8u);
    s = shapeOf(DataType::FP16, DataType::FP16, 100, {}, false, false, 65536);  // the loss alone
    EXPECT_EQ(s.vecs, 1u);
    EXPECT_EQ(s.threadsPerRow, 16u);
    s = shapeOf(DataType::FP32, DataType::FP32, 10, {}, false, true, 65536);  // 3 vectors: 2 lanes
    EXPECT_EQ(s.vecs, 2u);
    EXPECT_EQ(s.threadsPerRow, 2u);
    s = shapeOf(DataType::FP16, DataType::FP16, 12, {}, true, true, 65536);  // two vectors on 8 bytes: a lane a vector
    EXPECT_FALSE(s.shortRows);
    EXPECT_EQ(s.vecs, 1u);
    EXPECT_EQ(s.threadsPerRow, 2u);
    s = shapeOf(DataType::FP16, DataType::FP16, 10, {}, false, true, 65536);  // two vectors, 20 bytes: one lane
    EXPECT_FALSE(s.shortRows);
    EXPECT_EQ(s.vecs, 2u);
    EXPECT_EQ(s.threadsPerRow, 1u);
    s = shapeOf(DataType::FP16, DataType::FP16, 100, {}, true, true, 2048);  // too few threads: a lane a vector
    EXPECT_EQ(s.vecs, 1u);
    EXPECT_EQ(s.threadsPerRow, 16u);
    {
        SoftmaxOfLogitsArgs softmax;  // the softmax alone takes the same lanes
        softmax.logitsDataType = DataType::FP16;
        softmax.rows = 65536;
        softmax.classes = 100;
        const SparseCategoricalCrossEntropyWithLogitsLaunchShape alone = softmaxOfLogitsLaunchShape(softmax, 0);
        EXPECT_EQ(alone.vecs, 2u);
        EXPECT_EQ(alone.threadsPerRow, 8u);
    }
}

TEST(CategoricalCrossEntropyWithLogitsLoss, RejectsBadArguments) {
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    Stream stream(0);
    Tensor logits(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{4, 64}));
    Tensor labels(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{4, 64}));
    Tensor gradient(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{4, 64}));
    Tensor loss(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{4}));
    ASSERT_EQ(cudaMemsetAsync(logits.getMemPtr(), 0, 4 * 64 * 4, stream.getStream()), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(labels.getMemPtr(), 0, 4 * 64 * 4, stream.getStream()), cudaSuccess);
    DenseArgs good;
    good.logits = logits.getMemPtr();
    good.labels = labels.getMemPtr();
    good.gradient = gradient.getMemPtr();
    good.loss = static_cast<float*>(loss.getMemPtr());
    good.rows = 4;
    good.classes = 60;
    EXPECT_NO_THROW(launchCategoricalCrossEntropyWithLogits(good, stream));
    auto expectThrow = [&](const char* what, const DenseArgs& args, const DenseTuning& tuning = {}) {
        EXPECT_ANY_THROW(launchCategoricalCrossEntropyWithLogits(args, stream, tuning)) << what;
    };
    DenseArgs a = good;
    a.classes = 1;
    expectThrow("one class", a);
    a = good;
    a.classes = 1ull << 31;
    expectThrow("2^31 classes", a);
    a = good;
    a.logitsDataType = DataType::FP64;
    a.labelsDataType = DataType::FP64;
    expectThrow("FP64 logits", a);
    a = good;
    a.labelsDataType = DataType::FP16;
    expectThrow("FP16 labels with FP32 logits", a);
    a = good;
    a.labelsDataType = DataType::UINT8;
    expectThrow("UINT8 labels", a);
    a = good;
    a.logitsDataType = DataType::FP16;  // FP16 logits at 0 with FP32 labels
    a.gradient = nullptr;
    a.labels = static_cast<const uint8_t*>(labels.getMemPtr()) + 32;  // a whole vector (8 labels) in: allowed
    EXPECT_NO_THROW(launchCategoricalCrossEntropyWithLogits(a, stream)) << "FP32 labels a vector in";
    a.labels = static_cast<const uint8_t*>(labels.getMemPtr()) + 16;  // half a vector in
    expectThrow("FP32 labels off the logits' element offset", a);
    a = good;
    a.logits = nullptr;
    expectThrow("no logits", a);
    a = good;
    a.labels = nullptr;
    expectThrow("no labels", a);
    a = good;
    a.loss = nullptr;
    expectThrow("no loss", a);
    a = good;
    a.gradient = static_cast<uint8_t*>(gradient.getMemPtr()) + 4;  // not at the logits' offset from a 16-byte boundary
    expectThrow("gradient off the logits' alignment", a);
    a = good;
    a.labels = static_cast<const uint8_t*>(labels.getMemPtr()) + 8;
    expectThrow("labels off the logits' alignment", a);
    a = good;
    a.probabilities = static_cast<uint8_t*>(gradient.getMemPtr()) + 8;
    expectThrow("probabilities off the logits' alignment", a);
    a = good;
    a.logits = static_cast<const uint8_t*>(logits.getMemPtr()) + 2;
    a.labels = static_cast<const uint8_t*>(labels.getMemPtr()) + 2;
    a.gradient = static_cast<uint8_t*>(gradient.getMemPtr()) + 2;  // not element-aligned
    expectThrow("logits not element-aligned", a);
    DenseTuning t;
    t.vecs = 3;
    expectThrow("vecs 3", good, t);
    t = {};
    t.threadsPerRow = 48;
    expectThrow("48 threads a row", good, t);
    t = {};
    t.blockThreads = 100;
    expectThrow("100-thread blocks", good, t);
    t = {};
    t.twoPass = true;
    t.vecs = 1;
    expectThrow("one vector a thread in the two-pass kernel", good, t);
    a = good;
    a.rows = 0;
    EXPECT_NO_THROW(launchCategoricalCrossEntropyWithLogits(a, stream));  // nothing to do
    stream.synchronize();
}

TEST(CategoricalCrossEntropyWithLogitsLoss, Fp8LogitsMatchReference) {
    // FP8 logits (E4M3: +-inf stored as +-448; E5M2 has infinities), labels in their type or FP32: rows within a vector
    // of 16, around one, of a warp, of 256 and 512 threads and two-pass; bases off a vector boundary; scales; the loss
    // alone; the probabilities (FP16, the softmax alone's bits); a device active count.
    uint64_t i = 2000;
    uint64_t nanRows = 0, zeroRows = 0;
    for (const DataType type : kDenseFp8Types) {
        for (const uint32_t classes :
             {2u, 3u, 15u, 16u, 17u, 31u, 33u, 64u, 100u, 255u, 256u, 257u, 1000u, 1023u, 1025u, 4096u, 4097u, 8192u, 8193u, 16384u, 16385u, 20011u}) {
            for (const uint64_t rows : classes > 4000 ? std::vector<uint64_t>{1, 9} : std::vector<uint64_t>{1, 7, 41}) {
                DenseSpec s;
                s.type = type;
                s.classes = classes;
                s.rows = rows;
                s.seed = ++i;
                s.gradient = i % 4 != 0;
                s.probabilities = i % 7 < 3;
                if (i % 5 == 0) {
                    s.gradientScale = 32.0f;
                    s.lossScale = 0.5f;
                }
                s.baseOffsetElements = static_cast<uint32_t>(i % 3 == 1 ? 1 + i % 15 : 0);
                s.labelsType = i % 2 == 0 ? type : DataType::FP32;
                if (i % 6 == 3) s.deviceActiveRowsType = i % 4 == 3 ? DataType::UINT64 : DataType::UINT32;
                const DenseOutcome o = runAndCheck(s);
                nanRows += o.nanRows;
                zeroRows += o.zeroRows;
            }
        }
    }
    EXPECT_GT(nanRows, 20u);
    EXPECT_GT(zeroRows, 20u);
}

TEST(CategoricalCrossEntropyWithLogitsLoss, Fp8EveryKernelFormMatchesReference) {
    // Each FP8 form (single pass 1 and 2 vectors a thread, two-pass 1 a step; narrow and wide groups, few blocks
    // looping), with and without the probabilities, labels in FP8 and FP32; the same bits run to run.
    struct Form {
        DenseTuning tuning;
        bool gradient;
    };
    std::vector<Form> forms;
    auto add = [&](uint32_t vecs, uint32_t threadsPerRow, uint32_t blockThreads, uint32_t grid, bool twoPass, bool gradient = true) {
        DenseTuning t;
        t.vecs = vecs;
        t.threadsPerRow = threadsPerRow;
        t.blockThreads = blockThreads;
        t.gridBlocks = grid;
        t.twoPass = twoPass;
        forms.push_back({t, gradient});
    };
    add(0, 0, 0, 0, false);
    add(1, 0, 0, 0, false);
    add(1, 0, 64, 3, false, false);
    add(2, 0, 0, 1, false);
    add(2, 0, 512, 0, false, false);
    add(0, 0, 0, 0, true);
    add(1, 8, 0, 0, true);
    add(1, 64, 128, 2, true);
    add(0, 96, 0, 7, true, false);
    add(1, 1024, 1024, 0, true);
    uint64_t i = 3000;
    uint32_t singleRan = 0, twoPassRan = 0;
    for (const DataType type : kDenseFp8Types) {
        for (const uint32_t classes : {5u, 130u, 257u, 1025u, 2049u, 8200u, 16400u}) {
            for (const Form& form : forms) {
                DenseSpec s;
                s.type = type;
                s.classes = classes;
                s.rows = classes > 4000 ? 7 : 29;
                s.seed = ++i;
                s.tuning = form.tuning;
                s.gradient = form.gradient;
                s.labelsType = (i / 3) % 2 == 0 ? type : DataType::FP32;
                s.baseOffsetElements = static_cast<uint32_t>(i % 16);
                DenseArgs probe;
                probe.logitsDataType = type;
                probe.labelsDataType = type;
                probe.rows = s.rows;
                probe.classes = classes;
                DenseShape shape;
                try {
                    shape = categoricalCrossEntropyWithLogitsLaunchShape(probe, 0, s.tuning);
                } catch (const std::invalid_argument&) {
                    continue;  // a single-pass form too small for the row
                }
                EXPECT_LE(shape.vecs, 2u);
                if (!shape.singlePass) EXPECT_EQ(shape.vecs, 1u);
                if (form.tuning.twoPass) EXPECT_FALSE(shape.singlePass);
                if (form.tuning.vecs != 0) EXPECT_EQ(shape.vecs, form.tuning.vecs);
                (shape.singlePass ? singleRan : twoPassRan) += 1;
                runAndCheck(s);
                s.probabilities = true;
                const DenseOutcome first = runAndCheck(s);
                const DenseOutcome second = runAndCheck(s);
                EXPECT_EQ(first.gradientBytes, second.gradientBytes);
                EXPECT_EQ(first.lossBytes, second.lossBytes);
                EXPECT_EQ(first.probabilityBytes, second.probabilityBytes);
            }
        }
    }
    EXPECT_GT(singleRan, 30u);
    EXPECT_GT(twoPassRan, 30u);
}

TEST(CategoricalCrossEntropyWithLogitsLoss, Fp8LaunchShapesAndRefusals) {
    auto shapeOf = [](DataType labels, uint64_t rows, uint64_t classes, DenseTuning tuning = {}) {
        DenseArgs args;
        args.logitsDataType = DataType::FP8_E4M3;
        args.labelsDataType = labels;
        args.rows = rows;
        args.classes = classes;
        int marker = 0;
        args.gradient = &marker;
        return categoricalCrossEntropyWithLogitsLaunchShape(args, 0, tuning);
    };
    EXPECT_EQ(shapeOf(DataType::FP8_E4M3, 2048, 1000).vecs, 2u);
    EXPECT_EQ(shapeOf(DataType::FP32, 2048, 1000).threadsPerRow, 32u);
    EXPECT_TRUE(shapeOf(DataType::FP32, 256, 16384).singlePass);
    EXPECT_FALSE(shapeOf(DataType::FP32, 256, 16385).singlePass);
    EXPECT_EQ(shapeOf(DataType::FP32, 256, 16385).vecs, 1u);
    DenseTuning t;
    t.shortRows = 1;  // no FP8 short-row form
    EXPECT_FALSE(shapeOf(DataType::FP8_E4M3, 64, 10, t).shortRows);
    t = {};
    t.vecs = 4;
    EXPECT_THROW(shapeOf(DataType::FP8_E4M3, 4, 64, t), std::invalid_argument) << "4 vectors a thread";
    EXPECT_THROW(shapeOf(DataType::FP16, 4, 64), std::invalid_argument) << "FP16 labels with FP8 logits";
    EXPECT_THROW(shapeOf(DataType::FP8_E5M2, 4, 64), std::invalid_argument) << "labels of the other FP8 type";

    // The probabilities (FP16) and FP32 labels at the logits' element offset from a vector of 16.
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    Stream stream(0);
    Tensor logits(gpu, TensorDescriptor(DataType::FP8_E4M3, std::vector<uint64_t>{4, 64}));
    Tensor labels(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{4, 64}));
    Tensor probabilities(gpu, TensorDescriptor(DataType::FP16, std::vector<uint64_t>{4, 64}));
    Tensor loss(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{4}));
    ASSERT_EQ(cudaMemsetAsync(logits.getMemPtr(), 0, 4 * 64, stream.getStream()), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(labels.getMemPtr(), 0, 4 * 64 * 4, stream.getStream()), cudaSuccess);
    DenseArgs good;
    good.logits = logits.getMemPtr();
    good.logitsDataType = DataType::FP8_E4M3;
    good.labels = labels.getMemPtr();
    good.labelsDataType = DataType::FP32;
    good.probabilities = probabilities.getMemPtr();
    good.loss = static_cast<float*>(loss.getMemPtr());
    good.rows = 4;
    good.classes = 60;
    EXPECT_NO_THROW(launchCategoricalCrossEntropyWithLogits(good, stream));
    DenseArgs a = good;
    a.logits = static_cast<const uint8_t*>(logits.getMemPtr()) + 3;
    a.labels = static_cast<const uint8_t*>(labels.getMemPtr()) + 12;
    a.probabilities = static_cast<uint8_t*>(probabilities.getMemPtr()) + 6;  // all at element 3: fine
    EXPECT_NO_THROW(launchCategoricalCrossEntropyWithLogits(a, stream));
    a.probabilities = static_cast<uint8_t*>(probabilities.getMemPtr()) + 8;
    EXPECT_ANY_THROW(launchCategoricalCrossEntropyWithLogits(a, stream)) << "probabilities at element 4";
    a.probabilities = static_cast<uint8_t*>(probabilities.getMemPtr()) + 6;
    a.labels = static_cast<const uint8_t*>(labels.getMemPtr()) + 16;
    EXPECT_ANY_THROW(launchCategoricalCrossEntropyWithLogits(a, stream)) << "labels at element 4";
    stream.synchronize();
}

// The sparse categorical cross-entropy kernel against a CPU reference in double: logit dtypes, row lengths (rows
// narrower than a warp, one warp, several warps, 512- and 1024-thread rows, lengths that are not a multiple of 16
// bytes, bases off a 16-byte boundary), every kernel form through the tuning, label / mask / loss dtypes, skipped rows,
// non-finite logits (-inf is a probability of 0; NaN, +inf or no finite logit make the row NaN), active prefixes with
// poisoned inactive rows, the loss alone, the probabilities output (every row before the active count, skipped rows
// included; with and without a gradient), label smoothing, the softmax alone (launchSoftmaxOfLogits: the same probabilities, bit for
// bit), and bit-for-bit repeats. FP8 logits (E4M3, E5M2; no label smoothing): the gradient in FP8, the probabilities in
// FP16.

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/LowPrecisionFloat.h"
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
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

using Args = SparseCategoricalCrossEntropyWithLogitsArgs;
using Tuning = SparseCategoricalCrossEntropyWithLogitsTuning;
using Shape = SparseCategoricalCrossEntropyWithLogitsLaunchShape;

constexpr uint8_t kUntouched = 0xA5;

uint32_t bytesOf(DataType t) {
    switch (t) {
        case DataType::FP32:
        case DataType::UINT32:
            return 4;
        case DataType::FP16:
        case DataType::BF16:
        case DataType::UINT16:
            return 2;
        case DataType::UINT64:
            return 8;
        default:
            return 1;
    }
}
// Half a unit in the last place of a stored value, relative; and half the spacing of the smallest stored values.
double storageRelative(DataType t) {
    if (t == DataType::FP8_E4M3) return 0x1p-4;
    if (t == DataType::FP8_E5M2) return 0x1p-3;
    return t == DataType::FP32 ? 0.0 : (t == DataType::FP16 ? 0x1p-11 : 0x1p-8);
}
double storageFloor(DataType t) {
    if (t == DataType::FP8_E4M3) return 0x1p-10;
    if (t == DataType::FP8_E5M2) return 0x1p-17;
    return t == DataType::FP16 ? 0x1p-25 : 1e-37;
}
// The probabilities' type: the logits', FP16 for FP8 logits.
DataType probabilityTypeOf(DataType logits) { return logits == DataType::FP8_E4M3 || logits == DataType::FP8_E5M2 ? DataType::FP16 : logits; }

void storeFloat(DataType t, void* out, size_t i, float v) {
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
float loadFloat(DataType t, const void* in, size_t i) {
    if (t == DataType::FP32) return static_cast<const float*>(in)[i];
    if (t == DataType::FP16) return __half2float(static_cast<const __half*>(in)[i]);
    if (t == DataType::FP8_E4M3) return static_cast<float>(static_cast<const __nv_fp8_e4m3*>(in)[i]);
    if (t == DataType::FP8_E5M2) return static_cast<float>(static_cast<const __nv_fp8_e5m2*>(in)[i]);
    return __bfloat162float(static_cast<const __nv_bfloat16*>(in)[i]);
}

uint64_t mix(uint64_t a, uint64_t b) {
    uint64_t h = (a + 1) * 0x9E3779B97F4A7C15ULL + b * 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 31;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 29;
    return h;
}
float unit(uint64_t a, uint64_t b) { return static_cast<float>(mix(a, b) >> 40) * 0x1p-23f - 1.0f; }  // [-1, 1)

struct Spec {
    DataType logitsType = DataType::FP32;
    uint64_t rows = 1;
    uint32_t classes = 2;
    bool gradient = true;
    bool probabilities = false;  // the launch also stores softmax(logits)
    bool softmaxOnly = false;    // launchSoftmaxOfLogits: the probabilities alone (no labels, loss or gradient)
    DataType labelsType = DataType::UINT32;
    std::optional<DataType> maskType;
    bool ignore = false;                 // the ignore index is classes / 2
    std::optional<uint64_t> activeRows;  // a device active count (may exceed rows)
    DataType activeType = DataType::UINT32;
    float gradientScale = 1.0f;
    float lossScale = 1.0f;
    float labelSmoothing = 0.0f;      // epsilon
    uint32_t baseOffsetElements = 0;  // logits and gradient both start this many elements into their tensors
    bool specialRows = true;          // rows with -inf, NaN, +inf, no finite logit, a wide spread, labels that are not classes
    Tuning tuning;
    uint64_t seed = 1;
};

struct Outcome {
    Shape shape;
    std::vector<uint8_t> gradientBytes;
    std::vector<uint8_t> lossBytes;
    std::vector<uint8_t> probabilityBytes;
    uint64_t nanRows = 0;  // rows with a NaN or +inf logit or no finite logit
    uint64_t skippedRows = 0;
    uint64_t skippedRowsWithProbabilities = 0;  // skipped rows whose probabilities were checked
};

const char* nameOf(DataType t) {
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
        case DataType::UINT8:
            return "uint8";
        case DataType::UINT16:
            return "uint16";
        case DataType::UINT32:
            return "uint32";
        case DataType::UINT64:
            return "uint64";
        case DataType::BOOLEAN:
            return "boolean";
        default:
            return "?";
    }
}

std::string describe(const Spec& s, const Shape& shape) {
    std::ostringstream text;
    text << (s.softmaxOnly ? "softmax only | " : "") << "logits " << nameOf(s.logitsType) << " rows " << s.rows << " classes " << s.classes
         << " gradient " << s.gradient << " probabilities " << s.probabilities << " labels "
         << nameOf(s.labelsType) << " mask " << (s.maskType.has_value() ? nameOf(s.maskType.value()) : "none")
         << " ignore " << s.ignore << " active " << (s.activeRows.has_value() ? std::to_string(s.activeRows.value()) : std::string("all"))
         << " offset " << s.baseOffsetElements << " smoothing " << s.labelSmoothing << " | " << (shape.singlePass ? "single-pass" : "two-pass") << " vecs " << shape.vecs
         << " threads/row " << shape.threadsPerRow << " rows/block " << shape.rowsPerBlock << " block " << shape.blockThreads << " grid "
         << shape.gridBlocks << " seed " << s.seed;
    return text.str();
}

// Builds the case, launches it and checks every output byte. Returns the outputs for repeat comparisons.
Outcome runAndCheck(const Spec& s) {
    Outcome outcome;
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    Stream stream(0);
    const uint64_t rows = s.rows;
    const uint32_t C = s.classes;
    const uint32_t logitBytes = bytesOf(s.logitsType);
    const DataType probabilityType = probabilityTypeOf(s.logitsType);
    const uint32_t probabilityBytes = bytesOf(probabilityType);
    const uint32_t labelBytes = bytesOf(s.labelsType);
    const uint32_t lossBytes = sizeof(float);  // the loss is FP32
    const uint64_t active = s.activeRows.has_value() ? std::min<uint64_t>(rows, s.activeRows.value()) : rows;
    const uint32_t ignoreIndex = C / 2;
    const uint64_t labelLimit = labelBytes == 1 ? 256ull : (labelBytes == 2 ? 65536ull : (1ull << 32));

    // Host data. Logits are kept as the floats the stored bits decode to.
    std::vector<float> logits(rows * C);
    std::vector<uint8_t> logitStorage((rows * C + s.baseOffsetElements) * logitBytes, 0xFF);
    std::vector<uint32_t> labels(rows);
    std::vector<uint8_t> labelStorage(rows * labelBytes);
    std::vector<uint8_t> keep(rows, 1);
    const uint32_t maskBytes = s.maskType.has_value() ? bytesOf(s.maskType.value()) : 1;
    std::vector<uint8_t> maskStorage(rows * maskBytes, 1);
    void* const logitBase = logitStorage.data() + static_cast<size_t>(s.baseOffsetElements) * logitBytes;
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (uint64_t r = 0; r < rows; ++r) {
        const uint64_t h = mix(s.seed * 1000 + 3, r);
        // Row kinds: 0 ordinary, 1 a few -inf, 2 a NaN, 3 a +inf, 4 no finite logit, 5 a wide spread, 6 all equal,
        // 7 NaN and +inf and -inf, 8 one finite logit.
        uint32_t kind = 0;
        if (s.specialRows && (h & 3u) == 0) kind = 1 + static_cast<uint32_t>((h >> 8) % 8);
        for (uint32_t c = 0; c < C; ++c) {
            float z = 6.0f * unit(s.seed * 7919 + r, c);
            if (kind == 5 && (mix(s.seed * 7919 + r + 9, c) & 7u) == 0) z = 200.0f * unit(s.seed * 7919 + r + 5, c);
            if (kind == 6) z = 1.25f;
            if (kind == 4 || kind == 8) z = -inf;
            logits[r * C + c] = z;
        }
        auto at = [&](uint64_t salt) { return static_cast<uint32_t>(mix(s.seed * 7919 + r + salt, 77) % C); };
        float* row = logits.data() + r * C;
        if (kind == 1) row[at(1)] = row[at(2)] = row[C - 1] = -inf;
        if (kind == 2) row[at(3)] = nan;
        if (kind == 3) row[at(4)] = inf;
        if (kind == 7) {
            row[at(5)] = nan;
            row[at(6)] = inf;
            row[0] = -inf;
        }
        if (kind == 8) row[at(7)] = 0.75f;
        if (r >= active) {
            for (uint32_t c = 0; c < C; ++c) row[c] = nan;  // poison past the active rows
        }
        for (uint32_t c = 0; c < C; ++c) {
            storeFloat(s.logitsType, logitBase, r * C + c, row[c]);
            row[c] = loadFloat(s.logitsType, logitBase, r * C + c);
        }

        uint64_t label = (h >> 20) % C;
        const uint32_t pick = static_cast<uint32_t>((h >> 12) & 15u);
        if (pick == 0) label = 0;
        if (pick == 1) label = C - 1;
        if (pick == 2 && s.specialRows) label = (h >> 40) % 3 == 0 ? labelLimit - 1 : C + (h >> 40) % 3 - 1;  // not a class (when it fits the type)
        if (pick == 3 && s.ignore) label = ignoreIndex;
        if (label >= labelLimit) label = labelLimit - 1;
        labels[r] = static_cast<uint32_t>(label);
        if (labelBytes == 4) std::memcpy(labelStorage.data() + r * 4, &labels[r], 4);
        if (labelBytes == 2) {
            const uint16_t v = static_cast<uint16_t>(label);
            std::memcpy(labelStorage.data() + r * 2, &v, 2);
        }
        if (labelBytes == 1) labelStorage[r] = static_cast<uint8_t>(label);

        if (s.maskType.has_value()) {
            const uint32_t m = static_cast<uint32_t>((h >> 50) & 7u);
            if (s.maskType.value() == DataType::BOOLEAN || s.maskType.value() == DataType::UINT8) {
                const uint8_t v = s.maskType.value() == DataType::BOOLEAN ? (m < 2 ? 0 : 1) : (m < 2 ? 0 : (m == 2 ? 2 : (m == 3 ? 255 : 1)));
                maskStorage[r] = v;
                keep[r] = v != 0;
            } else {
                const float v = m == 0 ? 0.0f : (m == 1 ? 0.5f : (m == 2 ? 0.25f : (m == 3 ? 0.75f : 1.0f)));  // set means above 0.5
                storeFloat(s.maskType.value(), maskStorage.data(), r, v);
                keep[r] = v > 0.5f;
            }
        }
    }

    // Device tensors (cudaMalloc-aligned); logits and gradient may start baseOffsetElements in.
    const uint64_t logitElements = rows * C + s.baseOffsetElements;
    Tensor logitsD(gpu, TensorDescriptor(s.logitsType, std::vector<uint64_t>{logitElements}));
    Tensor gradientD(gpu, TensorDescriptor(s.logitsType, std::vector<uint64_t>{logitElements}));
    Tensor probabilitiesD(gpu, TensorDescriptor(probabilityType, std::vector<uint64_t>{logitElements}));
    Tensor labelsD(gpu, TensorDescriptor(DataType::UINT8, std::vector<uint64_t>{rows * labelBytes}));
    Tensor lossD(gpu, TensorDescriptor(DataType::UINT8, std::vector<uint64_t>{rows * lossBytes}));
    Tensor maskD(gpu, TensorDescriptor(DataType::UINT8, std::vector<uint64_t>{rows * maskBytes}));
    Tensor activeD(gpu, TensorDescriptor(DataType::UINT64, std::vector<uint64_t>{1}));
    cudaStream_t cs = stream.getStream();
    EXPECT_EQ(cudaMemcpyAsync(logitsD.getMemPtr(), logitStorage.data(), logitStorage.size(), cudaMemcpyHostToDevice, cs), cudaSuccess);
    EXPECT_EQ(cudaMemcpyAsync(labelsD.getMemPtr(), labelStorage.data(), labelStorage.size(), cudaMemcpyHostToDevice, cs), cudaSuccess);
    EXPECT_EQ(cudaMemcpyAsync(maskD.getMemPtr(), maskStorage.data(), maskStorage.size(), cudaMemcpyHostToDevice, cs), cudaSuccess);
    EXPECT_EQ(cudaMemsetAsync(gradientD.getMemPtr(), kUntouched, logitElements * logitBytes, cs), cudaSuccess);
    EXPECT_EQ(cudaMemsetAsync(probabilitiesD.getMemPtr(), kUntouched, logitElements * probabilityBytes, cs), cudaSuccess);
    EXPECT_EQ(cudaMemsetAsync(lossD.getMemPtr(), kUntouched, rows * lossBytes, cs), cudaSuccess);
    uint64_t activeStorage = 0;
    if (s.activeRows.has_value()) {
        if (s.activeType == DataType::UINT64) {
            activeStorage = s.activeRows.value();
        } else {
            const uint32_t v = static_cast<uint32_t>(s.activeRows.value());
            std::memcpy(&activeStorage, &v, 4);
            std::memset(reinterpret_cast<uint8_t*>(&activeStorage) + 4, 0xFF, 4);  // a 32-bit count must not be read as 64 bits
        }
        EXPECT_EQ(cudaMemcpyAsync(activeD.getMemPtr(), &activeStorage, 8, cudaMemcpyHostToDevice, cs), cudaSuccess);
    }

    Args args;
    args.logits = static_cast<const uint8_t*>(logitsD.getMemPtr()) + static_cast<size_t>(s.baseOffsetElements) * logitBytes;
    args.logitsDataType = s.logitsType;
    args.gradient = s.gradient ? static_cast<uint8_t*>(gradientD.getMemPtr()) + static_cast<size_t>(s.baseOffsetElements) * logitBytes : nullptr;
    args.probabilities =
        s.probabilities ? static_cast<uint8_t*>(probabilitiesD.getMemPtr()) + static_cast<size_t>(s.baseOffsetElements) * probabilityBytes : nullptr;
    args.labels = labelsD.getMemPtr();
    args.labelsDataType = s.labelsType;
    args.loss = static_cast<float*>(lossD.getMemPtr());
    if (s.maskType.has_value()) {
        args.mask = maskD.getMemPtr();
        args.maskDataType = s.maskType.value();
    }
    if (s.activeRows.has_value()) {
        args.activeRowCount = activeD.getMemPtr();
        args.activeRowCountDataType = s.activeType;
    }
    args.rows = rows;
    args.classes = C;
    args.gradientScale = s.gradientScale;
    args.lossScale = s.lossScale;
    if (s.ignore) args.ignoreIndex = ignoreIndex;
    args.labelSmoothing = s.labelSmoothing;

    // softmaxOnly: the same logits (and active count) into the probabilities alone.
    SoftmaxOfLogitsArgs softmaxArgs;
    softmaxArgs.logits = args.logits;
    softmaxArgs.logitsDataType = s.logitsType;
    softmaxArgs.probabilities = static_cast<uint8_t*>(probabilitiesD.getMemPtr()) + static_cast<size_t>(s.baseOffsetElements) * probabilityBytes;
    softmaxArgs.activeRowCount = args.activeRowCount;
    softmaxArgs.activeRowCountDataType = args.activeRowCountDataType;
    softmaxArgs.rows = rows;
    softmaxArgs.classes = C;
    outcome.shape = s.softmaxOnly ? softmaxOfLogitsLaunchShape(softmaxArgs, 0, s.tuning)
                                  : sparseCategoricalCrossEntropyWithLogitsLaunchShape(args, 0, s.tuning);
    const std::string what = describe(s, outcome.shape);
    if (s.softmaxOnly) {
        launchSoftmaxOfLogits(softmaxArgs, stream, s.tuning);
    } else {
        launchSparseCategoricalCrossEntropyWithLogits(args, stream, s.tuning);
    }
    stream.synchronize();

    outcome.gradientBytes.resize(logitElements * logitBytes);
    outcome.lossBytes.resize(rows * lossBytes);
    outcome.probabilityBytes.resize(logitElements * probabilityBytes);
    EXPECT_EQ(cudaMemcpyAsync(outcome.probabilityBytes.data(), probabilitiesD.getMemPtr(), outcome.probabilityBytes.size(), cudaMemcpyDeviceToHost, stream.getStream()),
              cudaSuccess);
    EXPECT_EQ(cudaMemcpyAsync(outcome.gradientBytes.data(), gradientD.getMemPtr(), outcome.gradientBytes.size(), cudaMemcpyDeviceToHost, stream.getStream()), cudaSuccess);
    EXPECT_EQ(cudaMemcpyAsync(outcome.lossBytes.data(), lossD.getMemPtr(), outcome.lossBytes.size(), cudaMemcpyDeviceToHost, stream.getStream()), cudaSuccess);

    auto untouched = [](const uint8_t* b, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            if (b[i] != kUntouched) return false;
        }
        return true;
    };
    const uint8_t* const gradientBase = outcome.gradientBytes.data() + static_cast<size_t>(s.baseOffsetElements) * logitBytes;
    const uint8_t* const probabilityBase = outcome.probabilityBytes.data() + static_cast<size_t>(s.baseOffsetElements) * probabilityBytes;
    // Tolerances: the kernel's float arithmetic (expf within 2 ulp, sums of up to a few thousand terms) plus the
    // storage rounding.
    const double arithmetic = 2e-5;
    uint64_t failures = 0;
    auto fail = [&](const char* kind, uint64_t r, uint32_t c, double got, double want) {
        if (failures++ < 5) ADD_FAILURE() << kind << " at row " << r << " class " << c << " (label " << labels[r] << "): got " << got << ", want " << want << "\n  " << what;
    };
    EXPECT_TRUE(untouched(outcome.gradientBytes.data(), static_cast<size_t>(s.baseOffsetElements) * logitBytes)) << "bytes before the gradient written\n  " << what;
    EXPECT_TRUE(untouched(outcome.probabilityBytes.data(), static_cast<size_t>(s.baseOffsetElements) * probabilityBytes))
        << "bytes before the probabilities written\n  " << what;
    if (!s.probabilities && !s.softmaxOnly) {
        EXPECT_TRUE(untouched(outcome.probabilityBytes.data(), outcome.probabilityBytes.size())) << "probabilities written unasked\n  " << what;
    }
    if (s.softmaxOnly) {
        EXPECT_TRUE(untouched(outcome.gradientBytes.data(), outcome.gradientBytes.size())) << "gradient written by the softmax\n  " << what;
        EXPECT_TRUE(untouched(outcome.lossBytes.data(), outcome.lossBytes.size())) << "loss written by the softmax\n  " << what;
    }
    // The probabilities of a row: softmax of its logits whatever its label; NaN for a row with a NaN or +inf logit or
    // with no finite logit.
    auto checkProbabilities = [&](uint64_t r) {
        const uint8_t* const q = probabilityBase + r * C * probabilityBytes;
        const float* z = logits.data() + r * C;
        double M = -std::numeric_limits<double>::infinity();
        bool poisoned = false;
        for (uint32_t c = 0; c < C; ++c) {
            if (std::isnan(z[c]) || z[c] == inf) poisoned = true;
            if (std::isfinite(z[c])) M = std::max(M, static_cast<double>(z[c]));
        }
        if (poisoned || !(M > -std::numeric_limits<double>::infinity())) {
            for (uint32_t c = 0; c < C; ++c) {
                if (!std::isnan(loadFloat(probabilityType, q, c))) {
                    fail("row with a NaN / +inf / no finite logit: probability not NaN", r, c, loadFloat(probabilityType, q, c), nan);
                    return;
                }
            }
            return;
        }
        double S = 0.0;
        for (uint32_t c = 0; c < C; ++c) S += std::exp(static_cast<double>(z[c]) - M);
        for (uint32_t c = 0; c < C; ++c) {
            const double want = std::exp(static_cast<double>(z[c]) - M) / S;
            const double got = loadFloat(probabilityType, q, c);
            if (!(std::abs(got - want) <= want * (storageRelative(probabilityType) * 1.05 + arithmetic) + storageFloor(probabilityType) * 1.05)) {
                fail("probability", r, c, got, want);
            }
        }
    };
    for (uint64_t r = 0; r < rows; ++r) {
        const uint8_t* const g = gradientBase + r * C * logitBytes;
        const uint8_t* const l = outcome.lossBytes.data() + r * lossBytes;
        if (r >= active) {
            if (!untouched(g, static_cast<size_t>(C) * logitBytes)) fail("inactive gradient row written", r, 0, 0, 0);
            if (!untouched(l, lossBytes)) fail("inactive loss written", r, 0, 0, 0);
            if (!untouched(probabilityBase + r * C * probabilityBytes, static_cast<size_t>(C) * probabilityBytes)) fail("inactive probability row written", r, 0, 0, 0);
            continue;
        }
        if (s.softmaxOnly) {
            checkProbabilities(r);
            continue;
        }
        if (!s.gradient && !untouched(g, static_cast<size_t>(C) * logitBytes)) fail("gradient written by a loss-only launch", r, 0, 0, 0);
        if (s.probabilities) checkProbabilities(r);
        const float gotLoss = loadFloat(DataType::FP32, outcome.lossBytes.data(), r);
        const uint32_t label = labels[r];
        const bool valid = label < C && !(s.ignore && label == ignoreIndex) && keep[r] != 0;
        if (!valid) {
            ++outcome.skippedRows;
            if (s.probabilities) ++outcome.skippedRowsWithProbabilities;
            if (gotLoss != 0.0f) fail("skipped row's loss", r, 0, gotLoss, 0);
            if (s.gradient) {
                for (size_t b = 0; b < static_cast<size_t>(C) * logitBytes; ++b) {
                    if (g[b] != 0) {
                        fail("skipped row's gradient not zero", r, static_cast<uint32_t>(b / logitBytes), g[b], 0);
                        break;
                    }
                }
            }
            continue;
        }
        // Reference. A NaN or +inf logit, or no finite logit, makes the row's loss and whole gradient row NaN.
        const float* z = logits.data() + r * C;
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
                    if (!std::isnan(loadFloat(s.logitsType, g, c))) {
                        fail("row with a NaN / +inf / no finite logit: gradient not NaN", r, c, loadFloat(s.logitsType, g, c), nan);
                        break;
                    }
                }
            }
            continue;
        }
        double S = 0.0;
        for (uint32_t c = 0; c < C; ++c) S += std::exp(static_cast<double>(z[c]) - M);  // -inf adds 0
        // Label smoothing: (1 - epsilon) at the label, epsilon / C everywhere; the loss is log S + M - the target-weighted
        // logits (a -inf logit makes it +inf when epsilon > 0).
        const double epsilon = static_cast<double>(s.labelSmoothing);
        const double offTarget = epsilon / C;
        double meanShifted = 0.0, meanAbsShifted = 0.0;
        for (uint32_t c = 0; c < C; ++c) {
            meanShifted += (static_cast<double>(z[c]) - M) / C;
            meanAbsShifted += std::abs(static_cast<double>(z[c]) - M) / C;
        }
        const double unscaledLoss = epsilon == 0.0 ? std::log(S) + M - static_cast<double>(z[label])
                                                   : std::log(S) + (1.0 - epsilon) * (M - static_cast<double>(z[label])) - epsilon * meanShifted;
        const double wantLoss = unscaledLoss * static_cast<double>(s.lossScale);
        if (!std::isfinite(wantLoss)) {
            const bool same = std::isnan(wantLoss) ? std::isnan(gotLoss) : gotLoss == static_cast<float>(wantLoss);
            if (!same) fail("non-finite loss", r, 0, gotLoss, wantLoss);
        } else {
            // The kernel sums the row's C shifted logits in float: up to C units in the last place of the mean's terms.
            const double smoothingTerms = epsilon == 0.0 ? 0.0 : epsilon * meanAbsShifted * (1.0 + C * 0x1p-24 / arithmetic);
            const double terms = (std::abs(std::log(S)) + std::abs(M) + std::abs(static_cast<double>(z[label])) + smoothingTerms) *
                                 std::abs(static_cast<double>(s.lossScale));
            const double tolerance = terms * arithmetic + arithmetic;
            if (!(std::abs(static_cast<double>(gotLoss) - wantLoss) <= tolerance)) fail("loss", r, 0, gotLoss, wantLoss);
        }
        if (!s.gradient) continue;
        for (uint32_t c = 0; c < C; ++c) {
            const double soft = std::exp(static_cast<double>(z[c]) - M) / S;
            const double target = c == label ? 1.0 - epsilon + offTarget : offTarget;
            const double want = (soft - target) * static_cast<double>(s.gradientScale);
            // At the label the gradient is (softmax - target) x scale: its error is the softmax's, relative to the scale;
            // elsewhere relative to the softmax and the target it is computed from.
            const double magnitude = c == label ? std::abs(static_cast<double>(s.gradientScale))
                                                : (soft + offTarget) * std::abs(static_cast<double>(s.gradientScale));
            const double tolerance = magnitude * (storageRelative(s.logitsType) * 1.05 + arithmetic) + storageFloor(s.logitsType) * 1.05;
            const double got = loadFloat(s.logitsType, g, c);
            if (!(std::abs(got - want) <= tolerance)) fail("gradient", r, c, got, want);
        }
    }
    EXPECT_EQ(failures, 0u) << what;
    return outcome;
}

DataType labelTypeFor(uint32_t classes, uint64_t i) {
    if (classes <= 200) return i % 3 == 0 ? DataType::UINT8 : (i % 3 == 1 ? DataType::UINT16 : DataType::UINT32);
    return i % 2 == 0 ? DataType::UINT16 : DataType::UINT32;
}
std::optional<DataType> maskTypeFor(uint64_t i) {
    switch (i % 5) {
        case 1:
            return DataType::BOOLEAN;
        case 2:
            return DataType::UINT8;
        case 3:
            return DataType::FP16;
        case 4:
            return DataType::FP32;
        default:
            return std::nullopt;
    }
}

const DataType kLogitTypes[] = {DataType::FP32, DataType::FP16, DataType::BF16};
// FP8 logits have no label-smoothing kernels: their tests are their own.
const DataType kFp8LogitTypes[] = {DataType::FP8_E4M3, DataType::FP8_E5M2};

}  // namespace

TEST(SparseCategoricalCrossEntropyWithLogitsLoss, SmallHandComputedCase) {
    // softmax of (0, ln 2, ln 5) is (1, 2, 5) / 8.
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    Stream stream(0);
    const float logitsHost[6] = {0.0f, std::log(2.0f), std::log(5.0f), 1.0f, 1.0f, 1.0f};
    const uint32_t labelsHost[2] = {1, 2};
    Tensor logits(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{2, 3}));
    Tensor gradient(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{2, 3}));
    Tensor labels(gpu, TensorDescriptor(DataType::UINT32, std::vector<uint64_t>{2}));
    Tensor loss(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{2}));
    ASSERT_EQ(cudaMemcpyAsync(logits.getMemPtr(), logitsHost, sizeof(logitsHost), cudaMemcpyHostToDevice, stream.getStream()), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(labels.getMemPtr(), labelsHost, sizeof(labelsHost), cudaMemcpyHostToDevice, stream.getStream()), cudaSuccess);
    Args args;
    args.logits = logits.getMemPtr();
    args.gradient = gradient.getMemPtr();
    args.labels = labels.getMemPtr();
    args.loss = static_cast<float*>(loss.getMemPtr());
    args.rows = 2;
    args.classes = 3;
    args.gradientScale = 3.0f * 0.25f;  // lossScalingFactor 3, lossWeight 0.25
    args.lossScale = 0.25f;
    launchSparseCategoricalCrossEntropyWithLogits(args, stream);
    stream.synchronize();
    float gotLoss[2], gotGradient[6];
    ASSERT_EQ(cudaMemcpyAsync(gotLoss, loss.getMemPtr(), sizeof(gotLoss), cudaMemcpyDeviceToHost, stream.getStream()), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(gotGradient, gradient.getMemPtr(), sizeof(gotGradient), cudaMemcpyDeviceToHost, stream.getStream()), cudaSuccess);
    EXPECT_NEAR(gotLoss[0], std::log(4.0f) * 0.25f, 1e-6f);
    EXPECT_NEAR(gotLoss[1], std::log(3.0f) * 0.25f, 1e-6f);
    const float want[6] = {0.125f * 0.75f, (0.25f - 1.0f) * 0.75f, 0.625f * 0.75f, 0.25f, 0.25f, (1.0f / 3.0f - 1.0f) * 0.75f};
    for (int i = 0; i < 6; ++i) EXPECT_NEAR(gotGradient[i], want[i], 1e-6f) << i;
}

TEST(SparseCategoricalCrossEntropyWithLogitsLoss, MatchesReferenceAcrossTypesAndShapes) {
    uint64_t i = 0;
    uint64_t nanRows = 0, skipped = 0, skippedWithProbabilities = 0;
    for (const DataType logitsType : kLogitTypes) {
        for (const uint32_t classes : {2u, 3u, 5u, 8u, 9u, 31u, 33u, 64u, 100u, 129u, 256u, 257u, 1000u, 1025u, 4096u, 4097u, 5001u}) {
            for (const uint64_t rows : {1ull, 7ull, 41ull}) {
                Spec s;
                s.logitsType = logitsType;
                s.classes = classes;
                s.rows = rows;
                s.seed = ++i;
                s.labelsType = labelTypeFor(classes, i);
                s.maskType = maskTypeFor(i);
                s.ignore = i % 3 == 0;
                s.gradient = i % 4 != 0;
                s.probabilities = i % 7 < 3;  // with and without a gradient
                if (i % 5 == 0) {
                    s.gradientScale = 32.0f;
                    s.lossScale = 0.5f;
                }
                s.baseOffsetElements = static_cast<uint32_t>(i % 3 == 1 ? 1 + i % 7 : 0);
                s.labelSmoothing = i % 4 == 1 ? 0.1f : (i % 8 == 3 ? 1.0f : 0.0f);
                const Outcome o = runAndCheck(s);
                nanRows += o.nanRows;
                skipped += o.skippedRows;
                skippedWithProbabilities += o.skippedRowsWithProbabilities;
            }
        }
    }
    EXPECT_GT(nanRows, 50u);  // rows with NaN / +inf / no finite logit took part
    EXPECT_GT(skipped, 50u);
    EXPECT_GT(skippedWithProbabilities, 20u);  // skipped rows still get their probabilities
}

TEST(SparseCategoricalCrossEntropyWithLogitsLoss, EveryKernelFormMatchesReference) {
    struct Form {
        Tuning tuning;
        bool gradient;
    };
    std::vector<Form> forms;
    auto add = [&](uint32_t vecs, uint32_t threadsPerRow, uint32_t blockThreads, uint32_t grid, bool twoPass, bool gradient = true) {
        Tuning t;
        t.vecs = vecs;
        t.threadsPerRow = threadsPerRow;
        t.blockThreads = blockThreads;
        t.gridBlocks = grid;
        t.twoPass = twoPass;
        forms.push_back({t, gradient});
    };
    add(1, 0, 0, 0, false);
    add(1, 0, 64, 3, false, false);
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
    for (const DataType logitsType : kLogitTypes) {
        for (const uint32_t classes : {5u, 130u, 257u, 1025u, 2049u}) {
            for (const Form& form : forms) {
                Spec s;
                s.logitsType = logitsType;
                s.classes = classes;
                s.rows = 29;
                s.seed = ++i;
                s.tuning = form.tuning;
                s.gradient = form.gradient;
                s.maskType = maskTypeFor(i);
                s.ignore = true;
                s.activeRows = i % 3 == 0 ? std::optional<uint64_t>(i % 31) : std::nullopt;
                s.activeType = i % 2 == 0 ? DataType::UINT64 : DataType::UINT32;
                s.labelSmoothing = i % 2 == 0 ? 0.2f : 0.0f;
                // A tuning that does not hold this row in one pass is refused; that is tested in RejectsBadArguments.
                Args probe;
                probe.logitsDataType = logitsType;
                probe.rows = s.rows;
                probe.classes = classes;
                Shape shape;
                try {
                    shape = sparseCategoricalCrossEntropyWithLogitsLaunchShape(probe, 0, s.tuning);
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

TEST(SparseCategoricalCrossEntropyWithLogitsLoss, SoftmaxOfLogitsMatchesReferenceAndTheLossKernelsBitForBit) {
    // The softmax alone against the reference (every row kind, active prefixes with poisoned rows past them, bases off a
    // 16-byte boundary, every kernel form), and its bytes against the probabilities the loss launch stores for the same
    // logits and tuning, with and without a gradient: the same bits, NaN for NaN (a NaN's sign bit is not compared).
    auto sameProbabilities = [](DataType type, const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
        if (a.size() != b.size()) return false;
        const uint32_t n = bytesOf(type);
        for (size_t at = 0; at < a.size(); at += n) {
            if (std::memcmp(a.data() + at, b.data() + at, n) == 0) continue;
            if (!(std::isnan(loadFloat(type, a.data() + at, 0)) && std::isnan(loadFloat(type, b.data() + at, 0)))) return false;
        }
        return true;
    };
    uint64_t i = 900;
    uint64_t twoPassRan = 0;
    uint64_t singleRan = 0;
    for (const DataType logitsType : kLogitTypes) {
        const uint32_t VW = 16 / bytesOf(logitsType);
        for (const uint32_t classes : {2u, 3u, 10u, 100u, 257u, 1000u, 4100u, 8100u, 16400u}) {
            for (const int form : {0, 1, 2, 3, 4}) {
                Spec s;
                s.logitsType = logitsType;
                s.classes = classes;
                s.rows = classes > 4000 ? 7 : 29;
                s.seed = ++i;
                s.baseOffsetElements = static_cast<uint32_t>(i % VW);
                s.activeRows = i % 3 == 0 ? std::optional<uint64_t>(i % (s.rows + 2)) : std::nullopt;
                s.activeType = i % 2 == 0 ? DataType::UINT64 : DataType::UINT32;
                if (form == 1) s.tuning.vecs = 1;
                if (form == 2) s.tuning.vecs = 2;
                if (form == 3) s.tuning.vecs = 4;
                if (form == 4) s.tuning.twoPass = true;
                SoftmaxOfLogitsArgs probe;
                probe.logitsDataType = logitsType;
                probe.rows = s.rows;
                probe.classes = classes;
                Shape shape;
                try {
                    shape = softmaxOfLogitsLaunchShape(probe, 0, s.tuning);
                } catch (const std::invalid_argument&) {
                    continue;  // a single-pass form too small for the row
                }
                (shape.singlePass ? singleRan : twoPassRan) += 1;
                s.softmaxOnly = true;
                const Outcome alone = runAndCheck(s);
                s.softmaxOnly = false;
                s.probabilities = true;
                s.gradient = i % 2 == 0;
                s.ignore = true;
                s.maskType = maskTypeFor(i);
                const Outcome withLoss = runAndCheck(s);
                EXPECT_EQ(alone.shape.vecs, withLoss.shape.vecs);
                EXPECT_EQ(alone.shape.threadsPerRow, withLoss.shape.threadsPerRow);
                EXPECT_EQ(alone.shape.singlePass, withLoss.shape.singlePass);
                EXPECT_TRUE(sameProbabilities(logitsType, alone.probabilityBytes, withLoss.probabilityBytes))
                    << nameOf(logitsType) << " classes " << classes << " form " << form << " seed " << s.seed;
            }
        }
    }
    EXPECT_GT(singleRan, 40u);
    EXPECT_GT(twoPassRan, 15u);
}

TEST(SparseCategoricalCrossEntropyWithLogitsLoss, WideRows) {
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
            Spec s;
            s.logitsType = w.type;
            s.classes = w.classes;
            s.rows = 5;
            s.seed = ++i;
            s.gradient = gradient;
            s.ignore = true;
            s.activeRows = i % 2 == 0 ? std::optional<uint64_t>(4) : std::nullopt;
            s.probabilities = i % 3 == 0;
            s.labelSmoothing = gradient ? 0.1f : 0.0f;
            const Outcome o = runAndCheck(s);
            if (!gradient) {
                s.labelSmoothing = 0.05f;  // the loss alone too
                runAndCheck(s);
            }
            EXPECT_EQ(o.shape.singlePass, w.single) << w.classes;
            EXPECT_EQ(o.shape.threadsPerRow, w.expectThreads) << w.classes;
        }
    }
}

TEST(SparseCategoricalCrossEntropyWithLogitsLoss, ManyRoundsABlock) {
    // More rows than one wave of blocks holds: blocks take several rounds (the exchange slots alternate by round).
    uint64_t i = 400;
    for (const DataType logitsType : kLogitTypes) {
        for (const bool twoPass : {false, true}) {
            Spec s;
            s.logitsType = logitsType;
            s.classes = 777;
            s.rows = 613;
            s.seed = ++i;
            s.tuning.twoPass = twoPass;
            s.tuning.vecs = twoPass ? 2 : 1;  // rows wider than a warp
            s.tuning.gridBlocks = 3;
            s.maskType = DataType::BOOLEAN;
            for (const bool probabilities : {false, true}) {
                s.probabilities = probabilities;
                const Outcome o = runAndCheck(s);
                EXPECT_GT(o.shape.threadsPerRow, 32u);
                EXPECT_EQ(o.shape.gridBlocks, 3u);
            }
        }
    }
    Spec narrow;
    narrow.logitsType = DataType::FP16;
    narrow.classes = 64;
    narrow.rows = 100003;
    narrow.seed = ++i;
    narrow.specialRows = false;
    narrow.tuning.gridBlocks = 50;
    const Outcome looping = runAndCheck(narrow);
    EXPECT_EQ(looping.shape.gridBlocks, 50u);
    // With a device active count the launch's own blocks loop: one wave of them, whatever the count turns out to be.
    narrow.tuning.gridBlocks = 0;
    narrow.seed = ++i;
    narrow.activeRows = 70001;
    const Outcome ragged = runAndCheck(narrow);
    const uint64_t raggedRounds = (narrow.rows + ragged.shape.rowsPerBlock - 1) / ragged.shape.rowsPerBlock;
    EXPECT_EQ(ragged.shape.gridBlocks, std::min<uint64_t>(raggedRounds, ragged.shape.residentBlocks));
}

TEST(SparseCategoricalCrossEntropyWithLogitsLoss, RaggedActiveCountGuardsPoisonedInactiveCapacityShortLongShortAndEmpty) {
    static_assert(kRaggedSparseCategoricalCrossEntropyWithLogitsPartitionRequirement == RaggedPartitionRequirement::DEVICE_ACTIVE_COUNT);
    uint64_t i = 500;
    for (const DataType activeType : {DataType::UINT32, DataType::UINT64}) {
        for (const DataType logitsType : kLogitTypes) {
            for (const uint64_t active : {2ull, 6ull, 1ull, 0ull, 5ull, 9ull}) {  // 9: more than the capacity
                Spec s;
                s.logitsType = logitsType;
                s.classes = 37;
                s.rows = 6;
                s.seed = ++i;
                s.activeRows = active;
                s.activeType = activeType;
                s.gradient = i % 4 != 0;
                s.maskType = maskTypeFor(i);
                s.probabilities = i % 2 == 0;
                runAndCheck(s);
            }
        }
    }
}

TEST(SparseCategoricalCrossEntropyWithLogitsLoss, NonFiniteLogitsMakeTheirRowNaNAndNoOther) {
    // Rows: 0 ordinary; 1 one NaN; 2 one +inf; 3 every logit -inf; 4 -inf at its label; 5 all NaN but masked off;
    // 6 ordinary. In the single-pass kernel, the two-pass kernel, and rows wider than a warp and than a block's registers.
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    Stream stream(0);
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr uint64_t rows = 7;
    for (const uint32_t classes : {6u, 1000u, 20011u}) {
        for (const bool twoPass : {false, true}) {
            std::vector<float> logitsHost(rows * classes);
            for (uint64_t i = 0; i < logitsHost.size(); ++i) logitsHost[i] = 4.0f * unit(900 + classes, i);
            const uint32_t labelsHost[rows] = {1, 2, 3, 4, classes - 2, 0, classes - 1};
            const uint8_t maskHost[rows] = {1, 1, 1, 1, 1, 0, 1};
            logitsHost[1 * classes + classes - 1] = nan;
            logitsHost[2 * classes + 0] = inf;
            for (uint32_t c = 0; c < classes; ++c) logitsHost[3 * classes + c] = -inf;
            logitsHost[4 * classes + labelsHost[4]] = -inf;
            for (uint32_t c = 0; c < classes; ++c) logitsHost[5 * classes + c] = nan;

            Tensor logits(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{rows, classes}));
            Tensor gradient(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{rows, classes}));
            Tensor labels(gpu, TensorDescriptor(DataType::UINT32, std::vector<uint64_t>{rows}));
            Tensor mask(gpu, TensorDescriptor(DataType::UINT8, std::vector<uint64_t>{rows}));
            Tensor loss(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{rows}));
            ASSERT_EQ(cudaMemcpyAsync(logits.getMemPtr(), logitsHost.data(), logitsHost.size() * sizeof(float), cudaMemcpyHostToDevice, stream.getStream()), cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(labels.getMemPtr(), labelsHost, sizeof(labelsHost), cudaMemcpyHostToDevice, stream.getStream()), cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(mask.getMemPtr(), maskHost, sizeof(maskHost), cudaMemcpyHostToDevice, stream.getStream()), cudaSuccess);
            Args args;
            args.logits = logits.getMemPtr();
            args.gradient = gradient.getMemPtr();
            args.labels = labels.getMemPtr();
            args.mask = mask.getMemPtr();
            args.maskDataType = DataType::UINT8;
            args.loss = static_cast<float*>(loss.getMemPtr());
            args.rows = rows;
            args.classes = classes;
            Tuning tuning;
            tuning.twoPass = twoPass;
            launchSparseCategoricalCrossEntropyWithLogits(args, stream, tuning);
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
            for (const uint64_t row : {0ull, 6ull}) {  // ordinary rows beside the others
                EXPECT_TRUE(std::isfinite(gotLoss[row])) << what << " row " << row;
                EXPECT_EQ(count(row, isFinite), classes) << what << " row " << row;
                double sum = 0.0;
                for (uint32_t c = 0; c < classes; ++c) sum += got[row * classes + c];
                EXPECT_NEAR(sum, 0.0, 1e-4) << what << " row " << row;  // softmax sums to 1, less the label's 1
            }
            for (const uint64_t row : {1ull, 2ull, 3ull}) {
                EXPECT_TRUE(std::isnan(gotLoss[row])) << what << " row " << row;
                EXPECT_EQ(count(row, isNaN), classes) << what << " row " << row;
            }
            EXPECT_EQ(gotLoss[4], inf) << what;  // the label has probability 0
            EXPECT_EQ(count(4, isFinite), classes) << what;
            EXPECT_EQ(got[4 * classes + labelsHost[4]], -1.0f) << what;
            EXPECT_EQ(gotLoss[5], 0.0f) << what;  // skipped: not read
            EXPECT_EQ(count(5, isZero), classes) << what;
        }
    }
}

TEST(SparseCategoricalCrossEntropyWithLogitsLoss, SameBitsRunToRun) {
    uint64_t i = 600;
    for (const DataType logitsType : kLogitTypes) {
        for (const uint32_t classes : {100u, 1000u, 20011u}) {
            Spec s;
            s.logitsType = logitsType;
            s.classes = classes;
            s.rows = classes > 10000 ? 9 : 301;
            s.seed = ++i;
            s.probabilities = i % 2 == 0;
            const Outcome first = runAndCheck(s);
            const Outcome second = runAndCheck(s);
            EXPECT_EQ(first.gradientBytes, second.gradientBytes) << classes;
            EXPECT_EQ(first.lossBytes, second.lossBytes) << classes;
            EXPECT_EQ(first.probabilityBytes, second.probabilityBytes) << classes;
        }
    }
}

TEST(SparseCategoricalCrossEntropyWithLogitsLoss, LaunchShapes) {
    auto shapeOf = [](DataType type, uint64_t rows, uint64_t classes) {
        Args args;
        args.logitsDataType = type;
        args.rows = rows;
        args.classes = classes;
        return sparseCategoricalCrossEntropyWithLogitsLaunchShape(args, 0);
    };
    // Rows within a warp where four vectors a thread reach; then up to 256 threads; then four vectors up to 512.
    Shape s = shapeOf(DataType::FP16, 2048, 256);
    EXPECT_TRUE(s.singlePass);
    EXPECT_EQ(s.vecs, 1u);
    EXPECT_EQ(s.threadsPerRow, 32u);
    EXPECT_EQ(s.rowsPerBlock, 8u);
    EXPECT_FALSE(s.registerCapped);  // 16-bit logits: no capped kernel
    {
        // FP32 one-vector rows: the register-capped kernel, with the same layout and at least as many of its blocks
        // resident as the uncapped kernel that stores the probabilities too.
        Args args;
        args.logitsDataType = DataType::FP32;
        args.rows = 2048;
        args.classes = 100;
        const Shape c = sparseCategoricalCrossEntropyWithLogitsLaunchShape(args, 0);
        int marker = 0;
        args.probabilities = &marker;
        const Shape u = sparseCategoricalCrossEntropyWithLogitsLaunchShape(args, 0);
        EXPECT_TRUE(c.singlePass);
        EXPECT_EQ(c.vecs, 1u);
        EXPECT_TRUE(c.registerCapped);
        EXPECT_FALSE(u.registerCapped);
        EXPECT_EQ(c.threadsPerRow, u.threadsPerRow);
        EXPECT_EQ(c.blockThreads, u.blockThreads);
        EXPECT_GE(c.residentBlocks, u.residentBlocks);
        // With label smoothing: the smoothing kernel (not capped), the same layout.
        args.probabilities = nullptr;
        args.labelSmoothing = 0.1f;
        const Shape smoothed = sparseCategoricalCrossEntropyWithLogitsLaunchShape(args, 0);
        EXPECT_FALSE(smoothed.registerCapped);
        EXPECT_EQ(smoothed.vecs, 1u);
        EXPECT_EQ(smoothed.threadsPerRow, c.threadsPerRow);
        EXPECT_EQ(smoothed.blockThreads, c.blockThreads);
    }
    s = shapeOf(DataType::FP32, 2048, 256);
    EXPECT_EQ(s.vecs, 2u);
    EXPECT_EQ(s.threadsPerRow, 32u);
    s = shapeOf(DataType::BF16, 2048, 1000);
    EXPECT_EQ(s.vecs, 4u);
    EXPECT_EQ(s.threadsPerRow, 32u);
    s = shapeOf(DataType::FP16, 8192, 4096);
    EXPECT_TRUE(s.singlePass);
    EXPECT_EQ(s.vecs, 2u);
    EXPECT_EQ(s.threadsPerRow, 256u);
    EXPECT_EQ(s.rowsPerBlock, 1u);
    s = shapeOf(DataType::FP32, 8192, 4096);
    EXPECT_EQ(s.vecs, 4u);
    EXPECT_EQ(s.threadsPerRow, 256u);
    s = shapeOf(DataType::FP16, 8192, 16384);
    EXPECT_TRUE(s.singlePass);
    EXPECT_EQ(s.threadsPerRow, 512u);
    // A block a round. Blocks loop, one wave of them, under the L2 bound below and with a device active count (rounds
    // past the count are not known to the launch); a tuned grid is taken as given.
    int marker = 0;  // a gradient / active count pointer for shape queries (never dereferenced)
    for (const uint64_t classes : {32768ull, 50257ull, 151936ull}) {
        s = shapeOf(DataType::FP16, 8192, classes);
        EXPECT_FALSE(s.singlePass) << classes;
        EXPECT_EQ(s.vecs, 2u);
        EXPECT_EQ(s.threadsPerRow, 1024u);
        EXPECT_EQ(s.rowsPerBlock, 1u);
        EXPECT_EQ(s.gridBlocks, 8192u);
    }
    for (const uint64_t rows : {100ull, 5000ull, 8192ull, 32768ull, 100003ull, 4000000ull}) {
        Args args;
        args.logitsDataType = DataType::FP16;
        args.rows = rows;
        args.classes = 256;
        s = sparseCategoricalCrossEntropyWithLogitsLaunchShape(args, 0);
        const uint64_t rounds = (rows + s.rowsPerBlock - 1) / s.rowsPerBlock;
        EXPECT_EQ(s.gridBlocks, rounds) << rows;
        args.activeRowCount = &marker;
        const Shape ragged = sparseCategoricalCrossEntropyWithLogitsLaunchShape(args, 0);
        EXPECT_EQ(ragged.gridBlocks, std::min<uint64_t>(rounds, ragged.residentBlocks)) << rows;
        Tuning t;
        t.gridBlocks = 77;
        EXPECT_EQ(sparseCategoricalCrossEntropyWithLogitsLaunchShape(args, 0, t).gridBlocks, std::min<uint64_t>(rounds, 77)) << rows;
    }
    // Rows that are not a whole number of vectors, up to 40 of them, with 32768 threads or more: fewer lanes a row. Where
    // the launch stores: two vectors a lane, single pass (the probabilities and the softmax alone too). The loss alone,
    // 5 vectors on: a lane every 8 vectors, two-pass (reading once).
    {
        Tuning rowKernel;  // the row kernel where the short-row form would take the row
        rowKernel.shortRows = 2;
        auto narrowOf = [&](DataType type, uint64_t rows, uint64_t classes, bool gradient, Tuning tuning = {}) {
            Args args;
            args.logitsDataType = type;
            args.rows = rows;
            args.classes = classes;
            args.gradient = gradient ? &marker : nullptr;
            return sparseCategoricalCrossEntropyWithLogitsLaunchShape(args, 0, tuning);
        };
        Shape n = narrowOf(DataType::FP16, 65536, 100, false);  // 13 vectors
        EXPECT_FALSE(n.shortRows);
        EXPECT_FALSE(n.singlePass);
        EXPECT_EQ(n.threadsPerRow, 2u);
        EXPECT_EQ(n.rowsPerBlock, 128u);
        n = narrowOf(DataType::FP16, 65536, 100, true);  // 8 lanes of two vectors
        EXPECT_FALSE(n.shortRows);
        EXPECT_TRUE(n.singlePass);
        EXPECT_EQ(n.vecs, 2u);
        EXPECT_EQ(n.threadsPerRow, 8u);
        n = narrowOf(DataType::FP16, 2048, 100, true);  // 2048 x 8 threads: a lane a vector
        EXPECT_EQ(n.vecs, 1u);
        EXPECT_EQ(n.threadsPerRow, 16u);
        n = narrowOf(DataType::BF16, 16384, 255, true);  // 32 vectors
        EXPECT_EQ(n.vecs, 2u);
        EXPECT_EQ(n.threadsPerRow, 16u);
        n = narrowOf(DataType::FP16, 65536, 50, false);  // the loss alone, 7 vectors: one lane a row
        EXPECT_FALSE(n.shortRows);
        EXPECT_FALSE(n.singlePass);
        EXPECT_EQ(n.threadsPerRow, 1u);
        n = narrowOf(DataType::FP16, 16384, 50, false);  // 16384 threads: a lane a vector
        EXPECT_TRUE(n.singlePass);
        EXPECT_EQ(n.vecs, 1u);
        EXPECT_EQ(n.threadsPerRow, 8u);
        n = narrowOf(DataType::FP16, 65536, 50, true, rowKernel);  // with a gradient, 7 vectors: 4 lanes
        EXPECT_FALSE(n.shortRows);
        EXPECT_EQ(n.vecs, 2u);
        EXPECT_EQ(n.threadsPerRow, 4u);
        n = narrowOf(DataType::FP32, 65536, 50, false);  // 13 vectors
        EXPECT_FALSE(n.singlePass);
        EXPECT_EQ(n.threadsPerRow, 2u);
        n = narrowOf(DataType::FP32, 65536, 50, true);
        EXPECT_FALSE(n.shortRows);  // FP32: the row kernel
        EXPECT_TRUE(n.singlePass);
        EXPECT_EQ(n.vecs, 2u);
        EXPECT_EQ(n.threadsPerRow, 8u);
        n = narrowOf(DataType::FP32, 16384, 10, true);  // 3 vectors: 2 lanes, 32768 threads
        EXPECT_FALSE(n.shortRows);
        EXPECT_EQ(n.vecs, 2u);
        EXPECT_EQ(n.threadsPerRow, 2u);
        n = narrowOf(DataType::FP16, 65536, 12, true);  // two vectors on 8 bytes: a lane a vector
        EXPECT_FALSE(n.shortRows);
        EXPECT_EQ(n.vecs, 1u);
        EXPECT_EQ(n.threadsPerRow, 2u);
        n = narrowOf(DataType::FP32, 65536, 6, true);  // FP32 two vectors on 8 bytes: one lane all the same
        EXPECT_EQ(n.vecs, 2u);
        EXPECT_EQ(n.threadsPerRow, 1u);
        n = narrowOf(DataType::FP32, 65536, 7, true);  // two vectors, 28 bytes: one lane
        EXPECT_EQ(n.vecs, 2u);
        EXPECT_EQ(n.threadsPerRow, 1u);
        n = narrowOf(DataType::FP32, 65536, 100, false);  // 400 bytes, a whole number of vectors
        EXPECT_TRUE(n.singlePass);
        EXPECT_EQ(n.threadsPerRow, 32u);
        n = narrowOf(DataType::FP16, 65536, 128, true);  // a whole number of vectors
        EXPECT_TRUE(n.singlePass);
        EXPECT_EQ(n.vecs, 1u);
        EXPECT_EQ(n.threadsPerRow, 16u);
        n = narrowOf(DataType::FP16, 65536, 500, true);  // 63 vectors
        EXPECT_TRUE(n.singlePass);
        EXPECT_EQ(n.vecs, 2u);
        EXPECT_EQ(n.threadsPerRow, 32u);
        Tuning asked;  // a row-kernel choice asked for: as asked
        asked.threadsPerRow = 16;
        n = narrowOf(DataType::FP16, 65536, 100, true, asked);
        EXPECT_TRUE(n.singlePass);
        EXPECT_EQ(n.vecs, 1u);
        EXPECT_EQ(n.threadsPerRow, 16u);
        // The probabilities, with and without a gradient, and the softmax alone: the same lanes (the dense-label launch's
        // too), so the same bits.
        Args predicting;
        predicting.logitsDataType = DataType::FP16;
        predicting.rows = 65536;
        predicting.classes = 100;
        predicting.gradient = &marker;
        predicting.probabilities = &marker;
        n = sparseCategoricalCrossEntropyWithLogitsLaunchShape(predicting, 0);
        EXPECT_EQ(n.vecs, 2u);
        EXPECT_EQ(n.threadsPerRow, 8u);
        predicting.gradient = nullptr;
        n = sparseCategoricalCrossEntropyWithLogitsLaunchShape(predicting, 0);
        EXPECT_EQ(n.vecs, 2u);
        EXPECT_EQ(n.threadsPerRow, 8u);
        SoftmaxOfLogitsArgs softmax;
        softmax.logitsDataType = DataType::FP16;
        softmax.rows = 65536;
        softmax.classes = 100;
        const Shape alone = softmaxOfLogitsLaunchShape(softmax, 0);
        EXPECT_TRUE(alone.singlePass);
        EXPECT_EQ(alone.vecs, 2u);
        EXPECT_EQ(alone.threadsPerRow, 8u);
    }
    s = shapeOf(DataType::FP32, 3, 151936);
    EXPECT_EQ(s.gridBlocks, 3u);  // never more blocks than rounds
    s = shapeOf(DataType::FP16, 20, 256);
    EXPECT_EQ(s.gridBlocks, 3u);  // 20 rows, 8 a block
    EXPECT_GE(s.residentBlocks, 1u);

    // Two passes with a gradient: the blocks in flight are cut to keep the rows in flight to a quarter of L2 (the second
    // read of a row should be a cache read), but to no fewer than 3/8 of the blocks the GPU holds; those blocks loop. The
    // loss alone has no bound.
    cudaDeviceProp properties;
    ASSERT_EQ(cudaGetDeviceProperties(&properties, 0), cudaSuccess);
    const uint64_t quarterOfL2 = static_cast<uint64_t>(properties.l2CacheSize) / 4;
    for (const DataType type : {DataType::FP16, DataType::FP32}) {
        for (const uint64_t classes : {32768ull, 151936ull, 1000003ull}) {
            Args args;
            args.logitsDataType = type;
            args.rows = 8192;
            args.classes = classes;
            const Shape eval = sparseCategoricalCrossEntropyWithLogitsLaunchShape(args, 0);
            args.gradient = &marker;
            const Shape train = sparseCategoricalCrossEntropyWithLogitsLaunchShape(args, 0);
            EXPECT_FALSE(train.singlePass);
            EXPECT_EQ(eval.gridBlocks, args.rows) << classes;
            EXPECT_EQ(train.residentBlocks, eval.residentBlocks) << classes;
            const uint64_t resident = train.residentBlocks;
            const uint64_t rowBytes = classes * (type == DataType::FP32 ? 4 : 2);
            const uint64_t fewest = (resident * 3 + 7) / 8;
            const uint64_t wave = quarterOfL2 == 0 ? resident : std::min(resident, std::max(fewest, quarterOfL2 / rowBytes));
            EXPECT_EQ(train.gridBlocks, wave < resident ? std::min<uint64_t>(args.rows, wave) : args.rows) << classes;
            args.activeRowCount = &marker;  // a device count: the same count of looping blocks, or one wave of them
            EXPECT_EQ(sparseCategoricalCrossEntropyWithLogitsLaunchShape(args, 0).gridBlocks, std::min<uint64_t>(args.rows, wave)) << classes;
            args.gradient = nullptr;
            EXPECT_EQ(sparseCategoricalCrossEntropyWithLogitsLaunchShape(args, 0).gridBlocks, std::min<uint64_t>(args.rows, resident)) << classes;
            // The probabilities are stored by the second pass: the bound holds without a gradient too. (Blocks of the
            // kernel that stores them: its own resident count.)
            args.activeRowCount = nullptr;
            args.probabilities = &marker;
            const Shape predicting = sparseCategoricalCrossEntropyWithLogitsLaunchShape(args, 0);
            const uint64_t predictingFewest = (static_cast<uint64_t>(predicting.residentBlocks) * 3 + 7) / 8;
            const uint64_t predictingWave = quarterOfL2 == 0 ? predicting.residentBlocks
                                                             : std::min<uint64_t>(predicting.residentBlocks, std::max(predictingFewest, quarterOfL2 / rowBytes));
            EXPECT_EQ(predicting.gridBlocks, predictingWave < predicting.residentBlocks ? std::min<uint64_t>(args.rows, predictingWave) : args.rows) << classes;
            // The softmax alone: the probabilities launch's layout, and the bound of its second pass.
            {
                SoftmaxOfLogitsArgs softmax;
                softmax.logitsDataType = type;
                softmax.rows = args.rows;
                softmax.classes = classes;
                const Shape alone = softmaxOfLogitsLaunchShape(softmax, 0);
                EXPECT_FALSE(alone.singlePass) << classes;
                EXPECT_EQ(alone.vecs, predicting.vecs) << classes;
                EXPECT_EQ(alone.threadsPerRow, predicting.threadsPerRow) << classes;
                EXPECT_EQ(alone.blockThreads, predicting.blockThreads) << classes;
                const uint64_t aloneFewest = (static_cast<uint64_t>(alone.residentBlocks) * 3 + 7) / 8;
                const uint64_t aloneWave =
                    quarterOfL2 == 0 ? alone.residentBlocks : std::min<uint64_t>(alone.residentBlocks, std::max(aloneFewest, quarterOfL2 / rowBytes));
                EXPECT_EQ(alone.gridBlocks, aloneWave < alone.residentBlocks ? std::min<uint64_t>(args.rows, aloneWave) : args.rows) << classes;
            }
            args.probabilities = nullptr;
            if (resident * rowBytes <= quarterOfL2) EXPECT_EQ(wave, resident) << classes;  // rows that fit: no bound
        }
    }
}

// Whether the short-row form holds a row of `classes` with G lanes a row (0: the launch's choice): up to 512 classes,
// G a power of two up to 32, at most 16 elements a lane.
bool shortFormHolds(uint32_t classes, uint32_t lanes) {
    if (classes < 2 || classes > 512) return false;
    if (lanes == 0) return true;
    if (lanes > 32 || (lanes & (lanes - 1)) != 0) return false;
    return (classes + lanes - 1) / lanes <= 16;
}

// The short-row form (a group of lanes a row), forced on for any row it holds (16-bit logits; FP32 runs the row
// kernel), at the launch's G and at given G: every row kind, label, mask, ignore index, smoothing, active count and loss
// type against the reference, rows of whole vectors too, logits off a 16-byte boundary too, small grids, and the
// softmax alone storing the bits the loss launch stores at the same G.
TEST(SparseCategoricalCrossEntropyWithLogitsLoss, ShortRowsFormMatchesReference) {
    auto sameProbabilities = [](DataType type, const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
        if (a.size() != b.size()) return false;
        const uint32_t n = bytesOf(type);
        for (size_t at = 0; at < a.size(); at += n) {
            if (std::memcmp(a.data() + at, b.data() + at, n) == 0) continue;
            if (!(std::isnan(loadFloat(type, a.data() + at, 0)) && std::isnan(loadFloat(type, b.data() + at, 0)))) return false;
        }
        return true;
    };
    const uint32_t laneChoices[] = {0, 1, 2, 4, 8, 16, 32};
    uint64_t i = 2000;
    uint32_t shortRan = 0, multiGroupRan = 0, offBoundary = 0, declined = 0, fp32Declined = 0;
    for (const DataType logitsType : kLogitTypes) {
        const uint32_t VW = 16 / bytesOf(logitsType);
        for (const uint32_t classes : {2u, 3u, 5u, 10u, 17u, 32u, 33u, 100u, 127u, 256u, 300u, 512u, 513u, 1000u}) {
            for (const uint64_t rows : {1ull, 37ull, 1001ull}) {
                Spec s;
                s.logitsType = logitsType;
                s.classes = classes;
                s.rows = rows;
                s.seed = ++i;
                s.tuning.shortRows = 1;
                s.tuning.threadsPerRow = laneChoices[i % 7];
                if (i % 4 == 2) s.tuning.gridBlocks = 2;  // blocks looping over several rounds
                s.gradient = i % 4 != 0;
                s.maskType = maskTypeFor(i);
                s.ignore = i % 3 != 0;
                s.labelsType = i % 3 == 0 ? DataType::UINT8 : (i % 3 == 1 ? DataType::UINT16 : DataType::UINT32);
                if (classes > 255 && s.labelsType == DataType::UINT8) s.labelsType = DataType::UINT16;
                s.activeRows = i % 5 == 0 ? std::optional<uint64_t>(i % (rows + 3)) : std::nullopt;
                s.activeType = i % 2 == 0 ? DataType::UINT64 : DataType::UINT32;
                s.labelSmoothing = i % 7 < 2 ? 0.15f : 0.0f;
                if (i % 5 == 1) {
                    s.gradientScale = 8.0f;
                    s.lossScale = 0.5f;
                }
                if (i % 3 == 1) {
                    s.baseOffsetElements = 1 + static_cast<uint32_t>(i % (VW - 1));  // off a 16-byte boundary
                    ++offBoundary;
                }
                const Outcome withLoss = runAndCheck(s);
                const bool holds = bytesOf(logitsType) == 2 && shortFormHolds(classes, s.tuning.threadsPerRow);
                EXPECT_EQ(withLoss.shape.shortRows, holds) << nameOf(logitsType) << " classes " << classes << " lanes "
                                                           << s.tuning.threadsPerRow;
                if (!withLoss.shape.shortRows) {
                    ++declined;
                    if (logitsType == DataType::FP32 && shortFormHolds(classes, s.tuning.threadsPerRow)) ++fp32Declined;
                    continue;
                }
                ++shortRan;
                if (s.tuning.threadsPerRow != 0) EXPECT_EQ(withLoss.shape.threadsPerRow, s.tuning.threadsPerRow);
                if (withLoss.shape.threadsPerRow > 1) ++multiGroupRan;
                EXPECT_EQ(withLoss.shape.blockThreads, 256u);
                EXPECT_EQ(withLoss.shape.rowsPerBlock * withLoss.shape.threadsPerRow, 256u);
                EXPECT_LE(withLoss.shape.vecs, 16u);
                // With the probabilities, and the softmax alone: the same bits.
                s.probabilities = true;
                const Outcome predicting = runAndCheck(s);
                EXPECT_TRUE(predicting.shape.shortRows);
                s.softmaxOnly = true;
                const Outcome alone = runAndCheck(s);
                EXPECT_TRUE(alone.shape.shortRows);
                EXPECT_TRUE(sameProbabilities(logitsType, alone.probabilityBytes, predicting.probabilityBytes))
                    << nameOf(logitsType) << " classes " << classes << " rows " << rows;
            }
        }
    }
    EXPECT_GE(shortRan, 50u);
    EXPECT_GT(multiGroupRan, 40u);
    EXPECT_GT(offBoundary, 40u);
    EXPECT_GT(declined, 20u);
    EXPECT_GT(fp32Declined, 20u);
}

// The short-row form over many rounds a block at every G (one lane a row too), FP16 and BF16: the loss alone,
// training, the probabilities and the softmax alone, against the reference, and the softmax alone storing the
// probabilities' bits. A block takes about 8 rounds, so a warp's slice is reused while its lanes are at different
// points of the last round.
TEST(SparseCategoricalCrossEntropyWithLogitsLoss, ShortRowsManyRoundsMatchReference) {
    auto sameBits = [](DataType type, const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
        if (a.size() != b.size()) return false;
        const uint32_t n = bytesOf(type);
        for (size_t at = 0; at < a.size(); at += n) {
            if (std::memcmp(a.data() + at, b.data() + at, n) == 0) continue;
            if (!(std::isnan(loadFloat(type, a.data() + at, 0)) && std::isnan(loadFloat(type, b.data() + at, 0)))) return false;
        }
        return true;
    };
    uint64_t i = 2600;
    uint32_t ran = 0, oneLane = 0;
    for (const DataType logitsType : {DataType::FP16, DataType::BF16}) {
        for (const uint32_t lanes : {1u, 2u, 4u, 8u, 16u, 32u}) {
            for (const uint32_t classes : {3u, 10u, 16u, 33u, 100u}) {
                if ((classes + lanes - 1) / lanes > 16) continue;
                std::vector<uint8_t> probabilities;
                for (uint32_t kind = 0; kind < 4; ++kind) {  // the loss alone, training, with the probabilities, the softmax alone
                    Spec s;
                    s.logitsType = logitsType;
                    s.classes = classes;
                    s.rows = 1001;
                    s.seed = 2600 + lanes * 1000 + classes;  // the same logits for every kind
                    s.tuning.shortRows = 1;
                    s.tuning.threadsPerRow = lanes;
                    s.tuning.gridBlocks = static_cast<uint32_t>((1001 / (256 / lanes) + 8) / 8);
                    s.gradient = kind == 1 || kind == 2;
                    s.probabilities = kind >= 2;
                    s.softmaxOnly = kind == 3;
                    s.ignore = ++i % 2 == 0;
                    s.maskType = maskTypeFor(i);
                    if (classes % 3 == 0) s.baseOffsetElements = 1;
                    const Outcome o = runAndCheck(s);
                    EXPECT_TRUE(o.shape.shortRows);
                    EXPECT_EQ(o.shape.threadsPerRow, lanes);
                    if (kind == 2) probabilities = o.probabilityBytes;
                    if (kind == 3) {
                        EXPECT_TRUE(sameBits(logitsType, o.probabilityBytes, probabilities)) << nameOf(logitsType) << " " << classes << " lanes " << lanes;
                    }
                    ++ran;
                    if (lanes == 1) ++oneLane;
                }
            }
        }
    }
    EXPECT_GE(ran, 80u);
    EXPECT_GE(oneLane, 12u);
}

TEST(SparseCategoricalCrossEntropyWithLogitsLoss, ShortRowsLaunchShapes) {
    int marker = 0;
    auto shapeOf = [&](DataType type, uint64_t rows, uint64_t classes, Tuning tuning = {}, const void* logits = nullptr, bool gradient = true) {
        Args args;
        args.logitsDataType = type;
        args.logits = logits;
        args.gradient = gradient ? &marker : nullptr;
        args.rows = rows;
        args.classes = classes;
        return sparseCategoricalCrossEntropyWithLogitsLaunchShape(args, 0, tuning);
    };
    // The launch's own choice: 16-bit rows not on an 8-byte boundary, at most 128 bytes, where the launch stores. Its
    // G: the fewest lanes holding 8 elements each (FP16 x 10: 2 lanes, 128 rows a block).
    Shape s = shapeOf(DataType::FP16, 65536, 10);
    EXPECT_TRUE(s.shortRows);
    EXPECT_TRUE(s.singlePass);
    EXPECT_EQ(s.threadsPerRow, 2u);
    EXPECT_EQ(s.rowsPerBlock, 128u);
    EXPECT_EQ(s.vecs, 5u);
    EXPECT_EQ(s.blockThreads, 256u);
    EXPECT_EQ(s.gridBlocks, 512u);
    s = shapeOf(DataType::BF16, 2048, 50);  // 100 bytes: 8 lanes (7 each)
    EXPECT_TRUE(s.shortRows);
    EXPECT_EQ(s.threadsPerRow, 8u);
    EXPECT_EQ(s.vecs, 7u);
    for (const uint64_t classes : {3ull, 6ull, 7ull, 14ull, 30ull, 63ull}) {
        EXPECT_TRUE(shapeOf(DataType::FP16, 16384, classes).shortRows) << classes;
    }
    for (const uint64_t classes : {4ull, 8ull, 12ull, 20ull, 64ull, 66ull, 100ull, 127ull}) {  // on 8 bytes, a vector, or past 128 bytes
        EXPECT_FALSE(shapeOf(DataType::FP16, 16384, classes).shortRows) << classes;
    }
    EXPECT_FALSE(shapeOf(DataType::FP32, 65536, 5).shortRows);   // 16-bit only
    EXPECT_FALSE(shapeOf(DataType::FP16, 65536, 10, {}, nullptr, false).shortRows);  // the loss alone: the row kernel
    {
        Tuning rowKernel;  // a row-kernel choice asked for: the row kernel
        rowKernel.threadsPerRow = 2;
        EXPECT_FALSE(shapeOf(DataType::FP16, 65536, 10, rowKernel).shortRows);
    }
    // Forced: wherever it holds the row, 16-bit, with or without stores. The loss alone: the fewest lanes holding 16
    // elements each where that leaves 32768 threads, else 8 each. 512 classes: 32 lanes (16 each); 513 and 1000
    // classes and FP32: not held.
    Tuning forced;
    forced.shortRows = 1;
    s = shapeOf(DataType::FP16, 65536, 10, forced, nullptr, false);
    EXPECT_TRUE(s.shortRows);
    EXPECT_EQ(s.threadsPerRow, 1u);
    EXPECT_EQ(s.rowsPerBlock, 256u);
    EXPECT_EQ(s.vecs, 10u);
    EXPECT_EQ(s.gridBlocks, 256u);
    s = shapeOf(DataType::FP16, 16384, 10, forced, nullptr, false);
    EXPECT_EQ(s.threadsPerRow, 2u);
    s = shapeOf(DataType::BF16, 16384, 100, forced, nullptr, false);
    EXPECT_TRUE(s.shortRows);
    EXPECT_EQ(s.threadsPerRow, 8u);
    EXPECT_EQ(s.rowsPerBlock, 32u);
    EXPECT_EQ(s.vecs, 13u);
    s = shapeOf(DataType::BF16, 16384, 100, forced);
    EXPECT_EQ(s.threadsPerRow, 16u);
    EXPECT_EQ(s.rowsPerBlock, 16u);
    EXPECT_EQ(s.vecs, 7u);
    s = shapeOf(DataType::BF16, 16384, 512, forced);
    EXPECT_TRUE(s.shortRows);
    EXPECT_EQ(s.threadsPerRow, 32u);
    EXPECT_EQ(s.vecs, 16u);
    EXPECT_TRUE(shapeOf(DataType::FP16, 16384, 64, forced).shortRows);  // whole vectors too
    EXPECT_FALSE(shapeOf(DataType::BF16, 16384, 513, forced).shortRows);
    EXPECT_FALSE(shapeOf(DataType::FP16, 16384, 1000, forced).shortRows);
    EXPECT_FALSE(shapeOf(DataType::FP32, 16384, 10, forced).shortRows);
    // Lanes a row from the tuning: 4 for 10 classes (3 each); 1 lane cannot hold 100; 64 is past a warp.
    Tuning lanes = forced;
    lanes.threadsPerRow = 4;
    s = shapeOf(DataType::FP16, 16384, 10, lanes);
    EXPECT_TRUE(s.shortRows);
    EXPECT_EQ(s.threadsPerRow, 4u);
    EXPECT_EQ(s.rowsPerBlock, 64u);
    EXPECT_EQ(s.vecs, 3u);
    lanes.threadsPerRow = 1;
    EXPECT_FALSE(shapeOf(DataType::FP16, 16384, 100, lanes).shortRows);
    lanes.threadsPerRow = 64;
    EXPECT_FALSE(shapeOf(DataType::FP16, 16384, 100, lanes).shortRows);
    // Any alignment; shortRows 2 never (the launch's own choice too).
    EXPECT_TRUE(shapeOf(DataType::FP16, 16384, 10, forced, reinterpret_cast<const void*>(uintptr_t{2})).shortRows);
    EXPECT_TRUE(shapeOf(DataType::FP16, 16384, 10, {}, reinterpret_cast<const void*>(uintptr_t{2})).shortRows);
    Tuning never;
    never.shortRows = 2;
    EXPECT_FALSE(shapeOf(DataType::FP16, 16384, 10, never).shortRows);
    EXPECT_FALSE(shapeOf(DataType::FP16, 65536, 10, never).shortRows);
    // A device active count: one wave of blocks looping over the rounds; a tuned grid as given.
    {
        Args args;
        args.logitsDataType = DataType::FP16;
        args.rows = 4000000;
        args.classes = 10;
        args.gradient = &marker;
        args.activeRowCount = &marker;
        const Shape ragged = sparseCategoricalCrossEntropyWithLogitsLaunchShape(args, 0);
        EXPECT_TRUE(ragged.shortRows);
        EXPECT_EQ(ragged.gridBlocks, std::min<uint64_t>((args.rows + 127) / 128, ragged.residentBlocks));
        Tuning t;
        t.gridBlocks = 5;
        EXPECT_EQ(sparseCategoricalCrossEntropyWithLogitsLaunchShape(args, 0, t).gridBlocks, 5u);
    }
    // The probabilities without a gradient, and the softmax alone: the same choice and layout (the same bits).
    {
        Args args;
        args.logitsDataType = DataType::FP16;
        args.rows = 65536;
        args.classes = 10;
        args.probabilities = &marker;
        const Shape predicting = sparseCategoricalCrossEntropyWithLogitsLaunchShape(args, 0);
        EXPECT_TRUE(predicting.shortRows);
        EXPECT_EQ(predicting.threadsPerRow, 2u);
    }
    SoftmaxOfLogitsArgs softmax;
    softmax.logitsDataType = DataType::FP16;
    softmax.rows = 65536;
    softmax.classes = 10;
    Shape alone = softmaxOfLogitsLaunchShape(softmax, 0);
    EXPECT_TRUE(alone.shortRows);
    EXPECT_EQ(alone.threadsPerRow, 2u);
    EXPECT_EQ(alone.rowsPerBlock, 128u);
    softmax.classes = 20;
    EXPECT_FALSE(softmaxOfLogitsLaunchShape(softmax, 0).shortRows);
    softmax.classes = 50;
    alone = softmaxOfLogitsLaunchShape(softmax, 0);
    EXPECT_TRUE(alone.shortRows);
    EXPECT_EQ(alone.threadsPerRow, 8u);
}

TEST(SparseCategoricalCrossEntropyWithLogitsLoss, RejectsBadArguments) {
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    Stream stream(0);
    Tensor logits(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{4, 64}));
    Tensor gradient(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{4, 64}));
    Tensor labels(gpu, TensorDescriptor(DataType::UINT32, std::vector<uint64_t>{4}));
    Tensor loss(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{4}));
    ASSERT_EQ(cudaMemsetAsync(logits.getMemPtr(), 0, 4 * 64 * 4, stream.getStream()), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(labels.getMemPtr(), 0, 4 * 4, stream.getStream()), cudaSuccess);
    Args good;
    good.logits = logits.getMemPtr();
    good.gradient = gradient.getMemPtr();
    good.labels = labels.getMemPtr();
    good.loss = static_cast<float*>(loss.getMemPtr());
    good.rows = 4;
    good.classes = 60;
    EXPECT_NO_THROW(launchSparseCategoricalCrossEntropyWithLogits(good, stream));
    auto expectThrow = [&](const char* what, const Args& args, const Tuning& tuning = {}) {
        EXPECT_ANY_THROW(launchSparseCategoricalCrossEntropyWithLogits(args, stream, tuning)) << what;
    };
    Args a = good;
    a.classes = 1;
    expectThrow("one class", a);
    a = good;
    a.classes = 1ull << 31;
    expectThrow("2^31 classes", a);
    a = good;
    a.logitsDataType = DataType::FP64;
    expectThrow("FP64 logits", a);
    a = good;
    a.labelsDataType = DataType::INT32;
    expectThrow("INT32 labels", a);
    a = good;
    a.mask = labels.getMemPtr();
    a.maskDataType = DataType::UINT32;
    expectThrow("UINT32 mask", a);
    a = good;
    a.activeRowCount = labels.getMemPtr();
    a.activeRowCountDataType = DataType::FP32;
    expectThrow("FP32 active count", a);
    a = good;
    a.logits = nullptr;
    expectThrow("no logits", a);
    a = good;
    a.gradient = static_cast<uint8_t*>(gradient.getMemPtr()) + 4;  // not at the logits' offset from a 16-byte boundary
    expectThrow("gradient off the logits' alignment", a);
    a = good;
    a.probabilities = static_cast<uint8_t*>(gradient.getMemPtr()) + 8;
    expectThrow("probabilities off the logits' alignment", a);
    a = good;
    a.logits = static_cast<const uint8_t*>(logits.getMemPtr()) + 2;
    a.gradient = static_cast<uint8_t*>(gradient.getMemPtr()) + 2;  // not element-aligned
    expectThrow("logits not element-aligned", a);
    Tuning t;
    t.vecs = 3;
    expectThrow("vecs 3", good, t);
    t = {};
    t.threadsPerRow = 48;
    expectThrow("48 threads a row", good, t);
    t = {};
    t.threadsPerRow = 12;
    expectThrow("12 threads a row", good, t);
    t = {};
    t.blockThreads = 100;
    expectThrow("100-thread blocks", good, t);
    t = {};
    t.twoPass = true;
    t.vecs = 1;
    expectThrow("one vector a thread in the two-pass kernel", good, t);

    a = good;
    a.labelSmoothing = -0.1f;
    expectThrow("label smoothing -0.1", a);
    a.labelSmoothing = 1.5f;
    expectThrow("label smoothing 1.5", a);
    a.labelSmoothing = std::numeric_limits<float>::quiet_NaN();
    expectThrow("label smoothing NaN", a);

    a = good;
    a.rows = 0;
    EXPECT_NO_THROW(launchSparseCategoricalCrossEntropyWithLogits(a, stream));  // nothing to do

    // The softmax alone.
    SoftmaxOfLogitsArgs softmax;
    softmax.logits = logits.getMemPtr();
    softmax.probabilities = gradient.getMemPtr();
    softmax.rows = 4;
    softmax.classes = 64;
    SoftmaxOfLogitsArgs b = softmax;
    b.probabilities = nullptr;
    EXPECT_ANY_THROW(launchSoftmaxOfLogits(b, stream)) << "no probabilities";
    b = softmax;
    b.logits = nullptr;
    EXPECT_ANY_THROW(launchSoftmaxOfLogits(b, stream)) << "no logits";
    b = softmax;
    b.classes = 1;
    EXPECT_ANY_THROW(launchSoftmaxOfLogits(b, stream)) << "one class";
    b = softmax;
    b.logitsDataType = DataType::FP64;
    EXPECT_ANY_THROW(launchSoftmaxOfLogits(b, stream)) << "FP64 logits";
    b = softmax;
    b.probabilities = static_cast<uint8_t*>(gradient.getMemPtr()) + 8;
    EXPECT_ANY_THROW(launchSoftmaxOfLogits(b, stream)) << "probabilities off the logits' alignment";
    b = softmax;
    b.activeRowCount = labels.getMemPtr();
    b.activeRowCountDataType = DataType::FP32;
    EXPECT_ANY_THROW(launchSoftmaxOfLogits(b, stream)) << "FP32 active count";
    t = {};
    t.vecs = 3;
    EXPECT_ANY_THROW(launchSoftmaxOfLogits(softmax, stream, t)) << "vecs 3";
    b = softmax;
    b.rows = 0;
    EXPECT_NO_THROW(launchSoftmaxOfLogits(b, stream));
    stream.synchronize();
}

TEST(SparseCategoricalCrossEntropyWithLogitsLoss, Fp8LogitsMatchReference) {
    // FP8 logits (E4M3: +-inf stored as +-448; E5M2 has infinities): rows within a vector of 16, around one, of a warp,
    // of 256 and 512 threads and two-pass; bases off a vector boundary; labels, masks, the ignore index, scales, active
    // prefixes, the loss alone and the probabilities (FP16).
    uint64_t i = 2000;
    uint64_t nanRows = 0, skipped = 0, skippedWithProbabilities = 0;
    for (const DataType logitsType : kFp8LogitTypes) {
        for (const uint32_t classes :
             {2u, 3u, 15u, 16u, 17u, 31u, 33u, 64u, 100u, 255u, 256u, 257u, 1000u, 1023u, 1025u, 4096u, 4097u, 8192u, 8193u, 16384u, 16385u, 20011u}) {
            for (const uint64_t rows : classes > 4000 ? std::vector<uint64_t>{1, 9} : std::vector<uint64_t>{1, 7, 41}) {
                Spec s;
                s.logitsType = logitsType;
                s.classes = classes;
                s.rows = rows;
                s.seed = ++i;
                s.labelsType = labelTypeFor(classes, i);
                s.maskType = maskTypeFor(i);
                s.ignore = i % 3 == 0;
                s.gradient = i % 4 != 0;
                s.probabilities = i % 7 < 3;
                if (i % 5 == 0) {
                    s.gradientScale = 32.0f;
                    s.lossScale = 0.5f;
                }
                s.baseOffsetElements = static_cast<uint32_t>(i % 3 == 1 ? 1 + i % 15 : 0);
                if (i % 6 == 2) s.activeRows = i % (rows + 2);
                const Outcome o = runAndCheck(s);
                nanRows += o.nanRows;
                skipped += o.skippedRows;
                skippedWithProbabilities += o.skippedRowsWithProbabilities;
            }
        }
    }
    EXPECT_GT(nanRows, 20u);
    EXPECT_GT(skipped, 50u);
    EXPECT_GT(skippedWithProbabilities, 10u);
}

TEST(SparseCategoricalCrossEntropyWithLogitsLoss, Fp8EveryKernelFormMatchesReferenceAndTheSoftmaxBitForBit) {
    // Each FP8 form (single pass 1 and 2 vectors a thread, two-pass 1 a step; narrow and wide groups, few blocks
    // looping) against the reference, with and without the probabilities; the softmax alone stores the loss launch's
    // probability bits; and the same bits run to run.
    auto sameProbabilities = [](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
        if (a.size() != b.size()) return false;
        for (size_t at = 0; at < a.size(); at += 2) {
            if (std::memcmp(a.data() + at, b.data() + at, 2) == 0) continue;
            if (!(std::isnan(loadFloat(DataType::FP16, a.data() + at, 0)) && std::isnan(loadFloat(DataType::FP16, b.data() + at, 0)))) return false;
        }
        return true;
    };
    struct Form {
        Tuning tuning;
        bool gradient;
    };
    std::vector<Form> forms;
    auto add = [&](uint32_t vecs, uint32_t threadsPerRow, uint32_t blockThreads, uint32_t grid, bool twoPass, bool gradient = true) {
        Tuning t;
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
    for (const DataType logitsType : kFp8LogitTypes) {
        for (const uint32_t classes : {5u, 130u, 257u, 1025u, 2049u, 8200u, 16400u}) {
            for (const Form& form : forms) {
                Spec s;
                s.logitsType = logitsType;
                s.classes = classes;
                s.rows = classes > 4000 ? 7 : 29;
                s.seed = ++i;
                s.tuning = form.tuning;
                s.gradient = form.gradient;
                s.maskType = maskTypeFor(i);
                s.ignore = true;
                s.baseOffsetElements = static_cast<uint32_t>(i % 16);
                s.activeRows = i % 3 == 0 ? std::optional<uint64_t>(i % (s.rows + 2)) : std::nullopt;
                s.activeType = i % 2 == 0 ? DataType::UINT64 : DataType::UINT32;
                Args probe;
                probe.logitsDataType = logitsType;
                probe.rows = s.rows;
                probe.classes = classes;
                Shape shape;
                try {
                    shape = sparseCategoricalCrossEntropyWithLogitsLaunchShape(probe, 0, s.tuning);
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
                const Outcome withLoss = runAndCheck(s);
                const Outcome again = runAndCheck(s);
                EXPECT_EQ(withLoss.gradientBytes, again.gradientBytes);
                EXPECT_EQ(withLoss.lossBytes, again.lossBytes);
                EXPECT_EQ(withLoss.probabilityBytes, again.probabilityBytes);
                s.softmaxOnly = true;
                s.probabilities = false;
                const Outcome alone = runAndCheck(s);
                EXPECT_EQ(alone.shape.vecs, withLoss.shape.vecs);
                EXPECT_EQ(alone.shape.threadsPerRow, withLoss.shape.threadsPerRow);
                EXPECT_TRUE(sameProbabilities(alone.probabilityBytes, withLoss.probabilityBytes))
                    << nameOf(logitsType) << " classes " << classes << " seed " << s.seed;
            }
        }
    }
    EXPECT_GT(singleRan, 30u);
    EXPECT_GT(twoPassRan, 30u);
}

TEST(SparseCategoricalCrossEntropyWithLogitsLoss, Fp8LaunchShapesAndRefusals) {
    // FP8 rows hold the 16-bit kernels' elements a thread: single pass 1 or 2 vectors of 16 (no 4), two-pass 1 a step.
    auto shapeOf = [](uint64_t rows, uint64_t classes, bool gradient) {
        Args args;
        args.logitsDataType = DataType::FP8_E4M3;
        args.rows = rows;
        args.classes = classes;
        int marker = 0;
        if (gradient) args.gradient = &marker;
        return sparseCategoricalCrossEntropyWithLogitsLaunchShape(args, 0);
    };
    struct Expect {
        uint64_t rows, classes;
        bool gradient, single;
        uint32_t vecs, threads;
    };
    const Expect cases[] = {
        {2048, 256, true, true, 1, 16},      {2048, 1000, true, true, 2, 32},    {2048, 4096, true, true, 1, 256},
        {256, 8192, true, true, 2, 256},     {256, 16384, true, true, 2, 512},   {256, 16385, true, false, 1, 1024},
        {65536, 100, true, true, 2, 4},      {65536, 100, false, false, 1, 1},  // narrow rows (narrowRowWidthFor)
    };
    for (const Expect& e : cases) {
        const Shape s = shapeOf(e.rows, e.classes, e.gradient);
        EXPECT_EQ(s.singlePass, e.single) << e.classes;
        EXPECT_EQ(s.vecs, e.vecs) << e.classes;
        EXPECT_EQ(s.threadsPerRow, e.threads) << e.classes;
        EXPECT_FALSE(s.shortRows) << e.classes;
        EXPECT_FALSE(s.registerCapped) << e.classes;
    }
    Args args;
    args.logitsDataType = DataType::FP8_E5M2;
    args.rows = 4;
    args.classes = 64;
    Tuning t;
    t.vecs = 4;
    EXPECT_THROW(sparseCategoricalCrossEntropyWithLogitsLaunchShape(args, 0, t), std::invalid_argument) << "4 vectors a thread";
    t = {};
    t.shortRows = 1;  // forced, but no FP8 short-row form: the row kernel
    EXPECT_FALSE(sparseCategoricalCrossEntropyWithLogitsLaunchShape(args, 0, t).shortRows);
    args.labelSmoothing = 0.1f;
    EXPECT_THROW(sparseCategoricalCrossEntropyWithLogitsLaunchShape(args, 0), std::invalid_argument) << "no smoothed FP8 kernels";

    // The probabilities (FP16) at the logits' element offset from a vector of 16: element-aligned and offset alike.
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    Stream stream(0);
    Tensor logits(gpu, TensorDescriptor(DataType::FP8_E4M3, std::vector<uint64_t>{4, 64}));
    Tensor probabilities(gpu, TensorDescriptor(DataType::FP16, std::vector<uint64_t>{4, 64}));
    Tensor labels(gpu, TensorDescriptor(DataType::UINT32, std::vector<uint64_t>{4}));
    Tensor loss(gpu, TensorDescriptor(DataType::FP32, std::vector<uint64_t>{4}));
    ASSERT_EQ(cudaMemsetAsync(logits.getMemPtr(), 0, 4 * 64, stream.getStream()), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(labels.getMemPtr(), 0, 4 * 4, stream.getStream()), cudaSuccess);
    Args good;
    good.logits = logits.getMemPtr();
    good.logitsDataType = DataType::FP8_E4M3;
    good.probabilities = probabilities.getMemPtr();
    good.labels = labels.getMemPtr();
    good.loss = static_cast<float*>(loss.getMemPtr());
    good.rows = 4;
    good.classes = 60;
    EXPECT_NO_THROW(launchSparseCategoricalCrossEntropyWithLogits(good, stream));
    Args a = good;
    a.logits = static_cast<const uint8_t*>(logits.getMemPtr()) + 3;
    a.probabilities = static_cast<uint8_t*>(probabilities.getMemPtr()) + 6;  // the same element offset: fine
    EXPECT_NO_THROW(launchSparseCategoricalCrossEntropyWithLogits(a, stream));
    a.probabilities = static_cast<uint8_t*>(probabilities.getMemPtr()) + 3;  // the same byte offset: not element-aligned
    EXPECT_ANY_THROW(launchSparseCategoricalCrossEntropyWithLogits(a, stream));
    a.probabilities = static_cast<uint8_t*>(probabilities.getMemPtr()) + 8;  // element 4, against the logits' 3
    EXPECT_ANY_THROW(launchSparseCategoricalCrossEntropyWithLogits(a, stream));
    stream.synchronize();
}

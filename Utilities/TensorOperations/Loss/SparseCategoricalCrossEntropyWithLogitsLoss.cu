#include "SparseCategoricalCrossEntropyWithLogitsLoss.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>

#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/TensorOperations/Loss/ShortRowsCrossEntropyKernels.cuh"
#include "Utilities/TensorOperations/Loss/SparseCategoricalCrossEntropyWithLogitsKernels.cuh"

namespace ThorImplementation {
namespace {

using namespace SparseCrossEntropyDetail;
using namespace ShortRowsCrossEntropyDetail;

using RowsKernel = void (*)(const RowsParams);
using ShortKernel = void (*)(const ShortRowsParams);

// The short-row kernels (16-bit): sparse labels (with the probabilities, with label smoothing) and softmax alone.
template <typename T>
ShortKernel shortKernelOf(bool probabilities, bool smooth, bool softmaxOnly) {
    if (softmaxOnly) return shortRowsCrossEntropy<T, T, false, false, true, false>;
    if (smooth) return probabilities ? shortRowsCrossEntropy<T, T, false, true, true, true> : shortRowsCrossEntropy<T, T, false, true, false, true>;
    return probabilities ? shortRowsCrossEntropy<T, T, false, true, true, false> : shortRowsCrossEntropy<T, T, false, true, false, false>;
}

ShortKernel shortKernelFor(DataType dataType, bool probabilities, bool smooth, bool softmaxOnly) {
    switch (dataType) {
        case DataType::FP16:
            return shortKernelOf<__half>(probabilities, smooth, softmaxOnly);
        case DataType::BF16:
            return shortKernelOf<__nv_bfloat16>(probabilities, smooth, softmaxOnly);
        default:
            throw std::invalid_argument("Sparse cross-entropy: the short-row form is FP16 or BF16.");
    }
}

uint32_t logitBytes(DataType dataType) {
    switch (dataType) {
        case DataType::FP32:
            return 4;
        case DataType::FP16:
        case DataType::BF16:
            return 2;
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
            return 1;
        default:
            throw std::invalid_argument("Sparse cross-entropy: logits are FP8 (E4M3, E5M2), FP16, BF16 or FP32.");
    }
}

// The probabilities' element size: the logits', FP16 for FP8 logits (ProbabilityOf).
uint32_t probabilityBytes(DataType dataType) { return logitBytes(dataType) == 1 ? 2 : logitBytes(dataType); }

template <typename T, bool kProbabilities, bool kSmooth>
RowsKernel kernelOf(const Layout& layout) {
    if constexpr (kIsFp8<T>) {
        // FP8: single pass 1 or 2 vectors a thread, two-pass 1 a step (layoutFor).
        if (layout.single) {
            if (layout.vecs == 1) return sparseCrossEntropyRows<T, 1, true, kSingleBound, kProbabilities, kSmooth>;
            return sparseCrossEntropyRows<T, 2, true, kSingleBound, kProbabilities, kSmooth>;
        }
        return sparseCrossEntropyRows<T, 1, false, kMultiBound, kProbabilities, kSmooth>;
    } else {
        if (layout.single) {
            if (layout.vecs == 1) {
                // FP32 without the probabilities or smoothing: the register-capped kernel (no uncapped one is instantiated).
                if constexpr (!kProbabilities && !kSmooth && std::is_same_v<T, float>) return sparseCrossEntropyRowsCapped<float>;
                else return sparseCrossEntropyRows<T, 1, true, kSingleBound, kProbabilities, kSmooth>;
            }
            if (layout.vecs == 2) return sparseCrossEntropyRows<T, 2, true, kSingleBound, kProbabilities, kSmooth>;
            return sparseCrossEntropyRows<T, 4, true, kSingleBound, kProbabilities, kSmooth>;
        }
        return sparseCrossEntropyRows<T, 2, false, kMultiBound, kProbabilities, kSmooth>;
    }
}

template <typename T>
RowsKernel lossKernelOf(const Layout& layout, bool probabilities, bool smooth) {
    if constexpr (kIsFp8<T>) {
        // FP8: no smoothed kernels (the public loss widens smoothed FP8 logits to FP16), for the code size.
        if (smooth) throw std::invalid_argument("Sparse cross-entropy: label smoothing takes FP16, BF16 or FP32 logits, not FP8.");
    } else {
        if (smooth) return probabilities ? kernelOf<T, true, true>(layout) : kernelOf<T, false, true>(layout);
    }
    return probabilities ? kernelOf<T, true, false>(layout) : kernelOf<T, false, false>(layout);
}

template <typename T>
RowsKernel softmaxKernelOf(const Layout& layout) {
    if constexpr (kIsFp8<T>) {
        if (layout.single) {
            if (layout.vecs == 1) return softmaxOfLogitsRows<T, 1, true, kSingleBound>;
            return softmaxOfLogitsRows<T, 2, true, kSingleBound>;
        }
        return softmaxOfLogitsRows<T, 1, false, kMultiBound>;
    } else {
        if (layout.single) {
            if (layout.vecs == 1) return softmaxOfLogitsRows<T, 1, true, kSingleBound>;
            if (layout.vecs == 2) return softmaxOfLogitsRows<T, 2, true, kSingleBound>;
            return softmaxOfLogitsRows<T, 4, true, kSingleBound>;
        }
        return softmaxOfLogitsRows<T, 2, false, kMultiBound>;
    }
}

// The kernels that also store the probabilities, and those with label smoothing, are separate ones, so a launch
// without them runs the same code as before they existed; softmaxOnly: the label-less one.
RowsKernel kernelFor(DataType dataType, const Layout& layout, bool probabilities, bool smooth, bool softmaxOnly = false) {
    if (softmaxOnly) {
        switch (dataType) {
            case DataType::FP32:
                return softmaxKernelOf<float>(layout);
            case DataType::FP16:
                return softmaxKernelOf<__half>(layout);
            case DataType::BF16:
                return softmaxKernelOf<__nv_bfloat16>(layout);
            case DataType::FP8_E4M3:
                return softmaxKernelOf<__nv_fp8_e4m3>(layout);
            case DataType::FP8_E5M2:
                return softmaxKernelOf<__nv_fp8_e5m2>(layout);
            default:
                throw std::invalid_argument("Softmax of logits: logits are FP8 (E4M3, E5M2), FP16, BF16 or FP32.");
        }
    }
    switch (dataType) {
        case DataType::FP32:
            return lossKernelOf<float>(layout, probabilities, smooth);
        case DataType::FP16:
            return lossKernelOf<__half>(layout, probabilities, smooth);
        case DataType::BF16:
            return lossKernelOf<__nv_bfloat16>(layout, probabilities, smooth);
        case DataType::FP8_E4M3:
            return lossKernelOf<__nv_fp8_e4m3>(layout, probabilities, smooth);
        case DataType::FP8_E5M2:
            return lossKernelOf<__nv_fp8_e5m2>(layout, probabilities, smooth);
        default:
            throw std::invalid_argument("Sparse cross-entropy: logits are FP8 (E4M3, E5M2), FP16, BF16 or FP32.");
    }
}

// Blocks of `kernel` at blockThreads the GPU runs at once.
template <typename Kernel>
uint32_t residentBlocksOf(Kernel kernel, uint32_t blockThreads, int gpuNum) {
    static std::mutex mutex;
    static std::map<std::tuple<uintptr_t, uint32_t, int>, uint32_t> known;
    const std::lock_guard<std::mutex> lock(mutex);
    const auto key = std::make_tuple(reinterpret_cast<uintptr_t>(kernel), blockThreads, gpuNum);
    const auto found = known.find(key);
    if (found != known.end()) return found->second;
    ScopedGpu scopedGpu(gpuNum);
    int multiprocessors = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, gpuNum));
    int blocksPerMultiprocessor = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerMultiprocessor, kernel, static_cast<int>(blockThreads), 0));
    if (multiprocessors < 1 || blocksPerMultiprocessor < 1) {
        throw std::runtime_error("Sparse cross-entropy kernel cannot be resident on this GPU.");
    }
    const uint32_t resident = static_cast<uint32_t>(multiprocessors) * static_cast<uint32_t>(blocksPerMultiprocessor);
    known.emplace(key, resident);
    return resident;
}

// The GPU's L2 cache size (asked of the driver once a GPU: the query is slow).
uint64_t l2BytesOf(int gpuNum) {
    static std::mutex mutex;
    static std::map<int, uint64_t> known;
    const std::lock_guard<std::mutex> lock(mutex);
    const auto found = known.find(gpuNum);
    if (found != known.end()) return found->second;
    cudaDeviceProp properties;
    CUDA_CHECK(cudaGetDeviceProperties(&properties, gpuNum));
    const uint64_t bytes = properties.l2CacheSize > 0 ? static_cast<uint64_t>(properties.l2CacheSize) : 0;
    known.emplace(gpuNum, bytes);
    return bytes;
}

struct Launch {
    RowsKernel kernel = nullptr;
    ShortKernel shortKernel = nullptr;  // the short-row form (shape.shortRows)
    SparseCategoricalCrossEntropyWithLogitsLaunchShape shape;
};

// softmaxOnly: launchSoftmaxOfLogits's plan (args then has no labels or loss, and the probabilities).
Launch planOf(const SparseCategoricalCrossEntropyWithLogitsArgs& args,
              int gpuNum,
              const SparseCategoricalCrossEntropyWithLogitsTuning& tuning,
              bool softmaxOnly = false) {
    const uint32_t bytes = logitBytes(args.logitsDataType);
    if (args.classes < 2 || args.classes > 0x7FFFFFFFull) {
        throw std::invalid_argument("Sparse cross-entropy: classes must be 2 .. 2^31 - 1, got " + std::to_string(args.classes) + ".");
    }
    if (tuning.vecs != 0 && tuning.vecs != 1 && tuning.vecs != 2 && (tuning.vecs != 4 || bytes == 1)) {
        throw std::invalid_argument(bytes == 1 ? "Sparse cross-entropy tuning: vecs is 1 or 2 for FP8 logits." : "Sparse cross-entropy tuning: vecs is 1, 2 or 4.");
    }
    const uint32_t width = tuning.threadsPerRow;
    if (width != 0 && (width > kMultiBound || (width <= 32 ? (width & (width - 1)) != 0 : width % 32 != 0))) {
        throw std::invalid_argument("Sparse cross-entropy tuning: threadsPerRow is a power of two up to 32 or a multiple of 32 up to 1024.");
    }
    if (tuning.blockThreads % 32 != 0 || tuning.blockThreads > kMultiBound) {
        throw std::invalid_argument("Sparse cross-entropy tuning: blockThreads is a multiple of 32 up to 1024.");
    }
    if (tuning.shortRows > kShortRowsNever) throw std::invalid_argument("Sparse cross-entropy tuning: shortRows is 0, 1 or 2.");
    const bool smooth = !softmaxOnly && args.labelSmoothing != 0.0f;
    const bool stores = softmaxOnly || args.gradient != nullptr || args.probabilities != nullptr;

    // The short-row form (16-bit, any alignment): forced, with the tuning's threads a row as its G when given; or by its
    // own choice where the launch stores, for rows not on an 8-byte boundary, short, when no row-kernel layout is asked
    // for. The softmax alone and the dense-label launch with the probabilities take the same choice (the same bits).
    const bool rowKernelAsked = tuning.vecs != 0 || tuning.threadsPerRow != 0 || tuning.blockThreads != 0 || tuning.twoPass;
    const bool shortForced = tuning.shortRows == kShortRowsForced;
    const ShortRowsLayout shortLayout = shortRowsLayoutFor(args.classes, shortForced ? tuning.threadsPerRow : 0, args.rows, stores);
    const bool shortRows = tuning.shortRows != kShortRowsNever && shortRowsHoldsType(bytes) && shortLayout.fits &&
                           (shortForced || (!rowKernelAsked && stores && shortRowsByDefault(bytes, args.classes)));
    if (shortRows) {
        Launch launch;
        launch.shortKernel = shortKernelFor(args.logitsDataType, args.probabilities != nullptr, smooth, softmaxOnly);
        launch.shape.shortRows = true;
        launch.shape.singlePass = true;
        launch.shape.vecs = static_cast<uint32_t>((args.classes + shortLayout.rowThreads - 1) / shortLayout.rowThreads);  // elements a lane
        launch.shape.threadsPerRow = shortLayout.rowThreads;
        launch.shape.rowsPerBlock = shortLayout.rowsPerBlock;
        launch.shape.blockThreads = kShortRowsThreads;
        launch.shape.residentBlocks = residentBlocksOf(launch.shortKernel, kShortRowsThreads, gpuNum);
        // A block a round of rows; with a device active count one wave of blocks looping (as the row kernels).
        uint64_t grid = (args.rows + shortLayout.rowsPerBlock - 1) / shortLayout.rowsPerBlock;
        if (tuning.gridBlocks != 0) {
            if (tuning.gridBlocks < grid) grid = tuning.gridBlocks;
        } else if (args.activeRowCount != nullptr && launch.shape.residentBlocks < grid) {
            grid = launch.shape.residentBlocks;
        }
        if (grid > 0x7FFFFFFFull) grid = 0x7FFFFFFFull;
        launch.shape.gridBlocks = static_cast<uint32_t>(grid);
        return launch;
    }

    // Rows that are not a whole number of vectors: fewer lanes a row where measured faster (narrowRowWidthFor).
    const uint32_t ruleWidth = rowKernelAsked ? 0 : narrowRowWidthFor(bytes, args.classes, args.rows, stores, true);
    const Layout layout = layoutFor(bytes, args.classes, tuning.vecs, ruleWidth != 0 ? ruleWidth : width, tuning.blockThreads, tuning.twoPass);
    if (tuning.vecs != 0 && layout.vecs != tuning.vecs) {  // the two-pass kernel reads two vectors a step (FP8 one)
        throw std::invalid_argument("Sparse cross-entropy tuning: " + std::to_string(tuning.vecs) +
                                    " vector(s) a thread is a single-pass choice, and this launch is two-pass (" + std::to_string(args.classes) +
                                    " classes).");
    }
    Launch launch;
    launch.shape.registerCapped =
        args.logitsDataType == DataType::FP32 && layout.single && layout.vecs == 1 && args.probabilities == nullptr && !smooth;
    launch.kernel = kernelFor(args.logitsDataType, layout, args.probabilities != nullptr, smooth, softmaxOnly);
    launch.shape.singlePass = layout.single;
    launch.shape.vecs = layout.vecs;
    launch.shape.threadsPerRow = layout.threadsPerRow;
    launch.shape.rowsPerBlock = layout.groups;
    launch.shape.blockThreads = layout.blockThreads;
    launch.shape.residentBlocks = residentBlocksOf(launch.kernel, layout.blockThreads, gpuNum);
    // Block b takes the rounds b, b + grid, ... (a round: one row a group of the block).
    const uint64_t rounds = (args.rows + layout.groups - 1) / layout.groups;
    // The two-pass kernel's second read of a row (for the gradient) is only cheap while the rows in flight stay in L2
    // beside the gradient being written: on an RTX 5090 (96 MiB of L2) 151,936-class rows ran at 1.50 / 1.47 / 1.42 /
    // 1.27 / 1.15 TB/s with 19 / 39 / 52 / 78 / 103 MB of logits in flight. So that launch keeps them to a quarter of L2,
    // but never under 3/8 of the blocks the GPU holds: fewer have not been shown to keep up with memory (64 of 170 did,
    // 16-bit logits), and where L2 is small the rows are re-read from memory either way. Without a gradient there is
    // no second read and no bound (fewer blocks only slowed it). The probabilities are stored by the second pass too, so
    // a launch that writes them has the second read and the bound with or without a gradient.
    uint64_t inFlight = launch.shape.residentBlocks;  // the most blocks to run at once
    const bool secondRead = args.gradient != nullptr || args.probabilities != nullptr;
    const uint64_t l2Bytes = !layout.single && secondRead ? l2BytesOf(gpuNum) : 0;
    if (l2Bytes != 0) {  // 0: not reported
        const uint64_t blockBytes = static_cast<uint64_t>(layout.groups) * args.classes * bytes;
        const uint64_t heldByL2 = l2Bytes / 4 / blockBytes;
        const uint64_t fewest = (static_cast<uint64_t>(launch.shape.residentBlocks) * 3 + 7) / 8;
        const uint64_t bounded = heldByL2 > fewest ? heldByL2 : fewest;
        if (bounded < inFlight) inFlight = bounded;
    }
    // A block a round where the launch knows its rounds: one wave of blocks each looping over its share of them ran up
    // to 5% slower (4-5% at 32768 x 256 and 16-bit 8192 x 4096, 1-3% elsewhere), and spreading the rounds evenly
    // over a wave was no better. Blocks loop, one wave of them, in two cases: under the L2 bound, which is a
    // count of blocks in flight; and with a device active count, where the rounds past it are not known here and a
    // block for each of them is started only to exit (30% of the capacity active: the loss alone up to 17%
    // slower than with looping blocks, train +-4% either way; the cost grows as less of the capacity is used).
    uint64_t grid = rounds;
    if (tuning.gridBlocks != 0) {
        if (tuning.gridBlocks < grid) grid = tuning.gridBlocks;
    } else if ((inFlight < launch.shape.residentBlocks || args.activeRowCount != nullptr) && inFlight < grid) {
        grid = inFlight;
    }
    if (grid > 0x7FFFFFFFull) grid = 0x7FFFFFFFull;
    launch.shape.gridBlocks = static_cast<uint32_t>(grid);
    return launch;
}

}  // namespace

SparseCategoricalCrossEntropyWithLogitsLaunchShape sparseCategoricalCrossEntropyWithLogitsLaunchShape(
    const SparseCategoricalCrossEntropyWithLogitsArgs& args, int gpuNum, const SparseCategoricalCrossEntropyWithLogitsTuning& tuning) {
    return planOf(args, gpuNum, tuning).shape;
}

void launchSparseCategoricalCrossEntropyWithLogits(const SparseCategoricalCrossEntropyWithLogitsArgs& args,
                                                   Stream stream,
                                                   const SparseCategoricalCrossEntropyWithLogitsTuning& tuning) {
    THOR_THROW_IF_FALSE(args.logits != nullptr);
    THOR_THROW_IF_FALSE(args.labels != nullptr);
    THOR_THROW_IF_FALSE(args.loss != nullptr);
    THOR_THROW_IF_FALSE(args.labelsDataType == DataType::UINT8 || args.labelsDataType == DataType::UINT16 ||
                        args.labelsDataType == DataType::UINT32);
    THOR_THROW_IF_FALSE(args.mask == nullptr || args.maskDataType == DataType::BOOLEAN || args.maskDataType == DataType::UINT8 ||
                        args.maskDataType == DataType::FP16 || args.maskDataType == DataType::FP32);
    THOR_THROW_IF_FALSE(args.activeRowCount == nullptr || args.activeRowCountDataType == DataType::UINT32 ||
                        args.activeRowCountDataType == DataType::UINT64);
    if (!(args.labelSmoothing >= 0.0f && args.labelSmoothing <= 1.0f)) {
        throw std::invalid_argument("Sparse cross-entropy: labelSmoothing is 0 .. 1, got " + std::to_string(args.labelSmoothing) + ".");
    }
    const Launch launch = planOf(args, stream.getGpuNum(), tuning);
    const uint32_t bytes = logitBytes(args.logitsDataType);
    const uintptr_t logitsAddress = reinterpret_cast<uintptr_t>(args.logits);
    const uintptr_t gradientAddress = reinterpret_cast<uintptr_t>(args.gradient);
    const uintptr_t probabilitiesAddress = reinterpret_cast<uintptr_t>(args.probabilities);
    // The probabilities (FP16 for FP8 logits) at the logits' offset in elements from a vector of 16 / bytes elements.
    const uint32_t pBytes = probabilityBytes(args.logitsDataType);
    const uintptr_t vectorWidth = 16 / bytes;
    if (logitsAddress % bytes != 0 || (args.gradient != nullptr && (gradientAddress % bytes != 0 || gradientAddress % 16 != logitsAddress % 16)) ||
        (args.probabilities != nullptr &&
         (probabilitiesAddress % pBytes != 0 || (probabilitiesAddress / pBytes) % vectorWidth != (logitsAddress / bytes) % vectorWidth))) {
        throw std::invalid_argument(
            "Sparse cross-entropy: logits and gradient must be element-aligned and at the same offset from a 16-byte boundary, and the "
            "probabilities element-aligned at the logits' element offset from a vector boundary.");
    }
    if (args.rows == 0) return;

    if (launch.shape.shortRows) {
        ShortRowsParams shortParams;
        shortParams.logits = args.logits;
        shortParams.labels = args.labels;
        shortParams.mask = args.mask;
        shortParams.gradient = args.gradient;
        shortParams.probabilities = args.probabilities;
        shortParams.loss = args.loss;
        shortParams.activeRows = args.activeRowCount;
        shortParams.rows = args.rows;
        shortParams.classes = static_cast<uint32_t>(args.classes);
        shortParams.rowsPerBlock = launch.shape.rowsPerBlock;
        shortParams.rowThreads = launch.shape.threadsPerRow;
        shortParams.ignoreIndex = args.ignoreIndex.value_or(0);
        shortParams.gradientScale = args.gradientScale;
        shortParams.lossScale = args.lossScale;
        shortParams.labelSmoothing = args.labelSmoothing;
        shortParams.labelOff = args.labelSmoothing / static_cast<float>(args.classes);
        shortParams.labelOn = (1.0f - args.labelSmoothing) + shortParams.labelOff;
        shortParams.labelBytes = args.labelsDataType == DataType::UINT32 ? 4 : (args.labelsDataType == DataType::UINT16 ? 2 : 1);
        shortParams.maskKind = args.mask == nullptr
                                   ? kMaskNone
                                   : (args.maskDataType == DataType::FP16 ? kMaskHalf : (args.maskDataType == DataType::FP32 ? kMaskFloat : kMaskByte));
        shortParams.hasIgnoreIndex = args.ignoreIndex.has_value() ? 1 : 0;
        shortParams.activeRowsIs64 = args.activeRowCountDataType == DataType::UINT64 ? 1 : 0;
        ScopedGpu scopedGpu(stream.getGpuNum());
        const ShortKernel kernel = launch.shortKernel;
        kernel<<<launch.shape.gridBlocks, launch.shape.blockThreads, 0, stream.getStream()>>>(shortParams);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    RowsParams params;
    params.logits = args.logits;
    params.gradient = args.gradient;
    params.labels = args.labels;
    params.mask = args.mask;
    params.loss = args.loss;
    params.activeRows = args.activeRowCount;
    params.rows = args.rows;
    params.classes = static_cast<uint32_t>(args.classes);
    params.ignoreIndex = args.ignoreIndex.value_or(0);
    params.gradientScale = args.gradientScale;
    params.lossScale = args.lossScale;
    params.threadsPerRow = launch.shape.threadsPerRow;
    params.groups = launch.shape.rowsPerBlock;
    params.labelBytes = args.labelsDataType == DataType::UINT32 ? 4 : (args.labelsDataType == DataType::UINT16 ? 2 : 1);
    params.maskKind = args.mask == nullptr
                          ? kMaskNone
                          : (args.maskDataType == DataType::FP16 ? kMaskHalf : (args.maskDataType == DataType::FP32 ? kMaskFloat : kMaskByte));
    params.hasIgnoreIndex = args.ignoreIndex.has_value() ? 1 : 0;
    params.activeRowsIs64 = args.activeRowCountDataType == DataType::UINT64 ? 1 : 0;
    params.probabilities = args.probabilities;
    // Without smoothing the targets are exactly 1 and 0.
    params.labelSmoothing = args.labelSmoothing;
    params.labelOff = args.labelSmoothing / static_cast<float>(args.classes);
    params.labelOn = (1.0f - args.labelSmoothing) + params.labelOff;

    ScopedGpu scopedGpu(stream.getGpuNum());
    const RowsKernel kernel = launch.kernel;
    kernel<<<launch.shape.gridBlocks, launch.shape.blockThreads, 0, stream.getStream()>>>(params);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

// The sparse-label launch's arguments that plan the softmax: no labels, no loss, no gradient.
SparseCategoricalCrossEntropyWithLogitsArgs softmaxPlanArgsOf(const SoftmaxOfLogitsArgs& args) {
    SparseCategoricalCrossEntropyWithLogitsArgs planArgs;
    planArgs.logits = args.logits;
    planArgs.logitsDataType = args.logitsDataType;
    planArgs.probabilities = args.probabilities;
    planArgs.activeRowCount = args.activeRowCount;
    planArgs.activeRowCountDataType = args.activeRowCountDataType;
    planArgs.rows = args.rows;
    planArgs.classes = args.classes;
    return planArgs;
}

}  // namespace

SparseCategoricalCrossEntropyWithLogitsLaunchShape softmaxOfLogitsLaunchShape(const SoftmaxOfLogitsArgs& args,
                                                                              int gpuNum,
                                                                              const SparseCategoricalCrossEntropyWithLogitsTuning& tuning) {
    SparseCategoricalCrossEntropyWithLogitsArgs planArgs = softmaxPlanArgsOf(args);
    // The plan of a launch that stores probabilities (the bound of its second pass); a placeholder where none is given.
    int placeholder = 0;
    if (planArgs.probabilities == nullptr) planArgs.probabilities = &placeholder;
    return planOf(planArgs, gpuNum, tuning, true).shape;
}

void launchSoftmaxOfLogits(const SoftmaxOfLogitsArgs& args, Stream stream, const SparseCategoricalCrossEntropyWithLogitsTuning& tuning) {
    THOR_THROW_IF_FALSE(args.logits != nullptr);
    THOR_THROW_IF_FALSE(args.probabilities != nullptr);
    THOR_THROW_IF_FALSE(args.activeRowCount == nullptr || args.activeRowCountDataType == DataType::UINT32 ||
                        args.activeRowCountDataType == DataType::UINT64);
    const SparseCategoricalCrossEntropyWithLogitsArgs planArgs = softmaxPlanArgsOf(args);
    const Launch launch = planOf(planArgs, stream.getGpuNum(), tuning, true);
    const uint32_t bytes = logitBytes(args.logitsDataType);
    const uintptr_t logitsAddress = reinterpret_cast<uintptr_t>(args.logits);
    const uintptr_t probabilitiesAddress = reinterpret_cast<uintptr_t>(args.probabilities);
    const uint32_t pBytes = probabilityBytes(args.logitsDataType);
    const uintptr_t vectorWidth = 16 / bytes;
    if (logitsAddress % bytes != 0 || probabilitiesAddress % pBytes != 0 ||
        (probabilitiesAddress / pBytes) % vectorWidth != (logitsAddress / bytes) % vectorWidth) {
        throw std::invalid_argument(
            "Softmax of logits: logits and probabilities must be element-aligned, the probabilities at the logits' element offset from a vector "
            "boundary.");
    }
    if (args.rows == 0) return;

    if (launch.shape.shortRows) {
        ShortRowsParams shortParams;
        shortParams.logits = args.logits;
        shortParams.labels = nullptr;
        shortParams.mask = nullptr;
        shortParams.gradient = nullptr;
        shortParams.probabilities = args.probabilities;
        shortParams.loss = nullptr;
        shortParams.activeRows = args.activeRowCount;
        shortParams.rows = args.rows;
        shortParams.classes = static_cast<uint32_t>(args.classes);
        shortParams.rowsPerBlock = launch.shape.rowsPerBlock;
        shortParams.rowThreads = launch.shape.threadsPerRow;
        shortParams.ignoreIndex = 0;
        shortParams.gradientScale = 0.0f;
        shortParams.lossScale = 0.0f;
        shortParams.labelSmoothing = 0.0f;
        shortParams.labelOn = 1.0f;
        shortParams.labelOff = 0.0f;
        shortParams.labelBytes = 4;
        shortParams.maskKind = kMaskNone;
        shortParams.hasIgnoreIndex = 0;
        shortParams.activeRowsIs64 = args.activeRowCountDataType == DataType::UINT64 ? 1 : 0;
        ScopedGpu scopedGpu(stream.getGpuNum());
        const ShortKernel kernel = launch.shortKernel;
        kernel<<<launch.shape.gridBlocks, launch.shape.blockThreads, 0, stream.getStream()>>>(shortParams);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    RowsParams params;
    params.logits = args.logits;
    params.gradient = nullptr;
    params.labels = nullptr;
    params.mask = nullptr;
    params.loss = nullptr;
    params.activeRows = args.activeRowCount;
    params.rows = args.rows;
    params.classes = static_cast<uint32_t>(args.classes);
    params.ignoreIndex = 0;
    params.gradientScale = 0.0f;
    params.lossScale = 0.0f;
    params.threadsPerRow = launch.shape.threadsPerRow;
    params.groups = launch.shape.rowsPerBlock;
    params.labelBytes = 4;
    params.maskKind = kMaskNone;
    params.hasIgnoreIndex = 0;
    params.activeRowsIs64 = args.activeRowCountDataType == DataType::UINT64 ? 1 : 0;
    params.probabilities = args.probabilities;
    params.labelSmoothing = 0.0f;
    params.labelOn = 1.0f;
    params.labelOff = 0.0f;

    ScopedGpu scopedGpu(stream.getGpuNum());
    const RowsKernel kernel = launch.kernel;
    kernel<<<launch.shape.gridBlocks, launch.shape.blockThreads, 0, stream.getStream()>>>(params);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace ThorImplementation

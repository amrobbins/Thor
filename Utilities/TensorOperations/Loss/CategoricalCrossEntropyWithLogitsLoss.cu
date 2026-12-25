#include "CategoricalCrossEntropyWithLogitsLoss.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>

#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/TensorOperations/Loss/CategoricalCrossEntropyWithLogitsKernels.cuh"
#include "Utilities/TensorOperations/Loss/ShortRowsCrossEntropyKernels.cuh"

namespace ThorImplementation {

namespace {

using namespace DenseCrossEntropyDetail;
using ShortRowsCrossEntropyDetail::kShortRowsForced;
using ShortRowsCrossEntropyDetail::kShortRowsNever;
using ShortRowsCrossEntropyDetail::kShortRowsThreads;
using ShortRowsCrossEntropyDetail::ShortRowsLayout;
using ShortRowsCrossEntropyDetail::ShortRowsParams;
using ShortRowsCrossEntropyDetail::shortRowsByDefault;
using ShortRowsCrossEntropyDetail::shortRowsCrossEntropy;
using ShortRowsCrossEntropyDetail::shortRowsHoldsType;
using ShortRowsCrossEntropyDetail::shortRowsLayoutFor;

using DenseRowsKernel = void (*)(const DenseRowsParams);
using DenseShortKernel = void (*)(const ShortRowsParams);

// The short-row kernels for dense labels (16-bit logits, labels in their type or FP32): with the probabilities only, so
// that they store the softmax alone's bits (a dense launch without them keeps the row kernel; 1714 measured the short-row
// form behind it there).
template <typename T>
DenseShortKernel denseShortKernelWithLogitsOf(DataType labelsDataType) {
    if (labelsDataType == DataType::FP32) return shortRowsCrossEntropy<T, float, true, true, true, false>;
    return shortRowsCrossEntropy<T, T, true, true, true, false>;
}

DenseShortKernel denseShortKernelFor(DataType dataType, DataType labelsDataType) {
    switch (dataType) {
        case DataType::FP16:
            return denseShortKernelWithLogitsOf<__half>(labelsDataType);
        case DataType::BF16:
            return denseShortKernelWithLogitsOf<__nv_bfloat16>(labelsDataType);
        default:
            throw std::invalid_argument("Cross-entropy with logits: the short-row form is FP16 or BF16.");
    }
}

uint32_t denseLogitBytes(DataType dataType) {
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
            throw std::invalid_argument("Cross-entropy with logits: logits are FP8 (E4M3, E5M2), FP16, BF16 or FP32.");
    }
}

// Labels are in the logits' type or FP32 (the kernels instantiated).
uint32_t denseLabelBytes(DataType logitsDataType, DataType labelsDataType) {
    if (labelsDataType != logitsDataType && labelsDataType != DataType::FP32) {
        throw std::invalid_argument("Cross-entropy with logits: labels are in the logits' type or FP32.");
    }
    return labelsDataType == DataType::FP32 ? 4 : denseLogitBytes(logitsDataType);
}

// The probabilities' element size: the logits', FP16 for FP8 logits (ProbabilityOf).
uint32_t denseProbabilityBytes(DataType dataType) { return denseLogitBytes(dataType) == 1 ? 2 : denseLogitBytes(dataType); }

template <typename T, typename L, bool kProbabilities>
DenseRowsKernel denseKernelOf(const Layout& layout) {
    if constexpr (kIsFp8<T>) {
        // FP8: single pass 1 or 2 vectors a thread, two-pass 1 a step (layoutFor).
        if (layout.single) {
            if (layout.vecs == 1) return denseCrossEntropyRows<T, L, 1, true, kSingleBound, kProbabilities>;
            return denseCrossEntropyRows<T, L, 2, true, kSingleBound, kProbabilities>;
        }
        return denseCrossEntropyRows<T, L, 1, false, kMultiBound, kProbabilities>;
    } else {
        if (layout.single) {
            if (layout.vecs == 1) return denseCrossEntropyRows<T, L, 1, true, kSingleBound, kProbabilities>;
            if (layout.vecs == 2) return denseCrossEntropyRows<T, L, 2, true, kSingleBound, kProbabilities>;
            return denseCrossEntropyRows<T, L, 4, true, kSingleBound, kProbabilities>;
        }
        return denseCrossEntropyRows<T, L, 2, false, kMultiBound, kProbabilities>;
    }
}

template <typename T, typename L>
DenseRowsKernel denseKernelWithLabelsOf(const Layout& layout, bool probabilities) {
    return probabilities ? denseKernelOf<T, L, true>(layout) : denseKernelOf<T, L, false>(layout);
}

// Labels in the logits' type, or FP32 (for 16-bit and FP8 logits a kernel of its own).
template <typename T>
DenseRowsKernel denseKernelWithLogitsOf(DataType labelsDataType, const Layout& layout, bool probabilities) {
    if constexpr (!std::is_same_v<T, float>) {
        if (labelsDataType == DataType::FP32) return denseKernelWithLabelsOf<T, float>(layout, probabilities);
    }
    return denseKernelWithLabelsOf<T, T>(layout, probabilities);
}

// The kernels that also store the probabilities are separate ones: a launch without them runs no code of theirs.
DenseRowsKernel denseKernelFor(DataType dataType, DataType labelsDataType, const Layout& layout, bool probabilities) {
    switch (dataType) {
        case DataType::FP32:
            return denseKernelWithLogitsOf<float>(labelsDataType, layout, probabilities);
        case DataType::FP16:
            return denseKernelWithLogitsOf<__half>(labelsDataType, layout, probabilities);
        case DataType::BF16:
            return denseKernelWithLogitsOf<__nv_bfloat16>(labelsDataType, layout, probabilities);
        case DataType::FP8_E4M3:
            return denseKernelWithLogitsOf<__nv_fp8_e4m3>(labelsDataType, layout, probabilities);
        case DataType::FP8_E5M2:
            return denseKernelWithLogitsOf<__nv_fp8_e5m2>(labelsDataType, layout, probabilities);
        default:
            throw std::invalid_argument("Cross-entropy with logits: logits are FP8 (E4M3, E5M2), FP16, BF16 or FP32.");
    }
}

// Blocks of `kernel` at blockThreads the GPU runs at once.
template <typename Kernel>
uint32_t denseResidentBlocksOf(Kernel kernel, uint32_t blockThreads, int gpuNum) {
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
        throw std::runtime_error("Cross-entropy with logits kernel cannot be resident on this GPU.");
    }
    const uint32_t resident = static_cast<uint32_t>(multiprocessors) * static_cast<uint32_t>(blocksPerMultiprocessor);
    known.emplace(key, resident);
    return resident;
}

// The GPU's L2 cache size (asked of the driver once a GPU: the query is slow).
uint64_t denseL2BytesOf(int gpuNum) {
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

struct DenseLaunch {
    DenseRowsKernel kernel = nullptr;
    DenseShortKernel shortKernel = nullptr;  // the short-row form (shape.shortRows)
    CategoricalCrossEntropyWithLogitsLaunchShape shape;
};

DenseLaunch densePlanOf(const CategoricalCrossEntropyWithLogitsArgs& args, int gpuNum, const CategoricalCrossEntropyWithLogitsTuning& tuning) {
    const uint32_t bytes = denseLogitBytes(args.logitsDataType);
    const uint32_t labelBytes = denseLabelBytes(args.logitsDataType, args.labelsDataType);
    if (args.classes < 2 || args.classes > 0x7FFFFFFFull) {
        throw std::invalid_argument("Cross-entropy with logits: classes must be 2 .. 2^31 - 1, got " + std::to_string(args.classes) + ".");
    }
    if (tuning.vecs != 0 && tuning.vecs != 1 && tuning.vecs != 2 && (tuning.vecs != 4 || bytes == 1)) {
        throw std::invalid_argument(bytes == 1 ? "Cross-entropy with logits tuning: vecs is 1 or 2 for FP8 logits."
                                               : "Cross-entropy with logits tuning: vecs is 1, 2 or 4.");
    }
    const uint32_t width = tuning.threadsPerRow;
    if (width != 0 && (width > kMultiBound || (width <= 32 ? (width & (width - 1)) != 0 : width % 32 != 0))) {
        throw std::invalid_argument("Cross-entropy with logits tuning: threadsPerRow is a power of two up to 32 or a multiple of 32 up to 1024.");
    }
    if (tuning.blockThreads % 32 != 0 || tuning.blockThreads > kMultiBound) {
        throw std::invalid_argument("Cross-entropy with logits tuning: blockThreads is a multiple of 32 up to 1024.");
    }
    if (tuning.shortRows > kShortRowsNever) throw std::invalid_argument("Cross-entropy with logits tuning: shortRows is 0, 1 or 2.");

    // The short-row form (the sparse-label launch's rule), only with the probabilities: the softmax alone and the
    // sparse-label launch take it for the same rows, and the three store the same probability bits.
    const bool stores = args.gradient != nullptr || args.probabilities != nullptr;
    const bool rowKernelAsked = tuning.vecs != 0 || tuning.threadsPerRow != 0 || tuning.blockThreads != 0 || tuning.twoPass;
    const bool shortForced = tuning.shortRows == kShortRowsForced;
    const ShortRowsLayout shortLayout = shortRowsLayoutFor(args.classes, shortForced ? tuning.threadsPerRow : 0, args.rows, stores);
    const bool shortRows = tuning.shortRows != kShortRowsNever && shortRowsHoldsType(bytes) && args.probabilities != nullptr && shortLayout.fits &&
                           (shortForced || (!rowKernelAsked && shortRowsByDefault(bytes, args.classes)));
    if (shortRows) {
        DenseLaunch launch;
        launch.shortKernel = denseShortKernelFor(args.logitsDataType, args.labelsDataType);
        launch.shape.shortRows = true;
        launch.shape.singlePass = true;
        launch.shape.vecs = static_cast<uint32_t>((args.classes + shortLayout.rowThreads - 1) / shortLayout.rowThreads);  // elements a lane
        launch.shape.threadsPerRow = shortLayout.rowThreads;
        launch.shape.rowsPerBlock = shortLayout.rowsPerBlock;
        launch.shape.blockThreads = kShortRowsThreads;
        launch.shape.residentBlocks = denseResidentBlocksOf(launch.shortKernel, kShortRowsThreads, gpuNum);
        // A block a round of rows; with a device active count one wave of blocks looping.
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

    // Rows that are not a whole number of vectors: fewer lanes a row where the launch stores (narrowRowWidthFor; the
    // sparse-label launch and the softmax alone take the same lanes, so the probabilities keep their bits).
    const uint32_t ruleWidth = rowKernelAsked ? 0 : narrowRowWidthFor(bytes, args.classes, args.rows, stores, false);
    const Layout layout = layoutFor(bytes, args.classes, tuning.vecs, ruleWidth != 0 ? ruleWidth : width, tuning.blockThreads, tuning.twoPass);
    if (tuning.vecs != 0 && layout.vecs != tuning.vecs) {  // the two-pass kernel reads two vectors a step (FP8 one)
        throw std::invalid_argument("Cross-entropy with logits tuning: " + std::to_string(tuning.vecs) +
                                    " vector(s) a thread is a single-pass choice, and this launch is two-pass (" + std::to_string(args.classes) +
                                    " classes).");
    }

    DenseLaunch launch;
    launch.kernel = denseKernelFor(args.logitsDataType, args.labelsDataType, layout, args.probabilities != nullptr);
    launch.shape.singlePass = layout.single;
    launch.shape.vecs = layout.vecs;
    launch.shape.threadsPerRow = layout.threadsPerRow;
    launch.shape.rowsPerBlock = layout.groups;
    launch.shape.blockThreads = layout.blockThreads;
    launch.shape.residentBlocks = denseResidentBlocksOf(launch.kernel, layout.blockThreads, gpuNum);

    // Block b takes the rounds b, b + grid, ... (a round: one row a group of the block). A block a round, as the
    // sparse-label launch measured best for rows it knows the count of; except under the L2 bound, which is a count of
    // blocks in flight: the two-pass kernel's second read of a row and its labels (for the gradient) is only cheap
    // while the rows in flight stay in L2 beside the gradient being written. The bound is the sparse-label launch's
    // (a quarter of L2, never under 3/8 of the blocks the GPU holds), over the bytes the second pass reads again: the
    // logits, and with a gradient the labels. The probabilities are stored by the second pass, so a launch that writes
    // them has the bound without a gradient too.
    const uint64_t rounds = (args.rows + layout.groups - 1) / layout.groups;
    uint64_t inFlight = launch.shape.residentBlocks;
    const bool secondRead = args.gradient != nullptr || args.probabilities != nullptr;
    const uint64_t l2Bytes = !layout.single && secondRead ? denseL2BytesOf(gpuNum) : 0;
    if (l2Bytes != 0) {  // 0: not reported
        const uint64_t blockBytes = static_cast<uint64_t>(layout.groups) * args.classes * (bytes + (args.gradient != nullptr ? labelBytes : 0));
        const uint64_t heldByL2 = l2Bytes / 4 / blockBytes;
        const uint64_t fewest = (static_cast<uint64_t>(launch.shape.residentBlocks) * 3 + 7) / 8;
        const uint64_t bounded = heldByL2 > fewest ? heldByL2 : fewest;
        if (bounded < inFlight) inFlight = bounded;
    }
    uint64_t grid = rounds;
    if (tuning.gridBlocks != 0) {
        if (tuning.gridBlocks < grid) grid = tuning.gridBlocks;
    } else if ((inFlight < launch.shape.residentBlocks || args.activeRowCount != nullptr) && inFlight < grid) {
        // A device count: the rows are not known here, so blocks the GPU holds take rounds up to the count.
        grid = inFlight;
    }
    if (grid > 0x7FFFFFFFull) grid = 0x7FFFFFFFull;
    launch.shape.gridBlocks = static_cast<uint32_t>(grid);
    return launch;
}

}  // namespace

CategoricalCrossEntropyWithLogitsLaunchShape categoricalCrossEntropyWithLogitsLaunchShape(const CategoricalCrossEntropyWithLogitsArgs& args,
                                                                                          int gpuNum,
                                                                                          const CategoricalCrossEntropyWithLogitsTuning& tuning) {
    return densePlanOf(args, gpuNum, tuning).shape;
}

void launchCategoricalCrossEntropyWithLogits(const CategoricalCrossEntropyWithLogitsArgs& args,
                                             Stream stream,
                                             const CategoricalCrossEntropyWithLogitsTuning& tuning) {
    THOR_THROW_IF_FALSE(args.logits != nullptr);
    THOR_THROW_IF_FALSE(args.labels != nullptr);
    THOR_THROW_IF_FALSE(args.loss != nullptr);
    THOR_THROW_IF_FALSE(args.activeRowCount == nullptr || args.activeRowCountDataType == DataType::UINT32 ||
                        args.activeRowCountDataType == DataType::UINT64);

    const DenseLaunch launch = densePlanOf(args, stream.getGpuNum(), tuning);
    const uint32_t bytes = denseLogitBytes(args.logitsDataType);
    const uint32_t labelBytes = denseLabelBytes(args.logitsDataType, args.labelsDataType);
    const uintptr_t logitsAddress = reinterpret_cast<uintptr_t>(args.logits);
    const uintptr_t labelsAddress = reinterpret_cast<uintptr_t>(args.labels);
    const uintptr_t gradientAddress = reinterpret_cast<uintptr_t>(args.gradient);
    const uintptr_t probabilitiesAddress = reinterpret_cast<uintptr_t>(args.probabilities);
    // A logit vector's labels are one chunk of (16 / bytes) x labelBytes bytes, at the logits' element offset.
    const uint64_t vectorWidth = 16 / bytes;
    const bool labelsAligned = labelsAddress % labelBytes == 0 && (labelsAddress / labelBytes) % vectorWidth == (logitsAddress / bytes) % vectorWidth;
    // The probabilities (FP16 for FP8 logits) likewise.
    const uint32_t pBytes = denseProbabilityBytes(args.logitsDataType);
    const bool probabilitiesAligned =
        probabilitiesAddress % pBytes == 0 && (probabilitiesAddress / pBytes) % vectorWidth == (logitsAddress / bytes) % vectorWidth;
    if (logitsAddress % bytes != 0 || !labelsAligned || (args.gradient != nullptr && gradientAddress % 16 != logitsAddress % 16) ||
        (args.probabilities != nullptr && !probabilitiesAligned)) {
        throw std::invalid_argument("Cross-entropy with logits: logits and gradient must be element-aligned and at the same offset from a 16-byte "
                                    "boundary, and the labels and probabilities element-aligned at the logits' element offset from a vector boundary.");
    }
    if (args.rows == 0) return;

    if (launch.shape.shortRows) {
        ShortRowsParams shortParams;
        shortParams.logits = args.logits;
        shortParams.labels = args.labels;
        shortParams.mask = nullptr;
        shortParams.gradient = args.gradient;
        shortParams.probabilities = args.probabilities;
        shortParams.loss = args.loss;
        shortParams.activeRows = args.activeRowCount;
        shortParams.rows = args.rows;
        shortParams.classes = static_cast<uint32_t>(args.classes);
        shortParams.rowsPerBlock = launch.shape.rowsPerBlock;
        shortParams.rowThreads = launch.shape.threadsPerRow;
        shortParams.ignoreIndex = 0;
        shortParams.gradientScale = args.gradientScale;
        shortParams.lossScale = args.lossScale;
        shortParams.labelSmoothing = 0.0f;
        shortParams.labelOn = 1.0f;
        shortParams.labelOff = 0.0f;
        shortParams.labelBytes = 0;
        shortParams.maskKind = SparseCrossEntropyDetail::kMaskNone;
        shortParams.hasIgnoreIndex = 0;
        shortParams.activeRowsIs64 = args.activeRowCountDataType == DataType::UINT64 ? 1 : 0;
        ScopedGpu scopedGpu(stream.getGpuNum());
        const DenseShortKernel kernel = launch.shortKernel;
        kernel<<<launch.shape.gridBlocks, launch.shape.blockThreads, 0, stream.getStream()>>>(shortParams);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    DenseRowsParams params;
    params.logits = args.logits;
    params.labels = args.labels;
    params.gradient = args.gradient;
    params.loss = args.loss;
    params.rows = args.rows;
    params.classes = static_cast<uint32_t>(args.classes);
    params.gradientScale = args.gradientScale;
    params.lossScale = args.lossScale;
    params.threadsPerRow = launch.shape.threadsPerRow;
    params.groups = launch.shape.rowsPerBlock;
    params.probabilities = args.probabilities;
    params.activeRows = args.activeRowCount;
    params.activeRowsIs64 = args.activeRowCountDataType == DataType::UINT64 ? 1 : 0;

    ScopedGpu scopedGpu(stream.getGpuNum());
    const DenseRowsKernel kernel = launch.kernel;
    kernel<<<launch.shape.gridBlocks, launch.shape.blockThreads, 0, stream.getStream()>>>(params);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace ThorImplementation

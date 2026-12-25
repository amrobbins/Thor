#pragma once

#include "DeepLearning/Implementation/Tensor/DataType.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/TensorOperations/Ragged/RaggedPartitionRequirement.h"

#include <cstdint>
#include <optional>

namespace ThorImplementation {

inline constexpr RaggedPartitionRequirement kRaggedSparseCategoricalCrossEntropyWithLogitsPartitionRequirement =
    RaggedPartitionRequirement::DEVICE_ACTIVE_COUNT;

// Sparse categorical cross-entropy on logits, and its gradient, in one launch.
//
// For each row r of logits [rows, classes] with label y = labels[r]:
//   loss[r]        = (logsumexp(logits[r]) - logits[r][y]) lossScale
//   gradient[r][c] = (softmax(logits[r])[c] - [c == y]) gradientScale
// No probability tensor exists in between. With a gradient, logits are read once from memory and the gradient written
// once (rows too wide for a block's registers are read a second time, from cache: such a launch keeps the rows in
// flight to a quarter of the GPU's L2 where 3/8 of its blocks fit that); without one, logits are read once.
//
// - A row is skipped when its label is the ignore index, its mask is not set (mask > 0.5; BOOLEAN / UINT8: nonzero)
//   or its label is not a class: loss 0 and a gradient row of zeros, its logits not read.
// - The short-row form (ShortRowsCrossEntropyKernels.cuh; 16-bit logits, rows of up to 512 classes, any alignment): a
//   group of lanes a row, each warp's rows copied through shared memory in whole vectors. The launch's own choice where
//   it stores (a gradient or the probabilities; the softmax alone too) for rows not on an 8-byte boundary, at most 128
//   bytes; Tuning::shortRows forces it.
// - Rows that are not a whole number of vectors, up to 40 of them: fewer lanes a row than a lane a vector where measured
//   faster (narrowRowWidthFor in SparseCategoricalCrossEntropyWithLogitsKernels.cuh): two vectors a lane where the
//   launch stores (but a lane a vector for 16-bit two-vector rows on 8 bytes), a lane every 8 vectors for the loss alone.
// - activeRowCount (ragged packed rows): a device scalar read by the kernel; rows from it on are neither read nor
//   written. Null: every row.
// - Logits that are -inf are fine (probability 0; a label there has loss +inf). A row with a NaN or +inf logit, or
//   with no finite logit, gets a NaN loss and a gradient row of NaN: there is no test for them and no path of their
//   own, the arithmetic every row runs produces it.
// - probabilities (optional): softmax(logits[r]) for every row before the active count, whatever its label (a skipped
//   row's logits are then read like any other's; its loss and gradient stay 0). Stored by the same launch from the
//   values the gradient is made of: one more tensor written, nothing more read. Null: not computed as a tensor at all.
// - labelSmoothing epsilon (0 .. 1; 0: none): the target is (1 - epsilon) at the label and epsilon / classes at every
//   class (summing to 1), so loss[r] = (1 - epsilon)(-log softmax[y]) + epsilon mean_c (-log softmax[c]) and
//   gradient[r][c] = (softmax[c] - epsilon / classes - (1 - epsilon)[c == y]) gradientScale. No label tensor: the row's
//   sum of logits is reduced beside its max and sum (one more add an element, nothing more read). A -inf logit in the
//   row then makes the loss +inf (every class has target mass). epsilon > 0 runs kernels of their own (FP32 one-vector
//   rows: not the register-capped one); epsilon 0 runs the kernels as they were before smoothing existed.
// - The same bits run to run for one GPU and launch (fixed reduction order, no atomics).
//
// logits and gradient: FP8 (E4M3, E5M2), FP16, BF16 or FP32 (the same type), cudaMalloc-aligned like every Thor tensor (the
// kernel needs them at the same offset from a 16-byte boundary). probabilities: of the logits' type, FP16 for FP8 logits,
// at the logits' offset in elements from a vector of 16 / (logits' element size) elements (Thor tensors: both at 0).
// FP8 logits: the gradient rounded to FP8 once (satfinite: E4M3 saturates at 448); no label smoothing (refused) and no
// short-row form; a thread holds the elements the 16-bit kernels' threads hold (one or two vectors of 16 in one pass,
// one a step in two). classes: 2 .. 2^31 - 1. rows x classes may exceed 2^32.
struct SparseCategoricalCrossEntropyWithLogitsArgs {
    const void* logits = nullptr;  // [rows, classes]
    DataType logitsDataType = DataType::FP32;
    void* gradient = nullptr;  // [rows, classes] of the logits' type; null: the loss alone
    void* probabilities = nullptr;  // [rows, classes] of the logits' type (FP16 for FP8 logits); null: not written
    const void* labels = nullptr;  // [rows]
    DataType labelsDataType = DataType::UINT32;  // UINT8, UINT16, UINT32
    float* loss = nullptr;  // [rows], FP32
    const void* mask = nullptr;  // [rows], optional
    DataType maskDataType = DataType::UINT8;  // BOOLEAN, UINT8, FP16, FP32
    const void* activeRowCount = nullptr;  // device [1], optional
    DataType activeRowCountDataType = DataType::UINT32;  // UINT32, UINT64
    uint64_t rows = 0;
    uint64_t classes = 0;
    float gradientScale = 1.0f;  // the layer: lossScalingFactor x lossWeight
    float lossScale = 1.0f;      // the layer: lossWeight
    std::optional<uint32_t> ignoreIndex;
    float labelSmoothing = 0.0f;  // epsilon, 0 .. 1
};

// Optional overrides of the launch's own choices, for benchmarks and tests; 0 / false keeps them.
struct SparseCategoricalCrossEntropyWithLogitsTuning {
    uint32_t vecs = 0;           // 16-byte vectors a thread holds in a single-pass launch: 1, 2, 4 (two-pass reads 2 a step)
    uint32_t threadsPerRow = 0;  // the most threads a row: a power of two up to 32, or a multiple of 32 up to 1024
    uint32_t blockThreads = 0;   // threads a block aims for (rows a block = this / threads a row); a multiple of 32
    uint32_t gridBlocks = 0;     // blocks (rows in flight = blocks x rows a block); a block takes rounds until done
    bool twoPass = false;        // the two-pass kernel where the single-pass one would run
    // The short-row form (ShortRowsCrossEntropyKernels.cuh; 16-bit logits): 0 the launch's own choice (above; none of
    // the row-kernel choices above asked for); 1 wherever it holds the row (up to 512 classes, at most 16 a lane), with
    // threadsPerRow as its lanes a row when given (a power of two up to 32); 2 never.
    uint32_t shortRows = 0;
};

// What a launch runs (the same choices launchSparseCategoricalCrossEntropyWithLogits makes).
struct SparseCategoricalCrossEntropyWithLogitsLaunchShape {
    bool singlePass = false;     // rows stay in registers between the sum and the gradient
    uint32_t vecs = 0;
    uint32_t threadsPerRow = 0;
    uint32_t rowsPerBlock = 0;
    uint32_t blockThreads = 0;
    uint32_t residentBlocks = 0;  // blocks of this kernel the GPU runs at once
    uint32_t gridBlocks = 0;
    bool registerCapped = false;  // the 40-register kernel (FP32, one vector a thread, single pass, no probabilities or smoothing)
    // The short-row form: threadsPerRow lanes a row, rowsPerBlock rows a block (blockThreads 256); vecs is the elements a
    // lane holds. singlePass: true.
    bool shortRows = false;
};

SparseCategoricalCrossEntropyWithLogitsLaunchShape sparseCategoricalCrossEntropyWithLogitsLaunchShape(
    const SparseCategoricalCrossEntropyWithLogitsArgs& args, int gpuNum, const SparseCategoricalCrossEntropyWithLogitsTuning& tuning = {});

void launchSparseCategoricalCrossEntropyWithLogits(const SparseCategoricalCrossEntropyWithLogitsArgs& args,
                                                   Stream stream,
                                                   const SparseCategoricalCrossEntropyWithLogitsTuning& tuning = {});

// softmax(logits) alone: predictions without labels (an inference placement of a cross-entropy loss). The kernel is
// the probabilities kernel of the launch above with the label, loss and gradient work taken out, and its layout is
// chosen as that launch's and launchCategoricalCrossEntropyWithLogits's are: for the same logits, rows, classes and
// tuning the three store the same bits of every probability of a row with a finite logit (a row with a NaN or +inf
// logit, or none finite, is NaN in all three). One read of the logits, one write of the probabilities; rows too wide
// for a block's registers are read twice (the second time from L2: the launch keeps the rows in flight to a quarter of
// it, as above). activeRowCount as above: rows from it on are neither read nor written.
struct SoftmaxOfLogitsArgs {
    const void* logits = nullptr;  // [rows, classes]: FP8 (E4M3, E5M2), FP16, BF16 or FP32
    DataType logitsDataType = DataType::FP32;
    // [rows, classes] of the logits' type (FP16 for FP8 logits), at their element offset from a vector boundary
    void* probabilities = nullptr;
    const void* activeRowCount = nullptr;  // device [1], optional
    DataType activeRowCountDataType = DataType::UINT32;  // UINT32, UINT64
    uint64_t rows = 0;
    uint64_t classes = 0;  // 2 .. 2^31 - 1
};

SparseCategoricalCrossEntropyWithLogitsLaunchShape softmaxOfLogitsLaunchShape(const SoftmaxOfLogitsArgs& args,
                                                                              int gpuNum,
                                                                              const SparseCategoricalCrossEntropyWithLogitsTuning& tuning = {});

void launchSoftmaxOfLogits(const SoftmaxOfLogitsArgs& args, Stream stream, const SparseCategoricalCrossEntropyWithLogitsTuning& tuning = {});

}  // namespace ThorImplementation

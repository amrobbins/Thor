#pragma once

#include "DeepLearning/Implementation/Tensor/DataType.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/TensorOperations/Ragged/RaggedPartitionRequirement.h"

#include <cstdint>

namespace ThorImplementation {

// Ragged logits (packed [capacity, classes] on a row partition) launch over the active tokens: the active count.
inline constexpr RaggedPartitionRequirement kRaggedCategoricalCrossEntropyWithLogitsPartitionRequirement =
    RaggedPartitionRequirement::DEVICE_ACTIVE_COUNT;

// Categorical cross-entropy on logits with one label a class, and its gradient, in one launch.
//
// For each row r of logits z [rows, classes] with labels y [rows, classes] (one-hot, smoothed, or any weights):
//   loss[r]        = -sum_c y[r][c] log softmax(z[r])[c]  x lossScale
//   gradient[r][c] = (softmax(z[r])[c] x sum_c y[r][c] - y[r][c])  x gradientScale     (softmax - y for labels summing to 1)
// The probabilities exist only in the kernel's registers: with a gradient, logits and labels are read once from memory
// and the gradient written once (rows too wide for a block's registers are read a second time, from cache: such a
// launch keeps the rows in flight to a quarter of the GPU's L2 where 3/8 of its blocks fit that); without one, logits
// and labels are read once and one loss a row is all that is written.
//
// - probabilities (optional): softmax(z[r]) for every row, stored by the same launch from the values the gradient is
//   made of: one more tensor written, nothing more read. Null: not written.
// - A class with a label of 0 adds nothing to the loss, whatever its logit (-inf included). A -inf logit under a label
//   has loss +inf. A row with a NaN or +inf logit, or with no finite logit, gets a NaN loss and a gradient row of NaN:
//   there is no test for them and no path of their own.
// - The same bits run to run for one GPU and launch (fixed reduction order, no atomics).
// - The short-row form (ShortRowsCrossEntropyKernels.cuh), with the probabilities only, for the rows the sparse-label
//   launch and the softmax alone take it for (16-bit, not on an 8-byte boundary, at most 128 bytes), so the three store
//   the same probability bits. Without the probabilities the row kernel.
// - Rows that are not a whole number of vectors, up to 40 of them, where the launch stores: two vectors a lane, but a
//   lane a vector for 16-bit two-vector rows on 8 bytes (narrowRowWidthFor in SparseCategoricalCrossEntropyWithLogitsKernels.cuh, as the sparse-label launch).
//
// logits and gradient: FP8 (E4M3, E5M2), FP16, BF16 or FP32, the same type, cudaMalloc-aligned like every Thor tensor
// (the kernel needs them at the same offset from a 16-byte boundary). labels: in the logits' type or FP32, and the
// probabilities: of the logits' type, FP16 for FP8 logits; both at the logits' offset in elements from a vector boundary
// of 16 / (logits' element size) elements (Thor tensors: all at 0). FP8 logits: the gradient rounded to FP8 once
// (satfinite: E4M3 saturates at 448), no short-row form, the elements a thread holds those of the 16-bit kernels.
// classes: 2 .. 2^31 - 1. rows x classes may exceed 2^32.
struct CategoricalCrossEntropyWithLogitsArgs {
    const void* logits = nullptr;  // [rows, classes]
    DataType logitsDataType = DataType::FP32;
    const void* labels = nullptr;  // [rows, classes]
    DataType labelsDataType = DataType::FP32;  // the logits' type or FP32
    void* gradient = nullptr;  // [rows, classes] of the logits' type; null: the loss alone
    void* probabilities = nullptr;  // [rows, classes] of the logits' type (FP16 for FP8 logits); null: not written
    float* loss = nullptr;  // [rows], FP32
    uint64_t rows = 0;
    uint64_t classes = 0;
    float gradientScale = 1.0f;  // the layer: lossScalingFactor x lossWeight
    float lossScale = 1.0f;      // the layer: lossWeight
    // Optional device scalar (UINT32 / UINT64): the launch covers min(rows, *activeRowCount) rows, read on the device
    // (packed ragged values whose host count is not published). Rows from it on are neither read nor written. The grid
    // is then at most the blocks the GPU holds at once, each taking rounds up to the count.
    const void* activeRowCount = nullptr;
    DataType activeRowCountDataType = DataType::UINT32;
};

// Optional overrides of the launch's own choices, for benchmarks and tests; 0 / false keeps them.
struct CategoricalCrossEntropyWithLogitsTuning {
    uint32_t vecs = 0;           // 16-byte logit vectors a thread holds in a single-pass launch: 1, 2, 4 (two-pass reads 2 a step)
    uint32_t threadsPerRow = 0;  // the most threads a row: a power of two up to 32, or a multiple of 32 up to 1024
    uint32_t blockThreads = 0;   // threads a block aims for (rows a block = this / threads a row); a multiple of 32
    uint32_t gridBlocks = 0;     // blocks (rows in flight = blocks x rows a block); a block takes rounds until done
    bool twoPass = false;        // the two-pass kernel where the single-pass one would run
    // The short-row form (ShortRowsCrossEntropyKernels.cuh), with the probabilities and 16-bit logits only: 0 the
    // launch's own choice (above), 1 forced wherever it holds the row (threadsPerRow its lanes a row when given), 2 never.
    uint32_t shortRows = 0;
};

// What a launch runs (the same choices launchCategoricalCrossEntropyWithLogits makes).
struct CategoricalCrossEntropyWithLogitsLaunchShape {
    bool singlePass = false;  // rows and their labels stay in registers between the sums and the gradient
    uint32_t vecs = 0;
    uint32_t threadsPerRow = 0;
    uint32_t rowsPerBlock = 0;
    uint32_t blockThreads = 0;
    uint32_t residentBlocks = 0;  // blocks of this kernel the GPU runs at once
    uint32_t gridBlocks = 0;
    // The short-row form: threadsPerRow lanes a row, rowsPerBlock rows a block (blockThreads 256); vecs is the elements a
    // lane holds. singlePass: true.
    bool shortRows = false;
};

CategoricalCrossEntropyWithLogitsLaunchShape categoricalCrossEntropyWithLogitsLaunchShape(const CategoricalCrossEntropyWithLogitsArgs& args,
                                                                                          int gpuNum,
                                                                                          const CategoricalCrossEntropyWithLogitsTuning& tuning = {});

void launchCategoricalCrossEntropyWithLogits(const CategoricalCrossEntropyWithLogitsArgs& args,
                                             Stream stream,
                                             const CategoricalCrossEntropyWithLogitsTuning& tuning = {});

}  // namespace ThorImplementation

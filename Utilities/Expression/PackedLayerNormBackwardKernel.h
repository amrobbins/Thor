#pragma once

#include <cuda_runtime.h>
#include <cstdint>

#include "DeepLearning/Implementation/Tensor/Tensor.h"

namespace ThorImplementation {

// Packed LayerNorm backward over the *authoritative active prefix*, not a capacity bucket. The caller obtains
// active_rows from the existing row partition HOST_EXTENT carrier and links mean/inv_variance to the matching real
// training forward. All three physical gradients are written (dScale, dBias overwritten, not accumulated); only the
// requested logical routes are exposed by the expression planner.
//
// Inactive x/dY/statistics/dX storage is never read or written. For zero active rows, dScale and dBias are explicitly
// zero; dX is untouched.
//
// x, dY, dX: FP32, FP16 or BF16 [capacity, hidden], one dtype; scale, dScale, dBias: FP32 [hidden]; mean, inv_variance:
// FP32 [capacity]. One pass over the active rows reads x and dY once and writes dX; dScale / dBias come from per-block
// partial rows (in the workspace) summed in a fixed order by a second small kernel, so results are the same bits run
// to run on one GPU for one plan and active row count. Rows wider than 16384 elements also run a row-sums kernel first
// (x and dY then read twice).

// Optional overrides of the plan's choices, for benchmarks and tests; 0 keeps the plan's own.
//   vecs, chunks: the configuration (see PackedLayerNormBackwardKernels.cuh): with 16-byte vectors (hidden a multiple
//     of 16 bytes) FP16 / BF16 take (1,1), (2,1), (1,4), FP32 (1,1), (2,1), (4,1), (2,4); otherwise scalars, (4,1),
//     (4,4). (Strips use (1,2) / (1,4) / (4,4).)
//   gridBlocks: the main kernel's blocks (at most the rows' groups).
// How a launch hands rows to blocks. A round is one row a group of a block; a slice is sliceRounds rounds.
//   Contiguous: one slice a block, a contiguous run of rows, over at most one wave of blocks.
//   Interleaved: one wave of blocks, block b taking slices b, b + grid, ... (the same rows a block every run).
//   Claimed: one wave, each block claiming its next slice from a counter. dX is the same bits; dScale / dBias are not
//     the same bits run to run (which rows a block adds depends on timing). Not for striped rows. Claims start once
//     the workspace holds a ready claim state: after initializePackedLayerNormBackwardWorkspace, or after any launch
//     with it (each launch leaves it ready); until then a launch hands out the same slices statically (Interleaved).
//   Auto: by the launch's active rows: Contiguous while a block would get only a few rounds (short launches), else
//     Claimed (Interleaved for striped rows).
enum class PackedLayerNormBackwardSchedule : uint32_t { Auto = 0, Contiguous = 1, Interleaved = 2, Claimed = 3 };

struct PackedLayerNormBackwardTuning {
    uint32_t vecs = 0;
    uint32_t chunks = 0;
    uint32_t gridBlocks = 0;
    PackedLayerNormBackwardSchedule schedule = PackedLayerNormBackwardSchedule::Auto;
    uint32_t sliceRounds = 0;  // Interleaved / Claimed: rounds a slice (0: 1)
    uint32_t launchBound = 0;  // the main kernel's launch bound (0: the plan's; 768 exists for the 16-bit one-vector one)
};

struct PackedLayerNormBackwardPlan {
    DataType dtype = DataType::FP32;
    uint64_t capacityRows = 0;
    uint64_t hidden = 0;
    int gpuNum = -1;
    uint32_t vecWidth = 1;
    uint32_t vecs = 1;
    uint32_t chunks = 1;
    uint32_t threadsPerRow = 0;
    uint32_t groups = 1;        // rows a block holds at a time
    uint32_t blockThreads = 0;  // groups x threadsPerRow
    uint32_t strips = 1;
    uint64_t stripColumns = 0;
    uint32_t multiprocessors = 0;
    uint32_t residentBlocks = 0;         // main-kernel blocks resident at once on the GPU
    uint32_t residentBlocksClaimed = 0;  // the same for the kernel's claiming form
    uint32_t finalizeColumns = 32;  // columns a finalize block covers: 8, 16 or 32
    uint32_t gridBlocksOverride = 0;
    PackedLayerNormBackwardSchedule schedule = PackedLayerNormBackwardSchedule::Auto;  // Auto: chosen a launch
    uint32_t sliceRounds = 1;  // Interleaved / Claimed
    uint32_t launchBound = 512;
    uint32_t maxPartials = 0;  // partial rows the workspace holds
    uint64_t workspaceBytes = 0;
};

[[nodiscard]] PackedLayerNormBackwardPlan planPackedLayerNormBackward(DataType dtype,
                                                                      uint64_t capacityRows,
                                                                      uint64_t hidden,
                                                                      int gpuNum,
                                                                      PackedLayerNormBackwardTuning tuning = {});

// What a launch uses for active_rows: the main kernel's grid and its slices (sliceRounds rounds each, a round one row
// a group of a block). slices == blocks: each block one contiguous run of rows.
struct PackedLayerNormBackwardLaunchShape {
    uint32_t blocks = 0;
    uint32_t sliceRounds = 0;
    uint32_t slices = 0;
    bool claimed = false;  // blocks claim their slices (else block b takes b, b + blocks, ...)
};
[[nodiscard]] PackedLayerNormBackwardLaunchShape packedLayerNormBackwardLaunchShape(const PackedLayerNormBackwardPlan& plan,
                                                                                    uint64_t active_rows);
// Its grid alone.
[[nodiscard]] uint32_t packedLayerNormBackwardGridBlocks(const PackedLayerNormBackwardPlan& plan, uint64_t active_rows);

// The claim state at the start of a workspace (its first 12 bytes): {slice counter, tag A, tag B}. Every launch leaves
// {0, tag A, tag B}; a launch with a Claimed schedule claims slices only when it finds the tags.
inline constexpr uint32_t kPackedLayerNormBackwardClaimTagA = 0x7C1A9E35u;
inline constexpr uint32_t kPackedLayerNormBackwardClaimTagB = 0xC4D2F00Du;

// Readies a workspace's claim state (optional: without it the first launch with the workspace hands out its slices
// statically, and readies it). Stream-ordered.
void initializePackedLayerNormBackwardWorkspace(const Tensor& workspace, cudaStream_t stream);

// workspace: a GPU tensor of at least plan.workspaceBytes on x's GPU (any dtype), used by one launch at a time.
void launchPackedLayerNormBackwardActivePrefix(const PackedLayerNormBackwardPlan& plan,
                                               const Tensor& x,
                                               const Tensor& scale,
                                               const Tensor& dY,
                                               const Tensor& mean,
                                               const Tensor& inv_variance,
                                               Tensor dX,
                                               Tensor dScale,
                                               Tensor dBias,
                                               const Tensor& workspace,
                                               uint64_t active_rows,
                                               cudaStream_t stream);

}  // namespace ThorImplementation

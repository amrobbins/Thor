#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Expression/StitchedKernels.h"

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
// (x and dY then read twice). A launch of one block (a sample) writes dScale / dBias from the main kernel, with no
// second kernel.
//
// They are JIT kernels: PackedLayerNormBackwardKernels.cuh is their text, taken as AnnotatedKernels.h says, so other kernels
// can be fused with the main one (fusableNormBackward). A plan compiles the kernels its launches take (one compile a kernel in
// the process while a plan has it), so whoever launches every batch plans when it is placed.
class PackedLayerNormBackwardKernels;

// Optional overrides of the plan's choices, for benchmarks and tests; 0 keeps the plan's own.
//   vecs, chunks: the configuration (see PackedLayerNormBackwardKernels.cuh): with 16-byte vectors (hidden a multiple
//     of 16 bytes) FP16 / BF16 take (1,1), (2,1), (1,4), FP32 (1,1), (2,1), (4,1), (2,4); otherwise scalars, (4,1),
//     (4,4). (Strips use (1,2) / (1,4) / (4,4).) The plan's own: (2,1) for 192 to 3072 16-bit values a row (not 2056 to 2560) and 192 to
//     1024 FP32, (1,1) for the other rows up to 512 vectors.
//   gridBlocks: the main kernel's blocks (at most the rows' groups).
// How a launch hands rows to blocks. A round is one row a group of a block; a slice is sliceRounds rounds.
//   Contiguous: one slice a block, a contiguous run of rows, over at most one wave of blocks.
//   Interleaved: one wave of blocks, block b taking slices b, b + grid, ... (the same rows a block every run).
//   Claimed: one wave, each block claiming its next slice from a counter. dX is the same bits; dScale / dBias are not
//     the same bits run to run (which rows a block adds depends on timing). Not for striped rows. Claims start once
//     the workspace holds a ready claim state: after initializePackedLayerNormBackwardWorkspace, or after any launch
//     with it that ran a finalize (it leaves the state ready; a launch of one block a sample runs none and leaves the
//     state as it found it); until then a launch hands out the same slices statically (Interleaved).
//   Auto: by the launch's active rows: Contiguous while a block would get only a few rounds (short launches); else
//     Interleaved while the launch's traffic (x, dY and dX of the active rows) is under
//     kPackedLayerNormBackwardClaimFromBytes, for striped rows and for several samples; else Claimed.
enum class PackedLayerNormBackwardSchedule : uint32_t { Auto = 0, Contiguous = 1, Interleaved = 2, Claimed = 3 };

struct PackedLayerNormBackwardTuning {
    uint32_t vecs = 0;
    uint32_t chunks = 0;
    uint32_t gridBlocks = 0;
    PackedLayerNormBackwardSchedule schedule = PackedLayerNormBackwardSchedule::Auto;
    uint32_t sliceRounds = 0;  // Interleaved / Claimed: rounds a slice (0: 1)
    uint32_t launchBound = 0;  // the main kernel's launch bound (0: the plan's; the 16-bit one-vector kernel has 512 and 768)
    bool scalar = false;       // one value a load even where rows are whole 16-byte vectors (tensors not 16-byte aligned)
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
    uint32_t residentBlocksClaimed = 0;  // the same for the kernel's claiming form, where a launch may claim
    uint32_t finalizeColumns = 32;  // columns a finalize block covers: 8, 16 or 32
    uint32_t gridBlocksOverride = 0;
    PackedLayerNormBackwardSchedule schedule = PackedLayerNormBackwardSchedule::Auto;  // Auto: chosen a launch
    uint32_t sliceRounds = 1;  // Interleaved / Claimed
    uint32_t launchBound = 512;
    uint32_t maxPartials = 0;  // partial rows the workspace holds
    uint64_t workspaceBytes = 0;
    uint32_t samples = 1;  // planPackedNormBackward's; capacityRows is then a sample's rows
    bool sampled = false;  // planPackedNormBackward's (launchPackedNormBackward only)
    std::shared_ptr<const PackedLayerNormBackwardKernels> kernels;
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

// The kernel that makes dScale / dBias from the blocks' partial rows, for a launch of this shape:
//   None: one block a sample and no claims: a block's partial row is its sample's dScale / dBias row, and the main
//     kernel writes it there. (Where rows are whole 16-byte vectors this needs 16-byte aligned dScale / dBias; a
//     launch on others runs Classes.)
//   Flat: several samples of at most 16 blocks each: a thread a few columns of a sample.
//   Classes: the rest (one sample's many partial rows: lanes of a block take classes of them).
enum class PackedLayerNormBackwardFinalize : uint32_t { None = 0, Flat = 1, Classes = 2 };
[[nodiscard]] PackedLayerNormBackwardFinalize packedLayerNormBackwardFinalize(const PackedLayerNormBackwardPlan& plan,
                                                                              const PackedLayerNormBackwardLaunchShape& shape);

// The claim state at the start of a workspace (its first 12 bytes): {slice counter, tag A, tag B}. Every launch's
// finalize leaves {0, tag A, tag B}; a launch with a Claimed schedule claims slices only when it finds the tags.
inline constexpr uint32_t kPackedLayerNormBackwardClaimTagA = 0x7C1A9E35u;
inline constexpr uint32_t kPackedLayerNormBackwardClaimTagB = 0xC4D2F00Du;
// Auto claims slices from this many bytes of x, dY and dX in the active rows (see the launch rule in the .cpp).
inline constexpr uint64_t kPackedLayerNormBackwardClaimFromBytes = uint64_t{256} << 20;

// The norms' backward over samples of rowsPerSample rows: LayerNorm (mean given), RMSNorm (mean absent: z = x invStd,
// dX = invStd (q - z sum(q z) / H)), each sample with its own scale row (AdaptiveLayerNorm; one sample: LayerNorm or
// RMSNorm). x, dY, dX: [samples * rowsPerSample, hidden] of the plan's type, dense; scale, dScale, dBias: FP32 [samples,
// hidden]; mean, invStd: FP32 [samples * rowsPerSample]. dBias absent: not written. activeRows (one sample only): the
// leading rows a packed launch covers (none: dScale and dBias zero, dX untouched); every row when absent. The samples
// share the wave of the LayerNorm rule. One sample follows LayerNorm's schedule (claimed slices on long launches past
// the cache, where dScale / dBias are then not the same bits run to run); several samples never claim, so every output
// is the same bits run to run.
[[nodiscard]] PackedLayerNormBackwardPlan planPackedNormBackward(DataType dtype,
                                                                 uint64_t samples,
                                                                 uint64_t rowsPerSample,
                                                                 uint64_t hidden,
                                                                 int gpuNum,
                                                                 PackedLayerNormBackwardTuning tuning = {});

void launchPackedNormBackward(const PackedLayerNormBackwardPlan& plan,
                              const Tensor& x,
                              const Tensor& scale,
                              const Tensor& dY,
                              const std::optional<Tensor>& mean,
                              const Tensor& invStd,
                              Tensor dX,
                              Tensor dScale,
                              const std::optional<Tensor>& dBias,
                              const Tensor& workspace,
                              cudaStream_t stream,
                              std::optional<uint64_t> activeRows = std::nullopt);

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

// The main kernel on all of a plan's rows, for the kernel stitcher, with the names of its tensors in the sequence. It makes
// dX and one partial row a block of dScale and dBias; finalizeFusedNormBackward makes these of them, whenever the launch is
// done, on the same stream. A pointwise kernel after it joins it, and one before it where a row is read once (up to 1024
// 16-byte vectors, 2048 of FP32). For tensors that are 16-byte aligned, or a plan with tuning.scalar. It never claims its
// slices. Not for striped rows (plan.strips): throws std::invalid_argument.
struct NormBackwardFusion {
    std::string x, dY, scale, inv_std, dX;
    std::optional<std::string> mean;  // absent: RMSNorm (a planPackedNormBackward plan)
    std::string partial_scale, partial_bias;
};
[[nodiscard]] FusableKernel fusableNormBackward(const PackedLayerNormBackwardPlan& plan, const NormBackwardFusion& norm);

// The partial rows of such a launch: FP32 [samples x blocks, hidden] each. They are its own from its launch to its finalize.
struct FusedNormBackwardTensors {
    Tensor scale, bias;
};
[[nodiscard]] FusedNormBackwardTensors fusedNormBackwardTensors(const PackedLayerNormBackwardPlan& plan);

// workspace: as the plan's launches take it.
void finalizeFusedNormBackward(const PackedLayerNormBackwardPlan& plan,
                               const FusedNormBackwardTensors& partials,
                               Tensor dScale,
                               const std::optional<Tensor>& dBias,
                               const Tensor& workspace,
                               cudaStream_t stream);

}  // namespace ThorImplementation

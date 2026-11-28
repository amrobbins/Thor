#include "Utilities/Expression/PackedLayerNormBackwardKernel.h"

#include "Utilities/Expression/PackedLayerNormBackwardKernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/CudaHelpers.h"

namespace ThorImplementation {
namespace {

using namespace PackedLayerNormBackwardDetail;

using MainKernel = void (*)(const MainParams);

uint32_t elementBytes(DataType dtype) {
    switch (dtype) {
        case DataType::FP32:
            return 4;
        case DataType::FP16:
        case DataType::BF16:
            return 2;
        default:
            throw std::invalid_argument("Packed LayerNorm backward supports FP32, FP16 and BF16 values.");
    }
}

// The configurations that exist, (vecWidth, vecs, chunks), each either for whole rows or for strips (sums given), at
// their launch bound (defaultBoundFor; the 16-bit one-vector one also at 768; bound 0: the default), and, for whole
// rows, also in the form that claims slices.
template <typename T, uint32_t VW, uint32_t V, uint32_t CH, bool S, uint32_t B>
MainKernel form(bool claim) {
    if constexpr (S) {
        return claim ? nullptr : packedLayerNormBackwardMain<T, VW, V, CH, S, B, false>;
    } else {
        if (claim) return packedLayerNormBackwardMain<T, VW, V, CH, S, B, true>;
        return packedLayerNormBackwardMain<T, VW, V, CH, S, B, false>;
    }
}

template <typename T, uint32_t VW, uint32_t V, uint32_t CH, bool S>
MainKernel at(uint32_t bound, bool claim) {
    constexpr uint32_t kDefault = defaultBoundFor(VW, V, CH);
    if (bound == 0 || bound == kDefault) return form<T, VW, V, CH, S, kDefault>(claim);
    if constexpr (sizeof(T) == 2 && VW == 8 && V == 1 && CH == 1 && !S) {
        if (bound == 768) return form<T, VW, V, CH, S, 768>(claim);
    }
    return nullptr;
}

template <typename T, uint32_t VW>
MainKernel mainKernelFor(uint32_t vecs, uint32_t chunks, bool sumsGiven, uint32_t bound, bool claim) {
    if constexpr (VW == 1) {
        if (vecs == 4 && chunks == 1 && !sumsGiven) return at<T, 1, 4, 1, false>(bound, claim);
        if (vecs == 4 && chunks == 4) return sumsGiven ? at<T, 1, 4, 4, true>(bound, claim) : at<T, 1, 4, 4, false>(bound, claim);
    } else if constexpr (sizeof(T) == 2) {
        if (vecs == 1 && chunks == 1 && !sumsGiven) return at<T, VW, 1, 1, false>(bound, claim);
        if (vecs == 2 && chunks == 1 && !sumsGiven) return at<T, VW, 2, 1, false>(bound, claim);
        if (vecs == 1 && chunks == 4 && !sumsGiven) return at<T, VW, 1, 4, false>(bound, claim);
        if (vecs == 1 && chunks == 2 && sumsGiven) return at<T, VW, 1, 2, true>(bound, claim);
    } else {
        if (vecs == 1 && chunks == 1 && !sumsGiven) return at<T, VW, 1, 1, false>(bound, claim);
        if (vecs == 2 && chunks == 1 && !sumsGiven) return at<T, VW, 2, 1, false>(bound, claim);
        if (vecs == 4 && chunks == 1 && !sumsGiven) return at<T, VW, 4, 1, false>(bound, claim);
        if (vecs == 2 && chunks == 4 && !sumsGiven) return at<T, VW, 2, 4, false>(bound, claim);
        if (vecs == 1 && chunks == 4 && sumsGiven) return at<T, VW, 1, 4, true>(bound, claim);
    }
    return nullptr;
}

MainKernel mainKernel(DataType dtype, uint32_t vecWidth, uint32_t vecs, uint32_t chunks, bool sumsGiven, uint32_t bound = 0,
                      bool claim = false) {
    switch (dtype) {
        case DataType::FP32:
            return vecWidth == 1 ? mainKernelFor<float, 1>(vecs, chunks, sumsGiven, bound, claim)
                                 : mainKernelFor<float, 4>(vecs, chunks, sumsGiven, bound, claim);
        case DataType::FP16:
            return vecWidth == 1 ? mainKernelFor<__half, 1>(vecs, chunks, sumsGiven, bound, claim)
                                 : mainKernelFor<__half, 8>(vecs, chunks, sumsGiven, bound, claim);
        case DataType::BF16:
            return vecWidth == 1 ? mainKernelFor<__nv_bfloat16, 1>(vecs, chunks, sumsGiven, bound, claim)
                                 : mainKernelFor<__nv_bfloat16, 8>(vecs, chunks, sumsGiven, bound, claim);
        default:
            return nullptr;
    }
}

MainKernel rowSumsKernel(DataType dtype, uint32_t vecWidth) {
    switch (dtype) {
        case DataType::FP32:
            return vecWidth == 1 ? packedLayerNormBackwardRowSums<float, 1> : packedLayerNormBackwardRowSums<float, 4>;
        case DataType::FP16:
            return vecWidth == 1 ? packedLayerNormBackwardRowSums<__half, 1> : packedLayerNormBackwardRowSums<__half, 8>;
        case DataType::BF16:
            return vecWidth == 1 ? packedLayerNormBackwardRowSums<__nv_bfloat16, 1>
                                 : packedLayerNormBackwardRowSums<__nv_bfloat16, 8>;
        default:
            return nullptr;
    }
}

// The plan's own configuration for (dtype, hidden): one vector a thread up to 512 threads a row, then more vectors a
// thread in one pass while 512 threads hold the row (1642 sweep: within 2% of the best everywhere up to there). Rows of
// 8193-16384 elements read the row twice, 32 columns a thread in 512 threads: FP32 (2,4), FP16 / BF16 (1,4) (1643 /
// 1645 sweeps; one pass with 32 columns a thread spills 200-500 bytes a thread and ran 0.8-1.3 TB/s, 1645). Wider:
// the strip configurations.
void defaultConfiguration(uint32_t bytes, uint32_t vecWidth, uint64_t hidden, uint32_t& vecs, uint32_t& chunks) {
    if (vecWidth == 1) {
        vecs = 4;
        chunks = hidden <= 2048 ? 1 : 4;
        return;
    }
    const uint64_t vectors = hidden / vecWidth;
    chunks = 1;
    if (vectors <= 512) {
        vecs = 1;
    } else if (vectors <= 1024) {
        vecs = 2;
    } else if (bytes == 4 && vectors <= 2048) {
        vecs = 4;
    } else if (bytes == 4 && vectors <= 4096) {
        vecs = 2;
        chunks = 4;
    } else if (bytes == 2 && vectors <= 2048) {
        vecs = 1;
        chunks = 4;
    } else {
        vecs = 1;
        chunks = bytes == 2 ? 2 : 4;
    }
}

uint64_t align256(uint64_t bytes) { return (bytes + 255) & ~uint64_t{255}; }

static_assert(kClaimTagA == kPackedLayerNormBackwardClaimTagA && kClaimTagB == kPackedLayerNormBackwardClaimTagB,
              "the claim tags of the kernels and of the header must agree");

__global__ void initializeClaimState(uint32_t* claimState) {
    claimState[0] = 0;
    claimState[1] = kClaimTagA;
    claimState[2] = kClaimTagB;
}

// A launch claims its slices when one balanced wave of blocks would give a block at least this many rounds; below, a
// block takes one contiguous run of rows (which also keeps dScale / dBias the same bits run to run). RTX 5090, 1652,
// both schedules in one build (us, contiguous / claimed): 1-4 rounds a block contiguous by 2-12% (bf16 2048 x 256, 1:
// 6.03 / 6.26; fp32 2048 x 1024, 4: 15.1 / 16.8); 5 rounds equal (bf16 8192 x 512: 16.67 / 16.67); 7 rounds claimed by
// 0-2% (bf16 2048 x 2048: 17.3 / 17.1; fp32 8192 x 512: 31.1 / 30.5); 9 by 2-6% (bf16 8192 x 1024: 30.6 / 29.9; bf16
// 32768 x 256: 33.6 / 31.6); 11 and up by 1-6%. 6 rounds were not measured; 7 is the first count where claiming won.
// Rounds a block follow the SM count, so the launch's length more than its bytes.
constexpr uint64_t kClaimFromRounds = 7;

void requirePackedDense(const Tensor& t, const std::vector<uint64_t>& dims, const char* name) {
    if (!t.isInitialized() || t.getDimensions() != dims ||
        t.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
        throw std::invalid_argument(std::string("Packed LayerNorm backward incompatible ") + name + " dimensions/placement.");
    }
    std::vector<uint64_t> expected_stride(dims.size(), 1);
    for (size_t i = dims.size(); i-- > 1;) {
        expected_stride[i - 1] = expected_stride[i] * dims[i];
    }
    if (t.getStridesElements() != expected_stride) {
        throw std::invalid_argument(std::string("Packed LayerNorm backward requires contiguous ") + name + ".");
    }
}

}  // namespace

PackedLayerNormBackwardPlan planPackedLayerNormBackward(DataType dtype,
                                                        uint64_t capacityRows,
                                                        uint64_t hidden,
                                                        int gpuNum,
                                                        PackedLayerNormBackwardTuning tuning) {
    const uint32_t bytes = elementBytes(dtype);
    if (capacityRows == 0 || hidden == 0 || hidden >= (uint64_t{1} << 31) ||
        capacityRows > std::numeric_limits<uint64_t>::max() / hidden) {
        throw std::invalid_argument("Packed LayerNorm backward requires a valid [capacity, hidden] (hidden < 2^31).");
    }
    PackedLayerNormBackwardPlan plan;
    plan.dtype = dtype;
    plan.capacityRows = capacityRows;
    plan.hidden = hidden;
    plan.gpuNum = gpuNum;
    // 16-byte vectors when every row starts on 16 bytes (x, dY and dX themselves are 16-byte aligned, checked at
    // launch).
    plan.vecWidth = (hidden * bytes) % 16 == 0 ? 16 / bytes : 1;
    uint32_t vecs = 0, chunks = 0;
    defaultConfiguration(bytes, plan.vecWidth, hidden, vecs, chunks);
    if (tuning.vecs != 0 || tuning.chunks != 0) {
        vecs = tuning.vecs != 0 ? tuning.vecs : vecs;
        chunks = tuning.chunks != 0 ? tuning.chunks : chunks;
    }
    if (mainKernel(dtype, plan.vecWidth, vecs, chunks, false) == nullptr &&
        mainKernel(dtype, plan.vecWidth, vecs, chunks, true) == nullptr) {
        throw std::invalid_argument("Packed LayerNorm backward has no configuration (" + std::to_string(vecs) + ", " +
                                    std::to_string(chunks) + ") for this dtype and width.");
    }
    const Layout layout = layoutFor(hidden, plan.vecWidth, vecs, chunks);
    if (mainKernel(dtype, plan.vecWidth, vecs, chunks, layout.strips > 1) == nullptr) {
        throw std::invalid_argument("Packed LayerNorm backward configuration (" + std::to_string(vecs) + ", " +
                                    std::to_string(chunks) + (layout.strips > 1 ? ") does not hold a row of " : ") is for strips, not a row of ") +
                                    std::to_string(hidden) + " elements.");
    }
    plan.vecs = vecs;
    plan.chunks = chunks;
    plan.threadsPerRow = layout.threadsPerRow;
    plan.groups = layout.groups;
    plan.blockThreads = layout.blockThreads;
    plan.strips = layout.strips;
    plan.stripColumns = layout.stripColumns;
    // Launch bound: 768 for the 16-bit one-vector kernel when a block holds several rows (see defaultBoundFor).
    plan.launchBound = defaultBoundFor(plan.vecWidth, vecs, chunks);
    if (bytes == 2 && plan.vecWidth == 8 && vecs == 1 && chunks == 1 && plan.groups > 1) plan.launchBound = 768;
    if (tuning.launchBound != 0) {
        if (mainKernel(dtype, plan.vecWidth, vecs, chunks, plan.strips > 1, tuning.launchBound) == nullptr) {
            throw std::invalid_argument("Packed LayerNorm backward: no launch bound " + std::to_string(tuning.launchBound) +
                                        " for this configuration.");
        }
        plan.launchBound = tuning.launchBound;
    }

    ScopedGpu scopedGpu(gpuNum);
    int multiprocessors = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, gpuNum));
    int blocksPerMultiprocessor = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerMultiprocessor,
                                                             mainKernel(dtype, plan.vecWidth, vecs, chunks, plan.strips > 1, plan.launchBound),
                                                             static_cast<int>(plan.blockThreads),
                                                             0));
    if (blocksPerMultiprocessor < 1) {
        throw std::runtime_error("Packed LayerNorm backward kernel cannot be resident on this GPU.");
    }
    plan.multiprocessors = static_cast<uint32_t>(multiprocessors);
    plan.residentBlocks = static_cast<uint32_t>(multiprocessors) * static_cast<uint32_t>(blocksPerMultiprocessor);
    plan.residentBlocksClaimed = plan.residentBlocks;
    if (plan.strips == 1) {  // the claiming form is its own kernel: its own register count
        int claimedPerMultiprocessor = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&claimedPerMultiprocessor,
                                                                 mainKernel(dtype, plan.vecWidth, vecs, chunks, false, plan.launchBound, true),
                                                                 static_cast<int>(plan.blockThreads),
                                                                 0));
        if (claimedPerMultiprocessor < 1) {
            throw std::runtime_error("Packed LayerNorm backward kernel cannot be resident on this GPU.");
        }
        plan.residentBlocksClaimed = static_cast<uint32_t>(multiprocessors) * static_cast<uint32_t>(claimedPerMultiprocessor);
    }
    plan.gridBlocksOverride = tuning.gridBlocks;
    plan.schedule = tuning.schedule;  // Auto: by the launch (packedLayerNormBackwardLaunchShape)
    if (plan.schedule == PackedLayerNormBackwardSchedule::Auto && tuning.sliceRounds != 0) {
        plan.schedule = plan.strips > 1 ? PackedLayerNormBackwardSchedule::Interleaved : PackedLayerNormBackwardSchedule::Claimed;
    }
    if (plan.schedule == PackedLayerNormBackwardSchedule::Contiguous && tuning.sliceRounds != 0) {
        throw std::invalid_argument("Packed LayerNorm backward: a contiguous schedule has one slice a block (no sliceRounds).");
    }
    if (plan.schedule == PackedLayerNormBackwardSchedule::Claimed && plan.strips > 1) {
        throw std::invalid_argument("Packed LayerNorm backward: claimed slices need a row that is not striped.");
    }
    plan.sliceRounds = tuning.sliceRounds != 0 ? tuning.sliceRounds : 1;
    // Finalize: the fewest columns a block (8, 16, 32) whose blocks are at most one an SM.
    plan.finalizeColumns = 32;
    for (const uint32_t columns : {8u, 16u}) {
        if ((hidden + columns - 1) / columns <= static_cast<uint64_t>(multiprocessors)) {
            plan.finalizeColumns = columns;
            break;
        }
    }
    plan.maxPartials = std::max({plan.residentBlocks, plan.residentBlocksClaimed, tuning.gridBlocks});
    const uint64_t partialBytes = align256(static_cast<uint64_t>(plan.maxPartials) * hidden * sizeof(float));
    // [claim state: 256 bytes][partial gamma][partial beta][row sums when striping]
    plan.workspaceBytes = 256 + 2 * partialBytes + (plan.strips > 1 ? align256(capacityRows * sizeof(float2)) : 0);
    return plan;
}

PackedLayerNormBackwardLaunchShape packedLayerNormBackwardLaunchShape(const PackedLayerNormBackwardPlan& plan, uint64_t active_rows) {
    PackedLayerNormBackwardLaunchShape shape;
    if (active_rows == 0) return shape;
    const uint64_t rounds = (active_rows + plan.groups - 1) / plan.groups;  // a round: one row a group of a block
    // One wave of resident blocks, unless that would make the partial rows more than 1/16 of the rows' own traffic (3
    // hidden elements a row) -- but never fewer than 4 blocks an SM's worth: few rows are latency-bound, and more
    // blocks win there (1641 grid sweep at 2048 rows).
    const uint64_t trafficBlocks = 3 * active_rows * elementBytes(plan.dtype) / 128;
    const auto wave = [&](uint64_t resident) {
        return std::min<uint64_t>({resident, std::max<uint64_t>(4ull * plan.multiprocessors, trafficBlocks), rounds, plan.maxPartials});
    };
    const uint64_t given = std::min<uint64_t>({plan.gridBlocksOverride, rounds, plan.maxPartials});  // 0: not given
    PackedLayerNormBackwardSchedule schedule = plan.schedule;
    if (schedule == PackedLayerNormBackwardSchedule::Auto) {
        const uint64_t blocks = given != 0 ? given : wave(plan.residentBlocks);
        if ((rounds + blocks - 1) / blocks < kClaimFromRounds) {
            schedule = PackedLayerNormBackwardSchedule::Contiguous;
        } else {
            schedule = plan.strips > 1 ? PackedLayerNormBackwardSchedule::Interleaved : PackedLayerNormBackwardSchedule::Claimed;
        }
    }
    uint64_t blocks;
    uint64_t sliceRounds;
    if (schedule == PackedLayerNormBackwardSchedule::Contiguous) {
        blocks = given != 0 ? given : wave(plan.residentBlocks);
        sliceRounds = (rounds + blocks - 1) / blocks;
    } else {
        // Slices of plan.sliceRounds rounds over one wave, each block the same number of slices (to one) unless the
        // grid is given.
        sliceRounds = plan.sliceRounds;
        const uint64_t slices = (rounds + sliceRounds - 1) / sliceRounds;
        if (given != 0) {
            blocks = std::min<uint64_t>(given, slices);
        } else {
            const bool claimed = schedule == PackedLayerNormBackwardSchedule::Claimed;
            const uint64_t target = std::min<uint64_t>(wave(claimed ? plan.residentBlocksClaimed : plan.residentBlocks), slices);
            const uint64_t perBlock = (slices + target - 1) / target;
            blocks = (slices + perBlock - 1) / perBlock;
        }
    }
    const uint64_t slices = (rounds + sliceRounds - 1) / sliceRounds;
    if (sliceRounds > UINT32_MAX || slices > UINT32_MAX - 2 * blocks) {
        throw std::invalid_argument("Packed LayerNorm backward: too many rows for its slice counters.");
    }
    shape.blocks = static_cast<uint32_t>(std::min<uint64_t>(blocks, slices));
    shape.sliceRounds = static_cast<uint32_t>(sliceRounds);
    shape.slices = static_cast<uint32_t>(slices);
    shape.claimed = schedule == PackedLayerNormBackwardSchedule::Claimed;
    return shape;
}

uint32_t packedLayerNormBackwardGridBlocks(const PackedLayerNormBackwardPlan& plan, uint64_t active_rows) {
    return packedLayerNormBackwardLaunchShape(plan, active_rows).blocks;
}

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
                                               cudaStream_t stream) {
    const std::vector<uint64_t> dims = x.getDimensions();
    if (dims.size() != 2 || dims[0] == 0 || dims[1] == 0 || active_rows > dims[0] ||
        dims[0] > std::numeric_limits<uint64_t>::max() / dims[1]) {
        throw std::invalid_argument("Packed LayerNorm backward requires valid [capacity,hidden] and active prefix.");
    }
    const std::vector<uint64_t> affine_dims{dims[1]};
    const std::vector<uint64_t> stats_dims{dims[0]};
    requirePackedDense(x, dims, "x");
    requirePackedDense(dY, dims, "dY");
    requirePackedDense(dX, dims, "dX");
    requirePackedDense(scale, affine_dims, "scale");
    requirePackedDense(dScale, affine_dims, "dScale");
    requirePackedDense(dBias, affine_dims, "dBias");
    requirePackedDense(mean, stats_dims, "mean");
    requirePackedDense(inv_variance, stats_dims, "inv_variance");
    const auto place = x.getPlacement();
    const Tensor* placement_tensors[] = {&dY, &dX, &scale, &dScale, &dBias, &mean, &inv_variance, &workspace};
    for (const Tensor* t : placement_tensors) {
        if (!t->isInitialized() || t->getPlacement() != place) {
            throw std::invalid_argument("Packed LayerNorm backward tensors must reside on one GPU.");
        }
    }
    if (scale.getDataType() != DataType::FP32 || dScale.getDataType() != DataType::FP32 ||
        dBias.getDataType() != DataType::FP32 || mean.getDataType() != DataType::FP32 ||
        inv_variance.getDataType() != DataType::FP32 || x.getDataType() != dY.getDataType() ||
        x.getDataType() != dX.getDataType()) {
        throw std::invalid_argument("Packed LayerNorm backward requires matching x/dY/dX and FP32 affine/statistics.");
    }
    if (plan.dtype != x.getDataType() || plan.hidden != dims[1] || plan.capacityRows < dims[0] ||
        plan.gpuNum != static_cast<int>(place.getDeviceNum())) {
        throw std::invalid_argument("Packed LayerNorm backward plan does not match its tensors.");
    }
    if (workspace.getArraySizeInBytes() < plan.workspaceBytes || !workspace.isAligned(256)) {
        throw std::invalid_argument("Packed LayerNorm backward workspace is smaller than its plan's or misaligned.");
    }
    if (plan.vecWidth > 1 && !(x.isAligned(16) && dY.isAligned(16) && dX.isAligned(16) && scale.isAligned(16))) {
        throw std::invalid_argument("Packed LayerNorm backward requires 16-byte aligned x, dY, dX and scale.");
    }

    const uint64_t hidden = dims[1];
    if (active_rows == 0) {
        CUDA_CHECK(cudaMemsetAsync(dScale.getMemPtr(), 0, hidden * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(dBias.getMemPtr(), 0, hidden * sizeof(float), stream));
        return;
    }

    const PackedLayerNormBackwardLaunchShape shape = packedLayerNormBackwardLaunchShape(plan, active_rows);
    const uint32_t blocks = shape.blocks;
    const uint64_t partialBytes = align256(static_cast<uint64_t>(plan.maxPartials) * hidden * sizeof(float));
    uint8_t* base = static_cast<uint8_t*>(const_cast<Tensor&>(workspace).getMemPtr());
    MainParams params{};
    params.x = x.getMemPtr();
    params.dy = dY.getMemPtr();
    params.gamma = static_cast<const float*>(scale.getMemPtr());
    params.mean = static_cast<const float*>(mean.getMemPtr());
    params.invStd = static_cast<const float*>(inv_variance.getMemPtr());
    params.dx = dX.getMemPtr();
    uint32_t* const claimState = reinterpret_cast<uint32_t*>(base);
    params.partialGamma = reinterpret_cast<float*>(base + 256);
    params.partialBeta = reinterpret_cast<float*>(base + 256 + partialBytes);
    params.rowSums = plan.strips > 1 ? reinterpret_cast<float2*>(base + 256 + 2 * partialBytes) : nullptr;
    params.rows = active_rows;
    params.hidden = hidden;
    const bool claimed = shape.claimed;
    params.sliceCounter = claimed ? claimState : nullptr;
    params.slices = shape.slices;
    params.sliceRounds = shape.sliceRounds;
    params.stripColumns = plan.stripColumns;
    params.threadsPerRow = plan.threadsPerRow;
    params.groups = plan.groups;

    if (plan.strips > 1) {
        const uint32_t sumBlocks = static_cast<uint32_t>(std::min<uint64_t>(active_rows, 8ull * plan.multiprocessors));
        rowSumsKernel(plan.dtype, plan.vecWidth)<<<sumBlocks, kRowSumsThreads, 0, stream>>>(params);
        CUDA_CHECK(cudaGetLastError());
    }
    const MainKernel kernel = mainKernel(plan.dtype, plan.vecWidth, plan.vecs, plan.chunks, plan.strips > 1, plan.launchBound, claimed);
    kernel<<<dim3(blocks, plan.strips), plan.blockThreads, 0, stream>>>(params);
    CUDA_CHECK(cudaGetLastError());
    const uint32_t finalizeBlocks = static_cast<uint32_t>((hidden + plan.finalizeColumns - 1) / plan.finalizeColumns);
    float* const dGamma = static_cast<float*>(dScale.getMemPtr());
    float* const dBeta = static_cast<float*>(dBias.getMemPtr());
    if (plan.finalizeColumns == 8) {
        packedLayerNormBackwardFinalize<8><<<finalizeBlocks, kFinalizeThreads, 0, stream>>>(params.partialGamma, params.partialBeta, dGamma, dBeta, blocks, hidden, claimState);
    } else if (plan.finalizeColumns == 16) {
        packedLayerNormBackwardFinalize<16><<<finalizeBlocks, kFinalizeThreads, 0, stream>>>(params.partialGamma, params.partialBeta, dGamma, dBeta, blocks, hidden, claimState);
    } else {
        packedLayerNormBackwardFinalize<32><<<finalizeBlocks, kFinalizeThreads, 0, stream>>>(params.partialGamma, params.partialBeta, dGamma, dBeta, blocks, hidden, claimState);
    }
    CUDA_CHECK(cudaGetLastError());
}

void initializePackedLayerNormBackwardWorkspace(const Tensor& workspace, cudaStream_t stream) {
    if (workspace.getArraySizeInBytes() < 256 || !workspace.isAligned(256)) {
        throw std::invalid_argument("Packed LayerNorm backward workspace is smaller than its claim state or misaligned.");
    }
    initializeClaimState<<<1, 1, 0, stream>>>(static_cast<uint32_t*>(const_cast<Tensor&>(workspace).getMemPtr()));
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace ThorImplementation

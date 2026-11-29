#include "Utilities/TensorOperations/Loss/CtcLoss.h"

#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/ScopedGpu.h"

#include <cmath>

namespace ThorImplementation {

namespace {

// What runs after cuDNN's CTC (launchFinishCtcLossOutputs): two launches.
// - Gradients: a group of G lanes a (b, t) row of C classes (G a power of two up to a warp, from C), rows in a
//   grid-stride loop on 64-bit indices, float4 loads and stores where C is a multiple of 4 and the tensors are 16-byte
//   aligned. A row at or past its example's input length is zeroed; a row of an example with a target is scaled; a row
//   of an example with an empty target is the softmax gradient for the all-blank alignment, (softmax - onehot(0)) x
//   scale, from an online max and sum (one read for the normalizer, one for the gradient).
// - Costs: a block an example. With a target, cuDNN's cost scaled; with an empty target, sum over the valid steps of
//   logsumexp(row) - row[0], a group a step and the groups' sums added in a fixed order (the same bits run to run),
//   scaled.
constexpr uint32_t kFinishThreads = 256;
constexpr uint64_t kFinishMostBlocks = 8192;

__device__ __forceinline__ unsigned groupMaskOf(uint32_t groupLanes) {
    if (groupLanes == 32)
        return 0xffffffffu;
    const uint32_t laneInWarp = threadIdx.x & 31u;
    return ((1u << groupLanes) - 1u) << (laneInWarp & ~(groupLanes - 1u));
}

__device__ __forceinline__ void onlineAdd(float& maxSoFar, float& sum, float x) {
    if (x > maxSoFar) {
        sum = sum * expf(maxSoFar - x) + 1.0f;  // exp(-inf) = 0 for the first finite x
        maxSoFar = x;
    } else if (x != -INFINITY) {
        sum += expf(x - maxSoFar);  // a NaN x makes the sum NaN
    }
}

__device__ __forceinline__ void onlineCombine(float& maxSoFar, float& sum, float otherMax, float otherSum) {
    const float largest = fmaxf(maxSoFar, otherMax);
    const float mine = maxSoFar == -INFINITY ? 0.0f : sum * expf(maxSoFar - largest);
    const float theirs = otherMax == -INFINITY ? 0.0f : otherSum * expf(otherMax - largest);
    maxSoFar = largest;
    sum = mine + theirs;
}

// logsumexp of a row of C, over the group's lanes; every lane of the group gets it.
template <uint32_t kVec>
__device__ __forceinline__ float rowLogSumExp(const float* row, uint32_t C, uint32_t lane, uint32_t groupLanes, unsigned mask) {
    float maxSoFar = -INFINITY;
    float sum = 0.0f;
    if constexpr (kVec == 4) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (uint32_t v = lane; v < C / 4; v += groupLanes) {
            const float4 x = row4[v];
            onlineAdd(maxSoFar, sum, x.x);
            onlineAdd(maxSoFar, sum, x.y);
            onlineAdd(maxSoFar, sum, x.z);
            onlineAdd(maxSoFar, sum, x.w);
        }
    } else {
        for (uint32_t c = lane; c < C; c += groupLanes)
            onlineAdd(maxSoFar, sum, row[c]);
    }
    for (uint32_t offset = groupLanes / 2; offset > 0; offset /= 2) {
        const float otherMax = __shfl_xor_sync(mask, maxSoFar, offset, groupLanes);
        const float otherSum = __shfl_xor_sync(mask, sum, offset, groupLanes);
        onlineCombine(maxSoFar, sum, otherMax, otherSum);
    }
    return maxSoFar + logf(sum);
}

template <uint32_t kVec>
__global__ void finishCtcGradients(const float* activations,
                                   float* gradients,
                                   const int* labelLengths,
                                   const int* inputLengths,
                                   uint32_t batchSize,
                                   uint32_t maxTimeSteps,
                                   uint32_t numClasses,
                                   uint32_t groupLanes,
                                   float scale) {
    const uint32_t lane = threadIdx.x & (groupLanes - 1u);
    const uint32_t groupsPerBlock = blockDim.x / groupLanes;
    const unsigned mask = groupMaskOf(groupLanes);
    const uint64_t rows = static_cast<uint64_t>(batchSize) * maxTimeSteps;
    const uint64_t rowStride = static_cast<uint64_t>(gridDim.x) * groupsPerBlock;
    const uint32_t C = numClasses;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * groupsPerBlock + threadIdx.x / groupLanes; row < rows; row += rowStride) {
        const uint32_t b = static_cast<uint32_t>(row / maxTimeSteps);
        const uint32_t t = static_cast<uint32_t>(row - static_cast<uint64_t>(b) * maxTimeSteps);
        float* g = gradients + row * C;
        const float* a = activations + row * C;
        const int length = inputLengths[b];
        const int mode = static_cast<int64_t>(t) >= length ? 0 : (labelLengths[b] != 0 ? 1 : 2);  // zero, scale, empty target
        if (mode == 2) {
            const float logNormalizer = rowLogSumExp<kVec>(a, C, lane, groupLanes, mask);
            // cuDNN's CTC has the blank at class 0: for an empty target the only alignment is blank at every step.
            if constexpr (kVec == 4) {
                const float4* a4 = reinterpret_cast<const float4*>(a);
                float4* g4 = reinterpret_cast<float4*>(g);
                for (uint32_t v = lane; v < C / 4; v += groupLanes) {
                    const float4 x = a4[v];
                    float4 y;
                    y.x = (expf(x.x - logNormalizer) - (v == 0 ? 1.0f : 0.0f)) * scale;
                    y.y = expf(x.y - logNormalizer) * scale;
                    y.z = expf(x.z - logNormalizer) * scale;
                    y.w = expf(x.w - logNormalizer) * scale;
                    g4[v] = y;
                }
            } else {
                for (uint32_t c = lane; c < C; c += groupLanes)
                    g[c] = (expf(a[c] - logNormalizer) - (c == 0 ? 1.0f : 0.0f)) * scale;
            }
        } else if constexpr (kVec == 4) {
            float4* g4 = reinterpret_cast<float4*>(g);
            for (uint32_t v = lane; v < C / 4; v += groupLanes) {
                float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (mode == 1) {
                    y = g4[v];
                    y.x *= scale;
                    y.y *= scale;
                    y.z *= scale;
                    y.w *= scale;
                }
                g4[v] = y;
            }
        } else {
            for (uint32_t c = lane; c < C; c += groupLanes)
                g[c] = mode == 1 ? g[c] * scale : 0.0f;
        }
    }
}

template <uint32_t kVec>
__global__ void finishCtcCosts(const float* activations,
                               float* costs,
                               const int* labelLengths,
                               const int* inputLengths,
                               uint32_t maxTimeSteps,
                               uint32_t numClasses,
                               uint32_t groupLanes,
                               float lossScale) {
    const uint32_t b = blockIdx.x;
    if (labelLengths[b] != 0) {
        if (threadIdx.x == 0)
            costs[b] *= lossScale;
        return;
    }
    const int length = inputLengths[b];
    const uint32_t steps = length <= 0 ? 0u : (static_cast<uint32_t>(length) < maxTimeSteps ? static_cast<uint32_t>(length) : maxTimeSteps);
    const uint32_t lane = threadIdx.x & (groupLanes - 1u);
    const uint32_t group = threadIdx.x / groupLanes;
    const uint32_t groupsPerBlock = blockDim.x / groupLanes;
    const unsigned mask = groupMaskOf(groupLanes);
    float partial = 0.0f;
    for (uint32_t t = group; t < steps; t += groupsPerBlock) {
        const float* a = activations + (static_cast<uint64_t>(b) * maxTimeSteps + t) * numClasses;
        const float logNormalizer = rowLogSumExp<kVec>(a, numClasses, lane, groupLanes, mask);
        partial += logNormalizer - a[0];
    }
    __shared__ float groupSums[kFinishThreads];
    if (lane == 0)
        groupSums[group] = partial;
    __syncthreads();
    if (threadIdx.x == 0) {
        float cost = 0.0f;
        for (uint32_t g = 0; g < groupsPerBlock; ++g)
            cost += groupSums[g];
        costs[b] = cost * lossScale;
    }
}

uint32_t groupLanesFor(uint32_t numClasses, uint32_t vec) {
    const uint32_t need = (numClasses + vec - 1) / vec;
    uint32_t lanes = 1;
    while (lanes < need && lanes < 32)
        lanes *= 2;
    return lanes;
}

}  // namespace

void launchFinishCtcLossOutputs(const float* activations,
                                const int* labelLengths,
                                const int* inputLengths,
                                float* costs,
                                float* gradients,
                                uint32_t batchSize,
                                uint32_t maxTimeSteps,
                                uint32_t numClasses,
                                bool scaleGradients,
                                float lossScale,
                                float gradientScale,
                                Stream stream) {
    THOR_THROW_IF_FALSE(activations != nullptr);
    THOR_THROW_IF_FALSE(labelLengths != nullptr);
    THOR_THROW_IF_FALSE(inputLengths != nullptr);
    THOR_THROW_IF_FALSE(costs != nullptr);
    THOR_THROW_IF_FALSE(!scaleGradients || gradients != nullptr);
    THOR_THROW_IF_FALSE(batchSize > 0);
    THOR_THROW_IF_FALSE(maxTimeSteps > 0);
    THOR_THROW_IF_FALSE(numClasses > 1);

    auto aligned = [](const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; };
    const bool vec4 = numClasses % 4 == 0 && aligned(activations) && (!scaleGradients || aligned(gradients));
    const uint32_t groupLanes = groupLanesFor(numClasses, vec4 ? 4 : 1);

    ScopedGpu scopedGpu(stream.getGpuNum());
    if (vec4) {
        finishCtcCosts<4><<<batchSize, kFinishThreads, 0, stream.getStream()>>>(
            activations, costs, labelLengths, inputLengths, maxTimeSteps, numClasses, groupLanes, lossScale);
    } else {
        finishCtcCosts<1><<<batchSize, kFinishThreads, 0, stream.getStream()>>>(
            activations, costs, labelLengths, inputLengths, maxTimeSteps, numClasses, groupLanes, lossScale);
    }
    if (!scaleGradients)
        return;

    const uint64_t rows = static_cast<uint64_t>(batchSize) * maxTimeSteps;
    const uint64_t rowsPerBlock = kFinishThreads / groupLanes;
    uint64_t blocks = (rows + rowsPerBlock - 1) / rowsPerBlock;
    if (blocks > kFinishMostBlocks)
        blocks = kFinishMostBlocks;
    const dim3 grid(static_cast<uint32_t>(blocks));
    if (vec4) {
        finishCtcGradients<4><<<grid, kFinishThreads, 0, stream.getStream()>>>(
            activations, gradients, labelLengths, inputLengths, batchSize, maxTimeSteps, numClasses, groupLanes, gradientScale);
    } else {
        finishCtcGradients<1><<<grid, kFinishThreads, 0, stream.getStream()>>>(
            activations, gradients, labelLengths, inputLengths, batchSize, maxTimeSteps, numClasses, groupLanes, gradientScale);
    }
}

}  // namespace ThorImplementation

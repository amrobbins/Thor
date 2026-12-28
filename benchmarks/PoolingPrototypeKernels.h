#pragma once
// thor_pooling_benchmark's prototype pooling kernels (PoolingPrototypeKernels.cu): what a kernel of Thor's own does
// with cuDNN's pooling shapes, measured before a kernel is written into the library. Precompiled, 2-d, channels last,
// and only where a pixel's channels are whole 16-byte vectors (C a multiple of 4 in FP32, of 8 in BF16 and FP16).

#include <cuda_runtime.h>

#include <cstdint>

namespace PoolingPrototype {

enum class Element : int { FP32 = 0, BF16 = 1, FP16 = 2 };

// x is [N, H, W, C] and y [N, OH, OW, C]; `vectors` is a pixel's channels in 16-byte vectors.
struct Geometry {
    uint32_t N, H, W, OH, OW, vectors;
    uint32_t window_h, window_w, stride_h, stride_w, pad_h, pad_w;
};

// Windows that do not overlap (a stride at least the window along both axes): the backward is one launch.
inline bool tiled(const Geometry& g) { return g.stride_h >= g.window_h && g.stride_w >= g.window_w; }

// y = the window's maximum, or its average over the positions inside the input. One thread an output vector.
cudaError_t launchForward(Element element, bool max, const void* x, void* y, const Geometry& g, cudaStream_t stream);

// tiled(g) only. One thread a stride cell of the input and vector: it reads its window of x (max: for where the
// maximum is, the first in row order) and its dy, and writes the whole cell of dx.
cudaError_t launchBackwardTiled(Element element, bool max, const void* x, const void* dy, void* dx, const Geometry& g, cudaStream_t stream);

// Average, any windows. One thread an input vector: the sum of dy / count over the windows that hold it.
cudaError_t launchBackwardAverage(Element element, const void* dy, void* dx, const Geometry& g, cudaStream_t stream);

// Max, any windows, in two launches. The first writes each output element's maximum's place in its window (a byte:
// row * window_w + column, the first in row order) into `index`, [N, OH, OW, C] bytes; the second, one thread an
// input vector, sums dy over the windows that hold it and name it.
cudaError_t launchArgmax(Element element, const void* x, void* index, const Geometry& g, cudaStream_t stream);
// The max forward and the places in one launch: what a training forward would run for the second launch to be the
// whole backward.
cudaError_t launchForwardMaxWithPlaces(Element element, const void* x, void* y, void* index, const Geometry& g, cudaStream_t stream);
cudaError_t launchBackwardMaxFromIndex(Element element, const void* index, const void* dy, void* dx, const Geometry& g, cudaStream_t stream);

}  // namespace PoolingPrototype

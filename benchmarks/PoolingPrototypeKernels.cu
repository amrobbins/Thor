// thor_pooling_benchmark's prototype pooling kernels: see PoolingPrototypeKernels.h.

#include "benchmarks/PoolingPrototypeKernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace PoolingPrototype {

namespace {

constexpr unsigned int kBlockThreads = 256;

// A vector's elements: 4 FP32 or 8 of a 16-bit type. KIND is an Element's value.
template <int KIND>
struct Vector {
    enum { COUNT = KIND == 0 ? 4 : 8 };
};

template <int KIND>
__device__ __forceinline__ float fromBits16(unsigned int bits) {
    // BF16 is the upper half of the FP32 of the same value.
    return KIND == 1 ? __uint_as_float(bits << 16) : __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

template <int KIND>
__device__ __forceinline__ unsigned int toBits16(float value) {
    return KIND == 1 ? static_cast<unsigned int>(__bfloat16_as_ushort(__float2bfloat16_rn(value)))
                     : static_cast<unsigned int>(__half_as_ushort(__float2half_rn(value)));
}

template <int KIND>
__device__ __forceinline__ void unpack(const uint4& u, float* v) {
    const unsigned int words[4] = {u.x, u.y, u.z, u.w};
    if (KIND == 0) {
        for (int i = 0; i < 4; ++i) v[i] = __uint_as_float(words[i]);
    } else {
        for (int i = 0; i < 4; ++i) {
            v[2 * i] = fromBits16<KIND>(words[i] & 0xffffu);
            v[2 * i + 1] = fromBits16<KIND>(words[i] >> 16);
        }
    }
}

template <int KIND>
__device__ __forceinline__ uint4 pack(const float* v) {
    unsigned int words[4];
    if (KIND == 0) {
        for (int i = 0; i < 4; ++i) words[i] = __float_as_uint(v[i]);
    } else {
        for (int i = 0; i < 4; ++i) words[i] = toBits16<KIND>(v[2 * i]) | (toBits16<KIND>(v[2 * i + 1]) << 16);
    }
    uint4 packed;
    packed.x = words[0];
    packed.y = words[1];
    packed.z = words[2];
    packed.w = words[3];
    return packed;
}

// The input positions of a window (or of a stride cell) along one axis that are inside the input: [begin, end).
struct Span {
    int begin, end;
};
__device__ __forceinline__ Span spanOf(unsigned int index, unsigned int stride, unsigned int pad, unsigned int extent, unsigned int length) {
    const int first = static_cast<int>(index * stride) - static_cast<int>(pad);
    Span span;
    span.begin = first < 0 ? 0 : first;
    span.end = first + static_cast<int>(extent) < static_cast<int>(length) ? first + static_cast<int>(extent) : static_cast<int>(length);
    return span;
}

__device__ __forceinline__ size_t vectorAt(const Geometry& g, unsigned int n, unsigned int h, unsigned int w, unsigned int v) {
    return (static_cast<size_t>(n * g.H + h) * g.W + w) * g.vectors + v;
}
__device__ __forceinline__ size_t outputVectorAt(const Geometry& g, unsigned int n, unsigned int oh, unsigned int ow, unsigned int v) {
    return (static_cast<size_t>(n * g.OH + oh) * g.OW + ow) * g.vectors + v;
}

// The windows along one axis that hold input position `at`: [first, last].
__device__ __forceinline__ void windowsHolding(
    unsigned int at, unsigned int window, unsigned int stride, unsigned int pad, unsigned int outputs, int& first, int& last) {
    const int padded = static_cast<int>(at + pad);
    last = padded / static_cast<int>(stride);
    if (last > static_cast<int>(outputs) - 1) last = static_cast<int>(outputs) - 1;
    const int reach = padded - static_cast<int>(window) + 1;  // the least window start that still holds it
    first = reach <= 0 ? 0 : (reach + static_cast<int>(stride) - 1) / static_cast<int>(stride);
}

template <int KIND, bool MAX>
__global__ void forwardKernel(const uint4* __restrict__ x, uint4* __restrict__ y, const Geometry g) {
    const unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= g.N * g.OH * g.OW * g.vectors) return;
    const unsigned int v = id % g.vectors;
    unsigned int pixel = id / g.vectors;
    const unsigned int ow = pixel % g.OW;
    pixel /= g.OW;
    const unsigned int oh = pixel % g.OH, n = pixel / g.OH;
    const Span rows = spanOf(oh, g.stride_h, g.pad_h, g.window_h, g.H), columns = spanOf(ow, g.stride_w, g.pad_w, g.window_w, g.W);

    float acc[Vector<KIND>::COUNT];
    for (int e = 0; e < Vector<KIND>::COUNT; ++e) acc[e] = MAX ? -INFINITY : 0.0f;
    for (int h = rows.begin; h < rows.end; ++h) {
        for (int w = columns.begin; w < columns.end; ++w) {
            float values[Vector<KIND>::COUNT];
            unpack<KIND>(x[vectorAt(g, n, h, w, v)], values);
            for (int e = 0; e < Vector<KIND>::COUNT; ++e) acc[e] = MAX ? fmaxf(acc[e], values[e]) : acc[e] + values[e];
        }
    }
    if (!MAX) {
        const float scale = 1.0f / static_cast<float>((rows.end - rows.begin) * (columns.end - columns.begin));
        for (int e = 0; e < Vector<KIND>::COUNT; ++e) acc[e] *= scale;
    }
    y[id] = pack<KIND>(acc);
}

template <int KIND, bool MAX>
__global__ void backwardTiledKernel(const uint4* __restrict__ x, const uint4* __restrict__ dy, uint4* __restrict__ dx, const Geometry g) {
    // The input in stride cells, cell (ch, cw) rows ch * stride_h - pad_h on: every input position is in one, and a
    // cell that has a window (ch < OH, cw < OW) holds it in its first window_h x window_w positions.
    const unsigned int cells_h = (g.H + g.pad_h + g.stride_h - 1) / g.stride_h, cells_w = (g.W + g.pad_w + g.stride_w - 1) / g.stride_w;
    const unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= g.N * cells_h * cells_w * g.vectors) return;
    const unsigned int v = id % g.vectors;
    unsigned int cell = id / g.vectors;
    const unsigned int cw = cell % cells_w;
    cell /= cells_w;
    const unsigned int ch = cell % cells_h, n = cell / cells_h;
    const bool has_window = ch < g.OH && cw < g.OW;
    const Span rows = spanOf(ch, g.stride_h, g.pad_h, g.window_h, g.H), columns = spanOf(cw, g.stride_w, g.pad_w, g.window_w, g.W);
    const Span cell_rows = spanOf(ch, g.stride_h, g.pad_h, g.stride_h, g.H), cell_columns = spanOf(cw, g.stride_w, g.pad_w, g.stride_w, g.W);

    float gradient[Vector<KIND>::COUNT];
    int place[Vector<KIND>::COUNT];  // max: the input position (h * W + w) of each element's maximum; none: -1
    for (int e = 0; e < Vector<KIND>::COUNT; ++e) {
        gradient[e] = 0.0f;
        place[e] = -1;
    }
    if (has_window) {
        unpack<KIND>(dy[outputVectorAt(g, n, ch, cw, v)], gradient);
        if (MAX) {
            float best[Vector<KIND>::COUNT];
            for (int e = 0; e < Vector<KIND>::COUNT; ++e) best[e] = -INFINITY;
            for (int h = rows.begin; h < rows.end; ++h) {
                for (int w = columns.begin; w < columns.end; ++w) {
                    float values[Vector<KIND>::COUNT];
                    unpack<KIND>(x[vectorAt(g, n, h, w, v)], values);
                    for (int e = 0; e < Vector<KIND>::COUNT; ++e) {
                        if (values[e] > best[e]) {  // strictly: the first of equal maxima keeps the gradient
                            best[e] = values[e];
                            place[e] = h * static_cast<int>(g.W) + w;
                        }
                    }
                }
            }
        } else {
            const float scale = 1.0f / static_cast<float>((rows.end - rows.begin) * (columns.end - columns.begin));
            for (int e = 0; e < Vector<KIND>::COUNT; ++e) gradient[e] *= scale;
        }
    }
    for (int h = cell_rows.begin; h < cell_rows.end; ++h) {
        for (int w = cell_columns.begin; w < cell_columns.end; ++w) {
            const bool in_window = has_window && h < rows.end && w < columns.end;
            float out[Vector<KIND>::COUNT];
            for (int e = 0; e < Vector<KIND>::COUNT; ++e) {
                const bool takes = in_window && (!MAX || place[e] == h * static_cast<int>(g.W) + w);
                out[e] = takes ? gradient[e] : 0.0f;
            }
            dx[vectorAt(g, n, h, w, v)] = pack<KIND>(out);
        }
    }
}

template <int KIND>
__global__ void backwardAverageKernel(const uint4* __restrict__ dy, uint4* __restrict__ dx, const Geometry g) {
    const unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= g.N * g.H * g.W * g.vectors) return;
    const unsigned int v = id % g.vectors;
    unsigned int pixel = id / g.vectors;
    const unsigned int w = pixel % g.W;
    pixel /= g.W;
    const unsigned int h = pixel % g.H, n = pixel / g.H;
    int oh_first, oh_last, ow_first, ow_last;
    windowsHolding(h, g.window_h, g.stride_h, g.pad_h, g.OH, oh_first, oh_last);
    windowsHolding(w, g.window_w, g.stride_w, g.pad_w, g.OW, ow_first, ow_last);

    float acc[Vector<KIND>::COUNT];
    for (int e = 0; e < Vector<KIND>::COUNT; ++e) acc[e] = 0.0f;
    for (int oh = oh_first; oh <= oh_last; ++oh) {
        const Span rows = spanOf(oh, g.stride_h, g.pad_h, g.window_h, g.H);
        for (int ow = ow_first; ow <= ow_last; ++ow) {
            const Span columns = spanOf(ow, g.stride_w, g.pad_w, g.window_w, g.W);
            const float scale = 1.0f / static_cast<float>((rows.end - rows.begin) * (columns.end - columns.begin));
            float gradient[Vector<KIND>::COUNT];
            unpack<KIND>(dy[outputVectorAt(g, n, oh, ow, v)], gradient);
            for (int e = 0; e < Vector<KIND>::COUNT; ++e) acc[e] += gradient[e] * scale;
        }
    }
    dx[id] = pack<KIND>(acc);
}

// An output vector's index bytes: 4 in an unsigned int (FP32), 8 in an unsigned long long (the 16-bit types).
template <int KIND>
struct IndexWord {
    typedef unsigned long long type;
};
template <>
struct IndexWord<0> {
    typedef unsigned int type;
};

// Each output element's maximum's place in its window; WITH_Y: and the maximum itself, the forward of a training pass
// that keeps the places for its backward.
template <int KIND, bool WITH_Y>
__global__ void argmaxKernel(
    const uint4* __restrict__ x, uint4* __restrict__ y, typename IndexWord<KIND>::type* __restrict__ index, const Geometry g) {
    const unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= g.N * g.OH * g.OW * g.vectors) return;
    const unsigned int v = id % g.vectors;
    unsigned int pixel = id / g.vectors;
    const unsigned int ow = pixel % g.OW;
    pixel /= g.OW;
    const unsigned int oh = pixel % g.OH, n = pixel / g.OH;
    const Span rows = spanOf(oh, g.stride_h, g.pad_h, g.window_h, g.H), columns = spanOf(ow, g.stride_w, g.pad_w, g.window_w, g.W);
    const int first_h = static_cast<int>(oh * g.stride_h) - static_cast<int>(g.pad_h), first_w = static_cast<int>(ow * g.stride_w) - static_cast<int>(g.pad_w);

    float best[Vector<KIND>::COUNT];
    unsigned int place[Vector<KIND>::COUNT];  // 255: no input was above -inf
    for (int e = 0; e < Vector<KIND>::COUNT; ++e) {
        best[e] = -INFINITY;
        place[e] = 255u;
    }
    for (int h = rows.begin; h < rows.end; ++h) {
        for (int w = columns.begin; w < columns.end; ++w) {
            float values[Vector<KIND>::COUNT];
            unpack<KIND>(x[vectorAt(g, n, h, w, v)], values);
            const unsigned int here = static_cast<unsigned int>((h - first_h) * static_cast<int>(g.window_w) + (w - first_w));
            for (int e = 0; e < Vector<KIND>::COUNT; ++e) {
                if (values[e] > best[e]) {
                    best[e] = values[e];
                    place[e] = here;
                }
            }
        }
    }
    typename IndexWord<KIND>::type word = 0;
    for (int e = 0; e < Vector<KIND>::COUNT; ++e) word |= static_cast<typename IndexWord<KIND>::type>(place[e]) << (8 * e);
    index[id] = word;
    if (WITH_Y) y[id] = pack<KIND>(best);
}

template <int KIND>
__global__ void backwardMaxFromIndexKernel(
    const typename IndexWord<KIND>::type* __restrict__ index, const uint4* __restrict__ dy, uint4* __restrict__ dx, const Geometry g) {
    const unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= g.N * g.H * g.W * g.vectors) return;
    const unsigned int v = id % g.vectors;
    unsigned int pixel = id / g.vectors;
    const unsigned int w = pixel % g.W;
    pixel /= g.W;
    const unsigned int h = pixel % g.H, n = pixel / g.H;
    int oh_first, oh_last, ow_first, ow_last;
    windowsHolding(h, g.window_h, g.stride_h, g.pad_h, g.OH, oh_first, oh_last);
    windowsHolding(w, g.window_w, g.stride_w, g.pad_w, g.OW, ow_first, ow_last);

    float acc[Vector<KIND>::COUNT];
    for (int e = 0; e < Vector<KIND>::COUNT; ++e) acc[e] = 0.0f;
    for (int oh = oh_first; oh <= oh_last; ++oh) {
        const int row = static_cast<int>(h) - (oh * static_cast<int>(g.stride_h) - static_cast<int>(g.pad_h));
        for (int ow = ow_first; ow <= ow_last; ++ow) {
            const int column = static_cast<int>(w) - (ow * static_cast<int>(g.stride_w) - static_cast<int>(g.pad_w));
            const unsigned int here = static_cast<unsigned int>(row * static_cast<int>(g.window_w) + column);
            const size_t at = outputVectorAt(g, n, oh, ow, v);
            const typename IndexWord<KIND>::type word = index[at];
            float gradient[Vector<KIND>::COUNT];
            unpack<KIND>(dy[at], gradient);
            for (int e = 0; e < Vector<KIND>::COUNT; ++e) {
                if (static_cast<unsigned int>((word >> (8 * e)) & 0xffu) == here) acc[e] += gradient[e];
            }
        }
    }
    dx[id] = pack<KIND>(acc);
}

unsigned int blocksFor(uint64_t threads) { return static_cast<unsigned int>((threads + kBlockThreads - 1) / kBlockThreads); }

// The kernels count their threads in 32 bits, and a window's places in a byte.
bool supported(const Geometry& g) {
    const uint64_t most = static_cast<uint64_t>(g.N) * (g.H > g.OH ? g.H : g.OH) * (g.W > g.OW ? g.W : g.OW) * g.vectors;
    return most + kBlockThreads < (1ULL << 32) && g.window_h * g.window_w < 255 && g.vectors > 0;
}

}  // namespace

cudaError_t launchForward(Element element, bool max, const void* x, void* y, const Geometry& g, cudaStream_t stream) {
    if (!supported(g)) return cudaErrorInvalidValue;
    const unsigned int blocks = blocksFor(static_cast<uint64_t>(g.N) * g.OH * g.OW * g.vectors);
    const uint4* const in = static_cast<const uint4*>(x);
    uint4* const out = static_cast<uint4*>(y);
    if (max) {
        switch (element) {
            case Element::FP32: forwardKernel<0, true><<<blocks, kBlockThreads, 0, stream>>>(in, out, g); break;
            case Element::BF16: forwardKernel<1, true><<<blocks, kBlockThreads, 0, stream>>>(in, out, g); break;
            case Element::FP16: forwardKernel<2, true><<<blocks, kBlockThreads, 0, stream>>>(in, out, g); break;
        }
    } else {
        switch (element) {
            case Element::FP32: forwardKernel<0, false><<<blocks, kBlockThreads, 0, stream>>>(in, out, g); break;
            case Element::BF16: forwardKernel<1, false><<<blocks, kBlockThreads, 0, stream>>>(in, out, g); break;
            case Element::FP16: forwardKernel<2, false><<<blocks, kBlockThreads, 0, stream>>>(in, out, g); break;
        }
    }
    return cudaGetLastError();
}

cudaError_t launchBackwardTiled(Element element, bool max, const void* x, const void* dy, void* dx, const Geometry& g, cudaStream_t stream) {
    if (!supported(g) || !tiled(g)) return cudaErrorInvalidValue;
    const uint64_t cells_h = (g.H + g.pad_h + g.stride_h - 1) / g.stride_h, cells_w = (g.W + g.pad_w + g.stride_w - 1) / g.stride_w;
    if (g.N * cells_h * cells_w * g.vectors + kBlockThreads >= (1ULL << 32)) return cudaErrorInvalidValue;
    const unsigned int blocks = blocksFor(g.N * cells_h * cells_w * g.vectors);
    const uint4* const in = static_cast<const uint4*>(x);
    const uint4* const gradient = static_cast<const uint4*>(dy);
    uint4* const out = static_cast<uint4*>(dx);
    if (max) {
        switch (element) {
            case Element::FP32: backwardTiledKernel<0, true><<<blocks, kBlockThreads, 0, stream>>>(in, gradient, out, g); break;
            case Element::BF16: backwardTiledKernel<1, true><<<blocks, kBlockThreads, 0, stream>>>(in, gradient, out, g); break;
            case Element::FP16: backwardTiledKernel<2, true><<<blocks, kBlockThreads, 0, stream>>>(in, gradient, out, g); break;
        }
    } else {
        switch (element) {
            case Element::FP32: backwardTiledKernel<0, false><<<blocks, kBlockThreads, 0, stream>>>(in, gradient, out, g); break;
            case Element::BF16: backwardTiledKernel<1, false><<<blocks, kBlockThreads, 0, stream>>>(in, gradient, out, g); break;
            case Element::FP16: backwardTiledKernel<2, false><<<blocks, kBlockThreads, 0, stream>>>(in, gradient, out, g); break;
        }
    }
    return cudaGetLastError();
}

cudaError_t launchBackwardAverage(Element element, const void* dy, void* dx, const Geometry& g, cudaStream_t stream) {
    if (!supported(g)) return cudaErrorInvalidValue;
    const unsigned int blocks = blocksFor(static_cast<uint64_t>(g.N) * g.H * g.W * g.vectors);
    const uint4* const gradient = static_cast<const uint4*>(dy);
    uint4* const out = static_cast<uint4*>(dx);
    switch (element) {
        case Element::FP32: backwardAverageKernel<0><<<blocks, kBlockThreads, 0, stream>>>(gradient, out, g); break;
        case Element::BF16: backwardAverageKernel<1><<<blocks, kBlockThreads, 0, stream>>>(gradient, out, g); break;
        case Element::FP16: backwardAverageKernel<2><<<blocks, kBlockThreads, 0, stream>>>(gradient, out, g); break;
    }
    return cudaGetLastError();
}

cudaError_t launchArgmax(Element element, const void* x, void* index, const Geometry& g, cudaStream_t stream) {
    if (!supported(g)) return cudaErrorInvalidValue;
    const unsigned int blocks = blocksFor(static_cast<uint64_t>(g.N) * g.OH * g.OW * g.vectors);
    const uint4* const in = static_cast<const uint4*>(x);
    uint4* const none = nullptr;
    switch (element) {
        case Element::FP32:
            argmaxKernel<0, false><<<blocks, kBlockThreads, 0, stream>>>(in, none, static_cast<IndexWord<0>::type*>(index), g);
            break;
        case Element::BF16:
            argmaxKernel<1, false><<<blocks, kBlockThreads, 0, stream>>>(in, none, static_cast<IndexWord<1>::type*>(index), g);
            break;
        case Element::FP16:
            argmaxKernel<2, false><<<blocks, kBlockThreads, 0, stream>>>(in, none, static_cast<IndexWord<2>::type*>(index), g);
            break;
    }
    return cudaGetLastError();
}

cudaError_t launchForwardMaxWithPlaces(Element element, const void* x, void* y, void* index, const Geometry& g, cudaStream_t stream) {
    if (!supported(g)) return cudaErrorInvalidValue;
    const unsigned int blocks = blocksFor(static_cast<uint64_t>(g.N) * g.OH * g.OW * g.vectors);
    const uint4* const in = static_cast<const uint4*>(x);
    uint4* const out = static_cast<uint4*>(y);
    switch (element) {
        case Element::FP32:
            argmaxKernel<0, true><<<blocks, kBlockThreads, 0, stream>>>(in, out, static_cast<IndexWord<0>::type*>(index), g);
            break;
        case Element::BF16:
            argmaxKernel<1, true><<<blocks, kBlockThreads, 0, stream>>>(in, out, static_cast<IndexWord<1>::type*>(index), g);
            break;
        case Element::FP16:
            argmaxKernel<2, true><<<blocks, kBlockThreads, 0, stream>>>(in, out, static_cast<IndexWord<2>::type*>(index), g);
            break;
    }
    return cudaGetLastError();
}

cudaError_t launchBackwardMaxFromIndex(Element element, const void* index, const void* dy, void* dx, const Geometry& g, cudaStream_t stream) {
    if (!supported(g)) return cudaErrorInvalidValue;
    const unsigned int blocks = blocksFor(static_cast<uint64_t>(g.N) * g.H * g.W * g.vectors);
    const uint4* const gradient = static_cast<const uint4*>(dy);
    uint4* const out = static_cast<uint4*>(dx);
    switch (element) {
        case Element::FP32:
            backwardMaxFromIndexKernel<0><<<blocks, kBlockThreads, 0, stream>>>(static_cast<const IndexWord<0>::type*>(index), gradient, out, g);
            break;
        case Element::BF16:
            backwardMaxFromIndexKernel<1><<<blocks, kBlockThreads, 0, stream>>>(static_cast<const IndexWord<1>::type*>(index), gradient, out, g);
            break;
        case Element::FP16:
            backwardMaxFromIndexKernel<2><<<blocks, kBlockThreads, 0, stream>>>(static_cast<const IndexWord<2>::type*>(index), gradient, out, g);
            break;
    }
    return cudaGetLastError();
}

}  // namespace PoolingPrototype

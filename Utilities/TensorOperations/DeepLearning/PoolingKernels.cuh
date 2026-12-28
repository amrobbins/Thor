// Thor's pooling kernels: max and average pooling over one to three spatial axes, channels last, forward and backward
// (PoolingKernels.h says which a launch takes, and launches it).
//
// CUDA text for NVRTC, not compiled with the library: CMake embeds this file (PoolingKernelsText.h), and a kernel of it
// is taken by its name and template arguments (Utilities/Expression/AnnotatedKernels.h). The "//@stitch" lines are comments to a
// kernel by itself: they say where another kernel's work goes when one is fused with it (KernelStitcher.h).
//
// It follows ChannelSlots.cuh in the text a kernel is taken from (ChannelSlotKernels.h): a slot's load and store are
// there. NVRTC has no standard library.
//
// The tensors: x is [N, in0, in1, in2, C] and y [N, out0, out1, out2, C], the axes a lower rank does not have 1 long
// with a window of 1 (so a rank's bytes are its own: [N, W, C] is [N, 1, 1, W, C]). A window's first input position
// along an axis is output * stride - pad; positions outside the input are not part of it (a maximum is of the
// positions inside, an average divides by how many are inside).
//
// Each tensor has its own element type (TX for x, TY for y, TG for dy, TD for dx). A thread has one slot of each:
// E elements, a 16-byte packet (where the types are of one size, E of them 16 bytes, and a pixel's channels are whole
// packets) or one element (E == 1). `slots` is a pixel's.
//
// Measured as precompiled prototypes of the same text at rank 2 (thor_pooling_benchmark, zips 2516 to 2521, RTX 5090,
// batch 32): windows that do not overlap are at what their bytes cost to move both ways; the max forward at stride 2
// matches cuDNN's; a BF16 training step's pooling over twelve public models' layers took 1.0 ms where cuDNN took 5.3.

struct PoolingGeometry {
    uint32_t batch;
    uint32_t in0;
    uint32_t in1;
    uint32_t in2;
    uint32_t out0;
    uint32_t out1;
    uint32_t out2;
    uint32_t slots;
    uint32_t window0;
    uint32_t window1;
    uint32_t window2;
    uint32_t stride0;
    uint32_t stride1;
    uint32_t stride2;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

// -infinity: what a maximum starts from (NVRTC has no INFINITY).
__device__ __forceinline__ float lowest() { return __uint_as_float(0xff800000u); }

// A slot's places, each a P: unsigned char where a window has at most 255 positions, else unsigned int. An element
// whose window had nothing above -infinity has the greatest P, which is no position of a window. A slot's bytes are
// stored as one word.
template <typename P, int E>
__device__ __forceinline__ void storePlaces(void* places, uint32_t slot, const uint32_t* place) {
    if constexpr (sizeof(P) == 1 && E == 8) {
        unsigned long word = 0;
#pragma unroll
        for (int e = 0; e < E; ++e)
            word |= static_cast<unsigned long>(place[e] & 0xffu) << (8 * e);
        static_cast<unsigned long*>(places)[slot] = word;
    } else if constexpr (sizeof(P) == 1 && E == 4) {
        unsigned int word = 0;
#pragma unroll
        for (int e = 0; e < E; ++e)
            word |= (place[e] & 0xffu) << (8 * e);
        static_cast<unsigned int*>(places)[slot] = word;
    } else {
        P* out = static_cast<P*>(places) + slot * E;
#pragma unroll
        for (int e = 0; e < E; ++e)
            out[e] = static_cast<P>(place[e]);
    }
}
template <typename P, int E>
__device__ __forceinline__ void loadPlaces(const void* places, uint32_t slot, uint32_t* place) {
    if constexpr (sizeof(P) == 1 && E == 8) {
        const unsigned long word = static_cast<const unsigned long*>(places)[slot];
#pragma unroll
        for (int e = 0; e < E; ++e)
            place[e] = static_cast<uint32_t>((word >> (8 * e)) & 0xffu);
    } else if constexpr (sizeof(P) == 1 && E == 4) {
        const unsigned int word = static_cast<const unsigned int*>(places)[slot];
#pragma unroll
        for (int e = 0; e < E; ++e)
            place[e] = (word >> (8 * e)) & 0xffu;
    } else {
        const P* in = static_cast<const P*>(places) + slot * E;
#pragma unroll
        for (int e = 0; e < E; ++e)
            place[e] = static_cast<uint32_t>(in[e]);
    }
}

// The input positions of a window (or of a stride cell: `extent` the stride) along one axis that are inside the input:
// [begin, end).
struct PoolingSpan {
    int begin;
    int end;
};
__device__ __forceinline__ PoolingSpan spanOf(uint32_t index, uint32_t stride, uint32_t pad, uint32_t extent, uint32_t length) {
    const int first = static_cast<int>(index * stride) - static_cast<int>(pad);
    PoolingSpan span;
    span.begin = first < 0 ? 0 : first;
    span.end = first + static_cast<int>(extent) < static_cast<int>(length) ? first + static_cast<int>(extent) : static_cast<int>(length);
    return span;
}

// The windows along one axis that hold input position `at`: [first, last].
__device__ __forceinline__ void windowsHolding(uint32_t at, uint32_t window, uint32_t stride, uint32_t pad, uint32_t outputs, int& first, int& last) {
    const int padded = static_cast<int>(at + pad);
    last = padded / static_cast<int>(stride);
    if (last > static_cast<int>(outputs) - 1) last = static_cast<int>(outputs) - 1;
    const int reach = padded - static_cast<int>(window) + 1;  // the least window start that still holds it
    first = reach <= 0 ? 0 : (reach + static_cast<int>(stride) - 1) / static_cast<int>(stride);
}

// A tensor has fewer than 2^31 slots (PoolingKernels.h): a slot's index is 32-bit arithmetic.
__device__ __forceinline__ uint32_t inputSlot(const PoolingGeometry& g, uint32_t n, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t v) {
    return (((n * g.in0 + a0) * g.in1 + a1) * g.in2 + a2) * g.slots + v;
}
__device__ __forceinline__ uint32_t outputSlot(const PoolingGeometry& g, uint32_t n, uint32_t o0, uint32_t o1, uint32_t o2, uint32_t v) {
    return (((n * g.out0 + o0) * g.out1 + o1) * g.out2 + o2) * g.slots + v;
}

// The forward: y = its window's maximum, or its average. One thread an output slot.
// KEEPS_PLACES (a maximum's only): also each element's maximum's place in its window, ((p0 * window1) + p1) * window2 + p2
// from the window's first position, the first in that order of equal maxima, each a P: what a training pass keeps for
// poolBackwardMaxFromPlaces.
template <typename TX, typename TY, typename P, int E, bool IS_MAX, bool KEEPS_PLACES>
__global__ void __launch_bounds__(256) poolForward(const void* __restrict__ x,
                                                   void* __restrict__ y,
                                                   void* __restrict__ places,
                                                   PoolingGeometry g) {
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= g.batch * g.out0 * g.out1 * g.out2 * g.slots) return;
    const uint32_t v = id % g.slots;
    uint32_t pixel = id / g.slots;
    const uint32_t o2 = pixel % g.out2;
    pixel /= g.out2;
    const uint32_t o1 = pixel % g.out1;
    pixel /= g.out1;
    const uint32_t o0 = pixel % g.out0, n = pixel / g.out0;
    const PoolingSpan s0 = spanOf(o0, g.stride0, g.pad0, g.window0, g.in0);
    const PoolingSpan s1 = spanOf(o1, g.stride1, g.pad1, g.window1, g.in1);
    const PoolingSpan s2 = spanOf(o2, g.stride2, g.pad2, g.window2, g.in2);
    const int first0 = static_cast<int>(o0 * g.stride0) - static_cast<int>(g.pad0);
    const int first1 = static_cast<int>(o1 * g.stride1) - static_cast<int>(g.pad1);
    const int first2 = static_cast<int>(o2 * g.stride2) - static_cast<int>(g.pad2);

    //@stitch early ;; id * E ;; v * E
    float acc[E];
    uint32_t place[E];
#pragma unroll
    for (int e = 0; e < E; ++e) {
        acc[e] = IS_MAX ? lowest() : 0.0f;
        place[e] = 0xffffffffu;
    }
    for (int a0 = s0.begin; a0 < s0.end; ++a0) {
        for (int a1 = s1.begin; a1 < s1.end; ++a1) {
            for (int a2 = s2.begin; a2 < s2.end; ++a2) {
                const uint32_t from = inputSlot(g, n, a0, a1, a2, v);
                float values[E];
                //@stitch hold ;; x ;; 1
                //@stitch end
                //@stitch fetch ;; x ;; 0 ;; true ;; from * E
                loadSlot<TX, E>(x, from, values);
                //@stitch end
                //@stitch use ;; x ;; 0 ;; from * E ;; values[*]
                //@stitch end
                if (IS_MAX && KEEPS_PLACES) {
                    const int in_window1 = (a0 - first0) * static_cast<int>(g.window1) + (a1 - first1);
                    const uint32_t here = static_cast<uint32_t>(in_window1 * static_cast<int>(g.window2) + (a2 - first2));
#pragma unroll
                    for (int e = 0; e < E; ++e) {
                        if (values[e] > acc[e]) {  // strictly: the first of equal maxima keeps the place
                            acc[e] = values[e];
                            place[e] = here;
                        }
                    }
                } else {
#pragma unroll
                    for (int e = 0; e < E; ++e)
                        acc[e] = IS_MAX ? fmaxf(acc[e], values[e]) : acc[e] + values[e];
                }
            }
        }
    }
    if (!IS_MAX) {
        const float scale = 1.0f / static_cast<float>((s0.end - s0.begin) * (s1.end - s1.begin) * (s2.end - s2.begin));
#pragma unroll
        for (int e = 0; e < E; ++e)
            acc[e] *= scale;
    }
    //@stitch store ;; y ;; id * E ;; acc[*]
    storeSlot<TY, E>(y, id, acc);
    //@stitch end
    if (IS_MAX && KEEPS_PLACES) storePlaces<P, E>(places, id, place);
}

// The backward where windows do not overlap (a stride at least the window along every axis). The input in stride
// cells, cell c of an axis from position c * stride - pad: every input position is in one cell, and a cell that has a
// window (c < out along every axis) holds it in its first window positions. One thread a cell and slot: it reads its
// window of x (IS_MAX: for where the maximum is, the first of equal ones; an average's kernel has TX and x and reads
// neither) and its dy, and writes the whole cell of dx.
template <typename TX, typename TG, typename TD, int E, bool IS_MAX>
__global__ void __launch_bounds__(256) poolBackwardTiled(const void* __restrict__ x,
                                                         const void* __restrict__ dy,
                                                         void* __restrict__ dx,
                                                         PoolingGeometry g) {
    const uint32_t cells0 = (g.in0 + g.pad0 + g.stride0 - 1) / g.stride0;
    const uint32_t cells1 = (g.in1 + g.pad1 + g.stride1 - 1) / g.stride1;
    const uint32_t cells2 = (g.in2 + g.pad2 + g.stride2 - 1) / g.stride2;
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= g.batch * cells0 * cells1 * cells2 * g.slots) return;
    const uint32_t v = id % g.slots;
    uint32_t cell = id / g.slots;
    const uint32_t c2 = cell % cells2;
    cell /= cells2;
    const uint32_t c1 = cell % cells1;
    cell /= cells1;
    const uint32_t c0 = cell % cells0, n = cell / cells0;
    const bool has_window = c0 < g.out0 && c1 < g.out1 && c2 < g.out2;
    const PoolingSpan s0 = spanOf(c0, g.stride0, g.pad0, g.window0, g.in0);
    const PoolingSpan s1 = spanOf(c1, g.stride1, g.pad1, g.window1, g.in1);
    const PoolingSpan s2 = spanOf(c2, g.stride2, g.pad2, g.window2, g.in2);
    const PoolingSpan cell0 = spanOf(c0, g.stride0, g.pad0, g.stride0, g.in0);
    const PoolingSpan cell1 = spanOf(c1, g.stride1, g.pad1, g.stride1, g.in1);
    const PoolingSpan cell2 = spanOf(c2, g.stride2, g.pad2, g.stride2, g.in2);

    float gradient[E];
    int place[E];  // IS_MAX: the input position ((a0 * in1) + a1) * in2 + a2 of each element's maximum; none: -1
#pragma unroll
    for (int e = 0; e < E; ++e) {
        gradient[e] = 0.0f;
        place[e] = -1;
    }
    if (has_window) {
        const uint32_t from = outputSlot(g, n, c0, c1, c2, v);
        //@stitch hold ;; dy ;; 1
        //@stitch end
        //@stitch fetch ;; dy ;; 0 ;; true ;; from * E
        loadSlot<TG, E>(dy, from, gradient);
        //@stitch end
        //@stitch use ;; dy ;; 0 ;; from * E ;; gradient[*]
        //@stitch end
        if (IS_MAX) {
            float best[E];
#pragma unroll
            for (int e = 0; e < E; ++e)
                best[e] = lowest();
            for (int a0 = s0.begin; a0 < s0.end; ++a0) {
                for (int a1 = s1.begin; a1 < s1.end; ++a1) {
                    for (int a2 = s2.begin; a2 < s2.end; ++a2) {
                        float values[E];
                        loadSlot<TX, E>(x, inputSlot(g, n, a0, a1, a2, v), values);
                        const int here = (a0 * static_cast<int>(g.in1) + a1) * static_cast<int>(g.in2) + a2;
#pragma unroll
                        for (int e = 0; e < E; ++e) {
                            if (values[e] > best[e]) {  // strictly: the first of equal maxima keeps the gradient
                                best[e] = values[e];
                                place[e] = here;
                            }
                        }
                    }
                }
            }
        } else {
            const float scale = 1.0f / static_cast<float>((s0.end - s0.begin) * (s1.end - s1.begin) * (s2.end - s2.begin));
#pragma unroll
            for (int e = 0; e < E; ++e)
                gradient[e] *= scale;
        }
    }
    for (int a0 = cell0.begin; a0 < cell0.end; ++a0) {
        for (int a1 = cell1.begin; a1 < cell1.end; ++a1) {
            for (int a2 = cell2.begin; a2 < cell2.end; ++a2) {
                const bool in_window = has_window && a0 < s0.end && a1 < s1.end && a2 < s2.end;
                const int here = (a0 * static_cast<int>(g.in1) + a1) * static_cast<int>(g.in2) + a2;
                float out[E];
#pragma unroll
                for (int e = 0; e < E; ++e)
                    out[e] = in_window && (!IS_MAX || place[e] == here) ? gradient[e] : 0.0f;
                const uint32_t to = inputSlot(g, n, a0, a1, a2, v);
                //@stitch early ;; to * E ;; v * E
                //@stitch store ;; dx ;; to * E ;; out[*]
                storeSlot<TD, E>(dx, to, out);
                //@stitch end
            }
        }
    }
}

// An average's backward, any windows. One thread an input slot: the sum of dy / count over the windows that hold it.
template <typename TG, typename TD, int E>
__global__ void __launch_bounds__(256) poolBackwardAverage(const void* __restrict__ dy, void* __restrict__ dx, PoolingGeometry g) {
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= g.batch * g.in0 * g.in1 * g.in2 * g.slots) return;
    const uint32_t v = id % g.slots;
    uint32_t pixel = id / g.slots;
    const uint32_t a2 = pixel % g.in2;
    pixel /= g.in2;
    const uint32_t a1 = pixel % g.in1;
    pixel /= g.in1;
    const uint32_t a0 = pixel % g.in0, n = pixel / g.in0;
    int first0, last0, first1, last1, first2, last2;
    windowsHolding(a0, g.window0, g.stride0, g.pad0, g.out0, first0, last0);
    windowsHolding(a1, g.window1, g.stride1, g.pad1, g.out1, first1, last1);
    windowsHolding(a2, g.window2, g.stride2, g.pad2, g.out2, first2, last2);

    //@stitch early ;; id * E ;; v * E
    float acc[E];
#pragma unroll
    for (int e = 0; e < E; ++e)
        acc[e] = 0.0f;
    for (int o0 = first0; o0 <= last0; ++o0) {
        const PoolingSpan s0 = spanOf(o0, g.stride0, g.pad0, g.window0, g.in0);
        for (int o1 = first1; o1 <= last1; ++o1) {
            const PoolingSpan s1 = spanOf(o1, g.stride1, g.pad1, g.window1, g.in1);
            for (int o2 = first2; o2 <= last2; ++o2) {
                const PoolingSpan s2 = spanOf(o2, g.stride2, g.pad2, g.window2, g.in2);
                const float scale = 1.0f / static_cast<float>((s0.end - s0.begin) * (s1.end - s1.begin) * (s2.end - s2.begin));
                float gradient[E];
                loadSlot<TG, E>(dy, outputSlot(g, n, o0, o1, o2, v), gradient);
#pragma unroll
                for (int e = 0; e < E; ++e)
                    acc[e] += gradient[e] * scale;
            }
        }
    }
    //@stitch store ;; dx ;; id * E ;; acc[*]
    storeSlot<TD, E>(dx, id, acc);
    //@stitch end
}

// A maximum's backward from the places its forward kept, any windows. One thread an input slot: the sum of dy over
// the windows that hold it and whose place names it. It does not read x.
template <typename TG, typename TD, typename P, int E>
__global__ void __launch_bounds__(256) poolBackwardMaxFromPlaces(const void* __restrict__ places,
                                                                 const void* __restrict__ dy,
                                                                 void* __restrict__ dx,
                                                                 PoolingGeometry g) {
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= g.batch * g.in0 * g.in1 * g.in2 * g.slots) return;
    const uint32_t v = id % g.slots;
    uint32_t pixel = id / g.slots;
    const uint32_t a2 = pixel % g.in2;
    pixel /= g.in2;
    const uint32_t a1 = pixel % g.in1;
    pixel /= g.in1;
    const uint32_t a0 = pixel % g.in0, n = pixel / g.in0;
    int first0, last0, first1, last1, first2, last2;
    windowsHolding(a0, g.window0, g.stride0, g.pad0, g.out0, first0, last0);
    windowsHolding(a1, g.window1, g.stride1, g.pad1, g.out1, first1, last1);
    windowsHolding(a2, g.window2, g.stride2, g.pad2, g.out2, first2, last2);

    //@stitch early ;; id * E ;; v * E
    float acc[E];
#pragma unroll
    for (int e = 0; e < E; ++e)
        acc[e] = 0.0f;
    for (int o0 = first0; o0 <= last0; ++o0) {
        const int p0 = static_cast<int>(a0) - (o0 * static_cast<int>(g.stride0) - static_cast<int>(g.pad0));
        for (int o1 = first1; o1 <= last1; ++o1) {
            const int p1 = static_cast<int>(a1) - (o1 * static_cast<int>(g.stride1) - static_cast<int>(g.pad1));
            for (int o2 = first2; o2 <= last2; ++o2) {
                const int p2 = static_cast<int>(a2) - (o2 * static_cast<int>(g.stride2) - static_cast<int>(g.pad2));
                const uint32_t here = static_cast<uint32_t>((p0 * static_cast<int>(g.window1) + p1) * static_cast<int>(g.window2) + p2);
                const uint32_t at = outputSlot(g, n, o0, o1, o2, v);
                uint32_t place[E];
                loadPlaces<P, E>(places, at, place);
                float gradient[E];
                loadSlot<TG, E>(dy, at, gradient);
#pragma unroll
                for (int e = 0; e < E; ++e) {
                    if (place[e] == here) acc[e] += gradient[e];
                }
            }
        }
    }
    //@stitch store ;; dx ;; id * E ;; acc[*]
    storeSlot<TD, E>(dx, id, acc);
    //@stitch end
}

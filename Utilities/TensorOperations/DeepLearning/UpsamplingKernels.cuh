// Thor's upsampling kernels: nearest and linear upsampling of a channels-last tensor over one to three spatial axes to
// any output size, forward and backward (UpsamplingKernels.h says which a launch takes, and launches it).
//
// CUDA text for NVRTC, not compiled with the library: CMake embeds this file (UpsamplingKernelsText.h), and a kernel
// of it is taken by its name and template arguments (Utilities/Expression/AnnotatedKernels.h). The //@stitch comments
// are where the kernel stitcher (KernelStitcher.h) joins other kernels to one: at the store of every kernel here, and
// at the nearest backward's load, for it reads each element of dy once. The others read an element several times.
//
// It follows ChannelSlots.cuh in the text a kernel is taken from (ChannelSlotKernels.h): a slot's load and store are
// there. NVRTC has no standard library.
//
// The tensors: x is [N, in0, in1, in2, C] and y [N, out0, out1, out2, C], the axes a lower rank does not have 1 long
// (so a rank's bytes are its own: [N, W, C] is [N, 1, 1, W, C]).
//
// Nearest: along an axis output position o repeats input position floor(o * in / out): where out is a whole multiple
// of in, each input position `factor` times.
//
// Linear (bilinear at two axes, trilinear at three): along an axis output position o is at input coordinate
//   src = max(0, (o + 0.5) * in / out - 0.5)     half-pixel centres
//   src = o * (in - 1) / (out - 1)               corners aligned (0 where out is 1)
// and is x[i0] + frac * (x[min(i0 + 1, in - 1)] - x[i0]) with i0 = floor(src), frac = src - i0; over several axes,
// that along each. src is kept as a ratio of whole numbers, (A * o + B) / D (UpsamplingKernels.cpp reduces it), so
// i0 is exact and frac is a remainder over D.
//
// Each tensor has its own element type (TX for x, TY for y, TG for dy, TD for dx). A thread has one slot of each
// (ChannelSlots.cuh). `slots` is a pixel's.

struct UpsamplingGeometry {
    uint32_t batch;
    uint32_t in0;
    uint32_t in1;
    uint32_t in2;
    uint32_t out0;
    uint32_t out1;
    uint32_t out2;
    uint32_t slots;
    // out / in along the axis where that is whole, else 0: a whole factor's positions are 32-bit arithmetic.
    uint32_t factor0;
    uint32_t factor1;
    uint32_t factor2;
};

// The input position that output position `o` repeats along an axis: floor(o * in / out).
__device__ __forceinline__ uint32_t upsamplingSource(uint32_t o, uint32_t in, uint32_t out, uint32_t factor) {
    if (factor != 0) return o / factor;
    return static_cast<uint32_t>(static_cast<unsigned long long>(o) * in / out);
}

// The first output position along an axis that repeats input position `i` or a later one: ceil(i * out / in). The
// outputs that repeat i are [upsamplingFirst(i), upsamplingFirst(i + 1)): none where out is less than in and i is
// skipped.
__device__ __forceinline__ uint32_t upsamplingFirst(uint32_t i, uint32_t in, uint32_t out, uint32_t factor) {
    if (factor != 0) return i * factor;
    return static_cast<uint32_t>((static_cast<unsigned long long>(i) * out + in - 1) / in);
}

// A tensor has fewer than 2^31 slots (UpsamplingKernels.h): a slot's index is 32-bit arithmetic.
__device__ __forceinline__ uint32_t upsamplingInputSlot(uint32_t in0, uint32_t in1, uint32_t in2, uint32_t slots, uint32_t n, uint32_t a0,
                                                        uint32_t a1, uint32_t a2, uint32_t v) {
    return (((n * in0 + a0) * in1 + a1) * in2 + a2) * slots + v;
}
__device__ __forceinline__ uint32_t upsamplingOutputSlot(uint32_t out0, uint32_t out1, uint32_t out2, uint32_t slots, uint32_t n, uint32_t o0,
                                                         uint32_t o1, uint32_t o2, uint32_t v) {
    return (((n * out0 + o0) * out1 + o1) * out2 + o2) * slots + v;
}

// The forward: y = the input position it repeats. One thread an output slot.
template <typename TX, typename TY, int E>
__global__ void __launch_bounds__(256) upsampleNearestForward(const void* __restrict__ x, void* __restrict__ y, UpsamplingGeometry g) {
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= g.batch * g.out0 * g.out1 * g.out2 * g.slots) return;
    const uint32_t v = id % g.slots;
    uint32_t pixel = id / g.slots;
    const uint32_t o2 = pixel % g.out2;
    pixel /= g.out2;
    const uint32_t o1 = pixel % g.out1;
    pixel /= g.out1;
    const uint32_t o0 = pixel % g.out0, n = pixel / g.out0;
    const uint32_t a0 = upsamplingSource(o0, g.in0, g.out0, g.factor0);
    const uint32_t a1 = upsamplingSource(o1, g.in1, g.out1, g.factor1);
    const uint32_t a2 = upsamplingSource(o2, g.in2, g.out2, g.factor2);

    //@stitch early ;; id * E ;; v * E
    float values[E];
    loadSlot<TX, E>(x, upsamplingInputSlot(g.in0, g.in1, g.in2, g.slots, n, a0, a1, a2, v), values);
    //@stitch store ;; y ;; id * E ;; values[*]
    storeSlot<TY, E>(y, id, values);
    //@stitch end
}

// The backward: dx = the sum of dy over the output positions that repeat it, 0 where none does. One thread an input
// slot. At a whole factor the positions are a block of factor0 * factor1 * factor2, the sum that Expression::upsample's
// backward takes from Thor's reducer there (Utilities/Expression/GeneralFormLowering.h).
template <typename TG, typename TD, int E>
__global__ void __launch_bounds__(256) upsampleNearestBackward(const void* __restrict__ dy, void* __restrict__ dx, UpsamplingGeometry g) {
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= g.batch * g.in0 * g.in1 * g.in2 * g.slots) return;
    const uint32_t v = id % g.slots;
    uint32_t pixel = id / g.slots;
    const uint32_t a2 = pixel % g.in2;
    pixel /= g.in2;
    const uint32_t a1 = pixel % g.in1;
    pixel /= g.in1;
    const uint32_t a0 = pixel % g.in0, n = pixel / g.in0;
    const uint32_t first0 = upsamplingFirst(a0, g.in0, g.out0, g.factor0), end0 = upsamplingFirst(a0 + 1, g.in0, g.out0, g.factor0);
    const uint32_t first1 = upsamplingFirst(a1, g.in1, g.out1, g.factor1), end1 = upsamplingFirst(a1 + 1, g.in1, g.out1, g.factor1);
    const uint32_t first2 = upsamplingFirst(a2, g.in2, g.out2, g.factor2), end2 = upsamplingFirst(a2 + 1, g.in2, g.out2, g.factor2);

    //@stitch early ;; id * E ;; v * E
    float acc[E];
#pragma unroll
    for (int e = 0; e < E; ++e)
        acc[e] = 0.0f;
    for (uint32_t o0 = first0; o0 < end0; ++o0) {
        for (uint32_t o1 = first1; o1 < end1; ++o1) {
            for (uint32_t o2 = first2; o2 < end2; ++o2) {
                const uint32_t from = upsamplingOutputSlot(g.out0, g.out1, g.out2, g.slots, n, o0, o1, o2, v);
                float gradient[E];
                //@stitch hold ;; dy ;; 1
                //@stitch end
                //@stitch fetch ;; dy ;; 0 ;; true ;; from * E
                loadSlot<TG, E>(dy, from, gradient);
                //@stitch end
                //@stitch use ;; dy ;; 0 ;; from * E ;; gradient[*]
                //@stitch end
#pragma unroll
                for (int e = 0; e < E; ++e)
                    acc[e] += gradient[e];
            }
        }
    }
    //@stitch store ;; dx ;; id * E ;; acc[*]
    storeSlot<TD, E>(dx, id, acc);
    //@stitch end
}

// ---- linear ----

struct UpsamplingLinearGeometry {
    uint32_t batch;
    uint32_t in0;
    uint32_t in1;
    uint32_t in2;
    uint32_t out0;
    uint32_t out1;
    uint32_t out2;
    uint32_t slots;
    // An axis's input coordinate of output position o is max(0, A * o + B) / D. A and D are at least 0 and 1.
    int a0;
    int a1;
    int a2;
    int b0;
    int b1;
    int b2;
    int d0;
    int d1;
    int d2;
    // 1 / D.
    float r0;
    float r1;
    float r2;
    // A mod D: what the rest of a coordinate grows by from one output position to the next.
    uint32_t s0;
    uint32_t s1;
    uint32_t s2;
    // The first output position whose A * o + B is not less than 0: the coordinate is held at 0 before it.
    uint32_t z0;
    uint32_t z1;
    uint32_t z2;
};

// Output position o's input coordinate along an axis: its whole part, and (in `frac`) the rest. I is the type the
// products are taken in: int where they fit, else long long (UpsamplingKernels.cpp says which).
template <typename I>
__device__ __forceinline__ uint32_t linearSource(uint32_t o, int a, int b, int d, float r, float& frac) {
    I n = static_cast<I>(a) * static_cast<I>(o) + b;
    if (n < 0) n = 0;
    const I whole = n / d;
    frac = static_cast<float>(n - whole * d) * r;
    return static_cast<uint32_t>(whole);
}

// The first output position along an axis whose input coordinate is `i` or more: the outputs whose coordinate's
// whole part is i are [linearFirst(i), linearFirst(i + 1)). All of them from the last input position on: a
// coordinate is less than `in`.
template <typename I>
__device__ __forceinline__ uint32_t linearFirst(uint32_t i, uint32_t in, uint32_t out, int a, int b, int d) {
    if (i == 0) return 0;
    if (i >= in || a == 0) return out;
    const I least = static_cast<I>(i) * d - b;  // A * o + B >= i * D
    if (least <= 0) return 0;
    const I first = (least + a - 1) / a;
    return first > static_cast<I>(out) ? out : static_cast<uint32_t>(first);
}

// lo + frac * (hi - lo): lo where hi is lo, whatever frac.
__device__ __forceinline__ float linearBetween(float lo, float hi, float frac) { return lo + frac * (hi - lo); }

// The forward. One thread an output slot: along each axis it reads the position its coordinate is in and, where the
// coordinate is past it and there is a next position, the next, and goes from one to the other by the coordinate's
// rest, axis 2 first, then 1, then 0: 1 to 8 slots read. Every index is known at compile time (patch 2531's form
// loaded corners into an array it indexed at run time, at 0.54 to 0.87 of roof in BF16: Log 264).
template <typename TX, typename TY, typename I, int E>
__global__ void __launch_bounds__(256) upsampleLinearForward(const void* __restrict__ x, void* __restrict__ y, UpsamplingLinearGeometry g) {
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= g.batch * g.out0 * g.out1 * g.out2 * g.slots) return;
    const uint32_t v = id % g.slots;
    uint32_t pixel = id / g.slots;
    const uint32_t o2 = pixel % g.out2;
    pixel /= g.out2;
    const uint32_t o1 = pixel % g.out1;
    pixel /= g.out1;
    const uint32_t o0 = pixel % g.out0, n = pixel / g.out0;
    float f0, f1, f2;
    const uint32_t l0 = linearSource<I>(o0, g.a0, g.b0, g.d0, g.r0, f0);
    const uint32_t l1 = linearSource<I>(o1, g.a1, g.b1, g.d1, g.r1, f1);
    const uint32_t l2 = linearSource<I>(o2, g.a2, g.b2, g.d2, g.r2, f2);
    // An axis's next position is read where the coordinate is past its position and there is one: else the value is
    // the position's, as the lerp would give it.
    const bool up0 = f0 != 0.0f && l0 + 1 < g.in0, up1 = f1 != 0.0f && l1 + 1 < g.in1, up2 = f2 != 0.0f && l2 + 1 < g.in2;

    //@stitch early ;; id * E ;; v * E
    float result[E];
#pragma unroll
    for (int c0 = 0; c0 < 2; ++c0) {
        if (c0 == 1 && !up0) break;
        float plane[E];
#pragma unroll
        for (int c1 = 0; c1 < 2; ++c1) {
            if (c1 == 1 && !up1) break;
            const uint32_t a0 = l0 + c0, a1 = l1 + c1;
            float row[E];
            loadSlot<TX, E>(x, upsamplingInputSlot(g.in0, g.in1, g.in2, g.slots, n, a0, a1, l2, v), row);
            if (up2) {
                float next[E];
                loadSlot<TX, E>(x, upsamplingInputSlot(g.in0, g.in1, g.in2, g.slots, n, a0, a1, l2 + 1, v), next);
#pragma unroll
                for (int e = 0; e < E; ++e)
                    row[e] = linearBetween(row[e], next[e], f2);
            }
#pragma unroll
            for (int e = 0; e < E; ++e)
                plane[e] = c1 == 0 ? row[e] : linearBetween(plane[e], row[e], f1);
        }
#pragma unroll
        for (int e = 0; e < E; ++e)
            result[e] = c0 == 0 ? plane[e] : linearBetween(result[e], plane[e], f0);
    }
    //@stitch store ;; y ;; id * E ;; result[*]
    storeSlot<TY, E>(y, id, result);
    //@stitch end
}

// The rest of (A * o + B) / D at output position o, at least 0 and less than D whatever the sign of A * o + B.
template <typename I>
__device__ __forceinline__ uint32_t linearRest(uint32_t o, int a, int b, int d) {
    I rest = (static_cast<I>(a) * static_cast<I>(o) + b) % d;
    if (rest < 0) rest += d;
    return static_cast<uint32_t>(rest);
}

// The rest at the next output position: A mod D more, less D where it reaches it. Nothing is divided.
__device__ __forceinline__ uint32_t linearNextRest(uint32_t rest, uint32_t step, int d) {
    rest += step;
    return rest >= static_cast<uint32_t>(d) ? rest - static_cast<uint32_t>(d) : rest;
}

// The weight on input position p of output position o, one of the outputs between the position before p and the
// position after it. `mid` is the first of them whose coordinate's whole part is p (linearFirst(p)): before it the
// whole part is p - 1 and p is its next, at the rest's weight; from it on p is its position, at 1 less the rest (1 at
// the last position, whose next is itself). Before `zero` the coordinate is held at 0. No branch is needed.
__device__ __forceinline__ float linearWeightAt(uint32_t o, uint32_t rest, uint32_t p, uint32_t mid, uint32_t zero, uint32_t in, float r) {
    const float frac = static_cast<float>(rest) * r;
    const float here = p + 1 < in ? 1.0f - frac : 1.0f;
    const float held = p == 0 ? 1.0f : 0.0f;
    return o < zero ? held : o >= mid ? here : frac;
}

// The backward: dx = each output's dy by its weight on the position, summed over the outputs between the position
// before and the position after along each axis. One thread an input slot.
//
// An axis's walk is its rest alone, the steps are the geometry's, and the innermost loop has no branch but its own, so
// its reads can be issued together. An axis whose coordinates are whole (D is 1: it is not upsampled) has only its own
// position's outputs.
//
// What was measured on the way (RTX 5090, Logs 264 to 268):
//   - a walk of five values an axis took 79 registers in BF16, 3 blocks an SM, and was at 0.45 to 0.91 of roof past
//     one axis; this form takes 64 in both types, 4 blocks: FP32 at 0.95 to 1.05, BF16 at roof on the larger maps and
//     at 0.72 to 0.85 where a thread reads most (4x, three axes), the map is small or the channels are few (64);
//   - more blocks do not help: held to 5 blocks an SM by a second launch bound (48 registers, a few values on the
//     stack) it is 0.95 to 1.02 of this kernel's speed, and to 6 (40 registers) 0.74 to 0.98. A register limit at
//     the link is ignored for a kernel with launch bounds, so the bound is the only way to hold it;
//   - BF16 has eight values a read to unpack and sum where FP32 has four: 37 instructions a read against 21.
template <typename TG, typename TD, typename I, int E>
__global__ void __launch_bounds__(256) upsampleLinearBackward(const void* __restrict__ dy, void* __restrict__ dx, UpsamplingLinearGeometry g) {
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= g.batch * g.in0 * g.in1 * g.in2 * g.slots) return;
    const uint32_t v = id % g.slots;
    uint32_t pixel = id / g.slots;
    const uint32_t p2 = pixel % g.in2;
    pixel /= g.in2;
    const uint32_t p1 = pixel % g.in1;
    pixel /= g.in1;
    const uint32_t p0 = pixel % g.in0, n = pixel / g.in0;
    // From the first output of the position before (this position is its next; none where the coordinates are whole)
    // to the last of this position.
    const uint32_t mid0 = linearFirst<I>(p0, g.in0, g.out0, g.a0, g.b0, g.d0), end0 = linearFirst<I>(p0 + 1, g.in0, g.out0, g.a0, g.b0, g.d0);
    const uint32_t mid1 = linearFirst<I>(p1, g.in1, g.out1, g.a1, g.b1, g.d1), end1 = linearFirst<I>(p1 + 1, g.in1, g.out1, g.a1, g.b1, g.d1);
    const uint32_t mid2 = linearFirst<I>(p2, g.in2, g.out2, g.a2, g.b2, g.d2), end2 = linearFirst<I>(p2 + 1, g.in2, g.out2, g.a2, g.b2, g.d2);
    const uint32_t first0 = p0 == 0 || g.d0 == 1 ? mid0 : linearFirst<I>(p0 - 1, g.in0, g.out0, g.a0, g.b0, g.d0);
    const uint32_t first1 = p1 == 0 || g.d1 == 1 ? mid1 : linearFirst<I>(p1 - 1, g.in1, g.out1, g.a1, g.b1, g.d1);
    const uint32_t first2 = p2 == 0 || g.d2 == 1 ? mid2 : linearFirst<I>(p2 - 1, g.in2, g.out2, g.a2, g.b2, g.d2);
    const uint32_t start1 = linearRest<I>(first1, g.a1, g.b1, g.d1), start2 = linearRest<I>(first2, g.a2, g.b2, g.d2);

    //@stitch early ;; id * E ;; v * E
    float acc[E];
#pragma unroll
    for (int e = 0; e < E; ++e)
        acc[e] = 0.0f;
    uint32_t rest0 = linearRest<I>(first0, g.a0, g.b0, g.d0);
    for (uint32_t o0 = first0; o0 < end0; ++o0, rest0 = linearNextRest(rest0, g.s0, g.d0)) {
        const float w0 = linearWeightAt(o0, rest0, p0, mid0, g.z0, g.in0, g.r0);
        if (w0 == 0.0f) continue;
        uint32_t rest1 = start1;
        for (uint32_t o1 = first1; o1 < end1; ++o1, rest1 = linearNextRest(rest1, g.s1, g.d1)) {
            const float w01 = w0 * linearWeightAt(o1, rest1, p1, mid1, g.z1, g.in1, g.r1);
            if (w01 == 0.0f) continue;
            uint32_t rest2 = start2;
            for (uint32_t o2 = first2; o2 < end2; ++o2, rest2 = linearNextRest(rest2, g.s2, g.d2)) {
                const float w = w01 * linearWeightAt(o2, rest2, p2, mid2, g.z2, g.in2, g.r2);
                float gradient[E];
                loadSlot<TG, E>(dy, upsamplingOutputSlot(g.out0, g.out1, g.out2, g.slots, n, o0, o1, o2, v), gradient);
#pragma unroll
                for (int e = 0; e < E; ++e)
                    acc[e] += w * gradient[e];
            }
        }
    }
    //@stitch store ;; dx ;; id * E ;; acc[*]
    storeSlot<TD, E>(dx, id, acc);
    //@stitch end
}

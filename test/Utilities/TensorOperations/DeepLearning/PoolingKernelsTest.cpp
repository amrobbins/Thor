#include "Utilities/TensorOperations/DeepLearning/PoolingKernels.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/KernelStitcher.h"
#include "Utilities/Expression/StitchedKernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

namespace {

bool hasCudaDevice() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

TensorPlacement cpu() { return TensorPlacement(TensorPlacement::MemDevices::CPU); }
TensorPlacement gpu() { return TensorPlacement(TensorPlacement::MemDevices::GPU, 0); }

float readAsFloat(const Tensor& host, DataType dtype, uint64_t i) {
    switch (dtype) {
        case DataType::FP16:
            return __half2float(host.getMemPtr<half>()[i]);
        case DataType::BF16:
            return __bfloat162float(host.getMemPtr<__nv_bfloat16>()[i]);
        default:
            return host.getMemPtr<float>()[i];
    }
}

void writeFromFloat(Tensor& host, DataType dtype, uint64_t i, float value) {
    switch (dtype) {
        case DataType::FP16:
            host.getMemPtr<half>()[i] = __float2half_rn(value);
            return;
        case DataType::BF16:
            host.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16_rn(value);
            return;
        default:
            host.getMemPtr<float>()[i] = value;
            return;
    }
}

Tensor toDevice(const Tensor& host, Stream& stream) {
    Tensor device(gpu(), host.getDescriptor());
    device.copyFromAsync(host, stream);
    return device;
}

Tensor toHost(const Tensor& device, Stream& stream) {
    Tensor host(cpu(), device.getDescriptor());
    host.copyFromAsync(device, stream);
    stream.synchronize();
    return host;
}

// A device tensor of `value` everywhere: what a kernel must write over, all of it.
Tensor filled(DataType dtype, const std::vector<uint64_t>& dimensions, float value, Stream& stream) {
    Tensor host(cpu(), TensorDescriptor(dtype, dimensions));
    for (uint64_t i = 0; i < host.getTotalNumElements(); ++i)
        writeFromFloat(host, dtype, i, value);
    return toDevice(host, stream);
}

struct Case {
    std::string name;
    PoolingKind kind;
    uint32_t rank;
    std::array<uint64_t, 3> input, window, stride, padBefore, padAfter;
};

PoolingShape shapeOf(const Case& c, DataType dtype, uint64_t batch, uint64_t channels, bool aligned = true) {
    PoolingShape shape;
    shape.kind = c.kind;
    shape.setDTypes(dtype);
    shape.batch = batch;
    shape.channels = channels;
    shape.rank = c.rank;
    shape.aligned = aligned;
    for (uint32_t a = 0; a < c.rank; ++a) {
        shape.input[a] = c.input[a];
        shape.window[a] = c.window[a];
        shape.stride[a] = c.stride[a];
        shape.padBefore[a] = c.padBefore[a];
        shape.output[a] = poolingOutputExtent(c.input[a], c.window[a], c.stride[a], c.padBefore[a], c.padAfter[a]);
    }
    return shape;
}

std::vector<uint64_t> dimensionsOf(const PoolingShape& shape, const std::array<uint64_t, 3>& extents) {
    std::vector<uint64_t> dimensions = {shape.batch};
    for (uint32_t a = 0; a < shape.rank; ++a)
        dimensions.push_back(extents[a]);
    dimensions.push_back(shape.channels);
    return dimensions;
}

// Kernels, each compiled once for the tests of this file: they are kept, for a kernel's module lives as long as it does.
const PoolingForwardKernel& forwardFor(const PoolingShape& shape, bool keepsPlaces) {
    static auto* const kept = new std::deque<PoolingForwardKernel>();  // never destroyed: CUDA is gone by then
    return kept->emplace_back(shape, keepsPlaces, 0);
}
const PoolingBackwardKernel& backwardFor(const PoolingShape& shape) {
    static auto* const kept = new std::deque<PoolingBackwardKernel>();
    return kept->emplace_back(shape, 0);
}

const char* nameOf(DataType dtype) { return dtype == DataType::FP32 ? "fp32" : dtype == DataType::FP16 ? "fp16" : "bf16"; }

// What the passes are, in double precision: y, each maximum's place in its window, and dx of dy, a tied maximum's
// gradient going to the first of them in row order.
struct Reference {
    std::vector<double> y, dx;
    std::vector<uint32_t> places;
};
Reference referenceOf(const PoolingShape& shape, const std::vector<float>& x, const std::vector<float>& dy) {
    // The shape's axes as three, the ones it does not have 1 long.
    std::array<int64_t, 3> in = {1, 1, 1}, out = {1, 1, 1}, window = {1, 1, 1}, stride = {1, 1, 1}, pad = {0, 0, 0};
    for (uint32_t a = 0; a < shape.rank; ++a) {
        const uint32_t to = 3 - shape.rank + a;
        in[to] = static_cast<int64_t>(shape.input[a]);
        out[to] = static_cast<int64_t>(shape.output[a]);
        window[to] = static_cast<int64_t>(shape.window[a]);
        stride[to] = static_cast<int64_t>(shape.stride[a]);
        pad[to] = static_cast<int64_t>(shape.padBefore[a]);
    }
    const int64_t N = static_cast<int64_t>(shape.batch), C = static_cast<int64_t>(shape.channels);
    Reference reference;
    reference.y.resize(N * out[0] * out[1] * out[2] * C);
    reference.places.resize(reference.y.size());
    reference.dx.assign(N * in[0] * in[1] * in[2] * C, 0.0);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t o0 = 0; o0 < out[0]; ++o0) {
            for (int64_t o1 = 0; o1 < out[1]; ++o1) {
                for (int64_t o2 = 0; o2 < out[2]; ++o2) {
                    for (int64_t c = 0; c < C; ++c) {
                        std::vector<int64_t> inside;  // the window's input elements
                        std::vector<int64_t> placeOf;
                        for (int64_t p0 = 0; p0 < window[0]; ++p0) {
                            for (int64_t p1 = 0; p1 < window[1]; ++p1) {
                                for (int64_t p2 = 0; p2 < window[2]; ++p2) {
                                    const int64_t a0 = o0 * stride[0] - pad[0] + p0, a1 = o1 * stride[1] - pad[1] + p1, a2 = o2 * stride[2] - pad[2] + p2;
                                    if (a0 < 0 || a1 < 0 || a2 < 0 || a0 >= in[0] || a1 >= in[1] || a2 >= in[2]) continue;
                                    inside.push_back((((n * in[0] + a0) * in[1] + a1) * in[2] + a2) * C + c);
                                    placeOf.push_back((p0 * window[1] + p1) * window[2] + p2);
                                }
                            }
                        }
                        const int64_t o = (((n * out[0] + o0) * out[1] + o1) * out[2] + o2) * C + c;
                        if (shape.kind == PoolingKind::Max) {
                            size_t best = 0;
                            for (size_t i = 1; i < inside.size(); ++i) {
                                if (x[inside[i]] > x[inside[best]]) best = i;
                            }
                            reference.y[o] = x[inside[best]];
                            reference.places[o] = static_cast<uint32_t>(placeOf[best]);
                            reference.dx[inside[best]] += dy[o];
                        } else {
                            double sum = 0.0;
                            for (const int64_t i : inside)
                                sum += x[i];
                            reference.y[o] = sum / static_cast<double>(inside.size());
                            reference.places[o] = 0;
                            for (const int64_t i : inside)
                                reference.dx[i] += dy[o] / static_cast<double>(inside.size());
                        }
                    }
                }
            }
        }
    }
    return reference;
}

// A value as the type holds it.
float rounded(double value, DataType dtype) {
    Tensor one(cpu(), TensorDescriptor(dtype, {1}));
    writeFromFloat(one, dtype, 0, static_cast<float>(value));
    return readAsFloat(one, dtype, 0);
}

// How many elements of `got` (of `dtype`) are not the reference's: a maximum and its gradient exactly (the data are few
// sixteenths, their sums exact), an average within one of the type's last place.
uint64_t differing(const Tensor& got, const std::vector<double>& want, DataType dtype, PoolingKind kind) {
    const double tolerance = dtype == DataType::FP32 ? 1.0e-6 : dtype == DataType::FP16 ? 1.0 / 1024.0 : 1.0 / 128.0;
    uint64_t differ = 0;
    for (uint64_t i = 0; i < want.size(); ++i) {
        const double value = readAsFloat(got, dtype, i);
        if (kind == PoolingKind::Max)
            differ += value != rounded(want[i], dtype);
        else
            differ += !(std::fabs(value - want[i]) <= tolerance * std::fabs(want[i]) + 1.0e-12);
    }
    return differ;
}

// The forward and the backward of one shape against the reference: the plain forward, and a training pass (the forward
// that keeps the places where the shape has them, then the backward).
void checkPasses(const std::string& name, const PoolingShape& shape, Stream& stream) {
    SCOPED_TRACE(name + ", x " + nameOf(shape.x_dtype) + ", y " + nameOf(shape.y_dtype) + ", dy " + nameOf(shape.dy_dtype) + ", dx " +
                 nameOf(shape.dx_dtype) + ", " + std::to_string(shape.channels) + " channels" + (shape.aligned ? "" : ", elements"));
    ASSERT_TRUE(poolingKernelsCover(shape));
    const std::vector<uint64_t> inDimensions = dimensionsOf(shape, shape.input), outDimensions = dimensionsOf(shape, shape.output);

    // Few levels, so that windows have equal maxima; gradients of sixteenths.
    Tensor xHost(cpu(), TensorDescriptor(shape.x_dtype, inDimensions)), dyHost(cpu(), TensorDescriptor(shape.dy_dtype, outDimensions));
    std::vector<float> x(xHost.getTotalNumElements()), dy(dyHost.getTotalNumElements());
    uint32_t seed = 12345u + static_cast<uint32_t>(x.size() * 31 + dy.size());
    for (uint64_t i = 0; i < x.size(); ++i) {
        seed = seed * 1664525u + 1013904223u;
        x[i] = static_cast<float>(static_cast<int>((seed >> 8) % 32u) - 16) / 4.0f;
        writeFromFloat(xHost, shape.x_dtype, i, x[i]);
    }
    for (uint64_t i = 0; i < dy.size(); ++i) {
        seed = seed * 1664525u + 1013904223u;
        dy[i] = static_cast<float>((seed >> 8) % 64u + 1) / 16.0f;
        writeFromFloat(dyHost, shape.dy_dtype, i, dy[i]);
    }
    const Reference reference = referenceOf(shape, x, dy);
    const Tensor xDevice = toDevice(xHost, stream), dyDevice = toDevice(dyHost, stream);

    Tensor y = filled(shape.y_dtype, outDimensions, 100.0f, stream);
    forwardFor(shape, false).launch(xDevice, y, std::nullopt, stream);
    EXPECT_EQ(differing(toHost(y, stream), reference.y, shape.y_dtype, shape.kind), 0u) << "the plain forward";

    const bool keeps = poolingKeepsPlaces(shape), apart = poolingWindowsAreApart(shape);
    EXPECT_EQ(keeps, shape.kind == PoolingKind::Max && !apart);
    const PoolingBackwardKernel& backward = backwardFor(shape);
    EXPECT_EQ(backward.readsPlaces(), keeps);
    EXPECT_EQ(backward.readsInput(), shape.kind == PoolingKind::Max && apart);
    std::optional<Tensor> places;
    if (keeps) {
        // A byte a place, or four where a window has more than 255 positions.
        const DataType placesDType = poolingPlacesDType(shape);
        places = Tensor(gpu(), TensorDescriptor(placesDType, {poolingOutputElements(shape)}));
        places->memsetAsync(stream, static_cast<int8_t>(7));
        Tensor yTraining = filled(shape.y_dtype, outDimensions, 100.0f, stream);
        forwardFor(shape, true).launch(xDevice, yTraining, places, stream);
        EXPECT_EQ(differing(toHost(yTraining, stream), reference.y, shape.y_dtype, shape.kind), 0u) << "the forward that keeps places";
        const Tensor kept = toHost(places.value(), stream);
        uint64_t differ = 0;
        for (uint64_t i = 0; i < reference.places.size(); ++i)
            differ += (placesDType == DataType::UINT8 ? kept.getMemPtr<uint8_t>()[i] : kept.getMemPtr<uint32_t>()[i]) != reference.places[i];
        EXPECT_EQ(differ, 0u) << "the places";
    }
    Tensor dx = filled(shape.dx_dtype, inDimensions, 100.0f, stream);
    backward.launch(backward.readsInput() ? std::optional<Tensor>(xDevice) : std::nullopt, places, dyDevice, dx, stream);
    EXPECT_EQ(differing(toHost(dx, stream), reference.dx, shape.dx_dtype, shape.kind), 0u) << "the backward";
}

void checkPasses(const Case& c, DataType dtype, uint64_t batch, uint64_t channels, bool aligned, Stream& stream) {
    checkPasses(c.name, shapeOf(c, dtype, batch, channels, aligned), stream);
}

const std::vector<Case>& cases() {
    static const std::vector<Case> all = {
        // Rank 2: the layers of the public models (thor_pooling_benchmark's), small.
        {"max 3x3 /2 pad 1 (ResNet's stem)", PoolingKind::Max, 2, {21, 20}, {3, 3}, {2, 2}, {1, 1}, {1, 1}},
        {"max 2x2 /2 (VGG, U-Net)", PoolingKind::Max, 2, {20, 12}, {2, 2}, {2, 2}, {0, 0}, {0, 0}},
        {"max 2x2 /2, odd extents", PoolingKind::Max, 2, {7, 9}, {2, 2}, {2, 2}, {0, 0}, {0, 0}},
        {"max 3x3 /1 pad 1 (Inception)", PoolingKind::Max, 2, {9, 8}, {3, 3}, {1, 1}, {1, 1}, {1, 1}},
        {"max 3x3 /2 (Inception)", PoolingKind::Max, 2, {17, 11}, {3, 3}, {2, 2}, {0, 0}, {0, 0}},
        {"max 5x5 /1 pad 2 (YOLO's SPP)", PoolingKind::Max, 2, {8, 9}, {5, 5}, {1, 1}, {2, 2}, {2, 2}},
        {"max 2x2 /3 (gaps)", PoolingKind::Max, 2, {11, 10}, {2, 2}, {3, 3}, {0, 0}, {0, 0}},
        {"max 3x3 /3 pad 1", PoolingKind::Max, 2, {10, 11}, {3, 3}, {3, 3}, {1, 1}, {1, 1}},
        {"max 3x2 /2x1 pad 1x0", PoolingKind::Max, 2, {9, 7}, {3, 2}, {2, 1}, {1, 0}, {1, 0}},
        {"max 3x3 /2, padded after only", PoolingKind::Max, 2, {12, 12}, {3, 3}, {2, 2}, {0, 0}, {1, 1}},
        {"max 7x9 global, a stride of its window", PoolingKind::Max, 2, {7, 9}, {7, 9}, {7, 9}, {0, 0}, {0, 0}},
        {"max 7x9 global at stride 1", PoolingKind::Max, 2, {7, 9}, {7, 9}, {1, 1}, {0, 0}, {0, 0}},
        {"max 5x1 /1 (one output down)", PoolingKind::Max, 2, {5, 9}, {5, 1}, {1, 1}, {0, 0}, {0, 0}},
        {"max 16x17 /1 (272 positions: places in words)", PoolingKind::Max, 2, {20, 21}, {16, 17}, {1, 1}, {0, 0}, {0, 0}},
        {"avg 2x2 /2 (DenseNet)", PoolingKind::Average, 2, {12, 14}, {2, 2}, {2, 2}, {0, 0}, {0, 0}},
        {"avg 3x3 /1 pad 1 (Inception)", PoolingKind::Average, 2, {9, 8}, {3, 3}, {1, 1}, {1, 1}, {1, 1}},
        {"avg 7x7 global at stride 1", PoolingKind::Average, 2, {7, 7}, {7, 7}, {1, 1}, {0, 0}, {0, 0}},
        {"avg 3x3 /2 pad 1", PoolingKind::Average, 2, {11, 10}, {3, 3}, {2, 2}, {1, 1}, {1, 1}},
        {"avg 2x2 /3 (gaps)", PoolingKind::Average, 2, {11, 10}, {2, 2}, {3, 3}, {0, 0}, {0, 0}},
        {"avg 3x3 /2 pad 1 before, 2 after", PoolingKind::Average, 2, {10, 9}, {3, 3}, {2, 2}, {1, 1}, {2, 2}},
        // Rank 1.
        {"max 2 /2", PoolingKind::Max, 1, {18}, {2}, {2}, {0}, {0}},
        {"max 3 /2 pad 1", PoolingKind::Max, 1, {17}, {3}, {2}, {1}, {1}},
        {"max 9 /4 pad 4", PoolingKind::Max, 1, {30}, {9}, {4}, {4}, {4}},
        {"max 2 /3 (gaps)", PoolingKind::Max, 1, {14}, {2}, {3}, {0}, {0}},
        {"max 12 global", PoolingKind::Max, 1, {12}, {12}, {12}, {0}, {0}},
        {"avg 2 /2", PoolingKind::Average, 1, {18}, {2}, {2}, {0}, {0}},
        {"avg 3 /1 pad 1", PoolingKind::Average, 1, {11}, {3}, {1}, {1}, {1}},
        {"avg 4 /2 pad 1 before, 2 after", PoolingKind::Average, 1, {13}, {4}, {2}, {1}, {2}},
        // Rank 3.
        {"max 2x2x2 /2", PoolingKind::Max, 3, {4, 6, 6}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {0, 0, 0}},
        {"max 3x3x3 /2 pad 1 (3-d ResNet's stem)", PoolingKind::Max, 3, {5, 7, 6}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
        {"max 1x2x2 /1x2x2", PoolingKind::Max, 3, {3, 6, 4}, {1, 2, 2}, {1, 2, 2}, {0, 0, 0}, {0, 0, 0}},
        {"max 3x3x3 /1x2x2 pad 1", PoolingKind::Max, 3, {4, 7, 7}, {3, 3, 3}, {1, 2, 2}, {1, 1, 1}, {1, 1, 1}},
        {"max 2x3x2 /3 pad 0x1x0 (gaps)", PoolingKind::Max, 3, {7, 8, 7}, {2, 3, 2}, {3, 3, 3}, {0, 1, 0}, {0, 1, 0}},
        {"max 5x5x5 /1 pad 2", PoolingKind::Max, 3, {5, 6, 5}, {5, 5, 5}, {1, 1, 1}, {2, 2, 2}, {2, 2, 2}},
        {"max 7x7x7 /1 pad 3 (343 positions)", PoolingKind::Max, 3, {4, 5, 5}, {7, 7, 7}, {1, 1, 1}, {3, 3, 3}, {3, 3, 3}},
        {"avg 2x2x2 /2", PoolingKind::Average, 3, {4, 6, 6}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {0, 0, 0}},
        {"avg 3x3x3 /1 pad 1", PoolingKind::Average, 3, {4, 5, 5}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}},
        {"avg 2x7x7 global", PoolingKind::Average, 3, {2, 7, 7}, {2, 7, 7}, {1, 1, 1}, {0, 0, 0}, {0, 0, 0}},
        {"avg 3x3x3 /2 pad 1", PoolingKind::Average, 3, {5, 7, 6}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
    };
    return all;
}

// Whether each input is in one window, once.
bool tiles(const PoolingShape& shape) {
    bool all = true;
    for (uint32_t a = 0; a < shape.rank; ++a) all = all && shape.stride[a] == shape.window[a] && shape.padBefore[a] == 0 && shape.input[a] == shape.output[a] * shape.window[a];
    return all;
}

enum class Pass { Forward, ForwardWithPlaces, Backward };

// A pass with a kernel after it (z = s w + c, c a value a channel) and, where each element of its input is read once, one before
// it (m = a b, b a value a channel).
std::vector<FusableKernel> withNeighbours(const PoolingShape& shape, Pass pass) {
    using KernelStitcher::PortAccess;
    const bool backward = pass == Pass::Backward;
    const uint64_t read = backward ? poolingOutputElements(shape) : poolingInputElements(shape), written = backward ? poolingInputElements(shape) : poolingOutputElements(shape);
    const DataType from = backward ? shape.dy_dtype : shape.x_dtype, to = backward ? shape.dx_dtype : shape.y_dtype;
    std::vector<FusableKernel> sequence;
    if (backward ? poolingWindowsAreApart(shape) : tiles(shape)) {
        KernelStitcher::KernelSource& scale = sequence.emplace_back().source;
        scale.label = "scale";
        scale.value = "{m} = {a} * {b};";
        scale.channels = shape.channels;
        scale.inputs = {{"a", "a", from, PortAccess::Elementwise, read}, {"b", "b", DataType::FP32, PortAccess::Channel, shape.channels}};
        scale.outputs = {{"m", "m", from, PortAccess::Elementwise, read}};
    }
    const std::optional<std::string> locator = shape.kind == PoolingKind::Max ? std::optional<std::string>("locator") : std::nullopt;
    sequence.push_back(backward ? PoolingBackwardKernel::fusable(shape, locator, "m", "s")
                                : PoolingForwardKernel::fusable(shape, "m", "s", pass == Pass::ForwardWithPlaces ? std::optional<std::string>("places") : std::nullopt));
    KernelStitcher::KernelSource& gate = sequence.emplace_back().source;
    gate.label = "gate";
    gate.value = "{z} = {s} * {w} + {c};";
    gate.channels = shape.channels;
    gate.inputs = {{"s", "s", to, PortAccess::Elementwise, written}, {"w", "w", to, PortAccess::Elementwise, written}, {"c", "c", DataType::FP32, PortAccess::Channel, shape.channels}};
    gate.outputs = {{"z", "z", DataType::FP32, PortAccess::Elementwise, written}};
    return sequence;
}

}  // namespace

// Every pass takes a kernel that reads what it makes. One that makes what it reads: a forward where each input is in one window,
// a backward where windows do not overlap.
TEST(PoolingKernels, TheyTakeKernelsThatReadWhatTheyMake) {
    for (const Case& c : cases()) {
        const PoolingShape shape = shapeOf(c, DataType::BF16, 2, 32);
        for (const Pass pass : {Pass::Forward, Pass::ForwardWithPlaces, Pass::Backward}) {
            if (pass == Pass::ForwardWithPlaces && !poolingKeepsPlaces(shape)) continue;
            SCOPED_TRACE(c.name + (pass == Pass::Backward ? ", backward" : pass == Pass::Forward ? ", forward" : ", forward with places"));
            const bool backward = pass == Pass::Backward, both = backward ? poolingWindowsAreApart(shape) : tiles(shape);
            const std::vector<FusableKernel> sequence = withNeighbours(shape, pass);
            std::vector<KernelStitcher::KernelSource> sources;
            for (const FusableKernel& kernel : sequence) sources.push_back(kernel.source);
            ASSERT_EQ(sources.size(), both ? 3u : 2u);
            const KernelStitcher::StitchedKernel kernel = KernelStitcher::stitch(sources, {});
            EXPECT_EQ(kernel.owner, both ? 1 : 0);
            EXPECT_EQ(kernel.elements_per_slot, 8u);
            EXPECT_EQ(kernel.source.find("@stitch"), std::string::npos);
            size_t kept = 0;
            for (const auto& argument : kernel.arguments) {
                if (argument.is_scalar) continue;  // a pointer this form of the kernel does not use among them
                EXPECT_NE(argument.name, "s");  // between them: no tensor
                EXPECT_FALSE(both && argument.name == "m");
                if (argument.name != "places" && argument.name != "locator") continue;
                ++kept;
                EXPECT_EQ(argument.written, argument.name == "places");
                EXPECT_EQ(argument.dtype, poolingKeepsPlaces(shape) ? poolingPlacesDType(shape) : DataType::BF16);
            }
            EXPECT_EQ(kept, pass == Pass::ForwardWithPlaces || (backward && shape.kind == PoolingKind::Max) ? 1u : 0u);
            const uint64_t read = backward ? poolingOutputElements(shape) : poolingInputElements(shape);
            KernelStitcher::KernelSource before;
            before.label = "before";
            before.value = "{m} = {a};";
            before.inputs = {{"a", "a", DataType::BF16, KernelStitcher::PortAccess::Elementwise, read}};
            before.outputs = {{"m", "m", DataType::BF16, KernelStitcher::PortAccess::Elementwise, read}};
            EXPECT_EQ(KernelStitcher::whyNotFused({before}, sources[both ? 1 : 0]).empty(), both);
        }
    }
    const Case c = {"max 2x2 /2", PoolingKind::Max, 2, {8, 8}, {2, 2}, {2, 2}, {0, 0}, {0, 0}};
    const PoolingShape shape = shapeOf(c, DataType::BF16, 2, 32);
    EXPECT_ANY_THROW((void)PoolingForwardKernel::fusable(shape, "x", "y", "places"));       // it keeps none
    EXPECT_ANY_THROW((void)PoolingBackwardKernel::fusable(shape, std::nullopt, "dy", "dx"));  // it has to be told where a maximum is
}

// Every pass with its neighbours, each kernel by itself and all as one, against the definition.
TEST(PoolingKernels, FusedTheyAreWhatTheKernelsComputeInTurn) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    size_t turn = 0;
    for (const Case& c : cases())
        for (const Pass pass : {Pass::Forward, Pass::ForwardWithPlaces, Pass::Backward}) {
            // Each in one of the types and as packets or elements, by turns: every case compiles kernels of its own.
            constexpr DataType kTypes[] = {DataType::BF16, DataType::FP32, DataType::FP16, DataType::BF16};
            const DataType dtype = kTypes[turn % 4];
            const uint64_t channels = turn++ % 3 == 2 ? 3 : 16;
            const PoolingShape shape = shapeOf(c, dtype, 2, channels);
            if (pass == Pass::ForwardWithPlaces && !poolingKeepsPlaces(shape)) continue;
            const bool backward = pass == Pass::Backward;
            SCOPED_TRACE(c.name + (backward ? ", backward, " : pass == Pass::Forward ? ", forward, " : ", forward with places, ") + nameOf(dtype) + ", " + std::to_string(channels) + " channels");
            const std::vector<FusableKernel> sequence = withNeighbours(shape, pass);
            const uint64_t inputs = poolingInputElements(shape), outputs = poolingOutputElements(shape);
            const uint64_t read = backward ? outputs : inputs, written = backward ? inputs : outputs;
            // Few bits each, so that no product and no maximum's gradient is rounded.
            uint32_t seed = 2550;
            std::unordered_map<std::string, Tensor> tensors;
            const auto drawn = [&](const std::string& name, DataType type, uint64_t count, float step) {
                Tensor host(cpu(), TensorDescriptor(type, {count}));
                std::vector<float> values(count);
                for (uint64_t i = 0; i < count; ++i) {
                    seed = seed * 1664525u + 1013904223u;
                    writeFromFloat(host, type, i, values[i] = static_cast<float>(static_cast<int>((seed >> 8) % 7u) - 3) * step);
                }
                tensors.emplace(name, toDevice(host, stream));
                return values;
            };
            std::vector<float> made = drawn("m", dtype, read, 0.25f);
            if (sequence.size() == 3) {
                const std::vector<float> a = drawn("a", dtype, read, 0.25f), b = drawn("b", DataType::FP32, channels, 0.5f);
                for (uint64_t i = 0; i < read; ++i) made[i] = a[i] * b[i % channels];
            }
            const std::vector<float> x = backward ? drawn("locator", dtype, inputs, 0.25f) : made;
            const Reference reference = referenceOf(shape, x, backward ? made : std::vector<float>(outputs, 0.0f));
            const DataType places_dtype = poolingPlacesDType(shape);
            if (backward && poolingKeepsPlaces(shape)) {
                Tensor places(cpu(), TensorDescriptor(places_dtype, {outputs}));
                for (uint64_t i = 0; i < outputs; ++i) {
                    if (places_dtype == DataType::UINT8) places.getMemPtr<uint8_t>()[i] = static_cast<uint8_t>(reference.places[i]);
                    else places.getMemPtr<uint32_t>()[i] = reference.places[i];
                }
                tensors.insert_or_assign("locator", toDevice(places, stream));
            }
            const std::vector<float> w = drawn("w", dtype, written, 0.5f), offset = drawn("c", DataType::FP32, channels, 1.0f);
            const std::vector<double>& s = backward ? reference.dx : reference.y;
            tensors.emplace("s", filled(dtype, {written}, 100.0f, stream));
            for (const KernelStitcher::Grouping grouping : {KernelStitcher::Grouping::Separate, KernelStitcher::Grouping::Fused}) {
                const bool fused = grouping == KernelStitcher::Grouping::Fused;
                tensors.insert_or_assign("z", filled(DataType::FP32, {written}, 100.0f, stream));
                if (pass == Pass::ForwardWithPlaces) {
                    Tensor places(gpu(), TensorDescriptor(places_dtype, {outputs}));
                    places.memsetAsync(stream, static_cast<int8_t>(7));
                    tensors.insert_or_assign("places", places);
                }
                const StitchedKernels kernels(sequence, {}, grouping, /*at_limit=*/false, stream);
                EXPECT_EQ(kernels.kernels().size(), fused ? 1u : sequence.size());
                kernels.run(tensors, stream);
                const Tensor z = toHost(tensors.at("z"), stream);
                // Apart, s is rounded to its type; an average's reciprocal is not exact either way.
                const double rounding = shape.kind == PoolingKind::Max ? 0.0 : fused || dtype == DataType::FP32 ? 1.0e-6 : dtype == DataType::FP16 ? 1.0 / 1024.0 : 1.0 / 128.0;
                uint64_t differ = 0;
                for (uint64_t i = 0; i < written; ++i)
                    differ += !(std::fabs(z.getMemPtr<float>()[i] - (s[i] * w[i] + offset[i % channels])) <= rounding * std::fabs(s[i] * w[i]) + 1.0e-6);
                EXPECT_EQ(differ, 0u) << "of " << written << (fused ? ", fused" : ", apart");
                if (pass != Pass::ForwardWithPlaces) continue;
                const Tensor kept = toHost(tensors.at("places"), stream);
                uint64_t misplaced = 0;
                for (uint64_t i = 0; i < outputs; ++i)
                    misplaced += (places_dtype == DataType::UINT8 ? kept.getMemPtr<uint8_t>()[i] : kept.getMemPtr<uint32_t>()[i]) != reference.places[i];
                EXPECT_EQ(misplaced, 0u) << "places" << (fused ? ", fused" : ", apart");
            }
        }
}

TEST(PoolingKernels, AnAxissOutputsAreTheWindowsThatFit) {
    EXPECT_EQ(poolingOutputExtent(112, 3, 2, 1, 1), 56u);  // ResNet's stem
    EXPECT_EQ(poolingOutputExtent(224, 2, 2, 0, 0), 112u);
    EXPECT_EQ(poolingOutputExtent(7, 2, 2, 0, 0), 3u);  // the last position has no window
    EXPECT_EQ(poolingOutputExtent(12, 3, 2, 0, 1), 6u);
    EXPECT_EQ(poolingOutputExtent(7, 7, 1, 0, 0), 1u);
    EXPECT_EQ(poolingOutputExtent(3, 5, 1, 0, 0), 0u);
    EXPECT_EQ(poolingOutputExtent(3, 5, 1, 1, 1), 1u);
    EXPECT_EQ(poolingOutputExtent(8, 0, 1, 0, 0), 0u);
    EXPECT_EQ(poolingOutputExtent(8, 2, 0, 0, 0), 0u);
}

TEST(PoolingKernels, CoversTheShapesItsKernelsTake) {
    const Case stem = {"stem", PoolingKind::Max, 2, {112, 112}, {3, 3}, {2, 2}, {1, 1}, {1, 1}};
    PoolingShape shape = shapeOf(stem, DataType::BF16, 32, 64);
    EXPECT_TRUE(poolingKernelsCover(shape));
    EXPECT_FALSE(poolingWindowsAreApart(shape));
    EXPECT_TRUE(poolingKeepsPlaces(shape));
    EXPECT_EQ(poolingPlacesDType(shape), DataType::UINT8);

    for (const DataType dtype : {DataType::FP32, DataType::FP16, DataType::BF16}) {
        shape.setDTypes(dtype);
        EXPECT_TRUE(poolingKernelsCover(shape));
    }
    for (const DataType dtype : {DataType::FP64, DataType::INT32, DataType::UINT8, DataType::FP8_E4M3}) {
        shape.setDTypes(dtype);
        EXPECT_FALSE(poolingKernelsCover(shape));
    }
    shape.setDTypes(DataType::BF16);
    // Each tensor in its own type; one that is none of the three refuses the shape.
    shape.y_dtype = DataType::FP32;
    shape.dx_dtype = DataType::FP16;
    EXPECT_TRUE(poolingKernelsCover(shape));
    shape.dy_dtype = DataType::FP8_E5M2;
    EXPECT_FALSE(poolingKernelsCover(shape));
    shape.setDTypes(DataType::BF16);

    PoolingShape other = shape;
    other.rank = 0;
    EXPECT_FALSE(poolingKernelsCover(other));
    other.rank = 4;
    EXPECT_FALSE(poolingKernelsCover(other));
    other = shape;
    other.batch = 0;
    EXPECT_FALSE(poolingKernelsCover(other));
    other = shape;
    other.channels = 0;
    EXPECT_FALSE(poolingKernelsCover(other));
    other = shape;
    other.stride[1] = 0;
    EXPECT_FALSE(poolingKernelsCover(other));
    other = shape;
    other.output[0] = 0;
    EXPECT_FALSE(poolingKernelsCover(other));
    // A padding as long as its window: a window of padding only.
    other = shape;
    other.padBefore[0] = 3;
    EXPECT_FALSE(poolingKernelsCover(other));
    // A last window that starts past the input.
    other = shape;
    other.output[1] = 58;
    EXPECT_FALSE(poolingKernelsCover(other));
    other.output[1] = 57;  // its first position is the input's last
    EXPECT_TRUE(poolingKernelsCover(other));
    // 2^31 elements.
    other = shape;
    other.batch = 2675;
    EXPECT_FALSE(poolingKernelsCover(other));
    other.batch = 2674;
    EXPECT_TRUE(poolingKernelsCover(other));

    // An overlapping maximum keeps each maximum's place: a byte where a window has at most 255 positions, else four.
    const Case wide = {"16x16 /1", PoolingKind::Max, 2, {32, 32}, {16, 16}, {1, 1}, {0, 0}, {0, 0}};
    EXPECT_TRUE(poolingKernelsCover(shapeOf(wide, DataType::FP32, 2, 16)));
    EXPECT_TRUE(poolingKeepsPlaces(shapeOf(wide, DataType::FP32, 2, 16)));
    EXPECT_EQ(poolingPlacesDType(shapeOf(wide, DataType::FP32, 2, 16)), DataType::UINT32);
    Case fits = wide;
    fits.window = {15, 17};
    EXPECT_EQ(poolingPlacesDType(shapeOf(fits, DataType::FP32, 2, 16)), DataType::UINT8);
    EXPECT_EQ(poolingPlacesDType(255), DataType::UINT8);
    EXPECT_EQ(poolingPlacesDType(256), DataType::UINT32);
    Case average = wide;
    average.kind = PoolingKind::Average;
    EXPECT_TRUE(poolingKernelsCover(shapeOf(average, DataType::FP32, 2, 16)));
    EXPECT_FALSE(poolingKeepsPlaces(shapeOf(average, DataType::FP32, 2, 16)));
    Case tiles = wide;
    tiles.stride = {16, 16};
    EXPECT_TRUE(poolingWindowsAreApart(shapeOf(tiles, DataType::FP32, 2, 16)));
    EXPECT_FALSE(poolingKeepsPlaces(shapeOf(tiles, DataType::FP32, 2, 16)));
    // A shape the kernels do not take keeps none.
    PoolingShape uncovered = shapeOf(fits, DataType::FP32, 2, 16);
    uncovered.padBefore[0] = 15;
    EXPECT_FALSE(poolingKernelsCover(uncovered));
    EXPECT_FALSE(poolingKeepsPlaces(uncovered));
}

TEST(PoolingKernels, WindowsAreApartWhereNoStrideIsLessThanItsWindow) {
    const auto apart = [](const Case& c) { return poolingWindowsAreApart(shapeOf(c, DataType::FP32, 2, 16)); };
    EXPECT_TRUE(apart({"2x2 /2", PoolingKind::Max, 2, {8, 8}, {2, 2}, {2, 2}, {0, 0}, {0, 0}}));
    EXPECT_TRUE(apart({"2x2 /3", PoolingKind::Average, 2, {8, 8}, {2, 2}, {3, 3}, {0, 0}, {0, 0}}));
    EXPECT_TRUE(apart({"3x3 /3 pad 1", PoolingKind::Max, 2, {8, 8}, {3, 3}, {3, 3}, {1, 1}, {1, 1}}));
    EXPECT_FALSE(apart({"3x3 /2", PoolingKind::Max, 2, {9, 9}, {3, 3}, {2, 2}, {0, 0}, {0, 0}}));
    EXPECT_FALSE(apart({"3x2 /2x2", PoolingKind::Average, 2, {9, 8}, {3, 2}, {2, 2}, {0, 0}, {0, 0}}));
    EXPECT_FALSE(apart({"2x2x3 /2", PoolingKind::Max, 3, {4, 4, 9}, {2, 2, 3}, {2, 2, 2}, {0, 0, 0}, {0, 0, 0}}));
    EXPECT_TRUE(apart({"1x2x2 /1x2x2", PoolingKind::Max, 3, {4, 4, 8}, {1, 2, 2}, {1, 2, 2}, {0, 0, 0}, {0, 0, 0}}));
    // By the strides alone: a window as long as its axis is apart at a stride of its window, not at a lesser one.
    EXPECT_TRUE(apart({"5x2 /5x2 on 5 rows", PoolingKind::Max, 2, {5, 8}, {5, 2}, {5, 2}, {0, 0}, {0, 0}}));
    EXPECT_FALSE(apart({"5x2 /1x2 on 5 rows", PoolingKind::Max, 2, {5, 8}, {5, 2}, {1, 2}, {0, 0}, {0, 0}}));
}

TEST(PoolingKernels, MatchTheReferenceAtEveryRankInPackets) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    // 16 channels: whole 16-byte packets in every type.
    for (const DataType dtype : {DataType::BF16, DataType::FP16, DataType::FP32}) {
        for (const Case& c : cases())
            checkPasses(c, dtype, 2, 16, true, stream);
    }
}

TEST(PoolingKernels, MatchTheReferenceAnElementAThread) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    for (const DataType dtype : {DataType::BF16, DataType::FP16, DataType::FP32}) {
        for (const Case& c : cases()) {
            // 5 channels are no whole packets; 16 are, of tensors that are not said to be aligned.
            checkPasses(c, dtype, 3, 5, true, stream);
            if (c.rank == 2) checkPasses(c, dtype, 2, 16, false, stream);
        }
    }
}

TEST(PoolingKernels, MatchTheReferenceOnMoreSlotsThanABlock) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    const std::vector<Case> wider = {
        {"max 3x3 /2 pad 1", PoolingKind::Max, 2, {33, 30}, {3, 3}, {2, 2}, {1, 1}, {1, 1}},
        {"max 2x2 /2", PoolingKind::Max, 2, {31, 34}, {2, 2}, {2, 2}, {0, 0}, {0, 0}},
        {"avg 3x3 /1 pad 1", PoolingKind::Average, 2, {19, 17}, {3, 3}, {1, 1}, {1, 1}, {1, 1}},
        {"avg 2x2 /2", PoolingKind::Average, 2, {30, 31}, {2, 2}, {2, 2}, {0, 0}, {0, 0}},
        {"max 3x3x3 /2 pad 1", PoolingKind::Max, 3, {9, 15, 14}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
        {"max 3 /2 pad 1", PoolingKind::Max, 1, {1001}, {3}, {2}, {1}, {1}},
    };
    for (const DataType dtype : {DataType::BF16, DataType::FP32}) {
        for (const Case& c : wider)
            checkPasses(c, dtype, 5, 48, true, stream);
    }
}

TEST(PoolingKernels, MatchTheReferenceWhereTheTensorsTypesDiffer) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    struct Types {
        DataType x, y, dy, dx;
    };
    // Of two sizes (an element a thread), and of one size (packets).
    const std::vector<Types> types = {{DataType::BF16, DataType::FP32, DataType::FP32, DataType::FP32},
                                      {DataType::FP32, DataType::BF16, DataType::BF16, DataType::FP32},
                                      {DataType::FP16, DataType::BF16, DataType::BF16, DataType::FP16},
                                      {DataType::BF16, DataType::BF16, DataType::FP16, DataType::BF16}};
    for (const Types& t : types) {
        for (const Case& c : cases()) {
            if (c.rank != 2) continue;
            PoolingShape shape = shapeOf(c, t.x, 2, 16);
            shape.y_dtype = t.y;
            shape.dy_dtype = t.dy;
            shape.dx_dtype = t.dx;
            checkPasses(c.name, shape, stream);
        }
    }
}

TEST(PoolingKernels, ATiedMaximumsGradientGoesToTheFirstInRowOrder) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    // Every input the same: each window's maximum is its first position inside the input.
    for (const bool overlapping : {false, true}) {
        const Case c = {overlapping ? "3x3 /2 pad 1" : "2x2 /2", PoolingKind::Max, 2, {6, 6}, {overlapping ? 3u : 2u, overlapping ? 3u : 2u}, {2, 2},
                        {overlapping ? 1u : 0u, overlapping ? 1u : 0u}, {overlapping ? 1u : 0u, overlapping ? 1u : 0u}};
        const PoolingShape shape = shapeOf(c, DataType::FP32, 1, 16);
        ASSERT_EQ(poolingKeepsPlaces(shape), overlapping);
        Tensor x = filled(DataType::FP32, {1, 6, 6, 16}, 1.5f, stream), dy = filled(DataType::FP32, {1, 3, 3, 16}, 1.0f, stream);
        Tensor y = filled(DataType::FP32, {1, 3, 3, 16}, 100.0f, stream), dx = filled(DataType::FP32, {1, 6, 6, 16}, 100.0f, stream);
        std::optional<Tensor> places;
        if (overlapping) places = Tensor(gpu(), TensorDescriptor(DataType::UINT8, {poolingOutputElements(shape)}));
        forwardFor(shape, overlapping).launch(x, y, places, stream);
        backwardFor(shape).launch(overlapping ? std::nullopt : std::optional<Tensor>(x), places, dy, dx, stream);
        const Tensor dxHost = toHost(dx, stream);
        for (uint64_t h = 0; h < 6; ++h) {
            for (uint64_t w = 0; w < 6; ++w) {
                // 2x2 /2: a window's first position is (even, even). 3x3 /2 pad 1: windows start at -1, 1, 3, whose first
                // positions inside are 0, 1, 3.
                const auto first = [&](uint64_t at) { return overlapping ? at == 0 || at == 1 || at == 3 : at % 2 == 0; };
                const float want = first(h) && first(w) ? 1.0f : 0.0f;
                for (uint64_t ch = 0; ch < 16; ++ch)
                    ASSERT_EQ(dxHost.getMemPtr<float>()[(h * 6 + w) * 16 + ch], want) << (overlapping ? "overlapping" : "apart") << " at " << h << ", " << w;
            }
        }
    }
}

TEST(PoolingKernels, RefusesTensorsThatAreNotItsShapes) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    const Case c = {"3x3 /2 pad 1", PoolingKind::Max, 2, {9, 9}, {3, 3}, {2, 2}, {1, 1}, {1, 1}};
    const PoolingShape shape = shapeOf(c, DataType::BF16, 2, 16);
    const PoolingForwardKernel& plain = forwardFor(shape, false);
    const PoolingForwardKernel& keeping = forwardFor(shape, true);
    const PoolingBackwardKernel& backward = backwardFor(shape);
    Tensor x(gpu(), TensorDescriptor(DataType::BF16, {2, 9, 9, 16})), y(gpu(), TensorDescriptor(DataType::BF16, {2, 5, 5, 16}));
    Tensor dy = y.clone(), dx = x.clone();
    Tensor places(gpu(), TensorDescriptor(poolingPlacesDType(shape), {poolingOutputElements(shape)}));
    Tensor smallY(gpu(), TensorDescriptor(DataType::BF16, {2, 5, 4, 16})), fp32Y(gpu(), TensorDescriptor(DataType::FP32, {2, 5, 5, 16}));
    Tensor fewPlaces(gpu(), TensorDescriptor(DataType::UINT8, {poolingOutputElements(shape) - 16}));

    EXPECT_NO_THROW(plain.launch(x, y, std::nullopt, stream));
    EXPECT_ANY_THROW(plain.launch(x, y, places, stream));  // a plain forward keeps none
    EXPECT_ANY_THROW(plain.launch(x, smallY, std::nullopt, stream));
    EXPECT_ANY_THROW(plain.launch(x, fp32Y, std::nullopt, stream));
    EXPECT_NO_THROW(keeping.launch(x, y, places, stream));
    EXPECT_ANY_THROW(keeping.launch(x, y, std::nullopt, stream));
    EXPECT_ANY_THROW(keeping.launch(x, y, fewPlaces, stream));
    EXPECT_NO_THROW(backward.launch(std::nullopt, places, dy, dx, stream));
    EXPECT_ANY_THROW(backward.launch(x, places, dy, dx, stream));  // an overlapping maximum's does not read x
    EXPECT_ANY_THROW(backward.launch(std::nullopt, std::nullopt, dy, dx, stream));
    EXPECT_ANY_THROW(backward.launch(std::nullopt, places, smallY, dx, stream));
    stream.synchronize();

    PoolingShape none = shape;
    none.padBefore[0] = 3;
    EXPECT_THROW(PoolingForwardKernel(none, false, 0), std::invalid_argument);
    EXPECT_THROW(PoolingBackwardKernel(none, 0), std::invalid_argument);
    // Places are kept for a maximum whose windows overlap only; bytes are not the places of a window of 256 positions.
    const Case apart = {"2x2 /2", PoolingKind::Max, 2, {8, 8}, {2, 2}, {2, 2}, {0, 0}, {0, 0}};
    EXPECT_THROW(PoolingForwardKernel(shapeOf(apart, DataType::BF16, 2, 16), true, 0), std::invalid_argument);
    const Case wide = {"16x16 /1", PoolingKind::Max, 2, {20, 20}, {16, 16}, {1, 1}, {0, 0}, {0, 0}};
    const PoolingShape wideShape = shapeOf(wide, DataType::BF16, 2, 16);
    const PoolingForwardKernel& words = forwardFor(wideShape, true);
    Tensor wideX(gpu(), TensorDescriptor(DataType::BF16, {2, 20, 20, 16})), wideY(gpu(), TensorDescriptor(DataType::BF16, {2, 5, 5, 16}));
    Tensor bytePlaces(gpu(), TensorDescriptor(DataType::UINT8, {poolingOutputElements(wideShape)}));
    Tensor wordPlaces(gpu(), TensorDescriptor(DataType::UINT32, {poolingOutputElements(wideShape)}));
    EXPECT_ANY_THROW(words.launch(wideX, wideY, bytePlaces, stream));
    EXPECT_NO_THROW(words.launch(wideX, wideY, wordPlaces, stream));
    stream.synchronize();
}

#include "Utilities/TensorOperations/DeepLearning/UpsamplingKernels.h"
#include "test/Utilities/TensorOperations/DeepLearning/UpsamplingReference.h"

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
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;
using namespace UpsamplingReference;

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

// A value as the type holds it.
float rounded(double value, DataType dtype) {
    Tensor one(cpu(), TensorDescriptor(dtype, {1}));
    writeFromFloat(one, dtype, 0, static_cast<float>(value));
    return readAsFloat(one, dtype, 0);
}

struct Case {
    std::string name;
    uint32_t rank;
    std::array<uint64_t, 3> input, output;
};

// How a case is upsampled: nearest, or linear on half-pixel centres or with corners aligned.
enum class Rule { Nearest, Linear, LinearAligned };
const char* nameOf(Rule rule) { return rule == Rule::Nearest ? "nearest" : rule == Rule::Linear ? "linear" : "linear, corners aligned"; }

UpsamplingShape shapeOf(const Case& c, DataType dtype, uint64_t batch, uint64_t channels, bool aligned = true, Rule rule = Rule::Nearest) {
    UpsamplingShape shape;
    shape.kind = rule == Rule::Nearest ? UpsamplingKind::Nearest : UpsamplingKind::Linear;
    shape.align_corners = rule == Rule::LinearAligned;
    shape.setDTypes(dtype);
    shape.batch = batch;
    shape.channels = channels;
    shape.rank = c.rank;
    shape.aligned = aligned;
    for (uint32_t a = 0; a < c.rank; ++a) {
        shape.input[a] = c.input[a];
        shape.output[a] = c.output[a];
    }
    return shape;
}

std::vector<uint64_t> dimensionsOf(const UpsamplingShape& shape, const std::array<uint64_t, 3>& extents) {
    std::vector<uint64_t> dimensions = {shape.batch};
    for (uint32_t a = 0; a < shape.rank; ++a)
        dimensions.push_back(extents[a]);
    dimensions.push_back(shape.channels);
    return dimensions;
}

// Kernels, each compiled once for the tests of this file: they are kept, for a kernel's module lives as long as it does.
const UpsamplingForwardKernel& forwardFor(const UpsamplingShape& shape) {
    static auto* const kept = new std::deque<UpsamplingForwardKernel>();  // never destroyed: CUDA is gone by then
    return kept->emplace_back(shape, 0);
}
const UpsamplingBackwardKernel& backwardFor(const UpsamplingShape& shape) {
    static auto* const kept = new std::deque<UpsamplingBackwardKernel>();
    return kept->emplace_back(shape, 0);
}

const char* nameOf(DataType dtype) { return dtype == DataType::FP32 ? "fp32" : dtype == DataType::FP16 ? "fp16" : "bf16"; }

// How many elements of `got` (of `dtype`) are not the reference's. Nearest exactly: y is a copy, and dx a sum of
// sixteenths (exact in a float), each rounded once to its type. Linear within the float arithmetic's error on the
// values summed and the type's rounding.
uint64_t differing(const Tensor& got, const std::vector<double>& want, const std::vector<double>& sizes, DataType dtype, bool linear) {
    const double rounding = dtype == DataType::FP32 ? 0.0 : dtype == DataType::FP16 ? 1.0 / 1024.0 : 1.0 / 128.0;
    uint64_t differ = 0;
    for (uint64_t i = 0; i < want.size(); ++i) {
        const double value = readAsFloat(got, dtype, i);
        if (linear)
            differ += !(std::fabs(value - want[i]) <= rounding * std::fabs(want[i]) + 2.0e-6 * (sizes[i] + 1.0e-3));
        else
            differ += value != rounded(want[i], dtype);
    }
    return differ;
}

// The forward and the backward of one shape against the reference.
void checkPasses(const std::string& name, const UpsamplingShape& shape, Stream& stream) {
    const bool linear = shape.kind == UpsamplingKind::Linear;
    SCOPED_TRACE(name + ", " + nameOf(!linear ? Rule::Nearest : shape.align_corners ? Rule::LinearAligned : Rule::Linear) + ", x " +
                 nameOf(shape.x_dtype) + ", y " + nameOf(shape.y_dtype) + ", dy " + nameOf(shape.dy_dtype) + ", dx " + nameOf(shape.dx_dtype) + ", " +
                 std::to_string(shape.channels) + " channels" + (shape.aligned ? "" : ", elements"));
    ASSERT_TRUE(upsamplingKernelsCover(shape));
    const std::vector<uint64_t> inDimensions = dimensionsOf(shape, shape.input), outDimensions = dimensionsOf(shape, shape.output);

    // Values every type holds exactly; gradients of sixteenths, of both signs.
    Tensor xHost(cpu(), TensorDescriptor(shape.x_dtype, inDimensions)), dyHost(cpu(), TensorDescriptor(shape.dy_dtype, outDimensions));
    std::vector<float> x(xHost.getTotalNumElements()), dy(dyHost.getTotalNumElements());
    ASSERT_EQ(x.size(), upsamplingInputElements(shape));
    ASSERT_EQ(dy.size(), upsamplingOutputElements(shape));
    uint32_t seed = 4321u + static_cast<uint32_t>(x.size() * 31 + dy.size());
    for (uint64_t i = 0; i < x.size(); ++i) {
        seed = seed * 1664525u + 1013904223u;
        x[i] = static_cast<float>(static_cast<int>((seed >> 8) % 128u) - 64) / 8.0f;
        writeFromFloat(xHost, shape.x_dtype, i, x[i]);
    }
    for (uint64_t i = 0; i < dy.size(); ++i) {
        seed = seed * 1664525u + 1013904223u;
        dy[i] = static_cast<float>(static_cast<int>((seed >> 8) % 128u) - 60) / 16.0f;
        writeFromFloat(dyHost, shape.dy_dtype, i, dy[i]);
    }
    const Reference reference = referenceOf(shape, x, dy);
    const Tensor xDevice = toDevice(xHost, stream), dyDevice = toDevice(dyHost, stream);

    Tensor y = filled(shape.y_dtype, outDimensions, 100.0f, stream);
    forwardFor(shape).launch(xDevice, y, stream);
    EXPECT_EQ(differing(toHost(y, stream), reference.y, reference.ySizes, shape.y_dtype, linear), 0u) << "the forward";

    Tensor dx = filled(shape.dx_dtype, inDimensions, 100.0f, stream);
    backwardFor(shape).launch(dyDevice, dx, stream);
    EXPECT_EQ(differing(toHost(dx, stream), reference.dx, reference.dxSizes, shape.dx_dtype, linear), 0u) << "the backward";
}

void checkPasses(const Case& c, DataType dtype, uint64_t batch, uint64_t channels, bool aligned, Rule rule, Stream& stream) {
    checkPasses(c.name, shapeOf(c, dtype, batch, channels, aligned, rule), stream);
}

const std::array<Rule, 3> kRules = {Rule::Nearest, Rule::Linear, Rule::LinearAligned};

const std::vector<Case>& cases() {
    static const std::vector<Case> all = {
        // Whole factors: the upsamplings of the public models (thor_upsampling_benchmark's), small.
        {"2-d 2x (U-Net, FPN, diffusion decoders)", 2, {5, 7}, {10, 14}},
        {"2-d 4x (segmentation heads)", 2, {3, 4}, {12, 16}},
        {"2-d 2x by 3x", 2, {4, 5}, {8, 15}},
        {"2-d 1x by 2x", 2, {6, 5}, {6, 10}},
        {"2-d 1x (a copy)", 2, {5, 6}, {5, 6}},
        {"2-d 8x from one pixel", 2, {1, 1}, {8, 8}},
        {"1-d 2x (vocoders)", 1, {19}, {38}},
        {"1-d 5x", 1, {7}, {35}},
        {"3-d 2x (3-d U-Net)", 3, {3, 4, 5}, {6, 8, 10}},
        {"3-d 1x2x2 (video decoders)", 3, {3, 5, 4}, {3, 10, 8}},
        {"3-d 2x1x3", 3, {2, 6, 3}, {4, 6, 9}},
        // To any size.
        {"2-d 13x13 to 25x25", 2, {13, 13}, {25, 25}},
        {"2-d 7x5 to 10x11", 2, {7, 5}, {10, 11}},
        {"2-d 5x4 to 8x12 (one axis a whole 3x)", 2, {5, 4}, {8, 12}},
        {"2-d 1x1 to 7x3", 2, {1, 1}, {7, 3}},
        {"2-d 6x1 to 9x5 (one input column)", 2, {6, 1}, {9, 5}},
        {"1-d 10 to 17", 1, {10}, {17}},
        {"1-d 3 to 100", 1, {3}, {100}},
        {"3-d 3x5x4 to 5x7x9", 3, {3, 5, 4}, {5, 7, 9}},
        {"3-d 2x3x3 to 3x3x7 (one axis kept)", 3, {2, 3, 3}, {3, 3, 7}},
        // An output shorter than its input: positions are skipped, and their gradient is 0.
        {"2-d 10x9 to 5x3 (down)", 2, {10, 9}, {5, 3}},
        {"2-d 7x7 to 5x9 (down and up)", 2, {7, 7}, {5, 9}},
        {"1-d 17 to 4 (down)", 1, {17}, {4}},
        {"1-d 9 to 1 (down to one)", 1, {9}, {1}},
        {"1-d 40 to 3 (down more than 3x)", 1, {40}, {3}},
        {"3-d 5x6x7 to 2x9x7", 3, {5, 6, 7}, {2, 9, 7}},
    };
    return all;
}

// A pass of the shape with kernels around it: m = a b, b a value a channel; the pass from m to s; z = s w + c, c a value a
// channel. The first only before a nearest backward, which alone reads each element once.
std::vector<FusableKernel> withNeighbours(const UpsamplingShape& shape, bool backward) {
    using KernelStitcher::PortAccess;
    const uint64_t read = backward ? upsamplingOutputElements(shape) : upsamplingInputElements(shape);
    const uint64_t written = backward ? upsamplingInputElements(shape) : upsamplingOutputElements(shape);
    const DataType from = backward ? shape.dy_dtype : shape.x_dtype, to = backward ? shape.dx_dtype : shape.y_dtype;
    std::vector<FusableKernel> sequence;
    if (backward && shape.kind == UpsamplingKind::Nearest) {
        KernelStitcher::KernelSource& scale = sequence.emplace_back().source;
        scale.label = "scale";
        scale.value = "{m} = {a} * {b};";
        scale.channels = shape.channels;
        scale.inputs = {{"a", "a", from, PortAccess::Elementwise, read}, {"b", "b", DataType::FP32, PortAccess::Channel, shape.channels}};
        scale.outputs = {{"m", "m", from, PortAccess::Elementwise, read}};
    }
    sequence.push_back(backward ? UpsamplingBackwardKernel::fusable(shape, "m", "s") : UpsamplingForwardKernel::fusable(shape, "m", "s"));
    KernelStitcher::KernelSource& gate = sequence.emplace_back().source;
    gate.label = "gate";
    gate.value = "{z} = {s} * {w} + {c};";
    gate.channels = shape.channels;
    gate.inputs = {{"s", "s", to, PortAccess::Elementwise, written}, {"w", "w", to, PortAccess::Elementwise, written}, {"c", "c", DataType::FP32, PortAccess::Channel, shape.channels}};
    gate.outputs = {{"z", "z", DataType::FP32, PortAccess::Elementwise, written}};
    return sequence;
}

}  // namespace

// Every pass takes a kernel that reads what it makes; one before it only where it reads each element once.
TEST(UpsamplingKernels, TheyTakeKernelsThatReadWhatTheyMake) {
    const Case c = {"13 to 25", 2, {13, 13}, {25, 25}};
    for (const Rule rule : {Rule::Nearest, Rule::Linear})
        for (const bool backward : {false, true}) {
            SCOPED_TRACE(std::string(nameOf(rule)) + (backward ? " backward" : " forward"));
            const UpsamplingShape shape = shapeOf(c, DataType::BF16, 2, 32, true, rule);
            const std::vector<FusableKernel> sequence = withNeighbours(shape, backward);
            std::vector<KernelStitcher::KernelSource> sources;
            for (const FusableKernel& kernel : sequence) sources.push_back(kernel.source);
            const bool both = rule == Rule::Nearest && backward;
            ASSERT_EQ(sources.size(), both ? 3u : 2u);
            const KernelStitcher::StitchedKernel kernel = KernelStitcher::stitch(sources, {});
            EXPECT_EQ(kernel.owner, both ? 1 : 0);
            EXPECT_EQ(kernel.elements_per_slot, 8u);
            EXPECT_EQ(kernel.source.find("@stitch"), std::string::npos);
            for (const auto& argument : kernel.arguments) {
                EXPECT_NE(argument.name, "s");  // between them: no tensor
                EXPECT_FALSE(both && argument.name == "m");
            }
            // What makes its input: a window's elements are read by several threads.
            const uint64_t read = backward ? upsamplingOutputElements(shape) : upsamplingInputElements(shape);
            KernelStitcher::KernelSource before;
            before.label = "before";
            before.value = "{m} = {a};";
            before.inputs = {{"a", "a", DataType::BF16, KernelStitcher::PortAccess::Elementwise, read}};
            before.outputs = {{"m", "m", DataType::BF16, KernelStitcher::PortAccess::Elementwise, read}};
            EXPECT_EQ(KernelStitcher::whyNotFused({before}, sources[both ? 1 : 0]).empty(), both);
            // The launch is the kernel's by itself: a thread a slot of what it writes.
            const uint64_t written = backward ? upsamplingInputElements(shape) : upsamplingOutputElements(shape);
            const FusableLaunch launch = sequence[both ? 1 : 0].launch(DirectConv1dKernel{});
            EXPECT_EQ(launch.blocks, (written / 8 + 255) / 256);
            ASSERT_EQ(launch.scalars.size(), rule == Rule::Nearest ? 11u : 26u);
            EXPECT_EQ(std::get<unsigned int>(launch.scalars[0]), 2u);   // batch
            EXPECT_EQ(std::get<unsigned int>(launch.scalars[2]), 13u);  // an input extent
            EXPECT_EQ(std::get<unsigned int>(launch.scalars[7]), 4u);   // a pixel's slots
        }
    // A thread has an element where the channels are no whole packets.
    EXPECT_EQ(UpsamplingForwardKernel::fusable(shapeOf(c, DataType::BF16, 2, 5), "x", "y").source.elements_per_slot, 1u);
}

TEST(UpsamplingKernels, AnOutputPositionRepeatsTheInputPositionItsShareHolds) {
    // 2x: each input position twice.
    for (uint64_t o = 0; o < 14; ++o)
        EXPECT_EQ(upsamplingNearestSource(o, 7, 14), o / 2);
    // 5 to 8: floor(o * 5 / 8).
    const std::array<uint64_t, 8> fiveToEight = {0, 0, 1, 1, 2, 3, 3, 4};
    for (uint64_t o = 0; o < 8; ++o)
        EXPECT_EQ(upsamplingNearestSource(o, 5, 8), fiveToEight[o]);
    // 9 to 4: positions 0, 2, 4 and 6; the others are skipped.
    const std::array<uint64_t, 4> nineToFour = {0, 2, 4, 6};
    for (uint64_t o = 0; o < 4; ++o)
        EXPECT_EQ(upsamplingNearestSource(o, 9, 4), nineToFour[o]);
    // Every size against the definition, and never past the input.
    for (uint64_t input = 1; input <= 23; ++input) {
        for (uint64_t output = 1; output <= 47; ++output) {
            for (uint64_t o = 0; o < output; ++o) {
                ASSERT_EQ(upsamplingNearestSource(o, input, output), sourceByDefinition(o, input, output)) << input << " to " << output << " at " << o;
                ASSERT_LT(upsamplingNearestSource(o, input, output), input);
            }
        }
    }
    // Extents whose product is past 32 bits.
    EXPECT_EQ(upsamplingNearestSource(2000000000u, 1500000001u, 2000000001u), 1500000000u);
    EXPECT_ANY_THROW((void)upsamplingNearestSource(4, 2, 4));  // no such output position
    EXPECT_ANY_THROW((void)upsamplingNearestSource(0, 2, 0));
}

TEST(UpsamplingKernels, ALinearOutputIsBetweenTheTwoPositionsAroundItsCoordinate) {
    const auto expectTaps = [](uint64_t o, uint64_t in, uint64_t out, bool align, uint64_t lower, uint64_t upper, double weight) {
        const UpsamplingLinearTaps taps = upsamplingLinearTaps(o, in, out, align);
        EXPECT_EQ(taps.lower, lower) << o << " of " << in << " to " << out;
        EXPECT_EQ(taps.upper, upper) << o << " of " << in << " to " << out;
        EXPECT_EQ(taps.upper_weight, weight) << o << " of " << in << " to " << out;
    };
    // 4 to 8 on half-pixel centres: coordinates -0.25 (held at 0), 0.25, 0.75, 1.25, ..., 3.25 (its next is itself).
    expectTaps(0, 4, 8, false, 0, 1, 0.0);
    expectTaps(1, 4, 8, false, 0, 1, 0.25);
    expectTaps(2, 4, 8, false, 0, 1, 0.75);
    expectTaps(3, 4, 8, false, 1, 2, 0.25);
    expectTaps(6, 4, 8, false, 2, 3, 0.75);
    expectTaps(7, 4, 8, false, 3, 3, 0.25);
    // 4 to 7 with corners aligned: coordinates o / 2.
    expectTaps(0, 4, 7, true, 0, 1, 0.0);
    expectTaps(1, 4, 7, true, 0, 1, 0.5);
    expectTaps(2, 4, 7, true, 1, 2, 0.0);
    expectTaps(5, 4, 7, true, 2, 3, 0.5);
    expectTaps(6, 4, 7, true, 3, 3, 0.0);
    // To one output: the middle on half-pixel centres, position 0 with corners aligned. From one input: itself.
    expectTaps(0, 5, 1, false, 2, 3, 0.0);
    expectTaps(0, 5, 1, true, 0, 1, 0.0);
    expectTaps(3, 1, 6, false, 0, 0, upsamplingLinearTaps(3, 1, 6, false).upper_weight);
    expectTaps(3, 1, 6, true, 0, 0, 0.0);
    // A copy.
    for (uint64_t o = 0; o < 9; ++o) {
        expectTaps(o, 9, 9, false, o, o + 1 < 9 ? o + 1 : o, 0.0);
        expectTaps(o, 9, 9, true, o, o + 1 < 9 ? o + 1 : o, 0.0);
    }
    // Every size against the definition in doubles: the same coordinate.
    for (const bool align : {false, true}) {
        for (uint64_t input = 1; input <= 19; ++input) {
            for (uint64_t output = 1; output <= 41; ++output) {
                for (uint64_t o = 0; o < output; ++o) {
                    const UpsamplingLinearTaps taps = upsamplingLinearTaps(o, input, output, align);
                    const Taps definition = tapsByDefinition(o, input, output, align);
                    ASSERT_LT(taps.upper, input);
                    ASSERT_TRUE(taps.upper == taps.lower || taps.upper == taps.lower + 1);
                    ASSERT_TRUE(taps.upper_weight >= 0.0 && taps.upper_weight < 1.0);
                    const double mine = static_cast<double>(taps.lower) + (taps.upper != taps.lower ? taps.upper_weight : 0.0);
                    const double theirs = static_cast<double>(definition.lower) + (definition.upper != definition.lower ? definition.upperWeight : 0.0);
                    ASSERT_TRUE(std::fabs(mine - theirs) <= 1.0e-9 * (1.0 + theirs)) << input << " to " << output << " at " << o << (align ? ", aligned" : "");
                }
            }
        }
    }
    EXPECT_ANY_THROW((void)upsamplingLinearTaps(4, 2, 4, false));  // no such output position
    EXPECT_ANY_THROW((void)upsamplingLinearTaps(0, 0, 4, false));
}

TEST(UpsamplingKernels, CoversTheShapesItsKernelsTake) {
    const Case twice = {"2x", 2, {8, 8}, {16, 16}};
    const UpsamplingShape shape = shapeOf(twice, DataType::BF16, 4, 32);
    EXPECT_TRUE(upsamplingKernelsCover(shape));
    EXPECT_TRUE(upsamplingIsByWholeFactors(shape));
    EXPECT_EQ(upsamplingInputElements(shape), 4u * 8 * 8 * 32);
    EXPECT_EQ(upsamplingOutputElements(shape), 4u * 16 * 16 * 32);

    for (const DataType dtype : {DataType::FP32, DataType::FP16, DataType::BF16})
        EXPECT_TRUE(upsamplingKernelsCover(shapeOf(twice, dtype, 4, 32)));
    for (const DataType dtype : {DataType::FP8_E4M3, DataType::FP64, DataType::INT32, DataType::UINT8}) {
        EXPECT_FALSE(upsamplingKernelsCover(shapeOf(twice, dtype, 4, 32)));
        for (int tensor = 0; tensor < 4; ++tensor) {
            UpsamplingShape one = shape;
            (tensor == 0 ? one.x_dtype : tensor == 1 ? one.y_dtype : tensor == 2 ? one.dy_dtype : one.dx_dtype) = dtype;
            EXPECT_FALSE(upsamplingKernelsCover(one)) << tensor;
        }
    }
    // Each tensor in its own of the types; unaligned tensors; channels that are no whole packets.
    UpsamplingShape mixed = shape;
    mixed.x_dtype = DataType::FP32;
    mixed.dy_dtype = DataType::FP16;
    EXPECT_TRUE(upsamplingKernelsCover(mixed));
    EXPECT_TRUE(upsamplingKernelsCover(shapeOf(twice, DataType::BF16, 4, 32, false)));
    EXPECT_TRUE(upsamplingKernelsCover(shapeOf(twice, DataType::FP32, 4, 3)));

    // Ranks 1 to 3; only a rank's own entries count.
    for (uint32_t rank = 1; rank <= 3; ++rank) {
        UpsamplingShape ranked = shape;
        ranked.rank = rank;
        ranked.input = {4, 4, 4};
        ranked.output = {8, 8, 8};
        EXPECT_TRUE(upsamplingKernelsCover(ranked)) << rank;
        EXPECT_EQ(upsamplingOutputElements(ranked), 4u * 32 * (rank == 1 ? 8u : rank == 2 ? 64u : 512u));
    }
    UpsamplingShape ranked = shape;
    ranked.rank = 0;
    EXPECT_FALSE(upsamplingKernelsCover(ranked));
    ranked.rank = 4;
    EXPECT_FALSE(upsamplingKernelsCover(ranked));
    UpsamplingShape beyond = shape;  // rank 2: the third entries are not its axes
    beyond.input[2] = 0;
    beyond.output[2] = 0;
    EXPECT_TRUE(upsamplingKernelsCover(beyond));

    // Any output size, shorter than its input too; whole factors where each output is a multiple of its input.
    EXPECT_TRUE(upsamplingKernelsCover(shapeOf({"13 to 25", 2, {13, 13}, {25, 25}}, DataType::BF16, 2, 16)));
    EXPECT_FALSE(upsamplingIsByWholeFactors(shapeOf({"13 to 25", 2, {13, 13}, {25, 25}}, DataType::BF16, 2, 16)));
    EXPECT_FALSE(upsamplingIsByWholeFactors(shapeOf({"one axis whole", 2, {5, 4}, {8, 12}}, DataType::BF16, 2, 16)));
    EXPECT_TRUE(upsamplingIsByWholeFactors(shapeOf({"1x by 3x", 2, {5, 4}, {5, 12}}, DataType::BF16, 2, 16)));
    EXPECT_TRUE(upsamplingKernelsCover(shapeOf({"down", 2, {10, 9}, {5, 3}}, DataType::BF16, 2, 16)));
    EXPECT_FALSE(upsamplingIsByWholeFactors(shapeOf({"down", 2, {10, 9}, {5, 3}}, DataType::BF16, 2, 16)));

    // Linear, on half-pixel centres or with corners aligned, at any size; never "by whole factors" (that is the
    // nearest form's). Corners are a linear upsampling's to align.
    for (const Rule rule : {Rule::Linear, Rule::LinearAligned}) {
        EXPECT_TRUE(upsamplingKernelsCover(shapeOf(twice, DataType::BF16, 4, 32, true, rule)));
        EXPECT_FALSE(upsamplingIsByWholeFactors(shapeOf(twice, DataType::BF16, 4, 32, true, rule)));
        EXPECT_TRUE(upsamplingKernelsCover(shapeOf({"13 to 25", 2, {13, 13}, {25, 25}}, DataType::FP32, 2, 5, true, rule)));
        EXPECT_TRUE(upsamplingKernelsCover(shapeOf({"down", 2, {10, 9}, {5, 3}}, DataType::BF16, 2, 16, true, rule)));
        EXPECT_TRUE(upsamplingKernelsCover(shapeOf({"wide", 1, {65537}, {100003}}, DataType::BF16, 1, 16, true, rule)));
    }
    UpsamplingShape alignedNearest = shape;
    alignedNearest.align_corners = true;
    EXPECT_FALSE(upsamplingKernelsCover(alignedNearest));
    // A linear upsampling's extents are less than 2^30.
    const Case long1d = {"long", 1, {uint64_t(1) << 29}, {(uint64_t(1) << 30) - 1}};
    EXPECT_TRUE(upsamplingKernelsCover(shapeOf(long1d, DataType::BF16, 1, 1, true, Rule::Linear)));
    const Case longer1d = {"longer", 1, {uint64_t(1) << 29}, {uint64_t(1) << 30}};
    EXPECT_FALSE(upsamplingKernelsCover(shapeOf(longer1d, DataType::BF16, 1, 1, true, Rule::Linear)));
    EXPECT_TRUE(upsamplingKernelsCover(shapeOf(longer1d, DataType::BF16, 1, 1, true, Rule::Nearest)));
    const Case longIn = {"long input", 1, {uint64_t(1) << 30}, {8}};
    EXPECT_FALSE(upsamplingKernelsCover(shapeOf(longIn, DataType::BF16, 1, 1, true, Rule::LinearAligned)));

    // Every extent at least 1.
    for (int which = 0; which < 6; ++which) {
        UpsamplingShape none = shape;
        if (which == 0) none.batch = 0;
        if (which == 1) none.channels = 0;
        if (which == 2) none.input[0] = 0;
        if (which == 3) none.input[1] = 0;
        if (which == 4) none.output[0] = 0;
        if (which == 5) none.output[1] = 0;
        EXPECT_FALSE(upsamplingKernelsCover(none)) << which;
        EXPECT_FALSE(upsamplingIsByWholeFactors(none)) << which;
    }

    // Fewer than 2^31 elements in each tensor: 2^30 are taken, 2^31 are not, whichever tensor has them.
    const Case big = {"big", 2, {1024, 1024}, {2048, 1024}};
    EXPECT_TRUE(upsamplingKernelsCover(shapeOf(big, DataType::BF16, 8, 64)));    // y: 2^30
    EXPECT_FALSE(upsamplingKernelsCover(shapeOf(big, DataType::BF16, 16, 64)));  // y: 2^31
    const Case bigIn = {"big input", 2, {2048, 1024}, {8, 8}};
    EXPECT_TRUE(upsamplingKernelsCover(shapeOf(bigIn, DataType::BF16, 8, 64)));
    EXPECT_FALSE(upsamplingKernelsCover(shapeOf(bigIn, DataType::BF16, 16, 64)));  // x: 2^31
    UpsamplingShape huge = shape;
    huge.rank = 3;
    huge.input = {1u << 30, 1u << 30, 1u << 30};
    huge.output = {1u << 30, 1u << 30, 1u << 30};
    EXPECT_FALSE(upsamplingKernelsCover(huge));  // a product past 64 bits
    huge.batch = uint64_t(1) << 40;
    EXPECT_FALSE(upsamplingKernelsCover(huge));
}

TEST(UpsamplingKernels, MatchTheReferenceAtEveryRankInPackets) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    // 16 channels: whole 16-byte packets in every type.
    for (const DataType dtype : {DataType::BF16, DataType::FP16, DataType::FP32}) {
        for (const Rule rule : kRules) {
            for (const Case& c : cases())
                checkPasses(c, dtype, 2, 16, true, rule, stream);
        }
    }
}

TEST(UpsamplingKernels, MatchTheReferenceAnElementAThread) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    for (const DataType dtype : {DataType::BF16, DataType::FP16, DataType::FP32}) {
        for (const Rule rule : kRules) {
            for (const Case& c : cases()) {
                // 5 channels are no whole packets; 16 are, of tensors that are not said to be aligned.
                checkPasses(c, dtype, 3, 5, true, rule, stream);
                if (c.rank == 2) checkPasses(c, dtype, 2, 16, false, rule, stream);
            }
        }
    }
}

// Every pass with its neighbours, each kernel by itself and all as one, against the definition.
TEST(UpsamplingKernels, FusedTheyAreWhatTheKernelsComputeInTurn) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    const std::vector<Case> shapes = {{"2-d 13x13 to 25x25", 2, {13, 13}, {25, 25}}, {"2-d 10x9 to 5x3 (down)", 2, {10, 9}, {5, 3}}, {"1-d 10 to 17", 1, {10}, {17}}, {"3-d 3x5x4 to 5x7x9", 3, {3, 5, 4}, {5, 7, 9}}};
    for (const DataType dtype : {DataType::BF16, DataType::FP16, DataType::FP32})
        for (const Rule rule : kRules)
            for (const Case& c : shapes)
                for (const uint64_t channels : {uint64_t{16}, uint64_t{3}})
                    for (const bool backward : {false, true}) {
                        SCOPED_TRACE(c.name + ", " + nameOf(rule) + (backward ? " backward, " : " forward, ") + nameOf(dtype) + ", " + std::to_string(channels) + " channels");
                        const UpsamplingShape shape = shapeOf(c, dtype, 2, channels, true, rule);
                        const std::vector<FusableKernel> sequence = withNeighbours(shape, backward);
                        const bool before = sequence.size() == 3;
                        const uint64_t inputs = upsamplingInputElements(shape), outputs = upsamplingOutputElements(shape);
                        const uint64_t read = backward ? outputs : inputs, written = backward ? inputs : outputs;
                        // Few bits each, so that no product and no nearest sum is rounded.
                        uint32_t seed = 2546;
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
                        if (before) {
                            const std::vector<float> a = drawn("a", dtype, read, 0.25f), b = drawn("b", DataType::FP32, channels, 0.5f);
                            for (uint64_t i = 0; i < read; ++i) made[i] = a[i] * b[i % channels];
                        }
                        const std::vector<float> w = drawn("w", dtype, written, 0.5f), offset = drawn("c", DataType::FP32, channels, 1.0f);
                        const std::vector<float> none(backward ? inputs : outputs, 0.0f);
                        const Reference reference = backward ? referenceOf(shape, none, made) : referenceOf(shape, made, none);
                        const std::vector<double>&s = backward ? reference.dx : reference.y, &sizes = backward ? reference.dxSizes : reference.ySizes;
                        tensors.emplace("s", filled(dtype, {written}, 100.0f, stream));
                        for (const KernelStitcher::Grouping grouping : {KernelStitcher::Grouping::Separate, KernelStitcher::Grouping::Fused}) {
                            const bool fused = grouping == KernelStitcher::Grouping::Fused;
                            tensors.insert_or_assign("z", filled(DataType::FP32, {written}, 100.0f, stream));
                            const StitchedKernels kernels(sequence, {}, grouping, /*at_limit=*/false, stream);
                            EXPECT_EQ(kernels.kernels().size(), fused ? 1u : sequence.size());
                            kernels.run(tensors, stream);
                            const Tensor z = toHost(tensors.at("z"), stream);
                            // Apart, s is rounded to its type.
                            const double rounding = fused || dtype == DataType::FP32 ? 0.0 : dtype == DataType::FP16 ? 1.0 / 1024.0 : 1.0 / 128.0;
                            uint64_t differ = 0;
                            for (uint64_t i = 0; i < written; ++i) {
                                const double allowed = std::fabs(w[i]) * (rounding * std::fabs(s[i]) + (rule == Rule::Nearest ? 0.0 : 4.0e-6 * (sizes[i] + 1.0)));
                                differ += !(std::fabs(z.getMemPtr<float>()[i] - (s[i] * w[i] + offset[i % channels])) <= allowed + 1.0e-6);
                            }
                            EXPECT_EQ(differ, 0u) << "of " << written << (fused ? ", fused" : ", apart");
                        }
                    }
}

TEST(UpsamplingKernels, MatchTheReferenceOnMoreSlotsThanABlock) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    const std::vector<Case> wider = {
        {"2-d 2x", 2, {17, 19}, {34, 38}},
        {"2-d 4x", 2, {9, 7}, {36, 28}},
        {"2-d 13x13 to 25x25", 2, {13, 13}, {25, 25}},
        {"2-d 31x29 to 12x40 (down and up)", 2, {31, 29}, {12, 40}},
        {"3-d 2x", 3, {5, 9, 8}, {10, 18, 16}},
        {"3-d 4x7x5 to 9x9x12", 3, {4, 7, 5}, {9, 9, 12}},
        {"1-d 2x", 1, {1001}, {2002}},
        {"1-d 700 to 1001", 1, {700}, {1001}},
    };
    for (const DataType dtype : {DataType::BF16, DataType::FP32}) {
        for (const Rule rule : kRules) {
            for (const Case& c : wider)
                checkPasses(c, dtype, 5, 48, true, rule, stream);
        }
    }
}

TEST(UpsamplingKernels, MatchTheReferenceWhereTheTensorsTypesDiffer) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    struct Types {
        DataType x, y, dy, dx;
    };
    // Of two sizes (an element a thread), and of one size (packets).
    const std::vector<Types> types = {{DataType::BF16, DataType::FP32, DataType::FP32, DataType::BF16},
                                      {DataType::FP32, DataType::BF16, DataType::BF16, DataType::FP32},
                                      {DataType::FP16, DataType::BF16, DataType::BF16, DataType::FP16},
                                      {DataType::BF16, DataType::BF16, DataType::FP16, DataType::BF16}};
    for (const Types& t : types) {
        for (const Rule rule : kRules) {
            for (const Case& c : cases()) {
                if (c.rank != 2) continue;
                UpsamplingShape shape = shapeOf(c, t.x, 2, 16, true, rule);
                shape.y_dtype = t.y;
                shape.dy_dtype = t.dy;
                shape.dx_dtype = t.dx;
                checkPasses(c.name, shape, stream);
            }
        }
    }
}

TEST(UpsamplingKernels, LinearMatchesTheReferenceWhereItsIndexProductsArePastAnInt) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    // 65537 to 100003 have no common factor: the coordinate's numerator passes 2^31, and the kernels take it in 64 bits.
    const Case wide = {"1-d 65537 to 100003", 1, {65537}, {100003}};
    for (const DataType dtype : {DataType::BF16, DataType::FP32}) {
        for (const Rule rule : {Rule::Linear, Rule::LinearAligned}) {
            checkPasses(wide, dtype, 1, 16, true, rule, stream);
            checkPasses(wide, dtype, 1, 3, true, rule, stream);
        }
    }
}

TEST(UpsamplingKernels, ALinearUpsamplingOfAConstantIsTheConstantAndItsGradientSumsToDys) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    // An output's weights sum to 1: a constant stays itself, and all of dy reaches dx.
    for (const Rule rule : {Rule::Linear, Rule::LinearAligned}) {
        const Case c = {"2-d 7x5 to 10x11", 2, {7, 5}, {10, 11}};
        const UpsamplingShape shape = shapeOf(c, DataType::FP32, 2, 16, true, rule);
        SCOPED_TRACE(nameOf(rule));
        Tensor x = filled(DataType::FP32, {2, 7, 5, 16}, 2.5f, stream), y = filled(DataType::FP32, {2, 10, 11, 16}, 100.0f, stream);
        forwardFor(shape).launch(x, y, stream);
        const Tensor yHost = toHost(y, stream);
        for (uint64_t i = 0; i < yHost.getTotalNumElements(); ++i)
            ASSERT_EQ(yHost.getMemPtr<float>()[i], 2.5f) << i;
        Tensor dy = filled(DataType::FP32, {2, 10, 11, 16}, 0.5f, stream), dx = filled(DataType::FP32, {2, 7, 5, 16}, 100.0f, stream);
        backwardFor(shape).launch(dy, dx, stream);
        const Tensor dxHost = toHost(dx, stream);
        double sum = 0.0;
        for (uint64_t i = 0; i < dxHost.getTotalNumElements(); ++i)
            sum += dxHost.getMemPtr<float>()[i];
        EXPECT_NEAR(sum, 0.5 * 2 * 10 * 11 * 16, 1.0e-2);
    }
}

TEST(UpsamplingKernels, ASkippedInputPositionsGradientIsZero) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    // 9 to 4 along one axis: outputs repeat positions 0, 2, 4 and 6.
    const Case down = {"1-d 9 to 4", 1, {9}, {4}};
    const UpsamplingShape shape = shapeOf(down, DataType::FP32, 1, 16);
    Tensor dy = filled(DataType::FP32, {1, 4, 16}, 1.5f, stream), dx = filled(DataType::FP32, {1, 9, 16}, 100.0f, stream);
    backwardFor(shape).launch(dy, dx, stream);
    const Tensor got = toHost(dx, stream);
    for (uint64_t position = 0; position < 9; ++position) {
        for (uint64_t c = 0; c < 16; ++c)
            EXPECT_EQ(got.getMemPtr<float>()[position * 16 + c], position % 2 == 0 && position < 8 ? 1.5f : 0.0f) << position;
    }
}

TEST(UpsamplingKernels, RefusesTensorsThatAreNotItsShapes) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    const Case c = {"2x", 2, {5, 6}, {10, 12}};
    const UpsamplingShape shape = shapeOf(c, DataType::BF16, 2, 16);
    const UpsamplingForwardKernel& forward = forwardFor(shape);
    const UpsamplingBackwardKernel& backward = backwardFor(shape);
    EXPECT_EQ(forward.shape(), shape);
    EXPECT_EQ(backward.shape(), shape);
    Tensor x(gpu(), TensorDescriptor(DataType::BF16, {2, 5, 6, 16})), y(gpu(), TensorDescriptor(DataType::BF16, {2, 10, 12, 16}));
    Tensor dy = y.clone(), dx = x.clone();
    Tensor smallY(gpu(), TensorDescriptor(DataType::BF16, {2, 10, 11, 16})), fp32Y(gpu(), TensorDescriptor(DataType::FP32, {2, 10, 12, 16}));
    Tensor smallX(gpu(), TensorDescriptor(DataType::BF16, {2, 5, 5, 16})), hostY(cpu(), TensorDescriptor(DataType::BF16, {2, 10, 12, 16}));

    EXPECT_NO_THROW(forward.launch(x, y, stream));
    EXPECT_ANY_THROW(forward.launch(x, smallY, stream));
    EXPECT_ANY_THROW(forward.launch(x, fp32Y, stream));
    EXPECT_ANY_THROW(forward.launch(smallX, y, stream));
    EXPECT_ANY_THROW(forward.launch(x, hostY, stream));
    EXPECT_NO_THROW(backward.launch(dy, dx, stream));
    EXPECT_ANY_THROW(backward.launch(smallY, dx, stream));
    EXPECT_ANY_THROW(backward.launch(dy, smallX, stream));
    EXPECT_ANY_THROW(backward.launch(fp32Y, dx, stream));
    stream.synchronize();

    UpsamplingShape none = shape;
    none.output[1] = 0;
    EXPECT_THROW(UpsamplingForwardKernel(none, 0), std::invalid_argument);
    EXPECT_THROW(UpsamplingBackwardKernel(none, 0), std::invalid_argument);
    none = shape;
    none.x_dtype = DataType::FP8_E4M3;
    EXPECT_THROW(UpsamplingForwardKernel(none, 0), std::invalid_argument);
    none = shape;
    none.align_corners = true;  // a nearest upsampling has no corners to align
    EXPECT_THROW(UpsamplingForwardKernel(none, 0), std::invalid_argument);
    EXPECT_THROW(UpsamplingBackwardKernel(none, 0), std::invalid_argument);

    // The linear kernels refuse the same tensors.
    const UpsamplingShape linear = shapeOf(c, DataType::BF16, 2, 16, true, Rule::Linear);
    const UpsamplingForwardKernel& linearForward = forwardFor(linear);
    const UpsamplingBackwardKernel& linearBackward = backwardFor(linear);
    EXPECT_NO_THROW(linearForward.launch(x, y, stream));
    EXPECT_ANY_THROW(linearForward.launch(x, smallY, stream));
    EXPECT_ANY_THROW(linearForward.launch(smallX, y, stream));
    EXPECT_NO_THROW(linearBackward.launch(dy, dx, stream));
    EXPECT_ANY_THROW(linearBackward.launch(smallY, dx, stream));
    EXPECT_ANY_THROW(linearBackward.launch(fp32Y, dx, stream));
    stream.synchronize();
}

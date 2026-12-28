#include "Utilities/TensorOperations/DeepLearning/UpsamplingKernels.h"

#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Expression/AnnotatedKernels.h"
#include "Utilities/Expression/DirectConvSourceText.h"
#include "Utilities/TensorOperations/DeepLearning/ChannelSlotKernels.h"
#include "Utilities/TensorOperations/DeepLearning/ChannelSlotsText.h"
#include "Utilities/TensorOperations/DeepLearning/UpsamplingKernelsText.h"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ThorImplementation {
namespace {

using ChannelSlotKernels::geometryScalars;
using ChannelSlotKernels::kIndexLimit;
using ChannelSlotKernels::pointerOf;
using ChannelSlotKernels::queue;

// UpsamplingGeometry in UpsamplingKernels.cuh, member for member. A rank's axes are the last ones.
struct Geometry {
    uint32_t batch;
    uint32_t in[3];
    uint32_t out[3];
    uint32_t slots;
    uint32_t factor[3];
};
static_assert(sizeof(Geometry) == 11 * sizeof(uint32_t));

uint64_t elementsOf(const UpsamplingShape& shape, const std::array<uint64_t, 3>& extents) {
    uint64_t elements = shape.batch * shape.channels;
    for (uint32_t a = 0; a < shape.rank && a < 3; ++a) {
        if (extents[a] != 0 && elements > std::numeric_limits<uint64_t>::max() / extents[a]) return std::numeric_limits<uint64_t>::max();
        elements *= extents[a];
    }
    return elements;
}

Geometry geometryOf(const UpsamplingShape& shape, uint32_t packet_elements) {
    Geometry g{};
    g.batch = static_cast<uint32_t>(shape.batch);
    g.slots = static_cast<uint32_t>(shape.channels / packet_elements);
    for (uint32_t a = 0; a < 3; ++a) {
        g.in[a] = g.out[a] = g.factor[a] = 1;
    }
    for (uint32_t a = 0; a < shape.rank; ++a) {
        const uint32_t to = 3 - shape.rank + a;
        g.in[to] = static_cast<uint32_t>(shape.input[a]);
        g.out[to] = static_cast<uint32_t>(shape.output[a]);
        g.factor[to] = shape.output[a] % shape.input[a] == 0 ? static_cast<uint32_t>(shape.output[a] / shape.input[a]) : 0;
    }
    return g;
}

// An axis's input coordinate of output position o in a linear upsampling, as max(0, a * o + b) / d in lowest terms.
struct LinearAxis {
    int64_t a = 0, b = 0, d = 1;
};

LinearAxis linearAxisOf(uint64_t input, uint64_t output, bool align_corners) {
    LinearAxis axis;
    if (align_corners) {
        // o * (input - 1) / (output - 1); 0 where either is 1 long.
        if (input > 1 && output > 1) {
            const uint64_t common = std::gcd(input - 1, output - 1);
            axis.a = static_cast<int64_t>((input - 1) / common);
            axis.d = static_cast<int64_t>((output - 1) / common);
        }
        return axis;
    }
    // (o + 0.5) * input / output - 0.5 = ((2 o + 1) * input - output) / (2 * output)
    const uint64_t common = std::gcd(input, output);
    const int64_t p = static_cast<int64_t>(input / common), q = static_cast<int64_t>(output / common);
    axis.a = 2 * p;
    axis.b = p - q;
    axis.d = 2 * q;
    // Lowest terms, so that D is 1 exactly where every coordinate is whole (an axis that is not upsampled).
    const int64_t shared = std::gcd(std::gcd(axis.a, std::llabs(axis.b)), axis.d);
    axis.a /= shared;
    axis.b /= shared;
    axis.d /= shared;
    return axis;
}

// The products of an axis's index arithmetic in the kernels fit an int.
bool fitsInt(const LinearAxis& axis, uint64_t input, uint64_t output) {
    const uint64_t most = static_cast<uint64_t>(axis.a) * (output + 1) + static_cast<uint64_t>(axis.d) * (input + 1) +
                          static_cast<uint64_t>(std::llabs(axis.b));
    return most < kIndexLimit;
}

// UpsamplingLinearGeometry in UpsamplingKernels.cuh, member for member.
struct LinearGeometry {
    uint32_t batch;
    uint32_t in[3];
    uint32_t out[3];
    uint32_t slots;
    int32_t a[3];
    int32_t b[3];
    int32_t d[3];
    float r[3];
    uint32_t step[3];
    uint32_t zero[3];
};
static_assert(sizeof(LinearGeometry) == 26 * sizeof(uint32_t));

LinearGeometry linearGeometryOf(const UpsamplingShape& shape, uint32_t packet_elements) {
    LinearGeometry g{};
    g.batch = static_cast<uint32_t>(shape.batch);
    g.slots = static_cast<uint32_t>(shape.channels / packet_elements);
    for (uint32_t a = 0; a < 3; ++a) {
        // An axis the rank does not have: 1 long, at coordinate 0.
        g.in[a] = g.out[a] = 1;
        g.a[a] = g.b[a] = 0;
        g.d[a] = 1;
        g.r[a] = 1.0f;
        g.step[a] = g.zero[a] = 0;
    }
    for (uint32_t a = 0; a < shape.rank; ++a) {
        const uint32_t to = 3 - shape.rank + a;
        const LinearAxis axis = linearAxisOf(shape.input[a], shape.output[a], shape.align_corners);
        g.in[to] = static_cast<uint32_t>(shape.input[a]);
        g.out[to] = static_cast<uint32_t>(shape.output[a]);
        g.a[to] = static_cast<int32_t>(axis.a);
        g.b[to] = static_cast<int32_t>(axis.b);
        g.d[to] = static_cast<int32_t>(axis.d);
        g.r[to] = 1.0f / static_cast<float>(axis.d);
        g.step[to] = static_cast<uint32_t>(axis.a % axis.d);
        // The first output position whose a * o + b is not less than 0: b is less than 0 only where a is more.
        const int64_t zero = axis.b >= 0 ? 0 : (-axis.b + axis.a - 1) / axis.a;
        g.zero[to] = static_cast<uint32_t>(std::min<int64_t>(zero, static_cast<int64_t>(shape.output[a])));
    }
    return g;
}

// The type the linear kernels take their index products in.
std::string linearIndexType(const UpsamplingShape& shape) {
    for (uint32_t a = 0; a < shape.rank; ++a) {
        if (!fitsInt(linearAxisOf(shape.input[a], shape.output[a], shape.align_corners), shape.input[a], shape.output[a])) return "long long";
    }
    return "int";
}

// A linear upsampling's extents are less than 2^30: twice one fits an int32.
constexpr uint64_t kLinearExtentLimit = uint64_t(1) << 30;

const char* const kUncovered =
    "Thor's upsampling kernels take FP32, FP16 or BF16 tensors of fewer than 2^31 elements over 1 to 3 spatial axes, every extent at least 1 "
    "(and less than 2^30 for a linear upsampling); align_corners is a linear upsampling's.";

// A pass of a shape: its kernel's name in the text and template arguments, the elements of a slot, and its tensors.
struct Pass {
    std::string kernel, label;
    std::vector<std::string> arguments;
    uint32_t packet_elements = 1;
    DataType from = DataType::FP32, to = DataType::FP32;  // x and y, or dy and dx
};

Pass passOf(const UpsamplingShape& shape, bool backward) {
    if (!upsamplingKernelsCover(shape)) throw std::invalid_argument(kUncovered);
    const bool linear = shape.kind == UpsamplingKind::Linear;
    Pass pass;
    pass.from = backward ? shape.dy_dtype : shape.x_dtype;
    pass.to = backward ? shape.dx_dtype : shape.y_dtype;
    pass.packet_elements = ChannelSlotKernels::packetElements(shape.channels, shape.aligned, {pass.from, pass.to});
    pass.kernel = std::string("upsample") + (linear ? "Linear" : "Nearest") + (backward ? "Backward" : "Forward");
    pass.label = std::string("upsample_") + (linear ? "linear" : "nearest") + (backward ? "_backward" : "_forward");
    pass.arguments = {DirectConvText::storageType(pass.from), DirectConvText::storageType(pass.to)};
    if (linear) pass.arguments.push_back(linearIndexType(shape));
    pass.arguments.push_back(std::to_string(pass.packet_elements));
    return pass;
}

DirectConv1dKernel compiledPass(const Pass& pass, int device_num) {
    return ChannelSlotKernels::compile(thor::upsampling::kHeaderSource, pass.kernel, pass.arguments, "thor_" + pass.label, {pass.from, pass.to}, 2, device_num);
}

FusableKernel fusablePass(const UpsamplingShape& shape, bool backward, const std::string& from, const std::string& to) {
    using KernelStitcher::PortAccess;
    const Pass pass = passOf(shape, backward);
    const uint64_t outputs = elementsOf(shape, shape.output), inputs = elementsOf(shape, shape.input);
    FusableKernel kernel;
    kernel.source = annotatedKernel(std::string(thor::channelslots::kHeaderSource) + thor::upsampling::kHeaderSource, pass.kernel, pass.arguments);
    KernelStitcher::KernelSource& source = kernel.source;
    source.label = pass.label;
    source.channels = shape.channels;
    source.block_threads = ChannelSlotKernels::kThreadsPerBlock;
    source.elements_per_slot = pass.packet_elements;
    // An output repeats, or is made of, inputs that others are too; but an element of dy is of the one input it repeats.
    const bool reads_once = backward && shape.kind == UpsamplingKind::Nearest;
    // None is `sensitive`: with a kernel after it, before it or both, one kernel was 1.02 to 2.13 times as fast as the kernels
    // apart in all 60 rows of thor_upsampling_benchmark's last table, at up to 77 registers (RTX 5090, patch 2546's run).
    const uint32_t alignment = pass.packet_elements > 1 ? static_cast<uint32_t>(ChannelSlotKernels::kPacketBytes) : 0;
    source.inputs = {{backward ? "dy" : "x", from, pass.from, reads_once ? PortAccess::Elementwise : PortAccess::Other, backward ? outputs : inputs, alignment}};
    source.outputs = {{backward ? "dx" : "y", to, pass.to, PortAccess::Elementwise, backward ? inputs : outputs, alignment}};
    for (const KernelStitcher::KernelParameter& parameter : source.parameters)
        for (const KernelStitcher::KernelParameter& member : parameter.members) source.scalars.push_back({member.type, member.name});

    FusableLaunch launch;
    launch.blocks = ChannelSlotKernels::ceilDiv((backward ? inputs : outputs) / pass.packet_elements, ChannelSlotKernels::kThreadsPerBlock);
    launch.scalars = shape.kind == UpsamplingKind::Linear ? geometryScalars(linearGeometryOf(shape, pass.packet_elements)) : geometryScalars(geometryOf(shape, pass.packet_elements));
    if (launch.scalars.size() != source.scalars.size()) throw std::logic_error("Upsampling: the launch has other scalars than the kernel.");
    kernel.launch = [launch = std::move(launch)](const DirectConv1dKernel&) { return launch; };
    return kernel;
}

}  // namespace

uint64_t upsamplingNearestSource(uint64_t output_position, uint64_t input_extent, uint64_t output_extent) {
    THOR_THROW_IF_FALSE(output_extent != 0 && output_position < output_extent && input_extent < kIndexLimit && output_extent < kIndexLimit);
    return output_position * input_extent / output_extent;
}

UpsamplingLinearTaps upsamplingLinearTaps(uint64_t output_position, uint64_t input_extent, uint64_t output_extent, bool align_corners) {
    THOR_THROW_IF_FALSE(input_extent != 0 && output_position < output_extent);
    THOR_THROW_IF_FALSE(input_extent < kLinearExtentLimit && output_extent < kLinearExtentLimit);
    const LinearAxis axis = linearAxisOf(input_extent, output_extent, align_corners);
    const int64_t n = std::max<int64_t>(0, axis.a * static_cast<int64_t>(output_position) + axis.b);
    UpsamplingLinearTaps taps;
    taps.lower = static_cast<uint64_t>(n / axis.d);
    taps.upper = taps.lower + 1 < input_extent ? taps.lower + 1 : taps.lower;
    taps.upper_weight = static_cast<double>(n % axis.d) / static_cast<double>(axis.d);
    return taps;
}

bool upsamplingKernelsCover(const UpsamplingShape& shape) {
    if (shape.kind != UpsamplingKind::Nearest && shape.kind != UpsamplingKind::Linear) return false;
    if (shape.align_corners && shape.kind != UpsamplingKind::Linear) return false;
    for (const DataType dtype : {shape.x_dtype, shape.y_dtype, shape.dy_dtype, shape.dx_dtype}) {
        if (!DirectConvText::isValueDType(dtype)) return false;
    }
    if (shape.rank < 1 || shape.rank > 3 || shape.batch == 0 || shape.channels == 0) return false;
    if (shape.batch >= kIndexLimit || shape.channels >= kIndexLimit) return false;
    for (uint32_t a = 0; a < shape.rank; ++a) {
        if (shape.input[a] == 0 || shape.output[a] == 0 || shape.input[a] >= kIndexLimit || shape.output[a] >= kIndexLimit) return false;
        if (shape.kind == UpsamplingKind::Linear && (shape.input[a] >= kLinearExtentLimit || shape.output[a] >= kLinearExtentLimit)) return false;
    }
    return elementsOf(shape, shape.input) < kIndexLimit && elementsOf(shape, shape.output) < kIndexLimit;
}

bool upsamplingIsByWholeFactors(const UpsamplingShape& shape) {
    if (shape.kind != UpsamplingKind::Nearest || !upsamplingKernelsCover(shape)) return false;
    for (uint32_t a = 0; a < shape.rank; ++a) {
        if (shape.output[a] % shape.input[a] != 0) return false;
    }
    return true;
}

uint64_t upsamplingInputElements(const UpsamplingShape& shape) { return elementsOf(shape, shape.input); }
uint64_t upsamplingOutputElements(const UpsamplingShape& shape) { return elementsOf(shape, shape.output); }

UpsamplingForwardKernel::UpsamplingForwardKernel(const UpsamplingShape& shape, int device_num) : shape_(shape), device_num_(device_num) {
    const Pass pass = passOf(shape, /*backward=*/false);
    packet_elements_ = pass.packet_elements;
    kernel_ = compiledPass(pass, device_num_);
}

FusableKernel UpsamplingForwardKernel::fusable(const UpsamplingShape& shape, const std::string& x, const std::string& y) { return fusablePass(shape, /*backward=*/false, x, y); }

void UpsamplingForwardKernel::launch(const Tensor& x, const Tensor& y, Stream stream) const {
    THOR_THROW_IF_FALSE(stream.isInitialized() && stream.getGpuNum() == device_num_);
    const uint64_t outputs = upsamplingOutputElements(shape_);
    const std::array<const void*, 2> pointers = {pointerOf(x, shape_.x_dtype, upsamplingInputElements(shape_), device_num_, shape_.aligned),
                                                 pointerOf(y, shape_.y_dtype, outputs, device_num_, shape_.aligned)};
    // A thread an output slot.
    if (shape_.kind == UpsamplingKind::Linear) {
        queue(kernel_, outputs / packet_elements_, pointers, linearGeometryOf(shape_, packet_elements_), device_num_, stream);
        return;
    }
    queue(kernel_, outputs / packet_elements_, pointers, geometryOf(shape_, packet_elements_), device_num_, stream);
}

UpsamplingBackwardKernel::UpsamplingBackwardKernel(const UpsamplingShape& shape, int device_num) : shape_(shape), device_num_(device_num) {
    const Pass pass = passOf(shape, /*backward=*/true);
    packet_elements_ = pass.packet_elements;
    kernel_ = compiledPass(pass, device_num_);
}

FusableKernel UpsamplingBackwardKernel::fusable(const UpsamplingShape& shape, const std::string& dy, const std::string& dx) { return fusablePass(shape, /*backward=*/true, dy, dx); }

void UpsamplingBackwardKernel::launch(const Tensor& dy, const Tensor& dx, Stream stream) const {
    THOR_THROW_IF_FALSE(stream.isInitialized() && stream.getGpuNum() == device_num_);
    const uint64_t inputs = upsamplingInputElements(shape_);
    const std::array<const void*, 2> pointers = {pointerOf(dy, shape_.dy_dtype, upsamplingOutputElements(shape_), device_num_, shape_.aligned),
                                                 pointerOf(dx, shape_.dx_dtype, inputs, device_num_, shape_.aligned)};
    // A thread an input slot.
    if (shape_.kind == UpsamplingKind::Linear) {
        queue(kernel_, inputs / packet_elements_, pointers, linearGeometryOf(shape_, packet_elements_), device_num_, stream);
        return;
    }
    queue(kernel_, inputs / packet_elements_, pointers, geometryOf(shape_, packet_elements_), device_num_, stream);
}

}  // namespace ThorImplementation

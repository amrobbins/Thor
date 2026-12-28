#include "Utilities/TensorOperations/DeepLearning/PoolingKernels.h"

#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Expression/AnnotatedKernels.h"
#include "Utilities/Expression/DirectConvSourceText.h"
#include "Utilities/TensorOperations/DeepLearning/ChannelSlotKernels.h"
#include "Utilities/TensorOperations/DeepLearning/ChannelSlotsText.h"
#include "Utilities/TensorOperations/DeepLearning/PoolingKernelsText.h"

#include <algorithm>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ThorImplementation {
namespace {

using ChannelSlotKernels::ceilDiv;
using ChannelSlotKernels::pointerOf;
using ChannelSlotKernels::queue;
// A tensor's elements, and an axis's positions with its padding and a window past them, are 31-bit in the kernels.
using ChannelSlotKernels::kIndexLimit;
// The most window positions whose places a byte holds: 255 is "none" (PoolingKernels.cuh).
constexpr uint64_t kMaxBytePlaces = 255;

// PoolingGeometry in PoolingKernels.cuh, member for member. A rank's axes are the last ones.
struct Geometry {
    uint32_t batch;
    uint32_t in[3];
    uint32_t out[3];
    uint32_t slots;
    uint32_t window[3];
    uint32_t stride[3];
    uint32_t pad[3];
};
static_assert(sizeof(Geometry) == 17 * sizeof(uint32_t));

// The shape's axes as the kernels' three, the ones a lower rank does not have 1 long with a window of 1.
struct Axes {
    std::array<uint64_t, 3> in = {1, 1, 1}, out = {1, 1, 1}, window = {1, 1, 1}, stride = {1, 1, 1}, pad = {0, 0, 0};
};
Axes axesOf(const PoolingShape& shape) {
    Axes axes;
    for (uint32_t a = 0; a < shape.rank; ++a) {
        const uint32_t to = 3 - shape.rank + a;
        axes.in[to] = shape.input[a];
        axes.out[to] = shape.output[a];
        axes.window[to] = shape.window[a];
        axes.stride[to] = shape.stride[a];
        axes.pad[to] = shape.padBefore[a];
    }
    return axes;
}

bool apart(const Axes& axes) {
    for (uint32_t a = 0; a < 3; ++a) {
        if (axes.stride[a] < axes.window[a]) return false;
    }
    return true;
}

uint64_t elementsOf(const PoolingShape& shape, const std::array<uint64_t, 3>& extents) {
    uint64_t elements = shape.batch * shape.channels;
    for (uint32_t a = 0; a < shape.rank; ++a) {
        if (extents[a] != 0 && elements > std::numeric_limits<uint64_t>::max() / extents[a]) return std::numeric_limits<uint64_t>::max();
        elements *= extents[a];
    }
    return elements;
}

// A slot's elements for a launch on tensors of these types (ChannelSlotKernels.h).
uint32_t packetElements(const PoolingShape& shape, std::initializer_list<DataType> dtypes) {
    return ChannelSlotKernels::packetElements(shape.channels, shape.aligned, dtypes);
}

}  // namespace

uint64_t poolingOutputExtent(uint64_t input, uint64_t window, uint64_t stride, uint64_t padBefore, uint64_t padAfter) {
    if (window == 0 || stride == 0 || input + padBefore + padAfter < window) return 0;
    return (input + padBefore + padAfter - window) / stride + 1;
}

bool poolingKernelsCover(const PoolingShape& shape) {
    for (const DataType dtype : {shape.x_dtype, shape.y_dtype, shape.dy_dtype, shape.dx_dtype}) {
        if (!DirectConvText::isValueDType(dtype)) return false;
    }
    if (shape.rank < 1 || shape.rank > 3 || shape.batch == 0 || shape.channels == 0) return false;
    for (uint32_t a = 0; a < shape.rank; ++a) {
        const uint64_t in = shape.input[a], out = shape.output[a], window = shape.window[a], stride = shape.stride[a], pad = shape.padBefore[a];
        if (in == 0 || out == 0 || window == 0 || stride == 0 || pad >= window) return false;
        if (in >= kIndexLimit || window >= kIndexLimit || stride >= kIndexLimit || in + pad + std::max(window, stride) >= kIndexLimit) return false;
        // The last window's first position is inside the input (the first window's is, its padding less than it).
        if (out - 1 > (in + pad - 1) / stride) return false;
    }
    if (shape.batch >= kIndexLimit || shape.channels >= kIndexLimit) return false;
    uint64_t positions = 1;
    for (uint32_t a = 0; a < shape.rank; ++a)
        positions = std::min(positions * shape.window[a], kIndexLimit);
    return positions < kIndexLimit && elementsOf(shape, shape.input) < kIndexLimit && elementsOf(shape, shape.output) < kIndexLimit;
}

DataType poolingPlacesDType(uint64_t windowPositions) { return windowPositions <= kMaxBytePlaces ? DataType::UINT8 : DataType::UINT32; }

DataType poolingPlacesDType(const PoolingShape& shape) {
    uint64_t positions = 1;
    for (uint32_t a = 0; a < shape.rank && a < 3; ++a)
        positions = std::min(positions * shape.window[a], kIndexLimit);
    return poolingPlacesDType(positions);
}

bool poolingWindowsAreApart(const PoolingShape& shape) { return poolingKernelsCover(shape) && apart(axesOf(shape)); }

bool poolingKeepsPlaces(const PoolingShape& shape) {
    return poolingKernelsCover(shape) && shape.kind == PoolingKind::Max && !apart(axesOf(shape));
}

uint64_t poolingInputElements(const PoolingShape& shape) { return elementsOf(shape, shape.input); }
uint64_t poolingOutputElements(const PoolingShape& shape) { return elementsOf(shape, shape.output); }

namespace {

Geometry geometryOf(const PoolingShape& shape, uint32_t packet_elements) {
    const Axes axes = axesOf(shape);
    Geometry g{};
    g.batch = static_cast<uint32_t>(shape.batch);
    g.slots = static_cast<uint32_t>(shape.channels / packet_elements);
    for (uint32_t a = 0; a < 3; ++a) {
        g.in[a] = static_cast<uint32_t>(axes.in[a]);
        g.out[a] = static_cast<uint32_t>(axes.out[a]);
        g.window[a] = static_cast<uint32_t>(axes.window[a]);
        g.stride[a] = static_cast<uint32_t>(axes.stride[a]);
        g.pad[a] = static_cast<uint32_t>(axes.pad[a]);
    }
    return g;
}

// A place's type in the kernels' text.
std::string placeType(const PoolingShape& shape) { return poolingPlacesDType(shape) == DataType::UINT8 ? "unsigned char" : "unsigned int"; }

const char* const kUncovered =
    "Thor's pooling kernels take FP32, FP16 or BF16 tensors of fewer than 2^31 elements over 1 to 3 spatial axes, a padding less than its "
    "window, and every window with an input position in it.";

// A pass of a shape: its kernel's name in the text and template arguments, the elements of a slot, its threads, and the types
// of its float tensors.
struct Pass {
    std::string kernel, label;
    std::vector<std::string> arguments;
    std::vector<DataType> formats;
    uint32_t tensors = 3;  // pointers it takes
    uint32_t packet_elements = 1;
    uint64_t threads = 0;
};

Pass forwardPass(const PoolingShape& shape, bool keeps_places) {
    if (!poolingKernelsCover(shape)) throw std::invalid_argument(kUncovered);
    if (keeps_places && !poolingKeepsPlaces(shape))
        throw std::invalid_argument("A pooling forward keeps places for a maximum whose windows overlap only.");
    Pass pass;
    pass.kernel = "poolForward";
    pass.label = "pool_forward";
    pass.formats = {shape.x_dtype, shape.y_dtype};
    pass.packet_elements = packetElements(shape, {shape.x_dtype, shape.y_dtype});
    pass.arguments = {DirectConvText::storageType(shape.x_dtype), DirectConvText::storageType(shape.y_dtype), placeType(shape),
                      std::to_string(pass.packet_elements), shape.kind == PoolingKind::Max ? "true" : "false", keeps_places ? "true" : "false"};
    pass.threads = poolingOutputElements(shape) / pass.packet_elements;  // one an output slot
    return pass;
}

Pass backwardPass(const PoolingShape& shape) {
    if (!poolingKernelsCover(shape)) throw std::invalid_argument(kUncovered);
    const std::string gradient = DirectConvText::storageType(shape.dy_dtype), result = DirectConvText::storageType(shape.dx_dtype);
    const bool max = shape.kind == PoolingKind::Max;
    Pass pass;
    if (poolingWindowsAreApart(shape)) {
        // An average's kernel has x's type and reads no x: the gradient's stands for it.
        const DataType read = max ? shape.x_dtype : shape.dy_dtype;
        pass.kernel = "poolBackwardTiled";
        pass.label = "pool_backward_tiled";
        pass.formats = {read, shape.dy_dtype, shape.dx_dtype};
        pass.packet_elements = packetElements(shape, {read, shape.dy_dtype, shape.dx_dtype});
        pass.arguments = {DirectConvText::storageType(read), gradient, result, std::to_string(pass.packet_elements), max ? "true" : "false"};
        // One a stride cell and slot: the cells cover the input (PoolingKernels.cuh).
        const Geometry geometry = geometryOf(shape, pass.packet_elements);
        pass.threads = static_cast<uint64_t>(geometry.batch) * geometry.slots;
        for (uint32_t a = 0; a < 3; ++a) pass.threads *= ceilDiv(static_cast<uint64_t>(geometry.in[a]) + geometry.pad[a], geometry.stride[a]);
        return pass;
    }
    pass.formats = {shape.dy_dtype, shape.dx_dtype};
    pass.packet_elements = packetElements(shape, {shape.dy_dtype, shape.dx_dtype});
    const std::string elements = std::to_string(pass.packet_elements);
    if (max) {
        pass.kernel = "poolBackwardMaxFromPlaces";
        pass.label = "pool_backward_max_from_places";
        pass.arguments = {gradient, result, placeType(shape), elements};
    } else {
        pass.kernel = "poolBackwardAverage";
        pass.label = "pool_backward_average";
        pass.arguments = {gradient, result, elements};
        pass.tensors = 2;
    }
    pass.threads = poolingInputElements(shape) / pass.packet_elements;  // one an input slot
    return pass;
}

DirectConv1dKernel compiledPass(const Pass& pass, int device_num) {
    return ChannelSlotKernels::compile(thor::pooling::kHeaderSource, pass.kernel, pass.arguments, "thor_" + pass.label, pass.formats, pass.tensors, device_num);
}

// Whether each input position is in one window, once: then a kernel that makes x can give the forward its values.
bool readsEachInputOnce(const PoolingShape& shape) {
    for (uint32_t a = 0; a < shape.rank; ++a)
        if (shape.stride[a] != shape.window[a] || shape.padBefore[a] != 0 || shape.input[a] != shape.output[a] * shape.window[a]) return false;
    return true;
}

// The pass as the kernel stitcher takes it, on the ports `inputs` and `outputs`, which are named by its parameters. A pointer
// parameter that has no port is one this form of the kernel does not use: null.
FusableKernel fusablePass(const PoolingShape& shape, const Pass& pass, std::vector<KernelStitcher::KernelPort> inputs, std::vector<KernelStitcher::KernelPort> outputs) {
    FusableKernel kernel;
    kernel.source = annotatedKernel(std::string(thor::channelslots::kHeaderSource) + thor::pooling::kHeaderSource, pass.kernel, pass.arguments);
    KernelStitcher::KernelSource& source = kernel.source;
    source.label = pass.label;
    source.channels = shape.channels;
    source.block_threads = ChannelSlotKernels::kThreadsPerBlock;
    source.elements_per_slot = pass.packet_elements;
    // None is `sensitive`: with a kernel after it, before it or both, one kernel was 1.11 to 3.35 times as fast as the kernels
    // apart in all 64 rows of thor_pooling_benchmark's last table, at up to 64 registers (RTX 5090, patch 2550's run).
    const uint32_t packet = pass.packet_elements;
    for (std::vector<KernelStitcher::KernelPort>* const ports : {&inputs, &outputs})
        for (KernelStitcher::KernelPort& port : *ports)
            port.alignment_bytes = packet > 1 ? static_cast<uint32_t>(ChannelSlotKernels::kPacketBytes) : 0;
    source.inputs = std::move(inputs);
    source.outputs = std::move(outputs);

    FusableLaunch launch;
    launch.blocks = ceilDiv(pass.threads, ChannelSlotKernels::kThreadsPerBlock);
    const auto isPort = [&](const std::string& name) {
        const auto named = [&](const KernelStitcher::KernelPort& port) { return port.name == name; };
        return std::any_of(source.inputs.begin(), source.inputs.end(), named) || std::any_of(source.outputs.begin(), source.outputs.end(), named);
    };
    for (const KernelStitcher::KernelParameter& parameter : source.parameters) {
        if (parameter.members.empty() && !isPort(parameter.name)) {
            source.scalars.push_back({parameter.type, parameter.name});
            launch.scalars.emplace_back(static_cast<const void*>(nullptr));
        }
        for (const KernelStitcher::KernelParameter& member : parameter.members) source.scalars.push_back({member.type, member.name});
    }
    for (const FusableLaunch::Scalar& scalar : ChannelSlotKernels::geometryScalars(geometryOf(shape, packet))) launch.scalars.push_back(scalar);
    if (launch.scalars.size() != source.scalars.size()) throw std::logic_error("Pooling: the launch has other scalars than the kernel.");
    kernel.launch = [launch = std::move(launch)](const DirectConv1dKernel&) { return launch; };
    return kernel;
}

}  // namespace

PoolingForwardKernel::PoolingForwardKernel(const PoolingShape& shape, bool keeps_places, int device_num)
    : shape_(shape), keeps_places_(keeps_places), device_num_(device_num) {
    const Pass pass = forwardPass(shape, keeps_places);
    packet_elements_ = pass.packet_elements;
    threads_ = pass.threads;
    kernel_ = compiledPass(pass, device_num_);
}

FusableKernel PoolingForwardKernel::fusable(const PoolingShape& shape, const std::string& x, const std::string& y, const std::optional<std::string>& places) {
    using KernelStitcher::PortAccess;
    const Pass pass = forwardPass(shape, places.has_value());
    const uint64_t outputs = poolingOutputElements(shape);
    std::vector<KernelStitcher::KernelPort> written = {{"y", y, shape.y_dtype, PortAccess::Elementwise, outputs}};
    if (places.has_value()) written.push_back({"places", places.value(), poolingPlacesDType(shape), PortAccess::Other, outputs});
    return fusablePass(shape, pass, {{"x", x, shape.x_dtype, readsEachInputOnce(shape) ? PortAccess::Elementwise : PortAccess::Other, poolingInputElements(shape)}},
                       std::move(written));
}

void PoolingForwardKernel::launch(const Tensor& x, const Tensor& y, const std::optional<Tensor>& places, Stream stream) const {
    THOR_THROW_IF_FALSE(stream.isInitialized() && stream.getGpuNum() == device_num_);
    THOR_THROW_IF_FALSE(places.has_value() == keeps_places_);
    const uint64_t outputs = poolingOutputElements(shape_);
    const std::array<const void*, 3> pointers = {
        pointerOf(x, shape_.x_dtype, poolingInputElements(shape_), device_num_, shape_.aligned),
        pointerOf(y, shape_.y_dtype, outputs, device_num_, shape_.aligned),
        places.has_value() ? pointerOf(places.value(), poolingPlacesDType(shape_), outputs, device_num_, shape_.aligned) : nullptr};
    queue(kernel_, threads_, pointers, geometryOf(shape_, packet_elements_), device_num_, stream);
}

PoolingBackwardKernel::PoolingBackwardKernel(const PoolingShape& shape, int device_num)
    : shape_(shape), device_num_(device_num), apart_(poolingWindowsAreApart(shape)) {
    const Pass pass = backwardPass(shape);
    packet_elements_ = pass.packet_elements;
    threads_ = pass.threads;
    kernel_ = compiledPass(pass, device_num_);
}

FusableKernel PoolingBackwardKernel::fusable(const PoolingShape& shape, const std::optional<std::string>& locator, const std::string& dy, const std::string& dx) {
    using KernelStitcher::PortAccess;
    const Pass pass = backwardPass(shape);
    const bool apart = poolingWindowsAreApart(shape), max = shape.kind == PoolingKind::Max;
    if (locator.has_value() != max) throw std::invalid_argument("A maximum's backward, and no average's, reads what tells where each maximum is.");
    const uint64_t inputs = poolingInputElements(shape), outputs = poolingOutputElements(shape);
    std::vector<KernelStitcher::KernelPort> read;
    if (max) read.push_back(apart ? KernelStitcher::KernelPort{"x", locator.value(), shape.x_dtype, PortAccess::Other, inputs}
                                  : KernelStitcher::KernelPort{"places", locator.value(), poolingPlacesDType(shape), PortAccess::Other, outputs});
    // Where windows do not overlap one thread reads an element of dy; else every thread whose input is in its window.
    read.push_back({"dy", dy, shape.dy_dtype, apart ? PortAccess::Elementwise : PortAccess::Other, outputs});
    return fusablePass(shape, pass, std::move(read), {{"dx", dx, shape.dx_dtype, PortAccess::Elementwise, inputs}});
}

void PoolingBackwardKernel::launch(const std::optional<Tensor>& x,
                                   const std::optional<Tensor>& places,
                                   const Tensor& dy,
                                   const Tensor& dx,
                                   Stream stream) const {
    THOR_THROW_IF_FALSE(stream.isInitialized() && stream.getGpuNum() == device_num_);
    THOR_THROW_IF_FALSE(x.has_value() == readsInput() && places.has_value() == readsPlaces());
    const Geometry geometry = geometryOf(shape_, packet_elements_);
    const uint64_t inputs = poolingInputElements(shape_), outputs = poolingOutputElements(shape_);
    const void* const gradient = pointerOf(dy, shape_.dy_dtype, outputs, device_num_, shape_.aligned);
    const void* const out = pointerOf(dx, shape_.dx_dtype, inputs, device_num_, shape_.aligned);
    if (apart_) {
        const void* const input = x.has_value() ? pointerOf(x.value(), shape_.x_dtype, inputs, device_num_, shape_.aligned) : nullptr;
        queue(kernel_, threads_, std::array<const void*, 3>{input, gradient, out}, geometry, device_num_, stream);
        return;
    }
    if (shape_.kind == PoolingKind::Max) {
        const void* const kept = pointerOf(places.value(), poolingPlacesDType(shape_), outputs, device_num_, shape_.aligned);
        queue(kernel_, threads_, std::array<const void*, 3>{kept, gradient, out}, geometry, device_num_, stream);
    } else {
        queue(kernel_, threads_, std::array<const void*, 2>{gradient, out}, geometry, device_num_, stream);
    }
}

}  // namespace ThorImplementation

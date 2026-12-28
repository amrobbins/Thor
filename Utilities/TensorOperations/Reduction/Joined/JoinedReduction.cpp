#include "Utilities/TensorOperations/Reduction/Joined/JoinedReduction.h"

#include "Utilities/Expression/AnnotatedKernels.h"
#include "Utilities/Expression/DirectConvSourceText.h"
#include "Utilities/TensorOperations/DeepLearning/ChannelSlotKernels.h"
#include "Utilities/TensorOperations/DeepLearning/ChannelSlotsText.h"
#include "Utilities/TensorOperations/Reduction/Kernels/JoinedReductionText.h"

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ThorImplementation::ReductionInternal::Joined {
namespace {

constexpr uint64_t kIndexLimit = uint64_t{1} << 32;  // of a slot of the output
constexpr uint32_t kMostStitchedSlot = 8;            // elements (KernelSource::elements_per_slot)

// JoinedReductionKernels.cuh's.
struct JoinedGeometry {
    unsigned long long outputs;
    uint32_t kept1;
    uint32_t kept2;
    uint32_t slots;
    float divisor;
    float output_scale;
};

bool isStorageDType(DataType dtype) { return DirectConvText::isValueDType(dtype) || DirectConvText::isFp8DType(dtype); }

void requireShape(const JoinedShape& shape, DataType input_dtype, DataType output_dtype) {
    if (!isStorageDType(input_dtype) || !isStorageDType(output_dtype)) throw std::invalid_argument("Joined reduction: its tensors are FP32, FP16, BF16 or FP8.");
    if (shape.factor() == 0 || shape.factor() > kMostFactor || shape.outputElements() == 0 || shape.outputElements() >= kIndexLimit) throw std::invalid_argument("Joined reduction: a shape out of range.");
}

// The kernel's template arguments.
std::vector<std::string> argumentsOf(const JoinedShape& shape, const ReductionStageSemantics& semantics, DataType input_dtype, DataType output_dtype, uint32_t slot) {
    const auto number = [](auto value) { return std::to_string(static_cast<uint32_t>(value)); };
    return {DirectConvText::storageType(input_dtype), DirectConvText::storageType(output_dtype), number(slot),
            number(shape.reduced[0]), number(shape.reduced[1]), number(shape.reduced[2]),
            number(semantics.input_transform), number(semantics.combine), number(semantics.finalize),
            number(std::min(shape.factor(), kMostAhead))};
}

JoinedGeometry geometryOf(const JoinedShape& shape, const ReductionStageSemantics& semantics, uint32_t slot, float output_scale) {
    return {shape.outputElements() / slot, static_cast<uint32_t>(shape.kept[1]), static_cast<uint32_t>(shape.kept[2]), static_cast<uint32_t>(shape.inner / slot),
            static_cast<float>(semantics.finalize_divisor), output_scale};
}

const void* pointerOf(const StridedSpan& span, const char* name, DataType dtype, uint64_t elements, uint64_t alignment, int device_num) {
    const auto refuse = [&](const std::string& why) { throw std::invalid_argument(std::string("Joined reduction: its ") + name + " " + why + "."); };
    if (!span.isInitialized() || !span.isDenseContiguous()) refuse("is not a dense tensor");
    if (span.getDataType() != dtype || span.getTotalNumElements() != elements) refuse("is of another dtype or size than the kernel's");
    if (span.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU || span.getPlacement().getDeviceNum() != device_num) refuse("is not on the kernel's GPU");
    if (span.alignmentBytes(kSlotBytes) < alignment) refuse("is less aligned than the kernel's slots");
    return span.getMemPtr<void>();
}

}  // namespace

uint32_t joinedSlotElements(uint64_t inner, DataType input_dtype, uint32_t input_alignment, DataType output_dtype, uint32_t output_alignment) {
    const uint32_t input_bytes = DirectConvText::elementBytes(input_dtype), output_bytes = DirectConvText::elementBytes(output_dtype);
    for (uint32_t slot = kSlotBytes; slot > 1; slot /= 2)
        if (inner % slot == 0 && slot * input_bytes <= std::min(kSlotBytes, input_alignment) && slot * output_bytes <= std::min(kSlotBytes, output_alignment)) return slot;
    return 1;
}

JoinedReductionKernel::JoinedReductionKernel(const JoinedShape& shape,
                                             const ReductionStageSemantics& semantics,
                                             DataType input_dtype,
                                             DataType output_dtype,
                                             int device_num,
                                             uint32_t input_alignment,
                                             uint32_t output_alignment)
    : shape_(shape), semantics_(semantics), input_dtype_(input_dtype), output_dtype_(output_dtype), device_num_(device_num) {
    requireShape(shape, input_dtype, output_dtype);
    slot_elements_ = joinedSlotElements(shape.inner, input_dtype, input_alignment, output_dtype, output_alignment);
    const std::vector<std::string> arguments = argumentsOf(shape, semantics, input_dtype, output_dtype, slot_elements_);
    kernel_ = ChannelSlotKernels::compile(thor::joinedreduction::kHeaderSource, "joinedReduction", arguments, "thor_joined_reduction", {input_dtype, output_dtype}, 1, device_num);
}

void JoinedReductionKernel::launch(const StridedSpan& input, const StridedSpan& output, float output_scale, const Stream& stream) const {
    const uint64_t input_bytes = DirectConvText::elementBytes(input_dtype_), output_bytes = DirectConvText::elementBytes(output_dtype_);
    const std::array<const void*, 2> pointers = {pointerOf(input, "input", input_dtype_, shape_.inputElements(), slot_elements_ * input_bytes, device_num_),
                                                 pointerOf(output, "output", output_dtype_, shape_.outputElements(), slot_elements_ * output_bytes, device_num_)};
    const JoinedGeometry geometry = geometryOf(shape_, semantics_, slot_elements_, output_scale);
    ChannelSlotKernels::queue(kernel_, geometry.outputs, pointers, geometry, device_num_, stream);
}

FusableKernel fusableJoinedReduction(const JoinedShape& shape,
                                     const ReductionStageSemantics& semantics,
                                     DataType input_dtype,
                                     DataType output_dtype,
                                     const std::string& input,
                                     const std::string& output,
                                     float output_scale,
                                     uint32_t input_alignment,
                                     uint32_t output_alignment) {
    requireShape(shape, input_dtype, output_dtype);
    const uint32_t slot = std::min(joinedSlotElements(shape.inner, input_dtype, input_alignment, output_dtype, output_alignment), kMostStitchedSlot);
    FusableKernel kernel;
    kernel.source = annotatedKernel(std::string(thor::channelslots::kHeaderSource) + thor::joinedreduction::kHeaderSource, "joinedReduction",
                                    argumentsOf(shape, semantics, input_dtype, output_dtype, slot));
    KernelStitcher::KernelSource& source = kernel.source;
    source.label = "joined_reduction";
    source.block_threads = ChannelSlotKernels::kThreadsPerBlock;
    source.elements_per_slot = slot;
    source.output_slot = slot;  // of a tensor with other elements, and so other channels, than the input's
    source.inputs = {{"input", input, input_dtype, KernelStitcher::PortAccess::Elementwise, shape.inputElements()}};
    source.outputs = {{"output", output, output_dtype, KernelStitcher::PortAccess::Elementwise, shape.outputElements()}};
    for (const KernelStitcher::KernelParameter& parameter : source.parameters)
        for (const KernelStitcher::KernelParameter& member : parameter.members) source.scalars.push_back({member.type, member.name});

    const JoinedGeometry geometry = geometryOf(shape, semantics, slot, output_scale);
    FusableLaunch launch;
    launch.blocks = (geometry.outputs + ChannelSlotKernels::kThreadsPerBlock - 1) / ChannelSlotKernels::kThreadsPerBlock;
    launch.scalars = {geometry.outputs, geometry.kept1, geometry.kept2, geometry.slots, geometry.divisor, geometry.output_scale};
    if (source.scalars.size() != launch.scalars.size()) throw std::logic_error("Joined reduction: the launch has other scalars than the kernel.");
    kernel.launch = [launch = std::move(launch)](const DirectConv1dKernel&) { return launch; };
    return kernel;
}

}  // namespace ThorImplementation::ReductionInternal::Joined

#include "Utilities/TensorOperations/DeepLearning/ChannelSlotKernels.h"

#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Expression/AnnotatedKernels.h"
#include "Utilities/Expression/DirectConvSourceText.h"
#include "Utilities/TensorOperations/DeepLearning/ChannelSlotsText.h"

namespace ThorImplementation::ChannelSlotKernels {

uint32_t packetElements(uint64_t channels, bool aligned, std::initializer_list<DataType> dtypes) {
    const uint64_t bytes = DirectConvText::elementBytes(*dtypes.begin());
    for (const DataType dtype : dtypes) {
        if (DirectConvText::elementBytes(dtype) != bytes) return 1;
    }
    return aligned && channels * bytes % kPacketBytes == 0 ? static_cast<uint32_t>(kPacketBytes / bytes) : 1;
}

const void* pointerOf(const Tensor& tensor, DataType dtype, uint64_t elements, int device_num, bool aligned) {
    THOR_THROW_IF_FALSE(tensor.isInitialized() && tensor.getDataType() == dtype && tensor.getTotalNumElements() >= elements);
    THOR_THROW_IF_FALSE(tensor.getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU && tensor.getPlacement().getDeviceNum() == device_num);
    THOR_THROW_IF_FALSE(!aligned || tensor.isAligned(kPacketBytes));
    return tensor.getMemPtr<void>();
}

DirectConv1dKernel compile(const char* family_text,
                           const std::string& name,
                           const std::vector<std::string>& arguments,
                           const std::string& label,
                           const std::vector<DataType>& formats,
                           uint32_t tensors,
                           int device_num) {
    const KernelStitcher::KernelSource kernel = annotatedKernel(std::string(thor::channelslots::kHeaderSource) + family_text, name, arguments);
    ScopedGpu scopedGpu(device_num);
    return compileDirectKernel(standaloneSource(kernel, label, formats), label, tensors, device_num, kThreadsPerBlock);
}

}  // namespace ThorImplementation::ChannelSlotKernels

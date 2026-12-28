#pragma once

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/Expression/DirectConv1d.h"
#include "Utilities/Expression/StitchedKernels.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string>
#include <type_traits>
#include <vector>

// What Thor's JIT kernels on a channels-last tensor's slots share on the host: the pooling kernels (PoolingKernels.h)
// and the upsampling kernels (UpsamplingKernels.h). ChannelSlots.cuh is the text they share on the device.
//
// A thread of such a kernel has one slot of each tensor of its launch: a 16-byte packet of elements where the
// launch's types are of one size, the tensors are 16-byte aligned and a pixel's channels are whole packets; else one
// element. A tensor has fewer than 2^31 elements: a slot's index is 32-bit arithmetic in the kernels.
namespace ThorImplementation::ChannelSlotKernels {

inline constexpr uint32_t kThreadsPerBlock = 256;
inline constexpr uint64_t kPacketBytes = 16;
inline constexpr uint64_t kIndexLimit = uint64_t(1) << 31;

[[nodiscard]] inline uint64_t ceilDiv(uint64_t a, uint64_t b) { return a / b + (a % b != 0); }

// A slot's elements for a launch on tensors of these types: a 16-byte packet's, or 1.
[[nodiscard]] uint32_t packetElements(uint64_t channels, bool aligned, std::initializer_list<DataType> dtypes);

// The tensor's memory, where it is of the type, of at least `elements`, on the GPU, and aligned where `aligned`; else
// it throws.
[[nodiscard]] const void* pointerOf(const Tensor& tensor, DataType dtype, uint64_t elements, int device_num, bool aligned);

// A kernel of a family's text (which follows ChannelSlots.cuh's) by its name and template arguments, compiled for the
// device with the formats it uses.
[[nodiscard]] DirectConv1dKernel compile(const char* family_text,
                                         const std::string& name,
                                         const std::vector<std::string>& arguments,
                                         const std::string& label,
                                         const std::vector<DataType>& formats,
                                         uint32_t tensors,
                                         int device_num);

// The geometry's members, in order, as the launch of a fused kernel takes them: each is 4 bytes, whatever its type.
template <typename Geometry>
[[nodiscard]] std::vector<FusableLaunch::Scalar> geometryScalars(const Geometry& geometry) {
    static_assert(sizeof(Geometry) % sizeof(uint32_t) == 0 && std::is_trivially_copyable_v<Geometry>);
    std::array<uint32_t, sizeof(Geometry) / sizeof(uint32_t)> words;
    std::memcpy(words.data(), &geometry, sizeof(Geometry));
    std::vector<FusableLaunch::Scalar> scalars;
    for (const uint32_t word : words) scalars.emplace_back(static_cast<unsigned int>(word));
    return scalars;
}

// Queues a kernel of `threads` threads on the pointers and the geometry, its parameters in that order.
template <size_t N, typename Geometry>
void queue(const DirectConv1dKernel& kernel, uint64_t threads, std::array<const void*, N> pointers, Geometry geometry, int device_num, Stream stream) {
    std::array<void*, N + 1> arguments{};
    for (size_t p = 0; p < N; ++p)
        arguments[p] = &pointers[p];
    arguments[N] = &geometry;
    ScopedGpu scopedGpu(device_num);
    CU_CHECK(cuLaunchKernel(kernel.function, static_cast<unsigned int>(ceilDiv(threads, kThreadsPerBlock)), 1, 1, kThreadsPerBlock, 1, 1, 0,
                            stream.getStream(), arguments.data(), nullptr));
}

}  // namespace ThorImplementation::ChannelSlotKernels

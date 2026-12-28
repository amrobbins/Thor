#include "Utilities/Expression/Fp16TensorStore.h"

#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/CudaHelpers.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace ThorImplementation {

Fp16TensorStoreKernel::Fp16TensorStoreKernel(const Fp16TensorStore::Spec& spec, int device_num)
    : spec_(spec),
      source_(Fp16TensorStore::emit(spec)),
      device_num_(device_num),
      kernel_(compileDirectKernel(source_.source, source_.kernel_name, 1, device_num, Fp16TensorStore::kBlockThreads)) {}

Fp16TensorStoreKernel::~Fp16TensorStoreKernel() { releaseDirectKernel(kernel_); }

uint64_t Fp16TensorStoreKernel::gridBlocks(uint64_t elements) const {
    const uint64_t packets = elements / Fp16TensorStore::kPacket;
    const uint64_t wanted = (packets + Fp16TensorStore::kBlockThreads - 1) / Fp16TensorStore::kBlockThreads;
    return std::clamp<uint64_t>(wanted, 1, std::max<uint64_t>(kernel_.resident_blocks, 1));
}

void Fp16TensorStoreKernel::run(const Tensor& z, Tensor& y, Tensor& state, Tensor& scale, Stream& stream) const {
    const uint64_t elements = z.getTotalNumElements();
    requireDirectKernelTensor(z, device_num_, spec_.input_dtype, elements, "z");
    requireDirectKernelTensor(y, device_num_, DataType::FP16, elements, "y");
    if (y.getTotalNumElements() != elements) throw std::invalid_argument("FP16 tensor store: y has z's elements.");
    requireDirectKernelTensor(state, device_num_, DataType::UINT8, stateBytes(), "the state");
    requireDirectKernelTensor(scale, device_num_, DataType::UINT32, Fp16TensorScale::kScaleElements, "the scale");
    launch(z.getMemPtr<void>(), y.getMemPtr<void>(), state.getMemPtr<void>(), scale.getMemPtr<void>(), elements, stream);
}

void Fp16TensorStoreKernel::runWithOwnScale(const Tensor& z, Tensor& y, Tensor& state, Tensor& scale, Stream& stream) const {
    run(z, y, state, scale, stream);
    run(z, y, state, scale, stream);
}

void Fp16TensorStoreKernel::launch(const void* z, void* y, void* state, void* scale, uint64_t elements, Stream& stream) const {
    if (elements == 0) return;
    const uint64_t grid = gridBlocks(elements);
    if (grid > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) throw std::invalid_argument("FP16 tensor store: too many blocks.");
    unsigned long long elements_argument = elements;
    void* arguments[5] = {&z, &y, &state, &scale, &elements_argument};
    ScopedGpu scoped(device_num_);
    CU_CHECK(cuLaunchKernel(kernel_.function, static_cast<uint32_t>(grid), 1, 1, Fp16TensorStore::kBlockThreads, 1, 1, 0, stream, arguments, nullptr));
}

void Fp16TensorStoreKernel::resetState(Tensor& state, Stream& stream) { state.memsetAsync(stream, 0); }

}  // namespace ThorImplementation

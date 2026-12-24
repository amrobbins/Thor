#include "Utilities/Expression/Fp8UnfoldStore.h"

#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/CudaHelpers.h"

#include <limits>
#include <stdexcept>

namespace ThorImplementation {

Fp8UnfoldStoreKernel::Fp8UnfoldStoreKernel(const Fp8UnfoldStore::Spec& spec, int device_num)
    : spec_(spec),
      source_(Fp8UnfoldStore::emit(spec)),
      device_num_(device_num),
      kernel_(compileDirectKernel(source_.source, source_.kernel_name, /*tensor_inputs=*/1, device_num, Fp8UnfoldStore::kBlockThreads)) {
    try {
        const uint32_t scale_inputs = (spec_.along_rows.has_value() ? 1U : 0U) + (spec_.along_columns.has_value() ? 1U : 0U);
        scales_kernel_ =
            compileDirectKernel(source_.scales_source, source_.scales_kernel_name, scale_inputs, device_num, Fp8UnfoldStore::kBlockThreads);
    } catch (...) {
        releaseDirectKernel(kernel_);
        throw;
    }
}

Fp8UnfoldStoreKernel::~Fp8UnfoldStoreKernel() {
    releaseDirectKernel(kernel_);
    releaseDirectKernel(scales_kernel_);
}

void Fp8UnfoldStoreKernel::run(const Tensor& x, const Outputs& outputs, Tensor& scratch, uint64_t images, Stream& stream, Launches launches) const {
    if (images == 0) return;
    if (images > std::numeric_limits<uint32_t>::max() / 2 || images > (1ULL << 40) / (spec_.positions() * spec_.rowsColumns()))
        throw std::invalid_argument("FP8 unfold: too many elements.");
    if ((outputs.along_rows != nullptr) != spec_.along_rows.has_value() || (outputs.along_rows_scales != nullptr) != spec_.along_rows.has_value() ||
        (outputs.along_columns != nullptr) != spec_.along_columns.has_value() ||
        (outputs.along_columns_scales != nullptr) != spec_.along_columns.has_value())
        throw std::invalid_argument("FP8 unfold: an output is given exactly where the kernel stores it.");
    requireDirectKernelTensor(x, device_num_, spec_.input_dtype, images * spec_.positions() * spec_.channels, "x");
    requireDirectKernelTensor(scratch, device_num_, DataType::UINT8, Fp8UnfoldStore::scratchBytes(spec_, images), "the scratch");
    Addresses addresses;
    addresses.x = x.getMemPtr<void>();
    addresses.scratch = scratch.getMemPtr<void>();
    if (outputs.along_rows != nullptr) {
        requireDirectKernelTensor(*outputs.along_rows, device_num_, spec_.along_rows.value(),
                                  Fp8UnfoldStore::alongRowsRows(spec_, images) * spec_.rowsColumns(), "the planes along rows");
        requireDirectKernelTensor(*outputs.along_rows_scales, device_num_, DataType::UINT8, Fp8UnfoldStore::alongRowsScaleBytes(spec_, images),
                                  "the scales along rows");
        addresses.along_rows = outputs.along_rows->getMemPtr<void>();
        addresses.along_rows_scales = outputs.along_rows_scales->getMemPtr<void>();
    }
    if (outputs.along_columns != nullptr) {
        requireDirectKernelTensor(*outputs.along_columns, device_num_, spec_.along_columns.value(),
                                  Fp8UnfoldStore::alongColumnsRows(spec_, images) * spec_.columnsColumns(), "the tensor along columns");
        requireDirectKernelTensor(*outputs.along_columns_scales, device_num_, DataType::UINT8,
                                  Fp8UnfoldStore::alongColumnsScaleBytes(spec_, images), "the scales along columns");
        addresses.along_columns = outputs.along_columns->getMemPtr<void>();
        addresses.along_columns_scales = outputs.along_columns_scales->getMemPtr<void>();
    }
    launch(addresses, images, stream, launches);
}

void Fp8UnfoldStoreKernel::launch(const Addresses& addresses, uint64_t images, Stream& stream, Launches launches) const {
    if (images == 0) return;
    if (images > std::numeric_limits<uint32_t>::max() / 2) throw std::invalid_argument("FP8 unfold: too many images.");
    // The arguments' values, and each kernel's list of them.
    const void* input = addresses.x;
    void* values[2];
    void* blocks[2];  // the scales as the first kernel leaves them: the rows' first
    void* scales[2];
    unsigned int images_argument = static_cast<unsigned int>(images);
    void* arguments[6] = {&input};
    void* scales_arguments[5];
    size_t tensors = 0;
    const auto store = [&](void* tensor, void* tensor_scales, uint64_t scratch_offset) {
        values[tensors] = tensor;
        scales[tensors] = tensor_scales;
        blocks[tensors] = static_cast<uint8_t*>(addresses.scratch) + scratch_offset;
        arguments[1 + 2 * tensors] = &values[tensors];
        arguments[2 + 2 * tensors] = &blocks[tensors];
        scales_arguments[2 * tensors] = &blocks[tensors];
        scales_arguments[1 + 2 * tensors] = &scales[tensors];
        ++tensors;
    };
    if (spec_.along_rows.has_value()) store(addresses.along_rows, addresses.along_rows_scales, 0);
    if (spec_.along_columns.has_value())
        store(addresses.along_columns, addresses.along_columns_scales, Fp8UnfoldStore::rowsScratchBytes(spec_, images));
    arguments[1 + 2 * tensors] = &images_argument;
    scales_arguments[2 * tensors] = &images_argument;

    ScopedGpu scoped(device_num_);
    const auto launchOne = [&](const DirectConv1dKernel& kernel, uint64_t grid, void** list) {
        if (grid > std::numeric_limits<int32_t>::max()) throw std::invalid_argument("FP8 unfold: too many blocks for one launch.");
        CU_CHECK(cuLaunchKernel(kernel.function, static_cast<uint32_t>(grid), 1, 1, Fp8UnfoldStore::kBlockThreads, 1, 1, 0, stream, list, nullptr));
    };
    if (launches != Launches::SCALES) launchOne(kernel_, Fp8UnfoldStore::gridBlocks(spec_, images), arguments);
    if (launches != Launches::VALUES) launchOne(scales_kernel_, Fp8UnfoldStore::scalesGridBlocks(spec_, images), scales_arguments);
}

}  // namespace ThorImplementation

#include "Utilities/Expression/Fp8BlockStore.h"

#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/Expression/DirectConvSourceText.h"

#include <limits>
#include <stdexcept>

namespace ThorImplementation {

Fp8BlockStoreKernel::Fp8BlockStoreKernel(const Fp8BlockStore::Spec& spec, int device_num)
    : spec_(spec),
      source_(Fp8BlockStore::emit(spec)),
      device_num_(device_num),
      kernel_(compileDirectKernel(source_.source,
                                  source_.kernel_name,
                                  static_cast<uint32_t>(1 + spec.epilogue.channel_operands.size() + spec.epilogue.value_operands.size()),
                                  device_num,
                                  Fp8BlockStore::kBlockThreads)) {}

Fp8BlockStoreKernel::~Fp8BlockStoreKernel() { releaseDirectKernel(kernel_); }

void Fp8BlockStoreKernel::run(const Tensor& z,
                              const std::vector<Tensor>& channel_operands,
                              const std::vector<Tensor>& value_operands,
                              const Outputs& outputs,
                              uint64_t rows,
                              Stream& stream) const {
    if (rows == 0) return;
    if (rows > (1ULL << 40) / spec_.columns) throw std::invalid_argument("FP8 block store: too many elements.");
    const uint64_t elements = rows * spec_.columns;
    if (channel_operands.size() != spec_.epilogue.channel_operands.size() || value_operands.size() != spec_.epilogue.value_operands.size())
        throw std::invalid_argument("FP8 block store: the operands are the epilogue's.");
    if ((outputs.values != nullptr) != spec_.values.has_value() || (outputs.along_rows != nullptr) != spec_.along_rows.has_value() ||
        (outputs.along_rows_scales != nullptr) != spec_.along_rows.has_value() ||
        (outputs.along_columns != nullptr) != spec_.along_columns.has_value() ||
        (outputs.along_columns_scales != nullptr) != spec_.along_columns.has_value())
        throw std::invalid_argument("FP8 block store: an output is given exactly where the kernel stores it.");

    requireDirectKernelTensor(z, device_num_, spec_.input_dtype, elements, "z");
    constexpr size_t kMaxArguments = 2 * DirectConvText::kMaxValueOperands + 16;
    void* arguments[kMaxArguments];
    const void* inputs[kMaxArguments];
    void* stores[5];
    size_t count = 0, input_count = 0, store_count = 0;
    const auto input = [&](const Tensor& tensor) {
        inputs[input_count] = tensor.getMemPtr<void>();
        arguments[count++] = &inputs[input_count++];
    };
    const auto store = [&](Tensor& tensor) {
        stores[store_count] = tensor.getMemPtr<void>();
        arguments[count++] = &stores[store_count++];
    };
    if (1 + channel_operands.size() + value_operands.size() + 6 > kMaxArguments) throw std::invalid_argument("FP8 block store: too many operands.");
    input(z);
    for (size_t i = 0; i < channel_operands.size(); ++i) {
        requireDirectKernelTensor(channel_operands[i], device_num_, spec_.epilogue.channel_operands[i], spec_.columns, "channel operand");
        input(channel_operands[i]);
    }
    for (size_t i = 0; i < value_operands.size(); ++i) {
        requireDirectKernelTensor(value_operands[i], device_num_, spec_.epilogue.value_operands[i], elements, "value operand");
        input(value_operands[i]);
    }
    if (outputs.values != nullptr) {
        requireDirectKernelTensor(*outputs.values, device_num_, spec_.values.value(), elements, "the values");
        store(*outputs.values);
    }
    if (outputs.along_rows != nullptr) {
        requireDirectKernelTensor(*outputs.along_rows, device_num_, spec_.along_rows.value(), elements, "the tensor along rows");
        requireDirectKernelTensor(*outputs.along_rows_scales, device_num_, DataType::UINT8, Fp8BlockStore::alongRowsScaleBytes(spec_, rows),
                                  "the scales along rows");
        store(*outputs.along_rows);
        store(*outputs.along_rows_scales);
    }
    if (outputs.along_columns != nullptr) {
        requireDirectKernelTensor(*outputs.along_columns, device_num_, spec_.along_columns.value(), elements, "the tensor along columns");
        requireDirectKernelTensor(*outputs.along_columns_scales, device_num_, DataType::UINT8,
                                  Fp8BlockStore::alongColumnsScaleBytes(spec_, rows), "the scales along columns");
        store(*outputs.along_columns);
        store(*outputs.along_columns_scales);
    }
    launchOn(arguments, count, rows, stream);
}

void Fp8BlockStoreKernel::launch(const Addresses& addresses, uint64_t rows, Stream& stream) const {
    if (rows == 0) return;
    if (!spec_.epilogue.channel_operands.empty() || !spec_.epilogue.value_operands.empty())
        throw std::invalid_argument("FP8 block store: a launch on addresses is of a kernel with no epilogue operands.");
    const void* z = addresses.z;
    void* stores[5];
    void* arguments[7] = {&z};
    size_t count = 1;
    const auto store = [&](void* address) {
        stores[count - 1] = address;
        arguments[count] = &stores[count - 1];
        ++count;
    };
    if (spec_.values.has_value()) store(addresses.values);
    if (spec_.along_rows.has_value()) {
        store(addresses.along_rows);
        store(addresses.along_rows_scales);
    }
    if (spec_.along_columns.has_value()) {
        store(addresses.along_columns);
        store(addresses.along_columns_scales);
    }
    launchOn(arguments, count, rows, stream);
}

void Fp8BlockStoreKernel::launchOn(void** arguments, size_t count, uint64_t rows, Stream& stream) const {
    unsigned long long rows_argument = rows;
    arguments[count] = &rows_argument;
    const uint64_t grid = Fp8BlockStore::gridBlocks(spec_, rows);
    if (grid > std::numeric_limits<int32_t>::max()) throw std::invalid_argument("FP8 block store: too many blocks for one launch.");
    ScopedGpu scoped(device_num_);
    CU_CHECK(cuLaunchKernel(kernel_.function, static_cast<uint32_t>(grid), 1, 1, Fp8BlockStore::kBlockThreads, 1, 1, 0, stream, arguments, nullptr));
}

}  // namespace ThorImplementation

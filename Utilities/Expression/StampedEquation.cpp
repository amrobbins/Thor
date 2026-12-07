#include "Utilities/Expression/StampedEquation.h"
#include "Utilities/ComputeTopology/MachineEvaluator.h"
#include "Utilities/Common/GpuMemoryDiagnostics.h"
#include "Utilities/Common/ReusableEventPool.h"
#include "Utilities/CudaDriver/CudaGraphConditional.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/Expression/BatchedMatmulPlan.h"
#include "Utilities/Expression/EquationRunner.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/MatmulScalarKernel.h"
#include "Utilities/Expression/StampedEquationInternal.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasMatrixMultiply.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/RaggedMatmulCapacityBuckets.h"
#include "Utilities/TensorOperations/Copy/StridedCopy.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"

#include <cudnn_frontend.h>

#include <algorithm>
#ifdef THOR_DEBUG
#include <atomic>
#endif
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "DeepLearning/Implementation/ThorError.h"

using namespace std;

namespace ThorImplementation {

namespace fe = cudnn_frontend;

namespace {
#ifdef THOR_DEBUG
struct AtomicExpressionPhysicalExecutionProvenanceCounters {
    std::atomic<uint64_t> forward{0};
    std::atomic<uint64_t> backward_gradient{0};
};

struct AtomicExpressionTestExecutionCounters {
    AtomicExpressionPhysicalExecutionProvenanceCounters fused_kernel;
    AtomicExpressionPhysicalExecutionProvenanceCounters reduction;
    AtomicExpressionPhysicalExecutionProvenanceCounters matmul;
    AtomicExpressionPhysicalExecutionProvenanceCounters convolution;
    AtomicExpressionPhysicalExecutionProvenanceCounters rms_norm;
    AtomicExpressionPhysicalExecutionProvenanceCounters softmax;
};

AtomicExpressionTestExecutionCounters& expressionExecutionCountersStorage() {
    static AtomicExpressionTestExecutionCounters counters;
    return counters;
}

AtomicExpressionPhysicalExecutionProvenanceCounters& countersForKind(
    AtomicExpressionTestExecutionCounters& counters,
    detail::ExpressionPhysicalExecutionKind kind) {
    switch (kind) {
        case detail::ExpressionPhysicalExecutionKind::FusedKernel:
            return counters.fused_kernel;
        case detail::ExpressionPhysicalExecutionKind::Reduction:
            return counters.reduction;
        case detail::ExpressionPhysicalExecutionKind::Matmul:
            return counters.matmul;
        case detail::ExpressionPhysicalExecutionKind::Convolution:
            return counters.convolution;
        case detail::ExpressionPhysicalExecutionKind::RmsNorm:
            return counters.rms_norm;
        case detail::ExpressionPhysicalExecutionKind::Softmax:
            return counters.softmax;
    }
    throw std::runtime_error("Unknown Expression physical execution counter kind.");
}

void resetAtomicProvenanceCounters(AtomicExpressionPhysicalExecutionProvenanceCounters& counters) {
    counters.forward.store(0, std::memory_order_relaxed);
    counters.backward_gradient.store(0, std::memory_order_relaxed);
}

ExpressionPhysicalExecutionProvenanceCounters snapshotAtomicProvenanceCounters(
    const AtomicExpressionPhysicalExecutionProvenanceCounters& counters) {
    return ExpressionPhysicalExecutionProvenanceCounters{
        .forward = counters.forward.load(std::memory_order_relaxed),
        .backward_gradient = counters.backward_gradient.load(std::memory_order_relaxed),
    };
}
#endif

}  // namespace

#ifdef THOR_DEBUG
void resetExpressionTestExecutionCounters() {
    AtomicExpressionTestExecutionCounters& counters = expressionExecutionCountersStorage();
    resetAtomicProvenanceCounters(counters.fused_kernel);
    resetAtomicProvenanceCounters(counters.reduction);
    resetAtomicProvenanceCounters(counters.matmul);
    resetAtomicProvenanceCounters(counters.convolution);
    resetAtomicProvenanceCounters(counters.rms_norm);
    resetAtomicProvenanceCounters(counters.softmax);
}

ExpressionTestExecutionCounters expressionTestExecutionCounters() {
    const AtomicExpressionTestExecutionCounters& counters = expressionExecutionCountersStorage();
    return ExpressionTestExecutionCounters{
        .fused_kernel = snapshotAtomicProvenanceCounters(counters.fused_kernel),
        .reduction = snapshotAtomicProvenanceCounters(counters.reduction),
        .matmul = snapshotAtomicProvenanceCounters(counters.matmul),
        .convolution = snapshotAtomicProvenanceCounters(counters.convolution),
        .rms_norm = snapshotAtomicProvenanceCounters(counters.rms_norm),
        .softmax = snapshotAtomicProvenanceCounters(counters.softmax),
    };
}

void detail::recordExpressionPhysicalExecutionForTests(ExpressionPhysicalExecutionKind kind,
                                                       ExpressionExecutionProvenance provenance) {
    AtomicExpressionPhysicalExecutionProvenanceCounters& counters =
        countersForKind(expressionExecutionCountersStorage(), kind);
    switch (provenance) {
        case ExpressionExecutionProvenance::Forward:
            counters.forward.fetch_add(1, std::memory_order_relaxed);
            return;
        case ExpressionExecutionProvenance::BackwardGradient:
            counters.backward_gradient.fetch_add(1, std::memory_order_relaxed);
            return;
    }
    throw std::runtime_error("Unknown Expression execution provenance.");
}
#endif

bool tensorMatches(const Tensor& lhs, const Tensor& rhs) {
    return lhs.isInitialized() && rhs.isInitialized() && lhs == rhs && lhs.getDimensions() == rhs.getDimensions() &&
           lhs.getDataType() == rhs.getDataType() && lhs.getPlacement() == rhs.getPlacement();
}

uint64_t raggedFlopCheckedMul(uint64_t lhs, uint64_t rhs, const char* where) {
    if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs) {
        throw std::runtime_error(std::string("FLOP count overflow in ") + where + ".");
    }
    return lhs * rhs;
}

uint64_t raggedFlopCheckedAdd(uint64_t lhs, uint64_t rhs, const char* where) {
    if (rhs > std::numeric_limits<uint64_t>::max() - lhs) {
        throw std::runtime_error(std::string("FLOP count overflow in ") + where + ".");
    }
    return lhs + rhs;
}

std::optional<uint64_t> runtimeRaggedActiveValueCount(const Tensor& carrier,
                                                       uint64_t batch_size,
                                                       uint64_t max_active_values,
                                                       uint64_t valid_example_count) noexcept {
    try {
        if (batch_size == 0 || max_active_values == 0 || !RowPartitionRuntime::hasPublishedHostState(carrier)) {
            return std::nullopt;
        }
        const uint64_t valid_rows = valid_example_count == 0 ? batch_size : valid_example_count;
        if (valid_rows > batch_size) {
            return std::nullopt;
        }

        // The host publication is already authoritative and validated when it
        // is installed.  Read the cached scalar for a complete batch or the one
        // requested prefix boundary directly from the carrier.  Do not rebuild
        // RowPartitionRuntime here: that would copy/validate the whole offsets
        // vector on every telemetry query and turn accounting into O(batch).
        const std::optional<uint64_t> active_values =
            valid_rows == batch_size
                ? RowPartitionRuntime::getPublishedHostActiveValueCountIfAvailable(carrier)
                : RowPartitionRuntime::getPublishedHostOffsetIfAvailable(carrier, valid_rows);
        if (!active_values.has_value() || active_values.value() > max_active_values) {
            return std::nullopt;
        }
        return active_values;
    } catch (...) {
        // Logical-work accounting is best-effort telemetry and must never make
        // an otherwise valid submitted batch fail.
        return std::nullopt;
    }
}

std::optional<uint64_t> runtimePackedLogicalNumel(const Tensor& offsets,
                                                   uint64_t batch_size,
                                                   uint64_t packed_row_capacity,
                                                   const Tensor& values,
                                                   const char* where,
                                                   uint64_t valid_example_count) {
    if (batch_size == 0 || packed_row_capacity == 0 || values.getTotalNumElements() % packed_row_capacity != 0) {
        return std::nullopt;
    }
    const std::optional<uint64_t> active_rows =
        runtimeRaggedActiveValueCount(offsets, batch_size, packed_row_capacity, valid_example_count);
    if (!active_rows.has_value()) {
        return std::nullopt;
    }
    const uint64_t elements_per_packed_row = values.getTotalNumElements() / packed_row_capacity;
    return raggedFlopCheckedMul(active_rows.value(), elements_per_packed_row, where);
}

uint64_t logicalTensorBytesForElements(uint64_t elements, DataType dtype, const char* where) {
    const float element_size = TensorDescriptor::getElementSizeInBytes(dtype);
    const uint64_t whole_element_size = static_cast<uint64_t>(element_size);
    if (whole_element_size == 0 || static_cast<float>(whole_element_size) != element_size) {
        throw std::runtime_error(std::string(where) + " requires a whole-byte logical tensor dtype.");
    }
    return raggedFlopCheckedMul(elements, whole_element_size, where);
}

uint64_t logicalTensorBytesForActiveElements(uint64_t active_elements, const Tensor& tensor, const char* where) {
    return logicalTensorBytesForElements(active_elements, tensor.getDataType(), where);
}

StampedCudaKernel::StampedCudaKernel(std::shared_ptr<CompiledCudaKernel> compiled,
                                     std::vector<Tensor> inputs,
                                     std::vector<TensorScalarBinding> tensor_runtime_scalars,
                                     std::vector<Tensor> outputs,
                                     std::vector<StampedCudaKernelParam> params,
                                     CudaKernelLaunchConfig launch_config,
                                     const Stream& stream)
    : compiled(std::move(compiled)),
      inputs(std::move(inputs)),
      tensor_runtime_scalars(std::move(tensor_runtime_scalars)),
      outputs(std::move(outputs)),
      params(std::move(params)),
      launch_config(launch_config),
      stream(stream) {
    if (!this->compiled) {
        throw std::runtime_error("StampedCudaKernel requires a compiled CUDA kernel.");
    }
    if (this->compiled->kernel == nullptr) {
        throw std::runtime_error("StampedCudaKernel compiled kernel handle is null.");
    }
    if (this->outputs.empty()) {
        throw std::runtime_error("StampedCudaKernel requires at least one output tensor.");
    }
    for (const Tensor& input : this->inputs) {
        if (!input.isInitialized()) {
            throw std::runtime_error("StampedCudaKernel input tensor is not initialized.");
        }
        if (input.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
            throw std::runtime_error("StampedCudaKernel input tensor is not on GPU.");
        }
        if (input.getPlacement().getDeviceNum() != this->compiled->device_num) {
            throw std::runtime_error("StampedCudaKernel input tensor GPU does not match compiled kernel GPU.");
        }
    }
    for (const TensorScalarBinding& binding : this->tensor_runtime_scalars) {
        if (!binding.buffer.isInitialized()) {
            throw std::runtime_error("StampedCudaKernel tensor runtime scalar buffer is not initialized.");
        }
        if (binding.buffer.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
            throw std::runtime_error("StampedCudaKernel tensor runtime scalar buffer is not on GPU.");
        }
        if (binding.buffer.getPlacement().getDeviceNum() != this->compiled->device_num) {
            throw std::runtime_error("StampedCudaKernel tensor runtime scalar GPU does not match compiled kernel GPU.");
        }
    }
    for (const Tensor& output : this->outputs) {
        if (!output.isInitialized()) {
            throw std::runtime_error("StampedCudaKernel output tensor is not initialized.");
        }
        if (output.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
            throw std::runtime_error("StampedCudaKernel output tensor is not on GPU.");
        }
        if (output.getPlacement().getDeviceNum() != this->compiled->device_num) {
            throw std::runtime_error("StampedCudaKernel output tensor GPU does not match compiled kernel GPU.");
        }
    }
    if (this->stream.getGpuNum() != this->compiled->device_num) {
        throw std::runtime_error("StampedCudaKernel stream GPU does not match compiled kernel GPU.");
    }
}

uint32_t StampedCudaKernel::gpuNum() const {
    if (!compiled) {
        throw std::runtime_error("StampedCudaKernel::gpuNum called with no compiled kernel.");
    }
    return static_cast<uint32_t>(compiled->device_num);
}

Tensor StampedCudaKernel::getOutputTensor() const {
    if (outputs.size() != 1) {
        throw std::runtime_error("StampedCudaKernel::getOutputTensor called for a multi-output kernel.");
    }
    return outputs.front();
}

void StampedCudaKernel::run() { runOn(stream); }

void StampedCudaKernel::run(const std::unordered_map<std::string, float>& runtime_scalars) { runOn(stream, runtime_scalars); }

void StampedCudaKernel::runOn(Stream& run_stream) const { runOn(run_stream, {}); }

void StampedCudaKernel::runOn(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const {
    if (!compiled || compiled->kernel == nullptr) {
        throw std::runtime_error("StampedCudaKernel::runOn called with no compiled kernel.");
    }
    if (run_stream.getGpuNum() != compiled->device_num) {
        throw std::runtime_error("StampedCudaKernel::runOn stream GPU does not match compiled kernel GPU.");
    }
    if (launch_config.grid.x == 0 || launch_config.grid.y == 0 || launch_config.grid.z == 0 || launch_config.block.x == 0 ||
        launch_config.block.y == 0 || launch_config.block.z == 0) {
        throw std::runtime_error("StampedCudaKernel launch grid/block dimensions must be non-zero.");
    }

    ScopedGpu scoped_gpu(compiled->device_num);

    if (runtime_scalars.empty() && requiresRuntimeScalars()) {
        throw std::runtime_error("StampedCudaKernel::runOn requires runtime scalar values. Call run(runtime_scalars).");
    }

    std::unordered_set<std::string> consumed_runtime_scalar_names;
    consumed_runtime_scalar_names.reserve(runtime_scalars.size());

    std::vector<void*> pointer_values;
    pointer_values.reserve(params.size());
    std::vector<float> runtime_scalar_values;
    runtime_scalar_values.reserve(params.size());
    std::vector<void*> kernel_args;
    kernel_args.reserve(params.size());

    for (const StampedCudaKernelParam& param : params) {
        switch (param.kind) {
            case StampedCudaKernelParam::Kind::TensorInput: {
                if (param.tensor_index >= inputs.size()) {
                    throw std::runtime_error("StampedCudaKernel tensor input parameter index out of range: " + param.name);
                }
                void* ptr = const_cast<void*>(static_cast<const void*>(inputs[param.tensor_index].getMemPtr<void>()));
                pointer_values.push_back(ptr);
                kernel_args.push_back(&pointer_values.back());
                break;
            }
            case StampedCudaKernelParam::Kind::TensorRuntimeScalar: {
                if (param.tensor_index >= tensor_runtime_scalars.size()) {
                    throw std::runtime_error("StampedCudaKernel tensor runtime scalar parameter index out of range: " + param.name);
                }
                const TensorScalarBinding& binding = tensor_runtime_scalars[param.tensor_index];
                auto* base = static_cast<const uint8_t*>(binding.buffer.getMemPtr());
                void* ptr = (void*)(base + binding.byteOffset);
                pointer_values.push_back(ptr);
                kernel_args.push_back(&pointer_values.back());
                break;
            }
            case StampedCudaKernelParam::Kind::HostRuntimeScalar: {
                auto it = runtime_scalars.find(param.name);
                if (it == runtime_scalars.end()) {
                    throw std::runtime_error("Missing value for runtime scalar: " + param.name +
                                             "  - if it was meant to be constant, use a constant scalar instead.");
                }
                runtime_scalar_values.push_back(it->second);
                kernel_args.push_back(&runtime_scalar_values.back());
                consumed_runtime_scalar_names.insert(param.name);
                break;
            }
            case StampedCudaKernelParam::Kind::TensorOutput: {
                if (param.tensor_index >= outputs.size()) {
                    throw std::runtime_error("StampedCudaKernel tensor output parameter index out of range: " + param.name);
                }
                void* ptr = (void*)outputs[param.tensor_index].getMemPtr<void>();
                pointer_values.push_back(ptr);
                kernel_args.push_back(&pointer_values.back());
                break;
            }
            case StampedCudaKernelParam::Kind::Scalar: {
                std::visit([&](const auto& value) { kernel_args.push_back(const_cast<void*>(static_cast<const void*>(&value))); },
                           param.scalar_value);
                break;
            }
            default:
                throw std::runtime_error("StampedCudaKernel encountered unknown parameter kind.");
        }
    }

    for (const auto& [name, _] : runtime_scalars) {
        if (!consumed_runtime_scalar_names.contains(name)) {
            throw std::runtime_error("Unexpected runtime scalar override for stamped CUDA kernel: " + name);
        }
    }

    CU_CHECK(cuLaunchKernel(compiled->kernel,
                            launch_config.grid.x,
                            launch_config.grid.y,
                            launch_config.grid.z,
                            launch_config.block.x,
                            launch_config.block.y,
                            launch_config.block.z,
                            launch_config.dynamic_shared_bytes,
                            reinterpret_cast<CUstream>(run_stream.getStream()),
                            kernel_args.data(),
                            nullptr));
}

bool StampedCudaKernel::requiresRuntimeScalars() const {
    for (const StampedCudaKernelParam& param : params) {
        if (param.kind == StampedCudaKernelParam::Kind::HostRuntimeScalar) {
            return true;
        }
    }
    return false;
}

std::unordered_set<std::string> StampedCudaKernel::runtimeScalarNames() const {
    std::unordered_set<std::string> names;
    for (const StampedCudaKernelParam& param : params) {
        if (param.kind == StampedCudaKernelParam::Kind::HostRuntimeScalar) {
            names.insert(param.name);
        }
    }
    return names;
}

void StampedEquation::run() { runOn(stream); }

void StampedEquation::runOn(Stream& run_stream) const {
    if (!compiledEquation) {
        throw std::runtime_error("StampedEquation::runOn called with null compiled equation.");
    }

    if (outputs.empty()) {
        throw std::runtime_error("StampedEquation::runOn called with no output tensors.");
    }

    for (size_t i = 0; i < compiledEquation->input_kinds.size(); ++i) {
        if (compiledEquation->input_kinds[i] == NamedInput::Kind::RuntimeScalarFp32) {
            throw std::runtime_error("StampedEquation::runOn requires runtime scalar values. Call run(runtime_scalars).");
        }
    }

    EquationRunner::run(compiledEquation, inputs, outputs, run_stream);
}

void StampedEquation::run(const std::unordered_map<std::string, float>& runtime_scalars) { runOn(stream, runtime_scalars); }

void StampedEquation::runOn(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const {
    if (!compiledEquation) {
        throw std::runtime_error("StampedEquation::runOn called with null compiled equation.");
    }

    if (outputs.empty()) {
        throw std::runtime_error("StampedEquation::runOn called with no output tensors.");
    }

    if (runtime_scalars.empty()) {
        runOn(run_stream);
        return;
    }

    // The runtime-scalar slots' values, in slot order, handed to the runner beside the stamp's inputs (which are not
    // copied). Per-thread scratch: no allocation once warm; the runner copies the values before it returns.
    thread_local std::vector<float> runtime_scalar_values;
    runtime_scalar_values.clear();
    size_t distinct_names = 0;
    for (size_t i = 0; i < inputNames.size(); ++i) {
        if (compiledEquation->input_kinds[i] != NamedInput::Kind::RuntimeScalarFp32) {
            continue;
        }

        const std::string& name = inputNames[i];
        auto it = runtime_scalars.find(name);
        if (it == runtime_scalars.end()) {
            throw std::runtime_error("Missing value for runtime scalar: " + name +
                                     "  - if it was meant to be constant, use a constant scalar instead.");
        }
        runtime_scalar_values.push_back(it->second);

        // A name may feed more than one slot: count it once.
        bool earlier = false;
        for (size_t j = 0; j < i && !earlier; ++j) {
            earlier = compiledEquation->input_kinds[j] == NamedInput::Kind::RuntimeScalarFp32 && inputNames[j] == name;
        }
        distinct_names += earlier ? 0 : 1;
    }

    // Every name given was found among the slots, so the counts differ only if some name given feeds no slot.
    if (distinct_names != runtime_scalars.size()) {
        for (const auto& [name, _] : runtime_scalars) {
            bool consumed = false;
            for (size_t i = 0; i < inputNames.size() && !consumed; ++i) {
                consumed = compiledEquation->input_kinds[i] == NamedInput::Kind::RuntimeScalarFp32 && inputNames[i] == name;
            }
            if (!consumed) {
                throw std::runtime_error("Unexpected runtime scalar override for stamped equation: " + name);
            }
        }
    }

    EquationRunner::run(compiledEquation, inputs, outputs, run_stream, runtime_scalar_values);
}

bool StampedEquation::takesExactlyRuntimeScalars(const std::unordered_map<std::string, float>& runtime_scalars) const {
    size_t distinct_names = 0;
    for (size_t i = 0; i < inputNames.size(); ++i) {
        if (compiledEquation->input_kinds[i] != NamedInput::Kind::RuntimeScalarFp32) {
            continue;
        }
        const std::string& name = inputNames[i];
        if (!runtime_scalars.contains(name)) {
            return false;
        }
        bool earlier = false;
        for (size_t j = 0; j < i && !earlier; ++j) {
            earlier = compiledEquation->input_kinds[j] == NamedInput::Kind::RuntimeScalarFp32 && inputNames[j] == name;
        }
        distinct_names += earlier ? 0 : 1;
    }
    return distinct_names == runtime_scalars.size();
}

std::optional<uint64_t> RuntimeRaggedFusedFlopAccounting::runtimeLogicalFlopCount(
    uint64_t valid_example_count) const noexcept {
    try {
        const std::optional<uint64_t> active_values =
            runtimeRaggedActiveValueCount(row_partition_offsets, batch_size, max_active_values, valid_example_count);
        if (!active_values.has_value()) {
            return std::nullopt;
        }
        if (active_values.value() == 0) {
            return 0;
        }
        return raggedFlopCheckedAdd(
            raggedFlopCheckedMul(active_values.value(), flops_per_active_value, "RuntimeRaggedFusedFlopAccounting"),
            fixed_flops_when_nonempty,
            "RuntimeRaggedFusedFlopAccounting");
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<uint64_t> RuntimeRaggedFusedByteAccounting::runtimeLogicalByteCount(
    uint64_t valid_example_count) const noexcept {
    try {
        const std::optional<uint64_t> active_values =
            runtimeRaggedActiveValueCount(row_partition_offsets, batch_size, max_active_values, valid_example_count);
        if (!active_values.has_value()) {
            return std::nullopt;
        }
        if (active_values.value() == 0) {
            return 0;
        }
        return raggedFlopCheckedAdd(
            raggedFlopCheckedMul(active_values.value(), bytes_per_active_value, "RuntimeRaggedFusedByteAccounting"),
            fixed_bytes_when_nonempty,
            "RuntimeRaggedFusedByteAccounting");
    } catch (...) {
        return std::nullopt;
    }
}

StampedDenseCopy::StampedDenseCopy(const StridedSpan& source, const Tensor& destination, const Stream& stream)
    : source(source), destination(destination), stream(stream) {
    if (!destination.isInitialized() || !destination.isDenseContiguous() || destination.getDescriptor() != source.getDescriptor() ||
        destination.getPlacement() != source.getPlacement()) {
        throw std::invalid_argument("StampedDenseCopy requires a dense destination of the source span's dtype, shape and placement.");
    }
    plan = planCopyToDense(source, destination);
}

void StampedDenseCopy::runOn(Stream& run_stream) const { launchCopyToDense(plan, source, destination, run_stream); }

StampedSanitizePackedTail::StampedSanitizePackedTail(const Tensor& tensor,
                                                     const Tensor& row_partition_offsets,
                                                     uint64_t ragged_batch_size,
                                                     uint64_t packed_row_capacity,
                                                     const Stream& stream)
    : tensor(tensor),
      row_partition_offsets(row_partition_offsets),
      ragged_batch_size(ragged_batch_size),
      packed_row_capacity(packed_row_capacity),
      elements_per_packed_row(packed_row_capacity == 0 ? 0 : tensor.getTotalNumElements() / packed_row_capacity),
      capacity_buckets(packed_row_capacity == 0 ? std::vector<uint64_t>{}
                                                : makeRaggedMatmulCapacityBuckets(packed_row_capacity)),
      stream(stream) {
    if (packed_row_capacity == 0 || ragged_batch_size == 0) {
        throw std::invalid_argument("SANITIZE_PACKED_TAIL requires non-zero packed-row capacity and ragged batch size.");
    }
    if (tensor.getTotalNumElements() == 0 || tensor.getTotalNumElements() % packed_row_capacity != 0 ||
        elements_per_packed_row == 0 || !tensor.isDenseContiguous()) {
        throw std::runtime_error(
            "SANITIZE_PACKED_TAIL requires dense contiguous storage whose element count is divisible by packed-row capacity.");
    }
    if (tensor.getPlacement() != row_partition_offsets.getPlacement()) {
        throw std::runtime_error("SANITIZE_PACKED_TAIL tensor and row-partition offsets must share placement.");
    }
}

void StampedSanitizePackedTail::runOn(Stream& run_stream) const {
    RowPartitionRuntime row_partition = RowPartitionRuntime::fromHostStateCarrier(
        row_partition_offsets, ragged_batch_size, packed_row_capacity);
    const uint64_t active_rows = row_partition.requireHostActiveValueCount();
    const uint64_t selected_rows =
        active_rows == 0 ? capacity_buckets.front() : chooseRaggedMatmulCapacityBucket(active_rows, capacity_buckets);
    if (selected_rows < active_rows || selected_rows > packed_row_capacity) {
        throw std::runtime_error("SANITIZE_PACKED_TAIL selected an invalid physical row extent.");
    }
    if (active_rows == selected_rows) {
        return;
    }

    const uint64_t active_elements = active_rows * elements_per_packed_row;
    const uint64_t sanitize_elements = (selected_rows - active_rows) * elements_per_packed_row;
    Tensor target = tensor;
    target.memsetElementsAsync(run_stream, 0, active_elements, sanitize_elements);
}

static uint64_t conditionalPredicateNumel(const Tensor& predicate) {
    uint64_t numel = 1;
    for (uint64_t d : predicate.getDimensions()) {
        numel *= d;
    }
    return numel;
}

static void validateConditionalPredicateTensor(const Tensor& predicate) {
    if (!predicate.isInitialized()) {
        throw std::runtime_error("Graph-level conditional predicate output tensor is not initialized.");
    }
    if (predicate.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
        throw std::runtime_error("Graph-level conditional predicate output must live on GPU.");
    }
    if (predicate.getDataType() != DataType::BOOLEAN) {
        throw std::runtime_error("Graph-level conditional predicate output must have BOOLEAN dtype.");
    }
    if (conditionalPredicateNumel(predicate) != 1) {
        throw std::runtime_error("Graph-level conditional predicate output must contain exactly one element.");
    }
}

static std::vector<cudaGraphNode_t> graphNodes(cudaGraph_t graph) {
    size_t node_count = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &node_count));

    std::vector<cudaGraphNode_t> nodes(node_count);
    if (node_count != 0) {
        CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &node_count));
        nodes.resize(node_count);
    }
    return nodes;
}

static std::vector<cudaGraphNode_t> graphLeafNodes(cudaGraph_t graph) {
    std::vector<cudaGraphNode_t> nodes = graphNodes(graph);
    std::vector<cudaGraphNode_t> leaves;
    leaves.reserve(nodes.size());
    for (cudaGraphNode_t node : nodes) {
        size_t dependent_count = 0;
        CUDA_CHECK(cudaGraphNodeGetDependentNodes(node, nullptr, nullptr, &dependent_count));
        if (dependent_count == 0) {
            leaves.push_back(node);
        }
    }
    return leaves;
}

namespace detail {
struct ConditionalGraphCaptureAccess {
    static const std::vector<StampedExecutionStage>& steps(const StampedExecutionPlan& plan) { return plan.steps; }

    static Stream stampedStream(const StampedExecutionPlan& plan) { return plan.stream; }

    static bool hasOutputMaterializations(const StampedExecutionPlan& plan) { return !plan.output_materializations.empty(); }

    static void materializeOutputs(const StampedExecutionPlan& plan, Stream& capture_stream) {
        plan.materializeOutputsOn(capture_stream);
    }

    static const StampedExecutionPlan& predicatePlan(const StampedConditional& conditional) {
        return *conditional.predicate_plan;
    }

    static const StampedExecutionPlan& thenPlan(const StampedConditional& conditional) { return *conditional.then_plan; }

    static const StampedExecutionPlan& elsePlan(const StampedConditional& conditional) { return *conditional.else_plan; }

    static std::vector<ConditionalRuntimeScalarKernelArgument> fusedRuntimeScalarArguments(const StampedEquation& equation) {
        std::vector<ConditionalRuntimeScalarKernelArgument> arguments;
        THOR_THROW_IF_FALSE(equation.compiledEquation != nullptr);
        for (uint32_t i = 0; i < equation.compiledEquation->input_kinds.size(); ++i) {
            if (equation.compiledEquation->input_kinds[i] == NamedInput::Kind::RuntimeScalarFp32) {
                arguments.push_back(ConditionalRuntimeScalarKernelArgument{
                    .kernel_argument_index = i,
                    .name = equation.inputNames.at(i),
                    .multiplier = 1.0f,
                });
            }
        }
        return arguments;
    }

    static uint32_t fusedKernelArgumentCount(const StampedEquation& equation) {
        THOR_THROW_IF_FALSE(equation.compiledEquation != nullptr);
        uint32_t count = static_cast<uint32_t>(equation.compiledEquation->numInputs() + equation.outputs.size());
        count += equation.compiledEquation->launch_kind == CompiledEquation::LaunchKind::FusedTiledTranspose ? 3U : 1U;
        return count;
    }

    static std::vector<ConditionalRuntimeScalarKernelArgument> cudaRuntimeScalarArguments(const StampedCudaKernel& kernel) {
        std::vector<ConditionalRuntimeScalarKernelArgument> arguments;
        for (uint32_t i = 0; i < kernel.params.size(); ++i) {
            if (kernel.params[i].kind == StampedCudaKernelParam::Kind::HostRuntimeScalar) {
                arguments.push_back(ConditionalRuntimeScalarKernelArgument{
                    .kernel_argument_index = i,
                    .name = kernel.params[i].name,
                    .multiplier = 1.0f,
                });
            }
        }
        return arguments;
    }

    static uint32_t cudaKernelArgumentCount(const StampedCudaKernel& kernel) {
        return static_cast<uint32_t>(kernel.params.size());
    }

    static std::optional<std::tuple<std::string, float, float*>> matmulAlphaHostRuntimeScalar(StampedMatmul& matmul) {
        if (!matmul.alpha_runtime_name.has_value()) {
            return std::nullopt;
        }
        if (!matmul.alpha_device_scratch.has_value()) {
            throw std::runtime_error("Conditional graph dynamic GEMM alpha is missing device scalar scratch.");
        }
        return std::make_tuple(*matmul.alpha_runtime_name,
                               static_cast<float>(matmul.compiled_matmul->alpha),
                               const_cast<float*>(matmul.alpha_device_scratch->getMemPtr<float>()));
    }

    static std::optional<std::tuple<std::string, float, float*>> matmulBetaHostRuntimeScalar(StampedMatmul& matmul) {
        if (!matmul.beta_runtime_name.has_value()) {
            return std::nullopt;
        }
        if (!matmul.beta_device_scratch.has_value()) {
            throw std::runtime_error("Conditional graph dynamic GEMM beta is missing device scalar scratch.");
        }
        return std::make_tuple(*matmul.beta_runtime_name,
                               static_cast<float>(matmul.compiled_matmul->beta),
                               const_cast<float*>(matmul.beta_device_scratch->getMemPtr<float>()));
    }

    static void runMatmulForConditionalGraphCapture(const StampedMatmul& matmul, Stream& stream) {
        matmul.runOnConditionalGraphCapture(stream);
    }
};
}  // namespace detail

template <typename CaptureFn>
static void captureIntoExistingGraph(cudaGraph_t graph,
                                     Stream& capture_stream,
                                     const std::vector<cudaGraphNode_t>& dependencies,
                                     CaptureFn&& capture_fn) {
    cudaGraph_t captured_graph = nullptr;
    const cudaGraphNode_t* deps = dependencies.empty() ? nullptr : dependencies.data();
    CUDA_CHECK(
        cudaStreamBeginCaptureToGraph(capture_stream.getStream(), graph, deps, nullptr, dependencies.size(), cudaStreamCaptureModeGlobal));

    try {
        capture_fn();
        CUDA_CHECK(cudaStreamEndCapture(capture_stream.getStream(), &captured_graph));
    } catch (...) {
        cudaGraph_t aborted_graph = nullptr;
        cudaError_t end_status = cudaStreamEndCapture(capture_stream.getStream(), &aborted_graph);
        if (end_status == cudaSuccess && aborted_graph != nullptr && aborted_graph != graph) {
            (void)cudaGraphDestroy(aborted_graph);
        } else if (end_status != cudaSuccess) {
            (void)cudaGetLastError();
        }
        throw;
    }

    if (captured_graph != graph) {
        throw std::runtime_error("CUDA graph capture did not return the requested target graph.");
    }
}

static cudaGraphNode_t uniqueNewKernelNode(cudaGraph_t graph, const std::vector<cudaGraphNode_t>& before_nodes) {
    std::unordered_set<cudaGraphNode_t> before(before_nodes.begin(), before_nodes.end());
    cudaGraphNode_t kernel_node = nullptr;
    for (cudaGraphNode_t node : graphNodes(graph)) {
        if (before.contains(node)) {
            continue;
        }
        cudaGraphNodeType type{};
        CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeKernel) {
            continue;
        }
        if (kernel_node != nullptr) {
            throw std::runtime_error("Conditional runtime scalar capture produced multiple kernel nodes for one scalar-bound stage.");
        }
        kernel_node = node;
    }
    if (kernel_node == nullptr) {
        throw std::runtime_error("Conditional runtime scalar capture did not produce a CUDA kernel node.");
    }
    return kernel_node;
}

static void registerConditionalRuntimeScalarKernelBinding(
    cudaGraphNode_t kernel_node,
    uint32_t kernel_argument_count,
    std::vector<detail::ConditionalRuntimeScalarKernelArgument> runtime_arguments,
    bool use_driver_api,
    std::vector<detail::ConditionalRuntimeScalarKernelBinding>& bindings) {
    if (runtime_arguments.empty()) {
        return;
    }

    detail::ConditionalRuntimeScalarKernelBinding binding;
    binding.source_node = kernel_node;
    binding.use_driver_api = use_driver_api;
    if (use_driver_api) {
        CUDA_KERNEL_NODE_PARAMS params{};
        CU_CHECK(graphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(kernel_node), &params));
        if (params.kernelParams == nullptr || params.extra != nullptr) {
            throw std::runtime_error(
                "Conditional host runtime scalar updates require CUDA driver kernel nodes captured with kernelParams arguments.");
        }
        binding.driver_template_params = params;
        binding.template_kernel_params.assign(params.kernelParams, params.kernelParams + kernel_argument_count);
    } else {
        cudaKernelNodeParams params{};
        CUDA_CHECK(cudaGraphKernelNodeGetParams(kernel_node, &params));
        if (params.kernelParams == nullptr || params.extra != nullptr) {
            throw std::runtime_error(
                "Conditional host runtime scalar updates require CUDA runtime kernel nodes captured with kernelParams arguments.");
        }
        binding.runtime_template_params = params;
        binding.template_kernel_params.assign(params.kernelParams, params.kernelParams + kernel_argument_count);
    }
    binding.launch_kernel_params = binding.template_kernel_params;
    binding.runtime_arguments = std::move(runtime_arguments);
    binding.runtime_values.resize(binding.runtime_arguments.size());
    for (const auto& argument : binding.runtime_arguments) {
        if (argument.kernel_argument_index >= binding.template_kernel_params.size()) {
            throw std::runtime_error("Conditional runtime scalar kernel argument index is out of range.");
        }
    }
    bindings.push_back(std::move(binding));
}

static std::unordered_map<std::string, float> placeholderRuntimeScalarsForStage(const StampedExecutionStage& stage) {
    std::unordered_map<std::string, float> placeholders;
    std::unordered_set<std::string> names = stage.runtimeScalarNames();
    placeholders.reserve(names.size());
    for (const std::string& name : names) {
        placeholders.emplace(name, 1.0f);
    }
    return placeholders;
}

static cudaGraphNode_t appendConditionalPlansIntoGraph(
    const StampedExecutionPlan& predicate_plan,
    const StampedExecutionPlan& then_plan,
    const StampedExecutionPlan& else_plan,
    cudaGraph_t graph,
    Stream& capture_stream,
    const std::vector<cudaGraphNode_t>& dependencies,
    std::vector<detail::ConditionalRuntimeScalarKernelBinding>& runtime_scalar_bindings);

static std::vector<cudaGraphNode_t> appendPlanSequentiallyIntoGraph(
    const StampedExecutionPlan& plan,
    cudaGraph_t graph,
    Stream& capture_stream,
    std::vector<detail::ConditionalRuntimeScalarKernelBinding>& runtime_scalar_bindings,
    const std::vector<cudaGraphNode_t>& dependencies = {}) {
    std::vector<cudaGraphNode_t> current_dependencies = dependencies;
    for (const StampedExecutionStage& stage : detail::ConditionalGraphCaptureAccess::steps(plan)) {
        if (StampedConditional* const nested = stage.stageAs<StampedConditional>(); nested != nullptr) {
            const StampedConditional& conditional = *nested;
            cudaGraphNode_t conditional_node = appendConditionalPlansIntoGraph(
                detail::ConditionalGraphCaptureAccess::predicatePlan(conditional),
                detail::ConditionalGraphCaptureAccess::thenPlan(conditional),
                detail::ConditionalGraphCaptureAccess::elsePlan(conditional),
                graph,
                capture_stream,
                current_dependencies,
                runtime_scalar_bindings);
            current_dependencies = {conditional_node};
            continue;
        }

        // Allocates, so it must happen before capture begins.
        stage.privatizeScratchForGraphCapture();

        const std::unordered_set<std::string> stage_runtime_scalar_names = stage.runtimeScalarNames();
        if (stage_runtime_scalar_names.empty()) {
            if (stage.requiresStampedStream()) {
                // Thor gives convolution stages stamping-stream affinity so their
                // operation-local plan/workspace state remains in one execution domain,
                // even while capturing into a conditional CUDA graph. This is Thor's
                // ownership policy, not a cuDNN exact-handle-affinity requirement.
                Stream stamped_stream = detail::ConditionalGraphCaptureAccess::stampedStream(plan);
                captureIntoExistingGraph(graph, stamped_stream, current_dependencies, [&]() { stage.runOn(stamped_stream); });
            } else {
                captureIntoExistingGraph(graph, capture_stream, current_dependencies, [&]() { stage.runOn(capture_stream); });
            }
            current_dependencies = graphLeafNodes(graph);
            continue;
        }

        if (StampedEquation* const kernel = stage.stageAs<StampedEquation>(); kernel != nullptr) {
            const std::vector<cudaGraphNode_t> before_nodes = graphNodes(graph);
            const std::unordered_map<std::string, float> placeholders = placeholderRuntimeScalarsForStage(stage);
            captureIntoExistingGraph(graph, capture_stream, current_dependencies, [&]() {
                kernel->runOn(capture_stream, placeholders);
            });
            cudaGraphNode_t kernel_node = uniqueNewKernelNode(graph, before_nodes);
            registerConditionalRuntimeScalarKernelBinding(
                kernel_node,
                detail::ConditionalGraphCaptureAccess::fusedKernelArgumentCount(*kernel),
                detail::ConditionalGraphCaptureAccess::fusedRuntimeScalarArguments(*kernel),
                /*use_driver_api=*/true,
                runtime_scalar_bindings);
            current_dependencies = graphLeafNodes(graph);
            continue;
        }

        if (StampedCudaKernel* const cuda_kernel = stage.stageAs<StampedCudaKernel>(); cuda_kernel != nullptr) {
            const std::vector<cudaGraphNode_t> before_nodes = graphNodes(graph);
            const std::unordered_map<std::string, float> placeholders = placeholderRuntimeScalarsForStage(stage);
            captureIntoExistingGraph(graph, capture_stream, current_dependencies, [&]() {
                cuda_kernel->runOn(capture_stream, placeholders);
            });
            cudaGraphNode_t kernel_node = uniqueNewKernelNode(graph, before_nodes);
            registerConditionalRuntimeScalarKernelBinding(
                kernel_node,
                detail::ConditionalGraphCaptureAccess::cudaKernelArgumentCount(*cuda_kernel),
                detail::ConditionalGraphCaptureAccess::cudaRuntimeScalarArguments(*cuda_kernel),
                /*use_driver_api=*/true,
                runtime_scalar_bindings);
            current_dependencies = graphLeafNodes(graph);
            continue;
        }

        if (StampedMatmul* const stamped_matmul = stage.stageAs<StampedMatmul>(); stamped_matmul != nullptr) {
            StampedMatmul& matmul = *stamped_matmul;

            auto capture_runtime_scalar_write = [&](const std::optional<std::tuple<std::string, float, float*>>& spec) {
                if (!spec.has_value()) {
                    return;
                }
                const auto& [name, multiplier, destination] = spec.value();
                const std::vector<cudaGraphNode_t> before_nodes = graphNodes(graph);
                captureIntoExistingGraph(graph, capture_stream, current_dependencies, [&]() {
                    launchWriteFp32DeviceScalar(destination, multiplier, capture_stream.getStream());
                });
                cudaGraphNode_t kernel_node = uniqueNewKernelNode(graph, before_nodes);
                registerConditionalRuntimeScalarKernelBinding(
                    kernel_node,
                    2,
                    {detail::ConditionalRuntimeScalarKernelArgument{
                        .kernel_argument_index = 1,
                        .name = name,
                        .multiplier = multiplier,
                    }},
                    /*use_driver_api=*/false,
                    runtime_scalar_bindings);
                current_dependencies = graphLeafNodes(graph);
            };

            capture_runtime_scalar_write(detail::ConditionalGraphCaptureAccess::matmulAlphaHostRuntimeScalar(matmul));
            capture_runtime_scalar_write(detail::ConditionalGraphCaptureAccess::matmulBetaHostRuntimeScalar(matmul));
            captureIntoExistingGraph(graph, capture_stream, current_dependencies, [&]() {
                detail::ConditionalGraphCaptureAccess::runMatmulForConditionalGraphCapture(matmul, capture_stream);
            });
            current_dependencies = graphLeafNodes(graph);
            continue;
        }

        throw std::runtime_error(
            "Conditional CUDA graph capture encountered a host runtime scalar on an unsupported execution stage kind: " +
            stampedStageKindName(stage.kind));
    }

    if (detail::ConditionalGraphCaptureAccess::hasOutputMaterializations(plan)) {
        captureIntoExistingGraph(graph, capture_stream, current_dependencies, [&]() {
            detail::ConditionalGraphCaptureAccess::materializeOutputs(plan, capture_stream);
        });
        current_dependencies = graphLeafNodes(graph);
    }

    return current_dependencies;
}

static std::vector<cudaGraphNode_t> captureConditionalSetterIntoGraph(cudaGraphConditionalHandle conditional_handle,
                                                                     const Tensor& predicate,
                                                                     cudaGraph_t graph,
                                                                     Stream& capture_stream,
                                                                     const std::vector<cudaGraphNode_t>& dependencies) {
    captureIntoExistingGraph(graph, capture_stream, dependencies, [&]() {
        launchSetCudaGraphConditionalFromBool(conditional_handle, predicate, capture_stream);
    });
    return graphLeafNodes(graph);
}

static cudaGraphNode_t appendConditionalPlansIntoGraph(
    const StampedExecutionPlan& predicate_plan,
    const StampedExecutionPlan& then_plan,
    const StampedExecutionPlan& else_plan,
    cudaGraph_t graph,
    Stream& capture_stream,
    const std::vector<cudaGraphNode_t>& dependencies,
    std::vector<detail::ConditionalRuntimeScalarKernelBinding>& runtime_scalar_bindings) {
    Tensor predicate = predicate_plan.output();
    validateConditionalPredicateTensor(predicate);

    // A conditional predicate plan may legitimately contain no executable stages.
    // This is the normal shape of a backward conditional whose predicate was
    // retained from the real forward execution: predicate_plan.output() is the
    // saved BOOLEAN tensor itself, so there is nothing to recompute before the
    // setter reads it.  In that case predicate_leaves is simply the incoming
    // dependency set (possibly empty for a top-level conditional), and the
    // setter kernel is allowed to become a root node of this CUDA graph.
    std::vector<cudaGraphNode_t> predicate_leaves =
        appendPlanSequentiallyIntoGraph(predicate_plan, graph, capture_stream, runtime_scalar_bindings, dependencies);

    cudaGraphConditionalHandle conditional_handle{};
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&conditional_handle, graph, 0, 0));

    std::vector<cudaGraphNode_t> setter_leaves =
        captureConditionalSetterIntoGraph(conditional_handle, predicate, graph, capture_stream, predicate_leaves);
    if (setter_leaves.empty()) {
        throw std::runtime_error("Graph-level conditional setter graph produced no CUDA graph leaf nodes.");
    }

    cudaGraphNodeParams conditional_params{};
    conditional_params.type = cudaGraphNodeTypeConditional;
    conditional_params.conditional.handle = conditional_handle;
    conditional_params.conditional.type = cudaGraphCondTypeIf;
    conditional_params.conditional.size = 2;

    cudaGraphNode_t conditional_node = nullptr;
    CUDA_CHECK(cudaGraphAddNode(
        &conditional_node, graph, setter_leaves.data(), nullptr, setter_leaves.size(), &conditional_params));

    if (conditional_params.conditional.phGraph_out == nullptr) {
        throw std::runtime_error("CUDA did not return body graphs for graph-level conditional node.");
    }

    (void)appendPlanSequentiallyIntoGraph(
        then_plan, conditional_params.conditional.phGraph_out[0], capture_stream, runtime_scalar_bindings);
    (void)appendPlanSequentiallyIntoGraph(
        else_plan, conditional_params.conditional.phGraph_out[1], capture_stream, runtime_scalar_bindings);
    return conditional_node;
}

struct BuiltConditionalCudaGraph {
    CudaGraphExecutable executable;
    std::vector<detail::ConditionalRuntimeScalarKernelBinding> runtime_scalar_bindings;
};

static BuiltConditionalCudaGraph buildConditionalCudaGraph(const StampedExecutionPlan& predicate_plan,
                                                            const StampedExecutionPlan& then_plan,
                                                            const StampedExecutionPlan& else_plan,
                                                            const Stream& stream) {
    Stream capture_stream(stream.getGpuNum());

    // Pre-create common library handles outside capture. Some stage types lazily create
    // cuDNN/cuBLAS handles from the stream; doing that while capture is active would make
    // the conditional graph path fragile.
    (void)capture_stream.getCudnnHandle();
    (void)capture_stream.getCublasHandle();

    cudaGraph_t root_graph = nullptr;
    CUDA_CHECK(cudaGraphCreate(&root_graph, 0));

    try {
        std::vector<detail::ConditionalRuntimeScalarKernelBinding> runtime_scalar_bindings;
        (void)appendConditionalPlansIntoGraph(
            predicate_plan, then_plan, else_plan, root_graph, capture_stream, {}, runtime_scalar_bindings);

        CudaGraph graph(root_graph, stream.getGpuNum(), false);
        root_graph = nullptr;
        // Runtime scalar bindings retain source-node handles, including handles from nested
        // conditional body graphs. Keep the captured source graph alive with the executable
        // for as long as those handles may be used by cudaGraphExecKernelNodeSetParams().
        CudaGraphExecutable executable = graph.instantiate(/*retainSourceGraph=*/true);
        executable.upload(capture_stream);
        return BuiltConditionalCudaGraph{
            .executable = std::move(executable),
            .runtime_scalar_bindings = std::move(runtime_scalar_bindings),
        };
    } catch (...) {
        if (root_graph != nullptr) {
            (void)cudaGraphDestroy(root_graph);
        }
        throw;
    }
}

StampedConditional::StampedConditional(std::shared_ptr<StampedExecutionPlan> predicate_plan,
                                       std::shared_ptr<StampedExecutionPlan> then_plan,
                                       std::shared_ptr<StampedExecutionPlan> else_plan,
                                       std::vector<std::string> output_names,
                                       const Stream& stream,
                                       bool defer_graph_build)
    : predicate_plan(std::move(predicate_plan)),
      then_plan(std::move(then_plan)),
      else_plan(std::move(else_plan)),
      output_names(std::move(output_names)),
      stream(stream) {
    if (!this->predicate_plan || !this->then_plan || !this->else_plan) {
        throw std::runtime_error("StampedConditional requires predicate, then, and else plans.");
    }
    if (this->output_names.empty()) {
        throw std::runtime_error("StampedConditional requires at least one output name.");
    }

    if (!defer_graph_build) {
        rebuildGraph();
    }
}

void StampedConditional::rebuildGraph() {
    BuiltConditionalCudaGraph built =
        buildConditionalCudaGraph(*predicate_plan, *then_plan, *else_plan, stream);
    conditional_graph = std::move(built.executable);
    runtime_scalar_kernel_bindings = std::move(built.runtime_scalar_bindings);
}

uint32_t StampedConditional::gpuNum() const {
    Tensor predicate = predicate_plan->output();
    if (predicate.getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU) {
        return static_cast<uint32_t>(predicate.getPlacement().getDeviceNum());
    }
    for (const std::string& name : output_names) {
        Tensor out = then_plan->output(name);
        if (out.getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU) {
            return static_cast<uint32_t>(out.getPlacement().getDeviceNum());
        }
    }
    return 0;
}

bool StampedConditional::requiresRuntimeScalars() const { return !runtimeScalarNames().empty(); }

std::unordered_set<std::string> StampedConditional::runtimeScalarNames() const {
    std::unordered_set<std::string> names = predicate_plan->runtimeScalarNames();
    std::unordered_set<std::string> then_names = then_plan->runtimeScalarNames();
    std::unordered_set<std::string> else_names = else_plan->runtimeScalarNames();
    names.insert(then_names.begin(), then_names.end());
    names.insert(else_names.begin(), else_names.end());
    return names;
}

void StampedConditional::run() { run({}); }

void StampedConditional::run(const std::unordered_map<std::string, float>& runtime_scalars) { runOn(stream, runtime_scalars); }

void StampedConditional::runOn(Stream& run_stream) const { runOn(run_stream, {}); }

void StampedConditional::runOn(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const {
    if (!conditional_graph.isInitialized()) {
        throw std::runtime_error(
            "StampedConditional execution graph was deferred for cross-plan state linking but was not rebuilt before runtime.");
    }
    const std::unordered_set<std::string> expected_names = runtimeScalarNames();
    for (const std::string& name : expected_names) {
        if (!runtime_scalars.contains(name)) {
            throw std::runtime_error("Missing value for runtime scalar: " + name +
                                     "  - if it was meant to be constant, use a constant scalar instead.");
        }
    }
    for (const auto& [name, _] : runtime_scalars) {
        if (!expected_names.contains(name)) {
            throw std::runtime_error("Unexpected runtime scalar override for graph-level conditional: " + name);
        }
    }

    for (detail::ConditionalRuntimeScalarKernelBinding& binding : runtime_scalar_kernel_bindings) {
        binding.launch_kernel_params = binding.template_kernel_params;
        for (uint32_t i = 0; i < binding.runtime_arguments.size(); ++i) {
            const detail::ConditionalRuntimeScalarKernelArgument& argument = binding.runtime_arguments[i];
            auto it = runtime_scalars.find(argument.name);
            if (it == runtime_scalars.end()) {
                throw std::runtime_error("Missing value for conditional runtime scalar kernel binding: " + argument.name);
            }
            binding.runtime_values[i] = it->second * argument.multiplier;
            binding.launch_kernel_params[argument.kernel_argument_index] = &binding.runtime_values[i];
        }

        if (binding.use_driver_api) {
            CUDA_KERNEL_NODE_PARAMS params = binding.driver_template_params;
            params.kernelParams = binding.launch_kernel_params.data();
            params.extra = nullptr;
            conditional_graph.setDriverKernelNodeParams(reinterpret_cast<CUgraphNode>(binding.source_node), params);
        } else {
            cudaKernelNodeParams params = binding.runtime_template_params;
            params.kernelParams = binding.launch_kernel_params.data();
            params.extra = nullptr;
            conditional_graph.setKernelNodeParams(binding.source_node, params);
        }
    }

    // CUDA snapshots executable-node parameters for each cudaGraphLaunch. Thor's network scheduler
    // calls this method from a single host thread, so patching and enqueueing the launch are one
    // ordered scheduling operation while previously enqueued launches retain their own scalar values.
    conditional_graph.launch(run_stream);
}

namespace {
const StampedConditional& retainedStateConditional(const StampedExecutionPlan& plan,
                                                   const std::vector<StampedExecutionStage>& steps) {
    (void)plan;
    const StampedConditional* const conditional = steps.size() == 1 ? steps.front().stageAs<StampedConditional>() : nullptr;
    if (conditional == nullptr) {
        throw std::runtime_error(
            "Branch-qualified retained-forward lookup requires a graph-level conditional execution plan.");
    }
    return *conditional;
}
}  // namespace

Tensor StampedExecutionPlan::retainedForwardValue(const std::vector<uint8_t>& conditional_branch_path,
                                                  uint32_t logical_node_index) const {
    if (conditional_branch_path.empty()) {
        return retainedForwardValue(logical_node_index);
    }
    const StampedConditional& conditional = retainedStateConditional(*this, steps);
    std::vector<uint8_t> remaining(conditional_branch_path.begin() + 1, conditional_branch_path.end());
    if (conditional_branch_path.front() == 0) {
        return conditional.thenPlan().retainedForwardValue(remaining, logical_node_index);
    }
    if (conditional_branch_path.front() == 1) {
        return conditional.elsePlan().retainedForwardValue(remaining, logical_node_index);
    }
    throw std::runtime_error("Conditional retained-forward path contains an invalid child selector.");
}

Tensor StampedExecutionPlan::retainedForwardEpilogueAux(const std::vector<uint8_t>& conditional_branch_path,
                                                        uint32_t logical_node_index) const {
    if (conditional_branch_path.empty()) {
        return retainedForwardEpilogueAux(logical_node_index);
    }
    const StampedConditional& conditional = retainedStateConditional(*this, steps);
    std::vector<uint8_t> remaining(conditional_branch_path.begin() + 1, conditional_branch_path.end());
    if (conditional_branch_path.front() == 0) {
        return conditional.thenPlan().retainedForwardEpilogueAux(remaining, logical_node_index);
    }
    if (conditional_branch_path.front() == 1) {
        return conditional.elsePlan().retainedForwardEpilogueAux(remaining, logical_node_index);
    }
    throw std::runtime_error("Conditional retained-forward path contains an invalid child selector.");
}

Tensor StampedExecutionPlan::retainedConditionalPredicate(
    const std::vector<uint8_t>& conditional_branch_path) const {
    const StampedConditional& conditional = retainedStateConditional(*this, steps);
    if (conditional_branch_path.empty()) {
        return conditional.predicatePlan().output();
    }

    std::vector<uint8_t> remaining(conditional_branch_path.begin() + 1, conditional_branch_path.end());
    if (conditional_branch_path.front() == 0) {
        return conditional.thenPlan().retainedConditionalPredicate(remaining);
    }
    if (conditional_branch_path.front() == 1) {
        return conditional.elsePlan().retainedConditionalPredicate(remaining);
    }
    throw std::runtime_error("Conditional retained-forward path contains an invalid child selector.");
}

std::vector<RetainedAttentionForwardValues> StampedExecutionPlan::retainAttentionForwardValuesForBackward() {
    std::vector<RetainedAttentionForwardValues> retained;
    for (const StampedExecutionStage& stage : steps) {
        StampedAttention* const attention = stage.stageAs<StampedAttention>();
        if (attention == nullptr) {
            continue;
        }

        attention->retainForwardStateForBackward();
        RetainedAttentionForwardValues values{
            .q = attention->getQueryTensor(),
            .k = attention->getKeyTensor(),
            .v = attention->getValueTensor(),
            .o = attention->getOutputTensor(),
            .forward_state = attention->getForwardState(),
        };
        if (!values.complete()) {
            throw std::runtime_error("Attention forward retention did not produce complete Q/K/V/O/stats state.");
        }
        if (!(values.forward_state->output == values.o)) {
            throw std::runtime_error("Attention forward retention did not preserve the physical SDPA output tensor identity.");
        }
        retained.push_back(std::move(values));
    }
    return retained;
}

void StampedExecutionPlan::linkAttentionBackwardStatesFrom(const StampedExecutionPlan& forward_plan) {
    for (const StampedExecutionStage& backward_stage : steps) {
        if (StampedConditional* const backward_conditional = backward_stage.stageAs<StampedConditional>();
            backward_conditional != nullptr) {
            const StampedConditional& forward_conditional = retainedStateConditional(forward_plan, forward_plan.steps);
            backward_conditional->thenPlan().linkAttentionBackwardStatesFrom(forward_conditional.thenPlan());
            backward_conditional->elsePlan().linkAttentionBackwardStatesFrom(forward_conditional.elsePlan());
            continue;
        }
        StampedAttentionBackward* const backward = backward_stage.stageAs<StampedAttentionBackward>();
        if (backward == nullptr) {
            continue;
        }
        bool linked = false;
        for (const StampedExecutionStage& forward_stage : forward_plan.steps) {
            const std::shared_ptr<StampedAttention> forward = forward_stage.sharedStageAs<StampedAttention>();
            if (forward == nullptr) {
                continue;
            }
            if (backward->tryLinkForwardStateFrom(forward)) {
                linked = true;
                break;
            }
        }
        if (!linked) {
            throw std::runtime_error(
                "Attention backward stage could not find the matching retained real-forward state provider.");
        }
    }
}

void StampedExecutionPlan::linkLayerNormBackwardStatesFrom(const StampedExecutionPlan& forward_plan) {
    for (const StampedExecutionStage& backward_stage : steps) {
        if (StampedConditional* const backward_conditional = backward_stage.stageAs<StampedConditional>();
            backward_conditional != nullptr) {
            const StampedConditional& forward_conditional = retainedStateConditional(forward_plan, forward_plan.steps);
            backward_conditional->thenPlan().linkLayerNormBackwardStatesFrom(forward_conditional.thenPlan());
            backward_conditional->elsePlan().linkLayerNormBackwardStatesFrom(forward_conditional.elsePlan());
            continue;
        }
        StampedLayerNormBackward* const backward = backward_stage.stageAs<StampedLayerNormBackward>();
        if (backward == nullptr) continue;
        bool linked = false;
        for (const StampedExecutionStage& forward_stage : forward_plan.steps) {
            const std::shared_ptr<StampedLayerNorm> forward = forward_stage.sharedStageAs<StampedLayerNorm>();
            if (forward == nullptr) continue;
            if (backward->tryLinkForwardStateFrom(forward)) {
                linked = true;
                break;
            }
        }
        if (!linked) {
            throw std::runtime_error(
                "LayerNorm backward could not find its matching real training-forward state provider.");
        }
    }
}

void StampedExecutionPlan::linkReduceMinMaxBackwardWinnersFrom(const StampedExecutionPlan& forward_plan) {
    for (const StampedExecutionStage& backward_stage : steps) {
        if (StampedConditional* const backward_conditional = backward_stage.stageAs<StampedConditional>();
            backward_conditional != nullptr) {
            const StampedConditional& forward_conditional = retainedStateConditional(forward_plan, forward_plan.steps);
            backward_conditional->thenPlan().linkReduceMinMaxBackwardWinnersFrom(forward_conditional.thenPlan());
            backward_conditional->elsePlan().linkReduceMinMaxBackwardWinnersFrom(forward_conditional.elsePlan());
            continue;
        }
        StampedReduceMinMaxBackward* const backward = backward_stage.stageAs<StampedReduceMinMaxBackward>();
        if (backward == nullptr) {
            continue;
        }
        for (const StampedExecutionStage& forward_stage : forward_plan.steps) {
            if (const std::shared_ptr<StampedReduction> forward = forward_stage.sharedStageAs<StampedReduction>(); forward != nullptr) {
                if (backward->tryLinkForwardWinnersFrom(forward)) {
                    break;
                }
            } else if (const std::shared_ptr<StampedSegmentedReduction> segmented_forward =
                           forward_stage.sharedStageAs<StampedSegmentedReduction>();
                       segmented_forward != nullptr) {
                if (backward->tryLinkForwardWinnersFrom(segmented_forward)) {
                    break;
                }
            }
        }
    }
}

std::vector<std::pair<bool, bool>> StampedExecutionPlan::reduceMinMaxBackwardRoutes() const {
    std::vector<std::pair<bool, bool>> routes;
    for (const StampedExecutionStage& stage : steps) {
        if (StampedReduceMinMaxBackward* const backward = stage.stageAs<StampedReduceMinMaxBackward>();
            backward != nullptr) {
            routes.emplace_back(backward->readsForwardWinners(), backward->writesGradientInOnePass());
        }
    }
    return routes;
}

void StampedExecutionPlan::linkRmsNormBackwardStatesFrom(const StampedExecutionPlan& forward_plan) {
    for (const StampedExecutionStage& backward_stage : steps) {
        if (StampedConditional* const backward_conditional = backward_stage.stageAs<StampedConditional>();
            backward_conditional != nullptr) {
            const StampedConditional& forward_conditional = retainedStateConditional(forward_plan, forward_plan.steps);
            backward_conditional->thenPlan().linkRmsNormBackwardStatesFrom(forward_conditional.thenPlan());
            backward_conditional->elsePlan().linkRmsNormBackwardStatesFrom(forward_conditional.elsePlan());
            continue;
        }
        StampedRmsNormBackward* const backward = backward_stage.stageAs<StampedRmsNormBackward>();
        if (backward == nullptr) {
            continue;
        }
        bool linked = false;
        for (const StampedExecutionStage& forward_stage : forward_plan.steps) {
            const std::shared_ptr<StampedRmsNorm> forward = forward_stage.sharedStageAs<StampedRmsNorm>();
            if (forward == nullptr) {
                continue;
            }
            if (backward->tryLinkForwardStateFrom(forward)) {
                linked = true;
                break;
            }
        }
        if (!linked) {
            throw std::runtime_error(
                "RMSNorm backward stage could not find a matching forward RMSNorm state provider in the linked forward plan.");
        }
    }
}

void StampedExecutionPlan::rebuildConditionalGraphsAfterCrossPlanLinking() {
    for (const StampedExecutionStage& stage : steps) {
        StampedConditional* const conditional = stage.stageAs<StampedConditional>();
        if (conditional == nullptr) {
            continue;
        }
        conditional->thenPlan().rebuildConditionalGraphsAfterCrossPlanLinking();
        conditional->elsePlan().rebuildConditionalGraphsAfterCrossPlanLinking();
        conditional->rebuildGraph();
    }
}

bool StampedExecutionPlan::requiresRuntimeScalars() const { return !runtimeScalarNames().empty(); }

std::unordered_set<std::string> StampedExecutionPlan::runtimeScalarNames() const {
    std::unordered_set<std::string> names;
    for (const StampedExecutionStage& stage : steps) {
        std::unordered_set<std::string> stage_names = stage.runtimeScalarNames();
        names.insert(stage_names.begin(), stage_names.end());
    }
    return names;
}

void StampedExecutionPlan::materializeOutputsOn(Stream& run_stream) const {
    for (const StampedOutputMaterialization& materialization : output_materializations)
        launchCopyToDense(materialization.plan, materialization.source, materialization.destination, run_stream);
}

detail::StampedExecutionSchedule detail::buildStampedExecutionSchedule(const std::vector<StampedExecutionStage>& steps,
                                                                        uint32_t caller_gpu_num) {
    StampedExecutionSchedule schedule;
    schedule.stage_lane_indices.resize(steps.size());
    schedule.stage_has_downstream_dependency.assign(steps.size(), false);
    schedule.stage_needs_completion_event.assign(steps.size(), false);
    schedule.lane_gpu_nums.push_back(caller_gpu_num);

    if (steps.empty()) {
        return schedule;
    }

    std::vector<std::vector<uint32_t>> children(steps.size());
    for (uint32_t stage_idx = 0; stage_idx < steps.size(); ++stage_idx) {
        for (uint32_t dep_stage_idx : steps[stage_idx].dependency_stage_indices) {
            if (dep_stage_idx >= stage_idx) {
                throw std::runtime_error(
                    "StampedExecutionPlan::runOn requires dependency_stage_indices to be topologically ordered.");
            }
            children[dep_stage_idx].push_back(stage_idx);
        }
    }

    // At a fork, exactly one child continues on the producer's lane. Other children receive new lanes and therefore
    // may execute concurrently. Prefer the first same-GPU child so a normal linear chain never leaves its stream.
    std::vector<std::optional<uint32_t>> continuation_child(steps.size());
    for (uint32_t stage_idx = 0; stage_idx < steps.size(); ++stage_idx) {
        for (uint32_t child_idx : children[stage_idx]) {
            if (steps[child_idx].gpu_num == steps[stage_idx].gpu_num) {
                continuation_child[stage_idx] = child_idx;
                break;
            }
        }
    }

    bool caller_root_claimed = false;
    for (uint32_t stage_idx = 0; stage_idx < steps.size(); ++stage_idx) {
        const StampedExecutionStage& stage = steps[stage_idx];

        // Thor deliberately keeps each operation-local cuDNN Frontend convolution
        // plan on its stamping execution domain. Do not migrate these stages to helper
        // lanes after placement; this is an ownership/scheduling policy rather than an
        // assertion that cuDNN plans are intrinsically bound to their creation handle.
        // Cross-stream dependencies still use events.
        if (stage.requiresStampedStream()) {
            if (stage.gpu_num != caller_gpu_num) {
                throw std::runtime_error(
                    "Stamped cuDNN convolution stage cannot be scheduled on a different GPU from its stamping Stream.");
            }
            schedule.stage_lane_indices[stage_idx] = 0;
            if (stage.dependency_stage_indices.empty()) {
                caller_root_claimed = true;
            }
            continue;
        }

        std::optional<uint32_t> inherited_lane;
        for (uint32_t dep_stage_idx : stage.dependency_stage_indices) {
            if (!continuation_child[dep_stage_idx].has_value() ||
                continuation_child[dep_stage_idx].value() != stage_idx ||
                steps[dep_stage_idx].gpu_num != stage.gpu_num) {
                continue;
            }

            const uint32_t candidate_lane = schedule.stage_lane_indices[dep_stage_idx];
            if (!inherited_lane.has_value() || candidate_lane == 0) {
                inherited_lane = candidate_lane;
            }
            if (candidate_lane == 0) {
                break;
            }
        }

        if (inherited_lane.has_value()) {
            schedule.stage_lane_indices[stage_idx] = inherited_lane.value();
            continue;
        }

        if (stage.dependency_stage_indices.empty() && !caller_root_claimed && stage.gpu_num == caller_gpu_num) {
            schedule.stage_lane_indices[stage_idx] = 0;
            caller_root_claimed = true;
            continue;
        }

        schedule.stage_lane_indices[stage_idx] = static_cast<uint32_t>(schedule.lane_gpu_nums.size());
        schedule.lane_gpu_nums.push_back(stage.gpu_num);
    }

    for (uint32_t stage_idx = 0; stage_idx < steps.size(); ++stage_idx) {
        if (steps[stage_idx].dependency_stage_indices.empty() && schedule.stage_lane_indices[stage_idx] != 0) {
            schedule.needs_caller_ready_event = true;
        }
        for (uint32_t dep_stage_idx : steps[stage_idx].dependency_stage_indices) {
            schedule.stage_has_downstream_dependency[dep_stage_idx] = true;
            if (schedule.stage_lane_indices[dep_stage_idx] != schedule.stage_lane_indices[stage_idx]) {
                schedule.stage_needs_completion_event[dep_stage_idx] = true;
            }
        }
    }
    for (uint32_t stage_idx = 0; stage_idx < steps.size(); ++stage_idx) {
        if (!schedule.stage_has_downstream_dependency[stage_idx] && schedule.stage_lane_indices[stage_idx] != 0) {
            schedule.stage_needs_completion_event[stage_idx] = true;
        }
    }

    return schedule;
}

void StampedExecutionPlan::run() { runOn(stream); }

void StampedExecutionPlan::run(const std::unordered_map<std::string, float>& runtime_scalars) { runOn(stream, runtime_scalars); }

void StampedExecutionPlan::runOn(Stream& run_stream) const { runOn(run_stream, {}); }

void StampedExecutionPlan::runOn(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const {
    if (uses_stream_plan_temporaries && run_stream != stream) {
        throw std::runtime_error(
            "StampedExecutionPlan whose temporaries live in its stamping stream's plan-temporary arena must run on that "
            "stream: plans on other streams could overwrite them while it runs.");
    }
    if (steps.empty()) {
        materializeOutputsOn(run_stream);
        return;
    }

    if (run_stream != stream) {
        for (const StampedExecutionStage& stage : steps) {
            if (stage.requiresStampedStream()) {
                throw std::runtime_error(
                    "StampedExecutionPlan containing cuDNN Frontend convolution must run on the same Stream used for "
                    "stamping because Thor keeps operation-local convolution execution state in that stamping domain.");
            }
        }
    }

    // The overwhelmingly common single-stage plan needs no DAG scheduler at runtime. Runtime-scalar plans retain the
    // general path so their override validation semantics remain unchanged.
    if (steps.size() == 1 && steps.front().dependency_stage_indices.empty() && runtime_scalars.empty()) {
        steps.front().runOn(run_stream);
        materializeOutputsOn(run_stream);
        return;
    }

    // A single fused-kernel stage on the caller's GPU, given exactly the runtime scalars it takes (an optimizer
    // update, every batch), runs on the caller's values directly: the general path below copies every name into three
    // containers a launch, and here it would hand the stage the same values on the same stream. A missing or extra
    // name takes the general path, which reports it as it always has.
    if (steps.size() == 1 && steps.front().dependency_stage_indices.empty()) {
        const StampedExecutionStage& only_stage = steps.front();
        const StampedEquation* const kernel = only_stage.stageAs<StampedEquation>();
        if (kernel != nullptr && only_stage.gpu_num == static_cast<uint32_t>(run_stream.getGpuNum()) &&
            kernel->takesExactlyRuntimeScalars(runtime_scalars)) {
            only_stage.runOn(run_stream, runtime_scalars);
            materializeOutputsOn(run_stream);
            return;
        }
    }

    std::optional<detail::StampedExecutionSchedule> alternate_schedule;
    const detail::StampedExecutionSchedule* schedule_ptr = &execution_schedule;
    if (run_stream.getGpuNum() != stream.getGpuNum()) {
        alternate_schedule = detail::buildStampedExecutionSchedule(steps, static_cast<uint32_t>(run_stream.getGpuNum()));
        schedule_ptr = &alternate_schedule.value();
    }
    const detail::StampedExecutionSchedule& schedule = *schedule_ptr;

    // No branch means no scheduler: CUDA stream ordering is the entire dependency mechanism. This is the normal path
    // for a linear multi-stage expression and intentionally performs no helper-stream lookup or event bookkeeping.
    if (schedule.lane_gpu_nums.size() == 1) {
        std::unordered_set<std::string> consumed_runtime_scalar_names;
        for (const StampedExecutionStage& stage : steps) {
            std::unordered_map<std::string, float> stage_runtime_scalars;
            if (!runtime_scalars.empty()) {
                std::unordered_set<std::string> needed_names = stage.runtimeScalarNames();
                if (!needed_names.empty()) {
                    stage_runtime_scalars.reserve(needed_names.size());
                    for (const std::string& name : needed_names) {
                        auto it = runtime_scalars.find(name);
                        if (it == runtime_scalars.end()) {
                            throw std::runtime_error(
                                "Missing value for runtime scalar: " + name +
                                "  - if it was meant to be constant, use a constant scalar instead.");
                        }
                        stage_runtime_scalars.emplace(name, it->second);
                        consumed_runtime_scalar_names.insert(name);
                    }
                }
            }

            if (stage_runtime_scalars.empty())
                stage.runOn(run_stream);
            else
                stage.runOn(run_stream, stage_runtime_scalars);
        }

        for (const auto& [name, _] : runtime_scalars) {
            if (!consumed_runtime_scalar_names.contains(name)) {
                throw std::runtime_error("Unexpected runtime scalar override for stamped execution plan: " + name);
            }
        }
        materializeOutputsOn(run_stream);
        return;
    }

    std::vector<Stream> lane_streams;
    lane_streams.reserve(schedule.lane_gpu_nums.size());
    lane_streams.push_back(run_stream);
    for (uint32_t lane_idx = 1; lane_idx < schedule.lane_gpu_nums.size(); ++lane_idx) {
        lane_streams.push_back(Expression::getNextHelperStream(schedule.lane_gpu_nums[lane_idx]));
    }

    size_t expected_event_count = schedule.needs_caller_ready_event ? 1 : 0;
    for (bool needs_event : schedule.stage_needs_completion_event) {
        expected_event_count += needs_event ? 1 : 0;
    }

    ReusableEventLeases event_leases(expected_event_count);
    std::optional<Event> caller_stream_ready;
    if (schedule.needs_caller_ready_event) {
        caller_stream_ready = event_leases.acquire(static_cast<uint32_t>(run_stream.getGpuNum()));
        run_stream.putEvent(caller_stream_ready.value());
    }

    std::vector<std::optional<Event>> completion_events(steps.size());
    std::unordered_set<std::string> consumed_runtime_scalar_names;

    for (uint32_t stage_idx = 0; stage_idx < steps.size(); ++stage_idx) {
        const StampedExecutionStage& stage = steps[stage_idx];
        Stream& launch_stream_ref = lane_streams[schedule.stage_lane_indices[stage_idx]];

        if (stage.dependency_stage_indices.empty() && schedule.stage_lane_indices[stage_idx] != 0) {
            THOR_THROW_IF_FALSE(caller_stream_ready.has_value());
            launch_stream_ref.waitEvent(caller_stream_ready.value());
        }

        for (uint32_t dep_stage_idx : stage.dependency_stage_indices) {
            Stream& dependency_stream = lane_streams[schedule.stage_lane_indices[dep_stage_idx]];
            if (launch_stream_ref == dependency_stream) {
                continue;
            }
            if (!completion_events[dep_stage_idx].has_value()) {
                throw std::runtime_error("StampedExecutionPlan::runOn missing completion event for cross-stream dependency stage.");
            }
            launch_stream_ref.waitEvent(completion_events[dep_stage_idx].value());
        }

        std::unordered_map<std::string, float> stage_runtime_scalars;
        if (!runtime_scalars.empty()) {
            std::unordered_set<std::string> needed_names = stage.runtimeScalarNames();
            if (!needed_names.empty()) {
                stage_runtime_scalars.reserve(needed_names.size());
                for (const std::string& name : needed_names) {
                    auto it = runtime_scalars.find(name);
                    if (it == runtime_scalars.end()) {
                        throw std::runtime_error("Missing value for runtime scalar: " + name +
                                                 "  - if it was meant to be constant, use a constant scalar instead.");
                    }
                    stage_runtime_scalars.emplace(name, it->second);
                    consumed_runtime_scalar_names.insert(name);
                }
            }
        }

        if (stage_runtime_scalars.empty())
            stage.runOn(launch_stream_ref);
        else
            stage.runOn(launch_stream_ref, stage_runtime_scalars);

        if (schedule.stage_needs_completion_event[stage_idx]) {
            completion_events[stage_idx] = event_leases.acquire(stage.gpu_num);
            launch_stream_ref.putEvent(completion_events[stage_idx].value());
        }
    }

    for (const auto& [name, _] : runtime_scalars) {
        if (!consumed_runtime_scalar_names.contains(name)) {
            throw std::runtime_error("Unexpected runtime scalar override for stamped execution plan: " + name);
        }
    }

    // Only terminal helper work needs an explicit final join. Helper branches that rejoin a caller-stream stage have
    // already been transitively joined by that stage's cross-stream dependency wait.
    for (uint32_t stage_idx = 0; stage_idx < steps.size(); ++stage_idx) {
        Stream& launch_stream_ref = lane_streams[schedule.stage_lane_indices[stage_idx]];
        if (schedule.stage_has_downstream_dependency[stage_idx] || launch_stream_ref == run_stream) {
            continue;
        }
        THOR_THROW_IF_FALSE(completion_events[stage_idx].has_value());
        run_stream.waitEvent(completion_events[stage_idx].value());
    }

    materializeOutputsOn(run_stream);
}

bool StampedEquation::requiresRuntimeScalars() const {
    if (!compiledEquation) {
        return false;
    }

    for (size_t i = 0; i < compiledEquation->input_kinds.size(); ++i) {
        if (compiledEquation->input_kinds[i] == NamedInput::Kind::RuntimeScalarFp32) {
            return true;
        }
    }
    return false;
}

std::unordered_set<std::string> StampedEquation::runtimeScalarNames() const {
    std::unordered_set<std::string> names;
    if (!compiledEquation) {
        return names;
    }

    for (size_t i = 0; i < inputNames.size(); ++i) {
        if (compiledEquation->input_kinds[i] == NamedInput::Kind::RuntimeScalarFp32) {
            names.insert(inputNames[i]);
        }
    }
    return names;
}

}  // namespace ThorImplementation

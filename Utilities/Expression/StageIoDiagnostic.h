#pragma once

#include <cstdint>
#include <optional>
#include <vector>
#include <string>
#include <utility>

#include "DeepLearning/Implementation/Tensor/StridedSpan.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "DeepLearning/Implementation/Tensor/TensorSpan.h"
#include "Utilities/Expression/ExecutionDiagnostics.h"

// Builders for StageTensorDiagnostic (ExecutionDiagnostics.h), for the stamped stages' ioDiagnostic().
namespace ThorImplementation::detail {

[[nodiscard]] inline StageTensorDiagnostic stageTensorDiagnostic(std::string role, const Tensor& tensor) {
    StageTensorDiagnostic diagnostic;
    diagnostic.role = std::move(role);
    if (!tensor.isInitialized())
        return diagnostic;
    diagnostic.dims = tensor.getDimensions();
    diagnostic.dtype = tensor.getDataType();
    diagnostic.address = reinterpret_cast<uintptr_t>(tensor.getMemPtr<void>());
    diagnostic.bytes = tensor.getArraySizeInBytes();
    return diagnostic;
}

[[nodiscard]] inline StageTensorDiagnostic stageTensorDiagnostic(std::string role, const StridedSpan& span) {
    StageTensorDiagnostic diagnostic;
    diagnostic.role = std::move(role);
    if (!span.isInitialized())
        return diagnostic;
    diagnostic.dims = span.getDimensions();
    if (!span.isDenseContiguous())
        diagnostic.strides_elements = span.getStridesElements();
    diagnostic.dtype = span.getDataType();
    diagnostic.address = reinterpret_cast<uintptr_t>(span.getMemPtr<void>());
    diagnostic.bytes = span.getArraySizeInBytes();
    return diagnostic;
}

// A span of a tensor's elements: the tensor's dims when it covers the whole tensor, else its element count.
[[nodiscard]] inline StageTensorDiagnostic stageTensorDiagnostic(std::string role, const TensorSpan& span) {
    StageTensorDiagnostic diagnostic;
    diagnostic.role = std::move(role);
    if (!span.isInitialized())
        return diagnostic;
    const bool whole = span.offset == 0 && span.count == span.tensor.getTotalNumElements();
    diagnostic.dims = whole ? span.tensor.getDimensions() : std::vector<uint64_t>{span.count};
    diagnostic.dtype = span.getDataType();
    diagnostic.address = reinterpret_cast<uintptr_t>(span.address());
    diagnostic.bytes = span.bytes();
    return diagnostic;
}

// Adds a tensor the stage reads or writes when it has one.
inline void addStageTensor(std::vector<StageTensorDiagnostic>& tensors, std::string role, const std::optional<Tensor>& tensor) {
    if (tensor.has_value() && tensor->isInitialized())
        tensors.push_back(stageTensorDiagnostic(std::move(role), tensor.value()));
}

inline void addStageTensor(std::vector<StageTensorDiagnostic>& tensors, std::string role, const Tensor& tensor) {
    if (tensor.isInitialized())
        tensors.push_back(stageTensorDiagnostic(std::move(role), tensor));
}

}  // namespace ThorImplementation::detail

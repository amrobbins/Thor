#pragma once

// Internal to the stamped stages: helpers defined in StampedEquation.cpp that the stage family files
// (<Family>Stage.cpp) share. Not part of the Expression API.

#include <cstdint>
#include <optional>

#include "DeepLearning/Implementation/Tensor/Tensor.h"

namespace ThorImplementation {

// Runtime logical-work accounting: overflow-checked FLOP/byte arithmetic, and the active value count a published
// ragged row partition reports. These are best-effort telemetry; the count queries return nullopt when the host
// publication is not available.
[[nodiscard]] uint64_t raggedFlopCheckedMul(uint64_t lhs, uint64_t rhs, const char* where);
[[nodiscard]] uint64_t raggedFlopCheckedAdd(uint64_t lhs, uint64_t rhs, const char* where);
[[nodiscard]] std::optional<uint64_t> runtimeRaggedActiveValueCount(const Tensor& carrier,
                                                                    uint64_t batch_size,
                                                                    uint64_t max_active_values,
                                                                    uint64_t valid_example_count = 0) noexcept;
[[nodiscard]] std::optional<uint64_t> runtimePackedLogicalNumel(const Tensor& offsets,
                                                                uint64_t batch_size,
                                                                uint64_t packed_row_capacity,
                                                                const Tensor& values,
                                                                const char* where,
                                                                uint64_t valid_example_count = 0);
[[nodiscard]] uint64_t logicalTensorBytesForElements(uint64_t elements, DataType dtype, const char* where);
[[nodiscard]] uint64_t logicalTensorBytesForActiveElements(uint64_t active_elements, const Tensor& tensor, const char* where);

// True when lhs and rhs are both initialized and are the same tensor: same memory, dimensions, dtype and placement.
[[nodiscard]] bool tensorMatches(const Tensor& lhs, const Tensor& rhs);

}  // namespace ThorImplementation

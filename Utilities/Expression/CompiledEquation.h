#pragma once

#include <optional>

#include <iostream>
#include <variant>
#include <utility>

#include "CudaHelpers.h"
#include "DeepLearning/Implementation/Tensor/StridedSpan.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/TensorOperations/Ragged/RaggedPartitionRequirement.h"

namespace ThorImplementation {

struct TensorScalarBinding {
    Tensor buffer;
    uint64_t byteOffset = 0;
    DataType sourceDType = DataType::FP32;
};

// A tensor value is a Tensor, or a StridedSpan when it is an expression strided view of another value (fused kernels
// and matmul operands read it in place; see FusedEquation's runtimeInputTensor for every other consumer).
using RuntimeInputValue = std::variant<Tensor, float, TensorScalarBinding, StridedSpan>;

// Physical addressing mode for tensor inputs to a retained padded-ragged
// pointwise fused kernel. PaddedValue follows the selected [B,C,1,W] storage
// directly, ChannelBroadcast is a logical [C] / [1,C] bias-like operand,
// ScalarTensor is a one-element tensor, and MetadataTensor is structural input
// such as canonical row offsets that is present in the expression signature but
// not read by the value computation. Runtime scalar kinds are carried by the
// existing NamedInput::Kind and do not need an addressing mode here.
enum class PaddedRaggedPointwiseInputAccess : uint8_t {
    PaddedValue,
    ChannelBroadcast,
    ScalarTensor,
    MetadataTensor,
};

struct EquationSignature {
    uint32_t num_inputs;
    int sm_major;
    int sm_minor;
    int device_num;
    bool use_fast_math;
    // Thor's stochastic-rounding setting when the signature was built (RoundingSetting.h; Rounding.h's
    // kStochasticRounding* bits): compiled into the kernel, so part of every cache key.
    unsigned int stochastic_rounding;

    bool operator==(const EquationSignature& other) const = default;
};

struct EquationCacheKey {
    EquationCacheKey() = default;

    EquationCacheKey(const std::string& canonical_expr, const EquationSignature& sig, bool use_uint32_flat_index_math = false) {
        this->canonical_expr = canonical_expr;
        this->sig = sig;
        this->sig.device_num = 0;  // Device num is not part of the kernel signature in terms of compiling, instead uses sm_major/minor
        this->use_uint32_flat_index_math = use_uint32_flat_index_math;
    }
    std::string canonical_expr;
    EquationSignature sig;
    bool use_uint32_flat_index_math = false;

    bool operator==(const EquationCacheKey& other) const = default;
};

struct CompiledEquation {
    enum class LaunchKind {
        Flat,
        BroadcastSingle,
        BroadcastGrouped,
        FusedTiledTranspose,
    };

    EquationCacheKey key;
    CUmodule module = nullptr;
    CUfunction kernel = nullptr;
    std::string kernel_name;

    LaunchKind launch_kind = LaunchKind::Flat;
    uint32_t num_broadcast_groups = 0;
    uint32_t elements_per_thread = 1;
    uint32_t tiled_transpose_pack_scalars = 1;
    bool uses_uint32_numel_arg = false;
    bool uses_uint32_tiled_transpose_index_math = true;
    // True only for explicitly marked ragged valuewise kernels. Such kernels
    // compute logical numel from their explicit device partition input and use
    // a grid-stride loop. The source tag is part of the compiled physical
    // contract: full-offset kernels read offsets[B], while scalar-extent kernels
    // read the managed active-count value at [0].
    bool uses_device_runtime_extent = false;
    RaggedRuntimeExtentSource device_runtime_extent_source = RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT;
    // Device-wide resident block count for the standard 256-thread flat launch,
    // stamped from this exact compiled kernel's occupancy. Ragged valuewise
    // kernels use this as their persistent grid-stride launch ceiling so they
    // fully occupy the GPU without launching against unused reserved capacity.
    uint32_t device_runtime_extent_occupancy_grid_blocks = 0;

    // Debug/test metadata for the tiled logical-transpose consumer auto-swizzle path.
    // These are intentionally not consulted by the runtime launcher; they let tests
    // assert that the intended optimized lowering was selected instead of merely
    // asserting that the stage is some generic FusedKernel.
    bool uses_tiled_logical_transpose_consumer = false;
    uint32_t tiled_logical_transpose_slot_bytes = sizeof(unsigned int);
    uint32_t tiled_logical_transpose_dense_packed_input_load_count = 0;
    uint32_t tiled_logical_transpose_vectorized_output_count = 0;

    int deviceNum = 0;
    std::vector<NamedInput::Kind> input_kinds;
    std::vector<DataType> input_dtypes;
    std::vector<DataType> output_dtypes;

    uint64_t numInputs() { return input_kinds.size(); }
    uint64_t numInputs() const { return input_kinds.size(); }
    uint64_t numOutputs() const { return output_dtypes.size(); }

    [[nodiscard]] RaggedPartitionRequirement raggedPartitionRequirement() const noexcept {
        if (!uses_device_runtime_extent) return RaggedPartitionRequirement::NONE;
        return device_runtime_extent_source == RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT
            ? RaggedPartitionRequirement::DEVICE_ACTIVE_COUNT
            : RaggedPartitionRequirement::DEVICE_OFFSETS;
    }

    CompiledEquation() = default;
    CompiledEquation(const CompiledEquation&) = delete;
    CompiledEquation& operator=(const CompiledEquation&) = delete;
    CompiledEquation(CompiledEquation&&) = default;
    CompiledEquation& operator=(CompiledEquation&&) = default;

    ~CompiledEquation() {
        if (module != nullptr) {
            try {
                CU_CHECK(cuModuleUnload(module));
            } catch (...) {
            }
        }
    }
};

struct CompiledReduction {
    const ExprOp op;
    std::vector<uint64_t> reduction_axes;
    std::vector<uint64_t> squeeze_axes;
    const DataType input_dtype;
    const DataType compute_dtype;
    const DataType output_dtype;

    bool operator==(const CompiledReduction& other) const = default;

    CompiledReduction(ExprOp op,
                      std::vector<uint64_t> reduction_axes,
                      std::vector<uint64_t> squeeze_axes,
                      DataType input_dtype,
                      DataType output_dtype,
                      std::optional<DataType> compute_dtype)
        : op(op),
          reduction_axes(std::move(reduction_axes)),
          squeeze_axes(std::move(squeeze_axes)),
          input_dtype(input_dtype),
          compute_dtype(compute_dtype.has_value() ? compute_dtype.value() : output_dtype),
          output_dtype(output_dtype) {
        // Canonical representation: sorted and uniquified
        std::sort(this->reduction_axes.begin(), this->reduction_axes.end());
        // Remove adjacent duplicates:
        this->reduction_axes.erase(std::unique(this->reduction_axes.begin(), this->reduction_axes.end()), this->reduction_axes.end());

        std::sort(this->squeeze_axes.begin(), this->squeeze_axes.end());
        this->squeeze_axes.erase(std::unique(this->squeeze_axes.begin(), this->squeeze_axes.end()), this->squeeze_axes.end());
    }
};

struct CompiledSegmentedReduction {
    ExprOp op = ExprOp::SEGMENTED_REDUCE_SUM;
    DataType input_dtype = DataType::FP32;
    DataType output_dtype = DataType::FP32;
    DataType offset_dtype = DataType::UINT32;
    uint64_t elements_per_value = 1;

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept {
        return RaggedPartitionRequirement::DEVICE_OFFSETS;
    }

    bool operator==(const CompiledSegmentedReduction& other) const = default;

    CompiledSegmentedReduction(ExprOp op,
                               DataType input_dtype,
                               DataType output_dtype,
                               DataType offset_dtype,
                               uint64_t elements_per_value)
        : op(op),
          input_dtype(input_dtype),
          output_dtype(output_dtype),
          offset_dtype(offset_dtype),
          elements_per_value(elements_per_value) {}
};

struct CompiledSegmentedBroadcast {
    DataType input_dtype = DataType::FP32;
    DataType output_dtype = DataType::FP32;
    DataType offset_dtype = DataType::UINT32;
    uint64_t max_output_values = 0;
    uint64_t elements_per_value = 1;
    bool normalize_by_segment_length = false;

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept {
        return RaggedPartitionRequirement::DEVICE_OFFSETS;
    }

    bool operator==(const CompiledSegmentedBroadcast& other) const = default;

    CompiledSegmentedBroadcast(DataType input_dtype,
                               DataType output_dtype,
                               DataType offset_dtype,
                               uint64_t max_output_values,
                               uint64_t elements_per_value,
                               bool normalize_by_segment_length)
        : input_dtype(input_dtype),
          output_dtype(output_dtype),
          offset_dtype(offset_dtype),
          max_output_values(max_output_values),
          elements_per_value(elements_per_value),
          normalize_by_segment_length(normalize_by_segment_length) {}
};

// Static compiler-side contract for one padded ragged sequence value. Runtime
// selects one dense [B,C,1,W] width from a placement-defined family that covers max_values_per_row; compatible
// stages retain this representation across their boundaries.
struct CompiledPaddedRaggedSequenceLayout {
    DataType values_dtype = DataType::FP32;
    DataType offset_dtype = DataType::UINT32;
    uint64_t batch_size = 0;
    uint64_t max_total_values = 0;
    uint64_t max_values_per_row = 0;
    uint64_t channels = 0;

    bool operator==(const CompiledPaddedRaggedSequenceLayout& other) const = default;
};

struct CompiledRaggedConv1dCausal {
    DataType input_dtype = DataType::FP32;
    DataType filter_dtype = DataType::FP32;
    DataType output_dtype = DataType::FP32;
    DataType compute_dtype = DataType::FP32;
    DataType offset_dtype = DataType::UINT32;
    uint64_t batch_size = 0;
    uint64_t max_active_values = 0;
    uint64_t max_values_per_row = 0;
    uint64_t input_channels = 0;
    uint64_t output_channels = 0;
    uint64_t kernel_width = 0;
    uint64_t groups = 1;
    int32_t dilation = 1;
    CompiledPaddedRaggedSequenceLayout padded_input_layout;
    CompiledPaddedRaggedSequenceLayout padded_output_layout;

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept {
        return RaggedPartitionRequirement::HOST_EXTENT | RaggedPartitionRequirement::DEVICE_OFFSETS;
    }

    bool operator==(const CompiledRaggedConv1dCausal& other) const = default;

    CompiledRaggedConv1dCausal(DataType input_dtype,
                               DataType filter_dtype,
                               DataType output_dtype,
                               DataType compute_dtype,
                               DataType offset_dtype,
                               uint64_t batch_size,
                               uint64_t max_active_values,
                               uint64_t max_values_per_row,
                               uint64_t input_channels,
                               uint64_t output_channels,
                               uint64_t kernel_width,
                               uint64_t groups,
                               int32_t dilation)
        : input_dtype(input_dtype),
          filter_dtype(filter_dtype),
          output_dtype(output_dtype),
          compute_dtype(compute_dtype),
          offset_dtype(offset_dtype),
          batch_size(batch_size),
          max_active_values(max_active_values),
          max_values_per_row(max_values_per_row),
          input_channels(input_channels),
          output_channels(output_channels),
          kernel_width(kernel_width),
          groups(groups),
          dilation(dilation),
          padded_input_layout{input_dtype, offset_dtype, batch_size, max_active_values, max_values_per_row, input_channels},
          padded_output_layout{output_dtype, offset_dtype, batch_size, max_active_values, max_values_per_row, output_channels} {}
};

struct CompiledRaggedConv1dCausalBackwardData {
    DataType filter_dtype = DataType::FP32;
    DataType grad_output_dtype = DataType::FP32;
    DataType output_dtype = DataType::FP32;
    DataType compute_dtype = DataType::FP32;
    DataType offset_dtype = DataType::UINT32;
    uint64_t batch_size = 0;
    uint64_t max_active_values = 0;
    uint64_t max_values_per_row = 0;
    uint64_t input_channels = 0;
    uint64_t output_channels = 0;
    uint64_t kernel_width = 0;
    uint64_t groups = 1;
    int32_t dilation = 1;
    CompiledPaddedRaggedSequenceLayout padded_grad_output_layout;
    CompiledPaddedRaggedSequenceLayout padded_output_layout;

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept {
        return RaggedPartitionRequirement::HOST_EXTENT | RaggedPartitionRequirement::DEVICE_OFFSETS;
    }

    bool operator==(const CompiledRaggedConv1dCausalBackwardData& other) const = default;

    CompiledRaggedConv1dCausalBackwardData(DataType filter_dtype,
                                           DataType grad_output_dtype,
                                           DataType output_dtype,
                                           DataType compute_dtype,
                                           DataType offset_dtype,
                                           uint64_t batch_size,
                                           uint64_t max_active_values,
                                           uint64_t max_values_per_row,
                                           uint64_t input_channels,
                                           uint64_t output_channels,
                                           uint64_t kernel_width,
                                           uint64_t groups,
                                           int32_t dilation)
        : filter_dtype(filter_dtype),
          grad_output_dtype(grad_output_dtype),
          output_dtype(output_dtype),
          compute_dtype(compute_dtype),
          offset_dtype(offset_dtype),
          batch_size(batch_size),
          max_active_values(max_active_values),
          max_values_per_row(max_values_per_row),
          input_channels(input_channels),
          output_channels(output_channels),
          kernel_width(kernel_width),
          groups(groups),
          dilation(dilation),
          padded_grad_output_layout{grad_output_dtype,
                                    offset_dtype,
                                    batch_size,
                                    max_active_values,
                                    max_values_per_row,
                                    output_channels},
          padded_output_layout{output_dtype, offset_dtype, batch_size, max_active_values, max_values_per_row, input_channels} {}
};

struct CompiledRaggedConv1dCausalBackwardFilter {
    DataType input_dtype = DataType::FP32;
    DataType grad_output_dtype = DataType::FP32;
    DataType output_dtype = DataType::FP32;
    DataType compute_dtype = DataType::FP32;
    DataType offset_dtype = DataType::UINT32;
    uint64_t batch_size = 0;
    uint64_t max_active_values = 0;
    uint64_t max_values_per_row = 0;
    uint64_t input_channels = 0;
    uint64_t output_channels = 0;
    uint64_t kernel_width = 0;
    uint64_t groups = 1;
    int32_t dilation = 1;
    CompiledPaddedRaggedSequenceLayout padded_input_layout;
    CompiledPaddedRaggedSequenceLayout padded_grad_output_layout;

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept {
        return RaggedPartitionRequirement::HOST_EXTENT | RaggedPartitionRequirement::DEVICE_OFFSETS;
    }

    bool operator==(const CompiledRaggedConv1dCausalBackwardFilter& other) const = default;

    CompiledRaggedConv1dCausalBackwardFilter(DataType input_dtype,
                                             DataType grad_output_dtype,
                                             DataType output_dtype,
                                             DataType compute_dtype,
                                             DataType offset_dtype,
                                             uint64_t batch_size,
                                             uint64_t max_active_values,
                                             uint64_t max_values_per_row,
                                             uint64_t input_channels,
                                             uint64_t output_channels,
                                             uint64_t kernel_width,
                                             uint64_t groups,
                                             int32_t dilation)
        : input_dtype(input_dtype),
          grad_output_dtype(grad_output_dtype),
          output_dtype(output_dtype),
          compute_dtype(compute_dtype),
          offset_dtype(offset_dtype),
          batch_size(batch_size),
          max_active_values(max_active_values),
          max_values_per_row(max_values_per_row),
          input_channels(input_channels),
          output_channels(output_channels),
          kernel_width(kernel_width),
          groups(groups),
          dilation(dilation),
          padded_input_layout{input_dtype, offset_dtype, batch_size, max_active_values, max_values_per_row, input_channels},
          padded_grad_output_layout{grad_output_dtype,
                                    offset_dtype,
                                    batch_size,
                                    max_active_values,
                                    max_values_per_row,
                                    output_channels} {}
};

struct CompiledScan {
    const ScanOp op;
    const ScanMode mode;
    const uint64_t axis;
    const bool reverse;
    const bool segmented_by_offsets;
    const DataType input_dtype;
    const DataType output_dtype;
    const std::optional<DataType> offset_dtype;

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept {
        return segmented_by_offsets ? RaggedPartitionRequirement::DEVICE_OFFSETS : RaggedPartitionRequirement::NONE;
    }

    bool operator==(const CompiledScan& other) const = default;

    CompiledScan(ScanOp op,
                 ScanMode mode,
                 uint64_t axis,
                 bool reverse,
                 bool segmented_by_offsets,
                 DataType input_dtype,
                 DataType output_dtype,
                 std::optional<DataType> offset_dtype = std::nullopt)
        : op(op),
          mode(mode),
          axis(axis),
          reverse(reverse),
          segmented_by_offsets(segmented_by_offsets),
          input_dtype(input_dtype),
          output_dtype(output_dtype),
          offset_dtype(offset_dtype) {}
};


struct CompiledScanMinMaxBackward {
    const ScanOp value_op;
    const ScanMode mode;
    const uint64_t axis;
    const bool reverse;
    const bool segmented_by_offsets;
    const DataType input_dtype;
    const DataType grad_output_dtype;
    const DataType output_dtype;
    const std::optional<DataType> offset_dtype;

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept {
        return segmented_by_offsets ? RaggedPartitionRequirement::DEVICE_OFFSETS : RaggedPartitionRequirement::NONE;
    }

    bool operator==(const CompiledScanMinMaxBackward& other) const = default;

    CompiledScanMinMaxBackward(ScanOp value_op,
                               ScanMode mode,
                               uint64_t axis,
                               bool reverse,
                               bool segmented_by_offsets,
                               DataType input_dtype,
                               DataType grad_output_dtype,
                               DataType output_dtype,
                               std::optional<DataType> offset_dtype = std::nullopt)
        : value_op(value_op),
          mode(mode),
          axis(axis),
          reverse(reverse),
          segmented_by_offsets(segmented_by_offsets),
          input_dtype(input_dtype),
          grad_output_dtype(grad_output_dtype),
          output_dtype(output_dtype),
          offset_dtype(offset_dtype) {}
};

struct CompiledSoftmax {
    const cudnnSoftmaxAlgorithm_t algorithm;
    const cudnnSoftmaxMode_t mode;
    const DataType input_dtype;
    const DataType output_dtype;
    const bool backward;
    const uint32_t ragged_offsets_input_slot;
    const uint64_t ragged_batch_size;
    const uint64_t ragged_max_active_values;
    const uint64_t ragged_elements_per_value;

    [[nodiscard]] bool isRagged() const noexcept { return ragged_offsets_input_slot != UINT32_MAX; }
    [[nodiscard]] RaggedPartitionRequirement raggedPartitionRequirement() const noexcept {
        return isRagged() ? RaggedPartitionRequirement::HOST_EXTENT : RaggedPartitionRequirement::NONE;
    }

    bool operator==(const CompiledSoftmax& other) const = default;

    CompiledSoftmax(cudnnSoftmaxAlgorithm_t algorithm,
                    cudnnSoftmaxMode_t mode,
                    DataType input_dtype,
                    DataType output_dtype,
                    bool backward = false,
                    uint32_t ragged_offsets_input_slot = UINT32_MAX,
                    uint64_t ragged_batch_size = 0,
                    uint64_t ragged_max_active_values = 0,
                    uint64_t ragged_elements_per_value = 0)
        : algorithm(algorithm),
          mode(mode),
          input_dtype(input_dtype),
          output_dtype(output_dtype),
          backward(backward),
          ragged_offsets_input_slot(ragged_offsets_input_slot),
          ragged_batch_size(ragged_batch_size),
          ragged_max_active_values(ragged_max_active_values),
          ragged_elements_per_value(ragged_elements_per_value) {}
};

struct CompiledArgMinMax {
    const ExprOp op;
    std::vector<uint64_t> reduction_axes;
    std::vector<uint64_t> squeeze_axes;
    const DataType input_dtype;
    const DataType output_dtype;
    const DataType compute_dtype;

    bool operator==(const CompiledArgMinMax& other) const = default;

    CompiledArgMinMax(ExprOp op,
                      std::vector<uint64_t> reduction_axes,
                      std::vector<uint64_t> squeeze_axes,
                      DataType input_dtype,
                      DataType output_dtype,
                      std::optional<DataType> compute_dtype)
        : op(op),
          reduction_axes(std::move(reduction_axes)),
          squeeze_axes(std::move(squeeze_axes)),
          input_dtype(input_dtype),
          output_dtype(output_dtype),
          compute_dtype(compute_dtype.has_value() ? compute_dtype.value() : DataType::FP32) {
        std::sort(this->reduction_axes.begin(), this->reduction_axes.end());
        this->reduction_axes.erase(std::unique(this->reduction_axes.begin(), this->reduction_axes.end()), this->reduction_axes.end());

        std::sort(this->squeeze_axes.begin(), this->squeeze_axes.end());
        this->squeeze_axes.erase(std::unique(this->squeeze_axes.begin(), this->squeeze_axes.end()), this->squeeze_axes.end());
    }
};

struct CompiledReduceMinMaxBackward {
    const ExprOp op;
    std::vector<uint64_t> reduction_axes;
    std::vector<uint64_t> squeeze_axes;
    const DataType input_dtype;
    const DataType grad_output_dtype;
    const DataType output_dtype;
    const DataType compute_dtype;
    const bool segmented_by_offsets;
    const std::optional<DataType> offset_dtype;

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept {
        return segmented_by_offsets ? RaggedPartitionRequirement::DEVICE_OFFSETS : RaggedPartitionRequirement::NONE;
    }

    bool operator==(const CompiledReduceMinMaxBackward& other) const = default;

    CompiledReduceMinMaxBackward(ExprOp op,
                                 std::vector<uint64_t> reduction_axes,
                                 std::vector<uint64_t> squeeze_axes,
                                 DataType input_dtype,
                                 DataType grad_output_dtype,
                                 DataType output_dtype,
                                 std::optional<DataType> compute_dtype,
                                 std::optional<DataType> offset_dtype = std::nullopt)
        : op(op),
          reduction_axes(std::move(reduction_axes)),
          squeeze_axes(std::move(squeeze_axes)),
          input_dtype(input_dtype),
          grad_output_dtype(grad_output_dtype),
          output_dtype(output_dtype),
          compute_dtype(compute_dtype.has_value() ? compute_dtype.value() : DataType::FP32),
          segmented_by_offsets(offset_dtype.has_value()),
          offset_dtype(offset_dtype) {
        std::sort(this->reduction_axes.begin(), this->reduction_axes.end());
        this->reduction_axes.erase(std::unique(this->reduction_axes.begin(), this->reduction_axes.end()), this->reduction_axes.end());

        std::sort(this->squeeze_axes.begin(), this->squeeze_axes.end());
        this->squeeze_axes.erase(std::unique(this->squeeze_axes.begin(), this->squeeze_axes.end()), this->squeeze_axes.end());
    }
};

struct CompiledConvolution {
    const bool is_3d;
    const ConvolutionSpatial2d spatial_2d;
    const ConvolutionSpatial3d spatial_3d;
    const uint64_t groups;
    const DataType input_dtype;
    const DataType filter_dtype;
    const DataType output_dtype;
    const DataType compute_dtype;

    bool operator==(const CompiledConvolution& other) const = default;

    CompiledConvolution(ConvolutionSpatial2d spatial_2d,
                        DataType input_dtype,
                        DataType filter_dtype,
                        DataType output_dtype,
                        std::optional<DataType> compute_dtype,
                        uint64_t groups = 1)
        : is_3d(false),
          spatial_2d(spatial_2d),
          spatial_3d(),
          groups(groups),
          input_dtype(input_dtype),
          filter_dtype(filter_dtype),
          output_dtype(output_dtype),
          compute_dtype(compute_dtype.has_value() ? compute_dtype.value() : DataType::FP32) {}

    CompiledConvolution(ConvolutionSpatial3d spatial_3d,
                        DataType input_dtype,
                        DataType filter_dtype,
                        DataType output_dtype,
                        std::optional<DataType> compute_dtype,
                        uint64_t groups = 1)
        : is_3d(true),
          spatial_2d(),
          spatial_3d(spatial_3d),
          groups(groups),
          input_dtype(input_dtype),
          filter_dtype(filter_dtype),
          output_dtype(output_dtype),
          compute_dtype(compute_dtype.has_value() ? compute_dtype.value() : DataType::FP32) {}
};

struct CompiledConvolutionBackward {
    const ExprOp op;
    const ConvolutionSpatial2d spatial_2d;
    const ConvolutionSpatial3d spatial_3d;
    const uint64_t groups;
    const DataType input_dtype;
    const DataType grad_output_dtype;
    const DataType output_dtype;
    const DataType compute_dtype;
    const std::vector<uint64_t> explicit_output_dims;

    bool operator==(const CompiledConvolutionBackward& other) const = default;

    CompiledConvolutionBackward(ExprOp op,
                                ConvolutionSpatial2d spatial_2d,
                                DataType input_dtype,
                                DataType grad_output_dtype,
                                DataType output_dtype,
                                std::optional<DataType> compute_dtype,
                                std::vector<uint64_t> explicit_output_dims = {},
                                uint64_t groups = 1)
        : op(op),
          spatial_2d(spatial_2d),
          spatial_3d(),
          groups(groups),
          input_dtype(input_dtype),
          grad_output_dtype(grad_output_dtype),
          output_dtype(output_dtype),
          compute_dtype(compute_dtype.has_value() ? compute_dtype.value() : DataType::FP32),
          explicit_output_dims(std::move(explicit_output_dims)) {}

    CompiledConvolutionBackward(ExprOp op,
                                ConvolutionSpatial3d spatial_3d,
                                DataType input_dtype,
                                DataType grad_output_dtype,
                                DataType output_dtype,
                                std::optional<DataType> compute_dtype,
                                std::vector<uint64_t> explicit_output_dims = {},
                                uint64_t groups = 1)
        : op(op),
          spatial_2d(),
          spatial_3d(spatial_3d),
          groups(groups),
          input_dtype(input_dtype),
          grad_output_dtype(grad_output_dtype),
          output_dtype(output_dtype),
          compute_dtype(compute_dtype.has_value() ? compute_dtype.value() : DataType::FP32),
          explicit_output_dims(std::move(explicit_output_dims)) {}
};

struct CompiledMatmul {
    const ExprOp op;
    const bool transpose_lhs;
    const bool transpose_rhs;
    const bool transpose_aux;
    const double alpha;
    const double beta;
    const uint32_t alpha_input_slot;
    const uint32_t beta_input_slot;
    // Retained as the promoted/common input dtype for older code paths and diagnostics.
    const DataType input_dtype;
    const DataType lhs_dtype;
    const DataType rhs_dtype;
    const DataType aux_dtype;
    const DataType output_dtype;
    const DataType compute_dtype;
    const MatmulEpilogue epilogue;
    const MatmulBackwardEpilogue backward_epilogue;
    const uint32_t epilogue_aux_input_slot;
    const bool forward_epilogue_aux;
    const MatmulPackedRowBinding packed_row_binding;
    const uint64_t packed_row_capacity;
    const uint32_t ragged_offsets_input_slot;
    const uint64_t ragged_batch_size;
    const std::optional<DataType> epilogue_aux_dtype;
    const std::optional<DataType> bgrad_output_dtype;
    // ExprNode::matmul_column_groups: 1, or the groups of a packed-row MATMUL by column group.
    const uint32_t column_groups;

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept {
        return ragged_offsets_input_slot != UINT32_MAX ? RaggedPartitionRequirement::HOST_EXTENT
                                                       : RaggedPartitionRequirement::NONE;
    }

    bool operator==(const CompiledMatmul& other) const = default;

    CompiledMatmul(ExprOp op,
                   bool transpose_lhs,
                   bool transpose_rhs,
                   bool transpose_aux,
                   double alpha,
                   double beta,
                   uint32_t alpha_input_slot,
                   uint32_t beta_input_slot,
                   DataType input_dtype,
                   DataType lhs_dtype,
                   DataType rhs_dtype,
                   DataType aux_dtype,
                   DataType output_dtype,
                   std::optional<DataType> compute_dtype,
                   MatmulEpilogue epilogue = MatmulEpilogue::Default,
                   MatmulBackwardEpilogue backward_epilogue = MatmulBackwardEpilogue::Default,
                   uint32_t epilogue_aux_input_slot = UINT32_MAX,
                   MatmulPackedRowBinding packed_row_binding = MatmulPackedRowBinding::None,
                   uint64_t packed_row_capacity = 0,
                   uint32_t ragged_offsets_input_slot = UINT32_MAX,
                   uint64_t ragged_batch_size = 0,
                   std::optional<DataType> epilogue_aux_dtype = std::nullopt,
                   std::optional<DataType> bgrad_output_dtype = std::nullopt,
                   // Keep newly-added optional arguments at the end: tests and downstream code use this constructor positionally.
                   bool forward_epilogue_aux = false,
                   uint32_t column_groups = 1)
        : op(op),
          transpose_lhs(transpose_lhs),
          transpose_rhs(transpose_rhs),
          transpose_aux(transpose_aux),
          alpha(alpha),
          beta(beta),
          alpha_input_slot(alpha_input_slot),
          beta_input_slot(beta_input_slot),
          input_dtype(input_dtype),
          lhs_dtype(lhs_dtype),
          rhs_dtype(rhs_dtype),
          aux_dtype(aux_dtype),
          output_dtype(output_dtype),
          compute_dtype(compute_dtype.has_value() ? compute_dtype.value() : output_dtype),
          epilogue(epilogue),
          backward_epilogue(backward_epilogue),
          epilogue_aux_input_slot(epilogue_aux_input_slot),
          forward_epilogue_aux(forward_epilogue_aux),
          packed_row_binding(packed_row_binding),
          packed_row_capacity(packed_row_capacity),
          ragged_offsets_input_slot(ragged_offsets_input_slot),
          ragged_batch_size(ragged_batch_size),
          epilogue_aux_dtype(epilogue_aux_dtype),
          bgrad_output_dtype(bgrad_output_dtype),
          column_groups(column_groups) {}
};

}  // namespace ThorImplementation

inline void hashCombine(std::size_t& seed, std::size_t value) { seed ^= value + 0x9e3779b9 + (seed << 6) + (seed >> 2); }

namespace std {
template <>
struct hash<ThorImplementation::EquationSignature> {
    size_t operator()(const ThorImplementation::EquationSignature& s) const noexcept {
        size_t h = 0;
        hashCombine(h, std::hash<uint32_t>{}(s.num_inputs));
        hashCombine(h, std::hash<int>{}(s.sm_major));
        hashCombine(h, std::hash<int>{}(s.sm_minor));
        hashCombine(h, std::hash<int>{}(s.device_num));
        hashCombine(h, std::hash<unsigned int>{}(s.stochastic_rounding));
        return h;
    }
};

template <>
struct hash<ThorImplementation::EquationCacheKey> {
    std::size_t operator()(const ThorImplementation::EquationCacheKey& k) const noexcept {
        std::size_t h = std::hash<std::string>{}(k.canonical_expr);
        hashCombine(h, std::hash<ThorImplementation::EquationSignature>{}(k.sig));
        hashCombine(h, std::hash<bool>{}(k.use_uint32_flat_index_math));
        return h;
    }
};

}  // namespace std

#pragma once

#include <limits>
#include <memory>
#include <optional>

#include <iostream>
#include <variant>
#include <utility>

#include "CudaHelpers.h"
#include "DeepLearning/Implementation/Tensor/StridedSpan.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/CudaDriver/LoadedCudaModule.h"
#include "Utilities/Expression/CompiledStagePayload.h"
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

// One loaded fused kernel. EquationCompiler caches these by the kernel's emitted CUDA source, the target arch, the
// device and the compile flags (EquationCompilerNvrtc.cpp), so every stage that emits the same source on the same
// device shares one module however its graph was built.
struct FusedKernelBinary {
    LoadedCudaModule module;
    CUfunction kernel = nullptr;
};

struct CompiledEquation : public CompiledStagePayload {
    enum class LaunchKind {
        Flat,
        BroadcastSingle,
        BroadcastGrouped,
        FusedTiledTranspose,
    };

    // Null for a broadcast stage that is compiled at stamp time, when its output dimensions are known.
    std::shared_ptr<const FusedKernelBinary> binary;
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

    // A stage whose broadcast groups cannot share one launch: one compiled launch per group, each writing the stage
    // outputs listed with it, run in order on the same stream (EquationRunner). A transpose that moves data is read
    // through shared-memory tiles over one grid of one output shape, so a stage with such a transpose and outputs of
    // several shapes is launched a group at a time. Empty for every other equation; when set, this equation's own
    // kernel is unused and its inputs and outputs are the whole stage's.
    struct GroupLaunch {
        std::shared_ptr<CompiledEquation> equation;
        std::vector<uint32_t> output_indices;
    };
    std::vector<GroupLaunch> group_launches;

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

    // Whether a flat kernel with 32-bit index math (uses_uint32_numel_arg) can run max_numel elements. Its threads
    // compute packet bases (idx * elements_per_thread) and end tests (base + elements_per_thread <= numel) in 32 bits,
    // and the launch's threads run past the end: a dense launch by up to one block (256 threads) and the end packet, a
    // ragged grid-stride loop by one stride (its occupancy grid). Those values must stay below 2^32 too, or a base wraps
    // to a small index and passes the end test. The 64-bit kernel covers everything closer to 2^32.
    [[nodiscard]] bool fitsUInt32IndexMath(uint64_t max_numel) const {
        const uint64_t threads_past_end =
            257ULL + (uses_device_runtime_extent ? static_cast<uint64_t>(device_runtime_extent_occupancy_grid_blocks) * 256ULL : 0ULL);
        const uint64_t headroom = threads_past_end * static_cast<uint64_t>(elements_per_thread == 0 ? 1u : elements_per_thread);
        const uint64_t limit = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
        return max_numel <= limit && headroom <= limit - max_numel;
    }

    uint64_t numInputs() { return input_kinds.size(); }
    uint64_t numInputs() const { return input_kinds.size(); }
    uint64_t numOutputs() const { return output_dtypes.size(); }

    [[nodiscard]] RaggedPartitionRequirement raggedPartitionRequirement() const noexcept override {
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

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    void addStageParameterFans(StageParameterFanContext& context) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] bool stageInputTakesStridedSpan(const CompiledExecutionStage& stage,
                                                  size_t input_idx,
                                                  const StridedSpan& span) const override;
    // Every pointwise expression opts in (StageFusion.cpp).
    [[nodiscard]] StageFusion stageFusion(const CompiledExecutionStage& stage,
                                          const std::vector<StageFusionTensor>& inputs,
                                          const std::vector<StageFusionTensor>& outputs) const override;
    void stampStage(StageStampRequest& request) const override;
};

}  // namespace ThorImplementation

inline void hashCombine(std::size_t& seed, std::size_t value) { seed ^= value + 0x9e3779b9 + (seed << 6) + (seed >> 2); }

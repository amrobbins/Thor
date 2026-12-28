#pragma once

#include <optional>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "DeepLearning/Implementation/Tensor/TensorDescriptor.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/StampedEquation.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace ThorImplementation {

// The kernel form a fused stage is emitted in, and the launch that form needs. CudaSourceEmitter chooses it once
// (selectFlatForm / selectBroadcastForm). The emitters dispatch on `form` with an exhaustive switch and take their
// packet width from `elements_per_thread`; EquationCompiler fills the compiled launch from the same selection. So the
// emitted kernel and its launch geometry come from one decision and cannot drift apart.
enum class FusedKernelForm : uint8_t {
    FlatScalar,
    FlatWideScalar,
    FlatVector2,
    FlatTiledTranspose,
    BroadcastScalar,
    BroadcastVector2,
    BroadcastWideScalar,
    BroadcastWideVector,
    BroadcastRopePair,
    // One thread per element of the views whose gradients tile their source (viewTilingRowsPlan).
    BroadcastViewTilingRows,
    BroadcastIndexMapped,
    BroadcastTiledTranspose,
    BroadcastTiledLogicalTransposeConsumer,
    // A logical transpose the tiled consumer cannot take: emission refuses it with an explanation.
    BroadcastUnsupportedLogicalTranspose,
};

struct FusedKernelFormSelection {
    FusedKernelForm form = FusedKernelForm::FlatScalar;
    // Logical values each thread owns; the launch covers numel / elements_per_thread threads.
    uint32_t elements_per_thread = 1;
    // FlatVector2, BroadcastVector2 and BroadcastWideVector: the packed storage and compute dtypes.
    DataType vector_storage_dtype = DataType::FP32;
    DataType vector_compute_dtype = DataType::FP32;
    // BroadcastRopePair: the RoPE node each thread evaluates one pair of.
    uint32_t rope_node = UINT32_MAX;

    CompiledEquation::LaunchKind launch_kind = CompiledEquation::LaunchKind::Flat;
    uint32_t num_broadcast_groups = 0;
    uint32_t tiled_transpose_pack_scalars = 1;
    // Flat kernels: the index type the kernel is emitted with (the caller's choice).
    bool use_uint32_index_math = true;
    bool uses_uint32_numel_arg = false;
    bool uses_uint32_tiled_transpose_index_math = true;
    // A flat stage that needs output coordinates or contains a strided view. EquationCompiler compiles it at stamp
    // time through the specialized-broadcast path; `form` is still what emitFlat would emit for it.
    bool compiled_at_stamp = false;
};

class CudaSourceEmitter {
   public:
    static std::string emitFlat(const PhysicalExpression& expr, const std::string& kernel_name, bool use_uint32_index_math = true);
    static std::string emitFlat(const PhysicalExecutionStage& stage, const std::string& kernel_name, bool use_uint32_index_math = true);
    static std::string emitFlat(const PhysicalExecutionStage& stage, const FusedKernelFormSelection& selection, const std::string& kernel_name);
    static FusedKernelFormSelection selectFlatForm(const PhysicalExecutionStage& stage, bool use_uint32_index_math = true);

    static std::string emitSpecializedBroadcast(const CompiledExecutionStage& stage,
                                                const std::vector<SpecializedBroadcastGroup>& groups,
                                                const std::string& kernel_name);
    static std::string emitSpecializedBroadcast(const CompiledExecutionStage& stage,
                                                const std::vector<SpecializedBroadcastGroup>& groups,
                                                const FusedKernelFormSelection& selection,
                                                const std::string& kernel_name);
    static FusedKernelFormSelection selectBroadcastForm(const CompiledExecutionStage& stage,
                                                        const std::vector<SpecializedBroadcastGroup>& groups);
    static bool specializedBroadcastUsesUInt32IndexMath(const std::vector<SpecializedBroadcastGroup>& groups);
    static uint32_t specializedBroadcastElementsPerThread(const CompiledExecutionStage& stage,
                                                          const std::vector<SpecializedBroadcastGroup>& groups);
    static bool specializedBroadcastUsesTiledLogicalTransposeConsumerLaunch(const CompiledExecutionStage& stage,
                                                                            const std::vector<SpecializedBroadcastGroup>& groups);
    // Whether the stage is launched one broadcast group at a time (CompiledEquation::group_launches): it has outputs of
    // several shapes and a transpose that moves data, which the tiled consumer reads on one grid of one shape.
    static bool broadcastGroupsNeedSeparateLaunches(const CompiledExecutionStage& stage,
                                                    const std::vector<SpecializedBroadcastGroup>& groups);
    static uint32_t tiledLogicalTransposeConsumerSlotBytes(const CompiledExecutionStage& stage,
                                                           const std::vector<SpecializedBroadcastGroup>& groups);
    static uint32_t tiledLogicalTransposeConsumerPackScalars(const CompiledExecutionStage& stage,
                                                             const std::vector<SpecializedBroadcastGroup>& groups);
    static uint32_t tiledLogicalTransposeConsumerDensePackedInputLoadCount(const CompiledExecutionStage& stage,
                                                                           const std::vector<SpecializedBroadcastGroup>& groups);
    static uint32_t tiledLogicalTransposeConsumerVectorizedOutputCount(const CompiledExecutionStage& stage,
                                                                       const std::vector<SpecializedBroadcastGroup>& groups);

    static std::optional<DataType> getVectorizedStageStorageDType(const PhysicalExecutionStage& stage);
    static std::optional<DataType> getVectorizedStageStorageDType(const CompiledExecutionStage& stage);

    // The fused fast-path gate is deliberately independent from the emitter-selection helpers below.
    // These queries classify only ordinary, benchmark-ordained fast-path shapes.
    // EquationCompiler compares the selected launch width against the returned minimum
    // and fails compilation if a future dispatch change silently narrows an eligible
    // stage. std::nullopt means the case is intentionally outside the gate (for
    // example genuine gathers/scatters, awkward broadcast cycles, transposes, or
    // unbenchmarked dtype/layout combinations).
    static std::optional<uint32_t> fusedGateRequiredFlatElementsPerThread(const PhysicalExecutionStage& stage);
    static std::optional<uint32_t> fusedGateRequiredSpecializedBroadcastElementsPerThread(
        const CompiledExecutionStage& stage, const std::vector<SpecializedBroadcastGroup>& groups);

    // selectFlatForm(stage).elements_per_thread and selectBroadcastForm(stage, groups).elements_per_thread.
    static uint32_t flatElementsPerThread(const PhysicalExecutionStage& stage);
    static uint32_t tiledTransposePackScalars(const PhysicalExecutionStage& stage);
    static uint32_t tiledTransposePackScalars(const CompiledExecutionStage& stage);

    static std::string ref(uint32_t idx);

    // A pointwise expression as statements for another kernel: one declaration per node the output reads, named with
    // `suffix`, and the output as an FP32 C++ expression. input_slot_value gives the C++ value of each input slot (in the
    // slot's resolved dtype); index, where given, the element's (a dropout, which needs it, is refused without). expr must be dtype-resolved and pointwise (DirectConv1dEpilogue checks the ops).
    struct ScalarFragment {
        std::vector<std::string> statements;
        std::string result;
    };
    static ScalarFragment emitScalarFragment(const PhysicalExpression& expr,
                                             uint32_t output_node,
                                             const std::function<std::string(uint32_t)>& input_slot_value,
                                             const std::string& suffix,
                                             const std::string& index = {});
};

// One FP32 value's unary / binary op as the fused kernels write it (CudaSourceEmitterNodes.cpp). Kernels built outside
// the fused emitter (the sparse row update) use these, so an op means the same thing everywhere.
std::string emitFp32UnaryComputeExpr(ExprOp op, const std::string& x);
std::string emitFp32BinaryComputeExpr(ExprOp op, const std::string& a, const std::string& b);

}  // namespace ThorImplementation

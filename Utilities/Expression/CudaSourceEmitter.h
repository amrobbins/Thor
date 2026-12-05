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

class CudaSourceEmitter {
   public:
    static std::string emitFlat(const PhysicalExpression& expr, const std::string& kernel_name, bool use_uint32_index_math = true);
    static std::string emitFlat(const PhysicalExecutionStage& stage, const std::string& kernel_name, bool use_uint32_index_math = true);

    static std::string emitPaddedRaggedPointwise(
        const PhysicalExecutionStage& stage,
        const std::vector<PaddedRaggedPointwiseInputAccess>& input_access,
        uint64_t batch_size,
        uint64_t channels,
        const std::string& kernel_name);

    static std::string emitSpecializedBroadcast(const CompiledExecutionStage& stage,
                                                const std::vector<SpecializedBroadcastGroup>& groups,
                                                const std::string& kernel_name);
    static bool specializedBroadcastUsesUInt32IndexMath(const std::vector<SpecializedBroadcastGroup>& groups);
    static uint32_t specializedBroadcastElementsPerThread(const CompiledExecutionStage& stage,
                                                          const std::vector<SpecializedBroadcastGroup>& groups);
    static bool specializedBroadcastUsesTiledLogicalTransposeConsumerLaunch(const CompiledExecutionStage& stage,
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

    // FUSED-GATE is deliberately independent from the emitter-selection helpers below.
    // These queries classify only ordinary, benchmark-ordained fast-path shapes.
    // EquationCompiler compares the selected launch width against the returned minimum
    // and fails compilation if a future dispatch change silently narrows an eligible
    // stage. std::nullopt means the case is intentionally outside the gate (for
    // example genuine gathers/scatters, awkward broadcast cycles, transposes, or
    // unbenchmarked dtype/layout combinations).
    static std::optional<uint32_t> fusedGateRequiredFlatElementsPerThread(const PhysicalExecutionStage& stage);
    static std::optional<uint32_t> fusedGateRequiredSpecializedBroadcastElementsPerThread(
        const CompiledExecutionStage& stage, const std::vector<SpecializedBroadcastGroup>& groups);

    static uint32_t flatElementsPerThread(const PhysicalExecutionStage& stage);
    static uint32_t tiledTransposePackScalars(const PhysicalExecutionStage& stage);
    static uint32_t tiledTransposePackScalars(const CompiledExecutionStage& stage);

    static std::string ref(uint32_t idx);

    // A pointwise expression as statements for another kernel: one declaration per node the output reads, named with
    // `suffix`, and the output as an FP32 C++ expression. input_slot_value gives the C++ value of each input slot (in the
    // slot's resolved dtype). expr must be dtype-resolved and pointwise (DirectConv1dEpilogue checks the ops).
    struct ScalarFragment {
        std::vector<std::string> statements;
        std::string result;
    };
    static ScalarFragment emitScalarFragment(const PhysicalExpression& expr,
                                             uint32_t output_node,
                                             const std::function<std::string(uint32_t)>& input_slot_value,
                                             const std::string& suffix);
};

}  // namespace ThorImplementation

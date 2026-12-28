#pragma once

// The einsum stage family (Expression::einsum): its compiled payload and its stamped stages. A forward stage runs the
// einsum the Einsum layer runs (Einsum::stamp, the plan of EinsumPlanner lowered into its own StampedExecutionPlan); a
// backward stage runs the layer's backward for one operand (StampedEinsumOperandBackward). Both are planned when
// stamped, with the operands' dims. Compiling (compileEinsumStage), the stamped stages' definitions and the stamp
// function are EinsumStage.cpp.
//
// Einsum takes its operands in one dtype (FP32, FP16 or BF16) and writes its result in it. An operand in another dtype
// is converted before the einsum, and a result asked for in another dtype after it, by small cast plans the stage runs
// beside the einsum.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CompiledStagePayload.h"
#include "Utilities/Expression/StampedStage.h"

namespace ThorImplementation {

class StampedEinsum;
class StampedEinsumOperandBackward;
class StampedExecutionPlan;
struct PhysicalExpression;

struct CompiledEinsum : public CompiledStagePayload {
    std::string equation;
    // An operand's gradient (EINSUM_BACKWARD), of the forward operand operand_index.
    bool backward = false;
    uint32_t operand_index = UINT32_MAX;
    // The stage inputs' dtypes, in order: the operands; for a backward, dOutput then the forward's operands.
    std::vector<DataType> operand_dtypes;
    // The dtype the einsum runs in: the forward operands' promoted dtype (FP32, FP16 or BF16).
    DataType einsum_dtype = DataType::FP32;
    // The stage's output dtype: the result, or the operand's gradient.
    DataType output_dtype = DataType::FP32;

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    void checkStageArity(const CompiledExecutionStage& stage) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    void stampStage(StageStampRequest& request) const override;
};

// The stage's payload from its local expression (buildEinsumStage): one INPUT per stage input, then the einsum node.
[[nodiscard]] std::shared_ptr<CompiledEinsum> compileEinsumStage(const PhysicalExpression& expr);

// What both einsum stages share: the cast plans around the einsum.
class StampedEinsumStageBase : public StampedStage {
   public:
    [[nodiscard]] uint32_t gpuNum() const override { return output.getPlacement().getDeviceNum(); }
    // The einsum's plans hold the stamping stream's plan temporaries and its cuBLASLt workspace binding; keep the stage
    // on that stream, as a cuDNN convolution stage is.
    [[nodiscard]] bool requiresStampedStream() const override { return true; }
    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override;
    void privatizeScratchForGraphCapture() const override;

    [[nodiscard]] Tensor getOutputTensor() const { return output; }
    // The cast plans around the einsum: operands converted before it, the result after it.
    [[nodiscard]] size_t conversionPlanCount() const { return before.size() + after.size(); }

   protected:
    // equation, operands: the stage's own, before what is not in the einsum's dtype is converted.
    StampedEinsumStageBase(std::string equation,
                           std::vector<Tensor> operands,
                           std::vector<std::shared_ptr<StampedExecutionPlan>> before,
                           std::vector<std::shared_ptr<StampedExecutionPlan>> after,
                           Tensor output);

    void runBefore(Stream& run_stream) const;
    void runAfter(Stream& run_stream) const;
    virtual void privatizeEinsumScratch() const = 0;

    std::string equation;
    std::vector<Tensor> operands;
    std::vector<std::shared_ptr<StampedExecutionPlan>> before;
    std::vector<std::shared_ptr<StampedExecutionPlan>> after;
    Tensor output;
};

class StampedEinsumStage final : public StampedEinsumStageBase {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::Einsum;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }

    StampedEinsumStage(std::shared_ptr<StampedEinsum> einsum,
                       std::string equation,
                       std::vector<Tensor> operands,
                       std::vector<std::shared_ptr<StampedExecutionPlan>> before,
                       std::vector<std::shared_ptr<StampedExecutionPlan>> after,
                       Tensor output);

    void runOn(Stream& run_stream) const override;

    // The einsum the stage runs (its execution path, its stages), as Einsum::stamp gave it.
    [[nodiscard]] const StampedEinsum& getEinsum() const { return *einsum; }

   private:
    void privatizeEinsumScratch() const override;

    std::shared_ptr<StampedEinsum> einsum;
};

class StampedEinsumBackwardStage final : public StampedEinsumStageBase {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::EinsumBackward;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }

    StampedEinsumBackwardStage(std::shared_ptr<StampedEinsumOperandBackward> backward,
                               std::string equation,
                               std::vector<Tensor> operands,
                               std::vector<std::shared_ptr<StampedExecutionPlan>> before,
                               std::vector<std::shared_ptr<StampedExecutionPlan>> after,
                               Tensor output);

    void runOn(Stream& run_stream) const override;

    [[nodiscard]] const StampedEinsumOperandBackward& getBackward() const { return *backward; }

   private:
    void privatizeEinsumScratch() const override;

    std::shared_ptr<StampedEinsumOperandBackward> backward;
};

}  // namespace ThorImplementation

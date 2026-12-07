#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "DeepLearning/Implementation/Tensor/DataType.h"
#include "Utilities/TensorOperations/Ragged/RaggedPartitionRequirement.h"

namespace ThorImplementation {

struct CompiledExecutionStage;
struct StageLogicalByteTally;
struct StageParameterFanContext;

// What a compiled execution stage asks of the compiled operation it holds (CompiledExecutionStage::payload). Each kind
// of stage has one payload class, which answers for that kind.
struct CompiledStagePayload {
    virtual ~CompiledStagePayload() = default;

    // The dtype of stage.outputs[output_idx]; the stage has checked the index. Defined beside the stage's other
    // per-kind answers (FusedEquation.cpp).
    [[nodiscard]] virtual DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const = 0;

    // The dims of stage.outputs[output_idx] for these input dims; the caller has checked the index.
    [[nodiscard]] virtual std::vector<uint64_t> stageOutputDims(
        const CompiledExecutionStage& stage,
        size_t output_idx,
        const std::vector<std::vector<uint64_t>>& stage_input_dims) const = 0;

    // Throws when the stage's input or output count is not one its kind can have (FusedEquation::getOutputShapes
    // checks this before it asks for the output dims). By default any count is accepted.
    virtual void checkStageArity(const CompiledExecutionStage& stage) const { (void)stage; }

    // Adds the initializer fans this stage implies for the parameters it reads (FusedEquation::getParameterFanOverrides;
    // context is defined there). By default a stage implies none.
    virtual void addStageParameterFans(StageParameterFanContext& context) const { (void)context; }

    // The stage's FLOPs for these input dims, as the fixed-shape telemetry counts them. A ragged stage counts full
    // capacity here and reports its active work once stamped.
    [[nodiscard]] virtual uint64_t stageFlops(const CompiledExecutionStage& stage,
                                              const std::vector<std::vector<uint64_t>>& stage_input_dims) const = 0;

    // The logical tensor bytes of a dedicated (not fused) stage, counted into tally (FusedEquation.cpp), which holds
    // the stage, its input dims and dtypes. By default the stage's tensor operands are reads and its outputs are
    // writes; a stage that reads less, or whose count needs the runtime extent (then 0 here), says so.
    [[nodiscard]] virtual uint64_t stageLogicalBytes(StageLogicalByteTally& tally) const;

    // The row-partition information the stage reads when it runs on ragged input.
    [[nodiscard]] virtual RaggedPartitionRequirement raggedPartitionRequirement() const noexcept {
        return RaggedPartitionRequirement::NONE;
    }

    // A payload class's defaulted comparison compares this (empty) base too.
    bool operator==(const CompiledStagePayload&) const = default;

   protected:
    CompiledStagePayload() = default;
    CompiledStagePayload(const CompiledStagePayload&) = default;
    CompiledStagePayload(CompiledStagePayload&&) = default;
    CompiledStagePayload& operator=(const CompiledStagePayload&) = default;
    CompiledStagePayload& operator=(CompiledStagePayload&&) = default;
};

}  // namespace ThorImplementation

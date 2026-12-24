#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "DeepLearning/Implementation/Tensor/DataType.h"
#include "Utilities/TensorOperations/Ragged/RaggedPartitionRequirement.h"

namespace ThorImplementation {

class StridedSpan;
struct CompiledExecutionStage;
struct StageStampRequest;
struct StageLogicalByteTally;
struct StageParameterFanContext;
struct StageFusion;
struct StageFusionTensor;

// What a compiled execution stage asks of the compiled operation it holds (CompiledExecutionStage::payload). Each kind
// of stage has one payload class, which answers for that kind.
struct CompiledStagePayload {
    virtual ~CompiledStagePayload() = default;

    // The dtype of stage.outputs[output_idx]; the stage has checked the index. Defined beside the stage's other
    // per-kind answers, in its family's source (FusedEquation.cpp for the fused kernel).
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

    // The logical tensor bytes of a dedicated (not fused) stage, counted into tally (StageCostAccounting.cpp), which holds
    // the stage, its input dims and dtypes. By default the stage's tensor operands are reads and its outputs are
    // writes; a stage that reads less, or whose count needs the runtime extent (then 0 here), says so.
    [[nodiscard]] virtual uint64_t stageLogicalBytes(StageLogicalByteTally& tally) const;

    // Stamps the stage: request (FusedEquationInternal.h) holds the stamp context and stamp()'s per-stage values, and
    // the payload passes the ones its kind uses to its family's FusedEquation::StampContext::stamp…Stage.
    virtual void stampStage(StageStampRequest& request) const = 0;

    // Whether stage input input_idx reads `span` in place, rather than the span's dense copy (FusedEquation::stamp
    // binds each strided-span input by this). By default an input reads dense storage and receives the dense copy.
    [[nodiscard]] virtual bool stageInputTakesStridedSpan(const CompiledExecutionStage& stage,
                                                          size_t input_idx,
                                                          const StridedSpan& span) const {
        (void)stage;
        (void)input_idx;
        (void)span;
        return false;
    }

    // The row-partition information the stage reads when it runs on ragged input.
    [[nodiscard]] virtual RaggedPartitionRequirement raggedPartitionRequirement() const noexcept {
        return RaggedPartitionRequirement::NONE;
    }

    // The stage's kernels as the kernel stitcher joins them to other stages' (StageFusion.h), for tensors of these
    // names, dtypes and dims, one an input and one an output (then StampedStage::alsoReads's and alsoWrites's). Opt in: by
    // default a stage is never fused.
    [[nodiscard]] virtual StageFusion stageFusion(const CompiledExecutionStage& stage,
                                                  const std::vector<StageFusionTensor>& inputs,
                                                  const std::vector<StageFusionTensor>& outputs) const;

    // Which of the stage's outputs stageFusion's kernels write, where that is one of several: the stage still launches
    // what writes the others (StampedStage::runRestOn). Without it they write all.
    [[nodiscard]] virtual std::optional<size_t> onlyFusedOutput(const CompiledExecutionStage& stage) const {
        (void)stage;
        return std::nullopt;
    }
    // When it launches them. false: they are kernels beside the fused one, before it and on the stage's own inputs. true: they
    // finish what the fused kernel has begun: after it, at the stage's turn, on nothing but what it left in the stage's own
    // memory (StampedStage::alsoWrites).
    [[nodiscard]] virtual bool restFinishesFused() const noexcept { return false; }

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

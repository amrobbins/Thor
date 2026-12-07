#include "Utilities/Expression/EmbeddingLookupStage.h"

#include <stdexcept>

#include "Utilities/Expression/FusedEquationInternal.h"

namespace ThorImplementation {

StampedEmbeddingLookup::StampedEmbeddingLookup(std::shared_ptr<CompiledEmbeddingLookup> compiled,
                                               const Tensor& indices,
                                               const Tensor& weights,
                                               const Tensor& output,
                                               const Stream& stream,
                                               std::vector<Tensor> epilogue_inputs)
    : compiled_embedding_lookup(std::move(compiled)),
      indices(indices),
      weights(weights),
      output(output),
      stream(stream),
      epilogue_inputs(std::move(epilogue_inputs)) {
    if (!compiled_embedding_lookup) {
        throw std::runtime_error("StampedEmbeddingLookup constructed with null compiled payload.");
    }
    prepared_forward = prepareEmbeddingForward(
        indices,
        weights,
        output,
        compiled_embedding_lookup->has_padding_index ? std::optional<uint64_t>(compiled_embedding_lookup->padding_index) : std::nullopt,
        compiled_embedding_lookup->epilogue);
}

void StampedEmbeddingLookup::runOn(Stream& run_stream) const {
    if (!prepared_forward) {
        throw std::runtime_error("StampedEmbeddingLookup::runOn called with null prepared forward payload.");
    }
    launchPreparedEmbeddingForward(*prepared_forward, indices, weights, output, run_stream, epilogue_inputs);
}

DataType CompiledEmbeddingLookup::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    (void)stage;
    (void)output_idx;
    return output_dtype;
}

uint64_t CompiledEmbeddingLookup::stageFlops(const CompiledExecutionStage& stage,
                                             const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    (void)stage_input_dims;
    return 0;
}

uint64_t CompiledEmbeddingLookup::stageLogicalBytes(StageLogicalByteTally& tally) const {
    const CompiledExecutionStage& stage = tally.stage;
    const std::vector<std::vector<uint64_t>>& stage_input_dims = tally.stage_input_dims;
    const std::vector<std::optional<DataType>>& stage_input_dtypes = tally.stage_input_dtypes;
    if (stage_input_dims.size() < 2 || !stage_input_dtypes[0].has_value() || !stage_input_dtypes[1].has_value() ||
        stage.outputs.size() != 1) {
        throw std::runtime_error("EmbeddingLookup logical byte accounting contract mismatch.");
    }
    // Embedding lookup does not logically read the entire parameter
    // table. It reads one index per lookup and one selected embedding
    // row per output row, then writes the result. Counting the full
    // weights operand would make logical bytes depend on vocabulary
    // capacity rather than submitted model work. Padding-index
    // short-circuiting is an execution optimization, so reference work
    // still charges one selected row per requested lookup.
    tally.addInput(0);
    const std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stage_input_dims);
    const uint64_t output_elements = numelFromDims(output_dims);
    tally.total = checkedAddU64(
        tally.total,
        checkedMulU64(
            output_elements,
            dataTypeSizeBytes(stage_input_dtypes[1].value()),
            "computeDedicatedStageLogicalBytes embedding selected-weight reads"),
        "computeDedicatedStageLogicalBytes embedding selected-weight reads");
    tally.total = checkedAddU64(
        tally.total,
        logicalTensorBytesForShape(output_dims, stage.outputDType(0), "computeDedicatedStageLogicalBytes embedding output"),
        "computeDedicatedStageLogicalBytes embedding output");
    return tally.total;
}

std::vector<uint64_t> CompiledEmbeddingLookup::stageOutputDims(const CompiledExecutionStage& stage,
                                                               size_t output_idx,
                                                               const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    (void)output_idx;
    if (stage_input_dims.size() < 2) {
        throw std::runtime_error("resolveOutputDimsForStageOutput EmbeddingLookup stage expected at least indices and weights shapes.");
    }
    return inferEmbeddingLookupOutputDims(stage_input_dims[0], stage_input_dims[1]);
}

void FusedEquation::StampContext::stampEmbeddingLookupStage(const CompiledExecutionStage& stage,
                                                            std::vector<RuntimeInputValue>& stageInputs,
                                                            std::vector<uint32_t>& dependency_stage_indices,
                                                            uint64_t stage_flops,
                                                            uint64_t logical_stage_bytes) {
    if (!stage.embedding_lookup) {
        throw std::runtime_error("EmbeddingLookup stage missing compiled payload.");
    }
    if (stageInputs.size() < 2) {
        throw std::runtime_error("EmbeddingLookup stage expects at least two inputs: indices and weights.");
    }
    if (stage.outputs.size() != 1) {
        throw std::runtime_error("EmbeddingLookup stage expects exactly one output.");
    }
    Tensor indicesTensor = runtimeInputTensor(stageInputs[0]);
    Tensor weightsTensor = runtimeInputTensor(stageInputs[1]);
    std::vector<Tensor> epilogueInputs;
    epilogueInputs.reserve(stageInputs.size() > 2 ? stageInputs.size() - 2 : 0);
    for (size_t i = 2; i < stageInputs.size(); ++i) {
        Tensor epilogueTensor = runtimeInputTensor(stageInputs[i]);
        epilogueInputs.push_back(epilogueTensor);
    }
    const CompiledStageOutput& stageOutput = stage.outputs[0];
    const std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
    auto preallocated_it = preallocated_final_outputs_by_name.find(stageOutput.name);
    Tensor outputTensor;
    if (preallocated_it != preallocated_final_outputs_by_name.end()) {
        outputTensor = preallocated_it->second;
    } else {
        outputTensor = Tensor(weightsTensor.getPlacement(), TensorDescriptor(stage.embedding_lookup->output_dtype, output_dims));
    }
    for (const Tensor& epilogueTensor : epilogueInputs) {
        if (epilogueTensor.getDimensions() != output_dims) {
            throw std::runtime_error("EmbeddingLookup fused epilogue tensor inputs must have exactly the output dimensions.");
        }
        if (epilogueTensor.getDataType() != stage.embedding_lookup->output_dtype) {
            throw std::runtime_error("EmbeddingLookup fused epilogue tensor inputs must match the output dtype.");
        }
    }
    std::shared_ptr<StampedEmbeddingLookup> stampedEmbeddingLookup =
        std::make_shared<StampedEmbeddingLookup>(stage.embedding_lookup,
                                                 indicesTensor,
                                                 weightsTensor,
                                                 outputTensor,
                                                 stream,
                                                 std::move(epilogueInputs));
    values[stageOutput.value_id] = outputTensor;
    producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
    stampedStages.emplace_back(stampedEmbeddingLookup, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

}  // namespace ThorImplementation

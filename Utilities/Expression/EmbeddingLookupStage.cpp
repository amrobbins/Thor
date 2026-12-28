#include "Utilities/Expression/EmbeddingLookupStage.h"

#include <stdexcept>

#include "Utilities/Expression/CudaSourceEmitterInternal.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/EquationCompilerInternal.h"
#include "Utilities/Expression/ExprShapeRules.h"
#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/StageIoDiagnostic.h"

// The compile functions came from EquationCompiler.cpp, which uses namespace std.
using namespace std;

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
    // The epilogue's inputs broadcast to the output by their own dims, known here.
    EmbeddingForwardEpilogue epilogue = compiled_embedding_lookup->epilogue;
    epilogue.extra_input_dims.clear();
    for (const Tensor& input : this->epilogue_inputs) {
        epilogue.extra_input_dims.push_back(input.getDimensions());
    }
    prepared_forward = prepareEmbeddingForward(
        indices,
        weights,
        output,
        compiled_embedding_lookup->has_padding_index ? std::optional<uint64_t>(compiled_embedding_lookup->padding_index) : std::nullopt,
        epilogue);
}

StageIoDiagnostic StampedEmbeddingLookup::ioDiagnostic() const {
    StageIoDiagnostic diagnostic;
    diagnostic.executable = reinterpret_cast<uintptr_t>(compiled_embedding_lookup.get());
    diagnostic.reads.push_back(detail::stageTensorDiagnostic("indices", indices));
    diagnostic.reads.push_back(detail::stageTensorDiagnostic("weights", weights));
    for (const Tensor& input : epilogue_inputs) detail::addStageTensor(diagnostic.reads, "epilogue", input);
    diagnostic.writes.push_back(detail::stageTensorDiagnostic("output", output));
    return diagnostic;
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

// The lookup's dims, broadcast with the epilogue's inputs by the same shape rules as the unfused graph.
std::vector<uint64_t> CompiledEmbeddingLookup::stageOutputDims(const CompiledExecutionStage& stage,
                                                               size_t output_idx,
                                                               const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    if (stage_input_dims.size() < 2) {
        throw std::runtime_error("resolveOutputDimsForStageOutput EmbeddingLookup stage expected at least indices and weights shapes.");
    }
    (void)stage;
    (void)output_idx;
    const PhysicalExpression& expr = stage_expr;
    if (!epilogue.enabled() || expr.nodes.empty()) {
        return inferEmbeddingLookupOutputDims(stage_input_dims[0], stage_input_dims[1]);
    }
    std::vector<std::vector<uint64_t>> node_dims(expr.nodes.size());
    for (uint32_t i = 0; i < expr.nodes.size(); ++i) {
        const ExprNode& node = expr.nodes[i];
        if (node.op == ExprOp::INPUT) {
            if (node.input_slot >= stage_input_dims.size()) {
                throw std::runtime_error("EmbeddingLookup stage input slot is out of range.");
            }
            node_dims[i] = stage_input_dims[node.input_slot];
        } else if (node.op == ExprOp::SCALAR_FP) {
            node_dims[i] = {};
        } else if (isEmbeddingLookupOp(node.op)) {
            node_dims[i] = inferEmbeddingLookupOutputDims(node_dims.at(node.lhs), node_dims.at(node.rhs));
        } else {
            node_dims[i] = inferNodeOutputDims(expr, i, node_dims);
        }
    }
    return node_dims.at(expr.output_node);
}

std::vector<EmbeddingForwardLaunchReport> StampedExecutionPlan::embeddingLookupLaunchReportsForDiagnostics() const {
    std::vector<EmbeddingForwardLaunchReport> reports;
    for (const StampedExecutionStage& step : steps) {
        if (StampedEmbeddingLookup* const lookup = step.stageAs<StampedEmbeddingLookup>(); lookup != nullptr) {
            reports.push_back(lookup->launchReport());
        }
    }
    return reports;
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
    const std::optional<Tensor> preallocated = preallocatedForStageOutput(stageOutput, output_dims);
    Tensor outputTensor;
    if (preallocated.has_value()) {
        outputTensor = preallocated.value();
    } else {
        outputTensor = Tensor(weightsTensor.getPlacement(), TensorDescriptor(stage.embedding_lookup->output_dtype, output_dims));
    }
    // Each epilogue input is read in its own dtype and broadcast to the output (prepareEmbeddingForward checks the dims).
    const std::vector<DataType>& epilogue_dtypes = stage.embedding_lookup->epilogue.extra_input_dtypes;
    if (epilogueInputs.size() != epilogue_dtypes.size()) {
        throw std::runtime_error("EmbeddingLookup fused epilogue received the wrong number of tensor inputs.");
    }
    for (size_t i = 0; i < epilogueInputs.size(); ++i) {
        if (epilogueInputs[i].getDataType() != epilogue_dtypes[i]) {
            throw std::runtime_error("EmbeddingLookup fused epilogue tensor input " + std::to_string(i) +
                                     " does not have its compiled dtype.");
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

void CompiledEmbeddingLookup::stampStage(StageStampRequest& request) const {
    request.context.stampEmbeddingLookupStage(request.stage,
                                              request.stage_inputs,
                                              request.dependency_stage_indices,
                                              request.stage_flops,
                                              request.logical_stage_bytes);
}

static uint32_t findLocalEmbeddingLookupNode(const PhysicalExpression& expr) {
    uint32_t found = UINT32_MAX;
    for (uint32_t i = 0; i < expr.nodes.size(); ++i) {
        if (isEmbeddingLookupOp(expr.nodes[i].op)) {
            if (found != UINT32_MAX) {
                throw std::runtime_error("EmbeddingLookup stage may contain only one embedding root.");
            }
            found = i;
        }
    }
    if (found == UINT32_MAX) {
        throw std::runtime_error("EmbeddingLookup stage is missing its embedding root.");
    }
    return found;
}

static std::string compileEmbeddingEpilogueExpression(const PhysicalExpression& expr,
                                                      uint32_t local_idx,
                                                      uint32_t local_embedding_idx,
                                                      std::unordered_set<uint32_t>& visiting) {
    if (local_idx >= expr.nodes.size()) {
        throw std::runtime_error("Embedding epilogue node index out of range.");
    }
    if (!visiting.insert(local_idx).second) {
        throw std::runtime_error("Embedding epilogue expression contains a cycle.");
    }

    const ExprNode& node = expr.nodes[local_idx];
    std::string result;
    if (local_idx == local_embedding_idx) {
        result = "v";
    } else if (node.op == ExprOp::INPUT) {
        if (node.input_slot < 2) {
            throw std::runtime_error("Embedding epilogue may not reference raw indices or weights inputs.");
        }
        // Read in FP32 (the epilogue's arithmetic), at the input's element for this output element.
        const std::string arg = std::to_string(node.input_slot - 2);
        result = "static_cast<float>(arg" + arg + "[THOR_EMBEDDING_ARG" + arg + "_INDEX])";
    } else if (node.op == ExprOp::SCALAR_FP) {
        result = emitScalarFpLiteral(node.scalar_fp);
    } else if (node.op == ExprOp::NEG) {
        result = "(-" + compileEmbeddingEpilogueExpression(expr, node.lhs, local_embedding_idx, visiting) + ")";
    } else if (node.op == ExprOp::ADD || node.op == ExprOp::SUB || node.op == ExprOp::MUL || node.op == ExprOp::DIV) {
        const std::string lhs = compileEmbeddingEpilogueExpression(expr, node.lhs, local_embedding_idx, visiting);
        const std::string rhs = compileEmbeddingEpilogueExpression(expr, node.rhs, local_embedding_idx, visiting);
        const char* op = nullptr;
        switch (node.op) {
            case ExprOp::ADD: op = " + "; break;
            case ExprOp::SUB: op = " - "; break;
            case ExprOp::MUL: op = " * "; break;
            case ExprOp::DIV: op = " / "; break;
            default: break;
        }
        result = "(" + lhs + op + rhs + ")";
    } else {
        throw std::runtime_error("Embedding epilogue supports only add/sub/mul/div/neg with same-shape tensor inputs and scalar constants.");
    }

    visiting.erase(local_idx);
    return result;
}

shared_ptr<CompiledEmbeddingLookup> EquationCompiler::compileEmbeddingLookup(const PhysicalExpression& expr) {
    if (expr.numInputs() < 2) {
        throw std::runtime_error("EmbeddingLookup stage must have at least two inputs: indices and weights.");
    }
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("EmbeddingLookup stage output_node is out of range.");
    }

    const uint32_t embedding_node_idx = findLocalEmbeddingLookupNode(expr);
    const ExprNode& lookup_node = expr.nodes[embedding_node_idx];
    if (lookup_node.lhs == UINT32_MAX || lookup_node.rhs == UINT32_MAX || lookup_node.lhs >= expr.nodes.size() ||
        lookup_node.rhs >= expr.nodes.size()) {
        throw std::runtime_error("EmbeddingLookup node is missing indices or weights.");
    }

    const ExprNode& indices_node = expr.nodes[lookup_node.lhs];
    const ExprNode& weights_node = expr.nodes[lookup_node.rhs];
    if (indices_node.op != ExprOp::INPUT || weights_node.op != ExprOp::INPUT || indices_node.input_slot != 0 ||
        weights_node.input_slot != 1) {
        throw std::runtime_error("EmbeddingLookup stage inputs must begin with local INPUT nodes for indices and weights.");
    }
    if (!indices_node.input_tensor_dtype.has_value() || !weights_node.input_tensor_dtype.has_value() ||
        !lookup_node.output_dtype.has_value()) {
        throw std::runtime_error("EmbeddingLookup stage input/output nodes are missing resolved dtype metadata.");
    }
    const ExprNode& output_node = expr.nodes[expr.output_node];
    if (!output_node.output_dtype.has_value()) {
        throw std::runtime_error("EmbeddingLookup stage output node is missing dtype metadata.");
    }

    auto compiled = make_shared<CompiledEmbeddingLookup>();
    compiled->has_padding_index = lookup_node.embedding_has_padding_index;
    compiled->padding_index = lookup_node.embedding_padding_index;
    compiled->index_dtype = indices_node.input_tensor_dtype.value();
    compiled->weights_dtype = weights_node.input_tensor_dtype.value();
    compiled->output_dtype = output_node.output_dtype.value();
    compiled->debug_name = expr.output_node == embedding_node_idx ? "thor_expr_embedding_lookup" : "thor_expr_embedding_lookup_fused";

    if (compiled->index_dtype != DataType::UINT8 && compiled->index_dtype != DataType::UINT16 &&
        compiled->index_dtype != DataType::UINT32 && compiled->index_dtype != DataType::UINT64) {
        throw std::runtime_error("EmbeddingLookup indices dtype must be uint8, uint16, uint32, or uint64.");
    }
    if (compiled->weights_dtype != DataType::FP16 && compiled->weights_dtype != DataType::BF16 &&
        compiled->weights_dtype != DataType::FP32) {
        throw std::runtime_error("EmbeddingLookup weights dtype must be fp16, bf16, or fp32.");
    }
    if (lookup_node.output_dtype.value() != compiled->weights_dtype || compiled->output_dtype != compiled->weights_dtype) {
        throw std::runtime_error("EmbeddingLookup root fusion currently requires lookup, epilogue, and output dtypes to match weights dtype.");
    }

    compiled->stage_expr = expr;
    if (expr.output_node != embedding_node_idx) {
        EmbeddingForwardEpilogue epilogue;
        std::unordered_set<uint32_t> visiting;
        epilogue.expression = compileEmbeddingEpilogueExpression(expr, expr.output_node, embedding_node_idx, visiting);
        for (const NamedInput& input : expr.inputs) {
            if (input.slot < 2) {
                continue;
            }
            bool found = false;
            for (const ExprNode& node : expr.nodes) {
                if (node.op == ExprOp::INPUT && node.input_slot == input.slot) {
                    if (!node.input_tensor_dtype.has_value()) {
                        throw std::runtime_error("Embedding epilogue input is missing dtype metadata.");
                    }
                    if (!isEmbeddingEpilogueInputDType(node.input_tensor_dtype.value())) {
                        throw std::runtime_error("Embedding epilogue tensor inputs must be fp16, bf16 or fp32.");
                    }
                    epilogue.extra_input_dtypes.push_back(node.input_tensor_dtype.value());
                    found = true;
                    break;
                }
            }
            if (!found) {
                throw std::runtime_error("Embedding epilogue input slot missing local INPUT node.");
            }
        }
        compiled->epilogue = std::move(epilogue);
    }

    return compiled;
}

}  // namespace ThorImplementation

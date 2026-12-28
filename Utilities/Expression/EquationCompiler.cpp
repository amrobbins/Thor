#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/EquationCompilerInternal.h"
#include "Utilities/Expression/ExecutionPlanner.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/GpuMemoryDiagnostics.h"
#define THOR_EXPRESSION_TEST_HOOKS_IMPLEMENTATION
#include "Utilities/Expression/ExpressionTestHooks.h"
#undef THOR_EXPRESSION_TEST_HOOKS_IMPLEMENTATION
#include "Utilities/Expression/CudaKernelExpression.h"
#include "Utilities/Expression/FusedEquation.h"

#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

using namespace std;

namespace ThorImplementation {

const char* fusedOpTag(ExprOp op) {
    const ExprOpInfo* info = findExprOpInfo(op);
    if (info == nullptr || info->fused_tag == nullptr) {
        throw std::runtime_error("Unsupported ExprOp tag, value: " + to_string((int)op));
    }
    return info->fused_tag;
}

std::vector<PhysicalExecutionStage> EquationCompiler::splitAtReductionBoundaries(const PhysicalOutputs& outputs) {
    return planExecution(outputs).stages;
}

detail::EquationCompilerPlanForTests detail::planEquationCompilerForTests(const PhysicalOutputs& outputs) {
    PlannedExecution planned = planExecution(outputs);
    return detail::EquationCompilerPlanForTests{
        .stages = std::move(planned.stages),
        .final_outputs = std::move(planned.final_outputs),
        .value_aliases = std::move(planned.value_aliases),
    };
}

std::shared_ptr<CompiledOutputs> EquationCompiler::compile(const PhysicalOutputs& outputs,
                                                           const EquationSignature& sig,
                                                           bool broadcast_support) {
    if (!outputs.expr) {
        throw std::runtime_error("Cannot compile Outputs with null expression graph.");
    }

    if (outputs.outputs.empty()) {
        throw std::runtime_error("Cannot compile Outputs with no requested outputs.");
    }

    ensureCudaContextCurrent(sig.device_num);

    auto compiled = std::make_shared<CompiledOutputs>();
    compiled->signature = sig;
    compiled->broadcast_support = broadcast_support;

    PlannedExecution planned = planExecution(outputs);
    compiled->stages.reserve(planned.stages.size());

    for (const PhysicalExecutionStage& stage : planned.stages) {
#ifdef THOR_DEBUG
        const size_t compiled_stage_begin = compiled->stages.size();
#endif
        std::shared_ptr<CompiledEquation> flat;
        std::shared_ptr<CompiledReduction> reduction;
        switch (stage.kind) {
            case PhysicalExecutionStage::Kind::FusedKernel:
                flat = compileFusedStage(stage, sig);
                compiled->stages.emplace_back(stage.expr,
                                              flat,
                                              stage.input_value_ids,
                                              stage.outputs,
                                              stage.parameter_fan_overrides,
                                              stage.logical_node_multiplicities);
                break;
            case PhysicalExecutionStage::Kind::CudaKernel: {
                if (stage.expr.cuda_kernel_expressions.size() != 1 || !stage.expr.cuda_kernel_expressions[0]) {
                    throw std::runtime_error("CudaKernel physical stage requires exactly one kernel spec.");
                }
                std::shared_ptr<const CudaKernelExpression> cuda_expr = stage.expr.cuda_kernel_expressions[0];
                std::shared_ptr<CompiledCudaKernel> compiled_kernel = cuda_expr->compile(sig.device_num);
                std::vector<DataType> output_dtypes;
                output_dtypes.reserve(stage.outputs.size());
                for (const CompiledStageOutput& output : stage.outputs) {
                    if (output.local_node_idx >= stage.expr.nodes.size()) {
                        throw std::runtime_error("CudaKernel physical stage output node index out of range.");
                    }
                    const ExprNode& node = stage.expr.nodes[output.local_node_idx];
                    if (!node.output_dtype.has_value()) {
                        throw std::runtime_error("CudaKernel physical stage output node missing dtype.");
                    }
                    output_dtypes.push_back(node.output_dtype.value());
                }
                compiled->stages.emplace_back(stage.expr,
                                              cuda_expr,
                                              compiled_kernel,
                                              output_dtypes,
                                              stage.input_value_ids,
                                              stage.outputs,
                                              stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::Reduction:
                reduction = compileReduction(stage.expr);
                compiled->stages.emplace_back(reduction, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            case PhysicalExecutionStage::Kind::ArgMinMax: {
                std::shared_ptr<CompiledArgMinMax> arg_minmax = compileArgMinMax(stage.expr);
                compiled->stages.emplace_back(arg_minmax, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::SegmentedReduction: {
                std::shared_ptr<CompiledSegmentedReduction> segmented_reduction = compileSegmentedReduction(stage.expr);
                compiled->stages.emplace_back(segmented_reduction, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::SegmentedBroadcast: {
                std::shared_ptr<CompiledSegmentedBroadcast> segmented_broadcast = compileSegmentedBroadcast(stage.expr);
                compiled->stages.emplace_back(segmented_broadcast, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::Scan: {
                std::shared_ptr<CompiledScan> scan = compileScan(stage.expr);
                compiled->stages.emplace_back(stage.expr, scan, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::Softmax: {
                std::shared_ptr<CompiledSoftmax> softmax = compileSoftmax(stage.expr);
                compiled->stages.emplace_back(softmax, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::RmsNorm: {
                std::shared_ptr<CompiledRmsNorm> rms_norm = compileRmsNorm(stage.expr, stage.outputs);
                compiled->stages.emplace_back(rms_norm, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::DirectConv1d: {
                std::shared_ptr<CompiledDirectConv1d> direct_conv1d = compileDirectConv1dStage(stage.expr);
                // A fold has no filter input.
                const size_t expected_inputs =
                    (direct_conv1d->fold ? 1u : 2u) + (direct_conv1d->hasBiasTensor() ? 1u : 0u) + (direct_conv1d->ragged() ? 1u : 0u);
                if (stage.input_value_ids.size() != expected_inputs || stage.outputs.size() != 1) {
                    throw std::runtime_error("DirectConv1d compiler stage input or output count does not match its compiled binding.");
                }
                compiled->stages.emplace_back(
                    stage.expr, direct_conv1d, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::DirectConvNd: {
                std::shared_ptr<CompiledDirectConvNd> direct_convnd = compileDirectConvNdStage(stage.expr);
                if (stage.input_value_ids.size() != (direct_convnd->hasBiasTensor() ? 3u : 2u) || stage.outputs.size() != 1) {
                    throw std::runtime_error("DirectConvNd compiler stage input or output count does not match its compiled binding.");
                }
                compiled->stages.emplace_back(stage.expr, direct_convnd, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::DirectConvNdBackward: {
                std::shared_ptr<CompiledDirectConvNdBackward> backward = compileDirectConvNdBackwardStage(stage.expr);
                if (stage.input_value_ids.size() != backward->stageInputCount() || stage.outputs.empty() || stage.outputs.size() > 3) {
                    throw std::runtime_error("DirectConvNdBackward compiler stage input or output count does not match its compiled binding.");
                }
                compiled->stages.emplace_back(stage.expr, backward, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::DirectConv1dBackward: {
                std::shared_ptr<CompiledDirectConv1dBackward> backward = compileDirectConv1dBackwardStage(stage.expr);
                if (stage.input_value_ids.size() != backward->stageInputCount() || stage.outputs.empty() || stage.outputs.size() > 3) {
                    throw std::runtime_error("DirectConv1dBackward compiler stage input or output count does not match its compiled binding.");
                }
                compiled->stages.emplace_back(stage.expr, backward, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::LayerNorm: {
                std::shared_ptr<CompiledLayerNorm> layer_norm = compileLayerNorm(stage.expr, stage.outputs);
                compiled->stages.emplace_back(layer_norm, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::LayerNormBackward: {
                std::shared_ptr<CompiledLayerNormBackward> backward = compileLayerNormBackward(stage.expr);
                compiled->stages.emplace_back(
                    stage.expr, backward, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::RmsNormBackward: {
                std::shared_ptr<CompiledRmsNormBackward> rms_norm_backward = compileRmsNormBackward(stage.expr);
                compiled->stages.emplace_back(
                    stage.expr, rms_norm_backward, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::EmbeddingLookup: {
                std::shared_ptr<CompiledEmbeddingLookup> embedding_lookup = compileEmbeddingLookup(stage.expr);
                compiled->stages.emplace_back(embedding_lookup, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::Matmul: {
                std::shared_ptr<CompiledMatmul> matmul = compileMatmul(stage.expr, stage.outputs);
                compiled->stages.emplace_back(matmul, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::InPlaceRope: {
                std::shared_ptr<CompiledInPlaceRope> in_place_rope = compileInPlaceRope(stage.expr, stage.outputs);
                compiled->stages.emplace_back(in_place_rope, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::Attention: {
                std::shared_ptr<CompiledAttention> attention = compileAttention(stage.expr);
                compiled->stages.emplace_back(attention, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::AttentionBackward: {
                std::shared_ptr<CompiledAttentionBackward> attention_backward = compileAttentionBackward(stage.expr);
                compiled->stages.emplace_back(
                    stage.expr, attention_backward, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::Convolution: {
                std::shared_ptr<CompiledConvolution> convolution = compileConvolution(stage.expr);
                compiled->stages.emplace_back(convolution, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::ConvolutionBackward: {
                std::shared_ptr<CompiledConvolutionBackward> convolution_backward = compileConvolutionBackward(stage.expr);
                compiled->stages.emplace_back(convolution_backward, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::ReduceMinMaxBackward: {
                std::shared_ptr<CompiledReduceMinMaxBackward> reduce_minmax_backward = compileReduceMinMaxBackward(stage.expr);
                compiled->stages.emplace_back(reduce_minmax_backward, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::ScanMinMaxBackward: {
                std::shared_ptr<CompiledScanMinMaxBackward> scan_minmax_backward = compileScanMinMaxBackward(stage.expr);
                compiled->stages.emplace_back(scan_minmax_backward, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::TakeAlongAxisBackward: {
                std::shared_ptr<CompiledTakeAlongAxisBackward> take_along_axis_backward = compileTakeAlongAxisBackward(stage.expr);
                compiled->stages.emplace_back(
                    take_along_axis_backward, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::Pooling: {
                std::shared_ptr<CompiledPooling> pooling = compilePooling(stage.expr);
                compiled->stages.emplace_back(pooling, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::Upsampling: {
                std::shared_ptr<CompiledUpsampling> upsampling = compileUpsampling(stage.expr);
                compiled->stages.emplace_back(upsampling, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::Einsum:
            case PhysicalExecutionStage::Kind::EinsumBackward: {
                std::shared_ptr<CompiledEinsum> einsum = compileEinsumStage(stage.expr);
                if (einsum->backward != (stage.kind == PhysicalExecutionStage::Kind::EinsumBackward) || stage.outputs.size() != 1 ||
                    stage.input_value_ids.size() != einsum->operand_dtypes.size()) {
                    throw std::runtime_error("Einsum compiler stage kind, input or output count does not match its compiled binding.");
                }
                compiled->stages.emplace_back(stage.expr, einsum, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::Fp8BlockStore: {
                std::shared_ptr<CompiledFp8BlockStore> fp8_block_store = compileFp8BlockStore(stage.expr, stage.outputs);
                compiled->stages.emplace_back(fp8_block_store, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            default:
                throw std::runtime_error("Unknown stage kind in EquationCompiler::compile(PhysicalOutputs).");
        }
#ifdef THOR_DEBUG
        const ExpressionExecutionProvenance provenance = expressionExecutionProvenance(stage.expr);
        for (size_t compiled_stage_idx = compiled_stage_begin; compiled_stage_idx < compiled->stages.size();
             ++compiled_stage_idx) {
            compiled->stages[compiled_stage_idx].execution_provenance = provenance;
        }
#endif
    }

    compiled->final_outputs = std::move(planned.final_outputs);
    compiled->value_aliases = std::move(planned.value_aliases);
    for (const NamedOutput& output : outputs.outputs) {
        compiled->output_materialization_by_name.emplace(output.name, output.materialization);
    }
    return compiled;
}

}  // namespace ThorImplementation

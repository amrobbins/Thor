#pragma once

#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "Utilities/Cache/LruCache.h"
#include "Utilities/Expression/DirectConv1dStage.h"
#include "Utilities/Expression/EquationRunner.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/InPlaceRopeKernel.h"
#include "Utilities/Expression/SqueezeAxes.h"
#include "Utilities/Expression/StampedEquation.h"

namespace ThorImplementation {

enum class MaterializedTensorLayout { RowMajor, Transposed };

struct CompiledStageOutput {
    std::string name;
    uint32_t local_node_idx = UINT32_MAX;
    uint32_t value_id = UINT32_MAX;
    MaterializedTensorLayout materialized_layout = MaterializedTensorLayout::RowMajor;
};

struct ParameterFanOverride {
    std::string input_name;
    uint64_t fan_in = 0;
    uint64_t fan_out = 0;
};

struct CompiledExecutionStage {
    enum class Kind {
        FusedKernel,
        CudaKernel,
        Reduction,
        ArgMinMax,
        SegmentedReduction,
        SegmentedBroadcast,
        RaggedConv1dCausal,
        RaggedConv1dCausalBackwardData,
        Scan,
        Softmax,
        RmsNorm,
        LayerNorm,
        LayerNormBackward,
        RmsNormBackward,
        EmbeddingLookup,
        Matmul,
        InPlaceRope,
        Attention,
        AttentionBackward,
        Convolution,
        ConvolutionBackward,
        ReduceMinMaxBackward,
        ScanMinMaxBackward,
        RaggedConv1dCausalBackwardFilter,
        DirectConv1d,
        DirectConv1dBackward
    };
    static std::string kindToString(const Kind kind) {
        switch (kind) {
            case Kind::FusedKernel:
                return "FusedKernel";
            case Kind::CudaKernel:
                return "CudaKernel";
            case Kind::Reduction:
                return "Reduction";
            case Kind::ArgMinMax:
                return "ArgMinMax";
            case Kind::SegmentedReduction:
                return "SegmentedReduction";
            case Kind::SegmentedBroadcast:
                return "SegmentedBroadcast";
            case Kind::RaggedConv1dCausal:
                return "RaggedConv1dCausal";
            case Kind::RaggedConv1dCausalBackwardData:
                return "RaggedConv1dCausalBackwardData";
            case Kind::RaggedConv1dCausalBackwardFilter:
                return "RaggedConv1dCausalBackwardFilter";
            case Kind::Scan:
                return "Scan";
            case Kind::Softmax:
                return "Softmax";
            case Kind::RmsNorm:
                return "RmsNorm";
            case Kind::LayerNorm:
                return "LayerNorm";
            case Kind::LayerNormBackward:
                return "LayerNormBackward";
            case Kind::RmsNormBackward:
                return "RmsNormBackward";
            case Kind::EmbeddingLookup:
                return "EmbeddingLookup";
            case Kind::Matmul:
                return "Matmul";
            case Kind::InPlaceRope:
                return "InPlaceRope";
            case Kind::Attention:
                return "Attention";
            case Kind::AttentionBackward:
                return "AttentionBackward";
            case Kind::Convolution:
                return "Convolution";
            case Kind::ConvolutionBackward:
                return "ConvolutionBackward";
            case Kind::ReduceMinMaxBackward:
                return "ReduceMinMaxBackward";
            case Kind::ScanMinMaxBackward:
                return "ScanMinMaxBackward";
            case Kind::DirectConv1d:
                return "DirectConv1d";
            case Kind::DirectConv1dBackward:
                return "DirectConv1dBackward";
        }
        return "<unknown>";
    }

    const Kind kind;

    PhysicalExpression expr;
#ifdef THOR_DEBUG
    // BR0 diagnostic-only provenance copied from the source physical stage.
    // Keep it outside cached backend payloads so instrumentation cannot affect
    // compilation/cache identities or algorithm selection.
    ExpressionExecutionProvenance execution_provenance = ExpressionExecutionProvenance::Forward;
#endif

    const std::shared_ptr<CompiledEquation> flat = nullptr;
    const std::shared_ptr<const CudaKernelExpression> cuda_kernel_expression = nullptr;
    const std::shared_ptr<CompiledCudaKernel> cuda_kernel = nullptr;
    const std::vector<DataType> cuda_kernel_output_dtypes = {};
    const std::shared_ptr<CompiledReduction> reduction = nullptr;
    const std::shared_ptr<CompiledArgMinMax> arg_minmax = nullptr;
    const std::shared_ptr<CompiledSegmentedReduction> segmented_reduction = nullptr;
    const std::shared_ptr<CompiledSegmentedBroadcast> segmented_broadcast = nullptr;
    const std::shared_ptr<CompiledRaggedConv1dCausal> ragged_conv1d_causal = nullptr;
    const std::shared_ptr<CompiledRaggedConv1dCausalBackwardData> ragged_conv1d_causal_backward_data = nullptr;
    const std::shared_ptr<CompiledRaggedConv1dCausalBackwardFilter> ragged_conv1d_causal_backward_filter = nullptr;
    const std::shared_ptr<CompiledScan> scan = nullptr;
    const std::shared_ptr<CompiledSoftmax> softmax = nullptr;
    const std::shared_ptr<CompiledRmsNorm> rms_norm = nullptr;
    const std::shared_ptr<CompiledLayerNorm> layer_norm = nullptr;
    const std::shared_ptr<CompiledLayerNormBackward> layer_norm_backward = nullptr;
    const std::shared_ptr<CompiledRmsNormBackward> rms_norm_backward = nullptr;
    const std::shared_ptr<CompiledEmbeddingLookup> embedding_lookup = nullptr;
    const std::shared_ptr<CompiledMatmul> matmul = nullptr;
    const std::shared_ptr<CompiledInPlaceRope> in_place_rope = nullptr;
    const std::shared_ptr<CompiledAttention> attention = nullptr;
    const std::shared_ptr<CompiledAttentionBackward> attention_backward = nullptr;
    const std::shared_ptr<CompiledConvolution> convolution = nullptr;
    const std::shared_ptr<CompiledConvolutionBackward> convolution_backward = nullptr;
    const std::shared_ptr<CompiledReduceMinMaxBackward> reduce_minmax_backward = nullptr;
    const std::shared_ptr<CompiledScanMinMaxBackward> scan_minmax_backward = nullptr;
    const std::shared_ptr<CompiledDirectConv1d> direct_conv1d = nullptr;
    const std::shared_ptr<CompiledDirectConv1dBackward> direct_conv1d_backward = nullptr;

    const std::vector<uint32_t> input_value_ids;
    const std::vector<CompiledStageOutput> outputs;

    // Fused stages retain how many distinct authored logical nodes each
    // post-CSE physical node represents. This is accounting metadata only; it
    // must not affect compilation, cache identity, or execution. Non-fused
    // stages leave it empty.
    const std::vector<uint32_t> logical_node_multiplicities = {};

    [[nodiscard]] DataType outputDType(size_t output_idx) const {
        if (output_idx >= outputs.size()) {
            throw std::runtime_error("CompiledExecutionStage::outputDType output index out of range for stage kind " + kindToString(kind) +
                                     ".");
        }

        switch (kind) {
            case Kind::FusedKernel:
                if (!flat) {
                    throw std::runtime_error("CompiledExecutionStage::outputDType missing fused stage kernel.");
                }
                return flat->output_dtypes.at(output_idx);

            case Kind::CudaKernel:
                if (!cuda_kernel) {
                    throw std::runtime_error("CompiledExecutionStage::outputDType missing CUDA kernel stage.");
                }
                return cuda_kernel_output_dtypes.at(output_idx);

            case Kind::Reduction:
                if (!reduction) {
                    throw std::runtime_error("CompiledExecutionStage::outputDType missing reduction stage.");
                }
                return reduction->output_dtype;

            case Kind::ArgMinMax:
                if (!arg_minmax) {
                    throw std::runtime_error("CompiledExecutionStage::outputDType missing arg-min/max stage.");
                }
                return arg_minmax->output_dtype;

            case Kind::SegmentedReduction:
                if (!segmented_reduction) {
                    throw std::runtime_error("CompiledExecutionStage::outputDType missing segmented-reduction stage.");
                }
                return segmented_reduction->output_dtype;

            case Kind::SegmentedBroadcast:
                if (!segmented_broadcast) {
                    throw std::runtime_error("CompiledExecutionStage::outputDType missing segmented-broadcast stage.");
                }
                return segmented_broadcast->output_dtype;

            case Kind::RaggedConv1dCausal:
                if (!ragged_conv1d_causal) {
                    throw std::runtime_error("CompiledExecutionStage::outputDType missing ragged Conv1D stage.");
                }
                return ragged_conv1d_causal->output_dtype;

            case Kind::RaggedConv1dCausalBackwardData:
                if (!ragged_conv1d_causal_backward_data) {
                    throw std::runtime_error("CompiledExecutionStage::outputDType missing ragged Conv1D backward-data stage.");
                }
                return ragged_conv1d_causal_backward_data->output_dtype;

            case Kind::RaggedConv1dCausalBackwardFilter:
                if (!ragged_conv1d_causal_backward_filter) {
                    throw std::runtime_error("CompiledExecutionStage::outputDType missing ragged Conv1D backward-filter stage.");
                }
                return ragged_conv1d_causal_backward_filter->output_dtype;

            case Kind::Scan: {
                if (!scan) {
                    throw std::runtime_error("CompiledExecutionStage::outputDType missing scan stage.");
                }
                if (outputs[output_idx].local_node_idx < expr.nodes.size()) {
                    const ExprNode& output_node = expr.nodes[outputs[output_idx].local_node_idx];
                    if (output_node.output_dtype.has_value()) {
                        return output_node.output_dtype.value();
                    }
                }
                return scan->output_dtype;
            }

            case Kind::Softmax:
                if (!softmax) {
                    throw std::runtime_error("CompiledExecutionStage::outputDType missing softmax stage.");
                }
                return softmax->output_dtype;

            case Kind::RmsNorm:
                if (!rms_norm) {
                    throw std::runtime_error("CompiledExecutionStage::outputDType missing RMSNorm stage.");
                }
                return rms_norm->output_dtype;

            case Kind::LayerNorm:
                if (!layer_norm) {
                    throw std::runtime_error("CompiledExecutionStage::outputDType missing LayerNorm stage.");
                }
                return layer_norm->output_dtype;

            case Kind::LayerNormBackward:
                if (!layer_norm_backward || outputs[output_idx].local_node_idx >= expr.nodes.size()) {
                    throw std::runtime_error("LayerNorm-backward stage missing compiled route.");
                }
                return layer_norm_backward->outputDTypeFor(expr.nodes[outputs[output_idx].local_node_idx].op);

            case Kind::RmsNormBackward:
                if (!rms_norm_backward) {
                    throw std::runtime_error("CompiledExecutionStage::outputDType missing RMSNorm-backward stage.");
                }
                if (outputs.at(output_idx).local_node_idx >= expr.nodes.size()) {
                    throw std::runtime_error("RMSNorm-backward output node index out of range while resolving dtype.");
                }
                return rms_norm_backward->outputDTypeFor(expr.nodes.at(outputs.at(output_idx).local_node_idx).op);

            case Kind::EmbeddingLookup:
                if (!embedding_lookup) {
                    throw std::runtime_error("CompiledExecutionStage::outputDType missing EmbeddingLookup stage.");
                }
                return embedding_lookup->output_dtype;

            case Kind::Matmul:
                if (!matmul) {
                    throw std::runtime_error("CompiledExecutionStage::outputDType missing matmul/gemm stage.");
                }
                if (output_idx == 0) {
                    return matmul->output_dtype;
                }
                if (matmul->bgrad_output_dtype.has_value()) {
                    return matmul->bgrad_output_dtype.value();
                }
                throw std::runtime_error("Matmul stage secondary output requested but no bias-gradient output dtype is available.");

            case Kind::InPlaceRope:
                if (!in_place_rope) {
                    throw std::runtime_error("CompiledExecutionStage::outputDType missing in-place RoPE stage.");
                }
                return in_place_rope->outputDType(output_idx);

            case Kind::Attention:
                if (!attention) {
                    throw std::runtime_error("CompiledExecutionStage::outputDType missing attention stage.");
                }
                return attention->output_dtype;

            case Kind::AttentionBackward:
                if (!attention_backward) {
                    throw std::runtime_error("CompiledExecutionStage::outputDType missing attention-backward stage.");
                }
                if (outputs.at(output_idx).local_node_idx >= expr.nodes.size()) {
                    throw std::runtime_error("Attention-backward output node index out of range while resolving dtype.");
                }
                return attention_backward->outputDTypeFor(expr.nodes.at(outputs.at(output_idx).local_node_idx).op);

            case Kind::Convolution:
                if (!convolution) {
                    throw std::runtime_error("CompiledExecutionStage::outputDType missing convolution stage.");
                }
                return convolution->output_dtype;

            case Kind::ConvolutionBackward:
                if (!convolution_backward) {
                    throw std::runtime_error("CompiledExecutionStage::outputDType missing convolution-backward stage.");
                }
                return convolution_backward->output_dtype;

            case Kind::ReduceMinMaxBackward:
                if (!reduce_minmax_backward) {
                    throw std::runtime_error("CompiledExecutionStage::outputDType missing reduce-min/max-backward stage.");
                }
                return reduce_minmax_backward->output_dtype;
            case Kind::ScanMinMaxBackward:
                if (!scan_minmax_backward) {
                    throw std::runtime_error("CompiledExecutionStage::outputDType missing scan-min/max-backward stage.");
                }
                return scan_minmax_backward->output_dtype;
            case Kind::DirectConv1d:
                if (!direct_conv1d) {
                    throw std::runtime_error("CompiledExecutionStage::outputDType missing direct Conv1D stage.");
                }
                return direct_conv1d->output_dtype;
            case Kind::DirectConv1dBackward:
                if (!direct_conv1d_backward || outputs.at(output_idx).local_node_idx >= expr.nodes.size()) {
                    throw std::runtime_error("CompiledExecutionStage::outputDType missing direct Conv1D backward route.");
                }
                return direct_conv1d_backward->outputDTypeFor(expr.nodes.at(outputs.at(output_idx).local_node_idx).op);
        }

        throw std::runtime_error("CompiledExecutionStage::outputDType encountered unknown stage kind.");
    }

    [[nodiscard]] RaggedPartitionRequirement raggedPartitionRequirement() const {
        auto missingPayload = [&]() -> RaggedPartitionRequirement {
            throw std::runtime_error("CompiledExecutionStage::raggedPartitionRequirement missing payload for stage kind " +
                                     kindToString(kind) + ".");
        };

        switch (kind) {
            case Kind::FusedKernel:
                return flat ? flat->raggedPartitionRequirement() : missingPayload();
            case Kind::CudaKernel:
            case Kind::Reduction:
            case Kind::ArgMinMax:
            case Kind::EmbeddingLookup:
            case Kind::InPlaceRope:
            case Kind::Convolution:
            case Kind::ConvolutionBackward:
                return RaggedPartitionRequirement::NONE;
            case Kind::SegmentedReduction:
                return segmented_reduction ? segmented_reduction->raggedPartitionRequirement() : missingPayload();
            case Kind::SegmentedBroadcast:
                return segmented_broadcast ? segmented_broadcast->raggedPartitionRequirement() : missingPayload();
            case Kind::RaggedConv1dCausal:
                return ragged_conv1d_causal ? ragged_conv1d_causal->raggedPartitionRequirement() : missingPayload();
            case Kind::RaggedConv1dCausalBackwardData:
                return ragged_conv1d_causal_backward_data ? ragged_conv1d_causal_backward_data->raggedPartitionRequirement()
                                                          : missingPayload();
            case Kind::RaggedConv1dCausalBackwardFilter:
                return ragged_conv1d_causal_backward_filter ? ragged_conv1d_causal_backward_filter->raggedPartitionRequirement()
                                                            : missingPayload();
            case Kind::Scan:
                return scan ? scan->raggedPartitionRequirement() : missingPayload();
            case Kind::Softmax:
                return softmax ? softmax->raggedPartitionRequirement() : missingPayload();
            case Kind::RmsNorm:
                return rms_norm ? rms_norm->raggedPartitionRequirement() : missingPayload();
            case Kind::LayerNorm:
                return layer_norm ? layer_norm->raggedPartitionRequirement() : missingPayload();
            case Kind::LayerNormBackward:
                return layer_norm_backward ? layer_norm_backward->raggedPartitionRequirement() : missingPayload();
            case Kind::RmsNormBackward:
                return rms_norm_backward ? rms_norm_backward->raggedPartitionRequirement() : missingPayload();
            case Kind::Matmul:
                return matmul ? matmul->raggedPartitionRequirement() : missingPayload();
            case Kind::Attention:
                return attention ? attention->raggedPartitionRequirement() : missingPayload();
            case Kind::AttentionBackward:
                return attention_backward ? attention_backward->raggedPartitionRequirement() : missingPayload();
            case Kind::ReduceMinMaxBackward:
                return reduce_minmax_backward ? reduce_minmax_backward->raggedPartitionRequirement() : missingPayload();
            case Kind::ScanMinMaxBackward:
                return scan_minmax_backward ? scan_minmax_backward->raggedPartitionRequirement() : missingPayload();
            case Kind::DirectConv1d:
                return direct_conv1d ? direct_conv1d->raggedPartitionRequirement() : missingPayload();
            case Kind::DirectConv1dBackward:
                return direct_conv1d_backward ? direct_conv1d_backward->raggedPartitionRequirement() : missingPayload();
        }
        throw std::runtime_error("CompiledExecutionStage::raggedPartitionRequirement encountered unknown stage kind.");
    }

    const std::vector<ParameterFanOverride> parameter_fan_overrides;

    CompiledExecutionStage(const PhysicalExpression& expr,
                           const std::shared_ptr<CompiledEquation>& flat,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {},
                           std::vector<uint32_t> logical_node_multiplicities = {})
        : kind(Kind::FusedKernel),
          expr(expr),
          flat(flat),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          logical_node_multiplicities(std::move(logical_node_multiplicities)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const PhysicalExpression& expr,
                           const std::shared_ptr<const CudaKernelExpression>& cuda_kernel_expression,
                           const std::shared_ptr<CompiledCudaKernel>& cuda_kernel,
                           std::vector<DataType> output_dtypes,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::CudaKernel),
          expr(expr),
          cuda_kernel_expression(cuda_kernel_expression),
          cuda_kernel(cuda_kernel),
          cuda_kernel_output_dtypes(std::move(output_dtypes)),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledReduction>& reduction,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::Reduction),
          reduction(reduction),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledArgMinMax>& arg_minmax,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::ArgMinMax),
          arg_minmax(arg_minmax),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledSegmentedReduction>& segmented_reduction,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::SegmentedReduction),
          segmented_reduction(segmented_reduction),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledSegmentedBroadcast>& segmented_broadcast,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::SegmentedBroadcast),
          segmented_broadcast(segmented_broadcast),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledRaggedConv1dCausal>& ragged_conv1d_causal,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::RaggedConv1dCausal),
          ragged_conv1d_causal(ragged_conv1d_causal),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledRaggedConv1dCausalBackwardData>& ragged_conv1d_causal_backward_data,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::RaggedConv1dCausalBackwardData),
          ragged_conv1d_causal_backward_data(ragged_conv1d_causal_backward_data),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledRaggedConv1dCausalBackwardFilter>& ragged_conv1d_causal_backward_filter,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::RaggedConv1dCausalBackwardFilter),
          ragged_conv1d_causal_backward_filter(ragged_conv1d_causal_backward_filter),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const PhysicalExpression& expr,
                           const std::shared_ptr<CompiledScan>& scan,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::Scan),
          expr(expr),
          scan(scan),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledSoftmax>& softmax,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::Softmax),
          softmax(softmax),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledRmsNorm>& rms_norm,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::RmsNorm),
          rms_norm(rms_norm),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledLayerNorm>& layer_norm,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::LayerNorm),
          layer_norm(layer_norm),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const PhysicalExpression& expr,
                           const std::shared_ptr<CompiledDirectConv1d>& direct_conv1d,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::DirectConv1d),
          expr(expr),
          direct_conv1d(direct_conv1d),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const PhysicalExpression& expr,
                           const std::shared_ptr<CompiledDirectConv1dBackward>& direct_conv1d_backward,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::DirectConv1dBackward),
          expr(expr),
          direct_conv1d_backward(direct_conv1d_backward),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const PhysicalExpression& expr,
                           const std::shared_ptr<CompiledLayerNormBackward>& backward,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::LayerNormBackward),
          expr(expr),
          layer_norm_backward(backward),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const PhysicalExpression& expr,
                           const std::shared_ptr<CompiledRmsNormBackward>& rms_norm_backward,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::RmsNormBackward),
          expr(expr),
          rms_norm_backward(rms_norm_backward),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledEmbeddingLookup>& embedding_lookup,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::EmbeddingLookup),
          embedding_lookup(embedding_lookup),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledMatmul>& matmul,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::Matmul),
          matmul(matmul),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledInPlaceRope>& in_place_rope,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::InPlaceRope),
          in_place_rope(in_place_rope),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledAttention>& attention,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::Attention),
          attention(attention),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const PhysicalExpression& expr,
                           const std::shared_ptr<CompiledAttentionBackward>& attention_backward,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::AttentionBackward),
          expr(expr),
          attention_backward(attention_backward),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledConvolution>& convolution,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::Convolution),
          convolution(convolution),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledConvolutionBackward>& convolution_backward,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::ConvolutionBackward),
          convolution_backward(convolution_backward),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledReduceMinMaxBackward>& reduce_minmax_backward,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::ReduceMinMaxBackward),
          reduce_minmax_backward(reduce_minmax_backward),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledScanMinMaxBackward>& scan_minmax_backward,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::ScanMinMaxBackward),
          scan_minmax_backward(scan_minmax_backward),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}
};

struct CompiledValueAlias {
    uint32_t value_id = UINT32_MAX;
    uint32_t source_value_id = UINT32_MAX;
    std::vector<uint64_t> dimensions;
    // Empty strides means a dense contiguous reshape alias. Non-empty strides are element strides
    // relative to the alias base pointer, and element_offset is relative to the source tensor view.
    std::vector<uint64_t> strides;
    uint64_t element_offset = 0;
};

// Compiler-level physical representation for a logical packed ragged value.
// The logical API remains [max_total_values, C] plus canonical offsets. While a
// compatible region is executing, the value may remain materialized as exactly
// one dense [B,C,1,W] allocation, where W is selected from width_capacities.
// Only each row's active prefix is semantically valid. The inactive [L_i,W)
// tail is deliberately undefined; consumers that can observe it are responsible
// for canonicalizing the region they read before doing so.
struct CompiledPaddedRaggedValueRepresentation {
    uint32_t offsets_value_id = UINT32_MAX;
    CompiledPaddedRaggedSequenceLayout layout;
    std::vector<uint64_t> width_capacities;

    bool operator==(const CompiledPaddedRaggedValueRepresentation& other) const = default;
};

// A packed logical value may legally participate in more than one ragged row
// partition before it enters a retained region, so representation capability is
// keyed by both the value and its canonical offsets identity. Conv1D-produced
// values normally have one authoritative key, while packed roots may have more
// than one placement-time capability.
[[nodiscard]] constexpr uint64_t paddedRaggedRepresentationKey(uint32_t value_id, uint32_t offsets_value_id) {
    return (static_cast<uint64_t>(value_id) << 32U) | static_cast<uint64_t>(offsets_value_id);
}

struct CompiledOutputs {
    EquationSignature signature;
    bool broadcast_support = false;

    std::vector<CompiledExecutionStage> stages;
    std::vector<CompiledStageOutput> final_outputs;
    std::vector<CompiledValueAlias> value_aliases;
    std::unordered_map<uint64_t, CompiledPaddedRaggedValueRepresentation> padded_ragged_values;
    // Fused stages that are proven shape-preserving/valuewise and belong to
    // a retained padded region anchored by at least one ragged Conv1D. The map
    // value is the canonical offsets value id for the region.
    std::unordered_map<uint32_t, uint32_t> padded_ragged_fused_stage_offsets;

    [[nodiscard]] RaggedPartitionRequirement raggedPartitionRequirement() const {
        RaggedPartitionRequirement requirements = RaggedPartitionRequirement::NONE;
        for (const CompiledExecutionStage& stage : stages) {
            requirements |= stage.raggedPartitionRequirement();
        }
        return requirements;
    }
};

struct RuntimeDTypeKey {
    std::vector<DataType> root_input_dtypes;

    bool operator==(const RuntimeDTypeKey& other) const = default;
};

struct RuntimeDTypeKeyHash {
    size_t operator()(const RuntimeDTypeKey& k) const noexcept {
        size_t h = 0;

        auto combine = [&](size_t value) noexcept { h ^= value + 0x9e3779b9 + (h << 6) + (h >> 2); };

        combine(std::hash<size_t>{}(k.root_input_dtypes.size()));
        for (DataType dtype : k.root_input_dtypes) {
            combine(std::hash<int>{}(static_cast<int>(dtype)));
        }

        return h;
    }
};

struct RuntimeShapeKey {
    RuntimeDTypeKey dtype_key;
    std::vector<std::vector<uint64_t>> root_input_dims;
    // Convenience-run broadcast kernels bake input element strides into specialized launch code,
    // so same-shape non-dense views with different strides must not share a runtime-shape cache entry.
    std::vector<std::vector<uint64_t>> root_input_strides;

    bool operator==(const RuntimeShapeKey& other) const = default;
};

struct RuntimeShapeKeyHash {
    size_t operator()(const RuntimeShapeKey& k) const noexcept {
        size_t h = RuntimeDTypeKeyHash{}(k.dtype_key);

        auto combine = [&](size_t value) noexcept { h ^= value + 0x9e3779b9 + (h << 6) + (h >> 2); };

        combine(std::hash<size_t>{}(k.root_input_dims.size()));
        for (const std::vector<uint64_t>& dims : k.root_input_dims) {
            combine(std::hash<size_t>{}(dims.size()));
            for (uint64_t d : dims) {
                combine(std::hash<uint64_t>{}(d));
            }
        }

        combine(std::hash<size_t>{}(k.root_input_strides.size()));
        for (const std::vector<uint64_t>& strides : k.root_input_strides) {
            combine(std::hash<size_t>{}(strides.size()));
            for (uint64_t stride : strides) {
                combine(std::hash<uint64_t>{}(stride));
            }
        }

        return h;
    }
};

struct PreparedConvenienceRunStage {
    std::shared_ptr<CompiledEquation> compiled_equation;
    std::vector<std::vector<uint64_t>> expected_output_dims;  // aligned with stage.outputs
};

struct PreparedConvenienceRunPlan {
    std::shared_ptr<CompiledOutputs> compiled_outputs;
    std::vector<PreparedConvenienceRunStage> stages;          // aligned with compiled_outputs->stages
    std::vector<std::string> expected_output_names_in_order;  // stable convenience-run validation order
};

using ConditionalBranchPath = std::vector<uint8_t>;
using ConditionalForwardRetentionMap = std::map<ConditionalBranchPath, std::vector<uint32_t>>;

struct BackwardEquationConfig {
    PhysicalOutputs forward_outputs_template;
    std::vector<std::string> wrt_names;
    std::optional<std::unordered_map<std::string, std::string>> upstream_input_names_by_output;
    bool accumulate_grad_outputs = false;
    // True when this VJP consumes a computed primal, a graph-level conditional
    // predicate, or backend-owned forward state (currently
    // Attention/RMSNorm). Such an equation is not a self-contained standalone
    // executable; it must be stamped through stampForwardBackwardPair() or a
    // training path that binds the matching real-forward state.
    bool requires_real_forward_execution = false;
};

class FusedEquation {
   public:
    static FusedEquation compile(const PhysicalExpression& expr, int device_num);

    static FusedEquation compile(const PhysicalOutputs& outputs, int device_num);

    [[nodiscard]] FusedEquation compileBackward(const std::vector<std::string>& wrt_names = {},
                                                const std::optional<std::string>& upstream_input_name = std::nullopt,
                                                bool accumulate_grad_outputs = false) const;

    [[nodiscard]] FusedEquation compileBackward(const std::vector<std::string>& wrt_names,
                                                const std::unordered_map<std::string, std::string>& upstream_input_names_by_output,
                                                bool accumulate_grad_outputs = false) const;

    [[nodiscard]] StampedExecutionPlan stampSingleOutput(
        const std::unordered_map<std::string, Tensor>& inputs,
        const Stream& stream,
        const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs = {},
        const std::optional<Tensor>& preallocated_output = {},
        const std::vector<uint64_t>& requestedOutputShape = {}) const;
    [[nodiscard]] StampedExecutionPlan stamp(
        const std::unordered_map<std::string, Tensor>& inputs,
        const Stream& stream,
        const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs = {},
        const std::unordered_map<std::string, Tensor>& preallocated_outputs = {},
        const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes = {}) const;

    // Stamp the real forward while retaining selected logical forward values for
    // later backward plans. Retained values are hidden from the public output
    // interface and are exposed only through StampedExecutionPlan::retainedForwardValue().
    // BR3 makes GEMM-related forward rewrites retention-aware: an optimization
    // may replace the retained node itself, but it may not swallow a retained
    // descendant unless a backend auxiliary provider can preserve that value.
    // BR4 adds that provider for qualified cuBLASLt GELU epilogues.
    [[nodiscard]] StampedExecutionPlan stampRetainingForwardValues(
        const std::vector<uint32_t>& logical_forward_node_indices,
        const std::unordered_map<std::string, Tensor>& inputs,
        const Stream& stream,
        const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs = {},
        const std::unordered_map<std::string, Tensor>& preallocated_outputs = {},
        const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes = {}) const;

    // BR4: retain backend-provided forward epilogue auxiliary values separately
    // from logical node outputs. A MatmulEpilogueAux requirement names the fused
    // activation output node whose cuBLASLt GELU_AUX producer owns the exact
    // preactivation needed by DGELU backward.
    // A direct Conv1D fold (ExprNode::direct_conv1d_fold) is the other provider: its stage stores its pre-activation
    // beside its output when it is named here, for epilogues whose derivative the output does not give. Unlike the
    // GELU node, the fold need not be a public output.
    [[nodiscard]] StampedExecutionPlan stampRetainingForwardValues(
        const std::vector<uint32_t>& logical_forward_node_indices,
        const std::vector<uint32_t>& logical_forward_epilogue_aux_node_indices,
        const std::unordered_map<std::string, Tensor>& inputs,
        const Stream& stream,
        const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs = {},
        const std::unordered_map<std::string, Tensor>& preallocated_outputs = {},
        const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes = {}) const;

    // Graph-level conditional variant of retained-forward stamping. Keys are
    // branch paths (0=then, 1=else at each nesting level); node indices remain
    // local to the leaf/child expression identified by that path. Flat forwards
    // use the empty path.
    [[nodiscard]] StampedExecutionPlan stampRetainingForwardValues(
        const ConditionalForwardRetentionMap& logical_forward_node_indices_by_branch_path,
        const ConditionalForwardRetentionMap& logical_forward_epilogue_aux_node_indices_by_branch_path,
        const std::unordered_map<std::string, Tensor>& inputs,
        const Stream& stream,
        const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs = {},
        const std::unordered_map<std::string, Tensor>& preallocated_outputs = {},
        const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes = {}) const;

    // Build the shape/dtype-specialized forward expression AutoDiff should see
    // for training. Eligible GELU epilogues are exposed only when the same
    // physical cuBLASLt operation can emit the auxiliary preactivation; otherwise
    // this returns the BR3-safe unfused graph.
    [[nodiscard]] PhysicalOutputs physicalOutputsForTrainingBackward(
        const std::unordered_map<std::string, Tensor>& inputs,
        const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs = {}) const;

    // Internal execution-planning seam for a backward plan that will be linked
    // immediately to a separately stamped real forward before it can execute.
    // This is intentionally not exposed through the Python FusedEquation API.
    [[nodiscard]] StampedExecutionPlan stampForImmediateCrossPlanBackwardLinking(
        const std::unordered_map<std::string, Tensor>& inputs,
        const Stream& stream,
        const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs = {},
        const std::unordered_map<std::string, Tensor>& preallocated_outputs = {},
        const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes = {}) const;

    // Explicit standalone training pair for the low-level FusedEquation API.
    // Unlike stamp() on a backward equation, this path owns a real forward
    // execution and therefore has a legitimate provider for every computed
    // primal/state required by backward. The caller must run the returned
    // forward plan before the returned backward plan. No forward subtree is
    // reconstructed inside the backward expression.
    [[nodiscard]] std::pair<StampedExecutionPlan, StampedExecutionPlan> stampForwardBackwardPair(
        const std::unordered_map<std::string, Tensor>& inputs,
        const Stream& stream,
        const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs = {},
        const std::unordered_map<std::string, Tensor>& preallocated_backward_outputs = {},
        const std::unordered_map<std::string, std::vector<uint64_t>>& requested_backward_output_shapes = {}) const;

    // Report whether this compiled backward needs the matching real forward
    // execution. Forward equations and root-only backward VJPs return
    // false. Callers can use this to choose between stamp() and the explicit
    // stampForwardBackwardPair() path without probing by exception.
    [[nodiscard]] bool requiresForwardExecutionForBackward() const {
        return backward_config.has_value() && backward_config->requires_real_forward_execution;
    }

    void run(const Tensor& input, Tensor& output, Stream& stream) const;
    void run(const std::unordered_map<std::string, Tensor>& inputs, Tensor& output, Stream& stream) const;
    void run(const std::unordered_map<std::string, Tensor>& inputs,
             const std::unordered_map<std::string, float>& scalar_inputs,
             Tensor& output,
             Stream& stream) const;
    void run(const Tensor& input, std::unordered_map<std::string, Tensor>& outputs, Stream& stream) const;
    void run(const std::unordered_map<std::string, Tensor>& inputs, std::unordered_map<std::string, Tensor>& outputs, Stream& stream) const;
    void run(const std::unordered_map<std::string, Tensor>& inputs,
             const std::unordered_map<std::string, float>& scalar_inputs,
             std::unordered_map<std::string, Tensor>& outputs,
             Stream& stream) const;

    std::vector<std::string> getOutputNames() const;

    [[nodiscard]] const PhysicalOutputs& physicalOutputs() const { return outputs_template; }

    [[nodiscard]] std::vector<std::string> filterTensorInputNamesReachableFromOutputs(
        const std::vector<std::string>& input_names, const std::unordered_set<std::string>& output_names) const;

    std::vector<uint64_t> getOutputShape(const Tensor& input) const;
    std::vector<uint64_t> getOutputShape(const std::unordered_map<std::string, Tensor>& inputs) const;
    std::unordered_map<std::string, std::vector<uint64_t>> getOutputShapes(const Tensor& input) const;
    std::unordered_map<std::string, std::vector<uint64_t>> getOutputShapes(const std::unordered_map<std::string, Tensor>& inputs) const;
    std::unordered_map<std::string, std::vector<uint64_t>> getOutputShapes(
        const std::unordered_map<std::string, Tensor>& inputs,
        const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs) const;
    std::unordered_map<std::string, DataType> getOutputDataTypes(
        const std::unordered_map<std::string, Tensor>& inputs) const;
    std::unordered_map<std::string, DataType> getOutputDataTypes(
        const std::unordered_map<std::string, Tensor>& inputs,
        const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs) const;

    static bool resolveLayout(std::vector<Tensor>& inputs, std::vector<uint64_t>& outputDimensions);

    using ParameterFanOverrideMap = std::unordered_map<std::string, ParameterFanOverride>;

    [[nodiscard]] ParameterFanOverrideMap getParameterFanOverrides(
        const std::unordered_map<std::string, Tensor>& named_inputs,
        const std::unordered_set<std::string>& parameter_names,
        const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs = {},
        const std::unordered_map<std::string, std::vector<uint64_t>>& requested_output_shapes = {}) const;

    [[nodiscard]] std::shared_ptr<CompiledOutputs> compileForInputs(
        const std::unordered_map<std::string, Tensor>& namedInputs,
        const std::unordered_map<std::string, float>& scalarInputs = {},
        const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs = {}) const;

    [[nodiscard]] std::shared_ptr<PreparedConvenienceRunPlan> prepareConvenienceRunPlanForInputs(
        const std::unordered_map<std::string, Tensor>& namedInputs,
        const std::unordered_map<std::string, float>& scalarInputs = {},
        const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs = {}) const;

    [[nodiscard]] static EquationSignature buildSignature(uint32_t num_inputs, int device_num, bool use_fast_math);

   private:
    static FusedEquation compileWithOptions(const PhysicalExpression& expr, int device_num, bool use_fast_math);
    static FusedEquation compileWithOptions(const PhysicalOutputs& outputs, int device_num, bool use_fast_math);

    explicit FusedEquation(PhysicalOutputs outputs_template,
                           int device_num,
                           bool use_fast_math,
                           EquationSignature base_signature,
                           std::optional<BackwardEquationConfig> backward_config = std::nullopt,
                           std::vector<uint32_t> retained_forward_value_node_indices = {},
                           std::vector<uint32_t> retained_forward_epilogue_aux_node_indices = {},
                           ConditionalForwardRetentionMap conditional_retained_forward_value_node_indices = {},
                           ConditionalForwardRetentionMap conditional_retained_forward_epilogue_aux_node_indices = {})
        : outputs_template(std::move(outputs_template)),
          root_inputs(this->outputs_template.expr ? this->outputs_template.expr->inputs : std::vector<NamedInput>{}),
          device_num(device_num),
          use_fast_math(use_fast_math),
          base_signature(std::move(base_signature)),
          backward_config(std::move(backward_config)),
          retained_forward_value_node_indices(std::move(retained_forward_value_node_indices)),
          retained_forward_epilogue_aux_node_indices(std::move(retained_forward_epilogue_aux_node_indices)),
          conditional_retained_forward_value_node_indices(std::move(conditional_retained_forward_value_node_indices)),
          conditional_retained_forward_epilogue_aux_node_indices(
              std::move(conditional_retained_forward_epilogue_aux_node_indices)),
          compiled_outputs_runtime_cache(
              std::make_shared<LruCacheThreadSafe<RuntimeDTypeKey, std::shared_ptr<CompiledOutputs>, RuntimeDTypeKeyHash>>(128)),
          compiled_outputs_shape_cache(
              std::make_shared<LruCacheThreadSafe<RuntimeShapeKey, std::shared_ptr<CompiledOutputs>, RuntimeShapeKeyHash>>(128)),
          convenience_run_plan_cache(
              std::make_shared<LruCacheThreadSafe<RuntimeShapeKey, std::shared_ptr<PreparedConvenienceRunPlan>, RuntimeShapeKeyHash>>(
                  128)) {}

    [[nodiscard]] StampedExecutionPlan stampRetainingForwardValuesImpl(
        const ConditionalForwardRetentionMap& logical_forward_node_indices_by_branch_path,
        const ConditionalForwardRetentionMap& logical_forward_epilogue_aux_node_indices_by_branch_path,
        const std::unordered_map<std::string, Tensor>& inputs,
        const Stream& stream,
        const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
        const std::unordered_map<std::string, Tensor>& preallocated_outputs,
        const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes,
        bool allow_unlinked_backward_for_cross_plan_linking) const;

    [[nodiscard]] StampedExecutionPlan stampImpl(
        const std::unordered_map<std::string, Tensor>& inputs,
        const Stream& stream,
        const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
        const std::unordered_map<std::string, Tensor>& preallocated_outputs,
        const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes,
        bool allow_unlinked_backward_for_cross_plan_linking) const;

    [[nodiscard]] std::shared_ptr<StampedEquation> stampEquation(const std::shared_ptr<CompiledEquation>& compiledEquation,
                                                                 const std::vector<std::string>& inputNames,
                                                                 std::vector<RuntimeInputValue>& inputs,
                                                                 std::vector<Tensor>& outputs,
                                                                 const Stream& stream) const;

    std::shared_ptr<StampedReduction> stampReduction(const std::shared_ptr<CompiledReduction>& compiledReduction,
                                                     const StridedSpan& input,
                                                     const Stream& stream,
                                                     const std::vector<uint64_t>& requested_output_shape) const;

    [[nodiscard]] std::shared_ptr<StampedReduction> stampReduction(const std::shared_ptr<CompiledReduction>& compiledReduction,
                                                                   const StridedSpan& input,
                                                                   const std::optional<Tensor>& preallocatedOutput,
                                                                   const Stream& stream,
                                                                   const std::vector<uint64_t>& requested_output_shape) const;

    [[nodiscard]] std::shared_ptr<StampedArgMinMax> stampArgMinMax(const std::shared_ptr<CompiledArgMinMax>& compiledStage,
                                                                   const StridedSpan& input,
                                                                   const Stream& stream,
                                                                   const std::vector<uint64_t>& requested_output_shape) const;

    [[nodiscard]] std::shared_ptr<StampedArgMinMax> stampArgMinMax(const std::shared_ptr<CompiledArgMinMax>& compiledStage,
                                                                   const StridedSpan& input,
                                                                   const std::optional<Tensor>& preallocatedOutput,
                                                                   const Stream& stream,
                                                                   const std::vector<uint64_t>& requested_output_shape) const;

    [[nodiscard]] std::shared_ptr<StampedSoftmax> stampSoftmax(const std::shared_ptr<CompiledSoftmax>& compiledStage,
                                                               const std::vector<Tensor>& inputs,
                                                               const std::optional<Tensor>& preallocatedOutput,
                                                               const Stream& stream,
                                                               const std::vector<uint64_t>& requested_output_shape) const;

    [[nodiscard]] std::shared_ptr<StampedRmsNorm> stampRmsNorm(const std::shared_ptr<CompiledRmsNorm>& compiledStage,
                                                               Tensor& input,
                                                               Tensor& scale,
                                                               const std::optional<Tensor>& preallocatedOutput,
                                                               const Stream& stream,
                                                               const std::optional<Tensor>& rowPartitionOffsets = std::nullopt,
                                                               bool packedTailPreparedExternally = false) const;

    [[nodiscard]] std::shared_ptr<StampedLayerNorm> stampLayerNorm(
        const std::shared_ptr<CompiledLayerNorm>& compiledStage,
        Tensor& input,
        Tensor& scale,
        Tensor& bias,
        const std::optional<Tensor>& preallocatedOutput,
        const Stream& stream,
        const std::optional<Tensor>& rowPartitionOffsets = std::nullopt) const;

    [[nodiscard]] std::shared_ptr<StampedLayerNormBackward> stampLayerNormBackward(
        const std::shared_ptr<CompiledLayerNormBackward>& compiledStage,
        const Tensor& input, const Tensor& scale, const Tensor& dY,
        const std::vector<std::optional<Tensor>>& preallocatedOutputs,
        const Stream& stream, const std::optional<Tensor>& rowPartitionOffsets) const;

    [[nodiscard]] std::shared_ptr<StampedRmsNormBackward> stampRmsNormBackward(
        const std::shared_ptr<CompiledRmsNormBackward>& compiledStage,
        const Tensor& input,
        const Tensor& scale,
        const Tensor& dY,
        const std::vector<std::optional<Tensor>>& preallocatedOutputs,
        const Stream& stream,
        const std::optional<Tensor>& rowPartitionOffsets = std::nullopt,
        std::shared_ptr<RmsNormForwardState> saved_forward_state = nullptr,
        bool packedTailsPreparedExternally = false) const;

    // lhs / rhs: whole tensors (which convert) or, for a plain MATMUL, strided spans of them.
    [[nodiscard]] std::shared_ptr<StampedMatmul> stampMatmul(const std::shared_ptr<CompiledMatmul>& compiledStage,
                                                             const StridedSpan& lhs,
                                                             const StridedSpan& rhs,
                                                             const std::optional<Tensor>& preallocatedOutput,
                                                             const Stream& stream,
                                                             const std::optional<RuntimeInputValue>& alpha_input = std::nullopt,
                                                             const std::optional<RuntimeInputValue>& beta_input = std::nullopt,
                                                             const std::optional<std::string>& alpha_runtime_name = std::nullopt,
                                                             const std::optional<std::string>& beta_runtime_name = std::nullopt,
                                                             const std::optional<Tensor>& epilogue_aux = std::nullopt,
                                                             const std::optional<Tensor>& preallocatedBgradOutput = std::nullopt,
                                                             const std::optional<Tensor>& rowPartitionOffsets = std::nullopt,
                                                             bool packedTailsPreparedExternally = false,
                                                             const std::optional<MatmulOperands>& group = std::nullopt) const;

    [[nodiscard]] std::shared_ptr<StampedAttention> stampAttention(const std::shared_ptr<CompiledAttention>& compiledStage,
                                                                   const Tensor& q,
                                                                   const Tensor& k,
                                                                   const Tensor& v,
                                                                   const std::optional<Tensor>& bias,
                                                                   const std::optional<Tensor>& seq_len_q,
                                                                   const std::optional<Tensor>& seq_len_kv,
                                                                   const std::optional<Tensor>& q_ragged_offsets,
                                                                   const std::optional<Tensor>& kv_ragged_offsets,
                                                                   const std::optional<Tensor>& page_table_k,
                                                                   const std::optional<Tensor>& page_table_v,
                                                                   const std::optional<Tensor>& dropout_seed,
                                                                   const std::optional<Tensor>& dropout_offset,
                                                                   const std::optional<Tensor>& descale_q,
                                                                   const std::optional<Tensor>& descale_k,
                                                                   const std::optional<Tensor>& descale_v,
                                                                   const std::optional<Tensor>& descale_s,
                                                                   const std::optional<Tensor>& scale_s,
                                                                   const std::optional<Tensor>& scale_o,
                                                                   const std::optional<Tensor>& amax_s,
                                                                   const std::optional<Tensor>& amax_o,
                                                                   std::optional<Tensor> preallocatedOutput,
                                                                   const Stream& stream,
                                                                   std::shared_ptr<AttentionForwardState> forward_state = nullptr) const;

    [[nodiscard]] std::shared_ptr<StampedAttentionBackward> stampAttentionBackward(
        const std::shared_ptr<CompiledAttentionBackward>& compiledStage,
        const Tensor& q,
        const Tensor& k,
        const Tensor& v,
        const std::optional<Tensor>& bias,
        const std::optional<Tensor>& seq_len_q,
        const std::optional<Tensor>& seq_len_kv,
        const std::optional<Tensor>& q_ragged_offsets,
        const std::optional<Tensor>& kv_ragged_offsets,
        const std::optional<Tensor>& dropout_seed,
        const std::optional<Tensor>& dropout_offset,
        const Tensor& dO,
        const std::vector<std::optional<Tensor>>& preallocatedOutputs,
        const Stream& stream,
        std::shared_ptr<AttentionForwardState> saved_forward_state = nullptr) const;

    [[nodiscard]] std::shared_ptr<StampedConvolution> stampConvolution(const std::shared_ptr<CompiledConvolution>& compiledStage,
                                                                       Tensor& input,
                                                                       Tensor& filter,
                                                                       const std::optional<Tensor>& preallocatedOutput,
                                                                       const Stream& stream) const;

    [[nodiscard]] std::shared_ptr<StampedConvolutionBackward> stampConvolutionBackward(
        const std::shared_ptr<CompiledConvolutionBackward>& compiledStage,
        Tensor& input,
        Tensor& grad_output,
        const std::optional<Tensor>& preallocatedOutput,
        const Stream& stream) const;

    [[nodiscard]] std::shared_ptr<StampedMatmul> stampMatmul(const std::shared_ptr<CompiledMatmul>& compiledStage,
                                                             Tensor& lhs,
                                                             Tensor& rhs,
                                                             Tensor& addend,
                                                             const std::optional<Tensor>& preallocatedOutput,
                                                             const Stream& stream,
                                                             const std::optional<RuntimeInputValue>& alpha_input = std::nullopt,
                                                             const std::optional<RuntimeInputValue>& beta_input = std::nullopt,
                                                             const std::optional<std::string>& alpha_runtime_name = std::nullopt,
                                                             const std::optional<std::string>& beta_runtime_name = std::nullopt,
                                                             const std::optional<Tensor>& epilogue_aux = std::nullopt,
                                                             const std::optional<Tensor>& preallocatedBgradOutput = std::nullopt,
                                                             const std::optional<Tensor>& rowPartitionOffsets = std::nullopt,
                                                             bool packedTailsPreparedExternally = false) const;

    [[nodiscard]] std::shared_ptr<StampedReduceMinMaxBackward> stampReduceMinMaxBackward(
        const std::shared_ptr<CompiledReduceMinMaxBackward>& compiledStage,
        const StridedSpan& input,
        Tensor& grad_output,
        const std::optional<Tensor>& preallocatedOutput,
        const Stream& stream) const;

    [[nodiscard]] std::shared_ptr<StampedReduceMinMaxBackward> stampReduceMinMaxBackward(
        const std::shared_ptr<CompiledReduceMinMaxBackward>& compiledStage,
        const StridedSpan& input,
        Tensor& grad_output,
        const std::optional<Tensor>& offsets,
        const std::optional<Tensor>& preallocatedOutput,
        const Stream& stream) const;

    [[nodiscard]] std::shared_ptr<StampedReduceMinMaxBackward> stampReduceMinMaxBackward(
        const std::shared_ptr<CompiledReduceMinMaxBackward>& compiledStage, const StridedSpan& input, Tensor& grad_output, const Stream& stream) const;

    [[nodiscard]] std::shared_ptr<StampedScanMinMaxBackward> stampScanMinMaxBackward(
        const std::shared_ptr<CompiledScanMinMaxBackward>& compiledStage,
        Tensor& input,
        Tensor& grad_output,
        const std::optional<Tensor>& offsets,
        Tensor& output,
        const Stream& stream) const;

    [[nodiscard]] std::shared_ptr<CompiledOutputs> compileForRootValues(
        const std::unordered_map<uint32_t, RuntimeInputValue>& root_values) const;
    [[nodiscard]] PhysicalOutputs buildShapeSpecializedOutputs(const std::unordered_map<uint32_t, RuntimeInputValue>& root_values) const;
    [[nodiscard]] std::shared_ptr<PreparedConvenienceRunPlan> prepareConvenienceRunPlan(
        const std::unordered_map<uint32_t, RuntimeInputValue>& root_values) const;

    [[nodiscard]] std::unordered_map<uint32_t, RuntimeInputValue> bindRootInputs(
        const std::unordered_map<std::string, Tensor>& namedInputs,
        const std::unordered_map<std::string, float>& scalar_inputs = {},
        const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs = {},
        const std::unordered_map<std::string, Tensor>* namedOutputs = nullptr) const;
    [[nodiscard]] std::unordered_map<uint32_t, RuntimeInputValue> bindRootInputsForCompilation(
        const std::unordered_map<std::string, Tensor>& namedInputs,
        const std::unordered_map<std::string, float>& scalar_inputs = {},
        const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs = {},
        const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes = {}) const;

    [[nodiscard]] std::unordered_map<std::string, std::vector<uint64_t>> makeSingleOutputRequestedShapeMap(
        const std::vector<uint64_t>& requestedOutputShape) const;

    const PhysicalOutputs outputs_template;
    const std::vector<NamedInput> root_inputs;
    const int device_num;
    const bool use_fast_math;
    const EquationSignature base_signature;
    const std::optional<BackwardEquationConfig> backward_config;
    const std::vector<uint32_t> retained_forward_value_node_indices;
    const std::vector<uint32_t> retained_forward_epilogue_aux_node_indices;
    const ConditionalForwardRetentionMap conditional_retained_forward_value_node_indices;
    const ConditionalForwardRetentionMap conditional_retained_forward_epilogue_aux_node_indices;

    // Forward equations compile per runtime dtype only. Shape-specialized backward equations
    // compile against runtime shapes so they use a separate cache.
    std::shared_ptr<LruCacheThreadSafe<RuntimeDTypeKey, std::shared_ptr<CompiledOutputs>, RuntimeDTypeKeyHash>>
        compiled_outputs_runtime_cache;
    std::shared_ptr<LruCacheThreadSafe<RuntimeShapeKey, std::shared_ptr<CompiledOutputs>, RuntimeShapeKeyHash>>
        compiled_outputs_shape_cache;
    std::shared_ptr<LruCacheThreadSafe<RuntimeShapeKey, std::shared_ptr<PreparedConvenienceRunPlan>, RuntimeShapeKeyHash>>
        convenience_run_plan_cache;
};

struct SpecializedBroadcastAxis {
    uint64_t dim = 1;
    uint64_t output_stride = 1;
    std::vector<uint64_t> input_strides;  // same order as used_input_slots
};

enum class SpecializedInputLoadKind { ScalarPack, NativeVector };

struct SpecializedBroadcastGroup {
    uint64_t numel = 0;
    std::vector<uint64_t> output_dims;
    // Runtime-resolved local expression node dimensions for this broadcast group.
    // This is normally only needed by index-aware fused emitters, such as a
    // non-terminal transpose consumer, where a child subexpression may need to
    // be evaluated in a different logical index domain than the final output.
    std::vector<std::vector<uint64_t>> node_dims;
    std::vector<uint32_t> output_indices;
    std::vector<uint32_t> used_input_slots;  // sorted, local stage input slots
    // Same order as used_input_slots. False means this input is only consumed by
    // index-aware nodes that compute their own logical-source index, such as
    // strided_view_backward evaluating its view-gradient source. Such inputs do
    // not need the ordinary output-domain broadcast offset variables.
    std::vector<bool> used_input_broadcast_offset_required;
    // Runtime-visible input layouts, same order as used_input_slots. These let
    // index-aware emitters map an arbitrary logical linear index back through a
    // non-dense tensor view without materializing that view first.
    std::vector<std::vector<uint64_t>> used_input_visible_dims;
    std::vector<std::vector<uint64_t>> used_input_visible_strides;
    std::vector<SpecializedInputLoadKind> used_input_load_kinds;
    std::vector<SpecializedBroadcastAxis> active_axes;
};

}  // namespace ThorImplementation

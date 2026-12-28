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
#include "Utilities/Expression/AttentionStage.h"
#include "Utilities/Expression/ConditionalStage.h"
#include "Utilities/Expression/ConvolutionStage.h"
#include "Utilities/Expression/CudaKernelStage.h"
#include "Utilities/Expression/DirectConv1dStage.h"
#include "Utilities/Expression/DirectConvNdStage.h"
#include "Utilities/Expression/EinsumStage.h"
#include "Utilities/Expression/Fp8BlockStoreStage.h"
#include "Utilities/Expression/EmbeddingLookupStage.h"
#include "Utilities/Expression/EquationRunner.h"
#include "Utilities/Expression/ExecutionStageKind.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/InPlaceRopeStage.h"
#include "Utilities/Expression/MatmulStage.h"
#include "Utilities/Expression/ReductionStage.h"
#include "Utilities/Expression/NormStage.h"
#include "Utilities/Expression/PreparationStage.h"
#include "Utilities/Expression/ScanStage.h"
#include "Utilities/Expression/SegmentedStage.h"
#include "Utilities/Expression/SoftmaxStage.h"
#include "Utilities/Expression/SqueezeAxes.h"
#include "Utilities/Expression/StampedEquation.h"
#include "Utilities/Expression/PoolingStage.h"
#include "Utilities/Expression/TakeAlongAxisBackwardStage.h"
#include "Utilities/Expression/UpsamplingStage.h"

namespace ThorImplementation {

enum class MaterializedTensorLayout { RowMajor, Transposed };

struct CompiledStageOutput {
    std::string name;
    uint32_t local_node_idx = UINT32_MAX;
    uint32_t value_id = UINT32_MAX;
    MaterializedTensorLayout materialized_layout = MaterializedTensorLayout::RowMajor;
    // Transposed only: the output of a transpose that takes a rank-1 operand as a row (ExprNode::transpose_vector_as_row),
    // so a [K] value is stored as [K, 1].
    bool transposed_vector_as_row = false;
};

struct ParameterFanOverride {
    std::string input_name;
    uint64_t fan_in = 0;
    uint64_t fan_out = 0;
};

struct CompiledExecutionStage {
    using Kind = ExecutionStageKind;

    const Kind kind;

    PhysicalExpression expr;
#ifdef THOR_DEBUG
    // Diagnostic-only provenance copied from the source physical stage.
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
    const std::shared_ptr<CompiledDirectConvNd> direct_convnd = nullptr;
    const std::shared_ptr<CompiledDirectConvNdBackward> direct_convnd_backward = nullptr;
    const std::shared_ptr<CompiledTakeAlongAxisBackward> take_along_axis_backward = nullptr;
    // A pooling stage, a POOL's or a POOL_BACKWARD's.
    const std::shared_ptr<CompiledPooling> pooling = nullptr;
    // An upsampling stage, an UPSAMPLE's or an UPSAMPLE_BACKWARD's.
    const std::shared_ptr<CompiledUpsampling> upsampling = nullptr;
    const std::shared_ptr<CompiledFp8BlockStore> fp8_block_store = nullptr;
    // An einsum stage, forward (Kind::Einsum) or one operand's gradient (Kind::EinsumBackward).
    const std::shared_ptr<CompiledEinsum> einsum = nullptr;
    // The one of the pointers above that this stage's kind uses, as its payload: what answers for the kind. Null only
    // where that pointer is (a fused stage built before its kernel is compiled, as the emitter tests build them).
    const std::shared_ptr<const CompiledStagePayload> payload = nullptr;

    const std::vector<uint32_t> input_value_ids;
    const std::vector<CompiledStageOutput> outputs;

    // Fused stages retain how many distinct authored logical nodes each
    // post-CSE physical node represents. This is accounting metadata only; it
    // must not affect compilation, cache identity, or execution. Non-fused
    // stages leave it empty.
    const std::vector<uint32_t> logical_node_multiplicities = {};

    [[nodiscard]] DataType outputDType(size_t output_idx) const {
        if (output_idx >= outputs.size()) {
            throw std::runtime_error("CompiledExecutionStage::outputDType output index out of range for stage kind " +
                                     executionStageKindName(kind) + ".");
        }
        if (payload == nullptr) {
            throw std::runtime_error("CompiledExecutionStage::outputDType missing payload for stage kind " +
                                     executionStageKindName(kind) + ".");
        }
        return payload->stageOutputDType(*this, output_idx);
    }

    [[nodiscard]] RaggedPartitionRequirement raggedPartitionRequirement() const {
        if (payload == nullptr) {
            throw std::runtime_error("CompiledExecutionStage::raggedPartitionRequirement missing payload for stage kind " +
                                     executionStageKindName(kind) + ".");
        }
        return payload->raggedPartitionRequirement();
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
          payload(flat),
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
          payload(cuda_kernel),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledReduction>& reduction,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::Reduction),
          reduction(reduction),
          payload(reduction),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledArgMinMax>& arg_minmax,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::ArgMinMax),
          arg_minmax(arg_minmax),
          payload(arg_minmax),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledSegmentedReduction>& segmented_reduction,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::SegmentedReduction),
          segmented_reduction(segmented_reduction),
          payload(segmented_reduction),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledSegmentedBroadcast>& segmented_broadcast,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::SegmentedBroadcast),
          segmented_broadcast(segmented_broadcast),
          payload(segmented_broadcast),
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
          payload(scan),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledSoftmax>& softmax,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::Softmax),
          softmax(softmax),
          payload(softmax),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledRmsNorm>& rms_norm,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::RmsNorm),
          rms_norm(rms_norm),
          payload(rms_norm),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledLayerNorm>& layer_norm,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::LayerNorm),
          layer_norm(layer_norm),
          payload(layer_norm),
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
          payload(direct_conv1d),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const PhysicalExpression& expr,
                           const std::shared_ptr<CompiledDirectConvNd>& direct_convnd,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::DirectConvNd),
          expr(expr),
          direct_convnd(direct_convnd),
          payload(direct_convnd),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const PhysicalExpression& expr,
                           const std::shared_ptr<CompiledDirectConvNdBackward>& direct_convnd_backward,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::DirectConvNdBackward),
          expr(expr),
          direct_convnd_backward(direct_convnd_backward),
          payload(direct_convnd_backward),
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
          payload(direct_conv1d_backward),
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
          payload(backward),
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
          payload(rms_norm_backward),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledEmbeddingLookup>& embedding_lookup,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::EmbeddingLookup),
          embedding_lookup(embedding_lookup),
          payload(embedding_lookup),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledMatmul>& matmul,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::Matmul),
          matmul(matmul),
          payload(matmul),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledInPlaceRope>& in_place_rope,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::InPlaceRope),
          in_place_rope(in_place_rope),
          payload(in_place_rope),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledAttention>& attention,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::Attention),
          attention(attention),
          payload(attention),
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
          payload(attention_backward),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledConvolution>& convolution,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::Convolution),
          convolution(convolution),
          payload(convolution),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledConvolutionBackward>& convolution_backward,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::ConvolutionBackward),
          convolution_backward(convolution_backward),
          payload(convolution_backward),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledReduceMinMaxBackward>& reduce_minmax_backward,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::ReduceMinMaxBackward),
          reduce_minmax_backward(reduce_minmax_backward),
          payload(reduce_minmax_backward),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledScanMinMaxBackward>& scan_minmax_backward,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::ScanMinMaxBackward),
          scan_minmax_backward(scan_minmax_backward),
          payload(scan_minmax_backward),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledTakeAlongAxisBackward>& take_along_axis_backward,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::TakeAlongAxisBackward),
          take_along_axis_backward(take_along_axis_backward),
          payload(take_along_axis_backward),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledPooling>& pooling,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::Pooling),
          pooling(pooling),
          payload(pooling),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledUpsampling>& upsampling,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::Upsampling),
          upsampling(upsampling),
          payload(upsampling),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const std::shared_ptr<CompiledFp8BlockStore>& fp8_block_store,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(Kind::Fp8BlockStore),
          fp8_block_store(fp8_block_store),
          payload(fp8_block_store),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}

    CompiledExecutionStage(const PhysicalExpression& expr,
                           const std::shared_ptr<CompiledEinsum>& einsum,
                           std::vector<uint32_t> input_value_ids,
                           std::vector<CompiledStageOutput> outputs,
                           std::vector<ParameterFanOverride> parameter_fan_overrides = {})
        : kind(einsum != nullptr && einsum->backward ? Kind::EinsumBackward : Kind::Einsum),
          expr(expr),
          einsum(einsum),
          payload(einsum),
          input_value_ids(std::move(input_value_ids)),
          outputs(std::move(outputs)),
          parameter_fan_overrides(std::move(parameter_fan_overrides)) {}
};

struct CompiledValueAlias {
    // How the alias's dimensions come from its source's: a reshape or strided view names them (dimensions); a squeeze
    // or an unsqueeze removes or inserts extent-one axes (axes), which needs the source's dimensions, so it is resolved
    // where they are known.
    enum class Kind : uint8_t { Reshape, Squeeze, Unsqueeze };

    uint32_t value_id = UINT32_MAX;
    uint32_t source_value_id = UINT32_MAX;
    std::vector<uint64_t> dimensions;
    // Empty strides means a dense contiguous reshape alias. Non-empty strides are element strides
    // relative to the alias base pointer, and element_offset is relative to the source tensor view.
    std::vector<uint64_t> strides;
    uint64_t element_offset = 0;
    Kind kind = Kind::Reshape;
    // Squeeze / Unsqueeze: the node's axes (squeeze_axes / unsqueeze_axes), normalized against the source's dims.
    std::vector<uint64_t> axes;
};

struct CompiledOutputs {
    EquationSignature signature;
    bool broadcast_support = false;

    std::vector<CompiledExecutionStage> stages;
    std::vector<CompiledStageOutput> final_outputs;
    std::vector<CompiledValueAlias> value_aliases;
    // Each output's ownership contract, from the outputs this plan was compiled from. A backward's are the
    // shape-specialized rebuild's (buildShapeSpecializedOutputs), not its template's: the template routes one
    // placeholder gradient to every child of a shape-deferred rule, so its outputs look like duplicates there.
    std::unordered_map<std::string, OutputMaterializationContract> output_materialization_by_name;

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
    // An output that is another value's storage under other dimensions (a CompiledValueAlias: a reshape, a squeeze, an
    // unsqueeze, or a transpose that moves no bytes) has no stage that writes it, so no stage here can write the caller's
    // tensor for it: such a run is a stamped plan's, whose producers write the caller's tensors. stages is then empty.
    bool runs_through_stamped_plan = false;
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
    // GEMM-related forward rewrites are retention-aware: an optimization may replace the retained node itself, but it
    // may not swallow a retained descendant unless a backend auxiliary provider (a qualified cuBLASLt GELU epilogue)
    // can preserve that value.
    [[nodiscard]] StampedExecutionPlan stampRetainingForwardValues(
        const std::vector<uint32_t>& logical_forward_node_indices,
        const std::unordered_map<std::string, Tensor>& inputs,
        const Stream& stream,
        const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs = {},
        const std::unordered_map<std::string, Tensor>& preallocated_outputs = {},
        const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes = {}) const;

    // Retains pre-activations separately from logical node outputs (ForwardValueRequirementKind::Preactivation): a
    // direct Conv1D fold (ExprNode::direct_conv1d_fold) or a DIRECT_CONVND named here stores its pre-activation beside
    // its output, for epilogues whose derivative the output does not give. The node need not be a public output.
    [[nodiscard]] StampedExecutionPlan stampRetainingForwardValues(
        const std::vector<uint32_t>& logical_forward_node_indices,
        const std::vector<uint32_t>& logical_forward_preactivation_node_indices,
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
        const ConditionalForwardRetentionMap& logical_forward_preactivation_node_indices_by_branch_path,
        const std::unordered_map<std::string, Tensor>& inputs,
        const Stream& stream,
        const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs = {},
        const std::unordered_map<std::string, Tensor>& preallocated_outputs = {},
        const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes = {}) const;

    // Build the shape/dtype-specialized forward expression AutoDiff should see
    // for training. Eligible GELU epilogues are exposed only when the same
    // physical cuBLASLt operation can emit the auxiliary preactivation; otherwise
    // this returns the retention-safe unfused graph.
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
    // The gradient of ReLU and its like is taken at the forward's output, as a layer's is (gradientAtResultInputNames): the
    // output has to stay what the forward wrote until the backward has run.
    [[nodiscard]] std::pair<StampedExecutionPlan, StampedExecutionPlan> stampForwardBackwardPair(
        const std::unordered_map<std::string, Tensor>& inputs,
        const Stream& stream,
        const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs = {},
        const std::unordered_map<std::string, Tensor>& preallocated_backward_outputs = {},
        const std::unordered_map<std::string, std::vector<uint64_t>>& requested_backward_output_shapes = {}) const;

    // Report whether this compiled backward needs the matching real forward
    // execution. Forward equations and root-only backward VJPs return
    // false. Callers can use this to choose between stamp() and the explicit
    // stampForwardBackwardPair() path without probing by exception. One need is not known before the shapes are: a
    // direct N-d convolution's backward reads its forward's result, or the sums its forward kept, where its gradient
    // takes the derivative there (directConvNdBackwardReadsResult, directConvNdBackwardReadsKeptSums). This is then
    // false, and stamp() throws for the retained value it is missing.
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
    // `outputs` compiled as this equation was (its device and fast-math setting): an equation compiled again from
    // changed outputs (CustomLayer's FP8 block copies).
    [[nodiscard]] FusedEquation compiledLike(const PhysicalOutputs& outputs) const {
        return compileWithOptions(outputs, device_num, use_fast_math);
    }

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
                           std::vector<uint32_t> retained_forward_preactivation_node_indices = {},
                           ConditionalForwardRetentionMap conditional_retained_forward_value_node_indices = {},
                           ConditionalForwardRetentionMap conditional_retained_forward_preactivation_node_indices = {})
        : outputs_template(std::move(outputs_template)),
          root_inputs(this->outputs_template.expr ? this->outputs_template.expr->inputs : std::vector<NamedInput>{}),
          device_num(device_num),
          use_fast_math(use_fast_math),
          base_signature(std::move(base_signature)),
          backward_config(std::move(backward_config)),
          retained_forward_value_node_indices(std::move(retained_forward_value_node_indices)),
          retained_forward_preactivation_node_indices(std::move(retained_forward_preactivation_node_indices)),
          conditional_retained_forward_value_node_indices(std::move(conditional_retained_forward_value_node_indices)),
          conditional_retained_forward_preactivation_node_indices(
              std::move(conditional_retained_forward_preactivation_node_indices)),
          compiled_outputs_runtime_cache(
              std::make_shared<LruCacheThreadSafe<RuntimeDTypeKey, std::shared_ptr<CompiledOutputs>, RuntimeDTypeKeyHash>>(128)),
          compiled_outputs_shape_cache(
              std::make_shared<LruCacheThreadSafe<RuntimeShapeKey, std::shared_ptr<CompiledOutputs>, RuntimeShapeKeyHash>>(128)),
          convenience_run_plan_cache(
              std::make_shared<LruCacheThreadSafe<RuntimeShapeKey, std::shared_ptr<PreparedConvenienceRunPlan>, RuntimeShapeKeyHash>>(
                  128)) {}

    [[nodiscard]] StampedExecutionPlan stampRetainingForwardValuesImpl(
        const ConditionalForwardRetentionMap& logical_forward_node_indices_by_branch_path,
        const ConditionalForwardRetentionMap& logical_forward_preactivation_node_indices_by_branch_path,
        const std::unordered_map<std::string, Tensor>& inputs,
        const Stream& stream,
        const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
        const std::unordered_map<std::string, Tensor>& preallocated_outputs,
        const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes,
        bool allow_unlinked_backward_for_cross_plan_linking) const;

    // The state one stampImpl call shares between its stages, and the helpers that read and extend it
    // (FusedEquationStamp.cpp).
    struct StampContext;
    // A stage's payload stamps the stage through the context (CompiledStagePayload::stampStage).
    friend struct StageStampRequest;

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
                                                               const std::optional<NormFp8RowsTensors>& fp8Rows = std::nullopt) const;

    // fp8Rows: the copy and its scales of a stage that writes its rows so (CompiledLayerNorm::fp8_rows); the rows are
    // then made only where the stage outputs them.
    [[nodiscard]] std::shared_ptr<StampedLayerNorm> stampLayerNorm(
        const std::shared_ptr<CompiledLayerNorm>& compiledStage,
        Tensor& input,
        Tensor& scale,
        Tensor& bias,
        const std::optional<Tensor>& preallocatedOutput,
        const Stream& stream,
        const std::optional<Tensor>& rowPartitionOffsets = std::nullopt,
        const std::optional<NormFp8RowsTensors>& fp8Rows = std::nullopt) const;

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
        std::shared_ptr<RmsNormForwardState> saved_forward_state = nullptr) const;

    // A MATMUL (unscaled: no alpha / beta). lhs / rhs: whole tensors (which convert) or, for a plain MATMUL, strided
    // spans of them.
    [[nodiscard]] std::shared_ptr<StampedMatmul> stampMatmul(const std::shared_ptr<CompiledMatmul>& compiledStage,
                                                             const StridedSpan& lhs,
                                                             const StridedSpan& rhs,
                                                             const std::optional<Tensor>& preallocatedOutput,
                                                             const Stream& stream,
                                                             const std::optional<Tensor>& rowPartitionOffsets = std::nullopt,
                                                             const std::optional<MatmulOperands>& group = std::nullopt,
                                                             const std::optional<std::pair<Tensor, Tensor>>& blockScales =
                                                                 std::nullopt) const;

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
                                                             const std::optional<Tensor>& rowPartitionOffsets = std::nullopt) const;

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
    // bindRootInputs' work. A backward accumulation output is bound from namedOutputs when given, else skipped when
    // skip_accumulation_outputs (bindRootInputsForCompilation makes its buffers), else read from namedInputs.
    [[nodiscard]] std::unordered_map<uint32_t, RuntimeInputValue> bindRootInputValues(
        const std::unordered_map<std::string, Tensor>& namedInputs,
        const std::unordered_map<std::string, float>& scalar_inputs,
        const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
        const std::unordered_map<std::string, Tensor>* namedOutputs,
        bool skip_accumulation_outputs) const;
    [[nodiscard]] std::unordered_map<uint32_t, RuntimeInputValue> bindRootInputsForCompilation(
        const std::unordered_map<std::string, Tensor>& namedInputs,
        const std::unordered_map<std::string, float>& scalar_inputs = {},
        const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs = {},
        const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes = {}) const;

    // The backward equation of this forward from its built backward outputs: both compileBackward forms end here.
    [[nodiscard]] FusedEquation backwardEquationFor(
        PhysicalOutputs backward_outputs,
        const std::vector<std::string>& wrt_names,
        const std::optional<std::unordered_map<std::string, std::string>>& upstream_input_names_by_output,
        bool accumulate_grad_outputs) const;

    [[nodiscard]] std::unordered_map<std::string, std::vector<uint64_t>> makeSingleOutputRequestedShapeMap(
        const std::vector<uint64_t>& requestedOutputShape) const;

    const PhysicalOutputs outputs_template;
    const std::vector<NamedInput> root_inputs;
    const int device_num;
    const bool use_fast_math;
    const EquationSignature base_signature;
    const std::optional<BackwardEquationConfig> backward_config;
    const std::vector<uint32_t> retained_forward_value_node_indices;
    const std::vector<uint32_t> retained_forward_preactivation_node_indices;
    const ConditionalForwardRetentionMap conditional_retained_forward_value_node_indices;
    const ConditionalForwardRetentionMap conditional_retained_forward_preactivation_node_indices;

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
    // A reshape in this group merges or splits an axis along which an operand below it broadcasts ([B, S, H] minus a
    // [B, 1, H] mean, reshaped to [B*S, H]). Output-domain broadcast strides cannot express that operand, so the stage
    // is emitted index-mapped: each node evaluated in its own dims (node_dims), one element per thread.
    bool index_mapped_reshape = false;
};

}  // namespace ThorImplementation

#include "Utilities/Expression/NormStage.h"

#include <stdexcept>
#include <string>

#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "Utilities/Common/GpuMemoryDiagnostics.h"
#include "Utilities/Common/Rounding.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/EquationCompilerInternal.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/StampedEquationInternal.h"
#include "Utilities/TensorOperations/DeepLearning/LayerNormForward.h"

// The compile functions came from EquationCompiler.cpp, which uses namespace std.
using namespace std;

namespace ThorImplementation {

PackedRowNormBuckets::PackedRowNormBuckets(const char* what,
                                           uint64_t packed_row_capacity,
                                           uint64_t ragged_batch_size,
                                           const Tensor& input,
                                           const std::optional<Tensor>& row_partition_offsets)
    : what(what),
      packed_row_capacity(packed_row_capacity),
      ragged_batch_size(ragged_batch_size),
      row_partition_offsets(row_partition_offsets) {
    if (packed_row_capacity == 0) {
        throw std::runtime_error(std::string("Packed-row ") + what + " requires a packed row capacity.");
    }
    if (!row_partition_offsets.has_value() || ragged_batch_size == 0) {
        throw std::runtime_error(std::string("Packed-row ") + what + " requires an explicit row-partition runtime binding.");
    }
    const std::vector<uint64_t> input_dims = input.getDimensions();
    if (input_dims.size() != 2 || input_dims[0] % packed_row_capacity != 0) {
        throw std::runtime_error(std::string("Packed-row ") + what +
                                 " requires logical [outer, hidden] input whose outer dimension is divisible by packed_row_capacity.");
    }
    outer_per_packed_row = input_dims[0] / packed_row_capacity;
    if (outer_per_packed_row == 0) {
        throw std::runtime_error(std::string("Packed-row ") + what + " outer samples per packed row must be non-zero.");
    }
    capacity_rows = makeRaggedRmsNormCapacityBuckets(packed_row_capacity);
}

std::vector<uint64_t> PackedRowNormBuckets::outerExtents() const {
    std::vector<uint64_t> outers;
    outers.reserve(capacity_rows.size());
    for (const uint64_t rows : capacity_rows) {
        outers.push_back(rows * outer_per_packed_row);
    }
    return outers;
}

PackedRowNormBuckets::Selection PackedRowNormBuckets::select() const {
    if (!packed() || !row_partition_offsets.has_value()) {
        throw std::runtime_error(std::string("Packed-row ") + what + " is missing its row-partition runtime binding.");
    }
    RowPartitionRuntime row_partition =
        RowPartitionRuntime::fromHostStateCarrier(row_partition_offsets.value(), ragged_batch_size, packed_row_capacity);
    Selection selection;
    selection.active_rows = row_partition.requireHostActiveValueCount();
    selection.selected_rows =
        selection.active_rows == 0 ? capacity_rows.front() : chooseRaggedMatmulCapacityBucket(selection.active_rows, capacity_rows);
    selection.selected_outer = selection.selected_rows * outer_per_packed_row;
    return selection;
}

// A LayerNorm's scale is [hidden] or [samples, hidden] (inferLayerNormOutputDims).
static uint64_t samplesOfScale(const std::vector<uint64_t>& scale_dims) { return scale_dims.size() == 2 ? scale_dims[0] : 1; }

// Which of a norm stage's outputs is which, where its outputs are the FP8 copy along rows of its rows and that copy's
// scales (and the rows themselves or not); none where they are the rows alone. The routes quantize the norm's node.
static std::optional<NormFp8Rows> normFp8RowsOf(const PhysicalExpression& expr, const std::vector<CompiledStageOutput>& outputs, const char* what) {
    // A stage of the rows alone is as it always was: its outputs are checked where they are stamped.
    bool routes = false;
    for (const CompiledStageOutput& output : outputs)
        routes = routes || (output.local_node_idx < expr.nodes.size() && isFp8BlockRouteOp(expr.nodes[output.local_node_idx].op));
    if (!routes) return std::nullopt;
    std::optional<size_t> copy, scales, values;
    std::optional<DataType> fp8;
    for (size_t i = 0; i < outputs.size(); ++i) {
        const uint32_t local = outputs[i].local_node_idx;
        if (local >= expr.nodes.size()) throw std::runtime_error(std::string(what) + " stage output node is out of range.");
        if (local == expr.output_node) {
            if (values.has_value()) throw std::runtime_error(std::string(what) + " stage writes its rows once.");
            values = i;
            continue;
        }
        const ExprNode& route = expr.nodes[local];
        if ((route.op != ExprOp::FP8_BLOCKS_ALONG_ROWS && route.op != ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS) || route.lhs != expr.output_node ||
            !route.output_dtype.has_value()) {
            throw std::runtime_error(std::string(what) + " stage writes its rows, and at most their FP8 copy along rows with its scales.");
        }
        if (route.op == ExprOp::FP8_BLOCKS_ALONG_ROWS) {
            if (copy.has_value() || (route.output_dtype != DataType::FP8_E4M3 && route.output_dtype != DataType::FP8_E5M2))
                throw std::runtime_error(std::string(what) + " stage writes one FP8 copy of its rows, E4M3 or E5M2.");
            copy = i;
            fp8 = route.output_dtype;
        } else {
            if (scales.has_value() || route.output_dtype != DataType::UINT8)
                throw std::runtime_error(std::string(what) + " stage writes its copy's UINT8 scales once.");
            scales = i;
        }
    }
    if (!copy.has_value() || !scales.has_value()) throw std::runtime_error(std::string(what) + " stage writes its FP8 copy with its scales.");
    return NormFp8Rows{.fp8 = fp8.value(), .values_output = values, .copy_output = copy.value(), .scales_output = scales.value()};
}

// What the stage's output of that index is: the rows, the copy or the scales.
static DataType normOutputDType(const std::optional<NormFp8Rows>& fp8_rows, size_t output_idx, DataType rows_dtype) {
    if (!fp8_rows.has_value()) return rows_dtype;
    if (output_idx == fp8_rows->copy_output) return fp8_rows->fp8;
    if (output_idx == fp8_rows->scales_output) return DataType::UINT8;
    return rows_dtype;
}

static std::vector<uint64_t> normOutputDims(const std::optional<NormFp8Rows>& fp8_rows, size_t output_idx, std::vector<uint64_t> rows_dims) {
    if (fp8_rows.has_value() && output_idx == fp8_rows->scales_output) {
        if (rows_dims.size() != 2) throw std::runtime_error("A norm's FP8 copy is of [rows, hidden] rows.");
        return {static_cast<uint64_t>(thor::rounding::ue8m0ScaleBytes(rows_dims[0], rows_dims[1]))};
    }
    return rows_dims;
}

// The copy and its scales as stamped: the stage's preallocated ones (a plan output's), or new.
static NormFp8RowsTensors normFp8RowsTensors(const NormFp8Rows& fp8_rows,
                                             const Tensor& input,
                                             const std::optional<Tensor>& copy,
                                             const std::optional<Tensor>& scales) {
    const std::vector<uint64_t> dims = input.getDimensions();
    NormFp8RowsTensors tensors;
    tensors.copy = copy.has_value() ? copy.value() : Tensor(input.getPlacement(), TensorDescriptor(fp8_rows.fp8, dims));
    tensors.scales = scales.has_value() ? scales.value()
                                        : Tensor(input.getPlacement(), TensorDescriptor(DataType::UINT8, normOutputDims(fp8_rows, fp8_rows.scales_output, dims)));
    if (tensors.copy.getDataType() != fp8_rows.fp8 || tensors.copy.getDimensions() != dims || tensors.copy.getPlacement() != input.getPlacement() ||
        tensors.scales.getDataType() != DataType::UINT8 || tensors.scales.getPlacement() != input.getPlacement() ||
        tensors.scales.getTotalNumElements() < thor::rounding::ue8m0ScaleBytes(dims.at(0), dims.at(1))) {
        throw std::runtime_error("A norm's FP8 copy is [rows, hidden] of its FP8 type and its scales the copy's UINT8 bytes, on the input's GPU.");
    }
    return tensors;
}

// Which of a norm backward stage's outputs is the gradient that `op` makes; none where it is not asked for.
static std::optional<size_t> gradientOutput(const CompiledExecutionStage& stage, ExprOp op) {
    for (size_t output = 0; output < stage.outputs.size(); ++output)
        if (stage.expr.nodes.at(stage.outputs[output].local_node_idx).op == op) return output;
    return std::nullopt;
}

static void ensureNormExecutionWorkspace(StageScratch& workspace,
                                            const TensorPlacement& placement,
                                            uint64_t required_bytes,
                                            std::string_view category,
                                            std::string_view detail) {
    workspace.ensureBytes(placement, required_bytes, category, detail);
}

void CompiledRmsNorm::checkTensors(const Tensor& inputTensor, const Tensor& scaleTensor, const Tensor& outputTensor) const {
    const std::vector<uint64_t> inputDims = inputTensor.getDimensions();
    const std::vector<uint64_t> scaleDims = scaleTensor.getDimensions();
    const std::vector<uint64_t> outputDims = outputTensor.getDimensions();
    if (inputDims.size() != 2 || outputDims.size() != 2) {
        throw std::runtime_error("Thor RMSNorm expression stage requires rank-2 logical [outer, hidden] input/output tensors.");
    }
    if (scaleDims.size() != 1) {
        throw std::runtime_error("Thor RMSNorm expression stage requires a rank-1 [hidden] scale tensor.");
    }
    if (inputDims != outputDims) {
        throw std::runtime_error("Thor RMSNorm expression stage input/output dimensions must match.");
    }
    if (inputDims[1] != normalized_feature_count || scaleDims[0] != normalized_feature_count) {
        throw std::runtime_error("Thor RMSNorm expression stage hidden dimension does not match the compiled stage.");
    }
    if (inputTensor.getDataType() != input_dtype) {
        throw std::runtime_error("Thor RMSNorm expression stage input dtype does not match compiled dtype.");
    }
    if (scaleTensor.getDataType() != scale_dtype) {
        throw std::runtime_error("Thor RMSNorm expression stage scale dtype does not match compiled dtype.");
    }
    if (outputTensor.getDataType() != output_dtype) {
        throw std::runtime_error("Thor RMSNorm expression stage output dtype does not match compiled dtype.");
    }
}

DataType CompiledRmsNormBackward::outputDTypeFor(ExprOp op) const {
    switch (op) {
        case ExprOp::RMSNORM_BACKWARD_X:
            return dx_dtype;
        case ExprOp::RMSNORM_BACKWARD_SCALE:
            return dscale_dtype;
        default:
            throw std::runtime_error("CompiledRmsNormBackward::outputDTypeFor received a non-RMSNorm-backward op.");
    }
}

void CompiledRmsNormBackward::checkTensors(const Tensor& inputTensor,
                                           const Tensor& scaleTensor,
                                           const Tensor& dyTensor,
                                           const Tensor& dxTensor,
                                           const Tensor& dscaleTensor) const {
    const std::vector<uint64_t> inputDims = inputTensor.getDimensions();
    if (inputDims.size() != 2 || dyTensor.getDimensions() != inputDims || dxTensor.getDimensions() != inputDims) {
        throw std::runtime_error("Thor RMSNorm backward stage requires rank-2 x/dy/dx tensors with identical dimensions.");
    }
    if (scaleTensor.getDimensions() != std::vector<uint64_t>{normalized_feature_count} ||
        dscaleTensor.getDimensions() != std::vector<uint64_t>{normalized_feature_count}) {
        throw std::runtime_error("Thor RMSNorm backward stage requires rank-1 scale/dscale tensors matching hidden size.");
    }
    if (inputDims[1] != normalized_feature_count) {
        throw std::runtime_error("Thor RMSNorm backward hidden dimension does not match the compiled stage.");
    }
    if (inputTensor.getDataType() != input_dtype || scaleTensor.getDataType() != scale_dtype ||
        dyTensor.getDataType() != dy_dtype || dxTensor.getDataType() != dx_dtype || dscaleTensor.getDataType() != dscale_dtype) {
        throw std::runtime_error("Thor RMSNorm backward tensor dtype does not match the compiled stage.");
    }
}

// What Thor's LayerNorm kernels take: FP16, BF16 or FP32 rows in and out, FP32 scale and bias (one type) and FP32
// arithmetic, a positive epsilon. A configuration outside that is the caller's, reported as invalid_argument (as the
// other norms' descriptors report theirs).
static bool isLayerNormIoDType(DataType dtype) {
    return dtype == DataType::FP16 || dtype == DataType::BF16 || dtype == DataType::FP32;
}

static void requireLayerNormContract(const char* what,
                                     DataType input_dtype,
                                     DataType output_dtype,
                                     DataType scale_dtype,
                                     DataType bias_dtype,
                                     DataType compute_dtype,
                                     double epsilon) {
    const std::string prefix = std::string(what) + ": ";
    if (!isLayerNormIoDType(input_dtype) || !isLayerNormIoDType(output_dtype)) {
        throw std::invalid_argument(prefix + "input and output must be fp16, bf16 or fp32; got " + TensorDescriptor::getElementTypeName(input_dtype) +
                                 " and " + TensorDescriptor::getElementTypeName(output_dtype) + ".");
    }
    if (scale_dtype != DataType::FP32 || bias_dtype != DataType::FP32) {
        throw std::invalid_argument(prefix + "scale and bias are currently required to be fp32.");
    }
    if (compute_dtype != DataType::FP32) {
        throw std::invalid_argument(prefix + "compute is currently required to be fp32.");
    }
    if (!(epsilon > 0.0)) {
        throw std::invalid_argument(prefix + "epsilon must be > 0.");
    }
}

void CompiledLayerNorm::checkTensors(const Tensor& inputTensor,
                                     const Tensor& scaleTensor,
                                     const Tensor& biasTensor,
                                     const Tensor& outputTensor) const {
    const std::vector<uint64_t> input_dims = inputTensor.getDimensions();
    if (input_dims.size() != 2 || outputTensor.getDimensions() != input_dims || input_dims[0] == 0) {
        throw std::runtime_error(
            "Thor LayerNorm expression stage requires rank-2 logical [outer, hidden] input/output tensors.");
    }
    (void)inferLayerNormOutputDims(*this, input_dims, scaleTensor.getDimensions(), biasTensor.getDimensions());
    if (packed_row_capacity != 0 && scaleTensor.getDimensions().size() != 1) {
        throw std::runtime_error("Thor LayerNorm expression stage: ragged rows take one scale and bias.");
    }
    if (inputTensor.getDataType() != input_dtype || scaleTensor.getDataType() != scale_dtype ||
        biasTensor.getDataType() != bias_dtype || outputTensor.getDataType() != output_dtype) {
        throw std::runtime_error("Thor LayerNorm expression stage tensor dtype does not match compiled metadata.");
    }
    requireLayerNormContract("Thor LayerNorm expression stage", input_dtype, output_dtype, scale_dtype, bias_dtype, compute_dtype, epsilon);
}

DataType CompiledLayerNormBackward::outputDTypeFor(ExprOp op) const {
    switch (op) {
        case ExprOp::LAYERNORM_BACKWARD_X: return dx_dtype;
        case ExprOp::LAYERNORM_BACKWARD_SCALE: return dscale_dtype;
        case ExprOp::LAYERNORM_BACKWARD_BIAS: return dbias_dtype;
        default: throw std::runtime_error("Expected LayerNorm backward output route.");
    }
}

void CompiledLayerNormBackward::checkTensors(const Tensor& input,
                                             const Tensor& scale,
                                             const Tensor& dy,
                                             const Tensor& dx,
                                             const Tensor& dscale,
                                             const Tensor& dbias) const {
    const std::vector<uint64_t> dims = input.getDimensions();
    if (dims.size() != 2 || dims[1] != normalized_feature_count ||
        dy.getDimensions() != dims || dx.getDimensions() != dims) {
        throw std::runtime_error("LayerNorm backward x/dY/dX must be rank-2 [outer,hidden] with identical shape.");
    }
    const std::vector<uint64_t> affine_dims = scale.getDimensions();
    const bool one = affine_dims == std::vector<uint64_t>{normalized_feature_count};
    const bool a_sample = packed_row_capacity == 0 && affine_dims.size() == 2 && affine_dims[1] == normalized_feature_count &&
                          affine_dims[0] != 0 && dims[0] % affine_dims[0] == 0;
    if (!(one || a_sample) || dscale.getDimensions() != affine_dims || dbias.getDimensions() != affine_dims) {
        throw std::runtime_error("LayerNorm backward affine tensors must have shape [hidden], or [samples, hidden] where the rows are dense.");
    }
    if (input.getDataType() != input_dtype || dy.getDataType() != dy_dtype ||
        dx.getDataType() != dx_dtype || scale.getDataType() != scale_dtype ||
        dscale.getDataType() != dscale_dtype || dbias.getDataType() != dbias_dtype) {
        throw std::runtime_error("LayerNorm backward tensor dtype does not match compiled metadata.");
    }
    if (dy_dtype != input_dtype || dx_dtype != input_dtype) {
        throw std::runtime_error("LayerNorm backward requires dY, dX and x in one dtype.");
    }
    requireLayerNormContract("LayerNorm backward", input_dtype, dy_dtype, scale_dtype, scale_dtype, compute_dtype, epsilon);
}

StampedRmsNorm::StampedRmsNorm(std::shared_ptr<CompiledRmsNorm> compiled,
                               const Tensor& input,
                               const Tensor& scale,
                               const Tensor& output,
                               const Stream& stream,
                               std::optional<Tensor> row_partition_offsets,
                               std::shared_ptr<RmsNormForwardState> forward_state,
                               std::optional<NormFp8RowsTensors> fp8_rows)
    : compiled_rms_norm(std::move(compiled)),
      input(input),
      scale(scale),
      row_partition_offsets(std::move(row_partition_offsets)),
      output(output),
      stream(stream),
      forward_state(forward_state ? std::move(forward_state) : std::make_shared<RmsNormForwardState>()),
      fp8_rows(std::move(fp8_rows)) {
    if (!compiled_rms_norm) {
        throw std::runtime_error("StampedRmsNorm requires a compiled RMSNorm payload.");
    }
    if (compiled_rms_norm->packed_row_capacity != 0) {
        packed_buckets = PackedRowNormBuckets("RMSNorm",
                                              compiled_rms_norm->packed_row_capacity,
                                              compiled_rms_norm->ragged_batch_size,
                                              this->input,
                                              this->row_partition_offsets);
    }
    if (compiled_rms_norm->fp8_rows.has_value() != this->fp8_rows.has_value() ||
        (this->fp8_rows.has_value() && compiled_rms_norm->fp8_rows->values_output.has_value() != this->output.isInitialized())) {
        throw std::runtime_error("Thor RMSNorm expression stage: its tensors are not the outputs it was compiled for.");
    }
    if (this->fp8_rows.has_value()) {
        // Dense rows only, of the input's type (ExecutionPlanner joins no other norm with its store).
        compiled_rms_norm->checkTensors(this->input, this->scale, this->output.isInitialized() ? this->output : this->input);
        if (compiled_rms_norm->packed_row_capacity != 0 || compiled_rms_norm->output_dtype != compiled_rms_norm->input_dtype ||
            !normForwardFp8RowsCovers(compiled_rms_norm->input_dtype, compiled_rms_norm->normalized_feature_count)) {
            throw std::runtime_error("Thor RMSNorm expression stage: no kernel writes these rows as an FP8 copy.");
        }
        fp8_kernel.emplace(compiled_rms_norm->input_dtype, compiled_rms_norm->fp8_rows->fp8, compiled_rms_norm->normalized_feature_count,
                           this->input.getPlacement().getDeviceNum());
    } else {
        compiled_rms_norm->checkTensors(this->input, this->scale, this->output);
        if (!layerNormForwardKernelCovers(this->input, this->output, compiled_rms_norm->normalized_feature_count)) {
            throw std::runtime_error("Thor RMSNorm expression stage: the forward kernel does not take these tensors.");
        }
        kernel.emplace(this->input, this->output, this->scale, std::nullopt, compiled_rms_norm->normalized_feature_count);
    }

    if (this->forward_state->retain_for_backward && !this->forward_state->inv_variance.isInitialized()) {
        ScopedGpuAllocationContext allocation_context("rmsnorm_forward_inv_variance");
        this->forward_state->inv_variance =
            Tensor(input.getPlacement(), TensorDescriptor(DataType::FP32, {input.getDimensions().at(0)}));
    }
}

std::optional<uint64_t> StampedRmsNorm::runtimeLogicalFlopCount(uint64_t valid_example_count) const {
    if (!compiled_rms_norm || compiled_rms_norm->packed_row_capacity == 0) {
        return std::nullopt;
    }
    if (!row_partition_offsets.has_value() || compiled_rms_norm->ragged_batch_size == 0) {
        return std::nullopt;
    }
    const std::optional<uint64_t> logical_numel = runtimePackedLogicalNumel(
        row_partition_offsets.value(),
        compiled_rms_norm->ragged_batch_size,
        compiled_rms_norm->packed_row_capacity,
        input,
        "StampedRmsNorm::runtimeLogicalFlopCount",
        valid_example_count);
    if (!logical_numel.has_value()) {
        return std::nullopt;
    }
    return raggedFlopCheckedMul(logical_numel.value(), 6, "StampedRmsNorm::runtimeLogicalFlopCount");
}

std::optional<uint64_t> StampedRmsNorm::runtimeLogicalByteCount(uint64_t valid_example_count) const noexcept {
    try {
        if (!compiled_rms_norm || compiled_rms_norm->packed_row_capacity == 0 ||
            !row_partition_offsets.has_value() || compiled_rms_norm->ragged_batch_size == 0) {
            return std::nullopt;
        }
        const std::optional<uint64_t> logical_numel = runtimePackedLogicalNumel(
            row_partition_offsets.value(),
            compiled_rms_norm->ragged_batch_size,
            compiled_rms_norm->packed_row_capacity,
            input,
            "StampedRmsNorm::runtimeLogicalByteCount",
            valid_example_count);
        if (!logical_numel.has_value()) {
            return std::nullopt;
        }
        if (logical_numel.value() == 0) {
            return 0;
        }
        uint64_t bytes = logicalTensorBytesForActiveElements(
            logical_numel.value(), input, "StampedRmsNorm::runtimeLogicalByteCount input");
        bytes = raggedFlopCheckedAdd(bytes, scale.getArraySizeInBytes(), "StampedRmsNorm::runtimeLogicalByteCount scale");
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForActiveElements(
                logical_numel.value(), output, "StampedRmsNorm::runtimeLogicalByteCount output"),
            "StampedRmsNorm::runtimeLogicalByteCount output");
        return bytes;
    } catch (...) {
        return std::nullopt;
    }
}

void StampedRmsNorm::run() { runOn(stream); }

void StampedRmsNorm::runOn(Stream& run_stream) const {
    // Dense: every row. Packed: the active rows only (Thor's kernels read nothing past them).
    uint64_t rows = input.getDimensions().at(0);
    uint64_t active_rows = 0;
    if (compiled_rms_norm->packed_row_capacity != 0) {
        active_rows = packed_buckets.select().active_rows;
        rows = active_rows * packed_buckets.outerPerPackedRow();
    }
    const bool training = forward_state->retain_for_backward;
    if (training && !forward_state->inv_variance.isInitialized()) {
        throw std::runtime_error("Stamped RMSNorm training forward state was not prepared before execution.");
    }
    if (training)
        forward_state->has_valid_state = false;
    if (rows != 0 && fp8_kernel.has_value()) {
        fp8_kernel->launch(input,
                           output.isInitialized() ? std::optional<Tensor>(output) : std::nullopt,
                           fp8_rows->copy,
                           fp8_rows->scales,
                           scale,
                           std::nullopt,
                           std::nullopt,
                           training ? std::optional<Tensor>(forward_state->inv_variance) : std::nullopt,
                           rows,
                           rows,
                           false,
                           compiled_rms_norm->epsilon,
                           run_stream);
    } else if (rows != 0) {
        kernel->launch(input,
                       output,
                       scale,
                       std::nullopt,
                       std::nullopt,
                       training ? std::optional<Tensor>(forward_state->inv_variance) : std::nullopt,
                       rows,
                       rows,
                       false,
                       compiled_rms_norm->epsilon,
                       run_stream);
    }
    if (training) {
        forward_state->packed_active_rows = active_rows;
        forward_state->packed_selected_rows = active_rows;
        forward_state->has_valid_state = true;
    }
}

std::vector<Tensor> StampedRmsNorm::alsoWrites() const {
    if (!forward_state->retain_for_backward) return {};
    return {forward_state->inv_variance};
}

void StampedRmsNorm::ranFused() const {
    if (!forward_state->retain_for_backward) return;
    // Only a dense stage is fused (CompiledRmsNorm::stageFusion): it has no active rows.
    forward_state->packed_active_rows = 0;
    forward_state->packed_selected_rows = 0;
    forward_state->has_valid_state = true;
}

StageFusion CompiledRmsNorm::stageFusion(const CompiledExecutionStage& stage,
                                         const std::vector<StageFusionTensor>& inputs,
                                         const std::vector<StageFusionTensor>& outputs) const {
    checkStageArity(stage);
    if (packed_row_capacity != 0) return StageFusion::no("its rows are the batch's (ragged rows)");
    if (fp8_rows.has_value()) return StageFusion::no("it stores its rows as an FP8 copy along rows");
    if (inputs.size() != 2 || (outputs.size() != 1 && outputs.size() != 2)) {
        throw std::invalid_argument("An RMSNorm stage's fusion takes x, scale and y, and the inverse RMS or not.");
    }
    NormForwardFusion norm;
    norm.input_dtype = inputs[0].dtype;
    norm.output_dtype = outputs[0].dtype;
    norm.rows = inputs[0].dims.at(0);
    norm.features = normalized_feature_count;
    norm.epsilon = epsilon;
    norm.centered = false;
    norm.input = inputs[0].tensor;
    norm.scale = inputs[1].tensor;
    norm.output = outputs[0].tensor;
    if (outputs.size() == 2) norm.inv_std = outputs[1].tensor;
    return {{fusableNormForward(norm)}, {}};
}

void StampedRmsNorm::retainForwardStateForBackward() {
    if (!forward_state->retain_for_backward) {
        // A state produced before retention was requested would have come from an
        // inference forward and therefore cannot contain training invVariance.
        forward_state->has_valid_state = false;
    }
    forward_state->retain_for_backward = true;
    if (!forward_state->inv_variance.isInitialized()) {
        ScopedGpuAllocationContext allocation_context("rmsnorm_forward_inv_variance");
        forward_state->inv_variance =
            Tensor(input.getPlacement(), TensorDescriptor(DataType::FP32, {input.getDimensions().at(0)}));
    }
}

bool StampedRmsNorm::canProvideForwardStateFor(const CompiledRmsNormBackward& backward,
                                              const Tensor& input_tensor,
                                              const Tensor& scale_tensor,
                                              const Tensor& dy_tensor,
                                              const std::optional<Tensor>& backward_row_partition_offsets) const {
    const bool packed_offsets_match =
        compiled_rms_norm->packed_row_capacity == 0
            ? !row_partition_offsets.has_value() && !backward_row_partition_offsets.has_value()
            : row_partition_offsets.has_value() && backward_row_partition_offsets.has_value() &&
                  tensorMatches(row_partition_offsets.value(), backward_row_partition_offsets.value());
    return packed_offsets_match && tensorMatches(input, input_tensor) && tensorMatches(scale, scale_tensor) &&
           dy_tensor.getDimensions() == output.getDimensions() && dy_tensor.getDataType() == backward.dy_dtype &&
           compiled_rms_norm->normalized_feature_count == backward.normalized_feature_count &&
           compiled_rms_norm->packed_row_capacity == backward.packed_row_capacity &&
           compiled_rms_norm->ragged_batch_size == backward.ragged_batch_size &&
           compiled_rms_norm->epsilon == backward.epsilon && compiled_rms_norm->input_dtype == backward.input_dtype &&
           compiled_rms_norm->scale_dtype == backward.scale_dtype && compiled_rms_norm->output_dtype == backward.dy_dtype &&
           compiled_rms_norm->compute_dtype == backward.compute_dtype;
}

std::optional<uint64_t> StampedRmsNormBackward::runtimeLogicalFlopCount(uint64_t valid_example_count) const {
    if (!compiled_rms_norm_backward || compiled_rms_norm_backward->packed_row_capacity == 0) {
        return std::nullopt;
    }
    if (!row_partition_offsets.has_value() || compiled_rms_norm_backward->ragged_batch_size == 0) {
        return std::nullopt;
    }
    const std::optional<uint64_t> logical_numel = runtimePackedLogicalNumel(
        row_partition_offsets.value(),
        compiled_rms_norm_backward->ragged_batch_size,
        compiled_rms_norm_backward->packed_row_capacity,
        input,
        "StampedRmsNormBackward::runtimeLogicalFlopCount",
        valid_example_count);
    if (!logical_numel.has_value()) {
        return std::nullopt;
    }
    return raggedFlopCheckedMul(logical_numel.value(), 12, "StampedRmsNormBackward::runtimeLogicalFlopCount");
}

std::optional<uint64_t> StampedRmsNormBackward::runtimeLogicalByteCount(uint64_t valid_example_count) const noexcept {
    try {
        if (!compiled_rms_norm_backward || compiled_rms_norm_backward->packed_row_capacity == 0 ||
            !row_partition_offsets.has_value() || compiled_rms_norm_backward->ragged_batch_size == 0 ||
            (!compiled_rms_norm_backward->produces_dx && !compiled_rms_norm_backward->produces_dscale)) {
            return std::nullopt;
        }
        const std::optional<uint64_t> logical_numel = runtimePackedLogicalNumel(
            row_partition_offsets.value(),
            compiled_rms_norm_backward->ragged_batch_size,
            compiled_rms_norm_backward->packed_row_capacity,
            input,
            "StampedRmsNormBackward::runtimeLogicalByteCount",
            valid_example_count);
        if (!logical_numel.has_value()) {
            return std::nullopt;
        }

        // Match the fixed-shape semantic boundary rather than cuDNN's
        // physical ABI. x/scale/dY are logical reads when the active prefix is
        // non-empty. dX is an active-prefix write only when that route was
        // authored. dScale is a fixed-size requested result: even an empty
        // semantic prefix produces the zero parameter-gradient tensor.
        uint64_t bytes = 0;
        if (logical_numel.value() != 0) {
            bytes = logicalTensorBytesForActiveElements(
                logical_numel.value(), input, "StampedRmsNormBackward::runtimeLogicalByteCount input");
            bytes = raggedFlopCheckedAdd(
                bytes, scale.getArraySizeInBytes(), "StampedRmsNormBackward::runtimeLogicalByteCount scale");
            bytes = raggedFlopCheckedAdd(
                bytes,
                logicalTensorBytesForActiveElements(
                    logical_numel.value(), dY, "StampedRmsNormBackward::runtimeLogicalByteCount dY"),
                "StampedRmsNormBackward::runtimeLogicalByteCount dY");
            if (compiled_rms_norm_backward->produces_dx) {
                bytes = raggedFlopCheckedAdd(
                    bytes,
                    logicalTensorBytesForActiveElements(
                        logical_numel.value(), dX, "StampedRmsNormBackward::runtimeLogicalByteCount dX"),
                    "StampedRmsNormBackward::runtimeLogicalByteCount dX");
            }
        }
        if (compiled_rms_norm_backward->produces_dscale) {
            bytes = raggedFlopCheckedAdd(
                bytes, dScale.getArraySizeInBytes(), "StampedRmsNormBackward::runtimeLogicalByteCount dScale");
        }
        return bytes;
    } catch (...) {
        return std::nullopt;
    }
}

StampedRmsNormBackward::StampedRmsNormBackward(std::shared_ptr<CompiledRmsNormBackward> compiled,
                                               const Tensor& input,
                                               const Tensor& scale,
                                               const Tensor& dY,
                                               const Tensor& dX,
                                               const Tensor& dScale,
                                               const Stream& stream,
                                               std::optional<Tensor> row_partition_offsets,
                                               std::shared_ptr<RmsNormForwardState> saved_forward_state)
    : compiled_rms_norm_backward(std::move(compiled)),
      input(input),
      scale(scale),
      dY(dY),
      dX(dX),
      dScale(dScale),
      row_partition_offsets(std::move(row_partition_offsets)),
      stream(stream),
      outputs({dX, dScale}),
      saved_forward_state(std::move(saved_forward_state)) {
    if (!compiled_rms_norm_backward) {
        throw std::runtime_error("StampedRmsNormBackward requires a compiled RMSNorm backward payload.");
    }
    if (compiled_rms_norm_backward->packed_row_capacity != 0) {
        packed_buckets = PackedRowNormBuckets("RMSNorm backward",
                                              compiled_rms_norm_backward->packed_row_capacity,
                                              compiled_rms_norm_backward->ragged_batch_size,
                                              this->input,
                                              this->row_partition_offsets);
    }
    compiled_rms_norm_backward->checkTensors(this->input, this->scale, this->dY, this->dX, this->dScale);

    // Thor's plan and its workspace (the dScale partial rows); element loads where a tensor is not 16-byte aligned.
    PackedLayerNormBackwardTuning tuning;
    tuning.scalar = !(this->input.isAligned(16) && this->dY.isAligned(16) && this->dX.isAligned(16) && this->scale.isAligned(16));
    backward_plan = planPackedNormBackward(this->input.getDataType(),
                                           1,
                                           this->input.getDimensions().at(0),
                                           this->input.getDimensions().at(1),
                                           static_cast<int>(this->input.getPlacement().getDeviceNum()),
                                           tuning);
    ensureNormExecutionWorkspace(backward_workspace,
                                 this->input.getPlacement(),
                                 backward_plan.workspaceBytes,
                                 "rmsnorm_backward",
                                 "input=" + this->input.getDescriptor().toString() + " packed_capacity=" +
                                     std::to_string(compiled_rms_norm_backward->packed_row_capacity));
}

bool StampedRmsNormBackward::tryLinkForwardStateFrom(const std::shared_ptr<StampedRmsNorm>& forward) {
    if (!forward ||
        !forward->canProvideForwardStateFor(*compiled_rms_norm_backward, input, scale, dY, row_partition_offsets)) {
        return false;
    }
    forward->retainForwardStateForBackward();
    std::shared_ptr<RmsNormForwardState> candidate = forward->getForwardState();
    if (candidate == nullptr || !candidate->retain_for_backward || !candidate->inv_variance.isInitialized()) {
        throw std::runtime_error("RMSNorm forward provider failed to retain complete state for linked backward execution.");
    }
    saved_forward_state = std::move(candidate);
    return true;
}

void StampedRmsNormBackward::run() { runOn(stream); }

const RmsNormForwardState& StampedRmsNormBackward::forwardState() const {
    const std::shared_ptr<RmsNormForwardState>& state = saved_forward_state;
    if (state == nullptr) {
        throw std::runtime_error(
            "RMSNorm backward is not linked to its matching retained real-forward state; "
            "forward replay is not a supported correctness path.");
    }
    if (!state->has_valid_state || !state->inv_variance.isInitialized()) {
        throw std::runtime_error("RMSNorm backward requires statistics from its matching real training forward.");
    }
    return *state;
}

Tensor StampedRmsNormBackward::workspaceFor(const Stream& run_stream) const {
    std::optional<Tensor> workspace = backward_workspace.tensorFor(run_stream, "RMSNorm backward");
    if (!workspace.has_value()) {
        throw std::runtime_error("RMSNorm backward was not prepared.");
    }
    return std::move(*workspace);
}

std::vector<Tensor> StampedRmsNormBackward::alsoReads() const {
    if (saved_forward_state == nullptr || !saved_forward_state->inv_variance.isInitialized()) return {};
    return {saved_forward_state->inv_variance};
}

std::vector<Tensor> StampedRmsNormBackward::alsoWrites() const {
    if (compiled_rms_norm_backward->packed_row_capacity != 0 || backward_plan.strips != 1) return {};
    if (!fused_partials.has_value())
        fused_partials = fusedNormBackwardTensors(backward_plan);
    return {fused_partials->scale, fused_partials->bias};
}

StageFusion StampedRmsNormBackward::stageFusion(const CompiledExecutionStage& stage,
                                                const std::vector<StageFusionTensor>& inputs,
                                                const std::vector<StageFusionTensor>& outputs) const {
    compiled_rms_norm_backward->checkStageArity(stage);
    if (compiled_rms_norm_backward->packed_row_capacity != 0) return StageFusion::no("its rows are the batch's (ragged rows)");
    if (backward_plan.strips != 1) return StageFusion::no("its rows are wider than a block of threads");
    if (outputs.size() != stage.outputs.size() + 2 || (inputs.size() != 3 && inputs.size() != 4))
        throw std::invalid_argument("An RMSNorm backward stage's fusion takes x, scale, dY and the forward's statistic, its outputs and their partial rows.");
    if (inputs.size() != 4) return StageFusion::no("its forward keeps no statistics");
    const std::optional<size_t> dx = gradientOutput(stage, ExprOp::RMSNORM_BACKWARD_X);
    if (!dx.has_value()) return StageFusion::no("it has no gradient of x");
    NormBackwardFusion norm;
    norm.x = inputs[0].tensor;
    norm.scale = inputs[1].tensor;
    norm.dY = inputs[2].tensor;
    norm.inv_std = inputs[3].tensor;
    norm.dX = outputs[*dx].tensor;
    norm.partial_scale = outputs[stage.outputs.size()].tensor;
    norm.partial_bias = outputs[stage.outputs.size() + 1].tensor;
    return {{fusableNormBackward(backward_plan, norm)}, {}};
}

void StampedRmsNormBackward::runRestOn(Stream& run_stream) const {
    (void)forwardState();
    if (!fused_partials.has_value()) throw std::logic_error("RMSNorm backward: no fused kernel has made its partial rows.");
    finalizeFusedNormBackward(backward_plan, *fused_partials, dScale, std::nullopt, workspaceFor(run_stream), run_stream.getStream());
}

void StampedRmsNormBackward::runOn(Stream& run_stream) const {
    const RmsNormForwardState& state = forwardState();
    // Dense: every row. Packed: the active rows only (a reduction over a bucket would add its inactive rows).
    uint64_t rows = input.getDimensions().at(0);
    if (compiled_rms_norm_backward->packed_row_capacity != 0) {
        const uint64_t active_rows = packed_buckets.select().active_rows;
        if (state.packed_active_rows != active_rows || state.packed_selected_rows < active_rows) {
            throw std::runtime_error("Packed RMSNorm backward active extent differs from its retained forward.");
        }
        rows = active_rows * packed_buckets.outerPerPackedRow();
    }
    launchPackedNormBackward(backward_plan, input, scale, dY, std::nullopt, state.inv_variance, dX, dScale, std::nullopt,
                             workspaceFor(run_stream), run_stream.getStream(), rows);
}

StampedLayerNorm::StampedLayerNorm(std::shared_ptr<CompiledLayerNorm> compiled,
                                   Tensor input,
                                   Tensor scale,
                                   Tensor bias,
                                   Tensor output,
                                   const Stream& stream,
                                   std::optional<Tensor> row_partition_offsets,
                                   std::shared_ptr<LayerNormForwardState> forward_state,
                                   std::optional<NormFp8RowsTensors> fp8_rows)
    : compiled_layer_norm(std::move(compiled)),
      input(std::move(input)),
      scale(std::move(scale)),
      bias(std::move(bias)),
      row_partition_offsets(std::move(row_partition_offsets)),
      output(std::move(output)),
      stream(stream),
      forward_state(forward_state ? std::move(forward_state) : std::make_shared<LayerNormForwardState>()),
      fp8_rows(std::move(fp8_rows)) {
    if (!compiled_layer_norm) throw std::invalid_argument("StampedLayerNorm requires a compiled stage.");
    // Even if a caller supplies a retained state object, statistics from a
    // different stamped executable may never authorize backward here.
    this->forward_state->has_valid_state = false;
    const bool packed = compiled_layer_norm->packed_row_capacity != 0;
    if (packed != this->row_partition_offsets.has_value()) {
        throw std::runtime_error("LayerNorm row-partition binding does not match the compiled packed-row contract.");
    }
    if (packed) {
        packed_buckets = PackedRowNormBuckets("LayerNorm",
                                              compiled_layer_norm->packed_row_capacity,
                                              compiled_layer_norm->ragged_batch_size,
                                              this->input,
                                              this->row_partition_offsets);
    }
    // Checked as compileLayerNorm checks them (shapes, types, FP32 parameters and compute).
    if (compiled_layer_norm->fp8_rows.has_value() != this->fp8_rows.has_value() ||
        (this->fp8_rows.has_value() && compiled_layer_norm->fp8_rows->values_output.has_value() != this->output.isInitialized())) {
        throw std::runtime_error("Thor LayerNorm expression stage: its tensors are not the outputs it was compiled for.");
    }
    if (this->fp8_rows.has_value()) {
        // Dense rows only, of the input's type (ExecutionPlanner joins no other norm with its store).
        compiled_layer_norm->checkTensors(this->input, this->scale, this->bias, this->output.isInitialized() ? this->output : this->input);
        if (packed || compiled_layer_norm->output_dtype != compiled_layer_norm->input_dtype ||
            !normForwardFp8RowsCovers(compiled_layer_norm->input_dtype, compiled_layer_norm->normalized_feature_count)) {
            throw std::runtime_error("Thor LayerNorm expression stage: no kernel writes these rows as an FP8 copy.");
        }
        fp8_kernel.emplace(compiled_layer_norm->input_dtype, compiled_layer_norm->fp8_rows->fp8, compiled_layer_norm->normalized_feature_count,
                           this->input.getPlacement().getDeviceNum());
    } else {
        compiled_layer_norm->checkTensors(this->input, this->scale, this->bias, this->output);
        if (!layerNormForwardKernelCovers(this->input, this->output, compiled_layer_norm->normalized_feature_count)) {
            throw std::runtime_error("Thor LayerNorm expression stage: the forward kernel does not take these tensors.");
        }
        kernel.emplace(this->input, this->output, this->scale, this->bias, compiled_layer_norm->normalized_feature_count);
    }
    if (this->forward_state->retain_for_backward) {
        retainForwardStateForBackward();
    }
}

void StampedLayerNorm::retainForwardStateForBackward() {
    // Retention is a placement-time transition: no plan construction or
    // statistics allocation is permitted while executing a batch.
    if (!forward_state->retain_for_backward) {
        forward_state->has_valid_state = false;
    }
    prepared_training_forward = true;
    forward_state->retain_for_backward = true;
    const uint64_t outer = input.getDimensions().at(0);
    if (!forward_state->mean.isInitialized()) {
        ScopedGpuAllocationContext allocation_context("layernorm_forward_mean");
        forward_state->mean = Tensor(input.getPlacement(), TensorDescriptor(DataType::FP32, {outer}));
    }
    if (!forward_state->inv_variance.isInitialized()) {
        ScopedGpuAllocationContext allocation_context("layernorm_forward_inv_variance");
        forward_state->inv_variance = Tensor(input.getPlacement(), TensorDescriptor(DataType::FP32, {outer}));
    }
    if (forward_state->mean.getDimensions() != std::vector<uint64_t>{outer} ||
        forward_state->inv_variance.getDimensions() != std::vector<uint64_t>{outer} ||
        forward_state->mean.getPlacement() != input.getPlacement() ||
        forward_state->inv_variance.getPlacement() != input.getPlacement() ||
        forward_state->mean.getDataType() != DataType::FP32 ||
        forward_state->inv_variance.getDataType() != DataType::FP32) {
        throw std::runtime_error("LayerNorm retained statistics must be stamp-local FP32 [outer] tensors.");
    }
}

bool StampedLayerNorm::canProvideForwardStateFor(
    const CompiledLayerNormBackward& backward,
    const Tensor& backward_input,
    const Tensor& backward_scale,
    const Tensor& backward_dy,
    const std::optional<Tensor>& backward_row_partition_offsets) const {
    const bool partition_matches = compiled_layer_norm->packed_row_capacity == 0
        ? !row_partition_offsets.has_value() && !backward_row_partition_offsets.has_value()
        : row_partition_offsets.has_value() && backward_row_partition_offsets.has_value() &&
            tensorMatches(row_partition_offsets.value(), backward_row_partition_offsets.value());
    return partition_matches && tensorMatches(input, backward_input) && tensorMatches(scale, backward_scale) &&
           backward_dy.getDimensions() == output.getDimensions() &&
           backward_dy.getDataType() == compiled_layer_norm->output_dtype &&
           backward_dy.getPlacement() == output.getPlacement() &&
           compiled_layer_norm->normalized_feature_count == backward.normalized_feature_count &&
           compiled_layer_norm->packed_row_capacity == backward.packed_row_capacity &&
           compiled_layer_norm->ragged_batch_size == backward.ragged_batch_size &&
           compiled_layer_norm->epsilon == backward.epsilon &&
           compiled_layer_norm->input_dtype == backward.input_dtype &&
           compiled_layer_norm->scale_dtype == backward.scale_dtype &&
           compiled_layer_norm->output_dtype == backward.dy_dtype &&
           compiled_layer_norm->compute_dtype == backward.compute_dtype;
}

std::optional<uint64_t> StampedLayerNorm::runtimeLogicalFlopCount(uint64_t valid_example_count) const {
    if (!compiled_layer_norm || compiled_layer_norm->packed_row_capacity == 0) {
        return std::nullopt;
    }
    if (!row_partition_offsets.has_value() || compiled_layer_norm->ragged_batch_size == 0) {
        return std::nullopt;
    }
    const std::optional<uint64_t> logical_numel = runtimePackedLogicalNumel(
        row_partition_offsets.value(),
        compiled_layer_norm->ragged_batch_size,
        compiled_layer_norm->packed_row_capacity,
        input,
        "StampedLayerNorm::runtimeLogicalFlopCount",
        valid_example_count);
    if (!logical_numel.has_value()) {
        return std::nullopt;
    }
    return raggedFlopCheckedMul(logical_numel.value(), 8, "StampedLayerNorm::runtimeLogicalFlopCount");
}

std::optional<uint64_t> StampedLayerNorm::runtimeLogicalByteCount(uint64_t valid_example_count) const noexcept {
    try {
        if (!compiled_layer_norm || compiled_layer_norm->packed_row_capacity == 0 ||
            !row_partition_offsets.has_value() || compiled_layer_norm->ragged_batch_size == 0) {
            return std::nullopt;
        }
        const std::optional<uint64_t> logical_numel = runtimePackedLogicalNumel(
            row_partition_offsets.value(),
            compiled_layer_norm->ragged_batch_size,
            compiled_layer_norm->packed_row_capacity,
            input,
            "StampedLayerNorm::runtimeLogicalByteCount",
            valid_example_count);
        if (!logical_numel.has_value()) {
            return std::nullopt;
        }
        if (logical_numel.value() == 0) {
            return 0;
        }
        uint64_t bytes = logicalTensorBytesForActiveElements(
            logical_numel.value(), input, "StampedLayerNorm::runtimeLogicalByteCount input");
        bytes = raggedFlopCheckedAdd(bytes, scale.getArraySizeInBytes(), "StampedLayerNorm::runtimeLogicalByteCount scale");
        bytes = raggedFlopCheckedAdd(bytes, bias.getArraySizeInBytes(), "StampedLayerNorm::runtimeLogicalByteCount bias");
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForActiveElements(
                logical_numel.value(), output, "StampedLayerNorm::runtimeLogicalByteCount output"),
            "StampedLayerNorm::runtimeLogicalByteCount output");
        return bytes;
    } catch (...) {
        return std::nullopt;
    }
}

void StampedLayerNorm::runOn(Stream& run_stream) const {
    // Dense: every row. Packed: the active rows only (row-local, so the rows past them need nothing).
    uint64_t rows = input.getDimensions().at(0);
    uint64_t active_rows = 0;
    if (compiled_layer_norm->packed_row_capacity != 0) {
        active_rows = packed_buckets.select().active_rows;
        rows = active_rows * packed_buckets.outerPerPackedRow();
    }
    const uint64_t rows_per_scale = rows / samplesOfScale(scale.getDimensions());
    const bool training = prepared_training_forward;
    if (training && (!forward_state || !forward_state->retain_for_backward || !forward_state->mean.isInitialized() ||
                     !forward_state->inv_variance.isInitialized())) {
        throw std::runtime_error("LayerNorm training forward was not prepared at placement time.");
    }
    if (training)
        forward_state->has_valid_state = false;
    if (rows != 0 && fp8_kernel.has_value()) {
        fp8_kernel->launch(input,
                           output.isInitialized() ? std::optional<Tensor>(output) : std::nullopt,
                           fp8_rows->copy,
                           fp8_rows->scales,
                           scale,
                           bias,
                           training ? std::optional<Tensor>(forward_state->mean) : std::nullopt,
                           training ? std::optional<Tensor>(forward_state->inv_variance) : std::nullopt,
                           rows,
                           rows_per_scale,
                           true,
                           compiled_layer_norm->epsilon,
                           run_stream);
    } else if (rows != 0) {
        kernel->launch(input,
                       output,
                       scale,
                       bias,
                       training ? std::optional<Tensor>(forward_state->mean) : std::nullopt,
                       training ? std::optional<Tensor>(forward_state->inv_variance) : std::nullopt,
                       rows,
                       rows_per_scale,
                       true,
                       compiled_layer_norm->epsilon,
                       run_stream);
    }
    if (training) {
        // The packed backward checks that the forward covered its active rows: the kernel ran exactly those.
        forward_state->packed_active_rows = active_rows;
        forward_state->packed_selected_rows = active_rows;
        forward_state->has_valid_state = true;
    } else if (compiled_layer_norm->packed_row_capacity != 0 && active_rows == 0) {
        forward_state->has_valid_state = false;
        forward_state->packed_active_rows = 0;
        forward_state->packed_selected_rows = 0;
    }
}

std::vector<Tensor> StampedLayerNorm::alsoWrites() const {
    if (!prepared_training_forward) return {};
    return {forward_state->mean, forward_state->inv_variance};
}

void StampedLayerNorm::ranFused() const {
    if (!prepared_training_forward) return;
    // Only a dense stage is fused (CompiledLayerNorm::stageFusion): it has no active rows.
    forward_state->packed_active_rows = 0;
    forward_state->packed_selected_rows = 0;
    forward_state->has_valid_state = true;
}

StageFusion CompiledLayerNorm::stageFusion(const CompiledExecutionStage& stage,
                                           const std::vector<StageFusionTensor>& inputs,
                                           const std::vector<StageFusionTensor>& outputs) const {
    checkStageArity(stage);
    if (packed_row_capacity != 0) return StageFusion::no("its rows are the batch's (ragged rows)");
    if (fp8_rows.has_value()) return StageFusion::no("it stores its rows as an FP8 copy along rows");
    if (inputs.size() != 3 || (outputs.size() != 1 && outputs.size() != 3)) {
        throw std::invalid_argument("A LayerNorm stage's fusion takes x, scale, bias and y, and the mean and inverse variance or neither.");
    }
    NormForwardFusion norm;
    norm.input_dtype = inputs[0].dtype;
    norm.output_dtype = outputs[0].dtype;
    norm.rows = inputs[0].dims.at(0);
    norm.features = normalized_feature_count;
    norm.rows_per_scale = norm.rows / samplesOfScale(inputs[1].dims);
    norm.epsilon = epsilon;
    norm.input = inputs[0].tensor;
    norm.scale = inputs[1].tensor;
    norm.bias = inputs[2].tensor;
    norm.output = outputs[0].tensor;
    if (outputs.size() == 3) {
        norm.mean = outputs[1].tensor;
        norm.inv_std = outputs[2].tensor;
    }
    return {{fusableNormForward(norm)}, {}};
}

StampedLayerNormBackward::StampedLayerNormBackward(
    std::shared_ptr<CompiledLayerNormBackward> backward_compiled,
    const Tensor& backward_input,
    const Tensor& backward_scale,
    const Tensor& backward_dy,
    const Tensor& backward_dx,
    const Tensor& backward_dscale,
    const Tensor& backward_dbias,
    const Stream& execution_stream,
    std::optional<Tensor> offsets)
    : compiled(std::move(backward_compiled)),
      input(backward_input),
      scale(backward_scale),
      dY(backward_dy),
      dX(backward_dx),
      dScale(backward_dscale),
      dBias(backward_dbias),
      row_partition_offsets(std::move(offsets)),
      stream(execution_stream),
      outputs({dX, dScale, dBias}) {
    if (!compiled) {
        throw std::invalid_argument("StampedLayerNormBackward requires compiled metadata.");
    }
    const bool packed = compiled->packed_row_capacity != 0;
    if (packed != row_partition_offsets.has_value()) {
        throw std::runtime_error("LayerNorm backward row-partition binding does not match packed contract.");
    }
    // Checked as compileLayerNormBackward checks them. Both routes run Thor's kernel: dense on every row, packed on the
    // active rows only (a reduction over a capacity bucket would add its inactive rows). Its plan and workspace (the
    // dScale / dBias partial rows) are made here.
    compiled->checkTensors(input, scale, dY, dX, dScale, dBias);
    if (packed) {
        if (compiled->ragged_batch_size == 0 || compiled->normalized_feature_count == 0 ||
            input.getDimensions().at(0) % compiled->packed_row_capacity != 0 ||
            input.getDimensions().at(0) < compiled->packed_row_capacity) {
            throw std::runtime_error("Packed LayerNorm backward requires a valid physical outer extent.");
        }
    }
    // Element loads where a tensor is not 16-byte aligned (the kernel's vectors need it).
    PackedLayerNormBackwardTuning tuning;
    tuning.scalar = !(input.isAligned(16) && dY.isAligned(16) && dX.isAligned(16) && scale.isAligned(16));
    const uint64_t rows = input.getDimensions().at(0), hidden = input.getDimensions().at(1);
    const int gpu = static_cast<int>(input.getPlacement().getDeviceNum());
    if (scale.getDimensions().size() == 2) {
        const uint64_t samples = samplesOfScale(scale.getDimensions());
        backward_plan = planPackedNormBackward(input.getDataType(), samples, rows / samples, hidden, gpu, tuning);
    } else {
        backward_plan = planPackedLayerNormBackward(input.getDataType(), rows, hidden, gpu, tuning);
    }
    ensureNormExecutionWorkspace(workspace,
                                    input.getPlacement(),
                                    backward_plan.workspaceBytes,
                                    packed ? "layernorm_backward_packed" : "layernorm_backward",
                                    "input=" + input.getDescriptor().toString());
}

bool StampedLayerNormBackward::tryLinkForwardStateFrom(const std::shared_ptr<StampedLayerNorm>& forward) {
    if (!forward || !forward->canProvideForwardStateFor(*compiled, input, scale, dY, row_partition_offsets)) {
        return false;
    }
    forward->retainForwardStateForBackward();
    std::shared_ptr<LayerNormForwardState> state = forward->trainingForwardState();
    if (!state || !state->retain_for_backward || !state->mean.isInitialized() ||
        !state->inv_variance.isInitialized()) {
        throw std::runtime_error("LayerNorm forward provider did not retain complete state.");
    }
    saved_forward_state = std::move(state);
    return true;
}

const LayerNormForwardState& StampedLayerNormBackward::forwardState() const {
    const auto& state = saved_forward_state;
    if (!state || !state->has_valid_state || !state->mean.isInitialized() ||
        !state->inv_variance.isInitialized()) {
        throw std::runtime_error("LayerNorm backward requires statistics from its matching real training forward.");
    }
    return *state;
}

Tensor StampedLayerNormBackward::workspaceFor(const Stream& run_stream) const {
    std::optional<Tensor> workspace_tensor = workspace.tensorFor(run_stream, "LayerNorm backward");
    if (!workspace_tensor.has_value()) {
        throw std::runtime_error("LayerNorm backward was not prepared.");
    }
    return std::move(*workspace_tensor);
}

std::vector<Tensor> StampedLayerNormBackward::alsoReads() const {
    const auto& state = saved_forward_state;
    if (!state || !state->mean.isInitialized() || !state->inv_variance.isInitialized()) return {};
    return {state->mean, state->inv_variance};
}

std::vector<Tensor> StampedLayerNormBackward::alsoWrites() const {
    if (compiled->packed_row_capacity != 0 || backward_plan.strips != 1) return {};
    if (!fused_partials.has_value())
        fused_partials = fusedNormBackwardTensors(backward_plan);
    return {fused_partials->scale, fused_partials->bias};
}

StageFusion StampedLayerNormBackward::stageFusion(const CompiledExecutionStage& stage,
                                                  const std::vector<StageFusionTensor>& inputs,
                                                  const std::vector<StageFusionTensor>& outputs) const {
    compiled->checkStageArity(stage);
    if (compiled->packed_row_capacity != 0) return StageFusion::no("its rows are the batch's (ragged rows)");
    if (backward_plan.strips != 1) return StageFusion::no("its rows are wider than a block of threads");
    if (outputs.size() != stage.outputs.size() + 2 || (inputs.size() != 3 && inputs.size() != 5))
        throw std::invalid_argument("A LayerNorm backward stage's fusion takes x, scale, dY and the forward's statistics, its outputs and their partial rows.");
    if (inputs.size() != 5) return StageFusion::no("its forward keeps no statistics");
    const std::optional<size_t> dx = gradientOutput(stage, ExprOp::LAYERNORM_BACKWARD_X);
    if (!dx.has_value()) return StageFusion::no("it has no gradient of x");
    NormBackwardFusion norm;
    norm.x = inputs[0].tensor;
    norm.scale = inputs[1].tensor;
    norm.dY = inputs[2].tensor;
    norm.mean = inputs[3].tensor;
    norm.inv_std = inputs[4].tensor;
    norm.dX = outputs[*dx].tensor;
    norm.partial_scale = outputs[stage.outputs.size()].tensor;
    norm.partial_bias = outputs[stage.outputs.size() + 1].tensor;
    return {{fusableNormBackward(backward_plan, norm)}, {}};
}

void StampedLayerNormBackward::runRestOn(Stream& run_stream) const {
    (void)forwardState();
    if (!fused_partials.has_value()) throw std::logic_error("LayerNorm backward: no fused kernel has made its partial rows.");
    finalizeFusedNormBackward(backward_plan, *fused_partials, dScale, dBias, workspaceFor(run_stream), run_stream.getStream());
}

void StampedLayerNormBackward::runOn(Stream& run_stream) const {
    const LayerNormForwardState& state = forwardState();
    if (backward_plan.sampled) {
        launchPackedNormBackward(backward_plan, input, scale, dY, state.mean, state.inv_variance, dX, dScale, dBias, workspaceFor(run_stream),
                                 run_stream.getStream());
        return;
    }
    uint64_t rows = input.getDimensions().at(0);
    if (compiled->packed_row_capacity != 0) {
        if (!row_partition_offsets.has_value()) {
            throw std::runtime_error("Packed LayerNorm backward is missing its original HOST_EXTENT carrier.");
        }
        const RowPartitionRuntime partition = RowPartitionRuntime::fromHostStateCarrier(
            row_partition_offsets.value(), compiled->ragged_batch_size, compiled->packed_row_capacity);
        const uint64_t active_values = partition.requireHostActiveValueCount();
        // Multiple independently-normalized outer samples may belong to each
        // logical packed value; the physical tensor has [capacity*outer_per_value,H].
        const uint64_t outer_per_value = input.getDimensions().at(0) / compiled->packed_row_capacity;
        rows = active_values * outer_per_value;
        if (state.packed_active_rows != active_values ||
            (active_values != 0 && state.packed_selected_rows < active_values) ||
            (active_values == 0 && state.packed_selected_rows != 0)) {
            throw std::runtime_error("Packed LayerNorm backward active extent differs from its retained forward.");
        }
        // On zero active values the forward published a valid empty marker; the launch writes zero affine gradients
        // without reading stale statistics or dY.
    }
    // The claim state at the workspace's start tolerates another lessee's bytes: a launch that does not find its tags
    // hands out slices statically, and every launch leaves the tags for the next.
    launchPackedLayerNormBackwardActivePrefix(backward_plan, input, scale, dY, state.mean, state.inv_variance, dX, dScale,
                                              dBias, workspaceFor(run_stream), rows, run_stream.getStream());
}

DataType CompiledRmsNorm::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    (void)stage;
    return normOutputDType(fp8_rows, output_idx, output_dtype);
}

uint64_t CompiledRmsNorm::stageFlops(const CompiledExecutionStage& stage,
                                     const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    if (stage_input_dims.empty()) {
        throw std::runtime_error("RMSNorm stage missing input dims while computing FLOPs.");
    }
    return checkedMulU64(numelFromDims(stage_input_dims[0]), 6, "computeRmsNormStageFlops");
}

uint64_t CompiledRmsNorm::stageLogicalBytes(StageLogicalByteTally& tally) const {
    // x + scale -> y. The retained inverse-RMS state is an implementation
    // detail, not logical tensor traffic.
    tally.addInput(0);
    tally.addInput(1);
    tally.addAllOutputs();
    return tally.total;
}

std::vector<uint64_t> CompiledRmsNorm::stageOutputDims(const CompiledExecutionStage& stage,
                                                       size_t output_idx,
                                                       const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    const size_t expected_rms_norm_inputs = ragged_offsets_input_slot == UINT32_MAX ? 2u : 3u;
    if (stage_input_dims.size() != expected_rms_norm_inputs) {
        throw std::runtime_error("resolveOutputDimsForStageOutput RMSNorm stage input count does not match its compiled row-partition binding.");
    }
    return normOutputDims(fp8_rows, output_idx, inferRmsNormOutputDims(*this, stage_input_dims[0], stage_input_dims[1]));
}

void CompiledRmsNorm::checkStageArity(const CompiledExecutionStage& stage) const {
    const size_t expected_rms_norm_inputs = ragged_offsets_input_slot == UINT32_MAX ? 2u : 3u;
    if (stage.input_value_ids.size() != expected_rms_norm_inputs || stage.outputs.size() != (fp8_rows.has_value() ? fp8_rows->outputs() : 1u)) {
        throw std::runtime_error("RMSNorm stage input count does not match its compiled row-partition binding.");
    }
}

DataType CompiledRmsNormBackward::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    if (stage.outputs.at(output_idx).local_node_idx >= stage.expr.nodes.size()) {
        throw std::runtime_error("RMSNorm-backward output node index out of range while resolving dtype.");
    }
    return outputDTypeFor(stage.expr.nodes.at(stage.outputs.at(output_idx).local_node_idx).op);
}

uint64_t CompiledRmsNormBackward::stageFlops(const CompiledExecutionStage& stage,
                                             const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    if (stage_input_dims.empty()) {
        throw std::runtime_error("RMSNormBackward stage missing payload/input dims while computing FLOPs.");
    }
    return checkedMulU64(numelFromDims(stage_input_dims[0]), 12, "computeRmsNormBackwardStageFlops");
}

uint64_t CompiledRmsNormBackward::stageLogicalBytes(StageLogicalByteTally& tally) const {
    // x + scale + dY -> requested dX/dScale results. A retained
    // forward statistic is a backend optimization and is not charged.
    tally.addInput(0);
    tally.addInput(1);
    tally.addInput(2);
    tally.addAllOutputs();
    return tally.total;
}

std::vector<uint64_t> CompiledRmsNormBackward::stageOutputDims(const CompiledExecutionStage& stage,
                                                               size_t output_idx,
                                                               const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    if (output_idx >= stage.outputs.size() || stage.outputs[output_idx].local_node_idx >= stage.expr.nodes.size()) {
        throw std::runtime_error("resolveOutputDimsForStageOutput RMSNorm-backward output node index out of range.");
    }
    return inferRmsNormBackwardOutputDims(
        *this, stage_input_dims, stage.expr.nodes[stage.outputs[output_idx].local_node_idx].op);
}

void CompiledRmsNormBackward::checkStageArity(const CompiledExecutionStage& stage) const {
    const size_t expected_rms_norm_backward_inputs = packed_row_capacity != 0 ? 4u : 3u;
    if (stage.input_value_ids.size() != expected_rms_norm_backward_inputs || stage.outputs.empty() ||
        stage.outputs.size() > 2) {
        throw std::runtime_error("RMSNorm-backward stage input count does not match its compiled row-partition binding.");
    }
}

DataType CompiledLayerNorm::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    (void)stage;
    return normOutputDType(fp8_rows, output_idx, output_dtype);
}

uint64_t CompiledLayerNorm::stageFlops(const CompiledExecutionStage& stage,
                                       const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    if (stage_input_dims.empty()) {
        throw std::runtime_error("LayerNorm stage missing payload/input dims while computing FLOPs.");
    }
    // mean + centered variance + affine transform; this is logical FLOP
    // accounting, not an assertion about cuDNN's exact instruction mix.
    return checkedMulU64(numelFromDims(stage_input_dims[0]), 8, "computeLayerNormStageFlops");
}

uint64_t CompiledLayerNorm::stageLogicalBytes(StageLogicalByteTally& tally) const {
    // x + scale + bias -> y. Saved backend statistics/workspace are
    // excluded because equivalent implementations need not materialize
    // them.
    tally.addInput(0);
    tally.addInput(1);
    tally.addInput(2);
    tally.addAllOutputs();
    return tally.total;
}

std::vector<uint64_t> CompiledLayerNorm::stageOutputDims(const CompiledExecutionStage& stage,
                                                         size_t output_idx,
                                                         const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    const size_t expected_layer_norm_inputs = ragged_offsets_input_slot == UINT32_MAX ? 3u : 4u;
    if (stage_input_dims.size() != expected_layer_norm_inputs) {
        throw std::runtime_error(
            "resolveOutputDimsForStageOutput LayerNorm stage input count does not match its compiled row-partition binding.");
    }
    return normOutputDims(fp8_rows, output_idx, inferLayerNormOutputDims(*this, stage_input_dims[0], stage_input_dims[1], stage_input_dims[2]));
}

void CompiledLayerNorm::checkStageArity(const CompiledExecutionStage& stage) const {
    const size_t expected_layer_norm_inputs = ragged_offsets_input_slot == UINT32_MAX ? 3u : 4u;
    if (stage.input_value_ids.size() != expected_layer_norm_inputs || stage.outputs.size() != (fp8_rows.has_value() ? fp8_rows->outputs() : 1u)) {
        throw std::runtime_error("LayerNorm stage input count does not match its compiled row-partition binding.");
    }
}

DataType CompiledLayerNormBackward::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    if (stage.outputs[output_idx].local_node_idx >= stage.expr.nodes.size()) {
        throw std::runtime_error("LayerNorm-backward stage missing compiled route.");
    }
    return outputDTypeFor(stage.expr.nodes[stage.outputs[output_idx].local_node_idx].op);
}

uint64_t CompiledLayerNormBackward::stageFlops(const CompiledExecutionStage& stage,
                                               const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    if (stage_input_dims.empty()) {
        throw std::runtime_error("LayerNormBackward stage missing payload/input dims while computing FLOPs.");
    }
    return checkedMulU64(numelFromDims(stage_input_dims[0]), 16, "computeLayerNormBackwardStageFlops");
}

uint64_t CompiledLayerNormBackward::stageLogicalBytes(StageLogicalByteTally& tally) const {
    // x + scale + dY -> requested gradients; saved statistics are runtime scratch.
    tally.addInput(0);
    tally.addInput(1);
    tally.addInput(2);
    tally.addAllOutputs();
    return tally.total;
}

std::vector<uint64_t> CompiledLayerNormBackward::stageOutputDims(const CompiledExecutionStage& stage,
                                                                 size_t output_idx,
                                                                 const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    if (output_idx >= stage.outputs.size() || stage.outputs[output_idx].local_node_idx >= stage.expr.nodes.size()) {
        throw std::runtime_error("resolveOutputDimsForStageOutput LayerNorm backward route missing.");
    }
    return inferLayerNormBackwardOutputDims(*this, stage_input_dims, stage.expr.nodes[stage.outputs[output_idx].local_node_idx].op);
}

void CompiledLayerNormBackward::checkStageArity(const CompiledExecutionStage& stage) const {
    const size_t expected_inputs = packed_row_capacity != 0 ? 4u : 3u;
    if (stage.input_value_ids.size() != expected_inputs || stage.outputs.empty() || stage.outputs.size() > 3) {
        throw std::runtime_error("LayerNorm-backward stage has incompatible input/output arity.");
    }
}

void FusedEquation::StampContext::stampRmsNormStage(const CompiledExecutionStage& stage,
                                                    std::vector<RuntimeInputValue>& stageInputs,
                                                    std::vector<uint32_t>& dependency_stage_indices,
                                                    uint64_t stage_flops,
                                                    uint64_t logical_stage_bytes) {
    if (!stage.rms_norm) {
        throw std::runtime_error("RMSNorm stage missing compiled payload.");
    }
    const size_t expectedRmsNormInputs = stage.rms_norm->ragged_offsets_input_slot == UINT32_MAX ? 2u : 3u;
    if (stageInputs.size() != expectedRmsNormInputs) {
        throw std::runtime_error("RMSNorm stage input count does not match its compiled row-partition binding.");
    }
    const std::optional<NormFp8Rows>& fp8Rows = stage.rms_norm->fp8_rows;
    if (stage.outputs.size() != (fp8Rows.has_value() ? fp8Rows->outputs() : 1u)) {
        throw std::runtime_error("RMSNorm stage expects exactly one output, or its rows' FP8 copy and scales and the rows where written.");
    }

    Tensor inputTensor = runtimeInputTensor(stageInputs[0]);
    Tensor scaleTensor = runtimeInputTensor(stageInputs[1]);
    std::optional<Tensor> rowPartitionOffsets = std::nullopt;
    if (stage.rms_norm->ragged_offsets_input_slot != UINT32_MAX) {
        if (stage.rms_norm->ragged_offsets_input_slot >= stageInputs.size()) {
            throw std::runtime_error("RMSNorm row-partition runtime input slot is out of range.");
        }
        rowPartitionOffsets = runtimeInputTensor(stageInputs[stage.rms_norm->ragged_offsets_input_slot]);
    }
    // Packed: Thor's kernel reads the active rows only, so the rows past them need no preparation.
    const auto preallocatedOf = [&](std::optional<size_t> output_idx) -> std::optional<Tensor> {
        if (!output_idx.has_value()) return std::nullopt;
        return preallocatedForStageOutput(stage.outputs[*output_idx], resolveOutputDimsForStageOutput(stage, *output_idx, stageInputs));
    };
    const std::optional<size_t> valuesOutput = fp8Rows.has_value() ? fp8Rows->values_output : std::optional<size_t>(0);
    std::optional<NormFp8RowsTensors> fp8RowsTensors;
    if (fp8Rows.has_value())
        fp8RowsTensors = normFp8RowsTensors(*fp8Rows, inputTensor, preallocatedOf(fp8Rows->copy_output), preallocatedOf(fp8Rows->scales_output));

    std::shared_ptr<StampedRmsNorm> stampedRmsNorm =
        equation.stampRmsNorm(stage.rms_norm,
                     inputTensor,
                     scaleTensor,
                     preallocatedOf(valuesOutput),
                     stream,
                     rowPartitionOffsets,
                     fp8RowsTensors);

    const uint32_t producer_stage_idx = static_cast<uint32_t>(stampedStages.size());
    for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
        const CompiledStageOutput& stageOutput = stage.outputs[output_idx];
        values[stageOutput.value_id] = !fp8Rows.has_value() || output_idx == valuesOutput ? stampedRmsNorm->getOutputTensor()
                                       : output_idx == fp8Rows->copy_output             ? fp8RowsTensors->copy
                                                                                        : fp8RowsTensors->scales;
        producer_stage_by_value_id[stageOutput.value_id] = producer_stage_idx;
    }
    stampedStages.emplace_back(stampedRmsNorm, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

void CompiledRmsNorm::stampStage(StageStampRequest& request) const {
    request.context.stampRmsNormStage(request.stage,
                                      request.stage_inputs,
                                      request.dependency_stage_indices,
                                      request.stage_flops,
                                      request.logical_stage_bytes);
}

void FusedEquation::StampContext::stampRmsNormBackwardStage(const CompiledExecutionStage& stage,
                                                            std::vector<RuntimeInputValue>& stageInputs,
                                                            std::vector<uint32_t>& dependency_stage_indices,
                                                            uint64_t stage_flops,
                                                            uint64_t logical_stage_bytes) {
    const bool packedRmsNormBackward = stage.rms_norm_backward && stage.rms_norm_backward->packed_row_capacity != 0;
    const size_t expectedRmsNormBackwardInputs = packedRmsNormBackward ? 4u : 3u;
    if (!stage.rms_norm_backward || stageInputs.size() != expectedRmsNormBackwardInputs || stage.outputs.empty() ||
        stage.outputs.size() > 2) {
        throw std::runtime_error(
            "RMSNorm-backward stage expects x/scale/dY, optional packed row-partition offsets, and one or two requested outputs.");
    }
    Tensor inputTensor = runtimeInputTensor(stageInputs[0]);
    Tensor scaleTensor = runtimeInputTensor(stageInputs[1]);
    Tensor dYTensor = runtimeInputTensor(stageInputs[2]);
    std::optional<Tensor> rowPartitionOffsets = std::nullopt;
    if (packedRmsNormBackward) {
        rowPartitionOffsets = runtimeInputTensor(stageInputs[3]);
    }

    // Packed: Thor's kernel reads the active rows only, so the rows past them need no preparation.

    std::vector<std::optional<Tensor>> semanticPreallocated(2, std::nullopt);
    for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
        const CompiledStageOutput& stageOutput = stage.outputs[output_idx];
        if (stageOutput.local_node_idx >= stage.expr.nodes.size()) {
            throw std::runtime_error("RMSNorm-backward output node index out of range while stamping.");
        }
        const ExprOp output_op = stage.expr.nodes[stageOutput.local_node_idx].op;
        const size_t semantic_idx = output_op == ExprOp::RMSNORM_BACKWARD_X
                                        ? 0u
                                        : output_op == ExprOp::RMSNORM_BACKWARD_SCALE ? 1u : 2u;
        if (semantic_idx >= 2) {
            throw std::runtime_error("RMSNorm-backward stage has unsupported output route while stamping.");
        }
        const std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, output_idx, stageInputs);
        semanticPreallocated[semantic_idx] = preallocatedForStageOutput(stageOutput, output_dims);
    }

    std::shared_ptr<StampedRmsNormBackward> stampedRmsNormBackward = equation.stampRmsNormBackward(
        stage.rms_norm_backward,
        inputTensor,
        scaleTensor,
        dYTensor,
        semanticPreallocated,
        stream,
        rowPartitionOffsets,
        nullptr);
    const std::vector<Tensor>& semanticOutputs = stampedRmsNormBackward->getOutputTensors();
    const uint32_t producer_stage_idx = static_cast<uint32_t>(stampedStages.size());
    for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
        const CompiledStageOutput& stageOutput = stage.outputs[output_idx];
        const ExprOp output_op = stage.expr.nodes[stageOutput.local_node_idx].op;
        const size_t semantic_idx = output_op == ExprOp::RMSNORM_BACKWARD_X ? 0u : 1u;
        values[stageOutput.value_id] = semanticOutputs.at(semantic_idx);
        producer_stage_by_value_id[stageOutput.value_id] = producer_stage_idx;
    }
    stampedStages.emplace_back(stampedRmsNormBackward, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

void CompiledRmsNormBackward::stampStage(StageStampRequest& request) const {
    request.context.stampRmsNormBackwardStage(request.stage,
                                              request.stage_inputs,
                                              request.dependency_stage_indices,
                                              request.stage_flops,
                                              request.logical_stage_bytes);
}

void FusedEquation::StampContext::stampLayerNormStage(const CompiledExecutionStage& stage,
                                                      std::vector<RuntimeInputValue>& stageInputs,
                                                      std::vector<uint32_t>& dependency_stage_indices,
                                                      uint64_t stage_flops,
                                                      uint64_t logical_stage_bytes) {
    if (!stage.layer_norm) {
        throw std::runtime_error("LayerNorm stage missing compiled payload.");
    }
    const size_t expectedLayerNormInputs =
        stage.layer_norm->ragged_offsets_input_slot == UINT32_MAX ? 3u : 4u;
    const std::optional<NormFp8Rows>& fp8Rows = stage.layer_norm->fp8_rows;
    if (stageInputs.size() != expectedLayerNormInputs || stage.outputs.size() != (fp8Rows.has_value() ? fp8Rows->outputs() : 1u)) {
        throw std::runtime_error(
            "LayerNorm stage input count does not match its compiled row-partition binding.");
    }
    Tensor inputTensor = runtimeInputTensor(stageInputs[0]);
    Tensor scaleTensor = runtimeInputTensor(stageInputs[1]);
    Tensor biasTensor = runtimeInputTensor(stageInputs[2]);
    std::optional<Tensor> rowPartitionOffsets = std::nullopt;
    if (stage.layer_norm->ragged_offsets_input_slot != UINT32_MAX) {
        if (stage.layer_norm->ragged_offsets_input_slot >= stageInputs.size()) {
            throw std::runtime_error("LayerNorm row-partition runtime input slot is out of range.");
        }
        rowPartitionOffsets = runtimeInputTensor(stageInputs[stage.layer_norm->ragged_offsets_input_slot]);
    }
    const auto preallocatedOf = [&](std::optional<size_t> output_idx) -> std::optional<Tensor> {
        if (!output_idx.has_value()) return std::nullopt;
        return preallocatedForStageOutput(stage.outputs[*output_idx], resolveOutputDimsForStageOutput(stage, *output_idx, stageInputs));
    };
    const std::optional<size_t> valuesOutput = fp8Rows.has_value() ? fp8Rows->values_output : std::optional<size_t>(0);
    std::optional<NormFp8RowsTensors> fp8RowsTensors;
    if (fp8Rows.has_value())
        fp8RowsTensors = normFp8RowsTensors(*fp8Rows, inputTensor, preallocatedOf(fp8Rows->copy_output), preallocatedOf(fp8Rows->scales_output));

    std::shared_ptr<StampedLayerNorm> stampedLayerNorm = equation.stampLayerNorm(
        stage.layer_norm, inputTensor, scaleTensor, biasTensor, preallocatedOf(valuesOutput), stream, rowPartitionOffsets, fp8RowsTensors);
    const uint32_t producer_stage_idx = static_cast<uint32_t>(stampedStages.size());
    for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
        const CompiledStageOutput& stageOutput = stage.outputs[output_idx];
        values[stageOutput.value_id] = !fp8Rows.has_value() || output_idx == valuesOutput ? stampedLayerNorm->getOutputTensor()
                                       : output_idx == fp8Rows->copy_output             ? fp8RowsTensors->copy
                                                                                        : fp8RowsTensors->scales;
        producer_stage_by_value_id[stageOutput.value_id] = producer_stage_idx;
    }
    stampedStages.emplace_back(stampedLayerNorm, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

void CompiledLayerNorm::stampStage(StageStampRequest& request) const {
    request.context.stampLayerNormStage(request.stage,
                                        request.stage_inputs,
                                        request.dependency_stage_indices,
                                        request.stage_flops,
                                        request.logical_stage_bytes);
}

void FusedEquation::StampContext::stampLayerNormBackwardStage(const CompiledExecutionStage& stage,
                                                              std::vector<RuntimeInputValue>& stageInputs,
                                                              std::vector<uint32_t>& dependency_stage_indices,
                                                              uint64_t stage_flops,
                                                              uint64_t logical_stage_bytes) {
    const bool packed = stage.layer_norm_backward && stage.layer_norm_backward->packed_row_capacity != 0;
    if (!stage.layer_norm_backward || stageInputs.size() != (packed ? 4u : 3u) ||
        stage.outputs.empty() || stage.outputs.size() > 3) {
        throw std::runtime_error("LayerNorm-backward stage has incompatible input/output count.");
    }
    Tensor inputTensor = runtimeInputTensor(stageInputs[0]);
    Tensor scaleTensor = runtimeInputTensor(stageInputs[1]);
    Tensor dYTensor = runtimeInputTensor(stageInputs[2]);
    std::optional<Tensor> rowPartitionOffsets;
    if (packed) rowPartitionOffsets = runtimeInputTensor(stageInputs[3]);
    std::vector<std::optional<Tensor>> preallocated(3, std::nullopt);
    std::array<bool, 3> seen_routes{false, false, false};
    for (size_t i = 0; i < stage.outputs.size(); ++i) {
        const CompiledStageOutput& output = stage.outputs[i];
        if (output.local_node_idx >= stage.expr.nodes.size()) {
            throw std::runtime_error("LayerNorm-backward output local route index out of range.");
        }
        const ExprOp route = stage.expr.nodes[output.local_node_idx].op;
        size_t semantic = route == ExprOp::LAYERNORM_BACKWARD_X ? 0u :
                          route == ExprOp::LAYERNORM_BACKWARD_SCALE ? 1u :
                          route == ExprOp::LAYERNORM_BACKWARD_BIAS ? 2u : 3u;
        if (semantic == 3u || seen_routes.at(semantic)) {
            throw std::runtime_error("LayerNorm-backward stage contains duplicate/invalid output route.");
        }
        seen_routes[semantic] = true;
        const auto dims = resolveOutputDimsForStageOutput(stage, i, stageInputs);
        preallocated[semantic] = preallocatedForStageOutput(output, dims);
    }
    const auto stampedBackward = equation.stampLayerNormBackward(
        stage.layer_norm_backward, inputTensor, scaleTensor, dYTensor, preallocated, stream, rowPartitionOffsets);
    const auto& semanticOutputs = stampedBackward->getOutputTensors();
    const uint32_t producer = static_cast<uint32_t>(stampedStages.size());
    for (const auto& output : stage.outputs) {
        const ExprOp route = stage.expr.nodes[output.local_node_idx].op;
        const size_t semantic = route == ExprOp::LAYERNORM_BACKWARD_X ? 0u :
                                route == ExprOp::LAYERNORM_BACKWARD_SCALE ? 1u : 2u;
        values[output.value_id] = semanticOutputs.at(semantic);
        producer_stage_by_value_id[output.value_id] = producer;
    }
    stampedStages.emplace_back(stampedBackward, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

std::optional<size_t> CompiledRmsNormBackward::onlyFusedOutput(const CompiledExecutionStage& stage) const {
    return stage.outputs.size() > 1 ? gradientOutput(stage, ExprOp::RMSNORM_BACKWARD_X) : std::nullopt;
}

std::optional<size_t> CompiledLayerNormBackward::onlyFusedOutput(const CompiledExecutionStage& stage) const {
    return stage.outputs.size() > 1 ? gradientOutput(stage, ExprOp::LAYERNORM_BACKWARD_X) : std::nullopt;
}

void CompiledLayerNormBackward::stampStage(StageStampRequest& request) const {
    request.context.stampLayerNormBackwardStage(request.stage,
                                                request.stage_inputs,
                                                request.dependency_stage_indices,
                                                request.stage_flops,
                                                request.logical_stage_bytes);
}

std::shared_ptr<StampedRmsNorm> FusedEquation::stampRmsNorm(const std::shared_ptr<CompiledRmsNorm>& compiledStage,
                                                               Tensor& input,
                                                               Tensor& scale,
                                                               const std::optional<Tensor>& preallocatedOutput,
                                                               const Stream& stream,
                                                               const std::optional<Tensor>& rowPartitionOffsets,
                                                               const std::optional<NormFp8RowsTensors>& fp8Rows) const {
    if (!compiledStage) {
        throw std::runtime_error("stampRmsNorm requires non-null compiled stage.");
    }

    if (input.getDataType() != compiledStage->input_dtype) {
        throw std::runtime_error(
            "RMSNorm input tensor dtype does not match the compiled RMSNorm input dtype. "
            "Thor will not implicitly convert RMSNorm activations during stamping.");
    }
    if (scale.getDataType() != compiledStage->scale_dtype) {
        throw std::runtime_error(
            "RMSNorm scale tensor dtype does not match the compiled RMSNorm scale dtype. "
            "Thor will not implicitly convert RMSNorm parameters during stamping.");
    }

    const Tensor& adaptedInput = input;
    const Tensor& adaptedScale = scale;
    ExprNode rmsNormNode{};
    rmsNormNode.op = ExprOp::RMSNORM;
    rmsNormNode.rms_norm_normalized_feature_count = compiledStage->normalized_feature_count;
    const std::vector<uint64_t> output_dims =
        inferRmsNormOutputDims(rmsNormNode, adaptedInput.getDimensions(), adaptedScale.getDimensions());

    Tensor output;
    if (preallocatedOutput.has_value()) {
        output = preallocatedOutput.value();
        if (output.getPlacement() != adaptedInput.getPlacement()) {
            throw std::runtime_error("Preallocated RMSNorm output tensor placement does not match input placement.");
        }
        if (output.getDescriptor().getDataType() != compiledStage->output_dtype) {
            throw std::runtime_error("Preallocated RMSNorm output tensor dtype does not match compiled output dtype.");
        }
        if (output.getDimensions() != output_dims) {
            throw std::runtime_error("Preallocated RMSNorm output tensor dimensions are incompatible with the RMSNorm output shape.");
        }
    } else if (!compiledStage->fp8_rows.has_value() || compiledStage->fp8_rows->values_output.has_value()) {
        TensorDescriptor outputDescriptor(compiledStage->output_dtype, output_dims);
        output = Tensor(adaptedInput.getPlacement(), outputDescriptor);
    }

    return std::make_shared<StampedRmsNorm>(
        compiledStage, adaptedInput, adaptedScale, output, stream, rowPartitionOffsets, nullptr, fp8Rows);
}

std::shared_ptr<StampedRmsNormBackward> FusedEquation::stampRmsNormBackward(
    const std::shared_ptr<CompiledRmsNormBackward>& compiledStage,
    const Tensor& input,
    const Tensor& scale,
    const Tensor& dY,
    const std::vector<std::optional<Tensor>>& preallocatedOutputs,
    const Stream& stream,
    const std::optional<Tensor>& rowPartitionOffsets,
    std::shared_ptr<RmsNormForwardState> saved_forward_state) const {
    if (!compiledStage) {
        throw std::runtime_error("stampRmsNormBackward requires non-null compiled stage.");
    }
    if (preallocatedOutputs.size() != 2) {
        throw std::runtime_error("stampRmsNormBackward expects semantic dX/dScale preallocation slots.");
    }
    const bool packed = compiledStage->packed_row_capacity != 0;
    if (packed != rowPartitionOffsets.has_value()) {
        throw std::runtime_error(
            "RMSNorm backward row-partition binding does not match the compiled packed-row contract.");
    }
    std::vector<std::vector<uint64_t>> input_dims = {input.getDimensions(), scale.getDimensions(), dY.getDimensions()};
    if (rowPartitionOffsets.has_value()) {
        input_dims.push_back(rowPartitionOffsets->getDimensions());
    }
    const std::vector<uint64_t> dx_dims =
        inferRmsNormBackwardOutputDims(*compiledStage, input_dims, ExprOp::RMSNORM_BACKWARD_X);
    const std::vector<uint64_t> dscale_dims =
        inferRmsNormBackwardOutputDims(*compiledStage, input_dims, ExprOp::RMSNORM_BACKWARD_SCALE);

    auto allocate_or_validate = [&](const std::optional<Tensor>& preallocated,
                                    DataType dtype,
                                    const std::vector<uint64_t>& dims,
                                    const char* name) {
        if (preallocated.has_value()) {
            Tensor tensor = preallocated.value();
            if (tensor.getPlacement() != input.getPlacement() || tensor.getDataType() != dtype || tensor.getDimensions() != dims) {
                throw std::runtime_error(std::string("Preallocated RMSNorm backward ") + name + " tensor is incompatible.");
            }
            return tensor;
        }
        return Tensor(input.getPlacement(), TensorDescriptor(dtype, dims));
    };

    Tensor dX = allocate_or_validate(preallocatedOutputs[0], compiledStage->dx_dtype, dx_dims, "dX");
    Tensor dScale = allocate_or_validate(preallocatedOutputs[1], compiledStage->dscale_dtype, dscale_dims, "dScale");
    compiledStage->checkTensors(input, scale, dY, dX, dScale);
    return std::make_shared<StampedRmsNormBackward>(
        compiledStage,
        input,
        scale,
        dY,
        dX,
        dScale,
        stream,
        rowPartitionOffsets,
        std::move(saved_forward_state));
}

std::shared_ptr<StampedLayerNorm> FusedEquation::stampLayerNorm(
    const std::shared_ptr<CompiledLayerNorm>& compiledStage,
    Tensor& input,
    Tensor& scale,
    Tensor& bias,
    const std::optional<Tensor>& preallocatedOutput,
    const Stream& stream,
    const std::optional<Tensor>& rowPartitionOffsets,
    const std::optional<NormFp8RowsTensors>& fp8Rows) const {
    if (!compiledStage) {
        throw std::runtime_error("stampLayerNorm requires non-null compiled stage.");
    }
    if (input.getDataType() != compiledStage->input_dtype ||
        scale.getDataType() != compiledStage->scale_dtype || bias.getDataType() != compiledStage->bias_dtype) {
        throw std::runtime_error("LayerNorm input/parameter dtype does not match compiled metadata.");
    }
    const std::vector<uint64_t> output_dims =
        inferLayerNormOutputDims(*compiledStage, input.getDimensions(), scale.getDimensions(), bias.getDimensions());

    Tensor output;
    if (preallocatedOutput.has_value()) {
        output = preallocatedOutput.value();
        if (output.getPlacement() != input.getPlacement()) {
            throw std::runtime_error("Preallocated LayerNorm output placement does not match input placement.");
        }
        if (output.getDataType() != compiledStage->output_dtype || output.getDimensions() != output_dims) {
            throw std::runtime_error("Preallocated LayerNorm output does not match compiled dtype/shape.");
        }
    } else if (!compiledStage->fp8_rows.has_value() || compiledStage->fp8_rows->values_output.has_value()) {
        output = Tensor(input.getPlacement(), TensorDescriptor(compiledStage->output_dtype, output_dims));
    }
    return std::make_shared<StampedLayerNorm>(compiledStage, input, scale, bias, output, stream, rowPartitionOffsets, nullptr, fp8Rows);
}

std::shared_ptr<StampedLayerNormBackward> FusedEquation::stampLayerNormBackward(
    const std::shared_ptr<CompiledLayerNormBackward>& compiledStage,
    const Tensor& input, const Tensor& scale, const Tensor& dY,
    const std::vector<std::optional<Tensor>>& preallocatedOutputs,
    const Stream& stream, const std::optional<Tensor>& rowPartitionOffsets) const {
    if (!compiledStage || preallocatedOutputs.size() != 3) {
        throw std::runtime_error("LayerNorm backward requires compiled metadata and three semantic output slots.");
    }
    if ((compiledStage->packed_row_capacity != 0) != rowPartitionOffsets.has_value()) {
        throw std::runtime_error("LayerNorm backward packed host-extent binding is incompatible.");
    }
    std::vector<std::vector<uint64_t>> input_dims{input.getDimensions(), scale.getDimensions(), dY.getDimensions()};
    if (rowPartitionOffsets.has_value()) input_dims.push_back(rowPartitionOffsets->getDimensions());
    const std::vector<ExprOp> routes{
        ExprOp::LAYERNORM_BACKWARD_X, ExprOp::LAYERNORM_BACKWARD_SCALE, ExprOp::LAYERNORM_BACKWARD_BIAS};
    std::vector<Tensor> gradients;
    gradients.reserve(3);
    for (size_t i = 0; i < 3; ++i) {
        const std::vector<uint64_t> dims = inferLayerNormBackwardOutputDims(*compiledStage, input_dims, routes[i]);
        const DataType dtype = compiledStage->outputDTypeFor(routes[i]);
        if (preallocatedOutputs[i].has_value()) {
            const Tensor& tensor = preallocatedOutputs[i].value();
            if (tensor.getPlacement() != input.getPlacement() || tensor.getDataType() != dtype ||
                tensor.getDimensions() != dims) {
                throw std::runtime_error("Preallocated LayerNorm backward gradient tensor is incompatible.");
            }
            gradients.push_back(tensor);
        } else {
            // Thor's LayerNorm backward kernel always writes all three gradients. Internal
            // scratch outputs are not exposed as requested logical gradients.
            gradients.emplace_back(input.getPlacement(), TensorDescriptor(dtype, dims));
        }
    }
    return std::make_shared<StampedLayerNormBackward>(compiledStage, input, scale, dY,
        gradients[0], gradients[1], gradients[2], stream, rowPartitionOffsets);
}

shared_ptr<CompiledRmsNorm> EquationCompiler::compileRmsNorm(const PhysicalExpression& expr) {
    if (expr.numInputs() != 2 && expr.numInputs() != 3) {
        throw std::runtime_error("RMSNorm stage must have feature input and scale, plus optional structural row-partition offsets.");
    }
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("RMSNorm stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isRmsNormOp(node.op)) {
        throw std::runtime_error("RMSNorm stage output node is not RMSNORM.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
        throw std::runtime_error("RMSNorm node is missing input or scale.");
    }

    const ExprNode& input_node = expr.nodes[node.lhs];
    const ExprNode& scale_node = expr.nodes[node.rhs];
    if (input_node.op != ExprOp::INPUT || scale_node.op != ExprOp::INPUT) {
        throw std::runtime_error("RMSNorm stage inputs must be local INPUT nodes.");
    }
    if (!input_node.input_tensor_dtype.has_value() || !scale_node.input_tensor_dtype.has_value()) {
        throw std::runtime_error("RMSNorm stage input nodes are missing resolved input_tensor_dtype.");
    }
    if (!node.output_dtype.has_value() || !node.compute_dtype.has_value()) {
        throw std::runtime_error("RMSNorm node is missing resolved dtype metadata.");
    }
    if (node.rms_norm_normalized_feature_count == 0) {
        throw std::runtime_error("RMSNorm node has zero normalized feature count.");
    }
    if (!(node.rms_norm_epsilon > 0.0)) {
        throw std::runtime_error("RMSNorm node epsilon must be > 0.");
    }

    if (node.rms_norm_packed_row_capacity != 0) {
        if (node.ragged_runtime_offsets_input_slot == UINT32_MAX || node.ragged_runtime_batch_size == 0 ||
            node.ragged_runtime_max_active_values != node.rms_norm_packed_row_capacity) {
            throw std::runtime_error("Packed RMSNorm stage is missing its explicit row-partition runtime binding.");
        }
        if (node.ragged_runtime_offsets_input_slot >= expr.inputs.size()) {
            throw std::runtime_error("Packed RMSNorm row-partition input slot is out of range.");
        }
        bool found_partition_carrier_input = false;
        for (const ExprNode& candidate : expr.nodes) {
            if (candidate.op == ExprOp::INPUT && candidate.input_slot == node.ragged_runtime_offsets_input_slot) {
                if (!candidate.input_tensor_dtype.has_value()) {
                    throw std::runtime_error("Packed RMSNorm row-partition host carrier is missing its resolved dtype.");
                }
                found_partition_carrier_input = true;
                break;
            }
        }
        if (!found_partition_carrier_input) {
            throw std::runtime_error("Packed RMSNorm row-partition input slot does not reference a local INPUT node.");
        }
    } else if (node.ragged_runtime_offsets_input_slot != UINT32_MAX) {
        throw std::runtime_error("Dense RMSNorm stage unexpectedly carries a row-partition runtime binding.");
    }

    const DataType input_dtype = input_node.input_tensor_dtype.value();
    const DataType scale_dtype = scale_node.input_tensor_dtype.value();
    const DataType output_dtype = node.output_dtype.value();
    const DataType compute_dtype = toSupportedComputeDType(node.op, node.compute_dtype.value());

    auto compiled = make_shared<CompiledRmsNorm>();
    compiled->normalized_feature_count = node.rms_norm_normalized_feature_count;
    compiled->packed_row_capacity = node.rms_norm_packed_row_capacity;
    compiled->ragged_offsets_input_slot = node.ragged_runtime_offsets_input_slot;
    compiled->ragged_batch_size = node.ragged_runtime_batch_size;
    compiled->epsilon = node.rms_norm_epsilon;
    compiled->input_dtype = input_dtype;
    compiled->scale_dtype = scale_dtype;
    compiled->output_dtype = output_dtype;
    compiled->compute_dtype = compute_dtype;
    requireLayerNormContract("Thor RMSNorm expression stage", input_dtype, output_dtype, scale_dtype, scale_dtype, compute_dtype,
                             compiled->epsilon);
    return compiled;
}

shared_ptr<CompiledRmsNorm> EquationCompiler::compileRmsNorm(const PhysicalExpression& expr, const std::vector<CompiledStageOutput>& outputs) {
    shared_ptr<CompiledRmsNorm> compiled = compileRmsNorm(expr);
    compiled->fp8_rows = normFp8RowsOf(expr, outputs, "RMSNorm");
    return compiled;
}

shared_ptr<CompiledLayerNorm> EquationCompiler::compileLayerNorm(const PhysicalExpression& expr, const std::vector<CompiledStageOutput>& outputs) {
    shared_ptr<CompiledLayerNorm> compiled = compileLayerNorm(expr);
    compiled->fp8_rows = normFp8RowsOf(expr, outputs, "LayerNorm");
    return compiled;
}

shared_ptr<CompiledLayerNorm> EquationCompiler::compileLayerNorm(const PhysicalExpression& expr) {
    if (expr.numInputs() != 3 && expr.numInputs() != 4) {
        throw std::runtime_error(
            "LayerNorm stage must have feature input, scale, and bias, plus optional structural row-partition offsets.");
    }
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("LayerNorm stage output_node is out of range.");
    }
    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isLayerNormOp(node.op) || node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX ||
        node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size() || node.aux >= expr.nodes.size()) {
        throw std::runtime_error("LayerNorm stage output is missing input, scale, or bias.");
    }
    const ExprNode& input_node = expr.nodes[node.lhs];
    const ExprNode& scale_node = expr.nodes[node.rhs];
    const ExprNode& bias_node = expr.nodes[node.aux];
    if (input_node.op != ExprOp::INPUT || scale_node.op != ExprOp::INPUT || bias_node.op != ExprOp::INPUT ||
        !input_node.input_tensor_dtype.has_value() || !scale_node.input_tensor_dtype.has_value() ||
        !bias_node.input_tensor_dtype.has_value()) {
        throw std::runtime_error("LayerNorm stage numeric operands must be resolved local INPUT nodes.");
    }
    if (!node.output_dtype.has_value() || !node.compute_dtype.has_value() ||
        node.layer_norm_normalized_feature_count == 0 || !(node.layer_norm_epsilon > 0.0)) {
        throw std::runtime_error("LayerNorm stage is missing valid dtype/normalized-feature/epsilon metadata.");
    }
    if (node.layer_norm_packed_row_capacity != 0) {
        if (node.ragged_runtime_offsets_input_slot == UINT32_MAX || node.ragged_runtime_batch_size == 0 ||
            node.ragged_runtime_max_active_values != node.layer_norm_packed_row_capacity ||
            node.ragged_runtime_offsets_input_slot >= expr.inputs.size()) {
            throw std::runtime_error("Packed LayerNorm stage is missing its explicit row-partition runtime binding.");
        }
        bool found_partition_carrier_input = false;
        for (const ExprNode& candidate : expr.nodes) {
            if (candidate.op == ExprOp::INPUT && candidate.input_slot == node.ragged_runtime_offsets_input_slot) {
                if (!candidate.input_tensor_dtype.has_value()) {
                    throw std::runtime_error("Packed LayerNorm row-partition host carrier is missing its resolved dtype.");
                }
                found_partition_carrier_input = true;
                break;
            }
        }
        if (!found_partition_carrier_input) {
            throw std::runtime_error("Packed LayerNorm row-partition slot does not reference a local INPUT node.");
        }
    } else if (node.ragged_runtime_offsets_input_slot != UINT32_MAX) {
        throw std::runtime_error("Dense LayerNorm stage unexpectedly carries a row-partition runtime binding.");
    }

    auto compiled = make_shared<CompiledLayerNorm>();
    compiled->normalized_feature_count = node.layer_norm_normalized_feature_count;
    compiled->packed_row_capacity = node.layer_norm_packed_row_capacity;
    compiled->ragged_offsets_input_slot = node.ragged_runtime_offsets_input_slot;
    compiled->ragged_batch_size = node.ragged_runtime_batch_size;
    compiled->epsilon = node.layer_norm_epsilon;
    compiled->input_dtype = input_node.input_tensor_dtype.value();
    compiled->scale_dtype = scale_node.input_tensor_dtype.value();
    compiled->bias_dtype = bias_node.input_tensor_dtype.value();
    compiled->output_dtype = node.output_dtype.value();
    compiled->compute_dtype = toSupportedComputeDType(node.op, node.compute_dtype.value());

    if (compiled->scale_dtype != compiled->bias_dtype) {
        throw std::runtime_error("LayerNorm scale and bias must use the same parameter dtype.");
    }
    requireLayerNormContract("LayerNorm stage", compiled->input_dtype, compiled->output_dtype, compiled->scale_dtype,
                             compiled->bias_dtype, compiled->compute_dtype, compiled->epsilon);
    return compiled;
}

// Compile the three differentiable routes as *one* backward stage (Thor's LayerNorm backward kernel), linked at stamping
// to its real training forward. Do not lower these routes to a fused kernel.
shared_ptr<CompiledLayerNormBackward> EquationCompiler::compileLayerNormBackward(const PhysicalExpression& expr) {
    if (expr.numInputs() != 3 && expr.numInputs() != 4) {
        throw std::runtime_error("LayerNorm backward stage expects x, scale and dY, plus optional extent carrier.");
    }
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("LayerNorm backward stage output node is out of range.");
    }
    const auto is_backward = [](ExprOp op) {
        return op == ExprOp::LAYERNORM_BACKWARD_X || op == ExprOp::LAYERNORM_BACKWARD_SCALE ||
               op == ExprOp::LAYERNORM_BACKWARD_BIAS;
    };
    const ExprNode& root = expr.nodes.at(expr.output_node);
    if (!is_backward(root.op) || root.lhs >= expr.nodes.size() || root.rhs >= expr.nodes.size() ||
        root.aux >= expr.nodes.size()) {
        throw std::runtime_error("LayerNorm backward output requires local x/scale/dY inputs.");
    }
    const ExprNode& x = expr.nodes.at(root.lhs);
    const ExprNode& scale = expr.nodes.at(root.rhs);
    const ExprNode& dy = expr.nodes.at(root.aux);
    if (x.op != ExprOp::INPUT || scale.op != ExprOp::INPUT || dy.op != ExprOp::INPUT ||
        !x.input_tensor_dtype || !scale.input_tensor_dtype || !dy.input_tensor_dtype) {
        throw std::runtime_error("LayerNorm backward inputs must be local INPUT nodes with resolved storage dtypes.");
    }
    if (root.layer_norm_normalized_feature_count == 0 || !(root.layer_norm_epsilon > 0.0) ||
        !root.compute_dtype.has_value()) {
        throw std::runtime_error("LayerNorm backward requires valid hidden size, epsilon and compute dtype.");
    }
    if (root.layer_norm_packed_row_capacity != 0) {
        if (root.ragged_runtime_offsets_input_slot == UINT32_MAX || root.ragged_runtime_batch_size == 0 ||
            root.ragged_runtime_max_active_values != root.layer_norm_packed_row_capacity ||
            root.ragged_runtime_offsets_input_slot >= expr.inputs.size()) {
            throw std::runtime_error("Packed LayerNorm backward requires its original connector-owned extent.");
        }
        bool found_extent = false;
        for (const ExprNode& candidate : expr.nodes) {
            if (candidate.op == ExprOp::INPUT && candidate.input_slot == root.ragged_runtime_offsets_input_slot &&
                candidate.input_tensor_dtype.has_value()) {
                found_extent = true;
            }
        }
        if (!found_extent) {
            throw std::runtime_error("Packed LayerNorm backward extent slot must reference a resolved INPUT.");
        }
    } else if (root.ragged_runtime_offsets_input_slot != UINT32_MAX) {
        throw std::runtime_error("Dense LayerNorm backward cannot require row extent.");
    }

    auto compiled = make_shared<CompiledLayerNormBackward>();
    compiled->normalized_feature_count = root.layer_norm_normalized_feature_count;
    compiled->packed_row_capacity = root.layer_norm_packed_row_capacity;
    compiled->ragged_offsets_input_slot = root.ragged_runtime_offsets_input_slot;
    compiled->ragged_batch_size = root.ragged_runtime_batch_size;
    compiled->epsilon = root.layer_norm_epsilon;
    compiled->input_dtype = x.input_tensor_dtype.value();
    compiled->scale_dtype = scale.input_tensor_dtype.value();
    compiled->dy_dtype = dy.input_tensor_dtype.value();
    compiled->dx_dtype = compiled->input_dtype;
    compiled->dscale_dtype = compiled->scale_dtype;
    compiled->dbias_dtype = compiled->scale_dtype;
    compiled->compute_dtype = toSupportedComputeDType(root.op, root.compute_dtype.value());
    // Thor's backward kernel reads x and dY and writes dX in one dtype.
    if (compiled->dy_dtype != compiled->input_dtype) {
        throw std::runtime_error("LayerNorm backward currently requires dY and x to have the same storage dtype.");
    }

    for (const ExprNode& route : expr.nodes) {
        if (!is_backward(route.op)) continue;
        if (route.lhs != root.lhs || route.rhs != root.rhs || route.aux != root.aux ||
            route.layer_norm_normalized_feature_count != root.layer_norm_normalized_feature_count ||
            route.layer_norm_epsilon != root.layer_norm_epsilon ||
            route.layer_norm_packed_row_capacity != root.layer_norm_packed_row_capacity ||
            route.ragged_runtime_offsets_input_slot != root.ragged_runtime_offsets_input_slot ||
            route.ragged_runtime_batch_size != root.ragged_runtime_batch_size ||
            route.ragged_runtime_max_active_values != root.ragged_runtime_max_active_values ||
            route.compute_dtype != root.compute_dtype) {
            throw std::runtime_error("Merged LayerNorm backward routes must describe one operation.");
        }
        if (!route.output_dtype || route.output_dtype.value() != compiled->outputDTypeFor(route.op)) {
            throw std::runtime_error("LayerNorm backward route must use the stage's storage dtype; cast after the stage.");
        }
        compiled->produces_dx |= route.op == ExprOp::LAYERNORM_BACKWARD_X;
        compiled->produces_dscale |= route.op == ExprOp::LAYERNORM_BACKWARD_SCALE;
        compiled->produces_dbias |= route.op == ExprOp::LAYERNORM_BACKWARD_BIAS;
    }
    if (!compiled->produces_dx && !compiled->produces_dscale && !compiled->produces_dbias) {
        throw std::runtime_error("LayerNorm backward stage contains no gradient routes.");
    }
    requireLayerNormContract("LayerNorm backward stage", compiled->input_dtype, compiled->dy_dtype, compiled->scale_dtype,
                             compiled->scale_dtype, compiled->compute_dtype, compiled->epsilon);
    return compiled;
}

shared_ptr<CompiledRmsNormBackward> EquationCompiler::compileRmsNormBackward(const PhysicalExpression& expr) {
    if (expr.numInputs() != 3 && expr.numInputs() != 4) {
        throw std::runtime_error(
            "RMSNorm backward stage must have x, scale, and dY inputs, plus optional structural row-partition offsets.");
    }
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("RMSNorm backward stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isRmsNormBackwardOp(node.op)) {
        throw std::runtime_error("RMSNorm backward stage output node is not an RMSNorm backward route.");
    }
    if (node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size() || node.aux >= expr.nodes.size()) {
        throw std::runtime_error("RMSNorm backward node is missing x, scale, or dY.");
    }
    const ExprNode& x_node = expr.nodes[node.lhs];
    const ExprNode& scale_node = expr.nodes[node.rhs];
    const ExprNode& dy_node = expr.nodes[node.aux];
    if (x_node.op != ExprOp::INPUT || scale_node.op != ExprOp::INPUT || dy_node.op != ExprOp::INPUT) {
        throw std::runtime_error("RMSNorm backward stage operands must be local INPUT nodes.");
    }
    if (!x_node.input_tensor_dtype.has_value() || !scale_node.input_tensor_dtype.has_value() ||
        !dy_node.input_tensor_dtype.has_value()) {
        throw std::runtime_error("RMSNorm backward inputs are missing resolved input dtypes.");
    }
    if (node.rms_norm_packed_row_capacity != 0) {
        if (node.ragged_runtime_offsets_input_slot == UINT32_MAX || node.ragged_runtime_batch_size == 0 ||
            node.ragged_runtime_max_active_values != node.rms_norm_packed_row_capacity ||
            node.ragged_runtime_offsets_input_slot >= expr.inputs.size()) {
            throw std::runtime_error("Packed RMSNorm backward stage is missing its explicit row-partition runtime binding.");
        }
        bool found_partition_carrier_input = false;
        for (const ExprNode& candidate : expr.nodes) {
            if (candidate.op == ExprOp::INPUT && candidate.input_slot == node.ragged_runtime_offsets_input_slot) {
                if (!candidate.input_tensor_dtype.has_value()) {
                    throw std::runtime_error("Packed RMSNorm backward row-partition host carrier is missing its resolved dtype.");
                }
                found_partition_carrier_input = true;
                break;
            }
        }
        if (!found_partition_carrier_input) {
            throw std::runtime_error("Packed RMSNorm backward row-partition slot does not reference a local INPUT node.");
        }
    } else if (node.ragged_runtime_offsets_input_slot != UINT32_MAX) {
        throw std::runtime_error("Dense RMSNorm backward stage unexpectedly carries a row-partition runtime binding.");
    }
    if (node.rms_norm_normalized_feature_count == 0 || !(node.rms_norm_epsilon > 0.0)) {
        throw std::runtime_error("RMSNorm backward node has invalid hidden size or epsilon.");
    }
    if (!node.compute_dtype.has_value()) {
        throw std::runtime_error("RMSNorm backward node is missing compute dtype.");
    }

    auto compiled = make_shared<CompiledRmsNormBackward>();
    compiled->normalized_feature_count = node.rms_norm_normalized_feature_count;
    compiled->packed_row_capacity = node.rms_norm_packed_row_capacity;
    compiled->ragged_offsets_input_slot = node.ragged_runtime_offsets_input_slot;
    compiled->ragged_batch_size = node.ragged_runtime_batch_size;
    compiled->epsilon = node.rms_norm_epsilon;
    compiled->input_dtype = x_node.input_tensor_dtype.value();
    compiled->scale_dtype = scale_node.input_tensor_dtype.value();
    compiled->dy_dtype = dy_node.input_tensor_dtype.value();
    compiled->dx_dtype = compiled->input_dtype;
    compiled->dscale_dtype = compiled->scale_dtype;
    compiled->compute_dtype = toSupportedComputeDType(node.op, node.compute_dtype.value());
    compiled->debug_name = "thor_expr_rms_norm_backward";

    bool saw_dx_route = false;
    bool saw_dscale_route = false;
    for (const ExprNode& route : expr.nodes) {
        if (!isRmsNormBackwardOp(route.op)) {
            continue;
        }
        if (route.lhs != node.lhs || route.rhs != node.rhs || route.aux != node.aux ||
            route.rms_norm_normalized_feature_count != node.rms_norm_normalized_feature_count ||
            route.rms_norm_epsilon != node.rms_norm_epsilon ||
            route.rms_norm_packed_row_capacity != node.rms_norm_packed_row_capacity ||
            route.ragged_runtime_offsets_input_slot != node.ragged_runtime_offsets_input_slot ||
            route.ragged_runtime_batch_size != node.ragged_runtime_batch_size ||
            route.ragged_runtime_max_active_values != node.ragged_runtime_max_active_values ||
            route.compute_dtype != node.compute_dtype) {
            throw std::runtime_error("Merged RMSNorm-backward routes do not describe the same backward operation.");
        }
        const DataType expected_output_dtype =
            route.op == ExprOp::RMSNORM_BACKWARD_X ? compiled->dx_dtype : compiled->dscale_dtype;
        if (!route.output_dtype.has_value() || route.output_dtype.value() != expected_output_dtype) {
            throw std::runtime_error(
                "RMSNorm-backward route output dtype must match the stage's storage dtype; cast the gradient after the stage.");
        }
        saw_dx_route = saw_dx_route || route.op == ExprOp::RMSNORM_BACKWARD_X;
        saw_dscale_route = saw_dscale_route || route.op == ExprOp::RMSNORM_BACKWARD_SCALE;
    }
    if (!saw_dx_route && !saw_dscale_route) {
        throw std::runtime_error("RMSNorm-backward stage contains no backward output route.");
    }
    compiled->produces_dx = saw_dx_route;
    compiled->produces_dscale = saw_dscale_route;

    // Thor's backward kernel: x, dY and dX of one type, FP32 scale and arithmetic.
    if (compiled->dy_dtype != compiled->input_dtype || compiled->dx_dtype != compiled->input_dtype) {
        throw std::runtime_error("RMSNorm backward requires dY, dX and x in one dtype.");
    }
    requireLayerNormContract("RMSNorm backward", compiled->input_dtype, compiled->dy_dtype, compiled->scale_dtype, compiled->scale_dtype,
                             compiled->compute_dtype, compiled->epsilon);
    return compiled;
}

}  // namespace ThorImplementation

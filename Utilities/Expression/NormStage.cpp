#include "Utilities/Expression/NormStage.h"

#include <stdexcept>
#include <string>

#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "Utilities/Common/GpuMemoryDiagnostics.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/EquationCompilerInternal.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/StampedEquationInternal.h"

// The compile functions came from EquationCompiler.cpp, which uses namespace std.
using namespace std;

namespace ThorImplementation {

// The outer row count a norm descriptor covers: every row, or the first leading_outer of them.
static uint64_t normDescriptorOuter(uint64_t tensor_outer, std::optional<uint64_t> leading_outer, const char* stage) {
    if (!leading_outer.has_value()) {
        return tensor_outer;
    }
    if (leading_outer.value() == 0 || leading_outer.value() > tensor_outer) {
        throw std::runtime_error(std::string(stage) + " leading row count " + std::to_string(leading_outer.value()) +
                                 " must be in [1, " + std::to_string(tensor_outer) + "].");
    }
    return leading_outer.value();
}

// Standalone stamped-operation fallback sanitation for bucketed cuDNN RMSNorm.
// Expression execution inserts an explicit StampedSanitizePackedTail dependency
// instead, so its read-only RMSNorm stages never hide an in-place write.
static void ensureRmsNormExecutionWorkspace(StageScratch& workspace,
                                            const TensorPlacement& placement,
                                            uint64_t required_bytes,
                                            std::string_view category,
                                            std::string_view detail) {
    workspace.ensureBytes(placement, required_bytes, category, detail);
}

static void sanitizePackedRmsNormOverreadRows(Tensor tensor,
                                                uint64_t active_rows,
                                                uint64_t selected_rows,
                                                uint64_t full_capacity_rows,
                                                uint64_t outer_per_packed_row,
                                                Stream& stream) {
    if (selected_rows > full_capacity_rows || active_rows > selected_rows || outer_per_packed_row == 0) {
        throw std::runtime_error("Packed-row RMSNorm selected extent is incompatible with its logical active extent.");
    }
    if (active_rows == selected_rows) {
        return;
    }
    const std::vector<uint64_t> dims = tensor.getDimensions();
    if (dims.size() != 2 || dims[0] != full_capacity_rows * outer_per_packed_row || dims[1] == 0) {
        throw std::runtime_error("Packed-row RMSNorm operand must be a contiguous rank-2 full-capacity tensor.");
    }
    const uint64_t hidden = dims[1];
    const uint64_t active_outer = active_rows * outer_per_packed_row;
    const uint64_t selected_outer = selected_rows * outer_per_packed_row;
    tensor.memsetElementsAsync(stream, 0, active_outer * hidden, (selected_outer - active_outer) * hidden);
}

CudnnRmsNormDescriptor CompiledRmsNorm::descriptorFor(const Tensor& inputTensor,
                                                      const Tensor& scaleTensor,
                                                      const Tensor& outputTensor,
                                                      std::optional<uint64_t> leading_outer) const {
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
        throw std::runtime_error("Thor RMSNorm expression stage hidden dimension does not match the compiled descriptor.");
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

    CudnnRmsNormDescriptor descriptor;
    descriptor.outerSize = normDescriptorOuter(inputDims[0], leading_outer, "Thor RMSNorm expression stage");
    descriptor.normalizedFeatureCount = normalized_feature_count;
    descriptor.inputDataType = input_dtype;
    descriptor.parameterDataType = scale_dtype;
    descriptor.outputDataType = output_dtype;
    descriptor.computeDataType = compute_dtype;
    descriptor.epsilon = static_cast<float>(epsilon);
    descriptor.training = false;
    descriptor.fusedActivation = fused_activation;
    descriptor.debugName = debug_name;
    descriptor.validateForward();
    return descriptor;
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

CudnnRmsNormDescriptor CompiledRmsNormBackward::descriptorFor(const Tensor& inputTensor,
                                                              const Tensor& scaleTensor,
                                                              const Tensor& dyTensor,
                                                              const Tensor& dxTensor,
                                                              const Tensor& dscaleTensor,
                                                              std::optional<uint64_t> leading_outer) const {
    const std::vector<uint64_t> inputDims = inputTensor.getDimensions();
    if (inputDims.size() != 2 || dyTensor.getDimensions() != inputDims || dxTensor.getDimensions() != inputDims) {
        throw std::runtime_error("Thor RMSNorm backward stage requires rank-2 x/dy/dx tensors with identical dimensions.");
    }
    if (scaleTensor.getDimensions() != std::vector<uint64_t>{normalized_feature_count} ||
        dscaleTensor.getDimensions() != std::vector<uint64_t>{normalized_feature_count}) {
        throw std::runtime_error("Thor RMSNorm backward stage requires rank-1 scale/dscale tensors matching hidden size.");
    }
    if (inputDims[1] != normalized_feature_count) {
        throw std::runtime_error("Thor RMSNorm backward hidden dimension does not match the compiled descriptor.");
    }
    if (inputTensor.getDataType() != input_dtype || scaleTensor.getDataType() != scale_dtype ||
        dyTensor.getDataType() != dy_dtype || dxTensor.getDataType() != dx_dtype || dscaleTensor.getDataType() != dscale_dtype) {
        throw std::runtime_error("Thor RMSNorm backward tensor dtype does not match the compiled descriptor.");
    }

    CudnnRmsNormDescriptor descriptor;
    descriptor.outerSize = normDescriptorOuter(inputDims[0], leading_outer, "Thor RMSNorm backward stage");
    descriptor.normalizedFeatureCount = normalized_feature_count;
    descriptor.inputDataType = input_dtype;
    descriptor.parameterDataType = scale_dtype;
    descriptor.outputDataType = dy_dtype;
    descriptor.computeDataType = compute_dtype;
    descriptor.epsilon = static_cast<float>(epsilon);
    descriptor.training = true;
    descriptor.fusedActivation = CudnnRmsNormFusedActivation::NONE;
    descriptor.debugName = debug_name;
    descriptor.validateBackward();
    return descriptor;
}

CudnnLayerNormDescriptor CompiledLayerNorm::descriptorFor(const Tensor& inputTensor,
                                                           const Tensor& scaleTensor,
                                                           const Tensor& biasTensor,
                                                           const Tensor& outputTensor,
                                                           std::optional<uint64_t> leading_outer) const {
    const std::vector<uint64_t> input_dims = inputTensor.getDimensions();
    if (input_dims.size() != 2 || outputTensor.getDimensions() != input_dims) {
        throw std::runtime_error(
            "Thor LayerNorm expression stage requires rank-2 logical [outer, hidden] input/output tensors.");
    }
    if (scaleTensor.getDimensions() != std::vector<uint64_t>{normalized_feature_count} ||
        biasTensor.getDimensions() != std::vector<uint64_t>{normalized_feature_count} ||
        input_dims[1] != normalized_feature_count) {
        throw std::runtime_error("Thor LayerNorm expression stage parameter/hidden dimensions do not match.");
    }
    if (inputTensor.getDataType() != input_dtype || scaleTensor.getDataType() != scale_dtype ||
        biasTensor.getDataType() != bias_dtype || outputTensor.getDataType() != output_dtype) {
        throw std::runtime_error("Thor LayerNorm expression stage tensor dtype does not match compiled metadata.");
    }

    CudnnLayerNormDescriptor descriptor;
    descriptor.outerSize = normDescriptorOuter(input_dims[0], leading_outer, "Thor LayerNorm expression stage");
    descriptor.normalizedFeatureCount = normalized_feature_count;
    descriptor.inputDataType = input_dtype;
    descriptor.outputDataType = output_dtype;
    descriptor.parameterDataType = scale_dtype;
    descriptor.computeDataType = compute_dtype;
    descriptor.epsilon = static_cast<float>(epsilon);
    descriptor.training = false;
    descriptor.debugName = debug_name;
    descriptor.validateForward();
    return descriptor;
}

DataType CompiledLayerNormBackward::outputDTypeFor(ExprOp op) const {
    switch (op) {
        case ExprOp::LAYERNORM_BACKWARD_X: return dx_dtype;
        case ExprOp::LAYERNORM_BACKWARD_SCALE: return dscale_dtype;
        case ExprOp::LAYERNORM_BACKWARD_BIAS: return dbias_dtype;
        default: throw std::runtime_error("Expected LayerNorm backward output route.");
    }
}

CudnnLayerNormDescriptor CompiledLayerNormBackward::descriptorFor(const Tensor& input,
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
    const std::vector<uint64_t> affine_dims{normalized_feature_count};
    if (scale.getDimensions() != affine_dims || dscale.getDimensions() != affine_dims ||
        dbias.getDimensions() != affine_dims) {
        throw std::runtime_error("LayerNorm backward affine tensors must have shape [hidden].");
    }
    if (input.getDataType() != input_dtype || dy.getDataType() != dy_dtype ||
        dx.getDataType() != dx_dtype || scale.getDataType() != scale_dtype ||
        dscale.getDataType() != dscale_dtype || dbias.getDataType() != dbias_dtype) {
        throw std::runtime_error("LayerNorm backward tensor dtype does not match compiled metadata.");
    }
    if (dy_dtype != input_dtype) {
        throw std::runtime_error("LayerNorm backward cuDNN graph currently requires matching dY and x dtypes.");
    }
    CudnnLayerNormDescriptor descriptor;
    descriptor.outerSize = dims[0];
    descriptor.normalizedFeatureCount = normalized_feature_count;
    descriptor.inputDataType = input_dtype;
    descriptor.outputDataType = dy_dtype;
    descriptor.parameterDataType = scale_dtype;
    descriptor.computeDataType = compute_dtype;
    descriptor.epsilon = static_cast<float>(epsilon);
    descriptor.training = true;
    descriptor.debugName = debug_name;
    descriptor.validateBackward();
    return descriptor;
}

std::vector<uintptr_t> StampedRmsNorm::executablePlanIds() const {
    std::vector<std::pair<uint64_t, uintptr_t>> keyed;
    keyed.reserve(forward_executable_plans.size());
    for (const auto& [outer, plan] : forward_executable_plans) {
        keyed.emplace_back(outer, plan.executableId());
    }
    std::sort(keyed.begin(), keyed.end());
    std::vector<uintptr_t> ids;
    ids.reserve(keyed.size());
    for (const auto& [_, id] : keyed) ids.push_back(id);
    return ids;
}

std::vector<CudnnFrontendPlanSelection> StampedRmsNorm::planSelections() const {
    std::vector<std::pair<uint64_t, CudnnFrontendPlanSelection>> keyed;
    keyed.reserve(forward_executable_plans.size());
    for (const auto& [outer, plan] : forward_executable_plans) {
        keyed.emplace_back(outer, plan.selection());
    }
    std::sort(keyed.begin(), keyed.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<CudnnFrontendPlanSelection> selections;
    selections.reserve(keyed.size());
    for (auto& [_, selection] : keyed) selections.push_back(std::move(selection));
    return selections;
}

const CudnnRmsNormExecutablePlan& StampedRmsNorm::forwardExecutableForOuter(uint64_t outer) const {
    const auto iter = forward_executable_plans.find(outer);
    if (iter == forward_executable_plans.end()) {
        throw std::runtime_error("Stamped RMSNorm has no prepared local forward executable for outer extent " +
                                 std::to_string(outer) + ".");
    }
    return iter->second;
}

void StampedRmsNorm::prepareForwardExecutableFamily(bool training) {
    if (training && compiled_rms_norm->fused_activation != CudnnRmsNormFusedActivation::NONE) {
        throw std::runtime_error("RMSNorm fused activation backward is not supported.");
    }

    std::unordered_map<uint64_t, CudnnRmsNormExecutablePlan> prepared;
    uint64_t max_workspace_bytes = 0;
    auto prepare_descriptor = [&](CudnnRmsNormDescriptor descriptor) {
        descriptor.training = training;
        CudnnRmsNormExecutablePlan plan = CudnnRmsNorm::instance().prepareForward(descriptor, stream);
        max_workspace_bytes = std::max(max_workspace_bytes, plan.workspaceBytes());
        const uint64_t outer = plan.descriptor().outerSize;
        const auto [_, inserted] = prepared.emplace(outer, std::move(plan));
        if (!inserted) {
            throw std::runtime_error("Stamped RMSNorm finite family produced a duplicate outer extent.");
        }
    };

    if (compiled_rms_norm->packed_row_capacity == 0) {
        prepare_descriptor(compiled_rms_norm->descriptorFor(input, scale, output));
    } else {
        if (!row_partition_offsets.has_value() || compiled_rms_norm->ragged_batch_size == 0) {
            throw std::runtime_error("Packed-row RMSNorm requires an explicit row-partition runtime binding.");
        }
        const std::vector<uint64_t> input_dims = input.getDimensions();
        if (input_dims.size() != 2 || input_dims[0] % compiled_rms_norm->packed_row_capacity != 0) {
            throw std::runtime_error(
                "Packed-row RMSNorm requires logical [outer, hidden] input whose outer dimension is divisible by packed_row_capacity.");
        }
        const uint64_t outer_per_packed_row = input_dims[0] / compiled_rms_norm->packed_row_capacity;
        if (outer_per_packed_row == 0) {
            throw std::runtime_error("Packed-row RMSNorm outer samples per packed row must be non-zero.");
        }

        for (const uint64_t capacity_rows : makeRaggedRmsNormCapacityBuckets(compiled_rms_norm->packed_row_capacity)) {
            const uint64_t bucket_outer = capacity_rows * outer_per_packed_row;
            prepare_descriptor(compiled_rms_norm->descriptorFor(input, scale, output, bucket_outer));
        }
    }

    if (prepared.empty()) {
        throw std::runtime_error("Stamped RMSNorm prepared an empty executable family.");
    }
    forward_executable_plans = std::move(prepared);
    prepared_training_forward = training;
    ensureRmsNormExecutionWorkspace(
        workspace,
        input.getPlacement(),
        max_workspace_bytes,
        training ? "rmsnorm_training_forward" : "rmsnorm_forward",
        "input=" + input.getDescriptor().toString() + " packed_capacity=" +
            std::to_string(compiled_rms_norm->packed_row_capacity));
}

StampedRmsNorm::StampedRmsNorm(std::shared_ptr<CompiledRmsNorm> compiled,
                               const Tensor& input,
                               const Tensor& scale,
                               const Tensor& output,
                               const Stream& stream,
                               std::optional<Tensor> row_partition_offsets,
                               std::shared_ptr<RmsNormForwardState> forward_state,
                               bool packed_tail_prepared_externally)
    : compiled_rms_norm(std::move(compiled)),
      input(input),
      scale(scale),
      row_partition_offsets(std::move(row_partition_offsets)),
      output(output),
      stream(stream),
      forward_state(forward_state ? std::move(forward_state) : std::make_shared<RmsNormForwardState>()),
      packed_tail_prepared_externally(packed_tail_prepared_externally) {
    if (!compiled_rms_norm) {
        throw std::runtime_error("StampedRmsNorm requires a compiled RMSNorm payload.");
    }

    prepareForwardExecutableFamily(this->forward_state->retain_for_backward);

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
    uint64_t flops = raggedFlopCheckedMul(logical_numel.value(), 6, "StampedRmsNorm::runtimeLogicalFlopCount");
    if (compiled_rms_norm->fused_activation == CudnnRmsNormFusedActivation::SWISH) {
        flops = raggedFlopCheckedAdd(
            flops,
            raggedFlopCheckedMul(logical_numel.value(), 5, "StampedRmsNorm::runtimeLogicalFlopCount swish"),
            "StampedRmsNorm::runtimeLogicalFlopCount swish");
    }
    return flops;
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
    if (compiled_rms_norm->packed_row_capacity == 0) {
        const CudnnRmsNormExecutablePlan& plan = forwardExecutableForOuter(input.getDimensions().at(0));
        CudnnRmsNormForwardArgs args;
        args.x = input;
        args.scale = scale;
        args.y = output;
        if (plan.descriptor().training) {
            if (forward_state == nullptr || !forward_state->retain_for_backward ||
                !forward_state->inv_variance.isInitialized()) {
                throw std::runtime_error("Stamped RMSNorm training forward state was not prepared before execution.");
            }
            args.invVariance = forward_state->inv_variance;
            forward_state->has_valid_state = false;
        }
        std::optional<Tensor> workspace_tensor = workspace.tensorFor(run_stream, "RMSNorm forward");
        CudnnRmsNorm::instance().forward(plan, args, workspace_tensor, run_stream);
        if (plan.descriptor().training) {
            forward_state->has_valid_state = true;
            forward_state->packed_active_rows = 0;
            forward_state->packed_selected_rows = 0;
        }
        return;
    }

    if (!row_partition_offsets.has_value()) {
        throw std::runtime_error("Packed-row RMSNorm is missing its row-partition runtime binding.");
    }
    RowPartitionRuntime row_partition = RowPartitionRuntime::fromHostStateCarrier(
        row_partition_offsets.value(), compiled_rms_norm->ragged_batch_size, compiled_rms_norm->packed_row_capacity);
    const uint64_t active_rows = row_partition.requireHostActiveValueCount();

    const std::vector<uint64_t> input_dims = input.getDimensions();
    const uint64_t outer_per_packed_row = input_dims[0] / compiled_rms_norm->packed_row_capacity;
    const std::vector<uint64_t> buckets = makeRaggedRmsNormCapacityBuckets(compiled_rms_norm->packed_row_capacity);
    const uint64_t selected_rows =
        active_rows == 0 ? buckets.front() : chooseRaggedMatmulCapacityBucket(active_rows, buckets);
    const uint64_t selected_outer = selected_rows * outer_per_packed_row;

    // cuDNN deliberately executes the selected physical bucket. Expression plans
    // satisfy this through an explicit SANITIZE_PACKED_TAIL dependency; direct
    // StampedRmsNorm users retain the local sanitation path for API compatibility.
    if (!packed_tail_prepared_externally) {
        Tensor mutable_input = input;
        sanitizePackedRmsNormOverreadRows(mutable_input,
                                          active_rows,
                                          selected_rows,
                                          compiled_rms_norm->packed_row_capacity,
                                          outer_per_packed_row,
                                          run_stream);
    }

    // The bucket's plan covers the leading selected_outer rows of the full-capacity tensors.
    const CudnnRmsNormExecutablePlan& plan = forwardExecutableForOuter(selected_outer);
    CudnnRmsNormForwardArgs args;
    args.x = input;
    args.scale = scale;
    args.y = output;
    if (plan.descriptor().training) {
        if (forward_state == nullptr || !forward_state->retain_for_backward ||
            !forward_state->inv_variance.isInitialized()) {
            throw std::runtime_error("Packed stamped RMSNorm training forward state was not prepared before execution.");
        }
        args.invVariance = forward_state->inv_variance;
        forward_state->has_valid_state = false;
    }
    std::optional<Tensor> workspace_tensor = workspace.tensorFor(run_stream, "RMSNorm forward");
    CudnnRmsNorm::instance().forward(plan, args, workspace_tensor, run_stream);
    if (plan.descriptor().training) {
        forward_state->packed_active_rows = active_rows;
        forward_state->packed_selected_rows = selected_rows;
        forward_state->has_valid_state = true;
    }
}

void StampedRmsNorm::retainForwardStateForBackward() {
    if (compiled_rms_norm->fused_activation != CudnnRmsNormFusedActivation::NONE) {
        throw std::runtime_error("RMSNorm fused activation backward is not supported.");
    }

    if (!forward_state->retain_for_backward) {
        // A state produced before retention was requested would have come from an
        // inference forward and therefore cannot contain training invVariance.
        forward_state->has_valid_state = false;
    }

    if (!prepared_training_forward) {
        // Linking is a placement-time transition. Replace the inference family
        // with a complete local training family before any subsequent runOn().
        prepareForwardExecutableFamily(true);
    }

    forward_state->retain_for_backward = true;
    if (!forward_state->inv_variance.isInitialized()) {
        ScopedGpuAllocationContext allocation_context("rmsnorm_forward_inv_variance");
        forward_state->inv_variance =
            Tensor(input.getPlacement(), TensorDescriptor(DataType::FP32, {input.getDimensions().at(0)}));
    }
}

std::optional<PackedRowConsumerDiagnostic> StampedRmsNorm::packedRowConsumerDiagnostic() const {
    if (compiled_rms_norm->packed_row_capacity == 0) {
        return std::nullopt;
    }
    if (!row_partition_offsets.has_value()) {
        throw std::runtime_error("Packed-row RMSNorm diagnostic is missing its row-partition runtime binding.");
    }
    RowPartitionRuntime row_partition = RowPartitionRuntime::fromHostStateCarrier(
        row_partition_offsets.value(), compiled_rms_norm->ragged_batch_size, compiled_rms_norm->packed_row_capacity);
    const uint64_t active_rows = row_partition.requireHostActiveValueCount();
    const std::vector<uint64_t> buckets = makeRaggedRmsNormCapacityBuckets(compiled_rms_norm->packed_row_capacity);
    const uint64_t selected_rows =
        active_rows == 0 ? buckets.front() : chooseRaggedMatmulCapacityBucket(active_rows, buckets);
    if (selected_rows < active_rows || selected_rows > compiled_rms_norm->packed_row_capacity) {
        throw std::runtime_error("Packed-row RMSNorm diagnostic selected an invalid physical row extent.");
    }

    const std::vector<uint64_t> dims = input.getDimensions();
    if (dims.size() != 2 || dims[0] % compiled_rms_norm->packed_row_capacity != 0 || dims[1] == 0) {
        throw std::runtime_error("Packed-row RMSNorm diagnostic requires a contiguous rank-2 full-capacity input.");
    }
    const uint64_t outer_per_packed_row = dims[0] / compiled_rms_norm->packed_row_capacity;
    const uint64_t elements_per_packed_row = outer_per_packed_row * dims[1];
    const uint64_t bytes_per_packed_row = input.getDescriptor().getArraySizeInBytes(elements_per_packed_row);

    PackedRowConsumerDiagnostic diagnostic;
    diagnostic.kind = PackedRowConsumerKind::RmsNorm;
    diagnostic.active_rows = active_rows;
    diagnostic.selected_rows = selected_rows;
    diagnostic.full_capacity_rows = compiled_rms_norm->packed_row_capacity;
    diagnostic.sanitized_rows = selected_rows - active_rows;
    if (diagnostic.sanitized_rows != 0) {
        diagnostic.sanitized_operand_count = 1;
        diagnostic.sanitized_bytes = diagnostic.sanitized_rows * bytes_per_packed_row;
    }
    diagnostic.full_tail_bytes =
        (compiled_rms_norm->packed_row_capacity - active_rows) * bytes_per_packed_row;
    return diagnostic;
}

bool StampedRmsNorm::canProvideForwardStateFor(const CompiledRmsNormBackward& backward,
                                              const Tensor& input_tensor,
                                              const Tensor& scale_tensor,
                                              const Tensor& dy_tensor,
                                              const std::optional<Tensor>& backward_row_partition_offsets) const {
    if (compiled_rms_norm->fused_activation != CudnnRmsNormFusedActivation::NONE) {
        return false;
    }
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

std::vector<uintptr_t> StampedRmsNormBackward::backwardExecutablePlanIds() const {
    std::vector<std::pair<uint64_t, uintptr_t>> keyed;
    keyed.reserve(backward_executable_plans.size());
    for (const auto& [outer, plan] : backward_executable_plans) keyed.emplace_back(outer, plan.executableId());
    std::sort(keyed.begin(), keyed.end());
    std::vector<uintptr_t> ids;
    ids.reserve(keyed.size());
    for (const auto& [_, id] : keyed) ids.push_back(id);
    return ids;
}

std::vector<CudnnFrontendPlanSelection> StampedRmsNormBackward::backwardPlanSelections() const {
    std::vector<std::pair<uint64_t, CudnnFrontendPlanSelection>> keyed;
    keyed.reserve(backward_executable_plans.size());
    for (const auto& [outer, plan] : backward_executable_plans) keyed.emplace_back(outer, plan.selection());
    std::sort(keyed.begin(), keyed.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<CudnnFrontendPlanSelection> selections;
    selections.reserve(keyed.size());
    for (auto& [_, selection] : keyed) selections.push_back(std::move(selection));
    return selections;
}

const CudnnRmsNormExecutablePlan& StampedRmsNormBackward::backwardExecutableForOuter(uint64_t outer) const {
    const auto iter = backward_executable_plans.find(outer);
    if (iter == backward_executable_plans.end()) {
        throw std::runtime_error("Stamped RMSNorm backward has no prepared local executable for outer extent " +
                                 std::to_string(outer) + ".");
    }
    return iter->second;
}

void StampedRmsNormBackward::prepareBackwardExecutableFamilies() {
    std::unordered_map<uint64_t, CudnnRmsNormExecutablePlan> prepared_backward;
    uint64_t max_backward_workspace_bytes = 0;

    auto prepare_descriptor = [&](const CudnnRmsNormDescriptor& descriptor) {
        CudnnRmsNormExecutablePlan backward_plan = CudnnRmsNorm::instance().prepareBackward(descriptor, stream);
        max_backward_workspace_bytes = std::max(max_backward_workspace_bytes, backward_plan.workspaceBytes());
        const uint64_t outer = backward_plan.descriptor().outerSize;
        const auto [_, backward_inserted] = prepared_backward.emplace(outer, std::move(backward_plan));
        if (!backward_inserted) {
            throw std::runtime_error("Stamped RMSNorm backward finite family produced a duplicate outer extent.");
        }
    };

    if (compiled_rms_norm_backward->packed_row_capacity == 0) {
        prepare_descriptor(compiled_rms_norm_backward->descriptorFor(input, scale, dY, dX, dScale));
    } else {
        if (!row_partition_offsets.has_value() || compiled_rms_norm_backward->ragged_batch_size == 0) {
            throw std::runtime_error("Packed-row RMSNorm backward requires an explicit row-partition runtime binding.");
        }
        const std::vector<uint64_t> input_dims = input.getDimensions();
        if (input_dims.size() != 2 || input_dims[0] % compiled_rms_norm_backward->packed_row_capacity != 0) {
            throw std::runtime_error(
                "Packed-row RMSNorm backward requires [outer, hidden] input divisible by packed row capacity.");
        }
        const uint64_t outer_per_packed_row = input_dims[0] / compiled_rms_norm_backward->packed_row_capacity;
        if (outer_per_packed_row == 0) {
            throw std::runtime_error("Packed-row RMSNorm backward outer samples per packed row must be non-zero.");
        }
        for (const uint64_t capacity_rows : makeRaggedRmsNormCapacityBuckets(compiled_rms_norm_backward->packed_row_capacity)) {
            const uint64_t bucket_outer = capacity_rows * outer_per_packed_row;
            prepare_descriptor(compiled_rms_norm_backward->descriptorFor(input, scale, dY, dX, dScale, bucket_outer));
        }
    }

    if (prepared_backward.empty()) {
        throw std::runtime_error("Stamped RMSNorm backward prepared an empty executable family.");
    }
    backward_executable_plans = std::move(prepared_backward);

    ensureRmsNormExecutionWorkspace(
        backward_workspace,
        input.getPlacement(),
        max_backward_workspace_bytes,
        "rmsnorm_backward",
        "input=" + input.getDescriptor().toString() + " packed_capacity=" +
            std::to_string(compiled_rms_norm_backward->packed_row_capacity));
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

        // Match the fixed-shape LWA-3B semantic boundary rather than cuDNN's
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
                                               std::shared_ptr<RmsNormForwardState> saved_forward_state,
                                               bool packed_tails_prepared_externally)
    : compiled_rms_norm_backward(std::move(compiled)),
      input(input),
      scale(scale),
      dY(dY),
      dX(dX),
      dScale(dScale),
      row_partition_offsets(std::move(row_partition_offsets)),
      stream(stream),
      outputs({dX, dScale}),
      saved_forward_state(std::move(saved_forward_state)),
      packed_tails_prepared_externally(packed_tails_prepared_externally) {
    if (!compiled_rms_norm_backward) {
        throw std::runtime_error("StampedRmsNormBackward requires a compiled RMSNorm backward payload.");
    }

    prepareBackwardExecutableFamilies();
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

void StampedRmsNormBackward::runOn(Stream& run_stream) const {
    const std::shared_ptr<RmsNormForwardState> state = saved_forward_state;
    if (state == nullptr) {
        throw std::runtime_error(
            "RMSNorm backward is not linked to its matching retained real-forward state; "
            "forward replay is not a supported correctness path.");
    }

    if (compiled_rms_norm_backward->packed_row_capacity == 0) {
        const uint64_t outer = input.getDimensions().at(0);
        if (!state->has_valid_state || !state->inv_variance.isInitialized()) {
            throw std::runtime_error(
                "Dense RMSNorm backward requires retained cuDNN state produced by its matching real forward, but that forward state is invalid.");
        }

        const CudnnRmsNormExecutablePlan& backward_plan = backwardExecutableForOuter(outer);
        CudnnRmsNormBackwardArgs args;
        args.dy = dY;
        args.x = input;
        args.scale = scale;
        args.invVariance = state->inv_variance;
        args.dx = dX;
        args.dscale = dScale;
        std::optional<Tensor> workspace_tensor = backward_workspace.tensorFor(run_stream, "RMSNorm backward");
        CudnnRmsNorm::instance().backward(backward_plan, args, workspace_tensor, run_stream);
        return;
    }

    if (!row_partition_offsets.has_value()) {
        throw std::runtime_error("Packed-row RMSNorm backward is missing its row-partition runtime binding.");
    }
    RowPartitionRuntime row_partition = RowPartitionRuntime::fromHostStateCarrier(
        row_partition_offsets.value(), compiled_rms_norm_backward->ragged_batch_size, compiled_rms_norm_backward->packed_row_capacity);
    const uint64_t active_rows = row_partition.requireHostActiveValueCount();
    const std::vector<uint64_t> input_dims = input.getDimensions();
    const uint64_t outer_per_packed_row = input_dims[0] / compiled_rms_norm_backward->packed_row_capacity;
    const std::vector<uint64_t> buckets = makeRaggedRmsNormCapacityBuckets(compiled_rms_norm_backward->packed_row_capacity);
    const uint64_t selected_rows =
        active_rows == 0 ? buckets.front() : chooseRaggedMatmulCapacityBucket(active_rows, buckets);
    const uint64_t selected_outer = selected_rows * outer_per_packed_row;

    // dY is the backward consumer's newly supplied row-bound operand. Sanitize only
    // the bucket slack cuDNN will read. x was sanitized by the matching forward
    // consumer and remains the same retained forward input storage.
    if (!packed_tails_prepared_externally) {
        Tensor mutable_dy = dY;
        sanitizePackedRmsNormOverreadRows(mutable_dy,
                                          active_rows,
                                          selected_rows,
                                          compiled_rms_norm_backward->packed_row_capacity,
                                          outer_per_packed_row,
                                          run_stream);
    }

    if (!state->has_valid_state || !state->inv_variance.isInitialized() ||
        state->packed_active_rows != active_rows || state->packed_selected_rows != selected_rows) {
        throw std::runtime_error(
            "Packed-row RMSNorm backward requires retained cuDNN state from the matching real forward at the current logical/bucket extent.");
    }

    // The bucket's plan covers the leading selected_outer rows of the full-capacity tensors.
    const CudnnRmsNormExecutablePlan& backward_plan = backwardExecutableForOuter(selected_outer);
    CudnnRmsNormBackwardArgs args;
    args.dy = dY;
    args.x = input;
    args.scale = scale;
    args.invVariance = state->inv_variance;
    args.dx = dX;
    args.dscale = dScale;
    std::optional<Tensor> workspace_tensor = backward_workspace.tensorFor(run_stream, "RMSNorm backward");
    CudnnRmsNorm::instance().backward(backward_plan, args, workspace_tensor, run_stream);
}

std::vector<uintptr_t> StampedLayerNorm::executablePlanIds() const {
    std::vector<std::pair<uint64_t, uintptr_t>> keyed;
    keyed.reserve(forward_executable_plans.size());
    for (const auto& [outer, plan] : forward_executable_plans) {
        keyed.emplace_back(outer, plan.executableId());
    }
    std::sort(keyed.begin(), keyed.end());
    std::vector<uintptr_t> ids;
    ids.reserve(keyed.size());
    for (const auto& [_, id] : keyed) ids.push_back(id);
    return ids;
}

std::vector<CudnnFrontendPlanSelection> StampedLayerNorm::planSelections() const {
    std::vector<std::pair<uint64_t, CudnnFrontendPlanSelection>> keyed;
    keyed.reserve(forward_executable_plans.size());
    for (const auto& [outer, plan] : forward_executable_plans) {
        keyed.emplace_back(outer, plan.selection());
    }
    std::sort(keyed.begin(), keyed.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<CudnnFrontendPlanSelection> selections;
    selections.reserve(keyed.size());
    for (auto& [_, selection] : keyed) selections.push_back(std::move(selection));
    return selections;
}

uintptr_t StampedLayerNorm::executablePlanId() const {
    if (forward_executable_plans.size() != 1) {
        throw std::runtime_error("StampedLayerNorm executablePlanId requires exactly one prepared executable plan.");
    }
    return forward_executable_plans.begin()->second.executableId();
}

CudnnFrontendPlanSelection StampedLayerNorm::planSelection() const {
    if (forward_executable_plans.size() != 1) {
        throw std::runtime_error("StampedLayerNorm planSelection requires exactly one prepared executable plan.");
    }
    return forward_executable_plans.begin()->second.selection();
}

const CudnnLayerNormExecutablePlan& StampedLayerNorm::forwardExecutableForOuter(uint64_t outer) const {
    const auto iter = forward_executable_plans.find(outer);
    if (iter == forward_executable_plans.end()) {
        throw std::runtime_error("Stamped LayerNorm has no prepared local forward executable for outer extent " +
                                 std::to_string(outer) + ".");
    }
    return iter->second;
}

void StampedLayerNorm::prepareForwardExecutableFamily(bool training) {
    std::unordered_map<uint64_t, CudnnLayerNormExecutablePlan> prepared;
    uint64_t max_workspace_bytes = 0;
    auto prepare_descriptor = [&](CudnnLayerNormDescriptor descriptor) {
        descriptor.training = training;
        CudnnLayerNormExecutablePlan plan = CudnnLayerNorm::instance().prepareForward(descriptor, stream);
        max_workspace_bytes = std::max(max_workspace_bytes, plan.workspaceBytes());
        const uint64_t outer = plan.descriptor().outerSize;
        const auto [_, inserted] = prepared.emplace(outer, std::move(plan));
        if (!inserted) {
            throw std::runtime_error("Stamped LayerNorm finite family produced a duplicate outer extent.");
        }
    };

    if (compiled_layer_norm->packed_row_capacity == 0) {
        prepare_descriptor(compiled_layer_norm->descriptorFor(input, scale, bias, output));
    } else {
        if (!row_partition_offsets.has_value() || compiled_layer_norm->ragged_batch_size == 0) {
            throw std::runtime_error("Packed-row LayerNorm requires an explicit row-partition runtime binding.");
        }
        const std::vector<uint64_t> input_dims = input.getDimensions();
        if (input_dims.size() != 2 || input_dims[0] % compiled_layer_norm->packed_row_capacity != 0) {
            throw std::runtime_error(
                "Packed-row LayerNorm requires logical [outer, hidden] input whose outer dimension is divisible by packed_row_capacity.");
        }
        packed_outer_per_row = input_dims[0] / compiled_layer_norm->packed_row_capacity;
        if (packed_outer_per_row == 0) {
            throw std::runtime_error("Packed-row LayerNorm outer samples per packed row must be non-zero.");
        }

        // LayerNorm uses the same finite packed-row capacity family as RMSNorm.
        // It does not require tail sanitation: normalization is independent for
        // each outer sample, so inactive bucket rows cannot affect active rows.
        if (packed_capacity_buckets.empty()) {
            throw std::runtime_error("Packed-row LayerNorm is missing its precomputed finite capacity family.");
        }
        for (const uint64_t capacity_rows : packed_capacity_buckets) {
            const uint64_t bucket_outer = capacity_rows * packed_outer_per_row;
            prepare_descriptor(compiled_layer_norm->descriptorFor(input, scale, bias, output, bucket_outer));
        }
    }

    if (prepared.empty()) {
        throw std::runtime_error("Stamped LayerNorm prepared an empty executable family.");
    }
    forward_executable_plans = std::move(prepared);
    prepared_training_forward = training;
    ensureRmsNormExecutionWorkspace(
        workspace,
        input.getPlacement(),
        max_workspace_bytes,
        training ? "layernorm_training_forward" : "layernorm_forward",
        "input=" + input.getDescriptor().toString() + " packed_capacity=" +
            std::to_string(compiled_layer_norm->packed_row_capacity));
}

StampedLayerNorm::StampedLayerNorm(std::shared_ptr<CompiledLayerNorm> compiled,
                                   Tensor input,
                                   Tensor scale,
                                   Tensor bias,
                                   Tensor output,
                                   const Stream& stream,
                                   std::optional<Tensor> row_partition_offsets,
                                   std::shared_ptr<LayerNormForwardState> forward_state)
    : compiled_layer_norm(std::move(compiled)),
      input(std::move(input)),
      scale(std::move(scale)),
      bias(std::move(bias)),
      row_partition_offsets(std::move(row_partition_offsets)),
      output(std::move(output)),
      stream(stream),
      forward_state(forward_state ? std::move(forward_state) : std::make_shared<LayerNormForwardState>()) {
    if (!compiled_layer_norm) throw std::invalid_argument("StampedLayerNorm requires a compiled stage.");
    // Even if a caller supplies a retained state object, statistics from a
    // different stamped executable may never authorize backward here.
    this->forward_state->has_valid_state = false;
    const bool packed = compiled_layer_norm->packed_row_capacity != 0;
    if (packed != this->row_partition_offsets.has_value()) {
        throw std::runtime_error("LayerNorm row-partition binding does not match the compiled packed-row contract.");
    }
    if (packed) {
        packed_capacity_buckets = makeRaggedRmsNormCapacityBuckets(compiled_layer_norm->packed_row_capacity);
    }
    prepareForwardExecutableFamily(this->forward_state->retain_for_backward);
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
    if (!prepared_training_forward) {
        prepareForwardExecutableFamily(true);
    }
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
    if (compiled_layer_norm->packed_row_capacity == 0) {
        if (forward_executable_plans.size() != 1) {
            throw std::runtime_error("Dense LayerNorm requires exactly one prepared executable plan.");
        }
        CudnnLayerNormForwardArgs args;
        args.x = input;
        args.scale = scale;
        args.bias = bias;
        args.y = output;
        const CudnnLayerNormExecutablePlan& plan = forward_executable_plans.begin()->second;
        if (plan.descriptor().training) {
            if (!forward_state || !forward_state->retain_for_backward || !forward_state->mean.isInitialized() ||
                !forward_state->inv_variance.isInitialized()) {
                throw std::runtime_error("LayerNorm training forward was not prepared at placement time.");
            }
            args.mean = forward_state->mean;
            args.invVariance = forward_state->inv_variance;
            forward_state->has_valid_state = false;
        }
        std::optional<Tensor> workspace_tensor = workspace.tensorFor(run_stream, "LayerNorm forward");
        CudnnLayerNorm::instance().forward(plan, args, workspace_tensor, run_stream);
        if (plan.descriptor().training) {
            forward_state->has_valid_state = true;
            forward_state->packed_active_rows = 0;
            forward_state->packed_selected_rows = 0;
        }
        return;
    }

    if (!row_partition_offsets.has_value()) {
        throw std::runtime_error("Packed-row LayerNorm is missing its row-partition runtime binding.");
    }
    RowPartitionRuntime row_partition = RowPartitionRuntime::fromHostStateCarrier(
        row_partition_offsets.value(), compiled_layer_norm->ragged_batch_size, compiled_layer_norm->packed_row_capacity);
    const uint64_t active_rows = row_partition.requireHostActiveValueCount();
    if (active_rows == 0) {
        // A completed zero-active *training* forward is still a valid state
        // for zero-affine-gradient backward. Statistics are not read for it.
        // Do not misidentify an inference forward as a training provider.
        forward_state->has_valid_state = prepared_training_forward && forward_state->retain_for_backward;
        forward_state->packed_active_rows = 0;
        forward_state->packed_selected_rows = 0;
        return;
    }

    const uint64_t selected_rows = chooseRaggedMatmulCapacityBucket(active_rows, packed_capacity_buckets);
    const uint64_t selected_outer = selected_rows * packed_outer_per_row;

    // LayerNorm is row-local: inactive rows in the selected physical bucket do
    // not contribute to any active row. Deliberately do not sanitize the tail.
    // The bucket's plan covers the leading selected_outer rows of the full-capacity tensors.
    CudnnLayerNormForwardArgs args;
    args.x = input;
    args.scale = scale;
    args.bias = bias;
    args.y = output;
    const CudnnLayerNormExecutablePlan& plan = forwardExecutableForOuter(selected_outer);
    if (plan.descriptor().training) {
        if (!forward_state || !forward_state->retain_for_backward || !forward_state->mean.isInitialized() ||
            !forward_state->inv_variance.isInitialized()) {
            throw std::runtime_error("Packed LayerNorm training forward was not prepared at placement time.");
        }
        args.mean = forward_state->mean;
        args.invVariance = forward_state->inv_variance;
        forward_state->has_valid_state = false;
    }
    std::optional<Tensor> workspace_tensor = workspace.tensorFor(run_stream, "LayerNorm forward");
    CudnnLayerNorm::instance().forward(plan, args, workspace_tensor, run_stream);
    if (plan.descriptor().training) {
        forward_state->packed_active_rows = active_rows;
        forward_state->packed_selected_rows = selected_rows;
        forward_state->has_valid_state = true;
    }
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
    // Validate shape/dtypes for both execution routes. The packed route uses
    // Thor's active-only kernels (cuDNN would reduce over inactive bucket rows);
    // its plan and workspace (the dScale / dBias partial rows) are made here.
    const CudnnLayerNormDescriptor descriptor = compiled->descriptorFor(input, scale, dY, dX, dScale, dBias);
    if (packed) {
        if (compiled->ragged_batch_size == 0 || compiled->normalized_feature_count == 0 ||
            input.getDimensions().at(0) % compiled->packed_row_capacity != 0 ||
            input.getDimensions().at(0) < compiled->packed_row_capacity) {
            throw std::runtime_error("Packed LayerNorm backward requires a valid physical outer extent.");
        }
        packed_backward_plan = planPackedLayerNormBackward(input.getDataType(),
                                                           input.getDimensions().at(0),
                                                           input.getDimensions().at(1),
                                                           static_cast<int>(input.getPlacement().getDeviceNum()));
        ensureRmsNormExecutionWorkspace(workspace,
                                        input.getPlacement(),
                                        packed_backward_plan->workspaceBytes,
                                        "layernorm_backward_packed",
                                        "input=" + input.getDescriptor().toString());
        return;
    }
    CudnnLayerNormExecutablePlan plan = CudnnLayerNorm::instance().prepareBackward(descriptor, stream);
    const uint64_t required_workspace_bytes = plan.workspaceBytes();
    backward_executable_plans.emplace(descriptor.outerSize, std::move(plan));
    ensureRmsNormExecutionWorkspace(workspace,
                                    input.getPlacement(),
                                    required_workspace_bytes,
                                    "layernorm_backward",
                                    "input=" + input.getDescriptor().toString());
}

std::vector<uintptr_t> StampedLayerNormBackward::backwardExecutablePlanIds() const {
    std::vector<uintptr_t> ids;
    ids.reserve(backward_executable_plans.size());
    for (const auto& [_, plan] : backward_executable_plans) {
        ids.push_back(plan.executableId());
    }
    return ids;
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

void StampedLayerNormBackward::runOn(Stream& run_stream) const {
    const auto& state = saved_forward_state;
    if (!state || !state->has_valid_state || !state->mean.isInitialized() ||
        !state->inv_variance.isInitialized()) {
        throw std::runtime_error("LayerNorm backward requires statistics from its matching real training forward.");
    }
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
        const uint64_t active_outer = active_values * outer_per_value;
        if (state->packed_active_rows != active_values ||
            (active_values != 0 && state->packed_selected_rows < active_values) ||
            (active_values == 0 && state->packed_selected_rows != 0)) {
            throw std::runtime_error("Packed LayerNorm backward active extent differs from its retained forward.");
        }
        // On zero active values the forward published a valid empty marker;
        // launch zero affine reductions without reading stale statistics/dY.
        // The claim state at the workspace's start tolerates another lessee's bytes: a launch that does not find its
        // tags hands out slices statically, and every launch leaves the tags for the next.
        const std::optional<Tensor> workspace_tensor = workspace.tensorFor(run_stream, "Packed LayerNorm backward");
        if (!packed_backward_plan.has_value() || !workspace_tensor.has_value()) {
            throw std::runtime_error("Packed LayerNorm backward was not prepared.");
        }
        launchPackedLayerNormBackwardActivePrefix(*packed_backward_plan, input, scale, dY, state->mean,
                                                  state->inv_variance, dX, dScale, dBias, *workspace_tensor, active_outer,
                                                  run_stream.getStream());
        return;
    }
    const auto iter = backward_executable_plans.find(input.getDimensions().at(0));
    if (iter == backward_executable_plans.end()) {
        throw std::runtime_error("LayerNorm backward has no prepared stamp-local executable for this outer extent.");
    }
    CudnnLayerNormBackwardArgs args;
    args.dy = dY;
    args.x = input;
    args.scale = scale;
    args.mean = state->mean;
    args.invVariance = state->inv_variance;
    args.dx = dX;
    args.dscale = dScale;
    args.dbias = dBias;
    std::optional<Tensor> workspace_tensor = workspace.tensorFor(run_stream, "LayerNorm backward");
    CudnnLayerNorm::instance().backward(iter->second, args, workspace_tensor, run_stream);
}

DataType CompiledRmsNorm::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    (void)stage;
    (void)output_idx;
    return output_dtype;
}

uint64_t CompiledRmsNorm::stageFlops(const CompiledExecutionStage& stage,
                                     const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    if (stage_input_dims.empty()) {
        throw std::runtime_error("RMSNorm stage missing input dims while computing FLOPs.");
    }
    const uint64_t base_flops = checkedMulU64(numelFromDims(stage_input_dims[0]), 6, "computeRmsNormStageFlops");
    if (fused_activation == CudnnRmsNormFusedActivation::SWISH) {
        return checkedAddU64(base_flops, checkedMulU64(numelFromDims(stage_input_dims[0]), 5, "computeRmsNormStageFlops"), "computeRmsNormStageFlops");
    }
    return base_flops;
}

uint64_t CompiledRmsNorm::stageLogicalBytes(StageLogicalByteTally& tally) const {
    // x + scale -> y. cuDNN workspace and retained inverse-variance
    // state are implementation details, not logical tensor traffic.
    tally.addInput(0);
    tally.addInput(1);
    tally.addAllOutputs();
    return tally.total;
}

std::vector<uint64_t> CompiledRmsNorm::stageOutputDims(const CompiledExecutionStage& stage,
                                                       size_t output_idx,
                                                       const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    (void)output_idx;
    const size_t expected_rms_norm_inputs = ragged_offsets_input_slot == UINT32_MAX ? 2u : 3u;
    if (stage_input_dims.size() != expected_rms_norm_inputs) {
        throw std::runtime_error("resolveOutputDimsForStageOutput RMSNorm stage input count does not match its compiled row-partition binding.");
    }
    return inferRmsNormOutputDims(*this, stage_input_dims[0], stage_input_dims[1]);
}

void CompiledRmsNorm::checkStageArity(const CompiledExecutionStage& stage) const {
    const size_t expected_rms_norm_inputs = ragged_offsets_input_slot == UINT32_MAX ? 2u : 3u;
    if (stage.input_value_ids.size() != expected_rms_norm_inputs || stage.outputs.size() != 1) {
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
    (void)output_idx;
    return output_dtype;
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
    (void)output_idx;
    const size_t expected_layer_norm_inputs = ragged_offsets_input_slot == UINT32_MAX ? 3u : 4u;
    if (stage_input_dims.size() != expected_layer_norm_inputs) {
        throw std::runtime_error(
            "resolveOutputDimsForStageOutput LayerNorm stage input count does not match its compiled row-partition binding.");
    }
    return inferLayerNormOutputDims(*this, stage_input_dims[0], stage_input_dims[1], stage_input_dims[2]);
}

void CompiledLayerNorm::checkStageArity(const CompiledExecutionStage& stage) const {
    const size_t expected_layer_norm_inputs = ragged_offsets_input_slot == UINT32_MAX ? 3u : 4u;
    if (stage.input_value_ids.size() != expected_layer_norm_inputs || stage.outputs.size() != 1) {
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
    if (stage.outputs.size() != 1) {
        throw std::runtime_error("RMSNorm stage expects exactly one output.");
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
    bool packedTailPreparedExternally = false;
    if (rowPartitionOffsets.has_value()) {
        const uint32_t offsets_value_id =
            stage.input_value_ids.at(stage.rms_norm->ragged_offsets_input_slot);
        ensurePackedTailSanitized(stage.input_value_ids.at(0),
                                  offsets_value_id,
                                  inputTensor,
                                  rowPartitionOffsets.value(),
                                  stage.rms_norm->ragged_batch_size,
                                  stage.rms_norm->packed_row_capacity,
                                  dependency_stage_indices);
        packedTailPreparedExternally = true;
        std::sort(dependency_stage_indices.begin(), dependency_stage_indices.end());
    }
    const CompiledStageOutput& stageOutput = stage.outputs[0];
    const std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
    std::optional<Tensor> preallocated = preallocatedForStageOutput(stageOutput, output_dims);

    std::shared_ptr<StampedRmsNorm> stampedRmsNorm =
        equation.stampRmsNorm(stage.rms_norm,
                     inputTensor,
                     scaleTensor,
                     preallocated,
                     stream,
                     rowPartitionOffsets,
                     packedTailPreparedExternally);
    Tensor outputTensor = stampedRmsNorm->getOutputTensor();

    values[stageOutput.value_id] = outputTensor;
    producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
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

    bool packedTailsPreparedExternally = false;
    if (packedRmsNormBackward) {
        const uint32_t offsets_value_id = stage.input_value_ids.at(3);
        ensurePackedTailSanitized(stage.input_value_ids.at(0),
                                  offsets_value_id,
                                  inputTensor,
                                  rowPartitionOffsets.value(),
                                  stage.rms_norm_backward->ragged_batch_size,
                                  stage.rms_norm_backward->packed_row_capacity,
                                  dependency_stage_indices);
        ensurePackedTailSanitized(stage.input_value_ids.at(2),
                                  offsets_value_id,
                                  dYTensor,
                                  rowPartitionOffsets.value(),
                                  stage.rms_norm_backward->ragged_batch_size,
                                  stage.rms_norm_backward->packed_row_capacity,
                                  dependency_stage_indices);
        packedTailsPreparedExternally = true;
        std::sort(dependency_stage_indices.begin(), dependency_stage_indices.end());
    }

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
        nullptr,
        packedTailsPreparedExternally);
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
    if (stageInputs.size() != expectedLayerNormInputs || stage.outputs.size() != 1) {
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
    const CompiledStageOutput& stageOutput = stage.outputs[0];
    const std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
    std::optional<Tensor> preallocated = preallocatedForStageOutput(stageOutput, output_dims);

    std::shared_ptr<StampedLayerNorm> stampedLayerNorm =
        equation.stampLayerNorm(stage.layer_norm, inputTensor, scaleTensor, biasTensor, preallocated, stream, rowPartitionOffsets);
    Tensor outputTensor = stampedLayerNorm->getOutputTensor();
    values[stageOutput.value_id] = outputTensor;
    producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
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
                                                               bool packedTailPreparedExternally) const {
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
    } else {
        TensorDescriptor outputDescriptor(compiledStage->output_dtype, output_dims);
        output = Tensor(adaptedInput.getPlacement(), outputDescriptor);
    }

    return std::make_shared<StampedRmsNorm>(
        compiledStage, adaptedInput, adaptedScale, output, stream, rowPartitionOffsets, nullptr, packedTailPreparedExternally);
}

std::shared_ptr<StampedRmsNormBackward> FusedEquation::stampRmsNormBackward(
    const std::shared_ptr<CompiledRmsNormBackward>& compiledStage,
    const Tensor& input,
    const Tensor& scale,
    const Tensor& dY,
    const std::vector<std::optional<Tensor>>& preallocatedOutputs,
    const Stream& stream,
    const std::optional<Tensor>& rowPartitionOffsets,
    std::shared_ptr<RmsNormForwardState> saved_forward_state,
    bool packedTailsPreparedExternally) const {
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
    // Dense backward has one physical extent. Packed backward pre-warms its finite
    // bucket family in StampedRmsNormBackward instead of building the full-capacity graph.
    (void)compiledStage->descriptorFor(input, scale, dY, dX, dScale);
    if (compiledStage->packed_row_capacity == 0) {
        CudnnRmsNormDescriptor warm_descriptor = compiledStage->descriptorFor(input, scale, dY, dX, dScale);
        CudnnRmsNorm::instance().warmBackward(warm_descriptor, stream.getGpuNum());
    }
    return std::make_shared<StampedRmsNormBackward>(
        compiledStage,
        input,
        scale,
        dY,
        dX,
        dScale,
        stream,
        rowPartitionOffsets,
        std::move(saved_forward_state),
        packedTailsPreparedExternally);
}

std::shared_ptr<StampedLayerNorm> FusedEquation::stampLayerNorm(
    const std::shared_ptr<CompiledLayerNorm>& compiledStage,
    Tensor& input,
    Tensor& scale,
    Tensor& bias,
    const std::optional<Tensor>& preallocatedOutput,
    const Stream& stream,
    const std::optional<Tensor>& rowPartitionOffsets) const {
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
    } else {
        output = Tensor(input.getPlacement(), TensorDescriptor(compiledStage->output_dtype, output_dims));
    }
    return std::make_shared<StampedLayerNorm>(compiledStage, input, scale, bias, output, stream, rowPartitionOffsets);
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
            // The cuDNN backward ABI always writes all three gradients. Internal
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
    compiled->fused_activation = node.rms_norm_fused_activation;
    compiled->debug_name =
        node.rms_norm_fused_activation == CudnnRmsNormFusedActivation::SWISH ? "thor_expr_rms_norm_swish" : "thor_expr_rms_norm";

    CudnnRmsNormDescriptor descriptor;
    descriptor.outerSize = 1;
    descriptor.normalizedFeatureCount = compiled->normalized_feature_count;
    descriptor.inputDataType = input_dtype;
    descriptor.parameterDataType = scale_dtype;
    descriptor.outputDataType = output_dtype;
    descriptor.computeDataType = compute_dtype;
    descriptor.epsilon = static_cast<float>(compiled->epsilon);
    descriptor.training = false;
    descriptor.fusedActivation = compiled->fused_activation;
    descriptor.debugName = compiled->debug_name;
    descriptor.validateForward();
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

    CudnnLayerNormDescriptor descriptor;
    descriptor.outerSize = 1;
    descriptor.normalizedFeatureCount = compiled->normalized_feature_count;
    descriptor.inputDataType = compiled->input_dtype;
    descriptor.outputDataType = compiled->output_dtype;
    if (compiled->scale_dtype != compiled->bias_dtype) {
        throw std::runtime_error("LayerNorm scale and bias must use the same parameter dtype.");
    }
    descriptor.parameterDataType = compiled->scale_dtype;
    descriptor.computeDataType = compiled->compute_dtype;
    descriptor.epsilon = static_cast<float>(compiled->epsilon);
    descriptor.training = false;
    descriptor.debugName = compiled->debug_name;
    descriptor.validateForward();
    return compiled;
}

// Compile the three differentiable routes as *one* cuDNN backward descriptor.
// Its physical execution and link to a real training forward are installed in
// the next stamped-executor patch. Do not lower these routes to a fused kernel.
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
    // The current cuDNN wrapper's backward graph types dY using the input
    // dtype. Reject mixed output/input dtypes until that physical graph is
    // explicitly taught to accept and validate a differently typed dY.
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
            throw std::runtime_error("LayerNorm backward route must use cuDNN storage dtype; cast after the stage.");
        }
        compiled->produces_dx |= route.op == ExprOp::LAYERNORM_BACKWARD_X;
        compiled->produces_dscale |= route.op == ExprOp::LAYERNORM_BACKWARD_SCALE;
        compiled->produces_dbias |= route.op == ExprOp::LAYERNORM_BACKWARD_BIAS;
    }
    if (!compiled->produces_dx && !compiled->produces_dscale && !compiled->produces_dbias) {
        throw std::runtime_error("LayerNorm backward stage contains no gradient routes.");
    }
    CudnnLayerNormDescriptor descriptor;
    descriptor.outerSize = 1;
    descriptor.normalizedFeatureCount = compiled->normalized_feature_count;
    descriptor.inputDataType = compiled->input_dtype;
    descriptor.outputDataType = compiled->dy_dtype;
    descriptor.parameterDataType = compiled->scale_dtype;
    descriptor.computeDataType = compiled->compute_dtype;
    descriptor.epsilon = static_cast<float>(compiled->epsilon);
    descriptor.training = true;
    descriptor.debugName = compiled->debug_name;
    descriptor.validateBackward();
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
    if (node.rms_norm_fused_activation != CudnnRmsNormFusedActivation::NONE) {
        throw std::runtime_error("RMSNorm fused activation backward is not supported.");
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
            route.rms_norm_fused_activation != CudnnRmsNormFusedActivation::NONE || route.compute_dtype != node.compute_dtype) {
            throw std::runtime_error("Merged RMSNorm-backward routes do not describe the same cuDNN backward operation.");
        }
        const DataType expected_output_dtype =
            route.op == ExprOp::RMSNORM_BACKWARD_X ? compiled->dx_dtype : compiled->dscale_dtype;
        if (!route.output_dtype.has_value() || route.output_dtype.value() != expected_output_dtype) {
            throw std::runtime_error(
                "RMSNorm-backward route output dtype must match the storage dtype required by cuDNN; cast the gradient after the stage.");
        }
        saw_dx_route = saw_dx_route || route.op == ExprOp::RMSNORM_BACKWARD_X;
        saw_dscale_route = saw_dscale_route || route.op == ExprOp::RMSNORM_BACKWARD_SCALE;
    }
    if (!saw_dx_route && !saw_dscale_route) {
        throw std::runtime_error("RMSNorm-backward stage contains no backward output route.");
    }
    compiled->produces_dx = saw_dx_route;
    compiled->produces_dscale = saw_dscale_route;

    // Validate the dtype/configuration contract independent of the eventual outer dimension.
    CudnnRmsNormDescriptor descriptor;
    descriptor.outerSize = 1;
    descriptor.normalizedFeatureCount = compiled->normalized_feature_count;
    descriptor.inputDataType = compiled->input_dtype;
    descriptor.parameterDataType = compiled->scale_dtype;
    descriptor.outputDataType = compiled->dy_dtype;
    descriptor.computeDataType = compiled->compute_dtype;
    descriptor.epsilon = static_cast<float>(compiled->epsilon);
    descriptor.training = true;
    descriptor.fusedActivation = CudnnRmsNormFusedActivation::NONE;
    descriptor.debugName = compiled->debug_name;
    descriptor.validateBackward();
    return compiled;
}

}  // namespace ThorImplementation

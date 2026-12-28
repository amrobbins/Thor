#include "Utilities/Expression/ReductionStage.h"

#include <stdexcept>
#include <string>

#include "Utilities/Common/GpuMemoryDiagnostics.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/EquationCompilerInternal.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/StageIoDiagnostic.h"
#include "Utilities/Expression/StampedEquationInternal.h"
#include "Utilities/TensorOperations/Ragged/RowPartitionDTypePolicy.h"
#include "Utilities/TensorOperations/Reduction/Joined/JoinedReduction.h"
#include "Utilities/TensorOperations/Reduction/KR/FusableKRSum.h"

// The reduction code came from StampedEquation.cpp and FusedEquation.cpp, which both use namespace std.
using namespace std;

namespace ThorImplementation {

StampedReduction::StampedReduction(std::shared_ptr<BuiltReduction> built,
                                   const StridedSpan& input,
                                   const Tensor& output,
                                   const Stream& stream)
    : built_reduction(std::move(built)), input(input), output(output), stream(stream) {
    THOR_THROW_IF_FALSE(built_reduction->key.result_kind == ReductionResultKind::Value);
    THOR_THROW_IF_FALSE(built_reduction->value_op.has_value());
    THOR_THROW_IF_FALSE(built_reduction->geometry.has_value());
    THOR_THROW_IF_FALSE(input.getDataType() == built_reduction->key.input_dtype);
    THOR_THROW_IF_FALSE(output.getDataType() == built_reduction->key.output_dtype);

    std::vector<uint32_t> axes;
    axes.reserve(built_reduction->key.reduction_axes.size());
    for (uint64_t axis : built_reduction->key.reduction_axes) {
        THOR_THROW_IF_FALSE(axis <= UINT32_MAX);
        axes.push_back(static_cast<uint32_t>(axis));
    }
    cub_reduction = Reducer(built_reduction->value_op.value(), std::move(axes), output.getDataType())
                        .stamp(input, output, stream);
    THOR_THROW_IF_FALSE(cub_reduction->getGeometry().path == built_reduction->geometry->path);
}

void StampedReduction::run() { runOn(stream); }

void StampedReduction::runOn(Stream& run_stream) const {
    if (arg_reduction != nullptr) {
        arg_reduction->runOn(run_stream);
        return;
    }
    THOR_THROW_IF_FALSE(cub_reduction != nullptr);
    cub_reduction->runOn(run_stream);
}

StageFusion StampedReduction::stageFusion(const CompiledExecutionStage& stage,
                                          const std::vector<StageFusionTensor>& inputs,
                                          const std::vector<StageFusionTensor>& outputs) const {
    if (isJoined()) {
        if (inputs.size() != 1 || outputs.size() != 1) throw std::invalid_argument("A joined reduction's fusion takes its input and its output.");
        const StampedReducer::FusableJoined joined = cub_reduction->fusableJoined().value();
        return {{ReductionInternal::Joined::fusableJoinedReduction(joined.shape, joined.semantics, inputs.front().dtype, outputs.front().dtype, inputs.front().tensor,
                                                                   outputs.front().tensor, joined.output_scale, joined.input_alignment, joined.output_alignment)}, {}};
    }
    if (isFusableInRows()) {
        namespace Joined = ReductionInternal::Joined;
        if (inputs.size() != 1 || outputs.size() != 2) throw std::invalid_argument("A sum of rows' fusion takes its input, its output and its partials.");
        const StampedReducer::FusableRows sum = cub_reduction->fusableRows().value();
        FusableKernel rows = Joined::fusableJoinedReduction(sum.rows.pass, {}, inputs.front().dtype, DataType::FP32, inputs.front().tensor, outputs.back().tensor, 1.0f, sum.input_alignment);
        rows.source.label = "sum_rows";
        return {{std::move(rows)}, {}};
    }
    const std::optional<StampedReducer::FusableSum> sum = cub_reduction == nullptr ? std::nullopt : cub_reduction->fusableSum();
    if (!sum.has_value()) return StageFusion::no("it is not a sum to FP32 by one kernel of the rows' last elements");
    if (const std::string why = ReductionInternal::KR::whyNoFusableKRSum(sum->shape, input.getDataType()); !why.empty()) return StageFusion::no(why);
    const bool split = sum->shape.staged();
    if (inputs.size() != 1 || outputs.size() != stage.outputs.size() + (split ? 1 : 0)) throw std::invalid_argument("A reduction's fusion takes its input, its output and a Split's partials.");
    return {{ReductionInternal::KR::fusableKRSum(sum->shape, inputs.front().dtype, inputs.front().tensor, outputs.back().tensor, sum->output_scale)}, {}};
}

std::vector<Tensor> StampedReduction::alsoWrites() const {
    if (isFusableInRows()) {
        if (partials_sum == nullptr) {
            const StampedReducer::FusableRows sum = cub_reduction->fusableRows().value();
            const ScopedGpuAllocationContext allocation_context("reduction_fused_partials");
            const Tensor partials(output.getPlacement(), TensorDescriptor(DataType::FP32, {sum.rows.outer, sum.rows.shards, sum.rows.pass.inner}));
            Tensor sums = output;
            sums.reshape({sum.rows.outer, sum.rows.pass.inner});
            partials_sum = Reducer(ReductionOp::Sum, 1U, output.getDataType(), sum.output_scale).stamp(partials, sums, stream);
            fused_partials = partials;
        }
        return {fused_partials};
    }
    const std::optional<StampedReducer::FusableSum> sum = cub_reduction == nullptr ? std::nullopt : cub_reduction->fusableSum();
    if (!sum.has_value() || !sum->shape.staged()) return {};
    if (!fused_partials.isInitialized()) fused_partials = cub_reduction->fusedSumPartials();
    return {fused_partials};
}

void StampedReduction::runRestOn(Stream& run_stream) const {
    THOR_THROW_IF_FALSE(cub_reduction != nullptr);
    if (partials_sum != nullptr) {
        partials_sum->runOn(run_stream);
        return;
    }
    cub_reduction->finishFusedSumOn(fused_partials, run_stream, cub_reduction->getOutputScale());
}

namespace {

bool isArgValueStorageDType(DataType dtype) {
    return dtype == DataType::FP8_E4M3 || dtype == DataType::FP8_E5M2 || dtype == DataType::FP16 || dtype == DataType::BF16 ||
           dtype == DataType::FP32;
}

}  // namespace

bool StampedReduction::canProvideWinnerIndicesFor(ArgReductionOp backward_op,
                                                  const StridedSpan& backward_input,
                                                  const std::vector<uint64_t>& reduction_axes) const {
    if (!built_reduction->value_op.has_value() || !input.isInitialized() || !backward_input.isInitialized()) {
        return false;
    }
    const ReductionOp wanted = backward_op == ArgReductionOp::ArgMin ? ReductionOp::Min : ReductionOp::Max;
    if (built_reduction->value_op.value() != wanted || built_reduction->key.reduction_axes != reduction_axes) {
        return false;
    }
    // The same elements: the same storage read under the same layout.
    if (!(input.getSourceTensor() == backward_input.getSourceTensor()) || input.getMemPtr() != backward_input.getMemPtr() ||
        input.getDataType() != backward_input.getDataType() || input.getDimensions() != backward_input.getDimensions() ||
        input.getStridesElements() != backward_input.getStridesElements()) {
        return false;
    }
    // The ARG reduction writes the winner's value: exact in the input's own type or FP32, which is all it is asked for.
    const DataType input_dtype = input.getDataType();
    const DataType output_dtype = output.getDataType();
    if (!isArgValueStorageDType(input_dtype) || (output_dtype != input_dtype && output_dtype != DataType::FP32)) {
        return false;
    }
    return built_reduction->geometry.has_value() &&
           built_reduction->geometry->reduction_size <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
}

Tensor StampedReduction::retainWinnerIndicesForBackward() {
    if (arg_reduction != nullptr) {
        return winner_indices.value();
    }
    THOR_THROW_IF_FALSE(built_reduction->value_op.has_value());
    const ReductionOp value_op = built_reduction->value_op.value();
    THOR_THROW_IF_FALSE(value_op == ReductionOp::Min || value_op == ReductionOp::Max);

    std::vector<uint32_t> axes;
    axes.reserve(built_reduction->key.reduction_axes.size());
    for (uint64_t axis : built_reduction->key.reduction_axes) {
        THOR_THROW_IF_FALSE(axis <= UINT32_MAX);
        axes.push_back(static_cast<uint32_t>(axis));
    }
    ArgReductionOutputOptions outputs;
    outputs.produce_value = true;
    outputs.produce_index = true;
    outputs.value_output_dtype = output.getDataType();
    outputs.index_output_dtype = DataType::UINT32;

    Tensor indices;
    {
        ScopedGpuAllocationContext allocation_context("reduce_minmax_forward_winner_indices");
        indices = Tensor(input.getPlacement(),
                         TensorDescriptor(DataType::UINT32,
                                          StampedEquation::computeReductionOutputDims(
                                              input.getDimensions(), built_reduction->key.reduction_axes, {})));
    }
    arg_reduction = ArgReducer(value_op == ReductionOp::Min ? ArgReductionOp::ArgMin : ArgReductionOp::ArgMax, std::move(axes), outputs)
                        .stamp(input, output, indices, stream);
    winner_indices = indices;
    cub_reduction.reset();
    return indices;
}

StampedArgMinMax::StampedArgMinMax(std::shared_ptr<BuiltReduction> built,
                                   const StridedSpan& input,
                                   const Tensor& output,
                                   const Stream& stream)
    : built_reduction(std::move(built)), input(input), output(output), stream(stream) {
    if (built_reduction->key.result_kind != ReductionResultKind::Indices || !built_reduction->arg_op.has_value()
        || !built_reduction->geometry.has_value()) {
        throw std::runtime_error("StampedArgMinMax requires an index-producing reduction plan.");
    }

    std::vector<uint32_t> axes;
    axes.reserve(built_reduction->key.reduction_axes.size());
    for (uint64_t axis : built_reduction->key.reduction_axes) {
        THOR_THROW_IF_FALSE(axis <= UINT32_MAX);
        axes.push_back(static_cast<uint32_t>(axis));
    }

    ArgReductionOutputOptions outputs;
    outputs.produce_value = false;
    outputs.produce_index = true;
    outputs.index_output_dtype = output.getDataType();
    cub_arg_reduction = ArgReducer(built_reduction->arg_op.value(), std::move(axes), outputs)
                            .stamp(input, std::nullopt, output, stream);
    THOR_THROW_IF_FALSE(cub_arg_reduction->getGeometry().path == built_reduction->geometry->path);
}

void StampedArgMinMax::run() { runOn(stream); }

void StampedArgMinMax::runOn(Stream& run_stream) const {
    THOR_THROW_IF_FALSE(cub_arg_reduction != nullptr);
    cub_arg_reduction->runOn(run_stream);
}

StampedReduceMinMaxBackward::StampedReduceMinMaxBackward(std::shared_ptr<BuiltReduction> built,
                                                         const StridedSpan& input,
                                                         const Tensor& grad_output,
                                                         const Tensor& output,
                                                         const Tensor& indices,
                                                         const Stream& stream)
    : built_reduction(std::move(built)),
      input(input),
      grad_output(grad_output),
      output(output),
      indices(indices),
      stream(stream) {
    if (built_reduction->key.result_kind != ReductionResultKind::Indices || !built_reduction->arg_op.has_value()
        || !built_reduction->geometry.has_value()) {
        throw std::runtime_error("StampedReduceMinMaxBackward requires an index-producing reduction plan.");
    }
    if (indices.getDataType() != DataType::UINT32) {
        throw std::runtime_error("StampedReduceMinMaxBackward requires UINT32 local winner indices.");
    }

    std::vector<uint32_t> axes;
    axes.reserve(built_reduction->key.reduction_axes.size());
    for (uint64_t axis : built_reduction->key.reduction_axes) {
        THOR_THROW_IF_FALSE(axis <= UINT32_MAX);
        axes.push_back(static_cast<uint32_t>(axis));
    }

    ArgReductionOutputOptions outputs;
    outputs.produce_value = false;
    outputs.produce_index = true;
    outputs.index_output_dtype = DataType::UINT32;
    cub_arg_reduction = ArgReducer(built_reduction->arg_op.value(), std::move(axes), outputs)
                            .stamp(input, std::nullopt, indices, stream);
    THOR_THROW_IF_FALSE(cub_arg_reduction->getGeometry().path == built_reduction->geometry->path);
    scatter_plan = prepareReduceMinMaxBackwardScatter(input.getDimensions(),
                                                       built_reduction->key.reduction_axes,
                                                       built_reduction->key.squeeze_axes,
                                                       input.getPlacement(),
                                                       stream);
    THOR_THROW_IF_FALSE(scatter_plan.input_numel == output.getTotalNumElements());
    THOR_THROW_IF_FALSE(scatter_plan.output_numel == indices.getTotalNumElements());
    fused_gradient = reduceMinMaxBackwardCanFuse(scatter_plan, output.getMemPtr());
}

bool StampedReduceMinMaxBackward::tryLinkForwardWinnersFrom(const std::shared_ptr<StampedReduction>& forward) {
    if (segment_offsets.has_value() || built_reduction == nullptr || forward == nullptr) {
        return false;
    }
    if (linked_forward_winners) {
        return false;
    }
    if (!forward->canProvideWinnerIndicesFor(built_reduction->arg_op.value(), input, built_reduction->key.reduction_axes)) {
        return false;
    }
    Tensor forward_indices = forward->retainWinnerIndicesForBackward();
    if (forward_indices.getDataType() != DataType::UINT32 || forward_indices.getPlacement() != input.getPlacement() ||
        forward_indices.getTotalNumElements() != scatter_plan.output_numel) {
        throw std::runtime_error("Min/max forward reduction did not keep UINT32 winner indices of its output's size.");
    }
    indices = forward_indices;
    cub_arg_reduction.reset();
    linked_forward_winners = true;
    return true;
}

StampedReduceMinMaxBackward::StampedReduceMinMaxBackward(ArgReductionOp segmented_op,
                                                         const Tensor& input,
                                                         const Tensor& grad_output,
                                                         const Tensor& output,
                                                         const Tensor& indices,
                                                         const Tensor& segment_offsets,
                                                         const Stream& stream)
    : built_reduction(nullptr),
      input(input),
      grad_output(grad_output),
      output(output),
      indices(indices),
      segment_offsets(segment_offsets),
      stream(stream) {
    if (input.getPlacement() != grad_output.getPlacement() || input.getPlacement() != output.getPlacement() ||
        input.getPlacement() != segment_offsets.getPlacement()) {
        throw std::runtime_error("Segmented reduce-min/max backward tensors must share one GPU placement.");
    }
    if (input.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU ||
        input.getPlacement().getDeviceNum() != stream.getGpuNum()) {
        throw std::runtime_error("Segmented reduce-min/max backward must be stamped on the input tensor's GPU.");
    }
    if (grad_output.getDataType() != output.getDataType()) {
        throw std::runtime_error("Segmented reduce-min/max backward output dtype must match upstream gradient dtype.");
    }
    if (input.getDimensions().empty() || grad_output.getDimensions().empty() || segment_offsets.getDimensions().size() != 1) {
        throw std::runtime_error(
            "Segmented reduce-min/max backward requires input [N,D...], grad [B,D...], and rank-1 offsets tensors.");
    }
    const uint64_t batch_size = segment_offsets.getDimensions()[0] - 1;
    if (batch_size == 0 || input.getDimensions()[0] == 0 || grad_output.getDimensions()[0] != batch_size) {
        throw std::runtime_error("Segmented reduce-min/max backward received inconsistent batch dimensions.");
    }
    if (output.getDimensions() != input.getDimensions()) {
        throw std::runtime_error("Segmented reduce-min/max backward output dimensions must match packed input dimensions.");
    }
    if (input.getTotalNumElements() % input.getDimensions()[0] != 0 ||
        grad_output.getTotalNumElements() % batch_size != 0) {
        throw std::runtime_error("Segmented reduce-min/max backward tensor extents are not divisible by their leading dimensions.");
    }
    segmented_elements_per_value = input.getTotalNumElements() / input.getDimensions()[0];
    if (segmented_elements_per_value == 0 || grad_output.getTotalNumElements() / batch_size != segmented_elements_per_value) {
        throw std::runtime_error("Segmented reduce-min/max backward input and upstream gradient trailing extents must match.");
    }
    if (!indices.isInitialized()
        || (indices.getDataType() != DataType::UINT32 && indices.getDataType() != DataType::UINT64)
        || indices.getPlacement() != input.getPlacement()
        || indices.getDimensions() != grad_output.getDimensions()) {
        throw std::runtime_error(
            "Segmented reduce-min/max backward requires UINT32/UINT64 winner indices shaped like the upstream gradient.");
    }
    cub_segmented_arg_reduction = SegmentedArgReducer(segmented_op, indices.getDataType())
                                      .stampRuntimeOffsets(input, indices, segment_offsets, stream);
    segmented_arg_op = segmented_op;
    fused_gradient = segmentedReduceMinMaxBackwardCanFuse(output.getMemPtr(), output.getDataType());
}

bool StampedReduceMinMaxBackward::tryLinkForwardWinnersFrom(const std::shared_ptr<StampedSegmentedReduction>& forward) {
    if (!segment_offsets.has_value() || !segmented_arg_op.has_value() || forward == nullptr || linked_forward_winners) {
        return false;
    }
    if (!input.isWholeTensor() ||
        !forward->canProvideWinnerIndicesFor(segmented_arg_op.value(), input.getSourceTensor(), segment_offsets.value(),
                                             indices.getDataType())) {
        return false;
    }
    Tensor forward_indices = forward->retainWinnerIndicesForBackward(indices.getDataType());
    if (forward_indices.getDataType() != indices.getDataType() || forward_indices.getPlacement() != input.getPlacement() ||
        forward_indices.getTotalNumElements() != indices.getTotalNumElements()) {
        throw std::runtime_error("Segment min/max forward reduction did not keep winner indices shaped like the upstream gradient.");
    }
    indices = forward_indices;
    cub_segmented_arg_reduction.reset();
    linked_forward_winners = true;
    return true;
}

std::optional<uint64_t> StampedReduceMinMaxBackward::runtimeLogicalFlopCount(uint64_t valid_example_count) const {
    if (!segment_offsets.has_value() || input.getDimensions().empty()) {
        return std::nullopt;
    }
    const std::vector<uint64_t> offset_dims = segment_offsets->getDimensions();
    if (offset_dims.size() != 1 || offset_dims[0] < 2) {
        return std::nullopt;
    }
    const uint64_t batch_size = offset_dims[0] - 1;
    const uint64_t max_active_values = input.getDimensions()[0];
    const std::optional<uint64_t> active_values = runtimeRaggedActiveValueCount(
        segment_offsets.value(), batch_size, max_active_values, valid_example_count);
    if (!active_values.has_value()) {
        return std::nullopt;
    }
    uint64_t flops = raggedFlopCheckedMul(active_values.value(),
                                          segmented_elements_per_value,
                                          "StampedReduceMinMaxBackward");
    return raggedFlopCheckedMul(flops, 2, "StampedReduceMinMaxBackward");
}

std::optional<uint64_t> StampedReduceMinMaxBackward::runtimeLogicalByteCount(uint64_t valid_example_count) const noexcept {
    try {
        if (!segment_offsets.has_value() || input.getDimensions().empty()) {
            return std::nullopt;
        }
        const std::vector<uint64_t> offset_dims = segment_offsets->getDimensions();
        if (offset_dims.size() != 1 || offset_dims[0] < 2) {
            return std::nullopt;
        }
        const uint64_t batch_size = offset_dims[0] - 1;
        const uint64_t max_active_values = input.getDimensions()[0];
        const std::optional<uint64_t> active_values = runtimeRaggedActiveValueCount(
            segment_offsets.value(), batch_size, max_active_values, valid_example_count);
        if (!active_values.has_value()) {
            return std::nullopt;
        }
        const uint64_t active_elements = raggedFlopCheckedMul(
            active_values.value(), segmented_elements_per_value, "StampedReduceMinMaxBackward::runtimeLogicalByteCount");
        if (active_elements == 0) {
            return 0;
        }
        // The segmented variant's input is a whole dense tensor.
        uint64_t bytes = logicalTensorBytesForActiveElements(
            active_elements, input.getSourceTensor(), "StampedReduceMinMaxBackward::runtimeLogicalByteCount input");
        // The upstream gradient is per valid segment, while input/output are per
        // active packed value. Offsets and internally retained winner indices
        // are structural/implementation metadata and are not logical bytes.
        const uint64_t valid_rows = valid_example_count == 0 ? batch_size : valid_example_count;
        if (valid_rows > batch_size || grad_output.getTotalNumElements() % batch_size != 0) {
            return std::nullopt;
        }
        const uint64_t grad_elements_per_row = grad_output.getTotalNumElements() / batch_size;
        const uint64_t active_grad_elements = raggedFlopCheckedMul(
            valid_rows, grad_elements_per_row, "StampedReduceMinMaxBackward::runtimeLogicalByteCount grad elements");
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForActiveElements(
                active_grad_elements, grad_output, "StampedReduceMinMaxBackward::runtimeLogicalByteCount grad"),
            "StampedReduceMinMaxBackward::runtimeLogicalByteCount grad");
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForActiveElements(
                active_elements, output, "StampedReduceMinMaxBackward::runtimeLogicalByteCount output"),
            "StampedReduceMinMaxBackward::runtimeLogicalByteCount output");
        return bytes;
    } catch (...) {
        return std::nullopt;
    }
}

void StampedReduceMinMaxBackward::run() { runOn(stream); }

namespace {

std::string axesText(const BuiltReduction& reduction) {
    std::string text;
    for (const uint64_t axis : reduction.key.reduction_axes) text += " " + std::to_string(axis);
    return text;
}

}  // namespace

StageIoDiagnostic StampedArgMinMax::ioDiagnostic() const {
    StageIoDiagnostic diagnostic;
    diagnostic.detail = std::string(built_reduction->arg_op == ArgReductionOp::ArgMin ? "argmin" : "argmax") + ", axes" + axesText(*built_reduction);
    diagnostic.reads.push_back(detail::stageTensorDiagnostic("input", input));
    diagnostic.writes.push_back(detail::stageTensorDiagnostic("output", output));
    return diagnostic;
}

// The winners are read either way: the forward's once linked, else what this stage has just written.
StageIoDiagnostic StampedReduceMinMaxBackward::ioDiagnostic() const {
    StageIoDiagnostic diagnostic;
    diagnostic.detail = built_reduction != nullptr ? "axes" + axesText(*built_reduction) : std::string("segments");
    if (linked_forward_winners) {
        diagnostic.reads.push_back(detail::stageTensorDiagnostic("winners", indices));
    } else {
        diagnostic.reads.push_back(detail::stageTensorDiagnostic("input", input));
        diagnostic.writes.push_back(detail::stageTensorDiagnostic("winners", indices));
    }
    diagnostic.reads.push_back(detail::stageTensorDiagnostic("dOutput", grad_output));
    detail::addStageTensor(diagnostic.reads, "offsets", segment_offsets);
    diagnostic.writes.push_back(detail::stageTensorDiagnostic("dInput", output));
    return diagnostic;
}

void StampedReduceMinMaxBackward::runOn(Stream& run_stream) const {
    if (segment_offsets.has_value()) {
        // Linked, the forward reduction has already written this batch's winners.
        THOR_THROW_IF_FALSE(linked_forward_winners != (cub_segmented_arg_reduction != nullptr));
        if (cub_segmented_arg_reduction != nullptr) {
            cub_segmented_arg_reduction->runOn(run_stream);
        }

        const Tensor& offsets = segment_offsets.value();
        const uint64_t num_segments = offsets.getDimensions()[0] - 1;
        if (fused_gradient) {
            launchSegmentedReduceMinMaxBackwardFused(grad_output.getMemPtr(),
                                                     indices.getMemPtr(),
                                                     indices.getDataType(),
                                                     offsets.getMemPtr(),
                                                     offsets.getDataType(),
                                                     num_segments,
                                                     output.getMemPtr(),
                                                     output.getDimensions()[0],
                                                     segmented_elements_per_value,
                                                     output.getDataType(),
                                                     run_stream.getStream());
            return;
        }
        launchSegmentedReduceMinMaxBackwardActivePrefixZero(offsets.getMemPtr(),
                                                            offsets.getDataType(),
                                                            num_segments,
                                                            output.getMemPtr(),
                                                            output.getTotalNumElements(),
                                                            segmented_elements_per_value,
                                                            output.getDataType(),
                                                            run_stream.getStream());
        launchSegmentedReduceMinMaxBackwardScatter(grad_output.getMemPtr(),
                                                   indices.getMemPtr(),
                                                   indices.getDataType(),
                                                   output.getMemPtr(),
                                                   grad_output.getTotalNumElements(),
                                                   output.getTotalNumElements(),
                                                   grad_output.getDataType(),
                                                   output.getDataType(),
                                                   run_stream.getStream());
        return;
    }

    // Linked, the forward reduction has already written this batch's winners.
    THOR_THROW_IF_FALSE(linked_forward_winners != (cub_arg_reduction != nullptr));
    if (cub_arg_reduction != nullptr) {
        cub_arg_reduction->runOn(run_stream);
    }
    if (fused_gradient) {
        launchReduceMinMaxBackwardFused(grad_output.getMemPtr(),
                                        static_cast<const uint32_t*>(indices.getMemPtr()),
                                        (void*)output.getMemPtr(),
                                        scatter_plan,
                                        grad_output.getDataType(),
                                        output.getDataType(),
                                        run_stream.getStream());
        return;
    }
    // Reduced axes in more than one run (or a gradient off the 16-byte boundary): zero, then scatter.
    output.memsetAsync(run_stream, 0);

    launchReduceMinMaxBackwardScatter(grad_output.getMemPtr(),
                                      static_cast<const uint32_t*>(indices.getMemPtr()),
                                      (void*)output.getMemPtr(),
                                      scatter_plan,
                                      grad_output.getDataType(),
                                      output.getDataType(),
                                      run_stream.getStream());
}

// static unordered_map<ReductionCacheKey, shared_ptr<BuiltReduction>> builtReductionCache;
static LruCacheThreadSafe<ReductionCacheKey, shared_ptr<BuiltReduction>> builtReductionCache(10'000);

static shared_ptr<BuiltReduction> cacheLookup(const ReductionCacheKey& key) {
    optional<shared_ptr<BuiltReduction>> hit = builtReductionCache.get(key);
    if (hit.has_value()) {
        return hit.value();
    }
    return nullptr;
}

static ReductionOp toCubReductionOp(ExprOp op) {
    switch (op) {
        case ExprOp::REDUCE_SUM:
            return ReductionOp::Sum;
        case ExprOp::REDUCE_PROD:
            return ReductionOp::Product;
        case ExprOp::REDUCE_MIN:
            return ReductionOp::Min;
        case ExprOp::REDUCE_MAX:
            return ReductionOp::Max;
        case ExprOp::REDUCE_AVG:
            return ReductionOp::Mean;
        case ExprOp::REDUCE_NORM1:
            return ReductionOp::L1Norm;
        case ExprOp::REDUCE_NORM2:
            return ReductionOp::L2Norm;
        case ExprOp::REDUCE_SUM_SQUARES:
            return ReductionOp::SumSquares;
        default:
            throw std::runtime_error("ExprOp is not a supported CUB value reduction op.");
    }
}

static ArgReductionOp toCubArgReductionOp(ExprOp op) {
    switch (op) {
        case ExprOp::REDUCE_MIN:
        case ExprOp::REDUCE_ARGMIN:
        case ExprOp::REDUCE_MIN_BACKWARD:
            return ArgReductionOp::ArgMin;
        case ExprOp::REDUCE_MAX:
        case ExprOp::REDUCE_ARGMAX:
        case ExprOp::REDUCE_MAX_BACKWARD:
            return ArgReductionOp::ArgMax;
        default:
            throw std::runtime_error("ExprOp is not a supported arg reduction op.");
    }
}

static std::vector<uint32_t> narrowReductionAxes(const std::vector<uint64_t>& axes) {
    std::vector<uint32_t> narrowed;
    narrowed.reserve(axes.size());
    for (uint64_t axis : axes) {
        if (axis > UINT32_MAX) {
            throw std::runtime_error("Reduction axis exceeds UINT32_MAX.");
        }
        narrowed.push_back(static_cast<uint32_t>(axis));
    }
    return narrowed;
}

std::vector<uint64_t> StampedEquation::computeReductionOutputDims(const std::vector<uint64_t>& input_dims,
                                                                  const std::vector<uint64_t>& reduction_axes,
                                                                  const std::vector<uint64_t>& squeeze_axes) {
    std::vector<uint64_t> output_dims = input_dims;

    for (uint64_t axis : reduction_axes) {
        if (axis >= output_dims.size())
            throw std::runtime_error("Reduction axis out of range.");
        output_dims[axis] = 1;
    }

    if (squeeze_axes.empty()) {
        return output_dims;
    }

    std::vector<uint64_t> squeezed;
    squeezed.reserve(output_dims.size());

    if (squeeze_axes.size() == 1 && squeeze_axes[0] == UINT64_MAX) {
        for (uint64_t d : output_dims) {
            if (d != 1)
                squeezed.push_back(d);
        }
    } else {
        uint64_t nextDimToSqueeze = squeeze_axes[0];
        uint64_t nextIndexInSqueezedDims = 1;

        for (uint64_t i = 0; i < output_dims.size(); ++i) {
            if (i == nextDimToSqueeze) {
                if (output_dims[i] != 1) {
                    throw runtime_error("Trying to squeeze axis " + to_string(nextDimToSqueeze) + " but it has size " +
                                        to_string(output_dims[i]) + ", can only squeeze dimensions of size 1.");
                }

                if (nextIndexInSqueezedDims < squeeze_axes.size()) {
                    nextDimToSqueeze = squeeze_axes[nextIndexInSqueezedDims];
                    nextIndexInSqueezedDims += 1;
                } else {
                    nextDimToSqueeze = UINT64_MAX;
                }
            } else {
                squeezed.push_back(output_dims[i]);
            }
        }

        if (nextIndexInSqueezedDims != squeeze_axes.size()) {
            throw runtime_error("Axis " + to_string(nextDimToSqueeze) + " was passed as a dimension to squeeze, but tensor has only " +
                                to_string(output_dims.size()) + " dimensions.");
        }
    }

    if (squeezed.empty())
        squeezed.push_back(1);

    return squeezed;
}

std::shared_ptr<BuiltReduction> StampedEquation::buildReduction(const std::shared_ptr<CompiledReduction>& compiled_reduction,
                                                                const StridedSpan& input,
                                                                int device_num) {
    return buildReduction(compiled_reduction->op,
                          compiled_reduction->reduction_axes,
                          compiled_reduction->squeeze_axes,
                          compiled_reduction->input_dtype,
                          compiled_reduction->output_dtype,
                          compiled_reduction->compute_dtype,
                          ReductionResultKind::Value,
                          input,
                          device_num);
}

std::shared_ptr<BuiltReduction> StampedEquation::buildReduction(ExprOp op,
                                                                const std::vector<uint64_t>& reduction_axes,
                                                                const std::vector<uint64_t>& squeeze_axes,
                                                                DataType input_dtype,
                                                                DataType output_dtype,
                                                                DataType compute_dtype,
                                                                ReductionResultKind result_kind,
                                                                const StridedSpan& input,
                                                                int device_num) {
    if (result_kind == ReductionResultKind::Value && !isSupportedFusionFloatingType(output_dtype)) {
        throw std::runtime_error("Thor reduction stage requested unsupported floating-point output dtype.");
    }
    if (compute_dtype != DataType::FP32) {
        throw std::runtime_error("Thor reduction stages require FP32 compute.");
    }

    const std::vector<uint64_t> input_dims = input.getDimensions();

    ReductionCacheKey key(op,
                          input_dims,
                          input.getStridesElements(),
                          reduction_axes,
                          squeeze_axes,
                          input_dtype,
                          output_dtype,
                          compute_dtype,
                          result_kind,
                          device_num);

    std::shared_ptr<BuiltReduction> hit = cacheLookup(key);
    if (hit)
        return hit;

    auto built = std::make_shared<BuiltReduction>(key);
    if (input.getDataType() != built->key.input_dtype) {
        throw std::runtime_error("Reduction input tensor dtype does not match the compiled input dtype.");
    }

    const std::vector<uint32_t> axes = narrowReductionAxes(built->key.reduction_axes);

    switch (built->key.result_kind) {
        case ReductionResultKind::Value:
            if (!isValueReductionOp(built->key.op)) {
                throw std::runtime_error("Value-reduction planning received a non-value reduction op.");
            }
            built->value_op = toCubReductionOp(built->key.op);
            // A pitched view the reducer reads in place is accepted (Reducer::pitchedCompleteLaunch).
            built->geometry =
                Reducer::analyzeValueSpanGeometry(built->value_op.value(), input, axes, built->key.output_dtype);
            break;
        case ReductionResultKind::Indices:
            built->arg_op = toCubArgReductionOp(built->key.op);
            built->geometry = Reducer::analyzeGeometry(input_dims, input.getStridesElements(), axes);
            break;
    }

    builtReductionCache.put(key, built);
    return built;
}

static uint64_t computeReductionStageFlops(const CompiledReduction& reduction, const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    if (stage_input_dims.empty()) {
        throw std::runtime_error("Reduction stage missing input dims while computing FLOPs.");
    }

    const std::vector<uint64_t> axes = resolveReductionAxesForInputRank(reduction.reduction_axes, stage_input_dims[0].size());
    const std::vector<uint64_t> out_dims = StampedEquation::computeReductionOutputDims(stage_input_dims[0], axes, reduction.squeeze_axes);

    return reductionSemanticFlops(reduction.op, numelFromDims(out_dims), reductionExtent(stage_input_dims[0], axes));
}

static uint64_t computeArgMinMaxStageFlops(const CompiledArgMinMax& argminmax, const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    if (stage_input_dims.empty()) {
        throw std::runtime_error("ArgMinMax stage missing input dims while computing FLOPs.");
    }

    const std::vector<uint64_t> axes = resolveReductionAxesForInputRank(argminmax.reduction_axes, stage_input_dims[0].size());
    const std::vector<uint64_t> out_dims = StampedEquation::computeReductionOutputDims(stage_input_dims[0], axes, argminmax.squeeze_axes);

    return reductionSemanticFlops(argminmax.op, numelFromDims(out_dims), reductionExtent(stage_input_dims[0], axes));
}

static uint64_t computeReduceMinMaxBackwardStageFlops(const CompiledReduceMinMaxBackward& backward,
                                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    (void)backward;
    if (stage_input_dims.size() < 2) {
        throw std::runtime_error("ReduceMinMaxBackward stage missing input dims while computing FLOPs.");
    }

    // Min/max backward first finds one deterministic winner per logical reduction and then routes the
    // upstream gradient to that winner. Treat the arg-reduction comparison plus gradient routing as
    // approximately two operations per packed input element for the existing FLOP accounting model.
    return checkedMulU64(numelFromDims(stage_input_dims[0]), 2, "computeReduceMinMaxBackwardStageFlops");
}

DataType CompiledReduction::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    (void)stage;
    (void)output_idx;
    return output_dtype;
}

DataType CompiledArgMinMax::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    (void)stage;
    (void)output_idx;
    return output_dtype;
}

DataType CompiledReduceMinMaxBackward::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    (void)stage;
    (void)output_idx;
    return output_dtype;
}

uint64_t CompiledReduction::stageFlops(const CompiledExecutionStage& stage,
                                       const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    return computeReductionStageFlops(*this, stage_input_dims);
}

// The input of a value reduction that the reducer runs on the span, alone or as the first of two parts
// (reductionReadsSpanInPlace, FusedEquation.cpp).
bool CompiledReduction::stageInputTakesStridedSpan(const CompiledExecutionStage& stage,
                                                   size_t input_idx,
                                                   const StridedSpan& span) const {
    return input_idx == 0 && reductionReadsSpanInPlace(stage, span);
}

uint64_t CompiledArgMinMax::stageFlops(const CompiledExecutionStage& stage,
                                       const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    return computeArgMinMaxStageFlops(*this, stage_input_dims);
}

// An arg-reduction reads dense input, which may start partway into its storage.
bool CompiledArgMinMax::stageInputTakesStridedSpan(const CompiledExecutionStage& stage,
                                                   size_t input_idx,
                                                   const StridedSpan& span) const {
    (void)stage;
    return input_idx == 0 && span.isDenseContiguous();
}

uint64_t CompiledReduceMinMaxBackward::stageFlops(const CompiledExecutionStage& stage,
                                                  const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    return computeReduceMinMaxBackwardStageFlops(*this, stage_input_dims);
}

// A dense reduce-min/max backward reads dense input, which may start partway into its storage.
bool CompiledReduceMinMaxBackward::stageInputTakesStridedSpan(const CompiledExecutionStage& stage,
                                                              size_t input_idx,
                                                              const StridedSpan& span) const {
    // [input, grad_output]; a third (offsets) input makes it segmented, which reads a dense tensor.
    return input_idx == 0 && stage.input_value_ids.size() == 2 && span.isDenseContiguous();
}

std::vector<uint64_t> CompiledReduction::stageOutputDims(const CompiledExecutionStage& stage,
                                                         size_t output_idx,
                                                         const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    (void)output_idx;
    if (stage_input_dims.empty()) {
        throw std::runtime_error("resolveOutputDimsForStageOutput reduction stage expected at least one input shape.");
    }

    const auto resolved_reduction_axes = resolveReductionAxesForInputRank(reduction_axes, stage_input_dims[0].size());

    return StampedEquation::computeReductionOutputDims(stage_input_dims[0], resolved_reduction_axes, squeeze_axes);
}

std::vector<uint64_t> CompiledArgMinMax::stageOutputDims(const CompiledExecutionStage& stage,
                                                         size_t output_idx,
                                                         const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    (void)output_idx;
    if (stage_input_dims.empty()) {
        throw std::runtime_error("resolveOutputDimsForStageOutput argmin/argmax stage expected at least one input shape.");
    }

    const auto resolved_reduction_axes = resolveReductionAxesForInputRank(reduction_axes, stage_input_dims[0].size());

    return StampedEquation::computeReductionOutputDims(stage_input_dims[0], resolved_reduction_axes, squeeze_axes);
}

std::vector<uint64_t> CompiledReduceMinMaxBackward::stageOutputDims(const CompiledExecutionStage& stage,
                                                                    size_t output_idx,
                                                                    const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    (void)output_idx;
    if (stage_input_dims.empty()) {
        throw std::runtime_error(
            "resolveOutputDimsForStageOutput reduce-min/max-backward stage expected at least one input shape.");
    }
    return stage_input_dims[0];
}

void CompiledReduction::checkStageArity(const CompiledExecutionStage& stage) const {
    if (stage.input_value_ids.size() != 1 || stage.outputs.size() != 1) {
        throw std::runtime_error("Reduction stage expected exactly one input and one output.");
    }
}

void CompiledArgMinMax::checkStageArity(const CompiledExecutionStage& stage) const {
    if (stage.input_value_ids.size() != 1 || stage.outputs.size() != 1) {
        throw std::runtime_error("Arg-min/max stage expected exactly one input and one output.");
    }
}

void CompiledReduceMinMaxBackward::checkStageArity(const CompiledExecutionStage& stage) const {
    const size_t expected_inputs = segmented_by_offsets ? 3 : 2;
    if (stage.input_value_ids.size() != expected_inputs || stage.outputs.size() != 1) {
        throw std::runtime_error("Reduce-min/max-backward stage expected input/grad[/offsets] and one output.");
    }
}

std::shared_ptr<StampedReduction> FusedEquation::stampReduction(const std::shared_ptr<CompiledReduction>& compiledReduction,
                                                                const StridedSpan& input,
                                                                const Stream& stream,
                                                                const std::vector<uint64_t>& requested_output_shape) const {
    return stampReduction(compiledReduction, input, std::nullopt, stream, requested_output_shape);
}

std::shared_ptr<StampedReduction> FusedEquation::stampReduction(const std::shared_ptr<CompiledReduction>& compiledReduction,
                                                                const StridedSpan& input,
                                                                const std::optional<Tensor>& preallocatedOutput,
                                                                const Stream& stream,
                                                                const std::vector<uint64_t>& requested_output_shape) const {
    if (!compiledReduction)
        throw std::runtime_error("Tried to stamp reduction on a non-reduction FusedEquation.");

    if (input.getDataType() != compiledReduction->input_dtype) {
        throw std::runtime_error("Runtime reduction input dtype does not match the compiled reduction input dtype.");
    }
    std::shared_ptr<BuiltReduction> built = StampedEquation::buildReduction(compiledReduction, input, stream.getGpuNum());
    if (built->key.result_kind != ReductionResultKind::Value) {
        throw std::runtime_error("Dense value reduction produced an unexpected reduction result kind.");
    }

    std::vector<uint64_t> resolved_output_dimensions =
        StampedEquation::computeReductionOutputDims(input.getDimensions(), built->key.reduction_axes, built->key.squeeze_axes);

    std::vector<uint64_t> output_dimensions = resolved_output_dimensions;
    if (!requested_output_shape.empty()) {
        verifyRequestedOutputLayout(requested_output_shape, resolved_output_dimensions);
        output_dimensions = requested_output_shape;
    }

    Tensor output;
    if (preallocatedOutput.has_value()) {
        output = preallocatedOutput.value();

        if (output.getPlacement() != input.getPlacement()) {
            throw std::runtime_error("Preallocated reduction output tensor placement does not match the reduction input placement.");
        }

        if (output.getDescriptor().getDataType() != compiledReduction->output_dtype) {
            throw std::runtime_error("Preallocated reduction output tensor dtype does not match the compiled reduction output dtype.");
        }

        verifyRequestedOutputLayout(output.getDimensions(), resolved_output_dimensions);

        if (!requested_output_shape.empty() && output.getDimensions() != output_dimensions) {
            throw std::runtime_error("Preallocated reduction output tensor shape does not match the requested output shape.");
        }
    } else {
        TensorDescriptor outputDescriptor(compiledReduction->output_dtype, output_dimensions);
        output = Tensor(input.getPlacement(), outputDescriptor);
    }

    return make_shared<StampedReduction>(std::move(built), input, output, stream);
}

std::shared_ptr<StampedArgMinMax> FusedEquation::stampArgMinMax(const std::shared_ptr<CompiledArgMinMax>& compiledStage,
                                                                const StridedSpan& input,
                                                                const Stream& stream,
                                                                const std::vector<uint64_t>& requested_output_shape) const {
    return stampArgMinMax(compiledStage, input, std::nullopt, stream, requested_output_shape);
}

std::shared_ptr<StampedArgMinMax> FusedEquation::stampArgMinMax(const std::shared_ptr<CompiledArgMinMax>& compiledStage,
                                                                const StridedSpan& input,
                                                                const std::optional<Tensor>& preallocatedOutput,
                                                                const Stream& stream,
                                                                const std::vector<uint64_t>& requested_output_shape) const {
    if (!compiledStage) {
        throw std::runtime_error("stampArgMinMax requires non-null compiled stage.");
    }
    if (input.getDataType() != compiledStage->input_dtype) {
        throw std::runtime_error("Runtime argmin/argmax input dtype does not match the compiled reduction input dtype.");
    }
    std::shared_ptr<BuiltReduction> built = StampedEquation::buildReduction(compiledStage->op,
                                                                            compiledStage->reduction_axes,
                                                                            compiledStage->squeeze_axes,
                                                                            compiledStage->input_dtype,
                                                                            DataType::FP32,
                                                                            compiledStage->compute_dtype,
                                                                            ReductionResultKind::Indices,
                                                                            input,
                                                                            stream.getGpuNum());
    if (built->key.result_kind != ReductionResultKind::Indices) {
        throw std::runtime_error("Dense argmin/argmax produced an unexpected reduction result kind.");
    }

    std::vector<uint64_t> resolved_output_dimensions =
        StampedEquation::computeReductionOutputDims(input.getDimensions(), built->key.reduction_axes, built->key.squeeze_axes);
    std::vector<uint64_t> output_dimensions = resolved_output_dimensions;
    if (!requested_output_shape.empty()) {
        verifyRequestedOutputLayout(requested_output_shape, resolved_output_dimensions);
        output_dimensions = requested_output_shape;
    }

    Tensor output;
    if (preallocatedOutput.has_value()) {
        output = preallocatedOutput.value();

        if (output.getPlacement() != input.getPlacement()) {
            throw std::runtime_error(
                "Preallocated argmin/argmax output tensor placement does not match the argmin/argmax input placement.");
        }

        if (output.getDescriptor().getDataType() != compiledStage->output_dtype) {
            throw std::runtime_error(
                "Preallocated argmin/argmax output tensor dtype does not match the compiled argmin/argmax output dtype.");
        }

        verifyRequestedOutputLayout(output.getDimensions(), resolved_output_dimensions);

        if (!requested_output_shape.empty() && output.getDimensions() != output_dimensions) {
            throw std::runtime_error("Preallocated argmin/argmax output tensor shape does not match the requested output shape.");
        }
    } else {
        TensorDescriptor outputDescriptor(compiledStage->output_dtype, output_dimensions);
        output = Tensor(input.getPlacement(), outputDescriptor);
    }

    return make_shared<StampedArgMinMax>(std::move(built), input, output, stream);
}

std::shared_ptr<StampedReduceMinMaxBackward> FusedEquation::stampReduceMinMaxBackward(
    const std::shared_ptr<CompiledReduceMinMaxBackward>& compiledStage, const StridedSpan& input, Tensor& grad_output, const Stream& stream) const {
    return stampReduceMinMaxBackward(compiledStage, input, grad_output, std::nullopt, std::nullopt, stream);
}

std::shared_ptr<StampedReduceMinMaxBackward> FusedEquation::stampReduceMinMaxBackward(
    const std::shared_ptr<CompiledReduceMinMaxBackward>& compiledStage,
    const StridedSpan& input,
    Tensor& grad_output,
    const std::optional<Tensor>& preallocatedOutput,
    const Stream& stream) const {
    return stampReduceMinMaxBackward(compiledStage, input, grad_output, std::nullopt, preallocatedOutput, stream);
}

std::shared_ptr<StampedReduceMinMaxBackward> FusedEquation::stampReduceMinMaxBackward(
    const std::shared_ptr<CompiledReduceMinMaxBackward>& compiledStage,
    const StridedSpan& input,
    Tensor& grad_output,
    const std::optional<Tensor>& offsets,
    const std::optional<Tensor>& preallocatedOutput,
    const Stream& stream) const {
    if (!compiledStage) {
        throw std::runtime_error("stampReduceMinMaxBackward requires non-null compiled stage.");
    }

    if (input.getDataType() != compiledStage->input_dtype) {
        throw std::runtime_error("Runtime reduce-min/max-backward input dtype does not match the compiled reduction input dtype.");
    }
    if (grad_output.getDataType() != compiledStage->grad_output_dtype) {
        throw std::runtime_error("Grad-output dtype does not match compiled reduce-min/max-backward grad-output dtype.");
    }

    Tensor output;
    if (preallocatedOutput.has_value()) {
        output = preallocatedOutput.value();
        if (output.getPlacement() != input.getPlacement()) {
            throw std::runtime_error("Preallocated reduce-min/max-backward output tensor placement does not match the input placement.");
        }
        if (output.getDescriptor().getDataType() != compiledStage->output_dtype) {
            throw std::runtime_error("Preallocated reduce-min/max-backward output tensor dtype does not match the compiled output dtype.");
        }
        if (output.getDimensions() != input.getDimensions()) {
            throw std::runtime_error("Preallocated reduce-min/max-backward output tensor dimensions do not match the input dimensions.");
        }
    } else {
        output = Tensor(input.getPlacement(), TensorDescriptor(compiledStage->output_dtype, input.getDimensions()));
    }

    if (compiledStage->segmented_by_offsets) {
        if (!offsets.has_value() || !compiledStage->offset_dtype.has_value()) {
            throw std::runtime_error("Segmented reduce-min/max backward requires row-partition offsets.");
        }
        if (input.getDimensions().empty() || grad_output.getDimensions().empty() || offsets->getDimensions().size() != 1) {
            throw std::runtime_error(
                "Segmented reduce-min/max backward requires input [N,D...], grad [B,D...], and rank-1 offsets tensors.");
        }
        if (offsets->getDataType() != compiledStage->offset_dtype.value()) {
            throw std::runtime_error("Runtime segmented reduce-min/max-backward offsets dtype does not match compiled dtype.");
        }
        const uint64_t batch_size = offsets->getDimensions()[0] - 1;
        if (batch_size == 0 || input.getDimensions()[0] == 0 || grad_output.getDimensions()[0] != batch_size) {
            throw std::runtime_error("Segmented reduce-min/max backward received inconsistent batch dimensions.");
        }
        if (input.getTotalNumElements() % input.getDimensions()[0] != 0 ||
            grad_output.getTotalNumElements() % batch_size != 0 ||
            input.getTotalNumElements() / input.getDimensions()[0] != grad_output.getTotalNumElements() / batch_size) {
            throw std::runtime_error("Segmented reduce-min/max backward input and upstream gradient trailing extents must match.");
        }
        if (offsets->getPlacement() != input.getPlacement()) {
            throw std::runtime_error("Segmented reduce-min/max-backward offsets placement must match packed input placement.");
        }

        if (!SegmentedArgReducer::isInputDataTypeSupported(compiledStage->input_dtype)) {
            throw std::runtime_error(
                "Segmented reduce-min/max backward input dtype is not supported by the CUB arg-reduction backend.");
        }
        if (!SegmentedArgReducer::isOffsetDataTypeSupported(offsets->getDataType())) {
            throw std::runtime_error(
                "Segmented reduce-min/max backward offsets dtype is not supported by the CUB arg-reduction backend.");
        }
        const DataType winner_index_dtype =
            input.getTotalNumElements() <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())
                ? DataType::UINT32
                : DataType::UINT64;
        Tensor indices(input.getPlacement(), TensorDescriptor(winner_index_dtype, grad_output.getDimensions()));
        const ArgReductionOp arg_op =
            compiledStage->op == ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD ? ArgReductionOp::ArgMin : ArgReductionOp::ArgMax;
        // The segmented scatter reads dense storage: its input is a whole tensor (a span's dense copy).
        if (!input.isWholeTensor()) {
            throw std::invalid_argument("Segmented reduce-min/max backward requires a dense tensor input.");
        }
        return make_shared<StampedReduceMinMaxBackward>(
            arg_op, input.getSourceTensor(), grad_output, output, indices, offsets.value(), stream);
    }

    if (offsets.has_value()) {
        throw std::runtime_error("Dense reduce-min/max backward does not accept row-partition offsets.");
    }

    const std::vector<uint64_t> expected_grad_dims = StampedEquation::computeReductionOutputDims(
        input.getDimensions(), compiledStage->reduction_axes, compiledStage->squeeze_axes);
    if (!outputDimensionsMatchIgnoringSingletons(grad_output.getDimensions(), expected_grad_dims)) {
        throw std::runtime_error("Grad-output tensor dimensions are incompatible with reduce-min/max-backward stage.");
    }

    const ExprOp reduce_op = compiledStage->op == ExprOp::REDUCE_MIN_BACKWARD ? ExprOp::REDUCE_MIN : ExprOp::REDUCE_MAX;
    std::shared_ptr<BuiltReduction> built = StampedEquation::buildReduction(reduce_op,
                                                                            compiledStage->reduction_axes,
                                                                            compiledStage->squeeze_axes,
                                                                            compiledStage->input_dtype,
                                                                            DataType::FP32,
                                                                            compiledStage->compute_dtype,
                                                                            ReductionResultKind::Indices,
                                                                            input,
                                                                            stream.getGpuNum());

    if (built->key.result_kind != ReductionResultKind::Indices) {
        throw std::runtime_error("Dense reduce-min/max backward produced an unexpected reduction result kind.");
    }

    const std::vector<uint64_t> unsqueezed_output_dims =
        StampedEquation::computeReductionOutputDims(input.getDimensions(), built->key.reduction_axes, {});
    Tensor indices(input.getPlacement(), TensorDescriptor(DataType::UINT32, unsqueezed_output_dims));

    return make_shared<StampedReduceMinMaxBackward>(
        std::move(built), input, grad_output, output, indices, stream);
}

void FusedEquation::StampContext::stampReductionStage(const CompiledExecutionStage& stage,
                                                      std::vector<RuntimeInputValue>& stageInputs,
                                                      std::vector<uint32_t>& dependency_stage_indices,
                                                      uint64_t stage_flops,
                                                      uint64_t logical_stage_bytes) {
    if (!stage.reduction) {
        throw std::runtime_error("Reduction stage missing compiled reduction payload.");
    }
    if (stageInputs.size() != 1) {
        throw std::runtime_error("Reduction stage expects exactly one input.");
    }
    const StridedSpan inputSpan = runtimeInputStridedSpan(stageInputs[0]);
    if (stage.outputs.size() != 1) {
        throw std::runtime_error("Reduction stage expects exactly one output.");
    }
    const CompiledStageOutput& stageOutput = stage.outputs[0];

    std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
    auto requested_it = effectiveRequestedOutputShapes.find(stageOutput.name);
    if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
        verifyRequestedOutputLayout(requested_it->second, output_dims);
        output_dims = requested_it->second;
    }

    const std::optional<Tensor> preallocated = preallocatedForStageOutput(stageOutput, output_dims);
    Tensor outputTensor;
    if (preallocated.has_value()) {
        outputTensor = preallocated.value();
    } else {
        TensorDescriptor outputDescriptor(stage.reduction->output_dtype, output_dims);
        outputTensor = Tensor(inputSpan.getPlacement(), outputDescriptor);
    }

    // A rotated view (F / G) in two parts: the reduction of its bytes in physical order into a
    // dense [a, b x p], then the dense copy of that read as the output's [b, a, p]. A sliced
    // pitched view (H) the same way: [O, R, Sr] into [O, Sr], then the copy of its [O, I] columns.
    if (const std::optional<ViewSplit> split =
            outputCopyReductionSplit(*stage.reduction, inputSpan);
        split.has_value()) {
        std::vector<uint64_t> physical_axes(split->dense_axes.begin(), split->dense_axes.end());
        auto physical = std::make_shared<CompiledReduction>(stage.reduction->op,
                                                            physical_axes,
                                                            physical_axes,
                                                            stage.reduction->input_dtype,
                                                            stage.reduction->output_dtype,
                                                            stage.reduction->compute_dtype);
        const std::vector<uint64_t>& physical_output_dims = split->buffer_dimensions;
        Tensor physical_output(inputSpan.getPlacement(),
                               TensorDescriptor(stage.reduction->output_dtype, physical_output_dims));
        std::shared_ptr<StampedReduction> stampedReduction = equation.stampReduction(
            physical, split->reducedInput(inputSpan), physical_output, stream, physical_output_dims);
        const uint32_t reduction_stage_idx = static_cast<uint32_t>(stampedStages.size());
        stampedStages.emplace_back(
            stampedReduction, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);

        Tensor copied_output = outputTensor;
        copied_output.reshape(split->copy_dimensions);
        values[stageOutput.value_id] = outputTensor;
        producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
        stampedStages.emplace_back(
            std::make_shared<StampedDenseCopy>(split->copySource(physical_output), copied_output, stream),
            std::vector<uint32_t>{reduction_stage_idx});
        return;
    }

    std::shared_ptr<StampedReduction> stampedReduction =
        equation.stampReduction(stage.reduction, inputSpan, outputTensor, stream, output_dims);

    values[stageOutput.value_id] = outputTensor;
    producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
    stampedStages.emplace_back(stampedReduction, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

void CompiledReduction::stampStage(StageStampRequest& request) const {
    request.context.stampReductionStage(request.stage,
                                        request.stage_inputs,
                                        request.dependency_stage_indices,
                                        request.stage_flops,
                                        request.logical_stage_bytes);
}

void FusedEquation::StampContext::stampArgMinMaxStage(const CompiledExecutionStage& stage,
                                                      std::vector<RuntimeInputValue>& stageInputs,
                                                      std::vector<uint32_t>& dependency_stage_indices,
                                                      uint64_t stage_flops,
                                                      uint64_t logical_stage_bytes) {
    if (!stage.arg_minmax) {
        throw std::runtime_error("Argmin/argmax stage missing compiled payload.");
    }
    if (stageInputs.size() != 1) {
        throw std::runtime_error("Argmin/argmax stage expects exactly one input.");
    }
    const StridedSpan inputSpan = runtimeInputStridedSpan(stageInputs[0]);
    if (stage.outputs.size() != 1) {
        throw std::runtime_error("Argmin/argmax stage expects exactly one output.");
    }
    const CompiledStageOutput& stageOutput = stage.outputs[0];

    std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
    auto requested_it = effectiveRequestedOutputShapes.find(stageOutput.name);
    if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
        verifyRequestedOutputLayout(requested_it->second, output_dims);
        output_dims = requested_it->second;
    }

    const std::optional<Tensor> preallocated = preallocatedForStageOutput(stageOutput, output_dims);
    Tensor outputTensor;
    if (preallocated.has_value()) {
        outputTensor = preallocated.value();
    } else {
        TensorDescriptor outputDescriptor(stage.arg_minmax->output_dtype, output_dims);
        outputTensor = Tensor(inputSpan.getPlacement(), outputDescriptor);
    }

    std::shared_ptr<StampedArgMinMax> stampedArgMinMax =
        equation.stampArgMinMax(stage.arg_minmax, inputSpan, outputTensor, stream, output_dims);

    values[stageOutput.value_id] = outputTensor;
    producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
    stampedStages.emplace_back(stampedArgMinMax, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

void CompiledArgMinMax::stampStage(StageStampRequest& request) const {
    request.context.stampArgMinMaxStage(request.stage,
                                        request.stage_inputs,
                                        request.dependency_stage_indices,
                                        request.stage_flops,
                                        request.logical_stage_bytes);
}

void FusedEquation::StampContext::stampReduceMinMaxBackwardStage(const CompiledExecutionStage& stage,
                                                                 std::vector<RuntimeInputValue>& stageInputs,
                                                                 std::vector<uint32_t>& dependency_stage_indices,
                                                                 uint64_t stage_flops,
                                                                 uint64_t logical_stage_bytes) {
    if (!stage.reduce_minmax_backward) {
        throw std::runtime_error("Reduce-min/max-backward stage missing compiled payload.");
    }
    const size_t expected_inputs = stage.reduce_minmax_backward->segmented_by_offsets ? 3 : 2;
    if (stageInputs.size() != expected_inputs) {
        throw std::runtime_error(
            "Reduce-min/max-backward stage expects input, grad, and optional offsets inputs.");
    }
    const StridedSpan inputSpan = runtimeInputStridedSpan(stageInputs[0]);
    Tensor gradOutputTensor = runtimeInputTensor(stageInputs[1]);
    std::optional<Tensor> offsetsTensor = std::nullopt;
    if (stage.reduce_minmax_backward->segmented_by_offsets) {
        offsetsTensor = runtimeInputTensor(stageInputs[2]);
    }
    if (stage.outputs.size() != 1) {
        throw std::runtime_error("Reduce-min/max-backward stage expects exactly one output.");
    }
    const CompiledStageOutput& stageOutput = stage.outputs[0];
    const std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
    const std::optional<Tensor> preallocated = preallocatedForStageOutput(stageOutput, output_dims);
    Tensor outputTensor;
    if (preallocated.has_value()) {
        outputTensor = preallocated.value();
    } else {
        TensorDescriptor outputDescriptor(stage.reduce_minmax_backward->output_dtype, output_dims);
        outputTensor = Tensor(inputSpan.getPlacement(), outputDescriptor);
    }
    std::shared_ptr<StampedReduceMinMaxBackward> stampedReduceMinMaxBackward =
        equation.stampReduceMinMaxBackward(
            stage.reduce_minmax_backward, inputSpan, gradOutputTensor, offsetsTensor, outputTensor, stream);
    values[stageOutput.value_id] = outputTensor;
    producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
    stampedStages.emplace_back(stampedReduceMinMaxBackward, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

void CompiledReduceMinMaxBackward::stampStage(StageStampRequest& request) const {
    request.context.stampReduceMinMaxBackwardStage(request.stage,
                                                   request.stage_inputs,
                                                   request.dependency_stage_indices,
                                                   request.stage_flops,
                                                   request.logical_stage_bytes);
}

shared_ptr<CompiledReduction> EquationCompiler::compileReduction(const PhysicalExpression& expr) {
    if (expr.numInputs() != 1) {
        throw std::runtime_error("Reduction stage must have exactly one input.");
    }

    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("Reduction stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isValueReductionOp(node.op)) {
        throw std::runtime_error("Reduction stage output node is not a supported value reduction op.");
    }

    if (node.lhs == UINT32_MAX) {
        throw std::runtime_error("Reduction node is missing its input.");
    }

    if (node.lhs >= expr.nodes.size()) {
        throw std::runtime_error("Reduction node lhs is out of range.");
    }

    const ExprNode& input_node = expr.nodes[node.lhs];
    if (input_node.op != ExprOp::INPUT) {
        throw std::runtime_error("Reduction stage input must be a local INPUT node.");
    }

    if (!input_node.input_tensor_dtype.has_value()) {
        throw std::runtime_error("Reduction input node missing resolved input_tensor_dtype.");
    }
    if (!node.output_dtype.has_value()) {
        throw std::runtime_error("Reduction node missing resolved output_dtype.");
    }
    if (!isSupportedFusionFloatingType(node.output_dtype.value())) {
        throw std::runtime_error("Floating-point reduction stage requested unsupported output dtype.");
    }
    if (!node.compute_dtype.has_value() || node.compute_dtype.value() != DataType::FP32) {
        throw std::runtime_error("Floating-point reduction stages must compute in FP32.");
    }

    const DataType supported_input_dtype = toSupportedInputDType(node.op, input_node.input_tensor_dtype.value());

    return make_shared<CompiledReduction>(
        node.op, node.reduction_axes, node.squeeze_axes, supported_input_dtype, node.output_dtype.value(), node.compute_dtype);
}

shared_ptr<CompiledArgMinMax> EquationCompiler::compileArgMinMax(const PhysicalExpression& expr) {
    if (expr.numInputs() != 1) {
        throw std::runtime_error("ArgMinMax stage must have exactly one input.");
    }

    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("ArgMinMax stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isArgMinMaxOp(node.op)) {
        throw std::runtime_error("ArgMinMax stage output node is not a supported arg min/max op.");
    }

    if (node.lhs == UINT32_MAX) {
        throw std::runtime_error("ArgMinMax node is missing its input.");
    }

    if (node.lhs >= expr.nodes.size()) {
        throw std::runtime_error("ArgMinMax node lhs is out of range.");
    }

    const ExprNode& input_node = expr.nodes[node.lhs];
    if (input_node.op != ExprOp::INPUT) {
        throw std::runtime_error("ArgMinMax stage input must be a local INPUT node.");
    }

    if (!input_node.input_tensor_dtype.has_value()) {
        throw std::runtime_error("ArgMinMax input node missing resolved input_tensor_dtype.");
    }
    if (!node.output_dtype.has_value()) {
        throw std::runtime_error("ArgMinMax node missing resolved output_dtype.");
    }

    const DataType supported_input_dtype = toSupportedInputDType(node.op, input_node.input_tensor_dtype.value());

    return make_shared<CompiledArgMinMax>(
        node.op, node.reduction_axes, node.squeeze_axes, supported_input_dtype, node.output_dtype.value(), node.compute_dtype);
}

shared_ptr<CompiledReduceMinMaxBackward> EquationCompiler::compileReduceMinMaxBackward(const PhysicalExpression& expr) {
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("ReduceMinMaxBackward stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isReduceMinMaxBackwardOp(node.op)) {
        throw std::runtime_error("ReduceMinMaxBackward stage output node is not a supported min/max backward op.");
    }

    const bool segmented =
        node.op == ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD || node.op == ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD;
    const uint32_t expected_inputs = segmented ? 3 : 2;
    if (expr.numInputs() != expected_inputs) {
        throw std::runtime_error("ReduceMinMaxBackward stage has an unexpected number of inputs.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || (segmented && node.aux == UINT32_MAX)) {
        throw std::runtime_error("ReduceMinMaxBackward node is missing input, grad, or offsets.");
    }

    auto validate_local_input = [&](uint32_t idx, const char* role) -> const ExprNode& {
        if (idx >= expr.nodes.size()) {
            throw std::runtime_error(std::string("ReduceMinMaxBackward ") + role + " node is out of range.");
        }
        const ExprNode& input = expr.nodes[idx];
        if (input.op != ExprOp::INPUT || !input.input_tensor_dtype.has_value()) {
            throw std::runtime_error(std::string("ReduceMinMaxBackward ") + role + " must be a resolved local INPUT node.");
        }
        return input;
    };

    const ExprNode& input_node = validate_local_input(node.lhs, "input");
    const ExprNode& grad_node = validate_local_input(node.rhs, "grad");
    std::optional<DataType> offset_dtype = std::nullopt;
    if (segmented) {
        const ExprNode& offsets_node = validate_local_input(node.aux, "offsets");
        offset_dtype = offsets_node.input_tensor_dtype.value();
        if (!isCanonicalRowPartitionOffsetDataType(offset_dtype.value())) {
            throw std::runtime_error("Segmented reduce-min/max backward offsets must have UINT32 or UINT64 dtype.");
        }
        if (!node.reduction_axes.empty() || !node.squeeze_axes.empty()) {
            throw std::runtime_error("Segmented reduce-min/max backward must not carry dense reduction axes.");
        }
    }

    if (!node.output_dtype.has_value()) {
        throw std::runtime_error("ReduceMinMaxBackward node missing resolved output_dtype.");
    }

    const DataType input_dtype = toSupportedInputDType(node.op, input_node.input_tensor_dtype.value());
    if (segmented && node.ragged_runtime_elements_per_value == 0) {
        throw std::runtime_error("Segmented reduce-min/max backward is missing elements-per-value metadata.");
    }

    return make_shared<CompiledReduceMinMaxBackward>(node.op,
                                                     node.reduction_axes,
                                                     node.squeeze_axes,
                                                     input_dtype,
                                                     grad_node.input_tensor_dtype.value(),
                                                     node.output_dtype.value(),
                                                     node.compute_dtype,
                                                     offset_dtype);
}

}  // namespace ThorImplementation

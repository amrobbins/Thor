#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/FusedEquationParts.h"
#include "Utilities/Expression/ExprTraversal.h"
#include "Utilities/Common/RoundingSetting.h"
#include "Utilities/Common/ReusableEventPool.h"
#include "Utilities/Expression/AutoDiff.h"
#include "Utilities/Expression/AutoDiffForwardDims.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/ExprShapeRules.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/Fp8BlockCopies.h"
#include "Utilities/Expression/GeneralFormLowering.h"
#include "Utilities/Expression/SqueezeAxes.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <cuda_runtime.h>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace std;
using DataType = ThorImplementation::DataType;

namespace ThorImplementation {

using namespace fused_equation_parts;

// A tensor value: a Tensor, or a StridedSpan (an expression strided view of another value).
bool runtimeInputIsTensor(const RuntimeInputValue& value) {
    return std::holds_alternative<Tensor>(value) || std::holds_alternative<StridedSpan>(value);
}
bool runtimeInputIsTensorScalarBinding(const RuntimeInputValue& value) { return std::holds_alternative<TensorScalarBinding>(value); }

const TensorScalarBinding& runtimeInputTensorScalarBinding(const RuntimeInputValue& value) {
    if (!std::holds_alternative<TensorScalarBinding>(value)) {
        throw std::runtime_error("Expected tensor scalar runtime input.");
    }
    return std::get<TensorScalarBinding>(value);
}

size_t dataTypeSizeBytes(DataType dtype) {
    switch (dtype) {
        case DataType::FP32:
            return 4;
        case DataType::FP16:
            return 2;
        case DataType::BF16:
            return 2;
        case DataType::FP8_E4M3:
            return 1;
        case DataType::FP8_E5M2:
            return 1;
        case DataType::BOOLEAN:
            return 1;
        case DataType::UINT8:
            return 1;
        case DataType::INT8:
            return 1;
        case DataType::UINT16:
            return 2;
        case DataType::INT16:
            return 2;
        case DataType::UINT32:
            return 4;
        case DataType::UINT64:
            return 8;
        case DataType::INT32:
            return 4;
        case DataType::INT64:
            return 8;
        default:
            throw std::runtime_error("Unsupported dtype in dataTypeSizeBytes.");
    }
}

// The value as a Tensor, for a consumer of dense storage. Such a consumer never receives a span: the stage-input gather
// hands it the span's dense copy (denseTensorForValue in stampEquation).
Tensor runtimeInputTensor(const RuntimeInputValue& value) {
    if (std::holds_alternative<StridedSpan>(value)) {
        throw std::logic_error("A strided span reached a consumer of dense storage without its dense copy.");
    }
    if (!std::holds_alternative<Tensor>(value)) {
        throw std::runtime_error("Expected tensor runtime input.");
    }
    return std::get<Tensor>(value);
}

// The value as a StridedSpan, for the consumers that read strides in place (fused kernels, matmul operands): a whole
// Tensor converts with its own layout.
StridedSpan runtimeInputStridedSpan(const RuntimeInputValue& value) {
    if (const StridedSpan* span = std::get_if<StridedSpan>(&value)) {
        return *span;
    }
    if (!std::holds_alternative<Tensor>(value)) {
        throw std::runtime_error("Expected tensor runtime input.");
    }
    return StridedSpan(std::get<Tensor>(value));
}

std::vector<uint64_t> runtimeInputDims(const RuntimeInputValue& value) {
    if (std::holds_alternative<Tensor>(value)) {
        return std::get<Tensor>(value).getDimensions();
    }
    if (const StridedSpan* span = std::get_if<StridedSpan>(&value)) {
        return span->getDimensions();
    }
    if (std::holds_alternative<TensorScalarBinding>(value)) {
        return {1};
    }
    return {1};
}

std::vector<uint64_t> fused_equation_parts::runtimeInputStridesForShapeKey(const RuntimeInputValue& value) {
    if (std::holds_alternative<Tensor>(value)) {
        return std::get<Tensor>(value).getStridesElements();
    }
    if (const StridedSpan* span = std::get_if<StridedSpan>(&value)) {
        return span->getStridesElements();
    }
    if (std::holds_alternative<TensorScalarBinding>(value)) {
        return {1};
    }
    return {};
}

bool fused_equation_parts::runtimeInputIsNonDenseTensorView(const RuntimeInputValue& value) {
    if (const StridedSpan* span = std::get_if<StridedSpan>(&value)) {
        return !span->isDenseContiguous();
    }
    return std::holds_alternative<Tensor>(value) && !std::get<Tensor>(value).isDenseContiguous();
}

static std::vector<uint32_t> narrowedReductionAxes(const std::vector<uint64_t>& axes) {
    std::vector<uint32_t> narrowed;
    narrowed.reserve(axes.size());
    for (uint64_t axis : axes) {
        if (axis > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("Reduction axis exceeds UINT32_MAX.");
        }
        narrowed.push_back(static_cast<uint32_t>(axis));
    }
    return narrowed;
}

// How a value-reduction stage runs `span`. The reducer reads its input and writes its output in physical order, and
// refuses a view whose retained axes are permuted (F / G) or whose rows have gaps (H). A rotated view, and a pitched
// view whose rows read at their pitch cost less than its packed copy, run in two parts: the reduction of the bytes, then the dense copy of its output
// (ViewSplit::copiesOutput). Any other view the reducer does not run reads its dense copy, in its own
// dtype (stageInputTakesStridedSpan).
std::optional<ViewSplit> outputCopyReductionSplit(const CompiledReduction& reduction,
                                                         const StridedSpan& span) {
    if (span.isDenseContiguous()) {
        return std::nullopt;
    }
    std::optional<ViewSplit> split = Reducer::splitRefusedView(
        span, narrowedReductionAxes(reduction.reduction_axes), reduction.output_dtype);
    if (!split.has_value() || !split->copiesOutput()) {
        return std::nullopt;
    }
    return split;
}

bool reductionReadsSpanInPlace(const CompiledExecutionStage& stage, const StridedSpan& span) {
    if (!stage.reduction || span.isDenseContiguous()) {
        return true;
    }
    // Reducer::readsSpanInPlace also takes a pitched view the reducer reads at its row and slab pitches.
    if (Reducer::readsSpanInPlace(
            span, narrowedReductionAxes(stage.reduction->reduction_axes), stage.reduction->output_dtype)) {
        return true;
    }
    return outputCopyReductionSplit(*stage.reduction, span).has_value();
}

// Whether an input reads `span` in place (CompiledStagePayload::stageInputTakesStridedSpan): every fused-kernel input,
// the operands of a plain, unpacked MATMUL, the input of a value reduction that the reducer runs on it, and the input of
// an arg-reduction or a dense reduce-min/max backward when the span is dense. Every other input reads dense storage and
// receives the span's dense copy.
bool fused_equation_parts::stageInputTakesStridedSpan(const CompiledExecutionStage& stage, size_t input_idx, const StridedSpan& span) {
    if (stage.payload == nullptr) {
        throw std::runtime_error("FusedEquation::stamp missing payload for stage kind " + executionStageKindName(stage.kind) + ".");
    }
    return stage.payload->stageInputTakesStridedSpan(stage, input_idx, span);
}

// A squeeze or unsqueeze alias's layout from its source's: a squeeze drops its extent-one axes, strides with them
// (squeezing every axis leaves [1]); an unsqueeze inserts extent-one axes, each with the stride a dense layout gives it
// there. The layout reaches the source's elements and no others, so a dense source gives a dense alias.
namespace {
struct ShapeAliasLayout {
    std::vector<uint64_t> dims;
    std::vector<uint64_t> strides;
};
}  // namespace

static ShapeAliasLayout squeezeOrUnsqueezeAliasLayout(const CompiledValueAlias& alias,
                                                      const std::vector<uint64_t>& source_dims,
                                                      const std::vector<uint64_t>& source_strides) {
    if (source_dims.empty() || source_strides.size() != source_dims.size()) {
        throw std::runtime_error("A squeeze or unsqueeze storage alias needs a source with dimensions and strides of one rank.");
    }
    ShapeAliasLayout layout;
    if (alias.kind == CompiledValueAlias::Kind::Squeeze) {
        const std::vector<uint64_t> removed = normalizeSqueezeAxesForInputDims(source_dims, alias.axes);
        for (size_t axis = 0; axis < source_dims.size(); ++axis) {
            if (std::binary_search(removed.begin(), removed.end(), static_cast<uint64_t>(axis))) {
                continue;
            }
            layout.dims.push_back(source_dims[axis]);
            layout.strides.push_back(source_strides[axis]);
        }
        if (layout.dims.empty()) {
            layout.dims = {1};
            layout.strides = {1};
        }
        return layout;
    }
    if (alias.kind != CompiledValueAlias::Kind::Unsqueeze) {
        throw std::runtime_error("squeezeOrUnsqueezeAliasLayout called on a reshape alias.");
    }
    layout.dims = source_dims;
    layout.strides = source_strides;
    for (uint64_t axis : normalizeUnsqueezeAxesForInputDims(source_dims, alias.axes)) {
        const uint64_t stride = axis < layout.dims.size() ? layout.strides[axis] * layout.dims[axis] : 1;
        layout.dims.insert(layout.dims.begin() + static_cast<std::ptrdiff_t>(axis), uint64_t{1});
        layout.strides.insert(layout.strides.begin() + static_cast<std::ptrdiff_t>(axis), stride);
    }
    return layout;
}

static std::vector<uint64_t> resolveRuntimeStorageAliasDims(const std::vector<uint64_t>& source_dims, const CompiledValueAlias& alias) {
    if (alias.kind != CompiledValueAlias::Kind::Reshape) {
        return squeezeOrUnsqueezeAliasLayout(alias, source_dims, StridedSpan::denseStrides(source_dims)).dims;
    }
    if (!alias.strides.empty() && alias.strides.size() != alias.dimensions.size()) {
        throw std::runtime_error("Runtime strided alias dimensions and strides must have the same rank.");
    }
    return resolveDynamicAliasDims(source_dims, alias.dimensions, alias.strides.empty(), "Runtime storage alias");
}

void fused_equation_parts::applyAvailableValueAliases(const std::vector<CompiledValueAlias>& aliases,
                                                      std::unordered_map<uint32_t, std::vector<uint64_t>>& value_dims) {
    bool changed = true;
    while (changed) {
        changed = false;
        for (const CompiledValueAlias& alias : aliases) {
            if (value_dims.contains(alias.value_id)) {
                continue;
            }
            auto source_it = value_dims.find(alias.source_value_id);
            if (source_it == value_dims.end()) {
                continue;
            }
            std::vector<uint64_t> resolved_dims = resolveRuntimeStorageAliasDims(source_it->second, alias);
            value_dims.emplace(alias.value_id, std::move(resolved_dims));
            changed = true;
        }
    }
}

void fused_equation_parts::applyAvailableValueAliases(const std::vector<CompiledValueAlias>& aliases,
                                                      std::unordered_map<uint32_t, DataType>& value_dtypes) {
    bool changed = true;
    while (changed) {
        changed = false;
        for (const CompiledValueAlias& alias : aliases) {
            if (value_dtypes.contains(alias.value_id)) {
                continue;
            }
            auto source_it = value_dtypes.find(alias.source_value_id);
            if (source_it == value_dtypes.end()) {
                continue;
            }
            value_dtypes.emplace(alias.value_id, source_it->second);
            changed = true;
        }
    }
}

// True when `strides` lay `dims` out densely row-major, apart from the stride of any extent-one axis: such an axis is
// never stepped, so its stride does not change which elements are read or where (einsum gives an absent matrix row or
// column group stride 0 or 1).
static bool stridesAreDenseApartFromUnitAxes(const std::vector<uint64_t>& dims, const std::vector<uint64_t>& strides) {
    if (dims.size() != strides.size()) {
        throw std::runtime_error("Tensor dimensions and strides must have the same rank.");
    }
    uint64_t dense_stride = 1;
    for (size_t axis = dims.size(); axis-- > 0;) {
        if (dims[axis] != 1 && strides[axis] != dense_stride) {
            return false;
        }
        dense_stride *= dims[axis];
    }
    return true;
}

void fused_equation_parts::applyAvailableValueAliases(const std::vector<CompiledValueAlias>& aliases,
                                                      std::unordered_map<uint32_t, RuntimeInputValue>& values,
                                                      std::unordered_map<uint32_t, uint32_t>* producer_stage_by_value_id) {
    bool changed = true;
    while (changed) {
        changed = false;
        for (const CompiledValueAlias& alias : aliases) {
            if (values.contains(alias.value_id)) {
                continue;
            }
            auto source_it = values.find(alias.source_value_id);
            if (source_it == values.end()) {
                continue;
            }
            const RuntimeInputValue& source = source_it->second;
            if (!runtimeInputIsTensor(source)) {
                throw std::runtime_error("Runtime storage alias source must be a tensor value.");
            }
            std::vector<uint64_t> resolved_alias_dims = resolveRuntimeStorageAliasDims(runtimeInputDims(source), alias);
            const bool source_is_dense = !runtimeInputIsNonDenseTensorView(source);
            // A span of a span is a span of the same source: offsets add, and alias strides are in the source's
            // storage elements already.
            const StridedSpan* source_span = std::get_if<StridedSpan>(&source);
            const Tensor base = source_span != nullptr ? source_span->getSourceTensor() : std::get<Tensor>(source);
            const uint64_t base_offset = source_span != nullptr ? source_span->getStorage().offset : 0;
            RuntimeInputValue aliased;
            if (alias.kind != CompiledValueAlias::Kind::Reshape && !source_is_dense) {
                // A squeeze or unsqueeze of a view is the same view with extent-one axes dropped or added.
                const StridedSpan source_layout = runtimeInputStridedSpan(source);
                ShapeAliasLayout layout =
                    squeezeOrUnsqueezeAliasLayout(alias, source_layout.getDimensions(), source_layout.getStridesElements());
                aliased = StridedSpan(base, base_offset, std::move(layout.dims), std::move(layout.strides));
            } else if (alias.strides.empty()) {
                if (!source_is_dense) {
                    throw std::runtime_error(
                        "Runtime dense reshape alias cannot be applied to a non-dense tensor view; "
                        "materialize the view or use an explicit strided/unsqueeze/squeeze alias.");
                }
                if (source_span != nullptr) {
                    aliased = StridedSpan(base, base_offset, resolved_alias_dims, StridedSpan::denseStrides(resolved_alias_dims));
                } else {
                    Tensor reshaped = base;
                    reshaped.reshape(resolved_alias_dims);
                    aliased = reshaped;
                }
            } else if (source_span == nullptr && alias.element_offset == 0 && source_is_dense &&
                       stridesAreDenseApartFromUnitAxes(resolved_alias_dims, alias.strides) &&
                       dimsNumelForRuntimeAlias(resolved_alias_dims, "Runtime strided alias") == base.getTotalNumElements()) {
                // The strided view is the source's own dense layout under new dimensions (extent-one axes may carry
                // any stride): a reshape of the handle, not a view, so no consumer (or caller) sees a view and
                // nothing is ever copied for it.
                Tensor reshaped = base;
                reshaped.reshape(resolved_alias_dims);
                aliased = reshaped;
            } else {
                // A strided view is a span of its source's storage, never a Tensor view.
                aliased = StridedSpan(base, base_offset + alias.element_offset, resolved_alias_dims, alias.strides);
            }
            values.emplace(alias.value_id, std::move(aliased));
            if (producer_stage_by_value_id != nullptr) {
                auto producer_it = producer_stage_by_value_id->find(alias.source_value_id);
                if (producer_it != producer_stage_by_value_id->end()) {
                    (*producer_stage_by_value_id)[alias.value_id] = producer_it->second;
                }
            }
            changed = true;
        }
    }
}

DataType fused_equation_parts::runtimeInputDType(const RuntimeInputValue& value) {
    if (std::holds_alternative<Tensor>(value)) {
        return std::get<Tensor>(value).getDataType();
    }
    if (const StridedSpan* span = std::get_if<StridedSpan>(&value)) {
        return span->getDataType();
    }
    if (std::holds_alternative<TensorScalarBinding>(value)) {
        return std::get<TensorScalarBinding>(value).sourceDType;
    }
    return DataType::FP32;
}

const std::optional<TensorPlacement> fused_equation_parts::runtimeInputPlacementOrNull(const RuntimeInputValue& value) {
    if (std::holds_alternative<Tensor>(value)) {
        return std::get<Tensor>(value).getPlacement();
    }
    if (const StridedSpan* span = std::get_if<StridedSpan>(&value)) {
        return span->getPlacement();
    }
    if (std::holds_alternative<TensorScalarBinding>(value)) {
        return std::get<TensorScalarBinding>(value).buffer.getPlacement();
    }
    return std::nullopt;
}

// Convolution operands are channels-last: input/output [N, spatial..., C], filter [K, taps..., C / groups]. The
// spatial axes are 1..rank-2 and the channels are the last axis, in every tensor.
namespace {

struct ConvolutionAxes {
    size_t rank;
    std::vector<int32_t> strides;
    std::vector<int32_t> pre_pads;
    std::vector<int32_t> post_pads;
    std::vector<int32_t> dilations;
};

ConvolutionAxes convolutionAxes(const ExprNode& node) {
    if (isConv3dExpressionOp(node.op)) {
        const ConvolutionSpatial3d& s = node.conv_spatial_3d;
        return {5,
                {s.stride_d, s.stride_h, s.stride_w},
                {s.pre_padding_d, s.pre_padding_h, s.pre_padding_w},
                {s.post_padding_d, s.post_padding_h, s.post_padding_w},
                {s.dilation_d, s.dilation_h, s.dilation_w}};
    }
    const ConvolutionSpatial2d& s = node.conv_spatial_2d;
    return {4,
            {s.stride_h, s.stride_w},
            {s.pre_padding_h, s.pre_padding_w},
            {s.post_padding_h, s.post_padding_w},
            {s.dilation_h, s.dilation_w}};
}

void requireConvolutionRank(const ExprNode& node, const ConvolutionAxes& axes, const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
    if (a.size() != axes.rank || b.size() != axes.rank) {
        throw std::runtime_error(opName(node.op) + " shape inference requires rank-" + std::to_string(axes.rank) +
                                 " channels-last tensors.");
    }
}

}  // namespace

std::vector<uint64_t> inferExpressionConvolutionOutputDims(const ExprNode& node,
                                                           const std::vector<uint64_t>& input_dims,
                                                           const std::vector<uint64_t>& filter_dims) {
    const ConvolutionAxes axes = convolutionAxes(node);
    requireConvolutionRank(node, axes, input_dims, filter_dims);
    const uint64_t groups = node.conv_groups;
    if (groups == 0 || input_dims.back() != filter_dims.back() * groups || filter_dims.front() % groups != 0) {
        throw std::runtime_error("Convolution shape inference found invalid grouped input/filter channels.");
    }

    std::vector<uint64_t> out_dims{input_dims.front()};
    for (size_t i = 0; i < axes.strides.size(); ++i) {
        const int64_t effective_filter = static_cast<int64_t>(axes.dilations[i]) * (static_cast<int64_t>(filter_dims[1 + i]) - 1) + 1;
        const int64_t numer = static_cast<int64_t>(input_dims[1 + i]) + axes.pre_pads[i] + axes.post_pads[i] - effective_filter;
        if (numer < 0) {
            throw std::runtime_error("Convolution shape inference produced negative output extent.");
        }
        out_dims.push_back(static_cast<uint64_t>(numer / axes.strides[i] + 1));
    }
    out_dims.push_back(filter_dims.front());
    return out_dims;
}

std::vector<uint64_t> inferExpressionConvolutionBackwardDataOutputDims(const ExprNode& node,
                                                                       const std::vector<uint64_t>& filter_dims,
                                                                       const std::vector<uint64_t>& grad_output_dims) {
    const ConvolutionAxes axes = convolutionAxes(node);
    requireConvolutionRank(node, axes, filter_dims, grad_output_dims);
    const uint64_t k = filter_dims.front();
    const uint64_t groups = node.conv_groups;
    if (groups == 0 || k % groups != 0)
        throw std::runtime_error("Convolution backward-data shape inference found invalid groups.");
    const uint64_t c = filter_dims.back() * groups;
    const uint64_t n = grad_output_dims.front();
    if (k != grad_output_dims.back()) {
        throw std::runtime_error("Convolution backward-data shape inference found mismatched filter/output channels.");
    }
    if (!node.fill_dims.empty()) {
        if (node.fill_dims.size() != axes.rank) {
            throw std::runtime_error("Convolution backward-data explicit output shape rank mismatch.");
        }
        if (node.fill_dims.front() != n || node.fill_dims.back() != c) {
            throw std::runtime_error("Convolution backward-data explicit output shape is incompatible with batch/channels.");
        }
        return node.fill_dims;
    }

    std::vector<uint64_t> out_dims{n};
    for (size_t i = 0; i < axes.strides.size(); ++i) {
        const int64_t effective_filter = static_cast<int64_t>(axes.dilations[i]) * (static_cast<int64_t>(filter_dims[1 + i]) - 1) + 1;
        const int64_t extent = static_cast<int64_t>(grad_output_dims[1 + i] - 1) * axes.strides[i] - axes.pre_pads[i] -
                               axes.post_pads[i] + effective_filter;
        if (extent <= 0) {
            throw std::runtime_error("Convolution backward-data shape inference produced non-positive output extent.");
        }
        out_dims.push_back(static_cast<uint64_t>(extent));
    }
    out_dims.push_back(c);
    return out_dims;
}

std::vector<uint64_t> inferExpressionConvolutionBackwardFilterOutputDims(const ExprNode& node,
                                                                         const std::vector<uint64_t>& input_dims,
                                                                         const std::vector<uint64_t>& grad_output_dims) {
    const ConvolutionAxes axes = convolutionAxes(node);
    requireConvolutionRank(node, axes, input_dims, grad_output_dims);
    if (input_dims.front() != grad_output_dims.front()) {
        throw std::runtime_error("Convolution backward-filter shape inference found mismatched batch sizes.");
    }
    const uint64_t groups = node.conv_groups;
    const uint64_t c = input_dims.back();
    const uint64_t k = grad_output_dims.back();
    if (groups == 0 || c % groups != 0 || k % groups != 0)
        throw std::runtime_error("Convolution backward-filter shape inference found invalid groups/channels.");
    const uint64_t filter_c = c / groups;
    if (!node.fill_dims.empty()) {
        if (node.fill_dims.size() != axes.rank) {
            throw std::runtime_error("Convolution backward-filter explicit output shape rank mismatch.");
        }
        if (node.fill_dims.front() != k || node.fill_dims.back() != filter_c) {
            throw std::runtime_error("Convolution backward-filter explicit output shape is incompatible with channels.");
        }
        return node.fill_dims;
    }

    std::vector<uint64_t> out_dims{k};
    for (size_t i = 0; i < axes.strides.size(); ++i) {
        const int64_t effective_extent = static_cast<int64_t>(input_dims[1 + i]) + axes.pre_pads[i] + axes.post_pads[i] -
                                         static_cast<int64_t>(grad_output_dims[1 + i] - 1) * axes.strides[i];
        if (effective_extent <= 0) {
            throw std::runtime_error("Convolution backward-filter shape inference produced non-positive filter extent.");
        }
        if ((effective_extent - 1) % axes.dilations[i] != 0) {
            throw std::runtime_error("Convolution backward-filter shape inference found geometry incompatible with dilation.");
        }
        out_dims.push_back(static_cast<uint64_t>((effective_extent - 1) / axes.dilations[i] + 1));
    }
    out_dims.push_back(filter_c);
    return out_dims;
}

uint64_t numelFromDims(const std::vector<uint64_t>& dims);

std::unordered_map<std::string, std::vector<uint64_t>> FusedEquation::makeSingleOutputRequestedShapeMap(
    const std::vector<uint64_t>& requestedOutputShape) const {
    std::unordered_map<std::string, std::vector<uint64_t>> requested;

    if (requestedOutputShape.empty()) {
        return requested;
    }

    const auto outputNames = getOutputNames();
    if (outputNames.size() != 1) {
        throw std::runtime_error(
            "Single-output requested-shape stamp overload called on an equation that does not have exactly one output.");
    }

    requested.emplace(outputNames[0], requestedOutputShape);
    return requested;
}

void mergeParameterFanOverride(FusedEquation::ParameterFanOverrideMap& result, const ParameterFanOverride& hint) {
    auto [it, inserted] = result.emplace(hint.input_name, hint);
    if (!inserted) {
        it->second.input_name = hint.input_name;
        it->second.fan_in = std::max(it->second.fan_in, hint.fan_in);
        it->second.fan_out = std::max(it->second.fan_out, hint.fan_out);
    }
}

uint64_t computeNumelPerExample(const std::vector<uint64_t>& dims) {
    uint64_t numel = 1;
    for (size_t i = 1; i < dims.size(); ++i) {
        numel *= dims[i];
    }
    return numel;
}

static void addFusedKernelParameterFanOverrides(const CompiledExecutionStage& stage,
                                                const std::vector<std::vector<uint64_t>>& stage_input_dims,
                                                const std::vector<std::vector<uint64_t>>& stage_output_dims,
                                                const std::unordered_map<uint32_t, std::string>& root_input_name_by_slot,
                                                const std::unordered_set<std::string>& parameter_names,
                                                FusedEquation::ParameterFanOverrideMap& result) {
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel) {
        return;
    }
    if (stage_input_dims.size() != stage.input_value_ids.size()) {
        throw std::runtime_error("Fused-kernel parameter fan override inference stage input count mismatch.");
    }
    if (stage_output_dims.size() != stage.outputs.size()) {
        throw std::runtime_error("Fused-kernel parameter fan override inference stage output count mismatch.");
    }

    std::unordered_map<std::string, uint64_t> param_numel_by_name;
    for (uint32_t node_idx = 0; node_idx < stage.expr.nodes.size(); ++node_idx) {
        const ExprNode& node = stage.expr.nodes[node_idx];
        if (node.op != ExprOp::INPUT) {
            continue;
        }
        if (node.input_slot >= stage.input_value_ids.size()) {
            throw std::runtime_error("Fused-kernel parameter fan override inference input slot out of range.");
        }

        auto name_it = root_input_name_by_slot.find(stage.input_value_ids[node.input_slot]);
        if (name_it == root_input_name_by_slot.end()) {
            continue;
        }
        if (!parameter_names.contains(name_it->second)) {
            continue;
        }

        param_numel_by_name.emplace(name_it->second, numelFromDims(stage_input_dims[node.input_slot]));
    }

    std::unordered_map<std::string, uint64_t> max_output_numel_per_example_by_name;
    for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
        const uint64_t output_numel_per_example = computeNumelPerExample(stage_output_dims[output_idx]);

        std::unordered_set<uint32_t> reachable_nodes;
        collectReachableLocalNodes(stage.expr, stage.outputs[output_idx].local_node_idx, reachable_nodes);

        for (uint32_t node_idx : reachable_nodes) {
            if (node_idx >= stage.expr.nodes.size()) {
                throw std::runtime_error("Fused-kernel parameter fan override inference reachable node out of range.");
            }

            const ExprNode& node = stage.expr.nodes[node_idx];
            if (node.op != ExprOp::INPUT) {
                continue;
            }
            if (node.input_slot >= stage.input_value_ids.size()) {
                throw std::runtime_error("Fused-kernel parameter fan override inference reachable input slot out of range.");
            }

            auto name_it = root_input_name_by_slot.find(stage.input_value_ids[node.input_slot]);
            if (name_it == root_input_name_by_slot.end()) {
                continue;
            }
            if (!parameter_names.contains(name_it->second)) {
                continue;
            }

            uint64_t& tracked = max_output_numel_per_example_by_name[name_it->second];
            tracked = std::max(tracked, output_numel_per_example);
        }
    }

    for (const auto& [input_name, output_numel_per_example] : max_output_numel_per_example_by_name) {
        auto param_numel_it = param_numel_by_name.find(input_name);
        if (param_numel_it == param_numel_by_name.end()) {
            continue;
        }

        const uint64_t param_numel = param_numel_it->second;
        const uint64_t fan_out = (param_numel == 0) ? 1 : std::max<uint64_t>(1, output_numel_per_example / param_numel);

        mergeParameterFanOverride(result,
                                  ParameterFanOverride{
                                      .input_name = input_name,
                                      .fan_in = 1,
                                      .fan_out = fan_out,
                                  });
    }
}

RuntimeDTypeKey fused_equation_parts::makeRuntimeDTypeKey(const std::vector<NamedInput>& root_inputs,
                                                          const std::unordered_map<uint32_t, RuntimeInputValue>& root_values) {
    RuntimeDTypeKey key;
    key.root_input_dtypes.resize(root_inputs.size());

    for (const NamedInput& input : root_inputs) {
        auto it = root_values.find(input.slot);
        if (it == root_values.end()) {
            throw std::runtime_error("Missing bound runtime input for root input slot " + std::to_string(input.slot) + ".");
        }
        key.root_input_dtypes[input.slot] = runtimeInputDType(it->second);
    }

    return key;
}

static RuntimeShapeKey makeRuntimeShapeKey(const std::vector<NamedInput>& root_inputs,
                                           const std::unordered_map<uint32_t, RuntimeInputValue>& root_values) {
    RuntimeShapeKey key;
    key.dtype_key = makeRuntimeDTypeKey(root_inputs, root_values);
    key.root_input_dims.resize(root_inputs.size());
    key.root_input_strides.resize(root_inputs.size());

    for (const NamedInput& input : root_inputs) {
        auto it = root_values.find(input.slot);
        if (it == root_values.end()) {
            throw std::runtime_error("Missing bound runtime input for root input slot " + std::to_string(input.slot) + ".");
        }
        key.root_input_dims[input.slot] = runtimeInputDims(it->second);
        key.root_input_strides[input.slot] = runtimeInputStridesForShapeKey(it->second);
    }

    return key;
}

bool fused_equation_parts::accumulatesIntoGradOutputs(const std::optional<BackwardEquationConfig>& backward_config) {
    return backward_config.has_value() && backward_config->accumulate_grad_outputs;
}

std::unordered_set<std::string> fused_equation_parts::backwardGradOutputNames(const std::optional<BackwardEquationConfig>& backward_config) {
    std::unordered_set<std::string> names;
    if (!backward_config.has_value()) {
        return names;
    }

    names.reserve(backward_config->wrt_names.size());
    for (const std::string& wrt_name : backward_config->wrt_names) {
        names.insert(wrt_name + "_grad");
    }
    return names;
}

static std::unordered_set<std::string> backwardAccumulationOutputNames(const std::optional<BackwardEquationConfig>& backward_config) {
    if (!accumulatesIntoGradOutputs(backward_config)) {
        return {};
    }
    return backwardGradOutputNames(backward_config);
}

static size_t externalRootInputCount(const std::vector<NamedInput>& root_inputs,
                                     const std::optional<BackwardEquationConfig>& backward_config) {
    const size_t accumulation_count = backwardAccumulationOutputNames(backward_config).size();
    if (accumulation_count > root_inputs.size()) {
        throw std::runtime_error("Invalid backward accumulation input accounting.");
    }
    return root_inputs.size() - accumulation_count;
}

static std::vector<const NamedInput*> externalRootTensorInputs(const std::vector<NamedInput>& root_inputs,
                                                               const std::optional<BackwardEquationConfig>& backward_config) {
    std::vector<const NamedInput*> tensor_inputs;
    tensor_inputs.reserve(root_inputs.size());

    const auto accumulation_output_names = backwardAccumulationOutputNames(backward_config);
    for (const NamedInput& input : root_inputs) {
        if (accumulation_output_names.contains(input.name)) {
            continue;
        }
        if (input.kind == NamedInput::Kind::Tensor) {
            tensor_inputs.push_back(&input);
        }
    }

    return tensor_inputs;
}

static size_t externalRootTensorInputCount(const std::vector<NamedInput>& root_inputs,
                                           const std::optional<BackwardEquationConfig>& backward_config) {
    return externalRootTensorInputs(root_inputs, backward_config).size();
}

static std::vector<std::string> inferBackwardWrtNamesFromOutputs(const PhysicalOutputs& backward_outputs) {
    std::vector<std::string> wrt_names;
    wrt_names.reserve(backward_outputs.outputs.size());
    for (const NamedOutput& output : backward_outputs.outputs) {
        constexpr const char* suffix = "_grad";
        constexpr size_t suffix_len = 5;
        if (output.name.size() >= suffix_len && output.name.compare(output.name.size() - suffix_len, suffix_len, suffix) == 0) {
            wrt_names.push_back(output.name.substr(0, output.name.size() - suffix_len));
        } else {
            wrt_names.push_back(output.name);
        }
    }
    return wrt_names;
}

std::vector<uint64_t> inferRmsNormBackwardOutputDims(const CompiledRmsNormBackward& compiled,
                                                            const std::vector<std::vector<uint64_t>>& input_dims,
                                                            ExprOp output_op) {
    const bool packed = compiled.packed_row_capacity != 0;
    const size_t expected_input_count = packed ? 4u : 3u;
    if (input_dims.size() != expected_input_count) {
        throw std::runtime_error(
            "RMSNorm backward stage input count does not match its compiled row-partition binding.");
    }
    const std::vector<uint64_t> y_dims = inferRmsNormOutputDims(compiled.normalized_feature_count, input_dims[0], input_dims[1]);
    if (input_dims[2] != y_dims) {
        throw std::runtime_error("RMSNorm backward dY shape must match the forward output shape.");
    }
    if (packed && compiled.ragged_batch_size == 0) {
        throw std::runtime_error("Packed RMSNorm backward is missing its logical ragged batch size.");
    }
    if (output_op == ExprOp::RMSNORM_BACKWARD_X) return input_dims[0];
    if (output_op == ExprOp::RMSNORM_BACKWARD_SCALE) return input_dims[1];
    throw std::runtime_error("RMSNorm backward stage output route has unsupported ExprOp.");
}

static std::optional<DataType> preferredBackwardGradBufferDTypeInTree(const PhysicalOutputs& outputs,
                                                                      const std::string& wrt_name) {
    if (!outputs.expr) {
        throw std::runtime_error("Backward grad-buffer dtype lookup requires non-null forward expr.");
    }

    if (outputs.isConditional()) {
        std::optional<DataType> preferred;
        const PhysicalConditionalOutputs& conditional = *outputs.conditional;
        for (const PhysicalOutputs* child :
             {&conditional.predicate, &conditional.then_branch, &conditional.else_branch}) {
            const std::optional<DataType> child_preferred = preferredBackwardGradBufferDTypeInTree(*child, wrt_name);
            if (!child_preferred.has_value()) {
                continue;
            }
            if (preferred.has_value() && preferred.value() != child_preferred.value()) {
                throw std::runtime_error("Conditional branches disagree on the preferred backward dtype for input: " + wrt_name);
            }
            preferred = child_preferred;
        }
        return preferred;
    }

    uint32_t slot = UINT32_MAX;
    for (const NamedInput& input : outputs.expr->inputs) {
        if (input.name == wrt_name) {
            slot = input.slot;
            break;
        }
    }
    if (slot == UINT32_MAX) {
        return std::nullopt;
    }

    for (const ExprNode& node : outputs.expr->nodes) {
        if ((isInputOp(node.op)) &&
            node.input_slot == slot) {
            if (node.backward_output_dtype.has_value()) {
                return node.backward_output_dtype;
            }
            if (node.output_dtype.has_value()) {
                return node.output_dtype;
            }
            return std::nullopt;
        }
    }

    return std::nullopt;
}

std::optional<DataType> fused_equation_parts::preferredBackwardGradBufferDType(const BackwardEquationConfig& backward_config,
                                                                               const std::string& wrt_name) {
    if (!backward_config.forward_outputs_template.expr) {
        throw std::runtime_error("Backward grad-buffer dtype lookup requires non-null forward expr.");
    }
    const bool is_known_root_input =
        std::any_of(backward_config.forward_outputs_template.expr->inputs.begin(),
                    backward_config.forward_outputs_template.expr->inputs.end(),
                    [&](const NamedInput& input) { return input.name == wrt_name; });
    if (!is_known_root_input) {
        throw std::runtime_error("Unknown backward grad-buffer input name: " + wrt_name);
    }
    return preferredBackwardGradBufferDTypeInTree(backward_config.forward_outputs_template, wrt_name);
}

static std::vector<uint64_t> stripSingletonDimensions(const std::vector<uint64_t>& dims) {
    std::vector<uint64_t> stripped;
    stripped.reserve(dims.size());

    for (uint64_t dim : dims) {
        if (dim != 1)
            stripped.push_back(dim);
    }

    return stripped;
}

bool outputDimensionsMatchIgnoringSingletons(const std::vector<uint64_t>& actual, const std::vector<uint64_t>& expected) {
    return stripSingletonDimensions(actual) == stripSingletonDimensions(expected);
}

void verifyRequestedOutputLayout(const std::vector<uint64_t>& outputDimensions, const std::vector<uint64_t>& expectedDimensions) {
    if (!outputDimensionsMatchIgnoringSingletons(outputDimensions, expectedDimensions)) {
        throw std::runtime_error("Output tensor dimensions are incompatible with the fused equation result.");
    }
}

uint64_t fused_equation_parts::product(const std::vector<uint64_t>& dims) {
    uint64_t p = 1;
    for (uint64_t d : dims)
        p *= d;
    return p;
}

uint64_t fused_equation_parts::maxNumel(const std::vector<std::vector<uint64_t>>& dims_by_output) {
    uint64_t max_numel = 0;
    for (const std::vector<uint64_t>& dims : dims_by_output) {
        max_numel = std::max<uint64_t>(max_numel, product(dims));
    }
    return max_numel;
}

static PhysicalExecutionStage toPhysicalFusedStage(const CompiledExecutionStage& stage) {
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel) {
        throw std::runtime_error("toPhysicalFusedStage called on non-fused stage.");
    }

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::FusedKernel,
        .expr = stage.expr,
        .input_value_ids = stage.input_value_ids,
        .outputs = stage.outputs,
        .logical_node_multiplicities = stage.logical_node_multiplicities,
    };
}

std::shared_ptr<CompiledEquation> fused_equation_parts::selectFlatCompiledEquation(const CompiledExecutionStage& stage,
                                                                                   const EquationSignature& sig,
                                                                                   uint64_t max_numel) {
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel) {
        throw std::runtime_error("selectFlatCompiledEquation called on non-fused stage.");
    }
    if (!stage.flat) {
        throw std::runtime_error("Missing default flat fused kernel.");
    }
    // The default kernel is compiled for 32-bit index math. A flat packet kernel's arithmetic wraps short of 2^32
    // (CompiledEquation::fitsUInt32IndexMath); the other default forms keep the plain uint32 bound.
    const bool fits = stage.flat->uses_uint32_numel_arg
                          ? stage.flat->fitsUInt32IndexMath(max_numel)
                          : max_numel <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
    if (fits) {
        return stage.flat;
    }

    return EquationCompiler::compileFusedStage(toPhysicalFusedStage(stage), sig, /*use_uint32_index_math=*/false);
}

void fused_equation_parts::collectReachableLocalNodes(const PhysicalExpression& expr, uint32_t node_idx, std::unordered_set<uint32_t>& nodes) {
    visitReachable(expr, node_idx, nodes, [](uint32_t) {}, DescendEverywhere{}, FollowFusableOperands{});
}

std::vector<uint64_t> inferRmsNormOutputDims(uint64_t normalized_feature_count,
                                                    const std::vector<uint64_t>& input_dims,
                                                    const std::vector<uint64_t>& scale_dims) {
    if (input_dims.size() != 2) {
        throw std::runtime_error("RMSNorm expression stage currently expects a rank-2 [outer, normalized_features] input.");
    }
    if (scale_dims.size() != 1) {
        throw std::runtime_error("RMSNorm expression stage expects a rank-1 scale tensor.");
    }
    if (normalized_feature_count == 0) {
        throw std::runtime_error("RMSNorm expression stage has zero normalized feature count.");
    }
    if (input_dims[1] != normalized_feature_count) {
        throw std::runtime_error("RMSNorm expression normalized feature count does not match the input tail dimension.");
    }
    if (scale_dims[0] != normalized_feature_count) {
        throw std::runtime_error("RMSNorm expression scale dimension does not match the normalized feature count.");
    }
    return input_dims;
}

std::vector<uint64_t> inferRmsNormOutputDims(const ExprNode& node,
                                                    const std::vector<uint64_t>& input_dims,
                                                    const std::vector<uint64_t>& scale_dims) {
    return inferRmsNormOutputDims(node.rms_norm_normalized_feature_count, input_dims, scale_dims);
}

std::vector<uint64_t> inferRmsNormOutputDims(const CompiledRmsNorm& compiled,
                                                    const std::vector<uint64_t>& input_dims,
                                                    const std::vector<uint64_t>& scale_dims) {
    return inferRmsNormOutputDims(compiled.normalized_feature_count, input_dims, scale_dims);
}

// Its scale (and bias) is one row for all of x's, [hidden], or [samples, hidden], a row for each of as many equal runs of rows.
static void requireLayerNormAffineDims(uint64_t normalized_feature_count, const std::vector<uint64_t>& input_dims, const std::vector<uint64_t>& affine_dims) {
    const bool one = affine_dims == std::vector<uint64_t>{normalized_feature_count};
    const bool a_sample = affine_dims.size() == 2 && affine_dims[1] == normalized_feature_count && affine_dims[0] != 0 && input_dims.at(0) % affine_dims[0] == 0;
    if (!one && !a_sample) {
        throw std::runtime_error("LayerNorm expression scale and bias must be [hidden], or [samples, hidden] with whole samples of the input's rows.");
    }
}

std::vector<uint64_t> inferLayerNormOutputDims(uint64_t normalized_feature_count,
                                                      const std::vector<uint64_t>& input_dims,
                                                      const std::vector<uint64_t>& scale_dims,
                                                      const std::vector<uint64_t>& bias_dims) {
    const std::vector<uint64_t> output_dims =
        inferRmsNormOutputDims(normalized_feature_count, input_dims, {normalized_feature_count});
    requireLayerNormAffineDims(normalized_feature_count, input_dims, scale_dims);
    if (bias_dims != scale_dims) {
        throw std::runtime_error("LayerNorm expression bias and scale must have the same dimensions.");
    }
    return output_dims;
}

std::vector<uint64_t> inferLayerNormOutputDims(const ExprNode& node,
                                                      const std::vector<uint64_t>& input_dims,
                                                      const std::vector<uint64_t>& scale_dims,
                                                      const std::vector<uint64_t>& bias_dims) {
    return inferLayerNormOutputDims(node.layer_norm_normalized_feature_count, input_dims, scale_dims, bias_dims);
}

std::vector<uint64_t> inferLayerNormBackwardOutputDims(const ExprNode& node,
                                                              const std::vector<uint64_t>& x_dims,
                                                              const std::vector<uint64_t>& scale_dims,
                                                              const std::vector<uint64_t>& dy_dims) {
    const std::vector<uint64_t> forward_dims = inferRmsNormOutputDims(
        node.layer_norm_normalized_feature_count, x_dims, {node.layer_norm_normalized_feature_count});
    requireLayerNormAffineDims(node.layer_norm_normalized_feature_count, x_dims, scale_dims);
    if (dy_dims != forward_dims) {
        throw std::runtime_error("LayerNorm backward dY dimensions must match LayerNorm output dimensions.");
    }
    return node.op == ExprOp::LAYERNORM_BACKWARD_X ? x_dims : scale_dims;
}

std::vector<uint64_t> inferLayerNormBackwardOutputDims(
    const CompiledLayerNormBackward& compiled,
    const std::vector<std::vector<uint64_t>>& input_dims,
    ExprOp route) {
    const size_t expected_inputs = compiled.packed_row_capacity != 0 ? 4u : 3u;
    if (input_dims.size() != expected_inputs) {
        throw std::runtime_error("LayerNorm backward stage input count disagrees with its packed-extent contract.");
    }
    ExprNode node;
    node.op = route;
    node.layer_norm_normalized_feature_count = compiled.normalized_feature_count;
    return inferLayerNormBackwardOutputDims(node, input_dims[0], input_dims[1], input_dims[2]);
}

std::vector<uint64_t> inferLayerNormOutputDims(const CompiledLayerNorm& compiled,
                                                      const std::vector<uint64_t>& input_dims,
                                                      const std::vector<uint64_t>& scale_dims,
                                                      const std::vector<uint64_t>& bias_dims) {
    return inferLayerNormOutputDims(compiled.normalized_feature_count, input_dims, scale_dims, bias_dims);
}

std::string fused_equation_parts::dimsToString(const std::vector<uint64_t>& dims) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < dims.size(); ++i) {
        if (i) {
            oss << ", ";
        }
        oss << dims[i];
    }
    oss << "]";
    return oss.str();
}

std::unordered_map<std::string, Tensor> fused_equation_parts::filterTensorInputsForOutputs(
    const PhysicalOutputs& outputs,
    const std::unordered_map<std::string, Tensor>& inputs) {
    std::unordered_map<std::string, Tensor> filtered;
    if (!outputs.expr) {
        return filtered;
    }
    for (const NamedInput& input : outputs.expr->inputs) {
        if (input.kind != NamedInput::Kind::Tensor) {
            continue;
        }
        auto it = inputs.find(input.name);
        if (it != inputs.end()) {
            filtered.emplace(input.name, it->second);
        }
    }
    return filtered;
}

std::unordered_map<std::string, TensorScalarBinding> fused_equation_parts::filterTensorScalarInputsForOutputs(
    const PhysicalOutputs& outputs,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs) {
    std::unordered_map<std::string, TensorScalarBinding> filtered;
    if (!outputs.expr) {
        return filtered;
    }
    for (const NamedInput& input : outputs.expr->inputs) {
        if (input.kind != NamedInput::Kind::TensorRuntimeScalar) {
            continue;
        }
        auto it = tensor_scalar_inputs.find(input.name);
        if (it != tensor_scalar_inputs.end()) {
            filtered.emplace(input.name, it->second);
        }
    }
    return filtered;
}

PhysicalOutputs fused_equation_parts::clonePhysicalOutputsTree(const PhysicalOutputs& outputs) {
    PhysicalOutputs clone = outputs;
    if (outputs.expr) {
        clone.expr = std::make_shared<PhysicalExpression>(*outputs.expr);
    }
    if (outputs.conditional) {
        clone.conditional = std::make_shared<PhysicalConditionalOutputs>();
        clone.conditional->predicate = clonePhysicalOutputsTree(outputs.conditional->predicate);
        clone.conditional->then_branch = clonePhysicalOutputsTree(outputs.conditional->then_branch);
        clone.conditional->else_branch = clonePhysicalOutputsTree(outputs.conditional->else_branch);
    }
    return clone;
}

std::unordered_map<std::string, RuntimeInputValue> fused_equation_parts::runtimeInputValuesByName(
    const std::vector<NamedInput>& inputs,
    const std::unordered_map<uint32_t, RuntimeInputValue>& root_values) {
    std::unordered_map<std::string, RuntimeInputValue> values_by_name;
    values_by_name.reserve(inputs.size());
    for (const NamedInput& input : inputs) {
        auto it = root_values.find(input.slot);
        if (it == root_values.end()) {
            throw std::runtime_error("Missing runtime value for input while specializing conditional backward: " + input.name);
        }
        values_by_name.emplace(input.name, it->second);
    }
    return values_by_name;
}

static std::vector<DataType> runtimeInputDTypesForOutputs(
    const PhysicalOutputs& outputs,
    const std::unordered_map<std::string, RuntimeInputValue>& values_by_name) {
    if (!outputs.expr) {
        return {};
    }
    std::vector<DataType> dtypes(outputs.expr->numInputs(), DataType::FP32);
    std::vector<bool> have_dtype(outputs.expr->numInputs(), false);
    for (const NamedInput& input : outputs.expr->inputs) {
        auto it = values_by_name.find(input.name);
        if (it == values_by_name.end()) {
            throw std::runtime_error("Missing runtime dtype for conditional child input: " + input.name);
        }
        if (input.slot >= dtypes.size()) {
            throw std::runtime_error("Conditional child input slot out of range while resolving dtypes.");
        }
        dtypes[input.slot] = runtimeInputDType(it->second);
        have_dtype[input.slot] = true;
    }
    for (size_t slot = 0; slot < have_dtype.size(); ++slot) {
        if (!have_dtype[slot]) {
            throw std::runtime_error("Missing runtime dtype for conditional child input slot " + std::to_string(slot) + ".");
        }
    }
    return dtypes;
}

void fused_equation_parts::resolvePhysicalOutputsTreeDTypesInPlace(
    PhysicalOutputs& outputs,
    const std::unordered_map<std::string, RuntimeInputValue>& values_by_name) {
    if (!outputs.expr) {
        throw std::runtime_error("Conditional dtype specialization requires non-null PhysicalOutputs.expr.");
    }
    if (!outputs.isConditional()) {
        resolveOutputsDTypesInPlace(outputs, runtimeInputDTypesForOutputs(outputs, values_by_name));
        return;
    }

    resolvePhysicalOutputsTreeDTypesInPlace(outputs.conditional->predicate, values_by_name);
    resolvePhysicalOutputsTreeDTypesInPlace(outputs.conditional->then_branch, values_by_name);
    resolvePhysicalOutputsTreeDTypesInPlace(outputs.conditional->else_branch, values_by_name);
}

// CompiledStagePayload::stageOutputDType, one per payload class: the dtype of a compiled stage's output.

DataType CompiledEquation::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    (void)stage;
    return output_dtypes.at(output_idx);
}

// CompiledStagePayload::stageFlops, one per payload class: a compiled stage's FLOPs at its input dims.

uint64_t CompiledEquation::stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    return computeFusedStageFlops(stage.expr, stage_input_dims, stage.outputs);
}

// Every fused-kernel input reads its span in place: the kernel's index math reads the span's strides.
bool CompiledEquation::stageInputTakesStridedSpan(const CompiledExecutionStage& stage,
                                                  size_t input_idx,
                                                  const StridedSpan& span) const {
    (void)stage;
    (void)input_idx;
    (void)span;
    return true;
}

// CompiledStagePayload::stageLogicalBytes: the default and the payload classes that differ from it.

// The CUDA kernel, the reductions, arg-min/max, scan, softmax, matmul, RoPE, the cuDNN convolutions and the min/max
// backwards. (A custom CUDA application is one authored logical operation: its tensor ABI is the semantic boundary,
// tensor and tensor-scalar operands are reads and declared tensor outputs are writes.)
uint64_t CompiledStagePayload::stageLogicalBytes(StageLogicalByteTally& tally) const {
    tally.addAllTensorInputs();
    tally.addAllOutputs();
    return tally.total;
}

// CompiledStagePayload::stageOutputDims, one per payload class: the dims of a compiled stage's output for its input dims.

std::vector<uint64_t> CompiledEquation::stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    const uint32_t local_node_idx = stage.outputs[output_idx].local_node_idx;
    std::unordered_set<uint32_t> reachable_nodes;
    collectReachableLocalNodes(stage.expr, local_node_idx, reachable_nodes);

    const auto safe_infer_node_dims = [&]() {
        try {
            return inferFusedStageNodeDimsForReachable(stage.expr, stage_input_dims, reachable_nodes);
        } catch (const std::exception& e) {
            std::ostringstream oss;
            oss << "resolveOutputDimsForStageOutput failed"
                << " stage_kind=" << static_cast<int>(stage.kind) << " output_idx=" << output_idx
                << " output_name=" << stage.outputs[output_idx].name << " local_node_idx=" << local_node_idx << " error=" << e.what();
            throw std::runtime_error(oss.str());
        }
    };

    const auto node_dims = safe_infer_node_dims();

    if (local_node_idx >= node_dims.size()) {
        throw std::runtime_error("resolveOutputDimsForStageOutput local_node_idx out of range.");
    }

    std::vector<uint64_t> output_dims = node_dims[local_node_idx];
    if (stage.kind == CompiledExecutionStage::Kind::FusedKernel &&
        stage.outputs[output_idx].materialized_layout == MaterializedTensorLayout::Transposed) {
        output_dims = inferTransposeOutputDims(output_dims, stage.outputs[output_idx].transposed_vector_as_row);
    }
    return output_dims;
}

std::vector<uint64_t> resolveOutputDimsForStageOutput(const CompiledExecutionStage& stage,
                                                             size_t output_idx,
                                                             const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    if (output_idx >= stage.outputs.size()) {
        throw std::runtime_error("resolveOutputDimsForStageOutput output_idx out of range.");
    }
    if (stage.payload == nullptr) {
        throw std::runtime_error("resolveOutputDimsForStageOutput " + executionStageKindName(stage.kind) + " stage missing payload.");
    }
    return stage.payload->stageOutputDims(stage, output_idx, stage_input_dims);
}

std::vector<uint64_t> resolveOutputDimsForStageOutput(const CompiledExecutionStage& stage,
                                                             size_t output_idx,
                                                             const std::vector<RuntimeInputValue>& stage_inputs) {
    std::vector<std::vector<uint64_t>> stage_input_dims;
    stage_input_dims.reserve(stage_inputs.size());
    for (const RuntimeInputValue& input : stage_inputs) {
        stage_input_dims.push_back(runtimeInputDims(input));
    }
    return resolveOutputDimsForStageOutput(stage, output_idx, stage_input_dims);
}

std::vector<std::string> FusedEquation::getOutputNames() const {
    std::vector<std::string> output_names;
    output_names.reserve(outputs_template.outputs.size());
    for (const NamedOutput& output : outputs_template.outputs) {
        output_names.push_back(output.name);
    }
    return output_names;
}

std::vector<std::string> FusedEquation::filterTensorInputNamesReachableFromOutputs(
    const std::vector<std::string>& input_names, const std::unordered_set<std::string>& output_names) const {
    if (output_names.empty() || input_names.empty()) {
        return {};
    }

    if (outputs_template.isConditional()) {
        // Parameter/input reachability is only an optimization for reducing the wrt set. A
        // conditional may use an input in only one runtime branch, so conservatively keep every
        // requested tensor input and let conditional autodiff emit an exact zero on branches where
        // it is unreachable. This also avoids treating the predicate as a differentiable path.
        std::vector<std::string> filtered;
        filtered.reserve(input_names.size());
        std::unordered_set<std::string> seen;
        for (const std::string& input_name : input_names) {
            if (!seen.insert(input_name).second) {
                throw std::runtime_error("FusedEquation reachability query received duplicate input name: " + input_name);
            }
            filtered.push_back(input_name);
        }
        return filtered;
    }

    if (!outputs_template.expr) {
        throw std::runtime_error("FusedEquation reachability query requires non-null PhysicalOutputs.expr.");
    }

    const PhysicalExpression& expr = *outputs_template.expr;

    std::unordered_map<std::string, uint32_t> output_node_by_name;
    output_node_by_name.reserve(outputs_template.outputs.size());
    for (const NamedOutput& output : outputs_template.outputs) {
        if (output.node_idx >= expr.nodes.size()) {
            throw std::runtime_error("FusedEquation reachability query found output node out of range: " + output.name);
        }
        output_node_by_name.emplace(output.name, output.node_idx);
    }

    std::vector<uint32_t> stack;
    stack.reserve(output_names.size());
    std::vector<bool> scheduled(expr.nodes.size(), false);
    for (const std::string& output_name : output_names) {
        auto output_it = output_node_by_name.find(output_name);
        if (output_it == output_node_by_name.end()) {
            throw std::runtime_error("FusedEquation reachability query requested unknown output: " + output_name);
        }
        if (!scheduled[output_it->second]) {
            scheduled[output_it->second] = true;
            stack.push_back(output_it->second);
        }
    }

    std::vector<bool> reaches_selected_output(expr.nodes.size(), false);
    auto push_child = [&](uint32_t child) {
        if (child == UINT32_MAX) {
            return;
        }
        if (child >= expr.nodes.size()) {
            throw std::runtime_error("FusedEquation reachability query found child node out of range.");
        }
        if (!scheduled[child]) {
            scheduled[child] = true;
            stack.push_back(child);
        }
    };

    while (!stack.empty()) {
        const uint32_t node_idx = stack.back();
        stack.pop_back();

        if (reaches_selected_output[node_idx]) {
            continue;
        }
        reaches_selected_output[node_idx] = true;

        const ExprNode& node = expr.nodes[node_idx];
        // An operand list: a custom kernel's inputs, an einsum's operands.
        for (uint32_t input_node : node.operand_list_nodes) {
            push_child(input_node);
        }
        push_child(node.lhs);
        push_child(node.rhs);
        push_child(node.aux);
        push_child(node.alpha_node);
        push_child(node.beta_node);
    }

    std::unordered_map<std::string, uint32_t> tensor_input_slot_by_name;
    tensor_input_slot_by_name.reserve(expr.inputs.size());
    for (const NamedInput& input : expr.inputs) {
        if (input.kind == NamedInput::Kind::Tensor) {
            tensor_input_slot_by_name.emplace(input.name, input.slot);
        }
    }

    std::vector<std::string> filtered;
    filtered.reserve(input_names.size());
    std::unordered_set<std::string> seen_inputs;
    for (const std::string& input_name : input_names) {
        if (!seen_inputs.insert(input_name).second) {
            throw std::runtime_error("FusedEquation reachability query received duplicate input name: " + input_name);
        }

        auto slot_it = tensor_input_slot_by_name.find(input_name);
        if (slot_it == tensor_input_slot_by_name.end()) {
            throw std::runtime_error("FusedEquation reachability query requested unknown tensor input: " + input_name);
        }

        const uint32_t slot = slot_it->second;
        bool reaches = false;
        for (uint32_t node_idx = 0; node_idx < expr.nodes.size(); ++node_idx) {
            const ExprNode& node = expr.nodes[node_idx];
            if (node.op == ExprOp::INPUT && node.input_slot == slot && reaches_selected_output[node_idx]) {
                reaches = true;
                break;
            }
        }

        if (reaches) {
            filtered.push_back(input_name);
        }
    }

    return filtered;
}

std::vector<uint64_t> FusedEquation::getOutputShape(const Tensor& input) const {
    if (outputs_template.outputs.size() != 1) {
        throw std::runtime_error(
            "FusedEquation::getOutputShape was called for an equation with multiple final outputs. "
            "Use getOutputShapes(...) instead.");
    }

    const auto tensor_inputs = externalRootTensorInputs(root_inputs, backward_config);
    if (tensor_inputs.size() != 1) {
        throw std::runtime_error("FusedEquation::getOutputShape was passed a single tensor input, but this equation requires " +
                                 std::to_string(tensor_inputs.size()) +
                                 " tensor inputs. Pass a dict of name -> Tensor to getOutputShape(...).");
    }

    std::unordered_map<std::string, Tensor> input_map = {
        {tensor_inputs[0]->name, input},
    };

    return getOutputShape(input_map);
}

std::vector<uint64_t> FusedEquation::getOutputShape(const std::unordered_map<std::string, Tensor>& inputs) const {
    if (outputs_template.outputs.size() != 1) {
        throw std::runtime_error(
            "FusedEquation::getOutputShape was called for an equation with multiple final outputs. "
            "Use getOutputShapes(...) instead.");
    }

    if (externalRootTensorInputCount(root_inputs, backward_config) != inputs.size()) {
        throw std::runtime_error("FusedEquation::getOutputShape was passed " + to_string(inputs.size()) +
                                 " tensor inputs, but this equation requires " +
                                 std::to_string(externalRootTensorInputCount(root_inputs, backward_config)) +
                                 " tensor inputs. Pass a dict of name -> Tensor to getOutputShape(...).");
    }

    std::unordered_map<std::string, std::vector<uint64_t>> output_shapes = getOutputShapes(inputs);
    THOR_THROW_IF_FALSE(output_shapes.size() == 1);
    return output_shapes.begin()->second;
}

std::unordered_map<std::string, std::vector<uint64_t>> FusedEquation::getOutputShapes(const Tensor& input) const {
    const auto tensor_inputs = externalRootTensorInputs(root_inputs, backward_config);
    if (tensor_inputs.size() != 1) {
        throw std::runtime_error("FusedEquation::getOutputShapes was passed a single tensor input, but this equation requires " +
                                 std::to_string(tensor_inputs.size()) +
                                 " tensor inputs. Pass a dict of name -> Tensor to getOutputShapes(...).");
    }

    std::unordered_map<std::string, Tensor> input_map = {
        {tensor_inputs[0]->name, input},
    };

    return getOutputShapes(input_map);
}

std::unordered_map<std::string, std::vector<uint64_t>> FusedEquation::getOutputShapes(
    const std::unordered_map<std::string, Tensor>& inputs) const {
    return getOutputShapes(inputs, {});
}

std::unordered_map<std::string, std::vector<uint64_t>> FusedEquation::getOutputShapes(
    const std::unordered_map<std::string, Tensor>& inputs,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs) const {
    // A backward equation's public outputs are gradients with respect to original
    // forward tensor inputs. Their shapes are therefore fixed by those wrt tensors
    // and do not depend on any retained forward intermediates needed to execute the
    // VJP. In particular, shape inference must not specialize/stamp the backward
    // graph and thereby demand hidden __thor_saved_forward_value_* inputs.
    if (backward_config.has_value()) {
        std::unordered_map<std::string, std::vector<uint64_t>> output_shapes;
        output_shapes.reserve(backward_config->wrt_names.size());
        for (const std::string& wrt_name : backward_config->wrt_names) {
            auto input_it = inputs.find(wrt_name);
            if (input_it == inputs.end()) {
                throw std::runtime_error(
                    "Missing forward tensor input required for backward output shape inference: " + wrt_name);
            }
            output_shapes.emplace(wrt_name + "_grad", input_it->second.getDimensions());
        }
        return output_shapes;
    }

    std::unordered_map<uint32_t, RuntimeInputValue> root_values = bindRootInputsForCompilation(inputs, {}, tensor_scalar_inputs);
    if (root_values.empty()) {
        throw std::runtime_error("FusedEquation::getOutputShapes requires at least one bound root input.");
    }

    if (outputs_template.isConditional()) {
        const PhysicalConditionalOutputs& conditional = *outputs_template.conditional;
        FusedEquation predicate_equation = FusedEquation::compileWithOptions(conditional.predicate, device_num, use_fast_math);
        FusedEquation then_equation = FusedEquation::compileWithOptions(conditional.then_branch, device_num, use_fast_math);
        FusedEquation else_equation = FusedEquation::compileWithOptions(conditional.else_branch, device_num, use_fast_math);

        const auto predicate_shapes = predicate_equation.getOutputShapes(
            filterTensorInputsForOutputs(conditional.predicate, inputs),
            filterTensorScalarInputsForOutputs(conditional.predicate, tensor_scalar_inputs));
        if (predicate_shapes.size() != 1 || numelFromDims(predicate_shapes.begin()->second) != 1) {
            throw std::runtime_error("Conditional output shape inference requires a scalar predicate output.");
        }

        const auto then_shapes = then_equation.getOutputShapes(
            filterTensorInputsForOutputs(conditional.then_branch, inputs),
            filterTensorScalarInputsForOutputs(conditional.then_branch, tensor_scalar_inputs));
        const auto else_shapes = else_equation.getOutputShapes(
            filterTensorInputsForOutputs(conditional.else_branch, inputs),
            filterTensorScalarInputsForOutputs(conditional.else_branch, tensor_scalar_inputs));

        std::unordered_map<std::string, std::vector<uint64_t>> output_shapes;
        output_shapes.reserve(outputs_template.outputs.size());
        for (const NamedOutput& output : outputs_template.outputs) {
            auto then_it = then_shapes.find(output.name);
            auto else_it = else_shapes.find(output.name);
            if (then_it == then_shapes.end() || else_it == else_shapes.end()) {
                throw std::runtime_error("Conditional output shape inference did not produce named output '" + output.name + "' in both branches.");
            }
            if (then_it->second != else_it->second) {
                throw std::runtime_error("Conditional output shape mismatch for '" + output.name + "': then branch inferred " +
                                         dimsToString(then_it->second) + ", else branch inferred " + dimsToString(else_it->second) + ".");
            }
            output_shapes.emplace(output.name, then_it->second);
        }
        return output_shapes;
    }

    std::shared_ptr<CompiledOutputs> compiled_outputs = compileForRootValues(root_values);

    std::unordered_map<uint32_t, std::vector<uint64_t>> value_dims;
    value_dims.reserve(root_values.size() + compiled_outputs->stages.size());

    for (const auto& [value_id, value] : root_values) {
        value_dims.emplace(value_id, runtimeInputDims(value));
    }
    applyAvailableValueAliases(compiled_outputs->value_aliases, value_dims);

    for (const CompiledExecutionStage& stage : compiled_outputs->stages) {
        std::vector<std::vector<uint64_t>> stage_input_dims;
        stage_input_dims.reserve(stage.input_value_ids.size());

        for (uint32_t value_id : stage.input_value_ids) {
            auto it = value_dims.find(value_id);
            if (it == value_dims.end()) {
                throw std::runtime_error("Missing input shape for staged output-shape inference.");
            }
            stage_input_dims.push_back(it->second);
        }

        if (stage.payload == nullptr) {
            throw std::runtime_error("Missing compiled " + executionStageKindName(stage.kind) + " stage.");
        }
        stage.payload->checkStageArity(stage);
        for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
            value_dims[stage.outputs[output_idx].value_id] = resolveOutputDimsForStageOutput(stage, output_idx, stage_input_dims);
        }
        applyAvailableValueAliases(compiled_outputs->value_aliases, value_dims);
    }

    applyAvailableValueAliases(compiled_outputs->value_aliases, value_dims);

    std::unordered_map<std::string, std::vector<uint64_t>> final_output_shapes;
    final_output_shapes.reserve(compiled_outputs->final_outputs.size());

    for (const CompiledStageOutput& final_output : compiled_outputs->final_outputs) {
        auto it = value_dims.find(final_output.value_id);
        if (it == value_dims.end()) {
            throw std::runtime_error("Missing final output shape for output: " + final_output.name);
        }
        final_output_shapes.emplace(final_output.name, it->second);
    }

    return final_output_shapes;
}

std::unordered_map<std::string, DataType> FusedEquation::getOutputDataTypes(
    const std::unordered_map<std::string, Tensor>& inputs) const {
    return getOutputDataTypes(inputs, {});
}

std::unordered_map<std::string, DataType> FusedEquation::getOutputDataTypes(
    const std::unordered_map<std::string, Tensor>& inputs,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs) const {
    // As with getOutputShapes(), a backward equation's public outputs are gradients
    // with respect to original forward tensor inputs. Their public dtypes can be
    // determined from those wrt tensors (plus any explicit preferred gradient-buffer
    // dtype) without specializing the executable VJP or binding retained forward
    // intermediates. This is especially important for conditional backward, whose
    // predicate and branch-local primal values are supplied by the linked real forward.
    if (backward_config.has_value()) {
        std::unordered_map<std::string, DataType> output_dtypes;
        output_dtypes.reserve(backward_config->wrt_names.size());
        for (const std::string& wrt_name : backward_config->wrt_names) {
            auto input_it = inputs.find(wrt_name);
            if (input_it == inputs.end()) {
                throw std::runtime_error(
                    "Missing forward tensor input required for backward output dtype inference: " + wrt_name);
            }
            const std::optional<DataType> preferred_dtype =
                preferredBackwardGradBufferDType(backward_config.value(), wrt_name);
            output_dtypes.emplace(
                wrt_name + "_grad", preferred_dtype.has_value() ? preferred_dtype.value() : input_it->second.getDataType());
        }
        return output_dtypes;
    }

    std::unordered_map<uint32_t, RuntimeInputValue> root_values =
        bindRootInputsForCompilation(inputs, {}, tensor_scalar_inputs);
    if (root_values.empty()) {
        throw std::runtime_error("FusedEquation::getOutputDataTypes requires at least one bound root input.");
    }

    if (outputs_template.isConditional()) {
        const PhysicalConditionalOutputs& conditional = *outputs_template.conditional;
        FusedEquation predicate_equation = FusedEquation::compileWithOptions(conditional.predicate, device_num, use_fast_math);
        FusedEquation then_equation = FusedEquation::compileWithOptions(conditional.then_branch, device_num, use_fast_math);
        FusedEquation else_equation = FusedEquation::compileWithOptions(conditional.else_branch, device_num, use_fast_math);

        const auto predicate_dtypes = predicate_equation.getOutputDataTypes(
            filterTensorInputsForOutputs(conditional.predicate, inputs),
            filterTensorScalarInputsForOutputs(conditional.predicate, tensor_scalar_inputs));
        if (predicate_dtypes.size() != 1 || predicate_dtypes.begin()->second != DataType::BOOLEAN) {
            throw std::runtime_error("Conditional output dtype inference requires a BOOLEAN predicate output.");
        }

        const auto then_dtypes = then_equation.getOutputDataTypes(
            filterTensorInputsForOutputs(conditional.then_branch, inputs),
            filterTensorScalarInputsForOutputs(conditional.then_branch, tensor_scalar_inputs));
        const auto else_dtypes = else_equation.getOutputDataTypes(
            filterTensorInputsForOutputs(conditional.else_branch, inputs),
            filterTensorScalarInputsForOutputs(conditional.else_branch, tensor_scalar_inputs));

        std::unordered_map<std::string, DataType> output_dtypes;
        output_dtypes.reserve(outputs_template.outputs.size());
        for (const NamedOutput& output : outputs_template.outputs) {
            auto then_it = then_dtypes.find(output.name);
            auto else_it = else_dtypes.find(output.name);
            if (then_it == then_dtypes.end() || else_it == else_dtypes.end()) {
                throw std::runtime_error("Conditional output dtype inference did not produce named output '" + output.name + "' in both branches.");
            }
            if (then_it->second != else_it->second) {
                throw std::runtime_error(
                    "Conditional output dtype mismatch for '" + output.name + "': then branch inferred " +
                    TensorDescriptor::getElementTypeName(then_it->second) + ", else branch inferred " +
                    TensorDescriptor::getElementTypeName(else_it->second) + ".");
            }
            output_dtypes.emplace(output.name, then_it->second);
        }
        return output_dtypes;
    }

    std::shared_ptr<CompiledOutputs> compiled_outputs = compileForRootValues(root_values);

    std::unordered_map<uint32_t, DataType> value_dtypes;
    value_dtypes.reserve(root_values.size() + compiled_outputs->stages.size());

    for (const auto& [value_id, value] : root_values) {
        value_dtypes.emplace(value_id, runtimeInputDType(value));
    }
    applyAvailableValueAliases(compiled_outputs->value_aliases, value_dtypes);

    for (const CompiledExecutionStage& stage : compiled_outputs->stages) {
        for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
            value_dtypes[stage.outputs[output_idx].value_id] = stage.outputDType(output_idx);
        }
        applyAvailableValueAliases(compiled_outputs->value_aliases, value_dtypes);
    }

    applyAvailableValueAliases(compiled_outputs->value_aliases, value_dtypes);

    std::unordered_map<std::string, DataType> final_output_dtypes;
    final_output_dtypes.reserve(compiled_outputs->final_outputs.size());

    for (const CompiledStageOutput& final_output : compiled_outputs->final_outputs) {
        auto it = value_dtypes.find(final_output.value_id);
        if (it == value_dtypes.end()) {
            throw std::runtime_error("Missing final output dtype for output: " + final_output.name);
        }
        final_output_dtypes.emplace(final_output.name, it->second);
    }

    return final_output_dtypes;
}

EquationSignature FusedEquation::buildSignature(uint32_t num_inputs, int device_num, bool use_fast_math) {
    cudaDeviceProp prop{};
    cudaError_t cuda_status = cudaGetDeviceProperties(&prop, device_num);
    if (cuda_status != cudaSuccess) {
        throw std::runtime_error(std::string("cudaGetDeviceProperties failed: ") + cudaGetErrorString(cuda_status));
    }

    EquationSignature sig{};
    sig.num_inputs = num_inputs;
    sig.sm_major = prop.major;
    sig.sm_minor = prop.minor;
    sig.device_num = device_num;
    sig.use_fast_math = use_fast_math;
    sig.stochastic_rounding = thor::rounding::stochasticRoundingSetting();
    return sig;
}

PhysicalOutputs FusedEquation::buildShapeSpecializedOutputs(const std::unordered_map<uint32_t, RuntimeInputValue>& root_values) const {
    if (!backward_config.has_value()) {
        return outputs_template;
    }
    // A standalone backward at its tensors' shapes. A value of the real forward that only the shapes decide it reads (a
    // direct N-d convolution's result or kept sums, where its gradient takes the derivative there) is not an input of the template,
    // so requiresForwardExecutionForBackward() did not show it: refused here, as stamp() refuses the others.
    const auto standalone = [this](BackwardBuildResult built) {
        for (const ForwardValueRequirement& requirement : built.forward_value_requirements) {
            const bool in_template =
                std::any_of(root_inputs.begin(), root_inputs.end(), [&](const NamedInput& input) { return input.name == requirement.backward_input_name; });
            if (requirement.kind != ForwardValueRequirementKind::ConditionalPredicate && !in_template) {
                throwMissingBackwardSavedForwardInput(requirement.backward_input_name);
            }
        }
        return std::move(built.outputs);
    };

    if (backward_config->forward_outputs_template.isConditional()) {
        const std::unordered_map<std::string, RuntimeInputValue> values_by_name =
            runtimeInputValuesByName(root_inputs, root_values);

        PhysicalOutputs resolved_forward_outputs = clonePhysicalOutputsTree(backward_config->forward_outputs_template);
        PhysicalOutputs dtype_resolved_forward_outputs = clonePhysicalOutputsTree(backward_config->forward_outputs_template);
        resolvePhysicalOutputsTreeDTypesInPlace(dtype_resolved_forward_outputs, values_by_name);
        optimizePhysicalOutputsTreeGemmPatternsInPlace(
            resolved_forward_outputs, dtype_resolved_forward_outputs, values_by_name);
        resolvePhysicalOutputsTreeDTypesInPlace(resolved_forward_outputs, values_by_name);

        std::unordered_map<std::string, std::vector<uint64_t>> forward_input_dims;
        forward_input_dims.reserve(backward_config->forward_outputs_template.expr->inputs.size());
        for (const NamedInput& input : backward_config->forward_outputs_template.expr->inputs) {
            auto value_it = values_by_name.find(input.name);
            if (value_it == values_by_name.end()) {
                throw std::runtime_error(
                    "Backward equation root inputs do not contain required conditional forward input: " + input.name);
            }
            forward_input_dims.emplace(input.name, runtimeInputDims(value_it->second));
        }

        if (backward_config->upstream_input_names_by_output.has_value()) {
            std::unordered_map<std::string, DataType> upstream_input_dtypes_by_output;
            upstream_input_dtypes_by_output.reserve(backward_config->upstream_input_names_by_output->size());
            for (const auto& [output_name, upstream_input_name] : backward_config->upstream_input_names_by_output.value()) {
                auto value_it = values_by_name.find(upstream_input_name);
                if (value_it == values_by_name.end()) {
                    throw std::runtime_error(
                        "Backward equation root inputs do not contain upstream gradient input: " + upstream_input_name);
                }
                upstream_input_dtypes_by_output.emplace(output_name, runtimeInputDType(value_it->second));
            }

            return buildBackwardOutputsWithForwardValueRequirements(
                       resolved_forward_outputs,
                       backward_config->wrt_names,
                       backward_config->upstream_input_names_by_output.value(),
                       upstream_input_dtypes_by_output,
                       forward_input_dims,
                       backward_config->accumulate_grad_outputs)
                .outputs;
        }

        return buildBackwardOutputsWithForwardValueRequirements(resolved_forward_outputs,
                                                                backward_config->wrt_names,
                                                                std::nullopt,
                                                                forward_input_dims,
                                                                backward_config->accumulate_grad_outputs)
            .outputs;
    }

    // Resolve the forward template dtypes against the actual runtime forward-input dtypes
    // before rebuilding the backward graph. Otherwise preferredGradValueDType(...) sees
    // unresolved INPUT nodes and returns empty, so terminal grad outputs can stay promoted.
    PhysicalOutputs resolved_forward_outputs = backward_config->forward_outputs_template;
    if (!resolved_forward_outputs.expr) {
        throw std::runtime_error("Backward shape specialization requires non-null forward expr.");
    }
    resolved_forward_outputs.expr = std::make_shared<PhysicalExpression>(*backward_config->forward_outputs_template.expr);

    std::vector<DataType> forward_root_input_dtypes(resolved_forward_outputs.expr->numInputs(), DataType::FP32);
    std::vector<bool> have_forward_root_input_dtype(resolved_forward_outputs.expr->numInputs(), false);

    std::unordered_map<std::string, std::vector<uint64_t>> forward_input_dims;
    forward_input_dims.reserve(resolved_forward_outputs.expr->inputs.size());

    for (const NamedInput& forward_input : resolved_forward_outputs.expr->inputs) {
        bool found_name = false;
        for (const NamedInput& root_input : root_inputs) {
            if (root_input.name != forward_input.name) {
                continue;
            }

            auto it = root_values.find(root_input.slot);
            if (it == root_values.end()) {
                throw std::runtime_error("Missing bound runtime input for backward forward-input shape specialization input: " +
                                         forward_input.name);
            }

            forward_input_dims.emplace(forward_input.name, runtimeInputDims(it->second));

            if (forward_input.slot >= forward_root_input_dtypes.size()) {
                throw std::runtime_error("Forward input slot out of range while resolving backward shape-specialized dtypes.");
            }
            forward_root_input_dtypes[forward_input.slot] = runtimeInputDType(it->second);
            have_forward_root_input_dtype[forward_input.slot] = true;

            found_name = true;
            break;
        }

        if (!found_name) {
            throw std::runtime_error("Backward equation root inputs do not contain required forward input: " + forward_input.name);
        }
    }

    for (size_t slot = 0; slot < have_forward_root_input_dtype.size(); ++slot) {
        if (!have_forward_root_input_dtype[slot]) {
            throw std::runtime_error("Missing runtime dtype for forward input slot " + std::to_string(slot) +
                                     " during backward shape specialization.");
        }
    }

    resolveOutputsDTypesInPlace(resolved_forward_outputs, forward_root_input_dtypes);

    // Lower any shape-valid matmul+add/sub patterns to GEMM before building backward.
    // This makes operator-lowered forward expressions follow the same backward path
    // as explicit GEMM expressions, preserving alpha/beta handling consistently.
    optimizeExpressionGemmPatternsInPlace(*resolved_forward_outputs.expr, root_values, resolved_forward_outputs.expr.get());

    if (backward_config->upstream_input_names_by_output.has_value()) {
        std::unordered_map<std::string, DataType> upstream_input_dtypes_by_output;
        upstream_input_dtypes_by_output.reserve(backward_config->upstream_input_names_by_output->size());
        for (const auto& [output_name, upstream_input_name] : backward_config->upstream_input_names_by_output.value()) {
            bool found_upstream_input = false;
            for (const NamedInput& root_input : root_inputs) {
                if (root_input.name != upstream_input_name) {
                    continue;
                }
                auto value_it = root_values.find(root_input.slot);
                if (value_it == root_values.end()) {
                    throw std::runtime_error("Missing bound upstream gradient input while rebuilding backward expression: " +
                                             upstream_input_name);
                }
                upstream_input_dtypes_by_output.emplace(output_name, runtimeInputDType(value_it->second));
                found_upstream_input = true;
                break;
            }
            if (!found_upstream_input) {
                throw std::runtime_error("Backward equation root inputs do not contain upstream gradient input: " +
                                         upstream_input_name);
            }
        }

        return standalone(buildBackwardOutputsWithForwardValueRequirements(resolved_forward_outputs,
                                                                           backward_config->wrt_names,
                                                                           backward_config->upstream_input_names_by_output.value(),
                                                                           upstream_input_dtypes_by_output,
                                                                           forward_input_dims,
                                                                           backward_config->accumulate_grad_outputs));
    }

    return standalone(buildBackwardOutputsWithForwardValueRequirements(resolved_forward_outputs,
                                                                       backward_config->wrt_names,
                                                                       std::nullopt,
                                                                       forward_input_dims,
                                                                       backward_config->accumulate_grad_outputs));
}

std::shared_ptr<CompiledOutputs> FusedEquation::compileForInputs(
    const std::unordered_map<std::string, Tensor>& namedInputs,
    const std::unordered_map<std::string, float>& scalarInputs,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs) const {
    if (requiresForwardExecutionForBackward()) {
        throwStandaloneBackwardRequiresForwardExecution();
    }
    std::unordered_map<uint32_t, RuntimeInputValue> root_values =
        bindRootInputsForCompilation(namedInputs, scalarInputs, tensor_scalar_inputs);

    if (root_values.empty()) {
        throw std::runtime_error("FusedEquation::compileForInputs requires at least one bound root input.");
    }

    return compileForRootValues(root_values);
}

std::shared_ptr<PreparedConvenienceRunPlan> FusedEquation::prepareConvenienceRunPlanForInputs(
    const std::unordered_map<std::string, Tensor>& namedInputs,
    const std::unordered_map<std::string, float>& scalarInputs,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs) const {
    if (requiresForwardExecutionForBackward()) {
        throwStandaloneBackwardRequiresForwardExecution();
    }
    std::unordered_map<uint32_t, RuntimeInputValue> root_values =
        bindRootInputsForCompilation(namedInputs, scalarInputs, tensor_scalar_inputs);

    if (root_values.empty()) {
        throw std::runtime_error("FusedEquation::prepareConvenienceRunPlanForInputs requires at least one bound root input.");
    }

    return prepareConvenienceRunPlan(root_values);
}

// A retained forward pre-activation is a direct Conv1D fold's or a DIRECT_CONVND's whose own stage runs (not one whose
// value is computed another way, its beta), stored by that stage, which names the node it is kept for, so the node
// need not be a public output. A POOL of overlapping max windows keeps a second value the same way: each maximum's
// place (poolKeepsPlaces).
bool fused_equation_parts::keepsPreactivationNode(const PhysicalExpression& expr, uint32_t node_idx) {
    if (node_idx >= expr.nodes.size()) return false;
    const ExprNode& node = expr.nodes[node_idx];
    return (node.op == ExprOp::DIRECT_CONV1D && node.direct_conv1d_fold) || (isDirectConvNdForwardOp(node.op) && node.beta_node == UINT32_MAX) ||
           (isPoolOp(node.op) && poolKeepsPlaces(node));
}

static bool expressionHasBiasedAttention(const PhysicalExpression& expr) {
    return std::any_of(expr.nodes.begin(), expr.nodes.end(), [](const ExprNode& node) {
        return node.op == ExprOp::ATTENTION && node.attention.has_value() && node.attention->use_bias;
    });
}

// A TRANSPOSE swaps its operand's last two axes (a rank-1 operand taken as the row [1, K] gives [K, 1]). Where one of
// the two has extent one the swap moves no bytes: the value is its operand's bytes under the transposed dimensions,
// which is a reshape. Given every node's dims (a shape-specialized compile), each such transpose becomes that reshape,
// so the planner gives it no launch of its own: as a stage's output it is a storage alias, and an output it is, is the
// storage its operand's producer writes. A transpose a stage boundary reads stays one (a matmul takes it as the
// operand's transpose flag, which costs nothing), and so does one of a strided view that is not dense (a reshape reads
// dense storage; operand_is_non_dense_view says which operands are such views). True when any transpose changed.
static bool rewriteByteFreeTransposesAsReshapes(PhysicalExpression& expr,
                                                const std::vector<std::vector<uint64_t>>& node_dims,
                                                const std::function<bool(uint32_t)>& operand_is_non_dense_view) {
    if (node_dims.size() != expr.nodes.size()) {
        throw std::runtime_error("rewriteByteFreeTransposesAsReshapes needs every node's dims.");
    }
    std::vector<bool> read_by_stage_boundary(expr.nodes.size(), false);
    for (const ExprNode& reader : expr.nodes) {
        if (!isExpressionCompilerStageBoundaryOp(reader.op)) {
            continue;
        }
        forEachNodeOperand(reader, [&](uint32_t operand) {
            if (operand < read_by_stage_boundary.size()) {
                read_by_stage_boundary[operand] = true;
            }
        });
    }

    // The swap moves no bytes when one of the two swapped axes has extent one (or the operand is a vector, taken as a
    // row). Comparing the dims alone would not do: a square matrix's transpose has its operand's dims.
    auto swapMovesNoBytes = [](const std::vector<uint64_t>& operand_dims) {
        const size_t rank = operand_dims.size();
        return rank == 1 || (rank >= 2 && (operand_dims[rank - 2] == 1 || operand_dims[rank - 1] == 1));
    };

    bool changed = false;
    for (uint32_t node_idx = 0; node_idx < expr.nodes.size(); ++node_idx) {
        const ExprNode& transpose = expr.nodes[node_idx];
        if (transpose.op != ExprOp::TRANSPOSE || read_by_stage_boundary[node_idx] || transpose.lhs >= expr.nodes.size()) {
            continue;
        }
        const std::vector<uint64_t>& operand_dims = node_dims[transpose.lhs];
        const std::vector<uint64_t>& transposed_dims = node_dims[node_idx];
        if (transposed_dims.empty() || !swapMovesNoBytes(operand_dims) || operand_is_non_dense_view(transpose.lhs)) {
            continue;
        }
        ExprNode reshape;
        reshape.op = ExprOp::RESHAPE;
        reshape.lhs = transpose.lhs;
        reshape.reshape_dims = transposed_dims;
        reshape.output_dtype = transpose.output_dtype;
        reshape.compute_dtype = transpose.compute_dtype;
        expr.nodes[node_idx] = std::move(reshape);
        changed = true;
    }
    return changed;
}

// Every node's dims in a compile, its tensor inputs' taken from the values bound to them.
static std::vector<std::vector<uint64_t>> boundNodeDims(const PhysicalExpression& expr,
                                                        const std::vector<NamedInput>& root_inputs,
                                                        const std::unordered_map<uint32_t, RuntimeInputValue>& root_values) {
    std::unordered_map<std::string, std::vector<uint64_t>> input_dims;
    for (const NamedInput& input : root_inputs) {
        auto value_it = root_values.find(input.slot);
        if (input.kind == NamedInput::Kind::Tensor && value_it != root_values.end()) {
            input_dims.emplace(input.name, runtimeInputDims(value_it->second));
        }
    }
    return autodiff_detail::inferForwardNodeDims(expr, input_dims);
}

// A node whose value is a view that is not dense, as the stamp tells a reshape's source
// (runtimeAliasLayoutKindForNode): a bound input or a strided view whose layout is not dense, seen through squeezes,
// unsqueezes and reshapes. A computed value is dense.
static bool isNonDenseView(const PhysicalExpression& expr,
                           const std::unordered_map<uint32_t, RuntimeInputValue>& root_values,
                           uint32_t node_idx) {
    const ExprNode& node = expr.nodes.at(node_idx);
    switch (node.op) {
        case ExprOp::INPUT: {
            auto value_it = root_values.find(node.input_slot);
            if (value_it == root_values.end()) {
                throw std::runtime_error("An input has no bound value to read its layout from.");
            }
            return runtimeInputIsNonDenseTensorView(value_it->second);
        }
        case ExprOp::STRIDED_VIEW:
            return node.view_strides != StridedSpan::denseStrides(node.view_dims);
        case ExprOp::SQUEEZE:
        case ExprOp::UNSQUEEZE:
        case ExprOp::RESHAPE:
            return isNonDenseView(expr, root_values, node.lhs);
        default:
            return false;
    }
}

static std::function<bool(uint32_t)> nonDenseViewTest(const PhysicalExpression& expr,
                                                      const std::unordered_map<uint32_t, RuntimeInputValue>& root_values) {
    return [&expr, &root_values](uint32_t node_idx) { return isNonDenseView(expr, root_values, node_idx); };
}

// rewriteByteFreeTransposesAsReshapes over a compile's expression, with its tensor inputs' dims taken from the values
// bound to them.
static void rewriteByteFreeTransposesForRootValues(PhysicalExpression& expr,
                                                   const std::vector<NamedInput>& root_inputs,
                                                   const std::unordered_map<uint32_t, RuntimeInputValue>& root_values) {
    if (std::none_of(expr.nodes.begin(), expr.nodes.end(), [](const ExprNode& node) { return node.op == ExprOp::TRANSPOSE; })) {
        return;
    }
    rewriteByteFreeTransposesAsReshapes(expr, boundNodeDims(expr, root_inputs, root_values), nonDenseViewTest(expr, root_values));
}

// An additive attention bias whose key-sequence (last) extent is one adds the same value to every score of a softmax
// row, so it changes neither the attention output nor anything the backward reads, and its gradient is exactly zero.
// Given every node's dims (a shape-specialized compile), each such attention takes no bias: no bias read, and no
// broadcast bias shape for cuDNN (some of which it accepts and then answers wrongly, e.g. [B, H, 1, 1] in the
// forward). The attention VJP drops the same biases (attentionVjp), so the forward's output and softmax stats and the
// backward agree. True when any attention changed.
static bool elideKeyConstantAttentionBiases(PhysicalExpression& expr, const std::vector<std::vector<uint64_t>>& node_dims) {
    if (node_dims.size() != expr.nodes.size()) {
        throw std::runtime_error("elideKeyConstantAttentionBiases needs every node's dims.");
    }
    bool changed = false;
    for (ExprNode& node : expr.nodes) {
        if (node.op != ExprOp::ATTENTION || !node.attention.has_value() || !node.attention->use_bias ||
            node.alpha_node >= expr.nodes.size()) {
            continue;
        }
        const std::vector<uint64_t>& bias_dims = node_dims[node.alpha_node];
        if (bias_dims.size() != 4 || bias_dims[3] != 1) {
            continue;
        }
        node.attention->use_bias = false;
        node.alpha_node = UINT32_MAX;
        changed = true;
    }
    return changed;
}

// elideKeyConstantAttentionBiases over a compile's expression, with its tensor inputs' dims taken from the values bound
// to them.
static void elideKeyConstantAttentionBiasesForRootValues(PhysicalExpression& expr,
                                                         const std::vector<NamedInput>& root_inputs,
                                                         const std::unordered_map<uint32_t, RuntimeInputValue>& root_values) {
    if (!expressionHasBiasedAttention(expr)) {
        return;
    }
    elideKeyConstantAttentionBiases(expr, boundNodeDims(expr, root_inputs, root_values));
}

// lowerToGeneralForms over a compile's outputs, with the tensor inputs' dims and dtypes those of the values bound to them.
static void lowerToGeneralFormsForRootValues(PhysicalOutputs& outputs,
                                             const std::vector<NamedInput>& root_inputs,
                                             const std::unordered_map<uint32_t, RuntimeInputValue>& root_values,
                                             const std::vector<DataType>& root_input_dtypes) {
    PhysicalExpression& expr = *outputs.expr;
    if (!expressionMayHaveGeneralForms(expr)) {
        return;
    }
    PhysicalOutputs resolved = outputs;
    resolved.expr = std::make_shared<PhysicalExpression>(expr);
    resolveOutputsDTypesInPlace(resolved, root_input_dtypes);
    std::vector<DataType> node_dtypes;
    node_dtypes.reserve(resolved.expr->nodes.size());
    for (const ExprNode& node : resolved.expr->nodes) {
        node_dtypes.push_back(node.output_dtype.value());
    }
    lowerToGeneralForms(expr, outputs.outputs, boundNodeDims(expr, root_inputs, root_values), node_dtypes, nonDenseViewTest(expr, root_values));
}

// A forward plan writes no output named in forward_unwritten_outputs (PhysicalOutputs); a retained value at its node is
// then retained as any other is (appendRetainedForwardOutputs, after this).
static void dropForwardUnwrittenOutputs(PhysicalOutputs& outputs) {
    if (outputs.forward_unwritten_outputs.empty()) {
        return;
    }
    std::erase_if(outputs.outputs, [&](const NamedOutput& output) { return outputs.forward_unwritten_outputs.contains(output.name); });
    if (outputs.outputs.empty()) {
        throw std::runtime_error("A forward plan writes none of its outputs: every one is marked unwritten.");
    }
    outputs.forward_unwritten_outputs.clear();
}

std::shared_ptr<CompiledOutputs> FusedEquation::compileForRootValues(
    const std::unordered_map<uint32_t, RuntimeInputValue>& root_values) const {
    if (outputs_template.isConditional()) {
        throw std::runtime_error("Graph-level conditional Outputs are stamped through their branch plans and do not expose a flat CompiledOutputs plan.");
    }
    if (root_values.empty()) {
        throw std::runtime_error("FusedEquation::compileForRootValues requires at least one bound root input.");
    }

    const RuntimeDTypeKey dtype_cache_key = makeRuntimeDTypeKey(root_inputs, root_values);
    // A transpose is planned by its operand's shape too: one that moves no bytes is a reshape
    // (rewriteByteFreeTransposesAsReshapes).
    const bool has_transpose =
        outputs_template.expr && std::any_of(outputs_template.expr->nodes.begin(),
                                             outputs_template.expr->nodes.end(),
                                             [](const ExprNode& node) { return node.op == ExprOp::TRANSPOSE; });
    // So is a biased attention: a bias constant along the key sequence is dropped (elideKeyConstantAttentionBiases).
    const bool has_biased_attention = outputs_template.expr && expressionHasBiasedAttention(*outputs_template.expr);
    // And an op that is a broadcast or a reduction at some shapes (GeneralFormLowering.h).
    const bool has_general_forms = outputs_template.expr && expressionMayHaveGeneralForms(*outputs_template.expr);
    const bool has_shape_dependent_gemm_lowering =
        (outputs_template.expr && expressionHasPotentialGemmLoweringPattern(*outputs_template.expr)) ||
        !retained_forward_preactivation_node_indices.empty();

    if (!backward_config.has_value() && !has_shape_dependent_gemm_lowering && !has_transpose && !has_biased_attention &&
        !has_general_forms) {
        std::shared_ptr<CompiledOutputs> cached_compiled_outputs;
        if (compiled_outputs_runtime_cache->tryGet(dtype_cache_key, cached_compiled_outputs)) {
            return cached_compiled_outputs;
        }

        PhysicalOutputs resolved_outputs = outputs_template;
        resolved_outputs.expr = std::make_shared<PhysicalExpression>(*outputs_template.expr);
        dropForwardUnwrittenOutputs(resolved_outputs);
        appendRetainedForwardOutputs(resolved_outputs, retained_forward_value_node_indices);
        resolveOutputsDTypesInPlace(resolved_outputs, dtype_cache_key.root_input_dtypes);

        std::shared_ptr<CompiledOutputs> compiled_outputs = EquationCompiler::compile(resolved_outputs, base_signature, true);
        compiled_outputs_runtime_cache->put(dtype_cache_key, compiled_outputs);
        return compiled_outputs;
    }

    const RuntimeShapeKey shape_cache_key = makeRuntimeShapeKey(root_inputs, root_values);
    std::shared_ptr<CompiledOutputs> cached_compiled_outputs;
    if (compiled_outputs_shape_cache->tryGet(shape_cache_key, cached_compiled_outputs)) {
        return cached_compiled_outputs;
    }

    PhysicalOutputs resolved_outputs = backward_config.has_value() ? buildShapeSpecializedOutputs(root_values) : outputs_template;
    resolved_outputs.expr = std::make_shared<PhysicalExpression>(*resolved_outputs.expr);
    if (!backward_config.has_value()) {
        dropForwardUnwrittenOutputs(resolved_outputs);
        appendRetainedForwardOutputs(resolved_outputs, retained_forward_value_node_indices);
    }

    // For backward equations, buildShapeSpecializedOutputs() already rebuilt the backward graph
    // from a shape-specialized, GEMM-lowered forward expression. Running the generic whole-expression
    // GEMM optimization pass again on the full multi-output backward graph can force unrelated output
    // branches through one global shape-inference walk.
    if (!backward_config.has_value()) {
        // GEMM lowering must distinguish a node's logical value dtype from the
        // materialized dtype of a direct runtime input.  Resolve a parallel dtype
        // view rather than the expression being rewritten: resolving the original
        // first would populate pointwise compute dtypes on ADD/SUB nodes and hide an
        // explicitly requested MATMUL compute mode such as TF32 during lowering.
        PhysicalOutputs dtype_resolved_outputs = resolved_outputs;
        dtype_resolved_outputs.expr = std::make_shared<PhysicalExpression>(*resolved_outputs.expr);
        resolveOutputsDTypesInPlace(dtype_resolved_outputs, dtype_cache_key.root_input_dtypes);
        const std::unordered_set<uint32_t> retained_forward_nodes(retained_forward_value_node_indices.begin(),
                                                                  retained_forward_value_node_indices.end());
        optimizeExpressionGemmPatternsInPlace(*resolved_outputs.expr,
                                              root_values,
                                              dtype_resolved_outputs.expr.get(),
                                              retained_forward_nodes.empty() ? nullptr : &retained_forward_nodes);

        // A direct Conv1D fold or a direct convNd stores its pre-activation beside its output, and a pooling of
        // overlapping max windows its maxima's places, for each node named here.
        for (uint32_t node_idx : retained_forward_preactivation_node_indices) {
            if (node_idx >= resolved_outputs.expr->nodes.size() || !keepsPreactivationNode(*resolved_outputs.expr, node_idx)) {
                throw std::runtime_error(
                    "A retained pre-activation must name a direct Conv1D fold, a direct convNd or an overlapping max pooling node.");
            }
            ExprNode& fold = resolved_outputs.expr->nodes[node_idx];
            if (isPoolOp(fold.op)) {
                fold.pool_keeps_places = true;
                fold.pool_places_node = node_idx;
                continue;
            }
            fold.direct_conv1d_fold_preactivation = true;
            fold.direct_conv1d_fold_preactivation_node = node_idx;
        }
    }

    elideKeyConstantAttentionBiasesForRootValues(*resolved_outputs.expr, root_inputs, root_values);
    rewriteByteFreeTransposesForRootValues(*resolved_outputs.expr, root_inputs, root_values);
    lowerToGeneralFormsForRootValues(resolved_outputs, root_inputs, root_values, dtype_cache_key.root_input_dtypes);
    resolveOutputsDTypesInPlace(resolved_outputs, dtype_cache_key.root_input_dtypes);

    std::shared_ptr<CompiledOutputs> compiled_outputs = EquationCompiler::compile(resolved_outputs, base_signature, true);
    compiled_outputs_shape_cache->put(shape_cache_key, compiled_outputs);
    return compiled_outputs;
}

std::shared_ptr<PreparedConvenienceRunPlan> FusedEquation::prepareConvenienceRunPlan(
    const std::unordered_map<uint32_t, RuntimeInputValue>& root_values) const {
    if (outputs_template.isConditional()) {
        throw std::runtime_error("FusedEquation::run convenience path does not support graph-level conditional Outputs; use stamp(...).run().");
    }
    if (root_values.empty()) {
        throw std::runtime_error("FusedEquation::prepareConvenienceRunPlan requires at least one bound root input.");
    }

    const RuntimeShapeKey cache_key = makeRuntimeShapeKey(root_inputs, root_values);

    std::shared_ptr<PreparedConvenienceRunPlan> cached_plan;
    if (convenience_run_plan_cache->tryGet(cache_key, cached_plan)) {
        return cached_plan;
    }

    const std::shared_ptr<CompiledOutputs> compiled_outputs = compileForRootValues(root_values);

    std::unordered_map<uint32_t, RuntimeInputValue> available_values = root_values;
    applyAvailableValueAliases(compiled_outputs->value_aliases, available_values);

    auto plan = std::make_shared<PreparedConvenienceRunPlan>();
    plan->compiled_outputs = compiled_outputs;

    std::unordered_set<uint32_t> alias_value_ids;
    for (const CompiledValueAlias& alias : compiled_outputs->value_aliases) {
        alias_value_ids.insert(alias.value_id);
    }
    if (std::any_of(compiled_outputs->final_outputs.begin(),
                    compiled_outputs->final_outputs.end(),
                    [&](const CompiledStageOutput& output) { return alias_value_ids.contains(output.value_id); })) {
        plan->runs_through_stamped_plan = true;
        convenience_run_plan_cache->put(cache_key, plan);
        return plan;
    }
    plan->stages.reserve(compiled_outputs->stages.size());

    const auto effectiveRequestedOutputShapes = defaultBackwardRequestedOutputShapes(backward_config, root_inputs, root_values, {});

    std::unordered_set<std::string> expected_output_names;

    for (const CompiledExecutionStage& stage : compiled_outputs->stages) {
        if (stage.kind != CompiledExecutionStage::Kind::FusedKernel) {
            throw std::runtime_error("FusedEquation::run only supports fused-kernel stages, but found stage kind: " +
                                     executionStageKindName(stage.kind) + ". Use stamp(...).run() for staged expressions.");
        }

        applyAvailableValueAliases(compiled_outputs->value_aliases, available_values);

        std::vector<RuntimeInputValue> ordered_inputs;
        ordered_inputs.reserve(stage.input_value_ids.size());
        for (uint32_t value_id : stage.input_value_ids) {
            auto it = available_values.find(value_id);
            if (it == available_values.end()) {
                throw std::runtime_error(
                    "FusedEquation::run encountered a stage that depends on a non-root intermediate tensor. "
                    "Use stamp(...).run() for expressions requiring staged intermediates.");
            }
            ordered_inputs.push_back(it->second);
        }

        PreparedConvenienceRunStage prepared_stage;

        std::vector<uint64_t> resolved_output_dims;
        const bool requires_broadcast = fusedStageRequiresBroadcastLaunch(
            stage, ordered_inputs, effectiveRequestedOutputShapes, backward_config.has_value(), resolved_output_dims);

        if (!requires_broadcast) {
            if (!stage.flat) {
                throw std::runtime_error("FusedEquation::run found a flat fused stage with no compiled kernel.");
            }

            prepared_stage.expected_output_dims.resize(stage.outputs.size());
            for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
                std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, output_idx, ordered_inputs);
                auto requested_it = effectiveRequestedOutputShapes.find(stage.outputs[output_idx].name);
                if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
                    if (!(ordered_inputs.empty() && output_dims.empty())) {
                        verifyRequestedOutputLayout(requested_it->second, output_dims);
                    }
                    output_dims = requested_it->second;
                }
                prepared_stage.expected_output_dims[output_idx] = std::move(output_dims);
            }

            prepared_stage.compiled_equation =
                selectFlatCompiledEquation(stage, compiled_outputs->signature, maxNumel(prepared_stage.expected_output_dims));
        } else {
            std::vector<ResolvedBroadcastGroup> groups = buildResolvedBroadcastGroups(stage, ordered_inputs);
            if (groups.empty()) {
                throw std::runtime_error("FusedEquation::run expected at least one broadcast group.");
            }

            std::vector<SpecializedBroadcastGroup> specialized_groups;
            specialized_groups.reserve(groups.size());

            prepared_stage.expected_output_dims.resize(stage.outputs.size());

            for (const ResolvedBroadcastGroup& group : groups) {
                specialized_groups.push_back(group.specialized);

                for (uint32_t output_idx : group.specialized.output_indices) {
                    if (output_idx >= prepared_stage.expected_output_dims.size()) {
                        throw std::runtime_error("Broadcast group output index out of range.");
                    }
                    std::vector<uint64_t> output_dims =
                        stage.outputs[output_idx].materialized_layout == MaterializedTensorLayout::Transposed
                            ? resolveOutputDimsForStageOutput(stage, output_idx, ordered_inputs)
                            : group.specialized.output_dims;
                    auto requested_it = effectiveRequestedOutputShapes.find(stage.outputs[output_idx].name);
                    if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
                        if (!(ordered_inputs.empty() && output_dims.empty())) {
                            verifyRequestedOutputLayout(requested_it->second, output_dims);
                        }
                        output_dims = requested_it->second;
                    }
                    prepared_stage.expected_output_dims[output_idx] = std::move(output_dims);
                }
            }

            prepared_stage.compiled_equation =
                EquationCompiler::compileSpecializedBroadcastStage(stage, compiled_outputs->signature, specialized_groups);
        }

        for (const auto& stage_output : stage.outputs) {
            if (expected_output_names.insert(stage_output.name).second) {
                plan->expected_output_names_in_order.push_back(stage_output.name);
            }
        }

        plan->stages.push_back(std::move(prepared_stage));
    }

    convenience_run_plan_cache->put(cache_key, plan);
    return plan;
}

FusedEquation FusedEquation::compile(const PhysicalOutputs& outputs, int device_num) {
    return compileWithOptions(outputs, device_num, false);
}

FusedEquation FusedEquation::compileWithOptions(const PhysicalOutputs& outputs, int device_num, bool use_fast_math) {
    if (device_num < 0) {
        throw std::runtime_error("FusedEquation::compile requires device_num >= 0.");
    }

    if (!outputs.expr) {
        throw std::runtime_error("FusedEquation::compile requires non-null PhysicalOutputs.expr.");
    }

    if (outputs.outputs.empty()) {
        throw std::runtime_error("FusedEquation::compile requires at least one named output.");
    }

    int device_count = 0;
    cudaError_t cuda_status = cudaGetDeviceCount(&device_count);
    if (cuda_status != cudaSuccess) {
        throw std::runtime_error(std::string("cudaGetDeviceCount failed: ") + cudaGetErrorString(cuda_status));
    }

    if (device_num >= device_count) {
        throw std::runtime_error("FusedEquation::compile device_num is out of range.");
    }

    const EquationSignature base_signature = buildSignature(outputs.expr->numInputs(), device_num, use_fast_math);
    return FusedEquation(outputs, device_num, use_fast_math, base_signature);
}

FusedEquation FusedEquation::compileWithOptions(const PhysicalExpression& expr,
                                                     int device_num,
                                                     bool use_fast_math) {
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("FusedEquation::compile PhysicalExpression output_node is out of range.");
    }

    PhysicalOutputs outputs;
    outputs.expr = std::make_shared<PhysicalExpression>(expr);
    outputs.outputs.push_back(NamedOutput{
        .name = "output",
        .node_idx = expr.output_node,
    });

    return compileWithOptions(outputs, device_num, use_fast_math);
}

FusedEquation FusedEquation::compile(const PhysicalExpression& expr, int device_num) {
    return compileWithOptions(expr, device_num, false);
}

static void retainConditionalForwardInputsForBackwardSpecialization(PhysicalOutputs& backward_outputs,
                                                                    const PhysicalOutputs& forward_outputs) {
    if (!forward_outputs.isConditional()) {
        return;
    }
    if (!backward_outputs.expr || !forward_outputs.expr) {
        throw std::runtime_error(
            "Conditional deferred backward specialization requires non-null forward and backward expression metadata.");
    }

    for (const NamedInput& forward_input : forward_outputs.expr->inputs) {
        auto existing = std::find_if(backward_outputs.expr->inputs.begin(),
                                     backward_outputs.expr->inputs.end(),
                                     [&](const NamedInput& input) { return input.name == forward_input.name; });
        if (existing != backward_outputs.expr->inputs.end()) {
            if (existing->kind != forward_input.kind) {
                throw std::runtime_error(
                    "Conditional deferred backward input kind mismatch for forward input: " + forward_input.name);
            }
            continue;
        }

        backward_outputs.expr->inputs.push_back(
            NamedInput{forward_input.name, static_cast<uint32_t>(backward_outputs.expr->inputs.size()), forward_input.kind});
    }
}

FusedEquation FusedEquation::backwardEquationFor(
    PhysicalOutputs backward_outputs,
    const std::vector<std::string>& wrt_names,
    const std::optional<std::unordered_map<std::string, std::string>>& upstream_input_names_by_output,
    bool accumulate_grad_outputs) const {
    retainConditionalForwardInputsForBackwardSpecialization(backward_outputs, outputs_template);
    const bool requires_real_forward_execution =
        physicalOutputsRequireLinkedForwardExecution(backward_outputs) ||
        forwardStatefulOpParticipatesInRequestedVjp(outputs_template, wrt_names, upstream_input_names_by_output);
    const EquationSignature backward_signature = buildSignature(backward_outputs.expr->numInputs(), device_num, use_fast_math);
    std::vector<std::string> backward_wrt_names = inferBackwardWrtNamesFromOutputs(backward_outputs);
    return FusedEquation(std::move(backward_outputs),
                         device_num,
                         use_fast_math,
                         backward_signature,
                         BackwardEquationConfig{
                             .forward_outputs_template = outputs_template,
                             .wrt_names = std::move(backward_wrt_names),
                             .upstream_input_names_by_output = upstream_input_names_by_output,
                             .accumulate_grad_outputs = accumulate_grad_outputs,
                             .requires_real_forward_execution = requires_real_forward_execution,
                         });
}

FusedEquation FusedEquation::compileBackward(const std::vector<std::string>& wrt_names,
                                             const std::optional<std::string>& upstream_input_name,
                                             bool accumulate_grad_outputs) const {
    const std::optional<std::unordered_map<std::string, std::string>> upstream_input_names_by_output =
        upstream_input_name.has_value()
            ? std::optional<std::unordered_map<std::string, std::string>>(
                  std::unordered_map<std::string, std::string>{{outputs_template.outputs[0].name, upstream_input_name.value()}})
            : std::nullopt;
    return backwardEquationFor(
        buildDeferredShapeBackwardOutputsTemplate(outputs_template, wrt_names, upstream_input_name, accumulate_grad_outputs),
        wrt_names,
        upstream_input_names_by_output,
        accumulate_grad_outputs);
}

FusedEquation FusedEquation::compileBackward(const std::vector<std::string>& wrt_names,
                                             const std::unordered_map<std::string, std::string>& upstream_input_names_by_output,
                                             bool accumulate_grad_outputs) const {
    return backwardEquationFor(
        buildDeferredShapeBackwardOutputsTemplate(outputs_template, wrt_names, upstream_input_names_by_output, accumulate_grad_outputs),
        wrt_names,
        upstream_input_names_by_output,
        accumulate_grad_outputs);
}

bool FusedEquation::resolveLayout(std::vector<Tensor>& inputs, std::vector<uint64_t>& outputDimensions) {
    if (inputs.empty()) {
        outputDimensions.clear();
        return false;
    }

    std::vector<std::vector<uint64_t>> originalInputDimensions;
    originalInputDimensions.reserve(inputs.size());
    for (const Tensor& input : inputs) {
        originalInputDimensions.push_back(input.getDimensions());
    }

    uint64_t maxRank = 0;
    for (const Tensor& input : inputs) {
        const std::vector<uint64_t>& dims = input.getDimensions();
        if (dims.empty())
            throw std::runtime_error("Input tensor has 0 dimensions, which is not supported.");
        maxRank = std::max<uint64_t>(maxRank, dims.size());
    }

    for (Tensor& input : inputs) {
        const std::vector<uint64_t>& oldDims = input.getDimensions();
        if (oldDims.size() == maxRank)
            continue;

        std::vector<uint64_t> paddedDims(maxRank - oldDims.size(), 1);
        paddedDims.insert(paddedDims.end(), oldDims.begin(), oldDims.end());
        input.reshape(paddedDims);
    }

    outputDimensions.clear();
    outputDimensions.assign(maxRank, 1);

    for (uint64_t axis = 0; axis < maxRank; ++axis) {
        uint64_t resolvedDim = 1;

        for (const Tensor& input : inputs) {
            const std::vector<uint64_t>& dims = input.getDimensions();
            uint64_t dim = dims[axis];

            if (dim == 1) {
                continue;
            }

            if (resolvedDim == 1) {
                resolvedDim = dim;
            } else if (resolvedDim != dim) {
                std::ostringstream err;
                err << "Input tensors are not broadcast-compatible at axis " << axis << ". "
                    << "Encountered dimension " << resolvedDim << " and dimension " << dim << ". "
                    << "Input shapes: ";
                for (size_t i = 0; i < inputs.size(); ++i) {
                    const std::vector<uint64_t>& inDims = originalInputDimensions[i];
                    err << "[";
                    for (size_t j = 0; j < inDims.size(); ++j) {
                        err << inDims[j];
                        if (j + 1 < inDims.size())
                            err << ", ";
                    }
                    err << "]";
                    if (i + 1 < inputs.size())
                        err << ", ";
                }
                throw std::runtime_error(err.str());
            }
        }

        outputDimensions[axis] = resolvedDim;
    }

    bool requiresBroadcast = false;
    for (const Tensor& input : inputs) {
        if (input.getDimensions() != outputDimensions) {
            requiresBroadcast = true;
            break;
        }
    }

    return requiresBroadcast;
}

std::unordered_map<uint32_t, RuntimeInputValue> FusedEquation::bindRootInputs(
    const std::unordered_map<std::string, Tensor>& namedInputs,
    const std::unordered_map<std::string, float>& scalar_inputs,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
    const std::unordered_map<std::string, Tensor>* namedOutputs) const {
    return bindRootInputValues(namedInputs, scalar_inputs, tensor_scalar_inputs, namedOutputs, false);
}

std::unordered_map<uint32_t, RuntimeInputValue> FusedEquation::bindRootInputValues(
    const std::unordered_map<std::string, Tensor>& namedInputs,
    const std::unordered_map<std::string, float>& scalar_inputs,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
    const std::unordered_map<std::string, Tensor>* namedOutputs,
    bool skip_accumulation_outputs) const {
    std::unordered_map<uint32_t, RuntimeInputValue> values;
    values.reserve(root_inputs.size());

    const std::unordered_set<std::string> accumulation_output_names = backwardAccumulationOutputNames(backward_config);

    std::unordered_set<std::string> expected_input_set;
    expected_input_set.reserve(root_inputs.size());
    std::unordered_set<std::string> expected_scalar_input_set;
    expected_scalar_input_set.reserve(root_inputs.size());
    std::unordered_set<std::string> expected_tensor_scalar_input_set;
    expected_tensor_scalar_input_set.reserve(root_inputs.size());

    for (const NamedInput& input : root_inputs) {
        if (accumulation_output_names.contains(input.name)) {
            if (namedOutputs != nullptr) {
                auto output_it = namedOutputs->find(input.name);
                if (output_it == namedOutputs->end()) {
                    throw std::runtime_error("Missing required gradient output tensor for accumulation: " + input.name);
                }
                values.emplace(input.slot, output_it->second);
                continue;
            }
            if (skip_accumulation_outputs) {
                continue;
            }
        }

        if (input.kind == NamedInput::Kind::Tensor) {
            auto input_it = namedInputs.find(input.name);
            if (input_it == namedInputs.end()) {
                if (backward_config.has_value() && isSavedForwardBackwardInputName(input.name)) {
                    throwMissingBackwardSavedForwardInput(input.name);
                }
                throw std::runtime_error("Missing required fused equation input: " + input.name);
            }
            values.emplace(input.slot, input_it->second);
            expected_input_set.insert(input.name);
        } else if (input.kind == NamedInput::Kind::RuntimeScalarFp32) {
            auto scalar_it = scalar_inputs.find(input.name);
            const float scalar_value = scalar_it == scalar_inputs.end() ? 0.0f : scalar_it->second;
            values.emplace(input.slot, scalar_value);
            if (scalar_it != scalar_inputs.end()) {
                expected_scalar_input_set.insert(input.name);
            }
        } else {
            auto scalar_it = tensor_scalar_inputs.find(input.name);
            if (scalar_it == tensor_scalar_inputs.end()) {
                throw std::runtime_error("Missing required fused equation tensor runtime scalar input: " + input.name);
            }
            values.emplace(input.slot, scalar_it->second);
            expected_tensor_scalar_input_set.insert(input.name);
        }
    }

    for (const auto& [name, _] : namedInputs) {
        if (!expected_input_set.contains(name)) {
            throw std::runtime_error("Unexpected input sent to fused equation: " + name);
        }
    }
    for (const auto& [name, _] : scalar_inputs) {
        if (!expected_scalar_input_set.contains(name)) {
            throw std::runtime_error("Unexpected runtime scalar input sent to fused equation: " + name);
        }
    }
    for (const auto& [name, _] : tensor_scalar_inputs) {
        if (!expected_tensor_scalar_input_set.contains(name)) {
            throw std::runtime_error("Unexpected tensor runtime scalar input sent to fused equation: " + name);
        }
    }

    return values;
}

std::unordered_map<uint32_t, RuntimeInputValue> FusedEquation::bindRootInputsForCompilation(
    const std::unordered_map<std::string, Tensor>& namedInputs,
    const std::unordered_map<std::string, float>& scalar_inputs,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
    const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes) const {
    if (!accumulatesIntoGradOutputs(backward_config)) {
        return bindRootInputs(namedInputs, scalar_inputs, tensor_scalar_inputs);
    }

    // The gradient outputs it accumulates into are not given at compile time: each gets a buffer of its forward
    // input's shape (or the requested one) and its preferred gradient dtype.
    std::unordered_map<uint32_t, RuntimeInputValue> values =
        bindRootInputValues(namedInputs, scalar_inputs, tensor_scalar_inputs, nullptr, true);

    std::unordered_map<std::string, uint32_t> root_slot_by_name;
    root_slot_by_name.reserve(root_inputs.size());
    for (const NamedInput& input : root_inputs) {
        root_slot_by_name.emplace(input.name, input.slot);
    }

    for (const std::string& wrt_name : backward_config->wrt_names) {
        const std::string grad_output_name = wrt_name + "_grad";
        auto slot_it = root_slot_by_name.find(grad_output_name);
        if (slot_it == root_slot_by_name.end()) {
            throw std::runtime_error("Missing backward accumulation root input for output: " + grad_output_name);
        }

        auto forward_input_it = namedInputs.find(wrt_name);
        if (forward_input_it == namedInputs.end()) {
            throw std::runtime_error("Missing forward input required to infer backward accumulation output: " + wrt_name);
        }

        std::vector<uint64_t> dims = forward_input_it->second.getDimensions();
        auto requested_it = requestedOutputShapes.find(grad_output_name);
        if (requested_it != requestedOutputShapes.end() && !requested_it->second.empty()) {
            dims = requested_it->second;
        }

        const std::optional<DataType> preferred_dtype = preferredBackwardGradBufferDType(backward_config.value(), wrt_name);
        const DataType grad_buffer_dtype = preferred_dtype.has_value() ? preferred_dtype.value() : forward_input_it->second.getDataType();
        TensorDescriptor descriptor(grad_buffer_dtype, dims);
        values.emplace(slot_it->second, Tensor(forward_input_it->second.getPlacement(), descriptor));
    }

    return values;
}

void CompiledEquation::stampStage(StageStampRequest& request) const {
    const CompiledExecutionStage& stage = request.stage;
    std::optional<RaggedFusedStageFlopModelSpec> ragged_fused_flop_model =
        bestEffortComputeRaggedFusedStageFlopModel(stage.expr, request.stage_input_dims, stage.outputs);
    std::optional<RaggedFusedStageFlopModelSpec> logical_ragged_fused_flop_model = bestEffortComputeRaggedFusedStageFlopModel(
        stage.expr, request.stage_input_dims, stage.outputs, stage.logical_node_multiplicities);
    std::optional<RaggedFusedStageByteModelSpec> logical_ragged_fused_byte_model = bestEffortComputeRaggedFusedStageLogicalByteModel(
        stage.expr, request.stage_input_dims, stage.outputs, stage.logical_node_multiplicities);
    request.context.stampFusedKernelStage(stage,
                                          request.stage_inputs,
                                          request.dependency_stage_indices,
                                          request.stage_flops,
                                          request.logical_stage_flops,
                                          request.logical_stage_bytes,
                                          ragged_fused_flop_model,
                                          logical_ragged_fused_flop_model,
                                          logical_ragged_fused_byte_model);
}

void FusedEquation::run(const Tensor& input, Tensor& output, Stream& stream) const {
    if (requiresForwardExecutionForBackward()) {
        throwStandaloneBackwardRequiresForwardExecution();
    }
    if (externalRootInputCount(root_inputs, backward_config) != 1) {
        throw std::runtime_error("FusedEquation::run was only passed a single input, but this equation requires " +
                                 std::to_string(externalRootInputCount(root_inputs, backward_config)) +
                                 " inputs. "
                                 "Pass a dict of name -> PhysicalTensor of inputs to run it.");
    }

    const std::string& output_name = outputs_template.outputs[0].name;
    std::unordered_map<std::string, Tensor> input_map = {{root_inputs[0].name, input}};
    std::unordered_map<std::string, Tensor> output_map = {{output_name, output}};

    run(input_map, output_map, stream);
}

void FusedEquation::run(const std::unordered_map<std::string, Tensor>& inputs, Tensor& output, Stream& stream) const {
    if (requiresForwardExecutionForBackward()) {
        throwStandaloneBackwardRequiresForwardExecution();
    }
    static const std::unordered_map<std::string, float> empty_scalar_inputs;
    run(inputs, empty_scalar_inputs, output, stream);
}

void FusedEquation::run(const std::unordered_map<std::string, Tensor>& inputs,
                        const std::unordered_map<std::string, float>& scalar_inputs,
                        Tensor& output,
                        Stream& stream) const {
    if (requiresForwardExecutionForBackward()) {
        throwStandaloneBackwardRequiresForwardExecution();
    }
    if (outputs_template.outputs.size() != 1) {
        throw std::runtime_error(
            "FusedEquation::run was only passed a single output, but this equation has multiple named outputs. "
            "Pass a dict of name -> PhysicalTensor of outputs to run it.");
    }

    const std::string& output_name = outputs_template.outputs[0].name;
    std::unordered_map<std::string, Tensor> output_map = {{output_name, output}};
    run(inputs, scalar_inputs, output_map, stream);
}

void FusedEquation::run(const Tensor& input, std::unordered_map<std::string, Tensor>& outputs, Stream& stream) const {
    if (requiresForwardExecutionForBackward()) {
        throwStandaloneBackwardRequiresForwardExecution();
    }
    if (externalRootInputCount(root_inputs, backward_config) != 1) {
        throw std::runtime_error("FusedEquation::run was only passed a single input, but this equation requires " +
                                 std::to_string(externalRootInputCount(root_inputs, backward_config)) +
                                 " inputs. "
                                 "Pass a dict of name -> PhysicalTensor of inputs to run it.");
    }

    const std::string& input_name = root_inputs[0].name;
    std::unordered_map<std::string, Tensor> input_map = {{input_name, input}};

    run(input_map, outputs, stream);
}

void FusedEquation::run(const std::unordered_map<std::string, Tensor>& inputs,
                        std::unordered_map<std::string, Tensor>& outputs,
                        Stream& stream) const {
    if (requiresForwardExecutionForBackward()) {
        throwStandaloneBackwardRequiresForwardExecution();
    }
    static const std::unordered_map<std::string, float> empty_scalar_inputs;
    run(inputs, empty_scalar_inputs, outputs, stream);
}

void FusedEquation::run(const std::unordered_map<std::string, Tensor>& inputs,
                        const std::unordered_map<std::string, float>& scalar_inputs,
                        std::unordered_map<std::string, Tensor>& outputs,
                        Stream& stream) const {
    if (requiresForwardExecutionForBackward()) {
        throwStandaloneBackwardRequiresForwardExecution();
    }
    const std::unordered_map<uint32_t, RuntimeInputValue> root_values = bindRootInputs(inputs, scalar_inputs, {}, &outputs);
    const std::shared_ptr<PreparedConvenienceRunPlan> prepared_plan = prepareConvenienceRunPlan(root_values);
    if (prepared_plan->runs_through_stamped_plan) {
        StampedExecutionPlan stamped = stamp(inputs, stream, {}, outputs);
        stamped.run(scalar_inputs);
        // The stamped plan's own tensors go with it, so its work finishes before it does.
        stream.synchronize();
        return;
    }
    const std::shared_ptr<CompiledOutputs>& compiled_outputs = prepared_plan->compiled_outputs;
    std::unordered_map<uint32_t, RuntimeInputValue> available_values = root_values;
    applyAvailableValueAliases(compiled_outputs->value_aliases, available_values);

    if (compiled_outputs->stages.empty()) {
        throw std::runtime_error("Expression has no execution stages.");
    }

    std::unordered_set<std::string> expected_output_names(prepared_plan->expected_output_names_in_order.begin(),
                                                          prepared_plan->expected_output_names_in_order.end());

    for (const std::string& name : prepared_plan->expected_output_names_in_order) {
        auto it = outputs.find(name);
        if (it == outputs.end()) {
            throw std::runtime_error("Missing output tensor '" + name + "' for fused equation run.");
        }
    }

    for (const auto& [name, tensor] : outputs) {
        (void)tensor;
        if (!expected_output_names.contains(name)) {
            std::string expected_names_str;
            for (size_t i = 0; i < prepared_plan->expected_output_names_in_order.size(); ++i) {
                if (i > 0) {
                    expected_names_str += ", ";
                }
                expected_names_str += "'" + prepared_plan->expected_output_names_in_order[i] + "'";
            }
            throw std::runtime_error("Unexpected output tensor '" + name +
                                     "' passed to fused equation run. "
                                     "Expected output names: [" +
                                     expected_names_str + "].");
        }
    }

    int32_t gpu_num = -1;
    for (const auto& [value_id, value] : root_values) {
        (void)value_id;
        std::optional<TensorPlacement> placement = runtimeInputPlacementOrNull(value);
        if (placement.has_value()) {
            gpu_num = placement.value().getDeviceNum();
            break;
        }
    }
    if (gpu_num < 0) {
        if (outputs.empty()) {
            throw std::runtime_error("FusedEquation::run requires at least one tensor input or output.");
        }
        gpu_num = outputs.begin()->second.getPlacement().getDeviceNum();
    }

    for (const auto& [value_id, value] : root_values) {
        (void)value_id;
        std::optional<TensorPlacement> placement = runtimeInputPlacementOrNull(value);
        if (placement.has_value()) {
            if (placement.value().getDeviceNum() != gpu_num) {
                throw std::runtime_error("FusedEquation::run requires all root tensor inputs to be on the same GPU.");
            }
        }
    }
    for (const auto& [name, tensor] : outputs) {
        if (tensor.getPlacement().getDeviceNum() != gpu_num) {
            throw std::runtime_error("FusedEquation::run requires all outputs to be on the same GPU.");
        }
    }

    auto runStageOnStream = [&](const CompiledExecutionStage& stage,
                                const PreparedConvenienceRunStage& prepared_stage,
                                const std::vector<RuntimeInputValue>& orderedInputs,
                                const std::vector<Tensor>& orderedOutputs,
                                Stream& launch_stream) {
        if (orderedOutputs.size() != prepared_stage.expected_output_dims.size()) {
            throw std::runtime_error("Prepared convenience run stage output count mismatch.");
        }

        for (size_t i = 0; i < orderedOutputs.size(); ++i) {
            verifyRequestedOutputLayout(orderedOutputs[i].getDimensions(), prepared_stage.expected_output_dims[i]);
        }

        EquationRunner::run(prepared_stage.compiled_equation, orderedInputs, orderedOutputs, launch_stream);
    };

    std::vector<Stream> helper_streams_used;
    helper_streams_used.reserve(compiled_outputs->stages.size());

    ReusableEventLeases synchronizationEvents(compiled_outputs->stages.size());
    std::optional<Event> callerStreamReady;
    if (compiled_outputs->stages.size() > 1) {
        callerStreamReady = synchronizationEvents.acquire(gpu_num);
        stream.putEvent(callerStreamReady.value());
    }

    auto prepareHelperStream = [&](Stream& helper_stream) {
        if (std::find(helper_streams_used.begin(), helper_streams_used.end(), helper_stream) != helper_streams_used.end()) {
            return;
        }
        THOR_THROW_IF_FALSE(callerStreamReady.has_value());
        helper_stream.waitEvent(callerStreamReady.value());
        helper_streams_used.push_back(helper_stream);
    };

    for (uint32_t stage_num = 0; stage_num < compiled_outputs->stages.size(); ++stage_num) {
        bool use_helper_streams = (stage_num != 0);
        const CompiledExecutionStage& stage = compiled_outputs->stages[stage_num];
        const PreparedConvenienceRunStage& prepared_stage = prepared_plan->stages[stage_num];

        applyAvailableValueAliases(compiled_outputs->value_aliases, available_values);

        std::vector<RuntimeInputValue> orderedInputs;
        orderedInputs.reserve(stage.input_value_ids.size());

        for (uint32_t value_id : stage.input_value_ids) {
            auto it = available_values.find(value_id);
            if (it == available_values.end()) {
                throw std::runtime_error("Missing input value for fused equation run.");
            }
            orderedInputs.push_back(it->second);
        }

        std::vector<Tensor> orderedOutputs;
        orderedOutputs.reserve(stage.outputs.size());

        for (const auto& stage_output : stage.outputs) {
            auto it = outputs.find(stage_output.name);
            if (it == outputs.end()) {
                throw std::runtime_error("Missing output tensor '" + stage_output.name + "' for fused equation run.");
            }
            orderedOutputs.push_back(it->second);
        }

        if (use_helper_streams) {
            Stream& helper_stream = Expression::getNextHelperStream(gpu_num);
            prepareHelperStream(helper_stream);
            runStageOnStream(stage, prepared_stage, orderedInputs, orderedOutputs, helper_stream);
        } else {
            runStageOnStream(stage, prepared_stage, orderedInputs, orderedOutputs, stream);
        }
    }

    for (Stream& helper_stream : helper_streams_used) {
        Event helperDoneEvent = synchronizationEvents.acquire(helper_stream.getGpuNum());
        helper_stream.putEvent(helperDoneEvent);
        stream.waitEvent(helperDoneEvent);
    }
}

// CompiledStagePayload::addStageParameterFans: the payload classes that infer initializer fans. The others (the CUDA
// kernel, RoPE, Attention and its backward, the backward convolutions and the rest) infer none.

void CompiledEquation::addStageParameterFans(StageParameterFanContext& context) const {
    addFusedKernelParameterFanOverrides(context.stage,
                                        context.stage_input_dims,
                                        context.stage_output_dims,
                                        context.root_input_name_by_slot,
                                        context.parameter_names,
                                        context.result);
}

FusedEquation::ParameterFanOverrideMap FusedEquation::getParameterFanOverrides(
    const std::unordered_map<std::string, Tensor>& named_inputs,
    const std::unordered_set<std::string>& parameter_names,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
    const std::unordered_map<std::string, std::vector<uint64_t>>& requested_output_shapes) const {
    ParameterFanOverrideMap result;
    if (parameter_names.empty()) {
        return result;
    }

    if (outputs_template.isConditional()) {
        if (backward_config.has_value()) {
            throw std::runtime_error("Parameter fan overrides are unavailable for deferred conditional backward equations.");
        }
        const PhysicalConditionalOutputs& conditional = *outputs_template.conditional;

        auto merge_equation_hints = [&](const PhysicalOutputs& outputs,
                                        const std::unordered_map<std::string, std::vector<uint64_t>>& output_shapes) {
            FusedEquation equation = FusedEquation::compileWithOptions(outputs, device_num, use_fast_math);
            ParameterFanOverrideMap hints = equation.getParameterFanOverrides(
                filterTensorInputsForOutputs(outputs, named_inputs),
                parameter_names,
                filterTensorScalarInputsForOutputs(outputs, tensor_scalar_inputs),
                output_shapes);
            for (const auto& [name, hint] : hints) {
                (void)name;
                mergeParameterFanOverride(result, hint);
            }
        };

        merge_equation_hints(conditional.predicate, {});
        merge_equation_hints(conditional.then_branch, requested_output_shapes);
        merge_equation_hints(conditional.else_branch, requested_output_shapes);
        return result;
    }

    const auto root_values = bindRootInputsForCompilation(named_inputs, {}, tensor_scalar_inputs, requested_output_shapes);
    const std::shared_ptr<CompiledOutputs> compiled_outputs = compileForRootValues(root_values);

    std::unordered_map<uint32_t, std::string> root_input_name_by_slot;
    root_input_name_by_slot.reserve(root_inputs.size());
    for (const NamedInput& input : root_inputs) {
        if (input.kind == NamedInput::Kind::Tensor) {
            root_input_name_by_slot.emplace(input.slot, input.name);
        }
    }

    // A cuDNN convolution may read its operands through dense reshapes of root inputs: conv1d views its input
    // [N, W, C] as [N, W, 1, C] and its filter [K, R, C] as [K, R, 1, C], which are storage aliases with value ids of
    // their own. The filter behind such a view is still the parameter. (A strided or offset view is not followed.)
    std::unordered_map<uint32_t, std::string> root_input_name_through_reshapes = root_input_name_by_slot;
    for (bool changed = true; changed;) {
        changed = false;
        for (const CompiledValueAlias& alias : compiled_outputs->value_aliases) {
            if (!alias.strides.empty() || alias.element_offset != 0 || root_input_name_through_reshapes.contains(alias.value_id)) {
                continue;
            }
            auto source_it = root_input_name_through_reshapes.find(alias.source_value_id);
            if (source_it == root_input_name_through_reshapes.end()) {
                continue;
            }
            const std::string name = source_it->second;
            root_input_name_through_reshapes.emplace(alias.value_id, name);
            changed = true;
        }
    }

    std::unordered_map<uint32_t, std::vector<uint64_t>> value_dims;
    value_dims.reserve(root_values.size() + compiled_outputs->stages.size());
    for (const auto& [value_id, value] : root_values) {
        value_dims.emplace(value_id, runtimeInputDims(value));
    }
    applyAvailableValueAliases(compiled_outputs->value_aliases, value_dims);

    // The packed GEMMs seen so far, for the folds that read their output as tap planes.
    std::unordered_map<uint32_t, FoldPlanesGemm> gemm_by_output_value;

    // A block-scaled FP8 GEMM reads its operands' FP8 copies, which a store writes: the copy of a root input stands for
    // that input, so a parameter read quantized gets the fans of the GEMM that reads its copy. (Without this an FP8
    // layer's weights were initialized with fans of 1: about 20 times too large at 256 x 512, zip 2357.)
    std::unordered_map<uint32_t, std::string> root_input_name_with_fp8_copies = root_input_name_by_slot;
    // A copy stored before the plan runs (StoredFp8Blocks: one a producing layer stores, or a parameter's quantized once
    // in an inference-only layer) is a root input of its own, named for the tensor it copies (fp8BlockCopyName): it
    // stands for that tensor too.
    for (const NamedInput& input : root_inputs) {
        if (input.kind != NamedInput::Kind::Tensor) {
            continue;
        }
        const std::optional<std::string> copied = fp8BlockCopySourceName(input.name);
        if (copied.has_value()) {
            root_input_name_with_fp8_copies[input.slot] = copied.value();
        }
    }

    for (const CompiledExecutionStage& stage : compiled_outputs->stages) {
        std::vector<std::vector<uint64_t>> stage_input_dims;
        stage_input_dims.reserve(stage.input_value_ids.size());
        for (uint32_t value_id : stage.input_value_ids) {
            auto it = value_dims.find(value_id);
            if (it == value_dims.end()) {
                throw std::runtime_error("Missing input shape for parameter fan override inference.");
            }
            stage_input_dims.push_back(it->second);
        }

        if (stage.payload == nullptr) {
            throw std::runtime_error("Missing compiled " + executionStageKindName(stage.kind) + " stage.");
        }
        stage.payload->checkStageArity(stage);
        std::vector<std::vector<uint64_t>> resolved_stage_output_dims;
        resolved_stage_output_dims.reserve(stage.outputs.size());
        for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
            resolved_stage_output_dims.push_back(resolveOutputDimsForStageOutput(stage, output_idx, stage_input_dims));
        }

        if (stage.kind == CompiledExecutionStage::Kind::Fp8BlockStore && stage.input_value_ids.size() == 1) {
            const auto source = root_input_name_with_fp8_copies.find(stage.input_value_ids[0]);
            if (source != root_input_name_with_fp8_copies.end()) {
                const std::string name = source->second;
                for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
                    // A copy has its matrix's dimensions; its scales are a vector.
                    if (resolved_stage_output_dims[output_idx] == stage_input_dims[0]) {
                        root_input_name_with_fp8_copies.emplace(stage.outputs[output_idx].value_id, name);
                    }
                }
            }
        }

        StageParameterFanContext fan_context{
            .stage = stage,
            .stage_input_dims = stage_input_dims,
            .stage_output_dims = resolved_stage_output_dims,
            .root_input_name_by_slot = root_input_name_with_fp8_copies,
            .root_input_name_through_reshapes = root_input_name_through_reshapes,
            .parameter_names = parameter_names,
            .gemm_by_output_value = gemm_by_output_value,
            .result = result,
        };
        stage.payload->addStageParameterFans(fan_context);

        for (const ParameterFanOverride& hint : stage.parameter_fan_overrides) {
            if (!parameter_names.contains(hint.input_name)) {
                continue;
            }
            mergeParameterFanOverride(result, hint);
        }

        for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
            value_dims[stage.outputs[output_idx].value_id] = std::move(resolved_stage_output_dims[output_idx]);
        }
        applyAvailableValueAliases(compiled_outputs->value_aliases, value_dims);
    }

    applyAvailableValueAliases(compiled_outputs->value_aliases, value_dims);

    return result;
}

}  // namespace ThorImplementation

#pragma once

// AutoDiff's backward-graph builder: BackwardGraphBuilder, which grows the backward PhysicalExpression (its own
// constant folding, retained and recomputed forward values, gradient accumulation), and the helpers only it uses.
// Internal to AutoDiff (AutoDiff.cpp); not part of Thor's API.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "Utilities/Expression/AutoDiff.h"
#include "Utilities/Expression/BatchedMatmulPlan.h"
#include "Utilities/Expression/CudaKernelExpression.h"
#include "Utilities/Expression/DirectConv1dStage.h"
#include "Utilities/Expression/ExprShapeRules.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/SqueezeAxes.h"
#include "Utilities/Expression/StampedEquation.h"
#include "Utilities/TensorOperations/GpuAttention/CudnnAttention.h"  // the experimental cuDNN attention switches

namespace ThorImplementation::autodiff_detail {

inline constexpr uint64_t EXPRESSION_COPY_DIM = 0;
inline constexpr uint64_t EXPRESSION_INFER_DIM = std::numeric_limits<uint64_t>::max();

inline bool isSavedForwardBooleanOutputOp(ExprOp op) {
    switch (op) {
        case ExprOp::EQUAL:
        case ExprOp::NOT_EQUAL:
        case ExprOp::LESS:
        case ExprOp::LESS_EQUAL:
        case ExprOp::GREATER:
        case ExprOp::GREATER_EQUAL:
        case ExprOp::LOGICAL_AND:
        case ExprOp::LOGICAL_OR:
        case ExprOp::LOGICAL_NOT:
            return true;
        default:
            return false;
    }
}

// Deterministic elementwise ops that backward may recompute from the values they read instead of retaining their output
// from the real forward. Random ops (stochastic rounding) and everything with its own physical stage stay retained.
// Dropout is recomputable: its mask is a function of the seed and sequence the forward read, which stay as they were
// until the next forward (DropOutRuntimeState), and its own gradient regenerates the same mask anyway.
inline bool isRecomputableElementwiseOp(ExprOp op) {
    // Exhaustive over ExprOp (no default): a new op fails the build here until it is handled.
    switch (op) {
        case ExprOp::DROPOUT:
        case ExprOp::SCALE_GRADIENT:  // the value itself; its scale is a scalar the backward reads anyway
        case ExprOp::ADD:
        case ExprOp::SUB:
        case ExprOp::MUL:
        case ExprOp::DIV:
        case ExprOp::POW:
        case ExprOp::EQUAL:
        case ExprOp::NOT_EQUAL:
        case ExprOp::LESS:
        case ExprOp::LESS_EQUAL:
        case ExprOp::GREATER:
        case ExprOp::GREATER_EQUAL:
        case ExprOp::LOGICAL_AND:
        case ExprOp::LOGICAL_OR:
        case ExprOp::LOGICAL_NOT:
        case ExprOp::CAST:
        case ExprOp::WHERE:
        case ExprOp::NEG:
        case ExprOp::ABS:
        case ExprOp::CEIL:
        case ExprOp::FLOOR:
        case ExprOp::ROUND:
        case ExprOp::TRUNC:
        case ExprOp::SIN:
        case ExprOp::COS:
        case ExprOp::TAN:
        case ExprOp::ASIN:
        case ExprOp::ACOS:
        case ExprOp::ATAN:
        case ExprOp::SINH:
        case ExprOp::COSH:
        case ExprOp::ASINH:
        case ExprOp::ACOSH:
        case ExprOp::ATANH:
        case ExprOp::ERF:
        case ExprOp::ERFC:
        case ExprOp::ERFCX:
        case ExprOp::ERFINV:
        case ExprOp::ERFCINV:
        case ExprOp::TGAMMA:
        case ExprOp::LGAMMA:
        case ExprOp::DIGAMMA:
        case ExprOp::EXP:
        case ExprOp::EXPM1:
        case ExprOp::EXP2:
        case ExprOp::EXP10:
        case ExprOp::LN:
        case ExprOp::LOG1P:
        case ExprOp::LOG2:
        case ExprOp::LOG10:
        case ExprOp::SQRT:
        case ExprOp::TANH:
        case ExprOp::NORMCDF:
        case ExprOp::SIGMOID:
        case ExprOp::MIN:
        case ExprOp::MAX:
            return true;
        case ExprOp::INPUT:
        case ExprOp::RUNTIME_SCALAR:
        case ExprOp::TENSOR_RUNTIME_SCALAR:
        case ExprOp::SCALAR_FP:
        case ExprOp::ROPE:
        case ExprOp::SOFTMAX:
        case ExprOp::FILL:
        case ExprOp::RESHAPE:
        case ExprOp::STRIDED_VIEW:
        case ExprOp::STRIDED_VIEW_BACKWARD:
        case ExprOp::UNSQUEEZE:
        case ExprOp::SQUEEZE:
        case ExprOp::TRANSPOSE:
        case ExprOp::TAKE_ALONG_AXIS:
        case ExprOp::MIN_GRAD_LEFT:
        case ExprOp::MIN_GRAD_RIGHT:
        case ExprOp::MAX_GRAD_LEFT:
        case ExprOp::MAX_GRAD_RIGHT:
        case ExprOp::MATMUL:
        case ExprOp::GEMM:
        case ExprOp::CONV2D:
        case ExprOp::CONV2D_BACKWARD_DATA:
        case ExprOp::CONV2D_BACKWARD_FILTER:
        case ExprOp::CONV3D:
        case ExprOp::CONV3D_BACKWARD_DATA:
        case ExprOp::CONV3D_BACKWARD_FILTER:
        case ExprOp::REDUCE_SUM:
        case ExprOp::REDUCE_PROD:
        case ExprOp::REDUCE_MIN:
        case ExprOp::REDUCE_MAX:
        case ExprOp::REDUCE_ARGMIN:
        case ExprOp::REDUCE_ARGMAX:
        case ExprOp::REDUCE_MIN_BACKWARD:
        case ExprOp::REDUCE_MAX_BACKWARD:
        case ExprOp::SCAN_MIN_BACKWARD:
        case ExprOp::SCAN_MAX_BACKWARD:
        case ExprOp::SEGMENTED_SCAN_MIN_BACKWARD:
        case ExprOp::SEGMENTED_SCAN_MAX_BACKWARD:
        case ExprOp::REDUCE_AVG:
        case ExprOp::REDUCE_NORM1:
        case ExprOp::REDUCE_NORM2:
        case ExprOp::SCAN:
        case ExprOp::RMSNORM:
        case ExprOp::LAYERNORM:
        case ExprOp::RMSNORM_BACKWARD_X:
        case ExprOp::RMSNORM_BACKWARD_SCALE:
        case ExprOp::ATTENTION:
        case ExprOp::ATTENTION_BACKWARD_Q:
        case ExprOp::ATTENTION_BACKWARD_K:
        case ExprOp::ATTENTION_BACKWARD_V:
        case ExprOp::ATTENTION_BACKWARD_BIAS:
        case ExprOp::EMBEDDING_LOOKUP:
        case ExprOp::CUDA_KERNEL_OUTPUT:
        case ExprOp::EINSUM:
        case ExprOp::EINSUM_BACKWARD:
        case ExprOp::SEGMENTED_SCAN:
        case ExprOp::SEGMENTED_REDUCE_SUM:
        case ExprOp::SEGMENTED_REDUCE_MIN:
        case ExprOp::SEGMENTED_REDUCE_MAX:
        case ExprOp::RAGGED_VALUEWISE_EXTENT:
        case ExprOp::SEGMENTED_REDUCE_MEAN:
        case ExprOp::SEGMENTED_BROADCAST:
        case ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD:
        case ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD:
        case ExprOp::BROADCAST_TO:
        case ExprOp::REDUCE_SUM_SQUARES:
        case ExprOp::RAGGED_SOFTMAX_BACKWARD:
        case ExprOp::LAYERNORM_BACKWARD_X:
        case ExprOp::LAYERNORM_BACKWARD_SCALE:
        case ExprOp::LAYERNORM_BACKWARD_BIAS:
        case ExprOp::STOCHASTIC_ROUND_BF16:
        case ExprOp::STOCHASTIC_ROUND_FP16:
        case ExprOp::STOCHASTIC_ROUND_FP8_E4M3:
        case ExprOp::STOCHASTIC_ROUND_FP8_E5M2:
        case ExprOp::DIRECT_CONV1D:
        case ExprOp::DIRECT_CONV1D_BACKWARD_X:
        case ExprOp::DIRECT_CONV1D_BACKWARD_FILTER:
        case ExprOp::DIRECT_CONV1D_BACKWARD_BIAS:
        case ExprOp::TAKE_ALONG_AXIS_BACKWARD:
        case ExprOp::POOL:
        case ExprOp::POOL_BACKWARD:
        case ExprOp::UPSAMPLE:
        case ExprOp::UPSAMPLE_BACKWARD:
        case ExprOp::DIRECT_CONVND:
        case ExprOp::DIRECT_CONVND_BACKWARD_X:
        case ExprOp::DIRECT_CONVND_BACKWARD_FILTER:
        case ExprOp::DIRECT_CONVND_BACKWARD_BIAS:
        case ExprOp::FP8_QUANTIZE_BLOCKS:
        case ExprOp::FP8_BLOCKS_ALONG_ROWS:
        case ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS:
        case ExprOp::FP8_BLOCKS_ALONG_COLUMNS:
        case ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS:
            return false;
    }
    throwExprOpOutsideEnum(op, "isRecomputableElementwiseOp");
}

inline bool isNonExecutingAliasOp(ExprOp op) {
    return op == ExprOp::RESHAPE || op == ExprOp::STRIDED_VIEW || op == ExprOp::TRANSPOSE || op == ExprOp::UNSQUEEZE ||
           op == ExprOp::SQUEEZE;
}

// Values backward can have without the forward: inputs and constants (a FILL is a constant too).
inline bool isFreeForwardRootOp(ExprOp op) {
    return isInputOp(op) || op == ExprOp::SCALAR_FP || op == ExprOp::FILL;
}

inline std::optional<DataType> savedForwardValueDType(const ExprNode& source) {
    if (source.output_dtype.has_value()) {
        return source.output_dtype;
    }
    if (isSavedForwardBooleanOutputOp(source.op)) {
        return DataType::BOOLEAN;
    }
    return source.input_tensor_dtype;
}

inline double digammaApproxForMl(double x) {
    constexpr double pi = 3.14159265358979323846264338327950288;

    if (std::isnan(x)) {
        return x;
    }
    if (std::isinf(x)) {
        return x > 0.0 ? x : std::numeric_limits<double>::quiet_NaN();
    }

    double result = 0.0;
    if (x <= 0.0) {
        const double floored = std::floor(x);
        if (x == floored) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        result -= pi / std::tan(pi * x);
        x = 1.0 - x;
    }

    while (x < 8.0) {
        result -= 1.0 / x;
        x += 1.0;
    }

    const double inv = 1.0 / x;
    const double inv2 = inv * inv;
    const double inv4 = inv2 * inv2;
    const double inv6 = inv4 * inv2;
    const double inv8 = inv4 * inv4;
    const double inv10 = inv8 * inv2;

    result += std::log(x) - 0.5 * inv;
    result -= inv2 * (1.0 / 12.0);
    result += inv4 * (1.0 / 120.0);
    result -= inv6 * (1.0 / 252.0);
    result += inv8 * (1.0 / 240.0);
    result -= inv10 * (1.0 / 132.0);
    return result;
}

inline std::vector<uint64_t> normalizeAxes(std::vector<uint64_t> axes) {
    std::sort(axes.begin(), axes.end());
    axes.erase(std::unique(axes.begin(), axes.end()), axes.end());
    return axes;
}

inline bool axesEqualNormalized(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) { return normalizeAxes(a) == normalizeAxes(b); }

inline bool resolveBroadcastedDims(const std::vector<std::vector<uint64_t>>& inputs, std::vector<uint64_t>& outputDimensions) {
    if (inputs.empty()) {
        outputDimensions.clear();
        return false;
    }

    uint64_t maxRank = 0;
    for (const std::vector<uint64_t>& dims : inputs) {
        maxRank = std::max<uint64_t>(maxRank, dims.size());
    }

    outputDimensions.assign(maxRank, 1);

    for (uint64_t axis = 0; axis < maxRank; ++axis) {
        uint64_t resolvedDim = 1;

        for (const std::vector<uint64_t>& inDims : inputs) {
            const uint64_t rankDiff = maxRank - inDims.size();
            const uint64_t dim = (axis < rankDiff) ? 1 : inDims[axis - rankDiff];

            if (dim == 1) {
                continue;
            }

            if (resolvedDim == 1) {
                resolvedDim = dim;
            } else if (resolvedDim != dim) {
                throw std::runtime_error("Autodiff constant-like folding encountered non-broadcast-compatible shapes.");
            }
        }

        outputDimensions[axis] = resolvedDim;
    }

    bool requiresBroadcast = false;
    for (const std::vector<uint64_t>& inDims : inputs) {
        if (inDims.size() != maxRank) {
            requiresBroadcast = true;
            break;
        }
        for (uint64_t axis = 0; axis < maxRank; ++axis) {
            if (inDims[axis] != outputDimensions[axis]) {
                requiresBroadcast = true;
                break;
            }
        }
        if (requiresBroadcast) {
            break;
        }
    }

    return requiresBroadcast;
}

inline std::vector<uint64_t> applySqueezeDims(const std::vector<uint64_t>& input_dims, const std::vector<uint64_t>& squeeze_axes);

struct RaggedGradientExtent {
    uint32_t offsetsNode = UINT32_MAX;
    uint32_t offsetsInputSlot = UINT32_MAX;
    RaggedRuntimeExtentSource source = RaggedRuntimeExtentSource::DEVICE_OFFSETS;
    uint64_t batchSize = 0;
    uint64_t maxActiveValues = 0;
    uint64_t elementsPerValue = 0;
};

class BackwardGraphBuilder {
   public:
    explicit BackwardGraphBuilder(
        const PhysicalExpression& forward_expr,
        const SavedForwardValueInputNames* saved_forward_value_input_names = nullptr,
        std::vector<ForwardValueRequirement>* forward_value_requirements = nullptr,
        std::string saved_forward_input_name_qualifier = {})
        : forward_expr(forward_expr),
          saved_forward_value_input_names(saved_forward_value_input_names),
          saved_forward_input_name_qualifier(std::move(saved_forward_input_name_qualifier)),
          forward_value_requirements(forward_value_requirements != nullptr ? forward_value_requirements
                                                                           : &owned_forward_value_requirements) {
        grad_expr.inputs = forward_expr.inputs;
    }

    uint32_t input(const std::string& name, std::optional<DataType> as_type = std::nullopt) {
        ExprNode node{};
        node.op = ExprOp::INPUT;
        node.input_slot = grad_expr.getOrCreateInputSlot(name);
        if (as_type.has_value()) {
            // For synthetic backward inputs, as_type is the actual runtime tensor
            // dtype, not merely a logical expression preference.
            node.input_tensor_dtype = as_type.value();
            node.output_dtype = as_type.value();
        }
        return push(std::move(node));
    }

    uint32_t scalar(double value) {
        ExprNode node{};
        node.op = ExprOp::SCALAR_FP;
        node.scalar_fp = value;
        return push(std::move(node));
    }

    uint32_t fill(double value,
                  const std::vector<uint64_t>& dims,
                  std::optional<DataType> as_type = std::nullopt) {
        if (dims.empty()) {
            return scalar(value);
        }

        ExprNode node{};
        node.op = ExprOp::FILL;
        node.scalar_fp = value;
        node.fill_dims = dims;
        if (as_type.has_value()) {
            node.output_dtype = as_type.value();
        }
        return push(std::move(node));
    }

    uint32_t constantLike(double value,
                          const std::vector<uint64_t>& dims,
                          std::optional<DataType> as_type = std::nullopt) {
        return dims.empty() ? scalar(value) : fill(value, dims, as_type);
    }

    const ExprNode& node(uint32_t node_idx) const {
        if (node_idx >= grad_expr.nodes.size()) {
            throw std::runtime_error("BackwardGraphBuilder node query index out of range.");
        }
        return grad_expr.nodes.at(node_idx);
    }

    std::optional<RaggedGradientExtent> tryGetFrontierRaggedExtent(uint32_t root) const {
        if (root >= grad_expr.nodes.size()) {
            throw std::runtime_error("BackwardGraphBuilder ragged-extent query index out of range.");
        }

        std::optional<RaggedGradientExtent> result;
        std::unordered_set<uint32_t> visited;

        auto merge_extent = [&](uint32_t offsets_node_idx, const ExprNode& extent_node) {
            if (offsets_node_idx == UINT32_MAX || offsets_node_idx >= grad_expr.nodes.size()) {
                throw std::runtime_error("BackwardGraphBuilder ragged extent is missing its offsets input.");
            }
            const ExprNode& offsets_node = grad_expr.nodes.at(offsets_node_idx);
            if (offsets_node.op != ExprOp::INPUT) {
                throw std::runtime_error("BackwardGraphBuilder ragged extent requires a direct offsets INPUT node.");
            }
            if (extent_node.ragged_runtime_batch_size == 0 || extent_node.ragged_runtime_max_active_values == 0 ||
                extent_node.ragged_runtime_elements_per_value == 0) {
                throw std::runtime_error("BackwardGraphBuilder encountered incomplete ragged runtime-extent metadata.");
            }

            RaggedGradientExtent candidate;
            candidate.offsetsNode = offsets_node_idx;
            candidate.offsetsInputSlot = offsets_node.input_slot;
            candidate.source = extent_node.ragged_runtime_extent_source;
            candidate.batchSize = extent_node.ragged_runtime_batch_size;
            candidate.maxActiveValues = extent_node.ragged_runtime_max_active_values;
            candidate.elementsPerValue = extent_node.ragged_runtime_elements_per_value;

            if (result.has_value()) {
                if (result->offsetsInputSlot != candidate.offsetsInputSlot || result->source != candidate.source ||
                    result->batchSize != candidate.batchSize || result->maxActiveValues != candidate.maxActiveValues ||
                    result->elementsPerValue != candidate.elementsPerValue) {
                    throw std::runtime_error(
                        "BackwardGraphBuilder gradient combines incompatible ragged runtime extents before a shape transform.");
                }
                return;
            }
            result = candidate;
        };

        std::function<void(uint32_t)> visit = [&](uint32_t node_idx) {
            if (node_idx == UINT32_MAX || node_idx >= grad_expr.nodes.size() || !visited.insert(node_idx).second) {
                return;
            }
            const ExprNode& n = grad_expr.nodes.at(node_idx);
            if (n.op == ExprOp::RAGGED_VALUEWISE_EXTENT) {
                merge_extent(n.rhs, n);
                return;
            }

            forEachNodeOperand(n, visit);
        };

        visit(root);
        return result;
    }

    std::optional<std::vector<uint64_t>> tryInferKnownGradientDims(uint32_t node_idx) const {
        if (node_idx >= grad_expr.nodes.size()) {
            throw std::runtime_error("BackwardGraphBuilder gradient-dim inference node index out of range.");
        }

        const ExprNode& n = grad_expr.nodes.at(node_idx);
        // Exhaustive over ExprOp (no default): a new op fails the build here until it is handled.
        switch (n.op) {
            case ExprOp::SCALAR_FP:
                return std::vector<uint64_t>{};
            case ExprOp::FILL:
                return n.fill_dims;
            case ExprOp::RESHAPE:
                if (std::find(n.reshape_dims.begin(), n.reshape_dims.end(), EXPRESSION_COPY_DIM) != n.reshape_dims.end() ||
                    std::find(n.reshape_dims.begin(), n.reshape_dims.end(), EXPRESSION_INFER_DIM) != n.reshape_dims.end()) {
                    return std::nullopt;
                }
                return n.reshape_dims;
            case ExprOp::STRIDED_VIEW:
                if (std::find(n.view_dims.begin(), n.view_dims.end(), EXPRESSION_COPY_DIM) != n.view_dims.end()) {
                    return std::nullopt;
                }
                return n.view_dims;
            case ExprOp::STRIDED_VIEW_BACKWARD:
                return n.fill_dims;
            case ExprOp::BROADCAST_TO:
                return n.broadcast_dims;
            case ExprOp::NEG:
            case ExprOp::CAST:
            case ExprOp::RAGGED_VALUEWISE_EXTENT:
            case ExprOp::SCAN:
            case ExprOp::SEGMENTED_SCAN:
                return tryInferKnownGradientDims(n.lhs);
            case ExprOp::SEGMENTED_BROADCAST:
                if (n.ragged_runtime_max_active_values == 0 || n.ragged_runtime_elements_per_value == 0) {
                    return std::nullopt;
                }
                if (n.ragged_runtime_elements_per_value == 1) {
                    return std::vector<uint64_t>{n.ragged_runtime_max_active_values};
                }
                return std::vector<uint64_t>{n.ragged_runtime_max_active_values, n.ragged_runtime_elements_per_value};
            case ExprOp::SEGMENTED_REDUCE_SUM:
            case ExprOp::SEGMENTED_REDUCE_MIN:
            case ExprOp::SEGMENTED_REDUCE_MAX:
            case ExprOp::SEGMENTED_REDUCE_MEAN:
                if (n.ragged_runtime_batch_size == 0 || n.ragged_runtime_elements_per_value == 0) {
                    return std::nullopt;
                }
                if (n.ragged_runtime_elements_per_value == 1) {
                    return std::vector<uint64_t>{n.ragged_runtime_batch_size};
                }
                return std::vector<uint64_t>{n.ragged_runtime_batch_size, n.ragged_runtime_elements_per_value};
            case ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD:
            case ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD:
                if (n.ragged_runtime_max_active_values == 0 || n.ragged_runtime_elements_per_value == 0) {
                    return std::nullopt;
                }
                if (n.ragged_runtime_elements_per_value == 1) {
                    return std::vector<uint64_t>{n.ragged_runtime_max_active_values};
                }
                return std::vector<uint64_t>{n.ragged_runtime_max_active_values, n.ragged_runtime_elements_per_value};
            case ExprOp::ADD:
            case ExprOp::SUB: {
                const auto lhs_dims = tryInferKnownGradientDims(n.lhs);
                const auto rhs_dims = tryInferKnownGradientDims(n.rhs);
                if (!lhs_dims.has_value() || !rhs_dims.has_value()) {
                    return std::nullopt;
                }
                if (lhs_dims->empty()) {
                    return rhs_dims.value();
                }
                if (rhs_dims->empty()) {
                    return lhs_dims.value();
                }
                if (lhs_dims.value() == rhs_dims.value()) {
                    return lhs_dims.value();
                }

                std::vector<uint64_t> out_dims;
                try {
                    resolveBroadcastedDims({lhs_dims.value(), rhs_dims.value()}, out_dims);
                } catch (const std::runtime_error&) {
                    return std::nullopt;
                }
                return out_dims;
            }
            case ExprOp::INPUT:
            case ExprOp::RUNTIME_SCALAR:
            case ExprOp::TENSOR_RUNTIME_SCALAR:
            case ExprOp::MUL:
            case ExprOp::DIV:
            case ExprOp::POW:
            case ExprOp::EQUAL:
            case ExprOp::NOT_EQUAL:
            case ExprOp::LESS:
            case ExprOp::LESS_EQUAL:
            case ExprOp::GREATER:
            case ExprOp::GREATER_EQUAL:
            case ExprOp::LOGICAL_AND:
            case ExprOp::LOGICAL_OR:
            case ExprOp::LOGICAL_NOT:
            case ExprOp::WHERE:
            case ExprOp::ABS:
            case ExprOp::CEIL:
            case ExprOp::FLOOR:
            case ExprOp::ROUND:
            case ExprOp::TRUNC:
            case ExprOp::SIN:
            case ExprOp::COS:
            case ExprOp::TAN:
            case ExprOp::ASIN:
            case ExprOp::ACOS:
            case ExprOp::ATAN:
            case ExprOp::SINH:
            case ExprOp::COSH:
            case ExprOp::ASINH:
            case ExprOp::ACOSH:
            case ExprOp::ATANH:
            case ExprOp::ERF:
            case ExprOp::ERFC:
            case ExprOp::ERFCX:
            case ExprOp::ERFINV:
            case ExprOp::ERFCINV:
            case ExprOp::TGAMMA:
            case ExprOp::LGAMMA:
            case ExprOp::DIGAMMA:
            case ExprOp::EXP:
            case ExprOp::EXPM1:
            case ExprOp::EXP2:
            case ExprOp::EXP10:
            case ExprOp::LN:
            case ExprOp::LOG1P:
            case ExprOp::LOG2:
            case ExprOp::LOG10:
            case ExprOp::SQRT:
            case ExprOp::TANH:
            case ExprOp::NORMCDF:
            case ExprOp::SIGMOID:
            case ExprOp::ROPE:
            case ExprOp::SOFTMAX:
            case ExprOp::UNSQUEEZE:
            case ExprOp::SQUEEZE:
            case ExprOp::TRANSPOSE:
            case ExprOp::TAKE_ALONG_AXIS:
            case ExprOp::MIN:
            case ExprOp::MAX:
            case ExprOp::MIN_GRAD_LEFT:
            case ExprOp::MIN_GRAD_RIGHT:
            case ExprOp::MAX_GRAD_LEFT:
            case ExprOp::MAX_GRAD_RIGHT:
            case ExprOp::MATMUL:
            case ExprOp::GEMM:
            case ExprOp::CONV2D:
            case ExprOp::CONV2D_BACKWARD_DATA:
            case ExprOp::CONV2D_BACKWARD_FILTER:
            case ExprOp::CONV3D:
            case ExprOp::CONV3D_BACKWARD_DATA:
            case ExprOp::CONV3D_BACKWARD_FILTER:
            case ExprOp::REDUCE_SUM:
            case ExprOp::REDUCE_PROD:
            case ExprOp::REDUCE_MIN:
            case ExprOp::REDUCE_MAX:
            case ExprOp::REDUCE_ARGMIN:
            case ExprOp::REDUCE_ARGMAX:
            case ExprOp::REDUCE_MIN_BACKWARD:
            case ExprOp::REDUCE_MAX_BACKWARD:
            case ExprOp::SCAN_MIN_BACKWARD:
            case ExprOp::SCAN_MAX_BACKWARD:
            case ExprOp::SEGMENTED_SCAN_MIN_BACKWARD:
            case ExprOp::SEGMENTED_SCAN_MAX_BACKWARD:
            case ExprOp::REDUCE_AVG:
            case ExprOp::REDUCE_NORM1:
            case ExprOp::REDUCE_NORM2:
            case ExprOp::RMSNORM:
            case ExprOp::LAYERNORM:
            case ExprOp::RMSNORM_BACKWARD_X:
            case ExprOp::RMSNORM_BACKWARD_SCALE:
            case ExprOp::ATTENTION:
            case ExprOp::ATTENTION_BACKWARD_Q:
            case ExprOp::ATTENTION_BACKWARD_K:
            case ExprOp::ATTENTION_BACKWARD_V:
            case ExprOp::ATTENTION_BACKWARD_BIAS:
            case ExprOp::EMBEDDING_LOOKUP:
            case ExprOp::CUDA_KERNEL_OUTPUT:
            case ExprOp::EINSUM:
            case ExprOp::EINSUM_BACKWARD:
            case ExprOp::REDUCE_SUM_SQUARES:
            case ExprOp::RAGGED_SOFTMAX_BACKWARD:
            case ExprOp::LAYERNORM_BACKWARD_X:
            case ExprOp::LAYERNORM_BACKWARD_SCALE:
            case ExprOp::LAYERNORM_BACKWARD_BIAS:
            case ExprOp::STOCHASTIC_ROUND_BF16:
            case ExprOp::STOCHASTIC_ROUND_FP16:
            case ExprOp::STOCHASTIC_ROUND_FP8_E4M3:
            case ExprOp::STOCHASTIC_ROUND_FP8_E5M2:
            case ExprOp::DIRECT_CONV1D:
            case ExprOp::DIRECT_CONV1D_BACKWARD_X:
            case ExprOp::DIRECT_CONV1D_BACKWARD_FILTER:
            case ExprOp::DIRECT_CONV1D_BACKWARD_BIAS:
            case ExprOp::DROPOUT:
            case ExprOp::SCALE_GRADIENT:
            case ExprOp::TAKE_ALONG_AXIS_BACKWARD:
            case ExprOp::POOL:
            case ExprOp::POOL_BACKWARD:
            case ExprOp::UPSAMPLE:
            case ExprOp::UPSAMPLE_BACKWARD:
            case ExprOp::DIRECT_CONVND:
            case ExprOp::DIRECT_CONVND_BACKWARD_X:
            case ExprOp::DIRECT_CONVND_BACKWARD_FILTER:
            case ExprOp::DIRECT_CONVND_BACKWARD_BIAS:
            case ExprOp::FP8_QUANTIZE_BLOCKS:
            case ExprOp::FP8_BLOCKS_ALONG_ROWS:
            case ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS:
            case ExprOp::FP8_BLOCKS_ALONG_COLUMNS:
            case ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS:
                return std::nullopt;
        }
        throwExprOpOutsideEnum(n.op, "tryInferKnownGradientDims");
    }

    bool tryGetScalarConstant(uint32_t node_idx, double& value) const {
        if (node_idx >= grad_expr.nodes.size()) {
            throw std::runtime_error("BackwardGraphBuilder constant query node index out of range.");
        }
        const ExprNode& node = grad_expr.nodes[node_idx];
        if (node.op != ExprOp::SCALAR_FP) {
            return false;
        }
        value = node.scalar_fp;
        return true;
    }

    bool tryGetConstantLike(uint32_t node_idx, double& value, std::vector<uint64_t>& dims) const {
        if (node_idx >= grad_expr.nodes.size()) {
            throw std::runtime_error("BackwardGraphBuilder constant-like query node index out of range.");
        }
        const ExprNode& node = grad_expr.nodes[node_idx];
        // Exhaustive over ExprOp (no default): a new op fails the build here until it is handled.
        switch (node.op) {
            case ExprOp::SCALAR_FP:
                value = node.scalar_fp;
                dims.clear();
                return true;
            case ExprOp::FILL:
                value = node.scalar_fp;
                dims = node.fill_dims;
                return true;
            case ExprOp::TRANSPOSE: {
                std::vector<uint64_t> lhs_dims;
                if (!tryGetConstantLike(node.lhs, value, lhs_dims)) {
                    return false;
                }
                dims = inferTransposeOutputDims(lhs_dims, node.transpose_vector_as_row);
                return true;
            }
            case ExprOp::RESHAPE: {
                std::vector<uint64_t> lhs_dims;
                if (!tryGetConstantLike(node.lhs, value, lhs_dims)) {
                    return false;
                }
                dims = resolveDynamicAliasDims(lhs_dims, node.reshape_dims, true, "AutoDiff constant reshape");
                return true;
            }
            case ExprOp::STRIDED_VIEW: {
                std::vector<uint64_t> lhs_dims;
                if (!tryGetConstantLike(node.lhs, value, lhs_dims)) {
                    return false;
                }
                dims = resolveDynamicAliasDims(lhs_dims, node.view_dims, false, "AutoDiff constant strided_view");
                return true;
            }
            case ExprOp::STRIDED_VIEW_BACKWARD: {
                std::vector<uint64_t> lhs_dims;
                if (!tryGetConstantLike(node.lhs, value, lhs_dims)) {
                    return false;
                }
                if (value != 0.0) {
                    return false;
                }
                dims = node.fill_dims;
                return true;
            }
            case ExprOp::UNSQUEEZE: {
                std::vector<uint64_t> lhs_dims;
                if (!tryGetConstantLike(node.lhs, value, lhs_dims)) {
                    return false;
                }

                std::vector<uint64_t> actual_axes;
                try {
                    actual_axes = normalizeUnsqueezeAxesForInputDims(lhs_dims, node.unsqueeze_axes);
                } catch (const std::runtime_error&) {
                    // Generic backward graphs can temporarily contain shape ops whose
                    // rank is only well-defined after runtime shape specialization.
                    // In that case this node is not safely foldable as constant-like yet.
                    return false;
                }

                dims.clear();
                dims.reserve(lhs_dims.size() + actual_axes.size());
                const uint64_t output_rank = static_cast<uint64_t>(lhs_dims.size() + actual_axes.size());
                size_t lhs_i = 0;
                size_t axis_i = 0;
                for (uint64_t out_axis = 0; out_axis < output_rank; ++out_axis) {
                    if (axis_i < actual_axes.size() && actual_axes[axis_i] == out_axis) {
                        dims.push_back(1);
                        ++axis_i;
                    } else {
                        if (lhs_i >= lhs_dims.size()) {
                            return false;
                        }
                        dims.push_back(lhs_dims[lhs_i++]);
                    }
                }
                if (lhs_i != lhs_dims.size() || axis_i != actual_axes.size()) {
                    return false;
                }
                return true;
            }
            case ExprOp::SQUEEZE: {
                std::vector<uint64_t> lhs_dims;
                if (!tryGetConstantLike(node.lhs, value, lhs_dims)) {
                    return false;
                }

                try {
                    dims = applySqueezeDims(lhs_dims, normalizeSqueezeAxesForInputDims(lhs_dims, node.squeeze_axes));
                } catch (const std::runtime_error&) {
                    // See UNSQUEEZE case above: leave generic rank-dependent shape ops
                    // untouched until runtime specialization makes them valid.
                    return false;
                }
                return true;
            }
            case ExprOp::NEG:
                if (tryGetConstantLike(node.lhs, value, dims)) {
                    value = -value;
                    return true;
                }
                return false;
            case ExprOp::ABS:
                if (tryGetConstantLike(node.lhs, value, dims)) {
                    value = std::fabs(value);
                    return true;
                }
                return false;
            case ExprOp::CEIL:
                if (tryGetConstantLike(node.lhs, value, dims)) {
                    value = std::ceil(value);
                    return true;
                }
                return false;
            case ExprOp::FLOOR:
                if (tryGetConstantLike(node.lhs, value, dims)) {
                    value = std::floor(value);
                    return true;
                }
                return false;
            case ExprOp::ROUND:
                if (tryGetConstantLike(node.lhs, value, dims)) {
                    value = std::round(value);
                    return true;
                }
                return false;
            case ExprOp::TRUNC:
                if (tryGetConstantLike(node.lhs, value, dims)) {
                    value = std::trunc(value);
                    return true;
                }
                return false;
            case ExprOp::SIN:
                if (tryGetConstantLike(node.lhs, value, dims)) {
                    value = std::sin(value);
                    return true;
                }
                return false;
            case ExprOp::COS:
                if (tryGetConstantLike(node.lhs, value, dims)) {
                    value = std::cos(value);
                    return true;
                }
                return false;
            case ExprOp::TAN:
                if (tryGetConstantLike(node.lhs, value, dims)) {
                    value = std::tan(value);
                    return true;
                }
                return false;
            case ExprOp::ASIN:
                if (tryGetConstantLike(node.lhs, value, dims)) {
                    value = std::asin(value);
                    return true;
                }
                return false;
            case ExprOp::ACOS:
                if (tryGetConstantLike(node.lhs, value, dims)) {
                    value = std::acos(value);
                    return true;
                }
                return false;
            case ExprOp::ATAN:
                if (tryGetConstantLike(node.lhs, value, dims)) {
                    value = std::atan(value);
                    return true;
                }
                return false;
            case ExprOp::SINH:
                if (tryGetConstantLike(node.lhs, value, dims)) {
                    value = std::sinh(value);
                    return true;
                }
                return false;
            case ExprOp::COSH:
                if (tryGetConstantLike(node.lhs, value, dims)) {
                    value = std::cosh(value);
                    return true;
                }
                return false;
            case ExprOp::ASINH:
                if (tryGetConstantLike(node.lhs, value, dims)) {
                    value = std::asinh(value);
                    return true;
                }
                return false;
            case ExprOp::ACOSH:
                if (tryGetConstantLike(node.lhs, value, dims)) {
                    value = std::acosh(value);
                    return true;
                }
                return false;
            case ExprOp::ATANH:
                if (tryGetConstantLike(node.lhs, value, dims)) {
                    value = std::atanh(value);
                    return true;
                }
                return false;
            case ExprOp::ERF:
                if (tryGetConstantLike(node.lhs, value, dims)) {
                    value = std::erf(value);
                    return true;
                }
                return false;
            case ExprOp::ERFC:
                if (tryGetConstantLike(node.lhs, value, dims)) {
                    value = std::erfc(value);
                    return true;
                }
                return false;
            case ExprOp::ERFCX:
                if (tryGetConstantLike(node.lhs, value, dims)) {
                    value = std::exp(value * value) * std::erfc(value);
                    return true;
                }
                return false;
            case ExprOp::ERFINV:
            case ExprOp::ERFCINV:
                return false;
            case ExprOp::TGAMMA:
                if (tryGetConstantLike(node.lhs, value, dims)) {
                    value = std::tgamma(value);
                    return true;
                }
                return false;
            case ExprOp::LGAMMA:
                if (tryGetConstantLike(node.lhs, value, dims)) {
                    value = std::lgamma(value);
                    return true;
                }
                return false;
            case ExprOp::DIGAMMA:
                if (tryGetConstantLike(node.lhs, value, dims)) {
                    value = digammaApproxForMl(value);
                    return true;
                }
                return false;
            case ExprOp::ADD:
            case ExprOp::SUB:
            case ExprOp::MUL:
            case ExprOp::DIV: {
                double lhs_value = 0.0;
                double rhs_value = 0.0;
                std::vector<uint64_t> lhs_dims;
                std::vector<uint64_t> rhs_dims;
                if (!tryGetConstantLike(node.lhs, lhs_value, lhs_dims) || !tryGetConstantLike(node.rhs, rhs_value, rhs_dims)) {
                    return false;
                }

                std::vector<std::vector<uint64_t>> non_scalar_inputs;
                if (!lhs_dims.empty()) {
                    non_scalar_inputs.push_back(lhs_dims);
                }
                if (!rhs_dims.empty()) {
                    non_scalar_inputs.push_back(rhs_dims);
                }
                if (non_scalar_inputs.empty()) {
                    dims.clear();
                } else if (non_scalar_inputs.size() == 1) {
                    dims = non_scalar_inputs[0];
                } else {
                    resolveBroadcastedDims(non_scalar_inputs, dims);
                }

                switch (node.op) {
                    case ExprOp::ADD:
                        value = lhs_value + rhs_value;
                        return true;
                    case ExprOp::SUB:
                        value = lhs_value - rhs_value;
                        return true;
                    case ExprOp::MUL:
                        value = lhs_value * rhs_value;
                        return true;
                    case ExprOp::DIV:
                        value = lhs_value / rhs_value;
                        return true;
                    default:
                        return false;
                }
            }
            case ExprOp::INPUT:
            case ExprOp::RUNTIME_SCALAR:
            case ExprOp::TENSOR_RUNTIME_SCALAR:
            case ExprOp::POW:
            case ExprOp::EQUAL:
            case ExprOp::NOT_EQUAL:
            case ExprOp::LESS:
            case ExprOp::LESS_EQUAL:
            case ExprOp::GREATER:
            case ExprOp::GREATER_EQUAL:
            case ExprOp::LOGICAL_AND:
            case ExprOp::LOGICAL_OR:
            case ExprOp::LOGICAL_NOT:
            case ExprOp::CAST:
            case ExprOp::WHERE:
            case ExprOp::EXP:
            case ExprOp::EXPM1:
            case ExprOp::EXP2:
            case ExprOp::EXP10:
            case ExprOp::LN:
            case ExprOp::LOG1P:
            case ExprOp::LOG2:
            case ExprOp::LOG10:
            case ExprOp::SQRT:
            case ExprOp::TANH:
            case ExprOp::NORMCDF:
            case ExprOp::SIGMOID:
            case ExprOp::ROPE:
            case ExprOp::SOFTMAX:
            case ExprOp::TAKE_ALONG_AXIS:
            case ExprOp::MIN:
            case ExprOp::MAX:
            case ExprOp::MIN_GRAD_LEFT:
            case ExprOp::MIN_GRAD_RIGHT:
            case ExprOp::MAX_GRAD_LEFT:
            case ExprOp::MAX_GRAD_RIGHT:
            case ExprOp::MATMUL:
            case ExprOp::GEMM:
            case ExprOp::CONV2D:
            case ExprOp::CONV2D_BACKWARD_DATA:
            case ExprOp::CONV2D_BACKWARD_FILTER:
            case ExprOp::CONV3D:
            case ExprOp::CONV3D_BACKWARD_DATA:
            case ExprOp::CONV3D_BACKWARD_FILTER:
            case ExprOp::REDUCE_SUM:
            case ExprOp::REDUCE_PROD:
            case ExprOp::REDUCE_MIN:
            case ExprOp::REDUCE_MAX:
            case ExprOp::REDUCE_ARGMIN:
            case ExprOp::REDUCE_ARGMAX:
            case ExprOp::REDUCE_MIN_BACKWARD:
            case ExprOp::REDUCE_MAX_BACKWARD:
            case ExprOp::SCAN_MIN_BACKWARD:
            case ExprOp::SCAN_MAX_BACKWARD:
            case ExprOp::SEGMENTED_SCAN_MIN_BACKWARD:
            case ExprOp::SEGMENTED_SCAN_MAX_BACKWARD:
            case ExprOp::REDUCE_AVG:
            case ExprOp::REDUCE_NORM1:
            case ExprOp::REDUCE_NORM2:
            case ExprOp::SCAN:
            case ExprOp::RMSNORM:
            case ExprOp::LAYERNORM:
            case ExprOp::RMSNORM_BACKWARD_X:
            case ExprOp::RMSNORM_BACKWARD_SCALE:
            case ExprOp::ATTENTION:
            case ExprOp::ATTENTION_BACKWARD_Q:
            case ExprOp::ATTENTION_BACKWARD_K:
            case ExprOp::ATTENTION_BACKWARD_V:
            case ExprOp::ATTENTION_BACKWARD_BIAS:
            case ExprOp::EMBEDDING_LOOKUP:
            case ExprOp::CUDA_KERNEL_OUTPUT:
            case ExprOp::EINSUM:
            case ExprOp::EINSUM_BACKWARD:
            case ExprOp::SEGMENTED_SCAN:
            case ExprOp::SEGMENTED_REDUCE_SUM:
            case ExprOp::SEGMENTED_REDUCE_MIN:
            case ExprOp::SEGMENTED_REDUCE_MAX:
            case ExprOp::RAGGED_VALUEWISE_EXTENT:
            case ExprOp::SEGMENTED_REDUCE_MEAN:
            case ExprOp::SEGMENTED_BROADCAST:
            case ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD:
            case ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD:
            case ExprOp::BROADCAST_TO:
            case ExprOp::REDUCE_SUM_SQUARES:
            case ExprOp::RAGGED_SOFTMAX_BACKWARD:
            case ExprOp::LAYERNORM_BACKWARD_X:
            case ExprOp::LAYERNORM_BACKWARD_SCALE:
            case ExprOp::LAYERNORM_BACKWARD_BIAS:
            case ExprOp::STOCHASTIC_ROUND_BF16:
            case ExprOp::STOCHASTIC_ROUND_FP16:
            case ExprOp::STOCHASTIC_ROUND_FP8_E4M3:
            case ExprOp::STOCHASTIC_ROUND_FP8_E5M2:
            case ExprOp::DIRECT_CONV1D:
            case ExprOp::DIRECT_CONV1D_BACKWARD_X:
            case ExprOp::DIRECT_CONV1D_BACKWARD_FILTER:
            case ExprOp::DIRECT_CONV1D_BACKWARD_BIAS:
            case ExprOp::DROPOUT:
            case ExprOp::SCALE_GRADIENT:
            case ExprOp::TAKE_ALONG_AXIS_BACKWARD:
            case ExprOp::POOL:
            case ExprOp::POOL_BACKWARD:
            case ExprOp::UPSAMPLE:
            case ExprOp::UPSAMPLE_BACKWARD:
            case ExprOp::DIRECT_CONVND:
            case ExprOp::DIRECT_CONVND_BACKWARD_X:
            case ExprOp::DIRECT_CONVND_BACKWARD_FILTER:
            case ExprOp::DIRECT_CONVND_BACKWARD_BIAS:
            case ExprOp::FP8_QUANTIZE_BLOCKS:
            case ExprOp::FP8_BLOCKS_ALONG_ROWS:
            case ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS:
            case ExprOp::FP8_BLOCKS_ALONG_COLUMNS:
            case ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS:
                return false;
        }
        throwExprOpOutsideEnum(node.op, "tryGetConstantLike");
    }

    bool tryGetConstantLikeValue(uint32_t node_idx, double& value) const {
        std::vector<uint64_t> dims;
        return tryGetConstantLike(node_idx, value, dims);
    }

    bool isScalarZero(uint32_t node_idx) const {
        double value = 0.0;
        return tryGetScalarConstant(node_idx, value) && value == 0.0;
    }

    bool isScalarOne(uint32_t node_idx) const {
        double value = 0.0;
        return tryGetScalarConstant(node_idx, value) && value == 1.0;
    }

    bool isConstantLikeZero(uint32_t node_idx) const {
        double value = 0.0;
        return tryGetConstantLikeValue(node_idx, value) && value == 0.0;
    }

    uint32_t cast(uint32_t lhs, DataType dtype) {
        const ExprNode& lhs_node = grad_expr.nodes.at(lhs);
        if (lhs_node.output_dtype.has_value() && lhs_node.output_dtype.value() == dtype) {
            return lhs;
        }
        // A reshape says no dtype of its own: it has that of the tensor under it. A cast to the same dtype would be a stage,
        // whose kernel is compiled though the stamp then takes the tensor for it. (A strided view's is run: its result is dense.)
        const bool is_reshape = lhs_node.op == ExprOp::RESHAPE || lhs_node.op == ExprOp::UNSQUEEZE || lhs_node.op == ExprOp::SQUEEZE;
        if (is_reshape && !readsAStridedView(lhs) && isKnownMaterializedAs(lhs, dtype)) {
            return lhs;
        }
        ExprNode node{};
        node.op = ExprOp::CAST;
        node.lhs = lhs;
        node.output_dtype = dtype;
        return push(std::move(node));
    }

    uint32_t materializeMatmulOperandCast(uint32_t lhs, DataType dtype) {
        if (isKnownMaterializedAs(lhs, dtype)) {
            return lhs;
        }

        // Do not use cast() here: a synthetic input can carry a logical
        // output_dtype inherited from the forward node while its bound tensor is
        // actually FP32.  The explicit CAST stage is the storage conversion that
        // makes the subsequent cuBLASLt operand genuinely BF16/FP16.
        ExprNode node{};
        node.op = ExprOp::CAST;
        node.lhs = lhs;
        node.output_dtype = dtype;
        return push(std::move(node));
    }

    // lhs as block-scaled FP8 (Expression::quantizeFp8Blocks), for a gradient GEMM a recipe runs FP8; with the element
    // type FP16, as a tensor-scaled FP16 copy (Expression::quantizeFp16TensorScaled), for one it runs on those.
    uint32_t quantizeFp8Blocks(uint32_t lhs, DataType element_dtype = DataType::FP8_E4M3) {
        ExprNode node{};
        node.op = ExprOp::FP8_QUANTIZE_BLOCKS;
        node.lhs = lhs;
        node.output_dtype = element_dtype;
        node.compute_dtype = DataType::FP32;
        return push(std::move(node));
    }

    // lhs quantized as forward_quantize (a forward FP8_QUANTIZE_BLOCKS of the same matrix) is: its element dtype and the
    // copies stored for it, read as the forward's own (stored by the layer that computed the matrix), so a gradient GEMM
    // that reads the matrix along a stored axis stores nothing.
    uint32_t quantizeFp8BlocksLike(uint32_t lhs, const ExprNode& forward_quantize) {
        ExprNode node{};
        node.op = ExprOp::FP8_QUANTIZE_BLOCKS;
        node.lhs = lhs;
        node.output_dtype = forward_quantize.output_dtype.value_or(DataType::FP8_E4M3);
        node.compute_dtype = DataType::FP32;
        const auto stored = [&](uint32_t forward_ref) { return forward_ref == UINT32_MAX ? UINT32_MAX : forwardValue(forward_ref); };
        node.fp8_stored_rows_node = stored(forward_quantize.fp8_stored_rows_node);
        node.fp8_stored_rows_scales_node = stored(forward_quantize.fp8_stored_rows_scales_node);
        node.fp8_stored_columns_node = stored(forward_quantize.fp8_stored_columns_node);
        node.fp8_stored_columns_scales_node = stored(forward_quantize.fp8_stored_columns_scales_node);
        return push(std::move(node));
    }

    uint32_t unary(ExprOp op, uint32_t lhs) {
        double lhs_value = 0.0;
        std::vector<uint64_t> lhs_dims;
        if (op == ExprOp::NEG) {
            if (tryGetConstantLike(lhs, lhs_value, lhs_dims)) {
                return constantLike(-lhs_value, lhs_dims);
            }

            const ExprNode& lhs_node = grad_expr.nodes.at(lhs);
            if (lhs_node.op == ExprOp::NEG) {
                return lhs_node.lhs;
            }
        } else if (op == ExprOp::ABS) {
            if (tryGetConstantLike(lhs, lhs_value, lhs_dims)) {
                return constantLike(std::fabs(lhs_value), lhs_dims);
            }

            const ExprNode& lhs_node = grad_expr.nodes.at(lhs);
            if (lhs_node.op == ExprOp::ABS) {
                return lhs;
            }
        }

        ExprNode node{};
        node.op = op;
        node.lhs = lhs;
        return push(std::move(node));
    }

    uint32_t binary(ExprOp op, uint32_t lhs, uint32_t rhs) {
        double lhs_value = 0.0;
        double rhs_value = 0.0;
        std::vector<uint64_t> lhs_dims;
        std::vector<uint64_t> rhs_dims;
        const bool lhs_const_like = tryGetConstantLike(lhs, lhs_value, lhs_dims);
        const bool rhs_const_like = tryGetConstantLike(rhs, rhs_value, rhs_dims);
        const bool lhs_const = lhs_const_like && lhs_dims.empty();
        const bool rhs_const = rhs_const_like && rhs_dims.empty();

        if (lhs_const_like && rhs_const_like) {
            std::vector<std::vector<uint64_t>> non_scalar_inputs;
            if (!lhs_dims.empty()) {
                non_scalar_inputs.push_back(lhs_dims);
            }
            if (!rhs_dims.empty()) {
                non_scalar_inputs.push_back(rhs_dims);
            }

            std::vector<uint64_t> out_dims;
            if (non_scalar_inputs.empty()) {
                out_dims.clear();
            } else if (non_scalar_inputs.size() == 1) {
                out_dims = non_scalar_inputs[0];
            } else {
                resolveBroadcastedDims(non_scalar_inputs, out_dims);
            }

            switch (op) {
                case ExprOp::ADD:
                    return constantLike(lhs_value + rhs_value, out_dims);
                case ExprOp::SUB:
                    return constantLike(lhs_value - rhs_value, out_dims);
                case ExprOp::MUL:
                    return constantLike(lhs_value * rhs_value, out_dims);
                case ExprOp::DIV:
                    return constantLike(lhs_value / rhs_value, out_dims);
                default:
                    break;
            }
        }

        switch (op) {
            case ExprOp::ADD:
                if (lhs_const && lhs_value == 0.0) {
                    return rhs;
                }
                if (rhs_const && rhs_value == 0.0) {
                    return lhs;
                }
                break;
            case ExprOp::SUB:
                if (rhs_const && rhs_value == 0.0) {
                    return lhs;
                }
                break;
            case ExprOp::MUL:
                if (lhs_const && lhs_value == 1.0) {
                    return rhs;
                }
                if (rhs_const && rhs_value == 1.0) {
                    return lhs;
                }
                break;
            case ExprOp::DIV:
                if (rhs_const && rhs_value == 1.0) {
                    return lhs;
                }
                break;
            default:
                break;
        }

        ExprNode node{};
        node.op = op;
        node.lhs = lhs;
        node.rhs = rhs;
        return push(std::move(node));
    }

    uint32_t matmul(uint32_t lhs,
                    uint32_t rhs,
                    bool transpose_lhs = false,
                    bool transpose_rhs = false,
                    std::optional<DataType> output_dtype = std::nullopt,
                    std::optional<DataType> compute_dtype = std::nullopt) {
        ExprNode node{};
        node.op = ExprOp::MATMUL;
        node.lhs = lhs;
        node.rhs = rhs;
        node.transpose_lhs = transpose_lhs;
        node.transpose_rhs = transpose_rhs;
        if (output_dtype.has_value()) {
            node.output_dtype = output_dtype.value();
        }
        if (compute_dtype.has_value()) {
            node.compute_dtype = compute_dtype.value();
        }
        return push(std::move(node));
    }

    uint32_t gemm(uint32_t lhs,
                  uint32_t rhs,
                  uint32_t addend,
                  double alpha,
                  double beta,
                  bool transpose_lhs = false,
                  bool transpose_rhs = false,
                  bool transpose_addend = false,
                  std::optional<DataType> output_dtype = std::nullopt,
                  std::optional<DataType> compute_dtype = std::nullopt,
                  uint32_t alpha_node = UINT32_MAX,
                  uint32_t beta_node = UINT32_MAX) {
        ExprNode node{};
        node.op = ExprOp::GEMM;
        node.lhs = lhs;
        node.rhs = rhs;
        node.aux = addend;
        node.alpha_fp = alpha;
        node.beta_fp = beta;
        node.alpha_node = alpha_node;
        node.beta_node = beta_node;
        node.transpose_lhs = transpose_lhs;
        node.transpose_rhs = transpose_rhs;
        node.transpose_aux = transpose_addend;
        if (output_dtype.has_value()) {
            node.output_dtype = output_dtype.value();
        }
        if (compute_dtype.has_value()) {
            node.compute_dtype = compute_dtype.value();
        }
        return push(std::move(node));
    }



    // The convolutions themselves, in a backward graph: the gradient of a backward-data value by its operand (AutoDiffVjp's
    // rule for CONV2D/3D_BACKWARD_DATA). Their extents follow from the operands' and `spatial`.
    uint32_t conv2d(uint32_t input,
                    uint32_t filter,
                    ConvolutionSpatial2d spatial,
                    uint64_t groups,
                    std::optional<DataType> output_dtype = std::nullopt,
                    std::optional<DataType> compute_dtype = std::nullopt) {
        ExprNode node{};
        node.op = ExprOp::CONV2D;
        node.lhs = input;
        node.rhs = filter;
        node.conv_spatial_2d = spatial;
        node.conv_groups = groups;
        if (output_dtype.has_value()) {
            node.output_dtype = output_dtype.value();
        }
        if (compute_dtype.has_value()) {
            node.compute_dtype = compute_dtype.value();
        }
        return push(std::move(node));
    }

    uint32_t conv3d(uint32_t input,
                    uint32_t filter,
                    ConvolutionSpatial3d spatial,
                    uint64_t groups,
                    std::optional<DataType> output_dtype = std::nullopt,
                    std::optional<DataType> compute_dtype = std::nullopt) {
        ExprNode node{};
        node.op = ExprOp::CONV3D;
        node.lhs = input;
        node.rhs = filter;
        node.conv_spatial_3d = spatial;
        node.conv_groups = groups;
        if (output_dtype.has_value()) {
            node.output_dtype = output_dtype.value();
        }
        if (compute_dtype.has_value()) {
            node.compute_dtype = compute_dtype.value();
        }
        return push(std::move(node));
    }

    uint32_t conv2dBackwardData(uint32_t filter,
                                uint32_t grad_output,
                                ConvolutionSpatial2d spatial,
                                uint64_t groups,
                                const std::vector<uint64_t>& target_output_dims = {},
                                std::optional<DataType> output_dtype = std::nullopt,
                                std::optional<DataType> compute_dtype = std::nullopt,
                                bool fp8 = false) {
        ExprNode node{};
        node.op = ExprOp::CONV2D_BACKWARD_DATA;
        node.lhs = filter;
        node.rhs = grad_output;
        node.conv_spatial_2d = spatial;
        node.conv_groups = groups;
        node.conv_fp8 = fp8;
        node.fill_dims = target_output_dims;
        if (output_dtype.has_value()) {
            node.output_dtype = output_dtype.value();
        }
        if (compute_dtype.has_value()) {
            node.compute_dtype = compute_dtype.value();
        }
        return push(std::move(node));
    }

    uint32_t conv2dBackwardFilter(uint32_t input,
                                  uint32_t grad_output,
                                  ConvolutionSpatial2d spatial,
                                  uint64_t groups,
                                  const std::vector<uint64_t>& target_output_dims = {},
                                  std::optional<DataType> output_dtype = std::nullopt,
                                  std::optional<DataType> compute_dtype = std::nullopt,
                                  bool fp8 = false) {
        ExprNode node{};
        node.op = ExprOp::CONV2D_BACKWARD_FILTER;
        node.lhs = input;
        node.rhs = grad_output;
        node.conv_spatial_2d = spatial;
        node.conv_groups = groups;
        node.conv_fp8 = fp8;
        node.fill_dims = target_output_dims;
        if (output_dtype.has_value()) {
            node.output_dtype = output_dtype.value();
        }
        if (compute_dtype.has_value()) {
            node.compute_dtype = compute_dtype.value();
        }
        return push(std::move(node));
    }

    uint32_t conv3dBackwardData(uint32_t filter,
                                uint32_t grad_output,
                                ConvolutionSpatial3d spatial,
                                uint64_t groups,
                                const std::vector<uint64_t>& target_output_dims = {},
                                std::optional<DataType> output_dtype = std::nullopt,
                                std::optional<DataType> compute_dtype = std::nullopt) {
        ExprNode node{};
        node.op = ExprOp::CONV3D_BACKWARD_DATA;
        node.lhs = filter;
        node.rhs = grad_output;
        node.conv_spatial_3d = spatial;
        node.conv_groups = groups;
        node.fill_dims = target_output_dims;
        if (output_dtype.has_value()) {
            node.output_dtype = output_dtype.value();
        }
        if (compute_dtype.has_value()) {
            node.compute_dtype = compute_dtype.value();
        }
        return push(std::move(node));
    }

    uint32_t conv3dBackwardFilter(uint32_t input,
                                  uint32_t grad_output,
                                  ConvolutionSpatial3d spatial,
                                  uint64_t groups,
                                  const std::vector<uint64_t>& target_output_dims = {},
                                  std::optional<DataType> output_dtype = std::nullopt,
                                  std::optional<DataType> compute_dtype = std::nullopt) {
        ExprNode node{};
        node.op = ExprOp::CONV3D_BACKWARD_FILTER;
        node.lhs = input;
        node.rhs = grad_output;
        node.conv_spatial_3d = spatial;
        node.conv_groups = groups;
        node.fill_dims = target_output_dims;
        if (output_dtype.has_value()) {
            node.output_dtype = output_dtype.value();
        }
        if (compute_dtype.has_value()) {
            node.compute_dtype = compute_dtype.value();
        }
        return push(std::move(node));
    }

    uint32_t rotaryPositionEmbedding(uint32_t lhs,
                                    const ExprNode& forward_rope,
                                    bool inverse,
                                    uint32_t effective_sequence_length_node = UINT32_MAX,
                                    uint32_t position_ids_node = UINT32_MAX,
                                    std::optional<DataType> output_dtype = std::nullopt,
                                    std::optional<DataType> compute_dtype = std::nullopt) {
        ExprNode node{};
        node.op = ExprOp::ROPE;
        node.lhs = lhs;
        // The forward's attributes, run the other way; a backward never rotates in place.
        node.rope = forward_rope.rope;
        node.rope->inverse = inverse;
        node.rope->allow_in_place_materialization = false;
        node.rope_effective_sequence_length_node = effective_sequence_length_node;
        node.rope_position_ids_node = position_ids_node;
        if (output_dtype.has_value()) {
            node.output_dtype = output_dtype.value();
        }
        if (compute_dtype.has_value()) {
            node.compute_dtype = compute_dtype.value();
        } else if (forward_rope.compute_dtype.has_value()) {
            node.compute_dtype = forward_rope.compute_dtype.value();
        }
        return push(std::move(node));
    }

    uint32_t rmsNormBackward(ExprOp op,
                             uint32_t x,
                             uint32_t scale,
                             uint32_t dY,
                             const ExprNode& forward_rms_norm,
                             std::optional<DataType> output_dtype = std::nullopt,
                             std::optional<DataType> compute_dtype = std::nullopt) {
        if (!isRmsNormBackwardOp(op)) {
            throw std::runtime_error("rmsNormBackward builder called with non-RMSNorm-backward op.");
        }
        ExprNode node{};
        node.op = op;
        node.lhs = x;
        node.rhs = scale;
        node.aux = dY;
        node.rms_norm_normalized_feature_count = forward_rms_norm.rms_norm_normalized_feature_count;
        node.rms_norm_epsilon = forward_rms_norm.rms_norm_epsilon;
        node.rms_norm_packed_row_capacity = forward_rms_norm.rms_norm_packed_row_capacity;
        if (output_dtype.has_value()) {
            node.output_dtype = output_dtype.value();
        }
        if (compute_dtype.has_value()) {
            node.compute_dtype = compute_dtype.value();
        } else if (forward_rms_norm.compute_dtype.has_value()) {
            node.compute_dtype = forward_rms_norm.compute_dtype.value();
        }
        return push(std::move(node));
    }

    uint32_t layerNormBackward(ExprOp op,
                               uint32_t x,
                               uint32_t scale,
                               uint32_t dY,
                               const ExprNode& forward_layer_norm,
                               std::optional<DataType> output_dtype,
                               std::optional<DataType> compute_dtype) {
        if (op != ExprOp::LAYERNORM_BACKWARD_X && op != ExprOp::LAYERNORM_BACKWARD_SCALE &&
            op != ExprOp::LAYERNORM_BACKWARD_BIAS) {
            throw std::runtime_error("layerNormBackward builder received an unsupported VJP route.");
        }
        ExprNode backward{};
        backward.op = op;
        backward.lhs = x;
        backward.rhs = scale;
        backward.aux = dY;
        backward.layer_norm_normalized_feature_count = forward_layer_norm.layer_norm_normalized_feature_count;
        backward.layer_norm_epsilon = forward_layer_norm.layer_norm_epsilon;
        backward.layer_norm_packed_row_capacity = forward_layer_norm.layer_norm_packed_row_capacity;
        backward.output_dtype = output_dtype;
        backward.compute_dtype = compute_dtype.has_value() ? compute_dtype : forward_layer_norm.compute_dtype;
        return push(std::move(backward));
    }

    // One gradient route of a DIRECT_CONV1D (DIRECT_CONV1D_BACKWARD_X / _FILTER / _BIAS). The forward's metadata and
    // epilogue are copied; bias is the forward's bias value (a tensor or its SCALAR_FP).
    uint32_t directConv1dBackward(ExprOp op,
                                  uint32_t x,
                                  uint32_t filter,
                                  uint32_t dY,
                                  uint32_t bias,
                                  const ExprNode& forward_conv,
                                  DataType output_dtype,
                                  bool at_fold_preactivation = false) {
        if (forward_conv.op != ExprOp::DIRECT_CONV1D ||
            (op != ExprOp::DIRECT_CONV1D_BACKWARD_X && op != ExprOp::DIRECT_CONV1D_BACKWARD_FILTER &&
             op != ExprOp::DIRECT_CONV1D_BACKWARD_BIAS)) {
            throw std::runtime_error("directConv1dBackward builder received an unsupported route or forward node.");
        }
        ExprNode backward = forward_conv;
        backward.op = op;
        backward.lhs = x;
        backward.rhs = filter;
        backward.aux = dY;
        backward.alpha_node = bias;
        backward.beta_node = UINT32_MAX;
        backward.output_dtype = output_dtype;
        backward.compute_dtype = DataType::FP32;
        backward.backward_output_dtype = std::nullopt;
        backward.backward_compute_dtype = std::nullopt;
        // On a route: x carries the fold's pre-activation. A forward's own flag (it stores one) is not a route's.
        if (at_fold_preactivation && !forward_conv.direct_conv1d_fold) {
            throw std::runtime_error("directConv1dBackward: only a fold's routes take a pre-activation.");
        }
        backward.direct_conv1d_fold_preactivation = at_fold_preactivation;
        backward.direct_conv1d_fold_preactivation_node = UINT32_MAX;
        return push(std::move(backward));
    }

    // One gradient route of a DIRECT_CONVND (DIRECT_CONVND_BACKWARD_X / _FILTER / _BIAS). The forward's geometry and
    // epilogue are copied; bias is the forward's bias value (a tensor or its SCALAR_FP). stored: the forward's value
    // the epilogue's derivative is taken at (the route's beta_node; directConvNdBackwardReads), which is its own output,
    // or with at_preactivation the sums it kept (forwardPreactivation); else UINT32_MAX: the routes then recompute the
    // pre-activation. Every route of one convolution has the same.
    uint32_t directConvNdBackward(ExprOp op,
                                  uint32_t x,
                                  uint32_t filter,
                                  uint32_t dY,
                                  uint32_t bias,
                                  const ExprNode& forward_conv,
                                  DataType output_dtype,
                                  uint32_t stored = UINT32_MAX,
                                  bool at_preactivation = false) {
        if (!isDirectConvNdForwardOp(forward_conv.op) || !isDirectConvNdBackwardOp(op)) {
            throw std::runtime_error("directConvNdBackward builder received an unsupported route or forward node.");
        }
        if (at_preactivation && stored == UINT32_MAX) {
            throw std::runtime_error("directConvNdBackward builder: a route at the kept pre-activation is given it.");
        }
        ExprNode backward = forward_conv;
        backward.op = op;
        backward.lhs = x;
        backward.rhs = filter;
        backward.aux = dY;
        backward.alpha_node = bias;
        backward.beta_node = stored;
        // The forward as AutoDiff sees it keeps nothing (a forward equation compiled to retain the sums sets that).
        backward.direct_conv1d_fold_preactivation = at_preactivation;
        backward.direct_conv1d_fold_preactivation_node = UINT32_MAX;
        backward.output_dtype = output_dtype;
        backward.compute_dtype = DataType::FP32;
        backward.backward_output_dtype = std::nullopt;
        backward.backward_compute_dtype = std::nullopt;
        return push(std::move(backward));
    }

    uint32_t attentionBackward(ExprOp op,
                               uint32_t q,
                               uint32_t k,
                               uint32_t v,
                               uint32_t dO,
                               uint32_t bias,
                               const ExprNode& forward_attention,
                               std::optional<DataType> output_dtype = std::nullopt,
                               std::optional<DataType> compute_dtype = std::nullopt) {
        if (!isAttentionBackwardOp(op)) {
            throw std::runtime_error("attentionBackward builder called with non-attention-backward op.");
        }
        if (forward_attention.attention->use_ragged_offsets && forward_attention.attention->use_bias &&
            !experimentalCudnnRaggedBiasBackwardProbeEnabled()) {
            throw std::runtime_error(
                "cuDNN primary SDPA backward does not support ragged offsets with additive bias; ragged additive bias is forward-only "
                "until a supported dBias/backward path is implemented. Set THOR_EXPERIMENTAL_CUDNN_RAGGED_BIAS_BACKWARD=1 "
                "to bypass this guard for cuDNN support-surface probing only.");
        }

        ExprNode node{};
        node.op = op;
        node.lhs = q;
        node.rhs = k;
        node.aux = v;
        node.alpha_node = dO;
        node.beta_node = bias;
        // The forward's attributes.
        node.attention = forward_attention.attention;
        node.attention_seq_len_q_node = forward_attention.attention_seq_len_q_node;
        node.attention_seq_len_kv_node = forward_attention.attention_seq_len_kv_node;
        node.attention_ragged_offset_q_node = forward_attention.attention_ragged_offset_q_node;
        node.attention_ragged_offset_kv_node = forward_attention.attention_ragged_offset_kv_node;
        node.attention_page_table_k_node = forward_attention.attention_page_table_k_node;
        node.attention_page_table_v_node = forward_attention.attention_page_table_v_node;
        node.attention_dropout_seed_node = forward_attention.attention_dropout_seed_node;
        node.attention_dropout_offset_node = forward_attention.attention_dropout_offset_node;
        if (output_dtype.has_value()) {
            node.output_dtype = output_dtype.value();
        }
        if (compute_dtype.has_value()) {
            node.compute_dtype = compute_dtype.value();
        } else if (forward_attention.compute_dtype.has_value()) {
            node.compute_dtype = forward_attention.compute_dtype.value();
        }
        return push(std::move(node));
    }

    uint32_t reduction(ExprOp op,
                       uint32_t lhs,
                       const std::vector<uint64_t>& reduction_axes,
                       const std::vector<uint64_t>& squeeze_axes,
                       std::optional<DataType> compute_dtype = std::nullopt,
                       std::optional<DataType> output_dtype = std::nullopt) {
        ExprNode node{};
        node.op = op;
        node.lhs = lhs;
        node.reduction_axes = reduction_axes;
        node.squeeze_axes = squeeze_axes;
        node.compute_dtype = compute_dtype;
        if (output_dtype.has_value()) {
            node.output_dtype = output_dtype.value();
        }
        return push(std::move(node));
    }

    uint32_t softmax(uint32_t lhs, cudnnSoftmaxAlgorithm_t algorithm, cudnnSoftmaxMode_t mode) {
        ExprNode node{};
        node.op = ExprOp::SOFTMAX;
        node.lhs = lhs;
        node.softmax_algorithm = algorithm;
        node.softmax_mode = mode;
        return push(std::move(node));
    }

    uint32_t raggedSoftmaxBackward(uint32_t y,
                                   uint32_t dy,
                                   uint32_t offsets,
                                   cudnnSoftmaxAlgorithm_t algorithm,
                                   uint64_t batch_size,
                                   uint64_t max_active_values,
                                   uint64_t elements_per_value,
                                   std::optional<DataType> output_dtype = std::nullopt) {
        ExprNode node{};
        node.op = ExprOp::RAGGED_SOFTMAX_BACKWARD;
        node.lhs = y;
        node.rhs = dy;
        node.aux = offsets;
        node.softmax_algorithm = algorithm;
        node.softmax_mode = CUDNN_SOFTMAX_MODE_CHANNEL;
        node.ragged_runtime_batch_size = batch_size;
        node.ragged_runtime_max_active_values = max_active_values;
        node.ragged_runtime_elements_per_value = elements_per_value;
        node.output_dtype = output_dtype;
        return push(std::move(node));
    }

    uint32_t reduceMinMaxBackward(ExprOp op,
                                  uint32_t lhs,
                                  uint32_t grad,
                                  const std::vector<uint64_t>& reduction_axes,
                                  const std::vector<uint64_t>& squeeze_axes,
                                  std::optional<DataType> output_dtype = std::nullopt,
                                  std::optional<DataType> compute_dtype = std::nullopt) {
        if (op != ExprOp::REDUCE_MIN_BACKWARD && op != ExprOp::REDUCE_MAX_BACKWARD) {
            throw std::runtime_error("reduceMinMaxBackward requires REDUCE_MIN_BACKWARD or REDUCE_MAX_BACKWARD.");
        }

        ExprNode node{};
        node.op = op;
        node.lhs = lhs;
        node.rhs = grad;
        node.reduction_axes = reduction_axes;
        node.squeeze_axes = squeeze_axes;
        node.output_dtype = output_dtype;
        node.compute_dtype = compute_dtype;
        return push(std::move(node));
    }

    // TAKE_ALONG_AXIS's gradient: grad (in the indices' dims) summed into the gathered input's positions along the
    // forward's gather axis (gather_axes, its reduction_axes), whose length there is source_length. 0 for source_length
    // only in a shape-deferred template, which is rebuilt with the real length before it is planned.
    uint32_t takeAlongAxisBackward(uint32_t grad,
                                   uint32_t indices,
                                   const std::vector<uint64_t>& gather_axes,
                                   uint64_t source_length,
                                   std::optional<DataType> output_dtype = std::nullopt) {
        ExprNode node{};
        node.op = ExprOp::TAKE_ALONG_AXIS_BACKWARD;
        node.lhs = grad;
        node.rhs = indices;
        node.reduction_axes = gather_axes;
        node.take_along_axis_source_length = source_length;
        node.output_dtype = output_dtype;
        return push(std::move(node));
    }

    // POOL's gradient for its input: grad (in the pooling's output dims) given back to the window positions, into
    // input_dims. locator: what tells where each maximum is (the forward's input where no two windows share a position,
    // the places its forward kept where they do); UINT32_MAX for an average. Empty input_dims only in a shape-deferred
    // template, which is rebuilt with the real dims before it is planned.
    uint32_t poolBackward(uint32_t grad,
                          uint32_t locator,
                          const ExprNode& forward_pool,
                          const std::vector<uint64_t>& input_dims,
                          std::optional<DataType> output_dtype = std::nullopt) {
        ExprNode node{};
        node.op = ExprOp::POOL_BACKWARD;
        node.lhs = grad;
        node.alpha_node = locator;
        node.pool_average = forward_pool.pool_average;
        node.pool_window = forward_pool.pool_window;
        node.pool_stride = forward_pool.pool_stride;
        node.pool_padding_before = forward_pool.pool_padding_before;
        node.pool_padding_after = forward_pool.pool_padding_after;
        node.fill_dims = input_dims;
        node.output_dtype = output_dtype;
        return push(std::move(node));
    }

    // UPSAMPLE's gradient for its input: grad (in the upsampling's output dims) summed back into the input positions
    // each output was made from, by their weights, into input_dims. Empty input_dims as poolBackward's.
    uint32_t upsampleBackward(uint32_t grad,
                              const ExprNode& forward_upsample,
                              const std::vector<uint64_t>& input_dims,
                              std::optional<DataType> output_dtype = std::nullopt) {
        ExprNode node{};
        node.op = ExprOp::UPSAMPLE_BACKWARD;
        node.lhs = grad;
        node.upsample_linear = forward_upsample.upsample_linear;
        node.upsample_align_corners = forward_upsample.upsample_align_corners;
        node.upsample_scale = forward_upsample.upsample_scale;
        node.upsample_size = forward_upsample.upsample_size;
        node.fill_dims = input_dims;
        node.output_dtype = output_dtype;
        return push(std::move(node));
    }

    uint32_t segmentedReduce(uint32_t values,
                             uint32_t offsets,
                             ExprOp op,
                             uint64_t batch_size,
                             uint64_t max_active_values,
                             uint64_t elements_per_value,
                             std::optional<DataType> output_dtype = std::nullopt) {
        if (op != ExprOp::SEGMENTED_REDUCE_SUM && op != ExprOp::SEGMENTED_REDUCE_MEAN &&
            op != ExprOp::SEGMENTED_REDUCE_MIN && op != ExprOp::SEGMENTED_REDUCE_MAX) {
            throw std::runtime_error("AutoDiff segmentedReduce requires a segmented reduction op.");
        }
        if (batch_size == 0 || max_active_values == 0 || elements_per_value == 0) {
            throw std::runtime_error("AutoDiff segmentedReduce requires non-zero ragged extent metadata.");
        }

        ExprNode node{};
        node.op = op;
        node.lhs = values;
        node.rhs = offsets;
        node.ragged_runtime_batch_size = batch_size;
        node.ragged_runtime_max_active_values = max_active_values;
        node.ragged_runtime_elements_per_value = elements_per_value;
        if (output_dtype.has_value()) {
            node.output_dtype = output_dtype.value();
        }
        return push(std::move(node));
    }

    uint32_t segmentedReduceMinMaxBackward(ExprOp op,
                                           uint32_t lhs,
                                           uint32_t grad,
                                           uint32_t offsets,
                                           uint64_t batch_size,
                                           uint64_t max_active_values,
                                           uint64_t elements_per_value,
                                           std::optional<DataType> output_dtype = std::nullopt,
                                           std::optional<DataType> compute_dtype = std::nullopt) {
        if (op != ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD && op != ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD) {
            throw std::runtime_error(
                "segmentedReduceMinMaxBackward requires SEGMENTED_REDUCE_MIN_BACKWARD or SEGMENTED_REDUCE_MAX_BACKWARD.");
        }

        ExprNode node{};
        node.op = op;
        node.lhs = lhs;
        node.rhs = grad;
        node.aux = offsets;
        node.ragged_runtime_batch_size = batch_size;
        node.ragged_runtime_max_active_values = max_active_values;
        node.ragged_runtime_elements_per_value = elements_per_value;
        node.output_dtype = output_dtype;
        node.compute_dtype = compute_dtype;
        return push(std::move(node));
    }

    uint32_t scan(uint32_t lhs,
                  ScanOp op,
                  ScanMode mode,
                  uint64_t axis,
                  bool reverse,
                  std::optional<DataType> output_dtype = std::nullopt) {
        ExprNode node{};
        node.op = ExprOp::SCAN;
        node.lhs = lhs;
        node.scan_op = op;
        node.scan_mode = mode;
        node.scan_axis = axis;
        node.scan_reverse = reverse;
        if (output_dtype.has_value()) {
            node.output_dtype = output_dtype.value();
        }
        return push(std::move(node));
    }

    uint32_t segmentedScan(uint32_t lhs,
                           uint32_t offsets,
                           ScanOp op,
                           ScanMode mode,
                           bool reverse,
                           std::optional<DataType> output_dtype = std::nullopt,
                           uint64_t ragged_batch_size = 0,
                           uint64_t ragged_max_active_values = 0,
                           uint64_t ragged_elements_per_value = 1) {
        if ((ragged_batch_size == 0) != (ragged_max_active_values == 0)) {
            throw std::runtime_error("AutoDiff segmented scan ragged metadata requires both batch size and max active values, or neither.");
        }
        ExprNode node{};
        node.op = ExprOp::SEGMENTED_SCAN;
        node.lhs = lhs;
        node.rhs = offsets;
        node.scan_op = op;
        node.scan_mode = mode;
        node.scan_axis = UINT64_MAX;
        node.scan_reverse = reverse;
        node.ragged_runtime_batch_size = ragged_batch_size;
        node.ragged_runtime_max_active_values = ragged_max_active_values;
        node.ragged_runtime_elements_per_value = ragged_elements_per_value;
        if (output_dtype.has_value()) {
            node.output_dtype = output_dtype.value();
        }
        return push(std::move(node));
    }

    uint32_t raggedValuewiseExtent(
        uint32_t lhs,
        uint32_t offsets,
        uint64_t batch_size,
        uint64_t max_active_values,
        uint64_t elements_per_value = 1,
        std::optional<DataType> output_dtype = std::nullopt,
        RaggedRuntimeExtentSource source = RaggedRuntimeExtentSource::DEVICE_OFFSETS) {
        ExprNode node{};
        node.op = ExprOp::RAGGED_VALUEWISE_EXTENT;
        node.lhs = lhs;
        node.rhs = offsets;
        node.ragged_runtime_extent_source = source;
        node.ragged_runtime_batch_size = batch_size;
        node.ragged_runtime_max_active_values = max_active_values;
        node.ragged_runtime_elements_per_value = elements_per_value;
        if (output_dtype.has_value()) {
            node.output_dtype = output_dtype.value();
        }
        return push(std::move(node));
    }

    uint32_t segmentedBroadcast(uint32_t per_segment_values,
                                uint32_t offsets,
                                uint64_t batch_size,
                                uint64_t max_active_values,
                                uint64_t elements_per_value,
                                bool normalize_by_segment_length,
                                std::optional<DataType> output_dtype = std::nullopt) {
        if (batch_size == 0 || max_active_values == 0 || elements_per_value == 0) {
            throw std::runtime_error("AutoDiff segmented broadcast requires non-zero ragged extent metadata.");
        }
        ExprNode node{};
        node.op = ExprOp::SEGMENTED_BROADCAST;
        node.lhs = per_segment_values;
        node.rhs = offsets;
        node.ragged_runtime_batch_size = batch_size;
        node.ragged_runtime_max_active_values = max_active_values;
        node.ragged_runtime_elements_per_value = elements_per_value;
        node.segmented_broadcast_normalize_by_length = normalize_by_segment_length;
        if (output_dtype.has_value()) {
            node.output_dtype = output_dtype.value();
        }
        return push(std::move(node));
    }


    uint32_t scanMinMaxBackward(ExprOp op,
                                uint32_t lhs,
                                uint32_t grad,
                                uint32_t offsets,
                                ScanMode mode,
                                uint64_t axis,
                                bool reverse,
                                std::optional<DataType> output_dtype = std::nullopt,
                                uint64_t ragged_batch_size = 0,
                                uint64_t ragged_max_active_values = 0,
                                uint64_t ragged_elements_per_value = 1) {
        if (op != ExprOp::SCAN_MIN_BACKWARD && op != ExprOp::SCAN_MAX_BACKWARD &&
            op != ExprOp::SEGMENTED_SCAN_MIN_BACKWARD && op != ExprOp::SEGMENTED_SCAN_MAX_BACKWARD) {
            throw std::runtime_error("scanMinMaxBackward requires a scan min/max backward op.");
        }
        if ((ragged_batch_size == 0) != (ragged_max_active_values == 0)) {
            throw std::runtime_error(
                "AutoDiff segmented scan min/max backward ragged metadata requires both batch size and max active values, or neither.");
        }
        ExprNode node{};
        node.op = op;
        node.lhs = lhs;
        node.rhs = grad;
        node.aux = offsets;
        node.scan_mode = mode;
        node.scan_axis = axis;
        node.scan_reverse = reverse;
        if (op == ExprOp::SEGMENTED_SCAN_MIN_BACKWARD || op == ExprOp::SEGMENTED_SCAN_MAX_BACKWARD) {
            node.ragged_runtime_batch_size = ragged_batch_size;
            node.ragged_runtime_max_active_values = ragged_max_active_values;
            node.ragged_runtime_elements_per_value = ragged_elements_per_value;
        }
        if (output_dtype.has_value()) {
            node.output_dtype = output_dtype.value();
        }
        return push(std::move(node));
    }

    uint32_t where(uint32_t condition, uint32_t true_value, uint32_t false_value) {
        ExprNode node{};
        node.op = ExprOp::WHERE;
        node.lhs = condition;
        node.rhs = true_value;
        node.aux = false_value;
        return push(std::move(node));
    }

    uint32_t dropout(uint32_t value, uint32_t seed, uint32_t sequence, double probability) {
        ExprNode node{};
        node.op = ExprOp::DROPOUT;
        node.lhs = value;
        node.rhs = seed;
        node.aux = sequence;
        node.scalar_fp = probability;
        return push(std::move(node));
    }

    uint32_t neg(uint32_t value) { return unary(ExprOp::NEG, value); }
    uint32_t sin(uint32_t value) { return unary(ExprOp::SIN, value); }
    uint32_t cos(uint32_t value) { return unary(ExprOp::COS, value); }
    uint32_t sinh(uint32_t value) { return unary(ExprOp::SINH, value); }
    uint32_t cosh(uint32_t value) { return unary(ExprOp::COSH, value); }
    uint32_t sqrt(uint32_t value) { return unary(ExprOp::SQRT, value); }
    uint32_t exp(uint32_t value) { return unary(ExprOp::EXP, value); }
    uint32_t digamma(uint32_t value) { return unary(ExprOp::DIGAMMA, value); }
    uint32_t add(uint32_t lhs, uint32_t rhs) { return binary(ExprOp::ADD, lhs, rhs); }
    uint32_t sub(uint32_t lhs, uint32_t rhs) { return binary(ExprOp::SUB, lhs, rhs); }
    uint32_t mul(uint32_t lhs, uint32_t rhs) { return binary(ExprOp::MUL, lhs, rhs); }
    uint32_t div(uint32_t lhs, uint32_t rhs) { return binary(ExprOp::DIV, lhs, rhs); }

    uint32_t broadcastTo(uint32_t value, const std::vector<uint64_t>& target_dims) {
        if (target_dims.empty()) {
            throw std::runtime_error("AutoDiff BROADCAST_TO requires non-empty target dimensions.");
        }
        for (uint64_t dim : target_dims) {
            if (dim == 0 || dim == std::numeric_limits<uint64_t>::max()) {
                throw std::runtime_error("AutoDiff BROADCAST_TO requires concrete non-zero target dimensions.");
            }
        }
        ExprNode node{};
        node.op = ExprOp::BROADCAST_TO;
        node.lhs = value;
        node.broadcast_dims = target_dims;
        return push(std::move(node));
    }

    uint32_t reshape(uint32_t value, const std::vector<uint64_t>& reshape_dims) {
        if (reshape_dims.empty()) {
            throw std::runtime_error("AutoDiff reshape requires non-empty dimensions.");
        }
        const ExprNode& value_node = grad_expr.nodes.at(value);
        if (value_node.op == ExprOp::RESHAPE) {
            // Collapse adjacent reshapes.
            value = value_node.lhs;
        }
        ExprNode node{};
        node.op = ExprOp::RESHAPE;
        node.lhs = value;
        node.reshape_dims = reshape_dims;
        return push(std::move(node));
    }

    // A STRIDED_VIEW of value: view_dims read at view_strides (elements) from view_element_offset, as
    // Expression::stridedView. The gradient of a STRIDED_VIEW_BACKWARD scatter.
    uint32_t stridedView(uint32_t value,
                         const std::vector<uint64_t>& view_dims,
                         const std::vector<uint64_t>& view_strides,
                         uint64_t view_element_offset) {
        if (view_dims.empty() || view_dims.size() != view_strides.size()) {
            throw std::runtime_error("AutoDiff strided view requires view dimensions and strides with the same non-zero rank.");
        }
        ExprNode node{};
        node.op = ExprOp::STRIDED_VIEW;
        node.lhs = value;
        node.view_dims = view_dims;
        node.view_strides = view_strides;
        node.view_element_offset = view_element_offset;
        return push(std::move(node));
    }

    uint32_t stridedViewBackward(uint32_t grad_view,
                                 const std::vector<uint64_t>& source_dims,
                                 const std::vector<uint64_t>& view_dims,
                                 const std::vector<uint64_t>& view_strides,
                                 uint64_t view_element_offset,
                                 std::optional<DataType> output_dtype = std::nullopt,
                                 std::optional<DataType> compute_dtype = std::nullopt) {
        if (source_dims.empty()) {
            throw std::runtime_error("AutoDiff strided-view backward requires non-empty source dimensions.");
        }
        if (view_dims.empty() || view_dims.size() != view_strides.size()) {
            throw std::runtime_error("AutoDiff strided-view backward requires view dimensions and strides with the same non-zero rank.");
        }

        // Match Expression::stridedViewBackward(): the scatter is valid for any
        // positive-stride, non-overlapping view contained by the source storage.
        // In particular, trailing transpose produces permutation strides such as
        // [24, 12, 1, 4], which are not monotonic in logical-axis order.
        std::vector<size_t> axes_by_stride(view_dims.size());
        for (size_t axis = 0; axis < axes_by_stride.size(); ++axis) axes_by_stride[axis] = axis;
        std::sort(axes_by_stride.begin(), axes_by_stride.end(), [&](size_t lhs, size_t rhs) {
            if (view_strides[lhs] != view_strides[rhs]) {
                return view_strides[lhs] < view_strides[rhs];
            }
            const bool lhs_is_unit = view_dims[lhs] == 1;
            const bool rhs_is_unit = view_dims[rhs] == 1;
            if (lhs_is_unit != rhs_is_unit) return lhs_is_unit;
            return lhs < rhs;
        });

        uint64_t source_numel = 1;
        for (uint64_t dim : source_dims) {
            if (dim == 0 || dim == std::numeric_limits<uint64_t>::max()) {
                throw std::runtime_error(
                    "AutoDiff strided-view backward requires concrete non-zero source dimensions.");
            }
            if (source_numel > std::numeric_limits<uint64_t>::max() / dim) {
                throw std::runtime_error("AutoDiff strided-view backward source element count overflows uint64_t.");
            }
            source_numel *= dim;
        }

        uint64_t occupied_span = 1;
        for (size_t axis : axes_by_stride) {
            const uint64_t dim = view_dims[axis];
            const uint64_t stride = view_strides[axis];
            if (dim == 0 || dim == std::numeric_limits<uint64_t>::max() || stride == 0 ||
                (dim > 1 && stride < occupied_span)) {
                throw std::runtime_error(
                    "AutoDiff strided-view backward requires a non-overlapping positive-stride view.");
            }
            if (dim > 1 && stride > std::numeric_limits<uint64_t>::max() / (dim - 1)) {
                throw std::runtime_error("AutoDiff strided-view backward view storage span overflows uint64_t.");
            }
            const uint64_t axis_span = stride * (dim - 1);
            if (axis_span > std::numeric_limits<uint64_t>::max() - occupied_span) {
                throw std::runtime_error("AutoDiff strided-view backward view storage span overflows uint64_t.");
            }
            occupied_span += axis_span;
        }
        if (view_element_offset >= source_numel || occupied_span > source_numel - view_element_offset) {
            throw std::runtime_error("AutoDiff strided-view backward view exceeds its source storage.");
        }

        ExprNode node{};
        node.op = ExprOp::STRIDED_VIEW_BACKWARD;
        node.lhs = grad_view;
        node.fill_dims = source_dims;
        node.view_dims = view_dims;
        node.view_strides = view_strides;
        node.view_element_offset = view_element_offset;
        if (output_dtype.has_value()) {
            node.output_dtype = output_dtype.value();
        }
        if (compute_dtype.has_value()) {
            node.compute_dtype = compute_dtype.value();
        }
        return push(std::move(node));
    }

    uint32_t unsqueeze(uint32_t value, const std::vector<uint64_t>& unsqueeze_axes) {
        const std::vector<uint64_t> normalized_axes = normalizeAxes(unsqueeze_axes);
        if (normalized_axes.empty()) {
            return value;
        }

        const ExprNode& value_node = grad_expr.nodes.at(value);
        if (value_node.op == ExprOp::SQUEEZE && axesEqualNormalized(value_node.squeeze_axes, normalized_axes)) {
            return value_node.lhs;
        }

        ExprNode node{};
        node.op = ExprOp::UNSQUEEZE;
        node.lhs = value;
        node.unsqueeze_axes = normalized_axes;
        return push(std::move(node));
    }

    uint32_t squeeze(uint32_t value, const std::vector<uint64_t>& squeeze_axes) {
        const std::vector<uint64_t> normalized_axes = normalizeAxes(squeeze_axes);
        if (normalized_axes.empty()) {
            return value;
        }

        const ExprNode& value_node = grad_expr.nodes.at(value);
        if (value_node.op == ExprOp::UNSQUEEZE && axesEqualNormalized(value_node.unsqueeze_axes, normalized_axes)) {
            return value_node.lhs;
        }

        // A dense reduction with keepdims followed immediately by squeezing only
        // reduced axes can express the same shape directly through the reduction's
        // native squeeze_axes contract.  Clone the node instead of mutating it so
        // any other consumer of the keepdims reduction remains unchanged.  This is
        // especially important for low-precision broadcast gradients: CUB can then
        // accumulate in FP32 and store the requested BF16/FP16 result directly,
        // without a trailing shape/materialization kernel.
        if (isValueReductionOp(value_node.op) && value_node.squeeze_axes.empty() && !value_node.reduction_axes.empty()) {
            bool squeezes_only_reduced_axes = true;
            for (uint64_t axis : normalized_axes) {
                if (std::find(value_node.reduction_axes.begin(), value_node.reduction_axes.end(), axis) ==
                    value_node.reduction_axes.end()) {
                    squeezes_only_reduced_axes = false;
                    break;
                }
            }
            if (squeezes_only_reduced_axes) {
                ExprNode folded_reduction = value_node;
                folded_reduction.squeeze_axes = normalized_axes;
                return push(std::move(folded_reduction));
            }
        }

        ExprNode node{};
        node.op = ExprOp::SQUEEZE;
        node.lhs = value;
        node.squeeze_axes = normalized_axes;
        return push(std::move(node));
    }

    std::unordered_map<std::string, uint32_t> cudaKernel(
        const CudaKernelExpression& kernel,
        const std::unordered_map<std::string, uint32_t>& input_nodes_by_name) {
        if (input_nodes_by_name.size() != kernel.inputs().size()) {
            throw std::runtime_error("Autodiff custom CUDA backward kernel input count does not match its declared ABI.");
        }

        std::vector<uint32_t> ordered_inputs;
        ordered_inputs.reserve(kernel.inputs().size());
        for (const auto& input : kernel.inputs()) {
            auto it = input_nodes_by_name.find(input.name);
            if (it == input_nodes_by_name.end()) {
                throw std::runtime_error("Autodiff custom CUDA backward kernel is missing input node '" + input.name + "'.");
            }
            if (it->second >= grad_expr.nodes.size()) {
                throw std::runtime_error("Autodiff custom CUDA backward kernel input node is out of range.");
            }
            const ExprNode& input_node = grad_expr.nodes[it->second];
            if (input.kind == CudaKernelExpression::TensorParamSpec::Kind::TensorRuntimeScalar &&
                input_node.op != ExprOp::TENSOR_RUNTIME_SCALAR) {
                throw std::runtime_error("Autodiff custom CUDA backward tensor-runtime-scalar input is wired to the wrong node kind.");
            }
            if (input.kind == CudaKernelExpression::TensorParamSpec::Kind::HostRuntimeScalar &&
                input_node.op != ExprOp::RUNTIME_SCALAR) {
                throw std::runtime_error("Autodiff custom CUDA backward host-runtime-scalar input is wired to the wrong node kind.");
            }
            if (input.kind == CudaKernelExpression::TensorParamSpec::Kind::Tensor &&
                (input_node.op == ExprOp::TENSOR_RUNTIME_SCALAR || input_node.op == ExprOp::RUNTIME_SCALAR)) {
                throw std::runtime_error("Autodiff custom CUDA backward tensor input is wired to a runtime scalar node.");
            }
            ordered_inputs.push_back(it->second);
        }

        const uint32_t spec_index = static_cast<uint32_t>(grad_expr.cuda_kernel_expressions.size());
        grad_expr.cuda_kernel_expressions.push_back(std::make_shared<CudaKernelExpression>(kernel));

        std::unordered_map<std::string, uint32_t> outputs;
        outputs.reserve(kernel.outputs().size());
        for (uint32_t output_idx = 0; output_idx < kernel.outputs().size(); ++output_idx) {
            ExprNode node;
            node.op = ExprOp::CUDA_KERNEL_OUTPUT;
            node.cuda_kernel_spec_index = spec_index;
            node.cuda_kernel_output_index = output_idx;
            node.operand_list_nodes = ordered_inputs;
            node.output_dtype = kernel.outputs()[output_idx].dtype;
            node.compute_dtype = kernel.outputs()[output_idx].dtype;
            node.backward_output_dtype = kernel.outputs()[output_idx].dtype;
            node.backward_compute_dtype = kernel.outputs()[output_idx].dtype;
            const uint32_t node_idx = push(std::move(node));
            outputs.emplace(kernel.outputs()[output_idx].name, node_idx);
        }
        return outputs;
    }

    // An EINSUM operand's gradient (EINSUM_BACKWARD): dOutput, then the forward's operands, in its operand list. Its
    // stage plans the gradient when it is stamped, so the node needs no dims.
    uint32_t einsumBackward(const ExprNode& forward_einsum,
                            uint32_t operand_index,
                            uint32_t grad,
                            const std::vector<uint32_t>& operands,
                            std::optional<DataType> output_dtype) {
        if (forward_einsum.op != ExprOp::EINSUM || operand_index >= operands.size()) {
            throw std::runtime_error("einsumBackward builder received a malformed einsum or operand index.");
        }
        ExprNode node;
        node.op = ExprOp::EINSUM_BACKWARD;
        node.einsum_equation = forward_einsum.einsum_equation;
        node.einsum_operand_index = operand_index;
        node.operand_list_nodes.reserve(operands.size() + 1);
        node.operand_list_nodes.push_back(grad);
        node.operand_list_nodes.insert(node.operand_list_nodes.end(), operands.begin(), operands.end());
        node.output_dtype = output_dtype;
        node.compute_dtype = DataType::FP32;
        return push(std::move(node));
    }

    // Return a primal value needed by a VJP. Roots/constants and non-executing
    // aliases are reconstructed; deterministic elementwise values are recomputed
    // from their anchor (isRecomputedInBackward); every other computed value
    // becomes an explicit backward input backed by the real forward execution.
    uint32_t forwardValue(uint32_t forward_node_index) { return forwardValueImpl(forward_node_index, true); }

    // A primal read as the real forward produced it (its tensor), never recomputed: for VJPs whose backward links to
    // the forward's own state by tensor identity (a min / max reduction's winners are the forward reduction's, found by
    // its input tensor).
    uint32_t retainedForwardValue(uint32_t forward_node_index) { return forwardValueImpl(forward_node_index, false); }

    // Whether the caller names this forward value (SavedForwardValueInputNames): it has it at hand for the backward.
    [[nodiscard]] bool isSavedByName(uint32_t forward_node_index) const {
        return saved_forward_value_input_names != nullptr && saved_forward_value_input_names->contains(forward_node_index);
    }

    // The pre-activation z of a direct Conv1D fold or of a DIRECT_CONVND whose stage runs, the sums before its bias and
    // epilogue, as the real forward stored it: a backward input the forward's stage provides when it is stamped to
    // retain it (a Preactivation requirement on the node). A second value of the node's own operation, in its output
    // dtype and dimensions. For a POOL of overlapping max windows (poolKeepsPlaces) the second value is each maximum's
    // place: poolPlacesDType, in the output's dimensions.
    uint32_t forwardPreactivation(uint32_t forward_node_index) {
        if (forward_node_index >= forward_expr.nodes.size()) {
            throw std::runtime_error("Autodiff forwardPreactivation node index out of range.");
        }
        const ExprNode& forward_node = forward_expr.nodes[forward_node_index];
        const bool fold = forward_node.op == ExprOp::DIRECT_CONV1D && forward_node.direct_conv1d_fold;
        const bool conv_nd = isDirectConvNdForwardOp(forward_node.op) && forward_node.beta_node == UINT32_MAX;
        const bool places = isPoolOp(forward_node.op) && poolKeepsPlaces(forward_node);
        if (!fold && !conv_nd && !places) {
            throw std::runtime_error("Autodiff requested a pre-activation from a node that is neither a direct Conv1D fold, a direct convNd "
                                     "whose stage runs, nor a pooling of overlapping max windows.");
        }
        auto existing = forward_preactivation_to_grad_node_map.find(forward_node_index);
        if (existing != forward_preactivation_to_grad_node_map.end()) {
            return existing->second;
        }

        const std::string backward_input_name = makeForwardPreactivationInputName(forward_node_index);
        ExprNode saved_input{};
        saved_input.op = ExprOp::INPUT;
        saved_input.input_slot = grad_expr.getOrCreateInputSlot(backward_input_name);
        const std::optional<DataType> saved_dtype = places                                 ? std::optional<DataType>(poolPlacesDType(forward_node))
                                                    : forward_node.output_dtype.has_value() ? forward_node.output_dtype
                                                                                            : forward_node.input_tensor_dtype;
        saved_input.input_tensor_dtype = saved_dtype;
        saved_input.output_dtype = saved_dtype;
#ifdef THOR_DEBUG
        saved_input.execution_provenance = ExpressionExecutionProvenance::Forward;
#endif
        const uint32_t saved_index = static_cast<uint32_t>(grad_expr.nodes.size());
        grad_expr.nodes.push_back(std::move(saved_input));
        forward_preactivation_to_grad_node_map.emplace(forward_node_index, saved_index);

        forward_value_requirements->push_back(ForwardValueRequirement{
            .forward_node_index = forward_node_index,
            .backward_input_name = backward_input_name,
            .kind = ForwardValueRequirementKind::Preactivation,
        });
        return saved_index;
    }

    uint32_t forwardValueImpl(uint32_t forward_node_index, bool allow_recompute) {
        if (forward_node_index >= forward_expr.nodes.size()) {
            throw std::runtime_error("Autodiff forwardValue node index out of range.");
        }

        auto existing = forward_value_to_grad_node_map.find(forward_node_index);
        if (existing != forward_value_to_grad_node_map.end()) {
            if (allow_recompute || !recomputed_forward_nodes.contains(forward_node_index)) {
                return existing->second;
            }
            // Recomputed for an earlier reader; this one needs the forward's tensor. Later readers get it too.
            forward_value_to_grad_node_map.erase(existing);
            recomputed_forward_nodes.erase(forward_node_index);
        }

        if (saved_forward_value_input_names != nullptr) {
            auto saved_it = saved_forward_value_input_names->find(forward_node_index);
            if (saved_it != saved_forward_value_input_names->end()) {
                return bindForwardValueInput(forward_node_index, saved_it->second);
            }
        }

        const ExprNode& source = forward_expr.nodes.at(forward_node_index);
        ExprNode clone = source;
#ifdef THOR_DEBUG
        clone.execution_provenance = ExpressionExecutionProvenance::Forward;
#endif
        switch (source.op) {
            case ExprOp::INPUT:
            case ExprOp::RUNTIME_SCALAR:
            case ExprOp::TENSOR_RUNTIME_SCALAR:
            case ExprOp::SCALAR_FP:
                return appendNonExecutingForwardValue(forward_node_index, std::move(clone));

            case ExprOp::FILL:
                // A constant: backward makes its own, rather than having the forward materialize and keep it. A stage
                // that reads the forward's tensor itself (retainedForwardValue, e.g. LayerNorm's gamma) still binds it.
                if (allow_recompute) {
                    const uint32_t value = appendNonExecutingForwardValue(forward_node_index, std::move(clone));
                    // So that a later retained read binds the forward's tensor instead of reusing this copy.
                    recomputed_forward_nodes.insert(forward_node_index);
                    return value;
                }
                return bindForwardValueInput(forward_node_index, makeForwardValueInputName(forward_node_index));

            case ExprOp::RESHAPE:
            case ExprOp::STRIDED_VIEW:
            case ExprOp::TRANSPOSE:
            case ExprOp::UNSQUEEZE:
            case ExprOp::SQUEEZE: {
                if (source.lhs == UINT32_MAX) {
                    throw std::runtime_error("Malformed non-executing forward alias requested by autodiff.");
                }
                clone.lhs = forwardValueImpl(source.lhs, allow_recompute);
                clone.rhs = UINT32_MAX;
                clone.aux = UINT32_MAX;
                const bool over_recomputed = recomputed_forward_nodes.contains(source.lhs);
                const uint32_t value = appendNonExecutingForwardValue(forward_node_index, std::move(clone));
                if (over_recomputed)
                    recordRecomputedValue(forward_node_index, value);
                return value;
            }

            case ExprOp::RAGGED_VALUEWISE_EXTENT: {
                if (source.lhs == UINT32_MAX || source.rhs == UINT32_MAX) {
                    throw std::runtime_error("Malformed ragged forward-value extent requested by autodiff.");
                }
                clone.lhs = forwardValueImpl(source.lhs, allow_recompute);
                clone.rhs = forwardValue(source.rhs);
                clone.aux = UINT32_MAX;
                const bool over_recomputed = recomputed_forward_nodes.contains(source.lhs);
                const uint32_t value = appendNonExecutingForwardValue(forward_node_index, std::move(clone));
                if (over_recomputed)
                    recordRecomputedValue(forward_node_index, value);
                return value;
            }

            default:
                if (allow_recompute && isRecomputedInBackward(forward_node_index)) {
                    // Rebuilt from the values it reads, inside backward's own kernels, so the forward keeps one
                    // value (the anchor) instead of every elementwise value derived from it.
                    if (source.lhs != UINT32_MAX)
                        clone.lhs = forwardValue(source.lhs);
                    if (source.rhs != UINT32_MAX)
                        clone.rhs = forwardValue(source.rhs);
                    if (source.aux != UINT32_MAX)
                        clone.aux = forwardValue(source.aux);
                    const uint32_t value = appendNonExecutingForwardValue(forward_node_index, std::move(clone));
                    recordRecomputedValue(forward_node_index, value);
                    return value;
                }
                return bindForwardValueInput(forward_node_index, makeForwardValueInputName(forward_node_index));
        }
    }

    // A backward node that recomputes a forward value (or is an alias of such a recompute), and the forward node it
    // recomputes: what retainedForStageOperand trades for the forward's tensor.
    void recordRecomputedValue(uint32_t forward_node_index, uint32_t value) {
        recomputed_forward_nodes.insert(forward_node_index);
        recomputed_value_forward_node[value] = forward_node_index;
    }

    // Recompute where it is free, retain where it is not. A recomputed forward value is free inside a fused kernel: the
    // kernel that reads it computes it from its anchor as part of work it does anyway, and the forward keeps one value
    // instead of each one derived from it. A stage reads its operands from memory (a matmul, a convolution, a
    // reduction, a norm, attention, a custom kernel: every stage-boundary op), so there a recompute is a stage of its
    // own, reading the anchor and writing the value again, a full pass over it, where the forward already wrote it (its
    // own stage read it there). Such an operand is read retained, as the forward wrote it, through the
    // value-preserving wrappers between them (casts, views, a ragged extent marker), which are rebuilt over it; a cast
    // the retained tensor is already stored in is dropped. Any other operand is returned as it is.
    uint32_t retainedForStageOperand(uint32_t operand) {
        if (operand == UINT32_MAX || operand >= grad_expr.nodes.size()) {
            return operand;
        }
        if (auto recomputed = recomputed_value_forward_node.find(operand); recomputed != recomputed_value_forward_node.end()) {
            return retainedForwardValue(recomputed->second);
        }
        const ExprOp op = grad_expr.nodes[operand].op;
        const uint32_t lhs = grad_expr.nodes[operand].lhs;
        const bool value_preserving_wrapper = op == ExprOp::CAST || op == ExprOp::RESHAPE || op == ExprOp::STRIDED_VIEW ||
                                              op == ExprOp::TRANSPOSE || op == ExprOp::UNSQUEEZE || op == ExprOp::SQUEEZE ||
                                              op == ExprOp::RAGGED_VALUEWISE_EXTENT;
        if (!value_preserving_wrapper || lhs == UINT32_MAX) {
            return operand;
        }
        const uint32_t source = retainedForStageOperand(lhs);
        if (source == lhs) {
            return operand;
        }
        ExprNode rebuilt = grad_expr.nodes[operand];
        if (op == ExprOp::CAST && rebuilt.output_dtype.has_value() && isKnownMaterializedAs(source, rebuilt.output_dtype.value())) {
            return source;
        }
        rebuilt.lhs = source;
        return push(std::move(rebuilt));
    }

    // Elementwise recompute. A forward value backward needs is either retained from the real forward or, when it is a
    // deterministic elementwise value, recomputed inside backward's own kernels from the values it reads (and retained
    // after all where a stage reads it: retainedForStageOperand). Recursing
    // through elementwise operands ends at "anchors": inputs and constants (free), the forward's public outputs (kept
    // anyway, so free to retain), and values from ops with a physical stage of their own (matmul, convolution,
    // reduction, norm, ...), which are retained. A value is recomputed when it depends on at most one retained anchor,
    // so recomputing never retains more than the value itself would have; GELU over a matmul then keeps only the
    // matmul output, not also normcdf(x) and x * normcdf(x).
    struct RecomputeAnchors {
        bool many = false;
        std::optional<uint32_t> anchor;  // Empty: depends only on free values.
    };

    void setPublicForwardOutputs(const std::vector<NamedOutput>& outputs) {
        for (const NamedOutput& output : outputs) {
            public_forward_output_nodes.insert(output.node_idx);
        }
    }

    uint32_t peelForwardAliases(uint32_t forward_node_index) const {
        uint32_t current = forward_node_index;
        while (current != UINT32_MAX && !public_forward_output_nodes.contains(current) &&
               isNonExecutingAliasOp(forward_expr.nodes.at(current).op)) {
            current = forward_expr.nodes.at(current).lhs;
        }
        return current;
    }

    RecomputeAnchors recomputeAnchors(uint32_t forward_node_index) {
        const uint32_t peeled = peelForwardAliases(forward_node_index);
        if (peeled == UINT32_MAX)
            return {.many = true};
        auto cached = recompute_anchors_by_node.find(peeled);
        if (cached != recompute_anchors_by_node.end())
            return cached->second;

        const ExprNode& node = forward_expr.nodes.at(peeled);
        RecomputeAnchors result;
        if (isFreeForwardRootOp(node.op) || public_forward_output_nodes.contains(peeled)) {
            result = {};
        } else if (!isRecomputableElementwiseOp(node.op)) {
            result = {.anchor = peeled};
        } else {
            for (uint32_t operand : {node.lhs, node.rhs, node.aux}) {
                if (operand == UINT32_MAX)
                    continue;
                const RecomputeAnchors operand_anchors = recomputeAnchors(operand);
                if (operand_anchors.many || (operand_anchors.anchor.has_value() && result.anchor.has_value() &&
                                             operand_anchors.anchor.value() != result.anchor.value())) {
                    result = {.many = true};
                    break;
                }
                if (operand_anchors.anchor.has_value())
                    result.anchor = operand_anchors.anchor;
            }
        }
        recompute_anchors_by_node.emplace(peeled, result);
        return result;
    }

    bool isRecomputedInBackward(uint32_t forward_node_index) {
        if (public_forward_output_nodes.contains(forward_node_index) ||
            !isRecomputableElementwiseOp(forward_expr.nodes.at(forward_node_index).op))
            return false;
        return !recomputeAnchors(forward_node_index).many;
    }

    uint32_t buildScaledByGemmFactor(uint32_t maybe_scale_node, double constant_scale, uint32_t value_node) {
        if (maybe_scale_node != UINT32_MAX) {
            uint32_t scale = forwardValue(maybe_scale_node);
            if (constant_scale != 1.0) {
                scale = mul(scalar(constant_scale), scale);
            }
            return mul(scale, value_node);
        }
        if (constant_scale != 1.0) {
            return mul(scalar(constant_scale), value_node);
        }
        return value_node;
    }

    void addContribution(uint32_t forward_node_index, uint32_t contrib_root) {
        if (forward_node_index >= node_grads.size()) {
            throw std::runtime_error("Autodiff addContribution node index out of range.");
        }

        if (isConstantLikeZero(contrib_root)) {
            return;
        }

        if (node_grads[forward_node_index].has_value()) {
            node_grads[forward_node_index] = add(node_grads[forward_node_index].value(), contrib_root);
        } else {
            node_grads[forward_node_index] = contrib_root;
        }
    }

    void initializeAdjoints() { node_grads.assign(forward_expr.nodes.size(), std::nullopt); }

    const std::optional<uint32_t>& gradOf(uint32_t forward_node_index) const { return node_grads.at(forward_node_index); }

    void setPackedRowMatmul(uint32_t node_idx, MatmulPackedRowBinding binding, uint64_t capacity, uint32_t column_groups = 1) {
        if (node_idx >= grad_expr.nodes.size()) {
            throw std::runtime_error("Autodiff packed-row matmul annotation node index out of range.");
        }
        ExprNode& node = grad_expr.nodes.at(node_idx);
        if (node.op != ExprOp::MATMUL) {
            throw std::runtime_error("Autodiff packed-row annotation requires a MATMUL node.");
        }
        node.matmul_packed_row_binding = binding;
        node.matmul_packed_row_capacity = capacity;
        node.matmul_column_groups = column_groups;
    }

    PhysicalExpression takeExpression() {
        // Preserve the forward root-input ABI even when a particular VJP no
        // longer reads one of those roots after a computed primal is supplied
        // through a retained-forward input. FusedEquation::compileBackward() has
        // historically accepted the original forward roots plus its upstream
        // gradient, and keeping an unused root in the ABI costs no execution.
        // Synthetic retained-forward inputs are appended independently.
        return std::move(grad_expr);
    }

   private:
    uint32_t appendNonExecutingForwardValue(uint32_t forward_node_index, ExprNode node) {
        const uint32_t node_idx = static_cast<uint32_t>(grad_expr.nodes.size());
        grad_expr.nodes.push_back(std::move(node));
        forward_value_to_grad_node_map.emplace(forward_node_index, node_idx);
        return node_idx;
    }

    std::string makeForwardValueInputName(uint32_t forward_node_index) const {
        const std::string base = "__thor_saved_forward_value_" + saved_forward_input_name_qualifier +
                                 std::to_string(forward_node_index);
        auto name_is_available = [&](const std::string& candidate) {
            return std::none_of(grad_expr.inputs.begin(), grad_expr.inputs.end(), [&](const NamedInput& input) {
                return input.name == candidate;
            });
        };
        if (name_is_available(base)) {
            return base;
        }
        for (uint32_t suffix = 1;; ++suffix) {
            const std::string candidate = base + "_" + std::to_string(suffix);
            if (name_is_available(candidate)) {
                return candidate;
            }
        }
    }

    std::string makeForwardPreactivationInputName(uint32_t forward_node_index) const {
        const std::string base = "__thor_saved_forward_preactivation_" + saved_forward_input_name_qualifier +
                                 std::to_string(forward_node_index);
        auto name_is_available = [&](const std::string& candidate) {
            return std::none_of(grad_expr.inputs.begin(), grad_expr.inputs.end(), [&](const NamedInput& input) {
                return input.name == candidate;
            });
        };
        if (name_is_available(base)) {
            return base;
        }
        for (uint32_t suffix = 1;; ++suffix) {
            const std::string candidate = base + "_" + std::to_string(suffix);
            if (name_is_available(candidate)) {
                return candidate;
            }
        }
    }

    uint32_t bindForwardValueInput(uint32_t forward_node_index, const std::string& backward_input_name) {
        if (backward_input_name.empty()) {
            throw std::runtime_error("Saved forward value binding has an empty backward input name.");
        }
        auto existing = forward_value_to_grad_node_map.find(forward_node_index);
        if (existing != forward_value_to_grad_node_map.end()) {
            return existing->second;
        }

        const ExprNode& source = forward_expr.nodes.at(forward_node_index);
        ExprNode saved_input{};
        saved_input.op = ExprOp::INPUT;
        saved_input.input_slot = grad_expr.getOrCreateInputSlot(backward_input_name);
        const std::optional<DataType> saved_dtype = savedForwardValueDType(source);
        saved_input.input_tensor_dtype = saved_dtype;
        saved_input.output_dtype = saved_dtype;
#ifdef THOR_DEBUG
        saved_input.execution_provenance = ExpressionExecutionProvenance::Forward;
#endif
        const uint32_t saved_index = static_cast<uint32_t>(grad_expr.nodes.size());
        grad_expr.nodes.push_back(std::move(saved_input));
        forward_value_to_grad_node_map.emplace(forward_node_index, saved_index);

        forward_value_requirements->push_back(ForwardValueRequirement{
            .forward_node_index = forward_node_index,
            .backward_input_name = backward_input_name,
        });
        return saved_index;
    }

    // Whether a view, or views of views, reads a strided view.
    bool readsAStridedView(uint32_t node_idx) const {
        const ExprNode& node = grad_expr.nodes.at(node_idx);
        if (node.op == ExprOp::STRIDED_VIEW) {
            return true;
        }
        return (node.op == ExprOp::RESHAPE || node.op == ExprOp::UNSQUEEZE || node.op == ExprOp::SQUEEZE) && readsAStridedView(node.lhs);
    }

    bool isKnownMaterializedAs(uint32_t node_idx, DataType dtype) const {
        if (node_idx >= grad_expr.nodes.size()) {
            throw std::runtime_error("BackwardGraphBuilder materialized-dtype query index out of range.");
        }

        const ExprNode& node = grad_expr.nodes.at(node_idx);
        switch (node.op) {
            case ExprOp::INPUT:
                return node.input_tensor_dtype.has_value() && node.input_tensor_dtype.value() == dtype;
            case ExprOp::RESHAPE:
            case ExprOp::STRIDED_VIEW:
            case ExprOp::UNSQUEEZE:
            case ExprOp::SQUEEZE:
                return isKnownMaterializedAs(node.lhs, dtype);
            case ExprOp::CAST:
                return node.output_dtype.has_value() && node.output_dtype.value() == dtype;
            default:
                // A non-alias producer feeding a matmul is emitted as its own
                // materialized stage by the execution planner.
                return node.output_dtype.has_value() && node.output_dtype.value() == dtype;
        }
    }

    uint32_t push(ExprNode node) {
        // A stage reads its value operands from memory: a recomputed forward value is read retained there
        // (retainedForStageOperand). Scales, offsets and other metadata operands are left as they are.
        if (isExpressionCompilerStageBoundaryOp(node.op)) {
            forEachNodeOperandSlotOfKind(node, [&](uint32_t& operand, LogicalDependencyKind kind) {
                if (kind == LogicalDependencyKind::Lhs || kind == LogicalDependencyKind::Rhs || kind == LogicalDependencyKind::Aux ||
                    kind == LogicalDependencyKind::Count) {
                    operand = retainedForStageOperand(operand);
                }
            });
        }
#ifdef THOR_DEBUG
        // Nodes constructed by BackwardGraphBuilder are genuine derivative
        // work. Forward producers are never recursively cloned into this graph.
        node.execution_provenance = ExpressionExecutionProvenance::BackwardGradient;
#endif
        const uint32_t idx = static_cast<uint32_t>(grad_expr.nodes.size());
        grad_expr.nodes.push_back(std::move(node));
        return idx;
    }

    const PhysicalExpression& forward_expr;
    const SavedForwardValueInputNames* saved_forward_value_input_names = nullptr;
    std::vector<ForwardValueRequirement> owned_forward_value_requirements;
    std::string saved_forward_input_name_qualifier;
    std::vector<ForwardValueRequirement>* forward_value_requirements = nullptr;
    PhysicalExpression grad_expr;
    // Retained-forward bindings are memoized by physical forward-node identity.
    // Different retained artifact kinds intentionally use different maps: a
    // MATMUL+GELU node may need both its public NodeOutput and its epilogue
    // auxiliary, but repeated requests for either artifact reuse one binding.
    std::unordered_map<uint32_t, uint32_t> forward_value_to_grad_node_map;
    std::unordered_map<uint32_t, RecomputeAnchors> recompute_anchors_by_node;
    // Forward nodes whose memoized backward value is a recompute (or an alias of one), not the forward's tensor.
    std::unordered_set<uint32_t> recomputed_forward_nodes;
    // Each such backward node, and the forward node it recomputes (recordRecomputedValue).
    std::unordered_map<uint32_t, uint32_t> recomputed_value_forward_node;
    std::unordered_set<uint32_t> public_forward_output_nodes;
    std::unordered_map<uint32_t, uint32_t> forward_preactivation_to_grad_node_map;

    // One adjoint slot per physical forward node is the reverse-mode identity
    // contract. addContribution() accumulates every downstream contribution into
    // this slot before the reverse sweep reaches that producer.
    std::vector<std::optional<uint32_t>> node_grads;
};

inline std::vector<uint64_t> applySqueezeDims(const std::vector<uint64_t>& input_dims, const std::vector<uint64_t>& squeeze_axes) {
    if (squeeze_axes.empty()) {
        return input_dims;
    }

    std::vector<uint64_t> normalized = squeeze_axes;
    std::sort(normalized.begin(), normalized.end());
    normalized.erase(std::unique(normalized.begin(), normalized.end()), normalized.end());

    if (normalized.size() == 1 && normalized[0] == UINT64_MAX) {
        std::vector<uint64_t> out_dims;
        out_dims.reserve(input_dims.size());
        for (uint64_t dim : input_dims) {
            if (dim != 1) {
                out_dims.push_back(dim);
            }
        }
        return out_dims;
    }

    std::vector<uint64_t> out_dims;
    out_dims.reserve(input_dims.size());
    size_t next_axis_i = 0;
    uint64_t next_axis = normalized.empty() ? UINT64_MAX : normalized[0];
    for (uint64_t axis = 0; axis < input_dims.size(); ++axis) {
        if (next_axis_i < normalized.size() && axis == next_axis) {
            if (input_dims[axis] != 1) {
                throw std::runtime_error("inferForwardNodeDims squeeze axes must refer to singleton dimensions.");
            }
            ++next_axis_i;
            next_axis = next_axis_i < normalized.size() ? normalized[next_axis_i] : UINT64_MAX;
            continue;
        }
        out_dims.push_back(input_dims[axis]);
    }

    if (next_axis_i != normalized.size()) {
        throw std::runtime_error("inferForwardNodeDims squeeze axes are invalid for the input rank.");
    }

    return out_dims;
}

}  // namespace ThorImplementation::autodiff_detail

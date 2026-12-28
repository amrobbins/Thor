// A stage's FLOPs and logical bytes: the fused-kernel node dims and per-node costs, the ragged and active-extent
// models, and the best-effort totals the stamped plan reports. Split from FusedEquation.cpp.
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/FusedEquationParts.h"
#include "Utilities/Expression/ExprTraversal.h"
#define THOR_EXPRESSION_TEST_HOOKS_IMPLEMENTATION
#include "Utilities/Expression/ExpressionTestHooks.h"
#include "Utilities/Expression/ExprShapeRules.h"
#undef THOR_EXPRESSION_TEST_HOOKS_IMPLEMENTATION
#include "Utilities/Expression/ExpressionDTypeResolution.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

using namespace std;
using DataType = ThorImplementation::DataType;

namespace ThorImplementation {

using namespace fused_equation_parts;

std::vector<uint64_t> resolveReductionAxesForInputRank(const std::vector<uint64_t>& reduction_axes, size_t input_rank) {
    if (!reduction_axes.empty()) {
        return reduction_axes;
    }

    std::vector<uint64_t> axes(input_rank);
    for (size_t i = 0; i < input_rank; ++i) {
        axes[i] = static_cast<uint64_t>(i);
    }
    return axes;
}

uint64_t checkedAddU64(uint64_t a, uint64_t b, const char* what) {
    unsigned __int128 s = static_cast<unsigned __int128>(a) + static_cast<unsigned __int128>(b);
    if (s > std::numeric_limits<uint64_t>::max()) {
        throw std::runtime_error(std::string("FLOP count overflow in ") + what + ".");
    }
    return static_cast<uint64_t>(s);
}

uint64_t checkedMulU64(uint64_t a, uint64_t b, const char* what) {
    unsigned __int128 p = static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b);
    if (p > std::numeric_limits<uint64_t>::max()) {
        throw std::runtime_error(std::string("FLOP count overflow in ") + what + ".");
    }
    return static_cast<uint64_t>(p);
}

uint64_t numelFromDims(const std::vector<uint64_t>& dims) {
    uint64_t n = 1;
    for (uint64_t d : dims) {
        n = checkedMulU64(n, d, "numelFromDims");
    }
    return n;
}

uint64_t reductionExtent(const std::vector<uint64_t>& input_dims, const std::vector<uint64_t>& reduction_axes) {
    const std::vector<uint64_t> axes = resolveReductionAxesForInputRank(reduction_axes, input_dims.size());
    uint64_t n = 1;
    for (uint64_t axis : axes) {
        if (axis >= input_dims.size()) {
            throw std::runtime_error("Reduction axis out of range while computing FLOPs.");
        }
        n = checkedMulU64(n, input_dims[axis], "reductionExtent");
    }
    return n;
}

uint64_t reductionSemanticFlops(ExprOp op, uint64_t output_numel, uint64_t reduce_extent) {
    if (output_numel == 0 || reduce_extent == 0) {
        return 0;
    }

    switch (op) {
        case ExprOp::REDUCE_SUM:
        case ExprOp::REDUCE_PROD:
        case ExprOp::REDUCE_MIN:
        case ExprOp::REDUCE_MAX:
        case ExprOp::REDUCE_ARGMIN:
        case ExprOp::REDUCE_ARGMAX:
            return checkedMulU64(output_numel, reduce_extent - 1, "reductionSemanticFlops");

        case ExprOp::REDUCE_AVG:
            return checkedMulU64(output_numel, reduce_extent, "reductionSemanticFlops");

        case ExprOp::REDUCE_NORM1: {
            const uint64_t per_output =
                checkedAddU64(checkedMulU64(2, reduce_extent, "reductionSemanticFlops"), 0, "reductionSemanticFlops") - 1;
            return checkedMulU64(output_numel, per_output, "reductionSemanticFlops");
        }

        case ExprOp::REDUCE_NORM2: {
            const uint64_t per_output = checkedMulU64(2, reduce_extent, "reductionSemanticFlops");
            return checkedMulU64(output_numel, per_output, "reductionSemanticFlops");
        }

        case ExprOp::REDUCE_SUM_SQUARES: {
            const uint64_t per_output = checkedMulU64(2, reduce_extent, "reductionSemanticFlops") - 1;
            return checkedMulU64(output_numel, per_output, "reductionSemanticFlops");
        }

        default:
            throw std::runtime_error("Unsupported reduction op while computing FLOPs.");
    }
}

static uint64_t perElementSemanticFlops(ExprOp op) {
    // Exhaustive over ExprOp (no default): a new op fails the build here until it is handled.
    switch (op) {
        case ExprOp::ADD:
        case ExprOp::SUB:
        case ExprOp::MUL:
        case ExprOp::DIV:
        case ExprOp::NEG:
        case ExprOp::ABS:
        case ExprOp::CEIL:
        case ExprOp::FLOOR:
        case ExprOp::ROUND:
        case ExprOp::TRUNC:
        case ExprOp::SQRT:
        case ExprOp::MIN:
        case ExprOp::MAX:
        case ExprOp::MIN_GRAD_LEFT:
        case ExprOp::MIN_GRAD_RIGHT:
        case ExprOp::MAX_GRAD_LEFT:
        case ExprOp::STOCHASTIC_ROUND_BF16:
        case ExprOp::STOCHASTIC_ROUND_FP16:
        case ExprOp::STOCHASTIC_ROUND_FP8_E4M3:
        case ExprOp::STOCHASTIC_ROUND_FP8_E5M2:
        case ExprOp::MAX_GRAD_RIGHT:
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
            return 1;
        case ExprOp::DROPOUT:
            // The keep test and the scale (a quarter of a Philox call is integer work, not counted).
            return 2;
        case ExprOp::BROADCAST_TO:
        case ExprOp::SCALE_GRADIENT:  // the value itself
            return 0;

        case ExprOp::POW:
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
        case ExprOp::TANH:
        case ExprOp::NORMCDF:
        case ExprOp::SIGMOID:
        case ExprOp::ROPE:
            return 10;

        case ExprOp::INPUT:
        case ExprOp::RUNTIME_SCALAR:
        case ExprOp::TENSOR_RUNTIME_SCALAR:
        case ExprOp::SCALAR_FP:
        case ExprOp::FILL:
        case ExprOp::RAGGED_VALUEWISE_EXTENT:
        case ExprOp::RESHAPE:
        case ExprOp::STRIDED_VIEW:
        case ExprOp::STRIDED_VIEW_BACKWARD:
        case ExprOp::UNSQUEEZE:
        case ExprOp::SQUEEZE:
            return 0;

        case ExprOp::SOFTMAX:
        case ExprOp::TRANSPOSE:
        case ExprOp::TAKE_ALONG_AXIS:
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
        case ExprOp::SEGMENTED_REDUCE_MEAN:
        case ExprOp::SEGMENTED_BROADCAST:
        case ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD:
        case ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD:
        case ExprOp::REDUCE_SUM_SQUARES:
        case ExprOp::RAGGED_SOFTMAX_BACKWARD:
        case ExprOp::LAYERNORM_BACKWARD_X:
        case ExprOp::LAYERNORM_BACKWARD_SCALE:
        case ExprOp::LAYERNORM_BACKWARD_BIAS:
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
            throw std::runtime_error("Unsupported per-element op while computing FLOPs.");
    }
    throwExprOpOutsideEnum(op, "perElementSemanticFlops");
}

std::vector<std::vector<uint64_t>> fused_equation_parts::inferFusedStageNodeDimsForReachable(const PhysicalExpression& expr,
                                                                                             const std::vector<std::vector<uint64_t>>& stage_input_dims,
                                                                                             const std::unordered_set<uint32_t>& reachable_nodes) {
    std::vector<std::vector<uint64_t>> node_dims(expr.nodes.size());

    for (size_t i = 0; i < expr.nodes.size(); ++i) {
        if (!reachable_nodes.contains(static_cast<uint32_t>(i))) {
            continue;
        }

        const ExprNode& node = expr.nodes[i];

        switch (node.op) {
            case ExprOp::INPUT: {
                if (node.input_slot >= stage_input_dims.size()) {
                    throw std::runtime_error("Stage input slot out of range during fused-stage shape inference.");
                }
                node_dims[i] = stage_input_dims[node.input_slot];
                break;
            }
            case ExprOp::RUNTIME_SCALAR:
            case ExprOp::TENSOR_RUNTIME_SCALAR:
            case ExprOp::SCALAR_FP:
                node_dims[i] = {1};
                break;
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
            case ExprOp::MIN:
            case ExprOp::MAX:
            case ExprOp::MIN_GRAD_LEFT:
            case ExprOp::MIN_GRAD_RIGHT:
            case ExprOp::MAX_GRAD_LEFT:
            case ExprOp::STOCHASTIC_ROUND_BF16:
            case ExprOp::STOCHASTIC_ROUND_FP16:
            case ExprOp::STOCHASTIC_ROUND_FP8_E4M3:
            case ExprOp::STOCHASTIC_ROUND_FP8_E5M2:
            case ExprOp::SCALE_GRADIENT:
            case ExprOp::MAX_GRAD_RIGHT: {
                try {
                    node_dims[i] = inferNodeOutputDims(expr, static_cast<uint32_t>(i), node_dims);
                } catch (const std::exception& e) {
                    std::ostringstream oss;
                    oss << "inferFusedStageNodeDimsForReachable binary-op broadcast failure"
                        << " local_node=" << i << " op=" << static_cast<int>(node.op) << " lhs=" << node.lhs << " rhs=" << node.rhs
                        << " lhs_dims=" << dimsToString(node_dims[node.lhs]) << " rhs_dims=" << dimsToString(node_dims[node.rhs])
                        << " reachable=" << (reachable_nodes.contains(static_cast<uint32_t>(i)) ? "true" : "false")
                        << " error=" << e.what();
                    throw std::runtime_error(oss.str());
                }
                break;
            }
            case ExprOp::WHERE: {
                try {
                    node_dims[i] = inferNodeOutputDims(expr, static_cast<uint32_t>(i), node_dims);
                } catch (const std::exception& e) {
                    std::ostringstream oss;
                    oss << "inferFusedStageNodeDimsForReachable where broadcast failure"
                        << " local_node=" << i << " cond=" << node.lhs << " true=" << node.rhs << " false=" << node.aux
                        << " cond_dims=" << dimsToString(node_dims[node.lhs]) << " true_dims=" << dimsToString(node_dims[node.rhs])
                        << " false_dims=" << dimsToString(node_dims[node.aux])
                        << " reachable=" << (reachable_nodes.contains(static_cast<uint32_t>(i)) ? "true" : "false")
                        << " error=" << e.what();
                    throw std::runtime_error(oss.str());
                }
                break;
            }
            case ExprOp::MATMUL:
            case ExprOp::GEMM:
                throw std::runtime_error("inferFusedStageNodeDimsForReachable encountered unexpected matmul/gemm op in fused stage.");
            case ExprOp::CONV2D:
            case ExprOp::CONV2D_BACKWARD_DATA:
            case ExprOp::CONV2D_BACKWARD_FILTER:
            case ExprOp::CONV3D:
            case ExprOp::CONV3D_BACKWARD_DATA:
            case ExprOp::CONV3D_BACKWARD_FILTER:
                throw std::runtime_error("inferFusedStageNodeDimsForReachable encountered unexpected convolution op in fused stage.");
            case ExprOp::REDUCE_MIN_BACKWARD:
            case ExprOp::REDUCE_MAX_BACKWARD:
            case ExprOp::SCAN_MIN_BACKWARD:
            case ExprOp::SCAN_MAX_BACKWARD:
            case ExprOp::SEGMENTED_SCAN_MIN_BACKWARD:
            case ExprOp::SEGMENTED_SCAN_MAX_BACKWARD:
            case ExprOp::SCAN:
            case ExprOp::ATTENTION:
            case ExprOp::ATTENTION_BACKWARD_Q:
            case ExprOp::ATTENTION_BACKWARD_K:
            case ExprOp::ATTENTION_BACKWARD_V:
            case ExprOp::ATTENTION_BACKWARD_BIAS:
            case ExprOp::EMBEDDING_LOOKUP:
            case ExprOp::CUDA_KERNEL_OUTPUT:
            case ExprOp::SEGMENTED_SCAN:
            case ExprOp::SEGMENTED_REDUCE_SUM:
            case ExprOp::SEGMENTED_REDUCE_MIN:
            case ExprOp::SEGMENTED_REDUCE_MAX:
            case ExprOp::SEGMENTED_REDUCE_MEAN:
            case ExprOp::SEGMENTED_BROADCAST:
            case ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD:
            case ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD:
            case ExprOp::DIRECT_CONV1D:
            case ExprOp::DIRECT_CONV1D_BACKWARD_X:
            case ExprOp::DIRECT_CONV1D_BACKWARD_FILTER:
            case ExprOp::DIRECT_CONV1D_BACKWARD_BIAS:
            case ExprOp::DIRECT_CONVND:
            case ExprOp::DIRECT_CONVND_BACKWARD_X:
            case ExprOp::DIRECT_CONVND_BACKWARD_FILTER:
            case ExprOp::DIRECT_CONVND_BACKWARD_BIAS:
            case ExprOp::FP8_QUANTIZE_BLOCKS:
            case ExprOp::FP8_BLOCKS_ALONG_ROWS:
            case ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS:
            case ExprOp::FP8_BLOCKS_ALONG_COLUMNS:
            case ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS:
            case ExprOp::TAKE_ALONG_AXIS_BACKWARD:
            case ExprOp::POOL:
            case ExprOp::POOL_BACKWARD:
            case ExprOp::UPSAMPLE:
            case ExprOp::UPSAMPLE_BACKWARD:
                throw std::runtime_error("inferFusedStageNodeDimsForReachable encountered unknown ExprOp.");
            default:
                node_dims[i] = inferNodeOutputDims(expr, static_cast<uint32_t>(i), node_dims);
                break;
        }
    }

    return node_dims;
}

static uint64_t computeFusedStageNodeFlops(const PhysicalExpression& expr,
                                            const std::vector<std::vector<uint64_t>>& node_dims,
                                            size_t node_idx) {
    if (node_idx >= expr.nodes.size() || node_idx >= node_dims.size()) {
        throw std::runtime_error("Fused-stage FLOP accounting node index is out of range.");
    }

    const ExprNode& node = expr.nodes[node_idx];
    switch (node.op) {
        case ExprOp::INPUT:
        case ExprOp::RUNTIME_SCALAR:
        case ExprOp::TENSOR_RUNTIME_SCALAR:
        case ExprOp::SCALAR_FP:
        case ExprOp::FILL:
        case ExprOp::RAGGED_VALUEWISE_EXTENT:
        case ExprOp::RESHAPE:
        case ExprOp::STRIDED_VIEW:
        case ExprOp::STRIDED_VIEW_BACKWARD:
        case ExprOp::UNSQUEEZE:
        case ExprOp::SQUEEZE:
        case ExprOp::TRANSPOSE:
        case ExprOp::TAKE_ALONG_AXIS:
            return 0;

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
        case ExprOp::WHERE:
        case ExprOp::DROPOUT:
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
        case ExprOp::LOGICAL_NOT:
        case ExprOp::CAST:
        case ExprOp::BROADCAST_TO:
        case ExprOp::ROPE:
        case ExprOp::MIN:
        case ExprOp::MAX:
        case ExprOp::MIN_GRAD_LEFT:
        case ExprOp::MIN_GRAD_RIGHT:
        case ExprOp::MAX_GRAD_LEFT:
        case ExprOp::STOCHASTIC_ROUND_BF16:
        case ExprOp::STOCHASTIC_ROUND_FP16:
        case ExprOp::STOCHASTIC_ROUND_FP8_E4M3:
        case ExprOp::STOCHASTIC_ROUND_FP8_E5M2:
        case ExprOp::SCALE_GRADIENT:
        case ExprOp::MAX_GRAD_RIGHT:
            return checkedMulU64(
                numelFromDims(node_dims[node_idx]), perElementSemanticFlops(node.op), "computeFusedStageFlops");

        case ExprOp::REDUCE_SUM:
        case ExprOp::REDUCE_PROD:
        case ExprOp::REDUCE_MIN:
        case ExprOp::REDUCE_MAX:
        case ExprOp::REDUCE_ARGMIN:
        case ExprOp::REDUCE_ARGMAX:
        case ExprOp::REDUCE_AVG:
        case ExprOp::REDUCE_NORM1:
        case ExprOp::REDUCE_NORM2:
        case ExprOp::REDUCE_SUM_SQUARES: {
            const uint64_t out_numel = numelFromDims(node_dims[node_idx]);
            const uint64_t red_extent = reductionExtent(node_dims[node.lhs], node.reduction_axes);
            return reductionSemanticFlops(node.op, out_numel, red_extent);
        }

        case ExprOp::CUDA_KERNEL_OUTPUT:
        case ExprOp::EINSUM:
        case ExprOp::EINSUM_BACKWARD:
        case ExprOp::SCAN:
        case ExprOp::SEGMENTED_SCAN:
        case ExprOp::SEGMENTED_REDUCE_SUM:
        case ExprOp::SEGMENTED_REDUCE_MIN:
        case ExprOp::SEGMENTED_REDUCE_MAX:
        case ExprOp::SEGMENTED_REDUCE_MEAN:
        case ExprOp::SEGMENTED_BROADCAST:
        case ExprOp::EMBEDDING_LOOKUP:
        case ExprOp::SOFTMAX:
        case ExprOp::RAGGED_SOFTMAX_BACKWARD:
        case ExprOp::ATTENTION:
        case ExprOp::ATTENTION_BACKWARD_Q:
        case ExprOp::ATTENTION_BACKWARD_K:
        case ExprOp::ATTENTION_BACKWARD_V:
        case ExprOp::ATTENTION_BACKWARD_BIAS:
        case ExprOp::MATMUL:
        case ExprOp::GEMM:
        case ExprOp::CONV2D:
        case ExprOp::CONV2D_BACKWARD_DATA:
        case ExprOp::CONV2D_BACKWARD_FILTER:
        case ExprOp::CONV3D:
        case ExprOp::CONV3D_BACKWARD_DATA:
        case ExprOp::CONV3D_BACKWARD_FILTER:
        case ExprOp::DIRECT_CONV1D:
        case ExprOp::DIRECT_CONV1D_BACKWARD_X:
        case ExprOp::DIRECT_CONV1D_BACKWARD_FILTER:
        case ExprOp::DIRECT_CONV1D_BACKWARD_BIAS:
        case ExprOp::DIRECT_CONVND:
        case ExprOp::DIRECT_CONVND_BACKWARD_X:
        case ExprOp::DIRECT_CONVND_BACKWARD_FILTER:
        case ExprOp::DIRECT_CONVND_BACKWARD_BIAS:
        case ExprOp::FP8_QUANTIZE_BLOCKS:
        case ExprOp::FP8_BLOCKS_ALONG_ROWS:
        case ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS:
        case ExprOp::FP8_BLOCKS_ALONG_COLUMNS:
        case ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS:
        case ExprOp::RMSNORM:
        case ExprOp::LAYERNORM:
        case ExprOp::RMSNORM_BACKWARD_X:
        case ExprOp::RMSNORM_BACKWARD_SCALE:
        case ExprOp::LAYERNORM_BACKWARD_X:
        case ExprOp::LAYERNORM_BACKWARD_SCALE:
        case ExprOp::LAYERNORM_BACKWARD_BIAS:
        case ExprOp::REDUCE_MIN_BACKWARD:
        case ExprOp::REDUCE_MAX_BACKWARD:
        case ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD:
        case ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD:
        case ExprOp::SCAN_MIN_BACKWARD:
        case ExprOp::SCAN_MAX_BACKWARD:
        case ExprOp::SEGMENTED_SCAN_MIN_BACKWARD:
        case ExprOp::SEGMENTED_SCAN_MAX_BACKWARD:
        case ExprOp::TAKE_ALONG_AXIS_BACKWARD:
        case ExprOp::POOL:
        case ExprOp::POOL_BACKWARD:
        case ExprOp::UPSAMPLE:
        case ExprOp::UPSAMPLE_BACKWARD:
            throw std::runtime_error("Unexpected staged op inside fused kernel while computing FLOPs.");
    }
    throw std::runtime_error("Unknown fused expression op while computing FLOPs.");
}

uint64_t fused_equation_parts::computeFusedStageFlops(const PhysicalExpression& expr,
                                                      const std::vector<std::vector<uint64_t>>& stage_input_dims,
                                                      const std::vector<CompiledStageOutput>& outputs,
                                                      const std::vector<uint32_t>& logical_node_multiplicities) {
    if (!logical_node_multiplicities.empty() && logical_node_multiplicities.size() != expr.nodes.size()) {
        throw std::runtime_error("Fused-stage logical node multiplicity metadata does not match the physical node count.");
    }
    std::unordered_set<uint32_t> reachable_nodes;
    for (const CompiledStageOutput& out : outputs) {
        collectReachableLocalNodes(expr, out.local_node_idx, reachable_nodes);
    }

    const std::vector<std::vector<uint64_t>> node_dims =
        inferFusedStageNodeDimsForReachable(expr, stage_input_dims, reachable_nodes);

    uint64_t total = 0;
    for (size_t i = 0; i < expr.nodes.size(); ++i) {
        if (!reachable_nodes.contains(static_cast<uint32_t>(i))) {
            continue;
        }
        const uint64_t node_flops = computeFusedStageNodeFlops(expr, node_dims, i);
        const uint64_t multiplicity = logical_node_multiplicities.empty() ? 1u : logical_node_multiplicities[i];
        const uint64_t logical_node_flops = checkedMulU64(node_flops, multiplicity, "computeFusedStageFlops");
        total = checkedAddU64(total, logical_node_flops, "computeFusedStageFlops");
    }
    return total;
}

static bool fusedStageNodeIsPureStructuralAlias(ExprOp op) {
    switch (op) {
        case ExprOp::RAGGED_VALUEWISE_EXTENT:
        case ExprOp::RESHAPE:
        case ExprOp::STRIDED_VIEW:
        case ExprOp::UNSQUEEZE:
        case ExprOp::SQUEEZE:
        case ExprOp::TRANSPOSE:
        case ExprOp::BROADCAST_TO:
            return true;
        default:
            return false;
    }
}

static std::vector<bool> inferFusedStageTensorValueFlags(const PhysicalExpression& expr,
                                                         const std::unordered_set<uint32_t>& reachable_nodes) {
    std::vector<bool> is_tensor_value(expr.nodes.size(), false);
    for (size_t i = 0; i < expr.nodes.size(); ++i) {
        if (!reachable_nodes.contains(static_cast<uint32_t>(i))) {
            continue;
        }

        const ExprNode& node = expr.nodes[i];
        switch (node.op) {
            case ExprOp::INPUT:
            case ExprOp::TENSOR_RUNTIME_SCALAR:
            case ExprOp::FILL:
                is_tensor_value[i] = true;
                continue;
            case ExprOp::RUNTIME_SCALAR:
            case ExprOp::SCALAR_FP:
                is_tensor_value[i] = false;
                continue;
            default:
                break;
        }

        if (fusedStageNodeIsPureStructuralAlias(node.op)) {
            // These APIs define tensor-shaped logical values even when their
            // source is a scalar expression (for example scalar broadcast_to).
            // They remain zero-byte operations themselves; a downstream
            // consumer charges the logical tensor read.
            is_tensor_value[i] = true;
            continue;
        }

        auto inherits_tensor_value = [&](uint32_t parent_idx) {
            return parent_idx != UINT32_MAX && parent_idx < i && is_tensor_value[parent_idx];
        };
        bool tensor_result = inherits_tensor_value(node.lhs);
        if (Expression::isBinaryOp(node.op) || Expression::isTernaryOp(node.op)) {
            tensor_result = tensor_result || inherits_tensor_value(node.rhs);
        }
        if (Expression::isTernaryOp(node.op)) {
            tensor_result = tensor_result || inherits_tensor_value(node.aux);
        }
        is_tensor_value[i] = tensor_result;
    }
    return is_tensor_value;
}

static uint64_t fusedStageLogicalTensorValueBytes(const PhysicalExpression& expr,
                                                  const std::vector<std::vector<uint64_t>>& node_dims,
                                                  const std::vector<bool>& is_tensor_value,
                                                  uint32_t node_idx) {
    if (node_idx == UINT32_MAX || node_idx >= expr.nodes.size() || node_idx >= node_dims.size() ||
        node_idx >= is_tensor_value.size()) {
        throw std::runtime_error("Fused-stage logical-byte accounting node index is out of range.");
    }
    if (!is_tensor_value[node_idx]) {
        return 0;
    }

    const ExprNode& value_node = expr.nodes[node_idx];
    if (value_node.op == ExprOp::BROADCAST_TO) {
        if (value_node.lhs == UINT32_MAX) {
            throw std::runtime_error("Fused-stage logical-byte broadcast alias is missing its source.");
        }
        // BROADCAST_TO is a zero-copy logical alias. Charge a consumer for the
        // distinct source payload once, matching ordinary implicit broadcasting,
        // rather than pretending the expanded index domain was materialized.
        return fusedStageLogicalTensorValueBytes(expr, node_dims, is_tensor_value, value_node.lhs);
    }

    const std::optional<DataType> storage_dtype =
        value_node.op == ExprOp::TENSOR_RUNTIME_SCALAR && value_node.input_tensor_dtype.has_value()
            ? value_node.input_tensor_dtype
            : materializedValueStorageDType(expr, node_idx);
    if (!storage_dtype.has_value()) {
        throw std::runtime_error("Fused-stage logical-byte accounting could not resolve tensor storage dtype.");
    }
    const float element_size_float = TensorDescriptor::getElementSizeInBytes(storage_dtype.value());
    const uint64_t element_size_bytes = static_cast<uint64_t>(element_size_float);
    if (element_size_bytes == 0 || static_cast<float>(element_size_bytes) != element_size_float) {
        throw std::runtime_error("Fused-stage logical-byte accounting requires a whole-byte tensor storage dtype.");
    }
    return checkedMulU64(
        numelFromDims(node_dims[node_idx]), element_size_bytes, "fusedStageLogicalTensorValueBytes");
}

static uint64_t computeFusedStageNodeLogicalBytes(const PhysicalExpression& expr,
                                                  const std::vector<std::vector<uint64_t>>& node_dims,
                                                  const std::vector<bool>& is_tensor_value,
                                                  size_t node_idx) {
    if (node_idx >= expr.nodes.size() || node_idx >= node_dims.size() || node_idx >= is_tensor_value.size()) {
        throw std::runtime_error("Fused-stage logical-byte accounting node index is out of range.");
    }

    const ExprNode& node = expr.nodes[node_idx];
    switch (node.op) {
        case ExprOp::INPUT:
        case ExprOp::RUNTIME_SCALAR:
        case ExprOp::TENSOR_RUNTIME_SCALAR:
        case ExprOp::SCALAR_FP:
            // Source values are charged when a logical operation consumes them.
            return 0;
        case ExprOp::FILL:
            // FILL has no tensor operand but logically produces a tensor result.
            return fusedStageLogicalTensorValueBytes(
                expr, node_dims, is_tensor_value, static_cast<uint32_t>(node_idx));
        default:
            break;
    }

    // Reshape/transpose/view/broadcast operations describe logical aliases or
    // index-domain views. They do not themselves create a logical tensor read
    // or write. A downstream authored operation charges a read of the aliased
    // logical value using that value's resolved shape and storage dtype.
    if (fusedStageNodeIsPureStructuralAlias(node.op)) {
        return 0;
    }

    // Count each authored tensor operand once at its logical payload size and
    // count the authored result once. This models model-level tensor movement,
    // not repeated physical loads caused by indexing, tiling, cache misses, or
    // another implementation detail. Repeated operand positions remain repeated
    // logical reads (for example x + x).
    uint64_t total = 0;
    auto add_operand = [&](uint32_t operand_idx) {
        if (operand_idx == UINT32_MAX) {
            return;
        }
        total = checkedAddU64(
            total,
            fusedStageLogicalTensorValueBytes(expr, node_dims, is_tensor_value, operand_idx),
            "computeFusedStageNodeLogicalBytes");
    };

    // Every operand a fused kernel reads: lhs / rhs / aux by arity and RoPE's optional sequence-length and position
    // tensors, which affect the authored computation and so are logical operand reads when tensor-backed.
    forEachNodeOperandOfKind(node, [&](uint32_t operand, LogicalDependencyKind kind) {
        if (isFusableOperandKind(kind)) {
            add_operand(operand);
        }
    });

    total = checkedAddU64(
        total,
        fusedStageLogicalTensorValueBytes(
            expr, node_dims, is_tensor_value, static_cast<uint32_t>(node_idx)),
        "computeFusedStageNodeLogicalBytes");
    return total;
}

static uint64_t computeFusedStageLogicalBytes(
    const PhysicalExpression& expr,
    const std::vector<std::vector<uint64_t>>& stage_input_dims,
    const std::vector<CompiledStageOutput>& outputs,
    const std::vector<uint32_t>& logical_node_multiplicities = {}) {
    if (!logical_node_multiplicities.empty() && logical_node_multiplicities.size() != expr.nodes.size()) {
        throw std::runtime_error("Fused-stage logical node multiplicity metadata does not match the physical node count.");
    }

    std::unordered_set<uint32_t> reachable_nodes;
    for (const CompiledStageOutput& out : outputs) {
        collectReachableLocalNodes(expr, out.local_node_idx, reachable_nodes);
    }
    const std::vector<std::vector<uint64_t>> node_dims =
        inferFusedStageNodeDimsForReachable(expr, stage_input_dims, reachable_nodes);
    const std::vector<bool> is_tensor_value = inferFusedStageTensorValueFlags(expr, reachable_nodes);

    uint64_t total = 0;
    for (size_t i = 0; i < expr.nodes.size(); ++i) {
        if (!reachable_nodes.contains(static_cast<uint32_t>(i))) {
            continue;
        }
        const uint64_t node_bytes = computeFusedStageNodeLogicalBytes(expr, node_dims, is_tensor_value, i);
        const uint64_t multiplicity = logical_node_multiplicities.empty() ? 1u : logical_node_multiplicities[i];
        const uint64_t authored_node_bytes =
            checkedMulU64(node_bytes, multiplicity, "computeFusedStageLogicalBytes");
        total = checkedAddU64(total, authored_node_bytes, "computeFusedStageLogicalBytes");
    }
    return total;
}

// Whether a value of these dims spans the packed capacity of a ragged stage: its leading dim is the capacity (or, rank 1,
// a whole number of capacities).
static bool dimsSpanPackedCapacity(const std::vector<uint64_t>& dims, uint64_t max_active_values) {
    if (dims.empty()) {
        return false;
    }
    if (dims.size() >= 2) {
        return dims.front() == max_active_values;
    }
    return dims.front() >= max_active_values && dims.front() % max_active_values == 0;
}

// The packed value domain of a ragged fused stage: the numel of one packed-capacity value for each row width its
// markers carry, and the stage inputs of exactly that size (other than the partition carrier).
struct PackedValueDomain {
    std::unordered_set<uint64_t> value_numels;
    std::unordered_set<uint32_t> input_slots;
};

static PackedValueDomain packedValueDomain(const std::vector<std::vector<uint64_t>>& stage_input_dims,
                                           uint32_t partition_input_slot,
                                           uint64_t max_active_values,
                                           const std::unordered_set<uint64_t>& elements_per_value,
                                           const char* where) {
    PackedValueDomain domain;
    for (uint64_t width : elements_per_value) {
        domain.value_numels.insert(checkedMulU64(max_active_values, width, where));
    }
    for (uint32_t input_slot = 0; input_slot < stage_input_dims.size(); ++input_slot) {
        const std::vector<uint64_t>& dims = stage_input_dims[input_slot];
        if (input_slot != partition_input_slot && !dims.empty() && domain.value_numels.contains(numelFromDims(dims))) {
            domain.input_slots.insert(input_slot);
        }
    }
    return domain;
}

// A ragged fused stage evaluates only the active values of its packed domain. A packed-value constant (an autodiff seed
// or zero gradient) is produced over that domain alone, as a packed input is read over it.
static bool isPackedValueFill(const ExprNode& node,
                              const std::vector<uint64_t>& dims,
                              uint64_t max_active_values,
                              const std::unordered_set<uint64_t>& packed_value_numels) {
    return node.op == ExprOp::FILL && dimsSpanPackedCapacity(dims, max_active_values) &&
           packed_value_numels.contains(numelFromDims(dims));
}

static std::optional<RaggedFusedStageByteModelSpec> computeActiveExtentFusedStageLogicalByteModel(
    const PhysicalExpression& expr,
    const std::vector<std::vector<uint64_t>>& stage_input_dims,
    const std::vector<CompiledStageOutput>& outputs,
    uint64_t max_active_values,
    const PackedValueDomain& packed_domain,
    const std::vector<uint32_t>& logical_node_multiplicities = {}) {
    if (!logical_node_multiplicities.empty() && logical_node_multiplicities.size() != expr.nodes.size()) {
        throw std::runtime_error(
            "Active-extent fused logical-byte node multiplicity metadata does not match the physical node count.");
    }
    if (max_active_values == 0 || packed_domain.input_slots.empty()) {
        return std::nullopt;
    }

    std::unordered_set<uint32_t> reachable_nodes;
    for (const CompiledStageOutput& out : outputs) {
        collectReachableLocalNodes(expr, out.local_node_idx, reachable_nodes);
    }
    const std::vector<std::vector<uint64_t>> node_dims =
        inferFusedStageNodeDimsForReachable(expr, stage_input_dims, reachable_nodes);
    const std::vector<bool> is_tensor_value = inferFusedStageTensorValueFlags(expr, reachable_nodes);

    std::vector<bool> active_extent_node(expr.nodes.size(), false);
    for (size_t i = 0; i < expr.nodes.size(); ++i) {
        if (!reachable_nodes.contains(static_cast<uint32_t>(i))) {
            continue;
        }
        const ExprNode& node = expr.nodes[i];
        if (node.op == ExprOp::INPUT) {
            active_extent_node[i] = packed_domain.input_slots.contains(node.input_slot);
            continue;
        }
        if (isPackedValueFill(node, node_dims[i], max_active_values, packed_domain.value_numels)) {
            active_extent_node[i] = true;
            continue;
        }
        if (node.op == ExprOp::RAGGED_VALUEWISE_EXTENT) {
            // The marker preserves the active packed domain for downstream
            // fused operations. Canonical RaggedExpression value inputs are
            // seeded through packed_domain.input_slots; the structural marker
            // itself contributes no logical tensor bytes.
            active_extent_node[i] = true;
            continue;
        }
        auto inherit = [&](uint32_t input_node) {
            return input_node != UINT32_MAX && input_node < i && active_extent_node[input_node];
        };
        active_extent_node[i] = inherit(node.lhs) || inherit(node.rhs) || inherit(node.aux);
    }

    uint64_t bytes_per_active_value = 0;
    uint64_t fixed_bytes_when_nonempty = 0;
    bool valid_model = true;

    auto add_value = [&](uint32_t value_idx, uint64_t multiplicity) {
        if (!valid_model || value_idx == UINT32_MAX) {
            return;
        }
        const uint64_t bytes = fusedStageLogicalTensorValueBytes(expr, node_dims, is_tensor_value, value_idx);
        if (bytes == 0) {
            return;
        }
        const uint64_t authored_bytes =
            checkedMulU64(bytes, multiplicity, "computeActiveExtentFusedStageLogicalByteModel");
        if (active_extent_node[value_idx]) {
            if (authored_bytes % max_active_values != 0) {
                valid_model = false;
                return;
            }
            bytes_per_active_value = checkedAddU64(
                bytes_per_active_value,
                authored_bytes / max_active_values,
                "computeActiveExtentFusedStageLogicalByteModel");
        } else {
            fixed_bytes_when_nonempty = checkedAddU64(
                fixed_bytes_when_nonempty,
                authored_bytes,
                "computeActiveExtentFusedStageLogicalByteModel");
        }
    };

    for (size_t i = 0; i < expr.nodes.size() && valid_model; ++i) {
        if (!reachable_nodes.contains(static_cast<uint32_t>(i))) {
            continue;
        }
        const ExprNode& node = expr.nodes[i];
        const uint64_t multiplicity = logical_node_multiplicities.empty() ? 1u : logical_node_multiplicities[i];
        switch (node.op) {
            case ExprOp::INPUT:
            case ExprOp::RUNTIME_SCALAR:
            case ExprOp::TENSOR_RUNTIME_SCALAR:
            case ExprOp::SCALAR_FP:
                continue;
            case ExprOp::FILL:
                add_value(static_cast<uint32_t>(i), multiplicity);
                continue;
            default:
                break;
        }
        if (fusedStageNodeIsPureStructuralAlias(node.op)) {
            continue;
        }

        forEachNodeOperandOfKind(node, [&](uint32_t operand, LogicalDependencyKind kind) {
            if (isFusableOperandKind(kind)) {
                add_value(operand, multiplicity);
            }
        });
        add_value(static_cast<uint32_t>(i), multiplicity);
    }

    if (!valid_model) {
        return std::nullopt;
    }
    return RaggedFusedStageByteModelSpec{
        .offsets_input_slot = UINT32_MAX,
        .batch_size = 0,
        .max_active_values = max_active_values,
        .bytes_per_active_value = bytes_per_active_value,
        .fixed_bytes_when_nonempty = fixed_bytes_when_nonempty,
    };
}

static std::optional<RaggedFusedStageFlopModelSpec> computeActiveExtentFusedStageFlopModel(
    const PhysicalExpression& expr,
    const std::vector<std::vector<uint64_t>>& stage_input_dims,
    const std::vector<CompiledStageOutput>& outputs,
    uint64_t max_active_values,
    const PackedValueDomain& packed_domain,
    const std::vector<uint32_t>& logical_node_multiplicities = {}) {
    if (!logical_node_multiplicities.empty() && logical_node_multiplicities.size() != expr.nodes.size()) {
        throw std::runtime_error("Active-extent fused logical node multiplicity metadata does not match the physical node count.");
    }
    if (max_active_values == 0 || packed_domain.input_slots.empty()) {
        return std::nullopt;
    }

    std::unordered_set<uint32_t> reachable_nodes;
    for (const CompiledStageOutput& out : outputs) {
        collectReachableLocalNodes(expr, out.local_node_idx, reachable_nodes);
    }
    const std::vector<std::vector<uint64_t>> node_dims =
        inferFusedStageNodeDimsForReachable(expr, stage_input_dims, reachable_nodes);

    // Track whether each fused node belongs to the packed-ragged value domain.
    // This is intentionally driven from the actual packed input slots, not by
    // inventing smaller synthetic tensor shapes.  Views, autodiff scatters and
    // row-local broadcasts can preserve the runtime active prefix while keeping
    // placement-time capacity shapes that are not mutually broadcastable after
    // an artificial capacity rewrite.
    std::vector<bool> active_extent_node(expr.nodes.size(), false);
    uint64_t flops_per_active_value = 0;
    uint64_t fixed_flops_when_nonempty = 0;

    for (size_t i = 0; i < expr.nodes.size(); ++i) {
        if (!reachable_nodes.contains(static_cast<uint32_t>(i))) {
            continue;
        }

        const ExprNode& node = expr.nodes[i];
        if (node.op == ExprOp::INPUT) {
            active_extent_node[i] = packed_domain.input_slots.contains(node.input_slot);
        } else if (isPackedValueFill(node, node_dims[i], max_active_values, packed_domain.value_numels)) {
            active_extent_node[i] = true;
        } else {
            auto inherit = [&](uint32_t input_node) {
                return input_node != UINT32_MAX && input_node < i && active_extent_node[input_node];
            };
            active_extent_node[i] = inherit(node.lhs) || inherit(node.rhs) || inherit(node.aux);
        }

        const uint64_t physical_node_flops = computeFusedStageNodeFlops(expr, node_dims, i);
        const uint64_t multiplicity = logical_node_multiplicities.empty() ? 1u : logical_node_multiplicities[i];
        const uint64_t node_flops =
            checkedMulU64(physical_node_flops, multiplicity, "computeActiveExtentFusedStageFlopModel");
        if (node_flops == 0) {
            continue;
        }

        if (active_extent_node[i]) {
            if (!dimsSpanPackedCapacity(node_dims[i], max_active_values)) {
                // A non-zero fused computation that consumes the active packed
                // domain but reduces it to a fixed-size result needs a different
                // runtime model.  Such reductions are normally split into their
                // own stages; preserve correctness by declining dynamic fused
                // accounting if one is ever encountered here.
                return std::nullopt;
            }
            if (node_flops % max_active_values != 0) {
                return std::nullopt;
            }
            flops_per_active_value = checkedAddU64(
                flops_per_active_value,
                node_flops / max_active_values,
                "computeActiveExtentFusedStageFlopModel");
        } else {
            fixed_flops_when_nonempty = checkedAddU64(
                fixed_flops_when_nonempty, node_flops, "computeActiveExtentFusedStageFlopModel");
        }
    }

    return RaggedFusedStageFlopModelSpec{
        .offsets_input_slot = UINT32_MAX,
        .batch_size = 0,
        .max_active_values = max_active_values,
        .flops_per_active_value = flops_per_active_value,
        .fixed_flops_when_nonempty = fixed_flops_when_nonempty,
    };
}

static std::optional<RaggedFusedStageFlopModelSpec> computeRaggedFusedStageFlopModel(
    const PhysicalExpression& expr,
    const std::vector<std::vector<uint64_t>>& stage_input_dims,
    const std::vector<CompiledStageOutput>& outputs,
    const std::vector<uint32_t>& logical_node_multiplicities = {}) {
    struct MarkerMetadata {
        uint32_t partition_input_slot = UINT32_MAX;
        RaggedRuntimeExtentSource source = RaggedRuntimeExtentSource::DEVICE_OFFSETS;
        uint64_t batch_size = 0;
        uint64_t max_active_values = 0;
        std::unordered_set<uint64_t> elements_per_value;
    };

    std::optional<MarkerMetadata> marker_metadata;
    for (const ExprNode& node : expr.nodes) {
        if (node.op != ExprOp::RAGGED_VALUEWISE_EXTENT) {
            continue;
        }
        if (node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
            throw std::runtime_error("Ragged fused FLOP accounting encountered an invalid runtime-extent marker.");
        }
        const ExprNode& partition_node = expr.nodes[node.rhs];
        if (partition_node.op != ExprOp::INPUT || partition_node.input_slot >= stage_input_dims.size()) {
            throw std::runtime_error("Ragged fused FLOP accounting requires a direct partition input.");
        }
        if (node.ragged_runtime_batch_size == 0 || node.ragged_runtime_max_active_values == 0 ||
            node.ragged_runtime_elements_per_value == 0) {
            throw std::runtime_error("Ragged fused FLOP accounting requires non-zero runtime-extent metadata.");
        }

        if (!marker_metadata.has_value()) {
            marker_metadata = MarkerMetadata{
                .partition_input_slot = partition_node.input_slot,
                .source = node.ragged_runtime_extent_source,
                .batch_size = node.ragged_runtime_batch_size,
                .max_active_values = node.ragged_runtime_max_active_values,
                .elements_per_value = {},
            };
        } else if (marker_metadata->partition_input_slot != partition_node.input_slot ||
                   marker_metadata->source != node.ragged_runtime_extent_source ||
                   marker_metadata->batch_size != node.ragged_runtime_batch_size ||
                   marker_metadata->max_active_values != node.ragged_runtime_max_active_values) {
            // Independent row partitions cannot share one runtime active-value
            // counter.  Keep the valid graph and use its existing static stage
            // estimate instead of attaching an incorrect dynamic model.
            return std::nullopt;
        }
        marker_metadata->elements_per_value.insert(node.ragged_runtime_elements_per_value);
    }

    if (!marker_metadata.has_value()) {
        return std::nullopt;
    }
    const MarkerMetadata& metadata = marker_metadata.value();
    if (metadata.source == RaggedRuntimeExtentSource::HOST_EXTENT) {
        // HOST_EXTENT is compile/runtime metadata for host-dispatched packed
        // stages, not a device launch bound. Keep the ordinary static FLOP
        // model for any fused stage that merely carries such a marker.
        return std::nullopt;
    }
    const std::vector<uint64_t> expected_partition_dims = [&]() -> std::vector<uint64_t> {
        switch (metadata.source) {
            case RaggedRuntimeExtentSource::DEVICE_OFFSETS:
                if (metadata.batch_size == std::numeric_limits<uint64_t>::max()) {
                    throw std::runtime_error("Ragged fused FLOP accounting batch size overflows offsets shape.");
                }
                return {metadata.batch_size + 1};
            case RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT:
                return {1};
            case RaggedRuntimeExtentSource::HOST_EXTENT:
                break;
        }
        throw std::runtime_error("Ragged fused FLOP accounting encountered an unknown device extent source.");
    }();
    if (stage_input_dims.at(metadata.partition_input_slot) != expected_partition_dims) {
        throw std::runtime_error("Ragged fused FLOP accounting partition input shape does not match its physical source.");
    }

    const PackedValueDomain packed_domain = packedValueDomain(
        stage_input_dims, metadata.partition_input_slot, metadata.max_active_values, metadata.elements_per_value, "computeRaggedFusedStageFlopModel");

    std::optional<RaggedFusedStageFlopModelSpec> model = computeActiveExtentFusedStageFlopModel(
        expr,
        stage_input_dims,
        outputs,
        metadata.max_active_values,
        packed_domain,
        logical_node_multiplicities);
    if (!model.has_value()) {
        return std::nullopt;
    }
    model->offsets_input_slot = metadata.partition_input_slot;
    model->batch_size = metadata.batch_size;
    return model;
}

static std::optional<RaggedFusedStageByteModelSpec> computeRaggedFusedStageLogicalByteModel(
    const PhysicalExpression& expr,
    const std::vector<std::vector<uint64_t>>& stage_input_dims,
    const std::vector<CompiledStageOutput>& outputs,
    const std::vector<uint32_t>& logical_node_multiplicities = {}) {
    struct MarkerMetadata {
        uint32_t partition_input_slot = UINT32_MAX;
        RaggedRuntimeExtentSource source = RaggedRuntimeExtentSource::DEVICE_OFFSETS;
        uint64_t batch_size = 0;
        uint64_t max_active_values = 0;
        std::unordered_set<uint64_t> elements_per_value;
    };

    std::optional<MarkerMetadata> marker_metadata;
    for (const ExprNode& node : expr.nodes) {
        if (node.op != ExprOp::RAGGED_VALUEWISE_EXTENT) {
            continue;
        }
        if (node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
            throw std::runtime_error("Ragged fused logical-byte accounting encountered an invalid runtime-extent marker.");
        }
        const ExprNode& partition_node = expr.nodes[node.rhs];
        if (partition_node.op != ExprOp::INPUT || partition_node.input_slot >= stage_input_dims.size()) {
            throw std::runtime_error("Ragged fused logical-byte accounting requires a direct partition input.");
        }
        if (node.ragged_runtime_batch_size == 0 || node.ragged_runtime_max_active_values == 0 ||
            node.ragged_runtime_elements_per_value == 0) {
            throw std::runtime_error("Ragged fused logical-byte accounting requires non-zero runtime-extent metadata.");
        }

        if (!marker_metadata.has_value()) {
            marker_metadata = MarkerMetadata{
                .partition_input_slot = partition_node.input_slot,
                .source = node.ragged_runtime_extent_source,
                .batch_size = node.ragged_runtime_batch_size,
                .max_active_values = node.ragged_runtime_max_active_values,
                .elements_per_value = {},
            };
        } else if (marker_metadata->partition_input_slot != partition_node.input_slot ||
                   marker_metadata->source != node.ragged_runtime_extent_source ||
                   marker_metadata->batch_size != node.ragged_runtime_batch_size ||
                   marker_metadata->max_active_values != node.ragged_runtime_max_active_values) {
            return std::nullopt;
        }
        marker_metadata->elements_per_value.insert(node.ragged_runtime_elements_per_value);
    }

    if (!marker_metadata.has_value()) {
        return std::nullopt;
    }
    const MarkerMetadata& metadata = marker_metadata.value();
    if (metadata.source == RaggedRuntimeExtentSource::HOST_EXTENT) {
        // Generic fused HOST_EXTENT markers are metadata-only and can alias a
        // non-partition tensor.
        return std::nullopt;
    }
    if (metadata.source == RaggedRuntimeExtentSource::DEVICE_OFFSETS) {
        if (metadata.batch_size == std::numeric_limits<uint64_t>::max() ||
            stage_input_dims.at(metadata.partition_input_slot) != std::vector<uint64_t>{metadata.batch_size + 1}) {
            throw std::runtime_error("Ragged fused logical-byte accounting DEVICE_OFFSETS carrier shape mismatch.");
        }
    } else if (metadata.source == RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT) {
        if (stage_input_dims.at(metadata.partition_input_slot) != std::vector<uint64_t>{1}) {
            throw std::runtime_error("Ragged fused logical-byte accounting DEVICE_ACTIVE_COUNT carrier shape mismatch.");
        }
    }

    const PackedValueDomain packed_domain = packedValueDomain(
        stage_input_dims, metadata.partition_input_slot, metadata.max_active_values, metadata.elements_per_value, "computeRaggedFusedStageLogicalByteModel");

    std::optional<RaggedFusedStageByteModelSpec> model = computeActiveExtentFusedStageLogicalByteModel(
        expr,
        stage_input_dims,
        outputs,
        metadata.max_active_values,
        packed_domain,
        logical_node_multiplicities);
    if (!model.has_value()) {
        return std::nullopt;
    }
    model->offsets_input_slot = metadata.partition_input_slot;
    model->batch_size = metadata.batch_size;
    return model;
}

static uint64_t computeStageFlops(const CompiledExecutionStage& stage, const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    if (stage.payload == nullptr) {
        throw std::runtime_error(executionStageKindName(stage.kind) + " stage missing payload while computing FLOPs.");
    }
    return stage.payload->stageFlops(stage, stage_input_dims);
}

static uint64_t computeLogicalStageFlops(
    const CompiledExecutionStage& stage,
    const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    if (stage.kind == CompiledExecutionStage::Kind::FusedKernel) {
        return computeFusedStageFlops(
            stage.expr, stage_input_dims, stage.outputs, stage.logical_node_multiplicities);
    }
    return computeStageFlops(stage, stage_input_dims);
}

uint64_t fused_equation_parts::bestEffortComputeLogicalStageFlops(
    const CompiledExecutionStage& stage,
    const std::vector<std::vector<uint64_t>>& stage_input_dims) noexcept {
    try {
        return computeLogicalStageFlops(stage, stage_input_dims);
    } catch (...) {
        // Logical-work telemetry is diagnostic only. Never make plan stamping
        // or execution fail because an accounting estimate cannot be derived.
        return 0;
    }
}

std::vector<uint64_t> resolveOutputDimsForStageOutput(
    const CompiledExecutionStage& stage,
    size_t output_idx,
    const std::vector<std::vector<uint64_t>>& stage_input_dims);

uint64_t logicalTensorBytesForShape(const std::vector<uint64_t>& dims, DataType dtype, const char* where) {
    return checkedMulU64(numelFromDims(dims), dataTypeSizeBytes(dtype), where);
}

void StageLogicalByteTally::addInput(size_t input_idx) {
    if (input_idx >= stage_input_dims.size()) {
        throw std::runtime_error("Dedicated-stage logical byte accounting input index is out of range.");
    }
    if (!stage_input_dtypes[input_idx].has_value()) {
        // Host runtime scalars are not tensor traffic.
        return;
    }
    total = checkedAddU64(
        total,
        logicalTensorBytesForShape(
            stage_input_dims[input_idx], stage_input_dtypes[input_idx].value(), "computeDedicatedStageLogicalBytes"),
        "computeDedicatedStageLogicalBytes");
}

void StageLogicalByteTally::addAllOutputs() {
    for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
        total = checkedAddU64(
            total,
            logicalTensorBytesForShape(
                resolveOutputDimsForStageOutput(stage, output_idx, stage_input_dims),
                stage.outputDType(output_idx),
                "computeDedicatedStageLogicalBytes"),
            "computeDedicatedStageLogicalBytes");
    }
}

void StageLogicalByteTally::addAllTensorInputs() {
    for (size_t input_idx = 0; input_idx < stage_input_dims.size(); ++input_idx) {
        addInput(input_idx);
    }
}

static uint64_t computeDedicatedStageLogicalBytes(
    const CompiledExecutionStage& stage,
    const std::vector<std::vector<uint64_t>>& stage_input_dims,
    const std::vector<std::optional<DataType>>& stage_input_dtypes) {
    if (stage.kind == CompiledExecutionStage::Kind::FusedKernel) {
        throw std::runtime_error("Dedicated-stage logical byte accounting received a fused stage.");
    }
    if (stage_input_dims.size() != stage_input_dtypes.size()) {
        throw std::runtime_error("Dedicated-stage logical byte accounting input shape/dtype count mismatch.");
    }

    // This helper builds only the fixed-shape sidecar. Any stage whose
    // semantics depend on a runtime row partition remains deliberately zero
    // here; its stamped runtime sidecar uses authoritative host extent instead.
    // Returning a padded-capacity byte count here would violate the contract.
    if (stage.raggedPartitionRequirement() != RaggedPartitionRequirement::NONE) {
        return 0;
    }

    StageLogicalByteTally tally{.stage = stage, .stage_input_dims = stage_input_dims, .stage_input_dtypes = stage_input_dtypes};
    return stage.payload->stageLogicalBytes(tally);
}

uint64_t fused_equation_parts::bestEffortComputeLogicalStageBytes(
    const CompiledExecutionStage& stage,
    const std::vector<std::vector<uint64_t>>& stage_input_dims,
    const std::vector<std::optional<DataType>>& stage_input_dtypes) noexcept {
    if (stage.kind == CompiledExecutionStage::Kind::FusedKernel) {
        if (std::any_of(stage.expr.nodes.begin(), stage.expr.nodes.end(), [](const ExprNode& node) {
                return node.op == ExprOp::RAGGED_VALUEWISE_EXTENT;
            })) {
            // Do not publish a padded-capacity byte count for runtime-active
            // ragged work. The stamped runtime sidecar provides exact extent.
            return 0;
        }
        try {
            return computeFusedStageLogicalBytes(
                stage.expr, stage_input_dims, stage.outputs, stage.logical_node_multiplicities);
        } catch (...) {
            return 0;
        }
    }

    try {
        return computeDedicatedStageLogicalBytes(stage, stage_input_dims, stage_input_dtypes);
    } catch (...) {
        // Logical-work telemetry is diagnostic only. Accounting must never make
        // plan stamping or execution fail.
        return 0;
    }
}

uint64_t fused_equation_parts::bestEffortComputeStageFlops(
    const CompiledExecutionStage& stage,
    const std::vector<std::vector<uint64_t>>& stage_input_dims) noexcept {
    try {
        return computeStageFlops(stage, stage_input_dims);
    } catch (...) {
        // FLOP estimation is telemetry only.  Plan stamping/execution must remain
        // usable even when a diagnostic count cannot be represented or derived.
        return 0;
    }
}

std::optional<RaggedFusedStageFlopModelSpec> fused_equation_parts::bestEffortComputeRaggedFusedStageFlopModel(
    const PhysicalExpression& expr,
    const std::vector<std::vector<uint64_t>>& stage_input_dims,
    const std::vector<CompiledStageOutput>& outputs,
    const std::vector<uint32_t>& logical_node_multiplicities) noexcept {
    try {
        return computeRaggedFusedStageFlopModel(
            expr, stage_input_dims, outputs, logical_node_multiplicities);
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<RaggedFusedStageByteModelSpec> fused_equation_parts::bestEffortComputeRaggedFusedStageLogicalByteModel(
    const PhysicalExpression& expr,
    const std::vector<std::vector<uint64_t>>& stage_input_dims,
    const std::vector<CompiledStageOutput>& outputs,
    const std::vector<uint32_t>& logical_node_multiplicities) noexcept {
    try {
        return computeRaggedFusedStageLogicalByteModel(
            expr, stage_input_dims, outputs, logical_node_multiplicities);
    } catch (...) {
        return std::nullopt;
    }
}

detail::FusedStageFlopCountsForTests detail::fusedStageFlopCountsForTests(
    const PhysicalExecutionStage& stage,
    const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    if (stage.kind != PhysicalExecutionStage::Kind::FusedKernel) {
        throw std::runtime_error("fusedStageFlopCountsForTests requires a fused physical stage.");
    }
    return detail::FusedStageFlopCountsForTests{
        .physical_flops = computeFusedStageFlops(stage.expr, stage_input_dims, stage.outputs),
        .logical_flops =
            computeFusedStageFlops(stage.expr, stage_input_dims, stage.outputs, stage.logical_node_multiplicities),
    };
}

LogicalWorkCount detail::fusedStageLogicalWorkForTests(
    const PhysicalExecutionStage& stage,
    const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    if (stage.kind != PhysicalExecutionStage::Kind::FusedKernel) {
        throw std::runtime_error("fusedStageLogicalWorkForTests requires a fused physical stage.");
    }
    return LogicalWorkCount{
        .floatingPointOperations =
            computeFusedStageFlops(stage.expr, stage_input_dims, stage.outputs, stage.logical_node_multiplicities),
        .bytes =
            computeFusedStageLogicalBytes(stage.expr, stage_input_dims, stage.outputs, stage.logical_node_multiplicities),
    };
}

LogicalWorkCount detail::dedicatedStageLogicalWorkForTests(
    const CompiledExecutionStage& stage,
    const std::vector<std::vector<uint64_t>>& stage_input_dims,
    const std::vector<std::optional<DataType>>& stage_input_dtypes) {
    if (stage.kind == CompiledExecutionStage::Kind::FusedKernel) {
        throw std::runtime_error("dedicatedStageLogicalWorkForTests requires a non-fused compiled stage.");
    }
    return LogicalWorkCount{
        .floatingPointOperations = computeLogicalStageFlops(stage, stage_input_dims),
        .bytes = computeDedicatedStageLogicalBytes(stage, stage_input_dims, stage_input_dtypes),
    };
}

}  // namespace ThorImplementation

// The GEMM pattern rewrite: matches scaled matmuls and addends in a physical expression and lowers them to one GEMM
// node (optimizeExpressionGemmPatternsInPlace), for an expression or an outputs tree. Split from FusedEquation.cpp.
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/FusedEquationParts.h"
#include "Utilities/Expression/DirectConv1dEpilogue.h"
#include "Utilities/Expression/ExprTraversal.h"
#include "Utilities/Expression/Fp16TensorRoutes.h"
#define THOR_EXPRESSION_TEST_HOOKS_IMPLEMENTATION
#include "Utilities/Expression/ExpressionTestHooks.h"
#include "Utilities/Expression/ExprShapeRules.h"
#undef THOR_EXPRESSION_TEST_HOOKS_IMPLEMENTATION

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace std;
using DataType = ThorImplementation::DataType;

namespace ThorImplementation {

using namespace fused_equation_parts;

static bool tryGetLowerableScaleNode(const PhysicalExpression& expr, uint32_t node_idx, double& scale_fp, uint32_t& scale_node_idx) {
    if (node_idx >= expr.nodes.size()) {
        return false;
    }

    const ExprNode& node = expr.nodes[node_idx];
    if (node.op == ExprOp::SCALAR_FP) {
        scale_fp = node.scalar_fp;
        scale_node_idx = UINT32_MAX;
        return true;
    }
    if (node.op == ExprOp::RUNTIME_SCALAR || node.op == ExprOp::TENSOR_RUNTIME_SCALAR) {
        scale_fp = 1.0;
        scale_node_idx = node_idx;
        return true;
    }
    return false;
}

bool fused_equation_parts::expressionHasPotentialGemmLoweringPattern(const PhysicalExpression& expr) {
    bool saw_matmul = false;
    bool saw_gemm_or_add_sub = false;

    for (const ExprNode& node : expr.nodes) {
        switch (node.op) {
            case ExprOp::MATMUL:
                saw_matmul = true;
                break;

            case ExprOp::GEMM:
            case ExprOp::ADD:
            case ExprOp::SUB:
                saw_gemm_or_add_sub = true;
                break;

            case ExprOp::FP8_QUANTIZE_BLOCKS:
            case ExprOp::FP8_BLOCKS_ALONG_ROWS:
            case ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS:
            case ExprOp::FP8_BLOCKS_ALONG_COLUMNS:
            case ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS:
                // Whether a block quantization's producer is fused into its store is decided from the dims
                // (markFusableFp8BlockProducersInPlace, at the end of the GEMM lowering).
                return true;

            default:
                break;
        }
    }

    return saw_matmul && saw_gemm_or_add_sub;
}

static std::vector<std::vector<uint64_t>> inferExpressionNodeDimsForOptimization(
    const PhysicalExpression& expr, const std::unordered_map<uint32_t, RuntimeInputValue>& root_values) {
    std::vector<std::vector<uint64_t>> node_dims(expr.nodes.size());

    for (size_t i = 0; i < expr.nodes.size(); ++i) {
        const ExprNode& node = expr.nodes[i];

        switch (node.op) {
            case ExprOp::INPUT: {
                auto it = root_values.find(node.input_slot);
                if (it == root_values.end()) {
                    throw std::runtime_error("Missing bound runtime input while inferring expression node dims.");
                }
                node_dims[i] = runtimeInputDims(it->second);
                break;
            }
            case ExprOp::RUNTIME_SCALAR:
            case ExprOp::TENSOR_RUNTIME_SCALAR:
            case ExprOp::SCALAR_FP:
                node_dims[i] = {1};
                break;
            default:
                node_dims[i] = inferNodeOutputDims(expr, static_cast<uint32_t>(i), node_dims);
                break;
        }
    }

    return node_dims;
}

struct ScaledMatmulPattern {
    uint32_t matmul_node_idx = UINT32_MAX;
    uint32_t lhs_idx = UINT32_MAX;
    uint32_t rhs_idx = UINT32_MAX;
    bool transpose_lhs = false;
    bool transpose_rhs = false;
    double alpha_scale = 1.0;
    uint32_t alpha_node = UINT32_MAX;
    std::optional<DataType> compute_dtype = std::nullopt;
    std::optional<DataType> backward_compute_dtype = std::nullopt;
};

struct ScaledAddendPattern {
    uint32_t node_idx = UINT32_MAX;
    double beta_scale = 1.0;
    uint32_t beta_node = UINT32_MAX;
    bool is_bias_vector = false;
};

struct GemmLoweringPattern {
    uint32_t lhs_idx = UINT32_MAX;
    uint32_t rhs_idx = UINT32_MAX;
    uint32_t addend_idx = UINT32_MAX;
    bool is_bias_epilogue = false;
    std::optional<DataType> matmul_output_dtype = std::nullopt;
    bool transpose_lhs = false;
    bool transpose_rhs = false;
    double alpha_scale = 1.0;
    double beta_scale = 1.0;
    uint32_t alpha_node = UINT32_MAX;
    uint32_t beta_node = UINT32_MAX;
    std::optional<DataType> inherited_compute_dtype = std::nullopt;
    std::optional<DataType> inherited_backward_compute_dtype = std::nullopt;
};

// A matmul of block-quantized operands (quantizeFp8Blocks) stays a MATMUL: a block-scaled FP8 GEMM runs no cuBLASLt
// epilogue, and the planner lowers it with its operands' scales (Fp8BlockLowering.h). So does one whose FP8 recipe names
// a gradient GEMM (Expression::fp8BlockMatmul): a GEMM node carries no recipe.
static bool readsFp8BlockQuantized(const PhysicalExpression& expr, const ExprNode& matmul) {
    const auto quantized = [&](uint32_t idx) { return idx < expr.nodes.size() && isFp8QuantizeBlocksOp(expr.nodes[idx].op); };
    return quantized(matmul.lhs) || quantized(matmul.rhs) || matmul.matmul_fp8_lhs_gradient || matmul.matmul_fp8_rhs_gradient;
}

static bool tryMatchScaledMatmulPattern(const PhysicalExpression& expr, uint32_t node_idx, ScaledMatmulPattern& out) {
    if (node_idx >= expr.nodes.size()) {
        return false;
    }

    const ExprNode& node = expr.nodes[node_idx];
    if (node.op == ExprOp::MATMUL) {
        if (node.matmul_packed_row_binding != MatmulPackedRowBinding::None || readsFp8BlockQuantized(expr, node)) {
            return false;
        }
        out.matmul_node_idx = node_idx;
        out.lhs_idx = node.lhs;
        out.rhs_idx = node.rhs;
        out.transpose_lhs = node.transpose_lhs;
        out.transpose_rhs = node.transpose_rhs;
        out.alpha_scale = 1.0;
        out.alpha_node = UINT32_MAX;
        out.compute_dtype = node.compute_dtype;
        out.backward_compute_dtype = node.backward_compute_dtype;
        return true;
    }

    if (node.op != ExprOp::MUL) {
        return false;
    }

    double scale_fp = 0.0;
    uint32_t scale_node = UINT32_MAX;
    const ExprNode* matmul = nullptr;
    uint32_t matmul_idx = UINT32_MAX;

    if (tryGetLowerableScaleNode(expr, node.lhs, scale_fp, scale_node) && node.rhs < expr.nodes.size() &&
        expr.nodes[node.rhs].op == ExprOp::MATMUL) {
        matmul = &expr.nodes[node.rhs];
        if (matmul->matmul_packed_row_binding != MatmulPackedRowBinding::None) {
            return false;
        }
        matmul_idx = node.rhs;
    } else if (tryGetLowerableScaleNode(expr, node.rhs, scale_fp, scale_node) && node.lhs < expr.nodes.size() &&
               expr.nodes[node.lhs].op == ExprOp::MATMUL) {
        matmul = &expr.nodes[node.lhs];
        if (matmul->matmul_packed_row_binding != MatmulPackedRowBinding::None) {
            return false;
        }
        matmul_idx = node.lhs;
    } else {
        return false;
    }
    if (readsFp8BlockQuantized(expr, *matmul)) {
        return false;
    }

    out.matmul_node_idx = matmul_idx;
    out.lhs_idx = matmul->lhs;
    out.rhs_idx = matmul->rhs;
    out.transpose_lhs = matmul->transpose_lhs;
    out.transpose_rhs = matmul->transpose_rhs;
    out.alpha_scale = scale_fp;
    out.alpha_node = scale_node;
    out.compute_dtype = matmul->compute_dtype;
    out.backward_compute_dtype = matmul->backward_compute_dtype;
    return true;
}

static bool tryMatchScaledAddendPattern(const PhysicalExpression& expr,
                                        uint32_t node_idx,
                                        const std::vector<std::vector<uint64_t>>& node_dims,
                                        const std::vector<uint64_t>& expected_dims,
                                        ScaledAddendPattern& out) {
    if (node_idx >= expr.nodes.size() || node_idx >= node_dims.size()) {
        return false;
    }

    const ExprNode& node = expr.nodes[node_idx];

    auto is_compatible_unscaled_addend = [&](uint32_t candidate_idx) -> bool {
        if (candidate_idx >= node_dims.size() || node_dims[candidate_idx].empty()) {
            return false;
        }
        const std::vector<uint64_t>& dims = node_dims[candidate_idx];
        if (dims == expected_dims) {
            out.is_bias_vector = false;
            return true;
        }
        if (expected_dims.size() == 2 && dims.size() == 1 && dims[0] == expected_dims[1]) {
            out.is_bias_vector = true;
            return true;
        }
        return false;
    };

    // First, prefer matching an explicitly scaled addend like beta * C or C * beta.
    // Otherwise a MUL node whose overall dims match would be incorrectly treated as
    // an unscaled addend with beta = 1.
    if (node.op == ExprOp::MUL) {
        double scale_fp = 0.0;
        uint32_t scale_node = UINT32_MAX;

        if (tryGetLowerableScaleNode(expr, node.lhs, scale_fp, scale_node)) {
            if (is_compatible_unscaled_addend(node.rhs)) {
                out.node_idx = node.rhs;
                out.beta_scale = scale_fp;
                out.beta_node = scale_node;
                return true;
            }
        }

        if (tryGetLowerableScaleNode(expr, node.rhs, scale_fp, scale_node)) {
            if (is_compatible_unscaled_addend(node.lhs)) {
                out.node_idx = node.lhs;
                out.beta_scale = scale_fp;
                out.beta_node = scale_node;
                return true;
            }
        }
    }

    // Fallback: plain unscaled matrix addend C or rank-1 bias vector.
    if (is_compatible_unscaled_addend(node_idx)) {
        out.node_idx = node_idx;
        out.beta_scale = 1.0;
        out.beta_node = UINT32_MAX;
        return true;
    }

    return false;
}

static std::optional<DataType> materializedDTypeForGemmOperand(const PhysicalExpression& expr, uint32_t node_idx) {
    if (node_idx >= expr.nodes.size()) {
        return std::nullopt;
    }

    const ExprNode& node = expr.nodes[node_idx];
    if (isInputOp(node.op)) {
        // INPUT nodes may intentionally expose a promoted logical output dtype while
        // remaining backed by lower-precision runtime storage.  Generic fused kernels
        // can perform that load conversion, but cuBLASLt consumes the materialized
        // tensor directly and therefore sees input_tensor_dtype.
        return node.input_tensor_dtype.has_value() ? node.input_tensor_dtype : node.output_dtype;
    }

    return node.output_dtype;
}

static bool gemmLoweringHasCompatibleRegularAddendDType(const PhysicalExpression& dtype_resolved_expr,
                                                        uint32_t add_or_sub_node_idx,
                                                        const ScaledMatmulPattern& matmul,
                                                        const ScaledAddendPattern& addend) {
    if (add_or_sub_node_idx >= dtype_resolved_expr.nodes.size()) {
        return false;
    }

    const ExprNode& add_or_sub_node = dtype_resolved_expr.nodes[add_or_sub_node_idx];
    const std::optional<DataType> lhs_dtype = materializedDTypeForGemmOperand(dtype_resolved_expr, matmul.lhs_idx);
    const std::optional<DataType> rhs_dtype = materializedDTypeForGemmOperand(dtype_resolved_expr, matmul.rhs_idx);
    const std::optional<DataType> addend_dtype = materializedDTypeForGemmOperand(dtype_resolved_expr, addend.node_idx);
    const ExprNode& addend_node = dtype_resolved_expr.nodes[addend.node_idx];
    if (!lhs_dtype.has_value() || !rhs_dtype.has_value() || !addend_dtype.has_value() ||
        !addend_node.output_dtype.has_value() || !add_or_sub_node.output_dtype.has_value()) {
        return false;
    }

    const auto fp8 = [](DataType dtype) { return dtype == DataType::FP8_E4M3 || dtype == DataType::FP8_E5M2; };
    const bool fp8_operands = fp8(lhs_dtype.value()) || fp8(rhs_dtype.value());
    if (fp8_operands && fp8(lhs_dtype.value()) != fp8(rhs_dtype.value())) {
        // An FP8 operand with a wider one stays a MATMUL: the planner quantizes the wider one and runs a block-scaled FP8
        // GEMM, which takes no addend (Fp8BlockLowering.h).
        return false;
    }
    if (fp8_operands) {
        // FP8 cuBLASLt plans intentionally support a broader C/D dtype surface.  The
        // existing compiler support-table validation remains authoritative for them.
        return true;
    }

    // Thor's regular FP32/FP16/BF16 cuBLASLt GEMM plans require C and D to share
    // one materialized dtype.  Also require the addend's logical value dtype to
    // match that storage dtype.  A direct optimizer weight input is commonly stored
    // as BF16/FP16 but intentionally exposed as FP32 for pointwise update arithmetic;
    // absorbing that promoted value into GEMM loses the explicit conversion boundary
    // and can make the staged compiler plan C as FP32 while stamping binds the original
    // low-precision tensor.  Leave such expressions as MATMUL plus a fused pointwise
    // stage, where the existing input load conversion is explicit and well-defined.
    return addend_dtype.value() == addend_node.output_dtype.value() &&
           addend_dtype.value() == add_or_sub_node.output_dtype.value();
}

static bool tryBuildGemmLoweringPattern(const PhysicalExpression& expr,
                                        const PhysicalExpression& dtype_resolved_expr,
                                        uint32_t node_idx,
                                        const std::vector<std::vector<uint64_t>>& node_dims,
                                        GemmLoweringPattern& out) {
    if (node_idx >= expr.nodes.size() || node_idx >= node_dims.size()) {
        return false;
    }

    const ExprNode& node = expr.nodes[node_idx];
    if (node.op != ExprOp::ADD && node.op != ExprOp::SUB) {
        return false;
    }

    auto attempt = [&](uint32_t matmul_candidate, uint32_t addend_candidate, double matmul_sign, double addend_sign) -> bool {
        ScaledMatmulPattern matmul;
        if (!tryMatchScaledMatmulPattern(expr, matmul_candidate, matmul)) {
            return false;
        }
        if (matmul.matmul_node_idx >= node_dims.size()) {
            return false;
        }
        const std::vector<uint64_t>& matmul_dims = node_dims[matmul.matmul_node_idx];
        if (matmul_dims.size() != 2) {
            return false;
        }

        ScaledAddendPattern addend;
        if (!tryMatchScaledAddendPattern(expr, addend_candidate, node_dims, matmul_dims, addend)) {
            return false;
        }
        if (!gemmLoweringHasCompatibleRegularAddendDType(dtype_resolved_expr, node_idx, matmul, addend)) {
            return false;
        }
        if (addend.is_bias_vector) {
            // cuBLASLt bias epilogues add the bias vector directly.  Do not lower scaled
            // or subtracted bias-vector expressions into this pattern until an explicit
            // pre-scaled-bias materialization policy exists.
            if (matmul_sign != 1.0 || addend_sign != 1.0 || addend.beta_scale != 1.0 || addend.beta_node != UINT32_MAX) {
                return false;
            }
            // The current cuBLASLt bias-epilogue wrapper handles the hot row-major projection
            // case.  Leave transposed matmul+bias expressions on the generic path until their
            // exact epilogue contract is added deliberately.
            if (matmul.transpose_lhs || matmul.transpose_rhs) {
                return false;
            }
            // Do not silently turn ``matmul(..., output_dtype=X) + bias_dtype=Y`` into a
            // different materialized output dtype through generic ADD promotion.  Projection
            // bias epilogues are a no-extra-kernel path only when the public add result keeps
            // the matmul output dtype.
            const ExprNode& matmul_node = expr.nodes[matmul.matmul_node_idx];
            if (matmul_node.output_dtype.has_value() && node.output_dtype.has_value() &&
                matmul_node.output_dtype.value() != node.output_dtype.value()) {
                throw std::runtime_error(
                    "GEMM bias epilogue requires the bias tensor dtype to match the matmul output dtype; Thor will not insert an implicit conversion for a cuBLASLt bias epilogue.");
            }
        }

        out.lhs_idx = matmul.lhs_idx;
        out.rhs_idx = matmul.rhs_idx;
        out.addend_idx = addend.node_idx;
        out.is_bias_epilogue = addend.is_bias_vector;
        out.matmul_output_dtype = expr.nodes[matmul.matmul_node_idx].output_dtype;
        out.transpose_lhs = matmul.transpose_lhs;
        out.transpose_rhs = matmul.transpose_rhs;
        out.alpha_scale = matmul_sign * matmul.alpha_scale;
        out.beta_scale = addend_sign * addend.beta_scale;
        out.alpha_node = matmul.alpha_node;
        out.beta_node = addend.beta_node;
        out.inherited_compute_dtype = matmul.compute_dtype;
        out.inherited_backward_compute_dtype = matmul.backward_compute_dtype;
        return true;
    };

    if (node.op == ExprOp::ADD) {
        if (attempt(node.lhs, node.rhs, 1.0, 1.0)) {
            return true;
        }
        if (attempt(node.rhs, node.lhs, 1.0, 1.0)) {
            return true;
        }
        return false;
    }

    if (attempt(node.lhs, node.rhs, 1.0, -1.0)) {
        return true;
    }
    if (attempt(node.rhs, node.lhs, -1.0, 1.0)) {
        return true;
    }
    return false;
}

// Every node below node_idx, along every operand: a retained value is bypassed whichever operand reaches it.
static void collectGemmRewriteReachableNodes(const PhysicalExpression& expr,
                                               uint32_t node_idx,
                                               std::unordered_set<uint32_t>& reachable) {
    if (node_idx == UINT32_MAX) {
        return;
    }
    visitReachable(expr, node_idx, reachable, [](uint32_t) {});
}

static bool gemmRewriteWouldBypassRetainedDescendant(
    const PhysicalExpression& expr,
    uint32_t rewrite_root_idx,
    const std::unordered_set<uint32_t>* retained_forward_nodes) {
    if (retained_forward_nodes == nullptr || retained_forward_nodes->empty()) {
        return false;
    }

    std::unordered_set<uint32_t> reachable;
    collectGemmRewriteReachableNodes(expr, rewrite_root_idx, reachable);
    reachable.erase(rewrite_root_idx);

    for (uint32_t retained_node_idx : *retained_forward_nodes) {
        if (reachable.contains(retained_node_idx)) {
            return true;
        }
    }
    return false;
}

// Marks each FP8_QUANTIZE_BLOCKS whose matrix is a pointwise result the block store can compute itself
// (ExprNode::fp8_block_fuse_producer): its operand is a pointwise op of the direct-kernel epilogue list, and every value
// of the pointwise region under it, down to the first values that are not (its leaves), is of the value's dims or a row
// of it ([columns], or ones and then the columns), of FP32, FP16 or BF16, or a constant. The value is a matrix
// [rows, columns] for a quantization, and of rank 2 or more for a copy a layer stores (its leading dimensions are the
// copy's rows). A runtime scalar, a per-row value ([rows, 1]) or a one-element tensor leaves the producer a stage of its
// own.
static void markFusableFp8BlockProducersInPlace(PhysicalExpression& expr,
                                                const PhysicalExpression& dtype_view,
                                                const std::vector<std::vector<uint64_t>>& node_dims) {
    const auto valueDType = [](const std::optional<DataType>& dtype) {
        return dtype == DataType::FP32 || dtype == DataType::FP16 || dtype == DataType::BF16;
    };
    for (uint32_t q = 0; q < expr.nodes.size(); ++q) {
        ExprNode& quantize = expr.nodes[q];
        // A quantization, or a copy a layer stores for its reader (Expression::fp8BlockCopy / fp8BlockScales).
        if (!(isFp8QuantizeBlocksOp(quantize.op) || isFp8BlockRouteOp(quantize.op)) || quantize.lhs >= expr.nodes.size()) {
            continue;
        }
        quantize.fp8_block_fuse_producer = false;
        // The FP16 tensor store computes nothing in front of its matrix (Fp16TensorStore.h).
        if (isFp16TensorQuantization(quantize) || isFp16TensorRoute(quantize)) {
            continue;
        }
        if (isFp8BlockRouteOp(quantize.op)) {
            // A copy is of its value's matrix, which a reshape that keeps the matrix does not change: it is the copy of
            // the value under the reshape (a FullyConnected's [rows, features] result, reshaped back to [batch, tokens,
            // features] as its output), which the store may then compute.
            const auto keepsMatrix = [&](uint32_t idx) {
                const ExprNode& reshape = expr.nodes[idx];
                return reshape.op == ExprOp::RESHAPE && reshape.lhs < idx && node_dims.at(idx).size() >= 2 && node_dims.at(reshape.lhs).size() >= 2 &&
                       fp8BlockMatrixDimensions(node_dims.at(idx)) == fp8BlockMatrixDimensions(node_dims.at(reshape.lhs)) &&
                       dtype_view.nodes.at(idx).output_dtype == dtype_view.nodes.at(reshape.lhs).output_dtype;
            };
            while (keepsMatrix(quantize.lhs)) quantize.lhs = expr.nodes[quantize.lhs].lhs;
        }
        const uint32_t root = quantize.lhs;
        const std::vector<uint64_t>& value = node_dims.at(root);
        if ((isFp8QuantizeBlocksOp(quantize.op) ? value.size() != 2 : value.size() < 2) || !isDirectKernelEpilogueOp(expr.nodes[root].op) ||
            expr.nodes[root].op == ExprOp::INPUT || expr.nodes[root].op == ExprOp::SCALAR_FP) {
            continue;
        }
        const auto fits = [&](uint32_t idx) {
            const std::vector<uint64_t>& dims = node_dims.at(idx);
            const bool row = !dims.empty() && dims.size() <= value.size() && dims.back() == value.back() &&
                             std::all_of(dims.begin(), dims.end() - 1, [](uint64_t d) { return d == 1; });
            return dims == value || row;
        };
        bool fusable = true;
        std::vector<uint32_t> pending{root};
        std::vector<uint8_t> seen(expr.nodes.size(), 0);
        while (fusable && !pending.empty()) {
            const uint32_t idx = pending.back();
            pending.pop_back();
            if (seen[idx]) continue;
            seen[idx] = 1;
            const ExprNode& node = expr.nodes[idx];
            if (node.op == ExprOp::SCALAR_FP) continue;
            if (node.op == ExprOp::RUNTIME_SCALAR || node.op == ExprOp::TENSOR_RUNTIME_SCALAR || !fits(idx) ||
                !valueDType(dtype_view.nodes.at(idx).output_dtype)) {
                fusable = false;
                break;
            }
            if (node.op == ExprOp::INPUT || !isDirectKernelEpilogueOp(node.op)) continue;  // a leaf
            forEachNodeOperandOfKind(node, [&](uint32_t operand, LogicalDependencyKind kind) {
                if (operand == UINT32_MAX) return;
                if (kind != LogicalDependencyKind::Lhs && kind != LogicalDependencyKind::Rhs && kind != LogicalDependencyKind::Aux) {
                    fusable = false;
                    return;
                }
                pending.push_back(operand);
            });
        }
        quantize.fp8_block_fuse_producer = fusable;
    }
}

void fused_equation_parts::optimizeExpressionGemmPatternsInPlace(
    PhysicalExpression& expr,
    const std::unordered_map<uint32_t, RuntimeInputValue>& root_values,
    const PhysicalExpression* dtype_resolved_expr,
    const std::unordered_set<uint32_t>* retained_forward_nodes) {
    if (expr.nodes.empty() || !expressionHasPotentialGemmLoweringPattern(expr)) {
        return;
    }

    const PhysicalExpression& dtype_view = dtype_resolved_expr != nullptr ? *dtype_resolved_expr : expr;
    if (dtype_view.nodes.size() != expr.nodes.size()) {
        throw std::runtime_error("GEMM lowering dtype view does not match the expression node topology.");
    }

    std::vector<std::vector<uint64_t>> node_dims = inferExpressionNodeDimsForOptimization(expr, root_values);

    for (uint32_t node_idx = 0; node_idx < expr.nodes.size(); ++node_idx) {
        GemmLoweringPattern pattern;
        if (!tryBuildGemmLoweringPattern(expr, dtype_view, node_idx, node_dims, pattern)) {
            continue;
        }
        if (gemmRewriteWouldBypassRetainedDescendant(expr, node_idx, retained_forward_nodes)) {
            // Lowering an ADD/SUB into GEMM is allowed to replace the
            // requested value at node_idx itself, but it must not make a retained
            // descendant reachable only through a separate hidden-output branch.
            // Without a backend auxiliary provider that would turn retention into
            // duplicate forward compute (for example MATMUL plus a second GEMM).
            continue;
        }

        ExprNode& node = expr.nodes[node_idx];
        node.op = ExprOp::GEMM;
        node.lhs = pattern.lhs_idx;
        node.rhs = pattern.rhs_idx;
        node.aux = pattern.addend_idx;
        node.alpha_fp = pattern.alpha_scale;
        node.beta_fp = pattern.beta_scale;
        node.alpha_node = pattern.alpha_node;
        node.beta_node = pattern.beta_node;
        node.transpose_lhs = pattern.transpose_lhs;
        node.transpose_rhs = pattern.transpose_rhs;
        node.transpose_aux = false;
        if (pattern.is_bias_epilogue && pattern.matmul_output_dtype.has_value()) {
            // A rank-1 bias epilogue is a no-extra-kernel replacement for
            // ``matmul(..., output_dtype=X) + bias``.  Preserve the matmul's
            // explicit materialized dtype instead of letting generic ADD dtype
            // promotion turn the public result into the bias dtype.  Runtime
            // stamping will then fail loudly if the provided bias tensor does
            // not already match this dtype.
            node.output_dtype = pattern.matmul_output_dtype.value();
            if (!node.backward_output_dtype.has_value()) {
                node.backward_output_dtype = pattern.matmul_output_dtype.value();
            }
        }
        node.reduction_axes.clear();
        node.squeeze_axes.clear();
        node.unsqueeze_axes.clear();
        node.fill_dims.clear();
        if (!node.compute_dtype.has_value() && pattern.inherited_compute_dtype.has_value()) {
            node.compute_dtype = pattern.inherited_compute_dtype.value();
        }
        if (!node.backward_compute_dtype.has_value() && pattern.inherited_backward_compute_dtype.has_value()) {
            node.backward_compute_dtype = pattern.inherited_backward_compute_dtype.value();
        }
    }

    markFusableFp8BlockProducersInPlace(expr, dtype_view, node_dims);
}

static std::unordered_map<uint32_t, RuntimeInputValue> runtimeInputValuesForOutputs(
    const PhysicalOutputs& outputs,
    const std::unordered_map<std::string, RuntimeInputValue>& values_by_name) {
    std::unordered_map<uint32_t, RuntimeInputValue> values;
    if (!outputs.expr) {
        return values;
    }
    values.reserve(outputs.expr->inputs.size());
    for (const NamedInput& input : outputs.expr->inputs) {
        auto it = values_by_name.find(input.name);
        if (it == values_by_name.end()) {
            throw std::runtime_error("Missing runtime value for conditional child input: " + input.name);
        }
        values.emplace(input.slot, it->second);
    }
    return values;
}

void fused_equation_parts::optimizePhysicalOutputsTreeGemmPatternsInPlace(
    PhysicalOutputs& outputs,
    const PhysicalOutputs& dtype_resolved_outputs,
    const std::unordered_map<std::string, RuntimeInputValue>& values_by_name) {
    if (outputs.isConditional() != dtype_resolved_outputs.isConditional()) {
        throw std::runtime_error("Conditional GEMM specialization topology mismatch.");
    }
    if (!outputs.isConditional()) {
        if (!outputs.expr || !dtype_resolved_outputs.expr) {
            throw std::runtime_error("Conditional GEMM specialization requires non-null branch expressions.");
        }
        optimizeExpressionGemmPatternsInPlace(*outputs.expr,
                                             runtimeInputValuesForOutputs(outputs, values_by_name),
                                             dtype_resolved_outputs.expr.get());
        return;
    }

    optimizePhysicalOutputsTreeGemmPatternsInPlace(
        outputs.conditional->predicate, dtype_resolved_outputs.conditional->predicate, values_by_name);
    optimizePhysicalOutputsTreeGemmPatternsInPlace(
        outputs.conditional->then_branch, dtype_resolved_outputs.conditional->then_branch, values_by_name);
    optimizePhysicalOutputsTreeGemmPatternsInPlace(
        outputs.conditional->else_branch, dtype_resolved_outputs.conditional->else_branch, values_by_name);
}

PhysicalOutputs detail::optimizeGemmPatternsForTests(
    const PhysicalOutputs& outputs,
    const std::unordered_map<std::string, Tensor>& named_inputs) {
    PhysicalOutputs optimized = clonePhysicalOutputsTree(outputs);
    PhysicalOutputs dtype_resolved = clonePhysicalOutputsTree(outputs);

    std::unordered_map<std::string, RuntimeInputValue> values_by_name;
    values_by_name.reserve(named_inputs.size());
    for (const auto& [name, tensor] : named_inputs) {
        values_by_name.emplace(name, tensor);
    }

    resolvePhysicalOutputsTreeDTypesInPlace(dtype_resolved, values_by_name);
    optimizePhysicalOutputsTreeGemmPatternsInPlace(optimized, dtype_resolved, values_by_name);
    return optimized;
}

std::vector<std::vector<uint64_t>> detail::gemmOptimizationNodeDimsForTests(
    const PhysicalOutputs& outputs,
    const std::unordered_map<std::string, Tensor>& named_inputs) {
    if (!outputs.expr || outputs.isConditional()) {
        throw std::runtime_error("gemmOptimizationNodeDimsForTests requires one unconditional expression.");
    }
    std::unordered_map<std::string, RuntimeInputValue> values_by_name;
    values_by_name.reserve(named_inputs.size());
    for (const auto& [name, tensor] : named_inputs) {
        values_by_name.emplace(name, tensor);
    }
    return inferExpressionNodeDimsForOptimization(*outputs.expr, runtimeInputValuesForOutputs(outputs, values_by_name));
}

void fused_equation_parts::optimizePhysicalOutputsTreeForTrainingBackwardInPlace(
    PhysicalOutputs& outputs,
    const PhysicalOutputs& dtype_resolved_outputs,
    const std::unordered_map<std::string, RuntimeInputValue>& values_by_name) {
    if (outputs.isConditional() != dtype_resolved_outputs.isConditional()) {
        throw std::runtime_error("Conditional training-preview topology mismatch.");
    }
    if (!outputs.isConditional()) {
        if (!outputs.expr || !dtype_resolved_outputs.expr) {
            throw std::runtime_error("Conditional training preview requires non-null branch expressions.");
        }
        optimizeExpressionGemmPatternsInPlace(*outputs.expr,
                                             runtimeInputValuesForOutputs(outputs, values_by_name),
                                             dtype_resolved_outputs.expr.get());
        return;
    }

    // The predicate is control-flow metadata rather than a differentiated branch.
    // Keep its ordinary optimization policy and apply the training preview only to
    // then/else values that may participate in a VJP.
    optimizePhysicalOutputsTreeGemmPatternsInPlace(
        outputs.conditional->predicate, dtype_resolved_outputs.conditional->predicate, values_by_name);
    optimizePhysicalOutputsTreeForTrainingBackwardInPlace(
        outputs.conditional->then_branch, dtype_resolved_outputs.conditional->then_branch, values_by_name);
    optimizePhysicalOutputsTreeForTrainingBackwardInPlace(
        outputs.conditional->else_branch, dtype_resolved_outputs.conditional->else_branch, values_by_name);
}

}  // namespace ThorImplementation

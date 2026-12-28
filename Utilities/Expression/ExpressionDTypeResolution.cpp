#include <optional>
#include "Utilities/Expression/ExpressionDTypeResolution.h"

#include "Utilities/Expression/ExprTraversal.h"
#include "Utilities/Expression/Fp16TensorRoutes.h"
#include "Utilities/TensorOperations/Ragged/RowPartitionDTypePolicy.h"

#include <stdexcept>
#include <unordered_set>

namespace ThorImplementation {


bool isSupportedFusionFloatingType(DataType dtype) {
    switch (dtype) {
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
        case DataType::FP16:
        case DataType::BF16:
        case DataType::FP32:
            return true;
        default:
            return false;
    }
}

bool isFp8Type(DataType dtype) { return dtype == DataType::FP8_E4M3 || dtype == DataType::FP8_E5M2; }

// The operands an op computes with: those whose role is Value (ExprOperandRole). They set its input dtype and receive
// its compute requirement; scales, indices, conditions, seeds and structural metadata do neither.
template <typename Visitor>
static void forEachDTypeValueOperand(const ExprNode& node, Visitor&& visit) {
    anyNodeOperandOfKind(node, [&](uint32_t operand, LogicalDependencyKind kind) {
        if (operand != UINT32_MAX && exprOperandRole(node.op, kind) == ExprOperandRole::Value) {
            visit(operand);
        }
        return false;
    });
}

static bool isPassthroughInputDType(DataType dtype) {
    switch (dtype) {
        case DataType::BOOLEAN:
        case DataType::UINT8:
        case DataType::INT8:
        case DataType::UINT16:
        case DataType::INT16:
        case DataType::UINT32:
        case DataType::INT32:
        case DataType::UINT64:
        case DataType::INT64:
            return true;
        default:
            return isSupportedFusionFloatingType(dtype);
    }
}

static bool isReductionComputeOp(ExprOp op) {
    return isReductionOp(op) || op == ExprOp::RMSNORM || op == ExprOp::LAYERNORM ||
           isRmsNormBackwardOp(op) || isLayerNormBackwardOp(op) ||
           op == ExprOp::ATTENTION ||
           isAttentionBackwardOp(op) || op == ExprOp::ROPE;
}

static bool isWhereOp(ExprOp op) { return op == ExprOp::WHERE; }

static bool isExactUnsignedPointwiseDType(DataType dtype) {
    return dtype == DataType::UINT32 || dtype == DataType::UINT64;
}

static bool isExactUnsignedSubtractOp(ExprOp op) { return op == ExprOp::SUB; }

static bool isCastOp(ExprOp op) { return op == ExprOp::CAST; }
static bool isBroadcastToOp(ExprOp op) { return op == ExprOp::BROADCAST_TO; }

static bool isPassthroughViewOp(ExprOp op) {
    return op == ExprOp::STRIDED_VIEW || op == ExprOp::RESHAPE || op == ExprOp::TRANSPOSE || op == ExprOp::UNSQUEEZE ||
           op == ExprOp::SQUEEZE || op == ExprOp::RAGGED_VALUEWISE_EXTENT;
}

DataType toSupportedComputeDType(ExprOp op, DataType requested_compute_dtype) {
    if (isFp8BlockScalesRouteOp(op) && (requested_compute_dtype == DataType::UINT8 || requested_compute_dtype == DataType::UINT32)) {
        // An FP8 copy's scales (Expression::fp8BlockScales): bytes, as the planner's own routes carry them
        // (Fp8BlockLowering.h); a tensor-scaled FP16 copy's scale, UINT32 (Fp16TensorRoutes.h). The store computes them in
        // FP32 whatever this says.
        return requested_compute_dtype;
    }
    if (isAnyEinsumOp(op)) {
        // The einsum stage computes as the Einsum layer does: FP32 GEMMs and FP32 sums, whatever the storage dtype.
        if (!isSupportedFusionFloatingType(requested_compute_dtype)) {
            throw std::runtime_error("Unsupported einsum compute dtype in toSupportedComputeDType.");
        }
        return DataType::FP32;
    }
    if (op == ExprOp::DROPOUT) {
        // The keep test and the scale are FP32 work whatever the value's dtype; never a packed 16-bit path.
        if (!isSupportedFusionFloatingType(requested_compute_dtype)) {
            throw std::runtime_error("Unsupported dropout dtype in toSupportedComputeDType.");
        }
        return DataType::FP32;
    }
    if (isComparisonOp(op) || isLogicalOp(op) || isWhereOp(op)) {
        if (requested_compute_dtype == DataType::BOOLEAN || requested_compute_dtype == DataType::UINT8) {
            return DataType::BOOLEAN;
        }
        if (isSupportedFusionFloatingType(requested_compute_dtype)) {
            return toSupportedComputeDType(ExprOp::ADD, requested_compute_dtype);
        }
        throw std::runtime_error("Unsupported boolean/comparison/where dtype in toSupportedComputeDType.");
    }

    if (isCastOp(op) || isPassthroughViewOp(op) || isBroadcastToOp(op)) {
        if (isPassthroughInputDType(requested_compute_dtype)) {
            return requested_compute_dtype;
        }
        throw std::runtime_error("Unsupported passthrough dtype in toSupportedComputeDType.");
    }

    if (isScanOp(op)) {  // the scan kernel's dtypes (SegmentedScan.h)
        switch (requested_compute_dtype) {
            case DataType::UINT32:
            case DataType::FP8_E4M3:
            case DataType::FP8_E5M2:
            case DataType::FP16:
            case DataType::BF16:
            case DataType::FP32:
                return requested_compute_dtype;
            default:
                throw std::runtime_error("Unsupported scan dtype in toSupportedComputeDType.");
        }
    }

    if (isSegmentedReduceOp(op)) {
        switch (requested_compute_dtype) {
            case DataType::FP8_E4M3:
            case DataType::FP8_E5M2:
            case DataType::FP16:
            case DataType::BF16:
            case DataType::FP32:
            case DataType::FP64:
                return requested_compute_dtype;
            default:
                throw std::runtime_error("Unsupported segmented-reduction dtype in toSupportedComputeDType.");
        }
    }

    if (isSegmentedReduceMinMaxBackwardOp(op)) {
        switch (requested_compute_dtype) {
            case DataType::FP8_E4M3:
            case DataType::FP8_E5M2:
            case DataType::FP16:
            case DataType::BF16:
            case DataType::FP32:
            case DataType::FP64:
                return requested_compute_dtype;
            default:
                throw std::runtime_error("Unsupported segmented reduce-min/max backward dtype in toSupportedComputeDType.");
        }
    }

    if (isSegmentedBroadcastOp(op)) {
        switch (requested_compute_dtype) {
            case DataType::FP8_E4M3:
            case DataType::FP8_E5M2:
            case DataType::FP16:
            case DataType::BF16:
            case DataType::FP32:
            case DataType::FP64:
                return requested_compute_dtype;
            default:
                throw std::runtime_error("Unsupported segmented-broadcast dtype in toSupportedComputeDType.");
        }
    }

    if ((isMatmulOp(op) || isConvolutionOp(op)) && requested_compute_dtype == DataType::TF32) {
        // TF32 is a compute-only token for operations that explicitly expose
        // reduced FP32 multiply precision. It is deliberately not a generic
        // fusion/storage dtype, so recognize it before the generic floating
        // dtype guard below instead of adding it to isSupportedFusionFloatingType().
        return DataType::TF32;
    }

    if (isExactUnsignedSubtractOp(op) && isExactUnsignedPointwiseDType(requested_compute_dtype)) {
        return requested_compute_dtype;
    }

    if (!isSupportedFusionFloatingType(requested_compute_dtype)) {
        throw std::runtime_error("Unsupported dtype in toSupportedComputeDType.");
    }

    if (isReductionComputeOp(op)) {
        switch (requested_compute_dtype) {
            case DataType::FP8_E4M3:
            case DataType::FP8_E5M2:
            case DataType::FP16:
            case DataType::BF16:
            case DataType::FP32:
                return DataType::FP32;
            default:
                throw std::runtime_error("Unhandled reduction dtype in toSupportedComputeDType.");
        }
    }

    if (isConvolutionOp(op)) {
        switch (requested_compute_dtype) {
            case DataType::FP16:
                return DataType::FP16;
            case DataType::TF32:
                return DataType::TF32;
            case DataType::FP8_E4M3:
            case DataType::FP8_E5M2:
            case DataType::BF16:
            case DataType::FP32:
                return DataType::FP32;
            default:
                throw std::runtime_error("Unhandled convolution dtype in toSupportedComputeDType.");
        }
    }

    if (isMatmulOp(op)) {
        // cuBLASLt FP8 operation types require strict FP32 compute.  Mapping an
        // FP8-derived default request here keeps MATMUL/GEMM independent from
        // the ordinary pointwise FP8 -> BF16 policy.  Context-aware validation
        // below rejects explicit non-FP32 compute when any matrix/GEMM storage
        // operand (or the result storage) is FP8.
        switch (requested_compute_dtype) {
            case DataType::FP8_E4M3:
            case DataType::FP8_E5M2:
                return DataType::FP32;
            case DataType::FP16:
                return DataType::FP16;
            case DataType::BF16:
                return DataType::BF16;
            case DataType::FP32:
                return DataType::FP32;
            default:
                throw std::runtime_error("Unhandled matmul dtype in toSupportedComputeDType.");
        }
    }

    if (isSoftmaxOp(op)) {
        switch (requested_compute_dtype) {
            case DataType::FP16:
                return DataType::FP16;
            case DataType::BF16:
                return DataType::BF16;
            case DataType::FP32:
                return DataType::FP32;
            case DataType::FP8_E4M3:
            case DataType::FP8_E5M2:
                throw std::invalid_argument(
                    "Softmax does not support FP8 compute. Cast FP8 values to FP16, BF16, or FP32 before Softmax.");
            default:
                throw std::runtime_error("Unhandled Softmax dtype in toSupportedComputeDType.");
        }
    }

    switch (requested_compute_dtype) {
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
            // FP8 values are exactly representable in BF16, while BF16 avoids
            // introducing FP16's much narrower exponent range into otherwise
            // ordinary pointwise arithmetic.  Callers that explicitly request
            // FP16 compute still retain the FP16 path below.
            return DataType::BF16;
        case DataType::FP16:
            return DataType::FP16;
        case DataType::BF16:
            return DataType::BF16;
        case DataType::FP32:
            return DataType::FP32;
        default:
            throw std::runtime_error("Unhandled pointwise dtype in toSupportedComputeDType.");
    }
}

DataType defaultComputeDType(DataType value_dtype) {
    switch (value_dtype) {
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
            return DataType::BF16;
        case DataType::FP16:
        case DataType::BF16:
        case DataType::FP32:
            return value_dtype;
        default:
            throw std::runtime_error("Unsupported dtype in defaultComputeDType.");
    }
}

DataType defaultComputeDType(DataType input_dtype, DataType output_dtype) {
    if (!isSupportedFusionFloatingType(input_dtype) || !isSupportedFusionFloatingType(output_dtype)) {
        throw std::runtime_error("Unsupported dtype in defaultComputeDType(input_dtype, output_dtype).");
    }

    return promoteTensorValueDTypes(input_dtype, output_dtype);
}

// Default arithmetic dtype for an ordinary fused pointwise node whose caller did not
// request one. Low-precision storage (FP8 / FP16 / BF16) computes in FP32:
//
//   - Accuracy: a fused chain keeps every intermediate in FP32 and rounds once, at
//     the materialized output, instead of rounding to the storage dtype after every
//     op.
//   - Cost: fused stages are memory bound. The packed BF16/FP16 path only saves ALU
//     on add/mul/min/max; every other op (exp, erf, tanh, sin, pow, div, ...) already
//     round-tripped each lane through float, so FP32 removes conversions there.
//
// Stage-boundary operations (matmul, convolution, softmax, normalizations, attention,
// reductions, scans, segmented ops, ...) keep their own policies via
// defaultComputeDType(). An explicit compute dtype is always honoured, so callers can
// still request packed BF16/FP16 arithmetic.
static DataType defaultFusedPointwiseComputeDType(ExprOp op, DataType input_dtype, DataType output_dtype) {
    if (!isExpressionCompilerStageBoundaryOp(op) && isSupportedFusionFloatingType(input_dtype) &&
        isSupportedFusionFloatingType(output_dtype)) {
        return DataType::FP32;
    }
    return defaultComputeDType(input_dtype, output_dtype);
}

DataType toSupportedInputDType(ExprOp op, DataType dtype) {
    if (isExactUnsignedSubtractOp(op) && isExactUnsignedPointwiseDType(dtype)) {
        return dtype;
    }
    if (isBroadcastToOp(op) && isPassthroughInputDType(dtype)) {
        return dtype;
    }
    if (!isSupportedFusionFloatingType(dtype)) {
        throw std::runtime_error("Unsupported dtype in toSupportedInputDType.");
    }

    if (isReductionOp(op)) {
        // Dense reductions consume their materialized storage dtype directly. FP32 conversion, accumulation, and
        // finalization happen inside the central CUB iterators, so dtype resolution must not insert a compatibility
        // tensor at the reduction boundary.
        return dtype;
    }

    if (isSoftmaxOp(op)) {
        switch (dtype) {
            case DataType::FP16:
            case DataType::BF16:
            case DataType::FP32:
                return dtype;
            case DataType::FP8_E4M3:
            case DataType::FP8_E5M2:
                throw std::invalid_argument(
                    "Softmax does not accept FP8 input storage. Cast to FP16, BF16, or FP32 before Softmax.");
            default:
                throw std::runtime_error("Unhandled Softmax input dtype: " + TensorDescriptor::getElementTypeName(dtype));
        }
    }

    return dtype;
}

DataType promoteTensorValueDTypes(DataType a, DataType b) {
    if (a == b) {
        return a;
    }

    if (!isSupportedFusionFloatingType(a) || !isSupportedFusionFloatingType(b)) {
        throw std::runtime_error("Unsupported dtype in promoteTensorValueDTypes.");
    }

    if ((a == DataType::FP16 && b == DataType::BF16) || (a == DataType::BF16 && b == DataType::FP16)) {
        return DataType::FP32;
    }

    if (a == DataType::FP32 || b == DataType::FP32) {
        return DataType::FP32;
    }

    if (a == DataType::BF16 || b == DataType::BF16) {
        return DataType::BF16;
    }

    if (a == DataType::FP16 || b == DataType::FP16) {
        return DataType::FP16;
    }

    if (isFp8Type(a) && isFp8Type(b)) {
        // E4M3 and E5M2 have complementary range/precision tradeoffs. BF16
        // exactly represents every finite value from either FP8 format while
        // avoiding FP16's narrow exponent range as their common storage type.
        return DataType::BF16;
    }

    throw std::runtime_error("Unhandled dtype pair in promoteTensorValueDTypes.");
}

DataType promoteTensorValueDTypes(const std::vector<DataType>& dtypes) {
    if (dtypes.empty()) {
        throw std::runtime_error("promoteTensorValueDTypes requires at least one dtype.");
    }
    // Preserve the historical passthrough behavior for homogeneous tensor
    // dtypes, including exact integral/boolean types used by row-partition
    // expressions. Only heterogeneous inputs require floating promotion.
    const DataType first_dtype = dtypes.front();
    bool all_same = true;
    for (DataType dtype : dtypes) {
        if (dtype != first_dtype) {
            all_same = false;
            break;
        }
    }
    if (all_same) {
        return first_dtype;
    }

    bool has_fp8_e4m3 = false;
    bool has_fp8_e5m2 = false;
    bool has_fp16 = false;
    bool has_bf16 = false;
    bool has_fp32 = false;

    for (DataType dtype : dtypes) {
        if (!isSupportedFusionFloatingType(dtype)) {
            throw std::runtime_error("Unsupported dtype in promoteTensorValueDTypes.");
        }
        switch (dtype) {
            case DataType::FP8_E4M3:
                has_fp8_e4m3 = true;
                break;
            case DataType::FP8_E5M2:
                has_fp8_e5m2 = true;
                break;
            case DataType::FP16:
                has_fp16 = true;
                break;
            case DataType::BF16:
                has_bf16 = true;
                break;
            case DataType::FP32:
                has_fp32 = true;
                break;
            default:
                throw std::runtime_error("Unhandled dtype in promoteTensorValueDTypes.");
        }
    }

    // Resolve the complete input set rather than left-folding the binary
    // promotion rule. Mixed E4M3/E5M2 now promotes to BF16, which would make
    // a left fold order-dependent in the presence of FP16. An actual BF16 +
    // FP16 mixture still requires FP32; FP16 otherwise remains the common
    // storage supertype when it is explicitly present alongside only FP8.
    if (has_fp32 || (has_fp16 && has_bf16)) {
        return DataType::FP32;
    }
    if (has_bf16) {
        return DataType::BF16;
    }
    if (has_fp16) {
        return DataType::FP16;
    }
    if (has_fp8_e4m3 && has_fp8_e5m2) {
        return DataType::BF16;
    }
    if (has_fp8_e4m3) {
        return DataType::FP8_E4M3;
    }
    if (has_fp8_e5m2) {
        return DataType::FP8_E5M2;
    }

    throw std::runtime_error("Unhandled dtype set in promoteTensorValueDTypes.");
}

static DataType promoteWhereBranchDTypes(const std::vector<DataType>& dtypes) {
    if (dtypes.empty()) {
        return DataType::FP32;
    }

    bool all_same = true;
    for (DataType dtype : dtypes) {
        if (dtype != dtypes.front()) {
            all_same = false;
            break;
        }
    }
    if (all_same) {
        return dtypes.front();
    }

    bool all_floating = true;
    for (DataType dtype : dtypes) {
        if (!isSupportedFusionFloatingType(dtype)) {
            all_floating = false;
            break;
        }
    }
    if (all_floating) {
        return promoteTensorValueDTypes(dtypes);
    }

    throw std::runtime_error("Where branch dtypes must either match exactly or be supported floating dtypes.");
}

static DataType promoteRequiredComputeDType(ExprOp op, DataType current_compute_dtype, DataType propagated_dtype) {
    if (isCastOp(op)) {
        return toSupportedComputeDType(op, current_compute_dtype);
    }

    if (isComparisonOp(op) || isLogicalOp(op) || isWhereOp(op)) {
        if (isSupportedFusionFloatingType(current_compute_dtype) && isSupportedFusionFloatingType(propagated_dtype)) {
            return toSupportedComputeDType(op, promoteTensorValueDTypes(current_compute_dtype, propagated_dtype));
        }
        if (isSupportedFusionFloatingType(propagated_dtype)) {
            return toSupportedComputeDType(op, propagated_dtype);
        }
        return toSupportedComputeDType(op, current_compute_dtype);
    }

    return toSupportedComputeDType(op, promoteTensorValueDTypes(current_compute_dtype, propagated_dtype));
}

static DataType resolveNodeLogicalInputDType(const ExprNode& node,
                                             const std::vector<ExprNode>& nodes,
                                             const std::vector<DataType>& resolved_output_dtypes,
                                             const std::vector<DataType>& root_input_dtypes) {
    if (isInputOp(node.op)) {
        if (node.input_slot >= root_input_dtypes.size()) {
            throw std::runtime_error("Input slot out of range in resolveNodeLogicalInputDType.");
        }
        return root_input_dtypes[node.input_slot];
    }

    if (node.op == ExprOp::SCALAR_FP || node.op == ExprOp::FILL) {
        return node.output_dtype.has_value() ? node.output_dtype.value() : DataType::FP32;
    }

    if (node.op == ExprOp::DROPOUT) {
        // The seed and the sequence are integer control scalars and take no part in promotion.
        if (node.lhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error("Dropout node has parent index out of range in resolveNodeLogicalInputDType.");
        }
        return resolved_output_dtypes[node.lhs];
    }

    if (node.op == ExprOp::SCALE_GRADIENT) {
        // The scale acts on the gradient only and takes no part in promotion.
        if (node.lhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error("scaleGradient node has parent index out of range in resolveNodeLogicalInputDType.");
        }
        return resolved_output_dtypes[node.lhs];
    }

    if (node.op == ExprOp::CUDA_KERNEL_OUTPUT) {
        if (!node.output_dtype.has_value()) {
            throw std::runtime_error("CudaKernelExpression output node is missing output dtype.");
        }
        return node.output_dtype.value();
    }

    if (node.op == ExprOp::EMBEDDING_LOOKUP) {
        if (node.rhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error("EmbeddingLookup weights node has index out of range in resolveNodeLogicalInputDType.");
        }
        return resolved_output_dtypes[node.rhs];
    }

    // A block quantization and its routes read their operand as a cast does.
    if (node.op == ExprOp::CAST || isFp8QuantizeBlocksOp(node.op) || isFp8BlockRouteOp(node.op)) {
        if (node.lhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error("Cast node has parent index out of range in resolveNodeLogicalInputDType.");
        }
        return resolved_output_dtypes[node.lhs];
    }

    if (node.op == ExprOp::RAGGED_VALUEWISE_EXTENT) {
        if (node.lhs >= resolved_output_dtypes.size() || node.rhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error("ragged valuewise extent node has parent index out of range in resolveNodeLogicalInputDType.");
        }
        const DataType carrier_dtype = resolved_output_dtypes[node.rhs];
        if (node.ragged_runtime_extent_source != RaggedRuntimeExtentSource::HOST_EXTENT &&
            !isCanonicalRowPartitionOffsetDataType(carrier_dtype)) {
            throw std::runtime_error(
                "device ragged valuewise extent source must use the canonical UINT32 or UINT64 row-partition dtype, received: " +
                TensorDescriptor::getElementTypeName(carrier_dtype));
        }
        return resolved_output_dtypes[node.lhs];
    }

    if (node.op == ExprOp::RAGGED_SOFTMAX_BACKWARD) {
        if (node.lhs >= resolved_output_dtypes.size() || node.rhs >= resolved_output_dtypes.size() ||
            node.aux >= resolved_output_dtypes.size()) {
            throw std::runtime_error("ragged Softmax backward node has parent index out of range in resolveNodeLogicalInputDType.");
        }
        const DataType y_dtype = resolved_output_dtypes[node.lhs];
        const DataType dy_dtype = resolved_output_dtypes[node.rhs];
        const DataType offsets_dtype = resolved_output_dtypes[node.aux];
        if (y_dtype != dy_dtype) {
            throw std::runtime_error("ragged Softmax backward requires Y and dY to have identical storage dtype.");
        }
        if (!isCanonicalRowPartitionOffsetDataType(offsets_dtype)) {
            throw std::runtime_error("ragged Softmax backward offsets must have UINT32 or UINT64 dtype.");
        }
        return node.output_dtype.value_or(y_dtype);
    }

    if (isAnyDirectConv1dOp(node.op) || isAnyDirectConvNdOp(node.op)) {
        // The bias is read per channel into the FP32 sum; it does not set the input dtype.
        if (node.lhs >= resolved_output_dtypes.size() || node.rhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error("direct Conv1D node has parent index out of range in resolveNodeLogicalInputDType.");
        }
        // A fold has no filter: its filter operand is a scalar that is not read.
        if (node.direct_conv1d_fold) {
            return resolved_output_dtypes[node.lhs];
        }
        return promoteTensorValueDTypes(resolved_output_dtypes[node.lhs], resolved_output_dtypes[node.rhs]);
    }

    if (isBroadcastToOp(node.op)) {
        if (node.lhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error("BROADCAST_TO node has parent index out of range in resolveNodeLogicalInputDType.");
        }
        return resolved_output_dtypes[node.lhs];
    }

    if (isAnyPoolOp(node.op) || isAnyUpsampleOp(node.op)) {
        // A pooling's or an upsampling's values are its input's (a backward's: the incoming gradient's); what a pooling's
        // backward locates maxima by (its alpha) is no part of its dtype.
        if (node.lhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error("Pooling or upsampling node has parent index out of range in resolveNodeLogicalInputDType.");
        }
        return resolved_output_dtypes[node.lhs];
    }

    if (node.op == ExprOp::TAKE_ALONG_AXIS || node.op == ExprOp::TAKE_ALONG_AXIS_BACKWARD) {
        // The backward's lhs is the incoming gradient, in the indices' dims; its rhs is the forward's indices.
        const std::string name = node.op == ExprOp::TAKE_ALONG_AXIS ? "take_along_axis" : "take_along_axis_backward";
        if (node.lhs >= resolved_output_dtypes.size() || node.rhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error(name + " node has parent index out of range in resolveNodeLogicalInputDType.");
        }
        const DataType indices_dtype = resolved_output_dtypes[node.rhs];
        if (indices_dtype != DataType::UINT32 && indices_dtype != DataType::UINT64) {
            throw std::runtime_error(name + " indices must have UINT32 or UINT64 dtype, received: " +
                                     TensorDescriptor::getElementTypeName(indices_dtype));
        }
        return resolved_output_dtypes[node.lhs];
    }

    if (node.op == ExprOp::SEGMENTED_SCAN) {
        if (node.lhs >= resolved_output_dtypes.size() || node.rhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error("segmented_scan node has parent index out of range in resolveNodeLogicalInputDType.");
        }
        const DataType offsets_dtype = resolved_output_dtypes[node.rhs];
        if (!isCanonicalRowPartitionOffsetDataType(offsets_dtype)) {
            throw std::runtime_error("segmented_scan offsets must have UINT32 or UINT64 dtype, received: " +
                                     TensorDescriptor::getElementTypeName(offsets_dtype));
        }
        return resolved_output_dtypes[node.lhs];
    }

    if (isSegmentedReduceOp(node.op)) {
        if (node.lhs >= resolved_output_dtypes.size() || node.rhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error("segmented-reduction node has parent index out of range in resolveNodeLogicalInputDType.");
        }
        const DataType offsets_dtype = resolved_output_dtypes[node.rhs];
        if (!isCanonicalRowPartitionOffsetDataType(offsets_dtype)) {
            throw std::runtime_error("segmented-reduction offsets must have UINT32 or UINT64 dtype, received: " +
                                     TensorDescriptor::getElementTypeName(offsets_dtype));
        }
        return resolved_output_dtypes[node.lhs];
    }

    if (isSegmentedBroadcastOp(node.op)) {
        if (node.lhs >= resolved_output_dtypes.size() || node.rhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error("segmented-broadcast node has parent index out of range in resolveNodeLogicalInputDType.");
        }
        const DataType offsets_dtype = resolved_output_dtypes[node.rhs];
        if (!isCanonicalRowPartitionOffsetDataType(offsets_dtype)) {
            throw std::runtime_error("segmented-broadcast offsets must have UINT32 or UINT64 dtype, received: " +
                                     TensorDescriptor::getElementTypeName(offsets_dtype));
        }
        return resolved_output_dtypes[node.lhs];
    }

    if (isSegmentedReduceMinMaxBackwardOp(node.op)) {
        if (node.lhs >= resolved_output_dtypes.size() || node.rhs >= resolved_output_dtypes.size() ||
            node.aux >= resolved_output_dtypes.size()) {
            throw std::runtime_error(
                "segmented reduce-min/max backward node has parent index out of range in resolveNodeLogicalInputDType.");
        }
        const DataType offsets_dtype = resolved_output_dtypes[node.aux];
        if (!isCanonicalRowPartitionOffsetDataType(offsets_dtype)) {
            throw std::runtime_error(
                "segmented reduce-min/max backward offsets must have UINT32 or UINT64 dtype, received: " +
                TensorDescriptor::getElementTypeName(offsets_dtype));
        }
        return promoteTensorValueDTypes(resolved_output_dtypes[node.lhs], resolved_output_dtypes[node.rhs]);
    }

    if (node.op == ExprOp::SCAN_MIN_BACKWARD || node.op == ExprOp::SCAN_MAX_BACKWARD ||
        node.op == ExprOp::SEGMENTED_SCAN_MIN_BACKWARD || node.op == ExprOp::SEGMENTED_SCAN_MAX_BACKWARD) {
        const bool segmented = node.op == ExprOp::SEGMENTED_SCAN_MIN_BACKWARD || node.op == ExprOp::SEGMENTED_SCAN_MAX_BACKWARD;
        if (node.lhs >= resolved_output_dtypes.size() || node.rhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error("scan min/max backward node has parent index out of range in resolveNodeLogicalInputDType.");
        }
        if (segmented) {
            if (node.aux >= resolved_output_dtypes.size()) {
                throw std::runtime_error("segmented scan min/max backward offsets node has index out of range in resolveNodeLogicalInputDType.");
            }
            const DataType offsets_dtype = resolved_output_dtypes[node.aux];
            if (!isCanonicalRowPartitionOffsetDataType(offsets_dtype)) {
                throw std::runtime_error("segmented scan min/max backward offsets must have UINT32 or UINT64 dtype, received: " +
                                         TensorDescriptor::getElementTypeName(offsets_dtype));
            }
        }

        // Offsets are structural metadata for segmented scan backward; they must
        // not participate in numeric dtype promotion with the input values and
        // upstream gradients.
        return promoteTensorValueDTypes(resolved_output_dtypes[node.lhs], resolved_output_dtypes[node.rhs]);
    }

    std::vector<DataType> tensor_parent_dtypes;
    tensor_parent_dtypes.reserve(4);

    auto add_tensor_parent = [&](uint32_t parent_idx) {
        if (parent_idx >= nodes.size()) {
            throw std::runtime_error("Parent node index out of range in resolveNodeLogicalInputDType.");
        }
        if (nodes[parent_idx].op == ExprOp::SCALAR_FP || nodes[parent_idx].op == ExprOp::RUNTIME_SCALAR ||
            nodes[parent_idx].op == ExprOp::TENSOR_RUNTIME_SCALAR) {
            return;
        }
        tensor_parent_dtypes.push_back(resolved_output_dtypes[parent_idx]);
    };

    forEachDTypeValueOperand(node, add_tensor_parent);

    if (isWhereOp(node.op)) {
        if (node.lhs >= resolved_output_dtypes.size() || node.rhs >= resolved_output_dtypes.size() || node.aux >= resolved_output_dtypes.size()) {
            throw std::runtime_error("Where node has parent index out of range in resolveNodeLogicalInputDType.");
        }
        const DataType condition_dtype = resolved_output_dtypes[node.lhs];
        if (condition_dtype != DataType::BOOLEAN) {
            throw std::runtime_error("Where condition must have BOOLEAN dtype, received: " +
                                     TensorDescriptor::getElementTypeName(condition_dtype));
        }

        std::vector<DataType> branch_dtypes;
        branch_dtypes.reserve(2);
        const ExprNode& true_parent = nodes[node.rhs];
        const ExprNode& false_parent = nodes[node.aux];
        if (true_parent.op != ExprOp::SCALAR_FP && true_parent.op != ExprOp::RUNTIME_SCALAR &&
            true_parent.op != ExprOp::TENSOR_RUNTIME_SCALAR) {
            branch_dtypes.push_back(resolved_output_dtypes[node.rhs]);
        }
        if (false_parent.op != ExprOp::SCALAR_FP && false_parent.op != ExprOp::RUNTIME_SCALAR &&
            false_parent.op != ExprOp::TENSOR_RUNTIME_SCALAR) {
            branch_dtypes.push_back(resolved_output_dtypes[node.aux]);
        }
        return promoteWhereBranchDTypes(branch_dtypes);
    }

    if (tensor_parent_dtypes.empty()) {
        return DataType::FP32;
    }
    if (isComparisonOp(node.op) || isLogicalOp(node.op)) {
        bool saw_floating = false;
        bool saw_integral = false;
        std::vector<DataType> floating_parent_dtypes;
        for (DataType dtype : tensor_parent_dtypes) {
            if (isSupportedFusionFloatingType(dtype)) {
                saw_floating = true;
                floating_parent_dtypes.push_back(dtype);
            } else if (dtype == DataType::BOOLEAN || dtype == DataType::UINT8 || dtype == DataType::INT8 || dtype == DataType::UINT16 ||
                       dtype == DataType::INT16 || dtype == DataType::UINT32 || dtype == DataType::INT32 || dtype == DataType::UINT64 ||
                       dtype == DataType::INT64) {
                saw_integral = true;
            } else {
                const char* kind = isComparisonOp(node.op) ? "comparison" : "logical";
                throw std::runtime_error(std::string("Unsupported ") + kind + " expression input dtype: " +
                                         TensorDescriptor::getElementTypeName(dtype));
            }
        }
        if (saw_floating) {
            return promoteTensorValueDTypes(floating_parent_dtypes);
        }
        if (isLogicalOp(node.op) && !saw_integral) {
            return DataType::BOOLEAN;
        }
        if (isLogicalOp(node.op)) {
            return DataType::BOOLEAN;
        }
        return DataType::FP32;
    }
    return promoteTensorValueDTypes(tensor_parent_dtypes);
}

static DataType resolveNodeOutputDType(const ExprNode& node,
                                       const std::vector<ExprNode>& nodes,
                                       const std::vector<DataType>& resolved_output_dtypes,
                                       const std::vector<DataType>& root_input_dtypes) {
    if (isInputOp(node.op)) {
        if (node.input_slot >= root_input_dtypes.size()) {
            throw std::runtime_error("Input slot out of range in resolveNodeOutputDType.");
        }

        const DataType default_output = root_input_dtypes[node.input_slot];
        return node.output_dtype.has_value() ? node.output_dtype.value() : default_output;
    }

    if (node.op == ExprOp::SCALAR_FP || node.op == ExprOp::FILL) {
        return node.output_dtype.has_value() ? node.output_dtype.value() : DataType::FP32;
    }

    if (node.op == ExprOp::DROPOUT) {
        // The seed and the sequence are integer control scalars: the result is the value's dtype.
        if (node.lhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error("Dropout node has parent index out of range in resolveNodeOutputDType.");
        }
        return node.output_dtype.has_value() ? node.output_dtype.value() : resolved_output_dtypes[node.lhs];
    }

    if (node.op == ExprOp::SCALE_GRADIENT) {
        // The value itself: the value's dtype (the scale is a control scalar).
        if (node.lhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error("scaleGradient node has parent index out of range in resolveNodeOutputDType.");
        }
        return node.output_dtype.has_value() ? node.output_dtype.value() : resolved_output_dtypes[node.lhs];
    }

    if (node.op == ExprOp::CUDA_KERNEL_OUTPUT) {
        if (!node.output_dtype.has_value()) {
            throw std::runtime_error("CudaKernelExpression output node is missing output dtype.");
        }
        return node.output_dtype.value();
    }

    if (node.op == ExprOp::EMBEDDING_LOOKUP) {
        if (node.rhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error("EmbeddingLookup weights node has index out of range in resolveNodeOutputDType.");
        }
        const DataType weights_dtype = resolved_output_dtypes[node.rhs];
        return node.output_dtype.has_value() ? node.output_dtype.value() : weights_dtype;
    }

    // A block quantization's output dtype is its FP8 element type, its routes' their own (the scales' UINT8), as a
    // cast's is its target.
    if (node.op == ExprOp::CAST || isFp8QuantizeBlocksOp(node.op) || isFp8BlockRouteOp(node.op)) {
        if (!node.output_dtype.has_value()) {
            throw std::runtime_error("Cast node is missing output dtype in resolveNodeOutputDType.");
        }
        return node.output_dtype.value();
    }

    if (isBroadcastToOp(node.op)) {
        if (node.lhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error("BROADCAST_TO node has parent index out of range in resolveNodeOutputDType.");
        }
        const DataType input_dtype = resolved_output_dtypes[node.lhs];
        if (node.output_dtype.has_value() && node.output_dtype.value() != input_dtype) {
            throw std::runtime_error("BROADCAST_TO preserves dtype; use CAST as a separate operation for dtype conversion.");
        }
        return input_dtype;
    }

    if (node.op == ExprOp::RAGGED_VALUEWISE_EXTENT) {
        if (node.lhs >= resolved_output_dtypes.size() || node.rhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error("ragged valuewise extent node has parent index out of range in resolveNodeOutputDType.");
        }
        const DataType carrier_dtype = resolved_output_dtypes[node.rhs];
        if (node.ragged_runtime_extent_source != RaggedRuntimeExtentSource::HOST_EXTENT &&
            !isCanonicalRowPartitionOffsetDataType(carrier_dtype)) {
            throw std::runtime_error(
                "device ragged valuewise extent source must use the canonical UINT32 or UINT64 row-partition dtype, received: " +
                TensorDescriptor::getElementTypeName(carrier_dtype));
        }
        return node.output_dtype.has_value() ? node.output_dtype.value() : resolved_output_dtypes[node.lhs];
    }

    if (node.op == ExprOp::RAGGED_SOFTMAX_BACKWARD) {
        if (node.lhs >= resolved_output_dtypes.size() || node.rhs >= resolved_output_dtypes.size() ||
            node.aux >= resolved_output_dtypes.size()) {
            throw std::runtime_error("ragged Softmax backward node has parent index out of range in resolveNodeOutputDType.");
        }
        const DataType y_dtype = resolved_output_dtypes[node.lhs];
        const DataType dy_dtype = resolved_output_dtypes[node.rhs];
        const DataType offsets_dtype = resolved_output_dtypes[node.aux];
        if (y_dtype != dy_dtype) {
            throw std::runtime_error("ragged Softmax backward requires Y and dY to have identical storage dtype.");
        }
        if (!isCanonicalRowPartitionOffsetDataType(offsets_dtype)) {
            throw std::runtime_error("ragged Softmax backward offsets must have UINT32 or UINT64 dtype.");
        }
        return node.output_dtype.value_or(y_dtype);
    }

    if (isAnyDirectConv1dOp(node.op) || isAnyDirectConvNdOp(node.op)) {
        if (node.lhs >= resolved_output_dtypes.size() || node.rhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error("direct Conv1D node has parent index out of range in resolveNodeOutputDType.");
        }
        if (node.output_dtype.has_value()) {
            return node.output_dtype.value();
        }
        // A gradient has the dtype of what it is the gradient of.
        switch (node.op) {
            case ExprOp::DIRECT_CONV1D_BACKWARD_X:
            case ExprOp::DIRECT_CONVND_BACKWARD_X:
                return resolved_output_dtypes[node.lhs];
            case ExprOp::DIRECT_CONV1D_BACKWARD_FILTER:
            case ExprOp::DIRECT_CONVND_BACKWARD_FILTER:
                return resolved_output_dtypes[node.rhs];
            case ExprOp::DIRECT_CONV1D_BACKWARD_BIAS:
            case ExprOp::DIRECT_CONVND_BACKWARD_BIAS:
                if (node.alpha_node >= resolved_output_dtypes.size()) {
                    throw std::runtime_error("direct convolution bias gradient has its bias out of range in resolveNodeOutputDType.");
                }
                return resolved_output_dtypes[node.alpha_node];
            default:
                return promoteTensorValueDTypes(resolved_output_dtypes[node.lhs], resolved_output_dtypes[node.rhs]);
        }
    }

    if (isAnyPoolOp(node.op) || isAnyUpsampleOp(node.op)) {
        // A pooling's or an upsampling's values are its input's (a backward's: the incoming gradient's); what a pooling's
        // backward locates maxima by (its alpha) is no part of its dtype.
        if (node.lhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error("Pooling or upsampling node has parent index out of range in resolveNodeOutputDType.");
        }
        return node.output_dtype.has_value() ? node.output_dtype.value() : resolved_output_dtypes[node.lhs];
    }

    if (node.op == ExprOp::TAKE_ALONG_AXIS || node.op == ExprOp::TAKE_ALONG_AXIS_BACKWARD) {
        // The backward's result has the incoming gradient's dtype unless the node sets one.
        const std::string name = node.op == ExprOp::TAKE_ALONG_AXIS ? "take_along_axis" : "take_along_axis_backward";
        if (node.lhs >= resolved_output_dtypes.size() || node.rhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error(name + " node has parent index out of range in resolveNodeOutputDType.");
        }
        const DataType indices_dtype = resolved_output_dtypes[node.rhs];
        if (indices_dtype != DataType::UINT32 && indices_dtype != DataType::UINT64) {
            throw std::runtime_error(name + " indices must have UINT32 or UINT64 dtype, received: " +
                                     TensorDescriptor::getElementTypeName(indices_dtype));
        }
        const DataType input_dtype = resolved_output_dtypes[node.lhs];
        return node.output_dtype.has_value() ? node.output_dtype.value() : input_dtype;
    }

    if (node.op == ExprOp::RMSNORM || node.op == ExprOp::LAYERNORM) {
        if (node.lhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error("Normalization node has input index out of range in resolveNodeOutputDType.");
        }
        const DataType input_dtype = resolved_output_dtypes[node.lhs];
        return node.output_dtype.has_value() ? node.output_dtype.value() : input_dtype;
    }

    if (isRmsNormBackwardOp(node.op)) {
        if (node.lhs >= resolved_output_dtypes.size() || node.rhs >= resolved_output_dtypes.size() ||
            node.aux >= resolved_output_dtypes.size()) {
            throw std::runtime_error("RMSNorm-backward node has input index out of range in resolveNodeOutputDType.");
        }
        const DataType default_dtype = node.op == ExprOp::RMSNORM_BACKWARD_X ? resolved_output_dtypes[node.lhs]
                                                                            : resolved_output_dtypes[node.rhs];
        return node.output_dtype.value_or(default_dtype);
    }

    if (isLayerNormBackwardOp(node.op)) {
        if (node.lhs >= resolved_output_dtypes.size() || node.rhs >= resolved_output_dtypes.size() ||
            node.aux >= resolved_output_dtypes.size()) {
            throw std::runtime_error("LayerNorm-backward node has input index out of range in resolveNodeOutputDType.");
        }
        const DataType default_dtype = node.op == ExprOp::LAYERNORM_BACKWARD_X
            ? resolved_output_dtypes[node.lhs] : resolved_output_dtypes[node.rhs];
        return node.output_dtype.value_or(default_dtype);
    }

    if (node.op == ExprOp::SCAN || node.op == ExprOp::SEGMENTED_SCAN) {
        if (node.lhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error("Scan node has input index out of range in resolveNodeOutputDType.");
        }
        if (node.op == ExprOp::SEGMENTED_SCAN) {
            if (node.rhs >= resolved_output_dtypes.size()) {
                throw std::runtime_error("segmented_scan offsets node has index out of range in resolveNodeOutputDType.");
            }
            const DataType offsets_dtype = resolved_output_dtypes[node.rhs];
            if (!isCanonicalRowPartitionOffsetDataType(offsets_dtype)) {
                throw std::runtime_error("segmented_scan offsets must have UINT32 or UINT64 dtype, received: " +
                                         TensorDescriptor::getElementTypeName(offsets_dtype));
            }
        }
        // A value scan writes its input's dtype unless asked for another; the scan stage's compile checks that the kernel
        // takes the pair (a float sum or product may write any float dtype).
        const bool arg_scan = node.scan_op == ScanOp::ArgMin || node.scan_op == ScanOp::ArgMax;
        if (arg_scan) {
            if (node.output_dtype.has_value() && node.output_dtype.value() != DataType::UINT32) {
                throw std::runtime_error("Expression arg scan output dtype must be UINT32.");
            }
            return DataType::UINT32;
        }
        return node.output_dtype.value_or(resolved_output_dtypes[node.lhs]);
    }

    if (isSegmentedReduceOp(node.op)) {
        if (node.lhs >= resolved_output_dtypes.size() || node.rhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error("segmented-reduction node has parent index out of range in resolveNodeOutputDType.");
        }
        const DataType offsets_dtype = resolved_output_dtypes[node.rhs];
        if (!isCanonicalRowPartitionOffsetDataType(offsets_dtype)) {
            throw std::runtime_error("segmented-reduction offsets must have UINT32 or UINT64 dtype, received: " +
                                     TensorDescriptor::getElementTypeName(offsets_dtype));
        }
        const DataType input_dtype = resolved_output_dtypes[node.lhs];
        (void)input_dtype;
        // Offset-segmented CUB reductions may intentionally emit a different
        // storage dtype than their source (for example FP16/BF16/FP8 -> FP32)
        // while accumulating internally in FP32. Backend capability validation
        // is performed when the segmented-reduction stage is compiled.
        return node.output_dtype.value_or(resolved_output_dtypes[node.lhs]);
    }

    if (isSegmentedBroadcastOp(node.op)) {
        if (node.lhs >= resolved_output_dtypes.size() || node.rhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error("segmented-broadcast node has parent index out of range in resolveNodeOutputDType.");
        }
        const DataType offsets_dtype = resolved_output_dtypes[node.rhs];
        if (!isCanonicalRowPartitionOffsetDataType(offsets_dtype)) {
            throw std::runtime_error("segmented-broadcast offsets must have UINT32 or UINT64 dtype, received: " +
                                     TensorDescriptor::getElementTypeName(offsets_dtype));
        }
        const DataType input_dtype = resolved_output_dtypes[node.lhs];
        if (node.output_dtype.has_value() && node.output_dtype.value() != input_dtype) {
            throw std::runtime_error("Expression segmented broadcast currently requires output dtype to match input dtype.");
        }
        return input_dtype;
    }


    if (isSegmentedReduceMinMaxBackwardOp(node.op)) {
        if (node.lhs >= resolved_output_dtypes.size() || node.rhs >= resolved_output_dtypes.size() ||
            node.aux >= resolved_output_dtypes.size()) {
            throw std::runtime_error(
                "segmented reduce-min/max backward node has input index out of range in resolveNodeOutputDType.");
        }
        const DataType offsets_dtype = resolved_output_dtypes[node.aux];
        if (!isCanonicalRowPartitionOffsetDataType(offsets_dtype)) {
            throw std::runtime_error(
                "segmented reduce-min/max backward offsets must have UINT32 or UINT64 dtype, received: " +
                TensorDescriptor::getElementTypeName(offsets_dtype));
        }
        const DataType grad_dtype = resolved_output_dtypes[node.rhs];
        if (node.output_dtype.has_value() && node.output_dtype.value() != grad_dtype) {
            throw std::runtime_error("segmented reduce-min/max backward output dtype must match grad-output dtype.");
        }
        return grad_dtype;
    }

    if (node.op == ExprOp::SCAN_MIN_BACKWARD || node.op == ExprOp::SCAN_MAX_BACKWARD ||
        node.op == ExprOp::SEGMENTED_SCAN_MIN_BACKWARD || node.op == ExprOp::SEGMENTED_SCAN_MAX_BACKWARD) {
        const bool segmented = node.op == ExprOp::SEGMENTED_SCAN_MIN_BACKWARD || node.op == ExprOp::SEGMENTED_SCAN_MAX_BACKWARD;
        if (node.lhs >= resolved_output_dtypes.size() || node.rhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error("scan min/max backward node has input index out of range in resolveNodeOutputDType.");
        }
        if (segmented) {
            if (node.aux >= resolved_output_dtypes.size()) {
                throw std::runtime_error("segmented scan min/max backward offsets node has index out of range in resolveNodeOutputDType.");
            }
            const DataType offsets_dtype = resolved_output_dtypes[node.aux];
            if (!isCanonicalRowPartitionOffsetDataType(offsets_dtype)) {
                throw std::runtime_error("segmented scan min/max backward offsets must have UINT32 or UINT64 dtype, received: " +
                                         TensorDescriptor::getElementTypeName(offsets_dtype));
            }
        }
        // dx in the dtype asked for (autodiff asks for x's gradient dtype), else dy's: the kernel reads x and dy and
        // writes dx each in its own float dtype (ScanMinMaxBackward.h).
        return node.output_dtype.value_or(resolved_output_dtypes[node.rhs]);
    }

    if (isReductionOp(node.op)) {
        if (node.op == ExprOp::REDUCE_ARGMIN || node.op == ExprOp::REDUCE_ARGMAX) {
            // The arg reductions write UINT32 indices.
            if (node.output_dtype.has_value() && node.output_dtype.value() != DataType::UINT32) {
                throw std::runtime_error("argmin / argmax produce UINT32 indices; requested output dtype: " +
                                         TensorDescriptor::getElementTypeName(node.output_dtype.value()));
            }
            return DataType::UINT32;
        }

        // Dense value reductions accumulate/finalize in FP32, but the CUB backend
        // converts that FP32 aggregate directly when storing the final result.  Keep
        // output storage dtype independent from compute dtype so callers can request
        // BF16/FP16/FP8 materialization without an intermediate FP32 tensor + cast.
        const DataType output_dtype = node.output_dtype.value_or(DataType::FP32);
        if (!isSupportedFusionFloatingType(output_dtype)) {
            throw std::runtime_error("Dense floating-point reduction requested unsupported output dtype: " +
                                     TensorDescriptor::getElementTypeName(output_dtype));
        }
        return output_dtype;
    }

    std::vector<DataType> tensor_parent_dtypes;
    tensor_parent_dtypes.reserve(4);

    auto add_tensor_parent = [&](uint32_t parent_idx) {
        if (parent_idx >= nodes.size()) {
            throw std::runtime_error("Parent node index out of range in resolveNodeOutputDType.");
        }
        if (nodes[parent_idx].op == ExprOp::SCALAR_FP || nodes[parent_idx].op == ExprOp::RUNTIME_SCALAR ||
            nodes[parent_idx].op == ExprOp::TENSOR_RUNTIME_SCALAR) {
            return;
        }
        tensor_parent_dtypes.push_back(resolved_output_dtypes[parent_idx]);
    };

    forEachDTypeValueOperand(node, add_tensor_parent);

    if (node.op == ExprOp::ATTENTION_BACKWARD_BIAS) {
        if (node.lhs >= resolved_output_dtypes.size()) {
            throw std::runtime_error("Attention-backward dBias node has q input index out of range in resolveNodeOutputDType.");
        }
        const DataType cudnn_dbias_dtype = resolved_output_dtypes[node.lhs];
        return node.output_dtype.has_value() ? node.output_dtype.value() : cudnn_dbias_dtype;
    }

    if (isBooleanOutputOp(node.op)) {
        return node.output_dtype.has_value() ? node.output_dtype.value() : DataType::BOOLEAN;
    }

    if (isWhereOp(node.op)) {
        if (node.lhs >= resolved_output_dtypes.size() || node.rhs >= resolved_output_dtypes.size() || node.aux >= resolved_output_dtypes.size()) {
            throw std::runtime_error("Where node has parent index out of range in resolveNodeOutputDType.");
        }
        const DataType condition_dtype = resolved_output_dtypes[node.lhs];
        if (condition_dtype != DataType::BOOLEAN) {
            throw std::runtime_error("Where condition must have BOOLEAN dtype, received: " +
                                     TensorDescriptor::getElementTypeName(condition_dtype));
        }

        std::vector<DataType> branch_dtypes;
        branch_dtypes.reserve(2);
        const ExprNode& true_parent = nodes[node.rhs];
        const ExprNode& false_parent = nodes[node.aux];
        if (true_parent.op != ExprOp::SCALAR_FP && true_parent.op != ExprOp::RUNTIME_SCALAR &&
            true_parent.op != ExprOp::TENSOR_RUNTIME_SCALAR) {
            branch_dtypes.push_back(resolved_output_dtypes[node.rhs]);
        }
        if (false_parent.op != ExprOp::SCALAR_FP && false_parent.op != ExprOp::RUNTIME_SCALAR &&
            false_parent.op != ExprOp::TENSOR_RUNTIME_SCALAR) {
            branch_dtypes.push_back(resolved_output_dtypes[node.aux]);
        }
        const DataType default_output = promoteWhereBranchDTypes(branch_dtypes);
        return node.output_dtype.has_value() ? node.output_dtype.value() : default_output;
    }

    const DataType default_output = tensor_parent_dtypes.empty() ? DataType::FP32 : promoteTensorValueDTypes(tensor_parent_dtypes);

    // An FP8 GEMM's output is BF16 by default (FP8 policy): a MATMUL of FP8 operands with no output dtype of its own
    // writes BF16, not the FP8 the promotion gives. A gradient GEMM's output is asked for by autodiff.
    if (node.op == ExprOp::MATMUL && !node.output_dtype.has_value() && isFp8Type(default_output)) {
        return DataType::BF16;
    }
    // A GEMM of tensor-scaled FP16 copies (Expression::quantizeFp16TensorScaled) writes FP32 by default: the product of
    // two scaled operands is wherever it is, not where plain FP16 holds it.
    if (node.op == ExprOp::MATMUL && !node.output_dtype.has_value() &&
        ((node.lhs < nodes.size() && isFp16TensorQuantization(nodes[node.lhs])) || (node.rhs < nodes.size() && isFp16TensorQuantization(nodes[node.rhs])))) {
        return DataType::FP32;
    }

    return node.output_dtype.has_value() ? node.output_dtype.value() : default_output;
}

static void seedRequiredComputeDType(std::optional<DataType>& slot, DataType dtype) {
    if (!isSupportedFusionFloatingType(dtype)) {
        return;
    }

    if (!slot.has_value()) {
        slot = dtype;
    } else {
        slot = promoteTensorValueDTypes(slot.value(), dtype);
    }
}

static void propagateMaterializedOutputComputeDTypes(PhysicalExpression& expr,
                                                     const std::vector<uint32_t>& materialized_output_nodes,
                                                     const std::vector<uint8_t>& explicit_compute_dtype) {
    std::vector<std::optional<DataType>> required_compute_dtype(expr.nodes.size(), std::nullopt);

    for (uint32_t output_node_idx : materialized_output_nodes) {
        if (output_node_idx >= expr.nodes.size()) {
            throw std::runtime_error("Output node index out of range in propagateMaterializedOutputComputeDTypes.");
        }

        const ExprNode& output_node = expr.nodes[output_node_idx];
        if (output_node.compute_dtype.has_value()) {
            seedRequiredComputeDType(required_compute_dtype[output_node_idx], output_node.compute_dtype.value());
        } else if (output_node.output_dtype.has_value()) {
            seedRequiredComputeDType(required_compute_dtype[output_node_idx], output_node.output_dtype.value());
        }
    }
    // A convolution's value computed another way (convolutionForwardValueNode) is materialized as the
    // convolution's: its producers are seeded as a plan output's are, so they resolve as they do where that expression
    // is the plan's output itself. The convolution passes nothing down to it (below).
    for (const ExprNode& node : expr.nodes) {
        const uint32_t forward_idx = convolutionForwardValueNode(node);
        if (forward_idx == UINT32_MAX) {
            continue;
        }
        if (forward_idx >= expr.nodes.size()) {
            throw std::runtime_error("A convolution's forward value is out of range in propagateMaterializedOutputComputeDTypes.");
        }
        const ExprNode& forward_node = expr.nodes[forward_idx];
        if (forward_node.compute_dtype.has_value()) {
            seedRequiredComputeDType(required_compute_dtype[forward_idx], forward_node.compute_dtype.value());
        } else if (forward_node.output_dtype.has_value()) {
            seedRequiredComputeDType(required_compute_dtype[forward_idx], forward_node.output_dtype.value());
        }
    }

    for (int64_t node_idx_signed = static_cast<int64_t>(expr.nodes.size()) - 1; node_idx_signed >= 0; --node_idx_signed) {
        const uint32_t node_idx = static_cast<uint32_t>(node_idx_signed);
        if (!required_compute_dtype[node_idx].has_value()) {
            continue;
        }

        ExprNode& node = expr.nodes[node_idx];
        DataType propagated_dtype = required_compute_dtype[node_idx].value();

        if (!Expression::isLeafOp(node.op) && node.compute_dtype.has_value()) {
            if (!explicit_compute_dtype[node_idx]) {
                node.compute_dtype = promoteRequiredComputeDType(node.op, node.compute_dtype.value(), propagated_dtype);
            }
            propagated_dtype = node.compute_dtype.value();
        }

        auto propagate_to_parent = [&](uint32_t parent_idx) {
            if (parent_idx >= expr.nodes.size()) {
                throw std::runtime_error("Parent node index out of range in propagateMaterializedOutputComputeDTypes.");
            }
            seedRequiredComputeDType(required_compute_dtype[parent_idx], propagated_dtype);
        };

        auto propagate_to_floating_parent = [&](uint32_t parent_idx) {
            if (parent_idx >= expr.nodes.size()) {
                throw std::runtime_error("Parent node index out of range in propagateMaterializedOutputComputeDTypes.");
            }
            if (expr.nodes[parent_idx].output_dtype.has_value() && isSupportedFusionFloatingType(expr.nodes[parent_idx].output_dtype.value())) {
                seedRequiredComputeDType(required_compute_dtype[parent_idx], propagated_dtype);
            }
        };

        if (node.op == ExprOp::CAST || isFp8QuantizeBlocksOp(node.op) || isFp8BlockRouteOp(node.op)) {
            // Cast is an explicit dtype-conversion boundary. Do not force the
            // source expression to compute in the destination dtype.
        } else if (isReductionOp(node.op) || isSegmentedReduceOp(node.op)) {
            // A reduction's FP32 compute policy belongs to the reduction stage only (a segmented reduction's too).
            // The materialized producer still needs to honor its own compute policy:
            // for example, an FP32 trunk assembled from an FP16 and an FP32 branch
            // must evaluate the FP16 branch in FP32 before materialization.  Seed the
            // producer with its already-resolved compute dtype rather than propagating
            // the reduction's mandatory FP32 compute dtype.  This preserves BF16
            // producers as BF16 while still widening genuinely FP32 producer graphs.
            if (node.lhs >= expr.nodes.size()) {
                throw std::runtime_error(
                    "Reduction parent node index out of range in propagateMaterializedOutputComputeDTypes.");
            }
            const ExprNode& producer = expr.nodes[node.lhs];
            if (producer.compute_dtype.has_value()) {
                seedRequiredComputeDType(required_compute_dtype[node.lhs], producer.compute_dtype.value());
            } else if (producer.output_dtype.has_value()) {
                seedRequiredComputeDType(required_compute_dtype[node.lhs], producer.output_dtype.value());
            }
        } else if (node.op == ExprOp::DROPOUT || node.op == ExprOp::WHERE) {
            // Only floating values are widened: a WHERE's branches may be integers (and its condition, like dropout's
            // seed and sequence, is not a value).
            forEachDTypeValueOperand(node, propagate_to_floating_parent);
        } else if (isAnyDirectConv1dOp(node.op) || isAnyDirectConvNdOp(node.op)) {
            // x, the filter, the bias and dY (and a route's forward result) are read into FP32 sums. None of them needs a
            // wider producer. Nor does a convolution's value computed another way: it is that expression's own.
        } else {
            // The values the op computes with take its compute requirement. Indices, conditions, seeds, scales and
            // structural metadata (offsets, sequence lengths, page tables) do not: an integer index computed from
            // other values keeps its integer compute.
            forEachDTypeValueOperand(node, propagate_to_parent);
        }
    }
}

static bool matmulNodeUsesFp8Storage(const ExprNode& node,
                                      const std::vector<ExprNode>& nodes,
                                      const std::vector<DataType>& resolved_output_dtypes,
                                      DataType output_dtype) {
    if (!isMatmulOp(node.op)) {
        return false;
    }

    auto parent_is_fp8 = [&](uint32_t parent_idx) {
        if (parent_idx >= resolved_output_dtypes.size() || parent_idx >= nodes.size()) {
            throw std::runtime_error("MATMUL/GEMM parent node index out of range while resolving FP8 compute policy.");
        }
        const ExprNode& parent = nodes[parent_idx];
        return isFp8Type(resolved_output_dtypes[parent_idx]) ||
               (parent.input_tensor_dtype.has_value() && isFp8Type(parent.input_tensor_dtype.value()));
    };

    if (parent_is_fp8(node.lhs) || parent_is_fp8(node.rhs) || isFp8Type(output_dtype)) {
        return true;
    }
    return node.op == ExprOp::GEMM && parent_is_fp8(node.aux);
}

static void validateFp8MatmulComputeRequest(bool uses_fp8_storage,
                                            const std::optional<DataType>& requested_compute_dtype,
                                            const char* which) {
    if (!uses_fp8_storage || !requested_compute_dtype.has_value() || requested_compute_dtype.value() == DataType::FP32) {
        return;
    }

    throw std::runtime_error(std::string("FP8 MATMUL/GEMM storage requires FP32 ") + which +
                             "; requested " + TensorDescriptor::getElementTypeName(requested_compute_dtype.value()) + ".");
}

static void resolveExpressionDTypesInPlace(PhysicalExpression& expr,
                                           const std::vector<DataType>& root_input_dtypes,
                                           const std::vector<uint32_t>& materialized_output_nodes) {
    std::vector<DataType> resolved_output_dtypes(expr.nodes.size());
    std::vector<uint8_t> explicit_compute_dtype(expr.nodes.size(), 0);

    for (uint32_t node_idx = 0; node_idx < expr.nodes.size(); ++node_idx) {
        explicit_compute_dtype[node_idx] = expr.nodes[node_idx].compute_dtype.has_value() ? 1 : 0;
    }

    for (uint32_t node_idx = 0; node_idx < expr.nodes.size(); ++node_idx) {
        ExprNode& node = expr.nodes[node_idx];

        if (isInputOp(node.op)) {
            if (node.input_slot >= root_input_dtypes.size()) {
                throw std::runtime_error("Input slot out of range in resolveExpressionDTypesInPlace.");
            }

            const DataType actual_input_dtype = root_input_dtypes[node.input_slot];
            if (!isPassthroughInputDType(actual_input_dtype)) {
                throw std::runtime_error("Unsupported input dtype in resolveExpressionDTypesInPlace: " +
                                         TensorDescriptor::getElementTypeName(actual_input_dtype));
            }

            node.input_tensor_dtype = actual_input_dtype;
            const DataType output_dtype = node.output_dtype.has_value() ? node.output_dtype.value() : actual_input_dtype;

            DataType compute_dtype = output_dtype;
            if (isSupportedFusionFloatingType(actual_input_dtype) && isSupportedFusionFloatingType(output_dtype)) {
                const DataType requested_compute_dtype =
                    node.compute_dtype.has_value() ? node.compute_dtype.value() : defaultComputeDType(actual_input_dtype, output_dtype);
                compute_dtype = toSupportedComputeDType(node.op, requested_compute_dtype);
            } else if (node.compute_dtype.has_value()) {
                compute_dtype = node.compute_dtype.value();
            }

            // A gradient's dtype, where none is asked: BF16 of an FP8 value (gradientDataTypeOf, the owner's rule of 27 Dec 2026).
            const DataType backward_output_dtype =
                node.backward_output_dtype.has_value() ? node.backward_output_dtype.value() : gradientDataTypeOf(output_dtype);
            DataType backward_compute_dtype = compute_dtype;
            if (node.backward_compute_dtype.has_value()) {
                backward_compute_dtype = isSupportedFusionFloatingType(node.backward_compute_dtype.value())
                                             ? toSupportedComputeDType(node.op, node.backward_compute_dtype.value())
                                             : node.backward_compute_dtype.value();
            }

            node.output_dtype = output_dtype;
            node.compute_dtype = compute_dtype;
            node.backward_output_dtype = backward_output_dtype;
            node.backward_compute_dtype = backward_compute_dtype;

            resolved_output_dtypes[node_idx] = output_dtype;
            continue;
        }

        if (node.op == ExprOp::CUDA_KERNEL_OUTPUT) {
            if (!node.output_dtype.has_value()) {
                throw std::runtime_error("CudaKernelExpression output node is missing output dtype.");
            }
            const DataType output_dtype = node.output_dtype.value();
            node.compute_dtype = node.compute_dtype.value_or(output_dtype);
            node.backward_output_dtype = node.backward_output_dtype.value_or(output_dtype);
            node.backward_compute_dtype = node.backward_compute_dtype.value_or(node.compute_dtype.value());
            resolved_output_dtypes[node_idx] = output_dtype;
            continue;
        }

        const DataType output_dtype = resolveNodeOutputDType(node, expr.nodes, resolved_output_dtypes, root_input_dtypes);
        const DataType logical_input_dtype = resolveNodeLogicalInputDType(node, expr.nodes, resolved_output_dtypes, root_input_dtypes);

        // Softmax is an explicit numerical boundary.  The legacy cuDNN implementation
        // supports FP16/BF16/FP32 storage directly; Thor must not silently insert an
        // FP8 compatibility cast.  Callers that store logits in FP8 must make the
        // widening conversion explicit in their graph.
        if (isSoftmaxOp(node.op) && isFp8Type(logical_input_dtype)) {
            throw std::invalid_argument(
                "Softmax does not accept FP8 input storage. Cast to FP16, BF16, or FP32 before Softmax.");
        }

        const bool fp8_matmul_storage = matmulNodeUsesFp8Storage(node, expr.nodes, resolved_output_dtypes, output_dtype);
        validateFp8MatmulComputeRequest(fp8_matmul_storage, node.compute_dtype, "compute");
        validateFp8MatmulComputeRequest(fp8_matmul_storage, node.backward_compute_dtype, "backward compute");

        DataType requested_compute_dtype;
        if (node.op == ExprOp::EMBEDDING_LOOKUP || node.op == ExprOp::CAST || isPassthroughViewOp(node.op) ||
            isBroadcastToOp(node.op) || isFp8QuantizeBlocksOp(node.op) || isFp8BlockRouteOp(node.op)) {
            requested_compute_dtype = output_dtype;
        } else if (isExactUnsignedSubtractOp(node.op) && isExactUnsignedPointwiseDType(logical_input_dtype) &&
                   logical_input_dtype == output_dtype) {
            // Canonical row-partition arithmetic must happen in the integer domain before any conversion to floating point.
            // This preserves exact differences even when UINT64 offsets exceed FP32's exact-integer range.
            requested_compute_dtype = logical_input_dtype;
        } else if (isComparisonOp(node.op)) {
            if (node.compute_dtype.has_value()) {
                requested_compute_dtype = node.compute_dtype.value();
            } else if (logical_input_dtype == DataType::BOOLEAN || logical_input_dtype == DataType::UINT8) {
                requested_compute_dtype = DataType::BOOLEAN;
            } else if (isSupportedFusionFloatingType(logical_input_dtype)) {
                // Compare FP32 intermediates without first rounding them to storage precision.
                requested_compute_dtype = DataType::FP32;
            } else {
                requested_compute_dtype = DataType::FP32;
            }
        } else if (isLogicalOp(node.op)) {
            requested_compute_dtype = node.compute_dtype.has_value() ? node.compute_dtype.value() : logical_input_dtype;
        } else if (isWhereOp(node.op)) {
            // Selecting between FP32 intermediates must not round them to storage precision.
            requested_compute_dtype = node.compute_dtype.has_value()          ? node.compute_dtype.value()
                                      : isSupportedFusionFloatingType(logical_input_dtype) ? DataType::FP32
                                                                                           : logical_input_dtype;
        } else if (isScanOp(node.op)) {
            requested_compute_dtype = node.compute_dtype.has_value() ? node.compute_dtype.value() : output_dtype;
        } else {
            requested_compute_dtype = node.compute_dtype.has_value()
                                          ? node.compute_dtype.value()
                                          : defaultFusedPointwiseComputeDType(node.op, logical_input_dtype, output_dtype);
        }
        if (fp8_matmul_storage && !node.compute_dtype.has_value()) {
            requested_compute_dtype = DataType::FP32;
        }
        // So does a GEMM of tensor-scaled FP16 copies: FP16 tensor cores, FP32 sums. (Its gradient GEMMs, which may read
        // the FP32 tensors themselves, take its compute dtype.)
        if (node.op == ExprOp::MATMUL && !node.compute_dtype.has_value() &&
            ((node.lhs < expr.nodes.size() && isFp16TensorQuantization(expr.nodes[node.lhs])) ||
             (node.rhs < expr.nodes.size() && isFp16TensorQuantization(expr.nodes[node.rhs])))) {
            requested_compute_dtype = DataType::FP32;
        }
        if (isConvolutionOp(node.op) && !node.compute_dtype.has_value() &&
            (isFp8Type(logical_input_dtype) || isFp8Type(output_dtype))) {
            requested_compute_dtype = DataType::FP32;
        }
        const DataType compute_dtype = toSupportedComputeDType(node.op, requested_compute_dtype);

        // A gradient's dtype, where none is asked: BF16 of an FP8 value (gradientDataTypeOf).
        const DataType backward_output_dtype =
            node.backward_output_dtype.has_value() ? node.backward_output_dtype.value() : gradientDataTypeOf(output_dtype);

        const DataType backward_compute_dtype =
            node.backward_compute_dtype.has_value() ? toSupportedComputeDType(node.op, node.backward_compute_dtype.value()) : compute_dtype;

        node.output_dtype = output_dtype;
        node.compute_dtype = compute_dtype;
        node.backward_output_dtype = backward_output_dtype;
        node.backward_compute_dtype = backward_compute_dtype;

        resolved_output_dtypes[node_idx] = output_dtype;
    }

    propagateMaterializedOutputComputeDTypes(expr, materialized_output_nodes, explicit_compute_dtype);
}

static std::optional<DataType> materializedValueStorageDTypeImpl(const PhysicalExpression& expr,
                                                                  uint32_t node_idx,
                                                                  std::unordered_set<uint32_t>& visiting) {
    if (node_idx >= expr.nodes.size()) {
        throw std::runtime_error("Materialized value dtype query node index out of range.");
    }
    if (!visiting.insert(node_idx).second) {
        throw std::runtime_error("Materialized value dtype query encountered a cycle.");
    }

    const ExprNode& node = expr.nodes.at(node_idx);
    std::optional<DataType> dtype;
    if (node.op == ExprOp::INPUT) {
        dtype = node.input_tensor_dtype.has_value() ? node.input_tensor_dtype : node.output_dtype;
    } else if (isPassthroughViewOp(node.op)) {
        if (node.lhs == UINT32_MAX) {
            throw std::runtime_error("Materialized value dtype passthrough node is missing its source.");
        }
        dtype = materializedValueStorageDTypeImpl(expr, node.lhs, visiting);
    } else {
        dtype = node.output_dtype;
    }

    visiting.erase(node_idx);
    return dtype;
}

std::optional<DataType> materializedValueStorageDType(const PhysicalExpression& expr, uint32_t node_idx) {
    std::unordered_set<uint32_t> visiting;
    return materializedValueStorageDTypeImpl(expr, node_idx, visiting);
}

void resolveExpressionDTypesInPlace(PhysicalExpression& expr, const std::vector<DataType>& root_input_dtypes) {
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("resolveExpressionDTypesInPlace requires a valid output_node.");
    }
    resolveExpressionDTypesInPlace(expr, root_input_dtypes, std::vector<uint32_t>{expr.output_node});
}

void resolveOutputsDTypesInPlace(PhysicalOutputs& outputs, const std::vector<DataType>& root_input_dtypes) {
    if (!outputs.expr) {
        throw std::runtime_error("resolveOutputsDTypesInPlace requires non-null outputs.expr.");
    }

    std::vector<uint32_t> output_nodes;
    output_nodes.reserve(outputs.outputs.size());
    for (const NamedOutput& output : outputs.outputs) {
        output_nodes.push_back(output.node_idx);
    }
    resolveExpressionDTypesInPlace(*outputs.expr, root_input_dtypes, output_nodes);
}

}  // namespace ThorImplementation
